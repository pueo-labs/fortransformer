!> Pure standard Fortran 2018 speculative decoding (Leviathan et al. 2023):
!>   - Batched target verification (reads target weights once for K draft tokens)
!>   - Exact greedy fast path (temp <= 0) guaranteed 100% token-for-token identical
!>     to target-only decoding
!>   - Finite-grid real64 rejection sampling with residual distribution max(0, p - q)
!>     for stochastic sampling (temp > 0)
!>   - Exact KV-cache rollback and synchronization on both draft and target models
module ft_speculative
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_kernels_ref, only: ft_argmax_f32_ref
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset, ft_kv_cache_mark, &
                         ft_kv_cache_unmark, ft_kv_cache_has_mark, ft_kv_cache_rewind
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_rng, only: ft_rng_t, ft_rng_uniform_f32
  use ft_tokenizer, only: ft_detok_stream_t, ft_detok_stream_init, &
                          ft_detok_stream_push, ft_detok_stream_flush, &
                          ft_tokenizer_is_eog
  use ft_forward, only: ft_token_cb_iface, ft_forward_token_ref, &
                        ft_forward_batch_logits, ft_prefill_ref
  implicit none
  private

  public :: ft_spec_stats_t, ft_generate_speculative, ft_generate_prompt_lookup

  public :: ft_spec_pick, ft_spec_accept

  type :: ft_spec_stats_t
    integer :: n_prompt = 0
    integer :: n_generated = 0
    integer :: n_drafted = 0
    integer :: n_accepted = 0
    integer :: n_rounds = 0
    real(real64) :: accept_rate = 0.0_real64
    real(real64) :: prefill_secs = 0.0_real64
    real(real64) :: decode_secs = 0.0_real64
    real(real64) :: ttft_secs = 0.0_real64
    real(real64) :: prefill_tok_s = 0.0_real64
    real(real64) :: decode_tok_s = 0.0_real64
    logical :: stopped_by_eog = .false.
    logical :: stopped_by_cb = .false.
  end type ft_spec_stats_t

contains

  !> Shifted softmax in real64 with temperature scaling.
  pure subroutine softmax_temp_f64(logits, n_v, temp, probs)
    real(real32), contiguous, intent(in) :: logits(:)
    integer, intent(in) :: n_v
    real(real32), intent(in) :: temp
    real(real64), contiguous, intent(out) :: probs(:)
    integer :: v
    real(real64) :: inv_t, max_z, z, s, inv_s

    logical :: have_max

    inv_t = 1.0_real64 / max(real(temp, real64), 1.0e-6_real64)
    max_z = -huge(1.0_real64)
    have_max = .false.
    do v = 1, n_v
      if (ieee_is_finite(logits(v))) then
        z = real(logits(v), real64) * inv_t
        if (.not. have_max .or. z > max_z) then
          max_z = z
          have_max = .true.
        end if
      end if
    end do
    if (.not. have_max) then
      probs(1:n_v) = 1.0_real64 / real(max(1, n_v), real64)
      return
    end if
    s = 0.0_real64
    do v = 1, n_v
      if (ieee_is_finite(logits(v))) then
        probs(v) = exp(max(-700.0_real64, real(logits(v), real64) * inv_t - max_z))
      else
        probs(v) = 0.0_real64
      end if
      s = s + probs(v)
    end do
    inv_s = 1.0_real64 / max(s, 1.0e-30_real64)
    do v = 1, n_v
      probs(v) = probs(v) * inv_s
    end do
  end subroutine softmax_temp_f64

  !> Inverse CDF on [0,1). With q present, normalize the positive residual.
  !> Skip zero-width intervals even when u=0. A rounded short CDF falls
  !> back to the last positive interval, never a trailing zero.
  pure integer(int32) function ft_spec_pick(p, u, q) result(id)
    real(real64), intent(in) :: p(:), u
    real(real64), optional, intent(in) :: q(:)
    real(real64) :: mass, cdf, weight
    integer :: i
    logical :: residual

    mass = 1.0_real64
    residual = .false.
    if (present(q)) then
      mass = 0.0_real64
      do i = 1, size(p)
        mass = mass + max(0.0_real64, p(i) - q(i))
      end do
      residual = mass > 0.0_real64
      if (.not. residual) mass = 1.0_real64
    end if
    cdf = 0.0_real64
    id = -1_int32
    do i = 1, size(p)
      weight = p(i)
      if (residual) weight = weight - q(i)
      if (weight <= 0.0_real64) cycle
      id = int(i-1, int32)
      cdf = cdf + weight
      if (u * mass < cdf) return
    end do
  end function ft_spec_pick

  pure logical function ft_spec_accept(p, q, u) result(accept)
    real(real64), intent(in) :: p, q, u
    accept = q > 0.0_real64 .and. (p >= q .or. u * q < p)
  end function ft_spec_accept

  subroutine sample_categorical_f64(probs, n_v, rng, tok_id)
    real(real64), contiguous, intent(in) :: probs(:)
    integer, intent(in) :: n_v
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), intent(out) :: tok_id
    real(real32) :: u32

    call ft_rng_uniform_f32(rng, u32)
    tok_id = ft_spec_pick(probs(:n_v), real(u32, real64))
  end subroutine sample_categorical_f64

  !> Speculative decoding pairing a smaller draft model with a
  !> larger target model sharing the same vocabulary.
  subroutine ft_generate_speculative(target_m, target_kv, target_ws, &
                                     draft_m, draft_kv, draft_ws, &
                                     prompt_ids, max_new_tokens, draft_k, &
                                     temperature, rng, gen_ids, status, &
                                     stop_on_eos, use_opt, use_par, deterministic, &
                                     on_token, spec_stats)
    type(ft_model_t), intent(in) :: target_m, draft_m
    type(ft_kv_cache_t), intent(inout) :: target_kv, draft_kv
    type(ft_workspace_t), intent(inout) :: target_ws, draft_ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens, draft_k
    real(real32), intent(in) :: temperature
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: stop_on_eos, use_opt, use_par, deterministic
    procedure(ft_token_cb_iface), optional :: on_token
    type(ft_spec_stats_t), intent(out), optional :: spec_stats

    logical :: do_eos, do_opt, do_par, do_det, do_cb, greedy, rejected, stop_now, cancel_cb
    logical :: has_final, had_t_mark, had_d_mark
    integer :: n_p, n_v, k_max, kv_cap, cur_pos, n_gen, k_step, i, j, n_acc, n_before, kept
    integer :: n_drafted, n_accepted, n_rounds
    integer(int32) :: t_pick, corr_tok, final_tok, dum_id
    integer(int32), allocatable :: buf(:), cand(:), replay(:)
    real(real32) :: dum_l1, dum_l2, u32
    real(real32), allocatable :: d_logits(:, :), t_logits(:, :)
    real(real64), allocatable :: p_vec(:), q_vec(:)
    real(real64) :: prefill_s, decode_s, ttft_s
    integer(int64) :: c_start, c_pre, c_first, c_end, crate
    logical :: have_first
    type(ft_detok_stream_t) :: dstream
    character(len=:), allocatable :: piece
    type(ft_spec_stats_t) :: st_local

    if (.not. target_m%loaded .or. .not. draft_m%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "target and draft models must be loaded")
      return
    end if
    if (target_m%hp%n_vocab /= draft_m%hp%n_vocab) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "target and draft models must share the same vocab size")
      return
    end if
    n_p = size(prompt_ids)
    n_v = target_m%hp%n_vocab
    kv_cap = min(target_kv%n_ctx, draft_kv%n_ctx)
    if (.not. ieee_is_finite(temperature) .or. temperature < 0.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "speculative temperature must be finite and >= 0")
      return
    end if
    if (n_p <= 0 .or. max_new_tokens < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid prompt length or max_new_tokens")
      return
    end if
    if (int(n_p, int64) + int(max_new_tokens, int64) > int(kv_cap, int64)) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt + max_new_tokens exceeds active KV context")
      return
    end if

    k_max = max(1, min(draft_k, 8))
    do_eos = .true.
    if (present(stop_on_eos)) do_eos = stop_on_eos
    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic
    do_cb = present(on_token)
    greedy = (temperature <= 0.0_real32)

    st_local = ft_spec_stats_t()
    st_local%n_prompt = n_p
    allocate (buf(max(1, max_new_tokens)), cand(k_max), replay(k_max + 1))
    allocate (d_logits(n_v, k_max), t_logits(n_v, k_max + 1))
    if (.not. greedy) allocate (p_vec(n_v), q_vec(n_v))
    if (do_cb) call ft_detok_stream_init(dstream, .false.)

    call system_clock(c_start, crate)

    call ft_kv_cache_reset(target_kv)
    call ft_kv_cache_reset(draft_kv)
    ! Prefill both target and draft models on prompt_ids
    call ft_prefill_ref(target_m, target_kv, target_ws, prompt_ids, status, &
                        use_opt=do_opt, use_par=do_par, deterministic=do_det)
    if (.not. ft_is_ok(status)) goto 900
    call ft_prefill_ref(draft_m, draft_kv, draft_ws, prompt_ids, status, &
                        use_opt=do_opt, use_par=do_par, deterministic=do_det)
    if (.not. ft_is_ok(status)) goto 900

    call system_clock(c_pre)
    have_first = .false.
    c_first = c_pre

    cur_pos = n_p
    n_gen = 0
    n_drafted = 0
    n_accepted = 0
    n_rounds = 0
    stop_now = .false.

    do while (n_gen < max_new_tokens .and. .not. stop_now)
      n_rounds = n_rounds + 1
      k_step = min(k_max, max_new_tokens - n_gen)
      ! Ensure cur_pos + k_step stays within KV capacity
      if (cur_pos + k_step > kv_cap) k_step = max(0, kv_cap - cur_pos)

      n_before = n_gen
      if (k_step <= 1) then
        ! Final single token directly from target_ws%logits
        if (greedy) then
          call ft_argmax_f32_ref(target_ws%logits, n_v, final_tok, dum_l1, dum_id, dum_l2)
        else
          call softmax_temp_f64(target_ws%logits, n_v, temperature, p_vec)
          call sample_categorical_f64(p_vec, n_v, rng, final_tok)
        end if
        call emit_token(final_tok, stop_now)
        if (n_gen > n_before) then
          call ft_forward_token_ref(target_m, target_kv, target_ws, final_tok, cur_pos, status, &
                                    use_opt=do_opt, use_par=do_par, deterministic=do_det)
          if (.not. ft_is_ok(status)) goto 900
          call ft_forward_token_ref(draft_m, draft_kv, draft_ws, final_tok, cur_pos, status, &
                                    use_opt=do_opt, use_par=do_par, deterministic=do_det)
          if (.not. ft_is_ok(status)) goto 900
          cur_pos = cur_pos + 1
        end if
        cycle
      end if

      ! 1. Snapshot recurrent states before drafting/verifying so rejections
      !    can rewind bit-identically to cur_pos.
      had_t_mark = .false.
      had_d_mark = .false.
      if (target_m%hp%n_recurrent > 0) then
        had_t_mark = ft_kv_cache_has_mark(target_kv, cur_pos)
        call ft_kv_cache_mark(target_kv)
      end if
      if (draft_m%hp%n_recurrent > 0) then
        had_d_mark = ft_kv_cache_has_mark(draft_kv, cur_pos)
        call ft_kv_cache_mark(draft_kv)
      end if

      ! Draft k_step candidate tokens sequentially with the fast draft model
      d_logits(:, 1) = draft_ws%logits(1:n_v)
      if (greedy) then
        call ft_argmax_f32_ref(d_logits(:, 1), n_v, cand(1), dum_l1, dum_id, dum_l2)
      else
        call softmax_temp_f64(d_logits(:, 1), n_v, temperature, q_vec)
        call sample_categorical_f64(q_vec, n_v, rng, cand(1))
      end if
      do j = 2, k_step
        call ft_forward_token_ref(draft_m, draft_kv, draft_ws, cand(j - 1), cur_pos + j - 2, status, &
                                  use_opt=do_opt, use_par=do_par, deterministic=do_det)
        if (.not. ft_is_ok(status)) goto 900
        d_logits(:, j) = draft_ws%logits(1:n_v)
        if (greedy) then
          call ft_argmax_f32_ref(d_logits(:, j), n_v, cand(j), dum_l1, dum_id, dum_l2)
        else
          call softmax_temp_f64(d_logits(:, j), n_v, temperature, q_vec)
          call sample_categorical_f64(q_vec, n_v, rng, cand(j))
        end if
      end do
      n_drafted = n_drafted + k_step

      ! 2. Verify all k_step draft tokens in ONE batched target forward pass
      t_logits(:, 1) = target_ws%logits(1:n_v)
      call ft_forward_batch_logits(target_m, target_kv, target_ws, cand(1:k_step), cur_pos, &
                                   t_logits(:, 2:k_step + 1), status, &
                                   use_opt=do_opt, use_par=do_par, deterministic=do_det)
      if (.not. ft_is_ok(status)) goto 900

      ! 3. Exact rejection sampling / greedy verification
      n_acc = 0
      rejected = .false.
      corr_tok = 0_int32
      do i = 1, k_step
        if (greedy) then
          call ft_argmax_f32_ref(t_logits(:, i), n_v, t_pick, dum_l1, dum_id, dum_l2)
          if (cand(i) == t_pick) then
            n_acc = n_acc + 1
          else
            corr_tok = t_pick
            rejected = .true.
            exit
          end if
        else
          call softmax_temp_f64(t_logits(:, i), n_v, temperature, p_vec)
          call softmax_temp_f64(d_logits(:, i), n_v, temperature, q_vec)
          call ft_rng_uniform_f32(rng, u32)
          if (ft_spec_accept(p_vec(cand(i)+1), q_vec(cand(i)+1), real(u32, real64))) then
            n_acc = n_acc + 1
          else
            call ft_rng_uniform_f32(rng, u32)
            corr_tok = ft_spec_pick(p_vec, real(u32, real64), q_vec)
            rejected = .true.
            exit
          end if
        end if
      end do
      n_accepted = n_accepted + n_acc

      ! 4. Emit accepted draft tokens
      do i = 1, n_acc
        if (n_gen >= max_new_tokens .or. stop_now) exit
        call emit_token(cand(i), stop_now)
      end do

      ! 5. Emit correction token (on rejection) or bonus token (when all k_step accepted)
      if (.not. stop_now .and. n_gen < max_new_tokens) then
        if (rejected) then
          final_tok = corr_tok
        else
          if (greedy) then
            call ft_argmax_f32_ref(t_logits(:, k_step + 1), n_v, final_tok, dum_l1, dum_id, dum_l2)
          else
            call softmax_temp_f64(t_logits(:, k_step + 1), n_v, temperature, p_vec)
            call sample_categorical_f64(p_vec, n_v, rng, final_tok)
          end if
        end if
        call emit_token(final_tok, stop_now)
      end if

      ! Commit only emitted tokens, including a callback's final token but
      ! excluding EOG. Discard unconsumed verified suffixes on every exit.
      n_acc = min(n_acc, n_gen - n_before)
      has_final = (n_gen > n_before + n_acc)

      if (target_m%hp%n_recurrent == 0) then
        target_kv%n_used = cur_pos + n_acc
        if (has_final) then
          call ft_forward_token_ref(target_m, target_kv, target_ws, final_tok, cur_pos + n_acc, status, &
                                    use_opt=do_opt, use_par=do_par, deterministic=do_det)
          if (.not. ft_is_ok(status)) goto 900
        else
          target_ws%logits(:n_v) = t_logits(:, n_acc + 1)
        end if
      else
        if (n_acc == k_step) then
          if (has_final) then
            call ft_forward_token_ref(target_m, target_kv, target_ws, final_tok, cur_pos + k_step, status, &
                                      use_opt=do_opt, use_par=do_par, deterministic=do_det)
            if (.not. ft_is_ok(status)) goto 900
          else
            target_ws%logits(:n_v) = t_logits(:, k_step + 1)
          end if
        else
          call ft_kv_cache_rewind(target_kv, cur_pos, kept)
          if (kept /= cur_pos) then
            status = ft_status_err(FT_ERR_INVALID_ARG, "target recurrent snapshot missing at rollback position")
            goto 900
          end if
          if (has_final) then
            if (n_acc > 0) replay(1:n_acc) = cand(1:n_acc)
            replay(n_acc + 1) = final_tok
            call ft_prefill_ref(target_m, target_kv, target_ws, replay(1:n_acc + 1), status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, start_pos0=cur_pos)
            if (.not. ft_is_ok(status)) goto 900
          else if (n_acc > 0) then
            call ft_prefill_ref(target_m, target_kv, target_ws, cand(1:n_acc), status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, start_pos0=cur_pos)
            if (.not. ft_is_ok(status)) goto 900
          else
            target_ws%logits(:n_v) = t_logits(:, 1)
          end if
        end if
        if (.not. had_t_mark) call ft_kv_cache_unmark(target_kv, cur_pos)
      end if

      if (draft_m%hp%n_recurrent == 0) then
        draft_kv%n_used = cur_pos + min(n_acc, k_step - 1)
        if (n_acc == k_step) then
          call ft_forward_token_ref(draft_m, draft_kv, draft_ws, cand(k_step), cur_pos + k_step - 1, status, &
                                    use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                    compute_logits=(.not. has_final))
          if (.not. ft_is_ok(status)) goto 900
        end if
        if (has_final) then
          call ft_forward_token_ref(draft_m, draft_kv, draft_ws, final_tok, cur_pos + n_acc, status, &
                                    use_opt=do_opt, use_par=do_par, deterministic=do_det)
          if (.not. ft_is_ok(status)) goto 900
        else if (n_acc < k_step) then
          draft_ws%logits(:n_v) = d_logits(:, n_acc + 1)
        end if
      else
        if (n_acc == k_step) then
          if (has_final) then
            replay(1) = cand(k_step)
            replay(2) = final_tok
            call ft_prefill_ref(draft_m, draft_kv, draft_ws, replay(1:2), status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                start_pos0=cur_pos + k_step - 1)
            if (.not. ft_is_ok(status)) goto 900
          else
            call ft_forward_token_ref(draft_m, draft_kv, draft_ws, cand(k_step), cur_pos + k_step - 1, status, &
                                      use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                      compute_logits=.true.)
            if (.not. ft_is_ok(status)) goto 900
          end if
        else if (n_acc == k_step - 1) then
          if (has_final) then
            call ft_forward_token_ref(draft_m, draft_kv, draft_ws, final_tok, cur_pos + n_acc, status, &
                                      use_opt=do_opt, use_par=do_par, deterministic=do_det)
            if (.not. ft_is_ok(status)) goto 900
          else
            draft_ws%logits(:n_v) = d_logits(:, k_step)
          end if
        else
          call ft_kv_cache_rewind(draft_kv, cur_pos, kept)
          if (kept /= cur_pos) then
            status = ft_status_err(FT_ERR_INVALID_ARG, "draft recurrent snapshot missing at rollback position")
            goto 900
          end if
          if (has_final) then
            if (n_acc > 0) replay(1:n_acc) = cand(1:n_acc)
            replay(n_acc + 1) = final_tok
            call ft_prefill_ref(draft_m, draft_kv, draft_ws, replay(1:n_acc + 1), status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, start_pos0=cur_pos)
            if (.not. ft_is_ok(status)) goto 900
          else if (n_acc > 0) then
            call ft_prefill_ref(draft_m, draft_kv, draft_ws, cand(1:n_acc), status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, start_pos0=cur_pos)
            if (.not. ft_is_ok(status)) goto 900
          else
            draft_ws%logits(:n_v) = d_logits(:, 1)
          end if
        end if
        if (.not. had_d_mark) call ft_kv_cache_unmark(draft_kv, cur_pos)
      end if

      cur_pos = cur_pos + n_acc + merge(1, 0, has_final)
    end do

    if (do_cb .and. .not. st_local%stopped_by_cb) then
      call ft_detok_stream_flush(dstream, piece)
      if (len(piece) > 0) then
        cancel_cb = .false.
        call on_token(-1_int32, piece, cancel_cb)
      end if
    end if

    call system_clock(c_end)
    prefill_s = 0.0_real64; decode_s = 0.0_real64; ttft_s = 0.0_real64
    if (crate > 0_int64) then
      if (c_pre > c_start) prefill_s = real(c_pre - c_start, real64) / real(crate, real64)
      if (c_end > c_pre)   decode_s  = real(c_end - c_pre, real64) / real(crate, real64)
      if (c_first > c_start) ttft_s  = real(c_first - c_start, real64) / real(crate, real64)
    end if

    allocate (gen_ids(n_gen))
    if (n_gen > 0) gen_ids(1:n_gen) = buf(1:n_gen)

    st_local%n_generated = n_gen
    st_local%n_drafted = n_drafted
    st_local%n_accepted = n_accepted
    st_local%n_rounds = n_rounds
    if (n_drafted > 0) st_local%accept_rate = real(n_accepted, real64) / real(n_drafted, real64)
    st_local%prefill_secs = prefill_s
    st_local%decode_secs = decode_s
    st_local%ttft_secs = ttft_s
    if (prefill_s > 0.0_real64) st_local%prefill_tok_s = real(n_p, real64) / prefill_s
    if (decode_s > 0.0_real64 .and. n_gen > 0) st_local%decode_tok_s = real(n_gen, real64) / decode_s
    if (present(spec_stats)) spec_stats = st_local

    status = ft_status_ok()

900 continue
    if (allocated(buf)) deallocate (buf)
    if (allocated(cand)) deallocate (cand)
    if (allocated(replay)) deallocate (replay)
    if (allocated(d_logits)) deallocate (d_logits)
    if (allocated(t_logits)) deallocate (t_logits)
    if (allocated(p_vec)) deallocate (p_vec)
    if (allocated(q_vec)) deallocate (q_vec)

  contains

    subroutine emit_token(tid, stopped)
      integer(int32), intent(in) :: tid
      logical, intent(inout) :: stopped
      type(ft_status_t) :: detok_st

      if (do_eos .and. ft_tokenizer_is_eog(target_m%tok, tid)) then
        st_local%stopped_by_eog = .true.
        stopped = .true.
        return
      end if
      n_gen = n_gen + 1
      buf(n_gen) = tid
      if (.not. have_first) then
        call system_clock(c_first)
        have_first = .true.
      end if
      if (do_cb) then
        call ft_detok_stream_push(target_m%tok, dstream, tid, piece, detok_st)
        if (.not. ft_is_ok(detok_st)) piece = ""
        cancel_cb = .false.
        call on_token(tid, piece, cancel_cb)
        if (cancel_cb) then
          st_local%stopped_by_cb = .true.
          stopped = .true.
        end if
      end if
    end subroutine emit_token

  end subroutine ft_generate_speculative

  !> Wave 17: Draft-free Prompt Lookup / N-Gram Self-Speculative Decoding
  !> (llama.cpp ngram-simple). Scans token history for the most recent matching
  !> n-gram and drafts up to draft_k following tokens, verifying all K+1 tokens
  !> in a single batched forward pass with zero extra model RAM and exact greedy
  !> parity against target-only decoding.
  subroutine ft_generate_prompt_lookup(model, kv, ws, prompt_ids, max_new_tokens, &
                                       ngram_n, draft_k, gen_ids, status, &
                                       stop_on_eos, use_opt, use_par, deterministic, &
                                       on_token, spec_stats)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens, ngram_n, draft_k
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: stop_on_eos, use_opt, use_par, deterministic
    procedure(ft_token_cb_iface), optional :: on_token
    type(ft_spec_stats_t), intent(out), optional :: spec_stats

    integer :: n_p, n_v, ng, dk, n_gen, n_hist, cur_pos, k_step, n_acc, j, m, p, rem_tok, rem_ctx, kept
    integer :: n_drafted, n_accepted, n_rounds
    integer(int32) :: cur_tok, ver_tok, dum_id
    real(real32) :: dum_l1, dum_l2
    integer(int32), allocatable :: buf(:), hist(:), batch_ids(:)
    real(real32), allocatable :: b_logits(:, :)
    logical :: do_eos, do_opt, do_par, do_det, do_cb, stop_now, have_first, cancel_cb, match_ok, rejected, had_mark
    type(ft_detok_stream_t) :: dstream
    type(ft_spec_stats_t) :: st_local
    character(len=:), allocatable :: piece
    integer(int64) :: c_start, c_pre, c_first, c_end, crate
    real(real64) :: prefill_s, decode_s, ttft_s

    do_eos = .true.; if (present(stop_on_eos)) do_eos = stop_on_eos
    do_opt = .false.; if (present(use_opt)) do_opt = use_opt
    do_par = .false.; if (present(use_par)) do_par = use_par
    do_det = .false.; if (present(deterministic)) do_det = deterministic
    do_cb  = present(on_token)

    n_p = size(prompt_ids)
    n_v = model%hp%n_vocab
    ng  = max(1, min(8, ngram_n))
    dk  = max(1, min(8, draft_k))
    if (n_p <= 0 .or. max_new_tokens < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid prompt or max_new_tokens for prompt lookup")
      return
    end if
    if (int(n_p, int64) + int(max_new_tokens, int64) > int(kv%n_ctx, int64)) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt_len + max_new_tokens exceeds KV context length")
      return
    end if

    call system_clock(c_start, crate)
    st_local%n_prompt = n_p
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        use_opt=do_opt, use_par=do_par, deterministic=do_det)
    if (.not. ft_is_ok(status)) return
    call system_clock(c_pre)

    if (max_new_tokens == 0) then
      allocate (gen_ids(0))
      if (present(spec_stats)) spec_stats = st_local
      status = ft_status_ok()
      return
    end if

    allocate (buf(max_new_tokens), hist(n_p + max_new_tokens))
    allocate (batch_ids(dk + 1), b_logits(n_v, dk + 1))
    hist(1:n_p) = prompt_ids(1:n_p)
    n_hist = n_p
    n_gen = 0
    n_drafted = 0
    n_accepted = 0
    n_rounds = 0
    have_first = .false.
    stop_now = .false.
    c_first = c_pre
    if (do_cb) call ft_detok_stream_init(dstream, .false.)

    ! First token from prefill logits
    call ft_argmax_f32_ref(ws%logits, n_v, cur_tok, dum_l1, dum_id, dum_l2)
    call emit_lu_token(cur_tok, stop_now)
    if (.not. stop_now) then
      n_hist = n_hist + 1
      hist(n_hist) = cur_tok
    end if
    cur_pos = n_p

    do while (.not. stop_now .and. n_gen < max_new_tokens)
      n_rounds = n_rounds + 1
      rem_tok = max_new_tokens - n_gen
      rem_ctx = kv%n_ctx - cur_pos - 1
      k_step = 0

      ! Search history backward for the latest occurrence of trailing ng-gram
      if (n_hist > ng .and. rem_tok > 1 .and. rem_ctx > 0) then
        do m = n_hist - ng, 1, -1
          match_ok = .true.
          do p = 0, ng - 1
            if (hist(m + p) /= hist(n_hist - ng + 1 + p)) then
              match_ok = .false.
              exit
            end if
          end do
          if (match_ok) then
            k_step = min(dk, min(rem_tok - 1, min(rem_ctx, n_hist - (m + ng))))
            do j = 1, k_step
              batch_ids(j + 1) = hist(m + ng + j - 1)
            end do
            exit
          end if
        end do
      end if

      if (k_step <= 0) then
        ! Ordinary 1-token forward step (no n-gram hit yet)
        call ft_forward_token_ref(model, kv, ws, cur_tok, cur_pos, status, &
                                  use_opt=do_opt, use_par=do_par, deterministic=do_det)
        if (.not. ft_is_ok(status)) goto 910
        cur_pos = cur_pos + 1
        call ft_argmax_f32_ref(ws%logits, n_v, cur_tok, dum_l1, dum_id, dum_l2)
        call emit_lu_token(cur_tok, stop_now)
        if (.not. stop_now) then
          n_hist = n_hist + 1
          hist(n_hist) = cur_tok
        end if
      else
        ! Batched verification of [cur_tok, draft(1..k_step)] in ONE weight sweep
        had_mark = .false.
        if (model%hp%n_recurrent > 0) then
          had_mark = ft_kv_cache_has_mark(kv, cur_pos)
          call ft_kv_cache_mark(kv)
        end if
        batch_ids(1) = cur_tok
        n_drafted = n_drafted + k_step
        call ft_forward_batch_logits(model, kv, ws, batch_ids(1:k_step + 1), cur_pos, &
                                     b_logits(:, 1:k_step + 1), status, &
                                     use_opt=do_opt, use_par=do_par, deterministic=do_det)
        if (.not. ft_is_ok(status)) goto 910

        n_acc = 0
        rejected = .false.
        do j = 1, k_step
          call ft_argmax_f32_ref(b_logits(:, j), n_v, ver_tok, dum_l1, dum_id, dum_l2)
          if (ver_tok == batch_ids(j + 1)) then
            n_acc = n_acc + 1
            n_accepted = n_accepted + 1
            call emit_lu_token(ver_tok, stop_now)
            if (.not. stop_now) then
              n_hist = n_hist + 1
              hist(n_hist) = ver_tok
            end if
            if (stop_now .or. n_gen >= max_new_tokens) exit
          else
            rejected = .true.
            call emit_lu_token(ver_tok, stop_now)
            if (.not. stop_now) then
              n_hist = n_hist + 1
              hist(n_hist) = ver_tok
              cur_tok = ver_tok
            end if
            exit
          end if
        end do

        ! Roll KV/recurrent state back to cur_pos + 1 + n_acc (cur_tok + accepted drafts)
        if (model%hp%n_recurrent == 0) then
          kv%n_used = cur_pos + 1 + n_acc
        else
          if (n_acc < k_step) then
            call ft_kv_cache_rewind(kv, cur_pos, kept)
            if (kept /= cur_pos) then
              status = ft_status_err(FT_ERR_INVALID_ARG, "recurrent snapshot missing at lookup rollback position")
              goto 910
            end if
            call ft_prefill_ref(model, kv, ws, batch_ids(1:1 + n_acc), status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, start_pos0=cur_pos)
            if (.not. ft_is_ok(status)) goto 910
          end if
          if (.not. had_mark) call ft_kv_cache_unmark(kv, cur_pos)
        end if
        cur_pos = cur_pos + 1 + n_acc

        ! Bonus token when all k_step drafts were accepted
        if (.not. rejected .and. .not. stop_now .and. n_gen < max_new_tokens) then
          call ft_argmax_f32_ref(b_logits(:, k_step + 1), n_v, ver_tok, dum_l1, dum_id, dum_l2)
          call emit_lu_token(ver_tok, stop_now)
          if (.not. stop_now) then
            n_hist = n_hist + 1
            hist(n_hist) = ver_tok
            cur_tok = ver_tok
          end if
        end if
      end if
    end do

    if (do_cb .and. .not. st_local%stopped_by_cb) then
      call ft_detok_stream_flush(dstream, piece)
      if (len(piece) > 0) then
        cancel_cb = .false.
        call on_token(-1_int32, piece, cancel_cb)
      end if
    end if

    call system_clock(c_end)
    prefill_s = 0.0_real64; decode_s = 0.0_real64; ttft_s = 0.0_real64
    if (crate > 0_int64) then
      if (c_pre > c_start) prefill_s = real(c_pre - c_start, real64) / real(crate, real64)
      if (c_end > c_pre)   decode_s  = real(c_end - c_pre, real64) / real(crate, real64)
      if (c_first > c_start) ttft_s  = real(c_first - c_start, real64) / real(crate, real64)
    end if

    allocate (gen_ids(n_gen))
    if (n_gen > 0) gen_ids(1:n_gen) = buf(1:n_gen)
    st_local%n_generated = n_gen
    st_local%n_drafted = n_drafted
    st_local%n_accepted = n_accepted
    st_local%n_rounds = n_rounds
    if (n_drafted > 0) st_local%accept_rate = real(n_accepted, real64) / real(n_drafted, real64)
    st_local%prefill_secs = prefill_s
    st_local%decode_secs = decode_s
    st_local%ttft_secs = ttft_s
    if (prefill_s > 0.0_real64) st_local%prefill_tok_s = real(n_p, real64) / prefill_s
    if (decode_s > 0.0_real64 .and. n_gen > 0) st_local%decode_tok_s = real(n_gen, real64) / decode_s
    if (present(spec_stats)) spec_stats = st_local
    status = ft_status_ok()

910 continue
    if (allocated(buf)) deallocate (buf)
    if (allocated(hist)) deallocate (hist)
    if (allocated(batch_ids)) deallocate (batch_ids)
    if (allocated(b_logits)) deallocate (b_logits)

  contains

    subroutine emit_lu_token(tid, stopped)
      integer(int32), intent(in) :: tid
      logical, intent(inout) :: stopped
      type(ft_status_t) :: detok_st

      if (do_eos .and. ft_tokenizer_is_eog(model%tok, tid)) then
        st_local%stopped_by_eog = .true.
        stopped = .true.
        return
      end if
      n_gen = n_gen + 1
      buf(n_gen) = tid
      if (.not. have_first) then
        call system_clock(c_first)
        have_first = .true.
      end if
      if (do_cb) then
        call ft_detok_stream_push(model%tok, dstream, tid, piece, detok_st)
        if (.not. ft_is_ok(detok_st)) piece = ""
        cancel_cb = .false.
        call on_token(tid, piece, cancel_cb)
        if (cancel_cb) then
          st_local%stopped_by_cb = .true.
          stopped = .true.
        end if
      end if
    end subroutine emit_lu_token

  end subroutine ft_generate_prompt_lookup

end module ft_speculative
