!> Causal trace lab: a teacher-forced replay of the dense reference path that
!> can record one residual-stream vector or replace exactly one of them.
!>
!> A site is (layer, pos0): the residual stream after layer `layer` (1-based)
!> at token position `pos0` (0-based), the same value ft_forward_token_ref
!> returns in layer_states and --dump-ops prints as l_out.
!> Every run allocates its own KV cache and workspace, so no arm can see
!> state left behind by another. This is a development tool and is not
!> re-exported by the fortransformer facade.
module ft_trace_lab
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT, FT_ERR_UNSUPPORTED
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, &
                     GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, &
                     GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1
  use ft_kernels_ref, only: ft_embed_f32_ref, ft_matvec_f32_ref, ft_rmsnorm_f32_ref, &
                            ft_rope_table_ref, ft_rope_apply_normal_ref, &
                            ft_rope_apply_neox_ref, ft_attention_gqa_f32_ref, &
                            ft_swiglu_f32_ref, ft_residual_add_f32_ref, ft_bias_add_f32_ref
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES, &
                          ft_dequant_f16_row_ref, ft_dequant_bf16_row_ref, &
                          ft_dequant_q8_0_row_ref, ft_dequant_q4_0_row_ref, &
                          ft_dequant_q5_0_row_ref, ft_quantize_q8_0_ref, &
                          ft_matvec_f16_ref, ft_matvec_bf16_ref, ft_matvec_q8_0_ref, &
                          ft_matvec_q4_0_ref, ft_matvec_q5_0_ref
  use ft_lowbit_ref, only: FT_Q5_1_BYTES, ft_dequant_q5_1_row_ref, ft_matvec_q5_1_ref, &
                           FT_Q3_K_BYTES, FT_IQ4_XS_BYTES, FT_QK4_NL, FT_IQ4_NL_BYTES, &
                           ft_dequant_q3_k_row_ref, ft_dequant_iq4_xs_row_ref, ft_dequant_iq4_nl_row_ref, &
                           ft_matvec_q3_k_ref, ft_matvec_iq4_xs_ref, ft_matvec_iq4_nl_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_dequant_q4_k_row_ref, ft_dequant_q5_k_row_ref, &
                            ft_dequant_q6_k_row_ref, ft_quantize_q8_k_ref, &
                            ft_matvec_q4_k_ref, ft_matvec_q5_k_ref, ft_matvec_q6_k_ref
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_store
  use ft_model, only: ft_model_t, ft_weight_2d_t, ft_workspace_t, ft_workspace_init, ft_model_cache_init
  use ft_forward, only: ft_prefill_ref, ft_project_hidden_to_logits
  implicit none
  private

  public :: ft_trace_result_t
  public :: ft_trace_replay, ft_trace_check_baseline, ft_trace_patch_pair, &
            ft_trace_classify, ft_trace_verdict_name, ft_trace_same_bits
  public :: FT_TRACE_BASELINE_TOL, FT_TRACE_MIN_DENOM, FT_TRACE_FULL_TOL
  public :: FT_TRACE_UNDEFINED, FT_TRACE_NO_EFFECT, FT_TRACE_PARTIAL, &
            FT_TRACE_FULL, FT_TRACE_OVERSHOOT, FT_TRACE_CONTRADICTORY

  !> Largest accepted |replay logit - ft_prefill_ref logit|.
  real(real64), parameter :: FT_TRACE_BASELINE_TOL = 1.0e-5_real64
  !> Below this |clean margin - corrupt margin|, recovery is reported undefined.
  real(real64), parameter :: FT_TRACE_MIN_DENOM = 1.0e-4_real64
  !> |recovery - 1| at or below this counts as full recovery.
  real(real64), parameter :: FT_TRACE_FULL_TOL = 1.0e-4_real64

  integer, parameter :: FT_TRACE_UNDEFINED = 0
  integer, parameter :: FT_TRACE_NO_EFFECT = 1
  integer, parameter :: FT_TRACE_PARTIAL = 2
  integer, parameter :: FT_TRACE_FULL = 3
  integer, parameter :: FT_TRACE_OVERSHOOT = 4
  integer, parameter :: FT_TRACE_CONTRADICTORY = 5

  type :: ft_trace_result_t
    integer :: layer = 0
    integer :: pos0 = -1
    real(real64) :: clean_margin = 0.0_real64
    real(real64) :: corrupt_margin = 0.0_real64
    real(real64) :: patched_margin = 0.0_real64
    !> (patched - corrupt) / (clean - corrupt); meaningful only if defined.
    real(real64) :: recovery = 0.0_real64
    logical :: recovery_defined = .false.
    integer :: verdict = FT_TRACE_UNDEFINED
    !> The clean and corrupt activations at this site already match in every bit.
    logical :: site_matches = .false.
    !> Every patched logit has the corrupt run's bits.
    logical :: logits_unchanged = .false.
    !> Control: writing the corrupt activation back changes no logit bit.
    logical :: noop_identical = .false.
    !> Control: an unpatched run after the patched one matches the first one.
    logical :: rerun_identical = .false.
  end type ft_trace_result_t

contains

  !> Run token_ids from an empty cache and return the last position's logits.
  !> With record, also return the residual at (site_layer, site_pos0).
  !> With patch, replace that residual before anything downstream reads it.
  !> When both are present, record holds the value from before replacement.
  subroutine ft_trace_replay(model, token_ids, logits, status, site_layer, site_pos0, &
                             record, patch)
    type(ft_model_t), intent(in) :: model
    integer(int32), intent(in) :: token_ids(:)
    real(real32), allocatable, intent(out) :: logits(:)
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: site_layer, site_pos0
    real(real32), allocatable, intent(out), optional :: record(:)
    real(real32), intent(in), optional :: patch(:)
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: x(:)
    integer :: n, i, l, pos0, win_s, sl, sp

    call check_model(model, status)
    if (.not. ft_is_ok(status)) return
    call check_ids(model, token_ids, status)
    if (.not. ft_is_ok(status)) return
    n = size(token_ids)

    sl = 0
    sp = -1
    if (present(site_layer) .neqv. present(site_pos0)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "a trace site needs both a layer and a position")
      return
    end if
    if (present(site_layer)) then
      sl = site_layer
      sp = site_pos0
      call check_site(model, n, sl, sp, status)
      if (.not. ft_is_ok(status)) return
    else if (present(record) .or. present(patch)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "record or patch needs a trace site")
      return
    end if
    if (present(patch)) then
      if (size(patch) /= model%hp%n_embd) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "patch size does not match embedding_length")
        return
      end if
      if (.not. all(ieee_is_finite(patch))) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "patch contains a nonfinite value")
        return
      end if
    end if

    call fresh_state(model, n, kv, ws, status)
    if (.not. ft_is_ok(status)) return
    allocate (x(model%hp%n_embd), logits(model%hp%n_vocab))

    do i = 1, n
      pos0 = i - 1
      call embed_row(x, model%token_embd, token_ids(i))
      call ft_rope_table_ref(ws%rope_cs, ws%rope_sn, pos0, model%hp%n_rot, &
                             model%hp%rope_freq_base, model%hp%rope_freq_scale, &
                             divisors=model%rope_freqs)
      do l = 1, model%hp%n_layers
        associate (layer => model%layers(l), hp => model%hp)
          ! Attention block
          call ft_rmsnorm_f32_ref(ws%xb, x, layer%attn_norm, hp%rms_eps)
          call matvec(ws%q, layer%wq, ws%xb)
          call matvec(ws%k, layer%wk, ws%xb)
          call matvec(ws%v, layer%wv, ws%xb)
          if (allocated(layer%bq)) call ft_bias_add_f32_ref(ws%q, layer%bq, ws%q_dim)
          if (allocated(layer%bk)) call ft_bias_add_f32_ref(ws%k, layer%bk, ws%kv_dim)
          if (allocated(layer%bv)) call ft_bias_add_f32_ref(ws%v, layer%bv, ws%kv_dim)
          if (layer%use_rope) then
            if (hp%rope_is_neox) then
              call ft_rope_apply_neox_ref(ws%q, hp%n_heads, hp%d_head, hp%n_rot, ws%rope_cs, ws%rope_sn)
              call ft_rope_apply_neox_ref(ws%k, hp%n_kv_heads, hp%d_head, hp%n_rot, ws%rope_cs, ws%rope_sn)
            else
              call ft_rope_apply_normal_ref(ws%q, hp%n_heads, hp%d_head, hp%n_rot, ws%rope_cs, ws%rope_sn)
              call ft_rope_apply_normal_ref(ws%k, hp%n_kv_heads, hp%d_head, hp%n_rot, ws%rope_cs, ws%rope_sn)
            end if
          end if
          call ft_kv_cache_store(kv, l, pos0, ws%k, ws%v, status)
          if (.not. ft_is_ok(status)) return
          win_s = 1
          if (layer%swa_window > 0) win_s = max(1, i - layer%swa_window + 1)
          call ft_attention_gqa_f32_ref(ws%att_out, ws%q, kv%k(:, :, :, l), kv%v(:, :, :, l), &
                                        i, hp%n_heads, hp%n_kv_heads, hp%d_head, &
                                        ws%att_scores, ws%att_probs, win_s)
          call matvec(ws%xb2, layer%wo, ws%att_out)
          if (allocated(layer%bo)) call ft_bias_add_f32_ref(ws%xb2, layer%bo, hp%n_embd)
          call ft_residual_add_f32_ref(x, ws%xb2, hp%n_embd)

          ! Feed-forward block
          call ft_rmsnorm_f32_ref(ws%xb, x, layer%ffn_norm, hp%rms_eps)
          call matvec(ws%hb, layer%wgate, ws%xb)
          call matvec(ws%hb2, layer%wup, ws%xb)
          if (allocated(layer%bgate)) call ft_bias_add_f32_ref(ws%hb, layer%bgate, hp%n_ff)
          if (allocated(layer%bup)) call ft_bias_add_f32_ref(ws%hb2, layer%bup, hp%n_ff)
          call ft_swiglu_f32_ref(ws%hb_out, ws%hb, ws%hb2, hp%n_ff)
          call matvec(ws%xb2, layer%wdown, ws%hb_out)
          if (allocated(layer%bdown)) call ft_bias_add_f32_ref(ws%xb2, layer%bdown, hp%n_embd)
          call ft_residual_add_f32_ref(x, ws%xb2, hp%n_embd)
        end associate

        ! The only intervention point
        if (l == sl .and. pos0 == sp) then
          if (present(record)) record = x
          if (present(patch)) x = patch
        end if
      end do
    end do

    call ft_project_hidden_to_logits(model, ws, x, logits, status)
    if (.not. ft_is_ok(status)) return
    if (.not. all(ieee_is_finite(logits))) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "replay produced nonfinite logits")
    end if
  end subroutine ft_trace_replay

  !> Compare an unpatched replay with ft_prefill_ref on the same tokens.
  !> Fails when any logit differs by more than FT_TRACE_BASELINE_TOL.
  subroutine ft_trace_check_baseline(model, token_ids, max_abs_diff, bit_identical, status)
    type(ft_model_t), intent(in) :: model
    integer(int32), intent(in) :: token_ids(:)
    real(real64), intent(out) :: max_abs_diff
    logical, intent(out) :: bit_identical
    type(ft_status_t), intent(out) :: status
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: logits(:)
    integer :: v

    max_abs_diff = huge(1.0_real64)
    bit_identical = .false.
    call ft_trace_replay(model, token_ids, logits, status)
    if (.not. ft_is_ok(status)) return
    call fresh_state(model, size(token_ids), kv, ws, status)
    if (.not. ft_is_ok(status)) return
    call ft_prefill_ref(model, kv, ws, token_ids, status)
    if (.not. ft_is_ok(status)) return
    if (.not. all(ieee_is_finite(ws%logits))) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "ft_prefill_ref produced nonfinite logits")
      return
    end if

    max_abs_diff = 0.0_real64
    do v = 1, size(logits)
      max_abs_diff = max(max_abs_diff, abs(real(logits(v), real64) - real(ws%logits(v), real64)))
    end do
    bit_identical = ft_trace_same_bits(logits, ws%logits)
    if (max_abs_diff > FT_TRACE_BASELINE_TOL) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "replay does not reproduce ft_prefill_ref logits")
    end if
  end subroutine ft_trace_check_baseline

  !> Copy the clean activation at one site into the corrupt run and measure the
  !> target-minus-foil logit margin at the last position. Five independent runs:
  !> clean, corrupt, patched, corrupt with its own activation, corrupt again.
  !> A failed control is reported in result, not turned into an error.
  subroutine ft_trace_patch_pair(model, clean_ids, corrupt_ids, target_id, foil_id, &
                                 site_layer, site_pos0, result, status)
    type(ft_model_t), intent(in) :: model
    integer(int32), intent(in) :: clean_ids(:), corrupt_ids(:)
    integer(int32), intent(in) :: target_id, foil_id
    integer, intent(in) :: site_layer, site_pos0
    type(ft_trace_result_t), intent(out) :: result
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: clean(:), corrupt(:), patched(:), noop(:), again(:)
    real(real32), allocatable :: clean_act(:), corrupt_act(:)

    call check_model(model, status)
    if (.not. ft_is_ok(status)) return
    if (size(clean_ids) /= size(corrupt_ids)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "clean and corrupt prompts differ in length")
      return
    end if
    call check_ids(model, [target_id], status)
    if (.not. ft_is_ok(status)) return
    call check_ids(model, [foil_id], status)
    if (.not. ft_is_ok(status)) return
    if (target_id == foil_id) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "target and foil must be different tokens")
      return
    end if

    call ft_trace_replay(model, clean_ids, clean, status, site_layer, site_pos0, record=clean_act)
    if (.not. ft_is_ok(status)) return
    call ft_trace_replay(model, corrupt_ids, corrupt, status, site_layer, site_pos0, record=corrupt_act)
    if (.not. ft_is_ok(status)) return
    call ft_trace_replay(model, corrupt_ids, patched, status, site_layer, site_pos0, patch=clean_act)
    if (.not. ft_is_ok(status)) return
    call ft_trace_replay(model, corrupt_ids, noop, status, site_layer, site_pos0, patch=corrupt_act)
    if (.not. ft_is_ok(status)) return
    call ft_trace_replay(model, corrupt_ids, again, status)
    if (.not. ft_is_ok(status)) return

    result%layer = site_layer
    result%pos0 = site_pos0
    result%clean_margin = margin(clean, target_id, foil_id)
    result%corrupt_margin = margin(corrupt, target_id, foil_id)
    result%patched_margin = margin(patched, target_id, foil_id)
    result%site_matches = ft_trace_same_bits(clean_act, corrupt_act)
    result%logits_unchanged = ft_trace_same_bits(patched, corrupt)
    result%noop_identical = ft_trace_same_bits(noop, corrupt)
    result%rerun_identical = ft_trace_same_bits(again, corrupt)
    call ft_trace_classify(result%clean_margin, result%corrupt_margin, result%patched_margin, &
                           result%recovery, result%recovery_defined, result%verdict)
  end subroutine ft_trace_patch_pair

  !> Normalized recovery and its label. Recovery below zero moved the margin
  !> away from the clean run and is labeled contradictory.
  pure subroutine ft_trace_classify(clean_margin, corrupt_margin, patched_margin, &
                                    recovery, defined, verdict)
    real(real64), intent(in) :: clean_margin, corrupt_margin, patched_margin
    real(real64), intent(out) :: recovery
    logical, intent(out) :: defined
    integer, intent(out) :: verdict
    real(real64) :: denom, effect

    recovery = 0.0_real64
    verdict = FT_TRACE_UNDEFINED
    denom = clean_margin - corrupt_margin
    effect = patched_margin - corrupt_margin
    defined = ieee_is_finite(denom) .and. ieee_is_finite(effect) .and. &
              abs(denom) >= FT_TRACE_MIN_DENOM
    if (.not. defined) return

    if (.not. abs(effect) > 0.0_real64) then
      verdict = FT_TRACE_NO_EFFECT
      return
    end if
    recovery = effect / denom
    if (recovery < 0.0_real64) then
      verdict = FT_TRACE_CONTRADICTORY
    else if (abs(recovery - 1.0_real64) <= FT_TRACE_FULL_TOL) then
      verdict = FT_TRACE_FULL
    else if (recovery > 1.0_real64) then
      verdict = FT_TRACE_OVERSHOOT
    else
      verdict = FT_TRACE_PARTIAL
    end if
  end subroutine ft_trace_classify

  pure function ft_trace_verdict_name(verdict) result(name)
    integer, intent(in) :: verdict
    character(len=:), allocatable :: name

    select case (verdict)
    case (FT_TRACE_NO_EFFECT);     name = "no effect"
    case (FT_TRACE_PARTIAL);       name = "partial"
    case (FT_TRACE_FULL);          name = "full"
    case (FT_TRACE_OVERSHOOT);     name = "overshoot"
    case (FT_TRACE_CONTRADICTORY); name = "contradictory"
    case default;                  name = "undefined"
    end select
  end function ft_trace_verdict_name

  pure logical function ft_trace_same_bits(a, b) result(same)
    real(real32), intent(in) :: a(:), b(:)
    integer :: i

    same = size(a) == size(b)
    if (.not. same) return
    do i = 1, size(a)
      if (transfer(a(i), 0_int32) /= transfer(b(i), 0_int32)) then
        same = .false.
        return
      end if
    end do
  end function ft_trace_same_bits

  pure real(real64) function margin(logits, target_id, foil_id)
    real(real32), intent(in) :: logits(:)
    integer(int32), intent(in) :: target_id, foil_id

    margin = real(logits(target_id + 1), real64) - real(logits(foil_id + 1), real64)
  end function margin

  subroutine fresh_state(model, n, kv, ws, status)
    type(ft_model_t), intent(in) :: model
    integer, intent(in) :: n
    type(ft_kv_cache_t), intent(out) :: kv
    type(ft_workspace_t), intent(out) :: ws
    type(ft_status_t), intent(out) :: status

    call ft_model_cache_init(model, kv, n, status)
    if (.not. ft_is_ok(status)) return
    call ft_workspace_init(ws, model%hp, status, n)
  end subroutine fresh_state

  !> The replay covers pre-norm dense blocks (llama, qwen2, smollm3).
  subroutine check_model(model, status)
    type(ft_model_t), intent(in) :: model
    type(ft_status_t), intent(out) :: status
    integer :: l

    status = ft_status_ok()
    if (.not. model%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "model is not loaded")
      return
    end if
    if (model%has_lora) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "trace lab does not replay a model with an adapter")
      return
    end if
    if (model%hp%yarn_scale > 1.0_real32) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "trace lab does not replay YaRN models")
      return
    end if
    if (model%hp%n_recurrent > 0 .or. model%hp%gated_attention) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "trace lab does not replay linear or gated attention")
      return
    end if
    do l = 1, model%hp%n_layers
      if (model%layers(l)%is_moe .or. &
          .not. allocated(model%layers(l)%attn_norm) .or. &
          .not. allocated(model%layers(l)%ffn_norm) .or. &
          allocated(model%layers(l)%attn_post_norm) .or. &
          allocated(model%layers(l)%ffn_post_norm) .or. &
          allocated(model%layers(l)%attn_q_norm) .or. &
          allocated(model%layers(l)%attn_k_norm)) then
        status = ft_status_err(FT_ERR_UNSUPPORTED, &
          "trace lab replays dense pre-norm models only (llama, qwen2, smollm3)")
        return
      end if
    end do
  end subroutine check_model

  subroutine check_ids(model, ids, status)
    type(ft_model_t), intent(in) :: model
    integer(int32), intent(in) :: ids(:)
    type(ft_status_t), intent(out) :: status

    status = ft_status_ok()
    if (size(ids) <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "token ids must not be empty")
    else if (size(ids) > model%hp%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt length exceeds context_length")
    else if (any(ids < 0_int32) .or. any(ids >= model%hp%n_vocab)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "token id out of vocabulary range")
    end if
  end subroutine check_ids

  subroutine check_site(model, n, site_layer, site_pos0, status)
    type(ft_model_t), intent(in) :: model
    integer, intent(in) :: n, site_layer, site_pos0
    type(ft_status_t), intent(out) :: status

    status = ft_status_ok()
    if (site_layer < 1 .or. site_layer > model%hp%n_layers) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "trace layer out of range")
    else if (site_pos0 < 0 .or. site_pos0 >= n) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "trace position out of range")
    end if
  end subroutine check_site

  subroutine embed_row(out, emb, token_id)
    real(real32), contiguous, intent(out) :: out(:)
    type(ft_weight_2d_t), intent(in) :: emb
    integer(int32), intent(in) :: token_id

    select case (emb%ggml_type)
    case (GGML_TYPE_F32)
      call ft_embed_f32_ref(out, emb%f32, token_id)
    case (GGML_TYPE_F16)
      call ft_dequant_f16_row_ref(out, emb%raw, row_start(1, 2), emb%n_in, emb%is_le)
    case (GGML_TYPE_BF16)
      call ft_dequant_bf16_row_ref(out, emb%raw, row_start(1, 2), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q8_0)
      call ft_dequant_q8_0_row_ref(out, emb%raw, row_start(FT_QK8_0, FT_Q8_0_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q4_0)
      call ft_dequant_q4_0_row_ref(out, emb%raw, row_start(FT_QK4_0, FT_Q4_0_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q5_0)
      call ft_dequant_q5_0_row_ref(out, emb%raw, row_start(FT_QK5_0, FT_Q5_0_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q4_K)
      call ft_dequant_q4_k_row_ref(out, emb%raw, row_start(FT_QK_K, FT_Q4_K_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q5_K)
      call ft_dequant_q5_k_row_ref(out, emb%raw, row_start(FT_QK_K, FT_Q5_K_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q6_K)
      call ft_dequant_q6_k_row_ref(out, emb%raw, row_start(FT_QK_K, FT_Q6_K_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q3_K)
      call ft_dequant_q3_k_row_ref(out, emb%raw, row_start(FT_QK_K, FT_Q3_K_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_IQ4_XS)
      call ft_dequant_iq4_xs_row_ref(out, emb%raw, row_start(FT_QK_K, FT_IQ4_XS_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_IQ4_NL)
      call ft_dequant_iq4_nl_row_ref(out, emb%raw, row_start(FT_QK4_NL, FT_IQ4_NL_BYTES), emb%n_in, emb%is_le)
    case (GGML_TYPE_Q5_1)
      call ft_dequant_q5_1_row_ref(out, emb%raw, row_start(FT_QK4_NL, FT_Q5_1_BYTES), emb%n_in, emb%is_le)
    end select

  contains

    !> 1-based first byte of the token's row in the packed tensor.
    pure integer(int64) function row_start(block_len, block_bytes)
      integer, intent(in) :: block_len, block_bytes

      row_start = int(token_id, int64) * int(emb%n_in / block_len, int64) * int(block_bytes, int64) + 1_int64
    end function row_start

  end subroutine embed_row

  !> y = W x with the reference kernel for the stored weight type. Activation
  !> quantization scratch is local, so nothing here carries over between calls.
  pure subroutine matvec(y, w, x)
    real(real32), contiguous, intent(out) :: y(:)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:)
    real(real32), allocatable :: scales(:)
    integer(int8), allocatable :: act(:)
    integer(int32), allocatable :: bsums(:)

    select case (w%ggml_type)
    case (GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1)
      allocate (scales(w%n_in / FT_QK8_0), act(w%n_in))
      call ft_quantize_q8_0_ref(x, w%n_in, scales, act)
    case (GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS)
      allocate (scales(w%n_in / FT_QK_K), act(w%n_in), bsums(w%n_in / 16))
      call ft_quantize_q8_k_ref(x, w%n_in, scales, act, bsums)
    end select

    select case (w%ggml_type)
    case (GGML_TYPE_F32);  call ft_matvec_f32_ref(y, w%f32, x)
    case (GGML_TYPE_F16);  call ft_matvec_f16_ref(y, w%raw, w%n_in, w%n_out, w%is_le, x)
    case (GGML_TYPE_BF16); call ft_matvec_bf16_ref(y, w%raw, w%n_in, w%n_out, w%is_le, x)
    case (GGML_TYPE_Q8_0); call ft_matvec_q8_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    case (GGML_TYPE_Q4_0); call ft_matvec_q4_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    case (GGML_TYPE_Q5_0); call ft_matvec_q5_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    case (GGML_TYPE_Q4_K); call ft_matvec_q4_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act, bsums)
    case (GGML_TYPE_Q5_K); call ft_matvec_q5_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act, bsums)
    case (GGML_TYPE_Q6_K); call ft_matvec_q6_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    case (GGML_TYPE_Q3_K); call ft_matvec_q3_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    case (GGML_TYPE_IQ4_XS); call ft_matvec_iq4_xs_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    case (GGML_TYPE_IQ4_NL); call ft_matvec_iq4_nl_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    case (GGML_TYPE_Q5_1); call ft_matvec_q5_1_ref(y, w%raw, w%n_in, w%n_out, w%is_le, scales, act)
    end select
  end subroutine matvec

end module ft_trace_lab
