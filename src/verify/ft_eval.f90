!> Pure standard Fortran 2018 Math & AI Evaluation Workbench:
!>   - Teacher-forced perplexity, NLL, bits-per-byte, top-1/top-5 accuracy (ppl)
!>   - Next-token probability distribution, Shannon entropy, and layer-by-layer
!>     residual-stream logit lens (probs --logit-lens)
!>   - L2-normalized hidden-state embeddings & pairwise cosine similarity (embed)
!>   - Model-vs-model live logit divergence: max/RMS/cos/KL/JS/top-5 overlap (diff)
!>   - Build, compiler provenance, clock, F16 LUT, and STREAM diagnostics (doctor)
module ft_eval
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use, intrinsic :: iso_fortran_env, only: output_unit, numeric_storage_size, &
                                           character_storage_size
  use ft_kinds, only: int32, int64, real32, real64
  use ft_utf8, only: ft_terminal_text
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT, FT_ERR_UNSUPPORTED
  use ft_f16, only: ft_f16_init_lut, ft_f16_lut_ready, ft_f16_bits_to_f32_fast
  use ft_sha256, only: ft_compiler_version_str, ft_compiler_options_str
  use ft_utf8, only: ft_utf8_decode_strict
  use ft_kernels_ref, only: ft_rmsnorm_f32_ref
  use ft_kv_cache, only: FT_KV_F16, FT_KV_Q8_0, FT_KV_Q8_BLK, ft_kv_cache_t, ft_kv_cache_reset
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_forward, only: ft_gen_stats_t, ft_forward_token_ref, ft_prefill_ref, ft_project_hidden_to_logits
  use ft_speculative, only: ft_spec_stats_t
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_token_text, ft_tokenizer_encode
  use ft_bench, only: ft_stream_result_t, ft_stream_probe
  implicit none
  private

  public :: ft_ppl_result_t, ft_topk_entry_t, ft_prob_summary_t, &
            ft_logit_lens_row_t, ft_diff_result_t, ft_imatrix_layer_t
  public :: ft_eval_perplexity, ft_eval_probs, ft_eval_logit_lens, &
            ft_eval_embed, ft_embed_tokens, ft_cosine_sim_f32, ft_eval_diff_logits, &
            ft_eval_attn_map, ft_eval_imatrix, ft_json_escape, ft_json_real64, &
            ft_json_extract_string, ft_json_extract_id, &
            ft_json_format_run_object, &
            ft_print_ppl_report, ft_print_probs_report, &
            ft_print_logit_lens_report, ft_print_diff_report, &
            ft_print_attn_map_report, ft_print_imatrix_report, ft_print_doctor_report

  real(real64), parameter :: INV_LN2 = 1.44269504088896340736_real64

  type :: ft_ppl_result_t
    integer :: n_tokens_total = 0
    integer :: n_tokens_eval = 0
    integer :: n_windows = 0
    integer(int64) :: utf8_bytes = 0_int64
    real(real64) :: total_nll = 0.0_real64
    real(real64) :: mean_nll = 0.0_real64
    real(real64) :: perplexity = 0.0_real64
    real(real64) :: bpb = 0.0_real64
    real(real64) :: top1_acc = 0.0_real64
    real(real64) :: top5_acc = 0.0_real64
    real(real64) :: elapsed_secs = 0.0_real64
    real(real64) :: tok_per_s = 0.0_real64
  end type ft_ppl_result_t

  type :: ft_imatrix_layer_t
    integer :: layer_idx = 0
    integer :: n_samples = 0
    real(real64) :: mean_sq_energy = 0.0_real64
    real(real64) :: rms_act = 0.0_real64
    integer :: top_channel = 0
    real(real64) :: top_ch_rms = 0.0_real64
    real(real64) :: outlier_ratio = 0.0_real64
  end type ft_imatrix_layer_t

  type :: ft_topk_entry_t
    integer(int32) :: token_id = -1_int32
    real(real32) :: logit = 0.0_real32
    real(real64) :: prob = 0.0_real64
    real(real64) :: logprob = 0.0_real64
    real(real64) :: cum_prob = 0.0_real64
  end type ft_topk_entry_t

  type :: ft_prob_summary_t
    integer :: n_vocab = 0
    integer :: k = 0
    real(real64) :: entropy_bits = 0.0_real64
    real(real64) :: branching_factor = 0.0_real64
    real(real32) :: top1_margin = 0.0_real32
    real(real64) :: top1_prob = 0.0_real64
    real(real64) :: top5_mass = 0.0_real64
    type(ft_topk_entry_t), allocatable :: entries(:)
  end type ft_prob_summary_t

  type :: ft_logit_lens_row_t
    integer :: layer = 0
    integer(int32) :: top1_id = -1_int32
    real(real64) :: top1_prob = 0.0_real64
    real(real64) :: entropy_bits = 0.0_real64
    real(real64) :: kl_to_final = 0.0_real64
  end type ft_logit_lens_row_t

  type :: ft_diff_result_t
    integer :: n_vocab = 0
    real(real64) :: max_abs = 0.0_real64
    real(real64) :: rms = 0.0_real64
    real(real64) :: one_minus_cos = 0.0_real64
    real(real64) :: kl_ab = 0.0_real64
    real(real64) :: kl_ba = 0.0_real64
    real(real64) :: js_div = 0.0_real64
    integer(int32) :: top1_a = -1_int32
    integer(int32) :: top1_b = -1_int32
    real(real32) :: margin_a = 0.0_real32
    real(real32) :: margin_b = 0.0_real32
    logical :: top1_agree = .false.
    integer :: top5_overlap = 0
    real(real64) :: time_a = 0.0_real64
    real(real64) :: time_b = 0.0_real64
  end type ft_diff_result_t

contains

  !> Compute exact teacher-forced perplexity, NLL, bits-per-byte, and top-1/top-5
  !> accuracy over token_ids(1:N) with sliding-window stride for long sequences.
  subroutine ft_eval_perplexity(model, kv, ws, token_ids, utf8_bytes, res, status, &
                                stride, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: token_ids(:)
    integer(int64), intent(in) :: utf8_bytes
    type(ft_ppl_result_t), intent(out) :: res
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: stride
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_opt, do_par, do_det
    integer :: n_tok, win_ctx, step_s, win_start, win_end, score_from, i, pos0
    integer :: n_eval, n_top1, n_top5, v, rank_gt
    integer(int32) :: tgt
    integer(int64) :: c0, c1, crate
    real(real64) :: max_l, sum_e, lse, z_t, nll_i, tot_nll, dt

    n_tok = size(token_ids)
    if (n_tok < 2) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "perplexity requires at least 2 tokens")
      return
    end if
    win_ctx = kv%n_ctx
    if (win_ctx < 2) then
      status = ft_status_err(FT_ERR_LIMIT, "KV context must be at least 2 for perplexity")
      return
    end if

    step_s = max(1, win_ctx / 2)
    if (present(stride)) then
      if (stride >= 1 .and. stride <= win_ctx - 1) step_s = stride
    end if
    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    res = ft_ppl_result_t()
    res%n_tokens_total = n_tok
    res%utf8_bytes = max(utf8_bytes, 0_int64)

    n_eval = 0
    n_top1 = 0
    n_top5 = 0
    tot_nll = 0.0_real64

    call system_clock(c0, crate)

    win_start = 1
    score_from = 2
    do
      win_end = min(n_tok, win_start + win_ctx - 1)
      res%n_windows = res%n_windows + 1
      call ft_kv_cache_reset(kv)

      ! Prefill prefix tokens before (score_from - 1) without computing logits
      if (score_from - 1 > win_start) then
        call ft_prefill_ref(model, kv, ws, token_ids(win_start:score_from - 2), status, &
                            use_opt=do_opt, use_par=do_par, deterministic=do_det)
        if (.not. ft_is_ok(status)) return
      end if

      ! Evaluate positions i = max(win_start, score_from - 1) .. win_end - 1
      do i = max(win_start, score_from - 1), win_end - 1
        pos0 = i - win_start
        call ft_forward_token_ref(model, kv, ws, token_ids(i), pos0, status, &
                                  use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                  compute_logits=.true.)
        if (.not. ft_is_ok(status)) return

        tgt = token_ids(i + 1)
        if (tgt < 0_int32 .or. int(tgt) >= model%hp%n_vocab) then
          status = ft_status_err(FT_ERR_INVALID_ARG, "target token out of vocabulary range")
          return
        end if

        max_l = real(ws%logits(1), real64)
        do v = 2, model%hp%n_vocab
          if (real(ws%logits(v), real64) > max_l) max_l = real(ws%logits(v), real64)
        end do
        sum_e = 0.0_real64
        z_t = real(ws%logits(int(tgt) + 1), real64)
        rank_gt = 0
        do v = 1, model%hp%n_vocab
          sum_e = sum_e + exp(real(ws%logits(v), real64) - max_l)
          if (real(ws%logits(v), real64) > z_t) rank_gt = rank_gt + 1
        end do
        lse = max_l + log(sum_e)
        nll_i = lse - z_t
        tot_nll = tot_nll + nll_i
        n_eval = n_eval + 1
        if (rank_gt == 0) n_top1 = n_top1 + 1
        if (rank_gt < 5) n_top5 = n_top5 + 1
      end do

      if (win_end >= n_tok) exit
      score_from = win_end + 1
      win_start = max(1, score_from - (win_ctx - step_s))
      if (win_start > score_from - 1) win_start = score_from - 1
    end do

    call system_clock(c1)
    dt = 0.0_real64
    if (crate > 0_int64 .and. c1 > c0) dt = real(c1 - c0, real64) / real(crate, real64)

    res%n_tokens_eval = n_eval
    res%total_nll = tot_nll
    if (n_eval > 0) then
      res%mean_nll = tot_nll / real(n_eval, real64)
      res%perplexity = exp(min(res%mean_nll, 80.0_real64))
      res%top1_acc = real(n_top1, real64) / real(n_eval, real64)
      res%top5_acc = real(n_top5, real64) / real(n_eval, real64)
    end if
    if (res%utf8_bytes > 0_int64) then
      res%bpb = (tot_nll * INV_LN2) / real(res%utf8_bytes, real64)
    end if
    res%elapsed_secs = dt
    if (dt > 0.0_real64) res%tok_per_s = real(n_eval, real64) / dt

    status = ft_status_ok()
  end subroutine ft_eval_perplexity

  !> Compute exact next-token probabilities, Shannon entropy (bits), effective
  !> branching factor 2^H, top-1 margin, and top-K table from full-vocab logits.
  subroutine ft_eval_probs(logits, n_vocab, top_k, summary, status)
    real(real32), contiguous, intent(in) :: logits(:)
    integer, intent(in) :: n_vocab, top_k
    type(ft_prob_summary_t), intent(out) :: summary
    type(ft_status_t), intent(out) :: status
    integer :: k_eff, v, r, ins
    real(real64) :: max_l, sum_e, lse, p, ent, cum, top5_m
    real(real32), allocatable :: best_val(:)
    integer(int32), allocatable :: best_id(:)

    if (n_vocab <= 0 .or. size(logits) < n_vocab) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid logits length")
      return
    end if

    k_eff = max(1, min(top_k, n_vocab))
    if (k_eff < min(5, n_vocab)) then
      allocate (best_val(min(5, n_vocab)), best_id(min(5, n_vocab)))
    else
      allocate (best_val(k_eff), best_id(k_eff))
    end if
    best_val = -huge(1.0_real32)
    best_id = -1_int32

    max_l = -huge(1.0_real64)
    do v = 1, n_vocab
      if (ieee_is_finite(logits(v))) then
        if (real(logits(v), real64) > max_l) max_l = real(logits(v), real64)
      end if
    end do
    if (max_l <= -huge(1.0_real64) * 0.5_real64) max_l = 0.0_real64

    sum_e = 0.0_real64
    do v = 1, n_vocab
      if (ieee_is_finite(logits(v))) then
        sum_e = sum_e + exp(max(-700.0_real64, real(logits(v), real64) - max_l))
        if (best_id(size(best_val)) < 0_int32 .or. logits(v) > best_val(size(best_val))) then
          ins = size(best_val)
          do while (ins > 1)
            if (best_id(ins - 1) >= 0_int32) then
              if (logits(v) <= best_val(ins - 1)) exit
            end if
            best_val(ins) = best_val(ins - 1)
            best_id(ins) = best_id(ins - 1)
            ins = ins - 1
          end do
          best_val(ins) = logits(v)
          best_id(ins) = int(v - 1, int32)
        end if
      end if
    end do
    if (best_id(1) < 0_int32) then
      do ins = 1, size(best_val)
        best_val(ins) = -huge(1.0_real32)
        best_id(ins) = int(min(ins - 1, n_vocab - 1), int32)
      end do
    end if
    if (sum_e <= 0.0_real64) sum_e = 1.0_real64
    lse = max_l + log(sum_e)

    ent = 0.0_real64
    do v = 1, n_vocab
      if (ieee_is_finite(logits(v))) then
        p = exp(max(-700.0_real64, real(logits(v), real64) - lse))
        if (p > 1.0e-30_real64) ent = ent - p * (log(p) * INV_LN2)
      end if
    end do

    summary%n_vocab = n_vocab
    summary%k = k_eff
    summary%entropy_bits = ent
    summary%branching_factor = 2.0_real64 ** min(ent, 60.0_real64)
    if (size(best_val) >= 2) then
      summary%top1_margin = best_val(1) - best_val(2)
    else
      summary%top1_margin = 0.0_real32
    end if

    top5_m = 0.0_real64
    do r = 1, min(5, size(best_val))
      top5_m = top5_m + exp(real(best_val(r), real64) - lse)
    end do
    summary%top5_mass = top5_m

    allocate (summary%entries(k_eff))
    cum = 0.0_real64
    do r = 1, k_eff
      p = exp(real(best_val(r), real64) - lse)
      cum = cum + p
      summary%entries(r)%token_id = best_id(r)
      summary%entries(r)%logit = best_val(r)
      summary%entries(r)%prob = p
      summary%entries(r)%logprob = real(best_val(r), real64) - lse
      summary%entries(r)%cum_prob = cum
    end do
    summary%top1_prob = summary%entries(1)%prob

    deallocate (best_val, best_id)
    status = ft_status_ok()
  end subroutine ft_eval_probs

  !> Run logit-lens layer-by-layer introspection on the final token of prompt_ids:
  !> projects every layer's residual stream through output_norm + lm_head and
  !> computes top-1 token, confidence, entropy, and KL(p_final || p_layer).
  subroutine ft_eval_logit_lens(model, kv, ws, prompt_ids, rows, final_summary, status, &
                                top_k, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    type(ft_logit_lens_row_t), allocatable, intent(out) :: rows(:)
    type(ft_prob_summary_t), intent(out) :: final_summary
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: top_k
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_opt, do_par, do_det
    integer :: n_p, n_l, d, n_v, l, v, k_req
    real(real32), allocatable :: layer_states(:, :), layer_logits(:), final_logits(:)
    real(real64) :: max_f, sum_f, lse_f, max_l, sum_l, lse_l, p_f, p_l, ent, kl, best_v
    integer(int32) :: best_id

    n_p = size(prompt_ids)
    if (n_p <= 0 .or. n_p > kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt length out of active context range")
      return
    end if
    k_req = 10
    if (present(top_k)) k_req = max(1, top_k)
    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    call ft_kv_cache_reset(kv)
    if (n_p > 1) then
      call ft_prefill_ref(model, kv, ws, prompt_ids(1:n_p - 1), status, &
                          use_opt=do_opt, use_par=do_par, deterministic=do_det)
      if (.not. ft_is_ok(status)) return
    end if

    d = model%hp%n_embd
    n_l = model%hp%n_layers
    n_v = model%hp%n_vocab
    if (d <= 0 .or. n_l <= 0 .or. n_v <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid model dimensions for logit lens")
      return
    end if
    allocate (layer_states(d, n_l), layer_logits(n_v), final_logits(n_v), rows(n_l))
    final_logits = 0.0_real32
    layer_logits = 0.0_real32

    call ft_forward_token_ref(model, kv, ws, prompt_ids(n_p), n_p - 1, status, &
                              use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                              compute_logits=.true., layer_states=layer_states)
    if (.not. ft_is_ok(status)) then
      deallocate (layer_states, layer_logits, final_logits)
      return
    end if
    final_logits = ws%logits(1:n_v)

    call ft_eval_probs(final_logits, n_v, k_req, final_summary, status)
    if (.not. ft_is_ok(status)) then
      deallocate (layer_states, layer_logits, final_logits)
      return
    end if

    max_f = real(final_logits(1), real64)
    do v = 2, n_v
      if (real(final_logits(v), real64) > max_f) max_f = real(final_logits(v), real64)
    end do
    sum_f = 0.0_real64
    do v = 1, n_v
      sum_f = sum_f + exp(real(final_logits(v), real64) - max_f)
    end do
    lse_f = max_f + log(sum_f)

    do l = 1, n_l
      if (l == n_l) then
        layer_logits = final_logits
      else
        call ft_project_hidden_to_logits(model, ws, layer_states(:, l), layer_logits, status, &
                                         use_opt=do_opt, use_par=do_par)
        if (.not. ft_is_ok(status)) then
          deallocate (layer_states, layer_logits, final_logits)
          return
        end if
      end if

      max_l = real(layer_logits(1), real64)
      best_v = real(layer_logits(1), real64)
      best_id = 0_int32
      do v = 2, n_v
        if (real(layer_logits(v), real64) > max_l) max_l = real(layer_logits(v), real64)
        if (real(layer_logits(v), real64) > best_v) then
          best_v = real(layer_logits(v), real64)
          best_id = int(v - 1, int32)
        end if
      end do
      sum_l = 0.0_real64
      do v = 1, n_v
        sum_l = sum_l + exp(real(layer_logits(v), real64) - max_l)
      end do
      lse_l = max_l + log(sum_l)

      ent = 0.0_real64
      kl = 0.0_real64
      do v = 1, n_v
        p_l = exp(real(layer_logits(v), real64) - lse_l)
        p_f = exp(real(final_logits(v), real64) - lse_f)
        if (p_l > 1.0e-30_real64) ent = ent - p_l * (log(p_l) * INV_LN2)
        if (p_f > 1.0e-30_real64) then
          kl = kl + p_f * ((real(final_logits(v), real64) - lse_f) - &
                           (real(layer_logits(v), real64) - lse_l))
        end if
      end do

      rows(l)%layer = l
      rows(l)%top1_id = best_id
      rows(l)%top1_prob = exp(best_v - lse_l)
      rows(l)%entropy_bits = ent
      rows(l)%kl_to_final = max(0.0_real64, kl)
    end do

    deallocate (layer_states, layer_logits, final_logits)
    status = ft_status_ok()
  end subroutine ft_eval_logit_lens

  !> The tokens an embedding is made from: the text, with the begin and end
  !> tokens the file asks for.
  subroutine ft_embed_tokens(tok, text, ids, status)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: text
    integer(int32), allocatable, intent(out) :: ids(:)
    type(ft_status_t), intent(out) :: status

    call ft_tokenizer_encode(tok, text, tok%add_bos_default, .false., ids, status)
    if (ft_is_ok(status) .and. tok%add_eos_default) ids = [ids, tok%eos_id]
  end subroutine ft_embed_tokens

  !> Extract L2-normalized post-output_norm hidden-state embedding for token_ids.
  !> Pools as the file asks, or over the last token when it does not say.
  !> pool_mean chooses the mean or the last token instead.
  subroutine ft_eval_embed(model, kv, ws, token_ids, emb_out, status, &
                           pool_mean, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: token_ids(:)
    real(real32), allocatable, intent(out) :: emb_out(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: pool_mean, use_opt, use_par, deterministic
    logical :: do_mean, do_opt, do_par, do_det
    integer :: n_p, d, i
    real(real64), allocatable :: acc(:)
    real(real64) :: norm2, inv_n

    n_p = size(token_ids)
    if (n_p <= 0 .or. n_p > kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt length out of active context range")
      return
    end if

    do_mean = model%hp%pooling == 1
    if (present(pool_mean)) then
      do_mean = pool_mean
    else if (model%hp%pooling == 2 .or. model%hp%pooling == 4) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "the file asks for a kind of pooling this engine does not have")
      return
    end if
    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    d = model%hp%n_embd
    allocate (acc(d), emb_out(d))
    acc = 0.0_real64
    call ft_kv_cache_reset(kv)

    if (do_mean) then
      do i = 1, n_p
        call ft_forward_token_ref(model, kv, ws, token_ids(i), i - 1, status, &
                                  use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                  compute_logits=.false.)
        if (.not. ft_is_ok(status)) then
          deallocate (acc)
          return
        end if
        call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%output_norm, model%hp%rms_eps)
        acc(1:d) = acc(1:d) + real(ws%xb(1:d), real64)
      end do
      acc = acc / real(n_p, real64)
    else
      if (n_p > 1) then
        call ft_prefill_ref(model, kv, ws, token_ids(1:n_p - 1), status, &
                            use_opt=do_opt, use_par=do_par, deterministic=do_det)
        if (.not. ft_is_ok(status)) then
          deallocate (acc)
          return
        end if
      end if
      call ft_forward_token_ref(model, kv, ws, token_ids(n_p), n_p - 1, status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                compute_logits=.false.)
      if (.not. ft_is_ok(status)) then
        deallocate (acc)
        return
      end if
      call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%output_norm, model%hp%rms_eps)
      acc(1:d) = real(ws%xb(1:d), real64)
    end if

    norm2 = sqrt(sum(acc * acc))
    if (norm2 > 0.0_real64) then
      inv_n = 1.0_real64 / norm2
      emb_out = real(acc * inv_n, real32)
    else
      emb_out = 0.0_real32
    end if
    deallocate (acc)
    status = ft_status_ok()
  end subroutine ft_eval_embed

  !> Cosine similarity between two real32 vectors accumulated in real64.
  pure function ft_cosine_sim_f32(a, b, n) result(cs)
    real(real32), contiguous, intent(in) :: a(:), b(:)
    integer, intent(in) :: n
    real(real64) :: cs, dot_ab, na, nb
    integer :: i

    dot_ab = 0.0_real64
    na = 0.0_real64
    nb = 0.0_real64
    do i = 1, n
      dot_ab = dot_ab + real(a(i), real64) * real(b(i), real64)
      na = na + real(a(i), real64) * real(a(i), real64)
      nb = nb + real(b(i), real64) * real(b(i), real64)
    end do
    if (na > 0.0_real64 .and. nb > 0.0_real64) then
      cs = dot_ab / sqrt(na * nb)
    else
      cs = 0.0_real64
    end if
  end function ft_cosine_sim_f32

  !> Compare two full-vocabulary logit vectors with max/RMS/cos/KL/JS/top-5 overlap.
  subroutine ft_eval_diff_logits(logits_a, logits_b, n_vocab, time_a, time_b, res, status)
    real(real32), contiguous, intent(in) :: logits_a(:), logits_b(:)
    integer, intent(in) :: n_vocab
    real(real64), intent(in) :: time_a, time_b
    type(ft_diff_result_t), intent(out) :: res
    type(ft_status_t), intent(out) :: status
    type(ft_prob_summary_t) :: sa, sb
    integer :: v, ia, ib, ov
    real(real64) :: da, db, diff, max_d, sum_sq, dot_ab, na, nb
    real(real64) :: max_a, max_b, sum_a, sum_b, lse_a, lse_b
    real(real64) :: pa, pb, pm, kl_ab, kl_ba, js

    if (n_vocab <= 0 .or. size(logits_a) < n_vocab .or. size(logits_b) < n_vocab) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid logit vector sizes for diff")
      return
    end if

    call ft_eval_probs(logits_a, n_vocab, min(5, n_vocab), sa, status)
    if (.not. ft_is_ok(status)) return
    call ft_eval_probs(logits_b, n_vocab, min(5, n_vocab), sb, status)
    if (.not. ft_is_ok(status)) return

    max_d = 0.0_real64
    sum_sq = 0.0_real64
    dot_ab = 0.0_real64
    na = 0.0_real64
    nb = 0.0_real64
    max_a = real(logits_a(1), real64)
    max_b = real(logits_b(1), real64)

    do v = 1, n_vocab
      da = real(logits_a(v), real64)
      db = real(logits_b(v), real64)
      diff = abs(da - db)
      if (diff > max_d) max_d = diff
      sum_sq = sum_sq + diff * diff
      dot_ab = dot_ab + da * db
      na = na + da * da
      nb = nb + db * db
      if (da > max_a) max_a = da
      if (db > max_b) max_b = db
    end do

    sum_a = 0.0_real64
    sum_b = 0.0_real64
    do v = 1, n_vocab
      sum_a = sum_a + exp(real(logits_a(v), real64) - max_a)
      sum_b = sum_b + exp(real(logits_b(v), real64) - max_b)
    end do
    lse_a = max_a + log(sum_a)
    lse_b = max_b + log(sum_b)

    kl_ab = 0.0_real64
    kl_ba = 0.0_real64
    js = 0.0_real64
    do v = 1, n_vocab
      pa = exp(real(logits_a(v), real64) - lse_a)
      pb = exp(real(logits_b(v), real64) - lse_b)
      pm = 0.5_real64 * (pa + pb)
      if (pa > 1.0e-30_real64) then
        kl_ab = kl_ab + pa * ((real(logits_a(v), real64) - lse_a) - &
                              (real(logits_b(v), real64) - lse_b))
        if (pm > 1.0e-30_real64) js = js + 0.5_real64 * pa * log(pa / pm)
      end if
      if (pb > 1.0e-30_real64) then
        kl_ba = kl_ba + pb * ((real(logits_b(v), real64) - lse_b) - &
                              (real(logits_a(v), real64) - lse_a))
        if (pm > 1.0e-30_real64) js = js + 0.5_real64 * pb * log(pb / pm)
      end if
    end do

    ov = 0
    do ia = 1, sa%k
      do ib = 1, sb%k
        if (sa%entries(ia)%token_id == sb%entries(ib)%token_id) then
          ov = ov + 1
          exit
        end if
      end do
    end do

    res%n_vocab = n_vocab
    res%max_abs = max_d
    res%rms = sqrt(sum_sq / real(n_vocab, real64))
    if (na > 0.0_real64 .and. nb > 0.0_real64) then
      res%one_minus_cos = max(0.0_real64, 1.0_real64 - dot_ab / sqrt(na * nb))
    else
      res%one_minus_cos = 0.0_real64
    end if
    res%kl_ab = max(0.0_real64, kl_ab)
    res%kl_ba = max(0.0_real64, kl_ba)
    res%js_div = max(0.0_real64, js)
    res%top1_a = sa%entries(1)%token_id
    res%top1_b = sb%entries(1)%token_id
    res%margin_a = sa%top1_margin
    res%margin_b = sb%top1_margin
    res%top1_agree = (res%top1_a == res%top1_b)
    res%top5_overlap = ov
    res%time_a = time_a
    res%time_b = time_b

    status = ft_status_ok()
  end subroutine ft_eval_diff_logits

  !> Escape control characters for clean 80-column tabular token display.
  pure function escape_piece(raw) result(out)
    character(len=*), intent(in) :: raw
    character(len=:), allocatable :: out
    integer :: i, c
    character(len=2) :: esc

    out = ""
    do i = 1, len(raw)
      c = iachar(raw(i:i))
      if (c == 10) then
        out = out // "\n"
      else if (c == 13) then
        out = out // "\r"
      else if (c == 9) then
        out = out // "\t"
      else if (c < 32 .or. c == 127) then
        write (esc, '(z2.2)') c
        out = out // "\x" // esc
      else
        out = out // raw(i:i)
      end if
      if (len(out) >= 24) exit
    end do
    out = ft_terminal_text(out)
  end function escape_piece

  subroutine ft_print_ppl_report(model_name, mode_desc, res, unit)
    character(len=*), intent(in) :: model_name, mode_desc
    type(ft_ppl_result_t), intent(in) :: res
    integer, intent(in), optional :: unit
    integer :: u

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER PERPLEXITY & CROSS-ENTROPY EVALUATION"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  model          ", trim(model_name)
    write (u, '(a,a)') "  mode           ", trim(mode_desc)
    write (u, '(a,a)') "  compiler       ", trim(ft_compiler_version_str())
    write (u, '(a,i0,a,i0,a,i0,a,i0)') "  tokens         total=", res%n_tokens_total, &
      "  evaluated=", res%n_tokens_eval, "  windows=", res%n_windows, &
      "  bytes=", res%utf8_bytes
    write (u, '(a,f10.4,a,f10.5,a,f10.5)') "  perplexity     ", res%perplexity, &
      "   mean_nll=", res%mean_nll, " nats   bpb=", res%bpb
    write (u, '(a,f6.2,a,f6.2,a,f8.2,a)') "  accuracy       top1=", res%top1_acc * 100.0_real64, &
      "%   top5=", res%top5_acc * 100.0_real64, "%   speed=", res%tok_per_s, " tok/s"
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_ppl_report

  subroutine ft_print_probs_report(model_name, tok, summary, unit)
    character(len=*), intent(in) :: model_name
    type(ft_tokenizer_t), intent(in) :: tok
    type(ft_prob_summary_t), intent(in) :: summary
    integer, intent(in), optional :: unit
    integer :: u, r
    character(len=:), allocatable :: raw_tok, ptxt
    type(ft_status_t) :: st

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER NEXT-TOKEN PROBABILITY INSPECTOR"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  model          ", trim(model_name)
    write (u, '(a,f8.4,a,f8.2,a,f8.4,a,f6.2,a)') "  distribution   H=", summary%entropy_bits, &
      " bits   2^H=", summary%branching_factor, "   margin=", summary%top1_margin, &
      "   top5=", summary%top5_mass * 100.0_real64, "%"
    write (u, '(a)') repeat("-", 78)
    write (u, '(a)') "  rank      id  piece                      logit     prob%    logprob    cum%"
    write (u, '(a)') repeat("-", 78)
    do r = 1, summary%k
      call ft_tokenizer_token_text(tok, summary%entries(r)%token_id, raw_tok, st)
      ptxt = escape_piece(raw_tok)
      write (u, '(i6,2x,i6,2x,a24,2x,f8.3,2x,f7.2,2x,f9.4,2x,f6.2)') &
        r, summary%entries(r)%token_id, ptxt, summary%entries(r)%logit, &
        summary%entries(r)%prob * 100.0_real64, summary%entries(r)%logprob, &
        summary%entries(r)%cum_prob * 100.0_real64
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_probs_report

  subroutine ft_print_logit_lens_report(tok, rows, unit)
    type(ft_tokenizer_t), intent(in) :: tok
    type(ft_logit_lens_row_t), intent(in) :: rows(:)
    integer, intent(in), optional :: unit
    integer :: u, i
    character(len=:), allocatable :: raw_tok, ptxt
    type(ft_status_t) :: st

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') "LOGIT LENS (PER-LAYER RESIDUAL STREAM -> OUTPUT_NORM + LM_HEAD)"
    write (u, '(a)') repeat("-", 78)
    write (u, '(a)') "  layer     id  top-1 piece                prob%    H(bits)   KL(final||L)"
    write (u, '(a)') repeat("-", 78)
    do i = 1, size(rows)
      call ft_tokenizer_token_text(tok, rows(i)%top1_id, raw_tok, st)
      ptxt = escape_piece(raw_tok)
      write (u, '(i7,2x,i6,2x,a24,2x,f6.2,2x,f8.3,2x,es12.4)') &
        rows(i)%layer, rows(i)%top1_id, ptxt, rows(i)%top1_prob * 100.0_real64, &
        rows(i)%entropy_bits, rows(i)%kl_to_final
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_logit_lens_report

  subroutine ft_print_diff_report(name_a, name_b, tok_a, res, unit)
    character(len=*), intent(in) :: name_a, name_b
    type(ft_tokenizer_t), intent(in) :: tok_a
    type(ft_diff_result_t), intent(in) :: res
    integer, intent(in), optional :: unit
    integer :: u
    character(len=:), allocatable :: raw_a, raw_b, pa, pb, agree_s
    type(ft_status_t) :: st

    u = output_unit
    if (present(unit)) u = unit
    call ft_tokenizer_token_text(tok_a, res%top1_a, raw_a, st)
    call ft_tokenizer_token_text(tok_a, res%top1_b, raw_b, st)
    pa = escape_piece(raw_a)
    pb = escape_piece(raw_b)
    if (res%top1_agree) then
      agree_s = "MATCH"
    else
      agree_s = "DIFFER"
    end if

    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER MODEL-VS-MODEL LOGIT DIFF"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  model A        ", trim(name_a)
    write (u, '(a,a)') "  model B        ", trim(name_b)
    write (u, '(a,i0)') "  vocab_size     ", res%n_vocab
    write (u, '(a,es11.4,a,es11.4,a,es11.4)') "  logit error    max|d|=", res%max_abs, &
      "   RMS=", res%rms, "   1-cos=", res%one_minus_cos
    write (u, '(a,es11.4,a,es11.4,a,es11.4)') "  divergence     KL(A||B)=", res%kl_ab, &
      "   KL(B||A)=", res%kl_ba, "   JS=", res%js_div
    write (u, '(a,a,a,i0,a)') "  agreement      top1=", agree_s, "   top5_overlap=", res%top5_overlap, "/5"
    write (u, '(a,i0,a,a,a,f7.3,a,f8.3,a)') "  top1 A         id=", res%top1_a, &
      " '", pa, "'   margin=", res%margin_a, "   prefill=", res%time_a * 1000.0_real64, " ms"
    write (u, '(a,i0,a,a,a,f7.3,a,f8.3,a)') "  top1 B         id=", res%top1_b, &
      " '", pb, "'   margin=", res%margin_b, "   prefill=", res%time_b * 1000.0_real64, " ms"
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_diff_report

  subroutine ft_print_doctor_report(unit)
    integer, intent(in), optional :: unit
    type(ft_stream_result_t) :: sr
    type(ft_status_t) :: st
    integer :: u
    integer(int64) :: crate
    character(len=:), allocatable :: cver, copts

    u = output_unit
    if (present(unit)) u = unit
    call ft_f16_init_lut()
    call system_clock(count_rate=crate)
    call ft_stream_probe(262144_int64, 5, sr, st)
    cver = ft_compiler_version_str()
    copts = ft_compiler_options_str()

    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER ENVIRONMENT & BUILD DOCTOR (100% STANDARD FORTRAN 2018)"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  compiler       ", trim(cver)
    write (u, '(a,a)') "  flags          ", trim(copts)
    write (u, '(a,i0,a,i0,a)') "  storage        numeric=", numeric_storage_size, &
      " bits   char=", character_storage_size, " bits"
    write (u, '(a,i0,a,f6.1,a)') "  clock          rate=", crate, " Hz   res=", sr%clock_res_ns, " ns"
    write (u, '(a,f7.2,a,f7.2,a)') "  STREAM probe   copy=", sr%copy_gb_s, " GB/s   triad=", sr%triad_gb_s, " GB/s"
    write (u, '(a,l1,a)') "  F16 LUT        ready=", ft_f16_lut_ready, " (65,536 binary16 entries)"
    write (u, '(a)') "  architectures  llama, qwen2, qwen3 (QK-Norm), qwen35, qwen35moe, smollm3 (NoPE), olmo2, olmoe, qwen3moe"
    write (u, '(a)') "  quant_formats  F32, F16, BF16, Q8_0, Q4_0, Q5_0, Q5_1, Q3_K to Q6_K, IQ4_XS, IQ4_NL; " // &
      "KV: F32, F16, Q8_0; Safetensors"
    write (u, '(a)') "  language_rule  Fortran 2018 only (0 C, 0 OpenMP pragmas, 0 dependencies, 0 network)"
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_doctor_report

  !> Compute exact causal attention weight matrix attn_mat(i, j) (1 <= i,j <= N)
  !> at layer_idx (1..n_layers) for head_idx (0 = mean across all heads, 1..H = single head).
  subroutine ft_eval_attn_map(model, kv, ws, prompt_ids, layer_idx, head_idx, attn_mat, &
                              status, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: layer_idx, head_idx
    real(real32), allocatable, intent(out) :: attn_mat(:, :)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_opt, do_par, do_det
    integer :: n_p, n_h, n_kv, d_h, g_sz, h_lo, h_hi, i, j, h, kv_h, q_off, k, win_s, slot, full
    character(len=96) :: note
    real(real32), allocatable :: q_all(:, :)
    real(real64), allocatable :: sc(:)
    real(real64) :: inv_sqrt_d, dot_qk, vmax, s_exp, kv_v, w_scale
    integer(int32) :: bits16

    n_p = size(prompt_ids)
    if (n_p <= 0 .or. n_p > kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt length out of active context range")
      return
    end if
    if (layer_idx < 1 .or. layer_idx > model%hp%n_layers) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "layer_idx out of range")
      return
    end if
    if (model%layers(layer_idx)%is_recurrent) then
      full = 1
      do while (model%layers(full)%is_recurrent)
        full = full + 1
      end do
      write (note, '(a,i0,a,i0)') "layer ", layer_idx, " has linear attention and no attention pattern, try layer ", full
      status = ft_status_err(FT_ERR_UNSUPPORTED, trim(note))
      return
    end if
    slot = model%layers(layer_idx)%slot
    n_h = model%hp%n_heads
    n_kv = model%hp%n_kv_heads
    d_h = model%hp%d_head
    if (head_idx < 0 .or. head_idx > n_h) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "head_idx out of range (0 = mean, 1..n_heads)")
      return
    end if

    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    call ft_kv_cache_reset(kv)
    allocate (q_all(ws%q_dim, n_p), attn_mat(n_p, n_p), sc(n_p))
    attn_mat = 0.0_real32

    do i = 1, n_p
      call ft_forward_token_ref(model, kv, ws, prompt_ids(i), i - 1, status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                compute_logits=.false., capture_q_layer=layer_idx, &
                                q_capture=q_all(:, i))
      if (.not. ft_is_ok(status)) then
        deallocate (q_all, sc)
        return
      end if
    end do

    if (head_idx == 0) then
      h_lo = 1; h_hi = n_h
      w_scale = 1.0_real64 / real(n_h, real64)
    else
      h_lo = head_idx; h_hi = head_idx
      w_scale = 1.0_real64
    end if
    g_sz = n_h / n_kv
    inv_sqrt_d = 1.0_real64 / sqrt(real(d_h, real64))

    do i = 1, n_p
      win_s = 1
      if (model%layers(layer_idx)%swa_window > 0) then
        win_s = max(1, i - model%layers(layer_idx)%swa_window + 1)
      end if
      do h = h_lo, h_hi
        kv_h = (h - 1) / g_sz + 1
        q_off = (h - 1) * d_h
        vmax = -huge(1.0_real64)
        do j = win_s, i
          dot_qk = 0.0_real64
          if (kv%kv_type == FT_KV_Q8_0) then
            do k = 1, d_h
              bits16 = iand(int(kv%k_q8_sc((k - 1) / FT_KV_Q8_BLK + 1, kv_h, j, slot), int32), 65535_int32)
              kv_v = real(kv%k_q8(k, kv_h, j, slot), real64) * real(ft_f16_bits_to_f32_fast(bits16), real64)
              dot_qk = dot_qk + real(q_all(q_off + k, i), real64) * kv_v
            end do
          else if (kv%kv_type == FT_KV_F16) then
            do k = 1, d_h
              bits16 = iand(int(kv%k_f16(k, kv_h, j, slot), int32), 65535_int32)
              kv_v = real(ft_f16_bits_to_f32_fast(bits16), real64)
              dot_qk = dot_qk + real(q_all(q_off + k, i), real64) * kv_v
            end do
          else
            do k = 1, d_h
              dot_qk = dot_qk + real(q_all(q_off + k, i), real64) * real(kv%k(k, kv_h, j, slot), real64)
            end do
          end if
          sc(j) = dot_qk * inv_sqrt_d
          if (sc(j) > vmax) vmax = sc(j)
        end do
        s_exp = 0.0_real64
        do j = win_s, i
          sc(j) = exp(sc(j) - vmax)
          s_exp = s_exp + sc(j)
        end do
        do j = win_s, i
          attn_mat(i, j) = attn_mat(i, j) + real((sc(j) / s_exp) * w_scale, real32)
        end do
      end do
    end do

    deallocate (q_all, sc)
    status = ft_status_ok()
  end subroutine ft_eval_attn_map

  !> Print causal attention weight ASCII heatmap and per-token top-attended source.
  subroutine ft_print_attn_map_report(model_name, tok, prompt_ids, layer_idx, head_idx, attn_mat, unit)
    character(len=*), intent(in) :: model_name
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: prompt_ids(:)
    integer, intent(in) :: layer_idx, head_idx
    real(real32), intent(in) :: attn_mat(:, :)
    integer, intent(in), optional :: unit
    character(len=10), parameter :: SHADE = " .:-=+*#%@"
    integer :: u, n_p, i, j, lvl, best_j
    real(real64) :: ent, p, best_p
    character(len=:), allocatable :: raw_tok, ptxt, src_tok, stxt
    type(ft_status_t) :: st

    u = output_unit
    if (present(unit)) u = unit
    n_p = size(prompt_ids)
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER CAUSAL ATTENTION HEATMAP (PURE FORTRAN 2018)"
    write (u, '(a)') repeat("=", 78)
    if (head_idx == 0) then
      write (u, '(a,a,a,i0,a)') "  model          ", trim(model_name), "   layer=", layer_idx, "   head=mean"
    else
      write (u, '(a,a,a,i0,a,i0)') "  model          ", trim(model_name), "   layer=", layer_idx, "   head=", head_idx
    end if
    write (u, '(a)') "  scale          ' '=0%  '.'=10%  ':'=20%  '-'=30%  '='=40%  '+'=50%  '*'=60%  '#'=75%  '@'=90%+"
    write (u, '(a)') repeat("-", 78)
    do i = 1, n_p
      call ft_tokenizer_token_text(tok, prompt_ids(i), raw_tok, st)
      ptxt = escape_piece(raw_tok)
      if (len(ptxt) > 12) ptxt = ptxt(1:12)
      best_j = 1; best_p = -1.0_real64; ent = 0.0_real64
      do j = 1, i
        p = real(attn_mat(i, j), real64)
        if (p > best_p) then
          best_p = p; best_j = j
        end if
        if (p > 1.0e-30_real64) ent = ent - p * (log(p) * INV_LN2)
      end do
      call ft_tokenizer_token_text(tok, prompt_ids(best_j), src_tok, st)
      stxt = escape_piece(src_tok)
      if (len(stxt) > 10) stxt = stxt(1:10)
      write (u, '(i3,1x,a12,1x,"|")', advance='no') i, ptxt
      do j = 1, min(n_p, 24)
        if (j > i) then
          write (u, '(a)', advance='no') " "
        else
          lvl = min(10, max(1, int(attn_mat(i, j) * 9.99_real32) + 1))
          write (u, '(a)', advance='no') SHADE(lvl:lvl)
        end if
      end do
      write (u, '(a,f5.2,a,i0,a,a,a,f5.1,a)') "| H=", ent, " top=[", best_j, ":", stxt, " ", best_p * 100.0_real64, "%]"
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_attn_map_report

  !> Escape arbitrary text into a strict O(N) RFC 8259 JSON string body.
  !> Validates multi-byte UTF-8 sequences via ft_utf8_decode_strict and replaces
  !> invalid bytes with \ufffd so untrusted/binary text always emits valid JSON.
  pure function ft_json_escape(text) result(out)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: out
    integer :: i, n, out_len, pos, c, step_i
    integer(int32) :: cp, step32
    logical :: valid
    character(len=16), parameter :: HEX = "0123456789abcdef"

    n = len(text)
    out_len = 0
    i = 1
    do while (i <= n)
      c = iachar(text(i:i))
      if (c == 34 .or. c == 92 .or. c == 8 .or. c == 12 .or. &
          c == 10 .or. c == 13 .or. c == 9) then
        out_len = out_len + 2
        i = i + 1
      else if (c < 32 .or. c == 127) then
        out_len = out_len + 6
        i = i + 1
      else if (c < 128) then
        out_len = out_len + 1
        i = i + 1
      else
        call ft_utf8_decode_strict(text, i, cp, step32, valid)
        step_i = max(1, int(step32))
        if (valid) then
          out_len = out_len + step_i
          i = i + step_i
        else
          out_len = out_len + 6
          i = i + 1
        end if
      end if
    end do

    allocate (character(len=out_len) :: out)
    pos = 0
    i = 1
    do while (i <= n)
      c = iachar(text(i:i))
      if (c == 34) then
        out(pos + 1:pos + 2) = '\"'; pos = pos + 2; i = i + 1
      else if (c == 92) then
        out(pos + 1:pos + 2) = '\\'; pos = pos + 2; i = i + 1
      else if (c == 8) then
        out(pos + 1:pos + 2) = '\b'; pos = pos + 2; i = i + 1
      else if (c == 12) then
        out(pos + 1:pos + 2) = '\f'; pos = pos + 2; i = i + 1
      else if (c == 10) then
        out(pos + 1:pos + 2) = '\n'; pos = pos + 2; i = i + 1
      else if (c == 13) then
        out(pos + 1:pos + 2) = '\r'; pos = pos + 2; i = i + 1
      else if (c == 9) then
        out(pos + 1:pos + 2) = '\t'; pos = pos + 2; i = i + 1
      else if (c < 32 .or. c == 127) then
        out(pos + 1:pos + 4) = '\u00'
        out(pos + 5:pos + 5) = HEX(c / 16 + 1:c / 16 + 1)
        out(pos + 6:pos + 6) = HEX(mod(c, 16) + 1:mod(c, 16) + 1)
        pos = pos + 6
        i = i + 1
      else if (c < 128) then
        out(pos + 1:pos + 1) = text(i:i)
        pos = pos + 1
        i = i + 1
      else
        call ft_utf8_decode_strict(text, i, cp, step32, valid)
        step_i = max(1, int(step32))
        if (valid) then
          out(pos + 1:pos + step_i) = text(i:i + step_i - 1)
          pos = pos + step_i
          i = i + step_i
        else
          out(pos + 1:pos + 6) = '\ufffd'
          pos = pos + 6
          i = i + 1
        end if
      end if
    end do
  end function ft_json_escape

  !> Decode one JSON string literal starting at opening quote js(start_q:start_q).
  !> Returns unescaped string in out_str, closing quote index end_q, and ok=.true.
  !> Strictly O(N) using a single pre-allocated buffer.
  pure subroutine scan_json_string_token(js, start_q, out_str, end_q, ok)
    character(len=*), intent(in) :: js
    integer, intent(in) :: start_q
    character(len=:), allocatable, intent(out) :: out_str
    integer, intent(out) :: end_q
    logical, intent(out) :: ok
    character(len=:), allocatable :: buf
    integer :: n, i, pos, h1, h2, h3, h4, code_v
    character(len=1) :: ch

    ok = .false.
    end_q = start_q
    out_str = ""
    n = len(js)
    if (start_q < 1 .or. start_q > n) return
    if (js(start_q:start_q) /= '"') return

    allocate (character(len=max(1, n - start_q)) :: buf)
    pos = 0
    i = start_q + 1
    do while (i <= n)
      ch = js(i:i)
      if (ch == '"') then
        out_str = buf(1:pos)
        end_q = i
        ok = .true.
        return
      else if (ch == '\') then
        if (i + 1 > n) return
        ch = js(i + 1:i + 1)
        select case (ch)
        case ('n');  pos = pos + 1; buf(pos:pos) = char(10); i = i + 2
        case ('r');  pos = pos + 1; buf(pos:pos) = char(13); i = i + 2
        case ('t');  pos = pos + 1; buf(pos:pos) = char(9);  i = i + 2
        case ('b');  pos = pos + 1; buf(pos:pos) = char(8);  i = i + 2
        case ('f');  pos = pos + 1; buf(pos:pos) = char(12); i = i + 2
        case ('"');  pos = pos + 1; buf(pos:pos) = '"';      i = i + 2
        case ('\');  pos = pos + 1; buf(pos:pos) = '\';      i = i + 2
        case ('/');  pos = pos + 1; buf(pos:pos) = '/';      i = i + 2
        case ('u')
          if (i + 5 > n) return
          h1 = json_hex_val(js(i + 2:i + 2))
          h2 = json_hex_val(js(i + 3:i + 3))
          h3 = json_hex_val(js(i + 4:i + 4))
          h4 = json_hex_val(js(i + 5:i + 5))
          if (h1 < 0 .or. h2 < 0 .or. h3 < 0 .or. h4 < 0) return
          code_v = ((h1 * 16 + h2) * 16 + h3) * 16 + h4
          if (code_v >= 0 .and. code_v <= 127) then
            pos = pos + 1; buf(pos:pos) = char(code_v)
          else
            pos = pos + 1; buf(pos:pos) = '?'
          end if
          i = i + 6
        case default
          return
        end select
      else
        if (iachar(ch) < 32) return
        pos = pos + 1
        buf(pos:pos) = ch
        i = i + 1
      end if
    end do
  end subroutine scan_json_string_token

  pure integer function json_hex_val(ch) result(v)
    character(len=1), intent(in) :: ch
    integer :: c
    c = iachar(ch)
    if (c >= iachar('0') .and. c <= iachar('9')) then
      v = c - iachar('0')
    else if (c >= iachar('a') .and. c <= iachar('f')) then
      v = 10 + c - iachar('a')
    else if (c >= iachar('A') .and. c <= iachar('F')) then
      v = 10 + c - iachar('A')
    else
      v = -1
    end if
  end function json_hex_val

  pure subroutine skip_json_ws(js, idx)
    character(len=*), intent(in) :: js
    integer, intent(inout) :: idx
    integer :: n
    character(len=1) :: c
    n = len(js)
    do while (idx <= n)
      c = js(idx:idx)
      if (c /= ' ' .and. c /= char(9) .and. c /= char(10) .and. c /= char(13)) exit
      idx = idx + 1
    end do
  end subroutine skip_json_ws

  !> String-aware O(N) JSON string field extractor (immune to key smuggling
  !> inside string values). Matches only genuine object keys followed by ':'.
  !> Optional target_depth restricts matching to a specific nesting depth
  !> (e.g. target_depth=1 for top-level JSON-RPC fields).
  pure subroutine ft_json_extract_string(js, key, val, found, target_depth)
    character(len=*), intent(in) :: js, key
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    integer, intent(in), optional :: target_depth
    character(len=:), allocatable :: tok_s
    integer :: n, i, j, k, depth
    logical :: ok, depth_ok
    character(len=1) :: c

    found = .false.
    val = ""
    n = len(js)
    depth = 0
    i = 1
    do while (i <= n)
      c = js(i:i)
      if (c == '{' .or. c == '[') then
        depth = depth + 1
        i = i + 1
      else if (c == '}' .or. c == ']') then
        depth = max(0, depth - 1)
        i = i + 1
      else if (c == '"') then
        call scan_json_string_token(js, i, tok_s, j, ok)
        if (.not. ok) return
        k = j + 1
        call skip_json_ws(js, k)
        if (k <= n) then
          if (js(k:k) == ':') then
            depth_ok = (depth >= 1)
            if (present(target_depth)) depth_ok = (depth == target_depth)
            if (depth_ok .and. tok_s == trim(key)) then
              k = k + 1
              call skip_json_ws(js, k)
              if (k <= n) then
                if (js(k:k) == '"') then
                  call scan_json_string_token(js, k, val, j, ok)
                  if (ok) found = .true.
                  return
                end if
              end if
            end if
            i = k + 1
            cycle
          end if
        end if
        i = j + 1
      else
        i = i + 1
      end if
    end do
  end subroutine ft_json_extract_string

  !> String-aware O(N) JSON-RPC top-level "id" extractor (depth == 1 only).
  !> Safely unescapes and re-escapes string IDs (zero double-escaping), accepts
  !> null, and validates strict RFC 8259 numeric IDs (rejecting bare "-" and
  !> leading zeros like "01").
  pure subroutine ft_json_extract_id(js, id_json, has_id)
    character(len=*), intent(in) :: js
    character(len=:), allocatable, intent(out) :: id_json
    logical, intent(out) :: has_id
    character(len=:), allocatable :: tok_s, val_s
    integer :: n, i, j, k, v0, v1, depth, dig_start
    logical :: ok, ok_num
    character(len=1) :: c

    id_json = "null"
    has_id = .false.
    n = len(js)
    depth = 0
    i = 1
    do while (i <= n)
      c = js(i:i)
      if (c == '{' .or. c == '[') then
        depth = depth + 1
        i = i + 1
      else if (c == '}' .or. c == ']') then
        depth = max(0, depth - 1)
        i = i + 1
      else if (c == '"') then
        call scan_json_string_token(js, i, tok_s, j, ok)
        if (.not. ok) return
        k = j + 1
        call skip_json_ws(js, k)
        if (k <= n) then
          if (js(k:k) == ':') then
            if (depth == 1 .and. tok_s == "id") then
              k = k + 1
              call skip_json_ws(js, k)
              if (k > n) return
              if (js(k:k) == '"') then
                call scan_json_string_token(js, k, val_s, j, ok)
                if (ok) then
                  id_json = '"' // ft_json_escape(val_s) // '"'
                  has_id = .true.
                end if
                return
              else if (k + 3 <= n) then
                if (js(k:k + 3) == "null") then
                  if (k + 4 > n) then
                    id_json = "null"; has_id = .true.; return
                  else
                    c = js(k + 4:k + 4)
                    if (c == ',' .or. c == '}' .or. c == ' ' .or. &
                        c == char(9) .or. c == char(10) .or. c == char(13)) then
                      id_json = "null"; has_id = .true.; return
                    end if
                  end if
                end if
              end if
              ! Strict RFC 8259 integer/number ID
              v0 = k
              v1 = v0
              do while (v1 <= n)
                c = js(v1:v1)
                if (c == ',' .or. c == '}' .or. c == ']' .or. c == ' ' .or. &
                    c == char(9) .or. c == char(10) .or. c == char(13)) exit
                v1 = v1 + 1
              end do
              v1 = v1 - 1
              if (v1 >= v0) then
                dig_start = v0
                if (js(dig_start:dig_start) == '-') dig_start = dig_start + 1
                ok_num = (dig_start <= v1)
                if (ok_num) then
                  ! Reject leading zeros (e.g. 01, -01)
                  if (js(dig_start:dig_start) == '0' .and. dig_start < v1) ok_num = .false.
                end if
                if (ok_num) then
                  do j = dig_start, v1
                    if (js(j:j) < '0' .or. js(j:j) > '9') then
                      ok_num = .false.; exit
                    end if
                  end do
                end if
                if (ok_num) then
                  id_json = js(v0:v1)
                  has_id = .true.
                end if
              end if
              return
            end if
            i = k + 1
            cycle
          end if
        end if
        i = j + 1
      else
        i = i + 1
      end if
    end do
  end subroutine ft_json_extract_id

  !> Format a real64 value as a strict RFC 8259 section 6 JSON number (or "null"
  !> for nonfinite NaN / +-Inf values). Never overflows fixed field widths,
  !> never emits leading '.' without '0', and trims redundant trailing zeros.
  pure function ft_json_real64(val) result(out)
    real(real64), intent(in) :: val
    character(len=:), allocatable :: out
    character(len=64) :: buf
    character(len=:), allocatable :: s, mant, exp_s
    real(real64) :: av
    integer :: epos, k, n, sign_pos

    if (.not. ieee_is_finite(val)) then
      out = "null"
      return
    end if

    av = abs(val)
    if (av <= 0.0_real64) then
      out = "0"
      return
    end if

    if (av >= 1.0e-4_real64 .and. av < 1.0e12_real64) then
      write (buf, '(f32.6)') val
      s = trim(adjustl(buf))
      if (len(s) > 0) then
        if (s(1:1) == '.') then
          s = "0" // s
        else if (len(s) >= 2) then
          if (s(1:2) == '-.') s = "-0." // s(3:)
        end if
      end if
      if (index(s, '.') > 0) then
        k = len(s)
        do while (k > 1 .and. s(k:k) == '0')
          k = k - 1
        end do
        if (s(k:k) == '.') k = k - 1
        s = s(1:k)
      end if
      if (s == "-0" .or. len(s) == 0) s = "0"
      out = s
    else
      write (buf, '(es24.15e3)') val
      s = trim(adjustl(buf))
      epos = index(s, 'E')
      if (epos == 0) epos = index(s, 'e')
      if (epos <= 1) then
        out = "null"
        return
      end if
      mant = s(1:epos - 1)
      if (index(mant, '.') > 0) then
        k = len(mant)
        do while (k > 1 .and. mant(k:k) == '0')
          k = k - 1
        end do
        if (mant(k:k) == '.') k = k - 1
        mant = mant(1:k)
      end if
      exp_s = s(epos + 1:)
      sign_pos = 1
      if (len(exp_s) > 0) then
        if (exp_s(1:1) == '+' .or. exp_s(1:1) == '-') sign_pos = 2
      end if
      n = len(exp_s)
      k = sign_pos
      do while (k < n)
        if (exp_s(k:k) /= '0') exit
        k = k + 1
      end do
      if (n == 0 .or. k > n) then
        out = mant // "e0"
      else if (sign_pos == 2) then
        if (exp_s(1:1) == '-') then
          out = mant // "e-" // exp_s(k:n)
        else
          out = mant // "e" // exp_s(k:n)
        end if
      else
        out = mant // "e" // exp_s(k:n)
      end if
    end if
  end function ft_json_real64

  !> Build the generic CLI run --json object (ordinary or draft speculative)
  !> using strict RFC 8259 escaping and overflow-free number serialization.
  pure function ft_json_format_run_object(model_name, arch, prompt_text, continuation, &
                                          n_prompt, gstats, has_draft, sstats) result(out)
    character(len=*), intent(in) :: model_name, arch, prompt_text, continuation
    integer, intent(in) :: n_prompt
    type(ft_gen_stats_t), intent(in) :: gstats
    logical, intent(in) :: has_draft
    type(ft_spec_stats_t), intent(in), optional :: sstats
    character(len=:), allocatable :: out
    character(len=32) :: s_np, s_nc, s_ng, s_dr, s_ac
    real(real64) :: ttft_ms, acc_r

    write (s_np, '(i0)') n_prompt
    write (s_nc, '(i0)') gstats%n_cached
    write (s_ng, '(i0)') gstats%n_generated
    ttft_ms = gstats%ttft_secs * 1000.0_real64

    if (has_draft .and. present(sstats)) then
      write (s_dr, '(i0)') sstats%n_drafted
      write (s_ac, '(i0)') sstats%n_accepted
      acc_r = sstats%accept_rate
      out = '{"model":"' // ft_json_escape(model_name) // &
            '","arch":"' // ft_json_escape(arch) // &
            '","prompt":"' // ft_json_escape(prompt_text) // &
            '","continuation":"' // ft_json_escape(continuation) // &
            '","prompt_tokens":' // trim(s_np) // &
            ',"cached_tokens":' // trim(s_nc) // &
            ',"generated_tokens":' // trim(s_ng) // &
            ',"ttft_ms":' // ft_json_real64(ttft_ms) // &
            ',"prefill_tok_s":' // ft_json_real64(gstats%prefill_tok_s) // &
            ',"decode_tok_s":' // ft_json_real64(gstats%decode_tok_s) // &
            ',"spec_drafted":' // trim(s_dr) // &
            ',"spec_accepted":' // trim(s_ac) // &
            ',"spec_accept_rate":' // ft_json_real64(acc_r) // '}'
    else
      out = '{"model":"' // ft_json_escape(model_name) // &
            '","arch":"' // ft_json_escape(arch) // &
            '","prompt":"' // ft_json_escape(prompt_text) // &
            '","continuation":"' // ft_json_escape(continuation) // &
            '","prompt_tokens":' // trim(s_np) // &
            ',"cached_tokens":' // trim(s_nc) // &
            ',"generated_tokens":' // trim(s_ng) // &
            ',"ttft_ms":' // ft_json_real64(ttft_ms) // &
            ',"prefill_tok_s":' // ft_json_real64(gstats%prefill_tok_s) // &
            ',"decode_tok_s":' // ft_json_real64(gstats%decode_tok_s) // '}'
    end if
  end function ft_json_format_run_object

  !> Wave 17: Per-layer activation importance statistics (sum(x^2) energy,
  !> RMS activation magnitude, max outlier channel, and peak-to-RMS outlier ratio).
  subroutine ft_eval_imatrix(model, kv, ws, token_ids, rows, ch_energy, status, &
                             use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: token_ids(:)
    type(ft_imatrix_layer_t), allocatable, intent(out) :: rows(:)
    real(real64), allocatable, intent(out) :: ch_energy(:, :)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    integer :: n_tok, n_lay, d, t, l, c, top_c
    real(real32), allocatable :: lstates(:, :)
    real(real64) :: tot_e, max_e, rms_c, e_c, v

    n_tok = size(token_ids)
    n_lay = model%hp%n_layers
    d     = model%hp%n_embd
    if (n_tok <= 0 .or. n_tok > kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "imatrix token count must be in 1..active_ctx")
      return
    end if

    allocate (lstates(d, n_lay), ch_energy(d, n_lay), rows(n_lay))
    ch_energy = 0.0_real64
    call ft_kv_cache_reset(kv)

    do t = 1, n_tok
      call ft_forward_token_ref(model, kv, ws, token_ids(t), t - 1, status, &
                                use_opt=use_opt, use_par=use_par, deterministic=deterministic, &
                                compute_logits=.false., layer_states=lstates)
      if (.not. ft_is_ok(status)) then
        deallocate (lstates)
        return
      end if
      do l = 1, n_lay
        do c = 1, d
          v = real(lstates(c, l), real64)
          ch_energy(c, l) = ch_energy(c, l) + v * v
        end do
      end do
    end do
    deallocate (lstates)

    do l = 1, n_lay
      tot_e = 0.0_real64
      max_e = -1.0_real64
      top_c = 1
      do c = 1, d
        e_c = ch_energy(c, l) / real(n_tok, real64)
        tot_e = tot_e + e_c
        if (e_c > max_e) then
          max_e = e_c
          top_c = c
        end if
      end do
      rms_c = sqrt(max(0.0_real64, tot_e / real(max(1, d), real64)))
      rows(l)%layer_idx = l
      rows(l)%n_samples = n_tok
      rows(l)%mean_sq_energy = tot_e
      rows(l)%rms_act = rms_c
      rows(l)%top_channel = top_c
      rows(l)%top_ch_rms = sqrt(max(0.0_real64, max_e))
      if (rms_c > 1.0e-30_real64) then
        rows(l)%outlier_ratio = rows(l)%top_ch_rms / rms_c
      else
        rows(l)%outlier_ratio = 0.0_real64
      end if
    end do
    status = ft_status_ok()
  end subroutine ft_eval_imatrix

  subroutine ft_print_imatrix_report(model_name, n_tok, rows, unit)
    character(len=*), intent(in) :: model_name
    integer, intent(in) :: n_tok
    type(ft_imatrix_layer_t), intent(in) :: rows(:)
    integer, intent(in), optional :: unit
    integer :: u, l

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER IMPORTANCE MATRIX (IMATRIX) ACTIVATION CALIBRATION"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a,a,i0,a,i0)') "  model          ", trim(model_name), &
      "   layers=", size(rows), "   calibration_tokens=", n_tok
    write (u, '(a)') repeat("-", 78)
    write (u, '(a)') "  layer    mean_energy      rms_act   top_ch   top_ch_rms   outlier_ratio"
    write (u, '(a)') repeat("-", 78)
    do l = 1, size(rows)
      write (u, '(2x,i5,2x,es13.4,2x,f10.4,2x,i7,2x,f10.4,2x,f12.2,a)') &
        rows(l)%layer_idx, rows(l)%mean_sq_energy, rows(l)%rms_act, &
        rows(l)%top_channel, rows(l)%top_ch_rms, rows(l)%outlier_ratio, "x"
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_imatrix_report

end module ft_eval
