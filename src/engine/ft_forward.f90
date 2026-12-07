!> Wave 3 F32 reference forward pass, prefill, greedy decoding, --dump-ops
!> tensor summary emitter, and one-token inspector trace (Issue #8).
module ft_forward
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, &
                     GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K
  use ft_kernels_ref, only: ft_embed_f32_ref, ft_matvec_f32_ref, ft_rmsnorm_f32_ref, &
                            ft_rope_table_ref, ft_rope_apply_normal_ref, &
                            ft_rope_apply_neox_ref, ft_attention_gqa_f32_ref, &
                            ft_attention_gqa_f16kv_ref, ft_swiglu_f32_ref, &
                            ft_residual_add_f32_ref, ft_bias_add_f32_ref, ft_argmax_f32_ref
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES, &
                          ft_dequant_f16_row_ref, ft_dequant_bf16_row_ref, &
                          ft_matvec_f16_ref, ft_matvec_bf16_ref, &
                          ft_dequant_q8_0_row_ref, ft_dequant_q4_0_row_ref, &
                          ft_dequant_q5_0_row_ref, &
                          ft_quantize_q8_0_ref, ft_matvec_q8_0_ref, &
                          ft_matvec_q4_0_ref, ft_matvec_q5_0_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_dequant_q4_k_row_ref, ft_dequant_q5_k_row_ref, &
                            ft_dequant_q6_k_row_ref, ft_quantize_q8_k_ref, &
                            ft_matvec_q4_k_ref, ft_matvec_q5_k_ref, ft_matvec_q6_k_ref
  use ft_kernels_opt, only: ft_matvec_f32_opt, ft_matvec_f16_opt, ft_matvec_bf16_opt, &
                            ft_matvec_q8_0_opt, ft_matvec_q4_0_opt, ft_matvec_q5_0_opt, &
                            ft_matvec_q4_k_opt, ft_matvec_q5_k_opt, ft_matvec_q6_k_opt
  use ft_kernels_par, only: ft_matvec_f32_dc, ft_matvec_qkv_f32_dc, ft_matvec_gate_up_f32_dc, &
                            ft_matvec_f16_dc, ft_matvec_bf16_dc, &
                            ft_matvec_q8_0_dc, ft_matvec_q4_0_dc, ft_matvec_q5_0_dc, &
                            ft_matvec_q4_k_dc, ft_matvec_q5_k_dc, ft_matvec_q6_k_dc, &
                            ft_attention_gqa_f32_dc
  use ft_math_portable, only: ft_swiglu_portable, ft_attention_gqa_portable
  use ft_kv_cache, only: FT_KV_F16, ft_kv_cache_t, ft_kv_cache_store
  use ft_model, only: ft_model_t, ft_weight_2d_t, ft_workspace_t
  use ft_rng, only: ft_rng_t
  use ft_sampler, only: ft_sampler_params_t, ft_sample_next_token
  implicit none
  private

  public :: ft_token_trace_t
  public :: ft_forward_token_ref, ft_prefill_ref, ft_generate_greedy_ref, &
            ft_generate_sampled_ref, ft_print_token_trace

  !> Lightweight one-token diagnostic capture for the Wave 3 inspector demo.
  type :: ft_token_trace_t
    logical :: valid = .false.
    integer(int32) :: input_token_id = -1_int32
    integer :: pos0 = 0
    real(real64) :: embd_l2 = 0.0_real64
    real(real64) :: l0_attn_norm_l2 = 0.0_real64
    real(real64) :: l0_q_l2 = 0.0_real64
    real(real64) :: l0_attn_out_l2 = 0.0_real64
    real(real64) :: l0_out_l2 = 0.0_real64
    real(real64) :: final_norm_l2 = 0.0_real64
    integer(int32) :: top1_id = -1_int32
    real(real32) :: top1_logit = 0.0_real32
    integer(int32) :: top2_id = -1_int32
    real(real32) :: top2_logit = 0.0_real32
    real(real32) :: margin = 0.0_real32
  end type ft_token_trace_t

contains

  !> Evaluate one token at 0-based position pos0 using the reference or Wave 8 optimized path.
  !> Performs zero heap allocations in the forward loop when dump_unit is omitted.
  subroutine ft_forward_token_ref(model, kv, ws, token_id, pos0, status, dump_unit, trace, &
                                  use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), intent(in) :: token_id
    integer, intent(in) :: pos0
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: dump_unit
    type(ft_token_trace_t), intent(out), optional :: trace
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_dump, do_trace, do_opt, do_par, do_det
    integer :: l, n_pos, d, n_ff, q_dim, kv_dim, du

    if (.not. model%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "model is not loaded")
      return
    end if
    if (.not. ws%initialized) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "workspace is not initialized")
      return
    end if
    if (kv%n_layers /= model%hp%n_layers .or. kv%n_kv_heads /= model%hp%n_kv_heads .or. &
        kv%d_h /= model%hp%d_head .or. kv%n_ctx <= 0 .or. kv%n_ctx > model%hp%n_ctx) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache shape does not match model")
      return
    end if
    if (ws%n_embd /= model%hp%n_embd .or. ws%n_ff /= model%hp%n_ff .or. &
        ws%n_vocab /= model%hp%n_vocab .or. ws%n_ctx < kv%n_ctx) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "workspace shape does not match model")
      return
    end if
    if (token_id < 0_int32 .or. int(token_id) >= model%hp%n_vocab) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "token_id out of vocabulary range")
      return
    end if
    if (pos0 < 0 .or. pos0 >= kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "position exceeds active context_length")
      return
    end if

    do_dump = present(dump_unit)
    du = -1
    if (do_dump) du = dump_unit
    do_trace = present(trace)
    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    d      = model%hp%n_embd
    n_ff   = model%hp%n_ff
    q_dim  = ws%q_dim
    kv_dim = ws%kv_dim
    n_pos  = pos0 + 1

    ! K3: embedding gather (F32, Q8_0, or Q4_0)
    call embed_weight_ref(ws%x, model%token_embd, token_id)
    if (do_dump) call dump_op(du, "inp_embd", -1, pos0, ws%x, d)
    if (do_trace) then
      trace%valid = .true.
      trace%input_token_id = token_id
      trace%pos0 = pos0
      trace%embd_l2 = vec_l2_f64(ws%x, d)
    end if

    ! K8: build RoPE cos/sin table once for this position
    call ft_rope_table_ref(ws%rope_cs, ws%rope_sn, pos0, model%hp%n_rot, &
                           model%hp%rope_freq_base)

    do l = 1, model%hp%n_layers
      ! K7: attention pre-norm
      call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%layers(l)%attn_norm, model%hp%rms_eps)
      if (do_dump) call dump_op(du, "attn_norm", l - 1, pos0, ws%xb, d)
      if (do_trace .and. l == 1) trace%l0_attn_norm_l2 = vec_l2_f64(ws%xb, d)

      ! K4/K6: Q, K, V projections + optional Qwen2 biases (widened F32 QKV region in par mode)
      if (do_par .and. model%layers(l)%wq%ggml_type == GGML_TYPE_F32 .and. &
          model%layers(l)%wk%ggml_type == GGML_TYPE_F32 .and. &
          model%layers(l)%wv%ggml_type == GGML_TYPE_F32) then
        call ft_matvec_qkv_f32_dc(ws%q, ws%k, ws%v, &
                                  model%layers(l)%wq%f32, model%layers(l)%wk%f32, &
                                  model%layers(l)%wv%f32, ws%xb)
      else
        call matvec_weight_dispatch(ws%q, model%layers(l)%wq, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
        call matvec_weight_dispatch(ws%k, model%layers(l)%wk, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
        call matvec_weight_dispatch(ws%v, model%layers(l)%wv, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
      end if
      if (allocated(model%layers(l)%bq)) call ft_bias_add_f32_ref(ws%q, model%layers(l)%bq, q_dim)
      if (allocated(model%layers(l)%bk)) call ft_bias_add_f32_ref(ws%k, model%layers(l)%bk, kv_dim)
      if (allocated(model%layers(l)%bv)) call ft_bias_add_f32_ref(ws%v, model%layers(l)%bv, kv_dim)

      ! Qwen3 per-head QK RMSNorm (applied per head before RoPE, matching qwen3.cpp)
      if (allocated(model%layers(l)%attn_q_norm)) then
        call rmsnorm_heads_inplace(ws%q, model%hp%n_heads, model%hp%d_head, &
                                   model%layers(l)%attn_q_norm, model%hp%rms_eps)
      end if
      if (allocated(model%layers(l)%attn_k_norm)) then
        call rmsnorm_heads_inplace(ws%k, model%hp%n_kv_heads, model%hp%d_head, &
                                   model%layers(l)%attn_k_norm, model%hp%rms_eps)
      end if

      ! K8: RoPE (NORMAL for Llama, NEOX half-split for Qwen2) on Q and K
      if (model%hp%rope_is_neox) then
        call ft_rope_apply_neox_ref(ws%q, model%hp%n_heads, model%hp%d_head, &
                                    model%hp%n_rot, ws%rope_cs, ws%rope_sn)
        call ft_rope_apply_neox_ref(ws%k, model%hp%n_kv_heads, model%hp%d_head, &
                                    model%hp%n_rot, ws%rope_cs, ws%rope_sn)
      else
        call ft_rope_apply_normal_ref(ws%q, model%hp%n_heads, model%hp%d_head, &
                                      model%hp%n_rot, ws%rope_cs, ws%rope_sn)
        call ft_rope_apply_normal_ref(ws%k, model%hp%n_kv_heads, model%hp%d_head, &
                                      model%hp%n_rot, ws%rope_cs, ws%rope_sn)
      end if
      if (do_dump) then
        call dump_op(du, "Qcur", l - 1, pos0, ws%q, q_dim)
        call dump_op(du, "Kcur", l - 1, pos0, ws%k, kv_dim)
        call dump_op(du, "Vcur", l - 1, pos0, ws%v, kv_dim)
      end if
      if (do_trace .and. l == 1) trace%l0_q_l2 = vec_l2_f64(ws%q, q_dim)

      ! K10: store K and V at position pos0
      call ft_kv_cache_store(kv, l, pos0, ws%k, ws%v, status)
      if (.not. ft_is_ok(status)) return

      ! K9: causal grouped-query attention over positions 1..n_pos (F32 or F16 KV cache)
      if (kv%kv_type == FT_KV_F16) then
        call ft_attention_gqa_f16kv_ref(ws%att_out, ws%q, &
                                        kv%k_f16(:, :, :, l), kv%v_f16(:, :, :, l), &
                                        n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                        model%hp%d_head, ws%att_scores, ws%att_probs)
      else if (do_det) then
        call ft_attention_gqa_portable(ws%att_out, ws%q, &
                                       kv%k(:, :, :, l), kv%v(:, :, :, l), &
                                       n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                       model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d)
      else if (do_par) then
        call ft_attention_gqa_f32_dc(ws%att_out, ws%q, &
                                     kv%k(:, :, :, l), kv%v(:, :, :, l), &
                                     n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                     model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d)
      else
        call ft_attention_gqa_f32_ref(ws%att_out, ws%q, &
                                      kv%k(:, :, :, l), kv%v(:, :, :, l), &
                                      n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                      model%hp%d_head, ws%att_scores, ws%att_probs)
      end if
      if (do_dump) call dump_op(du, "kqv", l - 1, pos0, ws%att_out, q_dim)

      ! K4/K6: output projection + optional bias + K12 residual
      call matvec_weight_dispatch(ws%xb2, model%layers(l)%wo, ws%att_out, ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
      if (allocated(model%layers(l)%bo)) call ft_bias_add_f32_ref(ws%xb2, model%layers(l)%bo, d)
      if (do_dump) call dump_op(du, "attn_out", l - 1, pos0, ws%xb2, d)
      if (do_trace .and. l == 1) trace%l0_attn_out_l2 = vec_l2_f64(ws%xb2, d)

      call ft_residual_add_f32_ref(ws%x, ws%xb2, d)
      if (do_dump) call dump_op(du, "ffn_inp", l - 1, pos0, ws%x, d)

      ! K7: FFN pre-norm
      call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%layers(l)%ffn_norm, model%hp%rms_eps)
      if (do_dump) call dump_op(du, "ffn_norm", l - 1, pos0, ws%xb, d)

      ! K4/K6: gate and up projections + optional biases + K11 SwiGLU + K4/K6 down projection
      if (do_par .and. model%layers(l)%wgate%ggml_type == GGML_TYPE_F32 .and. &
          model%layers(l)%wup%ggml_type == GGML_TYPE_F32) then
        call ft_matvec_gate_up_f32_dc(ws%hb, ws%hb2, &
                                      model%layers(l)%wgate%f32, model%layers(l)%wup%f32, ws%xb)
      else
        call matvec_weight_dispatch(ws%hb, model%layers(l)%wgate, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
        call matvec_weight_dispatch(ws%hb2, model%layers(l)%wup, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
      end if
      if (allocated(model%layers(l)%bgate)) call ft_bias_add_f32_ref(ws%hb, model%layers(l)%bgate, n_ff)
      if (allocated(model%layers(l)%bup)) call ft_bias_add_f32_ref(ws%hb2, model%layers(l)%bup, n_ff)
      if (do_dump) then
        call dump_op(du, "ffn_gate", l - 1, pos0, ws%hb, n_ff)
        call dump_op(du, "ffn_up", l - 1, pos0, ws%hb2, n_ff)
      end if

      if (do_det) then
        call ft_swiglu_portable(ws%hb_out, ws%hb, ws%hb2, n_ff)
      else
        call ft_swiglu_f32_ref(ws%hb_out, ws%hb, ws%hb2, n_ff)
      end if
      if (do_dump) call dump_op(du, "ffn_swiglu", l - 1, pos0, ws%hb_out, n_ff)

      call matvec_weight_dispatch(ws%xb2, model%layers(l)%wdown, ws%hb_out, ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
      if (allocated(model%layers(l)%bdown)) call ft_bias_add_f32_ref(ws%xb2, model%layers(l)%bdown, d)
      if (do_dump) call dump_op(du, "ffn_out", l - 1, pos0, ws%xb2, d)

      ! K12: residual
      call ft_residual_add_f32_ref(ws%x, ws%xb2, d)
      if (do_dump) call dump_op(du, "l_out", l - 1, pos0, ws%x, d)
      if (do_trace .and. l == 1) trace%l0_out_l2 = vec_l2_f64(ws%x, d)
    end do

    ! K13: final RMSNorm + logits projection
    call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%output_norm, model%hp%rms_eps)
    if (do_dump) call dump_op(du, "result_norm", -1, pos0, ws%xb, d)
    if (do_trace) trace%final_norm_l2 = vec_l2_f64(ws%xb, d)

    if (model%hp%tied_embeddings) then
      call matvec_weight_dispatch(ws%logits, model%token_embd, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    else
      call matvec_weight_dispatch(ws%logits, model%output_weight, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    end if
    if (do_dump) call dump_op(du, "result_output", -1, pos0, ws%logits, model%hp%n_vocab)

    if (do_trace) then
      call ft_argmax_f32_ref(ws%logits, model%hp%n_vocab, trace%top1_id, &
                             trace%top1_logit, trace%top2_id, trace%top2_logit)
      trace%margin = trace%top1_logit - trace%top2_logit
    end if

    status = ft_status_ok()
  end subroutine ft_forward_token_ref

  !> Prefill prompt_ids(1:n) at positions 0..n-1 into the KV cache.
  !> Leaves ws%logits holding the logits after the final prompt token.
  subroutine ft_prefill_ref(model, kv, ws, prompt_ids, status, dump_unit, last_trace, &
                            use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: dump_unit
    type(ft_token_trace_t), intent(out), optional :: last_trace
    logical, intent(in), optional :: use_opt, use_par, deterministic
    integer :: i, n_prompt

    n_prompt = size(prompt_ids)
    if (n_prompt <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids must not be empty")
      return
    end if
    if (n_prompt > kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt length exceeds active context_length")
      return
    end if

    do i = 1, n_prompt
      if (i == n_prompt .and. present(last_trace)) then
        call ft_forward_token_ref(model, kv, ws, prompt_ids(i), i - 1, status, &
                                  dump_unit=dump_unit, trace=last_trace, &
                                  use_opt=use_opt, use_par=use_par, deterministic=deterministic)
      else
        call ft_forward_token_ref(model, kv, ws, prompt_ids(i), i - 1, status, &
                                  dump_unit=dump_unit, use_opt=use_opt, use_par=use_par, &
                                  deterministic=deterministic)
      end if
      if (.not. ft_is_ok(status)) return
    end do
    status = ft_status_ok()
  end subroutine ft_prefill_ref

  !> Run prefill + greedy generation within the declared context budget.
  !> Returns generated token IDs (excluding prompt_ids) in gen_ids.
  !> Context overflow returns FT_ERR_LIMIT cleanly without silent shifting.
  subroutine ft_generate_greedy_ref(model, kv, ws, prompt_ids, max_new_tokens, &
                                    gen_ids, status, stop_on_eos, dump_unit, first_trace, &
                                    use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: stop_on_eos
    integer, intent(in), optional :: dump_unit
    type(ft_token_trace_t), intent(out), optional :: first_trace
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_eos
    integer :: n_prompt, step, produced, pos0
    integer(int32) :: next_id, second_id
    real(real32) :: best_val, second_val
    integer(int32), allocatable :: buf(:)

    do_eos = .true.
    if (present(stop_on_eos)) do_eos = stop_on_eos

    n_prompt = size(prompt_ids)
    if (n_prompt <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids must not be empty")
      return
    end if
    if (max_new_tokens < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "max_new_tokens must be non-negative")
      return
    end if
    if (int(n_prompt, int64) + int(max_new_tokens, int64) > int(kv%n_ctx, int64)) then
      status = ft_status_err(FT_ERR_LIMIT, &
        "prompt_len + max_new_tokens exceeds active context_length")
      return
    end if

    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        dump_unit=dump_unit, last_trace=first_trace, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic)
    if (.not. ft_is_ok(status)) return

    if (max_new_tokens == 0) then
      allocate (gen_ids(0))
      status = ft_status_ok()
      return
    end if

    allocate (buf(max_new_tokens))
    produced = 0
    do step = 1, max_new_tokens
      call ft_argmax_f32_ref(ws%logits, model%hp%n_vocab, next_id, best_val, &
                             second_id, second_val)
      produced = produced + 1
      buf(produced) = next_id

      if (do_eos .and. model%tok%eos_id >= 0_int32) then
        if (next_id == model%tok%eos_id) exit
      end if

      if (step < max_new_tokens) then
        pos0 = n_prompt + step - 1
        call ft_forward_token_ref(model, kv, ws, next_id, pos0, status, &
                                  dump_unit=dump_unit, use_opt=use_opt, use_par=use_par, &
                                  deterministic=deterministic)
        if (.not. ft_is_ok(status)) return
      end if
    end do

    allocate (gen_ids(produced))
    if (produced > 0) gen_ids(1:produced) = buf(1:produced)
    deallocate (buf)
    status = ft_status_ok()
  end subroutine ft_generate_greedy_ref

  !> Run prefill + K14 sampled generation (temperature, top-k, min-p, top-p,
  !> repetition penalty, deterministic xoshiro128** RNG).
  subroutine ft_generate_sampled_ref(model, kv, ws, prompt_ids, max_new_tokens, &
                                     sampler, rng, gen_ids, status, stop_on_eos, &
                                     dump_unit, first_trace, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens
    type(ft_sampler_params_t), intent(in) :: sampler
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: stop_on_eos
    integer, intent(in), optional :: dump_unit
    type(ft_token_trace_t), intent(out), optional :: first_trace
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_eos
    integer :: n_prompt, step, produced, pos0, hist_len
    integer(int32) :: next_id
    integer(int32), allocatable :: buf(:), history(:)

    do_eos = .true.
    if (present(stop_on_eos)) do_eos = stop_on_eos

    n_prompt = size(prompt_ids)
    if (n_prompt <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids must not be empty")
      return
    end if
    if (max_new_tokens < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "max_new_tokens must be non-negative")
      return
    end if
    if (int(n_prompt, int64) + int(max_new_tokens, int64) > int(kv%n_ctx, int64)) then
      status = ft_status_err(FT_ERR_LIMIT, &
        "prompt_len + max_new_tokens exceeds active context_length")
      return
    end if

    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        dump_unit=dump_unit, last_trace=first_trace, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic)
    if (.not. ft_is_ok(status)) return

    if (max_new_tokens == 0) then
      allocate (gen_ids(0))
      status = ft_status_ok()
      return
    end if

    allocate (buf(max_new_tokens))
    allocate (history(n_prompt + max_new_tokens))
    history(1:n_prompt) = prompt_ids
    hist_len = n_prompt
    produced = 0

    do step = 1, max_new_tokens
      call ft_sample_next_token(ws%logits, model%hp%n_vocab, sampler, rng, next_id, status, &
                                recent_ids=history, n_recent=hist_len)
      if (.not. ft_is_ok(status)) then
        deallocate (buf, history)
        return
      end if
      produced = produced + 1
      buf(produced) = next_id
      hist_len = hist_len + 1
      history(hist_len) = next_id

      if (do_eos .and. model%tok%eos_id >= 0_int32) then
        if (next_id == model%tok%eos_id) exit
      end if

      if (step < max_new_tokens) then
        pos0 = n_prompt + step - 1
        call ft_forward_token_ref(model, kv, ws, next_id, pos0, status, &
                                  dump_unit=dump_unit, use_opt=use_opt, use_par=use_par, &
                                  deterministic=deterministic)
        if (.not. ft_is_ok(status)) then
          deallocate (buf, history)
          return
        end if
      end if
    end do

    allocate (gen_ids(produced))
    if (produced > 0) gen_ids(1:produced) = buf(1:produced)
    deallocate (buf, history)
    status = ft_status_ok()
  end subroutine ft_generate_sampled_ref

  !> Print an 80-column one-token verification summary (Issue #8).
  subroutine ft_print_token_trace(trace, unit, tok1_piece, tok2_piece)
    type(ft_token_trace_t), intent(in) :: trace
    integer, intent(in) :: unit
    character(len=*), intent(in), optional :: tok1_piece, tok2_piece

    write (unit, '(a)') "------------------------------------------------------------------------------"
    write (unit, '(a)') "ONE-TOKEN INSPECTOR (reference path, binary64 dot + SSE2 expf)"
    write (unit, '(a)') "------------------------------------------------------------------------------"
    write (unit, '(a,i0,a,i0)') "  input_token    id=", trace%input_token_id, &
      "   pos=", trace%pos0
    write (unit, '(a,es11.4,a,es11.4)') "  checkpoints    embd_l2=", trace%embd_l2, &
      "   blk0_norm_l2=", trace%l0_attn_norm_l2
    write (unit, '(a,es11.4,a,es11.4)') "                 blk0_q_l2=", trace%l0_q_l2, &
      "   blk0_attn_l2=", trace%l0_attn_out_l2
    write (unit, '(a,es11.4,a,es11.4)') "                 blk0_out_l2=", trace%l0_out_l2, &
      "   final_norm_l2=", trace%final_norm_l2
    if (present(tok1_piece)) then
      write (unit, '(a,i0,a,es12.5,a,a,a)') "  top-1 winner   id=", trace%top1_id, &
        "   logit=", trace%top1_logit, "   piece=[", tok1_piece, "]"
    else
      write (unit, '(a,i0,a,es12.5)') "  top-1 winner   id=", trace%top1_id, &
        "   logit=", trace%top1_logit
    end if
    if (present(tok2_piece)) then
      write (unit, '(a,i0,a,es12.5,a,a,a)') "  runner-up      id=", trace%top2_id, &
        "   logit=", trace%top2_logit, "   piece=[", tok2_piece, "]"
    else
      write (unit, '(a,i0,a,es12.5)') "  runner-up      id=", trace%top2_id, &
        "   logit=", trace%top2_logit
    end if
    write (unit, '(a,es12.5)') "  logit_margin   top1 - top2 = ", trace%margin
  end subroutine ft_print_token_trace

  pure subroutine embed_weight_ref(out, emb, token_id)
    real(real32), contiguous, intent(out) :: out(:)
    type(ft_weight_2d_t), intent(in) :: emb
    integer(int32), intent(in) :: token_id
    integer(int64) :: row_bytes, row_off

    select case (emb%ggml_type)
    case (GGML_TYPE_F32)
      call ft_embed_f32_ref(out, emb%f32, token_id)
    case (GGML_TYPE_F16)
      row_bytes = int(emb%n_in, int64) * 2_int64
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_f16_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_BF16)
      row_bytes = int(emb%n_in, int64) * 2_int64
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_bf16_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_Q8_0)
      row_bytes = int(emb%n_in / FT_QK8_0, int64) * int(FT_Q8_0_BYTES, int64)
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_q8_0_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_Q4_0)
      row_bytes = int(emb%n_in / FT_QK4_0, int64) * int(FT_Q4_0_BYTES, int64)
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_q4_0_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_Q5_0)
      row_bytes = int(emb%n_in / FT_QK5_0, int64) * int(FT_Q5_0_BYTES, int64)
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_q5_0_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_Q4_K)
      row_bytes = int(emb%n_in / FT_QK_K, int64) * int(FT_Q4_K_BYTES, int64)
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_q4_k_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_Q5_K)
      row_bytes = int(emb%n_in / FT_QK_K, int64) * int(FT_Q5_K_BYTES, int64)
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_q5_k_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_Q6_K)
      row_bytes = int(emb%n_in / FT_QK_K, int64) * int(FT_Q6_K_BYTES, int64)
      row_off = int(token_id, int64) * row_bytes + 1_int64
      call ft_dequant_q6_k_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    end select
  end subroutine embed_weight_ref

  pure subroutine matvec_weight_dispatch(y, w, x, act_scales, act_q, qk_scales, qk_q, qk_bsums, &
                                         use_opt, use_par)
    real(real32), contiguous, intent(out) :: y(:)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:)
    real(real32), contiguous, intent(inout) :: act_scales(:), qk_scales(:)
    integer(int8), contiguous, intent(inout) :: act_q(:), qk_q(:)
    integer(int32), contiguous, intent(inout) :: qk_bsums(:)
    logical, intent(in) :: use_opt, use_par

    if (use_par) then
      select case (w%ggml_type)
      case (GGML_TYPE_F32)
        call ft_matvec_f32_dc(y, w%f32, x)
      case (GGML_TYPE_F16)
        call ft_matvec_f16_dc(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_BF16)
        call ft_matvec_bf16_dc(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_Q8_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q8_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q4_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q5_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q5_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q4_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q5_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q5_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q6_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q6_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      end select
    else if (use_opt) then
      select case (w%ggml_type)
      case (GGML_TYPE_F32)
        call ft_matvec_f32_opt(y, w%f32, x)
      case (GGML_TYPE_F16)
        call ft_matvec_f16_opt(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_BF16)
        call ft_matvec_bf16_opt(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_Q8_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q8_0_opt(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q4_0_opt(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q5_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q5_0_opt(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q4_k_opt(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q5_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q5_k_opt(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q6_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q6_k_opt(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      end select
    else
      select case (w%ggml_type)
      case (GGML_TYPE_F32)
        call ft_matvec_f32_ref(y, w%f32, x)
      case (GGML_TYPE_F16)
        call ft_matvec_f16_ref(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_BF16)
        call ft_matvec_bf16_ref(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_Q8_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q8_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q4_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q5_0)
        call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
        call ft_matvec_q5_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q4_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q5_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q5_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q6_K)
        call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
        call ft_matvec_q6_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      end select
    end if
  end subroutine matvec_weight_dispatch

  pure subroutine rmsnorm_heads_inplace(vec, n_heads, d_h, weight, eps)
    real(real32), contiguous, intent(inout) :: vec(:)
    integer, intent(in) :: n_heads, d_h
    real(real32), contiguous, intent(in) :: weight(:)
    real(real32), intent(in) :: eps
    integer :: h, i, base
    real(real64) :: ss
    real(real32) :: mean_f32, inv_rms

    do h = 0, n_heads - 1
      base = h * d_h
      ss = 0.0_real64
      do i = 1, d_h
        ss = ss + real(vec(base + i), real64) * real(vec(base + i), real64)
      end do
      mean_f32 = real(ss / real(d_h, real64), real32)
      inv_rms = 1.0_real32 / sqrt(mean_f32 + eps)
      do i = 1, d_h
        vec(base + i) = (vec(base + i) * inv_rms) * weight(i)
      end do
    end do
  end subroutine rmsnorm_heads_inplace

  pure function vec_l2_f64(v, n) result(norm)
    real(real32), contiguous, intent(in) :: v(:)
    integer, intent(in) :: n
    real(real64) :: norm, acc
    integer :: i

    acc = 0.0_real64
    do i = 1, n
      acc = acc + real(v(i), real64) * real(v(i), real64)
    end do
    norm = sqrt(acc)
  end function vec_l2_f64

  subroutine dump_op(unit, name, layer, pos0, vec, n)
    integer, intent(in) :: unit, layer, pos0, n
    character(len=*), intent(in) :: name
    real(real32), contiguous, intent(in) :: vec(:)
    real(real64) :: l2
    real(real32) :: vmin, vmax
    character(len=14) :: name_col
    integer :: i, show_n

    if (n <= 0) return
    vmin = vec(1)
    vmax = vec(1)
    do i = 2, n
      if (vec(i) < vmin) vmin = vec(i)
      if (vec(i) > vmax) vmax = vec(i)
    end do
    l2 = vec_l2_f64(vec, n)
    name_col = name
    show_n = min(4, n)
    write (unit, '(a,i2,1x,a,i3,1x,a14,1x,a,i6,1x,a,es11.4,1x,a,es10.3,1x,a,es10.3,1x,a)', &
           advance='no') &
      "OP L=", layer, "P=", pos0, name_col, "n=", n, "l2=", l2, &
      "min=", vmin, "max=", vmax, "head=["
    do i = 1, show_n
      if (i > 1) write (unit, '(a)', advance='no') ","
      write (unit, '(es10.3)', advance='no') vec(i)
    end do
    write (unit, '(a)') "]"
  end subroutine dump_op

end module ft_forward
