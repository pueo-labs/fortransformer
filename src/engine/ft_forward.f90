!> Wave 3 F32 reference forward pass, prefill, greedy decoding, --dump-ops
!> tensor summary emitter, and one-token inspector trace (Issue #8).
module ft_forward
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT, FT_ERR_UNSUPPORTED
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, &
                     GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, &
                     GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1
  use ft_kernels_ref, only: ft_embed_f32_ref, ft_matvec_f32_ref, ft_lora_add_ref, ft_rmsnorm_f32_ref, &
                            ft_rope_table_ref, ft_rope_table_yarn_ref, &
                            ft_rope_apply_normal_ref, &
                            ft_rope_apply_neox_ref, ft_attention_gqa_f32_ref, &
                            ft_attention_gqa_f16kv_ref, ft_attention_gqa_q8kv_ref, &
                            ft_swiglu_f32_ref, &
                            ft_residual_add_f32_ref, ft_bias_add_f32_ref, ft_argmax_f32_ref
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES, &
                          ft_dequant_f16_row_ref, ft_dequant_bf16_row_ref, &
                          ft_matvec_f16_ref, ft_matvec_bf16_ref, &
                          ft_dequant_q8_0_row_ref, ft_dequant_q4_0_row_ref, &
                          ft_dequant_q5_0_row_ref, &
                          ft_quantize_q8_0_ref, ft_matvec_q8_0_ref, &
                          ft_matvec_q4_0_ref, ft_matvec_q5_0_ref
  use ft_lowbit_ref, only: FT_Q5_1_BYTES, ft_dequant_q5_1_row_ref, ft_matvec_q5_1_ref, &
                           FT_Q3_K_BYTES, FT_IQ4_XS_BYTES, FT_QK4_NL, FT_IQ4_NL_BYTES, &
                           ft_dequant_q3_k_row_ref, ft_dequant_iq4_xs_row_ref, ft_dequant_iq4_nl_row_ref, &
                           ft_matvec_q3_k_ref, ft_matvec_iq4_xs_ref, ft_matvec_iq4_nl_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_dequant_q4_k_row_ref, ft_dequant_q5_k_row_ref, &
                            ft_dequant_q6_k_row_ref, ft_quantize_q8_k_ref, &
                            ft_matvec_q4_k_ref, ft_matvec_q5_k_ref, ft_matvec_q6_k_ref
  use ft_kernels_opt, only: ft_matvec_f32_opt, ft_matvec_f16_opt, ft_matvec_bf16_opt, &
                            ft_matvec_q8_0_opt, ft_matvec_q4_0_opt, ft_matvec_q5_0_opt, &
                            ft_matvec_q4_k_opt, ft_matvec_q5_k_opt, ft_matvec_q6_k_opt
  use ft_kernels_par, only: FT_QT_F16, FT_QT_BF16, FT_QT_Q8_0, FT_QT_Q4_0, FT_QT_Q5_0, &
                            FT_QT_Q4_K, FT_QT_Q5_K, FT_QT_Q6_K, FT_QT_Q3_K, FT_QT_IQ4_XS, FT_QT_IQ4_NL, &
                            FT_QT_Q5_1, FT_PREFILL_TBLK, &
                            ft_matvec_lowbit, ft_matmul_lowbit_dc, ft_matmul_smallblock_dc, &
                            ft_matvec_f32_dc, ft_matvec_qkv_f32_dc, ft_matvec_gate_up_f32_dc, &
                            ft_matvec_qkv_q_dc, ft_matvec_gate_up_q_dc, &
                            ft_matvec_f16_dc, ft_matvec_bf16_dc, &
                            ft_matvec_q8_0_dc, ft_matvec_q4_0_dc, ft_matvec_q5_0_dc, &
                            ft_matvec_q4_k_dc, ft_matvec_q5_k_dc, ft_matvec_q6_k_dc, &
                            ft_matmul_f32_dc, ft_matmul_f16_dc, ft_matmul_bf16_dc, ft_lora_add_dc, &
                            ft_matmul_q8_0_dc, ft_matmul_q4_0_dc, ft_matmul_q5_0_dc, &
                            ft_matmul_q4_k_dc, ft_matmul_q5_k_dc, ft_matmul_q6_k_dc, ft_quantize_q8_k_wide, &
                            ft_matmul_gate_up_q4_k_dc, ft_matmul_gate_up_q5_k_dc, &
                            ft_matmul_gate_up_q6_k_dc, ft_matmul_gate_up_q8_0_dc, &
                            ft_attention_gqa_f32_dc, ft_attention_gqa_f16kv_dc, &
                            ft_attention_gqa_q8kv_dc, &
                            ft_attention_gqa_f16kv_grouped_dc, ft_grouped_heads_fit, &
                            ft_attention_gqa_batch_f32_dc, ft_attention_gqa_batch_f16kv_dc, &
                            ft_attention_gqa_batch_q8kv_dc, &
                            ft_rmsnorm_quant_q8_0, ft_rmsnorm_quant_q8_k, &
                            ft_rope_kv_store_f32, ft_rope_kv_store_f16
  use ft_math_portable, only: ft_exp_portable, ft_swiglu_portable, ft_attention_gqa_portable
  use ft_deltanet, only: ft_delta_work_t, ft_delta_work_init, ft_delta_mix, ft_sigmoid
  use ft_kv_cache, only: FT_KV_F16, FT_KV_Q8_0, ft_kv_cache_t, ft_kv_cache_store, ft_recurrent_t, &
                         ft_kv_cache_mark, ft_kv_cache_rewind
  use ft_model, only: ft_workspace_init, ft_model_cache_init, ft_hparams_t, ft_layer_t, ft_model_t, ft_weight_2d_t, ft_workspace_t
  use ft_experts, only: ft_expert_store_t, ft_expert_fetch
  use ft_chat, only: ft_chat_find_call
  use ft_tokenizer, only: ft_detok_stream_t, ft_detok_stream_init, ft_detok_stream_push, &
                          ft_detok_stream_flush, ft_tokenizer_is_eog
  use ft_rng, only: ft_rng_t, ft_rng_seed
  use ft_receipt, only: ft_receipt_t, ft_receipt_begin, ft_receipt_add
  use ft_sampler, only: ft_sampler_params_t, ft_sample_next_token
  implicit none
  private

  public :: ft_token_trace_t, ft_gen_stats_t, ft_token_cb_iface
  public :: ft_receipt_replay
  public :: ft_forward_token_ref, ft_forward_batch_logits, &
            ft_project_hidden_to_logits, ft_prefill_ref, ft_prefill_features, &
            ft_generate_greedy_ref, ft_generate_sampled_ref, ft_print_token_trace

  !> Abstract callback invoked as each generated token decodes to UTF-8 text.
  !> Set cancel = .true. inside the callback to stop generation immediately.
  abstract interface
    subroutine ft_token_cb_iface(token_id, piece, cancel)
      use ft_kinds, only: int32
      implicit none
      integer(int32), intent(in) :: token_id
      character(len=*), intent(in) :: piece
      logical, intent(inout) :: cancel
    end subroutine ft_token_cb_iface
  end interface

  !> End-to-end generation timing and KV-reuse telemetry.
  type :: ft_gen_stats_t
    integer :: n_prompt = 0
    integer :: n_cached = 0
    integer :: n_generated = 0
    real(real64) :: prefill_secs = 0.0_real64
    real(real64) :: decode_secs = 0.0_real64
    real(real64) :: ttft_secs = 0.0_real64
    real(real64) :: prefill_tok_s = 0.0_real64
    real(real64) :: decode_tok_s = 0.0_real64
    logical :: stopped_by_eog = .false.
    logical :: stopped_by_seq = .false.
    logical :: stopped_by_cb = .false.
  end type ft_gen_stats_t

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

  !> A chat adds a few tokens that open the reply, and the next turn may write
  !> them differently. So the position to return to is kept this far from the end.
  integer, parameter :: MARK_TAIL = 8

  !> Per-prefill scratch for visiting each selected expert once per prompt tile.
  type :: moe_scratch_t
    integer, allocatable :: sel(:, :), col(:), rank(:)
    real(real32), allocatable :: sel_w(:, :), x(:, :), hb(:, :), hb2(:, :), hbo(:, :)
    real(real32), allocatable :: out(:, :), part(:, :, :), q8_sc(:, :), qk_sc(:, :)
    integer(int8), allocatable :: q8_q(:, :)
    integer(int16), allocatable :: qk_q(:, :)
    integer(int32), allocatable :: qk_bs(:, :)
  end type moe_scratch_t

contains

  !> Evaluate one token at 0-based position pos0 using the reference or Wave 8 optimized path.
  !> Performs zero heap allocations in the forward loop when dump_unit is omitted.
  subroutine ft_forward_token_ref(model, kv, ws, token_id, pos0, status, dump_unit, trace, &
                                  use_opt, use_par, deterministic, compute_logits, layer_states, &
                                  capture_q_layer, q_capture)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), intent(in) :: token_id
    integer, intent(in) :: pos0
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: dump_unit, capture_q_layer
    type(ft_token_trace_t), intent(out), optional :: trace
    logical, intent(in), optional :: use_opt, use_par, deterministic, compute_logits
    real(real32), intent(out), optional :: layer_states(:, :), q_capture(:)
    logical :: do_dump, do_trace, do_opt, do_par, do_det, do_logits, do_cap, do_qcap
    integer :: l, n_pos, d, n_ff, q_dim, kv_dim, du, tq, tk, tv, tg, tu, win_s, qcap_l, slot, q_out

    if (.not. model%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "model is not loaded")
      return
    end if
    if (.not. ws%initialized) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "workspace is not initialized")
      return
    end if
    call check_cache(model, kv, status)
    if (.not. ft_is_ok(status)) return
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
    do_logits = .true.
    if (present(compute_logits)) do_logits = compute_logits
    do_cap = present(layer_states)
    if (do_cap) then
      if (size(layer_states, 1) < model%hp%n_embd .or. size(layer_states, 2) < model%hp%n_layers) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "layer_states buffer too small")
        return
      end if
    end if
    do_qcap = (present(capture_q_layer) .and. present(q_capture))
    qcap_l = 0
    if (do_qcap) then
      qcap_l = capture_q_layer
      if (size(q_capture) < ws%q_dim) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "q_capture buffer too small")
        return
      end if
      if (qcap_l >= 1 .and. qcap_l <= model%hp%n_layers) then
        if (model%layers(qcap_l)%is_recurrent) then
          status = ft_status_err(FT_ERR_UNSUPPORTED, "this layer has linear attention, which has no attention pattern")
          return
        end if
      end if
    end if

    call go_to(kv, pos0, status)
    if (.not. ft_is_ok(status)) return

    d      = model%hp%n_embd
    n_ff   = model%hp%n_ff
    q_dim  = ws%q_dim
    kv_dim = ws%kv_dim
    q_out  = size(ws%q)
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

    ! K8: build RoPE cos/sin table once for this position (standard or YaRN)
    if (model%hp%yarn_scale > 1.0_real32) then
      call ft_rope_table_yarn_ref(ws%rope_cs, ws%rope_sn, pos0, model%hp%n_rot, &
                                  model%hp%rope_freq_base, model%hp%yarn_scale, &
                                  max(1, model%hp%yarn_orig_ctx), &
                                  model%hp%yarn_beta_fast, model%hp%yarn_beta_slow, &
                                  model%hp%yarn_attn_factor, do_det, model%rope_freqs)
    else
      call ft_rope_table_ref(ws%rope_cs, ws%rope_sn, pos0, model%hp%n_rot, &
                             model%hp%rope_freq_base, model%hp%rope_freq_scale, do_det, &
                             model%rope_freqs)
    end if

    do l = 1, model%hp%n_layers
      slot = model%layers(l)%slot
      if (model%layers(l)%is_recurrent) then
        call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%layers(l)%attn_norm, model%hp%rms_eps)
        if (do_dump) call dump_op(du, "attn_norm", l - 1, pos0, ws%xb, d)
        if (do_trace .and. l == 1) trace%l0_attn_norm_l2 = vec_l2_f64(ws%xb, d)
        call linear_attention_token(model%layers(l), model%hp, kv%recurrent(slot), ws, do_opt, do_par, do_det)
        if (do_dump) call dump_op(du, "attn_output", l - 1, pos0, ws%delta%y(:, 1), size(ws%delta%y, 1))
      else
        ! K7 + Wave 15 fused RMSNorm+quant + single-barrier QKV projections
        tq = ggml_to_qt(model%layers(l)%wq%ggml_type)
        tk = ggml_to_qt(model%layers(l)%wk%ggml_type)
        tv = ggml_to_qt(model%layers(l)%wv%ggml_type)
        if (do_par .and. allocated(model%layers(l)%attn_norm) .and. &
            (needs_q8_k(tq) .or. needs_q8_k(tk) .or. needs_q8_k(tv)) .and. &
            .not. (needs_q8_0(tq) .or. needs_q8_0(tk) .or. needs_q8_0(tv))) then
          call ft_rmsnorm_quant_q8_k(ws%xb, ws%x, model%layers(l)%attn_norm, d, model%hp%rms_eps, &
                                     ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums)
        else if (do_par .and. allocated(model%layers(l)%attn_norm) .and. &
                 (needs_q8_0(tq) .or. needs_q8_0(tk) .or. needs_q8_0(tv)) .and. &
                 .not. (needs_q8_k(tq) .or. needs_q8_k(tk) .or. needs_q8_k(tv))) then
          call ft_rmsnorm_quant_q8_0(ws%xb, ws%x, model%layers(l)%attn_norm, d, model%hp%rms_eps, &
                                     ws%act_q8_scales, ws%act_q8_vals)
        else
          if (allocated(model%layers(l)%attn_norm)) then
            call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%layers(l)%attn_norm, model%hp%rms_eps)
          else
            ws%xb(1:d) = ws%x(1:d)
          end if
          if (needs_q8_0(tq) .or. needs_q8_0(tk) .or. needs_q8_0(tv)) then
            call ft_quantize_q8_0_ref(ws%xb, d, ws%act_q8_scales, ws%act_q8_vals)
          end if
          if (needs_q8_k(tq) .or. needs_q8_k(tk) .or. needs_q8_k(tv)) then
            call ft_quantize_q8_k_ref(ws%xb, d, ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums)
          end if
        end if
        if (do_dump) call dump_op(du, "attn_norm", l - 1, pos0, ws%xb, d)
        if (do_trace .and. l == 1) trace%l0_attn_norm_l2 = vec_l2_f64(ws%xb, d)

        if (do_par .and. model%layers(l)%wq%ggml_type == GGML_TYPE_F32 .and. &
            model%layers(l)%wk%ggml_type == GGML_TYPE_F32 .and. &
            model%layers(l)%wv%ggml_type == GGML_TYPE_F32) then
          call ft_matvec_qkv_f32_dc(ws%q, ws%k, ws%v, &
                                    model%layers(l)%wq%f32, model%layers(l)%wk%f32, &
                                    model%layers(l)%wv%f32, ws%xb)
          call lora_add_vec(ws%q, model%layers(l)%wq, ws%xb, .true.)
          call lora_add_vec(ws%k, model%layers(l)%wk, ws%xb, .true.)
          call lora_add_vec(ws%v, model%layers(l)%wv, ws%xb, .true.)
        else if (do_par .and. tq > 0 .and. tk > 0 .and. tv > 0 .and. &
                 allocated(model%layers(l)%wq%raw) .and. allocated(model%layers(l)%wk%raw) .and. &
                 allocated(model%layers(l)%wv%raw) .and. &
                 (model%layers(l)%wq%is_le .eqv. model%layers(l)%wk%is_le) .and. &
                 (model%layers(l)%wq%is_le .eqv. model%layers(l)%wv%is_le)) then
          call ft_matvec_qkv_q_dc(ws%q, ws%k, ws%v, &
                                  model%layers(l)%wq%raw, model%layers(l)%wk%raw, &
                                  model%layers(l)%wv%raw, tq, tk, tv, &
                                  d, q_out, kv_dim, kv_dim, model%layers(l)%wq%is_le, ws%xb, &
                                  ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums)
          call lora_add_vec(ws%q, model%layers(l)%wq, ws%xb, .true.)
          call lora_add_vec(ws%k, model%layers(l)%wk, ws%xb, .true.)
          call lora_add_vec(ws%v, model%layers(l)%wv, ws%xb, .true.)
        else
          call matvec_weight_prequant(ws%q, model%layers(l)%wq, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                      ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
          call matvec_weight_prequant(ws%k, model%layers(l)%wk, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                      ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
          call matvec_weight_prequant(ws%v, model%layers(l)%wv, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                      ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
        end if
        if (model%hp%gated_attention) call split_gate(ws%q, ws%gate, model%hp%n_heads, model%hp%d_head)
        if (allocated(model%layers(l)%bq)) call ft_bias_add_f32_ref(ws%q, model%layers(l)%bq, q_dim)
        if (allocated(model%layers(l)%bk)) call ft_bias_add_f32_ref(ws%k, model%layers(l)%bk, kv_dim)
        if (allocated(model%layers(l)%bv)) call ft_bias_add_f32_ref(ws%v, model%layers(l)%bv, kv_dim)

        ! Optional QK RMSNorm (per-head for Qwen3, full-vector for OLMo2/OLMo3)
        if (allocated(model%layers(l)%attn_q_norm)) then
          if (model%hp%qk_norm_full) then
            call rmsnorm_inplace(ws%q, q_dim, model%layers(l)%attn_q_norm, model%hp%rms_eps)
          else
            call rmsnorm_heads_inplace(ws%q, model%hp%n_heads, model%hp%d_head, &
                                       model%layers(l)%attn_q_norm, model%hp%rms_eps)
          end if
        end if
        if (allocated(model%layers(l)%attn_k_norm)) then
          if (model%hp%qk_norm_full) then
            call rmsnorm_inplace(ws%k, kv_dim, model%layers(l)%attn_k_norm, model%hp%rms_eps)
          else
            call rmsnorm_heads_inplace(ws%k, model%hp%n_kv_heads, model%hp%d_head, &
                                       model%layers(l)%attn_k_norm, model%hp%rms_eps)
          end if
        end if

        ! K8 + K10: Wave 15 fused RoPE(K) + KV-cache store (T0 bit-identical; F32/F16)
        if (do_par .and. .not. do_dump .and. kv%kv_type /= FT_KV_Q8_0 .and. &
            pos0 >= 0 .and. pos0 < kv%n_ctx) then
          if (model%layers(l)%use_rope) then
            if (model%hp%rope_is_neox) then
              call ft_rope_apply_neox_ref(ws%q, model%hp%n_heads, model%hp%d_head, &
                                          model%hp%n_rot, ws%rope_cs, ws%rope_sn)
            else
              call ft_rope_apply_normal_ref(ws%q, model%hp%n_heads, model%hp%d_head, &
                                            model%hp%n_rot, ws%rope_cs, ws%rope_sn)
            end if
          end if
          if (kv%kv_type == FT_KV_F16) then
            call ft_rope_kv_store_f16(ws%k, ws%v, kv%k_f16(:, :, pos0 + 1, slot), kv%v_f16(:, :, pos0 + 1, slot), &
                                      model%hp%n_kv_heads, model%hp%d_head, model%hp%n_rot, &
                                      model%hp%rope_is_neox, model%layers(l)%use_rope, ws%rope_cs, ws%rope_sn)
          else
            call ft_rope_kv_store_f32(ws%k, ws%v, kv%k(:, :, pos0 + 1, slot), kv%v(:, :, pos0 + 1, slot), &
                                      model%hp%n_kv_heads, model%hp%d_head, model%hp%n_rot, &
                                      model%hp%rope_is_neox, model%layers(l)%use_rope, ws%rope_cs, ws%rope_sn)
          end if
          if (pos0 + 1 > kv%n_used) kv%n_used = pos0 + 1
          if (do_qcap .and. l == qcap_l) q_capture(1:q_dim) = ws%q(1:q_dim)
          if (do_trace .and. l == 1) trace%l0_q_l2 = vec_l2_f64(ws%q, q_dim)
        else
          if (model%layers(l)%use_rope) then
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
          end if
          if (do_dump) then
            call dump_op(du, "Qcur", l - 1, pos0, ws%q, q_dim)
            call dump_op(du, "Kcur", l - 1, pos0, ws%k, kv_dim)
            call dump_op(du, "Vcur", l - 1, pos0, ws%v, kv_dim)
          end if
          if (do_qcap .and. l == qcap_l) q_capture(1:q_dim) = ws%q(1:q_dim)
          if (do_trace .and. l == 1) trace%l0_q_l2 = vec_l2_f64(ws%q, q_dim)

          call ft_kv_cache_store(kv, slot, pos0, ws%k, ws%v, status)
          if (.not. ft_is_ok(status)) return
        end if

        ! K9: causal GQA attention (with optional sliding window) over [win_s..n_pos]
        win_s = 1
        if (model%layers(l)%swa_window > 0) win_s = max(1, n_pos - model%layers(l)%swa_window + 1)
        if (kv%kv_type == FT_KV_Q8_0) then
          if (do_par) then
            call ft_attention_gqa_q8kv_dc(ws%att_out, ws%q, &
                                          kv%k_q8(:, :, :, slot), kv%k_q8_sc(:, :, :, slot), &
                                          kv%v_q8(:, :, :, slot), kv%v_q8_sc(:, :, :, slot), &
                                          n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                          model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d, win_s)
          else
            call ft_attention_gqa_q8kv_ref(ws%att_out, ws%q, &
                                           kv%k_q8(:, :, :, slot), kv%k_q8_sc(:, :, :, slot), &
                                           kv%v_q8(:, :, :, slot), kv%v_q8_sc(:, :, :, slot), &
                                           n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                           model%hp%d_head, ws%att_scores, ws%att_probs, win_s)
          end if
        else if (kv%kv_type == FT_KV_F16) then
          if (do_par .and. ft_grouped_heads_fit(model%hp%n_heads, model%hp%n_kv_heads, model%hp%d_head)) then
            call ft_attention_gqa_f16kv_grouped_dc(ws%att_out, ws%q, &
                                                   kv%k_f16(:, :, :, slot), kv%v_f16(:, :, :, slot), &
                                                   n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                                   model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d, win_s)
          else if (do_par) then
            call ft_attention_gqa_f16kv_dc(ws%att_out, ws%q, &
                                           kv%k_f16(:, :, :, slot), kv%v_f16(:, :, :, slot), &
                                           n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                           model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d, win_s)
          else
            call ft_attention_gqa_f16kv_ref(ws%att_out, ws%q, &
                                            kv%k_f16(:, :, :, slot), kv%v_f16(:, :, :, slot), &
                                            n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                            model%hp%d_head, ws%att_scores, ws%att_probs, win_s)
          end if
        else if (do_det) then
          call ft_attention_gqa_portable(ws%att_out, ws%q, &
                                         kv%k(:, :, :, slot), kv%v(:, :, :, slot), &
                                         n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                         model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d, win_s)
        else if (do_par) then
          call ft_attention_gqa_f32_dc(ws%att_out, ws%q, &
                                       kv%k(:, :, :, slot), kv%v(:, :, :, slot), &
                                       n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                       model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d, win_s)
        else
          call ft_attention_gqa_f32_ref(ws%att_out, ws%q, &
                                        kv%k(:, :, :, slot), kv%v(:, :, :, slot), &
                                        n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                        model%hp%d_head, ws%att_scores, ws%att_probs, win_s)
        end if
        if (do_dump) call dump_op(du, "kqv", l - 1, pos0, ws%att_out, q_dim)

        if (model%hp%gated_attention) call apply_gate(ws%att_out, ws%gate, q_dim, do_det)
        ! K4/K6: output projection + optional bias + optional post-norm + K12 residual
        call matvec_weight_dispatch(ws%xb2, model%layers(l)%wo, ws%att_out, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
        if (allocated(model%layers(l)%bo)) call ft_bias_add_f32_ref(ws%xb2, model%layers(l)%bo, d)
        if (allocated(model%layers(l)%attn_post_norm)) then
          call rmsnorm_inplace(ws%xb2, d, model%layers(l)%attn_post_norm, model%hp%rms_eps)
        end if
      end if
      if (do_dump) call dump_op(du, "attn_out", l - 1, pos0, ws%xb2, d)
      if (do_trace .and. l == 1) trace%l0_attn_out_l2 = vec_l2_f64(ws%xb2, d)

      call ft_residual_add_f32_ref(ws%x, ws%xb2, d)
      if (do_dump) call dump_op(du, "ffn_inp", l - 1, pos0, ws%x, d)

      ! K4/K6: dense FFN (fused RMSNorm+quant + single-barrier Gate+Up) or Sparse MoE FFN
      if (model%layers(l)%is_moe) then
        if (allocated(model%layers(l)%ffn_norm)) then
          call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%layers(l)%ffn_norm, model%hp%rms_eps)
        else
          ws%xb(1:d) = ws%x(1:d)
        end if
        if (do_dump) call dump_op(du, "ffn_norm", l - 1, pos0, ws%xb, d)
        call moe_ffn_token(model%layers(l), l, model%experts, model%hp, ws%xb, ws%xb2, ws, &
                           do_opt, do_par, do_det, status)
        if (.not. ft_is_ok(status)) then
          kv%n_used = min(kv%n_used, pos0) ! this position is incomplete
          return
        end if
        if (allocated(model%layers(l)%ffn_post_norm)) then
          call rmsnorm_inplace(ws%xb2, d, model%layers(l)%ffn_post_norm, model%hp%rms_eps)
        end if
        if (do_dump) call dump_op(du, "ffn_moe_out", l - 1, pos0, ws%xb2, d)
      else
        tg = ggml_to_qt(model%layers(l)%wgate%ggml_type)
        tu = ggml_to_qt(model%layers(l)%wup%ggml_type)
        if (do_par .and. allocated(model%layers(l)%ffn_norm) .and. &
            (needs_q8_k(tg) .or. needs_q8_k(tu)) .and. &
            .not. (needs_q8_0(tg) .or. needs_q8_0(tu))) then
          call ft_rmsnorm_quant_q8_k(ws%xb, ws%x, model%layers(l)%ffn_norm, d, model%hp%rms_eps, &
                                     ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums)
        else if (do_par .and. allocated(model%layers(l)%ffn_norm) .and. &
                 (needs_q8_0(tg) .or. needs_q8_0(tu)) .and. &
                 .not. (needs_q8_k(tg) .or. needs_q8_k(tu))) then
          call ft_rmsnorm_quant_q8_0(ws%xb, ws%x, model%layers(l)%ffn_norm, d, model%hp%rms_eps, &
                                     ws%act_q8_scales, ws%act_q8_vals)
        else
          if (allocated(model%layers(l)%ffn_norm)) then
            call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%layers(l)%ffn_norm, model%hp%rms_eps)
          else
            ws%xb(1:d) = ws%x(1:d)
          end if
          if (needs_q8_0(tg) .or. needs_q8_0(tu)) then
            call ft_quantize_q8_0_ref(ws%xb, d, ws%act_q8_scales, ws%act_q8_vals)
          end if
          if (needs_q8_k(tg) .or. needs_q8_k(tu)) then
            call ft_quantize_q8_k_ref(ws%xb, d, ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums)
          end if
        end if
        if (do_dump) call dump_op(du, "ffn_norm", l - 1, pos0, ws%xb, d)

        if (do_par .and. model%layers(l)%wgate%ggml_type == GGML_TYPE_F32 .and. &
            model%layers(l)%wup%ggml_type == GGML_TYPE_F32) then
          call ft_matvec_gate_up_f32_dc(ws%hb, ws%hb2, &
                                        model%layers(l)%wgate%f32, model%layers(l)%wup%f32, ws%xb)
          call lora_add_vec(ws%hb, model%layers(l)%wgate, ws%xb, .true.)
          call lora_add_vec(ws%hb2, model%layers(l)%wup, ws%xb, .true.)
        else if (do_par .and. tg > 0 .and. tu > 0 .and. &
                 allocated(model%layers(l)%wgate%raw) .and. allocated(model%layers(l)%wup%raw) .and. &
                 (model%layers(l)%wgate%is_le .eqv. model%layers(l)%wup%is_le)) then
          call ft_matvec_gate_up_q_dc(ws%hb, ws%hb2, &
                                      model%layers(l)%wgate%raw, model%layers(l)%wup%raw, &
                                      tg, tu, d, n_ff, model%layers(l)%wgate%is_le, ws%xb, &
                                      ws%act_q8_scales, ws%act_q8_vals, &
                                      ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums)
          call lora_add_vec(ws%hb, model%layers(l)%wgate, ws%xb, .true.)
          call lora_add_vec(ws%hb2, model%layers(l)%wup, ws%xb, .true.)
        else
          call matvec_weight_prequant(ws%hb, model%layers(l)%wgate, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                      ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
          call matvec_weight_prequant(ws%hb2, model%layers(l)%wup, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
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
        if (allocated(model%layers(l)%ffn_post_norm)) then
          call rmsnorm_inplace(ws%xb2, d, model%layers(l)%ffn_post_norm, model%hp%rms_eps)
        end if
        if (do_dump) call dump_op(du, "ffn_out", l - 1, pos0, ws%xb2, d)
      end if

      ! K12: residual
      call ft_residual_add_f32_ref(ws%x, ws%xb2, d)
      if (do_cap) layer_states(1:d, l) = ws%x(1:d)
      if (do_dump) call dump_op(du, "l_out", l - 1, pos0, ws%x, d)
      if (do_trace .and. l == 1) trace%l0_out_l2 = vec_l2_f64(ws%x, d)
    end do

    if (do_logits) then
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
    end if

    if (model%hp%n_recurrent > 0) kv%n_seen = pos0 + 1
    status = ft_status_ok()
  end subroutine ft_forward_token_ref

  !> Refuse a cache made for another shape of model.
  subroutine check_cache(model, kv, status)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(in) :: kv
    type(ft_status_t), intent(out) :: status
    integer :: n_recurrent

    n_recurrent = 0
    if (allocated(kv%recurrent)) n_recurrent = size(kv%recurrent)
    status = ft_status_ok()
    if (kv%n_layers /= model%hp%n_layers - model%hp%n_recurrent .or. n_recurrent /= model%hp%n_recurrent .or. &
        kv%n_kv_heads /= model%hp%n_kv_heads .or. kv%d_h /= model%hp%d_head .or. &
        kv%n_ctx <= 0 .or. kv%n_ctx > model%hp%n_ctx) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache shape does not match model, use ft_model_cache_init")
    else if (n_recurrent > 0) then
      if (size(kv%recurrent(1)%s, 3) /= model%hp%delta%heads .or. size(kv%recurrent(1)%s, 1) /= model%hp%delta%d .or. &
          size(kv%recurrent(1)%hist, 2) /= model%hp%delta%kernel - 1 .or. &
          size(kv%recurrent(1)%hist, 1) /= model%hp%delta%d * (2 * model%hp%delta%key_heads + model%hp%delta%heads)) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "recurrent state does not match model")
      end if
    end if
  end subroutine check_cache

  !> Make sure the next token belongs at pos0. Position 0 starts a new text.
  !> Recurrent state has absorbed every earlier token, so from any other place
  !> the answer would be wrong without a sign of it.
  subroutine go_to(kv, pos0, status)
    type(ft_kv_cache_t), intent(inout) :: kv
    integer, intent(in) :: pos0
    type(ft_status_t), intent(out) :: status
    integer :: kept

    status = ft_status_ok()
    if (.not. allocated(kv%recurrent)) return
    if (pos0 == 0 .and. kv%n_seen /= 0) call ft_kv_cache_rewind(kv, 0, kept)
    if (kv%n_seen /= pos0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "this model cannot continue from an earlier position, " // &
                             "use ft_kv_cache_rewind and start from the count it returns")
      return
    end if
    kv%n_seen = -1 ! until the step is complete
  end subroutine go_to

  !> qg holds a query then a gate for each head. Pack the queries at its front
  !> and move the gates out.
  pure subroutine split_gate(qg, gate, n_heads, d_head)
    real(real32), contiguous, intent(inout) :: qg(:)
    real(real32), contiguous, intent(out) :: gate(:)
    integer, intent(in) :: n_heads, d_head
    integer :: h, i

    do h = 0, n_heads - 1
      do i = 1, d_head
        gate(h * d_head + i) = qg((2 * h + 1) * d_head + i)
        qg(h * d_head + i) = qg(2 * h * d_head + i)
      end do
    end do
  end subroutine split_gate

  pure subroutine apply_gate(x, gate, n, portable)
    real(real32), contiguous, intent(inout) :: x(:)
    real(real32), contiguous, intent(in) :: gate(:)
    integer, intent(in) :: n
    logical, intent(in) :: portable
    integer :: i

    do i = 1, n
      x(i) = x(i) * ft_sigmoid(gate(i), portable)
    end do
  end subroutine apply_gate

  !> Linear attention for the token whose normalized input is ws%xb. Leaves its
  !> output in ws%xb2.
  subroutine linear_attention_token(layer, hp, cell, ws, do_opt, do_par, do_det)
    type(ft_layer_t), intent(in) :: layer
    type(ft_hparams_t), intent(in) :: hp
    type(ft_recurrent_t), intent(inout) :: cell
    type(ft_workspace_t), intent(inout) :: ws
    logical, intent(in) :: do_opt, do_par, do_det
    integer :: d, qt(4)

    d = hp%n_embd
    qt = [ggml_to_qt(layer%wqkv%ggml_type), ggml_to_qt(layer%wz%ggml_type), &
          ggml_to_qt(layer%walpha%ggml_type), ggml_to_qt(layer%wbeta%ggml_type)]
    if (needs_q8_0(qt(1)) .or. needs_q8_0(qt(2)) .or. needs_q8_0(qt(3)) .or. needs_q8_0(qt(4))) then
      call ft_quantize_q8_0_ref(ws%xb, d, ws%act_q8_scales, ws%act_q8_vals)
    end if
    if (needs_q8_k(qt(1)) .or. needs_q8_k(qt(2)) .or. needs_q8_k(qt(3)) .or. needs_q8_k(qt(4))) then
      call ft_quantize_q8_k_ref(ws%xb, d, ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums)
    end if
    call matvec_weight_prequant(ws%delta%qkv(:, 1), layer%wqkv, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    call matvec_weight_prequant(ws%delta%z(:, 1), layer%wz, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    call matvec_weight_prequant(ws%delta%alpha(:, 1), layer%walpha, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    call matvec_weight_prequant(ws%delta%beta(:, 1), layer%wbeta, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    call ft_delta_mix(ws%delta, 1, cell%s, cell%hist, layer%conv, layer%delta_a, layer%delta_dt, layer%delta_norm, &
                      hp%rms_eps, hp%delta, do_opt .or. do_par, do_det)
    call matvec_weight_dispatch(ws%xb2, layer%wo, ws%delta%y(:, 1), ws%act_q8_scales, ws%act_q8_vals, &
                                ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
  end subroutine linear_attention_token

  !> The same for nb tokens, with inputs in x and outputs in y.
  subroutine linear_attention_batch(layer, hp, cell, work, x, y, nb, q8_sc, q8_q, qk_sc, qk_q, qk_bs, do_det)
    type(ft_layer_t), intent(in) :: layer
    type(ft_hparams_t), intent(in) :: hp
    type(ft_recurrent_t), intent(inout) :: cell
    type(ft_delta_work_t), intent(inout) :: work
    real(real32), contiguous, intent(in) :: x(:, :)
    real(real32), contiguous, intent(inout) :: y(:, :), q8_sc(:, :), qk_sc(:, :)
    integer, intent(in) :: nb
    integer(int8), contiguous, intent(inout) :: q8_q(:, :)
    integer(int16), contiguous, intent(inout) :: qk_q(:, :)
    integer(int32), contiguous, intent(inout) :: qk_bs(:, :)
    logical, intent(in) :: do_det
    integer :: d, qt(4), t

    d = hp%n_embd
    qt = [ggml_to_qt(layer%wqkv%ggml_type), ggml_to_qt(layer%wz%ggml_type), &
          ggml_to_qt(layer%walpha%ggml_type), ggml_to_qt(layer%wbeta%ggml_type)]
    if (needs_q8_0(qt(1)) .or. needs_q8_0(qt(2)) .or. needs_q8_0(qt(3)) .or. needs_q8_0(qt(4))) then
      do t = 1, nb
        call ft_quantize_q8_0_ref(x(:, t), d, q8_sc(:, t), q8_q(:, t))
      end do
    end if
    if (needs_q8_k(qt(1)) .or. needs_q8_k(qt(2)) .or. needs_q8_k(qt(3)) .or. needs_q8_k(qt(4))) then
      do t = 1, nb
        call ft_quantize_q8_k_wide(x(:, t), d, qk_sc(:, t), qk_q(:, t), qk_bs(:, t))
      end do
    end if
    call matmul_weight_prequant(work%qkv, layer%wqkv, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    call matmul_weight_prequant(work%z, layer%wz, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    call matmul_weight_prequant(work%alpha, layer%walpha, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    call matmul_weight_prequant(work%beta, layer%wbeta, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    call ft_delta_mix(work, nb, cell%s, cell%hist, layer%conv, layer%delta_a, layer%delta_dt, layer%delta_norm, &
                      hp%rms_eps, hp%delta, .true., do_det)
    call matmul_weight_dispatch(y, layer%wo, work%y, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
  end subroutine linear_attention_batch

  !> Project an arbitrary residual-stream hidden state h_in(1:n_embd) through
  !> output_norm and lm_head (powers logit-lens layer introspection).
  subroutine ft_project_hidden_to_logits(model, ws, h_in, logits_out, status, use_opt, use_par)
    type(ft_model_t), intent(in) :: model
    type(ft_workspace_t), intent(inout) :: ws
    real(real32), contiguous, intent(in) :: h_in(:)
    real(real32), contiguous, intent(out) :: logits_out(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par
    logical :: do_opt, do_par

    if (.not. model%loaded .or. .not. ws%initialized) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "model and workspace must be initialized")
      return
    end if
    if (size(h_in) < model%hp%n_embd .or. size(logits_out) < model%hp%n_vocab) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "hidden or logits buffer too small")
      return
    end if

    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par

    call ft_rmsnorm_f32_ref(ws%xb, h_in(1:model%hp%n_embd), model%output_norm, model%hp%rms_eps)
    if (model%hp%tied_embeddings) then
      call matvec_weight_dispatch(logits_out, model%token_embd, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    else
      call matvec_weight_dispatch(logits_out, model%output_weight, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
    end if
    status = ft_status_ok()
  end subroutine ft_project_hidden_to_logits

  !> Return the last normalized prompt feature in ws%xb without computing
  !> vocabulary scores. Reuse only an existing prefix of the same sequence.
  !> On success ws%logits is cleared and the logical KV ends at the new suffix.
  subroutine ft_prefill_features(model,kv,ws,ids,status,use_opt,use_par,deterministic,start_pos0)
    type(ft_model_t),intent(in) :: model
    type(ft_kv_cache_t),intent(inout) :: kv
    type(ft_workspace_t),intent(inout) :: ws
    integer(int32),contiguous,intent(in) :: ids(:)
    type(ft_status_t),intent(out) :: status
    logical,intent(in),optional :: use_opt,use_par,deterministic
    integer,intent(in),optional :: start_pos0
    integer :: p0,i,n
    logical :: opt,par,det

    p0=0
    if (present(start_pos0)) p0=start_pos0
    status=ft_status_err(FT_ERR_INVALID_ARG,"features require initialized model, workspace and valid KV prefix")
    if (.not.model%loaded.or..not.ws%initialized) return
    if (p0<0.or.p0>kv%n_used.or.kv%n_ctx<1.or.kv%n_used>kv%n_ctx) return
    if (size(ids,kind=int64)<1.or.size(ids,kind=int64)>kv%n_ctx-p0) then
      status=ft_status_err(FT_ERR_LIMIT,"feature prompt must fit the active context")
      return
    end if
    if (any(ids<0).or.any(ids>=model%hp%n_vocab)) then
      status=ft_status_err(FT_ERR_INVALID_ARG,"feature token outside vocabulary")
      return
    end if
    n=size(ids)
    opt=.false.
    par=.false.
    det=.false.
    if (present(use_opt)) opt=use_opt
    if (present(use_par)) par=use_par
    if (present(deterministic)) det=deterministic
    if ((opt.or.par).and.n>=2) then
      call prefill_batched(model,kv,ws,ids,status,do_opt=opt,do_par=par,do_det=det,p0=p0, &
                           width=FT_PREFILL_TBLK,features_only=.true.)
    else
      do i=1,n
        call ft_forward_token_ref(model,kv,ws,ids(i),p0+i-1,status,use_opt=opt,use_par=par, &
                                  deterministic=det,compute_logits=.false.)
        if (.not.ft_is_ok(status)) exit
      end do
      if (ft_is_ok(status)) call ft_rmsnorm_f32_ref(ws%xb,ws%x,model%output_norm,model%hp%rms_eps)
    end if
    if (.not.ft_is_ok(status)) then
      kv%n_used=p0
      return
    end if
    kv%n_used=p0+n
    ws%logits=0.0_real32
  end subroutine ft_prefill_features

  !> Prefill prompt_ids(1:n) at positions 0..n-1 into the KV cache.
  !> Leaves ws%logits holding the logits after the final prompt token.
  !> When use_opt or use_par is active and dump_unit is absent, processes chunks
  !> of up to FT_PREFILL_TBLK prompt tokens simultaneously so each weight block
  !> is fetched and unpacked once per chunk, and computes lm_head only on the
  !> final prompt token (T0 bit-identical to sequential prefill).
  subroutine ft_prefill_ref(model, kv, ws, prompt_ids, status, dump_unit, last_trace, &
                            use_opt, use_par, deterministic, start_pos0, tile_size)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: dump_unit, start_pos0, tile_size
    type(ft_token_trace_t), intent(out), optional :: last_trace
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_opt, do_par, do_det
    integer :: i, n_prompt, p0, width

    n_prompt = size(prompt_ids)
    p0 = 0
    if (present(start_pos0)) p0 = start_pos0
    if (n_prompt <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids must not be empty")
      return
    end if
    if (p0 < 0 .or. p0 > kv%n_ctx - n_prompt) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt length exceeds active context_length")
      return
    end if
    if (p0 > kv%n_used) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "start_pos0 is past the tokens in the KV cache")
      return
    end if

    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    width = FT_PREFILL_TBLK
    if (present(tile_size)) width = tile_size
    if (width < 1 .or. width > FT_PREFILL_TBLK) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prefill tile size must be in 1..64")
      return
    end if
    if (.not. present(dump_unit) .and. (do_opt .or. do_par) .and. n_prompt >= 2 .and. width > 1) then
      call prefill_batched(model, kv, ws, prompt_ids, status, last_trace, do_opt, do_par, do_det, p0, width)
      return
    end if

    do i = 1, n_prompt
      if (model%hp%n_recurrent > 0) then
        if (i == 1 .and. p0 > 0 .and. p0 - max(0, kv%n_marked) >= width) call ft_kv_cache_mark(kv)
        if (i > 1 .and. mod(i - 1, width) == 0) call ft_kv_cache_mark(kv)
        if (i == n_prompt - MARK_TAIL + 1 .and. p0 + i > 1) call ft_kv_cache_mark(kv)
      end if
      if (i == n_prompt .and. present(last_trace)) then
        call ft_forward_token_ref(model, kv, ws, prompt_ids(i), p0 + i - 1, status, &
                                  dump_unit=dump_unit, trace=last_trace, &
                                  use_opt=use_opt, use_par=use_par, deterministic=deterministic, &
                                  compute_logits=.true.)
      else
        call ft_forward_token_ref(model, kv, ws, prompt_ids(i), p0 + i - 1, status, &
                                  dump_unit=dump_unit, use_opt=use_opt, use_par=use_par, &
                                  deterministic=deterministic, &
                                  compute_logits=(present(dump_unit) .or. i == n_prompt))
      end if
      if (.not. ft_is_ok(status)) then
        kv%n_used = min(kv%n_used, p0)
        return
      end if
    end do
    status = ft_status_ok()
  end subroutine ft_prefill_ref

  !> Evaluate a contiguous batch of tokens token_ids(1:n) at positions
  !> start_pos0..start_pos0+n-1 and return full-vocabulary logits for EVERY
  !> position in all_logits(1:n_vocab, 1:n). Uses batched weight matmuls
  !> (including batched lm_head) under use_opt/use_par so verifying K draft
  !> tokens reads model weights only once per chunk.
  subroutine ft_forward_batch_logits(model, kv, ws, token_ids, start_pos0, all_logits, &
                                     status, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: token_ids(:)
    integer, intent(in) :: start_pos0
    real(real32), contiguous, intent(out) :: all_logits(:, :)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    logical :: do_opt, do_par, do_det
    integer :: n_tok, i

    n_tok = size(token_ids)
    if (n_tok <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "token_ids must not be empty")
      return
    end if
    if (size(all_logits, 1) < model%hp%n_vocab .or. size(all_logits, 2) < n_tok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "all_logits buffer too small")
      return
    end if
    if (start_pos0 < 0 .or. start_pos0 > kv%n_ctx - n_tok) then
      status = ft_status_err(FT_ERR_LIMIT, "batch positions exceed active context_length")
      return
    end if

    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    if ((do_opt .or. do_par) .and. n_tok >= 2) then
      call prefill_batched(model, kv, ws, token_ids, status, do_opt=do_opt, &
                           do_par=do_par, do_det=do_det, p0=start_pos0, width=FT_PREFILL_TBLK, all_logits=all_logits)
      return
    end if

    do i = 1, n_tok
      call ft_forward_token_ref(model, kv, ws, token_ids(i), start_pos0 + i - 1, status, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                compute_logits=.true.)
      if (.not. ft_is_ok(status)) then
        kv%n_used = min(kv%n_used, start_pos0)
        return
      end if
      all_logits(1:model%hp%n_vocab, i) = ws%logits(1:model%hp%n_vocab)
    end do
    status = ft_status_ok()
  end subroutine ft_forward_batch_logits

  !> Multi-token batched prompt prefill (chunks of up to FT_PREFILL_TBLK tokens).
  !> Bit-identical to token-by-token prefill under use_opt / use_par while cutting
  !> DRAM weight traffic up to 8x and skipping unused non-final lm_head projections
  !> unless all_logits is requested (e.g. speculative decoding verification).
  subroutine prefill_batched(model, kv, ws, prompt_ids, status, last_trace, do_opt, do_par, do_det, p0, width, &
                             all_logits, features_only)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    type(ft_status_t), intent(out) :: status
    type(ft_token_trace_t), intent(out), optional :: last_trace
    logical, intent(in) :: do_opt, do_par, do_det
    integer, intent(in) :: p0, width
    logical, intent(in), optional :: features_only
    real(real32), contiguous, intent(out), optional :: all_logits(:, :)
    integer :: n_prompt, d, n_ff, q_dim, kv_dim, n_rot, max_dim, n_q8_blk, n_qk_sb
    integer :: start_idx, nb, t, l, pos0, n_pos, win_s, tile, slot
    integer :: tq, tk, tv, tg, tu
    logical :: do_trace, is_last_chunk, do_all_logits
    real(real32), allocatable :: x_blk(:, :), xb_blk(:, :), xb2_blk(:, :)
    real(real32), allocatable :: q_blk(:, :), k_blk(:, :), v_blk(:, :), att_blk(:, :)
    real(real32), allocatable :: hb_blk(:, :), hb2_blk(:, :), hbo_blk(:, :)
    real(real32), allocatable :: cs_blk(:, :), sn_blk(:, :)
    real(real32), allocatable :: q8_sc(:, :), qk_sc(:, :), lm_blk(:, :)
    real(real32), allocatable :: att_work_3d(:, :, :)
    integer(int8), allocatable :: q8_q(:, :)
    integer(int16), allocatable :: qk_q(:, :)
    integer(int32), allocatable :: qk_bs(:, :)
    integer :: gated
    real(real32), allocatable :: qg_blk(:, :), gate_blk(:, :)
    type(moe_scratch_t) :: moe
    type(ft_delta_work_t) :: delta
    integer :: astat

    if (.not. model%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "model is not loaded")
      return
    end if
    if (.not. ws%initialized) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "workspace is not initialized")
      return
    end if
    call check_cache(model, kv, status)
    if (.not. ft_is_ok(status)) return
    if (ws%n_embd /= model%hp%n_embd .or. ws%n_ff /= model%hp%n_ff .or. &
        ws%n_vocab /= model%hp%n_vocab .or. ws%n_ctx < kv%n_ctx) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "workspace shape does not match model")
      return
    end if

    n_prompt = size(prompt_ids)
    do t = 1, n_prompt
      if (prompt_ids(t) < 0_int32 .or. int(prompt_ids(t)) >= model%hp%n_vocab) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "token_id out of vocabulary range")
        return
      end if
    end do

    d      = model%hp%n_embd
    n_ff   = model%hp%n_ff
    q_dim  = ws%q_dim
    kv_dim = ws%kv_dim
    n_rot  = model%hp%n_rot
    max_dim = max(max(d, n_ff), q_dim)
    if (model%hp%n_recurrent > 0) max_dim = max(max_dim, model%hp%delta%d * model%hp%delta%heads)
    n_q8_blk = max(1, (max_dim + FT_QK8_0 - 1) / FT_QK8_0)
    n_qk_sb  = max(1, (max_dim + FT_QK_K - 1) / FT_QK_K)
    do_trace = present(last_trace)
    do_all_logits = present(all_logits)

    tile = min(width,n_prompt)
    allocate (x_blk(d, tile), xb_blk(d, tile), xb2_blk(d, tile), &
              q_blk(q_dim, tile), k_blk(kv_dim, tile), v_blk(kv_dim, tile), att_blk(q_dim, tile), &
              hb_blk(n_ff, tile), hb2_blk(n_ff, tile), hbo_blk(n_ff, tile), &
              cs_blk(max(1, n_rot / 2), tile), sn_blk(max(1, n_rot / 2), tile), &
              q8_sc(n_q8_blk, tile), q8_q(max_dim, tile), &
              qk_sc(n_qk_sb, tile), qk_q(max_dim, tile), qk_bs(16 * n_qk_sb, tile), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for prefill scratch, try a shorter prompt or tile")
      return
    end if
    if (do_par .and. .not. do_det) then
      allocate (att_work_3d(max(1, p0 + n_prompt), model%hp%n_heads, tile), stat=astat)
    end if
    if (astat == 0 .and. do_all_logits) allocate (lm_blk(model%hp%n_vocab, tile), stat=astat)
    if (astat == 0 .and. model%hp%n_experts > 0) call moe_scratch_init(moe, model%hp, tile, astat)
    gated = merge(q_dim, 0, model%hp%gated_attention)
    if (astat == 0) allocate (qg_blk(2 * gated, tile), gate_blk(gated, tile), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for prefill scratch, try a shorter prompt or tile")
      return
    end if

    if (model%hp%n_recurrent > 0) then
      call ft_delta_work_init(delta, model%hp%delta, tile, status)
      if (.not. ft_is_ok(status)) return
      call go_to(kv, p0, status)
      if (.not. ft_is_ok(status)) return
    end if

    do start_idx = 1, n_prompt, tile
      if (model%hp%n_recurrent > 0) then
        kv%n_seen = p0 + start_idx - 1
        if (.not. do_all_logits .and. kv%n_seen > 0) then
          if (start_idx > 1 .or. kv%n_seen - max(0, kv%n_marked) >= width) call ft_kv_cache_mark(kv)
        end if
        kv%n_seen = -1
      end if
      nb = min(tile, n_prompt - start_idx + 1)
      is_last_chunk = (start_idx + nb - 1 == n_prompt)

      ! Embed chunk tokens and build RoPE tables
      do t = 1, nb
        pos0 = p0 + start_idx + t - 2
        call embed_weight_ref(x_blk(:, t), model%token_embd, prompt_ids(start_idx + t - 1))
        if (model%hp%yarn_scale > 1.0_real32) then
          call ft_rope_table_yarn_ref(cs_blk(:, t), sn_blk(:, t), pos0, n_rot, &
                                      model%hp%rope_freq_base, model%hp%yarn_scale, &
                                      max(1, model%hp%yarn_orig_ctx), &
                                      model%hp%yarn_beta_fast, model%hp%yarn_beta_slow, &
                                      model%hp%yarn_attn_factor, do_det, model%rope_freqs)
        else
          call ft_rope_table_ref(cs_blk(:, t), sn_blk(:, t), pos0, n_rot, &
                                 model%hp%rope_freq_base, model%hp%rope_freq_scale, do_det, &
                                 model%rope_freqs)
        end if
      end do
      if (do_trace .and. is_last_chunk) then
        last_trace%valid = .true.
        last_trace%input_token_id = prompt_ids(n_prompt)
        last_trace%pos0 = p0 + n_prompt - 1
        last_trace%embd_l2 = vec_l2_f64(x_blk(:, nb), d)
      end if

      do l = 1, model%hp%n_layers
        ! K7: attention pre-norm (optional for post-norm architectures)
        do t = 1, nb
          if (allocated(model%layers(l)%attn_norm)) then
            call ft_rmsnorm_f32_ref(xb_blk(:, t), x_blk(:, t), model%layers(l)%attn_norm, model%hp%rms_eps)
          else
            xb_blk(1:d, t) = x_blk(1:d, t)
          end if
        end do
        if (do_trace .and. is_last_chunk .and. l == 1) then
          last_trace%l0_attn_norm_l2 = vec_l2_f64(xb_blk(:, nb), d)
        end if

        slot = model%layers(l)%slot
        if (model%layers(l)%is_recurrent) then
          call linear_attention_batch(model%layers(l), model%hp, kv%recurrent(slot), delta, xb_blk, xb2_blk, nb, &
                                      q8_sc, q8_q, qk_sc, qk_q, qk_bs, do_det)
        else
          ! Quantize chunk once for QKV
          tq = ggml_to_qt(model%layers(l)%wq%ggml_type)
          tk = ggml_to_qt(model%layers(l)%wk%ggml_type)
          tv = ggml_to_qt(model%layers(l)%wv%ggml_type)
          if (needs_q8_0(tq) .or. needs_q8_0(tk) .or. needs_q8_0(tv)) then
            do t = 1, nb
              call ft_quantize_q8_0_ref(xb_blk(:, t), d, q8_sc(:, t), q8_q(:, t))
            end do
          end if
          if (needs_q8_k(tq) .or. needs_q8_k(tk) .or. needs_q8_k(tv)) then
            do t = 1, nb
              call ft_quantize_q8_k_wide(xb_blk(:, t), d, qk_sc(:, t), qk_q(:, t), qk_bs(:, t))
            end do
          end if

          ! Batched Q, K, V projections (each weight row loaded & unpacked once for nb tokens)
          if (model%hp%gated_attention) then
            call matmul_weight_prequant(qg_blk, model%layers(l)%wq, xb_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
            do t = 1, nb
              call split_gate(qg_blk(:, t), gate_blk(:, t), model%hp%n_heads, model%hp%d_head)
              q_blk(:, t) = qg_blk(1:q_dim, t)
            end do
          else
            call matmul_weight_prequant(q_blk, model%layers(l)%wq, xb_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
          end if
          call matmul_weight_prequant(k_blk, model%layers(l)%wk, xb_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
          call matmul_weight_prequant(v_blk, model%layers(l)%wv, xb_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)

          ! Biases, optional QK norm, RoPE (skipped on NoPE layers), KV store
          do t = 1, nb
            pos0 = p0 + start_idx + t - 2
            if (allocated(model%layers(l)%bq)) call ft_bias_add_f32_ref(q_blk(:, t), model%layers(l)%bq, q_dim)
            if (allocated(model%layers(l)%bk)) call ft_bias_add_f32_ref(k_blk(:, t), model%layers(l)%bk, kv_dim)
            if (allocated(model%layers(l)%bv)) call ft_bias_add_f32_ref(v_blk(:, t), model%layers(l)%bv, kv_dim)
            if (allocated(model%layers(l)%attn_q_norm)) then
              if (model%hp%qk_norm_full) then
                call rmsnorm_inplace(q_blk(:, t), q_dim, model%layers(l)%attn_q_norm, model%hp%rms_eps)
              else
                call rmsnorm_heads_inplace(q_blk(:, t), model%hp%n_heads, model%hp%d_head, &
                                           model%layers(l)%attn_q_norm, model%hp%rms_eps)
              end if
            end if
            if (allocated(model%layers(l)%attn_k_norm)) then
              if (model%hp%qk_norm_full) then
                call rmsnorm_inplace(k_blk(:, t), kv_dim, model%layers(l)%attn_k_norm, model%hp%rms_eps)
              else
                call rmsnorm_heads_inplace(k_blk(:, t), model%hp%n_kv_heads, model%hp%d_head, &
                                           model%layers(l)%attn_k_norm, model%hp%rms_eps)
              end if
            end if
            if (model%layers(l)%use_rope) then
              if (model%hp%rope_is_neox) then
                call ft_rope_apply_neox_ref(q_blk(:, t), model%hp%n_heads, model%hp%d_head, &
                                            n_rot, cs_blk(:, t), sn_blk(:, t))
                call ft_rope_apply_neox_ref(k_blk(:, t), model%hp%n_kv_heads, model%hp%d_head, &
                                            n_rot, cs_blk(:, t), sn_blk(:, t))
              else
                call ft_rope_apply_normal_ref(q_blk(:, t), model%hp%n_heads, model%hp%d_head, &
                                              n_rot, cs_blk(:, t), sn_blk(:, t))
                call ft_rope_apply_normal_ref(k_blk(:, t), model%hp%n_kv_heads, model%hp%d_head, &
                                              n_rot, cs_blk(:, t), sn_blk(:, t))
              end if
            end if
            call ft_kv_cache_store(kv, slot, pos0, k_blk(:, t), v_blk(:, t), status)
            if (.not. ft_is_ok(status)) return
          end do
          if (do_trace .and. is_last_chunk .and. l == 1) then
            last_trace%l0_q_l2 = vec_l2_f64(q_blk(:, nb), q_dim)
          end if

          ! Causal GQA attention for each token in the chunk (with optional SWA).
          ! Wave 22: under do_par (.not. do_det), launch all (nb x n_heads) in ONE
          ! batched do concurrent kernel per layer instead of nb separate launches.
          if (do_par .and. .not. do_det) then
            if (kv%kv_type == FT_KV_Q8_0) then
              call ft_attention_gqa_batch_q8kv_dc(att_blk, q_blk, &
                                                  kv%k_q8(:, :, :, slot), kv%k_q8_sc(:, :, :, slot), &
                                                  kv%v_q8(:, :, :, slot), kv%v_q8_sc(:, :, :, slot), &
                                                  p0 + start_idx, nb, model%hp%n_heads, &
                                                  model%hp%n_kv_heads, model%hp%d_head, &
                                                  att_work_3d, model%layers(l)%swa_window)
            else if (kv%kv_type == FT_KV_F16) then
              call ft_attention_gqa_batch_f16kv_dc(att_blk, q_blk, &
                                                   kv%k_f16(:, :, :, slot), kv%v_f16(:, :, :, slot), &
                                                   p0 + start_idx, nb, model%hp%n_heads, &
                                                   model%hp%n_kv_heads, model%hp%d_head, &
                                                   att_work_3d, model%layers(l)%swa_window)
            else
              call ft_attention_gqa_batch_f32_dc(att_blk, q_blk, &
                                                 kv%k(:, :, :, slot), kv%v(:, :, :, slot), &
                                                 p0 + start_idx, nb, model%hp%n_heads, &
                                                 model%hp%n_kv_heads, model%hp%d_head, &
                                                 att_work_3d, model%layers(l)%swa_window)
            end if
          else
            do t = 1, nb
              n_pos = p0 + start_idx + t - 1
              win_s = 1
              if (model%layers(l)%swa_window > 0) win_s = max(1, n_pos - model%layers(l)%swa_window + 1)
              if (kv%kv_type == FT_KV_Q8_0) then
                call ft_attention_gqa_q8kv_ref(att_blk(:, t), q_blk(:, t), &
                                               kv%k_q8(:, :, :, slot), kv%k_q8_sc(:, :, :, slot), &
                                               kv%v_q8(:, :, :, slot), kv%v_q8_sc(:, :, :, slot), &
                                               n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                               model%hp%d_head, ws%att_scores, ws%att_probs, win_s)
              else if (kv%kv_type == FT_KV_F16) then
                call ft_attention_gqa_f16kv_ref(att_blk(:, t), q_blk(:, t), &
                                                kv%k_f16(:, :, :, slot), kv%v_f16(:, :, :, slot), &
                                                n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                                model%hp%d_head, ws%att_scores, ws%att_probs, win_s)
              else if (do_det) then
                call ft_attention_gqa_portable(att_blk(:, t), q_blk(:, t), &
                                               kv%k(:, :, :, slot), kv%v(:, :, :, slot), &
                                               n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                               model%hp%d_head, ws%att_scores_2d, ws%att_probs_2d, win_s)
              else
                call ft_attention_gqa_f32_ref(att_blk(:, t), q_blk(:, t), &
                                              kv%k(:, :, :, slot), kv%v(:, :, :, slot), &
                                              n_pos, model%hp%n_heads, model%hp%n_kv_heads, &
                                              model%hp%d_head, ws%att_scores, ws%att_probs, win_s)
              end if
            end do
          end if

          if (model%hp%gated_attention) then
            do t = 1, nb
              call apply_gate(att_blk(:, t), gate_blk(:, t), q_dim, do_det)
            end do
          end if
          ! Batched wo projection + optional post-norm + residual
          call matmul_weight_dispatch(xb2_blk, model%layers(l)%wo, att_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
          do t = 1, nb
            if (allocated(model%layers(l)%bo)) call ft_bias_add_f32_ref(xb2_blk(:, t), model%layers(l)%bo, d)
            if (allocated(model%layers(l)%attn_post_norm)) then
              call rmsnorm_inplace(xb2_blk(:, t), d, model%layers(l)%attn_post_norm, model%hp%rms_eps)
            end if
          end do
        end if
        if (do_trace .and. is_last_chunk .and. l == 1) then
          last_trace%l0_attn_out_l2 = vec_l2_f64(xb2_blk(:, nb), d)
        end if
        do t = 1, nb
          call ft_residual_add_f32_ref(x_blk(:, t), xb2_blk(:, t), d)
          if (allocated(model%layers(l)%ffn_norm)) then
            call ft_rmsnorm_f32_ref(xb_blk(:, t), x_blk(:, t), model%layers(l)%ffn_norm, model%hp%rms_eps)
          else
            xb_blk(1:d, t) = x_blk(1:d, t)
          end if
        end do

        if (model%layers(l)%is_moe) then
          call moe_ffn_batch(model%layers(l), l, model%experts, model%hp, xb_blk, xb2_blk, nb, ws, moe, &
                             do_opt, do_par, do_det, status)
          if (.not. ft_is_ok(status)) then
            kv%n_used = min(kv%n_used, p0) ! drop the whole prompt
            return
          end if
          do t = 1, nb
            if (allocated(model%layers(l)%ffn_post_norm)) then
              call rmsnorm_inplace(xb2_blk(:, t), d, model%layers(l)%ffn_post_norm, model%hp%rms_eps)
            end if
            call ft_residual_add_f32_ref(x_blk(:, t), xb2_blk(:, t), d)
          end do
        else
          ! Quantize chunk once for Gate + Up
          tg = ggml_to_qt(model%layers(l)%wgate%ggml_type)
          tu = ggml_to_qt(model%layers(l)%wup%ggml_type)
          if (needs_q8_0(tg) .or. needs_q8_0(tu)) then
            do t = 1, nb
              call ft_quantize_q8_0_ref(xb_blk(:, t), d, q8_sc(:, t), q8_q(:, t))
            end do
          end if
          if (needs_q8_k(tg) .or. needs_q8_k(tu)) then
            do t = 1, nb
              call ft_quantize_q8_k_wide(xb_blk(:, t), d, qk_sc(:, t), qk_q(:, t), qk_bs(:, t))
            end do
          end if
          call matmul_gate_up_prequant(hb_blk, hb2_blk, model%layers(l)%wgate, model%layers(l)%wup, &
                                       xb_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)

          do t = 1, nb
            if (allocated(model%layers(l)%bgate)) call ft_bias_add_f32_ref(hb_blk(:, t), model%layers(l)%bgate, n_ff)
            if (allocated(model%layers(l)%bup)) call ft_bias_add_f32_ref(hb2_blk(:, t), model%layers(l)%bup, n_ff)
            if (do_det) then
              call ft_swiglu_portable(hbo_blk(:, t), hb_blk(:, t), hb2_blk(:, t), n_ff)
            else
              call ft_swiglu_f32_ref(hbo_blk(:, t), hb_blk(:, t), hb2_blk(:, t), n_ff)
            end if
          end do

          ! Batched wdown projection + optional post-norm + residual
          call matmul_weight_dispatch(xb2_blk, model%layers(l)%wdown, hbo_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
          do t = 1, nb
            if (allocated(model%layers(l)%bdown)) call ft_bias_add_f32_ref(xb2_blk(:, t), model%layers(l)%bdown, d)
            if (allocated(model%layers(l)%ffn_post_norm)) then
              call rmsnorm_inplace(xb2_blk(:, t), d, model%layers(l)%ffn_post_norm, model%hp%rms_eps)
            end if
            call ft_residual_add_f32_ref(x_blk(:, t), xb2_blk(:, t), d)
          end do
        end if
        if (do_trace .and. is_last_chunk .and. l == 1) then
          last_trace%l0_out_l2 = vec_l2_f64(x_blk(:, nb), d)
        end if
      end do

      if (do_all_logits) then
        do t = 1, nb
          call ft_rmsnorm_f32_ref(xb_blk(:, t), x_blk(:, t), model%output_norm, model%hp%rms_eps)
        end do
        if (model%hp%tied_embeddings) then
          call matmul_weight_dispatch(lm_blk, model%token_embd, xb_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
        else
          call matmul_weight_dispatch(lm_blk, model%output_weight, xb_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
        end if
        do t = 1, nb
          all_logits(1:model%hp%n_vocab, start_idx + t - 1) = lm_blk(1:model%hp%n_vocab, t)
        end do
        if (is_last_chunk) then
          ws%x(1:d) = x_blk(1:d, nb)
          ws%xb(1:d) = xb_blk(1:d, nb)
          ws%logits(1:model%hp%n_vocab) = lm_blk(1:model%hp%n_vocab, nb)
        end if
      else if (is_last_chunk) then
        ws%x(1:d) = x_blk(1:d, nb)
      end if
    end do

    if (model%hp%n_recurrent > 0) kv%n_seen = p0 + n_prompt
    if (.not. do_all_logits) then
      ! K13: final RMSNorm + logits projection ONLY on final prompt token
      call ft_rmsnorm_f32_ref(ws%xb, ws%x, model%output_norm, model%hp%rms_eps)
      if (present(features_only)) then
        if (features_only) then
          status = ft_status_ok()
          return
        end if
      end if
      if (do_trace) last_trace%final_norm_l2 = vec_l2_f64(ws%xb, d)

      if (model%hp%tied_embeddings) then
        call matvec_weight_dispatch(ws%logits, model%token_embd, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
      else
        call matvec_weight_dispatch(ws%logits, model%output_weight, ws%xb, ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, do_opt, do_par)
      end if
    else if (do_trace) then
      last_trace%final_norm_l2 = vec_l2_f64(ws%xb, d)
    end if

    if (do_trace) then
      call ft_argmax_f32_ref(ws%logits, model%hp%n_vocab, last_trace%top1_id, &
                             last_trace%top1_logit, last_trace%top2_id, last_trace%top2_logit)
      last_trace%margin = last_trace%top1_logit - last_trace%top2_logit
    end if

    if (allocated(lm_blk)) deallocate (lm_blk)
    deallocate (x_blk, xb_blk, xb2_blk, q_blk, k_blk, v_blk, att_blk, hb_blk, hb2_blk, hbo_blk)
    deallocate (cs_blk, sn_blk, q8_sc, q8_q, qk_sc, qk_q, qk_bs)
    status = ft_status_ok()
  end subroutine prefill_batched

  !> Run prefill + greedy generation within the declared context budget.
  !> Returns generated token IDs (excluding prompt_ids) in gen_ids.
  !> Context overflow returns FT_ERR_LIMIT cleanly without silent shifting.
  subroutine ft_generate_greedy_ref(model, kv, ws, prompt_ids, max_new_tokens, &
                                    gen_ids, status, stop_on_eos, dump_unit, first_trace, &
                                    use_opt, use_par, deterministic, &
                                    start_pos0, stop_str, on_token, gen_stats)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: stop_on_eos
    integer, intent(in), optional :: dump_unit, start_pos0
    type(ft_token_trace_t), intent(out), optional :: first_trace
    logical, intent(in), optional :: use_opt, use_par, deterministic
    character(len=*), intent(in), optional :: stop_str
    procedure(ft_token_cb_iface), optional :: on_token
    type(ft_gen_stats_t), intent(out), optional :: gen_stats
    logical :: do_eos, do_stop, cancel_gen, is_eog
    integer :: n_prompt, p0, step, produced, pos0, slen
    integer(int32) :: next_id, second_id
    integer(int64) :: t_start, t_prefill, t_first, t_end, clk_rate
    real(real32) :: best_val, second_val
    integer(int32), allocatable :: buf(:)
    type(ft_detok_stream_t) :: dstream
    type(ft_status_t) :: dst
    character(len=:), allocatable :: piece, tail_acc
    type(ft_gen_stats_t) :: st_loc

    do_eos = .true.
    if (present(stop_on_eos)) do_eos = stop_on_eos
    p0 = 0
    if (present(start_pos0)) p0 = start_pos0
    do_stop = .false.
    slen = 0
    if (present(stop_str)) then
      slen = len(stop_str)
      do_stop = (slen > 0)
    end if

    n_prompt = size(prompt_ids)
    if (n_prompt <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids must not be empty")
      return
    end if
    if (max_new_tokens < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "max_new_tokens must be non-negative")
      return
    end if
    if (p0 < 0 .or. int(p0, int64) + int(n_prompt, int64) + int(max_new_tokens, int64) > int(kv%n_ctx, int64)) then
      status = no_room(int(p0, int64) + int(n_prompt, int64), max_new_tokens, kv%n_ctx)
      return
    end if

    call system_clock(count=t_start, count_rate=clk_rate)
    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        dump_unit=dump_unit, last_trace=first_trace, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic, &
                        start_pos0=p0)
    call system_clock(count=t_prefill)
    if (.not. ft_is_ok(status)) return

    st_loc%n_prompt = n_prompt
    st_loc%n_cached = p0
    if (clk_rate > 0_int64) then
      st_loc%prefill_secs = real(max(0_int64, t_prefill - t_start), real64) / real(clk_rate, real64)
      if (st_loc%prefill_secs > 0.0_real64) then
        st_loc%prefill_tok_s = real(n_prompt, real64) / st_loc%prefill_secs
      end if
    end if

    if (max_new_tokens == 0) then
      allocate (gen_ids(0))
      if (present(gen_stats)) gen_stats = st_loc
      status = ft_status_ok()
      return
    end if

    call ft_detok_stream_init(dstream, .false.)
    tail_acc = ""
    allocate (buf(max_new_tokens))
    produced = 0
    t_first = t_prefill
    cancel_gen = .false.

    do step = 1, max_new_tokens
      call ft_argmax_f32_ref(ws%logits, model%hp%n_vocab, next_id, best_val, &
                             second_id, second_val)
      if (step == 1) call system_clock(count=t_first)
      produced = produced + 1
      buf(produced) = next_id

      is_eog = (do_eos .and. ft_tokenizer_is_eog(model%tok, next_id))
      if (is_eog) then
        st_loc%stopped_by_eog = .true.
        exit
      end if

      if (present(on_token) .or. do_stop) then
        call ft_detok_stream_push(model%tok, dstream, next_id, piece, dst)
        if (.not. ft_is_ok(dst)) piece = ""
        if (present(on_token)) then
          call on_token(next_id, piece, cancel_gen)
          if (cancel_gen) then
            st_loc%stopped_by_cb = .true.
            exit
          end if
        end if
        if (do_stop .and. len(piece) > 0) then
          tail_acc = tail_acc // piece
          if (index(tail_acc, stop_str) > 0) then
            st_loc%stopped_by_seq = .true.
            exit
          end if
          if (len(tail_acc) > 4 * slen + 64) then
            tail_acc = tail_acc(len(tail_acc) - 2 * slen + 1:)
          end if
        end if
      end if

      if (step < max_new_tokens) then
        pos0 = p0 + n_prompt + step - 1
        call ft_forward_token_ref(model, kv, ws, next_id, pos0, status, &
                                  dump_unit=dump_unit, use_opt=use_opt, use_par=use_par, &
                                  deterministic=deterministic)
        if (.not. ft_is_ok(status)) return
      end if
    end do

    if (present(on_token) .and. .not. cancel_gen) then
      call ft_detok_stream_flush(dstream, piece)
      if (len(piece) > 0) call on_token(-1_int32, piece, cancel_gen)
    end if

    call system_clock(count=t_end)
    st_loc%n_generated = produced
    if (clk_rate > 0_int64) then
      st_loc%ttft_secs = real(max(0_int64, t_first - t_start), real64) / real(clk_rate, real64)
      st_loc%decode_secs = real(max(0_int64, t_end - t_prefill), real64) / real(clk_rate, real64)
      if (st_loc%decode_secs > 0.0_real64 .and. produced > 0) then
        st_loc%decode_tok_s = real(produced, real64) / st_loc%decode_secs
      end if
    end if
    if (present(gen_stats)) gen_stats = st_loc

    allocate (gen_ids(produced))
    if (produced > 0) gen_ids(1:produced) = buf(1:produced)
    deallocate (buf)
    status = ft_status_ok()
  end subroutine ft_generate_greedy_ref

  !> Run prefill + K14 sampled generation (temperature, top-k, min-p, top-p,
  !> repetition/presence/frequency penalties, deterministic xoshiro128** RNG),
  !> with optional live token streaming callback, stop sequence, and KV reuse.
  !> When start_pos0 > 0, pass the tokens already in the cache as cached_ids.
  !> Repetition penalties then see the same history as a run without the cache.
  subroutine ft_generate_sampled_ref(model, kv, ws, prompt_ids, max_new_tokens, &
                                     sampler, rng, gen_ids, status, stop_on_eos, &
                                     dump_unit, first_trace, use_opt, use_par, deterministic, &
                                     start_pos0, stop_str, on_token, gen_stats, receipt, cached_ids, call_after)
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
    integer, intent(in), optional :: dump_unit, start_pos0
    type(ft_token_trace_t), intent(out), optional :: first_trace
    logical, intent(in), optional :: use_opt, use_par, deterministic
    character(len=*), intent(in), optional :: stop_str
    procedure(ft_token_cb_iface), optional :: on_token
    type(ft_gen_stats_t), intent(out), optional :: gen_stats
    type(ft_receipt_t), intent(inout), optional :: receipt
    integer(int32), contiguous, intent(in), optional :: cached_ids(:)
    !> With this, stop_str stops only once the reply holds a whole tool call
    !> outside its thoughts. It is the start of the reply that the prompt
    !> already wrote, such as <think>, or empty.
    character(len=*), intent(in), optional :: call_after
    logical :: do_eos, do_stop, cancel_gen, is_eog, stops
    integer :: n_prompt, p0, step, produced, pos0, hist_len, slen, first, last
    integer(int32) :: next_id
    integer(int64) :: t_start, t_prefill, t_first, t_end, clk_rate
    integer(int32), allocatable :: buf(:), history(:)
    real(real32) :: mirostat_mu
    type(ft_detok_stream_t) :: dstream
    type(ft_status_t) :: dst
    character(len=:), allocatable :: piece, tail_acc, said
    type(ft_gen_stats_t) :: st_loc

    do_eos = .true.
    if (present(stop_on_eos)) do_eos = stop_on_eos
    p0 = 0
    if (present(start_pos0)) p0 = start_pos0
    do_stop = .false.
    slen = 0
    if (present(stop_str)) then
      slen = len(stop_str)
      do_stop = (slen > 0)
    end if

    n_prompt = size(prompt_ids)
    if (n_prompt <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids must not be empty")
      return
    end if
    if (max_new_tokens < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "max_new_tokens must be non-negative")
      return
    end if
    if (present(cached_ids)) then
      if (size(cached_ids) /= p0) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "cached_ids must hold start_pos0 tokens")
        return
      end if
    end if
    if (p0 < 0 .or. int(p0, int64) + int(n_prompt, int64) + int(max_new_tokens, int64) > int(kv%n_ctx, int64)) then
      status = no_room(int(p0, int64) + int(n_prompt, int64), max_new_tokens, kv%n_ctx)
      return
    end if

    call system_clock(count=t_start, count_rate=clk_rate)
    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        dump_unit=dump_unit, last_trace=first_trace, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic, &
                        start_pos0=p0)
    call system_clock(count=t_prefill)
    if (.not. ft_is_ok(status)) return

    st_loc%n_prompt = n_prompt
    st_loc%n_cached = p0
    if (clk_rate > 0_int64) then
      st_loc%prefill_secs = real(max(0_int64, t_prefill - t_start), real64) / real(clk_rate, real64)
      if (st_loc%prefill_secs > 0.0_real64) then
        st_loc%prefill_tok_s = real(n_prompt, real64) / st_loc%prefill_secs
      end if
    end if

    if (max_new_tokens == 0) then
      allocate (gen_ids(0))
      if (present(gen_stats)) gen_stats = st_loc
      status = ft_status_ok()
      return
    end if

    call ft_detok_stream_init(dstream, .false.)
    tail_acc = ""
    said = ""
    if (present(call_after)) said = call_after
    allocate (buf(max_new_tokens))
    hist_len = n_prompt
    if (present(cached_ids)) hist_len = p0 + n_prompt
    allocate (history(hist_len + max_new_tokens))
    if (present(cached_ids)) history(1:p0) = cached_ids
    history(hist_len - n_prompt + 1:hist_len) = prompt_ids
    produced = 0
    t_first = t_prefill
    cancel_gen = .false.
    mirostat_mu = 2.0_real32 * sampler%mirostat_tau

    do step = 1, max_new_tokens
      call ft_sample_next_token(ws%logits, model%hp%n_vocab, sampler, rng, next_id, status, &
                                recent_ids=history, n_recent=hist_len, mirostat_mu=mirostat_mu)
      if (.not. ft_is_ok(status)) then
        deallocate (buf, history)
        return
      end if
      if (present(receipt)) call ft_receipt_add(receipt, ws%logits(:model%hp%n_vocab), next_id)
      if (step == 1) call system_clock(count=t_first)
      produced = produced + 1
      buf(produced) = next_id
      hist_len = hist_len + 1
      history(hist_len) = next_id

      is_eog = (do_eos .and. ft_tokenizer_is_eog(model%tok, next_id))
      if (is_eog) then
        st_loc%stopped_by_eog = .true.
        exit
      end if

      if (present(on_token) .or. do_stop) then
        call ft_detok_stream_push(model%tok, dstream, next_id, piece, dst)
        if (.not. ft_is_ok(dst)) piece = ""
        if (present(on_token)) then
          call on_token(next_id, piece, cancel_gen)
          if (cancel_gen) then
            st_loc%stopped_by_cb = .true.
            exit
          end if
        end if
        if (do_stop .and. len(piece) > 0) then
          tail_acc = tail_acc // piece
          if (present(call_after)) said = said // piece
          stops = index(tail_acc, stop_str) > 0
          if (stops .and. present(call_after)) then
            call ft_chat_find_call(said, first, last)
            stops = last > 0
            tail_acc = ""
          end if
          if (stops) then
            st_loc%stopped_by_seq = .true.
            exit
          end if
          if (len(tail_acc) > 4 * slen + 64) then
            tail_acc = tail_acc(len(tail_acc) - 2 * slen + 1:)
          end if
        end if
      end if

      if (step < max_new_tokens) then
        pos0 = p0 + n_prompt + step - 1
        call ft_forward_token_ref(model, kv, ws, next_id, pos0, status, &
                                  dump_unit=dump_unit, use_opt=use_opt, use_par=use_par, &
                                  deterministic=deterministic)
        if (.not. ft_is_ok(status)) then
          deallocate (buf, history)
          return
        end if
      end if
    end do

    if (present(on_token) .and. .not. cancel_gen) then
      call ft_detok_stream_flush(dstream, piece)
      if (len(piece) > 0) call on_token(-1_int32, piece, cancel_gen)
    end if

    call system_clock(count=t_end)
    st_loc%n_generated = produced
    if (clk_rate > 0_int64) then
      st_loc%ttft_secs = real(max(0_int64, t_first - t_start), real64) / real(clk_rate, real64)
      st_loc%decode_secs = real(max(0_int64, t_end - t_prefill), real64) / real(clk_rate, real64)
      if (st_loc%decode_secs > 0.0_real64 .and. produced > 0) then
        st_loc%decode_tok_s = real(produced, real64) / st_loc%decode_secs
      end if
    end if
    if (present(gen_stats)) gen_stats = st_loc

    allocate (gen_ids(produced))
    if (produced > 0) gen_ids(1:produced) = buf(1:produced)
    deallocate (buf, history)
    status = ft_status_ok()
  end subroutine ft_generate_sampled_ref

  !> Repeat a recorded run from an empty cache for the same number of steps.
  !> The caller checks the model digest first. Path settings can be replaced to
  !> see whether another path gives the same bits.
  subroutine ft_receipt_replay(model, recorded, repeated, status, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_receipt_t), intent(in) :: recorded
    type(ft_receipt_t), intent(out) :: repeated
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_rng_t) :: rng
    integer(int32), allocatable :: ids(:)
    integer(int64) :: n_pos
    logical :: do_opt, do_par, do_det

    if (.not. model%loaded .or. .not. allocated(recorded%prompt) .or. recorded%n_steps < 1) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "replay needs a loaded model and a complete receipt")
      return
    end if
    if (model%has_lora) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "a receipt names one model file, so replay refuses an adapter")
      return
    end if
    n_pos = size(recorded%prompt, kind=int64) + recorded%n_steps
    if (n_pos > int(model%hp%n_ctx, int64)) then
      status = ft_status_err(FT_ERR_LIMIT, "the recorded run is longer than the model context")
      return
    end if
    do_opt = recorded%use_opt
    do_par = recorded%use_par
    do_det = recorded%deterministic
    if (present(use_opt)) do_opt = use_opt
    if (present(use_par)) do_par = use_par
    if (present(deterministic)) do_det = deterministic
    call ft_receipt_begin(repeated, recorded%model_sha256, recorded%prompt, recorded%n_steps, recorded%seed, &
                          recorded%sampler, recorded%kv_type, do_opt, do_par, do_det, status)
    if (.not. ft_is_ok(status)) return
    call ft_model_cache_init(model, kv, int(n_pos), status, recorded%kv_type)
    if (.not. ft_is_ok(status)) return
    call ft_workspace_init(ws, model%hp, status, int(n_pos))
    if (.not. ft_is_ok(status)) return
    call ft_rng_seed(rng, recorded%seed)
    call ft_generate_sampled_ref(model, kv, ws, recorded%prompt, recorded%n_steps, recorded%sampler, rng, ids, &
                                 status, stop_on_eos=.false., use_opt=do_opt, use_par=do_par, &
                                 deterministic=do_det, receipt=repeated)
  end subroutine ft_receipt_replay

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
    case (GGML_TYPE_Q3_K)
      row_off = int(token_id, int64) * int(emb%n_in / FT_QK_K, int64) * int(FT_Q3_K_BYTES, int64) + 1_int64
      call ft_dequant_q3_k_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_IQ4_XS)
      row_off = int(token_id, int64) * int(emb%n_in / FT_QK_K, int64) * int(FT_IQ4_XS_BYTES, int64) + 1_int64
      call ft_dequant_iq4_xs_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_IQ4_NL)
      row_off = int(token_id, int64) * int(emb%n_in / FT_QK4_NL, int64) * int(FT_IQ4_NL_BYTES, int64) + 1_int64
      call ft_dequant_iq4_nl_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    case (GGML_TYPE_Q5_1)
      row_off = int(token_id, int64) * int(emb%n_in / FT_QK4_NL, int64) * int(FT_Q5_1_BYTES, int64) + 1_int64
      call ft_dequant_q5_1_row_ref(out, emb%raw, row_off, emb%n_in, emb%is_le)
    end select
    ! An embedding adapter keeps one short column for each token.
    if (allocated(emb%embd_a) .and. abs(emb%embd_scale) > 0.0_real32) &
      call ft_lora_add_ref(out, emb%embd_b, emb%embd_a(:, token_id + 1_int32), emb%embd_scale)
  end subroutine embed_weight_ref

  pure integer function ggml_to_qt(gtype) result(qt)
    integer(int32), intent(in) :: gtype
    select case (gtype)
    case (GGML_TYPE_F16);  qt = FT_QT_F16
    case (GGML_TYPE_BF16); qt = FT_QT_BF16
    case (GGML_TYPE_Q8_0); qt = FT_QT_Q8_0
    case (GGML_TYPE_Q4_0); qt = FT_QT_Q4_0
    case (GGML_TYPE_Q5_0); qt = FT_QT_Q5_0
    case (GGML_TYPE_Q4_K); qt = FT_QT_Q4_K
    case (GGML_TYPE_Q5_K); qt = FT_QT_Q5_K
    case (GGML_TYPE_Q6_K); qt = FT_QT_Q6_K
    case (GGML_TYPE_Q3_K); qt = FT_QT_Q3_K
    case (GGML_TYPE_IQ4_XS); qt = FT_QT_IQ4_XS
    case (GGML_TYPE_IQ4_NL); qt = FT_QT_IQ4_NL
    case (GGML_TYPE_Q5_1); qt = FT_QT_Q5_1
    case default;          qt = 0
    end select
  end function ggml_to_qt

  pure logical function needs_q8_0(qt) result(res)
    integer, intent(in) :: qt
    res = (qt == FT_QT_Q8_0 .or. qt == FT_QT_Q4_0 .or. qt == FT_QT_Q5_0 .or. &
           qt == FT_QT_IQ4_NL .or. qt == FT_QT_Q5_1)
  end function needs_q8_0

  pure logical function needs_q8_k(qt) result(res)
    integer, intent(in) :: qt
    res = (qt == FT_QT_Q4_K .or. qt == FT_QT_Q5_K .or. qt == FT_QT_Q6_K .or. &
           qt == FT_QT_Q3_K .or. qt == FT_QT_IQ4_XS)
  end function needs_q8_k

  pure subroutine matvec_weight_prequant(y, w, x, act_scales, act_q, qk_scales, qk_q, qk_bsums, &
                                         use_opt, use_par)
    real(real32), contiguous, intent(out) :: y(:)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:), act_scales(:), qk_scales(:)
    integer(int8), contiguous, intent(in) :: act_q(:), qk_q(:)
    integer(int32), contiguous, intent(in) :: qk_bsums(:)
    logical, intent(in) :: use_opt, use_par

    if (use_par) then
      select case (w%ggml_type)
      case (GGML_TYPE_F32);  call ft_matvec_f32_dc(y, w%f32, x)
      case (GGML_TYPE_F16);  call ft_matvec_f16_dc(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_BF16); call ft_matvec_bf16_dc(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_Q8_0); call ft_matvec_q8_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_0); call ft_matvec_q4_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q5_0); call ft_matvec_q5_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_K); call ft_matvec_q4_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q5_K); call ft_matvec_q5_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q6_K); call ft_matvec_q6_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      case (GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS)
        call ft_matvec_lowbit(y, ggml_to_qt(w%ggml_type), w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, .true.)
      case (GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1)
        call ft_matvec_lowbit(y, ggml_to_qt(w%ggml_type), w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q, .true.)
      end select
    else if (use_opt) then
      select case (w%ggml_type)
      case (GGML_TYPE_F32);  call ft_matvec_f32_opt(y, w%f32, x)
      case (GGML_TYPE_F16);  call ft_matvec_f16_opt(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_BF16); call ft_matvec_bf16_opt(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_Q8_0); call ft_matvec_q8_0_opt(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_0); call ft_matvec_q4_0_opt(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q5_0); call ft_matvec_q5_0_opt(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_K); call ft_matvec_q4_k_opt(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q5_K); call ft_matvec_q5_k_opt(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q6_K); call ft_matvec_q6_k_opt(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      case (GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS)
        call ft_matvec_lowbit(y, ggml_to_qt(w%ggml_type), w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, .false.)
      case (GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1)
        call ft_matvec_lowbit(y, ggml_to_qt(w%ggml_type), w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q, .false.)
      end select
    else
      select case (w%ggml_type)
      case (GGML_TYPE_F32);  call ft_matvec_f32_ref(y, w%f32, x)
      case (GGML_TYPE_F16);  call ft_matvec_f16_ref(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_BF16); call ft_matvec_bf16_ref(y, w%raw, w%n_in, w%n_out, w%is_le, x)
      case (GGML_TYPE_Q8_0); call ft_matvec_q8_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_0); call ft_matvec_q4_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q5_0); call ft_matvec_q5_0_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q4_K); call ft_matvec_q4_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q5_K); call ft_matvec_q5_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q, qk_bsums)
      case (GGML_TYPE_Q6_K); call ft_matvec_q6_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      case (GGML_TYPE_Q3_K); call ft_matvec_q3_k_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      case (GGML_TYPE_IQ4_XS); call ft_matvec_iq4_xs_ref(y, w%raw, w%n_in, w%n_out, w%is_le, qk_scales, qk_q)
      case (GGML_TYPE_IQ4_NL); call ft_matvec_iq4_nl_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      case (GGML_TYPE_Q5_1); call ft_matvec_q5_1_ref(y, w%raw, w%n_in, w%n_out, w%is_le, act_scales, act_q)
      end select
    end if
    call lora_add_vec(y, w, x, use_opt .or. use_par)
  end subroutine matvec_weight_prequant

  pure subroutine matmul_weight_prequant(y, w, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:, :), q8_sc(:, :), qk_sc(:, :)
    integer(int8), contiguous, intent(in) :: q8_q(:, :)
    integer(int16), contiguous, intent(in) :: qk_q(:, :)
    integer(int32), contiguous, intent(in) :: qk_bs(:, :)
    integer, intent(in) :: nb

    select case (w%ggml_type)
    case (GGML_TYPE_F32);  call ft_matmul_f32_dc(y, w%f32, x, nb)
    case (GGML_TYPE_F16);  call ft_matmul_f16_dc(y, w%raw, w%n_in, w%n_out, w%is_le, x, nb)
    case (GGML_TYPE_BF16); call ft_matmul_bf16_dc(y, w%raw, w%n_in, w%n_out, w%is_le, x, nb)
    case (GGML_TYPE_Q8_0); call ft_matmul_q8_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, q8_sc, q8_q, nb)
    case (GGML_TYPE_Q4_0); call ft_matmul_q4_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, q8_sc, q8_q, nb)
    case (GGML_TYPE_Q5_0); call ft_matmul_q5_0_dc(y, w%raw, w%n_in, w%n_out, w%is_le, q8_sc, q8_q, nb)
    case (GGML_TYPE_Q4_K); call ft_matmul_q4_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_sc, qk_q, qk_bs, nb)
    case (GGML_TYPE_Q5_K); call ft_matmul_q5_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_sc, qk_q, qk_bs, nb)
    case (GGML_TYPE_Q6_K); call ft_matmul_q6_k_dc(y, w%raw, w%n_in, w%n_out, w%is_le, qk_sc, qk_q, nb)
    case (GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS)
      call ft_matmul_lowbit_dc(y, ggml_to_qt(w%ggml_type), w%raw, w%n_in, w%n_out, w%is_le, qk_sc, qk_q, nb)
    case (GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1)
      call ft_matmul_smallblock_dc(y, ggml_to_qt(w%ggml_type), w%raw, w%n_in, w%n_out, w%is_le, q8_sc, q8_q, nb)
    end select
    call lora_add_blk(y, w, x, nb)
  end subroutine matmul_weight_prequant

  pure subroutine matmul_gate_up_prequant(yg, yu, wg, wu, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    type(ft_weight_2d_t), intent(in) :: wg, wu
    real(real32), contiguous, intent(in) :: x(:, :), q8_sc(:, :), qk_sc(:, :)
    integer(int8), contiguous, intent(in) :: q8_q(:, :)
    integer(int16), contiguous, intent(in) :: qk_q(:, :)
    integer(int32), contiguous, intent(in) :: qk_bs(:, :)
    integer, intent(in) :: nb

    if (wg%ggml_type == wu%ggml_type .and. (wg%is_le .eqv. wu%is_le) .and. &
        wg%n_in == wu%n_in .and. wg%n_out == wu%n_out) then
      select case (wg%ggml_type)
      case (GGML_TYPE_Q4_K)
        call ft_matmul_gate_up_q4_k_dc(yg, yu, wg%raw, wu%raw, wg%n_in, wg%n_out, wg%is_le, &
                                       qk_sc, qk_q, qk_bs, nb)
        call lora_add_blk(yg, wg, x, nb)
        call lora_add_blk(yu, wu, x, nb)
        return
      case (GGML_TYPE_Q5_K)
        call ft_matmul_gate_up_q5_k_dc(yg, yu, wg%raw, wu%raw, wg%n_in, wg%n_out, wg%is_le, &
                                       qk_sc, qk_q, qk_bs, nb)
        call lora_add_blk(yg, wg, x, nb)
        call lora_add_blk(yu, wu, x, nb)
        return
      case (GGML_TYPE_Q6_K)
        call ft_matmul_gate_up_q6_k_dc(yg, yu, wg%raw, wu%raw, wg%n_in, wg%n_out, wg%is_le, &
                                       qk_sc, qk_q, nb)
        call lora_add_blk(yg, wg, x, nb)
        call lora_add_blk(yu, wu, x, nb)
        return
      case (GGML_TYPE_Q8_0)
        call ft_matmul_gate_up_q8_0_dc(yg, yu, wg%raw, wu%raw, wg%n_in, wg%n_out, wg%is_le, &
                                       q8_sc, q8_q, nb)
        call lora_add_blk(yg, wg, x, nb)
        call lora_add_blk(yu, wu, x, nb)
        return
      end select
    end if
    call matmul_weight_prequant(yg, wg, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    call matmul_weight_prequant(yu, wu, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
  end subroutine matmul_gate_up_prequant

  !> Add an attached adapter's part to one projection. The fast form gives the
  !> same bits as lora_add_blk. At scale 0 the projection keeps its bits.
  pure subroutine lora_add_vec(y, w, x, fast)
    real(real32), contiguous, intent(inout) :: y(:)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:)
    logical, intent(in) :: fast
    real(real32), allocatable :: t(:)

    if (.not. allocated(w%lora_a) .or. .not. abs(w%lora_scale) > 0.0_real32) return
    allocate (t(size(w%lora_a, 2)))
    if (fast) then
      call ft_matvec_f32_dc(t, w%lora_a, x)
      call ft_lora_add_dc(w%n_out, size(t), 1, y, w%lora_b, t, w%lora_scale)
    else
      call ft_matvec_f32_ref(t, w%lora_a, x)
      call ft_lora_add_ref(y, w%lora_b, t, w%lora_scale)
    end if
  end subroutine lora_add_vec

  pure subroutine lora_add_blk(y, w, x, nb)
    real(real32), contiguous, intent(inout) :: y(:, :)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:, :)
    integer, intent(in) :: nb
    real(real32), allocatable :: t(:, :)

    if (.not. allocated(w%lora_a) .or. .not. abs(w%lora_scale) > 0.0_real32) return
    allocate (t(size(w%lora_a, 2), nb))
    call ft_matmul_f32_dc(t, w%lora_a, x, nb)
    ! y has exactly n_out rows for every projection an adapter can change.
    call ft_lora_add_dc(w%n_out, size(t, 1), nb, y(:, 1:nb), w%lora_b, t, w%lora_scale)
  end subroutine lora_add_blk

  pure subroutine matmul_weight_dispatch(y, w, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:, :)
    real(real32), contiguous, intent(inout) :: q8_sc(:, :), qk_sc(:, :)
    integer(int8), contiguous, intent(inout) :: q8_q(:, :)
    integer(int16), contiguous, intent(inout) :: qk_q(:, :)
    integer(int32), contiguous, intent(inout) :: qk_bs(:, :)
    integer, intent(in) :: nb
    integer :: t, qt

    qt = ggml_to_qt(w%ggml_type)
    if (needs_q8_0(qt)) then
      do t = 1, nb
        call ft_quantize_q8_0_ref(x(:, t), w%n_in, q8_sc(:, t), q8_q(:, t))
      end do
    else if (needs_q8_k(qt)) then
      do t = 1, nb
        call ft_quantize_q8_k_wide(x(:, t), w%n_in, qk_sc(:, t), qk_q(:, t), qk_bs(:, t))
      end do
    end if
    call matmul_weight_prequant(y, w, x, q8_sc, q8_q, qk_sc, qk_q, qk_bs, nb)
  end subroutine matmul_weight_dispatch

  pure subroutine matvec_weight_dispatch(y, w, x, act_scales, act_q, qk_scales, qk_q, qk_bsums, &
                                         use_opt, use_par)
    real(real32), contiguous, intent(out) :: y(:)
    type(ft_weight_2d_t), intent(in) :: w
    real(real32), contiguous, intent(in) :: x(:)
    real(real32), contiguous, intent(inout) :: act_scales(:), qk_scales(:)
    integer(int8), contiguous, intent(inout) :: act_q(:), qk_q(:)
    integer(int32), contiguous, intent(inout) :: qk_bsums(:)
    logical, intent(in) :: use_opt, use_par
    integer :: qt

    qt = ggml_to_qt(w%ggml_type)
    if (needs_q8_0(qt)) call ft_quantize_q8_0_ref(x, w%n_in, act_scales, act_q)
    if (needs_q8_k(qt)) call ft_quantize_q8_k_ref(x, w%n_in, qk_scales, qk_q, qk_bsums)
    call matvec_weight_prequant(y, w, x, act_scales, act_q, qk_scales, qk_q, qk_bsums, use_opt, use_par)
  end subroutine matvec_weight_dispatch

  pure subroutine rmsnorm_inplace(vec, n, weight, eps)
    real(real32), contiguous, intent(inout) :: vec(:)
    integer, intent(in) :: n
    real(real32), contiguous, intent(in) :: weight(:)
    real(real32), intent(in) :: eps
    integer :: i
    real(real64) :: ss
    real(real32) :: sq, mean_f32, inv_rms

    if (n <= 0) return
    ss = 0.0_real64
    do i = 1, n
      sq = vec(i) * vec(i)
      ss = ss + real(sq, real64)
    end do
    mean_f32 = real(ss / real(n, real64), real32)
    inv_rms = 1.0_real32 / sqrt(mean_f32 + eps)
    do i = 1, n
      vec(i) = (vec(i) * inv_rms) * weight(i)
    end do
  end subroutine rmsnorm_inplace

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

  !> Route one token: router matvec, real64 softmax, stable top-k (lower expert
  !> index wins ties), then optional weight renormalization with llama.cpp's
  !> F16 min clamp 2^-14 and optional scaling.
  subroutine moe_route(layer, hp, x_in, ws, do_opt, do_par, do_det)
    type(ft_layer_t), intent(in) :: layer
    type(ft_hparams_t), intent(in) :: hp
    real(real32), contiguous, intent(in) :: x_in(:)
    type(ft_workspace_t), intent(inout) :: ws
    logical, intent(in) :: do_opt, do_par, do_det
    integer :: n_exp, k, e, r, best_e
    real(real32) :: max_l, best_p, w_sum
    real(real64) :: sum_p, ev

    n_exp = hp%n_experts
    k = hp%n_experts_used

    ! 1. Router logits [n_exp] = W_gate_inp^T * x_in
    call matvec_weight_dispatch(ws%moe_logits, layer%wmoe_gate, x_in, &
                                ws%act_q8_scales, ws%act_q8_vals, &
                                ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, &
                                do_opt, do_par)

    ! 2. Stable real64 softmax over all n_exp router logits
    max_l = ws%moe_logits(1)
    do e = 2, n_exp
      if (ws%moe_logits(e) > max_l) max_l = ws%moe_logits(e)
    end do
    sum_p = 0.0_real64
    do e = 1, n_exp
      if (do_det) then
        ev = real(ft_exp_portable(ws%moe_logits(e) - max_l), real64)
      else
        ev = exp(real(ws%moe_logits(e) - max_l, real64))
      end if
      ws%moe_probs(e) = real(ev, real32)
      sum_p = sum_p + ev
    end do
    if (sum_p > 0.0_real64) then
      do e = 1, n_exp
        ws%moe_probs(e) = real(real(ws%moe_probs(e), real64) / sum_p, real32)
      end do
    end if

    ! 3. Stable descending top-k expert selection (lower index wins ties)
    ws%moe_picked(1:n_exp) = .false.
    do r = 1, k
      best_e = -1
      best_p = -1.0_real32
      do e = 1, n_exp
        if (.not. ws%moe_picked(e)) then
          if (best_e < 0 .or. ws%moe_probs(e) > best_p) then
            best_e = e
            best_p = ws%moe_probs(e)
          end if
        end if
      end do
      ws%moe_sel(r) = best_e
      ws%moe_sel_w(r) = best_p
      ws%moe_picked(best_e) = .true.
    end do

    ! 4. Optional top-k weight normalization (qwen3moe) and scaling
    if (hp%moe_norm_weights) then
      w_sum = 0.0_real32
      do r = 1, k
        w_sum = w_sum + ws%moe_sel_w(r)
      end do
      w_sum = max(w_sum, 6.103515625e-5_real32)
      do r = 1, k
        ws%moe_sel_w(r) = ws%moe_sel_w(r) / w_sum
      end do
    end if
    if (hp%moe_weights_scale > 0.0_real32 .and. &
        abs(hp%moe_weights_scale - 1.0_real32) > 1.0e-7_real32) then
      do r = 1, k
        ws%moe_sel_w(r) = ws%moe_sel_w(r) * hp%moe_weights_scale
      end do
    end if
  end subroutine moe_route

  !> Sparse Mixture-of-Experts FFN for one token (olmoe, qwen3moe): route, then
  !> accumulate the selected experts in rank order. Allocates nothing.
  subroutine moe_ffn_token(layer, l, store, hp, x_in, x_out, ws, do_opt, do_par, do_det, status)
    type(ft_layer_t), intent(in) :: layer
    integer, intent(in) :: l
    type(ft_expert_store_t), intent(in) :: store
    type(ft_hparams_t), intent(in) :: hp
    real(real32), contiguous, intent(in) :: x_in(:)
    real(real32), contiguous, intent(out) :: x_out(:)
    type(ft_workspace_t), intent(inout) :: ws
    logical, intent(in) :: do_opt, do_par, do_det
    type(ft_status_t), intent(out) :: status
    integer :: d, k, n_ff_e, e, r, tg, tu, tgs, tus, i, s
    real(real32) :: w_e, sh_gate(1), g_s

    status = ft_status_ok()

    d = hp%n_embd
    k = hp%n_experts_used
    n_ff_e = hp%n_ff_exp

    ! 1. Select experts and their weights
    call moe_route(layer, hp, x_in, ws, do_opt, do_par, do_det)

    ! 2. Quantize x_in ONCE into dedicated buffers so expert wdown cannot clobber it
    tg = ggml_to_qt(layer%wgate_exps(1)%ggml_type)
    tu = ggml_to_qt(layer%wup_exps(1)%ggml_type)
    if (needs_q8_0(tg) .or. needs_q8_0(tu)) then
      call ft_quantize_q8_0_ref(x_in, d, ws%moe_x_q8_sc, ws%moe_x_q8_q)
    end if
    if (needs_q8_k(tg) .or. needs_q8_k(tu)) then
      call ft_quantize_q8_k_ref(x_in, d, ws%moe_x_qk_sc, ws%moe_x_qk_q, ws%moe_x_qk_bs)
    end if

    ! 3. Evaluate active experts and accumulate weighted outputs
    x_out(1:d) = 0.0_real32
    do r = 1, k
      e = ws%moe_sel(r)
      w_e = ws%moe_sel_w(r)
      if (store%on_demand) then
        call ft_expert_fetch(ws%experts, store, l, e, s, status)
        if (.not. ft_is_ok(status)) return
        associate (x => ws%experts%slot(s))
          call expert_token(x%gate, x%up, x%down, tg, tu, d, n_ff_e, x_in, ws, do_opt, do_par, do_det)
        end associate
      else
        call expert_token(layer%wgate_exps(e), layer%wup_exps(e), layer%wdown_exps(e), &
                          tg, tu, d, n_ff_e, x_in, ws, do_opt, do_par, do_det)
      end if
      do i = 1, d
        x_out(i) = x_out(i) + w_e * ws%moe_out(i)
      end do
    end do

    ! 4. Optional gated shared expert (qwen35moe)
    if (layer%has_shared_exp) then
      tgs = ggml_to_qt(layer%wgate_shexp%ggml_type)
      tus = ggml_to_qt(layer%wup_shexp%ggml_type)
      if ((needs_q8_0(tgs) .or. needs_q8_0(tus)) .and. .not. (needs_q8_0(tg) .or. needs_q8_0(tu))) then
        call ft_quantize_q8_0_ref(x_in, d, ws%moe_x_q8_sc, ws%moe_x_q8_q)
      end if
      if ((needs_q8_k(tgs) .or. needs_q8_k(tus)) .and. .not. (needs_q8_k(tg) .or. needs_q8_k(tu))) then
        call ft_quantize_q8_k_ref(x_in, d, ws%moe_x_qk_sc, ws%moe_x_qk_q, ws%moe_x_qk_bs)
      end if
      call expert_token(layer%wgate_shexp, layer%wup_shexp, layer%wdown_shexp, &
                        tgs, tus, d, hp%n_ff_shexp, x_in, ws, do_opt, do_par, do_det)
      call matvec_weight_dispatch(sh_gate, layer%wmoe_shexp_gate, x_in, &
                                  ws%act_q8_scales, ws%act_q8_vals, &
                                  ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, &
                                  do_opt, do_par)
      g_s = ft_sigmoid(sh_gate(1), do_det)
      do i = 1, d
        x_out(i) = x_out(i) + g_s * ws%moe_out(i)
      end do
    end if

  end subroutine moe_ffn_token

  !> One expert applied to one token, from the workspace's quantized input to
  !> ws%moe_out. The weights may live in ws%experts, which this never changes.
  subroutine expert_token(gate, up, down, tg, tu, d, n_ff_e, x_in, ws, do_opt, do_par, do_det)
    type(ft_weight_2d_t), intent(in) :: gate, up, down
    integer, intent(in) :: tg, tu, d, n_ff_e
    real(real32), contiguous, intent(in) :: x_in(:)
    type(ft_workspace_t), intent(inout) :: ws
    logical, intent(in) :: do_opt, do_par, do_det

    if (do_par .and. gate%ggml_type == GGML_TYPE_F32 .and. &
        up%ggml_type == GGML_TYPE_F32) then
      call ft_matvec_gate_up_f32_dc(ws%hb(1:n_ff_e), ws%hb2(1:n_ff_e), &
                                    gate%f32, up%f32, x_in)
    else if (do_par .and. tg > 0 .and. tu > 0 .and. &
             allocated(gate%raw) .and. allocated(up%raw) .and. &
             (gate%is_le .eqv. up%is_le)) then
      call ft_matvec_gate_up_q_dc(ws%hb(1:n_ff_e), ws%hb2(1:n_ff_e), &
                                  gate%raw, up%raw, &
                                  tg, tu, d, n_ff_e, gate%is_le, x_in, &
                                  ws%moe_x_q8_sc, ws%moe_x_q8_q, ws%moe_x_qk_sc, ws%moe_x_qk_q, ws%moe_x_qk_bs)
    else
      call matvec_weight_prequant(ws%hb(1:n_ff_e), gate, x_in, &
                                  ws%moe_x_q8_sc, ws%moe_x_q8_q, ws%moe_x_qk_sc, ws%moe_x_qk_q, ws%moe_x_qk_bs, do_opt, do_par)
      call matvec_weight_prequant(ws%hb2(1:n_ff_e), up, x_in, &
                                  ws%moe_x_q8_sc, ws%moe_x_q8_q, ws%moe_x_qk_sc, ws%moe_x_qk_q, ws%moe_x_qk_bs, do_opt, do_par)
    end if

    if (do_det) then
      call ft_swiglu_portable(ws%hb_out, ws%hb, ws%hb2, n_ff_e)
    else
      call ft_swiglu_f32_ref(ws%hb_out, ws%hb, ws%hb2, n_ff_e)
    end if

    call matvec_weight_dispatch(ws%moe_out, down, ws%hb_out(1:n_ff_e), &
                                ws%act_q8_scales, ws%act_q8_vals, &
                                ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, &
                                do_opt, do_par)
  end subroutine expert_token

  !> Batched MoE FFN: route every column first, then visit each selected expert
  !> once with all of its columns so its weights are read and unpacked once per
  !> tile. Contributions are kept per rank and summed in each token's own rank
  !> order, so grouping cannot change the result.
  subroutine moe_ffn_batch(layer, l, store, hp, x, y, nb, ws, moe, do_opt, do_par, do_det, status)
    type(ft_layer_t), intent(in) :: layer
    integer, intent(in) :: l
    type(ft_expert_store_t), intent(in) :: store
    type(ft_hparams_t), intent(in) :: hp
    real(real32), contiguous, intent(in) :: x(:, :)
    real(real32), contiguous, intent(inout) :: y(:, :)
    integer, intent(in) :: nb
    type(ft_workspace_t), intent(inout) :: ws
    type(moe_scratch_t), intent(inout) :: moe
    logical, intent(in) :: do_opt, do_par, do_det
    type(ft_status_t), intent(out) :: status
    integer :: d, k, n_ff, e, r, t, g, n_g, i, tg, tu, s
    real(real32) :: sh_gate(1), g_s

    status = ft_status_ok()
    d = hp%n_embd
    k = hp%n_experts_used
    n_ff = hp%n_ff_exp
    do t = 1, nb
      call moe_route(layer, hp, x(:, t), ws, do_opt, do_par, do_det)
      moe%sel(1:k, t) = ws%moe_sel(1:k)
      moe%sel_w(1:k, t) = ws%moe_sel_w(1:k)
    end do

    do e = 1, hp%n_experts
      n_g = 0
      do t = 1, nb
        do r = 1, k
          if (moe%sel(r, t) /= e) cycle
          n_g = n_g + 1
          moe%col(n_g) = t
          moe%rank(n_g) = r
          moe%x(1:d, n_g) = x(1:d, t)
        end do
      end do
      if (n_g == 0) cycle

      tg = ggml_to_qt(layer%wgate_exps(e)%ggml_type)
      tu = ggml_to_qt(layer%wup_exps(e)%ggml_type)
      if (needs_q8_0(tg) .or. needs_q8_0(tu)) then
        do g = 1, n_g
          call ft_quantize_q8_0_ref(moe%x(:, g), d, moe%q8_sc(:, g), moe%q8_q(:, g))
        end do
      end if
      if (needs_q8_k(tg) .or. needs_q8_k(tu)) then
        do g = 1, n_g
          call ft_quantize_q8_k_wide(moe%x(:, g), d, moe%qk_sc(:, g), moe%qk_q(:, g), moe%qk_bs(:, g))
        end do
      end if
      if (store%on_demand) then
        call ft_expert_fetch(ws%experts, store, l, e, s, status)
        if (.not. ft_is_ok(status)) return
        associate (x_s => ws%experts%slot(s))
          call expert_batch(x_s%gate, x_s%up, x_s%down, n_ff, n_g, moe, do_det)
        end associate
      else
        call expert_batch(layer%wgate_exps(e), layer%wup_exps(e), layer%wdown_exps(e), n_ff, n_g, moe, do_det)
      end if
      do g = 1, n_g
        moe%part(1:d, moe%rank(g), moe%col(g)) = moe%out(1:d, g)
      end do
    end do

    do t = 1, nb
      y(1:d, t) = 0.0_real32
      do r = 1, k
        do i = 1, d
          y(i, t) = y(i, t) + moe%sel_w(r, t) * moe%part(i, r, t)
        end do
      end do
    end do

    if (layer%has_shared_exp) then
      do t = 1, nb
        moe%x(1:d, t) = x(1:d, t)
      end do
      tg = ggml_to_qt(layer%wgate_shexp%ggml_type)
      tu = ggml_to_qt(layer%wup_shexp%ggml_type)
      if (needs_q8_0(tg) .or. needs_q8_0(tu)) then
        do t = 1, nb
          call ft_quantize_q8_0_ref(moe%x(:, t), d, moe%q8_sc(:, t), moe%q8_q(:, t))
        end do
      end if
      if (needs_q8_k(tg) .or. needs_q8_k(tu)) then
        do t = 1, nb
          call ft_quantize_q8_k_wide(moe%x(:, t), d, moe%qk_sc(:, t), moe%qk_q(:, t), moe%qk_bs(:, t))
        end do
      end if
      call expert_batch(layer%wgate_shexp, layer%wup_shexp, layer%wdown_shexp, hp%n_ff_shexp, nb, moe, do_det)
      do t = 1, nb
        call matvec_weight_dispatch(sh_gate, layer%wmoe_shexp_gate, x(:, t), &
                                    ws%act_q8_scales, ws%act_q8_vals, &
                                    ws%act_qk_scales, ws%act_qk_vals, ws%act_qk_bsums, &
                                    do_opt, do_par)
        g_s = ft_sigmoid(sh_gate(1), do_det)
        do i = 1, d
          y(i, t) = y(i, t) + g_s * moe%out(i, t)
        end do
      end do
    end if
  end subroutine moe_ffn_batch

  !> One expert applied to the n_g gathered columns of moe%x, into moe%out.
  subroutine expert_batch(gate, up, down, n_ff, n_g, moe, do_det)
    type(ft_weight_2d_t), intent(in) :: gate, up, down
    integer, intent(in) :: n_ff, n_g
    type(moe_scratch_t), intent(inout) :: moe
    logical, intent(in) :: do_det
    integer :: g

    call matmul_gate_up_prequant(moe%hb, moe%hb2, gate, up, moe%x, moe%q8_sc, moe%q8_q, &
                                 moe%qk_sc, moe%qk_q, moe%qk_bs, n_g)
    do g = 1, n_g
      if (do_det) then
        call ft_swiglu_portable(moe%hbo(:, g), moe%hb(:, g), moe%hb2(:, g), n_ff)
      else
        call ft_swiglu_f32_ref(moe%hbo(:, g), moe%hb(:, g), moe%hb2(:, g), n_ff)
      end if
    end do
    call matmul_weight_dispatch(moe%out, down, moe%hbo, moe%q8_sc, moe%q8_q, &
                                moe%qk_sc, moe%qk_q, moe%qk_bs, n_g)
  end subroutine expert_batch

  !> Allocate the bounded scratch for one prompt tile of grouped experts.
  subroutine moe_scratch_init(moe, hp, tile, astat)
    type(moe_scratch_t), intent(out) :: moe
    type(ft_hparams_t), intent(in) :: hp
    integer, intent(in) :: tile
    integer, intent(out) :: astat
    integer :: d, f, k, n8, nk

    d = hp%n_embd
    f = max(hp%n_ff_exp, hp%n_ff_shexp)
    k = hp%n_experts_used
    n8 = (max(d, f) + FT_QK8_0 - 1) / FT_QK8_0
    nk = (max(d, f) + FT_QK_K - 1) / FT_QK_K
    allocate (moe%sel(k, tile), moe%col(tile), moe%rank(tile), moe%sel_w(k, tile), &
              moe%x(d, tile), moe%hb(f, tile), moe%hb2(f, tile), moe%hbo(f, tile), &
              moe%out(d, tile), moe%part(d, k, tile), moe%q8_sc(n8, tile), &
              moe%q8_q(n8 * FT_QK8_0, tile), moe%qk_sc(nk, tile), moe%qk_q(nk * FT_QK_K, tile), &
              moe%qk_bs(16 * nk, tile), stat=astat)
  end subroutine moe_scratch_init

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

  !> An error that says how many tokens were asked for.
  pure function no_room(n_prompt, n_new, n_ctx) result(status)
    integer(int64), intent(in) :: n_prompt
    integer, intent(in) :: n_new, n_ctx
    type(ft_status_t) :: status
    character(len=128) :: line

    write (line, '(i0,a,i0,a,i0)') n_prompt, " prompt and ", n_new, " new tokens exceed the context of ", n_ctx
    status = ft_status_err(FT_ERR_LIMIT, trim(line))
  end function no_room

end module ft_forward
