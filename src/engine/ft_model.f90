!> Wave 3/4 Llama-architecture model representation (F32, Q8_0, and Q4_0 weights),
!> GGUF v3 loader, and zero-allocation pre-allocated decode workspace.
!> Weights stay in GGUF column-contiguous order W(n_in, n_out) with zero transpose;
!> quantized tensors stay packed as raw int8 byte slabs (K2).
module ft_model
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_utf8, only: ft_display_text
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_INVALID_ARG, &
                       FT_ERR_LIMIT
  use ft_bytes, only: ft_decode_f32, ft_stream_t, ft_stream_open, ft_stream_close
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_split_t, &
                     GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, &
                     GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, &
                     GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1, &
                     ft_ggml_type_name, ft_gguf_inspect, ft_gguf_free, &
                     ft_gguf_inspect_split, ft_gguf_split_free, &
                     ft_gguf_get_string, ft_gguf_get_int64, ft_gguf_get_real64, &
                     ft_gguf_get_bool, ft_gguf_find_tensor, &
                     ft_gguf_read_tensor_f32_stream, ft_gguf_read_tensor_bytes_stream, &
                     ft_gguf_read_tensor_range_stream
  use ft_f16, only: ft_f16_init_lut
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES
  use ft_lowbit_ref, only: FT_Q3_K_BYTES, FT_IQ4_XS_BYTES, FT_IQ4_NL_BYTES, FT_Q5_1_BYTES
  use ft_experts, only: ft_weight_2d_t, ft_expert_part_t, ft_expert_store_t, ft_expert_cache_t, &
                        ft_expert_store_file, ft_expert_store_reset, ft_expert_cache_free
  use ft_deltanet, only: ft_delta_shape_t, ft_delta_work_t, ft_delta_work_init, ft_delta_work_bytes
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_bytes, &
                         ft_kv_cache_add_recurrent, ft_recurrent_bytes
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_load_gguf, ft_tokenizer_free
  implicit none
  private

  public :: ft_hparams_t, ft_weight_2d_t, ft_layer_t, ft_model_t, ft_workspace_t, ft_token_table_t
  public :: ft_model_load, ft_model_load_f32, ft_model_free, &
            ft_workspace_init, ft_workspace_free, ft_workspace_bytes, ft_model_cache_init, ft_model_cache_bytes

  ! Published divisors are 1 or more. A tiny one would overflow the angles.
  real(real32), parameter :: MIN_ROPE_DIVISOR = 1.0e-6_real32
  integer(int64), parameter :: FT_MODEL_MAX_LAYERS = 1024_int64
  integer(int64), parameter :: FT_MODEL_MAX_DIM    = 1048576_int64
  integer(int64), parameter :: FT_MODEL_MAX_CTX    = 1048576_int64
  ! Same ceiling as a single KV cache.
  integer(int64), parameter :: FT_WORKSPACE_MAX_BYTES = 8589934592_int64

  type :: ft_hparams_t
    character(len=:), allocatable :: arch
    character(len=:), allocatable :: name
    integer :: n_vocab = 0
    integer :: n_ctx = 0
    integer :: n_embd = 0
    integer :: n_ff = 0
    integer :: n_layers = 0
    integer :: n_heads = 0
    integer :: n_kv_heads = 0
    integer :: d_head = 0
    integer :: n_rot = 0
    real(real32) :: rms_eps = 1.0e-5_real32
    real(real32) :: rope_freq_base = 10000.0_real32
    real(real32) :: rope_freq_scale = 1.0_real32
    ! Wave 17: YaRN long-context RoPE scaling parameters (yarn_scale <= 1.0 disables YaRN)
    real(real32) :: yarn_scale = 1.0_real32
    integer :: yarn_orig_ctx = 0
    real(real32) :: yarn_beta_fast = 32.0_real32
    real(real32) :: yarn_beta_slow = 1.0_real32
    real(real32) :: yarn_attn_factor = 1.0_real32
    logical :: rope_is_neox = .false.
    logical :: tied_embeddings = .false.
    logical :: qk_norm_full = .false.
    logical :: is_post_norm = .false.
    integer :: no_rope_layer_step = 0
    integer :: swa_window = 0
    integer :: n_shards = 1
    integer :: n_experts = 0
    integer :: n_experts_used = 0
    integer :: n_ff_exp = 0
    integer :: n_ff_shexp = 0
    logical :: moe_norm_weights = .false.
    real(real32) :: moe_weights_scale = 1.0_real32
    integer :: pooling = 0       ! GGUF pooling_type: 0 not given, 1 mean, 2 first token, 3 last token, 4 rank
    logical :: gated_attention = .false. ! attn_q also gives one gate per output value
    integer :: n_recurrent = 0           ! layers with linear attention instead of K and V rows
    type(ft_delta_shape_t) :: delta = ft_delta_shape_t() ! their sizes
  end type ft_hparams_t

  type :: ft_layer_t
    real(real32), allocatable :: attn_norm(:)
    real(real32), allocatable :: attn_post_norm(:)
    real(real32), allocatable :: attn_q_norm(:)
    real(real32), allocatable :: attn_k_norm(:)
    type(ft_weight_2d_t) :: wq
    type(ft_weight_2d_t) :: wk
    type(ft_weight_2d_t) :: wv
    type(ft_weight_2d_t) :: wo
    real(real32), allocatable :: bq(:)
    real(real32), allocatable :: bk(:)
    real(real32), allocatable :: bv(:)
    real(real32), allocatable :: bo(:)
    real(real32), allocatable :: ffn_norm(:)
    real(real32), allocatable :: ffn_post_norm(:)
    type(ft_weight_2d_t) :: wgate
    type(ft_weight_2d_t) :: wup
    type(ft_weight_2d_t) :: wdown
    real(real32), allocatable :: bgate(:)
    real(real32), allocatable :: bup(:)
    real(real32), allocatable :: bdown(:)
    logical :: is_moe = .false.
    logical :: has_shared_exp = .false.
    type(ft_weight_2d_t) :: wmoe_gate
    type(ft_weight_2d_t), allocatable :: wgate_exps(:)
    type(ft_weight_2d_t), allocatable :: wup_exps(:)
    type(ft_weight_2d_t), allocatable :: wdown_exps(:)
    type(ft_weight_2d_t) :: wmoe_shexp_gate
    type(ft_weight_2d_t) :: wgate_shexp
    type(ft_weight_2d_t) :: wup_shexp
    type(ft_weight_2d_t) :: wdown_shexp
    logical :: use_rope = .true.
    integer :: swa_window = 0
    integer :: slot = 0             ! place in the KV cache, among layers of the same kind
    ! Linear attention, which keeps a fixed state instead of K and V rows. It
    ! uses wo for its output, and has no wq, wk or wv.
    logical :: is_recurrent = .false.
    type(ft_weight_2d_t) :: wqkv, wz, walpha, wbeta
    real(real32), allocatable :: conv(:, :), delta_a(:), delta_dt(:), delta_norm(:)
  end type ft_layer_t

  type :: ft_model_t
    logical :: loaded = .false.
    integer(int64) :: weight_bytes = 0_int64    ! every tensor payload in the file
    integer(int64) :: load_copy_bytes = 0_int64 ! largest temporary while loading
    integer(int64) :: expert_bytes = 0_int64    ! part of weight_bytes held by experts
    type(ft_expert_store_t) :: experts          ! where to read experts on demand
    logical :: has_lora = .false.               ! set by ft_lora_load
    character(len=64) :: lora_sha256 = ""
    real(real32) :: lora_scale = 0.0_real32
    integer(int64) :: lora_bytes = 0_int64      ! factors held beside the weights
    integer :: lora_tensors = 0
    type(ft_hparams_t) :: hp
    type(ft_tokenizer_t) :: tok
    type(ft_weight_2d_t) :: token_embd
    real(real32), allocatable :: output_norm(:)
    real(real32), allocatable :: rope_freqs(:)  ! one divisor per rotary pair, from Llama 3.1 on
    type(ft_weight_2d_t) :: output_weight
    type(ft_layer_t), allocatable :: layers(:)
  end type ft_model_t

  !> Cached table of decoded token bytes for masked generation. Built once per
  !> workspace and model vocabulary so repeated constrained requests skip it.
  type :: ft_token_table_t
    integer :: n_vocab = 0
    integer(int32) :: vocab_size = 0_int32
    integer(int64) :: vocab_hash(2) = 0_int64
    integer :: builds = 0
    integer, allocatable :: first(:)   !! token t covers first(t) to first(t+1)-1
    character(len=:), allocatable :: pool
  end type ft_token_table_t

  type :: ft_workspace_t
    logical :: initialized = .false.
    integer :: n_embd = 0
    integer :: n_ff = 0
    integer :: n_vocab = 0
    integer :: n_ctx = 0
    integer :: q_dim = 0
    integer :: kv_dim = 0
    integer :: n_rot = 0
    real(real32), allocatable :: x(:)
    real(real32), allocatable :: xb(:)
    real(real32), allocatable :: xb2(:)
    real(real32), allocatable :: q(:)
    real(real32), allocatable :: k(:)
    real(real32), allocatable :: v(:)
    real(real32), allocatable :: gate(:)        ! used only with gated attention
    real(real32), allocatable :: att_out(:)
    real(real32), allocatable :: hb(:)
    real(real32), allocatable :: hb2(:)
    real(real32), allocatable :: hb_out(:)
    real(real32), allocatable :: logits(:)
    real(real32), allocatable :: rope_cs(:)
    real(real32), allocatable :: rope_sn(:)
    real(real32), allocatable :: att_scores(:)
    real(real32), allocatable :: att_probs(:)
    real(real32), allocatable :: att_scores_2d(:, :)
    real(real32), allocatable :: att_probs_2d(:, :)
    real(real32), allocatable :: act_q8_scales(:)
    integer(int8), allocatable :: act_q8_vals(:)
    real(real32), allocatable :: act_qk_scales(:)
    integer(int8), allocatable :: act_qk_vals(:)
    integer(int32), allocatable :: act_qk_bsums(:)
    real(real32), allocatable :: moe_logits(:)
    real(real32), allocatable :: moe_probs(:)
    real(real32), allocatable :: moe_out(:)
    integer, allocatable :: moe_sel(:)
    real(real32), allocatable :: moe_sel_w(:)
    logical, allocatable :: moe_picked(:)
    real(real32), allocatable :: moe_x_q8_sc(:), moe_x_qk_sc(:)
    integer(int8), allocatable :: moe_x_q8_q(:), moe_x_qk_q(:)
    integer(int32), allocatable :: moe_x_qk_bs(:)
    type(ft_expert_cache_t) :: experts          ! used only with experts on demand
    type(ft_delta_work_t) :: delta              ! used only by linear attention layers
    type(ft_token_table_t), allocatable :: token_table ! cached token bytes for constrained output
  end type ft_workspace_t

contains

  !> Load a supported model (llama, qwen2, qwen3, qwen35, qwen35moe, smollm3, olmo2, olmoe, qwen3moe)
  !> and its tokenizer from a single or multi-shard split GGUF v3 file.
  !> max_bytes refuses a file whose tensors plus the largest loading copy exceed
  !> the budget, before any tensor is read. header_only stops at the same point
  !> and returns hyperparameters and byte totals with model%loaded false.
  !> experts_on_demand leaves expert weights in the file. Every workspace then
  !> needs ft_expert_cache_init, and max_bytes does not count the experts.
  subroutine ft_model_load(path, model, status, max_bytes, header_only, experts_on_demand)
    character(len=*), intent(in) :: path
    type(ft_model_t), intent(out) :: model
    type(ft_status_t), intent(out) :: status
    integer(int64), intent(in), optional :: max_bytes
    logical, intent(in), optional :: header_only, experts_on_demand
    type(ft_gguf_info_t) :: info0
    type(ft_gguf_split_t) :: split_info
    type(ft_gguf_info_t), allocatable :: shards(:)
    type(ft_stream_t), allocatable :: streams(:)
    character(len=:), allocatable :: arch, mname, prefix, scale_type
    character(len=32) :: lnum
    integer(int64) :: v_ctx, v_embd, v_layers, v_ff, v_heads, v_kv, v_dhead, v_rot
    integer(int64) :: resident
    integer(int64) :: v_swa, v_norope, v_exp, v_exp_used, v_ff_exp, v_ff_shexp, s_idx, t_idx
    real(real64) :: r_eps, r_base, r_scale, r_wscale
    logical :: found, is_split_load, b_norm, is_qwen35
    integer :: l, q_dim, q_out, kv_dim, n_sh, qn_dim, kn_dim, s, n_file_layers, n_rec

    call ft_f16_init_lut()
    is_split_load = .false.
    call ft_gguf_inspect(path, info0, status)
    if (.not. ft_is_ok(status)) return

    if (info0%has_split .and. info0%split_count > 1_int64) then
      call ft_gguf_free(info0)
      call ft_gguf_inspect_split(path, split_info, status)
      if (.not. ft_is_ok(status)) return
      is_split_load = .true.
      n_sh = int(split_info%shard_count)
      call move_alloc(split_info%shards, shards)
      split_info%shard_count = 0_int64
    else
      allocate (shards(1))
      shards(1) = info0
      call ft_gguf_free(info0)
      n_sh = 1
    end if
    model%hp%n_shards = n_sh

    call ft_tokenizer_load_gguf(shards(1), model%tok, status)
    if (.not. ft_is_ok(status)) goto 900

    ! Open one persistent stream handle per shard AFTER tokenizer load so the
    ! same file is never connected to two Fortran units simultaneously (F2018 12.5.6.10).
    allocate (streams(n_sh))
    do s = 1, n_sh
      call ft_stream_open(streams(s), shards(s)%path, status)
      if (.not. ft_is_ok(status)) goto 900
    end do

    call ft_gguf_get_string(shards(1), "general.architecture", arch, found)
    if (.not. found .or. len(arch) == 0) then
      status = ft_status_err(FT_ERR_FORMAT, "missing general.architecture metadata")
      goto 900
    end if
    if (arch /= "llama" .and. arch /= "qwen2" .and. arch /= "qwen3" .and. &
        arch /= "smollm3" .and. arch /= "olmo2" .and. arch /= "qwen35" .and. &
        arch /= "qwen35moe" .and. arch /= "olmoe" .and. arch /= "qwen3moe") then
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "loader supports llama, qwen2, qwen3, qwen35, qwen35moe, smollm3, olmo2, olmoe, and qwen3moe; got: " // &
        ft_display_text(arch, .true.))
      goto 900
    end if

    is_qwen35 = (arch == "qwen35" .or. arch == "qwen35moe")
    model%hp%arch = arch
    model%hp%rope_is_neox = (arch == "qwen2" .or. arch == "qwen3" .or. &
                             arch == "olmo2" .or. arch == "olmoe" .or. arch == "qwen3moe" .or. is_qwen35)
    model%hp%qk_norm_full = (arch == "olmo2" .or. arch == "olmoe")
    model%hp%is_post_norm = (arch == "olmo2")
    model%hp%moe_norm_weights = (arch == "qwen3moe" .or. arch == "qwen35moe")
    model%hp%gated_attention = is_qwen35
    model%hp%moe_weights_scale = 1.0_real32
    if (arch == "smollm3") then
      call ft_gguf_get_int64(shards(1), arch // ".rope.no_rope_layer_step", v_norope, found)
      if (found .and. v_norope > 0_int64) then
        model%hp%no_rope_layer_step = int(v_norope)
      else
        model%hp%no_rope_layer_step = 4
      end if
    else
      model%hp%no_rope_layer_step = 0
    end if

    call ft_gguf_get_string(shards(1), "general.name", mname, found)
    if (found) then
      model%hp%name = ft_display_text(mname(:min(len(mname), 256)), .true.)
    else
      model%hp%name = path
    end if

    call read_required_pos_i64(shards(1), arch // ".context_length", FT_MODEL_MAX_CTX, v_ctx, status)
    if (.not. ft_is_ok(status)) goto 900
    call read_required_pos_i64(shards(1), arch // ".embedding_length", FT_MODEL_MAX_DIM, v_embd, status)
    if (.not. ft_is_ok(status)) goto 900
    call read_required_pos_i64(shards(1), arch // ".block_count", FT_MODEL_MAX_LAYERS, v_layers, status)
    if (.not. ft_is_ok(status)) goto 900
    call ft_gguf_get_int64(shards(1), arch // ".feed_forward_length", v_ff, found)
    if (.not. found) v_ff = 0_int64
    call ft_gguf_get_int64(shards(1), arch // ".expert_count", v_exp, found)
    if (.not. found) v_exp = 0_int64
    call ft_gguf_get_int64(shards(1), arch // ".expert_used_count", v_exp_used, found)
    if (.not. found) v_exp_used = 0_int64
    call ft_gguf_get_int64(shards(1), arch // ".expert_feed_forward_length", v_ff_exp, found)
    if (.not. found) v_ff_exp = v_ff
    call ft_gguf_get_int64(shards(1), arch // ".expert_shared_feed_forward_length", v_ff_shexp, found)
    if (.not. found) v_ff_shexp = 0_int64

    ! A dense architecture name with experts loads as a mixture too.
    if (arch == "olmoe" .or. arch == "qwen3moe" .or. arch == "qwen35moe" .or. v_exp /= 0_int64) then
      if (v_exp <= 0_int64 .or. v_exp > 1024_int64) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid or missing expert_count for MoE model")
        goto 900
      end if
      if (v_exp_used <= 0_int64 .or. v_exp_used > v_exp) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid or missing expert_used_count for MoE model")
        goto 900
      end if
      if (v_ff_exp <= 0_int64 .or. v_ff_exp > FT_MODEL_MAX_DIM) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid expert_feed_forward_length for MoE model")
        goto 900
      end if
      if (arch == "qwen35moe" .and. v_ff_shexp == 0_int64) then
        v_ff_shexp = merge(v_ff, v_ff_exp, v_ff > 0_int64)
      end if
      if (v_ff_shexp < 0_int64 .or. v_ff_shexp > FT_MODEL_MAX_DIM .or. &
          (arch == "qwen35moe" .and. v_ff_shexp <= 0_int64)) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid expert_shared_feed_forward_length for MoE model")
        goto 900
      end if
      if (v_ff <= 0_int64) v_ff = max(v_ff_exp, v_ff_shexp)
      if (v_ff > FT_MODEL_MAX_DIM) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid feed_forward_length")
        goto 900
      end if
    else
      v_exp_used = 0_int64
      v_ff_exp = 0_int64
      v_ff_shexp = 0_int64
      if (v_ff <= 0_int64 .or. v_ff > FT_MODEL_MAX_DIM) then
        status = ft_status_err(FT_ERR_FORMAT, "missing or invalid feed_forward_length")
        goto 900
      end if
    end if
    model%hp%n_experts = int(v_exp)
    model%hp%n_experts_used = int(v_exp_used)
    model%hp%n_ff_exp = int(v_ff_exp)
    model%hp%n_ff_shexp = int(v_ff_shexp)
    call ft_gguf_get_bool(shards(1), arch // ".expert_weights_norm", b_norm, found)
    if (found) model%hp%moe_norm_weights = b_norm
    call ft_gguf_get_real64(shards(1), arch // ".expert_weights_scale", r_wscale, found)
    if (found .and. ieee_is_finite(r_wscale) .and. r_wscale > 0.0_real64) then
      model%hp%moe_weights_scale = real(r_wscale, real32)
    end if
    call read_required_pos_i64(shards(1), arch // ".attention.head_count", v_embd, v_heads, status)
    if (.not. ft_is_ok(status)) goto 900

    call ft_gguf_get_int64(shards(1), arch // ".attention.head_count_kv", v_kv, found)
    if (.not. found) v_kv = v_heads
    if (v_kv <= 0_int64 .or. v_kv > v_heads) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid attention.head_count_kv")
      goto 900
    end if
    if (mod(v_heads, v_kv) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "head_count not divisible by head_count_kv")
      goto 900
    end if

    call ft_gguf_get_int64(shards(1), arch // ".attention.key_length", v_dhead, found)
    if (found) then
      if (v_dhead <= 0_int64 .or. v_dhead > FT_MODEL_MAX_DIM) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid attention.key_length")
        goto 900
      end if
    else
      if (mod(v_embd, v_heads) /= 0_int64) then
        status = ft_status_err(FT_ERR_FORMAT, "embedding_length not divisible by head_count")
        goto 900
      end if
      v_dhead = v_embd / v_heads
    end if

    model%hp%n_vocab    = int(model%tok%vocab_size)
    model%hp%n_ctx      = int(v_ctx)
    model%hp%n_embd     = int(v_embd)
    model%hp%n_layers   = int(v_layers)
    n_file_layers = model%hp%n_layers
    model%hp%n_ff       = int(v_ff)
    model%hp%n_heads    = int(v_heads)
    model%hp%n_kv_heads = int(v_kv)
    model%hp%d_head     = int(v_dhead)

    call ft_gguf_get_int64(shards(1), arch // ".rope.dimension_count", v_rot, found)
    if (.not. found) v_rot = int(model%hp%d_head, int64)
    if (v_rot <= 0_int64 .or. v_rot > int(model%hp%d_head, int64) .or. &
        mod(v_rot, 2_int64) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid rope.dimension_count")
      goto 900
    end if
    model%hp%n_rot = int(v_rot)

    call ft_gguf_get_real64(shards(1), arch // ".attention.layer_norm_rms_epsilon", r_eps, found)
    if (found) then
      if (.not. (ieee_is_finite(r_eps) .and. r_eps > 0.0_real64)) then
        status = ft_status_err(FT_ERR_FORMAT, "layer_norm_rms_epsilon must be finite and positive")
        goto 900
      end if
      model%hp%rms_eps = real(r_eps, real32)
      if (.not. (ieee_is_finite(model%hp%rms_eps) .and. model%hp%rms_eps > 0.0_real32)) then
        status = ft_status_err(FT_ERR_FORMAT, "layer_norm_rms_epsilon underflows or overflows real32")
        goto 900
      end if
    else
      model%hp%rms_eps = 1.0e-5_real32
    end if

    call ft_gguf_get_real64(shards(1), arch // ".rope.freq_base", r_base, found)
    if (found) then
      if (.not. (ieee_is_finite(r_base) .and. r_base > 0.0_real64)) then
        status = ft_status_err(FT_ERR_FORMAT, "rope.freq_base must be finite and positive")
        goto 900
      end if
      model%hp%rope_freq_base = real(r_base, real32)
      if (.not. (ieee_is_finite(model%hp%rope_freq_base) .and. model%hp%rope_freq_base > 0.0_real32)) then
        status = ft_status_err(FT_ERR_FORMAT, "rope.freq_base underflows or overflows real32")
        goto 900
      end if
    else
      model%hp%rope_freq_base = 10000.0_real32
    end if

    model%hp%rope_freq_scale = 1.0_real32
    model%hp%yarn_scale = 1.0_real32
    model%hp%yarn_orig_ctx = model%hp%n_ctx
    model%hp%yarn_beta_fast = 32.0_real32
    model%hp%yarn_beta_slow = 1.0_real32
    model%hp%yarn_attn_factor = 1.0_real32
    call ft_gguf_get_string(shards(1), arch // ".rope.scaling.type", scale_type, found)
    if (found .and. scale_type /= "none" .and. scale_type /= "linear" .and. scale_type /= "yarn") then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "unsupported rope.scaling.type: " // ft_display_text(scale_type, .true.))
      goto 900
    end if
    if (found .and. scale_type == "yarn") then
      call ft_gguf_get_real64(shards(1), arch // ".rope.scaling.factor", r_scale, found)
      if (found .and. ieee_is_finite(r_scale) .and. r_scale > 1.0_real64 .and. &
          r_scale <= 1024.0_real64) then
        model%hp%yarn_scale = real(r_scale, real32)
      end if
      call ft_gguf_get_int64(shards(1), arch // ".rope.scaling.original_context_length", v_swa, found)
      if (found .and. v_swa > 0_int64 .and. v_swa <= FT_MODEL_MAX_CTX) then
        model%hp%yarn_orig_ctx = int(v_swa)
      end if
      call ft_gguf_get_real64(shards(1), arch // ".rope.scaling.attn_factor", r_scale, found)
      if (found .and. ieee_is_finite(r_scale) .and. r_scale > 0.0_real64 .and. &
          r_scale <= 100.0_real64) then
        model%hp%yarn_attn_factor = real(r_scale, real32)
      end if
    else if (found .and. scale_type == "linear") then
      call ft_gguf_get_real64(shards(1), arch // ".rope.scaling.factor", r_scale, found)
      if (found .and. ieee_is_finite(r_scale) .and. r_scale > 0.0_real64) then
        model%hp%rope_freq_scale = real(1.0_real64 / r_scale, real32)
        if (.not. (ieee_is_finite(model%hp%rope_freq_scale) .and. &
                   model%hp%rope_freq_scale > 0.0_real32)) then
          model%hp%rope_freq_scale = 1.0_real32
        end if
      end if
    else
      call ft_gguf_get_real64(shards(1), arch // ".rope.scale_linear", r_scale, found)
      if (found .and. ieee_is_finite(r_scale) .and. r_scale > 0.0_real64) then
        model%hp%rope_freq_scale = real(1.0_real64 / r_scale, real32)
        if (.not. (ieee_is_finite(model%hp%rope_freq_scale) .and. &
                   model%hp%rope_freq_scale > 0.0_real32)) then
          model%hp%rope_freq_scale = 1.0_real32
        end if
      end if
    end if

    call ft_gguf_get_int64(shards(1), arch // ".attention.sliding_window", v_swa, found)
    if (found .and. v_swa > 0_int64 .and. v_swa <= int(model%hp%n_ctx, int64)) then
      model%hp%swa_window = int(v_swa)
    else
      model%hp%swa_window = 0
    end if

    if (int(model%hp%n_heads, int64) * int(model%hp%d_head, int64) > FT_MODEL_MAX_DIM .or. &
        int(model%hp%n_kv_heads, int64) * int(model%hp%d_head, int64) > FT_MODEL_MAX_DIM) then
      status = ft_status_err(FT_ERR_LIMIT, "attention Q/KV projection dimension exceeds safety cap")
      goto 900
    end if
    q_dim  = model%hp%n_heads * model%hp%d_head
    kv_dim = model%hp%n_kv_heads * model%hp%d_head
    q_out = q_dim
    if (model%hp%gated_attention) q_out = 2 * q_dim
    if (model%hp%qk_norm_full) then
      qn_dim = q_dim
      kn_dim = kv_dim
    else
      qn_dim = model%hp%d_head
      kn_dim = model%hp%d_head
    end if

    call ft_gguf_get_int64(shards(1), arch // ".pooling_type", v_rot, found)
    if (found .and. v_rot >= 0_int64 .and. v_rot <= 4_int64) model%hp%pooling = int(v_rot)

    if (is_qwen35) then
      call read_linear_attention(shards(1), arch, model%hp, status)
      if (.not. ft_is_ok(status)) goto 900
    end if

    call check_tensor_names(shards, model%hp, n_file_layers, status)
    if (.not. ft_is_ok(status)) goto 900
    call tensor_totals(shards, model%hp%n_layers, model%weight_bytes, model%load_copy_bytes, model%expert_bytes)
    if (present(experts_on_demand)) model%experts%on_demand = experts_on_demand
    if (model%experts%on_demand .and. (model%hp%n_experts <= 0 .or. model%expert_bytes <= 0_int64)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "this model has no experts to read on demand")
      goto 900
    end if
    resident = model%weight_bytes
    if (model%experts%on_demand) resident = resident - model%expert_bytes
    if (present(max_bytes)) then
      if (max_bytes < model%load_copy_bytes .or. resident > max_bytes - model%load_copy_bytes) then
        status = ft_status_err(FT_ERR_LIMIT, "model weights exceed the memory budget")
        goto 900
      end if
    end if
    if (present(header_only)) then
      if (header_only) then
        call close_streams(streams)
        call free_shards(shards)
        status = ft_status_ok()
        return
      end if
    end if

    call load_weight_2d_shards(shards, streams, "token_embd.weight", model%hp%n_embd, model%hp%n_vocab, &
                               model%token_embd, status)
    if (.not. ft_is_ok(status)) goto 900

    call load_f32_1d_shards(shards, streams, "output_norm.weight", model%hp%n_embd, model%output_norm, status)
    if (.not. ft_is_ok(status)) goto 900

    call load_optional_f32_1d_shards(shards, streams, "rope_freqs.weight", model%hp%n_rot / 2, &
                                     model%rope_freqs, status)
    if (.not. ft_is_ok(status)) goto 900
    if (allocated(model%rope_freqs)) then
      status = ft_status_err(FT_ERR_FORMAT, "rope_freqs.weight must be finite and positive")
      if (.not. all(ieee_is_finite(model%rope_freqs))) goto 900
      if (.not. all(model%rope_freqs >= MIN_ROPE_DIVISOR)) goto 900
      status = ft_status_ok()
    end if

    call find_tensor_in_shards(shards, "output.weight", s_idx, t_idx)
    if (t_idx > 0_int64) then
      model%hp%tied_embeddings = .false.
      call load_weight_2d_shards(shards, streams, "output.weight", model%hp%n_embd, model%hp%n_vocab, &
                                 model%output_weight, status)
      if (.not. ft_is_ok(status)) goto 900
    else
      model%hp%tied_embeddings = .true.
    end if

    allocate (model%layers(model%hp%n_layers), stat=s)
    if (s /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the layer table")
      goto 900
    end if
    n_rec = 0
    do l = 1, model%hp%n_layers
      write (lnum, '(i0)') l - 1
      prefix = "blk." // trim(lnum) // "."
      call find_tensor_in_shards(shards, prefix // "ssm_a", s_idx, t_idx)
      model%layers(l)%is_recurrent = model%hp%n_recurrent > 0 .and. t_idx > 0_int64
      if (model%layers(l)%is_recurrent) then
        n_rec = n_rec + 1
        call find_tensor_in_shards(shards, prefix // "attn_q.weight", s_idx, t_idx)
        if (t_idx > 0_int64) then
          status = ft_status_err(FT_ERR_FORMAT, "a layer has both full and linear attention tensors: " // prefix // "attn_q.weight")
          goto 900
        end if
      end if
      model%layers(l)%slot = merge(n_rec, l - n_rec, model%layers(l)%is_recurrent)

      if (model%hp%no_rope_layer_step > 0) then
        model%layers(l)%use_rope = (mod(l, model%hp%no_rope_layer_step) /= 0)
      else
        model%layers(l)%use_rope = .true.
      end if

      if (model%hp%swa_window > 0) then
        if (arch == "olmo2") then
          if (mod(l, 4) /= 0) then
            model%layers(l)%swa_window = model%hp%swa_window
          else
            model%layers(l)%swa_window = 0
          end if
        else
          model%layers(l)%swa_window = model%hp%swa_window
        end if
      else
        model%layers(l)%swa_window = 0
      end if

      if (model%hp%is_post_norm) then
        call load_optional_f32_1d_shards(shards, streams, prefix // "attn_norm.weight", model%hp%n_embd, &
                                         model%layers(l)%attn_norm, status)
        if (.not. ft_is_ok(status)) goto 900
        call find_tensor_in_shards(shards, prefix // "post_attention_norm.weight", s_idx, t_idx)
        if (t_idx > 0_int64) then
          call load_f32_1d_shards(shards, streams, prefix // "post_attention_norm.weight", model%hp%n_embd, &
                                  model%layers(l)%attn_post_norm, status)
        else
          call load_f32_1d_shards(shards, streams, prefix // "attn_post_norm.weight", model%hp%n_embd, &
                                  model%layers(l)%attn_post_norm, status)
        end if
        if (.not. ft_is_ok(status)) goto 900
      else
        call load_f32_1d_shards(shards, streams, prefix // "attn_norm.weight", model%hp%n_embd, &
                                model%layers(l)%attn_norm, status)
        if (.not. ft_is_ok(status)) goto 900
        ! Qwen3.5 gives this name to the norm before the feed-forward block.
        if (.not. is_qwen35) call load_optional_f32_1d_shards(shards, streams, &
          prefix // "post_attention_norm.weight", model%hp%n_embd, model%layers(l)%attn_post_norm, status)
        if (.not. ft_is_ok(status)) goto 900
      end if

      if (model%layers(l)%is_recurrent) then
        call load_linear_attention(model%hp, shards, streams, prefix, model%layers(l), status)
        if (.not. ft_is_ok(status)) goto 900
      else
        call load_weight_2d_shards(shards, streams, prefix // "attn_q.weight", model%hp%n_embd, q_out, &
                                   model%layers(l)%wq, status)
        if (.not. ft_is_ok(status)) goto 900

        call load_weight_2d_shards(shards, streams, prefix // "attn_k.weight", model%hp%n_embd, kv_dim, &
                                   model%layers(l)%wk, status)
        if (.not. ft_is_ok(status)) goto 900

        call load_weight_2d_shards(shards, streams, prefix // "attn_v.weight", model%hp%n_embd, kv_dim, &
                                   model%layers(l)%wv, status)
        if (.not. ft_is_ok(status)) goto 900

        call load_weight_2d_shards(shards, streams, prefix // "attn_output.weight", q_dim, model%hp%n_embd, &
                                   model%layers(l)%wo, status)
        if (.not. ft_is_ok(status)) goto 900

        call load_optional_f32_1d_shards(shards, streams, prefix // "attn_q.bias", q_dim, model%layers(l)%bq, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "attn_k.bias", kv_dim, model%layers(l)%bk, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "attn_v.bias", kv_dim, model%layers(l)%bv, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "attn_output.bias", model%hp%n_embd, &
                                         model%layers(l)%bo, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "attn_q_norm.weight", qn_dim, &
                                         model%layers(l)%attn_q_norm, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "attn_k_norm.weight", kn_dim, &
                                         model%layers(l)%attn_k_norm, status)
        if (.not. ft_is_ok(status)) goto 900
        if (is_qwen35 .and. .not. (allocated(model%layers(l)%attn_q_norm) .and. &
                                   allocated(model%layers(l)%attn_k_norm))) then
          status = ft_status_err(FT_ERR_FORMAT, "missing the query or key norm of " // prefix)
          goto 900
        end if
      end if

      if (model%hp%is_post_norm) then
        call load_optional_f32_1d_shards(shards, streams, prefix // "ffn_norm.weight", model%hp%n_embd, &
                                         model%layers(l)%ffn_norm, status)
        if (.not. ft_is_ok(status)) goto 900
        call find_tensor_in_shards(shards, prefix // "post_ffw_norm.weight", s_idx, t_idx)
        if (t_idx > 0_int64) then
          call load_f32_1d_shards(shards, streams, prefix // "post_ffw_norm.weight", model%hp%n_embd, &
                                  model%layers(l)%ffn_post_norm, status)
        else
          call load_f32_1d_shards(shards, streams, prefix // "ffn_post_norm.weight", model%hp%n_embd, &
                                  model%layers(l)%ffn_post_norm, status)
        end if
        if (.not. ft_is_ok(status)) goto 900
      else
        call load_f32_1d_shards(shards, streams, prefix // trim(merge("post_attention_norm.weight", &
                                "ffn_norm.weight           ", is_qwen35)), model%hp%n_embd, &
                                model%layers(l)%ffn_norm, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "post_ffw_norm.weight", model%hp%n_embd, &
                                         model%layers(l)%ffn_post_norm, status)
        if (.not. ft_is_ok(status)) goto 900
      end if

      call find_tensor_in_shards(shards, prefix // "ffn_gate_inp.weight", s_idx, t_idx)
      if (t_idx > 0_int64 .and. model%hp%n_experts > 0) then
        model%layers(l)%is_moe = .true.
        call load_weight_2d_shards(shards, streams, prefix // "ffn_gate_inp.weight", &
                                   model%hp%n_embd, model%hp%n_experts, &
                                   model%layers(l)%wmoe_gate, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_experts(model, shards, streams, prefix, l, status)
        if (.not. ft_is_ok(status)) goto 900
        call find_tensor_in_shards(shards, prefix // "ffn_gate_shexp.weight", s_idx, t_idx)
        if (arch == "qwen35moe" .or. t_idx > 0_int64) then
          if (model%hp%n_ff_shexp <= 0) then
            status = ft_status_err(FT_ERR_FORMAT, "shared expert requires positive expert_shared_feed_forward_length")
            goto 900
          end if
          model%layers(l)%has_shared_exp = .true.
          call load_weight_2d_shards(shards, streams, prefix // "ffn_gate_inp_shexp.weight", &
                                     model%hp%n_embd, 1, model%layers(l)%wmoe_shexp_gate, status)
          if (.not. ft_is_ok(status)) goto 900
          call load_weight_2d_shards(shards, streams, prefix // "ffn_gate_shexp.weight", &
                                     model%hp%n_embd, model%hp%n_ff_shexp, model%layers(l)%wgate_shexp, status)
          if (.not. ft_is_ok(status)) goto 900
          call load_weight_2d_shards(shards, streams, prefix // "ffn_up_shexp.weight", &
                                     model%hp%n_embd, model%hp%n_ff_shexp, model%layers(l)%wup_shexp, status)
          if (.not. ft_is_ok(status)) goto 900
          call load_weight_2d_shards(shards, streams, prefix // "ffn_down_shexp.weight", &
                                     model%hp%n_ff_shexp, model%hp%n_embd, model%layers(l)%wdown_shexp, status)
          if (.not. ft_is_ok(status)) goto 900
        end if
      else if (arch == "qwen35moe") then
        status = ft_status_err(FT_ERR_FORMAT, "missing required tensor: " // prefix // "ffn_gate_inp.weight")
        goto 900
      else
        model%layers(l)%is_moe = .false.
        call load_weight_2d_shards(shards, streams, prefix // "ffn_gate.weight", model%hp%n_embd, model%hp%n_ff, &
                                   model%layers(l)%wgate, status)
        if (.not. ft_is_ok(status)) goto 900

        call load_weight_2d_shards(shards, streams, prefix // "ffn_up.weight", model%hp%n_embd, model%hp%n_ff, &
                                   model%layers(l)%wup, status)
        if (.not. ft_is_ok(status)) goto 900

        call load_weight_2d_shards(shards, streams, prefix // "ffn_down.weight", model%hp%n_ff, model%hp%n_embd, &
                                   model%layers(l)%wdown, status)
        if (.not. ft_is_ok(status)) goto 900

        call load_optional_f32_1d_shards(shards, streams, prefix // "ffn_gate.bias", model%hp%n_ff, &
                                         model%layers(l)%bgate, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "ffn_up.bias", model%hp%n_ff, &
                                         model%layers(l)%bup, status)
        if (.not. ft_is_ok(status)) goto 900
        call load_optional_f32_1d_shards(shards, streams, prefix // "ffn_down.bias", model%hp%n_embd, &
                                         model%layers(l)%bdown, status)
        if (.not. ft_is_ok(status)) goto 900
      end if
    end do

    if (n_rec /= model%hp%n_recurrent) then
      status = ft_status_err(FT_ERR_FORMAT, "the file's linear attention layers do not match full_attention_interval")
      goto 900
    end if
    if (model%experts%on_demand) then
      call finish_expert_store(model, shards, streams, status)
      if (.not. ft_is_ok(status)) goto 900
    end if
    call close_streams(streams)
    call free_shards(shards)
    if (is_split_load) call ft_gguf_split_free(split_info)
    model%loaded = .true.
    status = ft_status_ok()
    return

900 continue
    call close_streams(streams)
    call free_shards(shards)
    if (is_split_load) call ft_gguf_split_free(split_info)
    call ft_model_free(model)
  end subroutine ft_model_load

  subroutine load_experts(model, shards, streams, prefix, l, status)
    type(ft_model_t), intent(inout) :: model
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_stream_t), intent(inout) :: streams(:)
    character(len=*), intent(in) :: prefix
    integer, intent(in) :: l
    type(ft_status_t), intent(out) :: status

    associate (hp => model%hp, layer => model%layers(l))
      if (model%experts%on_demand) then
        if (.not. allocated(model%experts%part)) allocate (model%experts%part(3, hp%n_layers))
        call load_weight_3d_shards(shards, streams, prefix // "ffn_gate_exps.weight", hp%n_embd, &
                                   hp%n_ff_exp, hp%n_experts, layer%wgate_exps, status, model%experts%part(1, l))
        if (ft_is_ok(status)) &
          call load_weight_3d_shards(shards, streams, prefix // "ffn_up_exps.weight", hp%n_embd, &
                                     hp%n_ff_exp, hp%n_experts, layer%wup_exps, status, model%experts%part(2, l))
        if (ft_is_ok(status)) &
          call load_weight_3d_shards(shards, streams, prefix // "ffn_down_exps.weight", hp%n_ff_exp, &
                                     hp%n_embd, hp%n_experts, layer%wdown_exps, status, model%experts%part(3, l))
      else
        call load_weight_3d_shards(shards, streams, prefix // "ffn_gate_exps.weight", hp%n_embd, &
                                   hp%n_ff_exp, hp%n_experts, layer%wgate_exps, status)
        if (ft_is_ok(status)) &
          call load_weight_3d_shards(shards, streams, prefix // "ffn_up_exps.weight", hp%n_embd, &
                                     hp%n_ff_exp, hp%n_experts, layer%wup_exps, status)
        if (ft_is_ok(status)) &
          call load_weight_3d_shards(shards, streams, prefix // "ffn_down_exps.weight", hp%n_ff_exp, &
                                     hp%n_embd, hp%n_experts, layer%wdown_exps, status)
      end if
    end associate
  end subroutine load_experts

  !> Sizes of the linear attention layers, from the state-space keys. A layer
  !> has full attention when its number, from one, is a multiple of the interval.
  !> Layers past the last one used predict later tokens and are left out, as the
  !> main pass of llama.cpp does.
  subroutine read_linear_attention(info, arch, hp, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: arch
    type(ft_hparams_t), intent(inout) :: hp
    type(ft_status_t), intent(out) :: status
    integer(int64) :: n, width
    logical :: found

    call ft_gguf_get_int64(info, arch // ".nextn_predict_layers", n, found)
    if (found) then
      if (n < 0_int64 .or. n >= int(hp%n_layers, int64)) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid nextn_predict_layers")
        return
      end if
      hp%n_layers = hp%n_layers - int(n)
    end if
    call read_required_pos_i64(info, arch // ".ssm.state_size", 4096_int64, n, status)
    if (.not. ft_is_ok(status)) return
    hp%delta%d = int(n)
    call read_required_pos_i64(info, arch // ".ssm.group_count", 4096_int64, n, status)
    if (.not. ft_is_ok(status)) return
    hp%delta%key_heads = int(n)
    call read_required_pos_i64(info, arch // ".ssm.time_step_rank", 4096_int64, n, status)
    if (.not. ft_is_ok(status)) return
    hp%delta%heads = int(n)
    call read_required_pos_i64(info, arch // ".ssm.conv_kernel", 64_int64, n, status)
    if (.not. ft_is_ok(status)) return
    hp%delta%kernel = int(n)
    call read_required_pos_i64(info, arch // ".ssm.inner_size", FT_MODEL_MAX_DIM, width, status)
    if (.not. ft_is_ok(status)) return
    n = int(hp%delta%d, int64) * int(hp%delta%heads, int64)
    if (n /= width .or. mod(hp%delta%heads, hp%delta%key_heads) /= 0 .or. &
        n + 2_int64 * int(hp%delta%d, int64) * int(hp%delta%key_heads, int64) > FT_MODEL_MAX_DIM) then
      status = ft_status_err(FT_ERR_FORMAT, "the linear attention sizes in the file do not fit together")
      return
    end if
    call ft_gguf_get_int64(info, arch // ".full_attention_interval", n, found)
    if (.not. found) n = 4_int64
    if (n < 1_int64 .or. n > int(hp%n_layers, int64)) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "the model needs at least one layer with full attention")
      return
    end if
    hp%n_recurrent = hp%n_layers - hp%n_layers / int(n)
  end subroutine read_linear_attention

  subroutine load_linear_attention(hp, shards, streams, prefix, layer, status)
    type(ft_hparams_t), intent(in) :: hp
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_stream_t), intent(inout) :: streams(:)
    character(len=*), intent(in) :: prefix
    type(ft_layer_t), intent(inout) :: layer
    type(ft_status_t), intent(out) :: status
    type(ft_weight_2d_t) :: conv
    integer :: values, channels, c, m, astat

    values = hp%delta%d * hp%delta%heads
    channels = 2 * hp%delta%d * hp%delta%key_heads + values
    call load_weight_2d_shards(shards, streams, prefix // "attn_qkv.weight", hp%n_embd, channels, layer%wqkv, status)
    if (ft_is_ok(status)) call load_weight_2d_shards(shards, streams, prefix // "attn_gate.weight", &
                                                     hp%n_embd, values, layer%wz, status)
    if (ft_is_ok(status)) call load_weight_2d_shards(shards, streams, prefix // "ssm_alpha.weight", &
                                                     hp%n_embd, hp%delta%heads, layer%walpha, status)
    if (ft_is_ok(status)) call load_weight_2d_shards(shards, streams, prefix // "ssm_beta.weight", &
                                                     hp%n_embd, hp%delta%heads, layer%wbeta, status)
    if (ft_is_ok(status)) call load_weight_2d_shards(shards, streams, prefix // "ssm_out.weight", &
                                                     values, hp%n_embd, layer%wo, status)
    if (ft_is_ok(status)) call load_f32_1d_shards(shards, streams, prefix // "ssm_a", hp%delta%heads, layer%delta_a, status)
    if (ft_is_ok(status)) call load_f32_1d_shards(shards, streams, prefix // "ssm_dt.bias", hp%delta%heads, &
                                                  layer%delta_dt, status)
    if (ft_is_ok(status)) call load_f32_1d_shards(shards, streams, prefix // "ssm_norm.weight", hp%delta%d, &
                                                  layer%delta_norm, status)
    if (ft_is_ok(status)) call load_weight_2d_shards(shards, streams, prefix // "ssm_conv1d.weight", &
                                                     hp%delta%kernel, channels, conv, status)
    if (.not. ft_is_ok(status)) return
    if (conv%ggml_type /= GGML_TYPE_F32) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "ssm_conv1d.weight must hold 32-bit floats")
      return
    end if
    ! A positive exponent would make the state grow without limit.
    if (.not. (all(ieee_is_finite(layer%delta_a)) .and. all(ieee_is_finite(layer%delta_dt)) .and. &
               all(layer%delta_a <= 0.0_real32))) then
      status = ft_status_err(FT_ERR_FORMAT, "ssm_a must be finite and not positive, and ssm_dt.bias finite")
      return
    end if
    ! Channels first, so that the convolution works on whole vectors.
    allocate (layer%conv(channels, hp%delta%kernel), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the convolution weights")
      return
    end if
    do m = 1, hp%delta%kernel
      do c = 1, channels
        layer%conv(c, m) = conv%f32(m, c)
      end do
    end do
  end subroutine load_linear_attention

  !> Refuse a file with a tensor this engine would leave out. Skipping one gives
  !> wrong answers with no sign of it.
  subroutine check_tensor_names(shards, hp, n_file_layers, status)
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_hparams_t), intent(in) :: hp
    integer, intent(in) :: n_file_layers
    type(ft_status_t), intent(out) :: status
    integer :: s, i

    status = ft_status_ok()
    do s = 1, size(shards)
      if (.not. allocated(shards(s)%tensors)) cycle
      do i = 1, size(shards(s)%tensors)
        if (known_tensor(shards(s)%tensors(i)%name, hp%arch, hp%n_layers, n_file_layers, hp%n_experts > 0)) cycle
        status = ft_status_err(FT_ERR_UNSUPPORTED, "the model needs a tensor this engine does not use: " // &
                               ft_display_text(shards(s)%tensors(i)%name, .true.))
        return
      end do
    end do
  end subroutine check_tensor_names

  !> N of a tensor named blk.N.something, or -1.
  pure integer function layer_number(name) result(layer)
    character(len=*), intent(in) :: name
    integer :: dot, ios

    layer = -1
    if (len(name) < 7) return
    if (name(1:4) /= "blk.") return
    dot = index(name(5:), ".")
    if (dot < 2 .or. dot > 6) return
    if (verify(name(5:3 + dot), "0123456789") /= 0) return
    if (name(5:5) == "0" .and. dot > 2) return
    read (name(5:3 + dot), *, iostat=ios) layer
    if (ios /= 0) layer = -1
  end function layer_number

  pure logical function known_tensor(name, arch, n_layers, n_file_layers, experts) result(known)
    character(len=*), intent(in) :: name, arch
    integer, intent(in) :: n_layers, n_file_layers
    logical, intent(in) :: experts
    integer :: dot, layer

    select case (name)
    case ("token_embd.weight", "output_norm.weight", "output.weight", "rope_freqs.weight")
      known = .true.
      return
    end select
    known = .false.
    layer = layer_number(name)
    if (layer < 0 .or. layer >= n_file_layers) return
    dot = index(name(5:), ".")
    if (layer >= n_layers) then
      known = .true. ! a whole layer that the main pass does not run
      return
    end if
    if (arch == "qwen35" .or. arch == "qwen35moe") then
      select case (name(5 + dot:))
      case ("attn_norm.weight", "post_attention_norm.weight", &
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", &
            "attn_q_norm.weight", "attn_k_norm.weight", &
            "attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", &
            "ssm_alpha.weight", "ssm_beta.weight", "ssm_norm.weight", "ssm_out.weight")
        known = .true.
      case ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
        known = arch == "qwen35"
      case ("ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", &
            "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")
        known = arch == "qwen35moe" .and. experts
      end select
      return
    end if
    select case (name(5 + dot:))
    case ("attn_post_norm.weight", "ffn_post_norm.weight")
      known = arch == "olmo2"
    case ("ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
      known = experts
    case ("attn_norm.weight", "post_attention_norm.weight", &
          "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", &
          "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias", &
          "attn_q_norm.weight", "attn_k_norm.weight", &
          "ffn_norm.weight", "post_ffw_norm.weight", &
          "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", &
          "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias")
      known = .true.
    end select
  end function known_tensor

  !> Sizes the cache needs, and what each file looked like when it was loaded.
  subroutine finish_expert_store(model, shards, streams, status)
    type(ft_model_t), intent(inout) :: model
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_stream_t), intent(inout) :: streams(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: triple
    integer :: l, k, s

    if (.not. allocated(model%experts%part)) then
      status = ft_status_err(FT_ERR_FORMAT, "the model names experts but no layer uses them")
      return
    end if
    associate (store => model%experts)
      store%n_experts = model%hp%n_experts
      store%n_used = model%hp%n_experts_used
      store%total_bytes = model%expert_bytes
      do l = 1, size(store%part, 2)
        triple = 0_int64
        do k = 1, 3
          triple = triple + store%part(k, l)%slice
          if (store%part(k, l)%ggml_type == GGML_TYPE_F32) &
            store%copy_bytes = max(store%copy_bytes, store%part(k, l)%slice)
        end do
        store%largest = max(store%largest, triple)
      end do
      allocate (store%file(size(shards)))
      do s = 1, size(shards)
        call ft_expert_store_file(store%file(s), shards(s)%path, shards(s)%file_size, &
                                  shards(s)%data_offset, streams(s), status)
        if (.not. ft_is_ok(status)) return
      end do
    end associate
  end subroutine finish_expert_store

  !> Wave 3 compatibility alias for ft_model_load.
  subroutine ft_model_load_f32(path, model, status)
    character(len=*), intent(in) :: path
    type(ft_model_t), intent(out) :: model
    type(ft_status_t), intent(out) :: status

    call ft_model_load(path, model, status)
  end subroutine ft_model_load_f32

  subroutine free_weight_2d(w)
    type(ft_weight_2d_t), intent(inout) :: w

    w%ggml_type = -1_int32
    w%n_in = 0
    w%n_out = 0
    if (allocated(w%f32)) deallocate (w%f32)
    if (allocated(w%raw)) deallocate (w%raw)
    if (allocated(w%lora_a)) deallocate (w%lora_a)
    if (allocated(w%lora_b)) deallocate (w%lora_b)
    w%lora_scale = 0.0_real32
    if (allocated(w%embd_a)) deallocate (w%embd_a)
    if (allocated(w%embd_b)) deallocate (w%embd_b)
    w%embd_scale = 0.0_real32
  end subroutine free_weight_2d

  subroutine ft_model_free(model)
    type(ft_model_t), intent(inout) :: model
    integer :: l, e

    model%loaded = .false.
    model%hp = ft_hparams_t()
    model%weight_bytes = 0_int64
    model%load_copy_bytes = 0_int64
    model%expert_bytes = 0_int64
    call ft_expert_store_reset(model%experts)
    model%has_lora = .false.
    model%lora_sha256 = ""
    model%lora_scale = 0.0_real32
    model%lora_bytes = 0_int64
    model%lora_tensors = 0
    call ft_tokenizer_free(model%tok)
    call free_weight_2d(model%token_embd)
    if (allocated(model%output_norm)) deallocate (model%output_norm)
    if (allocated(model%rope_freqs)) deallocate (model%rope_freqs)
    call free_weight_2d(model%output_weight)
    if (allocated(model%layers)) then
      do l = 1, size(model%layers)
        if (allocated(model%layers(l)%attn_norm)) deallocate (model%layers(l)%attn_norm)
        if (allocated(model%layers(l)%attn_post_norm)) deallocate (model%layers(l)%attn_post_norm)
        if (allocated(model%layers(l)%attn_q_norm)) deallocate (model%layers(l)%attn_q_norm)
        if (allocated(model%layers(l)%attn_k_norm)) deallocate (model%layers(l)%attn_k_norm)
        call free_weight_2d(model%layers(l)%wq)
        call free_weight_2d(model%layers(l)%wk)
        call free_weight_2d(model%layers(l)%wv)
        call free_weight_2d(model%layers(l)%wo)
        if (allocated(model%layers(l)%bq)) deallocate (model%layers(l)%bq)
        if (allocated(model%layers(l)%bk)) deallocate (model%layers(l)%bk)
        if (allocated(model%layers(l)%bv)) deallocate (model%layers(l)%bv)
        if (allocated(model%layers(l)%bo)) deallocate (model%layers(l)%bo)
        if (allocated(model%layers(l)%ffn_norm)) deallocate (model%layers(l)%ffn_norm)
        if (allocated(model%layers(l)%ffn_post_norm)) deallocate (model%layers(l)%ffn_post_norm)
        call free_weight_2d(model%layers(l)%wgate)
        call free_weight_2d(model%layers(l)%wup)
        call free_weight_2d(model%layers(l)%wdown)
        call free_weight_2d(model%layers(l)%wmoe_gate)
        call free_weight_2d(model%layers(l)%wmoe_shexp_gate)
        call free_weight_2d(model%layers(l)%wgate_shexp)
        call free_weight_2d(model%layers(l)%wup_shexp)
        call free_weight_2d(model%layers(l)%wdown_shexp)
        if (allocated(model%layers(l)%wgate_exps)) then
          do e = 1, size(model%layers(l)%wgate_exps)
            call free_weight_2d(model%layers(l)%wgate_exps(e))
          end do
          deallocate (model%layers(l)%wgate_exps)
        end if
        if (allocated(model%layers(l)%wup_exps)) then
          do e = 1, size(model%layers(l)%wup_exps)
            call free_weight_2d(model%layers(l)%wup_exps(e))
          end do
          deallocate (model%layers(l)%wup_exps)
        end if
        if (allocated(model%layers(l)%wdown_exps)) then
          do e = 1, size(model%layers(l)%wdown_exps)
            call free_weight_2d(model%layers(l)%wdown_exps(e))
          end do
          deallocate (model%layers(l)%wdown_exps)
        end if
        model%layers(l)%is_moe = .false.
        model%layers(l)%has_shared_exp = .false.
        if (allocated(model%layers(l)%bgate)) deallocate (model%layers(l)%bgate)
        if (allocated(model%layers(l)%bup)) deallocate (model%layers(l)%bup)
        if (allocated(model%layers(l)%bdown)) deallocate (model%layers(l)%bdown)
      end do
      deallocate (model%layers)
    end if
  end subroutine ft_model_free

  !> Sum tensor payloads and find the largest temporary the loader holds beside
  !> its destination. Only F32 matrices are decoded through a second buffer.
  !> Layers past n_layers are in the file but never loaded.
  subroutine tensor_totals(shards, n_layers, total, largest_copy, experts)
    type(ft_gguf_info_t), intent(in) :: shards(:)
    integer, intent(in) :: n_layers
    integer(int64), intent(out) :: total, largest_copy, experts
    integer(int64) :: i, copy
    integer :: s

    total = 0_int64
    experts = 0_int64
    largest_copy = 0_int64
    do s = 1, size(shards)
      do i = 1_int64, shards(s)%tensor_count
        associate (t => shards(s)%tensors(i))
          if (layer_number(t%name) >= n_layers) cycle
          total = total + t%n_bytes
          if (index(t%name, "_exps.") > 0) experts = experts + t%n_bytes
          if (t%ggml_type /= GGML_TYPE_F32 .or. t%n_dims < 2_int32) cycle
          copy = t%n_bytes / t%dims(3)
          largest_copy = max(largest_copy, copy)
        end associate
      end do
    end do
  end subroutine tensor_totals

  !> Exact array payload of ft_workspace_init for this shape, or -1 when a
  !> dimension is invalid or beyond the loader's own caps.
  !> Set up a cache of the right shape for the model.
  subroutine ft_model_cache_init(model, cache, n_ctx, status, kv_type)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(out) :: cache
    integer, intent(in) :: n_ctx
    type(ft_status_t), intent(out) :: status
    integer(int32), intent(in), optional :: kv_type

    call ft_kv_cache_init(cache, model%hp%n_layers - model%hp%n_recurrent, model%hp%n_kv_heads, model%hp%d_head, &
                          n_ctx, status, kv_type)
    if (.not. ft_is_ok(status) .or. model%hp%n_recurrent == 0) return
    call ft_kv_cache_add_recurrent(cache, model%hp%n_recurrent, model%hp%delta, status)
  end subroutine ft_model_cache_init

  !> Bytes ft_model_cache_init allocates.
  pure integer(int64) function ft_model_cache_bytes(hp, n_ctx, kv_type) result(nbytes)
    type(ft_hparams_t), intent(in) :: hp
    integer, intent(in) :: n_ctx
    integer(int32), intent(in) :: kv_type
    type(ft_kv_cache_t) :: shape

    shape%kv_type = kv_type
    shape%n_layers = hp%n_layers - hp%n_recurrent
    shape%n_kv_heads = hp%n_kv_heads
    shape%d_h = hp%d_head
    shape%n_ctx = n_ctx
    nbytes = ft_kv_cache_bytes(shape)
    if (hp%n_recurrent > 0) nbytes = nbytes + ft_recurrent_bytes(hp%n_recurrent, hp%delta)
  end function ft_model_cache_bytes

  pure integer(int64) function ft_workspace_bytes(hp, n_ctx) result(nbytes)
    type(ft_hparams_t), intent(in) :: hp
    integer, intent(in) :: n_ctx
    integer(int64) :: q, kv, d, f, n8, nk, e, k, widest

    nbytes = -1_int64
    if (hp%n_embd <= 0 .or. hp%n_ff <= 0 .or. hp%n_vocab <= 0 .or. n_ctx <= 0 .or. &
        hp%n_heads <= 0 .or. hp%n_kv_heads <= 0 .or. hp%d_head <= 0 .or. hp%n_rot <= 0) return
    q = int(hp%n_heads, int64) * int(hp%d_head, int64)
    kv = int(hp%n_kv_heads, int64) * int(hp%d_head, int64)
    d = int(hp%n_embd, int64)
    f = int(max(hp%n_ff, max(hp%n_ff_exp, hp%n_ff_shexp)), int64)
    if (max(q, kv, d, f) > FT_MODEL_MAX_DIM .or. int(n_ctx, int64) > FT_MODEL_MAX_CTX) return
    widest = max(d, f, q)
    if (hp%n_recurrent > 0) widest = max(widest, int(hp%delta%d, int64) * int(hp%delta%heads, int64))
    n8 = (widest + FT_QK8_0 - 1) / FT_QK8_0
    nk = (widest + FT_QK_K - 1) / FT_QK_K
    e = int(max(1, hp%n_experts), int64)
    k = int(max(1, hp%n_experts_used), int64)
    ! Two activation buffer sets (decode and MoE input), then real32 vectors,
    ! attention score pairs, and the selected-expert lists.
    nbytes = 2_int64 * (n8 * (4_int64 + FT_QK8_0) + nk * (4_int64 + FT_QK_K + 64_int64))
    nbytes = nbytes + 4_int64 * (4_int64 * d + 2_int64 * q + 2_int64 * kv + 3_int64 * f + &
                                 int(hp%n_vocab, int64) + 2_int64 * int(hp%n_rot / 2, int64))
    nbytes = nbytes + 8_int64 * int(n_ctx, int64) * (1_int64 + int(hp%n_heads, int64))
    nbytes = nbytes + 12_int64 * e + 8_int64 * k
    if (hp%gated_attention) nbytes = nbytes + 8_int64 * q
    if (hp%n_recurrent > 0) nbytes = nbytes + ft_delta_work_bytes(hp%delta, 1)
  end function ft_workspace_bytes

  !> A workspace that is already set up is freed first, which closes the file of
  !> its expert cache.
  subroutine ft_workspace_init(ws, hp, status, max_ctx)
    type(ft_workspace_t), intent(inout) :: ws
    type(ft_hparams_t), intent(in) :: hp
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: max_ctx
    integer :: q_dim, q_out, kv_dim, n_pairs, max_in, max_q8_blocks, max_qk_blocks, ctx_len
    integer :: n_ff, n_exp, n_sel, astat
    integer(int64) :: ws_bytes

    call ft_workspace_free(ws)
    if (hp%n_embd <= 0 .or. hp%n_ff <= 0 .or. hp%n_vocab <= 0 .or. &
        hp%n_ctx <= 0 .or. hp%n_heads <= 0 .or. hp%n_kv_heads <= 0 .or. &
        hp%d_head <= 0 .or. hp%n_rot <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid model hyperparameters for workspace")
      return
    end if

    ctx_len = hp%n_ctx
    if (present(max_ctx)) then
      if (max_ctx <= 0 .or. max_ctx > hp%n_ctx) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "max_ctx must be in 1..model context_length")
        return
      end if
      ctx_len = max_ctx
    end if
    ws_bytes = ft_workspace_bytes(hp, ctx_len)
    if (ws_bytes < 0_int64 .or. ws_bytes > FT_WORKSPACE_MAX_BYTES) then
      status = ft_status_err(FT_ERR_LIMIT, "workspace shape exceeds safety limit")
      return
    end if

    q_dim   = hp%n_heads * hp%d_head
    kv_dim  = hp%n_kv_heads * hp%d_head
    n_pairs = hp%n_rot / 2
    q_out   = q_dim
    if (hp%gated_attention) q_out = 2 * q_dim
    max_in  = max(hp%n_embd, max(max(hp%n_ff, max(hp%n_ff_exp, hp%n_ff_shexp)), q_dim))
    if (hp%n_recurrent > 0) max_in = max(max_in, hp%delta%d * hp%delta%heads)
    max_q8_blocks = max(1, (max_in + FT_QK8_0 - 1) / FT_QK8_0)
    max_qk_blocks = max(1, (max_in + FT_QK_K - 1) / FT_QK_K)

    n_ff = max(hp%n_ff, max(hp%n_ff_exp, hp%n_ff_shexp))
    n_exp = max(1, hp%n_experts)
    n_sel = max(1, hp%n_experts_used)
    allocate (ws%x(hp%n_embd), ws%xb(hp%n_embd), ws%xb2(hp%n_embd), &
              ws%q(q_out), ws%k(kv_dim), ws%v(kv_dim), ws%att_out(q_dim), &
              ws%hb(n_ff), ws%hb2(n_ff), ws%hb_out(n_ff), ws%logits(hp%n_vocab), &
              ws%rope_cs(n_pairs), ws%rope_sn(n_pairs), &
              ws%att_scores(ctx_len), ws%att_probs(ctx_len), &
              ws%att_scores_2d(ctx_len, hp%n_heads), ws%att_probs_2d(ctx_len, hp%n_heads), &
              ws%act_q8_scales(max_q8_blocks), ws%act_q8_vals(max_q8_blocks * FT_QK8_0), &
              ws%act_qk_scales(max_qk_blocks), ws%act_qk_vals(max_qk_blocks * FT_QK_K), &
              ws%act_qk_bsums(max_qk_blocks * 16), stat=astat)
    if (astat == 0) allocate (ws%moe_logits(n_exp), ws%moe_probs(n_exp), ws%moe_out(hp%n_embd), &
              ws%moe_sel(n_sel), ws%moe_sel_w(n_sel), ws%moe_picked(n_exp), &
              ws%moe_x_q8_sc(max_q8_blocks), ws%moe_x_q8_q(max_q8_blocks * FT_QK8_0), &
              ws%moe_x_qk_sc(max_qk_blocks), ws%moe_x_qk_q(max_qk_blocks * FT_QK_K), &
              ws%moe_x_qk_bs(max_qk_blocks * 16), stat=astat)
    if (astat == 0 .and. hp%gated_attention) allocate (ws%gate(q_dim), stat=astat)
    if (astat /= 0) then
      call ft_workspace_free(ws)
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the inference workspace")
      return
    end if
    if (hp%n_recurrent > 0) then
      call ft_delta_work_init(ws%delta, hp%delta, 1, status)
      if (.not. ft_is_ok(status)) then
        call ft_workspace_free(ws)
        return
      end if
    end if

    ws%n_embd  = hp%n_embd
    ws%n_ff    = hp%n_ff
    ws%n_vocab = hp%n_vocab
    ws%n_ctx   = ctx_len
    ws%q_dim   = q_dim
    ws%kv_dim  = kv_dim
    ws%n_rot   = hp%n_rot
    ws%initialized = .true.
    status = ft_status_ok()
  end subroutine ft_workspace_init

  subroutine ft_workspace_free(ws)
    type(ft_workspace_t), intent(inout) :: ws

    ws%initialized = .false.
    call ft_expert_cache_free(ws%experts)
    if (allocated(ws%x)) deallocate (ws%x)
    if (allocated(ws%xb)) deallocate (ws%xb)
    if (allocated(ws%xb2)) deallocate (ws%xb2)
    if (allocated(ws%q)) deallocate (ws%q)
    if (allocated(ws%k)) deallocate (ws%k)
    if (allocated(ws%v)) deallocate (ws%v)
    if (allocated(ws%gate)) deallocate (ws%gate)
    if (allocated(ws%att_out)) deallocate (ws%att_out)
    ws%delta = ft_delta_work_t()
    if (allocated(ws%token_table)) deallocate (ws%token_table)
    if (allocated(ws%hb)) deallocate (ws%hb)
    if (allocated(ws%hb2)) deallocate (ws%hb2)
    if (allocated(ws%hb_out)) deallocate (ws%hb_out)
    if (allocated(ws%logits)) deallocate (ws%logits)
    if (allocated(ws%rope_cs)) deallocate (ws%rope_cs)
    if (allocated(ws%rope_sn)) deallocate (ws%rope_sn)
    if (allocated(ws%att_scores)) deallocate (ws%att_scores)
    if (allocated(ws%att_probs)) deallocate (ws%att_probs)
    if (allocated(ws%att_scores_2d)) deallocate (ws%att_scores_2d)
    if (allocated(ws%att_probs_2d)) deallocate (ws%att_probs_2d)
    if (allocated(ws%act_q8_scales)) deallocate (ws%act_q8_scales)
    if (allocated(ws%act_q8_vals)) deallocate (ws%act_q8_vals)
    if (allocated(ws%act_qk_scales)) deallocate (ws%act_qk_scales)
    if (allocated(ws%act_qk_vals)) deallocate (ws%act_qk_vals)
    if (allocated(ws%act_qk_bsums)) deallocate (ws%act_qk_bsums)
    if (allocated(ws%moe_logits)) deallocate (ws%moe_logits)
    if (allocated(ws%moe_probs)) deallocate (ws%moe_probs)
    if (allocated(ws%moe_out)) deallocate (ws%moe_out)
    if (allocated(ws%moe_sel)) deallocate (ws%moe_sel)
    if (allocated(ws%moe_sel_w)) deallocate (ws%moe_sel_w)
    if (allocated(ws%moe_picked)) deallocate (ws%moe_picked)
    if (allocated(ws%moe_x_q8_sc)) deallocate (ws%moe_x_q8_sc)
    if (allocated(ws%moe_x_q8_q)) deallocate (ws%moe_x_q8_q)
    if (allocated(ws%moe_x_qk_sc)) deallocate (ws%moe_x_qk_sc)
    if (allocated(ws%moe_x_qk_q)) deallocate (ws%moe_x_qk_q)
    if (allocated(ws%moe_x_qk_bs)) deallocate (ws%moe_x_qk_bs)
  end subroutine ft_workspace_free

  subroutine read_required_pos_i64(info, key, max_val, val, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    integer(int64), intent(in) :: max_val
    integer(int64), intent(out) :: val
    type(ft_status_t), intent(out) :: status
    logical :: found

    call ft_gguf_get_int64(info, key, val, found)
    if (.not. found) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required metadata key: " // key)
      return
    end if
    if (val <= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "metadata key must be positive: " // key)
      return
    end if
    if (val > max_val) then
      status = ft_status_err(FT_ERR_LIMIT, "metadata key exceeds safety limit: " // key)
      return
    end if
    status = ft_status_ok()
  end subroutine read_required_pos_i64

  subroutine close_streams(streams)
    type(ft_stream_t), allocatable, intent(inout) :: streams(:)
    integer :: i

    if (allocated(streams)) then
      do i = 1, size(streams)
        call ft_stream_close(streams(i))
      end do
      deallocate (streams)
    end if
  end subroutine close_streams

  subroutine free_shards(shards)
    type(ft_gguf_info_t), allocatable, intent(inout) :: shards(:)
    integer :: i

    if (allocated(shards)) then
      do i = 1, size(shards)
        call ft_gguf_free(shards(i))
      end do
      deallocate (shards)
    end if
  end subroutine free_shards

  subroutine find_tensor_in_shards(shards, name, shard_idx, tidx)
    type(ft_gguf_info_t), intent(in) :: shards(:)
    character(len=*), intent(in) :: name
    integer(int64), intent(out) :: shard_idx, tidx
    integer :: s

    shard_idx = 0_int64
    tidx = 0_int64
    do s = 1, size(shards)
      tidx = ft_gguf_find_tensor(shards(s), name)
      if (tidx > 0_int64) then
        shard_idx = int(s, int64)
        return
      end if
    end do
  end subroutine find_tensor_in_shards

  subroutine load_f32_1d_shards(shards, streams, name, n0, vec, status)
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_stream_t), intent(inout) :: streams(:)
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0
    real(real32), allocatable, intent(out) :: vec(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: s_idx, tidx

    call find_tensor_in_shards(shards, name, s_idx, tidx)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required tensor: " // name)
      return
    end if
    call load_f32_1d(shards(s_idx), streams(s_idx), name, n0, vec, status)
  end subroutine load_f32_1d_shards

  subroutine load_optional_f32_1d_shards(shards, streams, name, n0, vec, status)
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_stream_t), intent(inout) :: streams(:)
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0
    real(real32), allocatable, intent(out) :: vec(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: s_idx, tidx

    call find_tensor_in_shards(shards, name, s_idx, tidx)
    if (tidx == 0_int64) then
      status = ft_status_ok()
      return
    end if
    call load_f32_1d(shards(s_idx), streams(s_idx), name, n0, vec, status)
  end subroutine load_optional_f32_1d_shards

  subroutine load_weight_2d_shards(shards, streams, name, n0, n1, w, status)
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_stream_t), intent(inout) :: streams(:)
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1
    type(ft_weight_2d_t), intent(out) :: w
    type(ft_status_t), intent(out) :: status
    integer(int64) :: s_idx, tidx

    call find_tensor_in_shards(shards, name, s_idx, tidx)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required tensor: " // name)
      return
    end if
    call load_weight_2d(shards(s_idx), streams(s_idx), name, n0, n1, w, status)
  end subroutine load_weight_2d_shards

  !> With part present, record where the experts are and read none of them.
  subroutine load_weight_3d_shards(shards, streams, name, n0, n1, n_exp, w_exps, status, part)
    type(ft_gguf_info_t), intent(in) :: shards(:)
    type(ft_stream_t), intent(inout) :: streams(:)
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1, n_exp
    type(ft_weight_2d_t), allocatable, intent(out) :: w_exps(:)
    type(ft_status_t), intent(out) :: status
    type(ft_expert_part_t), intent(out), optional :: part
    integer(int64) :: s_idx, tidx

    call find_tensor_in_shards(shards, name, s_idx, tidx)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required 3D MoE tensor: " // name)
      return
    end if
    call load_weight_3d(shards(s_idx), streams(s_idx), name, n0, n1, n_exp, w_exps, status, part)
    if (present(part)) part%file = int(s_idx)
  end subroutine load_weight_3d_shards

  subroutine load_f32_1d(info, stream, name, n0, vec, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0
    real(real32), allocatable, intent(out) :: vec(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: tidx

    tidx = ft_gguf_find_tensor(info, name)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required tensor: " // name)
      return
    end if
    if (info%tensors(tidx)%ggml_type /= GGML_TYPE_F32) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "1D norm tensor must be F32: " // name)
      return
    end if
    if (any(info%tensors(tidx)%dims /= [int(n0, int64), 1_int64, 1_int64, 1_int64])) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected 1D shape for tensor: " // name)
      return
    end if
    call ft_gguf_read_tensor_f32_stream(info, stream, tidx, vec, status)
  end subroutine load_f32_1d

  subroutine load_weight_2d(info, stream, name, n0, n1, w, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1
    type(ft_weight_2d_t), intent(out) :: w
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: flat(:)
    integer(int64) :: tidx, base, exp_bytes, blk_bytes
    integer(int32) :: gtype
    integer :: i, j, astat

    tidx = ft_gguf_find_tensor(info, name)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required tensor: " // name)
      return
    end if
    ! Some converters write trailing dimensions of 1, such as [n0, n1, 1, 1].
    if (any(info%tensors(tidx)%dims /= [int(n0, int64), int(n1, int64), 1_int64, 1_int64])) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected 2D shape for tensor: " // name)
      return
    end if

    gtype = info%tensors(tidx)%ggml_type
    w%ggml_type = gtype
    w%n_in = n0
    w%n_out = n1
    w%is_le = info%is_little_endian

    select case (gtype)
    case (GGML_TYPE_F32)
      call ft_gguf_read_tensor_f32_stream(info, stream, tidx, flat, status)
      if (.not. ft_is_ok(status)) return
      allocate (w%f32(n0, n1), stat=astat)
      if (astat /= 0) then
        status = ft_status_err(FT_ERR_LIMIT, "not enough memory for tensor: " // name)
        return
      end if
      do j = 1, n1
        base = int(j - 1, int64) * int(n0, int64)
        do i = 1, n0
          w%f32(i, j) = flat(base + int(i, int64))
        end do
      end do
      deallocate (flat)
      status = ft_status_ok()
    case (GGML_TYPE_F16, GGML_TYPE_BF16)
      exp_bytes = 2_int64 * int(n0, int64) * int(n1, int64)
      if (info%tensors(tidx)%n_bytes /= exp_bytes) then
        status = ft_status_err(FT_ERR_FORMAT, "unexpected byte size for 16-bit weight tensor: " // name)
        return
      end if
      call ft_gguf_read_tensor_bytes_stream(info, stream, tidx, w%raw, status)
    case (GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1)
      if (mod(n0, FT_QK8_0) /= 0) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "quantized tensor inner dim is not a multiple of 32: " // name)
        return
      end if
      select case (gtype)
      case (GGML_TYPE_Q8_0)
        blk_bytes = int(FT_Q8_0_BYTES, int64)
      case (GGML_TYPE_Q5_0)
        blk_bytes = int(FT_Q5_0_BYTES, int64)
      case (GGML_TYPE_IQ4_NL)
        blk_bytes = int(FT_IQ4_NL_BYTES, int64)
      case (GGML_TYPE_Q5_1)
        blk_bytes = int(FT_Q5_1_BYTES, int64)
      case default
        blk_bytes = int(FT_Q4_0_BYTES, int64)
      end select
      exp_bytes = int(n0 / FT_QK5_0, int64) * blk_bytes * int(n1, int64)
      if (info%tensors(tidx)%n_bytes /= exp_bytes) then
        status = ft_status_err(FT_ERR_FORMAT, "unexpected byte size for quantized tensor: " // name)
        return
      end if
      call ft_gguf_read_tensor_bytes_stream(info, stream, tidx, w%raw, status)
    case (GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS)
      if (mod(n0, FT_QK_K) /= 0) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "K-quant tensor inner dim is not a multiple of 256: " // name)
        return
      end if
      select case (gtype)
      case (GGML_TYPE_Q4_K)
        blk_bytes = int(FT_Q4_K_BYTES, int64)
      case (GGML_TYPE_Q5_K)
        blk_bytes = int(FT_Q5_K_BYTES, int64)
      case (GGML_TYPE_Q3_K)
        blk_bytes = int(FT_Q3_K_BYTES, int64)
      case (GGML_TYPE_IQ4_XS)
        blk_bytes = int(FT_IQ4_XS_BYTES, int64)
      case default
        blk_bytes = int(FT_Q6_K_BYTES, int64)
      end select
      exp_bytes = int(n0 / FT_QK_K, int64) * blk_bytes * int(n1, int64)
      if (info%tensors(tidx)%n_bytes /= exp_bytes) then
        status = ft_status_err(FT_ERR_FORMAT, "unexpected byte size for K-quant tensor: " // name)
        return
      end if
      call ft_gguf_read_tensor_bytes_stream(info, stream, tidx, w%raw, status)
    case default
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "unsupported weight type " // ft_ggml_type_name(gtype) // " for tensor: " // name)
    end select
  end subroutine load_weight_2d

  !> Load a 3D stacked MoE expert tensor [n0, n1, n_exp] directly slice-by-slice
  !> via the persistent shard stream with zero extra peak RAM copy.
  subroutine load_weight_3d(info, stream, name, n0, n1, n_exp, w_exps, status, part)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1, n_exp
    type(ft_weight_2d_t), allocatable, intent(out) :: w_exps(:)
    type(ft_status_t), intent(out) :: status
    type(ft_expert_part_t), intent(out), optional :: part
    integer(int64) :: tidx, slice_bytes, blk_bytes, rel_off, elem_off
    integer(int32) :: gtype
    integer(int8), allocatable :: raw_slice(:)
    integer :: e, i, j, astat

    tidx = ft_gguf_find_tensor(info, name)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required 3D MoE tensor: " // name)
      return
    end if
    if (any(info%tensors(tidx)%dims /= [int(n0, int64), int(n1, int64), int(n_exp, int64), 1_int64])) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected 3D shape for MoE tensor: " // name)
      return
    end if

    gtype = info%tensors(tidx)%ggml_type
    select case (gtype)
    case (GGML_TYPE_F32)
      slice_bytes = 4_int64 * int(n0, int64) * int(n1, int64)
    case (GGML_TYPE_F16, GGML_TYPE_BF16)
      slice_bytes = 2_int64 * int(n0, int64) * int(n1, int64)
    case (GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1)
      if (mod(n0, FT_QK8_0) /= 0) then
        status = ft_status_err(FT_ERR_FORMAT, "MoE quantized tensor inner dim not multiple of 32: " // name)
        return
      end if
      select case (gtype)
      case (GGML_TYPE_Q8_0)
        blk_bytes = int(FT_Q8_0_BYTES, int64)
      case (GGML_TYPE_Q5_0)
        blk_bytes = int(FT_Q5_0_BYTES, int64)
      case (GGML_TYPE_IQ4_NL)
        blk_bytes = int(FT_IQ4_NL_BYTES, int64)
      case (GGML_TYPE_Q5_1)
        blk_bytes = int(FT_Q5_1_BYTES, int64)
      case default
        blk_bytes = int(FT_Q4_0_BYTES, int64)
      end select
      slice_bytes = int(n0 / FT_QK5_0, int64) * blk_bytes * int(n1, int64)
    case (GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS)
      if (mod(n0, FT_QK_K) /= 0) then
        status = ft_status_err(FT_ERR_FORMAT, "MoE K-quant tensor inner dim not multiple of 256: " // name)
        return
      end if
      select case (gtype)
      case (GGML_TYPE_Q4_K)
        blk_bytes = int(FT_Q4_K_BYTES, int64)
      case (GGML_TYPE_Q5_K)
        blk_bytes = int(FT_Q5_K_BYTES, int64)
      case (GGML_TYPE_Q3_K)
        blk_bytes = int(FT_Q3_K_BYTES, int64)
      case (GGML_TYPE_IQ4_XS)
        blk_bytes = int(FT_IQ4_XS_BYTES, int64)
      case default
        blk_bytes = int(FT_Q6_K_BYTES, int64)
      end select
      slice_bytes = int(n0 / FT_QK_K, int64) * blk_bytes * int(n1, int64)
    case default
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "unsupported MoE weight type " // ft_ggml_type_name(gtype) // " for tensor: " // name)
      return
    end select

    if (info%tensors(tidx)%n_bytes /= slice_bytes * int(n_exp, int64)) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected byte size for 3D MoE tensor: " // name)
      return
    end if

    if (present(part)) then
      ! Every later read stays inside the extent checked here.
      if (info%tensors(tidx)%abs_offset < 0_int64 .or. &
          info%tensors(tidx)%n_bytes > info%file_size - info%tensors(tidx)%abs_offset) then
        status = ft_status_err(FT_ERR_FORMAT, "expert tensor lies outside the file: " // name)
        return
      end if
      part%first = info%tensors(tidx)%abs_offset
      part%slice = slice_bytes
      part%ggml_type = gtype
      part%n_in = n0
      part%n_out = n1
      part%is_le = info%is_little_endian
    end if
    allocate (w_exps(n_exp), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for MoE tensor: " // name)
      return
    end if
    do e = 1, n_exp
      w_exps(e)%ggml_type = gtype
      w_exps(e)%n_in = n0
      w_exps(e)%n_out = n1
      w_exps(e)%is_le = info%is_little_endian
      if (present(part)) cycle
      rel_off = int(e - 1, int64) * slice_bytes

      if (gtype == GGML_TYPE_F32) then
        call ft_gguf_read_tensor_range_stream(info, stream, tidx, rel_off, slice_bytes, raw_slice, status)
        if (.not. ft_is_ok(status)) return
        allocate (w_exps(e)%f32(n0, n1), stat=astat)
        if (astat /= 0) then
          status = ft_status_err(FT_ERR_LIMIT, "not enough memory for MoE tensor: " // name)
          return
        end if
        do j = 1, n1
          elem_off = int(j - 1, int64) * int(n0, int64)
          do i = 1, n0
            w_exps(e)%f32(i, j) = ft_decode_f32(raw_slice, 4_int64 * (elem_off + int(i - 1, int64)) + 1_int64, &
                                                info%is_little_endian)
          end do
        end do
        deallocate (raw_slice)
      else
        call ft_gguf_read_tensor_range_stream(info, stream, tidx, rel_off, slice_bytes, w_exps(e)%raw, status)
        if (.not. ft_is_ok(status)) return
      end if
    end do
    status = ft_status_ok()
  end subroutine load_weight_3d

end module ft_model
