!> Wave 3/4 Llama-architecture model representation (F32, Q8_0, and Q4_0 weights),
!> GGUF v3 loader, and zero-allocation pre-allocated decode workspace.
!> Weights stay in GGUF column-contiguous order W(n_in, n_out) with zero transpose;
!> quantized tensors stay packed as raw int8 byte slabs (K2).
module ft_model
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_INVALID_ARG, &
                       FT_ERR_LIMIT
  use ft_gguf, only: ft_gguf_info_t, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, &
                     GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, &
                     ft_ggml_type_name, ft_gguf_inspect, ft_gguf_free, &
                     ft_gguf_get_string, ft_gguf_get_int64, ft_gguf_get_real64, &
                     ft_gguf_find_tensor, ft_gguf_read_tensor_f32, &
                     ft_gguf_read_tensor_bytes
  use ft_f16, only: ft_f16_init_lut
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_load_gguf, ft_tokenizer_free
  implicit none
  private

  public :: ft_hparams_t, ft_weight_2d_t, ft_layer_t, ft_model_t, ft_workspace_t
  public :: ft_model_load, ft_model_load_f32, ft_model_free, &
            ft_workspace_init, ft_workspace_free

  integer(int64), parameter :: FT_MODEL_MAX_LAYERS = 1024_int64
  integer(int64), parameter :: FT_MODEL_MAX_DIM    = 1048576_int64
  integer(int64), parameter :: FT_MODEL_MAX_CTX    = 1048576_int64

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
    logical :: rope_is_neox = .false.
    logical :: tied_embeddings = .false.
  end type ft_hparams_t

  !> 2D weight matrix stored in GGUF column-contiguous order (n_in, n_out):
  !> F32 tensors occupy f32(n_in, n_out); Q8_0 and Q4_0 stay packed in raw(:).
  type :: ft_weight_2d_t
    integer(int32) :: ggml_type = -1_int32
    integer :: n_in = 0
    integer :: n_out = 0
    logical :: is_le = .true.
    real(real32), allocatable :: f32(:, :)
    integer(int8), allocatable :: raw(:)
  end type ft_weight_2d_t

  type :: ft_layer_t
    real(real32), allocatable :: attn_norm(:)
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
    type(ft_weight_2d_t) :: wgate
    type(ft_weight_2d_t) :: wup
    type(ft_weight_2d_t) :: wdown
    real(real32), allocatable :: bgate(:)
    real(real32), allocatable :: bup(:)
    real(real32), allocatable :: bdown(:)
  end type ft_layer_t

  type :: ft_model_t
    logical :: loaded = .false.
    type(ft_hparams_t) :: hp
    type(ft_tokenizer_t) :: tok
    type(ft_weight_2d_t) :: token_embd
    real(real32), allocatable :: output_norm(:)
    type(ft_weight_2d_t) :: output_weight
    type(ft_layer_t), allocatable :: layers(:)
  end type ft_model_t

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
  end type ft_workspace_t

contains

  !> Load a Llama-architecture model (F32, Q8_0, Q4_0, or mixed types) and its
  !> SentencePiece tokenizer from a GGUF v3 file.
  subroutine ft_model_load(path, model, status)
    character(len=*), intent(in) :: path
    type(ft_model_t), intent(out) :: model
    type(ft_status_t), intent(out) :: status
    type(ft_gguf_info_t) :: info
    character(len=:), allocatable :: arch, mname, prefix
    character(len=32) :: lnum
    integer(int64) :: v_ctx, v_embd, v_layers, v_ff, v_heads, v_kv, v_dhead, v_rot, idx_out
    real(real64) :: r_eps, r_base
    logical :: found
    integer :: l, q_dim, kv_dim

    call ft_f16_init_lut()
    call ft_gguf_inspect(path, info, status)
    if (.not. ft_is_ok(status)) return

    call ft_tokenizer_load_gguf(info, model%tok, status)
    if (.not. ft_is_ok(status)) then
      call ft_gguf_free(info)
      call ft_model_free(model)
      return
    end if

    call ft_gguf_get_string(info, "general.architecture", arch, found)
    if (.not. found .or. len(arch) == 0) then
      call ft_gguf_free(info)
      call ft_model_free(model)
      status = ft_status_err(FT_ERR_FORMAT, "missing general.architecture metadata")
      return
    end if
    if (arch /= "llama" .and. arch /= "qwen2" .and. arch /= "qwen3") then
      call ft_gguf_free(info)
      call ft_model_free(model)
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "loader supports llama, qwen2, and qwen3 architectures; got: " // arch)
      return
    end if

    model%hp%arch = arch
    model%hp%rope_is_neox = (arch == "qwen2" .or. arch == "qwen3")
    call ft_gguf_get_string(info, "general.name", mname, found)
    if (found) then
      model%hp%name = mname
    else
      model%hp%name = path
    end if

    call read_required_pos_i64(info, arch // ".context_length", FT_MODEL_MAX_CTX, v_ctx, status)
    if (.not. ft_is_ok(status)) goto 900
    call read_required_pos_i64(info, arch // ".embedding_length", FT_MODEL_MAX_DIM, v_embd, status)
    if (.not. ft_is_ok(status)) goto 900
    call read_required_pos_i64(info, arch // ".block_count", FT_MODEL_MAX_LAYERS, v_layers, status)
    if (.not. ft_is_ok(status)) goto 900
    call read_required_pos_i64(info, arch // ".feed_forward_length", FT_MODEL_MAX_DIM, v_ff, status)
    if (.not. ft_is_ok(status)) goto 900
    call read_required_pos_i64(info, arch // ".attention.head_count", v_embd, v_heads, status)
    if (.not. ft_is_ok(status)) goto 900

    call ft_gguf_get_int64(info, arch // ".attention.head_count_kv", v_kv, found)
    if (.not. found) v_kv = v_heads
    if (v_kv <= 0_int64 .or. v_kv > v_heads) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid attention.head_count_kv")
      goto 900
    end if
    if (mod(v_heads, v_kv) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "head_count not divisible by head_count_kv")
      goto 900
    end if

    call ft_gguf_get_int64(info, arch // ".attention.key_length", v_dhead, found)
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
    model%hp%n_ff       = int(v_ff)
    model%hp%n_heads    = int(v_heads)
    model%hp%n_kv_heads = int(v_kv)
    model%hp%d_head     = int(v_dhead)

    call ft_gguf_get_int64(info, arch // ".rope.dimension_count", v_rot, found)
    if (.not. found) v_rot = int(model%hp%d_head, int64)
    if (v_rot <= 0_int64 .or. v_rot > int(model%hp%d_head, int64) .or. &
        mod(v_rot, 2_int64) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid rope.dimension_count")
      goto 900
    end if
    model%hp%n_rot = int(v_rot)

    call ft_gguf_get_real64(info, arch // ".attention.layer_norm_rms_epsilon", r_eps, found)
    if (found) then
      if (.not. (ieee_is_finite(r_eps) .and. r_eps > 0.0_real64)) then
        status = ft_status_err(FT_ERR_FORMAT, "layer_norm_rms_epsilon must be finite and positive")
        goto 900
      end if
      model%hp%rms_eps = real(r_eps, real32)
    else
      model%hp%rms_eps = 1.0e-5_real32
    end if

    call ft_gguf_get_real64(info, arch // ".rope.freq_base", r_base, found)
    if (found) then
      if (.not. (ieee_is_finite(r_base) .and. r_base > 0.0_real64)) then
        status = ft_status_err(FT_ERR_FORMAT, "rope.freq_base must be finite and positive")
        goto 900
      end if
      model%hp%rope_freq_base = real(r_base, real32)
    else
      model%hp%rope_freq_base = 10000.0_real32
    end if

    q_dim  = model%hp%n_heads * model%hp%d_head
    kv_dim = model%hp%n_kv_heads * model%hp%d_head

    call load_weight_2d(info, "token_embd.weight", model%hp%n_embd, model%hp%n_vocab, &
                        model%token_embd, status)
    if (.not. ft_is_ok(status)) goto 900

    call load_f32_1d(info, "output_norm.weight", model%hp%n_embd, model%output_norm, status)
    if (.not. ft_is_ok(status)) goto 900

    idx_out = ft_gguf_find_tensor(info, "output.weight")
    if (idx_out > 0_int64) then
      model%hp%tied_embeddings = .false.
      call load_weight_2d(info, "output.weight", model%hp%n_embd, model%hp%n_vocab, &
                          model%output_weight, status)
      if (.not. ft_is_ok(status)) goto 900
    else
      model%hp%tied_embeddings = .true.
    end if

    allocate (model%layers(model%hp%n_layers))
    do l = 1, model%hp%n_layers
      write (lnum, '(i0)') l - 1
      prefix = "blk." // trim(lnum) // "."

      call load_f32_1d(info, prefix // "attn_norm.weight", model%hp%n_embd, &
                       model%layers(l)%attn_norm, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_weight_2d(info, prefix // "attn_q.weight", model%hp%n_embd, q_dim, &
                          model%layers(l)%wq, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_weight_2d(info, prefix // "attn_k.weight", model%hp%n_embd, kv_dim, &
                          model%layers(l)%wk, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_weight_2d(info, prefix // "attn_v.weight", model%hp%n_embd, kv_dim, &
                          model%layers(l)%wv, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_weight_2d(info, prefix // "attn_output.weight", q_dim, model%hp%n_embd, &
                          model%layers(l)%wo, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_optional_f32_1d(info, prefix // "attn_q.bias", q_dim, model%layers(l)%bq, status)
      if (.not. ft_is_ok(status)) goto 900
      call load_optional_f32_1d(info, prefix // "attn_k.bias", kv_dim, model%layers(l)%bk, status)
      if (.not. ft_is_ok(status)) goto 900
      call load_optional_f32_1d(info, prefix // "attn_v.bias", kv_dim, model%layers(l)%bv, status)
      if (.not. ft_is_ok(status)) goto 900
      call load_optional_f32_1d(info, prefix // "attn_output.bias", model%hp%n_embd, &
                                model%layers(l)%bo, status)
      if (.not. ft_is_ok(status)) goto 900
      call load_optional_f32_1d(info, prefix // "attn_q_norm.weight", model%hp%d_head, &
                                model%layers(l)%attn_q_norm, status)
      if (.not. ft_is_ok(status)) goto 900
      call load_optional_f32_1d(info, prefix // "attn_k_norm.weight", model%hp%d_head, &
                                model%layers(l)%attn_k_norm, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_1d(info, prefix // "ffn_norm.weight", model%hp%n_embd, &
                       model%layers(l)%ffn_norm, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_weight_2d(info, prefix // "ffn_gate.weight", model%hp%n_embd, model%hp%n_ff, &
                          model%layers(l)%wgate, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_weight_2d(info, prefix // "ffn_up.weight", model%hp%n_embd, model%hp%n_ff, &
                          model%layers(l)%wup, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_weight_2d(info, prefix // "ffn_down.weight", model%hp%n_ff, model%hp%n_embd, &
                          model%layers(l)%wdown, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_optional_f32_1d(info, prefix // "ffn_gate.bias", model%hp%n_ff, &
                                model%layers(l)%bgate, status)
      if (.not. ft_is_ok(status)) goto 900
      call load_optional_f32_1d(info, prefix // "ffn_up.bias", model%hp%n_ff, &
                                model%layers(l)%bup, status)
      if (.not. ft_is_ok(status)) goto 900
      call load_optional_f32_1d(info, prefix // "ffn_down.bias", model%hp%n_embd, &
                                model%layers(l)%bdown, status)
      if (.not. ft_is_ok(status)) goto 900
    end do

    call ft_gguf_free(info)
    model%loaded = .true.
    status = ft_status_ok()
    return

900 continue
    call ft_gguf_free(info)
    call ft_model_free(model)
  end subroutine ft_model_load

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
  end subroutine free_weight_2d

  subroutine ft_model_free(model)
    type(ft_model_t), intent(inout) :: model
    integer :: l

    model%loaded = .false.
    if (allocated(model%hp%arch)) deallocate (model%hp%arch)
    if (allocated(model%hp%name)) deallocate (model%hp%name)
    call ft_tokenizer_free(model%tok)
    call free_weight_2d(model%token_embd)
    if (allocated(model%output_norm)) deallocate (model%output_norm)
    call free_weight_2d(model%output_weight)
    if (allocated(model%layers)) then
      do l = 1, size(model%layers)
        if (allocated(model%layers(l)%attn_norm)) deallocate (model%layers(l)%attn_norm)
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
        call free_weight_2d(model%layers(l)%wgate)
        call free_weight_2d(model%layers(l)%wup)
        call free_weight_2d(model%layers(l)%wdown)
        if (allocated(model%layers(l)%bgate)) deallocate (model%layers(l)%bgate)
        if (allocated(model%layers(l)%bup)) deallocate (model%layers(l)%bup)
        if (allocated(model%layers(l)%bdown)) deallocate (model%layers(l)%bdown)
      end do
      deallocate (model%layers)
    end if
  end subroutine ft_model_free

  subroutine ft_workspace_init(ws, hp, status, max_ctx)
    type(ft_workspace_t), intent(out) :: ws
    type(ft_hparams_t), intent(in) :: hp
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: max_ctx
    integer :: q_dim, kv_dim, n_pairs, max_in, max_q8_blocks, max_qk_blocks, ctx_len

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

    q_dim   = hp%n_heads * hp%d_head
    kv_dim  = hp%n_kv_heads * hp%d_head
    n_pairs = hp%n_rot / 2
    max_in  = max(hp%n_embd, max(hp%n_ff, q_dim))
    max_q8_blocks = max(1, (max_in + FT_QK8_0 - 1) / FT_QK8_0)
    max_qk_blocks = max(1, (max_in + FT_QK_K - 1) / FT_QK_K)

    allocate (ws%x(hp%n_embd))
    allocate (ws%xb(hp%n_embd))
    allocate (ws%xb2(hp%n_embd))
    allocate (ws%q(q_dim))
    allocate (ws%k(kv_dim))
    allocate (ws%v(kv_dim))
    allocate (ws%att_out(q_dim))
    allocate (ws%hb(hp%n_ff))
    allocate (ws%hb2(hp%n_ff))
    allocate (ws%hb_out(hp%n_ff))
    allocate (ws%logits(hp%n_vocab))
    allocate (ws%rope_cs(n_pairs))
    allocate (ws%rope_sn(n_pairs))
    allocate (ws%att_scores(ctx_len))
    allocate (ws%att_probs(ctx_len))
    allocate (ws%att_scores_2d(ctx_len, hp%n_heads))
    allocate (ws%att_probs_2d(ctx_len, hp%n_heads))
    allocate (ws%act_q8_scales(max_q8_blocks))
    allocate (ws%act_q8_vals(max_q8_blocks * FT_QK8_0))
    allocate (ws%act_qk_scales(max_qk_blocks))
    allocate (ws%act_qk_vals(max_qk_blocks * FT_QK_K))
    allocate (ws%act_qk_bsums(max_qk_blocks * 16))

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
    if (allocated(ws%x)) deallocate (ws%x)
    if (allocated(ws%xb)) deallocate (ws%xb)
    if (allocated(ws%xb2)) deallocate (ws%xb2)
    if (allocated(ws%q)) deallocate (ws%q)
    if (allocated(ws%k)) deallocate (ws%k)
    if (allocated(ws%v)) deallocate (ws%v)
    if (allocated(ws%att_out)) deallocate (ws%att_out)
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

  subroutine load_f32_1d(info, name, n0, vec, status)
    type(ft_gguf_info_t), intent(in) :: info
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
    if (info%tensors(tidx)%n_dims /= 1_int32 .or. &
        info%tensors(tidx)%dims(1) /= int(n0, int64)) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected 1D shape for tensor: " // name)
      return
    end if
    call ft_gguf_read_tensor_f32(info, tidx, vec, status)
  end subroutine load_f32_1d

  subroutine load_optional_f32_1d(info, name, n0, vec, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0
    real(real32), allocatable, intent(out) :: vec(:)
    type(ft_status_t), intent(out) :: status

    if (ft_gguf_find_tensor(info, name) == 0_int64) then
      status = ft_status_ok()
      return
    end if
    call load_f32_1d(info, name, n0, vec, status)
  end subroutine load_optional_f32_1d

  subroutine load_weight_2d(info, name, n0, n1, w, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1
    type(ft_weight_2d_t), intent(out) :: w
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: flat(:)
    integer(int64) :: tidx, base, exp_bytes, blk_bytes
    integer(int32) :: gtype
    integer :: i, j

    tidx = ft_gguf_find_tensor(info, name)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required tensor: " // name)
      return
    end if
    if (info%tensors(tidx)%n_dims /= 2_int32 .or. &
        info%tensors(tidx)%dims(1) /= int(n0, int64) .or. &
        info%tensors(tidx)%dims(2) /= int(n1, int64)) then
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
      call ft_gguf_read_tensor_f32(info, tidx, flat, status)
      if (.not. ft_is_ok(status)) return
      allocate (w%f32(n0, n1))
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
      call ft_gguf_read_tensor_bytes(info, tidx, w%raw, status)
    case (GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0)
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
      case default
        blk_bytes = int(FT_Q4_0_BYTES, int64)
      end select
      exp_bytes = int(n0 / FT_QK5_0, int64) * blk_bytes * int(n1, int64)
      if (info%tensors(tidx)%n_bytes /= exp_bytes) then
        status = ft_status_err(FT_ERR_FORMAT, "unexpected byte size for quantized tensor: " // name)
        return
      end if
      call ft_gguf_read_tensor_bytes(info, tidx, w%raw, status)
    case (GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K)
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
      case default
        blk_bytes = int(FT_Q6_K_BYTES, int64)
      end select
      exp_bytes = int(n0 / FT_QK_K, int64) * blk_bytes * int(n1, int64)
      if (info%tensors(tidx)%n_bytes /= exp_bytes) then
        status = ft_status_err(FT_ERR_FORMAT, "unexpected byte size for K-quant tensor: " // name)
        return
      end if
      call ft_gguf_read_tensor_bytes(info, tidx, w%raw, status)
    case default
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "unsupported weight type " // ft_ggml_type_name(gtype) // " for tensor: " // name)
    end select
  end subroutine load_weight_2d

end module ft_model
