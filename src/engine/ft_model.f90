!> Wave 3 F32 Llama-architecture model representation, GGUF v3 loader, and
!> zero-allocation pre-allocated decode workspace.
!> Weights are stored in GGUF column-contiguous order W(n_in, n_out) with zero transpose.
module ft_model
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_INVALID_ARG, &
                       FT_ERR_LIMIT
  use ft_gguf, only: ft_gguf_info_t, GGML_TYPE_F32, ft_gguf_inspect, ft_gguf_free, &
                     ft_gguf_get_string, ft_gguf_get_int64, ft_gguf_get_real64, &
                     ft_gguf_find_tensor, ft_gguf_read_tensor_f32
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_load_gguf, ft_tokenizer_free
  implicit none
  private

  public :: ft_hparams_t, ft_layer_f32_t, ft_model_t, ft_workspace_t
  public :: ft_model_load_f32, ft_model_free, ft_workspace_init, ft_workspace_free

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
    logical :: tied_embeddings = .false.
  end type ft_hparams_t

  type :: ft_layer_f32_t
    real(real32), allocatable :: attn_norm(:)
    real(real32), allocatable :: wq(:, :)
    real(real32), allocatable :: wk(:, :)
    real(real32), allocatable :: wv(:, :)
    real(real32), allocatable :: wo(:, :)
    real(real32), allocatable :: ffn_norm(:)
    real(real32), allocatable :: wgate(:, :)
    real(real32), allocatable :: wup(:, :)
    real(real32), allocatable :: wdown(:, :)
  end type ft_layer_f32_t

  type :: ft_model_t
    logical :: loaded = .false.
    type(ft_hparams_t) :: hp
    type(ft_tokenizer_t) :: tok
    real(real32), allocatable :: token_embd(:, :)
    real(real32), allocatable :: output_norm(:)
    real(real32), allocatable :: output_weight(:, :)
    type(ft_layer_f32_t), allocatable :: layers(:)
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
  end type ft_workspace_t

contains

  !> Load a complete F32 Llama-architecture model and its tokenizer from a GGUF v3 file.
  subroutine ft_model_load_f32(path, model, status)
    character(len=*), intent(in) :: path
    type(ft_model_t), intent(out) :: model
    type(ft_status_t), intent(out) :: status
    type(ft_gguf_info_t) :: info
    character(len=:), allocatable :: arch, mname, prefix
    character(len=32) :: lnum
    integer(int64) :: v_ctx, v_embd, v_layers, v_ff, v_heads, v_kv, v_rot, idx_out
    real(real64) :: r_eps, r_base
    logical :: found
    integer :: l, q_dim, kv_dim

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
    if (arch /= "llama") then
      call ft_gguf_free(info)
      call ft_model_free(model)
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "Wave 3 F32 loader supports llama architecture only; got: " // arch)
      return
    end if

    model%hp%arch = arch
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
    if (mod(v_embd, v_heads) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "embedding_length not divisible by head_count")
      goto 900
    end if
    if (mod(v_heads, v_kv) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "head_count not divisible by head_count_kv")
      goto 900
    end if

    model%hp%n_vocab    = int(model%tok%vocab_size)
    model%hp%n_ctx      = int(v_ctx)
    model%hp%n_embd     = int(v_embd)
    model%hp%n_layers   = int(v_layers)
    model%hp%n_ff       = int(v_ff)
    model%hp%n_heads    = int(v_heads)
    model%hp%n_kv_heads = int(v_kv)
    model%hp%d_head     = model%hp%n_embd / model%hp%n_heads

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

    call load_f32_2d(info, "token_embd.weight", model%hp%n_embd, model%hp%n_vocab, &
                     model%token_embd, status)
    if (.not. ft_is_ok(status)) goto 900

    call load_f32_1d(info, "output_norm.weight", model%hp%n_embd, model%output_norm, status)
    if (.not. ft_is_ok(status)) goto 900

    idx_out = ft_gguf_find_tensor(info, "output.weight")
    if (idx_out > 0_int64) then
      model%hp%tied_embeddings = .false.
      call load_f32_2d(info, "output.weight", model%hp%n_embd, model%hp%n_vocab, &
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

      call load_f32_2d(info, prefix // "attn_q.weight", model%hp%n_embd, q_dim, &
                       model%layers(l)%wq, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_2d(info, prefix // "attn_k.weight", model%hp%n_embd, kv_dim, &
                       model%layers(l)%wk, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_2d(info, prefix // "attn_v.weight", model%hp%n_embd, kv_dim, &
                       model%layers(l)%wv, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_2d(info, prefix // "attn_output.weight", q_dim, model%hp%n_embd, &
                       model%layers(l)%wo, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_1d(info, prefix // "ffn_norm.weight", model%hp%n_embd, &
                       model%layers(l)%ffn_norm, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_2d(info, prefix // "ffn_gate.weight", model%hp%n_embd, model%hp%n_ff, &
                       model%layers(l)%wgate, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_2d(info, prefix // "ffn_up.weight", model%hp%n_embd, model%hp%n_ff, &
                       model%layers(l)%wup, status)
      if (.not. ft_is_ok(status)) goto 900

      call load_f32_2d(info, prefix // "ffn_down.weight", model%hp%n_ff, model%hp%n_embd, &
                       model%layers(l)%wdown, status)
      if (.not. ft_is_ok(status)) goto 900
    end do

    call ft_gguf_free(info)
    model%loaded = .true.
    status = ft_status_ok()
    return

900 continue
    call ft_gguf_free(info)
    call ft_model_free(model)
  end subroutine ft_model_load_f32

  subroutine ft_model_free(model)
    type(ft_model_t), intent(inout) :: model
    integer :: l

    model%loaded = .false.
    if (allocated(model%hp%arch)) deallocate (model%hp%arch)
    if (allocated(model%hp%name)) deallocate (model%hp%name)
    call ft_tokenizer_free(model%tok)
    if (allocated(model%token_embd)) deallocate (model%token_embd)
    if (allocated(model%output_norm)) deallocate (model%output_norm)
    if (allocated(model%output_weight)) deallocate (model%output_weight)
    if (allocated(model%layers)) then
      do l = 1, size(model%layers)
        if (allocated(model%layers(l)%attn_norm)) deallocate (model%layers(l)%attn_norm)
        if (allocated(model%layers(l)%wq)) deallocate (model%layers(l)%wq)
        if (allocated(model%layers(l)%wk)) deallocate (model%layers(l)%wk)
        if (allocated(model%layers(l)%wv)) deallocate (model%layers(l)%wv)
        if (allocated(model%layers(l)%wo)) deallocate (model%layers(l)%wo)
        if (allocated(model%layers(l)%ffn_norm)) deallocate (model%layers(l)%ffn_norm)
        if (allocated(model%layers(l)%wgate)) deallocate (model%layers(l)%wgate)
        if (allocated(model%layers(l)%wup)) deallocate (model%layers(l)%wup)
        if (allocated(model%layers(l)%wdown)) deallocate (model%layers(l)%wdown)
      end do
      deallocate (model%layers)
    end if
  end subroutine ft_model_free

  subroutine ft_workspace_init(ws, hp, status)
    type(ft_workspace_t), intent(out) :: ws
    type(ft_hparams_t), intent(in) :: hp
    type(ft_status_t), intent(out) :: status
    integer :: q_dim, kv_dim, n_pairs

    if (hp%n_embd <= 0 .or. hp%n_ff <= 0 .or. hp%n_vocab <= 0 .or. &
        hp%n_ctx <= 0 .or. hp%n_heads <= 0 .or. hp%n_kv_heads <= 0 .or. &
        hp%d_head <= 0 .or. hp%n_rot <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid model hyperparameters for workspace")
      return
    end if

    q_dim   = hp%n_heads * hp%d_head
    kv_dim  = hp%n_kv_heads * hp%d_head
    n_pairs = hp%n_rot / 2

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
    allocate (ws%att_scores(hp%n_ctx))
    allocate (ws%att_probs(hp%n_ctx))

    ws%n_embd  = hp%n_embd
    ws%n_ff    = hp%n_ff
    ws%n_vocab = hp%n_vocab
    ws%n_ctx   = hp%n_ctx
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
      status = ft_status_err(FT_ERR_UNSUPPORTED, "tensor is not F32: " // name)
      return
    end if
    if (info%tensors(tidx)%n_dims /= 1_int32 .or. &
        info%tensors(tidx)%dims(1) /= int(n0, int64)) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected 1D shape for tensor: " // name)
      return
    end if
    call ft_gguf_read_tensor_f32(info, tidx, vec, status)
  end subroutine load_f32_1d

  subroutine load_f32_2d(info, name, n0, n1, mat, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1
    real(real32), allocatable, intent(out) :: mat(:, :)
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: flat(:)
    integer(int64) :: tidx, base
    integer :: i, j

    tidx = ft_gguf_find_tensor(info, name)
    if (tidx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing required tensor: " // name)
      return
    end if
    if (info%tensors(tidx)%ggml_type /= GGML_TYPE_F32) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "tensor is not F32: " // name)
      return
    end if
    if (info%tensors(tidx)%n_dims /= 2_int32 .or. &
        info%tensors(tidx)%dims(1) /= int(n0, int64) .or. &
        info%tensors(tidx)%dims(2) /= int(n1, int64)) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected 2D shape for tensor: " // name)
      return
    end if

    call ft_gguf_read_tensor_f32(info, tidx, flat, status)
    if (.not. ft_is_ok(status)) return

    allocate (mat(n0, n1))
    do j = 1, n1
      base = int(j - 1, int64) * int(n0, int64)
      do i = 1, n0
        mat(i, j) = flat(base + int(i, int64))
      end do
    end do
    deallocate (flat)
    status = ft_status_ok()
  end subroutine load_f32_2d

end module ft_model
