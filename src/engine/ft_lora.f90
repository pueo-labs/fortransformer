!> LoRA adapters kept beside the base weights.
!>
!> An adapter holds two small matrices for each projection it changes. With them
!> attached, the forward pass adds scale * B (A x) to that projection. The base
!> weights are never written, so removing the adapter restores the model exactly.
!>
!> The file is the GGUF that llama.cpp's convert_lora_to_gguf.py writes: tensors
!> NAME.lora_a [n_in, rank] and NAME.lora_b [rank, n_out], and adapter.lora.alpha.
!> A nonzero alpha multiplies the caller's scale by alpha / rank, as llama.cpp does.
!> For token_embd.weight the shapes are A [rank, n_vocab] and B [rank, n_embd].
!>
!> Some files also hold whole normalization vectors. Copies equal to the model's
!> own need no work. Any other value is refused. It can mean a trained vector,
!> but also a base file whose weights were rescaled, which the factors do not fit.
module ft_lora
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, FT_ERR_FORMAT, &
                       FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, FT_ERR_INVALID_ARG
  use ft_bytes, only: ft_stream_t, ft_stream_open, ft_stream_close
  use ft_f16, only: ft_f16_init_lut, ft_f16_decode_bytes
  use ft_sha256, only: ft_sha256_file, ft_sha256_string
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_inspect, ft_gguf_free, ft_gguf_get_string, &
                     ft_gguf_get_real64, ft_gguf_find_kv, ft_gguf_find_tensor, &
                     ft_gguf_read_tensor_f32_stream, ft_gguf_read_tensor_bytes_stream, &
                     GGML_TYPE_F32, GGML_TYPE_F16
  use ft_experts, only: ft_weight_2d_t
  use ft_model, only: ft_model_t
  implicit none
  private

  public :: ft_lora_load, ft_lora_free, ft_lora_state_id

  integer, parameter :: MAX_RANK = 1024
  character(len=*), parameter :: END_A = ".lora_a", END_B = ".lora_b"

  !> One projection's factors while the rest of the file is still being checked.
  type :: factors_t
    character(len=:), allocatable :: name
    real(real32), allocatable :: a(:, :), b(:, :)
    real(real32) :: scale = 0.0_real32
  end type factors_t

contains

  !> Attach the adapter in path to a loaded model. Nothing changes unless the
  !> whole file is valid for this model. A model holds one adapter at a time.
  subroutine ft_lora_load(model, path, scale, status)
    type(ft_model_t), intent(inout) :: model
    character(len=*), intent(in) :: path
    real(real32), intent(in) :: scale
    type(ft_status_t), intent(out) :: status
    type(ft_gguf_info_t) :: info
    type(ft_stream_t) :: stream
    type(factors_t), allocatable :: part(:)
    type(ft_weight_2d_t) :: spare
    character(len=64) :: digest
    real(real64) :: alpha, product
    integer(int64) :: i, n_bytes
    integer :: p, n_in, n_out, astat

    if (.not. model%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "load the model before its adapter")
      return
    end if
    if (model%has_lora) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "the model already has an adapter")
      return
    end if
    if (.not. ieee_is_finite(scale)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "adapter scale must be finite")
      return
    end if

    call ft_gguf_inspect(path, info, status)
    if (.not. ft_is_ok(status)) return
    call check_header(info, model, alpha, status)
    if (ft_is_ok(status)) call ft_sha256_file(path, digest, status)
    if (.not. ft_is_ok(status)) then
      call ft_gguf_free(info)
      return
    end if
    p = 0
    do i = 1_int64, info%tensor_count
      if (ends_with(info%tensors(i)%name, END_A)) p = p + 1
    end do
    allocate (part(p), stat=astat)
    if (astat /= 0) then
      call ft_gguf_free(info)
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the adapter")
      return
    end if

    ! Check every name and shape before reading any tensor.
    p = 0
    do i = 1_int64, info%tensor_count
      call check_tensor(info, i, model, status)
      if (.not. ft_is_ok(status)) exit
      if (.not. ends_with(info%tensors(i)%name, END_A)) cycle
      p = p + 1
      part(p)%name = base_name(info%tensors(i)%name)
    end do

    if (ft_is_ok(status)) call ft_stream_open(stream, path, status)
    n_bytes = 0_int64
    if (ft_is_ok(status)) then
      call ft_f16_init_lut()
      do p = 1, size(part)
        call read_factor(info, stream, part(p)%name // END_A, part(p)%a, status)
        if (ft_is_ok(status)) call read_factor(info, stream, part(p)%name // END_B, part(p)%b, status)
        if (.not. ft_is_ok(status)) exit
        part(p)%scale = scale
        if (abs(alpha) > 0.0_real64) then
          product = real(scale, real64) * alpha / real(size(part(p)%b, 1), real64)
          ! Checked first, because the conversion itself can trap.
          if (abs(product) > real(huge(1.0_real32), real64)) then
            status = ft_status_err(FT_ERR_FORMAT, "adapter scale times alpha is too large")
            exit
          end if
          part(p)%scale = real(product, real32)
        end if
        n_bytes = n_bytes + 4_int64 * (size(part(p)%a, kind=int64) + size(part(p)%b, kind=int64))
      end do
      do i = 1_int64, info%tensor_count
        if (.not. ft_is_ok(status)) exit
        if (.not. is_factor(info%tensors(i)%name)) call compare_norm(info, stream, i, model, status)
      end do
      call ft_stream_close(stream)
    end if
    call ft_gguf_free(info)
    if (.not. ft_is_ok(status)) return

    do p = 1, size(part)
      spare%lora_scale = part(p)%scale
      call move_alloc(part(p)%a, spare%lora_a)
      call move_alloc(part(p)%b, spare%lora_b)
      call visit(model, part(p)%name, n_in, n_out, spare)
    end do
    model%has_lora = .true.
    model%lora_sha256 = digest
    model%lora_scale = scale
    model%lora_bytes = n_bytes
    model%lora_tensors = size(part)
  end subroutine ft_lora_load

  !> Detach the adapter. The base weights were never changed.
  subroutine ft_lora_free(model)
    type(ft_model_t), intent(inout) :: model
    integer :: l

    call detach(model%token_embd)
    call detach(model%output_weight)
    if (allocated(model%layers)) then
      do l = 1, size(model%layers)
        call detach(model%layers(l)%wq)
        call detach(model%layers(l)%wk)
        call detach(model%layers(l)%wv)
        call detach(model%layers(l)%wo)
        call detach(model%layers(l)%wgate)
        call detach(model%layers(l)%wup)
        call detach(model%layers(l)%wdown)
        call detach(model%layers(l)%wmoe_gate)
      end do
    end if
    model%has_lora = .false.
    model%lora_sha256 = ""
    model%lora_scale = 0.0_real32
    model%lora_bytes = 0_int64
    model%lora_tensors = 0
  end subroutine ft_lora_free

  !> The digest that names state computed by this model, such as a saved KV
  !> cache. It is the model file's own digest unless an adapter changes results,
  !> and then depends on the adapter file and its scale too. Releases up to 1.6.0
  !> ignored rope_freqs.weight, so models with one never match state they saved.
  function ft_lora_state_id(model, model_sha256) result(id)
    type(ft_model_t), intent(in) :: model
    character(len=64), intent(in) :: model_sha256
    character(len=64) :: id
    character(len=8) :: bits

    id = model_sha256
    if (allocated(model%rope_freqs)) call ft_sha256_string("fortransformer-rope-1 " // model_sha256, id)
    if (.not. model%has_lora .or. .not. abs(model%lora_scale) > 0.0_real32) return
    write (bits, '(z8.8)') transfer(model%lora_scale, 0_int32)
    call ft_sha256_string("fortransformer-lora-1 " // id // " " // model%lora_sha256 // " " // bits, id)
  end function ft_lora_state_id

  subroutine detach(w)
    type(ft_weight_2d_t), intent(inout) :: w

    if (allocated(w%lora_a)) deallocate (w%lora_a)
    if (allocated(w%lora_b)) deallocate (w%lora_b)
    w%lora_scale = 0.0_real32
    if (allocated(w%embd_a)) deallocate (w%embd_a)
    if (allocated(w%embd_b)) deallocate (w%embd_b)
    w%embd_scale = 0.0_real32
  end subroutine detach

  subroutine check_header(info, model, alpha, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_model_t), intent(in) :: model
    real(real64), intent(out) :: alpha
    type(ft_status_t), intent(out) :: status
    character(len=:), allocatable :: text
    logical :: found

    alpha = 0.0_real64
    call ft_gguf_get_string(info, "general.type", text, found)
    if (found) found = text == "adapter"
    if (.not. found) then
      status = ft_status_err(FT_ERR_FORMAT, "the file is not a GGUF adapter")
      return
    end if
    call ft_gguf_get_string(info, "adapter.type", text, found)
    if (found) found = text == "lora"
    if (.not. found) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "only LoRA adapters are supported")
      return
    end if
    if (ft_gguf_find_kv(info, "adapter.alora.invocation_tokens") > 0_int64) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "adapters that start at an invocation token are not supported")
      return
    end if
    call ft_gguf_get_string(info, "general.architecture", text, found)
    if (found) found = text == model%hp%arch
    if (.not. found) then
      status = ft_status_err(FT_ERR_FORMAT, "the adapter is for another architecture than " // model%hp%arch)
      return
    end if
    if (info%has_split .and. info%split_count > 1_int64) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "split adapters are not supported")
      return
    end if
    if (info%tensor_count < 2_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "the adapter has no tensors")
      return
    end if
    call ft_gguf_get_real64(info, "adapter.lora.alpha", alpha, found)
    if (.not. found) then
      alpha = 0.0_real64
      if (ft_gguf_find_kv(info, "adapter.lora.alpha") > 0_int64) then
        status = ft_status_err(FT_ERR_FORMAT, "adapter.lora.alpha must be a floating-point number")
        return
      end if
    else if (.not. ieee_is_finite(alpha)) then
      status = ft_status_err(FT_ERR_FORMAT, "adapter.lora.alpha must be finite")
      return
    else if (abs(alpha) > real(huge(1.0_real32), real64)) then
      status = ft_status_err(FT_ERR_FORMAT, "adapter.lora.alpha is too large")
      return
    end if
    status = ft_status_ok()
  end subroutine check_header

  !> Check one tensor's name, type, shape and partner against the model.
  subroutine check_tensor(info, i, model, status)
    type(ft_gguf_info_t), intent(in) :: info
    integer(int64), intent(in) :: i
    type(ft_model_t), intent(inout) :: model
    type(ft_status_t), intent(out) :: status
    character(len=:), allocatable :: name
    integer(int64) :: ia, ib, rank
    integer :: n_in, n_out
    logical :: fits

    name = info%tensors(i)%name
    ! Fortran compares "x" and "x " as equal, so one weight could be named twice.
    if (index(name, " ") > 0) then
      status = ft_status_err(FT_ERR_FORMAT, "an adapter tensor has a blank in its name: " // shown(name))
      return
    end if
    if (.not. is_factor(name)) then
      status = ft_status_ok()
      if (.not. is_norm(model, name)) &
        status = ft_status_err(FT_ERR_UNSUPPORTED, "the adapter holds more than LoRA factors: " // shown(name))
      return
    end if
    name = base_name(name)
    ia = ft_gguf_find_tensor(info, name // END_A)
    ib = ft_gguf_find_tensor(info, name // END_B)
    if (ia == 0_int64 .or. ib == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "the adapter has only one factor for " // shown(name))
      return
    end if
    call visit(model, name, n_in, n_out)
    if (n_in == 0) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "no adapter can be applied to this tensor of the model: " // shown(name))
      return
    end if
    associate (a => info%tensors(ia), b => info%tensors(ib))
      if ((a%ggml_type /= GGML_TYPE_F32 .and. a%ggml_type /= GGML_TYPE_F16) .or. &
          (b%ggml_type /= GGML_TYPE_F32 .and. b%ggml_type /= GGML_TYPE_F16)) then
        status = ft_status_err(FT_ERR_UNSUPPORTED, "adapter factors must be F32 or F16: " // shown(name))
        return
      end if
      rank = b%dims(1)
      if (name == "token_embd.weight") then
        fits = a%dims(1) == rank .and. a%dims(2) == int(n_out, int64) .and. b%dims(2) == int(n_in, int64)
      else
        fits = a%dims(2) == rank .and. a%dims(1) == int(n_in, int64) .and. b%dims(2) == int(n_out, int64)
      end if
      if (a%n_dims /= 2_int32 .or. b%n_dims /= 2_int32 .or. .not. fits) then
        status = ft_status_err(FT_ERR_FORMAT, "adapter shape does not fit the model: " // shown(name))
        return
      end if
      if (rank < 1_int64 .or. rank > int(MAX_RANK, int64)) then
        status = ft_status_err(FT_ERR_LIMIT, "adapter rank must be from 1 to 1024: " // shown(name))
        return
      end if
    end associate
    status = ft_status_ok()
  end subroutine check_tensor

  !> Whether name is a normalization vector this model has.
  logical function is_norm(model, name) result(yes)
    type(ft_model_t), intent(in) :: model
    character(len=*), intent(in) :: name
    real(real32), allocatable :: own(:)

    call find_norm(model, name, own)
    yes = allocated(own)
  end function is_norm

  subroutine find_norm(model, name, own)
    type(ft_model_t), intent(in) :: model
    character(len=*), intent(in) :: name
    real(real32), allocatable, intent(out) :: own(:)
    character(len=:), allocatable :: rest
    integer :: l

    if (name == "output_norm.weight") then
      if (allocated(model%output_norm)) own = model%output_norm
      return
    end if
    call split_name(model, name, l, rest)
    if (l == 0) return
    associate (layer => model%layers(l))
      select case (rest)
      case ("attn_norm.weight")
        if (allocated(layer%attn_norm)) own = layer%attn_norm
      case ("ffn_norm.weight")
        if (allocated(layer%ffn_norm)) own = layer%ffn_norm
      case ("attn_q_norm.weight")
        if (allocated(layer%attn_q_norm)) own = layer%attn_q_norm
      case ("attn_k_norm.weight")
        if (allocated(layer%attn_k_norm)) own = layer%attn_k_norm
      end select
    end associate
  end subroutine find_norm

  subroutine compare_norm(info, stream, i, model, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: i
    type(ft_model_t), intent(in) :: model
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: own(:), new(:)
    logical :: equal

    call find_norm(model, info%tensors(i)%name, own)
    equal = .false.
    if (info%tensors(i)%ggml_type == GGML_TYPE_F32) then
      call ft_gguf_read_tensor_f32_stream(info, stream, i, new, status)
      if (.not. ft_is_ok(status)) return
      if (size(new) == size(own)) equal = all(transfer(new, [0_int32]) == transfer(own, [0_int32]))
    end if
    status = ft_status_ok()
    if (.not. equal) status = ft_status_err(FT_ERR_UNSUPPORTED, &
      "the adapter changes a normalization vector, or is for other base weights: " // shown(info%tensors(i)%name))
  end subroutine compare_norm

  !> Split blk.N.rest. l is the 1-based layer, or 0 if the name has no valid one.
  subroutine split_name(model, name, l, rest)
    type(ft_model_t), intent(in) :: model
    character(len=*), intent(in) :: name
    integer, intent(out) :: l
    character(len=:), allocatable, intent(out) :: rest
    integer :: dot, n, ios

    l = 0
    rest = ""
    if (index(name, "blk.") /= 1) return
    dot = index(name(5:), ".")
    if (dot < 2 .or. dot > 6) return
    if (verify(name(5:3 + dot), "0123456789") > 0) return
    ! Refuse another spelling of the same layer, such as 01.
    if (dot > 2 .and. name(5:5) == "0") return
    read (name(5:3 + dot), *, iostat=ios) n
    if (ios /= 0) return
    if (n >= model%hp%n_layers) return
    l = n + 1
    rest = name(5 + dot:)
  end subroutine split_name

  !> Find the weights a base tensor name stands for. Returns their shape, or 0
  !> if this engine cannot adapt them. With new present, moves the factors in.
  !> Factors act where the file names them: those of token_embd.weight on the
  !> embedding, and those of output.weight on the output, even in a model that
  !> shares one matrix for both. Stacked experts are refused.
  subroutine visit(model, name, n_in, n_out, new)
    type(ft_model_t), intent(inout) :: model
    character(len=*), intent(in) :: name
    integer, intent(out) :: n_in, n_out
    type(ft_weight_2d_t), intent(inout), optional :: new
    character(len=:), allocatable :: rest
    integer :: l

    n_in = 0
    n_out = 0
    if (name == "token_embd.weight") then
      n_in = model%token_embd%n_in
      n_out = model%token_embd%n_out
      if (.not. present(new)) return
      model%token_embd%embd_scale = new%lora_scale
      call move_alloc(new%lora_a, model%token_embd%embd_a)
      call move_alloc(new%lora_b, model%token_embd%embd_b)
      return
    else if (name == "output.weight") then
      if (model%hp%tied_embeddings) then
        call one(model%token_embd)
      else
        call one(model%output_weight)
      end if
      return
    end if
    call split_name(model, name, l, rest)
    if (l == 0) return
    associate (layer => model%layers(l))
      select case (rest)
      case ("attn_q.weight");       call one(layer%wq)
      case ("attn_k.weight");       call one(layer%wk)
      case ("attn_v.weight");       call one(layer%wv)
      case ("attn_output.weight");  if (.not. layer%is_recurrent) call one(layer%wo)
      case ("attn_qkv.weight");     call one(layer%wqkv)
      case ("attn_gate.weight");    call one(layer%wz)
      case ("ssm_alpha.weight");    call one(layer%walpha)
      case ("ssm_beta.weight");     call one(layer%wbeta)
      case ("ssm_out.weight");      if (layer%is_recurrent) call one(layer%wo)
      case ("ffn_gate.weight");     call one(layer%wgate)
      case ("ffn_up.weight");       call one(layer%wup)
      case ("ffn_down.weight");     call one(layer%wdown)
      case ("ffn_gate_inp.weight"); call one(layer%wmoe_gate)
      end select
    end associate

  contains

    subroutine one(w)
      type(ft_weight_2d_t), intent(inout) :: w

      n_in = w%n_in
      n_out = w%n_out
      if (.not. present(new)) return
      w%lora_scale = new%lora_scale
      call move_alloc(new%lora_a, w%lora_a)
      call move_alloc(new%lora_b, w%lora_b)
    end subroutine one
  end subroutine visit

  subroutine read_factor(info, stream, name, x, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    character(len=*), intent(in) :: name
    real(real32), allocatable, intent(out) :: x(:, :)
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: flat(:)
    integer(int8), allocatable :: raw(:)
    integer(int64) :: t, i, j, n0, n1, k
    integer :: astat

    t = ft_gguf_find_tensor(info, name)
    n0 = info%tensors(t)%dims(1)
    n1 = info%tensors(t)%dims(2)
    if (info%tensors(t)%ggml_type == GGML_TYPE_F32) then
      call ft_gguf_read_tensor_f32_stream(info, stream, t, flat, status)
    else
      call ft_gguf_read_tensor_bytes_stream(info, stream, t, raw, status)
    end if
    if (.not. ft_is_ok(status)) return
    allocate (x(n0, n1), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the adapter")
      return
    end if
    k = 0_int64
    do j = 1_int64, n1
      do i = 1_int64, n0
        if (allocated(flat)) then
          x(i, j) = flat(k + 1_int64)
        else
          x(i, j) = ft_f16_decode_bytes(raw, 2_int64 * k + 1_int64, info%is_little_endian)
        end if
        k = k + 1_int64
      end do
    end do
    if (.not. all(ieee_is_finite(x))) then
      status = ft_status_err(FT_ERR_FORMAT, "the adapter holds a value that is not finite: " // shown(name))
    end if
  end subroutine read_factor

  pure logical function ends_with(name, ending) result(yes)
    character(len=*), intent(in) :: name, ending

    yes = .false.
    if (len(name) > len(ending)) yes = name(len(name) - len(ending) + 1:) == ending
  end function ends_with

  pure logical function is_factor(name) result(yes)
    character(len=*), intent(in) :: name
    yes = ends_with(name, END_A) .or. ends_with(name, END_B)
  end function is_factor

  pure function base_name(name) result(base)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: base

    base = name(:len(name) - len(END_A))
  end function base_name

  !> A name from the file as safe text for a message.
  pure function shown(name) result(text)
    character(len=*), intent(in) :: name
    character(len=min(len(name), 80)) :: text
    integer :: i

    do i = 1, len(text)
      text(i:i) = name(i:i)
      if (iachar(name(i:i)) < 32 .or. iachar(name(i:i)) > 126) text(i:i) = "?"
    end do
  end function shown
end module ft_lora
