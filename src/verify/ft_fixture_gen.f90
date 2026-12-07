!> 100% standard Fortran 2018 synthetic GGUF v3 fixture generator and
!> deterministic binary mutator (Issues #5 and #12).
!> Enables 100% offline fpm test coverage without Python or downloaded weights.
module ft_fixture_gen
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_IO, FT_ERR_INVALID_ARG
  use ft_bytes, only: ft_i8_from_u8, ft_encode_u16, ft_encode_i16, &
                      ft_encode_u32, ft_encode_i32, ft_encode_i64, &
                      ft_encode_f32, ft_encode_f64, ft_align_up_i64
  use ft_gguf, only: GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, &
                     GGUF_TYPE_INT16, GGUF_TYPE_UINT32, GGUF_TYPE_INT32, &
                     GGUF_TYPE_FLOAT32, GGUF_TYPE_BOOL, GGUF_TYPE_STRING, &
                     GGUF_TYPE_ARRAY, GGUF_TYPE_UINT64, GGUF_TYPE_INT64, &
                     GGUF_TYPE_FLOAT64, GGML_TYPE_F32, GGML_TYPE_Q8_0, &
                     GGML_TYPE_Q4_0
  implicit none
  private

  public :: ft_byte_builder_t
  public :: ft_buf_init, ft_buf_free, ft_buf_append_byte, ft_buf_append_bytes, &
            ft_buf_append_u16, ft_buf_append_i16, ft_buf_append_u32, &
            ft_buf_append_i32, ft_buf_append_i64, ft_buf_append_f32, &
            ft_buf_append_f64, ft_buf_append_string, ft_buf_pad_to, &
            ft_buf_write_file
  public :: ft_gen_synthetic_gguf_all_types, ft_gen_synthetic_gguf_tight, &
            ft_gen_synthetic_split_pair, ft_gen_synthetic_spm_gguf, &
            ft_fixture_truncate_file, ft_fixture_patch_file

  type :: ft_byte_builder_t
    integer(int8), allocatable :: data(:)
    integer(int64) :: len = 0_int64
    integer(int64) :: cap = 0_int64
  end type ft_byte_builder_t

contains

  subroutine ft_buf_init(b, initial_cap)
    type(ft_byte_builder_t), intent(out) :: b
    integer(int64), intent(in), optional :: initial_cap
    integer(int64) :: c

    c = 4096_int64
    if (present(initial_cap)) c = max(initial_cap, 64_int64)
    allocate (b%data(c))
    b%len = 0_int64
    b%cap = c
  end subroutine ft_buf_init

  subroutine ft_buf_free(b)
    type(ft_byte_builder_t), intent(inout) :: b

    if (allocated(b%data)) deallocate (b%data)
    b%len = 0_int64
    b%cap = 0_int64
  end subroutine ft_buf_free

  subroutine ft_buf_reserve(b, extra)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int64), intent(in) :: extra
    integer(int64) :: needed, new_cap
    integer(int8), allocatable :: tmp(:)

    if (.not. allocated(b%data)) call ft_buf_init(b)
    needed = b%len + extra
    if (needed <= b%cap) return

    new_cap = b%cap
    do while (new_cap < needed)
      new_cap = new_cap * 2_int64
    end do
    allocate (tmp(new_cap))
    if (b%len > 0_int64) tmp(1:b%len) = b%data(1:b%len)
    call move_alloc(tmp, b%data)
    b%cap = new_cap
  end subroutine ft_buf_reserve

  subroutine ft_buf_append_byte(b, val)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int8), intent(in) :: val

    call ft_buf_reserve(b, 1_int64)
    b%len = b%len + 1_int64
    b%data(b%len) = val
  end subroutine ft_buf_append_byte

  subroutine ft_buf_append_bytes(b, bytes)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int8), contiguous, intent(in) :: bytes(:)
    integer(int64) :: n

    n = size(bytes, kind=int64)
    if (n <= 0_int64) return
    call ft_buf_reserve(b, n)
    b%data(b%len + 1_int64:b%len + n) = bytes(1:n)
    b%len = b%len + n
  end subroutine ft_buf_append_bytes

  subroutine ft_buf_append_u16(b, val, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int32), intent(in) :: val
    logical, intent(in) :: is_le
    integer(int8) :: tmp(2)

    call ft_encode_u16(val, tmp, 1_int64, is_le)
    call ft_buf_append_bytes(b, tmp)
  end subroutine ft_buf_append_u16

  subroutine ft_buf_append_i16(b, val, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int16), intent(in) :: val
    logical, intent(in) :: is_le
    integer(int8) :: tmp(2)

    call ft_encode_i16(val, tmp, 1_int64, is_le)
    call ft_buf_append_bytes(b, tmp)
  end subroutine ft_buf_append_i16

  subroutine ft_buf_append_u32(b, val, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int64), intent(in) :: val
    logical, intent(in) :: is_le
    integer(int8) :: tmp(4)

    call ft_encode_u32(val, tmp, 1_int64, is_le)
    call ft_buf_append_bytes(b, tmp)
  end subroutine ft_buf_append_u32

  subroutine ft_buf_append_i32(b, val, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int32), intent(in) :: val
    logical, intent(in) :: is_le
    integer(int8) :: tmp(4)

    call ft_encode_i32(val, tmp, 1_int64, is_le)
    call ft_buf_append_bytes(b, tmp)
  end subroutine ft_buf_append_i32

  subroutine ft_buf_append_i64(b, val, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int64), intent(in) :: val
    logical, intent(in) :: is_le
    integer(int8) :: tmp(8)

    call ft_encode_i64(val, tmp, 1_int64, is_le)
    call ft_buf_append_bytes(b, tmp)
  end subroutine ft_buf_append_i64

  subroutine ft_buf_append_f32(b, val, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    real(real32), intent(in) :: val
    logical, intent(in) :: is_le
    integer(int8) :: tmp(4)

    call ft_encode_f32(val, tmp, 1_int64, is_le)
    call ft_buf_append_bytes(b, tmp)
  end subroutine ft_buf_append_f32

  subroutine ft_buf_append_f64(b, val, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    real(real64), intent(in) :: val
    logical, intent(in) :: is_le
    integer(int8) :: tmp(8)

    call ft_encode_f64(val, tmp, 1_int64, is_le)
    call ft_buf_append_bytes(b, tmp)
  end subroutine ft_buf_append_f64

  subroutine ft_buf_append_string(b, text, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: text
    logical, intent(in) :: is_le
    integer(int64) :: n, k

    n = int(len(text), int64)
    call ft_buf_append_i64(b, n, is_le)
    if (n > 0_int64) then
      call ft_buf_reserve(b, n)
      do k = 1_int64, n
        b%data(b%len + k) = ft_i8_from_u8(iachar(text(k:k)))
      end do
      b%len = b%len + n
    end if
  end subroutine ft_buf_append_string

  subroutine ft_buf_pad_to(b, alignment)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int64), intent(in) :: alignment
    integer(int64) :: target, pad, k
    logical :: ok

    call ft_align_up_i64(b%len, alignment, target, ok)
    if (.not. ok) return
    pad = target - b%len
    if (pad <= 0_int64) return
    call ft_buf_reserve(b, pad)
    do k = 1_int64, pad
      b%data(b%len + k) = 0_int8
    end do
    b%len = b%len + pad
  end subroutine ft_buf_pad_to

  subroutine ft_buf_write_file(b, path, status)
    type(ft_byte_builder_t), intent(in) :: b
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer :: unit, ios

    status = ft_status_ok()
    open (newunit=unit, file=path, access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open fixture output: " // trim(path))
      return
    end if
    if (b%len > 0_int64) then
      write (unit, iostat=ios) b%data(1:b%len)
    end if
    close (unit)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "failed writing fixture: " // trim(path))
    end if
  end subroutine ft_buf_write_file

  subroutine append_gguf_header(b, version, tensor_count, kv_count, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int64), intent(in) :: version, tensor_count, kv_count
    logical, intent(in) :: is_le
    integer(int8), parameter :: magic(4) = [71_int8, 71_int8, 85_int8, 70_int8]

    call ft_buf_append_bytes(b, magic)
    call ft_buf_append_u32(b, version, is_le)
    call ft_buf_append_i64(b, tensor_count, is_le)
    call ft_buf_append_i64(b, kv_count, is_le)
  end subroutine append_gguf_header

  subroutine append_kv_header(b, key, val_type, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: key
    integer(int32), intent(in) :: val_type
    logical, intent(in) :: is_le

    call ft_buf_append_string(b, key, is_le)
    call ft_buf_append_u32(b, int(val_type, int64), is_le)
  end subroutine append_kv_header

  subroutine append_tensor_header(b, name, dims, ggml_type, rel_offset, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: name
    integer(int64), intent(in) :: dims(:)
    integer(int32), intent(in) :: ggml_type
    integer(int64), intent(in) :: rel_offset
    logical, intent(in) :: is_le
    integer :: d

    call ft_buf_append_string(b, name, is_le)
    call ft_buf_append_u32(b, int(size(dims), int64), is_le)
    do d = 1, size(dims)
      call ft_buf_append_i64(b, dims(d), is_le)
    end do
    call ft_buf_append_u32(b, int(ggml_type, int64), is_le)
    call ft_buf_append_i64(b, rel_offset, is_le)
  end subroutine append_tensor_header

  !> Build a valid GGUF v3 file exercising all 13 metadata value types (0..12),
  !> custom alignment, asymmetric [5, 3] F32 tensor, plus Q8_0 and Q4_0 tensors.
  subroutine ft_gen_synthetic_gguf_all_types(path, is_le, alignment, status)
    character(len=*), intent(in) :: path
    logical, intent(in) :: is_le
    integer(int64), intent(in) :: alignment
    type(ft_status_t), intent(out) :: status
    type(ft_byte_builder_t) :: b
    integer(int64) :: off0, off1, off2, k
    logical :: ok

    call ft_buf_init(b, 8192_int64)
    ! 19 metadata KV pairs covering all 13 value types + llama hyperparameters
    call append_gguf_header(b, 3_int64, 3_int64, 19_int64, is_le)

    ! 1. STRING: general.architecture
    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "llama", is_le)
    ! 2. STRING: general.name
    call append_kv_header(b, "general.name", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "synthetic-all-types", is_le)
    ! 3. UINT32: general.alignment
    call append_kv_header(b, "general.alignment", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, alignment, is_le)
    ! 4. UINT8
    call append_kv_header(b, "test.u8", GGUF_TYPE_UINT8, is_le)
    call ft_buf_append_byte(b, ft_i8_from_u8(200_int32))
    ! 5. INT8
    call append_kv_header(b, "test.i8", GGUF_TYPE_INT8, is_le)
    call ft_buf_append_byte(b, -42_int8)
    ! 6. UINT16
    call append_kv_header(b, "test.u16", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 50000_int32, is_le)
    ! 7. INT16
    call append_kv_header(b, "test.i16", GGUF_TYPE_INT16, is_le)
    call ft_buf_append_i16(b, -12345_int16, is_le)
    ! 8. UINT32 (sign boundary > 2^31)
    call append_kv_header(b, "test.u32", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 3000000000_int64, is_le)
    ! 9. INT32
    call append_kv_header(b, "test.i32", GGUF_TYPE_INT32, is_le)
    call ft_buf_append_i32(b, -123456789_int32, is_le)
    ! 10. FLOAT32
    call append_kv_header(b, "llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 1.0e-5_real32, is_le)
    ! 11. BOOL
    call append_kv_header(b, "tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, is_le)
    call ft_buf_append_byte(b, 1_int8)
    ! 12. UINT64
    call append_kv_header(b, "test.u64", GGUF_TYPE_UINT64, is_le)
    call ft_buf_append_i64(b, 1234567890123_int64, is_le)
    ! 13. INT64
    call append_kv_header(b, "test.i64", GGUF_TYPE_INT64, is_le)
    call ft_buf_append_i64(b, -9876543210123_int64, is_le)
    ! 14. FLOAT64
    call append_kv_header(b, "test.f64", GGUF_TYPE_FLOAT64, is_le)
    call ft_buf_append_f64(b, 3.141592653589793_real64, is_le)
    ! 15. ARRAY of STRING (tokenizer tokens)
    call append_kv_header(b, "tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), is_le)
    call ft_buf_append_i64(b, 3_int64, is_le)
    call ft_buf_append_string(b, "<unk>", is_le)
    call ft_buf_append_string(b, "<s>", is_le)
    call ft_buf_append_string(b, "</s>", is_le)
    ! 16. ARRAY of FLOAT32
    call append_kv_header(b, "tokenizer.ggml.scores", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_FLOAT32, int64), is_le)
    call ft_buf_append_i64(b, 3_int64, is_le)
    call ft_buf_append_f32(b, 0.0_real32, is_le)
    call ft_buf_append_f32(b, -1.5_real32, is_le)
    call ft_buf_append_f32(b, -2.5_real32, is_le)
    ! 17. ARRAY of BOOL
    call append_kv_header(b, "test.bool_arr", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_BOOL, int64), is_le)
    call ft_buf_append_i64(b, 2_int64, is_le)
    call ft_buf_append_byte(b, 0_int8)
    call ft_buf_append_byte(b, 1_int8)
    ! 18. UINT32: llama.context_length
    call append_kv_header(b, "llama.context_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 128_int64, is_le)
    ! 19. UINT32: llama.attention.head_count_kv
    call append_kv_header(b, "llama.attention.head_count_kv", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 4_int64, is_le)

    ! Tensor offsets aligned to `alignment`
    off0 = 0_int64
    call ft_align_up_i64(60_int64, alignment, off1, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid alignment for fixture")
      call ft_buf_free(b)
      return
    end if
    call ft_align_up_i64(off1 + 68_int64, alignment, off2, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid alignment for fixture")
      call ft_buf_free(b)
      return
    end if

    ! Asymmetric F32 [5, 3] = 60 B, Q8_0 [32, 2] = 68 B, Q4_0 [32, 3] = 54 B
    call append_tensor_header(b, "attn_k.weight", [5_int64, 3_int64], &
                              GGML_TYPE_F32, off0, is_le)
    call append_tensor_header(b, "blk.0.attn_q.weight", [32_int64, 2_int64], &
                              GGML_TYPE_Q8_0, off1, is_le)
    call append_tensor_header(b, "blk.0.ffn_down.weight", [32_int64, 3_int64], &
                              GGML_TYPE_Q4_0, off2, is_le)

    ! Pad header to alignment
    call ft_buf_pad_to(b, alignment)

    ! Tensor 0 payload: 15 distinct F32 values (60 bytes)
    do k = 1_int64, 15_int64
      call ft_buf_append_f32(b, real(k, real32), is_le)
    end do
    call ft_buf_pad_to(b, alignment)

    ! Tensor 1 payload: 68 bytes (2 Q8_0 blocks)
    do k = 1_int64, 68_int64
      call ft_buf_append_byte(b, ft_i8_from_u8(int(mod(k, 251_int64), int32)))
    end do
    call ft_buf_pad_to(b, alignment)

    ! Tensor 2 payload: 54 bytes (3 Q4_0 blocks)
    do k = 1_int64, 54_int64
      call ft_buf_append_byte(b, ft_i8_from_u8(int(mod(k * 7_int64, 251_int64), int32)))
    end do

    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_gguf_all_types

  !> Build a valid GGUF v3 where data_offset + sum(tensor_bytes) == file_size
  !> exactly (every tensor byte size is a multiple of alignment = 32).
  subroutine ft_gen_synthetic_gguf_tight(path, is_le, status)
    character(len=*), intent(in) :: path
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    type(ft_byte_builder_t) :: b
    integer(int64) :: k

    call ft_buf_init(b, 2048_int64)
    call append_gguf_header(b, 3_int64, 2_int64, 2_int64, is_le)

    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "llama", is_le)
    call append_kv_header(b, "llama.embedding_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 64_int64, is_le)

    ! Tensor 0: F32 [8, 4] = 128 B (multiple of 32), offset 0
    ! Tensor 1: F32 [8, 2] = 64 B (multiple of 32), offset 128
    call append_tensor_header(b, "w0", [8_int64, 4_int64], GGML_TYPE_F32, 0_int64, is_le)
    call append_tensor_header(b, "w1", [8_int64, 2_int64], GGML_TYPE_F32, 128_int64, is_le)

    call ft_buf_pad_to(b, 32_int64)
    do k = 1_int64, 48_int64
      call ft_buf_append_f32(b, real(k, real32), is_le)
    end do

    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_gguf_tight

  !> Build a valid 2-shard split GGUF v3 pair:
  !>   <prefix>-00001-of-00002.gguf (2 tensors)
  !>   <prefix>-00002-of-00002.gguf (1 tensor)
  subroutine ft_gen_synthetic_split_pair(prefix, is_le, status)
    character(len=*), intent(in) :: prefix
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    type(ft_byte_builder_t) :: b
    integer(int64) :: k

    ! Shard 1 of 2
    call ft_buf_init(b, 2048_int64)
    call append_gguf_header(b, 3_int64, 2_int64, 4_int64, is_le)
    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "llama", is_le)
    call append_kv_header(b, "split.no", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 0_int32, is_le)
    call append_kv_header(b, "split.count", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 2_int32, is_le)
    call append_kv_header(b, "split.tensors.count", GGUF_TYPE_INT32, is_le)
    call ft_buf_append_i32(b, 3_int32, is_le)

    call append_tensor_header(b, "tok_embd.weight", [8_int64, 4_int64], &
                              GGML_TYPE_F32, 0_int64, is_le)
    call append_tensor_header(b, "blk.0.attn_q.weight", [8_int64, 4_int64], &
                              GGML_TYPE_F32, 128_int64, is_le)
    call ft_buf_pad_to(b, 32_int64)
    do k = 1_int64, 64_int64
      call ft_buf_append_f32(b, real(k, real32), is_le)
    end do
    call ft_buf_write_file(b, trim(prefix) // "-00001-of-00002.gguf", status)
    call ft_buf_free(b)
    if (.not. ft_is_ok(status)) return

    ! Shard 2 of 2
    call ft_buf_init(b, 2048_int64)
    call append_gguf_header(b, 3_int64, 1_int64, 3_int64, is_le)
    call append_kv_header(b, "split.no", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 1_int32, is_le)
    call append_kv_header(b, "split.count", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 2_int32, is_le)
    call append_kv_header(b, "split.tensors.count", GGUF_TYPE_INT32, is_le)
    call ft_buf_append_i32(b, 3_int32, is_le)

    call append_tensor_header(b, "output.weight", [8_int64, 4_int64], &
                              GGML_TYPE_F32, 0_int64, is_le)
    call ft_buf_pad_to(b, 32_int64)
    do k = 1_int64, 32_int64
      call ft_buf_append_f32(b, real(k, real32), is_le)
    end do
    call ft_buf_write_file(b, trim(prefix) // "-00002-of-00002.gguf", status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_split_pair

  !> Build a valid miniature GGUF v3 file with a complete SentencePiece vocab:
  !>   0=<unk>, 1=<s>, 2=</s>, 3..258=<0x00>..<0xFF> byte fallbacks,
  !>   259..286=subword pieces (hello/world, tie pair ab/bc, UTF-8, <|sys|>).
  subroutine ft_gen_synthetic_spm_gguf(path, is_le, status)
    character(len=*), intent(in) :: path
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    character(len=3), parameter :: SP = achar(226) // achar(150) // achar(129)
    character(len=2), parameter :: E_ACUTE = achar(195) // achar(169)
    integer(int32), parameter :: N_EXTRA = 28_int32
    integer(int64), parameter :: N_VOCAB = 259_int64 + int(N_EXTRA, int64)
    character(len=16), parameter :: HEX = "0123456789ABCDEF"
    type(ft_byte_builder_t) :: b
    character(len=6) :: hex_tok
    integer(int32) :: byte_i, hi, lo
    real(real32) :: extra_scores(N_EXTRA)
    integer(int32) :: extra_types(N_EXTRA)
    integer :: i

    call ft_buf_init(b, 16384_int64)
    ! 0 tensors, 9 metadata KVs (vocab-only GGUF, like ggml-vocab-llama-spm.gguf)
    call append_gguf_header(b, 3_int64, 0_int64, 9_int64, is_le)

    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "llama", is_le)
    call append_kv_header(b, "tokenizer.ggml.model", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "llama", is_le)
    call append_kv_header(b, "tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 0_int64, is_le)
    call append_kv_header(b, "tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 1_int64, is_le)
    call append_kv_header(b, "tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 2_int64, is_le)
    call append_kv_header(b, "tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, is_le)
    call ft_buf_append_byte(b, 1_int8)

    ! tokenizer.ggml.tokens (287 strings)
    call append_kv_header(b, "tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), is_le)
    call ft_buf_append_i64(b, N_VOCAB, is_le)
    call ft_buf_append_string(b, "<unk>", is_le)
    call ft_buf_append_string(b, "<s>", is_le)
    call ft_buf_append_string(b, "</s>", is_le)
    do byte_i = 0_int32, 255_int32
      hi = ishft(byte_i, -4) + 1_int32
      lo = iand(byte_i, 15_int32) + 1_int32
      hex_tok = "<0x" // HEX(hi:hi) // HEX(lo:lo) // ">"
      call ft_buf_append_string(b, hex_tok, is_le)
    end do
    ! Extra tokens 259..286 (0-based IDs)
    call ft_buf_append_string(b, SP, is_le)                ! 259: "▁"
    call ft_buf_append_string(b, "h", is_le)               ! 260
    call ft_buf_append_string(b, "e", is_le)               ! 261
    call ft_buf_append_string(b, "l", is_le)               ! 262
    call ft_buf_append_string(b, "o", is_le)               ! 263
    call ft_buf_append_string(b, "w", is_le)               ! 264
    call ft_buf_append_string(b, "r", is_le)               ! 265
    call ft_buf_append_string(b, "d", is_le)               ! 266
    call ft_buf_append_string(b, SP // "h", is_le)         ! 267
    call ft_buf_append_string(b, SP // "he", is_le)        ! 268
    call ft_buf_append_string(b, SP // "hel", is_le)       ! 269
    call ft_buf_append_string(b, SP // "hell", is_le)      ! 270
    call ft_buf_append_string(b, SP // "hello", is_le)     ! 271
    call ft_buf_append_string(b, SP // "w", is_le)         ! 272
    call ft_buf_append_string(b, SP // "wo", is_le)        ! 273
    call ft_buf_append_string(b, SP // "wor", is_le)       ! 274
    call ft_buf_append_string(b, SP // "worl", is_le)      ! 275
    call ft_buf_append_string(b, SP // "world", is_le)     ! 276
    call ft_buf_append_string(b, "a", is_le)               ! 277
    call ft_buf_append_string(b, "b", is_le)               ! 278
    call ft_buf_append_string(b, "c", is_le)               ! 279
    call ft_buf_append_string(b, "ab", is_le)              ! 280 (tie score -1.0)
    call ft_buf_append_string(b, "bc", is_le)              ! 281 (tie score -1.0)
    call ft_buf_append_string(b, SP // "a", is_le)         ! 282 (lower score -5.0)
    call ft_buf_append_string(b, E_ACUTE, is_le)           ! 283: UTF-8 U+00E9
    call ft_buf_append_string(b, SP // E_ACUTE, is_le)     ! 284: "▁" + U+00E9
    call ft_buf_append_string(b, "<|sys|>", is_le)         ! 285: CONTROL special
    call ft_buf_append_string(b, "!", is_le)               ! 286

    ! tokenizer.ggml.scores (287 f32s)
    call append_kv_header(b, "tokenizer.ggml.scores", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_FLOAT32, int64), is_le)
    call ft_buf_append_i64(b, N_VOCAB, is_le)
    call ft_buf_append_f32(b, 0.0_real32, is_le)
    call ft_buf_append_f32(b, 0.0_real32, is_le)
    call ft_buf_append_f32(b, 0.0_real32, is_le)
    do byte_i = 0_int32, 255_int32
      call ft_buf_append_f32(b, 0.0_real32, is_le)
    end do
    extra_scores = [ &
      -10.0_real32, -10.0_real32, -10.0_real32, -10.0_real32, -10.0_real32, &
      -10.0_real32, -10.0_real32, -10.0_real32, &
      -4.0_real32, -3.0_real32, -2.0_real32, -1.5_real32, -0.5_real32, &
      -4.0_real32, -3.0_real32, -2.0_real32, -1.5_real32, -0.5_real32, &
      -10.0_real32, -10.0_real32, -10.0_real32, &
      -1.0_real32, -1.0_real32, -5.0_real32, &
      -8.0_real32, -2.0_real32, 0.0_real32, -10.0_real32 ]
    do i = 1, N_EXTRA
      call ft_buf_append_f32(b, extra_scores(i), is_le)
    end do

    ! tokenizer.ggml.token_type (287 i32s)
    call append_kv_header(b, "tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_INT32, int64), is_le)
    call ft_buf_append_i64(b, N_VOCAB, is_le)
    call ft_buf_append_i32(b, 2_int32, is_le) ! UNKNOWN
    call ft_buf_append_i32(b, 3_int32, is_le) ! CONTROL <s>
    call ft_buf_append_i32(b, 3_int32, is_le) ! CONTROL </s>
    do byte_i = 0_int32, 255_int32
      call ft_buf_append_i32(b, 6_int32, is_le) ! BYTE
    end do
    extra_types = 1_int32 ! NORMAL
    extra_types(27) = 3_int32 ! <|sys|> CONTROL
    do i = 1, N_EXTRA
      call ft_buf_append_i32(b, extra_types(i), is_le)
    end do

    call ft_buf_pad_to(b, 32_int64)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_spm_gguf

  !> Write a truncated copy of src_path containing exactly new_len bytes.
  subroutine ft_fixture_truncate_file(src_path, dst_path, new_len, status)
    character(len=*), intent(in) :: src_path, dst_path
    integer(int64), intent(in) :: new_len
    type(ft_status_t), intent(out) :: status
    integer :: u_in, u_out, ios
    integer(int64) :: sz
    integer(int8), allocatable :: buf(:)

    status = ft_status_ok()
    if (new_len < 0_int64) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "negative truncation length")
      return
    end if

    open (newunit=u_in, file=src_path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open source fixture: " // trim(src_path))
      return
    end if
    inquire (unit=u_in, size=sz, iostat=ios)
    if (ios /= 0 .or. new_len > sz) then
      close (u_in)
      status = ft_status_err(FT_ERR_INVALID_ARG, "truncation length exceeds file size")
      return
    end if

    if (new_len > 0_int64) then
      allocate (buf(new_len))
      read (u_in, iostat=ios) buf(1:new_len)
      if (ios /= 0) then
        close (u_in)
        deallocate (buf)
        status = ft_status_err(FT_ERR_IO, "read error while truncating fixture")
        return
      end if
    end if
    close (u_in)

    open (newunit=u_out, file=dst_path, access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      if (allocated(buf)) deallocate (buf)
      status = ft_status_err(FT_ERR_IO, "cannot open truncated output: " // trim(dst_path))
      return
    end if
    if (new_len > 0_int64) write (u_out, iostat=ios) buf(1:new_len)
    close (u_out)
    if (allocated(buf)) deallocate (buf)
    if (ios /= 0) status = ft_status_err(FT_ERR_IO, "write error while truncating fixture")
  end subroutine ft_fixture_truncate_file

  !> Write a mutated copy of src_path with patch_bytes overwritten at 0-based offset0.
  subroutine ft_fixture_patch_file(src_path, dst_path, offset0, patch_bytes, status)
    character(len=*), intent(in) :: src_path, dst_path
    integer(int64), intent(in) :: offset0
    integer(int8), contiguous, intent(in) :: patch_bytes(:)
    type(ft_status_t), intent(out) :: status
    integer :: u_in, u_out, ios
    integer(int64) :: sz, plen
    integer(int8), allocatable :: buf(:)

    status = ft_status_ok()
    plen = size(patch_bytes, kind=int64)
    if (offset0 < 0_int64 .or. plen < 0_int64) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "negative patch offset or length")
      return
    end if

    open (newunit=u_in, file=src_path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open source fixture: " // trim(src_path))
      return
    end if
    inquire (unit=u_in, size=sz, iostat=ios)
    if (ios /= 0 .or. offset0 + plen > sz) then
      close (u_in)
      status = ft_status_err(FT_ERR_INVALID_ARG, "patch extends past file size")
      return
    end if

    allocate (buf(sz))
    read (u_in, iostat=ios) buf(1:sz)
    close (u_in)
    if (ios /= 0) then
      deallocate (buf)
      status = ft_status_err(FT_ERR_IO, "read error while patching fixture")
      return
    end if

    if (plen > 0_int64) then
      buf(offset0 + 1_int64:offset0 + plen) = patch_bytes(1:plen)
    end if

    open (newunit=u_out, file=dst_path, access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      deallocate (buf)
      status = ft_status_err(FT_ERR_IO, "cannot open patched output: " // trim(dst_path))
      return
    end if
    write (u_out, iostat=ios) buf(1:sz)
    close (u_out)
    deallocate (buf)
    if (ios /= 0) status = ft_status_err(FT_ERR_IO, "write error while patching fixture")
  end subroutine ft_fixture_patch_file

end module ft_fixture_gen
