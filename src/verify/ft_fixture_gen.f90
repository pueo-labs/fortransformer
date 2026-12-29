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
                     GGUF_TYPE_FLOAT64, GGML_TYPE_F32, GGML_TYPE_F16, &
                     GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, &
                     GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1
  use ft_f16, only: ft_f16_encode_bytes, ft_bf16_encode_bytes
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          ft_quantize_q8_0_bytes_ref, ft_quantize_q4_0_bytes_ref
  use ft_lowbit_ref, only: FT_Q5_1_BYTES, ft_pack_q5_1_block_ref, &
                           FT_Q3_K_BYTES, FT_IQ4_XS_BYTES, FT_QK4_NL, FT_IQ4_NL_BYTES, &
                           ft_pack_q3_k_block_ref, ft_pack_iq4_xs_block_ref, ft_pack_iq4_nl_block_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_pack_q4_k_block_ref, ft_pack_q5_k_block_ref, &
                            ft_pack_q6_k_block_ref
  use ft_bpe, only: ft_bpe_encode_bytes
  implicit none
  private

  public :: ft_byte_builder_t
  public :: ft_buf_init, ft_buf_free, ft_buf_append_byte, ft_buf_append_bytes, &
            ft_buf_append_u16, ft_buf_append_i16, ft_buf_append_u32, &
            ft_buf_append_i32, ft_buf_append_i64, ft_buf_append_f32, &
            ft_buf_append_f64, ft_buf_append_string, ft_buf_pad_to, &
            ft_buf_write_file
  public :: ft_gen_adapter_gguf
  public :: ft_gen_synthetic_gguf_all_types, ft_gen_synthetic_gguf_tight, &
            ft_gen_synthetic_split_pair, ft_gen_synthetic_spm_gguf, &
            ft_gen_synthetic_bpe_gguf, ft_gen_synthetic_qwen2_gguf, &
            ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_llama_quant_gguf, &
            ft_gen_synthetic_llama_split_f32_gguf, ft_gen_synthetic_moe_gguf, &
            ft_gen_synthetic_qwen35_gguf, &
            ft_gen_synthetic_qwen35moe_gguf, &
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

  !> Append the 9 synthetic SentencePiece tokenizer KVs (287 tokens).
  subroutine append_synthetic_spm_kvs(b, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    logical, intent(in) :: is_le
    character(len=3), parameter :: SP = char(226) // char(150) // char(129)
    character(len=2), parameter :: E_ACUTE = char(195) // char(169)
    integer(int32), parameter :: N_EXTRA = 28_int32
    integer(int64), parameter :: N_VOCAB = 259_int64 + int(N_EXTRA, int64)
    character(len=16), parameter :: HEX = "0123456789ABCDEF"
    character(len=6) :: hex_tok
    integer(int32) :: byte_i, hi, lo
    real(real32) :: extra_scores(N_EXTRA)
    integer(int32) :: extra_types(N_EXTRA)
    integer :: i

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
    call ft_buf_append_string(b, SP, is_le)
    call ft_buf_append_string(b, "h", is_le)
    call ft_buf_append_string(b, "e", is_le)
    call ft_buf_append_string(b, "l", is_le)
    call ft_buf_append_string(b, "o", is_le)
    call ft_buf_append_string(b, "w", is_le)
    call ft_buf_append_string(b, "r", is_le)
    call ft_buf_append_string(b, "d", is_le)
    call ft_buf_append_string(b, SP // "h", is_le)
    call ft_buf_append_string(b, SP // "he", is_le)
    call ft_buf_append_string(b, SP // "hel", is_le)
    call ft_buf_append_string(b, SP // "hell", is_le)
    call ft_buf_append_string(b, SP // "hello", is_le)
    call ft_buf_append_string(b, SP // "w", is_le)
    call ft_buf_append_string(b, SP // "wo", is_le)
    call ft_buf_append_string(b, SP // "wor", is_le)
    call ft_buf_append_string(b, SP // "worl", is_le)
    call ft_buf_append_string(b, SP // "world", is_le)
    call ft_buf_append_string(b, "a", is_le)
    call ft_buf_append_string(b, "b", is_le)
    call ft_buf_append_string(b, "c", is_le)
    call ft_buf_append_string(b, "ab", is_le)
    call ft_buf_append_string(b, "bc", is_le)
    call ft_buf_append_string(b, SP // "a", is_le)
    call ft_buf_append_string(b, E_ACUTE, is_le)
    call ft_buf_append_string(b, SP // E_ACUTE, is_le)
    call ft_buf_append_string(b, "<|sys|>", is_le)
    call ft_buf_append_string(b, "!", is_le)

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

    call append_kv_header(b, "tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_INT32, int64), is_le)
    call ft_buf_append_i64(b, N_VOCAB, is_le)
    call ft_buf_append_i32(b, 2_int32, is_le)
    call ft_buf_append_i32(b, 3_int32, is_le)
    call ft_buf_append_i32(b, 3_int32, is_le)
    do byte_i = 0_int32, 255_int32
      call ft_buf_append_i32(b, 6_int32, is_le)
    end do
    extra_types = 1_int32
    extra_types(27) = 3_int32
    do i = 1, N_EXTRA
      call ft_buf_append_i32(b, extra_types(i), is_le)
    end do
  end subroutine append_synthetic_spm_kvs

  !> Build a valid miniature GGUF v3 file with a complete SentencePiece vocab:
  !>   0=<unk>, 1=<s>, 2=</s>, 3..258=<0x00>..<0xFF> byte fallbacks,
  !>   259..286=subword pieces (hello/world, tie pair ab/bc, UTF-8, <|sys|>).
  subroutine ft_gen_synthetic_spm_gguf(path, is_le, status)
    character(len=*), intent(in) :: path
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    type(ft_byte_builder_t) :: b

    call ft_buf_init(b, 16384_int64)
    call append_gguf_header(b, 3_int64, 0_int64, 9_int64, is_le)
    call append_synthetic_spm_kvs(b, is_le)
    call ft_buf_pad_to(b, 32_int64)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_spm_gguf

  !> Deterministic pseudo-random weight in [-scale, +scale] from integer indices.
  pure function det_weight(tag, i, j, scale_val) result(w)
    integer, intent(in) :: tag, i, j
    real(real32), intent(in) :: scale_val
    real(real32) :: w
    integer(int64) :: h

    h = int(tag, int64) * 1000003_int64 + int(i, int64) * 9176_int64 + int(j, int64) * 104729_int64
    h = iand(ieor(h, ishft(h, -11)), 16777215_int64)
    h = iand(ishft(h * 2654435761_int64, -16), 65535_int64)
    w = (real(h, real32) / 32767.5_real32 - 1.0_real32) * scale_val
  end function det_weight

  !> Build a complete, valid miniature F32 Llama GGUF v3 model (287-token SPM vocab)
  !> for 100% offline Wave 3 testing.
  !> When expand_kv_g > 1, writes n_kv_heads * expand_kv_g KV heads where each head
  !> block of d_h columns in wk/wv is repeated expand_kv_g times (exact GQA twin test).
  !> When copy_embd_to_out is true (and tied is false), output.weight equals token_embd.
  subroutine ft_gen_synthetic_llama_f32_gguf(path, n_layers, n_embd, n_heads, n_kv_heads, &
                                             n_ff, n_ctx, is_le, tied, status, &
                                             expand_kv_g, copy_embd_to_out)
    character(len=*), intent(in) :: path
    integer, intent(in) :: n_layers, n_embd, n_heads, n_kv_heads, n_ff, n_ctx
    logical, intent(in) :: is_le, tied
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: expand_kv_g
    logical, intent(in), optional :: copy_embd_to_out
    integer, parameter :: N_VOCAB = 287
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    integer :: g_exp, kv_file, d_h, q_dim, kv_dim_file, n_tensors, l, i, j, kvh_src, rep, col
    integer(int64) :: rel_off, nbytes, kv_count
    logical :: tie_copy
    character(len=32) :: lnum
    character(len=:), allocatable :: pfx

    g_exp = 1
    if (present(expand_kv_g)) g_exp = max(1, expand_kv_g)
    tie_copy = .false.
    if (present(copy_embd_to_out)) tie_copy = copy_embd_to_out

    if (n_layers <= 0 .or. n_embd <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. &
        n_ff <= 0 .or. n_ctx <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic Llama model dimensions")
      return
    end if
    if (mod(n_embd, n_heads) /= 0 .or. mod(n_heads, n_kv_heads) /= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic Llama model dimensions")
      return
    end if

    kv_file = n_kv_heads * g_exp
    d_h = n_embd / n_heads
    q_dim = n_heads * d_h
    kv_dim_file = kv_file * d_h

    if (tied) then
      n_tensors = 2 + 9 * n_layers
    else
      n_tensors = 3 + 9 * n_layers
    end if
    kv_count = 19_int64 ! 9 SPM KVs + 10 Llama/general KVs

    call ft_buf_init(b, 131072_int64)
    call append_gguf_header(b, 3_int64, int(n_tensors, int64), kv_count, is_le)

    call append_synthetic_spm_kvs(b, is_le)

    call append_kv_header(b, "general.name", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "fortransformer-mini-llama-f32", is_le)
    call append_kv_header(b, "general.alignment", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, ALIGN, is_le)
    call append_kv_header(b, "llama.context_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ctx, int64), is_le)
    call append_kv_header(b, "llama.embedding_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_embd, int64), is_le)
    call append_kv_header(b, "llama.block_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_layers, int64), is_le)
    call append_kv_header(b, "llama.feed_forward_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ff, int64), is_le)
    call append_kv_header(b, "llama.attention.head_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_heads, int64), is_le)
    call append_kv_header(b, "llama.attention.head_count_kv", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(kv_file, int64), is_le)
    call append_kv_header(b, "llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 1.0e-5_real32, is_le)
    call append_kv_header(b, "llama.rope.freq_base", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 10000.0_real32, is_le)

    ! Tensor info directory
    rel_off = 0_int64
    call add_tinfo_2d(b, "token_embd.weight", n_embd, N_VOCAB, rel_off, ALIGN, is_le)
    call add_tinfo_1d(b, "output_norm.weight", n_embd, rel_off, ALIGN, is_le)
    if (.not. tied) then
      call add_tinfo_2d(b, "output.weight", n_embd, N_VOCAB, rel_off, ALIGN, is_le)
    end if
    do l = 0, n_layers - 1
      write (lnum, '(i0)') l
      pfx = "blk." // trim(lnum) // "."
      call add_tinfo_1d(b, pfx // "attn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_q.weight", n_embd, q_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_k.weight", n_embd, kv_dim_file, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_v.weight", n_embd, kv_dim_file, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_output.weight", q_dim, n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "ffn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_gate.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_up.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_down.weight", n_ff, n_embd, rel_off, ALIGN, is_le)
    end do

    call ft_buf_pad_to(b, ALIGN)

    ! Tensor payloads (matching exact order and alignment above)
    ! token_embd.weight(n_embd, N_VOCAB)
    do j = 1, N_VOCAB
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(11, i, j, 0.35_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, ALIGN)

    ! output_norm.weight(n_embd)
    do i = 1, n_embd
      call ft_buf_append_f32(b, 1.0_real32 + det_weight(13, i, 1, 0.15_real32), is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    if (.not. tied) then
      do j = 1, N_VOCAB
        do i = 1, n_embd
          if (tie_copy) then
            call ft_buf_append_f32(b, det_weight(11, i, j, 0.35_real32), is_le)
          else
            call ft_buf_append_f32(b, det_weight(17, i, j, 0.30_real32), is_le)
          end if
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)
    end if

    do l = 0, n_layers - 1
      ! attn_norm
      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(100 + l * 10 + 1, i, 1, 0.15_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! attn_q(n_embd, q_dim)
      do j = 1, q_dim
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(100 + l * 10 + 2, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! attn_k(n_embd, kv_dim_file) with optional exact G-fold KV head duplication
      do kvh_src = 1, n_kv_heads
        do rep = 1, g_exp
          do j = 1, d_h
            col = (kvh_src - 1) * d_h + j
            do i = 1, n_embd
              call ft_buf_append_f32(b, det_weight(100 + l * 10 + 3, i, col, 0.25_real32), is_le)
            end do
          end do
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! attn_v(n_embd, kv_dim_file) with optional exact G-fold KV head duplication
      do kvh_src = 1, n_kv_heads
        do rep = 1, g_exp
          do j = 1, d_h
            col = (kvh_src - 1) * d_h + j
            do i = 1, n_embd
              call ft_buf_append_f32(b, det_weight(100 + l * 10 + 4, i, col, 0.25_real32), is_le)
            end do
          end do
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! attn_output(q_dim, n_embd)
      do j = 1, n_embd
        do i = 1, q_dim
          call ft_buf_append_f32(b, det_weight(100 + l * 10 + 5, i, j, 0.22_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! ffn_norm
      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(100 + l * 10 + 6, i, 1, 0.15_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! ffn_gate(n_embd, n_ff)
      do j = 1, n_ff
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(100 + l * 10 + 7, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! ffn_up(n_embd, n_ff)
      do j = 1, n_ff
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(100 + l * 10 + 8, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! ffn_down(n_ff, n_embd)
      do j = 1, n_embd
        do i = 1, n_ff
          call ft_buf_append_f32(b, det_weight(100 + l * 10 + 9, i, j, 0.20_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)
    end do

    nbytes = b%len
    if (nbytes <= 0_int64) then
      status = ft_status_err(FT_ERR_IO, "empty synthetic model buffer")
      call ft_buf_free(b)
      return
    end if
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_llama_f32_gguf

  !> Build a valid 2-shard split F32 Llama GGUF v3 model (<prefix>-00001-of-00002.gguf
  !> and <prefix>-00002-of-00002.gguf) with identical weights to
  !> ft_gen_synthetic_llama_f32_gguf (untied, n_layers >= 2).
  subroutine ft_gen_synthetic_llama_split_f32_gguf(prefix, n_layers, n_embd, n_heads, n_kv_heads, &
                                                   n_ff, n_ctx, is_le, status)
    character(len=*), intent(in) :: prefix
    integer, intent(in) :: n_layers, n_embd, n_heads, n_kv_heads, n_ff, n_ctx
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    integer, parameter :: N_VOCAB = 287
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    integer :: d_h, q_dim, kv_dim, split_l, n_t1, n_t2, n_tot, l, i, j
    integer(int64) :: rel_off
    character(len=32) :: lnum
    character(len=:), allocatable :: pfx

    if (n_layers < 2 .or. n_embd <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. &
        n_ff <= 0 .or. n_ctx <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid split synthetic Llama dimensions")
      return
    end if
    if (mod(n_embd, n_heads) /= 0 .or. mod(n_heads, n_kv_heads) /= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid split synthetic Llama dimensions")
      return
    end if

    d_h = n_embd / n_heads
    q_dim = n_heads * d_h
    kv_dim = n_kv_heads * d_h
    split_l = n_layers / 2
    n_t1 = 1 + 9 * split_l
    n_t2 = 2 + 9 * (n_layers - split_l)
    n_tot = n_t1 + n_t2

    ! Shard 1 of 2: metadata + token_embd + first split_l layers
    call ft_buf_init(b, 131072_int64)
    call append_gguf_header(b, 3_int64, int(n_t1, int64), 22_int64, is_le)
    call append_synthetic_spm_kvs(b, is_le)
    call append_kv_header(b, "general.name", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "fortransformer-mini-llama-f32", is_le)
    call append_kv_header(b, "general.alignment", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, ALIGN, is_le)
    call append_kv_header(b, "split.no", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 0_int32, is_le)
    call append_kv_header(b, "split.count", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 2_int32, is_le)
    call append_kv_header(b, "split.tensors.count", GGUF_TYPE_INT32, is_le)
    call ft_buf_append_i32(b, int(n_tot, int32), is_le)
    call append_kv_header(b, "llama.context_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ctx, int64), is_le)
    call append_kv_header(b, "llama.embedding_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_embd, int64), is_le)
    call append_kv_header(b, "llama.block_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_layers, int64), is_le)
    call append_kv_header(b, "llama.feed_forward_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ff, int64), is_le)
    call append_kv_header(b, "llama.attention.head_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_heads, int64), is_le)
    call append_kv_header(b, "llama.attention.head_count_kv", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_kv_heads, int64), is_le)
    call append_kv_header(b, "llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 1.0e-5_real32, is_le)
    call append_kv_header(b, "llama.rope.freq_base", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 10000.0_real32, is_le)

    rel_off = 0_int64
    call add_tinfo_2d(b, "token_embd.weight", n_embd, N_VOCAB, rel_off, ALIGN, is_le)
    do l = 0, split_l - 1
      write (lnum, '(i0)') l
      pfx = "blk." // trim(lnum) // "."
      call add_tinfo_1d(b, pfx // "attn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_q.weight", n_embd, q_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_k.weight", n_embd, kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_v.weight", n_embd, kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_output.weight", q_dim, n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "ffn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_gate.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_up.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_down.weight", n_ff, n_embd, rel_off, ALIGN, is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    do j = 1, N_VOCAB
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(11, i, j, 0.35_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, ALIGN)
    do l = 0, split_l - 1
      call append_llama_layer_f32(b, l, n_embd, q_dim, kv_dim, n_ff, ALIGN, is_le)
    end do
    call ft_buf_write_file(b, trim(prefix) // "-00001-of-00002.gguf", status)
    call ft_buf_free(b)
    if (.not. ft_is_ok(status)) return

    ! Shard 2 of 2: remaining layers + output_norm + output
    call ft_buf_init(b, 131072_int64)
    call append_gguf_header(b, 3_int64, int(n_t2, int64), 4_int64, is_le)
    call append_kv_header(b, "general.alignment", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, ALIGN, is_le)
    call append_kv_header(b, "split.no", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 1_int32, is_le)
    call append_kv_header(b, "split.count", GGUF_TYPE_UINT16, is_le)
    call ft_buf_append_u16(b, 2_int32, is_le)
    call append_kv_header(b, "split.tensors.count", GGUF_TYPE_INT32, is_le)
    call ft_buf_append_i32(b, int(n_tot, int32), is_le)

    rel_off = 0_int64
    do l = split_l, n_layers - 1
      write (lnum, '(i0)') l
      pfx = "blk." // trim(lnum) // "."
      call add_tinfo_1d(b, pfx // "attn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_q.weight", n_embd, q_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_k.weight", n_embd, kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_v.weight", n_embd, kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_output.weight", q_dim, n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "ffn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_gate.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_up.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_down.weight", n_ff, n_embd, rel_off, ALIGN, is_le)
    end do
    call add_tinfo_1d(b, "output_norm.weight", n_embd, rel_off, ALIGN, is_le)
    call add_tinfo_2d(b, "output.weight", n_embd, N_VOCAB, rel_off, ALIGN, is_le)
    call ft_buf_pad_to(b, ALIGN)

    do l = split_l, n_layers - 1
      call append_llama_layer_f32(b, l, n_embd, q_dim, kv_dim, n_ff, ALIGN, is_le)
    end do
    do i = 1, n_embd
      call ft_buf_append_f32(b, 1.0_real32 + det_weight(13, i, 1, 0.15_real32), is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)
    do j = 1, N_VOCAB
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(17, i, j, 0.30_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, ALIGN)
    call ft_buf_write_file(b, trim(prefix) // "-00002-of-00002.gguf", status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_llama_split_f32_gguf

  subroutine append_llama_layer_f32(b, l, n_embd, q_dim, kv_dim, n_ff, align, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    integer, intent(in) :: l, n_embd, q_dim, kv_dim, n_ff
    integer(int64), intent(in) :: align
    logical, intent(in) :: is_le
    integer :: i, j

    do i = 1, n_embd
      call ft_buf_append_f32(b, 1.0_real32 + det_weight(100 + l * 10 + 1, i, 1, 0.15_real32), is_le)
    end do
    call ft_buf_pad_to(b, align)
    do j = 1, q_dim
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(100 + l * 10 + 2, i, j, 0.25_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, align)
    do j = 1, kv_dim
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(100 + l * 10 + 3, i, j, 0.25_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, align)
    do j = 1, kv_dim
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(100 + l * 10 + 4, i, j, 0.25_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, align)
    do j = 1, n_embd
      do i = 1, q_dim
        call ft_buf_append_f32(b, det_weight(100 + l * 10 + 5, i, j, 0.22_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, align)
    do i = 1, n_embd
      call ft_buf_append_f32(b, 1.0_real32 + det_weight(100 + l * 10 + 6, i, 1, 0.15_real32), is_le)
    end do
    call ft_buf_pad_to(b, align)
    do j = 1, n_ff
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(100 + l * 10 + 7, i, j, 0.25_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, align)
    do j = 1, n_ff
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(100 + l * 10 + 8, i, j, 0.25_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, align)
    do j = 1, n_embd
      do i = 1, n_ff
        call ft_buf_append_f32(b, det_weight(100 + l * 10 + 9, i, j, 0.20_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, align)
  end subroutine append_llama_layer_f32

  subroutine add_tinfo_1d(b, name, n0, rel_off, align, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0
    integer(int64), intent(inout) :: rel_off
    integer(int64), intent(in) :: align
    logical, intent(in) :: is_le
    integer(int64) :: dims(1), nb, next_off
    logical :: ok

    dims(1) = int(n0, int64)
    call append_tensor_header(b, name, dims, GGML_TYPE_F32, rel_off, is_le)
    nb = 4_int64 * dims(1)
    call ft_align_up_i64(rel_off + nb, align, next_off, ok)
    if (ok) rel_off = next_off
  end subroutine add_tinfo_1d

  !> With trailing, the shape is written as [n0, n1, 1, 1].
  subroutine add_tinfo_2d(b, name, n0, n1, rel_off, align, is_le, trailing)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1
    integer(int64), intent(inout) :: rel_off
    integer(int64), intent(in) :: align
    logical, intent(in) :: is_le
    logical, intent(in), optional :: trailing
    integer(int64) :: dims(4), nb, next_off
    integer :: n_dims
    logical :: ok

    dims = [int(n0, int64), int(n1, int64), 1_int64, 1_int64]
    n_dims = 2
    if (present(trailing)) n_dims = merge(4, 2, trailing)
    call append_tensor_header(b, name, dims(1:n_dims), GGML_TYPE_F32, rel_off, is_le)
    nb = 4_int64 * dims(1) * dims(2)
    call ft_align_up_i64(rel_off + nb, align, next_off, ok)
    if (ok) rel_off = next_off
  end subroutine add_tinfo_2d

  subroutine add_tinfo_2d_typed(b, name, n0, n1, gtype, rel_off, align, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1
    integer(int32), intent(in) :: gtype
    integer(int64), intent(inout) :: rel_off
    integer(int64), intent(in) :: align
    logical, intent(in) :: is_le
    integer(int64) :: dims(2), nb, next_off
    logical :: ok

    dims(1) = int(n0, int64)
    dims(2) = int(n1, int64)
    call append_tensor_header(b, name, dims, gtype, rel_off, is_le)
    select case (gtype)
    case (GGML_TYPE_F16, GGML_TYPE_BF16)
      nb = 2_int64 * dims(1) * dims(2)
    case (GGML_TYPE_Q8_0)
      nb = int(n0 / FT_QK8_0, int64) * int(FT_Q8_0_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q4_0)
      nb = int(n0 / FT_QK4_0, int64) * int(FT_Q4_0_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q4_K)
      nb = int(n0 / FT_QK_K, int64) * int(FT_Q4_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q5_K)
      nb = int(n0 / FT_QK_K, int64) * int(FT_Q5_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q6_K)
      nb = int(n0 / FT_QK_K, int64) * int(FT_Q6_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q3_K)
      nb = int(n0 / FT_QK_K, int64) * int(FT_Q3_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_IQ4_XS)
      nb = int(n0 / FT_QK_K, int64) * int(FT_IQ4_XS_BYTES, int64) * dims(2)
    case (GGML_TYPE_IQ4_NL)
      nb = int(n0 / FT_QK4_NL, int64) * int(FT_IQ4_NL_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q5_1)
      nb = int(n0 / FT_QK4_NL, int64) * int(FT_Q5_1_BYTES, int64) * dims(2)
    case default
      nb = 4_int64 * dims(1) * dims(2)
    end select
    call ft_align_up_i64(rel_off + nb, align, next_off, ok)
    if (ok) rel_off = next_off
  end subroutine add_tinfo_2d_typed

  subroutine add_tinfo_3d_typed(b, name, n0, n1, n2, gtype, rel_off, align, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: name
    integer, intent(in) :: n0, n1, n2
    integer(int32), intent(in) :: gtype
    integer(int64), intent(inout) :: rel_off
    integer(int64), intent(in) :: align
    logical, intent(in) :: is_le
    integer(int64) :: dims(3), slice_b, nb, next_off
    logical :: ok

    dims(1) = int(n0, int64)
    dims(2) = int(n1, int64)
    dims(3) = int(n2, int64)
    call append_tensor_header(b, name, dims, gtype, rel_off, is_le)
    select case (gtype)
    case (GGML_TYPE_F16, GGML_TYPE_BF16)
      slice_b = 2_int64 * dims(1) * dims(2)
    case (GGML_TYPE_Q8_0)
      slice_b = int(n0 / FT_QK8_0, int64) * int(FT_Q8_0_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q4_0)
      slice_b = int(n0 / FT_QK4_0, int64) * int(FT_Q4_0_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q4_K)
      slice_b = int(n0 / FT_QK_K, int64) * int(FT_Q4_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q5_K)
      slice_b = int(n0 / FT_QK_K, int64) * int(FT_Q5_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q6_K)
      slice_b = int(n0 / FT_QK_K, int64) * int(FT_Q6_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q3_K)
      slice_b = int(n0 / FT_QK_K, int64) * int(FT_Q3_K_BYTES, int64) * dims(2)
    case (GGML_TYPE_IQ4_XS)
      slice_b = int(n0 / FT_QK_K, int64) * int(FT_IQ4_XS_BYTES, int64) * dims(2)
    case (GGML_TYPE_IQ4_NL)
      slice_b = int(n0 / FT_QK4_NL, int64) * int(FT_IQ4_NL_BYTES, int64) * dims(2)
    case (GGML_TYPE_Q5_1)
      slice_b = int(n0 / FT_QK4_NL, int64) * int(FT_Q5_1_BYTES, int64) * dims(2)
    case default
      slice_b = 4_int64 * dims(1) * dims(2)
    end select
    nb = slice_b * dims(3)
    call ft_align_up_i64(rel_off + nb, align, next_off, ok)
    if (ok) rel_off = next_off
  end subroutine add_tinfo_3d_typed

  subroutine append_col_typed(b, col_f32, n0, gtype, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    real(real32), contiguous, intent(in) :: col_f32(:)
    integer, intent(in) :: n0
    integer(int32), intent(in) :: gtype
    logical, intent(in) :: is_le
    integer(int8), allocatable :: qbuf(:)
    integer(int64) :: nb
    integer :: i

    select case (gtype)
    case (GGML_TYPE_F16)
      nb = 2_int64 * int(n0, int64)
      allocate (qbuf(nb))
      do i = 1, n0
        call ft_f16_encode_bytes(col_f32(i), qbuf, 2_int64 * int(i - 1, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_BF16)
      nb = 2_int64 * int(n0, int64)
      allocate (qbuf(nb))
      do i = 1, n0
        call ft_bf16_encode_bytes(col_f32(i), qbuf, 2_int64 * int(i - 1, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_Q8_0)
      nb = int(n0 / FT_QK8_0, int64) * int(FT_Q8_0_BYTES, int64)
      allocate (qbuf(nb))
      call ft_quantize_q8_0_bytes_ref(col_f32, n0, qbuf, 1_int64, is_le)
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_Q4_0)
      nb = int(n0 / FT_QK4_0, int64) * int(FT_Q4_0_BYTES, int64)
      allocate (qbuf(nb))
      call ft_quantize_q4_0_bytes_ref(col_f32, n0, qbuf, 1_int64, is_le)
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_Q4_K)
      nb = int(n0 / FT_QK_K, int64) * int(FT_Q4_K_BYTES, int64)
      allocate (qbuf(nb))
      do i = 0, n0 / FT_QK_K - 1
        call ft_pack_q4_k_block_ref(col_f32(i * FT_QK_K + 1:(i + 1) * FT_QK_K), &
                                    qbuf, int(i, int64) * int(FT_Q4_K_BYTES, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_Q5_K)
      nb = int(n0 / FT_QK_K, int64) * int(FT_Q5_K_BYTES, int64)
      allocate (qbuf(nb))
      do i = 0, n0 / FT_QK_K - 1
        call ft_pack_q5_k_block_ref(col_f32(i * FT_QK_K + 1:(i + 1) * FT_QK_K), &
                                    qbuf, int(i, int64) * int(FT_Q5_K_BYTES, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_Q6_K)
      nb = int(n0 / FT_QK_K, int64) * int(FT_Q6_K_BYTES, int64)
      allocate (qbuf(nb))
      do i = 0, n0 / FT_QK_K - 1
        call ft_pack_q6_k_block_ref(col_f32(i * FT_QK_K + 1:(i + 1) * FT_QK_K), &
                                    qbuf, int(i, int64) * int(FT_Q6_K_BYTES, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_Q3_K)
      allocate (qbuf(int(n0 / FT_QK_K, int64) * int(FT_Q3_K_BYTES, int64)))
      do i = 0, n0 / FT_QK_K - 1
        call ft_pack_q3_k_block_ref(col_f32(i * FT_QK_K + 1:(i + 1) * FT_QK_K), qbuf, &
                                    int(i, int64) * int(FT_Q3_K_BYTES, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_IQ4_XS)
      allocate (qbuf(int(n0 / FT_QK_K, int64) * int(FT_IQ4_XS_BYTES, int64)))
      do i = 0, n0 / FT_QK_K - 1
        call ft_pack_iq4_xs_block_ref(col_f32(i * FT_QK_K + 1:(i + 1) * FT_QK_K), qbuf, &
                                    int(i, int64) * int(FT_IQ4_XS_BYTES, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_IQ4_NL)
      allocate (qbuf(int(n0 / FT_QK4_NL, int64) * int(FT_IQ4_NL_BYTES, int64)))
      do i = 0, n0 / FT_QK4_NL - 1
        call ft_pack_iq4_nl_block_ref(col_f32(i * FT_QK4_NL + 1:(i + 1) * FT_QK4_NL), qbuf, &
                                    int(i, int64) * int(FT_IQ4_NL_BYTES, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case (GGML_TYPE_Q5_1)
      allocate (qbuf(int(n0 / FT_QK4_NL, int64) * int(FT_Q5_1_BYTES, int64)))
      do i = 0, n0 / FT_QK4_NL - 1
        call ft_pack_q5_1_block_ref(col_f32(i * FT_QK4_NL + 1:(i + 1) * FT_QK4_NL), qbuf, &
                                    int(i, int64) * int(FT_Q5_1_BYTES, int64) + 1_int64, is_le)
      end do
      call ft_buf_append_bytes(b, qbuf)
      deallocate (qbuf)
    case default
      do i = 1, n0
        call ft_buf_append_f32(b, col_f32(i), is_le)
      end do
    end select
  end subroutine append_col_typed

  !> Build a complete, valid miniature quantized Llama GGUF v3 model (287-token SPM vocab)
  !> supporting Q8_0, Q4_0, or mixed types (e.g. Q4_0 weights + Q8_0 output.weight, like
  !> stories15M Q4_0). Requires n_embd and n_ff to be multiples of 32.
  subroutine ft_gen_synthetic_llama_quant_gguf(path, n_layers, n_embd, n_heads, n_kv_heads, &
                                               n_ff, n_ctx, w_type, out_type, is_le, tied, &
                                               status, expand_kv_g)
    character(len=*), intent(in) :: path
    integer, intent(in) :: n_layers, n_embd, n_heads, n_kv_heads, n_ff, n_ctx
    integer(int32), intent(in) :: w_type, out_type
    logical, intent(in) :: is_le, tied
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: expand_kv_g
    integer, parameter :: N_VOCAB = 287
    integer(int32), parameter :: SUPER(*) = [GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS]
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    integer :: g_exp, kv_file, d_h, q_dim, kv_dim_file, n_tensors, l, i, j, kvh_src, rep, col
    integer(int64) :: rel_off, kv_count
    character(len=32) :: lnum
    character(len=:), allocatable :: pfx
    real(real32), allocatable :: col_emb(:), col_q(:), col_ff(:)

    g_exp = 1
    if (present(expand_kv_g)) g_exp = max(1, expand_kv_g)

    if (n_layers <= 0 .or. n_embd <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. &
        n_ff <= 0 .or. n_ctx <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid quantized synthetic Llama dimensions")
      return
    end if
    if (mod(n_embd, n_heads) /= 0 .or. mod(n_heads, n_kv_heads) /= 0 .or. &
        mod(n_embd, 32) /= 0 .or. mod(n_ff, 32) /= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid quantized synthetic Llama dimensions")
      return
    end if
    if (any(w_type == SUPER) .or. &
        any(out_type == SUPER)) then
      if (mod(n_embd, FT_QK_K) /= 0 .or. mod(n_ff, FT_QK_K) /= 0) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "K-quant synthetic dims must be multiples of 256")
        return
      end if
    end if

    kv_file = n_kv_heads * g_exp
    d_h = n_embd / n_heads
    q_dim = n_heads * d_h
    kv_dim_file = kv_file * d_h

    if (tied) then
      n_tensors = 2 + 9 * n_layers
    else
      n_tensors = 3 + 9 * n_layers
    end if
    kv_count = 19_int64

    call ft_buf_init(b, 131072_int64)
    call append_gguf_header(b, 3_int64, int(n_tensors, int64), kv_count, is_le)
    call append_synthetic_spm_kvs(b, is_le)

    call append_kv_header(b, "general.name", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "fortransformer-mini-llama-quant", is_le)
    call append_kv_header(b, "general.alignment", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, ALIGN, is_le)
    call append_kv_header(b, "llama.context_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ctx, int64), is_le)
    call append_kv_header(b, "llama.embedding_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_embd, int64), is_le)
    call append_kv_header(b, "llama.block_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_layers, int64), is_le)
    call append_kv_header(b, "llama.feed_forward_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ff, int64), is_le)
    call append_kv_header(b, "llama.attention.head_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_heads, int64), is_le)
    call append_kv_header(b, "llama.attention.head_count_kv", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(kv_file, int64), is_le)
    call append_kv_header(b, "llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 1.0e-5_real32, is_le)
    call append_kv_header(b, "llama.rope.freq_base", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 10000.0_real32, is_le)

    rel_off = 0_int64
    call add_tinfo_2d_typed(b, "token_embd.weight", n_embd, N_VOCAB, w_type, rel_off, ALIGN, is_le)
    call add_tinfo_1d(b, "output_norm.weight", n_embd, rel_off, ALIGN, is_le)
    if (.not. tied) then
      call add_tinfo_2d_typed(b, "output.weight", n_embd, N_VOCAB, out_type, rel_off, ALIGN, is_le)
    end if
    do l = 0, n_layers - 1
      write (lnum, '(i0)') l
      pfx = "blk." // trim(lnum) // "."
      call add_tinfo_1d(b, pfx // "attn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_q.weight", n_embd, q_dim, w_type, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_k.weight", n_embd, kv_dim_file, w_type, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_v.weight", n_embd, kv_dim_file, w_type, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_output.weight", q_dim, n_embd, w_type, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "ffn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "ffn_gate.weight", n_embd, n_ff, w_type, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "ffn_up.weight", n_embd, n_ff, w_type, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "ffn_down.weight", n_ff, n_embd, w_type, rel_off, ALIGN, is_le)
    end do

    call ft_buf_pad_to(b, ALIGN)

    allocate (col_emb(n_embd), col_q(q_dim), col_ff(n_ff))

    do j = 1, N_VOCAB
      do i = 1, n_embd
        col_emb(i) = det_weight(11, i, j, 0.35_real32)
      end do
      call append_col_typed(b, col_emb, n_embd, w_type, is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    do i = 1, n_embd
      call ft_buf_append_f32(b, 1.0_real32 + det_weight(13, i, 1, 0.15_real32), is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    if (.not. tied) then
      do j = 1, N_VOCAB
        do i = 1, n_embd
          col_emb(i) = det_weight(17, i, j, 0.30_real32)
        end do
        call append_col_typed(b, col_emb, n_embd, out_type, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)
    end if

    do l = 0, n_layers - 1
      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(100 + l * 10 + 1, i, 1, 0.15_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, q_dim
        do i = 1, n_embd
          col_emb(i) = det_weight(100 + l * 10 + 2, i, j, 0.25_real32)
        end do
        call append_col_typed(b, col_emb, n_embd, w_type, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do kvh_src = 1, n_kv_heads
        do rep = 1, g_exp
          do j = 1, d_h
            col = (kvh_src - 1) * d_h + j
            do i = 1, n_embd
              col_emb(i) = det_weight(100 + l * 10 + 3, i, col, 0.25_real32)
            end do
            call append_col_typed(b, col_emb, n_embd, w_type, is_le)
          end do
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      do kvh_src = 1, n_kv_heads
        do rep = 1, g_exp
          do j = 1, d_h
            col = (kvh_src - 1) * d_h + j
            do i = 1, n_embd
              col_emb(i) = det_weight(100 + l * 10 + 4, i, col, 0.25_real32)
            end do
            call append_col_typed(b, col_emb, n_embd, w_type, is_le)
          end do
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_embd
        do i = 1, q_dim
          col_q(i) = det_weight(100 + l * 10 + 5, i, j, 0.22_real32)
        end do
        call append_col_typed(b, col_q, q_dim, w_type, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(100 + l * 10 + 6, i, 1, 0.15_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_ff
        do i = 1, n_embd
          col_emb(i) = det_weight(100 + l * 10 + 7, i, j, 0.25_real32)
        end do
        call append_col_typed(b, col_emb, n_embd, w_type, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_ff
        do i = 1, n_embd
          col_emb(i) = det_weight(100 + l * 10 + 8, i, j, 0.25_real32)
        end do
        call append_col_typed(b, col_emb, n_embd, w_type, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_embd
        do i = 1, n_ff
          col_ff(i) = det_weight(100 + l * 10 + 9, i, j, 0.20_real32)
        end do
        call append_col_typed(b, col_ff, n_ff, w_type, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)
    end do

    deallocate (col_emb, col_q, col_ff)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_llama_quant_gguf

  !> Append 9 Byte-level BPE tokenizer KVs (285 tokens: 256 byte tokens, 22 merges, 7 specials).
  subroutine append_synthetic_bpe_kvs(b, pre_name, is_le)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: pre_name
    logical, intent(in) :: is_le
    integer(int64), parameter :: N_VOCAB = 285_int64
    integer(int64), parameter :: N_MERGES = 22_int64
    character(len=:), allocatable :: g_sp, s_tok
    integer(int32) :: bi

    g_sp = ft_bpe_encode_bytes(" ")

    call append_kv_header(b, "tokenizer.ggml.model", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "gpt2", is_le)
    call append_kv_header(b, "tokenizer.ggml.pre", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, pre_name, is_le)
    call append_kv_header(b, "tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 278_int64, is_le) ! <|endoftext|>
    call append_kv_header(b, "tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 280_int64, is_le) ! <|im_end|>
    call append_kv_header(b, "tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, 278_int64, is_le)
    call append_kv_header(b, "tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, is_le)
    call ft_buf_append_byte(b, 0_int8)

    ! tokenizer.ggml.tokens (285 strings)
    call append_kv_header(b, "tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), is_le)
    call ft_buf_append_i64(b, N_VOCAB, is_le)
    do bi = 0_int32, 255_int32
      s_tok = ft_bpe_encode_bytes(char(bi))
      call ft_buf_append_string(b, s_tok, is_le)
    end do
    ! 256..277 (22 merged tokens)
    call ft_buf_append_string(b, "he", is_le)                 ! 256
    call ft_buf_append_string(b, "ll", is_le)                 ! 257
    call ft_buf_append_string(b, "lo", is_le)                 ! 258
    call ft_buf_append_string(b, "hel", is_le)                ! 259
    call ft_buf_append_string(b, "hell", is_le)               ! 260
    call ft_buf_append_string(b, "hello", is_le)              ! 261
    call ft_buf_append_string(b, g_sp // "w", is_le)          ! 262
    call ft_buf_append_string(b, g_sp // "wo", is_le)         ! 263
    call ft_buf_append_string(b, g_sp // "wor", is_le)        ! 264
    call ft_buf_append_string(b, g_sp // "worl", is_le)       ! 265
    call ft_buf_append_string(b, g_sp // "world", is_le)      ! 266
    call ft_buf_append_string(b, "'t", is_le)                 ! 267
    call ft_buf_append_string(b, "ab", is_le)                 ! 268
    call ft_buf_append_string(b, "bc", is_le)                 ! 269
    call ft_buf_append_string(b, "us", is_le)                 ! 270
    call ft_buf_append_string(b, "er", is_le)                 ! 271
    call ft_buf_append_string(b, "user", is_le)               ! 272
    call ft_buf_append_string(b, "as", is_le)                 ! 273
    call ft_buf_append_string(b, "si", is_le)                 ! 274
    call ft_buf_append_string(b, "st", is_le)                 ! 275
    call ft_buf_append_string(b, "an", is_le)                 ! 276
    call ft_buf_append_string(b, "assistant", is_le)          ! 277 (merged in steps via vocab)
    ! 278..284 (7 special CONTROL tokens for ChatML and Llama-3)
    call ft_buf_append_string(b, "<|endoftext|>", is_le)      ! 278
    call ft_buf_append_string(b, "<|im_start|>", is_le)       ! 279
    call ft_buf_append_string(b, "<|im_end|>", is_le)         ! 280
    call ft_buf_append_string(b, "<|begin_of_text|>", is_le)  ! 281
    call ft_buf_append_string(b, "<|start_header_id|>", is_le)! 282
    call ft_buf_append_string(b, "<|end_header_id|>", is_le)  ! 283
    call ft_buf_append_string(b, "<|eot_id|>", is_le)         ! 284

    ! tokenizer.ggml.token_type (285 i32s)
    call append_kv_header(b, "tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_INT32, int64), is_le)
    call ft_buf_append_i64(b, N_VOCAB, is_le)
    do bi = 0_int32, 277_int32
      call ft_buf_append_i32(b, 1_int32, is_le) ! NORMAL
    end do
    do bi = 278_int32, 284_int32
      call ft_buf_append_i32(b, 3_int32, is_le) ! CONTROL
    end do

    ! tokenizer.ggml.merges (22 ranked pairs; rank 0 is highest priority)
    call append_kv_header(b, "tokenizer.ggml.merges", GGUF_TYPE_ARRAY, is_le)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), is_le)
    call ft_buf_append_i64(b, N_MERGES, is_le)
    call ft_buf_append_string(b, "h e", is_le)                ! rank 0 -> he
    call ft_buf_append_string(b, "he l", is_le)               ! rank 1 -> hel
    call ft_buf_append_string(b, "hel l", is_le)              ! rank 2 -> hell
    call ft_buf_append_string(b, "hell o", is_le)             ! rank 3 -> hello
    call ft_buf_append_string(b, g_sp // " w", is_le)         ! rank 4 -> Ġw
    call ft_buf_append_string(b, g_sp // "w o", is_le)        ! rank 5 -> Ġwo
    call ft_buf_append_string(b, g_sp // "wo r", is_le)       ! rank 6 -> Ġwor
    call ft_buf_append_string(b, g_sp // "wor l", is_le)      ! rank 7 -> Ġworl
    call ft_buf_append_string(b, g_sp // "worl d", is_le)     ! rank 8 -> Ġworld
    call ft_buf_append_string(b, "' t", is_le)                ! rank 9 -> 't
    call ft_buf_append_string(b, "b c", is_le)                ! rank 10 -> bc (beats ab!)
    call ft_buf_append_string(b, "a b", is_le)                ! rank 11 -> ab
    call ft_buf_append_string(b, "u s", is_le)                ! rank 12 -> us
    call ft_buf_append_string(b, "e r", is_le)                ! rank 13 -> er
    call ft_buf_append_string(b, "us er", is_le)              ! rank 14 -> user
    call ft_buf_append_string(b, "a s", is_le)                ! rank 15 -> as
    call ft_buf_append_string(b, "s i", is_le)                ! rank 16 -> si
    call ft_buf_append_string(b, "s t", is_le)                ! rank 17 -> st
    call ft_buf_append_string(b, "a n", is_le)                ! rank 18 -> an
    call ft_buf_append_string(b, "l l", is_le)                ! rank 19 -> ll
    call ft_buf_append_string(b, "l o", is_le)                ! rank 20 -> lo
    call ft_buf_append_string(b, "as si", is_le)              ! rank 21
  end subroutine append_synthetic_bpe_kvs

  !> Build a vocab-only synthetic Byte-level BPE GGUF v3 fixture (285 tokens).
  subroutine ft_gen_synthetic_bpe_gguf(path, pre_name, is_le, status)
    character(len=*), intent(in) :: path, pre_name
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    type(ft_byte_builder_t) :: b

    call ft_buf_init(b, 16384_int64)
    call append_gguf_header(b, 3_int64, 0_int64, 10_int64, is_le)
    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "qwen2", is_le)
    call append_synthetic_bpe_kvs(b, pre_name, is_le)
    call ft_buf_pad_to(b, 32_int64)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_bpe_gguf

  !> Build a complete miniature Qwen2 F32 GGUF v3 model (285-token BPE vocab,
  !> NEOX RoPE, tied embeddings, and attn_q/k/v.bias per layer).
  subroutine ft_gen_synthetic_qwen2_gguf(path, n_layers, n_embd, n_heads, n_kv_heads, &
                                         n_ff, n_ctx, is_le, status)
    character(len=*), intent(in) :: path
    integer, intent(in) :: n_layers, n_embd, n_heads, n_kv_heads, n_ff, n_ctx
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    integer, parameter :: N_VOCAB = 285
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    integer :: d_h, q_dim, kv_dim, n_tensors, l, i, j
    integer(int64) :: rel_off, kv_count
    character(len=32) :: lnum
    character(len=:), allocatable :: pfx

    if (n_layers <= 0 .or. n_embd <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. &
        n_ff <= 0 .or. n_ctx <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic Qwen2 dimensions")
      return
    end if
    if (mod(n_embd, n_heads) /= 0 .or. mod(n_heads, n_kv_heads) /= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic Qwen2 dimensions")
      return
    end if

    d_h = n_embd / n_heads
    q_dim = n_heads * d_h
    kv_dim = n_kv_heads * d_h
    ! Tied embeddings (token_embd + output_norm) + 12 tensors per layer (9 weights + 3 Q/K/V biases)
    n_tensors = 2 + 12 * n_layers
    kv_count = 20_int64 ! 1 arch + 9 BPE + 10 qwen2/general KVs

    call ft_buf_init(b, 131072_int64)
    call append_gguf_header(b, 3_int64, int(n_tensors, int64), kv_count, is_le)

    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "qwen2", is_le)
    call append_synthetic_bpe_kvs(b, "qwen2", is_le)

    call append_kv_header(b, "general.name", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "fortransformer-mini-qwen2-f32", is_le)
    call append_kv_header(b, "general.alignment", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, ALIGN, is_le)
    call append_kv_header(b, "qwen2.context_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ctx, int64), is_le)
    call append_kv_header(b, "qwen2.embedding_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_embd, int64), is_le)
    call append_kv_header(b, "qwen2.block_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_layers, int64), is_le)
    call append_kv_header(b, "qwen2.feed_forward_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ff, int64), is_le)
    call append_kv_header(b, "qwen2.attention.head_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_heads, int64), is_le)
    call append_kv_header(b, "qwen2.attention.head_count_kv", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_kv_heads, int64), is_le)
    call append_kv_header(b, "qwen2.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 1.0e-6_real32, is_le)
    call append_kv_header(b, "qwen2.rope.freq_base", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 1000000.0_real32, is_le)

    rel_off = 0_int64
    call add_tinfo_2d(b, "token_embd.weight", n_embd, N_VOCAB, rel_off, ALIGN, is_le)
    call add_tinfo_1d(b, "output_norm.weight", n_embd, rel_off, ALIGN, is_le)
    do l = 0, n_layers - 1
      write (lnum, '(i0)') l
      pfx = "blk." // trim(lnum) // "."
      call add_tinfo_1d(b, pfx // "attn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_q.weight", n_embd, q_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_k.weight", n_embd, kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_v.weight", n_embd, kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "attn_q.bias", q_dim, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "attn_k.bias", kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "attn_v.bias", kv_dim, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "attn_output.weight", q_dim, n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "ffn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_gate.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_up.weight", n_embd, n_ff, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_down.weight", n_ff, n_embd, rel_off, ALIGN, is_le)
    end do

    call ft_buf_pad_to(b, ALIGN)

    do j = 1, N_VOCAB
      do i = 1, n_embd
        call ft_buf_append_f32(b, det_weight(21, i, j, 0.35_real32), is_le)
      end do
    end do
    call ft_buf_pad_to(b, ALIGN)

    do i = 1, n_embd
      call ft_buf_append_f32(b, 1.0_real32 + det_weight(23, i, 1, 0.12_real32), is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    do l = 0, n_layers - 1
      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(200 + l * 15 + 1, i, 1, 0.12_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, q_dim
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(200 + l * 15 + 2, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, kv_dim
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(200 + l * 15 + 3, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, kv_dim
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(200 + l * 15 + 4, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! Q, K, V biases (Qwen2)
      do i = 1, q_dim
        call ft_buf_append_f32(b, det_weight(200 + l * 15 + 5, i, 1, 0.15_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)
      do i = 1, kv_dim
        call ft_buf_append_f32(b, det_weight(200 + l * 15 + 6, i, 1, 0.15_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)
      do i = 1, kv_dim
        call ft_buf_append_f32(b, det_weight(200 + l * 15 + 7, i, 1, 0.15_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_embd
        do i = 1, q_dim
          call ft_buf_append_f32(b, det_weight(200 + l * 15 + 8, i, j, 0.22_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(200 + l * 15 + 9, i, 1, 0.12_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_ff
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(200 + l * 15 + 10, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_ff
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(200 + l * 15 + 11, i, j, 0.25_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_embd
        do i = 1, n_ff
          call ft_buf_append_f32(b, det_weight(200 + l * 15 + 12, i, j, 0.20_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)
    end do

    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_qwen2_gguf

  !> Build a miniature Qwen3.5 F32 GGUF v3 model: 32 embedding values, two heads
  !> of 8 values, and linear attention with two key heads and four value heads of
  !> d values, except in every interval-th layer. n_next adds that many whole
  !> layers that only predict later tokens. template is stored as the chat template.
  subroutine ft_gen_synthetic_qwen35_gguf(path, n_layers, interval, d, n_ctx, status, n_next, template)
    character(len=*), intent(in) :: path
    integer, intent(in) :: n_layers, interval, d, n_ctx
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: n_next
    character(len=*), intent(in), optional :: template
    integer, parameter :: N_VOCAB = 285, N_EMBD = 32, N_HEADS = 2, D_HEAD = 8, N_FF = 48
    integer, parameter :: KEY_HEADS = 2, VALUE_HEADS = 4, KERNEL = 4
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    integer :: extra, l, pass, n_tensors, values, channels, tag
    integer(int64) :: rel_off, kv_count
    character(len=16) :: lnum
    character(len=:), allocatable :: pfx

    if (n_layers < 1 .or. interval < 1 .or. d < 1 .or. n_ctx < 1) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic Qwen3.5 dimensions")
      return
    end if
    extra = 0
    if (present(n_next)) extra = n_next
    values = d * VALUE_HEADS
    channels = values + 2 * d * KEY_HEADS
    kv_count = 28_int64
    if (present(template)) kv_count = kv_count + 1_int64

    call ft_buf_init(b, 262144_int64)
    n_tensors = 2
    do l = 1, n_layers + extra
      n_tensors = n_tensors + merge(11, 14, full_attention(l))
    end do
    call append_gguf_header(b, 3_int64, int(n_tensors, int64), kv_count, .true.)
    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, .true.)
    call ft_buf_append_string(b, "qwen35", .true.)
    call append_synthetic_bpe_kvs(b, "qwen35", .true.)
    if (present(template)) then
      call append_kv_header(b, "tokenizer.chat_template", GGUF_TYPE_STRING, .true.)
      call ft_buf_append_string(b, template, .true.)
    end if
    call add_u32("general.alignment", int(ALIGN))
    call add_u32("qwen35.context_length", n_ctx)
    call add_u32("qwen35.embedding_length", N_EMBD)
    call add_u32("qwen35.block_count", n_layers + extra)
    call add_u32("qwen35.nextn_predict_layers", extra)
    call add_u32("qwen35.feed_forward_length", N_FF)
    call add_u32("qwen35.attention.head_count", N_HEADS)
    call add_u32("qwen35.attention.head_count_kv", 1)
    call add_u32("qwen35.attention.key_length", D_HEAD)
    call add_u32("qwen35.attention.value_length", D_HEAD)
    call add_u32("qwen35.ssm.state_size", d)
    call add_u32("qwen35.ssm.group_count", KEY_HEADS)
    call add_u32("qwen35.ssm.time_step_rank", VALUE_HEADS)
    call add_u32("qwen35.ssm.conv_kernel", KERNEL)
    call add_u32("qwen35.ssm.inner_size", values)
    call add_u32("qwen35.full_attention_interval", interval)
    call append_kv_header(b, "qwen35.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, .true.)
    call ft_buf_append_f32(b, 1.0e-6_real32, .true.)
    call append_kv_header(b, "qwen35.rope.freq_base", GGUF_TYPE_FLOAT32, .true.)
    call ft_buf_append_f32(b, 1.0e7_real32, .true.)

    ! The first pass writes the headers and the second the values.
    rel_off = 0_int64
    do pass = 1, 2
      tag = 7000
      call add("token_embd.weight", N_EMBD, N_VOCAB, 0.0_real32, 0.35_real32)
      call add("output_norm.weight", N_EMBD, 0, 1.0_real32, 0.12_real32)
      do l = 1, n_layers + extra
        write (lnum, '(i0)') l - 1
        pfx = "blk." // trim(lnum) // "."
        call add(pfx // "attn_norm.weight", N_EMBD, 0, 1.0_real32, 0.12_real32)
        if (full_attention(l)) then
          call add(pfx // "attn_q.weight", N_EMBD, 2 * N_HEADS * D_HEAD, 0.0_real32, 0.25_real32)
          call add(pfx // "attn_k.weight", N_EMBD, D_HEAD, 0.0_real32, 0.25_real32)
          call add(pfx // "attn_v.weight", N_EMBD, D_HEAD, 0.0_real32, 0.25_real32)
          call add(pfx // "attn_q_norm.weight", D_HEAD, 0, 1.0_real32, 0.12_real32)
          call add(pfx // "attn_k_norm.weight", D_HEAD, 0, 1.0_real32, 0.12_real32)
          call add(pfx // "attn_output.weight", N_HEADS * D_HEAD, N_EMBD, 0.0_real32, 0.22_real32)
        else
          call add(pfx // "attn_qkv.weight", N_EMBD, channels, 0.0_real32, 0.25_real32)
          call add(pfx // "attn_gate.weight", N_EMBD, values, 0.0_real32, 0.25_real32)
          call add(pfx // "ssm_conv1d.weight", KERNEL, channels, 0.2_real32, 0.5_real32)
          call add(pfx // "ssm_alpha.weight", N_EMBD, VALUE_HEADS, 0.0_real32, 0.25_real32)
          call add(pfx // "ssm_beta.weight", N_EMBD, VALUE_HEADS, 0.0_real32, 0.25_real32)
          call add(pfx // "ssm_a", VALUE_HEADS, 0, -1.0_real32, 0.9_real32)
          call add(pfx // "ssm_dt.bias", VALUE_HEADS, 0, -2.0_real32, 1.0_real32)
          call add(pfx // "ssm_norm.weight", d, 0, 1.0_real32, 0.12_real32)
          call add(pfx // "ssm_out.weight", values, N_EMBD, 0.0_real32, 0.22_real32)
        end if
        call add(pfx // "post_attention_norm.weight", N_EMBD, 0, 1.0_real32, 0.12_real32)
        call add(pfx // "ffn_gate.weight", N_EMBD, N_FF, 0.0_real32, 0.25_real32)
        call add(pfx // "ffn_up.weight", N_EMBD, N_FF, 0.0_real32, 0.25_real32)
        call add(pfx // "ffn_down.weight", N_FF, N_EMBD, 0.0_real32, 0.20_real32)
      end do
      call ft_buf_pad_to(b, ALIGN)
    end do
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)

  contains

    pure logical function full_attention(layer)
      integer, intent(in) :: layer
      full_attention = layer > n_layers .or. mod(layer, interval) == 0
    end function full_attention

    subroutine add_u32(key, val)
      character(len=*), intent(in) :: key
      integer, intent(in) :: val
      call append_kv_header(b, key, GGUF_TYPE_UINT32, .true.)
      call ft_buf_append_u32(b, int(val, int64), .true.)
    end subroutine add_u32

    !> One tensor, with values spread evenly around center. n1 = 0 is a vector.
    subroutine add(name, n0, n1, center, spread)
      character(len=*), intent(in) :: name
      integer, intent(in) :: n0, n1
      real(real32), intent(in) :: center, spread
      integer :: i, j

      tag = tag + 1
      if (pass == 1) then
        if (n1 == 0) call add_tinfo_1d(b, name, n0, rel_off, ALIGN, .true.)
        if (n1 > 0) call add_tinfo_2d(b, name, n0, n1, rel_off, ALIGN, .true., &
                                      trailing=index(name, "attn_gate") > 0)
        return
      end if
      do j = 1, max(1, n1)
        do i = 1, n0
          call ft_buf_append_f32(b, center + det_weight(tag, i, j, spread), .true.)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)
    end subroutine add
  end subroutine ft_gen_synthetic_qwen35_gguf

  !> Build a valid miniature Qwen3.5 MoE GGUF v3 file (qwen35moe): hybrid gated
  !> linear attention + full gated attention, routed top-k experts (3D stacked in
  !> gtype), and a sigmoid-gated shared expert in every layer.
  subroutine ft_gen_synthetic_qwen35moe_gguf(path, n_layers, interval, d, n_ff_exp, n_ff_shexp, &
                                             n_experts, n_used, n_ctx, gtype, status, n_next)
    character(len=*), intent(in) :: path
    integer, intent(in) :: n_layers, interval, d, n_ff_exp, n_ff_shexp, n_experts, n_used, n_ctx
    integer(int32), intent(in) :: gtype
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: n_next
    integer, parameter :: N_VOCAB = 285, N_EMBD = 32, N_HEADS = 2, D_HEAD = 8
    integer, parameter :: KEY_HEADS = 2, VALUE_HEADS = 4, KERNEL = 4
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    real(real32), allocatable :: col(:)
    integer :: extra, l, pass, n_tensors, values, channels, tag, i, j, e
    integer(int64) :: rel_off, kv_count
    character(len=16) :: lnum
    character(len=:), allocatable :: pfx

    if (n_layers < 1 .or. interval < 1 .or. d < 1 .or. n_ff_exp < 1 .or. n_ff_shexp < 1 .or. &
        n_experts < 1 .or. n_used < 1 .or. n_used > n_experts .or. n_ctx < 1) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic Qwen3.5 MoE dimensions")
      return
    end if
    extra = 0
    if (present(n_next)) extra = n_next
    values = d * VALUE_HEADS
    channels = values + 2 * d * KEY_HEADS
    kv_count = 32_int64

    call ft_buf_init(b, 262144_int64)
    n_tensors = 2
    do l = 1, n_layers + extra
      ! Full attn: 8 attn/norm + 8 MoE/shexp = 16; linear attn: 11 attn/norm + 8 MoE/shexp = 19
      n_tensors = n_tensors + merge(16, 19, full_attention(l))
    end do
    call append_gguf_header(b, 3_int64, int(n_tensors, int64), kv_count, .true.)
    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, .true.)
    call ft_buf_append_string(b, "qwen35moe", .true.)
    call append_synthetic_bpe_kvs(b, "qwen35", .true.)
    call add_u32("general.alignment", int(ALIGN))
    call add_u32("qwen35moe.context_length", n_ctx)
    call add_u32("qwen35moe.embedding_length", N_EMBD)
    call add_u32("qwen35moe.block_count", n_layers + extra)
    call add_u32("qwen35moe.nextn_predict_layers", extra)
    call add_u32("qwen35moe.feed_forward_length", n_ff_shexp)
    call add_u32("qwen35moe.expert_feed_forward_length", n_ff_exp)
    call add_u32("qwen35moe.expert_shared_feed_forward_length", n_ff_shexp)
    call add_u32("qwen35moe.expert_count", n_experts)
    call add_u32("qwen35moe.expert_used_count", n_used)
    call add_u32("qwen35moe.attention.head_count", N_HEADS)
    call add_u32("qwen35moe.attention.head_count_kv", 1)
    call add_u32("qwen35moe.attention.key_length", D_HEAD)
    call add_u32("qwen35moe.attention.value_length", D_HEAD)
    call add_u32("qwen35moe.ssm.state_size", d)
    call add_u32("qwen35moe.ssm.group_count", KEY_HEADS)
    call add_u32("qwen35moe.ssm.time_step_rank", VALUE_HEADS)
    call add_u32("qwen35moe.ssm.conv_kernel", KERNEL)
    call add_u32("qwen35moe.ssm.inner_size", values)
    call add_u32("qwen35moe.full_attention_interval", interval)
    call append_kv_header(b, "qwen35moe.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, .true.)
    call ft_buf_append_f32(b, 1.0e-6_real32, .true.)
    call append_kv_header(b, "qwen35moe.rope.freq_base", GGUF_TYPE_FLOAT32, .true.)
    call ft_buf_append_f32(b, 1.0e7_real32, .true.)

    allocate (col(max(N_EMBD, max(n_ff_exp, n_ff_shexp))))
    rel_off = 0_int64
    do pass = 1, 2
      tag = 9000
      call add_f32("token_embd.weight", N_EMBD, N_VOCAB, 0.0_real32, 0.35_real32)
      call add_f32("output_norm.weight", N_EMBD, 0, 1.0_real32, 0.12_real32)
      do l = 1, n_layers + extra
        write (lnum, '(i0)') l - 1
        pfx = "blk." // trim(lnum) // "."
        call add_f32(pfx // "attn_norm.weight", N_EMBD, 0, 1.0_real32, 0.12_real32)
        if (full_attention(l)) then
          call add_f32(pfx // "attn_q.weight", N_EMBD, 2 * N_HEADS * D_HEAD, 0.0_real32, 0.25_real32)
          call add_f32(pfx // "attn_k.weight", N_EMBD, D_HEAD, 0.0_real32, 0.25_real32)
          call add_f32(pfx // "attn_v.weight", N_EMBD, D_HEAD, 0.0_real32, 0.25_real32)
          call add_f32(pfx // "attn_q_norm.weight", D_HEAD, 0, 1.0_real32, 0.12_real32)
          call add_f32(pfx // "attn_k_norm.weight", D_HEAD, 0, 1.0_real32, 0.12_real32)
          call add_f32(pfx // "attn_output.weight", N_HEADS * D_HEAD, N_EMBD, 0.0_real32, 0.22_real32)
        else
          call add_f32(pfx // "attn_qkv.weight", N_EMBD, channels, 0.0_real32, 0.25_real32)
          call add_f32(pfx // "attn_gate.weight", N_EMBD, values, 0.0_real32, 0.25_real32)
          call add_f32(pfx // "ssm_conv1d.weight", KERNEL, channels, 0.2_real32, 0.5_real32)
          call add_f32(pfx // "ssm_alpha.weight", N_EMBD, VALUE_HEADS, 0.0_real32, 0.25_real32)
          call add_f32(pfx // "ssm_beta.weight", N_EMBD, VALUE_HEADS, 0.0_real32, 0.25_real32)
          call add_f32(pfx // "ssm_a", VALUE_HEADS, 0, -1.0_real32, 0.9_real32)
          call add_f32(pfx // "ssm_dt.bias", VALUE_HEADS, 0, -2.0_real32, 1.0_real32)
          call add_f32(pfx // "ssm_norm.weight", d, 0, 1.0_real32, 0.12_real32)
          call add_f32(pfx // "ssm_out.weight", values, N_EMBD, 0.0_real32, 0.22_real32)
        end if
        call add_f32(pfx // "post_attention_norm.weight", N_EMBD, 0, 1.0_real32, 0.12_real32)
        call add_f32(pfx // "ffn_gate_inp.weight", N_EMBD, n_experts, 0.0_real32, 0.45_real32)
        call add_3d(pfx // "ffn_gate_exps.weight", N_EMBD, n_ff_exp, n_experts, 0.25_real32)
        call add_3d(pfx // "ffn_up_exps.weight", N_EMBD, n_ff_exp, n_experts, 0.25_real32)
        call add_3d(pfx // "ffn_down_exps.weight", n_ff_exp, N_EMBD, n_experts, 0.20_real32)
        call add_f32(pfx // "ffn_gate_inp_shexp.weight", N_EMBD, 0, 0.0_real32, 0.40_real32)
        call add_2d_t(pfx // "ffn_gate_shexp.weight", N_EMBD, n_ff_shexp, 0.25_real32)
        call add_2d_t(pfx // "ffn_up_shexp.weight", N_EMBD, n_ff_shexp, 0.25_real32)
        call add_2d_t(pfx // "ffn_down_shexp.weight", n_ff_shexp, N_EMBD, 0.20_real32)
      end do
      call ft_buf_pad_to(b, ALIGN)
    end do
    deallocate (col)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)

  contains

    pure logical function full_attention(layer)
      integer, intent(in) :: layer
      full_attention = layer > n_layers .or. mod(layer, interval) == 0
    end function full_attention

    subroutine add_u32(key, val)
      character(len=*), intent(in) :: key
      integer, intent(in) :: val
      call append_kv_header(b, key, GGUF_TYPE_UINT32, .true.)
      call ft_buf_append_u32(b, int(val, int64), .true.)
    end subroutine add_u32

    subroutine add_f32(name, n0, n1, center, spread)
      character(len=*), intent(in) :: name
      integer, intent(in) :: n0, n1
      real(real32), intent(in) :: center, spread
      tag = tag + 1
      if (pass == 1) then
        if (n1 == 0) call add_tinfo_1d(b, name, n0, rel_off, ALIGN, .true.)
        if (n1 > 0) call add_tinfo_2d(b, name, n0, n1, rel_off, ALIGN, .true.)
        return
      end if
      do j = 1, max(1, n1)
        do i = 1, n0
          call ft_buf_append_f32(b, center + det_weight(tag, i, j, spread), .true.)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)
    end subroutine add_f32

    subroutine add_2d_t(name, n0, n1, spread)
      character(len=*), intent(in) :: name
      integer, intent(in) :: n0, n1
      real(real32), intent(in) :: spread
      tag = tag + 1
      if (pass == 1) then
        call add_tinfo_2d_typed(b, name, n0, n1, gtype, rel_off, ALIGN, .true.)
        return
      end if
      do j = 1, n1
        do i = 1, n0
          col(i) = det_weight(tag, i, j, spread)
        end do
        call append_col_typed(b, col, n0, gtype, .true.)
      end do
      call ft_buf_pad_to(b, ALIGN)
    end subroutine add_2d_t

    subroutine add_3d(name, n0, n1, n_exp, spread)
      character(len=*), intent(in) :: name
      integer, intent(in) :: n0, n1, n_exp
      real(real32), intent(in) :: spread
      tag = tag + 1
      if (pass == 1) then
        call add_tinfo_3d_typed(b, name, n0, n1, n_exp, gtype, rel_off, ALIGN, .true.)
        return
      end if
      do e = 1, n_exp
        do j = 1, n1
          do i = 1, n0
            col(i) = det_weight(tag + e * 17, i, j, spread)
          end do
          call append_col_typed(b, col, n0, gtype, .true.)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)
    end subroutine add_3d
  end subroutine ft_gen_synthetic_qwen35moe_gguf

  !> Build a valid miniature Sparse MoE GGUF v3 model (olmoe or qwen3moe) with
  !> QK-Norm, NeoX RoPE, F32 router gate, and 3D stacked expert tensors in gtype.
  subroutine ft_gen_synthetic_moe_gguf(path, arch, n_layers, n_embd, n_heads, n_kv_heads, &
                                       n_ff_exp, n_experts, n_used, n_ctx, gtype, is_le, status)
    character(len=*), intent(in) :: path, arch
    integer, intent(in) :: n_layers, n_embd, n_heads, n_kv_heads, n_ff_exp, n_experts, n_used, n_ctx
    integer(int32), intent(in) :: gtype
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    integer, parameter :: N_VOCAB = 285
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    integer :: d_h, q_dim, kv_dim, qn_dim, kn_dim, n_tensors, l, i, j, e
    integer(int64) :: rel_off, kv_count
    real(real32), allocatable :: col(:)
    character(len=32) :: lnum
    character(len=:), allocatable :: pfx

    if ((arch /= "olmoe" .and. arch /= "qwen3moe") .or. &
        n_layers <= 0 .or. n_embd <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. &
        n_ff_exp <= 0 .or. n_experts <= 0 .or. n_used <= 0 .or. n_used > n_experts .or. &
        n_ctx <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic MoE dimensions")
      return
    end if
    if (mod(n_embd, n_heads) /= 0 .or. mod(n_heads, n_kv_heads) /= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid synthetic MoE dimensions")
      return
    end if

    d_h = n_embd / n_heads
    q_dim = n_heads * d_h
    kv_dim = n_kv_heads * d_h
    if (arch == "olmoe") then
      qn_dim = q_dim
      kn_dim = kv_dim
    else
      qn_dim = d_h
      kn_dim = d_h
    end if

    ! token_embd + output_norm + output + 12 tensors per MoE layer
    n_tensors = 3 + 12 * n_layers
    kv_count = 23_int64 ! 1 arch + 9 BPE + 13 arch/general/MoE KVs

    call ft_buf_init(b, 262144_int64)
    call append_gguf_header(b, 3_int64, int(n_tensors, int64), kv_count, is_le)

    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, arch, is_le)
    call append_synthetic_bpe_kvs(b, "gpt2", is_le)

    call append_kv_header(b, "general.name", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, "fortransformer-mini-" // arch, is_le)
    call append_kv_header(b, "general.alignment", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, ALIGN, is_le)
    call append_kv_header(b, arch // ".context_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ctx, int64), is_le)
    call append_kv_header(b, arch // ".embedding_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_embd, int64), is_le)
    call append_kv_header(b, arch // ".block_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_layers, int64), is_le)
    call append_kv_header(b, arch // ".feed_forward_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ff_exp, int64), is_le)
    call append_kv_header(b, arch // ".expert_feed_forward_length", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_ff_exp, int64), is_le)
    call append_kv_header(b, arch // ".expert_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_experts, int64), is_le)
    call append_kv_header(b, arch // ".expert_used_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_used, int64), is_le)
    call append_kv_header(b, arch // ".attention.head_count", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_heads, int64), is_le)
    call append_kv_header(b, arch // ".attention.head_count_kv", GGUF_TYPE_UINT32, is_le)
    call ft_buf_append_u32(b, int(n_kv_heads, int64), is_le)
    call append_kv_header(b, arch // ".attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 1.0e-5_real32, is_le)
    call append_kv_header(b, arch // ".rope.freq_base", GGUF_TYPE_FLOAT32, is_le)
    call ft_buf_append_f32(b, 10000.0_real32, is_le)

    rel_off = 0_int64
    call add_tinfo_2d_typed(b, "token_embd.weight", n_embd, N_VOCAB, gtype, rel_off, ALIGN, is_le)
    call add_tinfo_1d(b, "output_norm.weight", n_embd, rel_off, ALIGN, is_le)
    call add_tinfo_2d_typed(b, "output.weight", n_embd, N_VOCAB, gtype, rel_off, ALIGN, is_le)
    do l = 0, n_layers - 1
      write (lnum, '(i0)') l
      pfx = "blk." // trim(lnum) // "."
      call add_tinfo_1d(b, pfx // "attn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_q.weight", n_embd, q_dim, gtype, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_k.weight", n_embd, kv_dim, gtype, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_v.weight", n_embd, kv_dim, gtype, rel_off, ALIGN, is_le)
      call add_tinfo_2d_typed(b, pfx // "attn_output.weight", q_dim, n_embd, gtype, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "attn_q_norm.weight", qn_dim, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "attn_k_norm.weight", kn_dim, rel_off, ALIGN, is_le)
      call add_tinfo_1d(b, pfx // "ffn_norm.weight", n_embd, rel_off, ALIGN, is_le)
      call add_tinfo_2d(b, pfx // "ffn_gate_inp.weight", n_embd, n_experts, rel_off, ALIGN, is_le)
      call add_tinfo_3d_typed(b, pfx // "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts, gtype, rel_off, ALIGN, is_le)
      call add_tinfo_3d_typed(b, pfx // "ffn_up_exps.weight", n_embd, n_ff_exp, n_experts, gtype, rel_off, ALIGN, is_le)
      call add_tinfo_3d_typed(b, pfx // "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts, gtype, rel_off, ALIGN, is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    allocate (col(max(max(n_embd, q_dim), n_ff_exp)))

    do j = 1, N_VOCAB
      do i = 1, n_embd
        col(i) = det_weight(301, i, j, 0.35_real32)
      end do
      call append_col_typed(b, col, n_embd, gtype, is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    do i = 1, n_embd
      call ft_buf_append_f32(b, 1.0_real32 + det_weight(302, i, 1, 0.12_real32), is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    do j = 1, N_VOCAB
      do i = 1, n_embd
        col(i) = det_weight(303, i, j, 0.30_real32)
      end do
      call append_col_typed(b, col, n_embd, gtype, is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)

    do l = 0, n_layers - 1
      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(400 + l * 30 + 1, i, 1, 0.12_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, q_dim
        do i = 1, n_embd
          col(i) = det_weight(400 + l * 30 + 2, i, j, 0.25_real32)
        end do
        call append_col_typed(b, col, n_embd, gtype, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, kv_dim
        do i = 1, n_embd
          col(i) = det_weight(400 + l * 30 + 3, i, j, 0.25_real32)
        end do
        call append_col_typed(b, col, n_embd, gtype, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, kv_dim
        do i = 1, n_embd
          col(i) = det_weight(400 + l * 30 + 4, i, j, 0.25_real32)
        end do
        call append_col_typed(b, col, n_embd, gtype, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do j = 1, n_embd
        do i = 1, q_dim
          col(i) = det_weight(400 + l * 30 + 5, i, j, 0.22_real32)
        end do
        call append_col_typed(b, col, q_dim, gtype, is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do i = 1, qn_dim
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(400 + l * 30 + 6, i, 1, 0.10_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do i = 1, kn_dim
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(400 + l * 30 + 7, i, 1, 0.10_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      do i = 1, n_embd
        call ft_buf_append_f32(b, 1.0_real32 + det_weight(400 + l * 30 + 8, i, 1, 0.12_real32), is_le)
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! Router gate [n_embd, n_experts] F32
      do e = 1, n_experts
        do i = 1, n_embd
          call ft_buf_append_f32(b, det_weight(400 + l * 30 + 9, i, e, 0.45_real32), is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! ffn_gate_exps [n_embd, n_ff_exp, n_experts]
      do e = 1, n_experts
        do j = 1, n_ff_exp
          do i = 1, n_embd
            col(i) = det_weight(500 + l * 100 + e * 3 + 1, i, j, 0.25_real32)
          end do
          call append_col_typed(b, col, n_embd, gtype, is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! ffn_up_exps [n_embd, n_ff_exp, n_experts]
      do e = 1, n_experts
        do j = 1, n_ff_exp
          do i = 1, n_embd
            col(i) = det_weight(500 + l * 100 + e * 3 + 2, i, j, 0.25_real32)
          end do
          call append_col_typed(b, col, n_embd, gtype, is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)

      ! ffn_down_exps [n_ff_exp, n_embd, n_experts]
      do e = 1, n_experts
        do j = 1, n_embd
          do i = 1, n_ff_exp
            col(i) = det_weight(500 + l * 100 + e * 3 + 3, i, j, 0.20_real32)
          end do
          call append_col_typed(b, col, n_ff_exp, gtype, is_le)
        end do
      end do
      call ft_buf_pad_to(b, ALIGN)
    end do

    deallocate (col)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_synthetic_moe_gguf

  !> Build a GGUF adapter from any list of tensor names and shapes, so a test can
  !> also make files that a loader must refuse. alpha 0 leaves the key out.
  subroutine ft_gen_adapter_gguf(path, general_type, adapter_type, arch, alpha, names, dims, gtype, is_le, &
                                 status, weight, norms, alpha_as_int, alora)
    character(len=*), intent(in) :: path, general_type, adapter_type, arch, names(:)
    real(real32), intent(in) :: alpha
    integer, intent(in) :: dims(:, :)
    integer(int32), intent(in) :: gtype
    logical, intent(in) :: is_le
    type(ft_status_t), intent(out) :: status
    real(real32), intent(in), optional :: weight   !! every element, in place of varied ones
    real(real32), intent(in), optional :: norms(:) !! values of each tensor with one column
    logical, intent(in), optional :: alpha_as_int  !! write alpha with the wrong type
    logical, intent(in), optional :: alora         !! name an invocation token
    integer(int64), parameter :: ALIGN = 32_int64
    type(ft_byte_builder_t) :: b
    real(real32), allocatable :: col(:)
    integer(int64) :: rel_off
    integer(int64) :: n_kv
    integer :: t, i, j
    logical :: as_int, with_alora

    as_int = .false.
    with_alora = .false.
    if (present(alpha_as_int)) as_int = alpha_as_int
    if (present(alora)) with_alora = alora
    n_kv = 3_int64
    if (abs(alpha) > 0.0_real32) n_kv = n_kv + 1_int64
    if (with_alora) n_kv = n_kv + 1_int64
    call ft_buf_init(b, 65536_int64)
    call append_gguf_header(b, 3_int64, size(names, kind=int64), n_kv, is_le)
    if (with_alora) then
      call append_kv_header(b, "adapter.alora.invocation_tokens", GGUF_TYPE_UINT32, is_le)
      call ft_buf_append_i32(b, 1_int32, is_le)
    end if
    call append_kv_header(b, "general.type", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, general_type, is_le)
    call append_kv_header(b, "adapter.type", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, adapter_type, is_le)
    call append_kv_header(b, "general.architecture", GGUF_TYPE_STRING, is_le)
    call ft_buf_append_string(b, arch, is_le)
    if (abs(alpha) > 0.0_real32 .and. as_int) then
      call append_kv_header(b, "adapter.lora.alpha", GGUF_TYPE_UINT32, is_le)
      call ft_buf_append_i32(b, nint(alpha, int32), is_le)
    else if (abs(alpha) > 0.0_real32) then
      call append_kv_header(b, "adapter.lora.alpha", GGUF_TYPE_FLOAT32, is_le)
      call ft_buf_append_f32(b, alpha, is_le)
    end if
    rel_off = 0_int64
    do t = 1, size(names)
      call add_tinfo_2d_typed(b, trim(names(t)), dims(1, t), dims(2, t), gtype, rel_off, ALIGN, is_le)
    end do
    call ft_buf_pad_to(b, ALIGN)
    do t = 1, size(names)
      allocate (col(dims(1, t)))
      do j = 1, dims(2, t)
        do i = 1, dims(1, t)
          col(i) = det_weight(900 + t, i, j, 0.2_real32)
          if (present(weight)) col(i) = weight
        end do
        if (present(norms)) then
          if (dims(2, t) == 1) col = norms
        end if
        call append_col_typed(b, col, dims(1, t), gtype, is_le)
      end do
      deallocate (col)
      call ft_buf_pad_to(b, ALIGN)
    end do
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
  end subroutine ft_gen_adapter_gguf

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
