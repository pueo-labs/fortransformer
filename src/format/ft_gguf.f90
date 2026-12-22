!> Wave 1 GGUF v3 binary inspector, validator, split-set checker and
!> 80-column plain-text summary formatter.
!> Uses standard Fortran 2018 stream I/O only (no mmap, no C, no convert=).
!> Contract: docs/gguf.md and Issue #5.
module ft_gguf
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_utf8, only: ft_display_text
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_IO, FT_ERR_TRUNCATED, FT_ERR_FORMAT, &
                       FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, FT_ERR_INVALID_ARG
  use ft_bytes, only: ft_u8, ft_u8_i64, ft_decode_u16, ft_decode_i16, &
                      ft_decode_u32, ft_decode_i32, ft_decode_i64, &
                      ft_decode_u64_checked, ft_decode_f32, ft_decode_f64, &
                      ft_safe_add_i64, ft_safe_mul_i64, ft_align_up_i64, &
                      ft_is_pow2_i64, ft_stream_t, ft_stream_open, &
                      ft_stream_close, ft_stream_remaining, ft_stream_seek, &
                      ft_stream_read_bytes, ft_stream_skip
  implicit none
  private

  public :: GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, GGUF_TYPE_INT16, &
            GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32, GGUF_TYPE_BOOL, &
            GGUF_TYPE_STRING, GGUF_TYPE_ARRAY, GGUF_TYPE_UINT64, GGUF_TYPE_INT64, &
            GGUF_TYPE_FLOAT64
  public :: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, &
            GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, &
            GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, &
            GGML_TYPE_Q6_K, GGML_TYPE_Q8_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_BF16
  public :: FT_GGUF_DEFAULT_ALIGNMENT, FT_GGUF_MAX_DIMS, FT_GGUF_MAX_TENSOR_NAME_LEN
  public :: ft_gguf_kv_t, ft_gguf_tensor_t, ft_gguf_info_t, ft_gguf_split_t
  public :: ft_ggml_type_info, ft_ggml_type_name, ft_gguf_inspect, ft_gguf_inspect_split
  public :: ft_gguf_free, ft_gguf_split_free, ft_gguf_print_info
  public :: ft_gguf_find_kv, ft_gguf_get_string, ft_gguf_get_int64, &
            ft_gguf_get_real64, ft_gguf_get_bool, ft_gguf_get_array_len
  public :: ft_gguf_read_string_array, ft_gguf_read_f32_array, ft_gguf_read_i32_array
  public :: ft_gguf_find_tensor, ft_gguf_read_tensor_bytes, ft_gguf_read_tensor_range_bytes, &
            ft_gguf_read_tensor_f32, ft_gguf_read_tensor_bytes_stream, &
            ft_gguf_read_tensor_range_stream, ft_gguf_read_tensor_f32_stream

  ! GGUF metadata value type IDs (0..12)
  integer(int32), parameter :: GGUF_TYPE_UINT8   = 0_int32
  integer(int32), parameter :: GGUF_TYPE_INT8    = 1_int32
  integer(int32), parameter :: GGUF_TYPE_UINT16  = 2_int32
  integer(int32), parameter :: GGUF_TYPE_INT16   = 3_int32
  integer(int32), parameter :: GGUF_TYPE_UINT32  = 4_int32
  integer(int32), parameter :: GGUF_TYPE_INT32   = 5_int32
  integer(int32), parameter :: GGUF_TYPE_FLOAT32 = 6_int32
  integer(int32), parameter :: GGUF_TYPE_BOOL    = 7_int32
  integer(int32), parameter :: GGUF_TYPE_STRING  = 8_int32
  integer(int32), parameter :: GGUF_TYPE_ARRAY   = 9_int32
  integer(int32), parameter :: GGUF_TYPE_UINT64  = 10_int32
  integer(int32), parameter :: GGUF_TYPE_INT64   = 11_int32
  integer(int32), parameter :: GGUF_TYPE_FLOAT64 = 12_int32

  ! GGML tensor type IDs (pinned llama.cpp ggml/include/ggml.h:219-249)
  integer(int32), parameter :: GGML_TYPE_F32  = 0_int32
  integer(int32), parameter :: GGML_TYPE_F16  = 1_int32
  integer(int32), parameter :: GGML_TYPE_Q4_0 = 2_int32
  integer(int32), parameter :: GGML_TYPE_Q4_1 = 3_int32
  integer(int32), parameter :: GGML_TYPE_Q5_0 = 6_int32
  integer(int32), parameter :: GGML_TYPE_Q5_1 = 7_int32
  integer(int32), parameter :: GGML_TYPE_Q8_0 = 8_int32
  integer(int32), parameter :: GGML_TYPE_Q8_1 = 9_int32
  integer(int32), parameter :: GGML_TYPE_Q2_K = 10_int32
  integer(int32), parameter :: GGML_TYPE_Q3_K = 11_int32
  integer(int32), parameter :: GGML_TYPE_Q4_K = 12_int32
  integer(int32), parameter :: GGML_TYPE_Q5_K = 13_int32
  integer(int32), parameter :: GGML_TYPE_Q6_K = 14_int32
  integer(int32), parameter :: GGML_TYPE_Q8_K = 15_int32
  integer(int32), parameter :: GGML_TYPE_IQ4_NL = 20_int32
  integer(int32), parameter :: GGML_TYPE_IQ4_XS = 23_int32
  integer(int32), parameter :: GGML_TYPE_BF16 = 30_int32

  ! Safety caps (docs/gguf.md section 6)
  integer(int64), parameter :: FT_GGUF_DEFAULT_ALIGNMENT   = 32_int64
  integer(int64), parameter :: FT_GGUF_MAX_ALIGNMENT       = 65536_int64
  integer(int64), parameter :: FT_GGUF_MAX_KEY_LEN         = 65536_int64
  integer(int64), parameter :: FT_GGUF_MAX_STRING_LEN      = 16777216_int64
  integer(int64), parameter :: FT_GGUF_MAX_TENSOR_NAME_LEN = 64_int64
  integer(int32), parameter :: FT_GGUF_MAX_DIMS            = 4_int32
  integer(int64), parameter :: FT_GGUF_MAX_KV_COUNT        = 1048576_int64
  integer(int64), parameter :: FT_GGUF_MAX_TENSOR_COUNT    = 1048576_int64
  integer(int64), parameter :: FT_GGUF_MAX_SHARDS          = 1024_int64
  integer(int64), parameter :: FT_GGUF_MAX_ARRAY_LEN       = 67108864_int64
  integer(int64), parameter :: BOOL_SCAN_CHUNK             = 4096_int64

  type :: ft_gguf_kv_t
    character(len=:), allocatable :: key
    integer(int32) :: val_type = -1_int32
    integer(int64) :: u_val = 0_int64
    integer(int64) :: i_val = 0_int64
    real(real64) :: f_val = 0.0_real64
    logical :: b_val = .false.
    logical :: u64_high_bit = .false.
    character(len=:), allocatable :: s_val
    integer(int32) :: arr_type = -1_int32
    integer(int64) :: arr_len = 0_int64
    integer(int64) :: arr_data_offset = 0_int64
  end type ft_gguf_kv_t

  type :: ft_gguf_tensor_t
    character(len=:), allocatable :: name
    integer(int32) :: n_dims = 0_int32
    integer(int64) :: dims(4) = 1_int64
    integer(int32) :: ggml_type = -1_int32
    integer(int64) :: n_elements = 0_int64
    integer(int64) :: n_bytes = 0_int64
    integer(int64) :: rel_offset = 0_int64
    integer(int64) :: abs_offset = 0_int64
  end type ft_gguf_tensor_t

  type :: ft_gguf_info_t
    character(len=:), allocatable :: path
    integer(int64) :: file_size = 0_int64
    integer(int32) :: version = 0_int32
    logical :: is_little_endian = .true.
    integer(int64) :: alignment = FT_GGUF_DEFAULT_ALIGNMENT
    integer(int64) :: header_end = 0_int64
    integer(int64) :: data_offset = 0_int64
    integer(int64) :: total_tensor_bytes = 0_int64
    integer(int64) :: kv_count = 0_int64
    integer(int64) :: tensor_count = 0_int64
    logical :: has_split = .false.
    integer(int64) :: split_no = 0_int64
    integer(int64) :: split_count = 1_int64
    integer(int64) :: split_tensors_count = 0_int64
    type(ft_gguf_kv_t), allocatable :: kvs(:)
    type(ft_gguf_tensor_t), allocatable :: tensors(:)
  end type ft_gguf_info_t

  type :: ft_gguf_split_t
    integer(int64) :: shard_count = 0_int64
    integer(int64) :: total_tensors = 0_int64
    type(ft_gguf_info_t), allocatable :: shards(:)
  end type ft_gguf_split_t

contains

  !> Single-source-of-truth table for GGML tensor block sizes and byte sizes.
  pure subroutine ft_ggml_type_info(type_id, name, block_size, block_bytes, known)
    integer(int32), intent(in) :: type_id
    character(len=:), allocatable, intent(out) :: name
    integer(int64), intent(out) :: block_size, block_bytes
    logical, intent(out) :: known

    known = .true.
    select case (type_id)
    case (GGML_TYPE_F32)
      name = "F32";  block_size = 1_int64;   block_bytes = 4_int64
    case (GGML_TYPE_F16)
      name = "F16";  block_size = 1_int64;   block_bytes = 2_int64
    case (GGML_TYPE_Q4_0)
      name = "Q4_0"; block_size = 32_int64;  block_bytes = 18_int64
    case (GGML_TYPE_Q4_1)
      name = "Q4_1"; block_size = 32_int64;  block_bytes = 20_int64
    case (GGML_TYPE_Q5_0)
      name = "Q5_0"; block_size = 32_int64;  block_bytes = 22_int64
    case (GGML_TYPE_Q5_1)
      name = "Q5_1"; block_size = 32_int64;  block_bytes = 24_int64
    case (GGML_TYPE_Q8_0)
      name = "Q8_0"; block_size = 32_int64;  block_bytes = 34_int64
    case (GGML_TYPE_Q8_1)
      name = "Q8_1"; block_size = 32_int64;  block_bytes = 36_int64
    case (GGML_TYPE_Q2_K)
      name = "Q2_K"; block_size = 256_int64; block_bytes = 84_int64
    case (GGML_TYPE_Q3_K)
      name = "Q3_K"; block_size = 256_int64; block_bytes = 110_int64
    case (GGML_TYPE_Q4_K)
      name = "Q4_K"; block_size = 256_int64; block_bytes = 144_int64
    case (GGML_TYPE_Q5_K)
      name = "Q5_K"; block_size = 256_int64; block_bytes = 176_int64
    case (GGML_TYPE_Q6_K)
      name = "Q6_K"; block_size = 256_int64; block_bytes = 210_int64
    case (GGML_TYPE_Q8_K)
      name = "Q8_K"; block_size = 256_int64; block_bytes = 292_int64
    case (GGML_TYPE_IQ4_NL)
      name = "IQ4_NL"; block_size = 32_int64; block_bytes = 18_int64
    case (GGML_TYPE_IQ4_XS)
      name = "IQ4_XS"; block_size = 256_int64; block_bytes = 136_int64
    case (GGML_TYPE_BF16)
      name = "BF16"; block_size = 1_int64;   block_bytes = 2_int64
    case default
      name = "UNKNOWN"
      block_size = 0_int64
      block_bytes = 0_int64
      known = .false.
    end select
  end subroutine ft_ggml_type_info

  pure function ft_ggml_type_name(type_id) result(name)
    integer(int32), intent(in) :: type_id
    character(len=:), allocatable :: name
    integer(int64) :: bsz, bbytes
    logical :: known

    call ft_ggml_type_info(type_id, name, bsz, bbytes, known)
    if (.not. known .or. bsz < 0_int64 .or. bbytes < 0_int64) name = "UNKNOWN"
  end function ft_ggml_type_name

  pure integer(int64) function fixed_scalar_bytes(val_type)
    integer(int32), intent(in) :: val_type

    select case (val_type)
    case (GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_BOOL)
      fixed_scalar_bytes = 1_int64
    case (GGUF_TYPE_UINT16, GGUF_TYPE_INT16)
      fixed_scalar_bytes = 2_int64
    case (GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32)
      fixed_scalar_bytes = 4_int64
    case (GGUF_TYPE_UINT64, GGUF_TYPE_INT64, GGUF_TYPE_FLOAT64)
      fixed_scalar_bytes = 8_int64
    case default
      fixed_scalar_bytes = -1_int64
    end select
  end function fixed_scalar_bytes

  subroutine ft_gguf_free(info)
    type(ft_gguf_info_t), intent(inout) :: info

    if (allocated(info%path)) deallocate (info%path)
    if (allocated(info%kvs)) deallocate (info%kvs)
    if (allocated(info%tensors)) deallocate (info%tensors)
    info%file_size = 0_int64
    info%version = 0_int32
    info%is_little_endian = .true.
    info%alignment = FT_GGUF_DEFAULT_ALIGNMENT
    info%header_end = 0_int64
    info%data_offset = 0_int64
    info%total_tensor_bytes = 0_int64
    info%kv_count = 0_int64
    info%tensor_count = 0_int64
    info%has_split = .false.
    info%split_no = 0_int64
    info%split_count = 1_int64
    info%split_tensors_count = 0_int64
  end subroutine ft_gguf_free

  subroutine ft_gguf_split_free(split_info)
    type(ft_gguf_split_t), intent(inout) :: split_info
    integer(int64) :: i

    if (allocated(split_info%shards)) then
      do i = 1_int64, size(split_info%shards, kind=int64)
        call ft_gguf_free(split_info%shards(i))
      end do
      deallocate (split_info%shards)
    end if
    split_info%shard_count = 0_int64
    split_info%total_tensors = 0_int64
  end subroutine ft_gguf_split_free

  !> Inspect a single GGUF v3 file (header, metadata, tensor table, bounds).
  subroutine ft_gguf_inspect(path, info, status)
    character(len=*), intent(in) :: path
    type(ft_gguf_info_t), intent(out) :: info
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int8) :: hdr(24)
    integer(int64) :: i, rem, span_end, align_val, total_bytes, next_total
    logical :: ok

    call ft_gguf_free(info)
    info%path = trim(path)

    call ft_stream_open(stream, trim(path), status)
    if (.not. ft_is_ok(status)) return

    info%file_size = stream%file_size

    ! Check magic first when at least 4 bytes exist so bad magic is distinct
    ! from truncation.
    if (stream%file_size < 4_int64) then
      status = ft_status_err(FT_ERR_TRUNCATED, "file shorter than 4-byte GGUF magic")
      call fail_inspect(stream, info)
      return
    end if

    call ft_stream_read_bytes(stream, hdr(1:4), 4_int64, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if
    if (ft_u8(hdr(1)) /= 71_int32 .or. ft_u8(hdr(2)) /= 71_int32 .or. &
        ft_u8(hdr(3)) /= 85_int32 .or. ft_u8(hdr(4)) /= 70_int32) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid magic: not a GGUF file")
      call fail_inspect(stream, info)
      return
    end if

    if (stream%file_size < 24_int64) then
      status = ft_status_err(FT_ERR_TRUNCATED, "truncated 24-byte GGUF header")
      call fail_inspect(stream, info)
      return
    end if

    call ft_stream_read_bytes(stream, hdr(5:24), 20_int64, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if

    call detect_version_and_endian(hdr(5:8), info%version, info%is_little_endian, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if

    call ft_decode_u64_checked(hdr, 9_int64, info%is_little_endian, info%tensor_count, ok)
    if (.not. ok .or. info%tensor_count > FT_GGUF_MAX_TENSOR_COUNT) then
      status = ft_status_err(FT_ERR_LIMIT, "tensor_count exceeds safety limit")
      call fail_inspect(stream, info)
      return
    end if

    call ft_decode_u64_checked(hdr, 17_int64, info%is_little_endian, info%kv_count, ok)
    if (.not. ok .or. info%kv_count > FT_GGUF_MAX_KV_COUNT) then
      status = ft_status_err(FT_ERR_LIMIT, "metadata_kv_count exceeds safety limit")
      call fail_inspect(stream, info)
      return
    end if

    ! Guard against allocating huge arrays for truncated tiny files.
    rem = ft_stream_remaining(stream)
    if (info%kv_count > rem / 12_int64) then
      status = ft_status_err(FT_ERR_TRUNCATED, &
        "file too small for declared metadata_kv_count")
      call fail_inspect(stream, info)
      return
    end if
    if (info%tensor_count > rem / 24_int64) then
      status = ft_status_err(FT_ERR_TRUNCATED, &
        "file too small for declared tensor_count")
      call fail_inspect(stream, info)
      return
    end if

    allocate (info%kvs(info%kv_count))
    do i = 1_int64, info%kv_count
      call read_kv_entry(stream, info%is_little_endian, info%kvs(i), status)
      if (.not. ft_is_ok(status)) then
        call fail_inspect(stream, info)
        return
      end if
    end do

    call check_duplicate_kv_keys(info%kvs, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if

    call extract_alignment(info, align_val, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if
    info%alignment = align_val

    call extract_split_metadata(info, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if

    allocate (info%tensors(info%tensor_count))
    do i = 1_int64, info%tensor_count
      call read_tensor_entry(stream, info%is_little_endian, info%alignment, &
                             info%tensors(i), status)
      if (.not. ft_is_ok(status)) then
        call fail_inspect(stream, info)
        return
      end if
    end do

    call check_duplicate_tensor_names(info%tensors, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if

    info%header_end = stream%file_pos
    call ft_align_up_i64(info%header_end, info%alignment, info%data_offset, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_LIMIT, "data_offset alignment overflow")
      call fail_inspect(stream, info)
      return
    end if

    if (info%tensor_count == 0_int64 .and. info%data_offset > info%file_size) then
      ! Metadata-only / vocab-only GGUF files omit trailing tensor alignment padding.
      info%data_offset = info%header_end
    else if (info%data_offset > info%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, &
        "file truncated inside tensor alignment padding")
      call fail_inspect(stream, info)
      return
    end if

    total_bytes = 0_int64
    do i = 1_int64, info%tensor_count
      call ft_safe_add_i64(info%data_offset, info%tensors(i)%rel_offset, &
                           info%tensors(i)%abs_offset, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "tensor absolute offset overflow")
        call fail_inspect(stream, info)
        return
      end if

      call ft_safe_add_i64(info%tensors(i)%abs_offset, info%tensors(i)%n_bytes, &
                           span_end, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "tensor span end overflow")
        call fail_inspect(stream, info)
        return
      end if

      if (span_end > info%file_size) then
        status = ft_status_err(FT_ERR_TRUNCATED, &
          "tensor data extends past end of file: " // info%tensors(i)%name)
        call fail_inspect(stream, info)
        return
      end if

      call ft_safe_add_i64(total_bytes, info%tensors(i)%n_bytes, next_total, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "total tensor byte count overflow")
        call fail_inspect(stream, info)
        return
      end if
      total_bytes = next_total
    end do
    info%total_tensor_bytes = total_bytes

    call check_overlapping_tensors(info%tensors, status)
    if (.not. ft_is_ok(status)) then
      call fail_inspect(stream, info)
      return
    end if
    call ft_stream_close(stream)
  end subroutine ft_gguf_inspect

  subroutine fail_inspect(stream, info)
    type(ft_stream_t), intent(inout) :: stream
    type(ft_gguf_info_t), intent(inout) :: info

    call ft_stream_close(stream)
    call ft_gguf_free(info)
  end subroutine fail_inspect

  !> Explicit big-endian detection rule documented in docs/gguf.md section 2.
  pure subroutine detect_version_and_endian(vbytes, version, is_le, status)
    integer(int8), intent(in) :: vbytes(4)
    integer(int32), intent(out) :: version
    logical, intent(out) :: is_le
    type(ft_status_t), intent(out) :: status
    integer(int32) :: b0, b1, b2, b3

    version = 0_int32
    is_le = .true.
    b0 = ft_u8(vbytes(1))
    b1 = ft_u8(vbytes(2))
    b2 = ft_u8(vbytes(3))
    b3 = ft_u8(vbytes(4))

    if (b0 == 3_int32 .and. b1 == 0_int32 .and. b2 == 0_int32 .and. b3 == 0_int32) then
      version = 3_int32
      is_le = .true.
      status = ft_status_ok()
    else if (b0 == 0_int32 .and. b1 == 0_int32 .and. b2 == 0_int32 .and. b3 == 3_int32) then
      version = 3_int32
      is_le = .false.
      status = ft_status_ok()
    else if ((b0 == 2_int32 .and. b1 == 0_int32 .and. b2 == 0_int32 .and. b3 == 0_int32) .or. &
             (b0 == 0_int32 .and. b1 == 0_int32 .and. b2 == 0_int32 .and. b3 == 2_int32)) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "GGUF v2 is unsupported; GGUF v3 required")
    else if ((b0 == 1_int32 .and. b1 == 0_int32 .and. b2 == 0_int32 .and. b3 == 0_int32) .or. &
             (b0 == 0_int32 .and. b1 == 0_int32 .and. b2 == 0_int32 .and. b3 == 1_int32)) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "GGUF v1 is unsupported; GGUF v3 required")
    else
      status = ft_status_err(FT_ERR_FORMAT, "invalid GGUF version field")
    end if
  end subroutine detect_version_and_endian

  subroutine read_gguf_string(stream, is_le, max_len, allow_empty, text, status)
    type(ft_stream_t), intent(inout) :: stream
    logical, intent(in) :: is_le, allow_empty
    integer(int64), intent(in) :: max_len
    character(len=:), allocatable, intent(out) :: text
    type(ft_status_t), intent(out) :: status
    integer(int8) :: len_bytes(8)
    integer(int8), allocatable :: raw(:)
    integer(int64) :: slen, k
    logical :: ok

    text = ""
    call ft_stream_read_bytes(stream, len_bytes, 8_int64, status)
    if (.not. ft_is_ok(status)) return

    call ft_decode_u64_checked(len_bytes, 1_int64, is_le, slen, ok)
    if (.not. ok .or. slen > max_len) then
      status = ft_status_err(FT_ERR_LIMIT, "GGUF string length exceeds safety limit")
      return
    end if
    if (.not. allow_empty .and. slen == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "empty identifier string in GGUF")
      return
    end if
    if (slen > ft_stream_remaining(stream)) then
      status = ft_status_err(FT_ERR_TRUNCATED, "GGUF string truncated before EOF")
      return
    end if

    if (slen == 0_int64) then
      text = ""
      status = ft_status_ok()
      return
    end if

    allocate (raw(slen))
    call ft_stream_read_bytes(stream, raw, slen, status)
    if (.not. ft_is_ok(status)) then
      deallocate (raw)
      return
    end if

    if (allocated(text)) deallocate (text)
    allocate (character(len=slen) :: text)
    do k = 1_int64, slen
      text(k:k) = char(ft_u8(raw(k)))
    end do
    deallocate (raw)
  end subroutine read_gguf_string

  subroutine read_kv_entry(stream, is_le, kv, status)
    type(ft_stream_t), intent(inout) :: stream
    logical, intent(in) :: is_le
    type(ft_gguf_kv_t), intent(out) :: kv
    type(ft_status_t), intent(out) :: status
    integer(int8) :: b8(8)
    integer(int64) :: raw_type, arr_type64, arr_len, elem_bytes, total_bytes
    integer(int32) :: bool_byte
    logical :: ok

    call read_gguf_string(stream, is_le, FT_GGUF_MAX_KEY_LEN, .false., kv%key, status)
    if (.not. ft_is_ok(status)) return

    call ft_stream_read_bytes(stream, b8(1:4), 4_int64, status)
    if (.not. ft_is_ok(status)) return
    raw_type = ft_decode_u32(b8(1:4), 1_int64, is_le)
    if (raw_type < 0_int64 .or. raw_type > int(GGUF_TYPE_FLOAT64, int64)) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "unsupported GGUF metadata value type")
      return
    end if
    kv%val_type = int(raw_type, int32)

    select case (kv%val_type)
    case (GGUF_TYPE_UINT8)
      call ft_stream_read_bytes(stream, b8(1:1), 1_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%u_val = ft_u8_i64(b8(1))
    case (GGUF_TYPE_INT8)
      call ft_stream_read_bytes(stream, b8(1:1), 1_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%i_val = int(b8(1), int64)
    case (GGUF_TYPE_UINT16)
      call ft_stream_read_bytes(stream, b8(1:2), 2_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%u_val = int(ft_decode_u16(b8(1:2), 1_int64, is_le), int64)
    case (GGUF_TYPE_INT16)
      call ft_stream_read_bytes(stream, b8(1:2), 2_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%i_val = int(ft_decode_i16(b8(1:2), 1_int64, is_le), int64)
    case (GGUF_TYPE_UINT32)
      call ft_stream_read_bytes(stream, b8(1:4), 4_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%u_val = ft_decode_u32(b8(1:4), 1_int64, is_le)
    case (GGUF_TYPE_INT32)
      call ft_stream_read_bytes(stream, b8(1:4), 4_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%i_val = int(ft_decode_i32(b8(1:4), 1_int64, is_le), int64)
    case (GGUF_TYPE_FLOAT32)
      call ft_stream_read_bytes(stream, b8(1:4), 4_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%f_val = real(ft_decode_f32(b8(1:4), 1_int64, is_le), real64)
    case (GGUF_TYPE_BOOL)
      call ft_stream_read_bytes(stream, b8(1:1), 1_int64, status)
      if (.not. ft_is_ok(status)) return
      bool_byte = ft_u8(b8(1))
      if (bool_byte /= 0_int32 .and. bool_byte /= 1_int32) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid GGUF bool byte (expected 0 or 1)")
        return
      end if
      kv%b_val = (bool_byte == 1_int32)
    case (GGUF_TYPE_STRING)
      call read_gguf_string(stream, is_le, FT_GGUF_MAX_STRING_LEN, .true., kv%s_val, status)
      if (.not. ft_is_ok(status)) return
    case (GGUF_TYPE_ARRAY)
      call ft_stream_read_bytes(stream, b8(1:4), 4_int64, status)
      if (.not. ft_is_ok(status)) return
      arr_type64 = ft_decode_u32(b8(1:4), 1_int64, is_le)
      if (arr_type64 == int(GGUF_TYPE_ARRAY, int64)) then
        status = ft_status_err(FT_ERR_UNSUPPORTED, &
          "nested GGUF metadata arrays are unsupported")
        return
      end if
      if (arr_type64 < 0_int64 .or. arr_type64 > int(GGUF_TYPE_FLOAT64, int64)) then
        status = ft_status_err(FT_ERR_UNSUPPORTED, "unsupported GGUF array element type")
        return
      end if
      kv%arr_type = int(arr_type64, int32)

      call ft_stream_read_bytes(stream, b8, 8_int64, status)
      if (.not. ft_is_ok(status)) return
      call ft_decode_u64_checked(b8, 1_int64, is_le, arr_len, ok)
      if (.not. ok .or. arr_len > FT_GGUF_MAX_ARRAY_LEN) then
        status = ft_status_err(FT_ERR_LIMIT, "GGUF metadata array length exceeds limit")
        return
      end if
      kv%arr_len = arr_len
      kv%arr_data_offset = stream%file_pos

      if (kv%arr_type == GGUF_TYPE_STRING) then
        call validate_string_array(stream, is_le, arr_len, status)
        if (.not. ft_is_ok(status)) return
      else if (kv%arr_type == GGUF_TYPE_BOOL) then
        call validate_bool_array(stream, arr_len, status)
        if (.not. ft_is_ok(status)) return
      else
        elem_bytes = fixed_scalar_bytes(kv%arr_type)
        call ft_safe_mul_i64(arr_len, elem_bytes, total_bytes, ok)
        if (.not. ok) then
          status = ft_status_err(FT_ERR_LIMIT, "GGUF array byte size overflow")
          return
        end if
        call ft_stream_skip(stream, total_bytes, status)
        if (.not. ft_is_ok(status)) return
      end if
    case (GGUF_TYPE_UINT64)
      call ft_stream_read_bytes(stream, b8, 8_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%u_val = ft_decode_i64(b8, 1_int64, is_le)
      kv%u64_high_bit = (kv%u_val < 0_int64)
    case (GGUF_TYPE_INT64)
      call ft_stream_read_bytes(stream, b8, 8_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%i_val = ft_decode_i64(b8, 1_int64, is_le)
    case (GGUF_TYPE_FLOAT64)
      call ft_stream_read_bytes(stream, b8, 8_int64, status)
      if (.not. ft_is_ok(status)) return
      kv%f_val = ft_decode_f64(b8, 1_int64, is_le)
    end select
  end subroutine read_kv_entry

  subroutine validate_string_array(stream, is_le, arr_len, status)
    type(ft_stream_t), intent(inout) :: stream
    logical, intent(in) :: is_le
    integer(int64), intent(in) :: arr_len
    type(ft_status_t), intent(out) :: status
    integer(int8) :: b8(8)
    integer(int64) :: min_bytes, i, slen
    logical :: ok

    status = ft_status_ok()
    call ft_safe_mul_i64(arr_len, 8_int64, min_bytes, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_LIMIT, "GGUF string array size overflow")
      return
    end if
    if (min_bytes > ft_stream_remaining(stream)) then
      status = ft_status_err(FT_ERR_TRUNCATED, "truncated GGUF string array")
      return
    end if

    do i = 1_int64, arr_len
      call ft_stream_read_bytes(stream, b8, 8_int64, status)
      if (.not. ft_is_ok(status)) return
      call ft_decode_u64_checked(b8, 1_int64, is_le, slen, ok)
      if (.not. ok .or. slen > FT_GGUF_MAX_STRING_LEN) then
        status = ft_status_err(FT_ERR_LIMIT, "string array element length exceeds limit")
        return
      end if
      call ft_stream_skip(stream, slen, status)
      if (.not. ft_is_ok(status)) return
    end do
  end subroutine validate_string_array

  subroutine validate_bool_array(stream, arr_len, status)
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: arr_len
    type(ft_status_t), intent(out) :: status
    integer(int8) :: chunk(BOOL_SCAN_CHUNK)
    integer(int64) :: done, take, k
    integer(int32) :: v

    status = ft_status_ok()
    if (arr_len > ft_stream_remaining(stream)) then
      status = ft_status_err(FT_ERR_TRUNCATED, "truncated GGUF bool array")
      return
    end if

    done = 0_int64
    do while (done < arr_len)
      take = min(arr_len - done, BOOL_SCAN_CHUNK)
      call ft_stream_read_bytes(stream, chunk(1:take), take, status)
      if (.not. ft_is_ok(status)) return
      do k = 1_int64, take
        v = ft_u8(chunk(k))
        if (v /= 0_int32 .and. v /= 1_int32) then
          status = ft_status_err(FT_ERR_FORMAT, "invalid bool byte inside GGUF array")
          return
        end if
      end do
      done = done + take
    end do
  end subroutine validate_bool_array

  subroutine read_tensor_entry(stream, is_le, alignment, tensor, status)
    type(ft_stream_t), intent(inout) :: stream
    logical, intent(in) :: is_le
    integer(int64), intent(in) :: alignment
    type(ft_gguf_tensor_t), intent(out) :: tensor
    type(ft_status_t), intent(out) :: status
    integer(int8) :: b8(8)
    integer(int64) :: nd64, d, type64, block_size, block_bytes, n_elem, next_elem, n_blocks
    character(len=:), allocatable :: type_name
    logical :: ok, known

    call read_gguf_string(stream, is_le, FT_GGUF_MAX_TENSOR_NAME_LEN, .false., &
                          tensor%name, status)
    if (.not. ft_is_ok(status)) then
      if (status%code == FT_ERR_LIMIT) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "tensor name length exceeds 64-byte GGUF limit")
      end if
      return
    end if

    call ft_stream_read_bytes(stream, b8(1:4), 4_int64, status)
    if (.not. ft_is_ok(status)) return
    nd64 = ft_decode_u32(b8(1:4), 1_int64, is_le)
    if (nd64 < 1_int64 .or. nd64 > int(FT_GGUF_MAX_DIMS, int64)) then
      status = ft_status_err(FT_ERR_FORMAT, "tensor n_dims outside valid range 1..4")
      return
    end if
    tensor%n_dims = int(nd64, int32)
    tensor%dims = 1_int64

    n_elem = 1_int64
    do d = 1_int64, nd64
      call ft_stream_read_bytes(stream, b8, 8_int64, status)
      if (.not. ft_is_ok(status)) return
      call ft_decode_u64_checked(b8, 1_int64, is_le, tensor%dims(d), ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "tensor dimension overflows int64")
        return
      end if
      if (tensor%dims(d) <= 0_int64) then
        status = ft_status_err(FT_ERR_FORMAT, "tensor dimension must be positive")
        return
      end if
      call ft_safe_mul_i64(n_elem, tensor%dims(d), next_elem, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "tensor element count overflows int64")
        return
      end if
      n_elem = next_elem
    end do
    tensor%n_elements = n_elem

    call ft_stream_read_bytes(stream, b8(1:4), 4_int64, status)
    if (.not. ft_is_ok(status)) return
    type64 = ft_decode_u32(b8(1:4), 1_int64, is_le)
    if (type64 > int(huge(0_int32), int64)) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "unknown GGML tensor type ID")
      return
    end if
    tensor%ggml_type = int(type64, int32)

    call ft_ggml_type_info(tensor%ggml_type, type_name, block_size, block_bytes, known)
    if (.not. known) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "unsupported GGML tensor type for tensor: " // tensor%name)
      return
    end if

    if (mod(tensor%dims(1), block_size) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, &
        "tensor ne[0] is not divisible by " // type_name // " block size")
      return
    end if

    n_blocks = tensor%n_elements / block_size
    call ft_safe_mul_i64(n_blocks, block_bytes, tensor%n_bytes, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_LIMIT, "tensor byte size overflows int64")
      return
    end if

    call ft_stream_read_bytes(stream, b8, 8_int64, status)
    if (.not. ft_is_ok(status)) return
    call ft_decode_u64_checked(b8, 1_int64, is_le, tensor%rel_offset, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_LIMIT, "tensor offset overflows int64")
      return
    end if
    if (mod(tensor%rel_offset, alignment) /= 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, &
        "tensor offset is not a multiple of general.alignment")
      return
    end if
  end subroutine read_tensor_entry

  subroutine extract_alignment(info, alignment, status)
    type(ft_gguf_info_t), intent(in) :: info
    integer(int64), intent(out) :: alignment
    type(ft_status_t), intent(out) :: status
    integer(int64) :: idx, val
    logical :: found

    alignment = FT_GGUF_DEFAULT_ALIGNMENT
    status = ft_status_ok()

    idx = ft_gguf_find_kv(info, "general.alignment")
    if (idx == 0_int64) return

    call ft_gguf_get_int64(info, "general.alignment", val, found)
    if (.not. found .or. val <= 0_int64 .or. val > FT_GGUF_MAX_ALIGNMENT .or. &
        .not. ft_is_pow2_i64(val)) then
      status = ft_status_err(FT_ERR_FORMAT, &
        "invalid general.alignment (must be a positive power of two <= 65536)")
      return
    end if
    alignment = val
  end subroutine extract_alignment

  subroutine extract_split_metadata(info, status)
    type(ft_gguf_info_t), intent(inout) :: info
    type(ft_status_t), intent(out) :: status
    logical :: has_no, has_cnt, has_tcnt
    integer(int64) :: sno, scnt, stcnt

    status = ft_status_ok()
    call ft_gguf_get_int64(info, "split.no", sno, has_no)
    call ft_gguf_get_int64(info, "split.count", scnt, has_cnt)
    call ft_gguf_get_int64(info, "split.tensors.count", stcnt, has_tcnt)

    if (.not. (has_no .or. has_cnt .or. has_tcnt)) then
      info%has_split = .false.
      info%split_no = 0_int64
      info%split_count = 1_int64
      info%split_tensors_count = info%tensor_count
      return
    end if

    if (.not. (has_no .and. has_cnt)) then
      status = ft_status_err(FT_ERR_FORMAT, &
        "incomplete split metadata (need split.no and split.count)")
      return
    end if
    if (scnt < 1_int64 .or. sno < 0_int64 .or. sno >= scnt) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid split.no / split.count range")
      return
    end if
    if (scnt > FT_GGUF_MAX_SHARDS) then
      status = ft_status_err(FT_ERR_LIMIT, "split.count exceeds FT_GGUF_MAX_SHARDS")
      return
    end if
    if (has_tcnt) then
      if (stcnt < info%tensor_count) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "split.tensors.count is smaller than local tensor_count")
        return
      end if
      info%split_tensors_count = stcnt
    else
      info%split_tensors_count = info%tensor_count
    end if

    info%has_split = .true.
    info%split_no = sno
    info%split_count = scnt
  end subroutine extract_split_metadata

  !> Inspect a split GGUF set given any shard path matching *-NNNNN-of-MMMMM.gguf.
  subroutine ft_gguf_inspect_split(path, split_info, status)
    character(len=*), intent(in) :: path
    type(ft_gguf_split_t), intent(out) :: split_info
    type(ft_status_t), intent(out) :: status
    type(ft_gguf_info_t) :: first
    character(len=:), allocatable :: prefix, shard_path
    character(len=32) :: suffix_buf
    integer(int64) :: k, total_t, n_shards, idx, t, total_names, next_t
    character(len=FT_GGUF_MAX_TENSOR_NAME_LEN), allocatable :: all_names(:)
    integer(int64), allocatable :: order(:), work(:)
    integer :: astat
    logical :: ok_add

    call ft_gguf_split_free(split_info)
    call ft_gguf_inspect(path, first, status)
    if (.not. ft_is_ok(status)) return

    if (.not. first%has_split .or. first%split_count == 1_int64) then
      split_info%shard_count = 1_int64
      split_info%total_tensors = first%tensor_count
      allocate (split_info%shards(1))
      split_info%shards(1) = first
      return
    end if

    n_shards = first%split_count
    call parse_split_prefix(trim(path), n_shards, prefix, status)
    if (.not. ft_is_ok(status)) then
      call ft_gguf_free(first)
      return
    end if

    split_info%shard_count = n_shards
    allocate (split_info%shards(n_shards), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating GGUF split shard table")
      call ft_gguf_free(first)
      call ft_gguf_split_free(split_info)
      return
    end if
    total_t = 0_int64

    do k = 1_int64, n_shards
      write (suffix_buf, '(a,i5.5,a,i5.5,a)') "-", k, "-of-", n_shards, ".gguf"
      shard_path = prefix // trim(suffix_buf)
      call ft_gguf_inspect(shard_path, split_info%shards(k), status)
      if (.not. ft_is_ok(status)) then
        call ft_gguf_free(first)
        call ft_gguf_split_free(split_info)
        return
      end if

      if (.not. split_info%shards(k)%has_split .or. &
          split_info%shards(k)%split_count /= n_shards .or. &
          split_info%shards(k)%split_no /= k - 1_int64 .or. &
          split_info%shards(k)%split_tensors_count /= first%split_tensors_count) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "split shard metadata mismatch in: " // shard_path)
        call ft_gguf_free(first)
        call ft_gguf_split_free(split_info)
        return
      end if

      call ft_safe_add_i64(total_t, split_info%shards(k)%tensor_count, next_t, ok_add)
      if (.not. ok_add .or. next_t > FT_GGUF_MAX_TENSOR_COUNT) then
        status = ft_status_err(FT_ERR_LIMIT, "split GGUF total tensor count exceeds cap")
        call ft_gguf_free(first)
        call ft_gguf_split_free(split_info)
        return
      end if
      total_t = next_t
    end do

    if (total_t /= first%split_tensors_count) then
      status = ft_status_err(FT_ERR_FORMAT, &
        "sum of shard tensor counts does not match split.tensors.count")
      call ft_gguf_free(first)
      call ft_gguf_split_free(split_info)
      return
    end if

    split_info%total_tensors = total_t
    total_names = total_t
    if (total_names > 1_int64) then
      allocate (all_names(total_names), order(total_names), work(total_names), stat=astat)
      if (astat /= 0) then
        status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating split tensor name table")
        call ft_gguf_free(first)
        call ft_gguf_split_free(split_info)
        return
      end if
      idx = 0_int64
      do k = 1_int64, n_shards
        do t = 1_int64, split_info%shards(k)%tensor_count
          idx = idx + 1_int64
          all_names(idx) = split_info%shards(k)%tensors(t)%name
          order(idx) = idx
        end do
      end do
      call mergesort_fixed_strings(all_names, order, work, 1_int64, total_names)
      do idx = 1_int64, total_names - 1_int64
        if (all_names(order(idx)) == all_names(order(idx + 1_int64))) then
          status = ft_status_err(FT_ERR_FORMAT, &
            "duplicate tensor name across split shards: " // trim(all_names(order(idx))))
          deallocate (all_names, order, work)
          call ft_gguf_free(first)
          call ft_gguf_split_free(split_info)
          return
        end if
      end do
      deallocate (all_names, order, work)
    end if

    call ft_gguf_free(first)
  end subroutine ft_gguf_inspect_split

  pure subroutine parse_split_prefix(path, expected_count, prefix, status)
    character(len=*), intent(in) :: path
    integer(int64), intent(in) :: expected_count
    character(len=:), allocatable, intent(out) :: prefix
    type(ft_status_t), intent(out) :: status
    integer :: n, p, ios, idx
    integer(int64) :: parsed_no, parsed_cnt
    character(len=1) :: ch

    prefix = ""
    n = len_trim(path)
    ! Expected suffix length: "-00001-of-00003.gguf" = 20 chars
    if (n <= 20) then
      status = ft_status_err(FT_ERR_INVALID_ARG, &
        "split shard path does not match *-NNNNN-of-MMMMM.gguf")
      return
    end if
    p = n - 20
    if (path(p + 1:p + 1) /= "-" .or. path(p + 7:p + 10) /= "-of-" .or. &
        path(p + 16:n) /= ".gguf") then
      status = ft_status_err(FT_ERR_INVALID_ARG, &
        "split shard path does not match *-NNNNN-of-MMMMM.gguf")
      return
    end if

    do idx = p + 2, p + 6
      ch = path(idx:idx)
      if (ch < '0' .or. ch > '9') then
        status = ft_status_err(FT_ERR_INVALID_ARG, "non-digit shard number in filename")
        return
      end if
    end do
    do idx = p + 11, p + 15
      ch = path(idx:idx)
      if (ch < '0' .or. ch > '9') then
        status = ft_status_err(FT_ERR_INVALID_ARG, "non-digit shard count in filename")
        return
      end if
    end do

    read (path(p + 2:p + 6), '(i5)', iostat=ios) parsed_no
    if (ios /= 0 .or. parsed_no < 1_int64) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid shard number in filename")
      return
    end if
    read (path(p + 11:p + 15), '(i5)', iostat=ios) parsed_cnt
    if (ios /= 0 .or. parsed_cnt /= expected_count) then
      status = ft_status_err(FT_ERR_FORMAT, &
        "filename shard count does not match split.count metadata")
      return
    end if

    prefix = path(1:p)
    status = ft_status_ok()
  end subroutine parse_split_prefix

  !> O(N log N) duplicate KV key check.
  subroutine check_duplicate_kv_keys(kvs, status)
    type(ft_gguf_kv_t), intent(in) :: kvs(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: n, i
    integer(int64), allocatable :: order(:), work(:)

    status = ft_status_ok()
    n = size(kvs, kind=int64)
    if (n <= 1_int64) return

    allocate (order(n), work(n))
    do i = 1_int64, n
      order(i) = i
    end do
    call mergesort_kv_keys(kvs, order, work, 1_int64, n)
    do i = 1_int64, n - 1_int64
      if (kvs(order(i))%key == kvs(order(i + 1_int64))%key) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "duplicate GGUF metadata key: " // kvs(order(i))%key)
        deallocate (order, work)
        return
      end if
    end do
    deallocate (order, work)
  end subroutine check_duplicate_kv_keys

  !> O(N log N) duplicate tensor name check.
  subroutine check_duplicate_tensor_names(tensors, status)
    type(ft_gguf_tensor_t), intent(in) :: tensors(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: n, i
    integer(int64), allocatable :: order(:), work(:)

    status = ft_status_ok()
    n = size(tensors, kind=int64)
    if (n <= 1_int64) return

    allocate (order(n), work(n))
    do i = 1_int64, n
      order(i) = i
    end do
    call mergesort_tensor_names(tensors, order, work, 1_int64, n)
    do i = 1_int64, n - 1_int64
      if (tensors(order(i))%name == tensors(order(i + 1_int64))%name) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "duplicate GGUF tensor name: " // tensors(order(i))%name)
        deallocate (order, work)
        return
      end if
    end do
    deallocate (order, work)
  end subroutine check_duplicate_tensor_names

  !> O(N log N) check that no two tensor byte spans overlap.
  subroutine check_overlapping_tensors(tensors, status)
    type(ft_gguf_tensor_t), intent(in) :: tensors(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: n, i, cur_end
    integer(int64), allocatable :: order(:), work(:)
    logical :: ok

    status = ft_status_ok()
    n = size(tensors, kind=int64)
    if (n <= 1_int64) return

    allocate (order(n), work(n))
    do i = 1_int64, n
      order(i) = i
    end do
    call mergesort_tensor_offsets(tensors, order, work, 1_int64, n)
    do i = 1_int64, n - 1_int64
      call ft_safe_add_i64(tensors(order(i))%rel_offset, &
                           tensors(order(i))%n_bytes, cur_end, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "tensor span overflow")
        deallocate (order, work)
        return
      end if
      if (cur_end > tensors(order(i + 1_int64))%rel_offset) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "overlapping tensor spans: " // tensors(order(i))%name // &
          " and " // tensors(order(i + 1_int64))%name)
        deallocate (order, work)
        return
      end if
    end do
    deallocate (order, work)
  end subroutine check_overlapping_tensors

  pure recursive subroutine mergesort_kv_keys(kvs, order, work, lo, hi)
    type(ft_gguf_kv_t), intent(in) :: kvs(:)
    integer(int64), intent(inout) :: order(:), work(:)
    integer(int64), intent(in) :: lo, hi
    integer(int64) :: mid, i, j, k

    if (lo >= hi) return
    mid = lo + (hi - lo) / 2_int64
    call mergesort_kv_keys(kvs, order, work, lo, mid)
    call mergesort_kv_keys(kvs, order, work, mid + 1_int64, hi)
    i = lo; j = mid + 1_int64; k = lo
    do while (i <= mid .and. j <= hi)
      if (kvs(order(i))%key <= kvs(order(j))%key) then
        work(k) = order(i); i = i + 1_int64
      else
        work(k) = order(j); j = j + 1_int64
      end if
      k = k + 1_int64
    end do
    do while (i <= mid)
      work(k) = order(i); i = i + 1_int64; k = k + 1_int64
    end do
    do while (j <= hi)
      work(k) = order(j); j = j + 1_int64; k = k + 1_int64
    end do
    order(lo:hi) = work(lo:hi)
  end subroutine mergesort_kv_keys

  pure recursive subroutine mergesort_tensor_names(tensors, order, work, lo, hi)
    type(ft_gguf_tensor_t), intent(in) :: tensors(:)
    integer(int64), intent(inout) :: order(:), work(:)
    integer(int64), intent(in) :: lo, hi
    integer(int64) :: mid, i, j, k

    if (lo >= hi) return
    mid = lo + (hi - lo) / 2_int64
    call mergesort_tensor_names(tensors, order, work, lo, mid)
    call mergesort_tensor_names(tensors, order, work, mid + 1_int64, hi)
    i = lo; j = mid + 1_int64; k = lo
    do while (i <= mid .and. j <= hi)
      if (tensors(order(i))%name <= tensors(order(j))%name) then
        work(k) = order(i); i = i + 1_int64
      else
        work(k) = order(j); j = j + 1_int64
      end if
      k = k + 1_int64
    end do
    do while (i <= mid)
      work(k) = order(i); i = i + 1_int64; k = k + 1_int64
    end do
    do while (j <= hi)
      work(k) = order(j); j = j + 1_int64; k = k + 1_int64
    end do
    order(lo:hi) = work(lo:hi)
  end subroutine mergesort_tensor_names

  pure recursive subroutine mergesort_tensor_offsets(tensors, order, work, lo, hi)
    type(ft_gguf_tensor_t), intent(in) :: tensors(:)
    integer(int64), intent(inout) :: order(:), work(:)
    integer(int64), intent(in) :: lo, hi
    integer(int64) :: mid, i, j, k

    if (lo >= hi) return
    mid = lo + (hi - lo) / 2_int64
    call mergesort_tensor_offsets(tensors, order, work, lo, mid)
    call mergesort_tensor_offsets(tensors, order, work, mid + 1_int64, hi)
    i = lo; j = mid + 1_int64; k = lo
    do while (i <= mid .and. j <= hi)
      if (tensors(order(i))%rel_offset <= tensors(order(j))%rel_offset) then
        work(k) = order(i); i = i + 1_int64
      else
        work(k) = order(j); j = j + 1_int64
      end if
      k = k + 1_int64
    end do
    do while (i <= mid)
      work(k) = order(i); i = i + 1_int64; k = k + 1_int64
    end do
    do while (j <= hi)
      work(k) = order(j); j = j + 1_int64; k = k + 1_int64
    end do
    order(lo:hi) = work(lo:hi)
  end subroutine mergesort_tensor_offsets

  pure recursive subroutine mergesort_fixed_strings(names, order, work, lo, hi)
    character(len=*), intent(in) :: names(:)
    integer(int64), intent(inout) :: order(:), work(:)
    integer(int64), intent(in) :: lo, hi
    integer(int64) :: mid, i, j, k

    if (lo >= hi) return
    mid = lo + (hi - lo) / 2_int64
    call mergesort_fixed_strings(names, order, work, lo, mid)
    call mergesort_fixed_strings(names, order, work, mid + 1_int64, hi)
    i = lo; j = mid + 1_int64; k = lo
    do while (i <= mid .and. j <= hi)
      if (names(order(i)) <= names(order(j))) then
        work(k) = order(i); i = i + 1_int64
      else
        work(k) = order(j); j = j + 1_int64
      end if
      k = k + 1_int64
    end do
    do while (i <= mid)
      work(k) = order(i); i = i + 1_int64; k = k + 1_int64
    end do
    do while (j <= hi)
      work(k) = order(j); j = j + 1_int64; k = k + 1_int64
    end do
    order(lo:hi) = work(lo:hi)
  end subroutine mergesort_fixed_strings

  pure integer(int64) function ft_gguf_find_kv(info, key)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    integer(int64) :: i

    ft_gguf_find_kv = 0_int64
    if (.not. allocated(info%kvs)) return
    do i = 1_int64, info%kv_count
      if (info%kvs(i)%key == key) then
        ft_gguf_find_kv = i
        return
      end if
    end do
  end function ft_gguf_find_kv

  pure subroutine ft_gguf_get_string(info, key, val, found)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    integer(int64) :: idx

    val = ""
    found = .false.
    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) return
    if (info%kvs(idx)%val_type /= GGUF_TYPE_STRING) return
    val = info%kvs(idx)%s_val
    found = .true.
  end subroutine ft_gguf_get_string

  pure subroutine ft_gguf_get_int64(info, key, val, found)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    integer(int64), intent(out) :: val
    logical, intent(out) :: found
    integer(int64) :: idx

    val = 0_int64
    found = .false.
    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) return
    select case (info%kvs(idx)%val_type)
    case (GGUF_TYPE_UINT8, GGUF_TYPE_UINT16, GGUF_TYPE_UINT32)
      val = info%kvs(idx)%u_val
      found = .true.
    case (GGUF_TYPE_UINT64)
      if (.not. info%kvs(idx)%u64_high_bit) then
        val = info%kvs(idx)%u_val
        found = .true.
      end if
    case (GGUF_TYPE_INT8, GGUF_TYPE_INT16, GGUF_TYPE_INT32, GGUF_TYPE_INT64)
      val = info%kvs(idx)%i_val
      found = .true.
    end select
  end subroutine ft_gguf_get_int64

  pure subroutine ft_gguf_get_real64(info, key, val, found)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    real(real64), intent(out) :: val
    logical, intent(out) :: found
    integer(int64) :: idx

    val = 0.0_real64
    found = .false.
    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) return
    if (info%kvs(idx)%val_type == GGUF_TYPE_FLOAT32 .or. &
        info%kvs(idx)%val_type == GGUF_TYPE_FLOAT64) then
      val = info%kvs(idx)%f_val
      found = .true.
    end if
  end subroutine ft_gguf_get_real64

  pure subroutine ft_gguf_get_bool(info, key, val, found)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    logical, intent(out) :: val
    logical, intent(out) :: found
    integer(int64) :: idx

    val = .false.
    found = .false.
    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) return
    if (info%kvs(idx)%val_type /= GGUF_TYPE_BOOL) return
    val = info%kvs(idx)%b_val
    found = .true.
  end subroutine ft_gguf_get_bool

  pure subroutine ft_gguf_get_array_len(info, key, arr_len, found)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    integer(int64), intent(out) :: arr_len
    logical, intent(out) :: found
    integer(int64) :: idx

    arr_len = 0_int64
    found = .false.
    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) return
    if (info%kvs(idx)%val_type /= GGUF_TYPE_ARRAY) return
    arr_len = info%kvs(idx)%arr_len
    found = .true.
  end subroutine ft_gguf_get_array_len

  !> Read a GGUF STRING array into a flat character pool plus 1-based offsets(1:n+1).
  !> Entry i occupies pool(offsets(i):offsets(i+1)-1).
  subroutine ft_gguf_read_string_array(info, key, offsets, pool, count, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    integer(int64), allocatable, intent(out) :: offsets(:)
    character(len=:), allocatable, intent(out) :: pool
    integer(int64), intent(out) :: count
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int64) :: idx, i, slen, total_chars, next_total, pos, k
    integer(int8) :: b8(8)
    integer(int8), allocatable :: raw(:)
    logical :: ok

    count = 0_int64
    pool = ""
    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing GGUF metadata array: " // trim(key))
      return
    end if
    if (info%kvs(idx)%val_type /= GGUF_TYPE_ARRAY .or. &
        info%kvs(idx)%arr_type /= GGUF_TYPE_STRING) then
      status = ft_status_err(FT_ERR_FORMAT, &
        "expected GGUF string array for key: " // trim(key))
      return
    end if

    count = info%kvs(idx)%arr_len
    allocate (offsets(count + 1_int64))
    offsets(1) = 1_int64

    ! Pass 1: measure total string bytes safely without quadratic reallocations.
    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_stream_skip(stream, info%kvs(idx)%arr_data_offset, status)
    if (.not. ft_is_ok(status)) then
      call ft_stream_close(stream)
      return
    end if

    total_chars = 0_int64
    do i = 1_int64, count
      call ft_stream_read_bytes(stream, b8, 8_int64, status)
      if (.not. ft_is_ok(status)) then
        call ft_stream_close(stream)
        return
      end if
      call ft_decode_u64_checked(b8, 1_int64, info%is_little_endian, slen, ok)
      if (.not. ok .or. slen > FT_GGUF_MAX_STRING_LEN) then
        status = ft_status_err(FT_ERR_LIMIT, "string array item exceeds length limit")
        call ft_stream_close(stream)
        return
      end if
      call ft_safe_add_i64(total_chars, slen, next_total, ok)
      if (.not. ok .or. next_total > FT_GGUF_MAX_STRING_LEN * 4_int64) then
        status = ft_status_err(FT_ERR_LIMIT, "total string array byte pool exceeds limit")
        call ft_stream_close(stream)
        return
      end if
      total_chars = next_total
      offsets(i + 1_int64) = total_chars + 1_int64
      call ft_stream_skip(stream, slen, status)
      if (.not. ft_is_ok(status)) then
        call ft_stream_close(stream)
        return
      end if
    end do
    call ft_stream_close(stream)

    if (allocated(pool)) deallocate (pool)
    allocate (character(len=total_chars) :: pool)
    if (total_chars == 0_int64) then
      status = ft_status_ok()
      return
    end if

    ! Pass 2: populate flat contiguous string pool in one sequential pass.
    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_stream_skip(stream, info%kvs(idx)%arr_data_offset, status)
    if (.not. ft_is_ok(status)) then
      call ft_stream_close(stream)
      return
    end if

    do i = 1_int64, count
      call ft_stream_skip(stream, 8_int64, status)
      if (.not. ft_is_ok(status)) then
        call ft_stream_close(stream)
        return
      end if
      slen = offsets(i + 1_int64) - offsets(i)
      if (slen > 0_int64) then
        allocate (raw(slen))
        call ft_stream_read_bytes(stream, raw, slen, status)
        if (.not. ft_is_ok(status)) then
          deallocate (raw)
          call ft_stream_close(stream)
          return
        end if
        pos = offsets(i)
        do k = 1_int64, slen
          pool(pos + k - 1_int64:pos + k - 1_int64) = char(ft_u8(raw(k)))
        end do
        deallocate (raw)
      end if
    end do
    call ft_stream_close(stream)
    status = ft_status_ok()
  end subroutine ft_gguf_read_string_array

  !> Read a GGUF FLOAT32 metadata array into vals(1:n) with endianness handling.
  subroutine ft_gguf_read_f32_array(info, key, vals, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    real(real32), allocatable, intent(out) :: vals(:)
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int64) :: idx, n, i
    integer(int8) :: b4(4)

    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing GGUF f32 array: " // trim(key))
      return
    end if
    if (info%kvs(idx)%val_type /= GGUF_TYPE_ARRAY .or. &
        info%kvs(idx)%arr_type /= GGUF_TYPE_FLOAT32) then
      status = ft_status_err(FT_ERR_FORMAT, "expected GGUF f32 array: " // trim(key))
      return
    end if

    n = info%kvs(idx)%arr_len
    allocate (vals(n))
    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_stream_skip(stream, info%kvs(idx)%arr_data_offset, status)
    if (.not. ft_is_ok(status)) then
      call ft_stream_close(stream)
      return
    end if

    do i = 1_int64, n
      call ft_stream_read_bytes(stream, b4, 4_int64, status)
      if (.not. ft_is_ok(status)) then
        call ft_stream_close(stream)
        return
      end if
      vals(i) = ft_decode_f32(b4, 1_int64, info%is_little_endian)
    end do
    call ft_stream_close(stream)
    status = ft_status_ok()
  end subroutine ft_gguf_read_f32_array

  !> Read a GGUF INT32 metadata array into vals(1:n) with endianness handling.
  subroutine ft_gguf_read_i32_array(info, key, vals, status)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: key
    integer(int32), allocatable, intent(out) :: vals(:)
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int64) :: idx, n, i
    integer(int8) :: b4(4)

    idx = ft_gguf_find_kv(info, key)
    if (idx == 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "missing GGUF i32 array: " // trim(key))
      return
    end if
    if (info%kvs(idx)%val_type /= GGUF_TYPE_ARRAY .or. &
        info%kvs(idx)%arr_type /= GGUF_TYPE_INT32) then
      status = ft_status_err(FT_ERR_FORMAT, "expected GGUF i32 array: " // trim(key))
      return
    end if

    n = info%kvs(idx)%arr_len
    allocate (vals(n))
    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_stream_skip(stream, info%kvs(idx)%arr_data_offset, status)
    if (.not. ft_is_ok(status)) then
      call ft_stream_close(stream)
      return
    end if

    do i = 1_int64, n
      call ft_stream_read_bytes(stream, b4, 4_int64, status)
      if (.not. ft_is_ok(status)) then
        call ft_stream_close(stream)
        return
      end if
      vals(i) = ft_decode_i32(b4, 1_int64, info%is_little_endian)
    end do
    call ft_stream_close(stream)
    status = ft_status_ok()
  end subroutine ft_gguf_read_i32_array

  !> Find a tensor by exact name, returning 1-based index or 0 if not found.
  pure function ft_gguf_find_tensor(info, name) result(idx)
    type(ft_gguf_info_t), intent(in) :: info
    character(len=*), intent(in) :: name
    integer(int64) :: idx, i

    idx = 0_int64
    if (.not. allocated(info%tensors)) return
    do i = 1_int64, info%tensor_count
      if (allocated(info%tensors(i)%name)) then
        if (info%tensors(i)%name == name) then
          idx = i
          return
        end if
      end if
    end do
  end function ft_gguf_find_tensor

  !> Read raw tensor payload bytes into an int8 array with full bounds checking.
  subroutine ft_gguf_read_tensor_bytes(info, tensor_idx, raw, status)
    type(ft_gguf_info_t), intent(in) :: info
    integer(int64), intent(in) :: tensor_idx
    integer(int8), allocatable, intent(out) :: raw(:)
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int64) :: n_bytes, abs_off, end_off
    logical :: ok

    if (.not. allocated(info%path) .or. .not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "GGUF info is not initialized")
      return
    end if
    if (tensor_idx < 1_int64 .or. tensor_idx > info%tensor_count) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tensor index out of range")
      return
    end if

    n_bytes = info%tensors(tensor_idx)%n_bytes
    abs_off = info%tensors(tensor_idx)%abs_offset
    if (n_bytes < 0_int64 .or. abs_off < 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "negative tensor offset or byte size")
      return
    end if
    call ft_safe_add_i64(abs_off, n_bytes, end_off, ok)
    if (.not. ok .or. end_off > info%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, "tensor data exceeds GGUF file size")
      return
    end if

    if (n_bytes == 0_int64) then
      allocate (raw(0))
      status = ft_status_ok()
      return
    end if

    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_gguf_read_tensor_bytes_stream(info, stream, tensor_idx, raw, status)
    call ft_stream_close(stream)
  end subroutine ft_gguf_read_tensor_bytes

  !> Read raw tensor bytes from an already-open persistent stream using O(1) seek.
  subroutine ft_gguf_read_tensor_bytes_stream(info, stream, tensor_idx, raw, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: tensor_idx
    integer(int8), allocatable, intent(out) :: raw(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: n_bytes, abs_off, end_off
    integer :: astat
    logical :: ok

    if (.not. allocated(info%path) .or. .not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "GGUF info is not initialized")
      return
    end if
    if (tensor_idx < 1_int64 .or. tensor_idx > info%tensor_count) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tensor index out of range")
      return
    end if
    n_bytes = info%tensors(tensor_idx)%n_bytes
    abs_off = info%tensors(tensor_idx)%abs_offset
    if (n_bytes < 0_int64 .or. abs_off < 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "negative tensor offset or byte size")
      return
    end if
    call ft_safe_add_i64(abs_off, n_bytes, end_off, ok)
    if (.not. ok .or. end_off > info%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, "tensor data exceeds GGUF file size")
      return
    end if

    allocate (raw(n_bytes), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating tensor byte buffer")
      return
    end if
    if (n_bytes == 0_int64) then
      status = ft_status_ok()
      return
    end if
    call ft_stream_seek(stream, abs_off, status)
    if (.not. ft_is_ok(status)) return
    call ft_stream_read_bytes(stream, raw, n_bytes, status)
  end subroutine ft_gguf_read_tensor_bytes_stream

  !> Read a contiguous byte range [rel_off, rel_off + n_bytes) from a GGUF tensor
  !> without loading the whole tensor into temporary memory (ideal for 3D MoE slices).
  subroutine ft_gguf_read_tensor_range_bytes(info, tensor_idx, rel_off, n_bytes, raw, status)
    type(ft_gguf_info_t), intent(in) :: info
    integer(int64), intent(in) :: tensor_idx, rel_off, n_bytes
    integer(int8), allocatable, intent(out) :: raw(:)
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int64) :: abs_off, slice_off, end_off, t_bytes
    logical :: ok

    if (.not. allocated(info%path) .or. .not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "GGUF info is not initialized")
      return
    end if
    if (tensor_idx < 1_int64 .or. tensor_idx > info%tensor_count) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tensor index out of range")
      return
    end if

    t_bytes = info%tensors(tensor_idx)%n_bytes
    abs_off = info%tensors(tensor_idx)%abs_offset
    if (rel_off < 0_int64 .or. n_bytes < 0_int64 .or. abs_off < 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "negative tensor slice offset or byte size")
      return
    end if
    call ft_safe_add_i64(rel_off, n_bytes, end_off, ok)
    if (.not. ok .or. end_off > t_bytes) then
      status = ft_status_err(FT_ERR_FORMAT, "tensor slice exceeds tensor byte size")
      return
    end if
    call ft_safe_add_i64(abs_off, rel_off, slice_off, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_FORMAT, "tensor slice offset overflow")
      return
    end if
    call ft_safe_add_i64(slice_off, n_bytes, end_off, ok)
    if (.not. ok .or. end_off > info%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, "tensor slice exceeds GGUF file size")
      return
    end if

    if (n_bytes == 0_int64) then
      allocate (raw(0))
      status = ft_status_ok()
      return
    end if

    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_gguf_read_tensor_range_stream(info, stream, tensor_idx, rel_off, n_bytes, raw, status)
    call ft_stream_close(stream)
  end subroutine ft_gguf_read_tensor_range_bytes

  !> Read a contiguous tensor byte slice from an already-open persistent stream.
  subroutine ft_gguf_read_tensor_range_stream(info, stream, tensor_idx, rel_off, n_bytes, raw, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: tensor_idx, rel_off, n_bytes
    integer(int8), allocatable, intent(out) :: raw(:)
    type(ft_status_t), intent(out) :: status
    integer(int64) :: abs_off, slice_off, end_off, t_bytes
    integer :: astat
    logical :: ok

    if (.not. allocated(info%path) .or. .not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "GGUF info is not initialized")
      return
    end if
    if (tensor_idx < 1_int64 .or. tensor_idx > info%tensor_count) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tensor index out of range")
      return
    end if
    t_bytes = info%tensors(tensor_idx)%n_bytes
    abs_off = info%tensors(tensor_idx)%abs_offset
    if (rel_off < 0_int64 .or. n_bytes < 0_int64 .or. abs_off < 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "negative tensor slice offset or byte size")
      return
    end if
    call ft_safe_add_i64(rel_off, n_bytes, end_off, ok)
    if (.not. ok .or. end_off > t_bytes) then
      status = ft_status_err(FT_ERR_FORMAT, "tensor slice exceeds tensor byte size")
      return
    end if
    call ft_safe_add_i64(abs_off, rel_off, slice_off, ok)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_FORMAT, "tensor slice offset overflow")
      return
    end if
    call ft_safe_add_i64(slice_off, n_bytes, end_off, ok)
    if (.not. ok .or. end_off > info%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, "tensor slice exceeds GGUF file size")
      return
    end if

    allocate (raw(n_bytes), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating tensor slice buffer")
      return
    end if
    if (n_bytes == 0_int64) then
      status = ft_status_ok()
      return
    end if
    call ft_stream_seek(stream, slice_off, status)
    if (.not. ft_is_ok(status)) return
    call ft_stream_read_bytes(stream, raw, n_bytes, status)
  end subroutine ft_gguf_read_tensor_range_stream

  !> Read an F32 tensor into a contiguous real32 vector using chunked stream I/O
  !> and explicit endianness decoding (no convert= extension, low peak memory).
  subroutine ft_gguf_read_tensor_f32(info, tensor_idx, values, status)
    type(ft_gguf_info_t), intent(in) :: info
    integer(int64), intent(in) :: tensor_idx
    real(real32), allocatable, intent(out) :: values(:)
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream

    if (.not. allocated(info%path) .or. .not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "GGUF info is not initialized")
      return
    end if
    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_gguf_read_tensor_f32_stream(info, stream, tensor_idx, values, status)
    call ft_stream_close(stream)
  end subroutine ft_gguf_read_tensor_f32

  !> Read an F32 tensor from an already-open persistent stream using O(1) seek.
  subroutine ft_gguf_read_tensor_f32_stream(info, stream, tensor_idx, values, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: tensor_idx
    real(real32), allocatable, intent(out) :: values(:)
    type(ft_status_t), intent(out) :: status
    integer(int64), parameter :: CHUNK_ELEMS = 16384_int64
    integer(int8) :: chunk(4_int64 * CHUNK_ELEMS)
    integer(int64) :: n_elem, n_bytes, abs_off, end_off, pos_elem, take, k
    integer :: astat
    logical :: ok

    if (.not. allocated(info%path) .or. .not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "GGUF info is not initialized")
      return
    end if
    if (tensor_idx < 1_int64 .or. tensor_idx > info%tensor_count) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tensor index out of range")
      return
    end if
    if (info%tensors(tensor_idx)%ggml_type /= GGML_TYPE_F32) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "tensor is not GGML_TYPE_F32")
      return
    end if
    n_elem = info%tensors(tensor_idx)%n_elements
    n_bytes = info%tensors(tensor_idx)%n_bytes
    abs_off = info%tensors(tensor_idx)%abs_offset
    if (n_elem < 0_int64 .or. n_bytes /= 4_int64 * n_elem .or. abs_off < 0_int64) then
      status = ft_status_err(FT_ERR_FORMAT, "inconsistent F32 tensor element/byte count")
      return
    end if
    call ft_safe_add_i64(abs_off, n_bytes, end_off, ok)
    if (.not. ok .or. end_off > info%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, "F32 tensor exceeds GGUF file size")
      return
    end if

    allocate (values(n_elem), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for F32 tensor")
      return
    end if
    if (n_elem == 0_int64) then
      status = ft_status_ok()
      return
    end if
    call ft_stream_seek(stream, abs_off, status)
    if (.not. ft_is_ok(status)) return

    pos_elem = 0_int64
    do while (pos_elem < n_elem)
      take = min(CHUNK_ELEMS, n_elem - pos_elem)
      call ft_stream_read_bytes(stream, chunk, 4_int64 * take, status)
      if (.not. ft_is_ok(status)) return
      do k = 1_int64, take
        values(pos_elem + k) = ft_decode_f32(chunk, 4_int64 * (k - 1_int64) + 1_int64, &
                                             info%is_little_endian)
      end do
      pos_elem = pos_elem + take
    end do
    status = ft_status_ok()
  end subroutine ft_gguf_read_tensor_f32_stream

  !> Print a polished 80-column plain-text summary matching docs/gguf.md section 8.
  subroutine ft_gguf_print_info(info, unit)
    type(ft_gguf_info_t), intent(in) :: info
    integer, intent(in) :: unit
    character(len=:), allocatable :: arch, mname, tok_model, tname, shape_str
    character(len=26) :: name_col
    character(len=16) :: shape_col
    character(len=6) :: type_col
    integer(int64) :: i, ival, vocab_len, type_counts(0:30)
    integer(int32) :: gt
    real(real64) :: rval
    logical :: found

    write (unit, '(a)') "=============================================================================="
    write (unit, '(a)') "FORTRANSFORMER GGUF v3 INSPECTOR"
    write (unit, '(a)') "=============================================================================="
    write (unit, '(a,a)') "  file           ", info%path
    write (unit, '(a,i0,a,i0,a,a)') "  header         GGUF v", info%version, &
      "   size=", info%file_size, " B   order=", &
      trim(merge("little-endian", "big-endian   ", info%is_little_endian))
    write (unit, '(a,i0,a,i0,a,i0,a,i0)') "  layout         align=", info%alignment, &
      "   data_offset=", info%data_offset, "   kvs=", info%kv_count, &
      "   tensors=", info%tensor_count
    write (unit, '(a,i0,a,i0,a,a)') "  accounting     data+tensors=", &
      info%data_offset + info%total_tensor_bytes, " B   file_size=", info%file_size, &
      " B   exact=", trim(merge("YES", "NO ", &
      info%data_offset + info%total_tensor_bytes == info%file_size))

    if (info%has_split) then
      write (unit, '(a,i0,a,i0,a,i0)') "  split          shard=", info%split_no, &
        "   count=", info%split_count, "   total_tensors=", info%split_tensors_count
    end if

    call ft_gguf_get_string(info, "general.architecture", arch, found)
    if (found) write (unit, '(a,a)') "  architecture   ", ft_display_text(arch, .true.)
    call ft_gguf_get_string(info, "general.name", mname, found)
    if (found) write (unit, '(a,a)') "  name           ", ft_display_text(mname, .true.)

    if (len(arch) > 0) then
      call ft_gguf_get_int64(info, arch // ".context_length", ival, found)
      if (found) write (unit, '(a,i0)') "  context_len    ", ival
      call ft_gguf_get_int64(info, arch // ".embedding_length", ival, found)
      if (found) write (unit, '(a,i0)') "  embedding_len  ", ival
      call ft_gguf_get_int64(info, arch // ".block_count", ival, found)
      if (found) write (unit, '(a,i0)') "  block_count    ", ival
      call ft_gguf_get_int64(info, arch // ".feed_forward_length", ival, found)
      if (found) write (unit, '(a,i0)') "  ff_length      ", ival
      call ft_gguf_get_int64(info, arch // ".attention.head_count", ival, found)
      if (found) write (unit, '(a,i0)') "  head_count     ", ival
      call ft_gguf_get_int64(info, arch // ".attention.head_count_kv", ival, found)
      if (found) write (unit, '(a,i0)') "  head_count_kv  ", ival
      call ft_gguf_get_real64(info, arch // ".attention.layer_norm_rms_epsilon", rval, found)
      if (found) write (unit, '(a,es12.5)') "  rms_epsilon    ", rval
      call ft_gguf_get_real64(info, arch // ".rope.freq_base", rval, found)
      if (found) write (unit, '(a,es12.5)') "  rope_freq_base ", rval
      call ft_gguf_get_int64(info, arch // ".rope.dimension_count", ival, found)
      if (found) write (unit, '(a,i0)') "  rope_dims      ", ival
      call ft_gguf_get_int64(info, arch // ".expert_count", ival, found)
      if (found) then
        write (unit, '(a,i0)', advance='no') "  experts        ", ival
        call ft_gguf_get_int64(info, arch // ".expert_used_count", ival, found)
        if (found) then
          write (unit, '(a,i0,a)') " (used=", ival, ")"
        else
          write (unit, '(a)') ""
        end if
      end if
      call ft_gguf_get_int64(info, arch // ".expert_feed_forward_length", ival, found)
      if (found) write (unit, '(a,i0)') "  expert_ff_len  ", ival
    end if

    call ft_gguf_get_string(info, "tokenizer.ggml.model", tok_model, found)
    if (found) write (unit, '(a,a)') "  tokenizer      ", ft_display_text(tok_model, .true.)
    call ft_gguf_get_array_len(info, "tokenizer.ggml.tokens", vocab_len, found)
    if (found) write (unit, '(a,i0)') "  vocab_size     ", vocab_len

    if (info%tensor_count > 0_int64) then
      type_counts = 0_int64
      do i = 1_int64, info%tensor_count
        gt = info%tensors(i)%ggml_type
        if (gt >= 0_int32 .and. gt <= 30_int32) type_counts(gt) = type_counts(gt) + 1_int64
      end do
      write (unit, '(a)', advance='no') "  quant_mix     "
      do gt = 0_int32, 30_int32
        if (type_counts(gt) > 0_int64) then
          write (unit, '(1x,a,a,i0)', advance='no') ft_ggml_type_name(gt), ":", type_counts(gt)
        end if
      end do
      write (unit, '(a)') ""
    end if

    write (unit, '(a)') "----------------------------------------------------------------------------------------------"
    write (unit, '(a)') "     #  name                       shape (ne[0]..)  type         bytes          rel          abs"
    write (unit, '(a)') "----------------------------------------------------------------------------------------------"
    do i = 1_int64, info%tensor_count
      tname = ft_ggml_type_name(info%tensors(i)%ggml_type)
      shape_str = format_shape(info%tensors(i)%n_dims, info%tensors(i)%dims)
      name_col = ft_display_text(info%tensors(i)%name, .true.)
      shape_col = shape_str
      type_col = tname
      write (unit, '(1x,i6,2x,a26,1x,a16,1x,a6,1x,i12,1x,i12,1x,i12)') &
        i, name_col, shape_col, type_col, info%tensors(i)%n_bytes, &
        info%tensors(i)%rel_offset, info%tensors(i)%abs_offset
    end do
    write (unit, '(a)') "============================================================================================"
  end subroutine ft_gguf_print_info

  pure function format_shape(n_dims, dims) result(text)
    integer(int32), intent(in) :: n_dims
    integer(int64), intent(in) :: dims(4)
    character(len=:), allocatable :: text
    character(len=32) :: num
    integer(int32) :: d

    text = "["
    do d = 1_int32, n_dims
      write (num, '(i0)') dims(d)
      if (d > 1_int32) text = text // ","
      text = text // trim(num)
    end do
    text = text // "]"
  end function format_shape

end module ft_gguf
