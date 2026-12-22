!> Pure standard Fortran 2018 Safetensors v1 binary format inspector and tensor reader.
!>
!> Wire contract (Hugging Face safetensors specification):
!>   - Bytes [0..7]: little-endian uint64 header byte length N (capped at 100 MiB).
!>   - Bytes [8..8+N-1]: UTF-8 JSON object with optional "__metadata__" object and
!>     tensor entries {"dtype": "...", "shape": [...], "data_offsets": [begin, end]}.
!>   - Bytes [8+N..file_size-1]: contiguous little-endian tensor payloads (C-contiguous,
!>     last axis fastest; unlike GGUF, no implicit transposition is assumed).
!>
!> Safety invariants:
!>   - Uses standard access="stream" I/O only (zero mmap, zero C, zero external deps).
!>   - Strict int64 overflow checks on shape products and byte ranges.
!>   - Verifies begin <= end, (end - begin) == product(shape) * elem_bytes,
!>     8 + N + end <= file_size, no duplicate tensor names, and no overlapping ranges.
!>   - Sanitizes untrusted metadata/tensor strings before terminal display.
module ft_safetensors
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_utf8, only: ft_display_text
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_IO, FT_ERR_TRUNCATED, FT_ERR_FORMAT, &
                       FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, FT_ERR_INVALID_ARG
  use ft_bytes, only: ft_stream_t, ft_stream_open, ft_stream_close, &
                      ft_stream_seek, ft_stream_read_bytes, &
                      ft_decode_u64_checked, ft_decode_f32, ft_decode_f64, &
                      ft_safe_add_i64, ft_safe_mul_i64
  use ft_f16, only: ft_f16_decode_bytes, ft_bf16_decode_bytes
  implicit none
  private

  public :: FT_ST_MAX_HEADER_BYTES, FT_ST_MAX_TENSORS, FT_ST_MAX_DIMS
  public :: ft_st_tensor_t, ft_st_info_t
  public :: ft_safetensors_dtype_bytes, ft_safetensors_inspect, ft_safetensors_free, &
            ft_safetensors_find_tensor, ft_safetensors_read_tensor_bytes, &
            ft_safetensors_read_tensor_f32, ft_safetensors_print_info

  integer(int64), parameter :: FT_ST_MAX_HEADER_BYTES = 104857600_int64 ! 100 MiB
  integer(int64), parameter :: FT_ST_MAX_TENSORS      = 1048576_int64
  integer, parameter        :: FT_ST_MAX_DIMS         = 8
  integer, parameter        :: FT_ST_MAX_NAME_LEN     = 256

  type :: ft_st_tensor_t
    character(len=:), allocatable :: name
    character(len=8) :: dtype = ""
    integer :: n_dims = 0
    integer(int64) :: shape(FT_ST_MAX_DIMS) = 1_int64
    integer(int64) :: n_elements = 1_int64
    integer(int64) :: data_begin = 0_int64
    integer(int64) :: data_end = 0_int64
    integer(int64) :: abs_offset = 0_int64
    integer(int64) :: n_bytes = 0_int64
  end type ft_st_tensor_t

  type :: ft_st_info_t
    character(len=:), allocatable :: path
    integer(int64) :: file_size = 0_int64
    integer(int64) :: header_size = 0_int64
    integer(int64) :: data_offset = 0_int64
    integer(int64) :: tensor_count = 0_int64
    integer(int64) :: total_tensor_bytes = 0_int64
    character(len=:), allocatable :: format_meta
    type(ft_st_tensor_t), allocatable :: tensors(:)
  end type ft_st_info_t

contains

  pure integer(int64) function ft_safetensors_dtype_bytes(dtype) result(b)
    character(len=*), intent(in) :: dtype
    select case (trim(dtype))
    case ("BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3")
      b = 1_int64
    case ("F16", "BF16", "I16", "U16")
      b = 2_int64
    case ("F32", "I32", "U32")
      b = 4_int64
    case ("F64", "I64", "U64")
      b = 8_int64
    case default
      b = -1_int64
    end select
  end function ft_safetensors_dtype_bytes

  subroutine ft_safetensors_free(info)
    type(ft_st_info_t), intent(inout) :: info
    if (allocated(info%path)) deallocate (info%path)
    if (allocated(info%format_meta)) deallocate (info%format_meta)
    if (allocated(info%tensors)) deallocate (info%tensors)
    info%file_size = 0_int64
    info%header_size = 0_int64
    info%data_offset = 0_int64
    info%tensor_count = 0_int64
    info%total_tensor_bytes = 0_int64
  end subroutine ft_safetensors_free

  pure subroutine skip_ws(s, p)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    integer :: n
    character(len=1) :: c
    n = len(s)
    do while (p <= n)
      c = s(p:p)
      if (c /= ' ' .and. c /= char(9) .and. c /= char(10) .and. c /= char(13)) exit
      p = p + 1
    end do
  end subroutine skip_ws

  subroutine parse_json_str(s, p, out_str, ok)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    character(len=:), allocatable, intent(out) :: out_str
    logical, intent(out) :: ok
    character(len=:), allocatable :: buf
    integer :: n, pos, astat
    character(len=1) :: ch

    ok = .false.
    out_str = ""
    call skip_ws(s, p)
    n = len(s)
    if (p > n) return
    if (s(p:p) /= '"') return
    p = p + 1
    allocate (character(len=max(1, min(n - p + 1, 65536))) :: buf, stat=astat)
    if (astat /= 0) return
    pos = 0
    do while (p <= n)
      ch = s(p:p)
      if (ch == '"') then
        out_str = buf(1:pos)
        p = p + 1
        ok = .true.
        return
      else if (ch == '\') then
        if (p + 1 > n) return
        ch = s(p + 1:p + 1)
        if (pos + 1 > len(buf)) return
        select case (ch)
        case ('"', '\', '/'); pos = pos + 1; buf(pos:pos) = ch; p = p + 2
        case ('n'); pos = pos + 1; buf(pos:pos) = char(10); p = p + 2
        case ('r'); pos = pos + 1; buf(pos:pos) = char(13); p = p + 2
        case ('t'); pos = pos + 1; buf(pos:pos) = char(9);  p = p + 2
        case ('b'); pos = pos + 1; buf(pos:pos) = char(8);  p = p + 2
        case ('f'); pos = pos + 1; buf(pos:pos) = char(12); p = p + 2
        case ('u')
          if (p + 5 > n) return
          pos = pos + 1; buf(pos:pos) = '?'; p = p + 6
        case default
          return
        end select
      else
        if (iachar(ch) < 32) return
        if (pos + 1 > len(buf)) return
        pos = pos + 1
        buf(pos:pos) = ch
        p = p + 1
      end if
    end do
  end subroutine parse_json_str

  subroutine parse_json_i64(s, p, val, ok)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    integer(int64), intent(out) :: val
    logical, intent(out) :: ok
    integer :: n, d
    integer(int64) :: acc, lim

    ok = .false.
    val = 0_int64
    call skip_ws(s, p)
    n = len(s)
    if (p > n) return
    if (s(p:p) < '0' .or. s(p:p) > '9') return
    if (s(p:p) == '0' .and. p + 1 <= n) then
      if (s(p + 1:p + 1) >= '0' .and. s(p + 1:p + 1) <= '9') return
    end if
    acc = 0_int64
    lim = huge(0_int64)
    do while (p <= n)
      if (s(p:p) < '0' .or. s(p:p) > '9') exit
      d = iachar(s(p:p)) - iachar('0')
      if (acc > (lim - int(d, int64)) / 10_int64) return
      acc = acc * 10_int64 + int(d, int64)
      p = p + 1
    end do
    val = acc
    ok = .true.
  end subroutine parse_json_i64

  recursive subroutine skip_json_value(s, p, depth, ok)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    integer, intent(in) :: depth
    logical, intent(out) :: ok
    character(len=:), allocatable :: dummy
    integer :: n

    ok = .false.
    if (depth > 32) return
    call skip_ws(s, p)
    n = len(s)
    if (p > n) return
    select case (s(p:p))
    case ('"')
      call parse_json_str(s, p, dummy, ok)
    case ('{')
      p = p + 1
      call skip_ws(s, p)
      if (p <= n) then
        if (s(p:p) == '}') then
          p = p + 1; ok = .true.; return
        end if
      end if
      do
        call parse_json_str(s, p, dummy, ok)
        if (.not. ok) return
        call skip_ws(s, p)
        if (p > n) then; ok = .false.; return; end if
        if (s(p:p) /= ':') then; ok = .false.; return; end if
        p = p + 1
        call skip_json_value(s, p, depth + 1, ok)
        if (.not. ok) return
        call skip_ws(s, p)
        if (p > n) then; ok = .false.; return; end if
        if (s(p:p) == '}') then
          p = p + 1; ok = .true.; return
        else if (s(p:p) == ',') then
          p = p + 1
        else
          ok = .false.; return
        end if
      end do
    case ('[')
      p = p + 1
      call skip_ws(s, p)
      if (p <= n) then
        if (s(p:p) == ']') then
          p = p + 1; ok = .true.; return
        end if
      end if
      do
        call skip_json_value(s, p, depth + 1, ok)
        if (.not. ok) return
        call skip_ws(s, p)
        if (p > n) then; ok = .false.; return; end if
        if (s(p:p) == ']') then
          p = p + 1; ok = .true.; return
        else if (s(p:p) == ',') then
          p = p + 1
        else
          ok = .false.; return
        end if
      end do
    case default
      do while (p <= n)
        if (s(p:p) == ',' .or. s(p:p) == '}' .or. s(p:p) == ']' .or. &
            s(p:p) == ' ' .or. s(p:p) == char(9) .or. s(p:p) == char(10) .or. s(p:p) == char(13)) exit
        p = p + 1
      end do
      ok = .true.
    end select
  end subroutine skip_json_value

  subroutine parse_tensor_entry(s, p, t_out, status)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    type(ft_st_tensor_t), intent(inout) :: t_out
    type(ft_status_t), intent(out) :: status
    character(len=:), allocatable :: fld, sval
    integer(int64) :: v64, elem_b, nelem, next_nelem, expected_b
    integer :: n, n_off
    logical :: ok, has_dtype, has_shape, has_off, ok_mul

    status = ft_status_ok()
    has_dtype = .false.; has_shape = .false.; has_off = .false.
    call skip_ws(s, p)
    n = len(s)
    if (p > n) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected end of safetensors header")
      return
    end if
    if (s(p:p) /= '{') then
      status = ft_status_err(FT_ERR_FORMAT, "expected '{' for safetensors tensor object")
      return
    end if
    p = p + 1
    call skip_ws(s, p)
    if (p <= n) then
      if (s(p:p) == '}') then
        status = ft_status_err(FT_ERR_FORMAT, "empty safetensors tensor object")
        return
      end if
    end if

    do
      call parse_json_str(s, p, fld, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_FORMAT, "invalid field key in safetensors tensor entry")
        return
      end if
      call skip_ws(s, p)
      if (p > n) then
        status = ft_status_err(FT_ERR_FORMAT, "truncated safetensors tensor entry")
        return
      end if
      if (s(p:p) /= ':') then
        status = ft_status_err(FT_ERR_FORMAT, "expected ':' in safetensors tensor entry")
        return
      end if
      p = p + 1
      call skip_ws(s, p)

      if (fld == "dtype") then
        call parse_json_str(s, p, sval, ok)
        if (.not. ok .or. len(sval) == 0 .or. len(sval) > 8) then
          status = ft_status_err(FT_ERR_FORMAT, "invalid dtype in safetensors entry")
          return
        end if
        t_out%dtype = sval
        has_dtype = .true.
      else if (fld == "shape") then
        if (p > n) then
          status = ft_status_err(FT_ERR_FORMAT, "truncated shape array")
          return
        end if
        if (s(p:p) /= '[') then
          status = ft_status_err(FT_ERR_FORMAT, "expected '[' for shape")
          return
        end if
        p = p + 1
        t_out%n_dims = 0
        call skip_ws(s, p)
        if (p <= n) then
          if (s(p:p) == ']') then
            p = p + 1
            has_shape = .true.
          end if
        end if
        if (.not. has_shape) then
          do
            call parse_json_i64(s, p, v64, ok)
            if (.not. ok) then
              status = ft_status_err(FT_ERR_FORMAT, "invalid integer in safetensors shape")
              return
            end if
            if (t_out%n_dims >= FT_ST_MAX_DIMS) then
              status = ft_status_err(FT_ERR_LIMIT, "safetensors rank exceeds FT_ST_MAX_DIMS")
              return
            end if
            t_out%n_dims = t_out%n_dims + 1
            t_out%shape(t_out%n_dims) = v64
            call skip_ws(s, p)
            if (p > n) then
              status = ft_status_err(FT_ERR_FORMAT, "unterminated shape array")
              return
            end if
            if (s(p:p) == ']') then
              p = p + 1; has_shape = .true.; exit
            else if (s(p:p) == ',') then
              p = p + 1
            else
              status = ft_status_err(FT_ERR_FORMAT, "expected ',' or ']' in shape array")
              return
            end if
          end do
        end if
      else if (fld == "data_offsets") then
        if (p > n) then
          status = ft_status_err(FT_ERR_FORMAT, "truncated data_offsets array")
          return
        end if
        if (s(p:p) /= '[') then
          status = ft_status_err(FT_ERR_FORMAT, "expected '[' for data_offsets")
          return
        end if
        p = p + 1
        n_off = 0
        do
          call parse_json_i64(s, p, v64, ok)
          if (.not. ok) then
            status = ft_status_err(FT_ERR_FORMAT, "invalid integer in data_offsets")
            return
          end if
          n_off = n_off + 1
          if (n_off == 1) then
            t_out%data_begin = v64
          else if (n_off == 2) then
            t_out%data_end = v64
          else
            status = ft_status_err(FT_ERR_FORMAT, "data_offsets must contain exactly 2 integers")
            return
          end if
          call skip_ws(s, p)
          if (p > n) then
            status = ft_status_err(FT_ERR_FORMAT, "unterminated data_offsets array")
            return
          end if
          if (s(p:p) == ']') then
            p = p + 1; exit
          else if (s(p:p) == ',') then
            p = p + 1
          else
            status = ft_status_err(FT_ERR_FORMAT, "expected ',' or ']' in data_offsets")
            return
          end if
        end do
        if (n_off /= 2) then
          status = ft_status_err(FT_ERR_FORMAT, "data_offsets must have [begin, end]")
          return
        end if
        has_off = .true.
      else
        call skip_json_value(s, p, 1, ok)
        if (.not. ok) then
          status = ft_status_err(FT_ERR_FORMAT, "malformed value in safetensors entry")
          return
        end if
      end if

      call skip_ws(s, p)
      if (p > n) then
        status = ft_status_err(FT_ERR_FORMAT, "unterminated safetensors tensor object")
        return
      end if
      if (s(p:p) == '}') then
        p = p + 1; exit
      else if (s(p:p) == ',') then
        p = p + 1
      else
        status = ft_status_err(FT_ERR_FORMAT, "expected ',' or '}' in safetensors entry")
        return
      end if
    end do

    if (.not. (has_dtype .and. has_shape .and. has_off)) then
      status = ft_status_err(FT_ERR_FORMAT, "safetensors entry missing dtype, shape, or data_offsets")
      return
    end if
    elem_b = ft_safetensors_dtype_bytes(t_out%dtype)
    if (elem_b <= 0_int64) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "unsupported safetensors dtype: " // trim(t_out%dtype))
      return
    end if
    if (t_out%data_begin < 0_int64 .or. t_out%data_end < t_out%data_begin) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid safetensors data_offsets ordering")
      return
    end if

    nelem = 1_int64
    do n = 1, t_out%n_dims
      call ft_safe_mul_i64(nelem, t_out%shape(n), next_nelem, ok_mul)
      if (.not. ok_mul) then
        status = ft_status_err(FT_ERR_LIMIT, "safetensors shape element count overflow")
        return
      end if
      nelem = next_nelem
    end do
    call ft_safe_mul_i64(nelem, elem_b, expected_b, ok_mul)
    if (.not. ok_mul) then
      status = ft_status_err(FT_ERR_LIMIT, "safetensors tensor byte size overflow")
      return
    end if
    t_out%n_elements = nelem
    t_out%n_bytes = t_out%data_end - t_out%data_begin
    if (t_out%n_bytes /= expected_b) then
      status = ft_status_err(FT_ERR_FORMAT, "safetensors byte range does not match shape * dtype")
      return
    end if
  end subroutine parse_tensor_entry

  !> Inspect and validate a Safetensors v1 file via standard stream I/O.
  subroutine ft_safetensors_inspect(path, info, status)
    character(len=*), intent(in) :: path
    type(ft_st_info_t), intent(out) :: info
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int8) :: hdr_len_b(8)
    integer(int8), allocatable :: hdr_raw(:)
    character(len=:), allocatable :: hdr_str, kname, mkey, mval
    type(ft_st_tensor_t), allocatable :: tbuf(:), tnew(:)
    type(ft_st_tensor_t) :: cur_t
    integer(int64) :: hdr_len, data_off, abs_end, i, j, cap, n_t, tot_b, next_tot, file_sz
    integer(int64), allocatable :: order(:)
    integer :: p, n_hdr, astat
    logical :: u64_ok, ok, ok_add

    call ft_safetensors_free(info)
    call ft_stream_open(stream, path, status)
    if (.not. ft_is_ok(status)) return

    file_sz = stream%file_size
    if (file_sz < 10_int64) then
      call ft_stream_close(stream)
      status = ft_status_err(FT_ERR_TRUNCATED, "file too small to be a safetensors archive")
      return
    end if

    call ft_stream_read_bytes(stream, hdr_len_b, 8_int64, status)
    if (.not. ft_is_ok(status)) then
      call ft_stream_close(stream)
      return
    end if
    call ft_decode_u64_checked(hdr_len_b, 1_int64, .true., hdr_len, u64_ok)
    if (.not. u64_ok .or. hdr_len < 2_int64 .or. hdr_len > FT_ST_MAX_HEADER_BYTES) then
      call ft_stream_close(stream)
      status = ft_status_err(FT_ERR_LIMIT, "safetensors header length invalid or exceeds 100 MiB cap")
      return
    end if
    call ft_safe_add_i64(8_int64, hdr_len, data_off, ok_add)
    if (.not. ok_add .or. data_off > file_sz) then
      call ft_stream_close(stream)
      status = ft_status_err(FT_ERR_TRUNCATED, "safetensors header length exceeds file size")
      return
    end if

    allocate (hdr_raw(hdr_len), stat=astat)
    if (astat /= 0) then
      call ft_stream_close(stream)
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating safetensors header")
      return
    end if
    call ft_stream_read_bytes(stream, hdr_raw, hdr_len, status)
    call ft_stream_close(stream)
    if (.not. ft_is_ok(status)) then
      deallocate (hdr_raw)
      return
    end if

    n_hdr = int(hdr_len)
    allocate (character(len=n_hdr) :: hdr_str, stat=astat)
    if (astat /= 0) then
      deallocate (hdr_raw)
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating safetensors JSON string")
      return
    end if
    do p = 1, n_hdr
      hdr_str(p:p) = achar(iand(int(hdr_raw(p), int32), 255_int32))
    end do
    deallocate (hdr_raw)

    info%path = trim(path)
    info%file_size = file_sz
    info%header_size = hdr_len
    info%data_offset = data_off
    info%format_meta = ""

    p = 1
    call skip_ws(hdr_str, p)
    if (p > n_hdr) then
      status = ft_status_err(FT_ERR_FORMAT, "empty safetensors JSON header")
      return
    end if
    if (hdr_str(p:p) /= '{') then
      status = ft_status_err(FT_ERR_FORMAT, "safetensors header must begin with '{'")
      return
    end if
    p = p + 1

    cap = 64_int64
    allocate (tbuf(cap), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating safetensors tensor list")
      return
    end if
    n_t = 0_int64
    tot_b = 0_int64

    call skip_ws(hdr_str, p)
    if (p <= n_hdr) then
      if (hdr_str(p:p) /= '}') then
        do
          call parse_json_str(hdr_str, p, kname, ok)
          if (.not. ok) then
            status = ft_status_err(FT_ERR_FORMAT, "invalid key in safetensors JSON header")
            deallocate (tbuf); return
          end if
          call skip_ws(hdr_str, p)
          if (p > n_hdr) then
            status = ft_status_err(FT_ERR_FORMAT, "truncated safetensors JSON header")
            deallocate (tbuf); return
          end if
          if (hdr_str(p:p) /= ':') then
            status = ft_status_err(FT_ERR_FORMAT, "expected ':' after key in safetensors header")
            deallocate (tbuf); return
          end if
          p = p + 1
          call skip_ws(hdr_str, p)

          if (kname == "__metadata__") then
            if (p <= n_hdr) then
              if (hdr_str(p:p) == '{') then
                p = p + 1
                call skip_ws(hdr_str, p)
                if (p <= n_hdr) then
                  if (hdr_str(p:p) == '}') then
                    p = p + 1
                  else
                    do
                      call parse_json_str(hdr_str, p, mkey, ok)
                      if (.not. ok) then
                        status = ft_status_err(FT_ERR_FORMAT, "invalid __metadata__ key")
                        deallocate (tbuf); return
                      end if
                      call skip_ws(hdr_str, p)
                      if (p > n_hdr) then
                        status = ft_status_err(FT_ERR_FORMAT, "truncated __metadata__")
                        deallocate (tbuf); return
                      end if
                      if (hdr_str(p:p) /= ':') then
                        status = ft_status_err(FT_ERR_FORMAT, "expected ':' in __metadata__")
                        deallocate (tbuf); return
                      end if
                      p = p + 1
                      call parse_json_str(hdr_str, p, mval, ok)
                      if (.not. ok) then
                        status = ft_status_err(FT_ERR_FORMAT, "expected string in __metadata__")
                        deallocate (tbuf); return
                      end if
                      if (mkey == "format") info%format_meta = mval
                      call skip_ws(hdr_str, p)
                      if (p > n_hdr) then
                        status = ft_status_err(FT_ERR_FORMAT, "unterminated __metadata__")
                        deallocate (tbuf); return
                      end if
                      if (hdr_str(p:p) == '}') then
                        p = p + 1; exit
                      else if (hdr_str(p:p) == ',') then
                        p = p + 1
                      else
                        status = ft_status_err(FT_ERR_FORMAT, "malformed __metadata__ object")
                        deallocate (tbuf); return
                      end if
                    end do
                  end if
                end if
              else
                call skip_json_value(hdr_str, p, 1, ok)
                if (.not. ok) then
                  status = ft_status_err(FT_ERR_FORMAT, "malformed __metadata__ value")
                  deallocate (tbuf); return
                end if
              end if
            end if
          else
            if (len(kname) == 0 .or. len(kname) > FT_ST_MAX_NAME_LEN) then
              status = ft_status_err(FT_ERR_FORMAT, "invalid safetensors tensor name length")
              deallocate (tbuf); return
            end if
            cur_t = ft_st_tensor_t()
            cur_t%name = kname
            call parse_tensor_entry(hdr_str, p, cur_t, status)
            if (.not. ft_is_ok(status)) then
              deallocate (tbuf); return
            end if
            call ft_safe_add_i64(data_off, cur_t%data_begin, cur_t%abs_offset, ok_add)
            if (.not. ok_add) then
              status = ft_status_err(FT_ERR_LIMIT, "safetensors tensor offset overflow")
              deallocate (tbuf); return
            end if
            call ft_safe_add_i64(data_off, cur_t%data_end, abs_end, ok_add)
            if (.not. ok_add .or. abs_end > info%file_size) then
              status = ft_status_err(FT_ERR_TRUNCATED, "safetensors tensor data exceeds file size")
              deallocate (tbuf); return
            end if

            if (n_t >= FT_ST_MAX_TENSORS) then
              status = ft_status_err(FT_ERR_LIMIT, "safetensors tensor count exceeds cap")
              deallocate (tbuf); return
            end if
            if (n_t >= cap) then
              cap = cap * 2_int64
              allocate (tnew(cap), stat=astat)
              if (astat /= 0) then
                status = ft_status_err(FT_ERR_LIMIT, "out of memory growing safetensors list")
                deallocate (tbuf); return
              end if
              tnew(1:n_t) = tbuf(1:n_t)
              call move_alloc(tnew, tbuf)
            end if
            n_t = n_t + 1_int64
            tbuf(n_t) = cur_t
            call ft_safe_add_i64(tot_b, cur_t%n_bytes, next_tot, ok_add)
            if (.not. ok_add) then
              status = ft_status_err(FT_ERR_LIMIT, "safetensors total byte count overflow")
              deallocate (tbuf); return
            end if
            tot_b = next_tot
          end if

          call skip_ws(hdr_str, p)
          if (p > n_hdr) then
            status = ft_status_err(FT_ERR_FORMAT, "unterminated safetensors JSON header")
            deallocate (tbuf); return
          end if
          if (hdr_str(p:p) == '}') then
            p = p + 1; exit
          else if (hdr_str(p:p) == ',') then
            p = p + 1
          else
            status = ft_status_err(FT_ERR_FORMAT, "expected ',' or '}' in safetensors header")
            deallocate (tbuf); return
          end if
        end do
      else
        p = p + 1
      end if
    end if

    call skip_ws(hdr_str, p)
    if (p <= n_hdr) then
      status = ft_status_err(FT_ERR_FORMAT, "trailing garbage after safetensors JSON header")
      deallocate (tbuf); return
    end if

    ! Validate no duplicate names and no overlapping non-empty byte ranges
    allocate (order(n_t), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory checking safetensors entries")
      deallocate (tbuf); return
    end if
    call sort_entries(tbuf, n_t, .true., order)
    do i = 2_int64, n_t
      if (tbuf(order(i))%name == tbuf(order(i-1))%name) then
        status = ft_status_err(FT_ERR_FORMAT, "duplicate tensor name in safetensors: " // tbuf(order(i))%name)
        deallocate (tbuf); return
      end if
    end do
    call sort_entries(tbuf, n_t, .false., order)
    j = 0_int64 ! end of the bytes covered so far
    do i = 1_int64, n_t
      if (tbuf(order(i))%n_bytes <= 0_int64) cycle
      if (tbuf(order(i))%data_begin < j) then
        status = ft_status_err(FT_ERR_FORMAT, "overlapping tensor byte ranges in safetensors")
        deallocate (tbuf); return
      end if
      j = tbuf(order(i))%data_end
    end do

    info%tensor_count = n_t
    info%total_tensor_bytes = tot_b
    allocate (info%tensors(n_t), stat=astat)
    if (astat /= 0) then
      deallocate (tbuf)
      status = ft_status_err(FT_ERR_LIMIT, "out of memory finalizing safetensors info")
      return
    end if
    if (n_t > 0_int64) info%tensors(1:n_t) = tbuf(1:n_t)
    deallocate (tbuf)
    status = ft_status_ok()
  end subroutine ft_safetensors_inspect

  !> Bottom-up merge sort of entry numbers, by name or by first byte.
  pure subroutine sort_entries(entries, n, by_name, order)
    type(ft_st_tensor_t), intent(in) :: entries(:)
    integer(int64), intent(in) :: n
    logical, intent(in) :: by_name
    integer(int64), intent(out) :: order(:)
    integer(int64), allocatable :: work(:)
    integer(int64) :: width, lo, mid, hi, a, b, k
    logical :: left

    allocate (work(n))
    do k = 1_int64, n
      order(k) = k
    end do
    width = 1_int64
    do while (width < n)
      do lo = 1_int64, n, 2_int64 * width
        mid = min(lo + width, n + 1_int64)
        hi = min(lo + 2_int64 * width, n + 1_int64)
        a = lo
        b = mid
        do k = lo, hi - 1_int64
          left = b >= hi
          if (.not. left .and. a < mid) then
            if (by_name) then
              left = entries(order(a))%name <= entries(order(b))%name
            else
              left = entries(order(a))%data_begin <= entries(order(b))%data_begin
            end if
          end if
          if (left) then
            work(k) = order(a)
            a = a + 1_int64
          else
            work(k) = order(b)
            b = b + 1_int64
          end if
        end do
      end do
      order(1:n) = work(1:n)
      width = 2_int64 * width
    end do
  end subroutine sort_entries

  subroutine ft_safetensors_find_tensor(info, name, idx, found)
    type(ft_st_info_t), intent(in) :: info
    character(len=*), intent(in) :: name
    integer(int64), intent(out) :: idx
    logical, intent(out) :: found
    integer(int64) :: i

    idx = -1_int64
    found = .false.
    if (.not. allocated(info%tensors)) return
    do i = 1_int64, info%tensor_count
      if (info%tensors(i)%name == trim(name)) then
        idx = i
        found = .true.
        return
      end if
    end do
  end subroutine ft_safetensors_find_tensor

  subroutine ft_safetensors_read_tensor_bytes(info, tensor_idx, raw, status)
    type(ft_st_info_t), intent(in) :: info
    integer(int64), intent(in) :: tensor_idx
    integer(int8), allocatable, intent(out) :: raw(:)
    type(ft_status_t), intent(out) :: status
    type(ft_stream_t) :: stream
    integer(int64) :: n_b, off_b
    integer :: astat

    if (.not. allocated(info%path) .or. .not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "safetensors info is not initialized")
      return
    end if
    if (tensor_idx < 1_int64 .or. tensor_idx > info%tensor_count) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "safetensors tensor index out of range")
      return
    end if
    n_b = info%tensors(tensor_idx)%n_bytes
    off_b = info%tensors(tensor_idx)%abs_offset
    allocate (raw(n_b), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating safetensors byte buffer")
      return
    end if
    if (n_b == 0_int64) then
      status = ft_status_ok()
      return
    end if
    call ft_stream_open(stream, info%path, status)
    if (.not. ft_is_ok(status)) return
    call ft_stream_seek(stream, off_b, status)
    if (ft_is_ok(status)) call ft_stream_read_bytes(stream, raw, n_b, status)
    call ft_stream_close(stream)
  end subroutine ft_safetensors_read_tensor_bytes

  !> Read an F32, F16, BF16, or F64 safetensors tensor into a real32 vector.
  subroutine ft_safetensors_read_tensor_f32(info, tensor_idx, values, status)
    type(ft_st_info_t), intent(in) :: info
    integer(int64), intent(in) :: tensor_idx
    real(real32), allocatable, intent(out) :: values(:)
    type(ft_status_t), intent(out) :: status
    integer(int8), allocatable :: raw(:)
    integer(int64) :: i, n_el
    integer :: astat
    character(len=8) :: dt

    if (.not. allocated(info%tensors)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "safetensors info is not initialized")
      return
    end if
    if (tensor_idx < 1_int64 .or. tensor_idx > info%tensor_count) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "safetensors tensor index out of range")
      return
    end if
    dt = trim(info%tensors(tensor_idx)%dtype)
    if (dt /= "F32" .and. dt /= "F16" .and. dt /= "BF16" .and. dt /= "F64") then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "cannot decode safetensors dtype as F32: " // trim(dt))
      return
    end if
    call ft_safetensors_read_tensor_bytes(info, tensor_idx, raw, status)
    if (.not. ft_is_ok(status)) return
    n_el = info%tensors(tensor_idx)%n_elements
    allocate (values(n_el), stat=astat)
    if (astat /= 0) then
      deallocate (raw)
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating F32 tensor values")
      return
    end if
    if (dt == "F32") then
      do i = 1_int64, n_el
        values(i) = ft_decode_f32(raw, (i - 1_int64) * 4_int64 + 1_int64, .true.)
      end do
    else if (dt == "F16") then
      do i = 1_int64, n_el
        values(i) = ft_f16_decode_bytes(raw, (i - 1_int64) * 2_int64 + 1_int64, .true.)
      end do
    else if (dt == "BF16") then
      do i = 1_int64, n_el
        values(i) = ft_bf16_decode_bytes(raw, (i - 1_int64) * 2_int64 + 1_int64, .true.)
      end do
    else
      do i = 1_int64, n_el
        values(i) = real(ft_decode_f64(raw, (i - 1_int64) * 8_int64 + 1_int64, .true.), real32)
      end do
    end if
    deallocate (raw)
    status = ft_status_ok()
  end subroutine ft_safetensors_read_tensor_f32

  pure function format_st_shape(n_dims, shape) result(text)
    integer, intent(in) :: n_dims
    integer(int64), intent(in) :: shape(FT_ST_MAX_DIMS)
    character(len=:), allocatable :: text
    character(len=24) :: buf
    integer :: d
    text = "["
    do d = 1, n_dims
      write (buf, '(i0)') shape(d)
      if (d > 1) text = text // ","
      text = text // trim(buf)
    end do
    text = text // "]"
  end function format_st_shape

  subroutine ft_safetensors_print_info(info, unit)
    type(ft_st_info_t), intent(in) :: info
    integer, intent(in) :: unit
    integer(int64) :: i
    character(len=26) :: name_col
    character(len=18) :: shape_col
    character(len=8) :: dt_col

    write (unit, '(a)') "=============================================================================================="
    write (unit, '(a)') "FORTRANSFORMER SAFETENSORS v1 INSPECTOR (100% STANDARD FORTRAN 2018)"
    write (unit, '(a)') "=============================================================================================="
    write (unit, '(a,a)') "  file           ", ft_display_text(info%path, .true.)
    write (unit, '(a,i0,a,i0,a,i0)') "  layout         size=", info%file_size, &
      " B   header=", info%header_size, " B   data_offset=", info%data_offset
    write (unit, '(a,i0,a,i0,a)') "  accounting     tensors=", info%tensor_count, &
      "   payload=", info%total_tensor_bytes, " B"
    if (allocated(info%format_meta)) then
      if (len_trim(info%format_meta) > 0) then
        write (unit, '(a,a)') "  format         ", ft_display_text(info%format_meta, .true.)
      end if
    end if
    write (unit, '(a)') "----------------------------------------------------------------------------------------------"
    write (unit, '(a)') "     #  name                       shape (C-order)     dtype         bytes          abs"
    write (unit, '(a)') "----------------------------------------------------------------------------------------------"
    do i = 1_int64, info%tensor_count
      name_col = ft_display_text(info%tensors(i)%name, .true.)
      shape_col = format_st_shape(info%tensors(i)%n_dims, info%tensors(i)%shape)
      dt_col = info%tensors(i)%dtype
      write (unit, '(1x,i6,2x,a26,1x,a18,1x,a8,1x,i12,1x,i12)') &
        i, name_col, shape_col, dt_col, info%tensors(i)%n_bytes, info%tensors(i)%abs_offset
    end do
    write (unit, '(a)') "=============================================================================================="
  end subroutine ft_safetensors_print_info

end module ft_safetensors
