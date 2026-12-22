!> Kernel K0: unsigned-safe byte decoding/encoding, endianness helpers,
!> overflow-checked int64 arithmetic, and buffered standard stream I/O.
!> Reference: docs/math/01-numbers.md (sections 1.4 and 1.8) and docs/gguf.md.
module ft_bytes
  use ft_kinds, only: int8, int16, int32, int64, real32, real64, FT_MAX_INT64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_IO, FT_ERR_TRUNCATED, FT_ERR_LIMIT
  implicit none
  private

  public :: ft_host_is_little_endian
  public :: ft_u8, ft_u8_i64, ft_i8_from_u8
  public :: ft_decode_u16, ft_decode_i16, ft_decode_u32, ft_decode_i32
  public :: ft_decode_i64, ft_decode_u64_checked, ft_decode_f32, ft_decode_f64
  public :: ft_encode_u16, ft_encode_i16, ft_encode_u32, ft_encode_i32
  public :: ft_encode_i64, ft_encode_f32, ft_encode_f64
  public :: ft_safe_add_i64, ft_safe_mul_i64, ft_align_up_i64, ft_is_pow2_i64
  public :: ft_stream_t, ft_stream_open, ft_stream_open_async, ft_stream_close, &
            ft_stream_remaining, ft_stream_seek, &
            ft_stream_read_bytes, ft_stream_skip, &
            ft_stream_read_async, ft_stream_wait_async

  integer(int64), parameter :: STREAM_BUF_SIZE = 262144_int64

  !> Buffered unformatted stream reader over a local file.
  !> Tracks exact 0-based byte position against inquired file_size.
  type :: ft_stream_t
    integer :: unit = -1
    logical :: is_open = .false.
    integer(int64) :: file_size = 0_int64
    integer(int64) :: file_pos = 0_int64
    integer(int64) :: buf_start = 0_int64
    integer(int64) :: buf_len = 0_int64
    integer(int8), allocatable :: buf(:)
  end type ft_stream_t

contains

  pure logical function ft_host_is_little_endian()
    integer(int8), parameter :: probe(4) = [1_int8, 0_int8, 0_int8, 0_int8]

    ft_host_is_little_endian = (transfer(probe, 0_int32) == 1_int32)
  end function ft_host_is_little_endian

  !> Widen a signed int8 byte into [0, 255] without sign extension.
  pure elemental integer(int32) function ft_u8(b)
    integer(int8), intent(in) :: b

    ft_u8 = iand(int(b, int32), 255_int32)
  end function ft_u8

  pure elemental integer(int64) function ft_u8_i64(b)
    integer(int8), intent(in) :: b

    ft_u8_i64 = iand(int(b, int64), 255_int64)
  end function ft_u8_i64

  !> Pack an integer in [0, 255] into two's-complement int8 without overflow.
  pure elemental integer(int8) function ft_i8_from_u8(u)
    integer(int32), intent(in) :: u
    integer(int32) :: masked

    masked = iand(u, 255_int32)
    if (masked >= 128_int32) then
      ft_i8_from_u8 = int(masked - 256_int32, int8)
    else
      ft_i8_from_u8 = int(masked, int8)
    end if
  end function ft_i8_from_u8

  pure integer(int32) function ft_decode_u16(buf, pos, little_endian) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer(int32) :: b0, b1

    b0 = ft_u8(buf(pos))
    b1 = ft_u8(buf(pos + 1_int64))
    if (little_endian) then
      val = ior(b0, ishft(b1, 8))
    else
      val = ior(ishft(b0, 8), b1)
    end if
  end function ft_decode_u16

  pure integer(int16) function ft_decode_i16(buf, pos, little_endian) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer(int32) :: u

    u = ft_decode_u16(buf, pos, little_endian)
    if (u >= 32768_int32) then
      val = int(u - 65536_int32, int16)
    else
      val = int(u, int16)
    end if
  end function ft_decode_i16

  pure integer(int64) function ft_decode_u32(buf, pos, little_endian) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer(int64) :: b0, b1, b2, b3

    b0 = ft_u8_i64(buf(pos))
    b1 = ft_u8_i64(buf(pos + 1_int64))
    b2 = ft_u8_i64(buf(pos + 2_int64))
    b3 = ft_u8_i64(buf(pos + 3_int64))
    if (little_endian) then
      val = ior(ior(b0, ishft(b1, 8)), ior(ishft(b2, 16), ishft(b3, 24)))
    else
      val = ior(ior(ishft(b0, 24), ishft(b1, 16)), ior(ishft(b2, 8), b3))
    end if
  end function ft_decode_u32

  pure integer(int32) function ft_decode_i32(buf, pos, little_endian) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer(int64) :: u

    u = ft_decode_u32(buf, pos, little_endian)
    if (u >= 2147483648_int64) then
      val = int(u - 4294967296_int64, int32)
    else
      val = int(u, int32)
    end if
  end function ft_decode_i32

  !> Assemble all 64 bits via mvbits (standard Fortran bit model, sign-safe).
  pure integer(int64) function ft_decode_i64(buf, pos, little_endian) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer :: k
    integer(int64) :: b

    val = 0_int64
    if (little_endian) then
      do k = 0, 7
        b = ft_u8_i64(buf(pos + int(k, int64)))
        call mvbits(b, 0, 8, val, 8 * k)
      end do
    else
      do k = 0, 7
        b = ft_u8_i64(buf(pos + int(k, int64)))
        call mvbits(b, 0, 8, val, 8 * (7 - k))
      end do
    end if
  end function ft_decode_i64

  pure subroutine ft_decode_u64_checked(buf, pos, little_endian, val, ok)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer(int64), intent(out) :: val
    logical, intent(out) :: ok

    val = ft_decode_i64(buf, pos, little_endian)
    ok = (val >= 0_int64)
  end subroutine ft_decode_u64_checked

  pure real(real32) function ft_decode_f32(buf, pos, little_endian) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian

    val = transfer(ft_decode_i32(buf, pos, little_endian), 0.0_real32)
  end function ft_decode_f32

  pure real(real64) function ft_decode_f64(buf, pos, little_endian) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian

    val = transfer(ft_decode_i64(buf, pos, little_endian), 0.0_real64)
  end function ft_decode_f64

  pure subroutine ft_encode_u16(val, buf, pos, little_endian)
    integer(int32), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer(int8) :: lo, hi

    lo = ft_i8_from_u8(ibits(val, 0, 8))
    hi = ft_i8_from_u8(ibits(val, 8, 8))
    if (little_endian) then
      buf(pos) = lo
      buf(pos + 1_int64) = hi
    else
      buf(pos) = hi
      buf(pos + 1_int64) = lo
    end if
  end subroutine ft_encode_u16

  pure subroutine ft_encode_i16(val, buf, pos, little_endian)
    integer(int16), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer(int32) :: u

    u = int(val, int32)
    if (u < 0_int32) u = u + 65536_int32
    call ft_encode_u16(u, buf, pos, little_endian)
  end subroutine ft_encode_i16

  pure subroutine ft_encode_u32(val, buf, pos, little_endian)
    integer(int64), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer :: k
    integer(int8) :: b

    if (little_endian) then
      do k = 0, 3
        b = ft_i8_from_u8(int(ibits(val, 8 * k, 8), int32))
        buf(pos + int(k, int64)) = b
      end do
    else
      do k = 0, 3
        b = ft_i8_from_u8(int(ibits(val, 8 * (3 - k), 8), int32))
        buf(pos + int(k, int64)) = b
      end do
    end if
  end subroutine ft_encode_u32

  pure subroutine ft_encode_i32(val, buf, pos, little_endian)
    integer(int32), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer :: k
    integer(int8) :: b

    if (little_endian) then
      do k = 0, 3
        b = ft_i8_from_u8(ibits(val, 8 * k, 8))
        buf(pos + int(k, int64)) = b
      end do
    else
      do k = 0, 3
        b = ft_i8_from_u8(ibits(val, 8 * (3 - k), 8))
        buf(pos + int(k, int64)) = b
      end do
    end if
  end subroutine ft_encode_i32

  pure subroutine ft_encode_i64(val, buf, pos, little_endian)
    integer(int64), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian
    integer :: k
    integer(int8) :: b

    if (little_endian) then
      do k = 0, 7
        b = ft_i8_from_u8(int(ibits(val, 8 * k, 8), int32))
        buf(pos + int(k, int64)) = b
      end do
    else
      do k = 0, 7
        b = ft_i8_from_u8(int(ibits(val, 8 * (7 - k), 8), int32))
        buf(pos + int(k, int64)) = b
      end do
    end if
  end subroutine ft_encode_i64

  pure subroutine ft_encode_f32(val, buf, pos, little_endian)
    real(real32), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian

    call ft_encode_i32(transfer(val, 0_int32), buf, pos, little_endian)
  end subroutine ft_encode_f32

  pure subroutine ft_encode_f64(val, buf, pos, little_endian)
    real(real64), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: little_endian

    call ft_encode_i64(transfer(val, 0_int64), buf, pos, little_endian)
  end subroutine ft_encode_f64

  pure logical function ft_is_pow2_i64(val)
    integer(int64), intent(in) :: val

    if (val <= 0_int64) then
      ft_is_pow2_i64 = .false.
    else
      ft_is_pow2_i64 = (iand(val, val - 1_int64) == 0_int64)
    end if
  end function ft_is_pow2_i64

  pure subroutine ft_safe_add_i64(a, b, res, ok)
    integer(int64), intent(in) :: a, b
    integer(int64), intent(out) :: res
    logical, intent(out) :: ok

    res = 0_int64
    if (a < 0_int64 .or. b < 0_int64) then
      ok = .false.
      return
    end if
    if (a > FT_MAX_INT64 - b) then
      ok = .false.
      return
    end if
    res = a + b
    ok = .true.
  end subroutine ft_safe_add_i64

  pure subroutine ft_safe_mul_i64(a, b, res, ok)
    integer(int64), intent(in) :: a, b
    integer(int64), intent(out) :: res
    logical, intent(out) :: ok

    res = 0_int64
    if (a < 0_int64 .or. b < 0_int64) then
      ok = .false.
      return
    end if
    if (a == 0_int64 .or. b == 0_int64) then
      res = 0_int64
      ok = .true.
      return
    end if
    if (a > FT_MAX_INT64 / b) then
      ok = .false.
      return
    end if
    res = a * b
    ok = .true.
  end subroutine ft_safe_mul_i64

  pure subroutine ft_align_up_i64(val, alignment, aligned, ok)
    integer(int64), intent(in) :: val, alignment
    integer(int64), intent(out) :: aligned
    logical, intent(out) :: ok
    integer(int64) :: rem, pad

    aligned = 0_int64
    if (val < 0_int64 .or. .not. ft_is_pow2_i64(alignment)) then
      ok = .false.
      return
    end if
    rem = mod(val, alignment)
    if (rem == 0_int64) then
      aligned = val
      ok = .true.
    else
      pad = alignment - rem
      call ft_safe_add_i64(val, pad, aligned, ok)
    end if
  end subroutine ft_align_up_i64

  subroutine ft_stream_open(stream, path, status)
    type(ft_stream_t), intent(out) :: stream
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer :: ios
    integer(int64) :: sz

    status = ft_status_ok()
    open (newunit=stream%unit, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      stream%unit = -1
      stream%is_open = .false.
      status = ft_status_err(FT_ERR_IO, "cannot open file for stream read: " // trim(path))
      return
    end if

    inquire (unit=stream%unit, size=sz, iostat=ios)
    if (ios /= 0 .or. sz < 0_int64) then
      close (stream%unit, iostat=ios)
      stream%unit = -1
      stream%is_open = .false.
      status = ft_status_err(FT_ERR_IO, "cannot determine file size: " // trim(path))
      return
    end if

    stream%is_open = .true.
    stream%file_size = sz
    stream%file_pos = 0_int64
    stream%buf_start = 0_int64
    stream%buf_len = 0_int64
    allocate (stream%buf(min(max(sz, 1_int64), STREAM_BUF_SIZE)))
  end subroutine ft_stream_open

  subroutine ft_stream_close(stream)
    type(ft_stream_t), intent(inout) :: stream
    integer :: ios

    if (stream%is_open) then
      close (stream%unit, iostat=ios)
      stream%is_open = .false.
      stream%unit = -1
    end if
    if (allocated(stream%buf)) deallocate (stream%buf)
    stream%file_size = 0_int64
    stream%file_pos = 0_int64
    stream%buf_start = 0_int64
    stream%buf_len = 0_int64
  end subroutine ft_stream_close

  pure integer(int64) function ft_stream_remaining(stream)
    type(ft_stream_t), intent(in) :: stream

    ft_stream_remaining = stream%file_size - stream%file_pos
  end function ft_stream_remaining

  subroutine ft_stream_refill(stream, status)
    type(ft_stream_t), intent(inout) :: stream
    type(ft_status_t), intent(out) :: status
    integer(int64) :: to_read, fsu_pos
    integer :: ios

    status = ft_status_ok()
    to_read = min(stream%file_size - stream%file_pos, size(stream%buf, kind=int64))
    if (to_read <= 0_int64) then
      stream%buf_start = stream%file_pos
      stream%buf_len = 0_int64
      return
    end if

    fsu_pos = stream%file_pos + 1_int64
    stream%buf_len = 0_int64 ! a failed read leaves the buffer undefined
    read (stream%unit, pos=fsu_pos, iostat=ios) stream%buf(1:to_read)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "stream read failed before declared EOF")
      return
    end if

    stream%buf_start = stream%file_pos
    stream%buf_len = to_read
  end subroutine ft_stream_refill

  !> Read exactly n bytes from stream into dst(1:n).
  subroutine ft_stream_read_bytes(stream, dst, n, status)
    type(ft_stream_t), intent(inout) :: stream
    integer(int8), contiguous, intent(out) :: dst(:)
    integer(int64), intent(in) :: n
    type(ft_status_t), intent(out) :: status
    integer(int64) :: done, avail, take, buf_off, fsu_pos
    integer :: ios

    status = ft_status_ok()
    if (.not. stream%is_open) then
      status = ft_status_err(FT_ERR_IO, "cannot read from closed stream")
      return
    end if
    if (n == 0_int64) return
    if (n < 0_int64 .or. n > size(dst, kind=int64)) then
      status = ft_status_err(FT_ERR_LIMIT, "invalid byte read length")
      return
    end if
    if (n > ft_stream_remaining(stream)) then
      status = ft_status_err(FT_ERR_TRUNCATED, "unexpected end of file")
      return
    end if

    ! Large reads bypass the small chunk buffer directly via positioned stream I/O.
    if (n >= size(stream%buf, kind=int64)) then
      fsu_pos = stream%file_pos + 1_int64
      read (stream%unit, pos=fsu_pos, iostat=ios) dst(1:n)
      if (ios /= 0) then
        status = ft_status_err(FT_ERR_IO, "direct stream read failed")
        return
      end if
      stream%file_pos = stream%file_pos + n
      return
    end if

    done = 0_int64
    do while (done < n)
      if (stream%file_pos < stream%buf_start .or. &
          stream%file_pos >= stream%buf_start + stream%buf_len) then
        call ft_stream_refill(stream, status)
        if (status%code /= 0_int32) return
        if (stream%buf_len == 0_int64) then
          status = ft_status_err(FT_ERR_TRUNCATED, "unexpected end of file")
          return
        end if
      end if

      buf_off = stream%file_pos - stream%buf_start
      avail = stream%buf_len - buf_off
      take = min(n - done, avail)
      dst(done + 1_int64:done + take) = stream%buf(buf_off + 1_int64:buf_off + take)
      done = done + take
      stream%file_pos = stream%file_pos + take
    end do
  end subroutine ft_stream_read_bytes

  !> Advance stream position by n bytes after checking remaining file size.
  !> Open a file for standard Fortran 2018 asynchronous positioned stream reads.
  subroutine ft_stream_open_async(stream, path, status)
    type(ft_stream_t), intent(out) :: stream
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer :: ios
    integer(int64) :: sz

    status = ft_status_ok()
    open (newunit=stream%unit, file=path, access="stream", form="unformatted", &
          status="old", action="read", asynchronous="yes", iostat=ios)
    if (ios /= 0) then
      stream%unit = -1
      stream%is_open = .false.
      status = ft_status_err(FT_ERR_IO, "cannot open file for async stream read: " // trim(path))
      return
    end if

    inquire (unit=stream%unit, size=sz, iostat=ios)
    if (ios /= 0 .or. sz < 0_int64) then
      close (stream%unit, iostat=ios)
      stream%unit = -1
      stream%is_open = .false.
      status = ft_status_err(FT_ERR_IO, "cannot determine file size: " // trim(path))
      return
    end if

    stream%is_open = .true.
    stream%file_size = sz
    stream%file_pos = 0_int64
    stream%buf_start = 0_int64
    stream%buf_len = 0_int64
    allocate (stream%buf(min(max(sz, 1_int64), STREAM_BUF_SIZE)))
  end subroutine ft_stream_open_async

  !> Seek to an exact 0-based byte offset in an open stream without reopening.
  subroutine ft_stream_seek(stream, abs_pos, status)
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: abs_pos
    type(ft_status_t), intent(out) :: status

    status = ft_status_ok()
    if (.not. stream%is_open) then
      status = ft_status_err(FT_ERR_IO, "cannot seek on closed stream")
      return
    end if
    if (abs_pos < 0_int64 .or. abs_pos > stream%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, "stream seek offset out of file bounds")
      return
    end if
    stream%file_pos = abs_pos
  end subroutine ft_stream_seek

  !> Initiate a standard Fortran 2018 asynchronous positioned stream read.
  subroutine ft_stream_read_async(stream, abs_pos, dst, n, req_id, status)
    type(ft_stream_t), intent(in) :: stream
    integer(int64), intent(in) :: abs_pos, n
    integer(int8), contiguous, asynchronous, intent(out) :: dst(:)
    integer, intent(out) :: req_id
    type(ft_status_t), intent(out) :: status
    integer(int64) :: fsu_pos, end_pos
    integer :: ios
    logical :: ok

    req_id = 0
    status = ft_status_ok()
    if (.not. stream%is_open) then
      status = ft_status_err(FT_ERR_IO, "cannot async-read from closed stream")
      return
    end if
    if (n == 0_int64) return
    if (n < 0_int64 .or. n > size(dst, kind=int64)) then
      status = ft_status_err(FT_ERR_LIMIT, "invalid async byte read length")
      return
    end if
    call ft_safe_add_i64(abs_pos, n, end_pos, ok)
    if (.not. ok .or. end_pos > stream%file_size) then
      status = ft_status_err(FT_ERR_TRUNCATED, "async read exceeds file size")
      return
    end if

    fsu_pos = abs_pos + 1_int64
    read (stream%unit, pos=fsu_pos, asynchronous="yes", id=req_id, iostat=ios) dst(1:n)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "asynchronous stream read initiation failed")
    end if
  end subroutine ft_stream_read_async

  !> Wait for a pending standard Fortran 2018 asynchronous read to complete.
  subroutine ft_stream_wait_async(stream, req_id, status)
    type(ft_stream_t), intent(in) :: stream
    integer, intent(in) :: req_id
    type(ft_status_t), intent(out) :: status
    integer :: ios

    status = ft_status_ok()
    if (.not. stream%is_open) then
      status = ft_status_err(FT_ERR_IO, "cannot wait on closed stream")
      return
    end if
    wait (stream%unit, id=req_id, iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "asynchronous stream wait failed")
    end if
  end subroutine ft_stream_wait_async

  subroutine ft_stream_skip(stream, n, status)
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: n
    type(ft_status_t), intent(out) :: status

    status = ft_status_ok()
    if (.not. stream%is_open) then
      status = ft_status_err(FT_ERR_IO, "cannot skip on closed stream")
      return
    end if
    if (n < 0_int64) then
      status = ft_status_err(FT_ERR_LIMIT, "negative stream skip")
      return
    end if
    if (n > ft_stream_remaining(stream)) then
      status = ft_status_err(FT_ERR_TRUNCATED, "unexpected end of file while skipping")
      return
    end if
    stream%file_pos = stream%file_pos + n
  end subroutine ft_stream_skip

end module ft_bytes
