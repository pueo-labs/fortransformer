!> Pure standard Fortran 2018 SHA-256 implementation (FIPS 180-4) and build
!> provenance helpers using iso_fortran_env compiler_version() / compiler_options().
!>
!> All 32-bit unsigned modular arithmetic is performed in non-negative int64
!> masked with 0xFFFFFFFF so signed int32 overflow never occurs under strict checks.
module ft_sha256
  use, intrinsic :: iso_fortran_env, only: compiler_version, compiler_options
  use ft_kinds, only: int8, int32, int64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, FT_ERR_IO
  implicit none
  private

  public :: ft_sha256_ctx_t
  public :: ft_sha256_init, ft_sha256_update, ft_sha256_update_str, ft_sha256_final
  public :: ft_sha256_bytes, ft_sha256_string, ft_sha256_file
  public :: ft_compiler_version_str, ft_compiler_options_str

  integer(int64), parameter :: M32 = 4294967295_int64 ! 2**32 - 1

  integer(int64), parameter :: H_INIT(0:7) = [ &
    1779033703_int64, 3144134277_int64, 1013904242_int64, 2773480762_int64, &
    1359893119_int64, 2600822924_int64,  528734635_int64, 1541459225_int64 ]

  integer(int64), parameter :: K_ROUND(0:63) = [ &
    1116352408_int64, 1899447441_int64, 3049323471_int64, 3921009573_int64, &
     961987163_int64, 1508970993_int64, 2453635748_int64, 2870763221_int64, &
    3624381080_int64,  310598401_int64,  607225278_int64, 1426881987_int64, &
    1925078388_int64, 2162078206_int64, 2614888103_int64, 3248222580_int64, &
    3835390401_int64, 4022224774_int64,  264347078_int64,  604807628_int64, &
     770255983_int64, 1249150122_int64, 1555081692_int64, 1996064986_int64, &
    2554220882_int64, 2821834349_int64, 2952996808_int64, 3210313671_int64, &
    3336571891_int64, 3584528711_int64,  113926993_int64,  338241895_int64, &
     666307205_int64,  773529912_int64, 1294757372_int64, 1396182291_int64, &
    1695183700_int64, 1986661051_int64, 2177026350_int64, 2456956037_int64, &
    2730485921_int64, 2820302411_int64, 3259730800_int64, 3345764771_int64, &
    3516065817_int64, 3600352804_int64, 4094571909_int64,  275423344_int64, &
     430227734_int64,  506948616_int64,  659060556_int64,  883997877_int64, &
     958139571_int64, 1322822218_int64, 1537002063_int64, 1747873779_int64, &
    1955562222_int64, 2024104815_int64, 2227730452_int64, 2361852424_int64, &
    2428436474_int64, 2756734187_int64, 3204031479_int64, 3329325298_int64 ]

  character(len=16), parameter :: HEX_DIGITS = "0123456789abcdef"

  type :: ft_sha256_ctx_t
    integer(int64) :: h(0:7) = H_INIT
    integer(int64) :: total_bytes = 0_int64
    integer :: buf_len = 0
    integer(int32) :: buf(0:63) = 0_int32
  end type ft_sha256_ctx_t

contains

  pure integer(int64) function rotr32(x, n) result(r)
    integer(int64), intent(in) :: x
    integer, intent(in) :: n
    r = ior(ishft(x, -n), iand(ishft(x, 32 - n), M32))
  end function rotr32

  pure subroutine compress_block(h, blk)
    integer(int64), intent(inout) :: h(0:7)
    integer(int32), intent(in) :: blk(0:63)
    integer(int64) :: w(0:63), a, b, c, d, e, f, g, hh
    integer(int64) :: s0, s1, ch, maj, t1, t2
    integer :: i

    do i = 0, 15
      w(i) = ior(ior(ishft(int(blk(4 * i + 0), int64), 24), &
                     ishft(int(blk(4 * i + 1), int64), 16)), &
                 ior(ishft(int(blk(4 * i + 2), int64), 8), &
                     int(blk(4 * i + 3), int64)))
    end do

    do i = 16, 63
      s0 = ieor(ieor(rotr32(w(i - 15), 7), rotr32(w(i - 15), 18)), ishft(w(i - 15), -3))
      s1 = ieor(ieor(rotr32(w(i - 2), 17), rotr32(w(i - 2), 19)), ishft(w(i - 2), -10))
      w(i) = iand(w(i - 16) + s0 + w(i - 7) + s1, M32)
    end do

    a = h(0); b = h(1); c = h(2); d = h(3)
    e = h(4); f = h(5); g = h(6); hh = h(7)

    do i = 0, 63
      s1  = ieor(ieor(rotr32(e, 6), rotr32(e, 11)), rotr32(e, 25))
      ch  = ieor(iand(e, f), iand(ieor(e, M32), g))
      t1  = iand(hh + s1 + ch + K_ROUND(i) + w(i), M32)
      s0  = ieor(ieor(rotr32(a, 2), rotr32(a, 13)), rotr32(a, 22))
      maj = ieor(ieor(iand(a, b), iand(a, c)), iand(b, c))
      t2  = iand(s0 + maj, M32)

      hh = g; g = f; f = e
      e  = iand(d + t1, M32)
      d  = c; c = b; b = a
      a  = iand(t1 + t2, M32)
    end do

    h(0) = iand(h(0) + a, M32)
    h(1) = iand(h(1) + b, M32)
    h(2) = iand(h(2) + c, M32)
    h(3) = iand(h(3) + d, M32)
    h(4) = iand(h(4) + e, M32)
    h(5) = iand(h(5) + f, M32)
    h(6) = iand(h(6) + g, M32)
    h(7) = iand(h(7) + hh, M32)
  end subroutine compress_block

  pure subroutine ft_sha256_init(ctx)
    type(ft_sha256_ctx_t), intent(out) :: ctx
    ctx%h = H_INIT
    ctx%total_bytes = 0_int64
    ctx%buf_len = 0
    ctx%buf = 0_int32
  end subroutine ft_sha256_init

  pure subroutine ft_sha256_update(ctx, bytes, n_bytes)
    type(ft_sha256_ctx_t), intent(inout) :: ctx
    integer(int8), contiguous, intent(in) :: bytes(:)
    integer(int64), intent(in) :: n_bytes
    integer(int64) :: i

    do i = 1_int64, n_bytes
      ctx%buf(ctx%buf_len) = iand(int(bytes(i), int32), 255_int32)
      ctx%buf_len = ctx%buf_len + 1
      if (ctx%buf_len == 64) then
        call compress_block(ctx%h, ctx%buf)
        ctx%buf_len = 0
      end if
    end do
    ctx%total_bytes = ctx%total_bytes + n_bytes
  end subroutine ft_sha256_update

  pure subroutine ft_sha256_update_str(ctx, text)
    type(ft_sha256_ctx_t), intent(inout) :: ctx
    character(len=*), intent(in) :: text
    integer :: i, n

    n = len(text)
    do i = 1, n
      ctx%buf(ctx%buf_len) = iand(iachar(text(i:i)), 255_int32)
      ctx%buf_len = ctx%buf_len + 1
      if (ctx%buf_len == 64) then
        call compress_block(ctx%h, ctx%buf)
        ctx%buf_len = 0
      end if
    end do
    ctx%total_bytes = ctx%total_bytes + int(n, int64)
  end subroutine ft_sha256_update_str

  pure subroutine ft_sha256_final(ctx, digest_hex)
    type(ft_sha256_ctx_t), intent(inout) :: ctx
    character(len=64), intent(out) :: digest_hex
    integer(int64) :: bit_len, word
    integer :: i, k, pos, nib

    bit_len = ctx%total_bytes * 8_int64

    ! Append 0x80 byte
    ctx%buf(ctx%buf_len) = 128_int32
    ctx%buf_len = ctx%buf_len + 1

    if (ctx%buf_len > 56) then
      do i = ctx%buf_len, 63
        ctx%buf(i) = 0_int32
      end do
      call compress_block(ctx%h, ctx%buf)
      ctx%buf_len = 0
    end if

    do i = ctx%buf_len, 55
      ctx%buf(i) = 0_int32
    end do

    ! Append 64-bit big-endian bit length
    do i = 0, 7
      ctx%buf(56 + i) = int(iand(ishft(bit_len, -8 * (7 - i)), 255_int64), int32)
    end do
    call compress_block(ctx%h, ctx%buf)

    pos = 1
    do i = 0, 7
      word = ctx%h(i)
      do k = 7, 0, -1
        nib = int(iand(ishft(word, -4 * k), 15_int64)) + 1
        digest_hex(pos:pos) = HEX_DIGITS(nib:nib)
        pos = pos + 1
      end do
    end do
  end subroutine ft_sha256_final

  pure subroutine ft_sha256_bytes(bytes, digest_hex)
    integer(int8), contiguous, intent(in) :: bytes(:)
    character(len=64), intent(out) :: digest_hex
    type(ft_sha256_ctx_t) :: ctx

    call ft_sha256_init(ctx)
    call ft_sha256_update(ctx, bytes, size(bytes, kind=int64))
    call ft_sha256_final(ctx, digest_hex)
  end subroutine ft_sha256_bytes

  pure subroutine ft_sha256_string(text, digest_hex)
    character(len=*), intent(in) :: text
    character(len=64), intent(out) :: digest_hex
    type(ft_sha256_ctx_t) :: ctx

    call ft_sha256_init(ctx)
    call ft_sha256_update_str(ctx, text)
    call ft_sha256_final(ctx, digest_hex)
  end subroutine ft_sha256_string

  !> Compute SHA-256 of any file using buffered 64 KiB Fortran stream I/O.
  subroutine ft_sha256_file(path, digest_hex, status)
    character(len=*), intent(in) :: path
    character(len=64), intent(out) :: digest_hex
    type(ft_status_t), intent(out) :: status
    integer(int64), parameter :: CHUNK = 65536_int64
    integer(int8) :: buf(CHUNK)
    type(ft_sha256_ctx_t) :: ctx
    integer :: u, ios
    integer(int64) :: fsize, remaining, to_read
    logical :: ex

    digest_hex = repeat("0", 64)
    inquire (file=path, exist=ex)
    if (.not. ex) then
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA-256: " // trim(path))
      return
    end if

    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open file for SHA-256: " // trim(path))
      return
    end if
    ! Ask by unit. Asking by name gives no size with Flang on Windows.
    inquire (unit=u, size=fsize, iostat=ios)
    if (ios /= 0 .or. fsize < 0_int64) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA-256: " // trim(path))
      return
    end if

    call ft_sha256_init(ctx)
    remaining = fsize
    do while (remaining > 0_int64)
      to_read = min(CHUNK, remaining)
      read (u, iostat=ios) buf(1:to_read)
      if (ios /= 0) then
        close (u)
        status = ft_status_err(FT_ERR_IO, "read error during SHA-256: " // trim(path))
        return
      end if
      call ft_sha256_update(ctx, buf, to_read)
      remaining = remaining - to_read
    end do
    close (u)

    call ft_sha256_final(ctx, digest_hex)
    status = ft_status_ok()
  end subroutine ft_sha256_file

  function ft_compiler_version_str() result(s)
    character(len=:), allocatable :: s
    s = trim(compiler_version())
  end function ft_compiler_version_str

  function ft_compiler_options_str() result(s)
    character(len=:), allocatable :: s
    s = trim(compiler_options())
  end function ft_compiler_options_str

end module ft_sha256
