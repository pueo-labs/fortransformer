!> Pure standard Fortran 2018 Post-Quantum Cryptographic (PQC) hash primitives:
!>   - CNSA 2.0 FIPS 180-4 SHA-512 (256-bit quantum preimage resistance under Grover)
!>   - NIST FIPS 202 Keccak-f[1600] sponge: SHA3-256, SHA3-512, and SHAKE256 XOF
!>     (the exact cryptographic sponge inside FIPS 203 ML-KEM, FIPS 204 ML-DSA,
!>     and FIPS 205 SLH-DSA)
!>
!> All 64-bit unsigned modular additions use overflow-free split-32-bit int64
!> arithmetic so signed integer overflow never occurs under -fcheck=all or UBSan.
module ft_pqc_hash
  use ft_kinds, only: int8, int32, int64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, FT_ERR_IO, FT_ERR_INVALID_ARG
  implicit none
  private

  public :: ft_sha512_ctx_t, ft_keccak_ctx_t
  public :: ft_sha512_init, ft_sha512_update, ft_sha512_update_str, ft_sha512_final
  public :: ft_sha512_bytes, ft_sha512_string, ft_sha512_file
  public :: ft_keccak_init, ft_keccak_absorb, ft_keccak_absorb_str, ft_keccak_squeeze
  public :: ft_sha3_256_bytes, ft_sha3_256_string, ft_sha3_256_file
  public :: ft_sha3_512_bytes, ft_sha3_512_string, ft_sha3_512_file
  public :: ft_shake256_bytes, ft_shake256_string

  integer(int64), parameter :: M32 = int(z'00000000FFFFFFFF', int64)
  character(len=16), parameter :: HEX_DIGITS = "0123456789abcdef"

  ! FIPS 180-4 section 5.3.5 SHA-512 initial hash values H^(0)
  integer(int64), parameter :: SHA512_H_INIT(0:7) = [ &
    int(z'6a09e667f3bcc908', int64), int(z'bb67ae8584caa73b', int64), &
    int(z'3c6ef372fe94f82b', int64), int(z'a54ff53a5f1d36f1', int64), &
    int(z'510e527fade682d1', int64), int(z'9b05688c2b3e6c1f', int64), &
    int(z'1f83d9abfb41bd6b', int64), int(z'5be0cd19137e2179', int64) ]

  ! FIPS 180-4 section 4.2.3 SHA-512 80 round constants K_0..K_79
  integer(int64), parameter :: SHA512_K(0:79) = [ &
    int(z'428a2f98d728ae22', int64), int(z'7137449123ef65cd', int64), &
    int(z'b5c0fbcfec4d3b2f', int64), int(z'e9b5dba58189dbbc', int64), &
    int(z'3956c25bf348b538', int64), int(z'59f111f1b605d019', int64), &
    int(z'923f82a4af194f9b', int64), int(z'ab1c5ed5da6d8118', int64), &
    int(z'd807aa98a3030242', int64), int(z'12835b0145706fbe', int64), &
    int(z'243185be4ee4b28c', int64), int(z'550c7dc3d5ffb4e2', int64), &
    int(z'72be5d74f27b896f', int64), int(z'80deb1fe3b1696b1', int64), &
    int(z'9bdc06a725c71235', int64), int(z'c19bf174cf692694', int64), &
    int(z'e49b69c19ef14ad2', int64), int(z'efbe4786384f25e3', int64), &
    int(z'0fc19dc68b8cd5b5', int64), int(z'240ca1cc77ac9c65', int64), &
    int(z'2de92c6f592b0275', int64), int(z'4a7484aa6ea6e483', int64), &
    int(z'5cb0a9dcbd41fbd4', int64), int(z'76f988da831153b5', int64), &
    int(z'983e5152ee66dfab', int64), int(z'a831c66d2db43210', int64), &
    int(z'b00327c898fb213f', int64), int(z'bf597fc7beef0ee4', int64), &
    int(z'c6e00bf33da88fc2', int64), int(z'd5a79147930aa725', int64), &
    int(z'06ca6351e003826f', int64), int(z'142929670a0e6e70', int64), &
    int(z'27b70a8546d22ffc', int64), int(z'2e1b21385c26c926', int64), &
    int(z'4d2c6dfc5ac42aed', int64), int(z'53380d139d95b3df', int64), &
    int(z'650a73548baf63de', int64), int(z'766a0abb3c77b2a8', int64), &
    int(z'81c2c92e47edaee6', int64), int(z'92722c851482353b', int64), &
    int(z'a2bfe8a14cf10364', int64), int(z'a81a664bbc423001', int64), &
    int(z'c24b8b70d0f89791', int64), int(z'c76c51a30654be30', int64), &
    int(z'd192e819d6ef5218', int64), int(z'd69906245565a910', int64), &
    int(z'f40e35855771202a', int64), int(z'106aa07032bbd1b8', int64), &
    int(z'19a4c116b8d2d0c8', int64), int(z'1e376c085141ab53', int64), &
    int(z'2748774cdf8eeb99', int64), int(z'34b0bcb5e19b48a8', int64), &
    int(z'391c0cb3c5c95a63', int64), int(z'4ed8aa4ae3418acb', int64), &
    int(z'5b9cca4f7763e373', int64), int(z'682e6ff3d6b2b8a3', int64), &
    int(z'748f82ee5defb2fc', int64), int(z'78a5636f43172f60', int64), &
    int(z'84c87814a1f0ab72', int64), int(z'8cc702081a6439ec', int64), &
    int(z'90befffa23631e28', int64), int(z'a4506cebde82bde9', int64), &
    int(z'bef9a3f7b2c67915', int64), int(z'c67178f2e372532b', int64), &
    int(z'ca273eceea26619c', int64), int(z'd186b8c721c0c207', int64), &
    int(z'eada7dd6cde0eb1e', int64), int(z'f57d4f7fee6ed178', int64), &
    int(z'06f067aa72176fba', int64), int(z'0a637dc5a2c898a6', int64), &
    int(z'113f9804bef90dae', int64), int(z'1b710b35131c471b', int64), &
    int(z'28db77f523047d84', int64), int(z'32caab7b40c72493', int64), &
    int(z'3c9ebe0a15c9bebc', int64), int(z'431d67c49c100d4c', int64), &
    int(z'4cc5d4becb3e42b6', int64), int(z'597f299cfc657e2a', int64), &
    int(z'5fcb6fab3ad6faec', int64), int(z'6c44198c4a475817', int64) ]

  ! NIST FIPS 202 Keccak-f[1600] 24 iota round constants
  integer(int64), parameter :: KECCAK_RC(0:23) = [ &
    int(z'0000000000000001', int64), int(z'0000000000008082', int64), &
    int(z'800000000000808a', int64), int(z'8000000080008000', int64), &
    int(z'000000000000808b', int64), int(z'0000000080000001', int64), &
    int(z'8000000080008081', int64), int(z'8000000000008009', int64), &
    int(z'000000000000008a', int64), int(z'0000000000000088', int64), &
    int(z'0000000080008009', int64), int(z'000000008000000a', int64), &
    int(z'000000008000808b', int64), int(z'800000000000008b', int64), &
    int(z'8000000000008089', int64), int(z'8000000000008003', int64), &
    int(z'8000000000008002', int64), int(z'8000000000000080', int64), &
    int(z'000000000000800a', int64), int(z'800000008000000a', int64), &
    int(z'8000000080008081', int64), int(z'8000000000008080', int64), &
    int(z'0000000080000001', int64), int(z'8000000080008008', int64) ]

  ! Keccak-f[1600] rho rotation offsets indexed by (x, y) in 0..4
  integer, parameter :: KECCAK_RHO(0:4, 0:4) = reshape([ &
     0,  1, 62, 28, 27, &
    36, 44,  6, 55, 20, &
     3, 10, 43, 25, 39, &
    41, 45, 15, 21,  8, &
    18,  2, 61, 56, 14 ], [5, 5])

  type :: ft_sha512_ctx_t
    integer(int64) :: h(0:7) = SHA512_H_INIT
    integer(int64) :: total_lo = 0_int64
    integer(int64) :: total_hi = 0_int64
    integer :: buf_len = 0
    integer(int32) :: buf(0:127) = 0_int32
  end type ft_sha512_ctx_t

  type :: ft_keccak_ctx_t
    integer(int64) :: state(0:4, 0:4) = 0_int64
    integer :: rate_bytes = 136
    integer :: domain_sep = 6
    integer :: pos = 0
    logical :: finalized = .false.
  end type ft_keccak_ctx_t

contains

  !> Overflow-free unsigned 64-bit modular addition (a + b) mod 2^64.
  pure integer(int64) function add_u64(a, b) result(r)
    integer(int64), intent(in) :: a, b
    integer(int64) :: lo, hi

    lo = iand(a, M32) + iand(b, M32)
    hi = iand(ishft(a, -32), M32) + iand(ishft(b, -32), M32) + ishft(lo, -32)
    r  = ior(ishft(iand(hi, M32), 32), iand(lo, M32))
  end function add_u64

  pure integer(int64) function rotr64(x, n) result(r)
    integer(int64), intent(in) :: x
    integer, intent(in) :: n

    r = ishftc(x, -n, 64)
  end function rotr64

  pure integer(int64) function rotl64(x, n) result(r)
    integer(int64), intent(in) :: x
    integer, intent(in) :: n

    if (n == 0) then
      r = x
    else
      r = ishftc(x, n, 64)
    end if
  end function rotl64

  ! ============================================================================
  ! FIPS 180-4 SHA-512 (CNSA 2.0)
  ! ============================================================================

  pure subroutine sha512_compress(h, blk)
    integer(int64), intent(inout) :: h(0:7)
    integer(int32), intent(in) :: blk(0:127)
    integer(int64) :: w(0:79), a, b, c, d, e, f, g, hh
    integer(int64) :: s0, s1, ch, maj, t1, t2
    integer :: i, k

    do i = 0, 15
      w(i) = 0_int64
      do k = 0, 7
        w(i) = ior(ishft(w(i), 8), int(blk(8 * i + k), int64))
      end do
    end do

    do i = 16, 79
      s0 = ieor(ieor(rotr64(w(i - 15), 1), rotr64(w(i - 15), 8)), ishft(w(i - 15), -7))
      s1 = ieor(ieor(rotr64(w(i - 2), 19), rotr64(w(i - 2), 61)), ishft(w(i - 2), -6))
      w(i) = add_u64(add_u64(w(i - 16), s0), add_u64(w(i - 7), s1))
    end do

    a = h(0); b = h(1); c = h(2); d = h(3)
    e = h(4); f = h(5); g = h(6); hh = h(7)

    do i = 0, 79
      s1  = ieor(ieor(rotr64(e, 14), rotr64(e, 18)), rotr64(e, 41))
      ch  = ieor(iand(e, f), iand(not(e), g))
      t1  = add_u64(add_u64(add_u64(hh, s1), ch), add_u64(SHA512_K(i), w(i)))
      s0  = ieor(ieor(rotr64(a, 28), rotr64(a, 34)), rotr64(a, 39))
      maj = ieor(ieor(iand(a, b), iand(a, c)), iand(b, c))
      t2  = add_u64(s0, maj)

      hh = g; g = f; f = e
      e  = add_u64(d, t1)
      d  = c; c = b; b = a
      a  = add_u64(t1, t2)
    end do

    h(0) = add_u64(h(0), a)
    h(1) = add_u64(h(1), b)
    h(2) = add_u64(h(2), c)
    h(3) = add_u64(h(3), d)
    h(4) = add_u64(h(4), e)
    h(5) = add_u64(h(5), f)
    h(6) = add_u64(h(6), g)
    h(7) = add_u64(h(7), hh)
  end subroutine sha512_compress

  pure subroutine ft_sha512_init(ctx)
    type(ft_sha512_ctx_t), intent(out) :: ctx

    ctx%h = SHA512_H_INIT
    ctx%total_lo = 0_int64
    ctx%total_hi = 0_int64
    ctx%buf_len = 0
    ctx%buf = 0_int32
  end subroutine ft_sha512_init

  pure subroutine add_byte_count(ctx, n_bytes)
    type(ft_sha512_ctx_t), intent(inout) :: ctx
    integer(int64), intent(in) :: n_bytes
    integer(int64) :: add_bits_lo, add_bits_hi, lo_sum, hi_sum

    if (n_bytes <= 0_int64) return
    add_bits_lo = ishft(n_bytes, 3)
    add_bits_hi = ishft(n_bytes, -61)
    lo_sum = iand(ctx%total_lo, M32) + iand(add_bits_lo, M32)
    hi_sum = iand(ishft(ctx%total_lo, -32), M32) + iand(ishft(add_bits_lo, -32), M32) + &
             ishft(lo_sum, -32)
    ctx%total_lo = ior(ishft(iand(hi_sum, M32), 32), iand(lo_sum, M32))
    ctx%total_hi = add_u64(add_u64(ctx%total_hi, add_bits_hi), ishft(hi_sum, -32))
  end subroutine add_byte_count

  pure subroutine ft_sha512_update(ctx, bytes, n_bytes)
    type(ft_sha512_ctx_t), intent(inout) :: ctx
    integer(int8), contiguous, intent(in) :: bytes(:)
    integer(int64), intent(in) :: n_bytes
    integer(int64) :: i

    do i = 1_int64, n_bytes
      ctx%buf(ctx%buf_len) = iand(int(bytes(i), int32), 255_int32)
      ctx%buf_len = ctx%buf_len + 1
      if (ctx%buf_len == 128) then
        call sha512_compress(ctx%h, ctx%buf)
        ctx%buf_len = 0
      end if
    end do
    call add_byte_count(ctx, n_bytes)
  end subroutine ft_sha512_update

  pure subroutine ft_sha512_update_str(ctx, text)
    type(ft_sha512_ctx_t), intent(inout) :: ctx
    character(len=*), intent(in) :: text
    integer :: i, n

    n = len(text)
    do i = 1, n
      ctx%buf(ctx%buf_len) = iand(iachar(text(i:i)), 255_int32)
      ctx%buf_len = ctx%buf_len + 1
      if (ctx%buf_len == 128) then
        call sha512_compress(ctx%h, ctx%buf)
        ctx%buf_len = 0
      end if
    end do
    call add_byte_count(ctx, int(n, int64))
  end subroutine ft_sha512_update_str

  pure subroutine ft_sha512_final(ctx, digest_hex)
    type(ft_sha512_ctx_t), intent(inout) :: ctx
    character(len=128), intent(out) :: digest_hex
    integer(int64) :: word
    integer :: i, k, pos, nib

    ctx%buf(ctx%buf_len) = 128_int32
    ctx%buf_len = ctx%buf_len + 1

    if (ctx%buf_len > 112) then
      do i = ctx%buf_len, 127
        ctx%buf(i) = 0_int32
      end do
      call sha512_compress(ctx%h, ctx%buf)
      ctx%buf_len = 0
    end if

    do i = ctx%buf_len, 111
      ctx%buf(i) = 0_int32
    end do

    ! Append 128-bit big-endian bit length
    do i = 0, 7
      ctx%buf(112 + i) = int(iand(ishft(ctx%total_hi, -8 * (7 - i)), 255_int64), int32)
      ctx%buf(120 + i) = int(iand(ishft(ctx%total_lo, -8 * (7 - i)), 255_int64), int32)
    end do
    call sha512_compress(ctx%h, ctx%buf)

    pos = 1
    do i = 0, 7
      word = ctx%h(i)
      do k = 15, 0, -1
        nib = int(iand(ishft(word, -4 * k), 15_int64)) + 1
        digest_hex(pos:pos) = HEX_DIGITS(nib:nib)
        pos = pos + 1
      end do
    end do
  end subroutine ft_sha512_final

  pure subroutine ft_sha512_bytes(bytes, digest_hex)
    integer(int8), contiguous, intent(in) :: bytes(:)
    character(len=128), intent(out) :: digest_hex
    type(ft_sha512_ctx_t) :: ctx

    call ft_sha512_init(ctx)
    call ft_sha512_update(ctx, bytes, size(bytes, kind=int64))
    call ft_sha512_final(ctx, digest_hex)
  end subroutine ft_sha512_bytes

  pure subroutine ft_sha512_string(text, digest_hex)
    character(len=*), intent(in) :: text
    character(len=128), intent(out) :: digest_hex
    type(ft_sha512_ctx_t) :: ctx

    call ft_sha512_init(ctx)
    call ft_sha512_update_str(ctx, text)
    call ft_sha512_final(ctx, digest_hex)
  end subroutine ft_sha512_string

  subroutine ft_sha512_file(path, digest_hex, status)
    character(len=*), intent(in) :: path
    character(len=128), intent(out) :: digest_hex
    type(ft_status_t), intent(out) :: status
    integer(int64), parameter :: CHUNK = 65536_int64
    integer(int8) :: buf(CHUNK)
    type(ft_sha512_ctx_t) :: ctx
    integer :: u, ios
    integer(int64) :: fsize, remaining, to_read
    logical :: ex

    digest_hex = repeat("0", 128)
    inquire (file=path, exist=ex)
    if (.not. ex) then
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA-512: " // trim(path))
      return
    end if

    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open file for SHA-512: " // trim(path))
      return
    end if
    ! Ask by unit. Asking by name gives no size with Flang on Windows.
    inquire (unit=u, size=fsize, iostat=ios)
    if (ios /= 0 .or. fsize < 0_int64) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA-512: " // trim(path))
      return
    end if

    call ft_sha512_init(ctx)
    remaining = fsize
    do while (remaining > 0_int64)
      to_read = min(CHUNK, remaining)
      read (u, iostat=ios) buf(1:to_read)
      if (ios /= 0) then
        close (u)
        status = ft_status_err(FT_ERR_IO, "read error during SHA-512: " // trim(path))
        return
      end if
      call ft_sha512_update(ctx, buf, to_read)
      remaining = remaining - to_read
    end do
    close (u)

    call ft_sha512_final(ctx, digest_hex)
    status = ft_status_ok()
  end subroutine ft_sha512_file

  ! ============================================================================
  ! NIST FIPS 202 Keccak-f[1600] (SHA3-256, SHA3-512, SHAKE256)
  ! ============================================================================

  pure subroutine keccak_f1600(a)
    integer(int64), intent(inout) :: a(0:4, 0:4)
    integer(int64) :: c(0:4), d(0:4), b(0:4, 0:4)
    integer :: r, x, y

    do r = 0, 23
      ! Theta
      do x = 0, 4
        c(x) = ieor(ieor(ieor(a(x, 0), a(x, 1)), ieor(a(x, 2), a(x, 3))), a(x, 4))
      end do
      do x = 0, 4
        d(x) = ieor(c(modulo(x - 1, 5)), rotl64(c(modulo(x + 1, 5)), 1))
      end do
      do y = 0, 4
        do x = 0, 4
          a(x, y) = ieor(a(x, y), d(x))
        end do
      end do

      ! Rho and Pi
      do y = 0, 4
        do x = 0, 4
          b(y, modulo(2 * x + 3 * y, 5)) = rotl64(a(x, y), KECCAK_RHO(x, y))
        end do
      end do

      ! Chi
      do y = 0, 4
        do x = 0, 4
          a(x, y) = ieor(b(x, y), iand(not(b(modulo(x + 1, 5), y)), b(modulo(x + 2, 5), y)))
        end do
      end do

      ! Iota
      a(0, 0) = ieor(a(0, 0), KECCAK_RC(r))
    end do
  end subroutine keccak_f1600

  pure subroutine xor_state_byte(state, byte_idx, val)
    integer(int64), intent(inout) :: state(0:4, 0:4)
    integer, intent(in) :: byte_idx, val
    integer :: lane, x, y, shift_bits

    lane = byte_idx / 8
    x = modulo(lane, 5)
    y = lane / 5
    shift_bits = 8 * modulo(byte_idx, 8)
    state(x, y) = ieor(state(x, y), ishft(int(iand(val, 255), int64), shift_bits))
  end subroutine xor_state_byte

  pure integer function get_state_byte(state, byte_idx) result(val)
    integer(int64), intent(in) :: state(0:4, 0:4)
    integer, intent(in) :: byte_idx
    integer :: lane, x, y, shift_bits

    lane = byte_idx / 8
    x = modulo(lane, 5)
    y = lane / 5
    shift_bits = 8 * modulo(byte_idx, 8)
    val = int(iand(ishft(state(x, y), -shift_bits), 255_int64))
  end function get_state_byte

  pure subroutine ft_keccak_init(ctx, rate_bytes, domain_sep)
    type(ft_keccak_ctx_t), intent(out) :: ctx
    integer, intent(in) :: rate_bytes, domain_sep

    ctx%state = 0_int64
    ctx%rate_bytes = max(1, min(200, rate_bytes))
    ctx%domain_sep = domain_sep
    ctx%pos = 0
    ctx%finalized = .false.
  end subroutine ft_keccak_init

  pure subroutine ft_keccak_absorb(ctx, bytes, n_bytes)
    type(ft_keccak_ctx_t), intent(inout) :: ctx
    integer(int8), contiguous, intent(in) :: bytes(:)
    integer(int64), intent(in) :: n_bytes
    integer(int64) :: i
    integer :: b

    if (ctx%finalized) return
    do i = 1_int64, min(n_bytes, size(bytes, kind=int64))
      b = iand(int(bytes(i), int32), 255_int32)
      call xor_state_byte(ctx%state, ctx%pos, b)
      ctx%pos = ctx%pos + 1
      if (ctx%pos == ctx%rate_bytes) then
        call keccak_f1600(ctx%state)
        ctx%pos = 0
      end if
    end do
  end subroutine ft_keccak_absorb

  pure subroutine ft_keccak_absorb_str(ctx, text)
    type(ft_keccak_ctx_t), intent(inout) :: ctx
    character(len=*), intent(in) :: text
    integer :: i, n, b

    if (ctx%finalized) return
    n = len(text)
    do i = 1, n
      b = iand(iachar(text(i:i)), 255)
      call xor_state_byte(ctx%state, ctx%pos, b)
      ctx%pos = ctx%pos + 1
      if (ctx%pos == ctx%rate_bytes) then
        call keccak_f1600(ctx%state)
        ctx%pos = 0
      end if
    end do
  end subroutine ft_keccak_absorb_str

  pure subroutine ft_keccak_squeeze(ctx, out_bytes, n_out)
    type(ft_keccak_ctx_t), intent(inout) :: ctx
    integer(int8), intent(out) :: out_bytes(:)
    integer, intent(in) :: n_out
    integer :: i, b

    if (.not. ctx%finalized) then
      call xor_state_byte(ctx%state, ctx%pos, ctx%domain_sep)
      call xor_state_byte(ctx%state, ctx%rate_bytes - 1, 128)
      call keccak_f1600(ctx%state)
      ctx%pos = 0
      ctx%finalized = .true.
    end if

    do i = 1, min(n_out, size(out_bytes))
      if (ctx%pos == ctx%rate_bytes) then
        call keccak_f1600(ctx%state)
        ctx%pos = 0
      end if
      b = get_state_byte(ctx%state, ctx%pos)
      if (b >= 128) then
        out_bytes(i) = int(b - 256, int8)
      else
        out_bytes(i) = int(b, int8)
      end if
      ctx%pos = ctx%pos + 1
    end do
  end subroutine ft_keccak_squeeze

  pure subroutine bytes_to_hex(bytes, n_bytes, hex_out)
    integer(int8), intent(in) :: bytes(:)
    integer, intent(in) :: n_bytes
    character(len=*), intent(out) :: hex_out
    integer :: i, b, hi, lo

    do i = 1, n_bytes
      b = iand(int(bytes(i), int32), 255_int32)
      hi = ishft(b, -4) + 1
      lo = iand(b, 15) + 1
      hex_out(2 * i - 1:2 * i - 1) = HEX_DIGITS(hi:hi)
      hex_out(2 * i:2 * i) = HEX_DIGITS(lo:lo)
    end do
  end subroutine bytes_to_hex

  pure subroutine ft_sha3_256_bytes(bytes, digest_hex)
    integer(int8), contiguous, intent(in) :: bytes(:)
    character(len=64), intent(out) :: digest_hex
    type(ft_keccak_ctx_t) :: ctx
    integer(int8) :: raw(32)

    call ft_keccak_init(ctx, 136, 6)
    call ft_keccak_absorb(ctx, bytes, size(bytes, kind=int64))
    call ft_keccak_squeeze(ctx, raw, 32)
    call bytes_to_hex(raw, 32, digest_hex)
  end subroutine ft_sha3_256_bytes

  pure subroutine ft_sha3_256_string(text, digest_hex)
    character(len=*), intent(in) :: text
    character(len=64), intent(out) :: digest_hex
    type(ft_keccak_ctx_t) :: ctx
    integer(int8) :: raw(32)

    call ft_keccak_init(ctx, 136, 6)
    call ft_keccak_absorb_str(ctx, text)
    call ft_keccak_squeeze(ctx, raw, 32)
    call bytes_to_hex(raw, 32, digest_hex)
  end subroutine ft_sha3_256_string

  subroutine ft_sha3_256_file(path, digest_hex, status)
    character(len=*), intent(in) :: path
    character(len=64), intent(out) :: digest_hex
    type(ft_status_t), intent(out) :: status
    integer(int64), parameter :: CHUNK = 65536_int64
    integer(int8) :: buf(CHUNK), raw(32)
    type(ft_keccak_ctx_t) :: ctx
    integer :: u, ios
    integer(int64) :: fsize, remaining, to_read
    logical :: ex

    digest_hex = repeat("0", 64)
    inquire (file=path, exist=ex)
    if (.not. ex) then
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA3-256: " // trim(path))
      return
    end if
    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open file for SHA3-256: " // trim(path))
      return
    end if
    ! Ask by unit. Asking by name gives no size with Flang on Windows.
    inquire (unit=u, size=fsize, iostat=ios)
    if (ios /= 0 .or. fsize < 0_int64) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA3-256: " // trim(path))
      return
    end if
    call ft_keccak_init(ctx, 136, 6)
    remaining = fsize
    do while (remaining > 0_int64)
      to_read = min(CHUNK, remaining)
      read (u, iostat=ios) buf(1:to_read)
      if (ios /= 0) then
        close (u)
        status = ft_status_err(FT_ERR_IO, "read error during SHA3-256: " // trim(path))
        return
      end if
      call ft_keccak_absorb(ctx, buf, to_read)
      remaining = remaining - to_read
    end do
    close (u)
    call ft_keccak_squeeze(ctx, raw, 32)
    call bytes_to_hex(raw, 32, digest_hex)
    status = ft_status_ok()
  end subroutine ft_sha3_256_file

  pure subroutine ft_sha3_512_bytes(bytes, digest_hex)
    integer(int8), contiguous, intent(in) :: bytes(:)
    character(len=128), intent(out) :: digest_hex
    type(ft_keccak_ctx_t) :: ctx
    integer(int8) :: raw(64)

    call ft_keccak_init(ctx, 72, 6)
    call ft_keccak_absorb(ctx, bytes, size(bytes, kind=int64))
    call ft_keccak_squeeze(ctx, raw, 64)
    call bytes_to_hex(raw, 64, digest_hex)
  end subroutine ft_sha3_512_bytes

  pure subroutine ft_sha3_512_string(text, digest_hex)
    character(len=*), intent(in) :: text
    character(len=128), intent(out) :: digest_hex
    type(ft_keccak_ctx_t) :: ctx
    integer(int8) :: raw(64)

    call ft_keccak_init(ctx, 72, 6)
    call ft_keccak_absorb_str(ctx, text)
    call ft_keccak_squeeze(ctx, raw, 64)
    call bytes_to_hex(raw, 64, digest_hex)
  end subroutine ft_sha3_512_string

  subroutine ft_sha3_512_file(path, digest_hex, status)
    character(len=*), intent(in) :: path
    character(len=128), intent(out) :: digest_hex
    type(ft_status_t), intent(out) :: status
    integer(int64), parameter :: CHUNK = 65536_int64
    integer(int8) :: buf(CHUNK), raw(64)
    type(ft_keccak_ctx_t) :: ctx
    integer :: u, ios
    integer(int64) :: fsize, remaining, to_read
    logical :: ex

    digest_hex = repeat("0", 128)
    inquire (file=path, exist=ex)
    if (.not. ex) then
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA3-512: " // trim(path))
      return
    end if
    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open file for SHA3-512: " // trim(path))
      return
    end if
    ! Ask by unit. Asking by name gives no size with Flang on Windows.
    inquire (unit=u, size=fsize, iostat=ios)
    if (ios /= 0 .or. fsize < 0_int64) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "cannot stat file for SHA3-512: " // trim(path))
      return
    end if
    call ft_keccak_init(ctx, 72, 6)
    remaining = fsize
    do while (remaining > 0_int64)
      to_read = min(CHUNK, remaining)
      read (u, iostat=ios) buf(1:to_read)
      if (ios /= 0) then
        close (u)
        status = ft_status_err(FT_ERR_IO, "read error during SHA3-512: " // trim(path))
        return
      end if
      call ft_keccak_absorb(ctx, buf, to_read)
      remaining = remaining - to_read
    end do
    close (u)
    call ft_keccak_squeeze(ctx, raw, 64)
    call bytes_to_hex(raw, 64, digest_hex)
    status = ft_status_ok()
  end subroutine ft_sha3_512_file

  !> SHAKE256 extendable-output function (FIPS 202, domain separator 0x1F).
  subroutine ft_shake256_bytes(bytes, n_out, out_bytes, status)
    integer(int8), contiguous, intent(in) :: bytes(:)
    integer, intent(in) :: n_out
    integer(int8), allocatable, intent(out) :: out_bytes(:)
    type(ft_status_t), intent(out) :: status
    type(ft_keccak_ctx_t) :: ctx

    if (n_out <= 0 .or. n_out > 1048576) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "SHAKE256 output length must be 1..1048576 bytes")
      return
    end if
    allocate (out_bytes(n_out))
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, bytes, size(bytes, kind=int64))
    call ft_keccak_squeeze(ctx, out_bytes, n_out)
    status = ft_status_ok()
  end subroutine ft_shake256_bytes

  subroutine ft_shake256_string(text, n_out, digest_hex, status)
    character(len=*), intent(in) :: text
    integer, intent(in) :: n_out
    character(len=:), allocatable, intent(out) :: digest_hex
    type(ft_status_t), intent(out) :: status
    type(ft_keccak_ctx_t) :: ctx
    integer(int8), allocatable :: raw(:)

    if (n_out <= 0 .or. n_out > 1048576) then
      digest_hex = ""
      status = ft_status_err(FT_ERR_INVALID_ARG, "SHAKE256 output length must be 1..1048576 bytes")
      return
    end if
    allocate (raw(n_out))
    allocate (character(len=2 * n_out) :: digest_hex)
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb_str(ctx, text)
    call ft_keccak_squeeze(ctx, raw, n_out)
    call bytes_to_hex(raw, n_out, digest_hex)
    deallocate (raw)
    status = ft_status_ok()
  end subroutine ft_shake256_string

end module ft_pqc_hash
