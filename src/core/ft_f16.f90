!> Wave 4 IEEE-754 binary16 (FP16) codec (Kernel K1).
!> Pure standard Fortran 2018 integer bit arithmetic using ibits, ishft, iand,
!> scale, and transfer (never gfortran's 128-bit real16).
!>
!> Semantics (docs/math/01-numbers.md section 1.5, ggml/src/ggml-impl.h:439-460):
!>   - Decode (all 65,536 16-bit patterns): exact for every subnormal, normal,
!>     signed zero (+/-0.0), and +/-Inf; any binary16 NaN maps to quiet binary32 NaN
!>     preserving sign bit.
!>   - Encode (binary32 -> binary16): round-to-nearest-even on integer magnitude bits,
!>     including subnormals, signed zero, carry from subnormal to normal, overflow
!>     clamp at >= 65520 (tie to even -> Inf) and >= 2**16, and explicit NaN policy
!>     (any NaN -> quiet binary16 NaN 0x7e00 with sign bit preserved).
module ft_f16
  use ft_kinds, only: int8, int32, int64, real32
  use ft_bytes, only: ft_decode_u16, ft_encode_u16
  implicit none
  private

  public :: FT_F16_POS_INF, FT_F16_NEG_INF, FT_F16_QNAN, &
            FT_BF16_POS_INF, FT_BF16_NEG_INF, FT_BF16_QNAN
  public :: ft_f16_lut, ft_f16_lut_ready, ft_f16_init_lut
  public :: ft_f16_bits_to_f32, ft_f16_bits_to_f32_fast, &
            ft_f32_bits_to_f16_bits, ft_f32_to_f16_bits, &
            ft_f16_decode_bytes, ft_f16_encode_bytes
  public :: ft_bf16_bits_to_f32, ft_f32_bits_to_bf16_bits, ft_f32_to_bf16_bits, &
            ft_bf16_decode_bytes, ft_bf16_encode_bytes

  integer(int32), parameter :: FT_F16_POS_INF  = 31744_int32 ! 0x7c00
  integer(int32), parameter :: FT_F16_NEG_INF  = 64512_int32 ! 0xfc00
  integer(int32), parameter :: FT_F16_QNAN     = 32256_int32 ! 0x7e00
  integer(int32), parameter :: FT_BF16_POS_INF = 32640_int32 ! 0x7f80
  integer(int32), parameter :: FT_BF16_NEG_INF = 65408_int32 ! 0xff80
  integer(int32), parameter :: FT_BF16_QNAN    = 32704_int32 ! 0x7fc0

  integer(int32), parameter :: F32_INF_BITS   = 2139095040_int32 ! 0x7f800000
  integer(int32), parameter :: F32_QNAN_BITS  = 2143289344_int32 ! 0x7fc00000
  integer(int32), parameter :: F32_ABS_MASK   = 2147483647_int32 ! 0x7fffffff

  !> 65,536-entry (256 KiB, fits in L2 cache) binary16 -> binary32 lookup table.
  !> Populated once via ft_f16_init_lut() with bit-identical entries to ft_f16_bits_to_f32.
  real(real32), save, protected :: ft_f16_lut(0:65535)
  logical, save, protected :: ft_f16_lut_ready = .false.

contains

  !> Decode a 16-bit IEEE-754 binary16 bit pattern (in low 16 bits of int32)
  !> to an exact IEEE-754 binary32 real32 value.
  elemental pure function ft_f16_bits_to_f32(h) result(val)
    integer(int32), intent(in) :: h
    real(real32) :: val, mag
    integer(int32) :: hu, s, e, m, bits

    hu = iand(h, 65535_int32)
    s  = iand(hu, 32768_int32)
    e  = ibits(hu, 10, 5)
    m  = ibits(hu, 0, 10)

    if (e == 0_int32) then
      mag = scale(real(m, real32), -24)
    else if (e < 31_int32) then
      mag = scale(real(1024_int32 + m, real32), e - 25)
    else
      if (m == 0_int32) then
        mag = transfer(F32_INF_BITS, 0.0_real32)
      else
        mag = transfer(F32_QNAN_BITS, 0.0_real32)
      end if
    end if

    bits = ior(transfer(mag, 0_int32), ishft(s, 16))
    val  = transfer(bits, 0.0_real32)
  end function ft_f16_bits_to_f32

  !> Populate the 65,536-entry binary16 -> binary32 lookup table (idempotent).
  subroutine ft_f16_init_lut()
    integer(int32) :: h

    if (ft_f16_lut_ready) return
    do h = 0_int32, 65535_int32
      ft_f16_lut(h) = ft_f16_bits_to_f32(h)
    end do
    ft_f16_lut_ready = .true.
  end subroutine ft_f16_init_lut

  !> Fast LUT-backed binary16 decode (bit-identical to ft_f16_bits_to_f32 for all
  !> 65,536 patterns; falls back safely if ft_f16_init_lut has not been called yet).
  elemental pure function ft_f16_bits_to_f32_fast(h) result(val)
    integer(int32), intent(in) :: h
    real(real32) :: val

    if (ft_f16_lut_ready) then
      val = ft_f16_lut(iand(h, 65535_int32))
    else
      val = ft_f16_bits_to_f32(h)
    end if
  end function ft_f16_bits_to_f32_fast

  !> Encode a binary32 integer bit image to a 16-bit binary16 pattern [0, 65535]
  !> using round-to-nearest-even (docs/math/01-numbers.md section 1.5).
  elemental pure function ft_f32_bits_to_f16_bits(b) result(h)
    integer(int32), intent(in) :: b
    integer(int32) :: h, sign_bit, a, e, mant, s, rem, half

    sign_bit = iand(ishft(b, -16), 32768_int32)
    a = iand(b, F32_ABS_MASK)

    if (a > F32_INF_BITS) then
      ! Explicit NaN policy: canonical quiet binary16 NaN preserving sign
      h = FT_F16_QNAN
    else if (a == F32_INF_BITS) then
      h = FT_F16_POS_INF
    else
      e = ishft(a, -23)
      if (e >= 113_int32) then
        ! Normal binary16 or overflow to infinity
        h = ishft(a, -13) - 114688_int32 ! rebias: 112 * 1024
        rem = iand(a, 8191_int32)
        if (rem > 4096_int32 .or. (rem == 4096_int32 .and. iand(h, 1_int32) == 1_int32)) then
          h = h + 1_int32
        end if
        h = min(h, FT_F16_POS_INF) ! clamp magnitudes >= 2**16 to infinity
      else
        ! Subnormal binary16 or zero
        s = 126_int32 - e
        if (s > 24_int32) then
          h = 0_int32
        else
          mant = ior(iand(a, 8388607_int32), 8388608_int32)
          h = ishft(mant, -s)
          rem = iand(mant, ishft(1_int32, s) - 1_int32)
          half = ishft(1_int32, s - 1_int32)
          if (rem > half .or. (rem == half .and. iand(h, 1_int32) == 1_int32)) then
            h = h + 1_int32
          end if
        end if
      end if
    end if

    h = ior(h, sign_bit)
  end function ft_f32_bits_to_f16_bits

  !> Encode a real32 value to its 16-bit binary16 pattern [0, 65535].
  elemental pure function ft_f32_to_f16_bits(x) result(h)
    real(real32), intent(in) :: x
    integer(int32) :: h

    h = ft_f32_bits_to_f16_bits(transfer(x, 0_int32))
  end function ft_f32_to_f16_bits

  !> Decode a binary16 scalar from two raw bytes at 1-based offset1.
  pure function ft_f16_decode_bytes(buf, offset1, is_le) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: offset1
    logical, intent(in) :: is_le
    real(real32) :: val
    integer(int32) :: h

    h = ft_decode_u16(buf, offset1, is_le)
    val = ft_f16_bits_to_f32_fast(h)
  end function ft_f16_decode_bytes

  !> Encode a binary32 scalar as two binary16 raw bytes at 1-based offset1.
  pure subroutine ft_f16_encode_bytes(val, buf, offset1, is_le)
    real(real32), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: offset1
    logical, intent(in) :: is_le
    integer(int32) :: h

    h = ft_f32_to_f16_bits(val)
    call ft_encode_u16(h, buf, offset1, is_le)
  end subroutine ft_f16_encode_bytes

  !> Decode a 16-bit bfloat16 pattern (low 16 bits of int32) to exact real32.
  elemental pure function ft_bf16_bits_to_f32(h) result(val)
    integer(int32), intent(in) :: h
    real(real32) :: val

    val = transfer(ishft(iand(h, 65535_int32), 16), 0.0_real32)
  end function ft_bf16_bits_to_f32

  !> Encode a binary32 bit image to bfloat16 [0, 65535] (round-to-nearest-even,
  !> matching ggml_compute_fp32_to_bf16, ggml-impl.h:726-740, docs/math/01-numbers.md).
  elemental pure function ft_f32_bits_to_bf16_bits(b) result(h)
    integer(int32), intent(in) :: b
    integer(int32) :: h, sign_bit, a

    sign_bit = iand(ishft(b, -16), 32768_int32)
    a = iand(b, F32_ABS_MASK)
    if (a > F32_INF_BITS) then
      h = FT_BF16_QNAN
    else
      h = ishft(a + 32767_int32 + iand(ishft(a, -16), 1_int32), -16)
    end if
    h = ior(h, sign_bit)
  end function ft_f32_bits_to_bf16_bits

  !> Encode a real32 value to its 16-bit bfloat16 pattern [0, 65535].
  elemental pure function ft_f32_to_bf16_bits(x) result(h)
    real(real32), intent(in) :: x
    integer(int32) :: h

    h = ft_f32_bits_to_bf16_bits(transfer(x, 0_int32))
  end function ft_f32_to_bf16_bits

  !> Decode a bfloat16 scalar from two raw bytes at 1-based offset1.
  pure function ft_bf16_decode_bytes(buf, offset1, is_le) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: offset1
    logical, intent(in) :: is_le
    real(real32) :: val
    integer(int32) :: h

    h = ft_decode_u16(buf, offset1, is_le)
    val = ft_bf16_bits_to_f32(h)
  end function ft_bf16_decode_bytes

  !> Encode a binary32 scalar as two bfloat16 raw bytes at 1-based offset1.
  pure subroutine ft_bf16_encode_bytes(val, buf, offset1, is_le)
    real(real32), intent(in) :: val
    integer(int8), contiguous, intent(inout) :: buf(:)
    integer(int64), intent(in) :: offset1
    logical, intent(in) :: is_le
    integer(int32) :: h

    h = ft_f32_to_bf16_bits(val)
    call ft_encode_u16(h, buf, offset1, is_le)
  end subroutine ft_bf16_encode_bytes

end module ft_f16
