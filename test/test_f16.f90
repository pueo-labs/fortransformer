!> Exhaustive Wave 4 unit tests for the binary16 (FP16) codec (Kernel K1, Issue #11):
!>   1. Exhaustive decode of all 65,536 binary16 patterns against independent real64 formula.
!>   2. Frozen IEEE-754 boundary oracle patterns (signed zero, subnormals, normals, Inf, NaN).
!>   3. Round-trip encode of every finite binary16 value (all 63,488 patterns, both signs).
!>   4. Exact rounding-boundary sweep over all 31,743 adjacent finite positive and negative
!>      binary16 intervals: midpoint (ties-to-even), midpoint - 1 ulp, midpoint + 1 ulp.
!>   5. Overflow clamp regression for >= 65520 and >= 2**16, subnormal-to-normal carry,
!>      and LE/BE raw byte codec round-trip.
program test_f16
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan, ieee_value, &
                                           ieee_positive_inf, ieee_negative_inf, &
                                           ieee_quiet_nan
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_f16, only: FT_F16_POS_INF, FT_F16_NEG_INF, FT_F16_QNAN, &
                    ft_f16_init_lut, ft_f16_lut_ready, &
                    ft_f16_bits_to_f32, ft_f16_bits_to_f32_fast, &
                    ft_f32_bits_to_f16_bits, &
                    ft_f32_to_f16_bits, ft_f16_decode_bytes, ft_f16_encode_bytes
  implicit none

  call test_exhaustive_decode_and_roundtrip()
  call test_all_adjacent_rounding_boundaries()
  call test_frozen_oracle_and_clamp()
  call test_byte_endian_roundtrip()
  call test_f16_lut_bit_identity()

  print '(a)', "test_f16: all 65,536 decode patterns, LUT bit-identity, and 63,486 rounding boundaries passed"

contains

  !> Independent IEEE-754 binary16 value in real64 (does NOT call ft_f16).
  pure function ref_f16_to_f64(h) result(v)
    integer(int32), intent(in) :: h
    real(real64) :: v
    integer(int32) :: s, e, m

    s = ishft(iand(h, 32768_int32), -15)
    e = iand(ishft(h, -10), 31_int32)
    m = iand(h, 1023_int32)
    if (e == 0_int32) then
      v = real(m, real64) * (2.0_real64 ** (-24))
    else
      v = (1.0_real64 + real(m, real64) / 1024.0_real64) * (2.0_real64 ** (e - 15))
    end if
    if (s /= 0_int32) v = -v
  end function ref_f16_to_f64

  subroutine test_exhaustive_decode_and_roundtrip()
    integer(int32) :: h, e, m, s, rt, f32_bits
    real(real32) :: f32_val
    real(real64) :: exp_val
    integer :: n_finite, n_inf, n_nan

    n_finite = 0
    n_inf = 0
    n_nan = 0

    do h = 0_int32, 65535_int32
      s = iand(h, 32768_int32)
      e = iand(ishft(h, -10), 31_int32)
      m = iand(h, 1023_int32)
      f32_val = ft_f16_bits_to_f32(h)
      f32_bits = transfer(f32_val, 0_int32)

      if (e == 31_int32 .and. m == 0_int32) then
        n_inf = n_inf + 1
        if (ieee_is_finite(f32_val) .or. ieee_is_nan(f32_val)) then
          error stop "FAIL: binary16 Inf did not decode to Inf"
        end if
        if (s == 0_int32 .and. .not. (f32_val > 0.0_real32)) error stop "FAIL: +Inf sign"
        if (s /= 0_int32 .and. .not. (f32_val < 0.0_real32)) error stop "FAIL: -Inf sign"
        rt = ft_f32_to_f16_bits(f32_val)
        if (rt /= h) error stop "FAIL: Inf round-trip"
      else if (e == 31_int32) then
        n_nan = n_nan + 1
        if (.not. ieee_is_nan(f32_val)) error stop "FAIL: binary16 NaN did not decode to NaN"
        rt = ft_f32_to_f16_bits(f32_val)
        if (iand(rt, 32767_int32) /= FT_F16_QNAN) error stop "FAIL: NaN encode policy"
      else
        n_finite = n_finite + 1
        if (.not. ieee_is_finite(f32_val)) error stop "FAIL: finite binary16 decoded non-finite"
        exp_val = ref_f16_to_f64(h)
        if (abs(real(f32_val, real64) - exp_val) > 0.0_real64) then
          print '(a,i0,a,es16.8,a,es16.8)', "FAIL: decode mismatch h=", h, &
            " got=", real(f32_val, real64), " exp=", exp_val
          error stop 1
        end if
        ! Verify exact sign bit including -0.0 (0x8000 -> 0x80000000)
        if (s == 0_int32 .and. iand(ishft(f32_bits, -31), 1_int32) /= 0_int32) then
          error stop "FAIL: positive binary16 got negative sign bit"
        end if
        if (s /= 0_int32 .and. iand(ishft(f32_bits, -31), 1_int32) /= 1_int32) then
          error stop "FAIL: negative binary16 lost sign bit"
        end if
        ! Every finite binary16 value must round-trip bit-for-bit through binary32
        rt = ft_f32_to_f16_bits(f32_val)
        if (rt /= h) then
          print '(a,i0,a,i0)', "FAIL: finite round-trip h=", h, " got=", rt
          error stop 1
        end if
      end if
    end do

    if (n_finite /= 63488 .or. n_inf /= 2 .or. n_nan /= 2046) then
      error stop "FAIL: unexpected binary16 category counts"
    end if
  end subroutine test_exhaustive_decode_and_roundtrip

  !> Verify exact round-to-nearest-even across EVERY adjacent finite binary16
  !> interval (h, h+1) for h = 0..31742 in both positive and negative signs.
  subroutine test_all_adjacent_rounding_boundaries()
    integer(int32) :: h, exp_mid, got_mid, got_lo, got_hi, sign_mask
    real(real64) :: v0, v1, mid64
    real(real32) :: mid32, lo32, hi32
    integer :: sgn

    do h = 0_int32, 31742_int32
      v0 = ref_f16_to_f64(h)
      v1 = ref_f16_to_f64(h + 1_int32)
      mid64 = 0.5_real64 * (v0 + v1)

      ! Even low bit wins exact tie
      if (iand(h, 1_int32) == 0_int32) then
        exp_mid = h
      else
        exp_mid = h + 1_int32
      end if

      do sgn = 0, 1
        if (sgn == 0) then
          sign_mask = 0_int32
          mid32 = real(mid64, real32)
          lo32 = nearest(mid32, -1.0_real32)
          hi32 = nearest(mid32, 1.0_real32)
        else
          sign_mask = 32768_int32
          mid32 = real(-mid64, real32)
          lo32 = nearest(mid32, 1.0_real32)   ! smaller magnitude
          hi32 = nearest(mid32, -1.0_real32)  ! larger magnitude
        end if

        got_mid = ft_f32_to_f16_bits(mid32)
        got_lo  = ft_f32_to_f16_bits(lo32)
        got_hi  = ft_f32_to_f16_bits(hi32)

        if (got_mid /= ior(exp_mid, sign_mask)) then
          print '(a,i0,a,i0,a,i0)', "FAIL: tie-to-even h=", h, " got=", got_mid, &
            " exp=", ior(exp_mid, sign_mask)
          error stop 1
        end if
        if (got_lo /= ior(h, sign_mask)) then
          print '(a,i0,a,i0,a,i0)', "FAIL: below-mid h=", h, " got=", got_lo, &
            " exp=", ior(h, sign_mask)
          error stop 1
        end if
        if (got_hi /= ior(h + 1_int32, sign_mask)) then
          print '(a,i0,a,i0,a,i0)', "FAIL: above-mid h=", h, " got=", got_hi, &
            " exp=", ior(h + 1_int32, sign_mask)
          error stop 1
        end if
      end do
    end do
  end subroutine test_all_adjacent_rounding_boundaries

  subroutine test_frozen_oracle_and_clamp()
    real(real32) :: pinf, ninf, qnan, sub_tiny
    integer(int32) :: h

    ! Frozen independent IEEE-754 bit patterns
    if (ft_f32_to_f16_bits(0.0_real32) /= 0_int32) error stop "FAIL: +0"
    if (ft_f32_to_f16_bits(-0.0_real32) /= 32768_int32) error stop "FAIL: -0"
    if (ft_f32_to_f16_bits(1.0_real32) /= 15360_int32) error stop "FAIL: 1.0 (0x3c00)"
    if (ft_f32_to_f16_bits(-2.0_real32) /= 49152_int32) error stop "FAIL: -2.0 (0xc000)"
    if (ft_f32_to_f16_bits(65504.0_real32) /= 31743_int32) error stop "FAIL: 65504 (0x7bff)"
    if (ft_f32_to_f16_bits(65519.0_real32) /= 31743_int32) error stop "FAIL: 65519 -> 0x7bff"

    ! Overflow tie at 65520 and clamp regression at >= 2**16 (Issue #11)
    if (ft_f32_to_f16_bits(65520.0_real32) /= FT_F16_POS_INF) error stop "FAIL: 65520 -> +Inf"
    if (ft_f32_to_f16_bits(65536.0_real32) /= FT_F16_POS_INF) error stop "FAIL: 65536 clamp -> +Inf"
    if (ft_f32_to_f16_bits(1.0e20_real32) /= FT_F16_POS_INF) error stop "FAIL: 1e20 clamp -> +Inf"
    if (ft_f32_to_f16_bits(-65520.0_real32) /= FT_F16_NEG_INF) error stop "FAIL: -65520 -> -Inf"
    if (ft_f32_to_f16_bits(-65536.0_real32) /= FT_F16_NEG_INF) error stop "FAIL: -65536 clamp -> -Inf"
    if (ft_f32_to_f16_bits(-1.0e30_real32) /= FT_F16_NEG_INF) error stop "FAIL: -1e30 clamp -> -Inf"

    ! Zero/subnormal threshold: 2^-25 is exact tie between 0 (even) and 2^-24 (odd)
    sub_tiny = scale(1.0_real32, -25)
    if (ft_f32_to_f16_bits(sub_tiny) /= 0_int32) error stop "FAIL: 2^-25 ties to even 0"
    if (ft_f32_to_f16_bits(nearest(sub_tiny, 1.0_real32)) /= 1_int32) error stop "FAIL: >2^-25 -> 0x0001"
    if (ft_f32_to_f16_bits(scale(1.0_real32, -26)) /= 0_int32) error stop "FAIL: 2^-26 -> 0"

    ! Subnormal-to-normal carry at 2^-14 - 2^-25 (tie between 0x03ff odd and 0x0400 even)
    if (ft_f32_to_f16_bits(scale(1.0_real32, -14) - scale(1.0_real32, -25)) /= 1024_int32) then
      error stop "FAIL: subnormal->normal tie carry"
    end if

    ! Inf and NaN
    pinf = ieee_value(0.0_real32, ieee_positive_inf)
    ninf = ieee_value(0.0_real32, ieee_negative_inf)
    qnan = ieee_value(0.0_real32, ieee_quiet_nan)
    if (ft_f32_to_f16_bits(pinf) /= FT_F16_POS_INF) error stop "FAIL: +Inf encode"
    if (ft_f32_to_f16_bits(ninf) /= FT_F16_NEG_INF) error stop "FAIL: -Inf encode"
    h = ft_f32_to_f16_bits(qnan)
    if (iand(h, 32767_int32) /= FT_F16_QNAN) error stop "FAIL: qNaN encode"
    ! Signaling NaN bit pattern 0x7f800001 -> canonical quiet binary16 NaN
    h = ft_f32_bits_to_f16_bits(2139095041_int32)
    if (h /= FT_F16_QNAN) error stop "FAIL: sNaN encode"
  end subroutine test_frozen_oracle_and_clamp

  subroutine test_byte_endian_roundtrip()
    integer(int8) :: buf_le(4), buf_be(4)
    real(real32) :: v_in, v_le, v_be

    v_in = -3.25_real32
    call ft_f16_encode_bytes(v_in, buf_le, 2_int64, .true.)
    call ft_f16_encode_bytes(v_in, buf_be, 2_int64, .false.)
    if (buf_le(2) /= buf_be(3) .or. buf_le(3) /= buf_be(2)) then
      error stop "FAIL: F16 byte order swap mismatch"
    end if
    v_le = ft_f16_decode_bytes(buf_le, 2_int64, .true.)
    v_be = ft_f16_decode_bytes(buf_be, 2_int64, .false.)
    if (transfer(v_le, 0_int32) /= transfer(v_in, 0_int32) .or. &
        transfer(v_be, 0_int32) /= transfer(v_in, 0_int32)) then
      error stop "FAIL: F16 byte encode/decode round-trip"
    end if
  end subroutine test_byte_endian_roundtrip

  subroutine test_f16_lut_bit_identity()
    integer(int32) :: h, b_ref, b_fast

    ! Before init: fallback path must still be bit-identical
    do h = 0_int32, 65535_int32
      b_ref  = transfer(ft_f16_bits_to_f32(h), 0_int32)
      b_fast = transfer(ft_f16_bits_to_f32_fast(h), 0_int32)
      if (b_ref /= b_fast) error stop "FAIL: F16 fast decode pre-init mismatch"
    end do

    call ft_f16_init_lut()
    if (.not. ft_f16_lut_ready) error stop "FAIL: F16 LUT not marked ready"

    ! After init: every one of the 65,536 patterns must match bit-for-bit
    do h = 0_int32, 65535_int32
      b_ref  = transfer(ft_f16_bits_to_f32(h), 0_int32)
      b_fast = transfer(ft_f16_bits_to_f32_fast(h), 0_int32)
      if (b_ref /= b_fast) then
        print '(a,i0,a,z8.8,a,z8.8)', "FAIL: F16 LUT mismatch h=", h, " ref=", b_ref, " fast=", b_fast
        error stop 1
      end if
    end do
  end subroutine test_f16_lut_bit_identity

end program test_f16
