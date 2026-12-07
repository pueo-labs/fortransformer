! Quantization identities, checked on random data:
!  (1) the Q4_K x Q8_K block-sum identity, exactly, in integer arithmetic;
!  (2) the integer bounds that make the 8-lane int32 accumulators of the K-quant dots exact in binary32;
!  (3) the Q8_0 reconstruction bound |x - d16 q| <= d (1/2 + 127 2**-11), with the scale stored as binary16,
!      including the failure when d is a binary16 subnormal.
program check_quant
  use iso_fortran_env, only: int32, int64, real32, real64
  implicit none
  integer :: bad, t, i, j, nsub
  integer(int64) :: d, dmin, da, lhs, rhs, isum, sumi
  integer(int32) :: sc(8), mn(8), q(256), p(256), bs(16)
  real(real32) :: r(256)
  real(real64) :: worst_normal, worst_sub, ratio, scl
  ! (1) block-sum identity
  bad = 0
  do t = 1, 20000
    call random_int(1_int64, 2000_int64, d); call random_int(1_int64, 2000_int64, dmin); call random_int(1_int64, 2000_int64, da)
    do j = 1, 8; call rint32(0, 63, sc(j)); call rint32(0, 63, mn(j)); end do
    do i = 1, 256; call rint32(0, 15, q(i)); call rint32(-127, 127, p(i)); end do
    lhs = 0
    do i = 1, 256
      j = ishft(i - 1, -5) + 1
      lhs = lhs + (d * sc(j) * q(i) - dmin * mn(j)) * da * p(i)         ! sum_i xhat_i * a_i, with xhat = d sc q - dmin m
    end do
    do j = 1, 16; bs(j) = sum(p(16*(j-1)+1:16*j)); end do
    isum = 0
    do i = 1, 256; isum = isum + int(sc(ishft(i - 1, -5) + 1), int64) * q(i) * p(i); end do
    sumi = 0
    do j = 1, 16; sumi = sumi + int(bs(j), int64) * mn(ishft(j - 1, -1) + 1); end do   ! ggml: sum_j bsums(j) * mins(j/2)
    rhs = d * da * isum - dmin * da * sumi
    if (lhs /= rhs) bad = bad + 1
  end do
  print '(a,i0)', 'Q4_K x Q8_K block-sum identity, mismatches in 20000 random blocks: ', bad
  ! (2) bounds
  print '(a,i0,a,i0)', 'Q8_0 x Q8_0 block, |q| <= 127: max |sum| = ', 32*127*127, ';  with -128 on both sides: ', 32*128*128
  print '(a,i0,1x,i0,1x,i0,a,i0)', 'int32 lane bounds Q4_K, Q5_K, Q6_K: ', &
    32*63*15*127, 32*63*31*127, 32*128*32*127, '   2**24 = ', 2**24
  ! (3) Q8_0 scale bound
  worst_normal = 0; worst_sub = 0; nsub = 0
  do t = 1, 200000
    call random_number(r)
    call random_number(scl)
    r = (r - 0.5_real32) * real(10.0_real64**(-4.0_real64 + 7.0_real64*scl), real32)   ! block scale from 1e-4 to 1e3
    call q8_0_ratio(r, ratio)
    if (ratio < 0) then
      cycle
    else if (ratio > 1000) then            ! flag: scale below 2**-14 (encoded as ratio + 1000)
      worst_sub = max(worst_sub, ratio - 1000.0_real64); nsub = nsub + 1
    else
      worst_normal = max(worst_normal, ratio)
    end if
  end do
  print '(a,f6.4,a,f6.4)', 'Q8_0 max |x - d16 q| / d, binary16-normal scales: ', worst_normal, &
    '   bound 1/2 + 127 2^-11 = ', 0.5 + 127.0 * 2.0**(-11)
  print '(a,f8.3,a,i0,a)', 'Q8_0 same ratio when d is a binary16 subnormal:  ', worst_sub, '  (', nsub, ' blocks)'
contains
  subroutine rint32(lo, hi, v)
    integer, intent(in) :: lo, hi; integer(int32), intent(out) :: v; real :: a
    call random_number(a); v = lo + int(a * (hi - lo + 1)); if (v > hi) v = hi
  end subroutine
  subroutine random_int(lo, hi, v)
    integer(int64), intent(in) :: lo, hi; integer(int64), intent(out) :: v; real(real64) :: a
    call random_number(a); v = lo + int(a * real(hi - lo + 1, real64), int64); if (v > hi) v = hi
  end subroutine
  subroutine q8_0_ratio(x, ratio)       ! returns -1 for an all-zero block, ratio + 1000 when d < 2**-14
    real(real32), intent(in) :: x(32); real(real64), intent(out) :: ratio
    real(real32) :: amax, dd, id, d16; integer :: k, qk; real(real64) :: err
    integer(int32) :: hb
    amax = maxval(abs(x)); dd = amax / 127.0_real32
    if (dd <= 0.0_real32) then; ratio = -1; return; end if
    id = 1.0_real32 / dd
    hb = f32_to_f16_bits(transfer(dd, 0_int32))
    d16 = f16_bits_to_f32(hb)
    err = 0
    do k = 1, 32
      qk = nint(x(k) * id)                            ! roundf: ties away from zero
      err = max(err, abs(real(x(k), real64) - real(d16, real64) * qk))
    end do
    ratio = err / real(dd, real64)
    if (dd < 2.0_real32**(-14)) ratio = ratio + 1000.0_real64
  end subroutine
  pure function f16_bits_to_f32(h) result(v)
    integer(int32), intent(in) :: h; real(real32) :: v; integer(int32) :: e, m
    e = iand(ishft(h, -10), 31_int32); m = iand(h, 1023_int32)
    if (e == 0) then
      v = scale(real(m, real32), -24)
    else
      v = scale(real(1024 + m, real32), e - 25)
    end if
    if (iand(h, 32768_int32) /= 0) v = -v
  end function
  pure function f32_to_f16_bits(b) result(h)
    integer(int32), intent(in) :: b
    integer(int32) :: h, sign, a, e, mant, s, rem, half
    sign = iand(ishft(b, -16), 32768_int32)
    a = iand(b, 2147483647_int32)
    if (a >= 2139095040_int32) then
      h = 31744_int32
    else
      e = ishft(a, -23)
      if (e >= 113_int32) then
        h = ishft(a, -13) - 114688_int32
        rem = iand(a, 8191_int32)
        if (rem > 4096_int32 .or. (rem == 4096_int32 .and. iand(h, 1_int32) == 1_int32)) h = h + 1_int32
        h = min(h, 31744_int32)
      else
        s = 126_int32 - e
        if (s > 24_int32) then
          h = 0_int32
        else
          mant = ior(iand(a, 8388607_int32), 8388608_int32)
          h = ishft(mant, -s)
          rem = iand(mant, ishft(1_int32, s) - 1_int32)
          half = ishft(1_int32, s - 1_int32)
          if (rem > half .or. (rem == half .and. iand(h, 1_int32) == 1_int32)) h = h + 1_int32
        end if
      end if
    end if
    h = ior(h, sign)
  end function
end program
