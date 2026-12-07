! Exhaustive check of the integer binary32 -> binary16 encoder over all 2**32 bit patterns.
! Prints checksums that a reference converter (numpy float16, round to nearest even) must reproduce.
program check_f16
  use iso_fortran_env, only: int32, int64, real32
  implicit none
  integer(int64) :: i, s1, s2, nnan
  integer(int32) :: b, h
  s1 = 0; s2 = 0; nnan = 0
  do i = 0_int64, 4294967295_int64
    if (i >= 2147483648_int64) then
      b = int(i - 4294967296_int64, int32)
    else
      b = int(i, int32)
    end if
    if (iand(b, 2147483647_int32) > 2139095040_int32) then   ! NaN: payload policy is not compared
      nnan = nnan + 1
      cycle
    end if
    h = f32_to_f16_bits(b)
    s1 = s1 + h
    s2 = s2 + int(h, int64) * (mod(i, 251_int64) + 1_int64)
  end do
  print '(a,i0,1x,i0,1x,i0)', 'nan_count sum_h sum_h_weighted = ', nnan, s1, s2
contains
  pure function f32_to_f16_bits(b) result(h)       ! b is the integer image of a binary32 value
    integer(int32), intent(in) :: b
    integer(int32) :: h, sign, a, e, mant, s, rem, half
    sign = iand(ishft(b, -16), 32768_int32)
    a = iand(b, 2147483647_int32)
    if (a >= 2139095040_int32) then                 ! infinity (NaN is filtered by the caller)
      h = 31744_int32
    else
      e = ishft(a, -23)
      if (e >= 113_int32) then                      ! result is a normal half or overflows to infinity
        h = ishft(a, -13) - 114688_int32            ! rebias: 112 << 10
        rem = iand(a, 8191_int32)
        if (rem > 4096_int32 .or. (rem == 4096_int32 .and. iand(h, 1_int32) == 1_int32)) h = h + 1_int32
        h = min(h, 31744_int32)                      ! inputs of 2**16 and above overflow to infinity
      else                                          ! subnormal half, or zero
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
