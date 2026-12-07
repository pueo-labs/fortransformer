! Exhaustive check of the integer binary32 -> bfloat16 encoder (round to nearest even) over all 2**32 patterns.
program check_bf16
  use iso_fortran_env, only: int32, int64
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
    if (iand(b, 2147483647_int32) > 2139095040_int32) then
      nnan = nnan + 1
      cycle
    end if
    h = f32_to_bf16_bits(b)
    s1 = s1 + h
    s2 = s2 + int(h, int64) * (mod(i, 251_int64) + 1_int64)
  end do
  print '(a,i0,1x,i0,1x,i0)', 'nan_count sum_h sum_h_weighted = ', nnan, s1, s2
contains
  pure function f32_to_bf16_bits(b) result(h)
    integer(int32), intent(in) :: b
    integer(int32) :: h, a
    a = iand(b, 2147483647_int32)                                      ! magnitude, cannot overflow when 0x7FFF is added
    h = ishft(a + 32767_int32 + iand(ishft(a, -16), 1_int32), -16)
    h = ior(h, iand(ishft(b, -16), 32768_int32))
  end function
end program
