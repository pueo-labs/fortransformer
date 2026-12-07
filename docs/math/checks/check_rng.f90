! xoshiro128** (Blackman and Vigna, v1.1) with 32-bit words held in int64 and masked; no unsigned type, no overflow.
! Prints the first five outputs for state (1, 2, 3, 4) and an XOR/sum checksum of the first 10**6 outputs, which the
! authors' C reference (xoshiro128starstar.c) reproduces.
program check_rng
  use iso_fortran_env, only: int64
  implicit none
  integer(int64), parameter :: m32 = 4294967295_int64
  integer(int64) :: s(4), r, cx, cs
  integer :: i
  s = [1_int64, 2_int64, 3_int64, 4_int64]
  do i = 1, 5
    call next(s, r); write (*, '(i0,1x)', advance='no') r
  end do
  print *
  s = [1_int64, 2_int64, 3_int64, 4_int64]
  cx = 0; cs = 0
  do i = 1, 1000000
    call next(s, r); cx = ieor(cx, r); cs = cs + r
  end do
  print '(a,i0,1x,i0)', 'xor and sum of first 10**6 outputs: ', cx, cs
contains
  pure function rotl(x, k) result(y)
    integer(int64), intent(in) :: x
    integer, intent(in) :: k
    integer(int64) :: y
    y = iand(ior(ishft(x, k), ishft(x, k - 32)), m32)       ! x < 2**32 and k is 7 or 11, so ishft(x, k) < 2**43 fits in int64; the negative shift is a right shift by 32-k
  end function
  pure subroutine next(s, res)
    integer(int64), intent(inout) :: s(4)
    integer(int64), intent(out) :: res
    integer(int64) :: t
    res = iand(rotl(iand(s(2) * 5_int64, m32), 7) * 9_int64, m32)   ! products stay below 2**36
    t = iand(ishft(s(2), 9), m32)
    s(3) = ieor(s(3), s(1)); s(4) = ieor(s(4), s(2))
    s(2) = ieor(s(2), s(3)); s(1) = ieor(s(1), s(4))
    s(3) = ieor(s(3), t)
    s(4) = rotl(s(4), 11)
  end subroutine
end program
