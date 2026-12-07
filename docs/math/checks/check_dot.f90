! Dot-product error: sequential float, sequential double, 16 accumulators, pairwise.
! Compare against a real64 sum of exact products, and against gamma_n * sum|x||y|.
! Two data sets: uniform in [-1,1] (mixed signs) and uniform in [0,1] (all positive).
! The generator is seeded with a fixed state so the numbers are reproducible.
program check_dot
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: ns(4) = [64, 576, 1536, 4096]
  integer, parameter :: ntrial = 2000
  real(real32), parameter :: u = 2.0_real32**(-24)
  integer :: in, n, t, i, mode, seed(64)
  real(real32), allocatable :: x(:), y(:)
  real(real64) :: exact, absdot, gam, e(4), mx(4), sq(4)
  real(real32) :: r(4)
  seed = 12345
  call random_seed(put=seed(1:nseed()))
  do mode = 1, 2
  if (mode == 1) then; print '(a)', 'mixed signs (uniform in [-1,1])'; else; print '(a)', 'all positive (uniform in [0,1])'; end if
  do in = 1, size(ns)
    n = ns(in); allocate(x(n), y(n))
    mx = 0; sq = 0
    gam = real(n,real64)*real(u,real64)/(1.0_real64-real(n,real64)*real(u,real64))
    do t = 1, ntrial
      call random_number(x); call random_number(y)
      if (mode == 1) then; x = 2*x - 1; y = 2*y - 1; end if
      exact = 0; absdot = 0
      do i = 1, n
        exact = exact + real(x(i),real64)*real(y(i),real64)   ! each product exact in real64
        absdot = absdot + abs(real(x(i),real64)*real(y(i),real64))
      end do
      r(1) = seq32(x,y,n); r(2) = real(seq64(x,y,n), real32); r(3) = acc16(x,y,n); r(4) = pair(x,y,1,n)
      do i = 1, 4
        e(i) = abs(real(r(i),real64)-exact)/(gam*absdot)
        mx(i) = max(mx(i), e(i)); sq(i) = sq(i) + (abs(real(r(i),real64)-exact)/(real(u,real64)*absdot))**2
      end do
    end do
    print '(a,i5,a,4es10.2,a,4f8.3)', 'n=', n, ' max err/(gamma_n sum|xy|): seq32 seq64 acc16 pairwise =', mx, &
      '   rms err/(u sum|xy|) =', sqrt(sq/ntrial)
    deallocate(x,y)
  end do
  end do
contains
  integer function nseed()
    call random_seed(size=nseed)
  end function
  function seq32(x,y,n) result(s)
    integer, intent(in) :: n; real(real32), intent(in) :: x(n), y(n); real(real32) :: s, p; integer :: i
    s = 0; do i = 1, n; p = x(i)*y(i); s = s + p; end do
  end function
  function seq64(x,y,n) result(s)
    integer, intent(in) :: n; real(real32), intent(in) :: x(n), y(n); real(real32) :: p; real(real64) :: s; integer :: i
    s = 0; do i = 1, n; p = x(i)*y(i); s = s + real(p,real64); end do
  end function
  function acc16(x,y,n) result(s)
    integer, intent(in) :: n; real(real32), intent(in) :: x(n), y(n); real(real32) :: s, a(16), p; integer :: i,k
    a = 0
    do i = 1, n-mod(n,16), 16
      do k = 1, 16; p = x(i+k-1)*y(i+k-1); a(k) = a(k) + p; end do
    end do
    s = (((a(1)+a(2))+(a(3)+a(4)))+((a(5)+a(6))+(a(7)+a(8)))) + (((a(9)+a(10))+(a(11)+a(12)))+((a(13)+a(14))+(a(15)+a(16))))
    do i = n-mod(n,16)+1, n; p = x(i)*y(i); s = s + p; end do
  end function
  recursive function pair(x,y,lo,hi) result(s)
    real(real32), intent(in) :: x(:), y(:); integer, intent(in) :: lo, hi; real(real32) :: s, p; integer :: m, i
    if (hi-lo < 8) then
      s = 0; do i = lo, hi; p = x(i)*y(i); s = s + p; end do
    else
      m = (lo+hi)/2; s = pair(x,y,lo,m) + pair(x,y,m+1,hi)
    end if
  end function
end program
