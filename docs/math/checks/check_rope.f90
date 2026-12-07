! RoPE checks: (1) the score depends only on the position offset; (2) float32 angle error of the iterative
! table used by ggml (theta = pos; theta *= theta_scale) against an exact real64 angle.
program check_rope
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: nd = 64                       ! rotary width
  integer, parameter :: np = 6
  integer :: pos(np) = [1, 100, 2047, 8191, 32767, 131071]
  real(real64), parameter :: base = 10000.0_real64
  real(real64) :: q(2), k(2), a, th, s1, s2, maxdiff, e_iter, e_direct, ce_iter, ce_direct, ang
  real(real32) :: theta, tscale, f(nd/2), t_direct
  integer :: m, n, i, ip, p
  ! (1) relative-position identity in real64
  maxdiff = 0
  do i = 1, 1000
    call random_number(q); call random_number(k); call random_number(a)
    m = int(a*5000); call random_number(a); n = int(a*5000); th = base**(-2.0_real64*3/nd)
    s1 = dot_rot(q, m*th, k, n*th)
    s2 = dot_rot(q, 0.0_real64, k, (n-m)*th)
    maxdiff = max(maxdiff, abs(s1-s2))
  end do
  print '(a,es9.2)', 'relative-position identity, max |difference| over 1000 random cases (real64): ', maxdiff
  ! (2) angle error
  tscale = real(base, real32) ** (-2.0_real32/real(nd, real32))
  do i = 1, nd/2; f(i) = real(base, real32) ** (-2.0_real32*real(i-1, real32)/real(nd, real32)); end do
  print '(a)', ' pos      max |angle error| (iterative)   (direct p*f)    max |cos,sin error| (iterative)  (direct)'
  do ip = 1, np
    p = pos(ip); e_iter = 0; e_direct = 0; ce_iter = 0; ce_direct = 0
    theta = real(p, real32)
    do i = 1, nd/2
      ang = real(p, real64) * base**(-2.0_real64*(i-1)/nd)
      t_direct = real(p, real32) * f(i)
      e_iter = max(e_iter, abs(real(theta,real64) - ang)); e_direct = max(e_direct, abs(real(t_direct,real64) - ang))
      ce_iter = max(ce_iter, abs(real(cos(theta),real64)-cos(ang)), abs(real(sin(theta),real64)-sin(ang)))
      ce_direct = max(ce_direct, abs(real(cos(t_direct),real64)-cos(ang)), abs(real(sin(t_direct),real64)-sin(ang)))
      theta = theta * tscale
    end do
    print '(i7,4(4x,es12.3))', p, e_iter, e_direct, ce_iter, ce_direct
  end do
contains
  function dot_rot(q, aq, k, ak) result(s)
    real(real64), intent(in) :: q(2), k(2), aq, ak
    real(real64) :: s, qr(2), kr(2)
    qr = [q(1)*cos(aq)-q(2)*sin(aq), q(1)*sin(aq)+q(2)*cos(aq)]
    kr = [k(1)*cos(ak)-k(2)*sin(ak), k(1)*sin(ak)+k(2)*cos(ak)]
    s = qr(1)*kr(1) + qr(2)*kr(2)
  end function
end program
