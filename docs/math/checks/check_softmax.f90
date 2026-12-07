! Softmax and SiLU relative error against the derived bounds, using the system expf (max error 0.501 ulp, see check_exp):
!   softmax:  |dp_i| / p_i <= (|z_i| + 4 eps + 2 + ln n) u + O(u^2),  z_i = s_i - max(s),  eps = 0.5
!   SiLU:     relative error <= (2 eps + 2) u;  SwiGLU (times the up value): (2 eps + 3) u
program check_softmax
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: n = 2048, ntrial = 2000
  real(real32), parameter :: u = 2.0_real32**(-24)
  real(real32) :: s(n), e(n), p(n), mx, z, inv
  real(real64) :: es(n), pe(n), sum64, sumd, worst, ratio, sigma(3), xs, ys, ex
  integer :: k, t, i
  sigma = [1.0_real64, 4.0_real64, 10.0_real64]
  do k = 1, 3
    worst = 0
    do t = 1, ntrial
      call random_number(s)
      s = real(sigma(k), real32) * (2.0_real32*s - 1.0_real32) * 1.7_real32
      mx = maxval(s)
      sumd = 0
      do i = 1, n
        z = s(i) - mx
        e(i) = exp(z)
        sumd = sumd + real(e(i), real64)          ! sum in binary64, as ggml_vec_soft_max_f32
      end do
      inv = real(1.0_real64 / sumd, real32)        ! sum = 1.0/sum, then scale (ops.cpp:6038)
      p = e * inv
      ! exact softmax of the same binary32 scores, in binary64
      sum64 = 0
      do i = 1, n
        es(i) = exp(real(s(i), real64) - real(mx, real64)); sum64 = sum64 + es(i)
      end do
      pe = es / sum64
      do i = 1, n
        z = s(i) - mx
        ratio = abs(real(p(i), real64) - pe(i)) / pe(i) &
              / ((abs(real(z, real64)) + 4.0_real64 * 0.5_real64 + 2.0_real64 + log(real(n, real64))) * real(u, real64))
        worst = max(worst, ratio)
      end do
    end do
    print '(a,f5.1,a,f6.3)', 'softmax, score spread ', sigma(k) * 1.7, ': max (observed rel err) / bound =', worst
  end do
  worst = 0
  do t = 1, 4000000
    call random_number(z); z = (z - 0.5_real32) * 60.0_real32
    ex = real(z, real64) / (1.0_real64 + exp(-real(z, real64)))
    ys = real(z / (1.0_real32 + exp(-z)), real64)
    if (abs(ex) > 1.0e-30_real64) then
      worst = max(worst, abs(ys - ex) / abs(ex) / ((2.0_real64 * 0.5_real64 + 2.0_real64) * real(u, real64)))
    end if
  end do
  xs = worst
  print '(a,f6.3)', 'SiLU, x in [-30,30]: max (observed rel err) / ((2 eps + 2) u) =', xs
end program
