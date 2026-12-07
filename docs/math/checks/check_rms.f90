! Sum-of-squares accumulation for RMSNorm: float32 sequential vs real64 sequential (the reference),
! against the exact sum, as relative error of the mean of squares and of the resulting scale.
program check_rms
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: ds(4) = [64, 288, 576, 4096]
  integer, parameter :: ntrial = 20000
  real(real32), parameter :: u = 2.0_real32**(-24), eps = 1.0e-5_real32
  integer :: id, d, t, i
  real(real32), allocatable :: x(:), g(:)
  real(real32) :: sf, p, scale_f, scale_d, mean_f
  real(real64) :: sd, ex, gam, w1, w2, w3, w4
  do id = 1, size(ds)
    d = ds(id); allocate(x(d), g(d))
    gam = real(d,real64)*real(u,real64)/(1-real(d,real64)*real(u,real64))
    w1 = 0; w2 = 0; w3 = 0; w4 = 0
    do t = 1, ntrial
      call random_number(x); call random_number(g)
      x = (x - 0.5_real32) * 4.0_real32 * (1.0_real32 + 8.0_real32*g)       ! heavy-ish tails
      sf = 0; sd = 0; ex = 0
      do i = 1, d
        p = x(i)*x(i); sf = sf + p; sd = sd + real(p, real64)
        ex = ex + real(x(i),real64)**2
      end do
      w1 = max(w1, abs(real(sf,real64)-ex)/ex)                       ! float accumulation, relative error of the sum
      w2 = max(w2, abs(sd-ex)/ex)                                    ! double accumulation of float squares
      mean_f = real(sd/d, real32)
      scale_d = 1.0_real32/sqrt(mean_f + eps)
      scale_f = 1.0_real32/sqrt(sf/real(d,real32) + eps)
      w3 = max(w3, abs(real(scale_f,real64)-1.0_real64/sqrt(ex/d+real(eps,real64)))*sqrt(ex/d+real(eps,real64)))
      w4 = max(w4, abs(real(scale_d,real64)-1.0_real64/sqrt(ex/d+real(eps,real64)))*sqrt(ex/d+real(eps,real64)))
    end do
    print '(a,i5,a,es9.2,a,es9.2,a,es9.2,a,es9.2,a,es9.2)', 'd=', d, ' gamma_d=', gam, '  max rel err of sum: float=', w1, &
       ' double=', w2, '  scale: float=', w3, ' double=', w4
    deallocate(x, g)
  end do
end program
