! Max error in ulps of float32 exp built from Cody-Waite reduction plus a polynomial.
! Variants: the ggml_v_expf minimax polynomial (no fused multiply-add) and Taylor polynomials of degree 5, 6, 7.
program check_exp
  use iso_fortran_env, only: real32, real64, int32
  implicit none
  integer :: variant, stride
  real(real32) :: x, y
  real(real64) :: ex, err, worst, sumerr
  integer(int32) :: bits
  integer :: cnt
  character(len=24) :: names(5)
  names = [character(len=24) :: 'ggml minimax deg5', 'Taylor deg5', 'Taylor deg6', &
           'Taylor deg7', 'libm expf']
  stride = 1009
  do variant = 1, 5
    worst = 0; sumerr = 0; cnt = 0
    ! x from -87 to 88 in steps of consecutive floats (strided over the integer image)
    do bits = 0_int32, transfer(87.0_real32, 0_int32), stride          ! positive 0..87
      x = transfer(bits, 0.0_real32); call one(x)
    end do
    do bits = 0_int32, transfer(87.0_real32, 0_int32), stride          ! negative -0..-87
      x = -transfer(bits, 0.0_real32); call one(x)
    end do
    print '(a24,a,f7.3,a,f7.4,a,i0)', names(variant), ' max ulp error =', worst, '  mean =', sumerr/cnt, '  samples=', cnt
  end do
contains
  subroutine one(x)
    real(real32), intent(in) :: x
    ex = exp(real(x,real64))
    if (ex > real(huge(1.0_real32),real64) .or. ex < real(tiny(1.0_real32),real64)) return   ! normal float32 results only
    y = myexp(x, variant)
    err = abs(real(y,real64) - ex) / real(spacing(real(ex,real32)),real64)
    worst = max(worst, err); sumerr = sumerr + err; cnt = cnt + 1
  end subroutine
  function myexp(x, v) result(r)
    real(real32), intent(in) :: x; integer, intent(in) :: v; real(real32) :: r, n, b, u, j, p
    integer :: deg, m
    real(real32), parameter :: log2e = 1.4426950216_real32
    integer :: k
    if (v == 5) then; r = exp(x); return; end if
    n = real(nint(x*log2e), real32)
    k = nint(n)
    b = (x - n*0.693145751953125_real32) - n*1.428606765330187e-06_real32   ! 0x1.62e4p-1 and 0x1.7f7d1cp-20, as in ggml_v_expf
    if (v == 1) then
      u = b*b
      j = ((0.008247390389442444_real32*b + 0.04189976677298546_real32)*u &
         + (0.16668395698070526_real32*b + 0.4999912679195404_real32))*u + 0.9999994039535522_real32*b
      r = scale(1.0_real32 + j, k)
      return
    end if
    deg = v + 3                       ! variants 2, 3, 4 are Taylor degrees 5, 6, 7
    p = 1.0_real32
    do m = deg, 1, -1                 ! Horner: p = 1 + b/1 * (1 + b/2 * (1 + ...))
      p = 1.0_real32 + (b / real(m, real32)) * p
    end do
    r = scale(p, k)
  end function
end program
