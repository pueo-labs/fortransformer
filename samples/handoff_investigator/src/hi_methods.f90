module hi_methods
  use iso_fortran_env, only: real64
  implicit none
contains
  ! Gradient kernel uses the centered stencil. See the method notes for limits.
  pure real(real64) function slope(x,h)
    real(real64), intent(in) :: x,h
    slope = (sin(x+h)-sin(x-h))/(2*h)
  end function slope
end module hi_methods
