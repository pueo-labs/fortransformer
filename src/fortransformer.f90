!> Top-level module for fortransformer: a tiny transformer inference engine
!> in 100% Fortran. Right now it only knows its own name and version.
module fortransformer
  implicit none
  private

  public :: version, banner

  character(len=*), parameter :: version = "0.0.1"

contains

  !> One line that says what this is and how far along it is.
  pure function banner() result(text)
    character(len=:), allocatable :: text
    text = "fortransformer " // version // " (early idea: no model loads yet)"
  end function banner

end module fortransformer
