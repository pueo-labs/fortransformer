!> Named standard Fortran 2018 numeric kinds from iso_fortran_env.
!> Every module in fortransformer imports fixed-width kinds from here.
module ft_kinds
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64, &
                                           real32, real64
  implicit none
  private

  public :: int8, int16, int32, int64, real32, real64
  public :: FT_MAX_INT64, FT_VERSION

  integer(int64), parameter :: FT_MAX_INT64 = huge(0_int64)
  character(len=*), parameter :: FT_VERSION = "1.10.0"

end module ft_kinds
