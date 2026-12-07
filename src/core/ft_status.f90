!> Structured error-handling contract for library modules under src/.
!> Library procedures return ft_status_t and never call error stop.
module ft_status
  use ft_kinds, only: int32
  implicit none
  private

  public :: FT_OK, FT_ERR_IO, FT_ERR_TRUNCATED, FT_ERR_FORMAT, &
            FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, FT_ERR_INVALID_ARG, &
            FT_ERR_CANCELLED
  public :: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, ft_status_name

  integer(int32), parameter :: FT_OK              = 0_int32
  integer(int32), parameter :: FT_ERR_IO          = 1_int32
  integer(int32), parameter :: FT_ERR_TRUNCATED   = 2_int32
  integer(int32), parameter :: FT_ERR_FORMAT      = 3_int32
  integer(int32), parameter :: FT_ERR_UNSUPPORTED = 4_int32
  integer(int32), parameter :: FT_ERR_LIMIT       = 5_int32
  integer(int32), parameter :: FT_ERR_INVALID_ARG = 6_int32
  integer(int32), parameter :: FT_ERR_CANCELLED   = 7_int32

  type :: ft_status_t
    integer(int32) :: code = FT_OK
    character(len=:), allocatable :: message
  end type ft_status_t

contains

  pure function ft_status_ok() result(st)
    type(ft_status_t) :: st

    st%code = FT_OK
    st%message = ""
  end function ft_status_ok

  pure function ft_status_err(code, message) result(st)
    integer(int32), intent(in) :: code
    character(len=*), intent(in) :: message
    type(ft_status_t) :: st

    st%code = code
    st%message = message
  end function ft_status_err

  pure logical function ft_is_ok(st)
    type(ft_status_t), intent(in) :: st

    ft_is_ok = (st%code == FT_OK)
  end function ft_is_ok

  pure function ft_status_name(code) result(name)
    integer(int32), intent(in) :: code
    character(len=:), allocatable :: name

    select case (code)
    case (FT_OK)
      name = "OK"
    case (FT_ERR_IO)
      name = "IO_ERROR"
    case (FT_ERR_TRUNCATED)
      name = "TRUNCATED"
    case (FT_ERR_FORMAT)
      name = "FORMAT_ERROR"
    case (FT_ERR_UNSUPPORTED)
      name = "UNSUPPORTED"
    case (FT_ERR_LIMIT)
      name = "LIMIT_EXCEEDED"
    case (FT_ERR_INVALID_ARG)
      name = "INVALID_ARG"
    case (FT_ERR_CANCELLED)
      name = "CANCELLED"
    case default
      name = "UNKNOWN_ERROR"
    end select
  end function ft_status_name

end module ft_status
