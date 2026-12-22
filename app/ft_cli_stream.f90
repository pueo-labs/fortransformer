!> Callbacks live in a module, not inside the main program. Passing an internal
!> procedure can need code on the stack, which Windows and Apple silicon refuse
!> to run when Flang built the program.
module ft_cli_stream
  use, intrinsic :: iso_fortran_env, only: error_unit, int32, output_unit
  use ft_utf8, only: ft_terminal_text
  implicit none
  private
  public :: quiet_progress, show_progress, stream_stdout_cb

  logical :: quiet_progress = .false.

contains

  !> Live token streaming callback writing UTF-8 pieces immediately to stdout.
  subroutine stream_stdout_cb(token_id, piece, cancel)
    integer(int32), intent(in) :: token_id
    character(len=*), intent(in) :: piece
    logical, intent(inout) :: cancel

    if (token_id == -999999_int32) cancel = .true.
    if (len(piece) > 0) then
      write (output_unit, '(a)', advance='no') ft_terminal_text(piece)
      flush (output_unit)
    end if
  end subroutine stream_stdout_cb

  !> One line on standard error while an agent works.
  subroutine show_progress(text)
    character(len=*), intent(in) :: text

    if (quiet_progress) return
    write (error_unit, '(a)') ft_terminal_text(text)
    flush (error_unit)
  end subroutine show_progress

end module ft_cli_stream
