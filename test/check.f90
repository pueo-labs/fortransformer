!> Smoke tests with no test framework (no dependencies, by design).
!> Exits non-zero on the first failure so `fpm test` goes red.
program check
  use fortransformer, only: version, banner
  use, intrinsic :: iso_fortran_env, only: int32, int8
  implicit none

  call test_banner()
  call test_stream_roundtrip()
  print '(a)', "all checks passed"

contains

  subroutine test_banner()
    if (len_trim(version) == 0) error stop "version is empty"
    if (index(banner(), version) == 0) error stop "banner does not mention the version"
  end subroutine test_banner

  !> Model files are raw bytes, so prove that unformatted stream access can
  !> write and read them back exactly. Little-endian fixed-width values are
  !> what GGUF uses; this only checks the plumbing, not the byte order.
  subroutine test_stream_roundtrip()
    integer :: unit, ios
    integer(int32) :: magic_in, magic_out
    integer(int8) :: bytes_in(4), bytes_out(4)
    character(len=*), parameter :: path = "check_stream.tmp"

    magic_out = int(z"46554747", int32)   ! the bytes 'G' 'G' 'U' 'F' on little-endian
    bytes_out = [1_int8, 2_int8, 3_int8, 4_int8]

    open (newunit=unit, file=path, access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) error stop "cannot open scratch file for writing"
    write (unit) magic_out, bytes_out
    close (unit)

    open (newunit=unit, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) error stop "cannot open scratch file for reading"
    read (unit) magic_in, bytes_in
    close (unit, status="delete")

    if (magic_in /= magic_out) error stop "int32 did not round-trip"
    if (any(bytes_in /= bytes_out)) error stop "int8 array did not round-trip"
  end subroutine test_stream_roundtrip

end program check
