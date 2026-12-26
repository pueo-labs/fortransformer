program test_evidence
  use iso_fortran_env, only: real64
  use measurement_reader
  implicit none
  character(*), parameter :: prefix = 'Bench B length at 09:35 measured '
  character(*), parameter :: temp = 'Bench B temperature at 09:35 measured '
  character(96) :: lines(33)
  character(8) :: digits, cm
  character(1) :: bench
  type(answer) :: result
  integer :: i
  character(96), parameter :: bad(*) = [character(96) :: '', ' ', 'Bench B', 'Bench  B', &
    'Table B length at 09:35 measured 4 m', 'Bench BB length at 09:35 measured 4 m', &
    'Bench B delta at 09:35 measured 4 C', 'Bench B length on 09:35 measured 4 m', &
    'Bench B length at 4 measured 4 m', 'Bench B length at 24:00 measured 4 m', &
    'Bench B length at 09:60 measured 4 m', 'Bench B length at 09-35 measured 4 m', &
    'Bench B length at 09:35 estimated 4 m', prefix//'1', prefix//'NaN m', prefix//'Inf m', &
    prefix//'1e3 m', prefix//'1,2 m', prefix//'- m', prefix//'1. m', prefix//'.3 m', &
    prefix//'2.3.4 m', prefix//'-1 mm', prefix//'1234567890123456 mm', prefix//'1 m extra', &
    prefix//'1 MM', temp//'2 deltaC', temp//'2 mm', temp//'-0.1 K', temp//'-273.16 C', temp//'-460 F']

  lines = prefix//'2.370 m'
  call measure(lines(:1), 'B', 'length', '09:35', 'mm', result, 1)
  call check(1, '2.370 m', 2370.0_real64, 'mm')
  if (result%source%decimal /= '2.370' .or. result%source%unit /= 'm') error stop 'lost precision label'
  call measure(lines(:1), 'B', 'length', '09:35', 'mm', result, 0)
  call deferred()
  call measure(lines(:1), 'B', 'length', '09:35', 'mm', result, 2)
  call deferred()
  call measure(lines(:1), 'B', 'length', '09:35', 'K', result)
  call deferred()
  call measure(lines, 'B', 'length', '09:35', 'm', result)
  call deferred()
  do i = 1, size(bad)
    lines(2) = bad(i)
    call measure(lines(:2), 'B', 'length', '09:35', 'm', result, 1)
    call deferred()
  end do
  lines(1) = temp//'-40 F'
  call measure(lines(:1), 'B', 'temperature', '09:35', 'C', result)
  call check(1, '-40 F', -40.0_real64, 'C')
  lines(1) = temp//'0 C'
  call measure(lines(:1), 'B', 'temperature', '09:35', 'K', result)
  call check(1, '0 C', 273.15_real64, 'K')

  ! Freeze family IDs 1..80 for development and 81..120 for future evaluation.
  do i = 1, 120
    write(digits, '(i0)') i
    write(cm, '(i0)') 100*i
    bench = achar(65 + mod(i, 26))
    if (bench == 'B') bench = 'Z'
    lines(1) = 'Bench '//bench//' length at 09:35 measured '//trim(digits)//' m'
    lines(2) = prefix//trim(digits)//' m'
    lines(3) = 'Bench B length at 08:35 measured 99 m'
    lines(4) = temp//'30 K'
    call supported(2, 2, real(1000*i, real64))
    lines(:2) = lines(2:1:-1)
    call supported(2, 1, real(1000*i, real64))
    lines(1) = prefix//trim(cm)//' cm'
    call supported(2, 1, real(1000*i, real64))
    call supported(3, 1, real(1000*i, real64))
    call supported(4, 1, real(1000*i, real64))
    lines(2) = prefix//'0.1 m'
    call measure(lines(:4), 'B', 'length', '09:35', 'mm', result, 1)
    call deferred()
    call measure(lines(3:4), 'B', 'length', '09:35', 'mm', result)
    call deferred()
  end do
  print '(a)', '120 families passed, each with 5 supported notes, a conflict and a missing observation'
contains
  subroutine supported(n, row, expected)
    integer, intent(in) :: n, row
    real(real64), intent(in) :: expected
    character(:), allocatable :: span
    span = trim(lines(row)(len(prefix)+1:))
    call measure(lines(:n), 'B', 'length', '09:35', 'mm', result)
    call check(row, span, expected, 'mm')
    call measure(lines(:n), 'B', 'length', '09:35', 'mm', result, row)
    call check(row, span, expected, 'mm')
    call measure(lines(:n), 'B', 'length', '09:35', 'mm', result, 3-row)
    call deferred()
  end subroutine

  subroutine check(row, span, expected, unit)
    integer, intent(in) :: row
    character(*), intent(in) :: span, unit
    real(real64), intent(in) :: expected
    if (.not. allocated(result%value)) error stop 'missing answer'
    if (abs(result%value-expected) > 1e-8_real64 .or. result%unit /= unit) error stop 'conversion'
    associate (s => result%source)
      if (s%line /= row) error stop 'wrong row'
      if (lines(row)(s%first:s%last) /= span .or. s%last-s%first+1 /= len(span)) error stop 'citation'
    end associate
  end subroutine

  subroutine deferred()
    if (allocated(result%value) .or. result%unit /= '' .or. result%source%line /= 0 .or. &
      result%source%decimal /= '' .or. result%source%unit /= '') error stop 'unjustified answer'
  end subroutine
end program
