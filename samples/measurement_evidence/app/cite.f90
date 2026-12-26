program cite
  use measurement_reader
  implicit none
  character(96), parameter :: note(2) = [character(96) :: &
    'Bench A length at 09:35 measured 23.7 mm', 'Bench B length at 09:35 measured 2.37 m']
  type(observation), allocatable :: choices(:)
  type(answer) :: result
  integer :: i

  call enumerate(note, choices)
  if (.not. allocated(choices)) error stop 'invalid fixture'
  print '(a)', '0 defer'
  do i = 1, size(choices)
    print '(i0,1x,a)', i, trim(note(i))
  end do
  call measure(note, 'B', 'length', '09:35', 'mm', result, selected=2)
  if (.not. allocated(result%value)) error stop 'expected a citation'
  associate (s => result%source)
    print '(a,i0,a,i0,a,i0,1x,a,a,f0.2,1x,a)', 'Line ', s%line, ' bytes ', s%first, '-', s%last, &
      note(s%line)(s%first:s%last), ' = ', result%value, trim(result%unit)
  end associate
end program
