! Count complete source statements and cumulative graph size for an ordered file list.
program measure_graph
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortransformer, only: ft_kg_t, ft_kg_init, ft_kg_free, ft_kg_index_fortran_file, &
                            ft_status_t, ft_is_ok, int64, real64
  implicit none
  type(ft_kg_t) :: kg
  type(ft_status_t) :: st
  character(:), allocatable :: path
  integer :: i, n, ios
  integer(int64) :: statements
  real(real64) :: t0, t1

  if (command_argument_count() == 0) then
    write (error_unit, '(a)') "Usage: measure_graph source.f90 [more.f90 ...]"
    stop 1
  end if
  call ft_kg_init(kg)
  print '(a)', "file statements nodes edges cpu_seconds"
  do i = 1, command_argument_count()
    call get_command_argument(i, length=n, status=ios)
    if (ios /= 0 .or. n < 1) stop 1
    allocate (character(n) :: path)
    call get_command_argument(i, value=path, status=ios)
    if (ios /= 0) stop 1
    call cpu_time(t0)
    call ft_kg_index_fortran_file(kg, path, st, statements)
    call cpu_time(t1)
    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,i0,a,i0)') "Index failed at file ", i, ", status ", st%code
      stop 1
    end if
    print '(4(i0,1x),f12.6)', i, statements, kg%n_nodes, kg%n_edges, t1 - t0
    deallocate (path)
  end do
  call ft_kg_free(kg)
end program measure_graph
