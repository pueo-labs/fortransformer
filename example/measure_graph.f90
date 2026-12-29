! Count complete source statements and cumulative graph size for an ordered file list.
program measure_graph
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortransformer, only: ft_kg_t, ft_kg_init, ft_kg_free, ft_kg_index_fortran_file, &
                            ft_status_t, ft_is_ok, int64, real64
  implicit none
  type(ft_kg_t) :: kg
  type(ft_status_t) :: st
  character(:), allocatable :: path
  integer :: i, n, ios, n_files, k, n_calls, n_unres, n_imp
  integer(int64) :: statements, total_stmts
  real(real64) :: t0, t1, t_start
  logical :: do_imports, do_calls

  if (command_argument_count() == 0) then
    write (error_unit, '(a)') "Usage: measure_graph [--imports] [--calls] source.f90 [more.f90 ...]"
    stop 1
  end if
  do_imports = .false.
  do_calls = .false.
  n_files = 0
  total_stmts = 0_int64
  call ft_kg_init(kg)
  call cpu_time(t_start)
  print '(a)', "file statements nodes edges cpu_seconds"
  do i = 1, command_argument_count()
    call get_command_argument(i, length=n, status=ios)
    if (ios /= 0 .or. n < 1) stop 1
    allocate (character(n) :: path)
    call get_command_argument(i, value=path, status=ios)
    if (ios /= 0) stop 1
    if (path == "--imports") then
      do_imports = .true.
      deallocate (path)
      cycle
    else if (path == "--calls") then
      do_calls = .true.
      deallocate (path)
      cycle
    end if
    n_files = n_files + 1
    call cpu_time(t0)
    call ft_kg_index_fortran_file(kg, path, st, statements, imports=do_imports, calls=do_calls)
    call cpu_time(t1)
    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,i0,a,i0)') "Index failed at file ", n_files, ", status ", st%code
      stop 1
    end if
    total_stmts = total_stmts + statements
    print '(4(i0,1x),f12.6)', n_files, statements, kg%n_nodes, kg%n_edges, t1 - t0
    deallocate (path)
  end do
  n_calls = 0; n_unres = 0; n_imp = 0
  do k = 1, kg%n_edges
    if (kg%edges(k)%predicate == "calls") n_calls = n_calls + 1
    if (kg%edges(k)%predicate == "calls_unresolved") n_unres = n_unres + 1
    if (kg%edges(k)%predicate == "imports") n_imp = n_imp + 1
  end do
  call cpu_time(t1)
  print '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,f9.4)', &
    "SUMMARY files=", n_files, " statements=", total_stmts, " nodes=", kg%n_nodes, &
    " edges=", kg%n_edges, " imports=", n_imp, " calls=", n_calls, &
    " calls_unresolved=", n_unres, " total_cpu_s=", t1 - t_start
  call ft_kg_free(kg)
end program measure_graph
