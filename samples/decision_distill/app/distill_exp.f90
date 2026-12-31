!> CLI driver for the bounded soft-target decision distillation and continual
!> retention experiment (Issue #183).
program distill_exp
  use, intrinsic :: iso_fortran_env, only: error_unit, output_unit
  use fortransformer, only: ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  use dd_experiment, only: dd_exp_report_t, dd_run_frozen_experiment, &
                           dd_run_gguf_experiment, dd_print_report_table, &
                           dd_print_report_json
  implicit none

  type(dd_exp_report_t) :: report
  type(ft_status_t) :: st
  character(len=:), allocatable :: arg, model_path
  character(len=*), parameter :: FIXTURE_PATH = "dd_tmp_fixture.gguf"
  integer :: n_args, i, alen, rc, u
  logical :: use_json, use_fixture, use_model, exists

  use_json = .false.
  use_fixture = .false.
  use_model = .false.
  model_path = ""

  n_args = command_argument_count()
  i = 1
  do while (i <= n_args)
    call get_command_argument(i, length=alen)
    allocate(character(len=max(1, alen)) :: arg)
    call get_command_argument(i, arg, status=rc)
    if (rc /= 0) error stop "failed to read argument"

    select case (trim(arg))
    case ("--help", "-h")
      write(output_unit, '(a)') "usage: distill_exp [--benchmark] [--json] [--fixture-model | --model PATH]"
      stop 0
    case ("--benchmark")
      ! Default mode.
    case ("--json")
      use_json = .true.
    case ("--fixture-model")
      use_fixture = .true.
    case ("--model")
      if (i >= n_args) error stop "--model requires a GGUF path"
      i = i + 1
      deallocate(arg)
      call get_command_argument(i, length=alen)
      if (alen < 1 .or. alen > 4096) error stop "invalid --model path length"
      allocate(character(len=alen) :: model_path)
      call get_command_argument(i, model_path, status=rc)
      if (rc /= 0) error stop "failed to read --model path"
      use_model = .true.
      allocate(character(len=1) :: arg)
    case default
      write(error_unit, '(a,a)') "unknown argument: ", trim(arg)
      error stop "invalid command-line argument"
    end select
    deallocate(arg)
    i = i + 1
  end do

  if (use_fixture .and. use_model) error stop "cannot combine --fixture-model and --model"

  if (use_fixture) then
    inquire(file=FIXTURE_PATH, exist=exists)
    if (exists) then
      open(newunit=u, file=FIXTURE_PATH, status="old", iostat=rc)
      if (rc == 0) close(u, status="delete", iostat=rc)
    end if
    call ft_gen_synthetic_qwen2_gguf(FIXTURE_PATH, 2, 32, 4, 2, 64, 512, .true., st)
    if (.not. ft_is_ok(st)) error stop st%message
    call dd_run_gguf_experiment(FIXTURE_PATH, .true., report, st)
    open(newunit=u, file=FIXTURE_PATH, status="old", iostat=rc)
    if (rc == 0) close(u, status="delete", iostat=rc)
    if (.not. ft_is_ok(st)) error stop st%message
  else if (use_model) then
    call dd_run_gguf_experiment(model_path, .false., report, st)
    if (.not. ft_is_ok(st)) error stop st%message
  else
    call dd_run_frozen_experiment(report, st)
    if (.not. ft_is_ok(st)) error stop st%message
  end if

  if (.not. report%base_unchanged) error stop "base digest changed unexpectedly"
  if (.not. report%grad_check%passed) error stop "finite-difference gradient check failed"
  if (.not. report%rollback_verified) error stop "snapshot rollback verification failed"
  if (.not. report%reproducible) error stop "reproducibility check failed"

  if (use_json) then
    call dd_print_report_json(report)
  else
    call dd_print_report_table(report)
  end if
end program distill_exp
