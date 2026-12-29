program cite
  use fortransformer, only: ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  use measurement_reader, only: observation, answer, enumerate, measure
  use measurement_compare, only: MC_N_FAMILIES, MC_DEV_END, MC_EVAL_START, &
                                 mc_arm_stats_t, mc_verdict_t, &
                                 mc_run_comparison, mc_print_report
  implicit none
  character(*), parameter :: FIXTURE_GGUF = 'measurement_evidence_fixture.tmp.gguf'
  character(:), allocatable :: mode, opt, val, split_name, model_path
  logical :: synthetic, found
  integer :: i, fam_first, fam_last, limit_n, ios
  type(mc_arm_stats_t) :: rules_s, direct_s, pointer_s
  type(mc_verdict_t) :: verdict
  type(ft_status_t) :: st

  mode = 'demo'
  split_name = 'eval'
  model_path = ''
  synthetic = .false.
  limit_n = 0

  i = 1
  do while (i <= command_argument_count())
    opt = arg_at(i)
    select case (opt)
    case ('--help', '-h')
      call usage()
      stop
    case ('--demo')
      mode = 'demo'
    case ('--benchmark')
      mode = 'benchmark'
    case ('--split')
      val = next_arg(i)
      if (val /= 'dev' .and. val /= 'eval' .and. val /= 'all') &
        error stop 'cite: --split must be dev, eval, or all'
      split_name = val
    case ('--limit')
      val = next_arg(i)
      if (len(val) == 0 .or. verify(val, '0123456789') /= 0) &
        error stop 'cite: --limit must be a positive integer'
      read (val, *, iostat=ios) limit_n
      if (ios /= 0 .or. limit_n < 1) error stop 'cite: --limit must be >= 1'
    case ('--model')
      model_path = next_arg(i)
      mode = 'benchmark'
    case ('--fixture-model')
      synthetic = .true.
      mode = 'benchmark'
    case default
      error stop 'cite: unknown option, try --help'
    end select
    i = i + 1
  end do

  if (mode == 'demo') then
    call run_demo()
    stop
  end if

  if (synthetic .and. len(model_path) > 0) &
    error stop 'cite: use --model or --fixture-model, not both'

  select case (split_name)
  case ('dev')
    fam_first = 1
    fam_last = MC_DEV_END
  case ('eval')
    fam_first = MC_EVAL_START
    fam_last = MC_N_FAMILIES
  case default
    fam_first = 1
    fam_last = MC_N_FAMILIES
  end select
  if (limit_n > 0) fam_last = min(fam_last, fam_first + limit_n - 1)

  if (synthetic) then
    inquire (file=FIXTURE_GGUF, exist=found)
    if (found) error stop 'cite: temporary fixture file already exists'
    call ft_gen_synthetic_qwen2_gguf(FIXTURE_GGUF, 2, 32, 4, 2, 64, 512, .true., st)
    if (.not. ft_is_ok(st)) error stop 'cite: failed to generate synthetic fixture GGUF'
    model_path = FIXTURE_GGUF
  end if

  call mc_run_comparison(fam_first, fam_last, synthetic .or. len(model_path) > 0, &
                         model_path, rules_s, direct_s, pointer_s, verdict, st)
  if (synthetic) call wipe_file(FIXTURE_GGUF)
  if (.not. ft_is_ok(st)) then
    if (allocated(st%message)) error stop 'cite: ' // trim(st%message)
    error stop 'cite: comparison run failed'
  end if

  call mc_print_report(fam_first, fam_last, synthetic .or. len(model_path) > 0, &
                       synthetic, rules_s, direct_s, pointer_s, verdict)

contains

  subroutine run_demo()
    character(96), parameter :: note(2) = [character(96) :: &
      'Bench A length at 09:35 measured 23.7 mm', 'Bench B length at 09:35 measured 2.37 m']
    type(observation), allocatable :: choices(:)
    type(answer) :: result
    integer :: k

    call enumerate(note, choices)
    if (.not. allocated(choices)) error stop 'invalid fixture'
    print '(a)', '0 defer'
    do k = 1, size(choices)
      print '(i0,1x,a)', k, trim(note(k))
    end do
    call measure(note, 'B', 'length', '09:35', 'mm', result, selected=2)
    if (.not. allocated(result%value)) error stop 'expected a citation'
    associate (s => result%source)
      print '(a,i0,a,i0,a,i0,1x,a,a,f0.2,1x,a)', 'Line ', s%line, ' bytes ', s%first, '-', s%last, &
        note(s%line)(s%first:s%last), ' = ', result%value, trim(result%unit)
    end associate
  end subroutine run_demo

  subroutine usage()
    print '(a)', 'Usage: cite [--demo]'
    print '(a)', '       cite --benchmark [--split dev|eval|all] [--limit N] [--model PATH | --fixture-model]'
  end subroutine usage

  function arg_at(k) result(s)
    integer, intent(in) :: k
    character(:), allocatable :: s
    integer :: n
    call get_command_argument(k, length=n)
    allocate (character(n) :: s)
    call get_command_argument(k, s)
  end function arg_at

  function next_arg(k) result(s)
    integer, intent(inout) :: k
    character(:), allocatable :: s
    if (k >= command_argument_count()) error stop 'cite: option requires a value'
    k = k + 1
    s = arg_at(k)
  end function next_arg

  subroutine wipe_file(path)
    character(*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status='old', iostat=ios)
    if (ios == 0) close (u, status='delete')
  end subroutine wipe_file

end program cite
