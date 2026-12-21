!> Command line for the offline solver checkout desk.
program solver_checkout
  use, intrinsic :: iso_fortran_env, only: real64
  use fortransformer, only: ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  use sc_text, only: sc_itoa, sc_real, sc_read_text, sc_clean
  use sc_solver, only: sc_config_t, sc_fault_t, sc_run_t, sc_config_ok, sc_start, sc_advance, &
                       sc_errors, sc_same_bits, SC_LABEL
  use sc_diagnose, only: sc_evidence_t, sc_status, sc_check, sc_check_all, sc_classify, sc_report, &
                         SC_CHECK_NAME, SC_STALL
  use sc_cases, only: sc_case_t, sc_case_list, sc_run_case, sc_tune, SC_N_CASES
  use sc_question, only: sc_ask_opts_t, sc_answer_t, sc_ask, sc_prompt
  use sc_compare, only: sc_pair_t, sc_limits_t, sc_pair_add, sc_pair_ranks, sc_pair_id, &
                        sc_load_manifest, sc_compare_runs
  implicit none
  character(*), parameter :: FIXTURE = "solver_checkout_fixture.gguf"
  character(:), allocatable :: mode, option, value, case_name, nml_path, good_path, question, model_path, report
  character(80) :: reason
  type(sc_pair_t) :: pair
  integer :: i, n, ios
  logical :: synthetic

  mode = "demo"
  case_name = ""
  nml_path = ""
  good_path = ""
  question = ""
  model_path = ""
  synthetic = .false.
  i = 1
  do while (i <= command_argument_count())
    option = argument(i)
    select case (option)
    case ("--help", "-h")
      call usage()
      stop
    case ("--demo")
      mode = "demo"
    case ("--case")
      mode = "run"
      case_name = next_value()
    case ("--namelist")
      mode = "run"
      nml_path = next_value()
    case ("--known-good")
      good_path = next_value()
    case ("--ask")
      question = next_value()
      if (mode == "demo") mode = "run"
    case ("--model")
      model_path = next_value()
    case ("--fixture-model")
      synthetic = .true.
    case ("--compare")
      if (mode == "pair") error stop "use --compare alone, or list files with --a and --b"
      mode = "pair"
      value = next_value()
      call sc_load_manifest(value, pair, reason)
      if (len_trim(reason) > 0) error stop "solver_checkout: " // trim(reason)
    case ("--a", "--b")
      n = merge(1, 2, option == "--a")
      mode = "pair"
      value = next_value()
      call sc_pair_add(pair, n, value, reason)
      if (len_trim(reason) > 0) error stop "solver_checkout: file refused: " // trim(reason)
    case ("--ranks-a", "--ranks-b")
      n = merge(1, 2, option == "--ranks-a")
      value = next_value()
      call set_ranks()
    case ("--id-a", "--id-b")
      n = merge(1, 2, option == "--id-a")
      value = next_value()
      call sc_pair_id(pair, n, value)
    case default
      error stop "solver_checkout: unknown option, try --help"
    end select
    i = i + 1
  end do

  select case (mode)
  case ("pair")
    call sc_compare_runs(pair, sc_limits_t(), report)
    call show(report)
  case ("run")
    call one_run()
  case default
    call demo()
  end select

contains

  function argument(k) result(s)
    integer, intent(in) :: k
    character(:), allocatable :: s
    integer :: length
    call get_command_argument(k, length=length)
    allocate (character(length) :: s)
    call get_command_argument(k, s)
  end function argument

  function next_value() result(s)
    character(:), allocatable :: s
    if (i >= command_argument_count()) error stop "solver_checkout: option needs a value"
    i = i + 1
    s = argument(i)
  end function next_value

  subroutine set_ranks()
    integer :: ranks
    ranks = 0
    if (len(value) > 0 .and. len(value) < 7 .and. verify(value, "0123456789") == 0) &
      read (value, *, iostat=ios) ranks
    call sc_pair_ranks(pair, n, ranks, reason)
    if (len_trim(reason) > 0) error stop "solver_checkout: rank count must be 1 to 100000"
  end subroutine set_ranks

  subroutine show(text)
    character(*), intent(in) :: text
    write (*, "(a)", advance="no") text
  end subroutine show

  subroutine demo()
    type(sc_case_t) :: c(SC_N_CASES)
    type(sc_config_t) :: cfg
    type(sc_run_t) :: run
    type(sc_evidence_t) :: ev
    integer :: k, truth, guess, hits, right(2), total(2), half
    real(real64) :: l2, before, ratio, stall, lowest, highest

    print "(a)", "ORDER OF ACCURACY against the manufactured solution (dt = h, t = 0.25)"
    before = 0
    do k = 4, 6
      cfg = sc_config_t(n=2**k, steps=2**k / 4, dt=0.5_real64**k, max_iter=5000, tol=1.0e-11_real64)
      call sc_start(cfg, sc_fault_t(), run)
      call sc_advance(run, sc_fault_t(), cfg%steps)
      call sc_errors(run, l2, ratio)
      if (k == 4) then
        print "(a)", "  n=16  L2 error " // sc_real(l2)
      else
        print "(a,f6.3)", "  n=" // sc_itoa(2**k) // "  L2 error " // sc_real(l2) // "  order", &
          log(before / l2) / log(2.0_real64)
      end if
      before = l2
    end do

    call sc_tune(stall, hits, lowest, highest)
    print "(a,f5.2,a,f5.2,a,f5.2,a,i0,a)", "STALL THRESHOLD from tuning cases only:", stall, &
      " (best range", lowest, " to", highest, ", ", hits, "/9)"
    c = sc_case_list()
    right = 0
    total = 0
    do half = 1, 2
      print "(a)", trim(merge("TUNING CASES  ", "HELD-OUT CASES", half == 1))
      do k = 1, SC_N_CASES
        if (c(k)%held_out .neqv. half == 2) cycle
        call sc_run_case(c(k), run, ev, truth, l2)
        guess = sc_classify(ev, SC_STALL)
        total(half) = total(half) + 1
        if (guess == truth) right(half) = right(half) + 1
        print "(2x,5a)", c(k)%name, " truth=", SC_LABEL(truth), " report=", &
          SC_LABEL(guess) // merge("     ", " MISS", guess == truth)
      end do
      print "(2x,a,i0,a,i0)", "correct ", right(half), "/", total(half)
    end do
    print "(a)", "Truth uses the known solution and host residuals. No model is involved."
    print "(a)", "SAMPLE REPORT: tiny-relaxation"
    call sc_run_case(c(3), run, ev, truth, l2)
    call show(sc_report(ev))
  end subroutine demo

  subroutine one_run()
    type(sc_case_t) :: c(SC_N_CASES), chosen
    type(sc_config_t) :: good
    type(sc_run_t) :: run, saved
    type(sc_evidence_t) :: ev
    integer :: k
    good = sc_config_t()
    if (len(good_path) > 0) call read_config(good_path, good)
    if (len(nml_path) > 0) then
      if (len(case_name) > 0) error stop "solver_checkout: use --case or --namelist, not both"
      call read_config(nml_path, chosen%cfg)
      chosen%name = "namelist"
    else
      if (len(case_name) == 0) case_name = "tiny-relaxation"
      c = sc_case_list()
      do k = 1, SC_N_CASES
        if (c(k)%name == case_name) chosen = c(k)
      end do
      if (len_trim(chosen%name) == 0) error stop "solver_checkout: unknown case, see --demo for names"
    end if
    call sc_start(chosen%cfg, chosen%fault, run)
    call sc_advance(run, chosen%fault, chosen%cfg%steps)
    saved = run
    print "(a)", "SOLVER CHECKOUT: " // trim(chosen%name)
    call sc_check_all(run, good, ev)
    call show(sc_report(ev))
    if (len(question) > 0) call ask(run, good)
    print "(a,l1)", "CHECKPOINT UNCHANGED, bit for bit: ", sc_same_bits(run, saved)
  end subroutine one_run

  subroutine ask(run, good)
    type(sc_run_t), intent(in) :: run
    type(sc_config_t), intent(in) :: good
    type(sc_evidence_t) :: ev
    type(sc_ask_opts_t) :: opts
    type(sc_answer_t) :: answer
    type(ft_status_t) :: st
    logical :: found
    call sc_status(run, ev)
    if (synthetic) then
      if (len(model_path) > 0) error stop "solver_checkout: use --model or --fixture-model, not both"
      inquire (file=FIXTURE, exist=found)
      if (found) error stop "solver_checkout: " // FIXTURE // " already exists"
      call ft_gen_synthetic_qwen2_gguf(FIXTURE, 2, 32, 4, 2, 64, 2048, .true., st)
      if (.not. ft_is_ok(st)) error stop "solver_checkout: cannot write the fixture model"
      model_path = FIXTURE
      opts%menu_only = .true.
      print "(a)", "SYNTHETIC MODEL: untrained weights. This shows plumbing, not diagnostic skill."
    end if
    print "(a)", "MODEL INPUT (facts and question only)"
    print "(a)", sc_prompt(ev, question)
    call sc_ask(model_path, question, ev, opts, answer)
    if (synthetic) call remove(FIXTURE)
    print "(a)", "MODEL RESULT: " // trim(answer%reason) // " " // trim(answer%detail)
    print "(a)", "  prompt bytes " // sc_itoa(answer%prompt_bytes) // ", tokens " // &
      sc_itoa(answer%prompt_tokens) // ", menu mass " // sc_real(answer%menu_mass) // &
      ", confidence " // sc_real(answer%confidence)
    print "(a)", "  load seconds " // sc_real(answer%load_seconds) // ", prompt seconds " // &
      sc_real(answer%prefill_seconds)
    print "(a)", "CHECK RUN BY HOST: " // trim(SC_CHECK_NAME(answer%check))
    if (answer%reason /= "selected") then
      print "(a)", "The deterministic report above stands on its own."
      return
    end if
    call sc_check(answer%check, run, good, ev)
    call show(sc_report(ev))
  end subroutine ask

  subroutine read_config(path, cfg)
    character(*), intent(in) :: path
    type(sc_config_t), intent(inout) :: cfg
    character(:), allocatable :: text
    character(80) :: why
    integer :: n, steps, max_iter, u, ios
    real(real64) :: dt, alpha, theta, omega, tol
    namelist /solver/ n, steps, max_iter, dt, alpha, theta, omega, tol
    call sc_read_text(path, 65536, text, why)
    if (len_trim(why) > 0) error stop "solver_checkout: namelist is " // trim(why)
    n = cfg%n
    steps = cfg%steps
    max_iter = cfg%max_iter
    dt = cfg%dt
    alpha = cfg%alpha
    theta = cfg%theta
    omega = cfg%omega
    tol = cfg%tol
    open (newunit=u, file=path, status="old", action="read", iostat=ios)
    if (ios /= 0) error stop "solver_checkout: cannot open namelist"
    read (u, nml=solver, iostat=ios, iomsg=why)
    close (u)
    if (ios /= 0) error stop "solver_checkout: bad &solver group: " // trim(sc_clean(why))
    cfg = sc_config_t(n, steps, max_iter, dt, alpha, theta, omega, tol)
    if (.not. sc_config_ok(cfg)) error stop "solver_checkout: a &solver value is out of range"
  end subroutine read_config

  subroutine remove(path)
    character(*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine remove

  subroutine usage()
    print "(a)", "solver_checkout --demo"
    print "(a)", "solver_checkout --case NAME | --namelist FILE [--known-good FILE]"
    print "(a)", "                [--ask QUESTION [--model FILE.gguf | --fixture-model]]"
    print "(a)", "solver_checkout --compare MANIFEST"
    print "(a)", "solver_checkout --a FILE ... --b FILE ... [--ranks-a N] [--ranks-b N]"
    print "(a)", "                [--id-a TEXT] [--id-b TEXT]"
  end subroutine usage

end program solver_checkout
