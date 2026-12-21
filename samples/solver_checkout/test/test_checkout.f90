!> Offline checks for the toy solver, its fault labels, the deterministic
!> report and the optional question route.
program test_checkout
  use, intrinsic :: iso_fortran_env, only: real64
  use fortransformer, only: ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  use sc_solver, only: sc_config_t, sc_fault_t, sc_run_t, sc_start, sc_advance, sc_errors, sc_truth, &
    sc_same_bits, sc_config_ok, SC_COMPLETE, SC_HEALTHY, SC_STAGNATING, SC_INVALID, SC_AMBIGUOUS
  use sc_diagnose, only: sc_evidence_t, sc_status, sc_check, sc_check_all, sc_classify, sc_report, &
    SC_STALL, SC_DECLINE, SC_CHECK_NAMELIST, SC_CHECK_HISTORY, SC_CHECK_STATE
  use sc_cases, only: sc_case_t, sc_case_list, sc_run_case, sc_tune, SC_N_CASES
  use sc_question, only: sc_ask_opts_t, sc_answer_t, sc_ask, sc_prompt
  implicit none
  character(*), parameter :: MODEL = "test_checkout_fixture.gguf"
  integer :: stop_at = huge(1), polls = 0

  call test_order()
  call test_cases()
  call test_report()
  call test_question()
  print "(a)", "test_checkout: all checks passed"

contains

  subroutine need(ok, what)
    logical, intent(in) :: ok
    character(*), intent(in) :: what
    if (.not. ok) error stop "test_checkout: " // what
  end subroutine need

  subroutine test_order()
    type(sc_run_t) :: run
    type(sc_config_t) :: cfg
    real(real64) :: e(3), order(2), ratio
    integer :: k, label
    do k = 1, 3
      cfg = sc_config_t(n=8 * 2**k, steps=2 * 2**k, dt=1.0_real64 / (8 * 2**k), &
                        max_iter=5000, tol=1.0e-11_real64)
      call sc_start(cfg, sc_fault_t(), run)
      call sc_advance(run, sc_fault_t(), cfg%steps)
      call need(run%status == SC_COMPLETE, "manufactured run did not finish")
      call sc_errors(run, e(k), ratio)
      call sc_truth(run, sc_fault_t(), label, ratio)
      call need(label == SC_HEALTHY, "manufactured run is not healthy")
    end do
    order = log(e(1:2) / e(2:3)) / log(2.0_real64)
    print "(a,2f7.3)", "observed order", order
    call need(all(abs(order - 2) < 0.1_real64), "observed order is not near 2")
    cfg = sc_config_t(n=100000)
    call need(.not. sc_config_ok(cfg), "oversize grid accepted")
  end subroutine test_order

  subroutine test_cases()
    type(sc_case_t) :: c(SC_N_CASES)
    type(sc_run_t) :: run
    type(sc_evidence_t) :: ev
    integer :: i, truth, guess, hits, right(2), seen(4)
    real(real64) :: l2, stall, lowest, highest
    integer, parameter :: expected(SC_N_CASES) = [ &
      SC_HEALTHY, SC_HEALTHY, SC_STAGNATING, SC_STAGNATING, SC_INVALID, SC_INVALID, &
      SC_AMBIGUOUS, SC_AMBIGUOUS, SC_AMBIGUOUS, &
      SC_HEALTHY, SC_STAGNATING, SC_STAGNATING, SC_INVALID, SC_INVALID, &
      SC_AMBIGUOUS, SC_AMBIGUOUS, SC_AMBIGUOUS, SC_AMBIGUOUS]
    call sc_tune(stall, hits, lowest, highest)
    call need(abs(stall - SC_STALL) < 1.0e-12_real64, "SC_STALL is not the tuned value")
    c = sc_case_list()
    right = 0
    seen = 0
    do i = 1, SC_N_CASES
      call sc_run_case(c(i), run, ev, truth, l2)
      call need(truth == expected(i), "fixture truth changed: " // trim(c(i)%name))
      guess = sc_classify(ev, SC_STALL)
      if (guess == truth) right(merge(2, 1, c(i)%held_out)) = right(merge(2, 1, c(i)%held_out)) + 1
      if (c(i)%held_out) seen(truth) = seen(truth) + 1
      ! The two known limits must stay visible, not be tuned away silently.
      if (c(i)%name == "coarse-grid") call need(guess == SC_AMBIGUOUS, "known false alarm changed")
      if (c(i)%name == "scaled-initial-state") call need(guess == SC_HEALTHY, "known blind spot changed")
    end do
    print "(a,i0,a,i0,a)", "tuning ", right(1), "/9, held out ", right(2), "/9"
    call need(hits == right(1), "tuning score mismatch")
    call need(all(seen > 0), "held-out set lacks a class")
    call need(right(2) == 8, "held-out result changed")
  end subroutine test_cases

  subroutine test_report()
    type(sc_case_t) :: c(SC_N_CASES)
    type(sc_run_t) :: run, saved
    type(sc_evidence_t) :: ev
    character(:), allocatable :: t, line
    integer :: i, truth, k, from
    real(real64) :: l2
    c = sc_case_list()
    do i = 1, SC_N_CASES
      call sc_run_case(c(i), run, ev, truth, l2)
      saved = run
      call sc_check_all(run, sc_config_t(), ev)
      t = sc_report(ev)
      call need(sc_same_bits(run, saved), "a read-only check changed the checkpoint")
      call need(ev%dropped == 0, "evidence overflow")
      call need(index(t, "OBSERVATION: ") > 0 .and. index(t, "CHECKS USED: ") > 0, "report lacks its parts")
      call need(index(t, "HYPOTHESIS, NOT VERIFIED: ") > 0, "hypothesis not marked")
      from = 1
      do
        k = index(t(from:), new_line("a"))
        if (k == 0) exit
        line = t(from:from + k - 2)
        from = from + k
        if (index(line, " = ") > 0) call need(index(line, "[source: ") > 0, "value without a source")
      end do
    end do
    ! One flipped bit must be visible to the comparison the proofs rely on.
    saved%u(3, 3) = nearest(saved%u(3, 3), 1.0_real64)
    call need(.not. sc_same_bits(run, saved), "bit comparison is blind")
    ev = sc_evidence_t()
    call sc_check(SC_DECLINE, run, sc_config_t(), ev)
    call need(ev%n == 0, "decline produced evidence")
    call sc_check(SC_CHECK_HISTORY, run, sc_config_t(), ev)
    call need(index(sc_report(ev), "CLASSIFICATION: none") > 0, "partial evidence was classified")
  end subroutine test_report

  logical function stopper(tokens_done)
    integer, intent(in) :: tokens_done
    polls = polls + 1
    stopper = tokens_done >= stop_at
  end function stopper

  !> The question route runs in the middle of a solve. Every outcome must leave
  !> the checkpoint identical, and the finished run identical to one that was
  !> never asked anything.
  subroutine test_question()
    type(sc_run_t) :: run, saved, plain
    type(sc_config_t) :: cfg
    type(sc_evidence_t) :: ev
    type(sc_ask_opts_t) :: opts
    type(sc_answer_t) :: answer, again
    type(ft_status_t) :: st
    character(:), allocatable :: p
    character(*), parameter :: Q = "Is the residual still falling?"
    integer :: i
    cfg = sc_config_t()
    call sc_start(cfg, sc_fault_t(), plain)
    call sc_advance(plain, sc_fault_t(), cfg%steps)
    call sc_start(cfg, sc_fault_t(), run)
    call sc_advance(run, sc_fault_t(), 4)
    saved = run
    call sc_status(run, ev)

    p = sc_prompt(ev, "a" // achar(27) // "[31mb" // achar(10) // "c")
    call need(index(p, achar(27)) == 0 .and. index(p, "?[31mb?c") > 0, "question not sanitized")
    call need(len(p) < 1024, "prompt is not bounded")

    call ft_gen_synthetic_qwen2_gguf(MODEL, 2, 32, 4, 2, 64, 2048, .true., st)
    call need(ft_is_ok(st), "fixture model")

    call sc_ask("", Q, ev, opts, answer)
    call unchanged(answer, run, saved, "no-model")
    call sc_ask("no_such_model.gguf", Q, ev, opts, answer)
    call unchanged(answer, run, saved, "model-error")
    call sc_ask(MODEL, repeat("x", 257), ev, opts, answer)
    call unchanged(answer, run, saved, "refused-question")
    opts%max_prompt_tokens = 8
    call sc_ask(MODEL, Q, ev, opts, answer)
    call unchanged(answer, run, saved, "refused-token-budget")
    opts = sc_ask_opts_t(max_seconds=0.0_real64)
    call sc_ask(MODEL, Q, ev, opts, answer)
    call unchanged(answer, run, saved, "time-budget")

    opts = sc_ask_opts_t()
    stop_at = 64
    call sc_ask(MODEL, Q, ev, opts, answer, stopper)
    call unchanged(answer, run, saved, "interrupted")
    call need(answer%tokens_done >= 64 .and. answer%tokens_done < answer%prompt_tokens, &
              "interrupt did not land inside the prompt")

    ! The untrained fixture must not pass the full-vocabulary gate.
    call sc_ask(MODEL, Q, ev, opts, answer)
    call need(index(answer%reason, "declined-") == 1, "untrained model passed the gate: " // answer%reason)
    call unchanged(answer, run, saved, trim(answer%reason))
    print "(a,a,a,es10.3)", "fixture gate: ", trim(answer%reason), ", menu mass", answer%menu_mass

    ! Menu-only scoring exercises dispatch. The choice itself means nothing.
    opts%menu_only = .true.
    call sc_ask(MODEL, Q, ev, opts, answer)
    call sc_ask(MODEL, Q, ev, opts, again)
    call need(answer%check == again%check .and. answer%reason == again%reason, "choice is not repeatable")
    call need(answer%check >= SC_CHECK_NAMELIST .and. answer%check <= SC_DECLINE, "choice outside the menu")
    call need(answer%reason == "selected" .or. answer%reason == "declined-by-choice", &
              "menu-only result: " // answer%reason)
    print "(a,i0,a,a)", "fixture menu-only choice ", answer%check, " ", trim(answer%reason)
    call remove(MODEL)

    ! Dispatch every number a caller could pass, valid or not.
    do i = -1, 6
      call sc_check(i, run, cfg, ev)
      call need(sc_same_bits(run, saved), "dispatch changed the checkpoint")
    end do
    call need(all(ev%ran([SC_CHECK_NAMELIST, SC_CHECK_HISTORY, SC_CHECK_STATE])), "dispatch missed a check")

    call sc_advance(run, sc_fault_t(), cfg%steps)
    call need(sc_same_bits(run, plain), "the finished run differs from an undisturbed run")
  end subroutine test_question

  subroutine unchanged(answer, run, saved, reason)
    type(sc_answer_t), intent(in) :: answer
    type(sc_run_t), intent(in) :: run, saved
    character(*), intent(in) :: reason
    call need(answer%reason == reason, "expected " // reason // ", got " // trim(answer%reason) // &
              " " // trim(answer%detail))
    call need(answer%check == SC_DECLINE, reason // " still named a check")
    call need(sc_same_bits(run, saved), reason // " changed the checkpoint")
  end subroutine unchanged

  subroutine remove(path)
    character(*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine remove

end program test_checkout
