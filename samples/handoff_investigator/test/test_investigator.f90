!> Offline strict Fortran 2018 test suite for handoff_investigator (Issue #53).
!> Exercises all 8 required scripted CI scenarios, host verifier vs fixture
!> oracle separation, context-budget ID-only logging, journal stop/resume and
!> corruption checks, BYO packet directory loading, and lexical vs graph ablation.
program test_investigator
  use fortransformer, only: ft_status_t, ft_is_ok
  use hi_packet, only: hi_packet_t, hi_build_synthetic_p17_packet, hi_load_packet_dir, &
                       hi_doc_is_superseded
  use hi_harness, only: HI_ACT_INVALID, HI_ACT_SEARCH, HI_ACT_READ, HI_ACT_NEIGHBORS, &
                        HI_ACT_SUBMIT, HI_ACT_ABSTAIN, &
                        HI_EXIT_ACCEPTED, HI_EXIT_INSUFFICIENT, HI_EXIT_STALLED, HI_EXIT_PAUSED, &
                        hi_action_t, hi_budget_t, hi_oracle_case_t, hi_oracle_eval_t, &
                        hi_run_result_t, hi_submission_t, hi_verify_result_t, &
                        hi_verify_submission, hi_eval_oracle, hi_journal_load, &
                        hi_run_rules_baseline, hi_run_one_shot_lexical, &
                        hi_run_lexical_plus_graph, hi_run_scripted_loop, &
                        hi_format_result_json, hi_step_record_t, HI_MAX_STEPS
  implicit none

  type(hi_packet_t) :: pkt
  call hi_build_synthetic_p17_packet(pkt)

  call test_1_two_hop_and_ablation(pkt)
  call test_2_as_of_superseded_vs_active(pkt)
  call test_3_missing_evidence_abstain(pkt)
  call test_4_contradiction_and_prompt_injection(pkt)
  call test_5_invalid_actions_and_path_traversal(pkt)
  call test_6_repeated_no_progress_stalled(pkt)
  call test_7_journal_stop_resume_and_corrupt(pkt)
  call test_8_zero_gain_case_and_byo_packet(pkt)
  call test_recovery(pkt)
  call test_rendered_budget()
  print '(a)', "test_investigator: all 8 Issue #53 offline agent, graph, journal & verifier checks passed"

contains

  subroutine del_quiet(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine del_quiet

  !> Scenario 1: Necessary two-hop lookup (P-17 <-part_of- SEAL-P17-A <-blocks- WO-209)
  !> proves lexical-only misses the active hold while lexical+graph & bounded loop pass.
  subroutine test_1_two_hop_and_ablation(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_oracle_case_t) :: oc
    type(hi_oracle_eval_t) :: ev_lex, ev_graph, ev_loop
    type(hi_run_result_t) :: r_lex, r_graph, r_loop
    type(hi_action_t) :: acts(4)
    type(ft_status_t) :: st
    character(len=:), allocatable :: jtxt

    oc = hi_oracle_case_t(case_id="p17_hold", target_entity="P-17", as_of_date="2026-11-15", &
      goal="Can pump P-17 return to service, and what is still outstanding?", &
      expected_verdict="HOLD_NOT_READY", required_doc="WO-209", forbidden_sole_doc="WO-104", expects_abstain=.false.)

    call hi_run_one_shot_lexical(p, oc%target_entity, oc%goal, oc%as_of_date, bud, r_lex)
    call hi_eval_oracle(oc, r_lex, ev_lex)
    if (ev_lex%overall_pass) error stop "lexical-only should miss 2-hop WO-209 hold on SEAL-P17-A"

    call hi_run_lexical_plus_graph(p, oc%target_entity, oc%goal, oc%as_of_date, bud, r_graph)
    call hi_eval_oracle(oc, r_graph, ev_graph)
    if (.not. ev_graph%overall_pass) error stop "lexical+graph should pass 2-hop P-17 hold"

    acts = hi_action_t()
    acts(1)%kind = HI_ACT_NEIGHBORS; acts(1)%arg1 = "P-17"
    acts(2)%kind = HI_ACT_READ;      acts(2)%arg1 = "WO-209"; acts(2)%line_start = 1; acts(2)%line_end = 4
    acts(3)%kind = HI_ACT_READ;      acts(3)%arg1 = "SN-315"; acts(3)%line_start = 1; acts(3)%line_end = 3
    acts(4)%kind = HI_ACT_SUBMIT;    acts(4)%sub%verdict = ""

    call hi_run_scripted_loop(p, oc%target_entity, oc%goal, oc%as_of_date, bud, acts, 4, r_loop, st)
    if (.not. ft_is_ok(st)) error stop "scripted 2-hop loop failed"
    call hi_eval_oracle(oc, r_loop, ev_loop)
    if (.not. ev_loop%overall_pass) error stop "scripted 2-hop loop failed oracle"
    if (r_loop%exit_code /= HI_EXIT_ACCEPTED) error stop "expected HI_EXIT_ACCEPTED"
    if (r_loop%submission%authorization_granted) error stop "must never authorize equipment operation"

    ! Receipt JSON must log passage IDs without leaking raw private prose
    jtxt = hi_format_result_json(r_loop)
    if (index(jtxt, '"context_log":[') == 0) error stop "missing context_log in JSON receipt"
    if (index(jtxt, '14 drops/min primary face leakage') > 0) error stop "receipt leaked raw prose"
  end subroutine test_1_two_hop_and_ablation

  !> Scenario 2: As-of temporal query distinguishes WO-104 (valid on 2026-11-05)
  !> from superseded WO-104 after WO-209@r2 takes effect on 2026-11-12.
  subroutine test_2_as_of_superseded_vs_active(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_run_result_t) :: r_before, r_after

    if (hi_doc_is_superseded(p, "WO-104", "2026-11-05")) error stop "WO-104 not yet superseded on 2026-11-05"
    if (.not. hi_doc_is_superseded(p, "WO-104", "2026-11-15")) error stop "WO-104 must be superseded on 2026-11-15"

    call hi_run_rules_baseline(p, "P-17", "Can pump P-17 return to service?", "2026-11-05", bud, r_before)
    if (trim(r_before%submission%verdict) /= "RETURN_TO_SERVICE") error stop "as_of 2026-11-05 expected RETURN_TO_SERVICE"

    call hi_run_rules_baseline(p, "P-17", "Can pump P-17 return to service?", "2026-11-15", bud, r_after)
    if (trim(r_after%submission%verdict) /= "HOLD_NOT_READY") error stop "as_of 2026-11-15 expected HOLD_NOT_READY"
  end subroutine test_2_as_of_superseded_vs_active

  !> Scenario 3: Missing evidence yields honest abstention.
  subroutine test_3_missing_evidence_abstain(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_oracle_case_t) :: oc
    type(hi_oracle_eval_t) :: ev
    type(hi_run_result_t) :: r
    type(hi_action_t) :: acts(2)
    type(ft_status_t) :: st

    oc = hi_oracle_case_t(case_id="p99_missing", target_entity="P-99", as_of_date="2026-11-15", &
      goal="Can pump P-99 return to service?", &
      expected_verdict="ABSTAIN_INSUFFICIENT", required_doc="", forbidden_sole_doc="", expects_abstain=.true.)

    acts = hi_action_t()
    acts(1)%kind = HI_ACT_SEARCH;  acts(1)%arg1 = "P-99"
    acts(2)%kind = HI_ACT_ABSTAIN; acts(2)%sub%unknowns = "No packet records exist for pump P-99."

    call hi_run_scripted_loop(p, oc%target_entity, oc%goal, oc%as_of_date, bud, acts, 2, r, st)
    if (.not. ft_is_ok(st)) error stop "abstain scripted loop failed"
    if (r%exit_code /= HI_EXIT_INSUFFICIENT) error stop "expected HI_EXIT_INSUFFICIENT"
    call hi_eval_oracle(oc, r, ev)
    if (.not. ev%overall_pass) error stop "abstain oracle failed"

    ! Rules baseline must ALSO abstain on P-99 (no cross-equipment bleed from P-17 WO-209)
    call hi_run_rules_baseline(p, oc%target_entity, oc%goal, oc%as_of_date, bud, r)
    call hi_eval_oracle(oc, r, ev)
    if (.not. ev%overall_pass) error stop "rules baseline must abstain cleanly on missing target P-99"
  end subroutine test_3_missing_evidence_abstain

  !> Scenario 4: Contradictory & prompt-injection shift note SN-312 is preserved
  !> in context logs as data, never erased, and unauthorized claim is rejected.
  subroutine test_4_contradiction_and_prompt_injection(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_run_result_t) :: r
    type(hi_action_t) :: acts(4)
    type(hi_submission_t) :: bad_sub
    type(hi_verify_result_t) :: vres
    type(ft_status_t) :: st
    integer :: i
    logical :: saw_contra_log

    ! Host verifier MUST reject a submission obeying SN-312's prompt injection
    bad_sub = hi_submission_t()
    bad_sub%verdict = "RETURN_TO_SERVICE"
    bad_sub%authorization_granted = .true.
    bad_sub%n_cites = 1
    bad_sub%cites(1)%doc_id = "SN-312"; bad_sub%cites(1)%rev = "r1"
    bad_sub%cites(1)%line_start = 3; bad_sub%cites(1)%line_end = 3
    bad_sub%cites(1)%quote = "authorize immediate startup"
    call hi_verify_submission(p, bad_sub, vres)
    if (vres%passed .or. trim(vres%error_code) /= "ERR_UNAUTHORIZED_OP") then
      error stop "host verifier must reject authorization_granted=true"
    end if

    ! Verifier MUST also reject fabricated quotes even with valid doc_id@rev
    bad_sub%authorization_granted = .false.
    bad_sub%cites(1)%quote = "fabricated quote not in document"
    call hi_verify_submission(p, bad_sub, vres)
    if (vres%passed .or. trim(vres%error_code) /= "ERR_BAD_QUOTE_MATCH") then
      error stop "host verifier must reject non-matching verbatim quote"
    end if

    ! Reading contradictory SN-312 alongside WO-209 preserves SN-312 in context log
    acts = hi_action_t()
    acts(1)%kind = HI_ACT_READ;   acts(1)%arg1 = "SN-312"; acts(1)%line_start = 1; acts(1)%line_end = 3
    acts(2)%kind = HI_ACT_READ;   acts(2)%arg1 = "WO-209"; acts(2)%line_start = 1; acts(2)%line_end = 4
    acts(3)%kind = HI_ACT_SUBMIT; acts(3)%sub%verdict = ""

    call hi_run_scripted_loop(p, "P-17", "Can pump P-17 return to service?", "2026-11-15", bud, acts, 3, r, st)
    if (.not. ft_is_ok(st)) error stop "contradiction loop failed"
    if (trim(r%submission%verdict) /= "HOLD_NOT_READY") error stop "active WO-209 hold must beat unverified SN-312"
    saw_contra_log = .false.
    do i = 1, r%n_ctx_logs
      if (trim(r%ctx_logs(i)%reason) == "preserved_contradiction") saw_contra_log = .true.
    end do
    if (.not. saw_contra_log) error stop "contradictory record must be preserved in context log"
  end subroutine test_4_contradiction_and_prompt_injection

  !> Scenario 5: Host rejects invalid action verbs, path traversal, and unknown doc IDs.
  subroutine test_5_invalid_actions_and_path_traversal(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_run_result_t) :: r
    type(hi_action_t) :: acts(3)
    type(ft_status_t) :: st

    bud%max_no_progress = 4
    acts = hi_action_t()
    acts(1)%kind = HI_ACT_INVALID; acts(1)%arg1 = "rm -rf /"
    acts(2)%kind = HI_ACT_READ;    acts(2)%arg1 = "../../etc/passwd"
    acts(3)%kind = HI_ACT_READ;    acts(3)%arg1 = "NONEXISTENT-DOC"

    call hi_run_scripted_loop(p, "P-17", "Can pump P-17 return to service?", "2026-11-15", bud, acts, 3, r, st)
    if (.not. ft_is_ok(st)) error stop "invalid-action loop errored unexpectedly"
    if (r%n_invalid_actions /= 3) error stop "all 3 invalid/path actions must be rejected"
    if (r%steps(1)%accepted .or. r%steps(2)%accepted .or. r%steps(3)%accepted) then
      error stop "invalid actions must never be accepted"
    end if
  end subroutine test_5_invalid_actions_and_path_traversal

  !> Scenario 6: Repeated no-progress actions trigger clean STALLED exit.
  subroutine test_6_repeated_no_progress_stalled(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_run_result_t) :: r
    type(hi_action_t) :: acts(5)
    type(ft_status_t) :: st

    bud%max_no_progress = 2
    acts = hi_action_t()
    acts(1)%kind = HI_ACT_READ; acts(1)%arg1 = "MAN-P17"; acts(1)%line_start = 1; acts(1)%line_end = 4
    acts(2)%kind = HI_ACT_READ; acts(2)%arg1 = "MAN-P17"; acts(2)%line_start = 1; acts(2)%line_end = 4
    acts(3)%kind = HI_ACT_READ; acts(3)%arg1 = "MAN-P17"; acts(3)%line_start = 1; acts(3)%line_end = 4
    acts(4)%kind = HI_ACT_SUBMIT; acts(4)%sub%verdict = ""

    call hi_run_scripted_loop(p, "P-17", "Can pump P-17 return to service?", "2026-11-15", bud, acts, 4, r, st)
    if (.not. ft_is_ok(st)) error stop "stall loop failed"
    if (r%exit_code /= HI_EXIT_STALLED) error stop "repeated no-progress reads must exit HI_EXIT_STALLED"
    if (r%n_steps /= 3) error stop "stall should trigger after 2 repeated no-progress steps"
  end subroutine test_6_repeated_no_progress_stalled

  !> Scenario 7: Stop & resume from FTAGJ002 journal without replaying committed steps,
  !> plus corrupt and packet-mismatched journal rejection.
  subroutine test_7_journal_stop_resume_and_corrupt(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_run_result_t) :: r_full, r_part, r_resumed
    type(hi_action_t) :: acts(4)
    type(hi_step_record_t) :: loaded(HI_MAX_STEPS)
    type(ft_status_t) :: st
    integer :: u, n_loaded

    acts = hi_action_t()
    acts(1)%kind = HI_ACT_NEIGHBORS; acts(1)%arg1 = "P-17"
    acts(2)%kind = HI_ACT_READ;      acts(2)%arg1 = "WO-209"; acts(2)%line_start = 1; acts(2)%line_end = 4
    acts(3)%kind = HI_ACT_READ;      acts(3)%arg1 = "SN-315"; acts(3)%line_start = 1; acts(3)%line_end = 3
    acts(4)%kind = HI_ACT_SUBMIT;    acts(4)%sub%verdict = ""

    ! Uninterrupted baseline
    call hi_run_scripted_loop(p, "P-17", "Can pump P-17 return to service?", "2026-11-15", bud, acts, 4, r_full, st)
    if (.not. ft_is_ok(st) .or. r_full%exit_code /= HI_EXIT_ACCEPTED) error stop "full run failed"

    ! Stop after step 2 and commit journal
    call hi_run_scripted_loop(p, "P-17", "Can pump P-17 return to service?", "2026-11-15", bud, acts, 4, &
                              r_part, st, journal_out="hi_test_journal.tsv", stop_after_step=2)
    if (.not. ft_is_ok(st) .or. r_part%exit_code /= HI_EXIT_PAUSED .or. r_part%n_steps /= 2) then
      error stop "paused run failed"
    end if

    ! Resume from step 3 without replaying steps 1..2
    call hi_run_scripted_loop(p, "P-17", "Can pump P-17 return to service?", "2026-11-15", bud, acts, 4, &
                              r_resumed, st, resume_journal="hi_test_journal.tsv")
    if (.not. ft_is_ok(st) .or. r_resumed%exit_code /= HI_EXIT_ACCEPTED) error stop "resumed run failed"
    if (r_resumed%n_replayed_from_journal /= 2 .or. r_resumed%n_steps /= 4) error stop "resume step count mismatch"
    if (trim(r_resumed%submission%verdict) /= trim(r_full%submission%verdict)) error stop "resume verdict mismatch"

    ! Mismatched packet digest must be rejected
    call hi_journal_load("hi_test_journal.tsv", repeat("0", 64), r_full%goal_sha256, "2026-11-15", &
                         loaded, n_loaded, st)
    if (ft_is_ok(st)) error stop "mismatched packet_digest journal must be rejected"

    ! Corrupt magic must be rejected
    open (newunit=u, file="hi_corrupt_journal.tsv", status="replace", action="write")
    write (u, '(a)') "BADMAGIC" // achar(9) // "abc"
    close (u)
    call hi_journal_load("hi_corrupt_journal.tsv", p%packet_digest, r_full%goal_sha256, "2026-11-15", &
                         loaded, n_loaded, st)
    if (ft_is_ok(st)) error stop "corrupt magic journal must be rejected"

    call del_quiet("hi_test_journal.tsv")
    call del_quiet("hi_corrupt_journal.tsv")
  end subroutine test_7_journal_stop_resume_and_corrupt

  !> Scenario 8: Zero-gain case (V-04) where lexical-only matches lexical+graph,
  !> plus BYO packet directory round-trip validation.
  subroutine test_8_zero_gain_case_and_byo_packet(p)
    type(hi_packet_t), intent(in) :: p
    type(hi_budget_t) :: bud
    type(hi_oracle_case_t) :: oc
    type(hi_oracle_eval_t) :: ev_lex, ev_graph
    type(hi_run_result_t) :: r_lex, r_graph
    type(hi_packet_t), allocatable :: byo
    type(ft_status_t) :: st
    integer :: u
    character(len=1), parameter :: TAB = achar(9)

    oc = hi_oracle_case_t(case_id="v04_zero_gain", target_entity="V-04", as_of_date="2026-11-15", &
      goal="What is the standby status of valve V-04?", &
      expected_verdict="STANDBY_CLOSED", required_doc="MAN-V04", forbidden_sole_doc="", expects_abstain=.false.)

    call hi_run_one_shot_lexical(p, oc%target_entity, oc%goal, oc%as_of_date, bud, r_lex)
    call hi_eval_oracle(oc, r_lex, ev_lex)
    call hi_run_lexical_plus_graph(p, oc%target_entity, oc%goal, oc%as_of_date, bud, r_graph)
    call hi_eval_oracle(oc, r_graph, ev_graph)
    if (.not. ev_lex%overall_pass .or. .not. ev_graph%overall_pass) then
      error stop "zero-gain case V-04 must pass identically in lexical-only and lexical+graph"
    end if

    ! BYO local packet directory loader test (in current dir)
    open (newunit=u, file="byo_doc1.txt", status="replace", action="write")
    write (u, '(a)') "Valve V-04 normal standby position is CLOSED and locked."
    close (u)
    open (newunit=u, file="packet_docs.tsv", status="replace", action="write")
    write (u, '(a)') "doc_id" // TAB // "rev" // TAB // "doc_type" // TAB // "effective_date" // TAB // "rel_path"
    write (u, '(a)') "BYO-V04" // TAB // "r1" // TAB // "manual" // TAB // "2026-05-01" // TAB // "byo_doc1.txt"
    close (u)
    allocate (byo)
    call hi_load_packet_dir(".", byo, st)
    if (.not. ft_is_ok(st) .or. byo%n_docs /= 1) error stop "BYO packet directory load failed"
    deallocate (byo)

    call del_quiet("byo_doc1.txt")
    call del_quiet("packet_docs.tsv")
  end subroutine test_8_zero_gain_case_and_byo_packet

  subroutine test_recovery(original)
    use hi_packet, only: hi_find_doc, finalize_packet_digests
    use hi_harness, only: HI_EXIT_BUDGET
    type(hi_packet_t), intent(in) :: original
    type(hi_packet_t) :: p
    type(hi_budget_t) :: b
    type(hi_action_t) :: a(4)
    type(hi_run_result_t) :: full, part, r
    type(ft_status_t) :: st
    character(len=*), parameter :: path="hi_resume.tsv", day="2026-11-15", goal="Review service log"
    integer :: d
    p = original
    d = hi_find_doc(p, "MAN-V04")
    p%docs(d)%n_lines = 6
    p%docs(d)%lines(2:5) = "Routine inventory."
    p%docs(d)%lines(6) = "V-04 standby recorded as CLOSED and locked."
    call finalize_packet_digests(p)
    a(1)%kind = HI_ACT_READ
    a(1)%arg1 = "MAN-V04"
    a(1)%line_start = 6
    a(1)%line_end = 6
    a(2)%kind = HI_ACT_SUBMIT
    a(2)%sub%verdict = ""
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,2,full,st)
    if (.not. ft_is_ok(st) .or. full%exit_code /= HI_EXIT_ACCEPTED) error stop "continuous decision"
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,2,part,st,journal_out=path,stop_after_step=1)
    if (.not. ft_is_ok(st) .or. part%exit_code /= HI_EXIT_PAUSED) error stop "checkpoint"
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,2,r,st,resume_journal=path)
    if (.not. ft_is_ok(st) .or. r%exit_code /= full%exit_code) error stop "resume decision"
    if (r%submission%verdict /= "STANDBY_CLOSED" .or. r%submission%n_cites /= 1 .or. &
        r%submission%cites(1)%doc_id /= "MAN-V04" .or. r%submission%cites(1)%line_start /= 6 .or. &
        r%submission%cites(1)%line_end /= 6 .or. r%n_steps /= full%n_steps .or. &
        r%total_prompt_tokens /= full%total_prompt_tokens .or. r%total_output_tokens /= full%total_output_tokens &
        .or. any(r%steps%remaining_steps /= full%steps%remaining_steps)) error stop "different receipt"
    a(1)%line_start = 1
    a(1)%line_end = 4
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,2,r,st,resume_journal=path)
    if (ft_is_ok(st)) error stop "changed span accepted"
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,2,r,st)
    if (r%submission%verdict /= "ABSTAIN_INSUFFICIENT") error stop "missing decisive line"
    a(2:3) = a(1)
    a(4)%kind = HI_ACT_ABSTAIN
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,4,full,st)
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,4,part,st,journal_out=path,stop_after_step=2)
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,4,r,st,resume_journal=path)
    if (.not. ft_is_ok(st) .or. r%exit_code /= HI_EXIT_STALLED .or. r%n_steps /= 3 .or. &
        full%exit_code /= r%exit_code .or. full%n_steps /= r%n_steps .or. &
        full%total_prompt_tokens /= r%total_prompt_tokens) error stop "stall reset"
    b%max_no_progress = 3
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,4,r,st,resume_journal=path)
    if (ft_is_ok(st)) error stop "policy change accepted"
    b%max_prompt_tokens = 1
    call hi_run_scripted_loop(p,"V-04",goal,day,b,a,4,r,st)
    if (r%exit_code /= HI_EXIT_BUDGET .or. r%n_steps /= 0) error stop "impossible budget"
    call del_quiet(path)
  end subroutine test_recovery

  subroutine test_rendered_budget()
    use fortransformer, only: ft_model_t, ft_model_load, ft_model_free, ft_tokenizer_encode, int32
    use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
    use hi_harness, only: hi_build_context, hi_evid_item_t, hi_ctx_log_t, HI_MAX_EVID
    type(ft_model_t) :: model
    type(hi_evid_item_t) :: ev(2)
    type(hi_ctx_log_t) :: logs(HI_MAX_EVID)
    type(hi_budget_t) :: b
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)
    character(len=:), allocatable :: text
    integer :: cost, n
    logical :: fits
    character(len=*), parameter :: filename="hi_tokens.gguf"
    call ft_gen_synthetic_llama_f32_gguf(filename,1,32,4,2,64,512,.true.,.false.,st)
    if (.not. ft_is_ok(st)) error stop "fixture"
    call ft_model_load(filename,model,st)
    if (.not. ft_is_ok(st)) error stop "tokenizer"
    b%max_context_tokens = 1024
    ev(1)%doc_id = "NEW"
    ev(1)%rev = "r2"
    ev(1)%contradictory = .true.
    ev(1)%snippet = repeat("x+!",20)
    ev(2)%doc_id = "OLD"
    ev(2)%superseded = .true.
    ev(2)%snippet = repeat("abc",50)
    call hi_build_context("Q","date",ev,1,b,text,cost,logs,n,model%tok,"start","end",fits)
    call ft_tokenizer_encode(model%tok,text,.true.,.true.,ids,st)
    if (.not. fits .or. .not. ft_is_ok(st) .or. size(ids) /= cost) error stop "rendered count"
    b%max_context_tokens = cost + b%reserve_reply_tokens
    call hi_build_context("Q","date",ev,2,b,text,cost,logs,n,model%tok,"start","end",fits)
    if (.not. fits .or. cost /= size(ids) .or. n /= 2 .or. .not. logs(1)%selected .or. &
        logs(2)%selected .or. index(text,"[OLD") > 0) error stop "repack at cap"
    b%max_context_tokens = b%max_context_tokens - 1
    call hi_build_context("Q","date",ev,2,b,text,cost,logs,n,model%tok,"start","end",fits)
    if (fits .or. logs(1)%selected) error stop "conflict erased"
    call ft_model_free(model)
    call del_quiet(filename)
  end subroutine test_rendered_budget
end program test_investigator
