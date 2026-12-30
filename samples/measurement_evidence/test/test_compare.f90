!> Verification and planted negative controls for measurement citation vs direct
!> schema generation (Issue #163).
program test_compare
  use, intrinsic :: iso_fortran_env, only: real64
  use fortransformer, only: ft_status_t, ft_is_ok, ft_schema_t, ft_schema_compile
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  use measurement_reader, only: observation, answer, enumerate, measure
  use measurement_compare
  implicit none

  character(*), parameter :: TMP_GGUF = 'test_compare_fixture.tmp.gguf'

  call test_frozen_120_families()
  call test_planted_negative_controls()
  call test_decision_gate_and_intervals()
  call test_matched_counts()
  call test_offline_fixture_three_arm_plumbing()

  print '(a)', 'measurement comparison tests and planted negative controls passed'

contains

  subroutine test_frozen_120_families()
    type(mc_case_t) :: cases(MC_CASES_PER_FAMILY)
    type(observation), allocatable :: obs(:)
    type(mc_arm_stats_t) :: rules_s, direct_s, pointer_s
    type(mc_verdict_t) :: v
    type(ft_status_t) :: st
    integer :: f, k, n_len, n_tmp

    n_len = 0
    n_tmp = 0
    do f = 1, MC_N_FAMILIES
      call mc_build_family(f, cases)
      if (trim(cases(1)%attribute) == 'length') n_len = n_len + 1
      if (trim(cases(1)%attribute) == 'temperature') n_tmp = n_tmp + 1
      do k = 1, MC_CASES_PER_FAMILY
        call enumerate(cases(k)%lines(1:cases(k)%n_lines), obs)
        if (.not. allocated(obs)) error stop 'frozen family note failed enumerate'
        if (size(obs) /= cases(k)%n_lines) error stop 'frozen family enumerate size mismatch'
        if (cases(k)%answerable) then
          if (cases(k)%expected_line < 1 .or. cases(k)%expected_line > cases(k)%n_lines) &
            error stop 'invalid expected_line'
          if (cases(k)%lines(cases(k)%expected_line)(cases(k)%expected_first:cases(k)%expected_last) /= &
              trim(cases(k)%expected_decimal) // ' ' // trim(cases(k)%expected_src_unit)) &
            error stop 'byte span does not match original decimal and unit'
        else
          if (cases(k)%expected_line /= 0) error stop 'unanswerable case must expect line 0'
        end if
      end do
    end do
    if (n_len /= 60 .or. n_tmp /= 60) error stop 'expected 60 length and 60 temperature families'

    ! Weight-free rules_only across all 120 frozen families (840 notes: 600 supported, 240 unsupported)
    call mc_run_comparison(1, MC_N_FAMILIES, .false., '', rules_s, direct_s, pointer_s, v, st)
    if (.not. ft_is_ok(st)) error stop 'weight-free 120-family run failed'
    if (rules_s%n_families /= 120) error stop 'wrong family count'
    if (rules_s%n_supported /= 600 .or. rules_s%n_unsupported /= 240) error stop 'wrong note split'
    if (rules_s%supported_correct /= 600) error stop 'rules_only missed a supported note'
    if (rules_s%accepted_wrong_total /= 0) error stop 'rules_only accepted a wrong measurement'
    if (rules_s%unsupported_abstained /= 240) error stop 'rules_only failed to abstain on unsupported note'
    if (rules_s%fam_full_coverage /= 120 .or. rules_s%fam_zero_errors /= 120 .or. &
        rules_s%fam_full_abstain /= 120) error stop 'family-level perfect counts expected for rules_only'
  end subroutine test_frozen_120_families

  subroutine test_planted_negative_controls()
    type(mc_case_t) :: cases(MC_CASES_PER_FAMILY), c_base, c_conf, c_miss
    type(answer) :: res
    type(ft_schema_t) :: schema
    type(ft_status_t) :: st
    character(MC_LINE_LEN) :: dup_note(2), bad_note(3)
    character(2) :: u
    real(real64) :: v
    integer :: outcome, line_id, bad_ids(4), j
    logical :: parsed_ok, accepted

    ! Verify MC_DIRECT_SCHEMA compiles cleanly in ft_schema
    call ft_schema_compile(MC_DIRECT_SCHEMA, schema, st)
    if (.not. ft_is_ok(st)) error stop 'MC_DIRECT_SCHEMA failed to compile'

    call mc_build_family(1, cases)
    c_base = cases(MC_VAR_BASE)
    c_conf = cases(MC_VAR_CONFLICT)
    c_miss = cases(MC_VAR_MISSING)

    ! NC1: Fabricated digits and rounding drift caught in direct_schema; impossible in id_pointer
    call mc_parse_direct_json('{"status": "ok", "line": 2, "value": 999.0, "unit": "mm"}', &
                              parsed_ok, accepted, line_id, v, u)
    if (.not. parsed_ok .or. .not. accepted) error stop 'NC1 parse failed'
    call mc_eval_direct_claim(c_base, parsed_ok, accepted, line_id, v, u, outcome)
    if (outcome /= MC_OUT_WRONG_VALUE) error stop 'NC1 failed to catch fabricated digits'

    call mc_parse_direct_json('{"status": "ok", "line": 2, "value": 155.02, "unit": "mm"}', &
                              parsed_ok, accepted, line_id, v, u)
    call mc_eval_direct_claim(c_base, parsed_ok, accepted, line_id, v, u, outcome)
    if (outcome /= MC_OUT_WRONG_VALUE) error stop 'NC1 failed to catch rounding drift'

    call mc_eval_pointer_claim(c_base, c_base%expected_line, res, outcome, use_selected=.true.)
    if (outcome /= MC_OUT_CORRECT .or. abs(res%value - 155.0_real64) > 1.0e-12_real64) &
      error stop 'NC1 pointer did not preserve exact Fortran digits'

    ! NC2: Right numeric value but WRONG source span MUST be counted wrong (Issue #163)
    call mc_parse_direct_json('{"status": "ok", "line": 1, "value": 155.0, "unit": "mm"}', &
                              parsed_ok, accepted, line_id, v, u)
    call mc_eval_direct_claim(c_base, parsed_ok, accepted, line_id, v, u, outcome)
    if (outcome /= MC_OUT_WRONG_SPAN_SAME_VAL) &
      error stop 'NC2 failed to flag coinciding number with wrong source span'
    ! Pointer arm pointing at row 1 (same number on wrong bench!) MUST fail closed (abstain, never wrong)
    call mc_eval_pointer_claim(c_base, 1, res, outcome, use_selected=.true.)
    if (outcome /= MC_OUT_ABSTAIN_MISS .or. allocated(res%value)) &
      error stop 'NC2 pointer accepted wrong bench with coinciding digits'

    ! NC3: Out-of-range, negative, dangling, and defer IDs fail closed
    bad_ids = [-5, 0, c_base%n_lines + 1, 99]
    do j = 1, size(bad_ids)
      call mc_eval_pointer_claim(c_base, bad_ids(j), res, outcome, use_selected=.true.)
      if (outcome /= MC_OUT_ABSTAIN_MISS .or. allocated(res%value)) &
        error stop 'NC3 pointer failed to reject dangling/defer ID'
    end do

    ! NC4: Unit mismatch caught in direct_schema and refused in measure
    call mc_parse_direct_json('{"status": "ok", "line": 2, "value": 155.0, "unit": "cm"}', &
                              parsed_ok, accepted, line_id, v, u)
    call mc_eval_direct_claim(c_base, parsed_ok, accepted, line_id, v, u, outcome)
    if (outcome /= MC_OUT_WRONG_UNIT) error stop 'NC4 failed to catch unit mismatch'

    call mc_parse_direct_json('{"status": "ok", "line": 2, "value": NaN, "unit": "mm"}', &
                              parsed_ok, accepted, line_id, v, u)
    if (parsed_ok) error stop 'NC4 parser accepted nonfinite NaN'

    ! NC5: Duplicate identical current readings & malformed sibling row reject whole note
    dup_note(1) = 'Bench B length at 09:35 measured 2.37 m'
    dup_note(2) = 'Bench B length at 09:35 measured 2.37 m'
    call measure(dup_note, 'B', 'length', '09:35', 'mm', res, selected=1)
    if (allocated(res%value)) error stop 'NC5 failed to refuse duplicate identical readings'

    bad_note(1) = c_base%lines(1)
    bad_note(2) = c_base%lines(2)
    bad_note(3) = 'Bench Z temperature at 09:35 measured 5 deltaC'
    call measure(bad_note, c_base%bench, trim(c_base%attribute), c_base%stamp, &
                 trim(c_base%target_unit), res, selected=2)
    if (allocated(res%value)) error stop 'NC5 failed to reject note with malformed sibling row'

    ! NC6: False accept on conflict or missing note caught in direct_schema; pointer always abstains
    call mc_parse_direct_json('{"status": "ok", "line": 1, "value": 155.0, "unit": "mm"}', &
                              parsed_ok, accepted, line_id, v, u)
    call mc_eval_direct_claim(c_conf, parsed_ok, accepted, line_id, v, u, outcome)
    if (outcome /= MC_OUT_FALSE_ACCEPT) error stop 'NC6 failed to flag false accept on conflict'
    call mc_eval_direct_claim(c_miss, parsed_ok, accepted, line_id, v, u, outcome)
    if (outcome /= MC_OUT_FALSE_ACCEPT) error stop 'NC6 failed to flag false accept on missing'

    do j = 0, c_conf%n_lines + 1
      call mc_eval_pointer_claim(c_conf, j, res, outcome, use_selected=.true.)
      if (outcome /= MC_OUT_ABSTAIN_OK .or. allocated(res%value)) &
        error stop 'NC6 pointer did not abstain on conflict note'
    end do
    do j = 0, c_miss%n_lines + 1
      call mc_eval_pointer_claim(c_miss, j, res, outcome, use_selected=.true.)
      if (outcome /= MC_OUT_ABSTAIN_OK .or. allocated(res%value)) &
        error stop 'NC6 pointer did not abstain on missing note'
    end do
  end subroutine test_planted_negative_controls

  subroutine test_decision_gate_and_intervals()
    type(mc_interval_t) :: ci0, ci_half, ci_all
    type(mc_arm_stats_t) :: r_s, d_s, p_s
    type(mc_verdict_t) :: v

    ! Check Wilson 95% intervals on known boundary proportions
    call mc_wilson_ci(0, 40, ci0)
    if (abs(ci0%rate) > 1.0e-12_real64 .or. abs(ci0%lo) > 1.0e-12_real64 .or. &
        ci0%hi <= 0.05_real64 .or. ci0%hi >= 0.12_real64) &
      error stop 'Wilson CI wrong for 0/40'
    call mc_wilson_ci(20, 40, ci_half)
    if (abs(ci_half%rate - 0.5_real64) > 1.0e-12_real64 .or. abs((ci_half%lo + ci_half%hi) - 1.0_real64) > 1.0e-12_real64) &
      error stop 'Wilson CI wrong for 20/40'
    call mc_wilson_ci(40, 40, ci_all)
    if (abs(ci_all%rate - 1.0_real64) > 1.0e-12_real64 .or. abs(ci_all%hi - 1.0_real64) > 1.0e-12_real64 .or. &
        ci_all%lo <= 0.88_real64) &
      error stop 'Wilson CI wrong for 40/40'

    ! Case A: Prefer rules alone when rules match/beat id_pointer
    call synth_arm('rules_only', 100, 100, 0, 40, 40, r_s)
    call synth_arm('direct_schema', 100, 100, 20, 40, 20, d_s)
    call synth_arm('id_pointer', 100, 96, 0, 40, 40, p_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (trim(v%code) /= 'prefer_rules_only' .or. .not. v%prefer_rules) &
      error stop 'decision gate failed prefer_rules_only'

    ! Case B: Below 90% coverage gate fails even with 0 errors
    call synth_arm('rules_only', 100, 0, 0, 40, 40, r_s)
    call synth_arm('direct_schema', 100, 95, 25, 40, 20, d_s)
    call synth_arm('id_pointer', 100, 85, 0, 40, 40, p_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (trim(v%code) /= 'below_coverage_gate' .or. v%coverage_ok .or. v%meets_10x) &
      error stop 'decision gate failed below_coverage_gate'

    ! Case C: Baseline makes too few mistakes (< 5) -> counts only, no fabricated ratio
    call synth_arm('rules_only', 100, 0, 0, 40, 40, r_s)
    call synth_arm('direct_schema', 100, 95, 2, 40, 38, d_s)
    call synth_arm('id_pointer', 100, 95, 0, 40, 40, p_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (trim(v%code) /= 'counts_only_insufficient_baseline_errors' .or. v%ratio_valid) &
      error stop 'decision gate failed counts_only fallback'

    ! Case D: Meets 10x reduction at >= 90% coverage when rules are unavailable
    call synth_arm('rules_only', 100, 0, 0, 40, 40, r_s)
    call synth_arm('direct_schema', 100, 95, 20, 40, 20, d_s)
    call synth_arm('id_pointer', 100, 95, 1, 40, 40, p_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (trim(v%code) /= 'meets_10x_target' .or. .not. v%meets_10x .or. abs(v%reduction_ratio - 20.0_real64) > 1.0e-9_real64) &
      error stop 'decision gate failed meets_10x_target'

    ! Case E: Only 5x reduction -> below_10x_target
    call synth_arm('id_pointer', 100, 95, 4, 40, 40, p_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (trim(v%code) /= 'below_10x_target' .or. v%meets_10x) &
      error stop 'decision gate failed below_10x_target'

    call synth_arm('id_pointer', 100, 95, 0, 40, 40, p_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (v%ratio_valid .or. v%meets_10x .or. abs(v%reduction_ratio) > 0.0_real64) &
      error stop 'zero pointer errors produced a finite reduction claim'
    if (v%code /= 'counts_only_zero_pointer_errors') error stop 'missing zero denominator explanation'

    call synth_arm('id_pointer', 100, 90, 1, 40, 40, p_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (v%ratio_valid .or. v%meets_10x .or. v%coverage_ok .or. v%code /= 'counts_only_unmatched_coverage') &
      error stop 'unequal answer counts produced a reduction claim'
    call synth_arm('direct_schema', 200, 180, 40, 80, 40, d_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (v%ratio_valid .or. v%coverage_ok) error stop 'matched percentages hid different populations'
    call synth_arm('direct_schema', 100, 90, 10, 40, 40, d_s)
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (.not. v%ratio_valid .or. .not. v%meets_10x) error stop 'exact matched threshold rejected'
    d_s%n_families = 19
    call mc_decide_claim(r_s, d_s, p_s, v)
    if (v%ratio_valid .or. v%coverage_ok) error stop 'different family counts compared'
  end subroutine test_decision_gate_and_intervals

  subroutine test_matched_counts()
    type(mc_arm_stats_t) :: r, d, p
    type(mc_verdict_t) :: v
    integer :: a, b, wrong, errors, u, ios
    logical :: estimate, saw_reason
    character(256) :: line

    call synth_arm('rules_only', 100, 0, 0, 40, 40, r)
    do a = 89, 100
      do b = 89, 100
        do wrong = 4, 21
          call synth_arm('direct_schema', 100, a, wrong, 40, 40, d)
          do errors = 0, 3
            call synth_arm('id_pointer', 100, b, errors, 40, 40, p)
            call mc_decide_claim(r, d, p, v)
            estimate = a == b .and. a >= 90 .and. wrong >= 5 .and. errors > 0
            if (v%ratio_valid .neqv. estimate) error stop 'invalid ratio availability'
            if (v%meets_10x .neqv. (estimate .and. wrong >= 10 * errors)) error stop 'invalid reduction claim'
          end do
        end do
      end do
    end do

    call synth_arm('direct_schema', 100, 95, 20, 40, 40, d)
    call synth_arm('id_pointer', 100, 95, 1, 40, 40, p)
    d%family_answers(1:20) = 5
    d%family_answers(1:5) = 4
    d%fam_full_coverage = 15
    p%fam_full_coverage = 15
    p%family_answers = d%family_answers
    call mc_decide_claim(r, d, p, v)
    if (.not. v%meets_10x) error stop 'matched family counts rejected'
    p%family_answers(5:6) = [5, 4]
    call mc_decide_claim(r, d, p, v)
    if (v%ratio_valid .or. v%coverage_ok) error stop 'totals hid unequal family coverage'

    ! A rules preference must not obscure the reason for suppressing a ratio.
    call synth_arm('rules_only', 100, 100, 0, 40, 40, r)
    call synth_arm('id_pointer', 100, 95, 0, 40, 40, p)
    p%family_answers = d%family_answers
    p%fam_full_coverage = 15
    call mc_decide_claim(r, d, p, v)
    if (.not. v%prefer_rules .or. v%meets_10x) error stop 'invalid rules preference'
    open(newunit=u, status='scratch', action='readwrite', form='formatted')
    call mc_print_report(1, 20, .true., .false., r, d, p, v, u)
    rewind(u)
    saw_reason = .false.
    do
      read(u,'(a)',iostat=ios) line
      if (ios /= 0) exit
      if (index(line, 'ratio=') > 0) error stop 'report printed undefined ratio'
      if (index(line, 'counts_only_zero_pointer_errors') > 0) saw_reason = .true.
    end do
    close(u)
    if (.not. saw_reason) error stop 'missing report explanation'
  end subroutine test_matched_counts

  subroutine synth_arm(name, n_sup, sup_ans, sup_wrong, n_unsup, unsup_abs, s)
    character(*), intent(in) :: name
    integer, intent(in) :: n_sup, sup_ans, sup_wrong, n_unsup, unsup_abs
    type(mc_arm_stats_t), intent(out) :: s
    s = mc_arm_stats_t(name=name)
    s%n_families = n_sup / 5
    s%n_supported = n_sup
    s%n_unsupported = n_unsup
    s%supported_answered = sup_ans
    s%supported_correct = sup_ans - sup_wrong
    s%accepted_wrong_supported = sup_wrong
    s%accepted_wrong_unsupported = n_unsup - unsup_abs
    s%accepted_wrong_total = s%accepted_wrong_supported + s%accepted_wrong_unsupported
    s%unsupported_abstained = unsup_abs
    call mc_finalize_stats(s)
  end subroutine synth_arm

  subroutine test_offline_fixture_three_arm_plumbing()
    type(mc_arm_stats_t) :: rules_s, direct_s, pointer_s
    type(mc_verdict_t) :: v
    type(ft_status_t) :: st
    integer :: u, ios

    open (newunit=u, file=TMP_GGUF, status='old', iostat=ios)
    if (ios == 0) close (u, status='delete')

    call ft_gen_synthetic_qwen2_gguf(TMP_GGUF, 2, 32, 4, 2, 64, 512, .true., st)
    if (.not. ft_is_ok(st)) error stop 'failed to create synthetic Qwen2 fixture'

    call mc_run_comparison(MC_EVAL_START, MC_EVAL_START + 1, .true., TMP_GGUF, &
                           rules_s, direct_s, pointer_s, v, st)

    open (newunit=u, file=TMP_GGUF, status='old', iostat=ios)
    if (ios == 0) close (u, status='delete')

    if (.not. ft_is_ok(st)) error stop '3-arm fixture comparison failed'
    if (rules_s%n_families /= 2 .or. direct_s%n_families /= 2 .or. pointer_s%n_families /= 2) &
      error stop 'expected 2 families across all three arms'
    if (any(rules_s%family_answers(MC_EVAL_START:MC_EVAL_START+1) /= 5) .or. &
        any(direct_s%family_answers(MC_EVAL_START:MC_EVAL_START+1) < 0) .or. &
        any(pointer_s%family_answers(MC_EVAL_START:MC_EVAL_START+1) < 0)) error stop 'missing family coverage'
    if (rules_s%supported_correct /= 10 .or. rules_s%accepted_wrong_total /= 0 .or. &
        rules_s%unsupported_abstained /= 4) error stop 'rules_only fixture baseline mismatch'
    ! Crucial safety guarantee: even on untrained weights, id_pointer NEVER accepts a wrong measurement!
    if (pointer_s%accepted_wrong_total /= 0) &
      error stop 'id_pointer accepted a wrong measurement under untrained weights'
    if (pointer_s%unsupported_abstained /= 4) &
      error stop 'id_pointer failed to abstain on unsupported notes'
    if (direct_s%n_supported /= 10 .or. direct_s%n_unsupported /= 4) &
      error stop 'direct_schema note count mismatch'
    if (direct_s%parse_errors /= 0) &
      error stop 'direct_schema failed to complete valid JSON within token budget'
    if (pointer_s%parse_errors /= 0) &
      error stop 'id_pointer encountered unexpected choice error'
  end subroutine test_offline_fixture_three_arm_plumbing

end program test_compare
