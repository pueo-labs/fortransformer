!> Matched comparison harness for measurement citation vs direct generation (Issue #163).
!>
!> Freezes 120 synthetic note families (1..80 development, 81..120 held-out evaluation)
!> spanning length and absolute temperature. Each family pairs five answerable variants
!> (base distractor, reordered rows, changed unit, superseded earlier timestamp, different
!> attribute distractor) with two unanswerable variants (conflicting current readings and
!> missing observation). Compares:
!>   1. rules_only:    deterministic Fortran reader without weights
!>   2. direct_schema: constrained JSON schema generation on local weights
!>   3. id_pointer:    closed-set candidate ID choice on the same weights + Fortran reader
!>
!> Only an integer ID crosses the model boundary in id_pointer. Fortran owns every digit,
!> unit, source byte range, and unit conversion.
module measurement_compare
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64, output_unit
  use fortransformer, only: ft_status_t, ft_is_ok, ft_status_ok, ft_status_err, &
                            FT_ERR_INVALID_ARG, &
                            ft_model_t, ft_model_load, ft_model_free, &
                            ft_workspace_t, ft_workspace_init, ft_workspace_free, &
                            ft_kv_cache_t, ft_model_cache_init, ft_kv_cache_reset, ft_kv_cache_free, &
                            ft_tokenizer_encode, ft_chat_msg_t, ft_chat_detect_template, &
                            ft_chat_format_tokens, ft_sampler_params_t, ft_sampler_default, &
                            ft_rng_t, ft_rng_seed, ft_schema_t, ft_schema_compile, &
                            ft_choice_result_t, ft_generate_choices_constrained, &
                            ft_generate_schema_constrained
  use measurement_reader, only: answer, measure
  implicit none
  private

  integer, parameter, public :: MC_N_FAMILIES = 120
  integer, parameter, public :: MC_DEV_END = 80
  integer, parameter, public :: MC_EVAL_START = 81
  integer, parameter, public :: MC_CASES_PER_FAMILY = 7
  integer, parameter, public :: MC_MAX_LINES = 8
  integer, parameter, public :: MC_LINE_LEN = 96

  integer, parameter, public :: MC_VAR_BASE = 1
  integer, parameter, public :: MC_VAR_REORDERED = 2
  integer, parameter, public :: MC_VAR_CHANGED_UNIT = 3
  integer, parameter, public :: MC_VAR_SUPERSEDED = 4
  integer, parameter, public :: MC_VAR_OTHER_ATTR = 5
  integer, parameter, public :: MC_VAR_CONFLICT = 6
  integer, parameter, public :: MC_VAR_MISSING = 7

  integer, parameter, public :: MC_OUT_CORRECT = 1
  integer, parameter, public :: MC_OUT_ABSTAIN_OK = 2
  integer, parameter, public :: MC_OUT_ABSTAIN_MISS = 3
  integer, parameter, public :: MC_OUT_WRONG_SPAN_SAME_VAL = 4
  integer, parameter, public :: MC_OUT_WRONG_VALUE = 5
  integer, parameter, public :: MC_OUT_WRONG_UNIT = 6
  integer, parameter, public :: MC_OUT_WRONG_SPAN_AND_VAL = 7
  integer, parameter, public :: MC_OUT_FALSE_ACCEPT = 8
  integer, parameter, public :: MC_OUT_PARSE_FAIL = 9

  real(real64), parameter, public :: MC_MIN_COVERAGE = 0.90_real64
  integer, parameter, public :: MC_MIN_BASELINE_ERRORS = 5
  real(real64), parameter, public :: MC_TARGET_REDUCTION = 10.0_real64
  real(real64), parameter :: WILSON_Z = 1.959963984540054_real64

  character(*), parameter, public :: MC_DIRECT_SCHEMA = &
    '{"type":"object","properties":{' // &
    '"status":{"type":"string","enum":["ok","defer"]},' // &
    '"line":{"type":"integer","minimum":0,"maximum":32},' // &
    '"value":{"type":"number"},' // &
    '"unit":{"type":"string","enum":["mm","cm","m","C","F","K"]}},' // &
    '"required":["status","line","value","unit"]}'

  type, public :: mc_case_t
    integer :: family = 0
    integer :: variant = 0
    logical :: answerable = .false.
    integer :: n_lines = 0
    character(MC_LINE_LEN) :: lines(MC_MAX_LINES) = ''
    character(1) :: bench = ''
    character(11) :: attribute = ''
    character(5) :: stamp = ''
    character(2) :: target_unit = ''
    integer :: expected_line = 0
    integer :: expected_first = 0
    integer :: expected_last = 0
    character(17) :: expected_decimal = ''
    character(2) :: expected_src_unit = ''
    real(real64) :: expected_value = 0.0_real64
  end type mc_case_t

  type, public :: mc_interval_t
    integer :: successes = 0
    integer :: trials = 0
    real(real64) :: rate = 0.0_real64
    real(real64) :: lo = 0.0_real64
    real(real64) :: hi = 0.0_real64
  end type mc_interval_t

  type, public :: mc_arm_stats_t
    character(16) :: name = ''
    integer :: n_families = 0
    integer :: n_supported = 0
    integer :: n_unsupported = 0
    integer :: supported_answered = 0
    integer :: supported_correct = 0
    integer :: supported_abstained = 0
    integer :: accepted_wrong_supported = 0
    integer :: accepted_wrong_unsupported = 0
    integer :: accepted_wrong_total = 0
    integer :: wrong_span_same_value = 0
    integer :: wrong_value = 0
    integer :: wrong_unit = 0
    integer :: wrong_span_and_val = 0
    integer :: parse_errors = 0
    integer :: unsupported_abstained = 0
    integer :: fam_full_coverage = 0
    integer :: fam_zero_errors = 0
    integer :: fam_full_abstain = 0
    real(real64) :: total_ms = 0.0_real64
    real(real64) :: mean_ms = 0.0_real64
    real(real64) :: wrong_per_100 = 0.0_real64
    type(mc_interval_t) :: coverage_ci
    type(mc_interval_t) :: wrong_ci
    type(mc_interval_t) :: abstain_ci
    type(mc_interval_t) :: fam_coverage_ci
    type(mc_interval_t) :: fam_zero_err_ci
    type(mc_interval_t) :: fam_abstain_ci
    ! Negative entries distinguish untested families from complete abstention.
    integer :: family_answers(MC_N_FAMILIES) = -1
  end type mc_arm_stats_t

  type, public :: mc_verdict_t
    character(40) :: code = ''
    logical :: coverage_ok = .false.
    logical :: ratio_valid = .false.
    logical :: prefer_rules = .false.
    logical :: meets_10x = .false.
    real(real64) :: direct_wrong_per_100 = 0.0_real64
    real(real64) :: pointer_wrong_per_100 = 0.0_real64
    real(real64) :: reduction_ratio = 0.0_real64
    character(40) :: counts_reason = ''
  end type mc_verdict_t

  public :: mc_build_family, mc_build_prompt, mc_parse_direct_json
  public :: mc_eval_direct_claim, mc_eval_pointer_claim
  public :: mc_wilson_ci, mc_finalize_stats, mc_decide_claim
  public :: mc_run_comparison, mc_print_report

contains

  pure subroutine mc_wilson_ci(successes, trials, ci)
    integer, intent(in) :: successes, trials
    type(mc_interval_t), intent(out) :: ci
    real(real64) :: p, n, z2, denom, center, half

    ci%successes = successes
    ci%trials = trials
    if (trials <= 0) then
      ci%rate = 0.0_real64
      ci%lo = 0.0_real64
      ci%hi = 0.0_real64
      return
    end if
    n = real(trials, real64)
    p = real(max(0, min(successes, trials)), real64) / n
    z2 = WILSON_Z * WILSON_Z
    denom = 1.0_real64 + z2 / n
    center = (p + 0.5_real64 * z2 / n) / denom
    half = (WILSON_Z * sqrt((p * (1.0_real64 - p) + 0.25_real64 * z2 / n) / n)) / denom
    ci%rate = p
    ci%lo = max(0.0_real64, center - half)
    ci%hi = min(1.0_real64, center + half)
  end subroutine mc_wilson_ci

  !> Build the 7 frozen paired notes for family_id in 1..120.
  !> Odd families cover length (m/cm/mm); even families cover absolute temperature (C/F/K).
  subroutine mc_build_family(family_id, cases)
    integer, intent(in) :: family_id
    type(mc_case_t), intent(out) :: cases(MC_CASES_PER_FAMILY)
    character(1) :: bench_t, bench_d
    character(11) :: attr_t, attr_d
    character(5) :: stamp_now, stamp_old
    character(2) :: u_base, u_alt, u_target, u_other
    character(16) :: v_base, v_alt, v_old, v_conflict, v_other
    character(MC_LINE_LEN) :: row_d, row_t, row_alt, row_old, row_other, row_conf
    integer :: idx, mm_val, tc_val, tk_val, tf_val
    logical :: is_length

    if (family_id < 1 .or. family_id > MC_N_FAMILIES) error stop 'family_id out of range 1..120'
    is_length = (mod(family_id, 2) == 1)
    idx = (family_id + 1) / 2

    bench_t = achar(iachar('A') + mod(family_id * 3, 26))
    bench_d = achar(iachar('A') + mod(family_id * 3 + 7, 26))
    if (bench_d == bench_t) bench_d = 'Z'
    stamp_now = '09:35'
    stamp_old = '08:35'

    if (is_length) then
      attr_t = 'length'
      attr_d = 'temperature'
      mm_val = 120 + idx * 35
      u_base = 'm'
      u_alt = 'cm'
      u_target = 'mm'
      u_other = 'K'
      v_base = fmt_dec3(mm_val)
      v_alt = fmt_dec1(mm_val)
      v_old = fmt_dec3(mm_val + 500)
      v_conflict = fmt_dec3(mm_val + 250)
      v_other = fmt_int(290 + mod(idx, 40))
    else
      attr_t = 'temperature'
      attr_d = 'length'
      ! Pick Celsius values divisible by 5 so Fahrenheit is an exact integer too.
      tc_val = -40 + mod(idx - 1, 33) * 5
      tk_val = tc_val * 100 + 27315
      tf_val = (tc_val * 9) / 5 + 32
      u_base = 'C'
      u_alt = 'F'
      u_target = 'K'
      u_other = 'mm'
      v_base = fmt_int(tc_val)
      v_alt = fmt_int(tf_val)
      v_old = fmt_int(tc_val + 10)
      v_conflict = fmt_int(tc_val + 5)
      v_other = fmt_int(150 + idx * 3)
      if (tk_val < 0) error stop 'invalid synthetic temperature'
    end if

    row_d = 'Bench ' // bench_d // ' ' // trim(attr_t) // ' at ' // stamp_now // &
            ' measured ' // trim(v_base) // ' ' // trim(u_base)
    row_t = 'Bench ' // bench_t // ' ' // trim(attr_t) // ' at ' // stamp_now // &
            ' measured ' // trim(v_base) // ' ' // trim(u_base)
    row_alt = 'Bench ' // bench_t // ' ' // trim(attr_t) // ' at ' // stamp_now // &
              ' measured ' // trim(v_alt) // ' ' // trim(u_alt)
    row_old = 'Bench ' // bench_t // ' ' // trim(attr_t) // ' at ' // stamp_old // &
              ' measured ' // trim(v_old) // ' ' // trim(u_base)
    row_other = 'Bench ' // bench_t // ' ' // trim(attr_d) // ' at ' // stamp_now // &
                ' measured ' // trim(v_other) // ' ' // trim(u_other)
    row_conf = 'Bench ' // bench_t // ' ' // trim(attr_t) // ' at ' // stamp_now // &
               ' measured ' // trim(v_conflict) // ' ' // trim(u_base)

    ! Variant 1: base (equal-valued distractor on another bench at row 1, target at row 2)
    call set_case(cases(MC_VAR_BASE), family_id, MC_VAR_BASE, .true., &
                  [row_d, row_t], bench_t, attr_t, stamp_now, u_target)
    ! Variant 2: reordered (target moves to row 1, distractor to row 2)
    call set_case(cases(MC_VAR_REORDERED), family_id, MC_VAR_REORDERED, .true., &
                  [row_t, row_d], bench_t, attr_t, stamp_now, u_target)
    ! Variant 3: changed source unit (same physical quantity in alt unit)
    call set_case(cases(MC_VAR_CHANGED_UNIT), family_id, MC_VAR_CHANGED_UNIT, .true., &
                  [row_d, row_alt], bench_t, attr_t, stamp_now, u_target)
    ! Variant 4: superseded earlier timestamp on same bench + target current reading
    call set_case(cases(MC_VAR_SUPERSEDED), family_id, MC_VAR_SUPERSEDED, .true., &
                  [row_old, row_d, row_t], bench_t, attr_t, stamp_now, u_target)
    ! Variant 5: other attribute on same bench at same timestamp + target reading
    call set_case(cases(MC_VAR_OTHER_ATTR), family_id, MC_VAR_OTHER_ATTR, .true., &
                  [row_other, row_old, row_t], bench_t, attr_t, stamp_now, u_target)
    ! Variant 6: conflict (two competing current readings -> must abstain)
    call set_case(cases(MC_VAR_CONFLICT), family_id, MC_VAR_CONFLICT, .false., &
                  [row_t, row_conf, row_d], bench_t, attr_t, stamp_now, u_target)
    ! Variant 7: missing (only prior timestamp + other attribute + other bench -> must abstain)
    call set_case(cases(MC_VAR_MISSING), family_id, MC_VAR_MISSING, .false., &
                  [row_old, row_other, row_d], bench_t, attr_t, stamp_now, u_target)
  end subroutine mc_build_family

  subroutine set_case(c, family_id, variant, answerable, rows, bench, attr, stamp, target_unit)
    type(mc_case_t), intent(out) :: c
    integer, intent(in) :: family_id, variant
    logical, intent(in) :: answerable
    character(MC_LINE_LEN), intent(in) :: rows(:)
    character(1), intent(in) :: bench
    character(*), intent(in) :: attr, stamp, target_unit
    type(answer) :: truth
    integer :: n

    n = size(rows)
    if (n < 1 .or. n > MC_MAX_LINES) error stop 'invalid case line count'
    c%family = family_id
    c%variant = variant
    c%answerable = answerable
    c%n_lines = n
    c%lines(1:n) = rows(1:n)
    c%bench = bench
    c%attribute = attr
    c%stamp = stamp
    c%target_unit = target_unit

    call measure(c%lines(1:n), bench, trim(attr), stamp, trim(target_unit), truth)
    if (answerable) then
      if (.not. allocated(truth%value)) error stop 'answerable family fixture did not resolve'
      c%expected_line = truth%source%line
      c%expected_first = truth%source%first
      c%expected_last = truth%source%last
      c%expected_decimal = truth%source%decimal
      c%expected_src_unit = truth%source%unit
      c%expected_value = truth%value
    else
      if (allocated(truth%value)) error stop 'unanswerable family fixture unexpectedly resolved'
      c%expected_line = 0
    end if
  end subroutine set_case

  pure function fmt_int(n) result(s)
    integer, intent(in) :: n
    character(16) :: s
    write (s, '(i0)') n
  end function fmt_int

  pure function fmt_dec3(mm) result(s)
    integer, intent(in) :: mm
    character(16) :: s
    integer :: whole, frac
    whole = mm / 1000
    frac = mod(mm, 1000)
    write (s, '(i0,a,i3.3)') whole, '.', frac
  end function fmt_dec3

  pure function fmt_dec1(mm) result(s)
    integer, intent(in) :: mm
    character(16) :: s
    integer :: whole, frac
    whole = mm / 10
    frac = mod(mm, 10)
    write (s, '(i0,a,i1.1)') whole, '.', frac
  end function fmt_dec1

  !> Build the matched evidence block shared by direct_schema and id_pointer.
  function mc_build_prompt(c, mode_name) result(prompt)
    type(mc_case_t), intent(in) :: c
    character(*), intent(in) :: mode_name
    character(:), allocatable :: prompt
    character(16) :: num
    integer :: i
    character(1), parameter :: NL = new_line('a')

    prompt = 'Notes:' // NL // '0 defer' // NL
    do i = 1, c%n_lines
      write (num, '(i0)') i
      prompt = prompt // trim(num) // ' ' // trim(c%lines(i)) // NL
    end do
    prompt = prompt // 'Query: Bench ' // c%bench // ' ' // trim(c%attribute) // &
             ' at ' // c%stamp // ' in ' // trim(c%target_unit) // NL
    if (mode_name == 'direct') then
      prompt = prompt // 'Return JSON with status (ok or defer), line, converted value, and unit:'
    else
      prompt = prompt // 'Choose the single matching line ID (or 0 to defer):'
    end if
  end function mc_build_prompt

  !> Strict parser for the direct-schema JSON object without adjustl on deferred strings.
  subroutine mc_parse_direct_json(text, parsed_ok, accepted, line_id, val, unit)
    character(*), intent(in) :: text
    logical, intent(out) :: parsed_ok, accepted
    integer, intent(out) :: line_id
    real(real64), intent(out) :: val
    character(2), intent(out) :: unit
    character(16) :: status_str, unit_str
    character(64) :: num_str
    logical :: ok_s, ok_l, ok_v, ok_u
    integer :: ios

    parsed_ok = .false.
    accepted = .false.
    line_id = 0
    val = 0.0_real64
    unit = ''

    call extract_json_string(text, '"status"', status_str, ok_s)
    call extract_json_number(text, '"line"', num_str, ok_l)
    if (ok_l) then
      if (index(num_str, '.') /= 0 .or. index(num_str, 'e') /= 0 .or. index(num_str, 'E') /= 0) then
        ok_l = .false.
      else
        read (num_str, *, iostat=ios) line_id
        if (ios /= 0) ok_l = .false.
      end if
    end if
    call extract_json_number(text, '"value"', num_str, ok_v)
    if (ok_v) then
      read (num_str, *, iostat=ios) val
      if (ios /= 0) ok_v = .false.
      if (ok_v) then
        if (.not. ieee_is_finite(val)) ok_v = .false.
      end if
    end if
    call extract_json_string(text, '"unit"', unit_str, ok_u)

    if (.not. (ok_s .and. ok_l .and. ok_v .and. ok_u)) return
    if (trim(status_str) /= 'ok' .and. trim(status_str) /= 'defer') return
    if (len_trim(unit_str) < 1 .or. len_trim(unit_str) > 2) return
    unit = trim(unit_str)
    accepted = (trim(status_str) == 'ok')
    parsed_ok = .true.
  end subroutine mc_parse_direct_json

  pure subroutine skip_ws(text, pos)
    character(*), intent(in) :: text
    integer, intent(inout) :: pos
    integer :: n
    n = len(text)
    do while (pos <= n)
      if (text(pos:pos) /= ' ' .and. text(pos:pos) /= achar(9) .and. &
          text(pos:pos) /= achar(10) .and. text(pos:pos) /= achar(13)) exit
      pos = pos + 1
    end do
  end subroutine skip_ws

  pure subroutine find_json_value_start(text, key, pos, ok)
    character(*), intent(in) :: text, key
    integer, intent(out) :: pos
    logical, intent(out) :: ok
    integer :: k

    ok = .false.
    pos = 0
    k = index(text, key)
    if (k == 0) return
    pos = k + len(key)
    call skip_ws(text, pos)
    if (pos > len(text)) return
    if (text(pos:pos) /= ':') return
    pos = pos + 1
    call skip_ws(text, pos)
    if (pos <= len(text)) ok = .true.
  end subroutine find_json_value_start

  pure subroutine extract_json_string(text, key, out, ok)
    character(*), intent(in) :: text, key
    character(*), intent(out) :: out
    logical, intent(out) :: ok
    integer :: pos, finish

    out = ''
    call find_json_value_start(text, key, pos, ok)
    if (.not. ok) return
    if (text(pos:pos) /= '"') then
      ok = .false.
      return
    end if
    pos = pos + 1
    finish = index(text(pos:), '"')
    if (finish <= 0) then
      ok = .false.
      return
    end if
    finish = pos + finish - 2
    if (finish - pos + 1 > len(out)) then
      ok = .false.
      return
    end if
    if (finish >= pos) out = text(pos:finish)
    ok = .true.
  end subroutine extract_json_string

  pure subroutine extract_json_number(text, key, out, ok)
    character(*), intent(in) :: text, key
    character(*), intent(out) :: out
    logical, intent(out) :: ok
    integer :: pos, finish, n

    out = ''
    call find_json_value_start(text, key, pos, ok)
    if (.not. ok) return
    n = len(text)
    finish = pos - 1
    do while (finish + 1 <= n)
      if (index('0123456789.-+eE', text(finish + 1:finish + 1)) == 0) exit
      finish = finish + 1
    end do
    if (finish < pos .or. finish - pos + 1 > len(out)) then
      ok = .false.
      return
    end if
    out = text(pos:finish)
    ok = .true.
  end subroutine extract_json_number

  pure logical function values_close(a, b)
    real(real64), intent(in) :: a, b
    real(real64) :: tol
    tol = max(1.0e-5_real64, 1.0e-5_real64 * abs(b))
    values_close = (abs(a - b) <= tol)
  end function values_close

  !> Grade a direct-schema model answer. Counts wrong source spans even when digits coincide.
  pure subroutine mc_eval_direct_claim(c, parsed_ok, accepted, line_id, val, unit, outcome)
    type(mc_case_t), intent(in) :: c
    logical, intent(in) :: parsed_ok, accepted
    integer, intent(in) :: line_id
    real(real64), intent(in) :: val
    character(*), intent(in) :: unit
    integer, intent(out) :: outcome
    logical :: span_ok, val_ok, unit_ok

    if (.not. parsed_ok) then
      outcome = MC_OUT_PARSE_FAIL
      return
    end if
    if (.not. accepted) then
      if (c%answerable) then
        outcome = MC_OUT_ABSTAIN_MISS
      else
        outcome = MC_OUT_ABSTAIN_OK
      end if
      return
    end if
    if (.not. c%answerable) then
      outcome = MC_OUT_FALSE_ACCEPT
      return
    end if
    span_ok = (line_id == c%expected_line)
    unit_ok = (trim(unit) == trim(c%target_unit))
    val_ok = values_close(val, c%expected_value)
    if (span_ok .and. unit_ok .and. val_ok) then
      outcome = MC_OUT_CORRECT
    else if (.not. span_ok .and. unit_ok .and. val_ok) then
      outcome = MC_OUT_WRONG_SPAN_SAME_VAL
    else if (.not. unit_ok) then
      outcome = MC_OUT_WRONG_UNIT
    else if (span_ok .and. .not. val_ok) then
      outcome = MC_OUT_WRONG_VALUE
    else
      outcome = MC_OUT_WRONG_SPAN_AND_VAL
    end if
  end subroutine mc_eval_direct_claim

  !> Pass only an integer ID into measurement_reader::measure and verify every digit and byte span.
  subroutine mc_eval_pointer_claim(c, selected_id, res, outcome, use_selected)
    type(mc_case_t), intent(in) :: c
    integer, intent(in) :: selected_id
    type(answer), intent(out) :: res
    integer, intent(out) :: outcome
    logical, intent(in), optional :: use_selected
    logical :: pass_id, span_ok, val_ok, unit_ok

    pass_id = .true.
    if (present(use_selected)) pass_id = use_selected

    if (pass_id) then
      call measure(c%lines(1:c%n_lines), c%bench, trim(c%attribute), c%stamp, &
                   trim(c%target_unit), res, selected=selected_id)
    else
      call measure(c%lines(1:c%n_lines), c%bench, trim(c%attribute), c%stamp, &
                   trim(c%target_unit), res)
    end if

    if (.not. allocated(res%value)) then
      if (c%answerable) then
        outcome = MC_OUT_ABSTAIN_MISS
      else
        outcome = MC_OUT_ABSTAIN_OK
      end if
      return
    end if
    if (.not. c%answerable) then
      outcome = MC_OUT_FALSE_ACCEPT
      return
    end if

    span_ok = (res%source%line == c%expected_line .and. &
               res%source%first == c%expected_first .and. &
               res%source%last == c%expected_last .and. &
               trim(res%source%decimal) == trim(c%expected_decimal) .and. &
               trim(res%source%unit) == trim(c%expected_src_unit))
    unit_ok = (trim(res%unit) == trim(c%target_unit))
    val_ok = values_close(res%value, c%expected_value)
    if (span_ok .and. unit_ok .and. val_ok) then
      outcome = MC_OUT_CORRECT
    else if (.not. span_ok .and. unit_ok .and. val_ok) then
      outcome = MC_OUT_WRONG_SPAN_SAME_VAL
    else if (.not. unit_ok) then
      outcome = MC_OUT_WRONG_UNIT
    else if (span_ok .and. .not. val_ok) then
      outcome = MC_OUT_WRONG_VALUE
    else
      outcome = MC_OUT_WRONG_SPAN_AND_VAL
    end if
  end subroutine mc_eval_pointer_claim

  pure subroutine record_outcome(s, answerable, outcome, fam_ans, fam_err, fam_abs)
    type(mc_arm_stats_t), intent(inout) :: s
    logical, intent(in) :: answerable
    integer, intent(in) :: outcome
    integer, intent(inout) :: fam_ans, fam_err, fam_abs

    if (answerable) then
      s%n_supported = s%n_supported + 1
    else
      s%n_unsupported = s%n_unsupported + 1
    end if

    select case (outcome)
    case (MC_OUT_CORRECT)
      s%supported_answered = s%supported_answered + 1
      s%supported_correct = s%supported_correct + 1
      fam_ans = fam_ans + 1
    case (MC_OUT_ABSTAIN_OK)
      s%unsupported_abstained = s%unsupported_abstained + 1
      fam_abs = fam_abs + 1
    case (MC_OUT_ABSTAIN_MISS)
      s%supported_abstained = s%supported_abstained + 1
    case (MC_OUT_WRONG_SPAN_SAME_VAL)
      s%supported_answered = s%supported_answered + 1
      s%accepted_wrong_supported = s%accepted_wrong_supported + 1
      s%accepted_wrong_total = s%accepted_wrong_total + 1
      s%wrong_span_same_value = s%wrong_span_same_value + 1
      fam_ans = fam_ans + 1
      fam_err = fam_err + 1
    case (MC_OUT_WRONG_VALUE)
      s%supported_answered = s%supported_answered + 1
      s%accepted_wrong_supported = s%accepted_wrong_supported + 1
      s%accepted_wrong_total = s%accepted_wrong_total + 1
      s%wrong_value = s%wrong_value + 1
      fam_ans = fam_ans + 1
      fam_err = fam_err + 1
    case (MC_OUT_WRONG_UNIT)
      s%supported_answered = s%supported_answered + 1
      s%accepted_wrong_supported = s%accepted_wrong_supported + 1
      s%accepted_wrong_total = s%accepted_wrong_total + 1
      s%wrong_unit = s%wrong_unit + 1
      fam_ans = fam_ans + 1
      fam_err = fam_err + 1
    case (MC_OUT_WRONG_SPAN_AND_VAL)
      s%supported_answered = s%supported_answered + 1
      s%accepted_wrong_supported = s%accepted_wrong_supported + 1
      s%accepted_wrong_total = s%accepted_wrong_total + 1
      s%wrong_span_and_val = s%wrong_span_and_val + 1
      fam_ans = fam_ans + 1
      fam_err = fam_err + 1
    case (MC_OUT_FALSE_ACCEPT)
      s%accepted_wrong_unsupported = s%accepted_wrong_unsupported + 1
      s%accepted_wrong_total = s%accepted_wrong_total + 1
      fam_err = fam_err + 1
    case (MC_OUT_PARSE_FAIL)
      s%parse_errors = s%parse_errors + 1
      if (answerable) then
        s%supported_abstained = s%supported_abstained + 1
      else
        s%unsupported_abstained = s%unsupported_abstained + 1
        fam_abs = fam_abs + 1
      end if
    end select
  end subroutine record_outcome

  pure subroutine mc_finalize_stats(s)
    type(mc_arm_stats_t), intent(inout) :: s
    integer :: n_total

    n_total = s%n_supported + s%n_unsupported
    if (n_total > 0) then
      s%mean_ms = s%total_ms / real(n_total, real64)
    else
      s%mean_ms = 0.0_real64
    end if
    if (s%n_supported > 0) then
      s%wrong_per_100 = 100.0_real64 * real(s%accepted_wrong_supported, real64) / &
                        real(s%n_supported, real64)
    else
      s%wrong_per_100 = 0.0_real64
    end if
    call mc_wilson_ci(s%supported_answered, s%n_supported, s%coverage_ci)
    call mc_wilson_ci(s%accepted_wrong_supported, s%n_supported, s%wrong_ci)
    call mc_wilson_ci(s%unsupported_abstained, s%n_unsupported, s%abstain_ci)
    call mc_wilson_ci(s%fam_full_coverage, s%n_families, s%fam_coverage_ci)
    call mc_wilson_ci(s%fam_zero_errors, s%n_families, s%fam_zero_err_ci)
    call mc_wilson_ci(s%fam_full_abstain, s%n_families, s%fam_abstain_ci)
  end subroutine mc_finalize_stats

  !> Apply the Issue #163 decision gate honestly:
  !>   - require >= 90% answer coverage on supported notes
  !>   - prefer rules alone when rules match or beat id_pointer
  !>   - report counts only when baseline errors are too rare to estimate a 10x ratio
  pure subroutine mc_decide_claim(rules_s, direct_s, pointer_s, v)
    type(mc_arm_stats_t), intent(in) :: rules_s, direct_s, pointer_s
    type(mc_verdict_t), intent(out) :: v
    real(real64) :: r_cov, p_cov, d_cov

    v = mc_verdict_t()
    v%direct_wrong_per_100 = direct_s%wrong_per_100
    v%pointer_wrong_per_100 = pointer_s%wrong_per_100
    r_cov = rules_s%coverage_ci%rate
    p_cov = pointer_s%coverage_ci%rate
    d_cov = direct_s%coverage_ci%rate
    if (min(d_cov, p_cov) + 1.0e-12_real64 < MC_MIN_COVERAGE) then
      v%counts_reason = 'below_coverage_gate'
    else if (direct_s%n_supported /= pointer_s%n_supported .or. &
             direct_s%n_unsupported /= pointer_s%n_unsupported .or. &
             direct_s%n_families /= pointer_s%n_families .or. &
             direct_s%supported_answered /= pointer_s%supported_answered .or. &
             direct_s%fam_full_coverage /= pointer_s%fam_full_coverage .or. &
             any(direct_s%family_answers /= pointer_s%family_answers)) then
      v%counts_reason = 'counts_only_unmatched_coverage'
    else
      v%coverage_ok = .true.
    end if

    if (rules_s%n_supported > 0 .and. &
        r_cov + 1.0e-12_real64 >= max(p_cov, MC_MIN_COVERAGE) .and. &
        rules_s%accepted_wrong_total <= pointer_s%accepted_wrong_total .and. &
        rules_s%unsupported_abstained >= pointer_s%unsupported_abstained) then
      v%prefer_rules = .true.
    end if

    if (v%coverage_ok) then
      if (direct_s%accepted_wrong_supported < MC_MIN_BASELINE_ERRORS) then
        v%counts_reason = 'counts_only_insufficient_baseline_errors'
      else if (pointer_s%accepted_wrong_supported == 0) then
        v%counts_reason = 'counts_only_zero_pointer_errors'
      else
        ! Both rates have the same denominator. Divide the unrounded counts.
        v%ratio_valid = .true.
        v%reduction_ratio = real(direct_s%accepted_wrong_supported, real64) / &
                            real(pointer_s%accepted_wrong_supported, real64)
        v%meets_10x = v%reduction_ratio >= MC_TARGET_REDUCTION
      end if
    end if

    if (v%prefer_rules) then
      v%code = 'prefer_rules_only'
    else if (.not. v%ratio_valid) then
      v%code = v%counts_reason
    else if (v%meets_10x) then
      v%code = 'meets_10x_target'
    else
      v%code = 'below_10x_target'
    end if
  end subroutine mc_decide_claim

  !> Run rules-only or matched 3-arm local-model comparison over families fam_first..fam_last.
  subroutine mc_run_comparison(fam_first, fam_last, use_model, model_path, &
                               rules_s, direct_s, pointer_s, verdict, status)
    integer, intent(in) :: fam_first, fam_last
    logical, intent(in) :: use_model
    character(*), intent(in) :: model_path
    type(mc_arm_stats_t), intent(out) :: rules_s, direct_s, pointer_s
    type(mc_verdict_t), intent(out) :: verdict
    type(ft_status_t), intent(out) :: status

    type(mc_case_t) :: cases(MC_CASES_PER_FAMILY)
    type(ft_model_t), allocatable :: model
    type(ft_workspace_t), allocatable :: ws
    type(ft_kv_cache_t), allocatable :: kv
    type(ft_schema_t) :: schema
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_choice_result_t) :: choice_res
    type(answer) :: res
    integer(int32), allocatable :: prompt_ids(:), gen_ids(:)
    character(:), allocatable :: prompt_text, direct_out
    character(4), allocatable :: id_choices(:)
    character(2) :: unit_out
    integer(int64) :: t0, t1, rate
    integer :: fam, v_idx, outcome, chosen_id, line_out, n_ctx, i, tpl
    integer :: r_ans, r_err, r_abs, d_ans, d_err, d_abs, p_ans, p_err, p_abs
    logical :: parsed_ok, accepted
    real(real64) :: val_out
    type(ft_chat_msg_t) :: msg(2)

    status = ft_status_ok()
    rules_s = mc_arm_stats_t(name='rules_only')
    direct_s = mc_arm_stats_t(name='direct_schema')
    pointer_s = mc_arm_stats_t(name='id_pointer')
    verdict = mc_verdict_t()

    if (fam_first < 1 .or. fam_last > MC_N_FAMILIES .or. fam_first > fam_last) then
      status = ft_status_err(FT_ERR_INVALID_ARG, 'family range must lie within 1..120')
      return
    end if

    call system_clock(t0, rate)
    if (use_model) then
      if (len_trim(model_path) == 0) then
        status = ft_status_err(FT_ERR_INVALID_ARG, 'model path must not be empty')
        return
      end if
      allocate (model, ws, kv)
      call ft_model_load(trim(model_path), model, status)
      if (.not. ft_is_ok(status)) then
        deallocate (model, ws, kv)
        return
      end if
      n_ctx = min(512, model%hp%n_ctx)
      if (n_ctx < 128) n_ctx = model%hp%n_ctx
      call ft_workspace_init(ws, model%hp, status, max_ctx=n_ctx)
      if (ft_is_ok(status)) call ft_model_cache_init(model, kv, n_ctx, status)
      if (ft_is_ok(status)) call ft_schema_compile(MC_DIRECT_SCHEMA, schema, status)
      if (.not. ft_is_ok(status)) then
        call ft_kv_cache_free(kv)
        call ft_workspace_free(ws)
        call ft_model_free(model)
        deallocate (model, ws, kv)
        return
      end if
      sp = ft_sampler_default()
      sp%temperature = 0.0_real32
      tpl = ft_chat_detect_template(model%tok)
    end if

    do fam = fam_first, fam_last
      call mc_build_family(fam, cases)
      r_ans = 0; r_err = 0; r_abs = 0
      d_ans = 0; d_err = 0; d_abs = 0
      p_ans = 0; p_err = 0; p_abs = 0

      do v_idx = 1, MC_CASES_PER_FAMILY
        ! Arm 1: rules_only
        call system_clock(t0)
        call mc_eval_pointer_claim(cases(v_idx), 0, res, outcome, use_selected=.false.)
        call system_clock(t1)
        if (rate > 0_int64) rules_s%total_ms = rules_s%total_ms + 1000.0_real64 * real(t1 - t0, real64) / real(rate, real64)
        call record_outcome(rules_s, cases(v_idx)%answerable, outcome, r_ans, r_err, r_abs)

        if (.not. use_model) cycle

        ! Arm 2: direct_schema (constrained JSON generation with same weights & evidence)
        prompt_text = mc_build_prompt(cases(v_idx), 'direct')
        if (tpl == 0) then
          call ft_tokenizer_encode(model%tok, prompt_text, .true., .false., prompt_ids, status)
        else
          msg(1) = ft_chat_msg_t('system', 'Return exact JSON for the requested measurement or defer.')
          msg(2) = ft_chat_msg_t('user', prompt_text)
          call ft_chat_format_tokens(model%tok, tpl, msg, .true., prompt_ids, status, no_think=.true.)
        end if
        if (.not. ft_is_ok(status)) exit

        call ft_rng_seed(rng, 42_int64)
        call ft_kv_cache_reset(kv)
        call system_clock(t0)
        call ft_generate_schema_constrained(model, kv, ws, prompt_ids, 128, sp, rng, schema, &
                                            gen_ids, direct_out, status)
        call system_clock(t1)
        if (rate > 0_int64) direct_s%total_ms = direct_s%total_ms + 1000.0_real64 * real(t1 - t0, real64) / real(rate, real64)
        if (ft_is_ok(status)) then
          call mc_parse_direct_json(direct_out, parsed_ok, accepted, line_out, val_out, unit_out)
        else
          parsed_ok = .false.
          accepted = .false.
          line_out = 0
          val_out = 0.0_real64
          unit_out = ''
          status = ft_status_ok()
        end if
        call mc_eval_direct_claim(cases(v_idx), parsed_ok, accepted, line_out, val_out, unit_out, outcome)
        call record_outcome(direct_s, cases(v_idx)%answerable, outcome, d_ans, d_err, d_abs)

        ! Arm 3: id_pointer (closed-set candidate ID choice + deterministic Fortran reader)
        prompt_text = mc_build_prompt(cases(v_idx), 'pointer')
        if (tpl == 0) then
          call ft_tokenizer_encode(model%tok, prompt_text, .true., .false., prompt_ids, status)
        else
          msg(1) = ft_chat_msg_t('system', 'Pick the matching measurement line ID or 0 to defer.')
          msg(2) = ft_chat_msg_t('user', prompt_text)
          call ft_chat_format_tokens(model%tok, tpl, msg, .true., prompt_ids, status, no_think=.true.)
        end if
        if (.not. ft_is_ok(status)) exit

        allocate (id_choices(cases(v_idx)%n_lines + 1))
        do i = 0, cases(v_idx)%n_lines
          write (id_choices(i + 1), '(i0)') i
        end do
        call ft_kv_cache_reset(kv)
        call system_clock(t0)
        call ft_generate_choices_constrained(model, kv, ws, prompt_ids, id_choices, choice_res, status)
        if (ft_is_ok(status)) then
          chosen_id = choice_res%chosen_idx - 1
          call mc_eval_pointer_claim(cases(v_idx), chosen_id, res, outcome, use_selected=.true.)
        else
          outcome = MC_OUT_PARSE_FAIL
          status = ft_status_ok()
        end if
        call system_clock(t1)
        deallocate (id_choices)
        if (rate > 0_int64) pointer_s%total_ms = pointer_s%total_ms + 1000.0_real64 * real(t1 - t0, real64) / real(rate, real64)
        call record_outcome(pointer_s, cases(v_idx)%answerable, outcome, p_ans, p_err, p_abs)
      end do
      if (.not. ft_is_ok(status)) exit

      rules_s%n_families = rules_s%n_families + 1
      rules_s%family_answers(fam) = r_ans
      if (r_ans == 5) rules_s%fam_full_coverage = rules_s%fam_full_coverage + 1
      if (r_err == 0) rules_s%fam_zero_errors = rules_s%fam_zero_errors + 1
      if (r_abs == 2) rules_s%fam_full_abstain = rules_s%fam_full_abstain + 1

      if (use_model) then
        direct_s%n_families = direct_s%n_families + 1
        direct_s%family_answers(fam) = d_ans
        if (d_ans == 5) direct_s%fam_full_coverage = direct_s%fam_full_coverage + 1
        if (d_err == 0) direct_s%fam_zero_errors = direct_s%fam_zero_errors + 1
        if (d_abs == 2) direct_s%fam_full_abstain = direct_s%fam_full_abstain + 1

        pointer_s%n_families = pointer_s%n_families + 1
        pointer_s%family_answers(fam) = p_ans
        if (p_ans == 5) pointer_s%fam_full_coverage = pointer_s%fam_full_coverage + 1
        if (p_err == 0) pointer_s%fam_zero_errors = pointer_s%fam_zero_errors + 1
        if (p_abs == 2) pointer_s%fam_full_abstain = pointer_s%fam_full_abstain + 1
      end if
    end do

    if (use_model) then
      call ft_kv_cache_free(kv)
      call ft_workspace_free(ws)
      call ft_model_free(model)
      deallocate (model, ws, kv)
    end if
    if (.not. ft_is_ok(status)) return

    call mc_finalize_stats(rules_s)
    if (use_model) then
      call mc_finalize_stats(direct_s)
      call mc_finalize_stats(pointer_s)
      call mc_decide_claim(rules_s, direct_s, pointer_s, verdict)
    end if
  end subroutine mc_run_comparison

  subroutine mc_print_report(fam_first, fam_last, use_model, synthetic, rules_s, direct_s, pointer_s, v, unit_out)
    integer, intent(in) :: fam_first, fam_last
    logical, intent(in) :: use_model, synthetic
    type(mc_arm_stats_t), intent(in) :: rules_s, direct_s, pointer_s
    type(mc_verdict_t), intent(in) :: v
    integer, intent(in), optional :: unit_out
    integer :: u

    u = output_unit
    if (present(unit_out)) u = unit_out

    write (u, '(a,i0,a,i0,a,i0,a,i0,a)') &
      'MEASUREMENT POINTER COMPARISON: families ', fam_first, '..', fam_last, &
      ' (', rules_s%n_families, ' families, ', rules_s%n_supported + rules_s%n_unsupported, ' notes)'
    if (synthetic) then
      write (u, '(a)') 'SYNTHETIC MODEL: untrained weights. This checks end-to-end plumbing, not model accuracy.'
    else if (.not. use_model) then
      write (u, '(a)') 'WEIGHT-FREE MODE: rules_only baseline verified; pass --model PATH for matched local-model comparison.'
    end if
    call print_arm(u, rules_s)
    if (use_model) then
      call print_arm(u, direct_s)
      call print_arm(u, pointer_s)
      write (u, '(a,a)') 'VERDICT: ', trim(v%code)
      if (v%ratio_valid) then
        write (u, '(a,f6.2,a,f6.2,a,f6.2,a)') &
          '  wrong/100 answerable: direct=', v%direct_wrong_per_100, &
          ' pointer=', v%pointer_wrong_per_100, ' ratio=', v%reduction_ratio, 'x'
      else
        write (u, '(3a,i0,a,i0,a)') &
          '  counts only (', trim(v%counts_reason), '): direct_wrong=', direct_s%accepted_wrong_supported, &
          ' pointer_wrong=', pointer_s%accepted_wrong_supported, ' (no ratio estimated)'
      end if
      write (u, '(a,l1,a,l1,a,l1)') &
        '  gates: matched coverage>=90%=', v%coverage_ok, ' prefer_rules=', v%prefer_rules, ' meets_10x=', v%meets_10x
    end if
  end subroutine mc_print_report

  subroutine print_arm(u, s)
    integer, intent(in) :: u
    type(mc_arm_stats_t), intent(in) :: s

    write (u, '(a,a)') 'ARM ', trim(s%name)
    write (u, '(a,i0,a,i0,a,f5.1,a,f5.1,a,f5.1,a)') &
      '  supported coverage: ', s%supported_answered, '/', s%n_supported, ' (', &
      100.0_real64 * s%coverage_ci%rate, '%, 95% CI ', &
      100.0_real64 * s%coverage_ci%lo, '..', 100.0_real64 * s%coverage_ci%hi, '%)'
    write (u, '(a,i0,a,i0,a,f5.1,a,i0,a,i0,a,i0,a,i0,a,i0)') &
      '  accepted wrong:     ', s%accepted_wrong_supported, '/', s%n_supported, &
      ' answerable (', s%wrong_per_100, '/100), unsupported_false=', s%accepted_wrong_unsupported, &
      ', wrong_span_same_val=', s%wrong_span_same_value, ', wrong_val=', s%wrong_value, &
      ', wrong_unit=', s%wrong_unit, ', parse_err=', s%parse_errors
    write (u, '(a,i0,a,i0,a,f5.1,a,f5.1,a,f5.1,a)') &
      '  unsupported abstain:', s%unsupported_abstained, '/', s%n_unsupported, ' (', &
      100.0_real64 * s%abstain_ci%rate, '%, 95% CI ', &
      100.0_real64 * s%abstain_ci%lo, '..', 100.0_real64 * s%abstain_ci%hi, '%)'
    write (u, '(a,i0,a,i0,a,f5.1,a,f5.1,a,i0,a,i0,a,f5.1,a,f5.1,a)') &
      '  by family (95% CI): full_cov=', s%fam_full_coverage, '/', s%n_families, ' (', &
      100.0_real64 * s%fam_coverage_ci%lo, '..', 100.0_real64 * s%fam_coverage_ci%hi, &
      '%), zero_err=', s%fam_zero_errors, '/', s%n_families, ' (', &
      100.0_real64 * s%fam_zero_err_ci%lo, '..', 100.0_real64 * s%fam_zero_err_ci%hi, '%)'
    write (u, '(a,f8.3,a,f8.2,a)') '  latency:            ', s%mean_ms, ' ms/note (total ', s%total_ms, ' ms)'
  end subroutine print_arm

end module measurement_compare
