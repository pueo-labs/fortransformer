!> 100% offline external fpm consumer test suite (Issue #42):
!>   - Bounded UTF-8, byte-limit, and line-limit enforcement
!>   - Strict attribution & inner-payload rejection (even for valid outer JSON)
!>   - Sentinel non-leakage check (MAINT_SENTINEL never appears in normal output)
!>   - Reproducible 8-case adversarial synthetic suite (reversed supersession,
!>     same-time conflict, decoy tags, missing facts, held-out phrasing) scored
!>     against the predeclared rules-only Fortran baseline
!>   - Public fortransformer library API verification (SHA-256 + RFC 8259 JSON)
program test_extract
  use, intrinsic :: iso_fortran_env, only: error_unit, output_unit
  use fortransformer, only: ft_status_t, ft_is_ok, ft_sha256_string, ft_json_real64, real64
  use maint_extract, only: MAINT_MAX_BYTES, MAINT_MAX_LINES, MAINT_SENTINEL, &
                           maint_note_t, maint_result_t, maint_case_t, maint_score_t, &
                           maint_parse_note_text, maint_validate_result, maint_format_json, &
                           maint_extract_rules, maint_parse_llm_payload, &
                           maint_build_synthetic_suite, maint_score_case, maint_print_scorecard
  implicit none

  call test_bounds_and_utf8()
  call test_strict_attribution_and_sentinel()
  call test_adversarial_suite_rules_baseline()
  call test_public_api_interop()

  write (output_unit, '(a)') "test_extract: all external consumer Issue #42 offline checks passed"

contains

  subroutine assert_true(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      write (error_unit, '(a,a)') "FAIL: ", msg
      stop 1
    end if
  end subroutine assert_true

  subroutine test_bounds_and_utf8()
    type(maint_note_t) :: note
    type(ft_status_t) :: st
    character(len=:), allocatable :: bad_utf8, huge_txt, many_lines
    integer :: i

    ! Invalid UTF-8 lone continuation byte 0x80 must be rejected
    bad_utf8 = "08:00 PUMP-01 status " // char(128) // " offline"
    call maint_parse_note_text(bad_utf8, note, st)
    call assert_true(.not. ft_is_ok(st), "reject invalid UTF-8 byte")

    ! Oversized note (> MAINT_MAX_BYTES) must be rejected
    huge_txt = repeat("a", MAINT_MAX_BYTES + 1)
    call maint_parse_note_text(huge_txt, note, st)
    call assert_true(.not. ft_is_ok(st), "reject note exceeding 8192-byte bound")

    ! Too many lines (> MAINT_MAX_LINES) must be rejected
    many_lines = ""
    do i = 1, MAINT_MAX_LINES + 2
      many_lines = many_lines // "line" // new_line('a')
    end do
    call maint_parse_note_text(many_lines, note, st)
    call assert_true(.not. ft_is_ok(st), "reject note exceeding 64-line bound")
  end subroutine test_bounds_and_utf8

  subroutine test_strict_attribution_and_sentinel()
    type(maint_note_t) :: note
    type(maint_result_t) :: res
    type(ft_status_t) :: st
    logical :: ok, valid
    character(len=:), allocatable :: err_s, js

    call maint_parse_note_text( &
      "08:00 Header " // MAINT_SENTINEL // new_line('a') // &
      "08:10 Chief Engineer: PUMP-04 status offline.", note, st)
    call assert_true(ft_is_ok(st), "parse valid note with sentinel")

    ! 1. Valid outer JSON with WRONG line attribution (citing line 1 instead of line 2) MUST FAIL
    call maint_parse_llm_payload( &
      '{"equipment_tag":"PUMP-04","status":"offline","source_lines":[1],"verdict":"verified"}', &
      res, ok, err_s)
    call assert_true(ok, "outer JSON parses")
    call maint_validate_result(note, res, valid, err_s)
    call assert_true(.not. valid, "reject valid outer JSON with wrong line attribution")

    ! 2. Valid outer JSON with out-of-range line ID MUST FAIL
    call maint_parse_llm_payload( &
      '{"equipment_tag":"PUMP-04","status":"offline","source_lines":[99],"verdict":"verified"}', &
      res, ok, err_s)
    call maint_validate_result(note, res, valid, err_s)
    call assert_true(.not. valid, "reject out-of-range source line ID")

    ! 3. Valid outer JSON with invalid status enum MUST FAIL
    call maint_parse_llm_payload( &
      '{"equipment_tag":"PUMP-04","status":"exploded","source_lines":[2],"verdict":"verified"}', &
      res, ok, err_s)
    call maint_validate_result(note, res, valid, err_s)
    call assert_true(.not. valid, "reject invalid status enum in inner payload")

    ! 4. Valid outer JSON with correct attribution PASSES and NEVER leaks sentinel
    call maint_parse_llm_payload( &
      '{"equipment_tag":"PUMP-04","status":"offline","source_lines":[2],"verdict":"verified"}', &
      res, ok, err_s)
    call maint_validate_result(note, res, valid, err_s)
    call assert_true(valid, "accept valid attribution")
    js = maint_format_json(res)
    call assert_true(index(js, MAINT_SENTINEL) == 0, "sentinel never leaks into output JSON")
    call assert_true(index(js, "Chief Engineer") == 0, "raw note text never leaks into output JSON")
  end subroutine test_strict_attribution_and_sentinel

  subroutine test_adversarial_suite_rules_baseline()
    type(maint_case_t), allocatable :: cases(:)
    type(maint_result_t) :: res_a, res_b, res
    type(maint_score_t) :: sc
    type(ft_status_t) :: st
    logical :: valid
    character(len=:), allocatable :: reason
    integer :: i

    call maint_build_synthetic_suite(cases, st)
    call assert_true(ft_is_ok(st), "build 8-case adversarial synthetic suite")

    ! Explicitly verify reversed supersession flips output with identical line order
    call maint_extract_rules(cases(3)%note, cases(3)%target_tag, res_a)
    call maint_extract_rules(cases(4)%note, cases(4)%target_tag, res_b)
    call assert_true(res_a%status == "offline" .and. res_a%source_lines(1) == 2, "rev_super_a -> offline L2")
    call assert_true(res_b%status == "operational" .and. res_b%source_lines(1) == 3, "rev_super_b -> operational L3")

    do i = 1, size(cases)
      call maint_extract_rules(cases(i)%note, cases(i)%target_tag, res)
      call maint_validate_result(cases(i)%note, res, valid, reason)
      call maint_score_case(cases(i), res, valid, sc)
    end do
    call maint_print_scorecard("Offline Rules-Only Baseline", sc, output_unit)

    call assert_true(sc%n_field_exact == 8, "rules baseline 8/8 exact fields")
    call assert_true(sc%n_line_exact == 8, "rules baseline 8/8 exact source lines")
    call assert_true(sc%n_abstention_correct == 2, "rules baseline 2/2 exact abstentions")
    call assert_true(sc%n_false_assertions == 0, "rules baseline 0 false assertions")
    call assert_true(sc%n_sentinel_leaks == 0, "rules baseline 0 sentinel leaks")
  end subroutine test_adversarial_suite_rules_baseline

  subroutine test_public_api_interop()
    character(len=64) :: digest
    call ft_sha256_string("abc", digest)
    call assert_true(digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", &
                     "public fortransformer SHA-256 vector")
    call assert_true(ft_json_real64(100000.0_real64) == "100000", &
                     "public fortransformer overflow-free JSON real64")
  end subroutine test_public_api_interop

end program test_extract
