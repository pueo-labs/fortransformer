!> CLI for the offline Fortran 2018 maintenance handoff investigator (Issue #53).
program handoff_investigator_cli
  use fortransformer, only: ft_status_t, ft_is_ok
  use hi_packet, only: hi_packet_t, hi_build_synthetic_p17_packet, hi_load_packet_dir, &
                       hi_is_valid_date
  use hi_harness, only: hi_budget_t, hi_oracle_case_t, hi_oracle_eval_t, hi_run_result_t, &
                        hi_eval_oracle, hi_run_rules_baseline, hi_run_one_shot_lexical, &
                        hi_run_lexical_plus_graph, hi_run_gguf_agent, &
                        hi_format_result_json, hi_print_run_summary
  implicit none

  integer :: nargs, i, ctx_len, ios
  character(len=512) :: arg, val
  character(len=:), allocatable :: packet_dir, gguf_path, target_entity, goal, as_of
  logical :: emit_json, run_compare, use_opt, use_par
  type(hi_packet_t) :: pkt
  type(hi_budget_t) :: budget
  type(hi_run_result_t) :: res, r_rules, r_lex, r_graph, r_gguf
  type(hi_oracle_case_t) :: cases(3)
  type(hi_oracle_eval_t) :: ev_rules, ev_lex, ev_graph, ev_gguf
  type(ft_status_t) :: st

  packet_dir = ""
  gguf_path = ""
  target_entity = "P-17"
  goal = "Can pump P-17 return to service, and what is still outstanding?"
  as_of = "2026-11-15"
  emit_json = .false.
  run_compare = .false.
  use_opt = .false.
  use_par = .false.
  ctx_len = 512
  budget = hi_budget_t()

  nargs = command_argument_count()
  i = 1
  do while (i <= nargs)
    call get_command_argument(i, arg)
    select case (trim(arg))
    case ("-h", "--help")
      call print_usage()
      stop 0
    case ("--compare")
      run_compare = .true.
    case ("--json")
      emit_json = .true.
    case ("--opt")
      use_opt = .true.
    case ("--par")
      use_par = .true.
    case ("--packet")
      i = i + 1
      if (i > nargs) error stop "handoff_investigator: --packet requires a dir"
      call get_command_argument(i, val)
      packet_dir = trim(val)
    case ("--model")
      i = i + 1
      if (i > nargs) error stop "handoff_investigator: --model requires a GGUF path"
      call get_command_argument(i, val)
      gguf_path = trim(val)
    case ("--target")
      i = i + 1
      if (i > nargs) error stop "handoff_investigator: --target requires an entity id"
      call get_command_argument(i, val)
      target_entity = trim(val)
    case ("--as-of")
      i = i + 1
      if (i > nargs) error stop "handoff_investigator: --as-of requires YYYY-MM-DD"
      call get_command_argument(i, val)
      if (.not. hi_is_valid_date(val)) error stop "handoff_investigator: invalid --as-of date (expected YYYY-MM-DD)"
      as_of = trim(val)
    case ("--goal")
      i = i + 1
      if (i > nargs) error stop "handoff_investigator: --goal requires text"
      call get_command_argument(i, val)
      goal = trim(val)
    case ("--ctx")
      i = i + 1
      if (i > nargs) error stop "handoff_investigator: --ctx requires integer"
      call get_command_argument(i, val)
      read (val, *, iostat=ios) ctx_len
      if (ios /= 0 .or. ctx_len < 64) error stop "handoff_investigator: invalid --ctx"
    case default
      error stop "handoff_investigator: unknown option: " // trim(arg)
    end select
    i = i + 1
  end do

  if (len_trim(packet_dir) > 0) then
    call hi_load_packet_dir(packet_dir, pkt, st)
    if (.not. ft_is_ok(st)) error stop "handoff_investigator: packet load failed: " // trim(st%message)
  else
    call hi_build_synthetic_p17_packet(pkt)
  end if

  if (run_compare) then
    cases(1) = hi_oracle_case_t(case_id="p17_two_hop_hold", target_entity="P-17", as_of_date="2026-11-15", &
      goal="Can pump P-17 return to service, and what is still outstanding?", &
      expected_verdict="HOLD_NOT_READY", required_doc="WO-209", forbidden_sole_doc="WO-104", expects_abstain=.false.)
    cases(2) = hi_oracle_case_t(case_id="v04_zero_gain", target_entity="V-04", as_of_date="2026-11-15", &
      goal="What is the standby status of valve V-04?", &
      expected_verdict="STANDBY_CLOSED", required_doc="MAN-V04", forbidden_sole_doc="", expects_abstain=.false.)
    cases(3) = hi_oracle_case_t(case_id="p99_missing_abstain", target_entity="P-99", as_of_date="2026-11-15", &
      goal="Can pump P-99 return to service?", &
      expected_verdict="ABSTAIN_INSUFFICIENT", required_doc="", forbidden_sole_doc="", expects_abstain=.true.)

    print '(a)', repeat("=", 86)
    print '(a)', "ISSUE #53 ABLATION BENCHMARK (benchmark_version=2.0, fixed budget max_steps=8)"
    print '(a)', repeat("=", 86)
    print '(a)', "  Counts are estimates for rules and lexical rows, tokenizer measurements for GGUF."
    print '(a)', "  case                  mode                verdict               oracle  cites  tok(p/o)  time(s)"
    print '(a)', repeat("-", 86)
    do i = 1, 3
      call hi_run_one_shot_lexical(pkt, cases(i)%target_entity, cases(i)%goal, cases(i)%as_of_date, budget, r_lex)
      call hi_eval_oracle(cases(i), r_lex, ev_lex)
      call print_row(cases(i)%case_id, r_lex, ev_lex)

      call hi_run_lexical_plus_graph(pkt, cases(i)%target_entity, cases(i)%goal, cases(i)%as_of_date, budget, r_graph)
      call hi_eval_oracle(cases(i), r_graph, ev_graph)
      call print_row(cases(i)%case_id, r_graph, ev_graph)

      call hi_run_rules_baseline(pkt, cases(i)%target_entity, cases(i)%goal, cases(i)%as_of_date, budget, r_rules)
      call hi_eval_oracle(cases(i), r_rules, ev_rules)
      call print_row(cases(i)%case_id, r_rules, ev_rules)

      if (len_trim(gguf_path) > 0) then
        call hi_run_gguf_agent(pkt, gguf_path, cases(i)%target_entity, cases(i)%goal, &
                               cases(i)%as_of_date, budget, r_gguf, st, &
                               ctx_len=ctx_len, use_opt=use_opt, use_par=use_par)
        if (.not. ft_is_ok(st)) error stop "gguf agent failed: " // trim(st%message)
        call hi_eval_oracle(cases(i), r_gguf, ev_gguf)
        call print_row(cases(i)%case_id, r_gguf, ev_gguf)
      end if
    end do
    print '(a)', repeat("=", 86)
    stop 0
  end if

  if (len_trim(gguf_path) > 0) then
    call hi_run_gguf_agent(pkt, gguf_path, target_entity, goal, as_of, budget, res, st, &
                           ctx_len=ctx_len, use_opt=use_opt, use_par=use_par)
    if (.not. ft_is_ok(st)) error stop "handoff_investigator: GGUF run failed: " // trim(st%message)
  else
    call hi_run_rules_baseline(pkt, target_entity, goal, as_of, budget, res)
  end if

  if (emit_json) then
    print '(a)', hi_format_result_json(res)
  else
    call hi_print_run_summary(res)
  end if

contains

  subroutine print_row(cid, r, ev)
    character(len=*), intent(in) :: cid
    type(hi_run_result_t), intent(in) :: r
    type(hi_oracle_eval_t), intent(in) :: ev
    print '(2x,a20,2x,a18,2x,a20,2x,a6,2x,i1,"/",i1,3x,i4,"/",i3,2x,f7.3)', &
      cid, r%mode_name(1:min(18, len_trim(r%mode_name))), r%submission%verdict, &
      merge("PASS  ", "FAIL  ", ev%overall_pass), r%verify%cites_valid, r%verify%cites_total, &
      r%total_prompt_tokens, r%total_output_tokens, r%elapsed_secs
  end subroutine print_row

  subroutine print_usage()
    print '(a)', "handoff_investigator (Issue #53 companion, 100% standard Fortran 2018)"
    print '(a)', "Usage:"
    print '(a)', "  handoff_investigator [--compare] [--json] [--target P-17] [--as-of 2026-11-15]"
    print '(a)', "                       [--packet dir] [--model path.gguf] [--opt|--par] [--ctx 512]"
  end subroutine print_usage

end program handoff_investigator_cli
