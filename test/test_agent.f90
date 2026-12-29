!> Offline tests for the pure-Fortran Agentic Harness, Context Manager,
!> Scientific Calculator, Sandboxed Tools, Stop Reasons, Unified Tool Registry,
!> and Eval Runner.
module ft_test_agent_helpers
  use fortransformer, only: int32, real64, ft_status_t, ft_status_ok, ft_context_t, &
                            ft_gen_stats_t, ft_json_extract_string
  implicit none
  private

  public :: scenario_id, saw_error_obs, cancel_on_first_token, scripted_step_reply, &
            custom_signal_rms, custom_agent_only, custom_mcp_only

  integer, save :: scenario_id = 0
  integer, save :: saw_error_obs = 0

contains

  subroutine cancel_on_first_token(tok_id, piece, cancel)
    integer(int32), intent(in) :: tok_id
    character(len=*), intent(in) :: piece
    logical, intent(inout) :: cancel
    if (tok_id >= -1_int32 .and. len(piece) >= 0) cancel = .true.
  end subroutine cancel_on_first_token

  subroutine scripted_step_reply(step, ctx, reply_text, gstats, status)
    integer, intent(in) :: step
    type(ft_context_t), intent(in) :: ctx
    character(len=:), allocatable, intent(out) :: reply_text
    type(ft_gen_stats_t), intent(out) :: gstats
    type(ft_status_t), intent(out) :: status

    gstats = ft_gen_stats_t()
    gstats%n_prompt = 8
    gstats%n_generated = 4
    status = ft_status_ok()

    if (ctx%n_msgs > 0) then
      if (index(ctx%msgs(ctx%n_msgs)%content, "<tool_response>") > 0 .and. &
          index(ctx%msgs(ctx%n_msgs)%content, "error:") > 0) then
        saw_error_obs = saw_error_obs + 1
      end if
    end if

    select case (scenario_id)
    case (1)
      ! Repeated malformed calls (missing name, non-JSON, empty body)
      select case (step)
      case (1)
        reply_text = '<tool_call>{"arguments":{"expr":"2+2"}}</tool_call>'
      case (2)
        reply_text = '<tool_call>not valid json</tool_call>'
      case default
        reply_text = '<tool_call></tool_call>'
      end select
      gstats%stopped_by_seq = .true.
    case (2)
      ! Malformed call followed by recovery to a plain answer
      if (step == 1) then
        reply_text = '<tool_call>{"name":"calculator","arguments":{"expr":"2+2"</tool_call>'
        gstats%stopped_by_seq = .true.
      else
        reply_text = "Recovered answer: 4"
        gstats%stopped_by_eog = .true.
      end if
    case (3)
      ! Repeated truncated calls (missing closing </tool_call>)
      reply_text = '<tool_call>{"name":"calculator","arguments":{"expr":"6*7"}'
    case (4)
      ! Truncated call -> valid calculator call -> final answer
      select case (step)
      case (1)
        reply_text = '<tool_call>{"name":"calculator","arguments":{"expr":"6*7"}'
      case (2)
        reply_text = '<tool_call>{"name":"calculator","arguments":{"expr":"6*7"}}</tool_call>'
        gstats%stopped_by_seq = .true.
      case default
        if (ctx%n_msgs > 0 .and. index(ctx%msgs(ctx%n_msgs)%content, "42") > 0) then
          reply_text = "42"
        else
          reply_text = "missing tool result"
        end if
        gstats%stopped_by_eog = .true.
      end select
    case (5)
      ! Repeated tool execution failures (unknown tool and division by zero)
      if (step == 2) then
        reply_text = '<tool_call>{"name":"calculator","arguments":{"expr":"1/0"}}</tool_call>'
      else
        reply_text = '<tool_call>{"name":"no_such_tool","arguments":{}}</tool_call>'
      end if
      gstats%stopped_by_seq = .true.
    case (6)
      ! Valid tool calls every step until max_steps is reached
      reply_text = '<tool_call>{"name":"calculator","arguments":{"expr":"1+1"}}</tool_call>'
      gstats%stopped_by_seq = .true.
    case (7)
      ! Custom host tool call -> final answer citing custom tool output
      if (step == 1) then
        reply_text = '<tool_call>{"name":"signal_rms","arguments":{"name":"sensor_a"}}</tool_call>'
        gstats%stopped_by_seq = .true.
      else
        if (ctx%n_msgs > 0 .and. index(ctx%msgs(ctx%n_msgs)%content, "sensor_a:rms=1.7321") > 0) then
          reply_text = "RMS for sensor_a is 1.7321"
        else
          reply_text = "custom tool output missing"
        end if
        gstats%stopped_by_eog = .true.
      end if
    case default
      reply_text = "default answer"
      gstats%stopped_by_eog = .true.
    end select
  end subroutine scripted_step_reply

  subroutine custom_signal_rms(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: sensor_name
    logical :: found

    ok = .false.
    call ft_json_extract_string(args_json, "name", sensor_name, found)
    if (.not. found .or. len_trim(sensor_name) == 0) then
      output = "error: missing name"
      return
    end if
    output = trim(sensor_name) // ":rms=1.7321"
    ok = .true.
  end subroutine custom_signal_rms

  subroutine custom_agent_only(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: tag
    logical :: found

    call ft_json_extract_string(args_json, "tag", tag, found)
    if (.not. found) tag = "default"
    output = "agent_note:" // trim(tag)
    ok = .true.
  end subroutine custom_agent_only

  subroutine custom_mcp_only(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: lbl
    logical :: found

    call ft_json_extract_string(args_json, "label", lbl, found)
    if (.not. found) lbl = "ok"
    output = "mcp_pong:" // trim(lbl)
    ok = .true.
  end subroutine custom_mcp_only

end module ft_test_agent_helpers

program test_agent
  use ft_test_agent_helpers, only: scenario_id, saw_error_obs, cancel_on_first_token, &
                                   scripted_step_reply, custom_signal_rms, &
                                   custom_agent_only, custom_mcp_only
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_status_t, ft_is_ok, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_rng_t, ft_rng_seed, &
                            ft_sampler_params_t, ft_sampler_default, &
                            FT_CHAT_AUTO, ft_context_t, ft_tool_call_t, &
                            FT_STOP_NONE, FT_STOP_ANSWERED, FT_STOP_STEP_LIMIT, &
                            FT_STOP_MALFORMED_CALL, FT_STOP_TRUNCATED_CALL, &
                            FT_STOP_TOOL_ERROR, FT_STOP_CONTEXT_FULL, FT_STOP_CANCELLED, &
                            FT_TOOL_SCOPE_AGENT, FT_TOOL_SCOPE_MCP, FT_TOOL_SCOPE_BOTH, &
                            ft_tool_arg_t, ft_tool_registry_t, ft_tool_arg, &
                            ft_tool_registry_init, ft_tool_register, &
                            ft_tool_registry_find, ft_tool_registry_count, &
                            ft_tools_mcp_list_json, &
                            ft_agent_stop_name, ft_agent_format_json, &
                            ft_agent_result_t, ft_eval_case_t, ft_eval_suite_result_t, &
                            ft_calc_eval, ft_context_init, ft_context_add_msg, &
                            ft_context_set_memory, ft_context_get_memory, &
                            ft_context_render_tokens, ft_context_meter, &
                            ft_agent_default_system_prompt, &
                            ft_parse_tool_call, ft_agent_exec_tool, &
                            ft_agent_run, ft_eval_run_suite, &
                            ft_print_agent_report, ft_print_eval_suite_report, &
                            ft_mcp_server_t, ft_mcp_handle_line
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  implicit none

  call test_scientific_calculator()
  call test_tool_parser_and_sandbox()
  call test_context_compaction_and_agent_loop()
  call test_stop_reasons_and_bounded_retry()
  call test_unified_tool_registry_and_mcp()

  print '(a)', &
    "test_agent: all calculator, context compaction, tool sandbox, stop reason, registry, and agent harness checks passed"

contains

  subroutine remove_if_exists(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    logical :: ex

    inquire (file=path, exist=ex)
    if (ex) then
      open (newunit=u, file=path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete")
    end if
  end subroutine remove_if_exists

  subroutine test_scientific_calculator()
    real(real64) :: v
    type(ft_status_t) :: st

    call ft_calc_eval("sqrt(1957^2 + 2026^2)", v, st)
    if (.not. ft_is_ok(st) .or. abs(v - sqrt(1957.0_real64**2 + 2026.0_real64**2)) > 1.0e-11_real64) then
      error stop "FAIL: calc pythagorean"
    end if

    ! Right-associative exponentiation: 2^3^2 = 2^9 = 512
    call ft_calc_eval("2^3^2", v, st)
    if (.not. ft_is_ok(st) .or. abs(v - 512.0_real64) > 1.0e-12_real64) error stop "FAIL: calc right-assoc power"

    call ft_calc_eval("sin(pi/2) + log(e^3) - (-4)*2", v, st)
    if (.not. ft_is_ok(st) .or. abs(v - 12.0_real64) > 1.0e-11_real64) error stop "FAIL: calc trig/log/unary"

    ! Safety guards must return errors cleanly without stopping
    call ft_calc_eval("1 / (5 - 5)", v, st)
    if (ft_is_ok(st)) error stop "FAIL: calc allowed division by zero"
    call ft_calc_eval("sqrt(-9)", v, st)
    if (ft_is_ok(st)) error stop "FAIL: calc allowed sqrt(-9)"
  end subroutine test_scientific_calculator

  subroutine test_tool_parser_and_sandbox()
    character(len=*), parameter :: Q_PATH = "ft_tmp_agent_tok.gguf"
    type(ft_model_t) :: m
    type(ft_context_t) :: ctx
    type(ft_tool_call_t) :: tc
    type(ft_status_t) :: st
    character(len=:), allocatable :: out, mv
    logical :: found, ok

    call ft_gen_synthetic_qwen2_gguf(Q_PATH, 1, 64, 4, 2, 128, 64, .true., st)
    call ft_model_load(Q_PATH, m, st)
    call ft_context_init(ctx)

    ! Parse native <tool_call> JSON and run calculator
    call ft_parse_tool_call( &
      'Let me compute that. <tool_call>{"name":"calculator","arguments":{"expr":"(6*7)^2"}}</tool_call>', &
      tc, found)
    if (.not. found .or. .not. tc%valid .or. tc%name /= "calculator") error stop "FAIL: parse calculator call"
    call ft_agent_exec_tool(tc, ctx, m%tok, out, ok)
    if (.not. ok .or. index(out, "1764") <= 0) error stop "FAIL: exec calculator returned: " // out

    ! Memory store & recall
    call ft_parse_tool_call( &
      '<tool_call>{"name":"memory_store","arguments":{"key":"year","value":"1957"}}</tool_call>', tc, found)
    call ft_agent_exec_tool(tc, ctx, m%tok, out, ok)
    if (.not. ok) error stop "FAIL: memory_store"
    call ft_context_get_memory(ctx, "year", mv, found)
    if (.not. found .or. mv /= "1957") error stop "FAIL: memory_recall mismatch"

    ! Token count tool
    call ft_parse_tool_call( &
      '<tool_call>{"name":"token_count","arguments":{"text":"hello world"}}</tool_call>', tc, found)
    call ft_agent_exec_tool(tc, ctx, m%tok, out, ok)
    if (.not. ok .or. index(out, "tokens") <= 0) error stop "FAIL: token_count tool"

    ! Path traversal guard in read_file must reject ".."
    call ft_parse_tool_call('<think>I could send <tool_call>{"name":"env_info"}</tool_call>, but no.</think>' // &
      '<tool_call>{"name":"token_count","arguments":{"text":"a"}}</tool_call>', tc, found)
    if (.not. found .or. tc%name /= "token_count") error stop "FAIL: a call in a thought was taken"
    call ft_parse_tool_call('<think>Maybe <tool_call>{"name":"env_info"}</tool_call></think>42', tc, found)
    if (found) error stop "FAIL: a call that was only a thought was taken"
    call ft_parse_tool_call('<think>I could send <tool_call>{"name":"env_info"}</tool_call>', tc, found)
    if (found) error stop "FAIL: a call in an unfinished thought was taken"
    call ft_parse_tool_call('<think>a</think><think>b <tool_call>{"name":"env_info"}</tool_call></think>42', tc, found)
    if (found) error stop "FAIL: a call in a second thought was taken"
    call ft_parse_tool_call('<tool_call>{"name":"token_count","text":"a <think>b</think> c"}</tool_call>', tc, found)
    if (.not. found) error stop "FAIL: think tags in an argument hid the call"
    if (tc%arg_text /= "a <think>b</think> c") error stop "FAIL: think tags in an argument changed it"
    call ft_parse_tool_call('<think>b</think><tool_call>{"name":"token_count","text":"</think>"}', tc, found)
    if (.not. found .or. tc%arg_text /= "</think>") error stop "FAIL: a call without an end after a thought"
    if (.not. tc%has_tag .or. .not. tc%truncated .or. tc%valid) then
      error stop "FAIL: truncated call must set has_tag and truncated and clear valid"
    end if

    ! Malformed closed calls must be flagged rather than silently ignored
    call ft_parse_tool_call('<tool_call>{"arguments":{"expr":"2+2"}}</tool_call>', tc, found)
    if (found .or. tc%valid .or. .not. tc%has_tag .or. .not. tc%malformed) then
      error stop "FAIL: missing tool name must be flagged malformed"
    end if
    call ft_parse_tool_call('<tool_call>not json</tool_call>', tc, found)
    if (found .or. tc%valid .or. .not. tc%has_tag .or. .not. tc%malformed) then
      error stop "FAIL: non-JSON call body must be flagged malformed"
    end if
    call ft_parse_tool_call('<tool_call></tool_call>', tc, found)
    if (found .or. tc%valid .or. .not. tc%has_tag .or. .not. tc%malformed) then
      error stop "FAIL: empty tool_call body must be flagged malformed"
    end if
    call ft_parse_tool_call('<tool_call>{"name":"calculator","arguments":{"expr":"1+1"</tool_call>', tc, found)
    if (found .or. tc%valid .or. .not. tc%has_tag .or. .not. tc%malformed) then
      error stop "FAIL: unbalanced JSON inside closed tool_call must be flagged malformed"
    end if

    call ft_parse_tool_call( &
      '<tool_call>{"name":"read_file","arguments":{"path":"../secret.txt"}}</tool_call>', tc, found)
    call ft_agent_exec_tool(tc, ctx, m%tok, out, ok)
    if (ok) error stop "FAIL: read_file allowed path traversal"

    call ft_model_free(m)
    call remove_if_exists(Q_PATH)
  end subroutine test_tool_parser_and_sandbox

  subroutine test_context_compaction_and_agent_loop()
    character(len=*), parameter :: Q_PATH = "ft_tmp_agent_loop.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv, kv_tiny
    type(ft_workspace_t) :: ws
    type(ft_context_t) :: ctx
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_agent_result_t) :: ares
    type(ft_eval_case_t) :: ecases(2)
    type(ft_eval_suite_result_t) :: eres
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)
    character(len=:), allocatable :: js
    logical :: compacted, ok
    character(len=64) :: meter
    integer :: su

    call ft_gen_synthetic_qwen2_gguf(Q_PATH, 1, 64, 4, 2, 128, 2048, .true., st)
    call ft_model_load(Q_PATH, m, st)
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 256, st)
    call ft_workspace_init(ws, m%hp, st, 256)

    ! Context compaction under tight budget must drop earliest turns while keeping pinned memory
    call ft_context_init(ctx, "System.")
    call ft_context_set_memory(ctx, "pin", "keepme", ok)
    call ft_context_add_msg(ctx, "user", "hello world hello world hello world hello world")
    call ft_context_add_msg(ctx, "assistant", "hello world hello world hello world hello world")
    call ft_context_add_msg(ctx, "user", "latest")
    call ft_context_render_tokens(ctx, m%tok, FT_CHAT_AUTO, .false., 64, 16, ids, compacted, st)
    if (.not. ft_is_ok(st) .or. .not. compacted .or. ctx%n_dropped_turns < 1) then
      error stop "FAIL: context compaction did not trigger under tight budget"
    end if
    if (ctx%n_mem /= 1) error stop "FAIL: pinned memory lost during compaction"
    deallocate (ids)

    meter = ft_context_meter(128, 256)
    if (index(meter, "50.0%") <= 0) error stop "FAIL: context meter format"

    ! End-to-end agent run on synthetic offline Qwen2 -> answered
    call ft_context_init(ctx, "Sys")
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    call ft_rng_seed(rng, 42_int64)
    call ft_agent_run(m, kv, ws, ctx, "hello", 2, 6, sp, rng, ares, st, use_par=.true.)
    if (.not. ft_is_ok(st) .or. ares%n_steps < 1) error stop "FAIL: ft_agent_run offline"
    if (ares%stop_reason /= FT_STOP_ANSWERED) error stop "FAIL: expected answered stop reason"
    js = ft_agent_format_json(m%hp%name, "hello", ares)
    if (index(js, '"stop_reason":"answered"') == 0) error stop "FAIL: agent JSON missing answered stop_reason"

    open (newunit=su, status="scratch")
    call ft_print_agent_report(m%hp%name, ares, su)
    close (su)

    ! End-to-end cancellation via on_token callback -> cancelled
    call ft_context_init(ctx, "Sys")
    call ft_rng_seed(rng, 42_int64)
    call ft_agent_run(m, kv, ws, ctx, "hello", 2, 6, sp, rng, ares, st, &
                      use_par=.true., on_token=cancel_on_first_token)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_CANCELLED) then
      error stop "FAIL: expected cancelled stop reason from on_token"
    end if
    if (len(ares%final_answer) /= 0) error stop "FAIL: cancelled run must not return final_answer"
    js = ft_agent_format_json(m%hp%name, "hello", ares)
    if (index(js, '"stop_reason":"cancelled"') == 0) error stop "FAIL: agent JSON missing cancelled stop_reason"

    ! End-to-end context_full when prompt fills tiny KV cache
    call ft_kv_cache_init(kv_tiny, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 12, st)
    call ft_context_init(ctx, "System prompt that is longer than twelve tokens for context full check.")
    call ft_rng_seed(rng, 42_int64)
    call ft_agent_run(m, kv_tiny, ws, ctx, "hello world hello world", 2, 4, sp, rng, ares, st, use_par=.true.)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_CONTEXT_FULL) then
      error stop "FAIL: expected context_full stop reason on tiny KV cache"
    end if
    if (ares%n_steps /= 0 .or. len(ares%final_answer) /= 0) then
      error stop "FAIL: context_full must stop cleanly with empty answer"
    end if
    call ft_kv_cache_free(kv_tiny)

    ! Eval suite tracks stop reasons for both chat and agent cases.
    ! Under tight n_ctx=256, chat answers while the full default agent prompt hits context_full.
    ecases(1)%id = "chat_case"; ecases(1)%prompt = "he"; ecases(1)%expected = "x"; ecases(1)%use_agent = .false.
    ecases(2)%id = "agent_case"; ecases(2)%prompt = "he"; ecases(2)%expected = "x"; ecases(2)%use_agent = .true.
    call ft_rng_seed(rng, 42_int64)
    call ft_eval_run_suite(m, kv, ws, ecases, 4, sp, rng, eres, st, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: ft_eval_run_suite offline"
    if (.not. allocated(eres%stop_reasons) .or. size(eres%stop_reasons) /= 2) then
      error stop "FAIL: eval suite missing stop_reasons"
    end if
    if (eres%stop_reasons(1) /= FT_STOP_ANSWERED .or. eres%stop_reasons(2) /= FT_STOP_CONTEXT_FULL) then
      error stop "FAIL: eval suite tight-ctx stop_reasons mismatch"
    end if
    open (newunit=su, status="scratch")
    call ft_print_eval_suite_report(m%hp%name, ecases, eres, su)
    close (su)

    ! With n_ctx=2048, both chat and full-prompt agent eval cases fit and answer -> answered
    block
      type(ft_kv_cache_t) :: kv_eval
      type(ft_workspace_t) :: ws_eval
      call ft_kv_cache_init(kv_eval, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 2048, st)
      call ft_workspace_init(ws_eval, m%hp, st, 2048)
      call ft_rng_seed(rng, 42_int64)
      call ft_eval_run_suite(m, kv_eval, ws_eval, ecases, 4, sp, rng, eres, st, use_par=.true.)
      if (.not. ft_is_ok(st)) error stop "FAIL: ft_eval_run_suite full ctx"
      if (eres%stop_reasons(1) /= FT_STOP_ANSWERED .or. eres%stop_reasons(2) /= FT_STOP_ANSWERED) then
        error stop "FAIL: eval suite answered stop_reasons mismatch"
      end if
      open (newunit=su, status="scratch")
      call ft_print_eval_suite_report(m%hp%name, ecases, eres, su)
      close (su)
      call ft_workspace_free(ws_eval); call ft_kv_cache_free(kv_eval)
    end block

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(Q_PATH)
  end subroutine test_context_compaction_and_agent_loop

  subroutine test_stop_reasons_and_bounded_retry()
    character(len=*), parameter :: Q_PATH = "ft_tmp_agent_stop.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_context_t) :: ctx
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_agent_result_t) :: ares
    type(ft_status_t) :: st
    integer :: su

    if (ft_agent_stop_name(FT_STOP_NONE) /= "none") error stop "FAIL: stop_name none"
    if (ft_agent_stop_name(FT_STOP_ANSWERED) /= "answered") error stop "FAIL: stop_name answered"
    if (ft_agent_stop_name(FT_STOP_STEP_LIMIT) /= "step_limit") error stop "FAIL: stop_name step_limit"
    if (ft_agent_stop_name(FT_STOP_MALFORMED_CALL) /= "malformed_call") error stop "FAIL: stop_name malformed_call"
    if (ft_agent_stop_name(FT_STOP_TRUNCATED_CALL) /= "truncated_call") error stop "FAIL: stop_name truncated_call"
    if (ft_agent_stop_name(FT_STOP_TOOL_ERROR) /= "tool_error") error stop "FAIL: stop_name tool_error"
    if (ft_agent_stop_name(FT_STOP_CONTEXT_FULL) /= "context_full") error stop "FAIL: stop_name context_full"
    if (ft_agent_stop_name(FT_STOP_CANCELLED) /= "cancelled") error stop "FAIL: stop_name cancelled"

    call ft_gen_synthetic_qwen2_gguf(Q_PATH, 1, 32, 4, 2, 64, 128, .true., st)
    call ft_model_load(Q_PATH, m, st)
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 128, st)
    call ft_workspace_init(ws, m%hp, st, 128)
    sp = ft_sampler_default()
    call ft_rng_seed(rng, 42_int64)

    ! 1. Malformed calls become <tool_response> error observations and stop after 2 retries (step 3)
    scenario_id = 1
    saw_error_obs = 0
    call ft_context_init(ctx)
    call ft_agent_run(m, kv, ws, ctx, "compute", 5, 32, sp, rng, ares, st, &
                      max_call_retries=2, step_reply=scripted_step_reply)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_MALFORMED_CALL) then
      error stop "FAIL: expected malformed_call stop reason"
    end if
    if (ares%n_steps /= 3 .or. ares%n_malformed_calls /= 3 .or. ares%n_tool_calls /= 0) then
      error stop "FAIL: malformed_call retry count mismatch"
    end if
    if (len(ares%final_answer) /= 0) error stop "FAIL: malformed call must never become final_answer"
    if (saw_error_obs /= 2) error stop "FAIL: malformed retries must inject <tool_response> error observations"
    open (newunit=su, status="scratch")
    call ft_print_agent_report(m%hp%name, ares, su)
    close (su)

    ! 2. Malformed call recovers after error observation -> answered
    scenario_id = 2
    saw_error_obs = 0
    call ft_context_init(ctx)
    call ft_agent_run(m, kv, ws, ctx, "compute", 4, 32, sp, rng, ares, st, &
                      step_reply=scripted_step_reply)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_ANSWERED) then
      error stop "FAIL: expected recovery to answered after malformed call"
    end if
    if (ares%n_steps /= 2 .or. ares%n_malformed_calls /= 1 .or. saw_error_obs /= 1) then
      error stop "FAIL: malformed recovery counters mismatch"
    end if
    if (ares%final_answer /= "Recovered answer: 4") error stop "FAIL: malformed recovery final_answer"

    ! 3. Truncated calls never execute tool, inject error observation, and stop after 2 retries
    scenario_id = 3
    saw_error_obs = 0
    call ft_context_init(ctx)
    call ft_agent_run(m, kv, ws, ctx, "compute", 5, 32, sp, rng, ares, st, &
                      max_call_retries=2, step_reply=scripted_step_reply)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_TRUNCATED_CALL) then
      error stop "FAIL: expected truncated_call stop reason"
    end if
    if (ares%n_steps /= 3 .or. ares%n_truncated_calls /= 3 .or. ares%n_tool_calls /= 0) then
      error stop "FAIL: truncated_call retry or execution count mismatch"
    end if
    if (len(ares%final_answer) /= 0) error stop "FAIL: truncated call must never become final_answer"
    if (saw_error_obs /= 2) error stop "FAIL: truncated retries must inject <tool_response> error observations"
    open (newunit=su, status="scratch")
    call ft_print_agent_report(m%hp%name, ares, su)
    close (su)

    ! 4. Truncated call recovers via valid tool call -> answered
    scenario_id = 4
    saw_error_obs = 0
    call ft_context_init(ctx)
    call ft_agent_run(m, kv, ws, ctx, "compute 6*7", 5, 32, sp, rng, ares, st, &
                      step_reply=scripted_step_reply)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_ANSWERED) then
      error stop "FAIL: expected recovery after truncated call"
    end if
    if (ares%n_steps /= 3 .or. ares%n_truncated_calls /= 1 .or. ares%n_tool_calls /= 1 .or. &
        ares%n_tool_ok /= 1 .or. ares%final_answer /= "42") then
      error stop "FAIL: truncated recovery result mismatch"
    end if

    ! 5. Repeated tool execution errors stop with tool_error after bounded retries
    scenario_id = 5
    saw_error_obs = 0
    call ft_context_init(ctx)
    call ft_agent_run(m, kv, ws, ctx, "fail", 5, 32, sp, rng, ares, st, &
                      max_call_retries=2, step_reply=scripted_step_reply)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_TOOL_ERROR) then
      error stop "FAIL: expected tool_error stop reason"
    end if
    if (ares%n_steps /= 3 .or. ares%n_tool_calls /= 3 .or. ares%n_tool_ok /= 0 .or. &
        len(ares%final_answer) /= 0 .or. saw_error_obs /= 2) then
      error stop "FAIL: tool_error retry counters mismatch"
    end if

    ! 6. Exhausting max_steps on valid tool calls stops with step_limit (never returns raw tool call)
    scenario_id = 6
    call ft_context_init(ctx)
    call ft_agent_run(m, kv, ws, ctx, "loop", 2, 32, sp, rng, ares, st, &
                      step_reply=scripted_step_reply)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_STEP_LIMIT) then
      error stop "FAIL: expected step_limit stop reason"
    end if
    if (ares%n_steps /= 2 .or. ares%n_tool_calls /= 2 .or. ares%n_tool_ok /= 2 .or. &
        len(ares%final_answer) /= 0) then
      error stop "FAIL: step_limit counters or final_answer mismatch"
    end if

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(Q_PATH)
  end subroutine test_stop_reasons_and_bounded_retry

  subroutine test_unified_tool_registry_and_mcp()
    character(len=*), parameter :: Q_PATH = "ft_tmp_agent_reg.gguf"
    type(ft_tool_registry_t) :: reg, custom_only
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_context_t) :: ctx
    type(ft_tool_call_t) :: tc
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_agent_result_t) :: ares
    type(ft_mcp_server_t) :: srv
    type(ft_status_t) :: st
    character(len=:), allocatable :: prompt_default, prompt_reg, out_s, mcp_list, reply
    logical :: found, ok, has_reply
    integer :: tidx

    ! Default registry matches built-in counts and byte-exact system prompt
    call ft_tool_registry_init(reg)
    if (ft_tool_registry_count(reg, FT_TOOL_SCOPE_AGENT) /= 10) then
      error stop "FAIL: default registry expected 10 agent tools"
    end if
    if (ft_tool_registry_count(reg, FT_TOOL_SCOPE_MCP) /= 11) then
      error stop "FAIL: default registry expected 11 MCP tools"
    end if
    prompt_default = ft_agent_default_system_prompt()
    prompt_reg = ft_agent_default_system_prompt(reg)
    if (prompt_default /= prompt_reg) then
      error stop "FAIL: default registry system prompt must match built-in prompt exactly"
    end if

    ! Validation guards on ft_tool_register
    call ft_tool_register(reg, "", "empty name", custom_signal_rms, st)
    if (ft_is_ok(st)) error stop "FAIL: empty tool name must be rejected"
    call ft_tool_register(reg, "bad name", "space in name", custom_signal_rms, st)
    if (ft_is_ok(st)) error stop "FAIL: invalid chars in tool name must be rejected"
    call ft_tool_register(reg, "calculator", "dup builtin", custom_signal_rms, st)
    if (ft_is_ok(st)) error stop "FAIL: duplicate built-in name must be rejected"
    call ft_tool_register(reg, "calc", "dup alias", custom_signal_rms, st)
    if (ft_is_ok(st)) error stop "FAIL: duplicate alias must be rejected"
    call ft_tool_register(reg, "bad_scope", "zero scope", custom_signal_rms, st, scope=0_int32)
    if (ft_is_ok(st)) error stop "FAIL: zero scope must be rejected"
    call ft_tool_register(reg, "bad_arg", "empty arg", custom_signal_rms, st, &
                          args=[ft_tool_arg("")])
    if (ft_is_ok(st)) error stop "FAIL: empty arg name must be rejected"

    ! Register custom host tools with different scopes without editing src/engine/
    call ft_tool_register(reg, "signal_rms", "Compute RMS amplitude of an in-memory signal", &
                          custom_signal_rms, st, &
                          args=[ft_tool_arg("name", "string", "sensor name", .true.)], &
                          scope=FT_TOOL_SCOPE_BOTH)
    if (.not. ft_is_ok(st)) error stop "FAIL: register signal_rms: " // st%message

    call ft_tool_register(reg, "agent_only_note", "Agent-only session note", &
                          custom_agent_only, st, &
                          args=[ft_tool_arg("tag", "string")], &
                          scope=FT_TOOL_SCOPE_AGENT)
    if (.not. ft_is_ok(st)) error stop "FAIL: register agent_only_note"

    call ft_tool_register(reg, "mcp_only_ping", "MCP-only diagnostic ping", &
                          custom_mcp_only, st, &
                          args=[ft_tool_arg("label", "string")], &
                          scope=FT_TOOL_SCOPE_MCP)
    if (.not. ft_is_ok(st)) error stop "FAIL: register mcp_only_ping"

    ! Deterministic agent prompt includes agent/both custom tools and excludes MCP-only tools
    prompt_reg = ft_agent_default_system_prompt(reg)
    if (index(prompt_reg, "11. signal_rms:") == 0) error stop "FAIL: signal_rms missing from agent prompt"
    if (index(prompt_reg, "12. agent_only_note:") == 0) error stop "FAIL: agent_only_note missing from agent prompt"
    if (index(prompt_reg, "mcp_only_ping") > 0) error stop "FAIL: mcp_only_ping leaked into agent prompt"
    if (index(prompt_reg, "gguf_info") > 0) error stop "FAIL: gguf_info leaked into agent prompt"

    ! Lookup scope checks
    call ft_tool_registry_find(reg, "signal_rms", tidx, found, scope=FT_TOOL_SCOPE_AGENT)
    if (.not. found) error stop "FAIL: find signal_rms in agent scope"
    call ft_tool_registry_find(reg, "signal_rms", tidx, found, scope=FT_TOOL_SCOPE_MCP)
    if (.not. found) error stop "FAIL: find signal_rms in mcp scope"
    call ft_tool_registry_find(reg, "mcp_only_ping", tidx, found, scope=FT_TOOL_SCOPE_AGENT)
    if (found) error stop "FAIL: mcp_only_ping must not match agent scope"
    call ft_tool_registry_find(reg, "agent_only_note", tidx, found, scope=FT_TOOL_SCOPE_MCP)
    if (found) error stop "FAIL: agent_only_note must not match mcp scope"

    ! Agent dispatch for custom host tools and scope enforcement
    call ft_gen_synthetic_qwen2_gguf(Q_PATH, 1, 32, 4, 2, 64, 128, .true., st)
    call ft_model_load(Q_PATH, m, st)
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 128, st)
    call ft_workspace_init(ws, m%hp, st, 128)
    call ft_context_init(ctx, registry=reg)

    call ft_parse_tool_call('<tool_call>{"name":"agent_only_note","arguments":{"tag":"v1"}}</tool_call>', tc, found)
    call ft_agent_exec_tool(tc, ctx, m%tok, out_s, ok, registry=reg)
    if (.not. ok .or. out_s /= "agent_note:v1") error stop "FAIL: agent_only_note dispatch"

    call ft_parse_tool_call('<tool_call>{"name":"mcp_only_ping","arguments":{"label":"x"}}</tool_call>', tc, found)
    call ft_agent_exec_tool(tc, ctx, m%tok, out_s, ok, registry=reg)
    if (ok .or. index(out_s, "unknown tool") == 0) error stop "FAIL: mcp_only_ping must fail in agent dispatch"

    ! End-to-end ft_agent_run invokes custom host tool signal_rms via registry
    scenario_id = 7
    sp = ft_sampler_default()
    call ft_rng_seed(rng, 42_int64)
    call ft_context_init(ctx, registry=reg)
    call ft_agent_run(m, kv, ws, ctx, "measure sensor_a", 3, 32, sp, rng, ares, st, &
                      registry=reg, step_reply=scripted_step_reply)
    if (.not. ft_is_ok(st) .or. ares%stop_reason /= FT_STOP_ANSWERED) then
      error stop "FAIL: custom tool agent run did not finish answered"
    end if
    if (ares%n_tool_calls /= 1 .or. ares%n_tool_ok /= 1 .or. &
        ares%final_answer /= "RMS for sensor_a is 1.7321") then
      error stop "FAIL: custom tool agent run output mismatch"
    end if

    ! MCP tools/list and tools/call see custom tools from srv%registry AND enforce scopes
    srv%registry = reg
    mcp_list = ft_tools_mcp_list_json(reg)
    if (index(mcp_list, '"signal_rms"') == 0 .or. index(mcp_list, '"mcp_only_ping"') == 0) then
      error stop "FAIL: MCP list JSON missing custom MCP tools"
    end if
    if (index(mcp_list, '"agent_only_note"') > 0 .or. index(mcp_list, '"memory_store"') > 0) then
      error stop "FAIL: agent-only tools leaked into MCP list JSON"
    end if

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":20,"method":"tools/list"}', reply, has_reply)
    if (.not. has_reply .or. index(reply, '"signal_rms"') == 0 .or. &
        index(reply, '"mcp_only_ping"') == 0 .or. index(reply, '"agent_only_note"') > 0) then
      error stop "FAIL: MCP tools/list mismatch with custom registry"
    end if

    ! Argument named "name" must not collide with outer tool "name":"signal_rms"
    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"signal_rms","arguments":{"name":"sensor_a"}}}', &
      reply, has_reply)
    if (.not. has_reply .or. index(reply, "sensor_a:rms=1.7321") == 0 .or. &
        index(reply, '"isError":false') == 0) then
      error stop "FAIL: MCP custom tool dispatch failed: " // reply
    end if

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"signal_rms","arguments":{}}}', &
      reply, has_reply)
    if (.not. has_reply .or. index(reply, '"isError":true') == 0) then
      error stop "FAIL: MCP custom tool error path must set isError:true"
    end if

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"mcp_only_ping","arguments":{"label":"z"}}}', &
      reply, has_reply)
    if (.not. has_reply .or. index(reply, "mcp_pong:z") == 0 .or. index(reply, '"isError":false') == 0) then
      error stop "FAIL: MCP mcp_only_ping dispatch failed"
    end if

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"agent_only_note","arguments":{"tag":"x"}}}', &
      reply, has_reply)
    if (.not. has_reply .or. index(reply, "-32602") == 0) then
      error stop "FAIL: MCP must reject agent-only tool with -32602"
    end if

    ! Host-only empty registry without built-ins works cleanly
    call ft_tool_registry_init(custom_only, include_builtins=.false.)
    call ft_tool_register(custom_only, "signal_rms", "Host-only RMS", custom_signal_rms, st, &
                          args=[ft_tool_arg("name", "string")], scope=FT_TOOL_SCOPE_BOTH)
    if (.not. ft_is_ok(st) .or. ft_tool_registry_count(custom_only) /= 1) then
      error stop "FAIL: host-only registry registration"
    end if
    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":25,"method":"tools/list"}', &
                            reply, has_reply, registry=custom_only)
    if (.not. has_reply .or. index(reply, '"signal_rms"') == 0 .or. index(reply, '"calculator"') > 0) then
      error stop "FAIL: explicit registry override on ft_mcp_handle_line"
    end if

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(Q_PATH)
  end subroutine test_unified_tool_registry_and_mcp

end program test_agent
