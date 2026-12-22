!> Offline tests for the pure-Fortran Agentic Harness, Context Manager,
!> Scientific Calculator, Sandboxed Tools, and Eval Runner (Phase D2).
program test_agent
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_status_t, ft_is_ok, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_rng_t, ft_rng_seed, &
                            ft_sampler_params_t, ft_sampler_default, &
                            FT_CHAT_AUTO, ft_context_t, ft_tool_call_t, &
                            ft_agent_result_t, ft_calc_eval, &
                            ft_context_init, ft_context_add_msg, &
                            ft_context_set_memory, ft_context_get_memory, &
                            ft_context_render_tokens, ft_context_meter, &
                            ft_parse_tool_call, ft_agent_exec_tool, &
                            ft_agent_run, ft_print_agent_report
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  implicit none

  call test_scientific_calculator()
  call test_tool_parser_and_sandbox()
  call test_context_compaction_and_agent_loop()

  print '(a)', "test_agent: all calculator, context compaction, tool sandbox, and agent harness checks passed"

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
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_context_t) :: ctx
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_agent_result_t) :: ares
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)
    logical :: compacted, ok
    character(len=64) :: meter
    integer :: su

    call ft_gen_synthetic_qwen2_gguf(Q_PATH, 1, 64, 4, 2, 128, 256, .true., st)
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

    ! End-to-end agent run on synthetic offline Qwen2
    call ft_context_init(ctx, "Sys")
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    call ft_rng_seed(rng, 42_int64)
    call ft_agent_run(m, kv, ws, ctx, "hello", 2, 6, sp, rng, ares, st, use_par=.true.)
    if (.not. ft_is_ok(st) .or. ares%n_steps < 1) error stop "FAIL: ft_agent_run offline"

    open (newunit=su, status="scratch")
    call ft_print_agent_report(m%hp%name, ares, su)
    close (su)

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(Q_PATH)
  end subroutine test_context_compaction_and_agent_loop

end program test_agent
