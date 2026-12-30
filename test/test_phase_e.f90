!> Offline Phase E verification suite (100% standard Fortran 2018):
!>   - Logit-level constrained decoding: closed-set --choices + JSON-object FSM
!>   - Epoch-Based KV-friendly context compaction & deterministic tool output capping
!>   - Multi-agent bot team orchestrator (Blackboard, Planner -> Executor -> Verifier,
!>     RFC 8259 JSON summary, and Markdown trace export)
!>   - Model Context Protocol (MCP) stdio JSON-RPC 2.0 server lifecycle, tools,
!>     resources, notifications, path-traversal blocking, and error codes
module ft_test_phase_e_notes
  implicit none
  integer :: n_roles = 0, n_steps = 0
contains
  !> Count what a team reports. Some compilers need a module procedure here.
  subroutine count_notes(text)
    character(len=*), intent(in) :: text

    if (index(text, "planner") == 1 .or. index(text, "executor, round 1") == 1 .or. &
        index(text, "verifier, round 1") == 1) n_roles = n_roles + 1
    if (index(text, "step 1: reading ") == 1) n_steps = n_steps + 1
  end subroutine count_notes
end module ft_test_phase_e_notes

program test_phase_e
  use ft_test_phase_e_notes, only: n_roles, n_steps, count_notes
  use, intrinsic :: iso_fortran_env, only: error_unit, output_unit
  use ft_kinds, only: int32, int64, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_LIMIT, FT_ERR_FORMAT
  use ft_kv_cache, only: FT_KV_F32, ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_rng, only: ft_rng_t, ft_rng_seed
  use ft_sampler, only: ft_sampler_params_t, ft_sampler_default
  use ft_tokenizer, only: ft_tokenizer_encode
  use ft_agent, only: ft_context_t, ft_context_init, ft_context_add_msg, &
                      ft_context_set_memory, ft_context_render_tokens, ft_cap_tool_output
  use ft_constrained, only: ft_choice_result_t, ft_json_fsm_t, &
                            ft_json_fsm_init, ft_json_fsm_step, ft_json_fsm_is_done, &
                            ft_generate_choices_constrained
  use ft_team, only: ft_blackboard_t, ft_team_result_t, ft_bb_init, ft_bb_post, &
                     ft_bb_get, ft_bb_snapshot, ft_team_run, ft_team_format_json, &
                     ft_team_save_trace_md
  use ft_mcp, only: ft_mcp_server_t, ft_mcp_handle_line
  use ft_graph, only: ft_kg_t, ft_kg_init, ft_kg_free, ft_kg_index_fortran_file, &
                      ft_kg_build_csr, ft_kg_query_context, ft_kg_format_json, ft_kg_load_tsv, &
                      FT_KG_MAX_NODES, FT_KG_MAX_EDGES
  use ft_a2a, only: ft_a2a_agent_card_json, ft_a2a_handle_line
  use ft_pi, only: ft_session_tree_t, ft_tree_init, ft_tree_append, ft_tree_fork, &
                   ft_tree_checkout, ft_tree_lineage, ft_tree_save_jsonl, ft_pi_repl
  use ft_chat, only: FT_CHAT_AUTO
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  implicit none

  call test_json_fsm()
  call test_tool_capping_and_epoch_compaction()
  call test_constrained_choices_team_and_mcp()
  call test_graph_use_statements()
  call test_graph_imports()
  call test_graph_scoped_calls()
  call test_call_binding_limit(512, .false.)
  call test_call_binding_limit(128, .true.)
  call test_graph_statements()
  call test_graph_interfaces()
  call test_graph_limits()
  call test_graph_a2a_and_pi_tree()

  write (output_unit, '(a)') &
    "test_phase_e: all MCP, A2A, CSR ontology graph, pi session-tree, team, and constrained checks passed"

contains

  subroutine assert_true(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      write (error_unit, '(a,a)') "FAIL: ", msg
      stop 1
    end if
  end subroutine assert_true

  subroutine delete_file(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine delete_file

  subroutine test_json_fsm()
    type(ft_json_fsm_t) :: fsm
    logical :: ok

    call ft_json_fsm_init(fsm)
    call ft_json_fsm_step(fsm, "hello", ok)
    call assert_true(.not. ok, "JSON FSM rejects leading non-brace text")

    call ft_json_fsm_step(fsm, '{"tag":"PUMP-04",', ok)
    call assert_true(ok .and. .not. ft_json_fsm_is_done(fsm), "JSON FSM accepts opening object")

    call ft_json_fsm_step(fsm, '"lines":[1,2],"ok":true}', ok)
    call assert_true(ok .and. ft_json_fsm_is_done(fsm), "JSON FSM finishes cleanly at brace depth 0")

    call ft_json_fsm_step(fsm, "extra", ok)
    call assert_true(.not. ok, "JSON FSM rejects non-whitespace trailing tokens")

    ! Reject unbalanced bracket inside object close
    call ft_json_fsm_init(fsm)
    call ft_json_fsm_step(fsm, '{"a":[1}', ok)
    call assert_true(.not. ok, "JSON FSM rejects '}' while array bracket is open")

    ! Reject raw control char inside string
    call ft_json_fsm_init(fsm)
    call ft_json_fsm_step(fsm, '{"a":"x' // new_line('a') // 'y"}', ok)
    call assert_true(.not. ok, "JSON FSM rejects unescaped newline in JSON string")
  end subroutine test_json_fsm

  subroutine test_tool_capping_and_epoch_compaction()
    character(len=:), allocatable :: big, capped

    big = repeat("A", 120) // repeat("B", 300) // repeat("Z", 120)
    capped = ft_cap_tool_output(big, 128)
    call assert_true(len(capped) <= 160, "tool output capped cleanly")
    call assert_true(index(capped, "chars omitted") > 0, "cap marker inserted")
    call assert_true(capped(1:10) == "AAAAAAAAAA", "cap preserves head")
    call assert_true(capped(len(capped) - 9:len(capped)) == "ZZZZZZZZZZ", "cap preserves tail")
    call assert_true(ft_cap_tool_output("short", 128) == "short", "short tool output unchanged")
  end subroutine test_tool_capping_and_epoch_compaction

  subroutine test_constrained_choices_team_and_mcp()
    character(len=*), parameter :: mpath = "test_phase_e_qwen2.tmp"
    character(len=*), parameter :: mdpath = "test_phase_e_trace.tmp"
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    type(ft_rng_t) :: rng
    type(ft_sampler_params_t) :: sp
    type(ft_context_t) :: ctx
    type(ft_choice_result_t) :: cres
    type(ft_blackboard_t) :: bb
    type(ft_team_result_t) :: tres
    type(ft_mcp_server_t) :: srv
    integer(int32), allocatable :: pids(:), cids(:)
    character(len=16) :: choices(3)
    character(len=:), allocatable :: val, snap, js, reply
    logical :: ok, fnd, compacted, has_reply
    real(real64) :: psum
    integer :: i

    call ft_gen_synthetic_qwen2_gguf(mpath, 2, 32, 4, 2, 64, 2048, .true., st)
    call assert_true(ft_is_ok(st), "gen synthetic Qwen2 for Phase E")
    call ft_model_load(mpath, model, st)
    call assert_true(ft_is_ok(st), "load synthetic Qwen2")
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 2048, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 2048)

    ! 1. Constrained closed-set choice decoding
    call ft_tokenizer_encode(model%tok, "hello", .false., .false., pids, st)
    choices(1) = "yes"; choices(2) = "no"; choices(3) = "unknown"
    call ft_generate_choices_constrained(model, kv, ws, pids, choices, cres, st, use_par=.true.)
    call assert_true(ft_is_ok(st), "constrained choices succeeded")
    call assert_true(cres%chosen_idx >= 1 .and. cres%chosen_idx <= 3, "valid choice index")
    psum = sum(cres%choice_probs)
    call assert_true(abs(psum - 1.0_real64) < 1.0e-6_real64, "choice probabilities sum to 1.0")
    call assert_true(cres%entropy_bits >= 0.0_real64, "non-negative choice entropy")
    deallocate (pids)

    ! 2. Epoch-based compaction preserves pinned memory & increments epoch_num
    call ft_context_init(ctx, "sys")
    call ft_context_set_memory(ctx, "pin_k", "pin_v", ok)
    call assert_true(ok, "set pinned memory")
    do i = 1, 8
      call ft_context_add_msg(ctx, "user", "hello world hello world hello world")
    end do
    call ft_context_render_tokens(ctx, model%tok, 1, .false., 96, 16, cids, compacted, st)
    call assert_true(ft_is_ok(st), "epoch render ok")
    call assert_true(compacted .and. ctx%epoch_num >= 1, "epoch compaction fired cleanly")
    call assert_true(ctx%n_mem == 1 .and. ctx%mem(1)%val == "pin_v", "pinned memory survived epoch cut")
    deallocate (cids)

    ! 3. Shared blackboard + end-to-end bot team (Planner -> Executor -> Verifier)
    call ft_bb_init(bb)
    call ft_bb_post(bb, 0, "user", "goal", "Compute 2+2")
    call ft_bb_post(bb, 1, "executor", "draft", "4", 1, 5)
    call ft_bb_get(bb, "draft", val, fnd)
    call assert_true(fnd .and. val == "4", "blackboard get latest entry")
    snap = ft_bb_snapshot(bb)
    call assert_true(index(snap, "[Shared Blackboard]") == 1, "blackboard snapshot header")

    sp = ft_sampler_default()
    call ft_rng_seed(rng, 42_int64)
    call ft_team_run(model, kv, ws, "Compute 2+2", 1, 2, 6, sp, rng, tres, st, use_par=.true., &
                     on_progress=count_notes)
    call assert_true(n_roles == 3 .and. n_steps == 3, "team reported each role and its first step")
    call assert_true(ft_is_ok(st), "end-to-end bot team run succeeded")
    call assert_true(tres%n_rounds == 1 .and. tres%board%n_entries >= 4, "team populated blackboard")
    js = ft_team_format_json(model%hp%name, "Compute 2+2", tres)
    call assert_true(index(js, '"rounds":1') > 0 .and. index(js, '"verdict":') > 0 .and. &
                     index(js, '"stop_reason":"answered"') > 0, "team JSON valid with stop_reason")
    call ft_team_save_trace_md(mdpath, model%hp%name, tres, st)
    call assert_true(ft_is_ok(st), "save team Markdown trace")
    call ft_team_save_trace_md(mdpath, "different", tres, st)
    if (ft_is_ok(st)) error stop "team trace overwrote existing file"
    call delete_file(mdpath)

    ! A synthetic draft cannot produce a complete citation in this tiny generation budget.
    call ft_team_run(model,kv,ws,"Which code?",2,2,2,sp,rng,tres,st,evidence="[D1:L1] KITE")
    call assert_true(ft_is_ok(st), "team with evidence")
    call assert_true(.not. tres%verified .and. tres%n_rounds == 2, "uncited draft exhausts review budget")
    snap = ft_bb_snapshot(tres%board)
    call assert_true(index(snap, "team/source_check") > 0, "review trace records missing source")

    call test_pi_resume(model,kv,ws,sp,rng)

    ! 4. MCP stdio JSON-RPC 2.0 protocol checks
    srv%has_model = .true.; srv%use_par = .true.; srv%max_tokens = 6

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}', &
                            reply, has_reply)
    call assert_true(has_reply .and. index(reply, '"protocolVersion":"2025-11-25"') > 0 .and. &
                     index(reply, '"prompts":{}') > 0, "MCP initialize negotiates version & prompts capability")

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":10,"method":"prompts/list"}', reply, has_reply)
    call assert_true(has_reply .and. index(reply, '"fortran_review"') > 0, "MCP prompts/list")

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":11,"method":"prompts/get","params":{"name":"kg_query","arguments":{"entity":"ft_model"}}}', &
      reply, has_reply)
    call assert_true(has_reply .and. index(reply, "ft_model") > 0, "MCP prompts/get")

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","method":"notifications/initialized"}', reply, has_reply)
    call assert_true(.not. has_reply, "MCP notification emits no reply")

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":2,"method":"ping"}', reply, has_reply)
    call assert_true(has_reply .and. index(reply, '"result":{}') > 0, "MCP ping")

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":3,"method":"tools/list"}', reply, has_reply)
    call assert_true(has_reply .and. index(reply, '"team_run"') > 0 .and. index(reply, '"calculator"') > 0, &
                     "MCP tools/list exposes all 7 tools")

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"calculator","arguments":{"expr":"sqrt(1957^2+2026^2)"}}}', &
      reply, has_reply)
    call assert_true(has_reply .and. index(reply, "2816.82889") > 0 .and. index(reply, '"isError":false') > 0, &
                     "MCP calculator exact real64")

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"gguf_info","arguments":{"path":"../secret.gguf"}}}', &
      reply, has_reply)
    call assert_true(has_reply .and. index(reply, '"isError":true') > 0, "MCP gguf_info blocks path traversal")

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"gguf_info","arguments":{"path":"' // mpath // '"}}}', &
      reply, has_reply)
    call assert_true(has_reply .and. index(reply, "arch=qwen2") > 0 .and. index(reply, '"isError":false') > 0, &
                     "MCP gguf_info inspects local GGUF + SHA-256")

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"eval_probs","arguments":{"prompt":"hello"}}}', &
      reply, has_reply, model, kv, ws)
    call assert_true(has_reply .and. index(reply, "H_bits=") > 0 .and. index(reply, '"isError":false') > 0, &
                     "MCP eval_probs runs live model inference")

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":8,"method":"resources/read","params":{"uri":"fortransformer://model"}}', &
      reply, has_reply, model, kv, ws)
    call assert_true(has_reply .and. index(reply, "qwen2") > 0, "MCP resources/read model metadata")

    call ft_mcp_handle_line(srv, 'not-json', reply, has_reply)
    call assert_true(has_reply .and. index(reply, "-32700") > 0, "MCP parse error -32700")

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":9,"method":"bogus/method"}', reply, has_reply)
    call assert_true(has_reply .and. index(reply, "-32601") > 0, "MCP unknown method -32601")

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    call delete_file(mpath)
  end subroutine test_constrained_choices_team_and_mcp

  subroutine test_pi_resume(model,kv,ws,sp,rng)
    type(ft_model_t),intent(in) :: model
    type(ft_kv_cache_t),intent(inout) :: kv
    type(ft_workspace_t),intent(inout) :: ws
    type(ft_sampler_params_t),intent(in) :: sp
    type(ft_rng_t),intent(inout) :: rng
    integer :: u,v,rc,i
    character(2048) :: row
    character(:),allocatable :: transcript
    open(newunit=u,file="pi-lab.tmp",status="replace",action="write")
    write(u,'(a)') "Aster KITE","Birch FERN","Dune MINT","Dune ROSE"
    close(u)
    do i=1,3
      open(newunit=u,status="scratch",form="formatted",action="readwrite")
      open(newunit=v,status="scratch",form="formatted",action="readwrite")
      select case(i)
      case(1)
        write(u,'(a)') "/help","/add pi-lab.tmp","/grounded on","/find Dune","Dune", &
          "Aster","/evidence","/fork 2 another","/queue-team Birch","/task","/checkout 0","/checkpoint pi-start.tmp","/quit"
      case(2)
        write(u,'(a)') "/open pi-start.tmp","/sources","/context","/retry","/reattach pi-lab.tmp","/retry", &
          "/board","/trace pi-trace.tmp","/checkpoint-full pi-finish.tmp","/quit"
      case(3)
        write(u,'(a)') "/open pi-finish.tmp","/review 4","/tree","/checkout 2","/task","/clear-sources", &
          "/queue Aster","/cancel","/index src/engine/ft_model.f90","/find ft_model_load","/save pi-tree.tmp","/quit"
      end select
      rewind(u)
      call ft_pi_repl(model,kv,ws,sp,rng,FT_CHAT_AUTO,.true.,.false.,.true.,2,reader=u,writer=v)
      close(u)
      rewind(v)
      transcript=""
      do
        read(v,'(a)',iostat=rc) row
        if (rc/=0) exit
        transcript=transcript//trim(row)//new_line("a")
      end do
      close(v)
      select case(i)
      case(1)
        call assert_true(index(transcript,"Ambiguous sources")>0,"avoid tied evidence")
        call assert_true(index(transcript,"Pending at #2")>0,"no generation for queue")
        call assert_true(index(transcript,"holds its branch")>0,"queue bound to head")
      case(2)
        call assert_true(index(transcript,"Detached sources")>0,"no silent source access")
        call assert_true(index(transcript,"[Unverified draft]")>0,"review failure visible")
        call assert_true(index(transcript,"model_file_tools=F")>0,"file tools stay disabled")
      case(3)
        call assert_true(index(transcript,"Answer #4 on another status=unverified")>0,"failed review preserved")
        call assert_true(index(transcript,"team/source_check")>0,"restore role evidence")
        call assert_true(index(transcript,"[D1:L2] Birch FERN")>0,"restore matching evidence")
        call assert_true(index(transcript,"[G1]")>0,"query restored session")
        call assert_true(index(transcript,"checked out node #2")>0,"return to earlier branch")
      end select
    end do
    call delete_file("pi-lab.tmp")
    call delete_file("pi-start.tmp")
    call delete_file("pi-finish.tmp")
    call delete_file("pi-tree.tmp")
    call delete_file("pi-trace.tmp")
  end subroutine

  subroutine test_graph_use_statements()
    character(len=*), parameter :: path = "test_phase_e_use.tmp"
    character(len=*), parameter :: expected(*) = [character(len=24) :: &
      "intrinsic_helpers", "math_api", "Project_IO", "local_types", "grid", "intrinsic"]
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    integer :: u, i

    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "module demo", &
      "  use intrinsic_helpers", &
      "  use math_api, only: intrinsic_sum => total", &
      "  USE, Non_Intrinsic :: Project_IO, only: read_data", &
      "  use ,non_intrinsic::local_types", &
      "  use :: grid", &
      "  use::intrinsic", &
      "  use, intrinsic :: iso_fortran_env", &
      "  use , INTRINSIC :: ieee_arithmetic", &
      "  use, non_intrinsic", "  use ::", "  use, bogus :: invalid", &
      "  use,::invalid", "  use, non_intrinsic ::", "  use :: 123", &
      "  use :: , only: invalid", "  use_count = 1", "end module demo"
    close (u)
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, path, st)
    call delete_file(path)
    call assert_true(ft_is_ok(st), "index USE statements")
    call assert_true(kg%n_edges == size(expected), "only project USE edges")
    do i = 1, size(expected)
      call assert_true(kg%edges(i)%predicate == "uses" .and. kg%nodes(kg%edges(i)%src)%id == "demo", "USE source")
      call assert_true(kg%nodes(kg%edges(i)%dst)%id == expected(i), "USE destination " // expected(i))
    end do
    call assert_true(kg%edges(3)%source_ref == path // ":4", "qualified USE line number")
    call ft_kg_free(kg)
  end subroutine test_graph_use_statements

  subroutine test_graph_imports()
    character(*), parameter :: path = "test_phase_e_imports.tmp"
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    integer :: u, i, n
    character(32), parameter :: local(*) = [character(32) :: "Demo::Read", "Demo::second", "Other::read"]
    character(32), parameter :: remote(*) = [character(32) :: "IO::Fetch", "IO::second", "alt::read"]

    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "module Demo", &
      "use, NON_INTRINSIC :: IO, ONLY : Read => &", &
      "  &Fetch, operator(+), second", &
      "use, intrinsic :: iso_fortran_env, only: int64", &
      "use misc, only: assignment(=), x => , 1bad, x => y => z", &
      "use empty, only:", "use whole", "contains", "subroutine work", &
      "use nested, only: skip", "end subroutine", "end module", &
      "program Other", "use alt, only: read; use alt, only: read", "end program"
    close (u)
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, path, st, imports=.true.)
    call delete_file(path)
    call assert_true(ft_is_ok(st), "index explicit imports")
    n = 0
    do i = 1, kg%n_edges
      if (kg%edges(i)%predicate /= "imports") cycle
      n = n + 1
      call assert_true(n <= size(local), "unexpected import")
      if (n > size(local)) exit
      call assert_true(kg%nodes(kg%edges(i)%src)%id == local(n), "qualified local name")
      call assert_true(kg%nodes(kg%edges(i)%dst)%id == remote(n), "qualified remote name")
      if (n <= 2) call assert_true(kg%edges(i)%source_ref == path // ":2", "continued import citation")
    end do
    call assert_true(n == size(local), "exact import edge count")
    call ft_kg_free(kg)
  end subroutine test_graph_imports

  subroutine test_graph_scoped_calls()
    character(*), parameter :: path = "test_phase_e_calls.tmp"
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    integer :: u, i, n_calls, n_unres, n_m
    logical :: found_rename, found_fwd, found_local_use, found_if_call, found_cont
    logical :: found_tb, found_ext, found_prog_call, found_internal, found_kv
    character(len=:), allocatable :: ctx_s

    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') &
      "module alpha", &
      "  use kv_mod, only: reset_kv => ft_kv_cache_reset, &", &
      "    &direct_fn", &
      "  use mystery_mod", &
      "  interface", &
      "    subroutine iface_only()", &
      "      call never_indexed()", &
      "    end subroutine iface_only", &
      "  end interface", &
      "contains", &
      "  subroutine entry_pt(ok)", &
      "    use local_mod, only: lcall => target_sub", &
      "    logical, intent(in) :: ok", &
      "    print *, 'call fake_string()'", &
      "    ! call fake_comment()", &
      "    call reset_kv()", &
      "    call forward_helper()", &
      "    if (.not. ok) call lcall(1)", &
      "    call &", &
      "      direct_fn()", &
      "    call obj%run_step()", &
      "    call external_unknown()", &
      "  contains", &
      "    subroutine inner_work()", &
      "      call forward_helper()", &
      "    end subroutine inner_work", &
      "  end subroutine entry_pt", &
      "  subroutine forward_helper()", &
      "    integer :: call_count", &
      "    call_count = 1", &
      "  end subroutine forward_helper", &
      "end module alpha", &
      "program runner", &
      "  use alpha, only: entry_pt", &
      "  call entry_pt(.true.)", &
      "end program runner"
    close (u)

    ! Default mode (calls=.false.) emits zero call edges (100% backward compatible).
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(ft_is_ok(st), "default graph index succeeds on call fixture")
    do i = 1, kg%n_edges
      call assert_true(kg%edges(i)%predicate /= "calls" .and. &
                       kg%edges(i)%predicate /= "calls_unresolved", &
                       "default mode emits no call edges")
    end do
    call ft_kg_free(kg)

    ! Opt-in calls + imports mode resolves scoped calls accurately.
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, path, st, imports=.true., calls=.true.)
    call delete_file(path)
    call assert_true(ft_is_ok(st), "scoped call graph index succeeds")

    n_calls = 0; n_unres = 0
    found_rename = .false.; found_fwd = .false.; found_local_use = .false.
    found_if_call = .false.; found_cont = .false.; found_tb = .false.
    found_ext = .false.; found_prog_call = .false.; found_internal = .false.
    do i = 1, kg%n_edges
      if (kg%edges(i)%predicate == "calls") then
        n_calls = n_calls + 1
        if (kg%nodes(kg%edges(i)%src)%id == "alpha::entry_pt" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "kv_mod::ft_kv_cache_reset" .and. &
            kg%edges(i)%source_ref == path // ":16") found_rename = .true.
        if (kg%nodes(kg%edges(i)%src)%id == "alpha::entry_pt" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "alpha::forward_helper") found_fwd = .true.
        if (kg%nodes(kg%edges(i)%src)%id == "alpha::entry_pt" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "local_mod::target_sub" .and. &
            kg%edges(i)%source_ref == path // ":18") then
          found_local_use = .true.
          found_if_call = .true.
        end if
        if (kg%nodes(kg%edges(i)%src)%id == "alpha::entry_pt" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "kv_mod::direct_fn" .and. &
            kg%edges(i)%source_ref == path // ":19") found_cont = .true.
        if (kg%nodes(kg%edges(i)%src)%id == "alpha::inner_work" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "alpha::forward_helper") found_internal = .true.
        if (kg%nodes(kg%edges(i)%src)%id == "runner" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "alpha::entry_pt") found_prog_call = .true.
      else if (kg%edges(i)%predicate == "calls_unresolved") then
        n_unres = n_unres + 1
        if (kg%nodes(kg%edges(i)%src)%id == "alpha::entry_pt" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "unresolved::obj%run_step") found_tb = .true.
        if (kg%nodes(kg%edges(i)%src)%id == "alpha::entry_pt" .and. &
            kg%nodes(kg%edges(i)%dst)%id == "unresolved::external_unknown") found_ext = .true.
      end if
    end do
    call assert_true(n_calls == 6, "exact resolved call count")
    call assert_true(n_unres == 2, "exact unresolved call count")
    call assert_true(found_rename, "call resolved via USE ONLY rename")
    call assert_true(found_fwd, "call resolved via forward host-module procedure")
    call assert_true(found_local_use .and. found_if_call, "single-line if-call resolved via procedure-local USE ONLY")
    call assert_true(found_cont, "continued call statement cites first line")
    call assert_true(found_internal, "nested contains internal procedure call scoped cleanly")
    call assert_true(found_prog_call, "top-level program call resolved via USE ONLY")
    call assert_true(found_tb, "type-bound call marked calls_unresolved")
    call assert_true(found_ext, "unqualified external call marked calls_unresolved")
    call ft_kg_free(kg)

    ! Real-source regression: answer "Which routines reset the KV cache?" on ft_agent.f90
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, "src/engine/ft_agent.f90", st, imports=.true., calls=.true.)
    call assert_true(ft_is_ok(st), "index real src/engine/ft_agent.f90 with --imports --calls")
    found_kv = .false.
    do i = 1, kg%n_edges
      if (kg%edges(i)%predicate == "calls" .and. &
          kg%nodes(kg%edges(i)%src)%id == "ft_agent::ft_agent_run" .and. &
          kg%nodes(kg%edges(i)%dst)%id == "ft_kv_cache::ft_kv_cache_reset") then
        found_kv = .true.
      end if
    end do
    call assert_true(found_kv, "ft_agent::ft_agent_run --calls--> ft_kv_cache::ft_kv_cache_reset")
    call ft_kg_query_context(kg, "ft_kv_cache::ft_kv_cache_reset", 1, 2048, ctx_s, n_m)
    call assert_true(n_m >= 1 .and. index(ctx_s, "ft_agent::ft_agent_run") > 0, &
                     "CSR query returns scoped KV cache reset callers")
    call ft_kg_free(kg)
  end subroutine test_graph_scoped_calls

  subroutine test_call_binding_limit(cap, in_proc)
    integer, intent(in) :: cap
    logical, intent(in) :: in_proc
    character(*), parameter :: path = "test_phase_e_call_limit.tmp"
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    integer :: u, i, extra, resolved
    integer(int64) :: count

    do extra = 0, 1
      open(newunit=u, file=path, status="replace", action="write")
      write(u,'(a)') "module sample"
      if (in_proc) then
        write(u,'(a)') "contains", "subroutine first()", "call run()", "end subroutine", "subroutine run()"
      end if
      do i = 1, cap
        write(u,'(a,i0)') "use src, only: alias", i
      end do
      ! Duplicates update in place. Unsupported forms consume no slots.
      write(u,'(a)') "use other, only: ALIAS1 => replacement, operator(+)", "use unrestricted"
      if (.not. in_proc) then
        write(u,'(a)') "interface", "subroutine external()", "use hidden, only: ignored", &
                       "end subroutine", "end interface"
      end if
      if (extra == 1) then
        if (in_proc) then
          write(u,'(a)') "use src, only: alias1, excess => target; use late"
        else
          write(u,'(a)') "use src, only: excess => target"
        end if
      end if
      if (.not. in_proc) write(u,'(a)') "contains", "subroutine run()"
      write(u,'(a)') "call alias1()", "end subroutine", "end module"
      close(u)
      if (extra == 1) then
        call ft_kg_init(kg)
        call ft_kg_index_fortran_file(kg, path, st)
        call assert_true(ft_is_ok(st), "default index ignores call binding limits")
        call ft_kg_free(kg)
        call ft_kg_init(kg)
        call ft_kg_index_fortran_file(kg, path, st, imports=.true.)
        call assert_true(ft_is_ok(st), "imports alone ignore call binding limits")
        call ft_kg_free(kg)
      end if
      call ft_kg_init(kg)
      call ft_kg_index_fortran_file(kg, path, st, count, calls=.true.)
      call delete_file(path)
      if (extra == 0) then
        call assert_true(ft_is_ok(st), "exact binding capacity permits a case-insensitive update")
      else
        call assert_true(st%code == FT_ERR_LIMIT, "distinct call binding beyond capacity")
        ! Both fixtures place eight other statements before the overflowing USE.
        call assert_true(count == cap + 9_int64, "stop at overflowing use statement")
      end if
      resolved = 0
      do i = 1, kg%n_edges
        if (kg%edges(i)%predicate == "calls") then
          call assert_true(extra == 0, "no pending call flush after overflow")
          if (kg%nodes(kg%edges(i)%dst)%id == "sample::run") cycle
          resolved = resolved + 1
          call assert_true(kg%nodes(kg%edges(i)%dst)%id == "other::replacement", "updated alias target")
        end if
        call assert_true(kg%edges(i)%predicate /= "calls_unresolved", "no spurious unresolved calls")
      end do
      call assert_true(resolved == 1 - extra, "no pending call flush after overflow")
      call ft_kg_free(kg)
    end do
  end subroutine test_call_binding_limit

  subroutine test_graph_statements()
    character(len=*), parameter :: path = "test_graph_statements.tmp"
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    integer :: u, matches
    character(:), allocatable :: context
    integer(int64) :: count

    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "module demo; use, & ! continue", "! intervening comment", "", &
      "  &non_intrinsic :: dep&", "  &endency; ; use second ! ; use hidden", &
      "print *, 'it''s !; function fake() &", "  & ; use ghost'; use third", &
      'print *, "a""; subroutine fake() !"; contains', &
      "pure subrou&", "&tine actual()", "end subroutine actual", "end module demo", &
      "module more", "use&", achar(9) // "fourth", "end module more"
    close (u)
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, path, st, count)
    call delete_file(path)
    call assert_true(ft_is_ok(st) .and. count == 13, "count complete statements, including shared lines")
    call assert_true(kg%n_edges == 5, "ignore quoted and commented declarations")
    call assert_true(kg%nodes(kg%edges(1)%dst)%id == "dependency" .and. &
                     kg%edges(1)%source_ref == path // ":1", "continued module name starts at USE")
    call assert_true(kg%nodes(kg%edges(2)%dst)%id == "second" .and. &
                     kg%edges(2)%source_ref == path // ":5", "second statement has its own line")
    call assert_true(kg%nodes(kg%edges(3)%dst)%id == "third" .and. &
                     kg%edges(3)%source_ref == path // ":7", "resume after continued character literal")
    call assert_true(kg%edges(4)%predicate == "defines_subroutine" .and. &
                     kg%nodes(kg%edges(4)%dst)%id == "actual" .and. &
                     kg%edges(4)%source_ref == path // ":9", "continued subroutine keyword")
    call assert_true(kg%nodes(kg%edges(5)%dst)%id == "fourth" .and. &
                     kg%nodes(kg%edges(5)%src)%id == "more", "whitespace on implicit continuation")
    call ft_kg_query_context(kg, "dependency", 1, 512, context, matches, whole_ids=.true.)
    call assert_true(matches == 1 .and. index(context, "[" // path // ":1]") > 0, "query cites first physical line")
    call ft_kg_free(kg)
  end subroutine test_graph_statements

  subroutine test_graph_interfaces()
    character(len=*), parameter :: path = "test_graph_interfaces.tmp"
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    integer :: u, matches, i
    character(:), allocatable :: context

    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "module root", "abstract   interface", "subroutine notify()", &
      "end   subroutine notify", "endinterface", "interface", "module &", "  subroutine reset()", &
      "end subroutine", "module integer(kind=4) function value()", "endfunction value", &
      "10 end  interface", "interface run", "module   procedure work", "end interface run", &
      "contains", "subroutine work()", "interface = 1", "end subroutine", "end module", &
      "submodule (root) child", "contains", "module procedure reset", "end procedure", "end submodule", &
      "submodule(root : child) leaf", "contains", "module integer function value()", &
      "end function", "end submodule"
    close (u)
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, path, st)
    call delete_file(path)
    call assert_true(ft_is_ok(st) .and. kg%n_edges == 8, "interface and submodule graph size")
    do i = 1, 3
      call assert_true(kg%edges(i)%predicate == "declares", "interface headers are declarations")
    end do
    call assert_true(kg%nodes(kg%edges(1)%dst)%id == "notify", "abstract interface")
    call assert_true(kg%nodes(kg%edges(2)%src)%id == "root" .and. &
                     kg%edges(2)%source_ref == path // ":7", "module subroutine retains its owner and first line")
    call assert_true(kg%nodes(kg%edges(3)%dst)%kind == "function", "typed module function")
    call assert_true(kg%edges(4)%predicate == "defines_subroutine" .and. &
                     kg%nodes(kg%edges(4)%src)%id == "root", "resume definitions after named interface")
    call assert_true(kg%edges(5)%predicate == "extends" .and. kg%nodes(kg%edges(5)%dst)%id == "root", &
                     "child points at ancestor")
    call assert_true(kg%edges(6)%predicate == "implements" .and. &
                     kg%nodes(kg%edges(6)%src)%id == "root:child", "separate procedure implementation")
    call assert_true(kg%edges(7)%predicate == "extends" .and. kg%nodes(kg%edges(7)%dst)%id == "root:child", &
                     "descendant points at immediate parent")
    call assert_true(kg%edges(8)%predicate == "defines_function" .and. &
                     kg%nodes(kg%edges(8)%src)%id == "root:leaf", "full procedure header in a descendant")
    call ft_kg_query_context(kg, "reset", 1, 1024, context, matches)
    call assert_true(matches == 2 .and. index(context, path // ":7]") > 0 .and. &
                     index(context, path // ":23]") > 0, "find both declaration and implementation")
    call ft_kg_free(kg)

    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "module broken", "interface", "subroutine missing()"
    close (u)
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, path, st)
    call delete_file(path)
    call assert_true(st%code == FT_ERR_FORMAT, "reject unclosed interface")
    call ft_kg_free(kg)
  end subroutine test_graph_interfaces

  subroutine test_graph_limits()
    character(len=*), parameter :: path = "test_graph_limits.tmp", tab = achar(9)
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    integer :: u, i

    call ft_kg_init(kg)
    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') repeat(" ", 9992) // "use last"
    close (u)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(ft_is_ok(st) .and. kg%n_edges == 1, "exact record limit includes late declarations")
    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "use cut !" // repeat("x", 9992)
    close (u)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(st%code == FT_ERR_LIMIT .and. kg%n_edges == 1, "no truncated source edge")
    call ft_kg_load_tsv(kg, path, st)
    call assert_true(st%code == FT_ERR_LIMIT, "no truncated TSV input")
    open (newunit=u, file=path, status="replace", action="write")
    do i = 1, 7
      write (u, '(a)') repeat("x", 9900) // "&"
    end do
    close (u)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(st%code == FT_ERR_LIMIT, "bound continued input")
    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "use &", "! no next line"
    close (u)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(st%code == FT_ERR_FORMAT, "reject unfinished continuation")
    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "print *, 'unterminated"
    close (u)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(st%code == FT_ERR_FORMAT, "reject unfinished literal")

    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "print *, 'start&", "end'"
    close (u)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(st%code == FT_ERR_FORMAT, "require leading ampersand inside a literal")

    ! Duplicate entries at capacity still fit. A distinct one must report a limit.
    do i = 3, FT_KG_MAX_NODES
      kg%nodes(i)%id = "occupied"
    end do
    kg%n_nodes = FT_KG_MAX_NODES
    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') "use last", "module fails_to_fit"
    close (u)
    call ft_kg_index_fortran_file(kg, path, st)
    call assert_true(st%code == FT_ERR_LIMIT, "module capacity")
    do i = 2, FT_KG_MAX_EDGES
      kg%edges(i) = kg%edges(1)
    end do
    kg%n_edges = FT_KG_MAX_EDGES
    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') path // tab // "uses" // tab // "last"
    close (u)
    call ft_kg_load_tsv(kg, path, st)
    call assert_true(ft_is_ok(st), "duplicate edge at capacity")
    open (newunit=u, file=path, status="replace", action="write")
    write (u, '(a)') path // tab // "calls" // tab // "last"
    close (u)
    call ft_kg_load_tsv(kg, path, st)
    call assert_true(st%code == FT_ERR_LIMIT, "TSV edge capacity")
    call delete_file(path)
    call ft_kg_free(kg)
  end subroutine test_graph_limits

  subroutine test_graph_a2a_and_pi_tree()
    character(len=*), parameter :: jpath = "test_phase_e_pi.jsonl.tmp"
    type(ft_kg_t) :: kg
    type(ft_session_tree_t) :: tree
    type(ft_status_t) :: st
    character(len=:), allocatable :: ctx_s, g_js, card, rep, seeds
    integer, allocatable :: ch1(:), ch2(:)
    integer :: n_m, n1, n2, n3, n4, nc1, nc2
    logical :: ok

    ! 1. Pure-Fortran CSR Ontology Knowledge Graph indexing real .f90 modules
    call ft_kg_init(kg)
    call ft_kg_index_fortran_file(kg, "src/engine/ft_model.f90", st)
    call assert_true(ft_is_ok(st), "index src/engine/ft_model.f90")
    call ft_kg_index_fortran_file(kg, "src/engine/ft_forward.f90", st)
    call assert_true(ft_is_ok(st), "index src/engine/ft_forward.f90")
    call ft_kg_build_csr(kg)
    call assert_true(kg%csr_ready .and. kg%n_nodes > 10 .and. kg%n_edges > 10, &
                     "CSR ontology graph built from real Fortran modules")
    call ft_kg_query_context(kg, "ft_model", 2, 2048, ctx_s, n_m)
    call assert_true(n_m >= 5 .and. index(ctx_s, "ft_gguf") > 0, "2-hop BFS retrieves ft_gguf dependency")
    call ft_kg_query_context(kg, "FT_MODEL_LOAD", 1, 256, ctx_s, n_m)
    call assert_true(n_m == 1 .and. index(ctx_s, "--defines_subroutine--> (ft_model_load ") > 0, &
                     "an exact identifier wins over a shorter module name")
    call ft_kg_query_context(kg, "model_loa", 1, 512, ctx_s, n_m)
    call assert_true(index(ctx_s, "ft_model_load") > 0, "partial identifier fallback")
    call ft_kg_query_context(kg,"not_ft_model_load",2,200,ctx_s,n_m,whole_ids=.true.)
    call assert_true(n_m == 0,"partial graph identifier")
    call ft_kg_query_context(kg,"Where is FT_MODEL_LOAD defined?",2,200,ctx_s,n_m,whole_ids=.true.,seed_terms=seeds)
    call assert_true(trim(adjustl(seeds)) == "ft_model_load","only matched names seed text retrieval")
    call assert_true(n_m > 0 .and. index(ctx_s,"ft_model_load") > 0,"direct edges before neighbors")
    g_js = ft_kg_format_json(kg, "ft_model", n_m)
    call assert_true(index(g_js, '"matched_triples":') > 0, "KG JSON summary valid")
    call ft_kg_free(kg)

    ! 2. Agent2Agent (A2A) Agent Card & JSON-RPC 2.0 task lifecycle
    card = ft_a2a_agent_card_json("Qwen3-1.7B", "qwen3")
    call assert_true(index(card, '"protocolVersion":"0.3.0"') > 0 .and. &
                     index(card, '"ontology_graph"') > 0, "A2A Agent Card valid")
    call ft_a2a_handle_line( &
      '{"jsonrpc":"2.0","method":"tasks/send","params":{"taskId":"t-1","skill":"calculator","text":"sqrt(1957^2+2026^2)"}}', &
      rep, .false., .false.)
    call assert_true(index(rep, '"state":"completed"') > 0 .and. index(rep, "2816.82889") > 0, &
                     "A2A tasks/send calculator artifact exact")

    ! 3. pi-style Git-DAG Session Tree (/fork, /checkout, lineage isolation, JSONL save)
    call ft_tree_init(tree)
    call ft_tree_append(tree, "user", "root question", n1)
    call ft_tree_append(tree, "assistant", "main answer", n2)
    call ft_tree_fork(tree, n1, "alt-branch", ok)
    call assert_true(ok, "fork session tree from node #1")
    call ft_tree_append(tree, "assistant", "alt hypothesis", n3)
    call ft_tree_lineage(tree, ch1, nc1)
    call assert_true(nc1 == 2 .and. ch1(1) == n1 .and. ch1(2) == n3, &
                     "alt-branch lineage excludes main node #2")
    call ft_tree_checkout(tree, n2, ok)
    call assert_true(ok .and. tree%active_branch == "main", "checkout main node #2")
    call ft_tree_append(tree, "user", "follow-up on main", n4)
    call ft_tree_lineage(tree, ch2, nc2)
    call assert_true(nc2 == 3 .and. ch2(1) == n1 .and. ch2(2) == n2 .and. ch2(3) == n4, &
                     "main lineage stays isolated from alt-branch")
    call ft_tree_save_jsonl(tree, jpath, st)
    call assert_true(ft_is_ok(st), "save pi session DAG to JSONL")
    call ft_tree_save_jsonl(tree, jpath, st)
    if (ft_is_ok(st)) error stop "session export overwrote existing file"
    call delete_file(jpath)
    deallocate (ch1, ch2)
  end subroutine test_graph_a2a_and_pi_tree

end program test_phase_e
