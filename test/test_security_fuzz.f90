!> Adversarial security, fuzzing, and boundary-condition test suite in 100%
!> standard Fortran 2018. Designed to run cleanly under -fcheck=all and
!> -fsanitize=address,undefined (ASan/UBSan).
program test_security_fuzz
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortransformer, only: int8, int32, real64, FT_KV_F32, &
                            ft_status_t, ft_is_ok, &
                            ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_load, ft_kv_cache_free, &
                            ft_context_t, ft_tool_call_t, ft_tokenizer_t, ft_context_init, &
                            ft_calc_eval, ft_agent_exec_tool, &
                            ft_mcp_server_t, ft_mcp_handle_line, &
                            ft_a2a_handle_line, &
                            ft_kg_t, ft_kg_add_triple, ft_kg_build_csr, ft_kg_query_context, &
                            ft_kg_load_tsv, ft_kg_free, &
                            ft_json_fsm_t, ft_json_fsm_init, ft_json_fsm_can_accept, &
                            ft_shake256_bytes
  implicit none

  call test_kv_snapshot_bombs()
  call test_calc_adversarial()
  call test_sandbox_traversal()
  call test_mcp_and_a2a_fuzz()
  call test_graph_adversarial()
  call test_json_fsm_and_pqc_bounds()

  print '(a)', "test_security_fuzz: all adversarial security, bounds, and fuzz checks passed"

contains

  subroutine test_kv_snapshot_bombs()
    type(ft_kv_cache_t) :: kv
    type(ft_status_t) :: st
    integer(int32), allocatable :: pids(:)
    integer :: u
    character(len=*), parameter :: F_BOMB = "test_sec_kv_bomb.ftkv"
    character(len=64) :: sha_ok

    sha_ok = repeat("a", 64)
    call ft_kv_cache_init(kv, 2, 2, 4, 32, st, FT_KV_F32)
    if (.not. ft_is_ok(st)) error stop "kv init failed"

    ! 1. Crafted 96-byte snapshot claiming n_prompt = 2,147,483,647 (OOM bomb!)
    open (newunit=u, file=F_BOMB, access="stream", form="unformatted", &
          status="replace", action="write")
    write (u) "FTKV0001", 1_int32, FT_KV_F32, 2_int32, 2_int32, 4_int32, &
              0_int32, sha_ok, 2147483647_int32
    close (u)
    call ft_kv_cache_load(F_BOMB, kv, sha_ok, pids, st)
    if (ft_is_ok(st)) error stop "KV OOM bomb n_prompt=2^31-1 should fail"

    ! 2. Crafted truncated snapshot claiming n_used=10 but 0 payload bytes
    open (newunit=u, file=F_BOMB, access="stream", form="unformatted", &
          status="replace", action="write")
    write (u) "FTKV0001", 1_int32, FT_KV_F32, 2_int32, 2_int32, 4_int32, &
              10_int32, sha_ok, 0_int32
    close (u)
    call ft_kv_cache_load(F_BOMB, kv, sha_ok, pids, st)
    if (ft_is_ok(st)) error stop "KV truncated payload should fail"

    ! 3. Crafted wrong-SHA snapshot
    open (newunit=u, file=F_BOMB, access="stream", form="unformatted", &
          status="replace", action="write")
    write (u) "FTKV0001", 1_int32, FT_KV_F32, 2_int32, 2_int32, 4_int32, &
              0_int32, repeat("b", 64), 0_int32
    close (u)
    call ft_kv_cache_load(F_BOMB, kv, sha_ok, pids, st)
    if (ft_is_ok(st)) error stop "KV SHA mismatch should fail"

    ! 4. Crafted wrong-endian snapshot
    open (newunit=u, file=F_BOMB, access="stream", form="unformatted", &
          status="replace", action="write")
    write (u) "FTKV0001", 16777216_int32, FT_KV_F32, 2_int32, 2_int32, 4_int32, &
              0_int32, sha_ok, 0_int32
    close (u)
    call ft_kv_cache_load(F_BOMB, kv, sha_ok, pids, st)
    if (ft_is_ok(st)) error stop "KV endian mismatch should fail"

    open (newunit=u, file=F_BOMB, status="old")
    close (u, status="delete")
    call ft_kv_cache_free(kv)
  end subroutine test_kv_snapshot_bombs

  subroutine test_calc_adversarial()
    real(real64) :: v
    type(ft_status_t) :: st

    ! Deep unary recursion bomb (must hit CALC_MAX_DEPTH cleanly, never stack overflow)
    call ft_calc_eval(repeat("-", 200) // "1", v, st)
    if (ft_is_ok(st)) error stop "deep unary recursion should fail"

    ! Deep right-recursive exponentiation bomb
    call ft_calc_eval(repeat("2^", 100) // "1", v, st)
    if (ft_is_ok(st)) error stop "deep power recursion should fail"

    ! Deep parenthesis bomb
    call ft_calc_eval(repeat("(", 80) // "1" // repeat(")", 80), v, st)
    if (ft_is_ok(st)) error stop "deep parens should fail"

    ! Division by zero, domain error, IEEE overflow
    call ft_calc_eval("1 / (3 - 3)", v, st)
    if (ft_is_ok(st)) error stop "div by zero should fail"

    call ft_calc_eval("(-4) ^ 0.5", v, st)
    if (ft_is_ok(st)) error stop "neg base fractional exp should fail"

    call ft_calc_eval("exp(1000)", v, st)
    if (ft_is_ok(st)) error stop "exp overflow should fail"

    call ft_calc_eval("log(0)", v, st)
    if (ft_is_ok(st)) error stop "log(0) should fail"
  end subroutine test_calc_adversarial

  subroutine test_sandbox_traversal()
    type(ft_context_t) :: ctx
    type(ft_tool_call_t) :: tc
    type(ft_tokenizer_t) :: tok
    character(len=:), allocatable :: obs
    logical :: ok_t
    integer :: k
    character(len=24) :: bad_paths(7)

    call ft_context_init(ctx)
    bad_paths(1) = "../etc/passwd"
    bad_paths(2) = "..\Windows\win.ini"
    bad_paths(3) = "/etc/passwd"
    bad_paths(4) = "C:\Windows\win.ini"
    bad_paths(5) = "~root/.ssh/id_rsa"
    bad_paths(6) = "sub/../secret.txt"
    bad_paths(7) = "foo" // char(10) // "bar"

    do k = 1, 7
      tc%valid = .true.
      tc%name = "read_file"
      tc%arg_path = trim(bad_paths(k))
      call ft_agent_exec_tool(tc, ctx, tok, obs, ok_t)
      if (ok_t) then
        write (error_unit, '(a,i0)') "sandbox failed to reject traversal case ", k
        error stop 1
      end if
    end do
  end subroutine test_sandbox_traversal

  subroutine test_mcp_and_a2a_fuzz()
    type(ft_mcp_server_t) :: srv
    character(len=:), allocatable :: rep
    logical :: has_rep

    ! 1. MCP JSON-RPC id injection attempt (must NOT echo raw invalid token!)
    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":1+2,"method":"ping"}', rep, has_rep)
    if (has_rep .and. index(rep, "1+2") > 0) error stop "MCP echoed raw invalid id!"

    ! 2. MCP non-object / malformed payloads
    call ft_mcp_handle_line(srv, "", rep, has_rep)
    if (has_rep) error stop "MCP empty line should not reply"

    call ft_mcp_handle_line(srv, "[1,2,3]", rep, has_rep)
    if (.not. has_rep .or. index(rep, "-32700") == 0) error stop "MCP non-object should -32700"

    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":7,"method":"tools/call",' // &
      '"params":{"name":"gguf_info","arguments":{"path":"../../etc/passwd"}}}', rep, has_rep)
    if (.not. has_rep .or. index(rep, '"isError":true') == 0) then
      error stop "MCP gguf_info traversal must return isError:true"
    end if

    ! 3. A2A boundary / empty / truncated inputs (zero OOB under -fcheck=bounds + ASan)
    call ft_a2a_handle_line("", rep, .false., .false.)
    if (index(rep, "-32700") == 0) error stop "A2A empty should -32700"

    call ft_a2a_handle_line('{"method":', rep, .false., .false.)
    if (index(rep, "-32700") == 0) error stop "A2A truncated JSON should -32700"

    call ft_a2a_handle_line('{"id":1}', rep, .false., .false.)
    if (index(rep, "-32600") == 0) error stop "A2A missing method should -32600"

    call ft_a2a_handle_line('{"method":"tasks/send","params":{"taskId":"t1"}}', rep, .false., .false.)
    if (index(rep, "-32602") == 0) error stop "A2A missing text should -32602"
  end subroutine test_mcp_and_a2a_fuzz

  subroutine test_graph_adversarial()
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st
    character(len=:), allocatable :: ctx_txt
    integer :: n_edges

    ! Uninitialized KG auto-init + cyclic graph BFS termination
    call ft_kg_add_triple(kg, "A", "node", "links", "B", "node", "cycle:1")
    call ft_kg_add_triple(kg, "B", "node", "links", "C", "node", "cycle:2")
    call ft_kg_add_triple(kg, "C", "node", "links", "A", "node", "cycle:3")
    call ft_kg_build_csr(kg)
    call ft_kg_query_context(kg, "A", 10, 4096, ctx_txt, n_edges)
    if (n_edges < 3 .or. index(ctx_txt, "(A :node)") == 0 .or. index(ctx_txt, "(C :node)") == 0) then
      error stop "cyclic KG BFS failed"
    end if
    call ft_kg_load_tsv(kg, "nonexistent_kg_file_999.tsv", st)
    if (ft_is_ok(st)) error stop "missing TSV should fail"
    call ft_kg_free(kg)
  end subroutine test_graph_adversarial

  subroutine test_json_fsm_and_pqc_bounds()
    type(ft_json_fsm_t) :: fsm, nxt
    logical :: ok
    integer(int8) :: dummy(1)
    integer(int8), allocatable :: xof(:)
    type(ft_status_t) :: st

    call ft_json_fsm_init(fsm)
    call ft_json_fsm_can_accept(fsm, repeat("{", 20), ok, nxt)
    if (ok) error stop "JSON FSM should reject nesting depth > 16"

    call ft_json_fsm_can_accept(fsm, '{"a":"' // char(1) // '"}', ok, nxt)
    if (ok) error stop "JSON FSM should reject unescaped control char in string"

    dummy(1) = 0_int8
    call ft_shake256_bytes(dummy, 0, xof, st)
    if (ft_is_ok(st)) error stop "SHAKE256 n_out=0 should fail"

    call ft_shake256_bytes(dummy, 2000000, xof, st)
    if (ft_is_ok(st)) error stop "SHAKE256 n_out > 1MiB should fail"
  end subroutine test_json_fsm_and_pqc_bounds

end program test_security_fuzz
