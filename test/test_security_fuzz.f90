!> Adversarial security, fuzzing, and boundary-condition test suite in 100%
!> standard Fortran 2018. Designed to run cleanly under -fcheck=all and
!> -fsanitize=address,undefined (ASan/UBSan).
program test_security_fuzz
  use, intrinsic :: iso_fortran_env, only: error_unit, int16
  use, intrinsic :: ieee_exceptions, only: ieee_overflow, ieee_get_halting_mode, ieee_support_halting, ieee_get_flag
  use fortransformer, only: int8, int32, real64, FT_KV_F32, FT_KV_F16, FT_KV_Q8_0, ft_kv_cache_save, &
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
  call test_snapshot_integrity()
  call test_calc_adversarial()
  call test_sandbox_traversal()
  call test_mcp_and_a2a_fuzz()
  call test_graph_adversarial()
  call test_json_fsm_and_pqc_bounds()

  print '(a)', "test_security_fuzz: all adversarial security, bounds, and fuzz checks passed"

contains

  subroutine test_snapshot_integrity()
    type(ft_kv_cache_t) :: kv
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)
    integer(int32), parameter :: modes(*) = [FT_KV_F32, FT_KV_F16, FT_KV_Q8_0]
    character(len=*), parameter :: sha = repeat("a",64)
    character(len=30) :: path
    integer :: u, i

    do i = 1, size(modes)
      write (path, '(a,i1,a)') "test_snapshot_integrity_", i, ".ftkv"
      call ft_kv_cache_init(kv, 1, 1, 4, 4, st, modes(i))
      if (.not. ft_is_ok(st)) error stop "snapshot init"
      kv%n_used = 1
      select case (modes(i))
      case (FT_KV_F32)
        kv%k = 0
        kv%v = 1
      case (FT_KV_F16)
        kv%k_f16 = 0
        kv%v_f16 = int(z'7c00', int16) ! infinity
      case (FT_KV_Q8_0)
        kv%k_q8 = 0
        kv%v_q8 = 0
        kv%k_q8_sc = int(z'7e01', int16) ! NaN scale
        kv%v_q8_sc = 0
      end select
      call ft_kv_cache_save(path, kv, sha, [7_int32], st)
      if (.not. ft_is_ok(st)) error stop "snapshot fixture save"
      if (modes(i) == FT_KV_F32) then
        call ft_kv_cache_save(path, kv, sha, [9_int32], st)
        if (ft_is_ok(st)) error stop "snapshot overwrite"
        call ft_kv_cache_load(path, kv, sha, ids, st)
        if (.not. ft_is_ok(st)) error stop "existing snapshot unreadable"
        if (size(ids) /= 1 .or. any(ids /= 7)) error stop "existing snapshot modified"
        open (newunit=u, file=path, status="old", access="stream", form="unformatted", position="append")
        write (u) 1_int8
        close (u)
      end if
      call ft_kv_cache_load(path, kv, sha, ids, st)
      if (ft_is_ok(st) .or. allocated(ids)) error stop "invalid snapshot accepted"
      if (modes(i) /= FT_KV_F32 .and. kv%n_used /= 0) error stop "invalid payload left active"
      call ft_kv_cache_free(kv)
      open (newunit=u, file=path, status="old")
      close (u, status="delete")
    end do
  end subroutine test_snapshot_integrity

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

    ! 1. Crafted 100-byte snapshot claiming n_prompt = 2,147,483,647 (OOM bomb!)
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

    logical :: trap_before, trap_after, flag_before, flag_after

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

    if (ieee_support_halting(ieee_overflow)) call ieee_get_halting_mode(ieee_overflow, trap_before)
    call ieee_get_flag(ieee_overflow, flag_before)
    call ft_calc_eval("exp(1000)", v, st)
    if (ft_is_ok(st)) error stop "exp overflow should fail"
    call ft_calc_eval("1 / (1e200 * 1e200)", v, st)
    if (ft_is_ok(st)) error stop "intermediate overflow masked by division"
    call ft_calc_eval("atan(1e9999)", v, st)
    if (ft_is_ok(st)) error stop "literal overflow masked by atan"
    call calc_edges()
    call ft_calc_eval("2 + 3", v, st)
    if (.not.ft_is_ok(st) .or. abs(v - 5.0_real64) > epsilon(v)) error stop "calculator recovery"
    call ieee_get_flag(ieee_overflow, flag_after)
    if (flag_before .neqv. flag_after) error stop "calculator leaked an overflow flag"
    if (ieee_support_halting(ieee_overflow)) then
      call ieee_get_halting_mode(ieee_overflow, trap_after)
      if (trap_before .neqv. trap_after) error stop "calculator changed the caller's overflow trap"
    end if

    call ft_calc_eval("log(0)", v, st)
    if (ft_is_ok(st)) error stop "log(0) should fail"
  end subroutine test_calc_adversarial

  !> Overflow is predicted, so check both sides of the limit for every operation.
  subroutine calc_edges()
    character(len=26), parameter :: over(17) = [character(len=26) :: &
      "1.7976931348623157e308*1.1", "1e308+1e308", "0-1e308-1e308", "1e308/0.1", "2^1024", "10^309", &
      "(-10)^309", "0.1^(-309)", "1e200^1e300", "exp(710)", "1.8e308", "0.00018e312", &
      "2**1024", "2^1023*2", "atan(2^1024)", "1/(-2)^1025", "1.7976931348623158080e308"]
    character(len=26), parameter :: fits(14) = [character(len=26) :: &
      "1.7976931348623157e308", "2^1023*1.9999", "9e307+8e307", "1e308-1e308+1", "1e300/1e-8", &
      "(-10)^(-309)+1", "exp(709.7)", "0*1e308", "1e-400+1", "(-1e200)^(-2)+1", "1^1e300", "0.5^2000+1", &
      "1.7976931348623158e308", "1.79769313486231580793e308"]
    real(real64) :: v
    type(ft_status_t) :: st
    integer :: i

    do i = 1, size(over)
      call ft_calc_eval(trim(over(i)), v, st)
      if (ft_is_ok(st)) error stop "calculator missed an overflow: " // trim(over(i))
    end do
    do i = 1, size(fits)
      call ft_calc_eval(trim(fits(i)), v, st)
      if (.not. ft_is_ok(st)) error stop "calculator refused a finite result: " // trim(fits(i))
    end do
    call ft_calc_eval("(-3)^3 + (-2)^(-2) + (-2)^4", v, st)
    if (.not. ft_is_ok(st) .or. abs(v + 10.75_real64) > 0.0_real64) error stop "calculator integer powers"
    call ft_calc_eval("1" // repeat("0", 400) // "e-399", v, st)
    if (.not. ft_is_ok(st) .or. abs(v - 10.0_real64) > 1.0e-12_real64) error stop "calculator long literal"
  end subroutine calc_edges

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
