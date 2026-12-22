!> Files, models and callers that are hostile, damaged or merely unlucky.
program test_untrusted
  use fortransformer
  use ft_agent, only: path_is_safe_relative
  use ft_sci_tools, only: ft_sci_integrate_str
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf, ft_gen_synthetic_llama_f32_gguf
  use ft_gguf, only: GGML_TYPE_F32
  implicit none
  character(len=*), parameter :: path = "test_untrusted.tmp"
  character(len=1), parameter :: ESC = achar(27)
  type(ft_status_t) :: st
  integer :: failed = 0

  call expert_counts()
  call many_empty_tensors()
  call terminal_text()
  call reports()
  call slow_integral()
  call hidden_files()
  call cached_history()
  call damaged_prefix()
  call wipe(path)
  if (failed > 0) error stop 1
  print '(a)', "untrusted input checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe(name)
    character(len=*), intent(in) :: name
    integer :: u, ios
    open (newunit=u, file=name, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  subroutine slurp(name, bytes)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: bytes
    integer :: u, n
    open (newunit=u, file=name, access="stream", form="unformatted", status="old", action="read")
    inquire (unit=u, size=n)
    allocate (character(len=n) :: bytes)
    read (u) bytes
    close (u)
  end subroutine slurp

  subroutine spill(name, bytes)
    character(len=*), intent(in) :: name, bytes
    integer :: u
    call wipe(name)
    open (newunit=u, file=name, access="stream", form="unformatted", status="replace", action="write")
    write (u) bytes
    close (u)
  end subroutine spill

  !> A dense architecture name skipped the expert limits, so routing wrote
  !> before the start of an array.
  subroutine expert_counts()
    type(ft_model_t), allocatable :: model
    character(len=:), allocatable :: bytes
    character(len=*), parameter :: key = "llama.expert_used_count"
    integer :: i

    allocate (model)
    call ft_gen_synthetic_moe_gguf(path, "olmoe", 1, 64, 4, 4, 32, 4, 2, 32, GGML_TYPE_F32, .true., st)
    call check(ft_is_ok(st), "expert fixture")
    call slurp(path, bytes)
    do
      i = index(bytes, "olmoe")
      if (i == 0) exit
      bytes(i:i+4) = "llama"
    end do
    i = index(bytes, key) + len(key) + 4
    call check(iachar(bytes(i:i)) == 2, "the fixture uses two experts")
    bytes(i:i) = achar(5)
    call spill(path, bytes)
    call ft_model_load(path, model, st)
    call check(st%code == FT_ERR_FORMAT .and. index(st%message, "expert_used_count") > 0, "more experts used than exist")
    bytes(i:i+3) = repeat(char(255), 4)
    call spill(path, bytes)
    call ft_model_load(path, model, st)
    call check(st%code == FT_ERR_FORMAT .and. index(st%message, "expert_used_count") > 0, "used count past 32 bits")
    call ft_model_free(model)
  end subroutine expert_counts

  !> Comparing every pair took minutes for a file of a few megabytes.
  subroutine many_empty_tensors()
    integer, parameter :: N = 100000
    type(ft_st_info_t) :: info
    character(len=:), allocatable :: head
    character(len=64) :: item
    integer :: i, at
    integer(int64) :: t0, t1, hz

    allocate (character(len=N * 62) :: head)
    head(1:1) = "{"
    at = 1
    do i = 1, N
      write (item, '(a,i0,a)') '"t', mod(i * 7919, 100003), '":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},'
      head(at+1:at+len_trim(item)) = item
      at = at + len_trim(item)
    end do
    head(at:at) = "}"
    call spill(path, count64(at) // head(:at))
    call system_clock(t0, hz)
    call ft_safetensors_inspect(path, info, st)
    call system_clock(t1)
    call check(ft_is_ok(st) .and. info%tensor_count == N, "many empty tensors: " // st%message)
    call check(t1 - t0 < 40_int64 * hz, "many empty tensors load in seconds")

    call small('{"a":{"dtype":"I8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"I8","shape":[4],"data_offsets":[4,8]}}')
    call check(ft_is_ok(st), "adjacent tensors: " // st%message)
    call small('{"b":{"dtype":"I8","shape":[4],"data_offsets":[4,8]},"a":{"dtype":"I8","shape":[5],"data_offsets":[0,5]}}')
    call check(index(st%message, "overlapping") > 0, "overlap")
    call small('{"a":{"dtype":"I8","shape":[8],"data_offsets":[0,8]},"b":{"dtype":"I8","shape":[2],"data_offsets":[2,4]}}')
    call check(index(st%message, "overlapping") > 0, "one tensor inside another")
    call small('{"a":{"dtype":"I8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"I8","shape":[0],"data_offsets":[4,4]},' // &
               '"a":{"dtype":"I8","shape":[4],"data_offsets":[4,8]}}')
    call check(index(st%message, "duplicate") > 0, "duplicate name")
  end subroutine many_empty_tensors

  subroutine small(head)
    character(len=*), intent(in) :: head
    type(ft_st_info_t) :: info
    call spill(path, count64(len(head)) // head // "12345678")
    call ft_safetensors_inspect(path, info, st)
  end subroutine small

  pure function count64(n) result(b)
    integer, intent(in) :: n
    character(len=8) :: b
    integer :: i
    do i = 1, 8
      b(i:i) = achar(merge(mod(n / 256**min(i - 1, 3), 256), 0, i <= 4))
    end do
  end function count64

  subroutine terminal_text()
    character(len=2) :: csi, e_acute

    csi = char(194) // char(155)     ! U+009B, a one-character escape
    e_acute = char(195) // char(169)
    call check(ft_terminal_text("a" // ESC // "[2Jb") == "a?[2Jb", "escape in generated text")
    call check(ft_terminal_text("x" // csi // "2J") == "x??2J", "C1 control in generated text")
    call check(ft_terminal_text(char(155) // "2J") == "?2J", "bare C1 byte")
    call check(ft_terminal_text("caf" // e_acute // achar(9) // "x" // achar(10)) == &
               "caf" // e_acute // achar(9) // "x" // achar(10), "ordinary text is unchanged")
    call check(ft_display_text("n" // ESC // "]0;x" // achar(7)) == "n ]0;x ", "escape in a name")
    call check(ft_display_text("a" // achar(10) // "b") == "a" // achar(10) // "b", "line end kept")
    call check(ft_display_text("a" // achar(10) // "b", .true.) == "a b", "one line")
    call check(ft_utf8_valid("caf" // e_acute) .and. .not. ft_utf8_valid("caf" // char(233)), "UTF-8 check")
  end subroutine terminal_text

  !> Reports print model and file text to a terminal.
  subroutine reports()
    type(ft_agent_result_t) :: agent
    type(ft_team_result_t) :: team
    character(len=:), allocatable :: bytes
    integer :: u

    allocate (agent%steps(2))
    agent%n_steps = 2
    agent%steps(1)%called_tool = .true.
    agent%steps(1)%tool_name = "a" // achar(27) // "[2J"
    agent%steps(1)%tool_output = "b" // achar(27) // "[2J"
    agent%steps(2)%model_text = "c" // achar(27) // "[2J"
    team%verdict = "pass"
    team%board%n_entries = 1
    team%board%entries(1)%author = "lead"
    team%board%entries(1)%key = "d" // achar(27) // "[2J"
    team%board%entries(1)%value = "e" // achar(27) // "[2J"
    open (newunit=u, file=path, status="replace", action="write")
    call ft_print_agent_report("m", agent, u)
    call ft_print_team_report("m", team, u)
    close (u)
    call slurp(path, bytes)
    call check(index(bytes, "[2J") > 0 .and. index(bytes, achar(27)) == 0, "no escape codes in agent and team reports")
  end subroutine reports

  subroutine slow_integral()
    character(len=:), allocatable :: out

    call ft_sci_integrate_str("sin(1000000*x)*1e30" // repeat("+x", 2000) // ";0;1", out, st)
    call check(st%code == FT_ERR_LIMIT, "an integral has a work limit")
    call ft_sci_integrate_str("x^2;0;3", out, st)
    call check(ft_is_ok(st) .and. index(out, "9.0") > 0, "a plain integral: " // out)
  end subroutine slow_integral

  subroutine hidden_files()
    type(ft_tool_call_t) :: request
    type(ft_mcp_server_t) :: server
    type(ft_context_t) :: context
    type(ft_tokenizer_t) :: tok
    character(len=:), allocatable :: text
    logical :: ok

    call ft_context_init(context)
    request%valid = .true.
    request%name = "read_file"
    request%arg_path = ".test_untrusted.tmp"
    call spill(".test_untrusted.tmp", "canary")
    call ft_agent_exec_tool(request, context, tok, text, ok)
    call check(.not. ok .and. index(text, "canary") == 0, "a model may not read a dot file")
    request%arg_path = "./.test_untrusted.tmp"
    call ft_agent_exec_tool(request, context, tok, text, ok)
    call check(.not. ok .and. index(text, "canary") == 0, "a dot file behind ./")
    request%name = "model_info"
    call ft_agent_exec_tool(request, context, tok, text, ok)
    call check(.not. ok .and. index(text, "hidden") > 0, "model_info refuses a dot file")
    call wipe(".test_untrusted.tmp")
    request%name = "read_file"
    request%arg_path = "d/TEST_U~1.TMP"
    call ft_agent_exec_tool(request, context, tok, text, ok)
    call check(.not. ok .and. index(text, "short names") > 0, "a Windows short name")
    call check(.not. server%allow_files, "MCP file reads are off by default")
    call spill(path, "notes")
    request%arg_path = path
    call ft_agent_exec_tool(request, context, tok, text, ok)
    call check(ok .and. index(text, "notes") > 0, "ordinary files still open")
    call check(.not. path_is_safe_relative("CONIN$") .and. .not. path_is_safe_relative("a/conout$.txt") .and. &
               .not. path_is_safe_relative("con .txt") .and. path_is_safe_relative("console.txt"), "device names")
  end subroutine hidden_files

  !> Repetition penalties must not depend on how much of a prompt was cached.
  subroutine cached_history()
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    integer(int32) :: prompt(8)
    integer(int32), allocatable :: fresh(:), again(:)
    integer :: start

    call wipe(path)
    call ft_gen_synthetic_llama_f32_gguf(path, 2, 64, 8, 4, 128, 32, .true., .false., st)
    call ft_model_load(path, model, st)
    call check(ft_is_ok(st), "history fixture")
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 32, st)
    call ft_workspace_init(ws, model%hp, st, 32)
    sp = ft_sampler_default()
    ! The bias makes the first prompt token win, unless the penalty sees it there.
    prompt = [44_int32, 271_int32, 276_int32, 5_int32, 9_int32, 30_int32, 31_int32, 40_int32]
    sp%bias_ids = prompt(1:1)
    sp%bias_vals = [40.0_real32]
    sp%presence_penalty = 80.0_real32
    call ft_kv_cache_reset(kv)
    call ft_generate_sampled_ref(model, kv, ws, prompt, 12, sp, rng, fresh, st, stop_on_eos=.false.)
    call check(ft_is_ok(st) .and. fresh(1) /= prompt(1), "fresh run")
    kv%n_used = 1
    call ft_generate_sampled_ref(model, kv, ws, prompt(2:), 1, sp, rng, again, st, stop_on_eos=.false., start_pos0=1)
    call check(ft_is_ok(st) .and. again(1) == prompt(1), "without the cached tokens the answer differs")
    do start = 1, 7, 3
      kv%n_used = start
      call ft_generate_sampled_ref(model, kv, ws, prompt(start+1:), 12, sp, rng, again, st, stop_on_eos=.false., &
                                   start_pos0=start, cached_ids=prompt(:start))
      call check(ft_is_ok(st) .and. all(again == fresh), "cached run equals fresh run")
    end do
    call ft_generate_sampled_ref(model, kv, ws, prompt(5:), 2, sp, rng, again, st, start_pos0=4, cached_ids=prompt(:3))
    call check(st%code == FT_ERR_INVALID_ARG, "the cached tokens must fill the prefix")
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt(5:), st, start_pos0=4)
    call check(st%code == FT_ERR_INVALID_ARG, "no start past the cached tokens")
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine cached_history

  !> A cache entry cut short by a full disk was never used and never replaced.
  subroutine damaged_prefix()
    type(ft_kv_cache_t) :: kv, back
    integer(int32) :: ids(3)
    character(len=64) :: sha, key
    character(len=:), allocatable :: file, whole, again
    integer :: matched

    ids = [3_int32, 1_int32, 2_int32]
    sha = repeat("a", 64)
    call ft_kv_cache_init(kv, 1, 2, 4, 8, st)
    call ft_kv_cache_init(back, 1, 2, 4, 8, st)
    kv%k = 1.5_real32
    kv%v = 2.5_real32
    kv%n_used = 3
    call ft_kv_radix_key(sha, kv%kv_type, ids, 3, key)
    file = "./" // key(:32) // ".ftkv"
    call wipe(file)
    call ft_kv_radix_save(".", kv, sha, ids, 3, st)
    call check(ft_is_ok(st), "save a prefix")
    call slurp(file, whole)
    call spill(file, whole(:len(whole) - 7))
    call ft_kv_radix_load_longest(".", back, sha, ids, matched, st)
    call check(matched == 0, "a short entry is not used")
    call ft_kv_radix_save(".", kv, sha, ids, 3, st)
    call check(ft_is_ok(st), "replace a short entry")
    call slurp(file, again)
    call check(again == whole, "the new entry is whole")
    call ft_kv_radix_load_longest(".", back, sha, ids, matched, st)
    call check(matched == 3, "and is used")
    call wipe(file)
    call ft_kv_cache_free(kv)
    call ft_kv_cache_free(back)
  end subroutine damaged_prefix
end program test_untrusted
