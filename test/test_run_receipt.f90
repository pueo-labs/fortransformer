!> Offline tests for multi-step agent and team run receipts (Issue #158):
!>   - Reused-prefix multi-step generation replayed bit-for-bit from an empty cache
!>     across ref, opt and par paths with F32 and F16 KV caches
!>   - Deterministic tool re-execution (calculator, units, memory_store/recall, read_file)
!>   - Exact divergence attribution: model (logits vs token), file change, tool mismatch,
!>     and team blackboard post mismatch
!>   - 10-step run receipt size check and untrusted/damaged file refusal
program test_run_receipt
  use fortransformer
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  implicit none

  character(len=*), parameter :: gguf = "test_run_receipt.tmp.gguf"
  character(len=*), parameter :: data_file = "test_run_receipt_data.tmp.txt"
  character(len=*), parameter :: agent_rec = "test_run_receipt_agent.tmp.txt"
  character(len=*), parameter :: team_rec = "test_run_receipt_team.tmp.txt"
  character(len=34) :: multi_rec = "test_run_receipt_multi_0_0.tmp.txt" !! distinct name per cache and path
  character(len=*), parameter :: ten_rec = "test_run_receipt_10step.tmp.txt"
  character(len=*), parameter :: bad_rec = "test_run_receipt_bad.tmp.txt"
  character(len=*), parameter :: single_rec = "test_run_receipt_single.tmp.txt"

  type(ft_status_t) :: st
  integer :: failed = 0

  call cleanup_all()
  call ft_gen_synthetic_qwen2_gguf(gguf, 1, 16, 2, 1, 32, 8192, .true., st)
  call check(ft_is_ok(st), "generate synthetic qwen2 fixture")
  call write_text(data_file, "pressure_kpa=101.325")

  call test_prefix_reuse_and_tools()
  call test_agent_and_team_e2e()
  call test_ten_step_size()
  call test_damaged_run_receipts()

  call cleanup_all()
  if (failed > 0) error stop 1
  print '(a)', "run receipt checks passed"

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

  subroutine cleanup_all()
    integer :: kv_i, p_i
    character(len=34) :: mpath
    call wipe(gguf)
    call wipe(data_file)
    call wipe(agent_rec)
    call wipe(team_rec)
    mpath = "test_run_receipt_multi_0_0.tmp.txt"
    do kv_i = FT_KV_F32, FT_KV_F16
      do p_i = 0, 2
        write (mpath(24:26), '(i1,"_",i1)') kv_i, p_i
        call wipe(mpath)
      end do
    end do
    call wipe(ten_rec)
    call wipe(bad_rec)
    call wipe(single_rec)
  end subroutine cleanup_all

  subroutine write_text(path, content)
    character(len=*), intent(in) :: path, content
    integer :: u
    open (newunit=u, file=path, status="replace", action="write", form="formatted")
    write (u, '(a)') content
    close (u)
  end subroutine write_text

  subroutine reset_srec(dst, rd, sn, rl, pfx, mstep)
    type(ft_run_step_receipt_t), intent(out) :: dst
    integer, intent(in) :: rd, sn, pfx
    character(len=*), intent(in) :: rl
    type(ft_receipt_t), intent(in) :: mstep
    dst%round = rd
    dst%step_num = sn
    dst%role = rl
    dst%reused_prefix = pfx
    dst%model_step = mstep
    dst%has_tool = .false.
    dst%tool_ok = .false.
    dst%tool_name = ""
    dst%tool_args_json = "{}"
    dst%tool_result_sha256 = ""
    dst%has_file = .false.
    dst%file_path = ""
    dst%file_sha256 = ""
  end subroutine reset_srec

  !> Build a 5-step KV-prefix-reusing agent run with deterministic tools + read_file,
  !> verify fresh-cache replay across F32/F16 caches and ref/opt/par paths, then check
  !> every divergence mode (file, tool, model logits, model token, unsafe path).
  subroutine test_prefix_reuse_and_tools()
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_context_t) :: ctx
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_run_receipt_t), allocatable :: rr, back, tampered
    type(ft_run_step_receipt_t) :: srec
    type(ft_receipt_t) :: mrec
    type(ft_run_receipt_diff_t) :: diff
    type(ft_tool_call_t) :: tcall
    integer(int32), allocatable :: prompt_ids(:), prev_ids(:), delta_ids(:), gen_ids(:)
    character(len=:), allocatable :: reply_txt, tool_out, tool_msg, call_str
    character(len=64) :: model_sha, f_sha
    integer :: s, i, n_match, start_p0, n_kv_gen, kv_i, p_i
    logical :: compacted, parsed, tool_ok, is_run, do_opt, do_par

    allocate (rr, back, tampered)
    call ft_model_load(gguf, model, st)
    call check(ft_is_ok(st), "load model for prefix reuse test")
    call ft_sha256_file(gguf, model_sha, st)
    call check(ft_is_ok(st), "hash model")

    sp = ft_sampler_default()
    sp%temperature = 0.0_real32

    do kv_i = FT_KV_F32, FT_KV_F16
      do p_i = 0, 2
        do_opt = (p_i == 1)
        do_par = (p_i == 2)
        call ft_model_cache_init(model, kv, 1024, st, kv_i)
        call check(ft_is_ok(st), "kv init")
        call ft_workspace_init(ws, model%hp, st, 1024)
        call check(ft_is_ok(st), "ws init")
        call ft_rng_seed(rng, 42_int64)
        call ft_context_init(ctx, "You are a deterministic test agent.")
        call ft_context_add_msg(ctx, "user", "Run five tool-using steps.")
        call ft_run_receipt_init(rr, FT_RUN_KIND_AGENT, model_sha, 42_int64, kv_i, &
                                 do_opt, do_par, .true., .true., st)
        call check(ft_is_ok(st), "run receipt init")

        allocate (prev_ids(0))
        do s = 1, 5
          call ft_context_render_tokens(ctx, model%tok, FT_CHAT_CHATML, .true., kv%n_ctx, &
                                        8, prompt_ids, compacted, st)
          call check(ft_is_ok(st), "render step prompt")
          n_match = 0
          if (.not. compacted .and. size(prev_ids) > 0) then
            do i = 1, min(size(prev_ids), min(size(prompt_ids) - 1, kv%n_used))
              if (prev_ids(i) /= prompt_ids(i)) exit
              n_match = i
            end do
          end if
          if (n_match > 0) then
            call ft_kv_cache_rewind(kv, n_match, start_p0)
          else
            call ft_kv_cache_reset(kv)
            start_p0 = 0
          end if
          if (s > 1) call check(start_p0 > 0, "KV prefix reused on step > 1")

          allocate (delta_ids(size(prompt_ids) - start_p0))
          delta_ids = prompt_ids(start_p0 + 1:)

          call ft_receipt_begin(mrec, model_sha, prompt_ids, 4, 42_int64, sp, kv_i, &
                                do_opt, do_par, .true., st)
          call check(ft_is_ok(st), "step receipt begin")
          call ft_generate_sampled_ref(model, kv, ws, delta_ids, 4, sp, rng, gen_ids, st, &
                                       use_opt=do_opt, use_par=do_par, deterministic=.true., &
                                       start_pos0=start_p0, cached_ids=prompt_ids(:start_p0), &
                                       receipt=mrec)
          deallocate (delta_ids)
          call check(ft_is_ok(st) .and. mrec%n_steps >= 1, "step generate with reused prefix")

          n_kv_gen = max(0, min(size(gen_ids), kv%n_used - size(prompt_ids)))
          deallocate (prev_ids)
          allocate (prev_ids(size(prompt_ids) + n_kv_gen))
          prev_ids(1:size(prompt_ids)) = prompt_ids
          if (n_kv_gen > 0) prev_ids(size(prompt_ids) + 1:) = gen_ids(1:n_kv_gen)

          call ft_tokenizer_detokenize(model%tok, gen_ids, reply_txt, st)
          if (.not. ft_is_ok(st)) reply_txt = "ok"

          call reset_srec(srec, 0, s, "agent", start_p0, mrec)

          select case (s)
          case (1)
            call_str = '<tool_call>{"name":"calculator","arguments":{"expr":"sqrt(1957^2 + 2026^2)"}}</tool_call>'
          case (2)
            call_str = '<tool_call>{"name":"memory_store","arguments":{"key":"k1","value":"42"}}</tool_call>'
          case (3)
            call_str = '<tool_call>{"name":"memory_recall","arguments":{"key":"k1"}}</tool_call>'
          case (4)
            call_str = '<tool_call>{"name":"read_file","arguments":{"path":"' // data_file // '"}}</tool_call>'
          case default
            call_str = ""
          end select

          if (len(call_str) > 0) then
            call ft_parse_tool_call(call_str, tcall, parsed)
            call check(parsed .and. tcall%valid, "parse scripted tool call")
            call ft_agent_exec_tool(tcall, ctx, model%tok, tool_out, tool_ok, .true.)
            call check(tool_ok, "execute deterministic tool")
            srec%has_tool = .true.
            srec%tool_ok = tool_ok
            srec%tool_name = tcall%name
            srec%tool_args_json = ft_agent_tool_args_json(tcall)
            call ft_sha256_string(tool_out, srec%tool_result_sha256)
            if (tcall%name == "read_file") then
              call ft_sha256_file(data_file, f_sha, st)
              call check(ft_is_ok(st), "hash read_file target")
              srec%has_file = .true.
              srec%file_path = data_file
              srec%file_sha256 = f_sha
            end if
            call ft_context_add_msg(ctx, "assistant", reply_txt)
            tool_msg = '<tool_response>{"tool":"' // ft_json_escape(tcall%name) // &
                       '","result":"' // ft_json_escape(tool_out) // '"}</tool_response>'
            call ft_context_add_msg(ctx, "user", tool_msg)
          else
            call ft_context_add_msg(ctx, "assistant", reply_txt)
          end if

          call ft_run_receipt_add_step(rr, srec, st)
          call check(ft_is_ok(st), "add step to run receipt")
          deallocate (prompt_ids, gen_ids)
        end do
        deallocate (prev_ids)

        write (multi_rec(24:26), '(i1,"_",i1)') kv_i, p_i
        call wipe(multi_rec)
        call ft_run_receipt_write(multi_rec, rr, st)
        call check(ft_is_ok(st), "write 5-step run receipt")
        call ft_run_receipt_write(multi_rec, rr, st)
        call check(st%code == FT_ERR_IO, "run receipt never overwrites existing file")

        call ft_receipt_is_run_file(multi_rec, is_run, st)
        call check(ft_is_ok(st) .and. is_run, "detect run-receipt header")
        call ft_run_receipt_read(multi_rec, back, st)
        call check(ft_is_ok(st) .and. back%n_steps == 5, "read 5-step run receipt")

        call ft_run_receipt_replay(model, back, diff, st)
        call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_SAME_BITS .and. &
                   diff%divergence_kind == FT_RUN_DIVERGE_NONE .and. &
                   diff%model_steps_checked == 5 .and. diff%tool_calls_checked == 4 .and. &
                   diff%files_checked == 1, &
                   "fresh-cache replay matches reused-prefix 5-step run bit-for-bit")

        call ft_kv_cache_free(kv)
        call ft_workspace_free(ws)
      end do
    end do

    ! Verify every divergence attribution on the last valid 5-step receipt (back):
    ! 1. Editing the file read by read_file names file + step 4 + read_file.
    call write_text(data_file, "pressure_kpa=109.500")
    call ft_run_receipt_replay(model, back, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_DIFFERENT .and. &
               diff%divergence_kind == FT_RUN_DIVERGE_FILE .and. &
               diff%first_step == 4 .and. diff%first_tool == "read_file", &
               "editing read_file target names file divergence at step 4")
    call write_text(data_file, "pressure_kpa=101.325")

    ! 2. Tampering a deterministic tool digest names tool + step 1 + calculator.
    tampered = back
    tampered%steps(1)%tool_result_sha256(1:1) = &
      merge("1", "0", tampered%steps(1)%tool_result_sha256(1:1) == "0")
    call ft_run_receipt_replay(model, tampered, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_DIFFERENT .and. &
               diff%divergence_kind == FT_RUN_DIVERGE_TOOL .and. &
               diff%first_step == 1 .and. diff%first_tool == "calculator", &
               "tampered tool digest names tool divergence at step 1")

    ! 3. Unsafe relative path in untrusted receipt is refused as file divergence.
    tampered = back
    tampered%steps(4)%file_path = "../outside.txt"
    call ft_run_receipt_replay(model, tampered, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_DIFFERENT .and. &
               diff%divergence_kind == FT_RUN_DIVERGE_FILE .and. diff%first_step == 4, &
               "unsafe file path in receipt is rejected safely")

    ! 4. Model logit-only divergence names model + step 2 + token 2 (same tokens).
    tampered = back
    tampered%steps(2)%model_step%steps(2)%digest(1:1) = &
      merge("1", "0", tampered%steps(2)%model_step%steps(2)%digest(1:1) == "0")
    call ft_run_receipt_replay(model, tampered, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_SAME_TOKENS .and. &
               diff%divergence_kind == FT_RUN_DIVERGE_MODEL .and. &
               diff%first_step == 2 .and. diff%first_token == 2, &
               "logit-only tamper reports same tokens at step 2 token 2")

    ! 5. Model token divergence names model + step 3 + token 1 (different).
    tampered = back
    tampered%steps(3)%model_step%steps(1)%token = tampered%steps(3)%model_step%steps(1)%token + 1_int32
    call ft_run_receipt_replay(model, tampered, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_DIFFERENT .and. &
               diff%divergence_kind == FT_RUN_DIVERGE_MODEL .and. &
               diff%first_step == 3 .and. diff%first_token == 1, &
               "token tamper reports model divergence at step 3 token 1")

    call ft_model_free(model)
  end subroutine test_prefix_reuse_and_tools

  !> End-to-end ft_agent_run and ft_team_run with run_receipt + blackboard digest check.
  subroutine test_agent_and_team_e2e()
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_context_t) :: ctx
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_agent_result_t) :: ares
    type(ft_team_result_t) :: tres
    type(ft_run_receipt_t), allocatable :: rr, back, tampered
    type(ft_run_receipt_diff_t) :: diff
    character(len=64) :: model_sha
    integer :: p_idx

    allocate (rr, back, tampered)
    call ft_model_load(gguf, model, st)
    call check(ft_is_ok(st), "load model for e2e")
    call ft_sha256_file(gguf, model_sha, st)
    call ft_model_cache_init(model, kv, 2048, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 2048)
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32

    ! Agent run receipt E2E
    call ft_context_init(ctx)
    call ft_rng_seed(rng, 7_int64)
    call ft_run_receipt_init(rr, FT_RUN_KIND_AGENT, model_sha, 7_int64, FT_KV_F32, &
                             .false., .false., .true., .true., st)
    call ft_agent_run(model, kv, ws, ctx, "Compute 2+2.", 2, 4, sp, rng, ares, st, &
                      chat_fmt=FT_CHAT_CHATML, no_think=.true., use_opt=.false., &
                      use_par=.false., deterministic=.true., run_receipt=rr, &
                      receipt_role="agent", receipt_round=0, receipt_seed=7_int64)
    call check(ft_is_ok(st) .and. rr%n_steps >= 1, "ft_agent_run recorded run receipt")
    call wipe(agent_rec)
    call ft_run_receipt_write(agent_rec, rr, st)
    call check(ft_is_ok(st), "write agent run receipt")
    call ft_run_receipt_read(agent_rec, back, st)
    call check(ft_is_ok(st), "read agent run receipt")
    call ft_run_receipt_replay(model, back, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_SAME_BITS, "replay agent run receipt same bits")

    ! Team run receipt E2E (planner + executor + verifier + blackboard posts)
    call ft_rng_seed(rng, 11_int64)
    call ft_run_receipt_init(rr, FT_RUN_KIND_TEAM, model_sha, 11_int64, FT_KV_F32, &
                             .false., .true., .true., .true., st)
    call ft_team_run(model, kv, ws, "Check the value.", 1, 2, 4, sp, rng, tres, st, &
                     chat_fmt=FT_CHAT_CHATML, no_think=.true., use_opt=.false., &
                     use_par=.true., deterministic=.true., run_receipt=rr, receipt_seed=11_int64)
    call check(ft_is_ok(st) .and. rr%n_steps >= 3 .and. rr%n_posts >= 4, &
               "ft_team_run recorded planner/executor/verifier steps and board posts")
    call wipe(team_rec)
    call ft_run_receipt_write(team_rec, rr, st)
    call check(ft_is_ok(st), "write team run receipt")
    call ft_run_receipt_read(team_rec, back, st)
    call check(ft_is_ok(st) .and. back%run_kind == FT_RUN_KIND_TEAM .and. back%n_posts == rr%n_posts, &
               "read team run receipt")
    call ft_run_receipt_replay(model, back, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_SAME_BITS .and. &
               diff%posts_checked >= 4, "replay team run receipt same bits + board posts")

    ! Tamper planner/plan blackboard digest -> board divergence.
    tampered = back
    p_idx = 0
    do while (p_idx < tampered%n_posts)
      p_idx = p_idx + 1
      if (tampered%posts(p_idx)%author == "planner" .and. tampered%posts(p_idx)%key == "plan") exit
    end do
    call check(p_idx >= 1 .and. p_idx <= tampered%n_posts, "locate planner/plan board digest")
    tampered%posts(p_idx)%value_sha256(1:1) = &
      merge("1", "0", tampered%posts(p_idx)%value_sha256(1:1) == "0")
    call ft_run_receipt_replay(model, tampered, diff, st)
    call check(ft_is_ok(st) .and. diff%outcome == FT_RECEIPT_DIFFERENT .and. &
               diff%divergence_kind == FT_RUN_DIVERGE_BOARD, &
               "tampered team blackboard digest reports board divergence")

    call ft_kv_cache_free(kv)
    call ft_workspace_free(ws)
    call ft_model_free(model)
  end subroutine test_agent_and_team_e2e

  !> Assumption 3: verify a 10-step run receipt stays compact enough to attach to an issue.
  subroutine test_ten_step_size()
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_run_receipt_t), allocatable :: rr
    type(ft_run_step_receipt_t) :: srec
    type(ft_receipt_t) :: mrec
    integer(int32) :: prompt(6)
    integer(int32), allocatable :: gids(:)
    character(len=64) :: model_sha
    integer :: s, u, ios
    integer(int64) :: fbytes

    allocate (rr)
    call ft_model_load(gguf, model, st)
    call ft_sha256_file(gguf, model_sha, st)
    call ft_model_cache_init(model, kv, 128, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 128)
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    prompt = [1_int32, 3_int32, 5_int32, 7_int32, 9_int32, 11_int32]

    call ft_run_receipt_init(rr, FT_RUN_KIND_AGENT, model_sha, 1_int64, FT_KV_F32, &
                             .false., .false., .true., .true., st)
    do s = 1, 10
      call ft_kv_cache_reset(kv)
      call ft_rng_seed(rng, 1_int64)
      call ft_receipt_begin(mrec, model_sha, prompt, 8, 1_int64, sp, FT_KV_F32, &
                            .false., .false., .true., st)
      call ft_generate_sampled_ref(model, kv, ws, prompt, 8, sp, rng, gids, st, &
                                   deterministic=.true., receipt=mrec)
      call reset_srec(srec, 0, s, "agent", 0, mrec)
      call ft_run_receipt_add_step(rr, srec, st)
      deallocate (gids)
    end do

    call wipe(ten_rec)
    call ft_run_receipt_write(ten_rec, rr, st)
    call check(ft_is_ok(st), "write 10-step run receipt")
    open (newunit=u, file=ten_rec, status="old", action="read", iostat=ios)
    fbytes = -1_int64
    if (ios == 0) then
      inquire (unit=u, size=fbytes, iostat=ios)
      close (u)
    end if
    call check(fbytes > 0_int64 .and. fbytes < 65536_int64, "10-step run receipt stays compact (< 64 KiB)")

    ! Also verify ft_receipt_is_run_file returns .false. on a single-turn receipt.
    call wipe(single_rec)
    call ft_receipt_write(single_rec, mrec, st)
    call check(ft_is_ok(st), "write single-turn receipt")
    block
      logical :: is_run
      call ft_receipt_is_run_file(single_rec, is_run, st)
      call check(ft_is_ok(st) .and. .not. is_run, "single-turn receipt is not misclassified as run receipt")
    end block

    call ft_kv_cache_free(kv)
    call ft_workspace_free(ws)
    call ft_model_free(model)
  end subroutine test_ten_step_size

  !> Untrusted / damaged run-receipt files must all be rejected cleanly.
  subroutine test_damaged_run_receipts()
    character(len=2048), allocatable :: lines(:)
    character(len=2048) :: kept
    integer :: n, u, ios, i, rsteps_at
    type(ft_run_receipt_t), allocatable :: back

    allocate (back)
    open (newunit=u, file=multi_rec, status="old", action="read")
    n = 0
    allocate (lines(2000))
    do
      read (u, '(a)', iostat=ios) lines(n + 1)
      if (ios /= 0) exit
      n = n + 1
    end do
    close (u)
    call check(n > 20, "loaded multi-step run receipt lines")

    rsteps_at = 0
    do i = 1, n
      if (index(lines(i), "run_steps ") == 1) rsteps_at = i
    end do
    call check(rsteps_at > 0, "found run_steps line")

    ! Unchanged copy + CRLF copy succeed.
    call save_lines(lines(:n), .false.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(ft_is_ok(st), "unchanged run receipt parses")
    call save_lines(lines(:n), .true.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(ft_is_ok(st), "CRLF run receipt parses")

    ! Bad magic
    kept = lines(1)
    lines(1) = "fortransformer receipt 1"
    call save_lines(lines(:n), .false.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(.not. ft_is_ok(st), "rejects wrong magic")
    lines(1) = kept

    ! Control character
    kept = lines(3)
    lines(3) = trim(kept) // achar(27)
    call save_lines(lines(:n), .false.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(.not. ft_is_ok(st), "rejects control character")
    lines(3) = kept

    ! Truncated file
    call save_lines(lines(:n - 1), .false.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(.not. ft_is_ok(st), "rejects truncated run receipt")

    ! Extra trailing line after end
    call save_lines([lines(:n), lines(n:n)], .false.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(.not. ft_is_ok(st), "rejects trailing text after end")

    ! Hostile run_steps count
    kept = lines(rsteps_at)
    lines(rsteps_at) = "run_steps 999999"
    call save_lines(lines(:n), .false.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(.not. ft_is_ok(st), "rejects oversized run_steps")
    lines(rsteps_at) = "run_steps 0"
    call save_lines(lines(:n), .false.)
    call ft_run_receipt_read(bad_rec, back, st)
    call check(.not. ft_is_ok(st), "rejects zero run_steps")
    lines(rsteps_at) = kept
  end subroutine test_damaged_run_receipts

  subroutine save_lines(lines, crlf)
    character(len=*), intent(in) :: lines(:)
    logical, intent(in) :: crlf
    integer :: u, i
    call wipe(bad_rec)
    open (newunit=u, file=bad_rec, status="replace", action="write", access="stream", form="unformatted")
    do i = 1, size(lines)
      write (u) trim(lines(i))
      if (crlf) write (u) achar(13)
      write (u) achar(10)
    end do
    close (u)
  end subroutine save_lines

end program test_run_receipt
