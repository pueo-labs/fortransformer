!> Standalone external fpm consumer CLI for source-cited offline maintenance-note
!> extraction (Issue #42). Uses ONLY the public `fortransformer` library API.
program maintenance_extract_cli
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use fortransformer, only: ft_status_t, ft_is_ok, ft_sha256_file, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, FT_KV_F32, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free
  use maint_extract, only: maint_note_t, maint_result_t, maint_case_t, maint_score_t, &
                           maint_read_note_file, maint_read_note_stdin, &
                           maint_validate_result, maint_format_json, &
                           maint_extract_rules, maint_build_llm_prompt, &
                           maint_extract_llm, maint_build_synthetic_suite, &
                           maint_score_case, maint_print_scorecard
  implicit none

  integer :: n_args, idx
  logical :: do_bench, do_debug, has_model, has_sha, has_target, has_dump, use_par
  character(len=:), allocatable :: arg, note_path, model_path, expect_sha, target_tag, dump_dir

  n_args = command_argument_count()
  do_bench = .false.; do_debug = .false.; has_model = .false.
  has_sha = .false.; has_target = .false.; has_dump = .false.; use_par = .true.
  note_path = "-"; model_path = ""; expect_sha = ""; target_tag = ""; dump_dir = ""

  idx = 1
  do while (idx <= n_args)
    call get_arg_str(idx, arg)
    if (arg == "--benchmark") then
      do_bench = .true.; idx = idx + 1
    else if (arg == "--debug") then
      do_debug = .true.; idx = idx + 1
    else if (arg == "--ref") then
      use_par = .false.; idx = idx + 1
    else if (arg == "--target") then
      if (idx + 1 > n_args) then
        write (error_unit, '(a)') "error: --target requires a value"; stop 2
      end if
      call get_arg_str(idx + 1, target_tag); has_target = .true.; idx = idx + 2
    else if (arg == "--model") then
      if (idx + 1 > n_args) then
        write (error_unit, '(a)') "error: --model requires a value"; stop 2
      end if
      call get_arg_str(idx + 1, model_path); has_model = .true.; idx = idx + 2
    else if (arg == "--expect-sha") then
      if (idx + 1 > n_args) then
        write (error_unit, '(a)') "error: --expect-sha requires a value"; stop 2
      end if
      call get_arg_str(idx + 1, expect_sha); has_sha = .true.; idx = idx + 2
    else if (arg == "--dump-prompts") then
      if (idx + 1 > n_args) then
        write (error_unit, '(a)') "error: --dump-prompts requires a value"; stop 2
      end if
      call get_arg_str(idx + 1, dump_dir); has_dump = .true.; idx = idx + 2
    else if (len(arg) >= 2 .and. arg(1:1) == "-") then
      write (error_unit, '(a,a)') "error: unknown option: ", arg; stop 2
    else
      note_path = arg; idx = idx + 1
    end if
  end do

  if (do_bench) then
    call run_benchmark(has_model, model_path, has_sha, expect_sha, has_dump, dump_dir, do_debug, use_par)
  else
    call run_single(note_path, target_tag, has_model, model_path, has_sha, expect_sha, do_debug, use_par)
  end if

contains

  subroutine get_arg_str(k, val)
    integer, intent(in) :: k
    character(len=:), allocatable, intent(out) :: val
    integer :: l
    call get_command_argument(k, length=l)
    allocate (character(len=max(0, l)) :: val)
    if (l > 0) call get_command_argument(k, val)
  end subroutine get_arg_str

  subroutine verify_sha_if_requested(mpath, check_sha, expected)
    character(len=*), intent(in) :: mpath, expected
    logical, intent(in) :: check_sha
    character(len=64) :: actual
    type(ft_status_t) :: st

    if (.not. check_sha) return
    call ft_sha256_file(mpath, actual, st)
    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,a)') "error: SHA-256 check failed: ", st%message
      stop 1
    end if
    if (actual /= trim(expected)) then
      write (error_unit, '(a,a,a,a)') "error: SHA-256 mismatch: expected ", &
        trim(expected), " got ", actual
      stop 1
    end if
  end subroutine verify_sha_if_requested

  subroutine run_single(npath, tgt, with_model, mpath, check_sha, exp_sha, dbg, par_flag)
    character(len=*), intent(in) :: npath, tgt, mpath, exp_sha
    logical, intent(in) :: with_model, check_sha, dbg, par_flag
    type(maint_note_t) :: note
    type(maint_result_t) :: res
    type(ft_status_t) :: st
    logical :: valid
    character(len=:), allocatable :: reason

    if (npath == "-") then
      call maint_read_note_stdin(note, st)
    else
      call maint_read_note_file(npath, note, st)
    end if
    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if

    if (with_model) then
      call run_single_llm(note, tgt, mpath, check_sha, exp_sha, dbg, par_flag)
    else
      call maint_extract_rules(note, tgt, res)
      call maint_validate_result(note, res, valid, reason)
      if (.not. valid) then
        write (error_unit, '(a,a)') "validation_error: ", reason
        stop 1
      end if
      write (output_unit, '(a)') maint_format_json(res)
    end if
  end subroutine run_single

  subroutine run_single_llm(note, tgt, mpath, check_sha, exp_sha, dbg, par_flag)
    type(maint_note_t), intent(in) :: note
    character(len=*), intent(in) :: tgt, mpath, exp_sha
    logical, intent(in) :: check_sha, dbg, par_flag
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    type(maint_result_t) :: res
    logical :: valid
    character(len=:), allocatable :: reason, raw_out
    integer :: ctx_cap

    call verify_sha_if_requested(mpath, check_sha, exp_sha)
    call ft_model_load(mpath, model, st)
    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if
    ctx_cap = min(1024, model%hp%n_ctx)
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, ctx_cap, st, FT_KV_F32)
    if (.not. ft_is_ok(st)) then
      call ft_model_free(model)
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) then
      call ft_kv_cache_free(kv); call ft_model_free(model)
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if
    call maint_extract_llm(model, kv, ws, note, tgt, res, valid, reason, raw_out, st, use_par=par_flag)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)

    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if
    if (dbg) write (error_unit, '(a,a)') "debug_raw_continuation: ", raw_out
    if (.not. valid) then
      write (error_unit, '(a,a)') "validation_error: ", reason
      stop 1
    end if
    write (output_unit, '(a)') maint_format_json(res)
  end subroutine run_single_llm

  subroutine run_benchmark(with_model, mpath, check_sha, exp_sha, do_dump, ddir, dbg, par_flag)
    logical, intent(in) :: with_model, check_sha, do_dump, dbg, par_flag
    character(len=*), intent(in) :: mpath, exp_sha, ddir
    type(maint_case_t), allocatable :: cases(:)
    type(maint_result_t) :: res
    type(maint_score_t) :: sc_rules
    type(ft_status_t) :: st
    logical :: valid
    character(len=:), allocatable :: reason, prm
    integer :: i, u, ios

    call maint_build_synthetic_suite(cases, st)
    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if

    if (do_dump) then
      do i = 1, size(cases)
        prm = maint_build_llm_prompt(cases(i)%note, cases(i)%target_tag)
        open (newunit=u, file=trim(ddir) // "/" // cases(i)%id // ".prompt.txt", &
              status="replace", action="write", iostat=ios)
        if (ios == 0) then
          write (u, '(a)', advance='no') prm
          close (u)
        end if
      end do
    end if

    do i = 1, size(cases)
      call maint_extract_rules(cases(i)%note, cases(i)%target_tag, res)
      call maint_validate_result(cases(i)%note, res, valid, reason)
      call maint_score_case(cases(i), res, valid, sc_rules)
    end do
    call maint_print_scorecard("Predeclared Rules-Only Fortran Baseline", sc_rules, output_unit)

    if (with_model) then
      call run_benchmark_llm(cases, mpath, check_sha, exp_sha, dbg, par_flag)
    end if
  end subroutine run_benchmark

  subroutine run_benchmark_llm(cases, mpath, check_sha, exp_sha, dbg, par_flag)
    type(maint_case_t), intent(in) :: cases(:)
    character(len=*), intent(in) :: mpath, exp_sha
    logical, intent(in) :: check_sha, dbg, par_flag
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    type(maint_result_t) :: res
    type(maint_score_t) :: sc_llm
    logical :: valid
    character(len=:), allocatable :: reason, raw_out
    integer :: i, ctx_cap

    call verify_sha_if_requested(mpath, check_sha, exp_sha)
    call ft_model_load(mpath, model, st)
    if (.not. ft_is_ok(st)) then
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if
    ctx_cap = min(1024, model%hp%n_ctx)
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, ctx_cap, st, FT_KV_F32)
    if (.not. ft_is_ok(st)) then
      call ft_model_free(model)
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) then
      call ft_kv_cache_free(kv); call ft_model_free(model)
      write (error_unit, '(a,a)') "error: ", st%message
      stop 1
    end if

    do i = 1, size(cases)
      call maint_extract_llm(model, kv, ws, cases(i)%note, cases(i)%target_tag, &
                             res, valid, reason, raw_out, st, use_par=par_flag)
      if (.not. ft_is_ok(st)) then
        write (error_unit, '(a,a)') "error: ", st%message
        stop 1
      end if
      call maint_score_case(cases(i), res, valid, sc_llm)
      write (output_unit, '(2x,a18,2x,a,2x,l1,2x,a)') cases(i)%id, &
        maint_format_json(res), valid, trim(reason)
      if (dbg) write (error_unit, '(4x,a,a)') "raw: ", raw_out
    end do
    call maint_print_scorecard("fortransformer LLM (" // model%hp%name // ")", sc_llm, output_unit)

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
  end subroutine run_benchmark_llm

end program maintenance_extract_cli
