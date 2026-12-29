!> 100% standard Fortran 2018 static auditor enforcing the repository
!> language rule (Issue #10): no C interop, no OpenMP/OpenACC directives,
!> no library-routed matmul flags, no fpm dependencies, and no intrinsic
!> reductions in reference-path kernel modules.
!>
!> Usage:
!>   fpm test                          (runs self-tests + default file set)
!>   fpm test test_language_rule -- \
!>     --src <file> ... --ref <file> ... --manifest <file> --ci <file>
program test_language_rule
  use, intrinsic :: iso_fortran_env, only: error_unit, iostat_end, iostat_eor
  implicit none

  integer :: n_args, idx, violations, files_checked
  character(len=:), allocatable :: arg, path

  violations = 0
  files_checked = 0

  call run_self_tests()

  n_args = command_argument_count()
  if (n_args == 0) then
    call check_file("fpm.toml", "manifest", violations, files_checked)
    call check_file(".github/workflows/ci.yml", "ci", violations, files_checked)
    call check_file(".github/workflows/release.yml", "ci", violations, files_checked)
    call check_file("src/fortransformer.f90", "src", violations, files_checked)
    call check_file("src/core/ft_kinds.f90", "src", violations, files_checked)
    call check_file("src/core/ft_status.f90", "src", violations, files_checked)
    call check_file("src/core/ft_bytes.f90", "src", violations, files_checked)
    call check_file("src/core/ft_f16.f90", "src", violations, files_checked)
    call check_file("src/core/ft_sha256.f90", "src", violations, files_checked)
    call check_file("src/core/ft_pqc_hash.f90", "src", violations, files_checked)
    call check_file("src/core/ft_slh_dsa.f90", "src", violations, files_checked)
    call check_file("src/core/ft_sci_tools.f90", "src", violations, files_checked)
    call check_file("src/core/ft_math_portable.f90", "src", violations, files_checked)
    call check_file("src/core/ft_ui.f90", "src", violations, files_checked)
    call check_file("src/format/ft_qwen4_layout.f90", "src", violations, files_checked)
    call check_file("src/format/ft_gguf.f90", "src", violations, files_checked)
    call check_file("src/format/ft_safetensors.f90", "src", violations, files_checked)
    call check_file("src/format/ft_utf8.f90", "src", violations, files_checked)
    call check_file("src/format/ft_unicode.f90", "src", violations, files_checked)
    call check_file("src/format/ft_bpe.f90", "src", violations, files_checked)
    call check_file("src/format/ft_tokenizer.f90", "src", violations, files_checked)
    call check_file("src/format/ft_chat.f90", "src", violations, files_checked)
    call check_file("src/kernels/ft_kernels_ref.f90", "ref", violations, files_checked)
    call check_file("src/kernels/ft_quant_ref.f90", "ref", violations, files_checked)
    call check_file("src/kernels/ft_kquants_ref.f90", "ref", violations, files_checked)
    call check_file("src/kernels/ft_lowbit_ref.f90", "ref", violations, files_checked)
    call check_file("src/kernels/ft_qwen4_ref.f90", "ref", violations, files_checked)
    call check_file("src/kernels/ft_kernels_opt.f90", "src", violations, files_checked)
    call check_file("src/kernels/ft_kernels_par.f90", "src", violations, files_checked)
    call check_file("src/kernels/ft_deltanet.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_kv_cache.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_kv_pool.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_model.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_rng.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_sampler.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_forward.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_speculative.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_agent.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_decision.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_constrained.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_schema.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_experts.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_lora.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_receipt.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_memory.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_team.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_mcp.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_graph.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_a2a.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_pi.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_session_store.f90", "src", violations, files_checked)
    call check_file("src/engine/ft_retrieval.f90", "src", violations, files_checked)
    call check_file("src/verify/ft_parity.f90", "src", violations, files_checked)
    call check_file("src/verify/ft_bench.f90", "src", violations, files_checked)
    call check_file("src/verify/ft_eval.f90", "src", violations, files_checked)
    call check_file("src/verify/ft_trace_lab.f90", "src", violations, files_checked)
    call check_file("src/verify/ft_fixture_gen.f90", "src", violations, files_checked)
    call check_file("src/verify/ft_terminal_svg.f90", "src", violations, files_checked)
    call check_file("src/verify/ft_lava.f90", "src", violations, files_checked)
    call check_file("app/main.f90", "src", violations, files_checked)
    call check_file("test/check.f90", "src", violations, files_checked)
    call check_file("test/test_bytes.f90", "src", violations, files_checked)
    call check_file("test/test_f16.f90", "src", violations, files_checked)
    call check_file("test/test_f16_bf16_kv.f90", "src", violations, files_checked)
    call check_file("test/test_decision.f90", "src", violations, files_checked)
    call check_file("test/test_qwen4.f90", "src", violations, files_checked)
    call check_file("test/test_qwen4_kernels.f90", "src", violations, files_checked)
    call check_file("test/test_gguf.f90", "src", violations, files_checked)
    call check_file("test/test_tokenizer.f90", "src", violations, files_checked)
    call check_file("test/test_bpe_chat.f90", "src", violations, files_checked)
    call check_file("test/test_kernels_ref.f90", "src", violations, files_checked)
    call check_file("test/test_quant.f90", "src", violations, files_checked)
    call check_file("test/test_kquants.f90", "src", violations, files_checked)
    call check_file("test/test_forward.f90", "src", violations, files_checked)
    call check_file("test/test_parity.f90", "src", violations, files_checked)
    call check_file("test/test_opt_bench.f90", "src", violations, files_checked)
    call check_file("test/test_par_dc.f90", "src", violations, files_checked)
    call check_file("test/test_kquant_i8_dot.f90", "src", violations, files_checked)
    call check_file("test/test_prefill_ffn.f90", "src", violations, files_checked)
    call check_file("test/test_rng_sampler.f90", "src", violations, files_checked)
    call check_file("test/test_repro.f90", "src", violations, files_checked)
    call check_file("test/test_receipt.f90", "src", violations, files_checked)
    call check_file("test/test_run_receipt.f90", "src", violations, files_checked)
    call check_file("test/test_kv_pool.f90", "src", violations, files_checked)
    call check_file("test/test_schema.f90", "src", violations, files_checked)
    call check_file("test/test_experts.f90", "src", violations, files_checked)
    call check_file("test/test_lora.f90", "src", violations, files_checked)
    call check_file("test/test_memory.f90", "src", violations, files_checked)
    call check_file("test/test_model_rules.f90", "src", violations, files_checked)
    call check_file("test/test_trace_lab.f90", "src", violations, files_checked)
    call check_file("test/test_sha256.f90", "src", violations, files_checked)
    call check_file("test/test_phase_b.f90", "src", violations, files_checked)
    call check_file("test/test_eval.f90", "src", violations, files_checked)
    call check_file("test/test_phase_d1.f90", "src", violations, files_checked)
    call check_file("test/test_agent.f90", "src", violations, files_checked)
    call check_file("test/test_moe.f90", "src", violations, files_checked)
    call check_file("test/test_json_rfc8259.f90", "src", violations, files_checked)
    call check_file("test/test_phase_e.f90", "src", violations, files_checked)
    call check_file("test/test_session_retrieval.f90", "src", violations, files_checked)
    call check_file("test/test_checkpoint.f90", "src", violations, files_checked)
    call check_file("test/test_pqc_hash.f90", "src", violations, files_checked)
    call check_file("test/test_security_fuzz.f90", "src", violations, files_checked)
    call check_file("test/test_wave15_perf.f90", "src", violations, files_checked)
    call check_file("test/test_wave16_pqc_sci.f90", "src", violations, files_checked)
    call check_file("test/test_slh_acvp.f90", "src", violations, files_checked)
    call check_file("test/test_wave17_llama_utils.f90", "src", violations, files_checked)
    call check_file("test/test_wave18_hardening_roadmap.f90", "src", violations, files_checked)
    call check_file("test/test_signal_lava.f90", "src", violations, files_checked)
    call check_file("test/test_ui.f90", "src", violations, files_checked)
    call check_file("test/test_language_rule.f90", "src", violations, files_checked)
    call check_file("example/minimal_generate.f90", "src", violations, files_checked)
    call check_file("example/stream_and_probs.f90", "src", violations, files_checked)
    call check_file("example/measure_graph.f90", "src", violations, files_checked)
    call check_file("example/measure_projection.f90", "src", violations, files_checked)
    call check_file("example/route_numerics.f90", "src", violations, files_checked)
    call check_file("example/measure_prompt.f90", "src", violations, files_checked)
    call check_file("example/decision_model.f90", "src", violations, files_checked)
    call check_file("example/inspect_qwen4.f90", "src", violations, files_checked)
    call check_file("example/measure_routing.f90", "src", violations, files_checked)
    call check_file("example/release_fixture.f90", "src", violations, files_checked)
    call check_file("example/prefill_sweep.f90", "src", violations, files_checked)
    call check_file("example/trace_lab.f90", "src", violations, files_checked)
    call check_file("example/measure_model.f90", "src", violations, files_checked)
    call check_file("example/measure_moe.f90", "src", violations, files_checked)
    call check_file("example/measure_schema.f90", "src", violations, files_checked)
    call check_file("example/measure_experts.f90", "src", violations, files_checked)
    call check_file("example/measure_lora.f90", "src", violations, files_checked)
  else
    idx = 1
    do while (idx <= n_args)
      call get_arg_alloc(idx, arg)
      if (arg == "--src" .or. arg == "--ref" .or. &
          arg == "--manifest" .or. arg == "--ci") then
        if (idx + 1 > n_args) error stop "missing path after flag"
        call get_arg_alloc(idx + 1, path)
        select case (arg)
        case ("--src")
          call check_file(path, "src", violations, files_checked)
        case ("--ref")
          call check_file(path, "ref", violations, files_checked)
        case ("--manifest")
          call check_file(path, "manifest", violations, files_checked)
        case ("--ci")
          call check_file(path, "ci", violations, files_checked)
        end select
        idx = idx + 2
      else
        call check_file(arg, "src", violations, files_checked)
        idx = idx + 1
      end if
    end do
  end if

  if (violations > 0) then
    write (error_unit, '(a,i0,a,i0,a)') &
      "language rule check FAILED: ", violations, &
      " violation(s) across ", files_checked, " file(s)"
    error stop 1
  end if

  print '(a,i0,a)', "language rule checks passed (", files_checked, " files scanned)"

contains

  !> Self-tests verify that every banned pattern is caught and benign code passes.
  !> Test strings are assembled by concatenation so this file stays free of raw
  !> banned tokens.
  subroutine run_self_tests()
    character(len=:), allocatable :: reason

    call assert_flagged("use " // "iso_c_" // "binding", "src", .false., &
                        "must reject C binding module")
    call assert_flagged("  USE " // "ISO_C_" // "BINDING, only: c_int", "src", .false., &
                        "must reject uppercase C binding module")
    call assert_flagged("subroutine f() " // "bind(" // "c)", "src", .false., &
                        "must reject C bind attribute")
    call assert_flagged("subroutine f() " // "bind ( C , name='f' )", "src", .false., &
                        "must reject spaced C bind attribute")
    call assert_flagged("  !" // "$omp parallel do", "src", .false., &
                        "must reject OpenMP directive")
    call assert_flagged("!" // "$OMP target", "src", .false., &
                        "must reject uppercase OpenMP directive")
    call assert_flagged("!" // "$acc kernels", "src", .false., &
                        "must reject OpenACC directive")
    call assert_flagged("!" // "$ print *, 1", "src", .false., &
                        "must reject OpenMP conditional sentinel")
    call assert_flagged("use " // "omp_" // "lib", "src", .false., &
                        "must reject OpenMP runtime module")
    call assert_flagged("use " // "cu" // "tensorex", "src", .false., &
                        "must reject vendor tensor module")
    call assert_flagged("open(u, file='x', con" // "vert='big_endian')", "src", .false., &
                        "must reject vendor endian specifier")

    ! Reference-path kernel rules
    call assert_flagged("y = " // "mat" // "mul(w, x)", "ref", .false., &
                        "must reject matmul in reference path")
    call assert_flagged("s = " // "dot_" // "product(a, b)", "ref", .false., &
                        "must reject dot_product in reference path")
    call assert_flagged("s = " // "su" // "m(x)", "ref", .false., &
                        "must reject sum intrinsic in reference path")

    ! Benign Fortran lines must not false-positive
    call assert_clean("! plain comment mentioning bind and sum(x)", "ref", .false.)
    call assert_clean("s = checksum(x) + my_sum(y)", "ref", .false.)
    call assert_clean("print '(a)', 'summary: ok'", "ref", .false.)
    call assert_clean("do concurrent (i = 1:n)", "src", .false.)

    ! Continuation-joining catches line-split C binding and reference intrinsics
    call assert_flagged(join_continued_code("subroutine f() bind &", "  (c)"), &
                        "src", .false., "must reject continuation-split C bind attribute")
    call assert_flagged(join_continued_code("s = su" // "m &", "  (x)"), &
                        "ref", .false., "must reject continuation-split sum(")

    ! Extras module allows C interop only, still rejects OpenMP directives
    call assert_clean("use " // "iso_c_" // "binding", "src", .true.)
    call assert_flagged("!" // "$omp parallel", "src", .true., &
                        "extras module must still reject OpenMP")

    ! Manifest and CI rules
    call assert_flagged("[depend" // "encies]", "manifest", .false., &
                        "must reject manifest dependencies table")
    call assert_flagged("default = ['extras']", "manifest", .false., &
                        "must reject extras enabled in default profile")
    call assert_flagged("flags = '-O3 " // "-fexternal-" // "blas'", "manifest", .false., &
                        "must reject external BLAS flag")
    call assert_flagged("flags = '-O3 " // "-fexternal-" // "blas64'", "manifest", .false., &
                        "must reject external BLAS64 flag")
    call assert_flagged("flags = '" // "-q" // "mkl'", "manifest", .false., &
                        "must reject MKL flag")
    call assert_flagged("flags = '" // "-cuda" // "lib'", "manifest", .false., &
                        "must reject cudalib flag")
    call assert_flagged("flags = '" // "-qopt-" // "matmul'", "manifest", .false., &
                        "must reject qopt-matmul flag")
    call assert_flagged("flags = '" // "-f" // "unsigned'", "manifest", .false., &
                        "must reject non-standard unsigned flag")
    call assert_flagged("run: gfortran " // "-fexternal-" // "blas a.f90", "ci", .false., &
                        "must reject external BLAS in CI")

    ! Clean manifest and CI lines
    call check_line("strict.gfortran.flags = '-std=f2018 -Wall -Wextra'", &
                    "manifest", .false., reason)
    if (len(reason) > 0) error stop "self-test false positive on clean manifest line"
    call check_line("run: fpm test --profile strict # comment", "ci", .false., reason)
    if (len(reason) > 0) error stop "self-test false positive on clean CI line"
  end subroutine run_self_tests

  subroutine assert_flagged(line, kind, is_extras, msg)
    character(len=*), intent(in) :: line, kind, msg
    logical, intent(in) :: is_extras
    character(len=:), allocatable :: reason

    call check_line(line, kind, is_extras, reason)
    if (len(reason) == 0) then
      write (error_unit, '(a,a,a,a)') "self-test failed: ", msg, " | line: ", line
      error stop 1
    end if
  end subroutine assert_flagged

  subroutine assert_clean(line, kind, is_extras)
    character(len=*), intent(in) :: line, kind
    logical, intent(in) :: is_extras
    character(len=:), allocatable :: reason

    call check_line(line, kind, is_extras, reason)
    if (len(reason) > 0) then
      write (error_unit, '(a,a,a,a)') "self-test false positive (", reason, "): ", line
      error stop 1
    end if
  end subroutine assert_clean

  subroutine check_file(path, kind, violations, files_checked)
    character(len=*), intent(in) :: path, kind
    integer, intent(inout) :: violations, files_checked
    integer :: unit, ios, line_no, stmt_start
    logical :: eof, is_extras, is_fortran
    character(len=:), allocatable :: line, reason, pending, joined

    open (newunit=unit, file=path, status="old", action="read", iostat=ios)
    if (ios /= 0) then
      write (error_unit, '(a,a)') "language rule check: cannot open file: ", path
      violations = violations + 1
      return
    end if

    is_extras = is_extras_path(path)
    is_fortran = (kind == "src" .or. kind == "ref")
    files_checked = files_checked + 1
    line_no = 0
    stmt_start = 0
    pending = ""

    do
      call read_line(unit, line, eof, ios)
      if (ios /= 0) then
        write (error_unit, '(a,a)') "language rule check: read error in: ", path
        violations = violations + 1
        exit
      end if
      if (eof) exit
      line_no = line_no + 1

      call check_line(line, kind, is_extras, reason)
      if (len(reason) > 0) then
        write (error_unit, '(a,a,i0,a,a)') trim(path), ":", line_no, ": ", reason
        violations = violations + 1
      end if

      if (is_fortran) then
        if (len(pending) > 0) then
          if (len_trim(strip_fortran_comments_and_strings(to_lower(line))) > 0) then
            joined = join_continued_code(pending, line)
            if (has_continuation(line)) then
              pending = joined
            else
              call check_fortran_line(joined, kind == "ref", is_extras, reason)
              if (len(reason) > 0) then
                write (error_unit, '(a,a,i0,a,a)') &
                  trim(path), ":", stmt_start, ": ", reason
                violations = violations + 1
              end if
              pending = ""
            end if
          end if
        else if (has_continuation(line)) then
          pending = line
          stmt_start = line_no
        end if
      end if

      if (kind == "manifest" .or. kind == "ci") then
        call report_parallel_flags(path, line_no, line)
      end if
    end do

    if (is_fortran .and. len(pending) > 0) then
      call check_fortran_line(pending, kind == "ref", is_extras, reason)
      if (len(reason) > 0) then
        write (error_unit, '(a,a,i0,a,a)') &
          trim(path), ":", stmt_start, ": ", reason
        violations = violations + 1
      end if
    end if

    close (unit)
  end subroutine check_file

  pure logical function is_extras_path(path)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: low
    character(len=1), parameter :: bs = achar(92)

    low = to_lower(path)
    is_extras_path = (index(low, "src/extras/ft_extras.f90") > 0) .or. &
                     (index(low, "src" // bs // "extras" // bs // "ft_extras.f90") > 0)
  end function is_extras_path

  subroutine report_parallel_flags(path, line_no, line)
    character(len=*), intent(in) :: path, line
    integer, intent(in) :: line_no
    character(len=:), allocatable :: low

    low = strip_hash_comment(to_lower(line))
    if (index(low, "-fdo-concurrent-to-openmp") > 0 .or. &
        index(low, "-ftree-parallelize-loops") > 0 .or. &
        index(low, "-stdpar") > 0 .or. &
        index(low, "-fopenmp-target-do-concurrent") > 0) then
      print '(a,a,a,i0,a,a)', "info: documented parallel flag at ", &
        trim(path), ":", line_no, ": ", trim(adjustl(line))
    end if
  end subroutine report_parallel_flags

  pure subroutine check_line(line, kind, is_extras, reason)
    character(len=*), intent(in) :: line, kind
    logical, intent(in) :: is_extras
    character(len=:), allocatable, intent(out) :: reason

    select case (kind)
    case ("src", "ref")
      call check_fortran_line(line, kind == "ref", is_extras, reason)
    case ("manifest")
      call check_manifest_line(line, reason)
    case ("ci")
      call check_ci_line(line, reason)
    case default
      reason = "unknown check kind"
    end select
  end subroutine check_line

  pure subroutine check_fortran_line(line, is_ref, is_extras, reason)
    character(len=*), intent(in) :: line
    logical, intent(in) :: is_ref, is_extras
    character(len=:), allocatable, intent(out) :: reason
    character(len=:), allocatable :: low, trimmed, code

    reason = ""
    low = to_lower(line)
    trimmed = trim(adjustl(low))

    ! Directives are comment-prefixed and must be checked before stripping comments.
    if (starts_with(trimmed, "!" // "$omp")) then
      reason = "OpenMP directive is forbidden in source"
      return
    end if
    if (starts_with(trimmed, "!" // "$acc")) then
      reason = "OpenACC directive is forbidden in source"
      return
    end if
    if (starts_with(trimmed, "!" // "$ ")) then
      reason = "OpenMP conditional sentinel is forbidden in source"
      return
    end if

    code = strip_fortran_comments_and_strings(low)
    if (len_trim(code) == 0) return

    if (.not. is_extras) then
      if (has_word(code, "iso_c_" // "binding")) then
        reason = "C interop module is forbidden outside the optional extras module"
        return
      end if
      if (has_bind_c(code)) then
        reason = "C binding attribute is forbidden outside the optional extras module"
        return
      end if
    end if

    if (has_word(code, "omp_" // "lib")) then
      reason = "OpenMP runtime module is forbidden in source"
      return
    end if
    if (has_word(code, "cu" // "tensorex")) then
      reason = "vendor tensor extension module is forbidden in source"
      return
    end if
    if (has_keyword_assignment(code, "con" // "vert")) then
      reason = "vendor stream byte-order extension is forbidden; decode bytes explicitly"
      return
    end if

    if (is_ref) then
      if (has_call(code, "mat" // "mul")) then
        reason = "compiler matmul intrinsic is forbidden in reference-path modules"
        return
      end if
      if (has_call(code, "dot_" // "product")) then
        reason = "compiler dot_product intrinsic is forbidden in reference-path modules"
        return
      end if
      if (has_call(code, "su" // "m")) then
        reason = "compiler sum intrinsic is forbidden in reference-path modules"
        return
      end if
    end if
  end subroutine check_fortran_line

  pure subroutine check_manifest_line(line, reason)
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: reason
    character(len=:), allocatable :: low, trimmed

    reason = ""
    low = strip_hash_comment(to_lower(line))
    trimmed = trim(adjustl(low))
    if (len(trimmed) == 0) return

    if (index(trimmed, "[depend" // "encies]") > 0 .or. &
        index(trimmed, "[dev-depend" // "encies]") > 0) then
      reason = "fpm manifest must have zero dependencies"
      return
    end if

    if (starts_with(trimmed, "default") .and. index(trimmed, "extras") > 0) then
      reason = "optional extras module must not be enabled in the default profile"
      return
    end if

    call check_banned_flags(low, reason)
  end subroutine check_manifest_line

  pure subroutine check_ci_line(line, reason)
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: reason
    character(len=:), allocatable :: low

    reason = ""
    low = strip_hash_comment(to_lower(line))
    if (len_trim(low) == 0) return

    call check_banned_flags(low, reason)
  end subroutine check_ci_line

  pure subroutine check_banned_flags(low, reason)
    character(len=*), intent(in) :: low
    character(len=:), allocatable, intent(out) :: reason

    reason = ""
    if (index(low, "-fexternal-" // "blas64") > 0 .or. &
        index(low, "-fexternal-" // "blas") > 0) then
      reason = "external BLAS routing flag is forbidden"
      return
    end if
    if (index(low, "-q" // "mkl") > 0) then
      reason = "vendor MKL linking flag is forbidden"
      return
    end if
    if (index(low, "-cuda" // "lib") > 0) then
      reason = "vendor CUDA library flag is forbidden"
      return
    end if
    if (index(low, "-qopt-" // "matmul") > 0) then
      reason = "library matmul replacement flag is forbidden"
      return
    end if
    if (index(low, "-f" // "unsigned") > 0) then
      reason = "non-standard unsigned extension flag is forbidden"
      return
    end if
    if (has_word(low, "cu" // "tensorex")) then
      reason = "vendor tensor extension module is forbidden"
      return
    end if
  end subroutine check_banned_flags

  pure logical function has_continuation(line)
    character(len=*), intent(in) :: line
    character(len=:), allocatable :: code
    integer :: n

    code = trim(strip_fortran_comments_and_strings(to_lower(line)))
    n = len(code)
    if (n == 0) then
      has_continuation = .false.
    else
      has_continuation = (code(n:n) == '&')
    end if
  end function has_continuation

  pure function join_continued_code(prev_line, next_line) result(joined)
    character(len=*), intent(in) :: prev_line, next_line
    character(len=:), allocatable :: joined, p, q
    integer :: np

    p = trim(strip_fortran_comments_and_strings(to_lower(prev_line)))
    np = len(p)
    if (np > 0) then
      if (p(np:np) == '&') p = p(1:np - 1)
    end if
    q = trim(adjustl(strip_fortran_comments_and_strings(to_lower(next_line))))
    if (len(q) > 0) then
      if (q(1:1) == '&') q = q(2:)
    end if
    joined = p // " " // q
  end function join_continued_code

  pure function to_lower(str) result(out)
    character(len=*), intent(in) :: str
    character(len=len(str)) :: out
    integer :: i, code

    do i = 1, len(str)
      code = iachar(str(i:i))
      if (code >= iachar('A') .and. code <= iachar('Z')) then
        out(i:i) = achar(code + 32)
      else
        out(i:i) = str(i:i)
      end if
    end do
  end function to_lower

  pure logical function starts_with(str, prefix)
    character(len=*), intent(in) :: str, prefix

    if (len(str) < len(prefix)) then
      starts_with = .false.
    else
      starts_with = (str(1:len(prefix)) == prefix)
    end if
  end function starts_with

  pure logical function is_ident_char(ch)
    character(len=1), intent(in) :: ch
    integer :: c

    c = iachar(ch)
    is_ident_char = (c >= iachar('a') .and. c <= iachar('z')) .or. &
                    (c >= iachar('0') .and. c <= iachar('9')) .or. &
                    (ch == '_')
  end function is_ident_char

  pure function strip_fortran_comments_and_strings(low) result(out)
    character(len=*), intent(in) :: low
    character(len=len(low)) :: out
    integer :: i, n
    logical :: in_sq, in_dq
    character(len=1) :: ch

    n = len(low)
    out = repeat(" ", n)
    in_sq = .false.
    in_dq = .false.

    do i = 1, n
      ch = low(i:i)
      if (in_sq) then
        if (ch == '''') in_sq = .false.
      else if (in_dq) then
        if (ch == '"') in_dq = .false.
      else
        if (ch == '!') exit
        if (ch == '''') then
          in_sq = .true.
        else if (ch == '"') then
          in_dq = .true.
        else
          out(i:i) = ch
        end if
      end if
    end do
  end function strip_fortran_comments_and_strings

  pure function strip_hash_comment(low) result(out)
    character(len=*), intent(in) :: low
    character(len=len(low)) :: out
    integer :: i, n
    logical :: in_sq, in_dq
    character(len=1) :: ch

    n = len(low)
    out = repeat(" ", n)
    in_sq = .false.
    in_dq = .false.

    do i = 1, n
      ch = low(i:i)
      if (in_sq) then
        out(i:i) = ch
        if (ch == '''') in_sq = .false.
      else if (in_dq) then
        out(i:i) = ch
        if (ch == '"') in_dq = .false.
      else
        if (ch == '#') exit
        if (ch == '''') in_sq = .true.
        if (ch == '"') in_dq = .true.
        out(i:i) = ch
      end if
    end do
  end function strip_hash_comment

  pure logical function has_word(text, word)
    character(len=*), intent(in) :: text, word
    integer :: pos, start_idx, end_idx, n, m
    logical :: left_ok, right_ok

    has_word = .false.
    n = len(text)
    m = len(word)
    if (m == 0 .or. n < m) return

    start_idx = 1
    do while (start_idx <= n - m + 1)
      pos = index(text(start_idx:n), word)
      if (pos == 0) exit
      pos = start_idx + pos - 1
      end_idx = pos + m - 1

      left_ok = (pos == 1)
      if (.not. left_ok) left_ok = .not. is_ident_char(text(pos - 1:pos - 1))

      right_ok = (end_idx == n)
      if (.not. right_ok) right_ok = .not. is_ident_char(text(end_idx + 1:end_idx + 1))

      if (left_ok .and. right_ok) then
        has_word = .true.
        return
      end if
      start_idx = pos + 1
    end do
  end function has_word

  pure logical function has_call(text, name)
    character(len=*), intent(in) :: text, name
    integer :: pos, start_idx, k, n, m
    logical :: left_ok

    has_call = .false.
    n = len(text)
    m = len(name)
    if (m == 0 .or. n <= m) return

    start_idx = 1
    do while (start_idx <= n - m)
      pos = index(text(start_idx:n), name)
      if (pos == 0) exit
      pos = start_idx + pos - 1

      left_ok = (pos == 1)
      if (.not. left_ok) left_ok = .not. is_ident_char(text(pos - 1:pos - 1))

      if (left_ok) then
        k = pos + m
        do while (k <= n)
          if (text(k:k) /= ' ' .and. text(k:k) /= achar(9)) exit
          k = k + 1
        end do
        if (k <= n) then
          if (text(k:k) == '(') then
            has_call = .true.
            return
          end if
        end if
      end if
      start_idx = pos + 1
    end do
  end function has_call

  pure logical function has_keyword_assignment(text, name)
    character(len=*), intent(in) :: text, name
    integer :: pos, start_idx, k, n, m
    logical :: left_ok

    has_keyword_assignment = .false.
    n = len(text)
    m = len(name)
    if (m == 0 .or. n <= m) return

    start_idx = 1
    do while (start_idx <= n - m)
      pos = index(text(start_idx:n), name)
      if (pos == 0) exit
      pos = start_idx + pos - 1

      left_ok = (pos == 1)
      if (.not. left_ok) left_ok = .not. is_ident_char(text(pos - 1:pos - 1))

      if (left_ok) then
        k = pos + m
        do while (k <= n)
          if (text(k:k) /= ' ' .and. text(k:k) /= achar(9)) exit
          k = k + 1
        end do
        if (k <= n) then
          if (text(k:k) == '=') then
            has_keyword_assignment = .true.
            return
          end if
        end if
      end if
      start_idx = pos + 1
    end do
  end function has_keyword_assignment

  pure logical function has_bind_c(text)
    character(len=*), intent(in) :: text
    integer :: pos, start_idx, k, n
    logical :: left_ok

    has_bind_c = .false.
    n = len(text)
    if (n < 7) return

    start_idx = 1
    do while (start_idx <= n - 3)
      pos = index(text(start_idx:n), "bind")
      if (pos == 0) exit
      pos = start_idx + pos - 1

      left_ok = (pos == 1)
      if (.not. left_ok) left_ok = .not. is_ident_char(text(pos - 1:pos - 1))

      if (left_ok) then
        k = pos + 4
        do while (k <= n)
          if (text(k:k) /= ' ' .and. text(k:k) /= achar(9)) exit
          k = k + 1
        end do
        if (k <= n) then
          if (text(k:k) == '(') then
            k = k + 1
            do while (k <= n)
              if (text(k:k) /= ' ' .and. text(k:k) /= achar(9)) exit
              k = k + 1
            end do
            if (k <= n) then
              if (text(k:k) == 'c') then
                k = k + 1
                do while (k <= n)
                  if (text(k:k) /= ' ' .and. text(k:k) /= achar(9)) exit
                  k = k + 1
                end do
                if (k <= n) then
                  if (text(k:k) == ')' .or. text(k:k) == ',') then
                    has_bind_c = .true.
                    return
                  end if
                end if
              end if
            end if
          end if
        end if
      end if
      start_idx = pos + 1
    end do
  end function has_bind_c

  subroutine read_line(unit, line, eof, ios)
    integer, intent(in) :: unit
    character(len=:), allocatable, intent(out) :: line
    logical, intent(out) :: eof
    integer, intent(out) :: ios
    character(len=256) :: chunk
    integer :: nread

    line = ""
    eof = .false.
    do
      nread = 0
      read (unit, '(a)', advance='no', size=nread, iostat=ios) chunk
      if (ios == 0) then
        line = line // chunk(1:nread)
      else if (ios == iostat_eor) then
        if (nread > 0) line = line // chunk(1:nread)
        ios = 0
        exit
      else if (ios == iostat_end) then
        if (nread > 0) then
          line = line // chunk(1:nread)
        else if (len(line) == 0) then
          eof = .true.
        end if
        ios = 0
        exit
      else
        exit
      end if
    end do
  end subroutine read_line

  subroutine get_arg_alloc(idx, val)
    integer, intent(in) :: idx
    character(len=:), allocatable, intent(out) :: val
    integer :: arg_len, status

    call get_command_argument(idx, length=arg_len, status=status)
    if (status /= 0) then
      val = ""
      return
    end if
    allocate (character(len=arg_len) :: val)
    if (arg_len > 0) then
      call get_command_argument(idx, value=val, status=status)
    end if
  end subroutine get_arg_alloc

end program test_language_rule
