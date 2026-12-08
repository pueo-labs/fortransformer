!> CLI for the offline Fortran 2018 corpus preflight and reproducible
!> evaluation receipt companion (Issue #52).
program corpus_preflight_cli
  use fortransformer, only: int64, ft_status_t, ft_is_ok
  use corpus_preflight, only: cp_config_t, cp_score_policy_t, cp_receipt_t, &
                              cp_validate_manifest, cp_score_gguf, &
                              cp_format_receipt_json, cp_print_receipt_summary, &
                              cp_write_synthetic_fixtures
  implicit none

  integer :: nargs, i, ios, u
  character(len=512) :: arg, val
  character(len=:), allocatable :: manifest_path, gguf_path, json_out, receipt_json
  logical :: run_fixture, emit_json
  type(cp_config_t) :: cfg
  type(cp_score_policy_t) :: policy
  type(cp_receipt_t) :: receipt
  type(ft_status_t) :: st

  manifest_path = ""
  gguf_path = ""
  json_out = ""
  run_fixture = .false.
  emit_json = .false.
  cfg = cp_config_t()
  policy = cp_score_policy_t()

  nargs = command_argument_count()
  i = 1
  do while (i <= nargs)
    call get_command_argument(i, arg)
    select case (trim(arg))
    case ("-h", "--help")
      call print_usage()
      stop 0
    case ("--fixture")
      run_fixture = .true.
    case ("--json")
      emit_json = .true.
    case ("--no-bos")
      policy%add_bos = .false.
    case ("--opt")
      policy%use_opt = .true.
    case ("--par")
      policy%use_par = .true.
    case ("--deterministic")
      policy%deterministic = .true.
    case ("--manifest")
      i = i + 1
      if (i > nargs) error stop "corpus_preflight: --manifest requires a path"
      call get_command_argument(i, val)
      manifest_path = trim(val)
    case ("--model")
      i = i + 1
      if (i > nargs) error stop "corpus_preflight: --model requires a GGUF path"
      call get_command_argument(i, val)
      gguf_path = trim(val)
    case ("--split")
      i = i + 1
      if (i > nargs) error stop "corpus_preflight: --split requires train|val|test"
      call get_command_argument(i, val)
      policy%target_split = trim(val)
    case ("--ctx")
      i = i + 1
      if (i > nargs) error stop "corpus_preflight: --ctx requires an integer"
      call get_command_argument(i, val)
      read (val, *, iostat=ios) policy%ctx_len
      if (ios /= 0 .or. policy%ctx_len < 4) error stop "corpus_preflight: invalid --ctx"
    case ("--stride")
      i = i + 1
      if (i > nargs) error stop "corpus_preflight: --stride requires an integer"
      call get_command_argument(i, val)
      read (val, *, iostat=ios) policy%stride
      if (ios /= 0 .or. policy%stride < 1) error stop "corpus_preflight: invalid --stride"
    case ("--max-bytes")
      i = i + 1
      if (i > nargs) error stop "corpus_preflight: --max-bytes requires an integer"
      call get_command_argument(i, val)
      read (val, *, iostat=ios) cfg%max_doc_bytes
      if (ios /= 0 .or. cfg%max_doc_bytes <= 0_int64) error stop "corpus_preflight: invalid --max-bytes"
    case ("--receipt-out")
      i = i + 1
      if (i > nargs) error stop "corpus_preflight: --receipt-out requires a file path"
      call get_command_argument(i, val)
      json_out = trim(val)
    case default
      if (len_trim(arg) > 0 .and. arg(1:1) == '-') then
        error stop "corpus_preflight: unknown option: " // trim(arg)
      else if (len_trim(manifest_path) == 0) then
        manifest_path = trim(arg)
      else
        error stop "corpus_preflight: unexpected positional argument: " // trim(arg)
      end if
    end select
    i = i + 1
  end do

  if (.not. run_fixture .and. len_trim(manifest_path) == 0) then
    run_fixture = .true.
  end if

  if (run_fixture) then
    call cp_write_synthetic_fixtures(".", manifest_path, st)
    if (.not. ft_is_ok(st)) then
      call cleanup_fixtures()
      error stop "corpus_preflight: fixture generation failed: " // trim(st%message)
    end if
  end if

  call cp_validate_manifest(manifest_path, cfg, receipt, st)
  if (.not. ft_is_ok(st)) then
    if (emit_json) then
      print '(a)', cp_format_receipt_json(receipt)
    else
      call cp_print_receipt_summary(receipt)
    end if
    if (run_fixture) call cleanup_fixtures()
    error stop "corpus_preflight: validation failed: " // trim(st%message)
  end if

  if (len_trim(gguf_path) > 0) then
    call cp_score_gguf(manifest_path, gguf_path, policy, receipt, st)
    if (.not. ft_is_ok(st)) then
      if (emit_json) then
        print '(a)', cp_format_receipt_json(receipt)
      else
        call cp_print_receipt_summary(receipt)
      end if
      if (run_fixture) call cleanup_fixtures()
      error stop "corpus_preflight: scoring failed: " // trim(st%message)
    end if
  end if

  receipt_json = cp_format_receipt_json(receipt)
  if (len_trim(json_out) > 0) then
    open (newunit=u, file=json_out, status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      if (run_fixture) call cleanup_fixtures()
      error stop "corpus_preflight: cannot write --receipt-out"
    end if
    write (u, '(a)', iostat=ios) receipt_json
    close (u)
    if (ios /= 0) then
      if (run_fixture) call cleanup_fixtures()
      error stop "corpus_preflight: write error on --receipt-out"
    end if
  end if

  if (emit_json) then
    print '(a)', receipt_json
  else
    call cp_print_receipt_summary(receipt)
  end if

  if (run_fixture) call cleanup_fixtures()

contains

  subroutine cleanup_fixtures()
    call remove_quiet("manifest_valid.tsv")
    call remove_quiet("train_g1_a.txt")
    call remove_quiet("test_short.txt")
    call remove_quiet("test_long.txt")
  end subroutine cleanup_fixtures

  subroutine remove_quiet(p)
    character(len=*), intent(in) :: p
    integer :: uu, ioss
    open (newunit=uu, file=p, status="old", iostat=ioss)
    if (ioss == 0) close (uu, status="delete", iostat=ioss)
  end subroutine remove_quiet

  subroutine print_usage()
    print '(a)', "corpus_preflight (Issue #52 companion, 100% standard Fortran 2018)"
    print '(a)', "Usage:"
    print '(a)', "  corpus_preflight --fixture [--json] [--model path.gguf]"
    print '(a)', "  corpus_preflight --manifest path.tsv [--model path.gguf] [--split test]"
    print '(a)', "                   [--ctx 256] [--stride 128] [--no-bos] [--max-bytes N]"
    print '(a)', "                   [--opt|--par] [--deterministic] [--json] [--receipt-out file.json]"
  end subroutine print_usage

end program corpus_preflight_cli
