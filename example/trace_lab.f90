!> Replace one residual-stream activation in a corrupt run with its clean value
!> and report what that did to a target-minus-foil logit margin.
!> With no argument it generates, loads and deletes a small random model.
!>   fpm run --example trace_lab
!>   fpm run --profile release --example trace_lab -- /path/to/model.gguf
!>   fpm run --profile release --example trace_lab -- model.gguf CLEAN CORRUPT TARGET FOIL
!> See docs/causal-trace.md.
program trace_lab
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use ft_kinds, only: int32, real64
  use ft_status, only: ft_status_t, ft_is_ok, ft_status_name
  use ft_sha256, only: ft_compiler_version_str
  use ft_model, only: ft_model_t, ft_model_load
  use ft_tokenizer, only: ft_tokenizer_encode
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  use ft_trace_lab, only: ft_trace_result_t, ft_trace_check_baseline, ft_trace_patch_pair, &
                          ft_trace_verdict_name, FT_TRACE_BASELINE_TOL, FT_TRACE_MIN_DENOM
  implicit none

  character(len=*), parameter :: FIXTURE = "ft_tmp_trace_lab_example.gguf"
  type(ft_model_t) :: model
  type(ft_status_t) :: st
  character(len=:), allocatable :: path
  integer :: failed_controls

  failed_controls = 0
  write (output_unit, '(a)') "compiler: " // ft_compiler_version_str()
  if (all(command_argument_count() /= [0, 1, 5])) then
    write (error_unit, '(a)') "usage: trace_lab [model.gguf [CLEAN CORRUPT TARGET FOIL]]"
    stop 2
  end if
  if (command_argument_count() == 0) then
    call load_fixture()
    write (output_unit, '(a)') "model: generated random fixture (3 layers, width 32); token ids carry no meaning"
    call run_pair("fixture pair 1", &
                  [1_int32, 271_int32, 276_int32, 286_int32, 280_int32, 284_int32], &
                  [1_int32, 271_int32, 279_int32, 286_int32, 280_int32, 284_int32], 276_int32, 280_int32)
    call run_pair("fixture pair 2", &
                  [1_int32, 265_int32, 270_int32, 275_int32, 282_int32, 268_int32], &
                  [1_int32, 265_int32, 270_int32, 275_int32, 273_int32, 268_int32], 276_int32, 280_int32)
  else
    path = argument(1)
    call ft_model_load(path, model, st)
    if (.not. ft_is_ok(st)) call fail()
    write (output_unit, '(a)') "model: " // model%hp%name
    if (command_argument_count() == 5) then
      call run_text_pair(argument(2), argument(3), argument(4), argument(5))
    else
      call run_text_pair("The capital of France is", "The capital of Italy is", " Paris", " Rome")
      call run_text_pair("The capital of Germany is", "The capital of Spain is", " Berlin", " Madrid")
    end if
  end if

  if (failed_controls > 0) then
    write (error_unit, '(a,i0,a)') "status: ", failed_controls, " sites failed a control; do not use these results"
    stop 1
  end if
  write (output_unit, '(/,a)') "status: all controls passed"

contains

  function argument(i) result(text)
    integer, intent(in) :: i
    character(len=:), allocatable :: text
    integer :: n

    call get_command_argument(i, length=n)
    allocate (character(len=n) :: text)
    call get_command_argument(i, value=text)
  end function argument

  subroutine load_fixture()
    type(ft_status_t) :: gen_status
    integer :: u, ios

    call ft_gen_synthetic_llama_f32_gguf(FIXTURE, 3, 32, 8, 4, 64, 16, .true., .false., gen_status)
    if (ft_is_ok(gen_status)) then
      call ft_model_load(FIXTURE, model, st)
    else
      st = gen_status
    end if
    open (newunit=u, file=FIXTURE, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
    if (.not. ft_is_ok(st)) call fail()
  end subroutine load_fixture

  !> Target and foil are the first tokens of the two answers.
  subroutine run_text_pair(clean_text, corrupt_text, target_text, foil_text)
    character(len=*), intent(in) :: clean_text, corrupt_text, target_text, foil_text
    integer(int32), allocatable :: clean_ids(:), corrupt_ids(:), target_ids(:), foil_ids(:)

    call encode(clean_text, model%tok%add_bos_default, clean_ids)
    call encode(corrupt_text, model%tok%add_bos_default, corrupt_ids)
    call encode(target_text, .false., target_ids)
    call encode(foil_text, .false., foil_ids)
    call run_pair("'" // clean_text // "' / '" // corrupt_text // "'", &
                  clean_ids, corrupt_ids, target_ids(1), foil_ids(1))
  end subroutine run_text_pair

  subroutine encode(text, add_bos, ids)
    character(len=*), intent(in) :: text
    logical, intent(in) :: add_bos
    integer(int32), allocatable, intent(out) :: ids(:)

    call ft_tokenizer_encode(model%tok, text, add_bos, .false., ids, st)
    if (.not. ft_is_ok(st)) call fail()
    if (size(ids) < 1) then
      write (error_unit, '(a)') "error: no tokens for '" // text // "'"
      stop 1
    end if
  end subroutine encode

  !> Sites: first, middle and last layer; one position before the first change
  !> (control), the first changed position, and the last position.
  subroutine run_pair(label, clean_ids, corrupt_ids, target_id, foil_id)
    character(len=*), intent(in) :: label
    integer(int32), intent(in) :: clean_ids(:), corrupt_ids(:), target_id, foil_id
    type(ft_trace_result_t) :: r
    integer :: layers(3), positions(3), changed, i, j, n
    logical :: header

    write (output_unit, '(/,a,/,a,i0,a,i0)') "pair: " // label, "target id ", target_id, ", foil id ", foil_id
    call report_baseline("clean  ", clean_ids)
    call report_baseline("corrupt", corrupt_ids)

    header = .false.
    n = size(clean_ids)
    changed = n
    do i = min(n, size(corrupt_ids)), 1, -1
      if (clean_ids(i) /= corrupt_ids(i)) changed = i
    end do
    if (n == size(corrupt_ids)) write (output_unit, '(a,i0,a,i0)') "changed tokens: ", &
      count(clean_ids /= corrupt_ids), " of ", n
    layers = [1, (model%hp%n_layers + 1) / 2, model%hp%n_layers]
    positions = [changed - 2, changed - 1, n - 1]

    do i = 1, 3
      if (any(layers(:i - 1) == layers(i))) cycle
      do j = 1, 3
        if (positions(j) < 0) cycle
        if (any(positions(:j - 1) == positions(j))) cycle
        call ft_trace_patch_pair(model, clean_ids, corrupt_ids, target_id, foil_id, &
                                 layers(i), positions(j), r, st)
        if (.not. ft_is_ok(st)) call fail()
        if (.not. header) then
          header = .true.
          write (output_unit, '(a,f10.5,a,f10.5)') "margins: clean ", r%clean_margin, "  corrupt ", r%corrupt_margin
          write (output_unit, '(a)') "layer  pos0    patched   recovery  result         same site  no-op  rerun"
        end if
        call report_site(r)
      end do
    end do
  end subroutine run_pair

  subroutine report_baseline(label, ids)
    character(len=*), intent(in) :: label
    integer(int32), intent(in) :: ids(:)
    real(real64) :: diff
    logical :: same

    call ft_trace_check_baseline(model, ids, diff, same, st)
    if (.not. ft_is_ok(st)) call fail()
    write (output_unit, '(3a,es9.2,a,es8.1,2a)') "replay vs ft_prefill_ref, ", label, ": max |diff| ", &
      diff, " (limit ", FT_TRACE_BASELINE_TOL, "), bit-identical: ", yes_no(same)
  end subroutine report_baseline

  subroutine report_site(r)
    type(ft_trace_result_t), intent(in) :: r
    character(len=10) :: recovery
    character(len=13) :: verdict
    logical :: ok

    recovery = " undefined"
    if (r%recovery_defined) write (recovery, '(f10.5)') r%recovery
    verdict = ft_trace_verdict_name(r%verdict)
    write (output_unit, '(i5,i6,f11.5,1x,a,2x,a,2x,a9,2a7)') r%layer, r%pos0, r%patched_margin, &
      recovery, verdict, yes_no(r%site_matches), yes_no(r%noop_identical), yes_no(r%rerun_identical)
    if (.not. r%recovery_defined) write (output_unit, '(a,es8.1)') &
      "      recovery undefined: |clean - corrupt| margin is below ", FT_TRACE_MIN_DENOM

    ! A site whose activations already match must change nothing.
    ok = r%noop_identical .and. r%rerun_identical .and. (r%logits_unchanged .or. .not. r%site_matches)
    if (.not. ok) failed_controls = failed_controls + 1
  end subroutine report_site

  pure function yes_no(flag) result(text)
    logical, intent(in) :: flag
    character(len=3) :: text

    text = merge("yes", " no", flag)
  end function yes_no

  subroutine fail()
    write (error_unit, '(a)') "error [" // ft_status_name(st%code) // "]: " // st%message
    stop 1
  end subroutine fail

end program trace_lab
