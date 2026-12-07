!> Thin command-line wrapper over the fortransformer library.
!> Usage:
!>   fortransformer                                      Banner & offline hint
!>   fortransformer info [--split] <model.gguf>          Inspect GGUF v3 file
!>   fortransformer tokenize [--no-bos] [--special] <model.gguf> <text>
program main
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use fortransformer, only: banner, ft_status_t, ft_is_ok, ft_status_name, &
                            ft_gguf_info_t, ft_gguf_split_t, ft_gguf_inspect, &
                            ft_gguf_inspect_split, ft_gguf_print_info, &
                            ft_gguf_free, ft_gguf_split_free, ft_tokenizer_t, &
                            ft_tokenizer_load_gguf, ft_tokenizer_free, &
                            ft_tokenizer_token_text, ft_tokenizer_encode, &
                            ft_tokenizer_detokenize, int32, int64
  implicit none

  integer :: n_args
  character(len=:), allocatable :: cmd, arg1, arg2
  type(ft_gguf_info_t) :: info
  type(ft_gguf_split_t) :: split_info
  type(ft_status_t) :: status
  integer(int64) :: k

  n_args = command_argument_count()
  if (n_args == 0) then
    print '(a)', banner()
    print '(a)', "> be FORTRAN"
    print '(a)', "> 1957"
    print '(a)', "> still doing your matmuls"
    print '(a)', ""
    print '(a)', "Pass `fortransformer info <local-model.gguf>` to inspect a GGUF v3 file,"
    print '(a)', "or `fortransformer tokenize <local-model.gguf> <text>` to tokenize text."
    print '(a)', "This program never uses the network."
    stop
  end if

  call get_arg_alloc(1, cmd)
  select case (cmd)
  case ("info")
    if (n_args == 2) then
      call get_arg_alloc(2, arg1)
      call ft_gguf_inspect(arg1, info, status)
      if (.not. ft_is_ok(status)) call fail_status(status)
      call ft_gguf_print_info(info, output_unit)
      call ft_gguf_free(info)
    else if (n_args == 3) then
      call get_arg_alloc(2, arg1)
      call get_arg_alloc(3, arg2)
      if (arg1 /= "--split") call print_usage_and_fail()
      call ft_gguf_inspect_split(arg2, split_info, status)
      if (.not. ft_is_ok(status)) call fail_status(status)
      write (output_unit, '(a,i0,a,i0)') "FORTRANSFORMER SPLIT GGUF SET: shards=", &
        split_info%shard_count, " total_tensors=", split_info%total_tensors
      do k = 1_int64, split_info%shard_count
        call ft_gguf_print_info(split_info%shards(k), output_unit)
      end do
      call ft_gguf_split_free(split_info)
    else
      call print_usage_and_fail()
    end if
  case ("tokenize")
    call run_tokenize_cmd(n_args)
  case ("-v", "--version", "version")
    print '(a)', banner()
  case ("-h", "--help", "help")
    print '(a)', banner()
    print '(a)', "Usage:"
    print '(a)', "  fortransformer info <model.gguf>"
    print '(a)', "  fortransformer info --split <model-00001-of-0000N.gguf>"
    print '(a)', "  fortransformer tokenize [--no-bos] [--special] <model.gguf> <text>"
    print '(a)', "  fortransformer --version"
  case default
    call print_usage_and_fail()
  end select

contains

  subroutine run_tokenize_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, i
    logical :: add_bos, parse_special
    character(len=:), allocatable :: a, model_path, input_text, tok_piece, detok
    type(ft_gguf_info_t) :: ginfo
    type(ft_tokenizer_t) :: tok
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)

    add_bos = .true.
    parse_special = .false.
    idx = 2
    do while (idx <= total_args)
      call get_arg_alloc(idx, a)
      if (a == "--no-bos") then
        add_bos = .false.
        idx = idx + 1
      else if (a == "--special") then
        parse_special = .true.
        idx = idx + 1
      else
        exit
      end if
    end do

    if (idx + 1 /= total_args) call print_usage_and_fail()
    call get_arg_alloc(idx, model_path)
    call get_arg_alloc(idx + 1, input_text)

    call ft_gguf_inspect(model_path, ginfo, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_tokenizer_load_gguf(ginfo, tok, st)
    call ft_gguf_free(ginfo)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_tokenizer_encode(tok, input_text, add_bos, parse_special, ids, st)
    if (.not. ft_is_ok(st)) then
      call ft_tokenizer_free(tok)
      call fail_status(st)
    end if
    call ft_tokenizer_detokenize(tok, ids, detok, st, include_special=parse_special)
    if (.not. ft_is_ok(st)) then
      call ft_tokenizer_free(tok)
      call fail_status(st)
    end if

    write (output_unit, '(a)') "=============================================================================="
    write (output_unit, '(a)') "FORTRANSFORMER TOKENIZER (SentencePiece)"
    write (output_unit, '(a)') "=============================================================================="
    write (output_unit, '(a,a)') "  model          ", model_path
    write (output_unit, '(a,i0,a,i0)') "  vocab_size     ", tok%vocab_size, &
      "   token_count=", size(ids)
    write (output_unit, '(a,a)') "  input          ", input_text
    write (output_unit, '(a,a)') "  detokenized    ", detok
    write (output_unit, '(a)') "------------------------------------------------------------------------------"
    write (output_unit, '(a)') "  pos       id   raw_piece"
    write (output_unit, '(a)') "------------------------------------------------------------------------------"
    do i = 1, size(ids)
      call ft_tokenizer_token_text(tok, ids(i), tok_piece, st)
      write (output_unit, '(1x,i4,1x,i8,3x,a)') i, ids(i), tok_piece
    end do
    write (output_unit, '(a)') "=============================================================================="
    call ft_tokenizer_free(tok)
  end subroutine run_tokenize_cmd

  subroutine fail_status(st)
    type(ft_status_t), intent(in) :: st

    write (error_unit, '(a,a,a,a)') "error [", ft_status_name(st%code), &
      "]: ", st%message
    stop 1
  end subroutine fail_status

  subroutine print_usage_and_fail()
    write (error_unit, '(a)') &
      "usage: fortransformer info [--split] <model.gguf> | tokenize [--no-bos] [--special] <model.gguf> <text>"
    stop 2
  end subroutine print_usage_and_fail

  subroutine get_arg_alloc(idx, val)
    integer, intent(in) :: idx
    character(len=:), allocatable, intent(out) :: val
    integer :: arg_len, st

    call get_command_argument(idx, length=arg_len, status=st)
    if (st /= 0) then
      val = ""
      return
    end if
    allocate (character(len=arg_len) :: val)
    if (arg_len > 0) call get_command_argument(idx, value=val, status=st)
  end subroutine get_arg_alloc

end program main
