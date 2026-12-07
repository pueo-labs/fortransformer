!> Thin command-line wrapper over the fortransformer library.
!> Usage:
!>   fortransformer                         Print banner and offline usage hint
!>   fortransformer info <model.gguf>       Inspect a single GGUF v3 file
!>   fortransformer info --split <shard>    Inspect and verify a split GGUF set
program main
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use fortransformer, only: banner, ft_status_t, ft_is_ok, ft_status_name, &
                            ft_gguf_info_t, ft_gguf_split_t, ft_gguf_inspect, &
                            ft_gguf_inspect_split, ft_gguf_print_info, &
                            ft_gguf_free, ft_gguf_split_free, int64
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
    print '(a)', "Pass `fortransformer info <local-model.gguf>` to inspect a GGUF v3 file."
    print '(a)', "This program never uses the network."
    stop
  end if

  call get_arg_alloc(1, cmd)
  select case (cmd)
  case ("info")
    if (n_args == 2) then
      call get_arg_alloc(2, arg1)
      call ft_gguf_inspect(arg1, info, status)
      if (.not. ft_is_ok(status)) then
        write (error_unit, '(a,a,a,a)') "error [", ft_status_name(status%code), &
          "]: ", status%message
        stop 1
      end if
      call ft_gguf_print_info(info, output_unit)
      call ft_gguf_free(info)
    else if (n_args == 3) then
      call get_arg_alloc(2, arg1)
      call get_arg_alloc(3, arg2)
      if (arg1 /= "--split") then
        call print_usage_and_fail()
      end if
      call ft_gguf_inspect_split(arg2, split_info, status)
      if (.not. ft_is_ok(status)) then
        write (error_unit, '(a,a,a,a)') "error [", ft_status_name(status%code), &
          "]: ", status%message
        stop 1
      end if
      write (output_unit, '(a,i0,a,i0)') "FORTRANSFORMER SPLIT GGUF SET: shards=", &
        split_info%shard_count, " total_tensors=", split_info%total_tensors
      do k = 1_int64, split_info%shard_count
        call ft_gguf_print_info(split_info%shards(k), output_unit)
      end do
      call ft_gguf_split_free(split_info)
    else
      call print_usage_and_fail()
    end if
  case ("-v", "--version", "version")
    print '(a)', banner()
  case ("-h", "--help", "help")
    print '(a)', banner()
    print '(a)', "Usage:"
    print '(a)', "  fortransformer info <model.gguf>"
    print '(a)', "  fortransformer info --split <model-00001-of-0000N.gguf>"
    print '(a)', "  fortransformer --version"
  case default
    call print_usage_and_fail()
  end select

contains

  subroutine print_usage_and_fail()
    write (error_unit, '(a)') "usage: fortransformer info [--split] <model.gguf>"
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
