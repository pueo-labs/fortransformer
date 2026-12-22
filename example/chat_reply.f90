!> The shortest useful program on the library: one chat reply, printed as it
!> is generated.
!>
!>   fpm run --profile release --example chat_reply -- model.gguf "Why is the sky blue?"
module ft_chat_reply_print
  use, intrinsic :: iso_fortran_env, only: output_unit
  use fortransformer, only: int32
  implicit none
  private
  public :: print_piece
contains
  !> Set cancel to stop early. A module procedure works with every compiler.
  subroutine print_piece(token_id, piece, cancel)
    integer(int32), intent(in) :: token_id
    character(len=*), intent(in) :: piece
    logical, intent(inout) :: cancel

    if (token_id < 0 .and. len(piece) == 0) return
    write (output_unit, '(a)', advance="no") piece
    flush (output_unit)
    cancel = .false.
  end subroutine print_piece
end module ft_chat_reply_print

program chat_reply
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortransformer, only: int32, int64, ft_status_t, ft_is_ok, FT_CHAT_AUTO, ft_chat_msg_t, &
                            ft_chat_format_tokens, ft_model_t, ft_model_load, ft_kv_cache_t, &
                            ft_kv_cache_init, ft_workspace_t, ft_workspace_init, ft_rng_t, &
                            ft_rng_seed, ft_sampler_default, ft_generate_sampled_ref
  use ft_chat_reply_print, only: print_piece
  implicit none
  integer, parameter :: MAX_REPLY = 256
  type(ft_model_t) :: model
  type(ft_kv_cache_t) :: kv
  type(ft_workspace_t) :: ws
  type(ft_rng_t) :: rng
  type(ft_chat_msg_t) :: message(1)
  type(ft_status_t) :: status
  integer(int32), allocatable :: prompt(:), reply(:)
  character(len=4096) :: path, question
  integer :: context

  if (command_argument_count() /= 2) error stop "usage: chat_reply <model.gguf> <question>"
  call get_command_argument(1, path)
  call get_command_argument(2, question)

  call ft_model_load(trim(path), model, status)
  call check()
  context = min(model%hp%n_ctx, 4096)
  call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, context, status)
  call check()
  call ft_workspace_init(ws, model%hp, status, context)
  call check()

  message(1)%role = "user"
  message(1)%content = trim(question)
  call ft_chat_format_tokens(model%tok, FT_CHAT_AUTO, message, .true., prompt, status)
  call check()

  call ft_rng_seed(rng, 42_int64)
  call ft_generate_sampled_ref(model, kv, ws, prompt, MAX_REPLY, ft_sampler_default(), rng, reply, &
                               status, use_par=.true., on_token=print_piece)
  call check()
  print '(a)', ""

contains

  !> The library never stops your program. It returns a status.
  subroutine check()
    if (ft_is_ok(status)) return
    write (error_unit, '(a)') "error: " // status%message
    stop 1
  end subroutine check
end program chat_reply
