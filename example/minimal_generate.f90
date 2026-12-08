!> Minimal library example: load any supported GGUF model, encode a prompt,
!> run greedy generation in 100% standard Fortran 2018, and print the reply.
!>
!> Usage:
!>   fpm run --profile release --example minimal_generate -- /path/to/model.gguf "Once upon a time"
program minimal_generate
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use fortransformer, only: int32, ft_status_t, ft_is_ok, ft_status_name, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_tokenizer_encode, ft_tokenizer_detokenize, &
                            ft_generate_greedy_ref
  implicit none

  type(ft_model_t) :: model
  type(ft_kv_cache_t) :: kv
  type(ft_workspace_t) :: ws
  type(ft_status_t) :: st
  integer(int32), allocatable :: prompt_ids(:), gen_ids(:)
  character(len=:), allocatable :: model_path, prompt_text, reply
  integer :: n_args, arg_len, ctx_cap

  n_args = command_argument_count()
  if (n_args < 1) then
    write (output_unit, '(a)') "Usage: fpm run --profile release --example minimal_generate -- <model.gguf> [prompt]"
    stop
  end if

  call get_command_argument(1, length=arg_len)
  allocate (character(len=arg_len) :: model_path)
  call get_command_argument(1, value=model_path)

  if (n_args >= 2) then
    call get_command_argument(2, length=arg_len)
    allocate (character(len=arg_len) :: prompt_text)
    call get_command_argument(2, value=prompt_text)
  else
    prompt_text = "Once upon a time"
  end if

  call ft_model_load(model_path, model, st)
  if (.not. ft_is_ok(st)) call fail(st)

  ctx_cap = min(512, model%hp%n_ctx)
  call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, ctx_cap, st)
  if (.not. ft_is_ok(st)) call fail(st)
  call ft_workspace_init(ws, model%hp, st, ctx_cap)
  if (.not. ft_is_ok(st)) call fail(st)

  call ft_tokenizer_encode(model%tok, prompt_text, model%tok%add_bos_default, .false., prompt_ids, st)
  if (.not. ft_is_ok(st)) call fail(st)

  call ft_generate_greedy_ref(model, kv, ws, prompt_ids, 32, gen_ids, st, use_par=.true.)
  if (.not. ft_is_ok(st)) call fail(st)

  call ft_tokenizer_detokenize(model%tok, gen_ids, reply, st)
  if (.not. ft_is_ok(st)) call fail(st)
  write (output_unit, '(a,a)') prompt_text, reply

  deallocate (prompt_ids, gen_ids)
  call ft_workspace_free(ws)
  call ft_kv_cache_free(kv)
  call ft_model_free(model)

contains

  subroutine fail(status)
    type(ft_status_t), intent(in) :: status
    write (error_unit, '(a,a,a,a)') "error [", ft_status_name(status%code), "]: ", status%message
    stop 1
  end subroutine fail

end program minimal_generate
