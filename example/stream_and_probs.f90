!> Library example: inspect next-token probabilities and stream generated tokens
!> live via the on_token callback with TTFT/prefill/decode telemetry.
!>
!> Usage:
!>   fpm run --profile release --example stream_and_probs -- /path/to/model.gguf "The capital of France is"
!> Keep callbacks in a module. Flang can crash with an internal procedure.
module ft_print_piece
  use, intrinsic :: iso_fortran_env, only: int32, output_unit
  implicit none

contains

  subroutine print_piece_cb(token_id, piece, cancel)
    integer(int32), intent(in) :: token_id
    character(len=*), intent(in) :: piece
    logical, intent(inout) :: cancel
    if (token_id == -999999_int32) cancel = .true.
    if (len(piece) > 0) then
      write (output_unit, '(a)', advance='no') piece
      flush (output_unit)
    end if
  end subroutine print_piece_cb

end module ft_print_piece

program stream_and_probs
  use ft_print_piece, only: print_piece_cb
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use fortransformer, only: int32, int64, real64, ft_status_t, ft_is_ok, ft_status_name, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, ft_gen_stats_t, &
                            ft_rng_t, ft_rng_seed, ft_sampler_params_t, ft_sampler_default, &
                            ft_prob_summary_t, ft_eval_probs, ft_print_probs_report, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_tokenizer_encode, ft_prefill_ref, ft_generate_sampled_ref
  implicit none

  type(ft_model_t) :: model
  type(ft_kv_cache_t) :: kv
  type(ft_workspace_t) :: ws
  type(ft_prob_summary_t) :: summary
  type(ft_sampler_params_t) :: sp
  type(ft_rng_t) :: rng
  type(ft_gen_stats_t) :: gstats
  type(ft_status_t) :: st
  integer(int32), allocatable :: prompt_ids(:), gen_ids(:)
  character(len=:), allocatable :: model_path, prompt_text
  integer :: n_args, arg_len, ctx_cap

  n_args = command_argument_count()
  if (n_args < 1) then
    write (output_unit, '(a)') "Usage: fpm run --profile release --example stream_and_probs -- <model.gguf> [prompt]"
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
    prompt_text = "The capital of France is"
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

  ! 1. Prefill and inspect top-5 next-token probabilities + Shannon entropy
  call ft_prefill_ref(model, kv, ws, prompt_ids, st, use_par=.true.)
  if (.not. ft_is_ok(st)) call fail(st)
  call ft_eval_probs(ws%logits, model%hp%n_vocab, 5, summary, st)
  if (.not. ft_is_ok(st)) call fail(st)
  call ft_print_probs_report(model%hp%name, model%tok, summary, output_unit)

  ! 2. Stream a sampled continuation live token-by-token
  call ft_kv_cache_reset(kv)
  sp = ft_sampler_default()
  sp%temperature = 0.0_real64
  call ft_rng_seed(rng, 42_int64)
  write (output_unit, '(a)', advance='no') prompt_text
  call ft_generate_sampled_ref(model, kv, ws, prompt_ids, 24, sp, rng, gen_ids, st, &
                               use_par=.true., on_token=print_piece_cb, gen_stats=gstats)
  if (.not. ft_is_ok(st)) call fail(st)
  write (output_unit, '(/,a,f7.1,a,f7.1,a,f7.1,a)') "  [stats] ttft=", &
    gstats%ttft_secs * 1000.0_real64, " ms   pp=", gstats%prefill_tok_s, &
    " tok/s   tg=", gstats%decode_tok_s, " tok/s"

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

end program stream_and_probs
