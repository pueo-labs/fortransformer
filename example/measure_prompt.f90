! Compare the full last-prompt logits with a trusted text fixture and time
! identical token IDs across backends. See docs/gorgon-halo.md for the format.
program measure_prompt
  use, intrinsic :: iso_fortran_env, only: input_unit
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use fortransformer, only: int32, int64, real32, real64, ft_model_t, ft_workspace_t, &
    ft_kv_cache_t, ft_status_t, ft_logit_stats_t, ft_bench_stats_t, ft_model_load, &
    ft_model_free, ft_workspace_init, ft_workspace_free, ft_kv_cache_init, ft_kv_cache_reset, &
    ft_kv_cache_free, ft_is_ok, ft_prefill_ref, ft_forward_token_ref, ft_compare_logits, &
    ft_bench_compute_stats
  implicit none
  integer, parameter :: ctx=256, steps=16, reps=5
  type(ft_model_t) :: model
  type(ft_kv_cache_t) :: kv
  type(ft_workspace_t) :: ws
  type(ft_status_t) :: st
  type(ft_logit_stats_t) :: comparison
  type(ft_bench_stats_t) :: stats
  integer(int32), allocatable :: ids(:)
  integer(int32) :: generated(steps+1), baseline(steps+1)
  real(real32), allocatable :: expected(:)
  real(real64) :: pp(0:reps), tg(0:reps), tolerance
  integer(int64) :: rate, first, split, last
  integer :: n, vocab, ios, i, r, arglen
  character(:), allocatable :: path
  character(80) :: arg

  if (command_argument_count() /= 2) error stop "usage: measure_prompt MODEL.gguf ABS_TOL < oracle.txt"
  call get_command_argument(1,length=arglen)
  allocate(character(arglen) :: path)
  call get_command_argument(1,path)
  call get_command_argument(2,arg,status=ios)
  if (ios /= 0) error stop "invalid absolute tolerance"
  tolerance = -1.0_real64
  read(arg,*,iostat=ios) tolerance
  if (ios /= 0) error stop "invalid absolute tolerance"
  if (.not.ieee_is_finite(tolerance)) error stop "nonfinite tolerance"
  if (tolerance < 0.0_real64) error stop "negative tolerance"
  call ft_model_load(path,model,st)
  call check()
  n = 0
  vocab = 0
  read(input_unit,*,iostat=ios) n,vocab
  if (ios /= 0) error stop "expected prompt and vocabulary sizes"
  if (vocab /= model%hp%n_vocab .or. n < 1 .or. n > min(ctx,model%hp%n_ctx)-steps) error stop "fixture dimensions"
  allocate(ids(n),expected(vocab))
  ids = -1
  read(input_unit,*,iostat=ios) ids
  if (ios /= 0) error stop "expected prompt IDs"
  if (any(ids < 0) .or. any(ids >= vocab)) error stop "invalid prompt IDs"
  expected = ieee_value(0.0_real32,ieee_quiet_nan)
  read(input_unit,*,iostat=ios) expected
  if (ios /= 0) error stop "expected one logit per vocabulary entry"
  if (.not.all(ieee_is_finite(expected))) error stop "nonfinite oracle logits"
  call ft_kv_cache_init(kv,model%hp%n_layers,model%hp%n_kv_heads,model%hp%d_head,min(ctx,model%hp%n_ctx),st)
  call check()
  call ft_workspace_init(ws,model%hp,st,kv%n_ctx)
  call check()
  call system_clock(count_rate=rate)
  if (rate <= 0) error stop "no clock"

  ! Warm the full path once. The first ID comes from prefill. Sixteen more
  ! require exactly sixteen single-token evaluations with greedy selection.
  do r=0,reps
    call ft_kv_cache_reset(kv)
    call system_clock(first)
    call ft_prefill_ref(model,kv,ws,ids,st,use_par=.true.)
    call check()
    call system_clock(split)
    if (r == 0) then
      call ft_compare_logits(ws%logits,expected,tolerance,comparison)
      print '(a,i0,a,i0,a,es24.16,a,es13.6,a,l1,a,l1)', "pp=",n," vocab=",vocab, &
        " max_abs=",comparison%max_abs," KL=",comparison%kl_full, &
        " top1=",comparison%top1_agree," gate=",comparison%logit_gate_pass
    end if
    do i=1,steps+1
      if (.not.all(ieee_is_finite(ws%logits))) error stop "nonfinite model logits"
      generated(i) = maxloc(ws%logits,dim=1,kind=int32)-1
      if (i > steps) exit
      call ft_forward_token_ref(model,kv,ws,generated(i),n+i-1,st,use_par=.true.)
      call check()
    end do
    call system_clock(last)
    if (r == 0) then
      baseline = generated
      print '(a,*(1x,i0))', "greedy IDs",baseline
      cycle
    end if
    if (any(generated /= baseline)) error stop "unstable greedy output"
    if (split <= first .or. last <= split) error stop "invalid timing interval"
    pp(r) = real(n,real64)*real(rate,real64)/real(split-first,real64)
    tg(r) = real(steps,real64)*real(rate,real64)/real(last-split,real64)
  end do
  call ft_bench_compute_stats(pp(1:),reps,stats,st)
  call check()
  print '(a,2f13.4)', "prefill mean sd ",stats%mean_tok_s,stats%stdev_tok_s
  call ft_bench_compute_stats(tg(1:),reps,stats,st)
  call check()
  print '(a,2f13.4)', "decode mean sd  ",stats%mean_tok_s,stats%stdev_tok_s
  call ft_workspace_free(ws)
  call ft_kv_cache_free(kv)
  call ft_model_free(model)
  if (.not.comparison%logit_gate_pass) error stop "logit gate failed"
contains
  subroutine check()
    if (.not.ft_is_ok(st)) error stop st%message
  end subroutine check
end program measure_prompt
