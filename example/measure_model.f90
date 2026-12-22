!> Time prefill and greedy decode on the parallel path, and digest every logit.
!> usage: measure_model MODEL PROMPT_TOKENS DECODE_TOKENS f16|f32 REPS
!> The first pass is untimed and produces the digest. Rates are median (min-max).
program measure_model
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  use fortransformer
  implicit none
  type(ft_model_t) :: model
  type(ft_workspace_t) :: ws
  type(ft_kv_cache_t) :: kv
  type(ft_status_t) :: st
  integer(int32), allocatable :: ids(:), prompt(:)
  character(512) :: arg(5)
  character(:), allocatable :: text
  integer :: np, nd, reps, r, i
  integer(int32) :: next, kind
  integer(int64) :: t0, t1, t2, hz, h
  real(real64) :: pp(0:9), tg(0:9)
  if (command_argument_count() /= 5) error stop "usage: MODEL PROMPT_TOKENS DECODE_TOKENS f16|f32 REPS"
  do i = 1, 5
    call get_command_argument(i, arg(i))
  end do
  read (arg(2), *) np
  read (arg(3), *) nd
  read (arg(5), *) reps
  if (np < 1 .or. nd < 1 .or. reps < 1 .or. reps > ubound(pp, 1)) error stop "positive counts, at most 9 repetitions"
  kind = FT_KV_F16
  if (arg(4) == "f32") kind = FT_KV_F32
  call ft_model_load(trim(arg(1)), model, st); call need()
  text = ""
  do i = 1, 1 + np / 12
    text = text // "The laboratory recorded a pressure of " // achar(48 + mod(i, 10)) // &
           " bar before the valve closed, and the crew wrote a note about it. "
  end do
  call ft_tokenizer_encode(model%tok, text, .false., .false., ids, st); call need()
  if (size(ids) < np) error stop "short prompt"
  prompt = ids(:np)
  call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, np + nd, st, kind); call need()
  call ft_workspace_init(ws, model%hp, st, np + nd); call need()
  do r = 0, reps
    call ft_kv_cache_reset(kv)
    h = 0
    call system_clock(t0, hz)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_par=.true.); call need()
    call system_clock(t1)
    call mix()
    do i = 1, nd
      next = int(maxloc(ws%logits(:model%hp%n_vocab), 1) - 1, int32)
      call ft_forward_token_ref(model, kv, ws, next, np + i - 1, st, use_par=.true.); call need()
      if (r == 0) call mix()
    end do
    call system_clock(t2)
    if (r == 0) then
      print '(a,i0)', "digest ", h
    else
      pp(r) = np * real(hz, real64) / real(t1 - t0, real64)
      tg(r) = nd * real(hz, real64) / real(t2 - t1, real64)
    end if
  end do
  call sort(pp(1:reps)); call sort(tg(1:reps))
  print '(a,i0,1x,a,2(a,f9.2,a,f8.2,a,f8.2,a))', "np=", np, trim(arg(4)), &
    "  pp ", pp((reps + 1) / 2), " (", pp(1), "-", pp(reps), ")", "  tg ", tg((reps + 1) / 2), " (", tg(1), "-", tg(reps), ")"
contains
  subroutine need()
    if (.not. ft_is_ok(st)) then
      print '(a)', st%message
      error stop 1
    end if
  end subroutine need
  subroutine mix()
    integer :: k
    if (r /= 0) return
    do k = 1, model%hp%n_vocab
      h = mod(h * 1000003_int64 + iand(int(transfer(ws%logits(k), 1_int32), int64), &
                                       4294967295_int64), 2147483647_int64 * 1021)
    end do
  end subroutine mix
  subroutine sort(a)
    real(real64), intent(inout) :: a(:)
    real(real64) :: z
    integer :: p, q
    do p = 1, size(a) - 1
      do q = p + 1, size(a)
        if (a(q) < a(p)) then
          z = a(p); a(p) = a(q); a(q) = z
        end if
      end do
    end do
  end subroutine sort
end program measure_model
