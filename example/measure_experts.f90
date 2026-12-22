!> Time a mixture-of-experts model with its experts loaded or read on demand.
!> usage: measure_experts MODEL TEXT_FILE PROMPT_TOKENS DECODE_TOKENS PERCENT...
!> Percent is the share of expert bytes the cache may hold; "loaded" reads every
!> expert first. Decoding follows the text, so every row does the same work.
!> The digest covers every logit and must match between rows.
program measure_experts
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  use fortransformer
  implicit none
  type(ft_status_t) :: st
  integer(int32), allocatable :: ids(:)
  character(len=:), allocatable :: path, text
  character(len=512) :: arg
  integer :: np, nd, i

  if (command_argument_count() < 5) error stop "usage: MODEL TEXT_FILE PROMPT_TOKENS DECODE_TOKENS loaded|PERCENT..."
  call get_command_argument(1, arg)
  path = trim(arg)
  call get_command_argument(2, arg)
  call read_text(trim(arg), text)
  call get_command_argument(3, arg)
  read (arg, *) np
  call get_command_argument(4, arg)
  read (arg, *) nd
  if (np < 1 .or. nd < 1) error stop "token counts must be positive"
  print '(a)', "cache    MiB  prompt tok/s  decode tok/s  hit %  read MiB/token  reading %  digest"
  do i = 5, command_argument_count()
    call get_command_argument(i, arg)
    call measure(trim(arg))
  end do

contains

  subroutine need()
    if (ft_is_ok(st)) return
    print '(a)', st%message
    error stop 1
  end subroutine need

  subroutine read_text(name, s)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: s
    integer :: u
    integer(int64) :: n
    open (newunit=u, file=name, access="stream", form="unformatted", status="old", action="read")
    inquire (unit=u, size=n)
    allocate (character(len=int(n)) :: s)
    read (u) s
    close (u)
  end subroutine read_text

  subroutine measure(label)
    character(len=*), intent(in) :: label
    type(ft_model_t), allocatable :: model
    type(ft_workspace_t), allocatable :: ws
    type(ft_kv_cache_t), allocatable :: kv
    integer(int64) :: budget, t0, t1, t2, hz, hits, misses, bytes, ticks, h
    real(real64) :: percent, pp, tg
    integer :: k

    allocate (model, ws, kv)
    call ft_model_load(path, model, st, experts_on_demand=label /= "loaded"); call need()
    if (.not. allocated(ids)) then
      call ft_tokenizer_encode(model%tok, text, .false., .false., ids, st); call need()
      if (size(ids) < np + nd) error stop "the text is too short"
    end if
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, np + nd, st, FT_KV_F16)
    call need()
    call ft_workspace_init(ws, model%hp, st, np + nd); call need()
    budget = model%expert_bytes
    if (label /= "loaded") then
      read (label, *) percent
      budget = max(ft_expert_cache_min_bytes(model%experts), int(0.01_real64 * percent * real(budget, real64), int64))
      call ft_expert_cache_init(ws%experts, model%experts, budget, st); call need()
    end if
    call system_clock(t0, hz)
    call ft_prefill_ref(model, kv, ws, ids(:np), st, use_par=.true.); call need()
    call system_clock(t1)
    h = mix(14695981_int64, ws%logits)
    hits = ws%experts%hits
    misses = ws%experts%misses
    bytes = ws%experts%bytes_read
    ticks = ws%experts%read_ticks
    call system_clock(t1)
    pp = real(np, real64) * hz / real(t1 - t0, real64)
    do k = 1, nd
      call ft_forward_token_ref(model, kv, ws, ids(np + k), np + k - 1, st, use_par=.true.); call need()
      h = mix(h, ws%logits)
    end do
    call system_clock(t2)
    tg = real(nd, real64) * hz / real(t2 - t1, real64)
    hits = ws%experts%hits - hits
    misses = ws%experts%misses - misses
    print '(a6,i7,f14.2,f14.2,f7.1,f16.1,f11.1,2x,z16.16)', label, budget / 1048576_int64, pp, tg, &
      100.0_real64 * hits / real(max(1_int64, hits + misses), real64), &
      real(ws%experts%bytes_read - bytes, real64) / 1048576.0_real64 / nd, &
      100.0_real64 * real(ws%experts%read_ticks - ticks, real64) / real(t2 - t1, real64), h
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine measure

  pure integer(int64) function mix(h0, x) result(h)
    integer(int64), intent(in) :: h0
    real(real32), intent(in) :: x(:)
    integer :: i
    h = h0
    do i = 1, size(x)
      h = ieor(ishftc(h, 13), int(transfer(x(i), 0_int32), int64))
    end do
  end function mix

end program measure_experts
