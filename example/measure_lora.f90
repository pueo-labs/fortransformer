!> Time a model with a LoRA adapter of any rank beside its weights.
!> usage: measure_lora MODEL TEXT_FILE PROMPT_TOKENS DECODE_TOKENS REPEATS ADAPTER_FILE RANK...
!> For each rank above 0 this writes ADAPTER_FILE with generated factors for every
!> layer projection, loads it and deletes it. Rank 0 is the model alone. Speed
!> does not depend on the values. Decoding follows the text, so every row does the
!> same work. Rows are interleaved and each shows its median.
program measure_lora
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  use fortransformer
  use ft_fixture_gen, only: ft_gen_adapter_gguf
  use ft_gguf, only: GGML_TYPE_F32
  implicit none
  type(ft_model_t), allocatable :: model
  type(ft_status_t) :: st
  integer(int32), allocatable :: ids(:)
  integer, allocatable :: rank(:)
  real(real64), allocatable :: pp(:, :), tg(:, :), mib(:)
  character(len=:), allocatable :: text, adapter
  character(len=512) :: arg
  integer :: np, nd, reps, i, r, u, ios
  logical :: exists

  if (command_argument_count() < 7) &
    error stop "usage: MODEL TEXT_FILE PROMPT_TOKENS DECODE_TOKENS REPEATS ADAPTER_FILE RANK..."
  np = number(3)
  nd = number(4)
  reps = number(5)
  if (np < 1 .or. nd < 1 .or. reps < 1) error stop "counts must be positive"
  call get_command_argument(6, arg)
  adapter = trim(arg)
  inquire (file=adapter, exist=exists)
  if (exists) error stop "the adapter file already exists"
  allocate (rank(command_argument_count() - 6))
  do i = 1, size(rank)
    rank(i) = number(6 + i)
  end do
  allocate (pp(reps, size(rank)), tg(reps, size(rank)), mib(size(rank)), model)

  call get_command_argument(1, arg)
  call ft_model_load(trim(arg), model, st); call need()
  call get_command_argument(2, arg)
  call read_text(trim(arg), text)
  call ft_tokenizer_encode(model%tok, text, .false., .false., ids, st); call need()
  if (size(ids) < np + nd) error stop "the text is too short"

  do r = 1, reps
    do i = 1, size(rank)
      if (rank(i) > 0) then
        call write_adapter(rank(i))
        call ft_lora_load(model, adapter, 1.0_real32, st); call need()
        open (newunit=u, file=adapter, status="old", iostat=ios)
        if (ios == 0) close (u, status="delete")
      end if
      mib(i) = real(model%lora_bytes, real64) / 1048576.0_real64
      call measure(pp(r, i), tg(r, i))
      call ft_lora_free(model)
    end do
  end do
  print '(a)', "rank  adapter MiB  prompt tok/s  decode tok/s"
  do i = 1, size(rank)
    print '(i4,f13.1,2f14.2)', rank(i), mib(i), median(pp(:, i)), median(tg(:, i))
  end do

contains

  integer function number(k) result(n)
    integer, intent(in) :: k
    call get_command_argument(k, arg)
    read (arg, *) n
  end function number

  subroutine need()
    if (ft_is_ok(st)) return
    print '(a)', st%message
    error stop 1
  end subroutine need

  subroutine read_text(name, s)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: s
    integer :: unit
    integer(int64) :: n
    open (newunit=unit, file=name, access="stream", form="unformatted", status="old", action="read")
    inquire (unit=unit, size=n)
    allocate (character(len=int(n)) :: s)
    read (unit) s
    close (unit)
  end subroutine read_text

  subroutine write_adapter(k)
    integer, intent(in) :: k
    character(len=48), allocatable :: names(:)
    integer, allocatable :: dims(:, :)
    integer :: l, m

    allocate (names(14 * model%hp%n_layers), dims(2, 14 * model%hp%n_layers))
    m = 0
    do l = 1, model%hp%n_layers
      associate (layer => model%layers(l))
        call add(names, dims, m, l, "attn_q", layer%wq, k)
        call add(names, dims, m, l, "attn_k", layer%wk, k)
        call add(names, dims, m, l, "attn_v", layer%wv, k)
        call add(names, dims, m, l, "attn_output", layer%wo, k)
        if (.not. layer%is_moe) then
          call add(names, dims, m, l, "ffn_gate", layer%wgate, k)
          call add(names, dims, m, l, "ffn_up", layer%wup, k)
          call add(names, dims, m, l, "ffn_down", layer%wdown, k)
        end if
      end associate
    end do
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", model%hp%arch, 0.0_real32, names(:m), dims(:, :m), &
                             GGML_TYPE_F32, .true., st, weight=1.0e-4_real32); call need()
  end subroutine write_adapter

  subroutine add(names, dims, m, l, name, w, k)
    character(len=48), intent(inout) :: names(:)
    integer, intent(inout) :: dims(:, :), m
    integer, intent(in) :: l, k
    character(len=*), intent(in) :: name
    type(ft_weight_2d_t), intent(in) :: w

    write (names(m + 1), '(a,i0,a)') "blk.", l - 1, "." // name // ".weight.lora_a"
    write (names(m + 2), '(a,i0,a)') "blk.", l - 1, "." // name // ".weight.lora_b"
    dims(:, m + 1) = [w%n_in, k]
    dims(:, m + 2) = [k, w%n_out]
    m = m + 2
  end subroutine add

  subroutine measure(prompt_rate, decode_rate)
    real(real64), intent(out) :: prompt_rate, decode_rate
    type(ft_workspace_t), allocatable :: ws
    type(ft_kv_cache_t), allocatable :: kv
    integer(int64) :: t0, t1, t2, hz
    integer :: k

    allocate (ws, kv)
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, np + nd, st, FT_KV_F16)
    call need()
    call ft_workspace_init(ws, model%hp, st, np + nd); call need()
    call system_clock(t0, hz)
    call ft_prefill_ref(model, kv, ws, ids(:np), st, use_par=.true.); call need()
    call system_clock(t1)
    do k = 1, nd
      call ft_forward_token_ref(model, kv, ws, ids(np + k), np + k - 1, st, use_par=.true.); call need()
    end do
    call system_clock(t2)
    prompt_rate = real(np, real64) * hz / real(max(1_int64, t1 - t0), real64)
    decode_rate = real(nd, real64) * hz / real(max(1_int64, t2 - t1), real64)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
  end subroutine measure

  pure real(real64) function median(x) result(m)
    real(real64), intent(in) :: x(:)
    real(real64) :: s(size(x)), t
    integer :: a, b

    s = x
    do a = 2, size(s)
      t = s(a)
      b = a - 1
      do while (b >= 1)
        if (s(b) <= t) exit
        s(b + 1) = s(b)
        b = b - 1
      end do
      s(b + 1) = t
    end do
    m = 0.5_real64 * (s((size(s) + 1) / 2) + s(size(s) / 2 + 1))
  end function median

end program measure_lora
