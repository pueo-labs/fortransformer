! A one-token tool router. Only the question and tool definitions enter
! the model. All numerical data stay in the caller's Fortran array.
program route_numerics
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fortransformer, only: int32, int64, real64, ft_model_t, ft_workspace_t, &
    ft_kv_cache_t, ft_status_t, ft_model_load, ft_model_free, ft_is_ok, ft_chat_msg_t, &
    ft_chat_format_tokens, FT_CHAT_CHATML, ft_tokenizer_encode, ft_prefill_ref, &
    ft_workspace_init, ft_workspace_free, ft_kv_cache_init, ft_kv_cache_free
  implicit none
  character(*), parameter :: policy = &
    "Select one tool to analyze a sampled signal. Reply with exactly one capital letter. " // &
    "A computes the arithmetic mean (signed DC offset). " // &
    "B computes the root mean square (RMS amplitude). " // &
    "C computes the peak absolute magnitude (largest excursion from zero). " // &
    "D declines any other request, including missing tools. " // &
    "The signal is already in memory. Do not ask for samples or calculate the result. " // &
    "Examples: average level -> A, effective amplitude -> B, absolute peak -> C, median -> D."
  character(64), parameter :: questions(*) = [character(64) :: &
    "What is the average of these samples?", "Find the root mean square of the waveform.", &
    "Report the largest absolute value.", "Estimate its dominant frequency.", &
    "How much DC offset is there?", "Give me the RMS amplitude.", &
    "How far from zero does it get at its peak?", "Find the 95th percentile.", &
    "What is the peak-to-peak voltage?", "Calculate the mean absolute error.", &
    "Return the square of the RMS.", "Is the average above a threshold?"]
  character(*), parameter :: expected = "ABCDABCDDDDD"
  type(ft_model_t) :: model
  type(ft_workspace_t) :: ws
  type(ft_kv_cache_t) :: kv
  type(ft_status_t) :: st
  type(ft_chat_msg_t) :: messages(2)
  character(:), allocatable :: path
  character :: choice
  integer(int32), allocatable :: ids(:), previous(:), label(:), reference(:, :)
  integer(int32) :: actions(4), winner
  real(real64), allocatable :: signal(:)
  real(real64) :: result, exact
  integer(int64) :: rate, first, last, elapsed
  integer :: n, i, j, pass, shared, processed, hits, ctx

  if (command_argument_count() /= 1) error stop "usage: route_numerics MODEL.gguf"
  call get_command_argument(1, length=n)
  allocate(character(n) :: path)
  call get_command_argument(1, path)
  call ft_model_load(path, model, st)
  call check()
  ctx = min(512, model%hp%n_ctx)
  call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, ctx, st)
  call check()
  call ft_workspace_init(ws, model%hp, st, ctx)
  call check()
  do j = 1, 4
    choice = achar(iachar("A") + j - 1)
    call ft_tokenizer_encode(model%tok, choice, .false., .false., label, st)
    call check()
    if (size(label) /= 1) error stop "each label must encode as one token"
    if (any(actions(1:j-1) == label(1))) error stop "ambiguous label tokens"
    actions(j) = label(1)
  end do

  ! A periodic test signal with analytically known mean, RMS and peak.
  allocate(signal(2**20), previous(0), reference(model%hp%n_vocab, size(questions)))
  signal = 1.0_real64
  signal(1::4) = -3.0_real64
  messages(1) = ft_chat_msg_t("system", policy)
  call system_clock(count_rate=rate)
  if (rate <= 0) error stop "no clock"
  do pass = 1, 2
    elapsed = 0
    processed = 0
    hits = 0
    do i = 1, size(questions)
      messages(2) = ft_chat_msg_t("user", trim(questions(i)))
      call ft_chat_format_tokens(model%tok, FT_CHAT_CHATML, messages, .true., ids, st, no_think=.true.)
      call check()
      if (size(ids) < 1 .or. size(ids) > ctx) error stop "prompt outside context"
      ! Each pass starts cold. Reuse only the identical causal prefix
      ! within this session. Always replay at least the final input token.
      shared = 0
      if (pass == 2 .and. i > 1) then
        do j = 1, min(size(ids)-1, size(previous), kv%n_used)
          if (ids(j) /= previous(j)) exit
          shared = j
        end do
      end if
      kv%n_used = shared
      processed = processed + size(ids) - shared
      call system_clock(first)
      call ft_prefill_ref(model, kv, ws, ids(shared+1:), st, use_par=.true., start_pos0=shared)
      call system_clock(last)
      call check()
      elapsed = elapsed + last - first
      if (.not. all(ieee_is_finite(ws%logits))) error stop "nonfinite logits"
      if (pass == 1) then
        reference(:, i) = transfer(ws%logits, [0_int32])
      else
        if (any(reference(:, i) /= transfer(ws%logits, [0_int32]))) error stop "prefix changed logits"
      end if
      call move_alloc(ids, previous)
      ! Full-vocabulary winner. Unknown tokens never dispatch a tool.
      winner = maxloc(ws%logits, dim=1, kind=int32) - 1
      choice = "?"
      do j = 1, 4
        if (winner == actions(j)) choice = achar(iachar("A") + j - 1)
      end do
      if (choice == expected(i:i)) hits = hits + 1
      if (pass == 1) cycle
      select case (choice)
      case ("A")
        exact = 0.0_real64
        result = sum(signal) / real(size(signal), real64)
      case ("B")
        exact = sqrt(3.0_real64)
        ! All squares and partial sums here are exact integers below
        ! 2**53. Unbounded inputs would require a scaled norm instead.
        result = sqrt(dot_product(signal, signal) / real(size(signal), real64))
      case ("C")
        exact = 3.0_real64
        result = maxval(abs(signal))
      case default
        print '(a,1x,a,1x,a)', trim(questions(i)), choice, "no tool called"
        cycle
      end select
      if (.not. ieee_is_finite(result)) error stop "nonfinite signal statistic"
      if (abs(result-exact) > 32.0_real64*epsilon(result)) error stop "wrong signal statistic"
      print '(a,1x,a,1x,f12.8)', trim(questions(i)), choice, result
    end do
    print '(a,i0,a,i0,a,i0,a,i0,a,f10.4)', "pass=", pass, " correct=", hits, "/", size(questions), &
      " forwarded=", processed, " prefill_seconds=", real(elapsed, real64)/real(rate, real64)
  end do
  call ft_workspace_free(ws)
  call ft_kv_cache_free(kv)
  call ft_model_free(model)
contains
  subroutine check()
    if (.not. ft_is_ok(st)) error stop st%message
  end subroutine check
end program route_numerics
