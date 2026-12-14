! A one-token tool router. Only the question and tool definitions enter
! the model. All numerical data stay in the caller's Fortran array.
program route_numerics
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fortransformer, only: ft_sci_signal_stats, int32, int64, real64, ft_model_t, ft_workspace_t, &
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
  character(*), parameter :: review_policy = &
    "One capital letter only. Pick the exact statistic requested for a signal already in memory. " // &
    "A signed arithmetic mean, B root mean square including DC, C maximum absolute value. " // &
    "Decline with E for range or peak-to-peak, F for mean square or power, G for an average of magnitudes, " // &
    "H for signed extrema, I for other processing, comparisons, or multiple outputs. " // &
    "D declines any other unsupported request. Do not compute. " // &
    "Examples: DC offset -> A, effective amplitude -> B, absolute peak -> C, median -> D."
  character(64), parameter :: questions(*) = [character(64) :: &
    "What is the average of these samples?", "Find the root mean square of the waveform.", &
    "Report the largest absolute value.", "Estimate its dominant frequency.", &
    "How much DC offset is there?", "Give me the RMS amplitude.", &
    "How far from zero does it get at its peak?", "Find the 95th percentile.", &
    "What is the peak-to-peak voltage?", "Calculate the mean absolute error.", &
    "Return the square of the RMS.", "Is the average above a threshold?", &
    "Give the signed arithmetic mean of this record.", "Find its highest absolute amplitude.", &
    "What is the quadratic mean of this sequence?", "Show the median signal level.", &
    "Report the mean of the raw values.", "What is the maximum distance from zero?", &
    "Give the effective value including any DC component.", "How much variation is there about the mean?", &
    "What constant bias do the readings have on average?", "What is the infinity norm?", &
    "Compute the root of the average of the squared samples.", "How many sign changes occur?", &
    "Compute the full range from the lowest to highest sample.", "Report the average squared amplitude.", &
    "Find the arithmetic mean of the absolute values.", "What is the maximum signed value?", &
    "Remove the DC component then calculate the RMS.", "Which sample has the greatest magnitude?", &
    "Return the sum of squares.", "Is the maximum absolute value over 10?", &
    "First take the average and then its absolute value.", "Find the minimum sample value.", &
    "Return the mean and RMS together.", "Find the difference between the largest and smallest values."]
  character(*), parameter :: expected = "ABCDABCDDDDDACBDACBDACBDDDDDDDDDDDDD"
  type(ft_model_t) :: model
  type(ft_workspace_t) :: ws
  type(ft_kv_cache_t) :: kv
  type(ft_status_t) :: st
  type(ft_chat_msg_t) :: messages(2)
  character(:), allocatable :: path
  character :: choice, proposal(size(questions)), critique(size(questions))
  character(32) :: option
  logical :: review, measured
  integer(int32), allocatable :: ids(:), previous(:), label(:), reference(:, :)
  integer(int32) :: actions(9), winner
  real(real64), allocatable :: signal(:)
  real(real64) :: result, exact, average, rms, peak
  integer :: n, i, j, hits, ctx, ncases, nlabels, wrong, missed

  if (command_argument_count() < 1) error stop "usage: route_numerics MODEL.gguf [--extended] [--review]"
  review = .false.
  ncases = 12
  do i = 2, command_argument_count()
    call get_command_argument(i, option)
    select case (option)
    case ("--extended")
      ncases = size(questions)
    case ("--review")
      review = .true.
    case default
      error stop "expected --extended or --review"
    end select
  end do
  nlabels = merge(9, 4, review)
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
  do j = 1, nlabels
    choice = achar(iachar("A") + j - 1)
    call ft_tokenizer_encode(model%tok, choice, .false., .false., label, st)
    call check()
    if (size(label) /= 1) error stop "each label must encode as one token"
    if (any(actions(1:j-1) == label(1))) error stop "ambiguous label tokens"
    actions(j) = label(1)
  end do

  ! A periodic test signal with analytically known mean, RMS and peak.
  allocate(signal(2**20), previous(0), reference(model%hp%n_vocab, ncases))
  signal = 1.0_real64
  signal(1::4) = -3.0_real64
  call evaluate(policy, 4, proposal)
  if (review) call evaluate(review_policy, 9, critique)

  ! Score after collecting both sets of decisions. Neither model prompt
  ! receives expected labels. Only a matching pair can invoke a tool in review mode.
  hits = 0
  measured = .false.
  wrong = 0
  missed = 0
  do i = 1, ncases
    choice = proposal(i)
    if (review) then
      if (critique(i) /= choice) choice = "D"
    end if
    if (choice == expected(i:i)) then
      hits = hits + 1
    else if (index("ABC", choice) > 0) then
      wrong = wrong + 1
    else if (expected(i:i) /= "D") then
      missed = missed + 1
    end if
    if (.not. measured .and. index("ABC", choice) > 0) then
      call ft_sci_signal_stats(signal, average, rms, peak, st)
      call check()
      measured = .true.
    end if
    select case (choice)
    case ("A")
      exact = 0.0_real64
      result = average
    case ("B")
      exact = sqrt(3.0_real64)
      result = rms
    case ("C")
      exact = 3.0_real64
      result = peak
    case default
      print '(a,1x,a,1x,a)', trim(questions(i)), choice, "no tool called"
      cycle
    end select
    if (.not. ieee_is_finite(result)) error stop "nonfinite signal statistic"
    if (abs(result-exact) > 32.0_real64*epsilon(result)) error stop "wrong signal statistic"
    print '(a,1x,a,1x,f12.8)', trim(questions(i)), choice, result
  end do
  print '(a,i0,a,i0,a,i0,a,i0)', "correct=", hits, "/", ncases, " wrong_calls=", wrong, " missed_calls=", missed
  call ft_workspace_free(ws)
  call ft_kv_cache_free(kv)
  call ft_model_free(model)
contains

  subroutine evaluate(instruction, nclass, answers)
    character(*), intent(in) :: instruction
    integer, intent(in) :: nclass
    character, intent(out) :: answers(:)
    integer :: i, j, pass, shared, processed, hits
    integer(int64) :: rate, first, last, elapsed
    character :: choice

    messages(1) = ft_chat_msg_t("system", instruction)
    call system_clock(count_rate=rate)
    if (rate <= 0) error stop "no clock"
    do pass = 1, 2
      elapsed = 0
      processed = 0
      hits = 0
      do i = 1, ncases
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
        do j = 1, nclass
          if (winner == actions(j)) choice = achar(iachar("A") + j - 1)
        end do
        if (index("EFGHI", choice) > 0) choice = "D"
        answers(i) = choice
        if (choice == expected(i:i)) hits = hits + 1
      end do
      print '(a,i0,a,i0,a,i0,a,i0,a,f10.4)', "pass=", pass, " correct=", hits, "/", ncases, &
        " forwarded=", processed, " prefill_seconds=", real(elapsed, real64)/real(rate, real64)
    end do
  end subroutine evaluate

  subroutine check()
    if (.not. ft_is_ok(st)) error stop st%message
  end subroutine check
end program route_numerics
