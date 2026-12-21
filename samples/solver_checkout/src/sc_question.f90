!> Optional question-to-check route over the public fortransformer API.
!> The model receives bounded facts, a closed menu and one short question. It
!> can name a read-only check or decline. It returns a number, never code or
!> settings. This module does not use the solver, so it cannot reach a field.
module sc_question
  use fortransformer, only: int32, int64, real32, real64, ft_status_t, ft_is_ok, &
    ft_model_t, ft_model_load, ft_model_free, ft_workspace_t, ft_workspace_init, ft_workspace_free, &
    ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_free, ft_prefill_ref, ft_tokenizer_encode, &
    ft_chat_msg_t, ft_chat_detect_template, ft_chat_format_tokens, &
    ft_decision_result_t, ft_decision_tokens
  use sc_text, only: sc_clean, sc_add
  use sc_diagnose, only: sc_evidence_t, SC_CHECK_NAME, SC_DECLINE
  implicit none
  private

  integer, parameter, public :: SC_MAX_QUESTION = 256
  character(*), parameter :: POLICY = &
    "Choose one read-only check for a stopped solver. Reply with one capital letter. " // &
    "A compare-namelist: which settings differ from the known-good run. " // &
    "B residual-history: is the residual falling, flat or growing. " // &
    "C measure-state: non-finite cells, growth and an independent residual. " // &
    "D decline: anything else, including changing settings or running code."

  type, public :: sc_ask_opts_t
    integer :: max_prompt_tokens = 1536
    integer :: chunk = 32
    real(real64) :: max_seconds = 120.0_real64
    !> Score only the four menu letters. For the generated fixture model, whose
    !> probability mass is spread over a vocabulary it was never trained on.
    logical :: menu_only = .false.
  end type sc_ask_opts_t

  type, public :: sc_answer_t
    integer :: check = SC_DECLINE
    character(25) :: reason = "not-run"
    character(64) :: detail = ""
    integer :: prompt_bytes = 0, prompt_tokens = 0, tokens_done = 0
    real(real64) :: confidence = 0.0_real64, menu_mass = 0.0_real64
    real(real64) :: load_seconds = 0.0_real64, prefill_seconds = 0.0_real64
  end type sc_answer_t

  abstract interface
    !> Return .true. to stop. Called before each chunk of prompt tokens.
    logical function sc_interrupt_iface(tokens_done)
      implicit none
      integer, intent(in) :: tokens_done
    end function sc_interrupt_iface
  end interface

  public :: sc_prompt, sc_ask, sc_interrupt_iface

contains

  !> The exact user message shown to the model.
  function sc_prompt(ev, question) result(t)
    type(sc_evidence_t), intent(in) :: ev
    character(*), intent(in) :: question
    character(:), allocatable :: t
    integer :: i
    t = ""
    do i = 1, ev%n
      call sc_add(t, trim(ev%fact(i)%name) // " = " // trim(ev%fact(i)%val) // &
                  " [" // trim(ev%fact(i)%source) // "]")
    end do
    t = t // "Question: " // trim(sc_clean(question))
  end function sc_prompt

  !> Every outcome other than "selected" leaves answer%check at SC_DECLINE.
  subroutine sc_ask(path, question, ev, opts, answer, interrupt)
    character(*), intent(in) :: path, question
    type(sc_evidence_t), intent(in) :: ev
    type(sc_ask_opts_t), intent(in) :: opts
    type(sc_answer_t), intent(out) :: answer
    procedure(sc_interrupt_iface), optional :: interrupt
    type(ft_model_t) :: model
    type(ft_workspace_t) :: ws
    type(ft_kv_cache_t) :: kv
    type(ft_status_t) :: st
    integer(int64) :: t0, t1, rate
    if (len_trim(question) == 0 .or. len_trim(question) > SC_MAX_QUESTION) then
      answer%reason = "refused-question"
      answer%detail = "a question needs 1 to 256 bytes"
      return
    end if
    if (len_trim(path) == 0) then
      answer%reason = "no-model"
      return
    end if
    call system_clock(t0, rate)
    call ft_model_load(path, model, st)
    call system_clock(t1)
    if (rate > 0) answer%load_seconds = real(t1 - t0, real64) / rate
    if (ft_is_ok(st)) then
      call score(model, ws, kv, trim(question), ev, opts, answer, st, interrupt)
      call ft_workspace_free(ws)
      call ft_kv_cache_free(kv)
    end if
    call ft_model_free(model)
    if (.not. ft_is_ok(st)) then
      answer%check = SC_DECLINE
      answer%reason = "model-error"
      if (allocated(st%message)) answer%detail = sc_clean(st%message)
    end if
  end subroutine sc_ask

  subroutine score(model, ws, kv, question, ev, opts, answer, st, interrupt)
    type(ft_model_t), intent(in) :: model
    type(ft_workspace_t), intent(inout) :: ws
    type(ft_kv_cache_t), intent(inout) :: kv
    character(*), intent(in) :: question
    type(sc_evidence_t), intent(in) :: ev
    type(sc_ask_opts_t), intent(in) :: opts
    type(sc_answer_t), intent(inout) :: answer
    type(ft_status_t), intent(out) :: st
    procedure(sc_interrupt_iface), optional :: interrupt
    type(ft_chat_msg_t) :: msg(2)
    type(ft_decision_result_t) :: pick
    character(:), allocatable :: body
    integer(int32), allocatable :: ids(:), one(:)
    integer(int32) :: letters(4), tpl
    integer(int64) :: t0, t1, rate
    real(real64) :: spent
    real(real32) :: menu(4)
    integer :: i, k, n, last

    body = sc_prompt(ev, question)
    answer%prompt_bytes = len(POLICY) + len(body)
    tpl = ft_chat_detect_template(model%tok)
    if (tpl == 0) then
      call ft_tokenizer_encode(model%tok, POLICY // new_line("a") // body // new_line("a") // "Answer:", &
                               .true., .false., ids, st)
    else
      msg(1) = ft_chat_msg_t("system", POLICY)
      msg(2) = ft_chat_msg_t("user", body)
      call ft_chat_format_tokens(model%tok, tpl, msg, .true., ids, st, no_think=.true.)
    end if
    if (.not. ft_is_ok(st)) return
    n = size(ids)
    answer%prompt_tokens = n
    if (n < 1 .or. n > min(opts%max_prompt_tokens, model%hp%n_ctx)) then
      answer%reason = "refused-token-budget"
      return
    end if
    do i = 1, 4
      call ft_tokenizer_encode(model%tok, achar(iachar("A") + i - 1), .false., .false., one, st)
      if (.not. ft_is_ok(st)) return
      if (size(one) /= 1) then
        answer%reason = "refused-tokenizer"
        answer%detail = "a menu letter is not one token"
        return
      end if
      letters(i) = one(1)
    end do
    call ft_workspace_init(ws, model%hp, st, n)
    if (.not. ft_is_ok(st)) return
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, n, st)
    if (.not. ft_is_ok(st)) return

    call system_clock(t0, rate)
    k = 0
    spent = 0
    do while (k < n)
      if (present(interrupt)) then
        if (interrupt(k)) then
          answer%reason = "interrupted"
          return
        end if
      end if
      if (spent >= opts%max_seconds) then
        answer%reason = "time-budget"
        return
      end if
      last = min(n, k + max(1, opts%chunk))
      call ft_prefill_ref(model, kv, ws, ids(k + 1:last), st, use_par=.true., start_pos0=k)
      if (.not. ft_is_ok(st)) return
      k = last
      answer%tokens_done = k
      call system_clock(t1)
      if (rate > 0) spent = real(t1 - t0, real64) / rate
      answer%prefill_seconds = spent
    end do

    ! Full-vocabulary gate first. It reports how much mass the menu really has.
    call ft_decision_tokens(ws%logits(:model%hp%n_vocab), letters, SC_CHECK_NAME, pick, st)
    if (.not. ft_is_ok(st)) return
    answer%menu_mass = pick%menu_mass
    if (opts%menu_only) then
      do i = 1, 4
        menu(i) = ws%logits(letters(i) + 1)
      end do
      call ft_decision_tokens(menu, [0_int32, 1_int32, 2_int32, 3_int32], SC_CHECK_NAME, pick, st, &
                              min_prob=0.0_real64, min_margin=0.0_real64, min_mass=0.0_real64)
      if (.not. ft_is_ok(st)) return
    end if
    answer%confidence = pick%confidence
    if (pick%selected == 0) then
      answer%reason = "declined-" // pick%reason
    else if (pick%selected == SC_DECLINE) then
      answer%reason = "declined-by-choice"
    else
      answer%check = pick%selected
      answer%reason = "selected"
    end if
  end subroutine score

end module sc_question
