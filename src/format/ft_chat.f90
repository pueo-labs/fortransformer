!> Wave 5 hard-coded chat template assembler (Kernel K17, docs/math/04-decoding.md).
!> Zero Jinja interpreter: special tokens are looked up and inserted directly as
!> exact 0-based token IDs, never re-tokenized from text.
module ft_chat
  use ft_kinds, only: int32
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_INVALID_ARG
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_lookup, ft_tokenizer_encode, &
    FT_THINK_OPEN, FT_THINK_CLOSED
  implicit none
  private

  public :: FT_CHAT_AUTO, FT_CHAT_CHATML, FT_CHAT_LLAMA3
  public :: ft_chat_msg_t, ft_chat_detect_template, ft_chat_format_tokens
  public :: ft_chat_opens_reasoning, ft_chat_drop_reasoning, ft_chat_find_call

  integer(int32), parameter :: FT_CHAT_AUTO   = 0_int32
  integer(int32), parameter :: FT_CHAT_CHATML = 1_int32
  integer(int32), parameter :: FT_CHAT_LLAMA3 = 2_int32

  type :: ft_chat_msg_t
    character(len=:), allocatable :: role
    character(len=:), allocatable :: content
  end type ft_chat_msg_t

contains

  subroutine append_id(buf, n, cap, id_val)
    integer(int32), allocatable, intent(inout) :: buf(:)
    integer, intent(inout) :: n, cap
    integer(int32), intent(in) :: id_val
    integer(int32), allocatable :: tmp(:)

    if (n >= cap) then
      cap = max(32, cap * 2)
      allocate (tmp(cap))
      if (n > 0) tmp(1:n) = buf(1:n)
      call move_alloc(tmp, buf)
    end if
    n = n + 1
    buf(n) = id_val
  end subroutine append_id

  subroutine append_ids(buf, n, cap, extra)
    integer(int32), allocatable, intent(inout) :: buf(:)
    integer, intent(inout) :: n, cap
    integer(int32), intent(in) :: extra(:)
    integer :: i

    do i = 1, size(extra)
      call append_id(buf, n, cap, extra(i))
    end do
  end subroutine append_ids

  !> Auto-detect the model's native chat template from its vocabulary special tokens.
  !> Returns FT_CHAT_CHATML, FT_CHAT_LLAMA3, or 0 if no chat markers are present.
  pure integer(int32) function ft_chat_detect_template(tok) result(tpl)
    type(ft_tokenizer_t), intent(in) :: tok

    tpl = 0_int32
    if (.not. tok%loaded) return
    if (ft_tokenizer_lookup(tok, "<|im_start|>") >= 0_int32 .and. &
        ft_tokenizer_lookup(tok, "<|im_end|>") >= 0_int32) then
      tpl = FT_CHAT_CHATML
    else if (ft_tokenizer_lookup(tok, "<|begin_of_text|>") >= 0_int32 .and. &
             ft_tokenizer_lookup(tok, "<|start_header_id|>") >= 0_int32 .and. &
             ft_tokenizer_lookup(tok, "<|end_header_id|>") >= 0_int32 .and. &
             ft_tokenizer_lookup(tok, "<|eot_id|>") >= 0_int32) then
      tpl = FT_CHAT_LLAMA3
    end if
  end function ft_chat_detect_template

  !> True when ft_chat_format_tokens ends the prompt inside an open <think> block.
  pure logical function ft_chat_opens_reasoning(tok, template_id, no_think) result(opens)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: template_id
    logical, intent(in) :: no_think
    integer(int32) :: tpl

    tpl = template_id
    if (tpl == FT_CHAT_AUTO) tpl = ft_chat_detect_template(tok)
    opens = .false.
    if (tpl /= FT_CHAT_CHATML .or. no_think .or. tok%think /= FT_THINK_OPEN) return
    opens = ft_tokenizer_lookup(tok, "<think>") >= 0_int32
  end function ft_chat_opens_reasoning

  !> The answer in a reply that begins with a <think> block, which chat
  !> templates leave out of earlier turns. Like those templates, it takes what
  !> follows the last </think>. Empty when the block never ends.
  pure function ft_chat_drop_reasoning(reply) result(answer)
    character(len=*), intent(in) :: reply
    character(len=:), allocatable :: answer
    character(len=*), parameter :: BLANK = " " // achar(9) // achar(10) // achar(13)
    integer :: first, last

    answer = reply
    first = verify(reply, BLANK)
    if (first == 0) return
    if (index(reply(first:), "<think>") /= 1) return
    answer = ""
    last = index(reply, "</think>", back=.true.)
    if (last == 0) return
    last = last + len("</think>")
    first = verify(reply(last:), BLANK)
    if (first > 0) answer = reply(last + first - 1:)
  end function ft_chat_drop_reasoning

  !> Find the first <tool_call> that is not part of a thought. first is the
  !> position after its tag, or 0. last is the position before </tool_call>, or
  !> 0 while the call has no end. Think tags inside the call are its own text.
  pure subroutine ft_chat_find_call(text, first, last)
    character(len=*), intent(in) :: text
    integer, intent(out) :: first, last
    integer :: p, call_at, think_at, closed

    first = 0
    last = 0
    p = 1
    do
      call_at = index(text(p:), "<tool_call>")
      if (call_at == 0) return
      think_at = index(text(p:), "<think>")
      if (think_at == 0 .or. think_at > call_at) exit
      p = p + think_at - 1
      closed = index(text(p:), "</think>")
      if (closed == 0) return
      p = p + closed - 1 + len("</think>")
    end do
    first = p + call_at - 1 + len("<tool_call>")
    closed = index(text(first:), "</tool_call>")
    if (closed > 0) last = first + closed - 2
  end subroutine ft_chat_find_call

  !> Assemble exact prompt token IDs for single-turn or multi-turn chat inputs.
  subroutine ft_chat_format_tokens(tok, template_id, messages, add_gen_prompt, ids, status, no_think)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: template_id
    type(ft_chat_msg_t), intent(in) :: messages(:)
    logical, intent(in) :: add_gen_prompt
    integer(int32), allocatable, intent(out) :: ids(:)
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: no_think
    character(len=1), parameter :: LF = achar(10)
    integer(int32) :: tpl, id_im_start, id_im_end, id_bot, id_sh, id_eh, id_eot
    integer(int32) :: id_th_open, id_th_close
    integer(int32), allocatable :: buf(:), part(:)
    integer :: i, n, cap
    logical :: do_no_think

    if (.not. tok%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tokenizer is not loaded")
      return
    end if

    tpl = template_id
    if (tpl == FT_CHAT_AUTO) then
      tpl = ft_chat_detect_template(tok)
      if (tpl == 0_int32) then
        status = ft_status_err(FT_ERR_FORMAT, &
          "could not auto-detect ChatML or Llama-3 special tokens in vocabulary")
        return
      end if
    end if
    do_no_think = tok%think == FT_THINK_CLOSED
    if (present(no_think)) do_no_think = do_no_think .or. no_think

    n = 0
    cap = 64
    allocate (buf(cap))

    select case (tpl)
    case (FT_CHAT_CHATML)
      ! ChatML (SmolLM2-Instruct, Qwen2-Instruct):
      !   <|im_start|>{role}\n{content}<|im_end|>\n
      id_im_start = ft_tokenizer_lookup(tok, "<|im_start|>")
      id_im_end   = ft_tokenizer_lookup(tok, "<|im_end|>")
      if (id_im_start < 0_int32 .or. id_im_end < 0_int32) then
        deallocate (buf)
        status = ft_status_err(FT_ERR_FORMAT, &
          "ChatML requires <|im_start|> and <|im_end|> special tokens in vocabulary")
        return
      end if

      do i = 1, size(messages)
        if (.not. allocated(messages(i)%role) .or. .not. allocated(messages(i)%content)) then
          deallocate (buf)
          status = ft_status_err(FT_ERR_INVALID_ARG, "chat message role/content not allocated")
          return
        end if
        call append_id(buf, n, cap, id_im_start)
        call ft_tokenizer_encode(tok, messages(i)%role // LF // messages(i)%content, &
                                 .false., .false., part, status)
        if (.not. ft_is_ok(status)) then
          deallocate (buf)
          return
        end if
        call append_ids(buf, n, cap, part)
        call append_id(buf, n, cap, id_im_end)
        call ft_tokenizer_encode(tok, LF, .false., .false., part, status)
        if (.not. ft_is_ok(status)) then
          deallocate (buf)
          return
        end if
        call append_ids(buf, n, cap, part)
      end do

      if (add_gen_prompt) then
        call append_id(buf, n, cap, id_im_start)
        call ft_tokenizer_encode(tok, "assistant" // LF, .false., .false., part, status)
        if (.not. ft_is_ok(status)) then
          deallocate (buf)
          return
        end if
        call append_ids(buf, n, cap, part)
        if (do_no_think) then
          id_th_open  = ft_tokenizer_lookup(tok, "<think>")
          id_th_close = ft_tokenizer_lookup(tok, "</think>")
          if (id_th_open >= 0_int32 .and. id_th_close >= 0_int32) then
            call append_id(buf, n, cap, id_th_open)
            call ft_tokenizer_encode(tok, LF // LF, .false., .false., part, status)
            if (ft_is_ok(status)) call append_ids(buf, n, cap, part)
            call append_id(buf, n, cap, id_th_close)
            call ft_tokenizer_encode(tok, LF // LF, .false., .false., part, status)
            if (ft_is_ok(status)) call append_ids(buf, n, cap, part)
          end if
        else if (ft_chat_opens_reasoning(tok, tpl, do_no_think)) then
          call append_id(buf, n, cap, ft_tokenizer_lookup(tok, "<think>"))
          call ft_tokenizer_encode(tok, LF, .false., .false., part, status)
          if (ft_is_ok(status)) call append_ids(buf, n, cap, part)
        end if
      end if

    case (FT_CHAT_LLAMA3)
      ! Llama-3 instruct format:
      !   <|begin_of_text|><|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>
      id_bot = ft_tokenizer_lookup(tok, "<|begin_of_text|>")
      id_sh  = ft_tokenizer_lookup(tok, "<|start_header_id|>")
      id_eh  = ft_tokenizer_lookup(tok, "<|end_header_id|>")
      id_eot = ft_tokenizer_lookup(tok, "<|eot_id|>")
      if (id_bot < 0_int32 .or. id_sh < 0_int32 .or. &
          id_eh < 0_int32 .or. id_eot < 0_int32) then
        deallocate (buf)
        status = ft_status_err(FT_ERR_FORMAT, &
          "Llama-3 template requires <|begin_of_text|>, <|start_header_id|>, <|end_header_id|>, <|eot_id|>")
        return
      end if

      call append_id(buf, n, cap, id_bot)
      do i = 1, size(messages)
        if (.not. allocated(messages(i)%role) .or. .not. allocated(messages(i)%content)) then
          deallocate (buf)
          status = ft_status_err(FT_ERR_INVALID_ARG, "chat message role/content not allocated")
          return
        end if
        call append_id(buf, n, cap, id_sh)
        call ft_tokenizer_encode(tok, messages(i)%role, .false., .false., part, status)
        if (.not. ft_is_ok(status)) then
          deallocate (buf)
          return
        end if
        call append_ids(buf, n, cap, part)
        call append_id(buf, n, cap, id_eh)
        call ft_tokenizer_encode(tok, LF // LF // messages(i)%content, .false., .false., part, status)
        if (.not. ft_is_ok(status)) then
          deallocate (buf)
          return
        end if
        call append_ids(buf, n, cap, part)
        call append_id(buf, n, cap, id_eot)
      end do

      if (add_gen_prompt) then
        call append_id(buf, n, cap, id_sh)
        call ft_tokenizer_encode(tok, "assistant", .false., .false., part, status)
        if (.not. ft_is_ok(status)) then
          deallocate (buf)
          return
        end if
        call append_ids(buf, n, cap, part)
        call append_id(buf, n, cap, id_eh)
        call ft_tokenizer_encode(tok, LF // LF, .false., .false., part, status)
        if (.not. ft_is_ok(status)) then
          deallocate (buf)
          return
        end if
        call append_ids(buf, n, cap, part)
      end if

    case default
      deallocate (buf)
      status = ft_status_err(FT_ERR_UNSUPPORTED, "unsupported chat template ID")
      return
    end select

    allocate (ids(n))
    if (n > 0) ids(1:n) = buf(1:n)
    deallocate (buf)
    status = ft_status_ok()
  end subroutine ft_chat_format_tokens

end module ft_chat
