!> Constrained output. Each step rules out every token that would break the
!> chosen form, then samples from the rest:
!>   - one entry of a closed list
!>   - one JSON object (RFC 8259)
!>   - one object or namelist with the fields and types of a schema
!>   - a loosely checked Fortran namelist
!> A run that reaches its token limit early returns FT_ERR_LIMIT, so partial
!> text is never reported as a complete result.
module ft_constrained
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_FORMAT, FT_ERR_LIMIT
  use ft_kv_cache, only: ft_kv_cache_t, ft_recurrent_t, ft_kv_cache_mark, ft_kv_cache_rewind
  use ft_model, only: ft_model_t, ft_workspace_t, ft_token_table_t
  use ft_forward, only: ft_gen_stats_t, ft_prefill_ref, ft_forward_token_ref
  use ft_sampler, only: ft_sampler_params_t, ft_sample_next_token
  use ft_rng, only: ft_rng_t
  use ft_schema, only: ft_schema_t, ft_schema_state_t, ft_schema_step, ft_schema_is_done
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_encode, ft_tokenizer_token_bytes, &
                          ft_tokenizer_is_eog, FT_TOK_CONTROL, FT_TOK_UNKNOWN, FT_TOK_UNUSED
  use ft_utf8, only: ft_utf8_next
  implicit none
  private

  public :: ft_choice_result_t, ft_json_fsm_t, ft_nml_fsm_t
  public :: ft_json_fsm_init, ft_json_fsm_can_accept, ft_json_fsm_step, ft_json_fsm_is_done
  public :: ft_nml_fsm_init, ft_nml_fsm_can_accept, ft_nml_fsm_step, ft_nml_fsm_is_done
  public :: ft_generate_choices_constrained, ft_generate_json_constrained, &
            ft_generate_namelist_constrained, ft_generate_schema_constrained

  ! JSON object states. Number states come last so one comparison finds them.
  integer, parameter :: JS_START = 0, JS_FIRST_KEY = 1, JS_KEY = 2, JS_COLON = 3
  integer, parameter :: JS_FIRST_ITEM = 4, JS_VALUE = 5, JS_AFTER = 6, JS_STRING = 7
  integer, parameter :: JS_ESCAPE = 8, JS_HEX = 9, JS_TRUE = 10, JS_FALSE = 11
  integer, parameter :: JS_NULL = 12, JS_DONE = 13
  integer, parameter :: JS_MINUS = 14, JS_ZERO = 15, JS_WHOLE = 16, JS_POINT = 17
  integer, parameter :: JS_FRACTION = 18, JS_E = 19, JS_E_SIGN = 20, JS_EXPONENT = 21
  integer, parameter :: JSON_MAX_DEPTH = 16

  ! Fortran &namelist ... / structural FSM states
  integer, parameter :: NM_EXPECT_AMP    = 0
  integer, parameter :: NM_GROUP_NAME    = 1
  integer, parameter :: NM_BODY          = 2
  integer, parameter :: NM_IN_SQUOTE     = 3
  integer, parameter :: NM_IN_DQUOTE     = 4
  integer, parameter :: NM_DONE          = 5
  integer, parameter :: NM_NAME          = 6
  integer, parameter :: NM_EQUALS        = 7
  integer, parameter :: NM_MAX_SPACES    = 32 ! or a model can go on forever

  integer, parameter :: RULE_JSON = 1, RULE_NAMELIST = 2, RULE_SCHEMA = 3

  type :: ft_json_fsm_t
    integer :: state = JS_START
    integer :: depth = 0
    integer :: objects = 0             !! one bit for each open bracket
    logical :: in_key = .false.
    integer :: pos = 0                 !! place in a literal or \u escape
    integer :: need = 0                !! UTF-8 continuation bytes still expected
    integer :: next_lo = 128, next_hi = 191
    integer :: spaces = 0              !! whitespace since the last other byte
    integer :: max_spaces = huge(1)
    integer :: chars_seen = 0
    integer :: max_chars = 4096
  end type ft_json_fsm_t

  type :: ft_nml_fsm_t
    integer :: state = NM_EXPECT_AMP
    integer :: group_len = 0
    integer :: spaces = 0              !! whitespace since the last other byte
    integer :: chars_seen = 0
    integer :: max_chars = 4096
  end type ft_nml_fsm_t

  !> The one position that masked generation tracks.
  type :: rule_t
    integer :: kind = RULE_JSON
    type(ft_json_fsm_t) :: json
    type(ft_nml_fsm_t) :: nml
    type(ft_schema_state_t) :: schema
  end type rule_t

  type :: ft_choice_result_t
    integer :: chosen_idx = 0
    character(len=:), allocatable :: chosen_text
    real(real64) :: chosen_prob = 0.0_real64
    real(real64) :: entropy_bits = 0.0_real64
    integer :: n_choices = 0
    real(real64), allocatable :: choice_probs(:)
  end type ft_choice_result_t

contains

  pure subroutine ft_json_fsm_init(fsm, max_chars)
    type(ft_json_fsm_t), intent(out) :: fsm
    integer, intent(in), optional :: max_chars

    fsm = ft_json_fsm_t()
    if (present(max_chars)) fsm%max_chars = max(16, max_chars)
  end subroutine ft_json_fsm_init

  pure logical function ft_json_fsm_is_done(fsm) result(done)
    type(ft_json_fsm_t), intent(in) :: fsm
    done = (fsm%state == JS_DONE)
  end function ft_json_fsm_is_done

  pure logical function is_ws(ch)
    character(len=1), intent(in) :: ch
    integer :: c
    c = iachar(ch)
    is_ws = (c == 32 .or. c == 9 .or. c == 10 .or. c == 13)
  end function is_ws

  !> Test whether piece keeps the text a prefix of one RFC 8259 object. The
  !> state is not changed; next_fsm holds the new one when ok is true. One
  !> space may come first, and only space may follow the closing brace.
  pure subroutine ft_json_fsm_can_accept(fsm, piece, ok, next_fsm)
    type(ft_json_fsm_t), intent(in) :: fsm
    character(len=*), intent(in) :: piece
    logical, intent(out) :: ok
    type(ft_json_fsm_t), intent(out) :: next_fsm
    integer :: i

    next_fsm = fsm
    ok = len(piece) > 0 .and. fsm%state /= JS_DONE
    if (ok) ok = len(piece) <= fsm%max_chars - fsm%chars_seen
    if (.not. ok) return
    do i = 1, len(piece)
      call json_byte(next_fsm, piece(i:i), ok)
      if (.not. ok) return
      next_fsm%chars_seen = next_fsm%chars_seen + 1
    end do
  end subroutine ft_json_fsm_can_accept

  pure subroutine json_byte(fsm, ch, ok)
    type(ft_json_fsm_t), intent(inout) :: fsm
    character(len=1), intent(in) :: ch
    logical, intent(out) :: ok
    character(len=5) :: word
    logical :: used

    ok = .true.
    if (fsm%state >= JS_MINUS) then
      call json_number_byte(fsm, ch, used, ok)
      if (used .or. .not. ok) return
      fsm%state = JS_AFTER
    end if
    select case (fsm%state)
    case (JS_STRING)
      if (fsm%need == 0 .and. ch == '"') then
        fsm%state = merge(JS_COLON, JS_AFTER, fsm%in_key)
      else if (fsm%need == 0 .and. ch == achar(92)) then
        fsm%state = JS_ESCAPE
      else
        call ft_utf8_next(ch, fsm%need, fsm%next_lo, fsm%next_hi, ok)
        if (iachar(ch) < 32) ok = .false.
      end if
      return
    case (JS_ESCAPE)
      if (ch == "u") then
        fsm%state = JS_HEX
        fsm%pos = 0
      else
        ok = index('"/bfnrt' // achar(92), ch) > 0
        fsm%state = JS_STRING
      end if
      return
    case (JS_HEX)
      ok = index("0123456789abcdefABCDEF", ch) > 0
      fsm%pos = fsm%pos + 1
      if (fsm%pos == 4) fsm%state = JS_STRING
      return
    case (JS_TRUE, JS_FALSE, JS_NULL)
      word = "true"
      if (fsm%state == JS_FALSE) word = "false"
      if (fsm%state == JS_NULL) word = "null"
      fsm%pos = fsm%pos + 1
      ok = word(fsm%pos:fsm%pos) == ch
      if (fsm%pos == len_trim(word)) fsm%state = JS_AFTER
      return
    end select

    if (is_ws(ch)) then
      ok = fsm%spaces < fsm%max_spaces
      fsm%spaces = fsm%spaces + 1
      if (fsm%state == JS_START) ok = ok .and. fsm%chars_seen == 0
      return
    end if
    fsm%spaces = 0
    select case (fsm%state)
    case (JS_START)
      ok = ch == "{"
      if (ok) call json_open(fsm, .true., ok)
    case (JS_FIRST_KEY, JS_KEY)
      if (ch == '"') then
        fsm%state = JS_STRING
        fsm%in_key = .true.
      else if (ch == "}" .and. fsm%state == JS_FIRST_KEY) then
        call json_close(fsm)
      else
        ok = .false.
      end if
    case (JS_COLON)
      ok = ch == ":"
      fsm%state = JS_VALUE
    case (JS_FIRST_ITEM, JS_VALUE)
      select case (ch)
      case ('"')
        fsm%state = JS_STRING
        fsm%in_key = .false.
      case ("{")
        call json_open(fsm, .true., ok)
      case ("[")
        call json_open(fsm, .false., ok)
      case ("]")
        ok = fsm%state == JS_FIRST_ITEM
        if (ok) call json_close(fsm)
      case ("t")
        fsm%state = JS_TRUE
        fsm%pos = 1
      case ("f")
        fsm%state = JS_FALSE
        fsm%pos = 1
      case ("n")
        fsm%state = JS_NULL
        fsm%pos = 1
      case ("-")
        fsm%state = JS_MINUS
      case ("0")
        fsm%state = JS_ZERO
      case ("1":"9")
        fsm%state = JS_WHOLE
      case default
        ok = .false.
      end select
    case (JS_AFTER)
      if (ch == ",") then
        fsm%state = merge(JS_KEY, JS_VALUE, btest(fsm%objects, 0))
      else if (ch == "}" .or. ch == "]") then
        ok = btest(fsm%objects, 0) .eqv. (ch == "}")
        if (ok) call json_close(fsm)
      else
        ok = .false.
      end if
    case default
      ok = .false.
    end select
  end subroutine json_byte

  !> used=.false. means the number ended before ch.
  pure subroutine json_number_byte(fsm, ch, used, ok)
    type(ft_json_fsm_t), intent(inout) :: fsm
    character(len=1), intent(in) :: ch
    logical, intent(out) :: used, ok
    logical :: digit, may_end

    digit = ch >= "0" .and. ch <= "9"
    used = .true.
    ok = .true.
    may_end = .false.
    select case (fsm%state)
    case (JS_MINUS)
      if (digit) then
        fsm%state = merge(JS_ZERO, JS_WHOLE, ch == "0")
        return
      end if
    case (JS_ZERO, JS_WHOLE)
      if (digit .and. fsm%state == JS_WHOLE) return
      if (ch == ".") then
        fsm%state = JS_POINT
        return
      end if
      may_end = .not. digit
    case (JS_POINT, JS_FRACTION)
      may_end = fsm%state == JS_FRACTION
      if (digit) then
        fsm%state = JS_FRACTION
        return
      end if
    case (JS_E)
      if (ch == "+" .or. ch == "-") then
        fsm%state = JS_E_SIGN
        return
      end if
      if (digit) fsm%state = JS_EXPONENT
      ok = digit
      return
    case default
      may_end = fsm%state == JS_EXPONENT
      if (digit) then
        fsm%state = JS_EXPONENT
        return
      end if
    end select
    if (may_end .and. fsm%state /= JS_EXPONENT .and. (ch == "e" .or. ch == "E")) then
      fsm%state = JS_E
      return
    end if
    used = .false.
    ok = may_end
  end subroutine json_number_byte

  !> objects is a stack of bits, one for each open bracket. The lowest bit is
  !> the innermost one and is set for an object.
  pure subroutine json_open(fsm, object, ok)
    type(ft_json_fsm_t), intent(inout) :: fsm
    logical, intent(in) :: object
    logical, intent(out) :: ok

    ok = fsm%depth < JSON_MAX_DEPTH
    fsm%depth = fsm%depth + 1
    fsm%objects = 2 * fsm%objects + merge(1, 0, object)
    fsm%state = merge(JS_FIRST_KEY, JS_FIRST_ITEM, object)
  end subroutine json_open

  pure subroutine json_close(fsm)
    type(ft_json_fsm_t), intent(inout) :: fsm

    fsm%depth = fsm%depth - 1
    fsm%objects = fsm%objects / 2
    fsm%state = merge(JS_DONE, JS_AFTER, fsm%depth == 0)
  end subroutine json_close

  pure subroutine ft_json_fsm_step(fsm, piece, ok)
    type(ft_json_fsm_t), intent(inout) :: fsm
    character(len=*), intent(in) :: piece
    logical, intent(out) :: ok
    type(ft_json_fsm_t) :: nxt

    call ft_json_fsm_can_accept(fsm, piece, ok, nxt)
    if (ok) fsm = nxt
  end subroutine ft_json_fsm_step

  !> Exact closed-set choice decoding via logit-level token prefix masking.
  !> Evaluates exact joint sequence log-probabilities for every choice in
  !> choices(1:n_choices) and selects the highest-probability valid choice
  !> (guaranteed 100% valid enum output with full probability & entropy metrics).
  !> When start_pos0 > 0, prompt_ids holds the suffix starting at that cached position.
  subroutine ft_generate_choices_constrained(model, kv, ws, prompt_ids, choices, &
                                             res, status, use_opt, use_par, deterministic, start_pos0)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    character(len=*), intent(in) :: choices(:)
    type(ft_choice_result_t), intent(out) :: res
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    integer, intent(in), optional :: start_pos0
    integer :: nc, c, n_p, p0, n_total, t, n_c, best_c, v_sz, kept, old_n_marked, ios
    logical :: has_old_mark
    integer(int32), allocatable :: c_ids(:)
    real(real32), allocatable :: base_logits(:)
    real(real64), allocatable :: logps(:)
    type(ft_recurrent_t), allocatable :: old_marked(:)
    real(real64) :: lp, max_lp, sum_e, ent, p
    real(real64), parameter :: INV_LN2 = 1.44269504088896340736_real64

    p0 = 0
    if (present(start_pos0)) p0 = start_pos0
    nc = size(choices)
    if (nc <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "choices list must not be empty")
      return
    end if
    if (.not. model%loaded .or. .not. ws%initialized) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "model and workspace must be initialized")
      return
    end if
    n_p = size(prompt_ids)
    if (n_p <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids must not be empty")
      return
    end if
    if (p0 < 0 .or. p0 > kv%n_used) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "start_pos0 is past the tokens in the KV cache")
      return
    end if
    if (int(p0, int64) + int(n_p, int64) > int(kv%n_ctx, int64)) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt length exceeds active context")
      return
    end if
    n_total = p0 + n_p
    v_sz = model%hp%n_vocab

    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic, &
                        start_pos0=p0)
    if (.not. ft_is_ok(status)) return

    allocate (base_logits(v_sz), logps(nc), stat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "cannot allocate choice scoring buffers")
      return
    end if
    base_logits = ws%logits(1:v_sz)

    has_old_mark = .false.
    old_n_marked = -1
    if (allocated(kv%recurrent) .and. kv%n_marked > 0 .and. kv%n_marked < n_total) then
      call copy_recurrent_state(kv%marked, old_marked, ios)
      if (ios /= 0) then
        deallocate (base_logits, logps)
        status = ft_status_err(FT_ERR_LIMIT, "cannot save recurrent mark for choice scoring")
        return
      end if
      old_n_marked = kv%n_marked
      has_old_mark = .true.
    end if
    call ft_kv_cache_mark(kv)

    do c = 1, nc
      call ft_tokenizer_encode(model%tok, trim(choices(c)), .false., .false., c_ids, status)
      if (.not. ft_is_ok(status)) then
        deallocate (base_logits, logps)
        if (allocated(c_ids)) deallocate (c_ids)
        call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
        status = ft_status_err(FT_ERR_FORMAT, "cannot tokenize choice: " // trim(choices(c)))
        return
      end if
      if (.not. allocated(c_ids)) then
        deallocate (base_logits, logps)
        call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
        status = ft_status_err(FT_ERR_FORMAT, "empty choice tokenization: " // trim(choices(c)))
        return
      end if
      if (size(c_ids) == 0) then
        deallocate (base_logits, logps, c_ids)
        call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
        status = ft_status_err(FT_ERR_FORMAT, "empty choice tokenization: " // trim(choices(c)))
        return
      end if
      if (any(c_ids < 0_int32) .or. any(int(c_ids) >= v_sz)) then
        deallocate (base_logits, logps, c_ids)
        call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
        status = ft_status_err(FT_ERR_FORMAT, "choice token out of vocabulary range: " // trim(choices(c)))
        return
      end if
      n_c = size(c_ids)
      if (int(n_total, int64) + int(n_c, int64) > int(kv%n_ctx, int64)) then
        deallocate (base_logits, logps, c_ids)
        call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
        status = ft_status_err(FT_ERR_LIMIT, "prompt + choice exceeds active context")
        return
      end if

      ! Score first choice token from cached prompt logits
      lp = log_softmax_at(base_logits, v_sz, c_ids(1))
      call ft_kv_cache_rewind(kv, n_total, kept)
      if (kept /= n_total) then
        deallocate (base_logits, logps, c_ids)
        call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
        status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache could not rewind to prompt end")
        return
      end if

      ! Score remaining choice tokens (if multi-token choice) via exact teacher forcing
      do t = 1, n_c - 1
        call ft_forward_token_ref(model, kv, ws, c_ids(t), n_total + t - 1, status, &
                                  use_opt=use_opt, use_par=use_par, deterministic=deterministic)
        if (.not. ft_is_ok(status)) then
          deallocate (base_logits, logps, c_ids)
          call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
          return
        end if
        lp = lp + log_softmax_at(ws%logits, v_sz, c_ids(t + 1))
      end do
      logps(c) = lp
      deallocate (c_ids)
    end do

    call restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)

    max_lp = logps(1)
    best_c = 1
    do c = 2, nc
      if (logps(c) > max_lp) then
        max_lp = logps(c)
        best_c = c
      end if
    end do

    sum_e = 0.0_real64
    do c = 1, nc
      sum_e = sum_e + exp(logps(c) - max_lp)
    end do

    res%n_choices = nc
    res%chosen_idx = best_c
    res%chosen_text = trim(choices(best_c))
    allocate (res%choice_probs(nc))
    ent = 0.0_real64
    do c = 1, nc
      p = exp(logps(c) - max_lp) / sum_e
      res%choice_probs(c) = p
      if (p > 1.0e-30_real64) ent = ent - p * (log(p) * INV_LN2)
    end do
    res%chosen_prob = res%choice_probs(best_c)
    res%entropy_bits = ent

    deallocate (base_logits, logps)
    status = ft_status_ok()
  end subroutine ft_generate_choices_constrained

  subroutine copy_recurrent_state(src, dst, ios)
    type(ft_recurrent_t), intent(in) :: src(:)
    type(ft_recurrent_t), allocatable, intent(out) :: dst(:)
    integer, intent(out) :: ios
    integer :: l, n

    n = size(src)
    allocate (dst(n), stat=ios)
    if (ios /= 0) return
    do l = 1, n
      allocate (dst(l)%s(size(src(l)%s, 1), size(src(l)%s, 2), size(src(l)%s, 3)), &
                dst(l)%hist(size(src(l)%hist, 1), size(src(l)%hist, 2)), stat=ios)
      if (ios /= 0) then
        deallocate (dst)
        return
      end if
      dst(l)%s = src(l)%s
      dst(l)%hist = src(l)%hist
    end do
  end subroutine copy_recurrent_state

  subroutine restore_choices_kv(kv, n_total, has_old_mark, old_n_marked, old_marked)
    type(ft_kv_cache_t), intent(inout) :: kv
    integer, intent(in) :: n_total, old_n_marked
    logical, intent(in) :: has_old_mark
    type(ft_recurrent_t), allocatable, intent(inout) :: old_marked(:)
    integer :: kept, l

    call ft_kv_cache_rewind(kv, n_total, kept)
    if (has_old_mark .and. allocated(old_marked) .and. allocated(kv%marked)) then
      do l = 1, min(size(old_marked), size(kv%marked))
        kv%marked(l)%s = old_marked(l)%s
        kv%marked(l)%hist = old_marked(l)%hist
      end do
      kv%n_marked = old_n_marked
    end if
    if (allocated(old_marked)) deallocate (old_marked)
  end subroutine restore_choices_kv

  pure real(real64) function log_softmax_at(logits, n, tid0) result(lp)
    real(real32), contiguous, intent(in) :: logits(:)
    integer, intent(in) :: n
    integer(int32), intent(in) :: tid0
    integer :: i
    real(real64) :: m, s

    m = real(logits(1), real64)
    do i = 2, n
      if (real(logits(i), real64) > m) m = real(logits(i), real64)
    end do
    s = 0.0_real64
    do i = 1, n
      s = s + exp(real(logits(i), real64) - m)
    end do
    lp = real(logits(int(tid0) + 1), real64) - (m + log(s))
  end function log_softmax_at

  pure subroutine ft_nml_fsm_init(fsm, max_chars)
    type(ft_nml_fsm_t), intent(out) :: fsm
    integer, intent(in), optional :: max_chars

    fsm%state = NM_EXPECT_AMP
    fsm%group_len = 0
    fsm%spaces = 0
    fsm%chars_seen = 0
    fsm%max_chars = 4096
    if (present(max_chars)) fsm%max_chars = max(32, max_chars)
  end subroutine ft_nml_fsm_init

  pure logical function ft_nml_fsm_is_done(fsm) result(done)
    type(ft_nml_fsm_t), intent(in) :: fsm
    done = (fsm%state == NM_DONE)
  end function ft_nml_fsm_is_done

  pure logical function is_nml_alpha(ch) result(ok)
    character(len=1), intent(in) :: ch
    ok = ((ch >= 'a' .and. ch <= 'z') .or. (ch >= 'A' .and. ch <= 'Z'))
  end function is_nml_alpha

  pure logical function is_nml_ident(ch) result(ok)
    character(len=1), intent(in) :: ch
    ok = (is_nml_alpha(ch) .or. (ch >= '0' .and. ch <= '9') .or. ch == '_')
  end function is_nml_ident

  pure subroutine ft_nml_fsm_can_accept(fsm, piece, ok, next_fsm)
    type(ft_nml_fsm_t), intent(in) :: fsm
    character(len=*), intent(in) :: piece
    logical, intent(out) :: ok
    type(ft_nml_fsm_t), intent(out) :: next_fsm
    integer :: i, n, ic
    character(len=1) :: ch

    next_fsm = fsm
    ok = .false.
    n = len(piece)
    if (n == 0) return
    if (n > fsm%max_chars - fsm%chars_seen) return

    do i = 1, n
      ch = piece(i:i)
      ic = iachar(ch)
      next_fsm%chars_seen = next_fsm%chars_seen + 1
      if (next_fsm%state /= NM_IN_SQUOTE .and. next_fsm%state /= NM_IN_DQUOTE) then
        next_fsm%spaces = merge(next_fsm%spaces + 1, 0, is_ws(ch))
        if (next_fsm%spaces > NM_MAX_SPACES) return
      end if

      select case (next_fsm%state)
      case (NM_EXPECT_AMP)
        if (is_ws(ch)) then
          if (next_fsm%chars_seen > 1) return
          cycle
        else if (ch == '&') then
          next_fsm%state = NM_GROUP_NAME
          next_fsm%group_len = 0
        else
          return
        end if

      case (NM_GROUP_NAME)
        if (next_fsm%group_len == 0) then
          if (is_nml_alpha(ch)) then
            next_fsm%group_len = 1
          else
            return
          end if
        else if (is_nml_ident(ch)) then
          next_fsm%group_len = next_fsm%group_len + 1
          if (next_fsm%group_len > 63) return
        else if (is_ws(ch)) then
          next_fsm%state = NM_NAME
          next_fsm%group_len = 0
        else if (ch == '/') then
          next_fsm%state = NM_DONE
        else
          return
        end if

      ! The first thing in a group is a name and an equals sign, or its end.
      case (NM_NAME)
        if (next_fsm%group_len == 0) then
          if (is_nml_alpha(ch)) then
            next_fsm%group_len = 1
          else if (ch == '/') then
            next_fsm%state = NM_DONE
          else if (.not. is_ws(ch)) then
            return
          end if
        else if (ch == '=') then
          next_fsm%state = NM_BODY
        else if (is_ws(ch)) then
          next_fsm%state = NM_EQUALS
        else if (is_nml_ident(ch)) then
          next_fsm%group_len = next_fsm%group_len + 1
          if (next_fsm%group_len > 63) return
        else if (scan(ch, "()%,:") == 0) then
          return
        end if

      case (NM_EQUALS)
        if (ch == '=') then
          next_fsm%state = NM_BODY
        else if (.not. is_ws(ch)) then
          return
        end if

      case (NM_BODY)
        if (ch == '/') then
          next_fsm%state = NM_DONE
        else if (ch == "'") then
          next_fsm%state = NM_IN_SQUOTE
        else if (ch == '"') then
          next_fsm%state = NM_IN_DQUOTE
        else if (is_ws(ch) .or. is_nml_ident(ch) .or. ch == '=' .or. ch == ',' .or. &
                 ch == '.' .or. ch == '+' .or. ch == '-' .or. ch == '(' .or. ch == ')' .or. &
                 ch == ':') then
          cycle
        else
          return
        end if

      case (NM_IN_SQUOTE)
        if (ic < 32) return
        if (ch == "'") next_fsm%state = NM_BODY

      case (NM_IN_DQUOTE)
        if (ic < 32) return
        if (ch == '"') next_fsm%state = NM_BODY

      case (NM_DONE)
        if (.not. is_ws(ch)) return
      end select
    end do
    ok = .true.
  end subroutine ft_nml_fsm_can_accept

  pure subroutine ft_nml_fsm_step(fsm, piece, ok)
    type(ft_nml_fsm_t), intent(inout) :: fsm
    character(len=*), intent(in) :: piece
    logical, intent(out) :: ok
    type(ft_nml_fsm_t) :: nxt

    call ft_nml_fsm_can_accept(fsm, piece, ok, nxt)
    if (ok) fsm = nxt
  end subroutine ft_nml_fsm_step

  !> Generate one complete RFC 8259 object of any shape.
  subroutine ft_generate_json_constrained(model, kv, ws, prompt_ids, max_new_tokens, &
                                          sampler, rng, gen_ids, out_json, status, &
                                          use_opt, use_par, deterministic, gen_stats, start_pos0)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens
    type(ft_sampler_params_t), intent(in) :: sampler
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    character(len=:), allocatable, intent(out) :: out_json
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    type(ft_gen_stats_t), intent(out), optional :: gen_stats
    integer, intent(in), optional :: start_pos0
    type(ft_schema_t) :: unused
    type(rule_t) :: rule

    rule%kind = RULE_JSON
    call ft_json_fsm_init(rule%json, max_chars=huge(1))
    ! Room for a line break and deep indentation, but not for endless blanks.
    rule%json%max_spaces = 40
    call generate_masked(model, kv, ws, prompt_ids, max_new_tokens, sampler, rng, rule, unused, &
                         gen_ids, out_json, status, use_opt, use_par, deterministic, gen_stats, start_pos0)
  end subroutine ft_generate_json_constrained

  !> Generate text shaped like &group name = ... /. Quotes, the group name, the
  !> first name and the characters outside quotes are checked, but not that every
  !> later name has a value.
  !> Use a schema when a program reads the result.
  subroutine ft_generate_namelist_constrained(model, kv, ws, prompt_ids, max_new_tokens, &
                                              sampler, rng, gen_ids, out_nml, status, &
                                              use_opt, use_par, deterministic, gen_stats, start_pos0)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens
    type(ft_sampler_params_t), intent(in) :: sampler
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    character(len=:), allocatable, intent(out) :: out_nml
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    type(ft_gen_stats_t), intent(out), optional :: gen_stats
    integer, intent(in), optional :: start_pos0
    type(ft_schema_t) :: unused
    type(rule_t) :: rule

    rule%kind = RULE_NAMELIST
    call ft_nml_fsm_init(rule%nml, max_chars=huge(1))
    call generate_masked(model, kv, ws, prompt_ids, max_new_tokens, sampler, rng, rule, unused, &
                         gen_ids, out_nml, status, use_opt, use_par, deterministic, gen_stats, start_pos0)
  end subroutine ft_generate_namelist_constrained

  !> Generate every field of a compiled schema, in its order and of its type.
  subroutine ft_generate_schema_constrained(model, kv, ws, prompt_ids, max_new_tokens, &
                                            sampler, rng, schema, gen_ids, out_text, status, &
                                            use_opt, use_par, deterministic, gen_stats, start_pos0)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens
    type(ft_sampler_params_t), intent(in) :: sampler
    type(ft_rng_t), intent(inout) :: rng
    type(ft_schema_t), intent(in) :: schema
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    character(len=:), allocatable, intent(out) :: out_text
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    type(ft_gen_stats_t), intent(out), optional :: gen_stats
    integer, intent(in), optional :: start_pos0
    type(rule_t) :: rule

    rule%kind = RULE_SCHEMA
    call generate_masked(model, kv, ws, prompt_ids, max_new_tokens, sampler, rng, rule, schema, &
                         gen_ids, out_text, status, use_opt, use_par, deterministic, gen_stats, start_pos0)
  end subroutine ft_generate_schema_constrained

  !> Shared loop. On FT_ERR_LIMIT the partial tokens and text are returned.
  subroutine generate_masked(model, kv, ws, prompt_ids, max_new_tokens, sampler, rng, rule, &
                             schema, gen_ids, text, status, use_opt, use_par, deterministic, &
                             gen_stats, start_pos0)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new_tokens
    type(ft_sampler_params_t), intent(in) :: sampler
    type(ft_rng_t), intent(inout) :: rng
    type(rule_t), intent(inout) :: rule
    type(ft_schema_t), intent(in) :: schema
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    character(len=:), allocatable, intent(out) :: text
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    type(ft_gen_stats_t), intent(out), optional :: gen_stats
    integer, intent(in), optional :: start_pos0
    type(rule_t) :: next
    integer(int32), allocatable :: buf(:)
    real(real32), allocatable :: masked(:)
    integer(int32) :: id
    integer(int64) :: start, t0, t1, t2, rate
    integer :: n_p, p0, n_vocab, step, produced, allowed, ios
    logical :: ok, done

    text = ""
    p0 = 0
    if (present(start_pos0)) p0 = start_pos0
    if (.not. model%loaded .or. .not. ws%initialized) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "model and workspace must be initialized")
      return
    end if
    n_p = size(prompt_ids)
    n_vocab = model%hp%n_vocab
    if (n_p <= 0 .or. max_new_tokens <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids and max_new_tokens must be positive")
      return
    end if
    if (p0 < 0 .or. p0 > kv%n_used) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "start_pos0 is past the tokens in the KV cache")
      return
    end if
    if (int(p0, int64) + int(n_p, int64) + int(max_new_tokens, int64) > int(kv%n_ctx, int64)) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt_len + max_new_tokens exceeds active context")
      return
    end if
    allocate (buf(max_new_tokens), masked(n_vocab), stat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "cannot allocate constrained output buffers")
      return
    end if
    call system_clock(start, rate)
    if (.not. allocated(ws%token_table)) then
      allocate (ws%token_table, stat=ios)
      if (ios /= 0) then
        status = ft_status_err(FT_ERR_LIMIT, "cannot allocate the token byte table")
        return
      end if
    end if
    call ensure_table(model%tok, n_vocab, ws%token_table, status)
    if (.not. ft_is_ok(status)) return

    call system_clock(t0)
    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic, &
                        start_pos0=p0)
    if (.not. ft_is_ok(status)) return
    call system_clock(t1)

    produced = 0
    done = .false.
    do step = 1, max_new_tokens
      call mask_logits(rule, schema, ws%token_table, ws%logits(1:n_vocab), masked, allowed)
      if (allowed == 0) then
        status = ft_status_err(FT_ERR_FORMAT, "no token in the vocabulary can continue the constrained output")
        exit
      end if
      call ft_sample_next_token(masked, n_vocab, sampler, rng, id, status)
      if (.not. ft_is_ok(status)) exit
      associate (bytes => ws%token_table%pool(ws%token_table%first(id + 1):ws%token_table%first(id + 2) - 1))
        call try_bytes(rule, schema, bytes, ok, next)
        if (ok) text = text // bytes
      end associate
      if (.not. ok) then
        status = ft_status_err(FT_ERR_FORMAT, "sampler chose a token that the constraint rules out")
        exit
      end if
      rule = next
      produced = produced + 1
      buf(produced) = id
      done = rule_done(rule, schema)
      if (done .or. step == max_new_tokens) exit
      call ft_forward_token_ref(model, kv, ws, id, p0 + n_p + step - 1, status, &
                                use_opt=use_opt, use_par=use_par, deterministic=deterministic)
      if (.not. ft_is_ok(status)) exit
    end do
    call system_clock(t2)

    gen_ids = buf(1:produced)
    if (ft_is_ok(status) .and. .not. done) then
      status = ft_status_err(FT_ERR_LIMIT, "constrained output reached the token limit before it was complete")
    end if
    if (.not. present(gen_stats)) return
    gen_stats = ft_gen_stats_t()
    gen_stats%n_prompt = n_p
    gen_stats%n_cached = p0
    gen_stats%n_generated = produced
    if (rate <= 0_int64) return
    gen_stats%prefill_secs = real(max(0_int64, t1 - t0), real64) / real(rate, real64)
    gen_stats%ttft_secs = real(max(0_int64, t1 - start), real64) / real(rate, real64)
    gen_stats%decode_secs = real(max(0_int64, t2 - t1), real64) / real(rate, real64)
    if (gen_stats%prefill_secs > 0.0_real64) gen_stats%prefill_tok_s = real(n_p, real64) / gen_stats%prefill_secs
    if (gen_stats%decode_secs > 0.0_real64) gen_stats%decode_tok_s = real(produced, real64) / gen_stats%decode_secs
  end subroutine generate_masked

  !> Copy the logits of tokens that can come next and rule out the others.
  subroutine mask_logits(rule, schema, table, logits, masked, allowed)
    type(rule_t), intent(in) :: rule
    type(ft_schema_t), intent(in) :: schema
    type(ft_token_table_t), intent(in) :: table
    real(real32), contiguous, intent(in) :: logits(:)
    real(real32), contiguous, intent(out) :: masked(:)
    integer, intent(out) :: allowed
    type(rule_t) :: next
    logical :: starts(0:255), ok
    integer :: b, t, p, n

    ! Most tokens fail on their first byte, so test each byte only once.
    do b = 0, 255
      call try_bytes(rule, schema, char(b), starts(b), next)
    end do
    allowed = 0
    do t = 1, size(logits)
      masked(t) = -huge(1.0_real32)
      p = table%first(t)
      n = table%first(t + 1) - p
      if (n == 0) cycle
      if (.not. starts(ichar(table%pool(p:p)))) cycle
      if (.not. ieee_is_finite(logits(t))) cycle
      if (n > 1) then
        call try_bytes(rule, schema, table%pool(p:p + n - 1), ok, next)
        if (.not. ok) cycle
      end if
      masked(t) = logits(t)
      allowed = allowed + 1
    end do
  end subroutine mask_logits

  pure subroutine try_bytes(rule, schema, bytes, ok, next)
    type(rule_t), intent(in) :: rule
    type(ft_schema_t), intent(in) :: schema
    character(len=*), intent(in) :: bytes
    logical, intent(out) :: ok
    type(rule_t), intent(inout) :: next

    next%kind = rule%kind
    select case (rule%kind)
    case (RULE_JSON)
      call ft_json_fsm_can_accept(rule%json, bytes, ok, next%json)
    case (RULE_NAMELIST)
      call ft_nml_fsm_can_accept(rule%nml, bytes, ok, next%nml)
    case default
      next%schema = rule%schema
      call ft_schema_step(schema, next%schema, bytes, ok)
    end select
  end subroutine try_bytes

  pure logical function rule_done(rule, schema) result(done)
    type(rule_t), intent(in) :: rule
    type(ft_schema_t), intent(in) :: schema

    select case (rule%kind)
    case (RULE_JSON)
      done = ft_json_fsm_is_done(rule%json)
    case (RULE_NAMELIST)
      done = ft_nml_fsm_is_done(rule%nml)
    case default
      done = ft_schema_is_done(schema, rule%schema)
    end select
  end function rule_done

  subroutine ensure_table(tok, n_vocab, table, status)
    type(ft_tokenizer_t), intent(in) :: tok
    integer, intent(in) :: n_vocab
    type(ft_token_table_t), intent(inout) :: table
    type(ft_status_t), intent(out) :: status
    integer :: prev_builds

    if (allocated(table%first) .and. allocated(table%pool)) then
      if (table%n_vocab == n_vocab .and. table%vocab_size == tok%vocab_size .and. &
          size(table%first) == n_vocab + 1 .and. &
          all(table%vocab_hash == tok%vocab_hash) .and. any(tok%vocab_hash /= 0_int64)) then
        status = ft_status_ok()
        return
      end if
    end if
    prev_builds = table%builds
    call build_table(tok, n_vocab, table, status)
    if (ft_is_ok(status)) then
      table%n_vocab = n_vocab
      table%vocab_size = tok%vocab_size
      table%vocab_hash = tok%vocab_hash
      table%builds = prev_builds + 1
    else
      if (allocated(table%first)) deallocate (table%first)
      if (allocated(table%pool)) deallocate (table%pool)
      table%n_vocab = 0
      table%vocab_size = 0_int32
      table%vocab_hash = 0_int64
      table%builds = prev_builds
    end if
  end subroutine ensure_table

  subroutine build_table(tok, n_vocab, table, status)
    type(ft_tokenizer_t), intent(in) :: tok
    integer, intent(in) :: n_vocab
    type(ft_token_table_t), intent(out) :: table
    type(ft_status_t), intent(out) :: status
    character(len=:), allocatable :: bytes
    integer(int32) :: id
    integer :: t, n, ios

    ! No decoded token is longer than its stored text, apart from one-byte tokens.
    n = n_vocab
    if (allocated(tok%pool)) n = n + len(tok%pool)
    allocate (table%first(n_vocab + 1), stat=ios)
    if (ios == 0) allocate (character(len=n) :: table%pool, stat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "cannot allocate the token byte table")
      return
    end if
    n = 0
    do t = 1, n_vocab
      table%first(t) = n + 1
      if (t > int(tok%vocab_size)) cycle
      id = int(t - 1, int32)
      select case (tok%token_types(t))
      case (FT_TOK_CONTROL, FT_TOK_UNKNOWN, FT_TOK_UNUSED)
        cycle
      end select
      if (ft_tokenizer_is_eog(tok, id)) cycle
      call ft_tokenizer_token_bytes(tok, id, bytes, status)
      if (.not. ft_is_ok(status)) return
      table%pool(n + 1:n + len(bytes)) = bytes
      n = n + len(bytes)
    end do
    table%first(n_vocab + 1) = n + 1
    status = ft_status_ok()
  end subroutine build_table

end module ft_constrained
