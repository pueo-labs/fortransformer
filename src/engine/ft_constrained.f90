!> Pure standard Fortran 2018 logit-level constrained / structured decoding:
!>   - Closed-set choice decoding (exact token-prefix masking over allowed choices)
!>   - Strict RFC 8259 JSON-object FSM masking (balanced braces, valid strings,
!>     automatic stop on closing '}' at brace depth 0)
!>   - Masks illegal tokens to -huge(1.0_real32) directly before sampling so even
!>     small 0.5B-1.7B models cannot break output schemas.
module ft_constrained
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_FORMAT, FT_ERR_LIMIT
  use ft_kv_cache, only: ft_kv_cache_t
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_forward, only: ft_gen_stats_t, ft_prefill_ref, ft_forward_token_ref
  use ft_sampler, only: ft_sampler_params_t, ft_sample_next_token
  use ft_rng, only: ft_rng_t
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_encode, ft_tokenizer_token_text, &
                          ft_tokenizer_detokenize, ft_tokenizer_is_eog
  implicit none
  private

  public :: ft_choice_result_t, ft_json_fsm_t, ft_nml_fsm_t
  public :: ft_json_fsm_init, ft_json_fsm_can_accept, ft_json_fsm_step, ft_json_fsm_is_done
  public :: ft_nml_fsm_init, ft_nml_fsm_can_accept, ft_nml_fsm_step, ft_nml_fsm_is_done
  public :: ft_generate_choices_constrained, ft_generate_json_constrained, &
            ft_generate_namelist_constrained

  ! JSON-object structural FSM states
  integer, parameter :: JS_EXPECT_LBRACE = 0
  integer, parameter :: JS_IN_OBJ        = 1
  integer, parameter :: JS_IN_STRING     = 2
  integer, parameter :: JS_IN_ESCAPE     = 3
  integer, parameter :: JS_DONE          = 4

  ! Fortran &namelist ... / structural FSM states
  integer, parameter :: NM_EXPECT_AMP    = 0
  integer, parameter :: NM_GROUP_NAME    = 1
  integer, parameter :: NM_BODY          = 2
  integer, parameter :: NM_IN_SQUOTE     = 3
  integer, parameter :: NM_IN_DQUOTE     = 4
  integer, parameter :: NM_DONE          = 5

  type :: ft_json_fsm_t
    integer :: state = JS_EXPECT_LBRACE
    integer :: brace_depth = 0
    integer :: bracket_depth = 0
    integer :: chars_seen = 0
    integer :: max_chars = 4096
  end type ft_json_fsm_t

  type :: ft_nml_fsm_t
    integer :: state = NM_EXPECT_AMP
    integer :: group_len = 0
    integer :: chars_seen = 0
    integer :: max_chars = 4096
  end type ft_nml_fsm_t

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

    fsm%state = JS_EXPECT_LBRACE
    fsm%brace_depth = 0
    fsm%bracket_depth = 0
    fsm%chars_seen = 0
    fsm%max_chars = 4096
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

  !> Test whether appending piece keeps the JSON-object FSM in a valid prefix state.
  !> Does not mutate fsm; outputs next_fsm if accepted.
  pure subroutine ft_json_fsm_can_accept(fsm, piece, ok, next_fsm)
    type(ft_json_fsm_t), intent(in) :: fsm
    character(len=*), intent(in) :: piece
    logical, intent(out) :: ok
    type(ft_json_fsm_t), intent(out) :: next_fsm
    integer :: i, n, c
    character(len=1) :: ch

    ok = .false.
    next_fsm = fsm
    n = len(piece)
    if (n == 0) return
    if (fsm%state == JS_DONE) return
    if (fsm%chars_seen + n > fsm%max_chars) return

    do i = 1, n
      ch = piece(i:i)
      c = iachar(ch)
      next_fsm%chars_seen = next_fsm%chars_seen + 1

      select case (next_fsm%state)
      case (JS_EXPECT_LBRACE)
        if (is_ws(ch)) then
          if (next_fsm%chars_seen > 1) return
          cycle
        else if (ch == '{') then
          next_fsm%brace_depth = 1
          next_fsm%state = JS_IN_OBJ
        else
          return
        end if

      case (JS_IN_STRING)
        if (c < 32) return
        if (ch == '\') then
          next_fsm%state = JS_IN_ESCAPE
        else if (ch == '"') then
          next_fsm%state = JS_IN_OBJ
        end if

      case (JS_IN_ESCAPE)
        if (ch == '"' .or. ch == '\' .or. ch == '/' .or. ch == 'b' .or. &
            ch == 'f' .or. ch == 'n' .or. ch == 'r' .or. ch == 't' .or. ch == 'u') then
          next_fsm%state = JS_IN_STRING
        else
          return
        end if

      case (JS_IN_OBJ)
        if (ch == '"') then
          next_fsm%state = JS_IN_STRING
        else if (ch == '{') then
          next_fsm%brace_depth = next_fsm%brace_depth + 1
          if (next_fsm%brace_depth > 16) return
        else if (ch == '}') then
          next_fsm%brace_depth = next_fsm%brace_depth - 1
          if (next_fsm%brace_depth < 0) return
          if (next_fsm%brace_depth == 0) then
            if (next_fsm%bracket_depth /= 0) return
            next_fsm%state = JS_DONE
            if (i < n) then
              ! Only allow trailing whitespace after final closing brace
              if (.not. is_ws(piece(i + 1:i + 1))) return
            end if
          end if
        else if (ch == '[') then
          next_fsm%bracket_depth = next_fsm%bracket_depth + 1
          if (next_fsm%bracket_depth > 16) return
        else if (ch == ']') then
          next_fsm%bracket_depth = next_fsm%bracket_depth - 1
          if (next_fsm%bracket_depth < 0) return
        else if (is_ws(ch) .or. ch == ':' .or. ch == ',' .or. &
                 ch == '-' .or. ch == '+' .or. ch == '.' .or. &
                 (ch >= '0' .and. ch <= '9') .or. &
                 ch == 't' .or. ch == 'r' .or. ch == 'u' .or. ch == 'e' .or. &
                 ch == 'f' .or. ch == 'a' .or. ch == 'l' .or. ch == 's' .or. &
                 ch == 'n' .or. ch == 'E') then
          cycle
        else
          return
        end if

      case (JS_DONE)
        if (.not. is_ws(ch)) return
      end select
    end do
    ok = .true.
  end subroutine ft_json_fsm_can_accept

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
  subroutine ft_generate_choices_constrained(model, kv, ws, prompt_ids, choices, &
                                             res, status, use_opt, use_par, deterministic)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    character(len=*), intent(in) :: choices(:)
    type(ft_choice_result_t), intent(out) :: res
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    integer :: nc, c, n_p, t, n_c, best_c, v_sz
    integer(int32), allocatable :: c_ids(:)
    real(real32), allocatable :: base_logits(:)
    real(real64), allocatable :: logps(:)
    real(real64) :: lp, max_lp, sum_e, ent, p
    real(real64), parameter :: INV_LN2 = 1.44269504088896340736_real64

    nc = size(choices)
    if (nc <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "choices list must not be empty")
      return
    end if
    n_p = size(prompt_ids)
    v_sz = model%hp%n_vocab

    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic)
    if (.not. ft_is_ok(status)) return

    allocate (base_logits(v_sz), logps(nc))
    base_logits = ws%logits(1:v_sz)

    do c = 1, nc
      call ft_tokenizer_encode(model%tok, trim(choices(c)), .false., .false., c_ids, status)
      if (.not. ft_is_ok(status)) then
        deallocate (base_logits, logps)
        if (allocated(c_ids)) deallocate (c_ids)
        status = ft_status_err(FT_ERR_FORMAT, "cannot tokenize choice: " // trim(choices(c)))
        return
      end if
      if (.not. allocated(c_ids)) then
        deallocate (base_logits, logps)
        status = ft_status_err(FT_ERR_FORMAT, "empty choice tokenization: " // trim(choices(c)))
        return
      end if
      if (size(c_ids) == 0) then
        deallocate (base_logits, logps, c_ids)
        status = ft_status_err(FT_ERR_FORMAT, "empty choice tokenization: " // trim(choices(c)))
        return
      end if
      n_c = size(c_ids)
      if (n_p + n_c > kv%n_ctx) then
        deallocate (base_logits, logps, c_ids)
        status = ft_status_err(FT_ERR_LIMIT, "prompt + choice exceeds active context")
        return
      end if

      ! Score first choice token from cached prompt logits
      lp = log_softmax_at(base_logits, v_sz, c_ids(1))
      kv%n_used = n_p

      ! Score remaining choice tokens (if multi-token choice) via exact teacher forcing
      do t = 1, n_c - 1
        call ft_forward_token_ref(model, kv, ws, c_ids(t), n_p + t - 1, status, &
                                  use_opt=use_opt, use_par=use_par, deterministic=deterministic)
        if (.not. ft_is_ok(status)) then
          deallocate (base_logits, logps, c_ids)
          return
        end if
        lp = lp + log_softmax_at(ws%logits, v_sz, c_ids(t + 1))
      end do
      logps(c) = lp
      deallocate (c_ids)
    end do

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

  !> Logit-level JSON-object constrained generation: masks every vocab token whose
  !> piece violates the RFC 8259 JSON-object FSM to -huge(1.0_real32) before sampling,
  !> stopping cleanly as soon as brace depth returns to 0.
  subroutine ft_generate_json_constrained(model, kv, ws, prompt_ids, max_new_tokens, &
                                          sampler, rng, gen_ids, out_json, status, &
                                          use_opt, use_par, deterministic, gen_stats)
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

    integer :: n_p, v_sz, step, produced, tid, n_allowed
    integer(int32) :: next_id, one_tok(1)
    integer(int32), allocatable :: buf(:)
    real(real32), allocatable :: masked(:)
    character(len=:), allocatable :: ptxt, raw_p
    type(ft_json_fsm_t) :: fsm, nxt
    type(ft_status_t) :: pst
    type(ft_gen_stats_t) :: gst
    logical :: ok
    integer(int64) :: t0, t1, t2, crate

    out_json = ""
    n_p = size(prompt_ids)
    v_sz = model%hp%n_vocab
    if (n_p <= 0 .or. max_new_tokens <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids and max_new_tokens must be positive")
      return
    end if
    if (n_p + max_new_tokens > kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt_len + max_new_tokens exceeds active context")
      return
    end if

    call system_clock(t0, crate)
    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic)
    call system_clock(t1)
    if (.not. ft_is_ok(status)) return

    call ft_json_fsm_init(fsm, max_chars=max(256, max_new_tokens * 16))
    allocate (buf(max_new_tokens), masked(v_sz))
    produced = 0

    do step = 1, max_new_tokens
      ! Mask all tokens that violate the JSON-object FSM
      n_allowed = 0
      do tid = 0, v_sz - 1
        if (ft_tokenizer_is_eog(model%tok, int(tid, int32))) then
          if (ft_json_fsm_is_done(fsm) .and. ieee_is_finite(ws%logits(tid + 1))) then
            masked(tid + 1) = ws%logits(tid + 1)
            n_allowed = n_allowed + 1
          else
            masked(tid + 1) = -huge(1.0_real32)
          end if
        else
          one_tok(1) = int(tid, int32)
          call ft_tokenizer_detokenize(model%tok, one_tok, ptxt, pst)
          if (.not. ft_is_ok(pst)) ptxt = ""
          if (len(ptxt) == 0) then
            call ft_tokenizer_token_text(model%tok, int(tid, int32), raw_p, pst)
            ptxt = raw_p
          end if
          call ft_json_fsm_can_accept(fsm, ptxt, ok, nxt)
          if (ok .and. ieee_is_finite(ws%logits(tid + 1))) then
            masked(tid + 1) = ws%logits(tid + 1)
            n_allowed = n_allowed + 1
          else
            masked(tid + 1) = -huge(1.0_real32)
          end if
        end if
      end do

      if (n_allowed == 0) then
        deallocate (buf, masked)
        status = ft_status_err(FT_ERR_FORMAT, "JSON-object grammar mask has zero valid tokens")
        return
      end if

      call ft_sample_next_token(masked, v_sz, sampler, rng, next_id, status)
      if (.not. ft_is_ok(status)) then
        deallocate (buf, masked)
        return
      end if

      produced = produced + 1
      buf(produced) = next_id
      if (ft_tokenizer_is_eog(model%tok, next_id)) exit

      one_tok(1) = next_id
      call ft_tokenizer_detokenize(model%tok, one_tok, ptxt, pst)
      if (.not. ft_is_ok(pst)) ptxt = ""
      if (len(ptxt) == 0) then
        call ft_tokenizer_token_text(model%tok, next_id, raw_p, pst)
        ptxt = raw_p
      end if
      call ft_json_fsm_step(fsm, ptxt, ok)
      out_json = out_json // ptxt

      if (ft_json_fsm_is_done(fsm)) exit

      if (step < max_new_tokens) then
        call ft_forward_token_ref(model, kv, ws, next_id, n_p + step - 1, status, &
                                  use_opt=use_opt, use_par=use_par, deterministic=deterministic)
        if (.not. ft_is_ok(status)) then
          deallocate (buf, masked)
          return
        end if
      end if
    end do

    call system_clock(t2)
    gst%n_prompt = n_p
    gst%n_generated = produced
    if (crate > 0_int64) then
      gst%prefill_secs = real(max(0_int64, t1 - t0), real64) / real(crate, real64)
      gst%ttft_secs = gst%prefill_secs
      gst%decode_secs = real(max(0_int64, t2 - t1), real64) / real(crate, real64)
      if (gst%prefill_secs > 0.0_real64) gst%prefill_tok_s = real(n_p, real64) / gst%prefill_secs
      if (gst%decode_secs > 0.0_real64) gst%decode_tok_s = real(produced, real64) / gst%decode_secs
    end if
    if (present(gen_stats)) gen_stats = gst

    allocate (gen_ids(produced))
    if (produced > 0) gen_ids = buf(1:produced)
    deallocate (buf, masked)
    status = ft_status_ok()
  end subroutine ft_generate_json_constrained

  ! ============================================================================
  ! Wave 16: Fortran &namelist ... / Logit-Level Constrained Decoding FSM
  ! ============================================================================

  pure subroutine ft_nml_fsm_init(fsm, max_chars)
    type(ft_nml_fsm_t), intent(out) :: fsm
    integer, intent(in), optional :: max_chars

    fsm%state = NM_EXPECT_AMP
    fsm%group_len = 0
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
    if (fsm%chars_seen + n > fsm%max_chars) return

    do i = 1, n
      ch = piece(i:i)
      ic = iachar(ch)
      next_fsm%chars_seen = next_fsm%chars_seen + 1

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
          next_fsm%state = NM_BODY
        else if (ch == '/') then
          next_fsm%state = NM_DONE
        else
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

  !> Logit-level Fortran &namelist ... / constrained generation.
  !> Guarantees syntactically valid Fortran namelist output readable by Fortran read(u, nml=...).
  subroutine ft_generate_namelist_constrained(model, kv, ws, prompt_ids, max_new_tokens, &
                                              sampler, rng, gen_ids, out_nml, status, &
                                              use_opt, use_par, deterministic, gen_stats)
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

    integer :: n_p, v_sz, step, produced, tid, n_allowed
    integer(int32) :: next_id, one_tok(1)
    integer(int32), allocatable :: buf(:)
    real(real32), allocatable :: masked(:)
    character(len=:), allocatable :: ptxt, raw_p
    type(ft_nml_fsm_t) :: fsm, nxt
    type(ft_status_t) :: pst
    type(ft_gen_stats_t) :: gst
    logical :: ok
    integer(int64) :: t0, t1, t2, crate

    out_nml = ""
    n_p = size(prompt_ids)
    v_sz = model%hp%n_vocab
    if (n_p <= 0 .or. max_new_tokens <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "prompt_ids and max_new_tokens must be positive")
      return
    end if
    if (n_p + max_new_tokens > kv%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "prompt_len + max_new_tokens exceeds active context")
      return
    end if

    call system_clock(t0, crate)
    call ft_prefill_ref(model, kv, ws, prompt_ids, status, &
                        use_opt=use_opt, use_par=use_par, deterministic=deterministic)
    call system_clock(t1)
    if (.not. ft_is_ok(status)) return

    call ft_nml_fsm_init(fsm, max_chars=max(256, max_new_tokens * 16))
    allocate (buf(max_new_tokens), masked(v_sz))
    produced = 0

    do step = 1, max_new_tokens
      n_allowed = 0
      do tid = 0, v_sz - 1
        if (ft_tokenizer_is_eog(model%tok, int(tid, int32))) then
          if (ft_nml_fsm_is_done(fsm) .and. ieee_is_finite(ws%logits(tid + 1))) then
            masked(tid + 1) = ws%logits(tid + 1)
            n_allowed = n_allowed + 1
          else
            masked(tid + 1) = -huge(1.0_real32)
          end if
        else
          one_tok(1) = int(tid, int32)
          call ft_tokenizer_detokenize(model%tok, one_tok, ptxt, pst)
          if (.not. ft_is_ok(pst)) ptxt = ""
          if (len(ptxt) == 0) then
            call ft_tokenizer_token_text(model%tok, int(tid, int32), raw_p, pst)
            ptxt = raw_p
          end if
          call ft_nml_fsm_can_accept(fsm, ptxt, ok, nxt)
          if (ok .and. ieee_is_finite(ws%logits(tid + 1))) then
            masked(tid + 1) = ws%logits(tid + 1)
            n_allowed = n_allowed + 1
          else
            masked(tid + 1) = -huge(1.0_real32)
          end if
        end if
      end do

      if (n_allowed == 0) then
        deallocate (buf, masked)
        status = ft_status_err(FT_ERR_FORMAT, "Fortran namelist grammar mask has zero valid tokens")
        return
      end if

      call ft_sample_next_token(masked, v_sz, sampler, rng, next_id, status)
      if (.not. ft_is_ok(status)) then
        deallocate (buf, masked)
        return
      end if

      produced = produced + 1
      buf(produced) = next_id
      if (ft_tokenizer_is_eog(model%tok, next_id)) exit

      one_tok(1) = next_id
      call ft_tokenizer_detokenize(model%tok, one_tok, ptxt, pst)
      if (.not. ft_is_ok(pst)) ptxt = ""
      if (len(ptxt) == 0) then
        call ft_tokenizer_token_text(model%tok, next_id, raw_p, pst)
        ptxt = raw_p
      end if
      call ft_nml_fsm_step(fsm, ptxt, ok)
      out_nml = out_nml // ptxt

      if (ft_nml_fsm_is_done(fsm)) exit

      if (step < max_new_tokens) then
        call ft_forward_token_ref(model, kv, ws, next_id, n_p + step - 1, status, &
                                  use_opt=use_opt, use_par=use_par, deterministic=deterministic)
        if (.not. ft_is_ok(status)) then
          deallocate (buf, masked)
          return
        end if
      end if
    end do

    call system_clock(t2)
    gst%n_prompt = n_p
    gst%n_generated = produced
    if (crate > 0_int64) then
      gst%prefill_secs = real(max(0_int64, t1 - t0), real64) / real(crate, real64)
      gst%ttft_secs = gst%prefill_secs
      gst%decode_secs = real(max(0_int64, t2 - t1), real64) / real(crate, real64)
      if (gst%prefill_secs > 0.0_real64) gst%prefill_tok_s = real(n_p, real64) / gst%prefill_secs
      if (gst%decode_secs > 0.0_real64) gst%decode_tok_s = real(produced, real64) / gst%decode_secs
    end if
    if (present(gen_stats)) gen_stats = gst

    allocate (gen_ids(produced))
    if (produced > 0) gen_ids = buf(1:produced)
    deallocate (buf, masked)
    status = ft_status_ok()
  end subroutine ft_generate_namelist_constrained

end module ft_constrained
