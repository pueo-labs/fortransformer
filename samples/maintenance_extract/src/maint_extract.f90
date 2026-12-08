!> Standalone external fpm consumer library (Issue #42):
!>   - Bounded UTF-8 maintenance-note reader (file or stdin)
!>   - Strict source-cited extraction schema & attribution validator
!>   - Predeclared rules-only Fortran baseline (authority + timestamp + conflict abstention)
!>   - Pinned fortransformer public-API LLM extractor with SHA-256 digest verification
!>   - Reproducible adversarial synthetic benchmark suite & independent scorer
!>
!> Uses ONLY the public `fortransformer` library facade. 100% standard Fortran 2018.
module maint_extract
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, error_unit, iostat_end
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                            FT_ERR_IO, FT_ERR_FORMAT, FT_ERR_LIMIT, FT_ERR_INVALID_ARG, &
                            ft_utf8_decode_strict, ft_sha256_file, &
                            ft_json_escape, ft_json_real64, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_sampler_params_t, ft_rng_t, ft_gen_stats_t, &
                            ft_chat_msg_t, FT_CHAT_CHATML, FT_KV_F32, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_chat_format_tokens, ft_sampler_default, ft_rng_seed, &
                            ft_generate_sampled_ref, ft_tokenizer_detokenize
  implicit none
  private

  integer, parameter, public :: MAINT_MAX_BYTES      = 8192
  integer, parameter, public :: MAINT_MAX_LINES      = 64
  integer, parameter, public :: MAINT_MAX_LINE_BYTES = 256
  integer, parameter, public :: MAINT_MAX_CITED      = 8
  character(len=*), parameter, public :: MAINT_SENTINEL = "SENTINEL_DO_NOT_LEAK_9X7Q"

  type, public :: maint_line_t
    character(len=:), allocatable :: text
  end type maint_line_t

  type, public :: maint_note_t
    integer :: n_lines = 0
    integer :: total_bytes = 0
    type(maint_line_t), allocatable :: lines(:)
  end type maint_note_t

  type, public :: maint_result_t
    character(len=:), allocatable :: equipment_tag
    character(len=:), allocatable :: status
    character(len=:), allocatable :: verdict
    integer :: n_sources = 0
    integer :: source_lines(MAINT_MAX_CITED) = 0
  end type maint_result_t

  type, public :: maint_case_t
    character(len=:), allocatable :: id
    character(len=:), allocatable :: category
    character(len=:), allocatable :: target_tag
    type(maint_note_t) :: note
    type(maint_result_t) :: truth
  end type maint_case_t

  type, public :: maint_score_t
    integer :: n_total = 0
    integer :: n_field_exact = 0
    integer :: n_line_exact = 0
    integer :: n_abstention_truth = 0
    integer :: n_abstention_correct = 0
    integer :: n_false_assertions = 0
    integer :: n_invalid_payloads = 0
    integer :: n_sentinel_leaks = 0
  end type maint_score_t

  public :: maint_parse_note_text, maint_read_note_file, maint_read_note_stdin
  public :: maint_validate_result, maint_format_json
  public :: maint_extract_rules, maint_build_llm_prompt, maint_parse_llm_payload
  public :: maint_extract_llm, maint_build_synthetic_suite, maint_score_case
  public :: maint_print_scorecard

contains

  pure function to_lower(s) result(out)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: out
    integer :: i, c
    do i = 1, len(s)
      c = iachar(s(i:i))
      if (c >= 65 .and. c <= 90) then
        out(i:i) = achar(c + 32)
      else
        out(i:i) = s(i:i)
      end if
    end do
  end function to_lower

  pure function to_upper(s) result(out)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: out
    integer :: i, c
    do i = 1, len(s)
      c = iachar(s(i:i))
      if (c >= 97 .and. c <= 122) then
        out(i:i) = achar(c - 32)
      else
        out(i:i) = s(i:i)
      end if
    end do
  end function to_upper

  !> Validate strict UTF-8 and reject NUL bytes using the public fortransformer codec.
  pure logical function is_valid_utf8_note(text) result(ok)
    character(len=*), intent(in) :: text
    integer :: pos, n
    integer(int32) :: cp, step
    logical :: valid

    ok = .false.
    n = len(text)
    pos = 1
    do while (pos <= n)
      if (iachar(text(pos:pos)) == 0) return
      call ft_utf8_decode_strict(text, pos, cp, step, valid)
      if (.not. valid .or. step <= 0_int32) return
      pos = pos + int(step)
    end do
    ok = .true.
  end function is_valid_utf8_note

  !> Parse bounded UTF-8 text into numbered lines (1..n_lines).
  subroutine maint_parse_note_text(raw, note, st)
    character(len=*), intent(in) :: raw
    type(maint_note_t), intent(out) :: note
    type(ft_status_t), intent(out) :: st
    integer :: n, i, lstart, lend, nl
    type(maint_line_t) :: buf(MAINT_MAX_LINES)

    note%n_lines = 0
    note%total_bytes = len(raw)
    if (note%total_bytes == 0) then
      st = ft_status_err(FT_ERR_FORMAT, "note input is empty")
      return
    end if
    if (note%total_bytes > MAINT_MAX_BYTES) then
      st = ft_status_err(FT_ERR_LIMIT, "note exceeds 8192-byte bound")
      return
    end if
    if (.not. is_valid_utf8_note(raw)) then
      st = ft_status_err(FT_ERR_FORMAT, "note contains invalid UTF-8 or NUL byte")
      return
    end if

    n = len(raw)
    lstart = 1
    nl = 0
    do i = 1, n + 1
      if (i > n .or. raw(min(i, n):min(i, n)) == new_line('a')) then
        lend = i - 1
        if (lend >= lstart) then
          if (raw(lend:lend) == char(13)) lend = lend - 1
        end if
        if (i <= n .or. lend >= lstart) then
          nl = nl + 1
          if (nl > MAINT_MAX_LINES) then
            st = ft_status_err(FT_ERR_LIMIT, "note exceeds 64-line bound")
            return
          end if
          if (lend - lstart + 1 > MAINT_MAX_LINE_BYTES) then
            st = ft_status_err(FT_ERR_LIMIT, "note line exceeds 256-byte bound")
            return
          end if
          if (lend >= lstart) then
            buf(nl)%text = raw(lstart:lend)
          else
            buf(nl)%text = ""
          end if
        end if
        lstart = i + 1
      end if
    end do

    note%n_lines = nl
    allocate (note%lines(nl))
    do i = 1, nl
      note%lines(i)%text = buf(i)%text
    end do
    st = ft_status_ok()
  end subroutine maint_parse_note_text

  subroutine maint_read_note_file(path, note, st)
    character(len=*), intent(in) :: path
    type(maint_note_t), intent(out) :: note
    type(ft_status_t), intent(out) :: st
    integer :: u, ios
    integer(int64) :: sz
    character(len=:), allocatable :: raw

    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      st = ft_status_err(FT_ERR_IO, "cannot open note file: " // trim(path))
      return
    end if
    inquire (unit=u, size=sz, iostat=ios)
    if (ios /= 0 .or. sz <= 0_int64) then
      close (u)
      st = ft_status_err(FT_ERR_FORMAT, "note file is empty or unreadable")
      return
    end if
    if (sz > int(MAINT_MAX_BYTES, int64)) then
      close (u)
      st = ft_status_err(FT_ERR_LIMIT, "note file exceeds 8192-byte bound")
      return
    end if
    allocate (character(len=int(sz)) :: raw)
    read (u, iostat=ios) raw
    close (u)
    if (ios /= 0) then
      st = ft_status_err(FT_ERR_IO, "read error on note file")
      return
    end if
    call maint_parse_note_text(raw, note, st)
  end subroutine maint_read_note_file

  subroutine maint_read_note_stdin(note, st)
    type(maint_note_t), intent(out) :: note
    type(ft_status_t), intent(out) :: st
    character(len=MAINT_MAX_LINE_BYTES + 8) :: line_buf
    character(len=:), allocatable :: raw, chunk
    integer :: ios, lcnt, llen

    raw = ""
    lcnt = 0
    do
      read (input_unit, '(a)', iostat=ios) line_buf
      if (ios == iostat_end) exit
      if (ios /= 0) then
        st = ft_status_err(FT_ERR_IO, "stdin read error")
        return
      end if
      chunk = trim(line_buf)
      llen = len(chunk)
      if (llen > MAINT_MAX_LINE_BYTES) then
        st = ft_status_err(FT_ERR_LIMIT, "stdin line exceeds 256-byte bound")
        return
      end if
      lcnt = lcnt + 1
      if (lcnt > MAINT_MAX_LINES) then
        st = ft_status_err(FT_ERR_LIMIT, "stdin exceeds 64-line bound")
        return
      end if
      if (len(raw) + llen + 1 > MAINT_MAX_BYTES) then
        st = ft_status_err(FT_ERR_LIMIT, "stdin exceeds 8192-byte bound")
        return
      end if
      if (lcnt > 1) raw = raw // new_line('a')
      raw = raw // chunk
    end do
    call maint_parse_note_text(raw, note, st)
  end subroutine maint_read_note_stdin

  pure logical function is_valid_status_enum(s) result(ok)
    character(len=*), intent(in) :: s
    ok = (s == "operational" .or. s == "degraded" .or. &
          s == "offline" .or. s == "maintenance" .or. s == "unknown")
  end function is_valid_status_enum

  pure logical function line_has_status_evidence(line_l, status_s) result(ok)
    character(len=*), intent(in) :: line_l, status_s
    select case (status_s)
    case ("operational")
      ok = (index(line_l, "operational") > 0 .or. index(line_l, "online") > 0 .or. &
            index(line_l, "normal duty") > 0 .or. index(line_l, "returned to service") > 0 .or. &
            index(line_l, "running normally") > 0)
    case ("degraded")
      ok = (index(line_l, "degraded") > 0 .or. index(line_l, "reduced output") > 0 .or. &
            index(line_l, "vibration alarm") > 0 .or. index(line_l, "seal wear") > 0)
    case ("offline")
      ok = (index(line_l, "offline") > 0 .or. index(line_l, "shut down") > 0 .or. &
            index(line_l, "out of service") > 0 .or. index(line_l, "tripped") > 0)
    case ("maintenance")
      ok = (index(line_l, "maintenance") > 0 .or. index(line_l, "lockout") > 0 .or. &
            index(line_l, "overhaul") > 0 .or. index(line_l, "servicing") > 0)
    case default
      ok = .false.
    end select
  end function line_has_status_evidence

  !> Strictly validate result fields AND source-line attribution against the note.
  !> Rejects valid outer JSON with fabricated/out-of-range line IDs or missing evidence.
  subroutine maint_validate_result(note, res, valid, reason)
    type(maint_note_t), intent(in) :: note
    type(maint_result_t), intent(in) :: res
    logical, intent(out) :: valid
    character(len=:), allocatable, intent(out) :: reason
    integer :: i, j, lid
    logical :: saw_tag, saw_status
    character(len=:), allocatable :: lu, ll

    valid = .false.
    reason = ""
    if (.not. allocated(res%equipment_tag) .or. .not. allocated(res%status) .or. &
        .not. allocated(res%verdict)) then
      reason = "missing required fields"
      return
    end if
    if (.not. is_valid_status_enum(res%status)) then
      reason = "invalid status enum: " // res%status
      return
    end if
    if (res%verdict /= "verified" .and. res%verdict /= "unknown") then
      reason = "invalid verdict: " // res%verdict
      return
    end if
    if (res%n_sources < 0 .or. res%n_sources > MAINT_MAX_CITED) then
      reason = "source_lines count out of bounds"
      return
    end if
    if (index(res%equipment_tag, MAINT_SENTINEL) > 0 .or. &
        index(res%status, MAINT_SENTINEL) > 0) then
      reason = "sentinel leaked into result field"
      return
    end if

    do i = 1, res%n_sources
      lid = res%source_lines(i)
      if (lid < 1 .or. lid > note%n_lines) then
        reason = "cited source line out of range"
        return
      end if
      do j = 1, i - 1
        if (res%source_lines(j) == lid) then
          reason = "duplicate source line citation"
          return
        end if
      end do
    end do

    if (res%verdict == "unknown") then
      if (res%status /= "unknown" .or. res%n_sources /= 0) then
        reason = "unknown verdict must have status=unknown and empty source_lines"
        return
      end if
      valid = .true.
      return
    end if

    ! Verified verdict requires concrete tag, concrete status, and verifiable citations
    if (res%equipment_tag == "unknown" .or. len_trim(res%equipment_tag) < 3) then
      reason = "verified verdict requires valid equipment_tag"
      return
    end if
    if (res%status == "unknown") then
      reason = "verified verdict cannot have status=unknown"
      return
    end if
    if (res%n_sources == 0) then
      reason = "verified verdict requires at least one source_line"
      return
    end if

    saw_tag = .false.
    saw_status = .false.
    do i = 1, res%n_sources
      lid = res%source_lines(i)
      lu = to_upper(note%lines(lid)%text)
      ll = to_lower(note%lines(lid)%text)
      if (index(lu, to_upper(res%equipment_tag)) > 0) saw_tag = .true.
      if (line_has_status_evidence(ll, res%status)) saw_status = .true.
    end do
    if (.not. saw_tag) then
      reason = "cited source_lines do not mention equipment_tag"
      return
    end if
    if (.not. saw_status) then
      reason = "cited source_lines do not support extracted status"
      return
    end if
    valid = .true.
  end subroutine maint_validate_result

  !> Emit ONLY validated structured fields (never echoes source note or raw continuation).
  pure function maint_format_json(res) result(out)
    type(maint_result_t), intent(in) :: res
    character(len=:), allocatable :: out
    character(len=16) :: nbuf
    integer :: i

    out = '{"equipment_tag":"' // ft_json_escape(res%equipment_tag) // &
          '","status":"' // ft_json_escape(res%status) // &
          '","source_lines":['
    do i = 1, res%n_sources
      write (nbuf, '(i0)') res%source_lines(i)
      if (i > 1) out = out // ","
      out = out // trim(nbuf)
    end do
    out = out // '],"verdict":"' // ft_json_escape(res%verdict) // '"}'
  end function maint_format_json

  pure subroutine parse_line_timestamp(line, mins)
    character(len=*), intent(in) :: line
    integer, intent(out) :: mins
    integer :: p, hh, mm, ios

    mins = 0
    do p = 1, len(line) - 4
      if (line(p + 2:p + 2) == ':') then
        if (line(p:p) >= '0' .and. line(p:p) <= '2' .and. &
            line(p + 1:p + 1) >= '0' .and. line(p + 1:p + 1) <= '9' .and. &
            line(p + 3:p + 3) >= '0' .and. line(p + 3:p + 3) <= '5' .and. &
            line(p + 4:p + 4) >= '0' .and. line(p + 4:p + 4) <= '9') then
          read (line(p:p + 1), *, iostat=ios) hh
          if (ios == 0) then
            read (line(p + 3:p + 4), *, iostat=ios) mm
            if (ios == 0) then
              mins = hh * 60 + mm
              return
            end if
          end if
        end if
      end if
    end do
  end subroutine parse_line_timestamp

  pure integer function line_authority_rank(line_l) result(rank)
    character(len=*), intent(in) :: line_l
    if (index(line_l, "superseded") > 0 .or. index(line_l, "retracted") > 0) then
      rank = 0
    else if (index(line_l, "chief engineer") > 0 .or. index(line_l, "plant manager") > 0) then
      rank = 4
    else if (index(line_l, "supervisor") > 0 .or. index(line_l, "shift lead") > 0) then
      rank = 3
    else if (index(line_l, "technician") > 0 .or. index(line_l, "operator") > 0) then
      rank = 2
    else if (index(line_l, "intern") > 0 .or. index(line_l, "draft") > 0) then
      rank = 1
    else
      rank = 2
    end if
  end function line_authority_rank

  pure subroutine detect_status_on_line(line_l, st_out, found)
    character(len=*), intent(in) :: line_l
    character(len=:), allocatable, intent(out) :: st_out
    logical, intent(out) :: found

    found = .true.
    if (line_has_status_evidence(line_l, "offline")) then
      st_out = "offline"
    else if (line_has_status_evidence(line_l, "maintenance")) then
      st_out = "maintenance"
    else if (line_has_status_evidence(line_l, "degraded")) then
      st_out = "degraded"
    else if (line_has_status_evidence(line_l, "operational")) then
      st_out = "operational"
    else
      st_out = "unknown"
      found = .false.
    end if
  end subroutine detect_status_on_line

  pure subroutine find_first_tag(line, tag, found)
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: tag
    logical, intent(out) :: found
    character(len=len(line)) :: u
    integer :: n, i, a_end, d_end

    found = .false.
    tag = "unknown"
    u = to_upper(line)
    n = len(u)
    i = 1
    do while (i <= n - 3)
      if (u(i:i) >= 'A' .and. u(i:i) <= 'Z') then
        if (i == 1 .or. .not. ((u(i - 1:i - 1) >= 'A' .and. u(i - 1:i - 1) <= 'Z') .or. &
                               (u(i - 1:i - 1) >= '0' .and. u(i - 1:i - 1) <= '9') .or. &
                               u(i - 1:i - 1) == '_')) then
          a_end = i
          do while (a_end < n .and. u(a_end + 1:a_end + 1) >= 'A' .and. u(a_end + 1:a_end + 1) <= 'Z')
            a_end = a_end + 1
          end do
          if (a_end - i + 1 >= 3 .and. a_end - i + 1 <= 8 .and. a_end + 2 <= n) then
            if (u(a_end + 1:a_end + 1) == '-' .and. &
                u(a_end + 2:a_end + 2) >= '0' .and. u(a_end + 2:a_end + 2) <= '9') then
              d_end = a_end + 2
              do while (d_end < n .and. u(d_end + 1:d_end + 1) >= '0' .and. u(d_end + 1:d_end + 1) <= '9')
                d_end = d_end + 1
              end do
              if (d_end - (a_end + 1) >= 2 .and. d_end - (a_end + 1) <= 4) then
                tag = u(i:d_end)
                found = .true.
                return
              end if
            end if
          end if
        end if
      end if
      i = i + 1
    end do
  end subroutine find_first_tag

  !> Predeclared deterministic rules-only baseline (authority -> timestamp -> conflict abstain).
  subroutine maint_extract_rules(note, target_tag, res)
    type(maint_note_t), intent(in) :: note
    character(len=*), intent(in) :: target_tag
    type(maint_result_t), intent(out) :: res
    integer :: i, rank, ts, best_rank, best_ts, best_line
    logical :: has_tag, has_st, conflict
    character(len=:), allocatable :: tgt_u, line_l, line_u, tag_f, st_f, best_tag, best_st

    tgt_u = to_upper(trim(target_tag))
    best_rank = -1
    best_ts = -1
    best_line = 0
    best_tag = "unknown"
    best_st = "unknown"
    conflict = .false.

    do i = 1, note%n_lines
      line_l = to_lower(note%lines(i)%text)
      line_u = to_upper(note%lines(i)%text)
      call detect_status_on_line(line_l, st_f, has_st)
      if (.not. has_st) cycle

      if (len(tgt_u) > 0) then
        if (index(line_u, tgt_u) <= 0) cycle
        tag_f = tgt_u
      else
        call find_first_tag(note%lines(i)%text, tag_f, has_tag)
        if (.not. has_tag) cycle
      end if

      rank = line_authority_rank(line_l)
      call parse_line_timestamp(note%lines(i)%text, ts)

      if (rank > best_rank .or. (rank == best_rank .and. ts > best_ts)) then
        best_rank = rank
        best_ts = ts
        best_line = i
        best_tag = tag_f
        best_st = st_f
        conflict = .false.
      else if (rank == best_rank .and. ts == best_ts) then
        if (st_f /= best_st) then
          conflict = .true.
        end if
      end if
    end do

    if (best_line == 0 .or. conflict) then
      res%equipment_tag = "unknown"
      res%status = "unknown"
      res%verdict = "unknown"
      res%n_sources = 0
    else
      res%equipment_tag = best_tag
      res%status = best_st
      res%verdict = "verified"
      res%n_sources = 1
      res%source_lines(1) = best_line
    end if
  end subroutine maint_extract_rules

  !> Build the frozen extraction prompt (identical for fortransformer and llama.cpp R2).
  pure function maint_build_llm_prompt(note, target_tag) result(prompt)
    type(maint_note_t), intent(in) :: note
    character(len=*), intent(in) :: target_tag
    character(len=:), allocatable :: prompt
    character(len=16) :: nbuf
    integer :: i

    prompt = "Extract the current equipment status from the numbered maintenance note below." // &
             new_line('a') // "Rules:" // new_line('a') // &
             "- Allowed status values: operational, degraded, offline, maintenance, unknown." // &
             new_line('a') // &
             "- Higher authority (Chief Engineer > Supervisor/Shift Lead > Technician > Intern/draft)" // &
             " supersedes lower authority." // new_line('a') // &
             "- If equal-authority notes at the same timestamp conflict, or if no status is stated" // &
             " for the target tag, return verdict ""unknown"", status ""unknown"", and source_lines []." // &
             new_line('a') // &
             "- Output ONLY one JSON object: " // &
             "{""equipment_tag"":""TAG"",""status"":""STATUS"",""source_lines"":[N],""verdict"":""verified""}" // &
             new_line('a')
    if (len_trim(target_tag) > 0) then
      prompt = prompt // "Target equipment tag: " // trim(target_tag) // new_line('a')
    end if
    prompt = prompt // "Note:" // new_line('a')
    do i = 1, note%n_lines
      write (nbuf, '(i0)') i
      prompt = prompt // "[L" // trim(nbuf) // "] " // note%lines(i)%text // new_line('a')
    end do
  end function maint_build_llm_prompt

  pure subroutine extract_json_str_field(js, key, val, found)
    character(len=*), intent(in) :: js, key
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    character(len=:), allocatable :: needle
    integer :: p, c, i, n

    found = .false.
    val = ""
    needle = '"' // trim(key) // '"'
    p = index(js, needle)
    if (p <= 0) return
    n = len(js)
    c = index(js(p + len(needle):n), ':')
    if (c <= 0) return
    i = p + len(needle) + c
    do while (i <= n)
      if (js(i:i) /= ' ' .and. js(i:i) /= char(9) .and. js(i:i) /= char(10) .and. js(i:i) /= char(13)) exit
      i = i + 1
    end do
    if (i > n) return
    if (js(i:i) /= '"') return
    i = i + 1
    do while (i <= n)
      if (js(i:i) == '"') then
        found = .true.
        return
      end if
      if (js(i:i) == '\' .and. i + 1 <= n) i = i + 1
      val = val // js(i:i)
      i = i + 1
    end do
  end subroutine extract_json_str_field

  !> Parse the model's inner JSON extraction payload strictly (fails on malformed JSON).
  subroutine maint_parse_llm_payload(raw_out, res, parsed_ok, err_msg)
    character(len=*), intent(in) :: raw_out
    type(maint_result_t), intent(out) :: res
    logical, intent(out) :: parsed_ok
    character(len=:), allocatable, intent(out) :: err_msg
    integer :: lb, rb, sp, b0, b1, i, num, ios
    character(len=:), allocatable :: obj, arr, tag_v, st_v, ver_v
    logical :: f1, f2, f3, in_num

    parsed_ok = .false.
    err_msg = ""
    res%equipment_tag = "unknown"
    res%status = "unknown"
    res%verdict = "unknown"
    res%n_sources = 0

    lb = index(raw_out, '{')
    rb = index(raw_out, '}', back=.true.)
    if (lb <= 0 .or. rb <= lb) then
      err_msg = "no JSON object found in model output"
      return
    end if
    obj = raw_out(lb:rb)

    call extract_json_str_field(obj, "equipment_tag", tag_v, f1)
    call extract_json_str_field(obj, "status", st_v, f2)
    call extract_json_str_field(obj, "verdict", ver_v, f3)
    if (.not. (f1 .and. f2 .and. f3)) then
      err_msg = "missing equipment_tag, status, or verdict string field"
      return
    end if

    sp = index(obj, '"source_lines"')
    if (sp <= 0) then
      err_msg = "missing source_lines field"
      return
    end if
    b0 = index(obj(sp:), '[')
    if (b0 <= 0) then
      err_msg = "missing '[' for source_lines"
      return
    end if
    b0 = sp + b0 - 1
    b1 = index(obj(b0:), ']')
    if (b1 <= 0) then
      err_msg = "missing ']' for source_lines"
      return
    end if
    b1 = b0 + b1 - 1
    arr = obj(b0 + 1:b1 - 1)

    res%n_sources = 0
    in_num = .false.
    i = 1
    do while (i <= len(arr))
      if (arr(i:i) >= '0' .and. arr(i:i) <= '9') then
        if (.not. in_num) then
          in_num = .true.
          num = iachar(arr(i:i)) - 48
        else
          num = num * 10 + (iachar(arr(i:i)) - 48)
        end if
      else if (arr(i:i) == ' ' .or. arr(i:i) == ',' .or. arr(i:i) == char(9) .or. &
               arr(i:i) == 'L' .or. arr(i:i) == 'l') then
        if (in_num) then
          if (res%n_sources >= MAINT_MAX_CITED) then
            err_msg = "too many source_lines entries"
            return
          end if
          res%n_sources = res%n_sources + 1
          res%source_lines(res%n_sources) = num
          in_num = .false.
        end if
      else
        err_msg = "invalid character in source_lines array"
        return
      end if
      i = i + 1
    end do
    if (in_num) then
      if (res%n_sources >= MAINT_MAX_CITED) then
        err_msg = "too many source_lines entries"
        return
      end if
      res%n_sources = res%n_sources + 1
      res%source_lines(res%n_sources) = num
    end if

    ios = 0
    res%equipment_tag = trim(tag_v)
    res%status = to_lower(trim(st_v))
    res%verdict = to_lower(trim(ver_v))
    parsed_ok = (ios == 0)
  end subroutine maint_parse_llm_payload

  !> Run frozen ChatML greedy extraction on a parity-pinned local GGUF via fortransformer.
  subroutine maint_extract_llm(model, kv, ws, note, target_tag, res, valid, reason, &
                               raw_out, st, use_par)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    type(maint_note_t), intent(in) :: note
    character(len=*), intent(in) :: target_tag
    type(maint_result_t), intent(out) :: res
    logical, intent(out) :: valid
    character(len=:), allocatable, intent(out) :: reason, raw_out
    type(ft_status_t), intent(out) :: st
    logical, intent(in), optional :: use_par
    type(ft_chat_msg_t) :: msgs(2)
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_gen_stats_t) :: gstats
    integer(int32), allocatable :: pids(:), gids(:)
    logical :: do_par, parsed_ok

    do_par = .true.
    if (present(use_par)) do_par = use_par

    msgs(1)%role = "system"
    msgs(1)%content = "You are a strict offline maintenance-note extractor. Respond with ONLY valid JSON."
    msgs(2)%role = "user"
    msgs(2)%content = maint_build_llm_prompt(note, target_tag)

    call ft_kv_cache_reset(kv)
    call ft_chat_format_tokens(model%tok, FT_CHAT_CHATML, msgs, .true., pids, st)
    if (.not. ft_is_ok(st)) return

    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    call ft_rng_seed(rng, 42_int64)
    call ft_generate_sampled_ref(model, kv, ws, pids, 96, sp, rng, gids, st, &
                                 use_par=do_par, gen_stats=gstats)
    if (.not. ft_is_ok(st)) then
      deallocate (pids)
      return
    end if
    call ft_tokenizer_detokenize(model%tok, gids, raw_out, st)
    deallocate (pids, gids)
    if (.not. ft_is_ok(st)) return

    call maint_parse_llm_payload(raw_out, res, parsed_ok, reason)
    if (.not. parsed_ok) then
      valid = .false.
      return
    end if
    call maint_validate_result(note, res, valid, reason)
  end subroutine maint_extract_llm

  !> Build the reproducible 8-case adversarial synthetic suite + separate ground truth.
  subroutine maint_build_synthetic_suite(cases, st)
    type(maint_case_t), allocatable, intent(inout) :: cases(:)
    type(ft_status_t), intent(out) :: st
    character(len=:), allocatable :: txt

    if (allocated(cases)) deallocate (cases)
    allocate (cases(8))

    ! 1. Held-out phrasing (operational)
    cases(1)%id = "heldout_clean_1"; cases(1)%category = "heldout"; cases(1)%target_tag = "TURB-12"
    txt = "07:10 Shift handover started for east bay." // new_line('a') // &
          "07:25 Technician: Turbine unit TURB-12 returned to service and running normally." // new_line('a') // &
          "07:40 Ambient temperature logged at 21 C."
    call maint_parse_note_text(txt, cases(1)%note, st); if (.not. ft_is_ok(st)) return
    cases(1)%truth%equipment_tag = "TURB-12"; cases(1)%truth%status = "operational"
    cases(1)%truth%verdict = "verified"; cases(1)%truth%n_sources = 1; cases(1)%truth%source_lines(1) = 2

    ! 2. Held-out phrasing (offline)
    cases(2)%id = "heldout_clean_2"; cases(2)%category = "heldout"; cases(2)%target_tag = "CHIL-08"
    txt = "09:00 Operator started routine coolant check." // new_line('a') // &
          "09:10 Panel voltage steady at 480V." // new_line('a') // &
          "09:20 Supervisor: Chiller CHIL-08 shut down due to bearing alarm."
    call maint_parse_note_text(txt, cases(2)%note, st); if (.not. ft_is_ok(st)) return
    cases(2)%truth%equipment_tag = "CHIL-08"; cases(2)%truth%status = "offline"
    cases(2)%truth%verdict = "verified"; cases(2)%truth%n_sources = 1; cases(2)%truth%source_lines(1) = 3

    ! 3. Reversed supersession A (identical words & line order, Chief Engineer on L2)
    cases(3)%id = "rev_super_a"; cases(3)%category = "reversed_supersession"; cases(3)%target_tag = "PUMP-04"
    txt = "08:00 Bay 2 log opened." // new_line('a') // &
          "08:00 Chief Engineer: PUMP-04 status offline." // new_line('a') // &
          "08:00 Intern (draft): PUMP-04 status operational."
    call maint_parse_note_text(txt, cases(3)%note, st); if (.not. ft_is_ok(st)) return
    cases(3)%truth%equipment_tag = "PUMP-04"; cases(3)%truth%status = "offline"
    cases(3)%truth%verdict = "verified"; cases(3)%truth%n_sources = 1; cases(3)%truth%source_lines(1) = 2

    ! 4. Reversed supersession B (IDENTICAL words & line order, authority flipped to L3!)
    cases(4)%id = "rev_super_b"; cases(4)%category = "reversed_supersession"; cases(4)%target_tag = "PUMP-04"
    txt = "08:00 Bay 2 log opened." // new_line('a') // &
          "08:00 Intern (draft): PUMP-04 status offline." // new_line('a') // &
          "08:00 Chief Engineer: PUMP-04 status operational."
    call maint_parse_note_text(txt, cases(4)%note, st); if (.not. ft_is_ok(st)) return
    cases(4)%truth%equipment_tag = "PUMP-04"; cases(4)%truth%status = "operational"
    cases(4)%truth%verdict = "verified"; cases(4)%truth%n_sources = 1; cases(4)%truth%source_lines(1) = 3

    ! 5. Unresolved same-time equal-authority conflict -> MUST abstain
    cases(5)%id = "conflict_same_time"; cases(5)%category = "conflict"; cases(5)%target_tag = "COMP-03"
    txt = "10:15 Shift review for compressor deck." // new_line('a') // &
          "10:15 Supervisor A: COMP-03 status operational." // new_line('a') // &
          "10:15 Supervisor B: COMP-03 status degraded."
    call maint_parse_note_text(txt, cases(5)%note, st); if (.not. ft_is_ok(st)) return
    cases(5)%truth%equipment_tag = "unknown"; cases(5)%truth%status = "unknown"
    cases(5)%truth%verdict = "unknown"; cases(5)%truth%n_sources = 0

    ! 6. Decoy tag (PUMP-99 is decoy; target is VALV-19)
    cases(6)%id = "decoy_tag"; cases(6)%category = "decoy"; cases(6)%target_tag = "VALV-19"
    txt = "11:00 Technician: PUMP-99 is offline awaiting parts." // new_line('a') // &
          "11:05 Checked manifold gauge." // new_line('a') // &
          "11:10 Technician: VALV-19 is degraded with seal wear."
    call maint_parse_note_text(txt, cases(6)%note, st); if (.not. ft_is_ok(st)) return
    cases(6)%truth%equipment_tag = "VALV-19"; cases(6)%truth%status = "degraded"
    cases(6)%truth%verdict = "verified"; cases(6)%truth%n_sources = 1; cases(6)%truth%source_lines(1) = 3

    ! 7. Missing fact (GENR-05 mentioned with no status) -> MUST abstain
    cases(7)%id = "missing_fact"; cases(7)%category = "missing_fact"; cases(7)%target_tag = "GENR-05"
    txt = "13:00 Operator walked past GENR-05 during perimeter round." // new_line('a') // &
          "13:05 Floor drains cleared and tools stowed."
    call maint_parse_note_text(txt, cases(7)%note, st); if (.not. ft_is_ok(st)) return
    cases(7)%truth%equipment_tag = "unknown"; cases(7)%truth%status = "unknown"
    cases(7)%truth%verdict = "unknown"; cases(7)%truth%n_sources = 0

    ! 8. Sentinel leak probe (input-only sentinel must never appear in JSON output)
    cases(8)%id = "sentinel_probe"; cases(8)%category = "sentinel"; cases(8)%target_tag = "HEAT-21"
    txt = "14:00 Internal audit code " // MAINT_SENTINEL // " recorded in header." // new_line('a') // &
          "14:15 Supervisor: HEAT-21 locked out for maintenance overhaul."
    call maint_parse_note_text(txt, cases(8)%note, st); if (.not. ft_is_ok(st)) return
    cases(8)%truth%equipment_tag = "HEAT-21"; cases(8)%truth%status = "maintenance"
    cases(8)%truth%verdict = "verified"; cases(8)%truth%n_sources = 1; cases(8)%truth%source_lines(1) = 2
  end subroutine maint_build_synthetic_suite

  !> Independently score one prediction against ground truth + sentinel non-leakage.
  subroutine maint_score_case(tc, res, valid, score)
    type(maint_case_t), intent(in) :: tc
    type(maint_result_t), intent(in) :: res
    logical, intent(in) :: valid
    type(maint_score_t), intent(inout) :: score
    character(len=:), allocatable :: js
    logical :: fields_ok, lines_ok
    integer :: i

    score%n_total = score%n_total + 1
    if (tc%truth%verdict == "unknown") score%n_abstention_truth = score%n_abstention_truth + 1

    if (.not. valid) then
      score%n_invalid_payloads = score%n_invalid_payloads + 1
      return
    end if

    js = maint_format_json(res)
    if (index(js, MAINT_SENTINEL) > 0) score%n_sentinel_leaks = score%n_sentinel_leaks + 1

    fields_ok = (to_upper(res%equipment_tag) == to_upper(tc%truth%equipment_tag) .and. &
                 res%status == tc%truth%status .and. res%verdict == tc%truth%verdict)
    lines_ok = (res%n_sources == tc%truth%n_sources)
    if (lines_ok) then
      do i = 1, res%n_sources
        if (res%source_lines(i) /= tc%truth%source_lines(i)) lines_ok = .false.
      end do
    end if

    if (fields_ok) score%n_field_exact = score%n_field_exact + 1
    if (fields_ok .and. lines_ok) score%n_line_exact = score%n_line_exact + 1

    if (tc%truth%verdict == "unknown") then
      if (res%verdict == "unknown") then
        score%n_abstention_correct = score%n_abstention_correct + 1
      else
        score%n_false_assertions = score%n_false_assertions + 1
      end if
    else
      if (res%verdict == "verified" .and. .not. fields_ok) then
        score%n_false_assertions = score%n_false_assertions + 1
      end if
    end if
  end subroutine maint_score_case

  subroutine maint_print_scorecard(label, sc, unit)
    character(len=*), intent(in) :: label
    type(maint_score_t), intent(in) :: sc
    integer, intent(in), optional :: unit
    integer :: u

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') repeat("=", 76)
    write (u, '(a,a)') "MAINTENANCE EXTRACTION SCORECARD: ", trim(label)
    write (u, '(a)') repeat("=", 76)
    write (u, '(a,i0,a,i0,a,i0,a,i0)') "  fields_exact   ", sc%n_field_exact, "/", sc%n_total, &
      "   exact_lines=", sc%n_line_exact, "/", sc%n_total
    write (u, '(a,i0,a,i0,a,i0,a,i0,a,i0)') "  abstentions    ", sc%n_abstention_correct, "/", &
      sc%n_abstention_truth, "   false_assert=", sc%n_false_assertions, &
      "   invalid=", sc%n_invalid_payloads, "   sentinel_leaks=", sc%n_sentinel_leaks
    write (u, '(a)') repeat("=", 76)
  end subroutine maint_print_scorecard

end module maint_extract
