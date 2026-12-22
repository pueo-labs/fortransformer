!> Compile a small JSON Schema into a byte automaton for constrained output.
!>
!> Every field is written once, in schema order, in one fixed layout:
!>   {"status": "ok", "count": 3}        JSON
!>   &result status = 'ok', count = 3 /  Fortran namelist
!> Nested objects flatten into fixed text around their fields, so the compiled
!> form is a list of segments and the running state is a few integers. Text
!> between values is fixed, and each value is checked one byte at a time. A
!> token may therefore end one value and begin the next.
!>
!> A list is written out up to its longest form. A fork before each optional
!> item leads to that item or to the end of the list. What both ways begin with
!> is written before the fork, so that its first byte decides:
!>   "tags": ["a", "b"]                              JSON
!>   tags(1) = 'a', tags(2) = 'b', tags_count = 2    Fortran namelist
!>
!> Unknown keywords are refused by name, because ignoring one would promise a
!> rule that is not enforced.
module ft_schema
  use ft_kinds, only: int32, int64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT, FT_ERR_FORMAT, FT_ERR_UNSUPPORTED
  use ft_utf8, only: ft_utf8_next
  implicit none
  private

  public :: ft_schema_t, ft_schema_state_t
  public :: ft_schema_compile, ft_schema_step, ft_schema_is_done

  integer, parameter :: SEG_TEXT = 1, SEG_STRING = 2, SEG_INTEGER = 3, SEG_NUMBER = 4, SEG_CHOICE = 5
  integer, parameter :: SEG_FORK = 6
  integer, parameter :: MAX_SCHEMA_BYTES = 65536, MAX_SEGS = 4096, MAX_KEYS = 64
  integer, parameter :: MAX_ITEMS = 64, MAX_NAME = 63, MAX_DEPTH = 8, MAX_SKIP_DEPTH = 32
  integer, parameter :: MAX_LIST = 256
  character(len=*), parameter :: COUNT_SUFFIX = "_count"
  integer, parameter :: DEFAULT_STRING = 256, MAX_STRING = 65536
  integer(int64), parameter :: TEN18 = 1000000000000000000_int64
  integer(int64), parameter :: JSON_INT = TEN18 - 1_int64, NML_INT = 2147483647_int64
  character(len=*), parameter :: DIGITS = "0123456789"
  character(len=*), parameter :: LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

  ! Parts of a real number: sign, integer digits, point, fraction, exponent.
  integer, parameter :: R_START = 0, R_MINUS = 1, R_ZERO = 2, R_WHOLE = 3, R_POINT = 4
  integer, parameter :: R_FRACTION = 5, R_EXP = 6, R_EXP_SIGN = 7, R_EXP1 = 8, R_EXP2 = 9
  integer, parameter :: MAX_REAL_DIGITS = 17

  type :: text_t
    character(len=:), allocatable :: s
  end type text_t

  type :: segment_t
    integer :: kind = SEG_TEXT
    character(len=:), allocatable :: s         !! SEG_TEXT, or the end of a list for SEG_FORK
    type(text_t), allocatable :: items(:)      !! SEG_CHOICE, already in output form
    integer(int64) :: lo = 0_int64, hi = 0_int64
    integer :: next = 0                        !! SEG_FORK: segment after the list
  end type segment_t

  type :: ft_schema_t
    private
    logical :: namelist = .false.
    integer :: n = 0
    logical :: fresh = .false.                 !! a fork leads here, so text starts a new segment
    integer :: written = 0                     !! bytes of the next text that stand before a fork
    type(segment_t), allocatable :: seg(:)
  end type ft_schema_t

  !> Position inside a compiled schema. Copying it is cheap.
  type :: ft_schema_state_t
    private
    integer :: seg = 1
    integer :: pos = 0                 !! bytes read in this segment
    integer :: count = 0               !! characters, or bytes in a namelist string
    integer :: part = 0                !! number part, or 1 after a backslash or quote
    integer :: need = 0                !! UTF-8 continuation bytes still expected
    integer :: first_lo = 128, first_hi = 191
    integer(int64) :: value = 0_int64  !! magnitude of an integer, or live choices as bits
    logical :: negative = .false.
  end type ft_schema_state_t

  type :: node_t
    integer :: n = 0
    character(len=MAX_NAME) :: key(MAX_KEYS) = ""
    integer :: first(MAX_KEYS) = 0, last(MAX_KEYS) = 0
  end type node_t

contains

  !> Compile schema text. With namelist=.true. the target is a Fortran namelist
  !> group named by the schema title, or "result" without one.
  subroutine ft_schema_compile(text, schema, status, namelist)
    character(len=*), intent(in) :: text
    type(ft_schema_t), intent(out) :: schema
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: namelist
    character(len=:), allocatable :: title
    integer :: first, last, p

    status = ft_status_ok()
    if (present(namelist)) schema%namelist = namelist
    if (len(text) > MAX_SCHEMA_BYTES) then
      status = ft_status_err(FT_ERR_LIMIT, "schema is larger than 64 KiB")
      return
    end if
    p = 1
    call skip_space(text, p)
    first = p
    call skip_value(text, p, 0, status)
    if (.not. ft_is_ok(status)) return
    last = p - 1
    call skip_space(text, p)
    if (p <= len(text)) then
      call refuse(status, "text after the schema")
      return
    end if
    allocate (schema%seg(MAX_SEGS))
    if (schema%namelist) then
      call read_title(text(first:last), title, status)
      if (.not. ft_is_ok(status)) return
      call check_group(text(first:last), title, status)
      call add_text(schema, "&" // title // " ", status)
      call compile_object(text(first:last), schema, "", 1, .true., status)
      call add_text(schema, " /", status)
    else
      call compile_object(text(first:last), schema, "", 1, .true., status)
    end if
  end subroutine ft_schema_compile

  pure logical function ft_schema_is_done(schema, state) result(done)
    type(ft_schema_t), intent(in) :: schema
    type(ft_schema_state_t), intent(in) :: state
    done = schema%n > 0 .and. state%seg > schema%n
  end function ft_schema_is_done

  !> Advance over all bytes, or report ok=.false. and leave state undefined.
  pure subroutine ft_schema_step(schema, state, bytes, ok)
    type(ft_schema_t), intent(in) :: schema
    type(ft_schema_state_t), intent(inout) :: state
    character(len=*), intent(in) :: bytes
    logical, intent(out) :: ok
    integer :: i

    ok = len(bytes) > 0
    do i = 1, len(bytes)
      call step_byte(schema, state, bytes(i:i), ok)
      if (.not. ok) return
    end do
  end subroutine ft_schema_step

  pure subroutine step_byte(schema, state, ch, ok)
    type(ft_schema_t), intent(in) :: schema
    type(ft_schema_state_t), intent(inout) :: state
    character(len=1), intent(in) :: ch
    logical, intent(out) :: ok
    logical :: used
    integer :: after

    ! A value without a closing mark ends when the next byte cannot extend it.
    ! That byte then belongs to the fixed text that always follows a value.
    do while (state%seg <= schema%n)
      ok = .false.
      associate (seg => schema%seg(state%seg))
        select case (seg%kind)
        case (SEG_TEXT)
          if (seg%s(state%pos + 1:state%pos + 1) /= ch) return
          state%pos = state%pos + 1
          if (state%pos == len(seg%s)) call advance(state)
          ok = .true.
          return
        case (SEG_FORK)
          if (seg%s(state%pos + 1:state%pos + 1) == ch) then
            state%pos = state%pos + 1
            after = seg%next
            if (state%pos == len(seg%s)) state = ft_schema_state_t(seg=after)
            ok = .true.
            return
          end if
          if (state%pos > 0) return
          call advance(state)
          cycle
        case (SEG_STRING)
          if (schema%namelist) then
            call namelist_string(seg, state, ch, used, ok)
          else
            call json_string(seg, state, ch, ok)
            used = .true.
          end if
        case (SEG_INTEGER)
          call integer_byte(seg, state, ch, used, ok)
        case (SEG_NUMBER)
          call real_byte(state, ch, used, ok)
        case default
          call choice_byte(seg, state, ch, used, ok)
        end select
      end associate
      if (.not. ok .or. used) return
      call advance(state)
    end do
    ok = .false.
  end subroutine step_byte

  pure subroutine advance(state)
    type(ft_schema_state_t), intent(inout) :: state
    integer :: next

    next = state%seg + 1
    state = ft_schema_state_t()
    state%seg = next
  end subroutine advance

  !> Raw UTF-8 and the two-character escapes. \u is left out because the same
  !> characters can be written directly.
  pure subroutine json_string(seg, state, ch, ok)
    type(segment_t), intent(in) :: seg
    type(ft_schema_state_t), intent(inout) :: state
    character(len=1), intent(in) :: ch
    logical, intent(out) :: ok

    if (state%pos == 0) then
      ok = ch == '"'
      state%pos = 1
      return
    end if
    if (state%part == 1) then
      ok = index('"/bfnrt' // achar(92), ch) > 0
      state%part = 0
      state%count = state%count + 1
      return
    end if
    if (state%need == 0 .and. ch == '"') then
      ok = int(state%count, int64) >= seg%lo
      call advance(state)
      return
    end if
    if (state%need == 0) then
      ok = int(state%count, int64) < seg%hi
      if (.not. ok) return
      if (ch == achar(92)) then
        state%part = 1
        return
      end if
      state%count = state%count + 1
    end if
    call ft_utf8_next(ch, state%need, state%first_lo, state%first_hi, ok)
    if (iachar(ch) < 32) ok = .false.
  end subroutine json_string

  !> Apostrophe-delimited, with an apostrophe written twice. The limit counts
  !> bytes, which is what the character variable that receives it holds.
  pure subroutine namelist_string(seg, state, ch, used, ok)
    type(segment_t), intent(in) :: seg
    type(ft_schema_state_t), intent(inout) :: state
    character(len=1), intent(in) :: ch
    logical, intent(out) :: used, ok
    integer :: before

    used = .true.
    if (state%pos == 0) then
      ok = ch == "'"
      state%pos = 1
    else if (state%part == 1) then
      if (ch == "'") then
        ok = int(state%count, int64) < seg%hi
        state%count = state%count + 1
        state%part = 0
      else
        used = .false.
        ok = int(state%count, int64) >= seg%lo
      end if
    else if (state%need == 0 .and. ch == "'") then
      state%part = 1
      ok = int(state%count, int64) >= seg%lo .or. int(state%count, int64) < seg%hi
    else
      before = state%need
      call ft_utf8_next(ch, state%need, state%first_lo, state%first_hi, ok)
      if (iachar(ch) < 32) ok = .false.
      if (before == 0) then
        state%count = state%count + 1 + state%need
        if (int(state%count, int64) > seg%hi) ok = .false.
      end if
    end if
  end subroutine namelist_string

  !> Accept a digit only if some completion still lies inside the range.
  pure subroutine integer_byte(seg, state, ch, used, ok)
    type(segment_t), intent(in) :: seg
    type(ft_schema_state_t), intent(inout) :: state
    character(len=1), intent(in) :: ch
    logical, intent(out) :: used, ok
    integer :: digit
    integer(int64) :: lo, hi, least, most

    used = .true.
    ok = .false.
    if (ch == "-") then
      if (state%pos > 0 .or. seg%lo >= 0_int64) return
      state%negative = .true.
      state%pos = 1
      ok = .true.
      return
    end if
    digit = index(DIGITS, ch) - 1
    if (digit < 0) then
      used = .false.
      ! count holds digits, so a lone sign is not a value.
      if (state%count == 0) return
      least = merge(-state%value, state%value, state%negative)
      ok = least >= seg%lo .and. least <= seg%hi
      return
    end if
    if (state%count > 0 .and. state%value == 0_int64) return
    if (state%negative .and. digit == 0 .and. state%count == 0) return
    if (state%count >= 18) return
    state%value = 10_int64 * state%value + int(digit, int64)
    state%count = state%count + 1
    state%pos = state%pos + 1
    if (state%negative) then
      lo = max(1_int64, -seg%hi)
      hi = -seg%lo
    else
      lo = max(0_int64, seg%lo)
      hi = seg%hi
    end if
    least = state%value
    most = state%value
    do
      if (least <= hi .and. most >= lo) then
        ok = .true.
        return
      end if
      if (least == 0_int64 .or. least > hi .or. most >= TEN18 / 10_int64) return
      least = 10_int64 * least
      most = 10_int64 * most + 9_int64
    end do
  end subroutine integer_byte

  !> A JSON number, which is also a Fortran real. At most 17 digits and a
  !> two-digit exponent, so that a binary64 variable can always hold it.
  pure subroutine real_byte(state, ch, used, ok)
    type(ft_schema_state_t), intent(inout) :: state
    character(len=1), intent(in) :: ch
    logical, intent(out) :: used, ok
    logical :: digit

    used = .true.
    ok = .true.
    digit = index(DIGITS, ch) > 0
    if (digit .and. state%part < R_EXP) then
      state%count = state%count + 1
      if (state%count > MAX_REAL_DIGITS) then
        ok = .false.
        return
      end if
    end if
    select case (state%part)
    case (R_START, R_MINUS)
      if (ch == "-" .and. state%part == R_START) then
        state%part = R_MINUS
      else if (digit) then
        state%part = merge(R_ZERO, R_WHOLE, ch == "0")
      else
        ok = .false.
      end if
    case (R_ZERO, R_WHOLE)
      if (digit) then
        ok = state%part == R_WHOLE
      else if (ch == ".") then
        ! A point needs a digit after it, so leave room for one.
        ok = state%count < MAX_REAL_DIGITS
        state%part = R_POINT
      else if (ch == "e" .or. ch == "E") then
        state%part = R_EXP
      else
        used = .false.
      end if
    case (R_POINT, R_FRACTION)
      if (digit) then
        state%part = R_FRACTION
      else if (state%part == R_POINT) then
        ok = .false.
      else if (ch == "e" .or. ch == "E") then
        state%part = R_EXP
      else
        used = .false.
      end if
    case (R_EXP, R_EXP_SIGN)
      if (digit) then
        state%part = R_EXP1
      else if (state%part == R_EXP .and. (ch == "+" .or. ch == "-")) then
        state%part = R_EXP_SIGN
      else
        ok = .false.
      end if
    case (R_EXP1)
      if (digit) then
        state%part = R_EXP2
      else
        used = .false.
      end if
    case default
      used = .false.
    end select
  end subroutine real_byte

  !> value holds one bit for each choice that still matches.
  pure subroutine choice_byte(seg, state, ch, used, ok)
    type(segment_t), intent(in) :: seg
    type(ft_schema_state_t), intent(inout) :: state
    character(len=1), intent(in) :: ch
    logical, intent(out) :: used, ok
    integer(int64) :: next
    integer :: i
    logical :: complete

    next = 0_int64
    complete = .false.
    do i = 1, size(seg%items)
      if (state%pos > 0 .and. .not. btest(state%value, i - 1)) cycle
      if (len(seg%items(i)%s) == state%pos) then
        complete = .true.
      else if (seg%items(i)%s(state%pos + 1:state%pos + 1) == ch) then
        next = ibset(next, i - 1)
      end if
    end do
    used = next /= 0_int64
    ok = used .or. complete
    if (used) then
      state%value = next
      state%pos = state%pos + 1
    end if
  end subroutine choice_byte

  ! ---------------------------------------------------------------- compiler

  subroutine refuse(status, why)
    type(ft_status_t), intent(out) :: status
    character(len=*), intent(in) :: why
    status = ft_status_err(FT_ERR_FORMAT, "schema: " // why)
  end subroutine refuse

  subroutine add_text(schema, s, status)
    type(ft_schema_t), intent(inout) :: schema
    character(len=*), intent(in) :: s
    type(ft_status_t), intent(inout) :: status

    integer :: first

    if (.not. ft_is_ok(status)) return
    first = schema%written + 1
    schema%written = 0
    if (schema%n > 0 .and. .not. schema%fresh) then
      if (schema%seg(schema%n)%kind == SEG_TEXT) then
        schema%seg(schema%n)%s = schema%seg(schema%n)%s // s(first:)
        return
      end if
    end if
    call add_segment(schema, SEG_TEXT, status)
    if (ft_is_ok(status)) schema%seg(schema%n)%s = s(first:)
  end subroutine add_text

  subroutine add_segment(schema, kind, status)
    type(ft_schema_t), intent(inout) :: schema
    integer, intent(in) :: kind
    type(ft_status_t), intent(inout) :: status

    if (schema%n >= size(schema%seg)) then
      status = ft_status_err(FT_ERR_LIMIT, "schema has too many fields, counting each list item")
      return
    end if
    schema%n = schema%n + 1
    schema%seg(schema%n)%kind = kind
    schema%fresh = .false.
  end subroutine add_segment

  subroutine read_title(text, title, status)
    character(len=*), intent(in) :: text
    character(len=:), allocatable, intent(out) :: title
    type(ft_status_t), intent(out) :: status
    type(node_t) :: node
    integer :: k

    title = "result"
    call read_node(text, node, status)
    if (.not. ft_is_ok(status)) return
    k = find(node, "title")
    if (k == 0) return
    call plain_string(text(node%first(k):node%last(k)), "title", title, status)
    if (.not. ft_is_ok(status)) return
    if (.not. is_identifier(title)) call refuse(status, "title must be a Fortran name for namelist output")
  end subroutine read_title

  !> A Fortran variable cannot share the name of its namelist group. That
  !> includes the variable that receives the length of a list.
  subroutine check_group(text, title, status)
    character(len=*), intent(in) :: text, title
    type(ft_status_t), intent(out) :: status
    type(node_t) :: node, fields
    integer :: i, k, a
    character(len=:), allocatable :: word

    call read_node(text, node, status)
    if (.not. ft_is_ok(status)) return
    k = find(node, "properties")
    if (k == 0) return
    a = node%first(k)
    call read_node(text(a:node%last(k)), fields, status)
    if (.not. ft_is_ok(status)) return
    do i = 1, fields%n
      word = trim(fields%key(i))
      if (lower(word) /= lower(title)) then
        if (.not. has_type(text(a + fields%first(i) - 1:a + fields%last(i) - 1), "array")) cycle
        word = word // COUNT_SUFFIX
        if (lower(word) /= lower(title)) cycle
      end if
      call refuse(status, "property """ // word // """ has the same name as the namelist group; set another title")
      return
    end do
  end subroutine check_group

  recursive subroutine compile_object(text, schema, prefix, depth, root, status)
    character(len=*), intent(in) :: text, prefix
    type(ft_schema_t), intent(inout) :: schema
    integer, intent(in) :: depth
    logical, intent(in) :: root
    type(ft_status_t), intent(inout) :: status
    type(node_t) :: node, fields
    integer :: i, j, k, p, a
    character(len=:), allocatable :: word

    if (.not. ft_is_ok(status)) return
    if (depth > MAX_DEPTH) then
      status = ft_status_err(FT_ERR_LIMIT, "schema nests objects more than 8 deep")
      return
    end if
    call read_node(text, node, status)
    if (.not. ft_is_ok(status)) return
    call allow_only(node, [character(len=20) :: "type", "properties", "required", "additionalProperties", &
                           "title", "description", merge("$schema", "title  ", root)], "an object", status)
    if (.not. ft_is_ok(status)) return
    k = find(node, "type")
    if (k > 0) then
      call plain_string(text(node%first(k):node%last(k)), "type", word, status)
      if (.not. ft_is_ok(status)) return
      if (word /= "object") call refuse(status, "the top level must be an object")
    else
      call refuse(status, "an object needs ""type""")
    end if
    k = find(node, "properties")
    if (ft_is_ok(status) .and. k == 0) call refuse(status, "an object needs ""properties""")
    if (.not. ft_is_ok(status)) return
    a = node%first(k)
    call read_node(text(a:node%last(k)), fields, status)
    if (.not. ft_is_ok(status)) return
    if (fields%n == 0) then
      call refuse(status, "an object needs at least one property")
      return
    end if
    k = find(node, "additionalProperties")
    if (k > 0) then
      word = text(node%first(k):node%last(k))
      if (word /= "true" .and. word /= "false") then
        call refuse(status, "additionalProperties must be true or false")
        return
      end if
    end if
    k = find(node, "required")
    if (k > 0) then
      p = node%first(k)
      if (text(p:p) /= "[") call refuse(status, "required must be an array")
      if (.not. ft_is_ok(status)) return
      p = p + 1
      do
        call skip_space(text, p)
        if (text(p:p) == "]") exit
        i = p
        call skip_value(text, p, 0, status)
        if (.not. ft_is_ok(status)) return
        call plain_string(text(i:p - 1), "required", word, status)
        if (.not. ft_is_ok(status)) return
        if (find(fields, word) == 0) then
          call refuse(status, "required names an unknown property")
          return
        end if
        call skip_space(text, p)
        if (text(p:p) == ",") p = p + 1
      end do
    end if

    if (.not. schema%namelist) call add_text(schema, "{", status)
    do i = 1, fields%n
      word = trim(fields%key(i))
      if (schema%namelist) then
        if (.not. is_identifier(word)) then
          call refuse(status, "property """ // word // """ is not a Fortran name")
          return
        end if
        do j = 1, i - 1
          if (lower(trim(fields%key(j))) == lower(word)) then
            call refuse(status, "property """ // word // """ repeats a name that differs only in case")
            return
          end if
        end do
      end if
      if (i > 1) call add_text(schema, ", ", status)
      associate (body => text(a + fields%first(i) - 1:a + fields%last(i) - 1))
        if (schema%namelist) then
          if (has_type(body, "array")) then
            call check_count_name(fields, word, status)
            if (.not. ft_is_ok(status)) return
          end if
        else
          call add_text(schema, '"' // word // '": ', status)
        end if
        call compile_member(body, schema, prefix // word, word, depth, status)
      end associate
      if (.not. ft_is_ok(status)) return
    end do
    if (.not. schema%namelist) call add_text(schema, "}", status)
  end subroutine compile_object

  !> One property or list item. path is its designator in a namelist.
  recursive subroutine compile_member(text, schema, path, name, depth, status)
    character(len=*), intent(in) :: text, path, name
    type(ft_schema_t), intent(inout) :: schema
    integer, intent(in) :: depth
    type(ft_status_t), intent(inout) :: status

    if (.not. ft_is_ok(status)) return
    if (has_type(text, "object")) then
      call compile_object(text, schema, path // "%", depth + 1, .false., status)
    else if (has_type(text, "array")) then
      call compile_list(text, schema, path, name, depth, status)
    else
      if (schema%namelist) call add_text(schema, path // " = ", status)
      call compile_value(text, schema, name, status)
    end if
  end subroutine compile_member

  !> Write out all maxItems items, with a fork wherever the list may end.
  !> A namelist sets each element by index. A bare list of values would leave
  !> a reader to guess whether "t" or "inf" is one more value or a name.
  recursive subroutine compile_list(text, schema, path, name, depth, status)
    character(len=*), intent(in) :: text, path, name
    type(ft_schema_t), intent(inout) :: schema
    integer, intent(in) :: depth
    type(ft_status_t), intent(inout) :: status
    type(node_t) :: node
    character(len=:), allocatable :: at, ending
    integer(int64) :: least, most
    integer, allocatable :: fork(:)
    integer :: items, last, i, forks

    at = "property """ // name // """"
    call read_node(text, node, status)
    call allow_only(node, [character(len=20) :: "type", "items", "minItems", "maxItems", "title", "description"], &
                    at, status)
    if (.not. ft_is_ok(status)) return
    items = find(node, "items")
    if (items == 0 .or. find(node, "maxItems") == 0) then
      call refuse(status, at // " needs ""items"" and ""maxItems"" for an array")
      return
    end if
    least = 0_int64
    most = 0_int64
    call bound(text, node, "minItems", least, at, status)
    call bound(text, node, "maxItems", most, at, status)
    if (.not. ft_is_ok(status)) return
    if (least < 0_int64 .or. most < max(1_int64, least) .or. most > int(MAX_LIST, int64)) then
      call refuse(status, at // " needs 0 <= minItems <= maxItems and maxItems from 1 to 256")
      return
    end if
    last = node%last(items)
    items = node%first(items)
    if (has_type(text(items:last), "array")) then
      status = ft_status_err(FT_ERR_UNSUPPORTED, "schema: " // at // " is an array of arrays, which is not supported")
      return
    end if

    allocate (fork(int(most)))
    forks = 0
    ending = ""
    if (.not. schema%namelist) call add_text(schema, "[", status)
    do i = 0, int(most)
      ending = "]"
      if (schema%namelist) ending = COUNT_SUFFIX // " = " // decimal(i)
      if (i == int(most)) exit
      if (int(i, int64) >= least) then
        if (schema%namelist) then
          if (i > 0) call add_text(schema, ", ", status)
          call add_text(schema, path, status)
        end if
        call add_segment(schema, SEG_FORK, status)
        if (.not. ft_is_ok(status)) return
        schema%seg(schema%n)%s = ending
        forks = forks + 1
        fork(forks) = schema%n
        ! The first text of an item in a namelist begins with path.
        if (schema%namelist) schema%written = len(path)
      end if
      if (i > 0 .and. .not. (schema%namelist .and. int(i, int64) >= least)) call add_text(schema, ", ", status)
      call compile_member(text(items:last), schema, path // "(" // decimal(i + 1) // ")", name, depth, status)
      if (.not. ft_is_ok(status)) return
    end do
    if (schema%namelist) call add_text(schema, ", " // path, status)
    call add_text(schema, ending, status)
    do i = 1, forks
      schema%seg(fork(i))%next = schema%n + 1
    end do
    schema%fresh = .true.
  end subroutine compile_list

  !> The length of a list goes to a variable of its own.
  subroutine check_count_name(fields, word, status)
    type(node_t), intent(in) :: fields
    character(len=*), intent(in) :: word
    type(ft_status_t), intent(inout) :: status
    integer :: j

    if (len(word) + len(COUNT_SUFFIX) > MAX_NAME) then
      call refuse(status, "property """ // word // """ is too long for a list, whose length goes to a name with _count")
      return
    end if
    do j = 1, fields%n
      if (lower(trim(fields%key(j))) /= lower(word // COUNT_SUFFIX)) cycle
      call refuse(status, "property """ // trim(fields%key(j)) // """ is the name for the length of """ // word // """")
      return
    end do
  end subroutine check_count_name

  pure function decimal(i) result(word)
    integer, intent(in) :: i
    character(len=:), allocatable :: word
    character(len=12) :: buffer
    write (buffer, '(i0)') i
    word = trim(buffer)
  end function decimal

  logical function has_type(text, kind) result(yes)
    character(len=*), intent(in) :: text, kind
    type(node_t) :: node
    type(ft_status_t) :: st
    integer :: k

    yes = .false.
    call read_node(text, node, st)
    if (.not. ft_is_ok(st)) return
    k = find(node, "type")
    if (k > 0) yes = text(node%first(k):node%last(k)) == '"' // kind // '"'
  end function has_type

  subroutine compile_value(text, schema, name, status)
    character(len=*), intent(in) :: text, name
    type(ft_schema_t), intent(inout) :: schema
    type(ft_status_t), intent(inout) :: status
    type(node_t) :: node
    character(len=:), allocatable :: kind, at
    integer(int64) :: lo, hi
    integer :: k

    if (.not. ft_is_ok(status)) return
    at = "property """ // name // """"
    call read_node(text, node, status)
    if (.not. ft_is_ok(status)) return
    k = find(node, "type")
    if (k == 0) then
      call refuse(status, at // " needs ""type""")
      return
    end if
    call plain_string(text(node%first(k):node%last(k)), "type", kind, status)
    if (.not. ft_is_ok(status)) return
    select case (kind)
    case ("string")
      if (find(node, "enum") > 0) then
        call allow_only(node, [character(len=20) :: "type", "enum", "title", "description"], at, status)
        call compile_enum(text, node, schema, .true., at, status)
        return
      end if
      call allow_only(node, [character(len=20) :: "type", "minLength", "maxLength", "title", "description"], at, status)
      lo = 0_int64
      hi = int(DEFAULT_STRING, int64)
      call bound(text, node, "minLength", lo, at, status)
      hi = max(hi, lo)
      call bound(text, node, "maxLength", hi, at, status)
      if (.not. ft_is_ok(status)) return
      if (lo < 0_int64 .or. hi < lo .or. hi > int(MAX_STRING, int64)) then
        call refuse(status, at // " needs 0 <= minLength <= maxLength <= 65536")
        return
      end if
      call add_segment(schema, SEG_STRING, status)
    case ("integer")
      if (find(node, "enum") > 0) then
        call allow_only(node, [character(len=20) :: "type", "enum", "title", "description"], at, status)
        call compile_enum(text, node, schema, .false., at, status)
        return
      end if
      call allow_only(node, [character(len=20) :: "type", "minimum", "maximum", "title", "description"], at, status)
      hi = merge(NML_INT, JSON_INT, schema%namelist)
      lo = -hi
      call bound(text, node, "minimum", lo, at, status)
      call bound(text, node, "maximum", hi, at, status)
      if (.not. ft_is_ok(status)) return
      if (hi < lo .and. (find(node, "minimum") == 0 .or. find(node, "maximum") == 0)) then
        call refuse(status, at // " needs both minimum and maximum, because one is outside the default range")
        return
      else if (hi < lo) then
        call refuse(status, at // " has minimum above maximum")
        return
      end if
      call add_segment(schema, SEG_INTEGER, status)
    case ("number")
      call allow_only(node, [character(len=20) :: "type", "title", "description"], at, status)
      if (.not. ft_is_ok(status)) return
      lo = 0_int64
      hi = 0_int64
      call add_segment(schema, SEG_NUMBER, status)
    case ("boolean")
      call allow_only(node, [character(len=20) :: "type", "title", "description"], at, status)
      if (.not. ft_is_ok(status)) return
      lo = 0_int64
      hi = 0_int64
      call add_segment(schema, SEG_CHOICE, status)
      if (.not. ft_is_ok(status)) return
      allocate (schema%seg(schema%n)%items(2))
      if (schema%namelist) then
        schema%seg(schema%n)%items(1)%s = ".true."
        schema%seg(schema%n)%items(2)%s = ".false."
      else
        schema%seg(schema%n)%items(1)%s = "true"
        schema%seg(schema%n)%items(2)%s = "false"
      end if
    case default
      status = ft_status_err(FT_ERR_UNSUPPORTED, "schema: " // at // " has unsupported type """ // kind // """")
      return
    end select
    if (.not. ft_is_ok(status)) return
    schema%seg(schema%n)%lo = lo
    schema%seg(schema%n)%hi = hi
  end subroutine compile_value

  subroutine compile_enum(text, node, schema, strings, at, status)
    character(len=*), intent(in) :: text, at
    type(node_t), intent(in) :: node
    type(ft_schema_t), intent(inout) :: schema
    logical, intent(in) :: strings
    type(ft_status_t), intent(inout) :: status
    type(text_t) :: item(MAX_ITEMS)
    character(len=:), allocatable :: word
    integer(int64) :: number
    integer :: p, first, n, i, k
    logical :: ok

    if (.not. ft_is_ok(status)) return
    p = node%first(find(node, "enum"))
    if (text(p:p) /= "[") then
      call refuse(status, at // " needs an array for enum")
      return
    end if
    p = p + 1
    n = 0
    do
      call skip_space(text, p)
      if (text(p:p) == "]") exit
      first = p
      call skip_value(text, p, 0, status)
      if (.not. ft_is_ok(status)) return
      if (n == MAX_ITEMS) then
        status = ft_status_err(FT_ERR_LIMIT, "schema: " // at // " has more than 64 enum values")
        return
      end if
      n = n + 1
      if (strings) then
        call plain_string(text(first:p - 1), "enum", word, status)
        if (.not. ft_is_ok(status)) return
        if (schema%namelist) then
          item(n)%s = "'"
          do k = 1, len(word)
            item(n)%s = item(n)%s // word(k:k)
            if (word(k:k) == "'") item(n)%s = item(n)%s // "'"
          end do
          item(n)%s = item(n)%s // "'"
        else
          item(n)%s = '"' // word // '"'
        end if
      else
        call to_integer(text(first:p - 1), number, ok)
        if (.not. ok) then
          call refuse(status, at // " needs integers of up to 18 digits in enum")
          return
        end if
        item(n)%s = text(first:p - 1)
      end if
      do i = 1, n - 1
        if (item(i)%s == item(n)%s .and. len(item(i)%s) == len(item(n)%s)) then
          call refuse(status, at // " repeats an enum value")
          return
        end if
      end do
      call skip_space(text, p)
      if (text(p:p) == ",") p = p + 1
    end do
    if (n == 0) then
      call refuse(status, at // " has an empty enum")
      return
    end if
    call add_segment(schema, SEG_CHOICE, status)
    if (.not. ft_is_ok(status)) return
    allocate (schema%seg(schema%n)%items(n))
    do i = 1, n
      schema%seg(schema%n)%items(i)%s = item(i)%s
    end do
  end subroutine compile_enum

  subroutine bound(text, node, key, value, at, status)
    character(len=*), intent(in) :: text, key, at
    type(node_t), intent(in) :: node
    integer(int64), intent(inout) :: value
    type(ft_status_t), intent(inout) :: status
    integer(int64) :: number
    integer :: k
    logical :: ok

    if (.not. ft_is_ok(status)) return
    k = find(node, key)
    if (k == 0) return
    call to_integer(text(node%first(k):node%last(k)), number, ok)
    if (ok) then
      value = number
    else
      call refuse(status, at // " needs an integer of up to 18 digits for " // key)
    end if
  end subroutine bound

  !> A JSON integer in canonical form.
  pure subroutine to_integer(word, value, ok)
    character(len=*), intent(in) :: word
    integer(int64), intent(out) :: value
    logical, intent(out) :: ok
    integer :: i, first

    value = 0_int64
    first = 1
    if (word(1:1) == "-") first = 2
    ok = len(word) >= first .and. len(word) - first < 18
    if (ok) ok = verify(word(first:), DIGITS) == 0
    if (ok) ok = word(first:first) /= "0" .or. len(word) == 1
    if (.not. ok) return
    do i = first, len(word)
      value = 10_int64 * value + int(index(DIGITS, word(i:i)) - 1, int64)
    end do
    if (first == 2) value = -value
  end subroutine to_integer

  subroutine allow_only(node, keys, at, status)
    type(node_t), intent(in) :: node
    character(len=*), intent(in) :: keys(:), at
    type(ft_status_t), intent(inout) :: status
    integer :: i, j
    logical :: known

    if (.not. ft_is_ok(status)) return
    do i = 1, node%n
      known = .false.
      do j = 1, size(keys)
        if (node%key(i) == keys(j)) known = .true.
      end do
      if (.not. known) then
        status = ft_status_err(FT_ERR_UNSUPPORTED, "schema: keyword """ // trim(node%key(i)) // &
                               """ is not supported for " // at)
        return
      end if
    end do
  end subroutine allow_only

  pure integer function find(node, key) result(k)
    type(node_t), intent(in) :: node
    character(len=*), intent(in) :: key
    do k = 1, node%n
      if (node%key(k) == key) return
    end do
    k = 0
  end function find

  !> List the members of one object. The text was checked by skip_value.
  subroutine read_node(text, node, status)
    character(len=*), intent(in) :: text
    type(node_t), intent(out) :: node
    type(ft_status_t), intent(out) :: status
    character(len=:), allocatable :: word
    integer :: p, first

    status = ft_status_ok()
    if (text(1:1) /= "{") then
      call refuse(status, "expected an object")
      return
    end if
    p = 2
    do
      call skip_space(text, p)
      if (text(p:p) == "}") return
      first = p
      call skip_value(text, p, 0, status)
      if (.not. ft_is_ok(status)) return
      call plain_string(text(first:p - 1), "a name", word, status)
      if (.not. ft_is_ok(status)) return
      if (len(word) == 0 .or. len(word) > MAX_NAME .or. len_trim(word) /= len(word)) then
        call refuse(status, "names need 1 to 63 bytes and no trailing space")
        return
      end if
      if (find(node, word) > 0) then
        call refuse(status, "the name """ // word // """ appears twice")
        return
      end if
      if (node%n == MAX_KEYS) then
        status = ft_status_err(FT_ERR_LIMIT, "schema: an object has more than 64 members")
        return
      end if
      call skip_space(text, p)
      p = p + 1
      call skip_space(text, p)
      node%n = node%n + 1
      node%key(node%n) = word
      node%first(node%n) = p
      call skip_value(text, p, 0, status)
      if (.not. ft_is_ok(status)) return
      node%last(node%n) = p - 1
      call skip_space(text, p)
      if (text(p:p) == ",") p = p + 1
    end do
  end subroutine read_node

  !> The contents of a string that needs no escapes.
  subroutine plain_string(text, what, word, status)
    character(len=*), intent(in) :: text, what
    character(len=:), allocatable, intent(out) :: word
    type(ft_status_t), intent(inout) :: status

    word = ""
    if (text(1:1) /= '"') then
      call refuse(status, what // " must be a string")
    else if (index(text, achar(92)) > 0) then
      call refuse(status, what // " must not contain a backslash")
    else
      word = text(2:len(text) - 1)
      ! Fortran ignores trailing blanks when it compares names.
      if (what /= "enum" .and. len_trim(word) /= len(word)) call refuse(status, what // " must not end with a space")
    end if
  end subroutine plain_string

  pure subroutine skip_space(text, p)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: p
    do while (p <= len(text))
      if (index(" " // achar(9) // achar(10) // achar(13), text(p:p)) == 0) return
      p = p + 1
    end do
  end subroutine skip_space

  !> Move p past one JSON value and check its syntax.
  recursive subroutine skip_value(text, p, depth, status)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: p
    integer, intent(in) :: depth
    type(ft_status_t), intent(inout) :: status
    character(len=1) :: open_mark
    integer :: first

    status = ft_status_ok()
    if (depth > MAX_SKIP_DEPTH) then
      status = ft_status_err(FT_ERR_LIMIT, "schema nests too deeply")
      return
    end if
    if (p > len(text)) then
      call refuse(status, "ends too early")
      return
    end if
    open_mark = text(p:p)
    select case (open_mark)
    case ('"')
      call skip_string(text, p, status)
    case ("{", "[")
      p = p + 1
      call skip_space(text, p)
      if (p <= len(text)) then
        if (text(p:p) == merge("}", "]", open_mark == "{")) then
          p = p + 1
          return
        end if
      end if
      do
        if (open_mark == "{") then
          call skip_string(text, p, status)
          if (.not. ft_is_ok(status)) return
          call skip_space(text, p)
          if (.not. at_mark(text, p, ":")) then
            call refuse(status, "expected a colon")
            return
          end if
          p = p + 1
          call skip_space(text, p)
        end if
        call skip_value(text, p, depth + 1, status)
        if (.not. ft_is_ok(status)) return
        call skip_space(text, p)
        if (at_mark(text, p, merge("}", "]", open_mark == "{"))) then
          p = p + 1
          return
        end if
        if (.not. at_mark(text, p, ",")) then
          call refuse(status, "expected a comma or a closing bracket")
          return
        end if
        p = p + 1
        call skip_space(text, p)
      end do
    case default
      first = p
      do while (p <= len(text))
        if (index(LETTERS // DIGITS // "+-.", text(p:p)) == 0) exit
        p = p + 1
      end do
      if (.not. is_scalar(text(first:p - 1))) call refuse(status, "expected a JSON value")
    end select
  end subroutine skip_value

  pure logical function at_mark(text, p, mark) result(yes)
    character(len=*), intent(in) :: text, mark
    integer, intent(in) :: p
    yes = p <= len(text)
    if (yes) yes = text(p:p) == mark
  end function at_mark

  !> Loose on number syntax, because every number a schema may hold is read
  !> again by to_integer.
  pure logical function is_scalar(word) result(yes)
    character(len=*), intent(in) :: word
    yes = word == "true" .or. word == "false" .or. word == "null"
    if (.not. yes) yes = scan(word, DIGITS) > 0 .and. verify(word, DIGITS // "+-.eE") == 0
  end function is_scalar

  subroutine skip_string(text, p, status)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: p
    type(ft_status_t), intent(inout) :: status
    integer :: need, lo, hi, left
    logical :: ok

    ok = at_mark(text, p, '"')
    if (.not. ok) then
      call refuse(status, "expected a string")
      return
    end if
    need = 0
    lo = 128
    hi = 191
    p = p + 1
    do while (p <= len(text))
      if (need == 0 .and. text(p:p) == '"') then
        p = p + 1
        return
      end if
      if (need == 0 .and. text(p:p) == achar(92)) then
        p = p + 1
        if (p > len(text)) exit
        if (text(p:p) == "u") then
          do left = 1, 4
            p = p + 1
            if (p > len(text)) exit
            if (index(DIGITS // "abcdefABCDEF", text(p:p)) == 0) ok = .false.
          end do
          if (p > len(text)) exit
        else if (index('"/bfnrt' // achar(92), text(p:p)) == 0) then
          ok = .false.
        end if
      else
        call ft_utf8_next(text(p:p), need, lo, hi, ok)
        if (iachar(text(p:p)) < 32) ok = .false.
      end if
      if (.not. ok) then
        call refuse(status, "a string holds a byte or escape that JSON does not allow")
        return
      end if
      p = p + 1
    end do
    call refuse(status, "a string is not closed")
  end subroutine skip_string

  pure logical function is_identifier(word) result(yes)
    character(len=*), intent(in) :: word
    yes = len(word) >= 1 .and. len(word) <= MAX_NAME
    if (yes) yes = index(LETTERS, word(1:1)) > 0 .and. verify(word, LETTERS // DIGITS // "_") == 0
  end function is_identifier

  pure function lower(word) result(low)
    character(len=*), intent(in) :: word
    character(len=len(word)) :: low
    integer :: i, k
    low = word
    do i = 1, len(word)
      k = index(LETTERS(27:52), word(i:i))
      if (k > 0) low(i:i) = LETTERS(k:k)
    end do
  end function lower

end module ft_schema
