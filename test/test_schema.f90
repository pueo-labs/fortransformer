!> Constrained output. Small languages are listed in full by separate code and
!> compared with the automaton at every byte. Larger ones are sampled, then read
!> back with a small JSON parser and the compiler's own namelist reader.
program test_schema
  use fortransformer
  use ft_utf8, only: ft_utf8_next, ft_utf8_decode_strict
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf
  use ft_gguf, only: GGML_TYPE_F32
  implicit none
  character(len=*), parameter :: Q = '"', BS = achar(92), LF = achar(10)
  character(len=*), parameter :: gguf = "test_schema.tmp.gguf", nml = "test_schema.tmp.nml"
  type :: line_t
    character(len=:), allocatable :: s
  end type line_t
  integer :: failed = 0

  call wipe(gguf)
  call wipe(nml)
  call utf8_is_exact()
  call json_matches_parser()
  call json_known_cases()
  call integers_are_exact()
  call strings_are_exact()
  call choices_are_exact()
  call numbers_by_case()
  call layouts()
  call refusals()
  call random_outputs_parse()
  call model_runs()
  call wipe(gguf)
  call wipe(nml)
  if (failed > 0) error stop 1
  print '(a)', "schema checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    if (failed <= 40) print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe(name)
    character(len=*), intent(in) :: name
    integer :: u, ios
    open (newunit=u, file=name, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  !> Exactly 1,112,064 sequences are characters: every code point except the
  !> 2,048 surrogates.
  subroutine utf8_is_exact()
    integer :: found, longest
    found = 0
    longest = 0
    call utf8_walk("", 0, 128, 191, found, longest)
    call check(found == 1112064, "UTF-8 sequence count")
    call check(longest == 4, "UTF-8 longest sequence")
  end subroutine utf8_is_exact

  recursive subroutine utf8_walk(text, need, lo, hi, found, longest)
    character(len=*), intent(in) :: text
    integer, intent(in) :: need, lo, hi
    integer, intent(inout) :: found, longest
    integer :: b, n, l, h
    integer(int32) :: point, step
    logical :: ok

    do b = 0, 255
      n = need
      l = lo
      h = hi
      call ft_utf8_next(char(b), n, l, h, ok)
      if (.not. ok) cycle
      if (n == 0) then
        call ft_utf8_decode_strict(text // char(b), 1, point, step, ok)
        if (ok .and. int(step) == len(text) + 1) found = found + 1
        longest = max(longest, len(text) + 1)
      else if (len(text) < 4) then
        call utf8_walk(text // char(b), n, l, h, found, longest)
      end if
    end do
  end subroutine utf8_walk

  ! ------------------------------------------------------------------- JSON

  !> Every string of up to five symbols after each opening, about 1.7 million
  !> texts, gets the same verdict from the automaton and a recursive parser.
  subroutine json_matches_parser()
    character(len=*), parameter :: symbols = '{}[],:"-.e01 '
    character(len=5) :: tail
    character(len=8) :: starts(4)
    character(len=:), allocatable :: text
    integer :: k, n, i, code, rest, bad, valid
    logical :: a, b

    starts = [character(len=8) :: '{', '{"":', '{"":[', '{"":1']
    bad = 0
    valid = 0
    do k = 1, size(starts)
      do n = 0, 5
        do code = 0, len(symbols)**n - 1
          rest = code
          do i = 1, n
            tail(i:i) = symbols(mod(rest, len(symbols)) + 1:mod(rest, len(symbols)) + 1)
            rest = rest / len(symbols)
          end do
          text = trim(starts(k)) // tail(1:n)
          a = whole_json(text)
          b = parses(text)
          if (b) valid = valid + 1
          if (a .neqv. b) then
            bad = bad + 1
            if (bad < 5) print '(3a,2l2)', "  differs: ", text, " ", a, b
          end if
        end do
      end do
    end do
    call check(bad == 0, "JSON automaton differs from the parser")
    call check(valid > 100, "JSON comparison saw valid objects")
    print '(a,i0,a)', "JSON comparison saw ", valid, " valid objects"
  end subroutine json_matches_parser

  logical function whole_json(text) result(yes)
    character(len=*), intent(in) :: text
    type(ft_json_fsm_t) :: fsm
    call ft_json_fsm_init(fsm)
    call ft_json_fsm_step(fsm, text, yes)
    yes = yes .and. ft_json_fsm_is_done(fsm)
  end function whole_json

  !> A complete JSON object with nothing but space after it.
  logical function parses(text) result(yes)
    character(len=*), intent(in) :: text
    integer :: p
    yes = len(text) > 0
    if (.not. yes) return
    p = 1
    call parse_space(text, p)
    yes = peek(text, p) == "{"
    if (yes) call parse_value(text, p, yes)
    call parse_space(text, p)
    yes = yes .and. p == len(text) + 1
  end function parses

  character(len=1) function peek(text, p) result(ch)
    character(len=*), intent(in) :: text
    integer, intent(in) :: p
    ch = achar(0)
    if (p <= len(text)) ch = text(p:p)
  end function peek

  subroutine parse_space(text, p)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: p
    do while (scan(peek(text, p), " " // achar(9) // LF // achar(13)) == 1)
      p = p + 1
    end do
  end subroutine parse_space

  recursive subroutine parse_value(text, p, ok)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: p
    logical, intent(out) :: ok
    character(len=1) :: mark
    integer :: first

    mark = peek(text, p)
    ok = .true.
    select case (mark)
    case (Q)
      call parse_string(text, p, ok)
    case ("{", "[")
      p = p + 1
      call parse_space(text, p)
      if (peek(text, p) == merge("}", "]", mark == "{")) then
        p = p + 1
        return
      end if
      do
        call parse_space(text, p)
        if (mark == "{") then
          call parse_string(text, p, ok)
          if (.not. ok) return
          call parse_space(text, p)
          ok = peek(text, p) == ":"
          if (.not. ok) return
          p = p + 1
          call parse_space(text, p)
        end if
        call parse_value(text, p, ok)
        if (.not. ok) return
        call parse_space(text, p)
        p = p + 1
        if (peek(text, p - 1) == merge("}", "]", mark == "{")) return
        ok = peek(text, p - 1) == ","
        if (.not. ok) return
      end do
    case ("t")
      ok = index(text(p:), "true") == 1
      p = p + 4
    case ("f")
      ok = index(text(p:), "false") == 1
      p = p + 5
    case ("n")
      ok = index(text(p:), "null") == 1
      p = p + 4
    case default
      if (mark == "-") p = p + 1
      first = p
      call parse_digits(text, p, ok)
      if (ok .and. peek(text, first) == "0") ok = p == first + 1
      if (ok .and. peek(text, p) == ".") then
        p = p + 1
        call parse_digits(text, p, ok)
      end if
      if (ok .and. scan(peek(text, p), "eE") == 1) then
        p = p + 1
        if (scan(peek(text, p), "+-") == 1) p = p + 1
        call parse_digits(text, p, ok)
      end if
    end select
  end subroutine parse_value

  subroutine parse_digits(text, p, ok)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: p
    logical, intent(out) :: ok
    ok = scan(peek(text, p), "0123456789") == 1
    do while (scan(peek(text, p), "0123456789") == 1)
      p = p + 1
    end do
  end subroutine parse_digits

  subroutine parse_string(text, p, ok)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: p
    logical, intent(out) :: ok
    integer :: first, k
    integer(int32) :: point, step

    ok = peek(text, p) == Q
    if (.not. ok) return
    p = p + 1
    first = p
    do
      ok = p <= len(text)
      if (ok) ok = iachar(text(p:p)) >= 32
      if (.not. ok) return
      if (text(p:p) == Q) exit
      if (text(p:p) == BS) then
        p = p + 1
        if (peek(text, p) == "u") then
          ok = p + 4 <= len(text)
          if (ok) ok = verify(text(p + 1:p + 4), "0123456789abcdefABCDEF") == 0
          p = p + 4
        else
          ok = scan(peek(text, p), '"/bfnrt' // BS) == 1
        end if
        if (.not. ok) return
      end if
      p = p + 1
    end do
    k = first
    do while (k < p)
      call ft_utf8_decode_strict(text(1:p - 1), k, point, step, ok)
      if (.not. ok) return
      k = k + int(step)
    end do
    p = p + 1
  end subroutine parse_string

  subroutine json_known_cases()
    type(ft_json_fsm_t) :: fsm
    integer :: cut
    logical :: ok
    character(len=*), parameter :: good = '{"a":[true,false,null,-0.5e+10,{"b":"' // BS // 'u00e9' // BS // 'n"}],"":0}'

    call check(whole_json(good), "nested object accepted")
    call check(whole_json(" {} " // LF), "space around an object")
    ! Each prefix is accepted, and none is complete before the last byte.
    do cut = 1, len(good) - 1
      call ft_json_fsm_init(fsm)
      call ft_json_fsm_step(fsm, good(1:cut), ok)
      call check(ok .and. .not. ft_json_fsm_is_done(fsm), "prefix " // good(1:cut))
      call ft_json_fsm_step(fsm, good(cut + 1:), ok)
      call check(ok .and. ft_json_fsm_is_done(fsm), "rest " // good(cut + 1:))
    end do
    ! Accepted before the checker followed the grammar.
    call check(.not. whole_json('{,:}'), "bare separators")
    call check(.not. whole_json('{"a" "b"}'), "missing colon")
    call check(.not. whole_json('{"a":tre}'), "misspelled literal")
    call check(.not. whole_json('{"a":1,}'), "trailing comma")
    call check(.not. whole_json('{"a":"' // BS // 'u12"}'), "short escape")
    call check(.not. whole_json('{"a":--1.e}'), "malformed number")
    call check(.not. whole_json('{"a":[{]}}'), "crossed brackets")
    call check(.not. whole_json('{"a":"' // char(192) // char(128) // '"}'), "overlong UTF-8")
    call check(.not. whole_json('{"a":"' // char(195) // '"}'), "cut UTF-8")
    call check(whole_json(repeat('{"a":', 15) // "{}" // repeat("}", 15)), "depth 16")
    call check(.not. whole_json(repeat('{"a":', 16) // "{}" // repeat("}", 16)), "depth 17")
  end subroutine json_known_cases

  ! ------------------------------------------------------ complete languages

  subroutine compile(text, schema, namelist)
    character(len=*), intent(in) :: text
    type(ft_schema_t), intent(out) :: schema
    logical, intent(in) :: namelist
    type(ft_status_t) :: st
    call ft_schema_compile(text, schema, st, namelist=namelist)
    call check(ft_is_ok(st), "compiles: " // text)
    if (.not. ft_is_ok(st)) print '(a)', st%message
  end subroutine compile

  !> Compare the automaton with the full list of outputs at every reachable
  !> prefix and every possible next byte.
  subroutine same_language(schema, lines, alphabet, what)
    type(ft_schema_t), intent(in) :: schema
    type(line_t), intent(in) :: lines(:)
    character(len=*), intent(in) :: alphabet, what
    type(ft_schema_state_t) :: start
    integer :: bad, ends
    integer, allocatable :: all(:)
    integer :: i

    bad = 0
    ends = 0
    all = [(i, i=1, size(lines))]
    call walk(schema, start, lines, all, 0, alphabet, bad, ends)
    call check(bad == 0, what // ": a byte was allowed or refused wrongly")
    call check(ends == size(lines), what // ": number of complete outputs")
  end subroutine same_language

  recursive subroutine walk(schema, state, lines, live, n, alphabet, bad, ends)
    type(ft_schema_t), intent(in) :: schema
    type(ft_schema_state_t), intent(in) :: state
    type(line_t), intent(in) :: lines(:)
    integer, intent(in) :: live(:), n
    character(len=*), intent(in) :: alphabet
    integer, intent(inout) :: bad, ends
    type(ft_schema_state_t) :: next
    integer, allocatable :: kept(:)
    integer :: b, i, m
    logical :: ok

    if (bad > 0) return
    if (ft_schema_is_done(schema, state)) then
      ends = ends + 1
      if (len(lines(live(1))%s) /= n) bad = bad + 1
    end if
    allocate (kept(size(live)))
    do b = 0, 255
      if (len(alphabet) > 0) then
        if (index(alphabet, char(b)) == 0) cycle
      end if
      m = 0
      do i = 1, size(live)
        if (len(lines(live(i))%s) <= n) cycle
        if (lines(live(i))%s(n + 1:n + 1) /= char(b)) cycle
        m = m + 1
        kept(m) = live(i)
      end do
      next = state
      call ft_schema_step(schema, next, char(b), ok)
      if (ok .neqv. m > 0) then
        bad = bad + 1
        print '(3a,i0,a,l1)', "  after ", lines(live(1))%s(1:n), " byte ", b, " allowed ", ok
        return
      end if
      if (ok) call walk(schema, next, lines, kept(1:m), n + 1, alphabet, bad, ends)
    end do
  end subroutine walk

  function decimal(i) result(s)
    integer(int64), intent(in) :: i
    character(len=:), allocatable :: s
    character(len=24) :: w
    write (w, '(i0)') i
    s = trim(w)
  end function decimal

  subroutine integers_are_exact()
    integer(int64), parameter :: bounds(2, 14) = reshape([ &
      -12_int64, 13_int64, 0_int64, 0_int64, 7_int64, 7_int64, -5_int64, -5_int64, &
      10_int64, 10_int64, 95_int64, 1005_int64, -100_int64, -7_int64, -1_int64, 0_int64, &
      0_int64, 1_int64, 99_int64, 100_int64, -1000_int64, -999_int64, 8_int64, 11_int64, &
      999999999999999990_int64, 999999999999999999_int64, &
      -999999999999999999_int64, -999999999999999995_int64], [2, 14])
    type(ft_schema_t) :: schema
    type(line_t), allocatable :: lines(:)
    character(len=:), allocatable :: text
    integer(int64) :: i
    integer :: k, n, target

    do k = 1, size(bounds, 2)
      text = '{"type":"object","properties":{"n":{"type":"integer","minimum":' // &
             decimal(bounds(1, k)) // ',"maximum":' // decimal(bounds(2, k)) // '}}}'
      do target = 0, 1
        call compile(text, schema, target == 1)
        allocate (lines(int(bounds(2, k) - bounds(1, k)) + 1))
        n = 0
        do i = bounds(1, k), bounds(2, k)
          n = n + 1
          if (target == 0) then
            lines(n)%s = '{"n": ' // decimal(i) // '}'
          else
            lines(n)%s = '&result n = ' // decimal(i) // ' /'
          end if
        end do
        call same_language(schema, lines, "", "integer " // decimal(bounds(1, k)))
        deallocate (lines)
      end do
    end do
  end subroutine integers_are_exact

  !> Every string of one or two characters over a small alphabet that holds
  !> plain, escaped, two-byte and three-byte characters, and four-byte
  !> ones. The namelist limit
  !> counts bytes and an apostrophe is written twice.
  subroutine strings_are_exact()
    character(len=*), parameter :: plain = "sztruefal'nb{}[]&=/., :", tails = char(130) // char(169) // char(172)
    character(len=*), parameter :: bytes = plain // Q // BS // LF // char(195) // char(226) // char(240) // tails
    character(len=*), parameter :: text = &
      '{"type":"object","properties":{"s":{"type":"string","minLength":1,"maxLength":2},"z":{"type":"boolean"}}}'
    character(len=4) :: unit(96)
    integer :: width(96), i, j, k, n, units
    type(ft_schema_t) :: schema
    type(line_t), allocatable :: lines(:)

    units = 0
    do i = 1, len(plain)
      call add_unit(unit, width, units, plain(i:i))
    end do
    do i = 1, 3
      call add_unit(unit, width, units, char(195) // tails(i:i))
    end do
    call add_unit(unit, width, units, BS // Q)
    call add_unit(unit, width, units, BS // BS)
    call add_unit(unit, width, units, BS // "/")
    call add_unit(unit, width, units, BS // "b")
    call add_unit(unit, width, units, BS // "f")
    call add_unit(unit, width, units, BS // "n")
    call add_unit(unit, width, units, BS // "r")
    call add_unit(unit, width, units, BS // "t")
    do i = 1, 3
      do j = 1, 3
        call add_unit(unit, width, units, char(226) // tails(i:i) // tails(j:j))
        do k = 2, 3 ! after byte 240 the first tail byte starts at 144
          call add_unit(unit, width, units, char(240) // tails(k:k) // tails(i:i) // tails(j:j))
        end do
      end do
    end do
    allocate (lines(2 * units * (units + 1)))
    n = 0
    do i = 1, units
      call add_pair(lines, n, '{"s": "' // unit(i)(1:width(i)) // '", "z": ', "true}", "false}")
      do j = 1, units
        call add_pair(lines, n, '{"s": "' // unit(i)(1:width(i)) // unit(j)(1:width(j)) // '", "z": ', "true}", "false}")
      end do
    end do
    call compile(text, schema, .false.)
    call same_language(schema, lines(1:n), bytes, "JSON strings")

    units = 0
    do i = 1, len(plain)
      if (plain(i:i) == "'") cycle
      call add_unit(unit, width, units, plain(i:i))
    end do
    call add_unit(unit, width, units, "''")
    call add_unit(unit, width, units, Q)
    call add_unit(unit, width, units, BS)
    n = 0
    do i = 1, units
      call add_pair(lines, n, "&result s = '" // unit(i)(1:width(i)) // "', z = ", ".true. /", ".false. /")
      do j = 1, units
        call add_pair(lines, n, "&result s = '" // unit(i)(1:width(i)) // unit(j)(1:width(j)) // "', z = ", &
                      ".true. /", ".false. /")
      end do
    end do
    do i = 1, 3
      call add_pair(lines, n, "&result s = '" // char(195) // tails(i:i) // "', z = ", ".true. /", ".false. /")
    end do
    call compile(text, schema, .true.)
    call same_language(schema, lines(1:n), bytes, "namelist strings")
  end subroutine strings_are_exact

  subroutine add_unit(unit, width, n, s)
    character(len=4), intent(inout) :: unit(:)
    integer, intent(inout) :: width(:), n
    character(len=*), intent(in) :: s
    n = n + 1
    unit(n) = s
    width(n) = len(s)
  end subroutine add_unit

  subroutine add_pair(lines, n, head, yes, no)
    type(line_t), intent(inout) :: lines(:)
    integer, intent(inout) :: n
    character(len=*), intent(in) :: head, yes, no
    lines(n + 1)%s = head // yes
    lines(n + 2)%s = head // no
    n = n + 2
  end subroutine add_pair

  subroutine choices_are_exact()
    type(ft_schema_t) :: schema
    type(line_t) :: lines(16)
    character(len=2) :: word(4)
    character(len=3) :: number(4)
    integer :: i, j, n
    character(len=*), parameter :: text = '{"type":"object","title":"pick","properties":{' // &
      '"a":{"type":"string","enum":["a","ab","b","it"]},' // &
      '"n":{"type":"integer","enum":[1,12,-1,120]}}}'

    word = [character(len=2) :: "a", "ab", "b", "it"]
    number = [character(len=3) :: "1", "12", "-1", "120"]
    n = 0
    do i = 1, 4
      do j = 1, 4
        n = n + 1
        lines(n)%s = '{"a": "' // trim(word(i)) // '", "n": ' // trim(number(j)) // '}'
      end do
    end do
    call compile(text, schema, .false.)
    call same_language(schema, lines, "", "JSON choices")
    n = 0
    do i = 1, 4
      do j = 1, 4
        n = n + 1
        lines(n)%s = "&pick a = '" // trim(word(i)) // "', n = " // trim(number(j)) // " /"
      end do
    end do
    call compile(text, schema, .true.)
    call same_language(schema, lines, "", "namelist choices")
  end subroutine choices_are_exact

  logical function accepts(schema, text) result(yes)
    type(ft_schema_t), intent(in) :: schema
    character(len=*), intent(in) :: text
    type(ft_schema_state_t) :: state
    call ft_schema_step(schema, state, text, yes)
    yes = yes .and. ft_schema_is_done(schema, state)
  end function accepts

  subroutine numbers_by_case()
    type(ft_schema_t) :: schema
    character(len=24) :: good(12), bad(14)
    integer :: i

    call compile('{"type":"object","properties":{"x":{"type":"number"}}}', schema, .false.)
    good = [character(len=24) :: "0", "-0", "1", "-12", "0.5", "-0.25", "3e8", "3E-8", "1.5e+10", &
            "12345678901234567", "1.2345678901234567", "1e99"]
    bad = [character(len=24) :: "-", "01", "-01", "1.", ".5", "+1", "1e", "1e+", "1e100", "--1", &
           "123456789012345678", "NaN", "1.e5", "0x1"]
    do i = 1, size(good)
      call check(accepts(schema, '{"x": ' // trim(good(i)) // '}'), "number " // good(i))
    end do
    do i = 1, size(bad)
      call check(.not. accepts(schema, '{"x": ' // trim(bad(i)) // '}'), "refuse number " // bad(i))
    end do
  end subroutine numbers_by_case

  subroutine layouts()
    type(ft_schema_t) :: schema
    type(ft_schema_state_t) :: state
    logical :: ok
    character(len=*), parameter :: text = '{"$schema":"x","title":"run_card","description":"d","type":"object",' // &
      '"required":["dt","grid"],"additionalProperties":false,"properties":{"dt":{"type":"number"},' // &
      '"grid":{"type":"object","properties":{"nx":{"type":"integer"},"name":{"type":"string"}}},' // &
      '"ok":{"type":"boolean","description":"done"}}}'

    call compile(text, schema, .false.)
    call check(accepts(schema, '{"dt": 0.1, "grid": {"nx": -4, "name": ""}, "ok": true}'), "JSON layout")
    call check(.not. accepts(schema, '{"dt": 0.1, "grid": {"nx": -4, "name": ""}, "ok": true} '), "text after the end")
    call check(.not. accepts(schema, '{"grid": {"nx": 1, "name": ""}, "dt": 0.1, "ok": true}'), "field order")
    call check(.not. accepts(schema, ''), "empty text")
    call compile(text, schema, .true.)
    call check(accepts(schema, "&run_card dt = 0.1, grid%nx = -4, grid%name = '', ok = .true. /"), "namelist layout")
    call check(accepts(schema, "&run_card dt = 0.1, grid%nx = 2147483647, grid%name = '', ok = .true. /"), "default integer")
    call check(.not. accepts(schema, "&run_card dt = 0.1, grid%nx = 2147483648, grid%name = '', ok = .true. /"), &
               "integer beyond the default kind")
    ! A minimum above the default limit moves the limit.
    call compile('{"type":"object","properties":{"s":{"type":"string","minLength":300}}}', schema, .false.)
    call check(accepts(schema, '{"s": "' // repeat("a", 300) // '"}'), "long minimum length")
    call check(.not. accepts(schema, '{"s": "' // repeat("a", 299) // '"}'), "below a long minimum length")
    ! An uncompiled schema accepts nothing.
    schema = ft_schema_t()
    call ft_schema_step(schema, state, "{", ok)
    call check(.not. ok .and. .not. ft_schema_is_done(schema, state), "uncompiled schema")
  end subroutine layouts

  ! --------------------------------------------------------------- refusals

  subroutine refuses(text, word, namelist)
    character(len=*), intent(in) :: text, word
    logical, intent(in), optional :: namelist
    type(ft_schema_t) :: schema
    type(ft_status_t) :: st
    call ft_schema_compile(text, schema, st, namelist=namelist)
    call check(.not. ft_is_ok(st), "refuses " // text(1:min(len(text), 120)))
    if (ft_is_ok(st)) return
    call check(index(st%message, word) > 0, "message for " // text(1:min(len(text), 120)) // " was " // trim(st%message))
  end subroutine refuses

  function field(body) result(text)
    character(len=*), intent(in) :: body
    character(len=:), allocatable :: text
    text = '{"type":"object","properties":{"f":{' // body // '}}}'
  end function field

  subroutine refusals()
    character(len=*), parameter :: good = &
      '{"type":"object","title":"t","properties":{"a":{"type":"string","enum":["x","y"]},"b":{"type":"integer","minimum":1}}}'
    type(ft_schema_t) :: schema
    type(ft_status_t) :: st
    character(len=:), allocatable :: text
    character(len=12) :: keyword(9)
    integer :: i, b

    keyword = [character(len=12) :: "pattern", "format", "default", "const", "minItems", "oneOf", "$ref", "multipleOf", "examples"]
    do i = 1, size(keyword)
      call refuses(field('"type":"string","' // trim(keyword(i)) // '":1'), trim(keyword(i)))
    end do
    call refuses(field('"type":"number","minimum":0'), "minimum")
    call refuses(field('"type":"integer","exclusiveMinimum":0'), "exclusiveMinimum")
    call refuses(field('"type":"array"'), "array")
    call refuses(field('"type":["string","null"]'), "type")
    call refuses(field('"enum":["a"]'), "type")
    call refuses(field('"type":"string","enum":[]'), "empty")
    call refuses(field('"type":"string","enum":["a","a"]'), "repeats")
    call refuses(field('"type":"string","enum":[1]'), "string")
    call refuses(field('"type":"integer","enum":["1"]'), "integers")
    call refuses(field('"type":"integer","enum":[1.0]'), "integers")
    call refuses(field('"type":"integer","enum":3'), "array")
    call refuses(field('"type":"integer","minimum":5,"maximum":4'), "minimum above")
    call refuses(field('"type":"integer","minimum":1e3'), "18 digits")
    call refuses(field('"type":"integer","maximum":1234567890123456789'), "18 digits")
    call refuses(field('"type":"string","maxLength":-1'), "maxLength")
    call refuses(field('"type":"string","minLength":3,"maxLength":2'), "maxLength")
    call refuses(field('"type":"string","type":"string"'), "twice")
    call refuses('{"type":"object","properties":{}}', "at least one")
    call refuses('{"type":"object"}', "properties")
    call refuses('{"properties":{"a":{"type":"number"}}}', "type")
    call refuses('{"type":"string"}', "object")
    call refuses('{"type":"object","required":["z"],"properties":{"a":{"type":"number"}}}', "unknown property")
    call refuses('{"type":"object","additionalProperties":{},"properties":{"a":{"type":"number"}}}', "additionalProperties")
    call refuses('{"type":"object","properties":{"a b":{"type":"number"}}}', "Fortran name", .true.)
    call refuses('{"type":"object","properties":{"a":{"type":"number"},"A":{"type":"number"}}}', "case", .true.)
    call refuses('{"type":"object","title":"two words","properties":{"a":{"type":"number"}}}', "title", .true.)
    call refuses('{"type":"object","properties":{"result":{"type":"number"}}}', "namelist group", .true.)
    call refuses('{"type":"object","title":"Run","properties":{"rUN":{"type":"number"}}}', "namelist group", .true.)
    call refuses('{"type":"object","properties":{"n":{"type":"integer","minimum":3000000000}}}', "both", .true.)
    call refuses('{"type":"object","required":["a "],"properties":{"a":{"type":"number"}}}', "space")
    call refuses('{"type":"object ","properties":{"a":{"type":"number"}}}', "space")
    call refuses("", "early")
    call refuses("[]", "object")
    call refuses(good // "x", "after")
    call refuses(repeat("[", 100000), "64 KiB")
    call refuses(repeat("[", 5000), "deep")
    text = '{"type":"number"}'
    do i = 1, 9
      text = '{"type":"object","properties":{"a":' // text // '}}'
    end do
    call refuses(text, "8 deep")

    ! Damage at any byte is refused or compiles. It never crashes.
    do i = 1, len(good)
      call ft_schema_compile(good(1:i - 1), schema, st)
      call check(.not. ft_is_ok(st), "cut schema")
      do b = 0, 255, 5
        text = good
        text(i:i) = char(b)
        call ft_schema_compile(text, schema, st, namelist=mod(b, 2) == 0)
      end do
    end do
  end subroutine refusals

  ! ------------------------------------------------- random complete outputs

  subroutine random_outputs_parse()
    character(len=*), parameter :: text = '{"type":"object","title":"run","properties":{' // &
      '"mode":{"type":"string","enum":["it''s","go/no","x"]},"n":{"type":"integer","minimum":-40,"maximum":12345},' // &
      '"big":{"type":"integer"},"x":{"type":"number"},"on":{"type":"boolean"},' // &
      '"note":{"type":"string","maxLength":9},"g":{"type":"object","properties":{"k":{"type":"integer","enum":[2,4,8]}}}}}'
    type(ft_schema_t) :: json, name_list
    type(ft_rng_t) :: rng
    character(len=:), allocatable :: out
    integer :: i

    call compile(text, json, .false.)
    call compile(text, name_list, .true.)
    call ft_rng_seed(rng, 7_int64)
    do i = 1, 2000
      call random_output(json, rng, out)
      call check(parses(out), "random JSON parses: " // out)
      call check(whole_json(out), "random JSON fits the JSON automaton: " // out)
    end do
    do i = 1, 1000
      call random_output(name_list, rng, out)
      call read_back(out)
    end do
  end subroutine random_outputs_parse

  subroutine random_output(schema, rng, out)
    type(ft_schema_t), intent(in) :: schema
    type(ft_rng_t), intent(inout) :: rng
    character(len=:), allocatable, intent(out) :: out
    type(ft_schema_state_t) :: state, next, option(256)
    character(len=1) :: byte(256)
    integer :: b, n, k
    real(real32) :: u
    logical :: ok

    out = ""
    do while (.not. ft_schema_is_done(schema, state))
      n = 0
      do b = 0, 255
        next = state
        call ft_schema_step(schema, next, char(b), ok)
        if (.not. ok) cycle
        n = n + 1
        option(n) = next
        byte(n) = char(b)
      end do
      call check(n > 0, "dead end after " // out)
      if (n == 0) return
      call ft_rng_uniform_f32(rng, u)
      k = min(n, 1 + int(u * real(n, real32)))
      state = option(k)
      out = out // byte(k)
    end do
  end subroutine random_output

  subroutine read_back(out)
    character(len=*), intent(in) :: out
    type :: grid_t
      integer :: k = 0
    end type grid_t
    character(len=5) :: mode
    character(len=9) :: note
    character(len=:), allocatable :: expected
    integer :: n, big, u, ios, p
    real(real64) :: x, again
    logical :: on
    type(grid_t) :: g
    namelist /run/ mode, n, big, x, on, note, g

    open (newunit=u, file=nml, access="stream", form="unformatted", status="replace")
    write (u) out // LF
    close (u)
    mode = "?"
    note = "?"
    n = -99
    big = 0
    x = huge(x)
    on = .false.
    open (newunit=u, file=nml, status="old", action="read")
    read (u, nml=run, iostat=ios)
    close (u, status="delete")
    call check(ios == 0, "namelist reads: " // out)
    if (ios /= 0) return
    call check(mode == "it's" .or. mode == "go/no" .or. mode == "x", "namelist choice: " // out)
    call check(n >= -40 .and. n <= 12345, "namelist range: " // out)
    call check(g%k == 2 .or. g%k == 4 .or. g%k == 8, "namelist nested field: " // out)
    call check(abs(x) < huge(x), "namelist real: " // out)
    ! The text between the quotes, with doubled apostrophes undone.
    p = index(out, "note = '") + 8
    expected = ""
    do
      if (out(p:p) == "'") then
        if (out(p + 1:p + 1) /= "'") exit
        p = p + 1
      end if
      expected = expected // out(p:p)
      p = p + 1
    end do
    call check(note == expected, "namelist string: " // out)
    call check(len(expected) <= len(note), "namelist string length: " // out)
    call check(on .eqv. index(out, ", on = .true.,") > 0, "namelist logical: " // out)
    call check(index(out, "&run mode = '" // doubled(trim(mode)) // "', n = " // decimal(int(n, int64)) // &
               ", big = ") == 1, "namelist choice and integer: " // out)
    call check(index(out, ", big = " // decimal(int(big, int64)) // ", x = ") > 0, "namelist default integer: " // out)
    call check(index(out, ", g%k = " // decimal(int(g%k, int64)) // " /") > 0, "namelist nested integer: " // out)
    p = index(out, ", x = ") + 6
    read (out(p:p + index(out(p:), ",") - 2), *, iostat=ios) again
    call check(ios == 0 .and. abs(again - x) <= 0.0_real64, "namelist real value: " // out)
  end subroutine read_back

  function doubled(s) result(d)
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: d
    integer :: i
    d = ""
    do i = 1, len(s)
      d = d // s(i:i)
      if (s(i:i) == "'") d = d // "'"
    end do
  end function doubled

  ! ------------------------------------------------------------ whole models

  subroutine model_runs()
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t), allocatable :: kv
    type(ft_workspace_t), allocatable :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_schema_t) :: schema
    type(ft_json_fsm_t) :: fsm
    type(ft_status_t) :: st
    type(ft_gen_stats_t) :: stats
    integer(int32), allocatable :: ids(:)
    integer(int32) :: prompt(3)
    character(len=:), allocatable :: out, again, piece
    integer :: seed, i, finished, target
    logical :: ok
    character(len=*), parameter :: text = '{"type":"object","properties":{' // &
      '"a":{"type":"string","enum":["hello","help"]},"n":{"type":"integer","minimum":3,"maximum":40},' // &
      '"s":{"type":"string","maxLength":6}}}'

    allocate (model, kv, ws)
    prompt = [5_int32, 7_int32, 9_int32]
    call ft_gen_synthetic_moe_gguf(gguf, "olmoe", 1, 32, 4, 4, 16, 2, 1, 128, GGML_TYPE_F32, .true., st)
    call check(ft_is_ok(st), "fixture")
    call ft_model_load(gguf, model, st)
    call check(ft_is_ok(st), "load")
    if (.not. ft_is_ok(st)) return
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 128, st)
    call ft_workspace_init(ws, model%hp, st, max_ctx=128)
    sp = ft_sampler_default()
    do target = 0, 1
      call compile(text, schema, target == 1)
      do seed = 0, 15
        sp%temperature = 0.25_real32 * real(seed, real32)
        call ft_rng_seed(rng, int(seed, int64))
        call ft_kv_cache_reset(kv)
        call ft_generate_schema_constrained(model, kv, ws, prompt, 100, sp, rng, schema, ids, out, st, gen_stats=stats)
        call check(ft_is_ok(st), "schema generation: " // st%message)
        call check(accepts(schema, out), "schema output: " // out)
        if (target == 0) call check(parses(out), "schema output parses: " // out)
        call check(stats%n_generated == size(ids) .and. stats%n_prompt == 3, "generation counts")
        again = ""
        do i = 1, size(ids)
          call check(.not. ft_tokenizer_is_eog(model%tok, ids(i)), "no end token")
          call ft_tokenizer_token_bytes(model%tok, ids(i), piece, st)
          again = again // piece
        end do
        call check(again == out, "tokens spell the output")
      end do
    end do

    ! Too few tokens is an error, and the unfinished text comes back with it.
    call ft_kv_cache_reset(kv)
    call ft_generate_schema_constrained(model, kv, ws, prompt, 4, sp, rng, schema, ids, out, st)
    call check(.not. ft_is_ok(st) .and. size(ids) == 4 .and. len(out) >= 4, "cut output is an error")

    ! Free-form objects either finish and parse, or report the limit.
    finished = 0
    do seed = 1, 60
      sp%temperature = 0.5_real32 * real(mod(seed, 5), real32)
      call ft_rng_seed(rng, int(seed, int64))
      call ft_kv_cache_reset(kv)
      call ft_generate_json_constrained(model, kv, ws, prompt, 60, sp, rng, ids, out, st)
      call ft_json_fsm_init(fsm)
      call ft_json_fsm_step(fsm, out, ok)
      call check(ok, "JSON prefix: " // out)
      call check(index(out, repeat(" ", 41)) == 0, "blanks are limited")
      call check(ft_is_ok(st) .eqv. parses(out), "JSON status matches the text: " // out)
      if (ft_is_ok(st)) finished = finished + 1
    end do
    call check(finished > 0, "some free-form objects finish")
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine model_runs

end program test_schema
