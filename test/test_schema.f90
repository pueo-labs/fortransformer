!> Constrained output. Small languages are listed in full by separate code and
!> compared with the automaton at every byte. Larger ones are sampled, then read
!> back with a small JSON parser and the compiler's own namelist reader.
program test_schema
  use fortransformer
  use ft_utf8, only: ft_utf8_next, ft_utf8_decode_strict
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf, ft_gen_synthetic_llama_f32_gguf, &
                            ft_gen_synthetic_qwen35_gguf
  use ft_gguf, only: GGML_TYPE_F32
  implicit none
  character(len=*), parameter :: Q = '"', BS = achar(92), LF = achar(10)
  character(len=*), parameter :: gguf = "test_schema.tmp.gguf", nml = "test_schema.tmp.nml", &
                                 gguf_llama = "test_schema_llama.tmp.gguf", &
                                 gguf_q35 = "test_schema_q35.tmp.gguf", &
                                 kv_snap = "test_schema_kv.tmp"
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
  call lists_are_exact()
  call lists_read_back()
  call numbers_by_case()
  call layouts()
  call refusals()
  call random_outputs_parse()
  call model_runs()
  call cached_prefix_and_table()
  call wipe(gguf)
  call wipe(nml)
  call wipe(gguf_llama)
  call wipe(gguf_q35)
  call wipe(kv_snap)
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

  !> Lists of numbers, words, objects and objects that hold lists, against
  !> every output that separate code can build.
  subroutine lists_are_exact()
    character(len=*), parameter :: number = '{"type":"integer","enum":[1,12]}', flag = '{"type":"boolean"}'
    character(len=*), parameter :: pair = '{"type":"object","properties":{"k":' // number // ',"on":' // flag // '}}'
    character(len=*), parameter :: nest = '{"type":"object","properties":{"k":' // number // &
      ',"t":{"type":"array","maxItems":2,"items":' // flag // '}}}'
    character(len=*), parameter :: range = '{"type":"integer","minimum":-1,"maximum":10}'
    type(line_t), allocatable :: item(:), inner(:), lists(:)
    character(len=*), parameter :: list = '"t":{"type":"array","maxItems":2,"items":{"type":"boolean"},"minItems":'
    character(len=*), parameter :: object = '{"type":"object","properties":{'
    character(len=140), parameter :: first(3) = [character(len=140) :: object // list, object // list, &
                                                 object // '"o":' // object // list]
    character(len=60), parameter :: rest(3) = [character(len=60) :: "}}}", '},"k":{"type":"integer","enum":[1]}}}', "}}}}}"]
    character(len=20), parameter :: open_mark(3) = [character(len=20) :: '{"t":', '{"t":', '{"o": {"t":']
    character(len=20), parameter :: close_mark(3) = [character(len=20) :: "}", ', "k": 1}', "}}"]
    character(len=3), parameter :: where(3) = [character(len=3) :: "t", "t", "o%t"]
    integer :: least, i, m

    do least = 0, 3
      call one_list(number, [line_t("1"), line_t("12")], [line_t("a(#) = 1"), line_t("a(#) = 12")], least, 3)
      call one_list(flag, [line_t("true"), line_t("false")], &
                    [line_t("a(#) = .true."), line_t("a(#) = .false.")], least, 3)
    end do
    allocate (item(12), inner(12))
    do i = 1, 12
      item(i)%s = decimal(int(i - 2, int64))
      inner(i)%s = "a(#) = " // decimal(int(i - 2, int64))
    end do
    call one_list(range, item, inner, 0, 2)
    deallocate (item, inner)

    allocate (item(4), inner(4))
    do i = 1, 4
      item(i)%s = '{"k": ' // trim(merge("1 ", "12", i < 3)) // ', "on": ' // trim(merge("true ", "false", mod(i, 2) == 0)) // '}'
      inner(i)%s = 'a(#)%k = ' // trim(merge("1 ", "12", i < 3)) // ', a(#)%on = ' // &
                   trim(merge(".true. ", ".false.", mod(i, 2) == 0))
    end do
    call one_list(pair, item, inner, 0, 3)
    call one_list(pair, item, inner, 2, 2)
    deallocate (item, inner)

    ! Seven inner lists for each of two numbers.
    allocate (item(14), inner(14))
    call all_lists([line_t("true"), line_t("false")], 0, 2, "", lists)
    call check(size(lists) == 7, "inner list count")
    do i = 1, 7
      item(i)%s = '{"k": 1, "t": ' // lists(i)%s // '}'
      item(i + 7)%s = '{"k": 12, "t": ' // lists(i)%s // '}'
    end do
    call all_lists([line_t("a(@)%t(#) = .true."), line_t("a(@)%t(#) = .false.")], 0, 2, "a(@)%t", lists)
    do i = 1, 7
      inner(i)%s = 'a(#)%k = 1, ' // swap(lists(i)%s, "@", "#")
      inner(i + 7)%s = 'a(#)%k = 12, ' // swap(lists(i)%s, "@", "#")
    end do
    call one_list(nest, item, inner, 0, 2)
    deallocate (item, inner)

    ! The first thing in an item is a list, alone, before a field or one level
    ! down. Whether the outer list goes on is then decided inside a name.
    do m = 1, 3
      do least = 0, 1
        call all_lists([line_t("true"), line_t("false")], least, 2, "", lists)
        allocate (item(size(lists)), inner(size(lists)))
        do i = 1, size(lists)
          item(i)%s = trim(open_mark(m)) // ' ' // lists(i)%s // trim(close_mark(m))
        end do
        call all_lists([line_t("a(@)%" // trim(where(m)) // "(#) = .true."), &
                        line_t("a(@)%" // trim(where(m)) // "(#) = .false.")], least, 2, "a(@)%" // trim(where(m)), lists)
        do i = 1, size(lists)
          inner(i)%s = swap(lists(i)%s, "@", "#")
          if (m == 2) inner(i)%s = inner(i)%s // ", a(#)%k = 1"
        end do
        call one_list(trim(first(m)) // decimal(int(least, int64)) // trim(rest(m)), item, inner, 0, 2)
        call one_list(trim(first(m)) // decimal(int(least, int64)) // trim(rest(m)), item, inner, 1, 2)
        deallocate (item, inner)
      end do
    end do
  end subroutine lists_are_exact

  !> The list stands alone, first, last and between two other fields.
  subroutine one_list(items, json, name_list, least, most)
    character(len=*), intent(in) :: items
    type(line_t), intent(in) :: json(:), name_list(:)
    integer, intent(in) :: least, most
    character(len=:), allocatable :: body, text
    type(ft_schema_t) :: schema
    type(line_t), allocatable :: lists(:), lines(:)
    integer :: i, before, after

    body = '"a":{"type":"array","minItems":' // decimal(int(least, int64)) // ',"maxItems":' // &
           decimal(int(most, int64)) // ',"items":' // items // '}'
    do before = 0, 1
      do after = 0, 1
        text = '{"type":"object","properties":{'
        if (before == 1) text = text // '"p":{"type":"integer","enum":[5]},'
        text = text // body
        if (after == 1) text = text // ',"t":{"type":"integer","enum":[6]}'
        text = text // '}}'
        call all_lists(json, least, most, "", lists)
        allocate (lines(size(lists)))
        do i = 1, size(lists)
          lines(i)%s = '{' // repeat('"p": 5, ', before) // '"a": ' // lists(i)%s // repeat(', "t": 6', after) // '}'
        end do
        call compile(text, schema, .false.)
        call same_language(schema, lines, "", "JSON list of " // items)
        call all_lists(name_list, least, most, "a", lists)
        do i = 1, size(lists)
          lines(i)%s = '&result ' // repeat('p = 5, ', before) // lists(i)%s // repeat(', t = 6', after) // ' /'
        end do
        call compile(text, schema, .true.)
        call same_language(schema, lines, "", "namelist list of " // items)
        deallocate (lines)
      end do
    end do
  end subroutine one_list

  !> Every list of least to most items. In an item, # stands for its index.
  !> A blank path means JSON.
  subroutine all_lists(item, least, most, path, lists)
    type(line_t), intent(in) :: item(:)
    integer, intent(in) :: least, most
    character(len=*), intent(in) :: path
    type(line_t), allocatable, intent(out) :: lists(:)
    integer :: n, code, rest, i, total
    character(len=:), allocatable :: s

    total = 0
    do n = least, most
      total = total + size(item)**n
    end do
    allocate (lists(total))
    total = 0
    do n = least, most
      do code = 0, size(item)**n - 1
        rest = code
        s = ""
        do i = 1, n
          if (i > 1) s = s // ", "
          s = s // swap(item(mod(rest, size(item)) + 1)%s, "#", decimal(int(i, int64)))
          rest = rest / size(item)
        end do
        if (len(path) == 0) then
          s = "[" // s // "]"
        else
          if (n > 0) s = s // ", "
          s = s // path // "_count = " // decimal(int(n, int64))
        end if
        total = total + 1
        lists(total)%s = s
      end do
    end do
  end subroutine all_lists

  function swap(s, mark, new) result(out)
    character(len=*), intent(in) :: s, new
    character(len=1), intent(in) :: mark
    character(len=:), allocatable :: out
    integer :: i
    out = ""
    do i = 1, len(s)
      if (s(i:i) == mark) then
        out = out // new
      else
        out = out // s(i:i)
      end if
    end do
  end function swap

  !> The compiler reads each list into an array and its length into a variable.
  !> The text rebuilt from those variables must be the text that was read. The
  !> names after the lists begin like a logical and like an infinity.
  subroutine lists_read_back()
    character(len=*), parameter :: text = '{"type":"object","title":"lists","properties":{' // &
      '"flags":{"type":"array","maxItems":3,"items":{"type":"boolean"}},"t":{"type":"integer","minimum":0,"maximum":9},' // &
      '"x":{"type":"array","maxItems":3,"items":{"type":"number"}},"inf":{"type":"integer","minimum":0,"maximum":9},' // &
      '"tags":{"type":"array","minItems":1,"maxItems":4,"items":{"type":"string","enum":["a","it''s","b, c"]}},' // &
      '"found":{"type":"array","maxItems":3,"items":{"type":"object","properties":{' // &
      '"line":{"type":"integer","minimum":1,"maximum":999},"why":{"type":"array","maxItems":2,"items":{"type":"integer"}}}}},' // &
      '"rows":{"type":"array","maxItems":3,"items":{"type":"object","properties":{"v":{"type":"array","maxItems":2,' // &
      '"items":{"type":"integer","minimum":0,"maximum":99}}}}}}}'
    type :: found_t
      integer :: line = 0
      integer :: why(2) = 0
      integer :: why_count = -1
    end type found_t
    type :: row_t
      integer :: v(2) = 0
      integer :: v_count = -1
    end type row_t
    type(ft_schema_t) :: schema, json
    type(ft_rng_t) :: rng
    character(len=:), allocatable :: out, again
    character(len=4) :: tags(4)
    logical :: flags(3)
    real(real64) :: x(3), value
    integer :: flags_count, x_count, tags_count, found_count, t, inf, u, ios, i, j, k, p
    type(found_t) :: found(3)
    type(row_t) :: rows(3)
    integer :: rows_count, most_rows
    namelist /lists/ flags, flags_count, t, x, x_count, inf, tags, tags_count, found, found_count, rows, rows_count

    call compile(text, schema, .true.)
    call compile(text, json, .false.)
    call ft_rng_seed(rng, 11_int64)
    most_rows = 0
    do i = 1, 500
      call random_output(json, rng, out)
      call check(parses(out), "random JSON lists parse: " // out)
      call random_output(schema, rng, out)
      open (newunit=u, file=nml, access="stream", form="unformatted", status="replace")
      write (u) out // LF
      close (u)
      flags_count = -1
      x_count = -1
      tags_count = -1
      found_count = -1
      found = found_t()
      rows_count = -1
      rows = row_t()
      open (newunit=u, file=nml, status="old", action="read")
      read (u, nml=lists, iostat=ios)
      close (u, status="delete")
      call check(ios == 0, "lists read: " // out)
      if (ios /= 0) cycle
      if (min(flags_count, x_count, tags_count, found_count, rows_count) < 0 .or. &
          max(flags_count, x_count, found_count, rows_count) > 3 &
          .or. tags_count > 4) then
        call check(.false., "list lengths: " // out)
        cycle
      end if
      again = "&lists "
      do j = 1, flags_count
        again = again // "flags(" // decimal(int(j, int64)) // ") = " // trim(merge(".true. ", ".false.", flags(j))) // ", "
      end do
      again = again // "flags_count = " // decimal(int(flags_count, int64)) // ", t = " // decimal(int(t, int64)) // ", "
      do j = 1, x_count
        ! Many texts give one real, so copy the text and compare its value.
        p = len(again) + len("x(1) = ") + 1
        k = p + index(out(p:), ",") - 2
        read (out(p:k), *, iostat=ios) value
        call check(ios == 0 .and. abs(value - x(j)) <= 0.0_real64, "real in a list: " // out)
        again = again // "x(" // decimal(int(j, int64)) // ") = " // out(p:k) // ", "
      end do
      again = again // "x_count = " // decimal(int(x_count, int64)) // ", inf = " // decimal(int(inf, int64)) // ", "
      do j = 1, tags_count
        again = again // "tags(" // decimal(int(j, int64)) // ") = '" // doubled(trim(tags(j))) // "', "
      end do
      again = again // "tags_count = " // decimal(int(tags_count, int64)) // ", "
      do j = 1, found_count
        again = again // "found(" // decimal(int(j, int64)) // ")%line = " // decimal(int(found(j)%line, int64)) // ", "
        do k = 1, found(j)%why_count
          again = again // "found(" // decimal(int(j, int64)) // ")%why(" // decimal(int(k, int64)) // ") = " // &
                  decimal(int(found(j)%why(k), int64)) // ", "
        end do
        again = again // "found(" // decimal(int(j, int64)) // ")%why_count = " // &
                decimal(int(found(j)%why_count, int64)) // ", "
      end do
      again = again // "found_count = " // decimal(int(found_count, int64)) // ", "
      most_rows = max(most_rows, rows_count)
      do j = 1, rows_count
        do k = 1, rows(j)%v_count
          again = again // "rows(" // decimal(int(j, int64)) // ")%v(" // decimal(int(k, int64)) // ") = " // &
                  decimal(int(rows(j)%v(k), int64)) // ", "
        end do
        again = again // "rows(" // decimal(int(j, int64)) // ")%v_count = " // &
                decimal(int(rows(j)%v_count, int64)) // ", "
      end do
      again = again // "rows_count = " // decimal(int(rows_count, int64)) // " /"
      call check(again == out, "lists read back: " // out // " as " // again)
    end do
    call check(most_rows == 3, "random lists of lists reach their full length")
  end subroutine lists_read_back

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
    call list_refusals()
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

  subroutine list_refusals()
    character(len=*), parameter :: list = '"type":"array","items":{"type":"number"}'
    character(len=*), parameter :: ok = '{"type":"array","maxItems":2,"items":{"type":"number"}}'
    character(len=16) :: keyword(5)
    type(ft_schema_t) :: schema
    type(ft_status_t) :: st
    character(len=:), allocatable :: text
    integer :: i, b

    keyword = [character(len=16) :: "uniqueItems", "contains", "prefixItems", "additionalItems", "enum"]
    do i = 1, size(keyword)
      call refuses(field(list // ',"maxItems":2,"' // trim(keyword(i)) // '":1'), trim(keyword(i)))
    end do
    call refuses(field(list), "maxItems")
    call refuses(field('"type":"array","maxItems":2'), "items")
    call refuses(field(list // ',"maxItems":0'), "maxItems")
    call refuses(field(list // ',"maxItems":257'), "256")
    call refuses(field(list // ',"maxItems":2,"minItems":3'), "minItems")
    call refuses(field(list // ',"maxItems":2,"minItems":-1'), "minItems")
    call refuses(field(list // ',"maxItems":2.5'), "maxItems")
    call refuses(field('"type":"array","maxItems":2,"items":true'), "object")
    call refuses(field('"type":"array","maxItems":2,"items":[{"type":"number"}]'), "object")
    call refuses(field('"type":"array","maxItems":2,"items":{"type":"null"}'), "unsupported type")
    call refuses(field('"type":"array","maxItems":2,"items":{"type":"number","minimum":1}'), "minimum")
    call refuses(field('"type":"array","maxItems":2,"items":' // ok), "array of arrays")
    call refuses('{"type":"array","maxItems":2,"items":{"type":"number"}}', "not supported")
    ! A list needs a second name for its length in a namelist.
    call refuses('{"type":"object","properties":{"a":' // ok // ',"A_Count":{"type":"number"}}}', "length", .true.)
    call refuses('{"type":"object","title":"a_COUNT","properties":{"a":' // ok // '}}', "namelist group", .true.)
    call refuses('{"type":"object","properties":{"' // repeat("a", 58) // '":' // ok // '}}', "too long", .true.)
    call ft_schema_compile('{"type":"object","properties":{"a":' // ok // ',"a_count":{"type":"number"}}}', schema, st)
    call check(ft_is_ok(st), "JSON needs no name for the length")
    call ft_schema_compile('{"type":"object","properties":{"' // repeat("a", 57) // '":' // ok // '}}', schema, st, &
                           namelist=.true.)
    call check(ft_is_ok(st), "the longest name of a list")
    ! Lists inside lists multiply, and the total is bounded.
    text = '{"type":"number"}'
    do i = 1, 3
      text = '{"type":"array","maxItems":256,"items":{"type":"object","properties":{"a":' // text // '}}}'
    end do
    call refuses('{"type":"object","properties":{"a":' // text // '}}', "too many")
    call ft_schema_compile('{"type":"object","properties":{"a":{"type":"array","maxItems":256,"items":{"type":"integer"}}}}', &
                           schema, st)
    call check(ft_is_ok(st), "the longest list")
    call check(accepts(schema, '{"a": [' // repeat("7, ", 255) // '7]}'), "256 items")
    call check(.not. accepts(schema, '{"a": [' // repeat("7, ", 256) // '7]}'), "257 items")
    ! Damage at any byte of a list schema is refused or compiles.
    do i = 1, len(ok)
      do b = 0, 255, 5
        text = ok
        text(i:i) = char(b)
        call ft_schema_compile('{"type":"object","properties":{"a":' // text // '}}', schema, st, namelist=mod(b, 2) == 0)
      end do
    end do
  end subroutine list_refusals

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
      '"s":{"type":"string","maxLength":6},"v":{"type":"array","maxItems":3,"items":{"type":"integer","maximum":9,"minimum":0}}}}'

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

  pure logical function same_f32(a, b)
    real(real32), intent(in) :: a(:), b(:)
    same_f32 = size(a) == size(b)
    if (same_f32) same_f32 = all(transfer(a, [0_int32]) == transfer(b, [0_int32]))
  end function same_f32

  pure logical function same_f64(a, b)
    real(real64), intent(in) :: a, b
    same_f64 = (transfer(a, 0_int64) == transfer(b, 0_int64))
  end function same_f64

  !> Verify bit-exact cached-prefix parity for choices, JSON, namelist and
  !> schema across ref/opt/par and F32/F16/Q8_0 caches (plus linear attention),
  !> workspace token-table reuse/invalidation, and invalid start_pos0 refusals.
  subroutine cached_prefix_and_table()
    integer(int32), parameter :: kv_kinds(3) = [FT_KV_F32, FT_KV_F16, FT_KV_Q8_0]
    character(len=*), parameter :: sch_text = '{"type":"object","properties":{' // &
      '"state":{"type":"string","enum":["on","off"]},"n":{"type":"integer","minimum":1,"maximum":9}}}'
    character(len=16), parameter :: ch(4) = [character(len=16) :: "yes", "no", "hello world", "he said"]
    type(ft_model_t), allocatable :: model, model2
    type(ft_kv_cache_t), allocatable :: kv_full, kv_pre, kv_res
    type(ft_workspace_t), allocatable :: ws_full, ws_res
    type(ft_schema_t) :: sch_json, sch_nml
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng_full, rng_res
    type(ft_choice_result_t) :: cf, cr
    type(ft_gen_stats_t) :: sf, sr
    type(ft_status_t) :: st, st_f, st_r
    integer(int32), allocatable :: prompt(:), loaded(:), id_f(:), id_r(:)
    character(len=:), allocatable :: out_f, out_r
    character(len=64) :: id64, bad_id64, rkey
    integer :: ki, mode, cut, target, matched, saved_mark
    logical :: opt, par

    call compile(sch_text, sch_json, .false.)
    call compile(sch_text, sch_nml, .true.)
    id64 = repeat("c", 64)
    bad_id64 = repeat("d", 64)
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32

    allocate (model, model2, kv_full, kv_pre, kv_res, ws_full, ws_res)
    call ft_gen_synthetic_llama_f32_gguf(gguf_llama, 2, 32, 4, 2, 64, 128, .true., .false., st)
    call check(ft_is_ok(st), "llama fixture for cached prefix")
    call ft_model_load(gguf_llama, model, st)
    call check(ft_is_ok(st), "load llama fixture")
    if (.not. ft_is_ok(st)) return

    call ft_tokenizer_encode(model%tok, "he said hello world he said hello world", .true., .false., prompt, st)
    call check(ft_is_ok(st) .and. size(prompt) >= 8, "encode llama prompt")
    cut = size(prompt) / 2
    call ft_workspace_init(ws_full, model%hp, st, 128)
    call ft_workspace_init(ws_res, model%hp, st, 128)
    call check(.not. allocated(ws_res%token_table), "token table starts unallocated")

    do ki = 1, size(kv_kinds)
      call ft_model_cache_init(model, kv_full, 128, st, kv_kinds(ki))
      call ft_model_cache_init(model, kv_pre, 128, st, kv_kinds(ki))
      call ft_model_cache_init(model, kv_res, 128, st, kv_kinds(ki))
      call check(ft_is_ok(st), "init caches")

      do mode = 1, 3
        opt = (mode == 2)
        par = (mode == 3)

        ! Prepare saved prefix snapshot once per (kv_kind, mode)
        call ft_kv_cache_reset(kv_pre)
        call ft_prefill_ref(model, kv_pre, ws_res, prompt(1:cut), st, use_opt=opt, use_par=par)
        call check(ft_is_ok(st), "prefill prefix")
        call ft_kv_cache_save(kv_snap, kv_pre, id64, prompt(1:cut), st, replace=.true.)
        call check(ft_is_ok(st), "save prefix snapshot")

        ! 1. Choices: bit-identical across ref/opt/par and F32/F16/Q8_0
        call ft_kv_cache_reset(kv_full)
        call ft_generate_choices_constrained(model, kv_full, ws_full, prompt, ch, cf, st_f, &
                                             use_opt=opt, use_par=par)
        call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
        call check(ft_is_ok(st) .and. size(loaded) == cut .and. all(loaded == prompt(1:cut)), &
                   "load prefix for choices")
        call ft_generate_choices_constrained(model, kv_res, ws_res, prompt(cut + 1:), ch, cr, st_r, &
                                             use_opt=opt, use_par=par, start_pos0=cut)
        call check(ft_is_ok(st_f) .and. ft_is_ok(st_r), "choices ok")
        call check(cr%chosen_idx == cf%chosen_idx .and. cr%chosen_text == cf%chosen_text, "choices winner matches")
        call check(same_f64(cr%chosen_prob, cf%chosen_prob) .and. same_f64(cr%entropy_bits, cf%entropy_bits), &
                   "choices prob and entropy bit-identical")
        call check(all(transfer(cr%choice_probs, [0_int64]) == transfer(cf%choice_probs, [0_int64])), &
                   "all choice probabilities bit-identical")
        call check(kv_res%n_used == size(prompt), "choices rewinds cache to prompt end")

        ! 2. Schema (JSON and Namelist): bit-identical outputs and logits
        do target = 0, 1
          call ft_kv_cache_reset(kv_full)
          call ft_rng_seed(rng_full, 11_int64)
          call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
          call ft_rng_seed(rng_res, 11_int64)
          if (target == 0) then
            call ft_generate_schema_constrained(model, kv_full, ws_full, prompt, 40, sp, rng_full, &
                                                sch_json, id_f, out_f, st_f, use_opt=opt, use_par=par, gen_stats=sf)
            call ft_generate_schema_constrained(model, kv_res, ws_res, prompt(cut + 1:), 40, sp, rng_res, &
                                                sch_json, id_r, out_r, st_r, use_opt=opt, use_par=par, &
                                                gen_stats=sr, start_pos0=cut)
          else
            call ft_generate_schema_constrained(model, kv_full, ws_full, prompt, 40, sp, rng_full, &
                                                sch_nml, id_f, out_f, st_f, use_opt=opt, use_par=par, gen_stats=sf)
            call ft_generate_schema_constrained(model, kv_res, ws_res, prompt(cut + 1:), 40, sp, rng_res, &
                                                sch_nml, id_r, out_r, st_r, use_opt=opt, use_par=par, &
                                                gen_stats=sr, start_pos0=cut)
          end if
          call check(ft_is_ok(st_f) .and. ft_is_ok(st_r), "schema cached ok")
          call check(size(id_r) == size(id_f) .and. all(id_r == id_f) .and. out_r == out_f, &
                     "schema cached tokens and text match")
          call check(same_f32(ws_res%logits, ws_full%logits), "schema cached logits bit-identical")
          call check(sr%n_cached == cut .and. sr%n_prompt == size(prompt) - cut .and. sf%n_cached == 0, &
                     "schema cached_tokens stat")
        end do

        ! 3. JSON object: bit-identical tokens, text and logits
        call ft_kv_cache_reset(kv_full)
        call ft_rng_seed(rng_full, 17_int64)
        call ft_generate_json_constrained(model, kv_full, ws_full, prompt, 24, sp, rng_full, &
                                          id_f, out_f, st_f, use_opt=opt, use_par=par, gen_stats=sf)
        call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
        call ft_rng_seed(rng_res, 17_int64)
        call ft_generate_json_constrained(model, kv_res, ws_res, prompt(cut + 1:), 24, sp, rng_res, &
                                          id_r, out_r, st_r, use_opt=opt, use_par=par, gen_stats=sr, start_pos0=cut)
        call check(st_r%code == st_f%code .and. size(id_r) == size(id_f) .and. all(id_r == id_f) .and. &
                   out_r == out_f, "json cached matches full prompt")
        call check(same_f32(ws_res%logits, ws_full%logits), "json cached logits bit-identical")
        call check(sr%n_cached == cut, "json cached_tokens stat")

        ! 4. Namelist: bit-identical tokens, text and logits
        call ft_kv_cache_reset(kv_full)
        call ft_rng_seed(rng_full, 23_int64)
        call ft_generate_namelist_constrained(model, kv_full, ws_full, prompt, 24, sp, rng_full, &
                                              id_f, out_f, st_f, use_opt=opt, use_par=par, gen_stats=sf)
        call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
        call ft_rng_seed(rng_res, 23_int64)
        call ft_generate_namelist_constrained(model, kv_res, ws_res, prompt(cut + 1:), 24, sp, rng_res, &
                                              id_r, out_r, st_r, use_opt=opt, use_par=par, gen_stats=sr, start_pos0=cut)
        call check(st_r%code == st_f%code .and. size(id_r) == size(id_f) .and. all(id_r == id_f) .and. &
                   out_r == out_f, "namelist cached matches full prompt")
        call check(same_f32(ws_res%logits, ws_full%logits), "namelist cached logits bit-identical")
        call check(sr%n_cached == cut, "namelist cached_tokens stat")
      end do
    end do

    ! Token table was built once across all 36 masked calls on ws_res!
    call check(allocated(ws_res%token_table), "ws_res token table allocated")
    if (allocated(ws_res%token_table)) call check(ws_res%token_table%builds == 1, &
                                                  "token table reused across repeated masked calls")
    call check(allocated(ws_full%token_table), "ws_full token table allocated")
    if (allocated(ws_full%token_table)) call check(ws_full%token_table%builds == 1, &
                                                   "token table reused on ws_full")

    ! Changing tokenizer fingerprint triggers a clean rebuild once, then reuses again.
    model2 = model
    model2%tok%vocab_hash(1) = model%tok%vocab_hash(1) + 1_int64
    call ft_kv_cache_reset(kv_full)
    call ft_rng_seed(rng_res, 11_int64)
    call ft_generate_schema_constrained(model2, kv_full, ws_res, prompt, 40, sp, rng_res, &
                                        sch_json, id_r, out_r, st_r)
    call check(ft_is_ok(st_r) .and. allocated(ws_res%token_table), "schema ok after vocab change")
    if (allocated(ws_res%token_table)) call check(ws_res%token_table%builds == 2, &
                                                  "token table rebuilds on vocab change")
    call ft_kv_cache_reset(kv_full)
    call ft_rng_seed(rng_res, 11_int64)
    call ft_generate_schema_constrained(model2, kv_full, ws_res, prompt, 40, sp, rng_res, &
                                        sch_json, id_r, out_r, st_r)
    call check(ft_is_ok(st_r) .and. allocated(ws_res%token_table), "schema ok after rebuild")
    if (allocated(ws_res%token_table)) call check(ws_res%token_table%builds == 2, &
                                                  "rebuilt token table reused")

    ! Invalid start_pos0 and mismatched snapshot refusals.
    call ft_kv_cache_load(kv_snap, kv_res, bad_id64, loaded, st)
    call check(st%code == FT_ERR_FORMAT, "mismatched KV digest refused")
    call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
    call ft_generate_choices_constrained(model, kv_res, ws_res, prompt(1:2), ch, cr, st, start_pos0=-1)
    call check(st%code == FT_ERR_INVALID_ARG, "choices refuses negative start_pos0")
    call ft_generate_choices_constrained(model, kv_res, ws_res, prompt(1:2), ch, cr, st, start_pos0=cut + 1)
    call check(st%code == FT_ERR_INVALID_ARG, "choices refuses start_pos0 past cache")
    call ft_generate_choices_constrained(model, kv_res, ws_res, prompt, ch, cr, st, start_pos0=125)
    call check(.not. ft_is_ok(st), "choices refuses prompt exceeding context")
    call ft_generate_schema_constrained(model, kv_res, ws_res, prompt(1:2), 10, sp, rng_res, &
                                        sch_json, id_r, out_r, st, start_pos0=-1)
    call check(st%code == FT_ERR_INVALID_ARG, "schema refuses negative start_pos0")
    call ft_generate_schema_constrained(model, kv_res, ws_res, prompt(1:2), 10, sp, rng_res, &
                                        sch_json, id_r, out_r, st, start_pos0=cut + 1)
    call check(st%code == FT_ERR_INVALID_ARG, "schema refuses start_pos0 past cache")
    call ft_generate_schema_constrained(model, kv_res, ws_res, prompt(cut + 1:), 128, sp, rng_res, &
                                        sch_json, id_r, out_r, st, start_pos0=cut)
    call check(st%code == FT_ERR_LIMIT, "schema refuses start_pos0 + prompt + max_new > ctx")

    call ft_workspace_free(ws_res)
    call check(.not. allocated(ws_res%token_table), "workspace free clears token table")
    call ft_workspace_free(ws_full)
    call ft_kv_cache_free(kv_full)
    call ft_kv_cache_free(kv_pre)
    call ft_kv_cache_free(kv_res)
    call ft_model_free(model)

    ! Linear-attention (qwen35) cached-prefix parity via snapshot and radix cache.
    call ft_gen_synthetic_qwen35_gguf(gguf_q35, 4, 4, 8, 160, st)
    call check(ft_is_ok(st), "qwen35 fixture")
    call ft_model_load(gguf_q35, model, st)
    call check(ft_is_ok(st), "load qwen35 fixture")
    if (.not. ft_is_ok(st)) return

    deallocate (prompt)
    allocate (prompt(80))
    prompt = [(int(modulo(29 * ki + 5, model%hp%n_vocab), int32), ki=1, 80)]
    cut = 64
    call ft_workspace_init(ws_full, model%hp, st, 160)
    call ft_workspace_init(ws_res, model%hp, st, 160)

    do ki = 1, 2
      call ft_model_cache_init(model, kv_full, 160, st, kv_kinds(ki))
      call ft_model_cache_init(model, kv_pre, 160, st, kv_kinds(ki))
      call ft_model_cache_init(model, kv_res, 160, st, kv_kinds(ki))

      call ft_prefill_ref(model, kv_pre, ws_res, prompt(1:cut), st, use_par=.true.)
      call ft_kv_cache_save(kv_snap, kv_pre, id64, prompt(1:cut), st, replace=.true.)
      call check(ft_is_ok(st), "save qwen35 prefix")

      ! Choices from restored linear-attention state (preserves prefill mark for radix save!)
      call ft_kv_cache_reset(kv_full)
      call ft_generate_choices_constrained(model, kv_full, ws_full, prompt, ch, cf, st_f, use_par=.true.)
      call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
      call ft_generate_choices_constrained(model, kv_res, ws_res, prompt(cut + 1:), ch, cr, st_r, &
                                           use_par=.true., start_pos0=cut)
      call check(ft_is_ok(st_f) .and. ft_is_ok(st_r), "qwen35 choices ok")
      call check(cr%chosen_idx == cf%chosen_idx .and. same_f64(cr%chosen_prob, cf%chosen_prob) .and. &
                 same_f64(cr%entropy_bits, cf%entropy_bits), "qwen35 choices bit-identical")
      call check(kv_res%n_used == 80 .and. kv_res%n_seen == 80, "qwen35 choices restores prompt end")

      ! Save radix entry after choices on full prompt and reload it into kv_res
      if (ki == 1) then
        saved_mark = kv_full%n_marked
        call check(saved_mark > 0 .and. saved_mark < 79, "qwen35 choices preserved prefill mark")
        call ft_kv_radix_key(id64, kv_full%kv_type, prompt, saved_mark, rkey)
        call wipe(rkey(1:32) // ".ftkv")
        call ft_kv_radix_save(".", kv_full, id64, prompt, 79, st)
        call check(ft_is_ok(st), "qwen35 radix save after choices")
        call ft_kv_cache_reset(kv_res)
        call ft_kv_radix_load_longest(".", kv_res, id64, prompt(1:79), matched, st)
        call check(ft_is_ok(st) .and. matched == saved_mark, "qwen35 radix load after choices")
        call ft_generate_choices_constrained(model, kv_res, ws_res, prompt(matched + 1:), ch, cr, st_r, &
                                             use_par=.true., start_pos0=matched)
        call check(ft_is_ok(st_r) .and. cr%chosen_idx == cf%chosen_idx .and. &
                   same_f64(cr%chosen_prob, cf%chosen_prob), "qwen35 radix choices bit-identical")
        call wipe(rkey(1:32) // ".ftkv")
      end if

      ! Schema and JSON from restored linear-attention state
      call ft_kv_cache_reset(kv_full)
      call ft_rng_seed(rng_full, 31_int64)
      call ft_generate_schema_constrained(model, kv_full, ws_full, prompt, 40, sp, rng_full, &
                                          sch_json, id_f, out_f, st_f, use_par=.true., gen_stats=sf)
      call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
      call ft_rng_seed(rng_res, 31_int64)
      call ft_generate_schema_constrained(model, kv_res, ws_res, prompt(cut + 1:), 40, sp, rng_res, &
                                          sch_json, id_r, out_r, st_r, use_par=.true., gen_stats=sr, start_pos0=cut)
      call check(ft_is_ok(st_f) .and. ft_is_ok(st_r), "qwen35 schema ok")
      call check(size(id_r) == size(id_f) .and. all(id_r == id_f) .and. out_r == out_f, &
                 "qwen35 schema cached matches")
      call check(same_f32(ws_res%logits, ws_full%logits) .and. sr%n_cached == cut, &
                 "qwen35 schema cached logits bit-identical")

      call ft_kv_cache_reset(kv_full)
      call ft_rng_seed(rng_full, 37_int64)
      call ft_generate_json_constrained(model, kv_full, ws_full, prompt, 24, sp, rng_full, &
                                        id_f, out_f, st_f, use_par=.true., gen_stats=sf)
      call ft_kv_cache_load(kv_snap, kv_res, id64, loaded, st)
      call ft_rng_seed(rng_res, 37_int64)
      call ft_generate_json_constrained(model, kv_res, ws_res, prompt(cut + 1:), 24, sp, rng_res, &
                                        id_r, out_r, st_r, use_par=.true., gen_stats=sr, start_pos0=cut)
      call check(st_r%code == st_f%code .and. size(id_r) == size(id_f) .and. all(id_r == id_f) .and. &
                 out_r == out_f .and. same_f32(ws_res%logits, ws_full%logits), &
                 "qwen35 json cached bit-identical")
    end do

    call ft_workspace_free(ws_full)
    call ft_workspace_free(ws_res)
    call ft_kv_cache_free(kv_full)
    call ft_kv_cache_free(kv_pre)
    call ft_kv_cache_free(kv_res)
    call ft_model_free(model)
  end subroutine cached_prefix_and_table

end program test_schema
