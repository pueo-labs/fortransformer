!> Hand-written UTF-8 utilities in standard Fortran 2018 (no compiler-specific
!> character kinds, no external libraries).
!> Reference: llama.cpp b13043 src/unicode.cpp:17-21 (lead-byte table) and :31-.
module ft_utf8
  use ft_kinds, only: int32
  implicit none
  private

  public :: ft_utf8_len_nibble, ft_utf8_symbol_step
  public :: ft_utf8_decode_strict, ft_utf8_incomplete_tail, ft_utf8_next
  public :: ft_utf8_valid, ft_display_text, ft_terminal_text

  ! High-nibble lookup table matching llama.cpp src/unicode.cpp:17-21 verbatim:
  ! index = (unsigned_byte >> 4) + 1 in 1..16.
  integer(int32), parameter :: UTF8_NIBBLE_LEN(16) = [ &
    1_int32, 1_int32, 1_int32, 1_int32, 1_int32, 1_int32, 1_int32, 1_int32, &
    1_int32, 1_int32, 1_int32, 1_int32, 2_int32, 2_int32, 3_int32, 4_int32 ]

contains

  !> Check well-formed UTF-8 (RFC 3629) one byte at a time. need counts the
  !> continuation bytes still expected and is zero between characters. lo and
  !> hi bound the next one, which rules out overlong forms, surrogates and code
  !> points past U+10FFFF. Start with need = 0.
  pure subroutine ft_utf8_next(ch, need, lo, hi, ok)
    character(len=1), intent(in) :: ch
    integer, intent(inout) :: need, lo, hi
    logical, intent(out) :: ok
    integer :: b

    b = iand(iachar(ch), 255)
    if (need > 0) then
      ok = b >= lo .and. b <= hi
      need = need - 1
      lo = 128
      hi = 191
      return
    end if
    lo = 128
    hi = 191
    ok = .true.
    select case (b)
    case (0:127)
      continue
    case (194:223)
      need = 1
    case (224:239)
      need = 2
      if (b == 224) lo = 160
      if (b == 237) hi = 159
    case (240:244)
      need = 3
      if (b == 240) lo = 144
      if (b == 244) hi = 143
    case default
      ok = .false.
    end select
  end subroutine ft_utf8_next

  !> Return the UTF-8 sequence length from the lead byte's high nibble with no
  !> validation (exact llama.cpp tokenizer symbol-splitting semantics).
  pure integer(int32) function ft_utf8_len_nibble(ch)
    character(len=1), intent(in) :: ch
    integer(int32) :: b, hi

    b = iand(iachar(ch), 255_int32)
    hi = ishft(b, -4)
    ft_utf8_len_nibble = UTF8_NIBBLE_LEN(hi + 1_int32)
  end function ft_utf8_len_nibble

  !> Reference tokenizer symbol step at 1-based position pos in text, clamped
  !> to remaining bytes so truncated trailing bytes never overrun the buffer.
  pure integer(int32) function ft_utf8_symbol_step(text, pos)
    character(len=*), intent(in) :: text
    integer, intent(in) :: pos
    integer :: rem, raw_len

    rem = len(text) - pos + 1
    if (rem <= 0) then
      ft_utf8_symbol_step = 0_int32
      return
    end if
    raw_len = int(ft_utf8_len_nibble(text(pos:pos)))
    ft_utf8_symbol_step = int(min(raw_len, rem), int32)
  end function ft_utf8_symbol_step

  !> Strict UTF-8 decoder: validates continuation bytes, rejects overlong
  !> encodings, UTF-16 surrogates (U+D800..U+DFFF), and code points > U+10FFFF.
  !> On invalid input sets valid = .false., cp = -1, step = 1.
  pure subroutine ft_utf8_decode_strict(text, pos, cp, step, valid)
    character(len=*), intent(in) :: text
    integer, intent(in) :: pos
    integer(int32), intent(out) :: cp, step
    logical, intent(out) :: valid
    integer :: n
    integer(int32) :: b0, b1, b2, b3

    cp = -1_int32
    step = 1_int32
    valid = .false.
    n = len(text)
    if (pos < 1 .or. pos > n) then
      step = 0_int32
      return
    end if

    b0 = iand(iachar(text(pos:pos)), 255_int32)

    if (b0 < 128_int32) then
      cp = b0
      step = 1_int32
      valid = .true.
      return
    end if

    if (b0 >= 194_int32 .and. b0 <= 223_int32) then
      if (pos + 1 > n) return
      b1 = iand(iachar(text(pos + 1:pos + 1)), 255_int32)
      if (iand(b1, 192_int32) /= 128_int32) return
      cp = ior(ishft(iand(b0, 31_int32), 6), iand(b1, 63_int32))
      step = 2_int32
      valid = .true.
      return
    end if

    if (b0 >= 224_int32 .and. b0 <= 239_int32) then
      if (pos + 2 > n) return
      b1 = iand(iachar(text(pos + 1:pos + 1)), 255_int32)
      b2 = iand(iachar(text(pos + 2:pos + 2)), 255_int32)
      if (iand(b1, 192_int32) /= 128_int32 .or. &
          iand(b2, 192_int32) /= 128_int32) return
      cp = ior(ior(ishft(iand(b0, 15_int32), 12), ishft(iand(b1, 63_int32), 6)), &
               iand(b2, 63_int32))
      if (cp < 2048_int32) return
      if (cp >= 55296_int32 .and. cp <= 57343_int32) return
      step = 3_int32
      valid = .true.
      return
    end if

    if (b0 >= 240_int32 .and. b0 <= 244_int32) then
      if (pos + 3 > n) return
      b1 = iand(iachar(text(pos + 1:pos + 1)), 255_int32)
      b2 = iand(iachar(text(pos + 2:pos + 2)), 255_int32)
      b3 = iand(iachar(text(pos + 3:pos + 3)), 255_int32)
      if (iand(b1, 192_int32) /= 128_int32 .or. &
          iand(b2, 192_int32) /= 128_int32 .or. &
          iand(b3, 192_int32) /= 128_int32) return
      cp = ior(ior(ishft(iand(b0, 7_int32), 18), ishft(iand(b1, 63_int32), 12)), &
               ior(ishft(iand(b2, 63_int32), 6), iand(b3, 63_int32)))
      if (cp < 65536_int32 .or. cp > 1114111_int32) return
      step = 4_int32
      valid = .true.
      return
    end if
  end subroutine ft_utf8_decode_strict

  !> Return the number of trailing bytes (0..3) in text that form a valid
  !> incomplete UTF-8 prefix (for buffering streaming detokenization output).
  pure integer(int32) function ft_utf8_incomplete_tail(text) result(tail)
    character(len=*), intent(in) :: text
    integer :: n, back, start, k
    integer(int32) :: b0, bk, expected

    tail = 0_int32
    n = len(text)
    if (n == 0) return

    do back = 1, min(3, n)
      start = n - back + 1
      b0 = iand(iachar(text(start:start)), 255_int32)
      if (b0 < 128_int32) then
        return
      else if (b0 >= 194_int32 .and. b0 <= 223_int32) then
        expected = 2_int32
      else if (b0 >= 224_int32 .and. b0 <= 239_int32) then
        expected = 3_int32
      else if (b0 >= 240_int32 .and. b0 <= 244_int32) then
        expected = 4_int32
      else
        cycle
      end if

      if (back < expected) then
        ! Verify bytes after b0 are valid continuation bytes (10xxxxxx)
        do k = start + 1, n
          bk = iand(iachar(text(k:k)), 255_int32)
          if (iand(bk, 192_int32) /= 128_int32) return
        end do
        tail = int(back, int32)
      end if
      return
    end do
  end function ft_utf8_incomplete_tail

  pure logical function ft_utf8_valid(text) result(ok)
    character(len=*), intent(in) :: text
    integer :: i
    integer(int32) :: cp, step

    ok = .true.
    i = 1
    do while (ok .and. i <= len(text))
      call ft_utf8_decode_strict(text, i, cp, step, ok)
      i = i + step
    end do
  end function ft_utf8_valid

  !> Names and messages for a terminal. They come from files, so blank control
  !> codes, text direction overrides and invalid bytes. Length is unchanged.
  pure function ft_display_text(s, one_line) result(out)
    character(len=*), intent(in) :: s
    logical, intent(in), optional :: one_line
    character(len=:), allocatable :: out
    integer :: i
    integer(int32) :: cp, step
    logical :: valid, keep_lf

    keep_lf = .true.
    if (present(one_line)) keep_lf = .not. one_line
    out = s
    i = 1
    do while (i <= len(s))
      call ft_utf8_decode_strict(s, i, cp, step, valid)
      if (.not. valid .or. (cp < 32 .and. .not. (cp == 10 .and. keep_lf)) .or. (cp >= 127 .and. cp <= 159) .or. &
          (cp >= 8234 .and. cp <= 8238) .or. (cp >= 8294 .and. cp <= 8297)) then
        out(i:i+step-1) = repeat(" ", step)
      end if
      i = i + step
    end do
  end function ft_display_text

  !> Generated text for a terminal. A model can emit escape sequences that move
  !> the cursor or change the window. Tabs, line ends and all other text stay.
  pure function ft_terminal_text(s) result(out)
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: out
    integer :: i, c
    integer(int32) :: cp, step
    logical :: valid

    out = s
    i = 1
    do while (i <= len(s))
      call ft_utf8_decode_strict(s, i, cp, step, valid)
      c = iachar(s(i:i))
      if (.not. valid) then
        if (c >= 128 .and. c <= 159) out(i:i) = "?"
        step = 1
      else if ((cp < 32 .and. cp /= 9 .and. cp /= 10 .and. cp /= 13) .or. (cp >= 127 .and. cp <= 159)) then
        out(i:i+step-1) = repeat("?", step)
      end if
      i = i + step
    end do
  end function ft_terminal_text

end module ft_utf8
