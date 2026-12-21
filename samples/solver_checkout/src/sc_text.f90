!> Bounded, sanitized text helpers. File contents are untrusted input.
module sc_text
  use, intrinsic :: iso_fortran_env, only: int64, real64
  implicit none
  private
  public :: sc_lower, sc_clean, sc_itoa, sc_real, sc_read_text, sc_next_line, &
            sc_basename, sc_dirname, sc_path_is_safe, sc_word, sc_add

contains

  pure function sc_lower(s) result(t)
    character(*), intent(in) :: s
    character(len(s)) :: t
    integer :: i, c
    do i = 1, len(s)
      c = iachar(s(i:i))
      if (c >= 65 .and. c <= 90) c = c + 32
      t(i:i) = achar(c)
    end do
  end function sc_lower

  !> Printable ASCII only. Tabs become spaces. Everything else becomes '?', so
  !> no terminal escape, C1 control or text direction override can survive.
  pure function sc_clean(s) result(t)
    character(*), intent(in) :: s
    character(len(s)) :: t
    integer :: i, c
    do i = 1, len(s)
      c = ichar(s(i:i))
      if (c == 9) then
        t(i:i) = " "
      else if (c < 32 .or. c > 126) then
        t(i:i) = "?"
      else
        t(i:i) = s(i:i)
      end if
    end do
  end function sc_clean

  pure function sc_itoa(i) result(s)
    integer, intent(in) :: i
    character(:), allocatable :: s
    character(16) :: b
    write (b, "(i0)") i
    s = trim(b)
  end function sc_itoa

  pure function sc_real(x) result(s)
    real(real64), intent(in) :: x
    character(:), allocatable :: s
    character(16) :: b
    write (b, "(es11.3e3)") x
    s = trim(adjustl(b))
  end function sc_real

  !> Append one line to a report.
  pure subroutine sc_add(buf, line)
    character(:), allocatable, intent(inout) :: buf
    character(*), intent(in) :: line
    buf = buf // line // new_line("a")
  end subroutine sc_add

  !> Read a whole regular file of at most max_bytes. reason is blank on success.
  !> Zero-size entries are never opened, so an empty pipe cannot block the read.
  subroutine sc_read_text(path, max_bytes, text, reason)
    character(*), intent(in) :: path
    integer, intent(in) :: max_bytes
    character(:), allocatable, intent(out) :: text
    character(*), intent(out) :: reason
    integer :: u, ios
    integer(int64) :: n
    logical :: found
    text = ""
    reason = ""
    inquire (file=path, exist=found, size=n, iostat=ios)
    if (ios /= 0 .or. .not. found) then
      reason = "missing"
      return
    end if
    if (n < 0) then
      reason = "unreadable"
      return
    else if (n == 0) then
      reason = "empty"
      return
    else if (n > max_bytes) then
      reason = "oversize"
      return
    end if
    open (newunit=u, file=path, access="stream", form="unformatted", status="old", &
          action="read", iostat=ios)
    if (ios /= 0) then
      reason = "unreadable"
      return
    end if
    deallocate (text)
    allocate (character(int(n)) :: text)
    read (u, iostat=ios) text
    close (u)
    if (ios /= 0) then
      text = ""
      reason = "unreadable"
    end if
  end subroutine sc_read_text

  !> Copy the next line into a fixed buffer. pos starts at 1 and becomes
  !> len(text)+1 at the end. cut reports text beyond the buffer.
  pure subroutine sc_next_line(text, pos, line, cut)
    character(*), intent(in) :: text
    integer, intent(inout) :: pos
    character(*), intent(out) :: line
    logical, intent(out) :: cut
    integer :: last, k
    k = index(text(pos:), achar(10))
    if (k == 0) then
      last = len(text)
      k = len(text) - pos + 2
    else
      last = pos + k - 2
    end if
    if (last >= pos) then
      if (text(last:last) == achar(13)) last = last - 1
    end if
    cut = last - pos + 1 > len(line)
    line = sc_clean(text(pos:min(last, pos + len(line) - 1)))
    pos = pos + k
  end subroutine sc_next_line

  pure function sc_basename(path) result(s)
    character(*), intent(in) :: path
    character(:), allocatable :: s
    s = trim(path(scan(path, "/\", back=.true.) + 1:))
  end function sc_basename

  !> Directory part including its final separator, or empty.
  pure function sc_dirname(path) result(s)
    character(*), intent(in) :: path
    character(:), allocatable :: s
    s = path(:scan(path, "/\", back=.true.))
  end function sc_dirname

  !> A manifest path must be relative, use '/', and contain ordinary segments.
  pure logical function sc_path_is_safe(path) result(ok)
    character(*), intent(in) :: path
    integer :: i, k
    character(:), allocatable :: seg
    ok = .false.
    if (len_trim(path) == 0 .or. len_trim(path) /= len(path)) return
    if (scan(path, "\:~*?") > 0 .or. path /= sc_clean(path)) return
    i = 1
    do
      k = index(path(i:), "/")
      if (k == 0) then
        seg = path(i:)
      else
        seg = path(i:i + k - 2)
      end if
      if (len(seg) == 0) return
      if (seg == "." .or. verify(seg, ". ") == 0) return
      if (k == 0) exit
      i = i + k
      if (i > len(path)) return
    end do
    ok = .true.
  end function sc_path_is_safe

  !> True when word occurs in s with no letter, digit or underscore beside it.
  pure logical function sc_word(s, word) result(ok)
    character(*), intent(in) :: s, word
    character(*), parameter :: ident = "abcdefghijklmnopqrstuvwxyz0123456789_"
    integer :: i, k, e
    logical :: left, right
    ok = .false.
    i = 1
    do while (i <= len(s) - len(word) + 1)
      k = index(s(i:), word)
      if (k == 0) return
      k = i + k - 1
      e = k + len(word)
      left = k == 1
      if (.not. left) left = index(ident, s(k - 1:k - 1)) == 0
      right = e > len(s)
      if (.not. right) right = index(ident, s(e:e)) == 0
      if (left .and. right) then
        ok = .true.
        return
      end if
      i = k + 1
    end do
  end function sc_word

end module sc_text
