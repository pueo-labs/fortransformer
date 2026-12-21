!> A small textual namelist reader used only to compare settings. It never
!> assigns program variables. Values are compared as normalized text.
module sc_namelist
  use sc_text, only: sc_lower, sc_next_line
  implicit none
  private
  integer, parameter, public :: SC_NML_MAX = 512
  integer, parameter :: LINE_MAX = 1024

  type, public :: sc_setting_t
    character(80) :: key = ""       ! group%name
    character(160) :: val = ""
    integer :: line = 0
  end type sc_setting_t

  type, public :: sc_settings_t
    integer :: n = 0
    integer :: unparsed = 0         ! lines or values outside the supported subset
    type(sc_setting_t) :: item(SC_NML_MAX)
  end type sc_settings_t

  type, public :: sc_change_t
    character(80) :: key = ""
    character(160) :: a = "(not set)", b = "(not set)"
    integer :: line_a = 0, line_b = 0
  end type sc_change_t

  public :: sc_nml_parse, sc_nml_diff

contains

  subroutine sc_nml_parse(text, set)
    character(*), intent(in) :: text
    type(sc_settings_t), intent(out) :: set
    character(LINE_MAX) :: line, s
    character(40) :: group
    integer :: pos, row, eq, cur
    logical :: cut
    group = ""
    cur = 0
    pos = 1
    row = 0
    do while (pos <= len(text))
      call sc_next_line(text, pos, line, cut)
      row = row + 1
      call normalize(line, s)
      if (cut) set%unparsed = set%unparsed + 1
      if (len_trim(s) == 0) cycle
      if (trim(s) == "/" .or. trim(s) == "&end") then
        group = ""
        cur = 0
        cycle
      end if
      if (s(1:1) == "&") then
        group = s(2:41)
        cur = 0
        if (index(s, "=") > 0 .or. len_trim(s) > 41) set%unparsed = set%unparsed + 1
        cycle
      end if
      eq = find_equal(s)
      if (len_trim(group) == 0) then
        set%unparsed = set%unparsed + 1
      else if (eq == 0) then
        if (cur == 0) then
          set%unparsed = set%unparsed + 1
        else if (len_trim(set%item(cur)%val) + 1 + len_trim(s) > len(set%item(cur)%val)) then
          set%unparsed = set%unparsed + 1
        else
          set%item(cur)%val = trim(set%item(cur)%val) // "," // trim(s)
        end if
      else if (eq == 1 .or. eq > 39) then
        set%unparsed = set%unparsed + 1
        cur = 0
      else
        call store(set, trim(group) // "%" // s(:eq - 1), trim(s(eq + 1:)), row, cur)
        if (find_equal(s(eq + 1:)) > 0) set%unparsed = set%unparsed + 1
      end if
    end do
  end subroutine sc_nml_parse

  !> Later assignments win, as they do when a Fortran program reads the group.
  subroutine store(set, key, val, row, cur)
    type(sc_settings_t), intent(inout) :: set
    character(*), intent(in) :: key, val
    integer, intent(in) :: row
    integer, intent(out) :: cur
    integer :: i
    cur = 0
    do i = 1, set%n
      if (set%item(i)%key == key) cur = i
    end do
    if (cur == 0) then
      if (set%n == SC_NML_MAX) then
        set%unparsed = set%unparsed + 1
        return
      end if
      set%n = set%n + 1
      cur = set%n
    end if
    if (len(val) > len(set%item(cur)%val)) set%unparsed = set%unparsed + 1
    set%item(cur)%key = key
    set%item(cur)%val = val
    set%item(cur)%line = row
  end subroutine store

  !> Outside quotes: drop comments and blanks, and fold case. Then drop
  !> trailing commas.
  subroutine normalize(line, s)
    character(*), intent(in) :: line
    character(*), intent(out) :: s
    character :: q, c
    integer :: i, n
    s = ""
    q = " "
    n = 0
    do i = 1, len_trim(line)
      c = line(i:i)
      if (q /= " ") then
        if (c == q) q = " "
      else if (c == "!") then
        exit
      else if (c == " ") then
        cycle
      else if (c == "'" .or. c == '"') then
        q = c
      else
        c = sc_lower(c)
      end if
      n = n + 1
      s(n:n) = c
    end do
    do while (n > 0)
      if (s(n:n) /= ",") exit
      s(n:n) = " "
      n = n - 1
    end do
  end subroutine normalize

  !> First equals sign outside quotes, or zero.
  pure integer function find_equal(s) result(k)
    character(*), intent(in) :: s
    character :: q
    integer :: i
    q = " "
    k = 0
    do i = 1, len_trim(s)
      if (q /= " ") then
        if (s(i:i) == q) q = " "
      else if (s(i:i) == "'" .or. s(i:i) == '"') then
        q = s(i:i)
      else if (s(i:i) == "=") then
        k = i
        return
      end if
    end do
  end function find_equal

  subroutine sc_nml_diff(a, b, changes, n)
    type(sc_settings_t), intent(in) :: a, b
    type(sc_change_t), allocatable, intent(out) :: changes(:)
    integer, intent(out) :: n
    integer :: i, j, hit
    allocate (changes(a%n + b%n))
    n = 0
    do i = 1, a%n
      hit = 0
      do j = 1, b%n
        if (b%item(j)%key == a%item(i)%key) hit = j
      end do
      if (hit > 0) then
        if (b%item(hit)%val == a%item(i)%val) cycle
      end if
      n = n + 1
      changes(n)%key = a%item(i)%key
      changes(n)%a = a%item(i)%val
      changes(n)%line_a = a%item(i)%line
      if (hit > 0) then
        changes(n)%b = b%item(hit)%val
        changes(n)%line_b = b%item(hit)%line
      end if
    end do
    do j = 1, b%n
      if (any(a%item(:a%n)%key == b%item(j)%key)) cycle
      n = n + 1
      changes(n)%key = b%item(j)%key
      changes(n)%b = b%item(j)%val
      changes(n)%line_b = b%item(j)%line
    end do
  end subroutine sc_nml_diff

end module sc_namelist
