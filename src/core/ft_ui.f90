!> Wave 21 modern terminal UI/X primitives in 100% standard Fortran 2018.
!>
!> Zero C, zero external dependencies, zero terminal ioctls:
!>   - Respects NO_COLOR (https://no-color.org/), CLICOLOR=0, TERM=dumb, and --no-color.
!>   - Standard Fortran achar(27) ANSI SGR helpers and portable ASCII progress meters.
!>   - Pure Levenshtein edit distance for "Did you mean ...?" command suggestions.
!>   - Human-readable byte formatting and FORTRANSFORMER_MODEL resolution via
!>     standard Fortran get_environment_variable.
module ft_ui
  use ft_kinds, only: int64, real64
  implicit none
  private

  public :: FT_SGR_BOLD, FT_SGR_DIM, FT_SGR_CYAN, FT_SGR_GREEN, &
            FT_SGR_YELLOW, FT_SGR_RED, FT_SGR_ACCENT, FT_SGR_MAGENTA
  public :: ft_ui_color_enabled, ft_ui_style, ft_ui_bold, ft_ui_dim, &
            ft_ui_cyan, ft_ui_green, ft_ui_yellow, ft_ui_red, ft_ui_accent
  public :: ft_ui_meter, ft_ui_human_bytes
  public :: ft_ui_edit_distance, ft_ui_suggest_command
  public :: ft_ui_looks_like_model_path, ft_ui_ends_with_ci, &
            ft_ui_resolve_model_env

  character(len=*), parameter :: FT_SGR_BOLD    = "1"
  character(len=*), parameter :: FT_SGR_DIM     = "2"
  character(len=*), parameter :: FT_SGR_RED     = "31"
  character(len=*), parameter :: FT_SGR_GREEN   = "32"
  character(len=*), parameter :: FT_SGR_YELLOW  = "33"
  character(len=*), parameter :: FT_SGR_MAGENTA = "35"
  character(len=*), parameter :: FT_SGR_CYAN    = "36"
  character(len=*), parameter :: FT_SGR_ACCENT  = "1;36"

contains

  !> Determine whether ANSI terminal styling should be enabled.
  !> Respects explicit --no-color, NO_COLOR (non-empty), CLICOLOR=0, and TERM=dumb.
  logical function ft_ui_color_enabled(no_color_flag) result(yes)
    logical, intent(in), optional :: no_color_flag
    character(len=256) :: val
    integer :: vlen, st

    if (present(no_color_flag)) then
      if (no_color_flag) then
        yes = .false.
        return
      end if
    end if

    val = ""
    call get_environment_variable("NO_COLOR", value=val, length=vlen, status=st)
    if (st == 0 .and. vlen > 0) then
      yes = .false.
      return
    end if

    val = ""
    call get_environment_variable("CLICOLOR", value=val, length=vlen, status=st)
    if (st == 0 .and. trim(val) == "0") then
      yes = .false.
      return
    end if

    val = ""
    call get_environment_variable("TERM", value=val, length=vlen, status=st)
    if (st == 0 .and. (trim(val) == "dumb" .or. trim(val) == "DUMB")) then
      yes = .false.
      return
    end if

    yes = .true.
  end function ft_ui_color_enabled

  pure function ft_ui_style(text, sgr_code, use_color) result(out)
    character(len=*), intent(in) :: text, sgr_code
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    character(len=1), parameter :: ESC = achar(27)

    if (.not. use_color .or. len(text) == 0 .or. len_trim(sgr_code) == 0) then
      out = text
    else
      out = ESC // "[" // trim(sgr_code) // "m" // text // ESC // "[0m"
    end if
  end function ft_ui_style

  pure function ft_ui_bold(text, use_color) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    out = ft_ui_style(text, FT_SGR_BOLD, use_color)
  end function ft_ui_bold

  pure function ft_ui_dim(text, use_color) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    out = ft_ui_style(text, FT_SGR_DIM, use_color)
  end function ft_ui_dim

  pure function ft_ui_cyan(text, use_color) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    out = ft_ui_style(text, FT_SGR_CYAN, use_color)
  end function ft_ui_cyan

  pure function ft_ui_green(text, use_color) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    out = ft_ui_style(text, FT_SGR_GREEN, use_color)
  end function ft_ui_green

  pure function ft_ui_yellow(text, use_color) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    out = ft_ui_style(text, FT_SGR_YELLOW, use_color)
  end function ft_ui_yellow

  pure function ft_ui_red(text, use_color) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    out = ft_ui_style(text, FT_SGR_RED, use_color)
  end function ft_ui_red

  pure function ft_ui_accent(text, use_color) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: use_color
    character(len=:), allocatable :: out
    out = ft_ui_style(text, FT_SGR_ACCENT, use_color)
  end function ft_ui_accent

  !> Portable ASCII progress/context meter, e.g. "[######--------------]  30.0%".
  pure function ft_ui_meter(used, total, width) result(out)
    integer, intent(in) :: used, total, width
    character(len=:), allocatable :: out
    integer :: w, filled, empty_n
    real(real64) :: pct
    character(len=16) :: pct_buf

    w = max(4, min(64, width))
    if (total <= 0) then
      pct = 0.0_real64
    else
      pct = 100.0_real64 * real(max(0, min(used, total)), real64) / real(total, real64)
    end if
    filled = max(0, min(w, nint((pct / 100.0_real64) * real(w, real64))))
    empty_n = w - filled
    write (pct_buf, '(f5.1,a)') pct, "%"
    out = "[" // repeat("#", filled) // repeat("-", empty_n) // "] " // trim(adjustl(pct_buf))
  end function ft_ui_meter

  !> Format a byte count into human-readable B / KiB / MiB / GiB.
  pure function ft_ui_human_bytes(n_bytes) result(out)
    integer(int64), intent(in) :: n_bytes
    character(len=:), allocatable :: out
    character(len=32) :: buf
    real(real64) :: v

    if (n_bytes < 0_int64) then
      out = "0 B"
    else if (n_bytes < 1024_int64) then
      write (buf, '(i0,a)') n_bytes, " B"
      out = trim(buf)
    else if (n_bytes < 1048576_int64) then
      v = real(n_bytes, real64) / 1024.0_real64
      write (buf, '(f0.1,a)') v, " KiB"
      out = trim(buf)
    else if (n_bytes < 1073741824_int64) then
      v = real(n_bytes, real64) / 1048576.0_real64
      write (buf, '(f0.1,a)') v, " MiB"
      out = trim(buf)
    else
      v = real(n_bytes, real64) / 1073741824.0_real64
      write (buf, '(f0.2,a)') v, " GiB"
      out = trim(buf)
    end if
  end function ft_ui_human_bytes

  pure character(len=1) function to_lower_ch(ch) result(c)
    character(len=1), intent(in) :: ch
    integer :: ic
    ic = iachar(ch)
    if (ic >= iachar('A') .and. ic <= iachar('Z')) then
      c = achar(ic + 32)
    else
      c = ch
    end if
  end function to_lower_ch

  !> Case-insensitive suffix match.
  pure logical function ft_ui_ends_with_ci(str, suffix) result(yes)
    character(len=*), intent(in) :: str, suffix
    integer :: ls, lf, i

    ls = len_trim(str)
    lf = len_trim(suffix)
    if (lf == 0 .or. ls < lf) then
      yes = .false.
      return
    end if
    yes = .true.
    do i = 1, lf
      if (to_lower_ch(str(ls - lf + i:ls - lf + i)) /= to_lower_ch(suffix(i:i))) then
        yes = .false.
        return
      end if
    end do
  end function ft_ui_ends_with_ci

  !> True when an argument looks like a local GGUF or Safetensors model path.
  pure logical function ft_ui_looks_like_model_path(arg) result(yes)
    character(len=*), intent(in) :: arg

    yes = ft_ui_ends_with_ci(arg, ".gguf") .or. &
          ft_ui_ends_with_ci(arg, ".safetensors")
  end function ft_ui_looks_like_model_path

  !> Read default model path from FORTRANSFORMER_MODEL environment variable.
  subroutine ft_ui_resolve_model_env(model_path, found)
    character(len=:), allocatable, intent(out) :: model_path
    logical, intent(out) :: found
    integer :: vlen, st

    found = .false.
    call get_environment_variable("FORTRANSFORMER_MODEL", length=vlen, status=st)
    if (st /= 0 .or. vlen <= 0) then
      model_path = ""
      return
    end if
    allocate (character(len=vlen) :: model_path)
    call get_environment_variable("FORTRANSFORMER_MODEL", value=model_path, status=st)
    if (st /= 0 .or. len_trim(model_path) == 0) then
      model_path = ""
      found = .false.
      return
    end if
    model_path = trim(model_path)
    found = .true.
  end subroutine ft_ui_resolve_model_env

  !> Case-insensitive Levenshtein edit distance (bounded to 64 chars per string).
  pure integer function ft_ui_edit_distance(a, b) result(dist)
    character(len=*), intent(in) :: a, b
    integer, parameter :: MAXL = 64
    integer :: la, lb, i, j, cost
    integer :: prev(0:MAXL), curr(0:MAXL)

    la = min(MAXL, len_trim(a))
    lb = min(MAXL, len_trim(b))
    if (la == 0) then
      dist = lb; return
    end if
    if (lb == 0) then
      dist = la; return
    end if

    do j = 0, lb
      prev(j) = j
    end do
    do i = 1, la
      curr(0) = i
      do j = 1, lb
        if (to_lower_ch(a(i:i)) == to_lower_ch(b(j:j))) then
          cost = 0
        else
          cost = 1
        end if
        curr(j) = min(prev(j) + 1, min(curr(j - 1) + 1, prev(j - 1) + cost))
      end do
      prev(0:lb) = curr(0:lb)
    end do
    dist = prev(lb)
  end function ft_ui_edit_distance

  !> Return the closest matching command name within edit distance <= 2 (or "").
  pure function ft_ui_suggest_command(input, candidates) result(best)
    character(len=*), intent(in) :: input
    character(len=*), intent(in) :: candidates(:)
    character(len=:), allocatable :: best
    integer :: i, d, best_d, max_d

    best = ""
    if (len_trim(input) == 0) return
    max_d = 2
    if (len_trim(input) <= 2) max_d = 1
    best_d = max_d + 1
    do i = 1, size(candidates)
      d = ft_ui_edit_distance(input, candidates(i))
      if (d < best_d) then
        best_d = d
        best = trim(candidates(i))
      end if
    end do
  end function ft_ui_suggest_command

end module ft_ui
