!> Pure standard Fortran 2018 terminal-card SVG screenshot renderer.
!> Converts real captured CLI/validation plain-text output into crisp vector
!> SVGs for docs/screenshots/ and README.md with zero external dependencies.
module ft_terminal_svg
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, FT_ERR_IO
  implicit none
  private

  public :: ft_xml_escape, ft_write_terminal_svg

contains

  !> Escape XML special characters so arbitrary terminal output renders safely.
  pure function ft_xml_escape(text) result(out)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: out
    integer :: i, n, out_len, p
    character(len=1) :: ch

    n = len(text)
    out_len = 0
    do i = 1, n
      select case (text(i:i))
      case ('&')
        out_len = out_len + 5
      case ('<', '>')
        out_len = out_len + 4
      case ('"')
        out_len = out_len + 6
      case default
        out_len = out_len + 1
      end select
    end do

    allocate (character(len=out_len) :: out)
    p = 1
    do i = 1, n
      ch = text(i:i)
      select case (ch)
      case ('&')
        out(p:p + 4) = "&amp;";  p = p + 5
      case ('<')
        out(p:p + 3) = "&lt;";   p = p + 4
      case ('>')
        out(p:p + 3) = "&gt;";   p = p + 4
      case ('"')
        out(p:p + 5) = "&quot;"; p = p + 6
      case default
        out(p:p) = ch;           p = p + 1
      end select
    end do
  end function ft_xml_escape

  !> Render captured plain-text terminal lines into a crisp dark-theme SVG card.
  subroutine ft_write_terminal_svg(path, title, lines, footer, status)
    character(len=*), intent(in) :: path, title, footer
    character(len=*), intent(in) :: lines(:)
    type(ft_status_t), intent(out) :: status
    integer :: unit, ios, i, n_lines, width, height, y, line_h
    character(len=:), allocatable :: fill_color, esc_line

    status = ft_status_ok()
    n_lines = size(lines)
    width = 820
    line_h = 20
    height = 84 + n_lines * line_h + 36

    open (newunit=unit, file=path, status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open SVG screenshot output: " // trim(path))
      return
    end if

    write (unit, '(a,i0,a,i0,a,i0,a,i0,a)') &
      '<svg xmlns="http://www.w3.org/2000/svg" width="', width, '" height="', height, &
      '" viewBox="0 0 ', width, ' ', height, '">'
    write (unit, '(a,i0,a,i0,a)') &
      '  <rect x="1" y="1" width="', width - 2, '" height="', height - 2, &
      '" rx="10" fill="#0d1117" stroke="#30363d" stroke-width="1.5"/>'
    write (unit, '(a,i0,a,i0,a,i0,a)') &
      '  <path d="M11 1 H', width - 11, &
      ' Q', width - 1, ' 1 ', width - 1, ' 11 V38 H1 V11 Q1 1 11 1 Z" fill="#161b22"/>'
    write (unit, '(a,i0,a)') &
      '  <line x1="1" y1="38" x2="', width - 1, '" y2="38" stroke="#30363d" stroke-width="1"/>'
    write (unit, '(a)') '  <circle cx="22" cy="20" r="5.5" fill="#ff5f56"/>'
    write (unit, '(a)') '  <circle cx="40" cy="20" r="5.5" fill="#ffbd2e"/>'
    write (unit, '(a)') '  <circle cx="58" cy="20" r="5.5" fill="#27c93f"/>'
    write (unit, '(a,i0,a,a,a)') &
      '  <text x="', width / 2, '" y="24" text-anchor="middle" fill="#8b949e" ', &
      'font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="12">', &
      ft_xml_escape(trim(title)) // '</text>'

    y = 66
    do i = 1, n_lines
      esc_line = ft_xml_escape(trim(lines(i)))
      fill_color = pick_line_color(lines(i))
      write (unit, '(a,i0,a,a,a,a,a)') &
        '  <text x="20" y="', y, '" xml:space="preserve" fill="', fill_color, &
        '" font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="13">', &
        esc_line, '</text>'
      y = y + line_h
    end do

    write (unit, '(a,i0,a,i0,a,i0,a)') &
      '  <line x1="20" y1="', height - 34, '" x2="', width - 20, &
      '" y2="', height - 34, '" stroke="#21262d" stroke-width="1"/>'
    write (unit, '(a,i0,a,a,a,a)') &
      '  <text x="20" y="', height - 14, '" fill="#6e7681" ', &
      'font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="11">', &
      ft_xml_escape(trim(footer)), '</text>'
    write (unit, '(a)') '</svg>'

    close (unit)
  end subroutine ft_write_terminal_svg

  pure function pick_line_color(line) result(color)
    character(len=*), intent(in) :: line
    character(len=:), allocatable :: color
    character(len=:), allocatable :: t

    t = trim(adjustl(line))
    if (len(t) == 0) then
      color = "#c9d1d9"
    else if (t(1:1) == "$") then
      color = "#79c0ff"
    else if (t(1:1) == "=" .or. t(1:1) == "-") then
      color = "#484f58"
    else if (index(t, "FORTRANSFORMER") == 1) then
      color = "#d2a8ff"
    else if (index(t, "passed") > 0 .or. index(t, "PASS") > 0 .or. &
             index(t, "exact=YES") > 0) then
      color = "#3fb950"
    else if (index(t, "error") == 1 .or. index(t, "FAILED") > 0) then
      color = "#f85149"
    else
      color = "#c9d1d9"
    end if
  end function pick_line_color

end module ft_terminal_svg
