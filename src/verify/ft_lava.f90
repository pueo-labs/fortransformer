!> An offline terminal lamp and script-free SVG view of next-token probabilities.
module ft_lava
  use ft_kinds, only: real64
  use ft_eval, only: ft_prob_summary_t
  use ft_ui, only: ft_ui_yellow, ft_ui_red
  implicit none
  private
  public :: ft_lava_terminal, ft_lava_svg, ft_lava_plain

contains

  subroutine ft_lava_terminal(unit, color)
    integer, intent(in) :: unit
    logical, intent(in) :: color
    integer :: x, y, w, shade
    real(real64) :: f, u, v
    character(31) :: line
    character(*), parameter :: shades = "  .:~=+*#%@"
    write (unit,'(a)') "            _______"
    write (unit,'(a)') "           /_______"//achar(92)
    do y = 1, 15
      w = 5 + y/2
      line = " "
      line(16-w:16-w) = "/"
      line(16+w:16+w) = achar(92)
      do x = 1-w, w-1
        u = real(x,real64)
        v = real(2*y,real64)
        f = 18/(1+(u+1)**2+(v-6)**2) + 14/(1+(u-3)**2+(v-15)**2) + &
            32/(1+(u+4)**2+(v-23)**2) + 8/(1+(u-6)**2+(v-26)**2) + 7/(1+(31-v)**2)
        shade = min(len(shades),1+int(3*f))
        line(16+x:16+x) = shades(shade:shade)
      end do
      if (y > 9) then
        write (unit,'(a)') ft_ui_yellow(trim(line),color)
      else
        write (unit,'(a)') ft_ui_red(trim(line),color)
      end if
    end do
    write (unit,'(a)') "    "//achar(92)//"_____________________/"
    write (unit,'(a)') "        "//achar(92)//"_____________/"
    write (unit,'(a)') "       /_______________"//achar(92)
    write (unit,'(a)') "   lava --svg > lamp.svg"
  end subroutine ft_lava_terminal

  function number(i) result(s)
    integer, intent(in) :: i
    character(:), allocatable :: s
    character(24) :: buf
    write (buf,'(i0)') i
    s = trim(buf)
  end function number

  function percent(v) result(s)
    real(real64), intent(in) :: v
    character(:), allocatable :: s
    character(24) :: buf
    write (buf,'(f7.2)') 100*v
    s = trim(adjustl(buf))//"%"
  end function percent

  !> Append-only description of the same ranked probabilities as the graphic.
  subroutine ft_lava_plain(unit, distribution)
    integer, intent(in) :: unit
    type(ft_prob_summary_t), intent(in) :: distribution
    integer :: i, k
    if (.not. allocated(distribution%entries)) return
    k = min(5,size(distribution%entries))
    do i = 1, k
      write (unit,'(a)') "Next token rank "//number(i)//" has probability "//percent(distribution%entries(i)%prob)//"."
    end do
    write (unit,'(a)') "Combined probability is "//percent(sum(distribution%entries(1:k)%prob))//"."
  end subroutine ft_lava_plain

  !> Only numerical aggregates reach the output. No model strings, tokens or paths.
  subroutine ft_lava_svg(unit, motion, distribution)
    integer, intent(in) :: unit
    logical, intent(in) :: motion
    type(ft_prob_summary_t), optional, intent(in) :: distribution
    real(real64) :: p(5)
    integer, parameter :: x(5) = [700, 646, 681, 718, 629], y(5) = [337, 235, 144, 211, 376]
    integer, parameter :: target(5) = [169, 395, 296, 367, 242], period(5) = [23, 17, 27, 15, 19]
    integer :: k, i, r, row, speed
    character(:), allocatable :: tag, fill, dy
    character(*), parameter :: glass = "M632 108 Q631 122 627 139 L555 413 Q550 431 575 444 " // &
      "Q680 468 785 444 Q810 431 805 413 L733 139 Q729 122 728 108Z"

    p = [0.38_real64, 0.23_real64, 0.13_real64, 0.08_real64, 0.05_real64]
    tag = "DEMO"
    k = 5
    if (present(distribution)) then
      tag = "MODEL"
      p = 0
      k = 0
      if (allocated(distribution%entries)) k = min(5,size(distribution%entries))
      if (k > 0) p(1:k) = distribution%entries(1:k)%prob
    end if
    call emit('<svg xmlns="http://www.w3.org/2000/svg" width="960" height="600" viewBox="0 0 960 600" role="img">')
    call emit('<title>Lava | Next-token probabilities</title>')
    call emit('<desc>'//tag//' distribution. Larger drops represent more likely tokens. Top mass '//percent(sum(p))//'</desc>')
    call emit('<defs>')
    call emit('<radialGradient id="night" cx=".71" cy=".5" r=".68"><stop stop-color="#782644"/>')
    call emit('<stop offset=".44" stop-color="#291633"/><stop offset="1" stop-color="#0c0d1c"/></radialGradient>')
    call emit('<linearGradient id="liquid" x2="0" y2="1"><stop stop-color="#611439"/>')
    call emit('<stop offset=".65" stop-color="#c62649"/><stop offset="1" stop-color="#ff942b"/></linearGradient>')
    call emit('<linearGradient id="steel"><stop stop-color="#302638"/><stop offset=".09" stop-color="#a16769"/>')
    call emit('<stop offset=".23" stop-color="#ffe6b5"/><stop offset=".31" stop-color="#bf836c"/>')
    call emit('<stop offset=".61" stop-color="#482330"/><stop offset=".85" stop-color="#26192e"/>')
    call emit('<stop offset="1" stop-color="#de8a68"/></linearGradient>')
    call emit('<radialGradient id="wax" cx=".38" cy=".73" r=".78"><stop stop-color="#fff3a7"/>')
    call emit('<stop offset=".55" stop-color="#ffb03b"/><stop offset="1" stop-color="#ff5228"/></radialGradient>')
    call emit('<clipPath id="vessel"><path d="'//glass//'"/></clipPath>')
    call emit('<filter id="merge" x="-20%" y="-30%" width="140%" height="160%"><feGaussianBlur stdDeviation="6"/>')
    call emit('<feColorMatrix values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 16 -6"/></filter>')
    call emit('<filter id="glow" x="-60%" y="-400%" width="220%" height="900%"><feGaussianBlur stdDeviation="17"/></filter>')
    call emit('</defs><rect width="960" height="600" rx="24" fill="url(#night)"/>')
    call emit('<g fill="none" stroke="#f6ad91" stroke-opacity=".14">')
    do i = 1, 3
      call emit('<circle cx="680" cy="300" r="'//number(164+32*i)//'"/>')
    end do
    call emit('</g><g fill="#ffbc8b">')
    do i = 1, 43
      call emit('<circle opacity=".45" cx="'//number(437+mod(i*113,487))//'" cy="'// &
        number(45+mod(i*i*103,500))//'" r="'//number(1+mod(i,2))//'"/>')
    end do
    call emit('<ellipse cx="680" cy="540" rx="135" ry="10" fill="#ec404a" opacity=".55" filter="url(#glow)"/></g>')
    call emit('<path d="'//glass//'" fill="url(#liquid)"/>')
    call emit('<g clip-path="url(#vessel)"><g filter="url(#merge)">')
    call emit('<ellipse cx="680" cy="459" rx="145" ry="53" fill="url(#wax)"/>')
    do i = 1, k
      if (p(i) <= 0) cycle
      r = 9+nint(64*sqrt(p(i)))
      speed = period(i)
      dy = number(target(i)-y(i))
      call emit('<ellipse cx="'//number(x(i))//'" cy="'//number(y(i))//'" rx="'//number(r)// &
        '" ry="'//number(r+r/5)//'" fill="url(#wax)">')
      if (motion) then
        call emit('<animateTransform attributeName="transform" type="translate" dur="'//number(speed)// &
          's" values="0 0; '//number((680-x(i))/2)//' '//dy//'; 0 0" repeatCount="indefinite" '// &
          'calcMode="spline" keyTimes="0;0.5;1" keySplines=".38 0 .55 1;.38 0 .55 1"/>')
      end if
      call emit('</ellipse>')
    end do
    call emit('</g></g><path d="'//glass//'" fill="none" stroke="#ffb994" stroke-width="2"/>')
    call emit('<path d="M637 132L569 408 M648 144L618 281" stroke="#ffe8c4" stroke-width="5" opacity=".43"/>')
    call emit('<path d="M622 116L632 70Q680 57 728 70L738 116Q680 126 622 116Z" fill="url(#steel)"/>')
    call emit('<ellipse cx="680" cy="70" rx="48" ry="5" fill="#623648" stroke="#f5b393"/>')
    call emit('<path d="M553 430Q680 464 807 430L757 500L785 539Q680 559 575 539L603 500Z" fill="url(#steel)"/>')
    call emit('<path d="M553 430Q680 464 807 430 M604 500Q680 512 756 500 M575 539Q680 559 785 539" '// &
      'fill="none" stroke="#ffca91" stroke-width="2"/>')
    call emit('<g font-family="monospace" fill="#fff1db" font-size="15">')
    call emit('<text x="64" y="84" letter-spacing="3" fill="#ffad74">FORTRANSFORMER</text>')
    call emit('<text x="58" y="196" font-family="Georgia,serif" font-size="112" font-style="italic">Lava</text>')
    call emit('<text x="65" y="238" font-size="17" fill="#f5c1b8">Next-token probabilities</text>')
    do i = 1, k
      row = 297+39*(i-1)
      fill = "#ff9463"
      if (i == 1) fill = "#ffda88"
      call emit('<text x="65" y="'//number(row)//'" fill="#dbabb6">0'//number(i)//'</text>')
      call emit('<rect x="106" y="'//number(row-11)//'" width="202" height="9" rx="4" fill="#462a40"/>')
      call emit('<rect x="106" y="'//number(row-11)//'" width="'//number(nint(202*p(i)))// &
        '" height="9" rx="4" fill="'//fill//'"/>')
      call emit('<text x="392" y="'//number(row)//'" text-anchor="end">'//percent(p(i))//'</text>')
    end do
    call emit('<path d="M65 485H392" stroke="#654052"/>')
    call emit('<text x="65" y="523" fill="#ffb495">'//tag//'  /  TOP '//number(k)//' MASS</text>')
    call emit('<text x="392" y="523" text-anchor="end">'//percent(sum(p))//'</text></g></svg>')
  contains
    subroutine emit(line)
      character(*), intent(in) :: line
      write (unit,'(a)') line
    end subroutine emit
  end subroutine ft_lava_svg
end module ft_lava
