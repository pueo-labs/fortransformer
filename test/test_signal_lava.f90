program test_signal_lava
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_is_finite
  use fortransformer, only: real64, ft_sci_signal_stats, ft_status_t, ft_is_ok, ft_prob_summary_t
  use ft_lava, only: ft_lava_terminal, ft_lava_svg, ft_lava_plain
  implicit none
  type(ft_status_t) :: st
  type(ft_prob_summary_t) :: dist
  real(real64) :: a, b, c, x(257)
  real(real64), parameter :: big = huge(1.0_real64), small = tiny(1.0_real64)
  integer :: u, ios, n
  character(512) :: line

  call ft_sci_signal_stats(x(:0), a,b,c,st)
  if (ft_is_ok(st)) error stop "empty signal"
  x = 0.0_real64
  call check_stats(x,0.0_real64,0.0_real64,0.0_real64)
  x = big
  call check_stats(x,big,big,big)
  x(1::2) = -big
  call check_stats(x(:256),0.0_real64,big,big)
  x = small
  call check_stats(x,small,small,small)
  x = 1.0_real64
  x(1::4) = -3.0_real64
  call check_stats(x(:256),0.0_real64,sqrt(3.0_real64),3.0_real64)
  call check_stats(x(1::2),-131.0_real64/129,sqrt(649.0_real64/129),3.0_real64)
  x(3) = ieee_value(a,ieee_quiet_nan)
  call ft_sci_signal_stats(x,a,b,c,st)
  if (ft_is_ok(st)) error stop "NaN signal"
  x(3) = ieee_value(a,ieee_positive_inf)
  call ft_sci_signal_stats(x,a,b,c,st)
  if (ft_is_ok(st)) error stop "infinite signal"

  open(newunit=u, status="scratch", action="readwrite", form="formatted")
  call ft_lava_terminal(u,.false.)
  call ft_lava_svg(u,.true.)
  rewind(u)
  n = 0
  do
    read(u,'(a)',iostat=ios) line
    if (is_iostat_end(ios)) exit
    if (ios /= 0 .or. index(line,achar(27)) /= 0) error stop "escape or read failure"
    if (index(line,"animateTransform") > 0) n = n+1
  end do
  if (n /= 5) error stop "expected five moving drops"
  rewind(u)
  allocate(dist%entries(2))
  dist%entries%prob = [0.5_real64,0.25_real64]
  call ft_lava_plain(u,dist)
  call ft_lava_svg(u,.false.,dist)
  rewind(u)
  n = 0
  do
    read(u,'(a)',iostat=ios) line
    if (is_iostat_end(ios)) exit
    if (ios /= 0 .or. index(line,"animate") > 0) error stop "still SVG"
    if (index(line,"75.00%") > 0) n = n+1
  end do
  close(u)
  if (n /= 3) error stop "combined probability differs in description, label or plain text"
  print '(a)', "test_signal_lava: signal statistics and lamp output passed"
contains
  subroutine check_stats(values, expected_mean, expected_rms, expected_peak)
    real(real64), intent(in) :: values(:), expected_mean, expected_rms, expected_peak
    real(real64) :: tol
    call ft_sci_signal_stats(values,a,b,c,st)
    if (.not. ft_is_ok(st) .or. .not. all(ieee_is_finite([a,b,c]))) error stop "signal status"
    tol = 16*epsilon(a)
    if (abs(a-expected_mean) > tol*abs(expected_mean)) error stop "mean"
    if (abs(b-expected_rms) > tol*expected_rms) error stop "RMS"
    if (abs(c-expected_peak) > tol*expected_peak) error stop "peak"
  end subroutine check_stats
end program test_signal_lava
