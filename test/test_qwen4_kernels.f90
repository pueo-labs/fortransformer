!> Offline checks of the isolated qwen4exp text kernels. Hand-computed cases
!> and binary64 oracles written from the equations, not from the kernel loops:
!> the recurrence is unrolled backward without a state, convolutions index the
!> full history, selections are found by counting better entries, and
!> attention is recomputed from the whole prompt for every token.
program test_qwen4_kernels
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_kernels_ref, only: ft_rope_table_ref
  use ft_qwen4_ref
  implicit none
  integer, parameter :: dp = real64
  integer(int64) :: seed = 20261214_int64
  real(dp) :: worst = 0.0_dp
  type(ft_status_t) :: st

  call test_rope()
  call test_conv()
  call test_residual()
  call test_ple()
  call test_delta()
  call test_linear()
  call test_selection()
  call test_sparse()
  call test_pooled_position()
  call test_experts()
  print '(a,es9.2)', "test_qwen4_kernels: all checks passed, largest scaled oracle difference ", worst

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(*), intent(in) :: what
    if (.not. ok) then
      print '(a)', "FAILED: "//what
      error stop "test_qwen4_kernels"
    end if
  end subroutine check

  subroutine good(what)
    character(*), intent(in) :: what
    if (.not. ft_is_ok(st)) print '(a)', st%message
    call check(ft_is_ok(st), what)
  end subroutine good

  subroutine bad(what)
    character(*), intent(in) :: what
    call check(st%code == FT_ERR_INVALID_ARG, what)
  end subroutine bad

  !> Largest difference divided by max(1, largest expected magnitude).
  subroutine near(got, want, tol, what)
    real(real32), intent(in) :: got(:)
    real(dp), intent(in) :: want(:)
    real(dp), intent(in) :: tol
    character(*), intent(in) :: what
    real(dp) :: err
    call check(size(got) == size(want), what//" size")
    err = maxval(abs(real(got, dp) - want)) / max(1.0_dp, maxval(abs(want)))
    worst = max(worst, err)
    if (.not. err <= tol) print '(a,es12.4)', what, err
    call check(err <= tol, what)
  end subroutine near

  logical function same(a, b)
    real(real32), intent(in) :: a(:), b(:)
    same = size(a) == size(b)
    if (same) same = all(abs(a - b) <= 0.0_real32)
  end function same

  !> Uniform values in (-1, 1) from a small Lehmer generator.
  subroutine fill(a)
    real(real32), intent(out) :: a(:)
    integer :: i
    do i = 1, size(a)
      seed = mod(seed * 48271_int64, 2147483647_int64)
      a(i) = real(2.0_dp * real(seed, dp) / 2147483647.0_dp - 1.0_dp, real32)
    end do
  end subroutine fill

  subroutine make1(a, n)
    real(real32), allocatable, intent(out) :: a(:)
    integer, intent(in) :: n
    allocate (a(n))
    call fill(a)
  end subroutine make1

  subroutine make2(a, n1, n2)
    real(real32), allocatable, intent(out) :: a(:, :)
    integer, intent(in) :: n1, n2
    integer :: i
    allocate (a(n1, n2))
    do i = 1, n2
      call fill(a(:, i))
    end do
  end subroutine make2

  subroutine make3(a, n1, n2, n3)
    real(real32), allocatable, intent(out) :: a(:, :, :)
    integer, intent(in) :: n1, n2, n3
    integer :: i, j
    allocate (a(n1, n2, n3))
    do j = 1, n3
      do i = 1, n2
        call fill(a(:, i, j))
      end do
    end do
  end subroutine make3

  elemental real(dp) function sig(x)
    real(dp), intent(in) :: x
    sig = 0.5_dp * (1.0_dp + tanh(0.5_dp * x))
  end function sig

  elemental real(dp) function silu(x)
    real(dp), intent(in) :: x
    silu = x * sig(x)
  end function silu

  function rms(x, w, eps) result(y)
    real(dp), intent(in) :: x(:)
    real(real32), intent(in) :: w(:), eps
    real(dp) :: y(size(x))
    y = x * real(w, dp) / sqrt(sum(x**2) / size(x) + real(eps, dp))
  end function rms

  function mul(w, x) result(y)
    real(real32), intent(in) :: w(:, :)
    real(dp), intent(in) :: x(:)
    real(dp) :: y(size(w, 2))
    y = matmul(x, real(w, dp))
  end function mul

  ! ---------------------------------------------------------------- position
  subroutine test_rope()
    integer, parameter :: sections(4) = [11, 11, 10, 0]
    real(real32) :: cs(32), sn(32), c1(32), s1(32)
    integer(int32) :: p(4)
    integer :: axis, j, n
    integer(int32), parameter :: where_to(4) = [0, 1, 4095, 1048575]

    ! A text position on all three axes is the ordinary one-axis table.
    do j = 1, 4
      p = [where_to(j), where_to(j), where_to(j), 0_int32]
      call ft_qwen4_rope_table_ref(cs, sn, p, sections, 64, 1.0e7_real32, st)
      call good("text rope")
      call ft_rope_table_ref(c1, s1, int(where_to(j)), 64, 1.0e7_real32)
      call check(same(cs, c1) .and. same(sn, s1), "text positions reduce to one axis")
    end do
    ! One moving axis turns pairs axis, axis+3, ... and no others.
    do axis = 1, 4
      p = 0
      p(axis) = 7
      call ft_qwen4_rope_table_ref(cs, sn, p, sections, 64, 1.0e7_real32, st)
      call good("single axis rope")
      n = 0
      do j = 0, 31
        if (axis < 4 .and. mod(j, 3) == axis - 1) then
          n = n + 1
          call near([cs(j + 1), sn(j + 1)], [cos(7 * 1.0e7_dp**(-j / 32.0_dp)), sin(7 * 1.0e7_dp**(-j / 32.0_dp))], &
                    2.0e-5_dp, "interleaved frequency")
        else
          call check(same([cs(j + 1), sn(j + 1)], [1.0_real32, 0.0_real32]), "untouched rotary pair")
        end if
      end do
      call check(n == sections(axis), "rotary section length")
    end do
    call ft_qwen4_rope_table_ref(cs, sn, [1, 1, 1, 0], [11, 11, 9, 0], 64, 1.0e7_real32, st)
    call bad("short sections")
    call ft_qwen4_rope_table_ref(cs, sn, [-1, 1, 1, 0], sections, 64, 1.0e7_real32, st)
    call bad("negative position")
    call ft_qwen4_rope_table_ref(cs(:31), sn, [1, 1, 1, 0], sections, 64, 1.0e7_real32, st)
    call bad("short table")
    call ft_qwen4_rope_table_ref(cs, sn, [1, 1, 1, 0], sections, 64, 0.0_real32, st)
    call bad("zero frequency base")
  end subroutine test_rope

  ! ------------------------------------------------------------- convolution
  subroutine test_conv()
    real(real32) :: w(4, 1), x(1, 13), y(1, 13), hist(9, 1), want(13)
    real(real32), allocatable :: wr(:, :), xr(:, :), yr(:, :), ys(:, :), h(:, :), hs(:, :)
    real(dp) :: acc
    integer :: dil, c, t, k, a, mode, cut
    integer, parameter :: ends(4) = [1, 3, 8, 20]

    ! The newest input meets the last coefficient. Older ones lie 3 apart.
    w(:, 1) = [1.0, 10.0, 100.0, 1000.0]
    x = 0.0
    x(1, 1) = 1.0
    hist = 0.0
    call ft_qwen4_conv_ref(y, hist, x, w, 3, .true., st)
    call good("impulse")
    want = 0.0
    want([1, 4, 7, 10]) = [1000.0, 100.0, 10.0, 1.0]
    call check(same(y(1, :), want), "dilated impulse response")
    call check(all(abs(hist) <= 0.0), "an impulse leaves the window after nine steps")
    ! The oldest cached input is used by the first token and then dropped.
    hist = 0.0
    hist(1, 1) = 2.0
    call ft_qwen4_conv_ref(y(:, :2), hist, x(:, 2:3), w, 3, .true., st)
    call check(same(y(1, :2), [2.0, 0.0]), "window edge")

    call make2(wr, 4, 5)
    call make2(xr, 5, 20)
    allocate (yr(5, 20), ys(5, 20))
    do mode = 1, 2
      dil = 2 * mode - 1
      allocate (h(3 * dil, 5), hs(3 * dil, 5))
      h = 0.0
      call ft_qwen4_conv_ref(yr, h, xr, wr, dil, mode == 2, st)
      call good("random convolution")
      do t = 1, 20
        do c = 1, 5
          acc = 0.0_dp
          do k = 0, 3
            if (t - k * dil >= 1) acc = acc + real(wr(4 - k, c), dp) * real(xr(c, t - k * dil), dp)
          end do
          call near([yr(c, t)], [acc], 5.0e-7_dp, "convolution oracle")
        end do
      end do
      ! Chunks shorter and longer than the window, then single steps.
      hs = 0.0
      a = 1
      do cut = 1, 4
        call ft_qwen4_conv_ref(ys(:, a:ends(cut)), hs, xr(:, a:ends(cut)), wr, dil, mode == 2, st)
        a = ends(cut) + 1
      end do
      call check(same(pack(ys, .true.), pack(yr, .true.)), "chunked convolution")
      call check(same(pack(hs, .true.), pack(h, .true.)), "chunked convolution state")
      hs = 0.0
      do t = 1, 20
        call ft_qwen4_conv_ref(ys(:, t:t), hs, xr(:, t:t), wr, dil, mode == 2, st)
      end do
      call check(same(pack(ys, .true.), pack(yr, .true.)), "stepped convolution")
      call check(same(pack(hs, .true.), pack(h, .true.)), "stepped convolution state")
      deallocate (h, hs)
    end do
    call ft_qwen4_conv_ref(y, hist, x, w, 2, .true., st)
    call bad("history length")
    call ft_qwen4_conv_ref(y(:, :12), hist, x, w, 3, .true., st)
    call bad("output length")
    call ft_qwen4_conv_ref(y, hist, x, w, 0, .true., st)
    call bad("zero dilation")
    call ft_qwen4_conv_ref(y, hist, x, w, huge(1), .true., st)
    call bad("oversized dilation")
  end subroutine test_conv

  ! ---------------------------------------------------------- residual mixing
  subroutine test_residual()
    type(ft_qwen4_hc_t) :: w
    real(real32) :: x(6, 4), mixed(6), inject(4), none(0), block(6), before(6, 4)
    real(dp) :: n(24), lo(7), g(24), want(6)
    integer :: s

    w%n_embd = 6
    w%hc = 4
    w%low_rank = 3
    w%eps = 1.0e-6
    call make2(w%norm, 6, 4)
    call make2(w%down, 24, 7)
    call make2(w%up, 3, 24)
    do s = 1, 4
      call fill(x(:, s))
    end do
    call ft_qwen4_hc_mix_ref(mixed, inject, x, w, st)
    call good("mixer")
    do s = 1, 4
      n(6 * s - 5:6 * s) = rms(real(x(:, s), dp), w%norm(:, s), w%eps)
    end do
    lo = mul(w%down, n) / 4
    g = n * sig(mul(w%up, silu(lo(1:3))))
    want = sum(reshape(g, [6, 4]), dim=2) / 4
    call near(mixed, want, 1.0e-6_dp, "mixer oracle")
    call near(inject, lo(4:7), 1.0e-6_dp, "inject oracle")

    ! The head uses the same matrices without the inject rows.
    w%has_inject = .false.
    call ft_qwen4_hc_mix_ref(mixed, none, x, w, st)
    call bad("unexpected inject rows")
    w%down = w%down(:, 1:3)
    call ft_qwen4_hc_mix_ref(mixed, none, x, w, st)
    call good("head mixer")
    call near(mixed, want, 1.0e-6_dp, "head mixer oracle")

    ! Constant streams normalize to 1, a zero gate halves: mean(gamma)/2.
    x = 3.0
    w%norm(:, 1) = 1.0
    w%norm(:, 2) = 2.0
    w%norm(:, 3) = 3.0
    w%norm(:, 4) = 6.0
    w%up = 0.0
    call ft_qwen4_hc_mix_ref(mixed, none, x, w, st)
    call near(mixed, spread(1.5_dp, 1, 6), 1.0e-6_dp, "hand mixer")
    x = 0.0
    call ft_qwen4_hc_mix_ref(mixed, none, x, w, st)
    call check(all(abs(mixed) <= 0.0), "zero residual stays finite")
    w%hc = 1
    call ft_qwen4_hc_mix_ref(mixed, none, x(:, 1:1), w, st)
    call bad("single stream")

    call fill(block)
    do s = 1, 4
      call fill(x(:, s))
    end do
    before = x
    call ft_qwen4_hc_combine_ref(x, block, [0.0, 0.0, 0.0, 0.0], st)
    call good("combine")
    call check(same(pack(x, .true.), pack(before + spread(block, 2, 4), .true.)), "zero inject is a plain add")
    x = before
    inject = [200.0, -200.0, 1.0, -0.5]
    call ft_qwen4_hc_combine_ref(x, block, inject, st)
    call check(same(x(:, 2), before(:, 2)), "closed stream")
    do s = 1, 4
      call near(x(:, s), before(:, s) + 2 * sig(real(inject(s), dp)) * real(block, dp), 1.0e-6_dp, "combine oracle")
    end do
    call ft_qwen4_hc_combine_ref(x, block(:5), inject, st)
    call bad("combine width")
    call ft_qwen4_hc_combine_ref(x, block, inject(:3), st)
    call bad("combine streams")
  end subroutine test_residual

  ! ------------------------------------------------------ per-layer embedding
  subroutine test_ple()
    integer, parameter :: d = 6, hc = 3, nt = 14
    type(ft_qwen4_ple_t) :: w
    real(real32) :: x(d, hc, nt), x0(d, hc, nt), e(d, nt), hist(9, d * hc), y(d, hc, nt), z(d, hc, 5)
    real(dp) :: normed(d, hc, nt), gated(d, hc, nt), s, acc, want(d)
    integer :: t, h, i, k, c

    call near([ft_qwen4_ple_gate_ref(0.0), ft_qwen4_ple_gate_ref(-4.0), ft_qwen4_ple_gate_ref(9.0), &
               ft_qwen4_ple_gate_ref(1.0e-9), ft_qwen4_ple_gate_ref(-1.0e-9)], &
              [0.5_dp, sig(-2.0_dp), sig(3.0_dp), sig(1.0e-3_dp), sig(-1.0e-3_dp)], 1.0e-7_dp, "signed root gate")
    call check(ft_qwen4_ple_gate_ref(0.0) < ft_qwen4_ple_gate_ref(1.0e-9), "gate steps at zero")

    w%n_embd = d
    w%hc = hc
    w%kernel = 4
    w%dilation = 3
    w%eps = 1.0e-6
    call make2(w%key, d, d * hc)
    call make2(w%value, d, d)
    call make2(w%conv, 4, d * hc)
    call make2(w%norm_key, d, hc)
    call make2(w%norm_query, d, hc)
    call make2(w%norm_conv, d, hc)
    do t = 1, nt
      call fill(e(:, t))
      do h = 1, hc
        call fill(x0(:, h, t))
      end do
    end do
    x = x0
    hist = 0.0
    call ft_qwen4_ple_ref(x, hist, e, w, st)
    call good("per-layer embedding")
    do t = 1, nt
      do h = 1, hc
        s = sum(rms(mul(w%key(:, (h - 1) * d + 1:h * d), real(e(:, t), dp)), w%norm_key(:, h), w%eps) * &
                rms(real(x0(:, h, t), dp), w%norm_query(:, h), w%eps)) / sqrt(real(d, dp))
        gated(:, h, t) = mul(w%value, real(e(:, t), dp)) * sig(sign(sqrt(max(abs(s), 1.0e-6_dp)), s))
        normed(:, h, t) = rms(gated(:, h, t), w%norm_conv(:, h), w%eps)
        do i = 1, d
          c = (h - 1) * d + i
          acc = 0.0_dp
          do k = 0, 3
            if (t - 3 * k >= 1) acc = acc + real(w%conv(4 - k, c), dp) * normed(i, h, t - 3 * k)
          end do
          want(i) = real(x0(i, h, t), dp) + gated(i, h, t) + silu(acc)
        end do
        call near(x(:, h, t), want, 2.0e-6_dp, "per-layer embedding oracle")
      end do
    end do
    ! Split at 5, continue, and compare with one call.
    y = x0
    hist = 0.0
    call ft_qwen4_ple_ref(y(:, :, 1:5), hist, e(:, 1:5), w, st)
    do t = 6, nt
      call ft_qwen4_ple_ref(y(:, :, t:t), hist, e(:, t:t), w, st)
    end do
    call check(same(pack(y, .true.), pack(x, .true.)), "chunked per-layer embedding")
    ! A second prompt matches a fresh run only after the history is cleared.
    z = x0(:, :, 6:10)
    call ft_qwen4_ple_ref(z, hist, e(:, 6:10), w, st)
    y(:, :, 1:5) = x0(:, :, 6:10)
    hist = 0.0
    call ft_qwen4_ple_ref(y(:, :, 1:5), hist, e(:, 6:10), w, st)
    call check(.not. same(pack(y(:, :, 1:5), .true.), pack(z, .true.)), "stale embedding history is visible")
    do t = 6, 10
      do h = 1, hc
        do i = 1, d
          c = (h - 1) * d + i
          acc = 0.0_dp
          do k = 0, 3
            if (t - 3 * k >= 6) acc = acc + real(w%conv(4 - k, c), dp) * normed(i, h, t - 3 * k)
          end do
          want(i) = real(x0(i, h, t), dp) + gated(i, h, t) + silu(acc)
        end do
        call near(y(:, h, t - 5), want, 2.0e-6_dp, "second embedding prompt after reset")
      end do
    end do

    ! No key: the gate is 1/2. No convolution: x + value/2.
    w%key = 0.0
    w%conv = 0.0
    x = x0
    call ft_qwen4_ple_ref(x, hist, e, w, st)
    call near(x(:, 2, 3), x0(:, 2, 3) + mul(w%value, real(e(:, 3), dp)) / 2, 1.0e-6_dp, "half gate")
    call ft_qwen4_ple_ref(x, hist(:8, :), e, w, st)
    call bad("embedding history")
    call ft_qwen4_ple_ref(x, hist, e(:5, :), w, st)
    call bad("embedding width")
    deallocate (w%norm_key)
    call ft_qwen4_ple_ref(x, hist, e, w, st)
    call bad("missing embedding norm")
  end subroutine test_ple

  ! --------------------------------------------------------------- delta rule
  subroutine test_delta()
    real(real32) :: y(1, 4), s(1, 1, 4), q(1, 2), k(1, 2), v(1, 4), g(4), beta(4)
    ! Width 1. S = 0 + 1*(2-0)/2 = 1, then S = 1/2 + (2-1/2)/2 = 5/4.
    s = 0.0
    q = 1.0
    k = 1.0
    v = 2.0
    beta = 0.5
    g = 0.0
    call ft_qwen4_delta_step_ref(y, s, q, k, v, g, beta, st)
    call good("delta rule")
    call near(y(1, :), spread(1.0_dp, 1, 4), 0.0_dp, "first delta step")
    g = log(0.5)
    call ft_qwen4_delta_step_ref(y, s, q, k, v, g, beta, st)
    call near(y(1, :), spread(1.25_dp, 1, 4), 1.0e-7_dp, "second delta step")
    ! Value heads 1..4 read key heads 1, 2, 1, 2.
    s = 0.0
    q(1, :) = [1.0, 10.0]
    g = 0.0
    beta = 1.0
    v(1, :) = [1.0, 2.0, 3.0, 4.0]
    call ft_qwen4_delta_step_ref(y, s, q, k, v, g, beta, st)
    call near(y(1, :), [1.0_dp, 20.0_dp, 3.0_dp, 40.0_dp], 0.0_dp, "cyclic key heads")
    call ft_qwen4_delta_step_ref(y(:, :3), s(:, :, :3), q, k, v(:, :3), g(:3), beta(:3), st)
    call bad("head ratio")
    call ft_qwen4_delta_step_ref(y, s, q, k, v, g(:3), beta, st)
    call bad("decay count")
    g(2) = 89.0
    call ft_qwen4_delta_step_ref(y, s, q, k, v, g, beta, st)
    call bad("overflowing decay")
  end subroutine test_delta

  subroutine test_linear()
    integer, parameter :: ne = 7, d = 4, hk = 2, hv = 4, nt = 11, ch = 2 * d * hk + d * hv
    type(ft_qwen4_linear_t) :: w
    type(ft_qwen4_linear_state_t) :: state, fresh
    real(real32) :: x(ne, nt), y(ne, nt), z(ne, nt)
    real(dp) :: want(ne, nt)
    integer :: t, a, cut
    integer, parameter :: ends(4) = [1, 3, 7, 11]

    w%n_embd = ne
    w%d_head = d
    w%n_key = hk
    w%n_value = hv
    w%kernel = 4
    w%eps = 1.0e-6
    call make2(w%qkvz, ne, ch + d * hv)
    call make2(w%conv, 4, ch)
    call make2(w%beta_alpha, ne, 2 * hv)
    call make2(w%out, d * hv, ne)
    call make1(w%a, hv)
    w%a = -abs(w%a)
    call make1(w%dt, hv)
    call make1(w%norm, d)
    do t = 1, nt
      call fill(x(:, t))
    end do
    call ft_qwen4_linear_init(state, w, st)
    call good("linear init")
    call ft_qwen4_linear_ref(y, state, x, w, st)
    call good("linear attention")
    do t = 1, nt
      want(:, t) = linear_oracle(w, x(:, 1:t))
      call near(y(:, t), want(:, t), 5.0e-6_dp, "linear attention oracle")
    end do

    call ft_qwen4_linear_init(fresh, w, st)
    a = 1
    do cut = 1, 4
      call ft_qwen4_linear_ref(z(:, a:ends(cut)), fresh, x(:, a:ends(cut)), w, st)
      a = ends(cut) + 1
    end do
    call check(same(pack(z, .true.), pack(y, .true.)), "chunked linear attention")
    call check(same(pack(fresh%s, .true.), pack(state%s, .true.)), "chunked recurrent state")
    call check(same(pack(fresh%hist, .true.), pack(state%hist, .true.)), "chunked convolution history")
    call ft_qwen4_linear_reset(fresh)
    do t = 1, nt
      call ft_qwen4_linear_ref(z(:, t:t), fresh, x(:, t:t), w, st)
    end do
    call check(same(pack(z, .true.), pack(y, .true.)), "stepped linear attention after reset")

    ! Prompt B on a used state differs. After reset it matches the oracle.
    call ft_qwen4_linear_ref(z(:, 1:4), state, x(:, 5:8), w, st)
    call check(.not. same(z(:, 4), real(linear_oracle(w, x(:, 5:8)), real32)), "stale recurrent state is visible")
    call check(maxval(abs(real(z(:, 4), dp) - linear_oracle(w, x(:, 5:8)))) > 1.0e-4_dp, "stale state is not rounding")
    call ft_qwen4_linear_reset(state)
    call ft_qwen4_linear_ref(z(:, 1:4), state, x(:, 5:8), w, st)
    do t = 1, 4
      call near(z(:, t), linear_oracle(w, x(:, 5:4 + t)), 5.0e-6_dp, "second prompt after reset")
    end do

    fresh = state
    call ft_qwen4_linear_ref(z(:, 1:3), state, x(:, 1:4), w, st)
    call bad("linear output shape")
    z(:, 1:1) = x(:, 1:1)
    z(2, 1) = transfer(2139095040_int32, 0.0_real32)
    call ft_qwen4_linear_ref(y(:, 1:1), state, z(:, 1:1), w, st)
    call bad("infinite linear input")
    w%dt(1) = 1.0e30
    w%a(1) = 1.0
    call ft_qwen4_linear_ref(z(:, 1:4), state, x(:, 1:4), w, st)
    call bad("linear decay range")
    call check(same(pack(fresh%s, .true.), pack(state%s, .true.)) .and. &
               same(pack(fresh%hist, .true.), pack(state%hist, .true.)), "rejection keeps the recurrent state")
    w%n_key = 3
    call ft_qwen4_linear_init(fresh, w, st)
    call bad("linear head ratio")
    w%n_key = 0
    call ft_qwen4_linear_init(fresh, w, st)
    call bad("zero key heads")
  end subroutine test_linear

  !> Output for the last token of a whole prompt, without a recurrent state.
  !> With r = q, walk t = T..1: c = beta_t (k_t . r), add c v_t, then
  !> r = exp(g_t) (r - c k_t). The sum is S_T^T q, the unrolled recurrence.
  function linear_oracle(w, x) result(y)
    type(ft_qwen4_linear_t), intent(in) :: w
    real(real32), intent(in) :: x(:, :)
    real(dp) :: y(w%n_embd)
    real(dp), allocatable :: p(:, :), ba(:, :), act(:, :), r(:), kt(:), o(:), all_o(:)
    real(dp) :: c
    integer :: d, nk, ch, nt, t, j, h, m, i

    d = w%d_head
    nk = d * w%n_key
    ch = 2 * nk + d * w%n_value
    nt = size(x, 2)
    p = matmul(transpose(real(w%qkvz, dp)), real(x, dp))
    ba = matmul(transpose(real(w%beta_alpha, dp)), real(x, dp))
    allocate (act(ch, nt), all_o(d * w%n_value))
    act = 0.0_dp
    do t = 1, nt
      do j = max(1, t - w%kernel + 1), t
        act(:, t) = act(:, t) + real(w%conv(w%kernel - (t - j), :), dp) * p(1:ch, j)
      end do
    end do
    act = silu(act)
    do h = 1, w%n_value
      m = mod(h - 1, w%n_key)
      r = unit(act(m * d + 1:(m + 1) * d, nt), w%eps)
      o = spread(0.0_dp, 1, d)
      do t = nt, 1, -1
        kt = unit(act(nk + m * d + 1:nk + (m + 1) * d, t), w%eps)
        c = sig(ba(h, t)) * sum(kt * r)
        o = o + c * act(2 * nk + (h - 1) * d + 1:2 * nk + h * d, t)
        r = (r - c * kt) * exp(real(w%a(h), dp) * log(1.0_dp + exp(ba(w%n_value + h, t) + real(w%dt(h), dp))))
      end do
      i = (h - 1) * d
      all_o(i + 1:i + d) = rms(o / sqrt(real(d, dp)), w%norm, w%eps) * sig(p(ch + i + 1:ch + i + d, nt))
    end do
    y = mul(w%out, all_o)
  end function linear_oracle

  function unit(x, eps) result(y)
    real(dp), intent(in) :: x(:)
    real(real32), intent(in) :: eps
    real(dp) :: y(size(x))
    y = x / sqrt(sum(x**2) + real(eps, dp))
  end function unit

  ! ---------------------------------------------------------------- selection
  subroutine test_selection()
    integer :: idx(3)
    logical :: keep(12)
    real(real32) :: nan

    call ft_qwen4_top_ref(idx, [1.0, 5.0, 3.0, 5.0, 3.0], st)
    call good("top entries")
    call check(all(idx == [2, 4, 3]), "ties keep the lower index")
    call ft_qwen4_top_ref(idx, [0.0, 0.0, 0.0, 0.0], st)
    call check(all(idx == [1, 2, 3]), "all tied")
    call ft_qwen4_top_ref(idx, [1.0, 2.0], st)
    call bad("too many entries")
    nan = transfer(2143289344_int32, 0.0_real32)
    call ft_qwen4_top_ref(idx, [1.0, nan, 2.0, 3.0], st)
    call bad("nonfinite score")

    ! Before the first block completes only the tail is visible.
    call ft_qwen4_select_ref(keep(:3), [real(real32) ::], 4, 4, st)
    call good("tail only")
    call check(all(keep(:3)), "sequence start")
    call ft_qwen4_select_ref(keep(:4), [0.0], 4, 4, st)
    call check(all(keep(:4)), "first complete block")
    ! Eleven cells: blocks 1-4 and 5-8, tail 9-11, budget for one block.
    call ft_qwen4_select_ref(keep(:11), [1.0, 2.0], 4, 4, st)
    call check(all(keep(:11) .eqv. [.false., .false., .false., .false., .true., .true., .true., .true., &
                                    .true., .true., .true.]), "best block and tail")
    call ft_qwen4_select_ref(keep(:11), [2.0, 2.0], 4, 4, st)
    call check(all(keep(1:4)) .and. .not. any(keep(5:8)) .and. all(keep(9:11)), "tied blocks")
    ! The twelfth cell closes block 3, so the current token has to compete.
    call ft_qwen4_select_ref(keep, [3.0, 2.0, 1.0], 4, 8, st)
    call check(all(keep(1:8)) .and. .not. any(keep(9:12)), "no tail at a block edge")
    call ft_qwen4_select_ref(keep, [3.0, 2.0], 4, 8, st)
    call bad("score count")
    call ft_qwen4_select_ref(keep, [3.0, 2.0, 1.0], 4, 6, st)
    call bad("budget not a multiple")
    call ft_qwen4_select_ref(keep, spread(1.0, 1, 12), 1, 6, st)
    call bad("pool of one")
  end subroutine test_selection

  ! --------------------------------------------------------- sparse attention
  subroutine test_sparse()
    integer, parameter :: ne = 9, nt = 23
    type(ft_qwen4_qsa_t) :: w
    type(ft_qwen4_qsa_state_t) :: state, other
    real(real32) :: x(ne, nt), y(ne, nt), z(ne, nt)
    logical :: keep(nt, nt), one(nt, nt), want_keep(nt), dropped
    integer(int32) :: pos(nt)
    real(dp) :: want(ne)
    integer :: t, a, cut
    integer, parameter :: ends(5) = [2, 3, 9, 16, 23]

    w%n_embd = ne
    w%n_head = 4
    w%n_kv = 2
    w%d_head = 8
    w%n_index = 3
    w%d_index = 6
    w%pool = 4
    w%budget = 8
    w%n_rot = 6
    w%sections = [1, 1, 1, 0]
    w%freq_base = 1.0e4
    w%eps = 1.0e-6
    call make2(w%q, ne, 64)
    call make2(w%k, ne, 16)
    call make2(w%v, ne, 16)
    call make2(w%out, 32, ne)
    call make1(w%q_norm, 8)
    call make1(w%k_norm, 8)
    call make2(w%index_q, ne, 18)
    call make2(w%index_k, ne, 6)
    call make1(w%index_q_norm, 6)
    call make1(w%index_k_norm, 6)
    do t = 1, nt
      call fill(x(:, t))
      pos(t) = int(t - 1, int32)
    end do
    call ft_qwen4_qsa_init(state, w, nt, st)
    call good("sparse init")
    call ft_qwen4_qsa_ref(y, state, x, pos, w, st, keep)
    call good("sparse attention")
    dropped = .false.
    do t = 1, nt
      call sparse_oracle(w, x(:, 1:t), pos(1:t), want, want_keep(1:t))
      call check(all(keep(1:t, t) .eqv. want_keep(1:t)) .and. .not. any(keep(t + 1:, t)), "selection oracle")
      call check(count(keep(:, t)) == min(t / 4, 2) * 4 + mod(t, 4), "selection size")
      if (mod(t, 4) == 0) dropped = dropped .or. .not. keep(t, t)
      call near(y(:, t), want, 5.0e-6_dp, "sparse attention oracle")
    end do
    call check(any(.not. keep(1:4, nt)) .or. any(.not. keep(9:12, nt)), "fixture exceeds the budget")
    call check(dropped, "fixture drops the block of a current token")

    ! Chunks that split and that complete blocks, then single steps.
    call ft_qwen4_qsa_init(other, w, nt + 5, st)
    a = 1
    do cut = 1, 5
      call ft_qwen4_qsa_ref(z(:, a:ends(cut)), other, x(:, a:ends(cut)), pos(a:ends(cut)), w, st, one(1:ends(cut), a:ends(cut)))
      call good("sparse chunk")
      call check(all(one(1:ends(cut), a:ends(cut)) .eqv. keep(1:ends(cut), a:ends(cut))), "chunked selection")
      a = ends(cut) + 1
    end do
    call check(same(pack(z, .true.), pack(y, .true.)), "chunked sparse attention")
    call ft_qwen4_qsa_reset(other)
    do t = 1, nt
      call ft_qwen4_qsa_ref(z(:, t:t), other, x(:, t:t), pos(t:t), w, st)
    end do
    call check(same(pack(z, .true.), pack(y, .true.)), "stepped sparse attention after reset")

    ! A different, shorter prompt at an offset must not see old cells.
    call ft_qwen4_qsa_reset(state)
    call ft_qwen4_qsa_ref(z(:, 1:6), state, x(:, 13:18), pos(13:18), w, st)
    call good("second sparse prompt")
    do t = 1, 6
      call sparse_oracle(w, x(:, 13:12 + t), pos(13:12 + t), want, want_keep(1:t))
      call near(z(:, t), want, 5.0e-6_dp, "second sparse prompt after reset")
    end do

    ! Rejections leave the cache usable.
    call ft_qwen4_qsa_ref(z(:, 1:1), state, x(:, 1:1), pos(18:18), w, st)
    call bad("repeated position")
    call ft_qwen4_qsa_ref(z(:, 1:18), state, x(:, 1:18), [(int(100 + t, int32), t=1, 18)], w, st)
    call check(st%code == FT_ERR_LIMIT, "full cache")
    call ft_qwen4_qsa_ref(z(:, 1:2), state, x(:8, 1:2), pos(19:20), w, st)
    call bad("sparse input width")
    x(1, 1) = transfer(2143289344_int32, 0.0_real32)
    call ft_qwen4_qsa_ref(z(:, 1:3), state, x(:, [1, 1, 1]), pos(19:21), w, st)
    call bad("nonfinite sparse input")
    call check(state%n == 6, "rejection keeps the cache length")
    call ft_qwen4_qsa_ref(z(:, 7:7), state, x(:, 19:19), pos(19:19), w, st)
    call good("cache after rejection")
    call sparse_oracle(w, x(:, 13:19), pos(13:19), want, want_keep(1:7))
    call near(z(:, 7), want, 5.0e-6_dp, "cache after rejection")

    call ft_qwen4_qsa_init(other, w, huge(1), st)
    call check(st%code == FT_ERR_LIMIT, "unbounded cache")
    call ft_qwen4_qsa_ref(z(:, 1:1), other, x(:, 2:2), pos(2:2), w, st)
    call bad("cache without storage")
    w%budget = 6
    call ft_qwen4_qsa_init(other, w, nt, st)
    call bad("sparse budget")
    w%budget = 8
    w%n_kv = 3
    call ft_qwen4_qsa_init(other, w, nt, st)
    call bad("grouped heads")
  end subroutine test_sparse

  !> The memory rotates a pooled key at [p, y, x, p], but a text query at
  !> [p, p, p, 0]. Only a pair on the fourth axis tells them apart. With a zero
  !> there, block 2 scores 2.0 and wins. Rotating its second pair by one radian
  !> (frequency 0.01 at position 100) lowers that to 1.081, so block 1 is kept.
  subroutine test_pooled_position()
    type(ft_qwen4_qsa_t) :: w
    type(ft_qwen4_qsa_state_t) :: state
    real(real32) :: x(4, 4), y(4, 4), eye(4, 4)
    logical :: keep(4, 4)
    integer :: i

    eye = 0.0
    do i = 1, 4
      eye(i, i) = 1.0
    end do
    w%n_embd = 4
    w%n_head = 1
    w%n_kv = 1
    w%d_head = 4
    w%n_index = 1
    w%d_index = 4
    w%pool = 2
    w%budget = 2
    w%n_rot = 4
    w%sections = [1, 0, 0, 1]
    w%freq_base = 1.0e4
    w%eps = 1.0e-6
    allocate (w%q(4, 8), source=0.0)
    w%q(:, 1:4) = eye
    w%k = eye
    w%v = eye
    w%out = eye
    w%index_q = eye
    w%index_k = eye
    w%q_norm = [1.0, 1.0, 1.0, 1.0]
    w%k_norm = w%q_norm
    w%index_q_norm = w%q_norm
    w%index_k_norm = w%q_norm
    x(:, 1) = [0.0, 1.0, 0.0, 0.2]
    x(:, 2) = x(:, 1)
    x(:, 3) = [0.0, 1.0, 0.0, 0.0]
    x(:, 4) = x(:, 3)
    call ft_qwen4_qsa_init(state, w, 4, st)
    call good("fourth axis init")
    call ft_qwen4_qsa_ref(y, state, x, [0_int32, 1_int32, 100_int32, 101_int32], w, st, keep)
    call good("fourth axis attention")
    call near(state%pooled(:, 2), [0.0_dp, 2.0_dp * cos(1.0_dp), 0.0_dp, 2.0_dp * sin(1.0_dp)], 5.0e-6_dp, &
              "pooled key position")
    call check(all(keep(:, 4) .eqv. [.true., .true., .false., .false.]), "fourth axis selection")
  end subroutine test_pooled_position

  !> Rotate pairs (i, i + n/2) with frequencies in closed form.
  function rotate(x, p, n, base) result(y)
    real(dp), intent(in) :: x(:), base
    integer(int32), intent(in) :: p
    integer, intent(in) :: n
    real(dp) :: y(size(x))
    complex(dp) :: c
    integer :: i
    y = x
    do i = 1, n / 2
      c = cmplx(x(i), x(i + n / 2), dp) * exp(cmplx(0.0_dp, real(p, dp) * base**(-2.0_dp * (i - 1) / n), dp))
      y(i) = real(c, dp)
      y(i + n / 2) = aimag(c)
    end do
  end function rotate

  !> Last token of a whole prompt, with no cache and no softmax masking.
  subroutine sparse_oracle(w, x, pos, y, keep)
    type(ft_qwen4_qsa_t), intent(in) :: w
    real(real32), intent(in) :: x(:, :)
    integer(int32), intent(in) :: pos(:)
    real(dp), intent(out) :: y(:)
    logical, intent(out) :: keep(:)
    real(dp) :: score(size(pos) / w%pool), last(size(x, 1)), mixed(w%d_head, w%n_head), base, z, e
    real(dp), allocatable :: q(:), key(:), val(:), proj(:)
    integer :: nt, p, h, m, t, d, di

    nt = size(pos)
    d = w%d_head
    di = w%d_index
    base = real(w%freq_base, dp)
    last = real(x(:, nt), dp)
    do p = 1, size(score)
      ! The projection is linear, so project the mean input of the block.
      key = mul(w%index_k, sum(real(x(:, (p - 1) * w%pool + 1:p * w%pool), dp), dim=2) / w%pool)
      key = rotate(rms(key, w%index_k_norm, w%eps), pos((p - 1) * w%pool + 1), w%n_rot, base)
      score(p) = 0.0_dp
      do h = 1, w%n_index
        q = mul(w%index_q(:, (h - 1) * di + 1:h * di), last)
        q = rotate(rms(q, w%index_q_norm, w%eps), pos(nt), w%n_rot, base)
        score(p) = score(p) + max(0.0_dp, sum(q * key)) / sqrt(real(di, dp))
      end do
    end do
    do t = 1, nt
      p = (t - 1) / w%pool + 1
      keep(t) = .true.
      if (p <= size(score)) &
        keep(t) = count(score > score(p)) + count(score(:p - 1) >= score(p) .and. score(:p - 1) <= score(p)) &
                  < w%budget / w%pool
    end do
    do h = 1, w%n_head
      m = (h - 1) * w%n_kv / w%n_head
      proj = mul(w%q(:, (2 * h - 2) * d + 1:2 * h * d), last)
      q = rotate(rms(proj(:d), w%q_norm, w%eps), pos(nt), w%n_rot, base)
      mixed(:, h) = 0.0_dp
      z = 0.0_dp
      do t = 1, nt
        if (.not. keep(t)) cycle
        key = rotate(rms(mul(w%k(:, m * d + 1:(m + 1) * d), real(x(:, t), dp)), w%k_norm, w%eps), pos(t), w%n_rot, base)
        val = mul(w%v(:, m * d + 1:(m + 1) * d), real(x(:, t), dp))
        e = exp(sum(q * key) / sqrt(real(d, dp)))
        z = z + e
        mixed(:, h) = mixed(:, h) + e * val
      end do
      mixed(:, h) = mixed(:, h) / z * sig(proj(d + 1:))
    end do
    y = mul(w%out, reshape(mixed, [d * w%n_head]))
  end subroutine sparse_oracle

  ! ------------------------------------------------------------------ experts
  subroutine test_experts()
    integer, parameter :: ne = 6, nx = 9, nu = 3
    type(ft_qwen4_moe_t) :: w
    real(real32) :: x(ne), y(ne), a(nu)
    real(dp) :: p(nx), total, want(ne), xd(ne)
    integer :: chosen(nu), e, trial

    w%n_embd = ne
    w%n_expert = nx
    w%n_used = nu
    w%n_ff = 5
    w%n_ff_shared = 7
    call make2(w%router, ne, nx)
    w%router = 4.0 * w%router
    call make3(w%gate, ne, 5, nx)
    call make3(w%up, ne, 5, nx)
    call make3(w%down, 5, ne, nx)
    call make2(w%shared_gate, ne, 7)
    call make2(w%shared_up, ne, 7)
    call make2(w%shared_down, 7, ne)
    call make1(w%shared_router, ne)
    do trial = 1, 8
      call fill(x)
      xd = real(x, dp)
      call ft_qwen4_moe_ref(y, x, w, st, chosen, a)
      call good("experts")
      p = exp(mul(w%router, xd))
      p = p / sum(p)
      total = 0.0_dp
      want = 0.0_dp
      do e = 1, nx
        if (count(p > p(e)) >= nu) cycle
        call check(count(chosen == e) == 1, "chosen expert")
        total = total + p(e)
        want = want + p(e) * expert(w%gate(:, :, e), w%up(:, :, e), w%down(:, :, e), xd)
      end do
      call near(a, p(chosen) / total, 1.0e-6_dp, "expert weights")
      want = want / total + sig(sum(real(w%shared_router, dp) * xd)) * &
             expert(w%shared_gate, w%shared_up, w%shared_down, xd)
      call near(y, want, 3.0e-6_dp, "expert oracle")
    end do

    ! Equal logits: the first experts with equal weights.
    w%router = 0.0
    call ft_qwen4_moe_ref(y, x, w, st, chosen, a)
    call check(all(chosen == [1, 2, 3]), "tied experts")
    call near(a, spread(1.0_dp / 3, 1, 3), 1.0e-7_dp, "tied weights")
    ! Without routed output and router the shared expert is halved.
    w%down = 0.0
    w%shared_router = 0.0
    call ft_qwen4_moe_ref(y, x, w, st)
    call near(y, expert(w%shared_gate, w%shared_up, w%shared_down, xd) / 2, 1.0e-6_dp, "shared expert alone")
    call ft_qwen4_moe_ref(y, x(:5), w, st)
    call bad("expert input width")
    call ft_qwen4_moe_ref(y, x, w, st, chosen(:2))
    call bad("selection width")
    x(2) = transfer(2143289344_int32, 0.0_real32)
    call ft_qwen4_moe_ref(y, x, w, st)
    call bad("nonfinite expert input")
    w%n_used = nx + 1
    call ft_qwen4_moe_ref(y, x, w, st)
    call bad("more experts than exist")
    w%n_used = nu
    w%n_expert = huge(1)
    call ft_qwen4_moe_ref(y, x, w, st)
    call bad("unbounded experts")
  end subroutine test_experts

  function expert(gate, up, down, x) result(y)
    real(real32), intent(in) :: gate(:, :), up(:, :), down(:, :)
    real(dp), intent(in) :: x(:)
    real(dp) :: y(size(down, 2))
    y = mul(down, silu(mul(gate, x)) * mul(up, x))
  end function expert
end program test_qwen4_kernels
