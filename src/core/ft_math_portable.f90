!> Wave 12 Reproducibility Contract: Engine-owned portable transcendental kernels
!> in 100% standard Fortran 2018 (zero math library calls).
!>
!> Motivation (ROADMAP Wave 12, docs/math/01-numbers.md Section 1.6):
!>   Standard libm expf() differs by 0.5-1 ulp across glibc, musl, macOS libSystem,
!>   and Windows UCRT. By owning a pure IEEE 754 Cody-Waite + degree-7 Horner
!>   Taylor polynomial evaluated in real64 and narrowed once to real32,
!>   ft_exp_portable achieves <= 1 ulp accuracy across the entire finite binary32
!>   domain (normal and subnormal) while producing BIT-IDENTICAL results across
!>   compilers, operating systems, libm versions, and thread counts.
!>   ft_ln_portable, ft_pow_portable and ft_sincos_portable do the same for the
!>   rotary position table. They work in binary64 and are meant to be rounded
!>   once to binary32. All of this needs a build without fused multiply-add
!>   contraction (-ffp-contract=off).
module ft_math_portable
  use ft_kinds, only: int32, real32, real64
  implicit none
  private

  public :: ft_exp_portable, ft_silu_portable, ft_swiglu_portable
  public :: ft_softmax_portable, ft_attention_gqa_portable
  public :: ft_ln_portable, ft_pow_portable, ft_sincos_portable

  integer(int32), parameter :: F32_POS_INF_BITS = 2139095040_int32 ! 0x7f800000
  integer(int32), parameter :: F32_FRAC_MASK    =    8388607_int32 ! 0x007fffff

  ! High-precision binary64 Cody-Waite constants for ln(2) and 1/ln(2)
  real(real64), parameter :: INV_LN2_64 = 1.44269504088896340736_real64
  real(real64), parameter :: LN2_HI_64  = 0.69314718055994530942_real64
  real(real64), parameter :: LN2_LO_64  = 2.31904681384629955842e-17_real64

  ! Degree-7 Taylor coefficients 1/k! for exp(r) on |r| <= ln(2)/2 (max err < 5.2e-9)
  real(real64), parameter :: C2 = 0.5_real64
  real(real64), parameter :: C3 = 1.66666666666666657415e-1_real64
  real(real64), parameter :: C4 = 4.16666666666666643537e-2_real64
  real(real64), parameter :: C5 = 8.33333333333333321769e-3_real64
  real(real64), parameter :: C6 = 1.38888888888888894189e-3_real64
  real(real64), parameter :: C7 = 1.98412698412698412529e-4_real64

  ! Overflow / underflow cutoffs for binary32 exp(x)
  real(real32), parameter :: EXP_HI_F32 =  88.722839_real32
  real(real32), parameter :: EXP_LO_F32 = -103.972084_real32

  ! pi/2 split so that n * PIO2_HI is exact for abs(n) < 2**20 (33-bit head).
  real(real64), parameter :: TWO_OVER_PI = 0.63661977236758134308_real64
  real(real64), parameter :: PIO2_HI = 1.57079632673412561417_real64
  real(real64), parameter :: PIO2_LO = 6.07710050650619224932e-11_real64

contains

  !> Natural logarithm of a positive finite x. With x = m * 2**e and m near 1,
  !> ln(m) = 2 * (s + s**3/3 + ...) for s = (m-1)/(m+1), abs(s) < 0.1716.
  pure real(real64) function ft_ln_portable(x) result(y)
    real(real64), intent(in) :: x
    real(real64) :: m, s, z, p
    integer :: e, k

    m = fraction(x)
    e = exponent(x)
    if (m < 0.70710678118654752440_real64) then
      m = m + m
      e = e - 1
    end if
    s = (m - 1.0_real64) / (m + 1.0_real64)
    z = s * s
    p = 0.0_real64
    do k = 23, 3, -2
      p = z * (p + 1.0_real64 / real(k, real64))
    end do
    y = real(e, real64) * LN2_HI_64 + (2.0_real64 * (s + s * p) + real(e, real64) * LN2_LO_64)
  end function ft_ln_portable

  !> base**power for a positive finite base, as exp(power * ln(base)).
  pure real(real64) function ft_pow_portable(base, power) result(y)
    real(real64), intent(in) :: base, power
    real(real64) :: x, n, r, p
    integer :: k

    x = power * ft_ln_portable(base)
    n = anint(min(1000.0_real64, max(-1000.0_real64, x * INV_LN2_64)))
    r = (x - n * LN2_HI_64) - n * LN2_LO_64
    p = 1.0_real64
    do k = 13, 1, -1
      p = 1.0_real64 + r * p / real(k, real64)
    end do
    y = scale(p, int(n))
  end function ft_pow_portable

  !> Sine and cosine of x in radians. Accurate for abs(x) below 1.6 million,
  !> which covers every supported position, and repeatable beyond that.
  pure subroutine ft_sincos_portable(x, sn, cs)
    real(real64), intent(in) :: x
    real(real64), intent(out) :: sn, cs
    real(real64) :: n, r, z, s, c
    integer :: k

    n = anint(x * TWO_OVER_PI)
    r = (x - n * PIO2_HI) - n * PIO2_LO
    z = r * r
    ! Taylor series in nested form, ending at r**17 and r**16 for abs(r) <= pi/4.
    s = 1.0_real64
    c = 1.0_real64
    do k = 16, 2, -2
      s = 1.0_real64 - z * s / real(k * (k + 1), real64)
      c = 1.0_real64 - z * c / real(k * (k - 1), real64)
    end do
    s = r * s
    select case (int(modulo(n, 4.0_real64)))
    case (0)
      sn = s
      cs = c
    case (1)
      sn = c
      cs = -s
    case (2)
      sn = -s
      cs = -c
    case default
      sn = -c
      cs = s
    end select
  end subroutine ft_sincos_portable

  !> Engine-owned portable binary32 exp(x) with <= 1 ulp error and zero libm calls.
  !> Uses pure IEEE-754 bit patterns for NaN/+Inf so GPU offload never touches
  !> read-only ieee_arithmetic module globals.
  pure real(real32) function ft_exp_portable(x) result(y)
    real(real32), intent(in) :: x
    real(real64) :: xd, r, p
    integer(int32) :: xb
    integer :: k

    xb = transfer(x, 0_int32)
    if (iand(xb, F32_POS_INF_BITS) == F32_POS_INF_BITS .and. &
        iand(xb, F32_FRAC_MASK) /= 0_int32) then
      y = x
      return
    end if
    if (x >= EXP_HI_F32) then
      y = transfer(F32_POS_INF_BITS, 0.0_real32)
      return
    end if
    if (x < EXP_LO_F32) then
      y = 0.0_real32
      return
    end if
    if (abs(x) <= 0.0_real32) then
      y = 1.0_real32
      return
    end if

    xd = real(x, real64)
    k  = nint(xd * INV_LN2_64)
    r  = (xd - real(k, real64) * LN2_HI_64) - real(k, real64) * LN2_LO_64
    p  = 1.0_real64 + r * (1.0_real64 + r * (C2 + r * (C3 + r * (C4 + &
         r * (C5 + r * (C6 + r * C7))))))
    y  = real(scale(p, k), real32)
  end function ft_exp_portable

  !> Engine-owned portable SiLU(x) = x / (1 + exp(-x)) with zero libm calls.
  pure real(real32) function ft_silu_portable(x) result(y)
    real(real32), intent(in) :: x
    y = x / (1.0_real32 + ft_exp_portable(-x))
  end function ft_silu_portable

  !> Engine-owned portable SwiGLU: out(i) = silu_portable(gate(i)) * up(i).
  pure subroutine ft_swiglu_portable(out, gate, up, n)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: gate(:), up(:)
    integer, intent(in) :: n
    integer :: i

    do concurrent (i = 1:n) default(none) shared(out, gate, up)
      out(i) = ft_silu_portable(gate(i)) * up(i)
    end do
  end subroutine ft_swiglu_portable

  !> Engine-owned portable softmax in binary64 normalization with zero libm calls.
  pure subroutine ft_softmax_portable(y, x, n)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n
    real(real32) :: mx, inv, v
    real(real64) :: acc
    integer :: t

    if (n <= 0) return
    mx = x(1)
    do t = 2, n
      if (x(t) > mx) mx = x(t)
    end do

    acc = 0.0_real64
    do t = 1, n
      v = ft_exp_portable(x(t) - mx)
      y(t) = v
      acc = acc + real(v, real64)
    end do

    inv = real(1.0_real64 / acc, real32)
    do t = 1, n
      y(t) = y(t) * inv
    end do
  end subroutine ft_softmax_portable

  !> Head-parallel deterministic causal GQA attention using ft_exp_portable
  !> (bit-identical across thread counts, compilers, and OS libm implementations).
  pure subroutine ft_attention_gqa_portable(out, q, k_layer, v_layer, n_pos, &
                                            n_heads, n_kv_heads, d_h, scores_2d, probs_2d, &
                                            win_start)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: q(:), k_layer(:, :, :), v_layer(:, :, :)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(inout) :: scores_2d(:, :), probs_2d(:, :)
    integer, intent(in), optional :: win_start
    integer :: group_size, h, kv_h, q_off, t, i, t0, n_win
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v, prod
    real(real64) :: acc, sum_d

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))

    do concurrent (h = 1:n_heads) default(none) &
        shared(out, q, k_layer, v_layer, scores_2d, probs_2d, &
               n_pos, t0, n_win, d_h, group_size, inv_sqrt_d) &
        local(kv_h, q_off, t, i, acc, vmax, sum_d, inv_sum, v, prod)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do i = 1, d_h
          prod = q(q_off + i) * k_layer(i, kv_h, t)
          acc = acc + real(prod, real64)
        end do
        scores_2d(t - t0 + 1, h) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = scores_2d(1, h)
      do t = 2, n_win
        if (scores_2d(t, h) > vmax) vmax = scores_2d(t, h)
      end do

      sum_d = 0.0_real64
      do t = 1, n_win
        v = ft_exp_portable(scores_2d(t, h) - vmax)
        probs_2d(t, h) = v
        sum_d = sum_d + real(v, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        probs_2d(t, h) = probs_2d(t, h) * inv_sum
      end do

      do i = 1, d_h
        acc = 0.0_real64
        do t = t0, n_pos
          prod = v_layer(i, kv_h, t) * probs_2d(t - t0 + 1, h)
          acc = acc + real(prod, real64)
        end do
        out(q_off + i) = real(acc, real32)
      end do
    end do
  end subroutine ft_attention_gqa_portable

end module ft_math_portable
