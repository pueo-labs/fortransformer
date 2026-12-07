!> Wave 9 Issue #9 Spike Harness: Deterministic Coarray Tensor Parallelism
!> vs Standard Fortran 2018 `do concurrent` (Megatron-style FFN block).
!>
!> Build & run examples (100% standard Fortran 2018, zero external libraries):
!>   Single-image CI check:
!>     gfortran -std=f2018 -O2 -Wall -Wextra -Werror -fcoarray=single docs/spikes/coarray_tp_spike.f90 -o /tmp/coarray_tp
!>     /tmp/coarray_tp
!>   GCC 16 native shared-memory coarrays (multi-core):
!>     gfortran -std=f2018 -O3 -fcoarray=lib -lcaf_shmem docs/spikes/coarray_tp_spike.f90 -o /tmp/coarray_tp
!>     GFORTRAN_NUM_IMAGES=4 /tmp/coarray_tp
!>
!> Key design point (docs/math/05-cost.md Section 5.6):
!>   Standard co_sum does not specify reduction order, so this harness performs
!>   an explicit ordered image gather into partial_out(1:D)[*] and sums in
!>   ascending image order 1..num_images(), guaranteeing bitwise determinism
!>   regardless of image scheduling!
program coarray_tp_spike
  use, intrinsic :: iso_fortran_env, only: int64, real32, real64
  implicit none

  integer, parameter :: D = 256, D_FF = 512, N_REPS = 20
  integer :: me, n_img, col_lo, col_hi, n_local, i, j, p, r
  integer(int64) :: t0, t1, rate
  real(real32), allocatable :: x(:), w_gate(:, :), w_up(:, :), w_down(:, :)
  real(real32), allocatable :: hb_loc(:), y_dc(:), y_ref(:)
  real(real32), allocatable :: partial_out(:)[:]
  real(real64) :: dc_ms, ca_ms, max_diff, sum_d

  me    = this_image()
  n_img = num_images()

  if (mod(D_FF, n_img) /= 0) then
    if (me == 1) error stop "D_FF must be divisible by num_images() for this spike"
    stop
  end if

  n_local = D_FF / n_img
  col_lo  = (me - 1) * n_local + 1
  col_hi  = me * n_local

  allocate (x(D), w_gate(D, D_FF), w_up(D, D_FF), w_down(D_FF, D))
  allocate (hb_loc(n_local), y_dc(D), y_ref(D))
  allocate (partial_out(D)[*])

  ! Deterministic synthetic activations and weights identical on every image
  do i = 1, D
    x(i) = sin(real(i * 7, real32)) * 0.5_real32
  end do
  do j = 1, D_FF
    do i = 1, D
      w_gate(i, j) = cos(real(i * 3 + j * 11, real32)) * 0.08_real32
      w_up(i, j)   = sin(real(i * 5 + j * 13, real32)) * 0.08_real32
      w_down(j, i) = cos(real(j * 17 + i * 2, real32)) * 0.06_real32
    end do
  end do

  ! 1. Reference single-image do concurrent FFN (exact baseline)
  call system_clock(count_rate=rate)
  call system_clock(count=t0)
  do r = 1, N_REPS
    call ffn_do_concurrent(y_dc, x, w_gate, w_up, w_down, D, D_FF)
  end do
  call system_clock(count=t1)
  dc_ms = 1.0e3_real64 * real(max(1_int64, t1 - t0), real64) / real(rate, real64) / real(N_REPS, real64)

  ! 2. Megatron-style coarray tensor-parallel FFN:
  !    - Gate & Up split across output columns col_lo..col_hi (zero comm)
  !    - Down split across input rows col_lo..col_hi -> partial_out(1:D)[me]
  !    - Deterministic ordered reduction across images 1..n_img
  sync all
  call system_clock(count=t0)
  do r = 1, N_REPS
    do j = 1, n_local
      hb_loc(j) = silu_f32(dot_f64(w_gate(:, col_lo + j - 1), x, D)) * &
                  dot_f64(w_up(:, col_lo + j - 1), x, D)
    end do
    do i = 1, D
      sum_d = 0.0_real64
      do j = 1, n_local
        sum_d = sum_d + real(w_down(col_lo + j - 1, i) * hb_loc(j), real64)
      end do
      partial_out(i) = real(sum_d, real32)
    end do
    sync all
    do i = 1, D
      sum_d = 0.0_real64
      do p = 1, n_img
        sum_d = sum_d + real(partial_out(i)[p], real64)
      end do
      y_ref(i) = real(sum_d, real32)
    end do
    sync all
  end do
  call system_clock(count=t1)
  ca_ms = 1.0e3_real64 * real(max(1_int64, t1 - t0), real64) / real(rate, real64) / real(N_REPS, real64)

  if (me == 1) then
    max_diff = 0.0_real64
    do i = 1, D
      max_diff = max(max_diff, abs(real(y_ref(i), real64) - real(y_dc(i), real64)))
    end do
    print '(a,i0,a,f8.4,a,f8.4,a,es10.3)', &
      "coarray_tp_spike: images=", n_img, &
      "  do_concurrent=", dc_ms, " ms  coarray_tp=", ca_ms, &
      " ms  max|diff|=", max_diff
    if (max_diff > 1.0e-5_real64) error stop "FAIL: coarray TP diverged from do concurrent"
  end if

  deallocate (partial_out, hb_loc, y_dc, y_ref, x, w_gate, w_up, w_down)

contains

  pure real(real32) function silu_f32(v) result(res)
    real(real32), intent(in) :: v
    res = v / (1.0_real32 + exp(-v))
  end function silu_f32

  pure real(real32) function dot_f64(a, b, n) result(res)
    real(real32), contiguous, intent(in) :: a(:), b(:)
    integer, intent(in) :: n
    real(real64) :: acc
    integer :: k

    acc = 0.0_real64
    do k = 1, n
      acc = acc + real(a(k) * b(k), real64)
    end do
    res = real(acc, real32)
  end function dot_f64

  pure subroutine ffn_do_concurrent(y, xv, wg, wu, wd, dim, fdim)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: xv(:), wg(:, :), wu(:, :), wd(:, :)
    integer, intent(in) :: dim, fdim
    real(real32) :: hb(fdim)
    real(real64) :: acc
    integer :: j, i, k

    do concurrent (j = 1:fdim) default(none) shared(hb, wg, wu, xv, dim)
      hb(j) = silu_f32(dot_f64(wg(:, j), xv, dim)) * dot_f64(wu(:, j), xv, dim)
    end do
    do concurrent (i = 1:dim) default(none) shared(y, wd, hb, fdim) local(acc, k)
      acc = 0.0_real64
      do k = 1, fdim
        acc = acc + real(wd(k, i) * hb(k), real64)
      end do
      y(i) = real(acc, real32)
    end do
  end subroutine ffn_do_concurrent

end program coarray_tp_spike
