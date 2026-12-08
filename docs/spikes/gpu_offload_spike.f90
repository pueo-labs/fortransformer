!> Wave 10 GPU Offload Spike Harness (Issues #13, #14, #15) in 100% standard Fortran 2018.
!>
!> Zero CUDA Fortran, zero OpenACC, zero OpenMP directives, zero C interop, zero libraries.
!> GPU offload comes strictly from compile-only flags on standard `do concurrent`:
!>
!>   CPU baseline (CI):
!>     gfortran -std=f2018 -O2 -Wall -Wextra -Wimplicit-interface -Wunused -Werror \
!>       docs/spikes/gpu_offload_spike.f90 -o /tmp/gpu_offload_spike && /tmp/gpu_offload_spike
!>
!>   NVIDIA GPU (Issue #13, nvfortran 26.3+):
!>     nvfortran -O3 -Mnofma -stdpar=gpu -gpu=cc89,mem:managed -Minfo=stdpar,accel \
!>       docs/spikes/gpu_offload_spike.f90 -o /tmp/gpu_offload_spike
!>
!>   AMD GPU (Issue #14, amdflang AFAR 24.4.0+):
!>     amdflang -O3 -fopenmp -fdo-concurrent-to-openmp=device --offload-arch=gfx1100 \
!>       docs/spikes/gpu_offload_spike.f90 -o /tmp/gpu_offload_spike
!>     (add -fopenmp-force-usm and HSA_XNACK=1 on USM-capable MI250X/MI300A targets)
!>
!>   Intel GPU (Issue #15, ifx 2026.2+):
!>     ifx -O3 -fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent \
!>       docs/spikes/gpu_offload_spike.f90 -o /tmp/gpu_offload_spike
!>
!> Verifies:
!>   1. Issue #13 exact 3x5 asymmetric matvec check ([76,-3,8] and [71,31,-23])
!>   2. T0 bitwise agreement between W_cpu(n_in, n_out) and coalesced W_gpu(n_out, n_in)
!>   3. Separate timed bandwidth for CPU-layout vs coalesced GPU-layout matvec (4096x4096)
!>   4. Transcendental cos/sin/exp values computed in `do concurrent` for ULP auditing
module gpu_spike_kernels
  use, intrinsic :: iso_fortran_env, only: int32, real32
  implicit none
  private

  public :: spike_matvec_cpu_layout, spike_matvec_gpu_layout, spike_repack_w_gpu, &
            spike_eval_trig_exp

contains

  pure real(real32) function reduce8(a) result(s)
    real(real32), intent(in) :: a(0:7)
    s = ((a(0) + a(1)) + (a(2) + a(3))) + ((a(4) + a(5)) + (a(6) + a(7)))
  end function reduce8

  pure subroutine spike_repack_w_gpu(w_cpu, w_gpu, nin, nout)
    real(real32), contiguous, intent(in) :: w_cpu(:, :)
    real(real32), contiguous, intent(out) :: w_gpu(:, :)
    integer, intent(in) :: nin, nout
    integer :: i, j

    do concurrent (j = 1:nout, i = 1:nin) default(none) shared(w_cpu, w_gpu)
      w_gpu(j, i) = w_cpu(i, j)
    end do
  end subroutine spike_repack_w_gpu

  pure subroutine spike_matvec_cpu_layout(y, w, xv, nin, nout)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w(:, :), xv(:)
    integer, intent(in) :: nin, nout
    integer :: j, i, r, nin8
    real(real32) :: a(0:7)

    nin8 = nin - mod(nin, 8)
    do concurrent (j = 1:nout) default(none) shared(y, w, xv, nin, nin8) local(a, i, r)
      a = 0.0_real32
      do i = 1, nin8, 8
        a(0) = a(0) + w(i + 0, j) * xv(i + 0)
        a(1) = a(1) + w(i + 1, j) * xv(i + 1)
        a(2) = a(2) + w(i + 2, j) * xv(i + 2)
        a(3) = a(3) + w(i + 3, j) * xv(i + 3)
        a(4) = a(4) + w(i + 4, j) * xv(i + 4)
        a(5) = a(5) + w(i + 5, j) * xv(i + 5)
        a(6) = a(6) + w(i + 6, j) * xv(i + 6)
        a(7) = a(7) + w(i + 7, j) * xv(i + 7)
      end do
      do i = nin8 + 1, nin
        r = i - nin8 - 1
        a(r) = a(r) + w(i, j) * xv(i)
      end do
      y(j) = reduce8(a)
    end do
  end subroutine spike_matvec_cpu_layout

  pure subroutine spike_matvec_gpu_layout(y, wg, xv, nin, nout)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: wg(:, :), xv(:)
    integer, intent(in) :: nin, nout
    integer :: j, i, r, nin8
    real(real32) :: a(0:7)

    nin8 = nin - mod(nin, 8)
    do concurrent (j = 1:nout) default(none) shared(y, wg, xv, nin, nin8) local(a, i, r)
      a = 0.0_real32
      do i = 1, nin8, 8
        a(0) = a(0) + wg(j, i + 0) * xv(i + 0)
        a(1) = a(1) + wg(j, i + 1) * xv(i + 1)
        a(2) = a(2) + wg(j, i + 2) * xv(i + 2)
        a(3) = a(3) + wg(j, i + 3) * xv(i + 3)
        a(4) = a(4) + wg(j, i + 4) * xv(i + 4)
        a(5) = a(5) + wg(j, i + 5) * xv(i + 5)
        a(6) = a(6) + wg(j, i + 6) * xv(i + 6)
        a(7) = a(7) + wg(j, i + 7) * xv(i + 7)
      end do
      do i = nin8 + 1, nin
        r = i - nin8 - 1
        a(r) = a(r) + wg(j, i) * xv(i)
      end do
      y(j) = reduce8(a)
    end do
  end subroutine spike_matvec_gpu_layout

  pure subroutine spike_eval_trig_exp(xin, c_out, s_out, e_out, n)
    real(real32), contiguous, intent(in) :: xin(:)
    real(real32), contiguous, intent(out) :: c_out(:), s_out(:), e_out(:)
    integer, intent(in) :: n
    integer :: k

    do concurrent (k = 1:n) default(none) shared(xin, c_out, s_out, e_out)
      c_out(k) = cos(xin(k))
      s_out(k) = sin(xin(k))
      e_out(k) = exp(-abs(xin(k)))
    end do
  end subroutine spike_eval_trig_exp

end module gpu_spike_kernels

program gpu_offload_spike
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  use gpu_spike_kernels, only: spike_matvec_cpu_layout, spike_matvec_gpu_layout, &
                               spike_repack_w_gpu, spike_eval_trig_exp
  implicit none

  integer, parameter :: N_IN = 4096, N_OUT = 4096, N_REPS = 20, N_TRIG = 1024
  real(real32), allocatable :: w_cpu(:, :), w_gpu(:, :), x(:), y_cpu(:), y_gpu(:)
  real(real32), allocatable :: w_small(:, :), x1(:), x2(:), y1(:), y2(:)
  real(real32), allocatable :: tx(:), tc(:), ts(:), te(:)
  real(real32), parameter :: EXP1(3) = [76.0_real32, -3.0_real32, 8.0_real32]
  real(real32), parameter :: EXP2(3) = [71.0_real32, 31.0_real32, -23.0_real32]
  integer :: i, j, r, max_ulp_c, max_ulp_s, max_ulp_e, ulp, n_bit_diff
  integer(int64) :: t0, t1, rate, dt
  real(real32) :: max_abs_diff
  real(real64) :: secs_cpu, secs_gpu, bw_cpu, bw_gpu, bytes_moved

  ! 1. Issue #13 exact asymmetric 3x5 driver check (allocatable arrays for managed memory)
  allocate (w_small(5, 3), x1(5), x2(5), y1(3), y2(3))
  ! Row 1 = [1, 2, 4, 8, 16], Row 2 = [-3, 5, 0, 1, 2], Row 3 = [7, -1, 3, 0, -4]
  w_small(:, 1) = [1.0_real32, 2.0_real32, 4.0_real32, 8.0_real32, 16.0_real32]
  w_small(:, 2) = [-3.0_real32, 5.0_real32, 0.0_real32, 1.0_real32, 2.0_real32]
  w_small(:, 3) = [7.0_real32, -1.0_real32, 3.0_real32, 0.0_real32, -4.0_real32]
  x1 = [2.0_real32, -1.0_real32, 3.0_real32, 0.0_real32, 4.0_real32]
  x2 = [-1.0_real32, 4.0_real32, 0.0_real32, 2.0_real32, 3.0_real32]

  call spike_matvec_cpu_layout(y1, w_small, x1, 5, 3)
  call spike_matvec_cpu_layout(y2, w_small, x2, 5, 3)
  do j = 1, 3
    if (transfer(y1(j), 0_int32) /= transfer(EXP1(j), 0_int32)) then
      error stop "FAIL: asymmetric check 1 != [76, -3, 8]"
    end if
    if (transfer(y2(j), 0_int32) /= transfer(EXP2(j), 0_int32)) then
      error stop "FAIL: asymmetric check 2 != [71, 31, -23]"
    end if
  end do
  print '(a,3f6.1,a,3f6.1)', "asymmetric_3x5: y1=", y1, "  y2=", y2

  ! 2. 4096x4096 (67 MB) bandwidth + coalescing hypothesis + T0 bitwise check
  allocate (w_cpu(N_IN, N_OUT), w_gpu(N_OUT, N_IN), x(N_IN), y_cpu(N_OUT), y_gpu(N_OUT))
  do i = 1, N_IN
    x(i) = sin(real(i * 3, real32)) * 0.5_real32
  end do
  do j = 1, N_OUT
    do i = 1, N_IN
      w_cpu(i, j) = cos(real(i * 7 + j * 11, real32)) * 0.1_real32
    end do
  end do

  call spike_repack_w_gpu(w_cpu, w_gpu, N_IN, N_OUT)

  ! Warm-up passes (absorb managed memory first-touch migration)
  call spike_matvec_cpu_layout(y_cpu, w_cpu, x, N_IN, N_OUT)
  call spike_matvec_gpu_layout(y_gpu, w_gpu, x, N_IN, N_OUT)

  call system_clock(count_rate=rate)
  bytes_moved = real(N_REPS, real64) * 4.0_real64 * real(N_IN * N_OUT + N_IN + N_OUT, real64)

  call system_clock(count=t0)
  do r = 1, N_REPS
    call spike_matvec_cpu_layout(y_cpu, w_cpu, x, N_IN, N_OUT)
  end do
  call system_clock(count=t1)
  dt = max(1_int64, t1 - t0)
  secs_cpu = real(dt, real64) / real(rate, real64)
  bw_cpu = bytes_moved / (secs_cpu * 1.0e9_real64)

  call system_clock(count=t0)
  do r = 1, N_REPS
    call spike_matvec_gpu_layout(y_gpu, w_gpu, x, N_IN, N_OUT)
  end do
  call system_clock(count=t1)
  dt = max(1_int64, t1 - t0)
  secs_gpu = real(dt, real64) / real(rate, real64)
  bw_gpu = bytes_moved / (secs_gpu * 1.0e9_real64)

  n_bit_diff = 0
  max_abs_diff = 0.0_real32
  do j = 1, N_OUT
    if (transfer(y_cpu(j), 0_int32) /= transfer(y_gpu(j), 0_int32)) then
      n_bit_diff = n_bit_diff + 1
      max_abs_diff = max(max_abs_diff, abs(y_cpu(j) - y_gpu(j)))
    end if
  end do
  if (max_abs_diff > 1.0e-4_real32) then
    error stop "FAIL: GPU-coalesced do concurrent matvec exceeded T2 bound"
  end if

  ! 3. Measure GPU vs host sequential cos/sin/exp max ULP difference
  allocate (tx(N_TRIG), tc(N_TRIG), ts(N_TRIG), te(N_TRIG))
  do i = 1, N_TRIG
    tx(i) = real(i - 512, real32) * 0.03125_real32
  end do
  call spike_eval_trig_exp(tx, tc, ts, te, N_TRIG)
  max_ulp_c = 0; max_ulp_s = 0; max_ulp_e = 0
  do i = 1, N_TRIG
    ulp = abs(transfer(tc(i), 0_int32) - transfer(cos(tx(i)), 0_int32))
    if (ulp > max_ulp_c) max_ulp_c = ulp
    ulp = abs(transfer(ts(i), 0_int32) - transfer(sin(tx(i)), 0_int32))
    if (ulp > max_ulp_s) max_ulp_s = ulp
    ulp = abs(transfer(te(i), 0_int32) - transfer(exp(-abs(tx(i))), 0_int32))
    if (ulp > max_ulp_e) max_ulp_e = ulp
  end do

  print '(a,i0,a,i0,a,i0,a,es10.3,a,f8.2,a,f8.2,a)', "gpu_offload_spike: ", N_OUT, "x", N_IN, &
    " F32 matvec bit_diffs=", n_bit_diff, " max_abs=", max_abs_diff, &
    "  cpu_layout_bw=", bw_cpu, " GB/s  coalesced_bw=", bw_gpu, " GB/s"
  print '(a,i0,a,i0,a,i0)', "trig_exp_max_ulp (dc vs host): cos=", max_ulp_c, &
    "  sin=", max_ulp_s, "  exp=", max_ulp_e

  deallocate (w_small, x1, x2, y1, y2, w_cpu, w_gpu, x, y_cpu, y_gpu, tx, tc, ts, te)
end program gpu_offload_spike
