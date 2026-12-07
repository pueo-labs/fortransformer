!> Wave 10 GPU Offload Spike Harness (Issues #13, #14, #15) in 100% standard Fortran 2018.
!>
!> Zero CUDA Fortran, zero OpenACC, zero OpenMP directives, zero C interop, zero libraries.
!> GPU offload comes strictly from compile-only flags on standard `do concurrent`:
!>
!>   CPU baseline (CI):
!>     gfortran -std=f2018 -O2 -Wall -Wextra -Wimplicit-interface -Wunused -Werror \
!>       docs/spikes/gpu_offload_spike.f90 -o /tmp/gpu_offload_spike && /tmp/gpu_offload_spike
!>
!>   NVIDIA GPU (Issue #13, nvfortran):
!>     nvfortran -stdpar=gpu -gpu=mem:managed -O3 docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike
!>
!>   AMD GPU (Issue #14, amdflang):
!>     amdflang -fopenmp -fdo-concurrent-to-openmp=device --offload-arch=gfx1100 -O3 \
!>       docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike
!>
!>   Intel GPU (Issue #15, ifx):
!>     ifx -fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent -O3 \
!>       docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike
!>
!> Verifies T0 bitwise agreement between CPU column layout W_cpu(n_in, n_out) and
!> GPU-coalesced layout W_gpu(n_out, n_in), and reports achieved GB/s.
program gpu_offload_spike
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  implicit none

  integer, parameter :: N_IN = 1024, N_OUT = 1024, N_REPS = 10
  real(real32), allocatable :: w_cpu(:, :), w_gpu(:, :), x(:), y_cpu(:), y_gpu(:)
  integer :: i, j, r, n8
  integer(int64) :: t0, t1, rate, dt
  real(real64) :: secs, gb_s, bytes_moved

  allocate (w_cpu(N_IN, N_OUT), w_gpu(N_OUT, N_IN), x(N_IN), y_cpu(N_OUT), y_gpu(N_OUT))

  do i = 1, N_IN
    x(i) = sin(real(i * 3, real32)) * 0.5_real32
  end do
  do j = 1, N_OUT
    do i = 1, N_IN
      w_cpu(i, j) = cos(real(i * 7 + j * 11, real32)) * 0.1_real32
    end do
  end do

  ! Repack to GPU-coalesced layout W_gpu(n_out, n_in)
  do concurrent (j = 1:N_OUT, i = 1:N_IN) default(none) shared(w_cpu, w_gpu)
    w_gpu(j, i) = w_cpu(i, j)
  end do

  n8 = N_IN - mod(N_IN, 8)
  call matvec_cpu_layout(y_cpu, w_cpu, x, N_IN, N_OUT, n8)

  ! Warm-up pass (absorbs first-touch managed/unified page migration)
  call matvec_gpu_layout(y_gpu, w_gpu, x, N_IN, N_OUT, n8)

  call system_clock(count_rate=rate)
  call system_clock(count=t0)
  do r = 1, N_REPS
    call matvec_gpu_layout(y_gpu, w_gpu, x, N_IN, N_OUT, n8)
  end do
  call system_clock(count=t1)
  dt = max(1_int64, t1 - t0)
  secs = real(dt, real64) / real(rate, real64)
  bytes_moved = real(N_REPS, real64) * 4.0_real64 * real(N_IN * N_OUT + N_IN + N_OUT, real64)
  gb_s = bytes_moved / (secs * 1.0e9_real64)

  ! T0 bitwise verification
  do j = 1, N_OUT
    if (transfer(y_cpu(j), 0_int32) /= transfer(y_gpu(j), 0_int32)) then
      error stop "FAIL: GPU-coalesced do concurrent matvec differed from CPU layout"
    end if
  end do

  print '(a,i0,a,i0,a,f8.2,a)', "gpu_offload_spike: ", N_OUT, "x", N_IN, &
    " F32 matvec T0=BIT-IDENTICAL  bw=", gb_s, " GB/s"

  deallocate (w_cpu, w_gpu, x, y_cpu, y_gpu)

contains

  pure real(real32) function reduce8(a) result(s)
    real(real32), intent(in) :: a(0:7)
    s = ((a(0) + a(1)) + (a(2) + a(3))) + ((a(4) + a(5)) + (a(6) + a(7)))
  end function reduce8

  pure subroutine matvec_cpu_layout(y, w, xv, nin, nout, nin8)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w(:, :), xv(:)
    integer, intent(in) :: nin, nout, nin8
    integer :: j, i, rem
    real(real32) :: a(0:7)

    do concurrent (j = 1:nout) default(none) shared(y, w, xv, nin, nin8) local(a, i, rem)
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
        rem = i - nin8 - 1
        a(rem) = a(rem) + w(i, j) * xv(i)
      end do
      y(j) = reduce8(a)
    end do
  end subroutine matvec_cpu_layout

  pure subroutine matvec_gpu_layout(y, wg, xv, nin, nout, nin8)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: wg(:, :), xv(:)
    integer, intent(in) :: nin, nout, nin8
    integer :: j, i, rem
    real(real32) :: a(0:7)

    do concurrent (j = 1:nout) default(none) shared(y, wg, xv, nin, nin8) local(a, i, rem)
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
        rem = i - nin8 - 1
        a(rem) = a(rem) + wg(j, i) * xv(i)
      end do
      y(j) = reduce8(a)
    end do
  end subroutine matvec_gpu_layout

end program gpu_offload_spike
