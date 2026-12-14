!> Wave 10 GPU Offload Spike Harness (Issues #13, #14, #15) in 100% standard Fortran 2018.
!>
!> Zero CUDA Fortran, zero OpenACC, zero OpenMP directives, zero C interop, zero libraries.
!> GPU offload comes strictly from compile-only flags on standard `do concurrent`:
!>
!>   CPU baseline (CI):
!>     gfortran -std=f2018 -O2 -ffp-contract=off -Wall -Wextra -Wimplicit-interface -Wunused -Werror \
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
  use, intrinsic :: iso_fortran_env, only: real32
  implicit none
  private

  public :: ft_matvec_f32_dc, ft_matvec_f32_gpu_dc, ft_repack_w_gpu_f32, spike_eval_trig_exp

contains

  ! Keep this probe independently compilable. CI compares each procedure
  ! with the corresponding production source in ft_kernels_par.f90.
  pure subroutine ft_matvec_f32_dc(y, w, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w(:, :), x(:)
    integer :: n_in, n_out, n8, j, i, r
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7, prod

    n_in  = size(w, 1)
    n_out = size(w, 2)
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_out) default(none) shared(y, w, x, n_in, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, prod, i, r)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      do i = 1, n8, 8
        a0 = a0 + w(i + 0, j) * x(i + 0)
        a1 = a1 + w(i + 1, j) * x(i + 1)
        a2 = a2 + w(i + 2, j) * x(i + 2)
        a3 = a3 + w(i + 3, j) * x(i + 3)
        a4 = a4 + w(i + 4, j) * x(i + 4)
        a5 = a5 + w(i + 5, j) * x(i + 5)
        a6 = a6 + w(i + 6, j) * x(i + 6)
        a7 = a7 + w(i + 7, j) * x(i + 7)
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        prod = w(i, j) * x(i)
        select case (r)
        case (0); a0 = a0 + prod
        case (1); a1 = a1 + prod
        case (2); a2 = a2 + prod
        case (3); a3 = a3 + prod
        case (4); a4 = a4 + prod
        case (5); a5 = a5 + prod
        case (6); a6 = a6 + prod
        case default; a7 = a7 + prod
        end select
      end do
      y(j) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    end do
  end subroutine ft_matvec_f32_dc

  pure subroutine ft_repack_w_gpu_f32(w_cpu, w_gpu)
    real(real32), contiguous, intent(in) :: w_cpu(:, :)
    real(real32), contiguous, intent(out) :: w_gpu(:, :)
    integer :: n_in, n_out, i, j

    n_in  = size(w_cpu, 1)
    n_out = size(w_cpu, 2)
    do concurrent (j = 1:n_out, i = 1:n_in) default(none) shared(w_cpu, w_gpu)
      w_gpu(j, i) = w_cpu(i, j)
    end do
  end subroutine ft_repack_w_gpu_f32

  pure subroutine ft_matvec_f32_gpu_dc(y, w_gpu, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w_gpu(:, :), x(:)
    integer :: n_out, n_in, n8, j, i, r
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7, prod

    n_out = size(w_gpu, 1)
    n_in  = size(w_gpu, 2)
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_out) default(none) shared(y, w_gpu, x, n_in, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, prod, i, r)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      do i = 1, n8, 8
        a0 = a0 + w_gpu(j, i + 0) * x(i + 0)
        a1 = a1 + w_gpu(j, i + 1) * x(i + 1)
        a2 = a2 + w_gpu(j, i + 2) * x(i + 2)
        a3 = a3 + w_gpu(j, i + 3) * x(i + 3)
        a4 = a4 + w_gpu(j, i + 4) * x(i + 4)
        a5 = a5 + w_gpu(j, i + 5) * x(i + 5)
        a6 = a6 + w_gpu(j, i + 6) * x(i + 6)
        a7 = a7 + w_gpu(j, i + 7) * x(i + 7)
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        prod = w_gpu(j, i) * x(i)
        select case (r)
        case (0); a0 = a0 + prod
        case (1); a1 = a1 + prod
        case (2); a2 = a2 + prod
        case (3); a3 = a3 + prod
        case (4); a4 = a4 + prod
        case (5); a5 = a5 + prod
        case (6); a6 = a6 + prod
        case default; a7 = a7 + prod
        end select
      end do
      y(j) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    end do
  end subroutine ft_matvec_f32_gpu_dc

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
  use gpu_spike_kernels, only: ft_matvec_f32_dc, ft_matvec_f32_gpu_dc, ft_repack_w_gpu_f32, spike_eval_trig_exp
  implicit none

  integer, parameter :: N_IN = 4096, N_OUT = 4096, N_REPS = 20, N_TRIG = 1024
  real(real32), allocatable :: w_cpu(:, :), w_gpu(:, :), x(:), y_cpu(:), y_gpu(:)
  real(real32), allocatable :: w_small(:, :), x1(:), x2(:), y1(:), y2(:)
  real(real32), allocatable :: tx(:), tc(:), ts(:), te(:)
  real(real32), parameter :: EXP1(3) = [76.0_real32, -3.0_real32, 8.0_real32]
  real(real32), parameter :: EXP2(3) = [71.0_real32, 31.0_real32, -23.0_real32]
  integer :: i, j, r, n_bit_diff
  integer(int64) :: max_ulp_c, max_ulp_s, max_ulp_e, ulp
  real(real32) :: original, receipts(N_REPS,2), subnormal
  real(real32), allocatable :: packed(:, :)
  integer(int64) :: t0, t1, rate, dt
  real(real64) :: max_abs_diff
  real(real64) :: secs_cpu, secs_gpu, bw_cpu, bw_gpu, bytes_moved

  ! Distances count representable intervals, coalescing both zeros.
  subnormal = transfer(1_int32, 0.0_real32)
  if (ulp_distance(-0.0_real32, 0.0_real32) /= 0) error stop "zero distance"
  if (ulp_distance(-subnormal, subnormal) /= 2) error stop "subnormal distance"
  if (ulp_distance(-1.0_real32, nearest(-1.0_real32, -1.0_real32)) /= 1) error stop "adjacent negatives"
  if (ulp_distance(-huge(original), huge(original)) /= 4278190078_int64) error stop "wide ULP distance"

  ! 1. Issue #13 exact asymmetric 3x5 driver check (allocatable arrays for managed memory)
  allocate (w_small(5, 3), x1(5), x2(5), y1(3), y2(3))
  ! Row 1 = [1, 2, 4, 8, 16], Row 2 = [-3, 5, 0, 1, 2], Row 3 = [7, -1, 3, 0, -4]
  w_small(:, 1) = [1.0_real32, 2.0_real32, 4.0_real32, 8.0_real32, 16.0_real32]
  w_small(:, 2) = [-3.0_real32, 5.0_real32, 0.0_real32, 1.0_real32, 2.0_real32]
  w_small(:, 3) = [7.0_real32, -1.0_real32, 3.0_real32, 0.0_real32, -4.0_real32]
  x1 = [2.0_real32, -1.0_real32, 3.0_real32, 0.0_real32, 4.0_real32]
  x2 = [-1.0_real32, 4.0_real32, 0.0_real32, 2.0_real32, 3.0_real32]

  allocate (packed(3,5))
  call ft_repack_w_gpu_f32(w_small, packed)
  call ft_matvec_f32_gpu_dc(y1, packed, x1)
  call ft_matvec_f32_gpu_dc(y2, packed, x2)
  call require_same(y1, EXP1)
  call require_same(y2, EXP2)
  deallocate (packed)
  call ft_matvec_f32_dc(y1, w_small, x1)
  call ft_matvec_f32_dc(y2, w_small, x2)
  do j = 1, 3
    if (transfer(y1(j), 0_int32) /= transfer(EXP1(j), 0_int32)) then
      error stop "FAIL: asymmetric check 1 != [76, -3, 8]"
    end if
    if (transfer(y2(j), 0_int32) /= transfer(EXP2(j), 0_int32)) then
      error stop "FAIL: asymmetric check 2 != [71, 31, -23]"
    end if
  end do
  print '(a,3f6.1,a,3f6.1)', "asymmetric_3x5: y1=", y1, "  y2=", y2

  ! Exercise every tail with and without a complete lane group. Integer
  ! inputs keep the independently accumulated oracle exact in binary32.
  do r = 1, 16
    allocate (w_cpu(r,3), packed(3,r), x(r))
    x = [(real(mod(i,5)-2,real32),i=1,r)]
    do j = 1, 3
      w_cpu(:,j) = [(real(3*i-j,real32),i=1,r)]
    end do
    call ft_repack_w_gpu_f32(w_cpu, packed)
    call ft_matvec_f32_dc(y1, w_cpu, x)
    call ft_matvec_f32_gpu_dc(y2, packed, x)
    call require_same(y1, y2)
    do j = 1, 3
      original = 0.0_real32
      do i = 1, r
        original = original + w_cpu(i,j) * x(i)
      end do
      if (transfer(original,0_int32) /= transfer(y1(j),0_int32)) error stop "tail oracle"
    end do
    deallocate (w_cpu, packed, x)
  end do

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

  call ft_repack_w_gpu_f32(w_cpu, w_gpu)

  ! Warm-up passes (absorb managed memory first-touch migration)
  call ft_matvec_f32_dc(y_cpu, w_cpu, x)
  call ft_matvec_f32_gpu_dc(y_gpu, w_gpu, x)

  call require_same(y_cpu,y_gpu)
  original = x(1)
  call system_clock(count_rate=rate)
  if (rate <= 0_int64) error stop "missing timer"
  bytes_moved = real(N_REPS, real64) * 4.0_real64 * real(N_IN * N_OUT + N_IN + N_OUT, real64)

  call system_clock(count=t0)
  do r = 1, N_REPS
    call ft_matvec_f32_dc(y_cpu, w_cpu, x)
    receipts(r,1) = y_cpu(r)
    x(1) = 0.5_real32*y_cpu(r)
  end do
  call system_clock(count=t1)
  dt = max(1_int64, t1 - t0)
  secs_cpu = real(dt, real64) / real(rate, real64)
  bw_cpu = bytes_moved / (secs_cpu * 1.0e9_real64)
  x(1) = original

  call system_clock(count=t0)
  do r = 1, N_REPS
    call ft_matvec_f32_gpu_dc(y_gpu, w_gpu, x)
    receipts(r,2) = y_gpu(r)
    x(1) = 0.5_real32*y_gpu(r)
  end do
  call system_clock(count=t1)
  dt = max(1_int64, t1 - t0)
  secs_gpu = real(dt, real64) / real(rate, real64)
  bw_gpu = bytes_moved / (secs_gpu * 1.0e9_real64)

  call require_same(receipts(:,1),receipts(:,2))
  n_bit_diff = 0
  max_abs_diff = 0.0_real64
  do j = 1, N_OUT
    if (ibits(transfer(y_cpu(j),0_int32),23,8)==255 .or. &
        ibits(transfer(y_gpu(j),0_int32),23,8)==255) error stop "nonfinite result"
    if (transfer(y_cpu(j), 0_int32) /= transfer(y_gpu(j), 0_int32)) then
      n_bit_diff = n_bit_diff + 1
      max_abs_diff = max(max_abs_diff, abs(real(y_cpu(j),real64) - real(y_gpu(j),real64)))
    end if
  end do
  if (n_bit_diff /= 0 .or. max_abs_diff > 1.0e-4_real64) then
    print '(a,i0,a,es12.4)', "bit differences ", n_bit_diff, " max absolute difference ", max_abs_diff
    error stop "FAIL: GPU-coalesced do concurrent matvec failed T0 bit check"
  end if

  ! 3. Measure GPU vs host sequential cos/sin/exp max ULP difference
  allocate (tx(N_TRIG), tc(N_TRIG), ts(N_TRIG), te(N_TRIG))
  do i = 1, N_TRIG
    tx(i) = real(i - 512, real32) * 0.03125_real32
  end do
  call spike_eval_trig_exp(tx, tc, ts, te, N_TRIG)
  max_ulp_c = 0; max_ulp_s = 0; max_ulp_e = 0
  do i = 1, N_TRIG
    ulp = ulp_distance(tc(i),cos(tx(i)))
    if (ulp > max_ulp_c) max_ulp_c = ulp
    ulp = ulp_distance(ts(i),sin(tx(i)))
    if (ulp > max_ulp_s) max_ulp_s = ulp
    ulp = ulp_distance(te(i),exp(-abs(tx(i))))
    if (ulp > max_ulp_e) max_ulp_e = ulp
  end do

  print '(a,i0,a,i0,a,i0,a,es10.3,a,f8.2,a,f8.2,a)', "gpu_offload_spike: ", N_OUT, "x", N_IN, &
    " F32 matvec bit_diffs=", n_bit_diff, " max_abs=", max_abs_diff, &
    "  cpu_layout_bw=", bw_cpu, " GB/s  coalesced_bw=", bw_gpu, " GB/s"
  print '(a,i0,a,i0,a,i0)', "trig_exp_max_ulp (dc vs host): cos=", max_ulp_c, &
    "  sin=", max_ulp_s, "  exp=", max_ulp_e

  deallocate (w_small, x1, x2, y1, y2, w_cpu, w_gpu, x, y_cpu, y_gpu, tx, tc, ts, te)

contains

  integer(int64) function ordered(xv) result(key)
    real(real32), intent(in) :: xv
    integer(int32) :: bits
    bits = transfer(xv,0_int32)
    if (ibits(bits,23,8)==255) error stop "nonfinite measurement"
    key = int(ibits(bits,0,31),int64)
    if (btest(bits,31)) key = -key
  end function

  integer(int64) function ulp_distance(a,b) result(d)
    real(real32), intent(in) :: a,b
    d = abs(ordered(a)-ordered(b))
  end function

  subroutine require_same(a,b)
    real(real32), intent(in) :: a(:),b(:)
    integer :: k
    if (size(a)/=size(b)) error stop "shape mismatch"
    do k=1,size(a)
      if (ulp_distance(a(k),b(k))/=0) error stop "finite output mismatch"
      if (transfer(a(k),0_int32)/=transfer(b(k),0_int32)) error stop "sign bit mismatch"
    end do
  end subroutine
end program gpu_offload_spike
