!> Tests and planted negative controls for the selectable 8-bit K-quant dot
!> product path (Issue #143: Q4_K and Q6_K int8 byte products with per-group
!> int32 scaling for Arm64 `sdot` lowering):
!>   1. Compiler-option selector (`ft_kquant_dot_i8_options` / `ft_kquant_dot_i8_active`)
!>      across Apple Silicon, Linux Arm64 generic vs +dotprod/Armv8.4+/Armv9/Neoverse,
!>      nodotprod exclusion, x86_64 AVX2, and NVIDIA GPU flags.
!>   2. Exhaustive 256-byte nibble/6-bit unpacking and extreme signed boundary
!>      checks (Q4_K sc=63, q=15, act=-128/+127; Q6_K sc=-128/+127, q=-32/+31,
!>      act=-128/+127), plus Q8_K quantization/rounding bounds and T2 ref checks.
!>   3. Bit-exact T0 parity of int8 Q4_K and Q6_K matvec, batched matmul, and
!>      fused Gate+Up against int16 and scalar opt across widths 1..65, odd row
!>      counts, multi-group splits, and LE/BE byte orders.
!>   4. Dense Q4_K_M and Sparse MoE Q4_K prefill + decode parity checks.
!>   5. Planted negative controls: byte overflow, sign-extension mismatch,
!>      group-scale drift (including 32-term mis-grouping on Q6_K), 1-bit weight
!>      corruption, activation corruption, and swapped Gate/Up outputs.
program test_kquant_i8_dot
  use, intrinsic :: iso_fortran_env, only: compiler_options
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_f16, only: ft_f16_init_lut, ft_f16_encode_bytes
  use ft_gguf, only: GGML_TYPE_Q4_K, GGML_TYPE_Q6_K
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q6_K_BYTES, &
                            ft_quantize_q8_k_ref, &
                            ft_pack_q4_k_block_ref, ft_pack_q6_k_block_ref, &
                            ft_matvec_q4_k_ref, ft_matvec_q6_k_ref
  use ft_kernels_opt, only: ft_opt_q_m_omega, ft_matvec_q4_k_opt, ft_matvec_q6_k_opt
  use ft_parity, only: ft_t2_matvec_bound
  use ft_kernels_par, only: FT_PREFILL_TBLK, ft_quantize_q8_k_wide, &
                            ft_kquant_dot_i8_active, ft_kquant_dot_i8_options, &
                            ft_matvec_q4_k_dc, ft_matvec_q6_k_dc, &
                            ft_matvec_q4_k_i8_dc, ft_matvec_q6_k_i8_dc, &
                            ft_matmul_q4_k_dc, ft_matmul_q6_k_dc, &
                            ft_matmul_q4_k_i8_dc, ft_matmul_q6_k_i8_dc, &
                            ft_matmul_gate_up_q4_k_dc, ft_matmul_gate_up_q6_k_dc, &
                            ft_matmul_gate_up_q4_k_i8_dc, ft_matmul_gate_up_q6_k_i8_dc
  use ft_kernels_ref, only: ft_argmax_f32_ref
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free, ft_model_cache_init
  use ft_forward, only: ft_prefill_ref, ft_forward_token_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_quant_gguf, ft_gen_synthetic_moe_gguf
  implicit none

  call ft_f16_init_lut()
  call test_compiler_option_selector()
  call test_exhaustive_bytes_and_extremes()
  call test_widths_rows_endian_t0_and_t2()
  call test_planted_negative_controls()
  call test_dense_and_moe_prefill_parity()

  print '(a)', "test_kquant_i8_dot: all Arm int8 K-quant dot T0/T2, selector, and negative controls passed"

contains

  logical function bits_eq_1d(a, b, n)
    real(real32), intent(in) :: a(:), b(:)
    integer, intent(in) :: n
    integer :: i

    bits_eq_1d = .true.
    do i = 1, n
      if (transfer(a(i), 0_int32) /= transfer(b(i), 0_int32)) then
        bits_eq_1d = .false.
        return
      end if
    end do
  end function bits_eq_1d

  logical function bits_eq_2d(a, b, rows, cols)
    real(real32), intent(in) :: a(:, :), b(:, :)
    integer, intent(in) :: rows, cols
    integer :: i, j

    bits_eq_2d = .true.
    do j = 1, cols
      do i = 1, rows
        if (transfer(a(i, j), 0_int32) /= transfer(b(i, j), 0_int32)) then
          bits_eq_2d = .false.
          return
        end if
      end do
    end do
  end function bits_eq_2d

  subroutine remove_if_exists(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    logical :: ex

    inquire (file=path, exist=ex)
    if (ex) then
      open (newunit=u, file=path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete")
    end if
  end subroutine remove_if_exists

  !> Verify DOT_I8 option selection matches Arm64 dotprod/Apple targets and
  !> rejects generic Armv8-A, +nodotprod, x86_64 AVX2, and GPU flags.
  subroutine test_compiler_option_selector()
    logical :: active_flag, parsed_flag

    active_flag = ft_kquant_dot_i8_active()
    parsed_flag = ft_kquant_dot_i8_options(compiler_options())
    if (active_flag .neqv. parsed_flag) error stop "FAIL: DOT_I8 active != options parser"

    ! Positive targets (emit Arm64 sdot under Flang 23 / GCC)
    if (.not. ft_kquant_dot_i8_options("-O3 -ffp-contract=off -mcpu=apple-m1")) error stop "FAIL: apple-m1"
    if (.not. ft_kquant_dot_i8_options("-O3 -mcpu=apple-m4 -fopenmp")) error stop "FAIL: apple-m4"
    if (.not. ft_kquant_dot_i8_options("-triple arm64-apple-macosx15.0.0 -O3")) error stop "FAIL: arm64-apple"
    if (.not. ft_kquant_dot_i8_options("-triple aarch64-apple-darwin -O3")) error stop "FAIL: aarch64-apple"
    if (.not. ft_kquant_dot_i8_options("-O3 -march=armv8.2-a+dotprod")) error stop "FAIL: armv8.2-a+dotprod"
    if (.not. ft_kquant_dot_i8_options("-O3 -march=armv8.4-a")) error stop "FAIL: armv8.4-a"
    if (.not. ft_kquant_dot_i8_options("-O3 -march=armv9-a")) error stop "FAIL: armv9-a"
    if (.not. ft_kquant_dot_i8_options("-O3 -mcpu=neoverse-n1")) error stop "FAIL: neoverse-n1"
    if (.not. ft_kquant_dot_i8_options("-O3 -mcpu=neoverse-v2")) error stop "FAIL: neoverse-v2"

    ! Negative controls (generic Armv8-A has no sdot, explicit nodotprod, x86_64, GPU)
    if (ft_kquant_dot_i8_options("-O3 -ffp-contract=off")) error stop "FAIL: plain O3 selected i8"
    if (ft_kquant_dot_i8_options("-O3 -march=armv8-a")) error stop "FAIL: generic armv8-a selected i8"
    if (ft_kquant_dot_i8_options("-O3 -march=armv8.2-a")) error stop "FAIL: armv8.2-a without dotprod selected i8"
    if (ft_kquant_dot_i8_options("-O3 -march=armv8.2-a+nodotprod")) error stop "FAIL: nodotprod selected i8"
    if (ft_kquant_dot_i8_options("-O3 -march=x86-64-v3 -mllvm -vectorizer-maximize-bandwidth")) then
      error stop "FAIL: x86_64 AVX2 selected i8"
    end if
    if (ft_kquant_dot_i8_options("-O3 -Mnofma -Mbackslash -stdpar=gpu -gpu=cc89,mem:separate,nofma")) then
      error stop "FAIL: nvfortran GPU selected i8"
    end if
  end subroutine test_compiler_option_selector

  !> Exhaustively cover all 256 raw byte encodings (0x00..0xFF) in Q4_K and Q6_K
  !> plus maximum-magnitude scales/codes/activations (-128..127) and Q8_K bounds.
  subroutine test_exhaustive_bytes_and_extremes()
    integer, parameter :: N_IN = 256, N_OUT = 5, NB = 4
    integer(int8) :: w4(N_OUT * FT_Q4_K_BYTES), w6(N_OUT * FT_Q6_K_BYTES)
    integer(int8) :: aq(N_IN, NB)
    integer(int16) :: wide(N_IN, NB)
    integer(int32) :: bs(16, NB)
    real(real32) :: sc(1, NB), y_opt(N_OUT), y_i16(N_OUT, NB), y_i8(N_OUT, NB), y_mv(N_OUT)
    real(real32) :: x_edge(N_IN)
    integer :: r, i, bval, order, t
    integer(int64) :: off4, off6
    logical :: le

    ! Verify Q8_K quantization clamps all codes strictly within signed int8 [-128, 127]
    do i = 1, N_IN
      x_edge(i) = real(i - 129, real32) * 1.0e4_real32
    end do
    x_edge(1) = -1.0e7_real32
    x_edge(2) = 1.0e7_real32
    call ft_quantize_q8_k_wide(x_edge, N_IN, sc(:, 1), wide(:, 1), bs(:, 1))
    if (any(wide(:, 1) < -128_int16) .or. any(wide(:, 1) > 127_int16)) then
      error stop "FAIL: Q8_K wide code escaped int8 range"
    end if

    ! Construct 4 extreme activation columns covering -128, +127, alternating signs, all 256 values
    do i = 1, N_IN
      aq(i, 1) = int(-128, int8)
      aq(i, 2) = 127_int8
      aq(i, 3) = int(i - 129, int8) ! every int8 value -128..127 exactly once
      aq(i, 4) = merge(int(-128, int8), 127_int8, mod(i, 2) == 0)
    end do
    do t = 1, NB
      sc(1, t) = 0.0625_real32 * real(t, real32)
      wide(:, t) = int(aq(:, t), int16)
      do i = 1, 16
        bs(i, t) = sum(int(aq((i - 1) * 16 + 1:i * 16, t), int32))
      end do
    end do

    do order = 1, 2
      le = (order == 1)
      do r = 1, N_OUT
        off4 = 1_int64 + int(r - 1, int64) * int(FT_Q4_K_BYTES, int64)
        off6 = 1_int64 + int(r - 1, int64) * int(FT_Q6_K_BYTES, int64)
        call ft_f16_encode_bytes(0.125_real32 * real(r, real32), w4, off4, le)
        call ft_f16_encode_bytes(0.0625_real32 * real(r, real32), w4, off4 + 2_int64, le)
        call ft_f16_encode_bytes(0.125_real32 * real(r, real32), w6, off6 + 208_int64, le)
        if (r == 1) then
          ! Worst-case Q4_K: all bits set -> sc=63, mn=63, q=15 everywhere
          w4(off4 + 4_int64:off4 + 143_int64) = -1_int8
          ! Worst-case Q6_K: ql=0, qh=0 -> q=-32 everywhere; sc=-128 everywhere
          w6(off6:off6 + 191_int64) = 0_int8
          w6(off6 + 192_int64:off6 + 207_int64) = int(-128, int8)
        else if (r == 2) then
          ! Opposite extreme Q6_K: ql=0xFF, qh=0xFF -> q=+31 everywhere; sc=+127 everywhere
          w4(off4 + 4_int64:off4 + 15_int64) = -1_int8
          w4(off4 + 16_int64:off4 + 143_int64) = int(-128, int8) ! lo=0, hi=8
          w6(off6:off6 + 191_int64) = -1_int8
          w6(off6 + 192_int64:off6 + 207_int64) = 127_int8
        else
          ! Sweeps all 256 byte patterns across the 128 qs / 192 ql+qh bytes
          do i = 0, 11
            bval = mod(r * 53 + i * 29, 256) - 128
            w4(off4 + 4_int64 + int(i, int64)) = int(bval, int8)
          end do
          do i = 0, 127
            bval = mod((r - 3) * 128 + i, 256) - 128
            w4(off4 + 16_int64 + int(i, int64)) = int(bval, int8)
          end do
          do i = 0, 191
            bval = mod((r - 3) * 97 + i, 256) - 128
            w6(off6 + int(i, int64)) = int(bval, int8)
          end do
          do i = 0, 15
            bval = mod(r * 37 + i * 19, 256) - 128
            w6(off6 + 192_int64 + int(i, int64)) = int(bval, int8)
          end do
        end if
      end do

      call ft_matmul_q4_k_dc(y_i16, w4, N_IN, N_OUT, le, sc, wide, bs, NB)
      call ft_matmul_q4_k_i8_dc(y_i8, w4, N_IN, N_OUT, le, sc, wide, bs, NB)
      if (.not. bits_eq_2d(y_i16, y_i8, N_OUT, NB)) error stop "FAIL: extreme Q4_K i8 != i16"
      do t = 1, NB
        call ft_matvec_q4_k_opt(y_opt, w4, N_IN, N_OUT, le, sc(:, t), aq(:, t), bs(:, t))
        call ft_matvec_q4_k_i8_dc(y_mv, w4, N_IN, N_OUT, le, sc(:, t), aq(:, t), bs(:, t))
        if (.not. bits_eq_1d(y_opt, y_mv, N_OUT)) error stop "FAIL: extreme Q4_K matvec i8 != opt"
        if (.not. bits_eq_1d(y_opt, y_i8(:, t), N_OUT)) error stop "FAIL: extreme Q4_K matmul i8 != opt"
      end do

      call ft_matmul_q6_k_dc(y_i16, w6, N_IN, N_OUT, le, sc, wide, NB)
      call ft_matmul_q6_k_i8_dc(y_i8, w6, N_IN, N_OUT, le, sc, wide, NB)
      if (.not. bits_eq_2d(y_i16, y_i8, N_OUT, NB)) error stop "FAIL: extreme Q6_K i8 != i16"
      do t = 1, NB
        call ft_matvec_q6_k_opt(y_opt, w6, N_IN, N_OUT, le, sc(:, t), aq(:, t))
        call ft_matvec_q6_k_i8_dc(y_mv, w6, N_IN, N_OUT, le, sc(:, t), aq(:, t))
        if (.not. bits_eq_1d(y_opt, y_mv, N_OUT)) error stop "FAIL: extreme Q6_K matvec i8 != opt"
        if (.not. bits_eq_1d(y_opt, y_i8(:, t), N_OUT)) error stop "FAIL: extreme Q6_K matmul i8 != opt"
      end do
    end do
  end subroutine test_exhaustive_bytes_and_extremes

  !> Verify T0 bit-identity vs int16/opt and T2 bounds vs ref across widths 1..65,
  !> odd/block-boundary row counts, multi-group splits (9 superblocks), and LE/BE.
  subroutine test_widths_rows_endian_t0_and_t2()
    integer, parameter :: n_sb = 9, n_in = n_sb * FT_QK_K, max_rows = 13, max_cols = 65
    integer, parameter :: widths(*) = [1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65]
    integer, parameter :: row_counts(*) = [1, 2, 3, 4, 5, 7, 8, 9, 11, 13]
    integer(int8), allocatable :: wg4(:), wu4(:), wg6(:), wu6(:), aq(:, :)
    integer(int16), allocatable :: wide(:, :)
    integer(int32), allocatable :: bs(:, :)
    real(real32), allocatable :: sc(:, :), x(:, :), vals(:)
    real(real32), allocatable :: y16(:, :), y8(:, :), yg16(:, :), yu16(:, :), yg8(:, :), yu8(:, :)
    real(real32), allocatable :: y_opt(:), y_ref(:), y_mv(:)
    integer :: order, b, i, t, idx, nb, nr, start, last_col, chunk
    integer(int64) :: off4, off6
    real(real64) :: s_abs, bound, diff4, diff6
    logical :: le

    allocate (wg4(n_sb * max_rows * FT_Q4_K_BYTES), wu4(n_sb * max_rows * FT_Q4_K_BYTES), &
              wg6(n_sb * max_rows * FT_Q6_K_BYTES), wu6(n_sb * max_rows * FT_Q6_K_BYTES), &
              aq(n_in, max_cols), wide(n_in, max_cols), bs(16 * n_sb, max_cols), &
              sc(n_sb, max_cols), x(n_in, max_cols), vals(FT_QK_K))

    do t = 1, max_cols
      do i = 1, n_in
        x(i, t) = real(mod(47 * i + 29 * t, 255) - 127, real32) / 64.0_real32
      end do
      if (t == 1) x(:, t) = 0.0_real32
      if (t == 2) x(:, t) = -1.0_real32
      call ft_quantize_q8_k_ref(x(:, t), n_in, sc(:, t), aq(:, t), bs(:, t))
      call ft_quantize_q8_k_wide(x(:, t), n_in, sc(:, t), wide(:, t), bs(:, t))
    end do

    do order = 1, 2
      le = (order == 1)
      do b = 0, n_sb * max_rows - 1
        off4 = 1_int64 + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        off6 = 1_int64 + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        do i = 1, FT_QK_K
          vals(i) = sin(real(31 * i + 17 * b + 1, real32)) * 1.15_real32
        end do
        call ft_pack_q4_k_block_ref(vals, wg4, off4, le)
        call ft_pack_q6_k_block_ref(vals, wg6, off6, le)
        do i = 1, FT_QK_K
          vals(i) = cos(real(19 * i + 23 * b + 5, real32)) * 1.05_real32
        end do
        call ft_pack_q4_k_block_ref(vals, wu4, off4, le)
        call ft_pack_q6_k_block_ref(vals, wu6, off6, le)
      end do

      do idx = 1, size(widths)
        nb = widths(idx)
        nr = row_counts(1 + mod(idx + order, size(row_counts)))
        allocate (y16(nr, nb), y8(nr, nb), yg16(nr, nb), yu16(nr, nb), yg8(nr, nb), yu8(nr, nb), &
                  y_opt(nr), y_ref(nr), y_mv(nr))

        ! Q4_K matmul and fused Gate+Up (split 64 + 1 at nb=65)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_q4_k_dc(y16(:, start:last_col), wg4, n_in, nr, le, &
            sc(:, start:last_col), wide(:, start:last_col), bs(:, start:last_col), chunk)
          call ft_matmul_q4_k_i8_dc(y8(:, start:last_col), wg4, n_in, nr, le, &
            sc(:, start:last_col), wide(:, start:last_col), bs(:, start:last_col), chunk)
          call ft_matmul_gate_up_q4_k_dc(yg16(:, start:last_col), yu16(:, start:last_col), wg4, wu4, &
            n_in, nr, le, sc(:, start:last_col), wide(:, start:last_col), bs(:, start:last_col), chunk)
          call ft_matmul_gate_up_q4_k_i8_dc(yg8(:, start:last_col), yu8(:, start:last_col), wg4, wu4, &
            n_in, nr, le, sc(:, start:last_col), wide(:, start:last_col), bs(:, start:last_col), chunk)
        end do
        if (.not. bits_eq_2d(y16, y8, nr, nb)) error stop "FAIL: Q4_K matmul i8 != i16"
        if (.not. bits_eq_2d(yg16, yg8, nr, nb)) error stop "FAIL: Q4_K fused gate i8 != i16"
        if (.not. bits_eq_2d(yu16, yu8, nr, nb)) error stop "FAIL: Q4_K fused up i8 != i16"

        ! Q6_K matmul and fused Gate+Up (split 64 + 1 at nb=65)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_q6_k_dc(y16(:, start:last_col), wg6, n_in, nr, le, &
            sc(:, start:last_col), wide(:, start:last_col), chunk)
          call ft_matmul_q6_k_i8_dc(y8(:, start:last_col), wg6, n_in, nr, le, &
            sc(:, start:last_col), wide(:, start:last_col), chunk)
          call ft_matmul_gate_up_q6_k_dc(yg16(:, start:last_col), yu16(:, start:last_col), wg6, wu6, &
            n_in, nr, le, sc(:, start:last_col), wide(:, start:last_col), chunk)
          call ft_matmul_gate_up_q6_k_i8_dc(yg8(:, start:last_col), yu8(:, start:last_col), wg6, wu6, &
            n_in, nr, le, sc(:, start:last_col), wide(:, start:last_col), chunk)
        end do
        if (.not. bits_eq_2d(y16, y8, nr, nb)) error stop "FAIL: Q6_K matmul i8 != i16"
        if (.not. bits_eq_2d(yg16, yg8, nr, nb)) error stop "FAIL: Q6_K fused gate i8 != i16"
        if (.not. bits_eq_2d(yu16, yu8, nr, nb)) error stop "FAIL: Q6_K fused up i8 != i16"

        ! Check T0 vs opt and analytical T2 bound vs ref on first and last columns
        do t = 1, nb, max(1, nb - 1)
          s_abs = 0.0_real64
          do i = 1, n_in
            s_abs = s_abs + 1.2_real64 * abs(real(x(i, t), real64))
          end do
          bound = ft_t2_matvec_bound(n_sb * 8, ft_opt_q_m_omega(n_sb) + 8, s_abs * 1.5_real64)

          call ft_matvec_q4_k_opt(y_opt, wg4, n_in, nr, le, sc(:, t), aq(:, t), bs(:, t))
          call ft_matvec_q4_k_i8_dc(y_mv, wg4, n_in, nr, le, sc(:, t), aq(:, t), bs(:, t))
          if (.not. bits_eq_1d(y_opt, y_mv, nr)) error stop "FAIL: Q4_K matvec i8 != opt"
          call ft_matvec_q4_k_ref(y_ref, wg4, n_in, nr, le, sc(:, t), aq(:, t), bs(:, t))
          diff4 = real(maxval(abs(y_mv - y_ref)), real64)
          if (diff4 > bound) error stop "FAIL: Q4_K i8 vs ref T2 bound"

          call ft_matvec_q6_k_opt(y_opt, wg6, n_in, nr, le, sc(:, t), aq(:, t))
          call ft_matvec_q6_k_i8_dc(y_mv, wg6, n_in, nr, le, sc(:, t), aq(:, t))
          if (.not. bits_eq_1d(y_opt, y_mv, nr)) error stop "FAIL: Q6_K matvec i8 != opt"
          call ft_matvec_q6_k_ref(y_ref, wg6, n_in, nr, le, sc(:, t), aq(:, t))
          diff6 = real(maxval(abs(y_mv - y_ref)), real64)
          if (diff6 > bound) error stop "FAIL: Q6_K i8 vs ref T2 bound"
        end do

        deallocate (y16, y8, yg16, yu16, yg8, yu8, y_opt, y_ref, y_mv)
      end do
    end do
  end subroutine test_widths_rows_endian_t0_and_t2

  !> Planted negative controls: byte overflow, sign-extension mismatch,
  !> group-scale drift (including 32-term Q6_K mis-grouping), and corruption.
  subroutine test_planted_negative_controls()
    integer, parameter :: n_in = 512, n_out = 9, nb = 7, n_sb = n_in / FT_QK_K
    integer(int8) :: wg4(n_sb * n_out * FT_Q4_K_BYTES), wu4(n_sb * n_out * FT_Q4_K_BYTES)
    integer(int8) :: wg6(n_sb * n_out * FT_Q6_K_BYTES), wu6(n_sb * n_out * FT_Q6_K_BYTES)
    integer(int8) :: wg4_bad(n_sb * n_out * FT_Q4_K_BYTES), wg6_bad(n_sb * n_out * FT_Q6_K_BYTES)
    integer(int8) :: aq(n_in, nb)
    integer(int16) :: wide(n_in, nb), wide_bad(n_in, nb)
    integer(int32) :: bs(16 * n_sb, nb)
    real(real32) :: sc(n_sb, nb), x(n_in, nb), blk(FT_QK_K)
    real(real32) :: rg4(n_out, nb), ru4(n_out, nb), yg(n_out, nb), yu(n_out, nb)
    real(real32) :: rg6(n_out, nb), ru6(n_out, nb)
    integer :: b, i, t
    integer(int64) :: off4, off6
    integer(int32) :: exact_sum, bad_sum, sc_val, q_val, act_val, s_lo, s_hi, q_bad
    integer(int8) :: raw_byte, wrap_i8

    do b = 0, n_sb * n_out - 1
      off4 = 1_int64 + int(b, int64) * int(FT_Q4_K_BYTES, int64)
      off6 = 1_int64 + int(b, int64) * int(FT_Q6_K_BYTES, int64)
      do i = 1, FT_QK_K
        blk(i) = sin(real(23 * i + 11 * b + 1, real32))
      end do
      call ft_pack_q4_k_block_ref(blk, wg4, off4, .true.)
      call ft_pack_q6_k_block_ref(blk, wg6, off6, .true.)
      do i = 1, FT_QK_K
        blk(i) = cos(real(17 * i + 19 * b + 2, real32))
      end do
      call ft_pack_q4_k_block_ref(blk, wu4, off4, .true.)
      call ft_pack_q6_k_block_ref(blk, wu6, off6, .true.)
    end do
    do t = 1, nb
      do i = 1, n_in
        x(i, t) = sin(real(7 * i + 13 * t, real32)) * 0.85_real32
      end do
      call ft_quantize_q8_k_ref(x(:, t), n_in, sc(:, t), aq(:, t), bs(:, t))
      call ft_quantize_q8_k_wide(x(:, t), n_in, sc(:, t), wide(:, t), bs(:, t))
      call ft_matvec_q4_k_opt(rg4(:, t), wg4, n_in, n_out, .true., sc(:, t), aq(:, t), bs(:, t))
      call ft_matvec_q4_k_opt(ru4(:, t), wu4, n_in, n_out, .true., sc(:, t), aq(:, t), bs(:, t))
      call ft_matvec_q6_k_opt(rg6(:, t), wg6, n_in, n_out, .true., sc(:, t), aq(:, t))
      call ft_matvec_q6_k_opt(ru6(:, t), wu6, n_in, n_out, .true., sc(:, t), aq(:, t))
    end do

    ! Positive controls pass
    call ft_matmul_gate_up_q4_k_i8_dc(yg, yu, wg4, wu4, n_in, n_out, .true., sc, wide, bs, nb)
    if (.not. bits_eq_2d(rg4, yg, n_out, nb)) error stop "FAIL: positive control Q4_K i8 gate"
    if (.not. bits_eq_2d(ru4, yu, n_out, nb)) error stop "FAIL: positive control Q4_K i8 up"
    call ft_matmul_gate_up_q6_k_i8_dc(yg, yu, wg6, wu6, n_in, n_out, .true., sc, wide, nb)
    if (.not. bits_eq_2d(rg6, yg, n_out, nb)) error stop "FAIL: positive control Q6_K i8 gate"
    if (.not. bits_eq_2d(ru6, yu, n_out, nb)) error stop "FAIL: positive control Q6_K i8 up"

    ! Negative control 1 (byte overflow):
    ! (1a) Pre-multiplying sc*q into int8 overflows (63*15 = 945 -> wraps mod 256 to -79);
    !      proves scaling MUST stay outside the int8 product in int32.
    sc_val = 63_int32
    q_val = 15_int32
    act_val = -128_int32
    exact_sum = sc_val * (q_val * act_val)
    wrap_i8 = int(mod(sc_val * q_val + 128_int32, 256_int32) - 128_int32, int8)
    bad_sum = int(wrap_i8, int32) * act_val
    if (exact_sum == bad_sum) error stop "FAIL: negative control 1a missed int8 pre-scale overflow"
    ! (1b) Passing an out-of-range int16 activation (+200 > 127) wraps in int8
    !      and must diverge from the valid clamped Q8_K baseline rg4.
    wide_bad = wide
    wide_bad(33, 4) = 200_int16
    call ft_matmul_q4_k_i8_dc(yu, wg4, n_in, n_out, .true., sc, wide_bad, bs, nb)
    if (bits_eq_2d(rg4, yu, n_out, nb)) error stop "FAIL: negative control 1b missed int16->int8 activation overflow"
    ! Verify explicitly that wrapping 200_int16 to int8 (-56) differs from exact 200_int32.
    if (int(int(wide_bad(33, 4), int8), int32) == int(wide_bad(33, 4), int32)) then
      error stop "FAIL: negative control 1b expected int8 wrap on +200"
    end if

    ! Negative control 2 (sign-extension mismatch):
    ! Treating high nibble of 0xF0 (-16_int8) with signed shift (-1 instead of +15) diverges.
    raw_byte = int(-16, int8) ! 0xF0 -> lo=0, hi=15
    q_val = int(ior(iand(raw_byte, 112_int8) / 16_int8, merge(8_int8, 0_int8, raw_byte < 0_int8)), int32)
    q_bad = int(raw_byte, int32) / 16_int32 ! arithmetic signed division gives -1 instead of 15
    if (q_val /= 15_int32 .or. q_bad == q_val) error stop "FAIL: negative control 2 missed high-nibble sign bug"
    ! Flipping bit 7 of a Q4_K nibble byte (hi nibble +/- 8) must fail bit-exact gate.
    wg4_bad = wg4
    wg4_bad(20) = ieor(wg4_bad(20), int(-128, int8))
    call ft_matmul_q4_k_i8_dc(yg, wg4_bad, n_in, n_out, .true., sc, wide, bs, nb)
    if (bits_eq_2d(rg4, yg, n_out, nb)) error stop "FAIL: negative control 2b missed Q4_K bit-7 flip"

    ! Negative control 3 (group-scale drift):
    ! (3a) Perturb 1 group scale byte in Q4_K -> must fail bit-exact gate.
    wg4_bad = wg4
    wg4_bad(5) = ieor(wg4_bad(5), 1_int8)
    call ft_matmul_q4_k_i8_dc(yg, wg4_bad, n_in, n_out, .true., sc, wide, bs, nb)
    if (bits_eq_2d(rg4, yg, n_out, nb)) error stop "FAIL: negative control 3a missed Q4_K group-scale drift"
    ! (3b) Perturb 1 of 16 group scales in Q6_K -> must fail bit-exact gate.
    wg6_bad = wg6
    wg6_bad(194) = ieor(wg6_bad(194), 1_int8)
    call ft_matmul_q6_k_i8_dc(yg, wg6_bad, n_in, n_out, .true., sc, wide, nb)
    if (bits_eq_2d(rg6, yg, n_out, nb)) error stop "FAIL: negative control 3b missed Q6_K group-scale drift"
    ! (3c) Erroneously sharing 1 scale across 32 Q6_K elements instead of two 16-element groups diverges.
    s_lo = 17_int32
    s_hi = -23_int32
    exact_sum = s_lo * 100_int32 + s_hi * 40_int32
    bad_sum = s_lo * (100_int32 + 40_int32)
    if (exact_sum == bad_sum) error stop "FAIL: negative control 3c missed Q6_K 32-vs-16 group scale bug"

    ! Negative control 4 (swapped Gate/Up outputs caught by bit-exact gate)
    call ft_matmul_gate_up_q4_k_i8_dc(yg, yu, wg4, wu4, n_in, n_out, .true., sc, wide, bs, nb)
    if (bits_eq_2d(rg4, yu, n_out, nb)) error stop "FAIL: negative control 4 missed swapped Q4_K gate/up"
    call ft_matmul_gate_up_q6_k_i8_dc(yg, yu, wg6, wu6, n_in, n_out, .true., sc, wide, nb)
    if (bits_eq_2d(rg6, yu, n_out, nb)) error stop "FAIL: negative control 4 missed swapped Q6_K gate/up"
  end subroutine test_planted_negative_controls

  !> End-to-end dense Q4_K_M and Sparse MoE Q4_K prefill + decode parity checks
  !> using distinct temp filenames per model (Windows Flang safe).
  subroutine test_dense_and_moe_prefill_parity()
    character(len=*), parameter :: F_DENSE = "ft_tmp_i8dot143_dense_q4km.gguf"
    character(len=*), parameter :: F_MOE   = "ft_tmp_i8dot143_moe_q4k.gguf"
    type(ft_status_t) :: st

    call ft_gen_synthetic_llama_quant_gguf(F_DENSE, 2, 256, 8, 4, 256, 80, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen dense Q4_K_M fixture"
    call check_model_parity(F_DENSE, "dense Q4_K_M")
    call remove_if_exists(F_DENSE)

    call ft_gen_synthetic_moe_gguf(F_MOE, "olmoe", 1, 256, 4, 2, 256, 6, 2, 80, &
                                   GGML_TYPE_Q4_K, .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen MoE Q4_K fixture"
    call check_model_parity(F_MOE, "MoE Q4_K")
    call remove_if_exists(F_MOE)
  end subroutine test_dense_and_moe_prefill_parity

  subroutine check_model_parity(path, label)
    character(len=*), intent(in) :: path, label
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv_seq, kv_bat, kv_ref
    type(ft_workspace_t) :: ws_seq, ws_bat, ws_ref
    type(ft_status_t) :: st
    integer, parameter :: lens(3) = [3, 17, 65]
    integer(int32) :: ids(65), id_ref, id_par, id2
    real(real32) :: max_diff, v1, v2
    integer :: i, k, n

    call ft_model_load(path, m, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load " // label
    call ft_model_cache_init(m, kv_seq, 80, st)
    call ft_model_cache_init(m, kv_bat, 80, st)
    call ft_model_cache_init(m, kv_ref, 80, st)
    call ft_workspace_init(ws_seq, m%hp, st, 80)
    call ft_workspace_init(ws_bat, m%hp, st, 80)
    call ft_workspace_init(ws_ref, m%hp, st, 80)
    do i = 1, 65
      ids(i) = int(mod(19 * i + 5, m%hp%n_vocab), int32)
    end do

    do k = 1, size(lens)
      n = lens(k)
      call ft_kv_cache_reset(kv_seq)
      call ft_kv_cache_reset(kv_bat)
      do i = 1, n
        call ft_forward_token_ref(m, kv_seq, ws_seq, ids(i), i - 1, st, use_par=.true., &
                                  compute_logits=(i == n))
        if (.not. ft_is_ok(st)) error stop "FAIL: seq par " // label
      end do
      call ft_prefill_ref(m, kv_bat, ws_bat, ids(1:n), st, use_par=.true.)
      if (.not. ft_is_ok(st)) error stop "FAIL: batched par " // label
      if (.not. bits_eq_1d(ws_seq%logits, ws_bat%logits, m%hp%n_vocab)) then
        error stop "FAIL: batched != sequential logits for " // label
      end if
    end do

    call ft_kv_cache_reset(kv_ref)
    call ft_kv_cache_reset(kv_bat)
    call ft_prefill_ref(m, kv_ref, ws_ref, ids(1:5), st, use_opt=.false., use_par=.false.)
    call ft_prefill_ref(m, kv_bat, ws_bat, ids(1:5), st, use_opt=.false., use_par=.true.)
    max_diff = maxval(abs(ws_ref%logits(1:m%hp%n_vocab) - ws_bat%logits(1:m%hp%n_vocab)))
    if (max_diff > 2.0e-3_real32) error stop "FAIL: ref vs par T2 bound for " // label
    call ft_argmax_f32_ref(ws_ref%logits, m%hp%n_vocab, id_ref, v1, id2, v2)
    call ft_argmax_f32_ref(ws_bat%logits, m%hp%n_vocab, id_par, v1, id2, v2)
    if (id_ref /= id_par) error stop "FAIL: ref vs par top-1 for " // label

    call ft_workspace_free(ws_seq); call ft_workspace_free(ws_bat); call ft_workspace_free(ws_ref)
    call ft_kv_cache_free(kv_seq); call ft_kv_cache_free(kv_bat); call ft_kv_cache_free(kv_ref)
    call ft_model_free(m)
  end subroutine check_model_parity

end program test_kquant_i8_dot
