!> Wave 9 offline tests for standard Fortran 2018 `do concurrent` kernels:
!>   1. Bit-for-bit T0 identity between ft_kernels_par (do concurrent with
!>      default(none) shared/local) and ft_kernels_opt across F32, F16, BF16,
!>      Q8_0, Q4_0, Q4_K, Q5_K, and Q6_K matvecs.
!>   2. Widened-region fused QKV and fused Gate+Up bit-identity vs separate calls.
!>   3. Head-parallel GQA attention bit-identity vs ft_attention_gqa_f32_ref.
!>   4. GPU-coalesced repacked layout W_gpu(n_out, n_in) bit-identity vs CPU layout.
!>   5. End-to-end bit-identity (par == opt) on Llama F32, Qwen2, and Q4_K_M models.
program test_par_dc
  use ft_kinds, only: int8, int16, int32, int64, real32
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_f16, only: ft_f16_init_lut, ft_f16_bits_to_f32, &
                    ft_f16_encode_bytes, ft_bf16_encode_bytes, &
                    ft_f32_to_f16_bits
  use ft_gguf, only: GGML_TYPE_Q4_K, GGML_TYPE_Q6_K
  use ft_kernels_ref, only: ft_attention_gqa_f32_ref, ft_attention_gqa_f16kv_ref, &
                            ft_attention_gqa_q8kv_ref
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES, &
                          ft_quantize_q8_0_ref, ft_quantize_q8_0_bytes_ref, &
                          ft_quantize_q4_0_bytes_ref, ft_quantize_q5_0_bytes_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_quantize_q8_k_ref, &
                            ft_pack_q4_k_block_ref, ft_pack_q5_k_block_ref, &
                            ft_pack_q6_k_block_ref
  use ft_kernels_opt, only: ft_matvec_f32_opt, ft_matvec_f16_opt, ft_matvec_bf16_opt, &
                            ft_matvec_q8_0_opt, ft_matvec_q4_0_opt, ft_matvec_q5_0_opt, &
                            ft_matvec_q4_k_opt, ft_matvec_q5_k_opt, ft_matvec_q6_k_opt
  use ft_kernels_par, only: FT_QT_Q8_0, FT_QT_Q5_0, &
                            FT_QT_Q4_K, FT_QT_Q5_K, FT_QT_Q6_K, &
                            ft_f16_bits_to_f32_dc, &
                            ft_matvec_f32_dc, ft_matvec_qkv_f32_dc, ft_matvec_gate_up_f32_dc, &
                            ft_matvec_qkv_q_dc, ft_matvec_gate_up_q_dc, &
                            ft_matvec_f16_dc, ft_matvec_bf16_dc, &
                            ft_matvec_q8_0_dc, ft_matvec_q4_0_dc, ft_matvec_q5_0_dc, &
                            ft_matvec_q4_k_dc, ft_matvec_q5_k_dc, ft_matvec_q6_k_dc, &
                            ft_matvec_q4_k_i8_dc, ft_matvec_q6_k_i8_dc, &
                            ft_matmul_f32_dc, ft_matmul_f16_dc, ft_matmul_bf16_dc, &
                            ft_matmul_q8_0_dc, ft_matmul_q4_0_dc, ft_matmul_q5_0_dc, &
                            ft_matmul_q4_k_dc, ft_matmul_q5_k_dc, ft_matmul_q6_k_dc, ft_quantize_q8_k_wide, &
                            ft_matmul_q4_k_i8_dc, ft_matmul_q6_k_i8_dc, &
                            ft_matmul_gate_up_q4_k_dc, ft_matmul_gate_up_q5_k_dc, &
                            ft_matmul_gate_up_q6_k_dc, ft_matmul_gate_up_q8_0_dc, &
                            ft_matmul_gate_up_q4_k_i8_dc, ft_matmul_gate_up_q6_k_i8_dc, &
                            ft_attention_gqa_f32_dc, ft_attention_gqa_f16kv_dc, ft_attention_gqa_q8kv_dc, &
                            ft_attention_gqa_batch_f32_dc, ft_attention_gqa_batch_f16kv_dc, &
                            ft_attention_gqa_batch_q8kv_dc, &
                            ft_repack_w_gpu_f32, ft_matvec_f32_gpu_dc
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_prefill_ref, ft_forward_token_ref, ft_prefill_features
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, &
                            ft_gen_synthetic_llama_quant_gguf, &
                            ft_gen_synthetic_qwen2_gguf
  implicit none

  call ft_f16_init_lut()
  call test_dc_f16_bits_exhaustive()
  call test_dc_matvecs_bit_identical_to_opt()
  call test_dc_fused_quant_and_batched_matmul()
  call test_projection_tiles()
  call test_dc_widened_qkv_gate_up_and_gpu_layout()
  call test_dc_head_parallel_gqa_bit_identical(16)
  call test_dc_head_parallel_gqa_bit_identical(1)
  call test_dc_head_parallel_gqa_bit_identical(31)
  call test_dc_head_parallel_gqa_bit_identical(32)
  call test_dc_head_parallel_gqa_bit_identical(33)
  call test_dc_head_parallel_gqa_bit_identical(63)
  call test_dc_head_parallel_gqa_bit_identical(64)
  call test_dc_head_parallel_gqa_bit_identical(65)
  call test_dc_head_parallel_gqa_bit_identical(128)
  call test_dc_head_parallel_gqa_bit_identical(129)
  call test_dc_end_to_end_models()
  call test_gpu_offload_purity_gate()

  print '(a)', "test_par_dc: all Wave 9, Phase 2 & Wave 20 GPU-purity do concurrent T0 checks passed"

contains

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

  subroutine assert_bits_eq(a, b, msg)
    real(real32), contiguous, intent(in) :: a(:), b(:)
    character(len=*), intent(in) :: msg
    integer :: i

    if (size(a) /= size(b)) error stop "FAIL: size mismatch in assert_bits_eq"
    do i = 1, size(a)
      if (transfer(a(i), 0_int32) /= transfer(b(i), 0_int32)) error stop msg
    end do
  end subroutine assert_bits_eq

  subroutine test_dc_matvecs_bit_identical_to_opt()
    integer, parameter :: N_IN = 512, N_OUT = 11
    real(real32) :: w(N_IN, N_OUT), x(N_IN), y_opt(N_OUT), y_dc(N_OUT)
    real(real32) :: a8_sc(N_IN / FT_QK8_0), ak_sc(N_IN / FT_QK_K)
    integer(int8) :: a8_q(N_IN), ak_q(N_IN)
    integer(int32) :: ak_bs((N_IN / FT_QK_K) * 16)
    integer(int8) :: w_f16(2 * N_IN * N_OUT), w_bf16(2 * N_IN * N_OUT)
    integer(int8) :: w_q8((N_IN / FT_QK8_0) * FT_Q8_0_BYTES * N_OUT)
    integer(int8) :: w_q4((N_IN / FT_QK4_0) * FT_Q4_0_BYTES * N_OUT)
    integer(int8) :: w_q5((N_IN / FT_QK5_0) * FT_Q5_0_BYTES * N_OUT)
    integer(int8) :: w_q4k((N_IN / FT_QK_K) * FT_Q4_K_BYTES * N_OUT)
    integer(int8) :: w_q5k((N_IN / FT_QK_K) * FT_Q5_K_BYTES * N_OUT)
    integer(int8) :: w_q6k((N_IN / FT_QK_K) * FT_Q6_K_BYTES * N_OUT)
    integer :: i, j, sb
    integer(int64) :: roff

    do j = 1, N_OUT
      do i = 1, N_IN
        w(i, j) = sin(real(i * 13 + j * 19, real32)) * 0.9_real32 - 0.05_real32
        roff = int((j - 1) * N_IN + (i - 1), int64) * 2_int64 + 1_int64
        call ft_f16_encode_bytes(w(i, j), w_f16, roff, .true.)
        call ft_bf16_encode_bytes(w(i, j), w_bf16, roff, .true.)
      end do
      roff = int(j - 1, int64) * int((N_IN / FT_QK8_0) * FT_Q8_0_BYTES, int64) + 1_int64
      call ft_quantize_q8_0_bytes_ref(w(:, j), N_IN, w_q8, roff, .true.)
      roff = int(j - 1, int64) * int((N_IN / FT_QK4_0) * FT_Q4_0_BYTES, int64) + 1_int64
      call ft_quantize_q4_0_bytes_ref(w(:, j), N_IN, w_q4, roff, .true.)
      roff = int(j - 1, int64) * int((N_IN / FT_QK5_0) * FT_Q5_0_BYTES, int64) + 1_int64
      call ft_quantize_q5_0_bytes_ref(w(:, j), N_IN, w_q5, roff, .true.)
      do sb = 0, N_IN / FT_QK_K - 1
        roff = int((j - 1) * (N_IN / FT_QK_K) + sb, int64) * int(FT_Q4_K_BYTES, int64) + 1_int64
        call ft_pack_q4_k_block_ref(w(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K, j), w_q4k, roff, .true.)
        roff = int((j - 1) * (N_IN / FT_QK_K) + sb, int64) * int(FT_Q5_K_BYTES, int64) + 1_int64
        call ft_pack_q5_k_block_ref(w(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K, j), w_q5k, roff, .true.)
        roff = int((j - 1) * (N_IN / FT_QK_K) + sb, int64) * int(FT_Q6_K_BYTES, int64) + 1_int64
        call ft_pack_q6_k_block_ref(w(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K, j), w_q6k, roff, .true.)
      end do
    end do
    do i = 1, N_IN
      x(i) = cos(real(i * 5, real32)) * 0.7_real32
    end do
    call ft_quantize_q8_0_ref(x, N_IN, a8_sc, a8_q)
    call ft_quantize_q8_k_ref(x, N_IN, ak_sc, ak_q, ak_bs)

    call ft_matvec_f32_opt(y_opt, w, x); call ft_matvec_f32_dc(y_dc, w, x)
    call assert_bits_eq(y_opt, y_dc, "FAIL: F32 dc != opt")

    call ft_matvec_f16_opt(y_opt, w_f16, N_IN, N_OUT, .true., x)
    call ft_matvec_f16_dc(y_dc, w_f16, N_IN, N_OUT, .true., x)
    call assert_bits_eq(y_opt, y_dc, "FAIL: F16 dc != opt")

    call ft_matvec_bf16_opt(y_opt, w_bf16, N_IN, N_OUT, .true., x)
    call ft_matvec_bf16_dc(y_dc, w_bf16, N_IN, N_OUT, .true., x)
    call assert_bits_eq(y_opt, y_dc, "FAIL: BF16 dc != opt")

    call ft_matvec_q8_0_opt(y_opt, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q)
    call ft_matvec_q8_0_dc(y_dc, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q8_0 dc != opt")

    call ft_matvec_q4_0_opt(y_opt, w_q4, N_IN, N_OUT, .true., a8_sc, a8_q)
    call ft_matvec_q4_0_dc(y_dc, w_q4, N_IN, N_OUT, .true., a8_sc, a8_q)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q4_0 dc != opt")

    call ft_matvec_q5_0_opt(y_opt, w_q5, N_IN, N_OUT, .true., a8_sc, a8_q)
    call ft_matvec_q5_0_dc(y_dc, w_q5, N_IN, N_OUT, .true., a8_sc, a8_q)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q5_0 dc != opt")

    call ft_matvec_q4_k_opt(y_opt, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    call ft_matvec_q4_k_dc(y_dc, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q4_K dc != opt")
    call ft_matvec_q4_k_i8_dc(y_dc, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q4_K i8 dc != opt")

    call ft_matvec_q5_k_opt(y_opt, w_q5k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    call ft_matvec_q5_k_dc(y_dc, w_q5k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q5_K dc != opt")

    call ft_matvec_q6_k_opt(y_opt, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_q)
    call ft_matvec_q6_k_dc(y_dc, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_q)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q6_K dc != opt")
    call ft_matvec_q6_k_i8_dc(y_dc, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_q)
    call assert_bits_eq(y_opt, y_dc, "FAIL: Q6_K i8 dc != opt")
  end subroutine test_dc_matvecs_bit_identical_to_opt

  subroutine test_projection_tiles()
    integer, parameter :: blocks = 9, n = blocks * FT_QK_K, rows = 11, count = 64
    integer, parameter :: widths(*) = [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64]
    ! Rows run in blocks, so take counts below, at and past whole blocks.
    integer, parameter :: row_counts(*) = [11, 1, 4, 5, 3, 8, 7]
    ! Nine superblocks and more than 56 tokens make the kernels split the tile.
    integer(int8), allocatable :: q4(:), q5(:), q6(:), a(:, :)
    integer(int16), allocatable :: wide(:, :)
    integer(int32) :: sums(16 * blocks, count), wide_sums(16 * blocks, count)
    real(real32) :: scale(blocks, count), wide_scale(blocks, count), y(rows, count), ref(rows), values(n)
    integer :: b, i, t, nb, nr, idx, order
    integer(int64) :: off4, off5, off6
    logical :: le

    allocate (q4(blocks*rows*FT_Q4_K_BYTES), q5(blocks*rows*FT_Q5_K_BYTES), q6(blocks*rows*FT_Q6_K_BYTES))
    allocate (a(n, count), wide(n, count))
    do t = 1, count
      do i = 1, n
        values(i) = real(mod(37*i+19*t, 255)-127, real32)
      end do
      if (t == 1) values = 0.0_real32
      if (t == 2) values = 1.0_real32
      call ft_quantize_q8_k_ref(values, n, scale(:,t), a(:,t), sums(:,t))
      call ft_quantize_q8_k_wide(values, n, wide_scale(:,t), wide(:,t), wide_sums(:,t))
      call assert_bits_eq(scale(:,t), wide_scale(:,t), "Q8_K wide scales mismatch")
    end do
    if (any(int(a, int32) /= int(wide, int32)) .or. any(sums /= wide_sums)) error stop "FAIL: Q8_K wide codes mismatch"
    do order = 1, 2
      le = order == 1
      do b = 0, blocks*rows-1
        off4 = 1_int64 + int(b,int64)*FT_Q4_K_BYTES
        off5 = 1_int64 + int(b,int64)*FT_Q5_K_BYTES
        off6 = 1_int64 + int(b,int64)*FT_Q6_K_BYTES
        do i = 1, FT_QK_K
          values(i) = sin(real(31*i+17*b, real32)) * real(b+1, real32)
        end do
        call ft_pack_q4_k_block_ref(values(1:FT_QK_K), q4, off4, le)
        call ft_pack_q5_k_block_ref(values(1:FT_QK_K), q5, off5, le)
        call ft_pack_q6_k_block_ref(values(1:FT_QK_K), q6, off6, le)
      end do
      ! All bits set for the largest Q4 subscales and quants. The Q6
      ! block pairs -32 codes with -128 scales. Preserve the F16 factors.
      q4(5:FT_Q4_K_BYTES) = -1_int8
      q5(5:FT_Q5_K_BYTES) = -1_int8
      q6(1:192) = 0_int8
      q6(193:208) = int(-128,int8)
      do idx = 1, size(widths)
        nb = widths(idx)
        nr = row_counts(1 + mod(idx + order, size(row_counts)))
        call ft_matmul_q4_k_dc(y(1:nr, :), q4, n, nr, le, scale, wide, sums, nb)
        do t = 1, nb
          call ft_matvec_q4_k_opt(ref(1:nr), q4, n, nr, le, scale(:,t), a(:,t), sums(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q4_K batched tile mismatch")
          call ft_matvec_q4_k_dc(ref(1:nr), q4, n, nr, le, scale(:,t), a(:,t), sums(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q4_K row mismatch")
        end do
        call ft_matmul_q4_k_i8_dc(y(1:nr, :), q4, n, nr, le, scale, wide, sums, nb)
        do t = 1, nb
          call ft_matvec_q4_k_opt(ref(1:nr), q4, n, nr, le, scale(:,t), a(:,t), sums(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q4_K i8 batched tile mismatch")
          call ft_matvec_q4_k_i8_dc(ref(1:nr), q4, n, nr, le, scale(:,t), a(:,t), sums(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q4_K i8 row mismatch")
        end do
        call ft_matmul_q5_k_dc(y(1:nr, :), q5, n, nr, le, scale, wide, sums, nb)
        do t = 1, nb
          call ft_matvec_q5_k_opt(ref(1:nr), q5, n, nr, le, scale(:,t), a(:,t), sums(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q5_K batched tile mismatch")
        end do
        call ft_matmul_q6_k_dc(y(1:nr, :), q6, n, nr, le, scale, wide, nb)
        do t = 1, nb
          call ft_matvec_q6_k_opt(ref(1:nr), q6, n, nr, le, scale(:,t), a(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q6_K batched tile mismatch")
          call ft_matvec_q6_k_dc(ref(1:nr), q6, n, nr, le, scale(:,t), a(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q6_K row mismatch")
        end do
        call ft_matmul_q6_k_i8_dc(y(1:nr, :), q6, n, nr, le, scale, wide, nb)
        do t = 1, nb
          call ft_matvec_q6_k_opt(ref(1:nr), q6, n, nr, le, scale(:,t), a(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q6_K i8 batched tile mismatch")
          call ft_matvec_q6_k_i8_dc(ref(1:nr), q6, n, nr, le, scale(:,t), a(:,t))
          call assert_bits_eq(ref(1:nr), y(1:nr,t), "Q6_K i8 row mismatch")
        end do
      end do
    end do
  end subroutine test_projection_tiles

  subroutine test_dc_fused_quant_and_batched_matmul()
    integer, parameter :: N_IN = 256, N_OUT = 9, NB = 5
    real(real32) :: w(N_IN, N_OUT), x(N_IN, NB), ym(N_OUT, NB), y1(N_OUT)
    real(real32) :: a8_sc(N_IN / FT_QK8_0, NB), ak_sc(N_IN / FT_QK_K, NB)
    integer(int8) :: a8_q(N_IN, NB), ak_q(N_IN, NB)
    integer(int32) :: ak_bs((N_IN / FT_QK_K) * 16, NB)
    integer(int8) :: w_f16(2 * N_IN * N_OUT), w_bf16(2 * N_IN * N_OUT)
    integer(int8) :: w_q8((N_IN / FT_QK8_0) * FT_Q8_0_BYTES * N_OUT)
    integer(int8) :: w_q4((N_IN / FT_QK4_0) * FT_Q4_0_BYTES * N_OUT)
    integer(int8) :: w_q5((N_IN / FT_QK5_0) * FT_Q5_0_BYTES * N_OUT)
    integer(int8) :: w_q4k((N_IN / FT_QK_K) * FT_Q4_K_BYTES * N_OUT)
    integer(int8) :: w_q5k((N_IN / FT_QK_K) * FT_Q5_K_BYTES * N_OUT)
    integer(int8) :: w_q6k((N_IN / FT_QK_K) * FT_Q6_K_BYTES * N_OUT)
    real(real32) :: q1(N_OUT), k1(N_OUT), v1(N_OUT), q2(N_OUT), k2(N_OUT), v2(N_OUT)
    real(real32) :: g1(N_OUT), u1(N_OUT), g2(N_OUT), u2(N_OUT)
    integer :: i, j, t
    integer(int64) :: roff

    do j = 1, N_OUT
      do i = 1, N_IN
        w(i, j) = sin(real(i * 11 + j * 17, real32)) * 0.8_real32 - 0.03_real32
        roff = int((j - 1) * N_IN + (i - 1), int64) * 2_int64 + 1_int64
        call ft_f16_encode_bytes(w(i, j), w_f16, roff, .true.)
        call ft_bf16_encode_bytes(w(i, j), w_bf16, roff, .true.)
      end do
      roff = int(j - 1, int64) * int((N_IN / FT_QK8_0) * FT_Q8_0_BYTES, int64) + 1_int64
      call ft_quantize_q8_0_bytes_ref(w(:, j), N_IN, w_q8, roff, .true.)
      roff = int(j - 1, int64) * int((N_IN / FT_QK4_0) * FT_Q4_0_BYTES, int64) + 1_int64
      call ft_quantize_q4_0_bytes_ref(w(:, j), N_IN, w_q4, roff, .true.)
      roff = int(j - 1, int64) * int((N_IN / FT_QK5_0) * FT_Q5_0_BYTES, int64) + 1_int64
      call ft_quantize_q5_0_bytes_ref(w(:, j), N_IN, w_q5, roff, .true.)
      roff = int(j - 1, int64) * int(FT_Q4_K_BYTES, int64) + 1_int64
      call ft_pack_q4_k_block_ref(w(:, j), w_q4k, roff, .true.)
      roff = int(j - 1, int64) * int(FT_Q5_K_BYTES, int64) + 1_int64
      call ft_pack_q5_k_block_ref(w(:, j), w_q5k, roff, .true.)
      roff = int(j - 1, int64) * int(FT_Q6_K_BYTES, int64) + 1_int64
      call ft_pack_q6_k_block_ref(w(:, j), w_q6k, roff, .true.)
    end do
    do t = 1, NB
      do i = 1, N_IN
        x(i, t) = cos(real(i * 7 + t * 23, real32)) * 0.65_real32
      end do
      call ft_quantize_q8_0_ref(x(:, t), N_IN, a8_sc(:, t), a8_q(:, t))
      call ft_quantize_q8_k_ref(x(:, t), N_IN, ak_sc(:, t), ak_q(:, t), ak_bs(:, t))
    end do

    ! Fused mixed-quant QKV (Q4_K + Q6_K + Q8_0)
    call ft_matvec_q4_k_dc(q1, w_q4k, N_IN, N_OUT, .true., ak_sc(:, 1), ak_q(:, 1), ak_bs(:, 1))
    call ft_matvec_q6_k_dc(k1, w_q6k, N_IN, N_OUT, .true., ak_sc(:, 1), ak_q(:, 1))
    call ft_matvec_q8_0_dc(v1, w_q8,  N_IN, N_OUT, .true., a8_sc(:, 1), a8_q(:, 1))
    call ft_matvec_qkv_q_dc(q2, k2, v2, w_q4k, w_q6k, w_q8, &
                            FT_QT_Q4_K, FT_QT_Q6_K, FT_QT_Q8_0, &
                            N_IN, N_OUT, N_OUT, N_OUT, .true., x(:, 1), &
                            a8_sc(:, 1), a8_q(:, 1), ak_sc(:, 1), ak_q(:, 1), ak_bs(:, 1))
    call assert_bits_eq(q1, q2, "FAIL: fused quant QKV (Q4_K) != dc")
    call assert_bits_eq(k1, k2, "FAIL: fused quant QKV (Q6_K) != dc")
    call assert_bits_eq(v1, v2, "FAIL: fused quant QKV (Q8_0) != dc")

    ! Fused mixed-quant Gate+Up (Q5_K + Q5_0)
    call ft_matvec_q5_k_dc(g1, w_q5k, N_IN, N_OUT, .true., ak_sc(:, 1), ak_q(:, 1), ak_bs(:, 1))
    call ft_matvec_q5_0_dc(u1, w_q5,  N_IN, N_OUT, .true., a8_sc(:, 1), a8_q(:, 1))
    call ft_matvec_gate_up_q_dc(g2, u2, w_q5k, w_q5, FT_QT_Q5_K, FT_QT_Q5_0, &
                                N_IN, N_OUT, .true., x(:, 1), &
                                a8_sc(:, 1), a8_q(:, 1), ak_sc(:, 1), ak_q(:, 1), ak_bs(:, 1))
    call assert_bits_eq(g1, g2, "FAIL: fused quant Gate (Q5_K) != dc")
    call assert_bits_eq(u1, u2, "FAIL: fused quant Up (Q5_0) != dc")

    ! Multi-token batched matmuls (nb=5) bit-identical to per-token dc across all 9 dtypes
    call ft_matmul_f32_dc(ym, w, x, NB)
    do t = 1, NB
      call ft_matvec_f32_dc(y1, w, x(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched F32 matmul != dc")
    end do

    call ft_matmul_f16_dc(ym, w_f16, N_IN, N_OUT, .true., x, NB)
    do t = 1, NB
      call ft_matvec_f16_dc(y1, w_f16, N_IN, N_OUT, .true., x(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched F16 matmul != dc")
    end do

    call ft_matmul_bf16_dc(ym, w_bf16, N_IN, N_OUT, .true., x, NB)
    do t = 1, NB
      call ft_matvec_bf16_dc(y1, w_bf16, N_IN, N_OUT, .true., x(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched BF16 matmul != dc")
    end do

    call ft_matmul_q8_0_dc(ym, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q, NB)
    do t = 1, NB
      call ft_matvec_q8_0_dc(y1, w_q8, N_IN, N_OUT, .true., a8_sc(:, t), a8_q(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched Q8_0 matmul != dc")
    end do

    call ft_matmul_q4_0_dc(ym, w_q4, N_IN, N_OUT, .true., a8_sc, a8_q, NB)
    do t = 1, NB
      call ft_matvec_q4_0_dc(y1, w_q4, N_IN, N_OUT, .true., a8_sc(:, t), a8_q(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched Q4_0 matmul != dc")
    end do

    call ft_matmul_q5_0_dc(ym, w_q5, N_IN, N_OUT, .true., a8_sc, a8_q, NB)
    do t = 1, NB
      call ft_matvec_q5_0_dc(y1, w_q5, N_IN, N_OUT, .true., a8_sc(:, t), a8_q(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched Q5_0 matmul != dc")
    end do

    call ft_matmul_q4_k_dc(ym, w_q4k, N_IN, N_OUT, .true., ak_sc, int(ak_q, int16), ak_bs, NB)
    do t = 1, NB
      call ft_matvec_q4_k_dc(y1, w_q4k, N_IN, N_OUT, .true., ak_sc(:, t), ak_q(:, t), ak_bs(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched Q4_K matmul != dc")
    end do

    call ft_matmul_q5_k_dc(ym, w_q5k, N_IN, N_OUT, .true., ak_sc, int(ak_q, int16), ak_bs, NB)
    do t = 1, NB
      call ft_matvec_q5_k_dc(y1, w_q5k, N_IN, N_OUT, .true., ak_sc(:, t), ak_q(:, t), ak_bs(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched Q5_K matmul != dc")
    end do

    call ft_matmul_q6_k_dc(ym, w_q6k, N_IN, N_OUT, .true., ak_sc, int(ak_q, int16), NB)
    do t = 1, NB
      call ft_matvec_q6_k_dc(y1, w_q6k, N_IN, N_OUT, .true., ak_sc(:, t), ak_q(:, t))
      call assert_bits_eq(y1, ym(:, t), "FAIL: batched Q6_K matmul != dc")
    end do

    ! Fused batched Gate+Up (Q4_K, Q5_K, Q6_K, Q8_0) bit-identical to separate batched calls
    block
      real(real32) :: yg(N_OUT, NB), yu(N_OUT, NB), rg(N_OUT, NB), ru(N_OUT, NB)
      integer(int16) :: ak_wide(N_IN, NB)
      ak_wide = int(ak_q, int16)

      call ft_matmul_q4_k_dc(rg, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_wide, ak_bs, NB)
      call ft_matmul_gate_up_q4_k_dc(yg, yu, w_q4k, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_wide, ak_bs, NB)
      do t = 1, NB
        call assert_bits_eq(rg(:, t), yg(:, t), "FAIL: fused batched Q4_K gate != dc")
        call assert_bits_eq(rg(:, t), yu(:, t), "FAIL: fused batched Q4_K up != dc")
      end do
      call ft_matmul_gate_up_q4_k_i8_dc(yg, yu, w_q4k, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_wide, ak_bs, NB)
      do t = 1, NB
        call assert_bits_eq(rg(:, t), yg(:, t), "FAIL: fused batched Q4_K i8 gate != dc")
        call assert_bits_eq(rg(:, t), yu(:, t), "FAIL: fused batched Q4_K i8 up != dc")
      end do

      call ft_matmul_q5_k_dc(rg, w_q5k, N_IN, N_OUT, .true., ak_sc, ak_wide, ak_bs, NB)
      call ft_matmul_gate_up_q5_k_dc(yg, yu, w_q5k, w_q5k, N_IN, N_OUT, .true., ak_sc, ak_wide, ak_bs, NB)
      do t = 1, NB
        call assert_bits_eq(rg(:, t), yg(:, t), "FAIL: fused batched Q5_K gate != dc")
        call assert_bits_eq(rg(:, t), yu(:, t), "FAIL: fused batched Q5_K up != dc")
      end do

      call ft_matmul_q6_k_dc(rg, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_wide, NB)
      call ft_matmul_gate_up_q6_k_dc(yg, yu, w_q6k, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_wide, NB)
      do t = 1, NB
        call assert_bits_eq(rg(:, t), yg(:, t), "FAIL: fused batched Q6_K gate != dc")
        call assert_bits_eq(rg(:, t), yu(:, t), "FAIL: fused batched Q6_K up != dc")
      end do
      call ft_matmul_gate_up_q6_k_i8_dc(yg, yu, w_q6k, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_wide, NB)
      do t = 1, NB
        call assert_bits_eq(rg(:, t), yg(:, t), "FAIL: fused batched Q6_K i8 gate != dc")
        call assert_bits_eq(rg(:, t), yu(:, t), "FAIL: fused batched Q6_K i8 up != dc")
      end do

      call ft_matmul_q8_0_dc(rg, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q, NB)
      call ft_matmul_q8_0_dc(ru, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q, NB)
      call ft_matmul_gate_up_q8_0_dc(yg, yu, w_q8, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q, NB)
      do t = 1, NB
        call assert_bits_eq(rg(:, t), yg(:, t), "FAIL: fused batched Q8_0 gate != dc")
        call assert_bits_eq(ru(:, t), yu(:, t), "FAIL: fused batched Q8_0 up != dc")
      end do
    end block
  end subroutine test_dc_fused_quant_and_batched_matmul

  subroutine test_dc_widened_qkv_gate_up_and_gpu_layout()
    integer, parameter :: N_IN = 75, NQ = 32, NK = 16, NFF = 48
    real(real32) :: x(N_IN), wq(N_IN, NQ), wk(N_IN, NK), wv(N_IN, NK)
    real(real32) :: wgate(N_IN, NFF), wup(N_IN, NFF), w_gpu(NQ, N_IN)
    real(real32) :: q1(NQ), k1(NK), v1(NK), q2(NQ), k2(NK), v2(NK), q_gpu(NQ)
    real(real32) :: g1(NFF), u1(NFF), g2(NFF), u2(NFF)
    integer :: i, j

    do i = 1, N_IN
      x(i) = sin(real(i * 3, real32))
      do j = 1, NQ
        wq(i, j) = cos(real(i * 5 + j, real32))
      end do
      do j = 1, NK
        wk(i, j) = sin(real(i * 7 + j, real32))
        wv(i, j) = cos(real(i * 11 + j, real32))
      end do
      do j = 1, NFF
        wgate(i, j) = sin(real(i * 13 + j, real32))
        wup(i, j)   = cos(real(i * 17 + j, real32))
      end do
    end do

    call ft_matvec_f32_opt(q1, wq, x)
    call ft_matvec_f32_opt(k1, wk, x)
    call ft_matvec_f32_opt(v1, wv, x)
    call ft_matvec_qkv_f32_dc(q2, k2, v2, wq, wk, wv, x)
    call assert_bits_eq(q1, q2, "FAIL: fused QKV Q != opt")
    call assert_bits_eq(k1, k2, "FAIL: fused QKV K != opt")
    call assert_bits_eq(v1, v2, "FAIL: fused QKV V != opt")

    call ft_matvec_f32_opt(g1, wgate, x)
    call ft_matvec_f32_opt(u1, wup, x)
    call ft_matvec_gate_up_f32_dc(g2, u2, wgate, wup, x)
    call assert_bits_eq(g1, g2, "FAIL: fused Gate != opt")
    call assert_bits_eq(u1, u2, "FAIL: fused Up != opt")

    call ft_repack_w_gpu_f32(wq, w_gpu)
    call ft_matvec_f32_gpu_dc(q_gpu, w_gpu, x)
    call assert_bits_eq(q1, q_gpu, "FAIL: GPU-coalesced W_gpu matvec != CPU opt")
  end subroutine test_dc_widened_qkv_gate_up_and_gpu_layout

  subroutine test_dc_head_parallel_gqa_bit_identical(dh)
    integer, intent(in) :: dh
    integer, parameter :: NH = 8, NKV = 4, NCTX = 16, NPOS = 11
    real(real32) :: q(NH * DH), k_lay(DH, NKV, NCTX), v_lay(DH, NKV, NCTX)
    real(real32) :: out_ref(NH * DH), out_dc(NH * DH)
    real(real32) :: sc1(NCTX), pr1(NCTX), sc2(NCTX, NH), pr2(NCTX, NH)
    integer(int16) :: k_f16(DH, NKV, NCTX), v_f16(DH, NKV, NCTX)
    integer :: i, h, t
    integer(int32) :: bits16

    do i = 1, NH * DH
      q(i) = sin(real(i * 7, real32)) * 0.6_real32
    end do
    do t = 1, NPOS
      do h = 1, NKV
        do i = 1, DH
          k_lay(i, h, t) = cos(real(i * 3 + h * 11 + t * 5, real32)) * 0.5_real32
          v_lay(i, h, t) = sin(real(i * 5 + h * 13 + t * 7, real32)) * 0.5_real32
          bits16 = ft_f32_to_f16_bits(k_lay(i, h, t))
          if (bits16 >= 32768_int32) bits16 = bits16 - 65536_int32
          k_f16(i, h, t) = int(bits16, int16)
          bits16 = ft_f32_to_f16_bits(v_lay(i, h, t))
          if (bits16 >= 32768_int32) bits16 = bits16 - 65536_int32
          v_f16(i, h, t) = int(bits16, int16)
        end do
      end do
    end do

    call ft_attention_gqa_f32_ref(out_ref, q, k_lay, v_lay, NPOS, NH, NKV, DH, sc1, pr1)
    call ft_attention_gqa_f32_dc(out_dc, q, k_lay, v_lay, NPOS, NH, NKV, DH, sc2, pr2)
    call assert_bits_eq(out_ref, out_dc, "FAIL: head-parallel GQA dc != ref")

    call ft_attention_gqa_f16kv_ref(out_ref, q, k_f16, v_f16, NPOS, NH, NKV, DH, sc1, pr1)
    call ft_attention_gqa_f16kv_dc(out_dc, q, k_f16, v_f16, NPOS, NH, NKV, DH, sc2, pr2)
    call assert_bits_eq(out_ref, out_dc, "FAIL: head-parallel F16 KV GQA dc != ref")

    ! Wave 22: verify batched causal GQA prefill (F32, F16KV, Q8KV) with and without SWA
    block
      integer, parameter :: NB_T = 5, POS0 = 7
      real(real32) :: q_blk(NH * DH, NB_T), out_blk(NH * DH, NB_T), work_3d(NCTX, NH, NB_T)
      integer(int8) :: k_q8(DH, NKV, NCTX), v_q8(DH, NKV, NCTX)
      integer(int16) :: k_sc((dh+31)/32, NKV, NCTX), v_sc((dh+31)/32, NKV, NCTX)
      integer :: tb, np, swa, ws0

      do tb = 1, NB_T
        do i = 1, NH * DH
          q_blk(i, tb) = sin(real(i * 7 + tb * 19, real32)) * 0.6_real32
        end do
      end do
      do t = 1, NPOS
        do h = 1, NKV
          bits16 = ft_f32_to_f16_bits(0.01_real32)
          k_sc(:, h, t) = int(bits16, int16)
          do i = 1, size(v_sc,1)
            ! Distinct scales catch accidental reuse across Q8 block boundaries.
            v_sc(i, h, t) = int(ft_f32_to_f16_bits(0.01_real32 * real(i,real32)), int16)
          end do
          do i = 1, DH
            k_q8(i, h, t) = int(max(-127, min(127, nint(k_lay(i, h, t) * 100.0_real32))), int8)
            v_q8(i, h, t) = int(max(-127, min(127, nint(v_lay(i, h, t) * 100.0_real32))), int8)
          end do
        end do
      end do

      do swa = 0, 5, 5
        call ft_attention_gqa_batch_f32_dc(out_blk, q_blk, k_lay, v_lay, POS0, NB_T, &
                                           NH, NKV, DH, work_3d, swa)
        do tb = 1, NB_T
          np = POS0 + tb - 1
          ws0 = 1
          if (swa > 0) ws0 = max(1, np - swa + 1)
          call ft_attention_gqa_f32_ref(out_ref, q_blk(:, tb), k_lay, v_lay, &
                                        np, NH, NKV, DH, sc1, pr1, ws0)
          call assert_bits_eq(out_ref, out_blk(:, tb), "FAIL: batch F32 GQA dc != ref")
        end do

        call ft_attention_gqa_batch_f16kv_dc(out_blk, q_blk, k_f16, v_f16, POS0, NB_T, &
                                             NH, NKV, DH, work_3d, swa)
        do tb = 1, NB_T
          np = POS0 + tb - 1
          ws0 = 1
          if (swa > 0) ws0 = max(1, np - swa + 1)
          call ft_attention_gqa_f16kv_ref(out_ref, q_blk(:, tb), k_f16, v_f16, &
                                          np, NH, NKV, DH, sc1, pr1, ws0)
          call assert_bits_eq(out_ref, out_blk(:, tb), "FAIL: batch F16KV GQA dc != ref")
        end do

        call ft_attention_gqa_batch_q8kv_dc(out_blk, q_blk, k_q8, k_sc, v_q8, v_sc, &
                                            POS0, NB_T, NH, NKV, DH, work_3d, swa)
        do tb = 1, NB_T
          np = POS0 + tb - 1
          ws0 = 1
          if (swa > 0) ws0 = max(1, np - swa + 1)
          call ft_attention_gqa_q8kv_ref(out_ref, q_blk(:, tb), k_q8, k_sc, v_q8, v_sc, &
                                         np, NH, NKV, DH, sc1, pr1, ws0)
          call assert_bits_eq(out_ref, out_blk(:, tb), "FAIL: batch Q8KV GQA dc != ref")
          call ft_attention_gqa_q8kv_dc(out_dc, q_blk(:, tb), k_q8, k_sc, v_q8, v_sc, &
                                        np, NH, NKV, DH, sc2, pr2, ws0)
          call assert_bits_eq(out_ref, out_dc, "FAIL: single Q8KV GQA dc != ref")
        end do
      end do
    end block
  end subroutine test_dc_head_parallel_gqa_bit_identical

  subroutine test_dc_end_to_end_models()
    character(len=*), parameter :: P_LL = "ft_tmp_w9_llama.gguf"
    character(len=*), parameter :: P_QW = "ft_tmp_w9_qwen2.gguf"
    character(len=*), parameter :: P_QK = "ft_tmp_w9_q4km.gguf"
    type(ft_status_t) :: st

    call ft_gen_synthetic_llama_f32_gguf(P_LL, 2, 64, 8, 4, 128, 16, .true., .false., st)
    call ft_gen_synthetic_qwen2_gguf(P_QW, 2, 64, 8, 4, 128, 16, .true., st)
    call ft_gen_synthetic_llama_quant_gguf(P_QK, 1, 256, 8, 4, 256, 16, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)

    call check_par_eq_opt(P_LL, "Llama F32")
    call check_par_eq_opt(P_QW, "Qwen2 F32")
    call check_par_eq_opt(P_QK, "Q4_K_M")

    call remove_if_exists(P_LL); call remove_if_exists(P_QW); call remove_if_exists(P_QK)
  end subroutine test_dc_end_to_end_models

  subroutine check_par_eq_opt(path, label)
    character(len=*), intent(in) :: path, label
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    real(real32), allocatable :: l_opt(:), l_seq(:), feature(:)
    integer(int32) :: prompt(11)
    integer :: i

    call ft_model_load(path, m, st); if (.not. ft_is_ok(st)) error stop "FAIL: load par model"
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st)
    call ft_workspace_init(ws, m%hp, st)
    prompt = [1_int32, 10_int32, 20_int32, 30_int32, 5_int32, 12_int32, &
              17_int32, 24_int32, 3_int32, 9_int32, 15_int32]

    call ft_prefill_ref(m, kv, ws, prompt, st, use_opt=.true., use_par=.false.)
    if (.not. ft_is_ok(st)) error stop "FAIL: opt prefill"
    allocate (l_opt(m%hp%n_vocab))
    l_opt = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(m, kv, ws, prompt, st, use_opt=.false., use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: par prefill"
    call assert_bits_eq(l_opt, ws%logits, "FAIL: end-to-end par != opt for " // label)

    do i=1,11
      call ft_kv_cache_reset(kv)
      call ft_prefill_ref(m,kv,ws,prompt,st,use_par=.true.,tile_size=i)
      if (.not. ft_is_ok(st)) error stop "valid tile refused"
      call assert_bits_eq(l_opt,ws%logits,"tile mismatch: "//label)
    end do
    call ft_prefill_ref(m,kv,ws,prompt,st,use_par=.true.,tile_size=0)
    if (ft_is_ok(st)) error stop "zero tile accepted"
    call ft_prefill_ref(m,kv,ws,prompt,st,use_par=.true.,tile_size=65)
    if (ft_is_ok(st)) error stop "oversize tile accepted"

    ! Verify batched prefill against sequential token-by-token par
    call ft_kv_cache_reset(kv)
    do i = 1, size(prompt)
      call ft_forward_token_ref(m, kv, ws, prompt(i), i - 1, st, use_par=.true., &
                                compute_logits=(i == size(prompt)))
      if (.not. ft_is_ok(st)) error stop "FAIL: seq par forward"
    end do
    allocate (l_seq(m%hp%n_vocab))
    l_seq = ws%logits
    call assert_bits_eq(l_opt, l_seq, "FAIL: batched prefill != sequential forward for " // label)

    allocate(feature(m%hp%n_embd))
    feature=ws%xb
    call ft_kv_cache_reset(kv)
    call ft_prefill_features(m,kv,ws,prompt,st,use_par=.true.,start_pos0=1)
    if (ft_is_ok(st)) error stop "accepted missing prefix"
    call ft_prefill_features(m,kv,ws,prompt(:0),st)
    if (ft_is_ok(st)) error stop "accepted empty features"
    call ft_prefill_features(m,kv,ws,[-1_int32],st)
    if (ft_is_ok(st)) error stop "accepted bad token"
    call ft_prefill_features(m,kv,ws,prompt,st,use_par=.true.)
    if (.not.ft_is_ok(st).or.kv%n_used/=size(prompt)) error stop "feature batch"
    call assert_bits_eq(feature,ws%xb,"batch features "//label)
    if (any(abs(ws%logits)>0)) error stop "stale vocabulary scores"
    call ft_prefill_features(m,kv,ws,prompt(:4),st,use_opt=.true.)
    if (.not.ft_is_ok(st).or.kv%n_used/=4) error stop "feature rewind"
    call ft_prefill_features(m,kv,ws,prompt(5:10),st,use_par=.true.,start_pos0=4)
    if (.not.ft_is_ok(st).or.kv%n_used/=10) error stop "feature extend"
    call ft_prefill_features(m,kv,ws,prompt(11:),st,use_par=.true.,start_pos0=10)
    if (.not.ft_is_ok(st)) error stop "single cached feature"
    call assert_bits_eq(feature,ws%xb,"cached features "//label)
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(m,kv,ws,prompt,st)
    if (.not.ft_is_ok(st)) error stop "feature reference"
    feature=ws%xb
    call ft_kv_cache_reset(kv)
    call ft_prefill_features(m,kv,ws,prompt,st)
    if (.not.ft_is_ok(st)) error stop "scalar features"
    call assert_bits_eq(feature,ws%xb,"scalar features "//label)
    deallocate (l_opt, l_seq, feature)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
  end subroutine check_par_eq_opt

  !> Wave 20: verify all 65,536 binary16 patterns match ft_f16_bits_to_f32 bit-for-bit
  !> and verify scalar-register ft_matvec_f32_gpu_dc across all tail remainders 0..7.
  subroutine test_dc_f16_bits_exhaustive()
    integer(int32) :: h, b_ref, b_dc
    integer :: n_in, i, j
    real(real32), allocatable :: w(:, :), wg(:, :), x(:), y_ref(:), y_gpu(:)

    do h = 0_int32, 65535_int32
      b_ref = transfer(ft_f16_bits_to_f32(h), 0_int32)
      b_dc  = transfer(ft_f16_bits_to_f32_dc(h), 0_int32)
      if (b_ref /= b_dc) error stop "FAIL: ft_f16_bits_to_f32_dc bit mismatch vs ft_f16_bits_to_f32"
    end do

    do n_in = 8, 15
      allocate (w(n_in, 7), wg(7, n_in), x(n_in), y_ref(7), y_gpu(7))
      do j = 1, 7
        do i = 1, n_in
          w(i, j) = sin(real(i * 11 + j * 13, real32)) * 0.5_real32
        end do
      end do
      do i = 1, n_in
        x(i) = cos(real(i * 7, real32)) * 0.75_real32
      end do
      call ft_repack_w_gpu_f32(w, wg)
      call ft_matvec_f32_dc(y_ref, w, x)
      call ft_matvec_f32_gpu_dc(y_gpu, wg, x)
      call assert_bits_eq(y_ref, y_gpu, "FAIL: ft_matvec_f32_gpu_dc tail mismatch")
      deallocate (w, wg, x, y_ref, y_gpu)
    end do

    ! Wave 22: non-multiple-of-8 F32 batched matmul tail regression (e.g. stories260K d_ff=172)
    block
      integer, parameter :: NIN_T = 172, NOUT_T = 11, NB_T = 5
      real(real32) :: wt(NIN_T, NOUT_T), xt(NIN_T, NB_T), yt_dc(NOUT_T, NB_T), yt_ref(NOUT_T)
      integer :: tb

      do j = 1, NOUT_T
        do i = 1, NIN_T
          wt(i, j) = cos(real(i * 5 + j * 17, real32)) * 0.4_real32
        end do
      end do
      do tb = 1, NB_T
        do i = 1, NIN_T
          xt(i, tb) = sin(real(i * 3 + tb * 13, real32)) * 0.6_real32
        end do
      end do
      call ft_matmul_f32_dc(yt_dc, wt, xt, NB_T)
      do tb = 1, NB_T
        call ft_matvec_f32_opt(yt_ref, wt, xt(:, tb))
        call assert_bits_eq(yt_ref, yt_dc(:, tb), "FAIL: ft_matmul_f32_dc non-mult-8 tail mismatch")
      end do
    end block
  end subroutine test_dc_f16_bits_exhaustive

  !> Wave 20/22 static regression gate (Issues #13, #14, #15):
  !> verifies that every do concurrent construct in ft_kernels_par.f90,
  !> ft_deltanet.f90, and ft_math_portable.f90 has default(none), zero cross-module
  !> calls, zero ieee_arithmetic global constants, and zero int(..., int8) narrowing.
  subroutine test_gpu_offload_purity_gate()
    call check_dc_purity_file("src/kernels/ft_kernels_par.f90", 36)
    call check_dc_purity_file("src/kernels/ft_deltanet.f90", 1)
    call check_dc_purity_file("src/core/ft_math_portable.f90", 2)
  end subroutine test_gpu_offload_purity_gate

  subroutine check_dc_purity_file(path, min_dc_loops)
    character(len=*), intent(in) :: path
    integer, intent(in) :: min_dc_loops
    integer :: u, ios, dc_depth, inner_depth, n_dc, k, cpos
    logical :: in_helper
    character(len=512) :: raw, low, code

    open (newunit=u, file=path, status="old", action="read", iostat=ios)
    if (ios /= 0) error stop "FAIL: cannot open file for GPU purity gate: " // path

    dc_depth = 0
    inner_depth = 0
    n_dc = 0
    in_helper = .false.
    do
      read (u, '(a)', iostat=ios) raw
      if (ios /= 0) exit
      low = raw
      do k = 1, len_trim(low)
        if (iachar(low(k:k)) >= iachar('A') .and. iachar(low(k:k)) <= iachar('Z')) then
          low(k:k) = achar(iachar(low(k:k)) + 32)
        end if
      end do
      cpos = index(low, '!')
      if (cpos > 0) then
        code = adjustl(low(1:cpos - 1))
      else
        code = adjustl(low)
      end if
      if (len_trim(code) == 0) cycle

      if (index(code, "function row_dot_quant_any(") > 0 .or. &
          index(code, "function ft_exp_portable(") > 0 .or. &
          index(code, "function q4_k_dot_i8(") > 0 .or. &
          index(code, "function q4_k_block_sum_i8(") > 0 .or. &
          index(code, "function q6_k_block_sum_i8(") > 0 .or. &
          index(code, "subroutine q4_k_unpack_i8(") > 0 .or. &
          index(code, "subroutine q6_k_unpack_i8(") > 0 .or. &
          index(code, "subroutine tile_dots_i8_32_4(") > 0 .or. &
          index(code, "subroutine tile_dots_i8_16_4(") > 0 .or. &
          index(code, "subroutine matmul_q4_k_tile_i8(") > 0 .or. &
          index(code, "subroutine matmul_q6_k_tile_i8(") > 0) in_helper = .true.
      if (index(code, "end function row_dot_quant_any") > 0 .or. &
          index(code, "end function ft_exp_portable") > 0 .or. &
          index(code, "end function q4_k_dot_i8") > 0 .or. &
          index(code, "end function q4_k_block_sum_i8") > 0 .or. &
          index(code, "end function q6_k_block_sum_i8") > 0 .or. &
          index(code, "end subroutine q4_k_unpack_i8") > 0 .or. &
          index(code, "end subroutine q6_k_unpack_i8") > 0 .or. &
          index(code, "end subroutine tile_dots_i8_32_4") > 0 .or. &
          index(code, "end subroutine tile_dots_i8_16_4") > 0 .or. &
          index(code, "end subroutine matmul_q4_k_tile_i8") > 0 .or. &
          index(code, "end subroutine matmul_q6_k_tile_i8") > 0) in_helper = .false.

      if (index(code, "do concurrent") == 1) then
        if (index(code, "default(none)") == 0) then
          close (u)
          error stop "FAIL: do concurrent missing default(none) in " // path
        end if
        dc_depth = dc_depth + 1
        n_dc = n_dc + 1
        cycle
      end if

      if (dc_depth > 0) then
        if (index(code, "end do") == 1 .or. index(code, "enddo") == 1) then
          if (inner_depth > 0) then
            inner_depth = inner_depth - 1
          else
            dc_depth = dc_depth - 1
          end if
          cycle
        else if (index(code, "do ") == 1 .or. trim(code) == "do") then
          inner_depth = inner_depth + 1
        end if
      end if

      if (dc_depth > 0 .or. in_helper) then
        ! nvfortran turns both conversions into host runtime calls (S-1058).
        if (index(code, ", int8)") > 0 .or. index(code, ",int8)") > 0 .or. &
            index(code, ", int16)") > 0 .or. index(code, ",int16)") > 0) then
          close (u)
          error stop "FAIL: int8 or int16 conversion inside do concurrent in " // path
        end if
        if (index(code, "ft_f16_decode_bytes(") > 0 .or. &
            index(code, "ft_bf16_decode_bytes(") > 0 .or. &
            index(code, "ft_f16_bits_to_f32_fast(") > 0 .or. &
            index(code, "ft_decode_u32(") > 0 .or. &
            index(code, "ft_v_expf_sse2_ref(") > 0 .or. &
            index(code, "ieee_is_finite(") > 0 .or. &
            index(code, "ieee_is_nan(") > 0 .or. &
            index(code, "ieee_positive_inf") > 0 .or. &
            index(code, "ieee_value(") > 0 .or. &
            index(code, "ieee_rint(") > 0) then
          close (u)
          error stop "FAIL: cross-module or host-runtime call inside do concurrent in " // path
        end if
      end if
    end do
    close (u)

    if (n_dc < min_dc_loops) then
      error stop "FAIL: unexpected do concurrent loop count in GPU purity gate: " // path
    end if
  end subroutine check_dc_purity_file

end program test_par_dc
