!> Wave 8 offline tests:
!>   1. Analytical T2 dot-product theorem gate for all optimized matvec kernels
!>      (F32, batched prefill F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K).
!>   2. End-to-end T3 verification (ref vs opt) on F32 Llama, Qwen2, and Q4_K_M.
!>   3. Exact K18 parameter/FLOP/byte accounting, mean-of-rates + (n-1) stdev,
!>      hand-written Fortran STREAM probe, and mandatory parity-status table gate.
program test_opt_bench
  use, intrinsic :: iso_fortran_env, only: output_unit
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_INVALID_ARG
  use ft_f16, only: ft_f16_encode_bytes, ft_bf16_encode_bytes, &
                    ft_f16_decode_bytes, ft_bf16_decode_bytes
  use ft_gguf, only: GGML_TYPE_Q4_K, GGML_TYPE_Q6_K
  use ft_kernels_ref, only: ft_matvec_f32_ref, ft_argmax_f32_ref
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES, &
                          ft_quantize_q8_0_ref, ft_quantize_q8_0_bytes_ref, &
                          ft_quantize_q4_0_bytes_ref, ft_quantize_q5_0_bytes_ref, &
                          ft_matvec_f16_ref, ft_matvec_bf16_ref, &
                          ft_matvec_q8_0_ref, ft_matvec_q4_0_ref, ft_matvec_q5_0_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_quantize_q8_k_ref, &
                            ft_pack_q4_k_block_ref, ft_pack_q5_k_block_ref, &
                            ft_pack_q6_k_block_ref, &
                            ft_matvec_q4_k_ref, ft_matvec_q5_k_ref, ft_matvec_q6_k_ref
  use ft_kernels_opt, only: ft_opt_f32_m_omega, ft_opt_q_m_omega, &
                            ft_matvec_f32_opt, ft_matmul_f32_opt, &
                            ft_matvec_f16_opt, ft_matvec_bf16_opt, &
                            ft_matvec_q8_0_opt, ft_matvec_q4_0_opt, ft_matvec_q5_0_opt, &
                            ft_matvec_q4_k_opt, ft_matvec_q5_k_opt, ft_matvec_q6_k_opt
  use ft_kv_cache, only: FT_KV_F32, FT_KV_F16, ft_kv_cache_t, &
                         ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_prefill_ref
  use ft_parity, only: ft_t2_matvec_bound
  use ft_bench, only: ft_model_accounting_t, ft_stream_result_t, &
                      ft_bench_stats_t, ft_bench_row_t, ft_dist_drift_t, &
                      ft_model_account, ft_flops_per_token, ft_bytes_per_token, &
                      ft_stream_probe, ft_bench_compute_stats, ft_bench_print_table, &
                      ft_compute_logit_drift
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, &
                            ft_gen_synthetic_llama_quant_gguf, &
                            ft_gen_synthetic_qwen2_gguf
  implicit none

  call test_t2_f32_f16_bf16_and_batched()
  call test_t2_quantized_and_kquants()
  call test_end_to_end_t3_ref_vs_opt()
  call test_k18_accounting_stats_stream_and_gate()

  print '(a)', "test_opt_bench: all Wave 8 T2/T3 optimized kernel and K18 bench checks passed"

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

  !> Verify T2 analytical bound on F32 matvec, batched prefill matmul (non-multiples of 4 & 8),
  !> F16 matvec, and BF16 matvec.
  subroutine test_t2_f32_f16_bf16_and_batched()
    integer, parameter :: N_IN = 263, N_OUT = 19, N_TOK = 7
    real(real32) :: w(N_IN, N_OUT), x(N_IN), x_mat(N_IN, N_TOK)
    real(real32) :: y_ref(N_OUT), y_opt(N_OUT), ym_opt(N_OUT, N_TOK)
    integer(int8) :: w_f16(2 * N_IN * N_OUT), w_bf16(2 * N_IN * N_OUT)
    real(real64) :: s_abs, bound, err, max_ratio_f32
    integer :: i, j, t, m_w
    integer(int64) :: off

    do j = 1, N_OUT
      do i = 1, N_IN
        w(i, j) = sin(real(i * 11 + j * 17, real32)) * 0.8_real32
        off = int((j - 1) * N_IN + (i - 1), int64) * 2_int64 + 1_int64
        call ft_f16_encode_bytes(w(i, j), w_f16, off, .true.)
        call ft_bf16_encode_bytes(w(i, j), w_bf16, off, .true.)
      end do
    end do
    do i = 1, N_IN
      x(i) = cos(real(i * 5, real32)) * 0.7_real32
      do t = 1, N_TOK
        x_mat(i, t) = cos(real(i * 5 + t * 13, real32)) * 0.7_real32
      end do
    end do

    m_w = ft_opt_f32_m_omega(N_IN)

    ! 1. F32 matvec T2 gate
    call ft_matvec_f32_ref(y_ref, w, x)
    call ft_matvec_f32_opt(y_opt, w, x)
    max_ratio_f32 = 0.0_real64
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        s_abs = s_abs + abs(real(w(i, j), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(N_IN, m_w, s_abs)
      err = abs(real(y_opt(j), real64) - real(y_ref(j), real64))
      if (err > bound) error stop "FAIL: F32 opt violated T2 theorem"
      if (bound > 0.0_real64) max_ratio_f32 = max(max_ratio_f32, err / bound)
    end do

    ! 2. Batched prefill F32 matmul must be BIT-IDENTICAL to ft_matvec_f32_opt per column!
    call ft_matmul_f32_opt(ym_opt, w, x_mat)
    do t = 1, N_TOK
      call ft_matvec_f32_opt(y_opt, w, x_mat(:, t))
      do j = 1, N_OUT
        if (transfer(ym_opt(j, t), 0_int32) /= transfer(y_opt(j), 0_int32)) then
          error stop "FAIL: batched ft_matmul_f32_opt != ft_matvec_f32_opt"
        end if
      end do
    end do

    ! 3. F16 matvec T2 gate
    call ft_matvec_f16_ref(y_ref, w_f16, N_IN, N_OUT, .true., x)
    call ft_matvec_f16_opt(y_opt, w_f16, N_IN, N_OUT, .true., x)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        off = int((j - 1) * N_IN + (i - 1), int64) * 2_int64 + 1_int64
        s_abs = s_abs + abs(real(ft_f16_decode_bytes(w_f16, off, .true.), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(N_IN, m_w, s_abs)
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: F16 opt violated T2 theorem"
      end if
    end do

    ! 4. BF16 matvec T2 gate
    call ft_matvec_bf16_ref(y_ref, w_bf16, N_IN, N_OUT, .true., x)
    call ft_matvec_bf16_opt(y_opt, w_bf16, N_IN, N_OUT, .true., x)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        off = int((j - 1) * N_IN + (i - 1), int64) * 2_int64 + 1_int64
        s_abs = s_abs + abs(real(ft_bf16_decode_bytes(w_bf16, off, .true.), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(N_IN, m_w, s_abs)
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: BF16 opt violated T2 theorem"
      end if
    end do

    print '(a,es10.3)', "Wave 8 F32 opt max(|err|/T2_bound) = ", max_ratio_f32
  end subroutine test_t2_f32_f16_bf16_and_batched

  !> Verify T2 block bound for Q8_0, Q4_0, Q4_K, Q5_K, and Q6_K optimized matvecs.
  subroutine test_t2_quantized_and_kquants()
    integer, parameter :: N_IN = 512, N_OUT = 9
    real(real32) :: w(N_IN, N_OUT), x(N_IN), y_ref(N_OUT), y_opt(N_OUT)
    real(real32) :: a8_sc(N_IN / FT_QK8_0), ak_sc(N_IN / FT_QK_K)
    integer(int8) :: a8_q(N_IN), ak_q(N_IN)
    integer(int32) :: ak_bs((N_IN / FT_QK_K) * 16)
    integer(int8) :: w_q8((N_IN / FT_QK8_0) * FT_Q8_0_BYTES * N_OUT)
    integer(int8) :: w_q4((N_IN / FT_QK4_0) * FT_Q4_0_BYTES * N_OUT)
    integer(int8) :: w_q5((N_IN / FT_QK5_0) * FT_Q5_0_BYTES * N_OUT)
    integer(int8) :: w_q4k((N_IN / FT_QK_K) * FT_Q4_K_BYTES * N_OUT)
    integer(int8) :: w_q5k((N_IN / FT_QK_K) * FT_Q5_K_BYTES * N_OUT)
    integer(int8) :: w_q6k((N_IN / FT_QK_K) * FT_Q6_K_BYTES * N_OUT)
    real(real64) :: s_abs, bound, max_q_err
    integer :: i, j, sb, nb32, nbk
    integer(int64) :: roff

    do j = 1, N_OUT
      do i = 1, N_IN
        w(i, j) = sin(real(i * 7 + j * 29, real32)) * 1.1_real32 - 0.1_real32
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
      x(i) = cos(real(i * 3, real32)) * 0.9_real32
    end do

    call ft_quantize_q8_0_ref(x, N_IN, a8_sc, a8_q)
    call ft_quantize_q8_k_ref(x, N_IN, ak_sc, ak_q, ak_bs)
    nb32 = N_IN / FT_QK8_0
    nbk  = N_IN / FT_QK_K
    max_q_err = 0.0_real64

    ! Q8_0
    call ft_matvec_q8_0_ref(y_ref, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q)
    call ft_matvec_q8_0_opt(y_opt, w_q8, N_IN, N_OUT, .true., a8_sc, a8_q)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        s_abs = s_abs + abs(real(w(i, j), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(nb32, ft_opt_q_m_omega(nb32), s_abs * 1.1_real64)
      max_q_err = max(max_q_err, abs(real(y_opt(j), real64) - real(y_ref(j), real64)))
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: Q8_0 opt violated T2 block bound"
      end if
    end do

    ! Q4_0
    call ft_matvec_q4_0_ref(y_ref, w_q4, N_IN, N_OUT, .true., a8_sc, a8_q)
    call ft_matvec_q4_0_opt(y_opt, w_q4, N_IN, N_OUT, .true., a8_sc, a8_q)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        s_abs = s_abs + abs(real(w(i, j), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(nb32, ft_opt_q_m_omega(nb32), s_abs * 1.2_real64)
      max_q_err = max(max_q_err, abs(real(y_opt(j), real64) - real(y_ref(j), real64)))
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: Q4_0 opt violated T2 block bound"
      end if
    end do

    ! Q5_0
    call ft_matvec_q5_0_ref(y_ref, w_q5, N_IN, N_OUT, .true., a8_sc, a8_q)
    call ft_matvec_q5_0_opt(y_opt, w_q5, N_IN, N_OUT, .true., a8_sc, a8_q)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        s_abs = s_abs + abs(real(w(i, j), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(nb32, ft_opt_q_m_omega(nb32), s_abs * 1.15_real64)
      max_q_err = max(max_q_err, abs(real(y_opt(j), real64) - real(y_ref(j), real64)))
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: Q5_0 opt violated T2 block bound"
      end if
    end do

    ! Q4_K, Q5_K, Q6_K
    call ft_matvec_q4_k_ref(y_ref, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    call ft_matvec_q4_k_opt(y_opt, w_q4k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        s_abs = s_abs + abs(real(w(i, j), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(nbk * 8, ft_opt_q_m_omega(nbk) + 8, s_abs * 1.5_real64)
      max_q_err = max(max_q_err, abs(real(y_opt(j), real64) - real(y_ref(j), real64)))
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: Q4_K opt violated T2 block bound"
      end if
    end do

    call ft_matvec_q5_k_ref(y_ref, w_q5k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    call ft_matvec_q5_k_opt(y_opt, w_q5k, N_IN, N_OUT, .true., ak_sc, ak_q, ak_bs)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        s_abs = s_abs + abs(real(w(i, j), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(nbk * 8, ft_opt_q_m_omega(nbk) + 8, s_abs * 1.5_real64)
      max_q_err = max(max_q_err, abs(real(y_opt(j), real64) - real(y_ref(j), real64)))
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: Q5_K opt violated T2 block bound"
      end if
    end do

    call ft_matvec_q6_k_ref(y_ref, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_q)
    call ft_matvec_q6_k_opt(y_opt, w_q6k, N_IN, N_OUT, .true., ak_sc, ak_q)
    do j = 1, N_OUT
      s_abs = 0.0_real64
      do i = 1, N_IN
        s_abs = s_abs + abs(real(w(i, j), real64) * real(x(i), real64))
      end do
      bound = ft_t2_matvec_bound(nbk * 8, ft_opt_q_m_omega(nbk) + 8, s_abs * 1.5_real64)
      max_q_err = max(max_q_err, abs(real(y_opt(j), real64) - real(y_ref(j), real64)))
      if (abs(real(y_opt(j), real64) - real(y_ref(j), real64)) > bound) then
        error stop "FAIL: Q6_K opt violated T2 block bound"
      end if
    end do

    print '(a,es10.3)', "Wave 8 quantized opt max|y_opt - y_ref| = ", max_q_err
  end subroutine test_t2_quantized_and_kquants

  !> End-to-end T3 check: ref vs opt on F32 Llama, Qwen2, and Q4_K_M models.
  subroutine test_end_to_end_t3_ref_vs_opt()
    character(len=*), parameter :: P_LL = "ft_tmp_w8_llama.gguf"
    character(len=*), parameter :: P_QW = "ft_tmp_w8_qwen2.gguf"
    character(len=*), parameter :: P_QK = "ft_tmp_w8_q4km.gguf"
    type(ft_status_t) :: st
    real(real64) :: d_ll, d_qw, d_qk

    call ft_gen_synthetic_llama_f32_gguf(P_LL, 2, 64, 8, 4, 128, 16, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen w8 llama"
    call ft_gen_synthetic_qwen2_gguf(P_QW, 2, 64, 8, 4, 128, 16, .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen w8 qwen2"
    call ft_gen_synthetic_llama_quant_gguf(P_QK, 1, 256, 8, 4, 256, 16, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen w8 q4km"

    call check_model_t3(P_LL, d_ll)
    call check_model_t3(P_QW, d_qw)
    call check_model_t3(P_QK, d_qk)

    print '(a,es10.3,a,es10.3,a,es10.3)', "Wave 8 T3 ref-vs-opt max|dlogit|: Llama=", d_ll, &
      "  Qwen2=", d_qw, "  Q4_K_M=", d_qk
    if (d_ll > 1.0e-4_real64 .or. d_qw > 1.0e-4_real64 .or. d_qk > 1.0e-3_real64) then
      error stop "FAIL: Wave 8 end-to-end T3 bound exceeded"
    end if

    call remove_if_exists(P_LL); call remove_if_exists(P_QW); call remove_if_exists(P_QK)
  end subroutine test_end_to_end_t3_ref_vs_opt

  subroutine check_model_t3(path, max_diff)
    character(len=*), intent(in) :: path
    real(real64), intent(out) :: max_diff
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    real(real32), allocatable :: l_ref(:)
    integer(int32) :: prompt(3), top_ref, top_opt, s_id
    real(real32) :: v1, v2
    integer :: i

    call ft_model_load(path, m, st); if (.not. ft_is_ok(st)) error stop "FAIL: load T3 model"
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st)
    call ft_workspace_init(ws, m%hp, st)
    prompt = [1_int32, 10_int32, 20_int32]

    call ft_prefill_ref(m, kv, ws, prompt, st, use_opt=.false.)
    allocate (l_ref(m%hp%n_vocab))
    l_ref = ws%logits
    call ft_argmax_f32_ref(l_ref, m%hp%n_vocab, top_ref, v1, s_id, v2)

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(m, kv, ws, prompt, st, use_opt=.true.)
    call ft_argmax_f32_ref(ws%logits, m%hp%n_vocab, top_opt, v1, s_id, v2)
    if (top_ref /= top_opt) error stop "FAIL: Wave 8 T3 top-1 mismatch between ref and opt"

    max_diff = 0.0_real64
    do i = 1, m%hp%n_vocab
      max_diff = max(max_diff, abs(real(ws%logits(i), real64) - real(l_ref(i), real64)))
    end do

    deallocate (l_ref)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
  end subroutine check_model_t3

  !> Verify K18 accounting, llama-bench mean-of-rates + (n-1) stdev, STREAM probe,
  !> and mandatory parity-status table rejection gate.
  subroutine test_k18_accounting_stats_stream_and_gate()
    character(len=*), parameter :: P_ACC = "ft_tmp_w8_acct.gguf"
    type(ft_model_t) :: m
    type(ft_model_accounting_t) :: a32, a16
    type(ft_stream_result_t) :: sres
    type(ft_bench_stats_t) :: bstats
    type(ft_bench_row_t) :: rows(2), bad_row(1)
    type(ft_dist_drift_t) :: d0, d1
    type(ft_status_t) :: st
    real(real32) :: lr(4), lt(4)
    real(real64) :: rates(5), exp_sd
    character(len=128) :: line
    integer :: receipt, ios, seen
    integer(int64) :: f_tok, b_tok

    ! Build a synthetic model matching stories260K geometry (L=5, d=64, H=8, H_kv=4, d_ff=172)
    ! Note: synthetic vocab is 287 (not 512), so exact formula checks all components!
    call ft_gen_synthetic_llama_f32_gguf(P_ACC, 5, 64, 8, 4, 172, 64, .true., .false., st)
    call ft_model_load(P_ACC, m, st); if (.not. ft_is_ok(st)) error stop "FAIL: load acct model"

    call ft_model_account(m, FT_KV_F32, a32)
    call ft_model_account(m, FT_KV_F16, a16)
    ! Per layer: Wq(4096)+Wk(2048)+Wv(2048)+Wo(4096)+3*64*172(33024) = 45312 matvec + 128 norms = 45440
    ! 5 layers = 226560 matvec + 640 norms = 227200; embd+out = 2*287*64 = 36736; final norm = 64
    ! Total params = 264,000; matvec elems M = 226560 + 18368 = 244,928; kv F32 = 2*5*4*8*4 = 1280 B/pos
    if (a32%n_params /= 264000_int64) error stop "FAIL: K18 n_params formula"
    if (a32%n_matvec_elems /= 244928_int64) error stop "FAIL: K18 n_matvec_elems formula"
    if (a32%kv_bytes_per_pos /= 1280_int64) error stop "FAIL: K18 F32 kv_bytes_per_pos"
    if (a16%kv_bytes_per_pos /= 640_int64)  error stop "FAIL: K18 F16 kv_bytes_per_pos"
    if (a32%attn_flops_per_pos /= 1280_int64) error stop "FAIL: K18 attn_flops_per_pos"

    ! Verify mean-of-rates and sample stdev (divisor n - 1)
    rates = [100.0_real64, 110.0_real64, 120.0_real64, 130.0_real64, 140.0_real64]
    call ft_bench_compute_stats(rates, 5, bstats, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: compute stats"
    exp_sd = sqrt(1000.0_real64 / 4.0_real64) ! sqrt(250) = 15.8113883...
    if (abs(bstats%mean_tok_s - 120.0_real64) > 1.0e-12_real64) error stop "FAIL: mean_tok_s"
    if (abs(bstats%stdev_tok_s - exp_sd) > 1.0e-12_real64) error stop "FAIL: sample stdev (n-1)"

    ! Reject non-positive rate
    rates(3) = 0.0_real64
    call ft_bench_compute_stats(rates, 5, bstats, st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: zero rate must be rejected"

    ! Run hand-written STREAM bandwidth probe
    call ft_stream_probe(262144_int64, 5, sres, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: STREAM probe"
    if (sres%copy_gb_s <= 0.0_real64 .or. sres%triad_gb_s <= 0.0_real64) then
      error stop "FAIL: STREAM non-positive bandwidth"
    end if

    ! Policy gate: row with missing parity status MUST be rejected!
    bad_row(1)%label = "no-parity"
    bad_row(1)%test_name = "tg16"
    call ft_bench_print_table(bad_row, 1, sres, output_unit, st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: missing parity_status must be rejected"
    bad_row(1)%parity_status = "   "
    call ft_bench_print_table(bad_row, 1, sres, output_unit, st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: empty parity_status must be rejected"

    ! Valid receipt print
    f_tok = ft_flops_per_token(a32, 32)
    b_tok = ft_bytes_per_token(a32, 32)
    rows(1)%label = "ref-single"; rows(1)%test_name = "tg32"; rows(1)%parity_status = "PASS (T0)"
    rows(1)%n_reps = 5; rows(1)%mean_tok_s = 120.0_real64; rows(1)%stdev_tok_s = 3.2_real64
    rows(1)%achieved_gb_s = 120.0_real64 * real(b_tok, real64) / 1.0e9_real64
    rows(1)%bw_fraction = rows(1)%achieved_gb_s / sres%best_gb_s
    rows(1)%intensity_flop_b = real(f_tok, real64) / real(b_tok, real64)

    rows(2) = rows(1)
    rows(2)%label = "opt-single"; rows(2)%parity_status = "PASS (T2/T3)"
    rows(2)%mean_tok_s = 240.0_real64; rows(2)%stdev_tok_s = 4.5_real64
    rows(2)%achieved_gb_s = 240.0_real64 * real(b_tok, real64) / 1.0e9_real64
    rows(2)%bw_fraction = rows(2)%achieved_gb_s / sres%best_gb_s

    call ft_bench_print_table(rows, 2, sres, output_unit, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: valid bench table print"

    ! A large sample spread used to print as six asterisks on small fixtures.
    rows(1)%stdev_tok_s = 15240.0_real64
    rows(1)%mean_tok_s = 182300.0_real64
    rows(2)%mean_tok_s = 1.0e120_real64
    rows(2)%stdev_tok_s = 1.0e111_real64
    open(newunit=receipt, status="scratch", form="formatted", action="readwrite")
    call ft_bench_print_table(rows, 2, sres, receipt, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: high-rate table"
    rewind(receipt)
    seen = 0
    do
      read(receipt, '(a)', iostat=ios) line
      if (is_iostat_end(ios)) exit
      if (ios /= 0) error stop "FAIL: read benchmark receipt"
      if (index(line, "tg32") == 0) cycle
      if (index(line, "*") /= 0 .or. len_trim(line) > 80) error stop "FAIL: rate field overflow"
      if (index(line, "1.5E+04") > 0 .or. index(line, "E+111") > 0) seen = seen + 1
    end do
    close(receipt)
    if (seen /= 2) error stop "FAIL: missing scientific rates"

    ! Verify ft_compute_logit_drift (exact identity + non-zero KL/cosine drift)
    lr = [1.0_real32, 3.0_real32, 0.5_real32, -1.0_real32]
    lt = [1.0_real32, 3.0_real32, 0.5_real32, -1.0_real32]
    call ft_compute_logit_drift(lr, lt, 4, "ident", 1.0_real64, d0)
    if (d0%max_abs > 1.0e-12_real64 .or. d0%kl_div > 1.0e-12_real64 .or. &
        .not. d0%top1_match .or. d0%top1_id /= 1_int32) then
      error stop "FAIL: ft_compute_logit_drift identity check"
    end if
    lt(2) = 2.5_real32
    call ft_compute_logit_drift(lr, lt, 4, "shifted", 1.5_real64, d1)
    if (abs(d1%max_abs - 0.5_real64) > 1.0e-6_real64 .or. d1%kl_div <= 0.0_real64 .or. &
        .not. d1%top1_match .or. abs(d1%margin - 1.5_real32) > 1.0e-6_real64) then
      error stop "FAIL: ft_compute_logit_drift shifted check"
    end if

    call ft_model_free(m)
    call remove_if_exists(P_ACC)

    ! Even a candidate probability that underflows to zero has a finite log.
    lr = [0.0_real32, -1000.0_real32, -1000.0_real32, -1000.0_real32]
    lt = [ -1000.0_real32, 0.0_real32, -1000.0_real32, -1000.0_real32]
    call ft_compute_logit_drift(lr, lt, 4, "tails", 1.0_real64, d1)
    if (abs(d1%kl_div-1000.0_real64) > 1.0e-10_real64) error stop "KL tail lost"
    lt = -huge(1.0_real32)
    lt(1) = huge(1.0_real32)
    call ft_compute_logit_drift(lr, lt, 4, "margin", 1.0_real64, d1)
    if (d1%margin < huge(1.0_real32)) error stop "narrowed extreme margin"
    lt(1) = ieee_value(0.0_real32, ieee_quiet_nan)
    call ft_compute_logit_drift(lt, lt, 4, "nonfinite", 1.0_real64, d1)
    if (d1%top1_id >= 0 .or. d1%top1_match .or. d1%max_abs <= 0) error stop "invalid logits accepted"
    call ft_compute_logit_drift(lr, lr, 5, "extent", 1.0_real64, d1)
    if (d1%top1_id >= 0 .or. d1%top1_match) error stop "invalid extent accepted"
  end subroutine test_k18_accounting_stats_stream_and_gate

end program test_opt_bench
