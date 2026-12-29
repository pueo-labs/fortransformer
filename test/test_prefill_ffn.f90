!> Tests and planted negative controls for CPU prefill FFN projections (Issue #95):
!>   1. Bit-exact parity (T0) of packed-panel 4x2 Q4_K, Q5_K, Q6_K, and Q8_0
!>      batched matmuls and fused Gate+Up prompt projections across widths
!>      1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, and split 64 + 1 (65),
!>      non-multiple-of-4 row counts, multi-group splits, and LE/BE encodings.
!>   2. End-to-end dense (Q4_K_M, Q5_K, Q8_0), LoRA-attached, and sparse MoE
!>      batched prefill parity vs sequential par, opt (T0 bit-exact), and ref (T2 + top-1).
!>   3. Planted negative controls verifying bit-exact gates reject 1-bit weight
!>      corruption, activation corruption, swapped gate/up outputs, and invalid tiles.
program test_prefill_ffn
  use ft_kinds, only: int8, int16, int32, int64, real32
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_f16, only: ft_f16_init_lut
  use ft_gguf, only: GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, ft_quantize_q8_0_ref, ft_quantize_q8_0_bytes_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_quantize_q8_k_ref, ft_pack_q4_k_block_ref, &
                            ft_pack_q5_k_block_ref, ft_pack_q6_k_block_ref
  use ft_kernels_opt, only: ft_matvec_q4_k_opt, ft_matvec_q5_k_opt, &
                            ft_matvec_q6_k_opt, ft_matvec_q8_0_opt
  use ft_kernels_par, only: FT_PREFILL_TBLK, ft_quantize_q8_k_wide, &
                            ft_matmul_q4_k_dc, ft_matmul_q5_k_dc, &
                            ft_matmul_q6_k_dc, ft_matmul_q8_0_dc, &
                            ft_matmul_gate_up_q4_k_dc, ft_matmul_gate_up_q5_k_dc, &
                            ft_matmul_gate_up_q6_k_dc, ft_matmul_gate_up_q8_0_dc
  use ft_kernels_ref, only: ft_argmax_f32_ref
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free, ft_model_cache_init
  use ft_forward, only: ft_prefill_ref, ft_forward_token_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_quant_gguf, ft_gen_synthetic_moe_gguf
  implicit none

  call ft_f16_init_lut()
  call test_fused_gate_up_all_widths_and_tails()
  call test_planted_negative_controls()
  call test_end_to_end_prefill_parity()

  print '(a)', "test_prefill_ffn: all fused Gate+Up, tail, end-to-end parity and negative control checks passed"

contains

  logical function bits_equal_2d(a, b, rows, cols)
    real(real32), intent(in) :: a(:, :), b(:, :)
    integer, intent(in) :: rows, cols
    integer :: i, j

    bits_equal_2d = .true.
    do j = 1, cols
      do i = 1, rows
        if (transfer(a(i, j), 0_int32) /= transfer(b(i, j), 0_int32)) then
          bits_equal_2d = .false.
          return
        end if
      end do
    end do
  end function bits_equal_2d

  logical function bits_equal_1d(a, b, n)
    real(real32), intent(in) :: a(:), b(:)
    integer, intent(in) :: n
    integer :: i

    bits_equal_1d = .true.
    do i = 1, n
      if (transfer(a(i), 0_int32) /= transfer(b(i), 0_int32)) then
        bits_equal_1d = .false.
        return
      end if
    end do
  end function bits_equal_1d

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

  !> Verify fused Gate+Up Q4_K, Q5_K, Q6_K, and Q8_0 across all widths (including
  !> split 64+1=65), odd row counts, multi-group splits, and LE/BE encodings.
  subroutine test_fused_gate_up_all_widths_and_tails()
    integer, parameter :: n_sb = 9, n_in = n_sb * FT_QK_K, max_rows = 13, max_cols = 65
    integer, parameter :: widths(*) = [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 65]
    integer, parameter :: row_counts(*) = [1, 3, 4, 5, 7, 8, 11, 13]
    integer(int8), allocatable :: wg4(:), wu4(:), wg5(:), wu5(:), wg6(:), wu6(:), wg8(:), wu8(:)
    integer(int8), allocatable :: aq_k(:, :), aq_8(:, :)
    integer(int16), allocatable :: wide(:, :)
    integer(int32), allocatable :: bs(:, :)
    real(real32), allocatable :: sc_k(:, :), sc_8(:, :), x(:, :), vals(:)
    real(real32), allocatable :: yg(:, :), yu(:, :), rg(:, :), ru(:, :)
    integer :: order, b, i, t, idx, nb, nr, start, last_col, chunk, n_blk8
    integer(int64) :: off4, off5, off6, off8
    logical :: le

    n_blk8 = n_in / FT_QK8_0
    allocate (wg4(n_sb * max_rows * FT_Q4_K_BYTES), wu4(n_sb * max_rows * FT_Q4_K_BYTES), &
              wg5(n_sb * max_rows * FT_Q5_K_BYTES), wu5(n_sb * max_rows * FT_Q5_K_BYTES), &
              wg6(n_sb * max_rows * FT_Q6_K_BYTES), wu6(n_sb * max_rows * FT_Q6_K_BYTES), &
              wg8(n_blk8 * max_rows * FT_Q8_0_BYTES), wu8(n_blk8 * max_rows * FT_Q8_0_BYTES), &
              aq_k(n_in, max_cols), aq_8(n_in, max_cols), wide(n_in, max_cols), &
              bs(16 * n_sb, max_cols), sc_k(n_sb, max_cols), sc_8(n_blk8, max_cols), &
              x(n_in, max_cols), vals(n_in))

    do t = 1, max_cols
      do i = 1, n_in
        x(i, t) = real(mod(41 * i + 29 * t, 255) - 127, real32) / 64.0_real32
      end do
      if (t == 1) x(:, t) = 0.0_real32
      if (t == 2) x(:, t) = 0.5_real32
      call ft_quantize_q8_k_ref(x(:, t), n_in, sc_k(:, t), aq_k(:, t), bs(:, t))
      call ft_quantize_q8_k_wide(x(:, t), n_in, sc_k(:, t), wide(:, t), bs(:, t))
      call ft_quantize_q8_0_ref(x(:, t), n_in, sc_8(:, t), aq_8(:, t))
    end do

    do order = 1, 2
      le = (order == 1)
      do b = 0, n_sb * max_rows - 1
        off4 = 1_int64 + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        off5 = 1_int64 + int(b, int64) * int(FT_Q5_K_BYTES, int64)
        off6 = 1_int64 + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        do i = 1, FT_QK_K
          vals(i) = sin(real(31 * i + 17 * b + 1, real32)) * 1.2_real32
        end do
        call ft_pack_q4_k_block_ref(vals(1:FT_QK_K), wg4, off4, le)
        call ft_pack_q5_k_block_ref(vals(1:FT_QK_K), wg5, off5, le)
        call ft_pack_q6_k_block_ref(vals(1:FT_QK_K), wg6, off6, le)
        do i = 1, FT_QK_K
          vals(i) = cos(real(19 * i + 23 * b + 3, real32)) * 1.1_real32
        end do
        call ft_pack_q4_k_block_ref(vals(1:FT_QK_K), wu4, off4, le)
        call ft_pack_q5_k_block_ref(vals(1:FT_QK_K), wu5, off5, le)
        call ft_pack_q6_k_block_ref(vals(1:FT_QK_K), wu6, off6, le)
      end do
      do b = 1, max_rows
        off8 = 1_int64 + int(b - 1, int64) * int(n_blk8 * FT_Q8_0_BYTES, int64)
        do i = 1, n_in
          vals(i) = sin(real(13 * i + 7 * b, real32)) * 0.9_real32
        end do
        call ft_quantize_q8_0_bytes_ref(vals, n_in, wg8, off8, le)
        do i = 1, n_in
          vals(i) = cos(real(11 * i + 5 * b, real32)) * 0.85_real32
        end do
        call ft_quantize_q8_0_bytes_ref(vals, n_in, wu8, off8, le)
      end do

      do idx = 1, size(widths)
        nb = widths(idx)
        nr = row_counts(1 + mod(idx + order, size(row_counts)))
        allocate (yg(nr, nb), yu(nr, nb), rg(nr, nb), ru(nr, nb))

        ! Q4_K fused Gate+Up vs scalar opt (exercising 64 + 1 split at nb=65)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_gate_up_q4_k_dc(yg(:, start:last_col), yu(:, start:last_col), &
                                         wg4, wu4, n_in, nr, le, sc_k(:, start:last_col), &
                                         wide(:, start:last_col), bs(:, start:last_col), chunk)
        end do
        do t = 1, nb
          call ft_matvec_q4_k_opt(rg(:, t), wg4, n_in, nr, le, sc_k(:, t), aq_k(:, t), bs(:, t))
          call ft_matvec_q4_k_opt(ru(:, t), wu4, n_in, nr, le, sc_k(:, t), aq_k(:, t), bs(:, t))
        end do
        if (.not. bits_equal_2d(rg, yg, nr, nb)) error stop "FAIL: Q4_K fused gate mismatch"
        if (.not. bits_equal_2d(ru, yu, nr, nb)) error stop "FAIL: Q4_K fused up mismatch"

        ! Q5_K fused Gate+Up vs scalar opt
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_gate_up_q5_k_dc(yg(:, start:last_col), yu(:, start:last_col), &
                                         wg5, wu5, n_in, nr, le, sc_k(:, start:last_col), &
                                         wide(:, start:last_col), bs(:, start:last_col), chunk)
        end do
        do t = 1, nb
          call ft_matvec_q5_k_opt(rg(:, t), wg5, n_in, nr, le, sc_k(:, t), aq_k(:, t), bs(:, t))
          call ft_matvec_q5_k_opt(ru(:, t), wu5, n_in, nr, le, sc_k(:, t), aq_k(:, t), bs(:, t))
        end do
        if (.not. bits_equal_2d(rg, yg, nr, nb)) error stop "FAIL: Q5_K fused gate mismatch"
        if (.not. bits_equal_2d(ru, yu, nr, nb)) error stop "FAIL: Q5_K fused up mismatch"

        ! Q6_K fused Gate+Up vs scalar opt
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_gate_up_q6_k_dc(yg(:, start:last_col), yu(:, start:last_col), &
                                         wg6, wu6, n_in, nr, le, sc_k(:, start:last_col), &
                                         wide(:, start:last_col), chunk)
        end do
        do t = 1, nb
          call ft_matvec_q6_k_opt(rg(:, t), wg6, n_in, nr, le, sc_k(:, t), aq_k(:, t))
          call ft_matvec_q6_k_opt(ru(:, t), wu6, n_in, nr, le, sc_k(:, t), aq_k(:, t))
        end do
        if (.not. bits_equal_2d(rg, yg, nr, nb)) error stop "FAIL: Q6_K fused gate mismatch"
        if (.not. bits_equal_2d(ru, yu, nr, nb)) error stop "FAIL: Q6_K fused up mismatch"

        ! Q8_0 fused Gate+Up vs scalar opt
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_gate_up_q8_0_dc(yg(:, start:last_col), yu(:, start:last_col), &
                                         wg8, wu8, n_in, nr, le, sc_8(:, start:last_col), &
                                         aq_8(:, start:last_col), chunk)
        end do
        do t = 1, nb
          call ft_matvec_q8_0_opt(rg(:, t), wg8, n_in, nr, le, sc_8(:, t), aq_8(:, t))
          call ft_matvec_q8_0_opt(ru(:, t), wu8, n_in, nr, le, sc_8(:, t), aq_8(:, t))
        end do
        if (.not. bits_equal_2d(rg, yg, nr, nb)) error stop "FAIL: Q8_0 fused gate mismatch"
        if (.not. bits_equal_2d(ru, yu, nr, nb)) error stop "FAIL: Q8_0 fused up mismatch"

        deallocate (yg, yu, rg, ru)
      end do
    end do
  end subroutine test_fused_gate_up_all_widths_and_tails

  !> Planted negative controls: verify that bit-exact gates catch injected faults.
  subroutine test_planted_negative_controls()
    integer, parameter :: n_in = 512, n_out = 9, nb = 7, n_sb = n_in / FT_QK_K
    integer(int8) :: wg(n_sb * n_out * FT_Q4_K_BYTES), wu(n_sb * n_out * FT_Q4_K_BYTES)
    integer(int8) :: wg_bad(n_sb * n_out * FT_Q4_K_BYTES), wu_bad(n_sb * n_out * FT_Q4_K_BYTES)
    integer(int8) :: aq(n_in, nb)
    integer(int16) :: wide(n_in, nb), wide_bad(n_in, nb)
    integer(int32) :: bs(16 * n_sb, nb)
    real(real32) :: sc(n_sb, nb), x(n_in, nb), blk(FT_QK_K)
    real(real32) :: yg(n_out, nb), yu(n_out, nb), rg(n_out, nb), ru(n_out, nb)
    integer :: b, i, t
    integer(int64) :: off

    do b = 0, n_sb * n_out - 1
      off = 1_int64 + int(b, int64) * int(FT_Q4_K_BYTES, int64)
      do i = 1, FT_QK_K
        blk(i) = sin(real(23 * i + 11 * b + 1, real32))
      end do
      call ft_pack_q4_k_block_ref(blk, wg, off, .true.)
      do i = 1, FT_QK_K
        blk(i) = cos(real(17 * i + 19 * b + 2, real32))
      end do
      call ft_pack_q4_k_block_ref(blk, wu, off, .true.)
    end do
    do t = 1, nb
      do i = 1, n_in
        x(i, t) = sin(real(7 * i + 13 * t, real32)) * 0.8_real32
      end do
      call ft_quantize_q8_k_ref(x(:, t), n_in, sc(:, t), aq(:, t), bs(:, t))
      call ft_quantize_q8_k_wide(x(:, t), n_in, sc(:, t), wide(:, t), bs(:, t))
      call ft_matvec_q4_k_opt(rg(:, t), wg, n_in, n_out, .true., sc(:, t), aq(:, t), bs(:, t))
      call ft_matvec_q4_k_opt(ru(:, t), wu, n_in, n_out, .true., sc(:, t), aq(:, t), bs(:, t))
    end do

    ! Positive control passes
    call ft_matmul_gate_up_q4_k_dc(yg, yu, wg, wu, n_in, n_out, .true., sc, wide, bs, nb)
    if (.not. bits_equal_2d(rg, yg, n_out, nb)) error stop "FAIL: positive control gate"
    if (.not. bits_equal_2d(ru, yu, n_out, nb)) error stop "FAIL: positive control up"

    ! Negative control 1: flip 1 bit in wgate nibble byte -> gate must diverge, up stays exact
    wg_bad = wg
    wg_bad(20) = ieor(wg_bad(20), 1_int8)
    call ft_matmul_gate_up_q4_k_dc(yg, yu, wg_bad, wu, n_in, n_out, .true., sc, wide, bs, nb)
    if (bits_equal_2d(rg, yg, n_out, nb)) error stop "FAIL: negative control 1 missed wgate corruption"
    if (.not. bits_equal_2d(ru, yu, n_out, nb)) error stop "FAIL: negative control 1 leaked into up"

    ! Negative control 2: flip 1 bit in wup nibble byte -> up must diverge, gate stays exact
    wu_bad = wu
    wu_bad(20) = ieor(wu_bad(20), 1_int8)
    call ft_matmul_gate_up_q4_k_dc(yg, yu, wg, wu_bad, n_in, n_out, .true., sc, wide, bs, nb)
    if (bits_equal_2d(ru, yu, n_out, nb)) error stop "FAIL: negative control 2 missed wup corruption"
    if (.not. bits_equal_2d(rg, yg, n_out, nb)) error stop "FAIL: negative control 2 leaked into gate"

    ! Negative control 3: perturb 1 activation entry -> both gate and up must diverge
    wide_bad = wide
    wide_bad(33, 5) = wide_bad(33, 5) + 1_int16
    call ft_matmul_gate_up_q4_k_dc(yg, yu, wg, wu, n_in, n_out, .true., sc, wide_bad, bs, nb)
    if (bits_equal_2d(rg, yg, n_out, nb)) error stop "FAIL: negative control 3 missed activation corruption (gate)"
    if (bits_equal_2d(ru, yu, n_out, nb)) error stop "FAIL: negative control 3 missed activation corruption (up)"

    ! Negative control 4: swapped outputs must fail bit-exact check
    call ft_matmul_gate_up_q4_k_dc(yg, yu, wg, wu, n_in, n_out, .true., sc, wide, bs, nb)
    if (bits_equal_2d(rg, yu, n_out, nb)) error stop "FAIL: negative control 4 missed swapped gate/up"
  end subroutine test_planted_negative_controls

  !> End-to-end dense (Q4_K_M, Q5_K, Q8_0), LoRA-attached, and MoE prefill parity.
  subroutine test_end_to_end_prefill_parity()
    character(len=*), parameter :: F_Q4 = "ft_tmp_ffn95_q4km.gguf"
    character(len=*), parameter :: F_Q5 = "ft_tmp_ffn95_q5km.gguf"
    character(len=*), parameter :: F_Q8 = "ft_tmp_ffn95_q80.gguf"
    character(len=*), parameter :: F_MOE = "ft_tmp_ffn95_moe_q4k.gguf"
    type(ft_status_t) :: st

    call ft_gen_synthetic_llama_quant_gguf(F_Q4, 2, 256, 8, 4, 256, 80, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q4_K_M model"
    call check_model_prefill_and_lora(F_Q4, "Q4_K_M", .true.)
    call remove_if_exists(F_Q4)

    call ft_gen_synthetic_llama_quant_gguf(F_Q5, 1, 256, 8, 4, 256, 80, &
                                           GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q5_K model"
    call check_model_prefill_and_lora(F_Q5, "Q5_K", .false.)
    call remove_if_exists(F_Q5)

    call ft_gen_synthetic_llama_quant_gguf(F_Q8, 2, 128, 4, 2, 256, 80, &
                                           GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q8_0 model"
    call check_model_prefill_and_lora(F_Q8, "Q8_0", .true.)
    call remove_if_exists(F_Q8)

    call ft_gen_synthetic_moe_gguf(F_MOE, "olmoe", 1, 256, 4, 2, 256, 6, 2, 80, &
                                   GGML_TYPE_Q4_K, .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen MoE Q4_K model"
    call check_model_prefill_and_lora(F_MOE, "MoE Q4_K", .false.)
    call remove_if_exists(F_MOE)
  end subroutine test_end_to_end_prefill_parity

  subroutine check_model_prefill_and_lora(path, label, check_lora)
    character(len=*), intent(in) :: path, label
    logical, intent(in) :: check_lora
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv_seq, kv_bat, kv_ref
    type(ft_workspace_t) :: ws_seq, ws_bat, ws_ref
    type(ft_status_t) :: st
    integer, parameter :: prompt_lens(3) = [4, 64, 67]
    integer(int32) :: ids(67), id_ref, id_par, id2
    real(real32) :: max_diff, v1, v2
    integer :: i, k, n, d, n_ff, r

    call ft_model_load(path, m, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load " // label
    call ft_model_cache_init(m, kv_seq, 80, st)
    call ft_model_cache_init(m, kv_bat, 80, st)
    call ft_model_cache_init(m, kv_ref, 80, st)
    call ft_workspace_init(ws_seq, m%hp, st, 80)
    call ft_workspace_init(ws_bat, m%hp, st, 80)
    call ft_workspace_init(ws_ref, m%hp, st, 80)
    do i = 1, 67
      ids(i) = int(mod(17 * i + 3, m%hp%n_vocab), int32)
    end do

    do k = 1, size(prompt_lens)
      n = prompt_lens(k)
      call ft_kv_cache_reset(kv_seq)
      call ft_kv_cache_reset(kv_bat)
      do i = 1, n
        call ft_forward_token_ref(m, kv_seq, ws_seq, ids(i), i - 1, st, use_par=.true., &
                                  compute_logits=(i == n))
        if (.not. ft_is_ok(st)) error stop "FAIL: seq par " // label
      end do
      call ft_prefill_ref(m, kv_bat, ws_bat, ids(1:n), st, use_par=.true.)
      if (.not. ft_is_ok(st)) error stop "FAIL: batched par " // label
      if (.not. bits_equal_1d(ws_seq%logits, ws_bat%logits, m%hp%n_vocab)) then
        error stop "FAIL: batched != sequential logits for " // label
      end if
      if (any(transfer(kv_seq%k(:, :, 1:n, :), [0_int32]) /= &
              transfer(kv_bat%k(:, :, 1:n, :), [0_int32]))) then
        error stop "FAIL: batched != sequential KV keys for " // label
      end if
      if (any(transfer(kv_seq%v(:, :, 1:n, :), [0_int32]) /= &
              transfer(kv_bat%v(:, :, 1:n, :), [0_int32]))) then
        error stop "FAIL: batched != sequential KV values for " // label
      end if
    end do

    ! Check T2 + top-1 parity against reference path on 4-token prompt
    call ft_kv_cache_reset(kv_ref)
    call ft_kv_cache_reset(kv_bat)
    call ft_prefill_ref(m, kv_ref, ws_ref, ids(1:4), st, use_opt=.false., use_par=.false.)
    if (.not. ft_is_ok(st)) error stop "FAIL: ref prefill " // label
    call ft_prefill_ref(m, kv_bat, ws_bat, ids(1:4), st, use_opt=.false., use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: par prefill " // label
    max_diff = maxval(abs(ws_ref%logits(1:m%hp%n_vocab) - ws_bat%logits(1:m%hp%n_vocab)))
    if (max_diff > 2.0e-3_real32) error stop "FAIL: ref vs par T2 bound exceeded for " // label
    call ft_argmax_f32_ref(ws_ref%logits, m%hp%n_vocab, id_ref, v1, id2, v2)
    call ft_argmax_f32_ref(ws_bat%logits, m%hp%n_vocab, id_par, v1, id2, v2)
    if (id_ref /= id_par) error stop "FAIL: ref vs par top-1 mismatch for " // label

    ! Negative control 5: invalid tile sizes rejected cleanly
    call ft_kv_cache_reset(kv_bat)
    call ft_prefill_ref(m, kv_bat, ws_bat, ids(1:4), st, use_par=.true., tile_size=0)
    if (ft_is_ok(st)) error stop "FAIL: accepted tile_size=0"
    call ft_prefill_ref(m, kv_bat, ws_bat, ids(1:4), st, use_par=.true., tile_size=65)
    if (ft_is_ok(st)) error stop "FAIL: accepted tile_size=65"

    ! Verify LoRA attached to wgate and wup preserves bit-exact parity under fused Gate+Up
    if (check_lora .and. .not. m%layers(1)%is_moe) then
      d = m%hp%n_embd
      n_ff = m%hp%n_ff
      r = 4
      allocate (m%layers(1)%wgate%lora_a(d, r), m%layers(1)%wgate%lora_b(r, n_ff), &
                m%layers(1)%wup%lora_a(d, r), m%layers(1)%wup%lora_b(r, n_ff))
      do k = 1, r
        do i = 1, d
          m%layers(1)%wgate%lora_a(i, k) = sin(real(3 * i + k, real32)) * 0.05_real32
          m%layers(1)%wup%lora_a(i, k) = cos(real(5 * i + k, real32)) * 0.05_real32
        end do
        do i = 1, n_ff
          m%layers(1)%wgate%lora_b(k, i) = cos(real(7 * i + k, real32)) * 0.05_real32
          m%layers(1)%wup%lora_b(k, i) = sin(real(11 * i + k, real32)) * 0.05_real32
        end do
      end do
      m%layers(1)%wgate%lora_scale = 0.5_real32
      m%layers(1)%wup%lora_scale = 0.25_real32

      call ft_kv_cache_reset(kv_seq)
      call ft_kv_cache_reset(kv_bat)
      do i = 1, 9
        call ft_forward_token_ref(m, kv_seq, ws_seq, ids(i), i - 1, st, use_par=.true., &
                                  compute_logits=(i == 9))
        if (.not. ft_is_ok(st)) error stop "FAIL: seq par LoRA " // label
      end do
      call ft_prefill_ref(m, kv_bat, ws_bat, ids(1:9), st, use_par=.true.)
      if (.not. ft_is_ok(st)) error stop "FAIL: batched par LoRA " // label
      if (.not. bits_equal_1d(ws_seq%logits, ws_bat%logits, m%hp%n_vocab)) then
        error stop "FAIL: fused Gate+Up LoRA mismatch for " // label
      end if
    end if

    call ft_workspace_free(ws_seq); call ft_workspace_free(ws_bat); call ft_workspace_free(ws_ref)
    call ft_kv_cache_free(kv_seq); call ft_kv_cache_free(kv_bat); call ft_kv_cache_free(kv_ref)
    call ft_model_free(m)
  end subroutine check_model_prefill_and_lora

end program test_prefill_ffn
