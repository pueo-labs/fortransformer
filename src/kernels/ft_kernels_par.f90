!> Wave 9 multi-core & GPU-offload-ready kernels in 100% standard Fortran 2018.
!>
!> Parallelism discipline (README.md, docs/math/05-cost.md Section 5.6):
!>   - Standard Fortran 2018 `do concurrent` with explicit `default(none)`,
!>     `shared(...)`, and `local(...)` locality specifiers only.
!>   - Zero `!$omp`, zero `!$acc`, zero Fortran 2023 `reduce(...)`.
!>   - Determinism by decomposition: every output element y(j) is computed by
!>     exactly one iteration using the exact same balanced tree as ft_kernels_opt,
!>     guaranteeing T0 bit-identical results across any thread count or offload
!>     target, and T2 agreement against ft_kernels_ref.
!>   - Widened parallel regions (fused QKV and fused Gate+Up) amortize fork
!>     overhead t_f on small and medium models.
!>   - GPU-coalesced repacked layout W_gpu(n_out, n_in) lets adjacent `do concurrent`
!>     threads coalesce memory loads while staying bit-identical to CPU W(n_in, n_out).
module ft_kernels_par
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_bytes, only: ft_decode_u32
  use ft_f16, only: ft_f16_decode_bytes, ft_bf16_decode_bytes, ft_f16_bits_to_f32_fast
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES
  use ft_kernels_ref, only: ft_v_expf_sse2_ref
  implicit none
  private

  public :: FT_QT_F16, FT_QT_BF16, FT_QT_Q8_0, FT_QT_Q4_0, FT_QT_Q5_0, &
            FT_QT_Q4_K, FT_QT_Q5_K, FT_QT_Q6_K, FT_PREFILL_TBLK
  public :: ft_matvec_f32_dc, ft_matvec_qkv_f32_dc, ft_matvec_gate_up_f32_dc
  public :: ft_matvec_qkv_q_dc, ft_matvec_gate_up_q_dc
  public :: ft_matvec_f16_dc, ft_matvec_bf16_dc
  public :: ft_matvec_q8_0_dc, ft_matvec_q4_0_dc, ft_matvec_q5_0_dc
  public :: ft_matvec_q4_k_dc, ft_matvec_q5_k_dc, ft_matvec_q6_k_dc
  public :: ft_matmul_f32_dc, ft_matmul_f16_dc, ft_matmul_bf16_dc
  public :: ft_matmul_q8_0_dc, ft_matmul_q4_0_dc, ft_matmul_q5_0_dc
  public :: ft_matmul_q4_k_dc, ft_matmul_q5_k_dc, ft_matmul_q6_k_dc
  public :: ft_attention_gqa_f32_dc, ft_attention_gqa_f16kv_dc
  public :: ft_repack_w_gpu_f32, ft_matvec_f32_gpu_dc

  integer, parameter :: FT_QT_F16  = 1
  integer, parameter :: FT_QT_BF16 = 2
  integer, parameter :: FT_QT_Q8_0 = 3
  integer, parameter :: FT_QT_Q4_0 = 4
  integer, parameter :: FT_QT_Q5_0 = 5
  integer, parameter :: FT_QT_Q4_K = 6
  integer, parameter :: FT_QT_Q5_K = 7
  integer, parameter :: FT_QT_Q6_K = 8
  integer, parameter :: FT_PREFILL_TBLK = 8

contains

  pure real(real32) function reduce8_tree(a) result(s)
    real(real32), intent(in) :: a(0:7)
    s = ((a(0) + a(1)) + (a(2) + a(3))) + ((a(4) + a(5)) + (a(6) + a(7)))
  end function reduce8_tree

  !> Output-parallel F32 matvec (bit-identical to ft_matvec_f32_opt).
  pure subroutine ft_matvec_f32_dc(y, w, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w(:, :), x(:)
    integer :: n_in, n_out, n8, j, i, r
    real(real32) :: a(0:7)

    n_in  = size(w, 1)
    n_out = size(w, 2)
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_out) default(none) shared(y, w, x, n_in, n8) local(a, i, r)
      a = 0.0_real32
      do i = 1, n8, 8
        a(0) = a(0) + w(i + 0, j) * x(i + 0)
        a(1) = a(1) + w(i + 1, j) * x(i + 1)
        a(2) = a(2) + w(i + 2, j) * x(i + 2)
        a(3) = a(3) + w(i + 3, j) * x(i + 3)
        a(4) = a(4) + w(i + 4, j) * x(i + 4)
        a(5) = a(5) + w(i + 5, j) * x(i + 5)
        a(6) = a(6) + w(i + 6, j) * x(i + 6)
        a(7) = a(7) + w(i + 7, j) * x(i + 7)
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        a(r) = a(r) + w(i, j) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_f32_dc

  !> Widened-region fused Q, K, V F32 matvec in ONE single do concurrent loop
  !> (amortizes parallel fork overhead t_f 3x; bit-identical to separate calls).
  pure subroutine ft_matvec_qkv_f32_dc(q, k, v, wq, wk, wv, x)
    real(real32), contiguous, intent(out) :: q(:), k(:), v(:)
    real(real32), contiguous, intent(in) :: wq(:, :), wk(:, :), wv(:, :), x(:)
    integer :: n_in, nq, nk, nv, n_tot, n8, j, jj, i, r
    real(real32) :: a(0:7)

    n_in  = size(wq, 1)
    nq    = size(wq, 2)
    nk    = size(wk, 2)
    nv    = size(wv, 2)
    n_tot = nq + nk + nv
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_tot) default(none) &
        shared(q, k, v, wq, wk, wv, x, n_in, nq, nk, n8) local(a, jj, i, r)
      a = 0.0_real32
      if (j <= nq) then
        jj = j
        do i = 1, n8, 8
          a(0) = a(0) + wq(i + 0, jj) * x(i + 0)
          a(1) = a(1) + wq(i + 1, jj) * x(i + 1)
          a(2) = a(2) + wq(i + 2, jj) * x(i + 2)
          a(3) = a(3) + wq(i + 3, jj) * x(i + 3)
          a(4) = a(4) + wq(i + 4, jj) * x(i + 4)
          a(5) = a(5) + wq(i + 5, jj) * x(i + 5)
          a(6) = a(6) + wq(i + 6, jj) * x(i + 6)
          a(7) = a(7) + wq(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          a(r) = a(r) + wq(i, jj) * x(i)
        end do
        q(jj) = reduce8_tree(a)
      else if (j <= nq + nk) then
        jj = j - nq
        do i = 1, n8, 8
          a(0) = a(0) + wk(i + 0, jj) * x(i + 0)
          a(1) = a(1) + wk(i + 1, jj) * x(i + 1)
          a(2) = a(2) + wk(i + 2, jj) * x(i + 2)
          a(3) = a(3) + wk(i + 3, jj) * x(i + 3)
          a(4) = a(4) + wk(i + 4, jj) * x(i + 4)
          a(5) = a(5) + wk(i + 5, jj) * x(i + 5)
          a(6) = a(6) + wk(i + 6, jj) * x(i + 6)
          a(7) = a(7) + wk(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          a(r) = a(r) + wk(i, jj) * x(i)
        end do
        k(jj) = reduce8_tree(a)
      else
        jj = j - nq - nk
        do i = 1, n8, 8
          a(0) = a(0) + wv(i + 0, jj) * x(i + 0)
          a(1) = a(1) + wv(i + 1, jj) * x(i + 1)
          a(2) = a(2) + wv(i + 2, jj) * x(i + 2)
          a(3) = a(3) + wv(i + 3, jj) * x(i + 3)
          a(4) = a(4) + wv(i + 4, jj) * x(i + 4)
          a(5) = a(5) + wv(i + 5, jj) * x(i + 5)
          a(6) = a(6) + wv(i + 6, jj) * x(i + 6)
          a(7) = a(7) + wv(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          a(r) = a(r) + wv(i, jj) * x(i)
        end do
        v(jj) = reduce8_tree(a)
      end if
    end do
  end subroutine ft_matvec_qkv_f32_dc

  !> Widened-region fused Gate + Up F32 matvec in ONE single do concurrent loop.
  pure subroutine ft_matvec_gate_up_f32_dc(hb, hb2, wgate, wup, x)
    real(real32), contiguous, intent(out) :: hb(:), hb2(:)
    real(real32), contiguous, intent(in) :: wgate(:, :), wup(:, :), x(:)
    integer :: n_in, n_ff, n_tot, n8, j, jj, i, r
    real(real32) :: a(0:7)

    n_in  = size(wgate, 1)
    n_ff  = size(wgate, 2)
    n_tot = 2 * n_ff
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_tot) default(none) &
        shared(hb, hb2, wgate, wup, x, n_in, n_ff, n8) local(a, jj, i, r)
      a = 0.0_real32
      if (j <= n_ff) then
        jj = j
        do i = 1, n8, 8
          a(0) = a(0) + wgate(i + 0, jj) * x(i + 0)
          a(1) = a(1) + wgate(i + 1, jj) * x(i + 1)
          a(2) = a(2) + wgate(i + 2, jj) * x(i + 2)
          a(3) = a(3) + wgate(i + 3, jj) * x(i + 3)
          a(4) = a(4) + wgate(i + 4, jj) * x(i + 4)
          a(5) = a(5) + wgate(i + 5, jj) * x(i + 5)
          a(6) = a(6) + wgate(i + 6, jj) * x(i + 6)
          a(7) = a(7) + wgate(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          a(r) = a(r) + wgate(i, jj) * x(i)
        end do
        hb(jj) = reduce8_tree(a)
      else
        jj = j - n_ff
        do i = 1, n8, 8
          a(0) = a(0) + wup(i + 0, jj) * x(i + 0)
          a(1) = a(1) + wup(i + 1, jj) * x(i + 1)
          a(2) = a(2) + wup(i + 2, jj) * x(i + 2)
          a(3) = a(3) + wup(i + 3, jj) * x(i + 3)
          a(4) = a(4) + wup(i + 4, jj) * x(i + 4)
          a(5) = a(5) + wup(i + 5, jj) * x(i + 5)
          a(6) = a(6) + wup(i + 6, jj) * x(i + 6)
          a(7) = a(7) + wup(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          a(r) = a(r) + wup(i, jj) * x(i)
        end do
        hb2(jj) = reduce8_tree(a)
      end if
    end do
  end subroutine ft_matvec_gate_up_f32_dc

  !> Output-parallel F16 matvec (bit-identical to ft_matvec_f16_opt).
  pure subroutine ft_matvec_f16_dc(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:)
    integer :: j, i, lane
    integer(int64) :: row_off, off
    real(real32) :: a(0:7)

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le) &
        local(row_off, off, i, lane, a)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        a(lane) = a(lane) + ft_f16_decode_bytes(w_raw, off, is_le) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_f16_dc

  !> Output-parallel BF16 matvec (bit-identical to ft_matvec_bf16_opt).
  pure subroutine ft_matvec_bf16_dc(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:)
    integer :: j, i, lane
    integer(int64) :: row_off, off
    real(real32) :: a(0:7)

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le) &
        local(row_off, off, i, lane, a)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        a(lane) = a(lane) + ft_bf16_decode_bytes(w_raw, off, is_le) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_bf16_dc

  !> Output-parallel Q8_0 matvec (clean stride-1 SIMD inner loop, T0 bit-identical to ref).
  pure subroutine ft_matvec_q8_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase
    integer(int64) :: row_bytes, row_off, off, qoff
    integer(int32) :: s_b
    real(real32) :: sumf, d_w

    n_blocks = n_in / FT_QK8_0
    row_bytes = int(n_blocks, int64) * int(FT_Q8_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le) &
        local(row_off, off, qoff, sumf, d_w, b, l, abase, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK8_0
        s_b = 0_int32
        do l = 1, FT_QK8_0
          s_b = s_b + int(w_raw(qoff + int(l, int64)), int32) * int(act_q(abase + l), int32)
        end do
        sumf = sumf + real(s_b, real32) * (d_w * act_scales(b + 1))
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q8_0_dc

  !> Output-parallel Q5_0 matvec (bit-identical to ft_matvec_q5_0_opt and ref).
  pure subroutine ft_matvec_q5_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase
    integer(int64) :: row_bytes, row_off, off, qoff, qh
    integer(int32) :: s0, s1, ub, xh0, xh1, x0, x1, s_b
    real(real32) :: sumf, d_w

    n_blocks = n_in / FT_QK5_0
    row_bytes = int(n_blocks, int64) * int(FT_Q5_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le) &
        local(row_off, off, qoff, qh, sumf, d_w, b, l, abase, s0, s1, ub, xh0, xh1, x0, x1, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qh = ft_decode_u32(w_raw, off + 2_int64, is_le)
        qoff = off + 6_int64
        abase = b * FT_QK5_0
        s0 = 0_int32; s1 = 0_int32
        do l = 0, 15
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          xh0 = ishft(int(iand(ishft(qh, -l), 1_int64), int32), 4)
          xh1 = ishft(int(iand(ishft(qh, -(l + 16)), 1_int64), int32), 4)
          x0 = ior(iand(ub, 15_int32), xh0) - 16_int32
          x1 = ior(ishft(ub, -4), xh1) - 16_int32
          s0 = s0 + x0 * int(act_q(abase + l + 1), int32)
          s1 = s1 + x1 * int(act_q(abase + l + 17), int32)
        end do
        s_b = s0 + s1
        sumf = sumf + (d_w * act_scales(b + 1)) * real(s_b, real32)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q5_0_dc

  !> Output-parallel Q4_0 matvec (clean stride-1 SIMD inner loop, T0 bit-identical to ref).
  pure subroutine ft_matvec_q4_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase
    integer(int64) :: row_bytes, row_off, off, qoff
    integer(int32) :: ub, qlo, qhi, s_b
    real(real32) :: sumf, d_w

    n_blocks = n_in / FT_QK4_0
    row_bytes = int(n_blocks, int64) * int(FT_Q4_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le) &
        local(row_off, off, qoff, sumf, d_w, b, l, abase, ub, qlo, qhi, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK4_0
        s_b = 0_int32
        do l = 1, 16
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          qlo = iand(ub, 15_int32) - 8_int32
          qhi = ishft(ub, -4) - 8_int32
          s_b = s_b + qlo * int(act_q(abase + l), int32) + &
                      qhi * int(act_q(abase + l + 16), int32)
        end do
        sumf = sumf + (real(s_b, real32) * d_w) * act_scales(b + 1)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q4_0_dc

  !> Output-parallel Q4_K matvec: contiguous length-8 SIMD inner loops with
  !> hoisted scales and branchless scale unpack (T0 bit-identical to ref).
  pure subroutine ft_matvec_q4_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, g, blk, l, lane, bs_base, act_base
    integer(int64) :: row_bytes, row_off, off, qs_off
    integer(int32) :: sc(0:7), mn(0:7), aux32(0:7), s0_8(0:7), s1_8(0:7)
    integer(int32) :: sumi, ub, q0, q1, q2, sc0, sc1
    real(real32) :: sumf, sums(0:7), d_w, dmin_w, d_a, d, dmin

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, act_bs, n_sb, row_bytes, is_le) &
        local(row_off, off, qs_off, sumf, sums, d_w, dmin_w, d_a, d, dmin, &
              sc, mn, aux32, s0_8, s1_8, sumi, ub, q0, q1, q2, sc0, sc1, &
              b, g, blk, l, lane, bs_base, act_base)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums = 0.0_real32
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
        dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
        d_a    = act_sc(b + 1)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_bs(bs_base + 2 * g + 1) + act_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        aux32 = 0_int32
        do g = 0, 3
          qs_off = off + 16_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(2 * g)
          sc1 = sc(2 * g + 1)
          s0_8 = 0_int32
          s1_8 = 0_int32
          do blk = 0, 24, 8
            do lane = 0, 7
              l = blk + lane
              ub = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
              s0_8(lane) = s0_8(lane) + iand(ub, 15_int32) * int(act_q(act_base + l + 1), int32)
              s1_8(lane) = s1_8(lane) + ishft(ub, -4)      * int(act_q(act_base + l + 33), int32)
            end do
          end do
          do lane = 0, 7
            aux32(lane) = aux32(lane) + sc0 * s0_8(lane) + sc1 * s1_8(lane)
          end do
        end do
        d = d_w * d_a
        do lane = 0, 7
          sums(lane) = sums(lane) + d * real(aux32(lane), real32)
        end do
        dmin = dmin_w * d_a
        sumf = sumf - dmin * real(sumi, real32)
      end do
      do lane = 0, 7
        sumf = sumf + sums(lane)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q4_k_dc

  !> Output-parallel Q5_K matvec: branchless contiguous length-8 SIMD inner loops
  !> with hoisted scales (T0 bit-identical to ref).
  pure subroutine ft_matvec_q5_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, g, blk, l, lane, bs_base, act_base, b1, b2
    integer(int64) :: row_bytes, row_off, off, qh_off, qs_off
    integer(int32) :: sc(0:7), mn(0:7), aux32(0:7), s0_8(0:7), s1_8(0:7)
    integer(int32) :: sumi, ub, qhb, q0, q1, q2, sc0, sc1
    real(real32) :: sumf, sums(0:7), d_w, dmin_w, d_a, d, dmin

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q5_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, act_bs, n_sb, row_bytes, is_le) &
        local(row_off, off, qh_off, qs_off, sumf, sums, d_w, dmin_w, d_a, d, dmin, &
              sc, mn, aux32, s0_8, s1_8, sumi, ub, qhb, q0, q1, q2, sc0, sc1, &
              b, g, blk, l, lane, bs_base, act_base, b1, b2)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums = 0.0_real32
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
        d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
        dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
        d_a    = act_sc(b + 1)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_bs(bs_base + 2 * g + 1) + act_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        aux32 = 0_int32
        qh_off = off + 16_int64
        do g = 0, 3
          b1 = 2 * g
          b2 = 2 * g + 1
          qs_off = off + 48_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(b1)
          sc1 = sc(b2)
          s0_8 = 0_int32
          s1_8 = 0_int32
          do blk = 0, 24, 8
            do lane = 0, 7
              l = blk + lane
              ub  = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
              qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
              q0  = ior(iand(ub, 15_int32), ishft(iand(ishft(qhb, -b1), 1_int32), 4))
              q1  = ior(ishft(ub, -4),      ishft(iand(ishft(qhb, -b2), 1_int32), 4))
              s0_8(lane) = s0_8(lane) + q0 * int(act_q(act_base + l + 1), int32)
              s1_8(lane) = s1_8(lane) + q1 * int(act_q(act_base + l + 33), int32)
            end do
          end do
          do lane = 0, 7
            aux32(lane) = aux32(lane) + sc0 * s0_8(lane) + sc1 * s1_8(lane)
          end do
        end do
        d = d_w * d_a
        do lane = 0, 7
          sums(lane) = sums(lane) + d * real(aux32(lane), real32)
        end do
        dmin = dmin_w * d_a
        sumf = sumf - dmin * real(sumi, real32)
      end do
      do lane = 0, 7
        sumf = sumf + sums(lane)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q5_k_dc

  !> Output-parallel Q6_K matvec: contiguous length-8 SIMD inner loops with
  !> hoisted scales per 16-element group (T0 bit-identical to ref).
  pure subroutine ft_matvec_q6_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, half, ig, blk, l, lane, act_base
    integer(int64) :: row_bytes, row_off, off, ql_off, qh_off, sc_off
    integer(int32) :: aux32(0:7), t1(0:7), t2(0:7), t3(0:7), t4(0:7)
    integer(int32) :: ql0, ql1, qhb, q1, q2, q3, q4, s0, s2, s4, s6
    real(real32) :: sumf, sums(0:7), d_w, d_a, d

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, n_sb, row_bytes, is_le) &
        local(row_off, off, ql_off, qh_off, sc_off, sumf, sums, d_w, d_a, d, &
              aux32, t1, t2, t3, t4, ql0, ql1, qhb, q1, q2, q3, q4, &
              s0, s2, s4, s6, b, half, ig, blk, l, lane, act_base)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums = 0.0_real32
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off + 208_int64, is_le)
        d_a = act_sc(b + 1)
        aux32 = 0_int32
        do half = 0, 1
          ql_off = off + int(64 * half, int64)
          qh_off = off + 128_int64 + int(32 * half, int64)
          sc_off = off + 192_int64 + int(8 * half, int64)
          act_base = b * FT_QK_K + 128 * half
          do ig = 0, 1
            s0 = int(w_raw(sc_off + int(ig + 0, int64)), int32)
            s2 = int(w_raw(sc_off + int(ig + 2, int64)), int32)
            s4 = int(w_raw(sc_off + int(ig + 4, int64)), int32)
            s6 = int(w_raw(sc_off + int(ig + 6, int64)), int32)
            t1 = 0_int32; t2 = 0_int32; t3 = 0_int32; t4 = 0_int32
            do blk = 16 * ig, 16 * ig + 8, 8
              do lane = 0, 7
                l = blk + lane
                ql0 = iand(int(w_raw(ql_off + int(l, int64)), int32), 255_int32)
                ql1 = iand(int(w_raw(ql_off + int(l + 32, int64)), int32), 255_int32)
                qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
                q1 = ior(iand(ql0, 15_int32), ishft(iand(qhb, 3_int32), 4)) - 32_int32
                q2 = ior(iand(ql1, 15_int32), ishft(iand(ishft(qhb, -2), 3_int32), 4)) - 32_int32
                q3 = ior(ishft(ql0, -4),      ishft(iand(ishft(qhb, -4), 3_int32), 4)) - 32_int32
                q4 = ior(ishft(ql1, -4),      ishft(iand(ishft(qhb, -6), 3_int32), 4)) - 32_int32
                t1(lane) = t1(lane) + q1 * int(act_q(act_base + l + 1), int32)
                t2(lane) = t2(lane) + q2 * int(act_q(act_base + l + 33), int32)
                t3(lane) = t3(lane) + q3 * int(act_q(act_base + l + 65), int32)
                t4(lane) = t4(lane) + q4 * int(act_q(act_base + l + 97), int32)
              end do
            end do
            do lane = 0, 7
              aux32(lane) = aux32(lane) + s0 * t1(lane) + s2 * t2(lane) + &
                                          s4 * t3(lane) + s6 * t4(lane)
            end do
          end do
        end do
        d = d_w * d_a
        do lane = 0, 7
          sums(lane) = sums(lane) + d * real(aux32(lane), real32)
        end do
      end do
      do lane = 0, 7
        sumf = sumf + sums(lane)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q6_k_dc

  !> Head-parallel causal GQA attention in pure standard Fortran 2018 do concurrent.
  !> Uses a 2D per-head scratch matrix scores_2d(n_ctx, n_heads) / probs_2d(n_ctx, n_heads)
  !> so heads never alias and produce BIT-IDENTICAL output to ft_attention_gqa_f32_ref!
  pure subroutine ft_attention_gqa_f32_dc(out, q, k_layer, v_layer, n_pos, &
                                          n_heads, n_kv_heads, d_h, scores_2d, probs_2d, &
                                          win_start)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: q(:), k_layer(:, :, :), v_layer(:, :, :)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(inout) :: scores_2d(:, :), probs_2d(:, :)
    integer, intent(in), optional :: win_start
    integer :: group_size, h, kv_h, q_off, t, i, t0, n_win, n4
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod
    real(real64) :: acc, sum_d

    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))
    n4 = n_win - mod(n_win, 4)

    do concurrent (h = 1:n_heads) default(none) &
        shared(out, q, k_layer, v_layer, scores_2d, probs_2d, &
               n_pos, t0, n_win, n4, d_h, group_size, inv_sqrt_d) &
        local(kv_h, q_off, t, i, acc, vmax, sum_d, inv_sum, v0, v1, v2, v3, p01, p23, prod)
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
      do t = 1, n4, 4
        v0 = ft_v_expf_sse2_ref(scores_2d(t + 0, h) - vmax)
        v1 = ft_v_expf_sse2_ref(scores_2d(t + 1, h) - vmax)
        v2 = ft_v_expf_sse2_ref(scores_2d(t + 2, h) - vmax)
        v3 = ft_v_expf_sse2_ref(scores_2d(t + 3, h) - vmax)
        probs_2d(t + 0, h) = v0
        probs_2d(t + 1, h) = v1
        probs_2d(t + 2, h) = v2
        probs_2d(t + 3, h) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = exp(scores_2d(t, h) - vmax)
        probs_2d(t, h) = v0
        sum_d = sum_d + real(v0, real64)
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
  end subroutine ft_attention_gqa_f32_dc

  !> Head-parallel causal GQA attention reading binary16 KV cache via the 65,536-entry
  !> F16 LUT (bit-identical to ft_attention_gqa_f16kv_ref).
  pure subroutine ft_attention_gqa_f16kv_dc(out, q, k_layer_f16, v_layer_f16, n_pos, &
                                            n_heads, n_kv_heads, d_h, scores_2d, probs_2d, &
                                            win_start)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: q(:)
    integer(int16), contiguous, intent(in) :: k_layer_f16(:, :, :), v_layer_f16(:, :, :)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(inout) :: scores_2d(:, :), probs_2d(:, :)
    integer, intent(in), optional :: win_start
    integer :: group_size, h, kv_h, q_off, t, i, t0, n_win, n4
    integer(int32) :: bits16
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod, kv_val
    real(real64) :: acc, sum_d

    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))
    n4 = n_win - mod(n_win, 4)

    do concurrent (h = 1:n_heads) default(none) &
        shared(out, q, k_layer_f16, v_layer_f16, scores_2d, probs_2d, &
               n_pos, t0, n_win, n4, d_h, group_size, inv_sqrt_d) &
        local(kv_h, q_off, t, i, bits16, kv_val, acc, vmax, sum_d, inv_sum, &
              v0, v1, v2, v3, p01, p23, prod)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do i = 1, d_h
          bits16 = iand(int(k_layer_f16(i, kv_h, t), int32), 65535_int32)
          kv_val = ft_f16_bits_to_f32_fast(bits16)
          prod = q(q_off + i) * kv_val
          acc = acc + real(prod, real64)
        end do
        scores_2d(t - t0 + 1, h) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = scores_2d(1, h)
      do t = 2, n_win
        if (scores_2d(t, h) > vmax) vmax = scores_2d(t, h)
      end do

      sum_d = 0.0_real64
      do t = 1, n4, 4
        v0 = ft_v_expf_sse2_ref(scores_2d(t + 0, h) - vmax)
        v1 = ft_v_expf_sse2_ref(scores_2d(t + 1, h) - vmax)
        v2 = ft_v_expf_sse2_ref(scores_2d(t + 2, h) - vmax)
        v3 = ft_v_expf_sse2_ref(scores_2d(t + 3, h) - vmax)
        probs_2d(t + 0, h) = v0
        probs_2d(t + 1, h) = v1
        probs_2d(t + 2, h) = v2
        probs_2d(t + 3, h) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = exp(scores_2d(t, h) - vmax)
        probs_2d(t, h) = v0
        sum_d = sum_d + real(v0, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        probs_2d(t, h) = probs_2d(t, h) * inv_sum
      end do

      do i = 1, d_h
        acc = 0.0_real64
        do t = t0, n_pos
          bits16 = iand(int(v_layer_f16(i, kv_h, t), int32), 65535_int32)
          kv_val = ft_f16_bits_to_f32_fast(bits16)
          prod = kv_val * probs_2d(t - t0 + 1, h)
          acc = acc + real(prod, real64)
        end do
        out(q_off + i) = real(acc, real32)
      end do
    end do
  end subroutine ft_attention_gqa_f16kv_dc

  !> Repack CPU weight matrix W(n_in, n_out) into GPU-coalesced layout W_gpu(n_out, n_in)
  !> so adjacent do concurrent(j = 1:n_out) GPU threads read contiguous unit-stride words.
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

  !> GPU-coalesced F32 matvec over W_gpu(n_out, n_in):
  !> bit-identical to ft_matvec_f32_dc / ft_matvec_f32_opt (same 8-lane balanced tree).
  pure subroutine ft_matvec_f32_gpu_dc(y, w_gpu, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w_gpu(:, :), x(:)
    integer :: n_out, n_in, n8, j, i, r
    real(real32) :: a(0:7)

    n_out = size(w_gpu, 1)
    n_in  = size(w_gpu, 2)
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_out) default(none) shared(y, w_gpu, x, n_in, n8) local(a, i, r)
      a = 0.0_real32
      do i = 1, n8, 8
        a(0) = a(0) + w_gpu(j, i + 0) * x(i + 0)
        a(1) = a(1) + w_gpu(j, i + 1) * x(i + 1)
        a(2) = a(2) + w_gpu(j, i + 2) * x(i + 2)
        a(3) = a(3) + w_gpu(j, i + 3) * x(i + 3)
        a(4) = a(4) + w_gpu(j, i + 4) * x(i + 4)
        a(5) = a(5) + w_gpu(j, i + 5) * x(i + 5)
        a(6) = a(6) + w_gpu(j, i + 6) * x(i + 6)
        a(7) = a(7) + w_gpu(j, i + 7) * x(i + 7)
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        a(r) = a(r) + w_gpu(j, i) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_f32_gpu_dc

  !> Single-row quantized dot helper dispatched by FT_QT_* tag (T0 bit-identical
  !> to the per-dtype _dc kernels; enables single-barrier fused QKV and Gate+Up).
  pure real(real32) function row_dot_quant_any(qtype, w_raw, j, n_in, is_le, x, &
                                               act_q8_sc, act_q8_q, &
                                               act_qk_sc, act_qk_q, act_qk_bs) result(res)
    integer, intent(in) :: qtype, j, n_in
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q8_q(:), act_qk_q(:)
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:), act_q8_sc(:), act_qk_sc(:)
    integer(int32), contiguous, intent(in) :: act_qk_bs(:)
    integer :: n_blocks, n_sb, b, g, half, ig, blk, l, lane, abase, bs_base, act_base, b1, b2
    integer(int64) :: row_bytes, row_off, off, qoff, qh, qs_off, qh_off, ql_off, sc_off
    integer(int32) :: s_b, s0, s1, s2, s4, s6, ub, qlo, qhi, xh0, xh1, x0, x1
    integer(int32) :: sc(0:7), mn(0:7), aux32(0:7), s0_8(0:7), s1_8(0:7)
    integer(int32) :: t1(0:7), t2(0:7), t3(0:7), t4(0:7)
    integer(int32) :: sumi, q0, q1, q2, q3, q4, ql0, ql1, qhb, sc0, sc1
    real(real32) :: a(0:7), sums(0:7), sumf, d_w, dmin_w, d_a, d, dmin

    res = 0.0_real32
    select case (qtype)
    case (FT_QT_F16)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do l = 1, n_in
        lane = iand(l - 1, 7)
        off = row_off + 2_int64 * int(l - 1, int64)
        a(lane) = a(lane) + ft_f16_decode_bytes(w_raw, off, is_le) * x(l)
      end do
      res = reduce8_tree(a)

    case (FT_QT_BF16)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do l = 1, n_in
        lane = iand(l - 1, 7)
        off = row_off + 2_int64 * int(l - 1, int64)
        a(lane) = a(lane) + ft_bf16_decode_bytes(w_raw, off, is_le) * x(l)
      end do
      res = reduce8_tree(a)

    case (FT_QT_Q8_0)
      n_blocks = n_in / FT_QK8_0
      row_bytes = int(n_blocks, int64) * int(FT_Q8_0_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK8_0
        s_b = 0_int32
        do l = 1, FT_QK8_0
          s_b = s_b + int(w_raw(qoff + int(l, int64)), int32) * int(act_q8_q(abase + l), int32)
        end do
        sumf = sumf + real(s_b, real32) * (d_w * act_q8_sc(b + 1))
      end do
      res = sumf

    case (FT_QT_Q4_0)
      n_blocks = n_in / FT_QK4_0
      row_bytes = int(n_blocks, int64) * int(FT_Q4_0_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK4_0
        s_b = 0_int32
        do l = 1, 16
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          qlo = iand(ub, 15_int32) - 8_int32
          qhi = ishft(ub, -4) - 8_int32
          s_b = s_b + qlo * int(act_q8_q(abase + l), int32) + &
                      qhi * int(act_q8_q(abase + l + 16), int32)
        end do
        sumf = sumf + (real(s_b, real32) * d_w) * act_q8_sc(b + 1)
      end do
      res = sumf

    case (FT_QT_Q5_0)
      n_blocks = n_in / FT_QK5_0
      row_bytes = int(n_blocks, int64) * int(FT_Q5_0_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qh = ft_decode_u32(w_raw, off + 2_int64, is_le)
        qoff = off + 6_int64
        abase = b * FT_QK5_0
        s0 = 0_int32; s1 = 0_int32
        do l = 0, 15
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          xh0 = ishft(int(iand(ishft(qh, -l), 1_int64), int32), 4)
          xh1 = ishft(int(iand(ishft(qh, -(l + 16)), 1_int64), int32), 4)
          x0 = ior(iand(ub, 15_int32), xh0) - 16_int32
          x1 = ior(ishft(ub, -4), xh1) - 16_int32
          s0 = s0 + x0 * int(act_q8_q(abase + l + 1), int32)
          s1 = s1 + x1 * int(act_q8_q(abase + l + 17), int32)
        end do
        s_b = s0 + s1
        sumf = sumf + (d_w * act_q8_sc(b + 1)) * real(s_b, real32)
      end do
      res = sumf

    case (FT_QT_Q4_K)
      n_sb = n_in / FT_QK_K
      row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums = 0.0_real32
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
        dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
        d_a    = act_qk_sc(b + 1)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_qk_bs(bs_base + 2 * g + 1) + act_qk_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        aux32 = 0_int32
        do g = 0, 3
          qs_off = off + 16_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(2 * g)
          sc1 = sc(2 * g + 1)
          s0_8 = 0_int32; s1_8 = 0_int32
          do blk = 0, 24, 8
            do lane = 0, 7
              l = blk + lane
              ub = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
              s0_8(lane) = s0_8(lane) + iand(ub, 15_int32) * int(act_qk_q(act_base + l + 1), int32)
              s1_8(lane) = s1_8(lane) + ishft(ub, -4)      * int(act_qk_q(act_base + l + 33), int32)
            end do
          end do
          do lane = 0, 7
            aux32(lane) = aux32(lane) + sc0 * s0_8(lane) + sc1 * s1_8(lane)
          end do
        end do
        d = d_w * d_a
        do lane = 0, 7
          sums(lane) = sums(lane) + d * real(aux32(lane), real32)
        end do
        dmin = dmin_w * d_a
        sumf = sumf - dmin * real(sumi, real32)
      end do
      do lane = 0, 7
        sumf = sumf + sums(lane)
      end do
      res = sumf

    case (FT_QT_Q5_K)
      n_sb = n_in / FT_QK_K
      row_bytes = int(n_sb, int64) * int(FT_Q5_K_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums = 0.0_real32
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
        d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
        dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
        d_a    = act_qk_sc(b + 1)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_qk_bs(bs_base + 2 * g + 1) + act_qk_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        aux32 = 0_int32
        qh_off = off + 16_int64
        do g = 0, 3
          b1 = 2 * g; b2 = 2 * g + 1
          qs_off = off + 48_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(b1); sc1 = sc(b2)
          s0_8 = 0_int32; s1_8 = 0_int32
          do blk = 0, 24, 8
            do lane = 0, 7
              l = blk + lane
              ub  = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
              qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
              q0  = ior(iand(ub, 15_int32), ishft(iand(ishft(qhb, -b1), 1_int32), 4))
              q1  = ior(ishft(ub, -4),      ishft(iand(ishft(qhb, -b2), 1_int32), 4))
              s0_8(lane) = s0_8(lane) + q0 * int(act_qk_q(act_base + l + 1), int32)
              s1_8(lane) = s1_8(lane) + q1 * int(act_qk_q(act_base + l + 33), int32)
            end do
          end do
          do lane = 0, 7
            aux32(lane) = aux32(lane) + sc0 * s0_8(lane) + sc1 * s1_8(lane)
          end do
        end do
        d = d_w * d_a
        do lane = 0, 7
          sums(lane) = sums(lane) + d * real(aux32(lane), real32)
        end do
        dmin = dmin_w * d_a
        sumf = sumf - dmin * real(sumi, real32)
      end do
      do lane = 0, 7
        sumf = sumf + sums(lane)
      end do
      res = sumf

    case (FT_QT_Q6_K)
      n_sb = n_in / FT_QK_K
      row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums = 0.0_real32
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off + 208_int64, is_le)
        d_a = act_qk_sc(b + 1)
        aux32 = 0_int32
        do half = 0, 1
          ql_off = off + int(64 * half, int64)
          qh_off = off + 128_int64 + int(32 * half, int64)
          sc_off = off + 192_int64 + int(8 * half, int64)
          act_base = b * FT_QK_K + 128 * half
          do ig = 0, 1
            s0 = int(w_raw(sc_off + int(ig + 0, int64)), int32)
            s2 = int(w_raw(sc_off + int(ig + 2, int64)), int32)
            s4 = int(w_raw(sc_off + int(ig + 4, int64)), int32)
            s6 = int(w_raw(sc_off + int(ig + 6, int64)), int32)
            t1 = 0_int32; t2 = 0_int32; t3 = 0_int32; t4 = 0_int32
            do blk = 16 * ig, 16 * ig + 8, 8
              do lane = 0, 7
                l = blk + lane
                ql0 = iand(int(w_raw(ql_off + int(l, int64)), int32), 255_int32)
                ql1 = iand(int(w_raw(ql_off + int(l + 32, int64)), int32), 255_int32)
                qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
                q1 = ior(iand(ql0, 15_int32), ishft(iand(qhb, 3_int32), 4)) - 32_int32
                q2 = ior(iand(ql1, 15_int32), ishft(iand(ishft(qhb, -2), 3_int32), 4)) - 32_int32
                q3 = ior(ishft(ql0, -4),      ishft(iand(ishft(qhb, -4), 3_int32), 4)) - 32_int32
                q4 = ior(ishft(ql1, -4),      ishft(iand(ishft(qhb, -6), 3_int32), 4)) - 32_int32
                t1(lane) = t1(lane) + q1 * int(act_qk_q(act_base + l + 1), int32)
                t2(lane) = t2(lane) + q2 * int(act_qk_q(act_base + l + 33), int32)
                t3(lane) = t3(lane) + q3 * int(act_qk_q(act_base + l + 65), int32)
                t4(lane) = t4(lane) + q4 * int(act_qk_q(act_base + l + 97), int32)
              end do
            end do
            do lane = 0, 7
              aux32(lane) = aux32(lane) + s0 * t1(lane) + s2 * t2(lane) + &
                                          s4 * t3(lane) + s6 * t4(lane)
            end do
          end do
        end do
        d = d_w * d_a
        do lane = 0, 7
          sums(lane) = sums(lane) + d * real(aux32(lane), real32)
        end do
      end do
      do lane = 0, 7
        sumf = sumf + sums(lane)
      end do
      res = sumf
    end select
  end function row_dot_quant_any

  !> Single-barrier fused quantized Q, K, V matvec (supports homogeneous or mixed
  !> F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K weights; T0 bit-identical to separate calls).
  pure subroutine ft_matvec_qkv_q_dc(q, k, v, wq_raw, wk_raw, wv_raw, &
                                     tq, tk, tv, n_in, nq, nk, nv, is_le, x, &
                                     act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
    real(real32), contiguous, intent(out) :: q(:), k(:), v(:)
    integer(int8), contiguous, intent(in) :: wq_raw(:), wk_raw(:), wv_raw(:)
    integer, intent(in) :: tq, tk, tv, n_in, nq, nk, nv
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:), act_q8_sc(:), act_qk_sc(:)
    integer(int8), contiguous, intent(in) :: act_q8_q(:), act_qk_q(:)
    integer(int32), contiguous, intent(in) :: act_qk_bs(:)
    integer :: n_tot, j, jj

    n_tot = nq + nk + nv
    do concurrent (j = 1:n_tot) default(none) &
        shared(q, k, v, wq_raw, wk_raw, wv_raw, tq, tk, tv, n_in, nq, nk, is_le, &
               x, act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs) local(jj)
      if (j <= nq) then
        q(j) = row_dot_quant_any(tq, wq_raw, j, n_in, is_le, x, &
                                 act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      else if (j <= nq + nk) then
        jj = j - nq
        k(jj) = row_dot_quant_any(tk, wk_raw, jj, n_in, is_le, x, &
                                  act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      else
        jj = j - nq - nk
        v(jj) = row_dot_quant_any(tv, wv_raw, jj, n_in, is_le, x, &
                                  act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      end if
    end do
  end subroutine ft_matvec_qkv_q_dc

  !> Single-barrier fused quantized Gate + Up matvec (supports homogeneous or mixed
  !> F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K weights; T0 bit-identical to separate calls).
  pure subroutine ft_matvec_gate_up_q_dc(hb, hb2, wgate_raw, wup_raw, &
                                         tgate, tup, n_in, n_ff, is_le, x, &
                                         act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
    real(real32), contiguous, intent(out) :: hb(:), hb2(:)
    integer(int8), contiguous, intent(in) :: wgate_raw(:), wup_raw(:)
    integer, intent(in) :: tgate, tup, n_in, n_ff
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:), act_q8_sc(:), act_qk_sc(:)
    integer(int8), contiguous, intent(in) :: act_q8_q(:), act_qk_q(:)
    integer(int32), contiguous, intent(in) :: act_qk_bs(:)
    integer :: n_tot, j, jj

    n_tot = 2 * n_ff
    do concurrent (j = 1:n_tot) default(none) &
        shared(hb, hb2, wgate_raw, wup_raw, tgate, tup, n_in, n_ff, is_le, &
               x, act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs) local(jj)
      if (j <= n_ff) then
        hb(j) = row_dot_quant_any(tgate, wgate_raw, j, n_in, is_le, x, &
                                  act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      else
        jj = j - n_ff
        hb2(jj) = row_dot_quant_any(tup, wup_raw, jj, n_in, is_le, x, &
                                    act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      end if
    end do
  end subroutine ft_matvec_gate_up_q_dc

  !> Multi-token batched F32 matmul (1 <= nb <= FT_PREFILL_TBLK): loads each weight
  !> column W(:, j) ONCE across all nb prompt tokens (bit-identical to ft_matvec_f32_dc).
  pure subroutine ft_matmul_f32_dc(y, w, x, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    real(real32), contiguous, intent(in) :: w(:, :), x(:, :)
    integer, intent(in) :: nb
    integer :: n_in, n_out, n8, j, i, r, t
    real(real32) :: a(0:7, FT_PREFILL_TBLK), w0, w1, w2, w3, w4, w5, w6, w7, wi

    n_in  = size(w, 1)
    n_out = size(w, 2)
    n8    = n_in - mod(n_in, 8)
    do concurrent (j = 1:n_out) default(none) shared(y, w, x, n_in, n8, nb) &
        local(a, w0, w1, w2, w3, w4, w5, w6, w7, wi, i, r, t)
      a(:, 1:nb) = 0.0_real32
      do i = 1, n8, 8
        w0 = w(i + 0, j); w1 = w(i + 1, j); w2 = w(i + 2, j); w3 = w(i + 3, j)
        w4 = w(i + 4, j); w5 = w(i + 5, j); w6 = w(i + 6, j); w7 = w(i + 7, j)
        do t = 1, nb
          a(0, t) = a(0, t) + w0 * x(i + 0, t)
          a(1, t) = a(1, t) + w1 * x(i + 1, t)
          a(2, t) = a(2, t) + w2 * x(i + 2, t)
          a(3, t) = a(3, t) + w3 * x(i + 3, t)
          a(4, t) = a(4, t) + w4 * x(i + 4, t)
          a(5, t) = a(5, t) + w5 * x(i + 5, t)
          a(6, t) = a(6, t) + w6 * x(i + 6, t)
          a(7, t) = a(7, t) + w7 * x(i + 7, t)
        end do
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        wi = w(i, j)
        do t = 1, nb
          a(r, t) = a(r, t) + wi * x(i, t)
        end do
      end do
      do t = 1, nb
        y(j, t) = reduce8_tree(a(:, t))
      end do
    end do
  end subroutine ft_matmul_f32_dc

  !> Multi-token batched F16 matmul (1 <= nb <= FT_PREFILL_TBLK): decodes each F16
  !> weight once via LUT across all nb tokens (bit-identical to ft_matvec_f16_dc).
  pure subroutine ft_matmul_f16_dc(y, w_raw, n_in, n_out, is_le, x, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:, :)
    integer :: j, i, lane, t
    integer(int64) :: row_off, off
    real(real32) :: a(0:7, FT_PREFILL_TBLK), wv

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le, nb) &
        local(row_off, off, a, wv, i, lane, t)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a(:, 1:nb) = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        wv = ft_f16_decode_bytes(w_raw, off, is_le)
        do t = 1, nb
          a(lane, t) = a(lane, t) + wv * x(i, t)
        end do
      end do
      do t = 1, nb
        y(j, t) = reduce8_tree(a(:, t))
      end do
    end do
  end subroutine ft_matmul_f16_dc

  !> Multi-token batched BF16 matmul (1 <= nb <= FT_PREFILL_TBLK).
  pure subroutine ft_matmul_bf16_dc(y, w_raw, n_in, n_out, is_le, x, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:, :)
    integer :: j, i, lane, t
    integer(int64) :: row_off, off
    real(real32) :: a(0:7, FT_PREFILL_TBLK), wv

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le, nb) &
        local(row_off, off, a, wv, i, lane, t)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a(:, 1:nb) = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        wv = ft_bf16_decode_bytes(w_raw, off, is_le)
        do t = 1, nb
          a(lane, t) = a(lane, t) + wv * x(i, t)
        end do
      end do
      do t = 1, nb
        y(j, t) = reduce8_tree(a(:, t))
      end do
    end do
  end subroutine ft_matmul_bf16_dc

  !> Multi-token batched Q8_0 matmul (1 <= nb <= FT_PREFILL_TBLK): loads each Q8_0
  !> weight block ONCE from DRAM across all nb prompt tokens (T0 bit-identical).
  pure subroutine ft_matmul_q8_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_scales(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase, t
    integer(int64) :: row_bytes, row_off, off, qoff
    integer(int32) :: s_b
    real(real32) :: sumf(FT_PREFILL_TBLK), d_w

    n_blocks = n_in / FT_QK8_0
    row_bytes = int(n_blocks, int64) * int(FT_Q8_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le, nb) &
        local(row_off, off, qoff, sumf, d_w, b, l, abase, t, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf(1:nb) = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK8_0
        do t = 1, nb
          s_b = 0_int32
          do l = 1, FT_QK8_0
            s_b = s_b + int(w_raw(qoff + int(l, int64)), int32) * int(act_q(abase + l, t), int32)
          end do
          sumf(t) = sumf(t) + real(s_b, real32) * (d_w * act_scales(b + 1, t))
        end do
      end do
      do t = 1, nb
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q8_0_dc

  !> Multi-token batched Q4_0 matmul (1 <= nb <= FT_PREFILL_TBLK): unpacks each Q4_0
  !> weight block ONCE across all nb prompt tokens (T0 bit-identical).
  pure subroutine ft_matmul_q4_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_scales(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase, t
    integer(int64) :: row_bytes, row_off, off, qoff
    integer(int32) :: ub, wlo(16), whi(16), s_b
    real(real32) :: sumf(FT_PREFILL_TBLK), d_w

    n_blocks = n_in / FT_QK4_0
    row_bytes = int(n_blocks, int64) * int(FT_Q4_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le, nb) &
        local(row_off, off, qoff, sumf, d_w, b, l, abase, t, ub, wlo, whi, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf(1:nb) = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK4_0
        do l = 1, 16
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          wlo(l) = iand(ub, 15_int32) - 8_int32
          whi(l) = ishft(ub, -4) - 8_int32
        end do
        do t = 1, nb
          s_b = 0_int32
          do l = 1, 16
            s_b = s_b + wlo(l) * int(act_q(abase + l, t), int32) + &
                        whi(l) * int(act_q(abase + l + 16, t), int32)
          end do
          sumf(t) = sumf(t) + (real(s_b, real32) * d_w) * act_scales(b + 1, t)
        end do
      end do
      do t = 1, nb
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q4_0_dc

  !> Multi-token batched Q5_0 matmul (1 <= nb <= FT_PREFILL_TBLK): unpacks each Q5_0
  !> weight block ONCE across all nb prompt tokens (T0 bit-identical).
  pure subroutine ft_matmul_q5_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_scales(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase, t
    integer(int64) :: row_bytes, row_off, off, qoff, qh
    integer(int32) :: ub, xh0, xh1, w0(16), w1(16), s0, s1
    real(real32) :: sumf(FT_PREFILL_TBLK), d_w

    n_blocks = n_in / FT_QK5_0
    row_bytes = int(n_blocks, int64) * int(FT_Q5_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le, nb) &
        local(row_off, off, qoff, qh, sumf, d_w, b, l, abase, t, ub, xh0, xh1, w0, w1, s0, s1)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf(1:nb) = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off, is_le)
        qh = ft_decode_u32(w_raw, off + 2_int64, is_le)
        qoff = off + 6_int64
        abase = b * FT_QK5_0
        do l = 0, 15
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          xh0 = ishft(int(iand(ishft(qh, -l), 1_int64), int32), 4)
          xh1 = ishft(int(iand(ishft(qh, -(l + 16)), 1_int64), int32), 4)
          w0(l + 1) = ior(iand(ub, 15_int32), xh0) - 16_int32
          w1(l + 1) = ior(ishft(ub, -4), xh1) - 16_int32
        end do
        do t = 1, nb
          s0 = 0_int32; s1 = 0_int32
          do l = 1, 16
            s0 = s0 + w0(l) * int(act_q(abase + l, t), int32)
            s1 = s1 + w1(l) * int(act_q(abase + l + 16, t), int32)
          end do
          sumf(t) = sumf(t) + (d_w * act_scales(b + 1, t)) * real(s0 + s1, real32)
        end do
      end do
      do t = 1, nb
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q5_0_dc

  !> Multi-token batched Q4_K matmul (1 <= nb <= FT_PREFILL_TBLK): unpacks each
  !> Q4_K superblock's scales and nibbles ONCE across all nb tokens (T0 bit-identical).
  pure subroutine ft_matmul_q4_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, g, blk, l, lane, bs_base, act_base, t
    integer(int64) :: row_bytes, row_off, off, qs_off
    integer(int32) :: sc(0:7), mn(0:7), w0(0:31), w1(0:31)
    integer(int32) :: aux32(0:7, FT_PREFILL_TBLK), s0_8(0:7), s1_8(0:7)
    integer(int32) :: sumi, ub, q0, q1, q2, sc0, sc1
    real(real32) :: sumf(FT_PREFILL_TBLK), sums(0:7, FT_PREFILL_TBLK), d_w, dmin_w, d_a, d, dmin

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, act_bs, n_sb, row_bytes, is_le, nb) &
        local(row_off, off, qs_off, sumf, sums, d_w, dmin_w, d_a, d, dmin, &
              sc, mn, w0, w1, aux32, s0_8, s1_8, sumi, ub, q0, q1, q2, sc0, sc1, &
              b, g, blk, l, lane, bs_base, act_base, t)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums(:, 1:nb) = 0.0_real32
      sumf(1:nb)    = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
        dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        aux32(:, 1:nb) = 0_int32
        do g = 0, 3
          qs_off = off + 16_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(2 * g)
          sc1 = sc(2 * g + 1)
          do l = 0, 31
            ub = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
            w0(l) = iand(ub, 15_int32)
            w1(l) = ishft(ub, -4)
          end do
          do t = 1, nb
            s0_8 = 0_int32; s1_8 = 0_int32
            do blk = 0, 24, 8
              do lane = 0, 7
                l = blk + lane
                s0_8(lane) = s0_8(lane) + w0(l) * int(act_q(act_base + l + 1, t), int32)
                s1_8(lane) = s1_8(lane) + w1(l) * int(act_q(act_base + l + 33, t), int32)
              end do
            end do
            do lane = 0, 7
              aux32(lane, t) = aux32(lane, t) + sc0 * s0_8(lane) + sc1 * s1_8(lane)
            end do
          end do
        end do
        bs_base = b * 16
        do t = 1, nb
          d_a = act_sc(b + 1, t)
          sumi = 0_int32
          do g = 0, 7
            sumi = sumi + (act_bs(bs_base + 2 * g + 1, t) + act_bs(bs_base + 2 * g + 2, t)) * mn(g)
          end do
          d = d_w * d_a
          do lane = 0, 7
            sums(lane, t) = sums(lane, t) + d * real(aux32(lane, t), real32)
          end do
          dmin = dmin_w * d_a
          sumf(t) = sumf(t) - dmin * real(sumi, real32)
        end do
      end do
      do t = 1, nb
        do lane = 0, 7
          sumf(t) = sumf(t) + sums(lane, t)
        end do
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q4_k_dc

  !> Multi-token batched Q5_K matmul (1 <= nb <= FT_PREFILL_TBLK): unpacks each
  !> Q5_K superblock ONCE across all nb tokens (T0 bit-identical).
  pure subroutine ft_matmul_q5_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, g, blk, l, lane, bs_base, act_base, b1, b2, t
    integer(int64) :: row_bytes, row_off, off, qh_off, qs_off
    integer(int32) :: sc(0:7), mn(0:7), w0(0:31), w1(0:31)
    integer(int32) :: aux32(0:7, FT_PREFILL_TBLK), s0_8(0:7), s1_8(0:7)
    integer(int32) :: sumi, ub, qhb, q0, q1, q2, sc0, sc1
    real(real32) :: sumf(FT_PREFILL_TBLK), sums(0:7, FT_PREFILL_TBLK), d_w, dmin_w, d_a, d, dmin

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q5_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, act_bs, n_sb, row_bytes, is_le, nb) &
        local(row_off, off, qh_off, qs_off, sumf, sums, d_w, dmin_w, d_a, d, dmin, &
              sc, mn, w0, w1, aux32, s0_8, s1_8, sumi, ub, qhb, q0, q1, q2, sc0, sc1, &
              b, g, blk, l, lane, bs_base, act_base, b1, b2, t)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums(:, 1:nb) = 0.0_real32
      sumf(1:nb)    = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
        d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
        dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        aux32(:, 1:nb) = 0_int32
        qh_off = off + 16_int64
        do g = 0, 3
          b1 = 2 * g; b2 = 2 * g + 1
          qs_off = off + 48_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(b1); sc1 = sc(b2)
          do l = 0, 31
            ub  = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
            qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
            w0(l) = ior(iand(ub, 15_int32), ishft(iand(ishft(qhb, -b1), 1_int32), 4))
            w1(l) = ior(ishft(ub, -4),      ishft(iand(ishft(qhb, -b2), 1_int32), 4))
          end do
          do t = 1, nb
            s0_8 = 0_int32; s1_8 = 0_int32
            do blk = 0, 24, 8
              do lane = 0, 7
                l = blk + lane
                s0_8(lane) = s0_8(lane) + w0(l) * int(act_q(act_base + l + 1, t), int32)
                s1_8(lane) = s1_8(lane) + w1(l) * int(act_q(act_base + l + 33, t), int32)
              end do
            end do
            do lane = 0, 7
              aux32(lane, t) = aux32(lane, t) + sc0 * s0_8(lane) + sc1 * s1_8(lane)
            end do
          end do
        end do
        bs_base = b * 16
        do t = 1, nb
          d_a = act_sc(b + 1, t)
          sumi = 0_int32
          do g = 0, 7
            sumi = sumi + (act_bs(bs_base + 2 * g + 1, t) + act_bs(bs_base + 2 * g + 2, t)) * mn(g)
          end do
          d = d_w * d_a
          do lane = 0, 7
            sums(lane, t) = sums(lane, t) + d * real(aux32(lane, t), real32)
          end do
          dmin = dmin_w * d_a
          sumf(t) = sumf(t) - dmin * real(sumi, real32)
        end do
      end do
      do t = 1, nb
        do lane = 0, 7
          sumf(t) = sumf(t) + sums(lane, t)
        end do
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q5_k_dc

  !> Multi-token batched Q6_K matmul (1 <= nb <= FT_PREFILL_TBLK): unpacks each
  !> Q6_K superblock ONCE across all nb tokens (T0 bit-identical).
  pure subroutine ft_matmul_q6_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, half, ig, blk, l, lane, act_base, t
    integer(int64) :: row_bytes, row_off, off, ql_off, qh_off, sc_off
    integer(int32) :: aux32(0:7, FT_PREFILL_TBLK), t1(0:7), t2(0:7), t3(0:7), t4(0:7)
    integer(int32) :: w1(0:15), w2(0:15), w3(0:15), w4(0:15)
    integer(int32) :: ql0, ql1, qhb, s0, s2, s4, s6
    real(real32) :: sumf(FT_PREFILL_TBLK), sums(0:7, FT_PREFILL_TBLK), d_w, d

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, n_sb, row_bytes, is_le, nb) &
        local(row_off, off, ql_off, qh_off, sc_off, sumf, sums, d_w, d, &
              aux32, t1, t2, t3, t4, w1, w2, w3, w4, ql0, ql1, qhb, &
              s0, s2, s4, s6, b, half, ig, blk, l, lane, act_base, t)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sums(:, 1:nb) = 0.0_real32
      sumf(1:nb)    = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w = ft_f16_decode_bytes(w_raw, off + 208_int64, is_le)
        aux32(:, 1:nb) = 0_int32
        do half = 0, 1
          ql_off = off + int(64 * half, int64)
          qh_off = off + 128_int64 + int(32 * half, int64)
          sc_off = off + 192_int64 + int(8 * half, int64)
          act_base = b * FT_QK_K + 128 * half
          do ig = 0, 1
            s0 = int(w_raw(sc_off + int(ig + 0, int64)), int32)
            s2 = int(w_raw(sc_off + int(ig + 2, int64)), int32)
            s4 = int(w_raw(sc_off + int(ig + 4, int64)), int32)
            s6 = int(w_raw(sc_off + int(ig + 6, int64)), int32)
            do l = 0, 15
              ql0 = iand(int(w_raw(ql_off + int(16 * ig + l, int64)), int32), 255_int32)
              ql1 = iand(int(w_raw(ql_off + int(16 * ig + l + 32, int64)), int32), 255_int32)
              qhb = iand(int(w_raw(qh_off + int(16 * ig + l, int64)), int32), 255_int32)
              w1(l) = ior(iand(ql0, 15_int32), ishft(iand(qhb, 3_int32), 4)) - 32_int32
              w2(l) = ior(iand(ql1, 15_int32), ishft(iand(ishft(qhb, -2), 3_int32), 4)) - 32_int32
              w3(l) = ior(ishft(ql0, -4),      ishft(iand(ishft(qhb, -4), 3_int32), 4)) - 32_int32
              w4(l) = ior(ishft(ql1, -4),      ishft(iand(ishft(qhb, -6), 3_int32), 4)) - 32_int32
            end do
            do t = 1, nb
              t1 = 0_int32; t2 = 0_int32; t3 = 0_int32; t4 = 0_int32
              do blk = 0, 8, 8
                do lane = 0, 7
                  l = 16 * ig + blk + lane
                  t1(lane) = t1(lane) + w1(blk + lane) * int(act_q(act_base + l + 1, t), int32)
                  t2(lane) = t2(lane) + w2(blk + lane) * int(act_q(act_base + l + 33, t), int32)
                  t3(lane) = t3(lane) + w3(blk + lane) * int(act_q(act_base + l + 65, t), int32)
                  t4(lane) = t4(lane) + w4(blk + lane) * int(act_q(act_base + l + 97, t), int32)
                end do
              end do
              do lane = 0, 7
                aux32(lane, t) = aux32(lane, t) + s0 * t1(lane) + s2 * t2(lane) + &
                                                  s4 * t3(lane) + s6 * t4(lane)
              end do
            end do
          end do
        end do
        do t = 1, nb
          d = d_w * act_sc(b + 1, t)
          do lane = 0, 7
            sums(lane, t) = sums(lane, t) + d * real(aux32(lane, t), real32)
          end do
        end do
      end do
      do t = 1, nb
        do lane = 0, 7
          sumf(t) = sumf(t) + sums(lane, t)
        end do
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q6_k_dc

end module ft_kernels_par
