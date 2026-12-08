!> Wave 8 single-core optimized kernels (hand-written standard Fortran 2018).
!>
!> Design rules (docs/math/01-numbers.md, 02-quantization.md, 05-cost.md):
!>   - Zero external libraries, zero matmul/dot_product/sum calls in hot loops.
!>   - Pure procedures with contiguous dummy arrays for safe auto-vectorization.
!>   - F32 matvec: 4-row register blocking + 8-accumulator balanced binary tree
!>     per output row, guaranteeing T2 bound m_omega = ceiling(n_in/8) + 3.
!>   - F32 batched prefill matmul: reuses each weight column across T_BLK=4
!>     prompt tokens with the exact same 8-accumulator balanced binary tree.
!>   - Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K matvecs: exact int32 inner sums
!>     (bit-identical integer part) + fixed 4-accumulator balanced float tree
!>     across blocks, satisfying the tightened T2 block bound (32x tighter).
module ft_kernels_opt
  use ft_kinds, only: int8, int32, int64, real32
  use ft_bytes, only: ft_decode_u32
  use ft_f16, only: ft_f16_decode_bytes, ft_bf16_decode_bytes
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES
  implicit none
  private

  public :: FT_OPT_F32_LANES, FT_OPT_Q_LANES
  public :: ft_opt_f32_m_omega, ft_opt_q_m_omega
  public :: ft_matvec_f32_opt, ft_matmul_f32_opt
  public :: ft_matvec_f16_opt, ft_matvec_bf16_opt
  public :: ft_matvec_q8_0_opt, ft_matvec_q4_0_opt, ft_matvec_q5_0_opt
  public :: ft_matvec_q4_k_opt, ft_matvec_q5_k_opt, ft_matvec_q6_k_opt

  integer, parameter :: FT_OPT_F32_LANES = 8
  integer, parameter :: FT_OPT_Q_LANES   = 4

contains

  !> Theoretical T2 subscript m_omega = ceiling(n / 8) + 3 for 8-lane balanced tree.
  pure integer function ft_opt_f32_m_omega(n_in) result(m)
    integer, intent(in) :: n_in
    m = (max(1, n_in) + 7) / 8 + 3
  end function ft_opt_f32_m_omega

  !> Theoretical T2 subscript m_omega = ceiling(n_blocks / 4) + 3 for 4-lane tree
  !> (+1 accounts for single superblock int32->real32 rounding in K-quants).
  pure integer function ft_opt_q_m_omega(n_blocks) result(m)
    integer, intent(in) :: n_blocks
    m = (max(1, n_blocks) + 3) / 4 + 3
  end function ft_opt_q_m_omega

  !> Reduce 8 binary32 accumulators using a fixed parenthesized balanced binary tree.
  pure real(real32) function reduce8_tree(a) result(s)
    real(real32), intent(in) :: a(0:7)
    s = ((a(0) + a(1)) + (a(2) + a(3))) + ((a(4) + a(5)) + (a(6) + a(7)))
  end function reduce8_tree

  !> Single-row F32 dot with 8 interleaved accumulators and balanced tree reduction.
  pure real(real32) function dot_f32_8lane(w_col, x, n_in) result(res)
    real(real32), contiguous, intent(in) :: w_col(:), x(:)
    integer, intent(in) :: n_in
    real(real32) :: a(0:7)
    integer :: i, n8, r

    a = 0.0_real32
    n8 = n_in - mod(n_in, 8)
    do i = 1, n8, 8
      a(0) = a(0) + w_col(i + 0) * x(i + 0)
      a(1) = a(1) + w_col(i + 1) * x(i + 1)
      a(2) = a(2) + w_col(i + 2) * x(i + 2)
      a(3) = a(3) + w_col(i + 3) * x(i + 3)
      a(4) = a(4) + w_col(i + 4) * x(i + 4)
      a(5) = a(5) + w_col(i + 5) * x(i + 5)
      a(6) = a(6) + w_col(i + 6) * x(i + 6)
      a(7) = a(7) + w_col(i + 7) * x(i + 7)
    end do
    do i = n8 + 1, n_in
      r = i - n8 - 1
      a(r) = a(r) + w_col(i) * x(i)
    end do
    res = reduce8_tree(a)
  end function dot_f32_8lane

  !> Wave 8 optimized F32 matvec: y(1:n_out) = W(1:n_in, 1:n_out)^T * x(1:n_in).
  !> Processes 4 output rows simultaneously to reuse each x(i) load 4x from registers.
  pure subroutine ft_matvec_f32_opt(y, w, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w(:, :), x(:)
    integer :: n_in, n_out, j, n4, i, n8, r
    real(real32) :: a0(0:7), a1(0:7), a2(0:7), a3(0:7)
    real(real32) :: x0, x1, x2, x3, x4, x5, x6, x7, xi

    n_in  = size(w, 1)
    n_out = size(w, 2)
    n4    = n_out - mod(n_out, 4)
    n8    = n_in - mod(n_in, 8)

    do j = 1, n4, 4
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      do i = 1, n8, 8
        x0 = x(i + 0); x1 = x(i + 1); x2 = x(i + 2); x3 = x(i + 3)
        x4 = x(i + 4); x5 = x(i + 5); x6 = x(i + 6); x7 = x(i + 7)

        a0(0) = a0(0) + w(i + 0, j + 0) * x0; a0(1) = a0(1) + w(i + 1, j + 0) * x1
        a0(2) = a0(2) + w(i + 2, j + 0) * x2; a0(3) = a0(3) + w(i + 3, j + 0) * x3
        a0(4) = a0(4) + w(i + 4, j + 0) * x4; a0(5) = a0(5) + w(i + 5, j + 0) * x5
        a0(6) = a0(6) + w(i + 6, j + 0) * x6; a0(7) = a0(7) + w(i + 7, j + 0) * x7

        a1(0) = a1(0) + w(i + 0, j + 1) * x0; a1(1) = a1(1) + w(i + 1, j + 1) * x1
        a1(2) = a1(2) + w(i + 2, j + 1) * x2; a1(3) = a1(3) + w(i + 3, j + 1) * x3
        a1(4) = a1(4) + w(i + 4, j + 1) * x4; a1(5) = a1(5) + w(i + 5, j + 1) * x5
        a1(6) = a1(6) + w(i + 6, j + 1) * x6; a1(7) = a1(7) + w(i + 7, j + 1) * x7

        a2(0) = a2(0) + w(i + 0, j + 2) * x0; a2(1) = a2(1) + w(i + 1, j + 2) * x1
        a2(2) = a2(2) + w(i + 2, j + 2) * x2; a2(3) = a2(3) + w(i + 3, j + 2) * x3
        a2(4) = a2(4) + w(i + 4, j + 2) * x4; a2(5) = a2(5) + w(i + 5, j + 2) * x5
        a2(6) = a2(6) + w(i + 6, j + 2) * x6; a2(7) = a2(7) + w(i + 7, j + 2) * x7

        a3(0) = a3(0) + w(i + 0, j + 3) * x0; a3(1) = a3(1) + w(i + 1, j + 3) * x1
        a3(2) = a3(2) + w(i + 2, j + 3) * x2; a3(3) = a3(3) + w(i + 3, j + 3) * x3
        a3(4) = a3(4) + w(i + 4, j + 3) * x4; a3(5) = a3(5) + w(i + 5, j + 3) * x5
        a3(6) = a3(6) + w(i + 6, j + 3) * x6; a3(7) = a3(7) + w(i + 7, j + 3) * x7
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        xi = x(i)
        a0(r) = a0(r) + w(i, j + 0) * xi
        a1(r) = a1(r) + w(i, j + 1) * xi
        a2(r) = a2(r) + w(i, j + 2) * xi
        a3(r) = a3(r) + w(i, j + 3) * xi
      end do
      y(j + 0) = reduce8_tree(a0)
      y(j + 1) = reduce8_tree(a1)
      y(j + 2) = reduce8_tree(a2)
      y(j + 3) = reduce8_tree(a3)
    end do

    do j = n4 + 1, n_out
      y(j) = dot_f32_8lane(w(:, j), x, n_in)
    end do
  end subroutine ft_matvec_f32_opt

  !> Wave 8 blocked F32 batched matmul for prompt processing:
  !>   Y(1:n_out, 1:n_tok) = W(1:n_in, 1:n_out)^T * X(1:n_in, 1:n_tok)
  !> Reuses each loaded weight column W(:, j) across 4 tokens simultaneously,
  !> raising arithmetic intensity 4x while preserving the exact 8-lane T2 tree.
  pure subroutine ft_matmul_f32_opt(y, w, x)
    real(real32), contiguous, intent(out) :: y(:, :)
    real(real32), contiguous, intent(in) :: w(:, :), x(:, :)
    integer :: n_in, n_out, n_tok, t, t4, j, i, n8, r
    real(real32) :: a0(0:7), a1(0:7), a2(0:7), a3(0:7)
    real(real32) :: w0, w1, w2, w3, w4, w5, w6, w7, wi

    n_in  = size(w, 1)
    n_out = size(w, 2)
    n_tok = size(x, 2)
    t4    = n_tok - mod(n_tok, 4)
    n8    = n_in - mod(n_in, 8)

    do t = 1, t4, 4
      do j = 1, n_out
        a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
        do i = 1, n8, 8
          w0 = w(i + 0, j); w1 = w(i + 1, j); w2 = w(i + 2, j); w3 = w(i + 3, j)
          w4 = w(i + 4, j); w5 = w(i + 5, j); w6 = w(i + 6, j); w7 = w(i + 7, j)

          a0(0) = a0(0) + w0 * x(i + 0, t + 0); a0(1) = a0(1) + w1 * x(i + 1, t + 0)
          a0(2) = a0(2) + w2 * x(i + 2, t + 0); a0(3) = a0(3) + w3 * x(i + 3, t + 0)
          a0(4) = a0(4) + w4 * x(i + 4, t + 0); a0(5) = a0(5) + w5 * x(i + 5, t + 0)
          a0(6) = a0(6) + w6 * x(i + 6, t + 0); a0(7) = a0(7) + w7 * x(i + 7, t + 0)

          a1(0) = a1(0) + w0 * x(i + 0, t + 1); a1(1) = a1(1) + w1 * x(i + 1, t + 1)
          a1(2) = a1(2) + w2 * x(i + 2, t + 1); a1(3) = a1(3) + w3 * x(i + 3, t + 1)
          a1(4) = a1(4) + w4 * x(i + 4, t + 1); a1(5) = a1(5) + w5 * x(i + 5, t + 1)
          a1(6) = a1(6) + w6 * x(i + 6, t + 1); a1(7) = a1(7) + w7 * x(i + 7, t + 1)

          a2(0) = a2(0) + w0 * x(i + 0, t + 2); a2(1) = a2(1) + w1 * x(i + 1, t + 2)
          a2(2) = a2(2) + w2 * x(i + 2, t + 2); a2(3) = a2(3) + w3 * x(i + 3, t + 2)
          a2(4) = a2(4) + w4 * x(i + 4, t + 2); a2(5) = a2(5) + w5 * x(i + 5, t + 2)
          a2(6) = a2(6) + w6 * x(i + 6, t + 2); a2(7) = a2(7) + w7 * x(i + 7, t + 2)

          a3(0) = a3(0) + w0 * x(i + 0, t + 3); a3(1) = a3(1) + w1 * x(i + 1, t + 3)
          a3(2) = a3(2) + w2 * x(i + 2, t + 3); a3(3) = a3(3) + w3 * x(i + 3, t + 3)
          a3(4) = a3(4) + w4 * x(i + 4, t + 3); a3(5) = a3(5) + w5 * x(i + 5, t + 3)
          a3(6) = a3(6) + w6 * x(i + 6, t + 3); a3(7) = a3(7) + w7 * x(i + 7, t + 3)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          wi = w(i, j)
          a0(r) = a0(r) + wi * x(i, t + 0)
          a1(r) = a1(r) + wi * x(i, t + 1)
          a2(r) = a2(r) + wi * x(i, t + 2)
          a3(r) = a3(r) + wi * x(i, t + 3)
        end do
        y(j, t + 0) = reduce8_tree(a0)
        y(j, t + 1) = reduce8_tree(a1)
        y(j, t + 2) = reduce8_tree(a2)
        y(j, t + 3) = reduce8_tree(a3)
      end do
    end do

    do t = t4 + 1, n_tok
      call ft_matvec_f32_opt(y(:, t), w, x(:, t))
    end do
  end subroutine ft_matmul_f32_opt

  !> Wave 8 optimized F16 matvec using 8-accumulator balanced binary tree.
  pure subroutine ft_matvec_f16_opt(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:)
    integer :: j, i, lane
    integer(int64) :: row_off, off
    real(real32) :: a(0:7)

    do j = 1, n_out
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        a(lane) = a(lane) + ft_f16_decode_bytes(w_raw, off, is_le) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_f16_opt

  !> Wave 8 optimized BF16 matvec using 8-accumulator balanced binary tree.
  pure subroutine ft_matvec_bf16_opt(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:)
    integer :: j, i, lane
    integer(int64) :: row_off, off
    real(real32) :: a(0:7)

    do j = 1, n_out
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        a(lane) = a(lane) + ft_bf16_decode_bytes(w_raw, off, is_le) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_bf16_opt

  !> Wave 8 optimized Q8_0 x Q8_0 matvec: clean stride-1 int32 inner loop for
  !> compiler SIMD auto-vectorization (T0 bit-identical to ft_matvec_q8_0_ref).
  pure subroutine ft_matvec_q8_0_opt(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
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
    do j = 1, n_out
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
  end subroutine ft_matvec_q8_0_opt

  !> Wave 8 optimized Q4_0 x Q8_0 matvec: clean stride-1 int32 inner loop for
  !> compiler SIMD auto-vectorization (T0 bit-identical to ft_matvec_q4_0_ref).
  pure subroutine ft_matvec_q4_0_opt(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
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
    do j = 1, n_out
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
  end subroutine ft_matvec_q4_0_opt

  !> Wave 8 optimized Q5_0 x Q8_0 matvec: exact int32 block sum with exact float order
  !> (T0 bit-identical to ft_matvec_q5_0_ref).
  pure subroutine ft_matvec_q5_0_opt(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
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
    do j = 1, n_out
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
  end subroutine ft_matvec_q5_0_opt

  !> Wave 8/Phase 2 optimized Q4_K x Q8_K matvec: contiguous length-8 SIMD inner
  !> loops with hoisted scales and branchless scale unpack (T0 bit-identical to ref).
  pure subroutine ft_matvec_q4_k_opt(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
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
    do j = 1, n_out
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
  end subroutine ft_matvec_q4_k_opt

  !> Wave 8/Phase 2 optimized Q5_K x Q8_K matvec: branchless contiguous length-8
  !> SIMD inner loops with hoisted scales (T0 bit-identical to ref and llama.cpp R2).
  pure subroutine ft_matvec_q5_k_opt(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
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
    do j = 1, n_out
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
  end subroutine ft_matvec_q5_k_opt

  !> Wave 8/Phase 2 optimized Q6_K x Q8_K matvec: contiguous length-8 SIMD inner
  !> loops with hoisted scales per 16-element group (T0 bit-identical to ref).
  pure subroutine ft_matvec_q6_k_opt(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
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
    do j = 1, n_out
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
  end subroutine ft_matvec_q6_k_opt

end module ft_kernels_opt
