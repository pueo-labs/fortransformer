!> Wave 7 reference K-quant kernels (K2, K5, K6) for Q4_K, Q5_K, Q6_K and Q8_K.
!>
!> Reference semantics match pinned llama.cpp b13043 (commit 6606b17d) generic R2:
!>   - Raw byte storage with explicit offset arithmetic (no sequence derived types).
!>   - Explicit sequential loops only (zero matmul/dot_product/sum intrinsics).
!>   - Q8_K activation quantization: ggml-quants.c:2784-2815, signed extreme x_m,
!>     binary32 rounding (ties-to-even), binary32 scale d, 16 int32 bsums of 16 quants.
!>   - Exact 8-lane int32 accumulators (all lanes < 2**24, exact in binary32) and
!>     exact float-step order from Issue #21 (quants.c:735-940):
!>       per superblock: sums(l) += d * aux32(l); sumf -= dmin * sumi
!>       after last superblock: sumf += sums(0..7) in ascending lane order.
module ft_kquants_ref
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32
  use ft_bytes, only: ft_i8_from_u8
  use ft_f16, only: ft_f16_decode_bytes, ft_f16_encode_bytes
  implicit none
  private

  public :: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES
  public :: ft_get_scale_min_k4
  public :: ft_quantize_q8_k_ref, ft_quantize_q8_k_block
  public :: ft_dequant_q4_k_row_ref, ft_dequant_q5_k_row_ref, ft_dequant_q6_k_row_ref
  public :: ft_pack_q4_k_block_ref, ft_pack_q5_k_block_ref, ft_pack_q6_k_block_ref
  public :: ft_vec_dot_q4_k_q8_k_ref, ft_vec_dot_q5_k_q8_k_ref, ft_vec_dot_q6_k_q8_k_ref
  public :: ft_matvec_q4_k_ref, ft_matvec_q5_k_ref, ft_matvec_q6_k_ref

  integer, parameter :: FT_QK_K       = 256
  integer, parameter :: FT_Q4_K_BYTES = 144 ! 2 d + 2 dmin + 12 scales + 128 qs
  integer, parameter :: FT_Q5_K_BYTES = 176 ! 2 d + 2 dmin + 12 scales + 32 qh + 128 qs
  integer, parameter :: FT_Q6_K_BYTES = 210 ! 128 ql + 64 qh + 16 scales + 2 d (last!)

contains

  !> Unpack 6-bit scale and 6-bit min for sub-block k0 in 0..7 (ggml-quants.c:889-895).
  pure subroutine ft_get_scale_min_k4(k0, raw, sc_off, sc, mn)
    integer, intent(in) :: k0
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: sc_off
    integer(int32), intent(out) :: sc, mn
    integer(int32) :: q_k, q_k4, q_km4

    if (k0 < 4) then
      q_k  = iand(int(raw(sc_off + int(k0, int64)), int32), 255_int32)
      q_k4 = iand(int(raw(sc_off + int(k0 + 4, int64)), int32), 255_int32)
      sc = iand(q_k, 63_int32)
      mn = iand(q_k4, 63_int32)
    else
      q_k   = iand(int(raw(sc_off + int(k0, int64)), int32), 255_int32)
      q_k4  = iand(int(raw(sc_off + int(k0 + 4, int64)), int32), 255_int32)
      q_km4 = iand(int(raw(sc_off + int(k0 - 4, int64)), int32), 255_int32)
      sc = ior(iand(q_k4, 15_int32), ishft(ishft(q_km4, -6), 4))
      mn = ior(ishft(q_k4, -4), ishft(ishft(q_k, -6), 4))
    end if
  end subroutine ft_get_scale_min_k4

  !> K5: Quantize activations x(1:n_elem) to Q8_K matching quantize_row_q8_K_ref
  !> (ggml/src/ggml-quants.c:2784-2815):
  !>   signed extreme x_m, iscale = -127/x_m, d = 1/iscale (binary32),
  !>   q = min(127, int(ieee_rint(iscale * x))), 16 bsums of 16 quants.
  pure subroutine ft_quantize_q8_k_ref(x, n_elem, q_scales, q_vals, q_bsums)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n_elem
    real(real32), contiguous, intent(out) :: q_scales(:)
    integer(int8), contiguous, intent(out) :: q_vals(:)
    integer(int32), contiguous, intent(out) :: q_bsums(:)
    integer :: n_sb, b, k, base, bs_base
    real(real32) :: amax, xm, av

    n_sb = n_elem / FT_QK_K
    do b = 1, n_sb
      base = (b - 1) * FT_QK_K
      bs_base = (b - 1) * 16
      amax = 0.0_real32
      xm = 0.0_real32
      do k = 1, FT_QK_K
        av = abs(x(base + k))
        if (av > amax) then
          amax = av
          xm = x(base + k)
        end if
      end do

      call ft_quantize_q8_k_block(x(base+1:base+FT_QK_K), xm, q_scales(b), &
                                q_vals(base+1:base+FT_QK_K), q_bsums(bs_base+1:bs_base+16))
    end do
  end subroutine ft_quantize_q8_k_ref

  !> Finish a Q8_K block after selecting the first signed extreme xm.
  !> The reference and fused RMSNorm paths must use the same scale and rounding.
  pure subroutine ft_quantize_q8_k_block(x, xm, scale, q, bsums)
    real(real32), intent(in) :: x(FT_QK_K), xm
    real(real32), intent(out) :: scale
    integer(int8), intent(out) :: q(FT_QK_K)
    integer(int32), intent(out) :: bsums(16)
    real(real32), parameter :: bias = 1.5_real32 * 2.0_real32**23
    integer(int32), parameter :: bias_bits = transfer(bias, 0_int32)
    real(real32) :: iscale, scaled
    integer :: k, g, j
    integer(int32) :: iv, gsum

    ! At or below 127 * 2**(-128), -127/xm overflows binary32.
    if (abs(xm) <= 31.75_real32 * tiny(1.0_real32) .or. .not. ieee_is_finite(xm)) then
      scale = 0.0_real32
      q = 0_int8
      bsums = 0_int32
      return
    end if
    iscale = -127.0_real32 / xm
    scale = 1.0_real32 / iscale
    do g = 1, 16
      gsum = 0_int32
      do j = 1, 16
        k = (g - 1) * 16 + j
        iv = 0_int32
        if (ieee_is_finite(x(k))) then
          ! Clamp the rounded product before adding the bias. Throughout
          ! [bias-128,bias+127] adjacent binary32 encodings are one unit
          ! apart. The addition rounds in the active mode, including ties
          ! to even under round-to-nearest. Subtract the encoding of zero.
          scaled = max(-128.0_real32, min(127.0_real32, iscale * x(k)))
          iv = transfer(bias + scaled, 0_int32) - bias_bits
        end if
        q(k) = int(iv, int8)
        gsum = gsum + iv
      end do
      bsums(g) = gsum
    end do
  end subroutine ft_quantize_q8_k_block

  !> K2: Decode one Q4_K row (multiple of 256 elements) from raw bytes at 1-based row_off.
  pure subroutine ft_dequant_q4_k_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: n_sb, b, g, l, base
    integer(int32) :: sc0, mn0, sc1, mn1, ub
    integer(int64) :: off, qs_off
    real(real32) :: d, dmin, d1, m1, d2, m2

    n_sb = n_elem / FT_QK_K
    do b = 0, n_sb - 1
      off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
      d    = ft_f16_decode_bytes(raw, off, is_le)
      dmin = ft_f16_decode_bytes(raw, off + 2_int64, is_le)
      do g = 0, 3
        call ft_get_scale_min_k4(2 * g,     raw, off + 4_int64, sc0, mn0)
        call ft_get_scale_min_k4(2 * g + 1, raw, off + 4_int64, sc1, mn1)
        d1 = d * real(sc0, real32); m1 = dmin * real(mn0, real32)
        d2 = d * real(sc1, real32); m2 = dmin * real(mn1, real32)
        qs_off = off + 16_int64 + int(32 * g, int64)
        base = b * FT_QK_K + 64 * g
        do l = 0, 31
          ub = iand(int(raw(qs_off + int(l, int64)), int32), 255_int32)
          out(base + l + 1)      = d1 * real(iand(ub, 15_int32), real32) - m1
          out(base + l + 32 + 1) = d2 * real(ishft(ub, -4), real32) - m2
        end do
      end do
    end do
  end subroutine ft_dequant_q4_k_row_ref

  !> K2: Decode one Q5_K row (multiple of 256 elements) from raw bytes at 1-based row_off.
  pure subroutine ft_dequant_q5_k_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: n_sb, b, g, l, base
    integer(int32) :: sc0, mn0, sc1, mn1, ub, qhb, u1, u2, q0, q1
    integer(int64) :: off, qh_off, qs_off
    real(real32) :: d, dmin, d1, m1, d2, m2

    n_sb = n_elem / FT_QK_K
    do b = 0, n_sb - 1
      off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
      d    = ft_f16_decode_bytes(raw, off, is_le)
      dmin = ft_f16_decode_bytes(raw, off + 2_int64, is_le)
      qh_off = off + 16_int64
      do g = 0, 3
        call ft_get_scale_min_k4(2 * g,     raw, off + 4_int64, sc0, mn0)
        call ft_get_scale_min_k4(2 * g + 1, raw, off + 4_int64, sc1, mn1)
        d1 = d * real(sc0, real32); m1 = dmin * real(mn0, real32)
        d2 = d * real(sc1, real32); m2 = dmin * real(mn1, real32)
        u1 = ishft(1_int32, 2 * g)
        u2 = ishft(2_int32, 2 * g)
        qs_off = off + 48_int64 + int(32 * g, int64)
        base = b * FT_QK_K + 64 * g
        do l = 0, 31
          ub  = iand(int(raw(qs_off + int(l, int64)), int32), 255_int32)
          qhb = iand(int(raw(qh_off + int(l, int64)), int32), 255_int32)
          q0 = iand(ub, 15_int32)
          if (iand(qhb, u1) /= 0_int32) q0 = q0 + 16_int32
          q1 = ishft(ub, -4)
          if (iand(qhb, u2) /= 0_int32) q1 = q1 + 16_int32
          out(base + l + 1)      = d1 * real(q0, real32) - m1
          out(base + l + 32 + 1) = d2 * real(q1, real32) - m2
        end do
      end do
    end do
  end subroutine ft_dequant_q5_k_row_ref

  !> K2: Decode one Q6_K row (multiple of 256 elements) from raw bytes at 1-based row_off.
  !> Scale d is stored in the LAST 2 bytes (off + 208..209, ggml-common.h:367).
  pure subroutine ft_dequant_q6_k_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: n_sb, b, half, l, is_grp, base
    integer(int32) :: ql0, ql1, qhb, q1, q2, q3, q4, s0, s2, s4, s6
    integer(int64) :: off, ql_off, qh_off, sc_off
    real(real32) :: d

    n_sb = n_elem / FT_QK_K
    do b = 0, n_sb - 1
      off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off + 208_int64, is_le)
      do half = 0, 1
        ql_off = off + int(64 * half, int64)
        qh_off = off + 128_int64 + int(32 * half, int64)
        sc_off = off + 192_int64 + int(8 * half, int64)
        base = b * FT_QK_K + 128 * half
        do l = 0, 31
          is_grp = ishft(l, -4) ! l / 16 in {0, 1}
          ql0 = iand(int(raw(ql_off + int(l, int64)), int32), 255_int32)
          ql1 = iand(int(raw(ql_off + int(l + 32, int64)), int32), 255_int32)
          qhb = iand(int(raw(qh_off + int(l, int64)), int32), 255_int32)

          q1 = ior(iand(ql0, 15_int32), ishft(iand(qhb, 3_int32), 4)) - 32_int32
          q2 = ior(iand(ql1, 15_int32), ishft(iand(ishft(qhb, -2), 3_int32), 4)) - 32_int32
          q3 = ior(ishft(ql0, -4),      ishft(iand(ishft(qhb, -4), 3_int32), 4)) - 32_int32
          q4 = ior(ishft(ql1, -4),      ishft(iand(ishft(qhb, -6), 3_int32), 4)) - 32_int32

          s0 = int(raw(sc_off + int(is_grp + 0, int64)), int32)
          s2 = int(raw(sc_off + int(is_grp + 2, int64)), int32)
          s4 = int(raw(sc_off + int(is_grp + 4, int64)), int32)
          s6 = int(raw(sc_off + int(is_grp + 6, int64)), int32)

          out(base + l + 1)      = d * real(s0, real32) * real(q1, real32)
          out(base + l + 32 + 1) = d * real(s2, real32) * real(q2, real32)
          out(base + l + 64 + 1) = d * real(s4, real32) * real(q3, real32)
          out(base + l + 96 + 1) = d * real(s6, real32) * real(q4, real32)
        end do
      end do
    end do
  end subroutine ft_dequant_q6_k_row_ref

  !> K6: Fused Q4_K x Q8_K dot product with exact 8-lane int32 accumulators and
  !> exact Issue #21 float-step order (ggml/src/ggml-cpu/quants.c:735-808):
  !>   per superblock: sums(l) += d * aux32(l); sumf -= dmin * sumi
  !>   after last superblock: sumf += sums(0..7) in ascending lane order.
  pure function ft_vec_dot_q4_k_q8_k_ref(w_raw, row_off, act_sc, act_q, act_bs, &
                                         n_elem, is_le) result(sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    real(real32) :: sumf, sums(0:7), d_w, dmin_w, d_a, d, dmin
    integer(int32) :: sc(0:7), mn(0:7), aux32(0:7), sumi, ub, q0, q1, p0, p1
    integer :: n_sb, b, g, l, lane, bs_base, act_base
    integer(int64) :: off, qs_off

    n_sb = n_elem / FT_QK_K
    sums = 0.0_real32
    sumf = 0.0_real32

    do b = 0, n_sb - 1
      off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
      d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
      dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
      d_a    = act_sc(b + 1)

      do g = 0, 7
        call ft_get_scale_min_k4(g, w_raw, off + 4_int64, sc(g), mn(g))
      end do

      ! Block-sum identity minimum term: sumi = sum_{j=0..15} bsums(j) * mins(j/2)
      bs_base = b * 16
      sumi = 0_int32
      do g = 0, 15
        sumi = sumi + act_bs(bs_base + g + 1) * mn(ishft(g, -1))
      end do

      aux32 = 0_int32
      do g = 0, 3
        qs_off = off + 16_int64 + int(32 * g, int64)
        act_base = b * FT_QK_K + 64 * g
        do l = 0, 31
          lane = iand(l, 7)
          ub = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
          q0 = iand(ub, 15_int32)
          q1 = ishft(ub, -4)
          p0 = int(act_q(act_base + l + 1), int32)
          p1 = int(act_q(act_base + l + 32 + 1), int32)
          aux32(lane) = aux32(lane) + sc(2 * g) * (q0 * p0) + sc(2 * g + 1) * (q1 * p1)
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
  end function ft_vec_dot_q4_k_q8_k_ref

  !> K6: Fused Q5_K x Q8_K dot product with exact 8-lane int32 accumulators and
  !> exact Issue #21 float-step order (ggml/src/ggml-cpu/quants.c:810-888).
  pure function ft_vec_dot_q5_k_q8_k_ref(w_raw, row_off, act_sc, act_q, act_bs, &
                                         n_elem, is_le) result(sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    real(real32) :: sumf, sums(0:7), d_w, dmin_w, d_a, d, dmin
    integer(int32) :: sc(0:7), mn(0:7), aux32(0:7), sumi, ub, qhb, u1, u2, q0, q1, p0, p1
    integer :: n_sb, b, g, l, lane, bs_base, act_base
    integer(int64) :: off, qh_off, qs_off

    n_sb = n_elem / FT_QK_K
    sums = 0.0_real32
    sumf = 0.0_real32

    do b = 0, n_sb - 1
      off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
      d_w    = ft_f16_decode_bytes(w_raw, off, is_le)
      dmin_w = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
      d_a    = act_sc(b + 1)

      do g = 0, 7
        call ft_get_scale_min_k4(g, w_raw, off + 4_int64, sc(g), mn(g))
      end do

      bs_base = b * 16
      sumi = 0_int32
      do g = 0, 15
        sumi = sumi + act_bs(bs_base + g + 1) * mn(ishft(g, -1))
      end do

      aux32 = 0_int32
      qh_off = off + 16_int64
      do g = 0, 3
        u1 = ishft(1_int32, 2 * g)
        u2 = ishft(2_int32, 2 * g)
        qs_off = off + 48_int64 + int(32 * g, int64)
        act_base = b * FT_QK_K + 64 * g
        do l = 0, 31
          lane = iand(l, 7)
          ub  = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
          qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
          q0 = iand(ub, 15_int32)
          if (iand(qhb, u1) /= 0_int32) q0 = q0 + 16_int32
          q1 = ishft(ub, -4)
          if (iand(qhb, u2) /= 0_int32) q1 = q1 + 16_int32
          p0 = int(act_q(act_base + l + 1), int32)
          p1 = int(act_q(act_base + l + 32 + 1), int32)
          aux32(lane) = aux32(lane) + sc(2 * g) * (q0 * p0) + sc(2 * g + 1) * (q1 * p1)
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
  end function ft_vec_dot_q5_k_q8_k_ref

  !> K6: Fused Q6_K x Q8_K dot product with exact 8-lane int32 accumulators
  !> (every lane <= 16,646,144 < 2**24, exact in binary32, quants.c:890-940).
  pure function ft_vec_dot_q6_k_q8_k_ref(w_raw, row_off, act_sc, act_q, n_elem, is_le) result(sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    real(real32) :: sumf, sums(0:7), d_w, d_a, d
    integer(int32) :: aux32(0:7), ql0, ql1, qhb, q1, q2, q3, q4
    integer(int32) :: s0, s2, s4, s6, p1, p2, p3, p4
    integer :: n_sb, b, half, l, is_grp, lane, act_base
    integer(int64) :: off, ql_off, qh_off, sc_off

    n_sb = n_elem / FT_QK_K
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
        do l = 0, 31
          lane = iand(l, 7)
          is_grp = ishft(l, -4)
          ql0 = iand(int(w_raw(ql_off + int(l, int64)), int32), 255_int32)
          ql1 = iand(int(w_raw(ql_off + int(l + 32, int64)), int32), 255_int32)
          qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)

          q1 = ior(iand(ql0, 15_int32), ishft(iand(qhb, 3_int32), 4)) - 32_int32
          q2 = ior(iand(ql1, 15_int32), ishft(iand(ishft(qhb, -2), 3_int32), 4)) - 32_int32
          q3 = ior(ishft(ql0, -4),      ishft(iand(ishft(qhb, -4), 3_int32), 4)) - 32_int32
          q4 = ior(ishft(ql1, -4),      ishft(iand(ishft(qhb, -6), 3_int32), 4)) - 32_int32

          s0 = int(w_raw(sc_off + int(is_grp + 0, int64)), int32)
          s2 = int(w_raw(sc_off + int(is_grp + 2, int64)), int32)
          s4 = int(w_raw(sc_off + int(is_grp + 4, int64)), int32)
          s6 = int(w_raw(sc_off + int(is_grp + 6, int64)), int32)

          p1 = int(act_q(act_base + l + 1), int32)
          p2 = int(act_q(act_base + l + 32 + 1), int32)
          p3 = int(act_q(act_base + l + 64 + 1), int32)
          p4 = int(act_q(act_base + l + 96 + 1), int32)

          aux32(lane) = aux32(lane) + s0 * (q1 * p1) + s2 * (q2 * p2) + &
                                      s4 * (q3 * p3) + s6 * (q4 * p4)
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
  end function ft_vec_dot_q6_k_q8_k_ref

  pure subroutine ft_matvec_q4_k_ref(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: j
    integer(int64) :: row_bytes, row_off

    row_bytes = int(n_in / FT_QK_K, int64) * int(FT_Q4_K_BYTES, int64)
    do j = 1, n_out
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      y(j) = ft_vec_dot_q4_k_q8_k_ref(w_raw, row_off, act_sc, act_q, act_bs, n_in, is_le)
    end do
  end subroutine ft_matvec_q4_k_ref

  pure subroutine ft_matvec_q5_k_ref(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: j
    integer(int64) :: row_bytes, row_off

    row_bytes = int(n_in / FT_QK_K, int64) * int(FT_Q5_K_BYTES, int64)
    do j = 1, n_out
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      y(j) = ft_vec_dot_q5_k_q8_k_ref(w_raw, row_off, act_sc, act_q, act_bs, n_in, is_le)
    end do
  end subroutine ft_matvec_q5_k_ref

  pure subroutine ft_matvec_q6_k_ref(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: j
    integer(int64) :: row_bytes, row_off

    row_bytes = int(n_in / FT_QK_K, int64) * int(FT_Q6_K_BYTES, int64)
    do j = 1, n_out
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      y(j) = ft_vec_dot_q6_k_q8_k_ref(w_raw, row_off, act_sc, act_q, n_in, is_le)
    end do
  end subroutine ft_matvec_q6_k_ref

  !> Pack 8 6-bit scales (0..63) and 8 6-bit mins (0..63) into the 12-byte K4 scale table.
  pure subroutine pack_scales_mins_k4(sc, mn, raw, sc_off)
    integer(int32), intent(in) :: sc(0:7), mn(0:7)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: sc_off
    integer(int32) :: b(0:11)
    integer :: k

    b = 0_int32
    do k = 0, 3
      b(k)     = ior(iand(sc(k), 63_int32), ishft(ishft(sc(k + 4), -4), 6))
      b(k + 4) = ior(iand(mn(k), 63_int32), ishft(ishft(mn(k + 4), -4), 6))
      b(k + 8) = ior(iand(sc(k + 4), 15_int32), ishft(iand(mn(k + 4), 15_int32), 4))
    end do
    do k = 0, 11
      raw(sc_off + int(k, int64)) = ft_i8_from_u8(b(k))
    end do
  end subroutine pack_scales_mins_k4

  !> Pack one 256-element F32 vector into a valid Q4_K superblock (144 bytes) for
  !> pure-Fortran synthetic fixture generation and round-trip testing.
  pure subroutine ft_pack_q4_k_block_ref(x, raw, blk_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: blk_off
    logical, intent(in) :: is_le
    real(real32) :: sub_sc(0:7), sub_mn(0:7), max_sc, max_mn, d, dmin, lo, hi, v
    real(real32) :: eff_d, eff_m, inv_d
    integer(int32) :: sc(0:7), mn(0:7), qv(256), iv, packed
    integer :: sb, k, base, g, l

    max_sc = 0.0_real32
    max_mn = 0.0_real32
    do sb = 0, 7
      base = sb * 32
      lo = 0.0_real32
      hi = 0.0_real32
      do k = 1, 32
        v = x(base + k)
        if (.not. ieee_is_finite(v)) v = 0.0_real32
        if (k == 1) then
          lo = v
          hi = v
        else
          if (v < lo) lo = v
          if (v > hi) hi = v
        end if
      end do
      if (lo > 0.0_real32) lo = 0.0_real32
      sub_mn(sb) = -lo
      sub_sc(sb) = (hi - lo) / 15.0_real32
      if (sub_sc(sb) > max_sc) max_sc = sub_sc(sb)
      if (sub_mn(sb) > max_mn) max_mn = sub_mn(sb)
    end do

    d = max_sc / 63.0_real32
    dmin = max_mn / 63.0_real32
    call ft_f16_encode_bytes(d, raw, blk_off, is_le)
    call ft_f16_encode_bytes(dmin, raw, blk_off + 2_int64, is_le)
    d    = ft_f16_decode_bytes(raw, blk_off, is_le)
    dmin = ft_f16_decode_bytes(raw, blk_off + 2_int64, is_le)

    do sb = 0, 7
      if (d > 0.0_real32) then
        sc(sb) = min(63_int32, max(0_int32, nint(sub_sc(sb) / d, int32)))
      else
        sc(sb) = 0_int32
      end if
      if (dmin > 0.0_real32) then
        mn(sb) = min(63_int32, max(0_int32, nint(sub_mn(sb) / dmin, int32)))
      else
        mn(sb) = 0_int32
      end if
      eff_d = d * real(sc(sb), real32)
      eff_m = dmin * real(mn(sb), real32)
      if (eff_d > 0.0_real32) then
        inv_d = 1.0_real32 / eff_d
      else
        inv_d = 0.0_real32
      end if
      base = sb * 32
      do k = 1, 32
        v = x(base + k)
        if (.not. ieee_is_finite(v)) v = 0.0_real32
        iv = nint((v + eff_m) * inv_d, int32)
        qv(base + k) = min(15_int32, max(0_int32, iv))
      end do
    end do

    call pack_scales_mins_k4(sc, mn, raw, blk_off + 4_int64)
    do g = 0, 3
      do l = 0, 31
        packed = ior(qv(64 * g + l + 1), ishft(qv(64 * g + 32 + l + 1), 4))
        raw(blk_off + 16_int64 + int(32 * g + l, int64)) = ft_i8_from_u8(packed)
      end do
    end do
  end subroutine ft_pack_q4_k_block_ref

  !> Pack one 256-element F32 vector into a valid Q5_K superblock (176 bytes).
  pure subroutine ft_pack_q5_k_block_ref(x, raw, blk_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: blk_off
    logical, intent(in) :: is_le
    real(real32) :: sub_sc(0:7), sub_mn(0:7), max_sc, max_mn, d, dmin, lo, hi, v
    real(real32) :: eff_d, eff_m, inv_d
    integer(int32) :: sc(0:7), mn(0:7), qv(256), qh_bytes(0:31), iv, packed, q0, q1
    integer :: sb, k, base, g, l

    max_sc = 0.0_real32
    max_mn = 0.0_real32
    do sb = 0, 7
      base = sb * 32
      lo = 0.0_real32
      hi = 0.0_real32
      do k = 1, 32
        v = x(base + k)
        if (.not. ieee_is_finite(v)) v = 0.0_real32
        if (k == 1) then
          lo = v
          hi = v
        else
          if (v < lo) lo = v
          if (v > hi) hi = v
        end if
      end do
      if (lo > 0.0_real32) lo = 0.0_real32
      sub_mn(sb) = -lo
      sub_sc(sb) = (hi - lo) / 31.0_real32
      if (sub_sc(sb) > max_sc) max_sc = sub_sc(sb)
      if (sub_mn(sb) > max_mn) max_mn = sub_mn(sb)
    end do

    d = max_sc / 63.0_real32
    dmin = max_mn / 63.0_real32
    call ft_f16_encode_bytes(d, raw, blk_off, is_le)
    call ft_f16_encode_bytes(dmin, raw, blk_off + 2_int64, is_le)
    d    = ft_f16_decode_bytes(raw, blk_off, is_le)
    dmin = ft_f16_decode_bytes(raw, blk_off + 2_int64, is_le)

    do sb = 0, 7
      if (d > 0.0_real32) then
        sc(sb) = min(63_int32, max(0_int32, nint(sub_sc(sb) / d, int32)))
      else
        sc(sb) = 0_int32
      end if
      if (dmin > 0.0_real32) then
        mn(sb) = min(63_int32, max(0_int32, nint(sub_mn(sb) / dmin, int32)))
      else
        mn(sb) = 0_int32
      end if
      eff_d = d * real(sc(sb), real32)
      eff_m = dmin * real(mn(sb), real32)
      if (eff_d > 0.0_real32) then
        inv_d = 1.0_real32 / eff_d
      else
        inv_d = 0.0_real32
      end if
      base = sb * 32
      do k = 1, 32
        v = x(base + k)
        if (.not. ieee_is_finite(v)) v = 0.0_real32
        iv = nint((v + eff_m) * inv_d, int32)
        qv(base + k) = min(31_int32, max(0_int32, iv))
      end do
    end do

    call pack_scales_mins_k4(sc, mn, raw, blk_off + 4_int64)
    qh_bytes = 0_int32
    do g = 0, 3
      do l = 0, 31
        q0 = qv(64 * g + l + 1)
        q1 = qv(64 * g + 32 + l + 1)
        if (q0 >= 16_int32) qh_bytes(l) = ior(qh_bytes(l), ishft(1_int32, 2 * g))
        if (q1 >= 16_int32) qh_bytes(l) = ior(qh_bytes(l), ishft(2_int32, 2 * g))
        packed = ior(iand(q0, 15_int32), ishft(iand(q1, 15_int32), 4))
        raw(blk_off + 48_int64 + int(32 * g + l, int64)) = ft_i8_from_u8(packed)
      end do
    end do
    do l = 0, 31
      raw(blk_off + 16_int64 + int(l, int64)) = ft_i8_from_u8(qh_bytes(l))
    end do
  end subroutine ft_pack_q5_k_block_ref

  !> Pack one 256-element F32 vector into a valid Q6_K superblock (210 bytes).
  pure subroutine ft_pack_q6_k_block_ref(x, raw, blk_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: blk_off
    logical, intent(in) :: is_le
    real(real32) :: g_sc(0:15), max_g, d, amax, av, eff_d, inv_d
    integer(int32) :: sc(0:15), qv(256), iv, q1, q2, q3, q4, ql0, ql1, qhb
    integer :: g, k, base, half, l
    integer(int64) :: ql_off, qh_off

    max_g = 0.0_real32
    do g = 0, 15
      base = g * 16
      amax = 0.0_real32
      do k = 1, 16
        av = x(base + k)
        if (.not. ieee_is_finite(av)) av = 0.0_real32
        av = abs(av)
        if (av > amax) amax = av
      end do
      g_sc(g) = amax / 31.0_real32
      if (g_sc(g) > max_g) max_g = g_sc(g)
    end do

    d = max_g / 127.0_real32
    call ft_f16_encode_bytes(d, raw, blk_off + 208_int64, is_le)
    d = ft_f16_decode_bytes(raw, blk_off + 208_int64, is_le)

    do g = 0, 15
      if (d > 0.0_real32) then
        sc(g) = min(127_int32, max(-128_int32, nint(g_sc(g) / d, int32)))
      else
        sc(g) = 0_int32
      end if
      raw(blk_off + 192_int64 + int(g, int64)) = int(sc(g), int8)
      eff_d = d * real(sc(g), real32)
      if (abs(eff_d) > 0.0_real32) then
        inv_d = 1.0_real32 / eff_d
      else
        inv_d = 0.0_real32
      end if
      base = g * 16
      do k = 1, 16
        av = x(base + k)
        if (.not. ieee_is_finite(av)) av = 0.0_real32
        iv = nint(av * inv_d, int32) + 32_int32
        qv(base + k) = min(63_int32, max(0_int32, iv))
      end do
    end do

    do half = 0, 1
      ql_off = blk_off + int(64 * half, int64)
      qh_off = blk_off + 128_int64 + int(32 * half, int64)
      base = 128 * half
      do l = 0, 31
        q1 = qv(base + l + 1)
        q2 = qv(base + l + 32 + 1)
        q3 = qv(base + l + 64 + 1)
        q4 = qv(base + l + 96 + 1)
        ql0 = ior(iand(q1, 15_int32), ishft(iand(q3, 15_int32), 4))
        ql1 = ior(iand(q2, 15_int32), ishft(iand(q4, 15_int32), 4))
        qhb = ior(ior(ishft(q1, -4), ishft(ishft(q2, -4), 2)), &
                  ior(ishft(ishft(q3, -4), 4), ishft(ishft(q4, -4), 6)))
        raw(ql_off + int(l, int64))      = ft_i8_from_u8(ql0)
        raw(ql_off + int(l + 32, int64)) = ft_i8_from_u8(ql1)
        raw(qh_off + int(l, int64))      = ft_i8_from_u8(qhb)
      end do
    end do
  end subroutine ft_pack_q6_k_block_ref

end module ft_kquants_ref
