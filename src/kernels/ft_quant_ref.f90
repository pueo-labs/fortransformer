!> Wave 4 reference quantization kernels (K2, K5, K6) for Q8_0 and Q4_0.
!>
!> Reference semantics match pinned llama.cpp b13043 (commit 6606b17d) generic R2:
!>   - Raw byte storage with explicit offset arithmetic (no sequence derived types).
!>   - Explicit sequential loops only (zero matmul/dot_product/sum intrinsics).
!>   - Q8_0 activation quantization: ggml-quants.c:273-296 (d = amax/127, unrounded d
!>     for quants, roundf/nint ties-away-from-zero, d stored as binary16 afterwards).
!>   - Q4_0 nibble order: ggml-quants.c:462-476 (low nibbles -> 1..16, high -> 17..32).
!>   - Q8_0 x Q8_0 float step: quants.c:490-514, sumf += real(isum) * (d_w * d_a).
!>   - Q4_0 x Q8_0 float step: quants.c:230-263, sumf += (real(isum) * d_w) * d_a.
!>   - Q5_0 x Q8_0 float step: quants.c:404-445, sumf += (d_w * d_a) * real(isum).
module ft_quant_ref
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_bytes, only: ft_i8_from_u8, ft_decode_u32, ft_encode_u32
  use ft_f16, only: ft_f16_bits_to_f32, ft_f32_to_f16_bits, &
                    ft_f16_decode_bytes, ft_f16_encode_bytes, &
                    ft_bf16_decode_bytes
  implicit none
  private

  public :: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, FT_QK5_0, FT_Q5_0_BYTES
  public :: ft_dequant_f16_row_ref, ft_dequant_bf16_row_ref
  public :: ft_matvec_f16_ref, ft_matvec_bf16_ref
  public :: ft_dequant_q8_0_row_ref, ft_dequant_q4_0_row_ref, ft_dequant_q5_0_row_ref
  public :: ft_quantize_q8_0_ref, ft_quantize_q8_0_bytes_ref, &
            ft_quantize_q4_0_bytes_ref, ft_quantize_q5_0_bytes_ref
  public :: ft_block_isum_q8_0_q8_0_ref, ft_block_isum_q4_0_q8_0_ref, &
            ft_block_isum_q5_0_q8_0_ref
  public :: ft_vec_dot_q8_0_q8_0_ref, ft_vec_dot_q4_0_q8_0_ref, &
            ft_vec_dot_q5_0_q8_0_ref
  public :: ft_matvec_q8_0_ref, ft_matvec_q4_0_ref, ft_matvec_q5_0_ref

  integer, parameter :: FT_QK8_0      = 32
  integer, parameter :: FT_Q8_0_BYTES = 34 ! 2-byte F16 scale + 32 signed int8 quants
  integer, parameter :: FT_QK4_0      = 32
  integer, parameter :: FT_Q4_0_BYTES = 18 ! 2-byte F16 scale + 16 packed nibble bytes
  integer, parameter :: FT_QK5_0      = 32
  integer, parameter :: FT_Q5_0_BYTES = 22 ! 2-byte F16 scale + 4-byte qh + 16 packed nibble bytes

contains

  !> K2: Decode one Q8_0 row of n_elem (multiple of 32) from raw bytes at 1-based row_off.
  pure subroutine ft_dequant_q8_0_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: n_blocks, b, k, base
    integer(int64) :: off
    real(real32) :: d

    n_blocks = n_elem / FT_QK8_0
    do b = 0, n_blocks - 1
      off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off, is_le)
      base = b * FT_QK8_0
      do k = 1, FT_QK8_0
        out(base + k) = d * real(int(raw(off + 1_int64 + int(k, int64)), int32), real32)
      end do
    end do
  end subroutine ft_dequant_q8_0_row_ref

  !> K2: Decode one Q4_0 row of n_elem (multiple of 32) from raw bytes at 1-based row_off.
  !> Low nibbles decode to elements 1..16; high nibbles decode to elements 17..32.
  pure subroutine ft_dequant_q4_0_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: n_blocks, b, j, base
    integer(int32) :: ub, lo, hi
    integer(int64) :: off
    real(real32) :: d

    n_blocks = n_elem / FT_QK4_0
    do b = 0, n_blocks - 1
      off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off, is_le)
      base = b * FT_QK4_0
      do j = 1, 16
        ub = iand(int(raw(off + 1_int64 + int(j, int64)), int32), 255_int32)
        lo = iand(ub, 15_int32) - 8_int32
        hi = ishft(ub, -4) - 8_int32
        out(base + j)      = d * real(lo, real32)
        out(base + j + 16) = d * real(hi, real32)
      end do
    end do
  end subroutine ft_dequant_q4_0_row_ref

  !> K2: Decode one Q5_0 row of n_elem (multiple of 32) matching ggml-quants.c:503-527.
  !> Layout per 22-byte block: 2-byte F16 d + 4-byte uint32 qh + 16-byte qs.
  pure subroutine ft_dequant_q5_0_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: n_blocks, b, j, base
    integer(int32) :: ub, xh0, xh1, x0, x1
    integer(int64) :: off, qh
    real(real32) :: d

    n_blocks = n_elem / FT_QK5_0
    do b = 0, n_blocks - 1
      off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off, is_le)
      qh = ft_decode_u32(raw, off + 2_int64, is_le)
      base = b * FT_QK5_0
      do j = 0, 15
        ub = iand(int(raw(off + 6_int64 + int(j, int64)), int32), 255_int32)
        xh0 = ishft(int(iand(ishft(qh, -j), 1_int64), int32), 4)
        xh1 = ishft(int(iand(ishft(qh, -(j + 16)), 1_int64), int32), 4)
        x0 = ior(iand(ub, 15_int32), xh0) - 16_int32
        x1 = ior(ishft(ub, -4), xh1) - 16_int32
        out(base + j + 1)  = d * real(x0, real32)
        out(base + j + 17) = d * real(x1, real32)
      end do
    end do
  end subroutine ft_dequant_q5_0_row_ref

  !> K5: Quantize an activation vector x(1:n_elem) to Q8_0 matching
  !> quantize_row_q8_0_ref (ggml/src/ggml-quants.c:273-296):
  !>   d = amax / 127.0f; id = (d > 0) ? 1/d : 0; q = nint(x * id);
  !>   q_scales(b) holds exact binary16-rounded d for fused K6 dots.
  pure subroutine ft_quantize_q8_0_ref(x, n_elem, q_scales, q_vals)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n_elem
    real(real32), contiguous, intent(out) :: q_scales(:)
    integer(int8), contiguous, intent(out) :: q_vals(:)
    integer :: n_blocks, b, k, base
    integer(int32) :: iv, hb
    real(real32) :: amax, av, d, inv_d

    n_blocks = n_elem / FT_QK8_0
    do b = 1, n_blocks
      base = (b - 1) * FT_QK8_0
      amax = 0.0_real32
      do k = 1, FT_QK8_0
        av = abs(x(base + k))
        if (av > amax) amax = av
      end do
      d = amax / 127.0_real32
      if (d > tiny(1.0_real32) .and. ieee_is_finite(d)) then
        inv_d = 1.0_real32 / d
        if (.not. ieee_is_finite(inv_d)) inv_d = 0.0_real32
      else
        inv_d = 0.0_real32
      end if
      hb = ft_f32_to_f16_bits(d)
      q_scales(b) = ft_f16_bits_to_f32(hb)
      do k = 1, FT_QK8_0
        if (ieee_is_finite(x(base + k)) .and. inv_d > 0.0_real32) then
          iv = nint(x(base + k) * inv_d, int32)
          if (iv < -127_int32) iv = -127_int32
          if (iv > 127_int32) iv = 127_int32
          q_vals(base + k) = int(iv, int8)
        else
          q_vals(base + k) = 0_int8
        end if
      end do
    end do
  end subroutine ft_quantize_q8_0_ref

  !> Quantize x(1:n_elem) into raw Q8_0 wire bytes starting at 1-based out_off.
  pure subroutine ft_quantize_q8_0_bytes_ref(x, n_elem, raw, out_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n_elem
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: out_off
    logical, intent(in) :: is_le
    integer :: n_blocks, b, k, base
    integer(int32) :: iv
    integer(int64) :: off
    real(real32) :: amax, av, d, inv_d

    n_blocks = n_elem / FT_QK8_0
    do b = 0, n_blocks - 1
      base = b * FT_QK8_0
      off = out_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
      amax = 0.0_real32
      do k = 1, FT_QK8_0
        av = abs(x(base + k))
        if (av > amax) amax = av
      end do
      d = amax / 127.0_real32
      if (d > tiny(1.0_real32) .and. ieee_is_finite(d)) then
        inv_d = 1.0_real32 / d
        if (.not. ieee_is_finite(inv_d)) inv_d = 0.0_real32
      else
        inv_d = 0.0_real32
      end if
      call ft_f16_encode_bytes(d, raw, off, is_le)
      do k = 1, FT_QK8_0
        if (ieee_is_finite(x(base + k)) .and. inv_d > 0.0_real32) then
          iv = nint(x(base + k) * inv_d, int32)
          if (iv < -127_int32) iv = -127_int32
          if (iv > 127_int32) iv = 127_int32
          raw(off + 1_int64 + int(k, int64)) = int(iv, int8)
        else
          raw(off + 1_int64 + int(k, int64)) = 0_int8
        end if
      end do
    end do
  end subroutine ft_quantize_q8_0_bytes_ref

  !> Quantize x(1:n_elem) into raw Q4_0 wire bytes matching ggml-quants.c:110-145
  !> (used for pure-Fortran synthetic Q4_0 fixture generation and round-trip tests).
  pure subroutine ft_quantize_q4_0_bytes_ref(x, n_elem, raw, out_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n_elem
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: out_off
    logical, intent(in) :: is_le
    integer :: n_blocks, b, j, k, base
    integer(int32) :: q0, q1, packed
    integer(int64) :: off
    real(real32) :: amax, max_s, av, d, inv_d

    n_blocks = n_elem / FT_QK4_0
    do b = 0, n_blocks - 1
      base = b * FT_QK4_0
      off = out_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
      amax = 0.0_real32
      max_s = 0.0_real32
      do k = 1, FT_QK4_0
        av = abs(x(base + k))
        if (av > amax) then
          amax = av
          max_s = x(base + k)
        end if
      end do
      d = max_s / (-8.0_real32)
      if (amax > tiny(1.0_real32) * 8.0_real32 .and. ieee_is_finite(d) .and. abs(d) > tiny(1.0_real32)) then
        inv_d = 1.0_real32 / d
        if (.not. ieee_is_finite(inv_d)) inv_d = 0.0_real32
      else
        inv_d = 0.0_real32
      end if
      call ft_f16_encode_bytes(d, raw, off, is_le)
      do j = 1, 16
        q0 = int(x(base + j) * inv_d + 8.5_real32, int32)
        if (q0 < 0_int32) q0 = 0_int32
        if (q0 > 15_int32) q0 = 15_int32
        q1 = int(x(base + j + 16) * inv_d + 8.5_real32, int32)
        if (q1 < 0_int32) q1 = 0_int32
        if (q1 > 15_int32) q1 = 15_int32
        packed = ior(q0, ishft(q1, 4))
        raw(off + 1_int64 + int(j, int64)) = ft_i8_from_u8(packed)
      end do
    end do
  end subroutine ft_quantize_q4_0_bytes_ref

  !> Quantize x(1:n_elem) into raw Q5_0 wire bytes matching ggml-quants.c quantize_row_q5_0_ref.
  pure subroutine ft_quantize_q5_0_bytes_ref(x, n_elem, raw, out_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n_elem
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: out_off
    logical, intent(in) :: is_le
    integer :: n_blocks, b, j, k, base
    integer(int32) :: q0, q1, packed
    integer(int64) :: off, qh
    real(real32) :: amax, max_s, av, d, inv_d

    n_blocks = n_elem / FT_QK5_0
    do b = 0, n_blocks - 1
      base = b * FT_QK5_0
      off = out_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
      amax = 0.0_real32
      max_s = 0.0_real32
      do k = 1, FT_QK5_0
        if (ieee_is_finite(x(base + k))) then
          av = abs(x(base + k))
          if (av > amax) then
            amax = av
            max_s = x(base + k)
          end if
        end if
      end do
      d = max_s / (-16.0_real32)
      if (abs(d) > tiny(1.0_real32) .and. ieee_is_finite(d)) then
        inv_d = 1.0_real32 / d
      else
        d = 0.0_real32
        inv_d = 0.0_real32
      end if
      call ft_f16_encode_bytes(d, raw, off, is_le)
      qh = 0_int64
      do j = 0, 15
        if (ieee_is_finite(x(base + j + 1))) then
          q0 = int(x(base + j + 1) * inv_d + 16.5_real32, int32)
        else
          q0 = 16_int32
        end if
        if (q0 < 0_int32) q0 = 0_int32
        if (q0 > 31_int32) q0 = 31_int32
        if (ieee_is_finite(x(base + j + 17))) then
          q1 = int(x(base + j + 17) * inv_d + 16.5_real32, int32)
        else
          q1 = 16_int32
        end if
        if (q1 < 0_int32) q1 = 0_int32
        if (q1 > 31_int32) q1 = 31_int32
        packed = ior(iand(q0, 15_int32), ishft(iand(q1, 15_int32), 4))
        raw(off + 6_int64 + int(j, int64)) = ft_i8_from_u8(packed)
        if (iand(q0, 16_int32) /= 0_int32) qh = ior(qh, ishft(1_int64, j))
        if (iand(q1, 16_int32) /= 0_int32) qh = ior(qh, ishft(1_int64, j + 16))
      end do
      call ft_encode_u32(qh, raw, off + 2_int64, is_le)
    end do
  end subroutine ft_quantize_q5_0_bytes_ref

  !> K6 exact integer block sum for one Q8_0 weight block x one Q8_0 activation block.
  !> Fits int32 even for the -128 * -128 corner (max |isum| = 32 * 128^2 = 524,288).
  pure function ft_block_isum_q8_0_q8_0_ref(w_raw, blk_off, act_q, act_base) result(isum)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer(int64), intent(in) :: blk_off
    integer, intent(in) :: act_base
    integer(int32) :: isum
    integer :: k

    isum = 0_int32
    do k = 1, FT_QK8_0
      isum = isum + int(w_raw(blk_off + 1_int64 + int(k, int64)), int32) * &
                    int(act_q(act_base + k), int32)
    end do
  end function ft_block_isum_q8_0_q8_0_ref

  !> K6 exact integer block sum for one Q4_0 weight block x one Q8_0 activation block.
  !> Fits int32 with large headroom (max |isum| = 32 * 8 * 128 = 32,768).
  pure function ft_block_isum_q4_0_q8_0_ref(w_raw, blk_off, act_q, act_base) result(isum)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer(int64), intent(in) :: blk_off
    integer, intent(in) :: act_base
    integer(int32) :: isum, ub, v0, v1
    integer :: j

    isum = 0_int32
    do j = 1, 16
      ub = iand(int(w_raw(blk_off + 1_int64 + int(j, int64)), int32), 255_int32)
      v0 = iand(ub, 15_int32) - 8_int32
      v1 = ishft(ub, -4) - 8_int32
      isum = isum + v0 * int(act_q(act_base + j), int32) + &
                    v1 * int(act_q(act_base + j + 16), int32)
    end do
  end function ft_block_isum_q4_0_q8_0_ref

  !> K6 exact integer block sum for one Q5_0 weight block x one Q8_0 activation block.
  pure function ft_block_isum_q5_0_q8_0_ref(w_raw, blk_off, act_q, act_base, is_le) result(isum)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer(int64), intent(in) :: blk_off
    integer, intent(in) :: act_base
    logical, intent(in) :: is_le
    integer(int32) :: isum, sumi0, sumi1, ub, xh0, xh1, x0, x1
    integer(int64) :: qh
    integer :: j

    qh = ft_decode_u32(w_raw, blk_off + 2_int64, is_le)
    sumi0 = 0_int32
    sumi1 = 0_int32
    do j = 0, 15
      ub = iand(int(w_raw(blk_off + 6_int64 + int(j, int64)), int32), 255_int32)
      xh0 = ishft(int(iand(ishft(qh, -j), 1_int64), int32), 4)
      xh1 = ishft(int(iand(ishft(qh, -(j + 16)), 1_int64), int32), 4)
      x0 = ior(iand(ub, 15_int32), xh0) - 16_int32
      x1 = ior(ishft(ub, -4), xh1) - 16_int32
      sumi0 = sumi0 + x0 * int(act_q(act_base + j + 1), int32)
      sumi1 = sumi1 + x1 * int(act_q(act_base + j + 17), int32)
    end do
    isum = sumi0 + sumi1
  end function ft_block_isum_q5_0_q8_0_ref

  !> K6 fused Q8_0 x Q8_0 dot product matching ggml-cpu/quants.c:490-514:
  !>   sumf = sumf + real(isum, real32) * (d_w * d_a)
  pure function ft_vec_dot_q8_0_q8_0_ref(w_raw, row_off, act_scales, act_q, n_elem, is_le) result(sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer(int64), intent(in) :: row_off
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    real(real32) :: sumf, d_w, d_a
    integer :: n_blocks, b, act_base
    integer(int32) :: isum
    integer(int64) :: blk_off

    n_blocks = n_elem / FT_QK8_0
    sumf = 0.0_real32
    do b = 0, n_blocks - 1
      blk_off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
      act_base = b * FT_QK8_0
      d_w = ft_f16_decode_bytes(w_raw, blk_off, is_le)
      d_a = act_scales(b + 1)
      isum = ft_block_isum_q8_0_q8_0_ref(w_raw, blk_off, act_q, act_base)
      sumf = sumf + real(isum, real32) * (d_w * d_a)
    end do
  end function ft_vec_dot_q8_0_q8_0_ref

  !> K6 fused Q4_0 x Q8_0 dot product matching ggml-cpu/quants.c:230-263:
  !>   sumf = sumf + (real(isum, real32) * d_w) * d_a   (left-to-right!)
  pure function ft_vec_dot_q4_0_q8_0_ref(w_raw, row_off, act_scales, act_q, n_elem, is_le) result(sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer(int64), intent(in) :: row_off
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    real(real32) :: sumf, d_w, d_a
    integer :: n_blocks, b, act_base
    integer(int32) :: isum
    integer(int64) :: blk_off

    n_blocks = n_elem / FT_QK4_0
    sumf = 0.0_real32
    do b = 0, n_blocks - 1
      blk_off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
      act_base = b * FT_QK4_0
      d_w = ft_f16_decode_bytes(w_raw, blk_off, is_le)
      d_a = act_scales(b + 1)
      isum = ft_block_isum_q4_0_q8_0_ref(w_raw, blk_off, act_q, act_base)
      sumf = sumf + (real(isum, real32) * d_w) * d_a
    end do
  end function ft_vec_dot_q4_0_q8_0_ref

  !> K6 fused Q5_0 x Q8_0 dot product matching ggml-cpu/quants.c:404-445:
  !>   sumf = sumf + (d_w * d_a) * real(isum, real32)
  pure function ft_vec_dot_q5_0_q8_0_ref(w_raw, row_off, act_scales, act_q, n_elem, is_le) result(sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer(int64), intent(in) :: row_off
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    real(real32) :: sumf, d_w, d_a
    integer :: n_blocks, b, act_base
    integer(int32) :: isum
    integer(int64) :: blk_off

    n_blocks = n_elem / FT_QK5_0
    sumf = 0.0_real32
    do b = 0, n_blocks - 1
      blk_off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
      act_base = b * FT_QK5_0
      d_w = ft_f16_decode_bytes(w_raw, blk_off, is_le)
      d_a = act_scales(b + 1)
      isum = ft_block_isum_q5_0_q8_0_ref(w_raw, blk_off, act_q, act_base, is_le)
      sumf = sumf + (d_w * d_a) * real(isum, real32)
    end do
  end function ft_vec_dot_q5_0_q8_0_ref

  !> K6 Q8_0 matrix-vector product y(1:n_out) = W^T x with pre-quantized Q8_0 x.
  pure subroutine ft_matvec_q8_0_ref(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: j
    integer(int64) :: row_bytes, row_off

    row_bytes = int(n_in / FT_QK8_0, int64) * int(FT_Q8_0_BYTES, int64)
    do j = 1, n_out
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      y(j) = ft_vec_dot_q8_0_q8_0_ref(w_raw, row_off, act_scales, act_q, n_in, is_le)
    end do
  end subroutine ft_matvec_q8_0_ref

  !> K6 Q4_0 matrix-vector product y(1:n_out) = W^T x with pre-quantized Q8_0 x.
  pure subroutine ft_matvec_q4_0_ref(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: j
    integer(int64) :: row_bytes, row_off

    row_bytes = int(n_in / FT_QK4_0, int64) * int(FT_Q4_0_BYTES, int64)
    do j = 1, n_out
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      y(j) = ft_vec_dot_q4_0_q8_0_ref(w_raw, row_off, act_scales, act_q, n_in, is_le)
    end do
  end subroutine ft_matvec_q4_0_ref

  !> K6 Q5_0 matrix-vector product y(1:n_out) = W^T x with pre-quantized Q8_0 x.
  pure subroutine ft_matvec_q5_0_ref(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: j
    integer(int64) :: row_bytes, row_off

    row_bytes = int(n_in / FT_QK5_0, int64) * int(FT_Q5_0_BYTES, int64)
    do j = 1, n_out
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      y(j) = ft_vec_dot_q5_0_q8_0_ref(w_raw, row_off, act_scales, act_q, n_in, is_le)
    end do
  end subroutine ft_matvec_q5_0_ref

  !> Wave 6: Decode one F16 row of n_elem elements from raw bytes at 1-based row_off.
  pure subroutine ft_dequant_f16_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: i
    integer(int64) :: off

    do i = 1, n_elem
      off = row_off + int(i - 1, int64) * 2_int64
      out(i) = ft_f16_decode_bytes(raw, off, is_le)
    end do
  end subroutine ft_dequant_f16_row_ref

  !> Wave 6: Decode one BF16 row of n_elem elements from raw bytes at 1-based row_off.
  pure subroutine ft_dequant_bf16_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer :: i
    integer(int64) :: off

    do i = 1, n_elem
      off = row_off + int(i - 1, int64) * 2_int64
      out(i) = ft_bf16_decode_bytes(raw, off, is_le)
    end do
  end subroutine ft_dequant_bf16_row_ref

  !> Wave 6: F16 weight matrix-vector product y(1:n_out) = W^T x.
  !> Widens each F16 weight to real32, rounds product to real32, accumulates in real64
  !> (matching llama.cpp non-SIMD R2 vec_dot_f16, vec.cpp:380-458).
  pure subroutine ft_matvec_f16_ref(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: i, j
    integer(int64) :: row_bytes, off
    real(real32) :: wv, prod
    real(real64) :: acc

    row_bytes = int(n_in, int64) * 2_int64
    do j = 1, n_out
      acc = 0.0_real64
      off = int(j - 1, int64) * row_bytes + 1_int64
      do i = 1, n_in
        wv = ft_f16_decode_bytes(w_raw, off, is_le)
        prod = wv * x(i)
        acc = acc + real(prod, real64)
        off = off + 2_int64
      end do
      y(j) = real(acc, real32)
    end do
  end subroutine ft_matvec_f16_ref

  !> Wave 6: BF16 weight matrix-vector product y(1:n_out) = W^T x.
  !> Widens each BF16 weight to real32, rounds product to real32, accumulates in real64.
  pure subroutine ft_matvec_bf16_ref(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: i, j
    integer(int64) :: row_bytes, off
    real(real32) :: wv, prod
    real(real64) :: acc

    row_bytes = int(n_in, int64) * 2_int64
    do j = 1, n_out
      acc = 0.0_real64
      off = int(j - 1, int64) * row_bytes + 1_int64
      do i = 1, n_in
        wv = ft_bf16_decode_bytes(w_raw, off, is_le)
        prod = wv * x(i)
        acc = acc + real(prod, real64)
        off = off + 2_int64
      end do
      y(j) = real(acc, real32)
    end do
  end subroutine ft_matvec_bf16_ref

end module ft_quant_ref
