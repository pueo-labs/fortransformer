!> Reference kernels for Q3_K, IQ4_XS, IQ4_NL and Q5_1 weights. They follow the generic C code of llama.cpp b13043,
!> including the order of the float steps:
!>   - Q3_K: 16 groups of 16 codes from -4 to 3, a signed six-bit scale for each
!>     group, eight exact integer lanes (ggml-cpu/quants.c, ggml_vec_dot_q3_K).
!>   - IQ4_XS: 8 groups of 32 codes that index a table, a signed six-bit scale
!>     for each group, one float step for each group.
!>   - IQ4_NL: blocks of 32 codes that index the same table, one scale each.
!>   - Q5_1: blocks of 32 codes from 0 to 31 with a scale and an offset. The one
!>     difference: llama.cpp rounds scale times sum of the activations to 16 bits.
module ft_lowbit_ref
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32
  use ft_bytes, only: ft_i8_from_u8, ft_decode_u32, ft_encode_u32
  use ft_f16, only: ft_f16_decode_bytes, ft_f16_encode_bytes
  implicit none
  private

  public :: FT_Q3_K_BYTES, FT_IQ4_XS_BYTES, FT_QK4_NL, FT_IQ4_NL_BYTES, FT_IQ4_VALUES
  public :: FT_Q5_1_BYTES, ft_dequant_q5_1_row_ref, ft_matvec_q5_1_ref, ft_pack_q5_1_block_ref
  public :: ft_dequant_q3_k_row_ref, ft_dequant_iq4_xs_row_ref, ft_dequant_iq4_nl_row_ref
  public :: ft_matvec_q3_k_ref, ft_matvec_iq4_xs_ref, ft_matvec_iq4_nl_ref
  public :: ft_pack_q3_k_block_ref, ft_pack_iq4_xs_block_ref, ft_pack_iq4_nl_block_ref

  integer, parameter :: QK = 256
  integer, parameter :: FT_Q3_K_BYTES   = 110 ! 32 high bits + 64 low bits + 12 scales + 2 d (last)
  integer, parameter :: FT_IQ4_XS_BYTES = 136 ! 2 d + 2 high scale bits + 4 low scale bits + 128 codes
  integer, parameter :: FT_QK4_NL       = 32
  integer, parameter :: FT_IQ4_NL_BYTES = 18  ! 2 d + 16 codes

  integer, parameter :: FT_Q5_1_BYTES   = 24  ! 2 d + 2 offset + 4 high bits + 16 codes

  !> What each four-bit code stands for (ggml-common.h, kvalues_iq4nl).
  integer(int32), parameter :: FT_IQ4_VALUES(0:15) = [-127_int32, -104_int32, -83_int32, -65_int32, &
    -49_int32, -35_int32, -22_int32, -10_int32, 1_int32, 13_int32, 25_int32, 38_int32, 53_int32, &
    69_int32, 89_int32, 113_int32]

contains

  pure integer(int32) function byte_at(raw, pos) result(b)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: pos
    b = iand(int(raw(pos), int32), 255_int32)
  end function byte_at

  !> Codes and signed scales of the Q3_K superblock that starts at byte off.
  pure subroutine q3_k_fields(raw, off, code, scale)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: off
    integer(int32), intent(out) :: code(0:QK - 1), scale(0:15)
    integer(int32) :: low, high
    integer :: e, g, l, part

    do e = 0, QK - 1
      l = mod(e, 32)
      part = ishft(mod(e, 128), -5)
      low = ishft(byte_at(raw, off + 32_int64 + int(32 * ishft(e, -7) + l, int64)), -2 * part)
      high = ishft(byte_at(raw, off + int(l, int64)), -ishft(e, -5))
      code(e) = iand(low, 3_int32) + 4_int32 * iand(high, 1_int32) - 4_int32
    end do
    do g = 0, 15
      low = byte_at(raw, off + 96_int64 + int(mod(g, 8), int64))
      if (g >= 8) low = ishft(low, -4)
      high = ishft(byte_at(raw, off + 104_int64 + int(mod(g, 4), int64)), -2 * ishft(g, -2))
      scale(g) = iand(low, 15_int32) + 16_int32 * iand(high, 3_int32) - 32_int32
    end do
  end subroutine q3_k_fields

  !> Table values and signed scales of the IQ4_XS superblock at byte off.
  pure subroutine iq4_xs_fields(raw, off, is_le, val, scale)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: off
    logical, intent(in) :: is_le
    integer(int32), intent(out) :: val(0:QK - 1), scale(0:7)
    integer(int32) :: high, low, pair
    integer :: g, j

    if (is_le) then
      high = byte_at(raw, off + 2_int64) + 256_int32 * byte_at(raw, off + 3_int64)
    else
      high = byte_at(raw, off + 3_int64) + 256_int32 * byte_at(raw, off + 2_int64)
    end if
    do g = 0, 7
      low = ishft(byte_at(raw, off + 4_int64 + int(ishft(g, -1), int64)), -4 * mod(g, 2))
      scale(g) = iand(low, 15_int32) + 16_int32 * iand(ishft(high, -2 * g), 3_int32) - 32_int32
      do j = 0, 15
        pair = byte_at(raw, off + 8_int64 + int(16 * g + j, int64))
        val(32 * g + j) = FT_IQ4_VALUES(iand(pair, 15_int32))
        val(32 * g + j + 16) = FT_IQ4_VALUES(ishft(pair, -4))
      end do
    end do
  end subroutine iq4_xs_fields

  pure subroutine ft_dequant_q3_k_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer(int32) :: code(0:QK - 1), scale(0:15)
    integer(int64) :: off
    integer :: b, e
    real(real32) :: d

    do b = 0, n_elem / QK - 1
      off = row_off + int(b, int64) * int(FT_Q3_K_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off + 108_int64, is_le)
      call q3_k_fields(raw, off, code, scale)
      do e = 0, QK - 1
        out(b * QK + e + 1) = d * real(scale(ishft(e, -4)), real32) * real(code(e), real32)
      end do
    end do
  end subroutine ft_dequant_q3_k_row_ref

  pure subroutine ft_dequant_iq4_xs_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer(int32) :: val(0:QK - 1), scale(0:7)
    integer(int64) :: off
    integer :: b, e
    real(real32) :: d

    do b = 0, n_elem / QK - 1
      off = row_off + int(b, int64) * int(FT_IQ4_XS_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off, is_le)
      call iq4_xs_fields(raw, off, is_le, val, scale)
      do e = 0, QK - 1
        out(b * QK + e + 1) = d * real(scale(ishft(e, -5)), real32) * real(val(e), real32)
      end do
    end do
  end subroutine ft_dequant_iq4_xs_row_ref

  pure subroutine ft_dequant_iq4_nl_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer(int64) :: off
    integer(int32) :: pair
    integer :: b, j
    real(real32) :: d

    do b = 0, n_elem / FT_QK4_NL - 1
      off = row_off + int(b, int64) * int(FT_IQ4_NL_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off, is_le)
      do j = 1, 16
        pair = byte_at(raw, off + 1_int64 + int(j, int64))
        out(b * FT_QK4_NL + j) = d * real(FT_IQ4_VALUES(iand(pair, 15_int32)), real32)
        out(b * FT_QK4_NL + j + 16) = d * real(FT_IQ4_VALUES(ishft(pair, -4)), real32)
      end do
    end do
  end subroutine ft_dequant_iq4_nl_row_ref

  !> Codes from 0 to 31 of the Q5_1 block at byte off.
  pure subroutine q5_1_codes(raw, off, is_le, code)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: off
    logical, intent(in) :: is_le
    integer(int32), intent(out) :: code(0:31)
    integer(int64) :: high
    integer(int32) :: pair
    integer :: j

    high = ft_decode_u32(raw, off + 4_int64, is_le)
    do j = 0, 15
      pair = byte_at(raw, off + 8_int64 + int(j, int64))
      code(j) = iand(pair, 15_int32) + 16_int32 * int(ibits(high, j, 1), int32)
      code(j + 16) = ishft(pair, -4) + 16_int32 * int(ibits(high, j + 16, 1), int32)
    end do
  end subroutine q5_1_codes

  pure subroutine ft_dequant_q5_1_row_ref(out, raw, row_off, n_elem, is_le)
    real(real32), contiguous, intent(out) :: out(:)
    integer(int8), contiguous, intent(in) :: raw(:)
    integer(int64), intent(in) :: row_off
    integer, intent(in) :: n_elem
    logical, intent(in) :: is_le
    integer(int32) :: code(0:31)
    integer(int64) :: off
    integer :: b, j
    real(real32) :: d, m

    do b = 0, n_elem / FT_QK4_NL - 1
      off = row_off + int(b, int64) * int(FT_Q5_1_BYTES, int64)
      d = ft_f16_decode_bytes(raw, off, is_le)
      m = ft_f16_decode_bytes(raw, off + 2_int64, is_le)
      call q5_1_codes(raw, off, is_le, code)
      do j = 0, 31
        out(b * FT_QK4_NL + j + 1) = real(code(j), real32) * d + m
      end do
    end do
  end subroutine ft_dequant_q5_1_row_ref

  !> y = W x for activations in Q8_K. Eight lanes, at most 32 * 32 * 4 * 128 each.
  pure subroutine ft_matvec_q3_k_ref(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32) :: code(0:QK - 1), scale(0:15), lanes(0:7)
    integer(int64) :: off
    integer :: j, b, e, lane
    real(real32) :: sums(0:7), d, total

    off = 1_int64
    do j = 1, n_out
      sums = 0.0_real32
      do b = 0, n_in / QK - 1
        call q3_k_fields(w_raw, off, code, scale)
        lanes = 0_int32
        do e = 0, QK - 1
          lane = mod(e, 8)
          lanes(lane) = lanes(lane) + scale(ishft(e, -4)) * (int(act_q(b * QK + e + 1), int32) * code(e))
        end do
        d = ft_f16_decode_bytes(w_raw, off + 108_int64, is_le) * act_sc(b + 1)
        do lane = 0, 7
          sums(lane) = sums(lane) + d * real(lanes(lane), real32)
        end do
        off = off + int(FT_Q3_K_BYTES, int64)
      end do
      total = 0.0_real32
      do lane = 0, 7
        total = total + sums(lane)
      end do
      y(j) = total
    end do
  end subroutine ft_matvec_q3_k_ref

  pure subroutine ft_matvec_iq4_xs_ref(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32) :: val(0:QK - 1), scale(0:7), group
    integer(int64) :: off
    integer :: j, b, g, l
    real(real32) :: d, dg, total

    off = 1_int64
    do j = 1, n_out
      total = 0.0_real32
      do b = 0, n_in / QK - 1
        call iq4_xs_fields(w_raw, off, is_le, val, scale)
        d = ft_f16_decode_bytes(w_raw, off, is_le) * act_sc(b + 1)
        do g = 0, 7
          group = 0_int32
          do l = 32 * g, 32 * g + 31
            group = group + int(act_q(b * QK + l + 1), int32) * val(l)
          end do
          dg = d * real(scale(g), real32)
          total = total + dg * real(group, real32)
        end do
        off = off + int(FT_IQ4_XS_BYTES, int64)
      end do
      y(j) = total
    end do
  end subroutine ft_matvec_iq4_xs_ref

  !> y = W x for activations in Q8_0.
  pure subroutine ft_matvec_iq4_nl_ref(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32) :: pair, block
    integer(int64) :: off
    integer :: j, b, l
    real(real32) :: d, total

    off = 1_int64
    do j = 1, n_out
      total = 0.0_real32
      do b = 0, n_in / FT_QK4_NL - 1
        d = act_sc(b + 1) * ft_f16_decode_bytes(w_raw, off, is_le)
        block = 0_int32
        do l = 1, 16
          pair = byte_at(w_raw, off + 1_int64 + int(l, int64))
          block = block + int(act_q(b * FT_QK4_NL + l), int32) * FT_IQ4_VALUES(iand(pair, 15_int32)) + &
                          int(act_q(b * FT_QK4_NL + l + 16), int32) * FT_IQ4_VALUES(ishft(pair, -4))
        end do
        total = total + d * real(block, real32)
        off = off + int(FT_IQ4_NL_BYTES, int64)
      end do
      y(j) = total
    end do
  end subroutine ft_matvec_iq4_nl_ref

  pure subroutine ft_matvec_q5_1_ref(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32) :: code(0:31), block, act_sum
    integer(int64) :: off
    integer :: j, b, l
    real(real32) :: d, m, total

    off = 1_int64
    do j = 1, n_out
      total = 0.0_real32
      do b = 0, n_in / FT_QK4_NL - 1
        d = ft_f16_decode_bytes(w_raw, off, is_le)
        m = ft_f16_decode_bytes(w_raw, off + 2_int64, is_le)
        call q5_1_codes(w_raw, off, is_le, code)
        block = 0_int32
        act_sum = 0_int32
        do l = 0, 31
          block = block + code(l) * int(act_q(b * FT_QK4_NL + l + 1), int32)
          act_sum = act_sum + int(act_q(b * FT_QK4_NL + l + 1), int32)
        end do
        total = total + ((d * act_sc(b + 1)) * real(block, real32) + m * (act_sc(b + 1) * real(act_sum, real32)))
        off = off + int(FT_Q5_1_BYTES, int64)
      end do
      y(j) = total
    end do
  end subroutine ft_matvec_q5_1_ref

  ! The encoders make test files. They are simpler than those of llama.cpp and
  ! give a little more error.

  pure real(real32) function largest(x) result(m)
    real(real32), contiguous, intent(in) :: x(:)
    integer :: i

    m = 0.0_real32
    do i = 1, size(x)
      if (ieee_is_finite(x(i))) m = max(m, abs(x(i)))
    end do
  end function largest

  !> x / step, or 0 when either is unusable.
  pure real(real32) function ratio(x, step) result(r)
    real(real32), intent(in) :: x, step

    r = 0.0_real32
    if (ieee_is_finite(x) .and. abs(step) > 0.0_real32) r = x / step
  end function ratio

  !> The code whose table value is nearest to x.
  pure integer(int32) function nearest_code(x) result(code)
    real(real32), intent(in) :: x
    integer(int32) :: k

    code = 0_int32
    do k = 1_int32, 15_int32
      if (abs(x - real(FT_IQ4_VALUES(k), real32)) < abs(x - real(FT_IQ4_VALUES(code), real32))) code = k
    end do
  end function nearest_code

  pure subroutine ft_pack_q3_k_block_ref(x, raw, blk_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: blk_off
    logical, intent(in) :: is_le
    real(real32) :: step(0:15), d
    integer(int32) :: scale(0:15), code(0:QK - 1), bits
    integer :: g, e, l, k

    do g = 0, 15
      step(g) = largest(x(16 * g + 1:16 * g + 16)) / 3.5_real32
    end do
    call ft_f16_encode_bytes(largest(step) / 31.0_real32, raw, blk_off + 108_int64, is_le)
    d = ft_f16_decode_bytes(raw, blk_off + 108_int64, is_le)
    do g = 0, 15
      scale(g) = min(31_int32, nint(ratio(step(g), d), int32))
    end do
    do e = 0, QK - 1
      code(e) = 4_int32 + min(3_int32, max(-4_int32, &
        nint(min(4.0_real32, max(-4.0_real32, ratio(x(e + 1), d * real(scale(ishft(e, -4)), real32)))), int32)))
    end do
    scale = scale + 32_int32

    do l = 0, 31
      bits = 0_int32
      do k = 0, 7
        bits = ior(bits, ishft(ishft(code(32 * k + l), -2), k))
      end do
      raw(blk_off + int(l, int64)) = ft_i8_from_u8(bits)
    end do
    do l = 0, 63
      bits = 0_int32
      do k = 0, 3
        bits = ior(bits, ishft(iand(code(128 * ishft(l, -5) + 32 * k + mod(l, 32)), 3_int32), 2 * k))
      end do
      raw(blk_off + 32_int64 + int(l, int64)) = ft_i8_from_u8(bits)
    end do
    do g = 0, 7
      bits = ior(iand(scale(g), 15_int32), ishft(iand(scale(g + 8), 15_int32), 4))
      raw(blk_off + 96_int64 + int(g, int64)) = ft_i8_from_u8(bits)
    end do
    do g = 0, 3
      bits = 0_int32
      do k = 0, 3
        bits = ior(bits, ishft(ishft(scale(4 * k + g), -4), 2 * k))
      end do
      raw(blk_off + 104_int64 + int(g, int64)) = ft_i8_from_u8(bits)
    end do
  end subroutine ft_pack_q3_k_block_ref

  pure subroutine ft_pack_iq4_xs_block_ref(x, raw, blk_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: blk_off
    logical, intent(in) :: is_le
    real(real32) :: step(0:7), d, dg
    integer(int32) :: scale(0:7), high, bits
    integer :: g, j

    do g = 0, 7
      step(g) = largest(x(32 * g + 1:32 * g + 32)) / 113.0_real32
    end do
    call ft_f16_encode_bytes(largest(step) / 31.0_real32, raw, blk_off, is_le)
    d = ft_f16_decode_bytes(raw, blk_off, is_le)
    high = 0_int32
    do g = 0, 7
      scale(g) = min(31_int32, nint(ratio(step(g), d), int32))
      dg = d * real(scale(g), real32)
      scale(g) = scale(g) + 32_int32
      high = ior(high, ishft(ishft(scale(g), -4), 2 * g))
      do j = 0, 15
        bits = ior(nearest_code(ratio(x(32 * g + j + 1), dg)), ishft(nearest_code(ratio(x(32 * g + j + 17), dg)), 4))
        raw(blk_off + 8_int64 + int(16 * g + j, int64)) = ft_i8_from_u8(bits)
      end do
    end do
    do g = 0, 3
      bits = ior(iand(scale(2 * g), 15_int32), ishft(iand(scale(2 * g + 1), 15_int32), 4))
      raw(blk_off + 4_int64 + int(g, int64)) = ft_i8_from_u8(bits)
    end do
    raw(blk_off + merge(2_int64, 3_int64, is_le)) = ft_i8_from_u8(iand(high, 255_int32))
    raw(blk_off + merge(3_int64, 2_int64, is_le)) = ft_i8_from_u8(ishft(high, -8))
  end subroutine ft_pack_iq4_xs_block_ref

  pure subroutine ft_pack_iq4_nl_block_ref(x, raw, blk_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: blk_off
    logical, intent(in) :: is_le
    real(real32) :: d
    integer :: j

    call ft_f16_encode_bytes(largest(x(1:FT_QK4_NL)) / 113.0_real32, raw, blk_off, is_le)
    d = ft_f16_decode_bytes(raw, blk_off, is_le)
    do j = 1, 16
      raw(blk_off + 1_int64 + int(j, int64)) = ft_i8_from_u8( &
        ior(nearest_code(ratio(x(j), d)), ishft(nearest_code(ratio(x(j + 16), d)), 4)))
    end do
  end subroutine ft_pack_iq4_nl_block_ref

  pure subroutine ft_pack_q5_1_block_ref(x, raw, blk_off, is_le)
    real(real32), contiguous, intent(in) :: x(:)
    integer(int8), contiguous, intent(inout) :: raw(:)
    integer(int64), intent(in) :: blk_off
    logical, intent(in) :: is_le
    real(real32) :: d, m, low, high
    integer(int32) :: code(0:31)
    integer(int64) :: bits
    integer :: j

    low = 0.0_real32
    high = 0.0_real32
    do j = 1, 32
      if (.not. ieee_is_finite(x(j))) cycle
      low = min(low, x(j))
      high = max(high, x(j))
    end do
    call ft_f16_encode_bytes((high - low) / 31.0_real32, raw, blk_off, is_le)
    call ft_f16_encode_bytes(low, raw, blk_off + 2_int64, is_le)
    d = ft_f16_decode_bytes(raw, blk_off, is_le)
    m = ft_f16_decode_bytes(raw, blk_off + 2_int64, is_le)
    bits = 0_int64
    do j = 0, 31
      code(j) = nint(max(0.0_real32, min(31.0_real32, ratio(x(j + 1) - m, d))), int32)
      if (code(j) > 15_int32) bits = ibset(bits, j)
    end do
    call ft_encode_u32(bits, raw, blk_off + 4_int64, is_le)
    do j = 0, 15
      raw(blk_off + 8_int64 + int(j, int64)) = &
        ft_i8_from_u8(ior(iand(code(j), 15_int32), ishft(iand(code(j + 16), 15_int32), 4)))
    end do
  end subroutine ft_pack_q5_1_block_ref

end module ft_lowbit_ref
