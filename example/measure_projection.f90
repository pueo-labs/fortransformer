! Synthetic Q4_K, Q6_K, Q8_0, and fused Gate+Up feed-forward projections with no model file.
! Pass --breakdown to additionally time pack, unpack, integer dot, and rescale stages separately.
! Pass --compare-i8 to benchmark int16 vs int8 byte-product Q4_K and Q6_K paths side-by-side.
program measure_projection
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_f16, only: ft_f16_init_lut
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, ft_quantize_q8_0_ref, ft_quantize_q8_0_bytes_ref
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q6_K_BYTES, ft_quantize_q8_k_ref, &
    ft_pack_q4_k_block_ref, ft_pack_q6_k_block_ref
  use ft_kernels_par, only: FT_PREFILL_TBLK, ft_kquant_dot_i8_active, &
    ft_matvec_q4_k_dc, ft_matvec_q6_k_dc, ft_matvec_q4_k_i8_dc, ft_matvec_q6_k_i8_dc, &
    ft_matmul_q4_k_dc, ft_matmul_q6_k_dc, ft_matmul_q8_0_dc, &
    ft_matmul_q4_k_i8_dc, ft_matmul_q6_k_i8_dc, &
    ft_matmul_gate_up_q4_k_dc, ft_matmul_gate_up_q4_k_i8_dc, &
    ft_matmul_gate_up_q6_k_dc, ft_matmul_gate_up_q6_k_i8_dc, &
    ft_quantize_q8_k_wide
  use ft_kernels_opt, only: ft_matvec_q4_k_opt, ft_matvec_q6_k_opt, ft_matvec_q8_0_opt
  implicit none
  integer(int64) :: hz
  integer :: argc, iarg
  character(len=64) :: arg
  logical :: do_breakdown, do_compare_i8

  call ft_f16_init_lut()
  call system_clock(count_rate=hz)
  if (hz < 1) error stop "no clock"

  do_breakdown = .false.
  do_compare_i8 = .false.
  argc = command_argument_count()
  do iarg = 1, argc
    call get_command_argument(iarg, arg)
    if (trim(arg) == "--breakdown") do_breakdown = .true.
    if (trim(arg) == "--compare-i8") do_compare_i8 = .true.
  end do

  if (do_compare_i8) then
    print '(a,l1)', "DOT_I8 compile-time default active=", ft_kquant_dot_i8_active()
    call measure_i8_compare(2048, 6144, 4)
    call measure_i8_compare(6144, 2048, 6)
    stop
  end if

  call measure_k(2048, 6144, 4)
  call measure_k(6144, 2048, 6)
  call measure_q8(2048, 6144)
  call measure_gate_up_q4k(2048, 6144)
  if (do_breakdown) then
    call measure_stage_breakdown(2048, 6144, 4)
    call measure_stage_breakdown(6144, 2048, 6)
  end if
contains
  subroutine measure_k(n, rows, bits)
    integer, intent(in) :: n, rows, bits
    integer, parameter :: widths(*) = [1, 3, 4, 7, 15, 16, 31, 63, 64, 65]
    integer, parameter :: cols = maxval(widths)
    integer(int8), allocatable :: weights(:), q(:, :)
    integer(int16), allocatable :: wide(:, :)
    integer(int32), allocatable :: sums(:, :)
    real(real32), allocatable :: scales(:, :), y(:, :), ref(:, :), x(:, :)
    real(real32) :: block(FT_QK_K)
    integer :: i, j, bytes, t, nb, rep, k, start, last_col, chunk
    integer(int64) :: first, packed, last, offset
    real(real64) :: ms(0:5), pack_ms(0:5)

    bytes = merge(FT_Q4_K_BYTES, FT_Q6_K_BYTES, bits == 4)
    allocate(weights(rows*(n/FT_QK_K)*bytes), q(n,cols), wide(n,cols), sums(16*(n/FT_QK_K),cols), &
             scales(n/FT_QK_K,cols), y(rows,cols), ref(rows,cols), x(n,cols))
    do j = 0, rows*(n/FT_QK_K)-1
      offset = 1_int64 + int(j, int64) * int(bytes, int64)
      do i = 1, FT_QK_K
        block(i) = real(mod(67*i+31*j, 509)-254, real32)/256
      end do
      if (bits == 4) then
        call ft_pack_q4_k_block_ref(block, weights, offset, .true.)
      else
        call ft_pack_q6_k_block_ref(block, weights, offset, .true.)
      end if
    end do
    do t = 1, cols
      do i = 1, n
        x(i,t) = real(mod(53*i+71*t, 251)-125, real32)/128
      end do
      call ft_quantize_q8_k_ref(x(:,t), n, scales(:,t), q(:,t), sums(:,t))
      if (bits == 4) then
        call ft_matvec_q4_k_opt(ref(:,t), weights, n, rows, .true., scales(:,t), q(:,t), sums(:,t))
      else
        call ft_matvec_q6_k_opt(ref(:,t), weights, n, rows, .true., scales(:,t), q(:,t))
      end if
    end do
    do k = 1, size(widths)
      nb = widths(k)
      do rep = 0, ubound(ms,1)
        call system_clock(first)
        do t = 1, nb
          call ft_quantize_q8_k_wide(x(:,t), n, scales(:,t), wide(:,t), sums(:,t))
        end do
        call system_clock(packed)
        ! Never pass a 65th column to a fixed-size kernel. Exercise the
        ! same 64 + 1 boundary as a larger prefill with a short final tile.
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          if (bits == 4) then
            call ft_matmul_q4_k_dc(y(:,start:last_col), weights, n, rows, .true., &
              scales(:,start:last_col), wide(:,start:last_col), sums(:,start:last_col), chunk)
          else
            call ft_matmul_q6_k_dc(y(:,start:last_col), weights, n, rows, .true., &
              scales(:,start:last_col), wide(:,start:last_col), chunk)
          end if
        end do
        call system_clock(last)
        pack_ms(rep) = real(packed-first,real64)*1000/real(hz,real64)
        ms(rep) = real(last-packed,real64)*1000/real(hz,real64)
        do t = 1, nb
          do i = 1, rows
            if (transfer(ref(i,t),0_int32) /= transfer(y(i,t),0_int32)) error stop "projection mismatch"
          end do
        end do
      end do
      print '(a,i0,a,i0,a,5f12.4)', "Q", bits, "_K columns=", nb, " pack ms", pack_ms(1:)
      print '(a,i0,a,i0,a,5f12.4)', "Q", bits, "_K columns=", nb, " projection ms", ms(1:)
    end do
  end subroutine measure_k

  subroutine measure_q8(n, rows)
    integer, intent(in) :: n, rows
    integer, parameter :: widths(*) = [1, 3, 4, 7, 15, 16, 31, 63, 64, 65]
    integer, parameter :: cols = maxval(widths)
    integer(int8), allocatable :: weights(:), q(:, :)
    real(real32), allocatable :: scales(:, :), y(:, :), ref(:, :), x(:, :), wrow(:)
    integer :: i, j, t, nb, rep, k, start, last_col, chunk
    integer(int64) :: first, packed, last, offset
    real(real64) :: ms(0:5), pack_ms(0:5)

    allocate(weights(rows*(n/FT_QK8_0)*FT_Q8_0_BYTES), q(n,cols), scales(n/FT_QK8_0,cols), &
             y(rows,cols), ref(rows,cols), x(n,cols), wrow(n))
    do j = 1, rows
      do i = 1, n
        wrow(i) = real(mod(67*i+31*j, 509)-254, real32)/256
      end do
      offset = 1_int64 + int(j - 1, int64) * int((n / FT_QK8_0) * FT_Q8_0_BYTES, int64)
      call ft_quantize_q8_0_bytes_ref(wrow, n, weights, offset, .true.)
    end do
    do t = 1, cols
      do i = 1, n
        x(i,t) = real(mod(53*i+71*t, 251)-125, real32)/128
      end do
      call ft_quantize_q8_0_ref(x(:,t), n, scales(:,t), q(:,t))
      call ft_matvec_q8_0_opt(ref(:,t), weights, n, rows, .true., scales(:,t), q(:,t))
    end do
    do k = 1, size(widths)
      nb = widths(k)
      do rep = 0, ubound(ms,1)
        call system_clock(first)
        do t = 1, nb
          call ft_quantize_q8_0_ref(x(:,t), n, scales(:,t), q(:,t))
        end do
        call system_clock(packed)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_q8_0_dc(y(:,start:last_col), weights, n, rows, .true., &
            scales(:,start:last_col), q(:,start:last_col), chunk)
        end do
        call system_clock(last)
        pack_ms(rep) = real(packed-first,real64)*1000/real(hz,real64)
        ms(rep) = real(last-packed,real64)*1000/real(hz,real64)
        do t = 1, nb
          do i = 1, rows
            if (transfer(ref(i,t),0_int32) /= transfer(y(i,t),0_int32)) error stop "Q8_0 projection mismatch"
          end do
        end do
      end do
      print '(a,i0,a,5f12.4)', "Q8_0 columns=", nb, " pack ms", pack_ms(1:)
      print '(a,i0,a,5f12.4)', "Q8_0 columns=", nb, " projection ms", ms(1:)
    end do
  end subroutine measure_q8

  subroutine measure_gate_up_q4k(n, rows)
    integer, intent(in) :: n, rows
    integer, parameter :: widths(*) = [1, 3, 4, 7, 15, 16, 31, 63, 64, 65]
    integer, parameter :: cols = maxval(widths)
    integer(int8), allocatable :: wg(:), wu(:), q(:, :)
    integer(int16), allocatable :: wide(:, :)
    integer(int32), allocatable :: sums(:, :)
    real(real32), allocatable :: scales(:, :), yg(:, :), yu(:, :), rg(:, :), ru(:, :), x(:, :)
    real(real32) :: block(FT_QK_K)
    integer :: i, j, t, nb, rep, k, start, last_col, chunk
    integer(int64) :: t0, t1, offset
    real(real64) :: sep_ms(0:5), fus_ms(0:5)

    allocate(wg(rows*(n/FT_QK_K)*FT_Q4_K_BYTES), wu(rows*(n/FT_QK_K)*FT_Q4_K_BYTES), &
             q(n,cols), wide(n,cols), sums(16*(n/FT_QK_K),cols), scales(n/FT_QK_K,cols), &
             yg(rows,cols), yu(rows,cols), rg(rows,cols), ru(rows,cols), x(n,cols))
    do j = 0, rows*(n/FT_QK_K)-1
      offset = 1_int64 + int(j, int64) * int(FT_Q4_K_BYTES, int64)
      do i = 1, FT_QK_K
        block(i) = real(mod(67*i+31*j, 509)-254, real32)/256
      end do
      call ft_pack_q4_k_block_ref(block, wg, offset, .true.)
      do i = 1, FT_QK_K
        block(i) = real(mod(43*i+59*j, 509)-254, real32)/256
      end do
      call ft_pack_q4_k_block_ref(block, wu, offset, .true.)
    end do
    do t = 1, cols
      do i = 1, n
        x(i,t) = real(mod(53*i+71*t, 251)-125, real32)/128
      end do
      call ft_quantize_q8_k_ref(x(:,t), n, scales(:,t), q(:,t), sums(:,t))
      call ft_quantize_q8_k_wide(x(:,t), n, scales(:,t), wide(:,t), sums(:,t))
      call ft_matvec_q4_k_opt(rg(:,t), wg, n, rows, .true., scales(:,t), q(:,t), sums(:,t))
      call ft_matvec_q4_k_opt(ru(:,t), wu, n, rows, .true., scales(:,t), q(:,t), sums(:,t))
    end do
    do k = 1, size(widths)
      nb = widths(k)
      do rep = 0, ubound(sep_ms,1)
        call system_clock(t0)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_q4_k_dc(yg(:,start:last_col), wg, n, rows, .true., &
            scales(:,start:last_col), wide(:,start:last_col), sums(:,start:last_col), chunk)
          call ft_matmul_q4_k_dc(yu(:,start:last_col), wu, n, rows, .true., &
            scales(:,start:last_col), wide(:,start:last_col), sums(:,start:last_col), chunk)
        end do
        call system_clock(t1)
        sep_ms(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

        call system_clock(t0)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          call ft_matmul_gate_up_q4_k_dc(yg(:,start:last_col), yu(:,start:last_col), wg, wu, &
            n, rows, .true., scales(:,start:last_col), wide(:,start:last_col), sums(:,start:last_col), chunk)
        end do
        call system_clock(t1)
        fus_ms(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

        do t = 1, nb
          do i = 1, rows
            if (transfer(rg(i,t),0_int32) /= transfer(yg(i,t),0_int32)) error stop "fused gate mismatch"
            if (transfer(ru(i,t),0_int32) /= transfer(yu(i,t),0_int32)) error stop "fused up mismatch"
          end do
        end do
      end do
      print '(a,i0,a,5f12.4)', "Q4_K_GU columns=", nb, " separate ms", sep_ms(1:)
      print '(a,i0,a,5f12.4)', "Q4_K_GU columns=", nb, " fused ms", fus_ms(1:)
    end do
  end subroutine measure_gate_up_q4k

  !> Profile activation quant/pack, weight unpack, integer dot, and rescale separately.
  subroutine measure_stage_breakdown(n, rows, bits)
    integer, intent(in) :: n, rows, bits
    integer, parameter :: widths(3) = [4, 16, 64]
    integer, parameter :: cols = 64
    integer(int8), allocatable :: weights(:)
    integer(int16), allocatable :: wide(:, :), coeff(:, :), act_p(:, :, :)
    integer(int32), allocatable :: sums(:, :), acc(:, :), pair_t(:, :, :)
    real(real32), allocatable :: scales(:, :), scale_t(:, :), x(:, :), y(:, :)
    real(real32) :: block(FT_QK_K), sumf(cols), s_sum
    integer(int16) :: sc(0:7), mn(0:7), q0, q1, q2, code, lo, hi, s0, s2, s4, s6, low, next, high
    integer :: i, j, b, g, l, half, t, k, nb, n_sb, bytes, tc, base
    integer(int64) :: t0, t1, offset, checksum
    integer(int32) :: sumi
    real(real64) :: ms_quant, ms_panel, ms_unpack, ms_dot, ms_rescale

    n_sb = n / FT_QK_K
    bytes = merge(FT_Q4_K_BYTES, FT_Q6_K_BYTES, bits == 4)
    allocate(weights(rows*n_sb*bytes), wide(n,cols), sums(16*n_sb,cols), scales(n_sb,cols), &
             scale_t(cols, 0:n_sb-1), pair_t(cols, 0:7, 0:n_sb-1), &
             x(n,cols), y(rows,cols), coeff(FT_QK_K, 4), act_p(FT_QK_K, cols, 0:n_sb-1), acc(cols, 4))
    do j = 0, rows*n_sb-1
      offset = 1_int64 + int(j, int64) * int(bytes, int64)
      do i = 1, FT_QK_K
        block(i) = real(mod(67*i+31*j, 509)-254, real32)/256
      end do
      if (bits == 4) then
        call ft_pack_q4_k_block_ref(block, weights, offset, .true.)
      else
        call ft_pack_q6_k_block_ref(block, weights, offset, .true.)
      end if
    end do
    do t = 1, cols
      do i = 1, n
        x(i,t) = real(mod(53*i+71*t, 251)-125, real32)/128
      end do
    end do

    do k = 1, size(widths)
      nb = widths(k)
      call system_clock(t0)
      do t = 1, nb
        call ft_quantize_q8_k_wide(x(:,t), n, scales(:,t), wide(:,t), sums(:,t))
      end do
      call system_clock(t1)
      ms_quant = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      call system_clock(t0)
      do b = 0, n_sb - 1
        base = b * FT_QK_K
        do t = 1, nb
          scale_t(t, b) = scales(b + 1, t)
          do l = 1, FT_QK_K
            act_p(l, t, b) = wide(base + l, t)
          end do
        end do
        if (bits == 4) then
          do g = 0, 7
            do t = 1, nb
              pair_t(t, g, b) = sums(16 * b + 2 * g + 1, t) + sums(16 * b + 2 * g + 2, t)
            end do
          end do
        end if
      end do
      call system_clock(t1)
      ms_panel = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      checksum = 0_int64
      call system_clock(t0)
      do j = 1, rows
        do b = 0, n_sb - 1
          offset = int(j - 1, int64) * int(n_sb, int64) * int(bytes, int64) + int(b, int64) * int(bytes, int64) + 1_int64
          if (bits == 4) then
            do g = 0, 3
              q0 = weights(offset + 4_int64 + int(g, int64))
              q1 = weights(offset + 8_int64 + int(g, int64))
              q2 = weights(offset + 12_int64 + int(g, int64))
              sc(g) = iand(q0, 63_int16)
              mn(g) = iand(q1, 63_int16)
              sc(g + 4) = ior(iand(q2, 15_int16), iand(q0, 192_int16) / 4_int16)
              mn(g + 4) = ior(iand(q2, 240_int16) / 16_int16, iand(q1, 192_int16) / 4_int16)
            end do
            do g = 0, 3
              do l = 0, 31
                code = weights(offset + 16_int64 + int(32 * g + l, int64))
                lo = sc(2 * g) * iand(code, 15_int16)
                hi = sc(2 * g + 1) * (iand(code, 240_int16) / 16_int16)
                coeff(64 * g + l + 1, 1) = lo
                coeff(64 * g + l + 33, 1) = hi
              end do
            end do
          else
            do half = 0, 1
              do i = 0, 1
                s0 = weights(offset + int(192 + 8 * half + i, int64))
                s2 = weights(offset + int(194 + 8 * half + i, int64))
                s4 = weights(offset + int(196 + 8 * half + i, int64))
                s6 = weights(offset + int(198 + 8 * half + i, int64))
                do l = 0, 15
                  low = weights(offset + int(64 * half + 16 * i + l, int64))
                  next = weights(offset + int(64 * half + 32 + 16 * i + l, int64))
                  high = weights(offset + int(128 + 32 * half + 16 * i + l, int64))
                  coeff(128 * half + 16 * i + l + 1, 1) = &
                    s0 * (ior(iand(low, 15_int16), iand(high, 3_int16) * 16_int16) - 32_int16)
                  coeff(128 * half + 16 * (i + 2) + l + 1, 1) = &
                    s2 * (ior(iand(next, 15_int16), iand(high, 12_int16) * 4_int16) - 32_int16)
                  coeff(128 * half + 16 * (i + 4) + l + 1, 1) = &
                    s4 * (ior(iand(low, 240_int16) / 16_int16, iand(high, 48_int16)) - 32_int16)
                  coeff(128 * half + 16 * (i + 6) + l + 1, 1) = &
                    s6 * (ior(iand(next, 240_int16) / 16_int16, iand(high, 192_int16) / 4_int16) - 32_int16)
                end do
              end do
            end do
          end if
          checksum = checksum + int(coeff(1, 1), int64)
        end do
      end do
      call system_clock(t1)
      ms_unpack = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      coeff(:, 2) = coeff(:, 1)
      coeff(:, 3) = coeff(:, 1)
      coeff(:, 4) = coeff(:, 1)
      call system_clock(t0)
      do j = 1, rows, 4
        do b = 0, n_sb - 1
          do tc = 1, nb, 2
            acc(tc, 1) = 0_int32; acc(tc, 2) = 0_int32; acc(tc, 3) = 0_int32; acc(tc, 4) = 0_int32
            acc(tc + 1, 1) = 0_int32; acc(tc + 1, 2) = 0_int32; acc(tc + 1, 3) = 0_int32; acc(tc + 1, 4) = 0_int32
            do l = 1, FT_QK_K
              acc(tc, 1) = acc(tc, 1) + int(coeff(l, 1), int32) * int(act_p(l, tc, b), int32)
              acc(tc, 2) = acc(tc, 2) + int(coeff(l, 2), int32) * int(act_p(l, tc, b), int32)
              acc(tc, 3) = acc(tc, 3) + int(coeff(l, 3), int32) * int(act_p(l, tc, b), int32)
              acc(tc, 4) = acc(tc, 4) + int(coeff(l, 4), int32) * int(act_p(l, tc, b), int32)
              acc(tc + 1, 1) = acc(tc + 1, 1) + int(coeff(l, 1), int32) * int(act_p(l, tc + 1, b), int32)
              acc(tc + 1, 2) = acc(tc + 1, 2) + int(coeff(l, 2), int32) * int(act_p(l, tc + 1, b), int32)
              acc(tc + 1, 3) = acc(tc + 1, 3) + int(coeff(l, 3), int32) * int(act_p(l, tc + 1, b), int32)
              acc(tc + 1, 4) = acc(tc + 1, 4) + int(coeff(l, 4), int32) * int(act_p(l, tc + 1, b), int32)
            end do
          end do
          checksum = checksum + int(acc(1, 1), int64)
        end do
      end do
      call system_clock(t1)
      ms_dot = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      s_sum = 0.0_real32
      call system_clock(t0)
      do j = 1, rows
        do t = 1, nb
          sumf(t) = 0.0_real32
        end do
        do b = 0, n_sb - 1
          if (bits == 4) then
            do t = 1, nb
              sumi = pair_t(t, 0, b) * mn(0) + pair_t(t, 1, b) * mn(1) + &
                     pair_t(t, 2, b) * mn(2) + pair_t(t, 3, b) * mn(3) + &
                     pair_t(t, 4, b) * mn(4) + pair_t(t, 5, b) * mn(5) + &
                     pair_t(t, 6, b) * mn(6) + pair_t(t, 7, b) * mn(7)
              sumf(t) = sumf(t) + (0.01_real32 * scale_t(t, b)) * real(acc(t, 1), real32) - &
                        (0.005_real32 * scale_t(t, b)) * real(sumi, real32)
            end do
          else
            do t = 1, nb
              sumf(t) = sumf(t) + (0.01_real32 * scale_t(t, b)) * real(acc(t, 1), real32)
            end do
          end if
        end do
        do t = 1, nb
          y(j, t) = sumf(t)
        end do
        s_sum = s_sum + sumf(1)
      end do
      call system_clock(t1)
      ms_rescale = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      if (checksum == huge(0_int64) .and. s_sum > 1.0e30_real32) print *, checksum, s_sum
      print '(a,i0,a,i0,a,5f10.4)', "BREAKDOWN Q", bits, "_K nb=", nb, &
        " quant/panel/unpack/dot/rescale ms", ms_quant, ms_panel, ms_unpack, ms_dot, ms_rescale
    end do
  end subroutine measure_stage_breakdown

  !> Paired alternating A-B timing of default path vs int8 byte-product dot path
  !> for Q4_K / Q6_K single-token matvec, batched matmul (1..65), and fused Gate+Up.
  subroutine measure_i8_compare(n, rows, bits)
    integer, intent(in) :: n, rows, bits
    integer, parameter :: widths(*) = [1, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65]
    integer, parameter :: cols = maxval(widths)
    integer(int8), allocatable :: wg(:), wu(:), q(:, :)
    integer(int16), allocatable :: wide(:, :)
    integer(int32), allocatable :: sums(:, :)
    real(real32), allocatable :: scales(:, :), x(:, :), y1(:, :), y2(:, :), yg(:, :), yu(:, :)
    real(real32), allocatable :: ref_g(:, :), ref_u(:, :), v1(:), v2(:)
    real(real32) :: block(FT_QK_K)
    integer :: i, j, bytes, t, nb, rep, k, start, last_col, chunk
    integer(int64) :: t0, t1, offset
    real(real64) :: ms_def(0:5), ms_i8(0:5), med_def, med_i8

    bytes = merge(FT_Q4_K_BYTES, FT_Q6_K_BYTES, bits == 4)
    allocate(wg(rows*(n/FT_QK_K)*bytes), wu(rows*(n/FT_QK_K)*bytes), &
             q(n, cols), wide(n, cols), sums(16*(n/FT_QK_K), cols), scales(n/FT_QK_K, cols), &
             x(n, cols), y1(rows, cols), y2(rows, cols), yg(rows, cols), yu(rows, cols), &
             ref_g(rows, cols), ref_u(rows, cols), v1(rows), v2(rows))
    do j = 0, rows*(n/FT_QK_K) - 1
      offset = 1_int64 + int(j, int64) * int(bytes, int64)
      do i = 1, FT_QK_K
        block(i) = real(mod(67*i + 31*j, 509) - 254, real32) / 256.0_real32
      end do
      if (bits == 4) then
        call ft_pack_q4_k_block_ref(block, wg, offset, .true.)
      else
        call ft_pack_q6_k_block_ref(block, wg, offset, .true.)
      end if
      do i = 1, FT_QK_K
        block(i) = real(mod(43*i + 59*j, 509) - 254, real32) / 256.0_real32
      end do
      if (bits == 4) then
        call ft_pack_q4_k_block_ref(block, wu, offset, .true.)
      else
        call ft_pack_q6_k_block_ref(block, wu, offset, .true.)
      end if
    end do
    do t = 1, cols
      do i = 1, n
        x(i, t) = real(mod(53*i + 71*t, 251) - 125, real32) / 128.0_real32
      end do
      call ft_quantize_q8_k_ref(x(:, t), n, scales(:, t), q(:, t), sums(:, t))
      call ft_quantize_q8_k_wide(x(:, t), n, scales(:, t), wide(:, t), sums(:, t))
      if (bits == 4) then
        call ft_matvec_q4_k_opt(ref_g(:, t), wg, n, rows, .true., scales(:, t), q(:, t), sums(:, t))
        call ft_matvec_q4_k_opt(ref_u(:, t), wu, n, rows, .true., scales(:, t), q(:, t), sums(:, t))
      else
        call ft_matvec_q6_k_opt(ref_g(:, t), wg, n, rows, .true., scales(:, t), q(:, t))
        call ft_matvec_q6_k_opt(ref_u(:, t), wu, n, rows, .true., scales(:, t), q(:, t))
      end if
    end do

    ! Single-token matvec A-B
    do rep = 0, 5
      call system_clock(t0)
      if (bits == 4) then
        call ft_matvec_q4_k_dc(v1, wg, n, rows, .true., scales(:, 1), q(:, 1), sums(:, 1))
      else
        call ft_matvec_q6_k_dc(v1, wg, n, rows, .true., scales(:, 1), q(:, 1))
      end if
      call system_clock(t1)
      ms_def(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      call system_clock(t0)
      if (bits == 4) then
        call ft_matvec_q4_k_i8_dc(v2, wg, n, rows, .true., scales(:, 1), q(:, 1), sums(:, 1))
      else
        call ft_matvec_q6_k_i8_dc(v2, wg, n, rows, .true., scales(:, 1), q(:, 1))
      end if
      call system_clock(t1)
      ms_i8(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      do i = 1, rows
        if (transfer(ref_g(i, 1), 0_int32) /= transfer(v1(i), 0_int32)) error stop "matvec default mismatch"
        if (transfer(ref_g(i, 1), 0_int32) /= transfer(v2(i), 0_int32)) error stop "matvec i8 mismatch"
      end do
    end do
    med_def = median5(ms_def(1:5))
    med_i8 = median5(ms_i8(1:5))
    print '(a,i0,a,f10.4,a,f10.4,a,f7.2,a)', "I8_CMP Q", bits, "_K matvec     def_ms=", med_def, &
      "  i8_ms=", med_i8, "  ratio=", med_def / max(med_i8, 1.0e-9_real64), "x  T0=EXACT"

    ! Batched matmul A-B
    do k = 1, size(widths)
      nb = widths(k)
      do rep = 0, 5
        call system_clock(t0)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          if (bits == 4) then
            call ft_matmul_q4_k_dc(y1(:, start:last_col), wg, n, rows, .true., &
              scales(:, start:last_col), wide(:, start:last_col), sums(:, start:last_col), chunk)
          else
            call ft_matmul_q6_k_dc(y1(:, start:last_col), wg, n, rows, .true., &
              scales(:, start:last_col), wide(:, start:last_col), chunk)
          end if
        end do
        call system_clock(t1)
        ms_def(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

        call system_clock(t0)
        do start = 1, nb, FT_PREFILL_TBLK
          last_col = min(nb, start + FT_PREFILL_TBLK - 1)
          chunk = last_col - start + 1
          if (bits == 4) then
            call ft_matmul_q4_k_i8_dc(y2(:, start:last_col), wg, n, rows, .true., &
              scales(:, start:last_col), wide(:, start:last_col), sums(:, start:last_col), chunk)
          else
            call ft_matmul_q6_k_i8_dc(y2(:, start:last_col), wg, n, rows, .true., &
              scales(:, start:last_col), wide(:, start:last_col), chunk)
          end if
        end do
        call system_clock(t1)
        ms_i8(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

        do t = 1, nb
          do i = 1, rows
            if (transfer(ref_g(i, t), 0_int32) /= transfer(y1(i, t), 0_int32)) error stop "matmul default mismatch"
            if (transfer(ref_g(i, t), 0_int32) /= transfer(y2(i, t), 0_int32)) error stop "matmul i8 mismatch"
          end do
        end do
      end do
      med_def = median5(ms_def(1:5))
      med_i8 = median5(ms_i8(1:5))
      print '(a,i0,a,i2,a,f10.4,a,f10.4,a,f7.2,a)', "I8_CMP Q", bits, "_K nb=", nb, &
        "      def_ms=", med_def, "  i8_ms=", med_i8, "  ratio=", med_def / max(med_i8, 1.0e-9_real64), "x  T0=EXACT"
    end do

    ! Fused Gate+Up at nb=64
    nb = 64
    do rep = 0, 5
      call system_clock(t0)
      if (bits == 4) then
        call ft_matmul_gate_up_q4_k_dc(yg(:, 1:nb), yu(:, 1:nb), wg, wu, n, rows, .true., &
          scales(:, 1:nb), wide(:, 1:nb), sums(:, 1:nb), nb)
      else
        call ft_matmul_gate_up_q6_k_dc(yg(:, 1:nb), yu(:, 1:nb), wg, wu, n, rows, .true., &
          scales(:, 1:nb), wide(:, 1:nb), nb)
      end if
      call system_clock(t1)
      ms_def(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      call system_clock(t0)
      if (bits == 4) then
        call ft_matmul_gate_up_q4_k_i8_dc(y1(:, 1:nb), y2(:, 1:nb), wg, wu, n, rows, .true., &
          scales(:, 1:nb), wide(:, 1:nb), sums(:, 1:nb), nb)
      else
        call ft_matmul_gate_up_q6_k_i8_dc(y1(:, 1:nb), y2(:, 1:nb), wg, wu, n, rows, .true., &
          scales(:, 1:nb), wide(:, 1:nb), nb)
      end if
      call system_clock(t1)
      ms_i8(rep) = real(t1 - t0, real64) * 1000.0_real64 / real(hz, real64)

      do t = 1, nb
        do i = 1, rows
          if (transfer(ref_g(i, t), 0_int32) /= transfer(yg(i, t), 0_int32)) error stop "gate_up def g mismatch"
          if (transfer(ref_u(i, t), 0_int32) /= transfer(yu(i, t), 0_int32)) error stop "gate_up def u mismatch"
          if (transfer(ref_g(i, t), 0_int32) /= transfer(y1(i, t), 0_int32)) error stop "gate_up i8 g mismatch"
          if (transfer(ref_u(i, t), 0_int32) /= transfer(y2(i, t), 0_int32)) error stop "gate_up i8 u mismatch"
        end do
      end do
    end do
    med_def = median5(ms_def(1:5))
    med_i8 = median5(ms_i8(1:5))
    print '(a,i0,a,f10.4,a,f10.4,a,f7.2,a)', "I8_CMP Q", bits, "_K gate_up64  def_ms=", med_def, &
      "  i8_ms=", med_i8, "  ratio=", med_def / max(med_i8, 1.0e-9_real64), "x  T0=EXACT"
  end subroutine measure_i8_compare

  pure real(real64) function median5(a) result(m)
    real(real64), intent(in) :: a(5)
    real(real64) :: v(5), tmp
    integer :: i, j

    v = a
    do i = 1, 4
      do j = i + 1, 5
        if (v(j) < v(i)) then
          tmp = v(i); v(i) = v(j); v(j) = tmp
        end if
      end do
    end do
    m = v(3)
  end function median5
end program measure_projection
