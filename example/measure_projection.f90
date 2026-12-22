! Synthetic Q4_K and Q6_K feed-forward projections with no model file.
program measure_projection
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_f16, only: ft_f16_init_lut
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q6_K_BYTES, ft_quantize_q8_k_ref, &
    ft_pack_q4_k_block_ref, ft_pack_q6_k_block_ref
  use ft_kernels_par, only: FT_PREFILL_TBLK, ft_matmul_q4_k_dc, ft_matmul_q6_k_dc, ft_quantize_q8_k_wide
  use ft_kernels_opt, only: ft_matvec_q4_k_opt, ft_matvec_q6_k_opt
  implicit none
  integer(int64) :: hz

  call ft_f16_init_lut()
  call system_clock(count_rate=hz)
  if (hz < 1) error stop "no clock"
  call measure(2048, 6144, 4)
  call measure(6144, 2048, 6)
contains
  subroutine measure(n, rows, bits)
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
      offset = 1_int64 + j*bytes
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
  end subroutine measure
end program measure_projection
