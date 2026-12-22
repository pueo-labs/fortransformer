!> Q3_K, IQ4_XS, IQ4_NL and Q5_1 weights. The expected checksums come from the generic
!> C code of llama.cpp b13043, compiled alone and run on the same bytes.
program test_lowbit
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_FORMAT
  use ft_f16, only: ft_f16_decode_bytes
  use ft_gguf, only: GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1, GGML_TYPE_Q6_K
  use ft_kquants_ref, only: ft_quantize_q8_k_ref
  use ft_quant_ref, only: ft_quantize_q8_0_ref
  use ft_lowbit_ref, only: ft_dequant_q5_1_row_ref, ft_matvec_q5_1_ref, ft_pack_q5_1_block_ref, &
                           ft_dequant_q3_k_row_ref, ft_dequant_iq4_xs_row_ref, ft_dequant_iq4_nl_row_ref, &
                           ft_matvec_q3_k_ref, ft_matvec_iq4_xs_ref, ft_matvec_iq4_nl_ref, &
                           ft_pack_q3_k_block_ref, ft_pack_iq4_xs_block_ref, ft_pack_iq4_nl_block_ref
  use ft_kernels_par, only: FT_QT_Q3_K, FT_QT_IQ4_XS, FT_QT_IQ4_NL, FT_QT_Q5_1, FT_PREFILL_TBLK, ft_matvec_lowbit, &
                            ft_matmul_lowbit_dc, ft_matmul_smallblock_dc, ft_quantize_q8_k_wide
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_workspace_init, ft_model_cache_init
  use ft_forward, only: ft_forward_token_ref, ft_prefill_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_quant_gguf
  implicit none
  character(len=*), parameter :: path = "test_lowbit.tmp"
  character(len=6), parameter :: NAMES(4) = [character(len=6) :: "Q3_K", "IQ4_XS", "IQ4_NL", "Q5_1"]
  integer, parameter :: BYTES(4) = [110, 136, 18, 24], BLOCK(4) = [256, 256, 32, 32], SCALE_AT(4) = [108, 0, 0, 0]
  integer, parameter :: TAGS(4) = [FT_QT_Q3_K, FT_QT_IQ4_XS, FT_QT_IQ4_NL, FT_QT_Q5_1]
  integer(int32), parameter :: TYPES(4) = [GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1]
  integer(int64) :: seed
  integer :: failed = 0, kind

  call same_as_the_c_code()
  do kind = 1, 4
    call round_trip(kind)
    call every_path(kind)
    call whole_model(kind)
  end do
  call bad_shape()
  if (failed > 0) error stop 1
  print '(a)', "test_lowbit: all checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  integer function next_byte() result(b)
    seed = mod(seed * 1103515245_int64 + 12345_int64, 2147483648_int64)
    b = int(iand(ishft(seed, -16), 255_int64))
  end function next_byte

  pure integer(int8) function as_byte(u) result(b)
    integer, intent(in) :: u
    b = int(merge(u - 256, u, u > 127), int8)
  end function as_byte

  pure integer(int64) function fold(v) result(h)
    real(real32), intent(in) :: v(:)
    integer :: i
    h = 0_int64
    do i = 1, size(v)
      h = mod(h * 31_int64 + iand(int(transfer(v(i), 0_int32), int64), 4294967295_int64), 4294967296_int64)
    end do
  end function fold

  pure logical function same(a, b)
    real(real32), intent(in) :: a(:), b(:)
    same = all(transfer(a, [0_int32]) == transfer(b, [0_int32]))
  end function same

  pure subroutine decode(t, out, raw, n, is_le)
    integer, intent(in) :: t, n
    real(real32), intent(out) :: out(:)
    integer(int8), intent(in) :: raw(:)
    logical, intent(in) :: is_le
    select case (t)
    case (1); call ft_dequant_q3_k_row_ref(out, raw, 1_int64, n, is_le)
    case (2); call ft_dequant_iq4_xs_row_ref(out, raw, 1_int64, n, is_le)
    case (3); call ft_dequant_iq4_nl_row_ref(out, raw, 1_int64, n, is_le)
    case default; call ft_dequant_q5_1_row_ref(out, raw, 1_int64, n, is_le)
    end select
  end subroutine decode

  pure subroutine reference(t, y, raw, n_in, n_out, is_le, scales, act)
    integer, intent(in) :: t, n_in, n_out
    real(real32), intent(out) :: y(:)
    integer(int8), intent(in) :: raw(:), act(:)
    logical, intent(in) :: is_le
    real(real32), intent(in) :: scales(:)
    select case (t)
    case (1); call ft_matvec_q3_k_ref(y, raw, n_in, n_out, is_le, scales, act)
    case (2); call ft_matvec_iq4_xs_ref(y, raw, n_in, n_out, is_le, scales, act)
    case (3); call ft_matvec_iq4_nl_ref(y, raw, n_in, n_out, is_le, scales, act)
    case default; call ft_matvec_q5_1_ref(y, raw, n_in, n_out, is_le, scales, act)
    end select
  end subroutine reference

  pure subroutine pack(t, x, raw, off, is_le)
    integer, intent(in) :: t
    real(real32), intent(in) :: x(:)
    integer(int8), intent(inout) :: raw(:)
    integer(int64), intent(in) :: off
    logical, intent(in) :: is_le
    select case (t)
    case (1); call ft_pack_q3_k_block_ref(x, raw, off, is_le)
    case (2); call ft_pack_iq4_xs_block_ref(x, raw, off, is_le)
    case (3); call ft_pack_iq4_nl_block_ref(x, raw, off, is_le)
    case default; call ft_pack_q5_1_block_ref(x, raw, off, is_le)
    end select
  end subroutine pack

  !> Random bytes in every field, read in both byte orders.
  subroutine same_as_the_c_code()
    integer, parameter :: N = 512, ROWS = 3
    integer(int64), parameter :: DECODED(4) = [1053264512_int64, 3720529592_int64, 1070691200_int64, &
                                             1758023936_int64]
    integer(int64), parameter :: DOTS(4) = [876580702_int64, 3774743493_int64, 1186467640_int64, 0_int64]
    integer(int8) :: act(N), z_scale(2)
    integer(int8), allocatable :: raw(:), swapped(:)
    real(real32) :: scales(16), out(N * ROWS), y(ROWS)
    integer :: t, i, b, bits

    seed = 1957_int64
    do i = 1, N
      act(i) = int(max(-127, next_byte() - 128), int8)
    end do
    do t = 1, 4
      allocate (raw(ROWS * N / BLOCK(t) * BYTES(t)))
      do i = 1, size(raw)
        raw(i) = as_byte(next_byte())
      end do
      do b = 0, ROWS * N / BLOCK(t) - 1
        bits = 13312 + mod(37 * b, 1024) + 32768 * mod(b, 2)
        raw(b * BYTES(t) + SCALE_AT(t) + 1) = as_byte(mod(bits, 256))
        raw(b * BYTES(t) + SCALE_AT(t) + 2) = as_byte(bits / 256)
        if (t < 4) cycle
        bits = 12288 + mod(11 * b, 1024) ! the offset of Q5_1
        raw(b * BYTES(t) + 3) = as_byte(mod(bits, 256))
        raw(b * BYTES(t) + 4) = as_byte(bits / 256)
      end do
      scales = 0.0_real32
      scales(1:2) = [0.0123_real32, 0.0456_real32]
      if (t == 3) then
        do b = 0, 15
          z_scale = [as_byte(mod(10752 + 37 * b, 256)), as_byte((10752 + 37 * b) / 256)]
          scales(b + 1) = ft_f16_decode_bytes(z_scale, 1_int64, .true.)
        end do
      end if
      call decode(t, out, raw, N * ROWS, .true.)
      call check(fold(out) == DECODED(t), NAMES(t) // " decodes to the values of the C code")
      if (t < 4) then ! Q5_1 products round differently, see ft_lowbit_ref
        call reference(t, y, raw, N, ROWS, .true., scales, act)
        call check(fold(y) == DOTS(t), NAMES(t) // " products are those of the C code")
      end if

      swapped = raw
      do b = 0, ROWS * N / BLOCK(t) - 1
        i = b * BYTES(t) + SCALE_AT(t)
        swapped(i + 1:i + 2) = raw(i + 2:i + 1:-1)
        if (mod(t, 2) == 0) swapped(i + 3:i + 4) = raw(i + 4:i + 3:-1)
        if (t == 4) swapped(i + 5:i + 8) = raw(i + 8:i + 5:-1)
      end do
      call decode(t, out, swapped, N * ROWS, .false.)
      call check(fold(out) == DECODED(t), NAMES(t) // " in the other byte order")
      deallocate (raw)
    end do
  end subroutine same_as_the_c_code

  !> The encoder that makes the test files must give back about what it got.
  subroutine round_trip(t)
    integer, intent(in) :: t
    real(real32) :: x(256), back(256)
    integer(int8) :: raw(256 / BLOCK(t) * BYTES(t))
    integer :: i, b
    real(real64) :: err, power

    x = [(sin(0.37_real32 * real(i, real32)) * (1.0_real32 + 0.01_real32 * real(i, real32)), i=1, 256)]
    do b = 0, 256 / BLOCK(t) - 1
      call pack(t, x(b * BLOCK(t) + 1:(b + 1) * BLOCK(t)), raw, int(b * BYTES(t) + 1, int64), .true.)
    end do
    call decode(t, back, raw, 256, .true.)
    err = 0.0_real64
    power = 0.0_real64
    do i = 1, 256
      err = err + real(x(i) - back(i), real64)**2
      power = power + real(x(i), real64)**2
    end do
    call check(sqrt(err / power) < merge(0.2_real64, 0.1_real64, t == 1), NAMES(t) // " round trip")
    call pack(t, 0.0_real32 * x(1:BLOCK(t)), raw, 1_int64, .true.)
    call decode(t, back(1:BLOCK(t)), raw, BLOCK(t), .true.)
    call check(.not. any(abs(back(1:BLOCK(t))) > 0.0_real32), NAMES(t) // " keeps zeros")
  end subroutine round_trip

  !> One core, all cores and a batch give the same bits, near the reference.
  !> Random bytes and the largest values, at counts around whole blocks.
  subroutine every_path(t)
    integer, intent(in) :: t
    integer, parameter :: BLOCKS = 9, N = 256 * BLOCKS, ROWS = 7
    integer, parameter :: TOKENS(*) = [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 63, 64]
    integer(int8), allocatable :: raw(:), act(:, :)
    integer(int16), allocatable :: wide(:, :)
    integer(int32), allocatable :: sums(:, :)
    real(real32), allocatable :: scales(:, :), wide_scales(:, :), x(:), dec(:), y(:, :)
    real(real32) :: want(ROWS), one(ROWS), par(ROWS)
    real(real64) :: exact, size_of
    integer :: i, j, k, nb, fill, tok
    logical :: is_le

    allocate (raw(ROWS * N / BLOCK(t) * BYTES(t)), act(N, FT_PREFILL_TBLK), wide(N, FT_PREFILL_TBLK))
    allocate (sums(16 * BLOCKS, FT_PREFILL_TBLK), scales(N / BLOCK(t), FT_PREFILL_TBLK))
    allocate (wide_scales(BLOCKS, FT_PREFILL_TBLK), x(N), dec(N * ROWS), y(ROWS, FT_PREFILL_TBLK))
    do tok = 1, FT_PREFILL_TBLK
      x = [(real(mod(37 * i + 19 * tok, 255) - 127, real32), i=1, N)]
      if (tok == 2) x = -127.0_real32
      if (t > 2) then
        call ft_quantize_q8_0_ref(x, N, scales(:, tok), act(:, tok))
      else
        call ft_quantize_q8_k_ref(x, N, scales(:, tok), act(:, tok), sums(:, tok))
        call ft_quantize_q8_k_wide(x, N, wide_scales(:, tok), wide(:, tok), sums(:, tok))
      end if
    end do
    do fill = 1, 4
      is_le = mod(fill, 2) == 1
      do i = 1, size(raw)
        raw(i) = as_byte(next_byte())
        if (fill == 3) raw(i) = 0_int8
        if (fill == 4) raw(i) = -1_int8
      end do
      do i = 0, size(raw) / BYTES(t) - 1
        k = i * BYTES(t) + SCALE_AT(t)
        raw(k + merge(1, 2, is_le)) = as_byte(mod(37 * i, 256))
        raw(k + merge(2, 1, is_le)) = 52_int8
        if (t < 4) cycle
        raw(k + merge(3, 4, is_le)) = as_byte(mod(91 * i, 256)) ! the offset
        raw(k + merge(4, 3, is_le)) = -76_int8
      end do
      call decode(t, dec, raw, N * ROWS, is_le)
      do i = 1, size(TOKENS)
        nb = TOKENS(i)
        if (t > 2) then
          call ft_matmul_smallblock_dc(y, TAGS(t), raw, N, ROWS, is_le, scales, act, nb)
        else
          call ft_matmul_lowbit_dc(y, TAGS(t), raw, N, ROWS, is_le, wide_scales, wide, nb)
        end if
        do tok = 1, nb
          if (tok > 3 .and. tok < nb - 1) cycle
          call ft_matvec_lowbit(one, TAGS(t), raw, N, ROWS, is_le, scales(:, tok), act(:, tok), .false.)
          call ft_matvec_lowbit(par, TAGS(t), raw, N, ROWS, is_le, scales(:, tok), act(:, tok), .true.)
          call check(same(one, par) .and. same(one, y(:, tok)), NAMES(t) // " gives the same bits on every path")
          call reference(t, want, raw, N, ROWS, is_le, scales(:, tok), act(:, tok))
          do j = 1, ROWS
            exact = 0.0_real64
            size_of = 0.0_real64
            do k = 1, N
              associate (p => real(dec((j - 1) * N + k), real64) * real(act(k, tok), real64) * &
                              real(scales((k - 1) / BLOCK(t) + 1, tok), real64))
                exact = exact + p
                size_of = size_of + abs(p)
              end associate
            end do
            call check(abs(real(want(j), real64) - exact) < 1.0e-6_real64 * size_of, NAMES(t) // " reference near exact")
            call check(abs(real(one(j), real64) - exact) < 1.0e-6_real64 * size_of, NAMES(t) // " kernel near exact")
          end do
        end do
      end do
    end do
  end subroutine every_path

  subroutine whole_model(t)
    integer, intent(in) :: t
    integer(int32), parameter :: ids(5) = [1_int32, 2_int32, 3_int32, 271_int32, 276_int32]
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    real(real32), allocatable :: want(:), got(:)
    integer :: i, order, form

    do order = 1, 2
      if (allocated(model)) deallocate (model)
      allocate (model)
      call ft_gen_synthetic_llama_quant_gguf(path, 1, 256, 8, 4, 256, 32, TYPES(t), &
                                             merge(GGML_TYPE_Q6_K, TYPES(t), order == 1), order == 1, order == 2, st)
      if (ft_is_ok(st)) call ft_model_load(path, model, st)
      call wipe()
      call check(ft_is_ok(st), NAMES(t) // " model loads")
      if (.not. ft_is_ok(st)) return
      call ft_model_cache_init(model, kv, 32, st)
      call ft_workspace_init(ws, model%hp, st, 32)
      do form = 1, 4
        call ft_kv_cache_reset(kv)
        if (form == 4) then
          call ft_prefill_ref(model, kv, ws, ids, st, use_par=.true.)
        else
          do i = 1, size(ids)
            call ft_forward_token_ref(model, kv, ws, ids(i), i - 1, st, use_opt=form == 2, use_par=form == 3)
          end do
        end if
        call check(ft_is_ok(st), NAMES(t) // " model runs")
        if (form == 1) want = ws%logits
        if (form == 2) got = ws%logits
        if (form == 2) call check(maxval(abs(want - got)) < 1.0e-3_real32, NAMES(t) // " fast path near the reference")
        if (form > 2) call check(same(got, ws%logits), NAMES(t) // " fast paths agree")
      end do
    end do
  end subroutine whole_model

  !> A row that is not whole blocks must be refused.
  subroutine bad_shape()
    type(ft_model_t), allocatable :: model
    type(ft_status_t) :: st
    character(len=:), allocatable :: file
    integer :: u, n, at

    call ft_gen_synthetic_llama_quant_gguf(path, 1, 256, 8, 4, 256, 32, GGML_TYPE_IQ4_XS, GGML_TYPE_Q6_K, .true., .false., st)
    open (newunit=u, file=path, access="stream", form="unformatted", status="old", action="readwrite")
    inquire (unit=u, size=n)
    allocate (character(len=n) :: file)
    read (u) file
    ! Two dimensions of eight bytes each follow the name and the count.
    at = index(file, "blk.0.ffn_up.weight") + len("blk.0.ffn_up.weight") + 4
    write (u, pos=at) 128_int64, 512_int64
    close (u)
    allocate (model)
    call ft_model_load(path, model, st)
    call check(st%code == FT_ERR_FORMAT, "a row of half a block is refused")
    call wipe()
  end subroutine bad_shape

  subroutine wipe()
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe
end program test_lowbit
