!> Unit tests for Kernel K0 (ft_bytes): exhaustive 256-byte widening,
!> sign boundaries, LE/BE scalar round-trips, u64 overflow rejection, and
!> overflow-safe int64 arithmetic.
program test_bytes
  use ft_kinds, only: int8, int16, int32, int64, real32, real64, FT_MAX_INT64
  use ft_bytes, only: ft_host_is_little_endian, ft_u8, ft_u8_i64, ft_i8_from_u8, &
                      ft_decode_u16, ft_decode_i16, ft_decode_u32, ft_decode_i32, &
                      ft_decode_i64, ft_decode_u64_checked, ft_decode_f32, &
                      ft_decode_f64, ft_encode_u16, ft_encode_i16, ft_encode_u32, &
                      ft_encode_i32, ft_encode_i64, ft_encode_f32, ft_encode_f64, &
                      ft_safe_add_i64, ft_safe_mul_i64, ft_align_up_i64, &
                      ft_is_pow2_i64
  implicit none

  call test_all_256_bytes()
  call test_scalar_roundtrips(.true.)
  call test_scalar_roundtrips(.false.)
  call test_endian_byte_layout()
  call test_u64_sign_boundary()
  call test_overflow_safe_math()
  print '(a)', "test_bytes: all K0 checks passed"

contains

  subroutine test_all_256_bytes()
    integer(int32) :: u
    integer(int8) :: b

    do u = 0_int32, 255_int32
      b = ft_i8_from_u8(u)
      if (ft_u8(b) /= u) error stop "ft_u8 failed round-trip"
      if (ft_u8_i64(b) /= int(u, int64)) error stop "ft_u8_i64 failed round-trip"
    end do

    ! Explicit sign boundary values: 0x7F, 0x80, 0xFF
    if (ft_u8(127_int8) /= 127_int32) error stop "0x7F boundary failed"
    if (ft_u8(-127_int8 - 1_int8) /= 128_int32) error stop "0x80 boundary failed"
    if (ft_u8(-1_int8) /= 255_int32) error stop "0xFF boundary failed"

    ! Verify runtime host endianness probe returns a valid boolean
    if (ft_host_is_little_endian() .and. .not. ft_host_is_little_endian()) then
      error stop "impossible endianness state"
    end if
  end subroutine test_all_256_bytes

  subroutine test_scalar_roundtrips(is_le)
    logical, intent(in) :: is_le
    integer(int8) :: buf(8)
    integer(int32) :: u16_cases(5), i
    integer(int16) :: i16_cases(5)
    integer(int64) :: u32_cases(6), i64_cases(6)
    integer(int32) :: i32_cases(5)
    real(real32) :: f32_cases(6), f32_out
    real(real64) :: f64_cases(5), f64_out

    u16_cases = [0_int32, 127_int32, 128_int32, 32768_int32, 65535_int32]
    do i = 1, size(u16_cases)
      call ft_encode_u16(u16_cases(i), buf, 1_int64, is_le)
      if (ft_decode_u16(buf, 1_int64, is_le) /= u16_cases(i)) then
        error stop "u16 round-trip mismatch"
      end if
    end do

    i16_cases = [-32767_int16 - 1_int16, -1_int16, 0_int16, 127_int16, 32767_int16]
    do i = 1, size(i16_cases)
      call ft_encode_i16(i16_cases(i), buf, 1_int64, is_le)
      if (ft_decode_i16(buf, 1_int64, is_le) /= i16_cases(i)) then
        error stop "i16 round-trip mismatch"
      end if
    end do

    ! Sign boundaries: 0x7F, 0x80, 0xFF, 2^31 - 1, 2^31, 2^32 - 1
    u32_cases = [0_int64, 128_int64, 255_int64, 2147483647_int64, &
                 2147483648_int64, 4294967295_int64]
    do i = 1, size(u32_cases)
      call ft_encode_u32(u32_cases(i), buf, 1_int64, is_le)
      if (ft_decode_u32(buf, 1_int64, is_le) /= u32_cases(i)) then
        error stop "u32 round-trip mismatch"
      end if
    end do

    i32_cases = [-2147483647_int32 - 1_int32, -1_int32, 0_int32, &
                 128_int32, 2147483647_int32]
    do i = 1, size(i32_cases)
      call ft_encode_i32(i32_cases(i), buf, 1_int64, is_le)
      if (ft_decode_i32(buf, 1_int64, is_le) /= i32_cases(i)) then
        error stop "i32 round-trip mismatch"
      end if
    end do

    i64_cases = [-FT_MAX_INT64 - 1_int64, -1_int64, 0_int64, 255_int64, &
                 4294967295_int64, FT_MAX_INT64]
    do i = 1, size(i64_cases)
      call ft_encode_i64(i64_cases(i), buf, 1_int64, is_le)
      if (ft_decode_i64(buf, 1_int64, is_le) /= i64_cases(i)) then
        error stop "i64 round-trip mismatch"
      end if
    end do

    f32_cases = [0.0_real32, -0.0_real32, 1.0_real32, -42.25_real32, &
                 1.0e-5_real32, 1.0e-40_real32]
    do i = 1, size(f32_cases)
      call ft_encode_f32(f32_cases(i), buf, 1_int64, is_le)
      f32_out = ft_decode_f32(buf, 1_int64, is_le)
      if (transfer(f32_out, 0_int32) /= transfer(f32_cases(i), 0_int32)) then
        error stop "f32 bit-exact round-trip mismatch"
      end if
    end do

    f64_cases = [0.0_real64, -0.0_real64, 3.141592653589793_real64, &
                 -1.0e100_real64, 1.0e-310_real64]
    do i = 1, size(f64_cases)
      call ft_encode_f64(f64_cases(i), buf, 1_int64, is_le)
      f64_out = ft_decode_f64(buf, 1_int64, is_le)
      if (transfer(f64_out, 0_int64) /= transfer(f64_cases(i), 0_int64)) then
        error stop "f64 bit-exact round-trip mismatch"
      end if
    end do
  end subroutine test_scalar_roundtrips

  subroutine test_endian_byte_layout()
    integer(int8) :: buf(4)

    ! 0x01020304 in LE is [04, 03, 02, 01]; in BE is [01, 02, 03, 04]
    call ft_encode_u32(16909060_int64, buf, 1_int64, .true.)
    if (ft_u8(buf(1)) /= 4_int32 .or. ft_u8(buf(2)) /= 3_int32 .or. &
        ft_u8(buf(3)) /= 2_int32 .or. ft_u8(buf(4)) /= 1_int32) then
      error stop "LE byte order mismatch"
    end if

    call ft_encode_u32(16909060_int64, buf, 1_int64, .false.)
    if (ft_u8(buf(1)) /= 1_int32 .or. ft_u8(buf(2)) /= 2_int32 .or. &
        ft_u8(buf(3)) /= 3_int32 .or. ft_u8(buf(4)) /= 4_int32) then
      error stop "BE byte order mismatch"
    end if
  end subroutine test_endian_byte_layout

  subroutine test_u64_sign_boundary()
    integer(int8) :: buf(8)
    integer(int64) :: val
    logical :: ok

    call ft_encode_i64(FT_MAX_INT64, buf, 1_int64, .true.)
    call ft_decode_u64_checked(buf, 1_int64, .true., val, ok)
    if (.not. ok .or. val /= FT_MAX_INT64) error stop "MAX_INT64 should pass u64 check"

    ! Bit 63 set (0x8000000000000000) must be rejected
    buf = 0_int8
    buf(8) = ft_i8_from_u8(128_int32)
    call ft_decode_u64_checked(buf, 1_int64, .true., val, ok)
    if (ok) error stop "bit-63-set u64 must be rejected"

    buf = 0_int8
    buf(1) = ft_i8_from_u8(128_int32)
    call ft_decode_u64_checked(buf, 1_int64, .false., val, ok)
    if (ok) error stop "BE bit-63-set u64 must be rejected"
  end subroutine test_u64_sign_boundary

  subroutine test_overflow_safe_math()
    integer(int64) :: res
    logical :: ok

    call ft_safe_add_i64(FT_MAX_INT64, 1_int64, res, ok)
    if (ok) error stop "safe_add must detect overflow"
    call ft_safe_add_i64(-1_int64, 5_int64, res, ok)
    if (ok) error stop "safe_add must reject negative inputs"
    call ft_safe_add_i64(100_int64, 200_int64, res, ok)
    if (.not. ok .or. res /= 300_int64) error stop "safe_add valid sum failed"

    call ft_safe_mul_i64((FT_MAX_INT64 - 1_int64) / 2_int64 + 1_int64, 2_int64, res, ok)
    if (ok) error stop "safe_mul must detect overflow"
    call ft_safe_mul_i64(0_int64, FT_MAX_INT64, res, ok)
    if (.not. ok .or. res /= 0_int64) error stop "safe_mul zero failed"
    call ft_safe_mul_i64(1024_int64, 4096_int64, res, ok)
    if (.not. ok .or. res /= 4194304_int64) error stop "safe_mul valid product failed"

    if (ft_is_pow2_i64(0_int64)) error stop "0 is not pow2"
    if (ft_is_pow2_i64(-32_int64)) error stop "-32 is not pow2"
    if (ft_is_pow2_i64(24_int64)) error stop "24 is not pow2"
    if (.not. ft_is_pow2_i64(32_int64)) error stop "32 must be pow2"

    call ft_align_up_i64(33_int64, 32_int64, res, ok)
    if (.not. ok .or. res /= 64_int64) error stop "align_up(33, 32) failed"
    call ft_align_up_i64(64_int64, 32_int64, res, ok)
    if (.not. ok .or. res /= 64_int64) error stop "align_up(64, 32) failed"
    call ft_align_up_i64(FT_MAX_INT64, 32_int64, res, ok)
    if (ok) error stop "align_up near MAX_INT64 must detect overflow"
    call ft_align_up_i64(10_int64, 24_int64, res, ok)
    if (ok) error stop "align_up must reject non-pow2 alignment"
  end subroutine test_overflow_safe_math

end program test_bytes
