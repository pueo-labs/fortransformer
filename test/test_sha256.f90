!> Offline NIST FIPS 180-4 test vectors for pure-Fortran SHA-256 (ft_sha256).
program test_sha256
  use ft_kinds, only: int8
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_sha256, only: ft_sha256_ctx_t, ft_sha256_init, ft_sha256_update_str, &
                       ft_sha256_final, ft_sha256_string, ft_sha256_bytes, &
                       ft_sha256_file, ft_compiler_version_str, ft_compiler_options_str
  implicit none

  character(len=64) :: got
  type(ft_sha256_ctx_t) :: ctx
  type(ft_status_t) :: st
  character(len=1000) :: a1000
  integer(int8) :: b3(3)
  integer :: i, u
  character(len=:), allocatable :: cv, co

  ! Vector 1: empty string ""
  call ft_sha256_string("", got)
  if (got /= "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") then
    print '(a)', "FAIL: SHA-256 empty string mismatch: " // got
    error stop 1
  end if

  ! Vector 2: "abc"
  call ft_sha256_string("abc", got)
  if (got /= "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") then
    print '(a)', "FAIL: SHA-256 'abc' mismatch: " // got
    error stop 1
  end if
  b3 = [int(iachar("a"), int8), int(iachar("b"), int8), int(iachar("c"), int8)]
  call ft_sha256_bytes(b3, got)
  if (got /= "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") then
    error stop "FAIL: SHA-256 bytes 'abc' mismatch"
  end if

  ! Vector 3: 448-bit (56 bytes, forces extra padding block)
  call ft_sha256_string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", got)
  if (got /= "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") then
    print '(a)', "FAIL: SHA-256 448-bit vector mismatch: " // got
    error stop 1
  end if

  ! Vector 4: 896-bit (112 bytes, multi-block)
  call ft_sha256_string( &
    "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno" // &
    "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu", got)
  if (got /= "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1") then
    print '(a)', "FAIL: SHA-256 896-bit vector mismatch: " // got
    error stop 1
  end if

  ! Vector 5: 1,000,000 repetitions of 'a' via streaming updates
  a1000 = repeat("a", 1000)
  call ft_sha256_init(ctx)
  do i = 1, 1000
    call ft_sha256_update_str(ctx, a1000)
  end do
  call ft_sha256_final(ctx, got)
  if (got /= "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") then
    print '(a)', "FAIL: SHA-256 1M 'a' vector mismatch: " // got
    error stop 1
  end if

  ! Vector 6: file stream hashing
  open (newunit=u, file="ft_tmp_sha256.bin", access="stream", form="unformatted", status="replace")
  write (u) "abc"
  close (u)
  call ft_sha256_file("ft_tmp_sha256.bin", got, st)
  open (newunit=u, file="ft_tmp_sha256.bin", status="old")
  close (u, status="delete")
  if (.not. ft_is_ok(st)) error stop "FAIL: ft_sha256_file returned error"
  if (got /= "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") then
    print '(a)', "FAIL: ft_sha256_file mismatch: " // got
    error stop 1
  end if

  ! Provenance helpers
  cv = ft_compiler_version_str()
  co = ft_compiler_options_str()
  if (len_trim(cv) == 0 .or. len(co) < 0) error stop "FAIL: empty compiler_version()"

  print '(a)', "test_sha256: all 6 NIST FIPS 180-4 SHA-256 vectors and provenance checks passed"
end program test_sha256
