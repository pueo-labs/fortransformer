!> Offline NIST FIPS 180-4 (SHA-512, CNSA 2.0) and NIST FIPS 202 (SHA3-256,
!> SHA3-512, SHAKE256) test suite in 100% standard Fortran 2018.
program test_pqc_hash
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortransformer, only: int8, ft_status_t, ft_is_ok, &
                            ft_sha512_ctx_t, ft_sha512_init, ft_sha512_update_str, ft_sha512_final, &
                            ft_sha512_string, ft_sha512_file, &
                            ft_sha3_256_string, ft_sha3_256_file, &
                            ft_sha3_512_string, ft_sha3_512_file, &
                            ft_shake256_string, ft_shake256_bytes
  implicit none

  character(len=128) :: d512, d3_512, f512, f3_512
  character(len=64) :: d3_256, f3_256
  character(len=:), allocatable :: xof_hex
  integer(int8), allocatable :: xof_bytes(:)
  type(ft_sha512_ctx_t) :: ctx512
  type(ft_status_t) :: st
  integer :: i, u
  character(len=*), parameter :: VEC_112 = &
    "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno" // &
    "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
  character(len=*), parameter :: TMP_FILE = "test_pqc_hash_tmp.bin"

  ! 1. NIST FIPS 180-4 SHA-512 (CNSA 2.0) official vectors
  call ft_sha512_string("", d512)
  call expect_eq("SHA-512 empty", d512, &
    "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce" // &
    "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e")

  call ft_sha512_string("abc", d512)
  call expect_eq("SHA-512 abc", d512, &
    "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a" // &
    "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f")

  ! 112-byte multi-block boundary vector (forces extra padding block!)
  call ft_sha512_string(VEC_112, d512)
  call expect_eq("SHA-512 112B NIST", d512, &
    "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018" // &
    "501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909")

  ! 1,000,000 'a' streaming test (official NIST long message vector)
  call ft_sha512_init(ctx512)
  do i = 1, 1000
    call ft_sha512_update_str(ctx512, repeat("a", 1000))
  end do
  call ft_sha512_final(ctx512, d512)
  call expect_eq("SHA-512 1M a", d512, &
    "e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973eb" // &
    "de0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b")

  ! 2. NIST FIPS 202 SHA3-256 official vectors
  call ft_sha3_256_string("", d3_256)
  call expect_eq("SHA3-256 empty", d3_256, &
    "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a")

  call ft_sha3_256_string("abc", d3_256)
  call expect_eq("SHA3-256 abc", d3_256, &
    "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532")

  call ft_sha3_256_string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", d3_256)
  call expect_eq("SHA3-256 56B NIST", d3_256, &
    "41c0dba2a9d6240849100376a8235e2c82e1b9998a999e21db32dd97496d3376")

  call ft_sha3_256_string(VEC_112, d3_256)
  call expect_eq("SHA3-256 112B NIST", d3_256, &
    "916f6061fe879741ca6469b43971dfdb28b1a32dc36cb3254e812be27aad1d18")

  ! Exact rate-boundary test (136 bytes = SHA3-256 rate)
  call ft_sha3_256_string(repeat("a", 136), d3_256)
  call expect_eq("SHA3-256 136B rate boundary", d3_256, &
    "3fc5559f14db8e453a0a3091edbd2bc25e11528d81c66fa570a4efdcc2695ee1")

  ! 3. NIST FIPS 202 SHA3-512 official vectors
  call ft_sha3_512_string("", d3_512)
  call expect_eq("SHA3-512 empty", d3_512, &
    "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6" // &
    "15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26")

  call ft_sha3_512_string("abc", d3_512)
  call expect_eq("SHA3-512 abc", d3_512, &
    "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e" // &
    "10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0")

  call ft_sha3_512_string(VEC_112, d3_512)
  call expect_eq("SHA3-512 112B NIST", d3_512, &
    "afebb2ef542e6579c50cad06d2e578f9f8dd6881d7dc824d26360feebf18a4fa" // &
    "73e3261122948efcfd492e74e82e2189ed0fb440d187f382270cb455f21dd185")

  ! 4. NIST FIPS 202 SHAKE256 XOF (multi-block squeeze > 136 bytes!)
  call ft_shake256_string("", 32, xof_hex, st)
  if (.not. ft_is_ok(st)) error stop "SHAKE256 empty failed"
  call expect_eq("SHAKE256 empty 32B", xof_hex, &
    "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f")

  call ft_shake256_string("abc", 64, xof_hex, st)
  if (.not. ft_is_ok(st)) error stop "SHAKE256 abc 64B failed"
  call expect_eq("SHAKE256 abc 64B", xof_hex, &
    "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739" // &
    "d5a15bef186a5386c75744c0527e1faa9f8726e462a12a4feb06bd8801e751e4")

  ! Test multi-rate-block squeeze (200 bytes > 136 rate)
  call ft_shake256_bytes([int(97, int8), int(98, int8), int(99, int8)], 200, xof_bytes, st)
  if (.not. ft_is_ok(st) .or. size(xof_bytes) /= 200) error stop "SHAKE256 200B failed"

  ! 5. Buffered stream I/O file hashing matches string hashing
  open (newunit=u, file=TMP_FILE, access="stream", form="unformatted", status="replace", action="write")
  write (u) VEC_112
  close (u)

  call ft_sha512_file(TMP_FILE, f512, st)
  if (.not. ft_is_ok(st)) error stop "ft_sha512_file failed"
  call ft_sha512_string(VEC_112, d512)
  call expect_eq("SHA-512 file == string", f512, d512)

  call ft_sha3_256_file(TMP_FILE, f3_256, st)
  if (.not. ft_is_ok(st)) error stop "ft_sha3_256_file failed"
  call ft_sha3_256_string(VEC_112, d3_256)
  call expect_eq("SHA3-256 file == string", f3_256, d3_256)

  call ft_sha3_512_file(TMP_FILE, f3_512, st)
  if (.not. ft_is_ok(st)) error stop "ft_sha3_512_file failed"
  call ft_sha3_512_string(VEC_112, d3_512)
  call expect_eq("SHA3-512 file == string", f3_512, d3_512)

  open (newunit=u, file=TMP_FILE, status="old")
  close (u, status="delete")

  print '(a)', "test_pqc_hash: all CNSA 2.0 SHA-512 and NIST FIPS 202 SHA3/SHAKE256 vectors passed"

contains

  subroutine expect_eq(label, got, expected)
    character(len=*), intent(in) :: label, got, expected
    if (got /= expected) then
      write (error_unit, '(a,a)') "MISMATCH in ", label
      write (error_unit, '(a,a)') "  got     : ", got
      write (error_unit, '(a,a)') "  expected: ", expected
      error stop 1
    end if
  end subroutine expect_eq

end program test_pqc_hash
