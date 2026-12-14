! Public NIST ACVP sample vectors in usnistgov/ACVP-Server at
! c719d09ba78c58c8a2083f0967c23fafb2e088bc, gen-val/json-files/
! SLH-DSA-{keyGen,sigGen}-FIPS205/internalProjection.json.
program test_slh_acvp
  use ft_kinds, only: int8, int64
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_sha256, only: ft_sha256_bytes
  use ft_slh_dsa, only: ft_slh_keygen_internal, ft_slh_hex_to_bytes, ft_slh_sign_internal, &
                        ft_slh_verify_internal, FT_SLH_SIG_BYTES
  implicit none
  integer(int8) :: sk(64), pk(32), seed(48), expected(32), msg(1), sig(FT_SLH_SIG_BYTES)
  type(ft_status_t) :: st
  character(len=64) :: digest

  ! keyGen tgId 4, tcId 31. Seed order is SK.seed, SK.prf, PK.seed.
  call ft_slh_hex_to_bytes("F90D489F34B126B49FA16C118464C33A59BB92C38104A17EC8A779A284F1C881" // &
                           "4DA13165D75C1AB54DE5EF827CD52E57", seed, st)
  if (.not. ft_is_ok(st)) error stop "seed"
  call ft_slh_hex_to_bytes("4DA13165D75C1AB54DE5EF827CD52E57E638B304AFE165140D9FD0934B110563", expected, st)
  if (.not. ft_is_ok(st)) error stop "pk"
  call ft_slh_keygen_internal(seed(:16),seed(17:32),seed(33:),pk,sk)
  if (any(pk /= expected) .or. any(sk /= [seed,expected(17:)])) error stop "ACVP keyGen 31"

  ! sigGen tgId 16, tcId 137. Internal deterministic mode uses PK.seed as opt_rand.
  call ft_slh_hex_to_bytes("0C9B64F10EFF9A51A416DCB955B2E43ECE98D40F7E6F14909B394345CB5B518D" // &
                           "BFF54077EDF166D0AD0A40145D4D16673CDE0603F3AC2F36E6E4121873BC8753", sk, st)
  if (.not. ft_is_ok(st)) error stop "sk"
  call ft_slh_hex_to_bytes("BA", msg, st)
  if (.not. ft_is_ok(st)) error stop "message"
  call ft_slh_sign_internal(msg,1_int64,sk,sk(33:48),sig)
  ! SHA-256 over all 17088 decoded reference signature bytes, excluding hex framing.
  call ft_sha256_bytes(sig,digest)
  if (digest /= "40960c22332345a6597638100b700ce34e4d508959289861a756a6e9e2bd8a6d") error stop "ACVP sigGen 137"
  if (.not. ft_slh_verify_internal(msg,1_int64,sig,sk(33:64))) error stop "ACVP verify"
  print '(a)', "test_slh_acvp: keyGen 31 and sigGen 137 passed"
end program test_slh_acvp
