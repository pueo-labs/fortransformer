!> Wave 16: NIST FIPS 205 Stateless Hash-Based Digital Signatures
!> (SLH-DSA-SHAKE-128f) in 100% standard Fortran 2018.
!>
!> Built directly on top of ft_pqc_hash (NIST FIPS 202 Keccak-f[1600] SHAKE256)
!> with zero C, zero OpenSSL, and zero external dependencies.
!>
!> Parameter set: SLH-DSA-SHAKE-128f (NIST FIPS 205 Table 2, Category 1)
!>   n = 16, h = 66, d = 22, h' = 3, a = 6, k = 33, lg_w = 4, m = 34
!>   PK = 32 bytes (PK.seed || PK.root)
!>   SK = 64 bytes (SK.seed || SK.prf || PK.seed || PK.root)
!>   SIG = 17,088 bytes (R || SIG_FORS || SIG_HT)
!>
!> Implements FIPS 205 Algorithms 1-24:
!>   - slh_keygen_internal (Alg. 18): deterministic key generation from 48-byte seed
!>   - slh_sign_internal / slh_sign (Alg. 19, 22): pure SLH-DSA with domain separator
!>   - slh_verify_internal / slh_verify (Alg. 20, 24): constant-length verification
!>   - File-signing helpers for GGUF manifests, FTKV snapshots, and audit receipts
module ft_slh_dsa
  use ft_kinds, only: int8, int32, int64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_IO, FT_ERR_FORMAT
  use ft_pqc_hash, only: ft_keccak_ctx_t, ft_keccak_init, ft_keccak_absorb, &
                         ft_keccak_squeeze, ft_sha3_512_file
  implicit none
  private

  integer, parameter, public :: FT_SLH_N        = 16
  integer, parameter, public :: FT_SLH_H        = 66
  integer, parameter, public :: FT_SLH_D        = 22
  integer, parameter, public :: FT_SLH_HP       = 3
  integer, parameter, public :: FT_SLH_A        = 6
  integer, parameter, public :: FT_SLH_K        = 33
  integer, parameter, public :: FT_SLH_W        = 16
  integer, parameter, public :: FT_SLH_LEN1     = 32
  integer, parameter, public :: FT_SLH_LEN2     = 3
  integer, parameter, public :: FT_SLH_LEN      = 35
  integer, parameter, public :: FT_SLH_M        = 34
  integer, parameter, public :: FT_SLH_PK_BYTES  = 32
  integer, parameter, public :: FT_SLH_SK_BYTES  = 64
  integer, parameter, public :: FT_SLH_SIG_BYTES = 17088

  integer, parameter :: ADRS_WOTS_HASH  = 0
  integer, parameter :: ADRS_WOTS_PK    = 1
  integer, parameter :: ADRS_TREE       = 2
  integer, parameter :: ADRS_FORS_TREE  = 3
  integer, parameter :: ADRS_FORS_ROOTS = 4
  integer, parameter :: ADRS_WOTS_PRF   = 5
  integer, parameter :: ADRS_FORS_PRF   = 6

  integer, parameter :: KA_BYTES = 25
  integer, parameter :: FORS_SIG_BYTES = FT_SLH_K * (1 + FT_SLH_A) * FT_SLH_N
  integer, parameter :: XMSS_SIG_BYTES = (FT_SLH_LEN + FT_SLH_HP) * FT_SLH_N

  public :: ft_slh_keygen_internal, ft_slh_sign_internal, ft_slh_verify_internal
  public :: ft_slh_sign, ft_slh_verify
  public :: ft_slh_keygen_from_passphrase, ft_slh_sign_file, ft_slh_verify_file
  public :: ft_slh_bytes_to_hex, ft_slh_hex_to_bytes

contains

  pure integer(int8) function u8_to_i8(v) result(b)
    integer(int32), intent(in) :: v
    integer(int32) :: m
    m = iand(v, 255_int32)
    if (m >= 128_int32) then
      b = int(m - 256_int32, int8)
    else
      b = int(m, int8)
    end if
  end function u8_to_i8

  pure integer(int32) function i8_to_u8(b) result(v)
    integer(int8), intent(in) :: b
    v = iand(int(b, int32), 255_int32)
  end function i8_to_u8

  pure subroutine put_be32(buf, pos1, val)
    integer(int8), intent(inout) :: buf(:)
    integer, intent(in) :: pos1
    integer(int32), intent(in) :: val
    buf(pos1 + 0) = u8_to_i8(ishft(val, -24))
    buf(pos1 + 1) = u8_to_i8(ishft(val, -16))
    buf(pos1 + 2) = u8_to_i8(ishft(val, -8))
    buf(pos1 + 3) = u8_to_i8(val)
  end subroutine put_be32

  pure integer(int32) function get_be32(buf, pos1) result(val)
    integer(int8), intent(in) :: buf(:)
    integer, intent(in) :: pos1
    val = ior(ior(ishft(i8_to_u8(buf(pos1 + 0)), 24), &
                  ishft(i8_to_u8(buf(pos1 + 1)), 16)), &
              ior(ishft(i8_to_u8(buf(pos1 + 2)), 8), &
                  i8_to_u8(buf(pos1 + 3))))
  end function get_be32

  !> FIPS 205 Section 4.2 ADRS helpers (32-byte big-endian address).
  pure subroutine adrs_set_layer(adrs, layer)
    integer(int8), intent(inout) :: adrs(32)
    integer, intent(in) :: layer
    call put_be32(adrs, 1, int(layer, int32))
  end subroutine adrs_set_layer

  pure subroutine adrs_set_tree(adrs, tree)
    integer(int8), intent(inout) :: adrs(32)
    integer(int64), intent(in) :: tree
    integer :: k
    adrs(5:8) = 0_int8
    do k = 0, 7
      adrs(9 + k) = u8_to_i8(int(iand(ishft(tree, -8 * (7 - k)), 255_int64), int32))
    end do
  end subroutine adrs_set_tree

  pure subroutine adrs_set_type_and_clear(adrs, ytype)
    integer(int8), intent(inout) :: adrs(32)
    integer, intent(in) :: ytype
    call put_be32(adrs, 17, int(ytype, int32))
    adrs(21:32) = 0_int8
  end subroutine adrs_set_type_and_clear

  pure subroutine adrs_set_keypair(adrs, kp)
    integer(int8), intent(inout) :: adrs(32)
    integer, intent(in) :: kp
    call put_be32(adrs, 21, int(kp, int32))
  end subroutine adrs_set_keypair

  pure integer function adrs_get_keypair(adrs) result(kp)
    integer(int8), intent(in) :: adrs(32)
    kp = int(get_be32(adrs, 21))
  end function adrs_get_keypair

  pure subroutine adrs_set_chain(adrs, ch)
    integer(int8), intent(inout) :: adrs(32)
    integer, intent(in) :: ch
    call put_be32(adrs, 25, int(ch, int32))
  end subroutine adrs_set_chain

  pure subroutine adrs_set_tree_height(adrs, th)
    integer(int8), intent(inout) :: adrs(32)
    integer, intent(in) :: th
    call put_be32(adrs, 25, int(th, int32))
  end subroutine adrs_set_tree_height

  pure subroutine adrs_set_hash(adrs, ha)
    integer(int8), intent(inout) :: adrs(32)
    integer, intent(in) :: ha
    call put_be32(adrs, 29, int(ha, int32))
  end subroutine adrs_set_hash

  pure subroutine adrs_set_tree_index(adrs, ti)
    integer(int8), intent(inout) :: adrs(32)
    integer, intent(in) :: ti
    call put_be32(adrs, 29, int(ti, int32))
  end subroutine adrs_set_tree_index

  pure integer function adrs_get_tree_index(adrs) result(ti)
    integer(int8), intent(in) :: adrs(32)
    ti = int(get_be32(adrs, 29))
  end function adrs_get_tree_index

  !> FIPS 205 Section 11.1 SHAKE256 instantiations (rate=136, domain=0x1F).
  subroutine slh_prf(pk_seed, sk_seed, adrs, out_n)
    integer(int8), intent(in) :: pk_seed(FT_SLH_N), sk_seed(FT_SLH_N), adrs(32)
    integer(int8), intent(out) :: out_n(FT_SLH_N)
    type(ft_keccak_ctx_t) :: ctx
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, pk_seed, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, adrs, 32_int64)
    call ft_keccak_absorb(ctx, sk_seed, int(FT_SLH_N, int64))
    call ft_keccak_squeeze(ctx, out_n, FT_SLH_N)
  end subroutine slh_prf

  subroutine slh_prf_msg(sk_prf, opt_rand, msg, msg_len, out_n)
    integer(int8), intent(in) :: sk_prf(FT_SLH_N), opt_rand(FT_SLH_N)
    integer(int8), contiguous, intent(in) :: msg(:)
    integer(int64), intent(in) :: msg_len
    integer(int8), intent(out) :: out_n(FT_SLH_N)
    type(ft_keccak_ctx_t) :: ctx
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, sk_prf, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, opt_rand, int(FT_SLH_N, int64))
    if (msg_len > 0_int64) call ft_keccak_absorb(ctx, msg, msg_len)
    call ft_keccak_squeeze(ctx, out_n, FT_SLH_N)
  end subroutine slh_prf_msg

  subroutine slh_h_msg(r_val, pk_seed, pk_root, msg, msg_len, digest_m)
    integer(int8), intent(in) :: r_val(FT_SLH_N), pk_seed(FT_SLH_N), pk_root(FT_SLH_N)
    integer(int8), contiguous, intent(in) :: msg(:)
    integer(int64), intent(in) :: msg_len
    integer(int8), intent(out) :: digest_m(FT_SLH_M)
    type(ft_keccak_ctx_t) :: ctx
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, r_val, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, pk_seed, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, pk_root, int(FT_SLH_N, int64))
    if (msg_len > 0_int64) call ft_keccak_absorb(ctx, msg, msg_len)
    call ft_keccak_squeeze(ctx, digest_m, FT_SLH_M)
  end subroutine slh_h_msg

  subroutine slh_f(pk_seed, adrs, m1, out_n)
    integer(int8), intent(in) :: pk_seed(FT_SLH_N), adrs(32), m1(FT_SLH_N)
    integer(int8), intent(out) :: out_n(FT_SLH_N)
    type(ft_keccak_ctx_t) :: ctx
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, pk_seed, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, adrs, 32_int64)
    call ft_keccak_absorb(ctx, m1, int(FT_SLH_N, int64))
    call ft_keccak_squeeze(ctx, out_n, FT_SLH_N)
  end subroutine slh_f

  subroutine slh_h(pk_seed, adrs, m_left, m_right, out_n)
    integer(int8), intent(in) :: pk_seed(FT_SLH_N), adrs(32)
    integer(int8), intent(in) :: m_left(FT_SLH_N), m_right(FT_SLH_N)
    integer(int8), intent(out) :: out_n(FT_SLH_N)
    type(ft_keccak_ctx_t) :: ctx
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, pk_seed, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, adrs, 32_int64)
    call ft_keccak_absorb(ctx, m_left, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, m_right, int(FT_SLH_N, int64))
    call ft_keccak_squeeze(ctx, out_n, FT_SLH_N)
  end subroutine slh_h

  subroutine slh_t_l(pk_seed, adrs, ml, ml_bytes, out_n)
    integer(int8), intent(in) :: pk_seed(FT_SLH_N), adrs(32)
    integer(int8), contiguous, intent(in) :: ml(:)
    integer, intent(in) :: ml_bytes
    integer(int8), intent(out) :: out_n(FT_SLH_N)
    type(ft_keccak_ctx_t) :: ctx
    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, pk_seed, int(FT_SLH_N, int64))
    call ft_keccak_absorb(ctx, adrs, 32_int64)
    call ft_keccak_absorb(ctx, ml, int(ml_bytes, int64))
    call ft_keccak_squeeze(ctx, out_n, FT_SLH_N)
  end subroutine slh_t_l

  !> FIPS 205 Algorithm 4: base_2^b(X, b, out_len) big-endian bit-group extraction.
  pure subroutine base_2b(x, b, out_len, baseb)
    integer(int8), intent(in) :: x(:)
    integer, intent(in) :: b, out_len
    integer, intent(out) :: baseb(:)
    integer :: in_idx, bits, total, i, mask

    in_idx = 1
    bits = 0
    total = 0
    mask = ishft(1, b) - 1
    do i = 1, out_len
      do while (bits < b)
        total = ior(ishft(total, 8), int(i8_to_u8(x(in_idx))))
        in_idx = in_idx + 1
        bits = bits + 8
      end do
      bits = bits - b
      baseb(i) = iand(ishft(total, -bits), mask)
    end do
  end subroutine base_2b

  !> FIPS 205 Algorithm 5: WOTS+ hash chain.
  subroutine wots_chain(x, i_start, steps, pk_seed, adrs, out_n)
    integer(int8), intent(in) :: x(FT_SLH_N), pk_seed(FT_SLH_N)
    integer, intent(in) :: i_start, steps
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: out_n(FT_SLH_N)
    integer(int8) :: tmp(FT_SLH_N), nxt(FT_SLH_N)
    integer :: j

    tmp = x
    do j = i_start, i_start + steps - 1
      call adrs_set_hash(adrs, j)
      call slh_f(pk_seed, adrs, tmp, nxt)
      tmp = nxt
    end do
    out_n = tmp
  end subroutine wots_chain

  !> Convert 16-byte message into 35 base-16 WOTS+ digits (32 msg + 3 checksum).
  pure subroutine wots_msg_digits(msg, digits)
    integer(int8), intent(in) :: msg(FT_SLH_N)
    integer, intent(out) :: digits(FT_SLH_LEN)
    integer :: i, csum
    integer(int8) :: csum_bytes(2)

    call base_2b(msg, 4, FT_SLH_LEN1, digits(1:FT_SLH_LEN1))
    csum = 0
    do i = 1, FT_SLH_LEN1
      csum = csum + (FT_SLH_W - 1 - digits(i))
    end do
    ! csum = csum << (8 - ((len2 * lg_w) mod 8)) = csum << 4
    csum = ishft(csum, 4)
    csum_bytes(1) = u8_to_i8(int(ishft(csum, -8), int32))
    csum_bytes(2) = u8_to_i8(int(csum, int32))
    call base_2b(csum_bytes, 4, FT_SLH_LEN2, digits(FT_SLH_LEN1 + 1:FT_SLH_LEN))
  end subroutine wots_msg_digits

  !> FIPS 205 Algorithm 6: WOTS+ public key generation.
  subroutine wots_pk_gen(sk_seed, pk_seed, adrs, pk_out)
    integer(int8), intent(in) :: sk_seed(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: pk_out(FT_SLH_N)
    integer(int8) :: sk_adrs(32), pk_adrs(32), sk_i(FT_SLH_N), tmp(FT_SLH_LEN * FT_SLH_N)
    integer :: i, kp, off

    kp = adrs_get_keypair(adrs)
    sk_adrs = adrs
    call adrs_set_type_and_clear(sk_adrs, ADRS_WOTS_PRF)
    call adrs_set_keypair(sk_adrs, kp)

    do i = 0, FT_SLH_LEN - 1
      call adrs_set_chain(sk_adrs, i)
      call slh_prf(pk_seed, sk_seed, sk_adrs, sk_i)
      call adrs_set_chain(adrs, i)
      off = i * FT_SLH_N + 1
      call wots_chain(sk_i, 0, FT_SLH_W - 1, pk_seed, adrs, tmp(off:off + FT_SLH_N - 1))
    end do

    pk_adrs = adrs
    call adrs_set_type_and_clear(pk_adrs, ADRS_WOTS_PK)
    call adrs_set_keypair(pk_adrs, kp)
    call slh_t_l(pk_seed, pk_adrs, tmp, FT_SLH_LEN * FT_SLH_N, pk_out)
  end subroutine wots_pk_gen

  !> FIPS 205 Algorithm 7: WOTS+ signature generation.
  subroutine wots_sign(msg, sk_seed, pk_seed, adrs, sig_wots)
    integer(int8), intent(in) :: msg(FT_SLH_N), sk_seed(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: sig_wots(FT_SLH_LEN * FT_SLH_N)
    integer(int8) :: sk_adrs(32), sk_i(FT_SLH_N)
    integer :: digits(FT_SLH_LEN), i, kp, off

    call wots_msg_digits(msg, digits)
    kp = adrs_get_keypair(adrs)
    sk_adrs = adrs
    call adrs_set_type_and_clear(sk_adrs, ADRS_WOTS_PRF)
    call adrs_set_keypair(sk_adrs, kp)

    do i = 0, FT_SLH_LEN - 1
      call adrs_set_chain(sk_adrs, i)
      call slh_prf(pk_seed, sk_seed, sk_adrs, sk_i)
      call adrs_set_chain(adrs, i)
      off = i * FT_SLH_N + 1
      call wots_chain(sk_i, 0, digits(i + 1), pk_seed, adrs, sig_wots(off:off + FT_SLH_N - 1))
    end do
  end subroutine wots_sign

  !> FIPS 205 Algorithm 8: WOTS+ public key recovery from signature.
  subroutine wots_pk_from_sig(sig_wots, msg, pk_seed, adrs, pk_out)
    integer(int8), intent(in) :: sig_wots(FT_SLH_LEN * FT_SLH_N), msg(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: pk_out(FT_SLH_N)
    integer(int8) :: pk_adrs(32), tmp(FT_SLH_LEN * FT_SLH_N)
    integer :: digits(FT_SLH_LEN), i, kp, off

    call wots_msg_digits(msg, digits)
    do i = 0, FT_SLH_LEN - 1
      call adrs_set_chain(adrs, i)
      off = i * FT_SLH_N + 1
      call wots_chain(sig_wots(off:off + FT_SLH_N - 1), digits(i + 1), &
                      FT_SLH_W - 1 - digits(i + 1), pk_seed, adrs, tmp(off:off + FT_SLH_N - 1))
    end do

    kp = adrs_get_keypair(adrs)
    pk_adrs = adrs
    call adrs_set_type_and_clear(pk_adrs, ADRS_WOTS_PK)
    call adrs_set_keypair(pk_adrs, kp)
    call slh_t_l(pk_seed, pk_adrs, tmp, FT_SLH_LEN * FT_SLH_N, pk_out)
  end subroutine wots_pk_from_sig

  !> FIPS 205 Algorithm 9: XMSS Merkle tree node computation.
  recursive subroutine xmss_node(sk_seed, idx_i, z, pk_seed, adrs, node_out)
    integer(int8), intent(in) :: sk_seed(FT_SLH_N), pk_seed(FT_SLH_N)
    integer, intent(in) :: idx_i, z
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: node_out(FT_SLH_N)
    integer(int8) :: lnode(FT_SLH_N), rnode(FT_SLH_N)

    if (z == 0) then
      call adrs_set_type_and_clear(adrs, ADRS_WOTS_HASH)
      call adrs_set_keypair(adrs, idx_i)
      call wots_pk_gen(sk_seed, pk_seed, adrs, node_out)
    else
      call xmss_node(sk_seed, 2 * idx_i,     z - 1, pk_seed, adrs, lnode)
      call xmss_node(sk_seed, 2 * idx_i + 1, z - 1, pk_seed, adrs, rnode)
      call adrs_set_type_and_clear(adrs, ADRS_TREE)
      call adrs_set_tree_height(adrs, z)
      call adrs_set_tree_index(adrs, idx_i)
      call slh_h(pk_seed, adrs, lnode, rnode, node_out)
    end if
  end subroutine xmss_node

  !> FIPS 205 Algorithm 10: XMSS signature generation.
  subroutine xmss_sign(msg, sk_seed, idx, pk_seed, adrs, sig_xmss)
    integer(int8), intent(in) :: msg(FT_SLH_N), sk_seed(FT_SLH_N), pk_seed(FT_SLH_N)
    integer, intent(in) :: idx
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: sig_xmss(XMSS_SIG_BYTES)
    integer :: j, k, off

    ! Authentication path (h' nodes)
    do j = 0, FT_SLH_HP - 1
      k = ieor(ishft(idx, -j), 1)
      off = FT_SLH_LEN * FT_SLH_N + j * FT_SLH_N + 1
      call xmss_node(sk_seed, k, j, pk_seed, adrs, sig_xmss(off:off + FT_SLH_N - 1))
    end do

    ! WOTS+ signature at leaf idx
    call adrs_set_type_and_clear(adrs, ADRS_WOTS_HASH)
    call adrs_set_keypair(adrs, idx)
    call wots_sign(msg, sk_seed, pk_seed, adrs, sig_xmss(1:FT_SLH_LEN * FT_SLH_N))
  end subroutine xmss_sign

  !> FIPS 205 Algorithm 11: XMSS root recovery from signature.
  subroutine xmss_pk_from_sig(idx, sig_xmss, msg, pk_seed, adrs, root_out)
    integer, intent(in) :: idx
    integer(int8), intent(in) :: sig_xmss(XMSS_SIG_BYTES), msg(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: root_out(FT_SLH_N)
    integer(int8) :: node0(FT_SLH_N), node1(FT_SLH_N)
    integer :: k, cur_idx, off

    call adrs_set_type_and_clear(adrs, ADRS_WOTS_HASH)
    call adrs_set_keypair(adrs, idx)
    call wots_pk_from_sig(sig_xmss(1:FT_SLH_LEN * FT_SLH_N), msg, pk_seed, adrs, node0)

    call adrs_set_type_and_clear(adrs, ADRS_TREE)
    call adrs_set_tree_index(adrs, idx)
    do k = 0, FT_SLH_HP - 1
      call adrs_set_tree_height(adrs, k + 1)
      cur_idx = adrs_get_tree_index(adrs)
      off = FT_SLH_LEN * FT_SLH_N + k * FT_SLH_N + 1
      if (iand(ishft(idx, -k), 1) == 0) then
        call adrs_set_tree_index(adrs, cur_idx / 2)
        call slh_h(pk_seed, adrs, node0, sig_xmss(off:off + FT_SLH_N - 1), node1)
      else
        call adrs_set_tree_index(adrs, (cur_idx - 1) / 2)
        call slh_h(pk_seed, adrs, sig_xmss(off:off + FT_SLH_N - 1), node0, node1)
      end if
      node0 = node1
    end do
    root_out = node0
  end subroutine xmss_pk_from_sig

  !> FIPS 205 Algorithm 12: Hypertree signature generation.
  subroutine ht_sign(msg, sk_seed, pk_seed, idx_tree_in, idx_leaf_in, sig_ht)
    integer(int8), intent(in) :: msg(FT_SLH_N), sk_seed(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int64), intent(in) :: idx_tree_in
    integer, intent(in) :: idx_leaf_in
    integer(int8), intent(out) :: sig_ht(FT_SLH_D * XMSS_SIG_BYTES)
    integer(int8) :: adrs(32), root(FT_SLH_N), next_root(FT_SLH_N)
    integer(int64) :: idx_tree
    integer :: idx_leaf, j, off

    adrs = 0_int8
    idx_tree = idx_tree_in
    idx_leaf = idx_leaf_in

    call adrs_set_layer(adrs, 0)
    call adrs_set_tree(adrs, idx_tree)
    call xmss_sign(msg, sk_seed, idx_leaf, pk_seed, adrs, sig_ht(1:XMSS_SIG_BYTES))
    call xmss_pk_from_sig(idx_leaf, sig_ht(1:XMSS_SIG_BYTES), msg, pk_seed, adrs, root)

    do j = 1, FT_SLH_D - 1
      idx_leaf = int(iand(idx_tree, int(ishft(1, FT_SLH_HP) - 1, int64)))
      idx_tree = ishft(idx_tree, -FT_SLH_HP)
      call adrs_set_layer(adrs, j)
      call adrs_set_tree(adrs, idx_tree)
      off = j * XMSS_SIG_BYTES + 1
      call xmss_sign(root, sk_seed, idx_leaf, pk_seed, adrs, sig_ht(off:off + XMSS_SIG_BYTES - 1))
      if (j < FT_SLH_D - 1) then
        call xmss_pk_from_sig(idx_leaf, sig_ht(off:off + XMSS_SIG_BYTES - 1), root, pk_seed, adrs, next_root)
        root = next_root
      end if
    end do
  end subroutine ht_sign

  !> FIPS 205 Algorithm 13: Hypertree verification.
  logical function ht_verify(msg, sig_ht, pk_seed, idx_tree_in, idx_leaf_in, pk_root) result(ok)
    integer(int8), intent(in) :: msg(FT_SLH_N), sig_ht(FT_SLH_D * XMSS_SIG_BYTES)
    integer(int8), intent(in) :: pk_seed(FT_SLH_N), pk_root(FT_SLH_N)
    integer(int64), intent(in) :: idx_tree_in
    integer, intent(in) :: idx_leaf_in
    integer(int8) :: adrs(32), node(FT_SLH_N), next_node(FT_SLH_N)
    integer(int64) :: idx_tree
    integer :: idx_leaf, j, off

    adrs = 0_int8
    idx_tree = idx_tree_in
    idx_leaf = idx_leaf_in

    call adrs_set_layer(adrs, 0)
    call adrs_set_tree(adrs, idx_tree)
    call xmss_pk_from_sig(idx_leaf, sig_ht(1:XMSS_SIG_BYTES), msg, pk_seed, adrs, node)

    do j = 1, FT_SLH_D - 1
      idx_leaf = int(iand(idx_tree, int(ishft(1, FT_SLH_HP) - 1, int64)))
      idx_tree = ishft(idx_tree, -FT_SLH_HP)
      call adrs_set_layer(adrs, j)
      call adrs_set_tree(adrs, idx_tree)
      off = j * XMSS_SIG_BYTES + 1
      call xmss_pk_from_sig(idx_leaf, sig_ht(off:off + XMSS_SIG_BYTES - 1), node, pk_seed, adrs, next_node)
      node = next_node
    end do

    block
      integer :: bi, diff
      diff = 0
      do bi = 1, FT_SLH_N
        diff = ior(diff, ieor(int(node(bi), int32), int(pk_root(bi), int32)))
      end do
      ok = (diff == 0)
    end block
  end function ht_verify

  !> FIPS 205 Algorithm 14: FORS private value generation.
  subroutine fors_sk_gen(sk_seed, pk_seed, adrs, idx, sk_out)
    integer(int8), intent(in) :: sk_seed(FT_SLH_N), pk_seed(FT_SLH_N), adrs(32)
    integer, intent(in) :: idx
    integer(int8), intent(out) :: sk_out(FT_SLH_N)
    integer(int8) :: sk_adrs(32)

    sk_adrs = adrs
    call adrs_set_type_and_clear(sk_adrs, ADRS_FORS_PRF)
    call adrs_set_keypair(sk_adrs, adrs_get_keypair(adrs))
    call adrs_set_tree_height(sk_adrs, 0)
    call adrs_set_tree_index(sk_adrs, idx)
    call slh_prf(pk_seed, sk_seed, sk_adrs, sk_out)
  end subroutine fors_sk_gen

  !> FIPS 205 Algorithm 15: FORS Merkle tree node computation.
  recursive subroutine fors_node(sk_seed, idx_i, z, pk_seed, adrs, node_out)
    integer(int8), intent(in) :: sk_seed(FT_SLH_N), pk_seed(FT_SLH_N)
    integer, intent(in) :: idx_i, z
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: node_out(FT_SLH_N)
    integer(int8) :: sk_v(FT_SLH_N), lnode(FT_SLH_N), rnode(FT_SLH_N)

    if (z == 0) then
      call fors_sk_gen(sk_seed, pk_seed, adrs, idx_i, sk_v)
      call adrs_set_tree_height(adrs, 0)
      call adrs_set_tree_index(adrs, idx_i)
      call slh_f(pk_seed, adrs, sk_v, node_out)
    else
      call fors_node(sk_seed, 2 * idx_i,     z - 1, pk_seed, adrs, lnode)
      call fors_node(sk_seed, 2 * idx_i + 1, z - 1, pk_seed, adrs, rnode)
      call adrs_set_tree_height(adrs, z)
      call adrs_set_tree_index(adrs, idx_i)
      call slh_h(pk_seed, adrs, lnode, rnode, node_out)
    end if
  end subroutine fors_node

  !> FIPS 205 Algorithm 16: FORS signature generation.
  subroutine fors_sign(md, sk_seed, pk_seed, adrs, sig_fors)
    integer(int8), intent(in) :: md(KA_BYTES), sk_seed(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: sig_fors(FORS_SIG_BYTES)
    integer :: indices(FT_SLH_K), i, j, s, off, two_a, idx_v

    call base_2b(md, FT_SLH_A, FT_SLH_K, indices)
    two_a = ishft(1, FT_SLH_A)
    off = 1
    do i = 0, FT_SLH_K - 1
      idx_v = indices(i + 1)
      call fors_sk_gen(sk_seed, pk_seed, adrs, i * two_a + idx_v, sig_fors(off:off + FT_SLH_N - 1))
      off = off + FT_SLH_N
      do j = 0, FT_SLH_A - 1
        s = ieor(ishft(idx_v, -j), 1)
        call fors_node(sk_seed, i * ishft(1, FT_SLH_A - j) + s, j, pk_seed, adrs, &
                       sig_fors(off:off + FT_SLH_N - 1))
        off = off + FT_SLH_N
      end do
    end do
  end subroutine fors_sign

  !> FIPS 205 Algorithm 17: FORS public key recovery from signature.
  subroutine fors_pk_from_sig(sig_fors, md, pk_seed, adrs, pk_out)
    integer(int8), intent(in) :: sig_fors(FORS_SIG_BYTES), md(KA_BYTES), pk_seed(FT_SLH_N)
    integer(int8), intent(inout) :: adrs(32)
    integer(int8), intent(out) :: pk_out(FT_SLH_N)
    integer(int8) :: roots(FT_SLH_K * FT_SLH_N), node0(FT_SLH_N), node1(FT_SLH_N), pk_adrs(32)
    integer :: indices(FT_SLH_K), i, j, off, roff, two_a, idx_v, cur_idx

    call base_2b(md, FT_SLH_A, FT_SLH_K, indices)
    two_a = ishft(1, FT_SLH_A)
    off = 1
    do i = 0, FT_SLH_K - 1
      idx_v = indices(i + 1)
      call adrs_set_tree_height(adrs, 0)
      call adrs_set_tree_index(adrs, i * two_a + idx_v)
      call slh_f(pk_seed, adrs, sig_fors(off:off + FT_SLH_N - 1), node0)
      off = off + FT_SLH_N
      do j = 0, FT_SLH_A - 1
        call adrs_set_tree_height(adrs, j + 1)
        cur_idx = adrs_get_tree_index(adrs)
        if (iand(ishft(idx_v, -j), 1) == 0) then
          call adrs_set_tree_index(adrs, cur_idx / 2)
          call slh_h(pk_seed, adrs, node0, sig_fors(off:off + FT_SLH_N - 1), node1)
        else
          call adrs_set_tree_index(adrs, (cur_idx - 1) / 2)
          call slh_h(pk_seed, adrs, sig_fors(off:off + FT_SLH_N - 1), node0, node1)
        end if
        node0 = node1
        off = off + FT_SLH_N
      end do
      roff = i * FT_SLH_N + 1
      roots(roff:roff + FT_SLH_N - 1) = node0
    end do

    pk_adrs = adrs
    call adrs_set_type_and_clear(pk_adrs, ADRS_FORS_ROOTS)
    call adrs_set_keypair(pk_adrs, adrs_get_keypair(adrs))
    call slh_t_l(pk_seed, pk_adrs, roots, FT_SLH_K * FT_SLH_N, pk_out)
  end subroutine fors_pk_from_sig

  !> Split 34-byte H_msg digest into FORS digest md(1:25), 63-bit idx_tree, and 3-bit idx_leaf.
  pure subroutine split_digest(digest_m, md, idx_tree, idx_leaf)
    integer(int8), intent(in) :: digest_m(FT_SLH_M)
    integer(int8), intent(out) :: md(KA_BYTES)
    integer(int64), intent(out) :: idx_tree
    integer, intent(out) :: idx_leaf
    integer :: k
    integer(int64) :: bval

    md = digest_m(1:KA_BYTES)
    ! h - h' = 63 bits across bytes 26..33 (big-endian, top bit cleared)
    idx_tree = int(iand(i8_to_u8(digest_m(26)), 127_int32), int64)
    do k = 27, 33
      bval = int(i8_to_u8(digest_m(k)), int64)
      idx_tree = ior(ishft(idx_tree, 8), bval)
    end do
    ! h' = 3 bits from byte 34
    idx_leaf = int(iand(i8_to_u8(digest_m(34)), 7_int32))
  end subroutine split_digest

  !> FIPS 205 Algorithm 18: deterministic SLH-DSA-SHAKE-128f key generation.
  subroutine ft_slh_keygen_internal(sk_seed, sk_prf, pk_seed, pk, sk)
    integer(int8), intent(in) :: sk_seed(FT_SLH_N), sk_prf(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int8), intent(out) :: pk(FT_SLH_PK_BYTES), sk(FT_SLH_SK_BYTES)
    integer(int8) :: adrs(32), pk_root(FT_SLH_N)

    adrs = 0_int8
    call adrs_set_layer(adrs, FT_SLH_D - 1)
    call xmss_node(sk_seed, 0, FT_SLH_HP, pk_seed, adrs, pk_root)

    pk(1:FT_SLH_N)                = pk_seed
    pk(FT_SLH_N + 1:2 * FT_SLH_N) = pk_root

    sk(1:FT_SLH_N)                    = sk_seed
    sk(FT_SLH_N + 1:2 * FT_SLH_N)     = sk_prf
    sk(2 * FT_SLH_N + 1:3 * FT_SLH_N) = pk_seed
    sk(3 * FT_SLH_N + 1:4 * FT_SLH_N) = pk_root
  end subroutine ft_slh_keygen_internal

  !> FIPS 205 Algorithm 19: internal SLH-DSA-SHAKE-128f signing over M'.
  subroutine ft_slh_sign_internal(msg, msg_len, sk, addrnd, sig)
    integer(int8), contiguous, intent(in) :: msg(:)
    integer(int64), intent(in) :: msg_len
    integer(int8), intent(in) :: sk(FT_SLH_SK_BYTES), addrnd(FT_SLH_N)
    integer(int8), intent(out) :: sig(FT_SLH_SIG_BYTES)
    integer(int8) :: sk_seed(FT_SLH_N), sk_prf(FT_SLH_N), pk_seed(FT_SLH_N), pk_root(FT_SLH_N)
    integer(int8) :: r_val(FT_SLH_N), digest_m(FT_SLH_M), md(KA_BYTES)
    integer(int8) :: adrs(32), pk_fors(FT_SLH_N)
    integer(int64) :: idx_tree, eff_len
    integer :: idx_leaf, ht_off

    eff_len = max(0_int64, min(msg_len, size(msg, kind=int64)))
    sk_seed = sk(1:FT_SLH_N)
    sk_prf  = sk(FT_SLH_N + 1:2 * FT_SLH_N)
    pk_seed = sk(2 * FT_SLH_N + 1:3 * FT_SLH_N)
    pk_root = sk(3 * FT_SLH_N + 1:4 * FT_SLH_N)

    call slh_prf_msg(sk_prf, addrnd, msg, eff_len, r_val)
    sig(1:FT_SLH_N) = r_val

    call slh_h_msg(r_val, pk_seed, pk_root, msg, eff_len, digest_m)
    call split_digest(digest_m, md, idx_tree, idx_leaf)

    adrs = 0_int8
    call adrs_set_tree(adrs, idx_tree)
    call adrs_set_type_and_clear(adrs, ADRS_FORS_TREE)
    call adrs_set_keypair(adrs, idx_leaf)

    call fors_sign(md, sk_seed, pk_seed, adrs, sig(FT_SLH_N + 1:FT_SLH_N + FORS_SIG_BYTES))
    call fors_pk_from_sig(sig(FT_SLH_N + 1:FT_SLH_N + FORS_SIG_BYTES), md, pk_seed, adrs, pk_fors)

    ht_off = FT_SLH_N + FORS_SIG_BYTES + 1
    call ht_sign(pk_fors, sk_seed, pk_seed, idx_tree, idx_leaf, sig(ht_off:FT_SLH_SIG_BYTES))
  end subroutine ft_slh_sign_internal

  !> FIPS 205 Algorithm 20: internal SLH-DSA-SHAKE-128f verification over M'.
  logical function ft_slh_verify_internal(msg, msg_len, sig, pk) result(valid)
    integer(int8), contiguous, intent(in) :: msg(:)
    integer(int64), intent(in) :: msg_len
    integer(int8), intent(in) :: sig(FT_SLH_SIG_BYTES), pk(FT_SLH_PK_BYTES)
    integer(int8) :: pk_seed(FT_SLH_N), pk_root(FT_SLH_N), r_val(FT_SLH_N)
    integer(int8) :: digest_m(FT_SLH_M), md(KA_BYTES), adrs(32), pk_fors(FT_SLH_N)
    integer(int64) :: idx_tree, eff_len
    integer :: idx_leaf, ht_off

    if (msg_len < 0_int64 .or. msg_len > size(msg, kind=int64)) then
      valid = .false.
      return
    end if
    eff_len = msg_len
    pk_seed = pk(1:FT_SLH_N)
    pk_root = pk(FT_SLH_N + 1:2 * FT_SLH_N)
    r_val   = sig(1:FT_SLH_N)

    call slh_h_msg(r_val, pk_seed, pk_root, msg, eff_len, digest_m)
    call split_digest(digest_m, md, idx_tree, idx_leaf)

    adrs = 0_int8
    call adrs_set_tree(adrs, idx_tree)
    call adrs_set_type_and_clear(adrs, ADRS_FORS_TREE)
    call adrs_set_keypair(adrs, idx_leaf)

    call fors_pk_from_sig(sig(FT_SLH_N + 1:FT_SLH_N + FORS_SIG_BYTES), md, pk_seed, adrs, pk_fors)
    ht_off = FT_SLH_N + FORS_SIG_BYTES + 1
    valid = ht_verify(pk_fors, sig(ht_off:FT_SLH_SIG_BYTES), pk_seed, idx_tree, idx_leaf, pk_root)
  end function ft_slh_verify_internal

  !> FIPS 205 Algorithm 22: pure SLH-DSA-SHAKE-128f sign with context string (<=255 B).
  subroutine ft_slh_sign(msg, ctx_str, sk, sig, status, addrnd)
    integer(int8), intent(in) :: msg(:), sk(FT_SLH_SK_BYTES)
    character(len=*), intent(in) :: ctx_str
    integer(int8), intent(out) :: sig(FT_SLH_SIG_BYTES)
    type(ft_status_t), intent(out) :: status
    integer(int8), intent(in), optional :: addrnd(FT_SLH_N)
    integer(int8), allocatable :: mprime(:)
    integer(int8) :: rnd(FT_SLH_N)
    integer(int64) :: n_msg, n_ctx, total_n, i

    n_ctx = int(len(ctx_str), int64)
    if (n_ctx > 255_int64) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "SLH-DSA context string exceeds 255 bytes")
      return
    end if
    n_msg = size(msg, kind=int64)
    total_n = 2_int64 + n_ctx + n_msg
    allocate (mprime(total_n))
    mprime(1) = 0_int8
    mprime(2) = u8_to_i8(int(n_ctx, int32))
    do i = 1_int64, n_ctx
      mprime(2_int64 + i) = u8_to_i8(int(iachar(ctx_str(i:i)), int32))
    end do
    if (n_msg > 0_int64) mprime(3_int64 + n_ctx:total_n) = msg(1:n_msg)

    if (present(addrnd)) then
      rnd = addrnd
    else
      ! Deterministic hedged default: PK.seed (FIPS 205 Section 10.2.1.1)
      rnd = sk(2 * FT_SLH_N + 1:3 * FT_SLH_N)
    end if
    call ft_slh_sign_internal(mprime, total_n, sk, rnd, sig)
    deallocate (mprime)
    status = ft_status_ok()
  end subroutine ft_slh_sign

  !> FIPS 205 Algorithm 24: pure SLH-DSA-SHAKE-128f verify with context string (<=255 B).
  subroutine ft_slh_verify(msg, ctx_str, sig, pk, valid, status)
    integer(int8), intent(in) :: msg(:), sig(FT_SLH_SIG_BYTES), pk(FT_SLH_PK_BYTES)
    character(len=*), intent(in) :: ctx_str
    logical, intent(out) :: valid
    type(ft_status_t), intent(out) :: status
    integer(int8), allocatable :: mprime(:)
    integer(int64) :: n_msg, n_ctx, total_n, i

    valid = .false.
    n_ctx = int(len(ctx_str), int64)
    if (n_ctx > 255_int64) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "SLH-DSA context string exceeds 255 bytes")
      return
    end if
    n_msg = size(msg, kind=int64)
    total_n = 2_int64 + n_ctx + n_msg
    allocate (mprime(total_n))
    mprime(1) = 0_int8
    mprime(2) = u8_to_i8(int(n_ctx, int32))
    do i = 1_int64, n_ctx
      mprime(2_int64 + i) = u8_to_i8(int(iachar(ctx_str(i:i)), int32))
    end do
    if (n_msg > 0_int64) mprime(3_int64 + n_ctx:total_n) = msg(1:n_msg)

    valid = ft_slh_verify_internal(mprime, total_n, sig, pk)
    deallocate (mprime)
    status = ft_status_ok()
  end subroutine ft_slh_verify

  !> Derive deterministic 48-byte SLH-DSA-SHAKE-128f seed via iterated SHAKE256
  !> key stretching (10,000 rounds, domain-separated) from a passphrase.
  subroutine ft_slh_keygen_from_passphrase(passphrase, pk, sk)
    character(len=*), intent(in) :: passphrase
    integer(int8), intent(out) :: pk(FT_SLH_PK_BYTES), sk(FT_SLH_SK_BYTES)
    type(ft_keccak_ctx_t) :: ctx
    integer(int8) :: seed48(48), domain_tag(28), state(64), nxt(64)
    integer(int8), allocatable :: pbytes(:)
    character(len=*), parameter :: TAG = "fortransformer-fips205-kdfv2"
    integer, parameter :: KDF_ROUNDS = 10000
    integer :: i, n, r

    do i = 1, 28
      domain_tag(i) = u8_to_i8(int(iachar(TAG(i:i)), int32))
    end do
    n = len(passphrase)
    allocate (pbytes(max(1, n)))
    do i = 1, n
      pbytes(i) = u8_to_i8(int(iachar(passphrase(i:i)), int32))
    end do

    call ft_keccak_init(ctx, 136, 31)
    call ft_keccak_absorb(ctx, domain_tag, 28_int64)
    if (n > 0) call ft_keccak_absorb(ctx, pbytes, int(n, int64))
    call ft_keccak_squeeze(ctx, state, 64)
    do r = 1, KDF_ROUNDS
      call ft_keccak_init(ctx, 136, 31)
      call ft_keccak_absorb(ctx, domain_tag, 28_int64)
      call ft_keccak_absorb(ctx, state, 64_int64)
      call ft_keccak_squeeze(ctx, nxt, 64)
      state = nxt
    end do
    seed48 = state(1:48)
    pbytes = 0_int8
    deallocate (pbytes)

    call ft_slh_keygen_internal(seed48(1:16), seed48(17:32), seed48(33:48), pk, sk)
    seed48 = 0_int8
    state = 0_int8
    nxt = 0_int8
  end subroutine ft_slh_keygen_from_passphrase

  !> Sign a file's FIPS 202 SHA3-512 digest with SLH-DSA-SHAKE-128f.
  !> Uses context "fortransformer-sha3-512" so multi-GB GGUF files sign in milliseconds.
  subroutine ft_slh_sign_file(path, sk, digest_hex, sig, status)
    character(len=*), intent(in) :: path
    integer(int8), intent(in) :: sk(FT_SLH_SK_BYTES)
    character(len=128), intent(out) :: digest_hex
    integer(int8), intent(out) :: sig(FT_SLH_SIG_BYTES)
    type(ft_status_t), intent(out) :: status
    integer(int8) :: dbytes(128)
    integer :: i

    call ft_sha3_512_file(path, digest_hex, status)
    if (.not. ft_is_ok(status)) return
    do i = 1, 128
      dbytes(i) = u8_to_i8(int(iachar(digest_hex(i:i)), int32))
    end do
    call ft_slh_sign(dbytes, "fortransformer-sha3-512", sk, sig, status)
  end subroutine ft_slh_sign_file

  !> Verify a file's FIPS 202 SHA3-512 digest against an SLH-DSA-SHAKE-128f signature.
  subroutine ft_slh_verify_file(path, sig, pk, digest_hex, valid, status)
    character(len=*), intent(in) :: path
    integer(int8), intent(in) :: sig(FT_SLH_SIG_BYTES), pk(FT_SLH_PK_BYTES)
    character(len=128), intent(out) :: digest_hex
    logical, intent(out) :: valid
    type(ft_status_t), intent(out) :: status
    integer(int8) :: dbytes(128)
    integer :: i

    valid = .false.
    call ft_sha3_512_file(path, digest_hex, status)
    if (.not. ft_is_ok(status)) return
    do i = 1, 128
      dbytes(i) = u8_to_i8(int(iachar(digest_hex(i:i)), int32))
    end do
    call ft_slh_verify(dbytes, "fortransformer-sha3-512", sig, pk, valid, status)
  end subroutine ft_slh_verify_file

  subroutine ft_slh_bytes_to_hex(bytes, n, hex_str)
    integer(int8), intent(in) :: bytes(:)
    integer, intent(in) :: n
    character(len=:), allocatable, intent(out) :: hex_str
    character(len=16), parameter :: HEX = "0123456789abcdef"
    integer :: i, b, hi, lo, m

    m = max(0, min(n, size(bytes)))
    allocate (character(len=2 * m) :: hex_str)
    do i = 1, m
      b = int(i8_to_u8(bytes(i)))
      hi = b / 16 + 1
      lo = mod(b, 16) + 1
      hex_str(2 * i - 1:2 * i - 1) = HEX(hi:hi)
      hex_str(2 * i:2 * i)         = HEX(lo:lo)
    end do
  end subroutine ft_slh_bytes_to_hex

  subroutine ft_slh_hex_to_bytes(hex_str, out_bytes, status)
    character(len=*), intent(in) :: hex_str
    integer(int8), intent(out) :: out_bytes(:)
    type(ft_status_t), intent(out) :: status
    integer :: n_hex, n_out, i, hi, lo

    out_bytes = 0_int8
    n_hex = len_trim(hex_str)
    n_out = size(out_bytes)
    if (n_hex /= 2 * n_out) then
      status = ft_status_err(FT_ERR_FORMAT, "hex string length does not match expected byte count")
      return
    end if
    do i = 1, n_out
      hi = hex_nibble(hex_str(2 * i - 1:2 * i - 1))
      lo = hex_nibble(hex_str(2 * i:2 * i))
      if (hi < 0 .or. lo < 0) then
        out_bytes = 0_int8
        status = ft_status_err(FT_ERR_FORMAT, "invalid hexadecimal character")
        return
      end if
      out_bytes(i) = u8_to_i8(int(hi * 16 + lo, int32))
    end do
    status = ft_status_ok()
  end subroutine ft_slh_hex_to_bytes

  pure integer function hex_nibble(ch) result(v)
    character(len=1), intent(in) :: ch
    integer :: c
    c = iachar(ch)
    if (c >= iachar('0') .and. c <= iachar('9')) then
      v = c - iachar('0')
    else if (c >= iachar('a') .and. c <= iachar('f')) then
      v = 10 + c - iachar('a')
    else if (c >= iachar('A') .and. c <= iachar('F')) then
      v = 10 + c - iachar('A')
    else
      v = -1
    end if
  end function hex_nibble

end module ft_slh_dsa
