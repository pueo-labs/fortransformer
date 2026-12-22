!> Wave 16 verification suite:
!>   1. NIST FIPS 205 SLH-DSA-SHAKE-128f post-quantum digital signatures
!>      (keygen, sign, verify, file sign/verify, and 1-bit tamper rejection)
!>   2. Native pure-Fortran scientific numerical tool pack (integrate, solve,
!>      FFT + Parseval identity, SI dimensional units) + MCP JSON-RPC dispatch
!>   3. Content-addressed SHA3-256 radix KV-prefix cache (hit/miss + T0 parity)
!>   4. Fortran &namelist ... / logit-level constrained decoding FSM
program test_wave16_pqc_sci
  use, intrinsic :: iso_fortran_env, only: error_unit
  use ft_kinds, only: int8, int32, real64
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_slh_dsa, only: FT_SLH_N, FT_SLH_PK_BYTES, FT_SLH_SK_BYTES, FT_SLH_SIG_BYTES, &
                        ft_slh_keygen_internal, ft_slh_sign, ft_slh_verify, &
                        ft_slh_keygen_from_passphrase, ft_slh_sign_file, ft_slh_verify_file, &
                        ft_slh_bytes_to_hex, ft_slh_hex_to_bytes
  use ft_sci_tools, only: ft_sci_integrate, ft_sci_integrate_str, &
                          ft_sci_solve_linear, ft_sci_solve_str, &
                          ft_sci_fft_power, ft_sci_fft_str, &
                          ft_sci_convert_units, ft_sci_units_str
  use ft_mcp, only: ft_mcp_server_t, ft_mcp_handle_line
  use ft_kv_cache, only: FT_KV_F32, ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_free, &
                         ft_kv_radix_key, ft_kv_radix_save, ft_kv_radix_load_longest
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_prefill_ref
  use ft_constrained, only: ft_nml_fsm_t, ft_nml_fsm_init, ft_nml_fsm_can_accept, &
                            ft_nml_fsm_step, ft_nml_fsm_is_done
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  implicit none

  call test_fips205_slh_dsa()
  call test_scientific_tools_and_mcp()
  call test_radix_kv_prefix_cache()
  call test_namelist_fsm()

  print '(a)', "test_wave16_pqc_sci: all FIPS 205 SLH-DSA, sci-tools, SHA3 radix KV, and namelist checks passed"

contains

  subroutine test_fips205_slh_dsa()
    integer(int8) :: sk_seed(FT_SLH_N), sk_prf(FT_SLH_N), pk_seed(FT_SLH_N)
    integer(int8) :: pk(FT_SLH_PK_BYTES), sk(FT_SLH_SK_BYTES), pk2(FT_SLH_PK_BYTES)
    integer(int8) :: sig(FT_SLH_SIG_BYTES), sig_bad(FT_SLH_SIG_BYTES)
    integer(int8) :: msg(32), msg_bad(32), pk_bad(FT_SLH_PK_BYTES)
    character(len=:), allocatable :: pk_hex
    character(len=128) :: sha3_a, sha3_b
    character(len=*), parameter :: F_TMP = "test_w16_slh_tmp.bin"
    type(ft_status_t) :: st
    logical :: ok_sig
    integer :: i, u

    do i = 1, FT_SLH_N
      sk_seed(i) = int(i - 1, int8)
      sk_prf(i)  = int(i + 15, int8)
      pk_seed(i) = int(i + 31, int8)
    end do
    do i = 1, 32
      msg(i) = int(mod(i * 19, 127), int8)
    end do

    call ft_slh_keygen_internal(sk_seed, sk_prf, pk_seed, pk, sk)
    call ft_slh_bytes_to_hex(pk, FT_SLH_PK_BYTES, pk_hex)
    call ft_slh_hex_to_bytes(pk_hex, pk2, st)
    if (.not. ft_is_ok(st) .or. any(pk /= pk2)) error stop "SLH-DSA hex round-trip failed"

    call ft_slh_sign(msg, "fortransformer-test", sk, sig, st)
    if (.not. ft_is_ok(st)) error stop "SLH-DSA sign failed"

    call ft_slh_verify(msg, "fortransformer-test", sig, pk, ok_sig, st)
    if (.not. ft_is_ok(st) .or. .not. ok_sig) error stop "SLH-DSA valid signature rejected!"

    ! Tamper test 1: 1-bit flip in message
    msg_bad = msg
    msg_bad(7) = ieor(msg_bad(7), 1_int8)
    call ft_slh_verify(msg_bad, "fortransformer-test", sig, pk, ok_sig, st)
    if (ok_sig) error stop "SLH-DSA accepted tampered message!"

    ! Tamper test 2: wrong domain-separation context string
    call ft_slh_verify(msg, "wrong-context", sig, pk, ok_sig, st)
    if (ok_sig) error stop "SLH-DSA accepted wrong context!"

    ! Tamper test 3: 1-bit flip in FORS signature region
    sig_bad = sig
    sig_bad(100) = ieor(sig_bad(100), 1_int8)
    call ft_slh_verify(msg, "fortransformer-test", sig_bad, pk, ok_sig, st)
    if (ok_sig) error stop "SLH-DSA accepted tampered FORS signature!"

    ! Tamper test 4: 1-bit flip in Hypertree signature region
    sig_bad = sig
    sig_bad(FT_SLH_SIG_BYTES - 5) = ieor(sig_bad(FT_SLH_SIG_BYTES - 5), 1_int8)
    call ft_slh_verify(msg, "fortransformer-test", sig_bad, pk, ok_sig, st)
    if (ok_sig) error stop "SLH-DSA accepted tampered HT signature!"

    ! Tamper test 5: 1-bit flip in public key
    pk_bad = pk
    pk_bad(FT_SLH_PK_BYTES) = ieor(pk_bad(FT_SLH_PK_BYTES), 1_int8)
    call ft_slh_verify(msg, "fortransformer-test", sig, pk_bad, ok_sig, st)
    if (ok_sig) error stop "SLH-DSA accepted wrong public key!"

    ! Context > 255 bytes must be rejected cleanly
    call ft_slh_sign(msg, repeat("x", 256), sk, sig, st)
    if (ft_is_ok(st)) error stop "SLH-DSA accepted context > 255 bytes!"

    ! File-signing workflow (SHA3-512 + SLH-DSA-SHAKE-128f)
    open (newunit=u, file=F_TMP, access="stream", form="unformatted", &
          status="replace", action="write")
    write (u) "fortransformer FIPS 205 signed weight receipt payload"
    close (u)

    call ft_slh_keygen_from_passphrase("fortransformer-owner-key", pk, sk)
    call ft_slh_sign_file(F_TMP, sk, sha3_a, sig, st)
    if (.not. ft_is_ok(st)) error stop "SLH-DSA file sign failed"
    call ft_slh_verify_file(F_TMP, sig, pk, sha3_b, ok_sig, st)
    if (.not. ft_is_ok(st) .or. .not. ok_sig .or. sha3_a /= sha3_b) then
      error stop "SLH-DSA file verify failed"
    end if

    open (newunit=u, file=F_TMP, status="old")
    close (u, status="delete")
  end subroutine test_fips205_slh_dsa

  subroutine test_scientific_tools_and_mcp()
    real(real64), parameter :: PI = 3.1415926535897932384626433832795_real64
    real(real64) :: val, err_est, a(3, 3), b(3), x(3), rel_res, sig(16), pwr, energy, time_e, uout
    character(len=:), allocatable :: txt, reply
    type(ft_mcp_server_t) :: srv
    type(ft_status_t) :: st
    logical :: has_r
    integer :: n_ev, pbin, i

    ! 1. Adaptive Simpson quadrature: int_0^pi sin(x) dx = 2
    call ft_sci_integrate("sin(x)", 0.0_real64, PI, val, err_est, n_ev, st)
    if (.not. ft_is_ok(st) .or. abs(val - 2.0_real64) > 1.0e-10_real64) then
      write (error_unit, '(a,es16.8)') "integrate sin(x) failed: ", val
      error stop 1
    end if
    call ft_sci_integrate_str("x^3 ; 0 ; 2", txt, st)
    if (.not. ft_is_ok(st) .or. index(txt, "4.0000000000") == 0) error stop "integrate_str failed"

    ! 2. Linear system Ax = b with partial pivoting + residual
    a = reshape([0.0_real64, 2.0_real64, 1.0_real64, &
                 1.0_real64, 3.0_real64, -1.0_real64, &
                 2.0_real64, -1.0_real64, 4.0_real64], [3, 3])
    b = [1.0_real64, 2.0_real64, 3.0_real64]
    call ft_sci_solve_linear(a, b, x, rel_res, st)
    if (.not. ft_is_ok(st) .or. rel_res > 1.0e-14_real64) error stop "solve_linear failed"
    call ft_sci_solve_str("2,1;1,3 | 5,7", txt, st)
    if (.not. ft_is_ok(st) .or. index(txt, "1.6") == 0) error stop "solve_str failed"

    ! Singular matrix rejection
    a(2, :) = a(1, :)
    call ft_sci_solve_linear(a, b, x, rel_res, st)
    if (ft_is_ok(st)) error stop "singular matrix was not rejected"

    ! 3. Radix-2 FFT + Parseval energy identity
    time_e = 0.0_real64
    do i = 0, 15
      sig(i + 1) = cos(2.0_real64 * PI * 3.0_real64 * real(i, real64) / 16.0_real64)
      time_e = time_e + sig(i + 1) * sig(i + 1)
    end do
    call ft_sci_fft_power(sig, 16, pbin, pwr, energy, st)
    if (.not. ft_is_ok(st) .or. pbin /= 3 .or. abs(pwr - 64.0_real64) > 1.0e-10_real64 .or. &
        abs(energy - time_e) > 1.0e-10_real64) then
      error stop "FFT peak or Parseval identity failed"
    end if
    call ft_sci_fft_str("1,0,-1,0,1,0,-1,0", txt, st)
    if (.not. ft_is_ok(st) .or. index(txt, "peak_bin=2") == 0) error stop "fft_str failed"

    ! 4. SI/Engineering unit conversions + dimension mismatch guard
    call ft_sci_convert_units(100.0_real64, "C", "K", uout, st)
    if (.not. ft_is_ok(st) .or. abs(uout - 373.15_real64) > 1.0e-12_real64) error stop "C->K failed"
    call ft_sci_convert_units(212.0_real64, "F", "C", uout, st)
    if (.not. ft_is_ok(st) .or. abs(uout - 100.0_real64) > 1.0e-12_real64) error stop "F->C failed"
    call ft_sci_convert_units(1.0_real64, "m", "kg", uout, st)
    if (ft_is_ok(st)) error stop "incompatible dimensions not rejected"
    call ft_sci_units_str("1 atm bar", txt, st)
    if (.not. ft_is_ok(st) .or. index(txt, "1.01325") == 0) error stop "units_str failed"

    ! 5. MCP stdio JSON-RPC dispatch for new scientific tools
    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"integrate","arguments":{"expr":"sin(x) ; 0 ; pi"}}}', &
      reply, has_r)
    if (.not. has_r .or. index(reply, "2.0000000000") == 0) error stop "MCP integrate tool failed"

    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"solve","arguments":{"expr":"2,1;1,3 | 5,7"}}}', &
      reply, has_r)
    if (.not. has_r .or. index(reply, "1.6") == 0) error stop "MCP solve tool failed"
    ! 6. Adversarial / OOB / overflow guards on math parser
    call ft_sci_integrate("(1+2", 0.0_real64, 1.0_real64, val, err_est, n_ev, st)
    if (ft_is_ok(st)) error stop "unclosed paren not rejected"
    call ft_sci_integrate("sin(x", 0.0_real64, 1.0_real64, val, err_est, n_ev, st)
    if (ft_is_ok(st)) error stop "unclosed function not rejected"
    call ft_sci_integrate("unknown_fn", 0.0_real64, 1.0_real64, val, err_est, n_ev, st)
    if (ft_is_ok(st)) error stop "unknown identifier not rejected"
    call ft_sci_integrate("exp(1000)", 0.0_real64, 1.0_real64, val, err_est, n_ev, st)
    if (ft_is_ok(st)) error stop "non-finite overflow not rejected"
  end subroutine test_scientific_tools_and_mcp

  subroutine test_radix_kv_prefix_cache()
    character(len=*), parameter :: F_GGUF = "test_w16_radix_model.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv_full, kv_rad
    type(ft_workspace_t) :: ws_full, ws_rad
    type(ft_status_t) :: st
    integer(int32) :: prompt(5)
    character(len=64) :: sha_dummy, key_hex
    character(len=:), allocatable :: fpath
    integer :: matched, i, u

    call ft_gen_synthetic_llama_f32_gguf(F_GGUF, 1, 32, 4, 2, 64, 32, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "gen f32 model failed"
    call ft_model_load(F_GGUF, m, st)
    if (.not. ft_is_ok(st)) error stop "load f32 model failed"

    call ft_kv_cache_init(kv_full, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st, FT_KV_F32)
    call ft_kv_cache_init(kv_rad,  m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st, FT_KV_F32)
    call ft_workspace_init(ws_full, m%hp, st, 32)
    call ft_workspace_init(ws_rad,  m%hp, st, 32)

    sha_dummy = repeat("a", 64)
    prompt = [1_int32, 2_int32, 3_int32, 4_int32, 5_int32]

    ! Full uncached prefill
    call ft_prefill_ref(m, kv_full, ws_full, prompt, st, use_opt=.false., use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "full prefill failed"

    ! Save 3-token prefix into current directory as content-addressed SHA3-256 radix file
    call ft_kv_radix_save(".", kv_full, sha_dummy, prompt, 3, st)
    if (.not. ft_is_ok(st)) error stop "radix save failed"

    ! Probe 5-token prompt -> must hit exact 3-token prefix
    call ft_kv_radix_load_longest(".", kv_rad, sha_dummy, prompt, matched, st)
    if (.not. ft_is_ok(st) .or. matched /= 3) error stop "radix load_longest did not hit prefix=3"

    ! Evaluate only the remaining 2 suffix tokens starting at pos0 = 3
    call ft_prefill_ref(m, kv_rad, ws_rad, prompt(4:5), st, use_opt=.false., use_par=.true., start_pos0=3)
    if (.not. ft_is_ok(st)) error stop "suffix prefill failed"

    ! Logits must be T0 bit-identical to uncached full prefill
    do i = 1, m%hp%n_vocab
      if (transfer(ws_full%logits(i), 0_int32) /= transfer(ws_rad%logits(i), 0_int32)) then
        error stop "radix KV prefix reuse logits != uncached full prefill!"
      end if
    end do

    ! Cleanup temp files
    call ft_kv_radix_key(sha_dummy, FT_KV_F32, prompt, 3, key_hex)
    fpath = "./" // key_hex(1:32) // ".ftkv"
    open (newunit=u, file=fpath, status="old")
    close (u, status="delete")
    call ft_workspace_free(ws_full); call ft_workspace_free(ws_rad)
    call ft_kv_cache_free(kv_full); call ft_kv_cache_free(kv_rad)
    call ft_model_free(m)
    open (newunit=u, file=F_GGUF, status="old")
    close (u, status="delete")
  end subroutine test_radix_kv_prefix_cache

  subroutine test_namelist_fsm()
    type(ft_nml_fsm_t) :: fsm, nxt
    logical :: ok

    call ft_nml_fsm_init(fsm)
    call ft_nml_fsm_can_accept(fsm, "bad", ok, nxt)
    if (ok) error stop "namelist FSM accepted text before '&'"

    ! A group starts with a name and an equals sign, or ends.
    call ft_nml_fsm_init(fsm)
    call ft_nml_fsm_can_accept(fsm, "&run Release Year: 1957", ok, nxt)
    if (ok) error stop "namelist FSM accepted words without a value"
    call ft_nml_fsm_can_accept(fsm, "&run = 3", ok, nxt)
    if (ok) error stop "namelist FSM accepted a value without a name"
    call ft_nml_fsm_can_accept(fsm, "&run a%b(1,2) = 3 /", ok, nxt)
    if (.not. ok .or. .not. ft_nml_fsm_is_done(nxt)) error stop "namelist FSM rejected an array element"
    call ft_nml_fsm_can_accept(fsm, "&run /", ok, nxt)
    if (.not. ok .or. .not. ft_nml_fsm_is_done(nxt)) error stop "namelist FSM rejected an empty group"

    call ft_nml_fsm_can_accept(fsm, "&run view" // repeat(" ", 40), ok, nxt)
    if (ok) error stop "namelist FSM accepted endless spaces"
    call ft_nml_fsm_can_accept(fsm, "&run a = '" // repeat(" ", 40) // "' /", ok, nxt)
    if (.not. ok) error stop "namelist FSM rejected spaces in a string"
    call ft_nml_fsm_step(fsm, "&solver ", ok)
    if (.not. ok .or. ft_nml_fsm_is_done(fsm)) error stop "namelist FSM rejected &solver"
    call ft_nml_fsm_step(fsm, "dt = 1.0e-3, method = 'rk4', adaptive = .true. ", ok)
    if (.not. ok .or. ft_nml_fsm_is_done(fsm)) error stop "namelist FSM rejected valid body"
    call ft_nml_fsm_step(fsm, "/", ok)
    if (.not. ok .or. .not. ft_nml_fsm_is_done(fsm)) error stop "namelist FSM did not finish on '/'"
    call ft_nml_fsm_can_accept(fsm, "extra", ok, nxt)
    if (ok) error stop "namelist FSM accepted non-whitespace after '/'"
  end subroutine test_namelist_fsm

end program test_wave16_pqc_sci
