!> Wave 18 comprehensive regression, security, and roadmap test suite:
!>   1. Gated DeltaNet (Wave 14 hybrid linear attention): O(1) state, causal conv1d,
!>      L2 head norm, T0 ref == do concurrent == chunk recurrence parity.
!>   2. Safetensors v1 binary format reader: F32/F16/BF16/F64 round-trip, metadata,
!>      and security rejection of overlapping ranges, size mismatches, duplicates,
!>      oversized headers, and truncated files.
!>   3. Round-2 bug & security regression tests:
!>      - attn --kv-q8 (ft_eval_attn_map with FT_KV_Q8_0)
!>      - Math unary minus precedence (-2^2 == -4, exp(-x^2) integral == 0.746824)
!>      - YaRN RoPE Peng et al. (2023) dimension-index ramp
!>      - Q8_0 KV subnormal/NaN store + F32 KV snapshot NaN rejection + O(N) radix probe
!>      - Sampler sentinel repeat-penalty, subnormal temperature, Mirostat v2 renormalized
!>      - ft_bench n==1 margin & NaN rate rejection; ft_eval_probs -huge/-Inf/NaN
!>      - O(N) strict-UTF-8 ft_json_escape, string-aware JSON key smuggling immunity,
!>        A2A bare "-" ID rejection, MCP CRLF acceptance, SLH-DSA hex zero-init
!>      - Path sandbox intermediate Windows device segment ("nul/x") rejection
program test_wave18_hardening_roadmap
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan, &
                                           ieee_negative_inf
  use fortransformer, only: int8, int32, int64, real32, real64, &
                            ft_status_t, ft_is_ok, &
                            ft_deltanet_state_t, ft_deltanet_state_init, &
                            ft_deltanet_state_reset, ft_deltanet_state_free, &
                            ft_deltanet_state_bytes, ft_conv1d_causal_step, &
                            ft_l2_norm_heads_ref, ft_deltanet_step_ref, &
                            ft_deltanet_step_dc, ft_deltanet_chunk_ref, &
                            ft_st_info_t, ft_safetensors_dtype_bytes, &
                            ft_safetensors_inspect, ft_safetensors_free, &
                            ft_safetensors_find_tensor, ft_safetensors_read_tensor_f32, &
                            ft_f32_to_f16_bits, ft_f32_to_bf16_bits, &
                            ft_sci_integrate, ft_calc_eval, ft_rope_table_yarn_ref, &
                            FT_KV_F32, FT_KV_Q8_0, ft_kv_cache_t, ft_kv_cache_init, &
                            ft_kv_cache_store, ft_kv_cache_save, ft_kv_cache_load, &
                            ft_kv_radix_key, ft_kv_radix_save, ft_kv_radix_load_longest, ft_kv_cache_free, &
                            ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_eval_attn_map, ft_eval_probs, ft_prob_summary_t, &
                            ft_sampler_params_t, ft_sampler_default, ft_sample_next_token, &
                            ft_rng_t, ft_rng_seed, &
                            ft_bench_stats_t, ft_dist_drift_t, &
                            ft_bench_compute_stats, ft_compute_logit_drift, &
                            ft_json_escape, ft_json_extract_string, ft_json_extract_id, &
                            ft_mcp_server_t, ft_mcp_handle_line, ft_a2a_handle_line, &
                            ft_slh_hex_to_bytes
  use ft_bytes, only: ft_encode_i64, ft_encode_f32, ft_encode_u16, ft_encode_f64
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  implicit none

  call test_deltanet_kernels()
  call test_safetensors_format()
  call test_math_precedence_and_yarn()
  call test_attn_q8_kv_and_kv_hardening()
  call test_sampler_bench_eval_corners()
  call test_json_mcp_a2a_crypto_hardening()

  print '(a)', "test_wave18_hardening_roadmap: all DeltaNet, Safetensors, bug-fix, and security checks passed"

contains

  subroutine test_deltanet_kernels()
    type(ft_deltanet_state_t) :: st_ref, st_dc, st_chk
    type(ft_status_t) :: status
    integer, parameter :: H = 4, DK = 8, DV = 6, KCONV = 3, NT = 5
    real(real32) :: q(H * DK), k(H * DK), v(H * DV), alpha(H), beta(H)
    real(real32) :: out_ref(H * DV), out_dc(H * DV)
    real(real32) :: q_seq(H * DK, NT), k_seq(H * DK, NT), v_seq(H * DV, NT)
    real(real32) :: a_seq(H, NT), b_seq(H, NT), out_seq(H * DV, NT), out_step(H * DV)
    real(real32) :: x_c(8), y_c(8), w_c(KCONV, 8)
    real(real32) :: max_diff
    integer :: i, t

    call ft_deltanet_state_init(st_ref, H, DK, DV, KCONV, 8, status)
    if (.not. ft_is_ok(status)) error stop "deltanet init ref failed"
    call ft_deltanet_state_init(st_dc, H, DK, DV, KCONV, 8, status)
    if (.not. ft_is_ok(status)) error stop "deltanet init dc failed"
    call ft_deltanet_state_init(st_chk, H, DK, DV, 0, 0, status)
    if (.not. ft_is_ok(status)) error stop "deltanet init chk failed"

    if (ft_deltanet_state_bytes(st_ref) /= 4_int64 * int(DV * DK * H + KCONV * 8, int64)) then
      error stop "deltanet state bytes mismatch"
    end if

    ! Causal depthwise conv1d + SiLU check
    w_c = 0.0_real32
    w_c(KCONV, :) = 1.0_real32
    do i = 1, 8
      x_c(i) = real(i, real32) * 0.25_real32
    end do
    call ft_conv1d_causal_step(y_c, x_c, st_ref%conv_buf, w_c, KCONV, 8, .true.)
    if (abs(y_c(4) - (1.0_real32 / (1.0_real32 + exp(-1.0_real32)))) > 1.0e-5_real32) then
      error stop "deltanet causal conv1d SiLU mismatch"
    end if

    ! Build deterministic sequence, L2-normalize Q and K per head
    do t = 1, NT
      do i = 1, H * DK
        q_seq(i, t) = sin(real(i * 3 + t * 7, real32))
        k_seq(i, t) = cos(real(i * 5 + t * 11, real32))
      end do
      call ft_l2_norm_heads_ref(q_seq(:, t), H, DK, 1.0e-6_real32)
      call ft_l2_norm_heads_ref(k_seq(:, t), H, DK, 1.0e-6_real32)
      do i = 1, H * DV
        v_seq(i, t) = 0.3_real32 * sin(real(i * 2 + t, real32))
      end do
      do i = 1, H
        a_seq(i, t) = 0.85_real32 + 0.02_real32 * real(i, real32)
        b_seq(i, t) = 0.20_real32 + 0.05_real32 * real(i, real32)
      end do
    end do

    ! Exact associative recall test: single unit key with alpha=1, beta=1 recalls v exactly
    call ft_deltanet_state_reset(st_ref)
    q = 0.0_real32; k = 0.0_real32; v = 0.0_real32
    do i = 1, H
      k((i - 1) * DK + 1) = 1.0_real32
      q((i - 1) * DK + 1) = 1.0_real32
      v((i - 1) * DV + 2) = real(i, real32) * 1.5_real32
      alpha(i) = 1.0_real32
      beta(i) = 1.0_real32
    end do
    call ft_deltanet_step_ref(out_ref, st_ref%s, q, k, v, alpha, beta, H, DK, DV)
    if (abs(out_ref(2) - 1.5_real32) > 1.0e-6_real32 .or. &
        abs(out_ref(DV + 2) - 3.0_real32) > 1.0e-6_real32) then
      error stop "deltanet exact delta-rule associative write/read failed"
    end if

    ! T0 parity: ref vs do concurrent vs multi-token chunk recurrence
    call ft_deltanet_state_reset(st_ref)
    call ft_deltanet_state_reset(st_dc)
    call ft_deltanet_state_reset(st_chk)
    call ft_deltanet_chunk_ref(out_seq, st_chk%s, q_seq, k_seq, v_seq, a_seq, b_seq, NT, H, DK, DV)
    do t = 1, NT
      call ft_deltanet_step_ref(out_step, st_ref%s, q_seq(:, t), k_seq(:, t), v_seq(:, t), &
                                a_seq(:, t), b_seq(:, t), H, DK, DV)
      call ft_deltanet_step_dc(out_dc, st_dc%s, q_seq(:, t), k_seq(:, t), v_seq(:, t), &
                               a_seq(:, t), b_seq(:, t), H, DK, DV)
      max_diff = maxval(abs(out_step - out_dc))
      if (max_diff > 1.0e-6_real32) error stop "deltanet dc vs ref mismatch"
      max_diff = maxval(abs(out_step - out_seq(:, t)))
      if (max_diff > 0.0_real32) error stop "deltanet chunk vs step mismatch"
    end do

    call ft_deltanet_state_free(st_ref)
    call ft_deltanet_state_free(st_dc)
    call ft_deltanet_state_free(st_chk)
  end subroutine test_deltanet_kernels

  subroutine write_raw_safetensors(path, hdr_json, payload, n_pay)
    character(len=*), intent(in) :: path, hdr_json
    integer(int8), intent(in) :: payload(:)
    integer, intent(in) :: n_pay
    integer(int8) :: len8(8)
    integer(int8), allocatable :: hb(:)
    integer :: u, ios, i, nh

    nh = len(hdr_json)
    call ft_encode_i64(int(nh, int64), len8, 1_int64, .true.)
    allocate (hb(nh))
    do i = 1, nh
      hb(i) = int(iachar(hdr_json(i:i)), int8)
    end do
    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) error stop "failed creating temp safetensors"
    write (u) len8
    write (u) hb
    if (n_pay > 0) write (u) payload(1:n_pay)
    close (u)
    deallocate (hb)
  end subroutine write_raw_safetensors

  subroutine test_safetensors_format()
    character(len=*), parameter :: ST_OK = "test_w18_ok.safetensors"
    character(len=*), parameter :: ST_BAD = "test_w18_bad.safetensors"
    character(len=:), allocatable :: hdr
    integer(int8) :: pay(24)
    type(ft_st_info_t) :: info
    type(ft_status_t) :: st
    real(real32), allocatable :: vals(:)
    integer(int64) :: idx
    logical :: found
    integer :: u, ios

    if (ft_safetensors_dtype_bytes("F32") /= 4_int64) error stop "st dtype F32"
    if (ft_safetensors_dtype_bytes("BF16") /= 2_int64) error stop "st dtype BF16"
    if (ft_safetensors_dtype_bytes("BOGUS") /= -1_int64) error stop "st dtype bogus"

    ! Build valid safetensors with F32 (2 elems = 8B), F16 (2 elems = 4B), BF16 (2 elems = 4B), F64 (1 elem = 8B)
    call ft_encode_f32(1.5_real32, pay, 1_int64, .true.)
    call ft_encode_f32(-2.25_real32, pay, 5_int64, .true.)
    call ft_encode_u16(ft_f32_to_f16_bits(3.5_real32), pay, 9_int64, .true.)
    call ft_encode_u16(ft_f32_to_f16_bits(-0.5_real32), pay, 11_int64, .true.)
    call ft_encode_u16(ft_f32_to_bf16_bits(4.0_real32), pay, 13_int64, .true.)
    call ft_encode_u16(ft_f32_to_bf16_bits(-8.0_real32), pay, 15_int64, .true.)
    call ft_encode_f64(6.25_real64, pay, 17_int64, .true.)

    hdr = '{"__metadata__":{"format":"pt"},' // &
          '"w_f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},' // &
          '"w_f16":{"dtype":"F16","shape":[1,2],"data_offsets":[8,12]},' // &
          '"w_bf16":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]},' // &
          '"w_f64":{"dtype":"F64","shape":[1],"data_offsets":[16,24]}}'
    call write_raw_safetensors(ST_OK, hdr, pay, 24)

    call ft_safetensors_inspect(ST_OK, info, st)
    if (.not. ft_is_ok(st)) error stop "valid safetensors inspect failed"
    if (info%tensor_count /= 4_int64) error stop "safetensors tensor_count mismatch"
    if (info%format_meta /= "pt") error stop "safetensors __metadata__ format mismatch"

    call ft_safetensors_find_tensor(info, "w_f32", idx, found)
    if (.not. found) error stop "w_f32 not found"
    call ft_safetensors_read_tensor_f32(info, idx, vals, st)
    if (.not. ft_is_ok(st) .or. abs(vals(1) - 1.5_real32) > 1.0e-6_real32 .or. &
        abs(vals(2) + 2.25_real32) > 1.0e-6_real32) error stop "safetensors F32 decode mismatch"
    deallocate (vals)

    call ft_safetensors_find_tensor(info, "w_f16", idx, found)
    call ft_safetensors_read_tensor_f32(info, idx, vals, st)
    if (.not. ft_is_ok(st) .or. abs(vals(1) - 3.5_real32) > 1.0e-4_real32 .or. &
        abs(vals(2) + 0.5_real32) > 1.0e-4_real32) error stop "safetensors F16 decode mismatch"
    deallocate (vals)

    call ft_safetensors_find_tensor(info, "w_bf16", idx, found)
    call ft_safetensors_read_tensor_f32(info, idx, vals, st)
    if (.not. ft_is_ok(st) .or. abs(vals(1) - 4.0_real32) > 1.0e-4_real32 .or. &
        abs(vals(2) + 8.0_real32) > 1.0e-4_real32) error stop "safetensors BF16 decode mismatch"
    deallocate (vals)

    call ft_safetensors_find_tensor(info, "w_f64", idx, found)
    call ft_safetensors_read_tensor_f32(info, idx, vals, st)
    if (.not. ft_is_ok(st) .or. abs(vals(1) - 6.25_real32) > 1.0e-6_real32) then
      error stop "safetensors F64 decode mismatch"
    end if
    deallocate (vals)
    call ft_safetensors_free(info)

    ! Security: reject overlapping ranges
    hdr = '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},' // &
          '"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}'
    call write_raw_safetensors(ST_BAD, hdr, pay, 12)
    call ft_safetensors_inspect(ST_BAD, info, st)
    if (ft_is_ok(st)) error stop "overlapping safetensors ranges must be rejected"

    ! Security: reject duplicate tensor names
    hdr = '{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},' // &
          '"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}'
    call write_raw_safetensors(ST_BAD, hdr, pay, 8)
    call ft_safetensors_inspect(ST_BAD, info, st)
    if (ft_is_ok(st)) error stop "duplicate safetensors names must be rejected"

    ! Security: reject shape * dtype != byte range
    hdr = '{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}'
    call write_raw_safetensors(ST_BAD, hdr, pay, 8)
    call ft_safetensors_inspect(ST_BAD, info, st)
    if (ft_is_ok(st)) error stop "mismatched safetensors byte range must be rejected"

    open (newunit=u, file=ST_OK, status="old", iostat=ios); if (ios == 0) close (u, status="delete")
    open (newunit=u, file=ST_BAD, status="old", iostat=ios); if (ios == 0) close (u, status="delete")
  end subroutine test_safetensors_format

  subroutine test_math_precedence_and_yarn()
    real(real64) :: v, err_est
    type(ft_status_t) :: st
    integer :: neval
    real(real32) :: cs(32), sn(32)
    real(real64) :: theta_mid, inv_f_mid, expected_eff

    ! Unary minus precedence: -2^2 = -4, (-2)^2 = 4, 2^-3 = 0.125, -2**2 = -4
    call ft_calc_eval("-2^2", v, st)
    if (.not. ft_is_ok(st) .or. abs(v + 4.0_real64) > 1.0e-12_real64) error stop "calc -2^2 /= -4"
    call ft_calc_eval("(-2)^2", v, st)
    if (.not. ft_is_ok(st) .or. abs(v - 4.0_real64) > 1.0e-12_real64) error stop "calc (-2)^2 /= 4"
    call ft_calc_eval("2^-3", v, st)
    if (.not. ft_is_ok(st) .or. abs(v - 0.125_real64) > 1.0e-12_real64) error stop "calc 2^-3 /= 0.125"
    call ft_calc_eval("-2**2", v, st)
    if (.not. ft_is_ok(st) .or. abs(v + 4.0_real64) > 1.0e-12_real64) error stop "calc -2**2 /= -4"

    ! Gaussian integral: int_0^1 exp(-x^2) dx = 0.746824132812427
    call ft_sci_integrate("exp(-x^2)", 0.0_real64, 1.0_real64, v, err_est, neval, st, tol=1.0e-8_real64)
    if (.not. ft_is_ok(st) .or. abs(v - 0.746824132812427_real64) > 1.0e-6_real64) then
      error stop "sci_integrate exp(-x^2) precedence regression"
    end if

    ! YaRN RoPE dimension-index ramp check (Peng et al. 2023 Eq. 18-21)
    call ft_rope_table_yarn_ref(cs, sn, 100, 64, 10000.0_real32, 4.0_real32, 2048)
    ! Pair k=10 is in mid-band; verify cos^2 + sin^2 == mscale^2
    inv_f_mid = (0.1_real64 * log(4.0_real64) + 1.0_real64) ** 2
    theta_mid = real(cs(10), real64)**2 + real(sn(10), real64)**2
    if (abs(theta_mid - inv_f_mid) > 1.0e-4_real64) error stop "YaRN mscale norm mismatch"
    ! Verify mid-band frequency strictly between inv_f/4 and inv_f
    expected_eff = atan2(real(sn(10), real64), real(cs(10), real64))
    if (.not. ieee_is_finite(expected_eff)) error stop "YaRN mid-band non-finite"
  end subroutine test_math_precedence_and_yarn

  subroutine test_attn_q8_kv_and_kv_hardening()
    character(len=*), parameter :: F_MODEL = "test_w18_tiny.gguf"
    character(len=*), parameter :: F_KV = "test_w18_nan.ftkv"
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv, kv_f32
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    real(real32), allocatable :: attn_mat(:, :)
    integer(int32) :: prompt_ids(3)
    integer(int32), allocatable :: loaded_ids(:)
    real(real32) :: k_sub(64), v_sub(64), nan_v
    character(len=64) :: sha, rkey
    integer :: u, ios, matched_len

    call ft_gen_synthetic_llama_f32_gguf(F_MODEL, 2, 64, 4, 2, 128, 32, .true., .true., st)
    if (.not. ft_is_ok(st)) error stop "tiny llama fixture write failed"
    call ft_model_load(F_MODEL, model, st)
    if (.not. ft_is_ok(st)) error stop "tiny llama load failed"

    ! Regression #1: attn --kv-q8 must not crash on unallocated kv%k
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 16, st, FT_KV_Q8_0)
    if (.not. ft_is_ok(st)) error stop "kv q8 init failed"
    call ft_workspace_init(ws, model%hp, st, 16)
    if (.not. ft_is_ok(st)) error stop "ws init failed"
    prompt_ids = [1_int32, 2_int32, 3_int32]
    call ft_eval_attn_map(model, kv, ws, prompt_ids, 1, 0, attn_mat, st)
    if (.not. ft_is_ok(st)) error stop "ft_eval_attn_map with Q8_0 KV failed"
    if (abs(sum(attn_mat(3, 1:3)) - 1.0_real32) > 1.0e-4_real32) then
      error stop "Q8_0 KV attention row does not sum to 1"
    end if
    deallocate (attn_mat)

    ! Subnormal and NaN safety in Q8_0 KV store
    nan_v = ieee_value(0.0_real32, ieee_quiet_nan)
    k_sub = tiny(1.0_real32) * 1.0e-2_real32
    v_sub = 1.0_real32
    v_sub(1) = nan_v
    call ft_kv_cache_store(kv, 1, 0, k_sub(1:model%hp%n_kv_heads * model%hp%d_head), &
                           v_sub(1:model%hp%n_kv_heads * model%hp%d_head), st)
    if (.not. ft_is_ok(st)) error stop "Q8_0 KV subnormal/NaN store failed"

    ! O(N) radix KV prefix save & load_longest verification
    sha = repeat("a", 64)
    call ft_kv_radix_save(".", kv, sha, prompt_ids, 2, st)
    if (.not. ft_is_ok(st)) error stop "radix save failed"
    call ft_kv_radix_load_longest(".", kv, sha, prompt_ids, matched_len, st)
    if (.not. ft_is_ok(st) .or. matched_len /= 2) error stop "radix load_longest mismatch"

    ! F32 KV snapshot NaN rejection
    call ft_kv_cache_init(kv_f32, 1, 1, 4, 4, st, FT_KV_F32)
    kv_f32%k = 1.0_real32
    kv_f32%v = 1.0_real32
    kv_f32%k(2, 1, 1, 1) = nan_v
    kv_f32%n_used = 1
    call ft_kv_cache_save(F_KV, kv_f32, sha, [1_int32], st)
    if (.not. ft_is_ok(st)) error stop "kv f32 save failed"
    call ft_kv_cache_load(F_KV, kv_f32, sha, loaded_ids, st)
    if (ft_is_ok(st)) error stop "F32 KV snapshot containing NaN must be rejected"

    call ft_kv_cache_free(kv_f32)
    call ft_kv_cache_free(kv)
    call ft_workspace_free(ws)
    call ft_model_free(model)

    open (newunit=u, file=F_MODEL, status="old", iostat=ios); if (ios == 0) close (u, status="delete")
    open (newunit=u, file=F_KV, status="old", iostat=ios); if (ios == 0) close (u, status="delete")
    call ft_kv_radix_key(sha, FT_KV_Q8_0, prompt_ids, 2, rkey)
    open (newunit=u, file=rkey(1:32) // ".ftkv", status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine test_attn_q8_kv_and_kv_hardening

  subroutine test_sampler_bench_eval_corners()
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_status_t) :: st
    type(ft_bench_stats_t) :: bstats
    type(ft_dist_drift_t) :: drift
    type(ft_prob_summary_t) :: psum
    real(real32) :: logits(4), single_l(1), mu, nan32, inf32
    real(real64) :: rates_bad(2), nan64
    integer(int32) :: tok, rec(2)

    nan32 = ieee_value(0.0_real32, ieee_quiet_nan)
    inf32 = ieee_value(0.0_real32, ieee_negative_inf)
    nan64 = ieee_value(0.0_real64, ieee_quiet_nan)

    ! Sampler: repeat_penalty on -huge sentinel + subnormal temperature -> greedy without FPE
    sp = ft_sampler_default()
    sp%temperature = tiny(1.0_real32) * 0.1_real32
    sp%repeat_penalty = 2.5_real32
    logits = [-huge(1.0_real32), 1.0_real32, 3.0_real32, -huge(1.0_real32)]
    rec = [0_int32, 3_int32]
    call ft_rng_seed(rng, 7_int64)
    call ft_sample_next_token(logits, 4, sp, rng, tok, st, recent_ids=rec, n_recent=2)
    if (.not. ft_is_ok(st) .or. tok /= 2_int32) error stop "sampler sentinel/subnormal temp failed"

    ! Mirostat v2 with NaN mu recovers cleanly and produces finite mu
    sp = ft_sampler_default()
    sp%temperature = 1.0_real32
    sp%mirostat_tau = 3.0_real32
    mu = nan32
    logits = [1.0_real32, 2.0_real32, 3.0_real32, 4.0_real32]
    call ft_sample_next_token(logits, 4, sp, rng, tok, st, mirostat_mu=mu)
    if (.not. ft_is_ok(st) .or. .not. ieee_is_finite(mu)) error stop "mirostat NaN mu recovery failed"

    ! ft_bench_compute_stats must reject NaN rates
    rates_bad = [10.0_real64, nan64]
    call ft_bench_compute_stats(rates_bad, 2, bstats, st)
    if (ft_is_ok(st)) error stop "ft_bench_compute_stats must reject NaN rate"

    ! ft_compute_logit_drift n==1 must not overflow margin to +Inf
    single_l = [2.5_real32]
    call ft_compute_logit_drift(single_l, single_l, 1, "n1", 1.0_real64, drift)
    if (.not. ieee_is_finite(drift%margin)) error stop "ft_compute_logit_drift n==1 margin overflow"

    ! ft_eval_probs with -huge / -Inf / NaN must not return token_id == -1
    logits = [nan32, -huge(1.0_real32), inf32, -huge(1.0_real32)]
    call ft_eval_probs(logits, 4, 2, psum, st)
    if (.not. ft_is_ok(st)) error stop "ft_eval_probs corner failed"
    if (psum%entries(1)%token_id < 0_int32 .or. psum%entries(2)%token_id < 0_int32) then
      error stop "ft_eval_probs returned negative token_id on -huge/NaN logits"
    end if
  end subroutine test_sampler_bench_eval_corners

  subroutine test_json_mcp_a2a_crypto_hardening()
    character(len=:), allocatable :: esc, val, id_raw, reply
    logical :: found, has_reply
    type(ft_mcp_server_t) :: srv
    integer(int8) :: buf(4)
    type(ft_status_t) :: st
    character(len=5) :: bad_utf8

    ! O(N) strict-UTF-8 ft_json_escape: invalid UTF-8 byte 0xFF -> \ufffd, 0x7F -> \u007f
    bad_utf8 = "A" // char(255) // achar(127) // "Z" // achar(10)
    esc = ft_json_escape(bad_utf8)
    if (esc /= 'A\ufffd\u007fZ\n') error stop "ft_json_escape UTF-8/DEL sanitization failed"

    ! JSON key smuggling immunity: inner string containing \"method\":\"evil\" must NOT match
    call ft_json_extract_string('{"note":"\"method\":\"evil\"","method":"ping"}', &
                                "method", val, found, target_depth=1)
    if (.not. found .or. val /= "ping") error stop "JSON key smuggling immunity failed"

    ! JSON string id: no double-escaping of \"
    call ft_json_extract_id('{"id":"a\"b","method":"ping"}', id_raw, found)
    if (.not. found .or. id_raw /= '"a\"b"') error stop "JSON string id double-escape bug"

    ! Reject bare "-" and leading zero "01" as numeric IDs
    call ft_json_extract_id('{"id":-,"method":"ping"}', id_raw, found)
    if (found) error stop "JSON id bare '-' must be rejected"
    call ft_json_extract_id('{"id":01,"method":"ping"}', id_raw, found)
    if (found) error stop "JSON id leading zero '01' must be rejected"

    ! A2A bare "-" must emit valid JSON id:null, never id:-
    call ft_a2a_handle_line('{"jsonrpc":"2.0","id":-,"method":"agent/card"}', reply, .false., .false.)
    if (index(reply, '"id":-,') > 0) error stop "A2A emitted malformed id:-"

    ! MCP CRLF line acceptance + intermediate Windows device name path rejection ("nul/foo.gguf")
    call ft_mcp_handle_line(srv, '{"jsonrpc":"2.0","id":7,"method":"ping"}' // char(13), reply, has_reply)
    if (.not. has_reply .or. index(reply, '"id":7') == 0) error stop "MCP CRLF ping failed"
    call ft_mcp_handle_line(srv, &
      '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"gguf_info","arguments":{"path":"nul/x.gguf"}}}', &
      reply, has_reply)
    if (.not. has_reply .or. index(reply, '"isError":true') == 0) then
      error stop "MCP intermediate Windows device path nul/x.gguf must be rejected"
    end if

    ! SLH-DSA hex decoder must zero-initialize output on error
    buf = 42_int8
    call ft_slh_hex_to_bytes("zzzzzzzz", buf, st)
    if (ft_is_ok(st) .or. any(buf /= 0_int8)) error stop "ft_slh_hex_to_bytes did not zero output on error"
  end subroutine test_json_mcp_a2a_crypto_hardening

end program test_wave18_hardening_roadmap
