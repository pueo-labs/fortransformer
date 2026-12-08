!> Wave 17 & Security/QA regression test suite (100% offline, zero dependencies):
!>   1. Q8_0 quantized KV cache (FT_KV_Q8_0): 3.76x byte reduction, T0 ref==par,
!>      tight logit drift vs F32 KV, FTKV0001 save/load & SHA3 radix cache reuse.
!>   2. DRY (Don't Repeat Yourself) sequence-aware anti-repetition sampler.
!>   3. XTC (Exclusionary Top-Choice) anti-cliche sampler & determinism.
!>   4. Per-token additive logit bias steering & banning.
!>   5. YaRN RoPE long-context wavelength ramp & attention mscale identity.
!>   6. Adversarial audit regressions (m/s unit slash bug, negative-base pow,
!>      int64 floor, FFT AC peak over large DC, leading-NaN argmax, whitespace &
!>      Windows-device path sandbox, empty KG query, A2A JSON-RPC id echo,
!>      zero-head fixture SIGFPE guard).
program test_wave17_llama_utils
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_status_t, ft_is_ok, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            FT_KV_F32, FT_KV_F16, FT_KV_Q8_0, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_free, ft_kv_cache_bytes, &
                            ft_kv_cache_save, ft_kv_cache_load, &
                            ft_kv_radix_save, ft_kv_radix_load_longest, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_prefill_ref, ft_forward_token_ref, &
                            ft_generate_greedy_ref, ft_generate_prompt_lookup, ft_spec_stats_t, &
                            ft_imatrix_layer_t, ft_eval_imatrix, &
                            ft_rope_table_ref, ft_rope_table_yarn_ref, &
                            ft_rng_t, ft_rng_seed, &
                            ft_sampler_params_t, ft_sampler_default, ft_sample_next_token, &
                            ft_sci_units_str, ft_sci_eval_expr_x, ft_sci_fft_power, &
                            ft_calc_eval, ft_context_t, ft_tool_call_t, ft_context_init, &
                            ft_agent_exec_tool, ft_kg_t, ft_kg_init, ft_kg_free, &
                            ft_kg_add_node, ft_kg_build_csr, ft_kg_query_context, &
                            ft_a2a_handle_line
  use ft_kernels_ref, only: ft_argmax_f32_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  implicit none

  call test_q8_kv_cache()
  call test_dry_xtc_logit_bias()
  call test_top_nsigma_typical_mirostat()
  call test_prompt_lookup_and_imatrix()
  call test_yarn_rope()
  call test_audit_regressions()

  print '(a)', "test_wave17_llama_utils: all Q8_0 KV, DRY, XTC, Top-N-Sigma, Typical-P, " // &
               "Mirostat v2, YaRN, prompt-lookup, imatrix, and audit checks passed"

contains

  subroutine assert_true(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      print '(a,a)', "FAIL: ", msg
      error stop 1
    end if
  end subroutine assert_true

  subroutine test_q8_kv_cache()
    character(len=*), parameter :: MPATH = "test_w17_q8kv.gguf"
    character(len=*), parameter :: SNAP  = "test_w17_q8kv.ftkv"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv_f32, kv_f16, kv_q8_ref, kv_q8_par, kv_q8_load
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    integer(int32) :: p_ids(5)
    integer(int32), allocatable :: loaded_ids(:)
    real(real32), allocatable :: log_f32(:), log_q8_ref(:), log_q8_par(:), log_q8_ld(:)
    integer(int64) :: b_f32, b_f16, b_q8
    real(real32) :: max_diff_f32, max_diff_par, max_diff_ld
    character(len=64) :: dummy_sha
    integer :: i, bit_diffs, u, ios, matched_n

    ! 1. Exact Q8_0 byte reduction check for real-sized d_h = 128
    call ft_kv_cache_init(kv_f32, 4, 4, 128, 64, st, kv_type=FT_KV_F32)
    call assert_true(ft_is_ok(st), "init large F32 KV")
    call ft_kv_cache_init(kv_f16, 4, 4, 128, 64, st, kv_type=FT_KV_F16)
    call assert_true(ft_is_ok(st), "init large F16 KV")
    call ft_kv_cache_init(kv_q8_ref, 4, 4, 128, 64, st, kv_type=FT_KV_Q8_0)
    call assert_true(ft_is_ok(st), "init large Q8_0 KV")
    b_f32 = ft_kv_cache_bytes(kv_f32)
    b_f16 = ft_kv_cache_bytes(kv_f16)
    b_q8  = ft_kv_cache_bytes(kv_q8_ref)
    ! 128 floats = 512 B F32, 256 B F16, 128 + 4*2 = 136 B Q8_0 (3.7647x compression)
    call assert_true(b_f32 * 136_int64 == b_q8 * 512_int64, "Q8_0 KV exact 3.76x byte ratio at d_h=128")
    call assert_true(b_q8 < b_f16, "Q8_0 KV strictly smaller than F16 KV")
    call ft_kv_cache_free(kv_f32); call ft_kv_cache_free(kv_f16); call ft_kv_cache_free(kv_q8_ref)

    ! 2. End-to-end synthetic model forward pass: Q8_0 ref == Q8_0 par (T0) & tight vs F32
    call ft_gen_synthetic_llama_f32_gguf(MPATH, 2, 64, 4, 2, 128, 32, .true., .true., st)
    call assert_true(ft_is_ok(st), "generate synthetic model for Q8_0 KV test")
    call ft_model_load(MPATH, m, st)
    call assert_true(ft_is_ok(st), "load synthetic model")
    call ft_workspace_init(ws, m%hp, st, max_ctx=32)
    call assert_true(ft_is_ok(st), "init workspace")

    call ft_kv_cache_init(kv_f32,    m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st, FT_KV_F32)
    call ft_kv_cache_init(kv_q8_ref, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st, FT_KV_Q8_0)
    call ft_kv_cache_init(kv_q8_par, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st, FT_KV_Q8_0)
    call ft_kv_cache_init(kv_q8_load, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st, FT_KV_Q8_0)

    p_ids = [1_int32, 7_int32, 19_int32, 42_int32, 99_int32]
    call ft_prefill_ref(m, kv_f32, ws, p_ids, st)
    call assert_true(ft_is_ok(st), "F32 KV prefill")
    log_f32 = ws%logits

    call ft_prefill_ref(m, kv_q8_ref, ws, p_ids, st)
    call assert_true(ft_is_ok(st), "Q8_0 KV ref prefill")
    log_q8_ref = ws%logits

    do i = 1, 5
      call ft_forward_token_ref(m, kv_q8_par, ws, p_ids(i), i - 1, st, use_par=.true.)
      call assert_true(ft_is_ok(st), "Q8_0 KV par token forward")
    end do
    log_q8_par = ws%logits

    max_diff_f32 = maxval(abs(log_q8_ref - log_f32))
    max_diff_par = maxval(abs(log_q8_par - log_q8_ref))
    print '(a,es11.3,a,es11.3)', "Q8_0 KV drift vs F32=", max_diff_f32, "   par-vs-ref=", max_diff_par
    call assert_true(max_diff_f32 < 0.10_real32, "Q8_0 KV logit drift vs F32 KV < 0.10")
    call assert_true(maxloc(log_q8_ref, 1) == maxloc(log_f32, 1), "Q8_0 KV preserves exact top-1 token vs F32 KV")
    call assert_true(max_diff_par < 1.0e-5_real32, "Q8_0 KV par matches ref within T2/T3")

    ! 3. FTKV0001 save/load + SHA3 radix cache reuse with FT_KV_Q8_0
    dummy_sha = repeat("a", 64)
    call ft_kv_cache_save(SNAP, kv_q8_ref, dummy_sha, p_ids(1:4), st, n_used_override=4)
    call assert_true(ft_is_ok(st), "Q8_0 FTKV0001 save with n_used_override")
    call ft_kv_cache_load(SNAP, kv_q8_load, dummy_sha, loaded_ids, st)
    call assert_true(ft_is_ok(st), "Q8_0 FTKV0001 load")
    call assert_true(kv_q8_load%n_used == 4 .and. size(loaded_ids) == 4, "Q8_0 snapshot count exact")
    call ft_forward_token_ref(m, kv_q8_load, ws, p_ids(5), 4, st)
    call assert_true(ft_is_ok(st), "Q8_0 warm resumed forward")
    log_q8_ld = ws%logits
    bit_diffs = 0
    do i = 1, size(log_q8_ref)
      if (transfer(log_q8_ref(i), 0_int32) /= transfer(log_q8_ld(i), 0_int32)) bit_diffs = bit_diffs + 1
    end do
    max_diff_ld = maxval(abs(log_q8_ref - log_q8_ld))
    call assert_true(bit_diffs == 0 .and. max_diff_ld <= 0.0_real32, "Q8_0 snapshot resume is T0 bit-identical")

    ! Also verify radix prefix save/load with Q8_0
    call ft_kv_radix_save(".", kv_q8_ref, dummy_sha, p_ids, 3, st)
    call assert_true(ft_is_ok(st), "Q8_0 radix save")
    call ft_kv_radix_load_longest(".", kv_q8_load, dummy_sha, p_ids(1:4), matched_n, st)
    call assert_true(ft_is_ok(st) .and. matched_n == 3, "Q8_0 radix longest prefix hit == 3")

    ! Clean up temporary files
    block
      use fortransformer, only: ft_kv_radix_key
      character(len=64) :: rkey
      call ft_kv_radix_key(dummy_sha, FT_KV_Q8_0, p_ids, 3, rkey)
      open (newunit=u, file="./" // rkey(1:32) // ".ftkv", status="old", iostat=ios)
      if (ios == 0) close (u, status="delete")
    end block
    open (newunit=u, file=SNAP, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
    open (newunit=u, file=MPATH, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv_f32); call ft_kv_cache_free(kv_q8_ref)
    call ft_kv_cache_free(kv_q8_par); call ft_kv_cache_free(kv_q8_load)
    call ft_model_free(m)
  end subroutine test_q8_kv_cache

  subroutine test_dry_xtc_logit_bias()
    real(real32) :: logits(8)
    integer(int32) :: hist(7), tok1, tok2
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng1, rng2
    type(ft_status_t) :: st
    integer :: i

    ! 1. DRY sampler: repeating [1,2,3] -> token 4 should be strongly penalized
    logits = [0.0_real32, 0.0_real32, 0.0_real32, 0.0_real32, 2.0_real32, 1.5_real32, 0.0_real32, 0.0_real32]
    hist = [1_int32, 2_int32, 3_int32, 4_int32, 1_int32, 2_int32, 3_int32]
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    sp%dry_multiplier = 2.0_real32
    sp%dry_base = 2.0_real32
    sp%dry_allowed_length = 2
    call ft_rng_seed(rng1, 7_int64)
    ! Match len for token 4 is 3 >= 2 -> penalty = 2.0 * 2^(3-2) = 4.0 -> logit(4) drops 2.0 -> -2.0; token 5 wins!
    call ft_sample_next_token(logits, 8, sp, rng1, tok1, st, recent_ids=hist, n_recent=7)
    call assert_true(ft_is_ok(st) .and. tok1 == 5_int32, "DRY penalizes repeated 3-gram continuation token 4")

    ! Allowed length check: if dry_allowed_length = 4 (> match_len 3), token 4 is NOT penalized
    sp%dry_allowed_length = 4
    call ft_sample_next_token(logits, 8, sp, rng1, tok1, st, recent_ids=hist, n_recent=7)
    call assert_true(ft_is_ok(st) .and. tok1 == 4_int32, "DRY leaves n-grams shorter than allowed_length untouched")

    ! 2. XTC sampler: logits giving probs approx [0.45, 0.40, 0.14, ...]; xtc_prob=1.0, thresh=0.10
    !    All 3 top tokens exceed 0.10 -> top 2 excluded, lowest qualifying token (id 2) kept!
    logits = -20.0_real32
    logits(1) = log(0.45_real32)
    logits(2) = log(0.40_real32)
    logits(3) = log(0.14_real32)
    logits(4) = log(0.01_real32)
    sp = ft_sampler_default()
    sp%temperature = 1.0_real32
    sp%top_k = 0
    sp%top_p = 1.0_real32
    sp%xtc_probability = 1.0_real32
    sp%xtc_threshold = 0.10_real32
    call ft_rng_seed(rng1, 123_int64)
    call ft_rng_seed(rng2, 123_int64)
    do i = 1, 10
      call ft_sample_next_token(logits, 8, sp, rng1, tok1, st)
      call assert_true(ft_is_ok(st), "XTC sample status ok")
      call assert_true(tok1 == 2_int32 .or. tok1 == 3_int32, "XTC excludes top-2 over-confident tokens while keeping token 2")
      call ft_sample_next_token(logits, 8, sp, rng2, tok2, st)
      call assert_true(tok1 == tok2, "XTC deterministic under fixed xoshiro128** seed")
    end do

    ! 3. Per-token additive logit bias (steering & banning)
    logits = 0.0_real32
    logits(1) = 5.0_real32
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    sp%bias_ids = [0_int32, 6_int32]
    sp%bias_vals = [-100.0_real32, 3.0_real32]
    call ft_sample_next_token(logits, 8, sp, rng1, tok1, st)
    call assert_true(ft_is_ok(st) .and. tok1 == 6_int32, "logit bias bans token 0 and steers to token 6")
  end subroutine test_dry_xtc_logit_bias

  subroutine test_top_nsigma_typical_mirostat()
    real(real32) :: logits(16), mu_v, mu_before
    integer(int32) :: tok
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_status_t) :: st
    integer :: i

    ! 1. Top-N-Sigma: two high signal tokens (10.0, 9.5) + 14 Gaussian noise tokens (0.0)
    !    sigma ~ 3.1; with top_n_sigma = 1.0, threshold ~ 6.9 -> ONLY tokens 0 and 1 survive even at temp=10.0!
    logits = 0.0_real32
    logits(1) = 10.0_real32
    logits(2) = 9.5_real32
    sp = ft_sampler_default()
    sp%temperature = 10.0_real32
    sp%top_k = 0
    sp%top_p = 1.0_real32
    sp%top_n_sigma = 1.0_real32
    call ft_rng_seed(rng, 99_int64)
    do i = 1, 20
      call ft_sample_next_token(logits, 16, sp, rng, tok, st)
      call assert_true(ft_is_ok(st) .and. (tok == 0_int32 .or. tok == 1_int32), &
                       "Top-N-Sigma prunes noise tail even at temp=10.0")
    end do

    ! 2. Locally Typical Sampling (typical_p = 0.5)
    logits = -10.0_real32
    logits(1) = 0.0_real32
    logits(2) = -0.1_real32
    logits(3) = -0.2_real32
    logits(4) = -0.3_real32
    sp = ft_sampler_default()
    sp%temperature = 1.0_real32
    sp%top_k = 0
    sp%top_p = 1.0_real32
    sp%typical_p = 0.5_real32
    call ft_rng_seed(rng, 55_int64)
    do i = 1, 10
      call ft_sample_next_token(logits, 16, sp, rng, tok, st)
      call assert_true(ft_is_ok(st) .and. tok >= 0_int32 .and. tok <= 3_int32, &
                       "Typical-P retains high-typicality core tokens")
    end do

    ! 3. Mirostat v2: mu adapts online toward target tau
    sp = ft_sampler_default()
    sp%temperature = 1.0_real32
    sp%top_k = 0
    sp%top_p = 1.0_real32
    sp%mirostat_tau = 3.0_real32
    sp%mirostat_eta = 0.2_real32
    mu_v = 2.0_real32 * sp%mirostat_tau
    mu_before = mu_v
    call ft_rng_seed(rng, 77_int64)
    call ft_sample_next_token(logits, 16, sp, rng, tok, st, mirostat_mu=mu_v)
    call assert_true(ft_is_ok(st) .and. abs(mu_v - mu_before) > 1.0e-6_real32, "Mirostat v2 updates mu feedback state")
  end subroutine test_top_nsigma_typical_mirostat

  subroutine test_prompt_lookup_and_imatrix()
    character(len=*), parameter :: MPATH = "test_w17_lookup.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    type(ft_spec_stats_t) :: sstats
    type(ft_imatrix_layer_t), allocatable :: im_rows(:)
    real(real64), allocatable :: ch_e(:, :)
    integer(int32) :: p_ids(10)
    integer(int32), allocatable :: g_ref(:), g_lu(:)
    integer :: u, ios, l

    call ft_gen_synthetic_llama_f32_gguf(MPATH, 2, 64, 4, 2, 128, 64, .true., .true., st)
    call assert_true(ft_is_ok(st), "generate synthetic model for lookup + imatrix")
    call ft_model_load(MPATH, m, st)
    call assert_true(ft_is_ok(st), "load synthetic model")
    call ft_workspace_init(ws, m%hp, st, max_ctx=64)
    call ft_kv_cache_init(kv1, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 64, st, FT_KV_F32)
    call ft_kv_cache_init(kv2, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 64, st, FT_KV_F32)

    ! Repeated prompt pattern so n-gram lookup triggers drafts cleanly
    p_ids = [1_int32, 5_int32, 9_int32, 12_int32, 15_int32, 5_int32, 9_int32, 12_int32, 5_int32, 9_int32]
    call ft_generate_greedy_ref(m, kv1, ws, p_ids, 12, g_ref, st, stop_on_eos=.false.)
    call assert_true(ft_is_ok(st), "baseline greedy decode")
    call ft_generate_prompt_lookup(m, kv2, ws, p_ids, 12, 2, 4, g_lu, st, &
                                   stop_on_eos=.false., spec_stats=sstats)
    call assert_true(ft_is_ok(st), "prompt lookup self-speculative decode")
    call assert_true(size(g_lu) == size(g_ref), "prompt lookup generated exact token count")
    call assert_true(all(g_lu == g_ref), "prompt lookup 100% token-for-token identical to greedy baseline")

    ! Importance Matrix calibration check
    call ft_eval_imatrix(m, kv1, ws, p_ids, im_rows, ch_e, st)
    call assert_true(ft_is_ok(st), "ft_eval_imatrix status ok")
    call assert_true(size(im_rows) == m%hp%n_layers, "imatrix row count == n_layers")
    do l = 1, m%hp%n_layers
      call assert_true(im_rows(l)%mean_sq_energy > 0.0_real64 .and. &
                       im_rows(l)%rms_act > 0.0_real64 .and. &
                       im_rows(l)%outlier_ratio >= 1.0_real64, "imatrix per-layer statistics valid")
    end do

    open (newunit=u, file=MPATH, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv1); call ft_kv_cache_free(kv2)
    call ft_model_free(m)
  end subroutine test_prompt_lookup_and_imatrix

  subroutine test_yarn_rope()
    integer, parameter :: N_ROT = 64, N_PAIRS = 32
    real(real32) :: cs_ref(N_PAIRS), sn_ref(N_PAIRS), cs_y1(N_PAIRS), sn_y1(N_PAIRS)
    real(real32) :: cs_y4(N_PAIRS), sn_y4(N_PAIRS)
    real(real64) :: expected_mscale, norm_k, max_id_diff
    integer :: k

    ! 1. Identity at yarn_scale == 1.0 vs standard ft_rope_table_ref
    call ft_rope_table_ref(cs_ref, sn_ref, 37, N_ROT, 10000.0_real32)
    call ft_rope_table_yarn_ref(cs_y1, sn_y1, 37, N_ROT, 10000.0_real32, 1.0_real32, 2048)
    max_id_diff = max(maxval(abs(cs_ref - cs_y1)), maxval(abs(sn_ref - sn_y1)))
    call assert_true(max_id_diff < 1.0e-5_real64, "YaRN scale=1.0 matches standard RoPE")

    ! 2. Scale = 4.0: norm of (cs, sn) equals exact YaRN mscale = 0.1 * ln(4) + 1.0
    call ft_rope_table_yarn_ref(cs_y4, sn_y4, 120, N_ROT, 10000.0_real32, 4.0_real32, 2048)
    expected_mscale = 0.1_real64 * log(4.0_real64) + 1.0_real64
    do k = 1, N_PAIRS
      norm_k = sqrt(real(cs_y4(k), real64)**2 + real(sn_y4(k), real64)**2)
      call assert_true(abs(norm_k - expected_mscale) < 1.0e-5_real64, "YaRN mscale norm exact")
    end do
    ! Highest-frequency pair (k=1, inv_f=1.0, rot_count >> 32) stays uninterpolated
    call assert_true(abs(real(cs_y4(1), real64) / expected_mscale - cos(120.0_real64)) < 1.0e-5_real64, &
                     "YaRN high-freq pair unscaled")
    ! Lowest-frequency pair (k=N_PAIRS, rot_count < 1) scaled by 1/4
    block
      real(real64) :: inv_low, th_low
      inv_low = 10000.0_real64 ** (-real(2 * (N_PAIRS - 1), real64) / real(N_ROT, real64))
      th_low = 120.0_real64 * (inv_low / 4.0_real64)
      call assert_true(abs(real(cs_y4(N_PAIRS), real64) / expected_mscale - cos(th_low)) < 1.0e-5_real64, &
                       "YaRN low-freq pair interpolated by 1/scale")
    end block
  end subroutine test_yarn_rope

  subroutine test_audit_regressions()
    type(ft_status_t) :: st
    character(len=:), allocatable :: out_s, reply, kg_ctx
    real(real64) :: v, sig(16), peak_p, energy
    real(real32) :: nan_v, logits(4), bval, sval
    integer(int32) :: bid, sid
    integer :: i, pbin, n_m
    type(ft_context_t) :: ctx
    type(ft_tool_call_t) :: tc
    type(ft_kg_t) :: kg
    logical :: ok_t
    real(real64), parameter :: TWO_PI = 6.283185307179586476925286766559_real64

    ! Critical #6: m/s -> km/h with "/" character no longer truncated by list-directed read
    call ft_sci_units_str("10 m/s km/h", out_s, st)
    call assert_true(ft_is_ok(st) .and. index(out_s, "36") > 0 .and. index(out_s, "km/h") > 0, &
                     "units m/s -> km/h works despite slash character")

    ! Critical #8: negative base with integer real exponent + huge floor
    call ft_calc_eval("(-2)^3", v, st)
    call assert_true(ft_is_ok(st) .and. abs(v + 8.0_real64) < 1.0e-12_real64, "calc (-2)^3 == -8")
    call ft_sci_eval_expr_x("(-x)^2", 3.0_real64, v, st)
    call assert_true(ft_is_ok(st) .and. abs(v - 9.0_real64) < 1.0e-12_real64, "sci_tools (-x)^2 at x=3 == 9")
    call ft_calc_eval("floor(1e12)", v, st)
    call assert_true(ft_is_ok(st) .and. abs(v - 1.0e12_real64) < 1.0_real64, "floor(1e12) safe without int32 overflow")

    ! Medium #19: FFT AC peak detected even when DC offset is huge (100.0)
    do i = 0, 15
      sig(i + 1) = 100.0_real64 + 1.0_real64 * cos(TWO_PI * 2.0_real64 * real(i, real64) / 16.0_real64)
    end do
    call ft_sci_fft_power(sig, 16, pbin, peak_p, energy, st)
    call assert_true(ft_is_ok(st) .and. pbin == 2, "FFT selects AC peak bin 2 despite large DC offset")

    ! High #14: leading NaN in ft_argmax_f32_ref does not poison argmax
    nan_v = ieee_value(0.0_real32, ieee_quiet_nan)
    logits = [nan_v, 1.5_real32, 3.0_real32, 2.0_real32]
    call ft_argmax_f32_ref(logits, 4, bid, bval, sid, sval)
    call assert_true(bid == 2_int32 .and. abs(bval - 3.0_real32) < 1.0e-6_real32 .and. sid == 3_int32, &
                     "ft_argmax_f32_ref skips leading NaN")

    ! High #9: leading whitespace and Windows reserved device names rejected in read_file
    call ft_context_init(ctx)
    tc%valid = .true.; tc%name = "read_file"; tc%arg_path = " /etc/passwd"
    block
      use fortransformer, only: ft_tokenizer_t
      type(ft_tokenizer_t) :: dummy_tok
      call ft_agent_exec_tool(tc, ctx, dummy_tok, out_s, ok_t)
      call assert_true(.not. ok_t, "sandbox rejects leading-whitespace absolute path")
      tc%arg_path = "CON"
      call ft_agent_exec_tool(tc, ctx, dummy_tok, out_s, ok_t)
      call assert_true(.not. ok_t, "sandbox rejects Windows device CON")
      tc%arg_path = "sub/NUL.txt"
      call ft_agent_exec_tool(tc, ctx, dummy_tok, out_s, ok_t)
      call assert_true(.not. ok_t, "sandbox rejects Windows device NUL.txt")
    end block

    ! Medium #20: empty KG query returns 0 matches (not whole graph)
    call ft_kg_init(kg)
    call ft_kg_add_node(kg, "mod_a", "module", "test", i)
    call ft_kg_build_csr(kg)
    call ft_kg_query_context(kg, "", 2, 512, kg_ctx, n_m)
    call assert_true(n_m == 0 .and. len(kg_ctx) == 0, "empty KG query matches 0 nodes")
    call ft_kg_free(kg)

    ! High #13: A2A JSON-RPC echoes numeric request id
    call ft_a2a_handle_line('{"jsonrpc":"2.0","id":42,"method":"agent/card"}', reply, .false., .false.)
    call assert_true(index(reply, '"id":42') > 0, "A2A echoes client JSON-RPC id 42")

    ! Critical #3: zero n_heads returns clean error instead of SIGFPE
    call ft_gen_synthetic_llama_f32_gguf("should_not_exist.gguf", 1, 16, 0, 1, 32, 8, .true., .true., st)
    call assert_true(.not. ft_is_ok(st), "fixture generator rejects n_heads=0 without SIGFPE")
  end subroutine test_audit_regressions

end program test_wave17_llama_utils
