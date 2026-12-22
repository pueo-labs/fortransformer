!> Wave 11 offline tests for K15 xoshiro128** RNG and K14 token sampling:
!>   1. Exact C-reference checksums for xoshiro128** on state (1,2,3,4):
!>      XOR = 6769285, SUM = 2148380728420541 over 10**6 outputs.
!>   2. Issue #19 23-bit midpoint Gumbel T0 endpoint tests (w=0 -> U=2**-24,
!>      w=2**32-1 -> U=1-2**-24, strictly finite -log(-log(U))).
!>   3. Greedy equivalence (temp=0 == ft_argmax_f32_ref, lowest-ID tie rule).
!>   4. Sign-aware repetition penalty, top_k, min_p, top_p nucleus, Gumbel-max,
!>      NaN logit hardening, and byte-identical seeded generation across runs.
program test_rng_sampler
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use ft_kinds, only: int32, int64, real32
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_FORMAT, FT_ERR_INVALID_ARG
  use ft_rng, only: FT_RNG_MASK32, ft_rng_t, ft_rng_seed, ft_rng_set_state, &
                    ft_rng_next_u32, ft_rng_uniform_from_u32, &
                    ft_rng_gumbel_u_from_u32, ft_rng_gumbel_f32
  use ft_sampler, only: ft_sampler_params_t, ft_sampler_default, ft_sample_next_token
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_generate_sampled_ref, ft_gen_stats_t
  use ft_tokenizer, only: ft_tokenizer_token_bytes
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  implicit none

  call test_xoshiro128_c_reference_checksums()
  call test_gumbel_23bit_midpoint_endpoints()
  call test_sampler_filters_and_security()
  call test_seeded_end_to_end_reproducibility()

  print '(a)', "test_rng_sampler: all Wave 11 K15 RNG and K14 sampler checks passed"

contains

  subroutine remove_if_exists(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    logical :: ex

    inquire (file=path, exist=ex)
    if (ex) then
      open (newunit=u, file=path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete")
    end if
  end subroutine remove_if_exists

  !> Verify exact Blackman & Vigna C reference checksums for xoshiro128** (state 1,2,3,4).
  subroutine test_xoshiro128_c_reference_checksums()
    type(ft_rng_t) :: rng
    integer(int64) :: r, cx, cs
    integer :: i

    call ft_rng_set_state(rng, 1_int64, 2_int64, 3_int64, 4_int64)
    cx = 0_int64
    cs = 0_int64
    do i = 1, 1000000
      call ft_rng_next_u32(rng, r)
      cx = ieor(cx, r)
      cs = cs + r
    end do
    if (cx /= 6769285_int64 .or. cs /= 2148380728420541_int64) then
      error stop "FAIL: xoshiro128** 10**6 checksum mismatch vs C reference"
    end if

    ! Zero seed must produce a valid non-zero state
    call ft_rng_seed(rng, 0_int64)
    if (all(rng%s == 0_int64)) error stop "FAIL: seed=0 produced all-zero RNG state"
  end subroutine test_xoshiro128_c_reference_checksums

  !> Verify Issue #19 23-bit midpoint uniform endpoints: U in [2**-24, 1 - 2**-24].
  subroutine test_gumbel_23bit_midpoint_endpoints()
    real(real32) :: u_lo, u_hi, g_lo, g_hi, u_std
    type(ft_rng_t) :: rng
    integer :: i

    u_lo = ft_rng_gumbel_u_from_u32(0_int64)
    u_hi = ft_rng_gumbel_u_from_u32(FT_RNG_MASK32)
    if (transfer(u_lo, 0_int32) /= transfer(scale(1.0_real32, -24), 0_int32)) then
      error stop "FAIL: Gumbel midpoint k=0 must equal 2**-24 exact"
    end if
    if (transfer(u_hi, 0_int32) /= transfer(1.0_real32 - scale(1.0_real32, -24), 0_int32)) then
      error stop "FAIL: Gumbel midpoint k=2**23-1 must equal 1 - 2**-24 exact"
    end if

    g_lo = -log(-log(u_lo))
    g_hi = -log(-log(u_hi))
    if (.not. (ieee_is_finite(g_lo) .and. ieee_is_finite(g_hi))) then
      error stop "FAIL: Gumbel midpoint endpoints must produce finite variates"
    end if

    ! Standard 24-bit uniform [0, 1)
    u_std = ft_rng_uniform_from_u32(0_int64)
    if (transfer(u_std, 0_int32) /= transfer(0.0_real32, 0_int32)) error stop "FAIL: uniform(0) must be 0.0"
    u_std = ft_rng_uniform_from_u32(FT_RNG_MASK32)
    if (.not. (u_std >= 0.0_real32 .and. u_std < 1.0_real32)) error stop "FAIL: uniform < 1.0"

    ! 10,000 Gumbel draws must all be finite
    call ft_rng_seed(rng, 1957_int64)
    do i = 1, 10000
      call ft_rng_gumbel_f32(rng, g_lo)
      if (.not. ieee_is_finite(g_lo)) error stop "FAIL: non-finite Gumbel draw"
    end do
  end subroutine test_gumbel_23bit_midpoint_endpoints

  !> Verify greedy tie-breaking, repetition penalty, top_k, min_p, top_p, Gumbel,
  !> and security hardening against invalid params and all-NaN logits.
  subroutine test_sampler_filters_and_security()
    real(real32) :: logits(6), nan_logits(4)
    integer(int32) :: rec(2), tok
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_status_t) :: st
    integer :: i

    call ft_rng_seed(rng, 12345_int64)

    ! 1. Exact tie in greedy mode (temp=0): lowest ID (0-based id 1) must win over id 4
    logits = [-1.0_real32, 3.0_real32, 0.5_real32, 1.0_real32, 3.0_real32, -2.0_real32]
    sp = ft_sampler_default()
    call ft_sample_next_token(logits, 6, sp, rng, tok, st)
    if (.not. ft_is_ok(st) .or. tok /= 1_int32) error stop "FAIL: greedy tie must pick lowest ID"

    ! 2. Repetition penalty lowers positive logit 3.0 -> 1.5, so id 4 (3.0) wins
    sp%repeat_penalty = 2.0_real32
    rec = [1_int32, 1_int32] ! duplicate in history must penalize only once
    call ft_sample_next_token(logits, 6, sp, rng, tok, st, recent_ids=rec, n_recent=2)
    if (.not. ft_is_ok(st) .or. tok /= 4_int32) error stop "FAIL: repetition penalty on positive logit"

    ! 3. top_k = 1 always selects top candidate even at high temperature
    sp = ft_sampler_default()
    sp%temperature = 2.0_real32
    sp%top_k = 1
    sp%top_p = 1.0_real32
    logits = [0.0_real32, 0.0_real32, 5.0_real32, 0.0_real32, 0.0_real32, 0.0_real32]
    do i = 1, 20
      call ft_sample_next_token(logits, 6, sp, rng, tok, st)
      if (.not. ft_is_ok(st) .or. tok /= 2_int32) error stop "FAIL: top_k=1 filter"
    end do

    ! 4. min_p = 0.5 keeps only tokens with p >= 0.5 * p_max (here only id 2 & id 3)
    sp = ft_sampler_default()
    sp%temperature = 1.0_real32
    sp%top_k = 0
    sp%top_p = 1.0_real32
    sp%min_p = 0.5_real32
    logits = [-5.0_real32, -5.0_real32, 2.0_real32, 1.9_real32, -5.0_real32, -5.0_real32]
    do i = 1, 50
      call ft_sample_next_token(logits, 6, sp, rng, tok, st)
      if (.not. ft_is_ok(st) .or. (tok /= 2_int32 .and. tok /= 3_int32)) then
        error stop "FAIL: min_p allowed low-probability token"
      end if
    end do

    ! 5. top_p = 0.5 on dominant logit (p > 0.99) keeps only id 2; also test Gumbel-max
    sp = ft_sampler_default()
    sp%temperature = 1.0_real32
    sp%top_k = 0
    sp%top_p = 0.5_real32
    sp%use_gumbel = .true.
    logits = [-10.0_real32, -10.0_real32, 10.0_real32, -10.0_real32, -10.0_real32, -10.0_real32]
    call ft_sample_next_token(logits, 6, sp, rng, tok, st)
    if (.not. ft_is_ok(st) .or. tok /= 2_int32) error stop "FAIL: top_p + Gumbel dominant token"

    ! 6. Security: all-NaN logits and invalid parameters fail cleanly
    nan_logits = ieee_value(0.0_real32, ieee_quiet_nan)
    call ft_sample_next_token(nan_logits, 4, sp, rng, tok, st)
    if (st%code /= FT_ERR_FORMAT) error stop "FAIL: all-NaN logits must return FT_ERR_FORMAT"

    sp%top_p = 0.0_real32
    call ft_sample_next_token(logits, 6, sp, rng, tok, st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: top_p=0 must return FT_ERR_INVALID_ARG"
  end subroutine test_sampler_filters_and_security

  !> End-to-end seeded generation: identical seed produces bit-identical token sequence,
  !> works in both inverse-CDF and Gumbel-max modes, and runs cleanly under --par.
  subroutine test_seeded_end_to_end_reproducibility()
    character(len=*), parameter :: P_MOD = "ft_tmp_w11_llama.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng1, rng2
    type(ft_status_t) :: st
    integer(int32) :: prompt(3)
    integer(int32), allocatable :: g1(:), g2(:), g3(:)

    call ft_gen_synthetic_llama_f32_gguf(P_MOD, 2, 64, 8, 4, 128, 32, .true., .false., st)
    call ft_model_load(P_MOD, m, st); if (.not. ft_is_ok(st)) error stop "FAIL: load w11 model"
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st)
    call ft_workspace_init(ws, m%hp, st)

    prompt = [1_int32, 271_int32, 276_int32]
    sp = ft_sampler_default()
    sp%temperature = 0.8_real32
    sp%top_k = 20
    sp%top_p = 0.9_real32
    sp%min_p = 0.05_real32
    sp%repeat_penalty = 1.1_real32

    call ft_rng_seed(rng1, 2026_int64)
    call ft_kv_cache_reset(kv)
    call ft_generate_sampled_ref(m, kv, ws, prompt, 8, sp, rng1, g1, st, stop_on_eos=.false.)
    if (.not. ft_is_ok(st) .or. size(g1) /= 8) error stop "FAIL: sampled gen run 1"

    call ft_rng_seed(rng2, 2026_int64)
    call ft_kv_cache_reset(kv)
    call ft_generate_sampled_ref(m, kv, ws, prompt, 8, sp, rng2, g2, st, stop_on_eos=.false.)
    if (.not. ft_is_ok(st) .or. size(g2) /= 8) error stop "FAIL: sampled gen run 2"
    if (any(g1 /= g2)) error stop "FAIL: seeded sampled generation not reproducible"

    ! Gumbel-max mode with same seed also reproducible
    sp%use_gumbel = .true.
    call ft_rng_seed(rng1, 2026_int64)
    call ft_kv_cache_reset(kv)
    call ft_generate_sampled_ref(m, kv, ws, prompt, 8, sp, rng1, g2, st, stop_on_eos=.false., use_par=.true.)
    call ft_rng_seed(rng2, 2026_int64)
    call ft_kv_cache_reset(kv)
    call ft_generate_sampled_ref(m, kv, ws, prompt, 8, sp, rng2, g3, st, stop_on_eos=.false., use_par=.true.)
    if (any(g2 /= g3)) error stop "FAIL: seeded Gumbel-max generation not reproducible"
    call stop_in_thought(m, kv, ws, prompt)

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(P_MOD)
  end subroutine test_seeded_end_to_end_reproducibility

  !> A stop text that is written inside a thought must not end the reply, and
  !> passing over it must not change the tokens that follow.
  subroutine stop_in_thought(m, kv, ws, prompt)
    type(ft_model_t), intent(in) :: m
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    integer(int32), intent(in) :: prompt(:)
    character(len=40), parameter :: before(6) = [character(len=40) :: "", "<think>", "<tool_call>", &
      "<think><tool_call></tool_call>", "<think>a</think><tool_call></tool_call>", "plain"]
    type(ft_sampler_params_t) :: sp
    type(ft_status_t) :: st
    type(ft_gen_stats_t) :: stats
    type(ft_rng_t) :: rng
    integer(int32), allocatable :: whole(:), ids(:)
    character(len=:), allocatable :: piece
    integer :: i

    sp = ft_sampler_default()
    sp%temperature = 0.8_real32
    call ft_rng_seed(rng, 5_int64)
    call ft_kv_cache_reset(kv)
    call ft_generate_sampled_ref(m, kv, ws, prompt, 12, sp, rng, whole, st, stop_on_eos=.false.)
    if (.not. ft_is_ok(st) .or. size(whole) /= 12) error stop "FAIL: a run without a stop text"
    do i = 1, size(whole)
      call ft_tokenizer_token_bytes(m%tok, whole(i), piece, st)
      if (len_trim(piece) > 0) exit
    end do
    if (i > 6) error stop "FAIL: no early token with text"
    do i = 1, size(before)
      call ft_rng_seed(rng, 5_int64)
      call ft_kv_cache_reset(kv)
      if (before(i) == "plain") then
        call ft_generate_sampled_ref(m, kv, ws, prompt, 12, sp, rng, ids, st, stop_on_eos=.false., &
                                     stop_str=trim(piece), gen_stats=stats)
      else
        call ft_generate_sampled_ref(m, kv, ws, prompt, 12, sp, rng, ids, st, stop_on_eos=.false., &
                                     stop_str=trim(piece), gen_stats=stats, call_after=trim(before(i)))
      end if
      if (.not. ft_is_ok(st)) error stop "FAIL: a run with a stop text"
      if (stats%stopped_by_seq .neqv. (i >= 5)) error stop "FAIL: a stop text inside or outside a thought"
      if (.not. stats%stopped_by_seq .and. size(ids) /= 12) error stop "FAIL: a passed stop text cut the reply"
      if (any(ids /= whole(:size(ids)))) error stop "FAIL: a passed stop text changed the reply"
    end do
  end subroutine stop_in_thought

end program test_rng_sampler
