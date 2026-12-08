!> Offline tests for Phase B capabilities (100% standard Fortran 2018):
!>   1. KV-cache binary snapshot save/load (F32 & F16), SHA-256 mismatch rejection,
!>      and bit-identical incremental resume (start_pos0 > 0) vs full prefill.
!>   2. Live token streaming callback (on_token), early cancel, stop_str, and
!>      ft_gen_stats_t telemetry.
!>   3. Presence & frequency penalties in K14 sampler + FT_CHAT_AUTO detection.
!>   4. Sliding Window Attention (win_start) and RoPE linear scaling (freq_scale).
!>   5. Multi-shard split-GGUF loading (-00001-of-00002.gguf) bit-identical to single-file.
program test_phase_b
  use fortransformer, only: int32, int64, real32, &
                            ft_status_t, ft_is_ok, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            FT_KV_F32, FT_KV_F16, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free, &
                            ft_kv_cache_save, ft_kv_cache_load, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_prefill_ref, ft_generate_greedy_ref, ft_generate_sampled_ref, &
                            ft_gen_stats_t, ft_rng_t, ft_rng_seed, &
                            ft_sampler_params_t, ft_sampler_default, ft_sample_next_token, &
                            FT_CHAT_CHATML, ft_chat_detect_template, &
                            ft_sha256_file
  use ft_kernels_ref, only: ft_rope_table_ref, ft_attention_gqa_f32_ref
  use ft_kernels_par, only: ft_attention_gqa_f32_dc
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_qwen2_gguf, &
                            ft_gen_synthetic_llama_split_f32_gguf
  implicit none

  integer :: cb_count = 0
  integer :: cb_limit = 1000
  character(len=256) :: cb_text = ""
  integer :: cb_len = 0

  call test_kv_snapshot_and_incremental_resume()
  call test_streaming_callback_cancel_and_stats()
  call test_presence_frequency_penalties_and_autochat()
  call test_swa_and_rope_scaling()
  call test_smollm3_and_olmo2_layer_flags()
  call test_split_gguf_model_load()

  print '(a)', "test_phase_b: all Phase B streaming, KV snapshot, penalty, SWA, split-GGUF, and arch checks passed"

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

  subroutine test_cb(token_id, piece, cancel)
    integer(int32), intent(in) :: token_id
    character(len=*), intent(in) :: piece
    logical, intent(inout) :: cancel
    integer :: n

    if (token_id >= 0_int32) cb_count = cb_count + 1
    n = len(piece)
    if (n > 0 .and. cb_len + n <= len(cb_text)) then
      cb_text(cb_len + 1:cb_len + n) = piece
      cb_len = cb_len + n
    end if
    if (cb_count >= cb_limit) cancel = .true.
  end subroutine test_cb

  subroutine test_kv_snapshot_and_incremental_resume()
    character(len=*), parameter :: M_PATH = "ft_tmp_pb_llama.gguf"
    character(len=*), parameter :: KV_F32 = "ft_tmp_pb_f32.ftkv"
    character(len=*), parameter :: KV_F16 = "ft_tmp_pb_f16.ftkv"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    character(len=64) :: sha, bad_sha
    integer(int32) :: full_prompt(6), prefix(4), suffix(2)
    integer(int32), allocatable :: loaded_ids(:), gen_full(:), gen_resumed(:)
    integer :: i

    call ft_gen_synthetic_llama_f32_gguf(M_PATH, 2, 64, 8, 4, 128, 32, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen synthetic llama for KV test"
    call ft_sha256_file(M_PATH, sha, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: sha256 model"
    call ft_model_load(M_PATH, m, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load model"

    call ft_kv_cache_init(kv1, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st, FT_KV_F32)
    call ft_kv_cache_init(kv2, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st, FT_KV_F32)
    call ft_workspace_init(ws, m%hp, st)

    full_prompt = [1_int32, 10_int32, 20_int32, 30_int32, 40_int32, 50_int32]
    prefix = full_prompt(1:4)
    suffix = full_prompt(5:6)

    ! Baseline: full 6-token prefill + 4 greedy tokens
    call ft_generate_greedy_ref(m, kv1, ws, full_prompt, 4, gen_full, st, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: baseline greedy"

    ! Save 4-token prefix KV snapshot, reload into fresh kv2, resume from start_pos0=4
    call ft_kv_cache_reset(kv1)
    call ft_prefill_ref(m, kv1, ws, prefix, st, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: prefix prefill"
    call ft_kv_cache_save(KV_F32, kv1, sha, prefix, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: kv save F32"

    ! Bad SHA-256 must fail cleanly
    bad_sha = repeat("f", 64)
    call ft_kv_cache_load(KV_F32, kv2, bad_sha, loaded_ids, st)
    if (ft_is_ok(st)) error stop "FAIL: kv load accepted mismatched SHA-256"

    ! Valid load + incremental resume must match baseline bit-for-bit
    call ft_kv_cache_load(KV_F32, kv2, sha, loaded_ids, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: kv load F32"
    if (size(loaded_ids) /= 4 .or. any(loaded_ids /= prefix)) error stop "FAIL: loaded_ids mismatch"
    if (kv2%n_used /= 4) error stop "FAIL: loaded kv n_used /= 4"

    call ft_generate_greedy_ref(m, kv2, ws, suffix, 4, gen_resumed, st, use_par=.true., start_pos0=4)
    if (.not. ft_is_ok(st)) error stop "FAIL: resumed greedy"
    if (size(gen_resumed) /= size(gen_full)) error stop "FAIL: resumed length mismatch"
    do i = 1, size(gen_full)
      if (gen_resumed(i) /= gen_full(i)) error stop "FAIL: resumed token mismatch vs full prefill"
    end do

    ! F16 KV snapshot round-trip
    call ft_kv_cache_free(kv1); call ft_kv_cache_free(kv2)
    call ft_kv_cache_init(kv1, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st, FT_KV_F16)
    call ft_kv_cache_init(kv2, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st, FT_KV_F16)
    call ft_prefill_ref(m, kv1, ws, prefix, st, use_par=.true.)
    call ft_kv_cache_save(KV_F16, kv1, sha, prefix, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: kv save F16"
    call ft_kv_cache_load(KV_F16, kv2, sha, loaded_ids, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: kv load F16"
    if (any(kv1%k_f16(:, :, 1:4, :) /= kv2%k_f16(:, :, 1:4, :))) error stop "FAIL: F16 KV snapshot mismatch"

    call ft_workspace_free(ws); call ft_kv_cache_free(kv1); call ft_kv_cache_free(kv2)
    call ft_model_free(m)
    call remove_if_exists(M_PATH); call remove_if_exists(KV_F32); call remove_if_exists(KV_F16)
  end subroutine test_kv_snapshot_and_incremental_resume

  subroutine test_streaming_callback_cancel_and_stats()
    character(len=*), parameter :: M_PATH = "ft_tmp_pb_stream.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_gen_stats_t) :: gstats
    type(ft_status_t) :: st
    integer(int32) :: prompt(3)
    integer(int32), allocatable :: gen_ids(:)

    call ft_gen_synthetic_llama_f32_gguf(M_PATH, 1, 64, 4, 4, 128, 32, .true., .false., st)
    call ft_model_load(M_PATH, m, st)
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st)
    call ft_workspace_init(ws, m%hp, st)
    prompt = [1_int32, 10_int32, 20_int32]
    sp = ft_sampler_default()
    call ft_rng_seed(rng, 7_int64)

    cb_count = 0; cb_limit = 3; cb_len = 0; cb_text = ""
    call ft_generate_sampled_ref(m, kv, ws, prompt, 10, sp, rng, gen_ids, st, &
                                 stop_on_eos=.false., on_token=test_cb, gen_stats=gstats)
    if (.not. ft_is_ok(st)) error stop "FAIL: streaming generate"
    if (.not. gstats%stopped_by_cb) error stop "FAIL: callback did not cancel generation"
    if (size(gen_ids) /= 3) error stop "FAIL: early cancel produced wrong token count"
    if (gstats%n_prompt /= 3 .or. gstats%n_generated /= 3) error stop "FAIL: gen_stats counts mismatch"

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(M_PATH)
  end subroutine test_streaming_callback_cancel_and_stats

  subroutine test_presence_frequency_penalties_and_autochat()
    character(len=*), parameter :: Q_PATH = "ft_tmp_pb_qwen2.gguf"
    type(ft_model_t) :: m
    type(ft_status_t) :: st
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    real(real32) :: logits(4)
    integer(int32) :: recent(3), pick

    ! Presence + frequency penalty must demote repeated token 0 below token 1
    logits = [5.0_real32, 4.0_real32, 1.0_real32, 0.0_real32]
    recent = [0_int32, 0_int32, 0_int32]
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    sp%presence_penalty = 0.5_real32
    sp%frequency_penalty = 0.5_real32 ! total penalty on token 0 = 0.5 + 3*0.5 = 2.0 -> 3.0 < 4.0
    call ft_rng_seed(rng, 1_int64)
    call ft_sample_next_token(logits, 4, sp, rng, pick, st, recent_ids=recent, n_recent=3)
    if (.not. ft_is_ok(st) .or. pick /= 1_int32) error stop "FAIL: presence/frequency penalty did not demote repeated token"

    ! Auto-detect ChatML template on synthetic Qwen2 GGUF
    call ft_gen_synthetic_qwen2_gguf(Q_PATH, 1, 64, 4, 2, 128, 16, .true., st)
    call ft_model_load(Q_PATH, m, st)
    if (ft_chat_detect_template(m%tok) /= FT_CHAT_CHATML) then
      error stop "FAIL: FT_CHAT_AUTO did not detect ChatML on Qwen2"
    end if
    call ft_model_free(m)
    call remove_if_exists(Q_PATH)
  end subroutine test_presence_frequency_penalties_and_autochat

  subroutine test_swa_and_rope_scaling()
    real(real32) :: cs1(4), sn1(4), cs2(4), sn2(4)
    real(real32) :: q(16), k_lay(8, 2, 8), v_lay(8, 2, 8), o_ref(16), o_dc(16), o_full(16)
    real(real32) :: sc1(8), pr1(8), sc2(8, 2), pr2(8, 2)
    integer :: i, h, t

    ! RoPE linear scaling: pos=8 with scale=0.5 must match pos=4 with scale=1.0 bit-for-bit
    call ft_rope_table_ref(cs1, sn1, 4, 8, 10000.0_real32, 1.0_real32)
    call ft_rope_table_ref(cs2, sn2, 8, 8, 10000.0_real32, 0.5_real32)
    if (any(transfer(cs1, 0_int32, 4) /= transfer(cs2, 0_int32, 4))) error stop "FAIL: RoPE scaling cos mismatch"
    if (any(transfer(sn1, 0_int32, 4) /= transfer(sn2, 0_int32, 4))) error stop "FAIL: RoPE scaling sin mismatch"

    ! SWA win_start=5: ref and dc must be bit-identical and differ from full window win_start=1
    do i = 1, 16
      q(i) = sin(real(i * 3, real32))
    end do
    do t = 1, 8
      do h = 1, 2
        do i = 1, 8
          k_lay(i, h, t) = cos(real(i + h * 7 + t * 11, real32))
          v_lay(i, h, t) = sin(real(i * 5 + h * 3 + t * 13, real32))
        end do
      end do
    end do
    call ft_attention_gqa_f32_ref(o_full, q, k_lay, v_lay, 8, 2, 2, 8, sc1, pr1, 1)
    call ft_attention_gqa_f32_ref(o_ref,  q, k_lay, v_lay, 8, 2, 2, 8, sc1, pr1, 5)
    call ft_attention_gqa_f32_dc(o_dc,    q, k_lay, v_lay, 8, 2, 2, 8, sc2, pr2, 5)
    if (any(transfer(o_ref, 0_int32, 16) /= transfer(o_dc, 0_int32, 16))) error stop "FAIL: SWA dc != ref"
    if (maxval(abs(o_full - o_ref)) < 1.0e-4_real32) error stop "FAIL: SWA window had no effect"
  end subroutine test_swa_and_rope_scaling

  subroutine test_smollm3_and_olmo2_layer_flags()
    character(len=*), parameter :: M_PATH = "ft_tmp_pb_arch.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    integer(int32) :: prompt(4)
    real(real32), allocatable :: l_seq(:), l_par(:)

    ! Exercise NoPE layer toggle + post-norm + SWA paths in both sequential and batched prefill
    call ft_gen_synthetic_llama_f32_gguf(M_PATH, 2, 64, 4, 2, 128, 16, .true., .false., st)
    call ft_model_load(M_PATH, m, st)
    m%layers(2)%use_rope = .false.
    m%layers(1)%swa_window = 2
    allocate (m%layers(1)%attn_post_norm(64), m%layers(1)%ffn_post_norm(64))
    m%layers(1)%attn_post_norm = 1.0_real32
    m%layers(1)%ffn_post_norm  = 1.0_real32

    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st)
    call ft_workspace_init(ws, m%hp, st)
    prompt = [1_int32, 5_int32, 9_int32, 12_int32]

    call ft_prefill_ref(m, kv, ws, prompt, st, use_opt=.true., use_par=.false.)
    if (.not. ft_is_ok(st)) error stop "FAIL: opt prefill with NoPE/SWA/post-norm"
    allocate (l_seq(m%hp%n_vocab))
    l_seq = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(m, kv, ws, prompt, st, use_opt=.false., use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: par prefill with NoPE/SWA/post-norm"
    allocate (l_par(m%hp%n_vocab))
    l_par = ws%logits
    if (any(transfer(l_seq, 0_int32, size(l_seq)) /= transfer(l_par, 0_int32, size(l_par)))) then
      error stop "FAIL: NoPE/SWA/post-norm par != opt"
    end if

    deallocate (l_seq, l_par)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(M_PATH)
  end subroutine test_smollm3_and_olmo2_layer_flags

  subroutine test_split_gguf_model_load()
    character(len=*), parameter :: SINGLE_PATH = "ft_tmp_pb_single.gguf"
    character(len=*), parameter :: SPLIT_PFX   = "ft_tmp_pb_split"
    character(len=*), parameter :: S1_PATH     = SPLIT_PFX // "-00001-of-00002.gguf"
    character(len=*), parameter :: S2_PATH     = SPLIT_PFX // "-00002-of-00002.gguf"
    type(ft_model_t) :: m1, m2
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws1, ws2
    type(ft_status_t) :: st
    integer(int32) :: prompt(4)

    call ft_gen_synthetic_llama_f32_gguf(SINGLE_PATH, 2, 64, 4, 2, 128, 16, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen single llama for split test"
    call ft_gen_synthetic_llama_split_f32_gguf(SPLIT_PFX, 2, 64, 4, 2, 128, 16, .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen split llama pair"

    call ft_model_load(SINGLE_PATH, m1, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load single llama"
    call ft_model_load(S1_PATH, m2, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load 2-shard split llama"
    if (m1%hp%n_shards /= 1 .or. m2%hp%n_shards /= 2) error stop "FAIL: n_shards mismatch"

    call ft_kv_cache_init(kv1, m1%hp%n_layers, m1%hp%n_kv_heads, m1%hp%d_head, m1%hp%n_ctx, st)
    call ft_kv_cache_init(kv2, m2%hp%n_layers, m2%hp%n_kv_heads, m2%hp%d_head, m2%hp%n_ctx, st)
    call ft_workspace_init(ws1, m1%hp, st)
    call ft_workspace_init(ws2, m2%hp, st)

    prompt = [1_int32, 12_int32, 34_int32, 56_int32]
    call ft_prefill_ref(m1, kv1, ws1, prompt, st, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: single model prefill"
    call ft_prefill_ref(m2, kv2, ws2, prompt, st, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: split model prefill"

    if (any(transfer(ws1%logits, 0_int32, size(ws1%logits)) /= &
            transfer(ws2%logits, 0_int32, size(ws2%logits)))) then
      error stop "FAIL: split-GGUF logits != single-GGUF logits"
    end if

    call ft_workspace_free(ws1); call ft_workspace_free(ws2)
    call ft_kv_cache_free(kv1); call ft_kv_cache_free(kv2)
    call ft_model_free(m1); call ft_model_free(m2)
    call remove_if_exists(SINGLE_PATH); call remove_if_exists(S1_PATH); call remove_if_exists(S2_PATH)
  end subroutine test_split_gguf_model_load

end program test_phase_b
