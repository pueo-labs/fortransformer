!> Offline verification for bounded in-memory KV prefix reuse across agent steps,
!> team roles, and MCP calls (Issue #157).
program test_kv_pool
  use fortransformer
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf, ft_gen_synthetic_qwen35_gguf
  implicit none

  character(len=*), parameter :: gguf = "test_kv_pool.tmp.gguf"
  character(len=*), parameter :: lin_gguf = "test_kv_pool_lin.tmp.gguf"
  type(ft_status_t) :: st
  integer :: failed = 0

  call wipe(gguf)
  call wipe(lin_gguf)
  call ft_gen_synthetic_qwen2_gguf(gguf, 1, 16, 2, 1, 32, 4096, .true., st)
  call check(ft_is_ok(st), "generate qwen2 fixture")
  call ft_gen_synthetic_qwen35_gguf(lin_gguf, 2, 2, 8, 128, st)
  call check(ft_is_ok(st), "generate linear-attention fixture")

  call test_exact_logit_equivalence_all_paths()
  call test_stable_prefix_memory_and_compaction()
  call test_team_multi_round_prefix_reuse()
  call test_mcp_repeated_calls_reuse()
  call test_negative_controls_and_eviction()
  call test_q8_kv_pool_roundtrip()
  call test_linear_attention_safety()

  call wipe(gguf)
  call wipe(lin_gguf)
  if (failed > 0) error stop 1
  print '(a)', "kv prefix pool checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe(name)
    character(len=*), intent(in) :: name
    integer :: u, ios
    open (newunit=u, file=name, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  subroutine logits_digest(logits, n_vocab, hex_out)
    real(real32), contiguous, intent(in) :: logits(:)
    integer, intent(in) :: n_vocab
    character(len=64), intent(out) :: hex_out
    integer(int8), allocatable :: bytes(:)
    integer(int32) :: word, part
    integer :: i, j

    allocate (bytes(4 * n_vocab))
    do i = 1, n_vocab
      word = transfer(logits(i), word)
      do j = 0, 3
        part = ibits(word, 8 * j, 8)
        if (part > 127_int32) part = part - 256_int32
        bytes(4 * i - 3 + j) = int(part, int8)
      end do
    end do
    call ft_sha256_bytes(bytes, hex_out)
    deallocate (bytes)
  end subroutine logits_digest

  !> Pooled prefix restore must match cold recomputation bit-for-bit across ref/opt/par and F32/F16.
  subroutine test_exact_logit_equivalence_all_paths()
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_kv_pool_t) :: pool
    type(ft_workspace_t) :: ws
    integer(int32) :: p_a(40), p_b(40)
    integer(int32), allocatable :: delta(:)
    character(len=64) :: sid, sha_cold, sha_warm
    integer :: kv_i, p_i, i, matched, stored
    logical :: do_opt, do_par

    allocate (model)
    call ft_model_load(gguf, model, st)
    call check(ft_is_ok(st), "load model for equivalence")
    do i = 1, 40
      p_a(i) = int(1 + mod(i * 7, 120), int32)
      p_b(i) = p_a(i)
    end do
    ! Diverge after token 32 (blocks 1 and 2 of 16 tokens match; tail differs).
    do i = 33, 40
      p_b(i) = int(1 + mod(i * 13 + 5, 120), int32)
    end do

    do kv_i = FT_KV_F32, FT_KV_F16
      call ft_kv_pool_state_key("model-a", "none", 1.0_real32, 0, kv_i, sid)
      do p_i = 0, 2
        do_opt = (p_i == 1)
        do_par = (p_i == 2)
        call ft_model_cache_init(model, kv, 128, st, kv_i)
        call ft_workspace_init(ws, model%hp, st, 128)
        call ft_kv_pool_init(pool, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                             kv_i, 16, 8, st)
        call check(ft_is_ok(st) .and. ft_kv_pool_bytes(pool) > 0_int64, "init kv pool")

        ! Warm pool with prompt A.
        call ft_kv_cache_reset(kv)
        call ft_prefill_ref(model, kv, ws, p_a, st, use_opt=do_opt, use_par=do_par, deterministic=.true.)
        call check(ft_is_ok(st), "prefill prompt A")
        call ft_kv_pool_store(pool, kv, p_a, sid, stored, st)
        call check(ft_is_ok(st) .and. stored == 32, "stored 2 full 16-token blocks")

        ! Cold baseline for prompt B.
        call ft_kv_cache_reset(kv)
        call ft_prefill_ref(model, kv, ws, p_b, st, use_opt=do_opt, use_par=do_par, deterministic=.true.)
        call logits_digest(ws%logits, model%hp%n_vocab, sha_cold)

        ! Pooled restore + suffix prefill for prompt B.
        call ft_kv_cache_reset(kv)
        call ft_kv_pool_restore(pool, kv, p_b, sid, matched, st)
        call check(ft_is_ok(st) .and. matched == 32, "restored 32 shared tokens for prompt B")
        allocate (delta(size(p_b) - matched))
        delta = p_b(matched + 1:)
        call ft_prefill_ref(model, kv, ws, delta, st, use_opt=do_opt, use_par=do_par, &
                            deterministic=.true., start_pos0=matched)
        deallocate (delta)
        call logits_digest(ws%logits, model%hp%n_vocab, sha_warm)
        call check(sha_cold == sha_warm, "pooled prefix logits match cold bit-for-bit")
        call check(pool%stats%hits == 1_int64 .and. pool%stats%tokens_reused == 32_int64, &
                   "pool hit and reused token counters updated")

        call ft_kv_pool_free(pool)
        call ft_kv_cache_free(kv)
        call ft_workspace_free(ws)
      end do
    end do
    call ft_model_free(model)
    deallocate (model)
  end subroutine test_exact_logit_equivalence_all_paths

  !> Stable prefix layout preserves system+history tokens across memory_store and compaction.
  subroutine test_stable_prefix_memory_and_compaction()
    type(ft_model_t), allocatable :: model
    type(ft_context_t) :: ctx_old, ctx_stable
    integer(int32), allocatable :: ids1(:), ids2(:), ids3(:), ids4(:)
    logical :: ok_mem, compacted
    integer :: shared_old, shared_stable, shared_comp, i
    character(len=:), allocatable :: long_sys

    allocate (model)
    call ft_model_load(gguf, model, st)
    long_sys = "System prompt with fixed tool definitions and rules: " // repeat("A", 120)

    call ft_context_init(ctx_old, long_sys, stable_prefix=.false.)
    call ft_context_add_msg(ctx_old, "user", "First question about Fortran.")
    call ft_context_add_msg(ctx_old, "assistant", "Calling memory_store now.")
    call ft_context_render_tokens(ctx_old, model%tok, FT_CHAT_CHATML, .true., 1024, 32, ids1, compacted, st)
    call ft_context_set_memory(ctx_old, "k1", "v1", ok_mem)
    call ft_context_add_msg(ctx_old, "user", "Next turn after memory store.")
    call ft_context_render_tokens(ctx_old, model%tok, FT_CHAT_CHATML, .true., 1024, 32, ids2, compacted, st)
    shared_old = common_prefix(ids1, ids2)

    call ft_context_init(ctx_stable, long_sys, stable_prefix=.true.)
    call ft_context_add_msg(ctx_stable, "user", "First question about Fortran.")
    call ft_context_add_msg(ctx_stable, "assistant", "Calling memory_store now.")
    call ft_context_render_tokens(ctx_stable, model%tok, FT_CHAT_CHATML, .true., 1024, 32, ids3, compacted, st)
    call ft_context_set_memory(ctx_stable, "k1", "v1", ok_mem)
    call ft_context_add_msg(ctx_stable, "user", "Next turn after memory store.")
    call ft_context_render_tokens(ctx_stable, model%tok, FT_CHAT_CHATML, .true., 1024, 32, ids4, compacted, st)
    shared_stable = common_prefix(ids3, ids4)

    call check(shared_stable > shared_old + 40, &
               "stable_prefix preserves prior turns across memory_store instead of rewriting system message")
    deallocate (ids1, ids2, ids3, ids4)

    ! Force compaction on stable_prefix context and verify the system prompt prefix stays intact.
    do i = 1, 6
      call ft_context_add_msg(ctx_stable, "user", "Turn payload " // repeat("B", 40))
      call ft_context_add_msg(ctx_stable, "assistant", "Reply payload " // repeat("C", 40))
    end do
    call ft_context_render_tokens(ctx_stable, model%tok, FT_CHAT_CHATML, .true., 2048, 32, ids1, compacted, st)
    call ft_context_render_tokens(ctx_stable, model%tok, FT_CHAT_CHATML, .true., 420, 32, ids2, compacted, st)
    call check(compacted, "forced compaction triggered")
    shared_comp = common_prefix(ids1, ids2)
    call check(shared_comp >= 160, "stable_prefix retains fixed system prompt prefix across compaction")
    deallocate (ids1, ids2)
    call ft_model_free(model)
    deallocate (model)
  end subroutine test_stable_prefix_memory_and_compaction

  !> Two-round ft_team_run with shared kv_pool reuses round 1 executor/verifier prefixes bit-for-bit.
  subroutine test_team_multi_round_prefix_reuse()
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_kv_pool_t) :: pool
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_team_result_t) :: tres_cold, tres_pool
    character(len=64) :: sid

    allocate (model)
    call ft_model_load(gguf, model, st)
    call ft_model_cache_init(model, kv, 2048, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 2048)
    call ft_kv_pool_init(pool, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                         FT_KV_F32, 32, 64, st)
    call ft_kv_pool_state_key("team-model", "none", 1.0_real32, 0, FT_KV_F32, sid)

    sp = ft_sampler_default()
    sp%temperature = 0.0_real32

    call ft_rng_seed(rng, 19_int64)
    call ft_team_run(model, kv, ws, "Check the prefix reuse invariant.", 2, 2, 4, sp, rng, &
                     tres_cold, st, chat_fmt=FT_CHAT_CHATML, no_think=.true., &
                     use_opt=.false., use_par=.false., deterministic=.true.)
    call check(ft_is_ok(st) .and. tres_cold%n_rounds == 2, "cold 2-round team run succeeded")

    call ft_rng_seed(rng, 19_int64)
    call ft_team_run(model, kv, ws, "Check the prefix reuse invariant.", 2, 2, 4, sp, rng, &
                     tres_pool, st, chat_fmt=FT_CHAT_CHATML, no_think=.true., &
                     use_opt=.false., use_par=.false., deterministic=.true., &
                     kv_pool=pool, pool_state_id=sid)
    call check(ft_is_ok(st) .and. tres_pool%n_rounds == 2, "pooled 2-round team run succeeded")
    call check(pool%stats%hits >= 2_int64 .and. pool%stats%tokens_reused > 0_int64, &
               "team round 2 executor and verifier reused cached prefixes")
    call check(tres_pool%final_answer == tres_cold%final_answer .and. &
               tres_pool%total_generated == tres_cold%total_generated, &
               "pooled team run matches cold team run identically")

    call ft_kv_pool_free(pool)
    call ft_kv_cache_free(kv)
    call ft_workspace_free(ws)
    call ft_model_free(model)
    deallocate (model)
  end subroutine test_team_multi_round_prefix_reuse

  !> Repeated MCP generate and eval_probs calls reuse shared leading prompt blocks identically.
  subroutine test_mcp_repeated_calls_reuse()
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_kv_pool_t) :: pool
    type(ft_workspace_t) :: ws
    type(ft_mcp_server_t) :: srv
    character(len=:), allocatable :: pfx, req1, req2, req3, rep_cold, rep_pool, ep_cold, ep_pool
    character(len=64) :: sid
    logical :: has_rep

    allocate (model)
    call ft_model_load(gguf, model, st)
    call ft_model_cache_init(model, kv, 512, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 512)
    call ft_kv_pool_init(pool, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                         FT_KV_F32, 16, 32, st)
    call ft_kv_pool_state_key("mcp-model", "none", 1.0_real32, 0, FT_KV_F32, sid)

    srv%has_model = .true.
    srv%use_opt = .false.
    srv%use_par = .false.
    srv%max_tokens = 4

    pfx = "Shared MCP tool schema and workspace instructions: " // repeat("X", 64) // " Task: "
    req1 = '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"generate","arguments":{"prompt":"' // &
           pfx // 'alpha"}}}'
    req2 = '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"generate","arguments":{"prompt":"' // &
           pfx // 'beta"}}}'
    req3 = '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"eval_probs","arguments":{"prompt":"' // &
           pfx // 'gamma"}}}'

    ! Cold references for req2 and req3.
    call ft_mcp_handle_line(srv, req2, rep_cold, has_rep, model, kv, ws)
    call ft_mcp_handle_line(srv, req3, ep_cold, has_rep, model, kv, ws)

    ! Pooled sequence: req1 misses & populates, req2 & req3 hit!
    call ft_mcp_handle_line(srv, req1, rep_pool, has_rep, model, kv, ws, kv_pool=pool, pool_state_id=sid)
    call check(has_rep .and. pool%stats%misses == 1_int64 .and. pool%stats%tokens_stored >= 96_int64, &
               "MCP call 1 missed and stored shared blocks")
    call ft_mcp_handle_line(srv, req2, rep_pool, has_rep, model, kv, ws, kv_pool=pool, pool_state_id=sid)
    call check(rep_pool == rep_cold .and. pool%stats%hits == 1_int64 .and. pool%stats%tokens_reused >= 96_int64, &
               "MCP generate call 2 hit shared prefix and matched cold byte-for-byte")
    call ft_mcp_handle_line(srv, req3, ep_pool, has_rep, model, kv, ws, kv_pool=pool, pool_state_id=sid)
    call check(ep_pool == ep_cold .and. pool%stats%hits == 2_int64, &
               "MCP eval_probs call 3 hit shared prefix and matched cold byte-for-byte")

    call ft_kv_pool_free(pool)
    call ft_kv_cache_free(kv)
    call ft_workspace_free(ws)
    call ft_model_free(model)
    deallocate (model)
  end subroutine test_mcp_repeated_calls_reuse

  !> Planted negative controls: divergence, collision token guard, tenant isolation, LRU eviction, invalidation, reset.
  subroutine test_negative_controls_and_eviction()
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_kv_pool_t) :: pool
    type(ft_workspace_t) :: ws
    integer(int32) :: p1(20), p2(20), p3(20)
    character(len=64) :: sid_a, sid_b, sid_lora, sid_yarn
    integer :: i, matched, stored

    allocate (model)
    call ft_model_load(gguf, model, st)
    call ft_model_cache_init(model, kv, 128, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 128)
    call ft_kv_pool_init(pool, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                         FT_KV_F32, 8, 2, st)

    call ft_kv_pool_state_key("m1", "none", 1.0_real32, 0, FT_KV_F32, sid_a, tenant_salt="tenant-a")
    call ft_kv_pool_state_key("m1", "none", 1.0_real32, 0, FT_KV_F32, sid_b, tenant_salt="tenant-b")
    call ft_kv_pool_state_key("m1", "lora-1", 1.0_real32, 0, FT_KV_F32, sid_lora, tenant_salt="tenant-a")
    call ft_kv_pool_state_key("m1", "none", 2.0_real32, 4096, FT_KV_F32, sid_yarn, tenant_salt="tenant-a")
    call check(sid_a /= sid_b .and. sid_a /= sid_lora .and. sid_a /= sid_yarn, &
               "state keys separate tenants, LoRA adapters, and YaRN settings")

    do i = 1, 20
      p1(i) = int(10 + i, int32)
      p2(i) = int(40 + i, int32)
      p3(i) = int(70 + i, int32)
    end do

    ! Store 2 blocks for tenant A (fills 2-block pool).
    call ft_prefill_ref(model, kv, ws, p1, st, deterministic=.true.)
    call ft_kv_pool_store(pool, kv, p1, sid_a, stored, st)
    call check(stored == 16 .and. pool%stats%blocks_used == 2, "filled 2-block pool")

    ! Tenant B MUST NOT reuse tenant A's blocks even for identical token IDs.
    call ft_kv_pool_restore(pool, kv, p1, sid_b, matched, st)
    call check(matched == 0, "tenant isolation blocks cross-tenant reuse")

    ! Planted hash-collision guard: mutate stored token while leaving chain_hash unchanged.
    pool%tokens(1, 1) = pool%tokens(1, 1) + 1_int32
    call ft_kv_pool_restore(pool, kv, p1, sid_a, matched, st)
    call check(matched == 0, "exact token check rejects corrupted/colliding block")
    pool%tokens(1, 1) = pool%tokens(1, 1) - 1_int32
    call ft_kv_pool_restore(pool, kv, p1, sid_a, matched, st)
    call check(matched == 16, "restoring exact token recovers full 16-token hit")

    ! LRU eviction: storing p2 (1 block) evicts oldest block, keeping blocks_used == 2.
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, p2(1:10), st, deterministic=.true.)
    call ft_kv_pool_store(pool, kv, p2(1:10), sid_b, stored, st)
    call check(stored == 8 .and. pool%stats%evictions == 1_int64 .and. pool%stats%blocks_used == 2, &
               "bounded pool evicts LRU slot on capacity")

    ! Targeted invalidation of tenant A keeps tenant B intact.
    call ft_kv_pool_invalidate_state(pool, sid_a)
    call ft_kv_pool_restore(pool, kv, p2(1:10), sid_b, matched, st)
    call check(matched == 8, "state invalidation preserves other tenant blocks")
    call ft_kv_pool_restore(pool, kv, p1, sid_a, matched, st)
    call check(matched == 0, "invalidated tenant A blocks are gone")

    ! Reset clears everything and increments resets counter.
    call ft_kv_pool_reset(pool)
    call check(pool%stats%blocks_used == 0 .and. pool%stats%resets == 1_int64, "reset clears pool")
    call ft_kv_pool_restore(pool, kv, p2(1:10), sid_b, matched, st)
    call check(matched == 0, "no hits after pool reset")

    ! Storing p3 after reset works cleanly.
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, p3(1:10), st, deterministic=.true.)
    call ft_kv_pool_store(pool, kv, p3(1:10), sid_a, stored, st)
    call check(stored == 8 .and. pool%stats%blocks_used == 1, "pool usable after reset")

    call ft_kv_pool_free(pool)
    call ft_kv_cache_free(kv)
    call ft_workspace_free(ws)
    call ft_model_free(model)
    deallocate (model)
  end subroutine test_negative_controls_and_eviction

  !> Q8_0 KV caches store and restore quantized payloads and scales bit-for-bit.
  subroutine test_q8_kv_pool_roundtrip()
    type(ft_kv_cache_t) :: kv_src, kv_dst
    type(ft_kv_pool_t) :: pool
    integer(int32) :: p(12)
    character(len=64) :: sid
    integer :: i, stored, matched

    call ft_kv_cache_init(kv_src, 1, 2, 32, 32, st, FT_KV_Q8_0)
    call check(ft_is_ok(st), "init q8 source cache")
    call ft_kv_cache_init(kv_dst, 1, 2, 32, 32, st, FT_KV_Q8_0)
    call check(ft_is_ok(st), "init q8 dest cache")
    call ft_kv_pool_init(pool, 1, 2, 32, FT_KV_Q8_0, 8, 4, st)
    call check(ft_is_ok(st) .and. ft_kv_pool_bytes(pool) > 0_int64, "init q8 kv pool")
    call ft_kv_pool_state_key("q8-model", "none", 1.0_real32, 0, FT_KV_Q8_0, sid)

    do i = 1, 12
      p(i) = int(10 + i, int32)
    end do
    kv_src%k_q8(:, :, 1:12, 1) = int(3, int8)
    kv_src%v_q8(:, :, 1:12, 1) = int(-5, int8)
    kv_src%k_q8_sc(:, :, 1:12, 1) = int(15360, int16)
    kv_src%v_q8_sc(:, :, 1:12, 1) = int(16384, int16)
    kv_src%n_used = 12

    call ft_kv_pool_store(pool, kv_src, p, sid, stored, st)
    call check(ft_is_ok(st) .and. stored == 8, "q8 pool stored 1 full block")
    call ft_kv_pool_restore(pool, kv_dst, p, sid, matched, st)
    call check(ft_is_ok(st) .and. matched == 8 .and. kv_dst%n_used == 8, "q8 pool restored 8 tokens")
    call check(all(kv_dst%k_q8(:, :, 1:8, 1) == kv_src%k_q8(:, :, 1:8, 1)) .and. &
               all(kv_dst%v_q8(:, :, 1:8, 1) == kv_src%v_q8(:, :, 1:8, 1)) .and. &
               all(kv_dst%k_q8_sc(:, :, 1:8, 1) == kv_src%k_q8_sc(:, :, 1:8, 1)) .and. &
               all(kv_dst%v_q8_sc(:, :, 1:8, 1) == kv_src%v_q8_sc(:, :, 1:8, 1)), &
               "q8 pool payload and scales match bit-for-bit")

    call ft_kv_pool_free(pool)
    call ft_kv_cache_free(kv_src)
    call ft_kv_cache_free(kv_dst)
  end subroutine test_q8_kv_pool_roundtrip

  !> Linear-attention / recurrent caches must bypass block pooling safely with 0 matches.
  subroutine test_linear_attention_safety()
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_kv_pool_t) :: pool
    integer(int32) :: p(12)
    character(len=64) :: sid
    integer :: i, matched, stored

    allocate (model)
    call ft_model_load(lin_gguf, model, st)
    call check(ft_is_ok(st), "load linear-attention fixture")
    call ft_model_cache_init(model, kv, 64, st, FT_KV_F32)
    call check(ft_is_ok(st) .and. allocated(kv%recurrent), "recurrent cache allocated")
    call ft_kv_pool_init(pool, kv%n_layers, kv%n_kv_heads, kv%d_h, FT_KV_F32, 4, 4, st)
    call check(ft_is_ok(st), "init pool matching recurrent cache dims")
    call ft_kv_pool_state_key("lin-model", "none", 1.0_real32, 0, FT_KV_F32, sid)
    do i = 1, 12
      p(i) = int(i, int32)
    end do
    kv%n_used = 12
    call ft_kv_pool_store(pool, kv, p, sid, stored, st)
    call check(ft_is_ok(st) .and. stored == 0, "linear-attention store safely no-ops")
    call ft_kv_pool_restore(pool, kv, p, sid, matched, st)
    call check(ft_is_ok(st) .and. matched == 0 .and. pool%stats%misses == 1_int64, &
               "linear-attention restore safely misses")

    call ft_kv_pool_free(pool)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    deallocate (model)
  end subroutine test_linear_attention_safety

  pure integer function common_prefix(a, b) result(n)
    integer(int32), intent(in) :: a(:), b(:)
    integer :: i
    n = 0
    do i = 1, min(size(a), size(b))
      if (a(i) /= b(i)) exit
      n = i
    end do
  end function common_prefix

end program test_kv_pool
