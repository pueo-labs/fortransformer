# In-Memory KV Prefix Reuse Across Agent Steps, Team Roles and MCP Calls

`ft_kv_pool` provides a bounded, preallocated in-memory block pool of KV cache
prefixes written in 100% standard Fortran 2018 (zero C interop, zero OpenMP,
zero external dependencies, zero heap allocations during hit, miss, or LRU
eviction).

## How it works

- **Fixed-size preallocated blocks:** `ft_kv_pool_init` allocates `max_blocks`
  contiguous slots of `block_tokens` tokens (default `64`, CLI option
  `--kv-pool N` on `team` and `mcp`, default `0` = off so callers explicitly
  control memory).
- **State keying and tenant isolation:** `ft_kv_pool_state_key` hashes the
  model SHA-256, `ft_lora_state_id`, YaRN scale and original context, KV cache
  type (`F32`, `F16`, or `Q8_0`), and an optional caller `tenant_salt` into a
  64-hex `state_id`. Blocks never cross models, adapters, YaRN settings, cache
  types, or tenants.
- **Exact token verification on every hit:** Each block is keyed by a chained
  SHA-256 over the parent block hash, `state_id`, 0-based `start_pos0`, and the
  block's token IDs. On lookup, `ft_kv_pool_restore` also compares every stored
  token ID element by element so a hash collision can never reuse the wrong KV
  block.
- **Deterministic LRU eviction and explicit invalidation:** When the pool is
  full, `ft_kv_pool_store` evicts the least-recently-used slot and increments
  `stats%evictions`. `ft_kv_pool_invalidate_state` evicts only one `state_id`,
  and `ft_kv_pool_reset` clears all slots while keeping preallocated buffers.
- **Counters:** `pool%stats` tracks `lookups`, `hits`, `misses`,
  `tokens_reused`, `tokens_stored`, `evictions`, `invalidations`, `resets`,
  `pool_bytes`, `blocks_used`, and `max_blocks`.

## Where reuse applies

- **Agent steps (`ft_agent`):** Opt-in `ft_context_init(..., stable_prefix=.true.)`
  keeps the leading system prompt and tool schema byte-stable by placing epoch
  summaries and pinned memory after the system message rather than rewriting
  message 1. `ft_agent_run` also reuses any identical leading tokens across
  compaction and can share a `kv_pool` across independent runs.
- **Team roles (`ft_team` and `fortransformer team --kv-pool N`):** Planner,
  Executor, and Verifier remain logically isolated in separate contexts, while
  sharing identical leading KV blocks across rounds (for example, Round 2
  Executor reuses Round 1 Executor's system prompt, goal, and plan prefix).
- **MCP calls (`ft_mcp` and `fortransformer mcp --kv-pool N`):** `generate`,
  `eval_probs`, `agent_run`, and `team_run` restore matching prefix blocks
  from the shared pool instead of resetting KV to zero on every call.

## Limits and verification

- **Linear-attention / recurrent models:** Recurrent state cannot be split into
  per-token KV blocks, so `ft_kv_pool_restore` and `ft_kv_pool_store` safely
  bypass caches with `allocated(kv%recurrent)` (returning 0 matched tokens).
- **Offline verification (`test/test_kv_pool.f90`):** Verifies bit-identical
  logit SHA-256 digests between pooled and cold recomputation across `ref`,
  `opt`, and `par` paths with `F32` and `F16` caches on synthetic GGUF models,
  plus `stable_prefix` preservation across `memory_store` and compaction,
  two-round `team` sharing, repeated MCP `generate`/`eval_probs` parity,
  corrupted-token collision rejection, tenant/LoRA/YaRN isolation, LRU
  eviction, targeted invalidation, reset, and linear-attention safety.
  Wall-clock speedup benchmarks on real multi-billion-parameter GGUF weights
  remain to be recorded separately on target hardware.
