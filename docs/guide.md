# Users' Guide and Guided Code Tour

A practical guide to using `fortransformer` from the CLI or as an `fpm` Fortran library, plus a guided tour mapping every transformer equation to the exact standard Fortran 2018 kernel that computes it.

## 1. What `fortransformer` computes (and its limits)

`fortransformer` is a 100% standard Fortran 2018 transformer inference engine and math/AI evaluation workbench with zero external dependencies, zero C interop, zero OpenMP pragmas in source, and zero network calls.

- **Supported architectures:** `llama` (Llama-2, Llama-3 to 3.3, TinyLlama, SmolLM2), `qwen2` (Qwen2/2.5 with QKV biases and NeoX RoPE), `qwen3` (per-head QK-Norm), `qwen35` and `qwen35moe` ([Qwen3.5 dense and MoE text models](#linear-attention-models), linear attention in three of four layers), `smollm3` (NoPE periodic non-RoPE layers), `olmo2` / OLMo-3 (full-dimension QK-Norm, post-norm blocks, sliding-window attention, NeoX RoPE), and Wave 14 Sparse Mixture-of-Experts `olmoe` (64-expert top-8 routing + full QK-Norm) and `qwen3moe` (top-k weight-normalized Sparse MoE + per-head QK-Norm).
- **Supported quantization formats:** `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and `IQ4_NL` weights, so files named `Q3_K_S` to `Q6_K` and `IQ4_XS` load ([limits](inference-comparison.md#small-weight-types)), with `F32`, `F16` (`--kv-f16`, `2.0x`), or `Q8_0` (`--kv-q8`, `3.76x`) KV cache.
- **Supported tokenizers and chat templates:** SentencePiece unigram/BPE with byte fallback, Byte-level BPE (`gpt2`/`qwen2`/`llama3`/`smollm` regex pre-tokenizers), auto-detected ChatML and Llama-3 templates (`--chat auto`), multi-EOG stopping, and `--no-think` support for reasoning models.
- **Explicit limits:**
  - Models are loaded into host RAM via standard Fortran `access="stream"` I/O (no `mmap`). Ensure free RAM exceeds model file size plus active KV cache (`--ctx`).
  - Context budget is strict: `prompt_len + max_tokens <= active_ctx` (no silent context shifting).
  - Core `src/` and `app/` remain strictly inference-only (the standalone opt-in micro-trainer lives separately in `samples/model_foundry/`).
  - A model file with a tensor or tokenizer rule this engine does not know is [refused](gguf.md#what-the-model-loader-refuses).
  - Small local models hallucinate; never rely on them for factual authority.

### Linear attention models

Qwen3.5 (`qwen35`) and Qwen3.5 MoE (`qwen35moe`) use gated linear attention in
three of every four layers. Such a layer has no keys and values to store; it
keeps one state of fixed size, which each token updates. For Qwen3.5-0.8B a
longer context costs a quarter of the KV memory it would cost with full
attention everywhere. `qwen35moe` pairs those hybrid attention layers with
top-k weight-normalized routed experts (compatible with `--expert-cache`) plus
a sigmoid-gated shared expert in each block.

Because the recurrent state absorbs every earlier token, the engine cannot
simply truncate a suffix. Instead, `ft_kv_cache_t` preallocates a bounded bank
of `FT_RECURRENT_MAX_SNAPS` (8) in-memory snapshots captured at prefill tile
ends (and across multi-turn chat boundaries). When history grows past 8 tile
ends, gap-minimizing eviction keeps checkpoints spread across the conversation
while keeping recent tile ends dense. When `chat` or `ft_kv_cache_rewind`
edits an earlier message, execution resumes bit-for-bit from the latest common
snapshot instead of restarting from token 0. On an offline synthetic 8-layer
`qwen35` benchmark (`d=64`, Ryzen 9 5950X, release build), resuming an edited
512-token chat cuts prefill from 18.59-92.20 ms down to 5.95-9.43 ms
(`2.34x-15.50x`, depending on edit depth) with bit-exact logits; a 768-token
chat under eviction resumes `2.36x-7.72x` faster, and an 8-layer Q8_0
`qwen35moe` edit at token 350 drops from 45.36 ms to 6.33 ms (`7.17x`).

Speculative decoding (`--draft`) and prompt lookup (`--lookup`) also work on
linear-attention models by taking an in-memory snapshot before each
verification batch. Full acceptance commits directly with zero rollback; on a
rejected draft token, the engine rewinds to the pre-batch snapshot and replays
only the accepted prefix (plus correction token) in one batched pass, matching
uninterrupted greedy decode bit-for-bit. Snapshot mark+rewind overhead is
11-18 us on the synthetic 8-layer benchmarks (real multi-billion-parameter
GGUF wall-clock measurements for `qwen35moe` and speculative decoding remain
to be verified on published model files).

`--save-kv` stores the live state and the latest earlier snapshot beside the
keys and values (`FTKV0002`), and `--load-kv` resumes from either one.
`--kv-dir` stores a prompt up to the latest resumable snapshot. With
Qwen3.5-0.8B and a 735-token prompt that shares all but its question, one run
on a Ryzen 9 5950X took 7 seconds in place of 19, with the same words.

The chat template in the file says how a reply opens. The 0.8B model answers
directly and `/think on` in `chat` lets it think first. The larger models think
first, and `--no-think` turns that off. Images are not supported.

## 2. Quickstart CLI cookbook

Build an optimized release binary with `fpm` (or LLVM `flang` for multi-core `do concurrent`):

```sh
# Single-core GNU Fortran release build:
fpm build --profile release

# Multi-core LLVM flang build (unchanged Fortran 2018 source, zero pragmas):
fpm build --compiler flang --flag "-O3 -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=host" --link-flag "-fopenmp"

# On x86_64 with AVX2, add this to --flag for about twice the prompt speed:
#   -march=x86-64-v3 -mllvm -vectorizer-maximize-bandwidth
#
# On Arm64 with FEAT_DotProd, add one of these to --flag to select the 8-bit
# Q4_K/Q6_K dot-product path (see docs/inference-comparison.md#8-bit-k-quant-dot-products-for-arm):
#   Apple Silicon: -mcpu=apple-m1
#   Linux Arm64:   -march=armv8.2-a+dotprod  (or -march=armv8.4-a / -mcpu=neoverse-n1)
```

Release downloads with `-threads` in the name use every core. The others use
one. See [which download to use](../packaging/README.md#which-download-to-use).
The default `--par` path uses `do concurrent` loops, and the compiler decides
whether they run on several cores. Flang also builds on macOS and Windows. The flags
are in [release.yml](../.github/workflows/release.yml). For streaming
callbacks there, pass a module procedure, because Flang can crash with an internal
one. For repeated research sessions on Gorgon Halo use the
[measured native build](inference-comparison.md#reproduction).

### Inspect a GGUF file, verify hashes, and sign/verify with NIST FIPS 205 SLH-DSA

```sh
fortransformer info --sha256 --sha512 --sha3-512 /path/to/model.gguf
fortransformer info --split /path/to/model-00001-of-00004.gguf
fortransformer models --sha3-512 /path/to/models/*.gguf

# Post-quantum FIPS 205 SLH-DSA-SHAKE-128f detached signature (10,000-round SHAKE256 KDF):
echo "your-secret-passphrase" | fortransformer sign --passphrase-stdin /path/to/model.gguf /path/to/model.gguf.ftsig
fortransformer verify /path/to/model.gguf /path/to/model.gguf.ftsig <expected_pk_hex>
```

### Zero-ceremony chat, one-shot `ask`, KV snapshots, and radix prefix cache

```sh
# Zero-ceremony shorthand (auto chat template, live streaming, multi-core par-dc):
fortransformer /path/to/model.gguf
fortransformer /path/to/model.gguf "Explain Fortran column-major layout."

# Set FORTRANSFORMER_MODEL once, then omit the path:
export FORTRANSFORMER_MODEL=/path/to/model.gguf
fortransformer ask --no-think "Explain RMSNorm in two sentences."
fortransformer ask --choices "1957,1972,1995" --json "What year was Fortran first released?"

# Interactive chat with framed header, live speed/context footer, and slash commands
# (/help, /stats, /kv, /temp, /top-p, /think on|off, /system, /save <file.md|.ftkv>, /reset, /quit):
fortransformer chat --no-think /path/to/model.gguf

# Low-level parity/repro controls with explicit KV snapshots or SHA3-256 radix cache:
fortransformer run --save-kv prefix.ftkv --max-tokens 16 /path/to/model.gguf "Long system prompt..."
fortransformer run --load-kv prefix.ftkv --max-tokens 32 /path/to/model.gguf "Long system prompt... Follow-up question:"
mkdir -p kv_cache   # the directory must exist
fortransformer run --kv-dir ./kv_cache --max-tokens 32 /path/to/model.gguf "Shared system prompt... Question:"
```

### Pure-Fortran Math and AI Evaluation Workbench

```sh
# Teacher-forced perplexity, mean NLL, bits-per-byte, and top-1/top-5 accuracy:
fortransformer ppl --ctx 512 --file passage.txt /path/to/model.gguf

# Top-K next-token probabilities, Shannon entropy H(bits), and layer-by-layer logit lens:
fortransformer probs --top-k 10 --logit-lens /path/to/model.gguf "The capital of France is"

# L2-normalized hidden-state embeddings and pairwise cosine similarity matrix:
fortransformer embed --pooling mean /path/to/model.gguf \
  "Fortran numerical linear algebra" \
  "Matrix multiplication in scientific computing" \
  "Chocolate cake baking recipe"

# Model-vs-model live logit divergence (max|d|, RMS, 1-cos, KL, symmetric JS, top-5 overlap):
fortransformer diff /path/to/model-Q8_0.gguf /path/to/model-Q4_K_M.gguf "The capital of France is"

# Exact causal attention weight heatmap and attention-sink inspector:
fortransformer attn --layer 23 /path/to/model.gguf "The capital of France is"

# Exact speculative decoding (draft model or draft-free --lookup n-gram self-speculation):
fortransformer run --draft /path/to/draft.gguf --draft-k 4 --temp 0 --json /path/to/target.gguf "The capital of France is"
fortransformer run --lookup --lookup-n 3 --lookup-k 4 --temp 0 /path/to/model.gguf "Repeated context..."

# Per-layer activation energy & massive-activation outlier calibration (imatrix):
fortransformer imatrix --ctx 512 /path/to/model.gguf "Calibration passage..."

# Modern 2026 sampler chain (Top-N-Sigma, DRY, XTC, Typical-P, Mirostat v2, logit bias, YaRN, Q8_0 KV):
fortransformer run --kv-q8 --temp 1.2 --top-n-sigma 1.5 --dry-multiplier 0.8 --xtc-prob 0.3 /path/to/model.gguf "Write a story:"

# Roofline throughput benchmark + live KL divergence against reference path:
fortransformer bench --compare --pp 32 --tg 32 --reps 5 /path/to/model.gguf

# Compiler provenance, clock resolution, STREAM memory bandwidth, and F16 LUT check:
fortransformer doctor
```

Timing rows say `not checked` unless a comparison ran. In `bench --compare`,
`equal logits`, `top1 match` and `top1 differs` refer only to the last
prompt position relative to the local reference path. Decode remains
unchecked. For an independent reference, use the [matched prompt example](gorgon-halo.md#reproducing-the-comparison).

### Pure-Fortran Agentic, Context-Engineering, Ontology, and Protocol Ecosystem

```sh
# Multi-step ReAct agent loop with sandboxed local tools (calculator, integrate,
# solve, fft, units, token_count, memory_store, memory_recall, read_file, model_info),
# discrete epoch compaction, head+tail tool output capping, and KV prefix reuse:
fortransformer agent --no-think --ctx 2048 /path/to/model.gguf \
  "Use the integrate tool to compute sin(x) from 0 to 3.141592653589793."

# Logit-level constrained decoding (closed-set enum, JSON-object FSM, Fortran &namelist FSM):
fortransformer run --choices "Paris,London,Berlin,Tokyo" --json /path/to/model.gguf "The capital of France is "
fortransformer run --json-object --max-tokens 64 /path/to/model.gguf "Return JSON: "
fortransformer run --namelist --max-tokens 64 /path/to/model.gguf "Return Fortran namelist: "
# Named fields with types and ranges, as JSON or a namelist (see schema-output.md):
fortransformer run --schema fields.json /path/to/model.gguf "Fill in the run card: "

# Isolated-context Planner -> Executor -> Verifier blackboard bot team (+ Markdown trace):
fortransformer team --no-think --max-rounds 2 --save-trace trace.md /path/to/model.gguf \
  "Compute and verify sqrt(1957^2 + 2026^2)."

# Pure-Fortran CSR Ontology & Knowledge Graph engine (auto-indexes .f90 modules/types/procs):
fortransformer graph --hops 2 --query ft_model src/engine/*.f90
fortransformer graph --imports --query ft_pi::ft_pi_attach src/engine/ft_pi.f90
fortransformer graph --imports --calls --query ft_kv_cache::ft_kv_cache_reset src/engine/ft_agent.f90

# Branching chat with /add, /index, /find, /grounded on, /team and /board:
fortransformer pi --ctx 4096 --no-think /path/to/model.gguf

# Zero-socket, zero-daemon stdio JSON-RPC 2.0 MCP & A2A servers:
fortransformer mcp [/path/to/model.gguf]
fortransformer a2a --card [/path/to/model.gguf]
fortransformer a2a --serve [/path/to/model.gguf]
```

### Commands and options

`fortransformer --help` lists the commands and `fortransformer <command> --help`
lists every option of one, with its default. These rules hold for all of them.

- Options go before the model. Text after the model is never read as an option (only `--help` and `-h` alone are), so a script can pass a prompt as it is. Put `--` before the first argument if that one starts with a dash.
- `--par` is the default and uses every core if the build supports it. `--opt` uses one core and `--ref` the plain reference loops. `run --receipt` uses `--ref` unless you choose a path, and `replay` uses the recorded one.
- `FORTRANSFORMER_MODEL=<path>` supplies the model when you leave it out. `mcp`, `a2a`, `diff` and `models` need it on the command line.
- `-n`, `-s` and `-q` are short for `--max-tokens`, `--system` and `--quiet`.
- `ask`, `run`, `embed`, `probs`, `agent`, `team`, `info` and `graph` can print `--json`. Results go to standard output. Errors, notes, the speed line of `ask` and the progress of `agent` and `team` go to standard error.
- `NO_COLOR=1` or `--no-color` turns off terminal colors.
- Exit status 0 means success, 1 a failure and 2 a mistake on the command line. `replay` also uses 3 and 4.

### Options that do not combine

`run` and `ask` stop with status 2 on these combinations, which used to drop an option without a word.

- `--draft` and `--lookup` take no penalties, `--logit-bias`, `--stop`, `--trace` or `--dump-ops`. `--lookup` is greedy. `--draft` samples with `--temp` alone.
- `--choices` only scores its labels, so it takes no `--stop`, `--stream`, `--trace`, sampler penalty, draft, `--save-kv` or second output mode. `--load-kv` and `--kv-dir` work with `--choices`, `--json-object`, `--namelist` and `--schema`.
- `--json-object`, `--namelist` and `--schema` take no `--stop`, `--stream` or repetition penalties.
- Drafts (`--draft`, `--lookup`) start from the full prompt, so they take no `--load-kv` or `--kv-dir`.
- `--draft-k` needs `--draft`.
- `--json` writes one object, so it takes no `--stream` or `--dump-ops`.
- `ask --system` needs a model with a chat template.

Filters such as `--top-k` only matter when `--temp` is above 0. Numbers must be complete. `0,7` and `3,000` are errors.

### Prompts from a file

`--prompt-file FILE` reads the prompt from a UTF-8 file and drops one final
line end. Use it for long prompts, and for accented text or non-Latin scripts
if your own Windows build says the prompt is not valid UTF-8. The downloads
read such arguments correctly.

### What a model may read

`mcp` and `a2a` do not let the model open files unless you add `--allow-files`.
`agent`, `team` and `pi` do, below the working directory only. No command lets
a model open a name that starts with a dot, such as `.env`, or a short name
such as `ENV~1`. Start them in a
directory without secrets. Escape codes in model names, error messages and
generated text are replaced before they reach the terminal. JSON output
escapes them. `tokenize --decode` writes the exact bytes, for use in a pipe.

For a walkthrough of `pi`, see [local files, graph retrieval and team review](agent-sessions.md).
Use `/find` before sending a question and `/evidence` after it. `/grounded on`
skips generation if no qualifying evidence fits.

### Saving work safely

With 1.2.0, [save and resume a research session](agent-sessions.md#pause-and-resume)
with `/checkpoint` and `/open`. Use `/checkpoint-full` only when it is
appropriate to retain source excerpts and tool observations.

Use a new filename for each `--save-kv`, chat `/save`, pi `/save` or team
trace. A collision leaves the existing file intact. Chat writes Markdown for
`.md` and `.txt` and a binary snapshot otherwise. Use `.ftkv` for snapshots.
Pi exports the full session tree as JSONL. Both prompts discard an entire
line over 2048 bytes, including trailing spaces, and then accept a new line.

Keep transcripts and caches private. A cache contains prompt token IDs and
activations. Only load trusted snapshots in a private directory with the
same model, KV format and position settings. A metadata check cannot detect
every change to the payload. After an interrupted write, discard the
partial output. An existing radix cache key is reused without replacing it.

### Lava

Available since 1.1.0. The terminal lamp is a single
frame. For motion, redirect the SVG and open the file in a browser.

```sh
fortransformer lava --no-color
fortransformer lava --svg > demo.svg
fortransformer probs --lava model.gguf "Once upon a time" > model.svg
fortransformer probs --lava --still model.gguf "Once upon a time" > still.svg
fortransformer probs --lava --plain model.gguf "Once upon a time"
```

[Open the animated demo](screenshots/lava.svg). The demo uses fixed
values. Model mode visualizes one prompt's next-token distribution.
The lamp shows up to five ranks, limited by `--top-k`. Drop radii
increase with the square root of probability. Motion is decorative.
The bars show probability on a fixed 0 to 100% scale. Combined mass
is computed before display rounding. Renderers have no access to
token text, model names or paths. Treat even aggregate results as
potentially sensitive. There are no external scripts or resources.

Use `--plain` for screen readers or `--still` for a stationary graphic.
These output modes are mutually exclusive. Run `--logit-lens` separately.

## 3. Using `fortransformer` as an `fpm` Fortran library

Add `fortransformer` to your project's `fpm.toml`:

```toml
[dependencies]
fortransformer = { git = "https://github.com/pueo-labs/fortransformer", tag = "v1.11.0" }
```

Build your own program with `--profile release`. In one test the default fpm
profile, which is for debugging, was 14 times slower.

Start from [chat_reply.f90](../example/chat_reply.f90). It loads a model and
prints a chat reply as it is generated, in about 40 statements. Four things to know:

- Every call returns an `ft_status_t`. The library never stops your program.
- Generation uses the reference loops unless you pass `use_par=.true.`.
- `ft_rng_seed` takes an `int64` seed.
- A token callback has the arguments `token_id`, `piece` and `cancel`, and `cancel` is `intent(inout)`. Use a module procedure.

More examples:
- [example/minimal_generate.f90](../example/minimal_generate.f90): load a GGUF, tokenize, run greedy decode, and detokenize.
- [example/decision_model.f90](../example/decision_model.f90) fits a small classifier on labeled prompt features. Use `--stdin --head-only` for repeated decisions without vocabulary scores or `--eval` to [compare probabilities and deferrals](decisions.md).
- [example/measure_routing.f90](../example/measure_routing.f90) emits JSON Lines with prompts, IDs, decisions and timings. Use a Qwen3 GGUF and add `--long` for a 512-token continuation trial. See the [service comparison](runtime-trial.md) and [shorter prompts and KV options](attention-tiles.md#reproduction-and-boundary-checks).
- [example/route_numerics.f90](../example/route_numerics.f90) checks prefix reuse, optional proposal review and scale-safe signal statistics. See [measured tradeoffs](inference-comparison.md#reviewing-numerical-requests).
- [example/stream_and_probs.f90](../example/stream_and_probs.f90): inspect next-token probabilities (`ft_eval_probs`) and stream generated tokens via the `on_token` callback (`ft_generate_sampled_ref`).

Run them with:

```sh
fpm run --profile release --example chat_reply -- /path/to/model.gguf "Why is the sky blue?"
fpm run --profile release --example minimal_generate -- /path/to/model.gguf "Once upon a time"
fpm run --profile release --example stream_and_probs -- /path/to/model.gguf "The capital of France is"
```

## 4. Guided tour: from equations to Fortran 2018 kernels

Every numerical step in the forward pass has a readable reference implementation (verified against `llama.cpp` `b13043` R2), an optimized CPU implementation (`ft_kernels_opt`), and a standard Fortran 2018 `do concurrent` parallel implementation (`ft_kernels_par`).

| Step | Equation | Reference kernel | Optimized / parallel kernel |
|---|---|---|---|
| **K0** Wire bytes & GGUF | Stream LE/BE decode, alignment, bounds checks | [src/core/ft_bytes.f90](../src/core/ft_bytes.f90), [src/format/ft_gguf.f90](../src/format/ft_gguf.f90) | Single-pass stream loader in [src/engine/ft_model.f90](../src/engine/ft_model.f90) |
| **K1** Binary16 / BF16 | IEEE 754 `f16` / `bf16` exact bit conversion | [src/core/ft_f16.f90](../src/core/ft_f16.f90) (`ft_f16_bits_to_f32`) | 65,536-entry L2-resident `ft_f16_lut` (`ft_f16_bits_to_f32_fast`) |
| **K3** Token embedding | `x = W_embd(:, id)` (dequantized if quantized) | [src/kernels/ft_kernels_ref.f90](../src/kernels/ft_kernels_ref.f90) (`ft_embed_f32_ref`) | Dispatched in [src/engine/ft_forward.f90](../src/engine/ft_forward.f90) |
| **K4/K6** Dense & quantized `y = W^T x` | `y_j = sum_i W(i,j) x(i)` in `F32/F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K` | [src/kernels/ft_quant_ref.f90](../src/kernels/ft_quant_ref.f90), [src/kernels/ft_kquants_ref.f90](../src/kernels/ft_kquants_ref.f90) | L1-resident `int8` nibble tiles in [src/kernels/ft_kernels_opt.f90](../src/kernels/ft_kernels_opt.f90); GPU-offload-pure fused zero-tile K-quants, fused QKV/Gate+Up, and 8-token batched `do concurrent` in [src/kernels/ft_kernels_par.f90](../src/kernels/ft_kernels_par.f90) |
| **K7** RMSNorm | `y_i = w_i * x_i / sqrt(mean(x^2) + eps)` | [src/kernels/ft_kernels_ref.f90](../src/kernels/ft_kernels_ref.f90) (`ft_rmsnorm_f32_ref`) | Fused `RMSNorm+Q8_0/Q8_K` quantization (`ft_rmsnorm_quant_*`) plus QK-Norm and post-norm |
| **K8** RoPE (Normal, NeoX, NoPE, linear & YaRN) | `(x_a, x_b) -> (x_a cos - x_b sin, x_a sin + x_b cos)` | [src/kernels/ft_kernels_ref.f90](../src/kernels/ft_kernels_ref.f90) (`ft_rope_table_ref`, `ft_rope_table_yarn_ref`, `ft_rope_apply_*`) | Skipped on NoPE layers (`smollm3`); YaRN wavelength ramp + mscale; fused `RoPE+KV-store` (`ft_rope_kv_store_*`) |
| **K9/K10** Causal GQA, SWA & KV Cache | `o_h = sum_{t=win}^{pos} softmax(q_h . k_{g(h),t} / sqrt(d_h)) v_{g(h),t}` | [src/kernels/ft_kernels_ref.f90](../src/kernels/ft_kernels_ref.f90) (`ft_attention_gqa_*_ref`) | Head-parallel `do concurrent` F32, F16, and `Q8_0` (`3.76x`) KV in [src/kernels/ft_kernels_par.f90](../src/kernels/ft_kernels_par.f90); `<= 1 ulp` portable `exp` in [src/core/ft_math_portable.f90](../src/core/ft_math_portable.f90) |
| **K11** SwiGLU FFN | `h = (g / (1 + exp(-g))) * u` | [src/kernels/ft_kernels_ref.f90](../src/kernels/ft_kernels_ref.f90) (`ft_swiglu_f32_ref`) | Portable deterministic variant in [src/core/ft_math_portable.f90](../src/core/ft_math_portable.f90) |
| **K14/K15** Sampling & RNG | `xoshiro128**`, penalties, DRY, XTC, Top-N-Sigma, Typical-P, Mirostat v2, logit bias, top-k/p/min-p, Gumbel-max | [src/engine/ft_rng.f90](../src/engine/ft_rng.f90), [src/engine/ft_sampler.f90](../src/engine/ft_sampler.f90) | Bit-identical cross-compiler streams for any seed |
| **K18** Roofline, Parity, Eval & PQC | FLOPs/byte roofline, STREAM probe, KL/JS divergence, `ppl`, `logit-lens`, `imatrix`, `SHA-256`/`SHA-512`/`SHA-3`, FIPS 205 `SLH-DSA` | [src/verify/ft_parity.f90](../src/verify/ft_parity.f90), [src/verify/ft_bench.f90](../src/verify/ft_bench.f90), [src/verify/ft_eval.f90](../src/verify/ft_eval.f90), [src/core/ft_pqc_hash.f90](../src/core/ft_pqc_hash.f90), [src/core/ft_slh_dsa.f90](../src/core/ft_slh_dsa.f90) | 100% pure Fortran 2018; zero external scripts |

## 5. How `fortransformer` is tested

- **Offline CI suite**. The 46 test programs run locally with `fpm test --profile strict`. CI also audits Fortran in examples, samples and packaging, checks the manifest and workflows, exercises IEEE traps, and requires at least 80% executable line coverage under `src/`.
- **Cross-compiler verification:** Tested on both GNU Fortran (`gfortran 16.2.0`) and LLVM `flang 23.1.7` (1 to 16 threads with `-fdo-concurrent-to-openmp=host`).
- **Oracle parity ladder (`docs/parity.md`):** Measured against the pinned `llama.cpp` build (`b13043`, Decision R2) across 11 real open-weight GGUFs from `260K` parameters up to `6.92B` total parameters (`OLMoE-1B-7B` 64-expert Sparse MoE).

### Local signature receipts

Use `sign --passphrase-stdin INPUT NEW.ftsig`. Output creation is exclusive.
Store the public key separately and verify with `verify INPUT NEW.ftsig EXPECTED_KEY_HEX`.
Trusting an embedded key only checks self-consistency. The CLI derives a key
deterministically with a project-specific SHAKE construction. Use a unique,
high-entropy secret and avoid command-line secrets. The file envelope signs
the hexadecimal SHA3-512 digest in a project context. The algorithm reference
is [FIPS 205](https://csrc.nist.gov/pubs/fips/205/final). The envelope and
passphrase scheme are experimental and carry no independent certification.
A signature file lets anyone test guesses of the passphrase offline. Use at
least six random words or 20 random characters.
