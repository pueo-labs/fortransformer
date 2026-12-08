# Real-World Fortran Use Cases and Long-Term Architecture

`fortransformer` began as a craft-first experiment: how far can 100% standard Fortran 2018 go at running modern open-weight transformers with zero C, zero OpenMP pragmas in source, zero external libraries, and zero network calls?

Now that the engine runs real 260K through 6.92B Sparse MoE GGUF models with pinned `llama.cpp` parity, multi-core `flang 23` `do concurrent` scaling, an RTX 4090 F32 GPU offload spike (`nvfortran 26.3-0`), post-quantum CNSA 2.0 / FIPS 202 hashing and FIPS 205 `SLH-DSA` signing, `Q8_0` KV cache, YaRN RoPE, draft-free `--lookup` speculation, `imatrix`, modern sampling (DRY, XTC, Top-N-Sigma, Typical-P, Mirostat v2), and a full agentic/context-engineering stack (`mcp`, `a2a`, `graph`, `pi`, `team`, scientific tools, `--choices`/`--json-object`/`--namelist` constrained decoding), a fair engineering question arises:

**Where is a pure-Fortran transformer engine genuinely useful inside real Fortran projects, where is it the wrong tool, and where can standard Fortran take this next?**

---

## 1. Why Embed a Pure-Fortran Engine in a Fortran Codebase

Modern scientific and engineering Fortran codebases (climate and weather models, CFD, finite-element structural solvers, nuclear/reactor transport, astrodynamics, reservoir simulation, aerospace GNC) already live in Fortran and often deploy in tightly controlled, long-lived, or air-gapped environments. Adding an LLM capability via a Python sidecar, HTTP daemon, or C++/CUDA runtime introduces:

- A fragile cross-language FFI or IPC stack (`iso_c_binding`, Python virtualenvs, shared-library ABI drift, daemon lifecycle management).
- Network/socket attack surface and hidden telemetry risks incompatible with air-gapped or regulated HPC enclaves.
- Reproducibility drift across threading runtimes and dynamic library versions.

`fortransformer` eliminates that entire stack. Another Fortran project consumes it as a single `fpm` dependency (`use fortransformer`), compiles into one self-contained binary with zero network code, verifies weights offline with built-in FIPS 180-4 SHA-256/SHA-512 and FIPS 202 SHA3-512, and produces cross-compiler bit-identical CPU outputs (`gfortran 16 == flang 23`, 1T through 16T).

---

## 2. Five Concrete Fits Today

### Fit 1: Air-Gapped HPC Simulation Diagnostics and Operator Triage

Large Fortran simulations produce dense solver logs, convergence histories, namelist configurations, and anomaly reports inside air-gapped clusters where external cloud APIs are forbidden.

- **How `fortransformer` fits:** Link `fortransformer` directly or run it as a zero-daemon CLI (`fortransformer run --choices`, `fortransformer run --namelist`, `fortransformer team`, `fortransformer agent`). Constrained decoding (`--choices`, `--json-object`, `--namelist`) guarantees schema-valid classification, JSON, or Fortran namelist output at the logit layer, while the embedded IEEE 754 `real64` Fortran tool pack (`calculator`, `integrate`, `solve`, `fft`, `units`) verifies numerical values without floating-point hallucination.
- **Honest engineering boundary (proven by `samples/maintenance_extract`):** On strict, high-precision field extraction from semi-structured logs, a tiny 0.5B model scored `0/8` in both `fortransformer` and pinned `llama.cpp` `b13043` R2, while a deterministic Fortran rules parser scored `8/8`. Use deterministic Fortran parsers whenever the grammar is fixed; reserve local LLMs (ideally 1.7B to 7B+ active/MoE models plus logit-level constraints) for free-form narrative triage, summarization, and fuzzy semantic routing.

### Fit 2: Hybrid Neuro-Symbolic Fortran Physics + LLM Loops

In optimization, inverse problems, mesh adaptation, or solver-parameter tuning, the numerical physics belongs in Fortran (`real64` PDE/ODE solvers), while heuristic search guidance or hypothesis synthesis benefits from a language model.

- **How `fortransformer` fits:** Inside the same Fortran process, the physics solver evaluates an exact conservation residual or stability condition, formats a compact summary, calls `ft_generate_choices_constrained`, `ft_generate_json_constrained`, or `ft_generate_namelist_constrained` to select the next solver strategy (preconditioner choice, relaxation factor bracket, namelist parameters), and immediately rejects any proposal that violates physical invariants.
- **Why pure Fortran matters here:** Zero IPC latency, zero serialization overhead across Python/C boundaries, and complete deterministic replay via fixed `xoshiro128**` seeds and `--deterministic` portable `exp`.

### Fit 3: Legacy and Modern Fortran Codebase Archaeology (CSR Ontology + `pi` + MCP)

Many mission-critical Fortran repositories span tens or hundreds of thousands of lines across Fortran 77/90/2008/2018 modules. Generic text chunking ("naive RAG") loses module dependency structure and call graphs.

- **How `fortransformer` fits:**
  - `fortransformer graph` indexes `.f90` files directly into a **Compressed Sparse Row (CSR) Ontology & Knowledge Graph** (`module`, `use`, `type`, `subroutine`, `function` triples with exact `file:line` provenance) and extracts bounded k-hop BFS neighborhoods for zero-rot context injection.
  - `fortransformer pi` provides a minimal Git-style **DAG Session Tree** (`/tree`, `/fork`, `/checkout`, `/index`, `/kg`, append-only JSONL export) so engineers can branch refactoring investigations without polluting context.
  - `fortransformer mcp` and `fortransformer a2a` expose these pure-Fortran tools over standard `stdio` JSON-RPC 2.0 (zero sockets, zero daemon) so external MCP/A2A hosts (editors, desktop clients, orchestrators) can call Fortran-native auditing, calculation, and ontology tools cleanly.

### Fit 4: Numerical-Methods Education, Model Interpretability, and Compiler Torture Testing

Production C++/CUDA inference engines are heavily macro-templated and spread across hundreds of thousands of lines of hardware-specific intrinsics, making them opaque to students and compiler engineers.

- **How `fortransformer` fits:**
  - Every kernel in `src/kernels/ft_kernels_ref.f90`, `ft_quant_ref.f90`, and `ft_kquants_ref.f90` reads like its textbook equation (mapped 1-to-1 in [docs/math.md](math.md)) and is verified against a pinned `llama.cpp` oracle.
  - Built-in Math/AI workbench commands (`ppl`, `probs --logit-lens`, `attn`, `embed`, `diff` KL-divergence drift, `bench --compare` K18 roofline) turn any local GGUF into an interactive numerical laboratory.
  - For compiler teams (`gfortran`, LLVM `flang`, Intel `ifx`, NVIDIA `nvfortran`, `lfortran`), `fortransformer` is a realistic, dependency-free, self-testing Fortran 2018 workload exercising `do concurrent`, stream I/O, bit-level quantization unpacking, and strict floating-point reproducibility.

### Fit 5: Auditable, Post-Quantum-Verified Offline Model Evaluation

Regulated and security-conscious teams need reproducible receipts proving exact model identity, quantization drift, and evaluation scores without touching the internet.

- **How `fortransformer` fits:**
  - `info --sha256 --sha512 --sha3-512` and `models --sha512` / `--sha3-512` compute **NSA CNSA 2.0 SHA-512** (FIPS 180-4) and **NIST FIPS 202 SHA3-512** digests in 100% pure Fortran (overflow-free split-32-bit `int64` arithmetic + `Keccak-f[1600]`), and `sign`/`verify` produce and validate **NIST FIPS 205 `SLH-DSA-SHAKE-128f`** post-quantum detached signatures.
  - `diff` measures exact logit RMS, max absolute difference, and symmetric KL divergence between two quantizations (e.g., `Q8_0` vs `Q4_K_M`) of the same model, while `imatrix` profiles per-layer activation energy and outlier channels.
  - `FTKV0001` snapshots and `SHA3-256` on-disk radix prefix caches (`--kv-dir`) bind cached prompt KV states (`F32`, `F16`, or `Q8_0`) to the model's cryptographic digest and reject tampered or truncated files cleanly.

---

## 3. Honest Boundaries (When NOT to Use `fortransformer`)

Honest engineering means stating clearly where another tool is better:

- **High-throughput multi-user API serving:** `fortransformer` has no HTTP server, no continuous batching scheduler, and no tensor-parallel paged-attention CUDA kernels. Use `vLLM`, `SGLang`, or `llama-server` for production web APIs.
- **Model training, fine-tuning, or multimodal vision/audio:** Out of scope; `fortransformer` is inference and auditing only.
- **Peak hardware-specific SIMD/Tensor-Core speed on a single GPU:** Hand-tuned assembly, CUDA/HIP intrinsics, and vendor cuBLAS/FlashAttention libraries will beat portable `do concurrent` loops on raw peak tok/s. `fortransformer` trades peak vendor-locked throughput for readability, zero dependencies, single-source portability, and auditable standard Fortran.
- **Deterministic structured parsing:** As demonstrated in `samples/maintenance_extract`, never replace a 50-line exact Fortran parser with a small LLM when the input format is deterministic.

---

## 4. Near-Term and Long-Term Technical Roadmap

Every direction below preserves the core rule: **standard Fortran, zero C, zero external libraries, offline-verifiable parity.**

### Near Term (Ready Now / Open Hardware Spikes)

1. **Full Single-Source GPU Offload (Wave 10 & Wave 20: `#13`, `#14`, `#15`):** Wave 16 verified F32 `do concurrent` GPU offload on an NVIDIA RTX 4090 (`nvfortran 26.3-0 -stdpar=gpu`, `2.10x` pure GPU kernel speedup from coalesced layout, `0` bit diffs under `-Mnofma`), and Wave 20 eliminated all three documented `nvfortran 26.3` blockers (`S-1074`, `S-1058`, `gen_llvm_expr()`) in pure Fortran 2018 with an offline purity gate in `test_par_dc`. Next up: re-run live `nvfortran` on RTX 4090 / GB10 and complete the AMD (`amdflang`, `#14`) and Intel (`ifx`, `#15`) GPU hardware spikes.
2. **Quiet-Host Throughput Re-Benchmarking:** Re-run the full 11-model `bench --compare` matrix (`stories260K` through `OLMoE-1B-7B`) on a dedicated, idle host (no concurrent background workloads) to separate true memory-bandwidth efficiency from desktop-host noise.
3. **Package Registry & `v1.0.0` Publication (`#35`):** Automated Linux/macOS/Windows GitHub Release binaries and turnkey `packaging/` recipes (`fpm-registry`, `conda-forge`, Homebrew) are complete; next up is tagging final `v1.0.0` and opening the upstream registry PRs.

### Medium Term (Cutting-Edge 100% Standard Fortran)

1. **Expanded Post-Quantum Signing (NIST FIPS 204 ML-DSA & Signed Manifests):** Wave 16 shipped NIST FIPS 205 `SLH-DSA-SHAKE-128f` detached file signing/verification (`src/core/ft_slh_dsa.f90`, `sign`/`verify`). Extending this to FIPS 204 `ML-DSA` (lattice-based, compact signatures) and signed `FTKV`/`team`/`agent` audit manifests keeps the entire provenance stack dependency-free.
2. **Hybrid Linear / State-Space Decoders (Gated DeltaNet / Mamba-2 / RWKV):** Wave 18 landed pure-Fortran O(1)-memory Gated DeltaNet recurrent attention kernels (`src/kernels/ft_deltanet.f90` with `real64` reference, head-parallel `do concurrent`, causal 1D conv + SiLU, and per-head L2 Q/K norm). Wiring hybrid attention+recurrent graphs end-to-end into `ft_model` awaits finalized upstream GGUF metadata conventions.
3. **Automatic Radix KV Sharing in `pi` and `team`:** Wave 16 shipped content-addressed `SHA3-256` on-disk radix KV-prefix caching (`ft_kv_radix_*`, `--kv-dir`, extended to `Q8_0` KV in Wave 17). Wiring automatic radix reuse directly into `pi` session-tree forks (`/fork`) and multi-agent `team` workers will share system-prompt and document KV states transparently across branches.
4. **General Pushdown Grammar (GBNF / Typed JSON Schema / Strict CSV) Constrained Decoding:** Wave 14-16 shipped logit-level `--choices`, `--json-object`, and Fortran `--namelist` FSMs in `ft_constrained`. Generalizing to a pure-Fortran pushdown grammar engine will support arbitrary typed JSON Schema, GBNF, and strict tabular schemas.

### Long Term (Fortran HPC Frontiers)

1. **Standard Fortran Coarray Expert-Parallel MoE (Zero MPI in Source):** Sparse Mixture-of-Experts models (`OLMoE`, `Qwen3-MoE`, and 100B+ frontier MoEs) are naturally partitioned by expert across memory domains. Standard Fortran 2018/2023 **coarrays (`codimension[*]`)** and **teams (`form team`, `co_sum`)** allow placing disjoint expert shards on separate images/nodes and aggregating routed expert outputs via collective `co_sum` without writing a single line of MPI or C.
2. **Fortran 2023 `do concurrent ... reduce(+:...)` and `simple` Procedures:** Once `gfortran`, LLVM `flang`, `ifx`, and `nvfortran` all support Fortran 2023's `reduce` locality specifier and `simple` procedure attribute cleanly, inner-dimension reductions and GPU-offloadable helper contracts can become even cleaner (documented as an explicit, open amendment to the language rule when the compiler floor is ready).
3. **Expanded Native Fortran Scientific Tool Packs:** Wave 16 shipped `src/core/ft_sci_tools.f90` (`integrate`, `solve`, `fft`, `units`) wired into both `agent` and `mcp`. Future packs can add ODE integrators, root finding, sparse-matrix residual inspection, and raw Fortran binary diagnostics so `fortransformer` serves as a verifiable scientific assistant built in the exact language of numerical computing.
