# Real-World Fortran Use Cases and Long-Term Architecture

`fortransformer` began as a craft-first experiment: how far can 100% standard Fortran 2018 go at running modern open-weight transformers with zero C, zero OpenMP pragmas in source, zero external libraries, and zero network calls?

Now that the engine runs real 260K through 6.92B Sparse MoE GGUF models with pinned `llama.cpp` parity, multi-core `flang 23` `do concurrent` scaling, post-quantum CNSA 2.0 / FIPS 202 weight hashing, and a full agentic/context-engineering stack (`mcp`, `a2a`, `graph`, `pi`, `team`, logit-level constrained decoding), a fair engineering question arises:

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

- **How `fortransformer` fits:** Link `fortransformer` directly or run it as a zero-daemon CLI (`fortransformer run --choices`, `fortransformer team`, `fortransformer agent`). Constrained decoding (`--choices`, `--json-object`) guarantees schema-valid classification or structured triage tickets at the logit layer, while the embedded IEEE 754 `real64` Fortran calculator verifies unit conversions and residual ratios without floating-point hallucination.
- **Honest engineering boundary (proven by `samples/maintenance_extract`):** On strict, high-precision field extraction from semi-structured logs, a tiny 0.5B model scored `0/8` in both `fortransformer` and pinned `llama.cpp` `b13043` R2, while a deterministic Fortran rules parser scored `8/8`. Use deterministic Fortran parsers whenever the grammar is fixed; reserve local LLMs (ideally 1.7B to 7B+ active/MoE models plus logit-level constraints) for free-form narrative triage, summarization, and fuzzy semantic routing.

### Fit 2: Hybrid Neuro-Symbolic Fortran Physics + LLM Loops

In optimization, inverse problems, mesh adaptation, or solver-parameter tuning, the numerical physics belongs in Fortran (`real64` PDE/ODE solvers), while heuristic search guidance or hypothesis synthesis benefits from a language model.

- **How `fortransformer` fits:** Inside the same Fortran process, the physics solver evaluates an exact conservation residual or stability condition, formats a compact summary, calls `ft_generate_choices_constrained` or `ft_generate_json_constrained` to select the next solver strategy (preconditioner choice, relaxation factor bracket, boundary heuristic), and immediately rejects any proposal that violates physical invariants.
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
  - `info --sha256 --sha512 --sha3-512` and `models --sha512` / `--sha3-512` compute **NSA CNSA 2.0 SHA-512** (FIPS 180-4) and **NIST FIPS 202 SHA3-512** digests in 100% pure Fortran (overflow-free split-32-bit `int64` arithmetic + `Keccak-f[1600]`).
  - `diff` measures exact logit RMS, max absolute difference, and symmetric KL divergence between two quantizations (e.g., `Q8_0` vs `Q4_K_M`) of the same model.
  - `FTKV0001` snapshots bind cached prompt KV states to the model's cryptographic digest and reject tampered or truncated files cleanly.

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

1. **Single-Source GPU Offload (Wave 10: `#13`, `#14`, `#15`):** Compile the exact unchanged Fortran 2018 `do concurrent` source with `nvfortran -stdpar=gpu`, `amdflang -fopenmp -fdo-concurrent-to-openmp=device`, and `ifx -fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent` on real NVIDIA (including unified-memory GB10/Grace-Hopper), AMD (Instinct / Strix Halo), and Intel GPUs, publishing honest tolerance-based parity and throughput rows next to `llama.cpp`.
2. **Quiet-Host Throughput Re-Benchmarking:** Re-run the full 11-model `bench --compare` matrix (`stories260K` through `OLMoE-1B-7B`) on a dedicated, idle host (no concurrent background workloads) to separate true memory-bandwidth efficiency from desktop-host noise.
3. **Package Registry & Tagged Releases (`#35`):** Publish `fortransformer` `v1.0.0` to the `fpm` package registry and ship reproducible CI-built binaries.

### Medium Term (Cutting-Edge 100% Standard Fortran)

1. **Post-Quantum Digital Signatures (NIST FIPS 204 ML-DSA / FIPS 205 SLH-DSA):** `src/core/ft_pqc_hash.f90` already implements the exact FIPS 202 `Keccak-f[1600]` + `SHAKE256` XOF sponge at the heart of NIST's post-quantum signature standards. Building a pure-Fortran **SLH-DSA (stateless hash-based) or ML-DSA (lattice-based) verifier** directly on top of `ft_pqc_hash` enables cryptographically signed GGUF model manifests, signed `FTKV` snapshots, and signed `team` / `agent` audit traces with zero C or OpenSSL dependencies.
2. **Hybrid Linear / State-Space Decoders (Gated DeltaNet / Mamba-2 / RWKV):** Late-2026 long-context open-weight architectures increasingly pair attention layers with recurrent state-space or Gated DeltaNet layers (`O(1)` memory per token instead of linear KV cache growth). Matrix-state recurrence updates (`S_t = alpha_t * S_{t-1} + k_t * v_t^T`) map directly onto Fortran's column-major whole-array operations and `do concurrent` loops.
3. **On-Disk Radix KV-Prefix Trees:** Extend `FTKV0001` into a content-addressed prefix tree (keyed by `SHA3-256` of token-ID prefixes) so `pi` session-tree branches (`/fork`) and multi-agent `team` workers instantly share cached system-prompt and document KV prefixes across invocations.
4. **General Grammar (GBNF / Fortran Namelist) Constrained Decoding:** Generalize `ft_constrained`'s logit-level FSM into a pure-Fortran pushdown grammar engine supporting arbitrary scientific output schemas (typed JSON Schema, Fortran `&namelist ... /` blocks, or strict CSV/TSV tables) so small local models produce 100% syntactically valid solver inputs.

### Long Term (Fortran HPC Frontiers)

1. **Standard Fortran Coarray Expert-Parallel MoE (Zero MPI in Source):** Sparse Mixture-of-Experts models (`OLMoE`, `Qwen3-MoE`, and 100B+ frontier MoEs) are naturally partitioned by expert across memory domains. Standard Fortran 2018/2023 **coarrays (`codimension[*]`)** and **teams (`form team`, `co_sum`)** allow placing disjoint expert shards on separate images/nodes and aggregating routed expert outputs via collective `co_sum` without writing a single line of MPI or C.
2. **Fortran 2023 `do concurrent ... reduce(+:...)` and `simple` Procedures:** Once `gfortran`, LLVM `flang`, `ifx`, and `nvfortran` all support Fortran 2023's `reduce` locality specifier and `simple` procedure attribute cleanly, inner-dimension reductions and GPU-offloadable helper contracts can become even cleaner (documented as an explicit, open amendment to the language rule when the compiler floor is ready).
3. **Native Fortran Scientific Tool Packs:** Standard pure-Fortran MCP/agent tool modules wrapping classic numerical tasks (adaptive quadrature, linear-system residual checks, dimensional analysis, FFT spectrum inspection, NetCDF/HDF5-free raw Fortran binary diagnostics) so `fortransformer` acts as a verifiable scientific copilot built in the exact language of numerical computing.
