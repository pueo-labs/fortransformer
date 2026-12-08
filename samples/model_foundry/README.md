# model_foundry (Issue #54, opt-in research companion)

Separately built, opt-in 100% standard Fortran 2018 micro-decoder trainer, F64 finite-difference gradient checker, versioned checkpoint/resume engine (`FTFND001`), and F32 GGUF v3 exporter.

**Core isolation guarantee:** Zero trainer code exists in `src/`, `app/`, root `fpm.toml`, or release binaries. The core inference engine's "no training in default build" promise remains completely untouched.

## Architecture and task

- **Architecture:** 1-block causal Llama F32 decoder (`n_embd=32`, `n_heads=4`, `n_kv_heads=2`, `d_head=8`, `n_ff=64` SwiGLU, `n_ctx=64`, `rms_eps=1e-5`, `rope_base=10000.0`, SPM-mergeable weather vocabulary `N_VOCAB=574`), using exact Llama GGUF v3 tensor names, layouts, and 32-byte alignment.
- **Task:** Synthetic weather-replay read-only intent routing (`RADAR` / `STATION` / `ABSTAIN`) with strictly disjoint train vs held-out template families, station codes (`kphx`/`kden`/`ksea` vs `kmia`/`kord`/`kbos`), and regions (`north`/`south` vs `east`/`west`), locked by SHA-256 split digests before training.

## Measured CPU reference run (`GCC 16.2.0`, `--profile release`)

- **Run:** `seed=1957054`, `steps=80`, `tokens_seen=27,120`, training wall time **`0.456s`**, process peak RSS **`166,036 KB`** (`~162.1 MiB`, including `fpm` driver).
- **Locked digests:** `train_digest=0304a2ce...af87c8`, `test_digest=fec85f0d...14527`, exported `gguf_sha256=0ab9180c...2f50e12`.
- **Numerical & parity checks:**
  - F64 central finite-difference gradient check across all 12 parameter tensors: **`max_rel_err = 2.435e-7`** (`< 1e-5` pre-stated bound).
  - Causal masking invariance (future-token perturbation): **`< 1e-14`**.
  - `FTFND001` stop/resume equivalence (step 3 + resume vs uninterrupted 6 steps): **`< 1e-12`** parameter L2 diff.
  - Fortran F64 trainer vs fresh `fortransformer` F32 GGUF reload: **`max_abs_logit_diff = 1.179e-6`** (`< 5e-5` pre-stated bound, `24/24` greedy match, `0` near ties).
  - Independent cross-runtime check in pinned `llama.cpp` (`llama-tokenize` & `llama-completion` on the exported F32 GGUF): exact 1-to-1 tokenization and **`24/24` greedy token agreement** (`23` intent tokens + shared `</s>` EOS on example `#23`, identical `15/24` held-out accuracy).

| Method (untouched held-out split, `N=24`) | Exact Intent Acc | Abstain Acc | False Positives | Weighted Held-Out PPL | Sum NLL |
|---|---:|---:|---:|---:|---:|
| `untrained_init` | `0/24` (`0.0%`) | `0/8` (`0.0%`) | `8` | `872.7767` | `162.5203` |
| `unigram_control` | `8/24` (`33.3%`) | `0/8` (`0.0%`) | `8` | `3.0000` | `26.3667` |
| `fortran_trained_f64` (80 steps, `0.456s`) | `15/24` (`62.5%`) | `5/8` (`62.5%`) | `3` | `3.8068` | `32.0828` |
| `reloaded_gguf_ft` (`fortransformer`) | `15/24` (`62.5%`) | `5/8` (`62.5%`) | `3` | `3.8068` | `32.0828` |
| Pinned `llama.cpp` (`llama-completion`) | `15/24` (`62.5%`) | `5/8` (`62.5%`) | `3` | verified greedy `24/24` | - |
| `deterministic_rules` | **`24/24` (`100.0%`)** | **`8/8` (`100.0%`)** | **`0`** | n/a | n/a |

## Go / No-Go Tradeoff Recommendation

- **Keep as an opt-in educational, parity, and synthetic-fixture companion (`samples/model_foundry/`):** **GO.** In under half a second on CPU with zero dependencies, it proves end-to-end standard Fortran 2018 backpropagation, checkpoint/resume determinism, and portable GGUF export independently verified by both `fortransformer` and `llama.cpp`.
- **Promote into core `fortransformer` library or replace rule-based routing:** **NO-GO.** On narrow structured intent routing, deterministic rules achieved `24/24` (`100%`, `0` false positives) vs `15/24` (`62.5%`, `3` false positives) for the tiny micro-decoder. Keep the core library and default CLI strictly inference-only ("There is no training" stays intact in core `src/` and `app/`).

## Build and test

```sh
cd samples/model_foundry
fpm test --profile strict
fpm run --profile release -- --run --export-gguf /tmp/foundry_trained.gguf
```
