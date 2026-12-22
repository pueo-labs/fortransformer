# Receipts that repeat a run

A receipt is a small text file that lets someone else repeat a generation and
see whether every logit matches. If it does not, `replay` names the first step
that differs.

```sh
fortransformer run --par --seed 5 --receipt run.txt model.gguf "Why does pressure rise?"
fortransformer replay model.gguf run.txt
```

```text
recorded with  GCC version 16.2.0
replayed with  flang version 23.1.7
same bits      all 64 steps match
```

| Result | Exit status | Meaning |
|---|---:|---|
| `same bits` | 0 | Every logit at every step is equal. |
| `same tokens` | 3 | The text is the same, but some logits differ. |
| `different` | 4 | A token differs. The output gives the step and the lead of the top logit in both runs. |

Status 1 or 2 means the replay did not run, for example because the model file
is not the recorded one.

Add `--ref`, `--opt`, `--par` or `--deterministic` to `replay` to try another
path on the same receipt. A small margin at the first different token points to
a near tie. A large one points to a real change.

## What the file reveals

The file holds the model's SHA-256, prompt and output token IDs, seed, sampler,
cache and path settings, compiler version and switches, and one SHA-256 of the
logits for each step. **Anyone with the model can turn the token IDs back into
your text.** Treat a receipt like the prompt itself.

It does not hold the prompt as text, file paths, or user or host names. Compiler
switches that could carry a path or a name are removed.

A match shows that two runs agree. It does not show that an answer is right. The
file is not signed, so use [`sign`](guide.md) if you need to prove who made it.

## Which builds match

### Across operating systems

`--deterministic` gives the same bits on every system tested. A receipt of 400
greedy tokens from stories260K, recorded on Windows with gfortran 16 and an F32
cache, was replayed on hosted machines.

| Replayed on | Default | `--deterministic` |
|---|---|---|
| Linux x86_64, gfortran 16, 1 thread | same tokens, logits differ from step 26 | same bits |
| Linux x86_64, Flang 23 native, 4 threads | same tokens, logits differ from step 26 | same bits |
| macOS arm64, gfortran, 1 thread | same tokens, logits differ from step 82 | same bits |

Each system has its own math library, and their sines, cosines and exponentials
differ in the last bit. Deterministic mode uses Fortran versions instead. This
test found that 1.4.0 and earlier still called the system library for the rotary
position table, so their deterministic logits also split at step 26. The offline
tests now compare deterministic logits with fixed digests on every platform.

### Across compilers on one system

Qwen3-0.6B Q4_K_M wrote 64 greedy tokens on hosted Linux x86_64 machines.

| Recorded with | Replayed with | Default | `--deterministic` |
|---|---|---|---|
| gfortran 16, 1 thread | Flang 23, 1 and 4 threads | same bits | same bits |
| Flang 23, 1 or 4 threads | Flang 23, 1 and 4 threads | same bits | same bits |
| gfortran 16, 1 thread | Flang 23 with `-ffp-contract=fast` | differs at token 24 | differs at token 8 |

Contraction lets the compiler round a multiply and an add once instead of twice.
It changed logits from the first step. Keep `-ffp-contract=off` when results need
to be repeated. The `release` profile sets it. This changes nothing on plain
x86_64 builds. On an arm64 Mac, Qwen3-0.6B speed did not change beyond noise.

## Limits

- The match across systems was tested with greedy decoding and an F32 cache.
  Sampling, and the last few scores with F16 and Q8 caches, still use the system
  exponential.
- GPU runs were not tested.
- `run --receipt` covers plain and sampled generation from an empty cache, with
  a model in one file. It refuses drafts, prompt lookup, constrained output,
  loaded caches and YaRN overrides.
- An existing receipt is never replaced.
- Hashing the model and the logits takes extra time.

Library callers use `ft_receipt_begin`, the `receipt` argument of
`ft_generate_sampled_ref`, `ft_receipt_write`, `ft_receipt_read`,
`ft_receipt_replay` and `ft_receipt_compare`. The reader treats the file as
untrusted. Check the model digest before replaying, as the command does.
