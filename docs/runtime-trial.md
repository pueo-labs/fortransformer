# One local decision on Gorgon Halo

14 December 2026, Wave 38. See the [1.2.0 replay](attention-tiles.md#before-and-after) for the updated Fortran timings.

On this CPU, llama.cpp and Ollama handled a queue
of related questions faster than the embedded Fortran engine. With
the same prefix reuse and F16 cache, median time to a decision was
36, 36 and 84 ms respectively. The Fortran path is useful when the
application already owns the data and needs a local library. When
the operation is known, call it directly. The Fortran routine computed
all three statistics on a million samples in **5.12 ms** (median).

The largest practical risk here is choosing the wrong operation.
All three systems selected absolute peak for "Find the largest
positive sample" in the matched prefix run. On this signal that
would give 3 instead of 1. Another question requested the RMS for
an unspecified interval. A program should require the interval
before granting access to the operation.

## One-token decisions

[Raw measurements](runtime-trial.csv) contain 36 rows per configuration.
The [Fortran driver](../example/measure_routing.f90) tests 18 requests
twice, remapping mean, RMS, absolute peak and decline from ABCD to
CDAB. Nine requests per order require a decline. We [froze the cases
and scoring key](https://github.com/pueo-labs/fortransformer/commit/091d6a9)
before running the comparison. Only the instructions, label examples
and request went to each model. No tool ran on the model's authority.

| Runtime | Mode | Right /36 | Wrong calls | Missed calls | Declines /18 | p50 ms | p95 ms | Right/s | Reused IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ft-f16 | fresh | 24 | 10 | 2 | 8/18 | 483.77 | 516.58 | 1.37 | 0 |
| ft-f16 | prefix | 24 | 10 | 2 | 8/18 | 83.84 | 417.63 | 6.50 | 3623 |
| cpp-f16 | fresh | 24 | 9 | 3 | 9/18 | 141.73 | 176.46 | 4.60 | 0 |
| cpp-f16 | prefix | 26 | 8 | 2 | 10/18 | 35.95 | 122.20 | 17.77 | 3623 |
| ft-f32 | fresh | 24 | 10 | 2 | 8/18 | 472.72 | 499.09 | 1.41 | 0 |
| ft-f32 | prefix | 24 | 10 | 2 | 8/18 | 81.43 | 407.82 | 6.68 | 3623 |
| cpp-auto | fresh | 25 | 8 | 3 | 10/18 | 117.88 | 133.12 | 5.82 | 0 |
| cpp-auto | prefix | 24 | 9 | 3 | 9/18 | 30.95 | 115.47 | 18.07 | 3623 |
| oll-f16 | prefix | 26 | 8 | 2 | 10/18 | 36.30 | 117.15 | 15.59 | 3623 |
| oll-auto | prefix | 24 | 9 | 3 | 9/18 | 31.29 | 103.33 | 15.97 | 3623 |
| oll-f16 | start | 26 | 8 | 2 | 10/18 | 36.16 | 116.12 | 10.32 | 3623 |
| oll-f16 | reload | 24 | 9 | 3 | 9/18 | 1026.82 | 1143.18 | 0.64 | 0 |

- **ft** is fortransformer, **cpp** is llama.cpp and **oll** is Ollama.
  The primary runs used F16 KV and disabled flash attention on both
  servers. Additional settings were F32 KV for Fortran and automatic
  flash attention selection with F16 KV for each server.
- **fresh** recomputes every prompt on a loaded model. **prefix** starts
  with an empty slot on a loaded model, then reuses matching leading IDs.
  **start** includes the initial model load then keeps the slot.
  **reload** unloads after each request. File system caches stayed warm.
  Ollama reload includes startup costs and is unsuitable as a direct
  comparison with fresh. No resident cache-off control was used for Ollama.
- A wrong call selects an incorrect operation, including an operation
  when a decline is required. A missed call declines a supported request.
  Any out-of-menu token would be recorded as `?` and score zero. Every
  response here was a single A, B, C or D. Declines count correct refusals.
  Right/s divides all correct decisions by summed wall seconds. Percentiles
  use nearest ranks 18 and 35. Each row is one ordered traversal on a
  shared host. Paired prompts are correlated. Small differences in either
  speed or accuracy should be retested on independent workloads.
- Fortran matched every bit of 5,469,696 logits on fresh vs prefix
  replay with F16 KV. Yet simply changing the label assignment changed
  its semantic answer on 2 of 18 questions. In the matched llama.cpp
  run the fresh and prefix answers differed on cases 28 and 34.
  Reproducible computation and reliable tool choice need separate tests.

## What the clocks measured

The Fortran clock covers prompt preparation, tokenization, prefix
comparison, prefill and full-vocabulary argmax. It excludes loading
(675.77 ms once), checking, output and the independent numerical call.
Median prefill was 482.89 ms fresh and 82.94 ms with reuse.
`ft_sci_signal_stats` ran once per request on 2^20 binary64 samples,
repeating (-3, 1, 1, 1). All 72 F16-run checks passed for mean 0,
RMS sqrt(3) and absolute peak 3. Direct computation assumes the caller
already knows which quantity is wanted.

For the servers, wall time is curl's `time_total` for a loopback
nonstreaming request through the complete one-token response, excluding
shell startup and JSON preparation. This is a proxy for first-token
latency. llama.cpp took about 581 ms from launch to health check
(50 ms polling). Its median prompt counters were 140.43 and 34.70 ms.
The remaining median wall time was 1.30 and 1.25 ms including all
unaccounted server and client work. Ollama reported 32.26 ms median
prompt time on the preloaded prefix run. Median wall time minus
its reported total was 0.49 ms. Median reload cost was 799.65 ms.
The CSV records service, load and eval durations where reported.
The first Ollama start took 1,001 ms, outside the p95 by construction.

## Longer prompts and generation

The raw prompt is the numbers 100 through 227 with a single space
before each number. The model continues the sequence greedily. This
repetitive task measures throughput. It tells us little about dialogue.
Context 1024, no prefix reuse, F16 KV, first trial discarded, three
measurements in order. Prompt rates use 512 IDs and median duration.

| Runtime | Prompt ms | Tokens/s | Generation ms |
|---|---|---:|---|
| Fortran | 2751.03, 2786.63, 2790.15 | 183.73 | 2441.20, 2392.99, 2388.70 |
| llama.cpp | 527.65, 535.78, 530.52 | 965.09 | 1727.99, 1711.60, 1712.40 |
| Ollama | 513.81, 594.93, 598.19 | 860.60 | 1675.11, 1682.19, 1683.12 |

Fortran and llama.cpp returned identical 129 IDs, one from the prompt
and 128 further forward passes (53.49 vs 74.75 steps/s). Fortran
includes finiteness and argmax checks. Ollama returned the same text
as llama.cpp and reported 129 eval tokens. We give its eval duration
as reported since the API counts differ. Each Ollama trial reloaded
the model. The table excludes load time for all three.

## Reproduction

Use [MCP Dispatch 1.7B Q4_K_M](gorgon-halo.md#model-identities),
SHA-256 `ac7d14b22b92630f6cfde261490a2109432ccc76e066788650059af3151d77cb`.
The [native amdflang flags](inference-comparison.md#reproduction)
on the Ryzen AI Max+ PRO 495 apply here. Pin each runtime separately
to CPUs 0 through 15 with 16 threads, one slot, CPU only. Keep 512
positions for routing. The network clients used for measurement are
external to the project. CI uses a tiny synthetic fixture offline.

```sh
export OMP_DYNAMIC=false OMP_NUM_THREADS=16
taskset -c 0-15 fpm run --example measure_routing --compiler amdflang \
  --flag "$flags" --link-flag "-fopenmp" -- "$model" > trial.jsonl
```

Add `--kv-f32` for the control or `--long` for the continuation.
The driver emits the rendered ChatML prompt with thinking disabled
and the input IDs. Use the JSON prompt field verbatim. No extra
template, BOS, system text, grammar or label restriction. For a
continuation change the server context to 1024 and request 129 tokens.

1. [llama.cpp b13043](https://github.com/ggml-org/llama.cpp/releases/tag/b13043),
   Ubuntu x64 CPU archive SHA-256
   `97afa2b9ca26cbec258f5dccd9f1dc05a0d3ec2b498fef13df67a8ab12a16831`.
   Use [llama-server](https://github.com/ggml-org/llama.cpp/blob/b13043/tools/server/README.md)
   with `-c 512 -t 16 -tb 16 -np 1 -ngl 0 -fa off -ctk f16 -ctv f16 --cache-ram 0 --no-warmup --no-webui`.
   Check `/tokenize` with add_special false and parse_special true.
   Use `/completion` with n_predict 1, temperature 0, seed 42, stream false,
   id_slot 0 and return_tokens true. Enable cache_prompt only after the
   first request of pass two. Repeat with `-fa auto` for the control.
2. [Ollama v0.40.22](https://github.com/ollama/ollama/releases/tag/v0.40.22),
   Linux amd64 archive SHA-256
   `6145ff43ff5238ad5ff4ddec271f45ab87e6f068dd6be8c288b95417e78c4bc2`.
   [Import the local GGUF](https://docs.ollama.com/import) using
   `FROM ./dispatch.gguf` and verify the stored weight digest.
   Set OLLAMA_NO_CLOUD=1, OLLAMA_NUM_PARALLEL=1, OLLAMA_KV_CACHE_TYPE=f16
   and OLLAMA_FLASH_ATTENTION=false. Unset the last for auto.
   Use [generate](https://docs.ollama.com/api/generate) with raw true,
   stream false and options num_ctx 512, num_gpu 0, num_thread 16,
   num_predict 1, temperature 0, repeat_penalty 1 and seed 42.
   Use keep_alive 300 for reuse, 0 for reload. For the preloaded
   runs issue an empty load request with matching context first.

All 4,486 input IDs matched llama.cpp tokenization. Both servers
matched Fortran's per-request prefix lengths. For Ollama cross-check
`prompt_eval_count` against full lengths and read `cached n_tokens`
from the runner logs. The second request reported 124 prompt tokens
with 106 reused and 18 newly evaluated. We verified Ollama lengths,
but the raw response did not expose the input ID sequence.
