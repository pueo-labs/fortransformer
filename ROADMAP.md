# Roadmap

Waves of work, in order. Each wave has an exit criterion: a thing you can run or measure, not a feeling. A wave is not done until its criterion is met and written down in the repo.

Everything here is a plan, not a promise. Model files are never committed.

## Wave 0: scaffold (this commit)

- fpm project, hello-world app, one smoke test (including an `access="stream"` round trip), CI that builds and tests.

**Exit:** `fpm build` and `fpm test` pass in CI on the Linux runner.

## Wave 1: read the file

- Parse the GGUF header, metadata key/value pairs and tensor table using only unformatted stream reads.
- Handle little-endian fixed-width integers and floats explicitly and test the byte order, since the standard has no memory-mapping.
- Print a model summary (architecture, layer count, vocabulary size, tensor names, shapes and types).

**Exit:** the summary for two small public models matches the output of an independent reference GGUF dump tool, field for field, and a truncated or corrupt file fails with a clear error instead of a crash.

## Wave 2: the math

- RMSNorm, softmax, RoPE, SiLU, and matmul and matvec in F32, written as whole-array Fortran.
- Unit tests against hand-computed and independently generated values.
- First timing of the matvec kernel in GFLOP/s on one core.

**Exit:** every kernel matches reference values within a stated tolerance, and the one-core matvec number is recorded in `docs/benchmarks.md` with the machine description and compiler flags.

## Wave 3: one model, end to end

- BPE tokenizer read from the model file's own vocabulary.
- One decoder-only architecture (Llama-style: grouped-query attention, RoPE, SwiGLU) in F32 or F16, with a KV cache.
- Greedy decoding only.

**Exit:** for three fixed prompts and 64 tokens each, the generated token ids are identical to llama.cpp's greedy output on the same model file, and the test runs in CI from a small model fetched outside the repo.

## Wave 4: sampling

- Seeded random number generator, temperature, top-k, top-p, min-p, repetition penalty.
- Prompt in, streamed text out, stop on end-of-sequence.

**Exit:** the same seed gives byte-identical output across two runs and two compilers, and sampler unit tests check the filtered distributions against exact expected values.

## Wave 5: speed

- Quantized weights read directly from the file (Q8_0 first, then Q4_0), dequantized inside the dot-product loop.
- Multi-core with `do concurrent`, then coarrays, compared against each other.
- Cache-friendly layouts and blocking, measured one change at a time.

**Exit:** `docs/benchmarks.md` reports prompt and decode tokens per second for at least two models, as a share of llama.cpp's numbers on the same CPU-only machine, same threads, pinned llama.cpp build, with run-to-run spread. The README quotes only numbers that table supports.

## Wave 6: other compilers and platforms

- Build and test with LLVM Flang and LFortran where they can.
- Linux, macOS and Windows runners.
- Document which compiler features were needed and which bugs were found.

**Exit:** a CI matrix where each compiler either passes `fpm test` or has a linked, written-up reason it cannot yet.

## Wave 7: more models

- Pick up other small open-weight architectures, one at a time, each with the same token-for-token check.

**Exit:** each added architecture passes the Wave 3 style comparison before it is listed as supported.

## Later, maybe

- Safetensors as a second input format.
- A state-space model (Mamba-style) next to the transformer, to see how the same Fortran array style handles it.
