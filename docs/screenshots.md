# Validation screenshots

Verified terminal output cards captured directly from CI runs on GCC 16.2.0 and fpm 0.14.0 (100% vector SVG, zero external dependencies).

## Wave 1: GGUF v3 binary inspector and offline CI checks

![fortransformer Wave 1 GGUF v3 inspector output](screenshots/wave1-gguf-info.svg)

![fortransformer Wave 1 offline tests and strict Fortran 2018 CI checks](screenshots/wave1-ci-checks.svg)

## Wave 2: UTF-8 and SentencePiece tokenizer

![fortransformer Wave 2 SentencePiece tokenizer output](screenshots/wave2-tokenizer.svg)

## Wave 3: F32 reference forward pass, GQA and parity report

![fortransformer Wave 3 F32 forward pass, GQA and parity checks](screenshots/wave3-forward-parity.svg)

## Wave 4: Binary16 codec and Q8_0 / Q4_0 quantized inference

![fortransformer Wave 4 binary16 codec and Q8_0/Q4_0 quantized inference](screenshots/wave4-quantized.svg)

## Wave 5: Byte-level BPE, NEOX RoPE, Qwen2 biases and ChatML / Llama-3

![fortransformer Wave 5 Byte-level BPE, NEOX RoPE, Qwen2 biases and ChatML](screenshots/wave5-bpe-qwen2.svg)

## Waves 6 and 7: F16/BF16 weights, F16 KV cache and K-quants (Q4_K, Q5_K, Q6_K, Q8_K)

![fortransformer Wave 6 and 7 F16/BF16 weights, F16 KV cache and K-quants](screenshots/wave7-kquants.svg)

## Wave 8: T2-verified optimized kernels and K18 benchmark / STREAM probe

![fortransformer Wave 8 T2-verified optimized kernels and K18 benchmark receipt](screenshots/wave8-opt-bench.svg)

## Waves 9, 11 and 12: Multi-core `do concurrent`, `xoshiro128**`, portable `exp` and reproducibility

![fortransformer Waves 9, 11 and 12 parallelism, sampling and reproducibility checks](screenshots/wave12-repro-full.svg)

## Wave 13: Real open-weight GGUF parity, QoL tokenizer tools, KL drift and multi-core `flang 23` scaling

![fortransformer Wave 13 real open-weight GGUF parity and tokenizer conformance](screenshots/wave13-real-models.svg)

![fortransformer Wave 13 K18 roofline, KL drift matrix and multi-core flang 23 scaling](screenshots/wave13-bench-compare.svg)

## Pure-Fortran Math/AI Workbench & Dec 2026 3.08B Model Validation

![fortransformer Math/AI workbench logit lens, diff, ppl, embed and Dec 2026 SmolLM3-3B parity](screenshots/phase-c-workbench.svg)

## Pure-Fortran Agentic ReAct Harness, Speculative Decoding & OLMo-2 Validation

![fortransformer pure-Fortran ReAct agent harness, 4/4 eval scorecard, speculative decoding and OLMo-2 validation](screenshots/phase-d-agent-harness.svg)

## Pure-Fortran Sparse MoE, MCP/A2A, CSR Ontology Graph, Post-Quantum Hashing & ASan/UBSan Audit

![fortransformer pure-Fortran Sparse MoE, MCP/A2A, CSR ontology graph, CNSA 2.0 SHA-512, FIPS 202 SHA3-512 and 27-suite ASan/UBSan audit](screenshots/phase-e-f-ecosystem.svg)

## Waves 15 through 18 (`v1.0.0-rc3`): PQC, Modern KV/Sampling, DeltaNet, Safetensors v1 & Multi-OS Release CI

![fortransformer v1.0.0-rc3 Wave 16-18 doctor, Safetensors v1 inspector, FIPS 205 PQC, Q8_0 KV, DeltaNet and Linux/macOS Release CI](screenshots/wave18-rc3-highlights.svg)

*(Waves 15 through 18 expanded the offline test suite to 31 suites across 77 audited files, adding L1-tiled K-quants, FIPS 205 `SLH-DSA` signatures, scientific tools, `Q8_0` KV cache, DRY/XTC/Top-N-Sigma/Typical-P/Mirostat v2, YaRN RoPE, Gated DeltaNet kernels, Safetensors v1 stream inspection, RTX 4090 GPU spike tables in [docs/benchmarks.md](benchmarks.md), and automated Linux x86_64 + macOS arm64 release builds.)*
