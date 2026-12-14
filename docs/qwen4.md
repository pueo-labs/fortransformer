# Qwen4 text layout and per-layer embedding check

This development example checks one single-file BF16 profile of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on the
[Gorgon Halo host](gorgon-halo.md#december-model-baseline). It takes
zero to three text token IDs, oldest first. The last ID is current.
Without IDs it stops after structural validation.

```sh
fpm run --example inspect_qwen4 -- "$model" 1 2 3
```

The normal loader still returns `UNSUPPORTED` for `qwen4exp`.
The example performs no generation. It does not evaluate vision,
speculative heads or a tokenizer. It checks the dimensions of the token
and type arrays but cannot authenticate their contents. Use a trusted
file and verify its identity separately. Other conversions, including
split files, quantized weights, alternate packing and tied embeddings,
can be valid elsewhere and outside this deliberately narrow profile.

## Tensor contract

The [implementation](../src/format/ft_qwen4_layout.f90) follows the
[pinned text model](https://github.com/ggml-org/llama.cpp/blob/6606b17dd38199a6320ea788536ab14007ebe60c/src/models/qwen4exp.cpp).
The generic GGUF inspector first rejects duplicate names, invalid
alignment, truncation and overlapping spans. Then the profile checks
scalar metadata, typed per-layer arrays, PLE parameters and each expected
name, rank, dimensions, element count, wire type and byte size. Weight
payloads stay on disk during this check. Dimensions below are in GGUF
order, with contiguous input channels first.

| Group | Layout |
|---|---|
| Global | Six tensors. Input and output matrices each 2048 by 248320. Four residual streams, head norm length 8192 and low-rank projections through 256. The per-layer table is described below. |
| Every block | Fourteen tensors including two sets of residual stream weights, 2048 by 256 routing, three BF16 expert banks with 256 experts each, and a gated shared expert. Expert intermediate width 512, eight experts selected. |
| Recurrent blocks | Thirty blocks, seven extra tensors each. Packed input and gate 2048 by 12288, convolution 4 by 8192, 16 groups, 32 value heads of width 128. |
| Sparse attention | Every fourth block starting at zero-based block 3, ten extra tensors each. Sixteen query heads and two KV heads of width 256. Four index heads of width 128, compression ratio 4 and budget 2048. The rotary width is 64 with sections 11, 11, 10, 0. |
| Per-layer embedding | Block 1 alone adds six tensors for key, value, three norms and causal convolution. |

That gives 6 + 40 x 14 + 30 x 7 + 10 x 10 + 6 = **882 tensors**.
The measured file was 111,092,612,832 bytes with 111,081,607,680
tensor bytes. Just the three routed expert banks across all layers
account for 64,424,509,440 bytes. A future reader should measure the
cost of loading active experts alongside retaining them in memory.

## Text IDs to rows

The per-layer table starts at absolute byte 1,084,779,744 in this file.
Its 160,003,584 rows of 128 BF16 numbers occupy 40,960,917,504 bytes.
The 16 contiguous head ranges cover 160,003,086 rows. The final 498
padded rows are unreachable. The code uses the inspected file offset.

1. Use at most two predecessors from the same sequence. Missing history
   is filled with PLE boundary ID 248044. A preceding boundary also
   clears older history. A boundary in the current position still
   sees its predecessors. The tokenizer EOS is a different ID.
2. Multiply current and prior IDs by the corresponding checked constants
   and combine by bitwise XOR. Heads 1 through 8 use two terms and heads
   9 through 16 use three. The largest possible product is
   248319 x 23703573157769, below the maximum signed int64 value. XOR
   preserves a clear sign bit. For each head take the remainder by the
   head's bucket count and add its zero-based offset.
3. Gather the 16 rows via bounded stream slices and convert BF16 to
   binary32. The logical payload is 4096 bytes. Stream buffering, OS
   read-ahead and page caching can increase physical traffic. No
   multi-gigabyte allocation is needed for the table.

### Measured checks

On 14 December 2026 the Fortran example agreed for all 64 row IDs with
an independent arbitrary-precision integer calculation. Positioned
reads of 256 bytes at table offset + 256 x row, concatenated in head
order and hashed separately with sha256sum, matched the example.

| Input IDs | SHA-256 of the 4096 raw bytes |
|---|---|
| 1 2 3 | `67bdac55124497770fcfa6e5a38c19e0dbbea2e27d6080730181c47bfd3d7a25` |
| 248319 | `98de9a79ee5b18d416666908123a8e5a660217c1ce5894d68492476a639c4bf1` |
| 543 248044 1234 | `6023dc280f6a0386466ea9059c110afbcf0fc4be6ef1f53abb9a08e8ea79a7b4` |
| 1 2 248044 | `f43f6a035ab13b5768982a81015139926d4273dad549675f0c221661884a5e70` |

These checks establish the row lookup and wire bytes. Remaining
[model work](https://github.com/pueo-labs/fortransformer/issues/89)
includes tokenizer and position parity, the embedding gate and
convolution, residual mixing, recurrent state, sparse key selection,
expert routing, cache lifecycle and full logit comparisons. The
[offline tests](../test/test_qwen4.f90) use synthetic directories and
a 4096-byte scratch file.
