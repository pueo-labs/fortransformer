# GGUF v3 wire format and Wave 1 inspector contract

This document specifies the exact GGUF v3 binary format, byte-order detection rule, metadata value types, tensor block table, allocation bounds, split-file handling, and CLI output contract for Wave 1 (Issue [#5](https://github.com/pueo-labs/fortransformer/issues/5)).

All file reading uses standard Fortran 2018 unformatted stream I/O (`open(..., access="stream", form="unformatted")`). No `mmap`, no `iso_c_binding`, no vendor `convert=` specifier, and no `-funsigned`.

Reference specification: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md> and llama.cpp commit `6606b17dd38199a6320ea788536ab14007ebe60c` (tag `b13043`), `ggml/src/gguf.cpp`.

## 1. File layout

A GGUF v3 file consists of four contiguous sections:

1. **Header (24 bytes):**
   - `magic`: 4 bytes, ASCII `'G'`, `'G'`, `'U'`, `'F'` (`[71, 71, 85, 70]`) in file order.
   - `version`: `uint32` (4 bytes). Supported value is `3`.
   - `tensor_count`: `uint64` (8 bytes). Number of tensor entries in the tensor info table.
   - `metadata_kv_count`: `uint64` (8 bytes). Number of metadata key-value pairs.
2. **Metadata key-value section:** `metadata_kv_count` packed entries with no alignment padding between them. Each entry is:
   - `key`: GGUF string (`uint64` byte length `n` + `n` raw UTF-8 bytes, not null-terminated).
   - `value_type`: `uint32` enum in `0..12`.
   - `value`: payload determined by `value_type`.
3. **Tensor info table:** `tensor_count` packed entries with no alignment padding between them. Each entry is:
   - `name`: GGUF string (at most 64 bytes per spec).
   - `n_dims`: `uint32` (1 to 4).
   - `dims(1:n_dims)`: `n_dims` values of `uint64`, stored in file/ggml order (`dims(1)` is `ne[0]`, the contiguous axis).
   - `tensor_type`: `uint32` GGML type ID.
   - `offset`: `uint64` byte offset relative to the start of the tensor data section, required to be a multiple of `alignment`.
4. **Alignment padding and tensor data section:**
   - Let `header_end` be the byte offset immediately after the last tensor info entry (0-based).
   - Let `alignment` be the value of metadata key `general.alignment` (`uint32`), defaulting to `32` if absent. `alignment` must be a positive power of two (at least 1; reject 0 or non-power-of-two).
   - `data_offset = ((header_end + alignment - 1) / alignment) * alignment`.
   - Padding bytes `[header_end, data_offset)` are skipped (and checked to fit within `file_size`).
   - Raw tensor data lives in `[data_offset, file_size)`. For single-file GGUFs, the file-size identity holds: `data_offset + sum(aligned_tensor_spans) == file_size` (and on all three Wave 1-4 reference fixtures, `data_offset + sum(tensor_bytes) == file_size`, verified with `gguf-py` in [docs/math/05-cost.md](math/05-cost.md)).

## 2. Byte-order detection rule (explicit decision for Issue #5)

The GGUF specification states that big-endian files exist and that there is no dedicated endianness flag in the header. `fortransformer` resolves this with an explicit, deterministic rule applied to the first 8 raw bytes of the file:

1. **Magic check (bytes 1..4):** must equal the exact byte sequence `[71, 71, 85, 70]` (`'G'`, `'G'`, `'U'`, `'F'`). Any other sequence fails with `FT_ERR_FORMAT`.
2. **Version and file endianness check (bytes 5..8):**
   - `[3, 0, 0, 0]` -> **little-endian GGUF v3** (accepted).
   - `[0, 0, 0, 3]` -> **big-endian GGUF v3** (accepted).
   - `[2, 0, 0, 0]` or `[0, 0, 0, 2]` -> GGUF v2, rejected cleanly with `FT_ERR_UNSUPPORTED` (distinct from corruption).
   - `[1, 0, 0, 0]` or `[0, 0, 0, 1]` -> GGUF v1, rejected cleanly with `FT_ERR_UNSUPPORTED`.
   - Any other 4-byte pattern -> rejected cleanly with `FT_ERR_FORMAT`.
3. **Host endianness detection (portable standard Fortran):**
   - Determined at runtime via `host_is_little_endian = (transfer([1_int8, 0_int8, 0_int8, 0_int8], 0_int32) == 1_int32)`.
   - Multi-byte scalar reads byte-swap whenever `file_is_little_endian .neqv. host_is_little_endian`.
   - Multi-byte numeric fields (`int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, `real32`, `real64`) and multi-byte tensor elements (such as F32 weights or F16 scales) respect the detected file endianness; raw UTF-8 strings and single-byte fields (`int8`, `uint8`, `bool`, quantized nibble/int8 byte payloads) are never byte-swapped.

## 3. Unsigned-safe primitive decoding (K0)

Standard Fortran has no unsigned integer types. All decoding operates on an in-memory `integer(int8)` byte buffer loaded via stream I/O (never one `read` statement per token string):

- **Byte widening:** `u = iand(int(b, int32), 255_int32)` (tested over all 256 byte values `0..255`).
- **`uint8`:** stored in `int32` (`0..255`).
- **`uint16`:** assembled from 2 widened bytes into `int32` (`0..65535`).
- **`uint32`:** assembled from 4 widened bytes into `int64` (`0..4294967295_int64`).
- **`uint64`:** assembled from 8 widened bytes into `int64`; if the unsigned high bit (bit 63) is set (`val < 0_int64`), fail cleanly with `FT_ERR_LIMIT` when used as a count, length or offset. (For pure informational metadata values of type `UINT64`, keep raw bit pattern or report unsigned range safely.)
- **`real32` and `real64`:** assemble the byte-ordered 32-bit or 64-bit integer image in `int32`/`int64`, then convert via `transfer(bits, 0.0_real32)` or `transfer(bits, 0.0_real64)`.

## 4. Metadata value types (0..12)

| ID | GGUF Type | Wire Size | Fortran Storage | Notes |
|---|---|---|---|---|
| 0 | `UINT8` | 1 B | `int32` | Widen with `iand(..., 255)` |
| 1 | `INT8` | 1 B | `int8` | Direct |
| 2 | `UINT16` | 2 B | `int32` | Endian-aware |
| 3 | `INT16` | 2 B | `int16` | Endian-aware |
| 4 | `UINT32` | 4 B | `int64` | Endian-aware |
| 5 | `INT32` | 4 B | `int32` | Endian-aware |
| 6 | `FLOAT32` | 4 B | `real32` | Endian-aware `transfer` |
| 7 | `BOOL` | 1 B | `logical` | `0` = false, `1` = true; reject other byte values with `FT_ERR_FORMAT` |
| 8 | `STRING` | `8 + len` B | `character(len=:)` | `uint64` length + raw bytes (no NUL terminator) |
| 9 | `ARRAY` | `4 + 8 + payload` B | typed 1D array | `uint32` elem type + `uint64` count + elements |
| 10 | `UINT64` | 8 B | `int64` | Endian-aware; range-checked when used as size/count |
| 11 | `INT64` | 8 B | `int64` | Endian-aware |
| 12 | `FLOAT64` | 8 B | `real64` | Endian-aware `transfer` |

**Nested array policy:** Although the prose GGUF spec allows `ARRAY` of `ARRAY`, the pinned llama.cpp C reader explicitly rejects nested arrays (`ggml/src/gguf.cpp:531-557`). Wave 1 rejects nested arrays (`elem_type == 9`) cleanly with `FT_ERR_UNSUPPORTED` rather than recursing unboundedly. Any unknown `value_type` outside `0..12` fails cleanly with `FT_ERR_UNSUPPORTED`.

## 5. GGML tensor type table (single source of truth)

Every tensor byte-size computation in the inspector, loader and cost accounting comes from one table in `ft_gguf` (verified against `ggml/include/ggml.h:219-249` and `ggml/src/ggml-common.h` at commit `6606b17d`):

| Type ID | Name | Block Size `B` (elements) | Bytes per Block `b` | Wave Implemented for Compute |
|---|---|---|---|---|
| 0 | `F32` | 1 | 4 | Wave 3 |
| 1 | `F16` | 1 | 2 | Wave 4 (scales), Wave 6 (weights/KV) |
| 2 | `Q4_0` | 32 | 18 | Wave 4 |
| 3 | `Q4_1` | 32 | 20 | Inspector only (not yet scheduled) |
| 6 | `Q5_0` | 32 | 22 | Wave 7 (weights) |
| 7 | `Q5_1` | 32 | 24 | Wave 61 |
| 8 | `Q8_0` | 32 | 34 | Wave 4 (weights/activations), Wave 17 (KV cache) |
| 9 | `Q8_1` | 32 | 36 | Inspector only |
| 10 | `Q2_K` | 256 | 84 | Inspector only |
| 11 | `Q3_K` | 256 | 110 | Wave 61 |
| 12 | `Q4_K` | 256 | 144 | Wave 7 |
| 13 | `Q5_K` | 256 | 176 | Wave 7 |
| 14 | `Q6_K` | 256 | 210 | Wave 7 |
| 15 | `Q8_K` | 256 | 292 | Wave 7 (activations) |
| 20 | `IQ4_NL` | 32 | 18 | Wave 61 |
| 23 | `IQ4_XS` | 256 | 136 | Wave 61 |
| 30 | `BF16` | 1 | 2 | Wave 6 |

**Tensor byte-size rule:**
- `ne[0]` (`dims(1)`) must be divisible by `B` (except degenerate zero-element checks; any zero dimension is rejected with `FT_ERR_FORMAT`).
- Total elements `N = product(dims(1:n_dims))` computed in `int64` with overflow check before each multiplication.
- `n_bytes = (N / B) * b`, checked for `int64` overflow.
- Unknown type IDs fail cleanly with `FT_ERR_UNSUPPORTED` (distinct from truncation).

## 6. Bounds, allocation caps and validation

Before allocating memory or advancing the cursor, the parser enforces:

1. **Remaining-bytes check:** before reading any fixed field, string of length `L`, or array of `M` fixed-width elements, verify `L <= remaining_bytes` and `M * elem_size <= remaining_bytes`. Because `remaining_bytes <= file_size`, a truncated file with an absurd length or count (such as `2^62`) is rejected immediately with `FT_ERR_TRUNCATED` or `FT_ERR_LIMIT` without attempting allocation.
2. **Hard sanity caps (configurable, bounded defaults):**
   - `MAX_KEY_LEN = 65536` bytes
   - `MAX_TENSOR_NAME_LEN = 64` bytes (per GGUF spec)
   - `MAX_DIMS = 4`
   - `MAX_KV_COUNT = 1048576`
   - `MAX_TENSOR_COUNT = 1048576`
   - `MAX_HEADER_BUFFER_BYTES = 268435456` (256 MiB cap for metadata + tensor table scan; streaming fallback or clear `FT_ERR_LIMIT` if exceeded)
3. **Tensor span validation:**
   - Every tensor `offset` must satisfy `mod(offset, alignment) == 0`.
   - Every tensor span `[data_offset + offset, data_offset + offset + n_bytes)` must satisfy `data_offset + offset + n_bytes <= file_size`.
   - Duplicate tensor names and duplicate metadata keys are rejected with `FT_ERR_FORMAT`.
   - Overlapping tensor spans are detected after sorting tensor offsets and rejected with `FT_ERR_FORMAT`.

### What the model loader refuses

`info` reads any valid file. Loading a model is stricter, because leaving a part
out gives wrong text with no sign of it. The loader stops with an error for:

| Part of the file | Accepted |
|---|---|
| Tensors | Only names the engine uses for that architecture, in layers `0` to `block_count - 1` |
| `rope_freqs.weight` | Finite values of at least `1e-6` |
| `tokenizer.ggml.pre` | Names whose split rule is one of the seven below |
| `rope.scaling.type` | `none`, `linear` or `yarn` |

| Split rule | Names |
|---|---|
| Llama 3 | `llama3`, `llama-v3`, `llama-bpe`, `falcon3`, `falcon-h1`, `midm-2.0`, `jina-v5-nano`, `lfm2`, `dbrx`, `smaug-bpe` |
| Qwen2 | `qwen2`, `deepseek-r1-qwen`, `kormo`, `f2llmv2`, `domyn-edge`, `megrez`, `stablelm2`, `hunyuan`, `solar-open`, `grok-2` |
| Qwen3.5 | `qwen35`, `qwen35moe` |
| MiniCPM5 | `minicpm5` |
| Single digits | `smollm`, `starcoder`, `refact`, `command-r`, `codeshell`, `exaone`, `minerva-7b`, `mellum2` |
| GPT-2 | `gpt2`, `gpt-2`, `phi-2`, `gigachat`, `a.x-4.0`, `mellum`, `exaone4`, `mpt`, `olmo`, `jais`, `trillion`, `granite-docling` |

A file with `default` or no name uses the seventh rule, as llama.cpp does. It cuts
out punctuation, applies the GPT-2 rule, and cuts numbers into groups of three
digits. The model was probably trained with another rule, so its answers may be
worse than they could be.

Letters, marks, numbers and punctuation come from the Unicode 17.0.0 character
database (`src/format/ft_unicode.f90`).

A file without `bos_token_id` or `eos_token_id` gets the ids llama.cpp uses: 11
for `gpt2` vocabularies, and 1 and 2 for `llama` ones.

## 7. Split GGUF files

Multi-shard GGUFs carry three metadata keys (`src/llama-arch.cpp:419-421`):
- `split.no` (`uint16`): 0-based index of this shard (`0 <= split.no < split.count`).
- `split.count` (`uint16`): total number of shards (`>= 1`).
- `split.tensors.count` (`int32`): total tensor count across all shards.

Wave 1 rules for split files:
- Single-shard inspection (`fortransformer info part-00001-of-00003.gguf`) reports the shard's `split.no`, `split.count`, `split.tensors.count`, local `tensor_count`, and local tensor table.
- Split-set inspection locates sibling shards using the standard llama.cpp naming pattern `*-NNNNN-of-MMMMM.gguf` (1-based `split.no + 1` of `split.count`), verifies every shard matches `split.count` and `split.tensors.count`, verifies the sum of per-shard `tensor_count` equals `split.tensors.count`, and checks that tensor names are unique across the full split set.

## 8. `fortransformer info` output contract

`fortransformer info <model.gguf>` prints plain ASCII text fitting cleanly in 80 columns, matching `gguf_dump.py` field for field (when compared with normalized whitespace):

- File summary: path, file size (bytes), GGUF version, detected byte order (`little-endian` or `big-endian`), `general.alignment`, `data_offset`, `metadata_kv_count`, `tensor_count`, and split info (when present).
- Architecture & key hyperparameters: `general.architecture`, `general.name`, `context_length`, `embedding_length`, `block_count`, `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `rope.dimension_count`, `tokenizer.ggml.model`, vocabulary size (`len(tokenizer.ggml.tokens)`).
- Tensor table: one row per tensor in file order with index, name, `n_dims`, dimensions in **file/ggml order (`ne[0]` first, never reversed)**, GGML type name, byte size, relative offset (from `data_offset`), and absolute file offset (`data_offset + offset`).
- File-size accounting check: `data_offset + sum(tensor_bytes)` vs. `file_size`.

## 9. Wave 1 offline and oracle test matrix

1. **Offline Fortran tests (`fpm test`, zero external dependencies):**
   - K0 primitive unit tests over all 256 byte values (`0x00..0xFF`), sign boundaries (`0x7F`, `0x80`, `0xFF`, `2^31`, `2^32 - 1`), LE and BE round-trips for `int16`/`int32`/`int64`/`real32`/`real64`, negative `uint64` rejection.
   - Synthetic valid GGUF v3 files generated by `ft_fixture_gen` in both LE and BE covering all 13 metadata types (`0..12`), non-default alignment, asymmetric `[5, 3]` tensor, and split metadata.
   - Deterministic truncation tests cutting a valid synthetic GGUF at every field boundary (mid-magic, mid-version, mid-header, mid-key-len, mid-key, mid-val-type, mid-scalar, mid-array, mid-tensor-name, mid-dims, mid-padding, mid-tensor-data).
   - Malformed/adversarial tests: GGUF v2 (`FT_ERR_UNSUPPORTED`), bad magic (`FT_ERR_FORMAT`), nested array (`FT_ERR_UNSUPPORTED`), invalid `bool` byte (`2`), absurd `tensor_count` / `string_len`, `n_dims = 0` or `5`, non-aligned tensor offset, overlapping tensor spans, unknown GGML tensor type ID (`999`).
2. **Oracle parity tests (development-time, against pinned llama.cpp `gguf_dump.py`):**
   - `stories260K` F32 (and big-endian variant)
   - `stories15M` F32, Q8_0, Q4_0, big-endian variants, and 3-part split variant
   - Verify field-for-field agreement on metadata, shapes in `ne[0]` order, types, byte sizes and offsets, plus the file-size identity.
