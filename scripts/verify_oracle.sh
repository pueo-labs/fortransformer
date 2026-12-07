#!/usr/bin/env bash
# Opt-in Linux development-time oracle verification script (Issues #5, #6, #7, #8, #11).
# Never shipped or required by fpm build / fpm test / fpm run.
# Builds pinned llama.cpp b13043 (6606b17dd38199a6320ea788536ab14007ebe60c) in the
# R2 x86-64 baseline configuration (Issue #18) and checks local GGUF fixtures.

set -euo pipefail

LLAMA_COMMIT="6606b17dd38199a6320ea788536ab14007ebe60c"
WORK_DIR="${FT_ORACLE_DIR:-/tmp/ft_oracle}"
MODEL_PATH="${1:-}"

echo "=== fortransformer Linux R2 Oracle Verification ==="
echo "Pinned llama.cpp commit: ${LLAMA_COMMIT}"
echo "Work dir: ${WORK_DIR}"

mkdir -p "${WORK_DIR}"

# 1. Build fortransformer in reference and release modes
echo "=== Building fortransformer ==="
fpm build --profile reference
fpm build

# 2. Clone and build pinned llama.cpp R2 (x86-64 baseline, no AVX/FMA/BMI2/BLAS)
if [ ! -d "${WORK_DIR}/llama.cpp/.git" ]; then
  git clone --no-checkout https://github.com/ggml-org/llama.cpp.git "${WORK_DIR}/llama.cpp"
fi
git -C "${WORK_DIR}/llama.cpp" fetch --depth 1 origin "${LLAMA_COMMIT}" || true
git -C "${WORK_DIR}/llama.cpp" checkout "${LLAMA_COMMIT}"

echo "=== Recording compiler and target SIMD macros (Issue #18) ==="
c++ --version | head -n 1
c++ -march=x86-64 -dM -E - < /dev/null | grep -E '__SSE2__|__AVX__|__FMA__|__BMI2__' | sort || true

cmake -S "${WORK_DIR}/llama.cpp" -B "${WORK_DIR}/build-r2" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-march=x86-64 -ffp-contract=off" \
  -DCMAKE_CXX_FLAGS="-march=x86-64 -ffp-contract=off" \
  -DGGML_NATIVE=OFF \
  -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF \
  -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF \
  -DGGML_OPENMP=OFF -DGGML_BLAS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON

cmake --build "${WORK_DIR}/build-r2" --target llama-tokenize llama-eval-callback llama-perplexity llama-bench -j"$(nproc)"

# 3. If a local GGUF model path was supplied, run side-by-side info, tokenize, run and bench
if [ -n "${MODEL_PATH}" ]; then
  if [ ! -f "${MODEL_PATH}" ]; then
    echo "error: model file not found: ${MODEL_PATH}" >&2
    exit 1
  fi
  echo "=== SHA-256 of fixture ==="
  sha256sum "${MODEL_PATH}"

  echo "=== Wave 1: fortransformer info ==="
  fpm run -- info "${MODEL_PATH}"

  echo "=== Wave 2: fortransformer tokenize vs llama-tokenize ==="
  fpm run -- tokenize "${MODEL_PATH}" "Once upon a time"
  "${WORK_DIR}/build-r2/bin/llama-tokenize" -m "${MODEL_PATH}" -p "Once upon a time" --ids

  echo "=== Wave 3/4/7: fortransformer run --trace ==="
  fpm run -- run --max-tokens 16 --trace "${MODEL_PATH}" "Once upon a time"

  echo "=== Wave 8: fortransformer bench --opt vs llama-bench (-t 1 -fa 0) ==="
  fpm run -- bench --pp 16 --tg 16 --reps 5 --opt "${MODEL_PATH}"
  "${WORK_DIR}/build-r2/bin/llama-bench" -m "${MODEL_PATH}" -t 1 -fa 0 -p 16 -n 16 -r 5
else
  echo "Oracle R2 built successfully in ${WORK_DIR}/build-r2/bin."
  echo "Re-run with a local GGUF path: scripts/verify_oracle.sh /path/to/model.gguf"
fi
