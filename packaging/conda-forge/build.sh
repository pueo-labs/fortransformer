#!/usr/bin/env bash
set -euo pipefail

# Use the activated compiler and archiver, including their target prefixes.
export FPM_FC="${FC:?missing Fortran compiler}"
export FPM_AR="${AR:?missing archiver}"

fpm test
fpm install --profile release --prefix "$PREFIX" --flag "${FFLAGS:-}" --link-flag "${LDFLAGS:-}"
