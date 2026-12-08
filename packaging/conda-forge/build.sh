#!/usr/bin/env bash
set -euo pipefail

fpm test
rm -rf build
fpm install --profile release --prefix "${PREFIX}"
