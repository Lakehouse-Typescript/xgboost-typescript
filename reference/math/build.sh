#!/bin/bash
# Builds math.so from the math functions of V8 in Node.js 22, which `src/math/double.ts` follows.
set -euo pipefail
cd "$(dirname "$0")"
version=12.4.254.21
curl -fsSL "https://raw.githubusercontent.com/v8/v8/$version/src/base/ieee754.cc" |
  sed -E 's|#include "src/base/ieee754.h"|#include "prelude.h"|; /#include "src\/base\//d' > ieee754.cc
g++ -std=c++17 -O2 -ffp-contract=off -fno-builtin -shared -fPIC -o math.so math.cc
