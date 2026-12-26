#!/usr/bin/env bash
set -euo pipefail
mkdir -p build
cd build
cmake .. -DSOC_VERSION=Ascend910B3 -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
cp -f c2a_ext*.so ..
cp -f lib/libc2a_kernels.so ..
