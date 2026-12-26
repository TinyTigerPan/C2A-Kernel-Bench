#!/usr/bin/env bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p build
cd build
cmake .. -DRUN_MODE=npu -DSOC_VERSION=Ascend910B3
cmake --build . -j"$(nproc)"
cp -f lib/libc2a_kernels.so .. 2>/dev/null || cp -f libc2a_kernels.so ..
cp -f c2a_ext*.so ..
echo "Build succeeded."
