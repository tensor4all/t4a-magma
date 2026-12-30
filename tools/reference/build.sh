#!/usr/bin/env bash
# Isolated MAGMA v2.10.0 CUDA oracle. Run on a Linux CUDA host.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
: "${CUDA_HOME:=/usr/local/cuda}"
: "${ARCH:=80}"
: "${JOBS:=8}"
revision=752e63cfb102e5de7e31cb9f2e35db7ed0842be4
sha256=a5159bac49bc9161f89cab5b71bae7c9852ac7e9d635f5f7590698e83598c176
mkdir -p "${1:?provide a dedicated build directory}"
cd "$1"
if [[ ! -e magma.tar.gz ]]; then
    curl --fail --location --retry 2 "https://codeload.github.com/icl-utk-edu/magma/tar.gz/$revision" -o magma.tar.gz.tmp
    mv magma.tar.gz.tmp magma.tar.gz
fi
echo "$sha256  magma.tar.gz" | sha256sum --check
mkdir -p magma
tar xf magma.tar.gz --strip-components=1 -C magma
make -C magma -j"$JOBS" generate BACKEND=cuda GPU_TARGET="sm_$ARCH"
cmake -S magma -B cuda-build -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" -DMAGMA_ENABLE_CUDA=ON -DGPU_TARGET="sm_$ARCH" \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DUSE_FORTRAN=OFF -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_BUILD_TYPE=Release
cmake --build cuda-build --target magma -j"$JOBS"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -fopenmp -DADD_ \
    -Icuda-build/include -Imagma/include -I"$CUDA_HOME/include" \
    "$source_dir/runner.cpp" cuda-build/lib/libmagma.a \
    -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" \
    -lcublas -lcusparse -lcudart -lopenblas -o runner
