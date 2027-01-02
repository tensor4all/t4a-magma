# Comparing columnwise ZLARFB on CUDA

The [Python test](../tools/compare_larfb.py) generates identical fixtures for two executables. The [C++ oracle](../tools/reference/runner.cpp) links [MAGMA 2.10.0](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zlarfb_gemm_batched.cpp#L16-L165) in a separate process. The [Rust test caller](../tools/cuda/runner.rs) builds the repository's actual schedule with rustc and supplies the stream, cuBLAS handle, pointer arrays and storage. The Rust library needs neither CUDA nor MAGMA to build.

## CUDA and ROCm boundary

Both backends should use the same [Rust schedule](../src/zlarfb_gemm_batched.rs), matrix roles, layout and guard checks, failure injection at each of the three GEMM submissions, and Python numerical oracle. Keep stream and allocation APIs, BLAS enum conversion and calls to cuBLAS or hipBLAS/rocBLAS in thin backend adapters. The current adapter runs on CUDA. Validate HIP separately with the same fixtures.

For future device kernels, maintain one source and isolate target-specific code where warp or wavefront behavior requires it.

## Run

Use a little-endian Linux CUDA host with a working GPU, CMake, Make, curl, OpenBLAS development files, a C++17 compiler with OpenMP, Rust and Python 3. Use a clean build directory. Building the full upstream static library can take several minutes. From the checkout root on the GPU host run

```sh
work=$(mktemp -d)
export CUDA_HOME=/usr/local/cuda
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
ARCH=80 JOBS=8 bash tools/reference/build.sh "$work/reference"
sh tools/cuda/build.sh "$work/adapter"
python3 tools/compare_larfb.py "$work/reference/runner" "$work/adapter"
```

ARCH=80 targets A100. Limit device visibility externally if needed. Both processes use device zero. Synchronization occurs after submission on the selected stream and before checking results or freeing storage, including when a later Rust submission fails. Host copies and process startup are outside any performance comparison. These tests measure correctness only.

## Cases and oracle

For each side and operation the suite uses shapes (m,n,k) of (3,5,2), (7,4,3), (4,4,4), (33,35,8) and (1,1,1), with one to three batches, offsets from 0 to 7 and padding from 0 to 5. V has explicit zeros above the diagonal and unit diagonal. The first batch builds a triangular WY factor from unitary elementary reflectors and checks preservation of the Frobenius norm. Additional batches use general triangular T and include C columns scaled over twelve orders of magnitude.

Python explicitly forms H = I − V T Vᴴ, applies H or Hᴴ to C, and checks each runner independently. C, W and W2 are also compared between runners. Each element must satisfy |x − y| / max(1, |y|) ≤ 2 × 10⁻¹². Nonfinite errors, changed V or T, modified guards and incorrect file lengths fail the test. Four empty cases check runner quick returns only. The Rust crate tests cover the schedule's own empty return.

The harness injects a failure before each of the three Rust submissions. It requires a nonzero exit, the expected error and no output. Each runner must also reject a truncated fixture and an out-of-range dimension.

## Fixture layout

Both commands take `SIDE OP m n k batch pad offset input.bin output.bin`. SIDE is L or R and OP is N or H. Files contain interleaved real/imaginary little-endian f64 pairs in role order V, T, C, W, W2. All batches of one role are contiguous. Each column-major matrix has `ld = rows + pad`, starts after `offset` complex entries, and occupies a slot of `offset + ld * cols + 8` entries.

| Role | Left | Right |
| --- | --- | --- |
| V | m × k | n × k |
| T | k × k | k × k |
| C | m × n | m × n |
| W | k × n | m × k |
| W2 | m × k if m ≤ n, otherwise k × n | same |

Upstream computes packed scratch strides internally despite accepting leading dimensions. The reference runner packs W and W2 on upload, verifies device guards and scatters to the padded wire format on return. The Rust adapter uses the padded scratch leading dimensions directly.

## A100 validation

Tested on primerose with an NVIDIA A100 80GB PCIe, driver 580.178.04, CUDA runtime 12060, driver API 13000, cuBLAS 120604 and /usr/local/cuda/bin/nvcc 12.6.85. Both processes used the same GPU. All 20 nonempty cases, four empty quick returns, three injected failures and four invalid-input checks passed. Compute Sanitizer memcheck reported zero errors for the Rust adapter on R H 7 4 3 2 3 1.

| Comparison | Maximum scaled error |
| --- | ---: |
| Rust C vs explicit H | 7.745e-15 |
| MAGMA C vs explicit H | 7.745e-15 |
| Rust vs MAGMA C | 4.003e-16 |
| Rust vs MAGMA W | 1.679e-16 |
| Rust vs MAGMA W2 | 0 |

### Rowwise investigation

Rowwise storage remains unsupported. For an isolated test, use the same upstream runner with only MagmaColumnwise changed to MagmaRowwise. For each side and operation call make_case with m = n = k = 4, batch = 1, pad = offset = 0. Replace the first 16 complex entries (V) by the column-major serialization of Vᴴ. Keep the original expected C. Square dimensions avoid rectangular read hazards.

Maximum absolute C errors were 4.708 (left N), 4.431 (left H), 5.55e-16 (right N) and 3.38e-16 (right H). In the [first left GEMM](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zlarfb_gemm_batched.cpp#L56-L78) the flags become (ConjTrans, ConjTrans) for rowwise storage. With stored U = Vᴴ the desired first product is U C. The [first right GEMM](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zlarfb_gemm_batched.cpp#L121-L127) instead keeps C untransposed. One square test does not establish general right-side support.
