# Standalone MAGMA LARFB reference

Build on Linux with an NVIDIA GPU, CUDA Toolkit, CMake, Make, a C++17 compiler with OpenMP, OpenBLAS development files, Python 3, curl and sha256sum. Use a dedicated work directory for the upstream source, build and executable.

```sh
CUDA_HOME=/usr/local/cuda ARCH=80 JOBS=8 tools/reference/build.sh /tmp/t4a-magma-ref
python3 tools/reference/smoke.py /tmp/t4a-magma-ref/runner
```

The build verifies the archive digest for [MAGMA v2.10.0 at 752e63c](https://github.com/icl-utk-edu/magma/tree/752e63cfb102e5de7e31cb9f2e35db7ed0842be4), generates the precision variants and builds upstream's static dense library. Only the oracle executable links it. Keep the upstream COPYRIGHT and relevant notices with any redistributed build. A fresh directory avoids reusing a stale CMake cache across toolkits.

## Protocol

```sh
runner SIDE OP m n k batches pad offset input.bin output.bin
```

Use L or R for SIDE and N or H for OP. Counts are non-negative decimal integers. Use a Linux little-endian 64-bit host. Both files consist of interleaved real and imaginary IEEE binary64 pairs, without headers. All batches for a role precede the next role.

| Role | Rows × columns |
| --- | --- |
| V | m × k on the left, n × k on the right |
| T | k × k |
| C | m × n |
| W | k × n on the left, m × k on the right |
| W2 | m × k if m ≤ n, k × n otherwise |

Each batch spans offset + (rows + pad) × columns + 8 complex elements. Store column-major data at the offset within each batch. Materialize all entries of V and T, including structural zeros. The runner requires a complete input including scratch and guards. It passes pre-offset device pointers and zero index arguments. The pinned [internal function](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zlarfb_gemm_batched.cpp#L38-L45) computes packed scratch strides internally even though its signature accepts ldwork and ldworkvt. The runner packs W and W2, checks untouched regions bytewise after execution, then scatters both results back into the padded file layout.

Nonempty calls use device zero and MagmaForward with MagmaColumnwise. Host-to-device copies finish before submission. The runner synchronizes the MAGMA CUDA stream before downloading and records the hardware and runtime versions on stderr. Zero dimensions or batch count pass the input through unchanged without calling MAGMA. These cases exercise the harness only. A nonzero exit status indicates an invalid fixture, runtime error or guard mismatch. Always check status before reading the output. This protocol checks numerical behavior and excludes performance measurements.
