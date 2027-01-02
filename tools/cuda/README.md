# LARFB CUDA test caller

On a little-endian Linux host with an NVIDIA device, Rust and the CUDA runtime and cuBLAS development libraries, run from the repository root

```sh
sh tools/cuda/build.sh /tmp/rust-larfb
python3 tools/compare_larfb.py /path/to/magma-reference /tmp/rust-larfb
```

This builds the repository's Rust schedule directly. Only the test caller links cudart and cuBLAS. Use CUDA_VISIBLE_DEVICES to select the device before starting the caller.

The runner accepts `L|R N|H m n k batch pad offset input.bin output.bin`. Both files store contiguous batches of V, T, C, W and W2 in order. Each matrix uses little-endian pairs of f64 (real, imaginary), an offset prefix, column-major storage with leading dimension rows + pad, and eight trailing guard elements. The offset and padding are in complex elements.

The caller owns one stream, a cuBLAS handle with default host scalar mode, five device allocations and their five device pointer arrays. Synchronous copies use the default stream, ordered with the blocking stream created by cudaStreamCreate. The three batched products use the same cuBLAS stream. A stream synchronization precedes readback and teardown even after partial submission. The caller checks all untouched matrices and guard regions byte for byte before returning success.

Set T4A_FAIL_AT to 1, 2 or 3 to fail immediately before that GEMM. A nonempty invocation will return a nonzero status after draining earlier work and checking the buffers. Output is written only on success.
