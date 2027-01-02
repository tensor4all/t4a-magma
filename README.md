# t4a-magma

Tensor4all maintains this unofficial, independent Rust port of [MAGMA v2.10.0](https://github.com/icl-utk-edu/magma/tree/752e63cfb102e5de7e31cb9f2e35db7ed0842be4). Preserve the upstream algorithms, workspace layouts and order of operations. Document the supported subset of each routine. The default build has no runtime dependencies. The crate never links MAGMA, creates a thread pool or changes global thread settings.

## Port inventory

See the [dependency inventory](docs/port-inventory.md) for CPU BLAS/LAPACK call sites, Rust provider checks and CUDA/HIP reuse candidates.

| Upstream | Rust entry point | Coverage |
| --- | --- | --- |
| [magma_zlarfb_gemm_internal_batched](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zlarfb_gemm_batched.cpp#L16-L165) | `zlarfb_gemm_batched` | Complex double, columnwise explicit V, left/right, normal/adjoint. Preserves all four GEMM schedules. |

Rowwise storage, C ABI and other factorization drivers are unsupported. The CUDA adapter is a standalone test caller. An empty batch or zero reflector count returns immediately. The upstream queue and pointer arguments are represented by the caller's closure. The caller supplies explicit V and T with structural zeros already materialized.

## Calling from tlinalg-gpu

The dependency direction is `tlinalg-gpu → t4a-magma`. Add an explicit adapter in the consumer only when a routine is needed. Keep existing vendor and SymTN entry points independent. The adapter owns device selection, buffer bounds, pointer arrays, offsets, leading dimensions, scratch and stream lifetime. Bind the five matrix roles once and submit the three complex-double GEMMs on the same stream. Use (alpha, beta) = (1, 0) for scratch and (−1, 1) for C. Retain all buffers until queued work completes, including on partial submission failure.

```rust
use t4a_magma::{zlarfb_gemm_batched, Gemm, Matrix, Op, Side};

fn apply<E>(mut submit: impl FnMut(Gemm, f64, f64) -> Result<(), E>) -> Result<(), E> {
    zlarfb_gemm_batched(Side::Left, Op::H, [128, 64, 8], 16, |g| {
        let (alpha, beta) = if g.dst == Matrix::C { (-1., 1.) } else { (1., 0.) };
        submit(g, alpha, beta)
    })
}
```

## CPU execution with threadteam

Enable the optional `cpu` feature for the [threadteam and colmat CPU provider](docs/cpu-provider.md).

All CPU-side numerical work, including CPU phases of hybrid CPU/GPU routines, must use the caller's `threadteam` execution context. Pass the caller's `threadteam::Exec` through to CPU providers and respect its sequential or parallel execution budget. Only `threadteam` may schedule CPU tasks. Never create a private thread pool, enable independent BLAS or OpenMP parallelism, or change process-wide thread settings.

Keep any upstream MAGMA comparison executable in a separate process.

## Verification

Run `cargo test --locked` and `cargo clippy --all-targets -- -D warnings`. The CPU test interprets the submitted GEMMs and compares their results with explicit dense block reflectors. Use `cargo test --locked --features cpu` for the CPU provider. See [GPU verification](docs/larfb-gpu.md) for the separate MAGMA and CUDA runners.

Preserve the pinned source link, original authors and BSD license in `LICENSE` for each port. Check file-specific notices before importing further routines.
