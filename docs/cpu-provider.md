# CPU execution and the GPU boundary

[Issue #3](https://github.com/tensor4all/t4a-magma/issues/3) covers the execution contract. The optional `cpu` feature provides a synchronous `CpuProvider` and one checked kernel, complex-double GEMM. Default builds keep the same dependency-free host schedule. Enable the feature explicitly in a consumer that performs CPU work. The provider uses threadteam 0.7, colmat 0.37 and the faer feature of tcontract-exec 0.18. The latter names its colmat dependency faer.

## Lending execution

A caller can lend its token for several consecutive operations. In this example the caller also owns the matrix views.

```rust
use colmat::{c64, Accum, MatMut, MatRef};
use t4a_magma::{cpu::{CpuProvider, ShapeError}, Op};
use threadteam::Exec;

fn subtract_product(
    exec: &mut Exec<'_>,
    c: MatMut<'_, c64>,
    v: MatRef<'_, c64>,
    w: MatRef<'_, c64>,
) -> Result<(), ShapeError> {
    let mut cpu = CpuProvider::new(exec.reborrow());
    cpu.zgemm(c, Accum::Add, -c64::ONE, (v, Op::N), (w, Op::N))
}
```

Use `Accum::Replace` with alpha one to overwrite scratch. The two supported beta values, zero and one, cover the LARFB schedule. Matrix views can carry padding or offsets. Shape checks use the dimensions after applying each operation and return before writing output. A failed operation returns the token borrow when the provider goes out of scope. A successfully completed earlier operation remains visible. The provider never rolls back a caller's buffers.

The only authority to execute CPU tasks is the caller's `Exec`. Each `with_par` call reborrows it for [the existing colmat bridge](https://docs.rs/tcontract-exec/0.18.0/src/tcontract_exec/faer.rs.html). A carried team with at least two slots supplies `Par::Team` with that budget. Serial tokens, one-slot children and pool-only tokens use `Par::Seq`. A budget sets an upper bound. Individual kernels can run with fewer workers. The provider creates no pool, changes no thread settings and starts no independent BLAS or OpenMP work. Rayon can appear in the dependency graph through the threadteam support in colmat.

For independent panels, use `Exec::fork` at the scheduling boundary and pass each child its own provider and disjoint storage. Keep one provider for dependent operations. A callback passed to `with_par` must use its argument for colmat parallelism. Additional CPU providers should follow the same token contract and accept caller scratch explicitly for any algorithm workspace. This first GEMM wrapper uses the standard colmat kernel, which can manage its own internal packing buffers.

## GPU submission and errors

Keep `tlinalg-gpu → t4a-magma` and bind streams, events, BLAS and physical device buffers inside the consumer. The existing [LARFB submission callback](../src/zlarfb_gemm_batched.rs) expresses the synchronous host decision about each asynchronous submission. The caller validates strides, offsets, buffer bounds and backend integer conversions. It keeps the storage and queue alive through completion of every accepted operation. On failure stop new submissions, retain any outstanding resources and drain the affected streams or hold a completion event before reclaiming them. A CPU token's lexical lifetime cannot track a pending device operation.

The GPU-only schedule needs no token. In a hybrid driver, release the CPU borrow once CPU work is complete. The caller still owns any host memory used by a transfer. Preserve all data dependencies before mutating a panel that a DMA operation may read.

## Hybrid QR design trace

The following is a design for the [single-GPU blocked path of MAGMA v2.10.0 ZGEQRF](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zgeqrf.cpp#L153-L280). The hybrid driver remains unimplemented.

1. Bind two caller streams. Transfer the columns after the first panel on stream 0. The first CPU panel is already present.
2. For later panels wait for the stream 1 look-ahead update. Copy the next panel back on stream 0. Stream 1 can continue the previous reflector's trailing update and copy the upper part of the next panel back. Wait for stream 0 before touching its copied panel.
3. Lend the caller token to CPU GEQRF, LARFT and panel packing in order. The CPU workspace must hold the triangular factor and the saved upper triangle simultaneously. Upstream can allocate a fallback of 2 × nb² complex elements. A caller-owned implementation should query and validate the equivalent capacity up front.
4. Upload V on stream 0. Wait for stream 1 before reusing the device T buffer. Upload T on stream 0 and wait for both uploads to finish. Queue the next look-ahead or final trailing LARFB on stream 1 and restore the saved host triangle.
5. Copy the remaining block back when needed, run the final CPU GEQRF with the same budget and finish both streams before returning their storage. The small-matrix CPU path, multi-GPU path and out-of-core fallback have distinct branches.

A faithful panel implementation still needs LAPACK-compatible complex phases, tau and packed V/T. See [the compatibility notes](port-inventory.md). The GEMM example exercises execution ownership only.

## Checks

```sh
cargo test --locked --features cpu
cargo clippy --locked --all-targets --features cpu -- -D warnings
```

[CPU tests](../tests/cpu.rs) exercise repeated calls, serial and pool-only tokens, carried and limited teams, nested children, complex adjoints, padded outputs, both accumulation modes and recovery after errors. They check the budget passed to colmat and numerical results. GPU submission failures and buffer retention require the device adapter tests in #5 and #6.
