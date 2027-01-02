# MAGMA dependency inventory

This source audit supports [#2](https://github.com/tensor4all/t4a-magma/issues/2) and [#3](https://github.com/tensor4all/t4a-magma/issues/3). The baseline is [MAGMA v2.10.0, 752e63c](https://github.com/icl-utk-edu/magma/tree/752e63cfb102e5de7e31cb9f2e35db7ed0842be4). Generated precisions are included. The only port in this crate today is the columnwise complex-double LARFB schedule documented in the [README](../README.md).

**Start with a caller-owned batched GEMM adapter for LARFB.** The batched QR sources below do not directly call CPU BLAS/LAPACK. Develop the CPU provider against hybrid QR independently. Making all 335 external interface names available before testing batched QR would delay the first GPU comparison.

## CPU dependencies

[CPU calls by symbol and source](cpu-calls.csv) covers 665 source files with matches. The interface column identifies the spelling used by MAGMA. Join it to the symbol with an underscore to locate the call. These are static candidates across configurations, including auxiliary routines and conditional paths. A specific build can link fewer symbols.

| Interface | Distinct names | Interpretation |
| --- | ---: | --- |
| blasf77 | 78 | External BLAS calls across s, d, c and z |
| lapackf77 | 257 | External LAPACK interface, including IEEECK and complex symmetric rank-one updates |
| magma_cblas | 12 | MAGMA's own dot, norm and absolute sum implementations in src/cblas_*.cpp |

Eight LAPACK names appear only in the separate sparse library in this scan. They are S/D SYEV, C/Z HEEV and S/D/C/Z LARNV. The dense library accounts for 327 external names. The 12 internal routines include SDOT and DDOT, also found under blasf77. The counts distinguish interfaces.

| Work | Families or examples | Rust reuse assessment |
| --- | --- | --- |
| Vector operations | AXPY, COPY, DOT/C/U, IAMAX, ROT, SCAL, SWAP, NRM2, ASUM | Use column views or small loops inside the CPU provider. Preserve negative increments, first maximum, complex absolute-value convention, conjugation and scaled norms. |
| Matrix operations | GEMM, GEMV, GER/U, HEMM/V, HER/2/K/2K, SYMM/V, SYR/2/K/2K, TRMM/V, TRSM/V | Start with colmat matmul and triangular_solve. Adapt strides, unit diagonals, triangle-only writes, conjugation and alpha/beta. Check zero beta with uninitialized output. t4a-gemm 0.21.0 also exposes gemm_team and scratch queries for a lower-level provider. |
| LU and Cholesky | GETRF/S, POTRF/S, TRTRI, LAUUM | colmat lu::partial_pivoting and cholesky::llt offer in-place operations. Verify pivot sequence versus final permutation, index base, upper/lower layout, singularity reporting and scratch. |
| Orthogonal transforms | GEQRF, GELQF, GEQLF, GERQF, LAQP2, LARFG/T/FB/FX, ORG/UNG and ORM/UNM families | Reuse matrix operations. Preserve LAPACK reflector construction and packed factors explicitly. Use colmat and tlinalg for independent reconstruction checks. |
| Eigenproblems and SVD | GEBRD, BDSQR/DC, GESVD, SYTRD/HETRD, STEQR, LAED2/4, HSEQR, TREVC/3, SYEVD/HEEVD | colmat evd, gevd and svd are useful references. Whole solvers do not expose all MAGMA intermediate states. Audit each reduction, convergence rule and workspace before substitution. |
| Helpers | LAMCH, LABAD, LASCL, LANGE, LACPY, LASET, LASWP, LARTG, LARNV | Implement needed contracts individually. Test safe minimum, machine epsilon, overflow, exceptional values and seeds. |

[Thread control sites](cpu-threading.csv) flags 60 files, with overlapping markers for OpenMP pragmas (26), thread creation or types (14) and settings (37). These include declarations and infrastructure. In particular, magmablas/blas_zbatched.cpp implements host batches with OpenMP and thread settings. Replace that scheduling with Exec::fork and pass each child budget into the CPU operation. The similarly named magmablas/zgemm_batched.cpp dispatches to vendor or MAGMA GPU GEMM. Record which backend ran when comparing timings.

The complete precision-specific list is in the CSV. This is a provider shortlist. Only the GEMM execution bridge has been exercised here. The scan does not capture handwritten CPU arithmetic or transitive internals of a vendor library. For example, [zbulge_back.cpp](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zbulge_back.cpp) creates pthreads and changes LAPACK thread counts. Express its parallel regions through the caller's Exec and remove global settings from the port.

## CPU execution boundary

Use the caller's mutable threadteam::Exec and pass exec.reborrow() to [tcontract_exec::with_faer_par](https://docs.rs/tcontract-exec/0.18.0/src/tcontract_exec/faer.rs.html) for each kernel. The dependency named faer here is colmat. Keep this bridge in the CPU provider. The caller owns any pool, reservations and scratch. Avoid colmat::team::with_team, independent Rayon dispatch and threaded foreign BLAS. A provider invoking sequential code must still receive the caller's execution context.

The [standalone probe](../tools/exec_probe.rs) ran two complex-double 128 × 128 products per invocation and checked one analytical output entry and the selected Par variant.

| Caller token | Observed colmat route |
| --- | --- |
| Serial | Seq |
| Pool with two slots, no carried team | Seq |
| Carried team with two slots | Team |
| Team limited to one slot | Seq |
| Two children from a two-slot fork | Seq in each one-slot child |

This checks routing and reuse of a borrow. It does not measure worker utilization or prove full numerical parity. The pool in the probe belongs to the test caller. For a pool-only budget, partition independent jobs with Exec::fork if warranted. Never create a team inside the provider just to obtain parallel GEMM.

**Complex QR compatibility.** [colmat 0.37.1](https://docs.rs/colmat/0.37.1/src/colmat/linalg/householder.rs.html) stores a real denominator in H = I − vvᴴ/τ. The compact path in tlinalg 0.17.1 takes its reciprocal. [MAGMA's complex reflector](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/magmablas/zlarfg_devicesfunc.cuh) uses a potentially complex multiplier and a real beta. A reciprocal alone cannot restore the phase convention. Test a purely imaginary head with zero tail, zero tau and subnormal inputs. Compare packed V, tau, R and the action of Q separately. Keep tlinalg-gpu downstream of this crate.

## Device reuse

[GPU source flags](gpu-sources.csv) covers 618 CUDA translation units, 83 CUH headers and 13 H headers with device markers in the implementation directories. Counts are files across generated precisions. A file may contain many kernels or instantiate a template defined elsewhere.

| Scope | Files | With global or device marker | Of those, with queue references | Of those with device code, no queue, launch/MAGMA call or CUDA API marker |
| --- | ---: | ---: | ---: | ---: |
| magmablas | 586 | 439 | 347 | 53 |
| sparse | 128 | 128 | 124 | 4 |
| Total | 714 | 567 | 471 | 57 |

The 57 files are a shortlist for inspection. None has been certified for unchanged compilation. For example, zlarfg_devicesfunc.cuh still needs MAGMA complex operations, constants and reduction templates. Conversely a file containing queue references may contain cleanly separable device functions. A whole-file reuse percentage would be misleading.

### First complex-double slice

Paths below are relative to the pinned tree. Keep the original authors and [COPYRIGHT](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/COPYRIGHT) with each adaptation. Check included headers, templates and third-party notices before importing. No upstream GPU implementation has been copied here.

| Source | Reuse and adaptation | Validation |
| --- | --- | --- |
| src/zlarfb_gemm_batched.cpp (Mark Gates, Azzam Haidar, Tingxing Dong) | Submit three batched GEMMs through the caller. No custom device kernel required for this schedule. Explicit columnwise V, triangular T, W of k × n on left or m × k on right, W2 of m × k for m ≤ n or k × n otherwise. Rust also skips zero k and empty batches. | [A100 comparison](larfb-gpu.md) passed for columnwise storage, offsets, padding, guards and failed submissions. Rowwise left action disagreed in a separate upstream probe. |
| src/zlarft_batched.cpp (Azzam Haidar, Ahmad Abdelfattah), magmablas/zlarft_kernels.cu (Azzam Haidar) | Reuse device triangular products, retain GEMM and LASET ordering. Replace queue stream access and maximum-batch chunking with caller parameters. | Compare T and reflector action for partial blocks, zero tau and nonzero offsets. |
| src/zgeqrf_panel_batched.cpp (Azzam Haidar, Tingxing Dong), magmablas/zgeqr2_batched_fused.cuh and zunm2r_batched.cuh (Ahmad Abdelfattah) | Separate register/shared-memory kernels from device queries, launch checks, stream choice and fallback logic. Preserve the unfused GEQR2 path. | Exercise both sides of launch limits and rejected launches. Check complex phases, residual and orthogonality. |
| src/zgeqrf_batched.cpp and zgeqrf_expert_batched.cpp (Azzam Haidar, Tingxing Dong, Ahmad Abdelfattah) | Follow the work entry point for caller scratch, including R, T and two work arrays. Preserve fused decisions. The convenience wrapper allocates, synchronizes and frees. Document the caller's completion responsibility. | Compare workspace queries, insufficient capacity, final short panel and rank-deficient inputs. |
| src/zunmqr_batched.cpp (Ahmad Abdelfattah) | Keep UNM2R register/shared paths and blocked LARFT/LARFB path. | Compare supported operations to explicit Q and check inverse application. |

In contrast, [zgeqrf.cpp](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zgeqrf.cpp#L225-L229) calls CPU ZGEQRF and ZLARFT. [zgeqrf_gpu.cpp](https://github.com/icl-utk-edu/magma/blob/752e63cfb102e5de7e31cb9f2e35db7ed0842be4/src/zgeqrf_gpu.cpp#L44) also contains CPU ZTRTRI. Preserve panel transfer dependencies and use the caller's Exec even for CPU stages of a GPU entry point.

### HIP generation

The upstream make.gen.hipMAGMA rules run tools/hipify-perl. All 714 tracked files had nonempty translated or copied counterparts. The hip_warning column marks converter warnings for 74 dense and 12 sparse files. Warnings include guarded code and comments. Absence of a warning does not establish portability. Sparse smgesellcmmv.cu also triggered warnings for __hiloint2float. In the generated zlarft_kernels.hip.cpp the launch uses hipLaunchKernelGGL and still calls queue->hip_stream(). In zgeqr2_batched_fused_sm.hip.cpp the converter warned about cudaFuncSetAttribute in a CUDA_VERSION guard. Check preprocessing, opt-in shared memory, warp/wavefront assumptions, reductions and launch limits separately on each backend. Translation alone establishes no device parity. The initial source scan ran without nvcc or hipcc. The subsequent [CUDA comparison](larfb-gpu.md) used nvcc on primerose. HIP compilation remains unverified.

## Reproduction

Run in a clean copy of the pinned upstream checkout and then in this repository.

```sh
# Upstream
make -j6 generate BACKEND=cuda GPU_TARGET=sm_80
make -j6 -f make.gen.hipMAGMA magmablas_hip sparse_hip/blas sparse_hip/src sparse_hip/control interface_hip > hip.log 2>&1
# t4a-magma
python3 tools/inventory.py /path/to/generated/magma /path/to/generated/magma/hip.log
```

The scan reads libmagma_all and libsparse_all from CMake.src.cuda (1,493 and 439 entries). It skips ten Fortran interface modules, tests, examples and archived code. It includes CUH and device-marked H files in CUDA implementation directories. CPU matching removes comments and strings, ignores definitions in src/cblas_*.cpp and filters simple REAL, COMPLEX and literal 0/1 conditionals. Other conditional paths and macro bodies can contribute matches. Indirect calls, aliases, declarations and build flags require manual review. GPU flags indicate literal global/device qualifiers, queue types or access, launch syntax or MAGMA call-like tokens, and CUDA API call-like tokens. This scan cannot establish transitive header closure or linked symbols.

Run the Rust probe outside the library dependency graph from the repository root.

```sh
probe=$(mktemp -d)
mkdir "$probe/src"
cp tools/exec_probe.rs "$probe/src/main.rs"
cat > "$probe/Cargo.toml" <<'TOML'
[package]
name = "probe"
version = "0.1.0"
edition = "2021"

[dependencies]
threadteam = "=0.7.5"
colmat = { version = "=0.37.1", default-features = false, features = ["std", "threadteam", "linalg"] }
tcontract-exec = { version = "=0.18.0", features = ["faer"] }
TOML
cargo run --manifest-path "$probe/Cargo.toml"
```
