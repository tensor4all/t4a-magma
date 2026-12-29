// Adapted from MAGMA v2.10.0 src/zlarfb_gemm_batched.cpp, lines 16–165.
// Mark Gates, Azzam Haidar, Tingxing Dong. See LICENSE and README.md.

/// Side on which the block reflector acts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// H C
    Left,
    /// C H
    Right,
}

/// Operation applied to a complex matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// As stored.
    N,
    /// Conjugate transpose.
    H,
}

/// Distinct caller-owned matrix batches. Each may have its own offsets and strides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    /// Explicit column vectors (including unit diagonal and structural zeros).
    V,
    /// Triangular WY factor with zeros outside the triangle.
    T,
    /// Input and output.
    C,
    /// First temporary.
    W,
    /// Second temporary.
    W2,
}

/// One complex-double batched product. The caller binds matrix roles to storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemm {
    /// Left input and operation.
    pub a: (Matrix, Op),
    /// Right input and operation.
    pub b: (Matrix, Op),
    /// Overwrite W or W2 with A B, or subtract A B from C.
    pub dst: Matrix,
    /// Output dimensions and reduction length, in that order.
    pub mnk: [usize; 3],
    /// Number of independent products.
    pub batch_count: usize,
}

/// Apply H = I − V T Vᴴ or its adjoint to a batch of m × n matrices.
///
/// Ports the columnwise case of MAGMA's zlarfb_gemm_internal_batched.
/// V has k columns and m (left) or n (right) rows. T is k × k.
/// W is k × n (left) or m × k (right). W2 is m × k if m ≤ n, else k × n.
/// Bind non-overlapping scratch and submit operations in order on the same stream.
/// The callback must validate its buffers and backend integer conversions.
/// Returns the first submission error without submitting subsequent operations.
pub fn zlarfb_gemm_batched<E>(
    side: Side,
    trans: Op,
    [m, n, k]: [usize; 3],
    batch_count: usize,
    mut submit: impl FnMut(Gemm) -> Result<(), E>,
) -> Result<(), E> {
    use Matrix::*;
    use Op::*;
    if m == 0 || n == 0 || k == 0 || batch_count == 0 {
        return Ok(());
    }
    let mut gemm = |a, b, dst, mnk| {
        submit(Gemm {
            a,
            b,
            dst,
            mnk,
            batch_count,
        })
    };
    match side {
        Side::Left => {
            gemm((V, H), (C, N), W, [k, n, m])?;
            if m <= n {
                gemm((V, N), (T, trans), W2, [m, k, k])?;
                gemm((W2, N), (W, N), C, [m, n, k])
            } else {
                gemm((T, trans), (W, N), W2, [k, n, k])?;
                gemm((V, N), (W2, N), C, [m, n, k])
            }
        }
        Side::Right => {
            gemm((C, N), (V, N), W, [m, k, n])?;
            if m <= n {
                gemm((W, N), (T, trans), W2, [m, k, k])?;
                gemm((W2, N), (V, H), C, [m, n, k])
            } else {
                gemm((T, trans), (V, H), W2, [k, n, k])?;
                gemm((W, N), (W2, N), C, [m, n, k])
            }
        }
    }
}
