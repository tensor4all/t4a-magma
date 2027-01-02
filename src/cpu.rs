//! Synchronous CPU operations using the caller's threadteam execution budget.
//!
//! Available with the `cpu` feature. See [`CpuProvider`] for token routing.

use crate::Op;
use colmat::{c64, linalg::matmul::matmul_with_conj, Accum, Conj, MatMut, MatRef, Par};
use threadteam::Exec;

/// Lends a caller's execution token to successive CPU kernels.
///
/// Only a carried team with multiple slots enables colmat team parallelism.
/// A serial token, a single slot or a pool token without an existing team
/// runs colmat on the current thread. Split independent jobs with
/// [`Exec::fork`] before constructing a provider for each child.
///
/// ```
/// use t4a_magma::cpu::CpuProvider;
/// use threadteam::Exec;
///
/// let mut exec = Exec::serial();
/// let mut cpu = CpuProvider::new(exec.reborrow());
/// assert_eq!(cpu.with_par(|par| par.degree()), 1);
/// ```
pub struct CpuProvider<'p> {
    exec: Exec<'p>,
}

impl<'p> CpuProvider<'p> {
    /// Bind the provider for the duration of the supplied token.
    /// Pass `exec.reborrow()` to regain the caller's token when the provider drops.
    pub fn new(exec: Exec<'p>) -> Self {
        Self { exec }
    }

    /// Run one synchronous operation with colmat parallelism bounded by the token.
    ///
    /// A returned error passes through unchanged. No team or pool is acquired.
    /// Pass the supplied [`Par`] to each numerical kernel in the operation.
    pub fn with_par<R: Send>(&mut self, operation: impl FnOnce(Par<'_>) -> R + Send) -> R {
        tcontract_exec::with_faer_par(self.exec.reborrow(), operation)
    }

    /// Compute `dst = alpha * op(a) * op(b)` with [`Accum::Replace`],
    /// or add the product to the destination with [`Accum::Add`].
    ///
    /// The caller supplies all three matrix views. Only the beta values zero
    /// and one are supported. Shape errors leave the destination unchanged.
    pub fn zgemm(
        &mut self,
        dst: MatMut<'_, c64>,
        accum: Accum,
        alpha: c64,
        a: (MatRef<'_, c64>, Op),
        b: (MatRef<'_, c64>, Op),
    ) -> Result<(), ShapeError> {
        let (a, ca) = operand(a);
        let (b, cb) = operand(b);
        if a.ncols() != b.nrows() || dst.nrows() != a.nrows() || dst.ncols() != b.ncols() {
            return Err(ShapeError {
                lhs: [a.nrows(), a.ncols()],
                rhs: [b.nrows(), b.ncols()],
                dst: [dst.nrows(), dst.ncols()],
            });
        }
        self.with_par(|par| matmul_with_conj(dst, accum, a, ca, b, cb, alpha, par));
        Ok(())
    }
}

fn operand((matrix, op): (MatRef<'_, c64>, Op)) -> (MatRef<'_, c64>, Conj) {
    match op {
        Op::N => (matrix, Conj::No),
        Op::H => (matrix.transpose(), Conj::Yes),
    }
}

/// Incompatible matrix dimensions in a [`CpuProvider::zgemm`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeError {
    /// Rows and columns of the left operand after applying its operation.
    pub lhs: [usize; 2],
    /// Rows and columns of the right operand after applying its operation.
    pub rhs: [usize; 2],
    /// Rows and columns of the destination.
    pub dst: [usize; 2],
}

impl core::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cannot multiply {:?} by {:?} into {:?}",
            self.lhs, self.rhs, self.dst
        )
    }
}

impl std::error::Error for ShapeError {}
