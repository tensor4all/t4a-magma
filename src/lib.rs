#![doc = include_str!("../README.md")]
//! MAGMA host algorithms. The caller owns the queue, storage and GEMM implementation.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(feature = "cpu")]
pub mod cpu;

mod zlarfb_gemm_batched;
pub use zlarfb_gemm_batched::*;
