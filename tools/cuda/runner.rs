// Standalone CUDA test caller. The library itself never links CUDA.
#[path = "../../src/zlarfb_gemm_batched.rs"]
mod schedule;

use schedule::{zlarfb_gemm_batched, Gemm, Matrix, Op, Side};
use std::{env, ffi::c_void, fs, ptr::null_mut};

type Result<T> = std::result::Result<T, String>;
type Ptr = *mut c_void;
const Z_BYTES: usize = 16;
const TRAILER: usize = 8;

#[repr(C, align(16))]
struct Z(f64, f64);

#[link(name = "cudart")]
extern "C" {
    fn cudaStreamCreate(stream: *mut Ptr) -> i32;
    fn cudaStreamSynchronize(stream: Ptr) -> i32;
    fn cudaStreamDestroy(stream: Ptr) -> i32;
    fn cudaMalloc(out: *mut Ptr, bytes: usize) -> i32;
    fn cudaFree(p: Ptr) -> i32;
    fn cudaMemcpy(dst: Ptr, src: *const c_void, bytes: usize, kind: i32) -> i32;
}

#[link(name = "cublas")]
extern "C" {
    fn cublasCreate_v2(handle: *mut Ptr) -> i32;
    fn cublasDestroy_v2(handle: Ptr) -> i32;
    fn cublasSetStream_v2(handle: Ptr, stream: Ptr) -> i32;
    fn cublasZgemmBatched(
        handle: Ptr,
        op_a: i32,
        op_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: &Z,
        a: Ptr,
        lda: i32,
        b: Ptr,
        ldb: i32,
        beta: &Z,
        c: Ptr,
        ldc: i32,
        batch: i32,
    ) -> i32;
}

fn check(code: i32, name: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{name} failed with status {code}"))
    }
}

fn int(x: usize) -> Result<i32> {
    x.try_into()
        .map_err(|_| format!("{x} exceeds the cuBLAS integer range"))
}

struct Session {
    stream: Ptr,
    handle: Ptr,
}

impl Session {
    fn new() -> Result<Self> {
        let mut s = Self {
            stream: null_mut(),
            handle: null_mut(),
        };
        unsafe {
            check(cudaStreamCreate(&mut s.stream), "cudaStreamCreate")?;
            check(cublasCreate_v2(&mut s.handle), "cublasCreate")?;
            check(cublasSetStream_v2(s.handle, s.stream), "cublasSetStream")?;
        }
        Ok(s)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            if !self.handle.is_null() {
                cublasDestroy_v2(self.handle);
            }
            if !self.stream.is_null() {
                cudaStreamDestroy(self.stream);
            }
        }
    }
}

struct Allocation(Ptr, usize);

impl Allocation {
    fn upload(bytes: &[u8]) -> Result<Self> {
        let mut p = null_mut();
        unsafe {
            check(cudaMalloc(&mut p, bytes.len()), "cudaMalloc")?;
            let buf = Self(p, bytes.len());
            check(cudaMemcpy(p, bytes.as_ptr().cast(), bytes.len(), 1), "H2D")?;
            Ok(buf)
        }
    }

    fn download(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.1 {
            return Err("size mismatch".into());
        }
        unsafe {
            check(
                cudaMemcpy(out.as_mut_ptr().cast(), self.0, self.1, 2),
                "D2H",
            )
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.0);
        }
    }
}

#[derive(Clone, Copy)]
struct Layout {
    rows: usize,
    cols: usize,
    ld: i32,
    offset: usize,
    stride: usize,
    count: usize,
    bytes: usize,
}

impl Layout {
    fn new([rows, cols]: [usize; 2], count: usize, pad: usize, offset: usize) -> Result<Self> {
        let ld = int(rows.checked_add(pad).ok_or("ld overflow")?)?;
        let stride = (ld as usize)
            .checked_mul(cols)
            .and_then(|x| x.checked_add(offset))
            .and_then(|x| x.checked_add(TRAILER))
            .ok_or("stride overflow")?;
        let bytes = stride
            .checked_mul(count)
            .and_then(|x| x.checked_mul(Z_BYTES))
            .ok_or("size overflow")?;
        Ok(Self {
            rows,
            cols,
            ld,
            offset,
            stride,
            count,
            bytes,
        })
    }

    fn validate(&self, op: Op, rows: usize, cols: usize, count: usize) -> Result<()> {
        let shape = if op == Op::N {
            (rows, cols)
        } else {
            (cols, rows)
        };
        if shape != (self.rows, self.cols) || count != self.count {
            return Err("GEMM exceeds or disagrees with bound matrix shape".into());
        }
        Ok(())
    }

    fn verify(&self, before: &[u8], after: &[u8], writable: bool) -> Result<()> {
        let (before, _) = before.as_chunks::<Z_BYTES>();
        let (after, _) = after.as_chunks::<Z_BYTES>();
        for (i, (a, b)) in before.iter().zip(after).enumerate() {
            if a == b {
                continue;
            }
            let pos = (i % self.stride).checked_sub(self.offset);
            if !writable
                || !pos.is_some_and(|p| {
                    p / (self.ld as usize) < self.cols && p % (self.ld as usize) < self.rows
                })
            {
                return Err(format!("unexpected write at complex element {i}"));
            }
        }
        Ok(())
    }
}

struct Binding {
    layout: Layout,
    data: Allocation,
    pointers: Allocation,
}

impl Binding {
    fn new(layout: Layout, bytes: &[u8]) -> Result<Self> {
        if bytes.len() != layout.bytes {
            return Err("bad allocation extent".into());
        }
        let data = Allocation::upload(bytes)?;
        let mut pointers = Vec::new();
        for b in 0..layout.count {
            let address = data
                .0
                .wrapping_byte_add((b * layout.stride + layout.offset) * Z_BYTES);
            pointers.extend_from_slice(&(address as usize).to_ne_bytes());
        }
        Ok(Self {
            layout,
            data,
            pointers: Allocation::upload(&pointers)?,
        })
    }
}

fn operation(op: Op) -> i32 {
    match op {
        Op::N => 0,
        Op::H => 2,
    } // CUBLAS_OP_N and CUBLAS_OP_C
}

fn submit(session: &Session, matrices: &[Binding; 5], g: Gemm) -> Result<()> {
    let [m, n, k] = g.mnk;
    let a = &matrices[g.a.0 as usize];
    let b = &matrices[g.b.0 as usize];
    let dst = &matrices[g.dst as usize];
    a.layout.validate(g.a.1, m, k, g.batch_count)?;
    b.layout.validate(g.b.1, k, n, g.batch_count)?;
    dst.layout.validate(Op::N, m, n, g.batch_count)?;
    let (alpha, beta) = match g.dst {
        Matrix::C => (Z(-1., 0.), Z(1., 0.)),
        Matrix::W | Matrix::W2 => (Z(1., 0.), Z(0., 0.)),
        _ => return Err("attempted write to V or T".into()),
    };
    unsafe {
        check(
            cublasZgemmBatched(
                session.handle,
                operation(g.a.1),
                operation(g.b.1),
                int(m)?,
                int(n)?,
                int(k)?,
                &alpha,
                a.pointers.0,
                a.layout.ld,
                b.pointers.0,
                b.layout.ld,
                &beta,
                dst.pointers.0,
                dst.layout.ld,
                int(g.batch_count)?,
            ),
            "cublasZgemmBatched",
        )
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [side, op, m, n, k, count, pad, offset, input, output] = args.as_slice() else {
        return Err("runner L|R N|H m n k batch pad offset input.bin output.bin".into());
    };
    let side = match side.as_str() {
        "L" => Side::Left,
        "R" => Side::Right,
        _ => return Err("bad side".into()),
    };
    let op = match op.as_str() {
        "N" => Op::N,
        "H" => Op::H,
        _ => return Err("bad op".into()),
    };
    let parse = |s: &String| {
        s.parse::<usize>()
            .map_err(|_| format!("invalid argument {s}"))
    };
    let [m, n, k, count, pad, offset] = [m, n, k, count, pad, offset].map(parse);
    let (m, n, k, count, pad, offset) = (m?, n?, k?, count?, pad?, offset?);
    for x in [m, n, k, count] {
        int(x)?;
    }
    let fail_at = match env::var("T4A_FAIL_AT") {
        Err(env::VarError::NotPresent) => 0,
        Ok(v) if matches!(v.as_str(), "1" | "2" | "3") => parse(&v)?,
        _ => return Err("expected T4A_FAIL_AT=1,2,3".into()),
    };
    let (d, w) = if side == Side::Left {
        (m, [k, n])
    } else {
        (n, [m, k])
    };
    let w2 = if m <= n { [m, k] } else { [k, n] };
    let layouts =
        [[d, k], [k, k], [m, n], w, w2].map(|shape| Layout::new(shape, count, pad, offset));

    let save = |data: &[u8]| fs::write(output, data).map_err(|e| e.to_string());
    let [v, t, c, w, w2] = layouts;
    let layouts = [v?, t?, c?, w?, w2?];
    let expected = layouts
        .iter()
        .try_fold(0usize, |s, l| s.checked_add(l.bytes));
    let expected = expected.ok_or("fixture size overflow")?;
    let mut rest = fs::read(input).map_err(|e| e.to_string())?;
    if expected != rest.len() {
        return Err("incorrect fixture size".into());
    }
    if [m, n, k, count].contains(&0) {
        return save(&rest);
    }

    let session = Session::new()?;
    let mut src = rest.as_slice();
    let [v, t, c, w, w2] = layouts.map(|layout| {
        let (slice, tail) = src.split_at(layout.bytes);
        src = tail;
        Binding::new(layout, slice)
    });
    let bindings = [v?, t?, c?, w?, w2?];
    let mut calls = 0;
    let mut written = [false; 5];
    let submission = zlarfb_gemm_batched(side, op, [m, n, k], count, |g| {
        calls += 1;
        if calls == fail_at {
            return Err(format!("injected failure at submission {calls}"));
        }
        submit(&session, &bindings, g)?;
        written[g.dst as usize] = true;
        Ok(())
    });
    // Even a failed submission may have earlier GEMMs in flight.
    unsafe {
        check(
            cudaStreamSynchronize(session.stream),
            "cudaStreamSynchronize",
        )?;
    }
    let mut target = rest.as_mut_slice();
    let roles = [Matrix::V, Matrix::T, Matrix::C, Matrix::W, Matrix::W2];
    for (role, binding) in roles.into_iter().zip(&bindings) {
        let (dst, tail) = target.split_at_mut(binding.layout.bytes);
        target = tail;
        let original = dst.to_vec();
        binding.data.download(dst)?;
        binding
            .layout
            .verify(&original, dst, written[role as usize])
            .map_err(|e| format!("role {role:?}: {e}"))?;
    }
    submission?;
    save(&rest)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
