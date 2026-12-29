use num_complex::Complex64 as Z;
use t4a_magma::{zlarfb_gemm_batched, Matrix::*, Op, Side};
type Mat = Vec<Vec<Z>>;

fn make(m: usize, n: usize, f: impl Fn(usize, usize) -> Z) -> Mat {
    (0..m).map(|i| (0..n).map(|j| f(i, j)).collect()).collect()
}
fn op(x: &Mat, t: Op) -> Mat {
    match t {
        Op::N => x.clone(),
        Op::H => make(x[0].len(), x.len(), |i, j| x[j][i].conj()),
    }
}
fn mul(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a[0].len(), b.len());
    make(a.len(), b[0].len(), |i, j| {
        (0..b.len()).map(|p| a[i][p] * b[p][j]).sum()
    })
}

#[test]
fn matches_explicit_block_reflector() {
    for (m, n) in [(3, 5), (5, 3), (4, 4)] {
        for side in [Side::Left, Side::Right] {
            for trans in [Op::N, Op::H] {
                let d = if side == Side::Left { m } else { n };
                let mut batches: Vec<_> = (0..2)
                    .map(|s| {
                        let f = |i: usize, j: usize| {
                            Z::new((i + s + 1) as f64 / 9., (j + 1) as f64 / 7.)
                        };
                        let v = make(d, 2, f);
                        let t = make(2, 2, |i, j| if i > j { Z::default() } else { f(i, j) });
                        let c = make(m, n, f);
                        let x = mul(&mul(&v, &t), &op(&v, Op::H));
                        let h = op(
                            &make(d, d, |i, j| Z::from(if i == j { 1. } else { 0. }) - x[i][j]),
                            trans,
                        );
                        let expected = if side == Side::Left {
                            mul(&h, &c)
                        } else {
                            mul(&c, &h)
                        };
                        ([v, t, c, vec![], vec![]], expected)
                    })
                    .collect();
                let mut calls = 0;
                zlarfb_gemm_batched(side, trans, [m, n, 2], 2, |g| {
                    calls += 1;
                    assert_eq!(g.batch_count, batches.len());
                    for (buf, _) in &mut batches {
                        let a = op(&buf[g.a.0 as usize], g.a.1);
                        let b = op(&buf[g.b.0 as usize], g.b.1);
                        assert_eq!(g.mnk, [a.len(), b[0].len(), b.len()]);
                        let p = mul(&a, &b);
                        let dst = &mut buf[g.dst as usize];
                        *dst = if g.dst == C {
                            make(m, n, |i, j| dst[i][j] - p[i][j])
                        } else {
                            p
                        };
                    }
                    Ok::<_, ()>(())
                })
                .unwrap();
                assert_eq!(calls, 3);
                for (buf, expected) in batches {
                    for (x, y) in buf[C as usize]
                        .iter()
                        .flatten()
                        .zip(expected.iter().flatten())
                    {
                        assert!((x - y).norm() < 1e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn empty_and_failed_submissions() {
    for (dims, count) in [
        ([0, 2, 1], 1),
        ([3, 0, 1], 1),
        ([3, 2, 0], 1),
        ([3, 2, 1], 0),
    ] {
        zlarfb_gemm_batched::<()>(Side::Left, Op::N, dims, count, |_| panic!()).unwrap();
    }
    let mut calls = 0;
    let result = zlarfb_gemm_batched(Side::Left, Op::H, [3, 2, 1], 1, |_| {
        calls += 1;
        if calls == 2 {
            Err("failed")
        } else {
            Ok(())
        }
    });
    assert_eq!(result, Err("failed"));
    assert_eq!(calls, 2);
}
