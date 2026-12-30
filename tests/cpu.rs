#![cfg(feature = "cpu")]

use colmat::{c64 as Z, Accum, Mat, MatMut, Par};
use std::{num::NonZeroUsize, time::Duration};
use t4a_magma::{
    cpu::{CpuProvider, ShapeError},
    Op,
};
use threadteam::{Exec, Pool};

fn check_route(mut token: Exec<'_>, expected: usize) {
    let mut cpu = CpuProvider::new(token.reborrow());
    let mut dst = Mat::<Z>::zeros(128, 128);
    let a = Mat::from_fn(128, 128, |i, j| Z::new(i as f64, j as f64));
    for _ in 0..2 {
        cpu.with_par(|par| {
            assert_eq!(par.degree(), expected);
            assert_eq!(matches!(par, Par::Seq), expected == 1);
        });
        cpu.zgemm(
            dst.as_mut(),
            Accum::Replace,
            Z::ONE,
            (a.as_ref(), Op::N),
            (a.as_ref(), Op::H),
        )
        .unwrap();
        // The (0,0) entry of A Aᴴ is the squared norm of row zero.
        assert_eq!(dst[(0, 0)], Z::new(127. * 128. * 255. / 6., 0.));
    }
    drop(cpu);
    assert!(expected <= token.budget().get());
}

#[test]
fn execution_respects_the_callers_team_and_child_budgets() {
    check_route(Exec::serial(), 1);
    let pool = Pool::builder()
        .threads(2)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    check_route(Exec::new(&pool, 2).unwrap(), 1);
    let team = pool.into_team(2).unwrap();
    check_route(team.exec(2), 2);
    check_route(team.exec(2).limit(NonZeroUsize::MIN), 1);
    team.exec(2).fork(2, |_, child| {
        assert_eq!(child.budget().get(), 1);
        check_route(child, 1);
    });
    check_route(team.exec(2), 2);
}

#[test]
fn adjoints_accumulation_and_padded_output() {
    let mut cpu = CpuProvider::new(Exec::serial());
    let guard = Z::new(-33., 27.);
    let alpha = Z::new(-1., 2.);
    for op_a in [Op::N, Op::H] {
        for op_b in [Op::N, Op::H] {
            let value = |i: usize, j: usize| Z::new((2 * i + j) as f64, j as f64 - 3.);
            let a = match op_a {
                Op::N => Mat::from_fn(2, 3, value),
                Op::H => Mat::from_fn(3, 2, |i, j| value(j, i).conj()),
            };
            let b = match op_b {
                Op::N => Mat::from_fn(3, 4, value),
                Op::H => Mat::from_fn(4, 3, |i, j| value(j, i).conj()),
            };
            let mut data = [guard; 18];
            for (accum, scale) in [(Accum::Replace, 1.), (Accum::Add, 2.)] {
                let dst = MatMut::from_column_major_slice_with_stride_mut(&mut data[1..], 2, 4, 4);
                cpu.zgemm(dst, accum, alpha, (a.as_ref(), op_a), (b.as_ref(), op_b))
                    .unwrap();
                for j in 0..4 {
                    for i in 0..2 {
                        let dot: Z = (0..3).map(|k| value(i, k) * value(k, j)).sum();
                        assert_eq!(data[1 + i + 4 * j], alpha * dot * scale);
                    }
                    assert_eq!(data[4 * j], guard);
                    assert_eq!(data[4 * j + 3], guard);
                }
                assert_eq!(&data[16..], &[guard, guard]);
            }
        }
    }
}

#[test]
fn errors_preserve_buffers_and_return_the_execution_token() {
    let mut token = Exec::serial();
    let a = Mat::<Z>::zeros(3, 2);
    let mut dst = Mat::from_fn(2, 4, |_, _| Z::ONE);
    let mut cpu = CpuProvider::new(token.reborrow());
    let result = cpu.zgemm(
        dst.as_mut(),
        Accum::Replace,
        Z::ONE,
        (a.as_ref(), Op::H),
        (a.as_ref(), Op::H),
    );
    assert_eq!(
        result,
        Err(ShapeError {
            lhs: [2, 3],
            rhs: [2, 3],
            dst: [2, 4]
        })
    );
    assert_eq!(dst, Mat::from_fn(2, 4, |_, _| Z::ONE));
    let err: Result<(), _> = cpu.with_par(|_| Err("panel error"));
    assert_eq!(err, Err("panel error"));
    let b = Mat::<Z>::zeros(3, 4);
    cpu.zgemm(
        dst.as_mut(),
        Accum::Replace,
        Z::ONE,
        (a.as_ref(), Op::H),
        (b.as_ref(), Op::N),
    )
    .unwrap();
    assert_eq!(dst, Mat::zeros(2, 4));
    drop(cpu);
    assert!(token.is_serial());
}
