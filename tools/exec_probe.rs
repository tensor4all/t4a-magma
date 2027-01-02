// Standalone investigation. See docs/port-inventory.md for the Cargo manifest.
use colmat::{c64, linalg::matmul::matmul, Accum, Mat, Par};
use std::{num::NonZeroUsize, time::Duration};
use threadteam::{Exec, Pool};

fn probe(mut exec: Exec<'_>, expect_team: bool) {
    for _ in 0..2 {
        tcontract_exec::with_faer_par(exec.reborrow(), |par| {
            assert_eq!(matches!(par, Par::Team(_)), expect_team);
            let a = Mat::from_fn(128, 128, |i, j| c64::new(i as f64, j as f64));
            let mut c = Mat::<c64>::zeros(128, 128);
            matmul(
                c.as_mut(),
                Accum::Replace,
                a.as_ref(),
                a.as_ref(),
                c64::new(1., 0.),
                par,
            );
            // (i k) * k summed over k = 0..127
            assert_eq!(c[(0, 0)], c64::new(0., 127. * 128. * 255. / 6.));
        });
    }
}

fn main() {
    probe(Exec::serial(), false);
    let pool = Pool::builder()
        .threads(2)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    probe(Exec::new(&pool, 2).unwrap(), false);
    let team = pool.into_team(2).unwrap();
    probe(team.exec(2), true);
    probe(team.exec(2).limit(NonZeroUsize::MIN), false);
    team.exec(2).fork(2, |_, child| {
        assert_eq!(child.budget().get(), 1);
        probe(child, false);
    });
}
