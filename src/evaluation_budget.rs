//! A hard bound on the surface evaluations of one run.

use std::fmt::{self, Display, Formatter};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ndarray::{Array1, ArrayView1};

use crate::pes_exploration::PesSurface;

/// Why a [`BudgetedSurface`] gave no energy.
#[derive(Debug)]
pub(crate) enum BudgetedSurfaceError {
    /// The budget is spent, and the surface was not asked.
    Exhausted,
    /// The surface refused the point.
    Surface(String),
}

impl Display for BudgetedSurfaceError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted => formatter.write_str("PES-call budget exhausted"),
            Self::Surface(error) => formatter.write_str(error),
        }
    }
}

/// A surface that answers at most `maximum` calls.
///
/// Every call that reaches the surface counts, also one that the surface
/// refuses. A call beyond the budget does not reach it and does not count.
/// Threads can share one counter.
pub(crate) struct BudgetedSurface<'a, S: ?Sized> {
    surface: &'a S,
    maximum: u64,
    charged: AtomicU64,
    exhausted: AtomicBool,
}

impl<'a, S: ?Sized> BudgetedSurface<'a, S> {
    /// `surface` with a budget of `maximum` evaluations.
    pub(crate) fn new(surface: &'a S, maximum: u64) -> Self {
        Self {
            surface,
            maximum,
            charged: AtomicU64::new(0),
            exhausted: AtomicBool::new(false),
        }
    }

    /// Evaluations that reached the surface.
    pub(crate) fn charged(&self) -> u64 {
        self.charged.load(Ordering::Relaxed)
    }

    /// Whether a call came after the budget was spent.
    pub(crate) fn exhausted(&self) -> bool {
        self.exhausted.load(Ordering::Relaxed)
    }

    /// Takes one evaluation out of the budget. False when none is left.
    fn reserve(&self) -> bool {
        let mut charged = self.charged();
        while charged < self.maximum {
            match self.charged.compare_exchange_weak(
                charged,
                charged + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(present) => charged = present,
            }
        }
        self.exhausted.store(true, Ordering::Relaxed);
        false
    }
}

impl<S> PesSurface for BudgetedSurface<'_, S>
where
    S: PesSurface + ?Sized,
{
    type Error = BudgetedSurfaceError;

    fn evaluate(
        &self,
        coordinates: ArrayView1<'_, f64>,
    ) -> Result<(f64, Array1<f64>), Self::Error> {
        if !self.reserve() {
            return Err(BudgetedSurfaceError::Exhausted);
        }
        self.surface
            .evaluate(coordinates)
            .map_err(|error| BudgetedSurfaceError::Surface(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// `x^2` for `x >= 0`, refused elsewhere. It counts every call.
    #[derive(Default)]
    struct Half {
        calls: AtomicU64,
    }

    impl PesSurface for Half {
        type Error = &'static str;

        fn evaluate(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), Self::Error> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if x[0] < 0.0 {
                return Err("left of the wall");
            }
            Ok((x[0] * x[0], array![2.0 * x[0]]))
        }
    }

    #[test]
    fn a_call_beyond_the_budget_does_not_reach_the_surface() {
        let surface = Half::default();
        let budgeted = BudgetedSurface::new(&surface, 2);
        for _ in 0..2 {
            assert_eq!(
                budgeted.evaluate(array![3.0].view()).unwrap(),
                (9.0, array![6.0])
            );
            assert!(!budgeted.exhausted());
        }
        let refused = budgeted.evaluate(array![3.0].view()).unwrap_err();
        assert!(matches!(refused, BudgetedSurfaceError::Exhausted));
        assert_eq!(refused.to_string(), "PES-call budget exhausted");
        assert!(budgeted.exhausted());
        assert_eq!(budgeted.charged(), 2);
        assert_eq!(surface.calls.into_inner(), 2);
    }

    #[test]
    fn a_point_the_surface_refuses_is_charged() {
        let surface = Half::default();
        let budgeted = BudgetedSurface::new(&surface, 2);
        let refused = budgeted.evaluate(array![-1.0].view()).unwrap_err();
        assert_eq!(refused.to_string(), "left of the wall");
        assert_eq!(budgeted.charged(), 1);
        assert!(!budgeted.exhausted());
    }

    #[test]
    fn threads_share_one_budget() {
        let surface = Half::default();
        let budgeted = BudgetedSurface::new(&surface, 5000);
        let answered: u64 = std::thread::scope(|scope| {
            let workers = [(); 8].map(|()| {
                scope.spawn(|| {
                    let calls = (0..1000).map(|_| budgeted.evaluate(array![1.0].view()));
                    calls.filter(Result::is_ok).count() as u64
                })
            });
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .sum()
        });
        assert_eq!(answered, 5000);
        assert_eq!(budgeted.charged(), 5000);
        assert!(budgeted.exhausted());
        assert_eq!(surface.calls.into_inner(), 5000);
    }
}
