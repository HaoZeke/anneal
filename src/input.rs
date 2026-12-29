//! Checks of what a caller hands to a search.
//!
//! `eindir_core::Bounds::new` panics on an inverted box and accepts an
//! infinite one. [`try_search_box`] and [`try_bounds`] build the same value
//! and return an [`InputError`] instead. The checked form of each driver
//! applies the same rules to the box of its objective, because the fields of
//! `Bounds` are public and a box can be changed after it was built.

use eindir_core::Bounds;
use ndarray::{Array1, Array2, ArrayView1};
use num_traits::Float;

use crate::error::InputError;

/// Membership tolerance of a box built for a search.
const SEARCH_SLACK: f64 = 1e-9;

pub(crate) fn argument(message: impl Into<String>) -> InputError {
    InputError::Argument(message.into())
}

fn refused_box(message: impl Into<String>) -> InputError {
    InputError::Bounds(message.into())
}

/// The box `[low, high]` with membership tolerance `slack`.
///
/// Refuses sides of different lengths, a side that is not a number, a pair
/// out of order, and a negative or NaN `slack`: what `Bounds::new` asserts,
/// and NaN. An infinite side is allowed, since a box can describe a domain
/// that no search samples. A search needs [`try_search_box`].
///
/// ```
/// use anneal_core::{InputError, try_bounds};
/// use ndarray::array;
/// assert_eq!(try_bounds(array![0.0], array![1.0], 0.0).unwrap().dims, 1);
/// let refused = try_bounds(array![1.0], array![0.0], 0.0);
/// assert!(matches!(refused, Err(InputError::Bounds(_))));
/// ```
pub fn try_bounds(
    low: Array1<f64>,
    high: Array1<f64>,
    slack: f64,
) -> Result<Bounds<f64>, InputError> {
    same_length(&low, &high)?;
    if slack.is_nan() || slack < 0.0 {
        return Err(refused_box(format!(
            "slack must be a number that is not negative (got {slack})"
        )));
    }
    for (i, (&lo, &hi)) in low.iter().zip(high.iter()).enumerate() {
        if lo.is_nan() || hi.is_nan() {
            return Err(refused_box(format!(
                "low[{i}] and high[{i}] must be numbers (got {lo}, {hi})"
            )));
        }
        if lo > hi {
            return Err(refused_box(format!(
                "low[{i}] must not exceed high[{i}] (got {lo}, {hi})"
            )));
        }
    }
    Ok(Bounds::new(low, high, slack))
}

/// A box that every driver can search: finite, with `low < high` on each axis.
///
/// ```
/// use anneal_core::{InputError, try_search_box};
/// use ndarray::array;
/// assert!(try_search_box(array![-1.0], array![1.0]).is_ok());
/// for high in [f64::INFINITY, f64::NAN, -1.0, -2.0] {
///     let refused = try_search_box(array![-1.0], array![high]);
///     assert!(matches!(refused, Err(InputError::Bounds(_))));
/// }
/// ```
pub fn try_search_box(low: Array1<f64>, high: Array1<f64>) -> Result<Bounds<f64>, InputError> {
    check_sides(&low, &high, false)?;
    Ok(Bounds::new(low, high, SEARCH_SLACK))
}

/// As [`try_search_box`], with `low == high` allowed on an axis.
///
/// The drivers that keep such an axis where it is are the polishes and
/// scouts of [`crate::methods::local_polish`], the Langevin drivers, the
/// additive independence sampler, the box ensembles and
/// [`crate::try_run_rs_qmc_variant_from`].
pub fn try_search_box_with_fixed_axes(
    low: Array1<f64>,
    high: Array1<f64>,
) -> Result<Bounds<f64>, InputError> {
    check_sides(&low, &high, true)?;
    Ok(Bounds::new(low, high, SEARCH_SLACK))
}

fn same_length(low: &Array1<f64>, high: &Array1<f64>) -> Result<(), InputError> {
    if low.len() == high.len() {
        return Ok(());
    }
    Err(refused_box(format!(
        "low and high must have the same length (got {} and {})",
        low.len(),
        high.len()
    )))
}

fn check_sides(low: &Array1<f64>, high: &Array1<f64>, fixed: bool) -> Result<(), InputError> {
    same_length(low, high)?;
    if low.is_empty() {
        return Err(refused_box("bounds must have at least one dimension"));
    }
    let mut total_width = 0.0;
    for (i, (&lo, &hi)) in low.iter().zip(high.iter()).enumerate() {
        // Reflection folds with period 2 (hi - lo), and the drivers average
        // widths across axes, so both must stay finite.
        if !lo.is_finite() || !hi.is_finite() || !(2.0 * (hi - lo)).is_finite() {
            return Err(refused_box(format!(
                "bounds must be finite, with a finite width, at dimension {i}"
            )));
        }
        total_width += hi - lo;
        if !total_width.is_finite() {
            return Err(refused_box(
                "the box is too wide: the sum of its widths is not finite",
            ));
        }
        if lo > hi || (!fixed && lo == hi) {
            let relation = if fixed {
                "less than or equal to"
            } else {
                "strictly less than"
            };
            return Err(refused_box(format!(
                "low[{i}] must be {relation} high[{i}] (got {lo}, {hi})"
            )));
        }
    }
    Ok(())
}

fn check_box(bounds: &Bounds<f64>, fixed: bool) -> Result<(), InputError> {
    check_sides(&bounds.low, &bounds.high, fixed)?;
    if bounds.dims != bounds.low.len() {
        return Err(refused_box(format!(
            "the box says {} dimensions and has sides of length {}",
            bounds.dims,
            bounds.low.len()
        )));
    }
    Ok(())
}

/// Refuse a box with an axis that a uniform draw cannot sample.
pub(crate) fn search_box(bounds: &Bounds<f64>) -> Result<(), InputError> {
    check_box(bounds, false)
}

/// Refuse a box that a driver with fixed axes cannot use.
pub(crate) fn search_box_with_fixed_axes(bounds: &Bounds<f64>) -> Result<(), InputError> {
    check_box(bounds, true)
}

pub(crate) fn finite(name: &str, value: f64) -> Result<(), InputError> {
    if value.is_finite() {
        return Ok(());
    }
    Err(argument(format!("{name} must be finite (got {value})")))
}

pub(crate) fn positive(name: &str, value: f64) -> Result<(), InputError> {
    if value.is_finite() && value > 0.0 {
        return Ok(());
    }
    Err(argument(format!(
        "{name} must be finite and positive (got {value})"
    )))
}

pub(crate) fn non_negative(name: &str, value: f64) -> Result<(), InputError> {
    if value.is_finite() && value >= 0.0 {
        return Ok(());
    }
    Err(argument(format!(
        "{name} must be finite and non-negative (got {value})"
    )))
}

pub(crate) fn above_one(name: &str, value: f64) -> Result<(), InputError> {
    if value.is_finite() && value > 1.0 {
        return Ok(());
    }
    Err(argument(format!(
        "{name} must be finite and greater than 1 (got {value})"
    )))
}

pub(crate) fn fraction(name: &str, value: f64) -> Result<(), InputError> {
    if (0.0..=1.0).contains(&value) {
        return Ok(());
    }
    Err(argument(format!("{name} must be in [0, 1] (got {value})")))
}

/// Parameter of an annealing schedule or move.
pub(crate) fn positive_and_finite<T: Float>(name: &str, value: T) -> Result<(), InputError> {
    if value.is_finite() && value > T::zero() {
        return Ok(());
    }
    Err(argument(format!("{name} must be positive and finite")))
}

/// Calls that `n_chains` chains make: one at the start and one a step.
#[cfg(any(feature = "python", test))]
pub(crate) fn evaluation_count(
    n_epochs: usize,
    steps_per_epoch: usize,
    n_chains: usize,
) -> Result<usize, InputError> {
    if n_epochs == 0 || steps_per_epoch == 0 || n_chains == 0 {
        return Err(argument(
            "n_epochs, steps_per_epoch and n_chains must be positive",
        ));
    }
    n_epochs
        .checked_mul(steps_per_epoch)
        .and_then(|steps| steps.checked_add(1))
        .and_then(|calls| calls.checked_mul(n_chains))
        .ok_or_else(|| argument("evaluation count overflows usize"))
}

/// Visiting index of the Tsallis schedule and move.
pub(crate) fn visiting_index(value: f64) -> Result<(), InputError> {
    if value > 1.0 && value < 3.0 {
        return Ok(());
    }
    Err(argument(format!("q_v must lie in (1, 3) (got {value})")))
}

pub(crate) fn least(n: usize, least: usize, message: &str) -> Result<(), InputError> {
    if n >= least {
        return Ok(());
    }
    Err(argument(message))
}

pub(crate) fn at_least(name: &str, value: usize, least: usize) -> Result<(), InputError> {
    if value >= least {
        return Ok(());
    }
    if least == 1 {
        return Err(argument(format!("{name} must be positive")));
    }
    Err(argument(format!(
        "{name} must be at least {least} (got {value})"
    )))
}

pub(crate) fn finite_values(name: &str, values: ArrayView1<f64>) -> Result<(), InputError> {
    match values.iter().position(|value| !value.is_finite()) {
        Some(i) => Err(argument(format!(
            "{name}[{i}] is not finite (got {})",
            values[i]
        ))),
        None => Ok(()),
    }
}

/// Refuse a start of the wrong length or with a value that is not finite.
/// Its driver clips the rest onto the box.
pub(crate) fn start(
    name: &str,
    values: ArrayView1<f64>,
    bounds: &Bounds<f64>,
) -> Result<(), InputError> {
    if values.len() != bounds.dims {
        return Err(argument(format!(
            "{name} has length {} but low and high have length {}",
            values.len(),
            bounds.dims
        )));
    }
    finite_values(name, values)
}

/// As [`start`], for the drivers that do not clip.
pub(crate) fn start_inside(
    name: &str,
    values: ArrayView1<f64>,
    bounds: &Bounds<f64>,
) -> Result<(), InputError> {
    start(name, values, bounds)?;
    for (i, &value) in values.iter().enumerate() {
        let (lo, hi) = (bounds.low[i], bounds.high[i]);
        if value < lo || value > hi {
            return Err(argument(format!(
                "{name}[{i}] = {value} lies outside [{lo}, {hi}]"
            )));
        }
    }
    Ok(())
}

/// Ask the allocator for `numbers` floats and give them back. `numbers` is
/// `None` when the count overflowed. Without this the allocator aborts the
/// process, which no caller can handle.
pub(crate) fn reserve(what: &str, numbers: Option<usize>) -> Result<(), InputError> {
    numbers
        .filter(|&numbers| crate::memory::reserve_vectors(numbers, 1).is_ok())
        .map(|_| ())
        .ok_or_else(|| InputError::Memory(format!("{what} is too large to allocate")))
}

/// Checked form of [`eindir_core::low_discrepancy_points`].
///
/// # Errors
///
/// [`InputError::Bounds`] for a box that is not finite or not ordered, and
/// [`InputError::Memory`] for more points than the allocator can hold.
pub fn try_low_discrepancy_points(
    bounds: &Bounds<f64>,
    n: usize,
    skip: u64,
) -> Result<Array2<f64>, InputError> {
    search_box_with_fixed_axes(bounds)?;
    reserve(&format!("n = {n} points"), n.checked_mul(bounds.dims))?;
    Ok(eindir_core::low_discrepancy_points(bounds, n, skip))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_box_changed_after_it_was_built_is_refused() {
        let mut bounds = Bounds::new(array![0.0, 0.0], array![1.0, 1.0], 0.0);
        assert!(search_box(&bounds).is_ok());
        bounds.high[1] = 0.0;
        assert!(search_box(&bounds).is_err());
        assert!(search_box_with_fixed_axes(&bounds).is_ok());
        bounds.high[1] = -1.0;
        assert!(search_box_with_fixed_axes(&bounds).is_err());
        bounds.high[1] = 1.0;
        bounds.dims = 3;
        assert!(search_box(&bounds).is_err());
    }

    #[test]
    fn a_box_with_a_width_that_overflows_is_refused() {
        for (low, high) in [
            (array![-1e308], array![1e308]),
            (array![-5e307], array![5e307]),
            (array![-4e307, -4e307, -4e307], array![4e307, 4e307, 4e307]),
        ] {
            let refused = try_search_box(low, high);
            assert!(matches!(refused, Err(InputError::Bounds(_))));
        }
    }

    #[test]
    fn a_count_that_overflows_or_that_no_machine_holds_is_a_memory_error() {
        assert!(reserve("a list", Some(8)).is_ok());
        for numbers in [None, Some(usize::MAX), Some(1 << 60)] {
            assert!(matches!(
                reserve("a list", numbers),
                Err(InputError::Memory(_))
            ));
        }
    }

    #[test]
    fn a_run_of_no_step_or_of_more_calls_than_a_word_counts_is_refused() {
        assert_eq!(evaluation_count(3, 4, 5), Ok(65));
        for (epochs, steps, chains) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
            assert!(evaluation_count(epochs, steps, chains).is_err());
        }
        for (epochs, steps, chains) in [(1 << 32, 1 << 32, 1), (1, usize::MAX, 1), (1, 1, 1 << 63)]
        {
            assert!(evaluation_count(epochs, steps, chains).is_err());
        }
    }

    #[test]
    fn a_comparison_does_not_let_nan_through() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(finite("x", value).is_err());
            assert!(positive("x", value).is_err());
            assert!(non_negative("x", value).is_err());
            assert!(above_one("x", value).is_err());
            assert!(fraction("x", value).is_err());
            assert!(visiting_index(value).is_err());
        }
    }
}
