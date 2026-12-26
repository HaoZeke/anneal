//! pyo3 entry point for `anneal._core`. Exposes the three preset variants
//! (Boltzmann / Fast / Gsa), a `History` wrapper, and a `run` function
//! that dispatches on the preset type. The Python objective is a callable from
//! an ndarray to a scalar plus `Bounds` for sampling and dimensionality.
//!
//! Internally, `run` wraps the Python callable in a thin `Objective<f64>`
//! adapter that re-acquires the GIL per `eval`. This is acceptable when
//! evaluation cost dominates the per-call GIL overhead (~hundreds of ns),
//! which is true for any non-toy objective.
//!
//! Replica-spawning pyfunctions must `with_replica_threads` so this
//! frame is not still holding the GIL when workers attach. Holding it
//! deadlocks: workers wait for the GIL, this frame waits for
//! `thread::scope` to join. Box search (`ensemble_optimize`) drops
//! the GIL around the native hop so a Python objective can be called
//! back.

// Python-callable signatures mirror stable keyword APIs.
#![allow(clippy::too_many_arguments)]

use ndarray::{Array1, ArrayView1};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat};
use rand::SeedableRng;

use eindir_core::py_objective::{PyBounds as EindirPyBounds, PyObjective};
use eindir_core::{Bounds, Objective};

use crate::history::History;
use crate::variant::{boltzmann_in_box, fast_in_box, gsa_in_box};

mod cluster_config;
mod device;
mod errors;
mod landfold;
mod portfolio_peers;
mod potentials;

use cluster_config::PyClusterConfig;

/// Drop the GIL before native search that may call back into Python.
///
/// [`CallableObjective::eval`] attaches the GIL on the worker thread.
/// If this frame still holds it, every worker blocks in `attach` and
/// the caller blocks in `join`.
fn with_replica_threads<F, T>(py: Python<'_>, f: F) -> T
where
    F: FnOnce() -> T + Send,
    T: Send,
{
    py.detach(f)
}

/// Validate a box for methods that sample every coordinate uniformly.
fn validate_box_bounds(low: &[f64], high: &[f64]) -> PyResult<()> {
    validate_box_domain(low, high, false)
}

/// Fixed coordinates are valid only for drivers that preserve those axes.
fn validate_box_domain(low: &[f64], high: &[f64], allow_fixed: bool) -> PyResult<()> {
    if low.len() != high.len() {
        return Err(crate::python::errors::bounds_error(
            "low and high must have the same length",
        ));
    }
    if low.is_empty() {
        return Err(crate::python::errors::bounds_error(
            "bounds must have at least one dimension",
        ));
    }
    let mut total_width = 0.0;
    for (i, (&lo, &hi)) in low.iter().zip(high.iter()).enumerate() {
        // Reflection folds with period 2 (hi - lo), and the drivers average
        // widths across axes, so both must stay finite.
        if !lo.is_finite() || !hi.is_finite() || !(2.0 * (hi - lo)).is_finite() {
            return Err(crate::python::errors::bounds_error(format!(
                "bounds must be finite, with a finite width, at dimension {i}"
            )));
        }
        total_width += hi - lo;
        if !total_width.is_finite() {
            return Err(crate::python::errors::bounds_error(
                "the box is too wide: the sum of its widths is not finite",
            ));
        }
        if lo > hi || (!allow_fixed && lo == hi) {
            let relation = if allow_fixed {
                "less than or equal to"
            } else {
                "strictly less than"
            };
            return Err(crate::python::errors::bounds_error(format!(
                "low[{i}] must be {relation} high[{i}] (got {lo}, {hi})"
            )));
        }
    }
    Ok(())
}

/// Reject the inputs that make `Bounds::new` panic, and a coordinate that is
/// not a number. A panic would surface as `PanicException`, a `BaseException`.
fn check_bounds_arrays(low: &[f64], high: &[f64], slack: f64) -> PyResult<()> {
    if low.len() != high.len() {
        return Err(crate::python::errors::bounds_error(format!(
            "low and high must have the same length (got {} and {})",
            low.len(),
            high.len()
        )));
    }
    if slack.is_nan() || slack < 0.0 {
        return Err(crate::python::errors::bounds_error(format!(
            "slack must be a number that is not negative (got {slack})"
        )));
    }
    if let Some(i) = low
        .iter()
        .zip(high)
        .position(|(&lo, &hi)| lo.is_nan() || hi.is_nan())
    {
        return Err(crate::python::errors::bounds_error(format!(
            "low[{i}] and high[{i}] must be numbers (got {}, {})",
            low[i], high[i]
        )));
    }
    if let Some(i) = low.iter().zip(high).position(|(&lo, &hi)| lo > hi) {
        return Err(crate::python::errors::bounds_error(format!(
            "low[{i}] must not exceed high[{i}] (got {}, {})",
            low[i], high[i]
        )));
    }
    Ok(())
}

/// Build an `eindir-core` box after checking its arrays and slack.
#[pyfunction]
#[pyo3(signature = (low, high, slack=1e-6))]
fn make_bounds<'py>(
    py: Python<'py>,
    low: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
    slack: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let low_view: PyReadonlyArray1<'_, f64> = low.extract()?;
    let high_view: PyReadonlyArray1<'_, f64> = high.extract()?;
    check_bounds_arrays(
        &low_view.as_array().to_vec(),
        &high_view.as_array().to_vec(),
        slack,
    )?;
    py.get_type::<EindirPyBounds>().call1((low, high, slack))
}

fn py_view1<'py>(py: Python<'py>, x: ArrayView1<f64>) -> Bound<'py, PyArray1<f64>> {
    match x.as_slice() {
        Some(sl) => PyArray1::from_slice(py, sl),
        None => PyArray1::from_vec(py, x.iter().copied().collect()),
    }
}

fn require_positive_budget(budget: usize) -> PyResult<()> {
    if budget == 0 {
        Err(crate::python::errors::invalid_argument(
            "budget must be positive",
        ))
    } else {
        Ok(())
    }
}

/// Shared box parse: finite ordered bounds and an optional start.
fn parse_box(
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<(Bounds<f64>, usize, Option<Array1<f64>>)> {
    parse_box_domain(low, high, x0, false)
}

fn parse_box_domain(
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    allow_fixed: bool,
) -> PyResult<(Bounds<f64>, usize, Option<Array1<f64>>)> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    validate_box_domain(&low_vec, &high_vec, allow_fixed)?;
    let dim = low_vec.len();
    let x0 = if let Some(x0) = x0 {
        let sl = x0.as_slice()?;
        if sl.len() != dim {
            return Err(crate::python::errors::invalid_argument(format!(
                "x0 length {} does not match dimension {}",
                sl.len(),
                dim
            )));
        }
        Some(Array1::from_vec(sl.to_vec()))
    } else {
        None
    };
    Ok((
        Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9),
        dim,
        x0,
    ))
}

struct ParsedBoxSearch {
    bounds: Bounds<f64>,
    dim: usize,
    x0: Option<Array1<f64>>,
    history: crate::methods::ensemble::HistoryMode,
    membership: crate::methods::minima_hopping::HistoryMembership,
}

fn parse_box_search(
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    replicas: usize,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    history: &str,
    membership: &str,
) -> PyResult<ParsedBoxSearch> {
    require_positive_budget(budget)?;
    if replicas == 0 {
        return Err(crate::python::errors::invalid_argument(
            "replicas must be positive",
        ));
    }
    let (bounds, dim, x0) = parse_box_domain(low, high, x0, true)?;
    let history = match history {
        "none" | "no" => crate::methods::ensemble::HistoryMode::None,
        "private" => crate::methods::ensemble::HistoryMode::Private,
        "shared" => crate::methods::ensemble::HistoryMode::Shared,
        other => {
            return Err(crate::python::errors::invalid_argument(format!(
                "history must be none, private, or shared, got {other:?}"
            )));
        }
    };
    let membership = crate::methods::minima_hopping::HistoryMembership::parse(Some(membership))
        .map_err(crate::python::errors::invalid_argument)?;
    Ok(ParsedBoxSearch {
        bounds,
        dim,
        x0,
        history,
        membership,
    })
}

fn validate_max_evals(max_evals: Option<usize>) -> PyResult<()> {
    if max_evals == Some(0) {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must be at least 1: the start costs one evaluation",
        ));
    }
    Ok(())
}

/// Reads an optional starting point and refuses one that the box drivers
/// could not start from: wrong length, non-finite, or outside `[low, high]`.
/// Length of a state of `n` points. A length that overflows is a bad
/// argument, not an allocation that failed.
fn state_length(n: usize, per_point: usize) -> PyResult<usize> {
    crate::memory::state_len(n, per_point).map_err(|_| {
        crate::python::errors::invalid_argument(format!(
            "n = {n} is too large: {per_point}*n does not fit in a machine word"
        ))
    })
}

/// Ask the allocator for the working set of a search over `n` points with a
/// state of `len` numbers. A refusal is `MemoryError`.
fn reserve_working_set_for(n: usize, len: usize) -> PyResult<()> {
    use crate::memory::{SizeError, reserve_working_set};

    reserve_working_set(n, len).map_err(|err| match err {
        SizeError::Overflow => pyo3::exceptions::PyMemoryError::new_err(format!(
            "n = {n} is too large: its working set does not fit in a machine word"
        )),
        SizeError::Unavailable { bytes } => pyo3::exceptions::PyMemoryError::new_err(format!(
            "n = {n} needs a working set of {bytes} bytes and the allocator refused it"
        )),
    })
}

fn read_x0(
    x0: Option<PyReadonlyArray1<'_, f64>>,
    low: &[f64],
    high: &[f64],
) -> PyResult<Option<Array1<f64>>> {
    let Some(x0) = x0 else {
        return Ok(None);
    };
    let values = x0.as_slice()?.to_vec();
    if values.len() != low.len() {
        return Err(crate::python::errors::invalid_argument(format!(
            "x0 has length {} but low and high have length {}",
            values.len(),
            low.len()
        )));
    }
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(crate::python::errors::invalid_argument(format!(
                "x0[{i}] is not finite"
            )));
        }
        if v < low[i] || v > high[i] {
            return Err(crate::python::errors::invalid_argument(format!(
                "x0[{i}] = {v} lies outside [{}, {}]",
                low[i], high[i]
            )));
        }
    }
    Ok(Some(Array1::from_vec(values)))
}

/// Like `read_x0`, but a finite start outside the box is clipped onto it.
fn read_x0_clipped(
    x0: Option<PyReadonlyArray1<'_, f64>>,
    low: &[f64],
    high: &[f64],
) -> PyResult<Option<Array1<f64>>> {
    let Some(x0) = x0 else {
        return Ok(None);
    };
    let mut values = x0.as_slice()?.to_vec();
    if values.len() != low.len() {
        return Err(crate::python::errors::invalid_argument(format!(
            "x0 has length {} but low and high have length {}",
            values.len(),
            low.len()
        )));
    }
    for (i, v) in values.iter_mut().enumerate() {
        if !v.is_finite() {
            return Err(crate::python::errors::invalid_argument(format!(
                "x0[{i}] is not finite"
            )));
        }
        if low[i] <= high[i] {
            *v = v.clamp(low[i], high[i]);
        }
    }
    Ok(Some(Array1::from_vec(values)))
}

// ---------------------------------------------------------------------------
// Preset parameter holders.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Enhanced-sampling bias.
//
// The manuscript's Obj-slot transform, `F_eff(x) = F(x) + V(s(x))`, had no
// Python surface: the bias module existed in the core and could not be reached
// from the installed package. A driver written against the bindings therefore
// could not use the transform the method is described in terms of.
// ---------------------------------------------------------------------------

/// Well-tempered bias keyed on basin identity rather than a collective
/// variable.
///
/// A grid bias must be told which projection to watch, and fails silently when
/// the competing structures do not separate along it. Keying on identity
/// removes the choice: two states are the same basin when their fingerprints
/// lie within `merge_radius`.
///
/// States are flattened `(n_points, 3)` point sets, fingerprinted by sorted
/// pairwise distances, which is invariant to permutation, translation and
/// rotation.
#[pyclass(name = "BasinBias")]
pub struct PyBasinBias {
    inner: crate::bias::BasinBias<crate::bias::SortedPairs>,
}

#[pymethods]
impl PyBasinBias {
    #[new]
    #[pyo3(signature = (n_points, merge_radius = 1e-2, w0 = 0.25, gamma = 5.0))]
    fn new(n_points: usize, merge_radius: f64, w0: f64, gamma: f64) -> PyResult<Self> {
        if n_points < 2 {
            return Err(crate::python::errors::invalid_argument(
                "n_points must be at least 2",
            ));
        }
        if !gamma.is_finite()
            || !(gamma > 1.0)
            || !w0.is_finite()
            || !(w0 >= 0.0)
            || !merge_radius.is_finite()
            || !(merge_radius > 0.0)
        {
            return Err(crate::python::errors::invalid_argument(
                "require finite gamma > 1, w0 >= 0, merge_radius > 0",
            ));
        }
        Ok(Self {
            inner: crate::bias::BasinBias::new(
                crate::bias::SortedPairs { n_points },
                merge_radius,
                w0,
                gamma,
            ),
        })
    }

    /// Accumulated bias at the basin containing `x`; zero for an unseen basin.
    ///
    /// The numpy bridge yields arrays from a different ndarray release than the
    /// core is built against, so the buffer is reborrowed through a slice.
    fn potential(&self, x: numpy::PyReadonlyArray1<f64>) -> PyResult<f64> {
        use crate::bias::Bias;
        let slice = x
            .as_slice()
            .map_err(|_| crate::python::errors::invalid_argument("x must be contiguous"))?;
        let v = ndarray::ArrayView1::from(slice);
        let s = self.inner.cv(v);
        Ok(self.inner.potential(s.view()))
    }

    /// Raise the bias on the basin containing `x`, registering it if unseen.
    fn deposit(&mut self, x: numpy::PyReadonlyArray1<f64>, temp: f64) -> PyResult<()> {
        use crate::bias::Bias;
        if !(temp > 0.0) {
            return Err(crate::python::errors::invalid_argument("temp must be > 0"));
        }
        let slice = x
            .as_slice()
            .map_err(|_| crate::python::errors::invalid_argument("x must be contiguous"))?;
        let v = ndarray::ArrayView1::from(slice);
        let s = self.inner.cv(v);
        self.inner.deposit(s.view(), temp);
        Ok(())
    }

    /// Distinct basins registered so far.
    #[getter]
    fn n_basins(&self) -> usize {
        self.inner.n_basins()
    }

    /// Deepest accumulated bias over all basins.
    #[getter]
    fn deepest(&self) -> f64 {
        self.inner.deepest()
    }

    /// Good-Turing missing mass: share of basins seen exactly once, estimating
    /// the chance the next visit opens a new one.
    #[getter]
    fn missing_mass(&self) -> f64 {
        self.inner.missing_mass()
    }

    /// Euclidean merge radius for basin assignment.
    #[getter]
    fn merge_radius(&self) -> f64 {
        self.inner.merge_radius()
    }

    #[setter]
    fn set_merge_radius(&mut self, radius: f64) -> PyResult<()> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(crate::python::errors::invalid_argument(
                "merge_radius must be finite and positive",
            ));
        }
        self.inner.set_merge_radius(radius);
        Ok(())
    }

    /// Base hill height deposited on each basin visit.
    #[getter]
    fn height(&self) -> f64 {
        self.inner.height()
    }

    #[setter]
    fn set_height(&mut self, w0: f64) -> PyResult<()> {
        if !w0.is_finite() || w0 < 0.0 {
            return Err(crate::python::errors::invalid_argument(
                "height must be finite and non-negative",
            ));
        }
        self.inner.set_height(w0);
        Ok(())
    }

    /// Accumulated bias depth at basin index `i`.
    fn well_depth(&self, i: usize) -> PyResult<f64> {
        if i >= self.inner.n_basins() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "basin index {i} out of range for n_basins = {}",
                self.inner.n_basins()
            )));
        }
        Ok(self.inner.well_depth(i))
    }

    /// Recorded basins as `(center, depth)` pairs in creation order.
    fn wells<'py>(&self, py: Python<'py>) -> Vec<(Bound<'py, PyArray1<f64>>, f64)> {
        self.inner
            .wells()
            .into_iter()
            .map(|(c, d)| (PyArray1::from_vec(py, c.to_vec()), d))
            .collect()
    }

    /// Up to `count` basins ordered by descending accumulated depth.
    fn deepest_wells<'py>(
        &self,
        py: Python<'py>,
        count: usize,
    ) -> Vec<(Bound<'py, PyArray1<f64>>, f64)> {
        self.inner
            .deepest_wells(count)
            .into_iter()
            .map(|(c, d)| (PyArray1::from_vec(py, c.to_vec()), d))
            .collect()
    }

    /// Retains at most `cap` basins, keeping the deepest wells.
    fn cap_basins(&mut self, cap: usize) {
        self.inner.cap_basins(cap);
    }

    fn __repr__(&self) -> String {
        format!(
            "BasinBias(n_basins={}, deepest={:?}, missing_mass={:?})",
            self.inner.n_basins(),
            self.inner.deepest(),
            self.inner.missing_mass()
        )
    }
}

/// Boltzmann preset parameters: initial temperature and Gaussian step size.
#[pyclass(name = "Boltzmann")]
#[derive(Clone, Copy, Debug)]
pub struct PyBoltzmann {
    /// Initial temperature `T_0`.
    #[pyo3(get, set)]
    pub t_init: f64,
    /// Gaussian per-component standard deviation.
    #[pyo3(get, set)]
    pub sigma: f64,
}

#[pymethods]
impl PyBoltzmann {
    #[new]
    #[pyo3(signature = (t_init = 1.0, sigma = 0.5))]
    fn new(t_init: f64, sigma: f64) -> Self {
        Self { t_init, sigma }
    }

    fn __repr__(&self) -> String {
        format!(
            "Boltzmann(t_init={:?}, sigma={:?})",
            self.t_init, self.sigma
        )
    }
}

/// Fast SA preset parameters: initial temperature and Cauchy scale.
#[pyclass(name = "Fast")]
#[derive(Clone, Copy, Debug)]
pub struct PyFast {
    /// Initial temperature `T_0`.
    #[pyo3(get, set)]
    pub t_init: f64,
    /// Cauchy per-component scale.
    #[pyo3(get, set)]
    pub gamma: f64,
}

#[pymethods]
impl PyFast {
    #[new]
    #[pyo3(signature = (t_init = 1.0, gamma = 0.5))]
    fn new(t_init: f64, gamma: f64) -> Self {
        Self { t_init, gamma }
    }

    fn __repr__(&self) -> String {
        format!("Fast(t_init={:?}, gamma={:?})", self.t_init, self.gamma)
    }
}

/// GSA preset parameters: initial temperature and Tsallis indices.
#[pyclass(name = "Gsa")]
#[derive(Clone, Copy, Debug)]
pub struct PyGsa {
    /// Initial temperature `T_0`.
    #[pyo3(get, set)]
    pub t_init: f64,
    /// Visiting index `q_v in (1, 3)`.
    #[pyo3(get, set)]
    pub q_v: f64,
    /// Acceptance index `q_a` (`1.0` collapses to Metropolis).
    #[pyo3(get, set)]
    pub q_a: f64,
}

#[pymethods]
impl PyGsa {
    #[new]
    #[pyo3(signature = (t_init = 1.0, q_v = 2.62, q_a = 1.7))]
    fn new(t_init: f64, q_v: f64, q_a: f64) -> Self {
        Self { t_init, q_v, q_a }
    }

    fn __repr__(&self) -> String {
        format!(
            "Gsa(t_init={:?}, q_v={:?}, q_a={:?})",
            self.t_init, self.q_v, self.q_a
        )
    }
}

// ---------------------------------------------------------------------------
// History wrapper.
// ---------------------------------------------------------------------------

/// Per-epoch summary line exposed to Python.
#[pyclass(name = "EpochLine")]
#[derive(Clone, Debug)]
pub struct PyEpochLine {
    /// Zero-based epoch index.
    #[pyo3(get)]
    pub epoch: usize,
    /// Temperature at this epoch.
    #[pyo3(get)]
    pub temp: f64,
    /// Proposals accepted in this epoch.
    #[pyo3(get)]
    pub accepted: usize,
    /// Proposals rejected in this epoch.
    #[pyo3(get)]
    pub rejected: usize,
    /// Best objective value seen up to and including this epoch.
    #[pyo3(get)]
    pub best_val: f64,
}

/// Run history exposed to Python.
#[pyclass(name = "History")]
#[derive(Clone, Debug)]
pub struct PyHistory {
    /// Per-epoch summary lines, in epoch order.
    #[pyo3(get)]
    pub epochs: Vec<PyEpochLine>,
    /// Best position seen across the entire run.
    #[pyo3(get)]
    pub best_pos: Vec<f64>,
    /// Best objective value seen across the entire run.
    #[pyo3(get)]
    pub best_val: f64,
    /// Robust rolling mean-shift diagnostic, one flag per epoch.
    #[pyo3(get)]
    pub stationarity_flags: Vec<bool>,
}

#[pymethods]
impl PyHistory {
    /// Total proposals accepted across all epochs.
    #[getter]
    fn total_accepted(&self) -> usize {
        self.epochs.iter().map(|e| e.accepted).sum()
    }

    /// Total proposals rejected across all epochs.
    #[getter]
    fn total_rejected(&self) -> usize {
        self.epochs.iter().map(|e| e.rejected).sum()
    }
}

impl From<History> for PyHistory {
    fn from(h: History) -> Self {
        Self {
            epochs: h
                .epochs
                .into_iter()
                .map(|e| PyEpochLine {
                    epoch: e.epoch,
                    temp: e.temp,
                    accepted: e.accepted,
                    rejected: e.rejected,
                    best_val: e.best_val,
                })
                .collect(),
            best_pos: h.best.pos.to_vec(),
            best_val: h.best.val,
            stationarity_flags: h.stationarity_flags,
        }
    }
}

// ---------------------------------------------------------------------------
// Objective adapter wrapping a Python callable.
// ---------------------------------------------------------------------------

/// What the Python callbacks of one driver call did that a float cannot carry.
///
/// An ordinary exception is scored as the worst value and counted: budget
/// counters stop a driver by raising once their ledger is spent. Anything
/// else ends the run: `KeyboardInterrupt`, `SystemExit`, or a return value
/// that is not a number. Once a run is ending, no further callback is made,
/// and the driver call re-raises the exception when it returns.
#[derive(Default)]
struct CallbackErrors {
    fatal: std::sync::Mutex<Option<PyErr>>,
    aborted: std::sync::Arc<std::sync::atomic::AtomicBool>,
    scored: std::sync::atomic::AtomicUsize,
    first_scored: std::sync::Mutex<Option<String>>,
}

impl CallbackErrors {
    fn aborted(&self) -> bool {
        self.aborted.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The flag an ending run raises, for a ledger that should close with it.
    fn abort_flag(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        std::sync::Arc::clone(&self.aborted)
    }

    fn record(&self, py: Python<'_>, err: PyErr) {
        if err.is_instance_of::<pyo3::exceptions::PyException>(py) {
            let previous = self
                .scored
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if previous == 0 {
                *self
                    .first_scored
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(err.to_string());
            }
        } else {
            self.abort(err);
        }
    }

    fn abort(&self, err: PyErr) {
        let mut fatal = self
            .fatal
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if fatal.is_none() {
            *fatal = Some(err);
        }
        self.aborted
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// A number from a callback's return value, or the end of the run.
    fn float(&self, py: Python<'_>, value: &Py<PyAny>) -> f64 {
        match value.extract::<f64>(py) {
            Ok(v) if v.is_nan() => f64::INFINITY,
            Ok(v) => v,
            Err(_) => {
                let kind = value
                    .bind(py)
                    .get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|_| "unknown".to_owned());
                self.abort(pyo3::exceptions::PyTypeError::new_err(format!(
                    "obj_fn must return a float, got {kind}"
                )));
                f64::INFINITY
            }
        }
    }

    /// Re-raises the exception that ended the run, and warns once when
    /// ordinary exceptions were scored as the worst value.
    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(err) = self
            .fatal
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(err);
        }
        let scored = self.scored.load(std::sync::atomic::Ordering::Relaxed);
        if scored > 0 {
            let first = self
                .first_scored
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .unwrap_or_default();
            let message = std::ffi::CString::new(format!(
                "a callback raised {scored} exception(s): an objective call that raised was scored as the worst value and a gradient call as zero; the first was: {first}"
            ))
            .unwrap_or_default();
            let category = py.get_type::<pyo3::exceptions::PyRuntimeWarning>();
            PyErr::warn(py, category.as_any(), &message, 2)?;
        }
        Ok(())
    }
}

/// Internal objective adapter: a Python callable plus a `Bounds`.
/// Holds the GIL per `eval` call. `Py<PyAny>` is `Send + Sync` because
/// pyo3 ref-counts atomically and gates dereferencing on the GIL.
struct CallableObjective {
    fn_: Py<PyAny>,
    bounds: Bounds<f64>,
    errors: std::sync::Arc<CallbackErrors>,
}

impl CallableObjective {
    fn new(fn_: Py<PyAny>, bounds: Bounds<f64>) -> Self {
        Self {
            fn_,
            bounds,
            errors: std::sync::Arc::default(),
        }
    }

    /// The error record this objective and its gradient share.
    fn errors(&self) -> std::sync::Arc<CallbackErrors> {
        std::sync::Arc::clone(&self.errors)
    }
}

impl Objective<f64> for CallableObjective {
    fn dim(&self) -> usize {
        self.bounds.dims
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        if self.errors.aborted() {
            return f64::INFINITY;
        }
        Python::attach(|py| {
            let py_arr = py_view1(py, x);
            match self.fn_.call1(py, (py_arr,)) {
                Ok(r) => self.errors.float(py, &r),
                Err(err) => {
                    self.errors.record(py, err);
                    f64::INFINITY
                }
            }
        })
    }

    /// Batch evaluation for multi-walker / multi-start steps.
    ///
    /// Prefer a Python `eval_batch(X)` method when present (CUTEst SOTA
    /// counters use this for parallel walker objectives). Otherwise evaluate
    /// all rows under a single GIL attach (avoids n attach thrash).
    fn eval_batch(&self, x: ndarray::ArrayView2<f64>) -> Array1<f64> {
        use numpy::PyArray2;
        let n = x.nrows();
        if n == 0 {
            return Array1::zeros(0);
        }
        if self.errors.aborted() {
            return Array1::from(vec![f64::INFINITY; n]);
        }
        Python::attach(|py| {
            // Multi-walker entry: Python objects (e.g. SOTA Counter) may
            // evaluate independent walker proposals in parallel.
            if let Ok(batch_fn) = self.fn_.getattr(py, "eval_batch") {
                let rows: Vec<Vec<f64>> = x
                    .outer_iter()
                    .map(|row| row.iter().copied().collect())
                    .collect();
                let Ok(py_arr) = PyArray2::from_vec2(py, &rows) else {
                    self.errors.abort(crate::python::errors::invalid_argument(
                        "anneal: build walker batch array",
                    ));
                    return Array1::from(vec![f64::INFINITY; n]);
                };
                match batch_fn.call1(py, (py_arr,)) {
                    Ok(r) => {
                        return match as_float_vector(py, &r) {
                            Some(values) if values.len() == n => Array1::from_iter(
                                values
                                    .into_iter()
                                    .map(|v| if v.is_nan() { f64::INFINITY } else { v }),
                            ),
                            _ => {
                                self.errors
                                    .abort(pyo3::exceptions::PyTypeError::new_err(format!(
                                        "eval_batch must return {n} floats"
                                    )));
                                Array1::from(vec![f64::INFINITY; n])
                            }
                        };
                    }
                    Err(err) => {
                        self.errors.record(py, err);
                        return Array1::from(vec![f64::INFINITY; n]);
                    }
                }
            }
            // Single attach, serial walkers (cheaper than n attach/release).
            let mut out = Vec::with_capacity(n);
            for row in x.outer_iter() {
                if self.errors.aborted() {
                    out.push(f64::INFINITY);
                    continue;
                }
                let owned: Vec<f64> = row.iter().copied().collect();
                let py_arr = PyArray1::from_vec(py, owned);
                let v = match self.fn_.call1(py, (py_arr,)) {
                    Ok(r) => self.errors.float(py, &r),
                    Err(err) => {
                        self.errors.record(py, err);
                        f64::INFINITY
                    }
                };
                out.push(v);
            }
            Array1::from(out)
        })
    }
}

/// Internal gradient adapter: a Python callable that takes a numpy
/// array `x` and returns a numpy array `grad f(x)` of the same shape.
/// Ceres-style plug-in: PyTorch users pass a callable that does
/// `tensor.requires_grad_(True); f(tensor).backward(); return tensor.grad.numpy()`,
/// JAX users pass `jax.grad(f)`, and analytic users pass a hand-coded
/// gradient. The pyo3 surface remains agnostic.
struct CallablePyGradient {
    fn_: Py<PyAny>,
    dim: usize,
    errors: std::sync::Arc<CallbackErrors>,
}

impl CallablePyGradient {
    fn new(fn_: Py<PyAny>, dim: usize, errors: &std::sync::Arc<CallbackErrors>) -> Self {
        Self {
            fn_,
            dim,
            errors: std::sync::Arc::clone(errors),
        }
    }
}

/// A flat float64 vector from any array-like a callback returns: a NumPy
/// array of another dtype or shape, a list, or a JAX or torch array.
fn as_float_vector(py: Python<'_>, value: &Py<PyAny>) -> Option<Vec<f64>> {
    if let Ok(arr) = value.extract::<PyReadonlyArray1<f64>>(py) {
        return Some(arr.as_array().iter().copied().collect());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "float64").ok()?;
    let flat = py
        .import("numpy")
        .ok()?
        .call_method("asarray", (value.bind(py),), Some(&kwargs))
        .ok()?
        .call_method0("ravel")
        .ok()?;
    let arr: PyReadonlyArray1<f64> = flat.extract().ok()?;
    Some(arr.as_array().iter().copied().collect())
}

impl eindir_core::Gradient<f64> for CallablePyGradient {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        if self.errors.aborted() {
            return Array1::zeros(self.dim);
        }
        Python::attach(|py| {
            let py_arr = py_view1(py, x);
            match self.fn_.call1(py, (py_arr,)) {
                Ok(r) => match as_float_vector(py, &r) {
                    Some(values) if values.len() == self.dim => Array1::from(values),
                    _ => {
                        self.errors
                            .abort(pyo3::exceptions::PyTypeError::new_err(format!(
                                "grad_fn must return {} numbers",
                                self.dim
                            )));
                        Array1::zeros(self.dim)
                    }
                },
                Err(err) => {
                    self.errors.record(py, err);
                    Array1::zeros(self.dim)
                }
            }
        })
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// Runs HMC-driven SA with a user-supplied gradient and returns a `History`.
///
/// The trajectory kernel uses the Omelyan minimum-norm integrator.
/// q-Gaussian momentum follows the Tsallis/GSA construction.
///
/// Args:
///   obj_fn: Python callable `f(numpy.ndarray) -> float`.
///   grad_fn: Python callable `g(numpy.ndarray) -> numpy.ndarray`. Pass
///            `jax.grad(f)`, a torch `.backward()`-based wrapper, or
///            a hand-coded analytic gradient. Ceres-style plug-in.
///   low, high: numpy box bounds.
///   t_init: initial temperature for the log-cooling schedule.
///   epsilon: Omelyan integrator step size.
///   l_steps: number of Omelyan steps per HMC trajectory.
///   q: Tsallis momentum index. Default `1.0` (Gaussian). Values
///      `q in (1, 1 + 2/dim)` enable q-Gaussian momentum -- heavy-tailed
///      draws that help HMC-SA escape local cups on multimodal
///      objectives. For `dim=5`, `q < 1.4`; for `dim=10`, `q < 1.2`.
///   n_epochs, steps_per_epoch, seed.
///   x0: optional deterministic starting position.
#[pyfunction]
#[pyo3(signature = (obj_fn, grad_fn, low, high, t_init = 5.0, epsilon = 0.05, l_steps = 5, q = 1.0, n_epochs = 100, steps_per_epoch = 50, seed = 42, x0 = None))]
#[allow(clippy::too_many_arguments)]
fn run_hmc(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    t_init: f64,
    epsilon: f64,
    l_steps: usize,
    q: f64,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyHistory> {
    use crate::cool::LogCool;
    use crate::hmc::{GaussianMomentum, HmcSaSampler, OmelyanIntegrator, QGaussianMomentum};

    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    validate_box_bounds(&low_vec, &high_vec)?;
    let dim = low_vec.len();
    let q_max = 1.0 + 2.0 / dim as f64;
    if q > 1.0 && q >= q_max {
        return Err(crate::python::errors::invalid_argument(format!(
            "q-Gaussian momentum requires q < 1 + 2/dim = {q_max} for dim = {dim}; got q = {q}"
        )));
    }
    let x0_arr = if let Some(arr) = x0 {
        let values = arr.as_slice()?.to_vec();
        if values.len() != dim {
            return Err(crate::python::errors::invalid_argument(
                "x0 must have the same length as low and high",
            ));
        }
        Some(Array1::from_vec(values))
    } else {
        None
    };
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let cool = LogCool::new(t_init, 2.0_f64);
    let integrator = OmelyanIntegrator::new(epsilon, l_steps, t_init);
    let history = if q <= 1.0 + 1e-9 {
        let sampler =
            HmcSaSampler::with_momentum(obj, grad, cool.clone(), GaussianMomentum, integrator);
        let sampler = if let Some(pos) = x0_arr {
            sampler.with_initial_pos(pos)
        } else {
            sampler
        };
        crate::runner::run_rs(sampler, &cool, n_epochs, steps_per_epoch, seed)
    } else {
        let sampler = HmcSaSampler::with_momentum(
            obj,
            grad,
            cool.clone(),
            QGaussianMomentum::new(q),
            integrator,
        );
        let sampler = if let Some(pos) = x0_arr {
            sampler.with_initial_pos(pos)
        } else {
            sampler
        };
        crate::runner::run_rs(sampler, &cool, n_epochs, steps_per_epoch, seed)
    };
    errors.finish(py)?;
    Ok(PyHistory::from(history))
}

/// Refines a supplied starting point with bounded L-BFGS polish.
///
/// Returns a dict with `best_pos`, `best_val`, `n_evals`, `n_grads`,
/// `projected_grad_norm`, `projected_stationary`, and `best_grad` (gradient at
/// `best_pos`, or `None` when no gradient was evaluated there).
#[pyfunction]
#[pyo3(signature = (obj_fn, grad_fn, low, high, x0, max_fevals = 200, step0 = 1.0, grad_tol = 1e-8))]
fn polish(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    x0: PyReadonlyArray1<'_, f64>,
    max_fevals: usize,
    step0: f64,
    grad_tol: f64,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    let x0_vec = x0.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() || low_vec.len() != x0_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low, high, and x0 must have the same length",
        ));
    }
    if max_fevals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_fevals must be positive",
        ));
    }
    if !step0.is_finite() || step0 <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "step0 must be finite and positive",
        ));
    }
    if !grad_tol.is_finite() || grad_tol < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "grad_tol must be finite and non-negative",
        ));
    }

    let dim = low_vec.len();
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let result = crate::projected_gradient_polish(
        &obj,
        &grad,
        Array1::from_vec(x0_vec),
        max_fevals,
        step0,
        grad_tol,
    );

    let out = PyDict::new(py);
    out.set_item("best_pos", PyArray1::from_vec(py, result.best_pos.to_vec()))?;
    out.set_item("best_val", result.best_val)?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("projected_grad_norm", result.projected_grad_norm)?;
    out.set_item("projected_stationary", result.projected_stationary)?;
    out.set_item(
        "best_grad",
        result.best_grad.map(|g| PyArray1::from_vec(py, g.to_vec())),
    )?;
    errors.finish(py)?;
    Ok(out.into())
}

/// Refines QMC starts with bounded L-BFGS polish.
#[pyfunction]
#[pyo3(signature = (obj_fn, grad_fn, low, high, n_starts, max_fevals_per_start, seed = 0, step0 = 1.0, grad_tol = 1e-8, top_k = 0))]
fn qmc_polish(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    if n_starts < 1 {
        return Err(crate::python::errors::invalid_argument(
            "n_starts must be positive",
        ));
    }
    if max_fevals_per_start < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_fevals_per_start must be positive",
        ));
    }
    if !step0.is_finite() || step0 <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "step0 must be finite and positive",
        ));
    }
    if !grad_tol.is_finite() || grad_tol < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "grad_tol must be finite and non-negative",
        ));
    }

    let dim = low_vec.len();
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let result = crate::qmc_projected_gradient_polish(
        &obj,
        &grad,
        n_starts,
        max_fevals_per_start,
        seed,
        step0,
        grad_tol,
        top_k,
    );

    let out = PyDict::new(py);
    out.set_item("best_pos", PyArray1::from_vec(py, result.best_pos.to_vec()))?;
    out.set_item("best_val", result.best_val)?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("n_starts", result.n_starts)?;
    out.set_item("n_polished", result.n_polished)?;
    out.set_item("polished_values", result.polished_values)?;
    out.set_item(
        "polished_projected_grad_norms",
        result.polished_projected_grad_norms,
    )?;
    out.set_item("polished_stationary", result.polished_stationary)?;
    errors.finish(py)?;
    Ok(out.into())
}

fn qmc_polish_result_to_dict(
    py: Python<'_>,
    result: crate::QmcPolishResult,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("best_pos", PyArray1::from_vec(py, result.best_pos.to_vec()))?;
    out.set_item("best_val", result.best_val)?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("n_starts", result.n_starts)?;
    out.set_item("n_polished", result.n_polished)?;
    out.set_item("polished_values", result.polished_values)?;
    out.set_item(
        "polished_projected_grad_norms",
        result.polished_projected_grad_norms,
    )?;
    out.set_item("polished_stationary", result.polished_stationary)?;
    Ok(out.into())
}

/// Refines QMC starts using an `eindir` native objective/gradient handle.
#[pyfunction]
#[pyo3(signature = (objective, n_starts, max_fevals_per_start, seed = 0, step0 = 1.0, grad_tol = 1e-8, top_k = 0))]
fn qmc_polish_objective(
    py: Python<'_>,
    objective: PyRef<'_, PyObjective>,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
) -> PyResult<Py<PyDict>> {
    if n_starts < 1 {
        return Err(crate::python::errors::invalid_argument(
            "n_starts must be positive",
        ));
    }
    if max_fevals_per_start < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_fevals_per_start must be positive",
        ));
    }
    if !step0.is_finite() || step0 <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "step0 must be finite and positive",
        ));
    }
    if !grad_tol.is_finite() || grad_tol < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "grad_tol must be finite and non-negative",
        ));
    }

    let result = crate::qmc_projected_gradient_polish(
        &*objective,
        &*objective,
        n_starts,
        max_fevals_per_start,
        seed,
        step0,
        grad_tol,
        top_k,
    );
    qmc_polish_result_to_dict(py, result)
}

/// Runs a QMC best/1/bin differential-evolution scout.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, max_evals, seed = 0, population_size = 30, weight_min = 0.5, weight_span = 0.5, crossover_rate = 0.7))]
fn qmc_best1bin_scout(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    max_evals: usize,
    seed: u64,
    population_size: usize,
    weight_min: f64,
    weight_span: f64,
    crossover_rate: f64,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    if low_vec.is_empty() {
        return Err(crate::python::errors::invalid_argument(
            "bounds must have at least one dimension",
        ));
    }
    if max_evals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must be positive",
        ));
    }
    if population_size < 4 {
        return Err(crate::python::errors::invalid_argument(
            "population_size must be at least 4",
        ));
    }
    if max_evals < population_size {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must cover the initial population",
        ));
    }
    if !weight_min.is_finite() || weight_min < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "weight_min must be finite and non-negative",
        ));
    }
    if !weight_span.is_finite() || weight_span < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "weight_span must be finite and non-negative",
        ));
    }
    if !crossover_rate.is_finite() || !(0.0..=1.0).contains(&crossover_rate) {
        return Err(crate::python::errors::invalid_argument(
            "crossover_rate must be in [0, 1]",
        ));
    }

    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let result = crate::qmc_best1bin_scout(
        &obj,
        max_evals,
        seed,
        population_size,
        weight_min,
        weight_span,
        crossover_rate,
    );
    errors.finish(py)?;
    qmc_polish_result_to_dict(py, result)
}

/// Runs a QMC best/1/bin scout using an `eindir` native objective handle.
#[pyfunction]
#[pyo3(signature = (objective, max_evals, seed = 0, population_size = 30, weight_min = 0.5, weight_span = 0.5, crossover_rate = 0.7))]
fn qmc_best1bin_scout_objective(
    py: Python<'_>,
    objective: PyRef<'_, PyObjective>,
    max_evals: usize,
    seed: u64,
    population_size: usize,
    weight_min: f64,
    weight_span: f64,
    crossover_rate: f64,
) -> PyResult<Py<PyDict>> {
    if max_evals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must be positive",
        ));
    }
    if population_size < 4 {
        return Err(crate::python::errors::invalid_argument(
            "population_size must be at least 4",
        ));
    }
    if max_evals < population_size {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must cover the initial population",
        ));
    }
    if !weight_min.is_finite() || weight_min < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "weight_min must be finite and non-negative",
        ));
    }
    if !weight_span.is_finite() || weight_span < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "weight_span must be finite and non-negative",
        ));
    }
    if !crossover_rate.is_finite() || !(0.0..=1.0).contains(&crossover_rate) {
        return Err(crate::python::errors::invalid_argument(
            "crossover_rate must be in [0, 1]",
        ));
    }

    let result = crate::qmc_best1bin_scout(
        &*objective,
        max_evals,
        seed,
        population_size,
        weight_min,
        weight_span,
        crossover_rate,
    );
    qmc_polish_result_to_dict(py, result)
}

fn validate_qmc_gsa_global_search_args(
    max_evals: usize,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
) -> PyResult<()> {
    if max_evals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must be positive",
        ));
    }
    if n_chains < 1 {
        return Err(crate::python::errors::invalid_argument(
            "n_chains must be positive",
        ));
    }
    if !t_init.is_finite() || t_init <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "t_init must be finite and positive",
        ));
    }
    if !(q_v > 1.0 && q_v < 3.0) {
        return Err(crate::python::errors::invalid_argument(
            "q_v must lie in (1, 3)",
        ));
    }
    if !q_a.is_finite() {
        return Err(crate::python::errors::invalid_argument(
            "q_a must be finite",
        ));
    }
    Ok(())
}

/// Runs bounded QMC-initialized generalized simulated annealing.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, max_evals, seed = 0, n_chains = 30, t_init = 1.0, q_v = 2.62, q_a = 1.7, x0 = None))]
fn qmc_gsa_global_search(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    max_evals: usize,
    seed: u64,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    validate_box_bounds(&low_vec, &high_vec)?;
    validate_qmc_gsa_global_search_args(max_evals, n_chains, t_init, q_v, q_a)?;
    let start = read_x0(x0, &low_vec, &high_vec)?;

    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let result = crate::qmc_gsa_global_search_from(
        &obj,
        max_evals,
        seed,
        n_chains,
        t_init,
        q_v,
        q_a,
        start.as_ref().map(|x| x.view()),
    );
    errors.finish(py)?;
    qmc_polish_result_to_dict(py, result)
}

/// Runs bounded QMC-initialized GSA using a native objective handle.
#[pyfunction]
#[pyo3(signature = (objective, max_evals, seed = 0, n_chains = 30, t_init = 1.0, q_v = 2.62, q_a = 1.7, x0 = None))]
fn qmc_gsa_global_search_objective(
    py: Python<'_>,
    objective: PyRef<'_, PyObjective>,
    max_evals: usize,
    seed: u64,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    validate_qmc_gsa_global_search_args(max_evals, n_chains, t_init, q_v, q_a)?;
    let bounds = <PyObjective as Objective<f64>>::bounds(&objective);
    let low_buf;
    let low = match bounds.low.as_slice() {
        Some(slice) => slice,
        None => {
            low_buf = bounds.low.to_vec();
            &low_buf
        }
    };
    let high_buf;
    let high = match bounds.high.as_slice() {
        Some(slice) => slice,
        None => {
            high_buf = bounds.high.to_vec();
            &high_buf
        }
    };
    let start = read_x0(x0, low, high)?;

    let result = crate::qmc_gsa_global_search_from(
        &*objective,
        max_evals,
        seed,
        n_chains,
        t_init,
        q_v,
        q_a,
        start.as_ref().map(|x| x.view()),
    );
    qmc_polish_result_to_dict(py, result)
}

/// Runs a local shifted-QMC trust-region poll.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, center, max_evals, seed = 0, radius_fraction = 0.0, n_levels = 3, points_per_level = 0))]
fn qmc_trust_region_poll(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    center: PyReadonlyArray1<'_, f64>,
    max_evals: usize,
    seed: u64,
    radius_fraction: f64,
    n_levels: usize,
    points_per_level: usize,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    let center_vec = center.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() || low_vec.len() != center_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low, high, and center must have the same length",
        ));
    }
    if low_vec.is_empty() {
        return Err(crate::python::errors::invalid_argument(
            "bounds must have at least one dimension",
        ));
    }
    if max_evals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must be positive",
        ));
    }
    if !radius_fraction.is_finite() || radius_fraction < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "radius_fraction must be finite and non-negative",
        ));
    }
    if n_levels < 1 {
        return Err(crate::python::errors::invalid_argument(
            "n_levels must be positive",
        ));
    }

    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let result = crate::qmc_trust_region_poll(
        &obj,
        Array1::from_vec(center_vec),
        max_evals,
        seed,
        radius_fraction,
        n_levels,
        points_per_level,
    );
    errors.finish(py)?;
    qmc_polish_result_to_dict(py, result)
}

/// Runs a local shifted-QMC trust-region poll using a native objective handle.
#[pyfunction]
#[pyo3(signature = (objective, center, max_evals, seed = 0, radius_fraction = 0.0, n_levels = 3, points_per_level = 0))]
fn qmc_trust_region_poll_objective(
    py: Python<'_>,
    objective: PyRef<'_, PyObjective>,
    center: PyReadonlyArray1<'_, f64>,
    max_evals: usize,
    seed: u64,
    radius_fraction: f64,
    n_levels: usize,
    points_per_level: usize,
) -> PyResult<Py<PyDict>> {
    let center_vec = center.as_slice()?.to_vec();
    if center_vec.len() != objective.dim() {
        return Err(crate::python::errors::invalid_argument(
            "center dimension must match objective bounds",
        ));
    }
    if max_evals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_evals must be positive",
        ));
    }
    if !radius_fraction.is_finite() || radius_fraction < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "radius_fraction must be finite and non-negative",
        ));
    }
    if n_levels < 1 {
        return Err(crate::python::errors::invalid_argument(
            "n_levels must be positive",
        ));
    }

    let result = crate::qmc_trust_region_poll(
        &*objective,
        Array1::from_vec(center_vec),
        max_evals,
        seed,
        radius_fraction,
        n_levels,
        points_per_level,
    );
    qmc_polish_result_to_dict(py, result)
}

/// Refines shifted QMC starts with bounded L-BFGS polish.
#[pyfunction]
#[pyo3(signature = (obj_fn, grad_fn, low, high, n_starts, max_fevals_per_start, seed = 0, n_replicates = 1, step0 = 1.0, grad_tol = 1e-8, top_k = 0))]
fn shifted_qmc_polish(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    n_replicates: usize,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    if n_starts < 1 {
        return Err(crate::python::errors::invalid_argument(
            "n_starts must be positive",
        ));
    }
    if max_fevals_per_start < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_fevals_per_start must be positive",
        ));
    }
    if n_replicates < 1 {
        return Err(crate::python::errors::invalid_argument(
            "n_replicates must be positive",
        ));
    }
    if !step0.is_finite() || step0 <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "step0 must be finite and positive",
        ));
    }
    if !grad_tol.is_finite() || grad_tol < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "grad_tol must be finite and non-negative",
        ));
    }

    let dim = low_vec.len();
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let result = crate::shifted_qmc_projected_gradient_polish(
        &obj,
        &grad,
        n_starts,
        max_fevals_per_start,
        seed,
        n_replicates,
        step0,
        grad_tol,
        top_k,
    );

    let out = PyDict::new(py);
    out.set_item("best_pos", PyArray1::from_vec(py, result.best_pos.to_vec()))?;
    out.set_item("best_val", result.best_val)?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("n_starts", result.n_starts)?;
    out.set_item("n_polished", result.n_polished)?;
    out.set_item("polished_values", result.polished_values)?;
    out.set_item(
        "polished_projected_grad_norms",
        result.polished_projected_grad_norms,
    )?;
    out.set_item("polished_stationary", result.polished_stationary)?;
    errors.finish(py)?;
    Ok(out.into())
}

/// Rank-1 (mean-field) independence-sampler SA: fit a separable additive
/// surrogate, then spend the budget on tempered per-coordinate independence
/// proposals accepted by Metropolis on the true objective. Values only -- no
/// gradient. Returns `{best_pos, best_val, n_evals}`.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, max_fevals, seed=0, degree=8, grid_m=65,
                    local_frac=0.2, n_epochs=40, n_pilot=0))]
#[allow(clippy::too_many_arguments)]
fn additive_independence(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    max_fevals: usize,
    seed: u64,
    degree: usize,
    grid_m: usize,
    local_frac: f64,
    n_epochs: usize,
    n_pilot: usize,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    if max_fevals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_fevals must be positive",
        ));
    }
    if degree < 1 {
        return Err(crate::python::errors::invalid_argument(
            "degree must be positive",
        ));
    }
    // The backfitting fit reuses every pilot point across all coordinates, so
    // the pilot scales with the per-coordinate degree, not the dimension. A
    // dimension-scaled pilot would swallow the whole budget on high-dimensional
    // CUTEst problems and leave nothing to sample.
    let pilot = if n_pilot == 0 {
        (32 * degree).max(256)
    } else {
        n_pilot
    };
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let result = crate::methods::additive_independence_sa(
        &obj, seed, max_fevals, degree, grid_m, local_frac, n_epochs, pilot,
    );
    let out = PyDict::new(py);
    out.set_item("best_pos", PyArray1::from_vec(py, result.best_pos.to_vec()))?;
    out.set_item("best_val", result.best_val)?;
    out.set_item("n_evals", result.n_evals)?;
    errors.finish(py)?;
    Ok(out.into())
}

/// Estimate the characteristic frequency used to scale the GLE drift.
#[pyfunction]
fn estimate_gle_omega0(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    let dim = low_vec.len();
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let omega0 = crate::methods::estimate_gle_omega0(&obj, &grad);
    errors.finish(py)?;
    Ok(omega0)
}

fn gle_langevin_x0(
    x0: Option<PyReadonlyArray1<'_, f64>>,
    dim: usize,
) -> PyResult<Option<Array1<f64>>> {
    let Some(x0) = x0 else {
        return Ok(None);
    };
    let values = x0.as_slice()?.to_vec();
    if values.len() != dim {
        return Err(crate::python::errors::invalid_argument(
            "x0 must have the same length as the bounds",
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(crate::python::errors::invalid_argument(
            "x0 must contain only finite values",
        ));
    }
    Ok(Some(Array1::from_vec(values)))
}

fn validate_gle_args(max_fevals: usize, omega0: Option<f64>) -> PyResult<()> {
    if max_fevals < 1 {
        return Err(crate::python::errors::invalid_argument(
            "max_fevals must be positive",
        ));
    }
    if omega0.is_some_and(|omega| !omega.is_finite() || omega <= 0.0) {
        return Err(crate::python::errors::invalid_argument(
            "omega0 must be positive",
        ));
    }
    Ok(())
}

fn gle_langevin_result_to_dict(
    py: Python<'_>,
    result: crate::methods::GleLangevinResult,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("best_pos", PyArray1::from_vec(py, result.best_pos.to_vec()))?;
    out.set_item("best_val", result.best_val)?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("omega0", result.omega0)?;
    out.set_item("dt", result.dt)?;
    out.set_item(
        "preconditioner_diag",
        PyArray1::from_vec(py, result.preconditioner_diag.to_vec()),
    )?;
    out.set_item("n_preconditioner_grads", result.n_preconditioner_grads)?;
    Ok(out.into())
}

/// GLE-thermostatted Langevin annealing: gradient-driven BAB dynamics with a
/// colored-noise (generalized Langevin) thermostat that flattens the sampling
/// efficiency across the curvature band.
///
/// Returns a dict with `best_pos`, `best_val`, `n_evals`, `omega0`, `dt`,
/// `preconditioner_diag`, and `n_preconditioner_grads`.
#[pyfunction]
#[pyo3(signature = (obj_fn, grad_fn, low, high, max_fevals, seed=0,
                    omega0=None, dt=0.2, n_epochs=40, x0=None))]
#[allow(clippy::too_many_arguments)]
fn gle_langevin(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    max_fevals: usize,
    seed: u64,
    omega0: Option<f64>,
    dt: f64,
    n_epochs: usize,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    validate_gle_args(max_fevals, omega0)?;
    let dim = low_vec.len();
    let x0 = gle_langevin_x0(x0, dim)?;
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let result = if let Some(omega0) = omega0 {
        crate::methods::gle_langevin_sa(&obj, &grad, seed, max_fevals, omega0, dt, n_epochs, x0)
    } else {
        crate::methods::gle_langevin_adaptive_sa(&obj, &grad, seed, max_fevals, dt, n_epochs, x0)
    };
    errors.finish(py)?;
    gle_langevin_result_to_dict(py, result)
}

/// GLE-Langevin annealing with a diagonal adaptive coordinate preconditioner.
///
/// Returns a dict with `best_pos`, `best_val`, `n_evals`, `omega0`, `dt`,
/// `preconditioner_diag`, and `n_preconditioner_grads`.
#[pyfunction]
#[pyo3(signature = (obj_fn, grad_fn, low, high, max_fevals, seed=0,
                    omega0=None, dt=0.2, n_epochs=40, x0=None,
                    preconditioner_probes=None))]
#[allow(clippy::too_many_arguments)]
fn gle_langevin_preconditioned(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    max_fevals: usize,
    seed: u64,
    omega0: Option<f64>,
    dt: f64,
    n_epochs: usize,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    preconditioner_probes: Option<usize>,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    validate_gle_args(max_fevals, omega0)?;
    let dim = low_vec.len();
    let x0 = gle_langevin_x0(x0, dim)?;
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let result = if let Some(omega0) = omega0 {
        crate::methods::gle_langevin_sa(&obj, &grad, seed, max_fevals, omega0, dt, n_epochs, x0)
    } else {
        crate::methods::gle_langevin_preconditioned_sa(
            &obj,
            &grad,
            seed,
            max_fevals,
            dt,
            n_epochs,
            x0,
            preconditioner_probes,
        )
    };
    errors.finish(py)?;
    gle_langevin_result_to_dict(py, result)
}

/// GLE-Langevin annealing using an `eindir` native objective/gradient handle.
///
/// Returns a dict with `best_pos`, `best_val`, `n_evals`, `omega0`, `dt`,
/// `preconditioner_diag`, and `n_preconditioner_grads`.
#[pyfunction]
#[pyo3(signature = (objective, max_fevals, seed=0, omega0=None, dt=0.2,
                    n_epochs=40, x0=None))]
#[allow(clippy::too_many_arguments)]
fn gle_langevin_objective(
    py: Python<'_>,
    objective: PyRef<'_, PyObjective>,
    max_fevals: usize,
    seed: u64,
    omega0: Option<f64>,
    dt: f64,
    n_epochs: usize,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    validate_gle_args(max_fevals, omega0)?;
    let x0 = gle_langevin_x0(x0, objective.dim())?;
    let result = if let Some(omega0) = omega0 {
        crate::methods::gle_langevin_sa(
            &*objective,
            &*objective,
            seed,
            max_fevals,
            omega0,
            dt,
            n_epochs,
            x0,
        )
    } else {
        crate::methods::gle_langevin_adaptive_sa(
            &*objective,
            &*objective,
            seed,
            max_fevals,
            dt,
            n_epochs,
            x0,
        )
    };
    gle_langevin_result_to_dict(py, result)
}

/// Preconditioned GLE-Langevin annealing using a native objective/gradient handle.
///
/// Returns a dict with `best_pos`, `best_val`, `n_evals`, `omega0`, `dt`,
/// `preconditioner_diag`, and `n_preconditioner_grads`.
#[pyfunction]
#[pyo3(signature = (objective, max_fevals, seed=0, omega0=None, dt=0.2,
                    n_epochs=40, x0=None, preconditioner_probes=None))]
#[allow(clippy::too_many_arguments)]
fn gle_langevin_preconditioned_objective(
    py: Python<'_>,
    objective: PyRef<'_, PyObjective>,
    max_fevals: usize,
    seed: u64,
    omega0: Option<f64>,
    dt: f64,
    n_epochs: usize,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    preconditioner_probes: Option<usize>,
) -> PyResult<Py<PyDict>> {
    validate_gle_args(max_fevals, omega0)?;
    let x0 = gle_langevin_x0(x0, objective.dim())?;
    let result = if let Some(omega0) = omega0 {
        crate::methods::gle_langevin_sa(
            &*objective,
            &*objective,
            seed,
            max_fevals,
            omega0,
            dt,
            n_epochs,
            x0,
        )
    } else {
        crate::methods::gle_langevin_preconditioned_sa(
            &*objective,
            &*objective,
            seed,
            max_fevals,
            dt,
            n_epochs,
            x0,
            preconditioner_probes,
        )
    };
    gle_langevin_result_to_dict(py, result)
}

// ---------------------------------------------------------------------------
// Thompson-allocated portfolio driver.
// ---------------------------------------------------------------------------

fn portfolio_result_to_dict(
    py: Python<'_>,
    result: crate::PortfolioResult,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("best_pos", PyArray1::from_vec(py, result.best_pos))?;
    out.set_item("best_val", result.best_val)?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    let pulls = PyDict::new(py);
    let successes = PyDict::new(py);
    for stat in &result.arm_stats {
        pulls.set_item(stat.name, stat.pulls)?;
        successes.set_item(stat.name, stat.successes)?;
    }
    out.set_item("arm_pulls", pulls)?;
    out.set_item("arm_successes", successes)?;
    out.set_item(
        "hop_state",
        result
            .hop_state
            .map(|pair| (PyArray1::from_vec(py, pair.pos.to_vec()), pair.val)),
    )?;
    Ok(out.into())
}

/// Recommend a target walker count from the evaluation budget and dimension.
#[pyfunction]
fn recommend_target_n(budget: usize, dim: usize) -> usize {
    crate::methods::dmc_population::recommend_target_n(budget, dim)
}

const _: () = assert!(crate::methods::dmc_population::DEFAULT_STEPS_PER_CONTROL == 2);
const _: () = assert!(crate::methods::dmc_population::DEFAULT_BETA0.to_bits() == 1.0_f64.to_bits());

/// Classical population-controlled diffusion search (DMC-inspired arm).
///
/// Walkers, diffusion proposals, weight-based branch/kill, and population
/// control to a target size (`target_n`, defaulting to
/// `recommend_target_n(budget, dim)` when `None`) every `steps_per_control`
/// diffusion steps starting from inverse temperature `beta0`. Not quantum DMC.
/// When `grad_fn` is provided, proposals include gradient drift and polish.
/// When `x0` is provided, walker 0 is seeded at that point (clipped into the
/// box), matching the protocol anchor used by classical SA and dual annealing.
///
/// Returns a dict with `best_val`, `best_pos`, `n_evals`, `n_grads`,
/// `final_population`, and `controls`.
#[pyfunction]
#[pyo3(signature = (
    obj_fn,
    low,
    high,
    budget,
    seed = 0,
    grad_fn = None,
    target_n = None,
    steps_per_control = 2,
    x0 = None,
    *,
    beta0 = 1.0,
))]
fn dmc_population_optimize(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    seed: u64,
    grad_fn: Option<Py<PyAny>>,
    target_n: Option<usize>,
    steps_per_control: usize,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    beta0: f64,
) -> PyResult<Py<PyDict>> {
    require_positive_budget(budget)?;
    if let Some(n) = target_n
        && n < 2
    {
        return Err(crate::python::errors::invalid_argument(
            "target_n must be at least 2",
        ));
    }
    if steps_per_control < 1 {
        return Err(crate::python::errors::invalid_argument(
            "steps_per_control must be at least 1",
        ));
    }
    if !beta0.is_finite() || beta0 <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "beta0 must be finite and positive",
        ));
    }
    let (bounds, dim, seed_arr) = parse_box(low, high, x0)?;
    let resolved_target_n =
        target_n.unwrap_or_else(|| crate::methods::dmc_population::recommend_target_n(budget, dim));
    let seed_view = seed_arr.as_ref().map(|a| a.view());
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xd1c_00b0);
    let result = match grad_fn {
        Some(grad_fn) => {
            let grad = CallablePyGradient::new(grad_fn, dim, &errors);
            crate::methods::dmc_population::run_dmc_population_seeded(
                &obj,
                Some(&grad),
                budget,
                seed,
                resolved_target_n,
                steps_per_control,
                beta0,
                seed_view,
                &mut rng,
            )
        }
        None => {
            crate::methods::dmc_population::run_dmc_population_seeded::<_, CallablePyGradient, _>(
                &obj,
                None,
                budget,
                seed,
                resolved_target_n,
                steps_per_control,
                beta0,
                seed_view,
                &mut rng,
            )
        }
    };
    let out = PyDict::new(py);
    out.set_item("best_val", result.best_val)?;
    out.set_item("best_pos", py_view1(py, result.best_pos.view()))?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("final_population", result.final_population)?;
    out.set_item("controls", result.controls)?;
    errors.finish(py)?;
    Ok(out.into())
}

/// Gap-Proportional Metropolis Descent (GPMD).
///
/// Derived operating law: T = (1/2)·(f−f_best)/d so that the dimensionless
/// temperature θ = T d / gap equals θ⋆ = 1/2, inside the positive state-gain
/// window θ ∈ (0, 2) of the ES-sphere Metropolis model. See
/// `docs/derivations/gpmd_algorithm.org`.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, budget, seed = 0, grad_fn = None, x0 = None))]
fn gpmd_optimize(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    seed: u64,
    grad_fn: Option<Py<PyAny>>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    require_positive_budget(budget)?;
    let (bounds, dim, seed_arr) = parse_box(low, high, x0)?;
    let seed_view = seed_arr.as_ref().map(|a| a.view());
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let result = match grad_fn {
        Some(grad_fn) => {
            let grad = CallablePyGradient::new(grad_fn, dim, &errors);
            crate::methods::gpmd::gpmd_optimize(&obj, Some(&grad), budget, seed, seed_view)
        }
        None => crate::methods::gpmd::gpmd_optimize::<_, CallablePyGradient>(
            &obj, None, budget, seed, seed_view,
        ),
    };
    let out = PyDict::new(py);
    out.set_item("best_val", result.best_val)?;
    out.set_item("best_pos", py_view1(py, result.best_pos.view()))?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("n_accept", result.n_accept)?;
    out.set_item("n_propose", result.n_propose)?;
    errors.finish(py)?;
    Ok(out.into())
}

/// Standalone whitened BFWT annealed descent (AmSa).
///
/// One adaptive Metropolis chain with BFWT temperature (D11), Haario
/// covariance whitening (anisotropic critical-temperature result),
/// Robbins--Monro scale control toward the design acceptance 0.32, an
/// online barrier estimate from rejected uphill moves, IPOP-style reseeds
/// on stagnation, and a stall-recovering projected quasi-Newton polish
/// tail on the final quarter of the budget when a gradient is available.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, budget, seed = 0, grad_fn = None, x0 = None))]
fn amsa_optimize(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    seed: u64,
    grad_fn: Option<Py<PyAny>>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    require_positive_budget(budget)?;
    let (bounds, dim, seed_arr) = parse_box(low, high, x0)?;
    let seed_view = seed_arr.as_ref().map(|a| a.view());
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let result = match grad_fn {
        Some(grad_fn) => {
            let grad = CallablePyGradient::new(grad_fn, dim, &errors);
            crate::methods::amsa::amsa_optimize(&obj, Some(&grad), budget, seed, seed_view)
        }
        None => crate::methods::amsa::amsa_optimize::<_, CallablePyGradient>(
            &obj, None, budget, seed, seed_view,
        ),
    };
    let out = PyDict::new(py);
    out.set_item("best_val", result.best_val)?;
    out.set_item("best_pos", py_view1(py, result.best_pos.view()))?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("n_reseeds", result.n_reseeds)?;
    errors.finish(py)?;
    Ok(out.into())
}

fn coverage_decisions_dict<'py>(
    py: Python<'py>,
    stats: &crate::methods::box_hopping::CoverageDecisionStats,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("comparisons", stats.comparisons)?;
    out.set_item("unresolved", stats.unresolved)?;
    out.set_item("accepted", stats.accepted)?;
    out.set_item("peer_overlap", stats.peer_overlap)?;
    out.set_item("peer_delta_changes", stats.peer_delta_changes)?;
    out.set_item("probability_changes", stats.probability_changes)?;
    out.set_item("drawn_comparisons", stats.drawn_comparisons)?;
    out.set_item("drawn_disagreements", stats.drawn_disagreements)?;
    out.set_item("probability_change_sum", stats.probability_change_sum)?;
    out.set_item("max_probability_change", stats.max_probability_change)?;
    out.set_item("max_abs_peer_delta", stats.max_abs_peer_delta)?;
    out.set_item(
        "max_abs_peer_delta_over_temperature",
        stats.max_abs_peer_delta_over_temperature,
    )?;
    Ok(out)
}

fn coverage_neighbor_count_opt(value: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_instance_of::<PyFloat>() {
        return Err(PyTypeError::new_err(
            "coverage_neighbors must be an integer",
        ));
    }
    Ok(Some(value.extract()?))
}

#[allow(clippy::too_many_arguments)]
fn build_box_hop_configs(
    replicas: usize,
    budget: usize,
    history: crate::methods::ensemble::HistoryMode,
    membership: crate::methods::minima_hopping::HistoryMembership,
    has_grad: bool,
    identity_tol: Option<f64>,
    shared_deposits: Option<usize>,
    shared_visit_policy: Option<&str>,
    escape: Option<&str>,
    langevin_steps: Option<usize>,
    langevin_omega0: Option<f64>,
    langevin_dt: Option<f64>,
    langevin_noise: Option<&str>,
    langevin_friction: Option<f64>,
    coverage_shared: Option<bool>,
    coverage_radius: Option<f64>,
    coverage_neighbors: Option<usize>,
    coverage_height: Option<f64>,
    coverage_well_tempering: Option<f64>,
    coverage_peer_weight: Option<f64>,
) -> PyResult<(
    crate::methods::box_hopping::BoxEnsembleConfig,
    Option<crate::methods::box_hopping::BoxCoverageConfig>,
    bool,
)> {
    use crate::methods::box_hopping::{
        BoxCoverageConfig, BoxEnsembleConfig, BoxEscape, GleEscapeConfig, IDENTITY_TOL,
    };
    use crate::methods::gle_langevin::GleNoise;
    use crate::methods::minima_hopping::SharedVisitPolicy;

    let any_hop_override = identity_tol.is_some()
        || shared_deposits.is_some()
        || shared_visit_policy.is_some()
        || escape.is_some()
        || langevin_steps.is_some()
        || langevin_omega0.is_some()
        || langevin_dt.is_some()
        || langevin_noise.is_some()
        || langevin_friction.is_some();
    let any_coverage_override = coverage_shared.is_some()
        || coverage_radius.is_some()
        || coverage_neighbors.is_some()
        || coverage_height.is_some()
        || coverage_well_tempering.is_some()
        || coverage_peer_weight.is_some();

    let id_tol = identity_tol.unwrap_or(IDENTITY_TOL);
    if !id_tol.is_finite() || id_tol <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "identity_tol must be finite and positive",
        ));
    }
    let deposits = shared_deposits.unwrap_or(8);
    let visit_policy = match shared_visit_policy {
        None | Some("tabu") => SharedVisitPolicy::Tabu,
        Some("recognition") => SharedVisitPolicy::Recognition,
        Some(other) => {
            return Err(crate::python::errors::invalid_argument(format!(
                "shared_visit_policy must be \"tabu\" or \"recognition\", got {other:?}"
            )));
        }
    };
    let has_langevin_param = langevin_steps.is_some()
        || langevin_omega0.is_some()
        || langevin_dt.is_some()
        || langevin_noise.is_some()
        || langevin_friction.is_some();
    let escape_mode = match escape {
        None if !has_langevin_param => BoxEscape::Gaussian,
        Some("gaussian") => {
            if has_langevin_param {
                return Err(crate::python::errors::invalid_argument(
                    "langevin_* parameters require escape=\"langevin\"",
                ));
            }
            BoxEscape::Gaussian
        }
        Some("langevin") | None => {
            if !has_grad {
                return Err(crate::python::errors::invalid_argument(
                    "escape=\"langevin\" requires grad_fn",
                ));
            }
            let defaults = GleEscapeConfig::default();
            let steps = langevin_steps.unwrap_or(defaults.steps);
            if steps == 0 {
                return Err(crate::python::errors::invalid_argument(
                    "langevin_steps must be positive",
                ));
            }
            let omega0 = langevin_omega0.unwrap_or(defaults.omega0);
            if !omega0.is_finite() || omega0 <= 0.0 {
                return Err(crate::python::errors::invalid_argument(
                    "langevin_omega0 must be finite and positive",
                ));
            }
            let dt = langevin_dt.unwrap_or(defaults.dt);
            if !dt.is_finite() || dt <= 0.0 {
                return Err(crate::python::errors::invalid_argument(
                    "langevin_dt must be finite and positive",
                ));
            }
            let noise = match langevin_noise {
                None | Some("colored") => {
                    if langevin_friction.is_some() {
                        return Err(crate::python::errors::invalid_argument(
                            "langevin_friction requires langevin_noise=\"white\"",
                        ));
                    }
                    GleNoise::Colored
                }
                Some("white") => {
                    let friction = langevin_friction.unwrap_or(1.0);
                    if !friction.is_finite() || friction <= 0.0 {
                        return Err(crate::python::errors::invalid_argument(
                            "langevin_friction must be finite and positive",
                        ));
                    }
                    GleNoise::White { friction }
                }
                Some(other) => {
                    return Err(crate::python::errors::invalid_argument(format!(
                        "langevin_noise must be \"colored\" or \"white\", got {other:?}"
                    )));
                }
            };
            BoxEscape::Langevin(GleEscapeConfig {
                steps,
                omega0,
                dt,
                noise,
            })
        }
        Some(other) => {
            return Err(crate::python::errors::invalid_argument(format!(
                "escape must be \"gaussian\" or \"langevin\", got {other:?}"
            )));
        }
    };

    let config = BoxEnsembleConfig {
        replicas,
        budget,
        history,
        membership,
        identity_tol: id_tol,
        shared_deposits: deposits,
        shared_visit_policy: visit_policy,
        escape: escape_mode,
    };

    let coverage = if any_coverage_override || any_hop_override {
        let defaults = BoxCoverageConfig::default();
        let radius = coverage_radius.unwrap_or(defaults.radius);
        if !radius.is_finite() || radius <= 0.0 {
            return Err(crate::python::errors::invalid_argument(
                "coverage radius must be finite and positive",
            ));
        }
        let height = coverage_height.unwrap_or(defaults.height);
        if !height.is_finite() || height < 0.0 {
            return Err(crate::python::errors::invalid_argument(
                "coverage_height must be finite and non-negative",
            ));
        }
        let well_tempering = coverage_well_tempering.unwrap_or(defaults.well_tempering);
        if !well_tempering.is_finite() || well_tempering <= 1.0 {
            return Err(crate::python::errors::invalid_argument(
                "coverage_well_tempering must be finite and greater than 1",
            ));
        }
        let peer_weight = coverage_peer_weight.unwrap_or(defaults.peer_weight);
        if !peer_weight.is_finite() || peer_weight < 0.0 {
            return Err(crate::python::errors::invalid_argument(
                "coverage_peer_weight must be finite and non-negative",
            ));
        }
        let default_shared =
            matches!(history, crate::methods::ensemble::HistoryMode::Shared) && deposits > 0;
        Some(BoxCoverageConfig {
            shared: coverage_shared.unwrap_or(default_shared),
            radius,
            neighbors: coverage_neighbors.unwrap_or(defaults.neighbors),
            height,
            well_tempering,
            peer_weight,
        })
    } else {
        None
    };

    Ok((config, coverage, any_coverage_override))
}

/// Communicating box hops: escape, L-BFGS quench, and Euclidean minimum history.
///
/// Four (or `replicas`) algebraic hop chains divide one work-unit `budget`
/// over `[low, high]`, optionally seeded from `x0`, using `grad_fn` for
/// quenches and optional Langevin escapes. They maintain a `"shared"`,
/// `"private"`, or `"none"` Euclidean minimum `history` (`membership`
/// `"accepted"` or `"all"`, tolerance `identity_tol`, visit policy
/// `shared_visit_policy`, and bias count `shared_deposits`) with Goedecker
/// escape feedback. By default (`escape=None` or `"gaussian"`) the escape move
/// is a reflected Gaussian kick on the box; `escape="langevin"` runs a bounded
/// GLE-Langevin escape controlled by `langevin_steps`, `langevin_omega0`,
/// `langevin_dt`, `langevin_noise`, and `langevin_friction`. Evaluated-region
/// peer separation is configured by `coverage_shared`, `coverage_radius`,
/// `coverage_neighbors`, `coverage_height`, `coverage_well_tempering`, and
/// `coverage_peer_weight`. This is not cluster hopping. A callback raising
/// `BaseException` that is not an `Exception` stops the ensemble at once and
/// is re-raised; the best point found is kept.
///
/// Returns a dict with `best_val`, `best_pos`, `charged`, `n_evals`,
/// `n_grads`, `hops`, `history_observations`, `history_minima`,
/// `history_attempts`, `history_refusals`, `history_seconds`,
/// `shared_deposits`, `coverage_observations`, `coverage_published`,
/// `coverage_applied_foreign`, `coverage_capped_foreign`,
/// `coverage_regions_per_chain`, `coverage_recrossings`,
/// `coverage_peer_recrossings`, `coverage_peer_only_recrossings`,
/// `coverage_escape_updates`, `coverage_novel_arrivals`,
/// `coverage_novelty_updates`, `coverage_published_samples`,
/// `coverage_applied_foreign_samples`, `coverage_sample_peer_checks`,
/// `coverage_sample_anchor_overlaps`, `coverage_sample_anchor_only_overlaps`,
/// `coverage_sample_overlaps`, `coverage_repelled_proposals`,
/// `coverage_constrained_repulsions`, and `coverage_decisions`.
#[pyfunction]
#[pyo3(signature = (
    obj_fn,
    low,
    high,
    budget,
    seed = 0,
    grad_fn = None,
    x0 = None,
    replicas = 4,
    history = "shared",
    membership = "accepted",
    *,
    identity_tol = None,
    shared_deposits = None,
    shared_visit_policy = None,
    escape = None,
    langevin_steps = None,
    langevin_omega0 = None,
    langevin_dt = None,
    langevin_noise = None,
    langevin_friction = None,
    coverage_shared = None,
    coverage_radius = None,
    coverage_neighbors = None,
    coverage_height = None,
    coverage_well_tempering = None,
    coverage_peer_weight = None,
))]
#[allow(clippy::too_many_arguments)]
fn box_ensemble_optimize(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    seed: u64,
    grad_fn: Option<Py<PyAny>>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    replicas: usize,
    history: &str,
    membership: &str,
    identity_tol: Option<f64>,
    shared_deposits: Option<usize>,
    shared_visit_policy: Option<&str>,
    escape: Option<&str>,
    langevin_steps: Option<usize>,
    langevin_omega0: Option<f64>,
    langevin_dt: Option<f64>,
    langevin_noise: Option<&str>,
    langevin_friction: Option<f64>,
    coverage_shared: Option<bool>,
    coverage_radius: Option<f64>,
    #[pyo3(from_py_with = coverage_neighbor_count_opt)] coverage_neighbors: Option<usize>,
    coverage_height: Option<f64>,
    coverage_well_tempering: Option<f64>,
    coverage_peer_weight: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let parsed = parse_box_search(low, high, budget, replicas, x0, history, membership)?;
    let Some(grad_fn) = grad_fn else {
        return Err(crate::python::errors::invalid_argument(
            "box_ensemble_optimize requires grad_fn; use ensemble_optimize without a gradient",
        ));
    };
    let (config, coverage, has_coverage_override) = build_box_hop_configs(
        replicas,
        budget,
        parsed.history,
        parsed.membership,
        true,
        identity_tol,
        shared_deposits,
        shared_visit_policy,
        escape,
        langevin_steps,
        langevin_omega0,
        langevin_dt,
        langevin_noise,
        langevin_friction,
        coverage_shared,
        coverage_radius,
        coverage_neighbors,
        coverage_height,
        coverage_well_tempering,
        coverage_peer_weight,
    )?;
    let seed_view = parsed.x0.as_ref().map(|a| a.view());
    let obj = CallableObjective::new(obj_fn, parsed.bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let dim = parsed.dim;
    let grad = CallablePyGradient::new(grad_fn, dim, &errors);
    let result = with_replica_threads(py, || {
        if has_coverage_override && let Some(ref cov) = coverage {
            crate::methods::box_hopping::box_ensemble_optimize_with_coverage(
                &obj, &grad, seed, seed_view, &config, cov,
            )
        } else {
            crate::methods::box_hopping::box_ensemble_optimize(
                &obj, &grad, seed, seed_view, &config,
            )
        }
    });
    let out = PyDict::new(py);
    out.set_item("best_val", result.best_val)?;
    out.set_item("best_pos", py_view1(py, result.best_pos.view()))?;
    out.set_item("charged", result.n_evals.saturating_add(result.n_grads))?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("hops", result.hops)?;
    out.set_item("history_observations", result.history_observations)?;
    out.set_item("history_minima", result.history_minima)?;
    out.set_item("history_attempts", result.history_cost.0)?;
    out.set_item("history_refusals", result.history_cost.1)?;
    out.set_item("history_seconds", result.history_cost.2)?;
    out.set_item("shared_deposits", result.shared_deposits)?;
    out.set_item("coverage_observations", result.coverage.local_observations)?;
    out.set_item("coverage_published", result.coverage.published_visits)?;
    out.set_item(
        "coverage_applied_foreign",
        result.coverage.applied_foreign_visits,
    )?;
    out.set_item(
        "coverage_capped_foreign",
        result.coverage.capped_foreign_visits,
    )?;
    out.set_item(
        "coverage_regions_per_chain",
        result.coverage.per_chain_regions,
    )?;
    out.set_item("coverage_recrossings", result.coverage.recrossings)?;
    out.set_item(
        "coverage_peer_recrossings",
        result.coverage.peer_recrossings,
    )?;
    out.set_item(
        "coverage_peer_only_recrossings",
        result.coverage.peer_only_recrossings,
    )?;
    out.set_item("coverage_escape_updates", result.coverage.escape_updates)?;
    out.set_item("coverage_novel_arrivals", result.coverage.novel_arrivals)?;
    out.set_item("coverage_novelty_updates", result.coverage.novelty_updates)?;
    out.set_item(
        "coverage_published_samples",
        result.coverage.published_samples,
    )?;
    out.set_item(
        "coverage_applied_foreign_samples",
        result.coverage.applied_foreign_samples,
    )?;
    out.set_item(
        "coverage_sample_peer_checks",
        result.coverage.sample_peer_checks,
    )?;
    out.set_item(
        "coverage_sample_anchor_overlaps",
        result.coverage.sample_anchor_overlaps,
    )?;
    out.set_item(
        "coverage_sample_anchor_only_overlaps",
        result.coverage.sample_anchor_only_overlaps,
    )?;
    out.set_item("coverage_sample_overlaps", result.coverage.sample_overlaps)?;
    out.set_item(
        "coverage_repelled_proposals",
        result.coverage.repelled_proposals,
    )?;
    out.set_item(
        "coverage_constrained_repulsions",
        result.coverage.constrained_repulsions,
    )?;
    out.set_item(
        "coverage_decisions",
        coverage_decisions_dict(py, &result.coverage_decisions)?,
    )?;
    errors.finish(py)?;
    Ok(out.into())
}

/// Box search split on gradient: hop-and-quench, values-only hop chains, or
/// the values-only portfolio.
///
/// Accepts the same box, `budget`, `seed`, `grad_fn`, `x0`, `replicas`,
/// `history`, `membership`, `identity_tol`, `shared_deposits`,
/// `shared_visit_policy`, `escape` (`"gaussian"` or `"langevin"` with
/// `langevin_steps`, `langevin_omega0`, `langevin_dt`, `langevin_noise`,
/// `langevin_friction`), and `coverage_*` (`coverage_shared`,
/// `coverage_radius`, `coverage_neighbors`, `coverage_height`,
/// `coverage_well_tempering`, `coverage_peer_weight`) parameters as
/// `box_ensemble_optimize`, while allowing `grad_fn=None`. A callback raising
/// `BaseException` that is not an `Exception` stops the search at once and is
/// re-raised; the best point found is kept.
///
/// Returns a dict with `best_val`, `best_pos`, `charged`, `n_evals`,
/// `n_grads`, `hops`, `history_observations`, `history_minima`,
/// `history_attempts`, `history_refusals`, `history_seconds`,
/// `coverage_observations`, `coverage_published`, `coverage_applied_foreign`,
/// `coverage_capped_foreign`, `coverage_regions_per_chain`,
/// `coverage_recrossings`, `coverage_peer_recrossings`,
/// `coverage_peer_only_recrossings`, `coverage_escape_updates`,
/// `coverage_novel_arrivals`, `coverage_novelty_updates`,
/// `coverage_published_samples`, `coverage_applied_foreign_samples`,
/// `coverage_sample_peer_checks`, `coverage_sample_anchor_overlaps`,
/// `coverage_sample_anchor_only_overlaps`, `coverage_sample_overlaps`,
/// `coverage_repelled_proposals`, `coverage_constrained_repulsions`, and
/// `coverage_decisions`.
#[pyfunction]
#[pyo3(signature = (
    obj_fn,
    low,
    high,
    budget,
    seed = 0,
    grad_fn = None,
    x0 = None,
    replicas = 4,
    history = "shared",
    membership = "accepted",
    *,
    identity_tol = None,
    shared_deposits = None,
    shared_visit_policy = None,
    escape = None,
    langevin_steps = None,
    langevin_omega0 = None,
    langevin_dt = None,
    langevin_noise = None,
    langevin_friction = None,
    coverage_shared = None,
    coverage_radius = None,
    coverage_neighbors = None,
    coverage_height = None,
    coverage_well_tempering = None,
    coverage_peer_weight = None,
))]
#[allow(clippy::too_many_arguments)]
fn ensemble_optimize(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    seed: u64,
    grad_fn: Option<Py<PyAny>>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    replicas: usize,
    history: &str,
    membership: &str,
    identity_tol: Option<f64>,
    shared_deposits: Option<usize>,
    shared_visit_policy: Option<&str>,
    escape: Option<&str>,
    langevin_steps: Option<usize>,
    langevin_omega0: Option<f64>,
    langevin_dt: Option<f64>,
    langevin_noise: Option<&str>,
    langevin_friction: Option<f64>,
    coverage_shared: Option<bool>,
    coverage_radius: Option<f64>,
    #[pyo3(from_py_with = coverage_neighbor_count_opt)] coverage_neighbors: Option<usize>,
    coverage_height: Option<f64>,
    coverage_well_tempering: Option<f64>,
    coverage_peer_weight: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let parsed = parse_box_search(low, high, budget, replicas, x0, history, membership)?;
    let (config, coverage, _) = build_box_hop_configs(
        replicas,
        budget,
        parsed.history,
        parsed.membership,
        grad_fn.is_some(),
        identity_tol,
        shared_deposits,
        shared_visit_policy,
        escape,
        langevin_steps,
        langevin_omega0,
        langevin_dt,
        langevin_noise,
        langevin_friction,
        coverage_shared,
        coverage_radius,
        coverage_neighbors,
        coverage_height,
        coverage_well_tempering,
        coverage_peer_weight,
    )?;
    let seed_view = parsed.x0.as_ref().map(|a| a.view());
    let obj = CallableObjective::new(obj_fn, parsed.bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let dim = parsed.dim;
    let history_mode = parsed.history;
    let membership = parsed.membership;
    let result = with_replica_threads(py, || {
        let grad = grad_fn.map(|fn_| CallablePyGradient::new(fn_, dim, &errors));
        if let Some(coverage) = coverage.as_ref() {
            crate::methods::box_hopping::ensemble_hop_optimize_with_config(
                &obj,
                grad.as_ref(),
                seed,
                seed_view,
                &config,
                coverage,
            )
        } else {
            crate::methods::box_hopping::ensemble_hop_optimize(
                &obj,
                grad.as_ref(),
                seed,
                seed_view,
                budget,
                replicas,
                history_mode,
                membership,
            )
        }
    });
    let out = PyDict::new(py);
    out.set_item("best_val", result.best_val)?;
    out.set_item("best_pos", py_view1(py, result.best_pos.view()))?;
    out.set_item("charged", result.charged)?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("hops", result.hops)?;
    out.set_item("history_observations", result.history_observations)?;
    out.set_item("history_minima", result.history_minima)?;
    out.set_item("history_attempts", result.history_cost.0)?;
    out.set_item("history_refusals", result.history_cost.1)?;
    out.set_item("history_seconds", result.history_cost.2)?;
    out.set_item("coverage_observations", result.coverage.local_observations)?;
    out.set_item("coverage_published", result.coverage.published_visits)?;
    out.set_item(
        "coverage_applied_foreign",
        result.coverage.applied_foreign_visits,
    )?;
    out.set_item(
        "coverage_capped_foreign",
        result.coverage.capped_foreign_visits,
    )?;
    out.set_item(
        "coverage_regions_per_chain",
        result.coverage.per_chain_regions,
    )?;
    out.set_item("coverage_recrossings", result.coverage.recrossings)?;
    out.set_item(
        "coverage_peer_recrossings",
        result.coverage.peer_recrossings,
    )?;
    out.set_item(
        "coverage_peer_only_recrossings",
        result.coverage.peer_only_recrossings,
    )?;
    out.set_item("coverage_escape_updates", result.coverage.escape_updates)?;
    out.set_item("coverage_novel_arrivals", result.coverage.novel_arrivals)?;
    out.set_item("coverage_novelty_updates", result.coverage.novelty_updates)?;
    out.set_item(
        "coverage_published_samples",
        result.coverage.published_samples,
    )?;
    out.set_item(
        "coverage_applied_foreign_samples",
        result.coverage.applied_foreign_samples,
    )?;
    out.set_item(
        "coverage_sample_peer_checks",
        result.coverage.sample_peer_checks,
    )?;
    out.set_item(
        "coverage_sample_anchor_overlaps",
        result.coverage.sample_anchor_overlaps,
    )?;
    out.set_item(
        "coverage_sample_anchor_only_overlaps",
        result.coverage.sample_anchor_only_overlaps,
    )?;
    out.set_item("coverage_sample_overlaps", result.coverage.sample_overlaps)?;
    out.set_item(
        "coverage_repelled_proposals",
        result.coverage.repelled_proposals,
    )?;
    out.set_item(
        "coverage_constrained_repulsions",
        result.coverage.constrained_repulsions,
    )?;
    out.set_item(
        "coverage_decisions",
        coverage_decisions_dict(py, &result.coverage_decisions)?,
    )?;
    errors.finish(py)?;
    Ok(out.into())
}

/// Budget-Feasible Window Temperature (BFWT / D11).
///
/// Clamps design temperature T_des = (1/2)·gap/d into the D6∩D7 window
/// [b_hat/log(B+e), 2·gap/d]. When `barrier_hat` is 0, recovers GPMD.
/// Local law under the
/// stated models only — not a dual-annealing field-SOTA claim.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, budget, seed = 0, barrier_hat = 0.0, grad_fn = None, x0 = None))]
fn bfwt_optimize(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    seed: u64,
    barrier_hat: f64,
    grad_fn: Option<Py<PyAny>>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    require_positive_budget(budget)?;
    if !barrier_hat.is_finite() || barrier_hat < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "barrier_hat must be a finite non-negative float",
        ));
    }
    let (bounds, dim, seed_arr) = parse_box(low, high, x0)?;
    let seed_view = seed_arr.as_ref().map(|a| a.view());
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let result = match grad_fn {
        Some(grad_fn) => {
            let grad = CallablePyGradient::new(grad_fn, dim, &errors);
            crate::methods::bfwt::bfwt_optimize(
                &obj,
                Some(&grad),
                budget,
                seed,
                barrier_hat,
                seed_view,
            )
        }
        None => crate::methods::bfwt::bfwt_optimize::<_, CallablePyGradient>(
            &obj,
            None,
            budget,
            seed,
            barrier_hat,
            seed_view,
        ),
    };
    let out = PyDict::new(py);
    out.set_item("best_val", result.best_val)?;
    out.set_item("best_pos", py_view1(py, result.best_pos.view()))?;
    out.set_item("n_evals", result.n_evals)?;
    out.set_item("n_grads", result.n_grads)?;
    out.set_item("n_accept", result.n_accept)?;
    out.set_item("last_mode", result.last_mode.as_str())?;
    errors.finish(py)?;
    Ok(out.into())
}

/// A bare `usize` extraction truncates a float. Neighbour counts are whole.
fn coverage_neighbor_count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if value.is_instance_of::<PyFloat>() {
        return Err(PyTypeError::new_err(
            "coverage_neighbors must be an integer",
        ));
    }
    value.extract()
}

/// Runs the Thompson-allocated portfolio global optimizer.
///
/// One generic driver with a single budget knob: a discounted
/// Beta-Bernoulli posterior over the library's building blocks (QMC
/// restart descent, adaptive basin hopping, archive-fit
/// additive-surrogate independence proposals, best/1/bin differential
/// evolution, preconditioned GLE-Langevin, shifted-QMC trust-region
/// polls, generalized simulated annealing, the Bayesian-pilot tuned
/// classical point, parallel tempering, q-Gaussian HMC, and the
/// active-subspace collapse) allocates budget slices by Thompson
/// sampling under a decaying uniform floor. Objective and
/// native-gradient evaluations share the budget at one unit each; all
/// scheduler quantities derive from the budget, the dimension, and the
/// arm count.
///
/// Args:
///   obj_fn: Python callable `f(numpy.ndarray) -> float`.
///   low, high: numpy box bounds.
///   budget: combined objective + gradient evaluation budget.
///   seed: RNG seed.
///   grad_fn: optional gradient callable; enables the gradient arms
///     and the final polish.
///   noise_sigma: optional stochastic evaluation noise scale for OSA
///     acceptance; `None` uses exact Metropolis.
///   policy: `"auto"` (feature-based regime routing) or `"legacy"`.
///   x0: optional starting point clipped onto `[low, high]`.
///   replicas: number of portfolio controllers sharing `budget`.
///   coverage_shared: share global proposal samples across replicas at arm
///     checkpoints when `replicas > 1`.
///   coverage_radius: peer-interaction radius in normalized RMS box units.
///   coverage_neighbors: cyclic peer-ring radius (`0` is all-to-all).
///   coverage_height: well-tempered coverage deposit height.
///   coverage_well_tempering: well-tempering factor (`> 1`).
///   coverage_peer_weight: weight applied to foreign peer samples.
///
/// Returns:
///   A dict with `best_pos`, `best_val`, `n_evals`, `n_grads`, `arm_pulls`,
///   `arm_successes`, and `hop_state` (`(pos, val)` or `None`). When
///   `replicas > 1`, also includes `replicas` (per-replica result dicts),
///   `charged`, `coverage_published_samples`,
///   `coverage_applied_foreign_samples`, `coverage_sample_peer_checks`,
///   `coverage_sample_anchor_overlaps`,
///   `coverage_sample_anchor_only_overlaps`, `coverage_sample_overlaps`,
///   `coverage_repelled_proposals`, and `coverage_constrained_repulsions`.
///
/// A callback raising `BaseException` that is not an `Exception` stops the
/// portfolio at once and is re-raised. The best point found is kept.
#[pyfunction]
#[pyo3(signature = (
    obj_fn,
    low,
    high,
    budget,
    seed = 0,
    grad_fn = None,
    noise_sigma = None,
    policy = "auto",
    x0 = None,
    *,
    replicas = 1,
    coverage_shared = true,
    coverage_radius = 0.05,
    coverage_neighbors = 0,
    coverage_height = 0.1,
    coverage_well_tempering = 5.0,
    coverage_peer_weight = 1.0,
))]
fn global_optimize(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    budget: usize,
    seed: u64,
    grad_fn: Option<Py<PyAny>>,
    noise_sigma: Option<f64>,
    policy: &str,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    replicas: usize,
    coverage_shared: bool,
    coverage_radius: f64,
    #[pyo3(from_py_with = coverage_neighbor_count)] coverage_neighbors: usize,
    coverage_height: f64,
    coverage_well_tempering: f64,
    coverage_peer_weight: f64,
) -> PyResult<Py<PyDict>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    validate_box_bounds(&low_vec, &high_vec)?;
    if budget == 0 {
        return Err(crate::python::errors::invalid_argument(
            "budget must be positive",
        ));
    }
    let start = read_x0_clipped(x0, &low_vec, &high_vec)?;
    let dim = low_vec.len();
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    if let Some(sigma) = noise_sigma
        && (sigma <= 0.0 || !sigma.is_finite())
    {
        return Err(crate::python::errors::invalid_argument(
            "noise_sigma must be positive and finite",
        ));
    }
    let pol = match policy {
        "auto" | "Auto" | "" => crate::PortfolioPolicy::Auto,
        "legacy" | "Legacy" => crate::PortfolioPolicy::Legacy,
        other => {
            return Err(crate::python::errors::invalid_argument(format!(
                "policy must be 'auto' or 'legacy', got {other:?}"
            )));
        }
    };
    if replicas == 0 {
        return Err(crate::python::errors::invalid_argument(
            "replicas must be positive",
        ));
    }
    if !coverage_radius.is_finite() || coverage_radius <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "coverage_radius must be positive and finite",
        ));
    }
    if !coverage_height.is_finite() || coverage_height < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "coverage_height must be non-negative and finite",
        ));
    }
    if !coverage_well_tempering.is_finite() || coverage_well_tempering <= 1.0 {
        return Err(crate::python::errors::invalid_argument(
            "coverage_well_tempering must be finite and greater than 1",
        ));
    }
    if !coverage_peer_weight.is_finite() || coverage_peer_weight < 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "coverage_peer_weight must be non-negative and finite",
        ));
    }
    let x0_view = start.as_ref().map(|x| x.view());
    if replicas > 1 {
        let config = crate::methods::portfolio::PortfolioEnsembleConfig {
            replicas,
            budget,
            noise_sigma,
            policy: pol,
            coverage: crate::methods::BoxCoverageConfig {
                shared: coverage_shared,
                radius: coverage_radius,
                neighbors: coverage_neighbors,
                height: coverage_height,
                well_tempering: coverage_well_tempering,
                peer_weight: coverage_peer_weight,
            },
        };
        let grad = grad_fn.map(|fn_| CallablePyGradient::new(fn_, dim, &errors));
        let out = portfolio_peers::run(py, &obj, grad.as_ref(), seed, &config);
        errors.finish(py)?;
        return out;
    }
    let result = match grad_fn {
        Some(grad_fn) => {
            let grad = CallablePyGradient::new(grad_fn, dim, &errors);
            crate::portfolio_optimize_from(
                &obj,
                Some(&grad),
                budget,
                seed,
                noise_sigma,
                pol,
                x0_view,
            )
        }
        None => crate::portfolio_optimize_from::<_, CallablePyGradient>(
            &obj,
            None,
            budget,
            seed,
            noise_sigma,
            pol,
            x0_view,
        ),
    };
    errors.finish(py)?;
    portfolio_result_to_dict(py, result)
}

/// Runs the portfolio global optimizer with a native `Objective` handle.
///
/// Accepts `objective`, `budget`, `seed`, `use_gradient`, `noise_sigma`, `x0`,
/// and keyword-only `policy` (`"auto"` or `"legacy"`). Returns a dict with
/// `best_pos`, `best_val`, `n_evals`, `n_grads`, `arm_pulls`, `arm_successes`,
/// and `hop_state`.
#[pyfunction]
#[pyo3(signature = (
    objective,
    budget,
    seed = 0,
    use_gradient = true,
    noise_sigma = None,
    x0 = None,
    *,
    policy = "auto",
))]
fn global_optimize_objective(
    py: Python<'_>,
    objective: PyRef<'_, PyObjective>,
    budget: usize,
    seed: u64,
    use_gradient: bool,
    noise_sigma: Option<f64>,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    policy: &str,
) -> PyResult<Py<PyDict>> {
    if budget == 0 {
        return Err(crate::python::errors::invalid_argument(
            "budget must be positive",
        ));
    }
    if let Some(sigma) = noise_sigma
        && (sigma <= 0.0 || !sigma.is_finite())
    {
        return Err(crate::python::errors::invalid_argument(
            "noise_sigma must be positive and finite",
        ));
    }
    let pol = match policy {
        "auto" | "Auto" | "" => crate::PortfolioPolicy::Auto,
        "legacy" | "Legacy" => crate::PortfolioPolicy::Legacy,
        other => {
            return Err(crate::python::errors::invalid_argument(format!(
                "policy must be 'auto' or 'legacy', got {other:?}"
            )));
        }
    };
    let bounds = <PyObjective as Objective<f64>>::bounds(&objective);
    let low_buf;
    let low = match bounds.low.as_slice() {
        Some(slice) => slice,
        None => {
            low_buf = bounds.low.to_vec();
            &low_buf
        }
    };
    let high_buf;
    let high = match bounds.high.as_slice() {
        Some(slice) => slice,
        None => {
            high_buf = bounds.high.to_vec();
            &high_buf
        }
    };
    let start = read_x0_clipped(x0, low, high)?;
    let x0_view = start.as_ref().map(|x| x.view());
    let result = if use_gradient {
        crate::portfolio_optimize_from(
            &*objective,
            Some(&*objective),
            budget,
            seed,
            noise_sigma,
            pol,
            x0_view,
        )
    } else {
        crate::portfolio_optimize_from::<_, PyObjective>(
            &*objective,
            None,
            budget,
            seed,
            noise_sigma,
            pol,
            x0_view,
        )
    };
    portfolio_result_to_dict(py, result)
}

// ---------------------------------------------------------------------------
// Preset enum + dispatch.
// ---------------------------------------------------------------------------

/// Preset selector accepted by `run`. Matches one of the three
/// IISE-manuscript points.
#[derive(FromPyObject)]
enum Preset {
    #[pyo3(transparent)]
    Boltzmann(PyBoltzmann),
    #[pyo3(transparent)]
    Fast(PyFast),
    #[pyo3(transparent)]
    Gsa(PyGsa),
}

impl Preset {
    /// Refuses parameters the component constructors would panic on.
    fn validate(&self) -> PyResult<()> {
        let (t_init, scale, scale_name) = match self {
            Preset::Boltzmann(p) => (p.t_init, p.sigma, "sigma"),
            Preset::Fast(p) => (p.t_init, p.gamma, "gamma"),
            Preset::Gsa(p) => (p.t_init, 1.0, "scale"),
        };
        if !(t_init.is_finite() && t_init > 0.0) {
            return Err(crate::python::errors::invalid_argument(format!(
                "t_init must be positive and finite, got {t_init}"
            )));
        }
        if !(scale.is_finite() && scale > 0.0) {
            return Err(crate::python::errors::invalid_argument(format!(
                "{scale_name} must be positive and finite, got {scale}"
            )));
        }
        if let Preset::Gsa(p) = self {
            if !(p.q_v > 1.0 && p.q_v < 3.0) {
                return Err(crate::python::errors::invalid_argument(format!(
                    "q_v must lie in (1, 3), got {}",
                    p.q_v
                )));
            }
            if !p.q_a.is_finite() {
                return Err(crate::python::errors::invalid_argument(
                    "q_a must be finite",
                ));
            }
        }
        Ok(())
    }
}

/// Runs the SA driver inside the box and returns a `History`.
///
/// Every proposal is mirror-reflected into `[low, high]`, so every point
/// `obj_fn` sees, and the returned `best_pos`, lies inside the box.
///
/// Args:
///   obj_fn: Python callable `f(numpy.ndarray) -> float` evaluated at every
///           proposal. Held via the GIL.
///   low, high: numpy arrays defining the box. Same length defines the
///              objective dimensionality.
///   preset: one of `Boltzmann()`, `Fast()`, `Gsa()` from `anneal`.
///   n_epochs, steps_per_epoch: SA loop dimensions.
///   seed: u64 seed for the StdRng.
///   x0: optional starting point inside the box; a uniform draw otherwise.
///   max_evals: optional cap on calls to `obj_fn`, the start included. The
///              cooling schedule still spans `n_epochs`; the cap ends the run
///              inside the epoch where it falls.
///
/// The start costs one evaluation, so the run makes
/// `1 + n_epochs * steps_per_epoch` calls to `obj_fn`, or `max_evals` when
/// that is smaller. A callback raising `BaseException` that is not an
/// `Exception` stops the walk at once. The best point found is kept, and
/// the exception is re-raised.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, preset, n_epochs = 100, steps_per_epoch = 200, seed = 42, x0 = None, max_evals = None))]
fn run(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    preset: Preset,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    max_evals: Option<usize>,
) -> PyResult<PyHistory> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    validate_box_bounds(&low_vec, &high_vec)?;
    preset.validate()?;
    validate_max_evals(max_evals)?;
    let start = read_x0(x0, &low_vec, &high_vec)?;
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let history = match preset {
        Preset::Boltzmann(p) => {
            let v = boltzmann_in_box(obj, p.t_init, p.sigma)
                .map_err(|e| crate::python::errors::invalid_argument(format!("{e}")))?;
            crate::runner::run_rs_variant_from(v, n_epochs, steps_per_epoch, seed, start, max_evals)
        }
        Preset::Fast(p) => {
            let v = fast_in_box(obj, p.t_init, p.gamma)
                .map_err(|e| crate::python::errors::invalid_argument(format!("{e}")))?;
            crate::runner::run_rs_variant_from(v, n_epochs, steps_per_epoch, seed, start, max_evals)
        }
        Preset::Gsa(p) => {
            let v = gsa_in_box(obj, p.t_init, p.q_v, p.q_a)
                .map_err(|e| crate::python::errors::invalid_argument(format!("{e}")))?;
            crate::runner::run_rs_variant_from(v, n_epochs, steps_per_epoch, seed, start, max_evals)
        }
    };
    errors.finish(py)?;
    Ok(PyHistory::from(history))
}

/// DECAF classes of the atoms of several frames.
///
/// `frames` is a sequence of flat ``x y z`` coordinate vectors (one per
/// frame, the same atoms in the same order, no cell). `species` gives one
/// atomic number per atom and splits the neighbour density by element;
/// ``None`` treats all atoms alike. `rcut` is the neighbour cutoff in the
/// units of the coordinates; `n_max` and `l_max` default to the DECAF spec.
/// `radius` is the leader radius; ``None`` takes half the median distance
/// between a subsample of the pooled rows.
///
/// Returns a dict with `classes` (one list of class indices per frame,
/// comparable across frames), `radius`, `leaders` and `descriptor`
/// (always ``"anneal"``: the rows are anneal's own expansion).
#[pyfunction]
#[pyo3(signature = (frames, species = None, *, rcut = 3.5, radius = None, n_max = None, l_max = None))]
fn decaf_atom_classes<'py>(
    py: Python<'py>,
    frames: Vec<Vec<f64>>,
    species: Option<Vec<u32>>,
    rcut: f64,
    radius: Option<f64>,
    n_max: Option<usize>,
    l_max: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let base = crate::soap::SoapSpec::default();
    let spec = crate::soap::SoapSpec {
        n_max: n_max.unwrap_or(base.n_max),
        l_max: l_max.unwrap_or(base.l_max),
        rcut_nn: rcut,
    };
    if spec.n_max == 0 {
        return Err(crate::python::errors::invalid_argument(
            "n_max must be positive",
        ));
    }
    let result = py
        .detach(|| crate::decaf::atom_classes(&frames, species.as_deref(), spec, radius))
        .map_err(|e| crate::python::errors::invalid_argument(e.to_string()))?;
    let out = PyDict::new(py);
    out.set_item("classes", result.classes)?;
    out.set_item("radius", result.radius)?;
    out.set_item("leaders", result.leaders)?;
    out.set_item("descriptor", result.descriptor)?;
    Ok(out)
}

/// Low-discrepancy points scaled to the supplied box bounds.
#[pyfunction]
#[pyo3(signature = (low, high, n, skip = 1))]
fn low_discrepancy_points(
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    n: usize,
    skip: u64,
) -> PyResult<Vec<Vec<f64>>> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    if low_vec.is_empty() {
        return Err(crate::python::errors::invalid_argument(
            "bounds must have at least one dimension",
        ));
    }
    if low_vec
        .iter()
        .zip(high_vec.iter())
        .any(|(&lo, &hi)| hi < lo)
    {
        return Err(crate::python::errors::invalid_argument(
            "each upper bound must be greater than or equal to the lower bound",
        ));
    }
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 0.0);
    let points = eindir_core::low_discrepancy_points(&bounds, n, skip);
    Ok(points.outer_iter().map(|row| row.to_vec()).collect())
}

/// Low-discrepancy BGSA pilot draws `(T_0, sigma, q_v)`.
#[pyfunction]
#[pyo3(signature = (n, seed = 42))]
fn pilot_draws_qmc(n: usize, seed: u64) -> PyResult<Vec<Vec<f64>>> {
    let prior = crate::methods::PilotPrior::default();
    let draws = crate::methods::pilot_draws_qmc(&prior, n, seed);
    Ok(draws
        .into_iter()
        .map(|(t_init, sigma, q_v)| vec![t_init, sigma, q_v])
        .collect())
}

/// Runs the SA driver inside the box from a low-discrepancy multistart design.
///
/// `x0`, when supplied, replaces the first design point. Every start costs one
/// evaluation, so the run makes `n_starts * (1 + n_epochs * steps_per_epoch)`
/// calls to `obj_fn`, and every one of them lies inside `[low, high]`.
/// `max_evals`, when supplied, is split as evenly as possible over the starts
/// and caps the total.
#[pyfunction]
#[pyo3(signature = (obj_fn, low, high, preset, n_starts = 8, n_epochs = 100, steps_per_epoch = 200, seed = 42, x0 = None, max_evals = None))]
fn run_qmc(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    low: PyReadonlyArray1<'_, f64>,
    high: PyReadonlyArray1<'_, f64>,
    preset: Preset,
    n_starts: usize,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<PyReadonlyArray1<'_, f64>>,
    max_evals: Option<usize>,
) -> PyResult<PyHistory> {
    let low_vec = low.as_slice()?.to_vec();
    let high_vec = high.as_slice()?.to_vec();
    validate_max_evals(max_evals)?;
    if low_vec.len() != high_vec.len() {
        return Err(crate::python::errors::invalid_argument(
            "low and high must have the same length",
        ));
    }
    if low_vec.is_empty() {
        return Err(crate::python::errors::invalid_argument(
            "bounds must have at least one dimension",
        ));
    }
    if low_vec.iter().zip(high_vec.iter()).any(|(&lo, &hi)| {
        !lo.is_finite() || !hi.is_finite() || !(2.0 * (hi - lo)).is_finite() || hi < lo
    }) || !low_vec
        .iter()
        .zip(high_vec.iter())
        .map(|(&lo, &hi)| hi - lo)
        .sum::<f64>()
        .is_finite()
    {
        return Err(crate::python::errors::invalid_argument(
            "each bound must be finite and each upper bound must be greater than or equal to the lower bound",
        ));
    }
    preset.validate()?;
    let start = read_x0(x0, &low_vec, &high_vec)?;
    let bounds = Bounds::new(Array1::from_vec(low_vec), Array1::from_vec(high_vec), 1e-9);
    let obj = CallableObjective::new(obj_fn, bounds);
    let errors = obj.errors();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let history = match preset {
        Preset::Boltzmann(p) => {
            let v = boltzmann_in_box(obj, p.t_init, p.sigma)
                .map_err(|e| crate::python::errors::invalid_argument(format!("{e}")))?;
            crate::runner::run_rs_qmc_variant_from(
                v,
                n_starts,
                n_epochs,
                steps_per_epoch,
                seed,
                start,
                max_evals,
            )
        }
        Preset::Fast(p) => {
            let v = fast_in_box(obj, p.t_init, p.gamma)
                .map_err(|e| crate::python::errors::invalid_argument(format!("{e}")))?;
            crate::runner::run_rs_qmc_variant_from(
                v,
                n_starts,
                n_epochs,
                steps_per_epoch,
                seed,
                start,
                max_evals,
            )
        }
        Preset::Gsa(p) => {
            let v = gsa_in_box(obj, p.t_init, p.q_v, p.q_a)
                .map_err(|e| crate::python::errors::invalid_argument(format!("{e}")))?;
            crate::runner::run_rs_qmc_variant_from(
                v,
                n_starts,
                n_epochs,
                steps_per_epoch,
                seed,
                start,
                max_evals,
            )
        }
    };
    errors.finish(py)?;
    Ok(PyHistory::from(history))
}

/// Empirical OSA (Ball, Branke & Meisel 2018) acceptance rate and mean samples
/// per decision for a true cost difference `delta` observed through
/// `Normal(delta, sigma^2)` noise. Exposes the first-class Rust noise-aware
/// acceptance component (`noise_accept::OsaAccept`) to Python; mirrors the
/// reference `experiments/osa.py::acceptance_rate`.
#[pyfunction]
#[pyo3(signature = (delta, temp, sigma, trials = 20000, c_star = 0.0, seed = 0))]
fn osa_acceptance_rate(
    delta: f64,
    temp: f64,
    sigma: f64,
    trials: usize,
    c_star: f64,
    seed: u64,
) -> PyResult<(f64, f64)> {
    if temp.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(crate::python::errors::invalid_argument(
            "temp must be positive",
        ));
    }
    if sigma.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(crate::python::errors::invalid_argument(
            "sigma must be positive",
        ));
    }
    let osa = crate::noise_accept::OsaAccept::with_params(c_star, 100_000);
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    Ok(osa.acceptance_rate(delta, temp, sigma, trials, &mut rng))
}

// ---------------------------------------------------------------------------
// Measured cluster-search layer.
// ---------------------------------------------------------------------------

/// Work ledger: every objective or gradient evaluation is one charged unit.
///
/// Tracks `budget`, `spent`, `remaining`, `best`, `best_state`, optional
/// `target` (`stop_below`), `target_reached`, `stopped`,
/// `answer_polish_calls`, `start_redraws`, and recorded basin `encounters`.
#[pyclass(name = "Ledger")]
pub struct PyLedger {
    inner: crate::methods::cluster_hopping::Ledger,
}

#[pymethods]
impl PyLedger {
    /// Creates a ledger with `budget` charged evaluations.
    #[new]
    fn new(budget: usize) -> Self {
        Self {
            inner: crate::methods::cluster_hopping::Ledger::new(budget),
        }
    }

    /// Charged evaluations the ledger was created with.
    #[getter]
    fn budget(&self) -> usize {
        self.inner.budget()
    }

    /// Charged evaluations spent.
    #[getter]
    fn spent(&self) -> usize {
        self.inner.spent()
    }

    /// Settled evaluations that passed the budget and are not in `spent`.
    #[getter]
    fn settled_beyond_cap(&self) -> usize {
        self.inner.settled_beyond_cap()
    }

    /// Every settled evaluation: `spent` plus `settled_beyond_cap`.
    #[getter]
    fn charged(&self) -> usize {
        self.inner.charged()
    }

    /// Charged evaluations remaining.
    #[getter]
    fn remaining(&self) -> usize {
        self.inner.remaining()
    }

    /// Whole units charged as a fraction of an evaluation, in `spent`.
    #[getter]
    fn priced(&self) -> usize {
        self.inner.priced()
    }

    /// Charges `n` completed evaluations. Returns `False` when they do not
    /// fit; the part past the budget is in `settled_beyond_cap`.
    fn charge_many(&mut self, n: usize) -> bool {
        self.inner.charge_many(n)
    }

    /// Charges a fraction of one evaluation. Returns `False` when the
    /// budget is gone.
    fn charge_frac(&mut self, frac: f64) -> bool {
        self.inner.charge_frac(frac)
    }

    /// A child ledger with its own `budget`, to be settled with
    /// `settle_child`.
    fn slice(&self, budget: usize) -> Self {
        Self {
            inner: self.inner.slice(budget),
        }
    }

    /// Settles a child made by `slice` onto this ledger: its spend, what it
    /// priced and what it settled past its own budget. Returns `False` when
    /// the work does not fit.
    fn settle_child(&mut self, child: PyRef<'_, PyLedger>) -> bool {
        self.inner.settle_child(&child.inner, 0)
    }

    /// Lowest objective value seen, or `+inf` if none.
    #[getter]
    fn best(&self) -> f64 {
        self.inner.best
    }

    /// State attaining `best`, or `None` before any finite record.
    #[getter]
    fn best_state<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .best_state
            .as_ref()
            .map(|state| PyArray1::from_vec(py, state.to_vec()))
    }

    /// Threshold installed by `stop_below`, if any.
    #[getter]
    fn target(&self) -> Option<f64> {
        self.inner.target()
    }

    /// Whether the incumbent has reached the installed threshold.
    #[getter]
    fn target_reached(&self) -> bool {
        self.inner.target_reached()
    }

    /// Whether a caller stop flag is raised on this ledger.
    #[getter]
    fn stopped(&self) -> bool {
        self.inner.stopped()
    }

    /// Charged calls spent tightening recorded answers after the hop.
    #[getter]
    fn answer_polish_calls(&self) -> usize {
        self.inner.answer_polish_calls()
    }

    /// Number of initial-quench redraws after a non-finite start.
    #[getter]
    fn start_redraws(&self) -> usize {
        self.inner.start_redraws().len()
    }

    /// `(spent, energy)` pairs recorded each time the incumbent improved.
    #[getter]
    fn encounters(&self) -> Vec<(usize, f64)> {
        self.inner.encounters().to_vec()
    }

    /// The relaxation boundaries recorded so far, in order. Each is a dict
    /// with `status` (`"validated"` or `"rejected"`), `charged_calls`,
    /// `energy`, `state` and `gradient` (`None` unless validated).
    #[getter]
    fn quench_boundaries<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        use crate::methods::cluster_hopping::QuenchStatus;
        self.inner
            .quench_boundaries()
            .iter()
            .map(|boundary| {
                let item = PyDict::new(py);
                let status = match boundary.status() {
                    QuenchStatus::Validated => "validated",
                    QuenchStatus::Rejected => "rejected",
                };
                item.set_item("status", status)?;
                item.set_item("charged_calls", boundary.charged_calls())?;
                item.set_item("energy", boundary.energy())?;
                item.set_item("state", PyArray1::from_vec(py, boundary.state().to_vec()))?;
                item.set_item(
                    "gradient",
                    boundary
                        .gradient()
                        .map(|values| PyArray1::from_vec(py, values.to_vec())),
                )?;
                Ok(item)
            })
            .collect()
    }

    /// Stop once a recorded energy is at or below `energy`.
    fn stop_below(&mut self, energy: f64) {
        self.inner.stop_below(energy);
    }

    /// Whether `energy` meets the installed target threshold.
    fn below_target(&self, energy: f64) -> bool {
        self.inner.below_target(energy)
    }

    /// Charge one evaluation, returning `False` once exhausted or stopped.
    fn charge(&mut self) -> bool {
        self.inner.charge()
    }

    /// Charge `n` evaluations at once, returning `False` if short of room.
    fn charge_many(&mut self, n: usize) -> bool {
        self.inner.charge_many(n)
    }

    /// Charge a fractional evaluation, settling whole units as debt crosses 1.
    fn charge_frac(&mut self, frac: f64) -> bool {
        self.inner.charge_frac(frac)
    }

    /// Record `(value, state)` when `value` is finite and improves `best`.
    fn record(&mut self, value: f64, state: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let slice = state.as_slice()?;
        self.inner.record(value, ArrayView1::from(slice));
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "Ledger(budget={}, spent={}, best={:?})",
            self.inner.budget(),
            self.inner.spent(),
            self.inner.best
        )
    }
}

#[derive(Default)]
struct PythonCallCounts {
    total: std::sync::atomic::AtomicUsize,
    /// Pair evaluations. Incremented only from `value_and_gradient`,
    /// never derived from the other counters.
    split_pairs: std::sync::atomic::AtomicUsize,
}

impl PythonCallCounts {
    fn record_energy(&self) {
        self.total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn record_gradient(&self) {
        self.total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn record_other(&self) {
        self.total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// One evaluation that returned energy and gradient together.
    ///
    /// This is not `total` minus the charges. A missed increment leaves
    /// the reconciliation short.
    fn record_split_pair(&self) {
        self.split_pairs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn load(counter: &std::sync::atomic::AtomicUsize) -> usize {
        counter.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Combined Python energy plus gradient, for the cluster-search driver.
struct CallableDiffObjective {
    fn_: Py<PyAny>,
    grad_fn: Py<PyAny>,
    bounds: Bounds<f64>,
    gradient_scale: f64,
    errors: std::sync::Arc<CallbackErrors>,
    calls: std::sync::Arc<PythonCallCounts>,
}

impl Objective<f64> for CallableDiffObjective {
    fn dim(&self) -> usize {
        self.bounds.dims
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        if self.errors.aborted() {
            return f64::INFINITY;
        }
        self.calls.record_energy();
        Python::attach(|py| {
            let py_arr = py_view1(py, x);
            match self.fn_.call1(py, (py_arr,)) {
                Ok(r) => self.errors.float(py, &r),
                Err(err) => {
                    self.errors.record(py, err);
                    f64::INFINITY
                }
            }
        })
    }
}

impl eindir_core::gradient::Gradient<f64> for CallableDiffObjective {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let dim = Objective::dim(self);
        if self.errors.aborted() {
            return Array1::zeros(dim);
        }
        self.calls.record_gradient();
        Python::attach(|py| {
            let py_arr = py_view1(py, x);
            match self.grad_fn.call1(py, (py_arr,)) {
                Ok(r) => match as_float_vector(py, &r) {
                    Some(values) if values.len() == dim => Array1::from_iter(
                        values.into_iter().map(|value| self.gradient_scale * value),
                    ),
                    _ => {
                        self.errors
                            .abort(pyo3::exceptions::PyTypeError::new_err(format!(
                                "grad_fn must return {dim} numbers"
                            )));
                        Array1::zeros(dim)
                    }
                },
                Err(err) => {
                    self.errors.record(py, err);
                    Array1::zeros(dim)
                }
            }
        })
    }

    fn dim(&self) -> usize {
        self.bounds.dims
    }
}

impl eindir_core::gradient::DifferentiableObjective<f64> for CallableDiffObjective {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let energy = self.eval(x);
        let gradient = eindir_core::Gradient::grad(self, x);
        self.calls.record_split_pair();
        (energy, gradient)
    }
}

/// `callbacks + internal + probe_unbacked == spent + split extras`.
///
/// Each term is counted on its own. `internal` is the lattice, reoccupy,
/// quench and settle charges. `probe_unbacked` is the probe charges that
/// had no callback. `extras` is the number of `value_and_gradient` entries.
/// A residual would make this hold by arithmetic; these counters do not.
fn set_charge_fields(
    _py: Python<'_>,
    ledger_split: &pyo3::Bound<'_, PyDict>,
    ledger: &crate::methods::cluster_hopping::Ledger,
    calls: &PythonCallCounts,
    probe_unbacked: usize,
) -> PyResult<()> {
    let charges = ledger.charges();
    ledger_split.set_item("spent", ledger.spent())?;
    ledger_split.set_item("screen", charges.screen)?;
    ledger_split.set_item("full", charges.full)?;
    ledger_split.set_item("check", charges.check)?;
    ledger_split.set_item("closure", charges.closure)?;
    ledger_split.set_item("quench", charges.quench)?;
    ledger_split.set_item("settle", charges.settle)?;
    ledger_split.set_item("lattice", charges.lattice)?;
    ledger_split.set_item("reoccupy", charges.reoccupy)?;
    ledger_split.set_item("probe", charges.probe)?;
    ledger_split.set_item("probe_unbacked", probe_unbacked)?;
    ledger_split.set_item("callbacks", PythonCallCounts::load(&calls.total))?;
    ledger_split.set_item("split_extras", PythonCallCounts::load(&calls.split_pairs))?;
    Ok(())
}

fn reconcile_python_charges(
    calls: &PythonCallCounts,
    ledger: &crate::methods::cluster_hopping::Ledger,
    probe_unbacked: usize,
) -> PyResult<()> {
    use crate::methods::cluster_hopping::ChargeSplit;
    let callbacks = PythonCallCounts::load(&calls.total);
    let extras = PythonCallCounts::load(&calls.split_pairs);
    let charges: ChargeSplit = ledger.charges();
    let internal = charges.internal().saturating_add(probe_unbacked);
    assert_eq!(
        callbacks.saturating_add(internal),
        ledger.spent().saturating_add(extras),
        "callbacks {callbacks} + internal {internal} != spent {} + extras {extras}; split {:?}",
        ledger.spent(),
        charges
    );
    ledger.assert_named_charges().map_err(search_failure)?;
    Ok(())
}

/// `NoFiniteStart` is a value the search cannot use. `UnnamedCharge` is a
/// broken ledger, the same class of failure at the search return and here.
fn search_failure(err: crate::methods::cluster_hopping::SearchError) -> PyErr {
    use crate::methods::cluster_hopping::SearchError;
    match err {
        _ => crate::python::errors::search_error(&err),
    }
}

fn cluster_gradient_scale(
    py: Python<'_>,
    obj_fn: &Py<PyAny>,
    grad_fn: &Py<PyAny>,
    cfg: &crate::methods::cluster_hopping::Config,
    seed: u64,
    at: Option<ArrayView1<'_, f64>>,
    errors: &CallbackErrors,
    calls: &PythonCallCounts,
) -> PyResult<f64> {
    use crate::methods::cluster_hopping::random_cluster_in_radius;

    // The probe follows the run's callback rules: an ordinary exception or a
    // value that cannot orient the gradient leaves the callback taken as a
    // gradient, counted in the run's warning; KeyboardInterrupt, SystemExit
    // and a return that is not a number end the call.
    let call = |f: &Py<PyAny>, x: Vec<f64>| -> PyResult<Option<Py<PyAny>>> {
        calls.record_other();
        match f.call1(py, (PyArray1::from_vec(py, x),)) {
            Ok(value) => Ok(Some(value)),
            Err(err) if err.is_instance_of::<pyo3::exceptions::PyException>(py) => {
                errors.record(py, err);
                Ok(None)
            }
            Err(err) => Err(err),
        }
    };
    let as_energy = |value: Py<PyAny>| -> PyResult<f64> {
        value.extract::<f64>(py).map_err(|_| {
            let kind = value
                .bind(py)
                .get_type()
                .name()
                .map(|n| n.to_string())
                .unwrap_or_else(|_| "unknown".to_owned());
            pyo3::exceptions::PyTypeError::new_err(format!(
                "obj_fn must return a float, got {kind}"
            ))
        })
    };

    // A rigid-body state is not a point set, so it is probed where the caller
    // starts rather than at a random compact cluster.
    let probe = match at {
        Some(at) => at.to_owned(),
        None => {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0x6a09_e667_f3bc_c909);
            random_cluster_in_radius(
                cfg.n_points,
                cfg.start_radius(),
                cfg.min_separation,
                &mut rng,
            )
        }
    };
    if at.is_none() && probe.len() != 3 * cfg.n_points {
        return Err(crate::python::errors::invalid_argument(
            "could not construct a gradient-orientation probe",
        ));
    }

    let Some(gradient_result) = call(grad_fn, probe.to_vec())? else {
        return Ok(1.0);
    };
    let gradient = match as_float_vector(py, &gradient_result) {
        Some(values) if values.len() == probe.len() => values,
        _ => {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "grad_fn must return {} numbers",
                probe.len()
            )));
        }
    };
    if gradient.iter().any(|value| !value.is_finite()) {
        return Ok(1.0);
    }
    let Some((index, component)) = gradient
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
    else {
        return Ok(1.0);
    };
    if component.abs() <= f64::EPSILON.sqrt() {
        return Ok(1.0);
    }

    let step = f64::EPSILON.cbrt() * (1.0 + probe[index].abs());
    let mut plus = probe.to_vec();
    let mut minus = probe.to_vec();
    plus[index] += step;
    minus[index] -= step;
    let Some(plus_value) = call(obj_fn, plus.to_vec())? else {
        return Ok(1.0);
    };
    let plus_value = as_energy(plus_value)?;
    let Some(minus_value) = call(obj_fn, minus.to_vec())? else {
        return Ok(1.0);
    };
    let minus_value = as_energy(minus_value)?;
    if !plus_value.is_finite() || !minus_value.is_finite() {
        return Ok(1.0);
    }
    let numerical = (plus_value - minus_value) / (2.0 * step);
    let noise_floor = f64::EPSILON.sqrt() * (1.0 + component.abs());
    if !numerical.is_finite() || numerical.abs() <= noise_floor {
        return Ok(1.0);
    }
    Ok(if component * numerical < 0.0 {
        -1.0
    } else {
        1.0
    })
}

fn cluster_bounds(n: usize, dim: usize, length_scale: f64) -> Bounds<f64> {
    let extent = 4.0 * 2.0_f64.powf(1.0 / 6.0) * (n as f64).cbrt() * length_scale;
    Bounds::new(
        Array1::from_elem(dim, -extent),
        Array1::from_elem(dim, extent),
        0.0,
    )
}

/// Residual archive search on the measured recommended preset.
///
/// Uses the same warm-started relax and charged gradient as
/// [`crate::methods::cluster_search::search`]. `archive_search` clones the
/// config and turns `return_screen` on there; the preset itself is unchanged.
#[cfg(feature = "graphkey")]
fn cluster_archive_search<O: eindir_core::gradient::DifferentiableObjective<f64>>(
    py: Python<'_>,
    obj: &O,
    cfg: &crate::methods::cluster_hopping::Config,
    ledger: &mut crate::methods::cluster_hopping::Ledger,
    calls: &PythonCallCounts,
    seed: u64,
    probe_unbacked: usize,
) -> PyResult<Py<PyDict>> {
    use crate::methods::archive_search::{Archive, archive_search};
    use crate::methods::cluster_hopping::search_start;
    use crate::methods::cluster_search::{RelaxStats, warm_relax};
    use eindir_core::gradient::Gradient;
    use rand::SeedableRng;

    let (out, stats) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut stats = RelaxStats::default();
        let mut relax = warm_relax(obj, cfg, &mut stats, seed);
        let mut grad = |led: &mut crate::methods::cluster_hopping::Ledger,
                        x: ArrayView1<f64>|
         -> Option<Array1<f64>> {
            if !led.with_charge_name(
                crate::methods::cluster_hopping::ChargeName::Closure,
                |led| led.charge(),
            ) {
                return None;
            }
            Some(Gradient::grad(obj, x))
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let start = search_start(cfg, &mut rng);
        let mut archive = Archive::new();
        let searched = archive_search(
            cfg,
            start.view(),
            ledger,
            &mut relax,
            Some(&mut grad),
            &mut archive,
            &mut rng,
        );
        drop(relax);
        searched.map(|outcome| (outcome, stats))
    }))
    .map_err(search_panic_error)?
    .map_err(search_failure)?;
    let dim = 3 * cfg.n_points;
    let best = out
        .best_state
        .map(|a| a.to_vec())
        .unwrap_or_else(|| vec![0.0; dim]);
    let dict = PyDict::new(py);
    let charged = ledger.spent();
    dict.set_item("best", PyArray1::from_vec(py, best))?;
    dict.set_item("best_energy", out.best)?;
    dict.set_item("hops", out.full)?;
    dict.set_item("charged", charged)?;
    dict.set_item("screens", out.screens)?;
    dict.set_item("same_floor", out.same_floor)?;
    dict.set_item("artn", out.artn)?;
    dict.set_item("best_at", out.best_at)?;
    dict.set_item("floors", out.floors)?;
    dict.set_item("returned", out.returned)?;
    dict.set_item("events", out.events)?;
    dict.set_item("nve_unavailable", out.nve_unavailable)?;
    dict.set_item("branch_on_stall", cfg.branch_on_stall)?;
    let ledger_split = PyDict::new(py);
    set_charge_fields(py, &ledger_split, ledger, calls, probe_unbacked)?;
    ledger_split.set_item("quenches", stats.total())?;
    ledger_split.set_item("converged", stats.converged)?;
    ledger_split.set_item("capped", stats.capped)?;
    ledger_split.set_item("screened_out", out.screens)?;
    ledger_split.set_item("returned", out.returned)?;
    ledger_split.set_item("branch_draws", out.branch_draws)?;
    ledger_split.set_item("branch_spent", out.branch_spent)?;
    ledger_split.set_item("overlap_rejected", stats.overlap_rejected)?;
    ledger_split.set_item("basins", out.floors)?;
    dict.set_item("ledger", ledger_split)?;
    Ok(dict.into())
}

#[cfg(not(feature = "graphkey"))]
fn cluster_archive_search<O: eindir_core::gradient::DifferentiableObjective<f64>>(
    _py: Python<'_>,
    _obj: &O,
    _cfg: &crate::methods::cluster_hopping::Config,
    _ledger: &mut crate::methods::cluster_hopping::Ledger,
    _calls: &PythonCallCounts,
    _seed: u64,
    _probe_unbacked: usize,
) -> PyResult<Py<PyDict>> {
    Err(crate::python::errors::feature_unavailable(
        "ras=True requires building with the graphkey feature",
    ))
}

struct InterleavedChart<'a, O> {
    inner: &'a O,
    n_molecules: usize,
    bounds: Bounds<f64>,
}

impl<O> InterleavedChart<'_, O> {
    fn to_user(&self, block: ArrayView1<f64>) -> Array1<f64> {
        let slice = block.as_slice().unwrap_or(&[]);
        Array1::from_vec(crate::potentials::interleaved_gmin_from_block(slice))
    }

    fn to_block_gradient(&self, user: ArrayView1<f64>) -> Array1<f64> {
        let n = self.n_molecules;
        let mut block = Array1::zeros(6 * n);
        if user.len() != 6 * n {
            return block;
        }
        for molecule in 0..n {
            for k in 0..3 {
                block[3 * molecule + k] = user[6 * molecule + k];
                block[3 * n + 3 * molecule + k] = user[6 * molecule + 3 + k];
            }
        }
        block
    }
}

impl<O: Objective<f64>> Objective<f64> for InterleavedChart<'_, O> {
    fn dim(&self) -> usize {
        6 * self.n_molecules
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.inner.eval(self.to_user(x).view())
    }
}

impl<O: eindir_core::gradient::Gradient<f64>> eindir_core::gradient::Gradient<f64>
    for InterleavedChart<'_, O>
{
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let user = self.inner.grad(self.to_user(x).view());
        self.to_block_gradient(user.view())
    }

    fn dim(&self) -> usize {
        6 * self.n_molecules
    }
}

impl<O: eindir_core::gradient::DifferentiableObjective<f64>>
    eindir_core::gradient::DifferentiableObjective<f64> for InterleavedChart<'_, O>
{
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let user = self.to_user(x);
        let (energy, gradient) = eindir_core::gradient::DifferentiableObjective::value_and_gradient(
            self.inner,
            user.view(),
        );
        (energy, self.to_block_gradient(gradient.view()))
    }
}

pub(crate) fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "internal panic in native cluster kernel".to_owned()
    }
}

/// A panic whose text is a caller mistake, not a broken invariant.
///
/// The search still `assert`s a few contracts (a symmetry projection on a
/// frozen set, two rungs with delayed acceptance, shape keying without
/// that build). Those stay `ValueError`. Anything else is an internal
/// failure and must not be reported as bad input.
fn panic_is_bad_input(msg: &str) -> bool {
    crate::panic_class::panic_is_bad_input(msg)
}

fn reported_panic(msg: String) -> PyErr {
    if panic_is_bad_input(&msg) {
        crate::python::errors::invalid_argument(msg)
    } else {
        PyRuntimeError::new_err(msg)
    }
}

fn search_panic_error(payload: Box<dyn std::any::Any + Send>) -> PyErr {
    reported_panic(panic_payload_message(payload))
}

fn scaled_cluster_preset(
    n: usize,
    recommended: bool,
    derived: bool,
    communicating: bool,
    ras: bool,
    has_custom_scales: bool,
    scale: f64,
    escale: f64,
) -> crate::methods::cluster_hopping::Config {
    use crate::methods::cluster_hopping::{Config, ContinuousSymmetry, OrbitCore};
    use crate::methods::minima_hopping::SharedVisitPolicy;
    use crate::methods::two_phase::TwoPhase;

    if !has_custom_scales {
        if ras {
            Config::recommended(n)
        } else if communicating {
            Config::communicating(n)
        } else if derived {
            Config::derived(n)
        } else if recommended {
            Config::recommended(n)
        } else {
            Config::for_cluster(n)
        }
    } else if ras {
        Config::recommended_with_scales(n, scale, escale)
    } else if communicating {
        let mut cfg = Config::for_cluster_with_scales(n, scale, escale);
        cfg.allocate_moves = true;
        cfg.return_screen = true;
        cfg.orbit_complete_on_new = true;
        cfg.orbit_core = OrbitCore::Fraction;
        cfg.shared_deposits = 0;
        cfg.shared_visit_policy = SharedVisitPolicy::Recognition;
        if n < 98 {
            cfg.surfaces = vec![TwoPhase::relative(0.7, escale / scale.powi(4))];
        }
        cfg.continuous_symmetry = ContinuousSymmetry::Measure { interval: 10 };
        cfg
    } else if derived {
        let mut cfg = Config::recommended_with_scales(n, scale, escale);
        cfg.budget_window = true;
        cfg.bayes_screen = true;
        cfg.bayes_threshold =
            crate::screen::cost_asymmetric_threshold(cfg.screen_steps, cfg.relax_steps);
        cfg
    } else if recommended {
        Config::recommended_with_scales(n, scale, escale)
    } else {
        Config::for_cluster_with_scales(n, scale, escale)
    }
}

fn scaled_water_geometry(scale: f64) -> PyResult<crate::rigid_body::RigidBodyGeometry> {
    let base = crate::potentials::gmin_water_geometry();
    if scale == 1.0 {
        return Ok(base);
    }
    let sites = base
        .sites()
        .iter()
        .map(|s| [s[0] * scale, s[1] * scale, s[2] * scale])
        .collect();
    crate::rigid_body::RigidBodyGeometry::new_bonded(
        sites,
        base.species().to_vec(),
        base.bonds().to_vec(),
    )
    .map_err(crate::python::errors::invalid_argument)
}

fn rigid_probe(
    cfg: &crate::methods::cluster_hopping::Config,
    seed: u64,
    interleaved: bool,
) -> Vec<f64> {
    use crate::methods::cluster_hopping::random_cluster_in_radius;
    use rand::SeedableRng;

    let n = cfg.n_points;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0x6a09_e667_f3bc_c909);
    let centres = random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, &mut rng);
    let mut block = vec![0.0; 6 * n];
    if centres.len() == 3 * n {
        if let Some(slice) = centres.as_slice() {
            block[..3 * n].copy_from_slice(slice);
        }
    } else {
        for i in 0..n {
            let angle = i as f64 * 2.399963229728653;
            let radius = cfg.container.max(1.0) * ((i as f64 + 0.5) / n as f64).cbrt();
            block[3 * i] = radius * angle.cos();
            block[3 * i + 1] = radius * angle.sin();
        }
    }
    for i in 0..n {
        block[3 * n + 3 * i] = 0.25;
        block[3 * n + 3 * i + 1] = -0.15;
    }
    if interleaved {
        crate::potentials::interleaved_gmin_from_block(&block)
    } else {
        block
    }
}

/// Runs the measured cluster-search layer on a Python callback pair or native
/// cluster potential.
///
/// Without `config`, `groups`, or `water_sites`, preset selection follows
/// `ras=True` (residual archive search on the recommended preset), else
/// `communicating=True` (`Config.communicating(n)`, overriding `derived` and
/// `recommended`), else `derived=True` (`Config.derived(n)`, overriding
/// `recommended`), else `Config.recommended(n)` when `recommended=True` or
/// `Config.for_cluster(n)` when `recommended=False`. When `grad_fn` is a Python
/// callable and `budget >= 4`, a 3-evaluation central-difference probe orients
/// gradients versus force-valued callbacks (`-grad E`). Every objective or
/// gradient evaluation is charged to a `Ledger` of `budget` units.
/// `nve_unavailable` is set when a constant-energy escape was requested and the
/// `rgsaddle` feature is off (`python` enables it).
///
/// Scaling (`length_scale` and `energy_scale`):
///   Both are optional positive finite floats that default to `1.0` when unset
///   (`scale = length_scale or 1.0`, `escale = energy_scale or 1.0`). When
///   `config`, `groups`, and `water_sites` are all unset and either scale is
///   supplied:
///   - `ras=True` or `recommended=True` builds
///     `Config.recommended_with_scales(n, scale, escale)`.
///   - `derived=True` starts from
///     `Config.recommended_with_scales(n, scale, escale)` and sets
///     `budget_window=True`, `bayes_screen=True`, and the cost-asymmetric
///     screen threshold.
///   - `communicating=True` starts from
///     `Config.for_cluster_with_scales(n, scale, escale)` and sets
///     `allocate_moves=True`, `return_screen=True`,
///     `orbit_complete_on_new=True`, `orbit_core="fraction"`,
///     `shared_deposits=0`, `shared_visit_policy="recognition"`,
///     `surfaces=[TwoPhase.relative(0.7, escale / scale**4)]` for `n < 98`,
///     and `continuous_symmetry=("measure", 10)`.
///   - `recommended=False` (with `derived=False`, `communicating=False`,
///     `ras=False`) builds `Config.for_cluster_with_scales(n, scale, escale)`.
///   Stock `species` and `rigid` runs preserve those scales rather than
///   discarding them: `rigid=True` calls `with_rigid_bodies` with the stock
///   GMIN water-site offsets multiplied by `scale`, and `species` calls
///   `with_species(species, sigmas)` on the scaled preset. Non-rigid callable
///   box bounds also scale with `cfg.length_scale` (rigid callable bounds use
///   `4 * max(cfg.container, 1.0)`). `groups` rejects `length_scale` and passes
///   `energy_scale` (default `1.0`) to `Config.recommended_molecular` or
///   `Config.for_molecular`. Both `water_sites` and `config` reject
///   `length_scale` and `energy_scale`.
///
/// Args:
///   obj_fn: Python callable `f(numpy.ndarray) -> float`, or a native cluster
///     potential (`PairPotential`, `BinaryLennardJones`, `SuttonChen`,
///     `Gupta`, `Tip4pCluster`, or `GminTip4p`).
///   grad_fn: Python gradient or force callable
///     `g(numpy.ndarray) -> numpy.ndarray`, or `None` when `obj_fn` is a
///     native cluster potential.
///   n: number of points (`>= 2`). A Cartesian state is `3n`; `rigid=True`,
///     `water_sites`, or a rigid `config` uses `n` bodies and a `6n` state.
///   budget: charged objective and gradient evaluations (`>= 1`).
///   seed: RNG seed.
///   recommended: measured stack when true, Wales-Doye baseline when false.
///   derived: cost-asymmetric Bayes screen and budget-window temperature
///     on top of the measured flags. Overrides `recommended` when true.
///   communicating: orbit plus recognition. Overrides `recommended` and
///     `derived` when true. Not `Config.recommended`.
///   ras: residual archive search on the recommended preset (or an explicit
///     Cartesian single-species `config`). Keyword-only; default false.
///     Does not change `Config.recommended`.
///   branch_on_stall: run fresh-start branches after the main walk stalls.
///   start: optional flat start. Cartesian length is `3n`. A rigid or water
///     start is `6n`, block Rodrigues unless `layout` is `interleaved`.
///   length_scale: optional positive finite physical length scale (default
///     `1.0` when `energy_scale` is set). Scaled into the cluster preset and
///     preserved on stock `species` and `rigid` runs. Excluded by
///     `water_sites`, `groups`, and `config`.
///   energy_scale: optional positive finite physical energy scale (default
///     `1.0` when `length_scale` or `groups` is set). Scaled into cluster and
///     molecular (`groups`) presets, including stock `species` and `rigid`
///     runs. Excluded by `water_sites` and `config`.
///   species: optional label per point (`len == n`). Two or more labels add a
///     swap move. A wide diameter ratio also tries one downhill unlike-pair
///     exchange beside the escape.
///   sigmas: optional Lennard-Jones diameter per point, same length as
///     `species`. Large diameters are swapped out of the inner shell.
///   rigid: when true, `n` is the number of rigid bodies and the hop state
///     is centres followed by Rodrigues rotations. More than ten bodies
///     hold the acceptance factor at 4 and scale the orientation amplitude
///     toward an acceptance ratio of one half. Ten or fewer do not. The
///     quench is the same L-BFGS descent, and a rigid record accepts the
///     root-mean-square force. The chain keeps the eight lowest distinct
///     minima of its quenched start, accepted quenches and lowest
///     recorded minimum. Each stall follows 1000 hops with no new
///     lowest minimum. At each stall the walker moves to the lowest kept
///     minimum that is neither its own nor one of the last four stall
///     destinations. When no kept minimum qualifies, the walker stays
///     put. Nothing is drawn, the target is not read, and the lowest
///     minimum is kept.
///   layout: `block` (centres, then rotations) or `interleaved` (GMIN
///     centre and angle-axis per body). Both carry the same rotation
///     vectors, in the sense GMIN's `NTIP` reads them.
///   target: stop once a recorded energy is at or below this value.
///   water_sites: optional flat 9-vector of the O, H, H positions of one
///     rigid water in its body frame, in angstrom, about the point its
///     rotation turns about. When set, `n` counts molecules and the state is
///     `6n`: `n` centres, then `n` exponential-map rotation vectors that turn
///     the body frame actively (Rodrigues). The presets become
///     `Config.communicating_tip4p(n)`, `Config.recommended_tip4p(n)`, or
///     `Config.for_tip4p(n)` when both are false, with these sites as the
///     rigid geometry. Needs `start`. Excludes `ras`, `derived`,
///     `length_scale`, `energy_scale`, `rigid`, `species`, `sigmas`, and a
///     non-block layout.
///   bonds: optional pairs of site indices for that custom body. Unset
///     bonds are the two O-H contacts, `[[0, 1], [0, 2]]`. A list with no
///     site joined to two others is refused. Needs `water_sites`.
///   groups: optional atom indices of each rigid group of a molecular
///     search. The presets become `Config.recommended_molecular` or, with
///     `recommended=False`, `Config.for_molecular`, at `energy_scale`
///     (default `1.0`). Needs `species` and `start`. Excludes `ras`,
///     `derived`, `communicating`, `length_scale`, `rigid`, `sigmas`,
///     `water_sites`, `bonds`, and a non-block layout.
///   local_step: `lbfgs`, `tric` or `auto`, `Config.local_step` of a
///     `groups` search (`lbfgs` is also accepted without `groups`). Unset
///     keeps the preset's: `auto` for `recommended=True`, L-BFGS otherwise.
///     The result's `local_step` is the quench in force at the end, and
///     `quench_seconds` the measured seconds per potential call and per TRIC
///     step under `auto`.
///   ring_moves: `Config.ring_moves` of a `groups` search, ring crankshafts
///     beside the torsion move. Unset keeps the preset's: on for
///     `recommended=True`, off otherwise.
///   hold_stereocentres: `Config.hold_stereocentres` of a `groups` search,
///     a quench step that inverts a stereocentre is refused. Unset keeps
///     the preset's: on for `recommended=True`, off otherwise.
///   measured_energy_scale: `Config.measured_energy_scale` of a `groups`
///     search, the temperature and deposit height are read from the opening
///     hops. Unset keeps the preset's: on for `recommended=True`, off
///     otherwise.
///   config: explicit `Config` instance (`config.n_points == n`). Mutually
///     exclusive with preset-modifier arguments (`derived`, `communicating`,
///     `length_scale`, `energy_scale`, `species`, `sigmas`, `rigid`,
///     `water_sites`, `bonds`, `groups`, `local_step`, `ring_moves`,
///     `hold_stereocentres`, `measured_energy_scale`). Molecular configs
///     require `start`; `ras=True` requires a Cartesian single-species config.
///   polish_on_improve: `Config::polish_on_improve`. When a hop improves
///     the incumbent, polish that point at the component gradient
///     tolerance and charge every evaluation. Unset keeps the preset's,
///     which is off. A `config` keeps its own flag when this is unset.
///
/// Returns:
///   When `ras=False` (default), a dict with the basin-hopping record
///   (`best`, `best_energy`, `final`, `final_energy`, `spent`, `hops`,
///   `accepted`, `basins`, `screened_out`, `restarts`, `visit_counts`,
///   `escape_scale`, `escape_threshold`, `merge_radius`, `mean_step`,
///   `arms`, `improvements`, `stop`, `quenched`, `energy_trace`,
///   `nve_unavailable`, `branch_on_stall`, `ledger`, `local_step`,
///   `quench_seconds`, `converged`, `capped`, `screens`,
///   `screen_charged`, `full_charged`, `check_charged`,
///   `overlap_rejected`, `refused`, `screen_steps_taken`,
///   `search_seconds`, `polish_seconds`, `polish_calls`) and, on a rigid
///   search, `rigid_path`. `rigid_path` holds `shell`, `archive`,
///   `recorded`, `withhold_nonfinite`, `withhold_insane`,
///   `withhold_overlap`, and `withhold_gradient`.
///
///   When `ras=True`, a dict with `best`, `best_energy`, `hops`,
///   `charged`, `screens`, `same_floor`, `artn`, `best_at`, `floors`,
///   `returned`, `events`, `nve_unavailable`, `branch_on_stall`, and
///   `ledger`.
///
/// A callback raising `BaseException` that is not an `Exception`, such as
/// `KeyboardInterrupt`, stops the search at once. The best state found is
/// kept, and the exception is raised from this call.
/// An opening quench that is never finite raises `ValueError`, including
/// when `ras=True`.
#[pyfunction]
#[pyo3(signature = (
    obj_fn,
    grad_fn,
    n,
    budget,
    seed = 0,
    recommended = true,
    derived = false,
    communicating = false,
    *,
    ras = false,
    branch_on_stall = false,
    start = None,
    length_scale = None,
    energy_scale = None,
    species = None,
    sigmas = None,
    rigid = false,
    layout = "block",
    target = None,
    water_sites = None,
    bonds = None,
    groups = None,
    local_step = None,
    ring_moves = None,
    hold_stereocentres = None,
    measured_energy_scale = None,
    config = None,
    polish_on_improve = None,
))]
fn cluster_search(
    py: Python<'_>,
    obj_fn: Py<PyAny>,
    grad_fn: Option<Py<PyAny>>,
    n: usize,
    budget: usize,
    seed: u64,
    recommended: bool,
    derived: bool,
    communicating: bool,
    ras: bool,
    branch_on_stall: bool,
    start: Option<PyReadonlyArray1<'_, f64>>,
    length_scale: Option<f64>,
    energy_scale: Option<f64>,
    species: Option<Vec<u32>>,
    sigmas: Option<Vec<f64>>,
    rigid: bool,
    layout: &str,
    target: Option<f64>,
    water_sites: Option<PyReadonlyArray1<'_, f64>>,
    bonds: Option<Vec<Vec<usize>>>,
    groups: Option<Vec<Vec<usize>>>,
    local_step: Option<&str>,
    ring_moves: Option<bool>,
    hold_stereocentres: Option<bool>,
    measured_energy_scale: Option<bool>,
    config: Option<PyRef<'_, PyClusterConfig>>,
    polish_on_improve: Option<bool>,
) -> PyResult<Py<PyDict>> {
    use crate::methods::cluster_hopping::Config;
    use crate::methods::tric_opt::LocalStep;

    if let Some(ref user_cfg) = config {
        if n < 2 {
            return Err(crate::python::errors::invalid_argument(
                "n must be at least 2",
            ));
        }
        if budget < 1 {
            return Err(crate::python::errors::invalid_argument(
                "budget must be positive",
            ));
        }
        if user_cfg.inner.n_points != n {
            return Err(crate::python::errors::invalid_argument(format!(
                "config.n_points = {} must match n = {n}",
                user_cfg.inner.n_points
            )));
        }
        if derived
            || communicating
            || length_scale.is_some()
            || energy_scale.is_some()
            || species.is_some()
            || sigmas.is_some()
            || rigid
            || water_sites.is_some()
            || bonds.is_some()
            || groups.is_some()
            || local_step.is_some()
            || ring_moves.is_some()
            || hold_stereocentres.is_some()
            || measured_energy_scale.is_some()
        {
            return Err(crate::python::errors::invalid_argument(
                "config excludes preset-modifier arguments (derived, communicating, length_scale, \
                 energy_scale, species, sigmas, rigid, water_sites, bonds, groups, local_step, \
                 ring_moves, hold_stereocentres, measured_energy_scale); mutate config directly",
            ));
        }
        if layout != "block" && layout != "interleaved" {
            return Err(crate::python::errors::invalid_argument(
                "layout must be block or interleaved",
            ));
        }
        let cfg_rigid = user_cfg.inner.rigid_body_geometry.is_some()
            || user_cfg.inner.move_library.is_rigid_body();
        if !cfg_rigid && layout != "block" {
            return Err(crate::python::errors::invalid_argument(
                "interleaved layout is the rigid-body chart",
            ));
        }
        if ras
            && (cfg_rigid
                || user_cfg.inner.species.is_some()
                || user_cfg.inner.move_library.is_molecular())
        {
            return Err(crate::python::errors::invalid_argument(
                "ras is the cartesian archive search",
            ));
        }
    }

    let local_step = match local_step {
        None => None,
        Some("lbfgs") => Some(LocalStep::Lbfgs),
        Some(name @ ("tric" | "auto")) if groups.is_none() => {
            return Err(crate::python::errors::invalid_argument(format!(
                "local_step={name:?} needs groups"
            )));
        }
        Some("tric") => Some(LocalStep::Tric),
        Some("auto") => Some(LocalStep::Auto),
        Some(other) => {
            return Err(crate::python::errors::invalid_argument(format!(
                "local_step must be \"lbfgs\", \"tric\" or \"auto\", got {other:?}"
            )));
        }
    };

    if ring_moves.is_some() && groups.is_none() {
        return Err(crate::python::errors::invalid_argument(
            "ring_moves needs groups",
        ));
    }
    if hold_stereocentres.is_some() && groups.is_none() {
        return Err(crate::python::errors::invalid_argument(
            "hold_stereocentres needs groups",
        ));
    }
    if measured_energy_scale.is_some() && groups.is_none() {
        return Err(crate::python::errors::invalid_argument(
            "measured_energy_scale needs groups",
        ));
    }
    if let Some(groups) = groups.as_ref() {
        if groups.is_empty() || groups.iter().any(|group| group.is_empty()) {
            return Err(crate::python::errors::invalid_argument(
                "groups must name at least one atom",
            ));
        }
        if ras || derived || communicating || length_scale.is_some() {
            return Err(crate::python::errors::invalid_argument(
                "groups excludes ras, derived, communicating and length_scale",
            ));
        }
        if rigid
            || sigmas.is_some()
            || water_sites.is_some()
            || bonds.is_some()
            || layout != "block"
        {
            return Err(crate::python::errors::invalid_argument(
                "groups excludes rigid, sigmas, water_sites, bonds and a non-block layout",
            ));
        }
        if species.as_ref().is_none_or(|labels| labels.len() != n) {
            return Err(crate::python::errors::invalid_argument(
                "groups needs one species label per atom",
            ));
        }
        if start.is_none() {
            return Err(crate::python::errors::invalid_argument(
                "groups needs a start",
            ));
        }
        if groups.iter().flatten().any(|&atom| atom >= n) {
            return Err(crate::python::errors::invalid_argument(
                "a group names an atom past n",
            ));
        }
    }
    if n < 2 {
        return Err(crate::python::errors::invalid_argument(
            "n must be at least 2",
        ));
    }
    if budget < 1 {
        return Err(crate::python::errors::invalid_argument(
            "budget must be positive",
        ));
    }
    if let Some(scale) = length_scale
        && (!scale.is_finite() || scale <= 0.0)
    {
        return Err(crate::python::errors::invalid_argument(
            "length_scale must be finite and positive",
        ));
    }
    if let Some(escale) = energy_scale
        && (!escale.is_finite() || escale <= 0.0)
    {
        return Err(crate::python::errors::invalid_argument(
            "energy_scale must be finite and positive",
        ));
    }
    if bonds.is_some() && water_sites.is_none() {
        return Err(crate::python::errors::invalid_argument(
            "bonds needs water_sites",
        ));
    }
    if rigid && species.is_some() {
        return Err(crate::python::errors::invalid_argument(
            "rigid bodies and species swaps are different charts",
        ));
    }
    if sigmas.is_some() && species.is_none() {
        return Err(crate::python::errors::invalid_argument(
            "sigmas require species",
        ));
    }
    if let Some(labels) = species.as_ref()
        && labels.len() != n
    {
        return Err(crate::python::errors::invalid_argument(format!(
            "species length {} must match n ({n})",
            labels.len()
        )));
    }
    if let Some(vals) = sigmas.as_ref() {
        if vals.len() != n {
            return Err(crate::python::errors::invalid_argument(format!(
                "sigmas length {} must match n ({n})",
                vals.len()
            )));
        }
        if vals.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(crate::python::errors::invalid_argument(
                "sigmas must be finite and positive",
            ));
        }
    }
    if layout != "block" && layout != "interleaved" {
        return Err(crate::python::errors::invalid_argument(
            "layout must be block or interleaved",
        ));
    }
    let user_rigid = config.as_ref().is_some_and(|c| {
        c.inner.rigid_body_geometry.is_some() || c.inner.move_library.is_rigid_body()
    });
    if !(rigid || user_rigid) && layout != "block" {
        return Err(crate::python::errors::invalid_argument(
            "interleaved layout is the rigid-body chart",
        ));
    }
    let has_species = config
        .as_ref()
        .map_or(species.is_some(), |cfg| cfg.inner.species.is_some());
    let molecular_config = config.as_ref().is_some_and(|cfg| {
        matches!(
            cfg.inner.move_library,
            crate::methods::cluster_hopping::MoveLibrary::Molecular { .. }
        )
    });
    if ras && (rigid || has_species || molecular_config) {
        return Err(crate::python::errors::invalid_argument(
            "ras is the cartesian archive search",
        ));
    }
    let water = match water_sites {
        None => None,
        Some(sites) => {
            let sl = sites.as_slice()?;
            if sl.len() != 9 {
                return Err(crate::python::errors::invalid_argument(format!(
                    "water_sites length {} must be 9 (O, H, H)",
                    sl.len()
                )));
            }
            if ras || derived || length_scale.is_some() || energy_scale.is_some() {
                return Err(crate::python::errors::invalid_argument(
                    "water_sites excludes ras, derived, length_scale and energy_scale",
                ));
            }
            if rigid || species.is_some() || sigmas.is_some() || layout != "block" {
                return Err(crate::python::errors::invalid_argument(
                    "water_sites excludes rigid, species, sigmas and a non-block layout",
                ));
            }
            if start.is_none() {
                return Err(crate::python::errors::invalid_argument(
                    "water_sites needs a start",
                ));
            }
            let sites = sl.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
            let declared = match bonds {
                None => vec![[0, 1], [0, 2]],
                Some(pairs) => pairs
                    .into_iter()
                    .map(|pair| {
                        if pair.len() != 2 {
                            return Err(crate::python::errors::invalid_argument(
                                "a bond is two site indices",
                            ));
                        }
                        Ok([pair[0], pair[1]])
                    })
                    .collect::<PyResult<Vec<[usize; 2]>>>()?,
            };
            Some(
                crate::rigid_body::RigidBodyGeometry::new_bonded(sites, vec![8, 1, 1], declared)
                    .map_err(crate::python::errors::invalid_argument)?,
            )
        }
    };
    let rigid_chart = water.is_some() || rigid || user_rigid;
    let interleaved = (rigid || user_rigid) && layout == "interleaved";
    let dim = state_length(n, if rigid_chart { 6 } else { 3 })?;
    reserve_working_set_for(n, dim)?;
    let start = match start {
        Some(start) => {
            let sl = start.as_slice()?;
            if sl.len() != dim {
                return Err(crate::python::errors::invalid_argument(format!(
                    "start length {} must be {} = {}",
                    sl.len(),
                    if rigid_chart { "6*n" } else { "3*n" },
                    dim
                )));
            }
            Some(Array1::from_vec(sl.to_vec()))
        }
        None => None,
    };
    let scale = length_scale.unwrap_or(1.0);
    let escale = energy_scale.unwrap_or(1.0);
    let has_custom_scales = length_scale.is_some() || energy_scale.is_some();
    let molecular = groups.is_some()
        || config
            .as_ref()
            .is_some_and(|c| c.inner.move_library.is_molecular());
    if molecular && config.is_some() && start.is_none() {
        return Err(crate::python::errors::invalid_argument(
            "molecular config needs a start",
        ));
    }
    let stock = (species.is_some() || rigid) && !molecular && config.is_none();
    let has_water = water.is_some();
    let from_config = config.is_some();
    let mut cfg = if let Some(user_cfg) = config {
        user_cfg.inner.clone()
    } else if let Some(groups) = groups {
        let labels = species.clone().unwrap_or_default();
        let mut cfg = if recommended {
            Config::recommended_molecular(labels, groups, escale)
        } else {
            Config::for_molecular(labels, groups, escale)
        };
        if let Some(step) = local_step {
            cfg.local_step = step;
        }
        if let Some(rings) = ring_moves {
            cfg.ring_moves = rings;
        }
        if let Some(hold) = hold_stereocentres {
            cfg.hold_stereocentres = hold;
        }
        if let Some(measured) = measured_energy_scale {
            cfg.measured_energy_scale = measured;
        }
        cfg
    } else if let Some(geometry) = water {
        let mut cfg = if communicating {
            Config::communicating_tip4p(n)
        } else if recommended {
            Config::recommended_tip4p(n)
        } else {
            Config::for_tip4p(n)
        };
        cfg.rigid_body_geometry = Some(geometry);
        cfg
    } else {
        scaled_cluster_preset(
            n,
            recommended,
            derived,
            communicating,
            ras,
            has_custom_scales,
            scale,
            escale,
        )
    };
    if !has_water && stock {
        if rigid {
            cfg = cfg.with_rigid_bodies(scaled_water_geometry(scale)?);
        }
        if let Some(labels) = species {
            cfg = cfg.with_species(labels, sigmas);
        }
    }
    // The keyword is the preset path's switch. A config already carries
    // the flag, and the default false leaves that choice in place.
    if !from_config || branch_on_stall {
        cfg.branch_on_stall = branch_on_stall;
    }
    if let Some(polish) = polish_on_improve {
        cfg.polish_on_improve = polish;
    }
    let errors: std::sync::Arc<CallbackErrors> = std::sync::Arc::default();
    let _caller_stop = crate::caller_stop::Bind::new(errors.abort_flag());
    let mut ledger =
        crate::methods::cluster_hopping::Ledger::with_stop(budget, errors.abort_flag());
    if let Some(limit) = target {
        if !limit.is_finite() {
            return Err(crate::python::errors::invalid_argument(
                "target must be finite",
            ));
        }
        ledger.stop_below(limit);
    }
    let potential_calls = std::sync::Arc::new(PythonCallCounts::default());
    let mut probe_unbacked = 0usize;
    let native_pot = if grad_fn.is_none() {
        let Some(pot) = potentials::NativePotential::extract_bound(obj_fn.bind(py))? else {
            return Err(PyTypeError::new_err(
                "grad_fn is required unless obj_fn is a native cluster potential",
            ));
        };
        let pot_rigid = pot.is_rigid_body();
        if pot_rigid != rigid_chart {
            let expected = if pot_rigid { "rigid-body" } else { "atomic" };
            let actual = if rigid_chart { "rigid-body" } else { "atomic" };
            let pot_unit = if pot_rigid { "bodies" } else { "atoms" };
            let actual_unit = if rigid_chart { "bodies" } else { "atoms" };
            return Err(crate::python::errors::invalid_argument(format!(
                "potential uses a {expected} chart ({} {pot_unit}), which does not match {actual} search ({n} {actual_unit})",
                pot.n_points()
            )));
        }
        if pot.n_points() != n {
            let unit = if pot_rigid { "bodies" } else { "atoms" };
            return Err(crate::python::errors::invalid_argument(format!(
                "potential expects {} {unit}, which does not match n = {n}",
                pot.n_points()
            )));
        }
        if Objective::dim(&pot) != dim {
            return Err(crate::python::errors::invalid_argument(format!(
                "potential dimension {} does not match state dimension {dim}",
                Objective::dim(&pot)
            )));
        }
        Some(pot)
    } else {
        None
    };
    let extent = cfg.container.max(1.0) * 4.0;
    let ((out, stats), phase) = if let Some(pot) = native_pot.as_ref() {
        if ras {
            let out = cluster_archive_search(
                py,
                pot,
                &cfg,
                &mut ledger,
                &potential_calls,
                seed,
                probe_unbacked,
            );
            return out;
        }
        py.detach(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let run = if interleaved {
                    let started = match start.as_ref() {
                        Some(start) => {
                            Array1::from_vec(crate::potentials::block_from_interleaved_gmin(
                                start.as_slice().unwrap_or(&[]),
                            ))
                        }
                        None => Array1::from_vec(rigid_probe(&cfg, seed.wrapping_add(1), false)),
                    };
                    crate::methods::cluster_search::search_from(
                        pot,
                        &cfg,
                        &mut ledger,
                        started.view(),
                        seed,
                    )
                } else if let Some(start) = start.as_ref() {
                    crate::methods::cluster_search::search_from(
                        pot,
                        &cfg,
                        &mut ledger,
                        start.view(),
                        seed,
                    )
                } else if rigid_chart {
                    let started = Array1::from_vec(rigid_probe(&cfg, seed.wrapping_add(1), false));
                    crate::methods::cluster_search::search_from(
                        pot,
                        &cfg,
                        &mut ledger,
                        started.view(),
                        seed,
                    )
                } else {
                    crate::methods::cluster_search::search(pot, &cfg, &mut ledger, seed)
                };
                run.map(|pair| (pair, crate::methods::cluster_search::last_search_phase()))
            }))
        })
        .map_err(search_panic_error)?
        .map_err(search_failure)?
    } else {
        let Some(grad_fn) = grad_fn else {
            return Err(crate::python::errors::invalid_argument(
                "grad_fn is required when no native potential is selected",
            ));
        };
        let gradient_scale = if budget >= 4 {
            let probe_owned = if rigid_chart || molecular {
                Some(match start.as_ref() {
                    Some(start) => start.clone(),
                    None => Array1::from_vec(rigid_probe(&cfg, seed, interleaved)),
                })
            } else {
                None
            };
            let scale = cluster_gradient_scale(
                py,
                &obj_fn,
                &grad_fn,
                &cfg,
                seed,
                probe_owned.as_ref().map(|probe| probe.view()),
                &errors,
                &potential_calls,
            )?;
            // Each callback the orientation probe made is one charge. An
            // early return does not charge the calls it skipped.
            let probe_callbacks = PythonCallCounts::load(&potential_calls.total);
            probe_unbacked = 0;
            for _ in 0..probe_callbacks {
                assert!(ledger.with_charge_name(
                    crate::methods::cluster_hopping::ChargeName::Probe,
                    |ledger| ledger.charge()
                ));
            }
            scale
        } else {
            1.0
        };
        let bounds = if rigid_chart {
            Bounds::new(
                Array1::from_elem(dim, -extent),
                Array1::from_elem(dim, extent),
                0.0,
            )
        } else {
            cluster_bounds(n, dim, cfg.length_scale)
        };
        let obj = CallableDiffObjective {
            fn_: obj_fn,
            grad_fn,
            bounds,
            gradient_scale,
            errors: std::sync::Arc::clone(&errors),
            calls: std::sync::Arc::clone(&potential_calls),
        };
        if ras {
            let out = cluster_archive_search(
                py,
                &obj,
                &cfg,
                &mut ledger,
                &potential_calls,
                seed,
                probe_unbacked,
            );
            // The charge identity is an assert. Finish a KeyboardInterrupt or
            // other ending callback error first, or that assert becomes the
            // exception the caller sees.
            errors.finish(py)?;
            reconcile_python_charges(&potential_calls, &ledger, probe_unbacked)?;
            return out;
        }
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if interleaved {
                let chart = InterleavedChart {
                    inner: &obj,
                    n_molecules: n,
                    bounds: Bounds::new(
                        Array1::from_elem(dim, -extent),
                        Array1::from_elem(dim, extent),
                        0.0,
                    ),
                };
                let started = match start.as_ref() {
                    Some(start) => {
                        Array1::from_vec(crate::potentials::block_from_interleaved_gmin(
                            start.as_slice().unwrap_or(&[]),
                        ))
                    }
                    None => Array1::from_vec(rigid_probe(&cfg, seed.wrapping_add(1), false)),
                };
                crate::methods::cluster_search::search_from(
                    &chart,
                    &cfg,
                    &mut ledger,
                    started.view(),
                    seed,
                )
            } else if let Some(start) = start {
                crate::methods::cluster_search::search_from(
                    &obj,
                    &cfg,
                    &mut ledger,
                    start.view(),
                    seed,
                )
            } else if rigid_chart {
                let started = Array1::from_vec(rigid_probe(&cfg, seed.wrapping_add(1), false));
                crate::methods::cluster_search::search_from(
                    &obj,
                    &cfg,
                    &mut ledger,
                    started.view(),
                    seed,
                )
            } else {
                crate::methods::cluster_search::search(&obj, &cfg, &mut ledger, seed)
            }
        }));
        errors.finish(py)?;
        let (out, stats) = res.map_err(search_panic_error)?.map_err(search_failure)?;
        let phase = crate::methods::cluster_search::last_search_phase();
        ((out, stats), phase)
    };
    let best_block = out
        .best_state
        .map(|value| value.to_vec())
        .unwrap_or_else(|| vec![0.0; dim]);
    let best = if interleaved {
        crate::potentials::interleaved_gmin_from_block(&best_block)
    } else {
        best_block
    };
    let final_arr = out.final_state.map(|value| {
        let block = value.to_vec();
        let coords = if interleaved {
            crate::potentials::interleaved_gmin_from_block(&block)
        } else {
            block
        };
        PyArray1::from_vec(py, coords)
    });
    let dict = PyDict::new(py);
    dict.set_item("best", PyArray1::from_vec(py, best))?;
    dict.set_item("best_energy", out.best)?;
    dict.set_item("final", final_arr)?;
    dict.set_item("final_energy", out.final_energy)?;
    dict.set_item("spent", ledger.spent())?;
    dict.set_item("hops", out.hops)?;
    dict.set_item("accepted", out.accepted)?;
    dict.set_item("basins", out.basins)?;
    dict.set_item("screened_out", out.screened_out)?;
    dict.set_item("restarts", out.restarts)?;
    dict.set_item("visit_counts", out.visit_counts)?;
    dict.set_item("escape_scale", out.escape_scale)?;
    dict.set_item("escape_threshold", out.escape_threshold)?;
    dict.set_item("merge_radius", out.merge_radius)?;
    dict.set_item("mean_step", out.mean_step)?;
    dict.set_item("arms", out.arms)?;
    dict.set_item("improvements", out.improvements)?;
    dict.set_item(
        "stop",
        out.stop
            .as_ref()
            .map(crate::methods::cluster_hopping::HopStop::code),
    )?;
    dict.set_item("quenched", out.quenched)?;
    dict.set_item("energy_trace", out.energy_trace)?;
    dict.set_item("nve_unavailable", out.nve_unavailable)?;
    dict.set_item("branch_on_stall", cfg.branch_on_stall)?;
    let ledger_split = PyDict::new(py);
    set_charge_fields(py, &ledger_split, &ledger, &potential_calls, probe_unbacked)?;
    ledger_split.set_item("quenches", stats.total())?;
    ledger_split.set_item("converged", stats.converged)?;
    ledger_split.set_item("capped", stats.capped)?;
    ledger_split.set_item("screened_out", out.screened_out)?;
    ledger_split.set_item("returned", out.returned)?;
    ledger_split.set_item("branch_draws", out.branch_draws)?;
    ledger_split.set_item("branch_spent", out.branch_spent)?;
    ledger_split.set_item("overlap_rejected", stats.overlap_rejected)?;
    ledger_split.set_item("basins", out.basins)?;
    dict.set_item("ledger", ledger_split)?;
    if let Some(path) = out.rigid_path {
        let counts = PyDict::new(py);
        counts.set_item("shell", path.shell)?;
        counts.set_item("archive", path.archive)?;
        counts.set_item("recorded", path.recorded)?;
        counts.set_item("withhold_nonfinite", path.withhold_nonfinite)?;
        counts.set_item("withhold_insane", path.withhold_insane)?;
        counts.set_item("withhold_overlap", path.withhold_overlap)?;
        counts.set_item("withhold_gradient", path.withhold_gradient)?;
        dict.set_item("rigid_path", counts)?;
    }
    let quench = match stats.local_step {
        LocalStep::Tric => "tric",
        _ => "lbfgs",
    };
    dict.set_item("local_step", quench)?;
    dict.set_item("quench_seconds", stats.quench_seconds)?;
    dict.set_item("converged", stats.converged)?;
    dict.set_item("capped", stats.capped)?;
    dict.set_item("screens", stats.screens)?;
    dict.set_item("screen_charged", stats.screen_charged)?;
    dict.set_item("full_charged", stats.full_charged)?;
    dict.set_item("check_charged", stats.check_charged)?;
    dict.set_item("overlap_rejected", stats.overlap_rejected)?;
    dict.set_item("refused", stats.refused)?;
    dict.set_item("screen_steps_taken", stats.screen_steps_taken)?;
    dict.set_item("search_seconds", phase.search_seconds)?;
    dict.set_item("polish_seconds", phase.polish_seconds)?;
    dict.set_item("polish_calls", phase.polish_calls)?;
    if native_pot.is_none() {
        reconcile_python_charges(&potential_calls, &ledger, probe_unbacked)?;
    }
    Ok(dict.into())
}

/// Relaxes `x0` with the quench a molecular cluster search runs.
///
/// With `method="lbfgs"` that quench is `WarmLbfgs` with an empty memory and
/// the 64-probe line search of a species search; with `method="tric"` it is
/// `TricOpt` over the atomic numbers `species` (`len == len(x0) // 3`). Both
/// stop when the largest gradient component is below `gtol` or at `max_iter`
/// iterations/evaluations. `fg_fn` is either a Python callable
/// `fg_fn(x) -> (energy, gradient)` (each call is one evaluation) or a native
/// cluster potential (`PairPotential`, `BinaryLennardJones`, `SuttonChen`,
/// `Gupta`, `Tip4pCluster`, or `GminTip4p`). A bad `gtol`, method, species
/// length, or dimension is `ValueError` before the kernel runs. A panic
/// inside the kernel is `ValueError` only when its text is an input
/// contract, the same list `cluster_search` uses, and `RuntimeError`
/// otherwise: an internal failure is not bad input. Returns a dict with
/// `x`, `energy`, and `calls`.
#[pyfunction]
#[pyo3(signature = (fg_fn, x0, gtol, max_iter = 10000, method = "lbfgs", species = None))]
fn quench(
    py: Python<'_>,
    fg_fn: Py<PyAny>,
    x0: PyReadonlyArray1<'_, f64>,
    gtol: f64,
    max_iter: usize,
    method: &str,
    species: Option<Vec<u32>>,
) -> PyResult<Py<PyDict>> {
    if !gtol.is_finite() || gtol <= 0.0 {
        return Err(crate::python::errors::invalid_argument(
            "gtol must be finite and positive",
        ));
    }
    let start = Array1::from_vec(x0.as_slice()?.to_vec());
    let dim = start.len();
    let tric = match (method, species) {
        ("lbfgs", _) => None,
        ("tric", Some(labels)) if 3 * labels.len() == dim => {
            let mut tric = crate::methods::tric_opt::TricOpt::new(labels);
            tric.gtol = gtol;
            Some(tric)
        }
        ("tric", _) => {
            return Err(crate::python::errors::invalid_argument(
                "method=\"tric\" needs one species label per atom of x0",
            ));
        }
        (other, _) => {
            return Err(crate::python::errors::invalid_argument(format!(
                "method must be \"lbfgs\" or \"tric\", got {other:?}"
            )));
        }
    };
    let mut opt = crate::methods::warm_lbfgs::WarmLbfgs::default();
    opt.max_line_evals = 64;
    opt.gtol = gtol;
    let mut calls = 0usize;
    let (energy, x) = if let Some(pot) = potentials::NativePotential::extract_bound(fg_fn.bind(py))?
    {
        if tric.is_some() && pot.is_rigid_body() {
            return Err(crate::python::errors::invalid_argument(
                "method=\"tric\" requires an atomic potential, not a rigid-body potential",
            ));
        }
        if Objective::dim(&pot) != dim {
            return Err(crate::python::errors::invalid_argument(format!(
                "potential dimension {} does not match x0 length {dim}",
                Objective::dim(&pot)
            )));
        }
        py.detach(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let fg = |v: ArrayView1<f64>| {
                    calls += 1;
                    Some(
                        eindir_core::gradient::DifferentiableObjective::value_and_gradient(&pot, v),
                    )
                };
                let (energy, x, _) = match tric.as_ref() {
                    Some(tric) => tric.minimize(start.view(), max_iter, fg),
                    None => opt.minimize(start.view(), max_iter, fg),
                };
                (energy, x)
            }))
            .map_err(panic_payload_message)
        })
        .map_err(reported_panic)?
    } else {
        let mut failure: Option<PyErr> = None;
        let fg = |v: ArrayView1<f64>| {
            if failure.is_some() {
                return None;
            }
            calls += 1;
            let out = fg_fn
                .call1(py, (PyArray1::from_vec(py, v.to_vec()),))
                .and_then(|value| value.extract::<(f64, Vec<f64>)>(py));
            match out {
                Ok((e, g)) if g.len() == dim => Some((e, Array1::from_vec(g))),
                Ok(_) => {
                    failure = Some(crate::python::errors::invalid_argument(format!(
                        "fg_fn must return a gradient of {dim} numbers"
                    )));
                    None
                }
                Err(err) => {
                    failure = Some(err);
                    None
                }
            }
        };
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match tric.as_ref() {
            Some(tric) => tric.minimize(start.view(), max_iter, fg),
            None => opt.minimize(start.view(), max_iter, fg),
        }));
        if let Some(err) = failure {
            return Err(err);
        }
        let (energy, x, _) =
            ran.map_err(|payload| reported_panic(panic_payload_message(payload)))?;
        (energy, x)
    };
    let out = PyDict::new(py);
    out.set_item("x", PyArray1::from_vec(py, x.to_vec()))?;
    out.set_item("energy", energy)?;
    out.set_item("calls", calls)?;
    Ok(out.into())
}

const _: () = assert!(crate::DEFAULT_HIT_TOL.to_bits() == 1.0e-3_f64.to_bits());

/// One-sided target-energy hit predicate (`energy <= target + tol`).
#[pyfunction]
#[pyo3(signature = (energy, target, tol = 1e-3))]
fn energy_hits(energy: f64, target: f64, tol: f64) -> bool {
    crate::energy_hits(energy, target, tol)
}

// ---------------------------------------------------------------------------
// Module entry point.
// ---------------------------------------------------------------------------

/// pyo3 module initialiser. Exposed to Python as `anneal._core`.
#[cfg(not(feature = "python-host"))]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(m)
}

/// Fill `anneal._core`. A host crate's module entry calls this.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    errors::register(m)?;
    m.add("__version__", crate::version::ANNEAL_VERSION)?;
    m.add("DEFAULT_HIT_TOL", crate::DEFAULT_HIT_TOL)?;
    m.add("SEARCH_HIT_TOL", crate::SEARCH_HIT_TOL)?;
    m.add(
        "DEFAULT_TARGET_WALKERS",
        crate::methods::dmc_population::DEFAULT_TARGET_WALKERS,
    )?;
    m.add(
        "DEFAULT_STEPS_PER_CONTROL",
        crate::methods::dmc_population::DEFAULT_STEPS_PER_CONTROL,
    )?;
    m.add(
        "DEFAULT_BETA0",
        crate::methods::dmc_population::DEFAULT_BETA0,
    )?;
    m.add("IDENTITY_TOL", crate::methods::box_hopping::IDENTITY_TOL)?;
    m.add_function(wrap_pyfunction!(make_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(energy_hits, m)?)?;
    m.add_function(wrap_pyfunction!(recommend_target_n, m)?)?;
    device::register(m)?;
    landfold::register(m)?;
    potentials::register(m)?;
    m.add_class::<PyBasinBias>()?;
    m.add_class::<PyBoltzmann>()?;
    m.add_class::<PyFast>()?;
    m.add_class::<PyGsa>()?;
    m.add_class::<PyEpochLine>()?;
    m.add_class::<PyHistory>()?;
    m.add_class::<PyClusterConfig>()?;
    m.add_class::<PyLedger>()?;
    m.add_class::<EindirPyBounds>()?;
    m.add_class::<PyObjective>()?;
    m.add_function(wrap_pyfunction!(cluster_search, m)?)?;
    m.add_function(wrap_pyfunction!(quench, m)?)?;
    m.add_function(wrap_pyfunction!(decaf_atom_classes, m)?)?;
    m.add_function(wrap_pyfunction!(low_discrepancy_points, m)?)?;
    m.add_function(wrap_pyfunction!(osa_acceptance_rate, m)?)?;
    m.add_function(wrap_pyfunction!(pilot_draws_qmc, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(run_hmc, m)?)?;
    m.add_function(wrap_pyfunction!(polish, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_polish, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_polish_objective, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_best1bin_scout, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_best1bin_scout_objective, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_gsa_global_search, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_gsa_global_search_objective, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_trust_region_poll, m)?)?;
    m.add_function(wrap_pyfunction!(qmc_trust_region_poll_objective, m)?)?;
    m.add_function(wrap_pyfunction!(shifted_qmc_polish, m)?)?;
    m.add_function(wrap_pyfunction!(additive_independence, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_gle_omega0, m)?)?;
    m.add_function(wrap_pyfunction!(gle_langevin, m)?)?;
    m.add_function(wrap_pyfunction!(gle_langevin_objective, m)?)?;
    m.add_function(wrap_pyfunction!(gle_langevin_preconditioned, m)?)?;
    m.add_function(wrap_pyfunction!(gle_langevin_preconditioned_objective, m)?)?;
    m.add_function(wrap_pyfunction!(run_qmc, m)?)?;
    m.add_function(wrap_pyfunction!(dmc_population_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(gpmd_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(amsa_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(box_ensemble_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(ensemble_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(bfwt_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(global_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(global_optimize_objective, m)?)?;
    Ok(())
}
