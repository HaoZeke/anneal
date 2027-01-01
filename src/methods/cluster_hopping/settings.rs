//! Which numbers a [`Config`] takes.
//!
//! One table holds every number of the configuration with the range that its
//! documentation gives and the wider range that a search can still use. A
//! setter checks the first, the search entry points check the second. The
//! two differ because Rust callers switch parts of a search off with a value
//! outside the documented range, such as an infinite `screen_margin`.

use super::*;
use crate::error::InputError;
use crate::potentials::PairKind;

/// An interval and how a refusal names it.
#[derive(Clone, Copy)]
pub(crate) struct Range {
    low: f64,
    high: f64,
    takes_low: bool,
    takes_high: bool,
    says: &'static str,
}

const fn range(ends: (f64, f64), takes: (bool, bool), says: &'static str) -> Range {
    Range {
        low: ends.0,
        high: ends.1,
        takes_low: takes.0,
        takes_high: takes.1,
        says,
    }
}

const INF: f64 = f64::INFINITY;
pub(crate) const POSITIVE: Range = range((0.0, INF), (false, false), "must be finite and positive");
const NOT_NEGATIVE: Range = range((0.0, INF), (true, false), "must be finite and non-negative");
const FINITE: Range = range((-INF, INF), (false, false), "must be finite");
const FRACTION: Range = range((0.0, 1.0), (true, true), "must lie in [0, 1]");
const SHARE: Range = range((0.0, 1.0), (false, true), "must lie in (0, 1]");
const RATE: Range = range((0.0, 1.0), (false, false), "must lie in (0, 1)");
const TILT: Range = range((0.0, 2.0), (false, false), "must lie in (0, 2)");
const ABOVE_ONE: Range = range(
    (1.0, INF),
    (false, false),
    "must be finite and strictly greater than 1",
);
const FROM_ONE: Range = range((1.0, INF), (true, false), "must be finite and at least 1.0");

/// Any number that is not NaN.
const NUMBER: Range = range((-INF, INF), (true, true), "must be a number");
const ABOVE_ZERO: Range = range((0.0, INF), (false, true), "must be positive");

impl Range {
    const fn with_low(self) -> Self {
        Self {
            takes_low: true,
            ..self
        }
    }

    const fn with_high(self) -> Self {
        Self {
            takes_high: true,
            ..self
        }
    }

    fn holds(self, value: f64) -> bool {
        (value > self.low || (self.takes_low && value == self.low))
            && (value < self.high || (self.takes_high && value == self.high))
    }

    /// Refuse a `value` outside this range by name.
    pub(crate) fn check(self, name: &str, value: f64) -> Result<(), InvalidConfig> {
        if self.holds(value) {
            return Ok(());
        }
        Err(self.refusal(name))
    }

    fn refusal(self, name: &str) -> InvalidConfig {
        InvalidConfig(format!("{name} {}", self.says))
    }
}

/// Refuse a list that does not hold one entry for each of the `n` points,
/// whose number the message calls `points`.
pub(crate) fn one_per_point(
    name: &str,
    len: usize,
    n: usize,
    points: &str,
) -> Result<(), InvalidConfig> {
    if len == n {
        return Ok(());
    }
    Err(InvalidConfig(format!(
        "{name} length {len} must match {points}"
    )))
}

/// Refuse per-atom diameters that are not one finite positive number a point.
pub(crate) fn diameters(
    name: &str,
    values: &[f64],
    n: usize,
    points: &str,
) -> Result<(), InvalidConfig> {
    one_per_point(name, values.len(), n, points)?;
    if values.iter().all(|&value| POSITIVE.holds(value)) {
        return Ok(());
    }
    Err(POSITIVE.refusal(name))
}

/// A number, its documented range and the range that a search can use.
struct Number(&'static str, f64, Range, Range);

impl Config {
    fn numbers(&self) -> Vec<Number> {
        let jump_step = if self.jump_on_stall {
            ABOVE_ZERO
        } else {
            NUMBER
        };
        let mut numbers = vec![
            Number("length_scale", self.length_scale, POSITIVE, POSITIVE),
            Number("energy_scale", self.energy_scale, POSITIVE, NUMBER),
            Number("neighbour_cutoff", self.neighbour_cutoff, POSITIVE, NUMBER),
            Number(
                "symmetrise_cutoff",
                self.symmetrise_cutoff,
                POSITIVE,
                NUMBER,
            ),
            Number("container", self.container, POSITIVE, NUMBER),
            Number("min_separation", self.min_separation, POSITIVE, NUMBER),
            Number("group_cutoff", self.group_cutoff, POSITIVE, NUMBER),
            Number("covalent_cutoff", self.covalent_cutoff, POSITIVE, NUMBER),
            Number("bond_tolerance", self.bond_tolerance, POSITIVE, NUMBER),
            Number("temperature", self.temperature, POSITIVE, NUMBER),
            Number("bias_height", self.bias_height, NOT_NEGATIVE, NOT_NEGATIVE),
            // An infinite factor is the bias without tempering.
            Number(
                "bias_gamma",
                self.bias_gamma,
                ABOVE_ONE,
                ABOVE_ONE.with_high(),
            ),
            Number("merge_radius", self.merge_radius, POSITIVE, POSITIVE),
            Number("keying_sigma", self.keying_sigma, POSITIVE, NUMBER),
            Number("morphology_scale", self.morphology_scale, POSITIVE, NUMBER),
            Number("theta", self.theta, TILT, TILT),
            Number(
                "height_revisits",
                self.height_revisits,
                POSITIVE,
                ABOVE_ZERO,
            ),
            Number(
                "calibrate_quantile",
                self.calibrate_quantile,
                RATE,
                RATE.with_low(),
            ),
            Number("diversity_floor", self.diversity_floor, SHARE, SHARE),
            Number("flat_quantile", self.flat_quantile, SHARE, NUMBER),
            Number("incumbent_gap", self.incumbent_gap, NOT_NEGATIVE, NUMBER),
            Number(
                "contextual_floor",
                self.contextual_floor,
                FRACTION,
                FRACTION,
            ),
            Number("angular_target", self.angular_target, RATE, NUMBER),
            Number("screen_margin", self.screen_margin, NOT_NEGATIVE, NUMBER),
            Number("bayes_threshold", self.bayes_threshold, FRACTION, FRACTION),
            Number(
                "bayes_exploration",
                self.bayes_exploration,
                FRACTION,
                FRACTION,
            ),
            Number(
                "quench_confidence",
                self.quench_confidence,
                POSITIVE,
                NUMBER,
            ),
            // At zero no quench is ever recorded, so the search spends its
            // budget and has no answer.
            Number(
                "record_gradient",
                self.record_gradient,
                POSITIVE,
                ABOVE_ZERO,
            ),
            Number(
                "answer_gradient",
                self.answer_gradient,
                NOT_NEGATIVE,
                NUMBER,
            ),
            Number(
                "surrogate_tolerance",
                self.surrogate_tolerance,
                NOT_NEGATIVE,
                NUMBER,
            ),
            Number("md_escape_dt", self.md_escape_dt, POSITIVE, NUMBER),
            Number(
                "md_escape_kinetic",
                self.md_escape_kinetic,
                POSITIVE,
                NUMBER,
            ),
            Number("escape_epsilon", self.escape_epsilon, POSITIVE, NUMBER),
            Number("escape_amplitude", self.escape_amplitude, POSITIVE, NUMBER),
            Number(
                "escape_overshoot",
                self.escape_overshoot,
                NOT_NEGATIVE,
                NUMBER,
            ),
            Number(
                "escape_stall_factor",
                self.escape_stall_factor,
                POSITIVE,
                NUMBER,
            ),
            Number("jump_step", self.jump_step, POSITIVE, jump_step),
            Number(
                "symmetrise_core_fraction",
                self.symmetrise_core_fraction,
                SHARE,
                NUMBER,
            ),
            Number(
                "symmetry_tolerance",
                self.symmetry_tolerance,
                POSITIVE,
                NUMBER,
            ),
            Number(
                "symmetry_merge_radius",
                self.symmetry_merge_radius,
                POSITIVE,
                NUMBER,
            ),
            Number("ladder_top", self.ladder_top, FROM_ONE, NUMBER),
            Number(
                "ladder_target_accept",
                self.ladder_target_accept,
                RATE,
                NUMBER,
            ),
        ];
        if let Some(energy) = self.target_energy {
            numbers.push(Number("target_energy", energy, FINITE, NUMBER));
        }
        if let Some(floor) = self.call_floor {
            numbers.push(Number("call_floor", floor, POSITIVE, POSITIVE));
        }
        if let Some(PairRange { reach, bond }) = self.pair_range {
            numbers.push(Number("pair_range reach", reach, POSITIVE, NUMBER));
            numbers.push(Number("pair_range bond", bond, POSITIVE, NUMBER));
        }
        for surface in self.two_phase.iter().chain(&self.surfaces) {
            let (crate::methods::two_phase::Cutoff::Fixed(cutoff)
            | crate::methods::two_phase::Cutoff::Relative(cutoff)) = surface.cutoff;
            numbers.push(Number("two_phase cutoff", cutoff, POSITIVE, NUMBER));
            numbers.push(Number("two_phase beta", surface.beta, NOT_NEGATIVE, NUMBER));
            numbers.push(Number("two_phase mu", surface.mu, NOT_NEGATIVE, NUMBER));
        }
        if let Some(lattice) = &self.reoccupy {
            if let PairKind::Morse { rho } = lattice.kind {
                numbers.push(Number("morse rho", rho, POSITIVE, NUMBER));
            }
            numbers.push(Number(
                "reoccupy neighbour_cutoff",
                lattice.neighbour_cutoff,
                POSITIVE,
                NUMBER,
            ));
            numbers.push(Number(
                "reoccupy min_separation",
                lattice.min_separation,
                NOT_NEGATIVE,
                NUMBER,
            ));
        }
        if let Some(hmc) = &self.hmc {
            numbers.push(Number("hmc target_accept", hmc.target_accept, RATE, RATE));
            numbers.push(Number(
                "hmc control_step",
                hmc.control_step,
                POSITIVE,
                NUMBER,
            ));
            if let Some(reach) = hmc.target_reach {
                numbers.push(Number("hmc target_reach", reach, POSITIVE, POSITIVE));
            }
            if let Some(temperature) = hmc.trajectory_temperature {
                numbers.push(Number(
                    "hmc trajectory_temperature",
                    temperature,
                    POSITIVE,
                    POSITIVE,
                ));
            }
        }
        numbers
    }

    /// Counts whose documentation asks for at least one. A search reads a
    /// zero as one, or as the part being off.
    fn counts(&self) -> Vec<(&'static str, usize)> {
        let mut counts = vec![
            ("basin_stride", self.basin_stride),
            ("flat_sweep", self.flat_sweep),
            ("construct_width", self.construct_width),
            ("reoccupy_interval", self.reoccupy_interval),
            ("soft_modes", self.soft_modes),
            ("soft_steps", self.soft_steps),
            ("relax_steps", self.relax_steps),
            ("md_escape_minima", self.md_escape_minima),
            ("md_escape_max_steps", self.md_escape_max_steps),
            ("escape_lanczos_steps", self.escape_lanczos_steps),
            ("escape_max_climb", self.escape_max_climb),
            ("jump_steps", self.jump_steps),
            ("path_images", self.path_images),
            ("replicas", self.replicas),
            ("swap_period", self.swap_period),
            ("ladder_window", self.ladder_window),
            ("funnel_period", self.funnel_period),
            ("superbasin_period", self.superbasin_period),
        ];
        if let Some(hops) = self.max_hops {
            counts.push(("max_hops", hops));
        }
        if let ContinuousSymmetry::Inversion { interval }
        | ContinuousSymmetry::Measure { interval, .. } = self.continuous_symmetry
        {
            counts.push(("continuous_symmetry interval", interval));
        }
        if let Some(lattice) = &self.reoccupy {
            counts.push(("reoccupy patience", lattice.patience));
        }
        if let Some(hmc) = &self.hmc {
            counts.push(("hmc max_depth", hmc.max_depth as usize));
            counts.push(("hmc drift_period", hmc.drift_period));
        }
        counts
    }

    /// Refuse a no-U-turn tree deeper than the sampler grows one.
    fn check_tree_depth(&self) -> Result<(), InvalidConfig> {
        let deepest = eindir_sample::DEPTH_GROWTH_BOUND;
        if self.hmc.as_ref().is_some_and(|hmc| hmc.max_depth > deepest) {
            return Err(InvalidConfig(format!(
                "hmc max_depth must be at most {deepest}"
            )));
        }
        Ok(())
    }

    /// The parts of the configuration that name points of the cluster.
    fn check_points_named(&self) -> Result<(), InvalidConfig> {
        let n = self.n_points;
        let points = format!("n_points = {n}");
        if let Some(species) = &self.species {
            one_per_point("species", species.len(), n, &points)?;
        }
        if let Some(sigma) = &self.species_sigma {
            diameters("species_sigma", sigma, n, &points)?;
        }
        if let Some(frozen) = &self.frozen {
            one_per_point("frozen", frozen.len(), n, &points)?;
        }
        if let Some(elements) = &self.call_floor_elements {
            one_per_point("call_floor_elements", elements.len(), n, &points)?;
        }
        if let Some((seeds, _)) = &self.active_region
            && seeds.iter().any(|&seed| seed >= n)
        {
            return Err(InvalidConfig(format!(
                "active_region seed index out of range for {points}"
            )));
        }
        for (part, own) in [
            ("reoccupy", self.reoccupy.as_ref().map(|part| part.n_points)),
            ("hmc", self.hmc.as_ref().map(|part| part.n_points)),
        ] {
            if let Some(own) = own
                && own != n
            {
                return Err(InvalidConfig(format!(
                    "{part} n_points {own} must match parent Config n_points {n}"
                )));
            }
        }
        Ok(())
    }

    /// Whether every setting lies in the range that its documentation gives.
    ///
    /// Stricter than [`Self::validate`], which every search runs: a search
    /// also takes the values that switch a part off, such as an infinite
    /// `screen_margin` or `max_hops = Some(0)`. Every preset passes both.
    ///
    /// # Errors
    ///
    /// [`InvalidConfig`] with the name of the first setting outside its range.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let mut cfg = Config::recommended(13);
    /// assert!(cfg.check_settings().is_ok());
    /// cfg.screen_margin = f64::INFINITY;
    /// assert!(cfg.validate().is_ok());
    /// let refusal = cfg.check_settings().unwrap_err();
    /// assert_eq!(refusal.0, "screen_margin must be finite and non-negative");
    /// ```
    pub fn check_settings(&self) -> Result<(), InvalidConfig> {
        for Number(name, value, documented, _) in self.numbers() {
            documented.check(name, value)?;
        }
        if let Some(PairRange { reach, bond }) = self.pair_range
            && reach < bond
        {
            return Err(InvalidConfig(
                "pair_range reach must be at least bond".into(),
            ));
        }
        for (name, count) in self.counts() {
            if count == 0 {
                return Err(InvalidConfig(format!("{name} must be at least 1")));
            }
        }
        self.check_tree_depth()?;
        self.check_points_named()
    }

    /// Change settings and keep the change only when [`Self::check_settings`]
    /// takes the result.
    ///
    /// # Errors
    ///
    /// As [`Self::check_settings`]. The configuration is then as it was.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let mut cfg = Config::recommended(13);
    /// cfg.try_update(|cfg| cfg.temperature = 0.4)?;
    /// assert!(cfg.try_update(|cfg| cfg.temperature = f64::NAN).is_err());
    /// assert_eq!(cfg.temperature, 0.4);
    /// # Ok::<(), anneal_core::methods::cluster_hopping::InvalidConfig>(())
    /// ```
    pub fn try_update(&mut self, change: impl FnOnce(&mut Self)) -> Result<(), InvalidConfig> {
        let mut changed = self.clone();
        change(&mut changed);
        changed.check_settings()?;
        *self = changed;
        Ok(())
    }

    /// Refuse a setting that makes a search panic or run without an answer.
    pub(super) fn check_searchable(&self) -> Result<(), InvalidConfig> {
        for Number(name, value, documented, usable) in self.numbers() {
            if !usable.holds(value) {
                return Err(documented.refusal(name));
            }
        }
        self.check_tree_depth()?;
        self.check_points_named()
    }

    /// Numbers in the state of a search: six for each rigid body, three for
    /// each atom.
    pub(crate) fn state_len(&self) -> Result<usize, InputError> {
        let rigid = self.rigid_body_geometry.is_some() || self.move_library.is_rigid_body();
        let per_point = if rigid { 6 } else { 3 };
        crate::memory::state_len(self.n_points, per_point).map_err(|_| {
            crate::input::argument(format!(
                "n = {} is too large: {per_point}*n does not fit in a machine word",
                self.n_points
            ))
        })
    }

    /// Refuse a start that is not a state of this configuration.
    pub(crate) fn check_start(&self, len: usize) -> Result<(), InputError> {
        let dim = self.state_len()?;
        if len == dim {
            return Ok(());
        }
        let per_point = if dim == 3 * self.n_points { 3 } else { 6 };
        Err(crate::input::argument(format!(
            "start length {len} must be {per_point}*n = {dim}"
        )))
    }

    /// Refuse a potential of another number of points.
    pub(crate) fn check_potential(&self, dim: usize) -> Result<(), InputError> {
        let expected = self.state_len()?;
        if dim == expected {
            return Ok(());
        }
        Err(crate::input::argument(format!(
            "potential dimension {dim} does not match state dimension {expected}"
        )))
    }
}
