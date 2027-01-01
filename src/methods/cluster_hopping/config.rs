//! Scale-aware cluster-search configuration and named presets.

use super::preset::{LennardJonesPreset, MolecularPreset};
use super::settings::{POSITIVE, diameters, one_per_point};
use super::*;
use crate::error::InputError;
use crate::input;

/// Which descriptor a run keys basins on.
///
/// Named rather than a boolean because there are now three and the choice is
/// the lever: at 75 points the merge radius on a distance spectrum is sharply
/// sensitive, 13 seeds in 24 at 0.7 against 0 in 8 at 0.95, and a descriptor
/// that separates distinct structures more cleanly is what would widen that.
/// How the replica ladder offers swaps and where its rungs sit. The swap
/// ratio is the bias-aware form of [`crate::tempering`] under every mode;
/// what changes is which pairs are offered per sweep, whether the rungs
/// move, and whether a rung's own temperature reaches its acceptance rule.
/// Measured at LJ38 (4e5 charged, 96 seeds, four rungs) no mode beats a
/// single chain at the same budget; the table is in the vault survey.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub enum LadderMode {
    /// One cyclic adjacent pair per swap period, every rung running the
    /// Metropolis rule at [`Config::temperature`] rather than its own.
    #[default]
    Shipped,
    /// One cyclic adjacent pair per swap period, each rung at its own
    /// temperature on the geometric schedule.
    Cyclic,
    /// Rungs at their own temperatures, sharing the budget, never exchanging:
    /// the ladder with the exchange removed and nothing else changed.
    Independent,
    /// Whole parity classes offered per sweep with the parity drawn from a
    /// coin, each rung at its own temperature, geometric schedule.
    Reversible,
    /// Whole parity classes with the parity alternating deterministically,
    /// the rungs placed from the cold chain's measured energy fluctuation and
    /// moved afterwards to equalise the communication barrier.
    NonReversible,
}

impl LadderMode {
    /// Whether a rung's own temperature reaches its acceptance rule.
    pub fn tempers(&self) -> bool {
        !matches!(self, LadderMode::Shipped)
    }

    /// The sweep scheme, for the modes that offer parity classes.
    pub fn scheme(&self) -> crate::tempering::SwapScheme {
        match self {
            LadderMode::NonReversible => crate::tempering::SwapScheme::DeterministicEvenOdd,
            _ => crate::tempering::SwapScheme::StochasticEvenOdd,
        }
    }

    /// Whether the ladder is placed and moved by the barrier estimator.
    pub fn adapts(&self) -> bool {
        matches!(self, LadderMode::NonReversible)
    }

    /// Whether swaps go through the sweep machinery rather than the cyclic
    /// pair.
    pub fn sweeps(&self) -> bool {
        matches!(self, LadderMode::Reversible | LadderMode::NonReversible)
    }

    /// Whether any exchange is offered at all.
    pub fn exchanges(&self) -> bool {
        !matches!(self, LadderMode::Independent)
    }
}

/// Descriptor representation used to distinguish occupied search basins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Keying {
    /// Sorted pairwise distances.
    #[default]
    Distances,
    /// Prospective superbasin: the Weisfeiler--Lehman key of the coloured
    /// primitive-ring graph of the structure's core
    /// ([`crate::corekey::core_key`]). Shelf isomers that differ by surface
    /// relocations share one key; distinct packings do not.
    Core,
    /// Coordinates, matched by a shape metric.
    Shape,
    /// Sorted per-point pair energies.
    Sites,
    /// Coordinates canonically ordered against a fixed reference.
    ///
    /// The only keying here that does not throw correspondence away. Sorting
    /// buys invariance by discarding which point holds which value; a canonical
    /// order keeps it, so two structures with the same multiset of distances
    /// and a different arrangement separate.
    ///
    /// It is also what makes shape keying affordable. A shape distance costs an
    /// IRA call, so keying on it directly pays one call per basin comparison
    /// and a bias holding thousands of basins cannot be queried at hop rate.
    /// Matching each structure once against a reference costs one call per hop
    /// and leaves every comparison Euclidean.
    Canonical,
    /// High-`l` mean SOAP. The packing superbasin, not an isomer.
    ///
    /// SortedPairs at 0.7 merges a one-hop return and splits distinct
    /// minima, so bias fills each Mackay isomer and never the funnel.
    /// Unit mean SOAP puts isomers of one packing inside `0.10` and
    /// LJ75 ico-Marks at `0.163`. Filling that one well is the
    /// Chatterjee-Voter move under a force ledger: many recrossings
    /// of the occupied packing, then an exit. No clock, no FPTA.
    SoapPacking,
    /// Sorted distances with the kernel spectra of
    /// [`crate::tensor_id::TripletSpectrum`] appended: strictly richer than
    /// [`Keying::Distances`], adding the weighted triangle sum a multiset of
    /// distances cannot hold, with no reference structure and no chosen
    /// coordinate. Its merge radius is a different number from the distance
    /// keying's, larger by the length of the appended block.
    Triplet,
    /// Steinhardt Q4 of the whole cluster: a morphology coordinate, so a
    /// bias on it deposits on shape rather than on basin identity. Its merge
    /// radius is a deposition width in bond-order units; global Q4 separates
    /// the icosahedral and fcc funnels of LJ38 by about 0.15.
    Q4,
    /// Steinhardt Q4 and Q6 as a two-component coordinate.
    Q4Q6,
    /// Leading principal component of the SOAP power spectrum, fitted online
    /// from the structures the run has visited.
    Soap,
    /// Kernel density estimate over per-site coordination numbers.
    Coordination,
}

impl Keying {
    /// Whether this keying deposits on morphology rather than on basin
    /// identity.
    pub fn is_morphology(self) -> bool {
        matches!(
            self,
            Keying::Q4 | Keying::Q4Q6 | Keying::Soap | Keying::Coordination
        )
    }

    /// The deposition width these coordinates want, in their own units; a
    /// merge radius carried over from the distance spectrum would put a
    /// whole run into one bin of a coordinate that lives in `[0, 1]`.
    pub fn default_merge_radius(self) -> Option<f64> {
        match self {
            Keying::Q4 | Keying::Q4Q6 => Some(0.01),
            Keying::Soap => Some(0.25),
            Keying::Coordination => Some(0.5),
            _ => None,
        }
    }
}

/// Constraint applied to SOAP proposals on grouped systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SoapProposalMode {
    /// Apply the ambient Cartesian pullback. Internal geometry may change.
    Flexible,
    /// Retract each declared group onto its nearest rigid motion.
    Rigid,
    /// Do not include a SOAP proposal in the move library.
    Off,
}

/// Deterministic continuous-symmetry proposal inserted into basin hopping.
/// Continuous-symmetry proposal applied on selected quenches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(
    tag = "group",
    rename_all = "snake_case",
    try_from = "WireContinuousSymmetry"
)]
pub enum ContinuousSymmetry {
    /// No continuous-symmetry proposal.
    #[default]
    Off,
    /// Project onto the inversion group `C_i` at quench indices divisible by
    /// `interval`, quench the group average, and adopt it only when it is
    /// lower. The supplied minimum is quench one and each projection quench
    /// advances the same counter as an ordinary hopping quench.
    Inversion {
        /// Divisor of the basin-hopping quench count.
        interval: usize,
    },
    /// Project onto `C_i`, `C_5`, and `D_5h`, or onto the operations detected
    /// on the incumbent when [`Config::detected_symmetry`] is on, and quench
    /// the lowest continuous symmetry measure. GMIN's `NSYMINTERVAL` default
    /// is the same ten quenches (`keywords.f90`).
    Measure {
        /// Divisor of the basin-hopping quench count.
        interval: usize,
    },
}

#[derive(serde::Deserialize)]
#[serde(tag = "group", rename_all = "snake_case", deny_unknown_fields)]
enum WireContinuousSymmetry {
    Off,
    Inversion {
        interval: usize,
    },
    Measure {
        interval: usize,
        #[serde(default)]
        reseed_hops: Option<serde::de::IgnoredAny>,
    },
}

impl TryFrom<WireContinuousSymmetry> for ContinuousSymmetry {
    type Error = RemovedConfigKeyError;

    fn try_from(wire: WireContinuousSymmetry) -> Result<Self, Self::Error> {
        match wire {
            WireContinuousSymmetry::Off => Ok(Self::Off),
            WireContinuousSymmetry::Inversion { interval } => Ok(Self::Inversion { interval }),
            WireContinuousSymmetry::Measure {
                interval,
                reseed_hops,
            } => {
                if reseed_hops.is_some() {
                    return Err(RemovedConfigKeyError::removed_key("reseed_hops"));
                }
                Ok(Self::Measure { interval })
            }
        }
    }
}

/// Inert structure-prior configuration keys removed from [`Config`] and
/// [`ContinuousSymmetry`].
pub const REMOVED_PRIOR_KEYS: &[&str] = &[
    "prior_reseed",
    "prior_growth",
    "prior_core",
    "prior_handover",
    "prior_motif",
    "reseed_hops",
];

/// Error returned when an old configuration or environment sets a removed
/// structure-prior key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedConfigKeyError {
    /// Name or path of the rejected key or switch.
    pub key: String,
    /// Actionable diagnostic message.
    pub message: String,
}

impl RemovedConfigKeyError {
    pub(crate) fn removed_key(key: &str) -> Self {
        let message = match key {
            "reseed_hops" | "continuous_symmetry.reseed_hops" => format!(
                "config key `{key}` was removed (inert since 1c1b1238); ContinuousSymmetry::Measure takes only `interval`"
            ),
            _ => format!(
                "config key `{key}` was removed (inert since 1c1b1238); remove `{key}` (only `prior_soap` remains)"
            ),
        };
        Self {
            key: key.to_string(),
            message,
        }
    }

    pub(crate) fn removed_switch(token: &str) -> Self {
        Self {
            key: token.to_string(),
            message: format!(
                "prior switch `{token}` was removed (inert since 1c1b1238); only `soap` (or `0`, `none`, `1`) is supported"
            ),
        }
    }

    pub(crate) fn unknown_switch(token: &str) -> Self {
        Self {
            key: token.to_string(),
            message: format!(
                "unknown prior switch `{token}`; expected `soap`, `0`, `none`, or `1`"
            ),
        }
    }

    pub(crate) fn unknown_knockout(token: &str) -> Self {
        Self {
            key: token.to_string(),
            message: format!(
                "unknown knockout `{token}`; expected a comma list of `prior_soap` and `move_choice`"
            ),
        }
    }

    pub(crate) fn removed_env(var: &str) -> Self {
        Self {
            key: var.to_string(),
            message: format!(
                "environment variable `{var}` was removed (inert since 1c1b1238); unset `{var}`"
            ),
        }
    }
}

impl std::fmt::Display for RemovedConfigKeyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RemovedConfigKeyError {}

/// A [`Config`] the search cannot run, with the reason.
///
/// [`Config::validate`] returns it
/// for the settings and groups that the search would otherwise assert on.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct InvalidConfig(pub String);

impl From<InvalidConfig> for InputError {
    fn from(InvalidConfig(message): InvalidConfig) -> Self {
        Self::Argument(message)
    }
}

/// Check the rigid groups of a molecular move library over `n_atoms`
/// atoms: each group names at least one atom, its indices strictly
/// increase, and every index is below `n_atoms`.
///
/// ```
/// use anneal_core::methods::cluster_hopping::{InvalidConfig, check_molecular_groups};
/// assert!(check_molecular_groups(&[vec![0, 1, 2]], 3).is_ok());
/// let refusal: InvalidConfig = check_molecular_groups(&[vec![2, 1, 0]], 3).unwrap_err();
/// assert!(refusal.0.contains("increasing order"));
/// assert!(check_molecular_groups(&[vec![0, 3]], 3).is_err());
/// ```
pub fn check_molecular_groups(groups: &[Vec<usize>], n_atoms: usize) -> Result<(), InvalidConfig> {
    for (g, group) in groups.iter().enumerate() {
        if group.is_empty() {
            return Err(InvalidConfig(format!(
                "group {g} must name at least one atom"
            )));
        }
        if let Some(&atom) = group.iter().find(|&&atom| atom >= n_atoms) {
            return Err(InvalidConfig(format!(
                "group {g} names atom {atom}, past the last of {n_atoms} atoms"
            )));
        }
        if let Some(pair) = group.windows(2).find(|pair| pair[0] >= pair[1]) {
            return Err(InvalidConfig(format!(
                "group {g} must list its atoms in increasing order, without repeats \
                 ({} then {})",
                pair[0], pair[1]
            )));
        }
    }
    Ok(())
}

fn check_molecular_parts(
    species: &[u32],
    groups: &[Vec<usize>],
    energy_scale: f64,
) -> Result<(), InvalidConfig> {
    if species.is_empty() {
        return Err(InvalidConfig("species must not be empty".into()));
    }
    if !(energy_scale.is_finite() && energy_scale > 0.0) {
        return Err(InvalidConfig(format!(
            "energy_scale must be finite and positive (got {energy_scale})"
        )));
    }
    if !species.iter().any(|&z| covalent_radius(z) > 0.0) {
        return Err(InvalidConfig(
            "species must have known covalent radii".into(),
        ));
    }
    check_molecular_groups(groups, species.len())
}

/// Parsed `H2H_PRIORS` setting after rejecting removed prior switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PriorSwitches {
    /// Keep [`Config::prior_soap`] enabled.
    pub soap: bool,
    /// `0` or `none` was passed, disabling all structure-prior hooks.
    pub all_off: bool,
}

/// Parts of a preset that a knockout run switches off.
///
/// Every field is `false` by default, and [`Config::apply_knockouts`] with
/// the default changes no field, so a run without a knockout draws the same
/// calls as the preset. Each knockout sets keys the configuration already
/// has; none adds a search path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Knockouts {
    /// Turn off the fivefold SOAP proposal: [`Config::prior_soap`] off and
    /// [`Config::soap_mode`] at [`SoapProposalMode::Off`].
    pub prior_soap: bool,
    /// Draw the move arm uniformly: [`Config::arm_selection`] at
    /// [`ArmSelection::Uniform`].
    pub move_choice: bool,
}

impl Knockouts {
    /// Parse a comma list of knockout names, as the head-to-head drivers
    /// read it from `H2H_KNOCKOUT`.
    ///
    /// An empty list is no knockout. An unknown name is an error, so a
    /// misspelt name cannot run the preset under a knockout label.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Knockouts;
    /// assert_eq!(Knockouts::parse("").unwrap(), Knockouts::default());
    /// assert!(Knockouts::parse("prior_soap, move_choice").unwrap().move_choice);
    /// assert!(Knockouts::parse("templates").is_err());
    /// ```
    pub fn parse(spec: &str) -> Result<Self, RemovedConfigKeyError> {
        let mut knockouts = Self::default();
        for raw in spec.split(',') {
            match raw.trim() {
                "" => {}
                "prior_soap" => knockouts.prior_soap = true,
                "move_choice" => knockouts.move_choice = true,
                other => return Err(RemovedConfigKeyError::unknown_knockout(other)),
            }
        }
        Ok(knockouts)
    }
}

/// Which core orbit completion ([`Config::orbit_complete_on_new`]) reads
/// its point group from.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OrbitCore {
    /// The innermost [`Config::symmetrise_core_fraction`] of the points by
    /// distance from the centroid, up to three of its operations closed
    /// exactly ([`crate::symmetrise::orbit_complete_core`]).
    #[default]
    Fraction,
    /// The innermost shells about a weighted centre, every operation
    /// refined and closed tolerantly
    /// ([`crate::symmetrise::orbit_complete_shells`]).
    Shells(crate::symmetrise::ShellCore),
    /// Both completions, shells first, each quenched and recorded; the
    /// lower quench is offered to the acceptance rule.
    Both(crate::symmetrise::ShellCore),
}

impl OrbitCore {
    fn is_fraction(&self) -> bool {
        matches!(self, Self::Fraction)
    }
}

/// How far a pair force reaches, measured on the potential's own dimer.
///
/// A potential with a cutoff has exactly zero energy and force beyond some
/// separation. Two atoms further apart than that do not interact, and a part
/// of the cluster out of that reach of the rest feels nothing from it.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct PairRange {
    /// Separation beyond which the dimer's energy and force are exactly zero.
    pub reach: f64,
    /// Dimer bond length.
    pub bond: f64,
}

impl PairRange {
    /// Bisects the separation at which a dimer first falls silent.
    ///
    /// `silent(r)` says whether the dimer at separation `r` has exactly zero
    /// energy and force, or `None` once the caller can pay for no more
    /// evaluations. The scan grows from `bond` by five per cent a step up
    /// to `limit`, then bisects the bracket to a relative 1e-6, finer than
    /// any connectivity cut the reach sets. A tail that never reaches zero
    /// before `limit`, such as Lennard-Jones, has no range.
    pub fn measure(
        bond: f64,
        limit: f64,
        mut silent: impl FnMut(f64) -> Option<bool>,
    ) -> Option<Self> {
        if !(bond.is_finite() && bond > 0.0) {
            return None;
        }
        let mut lo = bond;
        let mut r = bond;
        let mut hi = loop {
            r *= 1.05;
            if r >= limit {
                return None;
            }
            if silent(r)? {
                break r;
            }
            lo = r;
        };
        while hi - lo > 1.0e-6 * hi {
            let mid = 0.5 * (lo + hi);
            if silent(mid)? {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Some(Self { reach: hi, bond })
    }
}

/// How [`Outcome`] counts stall quarantines.
///
/// Distance keying records the occupied geometry on the shelf.
/// Union, Longer and Step also file a stuck stall on the funnel list.
/// Adding those two lengths would count one stall twice.
/// [`StallCount::EmptyFunnel`] is the default.
/// Under distance keying, it counts the shelf and leaves the funnel list
/// empty.
/// Any other keying adds the two lengths under every choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StallCount {
    /// Shelf entries, plus a funnel fingerprint the shelf misses.
    ///
    /// Under distance keying, a shelf geometry holds a funnel within the run's
    /// merge radius when that radius is finite and at least zero.
    /// Positive infinity holds every funnel when a shelf or parked row exists.
    /// Any other radius holds only an identical finite fingerprint.
    /// Both lists still refuse a later return.
    Union,
    /// The longer of the funnel list and the shelf list.
    ///
    /// Both refusal lists stay. A fingerprint that sits on only the
    /// shorter list is not added on top of the longer one. Any keying
    /// other than distances adds the two lengths, as Union does.
    Longer,
    /// The shelf alone.
    ///
    /// Distance keying leaves the funnel list empty, so that list does
    /// not refuse a return inside the merge radius. The shelf still
    /// refuses its own geometry and energy. Other keyings keep the funnel
    /// list, because they have no shelf record of the stall.
    #[default]
    EmptyFunnel,
    /// Shelf entries, plus a funnel the escape step misses.
    ///
    /// Under distance keying, a shelf geometry holds a funnel when each
    /// component differs by at most twice the escape step.
    /// [`StallCount::Union`] holds a funnel inside the merge radius.
    /// Step still counts that funnel when the escape-step comparison misses it.
    /// An escape step that is not a valid shelf length holds only an identical
    /// finite fingerprint.
    /// Both refusal lists stay.
    Step,
}

/// What a climb with no gradient does in a stall draw among several arms.
///
/// A call plateau uses this choice only under [`PlateauClimb::Follow`].
/// A lone climb with no gradient still clears the stall clock under every
/// choice. A directed multi-species seat move still clears it. A climb
/// that has a gradient is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GradientFreeClimb {
    /// Leave the clock for another ready arm.
    ///
    /// When no other arm can answer, the climb enters and clears the clock.
    #[default]
    Fallthrough,
    /// Enter the climb when it is drawn and clear the stall clock.
    Enter,
    /// Do not enter the climb from a draw among several arms.
    Yield,
}

/// Whether a call-plateau leave follows [`GradientFreeClimb`].
///
/// A lone climb still clears the stall clock under every choice.
/// A directed multi-species seat move still clears it.
/// A climb that has a gradient is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateauClimb {
    /// Keep the directed leave.
    ///
    /// The climb stays eligible under every [`GradientFreeClimb`] choice.
    /// With a cap turn armed, the leave draws between the climb and
    /// that cap.
    #[default]
    Directed,
    /// Follow [`Config::gradient_free_climb`].
    ///
    /// Yield and Fallthrough hand a gradient-free climb that cannot move
    /// a seat to another armed stall arm, such as the cap.
    /// Fallthrough enters the climb when every other arm declines.
    Follow,
}

/// Driver settings.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Config {
    /// Points in a state. Cartesian libraries use length `3 * n_points`.
    /// [`MoveLibrary::RigidBody`] appends a rotation vector per point, so
    /// the objective dimension is `6 * n_points`.
    pub n_points: usize,
    /// Declared coordinate length scale.
    pub length_scale: f64,
    /// Declared objective-energy scale.
    pub energy_scale: f64,
    /// Proposal library hosted by this configuration.
    pub move_library: MoveLibrary,
    /// Actual site geometry for descriptors of center-and-rotation states.
    pub rigid_body_geometry: Option<crate::rigid_body::RigidBodyGeometry>,
    /// Separation below which two points count as neighbours.
    pub neighbour_cutoff: f64,
    /// Pair cutoff used by the symmetry proposal.
    pub symmetrise_cutoff: f64,
    /// Metropolis temperature on the quenched chain.
    pub temperature: f64,
    /// Height of a fresh bias deposit.
    pub bias_height: f64,
    /// Well-tempered bias factor; must exceed one.
    pub bias_gamma: f64,
    /// How often a proposal pays for the basin scan.
    ///
    /// One is every proposal: the biased Metropolis difference and the
    /// deposit. A larger stride still checks every downhill proposal and
    /// every accepted step exactly, and one proposal in `basin_stride`
    /// even when the bare energy rose. The others are decided on the
    /// bare energy and do not touch the index. Lennard-Jones and TIP4P
    /// keep one, so their evaluation counts stay.
    #[serde(skip_serializing_if = "is_one")]
    pub basin_stride: usize,
    /// Distance below which two states are the same basin.
    ///
    /// Its units are those of whichever metric keys the bias. Against a sorted
    /// distance spectrum compared by Euclidean distance it is a number in
    /// descriptor space with no physical meaning; against a shape distance it
    /// is a length.
    pub merge_radius: f64,
    /// Kernel width for [`Keying::Triplet`], in the units of the coordinates.
    ///
    /// Ignored by every other keying. Defaults to the Lennard-Jones value; a
    /// potential with a different pair minimum needs it scaled the way
    /// `container` and `min_separation` are.
    pub keying_sigma: f64,
    /// Length scale of the potential, as `r_min / 2^(1/6)`: 1 for
    /// Lennard-Jones. Only the morphology keyings read it, since their
    /// cutoffs sit between the first and second neighbour shells.
    pub morphology_scale: f64,
    /// Design point for the budget-window temperature, as a fraction of the
    /// sphere-model descent boundary. Must lie strictly below two.
    pub theta: f64,
    /// Set the temperature by the budget-window law rather than holding it.
    ///
    /// On a replica ladder the law sets the coldest rung's temperature, read
    /// at the gap of whichever rung is asking, and every rung hops at its
    /// [`Config::ladder_top`] ratio times it. The law's window comes from the
    /// gap and the remaining budget, so it moves by orders of magnitude over a
    /// run; a ladder held at fixed multiples of `temperature` would drift
    /// above and below it, and one left to the law alone would be flat. Each
    /// declined rise reaches the barrier estimate divided by the declining
    /// rung's ratio, so the escape floor asks every rung to clear, at its own
    /// temperature, what it fails to cross, and the larger rises a hot rung
    /// declines do not heat the coldest one.
    pub budget_window: bool,
    /// Choose the move kernel by discounted Thompson allocation.
    pub allocate_moves: bool,
    /// Set the deposit height from the escape gaps the chain observes.
    pub adaptive_height: bool,
    /// Hops a single `run` may take before returning, when set.
    ///
    /// A plain run leaves it unset and stops only when the ledger does. The
    /// replica ladder does not slice with it: every rung runs inside the one
    /// call, and a cap counts the hops of all of them.
    pub max_hops: Option<usize>,
    /// Replicas run on a temperature ladder, with periodic swaps.
    ///
    /// One is the plain chain. Above one, the driver runs a ladder on the one
    /// budget: rung `k` hops at its [`Config::ladder_top`] ratio times the
    /// temperature a single chain would hop at, one rung at a time, each with
    /// its own bias. Every [`Config::swap_period`] hops the active rung offers
    /// to exchange states with the next one up, the hottest with the coldest,
    /// and that rung hops next. The offer is accepted by the bias-exchange
    /// factor that each rung's bias evaluated at both states gives, at the
    /// temperatures the two rungs would hop at from the states they hold, and
    /// the funnel bias, the packing pile and the energy bias every rung shares
    /// weigh in by the difference of the two inverse temperatures. A state
    /// carries its basin and its validation gradient with it from rung to
    /// rung. With equal biases it is the Metropolis exchange of
    /// [`crate::exchange::MetropolisExchange`].
    ///
    /// A rung's temperature is what its acceptance, its own bias's deposits,
    /// the funnel bias's visits and the swap read; proposals keep the move
    /// scale `temperature` sets on every rung, as they do under
    /// [`Config::budget_window`]. The energy bias is built and filled at the
    /// temperature the coldest rung would hop at from the state it holds (see
    /// [`Config::energy_bias`]).
    /// The packing pile deposits at `temperature` itself, as do the deposits
    /// that come with a checkpoint's proposals and remote states, which never
    /// happen on a ladder: the runs that take a checkpoint or a shared bias
    /// refuse one. Under minima hopping, and under the flat-histogram rule
    /// once its window exists, a hop is accepted without a temperature, so
    /// there the ratio reaches only the swap and the bias terms. The swap
    /// exchanges the weight the acceptance applies: the flat-histogram cost
    /// cancels from it (see [`Config::flat_histogram`]), and minima hopping,
    /// whose threshold has no weight, swaps by the Metropolis factor. Delayed
    /// acceptance applies no one weight, so a ladder refuses it (see
    /// [`Config::delayed_acceptance`]).
    ///
    /// This is the standard non-local mechanism for a multi-funnel landscape
    /// and the measurements here say why it is the right one to reach for: no
    /// single move from the plateau reaches anything lower, so a cold chain
    /// cannot leave it, while a hot chain crosses freely and finds nothing
    /// precise. A swap moves a hot chain's crossing down to a cold chain that
    /// can polish it, which neither temperature achieves alone.
    pub replicas: usize,
    /// Hops between swap attempts.
    pub swap_period: usize,
    /// Drive the escape scale and the acceptance threshold from the history,
    /// after Goedecker's minima hopping, instead of a Metropolis temperature.
    ///
    /// Revisiting a known minimum makes the *next escape* harder rather than
    /// the *current basin* less attractive, which is a different use of the
    /// same history the bias keeps. The transition region between funnels is
    /// left crossable, which Goedecker argues is why flooding it is the wrong
    /// response to a revisit.
    ///
    /// This is the scaled-move form: the escape scale multiplies the move
    /// amplitude and the acceptance threshold replaces Metropolis. Soft-mode
    /// climbs are *not* taken every hop under this flag; they are the separate
    /// [`Config::escape_on_stall`] path. Measured: activating every hop under a
    /// gradient cost ~687 charged evaluations per hop on LJ38 and bought 291
    /// hops from 200k, which is not a search. The controller and the climb are
    /// complementary and must stay separable.
    pub minima_hopping: bool,
    /// Under [`Config::minima_hopping`], propose by Goedecker's escape: a
    /// short constant-energy (NVE) trajectory launched with kinetic energy
    /// [`Config::md_escape_kinetic`] times the controller's escape scale,
    /// stopped after two potential-energy minima along the path, then
    /// quenched like any trial. Every MD step charges an energy and a
    /// gradient. Off, the controller scales the ordinary kick instead.
    ///
    /// The trajectory is compiled with the `rgsaddle` feature. Without it
    /// the run stops and [`super::Outcome::nve_unavailable`] is set. The
    /// library kick is not substituted for the escape.
    pub md_escape: bool,
    /// Time step of the escape trajectory in the run's reduced units.
    pub md_escape_dt: f64,
    /// Kinetic energy per unit escape scale, in the objective's units.
    pub md_escape_kinetic: f64,
    /// Potential-energy minima along the trajectory before it stops
    /// (Goedecker's mdmin); two is his default, more travels further.
    pub md_escape_minima: usize,
    /// Cap on integration steps per escape.
    pub md_escape_max_steps: usize,
    /// Velocity-softening probes before the escape (Goedecker's softening):
    /// each probe costs one evaluation and turns the initial velocity toward
    /// the soft modes, which is what carries the trajectory out of the well
    /// instead of into hard vibrations. Zero is no softening.
    pub md_escape_soften: usize,
    /// Lanczos steps for the soft-mode escape.
    ///
    /// Each costs two gradient evaluations, charged. Eight resolves the softest
    /// mode of a cluster well enough to displace along, against about forty
    /// charged evaluations for the relaxation that follows.
    pub escape_lanczos_steps: usize,
    /// Finite-difference step for the Hessian-vector product.
    pub escape_epsilon: f64,
    /// Distance moved along the softest mode per climbing step.
    pub escape_amplitude: f64,
    /// Push past the saddle, in units of the climbing step, before the
    /// feedback scale multiplies it.
    pub escape_overshoot: f64,
    /// Climbing steps before a climb is abandoned.
    pub escape_max_climb: usize,
    /// Climb out of the basin when the chain stops improving.
    ///
    /// The escape and the plain chain have opposite economics and this is how
    /// they are combined. A climb is a guaranteed way out of a funnel and costs
    /// 637 charged evaluations against 30 for an ordinary hop, so running one
    /// every hop buys 471 hops where the plain chain buys a hundred thousand
    /// and loses LJ38 outright. Running one only when the chain has stopped
    /// improving costs a few per cent and supplies the one thing a biased
    /// random walk has no mechanism for: leaving a funnel on purpose.
    pub escape_on_stall: bool,
    /// Retry a call-clock leave immediately when no escape candidate exists.
    ///
    /// Off preserves the original clock: an attempted leave consumes its
    /// plateau window. On, only a leave that actually runs consumes it.
    #[serde(skip_serializing_if = "is_false")]
    pub retry_noop_stall_leave: bool,
    /// Start call-clock leaves from the recorded best instead of the walker.
    ///
    /// The call clock is armed by that record, while the live walker may have
    /// accepted an uphill hop into another basin. Off preserves the original
    /// live-state activation target.
    #[serde(skip_serializing_if = "is_false")]
    pub align_directed_stall_source: bool,
    /// Leave a stalled basin back through the door the chain came in.
    ///
    /// The screen state of the accepted trial that entered the current basin
    /// is an evaluated waypoint of the descent, partway down from the ridge.
    /// Restarting from it with an outward push costs only the requench,
    /// against 637 evaluations for a Lanczos climb, and starts from a point
    /// the landscape has already priced. Without a recorded entry the trail
    /// arm is a no-op; the climb is a separate arm of the stall allocator.
    pub trail_on_stall: bool,
    /// Smallest number of hops without improvement before a climb is
    /// triggered.
    ///
    /// A floor, not the trigger. The trigger is
    /// `escape_stall_factor` times the longest quiet stretch this chain has
    /// already survived, so a climb fires only when the chain is stuck longer
    /// than it has ever been stuck before.
    ///
    /// A fixed patience cannot be set. Traced on 75 points, the runs that
    /// succeed cross at 42 and 55 per cent of the way in, after 1500 to 1900
    /// basins, and go tens of thousands of hops between improvements on the
    /// way. A patience of 400 fires about 180 climbs into that and the chain
    /// never accumulates: the arm scored 2 seeds in 8 against 9 in 16 without
    /// it.
    pub escape_stall_patience: usize,
    /// Multiple of the longest quiet stretch so far that counts as stuck.
    pub escape_stall_factor: f64,
    /// Track the funnel partition the search's own transitions imply.
    ///
    /// A stall is currently detected from energy: so many hops without a new
    /// best. That conflates two situations a search should treat differently, a
    /// chain polishing inside a region it can leave, and a chain that cannot
    /// leave at all. The transition graph tells them apart: when the accepted
    /// hops split into two parts with few edges between them and the chain sits
    /// in one, that is a funnel and not slow progress.
    ///
    /// Steer with spectral (Fiedler) well-tempered bias on the hop graph.
    ///
    /// When true, accepted hops build a transition graph on basin identity
    /// (the same fingerprint as the per-basin bias; with `ira` and
    /// [`Keying::Canonical`] that identity is IRA, not SortedPairs). The
    /// second eigenvector of the normalised Laplacian is the continuous CV
    /// for an extra well-tempered bias ([`crate::spectral::SpectralBias`]).
    /// That is the algorithm: identity supplies resolution, the spectrum
    /// supplies the funnel coordinate — no hand-chosen Q4. Refits cost an
    /// eigendecomposition of a matrix the size of the basin count, on a
    /// schedule ([`Config::funnel_period`]). See [`crate::funnel_spectral`]
    /// and [`crate::spectral`].
    pub track_funnels: bool,
    /// Accepted hops between Laplacian refits / Fiedler updates.
    pub funnel_period: usize,
    /// Symmetrise onto the symmetry the structure nearly has, on a stall.
    ///
    /// Oakley, Johnston and Wales report the mean first encounter time for the
    /// 98-point cluster, whose global minimum is tetrahedral, improving by more
    /// than seventyfold under a scheme of this kind. That is the case this
    /// driver is weakest on: 3 seeds in 8 at twelve million evaluations against
    /// 8 in 8 at 75 points.
    ///
    /// Applied when the chain is stuck rather than as an allocator arm, because
    /// it is not a perturbation competing with the others. It either finds an
    /// approximate symmetry and lands the structure on it, or finds none and
    /// leaves the chain alone. See [`crate::symmetrise`].
    pub symmetrise_on_stall: bool,
    /// Add the detected point-group symmetrisation as an ordinary proposal
    /// arm ([`ClusterMove::PointSymmetrise`]) to whatever move library is
    /// selected.
    ///
    /// The published scheme runs on every step, not on a stall: a nearly
    /// symmetric minimum met anywhere in the walk is pushed onto its symmetry
    /// and quenched while the chain is still there.
    pub point_symmetrise: bool,
    /// Core symmetrisation once per newly entered basin, after Oakley,
    /// Johnston and Wales: when an accepted hop lands in a basin the chain
    /// was not in, the innermost [`Config::symmetrise_core_fraction`] of the
    /// points is pushed onto its approximate point group, the result is
    /// quenched, and the quench is offered to the acceptance rule. One
    /// attempt per new basin, so a chain sitting still never pays twice.
    pub point_symmetrise_on_new: bool,
    /// Whole-cluster orbit completion under the core's point group on
    /// entering a new basin (Oakley, Johnston and Wales 2013, the scheme
    /// they report as productive on 98 points): every atom is placed on
    /// the group's site set, surface atoms onto empty orbit positions, then
    /// quenched and offered to the acceptance rule. With
    /// [`Config::point_symmetrise_on_new`] both are attempted, core first.
    pub orbit_complete_on_new: bool,
    /// Offer orbit completion as an allocator arm
    /// ([`ClusterMove::OrbitComplete`]) when
    /// [`Config::orbit_complete_on_new`] is off.
    ///
    /// The event form completes every new basin and pays for every
    /// completion. The arm is drawn by the move allocator and keeps its
    /// share only while the depth it reaches pays for it. Absent from the
    /// resolved JSON while off.
    #[serde(skip_serializing_if = "is_false")]
    pub orbit_arm: bool,
    /// Which core an orbit completion reads its point group from. No
    /// preset leaves the fraction core; [`Config::with_dual_orbit_core`]
    /// opts in to both. Fraction is omitted from the resolved JSON, so a
    /// config that never sets this resolves as it did before the field.
    /// Core symmetrisation keeps the fraction core whatever this is.
    #[serde(skip_serializing_if = "OrbitCore::is_fraction")]
    pub orbit_core: OrbitCore,
    /// Surface hops from each new lowest structure: every least-bound atom
    /// is tried on every vacant hollow site where it keeps its neighbour
    /// count ([`crate::packing::surface_hops`]), and each is quenched. The
    /// lowest product is taken when it is below the structure it came from,
    /// and the hops repeat from it. Neighbours are pairs inside
    /// [`crate::soap::contact_cutoff`] at [`Config::length_scale`].
    #[serde(skip_serializing_if = "is_false")]
    pub surface_hop_on_best: bool,
    /// Add the population-repulsion SOAP step ([`ClusterMove::SoapRepel`])
    /// as a proposal arm.
    pub soap_repel: bool,
    /// Filter a heard structure by this chain's biased energy difference.
    /// This unilateral relocation heuristic does not certify equilibrium
    /// sampling or the product-ensemble balance of a paired replica swap.
    pub exchange_metropolis: bool,
    /// Most bias deposits paid per certified quench on behalf of other
    /// chains' visits to the reached minimum, when the run has a minimum
    /// history. Zero leaves the history informational. Only the default
    /// acceptance rule uses it; [`Config::minima_hopping`] feeds the same
    /// counts to its escape controller instead.
    pub shared_deposits: usize,
    /// Whether shared-history visit counts drive escape and acceptance.
    ///
    /// Tabu is the hist75 loss. Recognition keeps walks on their own standing.
    pub shared_visit_policy: crate::methods::minima_hopping::SharedVisitPolicy,
    /// Basin hopping with occasional jumping: on stagnation, a short walk of
    /// unquenched, unconditionally accepted collective displacements, then a
    /// quench.
    pub jump_on_stall: bool,
    /// Hops without improvement before a jump (and between jumps).
    pub jump_patience: usize,
    /// Displacements in one jump.
    pub jump_steps: usize,
    /// Half-width of each displacement, in length units.
    pub jump_step: f64,
    /// Fraction of points, by distance from the centroid, that count as the
    /// core for [`Config::point_symmetrise_on_new`].
    pub symmetrise_core_fraction: f64,
    /// Symmetrise after every accepted hop, not only on entering a new basin.
    pub point_symmetrise_every_accept: bool,
    /// Published continuous-symmetry move, independent of stall detection.
    ///
    /// This is distinct from [`Config::symmetrise_on_stall`]. The
    /// continuous-symmetry construction solves a global atom assignment for
    /// each group image and quenches the averaged geometry on a fixed
    /// schedule. `C_i` has no orientation search. [`ContinuousSymmetry::Measure`]
    /// is the Oakley, Johnston and Wales continuous symmetry measure over
    /// `C_i`, `C_5`, and `D_5h`, with orientations taken from the inertia
    /// tensor. With [`Config::detected_symmetry`] on, it is the measure over
    /// the operations detected on the incumbent that keep every atom within
    /// its equivalence class, projected in the input frame
    /// ([`crate::csm::propose_for`]).
    pub continuous_symmetry: ContinuousSymmetry,
    /// Project onto detected symmetry operations rather than the fixed
    /// fivefold/inversion template library, and scan all orders the point
    /// count can hold rather than `[2, 3, 4, 5, 6]`.
    #[serde(skip_serializing_if = "is_false")]
    pub detected_symmetry: bool,
    /// Largest deviation at which an approximate symmetry is worth using.
    pub symmetry_tolerance: f64,
    /// Coordinate-space radius used to merge points after symmetrisation.
    pub symmetry_merge_radius: f64,
    /// Hops without improvement before a symmetrisation is considered.
    ///
    /// Separate from the escape patience because the two answer different
    /// questions: an escape is for a chain that cannot leave, this is for a
    /// chain that has stopped finding anything and may be near a symmetric
    /// answer without being on it.
    pub symmetrise_patience: usize,
    /// Wales and Doye's angular move, applied when a point is loose.
    ///
    /// "If the highest pair energy rose above a fraction R of the lowest pair
    /// energy then an angular move was employed for the atom in question with
    /// all other atoms fixed" (J. Phys. Chem. A 101, 5111). This is the move
    /// their unbiased search uses to reach the decahedral minima at 75 and 102
    /// points, and it is not in this crate's library: the nearest thing,
    /// surface relocation, picks the least-coordinated point rather than the
    /// worst-bound one and places it near the surface rather than at the far
    /// edge.
    ///
    /// It replaces the allocator's choice on the steps where it fires, rather
    /// than being one arm among many, because the criterion decides when it is
    /// the right move.
    pub angular_moves: bool,
    /// Acceptance rate the pair-energy ratio is tuned to.
    ///
    /// "R was adjusted to give an acceptance ratio for angular moves of 0.5 and
    /// generally converged to between 0.40 and 0.44."
    pub angular_target: f64,
    /// Which descriptor basins are keyed on.
    ///
    /// Takes precedence over `shape_keyed`, which stays for callers that only
    /// need the two-way choice.
    pub keying: Keying,
    /// Choose the move from where the chain is standing.
    ///
    /// The allocator learns one success rate per move, which is the right model
    /// when a move has a rate and the wrong one when it has a precondition. The
    /// angular move is the clear case: it is not applied at a frequency, it is
    /// applied when a point crosses a pair-energy criterion, and a rate learned
    /// across the times it was and was not appropriate describes no situation
    /// the chain is ever in. See [`crate::contextual`].
    pub contextual_moves: bool,
    /// Rate at which the contextual allocator picks uniformly regardless.
    pub contextual_floor: f64,
    /// Decide whether to finish a relaxation from a posterior rather than
    /// from a fixed margin.
    ///
    /// The margin screen is the one mechanism here measured to be worth having,
    /// at 13 seeds in 24 against 2 in 8 without it, and what it does is spend
    /// numerical effort where it is likely to pay. That is a decision under
    /// uncertainty about a quantity not yet computed, and a constant is a poor
    /// way to make it. See [`crate::screen`].
    pub bayes_screen: bool,
    /// Accept against the density of minima rather than against the energy.
    ///
    /// The Metropolis rule targets `g(E~) exp(-E~ / T)` in quenched energy, and
    /// on a multi-funnel landscape `g` decides the outcome: the chain sits in
    /// whichever funnel holds the most minima. Weighting by `1 / g` makes the
    /// sampled energy histogram flat, so the deep and rare energies get the
    /// same share of the run as the shallow and abundant ones. See
    /// [`crate::dos`].
    ///
    /// On a replica ladder every rung reads the one cost and none divides it
    /// by its temperature, so the rungs' acceptance differs only in how it
    /// weighs the biases, and a swap is accepted on the biases alone: the cost
    /// cancels from the factor and takes the energies with it. The first sweep,
    /// before the cost exists, swaps by the Metropolis factor without the
    /// energy bias, which that sweep does not read. Every rung feeds the
    /// window and its sweeps unless [`Config::statistical_temperature`] is on
    /// as well, when only the rungs at ratio one do and the sweeps come about
    /// `R` times further apart on a ladder of `R` rungs.
    pub flat_histogram: bool,
    /// Trials between weight refreshes. The weight is frozen across a sweep so
    /// each sweep is an exact chain for its own target rather than an adaptive
    /// one whose invariance has to be argued.
    pub flat_sweep: usize,
    /// Quantile of a sweep's visited energies that sets the cut below which the
    /// target is flat. Lower is greedier: the flat region shrinks toward the
    /// deepest energies the chain has reached.
    pub flat_quantile: f64,
    /// Take the temperature from the entropy's own slope rather than from a
    /// constant.
    ///
    /// The Metropolis rule and the basin bias both measure well and both stand;
    /// what this replaces is the one hand-set number they sit on. See
    /// [`crate::dos::DensityOfStates::temperature`].
    ///
    /// On a replica ladder the estimate, clamped to its band around
    /// `temperature`, is the coldest rung's temperature and every rung hops at
    /// its [`Config::ladder_top`] ratio times it, so each rung's band sits
    /// around its own ladder temperature. The estimate is the temperature at
    /// which a chain at that energy is just mobile, which is the coldest rung's
    /// job; the ratio keeps the hotter rungs that many times above it. Clamping
    /// every rung to the one band instead would cut the top of the ladder off
    /// wherever the estimate runs high.
    ///
    /// Only the rungs at ratio one feed the density of states the estimate is
    /// read from, which is the coldest rung alone unless the ladder is flat,
    /// and with [`Config::flat_histogram`] on as well the flat-histogram window
    /// and its sweeps come from that rung alone too. A hotter rung stands with
    /// another weight than the one the estimator fits, so its counts would
    /// bias the estimate; measured on LJ13, they heated every rung. The cost
    /// is evidence: on a ladder of `R` rungs taking turns the density of states
    /// records one hop in `R`, so the estimate learns about `R` times slower
    /// and first takes over after about `R` times [`Config::flat_sweep`] hops,
    /// at hop 750 rather than 400 on two rungs at the default sweep.
    pub statistical_temperature: bool,
    /// Deposit a well-tempered bias in quenched energy.
    ///
    /// The per-basin bias fills the basin the chain stands in, and the trap is
    /// a funnel holding exponentially many basins. Energy separates the funnel
    /// where a coordinate length cannot. All scales come from the run's own
    /// quenched-energy distribution. See [`crate::dos::EnergyBias`].
    ///
    /// On a replica ladder the bias is one function every rung reads over its
    /// own temperature. Its tempering factor and its deposits read the
    /// temperature the coldest rung would hop at from the state it holds, so
    /// neither depends on which rung fills the first sample or deposits, and
    /// `(gamma - 1) T` is the sample's spread at the temperature the sample
    /// was filled at.
    pub energy_bias: bool,
    /// Reward move arms by the depth they reach, not by acceptance.
    ///
    /// See [`crate::allocate::DepthAllocator`].
    pub depth_reward: bool,
    /// Which rule picks the move arm.
    ///
    /// [`ArmSelection::Posterior`] is the historical rule and the paper
    /// preset: the Normal-Gamma depth posterior when [`Config::depth_reward`]
    /// is on, otherwise the floored Thompson allocator when
    /// [`Config::allocate_moves`] is on, otherwise a uniform draw.
    /// [`ArmSelection::Uniform`] draws an arm uniformly and does not consult
    /// that posterior. Rewards, screens, and the move library stay as they are.
    #[serde(skip_serializing_if = "arm_selection_is_posterior")]
    pub arm_selection: ArmSelection,
    /// Reward the move allocator only for accepted hops that land in a new
    /// basin, not for accepted returns.
    ///
    /// With acceptance as the reward, an arm whose proposals quench back
    /// into the incumbent is rewarded every time: measured on 75 points,
    /// symmetrisation arms took over half the draws at 60 to 77 per cent
    /// acceptance while contributing no crossing. Novelty is the quantity a
    /// search wants from a proposal arm and it is free: the return screen
    /// already says whether a trial came home.
    pub novel_reward: bool,
    /// Perturb in the soft subspace of the incumbent's own curvature.
    ///
    /// An isotropic step in `3n` dimensions puts nearly all of its norm on
    /// stiff directions, and the quench relaxes those components straight back
    /// into the basin they came from: only the projection onto the
    /// low-curvature subspace survives. Confining the draw to that subspace
    /// with per-mode thermal amplitudes is the local Gaussian `N(0, T H^{-1})`
    /// truncated to the modes that carry displacement at `T`, computed
    /// matrix-free by shifted Lanczos and charged to the ledger like any other
    /// work. Nothing here mentions a morphology: the subspace is the
    /// structure's own.
    pub soft_perturb: bool,
    /// Soft modes kept in the subspace.
    pub soft_modes: usize,
    /// Lanczos steps per subspace computation.
    pub soft_steps: usize,
    /// Perturb from a covariance learned from this run's accepted moves.
    ///
    /// The soft-subspace arm computes the directions that matter from the
    /// Hessian and pays charged evaluations for them. This arm learns the same
    /// object free: accepted minimum-to-minimum displacements concentrate in
    /// the directions basins actually connect along, so their shrunk empirical
    /// covariance, `(1 - gamma) sigma0^2 I + gamma S`, is a proposal fitted to
    /// the run's own successes. Shrinkage toward isotropy covers the cold
    /// start, and the weight ramps with evidence, which is the Ledoit-Wolf
    /// compromise rather than a schedule. Sampling needs no factorisation:
    /// `sqrt(1-gamma) sigma0 z0 + sqrt(gamma/m) sum z_i d_i` has exactly the
    /// mixture covariance. Nothing morphological enters; the buffer is this
    /// run's history.
    pub cov_perturb: bool,
    /// Stage the quench: settle the moved atoms in the frozen environment
    /// before the screening relaxation.
    ///
    /// The measured-productive moves displace one to three atoms while every
    /// trial pays a full-system screen. A k-atom settle costs k of the
    /// n(n-1)/2 pair rows per evaluation, charged fractionally through
    /// [`Ledger::charge_frac`], so the cheap stage absorbs the descent the
    /// full screen would otherwise spend whole evaluations on.
    pub staged_quench: bool,
    /// Descent steps in the settle stage.
    pub settle_iters: usize,
    /// Inter-group contact cutoff for the molecular library.
    pub group_cutoff: f64,
    /// Bonding cutoff below which two atoms are one molecule, for deriving
    /// the groups from the structure's own connectivity each hop. Used only
    /// when no species are declared; with species the bond-matrix rule over
    /// covalent radii replaces it.
    pub covalent_cutoff: f64,
    /// Atomic numbers, one per point. With these set the connectivity uses
    /// the species-aware bond matrix, which a single length cannot replace on
    /// a system holding more than one element.
    pub species: Option<Vec<u32>>,
    /// Lennard-Jones diameter of each point, parallel to [`Config::species`].
    ///
    /// Absent on every stock preset, so a resolved preset omits the field.
    /// [`Config::with_species`] sets it for a binary cluster. The swap move
    /// uses the diameters to put large atoms outside the small-atom shell.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub species_sigma: Option<Vec<f64>>,
    /// Bond-matrix tolerance on the covalent radii sum.
    ///
    /// On a non-reactive covalent library the cluster quench also holds each
    /// L-BFGS trial inside this factor, so an empty memory does not open with
    /// a one-unit step that stretches a declared bond past the check.
    pub bond_tolerance: f64,
    /// Frozen mask, one flag per point. A frozen point is environment: groups
    /// made entirely of frozen points never enter the move library, and the
    /// structure is not recentred or contained, since the frozen frame IS the
    /// frame. The caller's objective is expected to return zero force on
    /// frozen points so the quench leaves them where they stand.
    pub frozen: Option<Vec<bool>>,
    /// Dynamic active region: seed atoms and the number of bond-matrix
    /// neighbour shells around them that stay mobile, recomputed from the
    /// current structure each hop. Everything outside the region is treated
    /// as frozen for that hop, so the mobile patch follows the seeds.
    /// Requires `species`.
    pub active_region: Option<(Vec<usize>, usize)>,
    /// Trials relaxed regardless of the posterior, to keep the model's training
    /// set from being censored by the rule it trains.
    pub bayes_exploration: f64,
    /// Posterior probability of improvement above which a trial is relaxed.
    pub bayes_threshold: f64,
    /// Observations before the posterior is consulted at all.
    pub bayes_warmup: usize,
    /// Forbid the funnel the chain is stuck in, rather than making it
    /// expensive.
    ///
    /// Wales and Doye record the lockout directly: once the lowest icosahedral
    /// minimum is reached at 75 points, the decahedron is never found later in
    /// that run. Two responses were measured here and both failed. A
    /// well-tempered bias raises the potential where the chain has been, and
    /// runs that fail register as many basins as runs that succeed, so the
    /// filling is not what decides it. Restarting the walker from a random
    /// configuration failed too, nineteen times per run: a random start
    /// descends into the icosahedral funnel again because that funnel's basin
    /// of attraction is far wider. The lockout is entropic and a soft
    /// penalty cannot outrun it.
    ///
    /// This rejects outright. Structures within the merge radius of a
    /// quarantined one are refused whatever their energy, so the chain cannot
    /// return to a funnel it has been declared stuck in. The ledger still
    /// records them, so a quarantine that turns out to cover the answer costs
    /// the search nothing it had already found.
    pub tabu_on_stall: bool,
    /// Quarantined structures held at once, oldest dropped first.
    /// Zero holds none.
    pub tabu_capacity: usize,
    /// How a distance-keyed stall is counted in
    /// [`Outcome::tabu`](super::Outcome::tabu).
    ///
    /// [`StallCount::EmptyFunnel`] is the default.
    /// Under that default, distance keying leaves the funnel list empty and
    /// counts the shelf.
    /// [`StallCount::Union`] counts the shelf plus any funnel the merge radius
    /// misses.
    /// [`StallCount::Longer`] counts the longer of the two lists.
    /// [`StallCount::Step`] counts the shelf plus any funnel the escape step
    /// misses.
    /// Union, Longer and Step keep both refusal lists.
    /// Under distance keying, their funnel refusal also holds on a skipped
    /// basin scan.
    /// Any keying other than distances adds the two lengths.
    /// [`StallCount`] describes each choice, including an unusable radius or
    /// step.
    ///
    /// Absent from the resolved JSON at the default, so a preset digest from
    /// before this field is unchanged.
    #[serde(skip_serializing_if = "stall_count_is_empty_funnel")]
    pub stall_count: StallCount,
    /// What a climb with no gradient does in a stall draw beside another arm.
    ///
    /// A call plateau uses this choice only under [`PlateauClimb::Follow`].
    /// [`GradientFreeClimb::Fallthrough`] is the default. A lone climb
    /// still clears the stall clock. Absent from the resolved JSON at the
    /// default, so a preset digest from before this field is unchanged.
    #[serde(skip_serializing_if = "gradient_free_climb_is_fallthrough")]
    pub gradient_free_climb: GradientFreeClimb,
    /// Whether a call-plateau leave follows [`Config::gradient_free_climb`].
    ///
    /// [`PlateauClimb::Directed`] is the default and keeps the directed
    /// leave.
    /// Beside an armed cap, Directed keeps the climb in the leave draw.
    /// [`PlateauClimb::Follow`] uses the climb choice on that leave.
    /// Absent from the resolved JSON at the default, so a preset digest
    /// from before this field is unchanged.
    #[serde(skip_serializing_if = "plateau_climb_is_directed")]
    pub plateau_climb: PlateauClimb,
    /// Restart the walker from a fresh configuration on a stall, keeping the
    /// bias.
    ///
    /// What is stuck is the walker, not the landscape memory. Traced at 75
    /// points, a run that fails stops improving at 2 to 26 per cent of the way
    /// in and spends the rest inside the icosahedral funnel, while the runs
    /// that succeed cross at 42 to 91 per cent; so a chain that has not crossed
    /// early is unlikely to, and the thing worth keeping from its remaining
    /// budget is what it has already filled in.
    ///
    /// Different from the climb, which moves the walker a short way and leaves
    /// it in the same funnel, and from a bank, which splits the budget. This
    /// spends nothing and discards nothing: the bias the old chain built is
    /// what steers the new one away from where the old one was.
    pub restart_on_stall: bool,
    /// Charged calls without a new best before a stalled chain restarts
    /// from a fresh random cluster.
    pub restart_patience: usize,
    /// Set the merge radius from how far an accepted hop actually reaches.
    ///
    /// A radius chosen by hand does not transfer: one calibrated at 38 points
    /// is wrong at 75, and one calibrated in a sorted-distance spectrum is
    /// wrong in a shape metric. Two structures are the same basin when a single
    /// accepted hop can carry the chain between them, and the search reports
    /// that step length for free. See [`crate::calibrate`].
    pub calibrate_radius: bool,
    /// Quantile of the accepted-hop step length the radius tracks.
    pub calibrate_quantile: f64,
    /// Accepted hops required before the calibrated radius is used.
    pub calibrate_warmup: u64,
    /// Scale the deposit height with rung temperature.
    ///
    /// A bias pushes a chain out of where it sits and a low temperature keeps
    /// it in, so a cold rung carrying a full bias is evicted from good basins
    /// and cannot return. Measured on LJ75 with every rung hopping at
    /// `temperature`, that inverted the ladder: the coldest rung held -391.3
    /// while the hottest held -396.0, where a working ladder has the deepest
    /// structure at the cold end. With each rung at its own temperature a
    /// deposit of height `h` weighs `h / T_k` in the acceptance, so one height
    /// on every rung pushes the coldest [`Config::ladder_top`] times as hard
    /// as the hottest.
    ///
    /// Scaling the height by the rung's temperature ratio makes `h_k / T_k`
    /// the same on every rung: the hottest carries the configured height and
    /// the coldest a `1 / ladder_top` share, so no rung is pushed out of good
    /// basins harder than another and the coldest can polish while the hottest
    /// crosses. The swap then moves a crossing down to a chain that can refine
    /// it, which is the division of labour the ladder exists for.
    pub bias_by_rung: bool,
    /// Hottest rung's temperature as a multiple of the coldest's.
    ///
    /// Rung `k` of `R` hops at `ladder_top^(k/(R-1))` times the temperature a
    /// single chain would hop at: `temperature`, or the adaptive one under
    /// [`Config::budget_window`] or [`Config::statistical_temperature`].
    pub ladder_top: f64,
    /// Which pairs a swap offers, and where the rungs sit; see [`LadderMode`].
    pub ladder_mode: LadderMode,
    /// Sweeps between ladder adaptations under [`LadderMode::NonReversible`].
    pub ladder_window: usize,
    /// Hops the cold rung runs before the ladder is built from its energy
    /// fluctuation, under [`LadderMode::NonReversible`].
    pub ladder_pilot: usize,
    /// Swap acceptance the adapted ladder is placed and held at.
    pub ladder_target_accept: f64,
    /// Abandon a trial whose short relaxation is heading back to the current
    /// basin, before paying for the full one.
    ///
    /// The energy screen passes a returning trial, because a perturbation that
    /// falls straight back carries the incumbent's energy and looks like a
    /// success. Near a deep minimum roughly nineteen proposals in twenty
    /// return, so most of the budget buys relaxations into the basin the chain
    /// already occupies. Measured on the shape distance after a partial
    /// relaxation, returns and escapes separate cleanly: 0.160 against 1.846
    /// with 97 per cent of pairs ordered correctly at thirty iterations.
    pub return_screen: bool,
    /// SOAP hop uses the 555→421 / fcc-prototype oracle. Off (recommended)
    /// is the observed-cloud residual `2p − μ`.
    pub soap_class_residual: bool,
    /// Molecular constraint mode for the SOAP proposal. Recommended uses the
    /// flexible Cartesian pullback; `Off` removes the arm for the control.
    pub soap_mode: SoapProposalMode,
    /// Extra relaxation steps on a returning trial when `return_screen` is on.
    ///
    /// Zero (the recommended default) skips the full quench entirely, which is
    /// how a hop opts out of return polish. A positive value finishes every
    /// returning trial in that hop at a fraction of `relax_steps` so a
    /// near-incumbent that is actually a new isomer can still settle.
    pub return_polish: usize,
    /// Ledger spend that must be reached before `return_polish` fires.
    ///
    /// Zero polishes every returning trial. A positive value keeps the first
    /// part of the hop as skip-return and only finishes returns after that
    /// many charged evaluations, so one chain can cover both the ico GM and
    /// the later Marks funnel.
    pub return_polish_after: usize,
    /// Attempt a multi-step path between funnels when hopping stalls.
    ///
    /// Basin hopping searches to depth one, and from the structure a 75-point
    /// search settles into none of 1800 single moves reaches anything lower. A
    /// path relaxes images between the current structure and a structurally
    /// different archive member, so the corridor between two funnels is
    /// examined rather than jumped.
    pub path_on_stall: bool,
    /// Hops without improvement before a path is attempted.
    pub stall_patience: usize,
    /// Images relaxed along a path.
    pub path_images: usize,
    /// Anneal the merge radius from wide to narrow across the budget.
    ///
    /// The threshold that decides when two structures are one basin is a
    /// temperature rather than a setting, and the only published method that
    /// solves the hard cluster sizes reliably anneals it. Held fixed, it is the
    /// quantity three separate calibrations here failed to pin down.
    pub anneal_diversity: bool,
    /// Fivefold SOAP proposal. On in the paper preset.
    #[serde(skip_serializing_if = "is_true")]
    pub prior_soap: bool,
    /// Plane cap and slab moves, a temperature taken from the
    /// population's energy spread, and a fingerprint taboo.
    ///
    /// Off in the paper preset, so a default chain draws the same calls.
    /// The move does not name a packing or a composition.
    #[serde(skip_serializing_if = "is_false")]
    pub general_collective: bool,
    /// A cap turn about a local symmetry axis as one more stall response.
    ///
    /// On a stall the learned stall allocator can draw it beside the trail,
    /// the climb and the restart, and on a call-plateau leave a second
    /// allocator draws it against the climb.
    /// [`PlateauClimb::Follow`] can move that leave to the stall allocator.
    /// The incumbent's cap is turned,
    /// quenched and taken whatever its energy. The axis, its order and the cap
    /// come from the structure, see [`crate::cap_twist`]. Off in the paper
    /// preset, so a default chain draws the same calls. Unlabeled atomic
    /// chains only.
    #[serde(skip_serializing_if = "is_false")]
    pub cap_twist: bool,
    /// Exchange descent after every full quench of a labeled cluster.
    ///
    /// Unlike pairs are exchanged on the quenched geometry in a drawn
    /// order, each exchange kept when the unrelaxed energy drops, for at
    /// most 96 energy reads; a reordered geometry is quenched again and
    /// the lower of the two is the trial. A geometry is then judged by an
    /// ordering close to its own best rather than by the one the move
    /// left behind. Acts only where the unlike-pair polish does: an atomic
    /// library with two labels. On in the paper preset.
    #[serde(skip_serializing_if = "is_true")]
    pub homotop_descent: bool,
    /// Rank the unlike-pair polish of a new best by unrelaxed energy.
    ///
    /// Every exchange is read once on the new best and only the 48 lowest
    /// are quenched, where the unranked polish quenches up to 800 per
    /// round. Same scope as [`Config::homotop_descent`]. On in the paper
    /// preset.
    #[serde(skip_serializing_if = "is_true")]
    pub homotop_ranked: bool,
    /// Retained so a saved config still parses.
    ///
    /// The acceptance dial sets the temperature of a labeled cluster,
    /// the same rule as a one-species chain. A budget window that ignores
    /// acceptance leaves the chain in the first deep basin. Same scope as
    /// [`Config::homotop_descent`]. On in the paper preset, and not read.
    #[serde(skip_serializing_if = "is_true")]
    pub homotop_window: bool,
    /// A stalled labeled incumbent is reordered from its own packing.
    ///
    /// The smaller label goes on the innermost sites of the incumbent, or
    /// of a step of the walk's moves relaxed under one pair well, and the
    /// ordering is ranked by site energy and refined by quenched
    /// exchanges. It runs when the calls since the last lowest exceed the
    /// calls it took to reach it. A lower ordering is recorded and the walk
    /// stays on its own packing. The walk then runs at least as long as the
    /// reorder did, twice as long after each further try that leaves the
    /// lowest where it was. Same scope as [`Config::homotop_descent`]. Off
    /// in the paper preset.
    #[serde(skip_serializing_if = "is_false")]
    pub homotop_reorder: bool,
    /// Fraction of the starting radius the annealed threshold falls to.
    ///
    /// Bounded below by what basin identity needs, which is not what a
    /// population diversity threshold needs. A merge radius under the distance
    /// a single hop covers, 0.4766 on 75-point minima, stops recognising a
    /// structure already visited: annealing 0.7 down to 0.07 took a run from
    /// 250 basins at 25 revisits to 4423 at 2.6, and the best found from
    /// -396.282 to -394.629.
    pub diversity_floor: f64,
    /// Revisits a basin should take before the accumulated bias clears the
    /// escape gap, when the height is adaptive.
    pub height_revisits: f64,
    /// Key basins on IRA shape distance rather than on the descriptor.
    ///
    /// Measured on LJ38 at 400 thousand charged evaluations: keying on the
    /// descriptor solves 1 seed in 8. The threshold there has to absorb
    /// relabeling and rotation, which is what makes it untransferable between
    /// sizes and what three separate calibrations failed to pin down.
    pub shape_keyed: bool,
    /// How far above the incumbent a screened trial may land and still be
    /// promoted to a full relaxation.
    pub screen_margin: f64,
    /// Whether the energy screen credits a trial with the descent its
    /// screening pass left undone.
    ///
    /// A trial is refused when its partial energy, less the upper decile of
    /// `partial - full` over the last 256 full relaxations, lies more than
    /// [`Config::screen_margin`] above the incumbent. Until eight full
    /// relaxations have been seen the credit is zero and the screen is the
    /// fixed margin. Every eighth refusal is relaxed in full anyway, so the
    /// window samples the trials the screen refuses and not only those it
    /// passes. A fixed margin is in energy units and does not carry between
    /// potentials: on rigid TIP4P10, 256 development starts at 1e6 force
    /// calls, a sweep of the fixed margin from 25 to 50 kJ/mol cut PAR-2
    /// from 78.7e3 to 18.4e3, while LJ38 was flat between 1 and 4 epsilon.
    pub calibrated_screen: bool,
    /// Whether a full relaxation that ends below the incumbent is continued,
    /// [`Config::relax_steps`] at a time and up to eight more times, until it
    /// stops descending.
    ///
    /// Only a converged structure is recorded. On rigid TIP4P20 at 80 steps
    /// a 3e5-call communicating run converged 70 of its 13329 relaxations,
    /// screens included, so at most 70 of its 832 full ones, and a trial
    /// reaching the global basin was rarely recordable.
    pub finish_improving: bool,
    /// Relaxation steps in the screening pass.
    /// Calibrated by sweep on the corrected relaxer, LJ38 at 4e5 charged
    /// evaluations, four seeds each:
    ///
    /// | steps | solved | charged per hop | hops |
    /// |-------|--------|-----------------|------|
    /// | 6     | 0/4    | 11              | 149392 |
    /// | 10    | 0/4    | 16              | 94412 |
    /// | 15    | 1/4    | 21              | 66437 |
    /// | 25    | 4/4    | 33              | 49728 |
    /// | 40    | 4/4    | 47              | 33396 |
    ///
    /// Three times the hops buys nothing when the quench is short. The chain
    /// moves on the transformed landscape, and a screened energy that has not
    /// reached its basin is not a point on it, so a proposal is compared
    /// against the incumbent on a quantity that is not the one being
    /// minimised. 25 is the knee: 40 solves as often and costs 1.4 times as
    /// much per hop, 15 costs less and solves once in four.
    ///
    /// This is the same wall the adaptive screening quench hit from the other
    /// side. There the extrapolated energy was wrong by 1e4 at the step where
    /// its rule fired; here a genuinely shorter quench is simply not enough
    /// quench. Both say the screening pass is the quench rather than overhead
    /// around it.
    pub screen_steps: usize,
    /// Whether the screening pass stops on a decision instead of `screen_steps`.
    ///
    /// The fixed length is where the budget goes: measured on 38 points, 89 to
    /// 92 per cent of charged evaluations were spent screening, against 8 per
    /// cent on the relaxations that screening exists to avoid. Every mechanism
    /// in this crate that tried to change *where* the chain goes was measured
    /// and failed; this one changes what a hop costs, which is the axis the
    /// only successful mechanism so far, the return screen, also moved.
    pub adaptive_screen: bool,
    /// Gradient below which a structure may be recorded as the run's best.
    ///
    /// Loose enough that a genuine minimum passes, since a quenched cluster
    /// comes back near 1e-6, and tight enough to bar a partial quench, which
    /// comes back near 1e-1 or worse.
    pub record_gradient: f64,
    /// Precondition each molecular quench with the covalent bond graph.
    ///
    /// See [`crate::methods::bond_preconditioner`]. Needs
    /// [`Config::species`]; without it the quench is unpreconditioned.
    #[serde(skip_serializing_if = "is_false")]
    pub precondition_bonds: bool,
    /// Quench Cartesian molecules with capped Lindh-preconditioned steps.
    ///
    /// This is an opt-in local solver. It is useful when a cold L-BFGS step
    /// is much longer than a molecular bond and the line search spends an
    /// expensive objective call walking that step back. Non-molecular and
    /// rigid-body coordinate libraries ignore it.
    #[serde(skip_serializing_if = "is_false")]
    pub capped_lindh_quench: bool,
    /// Optimizer of every search quench.
    ///
    /// [`LocalStep::Tric`](crate::methods::tric_opt::LocalStep::Tric) and
    /// [`LocalStep::Auto`](crate::methods::tric_opt::LocalStep::Auto) need
    /// `species` and a Cartesian state with one label per atom; on any other
    /// state the search keeps L-BFGS. Serialized only when it is not L-BFGS,
    /// so the resolved digest of every preset that keeps L-BFGS is unchanged.
    #[serde(skip_serializing_if = "crate::methods::tric_opt::LocalStep::is_lbfgs")]
    pub local_step: crate::methods::tric_opt::LocalStep,
    /// Euclidean-norm tolerance of the geometry the hop reports.
    ///
    /// Zero leaves that geometry at [`Config::record_gradient`]. A positive
    /// value tighter than the record gate reoptimizes the best geometry
    /// once, after the search. Relaxations during the search still stop
    /// at [`Config::record_gradient`]. `WATER_POLISH_EXTERNAL=1` leaves
    /// the pass to the caller, so the default search does not tighten.
    #[serde(skip_serializing_if = "is_non_positive")]
    pub answer_gradient: f64,
    /// Whether every quenched energy is kept, not only the improving ones:
    /// the sample [`crate::tail`] fits an endpoint to. Truncated by
    /// [`Config::screen_margin`], since the full relaxation runs only where
    /// the partial energy sits within the margin of the incumbent.
    pub trace_quenched: bool,
    /// The pair potential is still bound at the second-neighbour distance.
    ///
    /// Set from [`crate::potentials::PairKind::second_neighbour_energy`],
    /// not from the number of atoms. When it is set, the search quenches
    /// one Mackay cap before the walk. Off for Lennard-Jones and for
    /// short-ranged Morse, which keeps those call counts unchanged.
    #[serde(skip_serializing_if = "is_false")]
    pub long_ranged: bool,
    /// Double the Metropolis temperature, and the lattice-exchange
    /// temperature, on each escape plateau. The multiple stops at four.
    /// A new lowest minimum returns it to the preset. The proposal step
    /// stays on [`Config::temperature`].
    ///
    /// Off leaves the walk on the preset trajectory.
    #[serde(skip_serializing_if = "is_false")]
    pub plateau_heat: bool,
    /// Extra relaxation steps for a new best or a later basin visit.
    ///
    /// Screened hopping leaves hops short of a shared census tolerance.
    /// A new best is polished at once. A basin visit waits four times
    /// this many charged spent. That wait ignores branch charges and
    /// observed-basis charges, both added to the last polish spent.
    /// `recommended_with_scales` sets `relax_steps` to 1000 and leaves
    /// this count at 0. The cluster-search example copies `relax_steps`.
    /// Zero disables the polish and leaves the solo behaviour untouched.
    pub polish_records: usize,
    /// Polish the incumbent when a hop improves it.
    ///
    /// Each evaluation is charged on the hop's own ledger, at the component
    /// gradient tolerance, with nothing held back and nothing granted. A
    /// polished point at or below the ledger's stop target ends the search
    /// on that evaluation. The point replaces the incumbent only when it is
    /// lower. Off on every preset, so a resolved preset is unchanged.
    #[serde(skip_serializing_if = "is_false")]
    pub polish_on_improve: bool,
    /// Predictive spread, in units of the temperature, above which the first
    /// stage abstains rather than deciding.
    ///
    /// See [`crate::delayed::Surrogate::predict_at`].
    pub surrogate_tolerance: f64,
    /// Whether acceptance is delayed behind a learned surrogate.
    ///
    /// A first stage decides on a surrogate for the quenched energy, costing
    /// one evaluation and no gradient, and only survivors are quenched; a
    /// second stage subtracts the surrogate difference back out. The composite
    /// step is reversible with respect to the true target for any surrogate,
    /// so a poor one costs acceptance rate rather than correctness. This is
    /// what the screen was reaching for and does not have. See
    /// [`crate::delayed`].
    ///
    /// Needs a single chain: a run with [`Config::replicas`] above one refuses
    /// it before spending anything. A hop the surrogate decides is tested on
    /// the bare quenched energy, while one it abstains on, which is every hop
    /// before its warmup and any whose predictive spread exceeds
    /// [`Config::surrogate_tolerance`], takes the ordinary acceptance with the
    /// biases. A rung under it therefore hops by no one weight, and no swap
    /// factor can balance an exchange between two such rungs.
    pub delayed_acceptance: bool,
    /// Candidates built and scored per growth proposal.
    ///
    /// Costs no charged evaluations, since scoring is structural.
    pub construct_width: usize,
    /// Whether to score the quench extrapolation without acting on it.
    ///
    /// Runs the screening pass to its full length and records what an adaptive
    /// stop would have claimed, which is the only way to separate "the model is
    /// wrong" from "the model is right and the search needs the precision".
    pub probe_screen: bool,
    /// Descent steps before the quench predictor may speak.
    ///
    /// The first steps of a quench from a perturbed cluster are nowhere near
    /// the quadratic region: atoms sit close enough that energies run to 1e5,
    /// and a log-linear fit through three such decrements extrapolates a tail
    /// that has nothing to do with the basin. Measured, a stop at step 4 missed
    /// the full pass by 1.0e4 on a landscape whose minima are 0.5 apart.
    pub quench_warmup: usize,
    /// Standard deviations of separation a verdict needs.
    pub quench_confidence: f64,
    /// Relax a Cartesian trial once, to [`Config::relax_steps`].
    ///
    /// The split screen is a short prefix and then a second relaxation
    /// that starts with an empty Hessian. On the GFN2 hexamer the prefix
    /// still sits hundreds of meV above the basin, so it neither rejects
    /// the hop nor names the minimum. One pass spends the calls on the
    /// descent. Off by default; the water arms turn it on.
    pub quench_once: bool,
    /// Stop once a recorded energy is at or below this value.
    ///
    /// `None`, the default, leaves the budget as the only energy-blind
    /// stop. A finite value is the harness equivalent of GMIN's TARGET:
    /// the search ends at the first recorded minimum that reaches it, and
    /// the walk is not steered before that. The library does not supply
    /// a value; a benchmark that knows its reference passes one in.
    /// Absent from the resolved JSON until it is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_energy: Option<f64>,
    /// Pay the move allocator only for an improvement of the incumbent.
    ///
    /// Off by default: an accepted step still counts. A molecular water
    /// walk accepts nearly every proposal, so that reward keeps an
    /// unproductive arm in the draw. On, the weight follows the
    /// improvement rate, and a stalled chain restarts from a stored
    /// low basin other than the one it is in.
    #[serde(skip_serializing_if = "is_false")]
    pub improvement_rewards: bool,
    /// Relaunch from the incumbent when the chain is this far above it.
    ///
    /// Zero leaves the walk where acceptance put it. A positive gap, in
    /// the objective's energy unit, moves the chain back to the best
    /// recorded minimum before the next proposal once the current
    /// minimum is more than the gap above that best. The water arms set
    /// 0.02 eV, wider than the 4.2 meV hexamer shelf and below the next
    /// family the walk otherwise sits in.
    pub incumbent_gap: f64,
    /// Relaxation steps in the full pass.
    pub relax_steps: usize,
    /// First-phase transform of every relaxation: relax on a compacted
    /// surface first, then on the plain potential from that minimum, judging
    /// the plain energy. `None` relaxes on the plain potential only.
    pub two_phase: Option<crate::methods::two_phase::TwoPhase>,
    /// Reoccupation move: every `reoccupy_interval` charged calls the chain
    /// rebuilds its surface on the lattice grown from its interior with
    /// [`crate::methods::lattice_search::reoccupy`], relaxes the result and
    /// adopts it when it is lower than the current minimum. `None` disables
    /// the move; the lattice settings name the pair form the site energies
    /// are read from.
    #[serde(skip)]
    pub reoccupy: Option<crate::methods::lattice_search::LatticeSearchConfig>,
    /// Charged calls between reoccupation moves.
    pub reoccupy_interval: usize,
    /// Energy-ranked dynamic-lattice exchange as one more proposal arm.
    ///
    /// Off on [`Config::for_cluster`]. [`Config::recommended`] turns it on
    /// for a monoatomic cluster. The arm reads vacant sites off the
    /// current geometry and ranks them by pair energy. It does not move
    /// the least-coordinated atom onto a random surface point.
    ///
    /// The flag also enables the generic packing probe. When it is set, an
    /// atomic, non-rigid, non-frozen search measures the pair minimum and
    /// quenches the generic packings once, at the top of the hop loop after
    /// [`Config::packing_deferral`] times nine hops: hop 36 by default, and
    /// at most one hop below [`Config::max_hops`] when the walk is capped.
    /// Every call of the probe is charged to the ledger. Turning the flag off
    /// removes the lattice arm and the probe together. Set
    /// [`Config::suppress_generic_packings`] to keep the arm without the
    /// probe.
    pub energy_lattice: bool,
    /// Hops the walk makes for each unit of the generic packing probe
    /// before the probe is offered.
    ///
    /// The probe quenches eight structures, seven and the axial one, about
    /// one hop each. It first measures the pair minimum, which is counted as
    /// one more hop-sized unit. The probe is offered at the top of the hop
    /// loop once the walk has made this many hops times nine, which is hop
    /// 36 at the default of four. It is not run before the walk. At the
    /// default the walk has spent about four times the probe's cost when it
    /// is offered, so a walk that hits earlier never pays for it and one
    /// that runs on pays about a quarter more at most. A capped walk offers
    /// the probe at hop `max_hops - 1` at the latest, so it is offered in a
    /// walk that makes that many hops. Zero offers it at the first pass of
    /// the hop loop, before the first hop. The rule reads no atom count,
    /// potential or structure.
    ///
    /// The probe is a known per-run cost on a walk that passes the offer
    /// without a hit. Measured at the offer, it is 188 calls on Lennard-Jones
    /// 38, 2069 on 75 and 2667 on 98, all charged to the ledger. A paired run
    /// of 12 seeds against the tip before the probe read +2068 charged calls
    /// on 75 (ratio 1.0009), +2667 on 98 (1.0034) and about +1951 per seed on
    /// 102, with the same hits on every seed. The same probe takes the
    /// 25 000-call Lennard-Jones 38 run from 0 of 12 hits to 12 of 12. The
    /// offer is not skipped while the walk is still lowering its best: that
    /// was tried, and it neither avoided the call on the larger clusters,
    /// whose walks stall within the window, nor kept the 38 runs as fast.
    #[serde(skip)]
    pub packing_deferral: usize,
    /// The parent search already quenched the generic packing catalogue.
    /// A stall branch keeps the lattice move and does not quench it again.
    #[serde(skip)]
    pub suppress_generic_packings: bool,
    /// Learned portfolio of relaxation surfaces: the plain surface plus every
    /// transform listed, one drawn per hop by depth-rewarded Thompson
    /// sampling. Empty leaves the choice to `two_phase`.
    pub surfaces: Vec<crate::methods::two_phase::TwoPhase>,
    /// Container half-width, applied when a move is generated.
    ///
    /// With a [`Config::pair_range`] the reach replaces the sphere on every
    /// move (see [`Config::pair_range`]). The radius still sizes the start.
    pub container: f64,
    /// The pair force's measured reach, when it has one.
    ///
    /// A move then keeps every part of the trial within reach of the
    /// largest part rather than inside the container sphere: a part out of
    /// reach is moved back to one bond from it. A cluster whose minimum
    /// spreads past the sphere, such as a carbon bowl or flake, is not
    /// pressed back into it on every move. The bound is the potential's own
    /// at every size, the container plays no part, and the rigid side walks
    /// gather the same way. Absent from the resolved JSON when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair_range: Option<PairRange>,
    /// Closest approach enforced before a trial is relaxed.
    pub min_separation: f64,
    /// Pair distance at or below which the objective refuses to evaluate.
    ///
    /// A trial inside it has each such pair opened just past the floor
    /// before the relaxation sees it, and is dropped uncharged when the
    /// opening fails. A read of zero steps inside it, which asks for the
    /// energy of that geometry, is refused uncharged. A floor that is not a
    /// positive distance is refused when the search starts. Declared species
    /// without a floor keep [`super::OVERLAP_CALL_LIMIT`]. Absent from the
    /// resolved JSON when unset, and unset on every stock preset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_floor: Option<f64>,
    /// Atomic number of each point, read only by [`Self::call_floor`].
    ///
    /// Each pair's floor is then [`super::element_call_floor`], a fixed
    /// fraction of its summed covalent radii, and never below
    /// `call_floor`. Nothing else in the search reads these, so a cluster
    /// of one element gets the floor without the moves and gates that
    /// [`Self::species`] turns on. One per point; a search started with
    /// another count is refused. Absent from the resolved JSON when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_floor_elements: Option<Vec<u32>>,
    /// Cut the move library down to the uniform displacement alone: the
    /// control a Hamiltonian proposal is measured against, since the default
    /// library also carries moves that change a packing rather than displace
    /// it.
    pub displacement_only: bool,
    /// Report the superbasin hierarchy the run's own transitions imply: one
    /// basin lookup per hop and no evaluations. See [`crate::superbasin`].
    pub superbasin_report: bool,
    /// Jump out of a superbasin by solving the absorbing chain over the
    /// visited basins, on a period; turns the report on. The exit
    /// distribution is supported on basins already visited, so it changes
    /// the speed of reaching them and not what the search can reach.
    pub superbasin_escape: bool,
    /// Hops between superbasin escapes.
    pub superbasin_period: usize,
    /// Record every fully quenched energy the run produces, in order, as a
    /// sample from the density of states of the region the chain is in.
    pub energy_trace: bool,
    /// Rebuild the transition graph with basin identity taken modulo the
    /// symmetry orbit at the end of the run (needs `ira`), and report the
    /// difference.
    pub superbasin_quotient: bool,
    /// Measure whether the coarse states the transitions imply are separable
    /// by structure, at the end of the run and off the ledger.
    pub superbasin_features: bool,
    /// Propose by a Hamiltonian trajectory instead of a displacement. The
    /// trajectory runs on the underlying potential and its endpoint is
    /// quenched, so the acceptance test is unchanged. Needs value and
    /// gradient together through `run_with_energy_gradient`, one charge per
    /// leapfrog leaf; every parameter is adapted, see [`crate::hmc::hop`].
    #[serde(skip)]
    pub hmc: Option<crate::hmc::hop::HopConfig>,
    /// Witnessed stop at one third instead of the production one fifth.
    ///
    /// Off keeps the production ceiling. On, a clean tripleton can retire:
    /// its Esty upper bound is already 0 and its hatch is one quarter.
    #[serde(skip_serializing_if = "is_false")]
    pub witness_tripleton_ceiling: bool,
    /// Ring crankshafts beside the torsion move of a molecular library.
    ///
    /// A rotatable bond is a bridge of the bond graph, so torsions never
    /// change a ring's pucker or a macrocycle's backbone; the quench keeps
    /// whatever the start held. With this on, the torsion kernel also turns
    /// one arc of a flexible ring about the axis through the two ring atoms
    /// that bound it (see [`super::moves::ring_crankshafts`]). On in
    /// [`Config::recommended_molecular`].
    #[serde(skip_serializing_if = "is_false")]
    pub ring_moves: bool,
    /// Refuse a quench step that turns over a stereocentre of a declared
    /// group, from the hand the quench started in.
    ///
    /// A non-reactive molecular quench is a conformer search; a centre
    /// pushed through its plane leaves the molecule. The refused step is
    /// not a call, and backs off as one into a compressed contact does.
    #[serde(skip_serializing_if = "is_false")]
    pub hold_stereocentres: bool,
    /// Take the walk's temperature and deposit height from the hops it
    /// makes rather than from `energy_scale`.
    ///
    /// The median quenched energy change of the first
    /// `MEASURED_SCALE_HOPS` hops replaces `energy_scale` in the preset's
    /// temperature and bias height; convergence and the return screen keep
    /// the declared scale. A molecule handed over in electronvolts has
    /// conformers a few hundredths of one apart, and at the declared scale
    /// of one the chain accepts nearly every hop and its deposits empty a
    /// basin on the first revisit. Single chains only; a replica ladder
    /// keeps its rungs. On in [`Config::recommended_molecular`].
    #[serde(skip_serializing_if = "is_false")]
    pub measured_energy_scale: bool,
    /// Spend a stalled stretch on independent descents from fresh random
    /// clusters.
    ///
    /// Off leaves the chain as it was. On, once the walk has gone longer
    /// without a lower minimum than it took to reach the one it holds, longer
    /// than twice its longest stretch between two lower minima, and longer
    /// than [`Config::restart_patience`] calls, a branch search runs from a
    /// new random start: this configuration less the branch, on its own
    /// ledger slice and generator. The branch stops when it has gone longer
    /// without a lower quench than it took to reach its lowest, or as soon
    /// as its lowest is a minimum the walk holds or an earlier branch
    /// stalled in. The walk then runs at least as many calls as that branch
    /// spent before it may branch again.
    ///
    /// The walk never sees a branch. Its generator, state and clocks count
    /// only its own calls, so it follows the trajectory it would have
    /// followed without branches, later by the calls they spent. A branch
    /// that reaches the ledger's stop target ends the run at the call that
    /// found it; a lower minimum short of the target is recorded when the
    /// walk returns. Unlike [`Config::restart_on_stall`] nothing the walk
    /// built is discarded, and a fresh descent that lands in a worse funnel
    /// costs its calls and nothing else.
    #[serde(skip_serializing_if = "is_false")]
    pub branch_on_stall: bool,
    /// Opt-in population search. [`Config::recommended`] leaves this off,
    /// and a false value is absent from the resolved JSON, so that preset's
    /// proposals are the ones it had without this field.
    ///
    /// When set, the library gains one return move, further replicas are
    /// quenched from starts far from the incumbent, the step and the
    /// temperature follow the acceptance rate, one same-basin landing
    /// schedules one return move, and a quiet record restarts from a fresh
    /// structure.
    #[serde(skip_serializing_if = "is_false")]
    pub adaptive_search: bool,
    /// Keep the incumbent on the single-chain proposal stream for an opening
    /// run of calls, then give a forked copy of that stream the calls still
    /// left. The forked walk leaves this off. Absent from the resolved JSON
    /// when false, and false on [`Config::recommended`].
    #[serde(skip_serializing_if = "is_false")]
    pub stream_hold: bool,
}

/// Opening hops whose quenched energy changes set
/// [`Config::measured_energy_scale`].
pub const MEASURED_SCALE_HOPS: usize = 20;

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_non_positive(value: &f64) -> bool {
    *value <= 0.0
}

fn is_true(value: &bool) -> bool {
    *value
}

fn is_one(value: &usize) -> bool {
    *value == 1
}

fn arm_selection_is_posterior(value: &ArmSelection) -> bool {
    *value == ArmSelection::Posterior
}

fn stall_count_is_empty_funnel(value: &StallCount) -> bool {
    *value == StallCount::EmptyFunnel
}

fn gradient_free_climb_is_fallthrough(value: &GradientFreeClimb) -> bool {
    *value == GradientFreeClimb::Fallthrough
}

fn plateau_climb_is_directed(value: &PlateauClimb) -> bool {
    *value == PlateauClimb::Directed
}

/// How a hop picks its move arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmSelection {
    /// Depth posterior when [`Config::depth_reward`] is set, otherwise the
    /// floored Thompson allocator when [`Config::allocate_moves`] is set,
    /// otherwise a uniform draw.
    #[default]
    Posterior,
    /// Draw one arm uniformly. The depth posterior is not consulted.
    Uniform,
}

impl Config {
    /// Canonical, versioned JSON for the fully resolved configuration.
    pub fn resolved_json(&self) -> Result<String, serde_json::Error> {
        #[derive(serde::Serialize)]
        struct ResolvedConfig<'a> {
            schema: &'static str,
            #[serde(flatten)]
            config: &'a Config,
        }

        serde_json::to_string(&ResolvedConfig {
            schema: "anneal-cluster-config-v1",
            config: self,
        })
    }

    /// SHA-256 of [`Config::resolved_json`] as lowercase hexadecimal.
    pub fn resolved_sha256(&self) -> Result<String, serde_json::Error> {
        use sha2::{Digest, Sha256};

        let digest = Sha256::digest(self.resolved_json()?.as_bytes());
        Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    }

    /// Reject JSON configuration payloads that still set removed inert prior keys.
    pub fn validate_json_keys(text: &str) -> Result<(), RemovedConfigKeyError> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|err| RemovedConfigKeyError {
                key: "<json>".into(),
                message: format!("invalid configuration JSON: {err}"),
            })?;
        fn visit_json(
            prefix: &str,
            value: &serde_json::Value,
        ) -> Result<(), RemovedConfigKeyError> {
            match value {
                serde_json::Value::Object(map) => {
                    for (key, child) in map {
                        let path = if prefix.is_empty() {
                            key.clone()
                        } else {
                            format!("{prefix}.{key}")
                        };
                        if REMOVED_PRIOR_KEYS.contains(&key.as_str()) {
                            return Err(RemovedConfigKeyError::removed_key(&path));
                        }
                        visit_json(&path, child)?;
                    }
                    Ok(())
                }
                serde_json::Value::Array(items) => {
                    for item in items {
                        visit_json(prefix, item)?;
                    }
                    Ok(())
                }
                _ => Ok(()),
            }
        }
        visit_json("", &value)
    }

    /// Reject TOML configuration payloads that still set removed inert prior keys.
    pub fn validate_toml_keys(text: &str) -> Result<(), RemovedConfigKeyError> {
        let value: toml::Value = toml::from_str(text).map_err(|err| RemovedConfigKeyError {
            key: "<toml>".into(),
            message: format!("invalid configuration TOML: {err}"),
        })?;
        fn visit_toml(prefix: &str, value: &toml::Value) -> Result<(), RemovedConfigKeyError> {
            match value {
                toml::Value::Table(table) => {
                    for (key, child) in table {
                        let path = if prefix.is_empty() {
                            key.clone()
                        } else {
                            format!("{prefix}.{key}")
                        };
                        if REMOVED_PRIOR_KEYS.contains(&key.as_str()) {
                            return Err(RemovedConfigKeyError::removed_key(&path));
                        }
                        visit_toml(&path, child)?;
                    }
                    Ok(())
                }
                toml::Value::Array(items) => {
                    for item in items {
                        visit_toml(prefix, item)?;
                    }
                    Ok(())
                }
                _ => Ok(()),
            }
        }
        visit_toml("", &value)
    }

    /// Switch off the parts that `knockouts` names and leave every other
    /// field as it is.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::{ArmSelection, Config, Knockouts};
    /// let mut cfg = Config::recommended(38);
    /// cfg.apply_knockouts(Knockouts { move_choice: true, ..Knockouts::default() });
    /// assert_eq!(cfg.arm_selection, ArmSelection::Uniform);
    /// assert!(cfg.prior_soap);
    /// ```
    pub fn apply_knockouts(&mut self, knockouts: Knockouts) {
        if knockouts.prior_soap {
            self.prior_soap = false;
            self.soap_mode = SoapProposalMode::Off;
        }
        if knockouts.move_choice {
            self.arm_selection = ArmSelection::Uniform;
        }
    }

    /// Parse a `H2H_PRIORS` specification, rejecting removed prior names
    /// (`reseed`, `growth`, `core`, `handover`, `motif`) rather than ignoring them.
    pub fn parse_prior_switches(spec: &str) -> Result<PriorSwitches, RemovedConfigKeyError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() || trimmed == "1" {
            return Ok(PriorSwitches {
                soap: true,
                all_off: false,
            });
        }
        if trimmed == "0" || trimmed == "none" {
            return Ok(PriorSwitches {
                soap: false,
                all_off: true,
            });
        }
        let mut soap = true;
        for raw in trimmed.split(',') {
            let token = raw.trim();
            if token.is_empty() {
                continue;
            }
            match token {
                "soap" => soap = false,
                "reseed" | "prior_reseed" | "growth" | "prior_growth" | "core" | "prior_core"
                | "handover" | "prior_handover" | "motif" | "prior_motif" => {
                    return Err(RemovedConfigKeyError::removed_switch(token));
                }
                other => return Err(RemovedConfigKeyError::unknown_switch(other)),
            }
        }
        Ok(PriorSwitches {
            soap,
            all_off: false,
        })
    }

    /// Reject removed environment-variable toggles when present in `(key, value)` pairs.
    pub fn check_removed_env_vars<'a, I>(vars: I) -> Result<(), RemovedConfigKeyError>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        for (key, value) in vars {
            if value.trim().is_empty() {
                continue;
            }
            match key {
                "H2H_HANDOVER" | "PRIOR_RESEED" | "PRIOR_GROWTH" | "PRIOR_CORE"
                | "PRIOR_HANDOVER" | "PRIOR_MOTIF" => {
                    return Err(RemovedConfigKeyError::removed_env(key));
                }
                "H2H_PRIORS" => {
                    Self::parse_prior_switches(value)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Reject removed environment-variable toggles in the current process environment.
    pub fn check_removed_env() -> Result<(), RemovedConfigKeyError> {
        const REMOVED_ENV_NAMES: &[&str] = &[
            "H2H_HANDOVER",
            "PRIOR_RESEED",
            "PRIOR_GROWTH",
            "PRIOR_CORE",
            "PRIOR_HANDOVER",
            "PRIOR_MOTIF",
        ];
        for &name in REMOVED_ENV_NAMES {
            if let Ok(val) = std::env::var(name)
                && !val.trim().is_empty()
            {
                return Err(RemovedConfigKeyError::removed_env(name));
            }
        }
        if let Ok(priors) = std::env::var("H2H_PRIORS") {
            Self::parse_prior_switches(&priors)?;
        }
        Ok(())
    }

    /// Settings for `n_points` at the campaign's measured defaults.
    ///
    /// LeanBurst carries the observed-cloud SOAP pullback. Thompson
    /// allocates that arm with surface, single, burst, and sym. The return
    /// screen is on, and a stall takes tabu, symmetrisation, the recorded
    /// basin trail, and the climb. Those two exits are
    /// [`Config::trail_on_stall`] and [`Config::escape_on_stall`].
    /// [`Config::restart_on_stall`] stays off, so a stalled walker is never
    /// redrawn from random coordinates. Basin identity stays the measured
    /// pair-spectrum merge at 0.7.
    /// Orbit completion runs on every new basin, and below 98 points the
    /// relaxation draws between the plain surface and the two-phase
    /// relative 0.7 surface, the same rule as [`Config::communicating`].
    /// A full quench runs up to 1000 steps, against 200 in
    /// [`Config::for_cluster`].
    /// On optbench archive starts at development seeds, without them this
    /// stack needed a median 1.4e5 force calls on 32 LJ38 starts and solved
    /// 2 of 16 LJ75 starts in 1e6; with them, 4.9e3 and 16 of 16.
    /// [`Config::for_cluster`] remains the plain Wales-Doye baseline.
    /// [`Config::packing_superbasin`] adds the unmeasured SOAP-packing key
    /// and adaptive height.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::recommended(13);
    /// assert_eq!(cfg.n_points, 13);
    /// assert_eq!(cfg.relax_steps, 1000);
    /// assert!(cfg.energy_lattice);
    /// ```
    pub fn recommended(n_points: usize) -> Self {
        Self::recommended_with_scales(
            n_points,
            LennardJonesPreset::REDUCED_SCALE,
            LennardJonesPreset::REDUCED_SCALE,
        )
    }

    /// [`Config::recommended`] in the natural length and energy units of a
    /// unit-depth pair potential.
    ///
    /// The same rule is used for every pair form. Lennard-Jones is
    /// bit-identical to [`Config::recommended`]; Morse rescales every length
    /// from the Lennard-Jones diameter to its own pair minimum.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// use anneal_core::potentials::PairKind;
    /// let lj = Config::recommended_for_pair(13, PairKind::LennardJones);
    /// assert_eq!(lj.length_scale, Config::recommended(13).length_scale);
    /// ```
    ///
    /// The range parameter of a Morse pair does not enter the preset, so one
    /// that is no usable number passes. [`Self::try_recommended_for_pair`]
    /// returns an error for it.
    pub fn recommended_for_pair(n_points: usize, kind: crate::potentials::PairKind) -> Self {
        Self::recommended_with_scales(n_points, kind.length_scale(), 1.0)
    }

    /// Checked form of [`Self::recommended_for_pair`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a Morse `rho` that is not finite and
    /// positive, and as [`Self::check_points`].
    pub fn try_recommended_for_pair(
        n_points: usize,
        kind: crate::potentials::PairKind,
    ) -> Result<Self, InputError> {
        if let crate::potentials::PairKind::Morse { rho } = kind {
            POSITIVE.check("rho", rho)?;
        }
        Self::try_for_points(n_points, |n| Self::recommended_for_pair(n, kind))
    }

    /// [`Config::recommended`] with the population search turned on.
    ///
    /// Two replicas on a non-reversible ladder whose top sits at twice the
    /// cold temperature. The single-chain preset does not call this.
    ///
    /// # Panics
    ///
    /// As [`Self::with_scales`]. [`Self::try_for_scales`] returns an error.
    pub fn recommended_adaptive_with_scales(
        n_points: usize,
        length_scale: f64,
        energy_scale: f64,
    ) -> Self {
        let mut cfg = Self::recommended_with_scales(n_points, length_scale, energy_scale);
        cfg.adaptive_search = true;
        cfg.stream_hold = true;
        cfg.replicas = 2;
        cfg.ladder_mode = LadderMode::NonReversible;
        cfg.ladder_top = 2.0;
        cfg
    }

    /// [`Self::recommended_adaptive_with_scales`] at the Lennard-Jones scales.
    pub fn recommended_adaptive(n_points: usize) -> Self {
        Self::recommended_adaptive_with_scales(
            n_points,
            LennardJonesPreset::REDUCED_SCALE,
            LennardJonesPreset::REDUCED_SCALE,
        )
    }

    /// [`Config::recommended`] with every length in `length_scale` and every
    /// energy in `energy_scale`, as [`Config::with_scales`] reads them.
    ///
    /// The preset's lengths are Lennard-Jones diameters, so a pair potential
    /// whose minimum sits elsewhere passes [`crate::potentials::PairKind::length_scale`].
    /// A Morse cluster has its minimum at 1, not at 1.12: run on reduced
    /// units, its steps, neighbour shells, merge radius and container are all
    /// 12% wide of the ones the preset was measured with, and the coordination
    /// count behind surface relocation reaches past the second shell.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::recommended_with_scales(13, 1.0, 2.0);
    /// assert_eq!((cfg.length_scale, cfg.energy_scale), (1.0, 2.0));
    /// assert_eq!(cfg.relax_steps, 1000);
    /// ```
    ///
    /// # Panics
    ///
    /// As [`Self::with_scales`]. [`Self::try_for_scales`] returns an error.
    pub fn recommended_with_scales(n_points: usize, length_scale: f64, energy_scale: f64) -> Self {
        let mut cfg = Self::screened_with_scales(n_points, length_scale, energy_scale);
        cfg.polish_on_improve = false;
        cfg.move_library = MoveLibrary::LeanBurst;
        cfg.allocate_moves = true;
        cfg.depth_reward = true;
        cfg.tabu_on_stall = true;
        cfg.return_screen = true;
        cfg.symmetrise_on_stall = true;
        cfg.soap_class_residual = false;
        cfg.soap_mode = SoapProposalMode::Flexible;
        cfg.orbit_complete_on_new = true;
        // `for_cluster` offers both cores. This measured stack keeps the
        // fraction core.
        cfg.orbit_core = OrbitCore::Fraction;
        cfg.trail_on_stall = true;
        cfg.escape_on_stall = true;
        // Named lattice growth builds the truncated octahedron instead of
        // searching for it. On seeds 2000-2071 at 4e5 calls that library
        // solves 72 of 72 at 38 points, and at 75 and 98 points, whose
        // global minima are not those packings, it is worse than none.
        // Installing it only at 38 atoms was per-system tuning, so the
        // preset keeps LeanBurst at every size.
        if n_points < 98 {
            // The quartic penalty is an energy per length^4.
            let beta = energy_scale / length_scale.powi(4);
            cfg.surfaces = vec![crate::methods::two_phase::TwoPhase::relative(0.7, beta)];
        }
        // At 200 steps at least 27 per cent of the full quenches of LJ98
        // runs stop above the record gradient, and the chain accepts on
        // their energies. GMIN's LJ98 deck sets MAXIT 1000 1000. At 1000,
        // LJ98 seeds 0-63 at 2e6 calls reach the Leary tetrahedron on 61
        // of 64 against 53 of 64. LJ55 gets slower, with calls to hit as
        // median [IQR] (n=64) of 10200.5 [4292.5, 19646.75] against
        // 6603 [3344, 16285.25]. The Bayes threshold keeps its 200-step
        // value.
        cfg.relax_steps = 1000;
        // GMIN calls SYMMETRYCSM every NSYMINTERVAL quenches, default 10.
        cfg.continuous_symmetry = ContinuousSymmetry::Measure { interval: 10 };
        // Shao, Cheng and Cai, J. Comput. Chem. 25, 1693 (2004): the
        // highest-energy occupied site moves onto a vacant site of the
        // lattice the current structure defines. One arm, at every size.
        cfg.energy_lattice = true;
        cfg
    }

    /// Communicating paper arm: orbit kernel plus Recognition.
    ///
    /// This is the measured single-chain orbit arm (`for_cluster` plus
    /// Thompson, the return screen, and orbit completion: 31/48 Marks,
    /// 30/48 Leary), not [`Self::recommended`] (LeanBurst, SOAP leftover
    /// as a burst library, tabu-on-stall, stall jump). Peer visit counts
    /// stay off the escape controller. Two-phase relative 0.7 stays on
    /// below 98 (occupancy-measured on 38 and 75; 18/48 Leary when left
    /// on at 98). Grosso replacement is not installed.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::communicating(38);
    /// assert!(cfg.allocate_moves && cfg.return_screen);
    /// assert_eq!(cfg.shared_deposits, 0);
    /// assert!(cfg.orbit_complete_on_new);
    /// ```
    pub fn communicating(n_points: usize) -> Self {
        let mut cfg = Self::for_cluster(n_points);
        cfg.allocate_moves = true;
        cfg.return_screen = true;
        cfg.orbit_complete_on_new = true;
        cfg.orbit_core = OrbitCore::Fraction;
        cfg.shared_deposits = 0;
        cfg.shared_visit_policy = crate::methods::minima_hopping::SharedVisitPolicy::Recognition;
        if n_points < 98 {
            cfg.surfaces = vec![crate::methods::two_phase::TwoPhase::relative(0.7, 1.0)];
        }
        cfg.continuous_symmetry = ContinuousSymmetry::Measure { interval: 10 };
        cfg
    }

    /// The packing-mutate flags as one record. Twin is a library arm;
    /// orbit and psym fire after a new basin; angular is the Wales--Doye
    /// worst-bound relocation.
    pub fn packing_surface(&self) -> crate::packing::PackingSurface {
        let twin_as_move = matches!(
            self.move_library,
            super::MoveLibrary::Twin | super::MoveLibrary::GrowthAndTwin
        );
        crate::packing::PackingSurface::from_hop_flags(
            twin_as_move,
            self.orbit_complete_on_new,
            self.angular_moves,
            self.point_symmetrise_on_new,
        )
    }

    /// Unmeasured SOAP-packing superbasin on the LeanBurst stack.
    ///
    /// Unit high-`l` mean SOAP merge 0.10 plus adaptive height with
    /// twenty revisits. Hit rates are not the recommended LJ38/LJ75
    /// campaign numbers.
    ///
    /// The LeanBurst flags are named here rather than left to inheritance,
    /// so the occupancy harvests keep the stack they were measured on.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::packing_superbasin(38);
    /// assert!(cfg.adaptive_height);
    /// assert_eq!(cfg.height_revisits, 20.0);
    /// ```
    pub fn packing_superbasin(n_points: usize) -> Self {
        let mut cfg = Self::for_cluster(n_points);
        cfg.move_library = MoveLibrary::LeanBurst;
        cfg.allocate_moves = true;
        cfg.depth_reward = true;
        cfg.tabu_on_stall = true;
        cfg.return_screen = true;
        cfg.symmetrise_on_stall = true;
        cfg.soap_class_residual = false;
        cfg.soap_mode = SoapProposalMode::Flexible;
        // The occupancy deposits were measured before the preset tolerance
        // moved to 0.5, so this stack keeps the 0.35 it was run under. Every
        // flag that decides those harvests is named here rather than
        // inherited, for the same reason the LeanBurst flags above are.
        cfg.symmetry_tolerance = 0.35 * cfg.length_scale;
        // One deposit of 0.25 exceeds the measured LJ75 intra-funnel
        // gap (~0.09-0.18). That empties a basin on the first revisit
        // and the next start is another ico draw. Adaptive height with
        // twenty revisits is the AS-KMC N_f analogue: fill the occupied
        // packing before the exit is cheap.
        cfg.adaptive_height = true;
        cfg.height_revisits = 20.0;
        #[cfg(feature = "featomic")]
        {
            cfg.keying = Keying::SoapPacking;
            cfg.merge_radius = crate::featomic_hop::SOAP_PACK_MERGE;
        }
        cfg
    }

    /// True when every atom is the same element.
    ///
    /// No species vector is the unlabeled cluster. A vector that repeats
    /// one label is that same cluster. Two distinct labels are a homotop.
    pub fn monoatomic(&self) -> bool {
        match self.species.as_deref() {
            None => true,
            Some(species) => species.windows(2).all(|pair| pair[0] == pair[1]),
        }
    }

    /// CNA 555 / Ih packing diagnostics apply to a monoatomic cluster.
    ///
    /// A molecule, a slab, or two elements are not Honeycutt–Andersen
    /// environments. One repeated label is the unlabeled cluster.
    pub fn packing_cna_applies(&self) -> bool {
        self.monoatomic()
            && self.active_region.is_none()
            && self.frozen.is_none()
            && !self.move_library.is_molecular()
            && !self.move_library.is_rigid_body()
    }

    /// Recommended flags, plus the budget-window temperature
    /// (`θ = 1/2` inside the descent window).
    ///
    /// The Bayes screen and `τ = (R-S)/(2R-S)` already sit on
    /// [`Config::for_cluster`]. This repeats them from the hop's own
    /// step counts so a caller who changed those counts keeps the
    /// cost-asymmetric threshold. Hit rates for the budget window are
    /// not claimed until a campaign records them.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::derived(38);
    /// assert!(cfg.budget_window && cfg.bayes_screen);
    /// assert_eq!(cfg.relax_steps, 1000);
    /// ```
    pub fn derived(n_points: usize) -> Self {
        let mut cfg = Self::recommended(n_points);
        cfg.budget_window = true;
        cfg.bayes_screen = true;
        cfg.bayes_threshold =
            crate::screen::cost_asymmetric_threshold(cfg.screen_steps, cfg.relax_steps);
        cfg
    }

    /// Reduced-unit Lennard-Jones cluster configuration.
    ///
    /// The Bayes screen is on. Its threshold is
    /// [`crate::screen::cost_asymmetric_threshold`] at this hop's screen
    /// and relax steps, `7/15` when those are 25 and 200. The old
    /// hand-set pair, screen off and threshold `0.05`, is not a second
    /// default.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::for_cluster(13);
    /// assert_eq!(cfg.n_points, 13);
    /// assert!(cfg.bayes_screen);
    /// ```
    pub fn for_cluster(n_points: usize) -> Self {
        Self::for_cluster_with_scales(
            n_points,
            LennardJonesPreset::REDUCED_SCALE,
            LennardJonesPreset::REDUCED_SCALE,
        )
    }

    /// [`Config::for_cluster`] expressed at caller-supplied physical scales.
    ///
    /// This preserves the complete cluster preset, including its scaled shell
    /// core, while changing the characteristic length and energy. It is the
    /// constructor for a non-Lennard-Jones potential benchmarked with the same
    /// search preset.
    ///
    /// # Panics
    ///
    /// As [`Self::with_scales`]. [`Self::try_for_scales`] returns an error.
    pub fn for_cluster_with_scales(n_points: usize, length_scale: f64, energy_scale: f64) -> Self {
        let mut cfg = Self::screened_with_scales(n_points, length_scale, energy_scale);
        // Arm 3: each orbit completion relaxes a shell-core candidate and a
        // fraction-core candidate and offers the lower. Callers that keep the
        // fraction core set it back after this preset. `derived` does not:
        // it is `recommended`, which keeps the fraction core.
        cfg.orbit_core = OrbitCore::Both(crate::symmetrise::ShellCore::scaled(cfg.length_scale));
        cfg
    }

    fn screened_with_scales(n_points: usize, length_scale: f64, energy_scale: f64) -> Self {
        let mut cfg = Self::with_scales(n_points, length_scale, energy_scale);
        cfg.bayes_screen = true;
        cfg.bayes_threshold =
            crate::screen::cost_asymmetric_threshold(cfg.screen_steps, cfg.relax_steps);
        cfg
    }

    /// [`Config::for_cluster`] with [`Config::with_dual_orbit_core`].
    ///
    /// Opt-in only: no other preset builds on this one, and
    /// [`Config::for_cluster`] itself completes no orbits.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::for_cluster_dual_core(13);
    /// assert!(cfg.orbit_complete_on_new && cfg.restart_on_stall);
    /// assert_eq!(cfg.restart_patience, 4_000);
    /// ```
    pub fn for_cluster_dual_core(n_points: usize) -> Self {
        Self::for_cluster(n_points).with_dual_orbit_core()
    }

    /// Orbit completion on two cores, with a random restart on a stall.
    ///
    /// Every newly entered basin is completed twice, once with the point
    /// group of the innermost shells about a weighted centre
    /// ([`crate::symmetrise::ShellCore::scaled`] at this config's
    /// [`Config::length_scale`]) and once with the fraction core. Each is
    /// quenched and recorded, and the lower is offered to the acceptance
    /// rule ([`OrbitCore::Both`]). A chain without a new ledger best for
    /// 4000 charged calls restarts from a random cluster
    /// ([`Config::restart_on_stall`]), and the climb
    /// ([`Config::escape_on_stall`]) is off.
    ///
    /// Call it after the length scale is final. A rigid-body chain has no
    /// orbit completion: [`Config::with_rigid_bodies`] clears both the
    /// completion and the core.
    pub fn with_dual_orbit_core(mut self) -> Self {
        self.orbit_complete_on_new = true;
        self.orbit_core = OrbitCore::Both(crate::symmetrise::ShellCore::scaled(self.length_scale));
        self.restart_on_stall = true;
        self.escape_on_stall = false;
        self.restart_patience = 4_000;
        self
    }

    /// Opts into template-free symmetry detection across all orders the point
    /// count can hold.
    pub fn with_detected_symmetry(mut self) -> Self {
        self.detected_symmetry = true;
        self
    }

    /// Lennard-Jones preset expressed against declared physical scales.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::with_scales(13, 1.5, 0.5);
    /// assert_eq!(cfg.n_points, 13);
    /// assert_eq!((cfg.length_scale, cfg.energy_scale), (1.5, 0.5));
    /// ```
    ///
    /// # Panics
    ///
    /// On a scale that is not finite and positive. [`Self::try_for_scales`]
    /// returns an error.
    pub fn with_scales(n_points: usize, length_scale: f64, energy_scale: f64) -> Self {
        assert!(
            length_scale.is_finite() && length_scale > 0.0,
            "length_scale must be finite and positive"
        );
        assert!(
            energy_scale.is_finite() && energy_scale > 0.0,
            "energy_scale must be finite and positive"
        );
        Self {
            n_points,
            length_scale,
            energy_scale,
            move_library: MoveLibrary::Atomic,
            rigid_body_geometry: None,
            neighbour_cutoff: LennardJonesPreset::NEIGHBOUR_CUTOFF * length_scale,
            symmetrise_cutoff: LennardJonesPreset::SYMMETRISE_CUTOFF * length_scale,
            temperature: LennardJonesPreset::TEMPERATURE * energy_scale,
            bias_height: LennardJonesPreset::BIAS_HEIGHT * energy_scale,
            bias_gamma: 5.0,
            basin_stride: 1,
            // Calibrated against the descriptor it is compared with, not
            // guessed. Over 75-point minima the sorted-pair distance between
            // independent minima is 0.9212 at the closest with a median of
            // 3.28, while a structure one hop away sits at 0.4766 to 0.58.
            // The multiplier separates a return from a genuinely different
            // minimum while remaining proportional to the declared scale.
            merge_radius: LennardJonesPreset::MERGE_RADIUS * length_scale,
            keying_sigma: 2.5 * length_scale,
            morphology_scale: length_scale,
            shape_keyed: false,
            theta: 0.5,
            budget_window: false,
            allocate_moves: false,
            adaptive_height: false,
            max_hops: None,
            replicas: 1,
            swap_period: 50,
            bias_by_rung: false,
            keying: Keying::Distances,
            contextual_moves: false,
            contextual_floor: 0.1,
            bayes_screen: false,
            flat_histogram: false,
            flat_sweep: 400,
            flat_quantile: 0.5,
            statistical_temperature: false,
            energy_bias: false,
            depth_reward: false,
            arm_selection: ArmSelection::Posterior,
            novel_reward: false,
            soft_perturb: false,
            soft_modes: 6,
            soft_steps: 30,
            cov_perturb: false,
            staged_quench: false,
            settle_iters: 20,
            group_cutoff: LennardJonesPreset::GROUP_CUTOFF * length_scale,
            covalent_cutoff: LennardJonesPreset::COVALENT_CUTOFF * length_scale,
            species: None,
            species_sigma: None,
            bond_tolerance: 1.25,
            frozen: None,
            active_region: None,
            bayes_exploration: 0.1,
            bayes_threshold: 0.05,
            bayes_warmup: 300,
            track_funnels: false,
            funnel_period: 20_000,
            symmetrise_on_stall: false,
            point_symmetrise: false,
            point_symmetrise_on_new: false,
            orbit_complete_on_new: false,
            orbit_arm: false,
            orbit_core: OrbitCore::Fraction,
            surface_hop_on_best: false,
            soap_repel: false,
            exchange_metropolis: false,
            md_escape: false,
            md_escape_dt: 0.005,
            md_escape_kinetic: 1.0,
            md_escape_minima: 2,
            md_escape_max_steps: 2_000,
            md_escape_soften: 0,
            shared_deposits: 8,
            shared_visit_policy: crate::methods::minima_hopping::SharedVisitPolicy::Tabu,
            jump_on_stall: false,
            jump_patience: 5_000,
            jump_steps: 10,
            jump_step: LennardJonesPreset::ALL_POINTS_STEP * length_scale,
            symmetrise_core_fraction: 0.6,
            point_symmetrise_every_accept: false,
            continuous_symmetry: ContinuousSymmetry::Off,
            detected_symmetry: false,
            symmetry_tolerance: LennardJonesPreset::SYMMETRY_TOLERANCE * length_scale,
            symmetry_merge_radius: LennardJonesPreset::SYMMETRY_MERGE_RADIUS * length_scale,
            symmetrise_patience: 2_000,
            tabu_on_stall: false,
            tabu_capacity: 8,
            stall_count: StallCount::EmptyFunnel,
            gradient_free_climb: GradientFreeClimb::Fallthrough,
            plateau_climb: PlateauClimb::Directed,
            angular_moves: false,
            angular_target: 0.5,
            restart_on_stall: false,
            restart_patience: 5_000,
            calibrate_radius: false,
            calibrate_quantile: 0.9,
            calibrate_warmup: 200,
            minima_hopping: false,
            escape_lanczos_steps: 16,
            escape_epsilon: LennardJonesPreset::ESCAPE_EPSILON * length_scale,
            escape_amplitude: LennardJonesPreset::ESCAPE_AMPLITUDE * length_scale,
            escape_overshoot: 1.5,
            escape_max_climb: 24,
            escape_on_stall: false,
            retry_noop_stall_leave: false,
            align_directed_stall_source: false,
            trail_on_stall: false,
            escape_stall_patience: 5_000,
            escape_stall_factor: 2.0,
            ladder_top: 4.0,
            ladder_mode: LadderMode::Shipped,
            ladder_window: 10,
            ladder_pilot: 200,
            ladder_target_accept: crate::tempering::TARGET_SWAP_ACCEPT,
            return_screen: false,
            soap_class_residual: false,
            soap_mode: SoapProposalMode::Flexible,
            return_polish: 0,
            return_polish_after: 0,
            path_on_stall: false,
            stall_patience: 60,
            path_images: 9,
            anneal_diversity: false,
            prior_soap: true,
            general_collective: false,
            cap_twist: false,
            homotop_descent: true,
            homotop_ranked: true,
            homotop_window: true,
            homotop_reorder: false,
            diversity_floor: 0.75,
            height_revisits: 4.0,
            screen_margin: LennardJonesPreset::SCREEN_MARGIN * energy_scale,
            calibrated_screen: true,
            finish_improving: true,
            screen_steps: 25,
            adaptive_screen: false,
            record_gradient: LennardJonesPreset::RECORD_GRADIENT * energy_scale / length_scale,
            precondition_bonds: false,
            capped_lindh_quench: false,
            local_step: crate::methods::tric_opt::LocalStep::Lbfgs,
            answer_gradient: 0.0,
            trace_quenched: false,
            long_ranged: false,
            plateau_heat: false,
            polish_records: 0,
            polish_on_improve: false,
            surrogate_tolerance: 0.5,
            delayed_acceptance: false,
            construct_width: 4,
            probe_screen: false,
            quench_warmup: 4,
            quench_confidence: 2.0,
            quench_once: false,
            target_energy: None,
            improvement_rewards: false,
            incumbent_gap: 0.0,
            relax_steps: 200,
            two_phase: None,
            reoccupy: None,
            reoccupy_interval: 5_000,
            energy_lattice: false,
            suppress_generic_packings: false,
            packing_deferral: 4,
            surfaces: Vec::new(),
            // Calibrated against published minima: the largest atomic distance
            // from the centre of mass divides by N^(1/3) to between 0.46 and
            // 0.63, and the literature's 2.5 N^(1/3) is sized for a method
            container: LennardJonesPreset::CONTAINER_RADIUS
                * length_scale
                * rgsafemath_core::cbrt_certified(n_points as f64),
            pair_range: None,
            min_separation: LennardJonesPreset::MIN_SEPARATION * length_scale,
            call_floor: None,
            call_floor_elements: None,
            displacement_only: false,
            superbasin_report: false,
            superbasin_escape: false,
            superbasin_period: 2_000,
            energy_trace: false,
            superbasin_quotient: false,
            superbasin_features: false,
            hmc: None,
            witness_tripleton_ceiling: false,
            ring_moves: false,
            hold_stereocentres: false,
            measured_energy_scale: false,
            branch_on_stall: false,
            adaptive_search: false,
            stream_hold: false,
        }
    }

    /// Basin-hopping settings for a rigid TIP4P water cluster.
    ///
    /// `n_molecules` is the number of waters. The state is six coordinates
    /// per molecule (centre of mass plus an exponential-map rotation). The
    /// move library is Wales--Hodges translation and rotation, each with
    /// its own step, not the atomic Cartesian kernels.
    /// A third arm reverses a directed hydrogen-bond cycle.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::for_tip4p(6);
    /// assert_eq!(cfg.n_points, 6);
    /// assert_eq!(cfg.temperature, 2.0);
    /// ```
    pub fn for_tip4p(n_molecules: usize) -> Self {
        assert!(
            n_molecules >= 2,
            "a TIP4P cluster needs at least two waters"
        );
        let length_scale = crate::potentials::SIGMA;
        let mut cfg = Self::with_scales(n_molecules, length_scale, 1.0);
        cfg.move_library = MoveLibrary::RigidBody {
            n_molecules,
            translate_step: 0.35,
            rotate_step: 0.40,
            local: false,
            reverse_cycles: true,
            relocate: true,
        };
        cfg.rigid_body_geometry =
            Some(crate::potentials::Tip4pCluster::new(n_molecules).rigid_geometry());
        // Accepted returns to the same well do not explore the landscape.
        // Basin-return feedback expands the rigid displacement until it exits.
        cfg.minima_hopping = true;
        cfg.temperature = 2.0;
        cfg.bias_height = 2.0;
        cfg.screen_margin = 25.0;
        cfg.merge_radius = 0.6;
        cfg.record_gradient = 1.0e-3;
        cfg.neighbour_cutoff = 3.5;
        cfg.min_separation = 2.70;
        cfg.container = 3.5 * 2.75 * rgsafemath_core::cbrt_certified(n_molecules as f64);
        cfg.soap_mode = SoapProposalMode::Off;
        cfg.angular_moves = false;
        cfg.allocate_moves = true;
        cfg.relax_steps = 80;
        cfg.screen_steps = 15;
        cfg
    }

    /// Attach species labels, and optional per-atom diameters, to a preset.
    ///
    /// Temperature, allocation, and the other preset flags stay as they were.
    /// Diameters, when present, widen the container and the neighbour cutoff
    /// by the largest one and set the minimum separation from the smallest,
    /// because a reduced-unit sphere built for `σ = 1` clips a larger species.
    ///
    /// # Panics
    ///
    /// When a list does not hold one entry for each point or a diameter is
    /// not finite and positive. [`Self::try_with_species`] returns an error.
    pub fn with_species(mut self, species: Vec<u32>, sigma: Option<Vec<f64>>) -> Self {
        assert_eq!(
            species.len(),
            self.n_points,
            "species length must match n_points"
        );
        if let Some(values) = sigma.as_ref() {
            assert_eq!(
                values.len(),
                self.n_points,
                "sigma length must match n_points"
            );
            assert!(
                values.iter().all(|value| value.is_finite() && *value > 0.0),
                "sigma must be finite and positive"
            );
            let max_sigma = values.iter().copied().fold(0.0_f64, f64::max);
            let min_sigma = values.iter().copied().fold(f64::INFINITY, f64::min);
            // Neighbour shells were cut for σ = 1. A larger species still
            // has its contacts inside a cutoff grown by that diameter.
            self.neighbour_cutoff *= max_sigma.max(1.0);
            let span = LennardJonesPreset::CONTAINER_RADIUS
                * self.length_scale
                * max_sigma
                * rgsafemath_core::cbrt_certified(self.n_points as f64);
            if span > self.container {
                self.container = span;
            }
            let contact = LennardJonesPreset::MIN_SEPARATION * self.length_scale * min_sigma;
            if contact.is_finite() && contact > 0.0 {
                self.min_separation = contact;
            }
        }
        self.species = Some(species);
        self.species_sigma = sigma;
        self
    }

    /// Checked form of [`Self::with_species`].
    ///
    /// # Errors
    ///
    /// [`InvalidConfig`] for a list that does not hold one entry for each
    /// point, a diameter that is not finite and positive, and diameters so
    /// large or so small that a setting made from them leaves its range.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let labels = |species| Config::for_cluster(2).try_with_species(species, None);
    /// assert!(labels(vec![1, 8]).is_ok());
    /// assert!(labels(vec![1]).is_err());
    /// ```
    pub fn try_with_species(
        self,
        species: Vec<u32>,
        sigma: Option<Vec<f64>>,
    ) -> Result<Self, InvalidConfig> {
        let points = format!("n_points = {}", self.n_points);
        self.with_species_named(species, sigma, &points)
    }

    /// [`Self::try_with_species`] with the caller's name for `n_points`.
    pub(crate) fn with_species_named(
        self,
        species: Vec<u32>,
        sigma: Option<Vec<f64>>,
        points: &str,
    ) -> Result<Self, InvalidConfig> {
        one_per_point("species", species.len(), self.n_points, points)?;
        if let Some(sigma) = &sigma {
            diameters("sigmas", sigma, self.n_points, points)?;
        }
        let cfg = self.with_species(species, sigma);
        cfg.check_settings()?;
        Ok(cfg)
    }

    /// Install a rigid centre-and-rotation chart on a preset.
    ///
    /// `n_points` is the number of bodies. The state the hop minimises is
    /// `6 n_points`: centres, then Rodrigues rotations. The orientation
    /// step replaces the Cartesian library. Cartesian surfaces, SOAP, and
    /// point-group completion read those centres as atoms, so they are
    /// cleared. Temperature, allocation, the return screen, depth reward,
    /// and tabu stay on the preset. The container grows to fit the
    /// body-frame site reach. The orientation cap is
    /// `RIGID_ORIENTATION_CAP`.
    ///
    /// # Panics
    ///
    /// On fewer than two bodies. [`Self::try_with_rigid_bodies`] returns an
    /// error.
    pub fn with_rigid_bodies(mut self, geometry: crate::rigid_body::RigidBodyGeometry) -> Self {
        assert!(
            self.n_points >= 2,
            "a rigid cluster needs at least two bodies"
        );
        let reach = geometry.site_reach().max(1.0e-6);
        self.move_library = MoveLibrary::RigidBody {
            n_molecules: self.n_points,
            translate_step: LennardJonesPreset::ALL_POINTS_STEP * self.length_scale,
            rotate_step: super::moves::RIGID_ORIENTATION_CAP,
            local: true,
            reverse_cycles: false,
            relocate: true,
        };
        let contact = 4.0 * reach;
        let span = LennardJonesPreset::CONTAINER_RADIUS
            * contact
            * rgsafemath_core::cbrt_certified(self.n_points as f64);
        if span > self.container {
            self.container = span;
        }
        self.min_separation = (2.8 * reach).max(self.min_separation);
        self.surfaces.clear();
        self.two_phase = None;
        self.soap_mode = SoapProposalMode::Off;
        self.soap_repel = false;
        self.soap_class_residual = false;
        self.symmetrise_on_stall = false;
        self.point_symmetrise = false;
        self.point_symmetrise_on_new = false;
        self.orbit_complete_on_new = false;
        self.orbit_arm = false;
        self.orbit_core = OrbitCore::Fraction;
        self.angular_moves = false;
        self.continuous_symmetry = ContinuousSymmetry::Off;
        self.rigid_body_geometry = Some(geometry);
        self
    }

    /// Checked form of [`Self::with_rigid_bodies`].
    ///
    /// # Errors
    ///
    /// As [`Self::check_points`], and [`InputError::Argument`] for a geometry
    /// so large that a setting made from it leaves its range.
    pub fn try_with_rigid_bodies(
        self,
        geometry: crate::rigid_body::RigidBodyGeometry,
    ) -> Result<Self, InputError> {
        Self::check_points(self.n_points)?;
        let cfg = self.with_rigid_bodies(geometry);
        cfg.check_settings()?;
        Ok(cfg)
    }

    /// [`Config::communicating`]'s search controls on [`Config::for_tip4p`].
    ///
    /// Thompson allocation, the return screen and Recognition carry over.
    /// Orbit completion, symmetrisation and the two-phase surface act on
    /// atom positions, not on centre-and-rotation states, so they stay off.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::communicating_tip4p(6);
    /// assert!(cfg.return_screen);
    /// assert_eq!(cfg.shared_deposits, 0);
    /// ```
    pub fn communicating_tip4p(n_molecules: usize) -> Self {
        let mut cfg = Self::for_tip4p(n_molecules);
        cfg.allocate_moves = true;
        cfg.return_screen = true;
        cfg.shared_deposits = 0;
        cfg.shared_visit_policy = crate::methods::minima_hopping::SharedVisitPolicy::Recognition;
        cfg
    }

    /// [`Config::recommended`]'s search controls on [`Config::for_tip4p`].
    ///
    /// Thompson allocation with depth reward, the return screen and tabu
    /// on stall carry over; the atom-position moves stay off, as in
    /// [`Config::communicating_tip4p`].
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::recommended_tip4p(6);
    /// assert!(cfg.allocate_moves);
    /// assert!(!cfg.depth_reward && !cfg.return_screen);
    /// ```
    pub fn recommended_tip4p(n_molecules: usize) -> Self {
        let mut cfg = Self::for_tip4p(n_molecules);
        cfg.polish_on_improve = false;
        // Depth reward, stall tabu and the return screen are the atomic
        // Lennard-Jones controls. On rigid TIP4P they pin the walk in a
        // cage about 5 kJ/mol above the Wales-Hodges minimum, and further
        // calls do not leave it. The Wales-Hodges translation, rotation
        // and cycle reversal already on `for_tip4p` do leave.
        cfg.allocate_moves = true;
        cfg.depth_reward = false;
        cfg.tabu_on_stall = false;
        cfg.return_screen = false;
        cfg
    }

    /// Species-aware molecular preset with rigid groups.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let cfg = Config::for_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
    /// assert_eq!(cfg.n_points, 3);
    /// assert!(!cfg.ring_moves);
    /// ```
    pub fn for_molecular(species: Vec<u32>, groups: Vec<Vec<usize>>, energy_scale: f64) -> Self {
        assert!(!species.is_empty(), "species must not be empty");
        let length_scale = MolecularPreset::COVALENT_DIAMETER
            * species
                .iter()
                .copied()
                .map(covalent_radius)
                .fold(0.0_f64, f64::max);
        assert!(length_scale > 0.0, "species must have known covalent radii");
        let mut cfg = Self::with_scales(species.len(), length_scale, energy_scale);
        cfg.group_cutoff = MolecularPreset::GROUP_CUTOFF * length_scale;
        let is_water = groups.iter().all(|g| g.len() == 3)
            && groups.iter().enumerate().all(|(i, g)| {
                g.iter()
                    .zip([8u32, 1, 1])
                    .all(|(&a, z)| species.get(a).copied() == Some(z))
                    || g.iter()
                        .zip([8u32, 1, 1])
                        .all(|(&a, z)| species.get(3 * i + (a - g[0])).copied() == Some(z))
            });
        cfg.move_library = MoveLibrary::Molecular {
            groups: groups.clone(),
            reactive: false,
            reverse_cycles: is_water,
        };
        cfg.species = Some(species);
        cfg
    }

    /// Whether a configuration for `n` points can be built.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for fewer than two points or a state length
    /// that overflows, and [`InputError::Memory`] for a state that the
    /// allocator cannot hold.
    pub fn check_points(n: usize) -> Result<(), InputError> {
        input::at_least("n", n, 2)?;
        let len = crate::memory::state_len(n, 6).map_err(|_| {
            input::argument(format!(
                "n = {n} is too large: 6*n does not fit in a machine word"
            ))
        })?;
        crate::memory::reserve_vectors(len, 2).map_err(|err| {
            InputError::Memory(format!("n = {n} needs two vectors of {len} numbers: {err}"))
        })
    }

    /// Checked form of the presets that take a number of points.
    ///
    /// # Errors
    ///
    /// As [`Self::check_points`].
    ///
    /// ```
    /// use anneal_core::InputError;
    /// use anneal_core::methods::cluster_hopping::Config;
    /// assert_eq!(Config::try_for_points(3, Config::for_tip4p)?.n_points, 3);
    /// let huge = Config::try_for_points(1 << 50, Config::for_tip4p);
    /// assert!(matches!(huge, Err(InputError::Memory(_))));
    /// # Ok::<(), InputError>(())
    /// ```
    pub fn try_for_points(
        n: usize,
        preset: impl FnOnce(usize) -> Self,
    ) -> Result<Self, InputError> {
        Self::check_points(n)?;
        Ok(preset(n))
    }

    /// Checked form of the presets that take a length and an energy scale,
    /// such as [`Self::with_scales`] and [`Self::recommended_with_scales`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a scale that is not finite and positive
    /// and for scales so large or so small that a setting made from them
    /// leaves its range, and as [`Self::check_points`].
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let scaled = |length| Config::try_for_scales(13, length, 1.0, Config::with_scales);
    /// assert_eq!(scaled(1.5).unwrap().length_scale, 1.5);
    /// for length in [0.0, -1.0, f64::NAN, 1e308] {
    ///     assert!(scaled(length).is_err());
    /// }
    /// ```
    pub fn try_for_scales(
        n: usize,
        length_scale: f64,
        energy_scale: f64,
        preset: impl FnOnce(usize, f64, f64) -> Self,
    ) -> Result<Self, InputError> {
        POSITIVE.check("length_scale", length_scale)?;
        POSITIVE.check("energy_scale", energy_scale)?;
        let cfg = Self::try_for_points(n, |n| preset(n, length_scale, energy_scale))?;
        cfg.check_settings()?;
        Ok(cfg)
    }

    /// Checked form of [`Self::for_molecular`].
    ///
    /// # Errors
    ///
    /// [`InvalidConfig`] for no `species` or only species without a covalent
    /// radius, an `energy_scale` that is not finite and positive, or groups
    /// that [`check_molecular_groups`] refuses.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let water = |groups| Config::try_for_molecular(vec![8, 1, 1], groups, 1.0);
    /// assert!(water(vec![vec![0, 1, 2]]).is_ok());
    /// let refusal = water(vec![vec![2, 1, 0]]).unwrap_err();
    /// assert!(refusal.0.contains("increasing order"));
    /// ```
    pub fn try_for_molecular(
        species: Vec<u32>,
        groups: Vec<Vec<usize>>,
        energy_scale: f64,
    ) -> Result<Self, InvalidConfig> {
        check_molecular_parts(&species, &groups, energy_scale)?;
        Ok(Self::for_molecular(species, groups, energy_scale))
    }

    /// Checked form of [`Self::recommended_molecular`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_for_molecular`].
    pub fn try_recommended_molecular(
        species: Vec<u32>,
        groups: Vec<Vec<usize>>,
        energy_scale: f64,
    ) -> Result<Self, InvalidConfig> {
        check_molecular_parts(&species, &groups, energy_scale)?;
        Ok(Self::recommended_molecular(species, groups, energy_scale))
    }

    /// Measured allocation and stall controls over a molecular move library.
    ///
    /// SOAP is the same observed-cloud residual as the cluster hop:
    /// `2p − μ` within each observed atomic number. No CNA, no fcc
    /// prototype. A slab sets `active_region`; frozen atoms stay as
    /// SOAP neighbours and do not move.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// use anneal_core::methods::tric_opt::LocalStep;
    /// let cfg = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
    /// assert!(cfg.ring_moves && cfg.hold_stereocentres && cfg.measured_energy_scale);
    /// assert_eq!(cfg.local_step, LocalStep::Auto);
    /// ```
    pub fn recommended_molecular(
        species: Vec<u32>,
        groups: Vec<Vec<usize>>,
        energy_scale: f64,
    ) -> Self {
        let mut cfg = Self::for_molecular(species, groups, energy_scale);
        cfg.polish_on_improve = false;
        cfg.allocate_moves = true;
        cfg.depth_reward = true;
        cfg.tabu_on_stall = true;
        cfg.soap_class_residual = false;
        cfg.soap_mode = SoapProposalMode::Flexible;
        cfg.adaptive_height = true;
        cfg.height_revisits = 20.0;
        // The reduced-unit gate is 1e-3 where forces are order one. A
        // GFN-class force is eV per angstrom, and an iteration-capped
        // quasi-Newton step leaves a maximum component near 1e-2.
        cfg.record_gradient = 5.0e-2;
        // A TRIC quench takes about half the calls of a Cartesian one, and
        // its steps cost more than a cheap force field's call. The opening
        // quench times both.
        cfg.local_step = crate::methods::tric_opt::LocalStep::Auto;
        // Without crankshafts every quench keeps the start's ring pucker and
        // macrocycle backbone. A molecule without a flexible ring draws the
        // same hops either way.
        cfg.ring_moves = true;
        // A conformer search keeps the molecule it was given; a centre the
        // quench pushes through its plane is another one.
        cfg.hold_stereocentres = true;
        // The binding declares an energy scale of one; a conformer
        // landscape in electronvolts is a few hundredths of that.
        cfg.measured_energy_scale = true;
        // Pair-spectrum basins, as on the atomic recommended preset.
        // Unit mean SOAP at merge 0.10 is `packing_superbasin`, measured
        // on LJ75. Compiling that library must not retarget this preset.
        cfg
    }

    /// The same search with each flexible molecule as one group, when
    /// declared groups are covalently bonded to one another in `start`.
    ///
    /// A molecular library treats its groups as molecules: only atoms that
    /// share a group are bonded, the rest are contacts. Groups cut from one
    /// molecule at its rotatable bonds then hold every such bond to a
    /// contact floor longer than the bond, and the call wall refuses the
    /// molecule as it stands. The returned configuration merges the groups
    /// of each covalent fragment of `start` into one group, whose torsions
    /// the molecular library turns.
    ///
    /// A declared start whose own bonds are longer than
    /// [`Config::bond_tolerance`] widens the tolerance to hold them (see
    /// `start_bond_tolerance`); otherwise the bond screen would refuse the
    /// caller's geometry before its first call. `None` when the tolerance
    /// stands and no two declared groups share a fragment, so a molecular
    /// cluster keeps its configuration unchanged.
    pub fn with_flexible_molecules(&self, start: ArrayView1<f64>) -> Option<Self> {
        let MoveLibrary::Molecular {
            groups,
            reactive: false,
            reverse_cycles,
        } = &self.move_library
        else {
            return None;
        };
        let species = self.species.as_deref()?;
        if start.len() != 3 * species.len() {
            return None;
        }
        let tolerance = start_bond_tolerance(start, species, groups, self.bond_tolerance);
        let widened = tolerance > self.bond_tolerance;
        if groups.len() < 2 {
            return widened.then(|| {
                let mut cfg = self.clone();
                cfg.bond_tolerance = tolerance;
                cfg
            });
        }
        let mut fragment_of = vec![usize::MAX; species.len()];
        for (f, atoms) in connectivity_groups_z(start, species, tolerance)
            .iter()
            .enumerate()
        {
            for &a in atoms {
                fragment_of[a] = f;
            }
        }
        let mut molecules: Vec<(usize, Vec<usize>)> = Vec::new();
        for atoms in groups {
            let fragment = atoms
                .iter()
                .find_map(|&a| fragment_of.get(a).copied())
                .unwrap_or(usize::MAX);
            match molecules
                .iter_mut()
                .find(|(f, _)| *f == fragment && fragment != usize::MAX)
            {
                Some((_, molecule)) => molecule.extend_from_slice(atoms),
                None => molecules.push((fragment, atoms.clone())),
            }
        }
        if molecules.len() == groups.len() {
            return widened.then(|| {
                let mut cfg = self.clone();
                cfg.bond_tolerance = tolerance;
                cfg
            });
        }
        let mut cfg = self.clone();
        cfg.bond_tolerance = tolerance;
        let groups: Vec<Vec<usize>> = molecules
            .into_iter()
            .map(|(_, mut molecule)| {
                molecule.sort_unstable();
                molecule
            })
            .collect();
        // One free molecule turns its torsions, which check their own
        // contacts. The SOAP pullback moves atoms along the descriptor
        // gradient regardless of their bonds, or, retracted onto the one
        // group, carries the molecule whole, and pays for the expansion
        // before the overlap gate sees the proposal.
        if groups.len() == 1
            && groups[0].len() >= 4
            && super::moves::mobile_atoms(&cfg, &groups).is_none()
        {
            cfg.prior_soap = false;
        }
        cfg.move_library = MoveLibrary::Molecular {
            groups,
            reactive: false,
            reverse_cycles: *reverse_cycles,
        };
        Some(cfg)
    }

    /// Why the search cannot run this configuration, if it cannot.
    ///
    /// Covers the combinations the search used to assert on: delayed
    /// acceptance over a replica ladder, molecular groups that
    /// `check_molecular_groups` refuses for `n_points` atoms, a call
    /// floor that is not a positive distance or whose elements do not name
    /// every point, a continuous-symmetry projection it cannot apply,
    /// shape keying without the `ira` feature, a setting that is NaN or
    /// outside what the search can use, and a list or a nested configuration
    /// made for another number of points. The search entry points return
    /// [`super::SearchError::InvalidConfig`] for the same reasons.
    /// [`Self::check_settings`] holds the settings to their documented ranges.
    ///
    /// ```
    /// use anneal_core::methods::cluster_hopping::Config;
    /// let mut cfg = Config::recommended(13);
    /// assert!(cfg.validate().is_ok());
    /// cfg.delayed_acceptance = true;
    /// cfg.replicas = 2;
    /// assert!(cfg.validate().is_err());
    /// ```
    pub fn validate(&self) -> Result<(), InvalidConfig> {
        if self.delayed_acceptance && self.replicas > 1 {
            return Err(InvalidConfig(format!(
                "delayed acceptance needs a single chain, not replicas={}: a hop its \
                 surrogate decides weighs the bare energy and one it abstains on weighs \
                 the biases, so no swap between rungs can be balanced",
                self.replicas
            )));
        }
        if let MoveLibrary::Molecular { groups, .. } = &self.move_library {
            check_molecular_groups(groups, self.n_points)?;
        }
        if let Some(floor) = self.call_floor
            && !(floor.is_finite() && floor > 0.0)
        {
            return Err(InvalidConfig(format!(
                "the call floor must be a finite positive distance, not {floor}"
            )));
        }
        if let Some(elements) = self.call_floor_elements.as_ref()
            && elements.len() != self.n_points
        {
            return Err(InvalidConfig(format!(
                "the call-floor elements name {} points but the config has {}",
                elements.len(),
                self.n_points
            )));
        }
        if let ContinuousSymmetry::Inversion { interval }
        | ContinuousSymmetry::Measure { interval, .. } = self.continuous_symmetry
        {
            if interval == 0 {
                return Err(InvalidConfig(
                    "continuous-symmetry interval must be positive".into(),
                ));
            }
            if self.active_region.is_some() || self.frozen.is_some() {
                return Err(InvalidConfig(
                    "continuous-symmetry projection requires a free non-periodic point set".into(),
                ));
            }
            if let Some(species) = self.species.as_ref()
                && species.len() != self.n_points
            {
                return Err(InvalidConfig(format!(
                    "continuous-symmetry classes have {} labels but the config has {} points",
                    species.len(),
                    self.n_points
                )));
            }
        }
        if cfg!(not(feature = "ira")) && self.shape_keyed {
            return Err(InvalidConfig(
                "shape keying needs the `ira` feature; without it the threshold would \
                 silently remain a descriptor-space number"
                    .into(),
            ));
        }
        self.check_searchable()
    }

    /// Radius of the preset's initial cluster sphere.
    pub fn start_radius(&self) -> f64 {
        self.container
    }

    /// Liquid-density start radius scaled by [`Self::length_scale`], species
    /// diameters, and [`Self::min_separation`].
    pub fn liquid_start_radius(&self, n: usize) -> f64 {
        let unit = super::liquid_sphere_radius(n);
        let sep_scale = if self.min_separation.is_finite() && self.min_separation > 0.0 {
            self.min_separation / LennardJonesPreset::MIN_SEPARATION
        } else {
            1.0
        };
        let sigma_scale = self
            .species_sigma
            .as_ref()
            .and_then(|vals| vals.iter().copied().reduce(f64::max))
            .unwrap_or(1.0)
            .max(1.0);
        let scale = (self.length_scale * sigma_scale).max(sep_scale);
        if scale == 1.0 { unit } else { unit * scale }
    }

    /// Draw a non-overlapping liquid-density start scaled for `n` points.
    pub(crate) fn scaled_liquid_start<R: Rng + ?Sized>(
        &self,
        n: usize,
        rng: &mut R,
    ) -> Array1<f64> {
        random_cluster_in_radius(n, self.liquid_start_radius(n), self.min_separation, rng)
    }

    /// Proposal mixture for use by the general [`crate::sampler::Sampler`].
    pub fn proposal_kernel(&self) -> ClusterProposal {
        ClusterProposal::new(self.move_library.kernels(self))
    }
}

/// Widest bond-matrix tolerance a start may claim for its declared bonds.
///
/// A tetrahedral 1-3 C···C contact sits at 1.64 of the summed single-bond
/// radii, the shortest non-bond the rule must not link; 1.5 stays below it.
pub const MAX_START_BOND_TOLERANCE: f64 = 1.5;

/// Bond-matrix tolerance that keeps every declared atom of `start` bonded.
///
/// Each atom of a declared group of two or more is bonded to its nearest
/// partner in that group. An embedder that skips force-field cleanup can
/// leave such a bond past `tolerance`: an ETKDG start of a macrocycle held a
/// C–H at 1.30 of the radii sum, finite on the force field, and the bond
/// screen refused that start without a call. The result is the largest such
/// ratio, a hair above it, when that exceeds `tolerance`. A start that needs
/// more than [`MAX_START_BOND_TOLERANCE`] is broken as given and keeps
/// `tolerance`.
pub fn start_bond_tolerance(
    start: ArrayView1<f64>,
    species: &[u32],
    groups: &[Vec<usize>],
    tolerance: f64,
) -> f64 {
    let n = species.len().min(start.len() / 3);
    let mut needed = tolerance;
    for atoms in groups.iter().filter(|atoms| atoms.len() >= 2) {
        for &a in atoms.iter().filter(|&&a| a < n) {
            let nearest = atoms
                .iter()
                .filter(|&&b| b != a && b < n)
                .filter_map(|&b| {
                    let sum = super::moves::covalent_radius(species[a])
                        + super::moves::covalent_radius(species[b]);
                    (sum > 0.0).then(|| {
                        let square: f64 = (0..3)
                            .map(|k| (start[3 * a + k] - start[3 * b + k]).powi(2))
                            .sum();
                        square.sqrt() / sum
                    })
                })
                .fold(f64::INFINITY, f64::min);
            if nearest.is_finite() && nearest > needed {
                needed = nearest;
            }
        }
    }
    if needed <= tolerance || needed > MAX_START_BOND_TOLERANCE {
        return tolerance;
    }
    needed * (1.0 + 1.0e-6)
}

#[cfg(test)]
mod coverage_behaviour {
    use super::{ArmSelection, Config, Keying, OrbitCore};

    #[test]
    fn the_recommended_molecular_preset_chooses_its_quench() {
        use crate::methods::tric_opt::LocalStep;
        let groups = vec![vec![0, 1, 2], vec![3, 4, 5]];
        let species = vec![8, 1, 1, 8, 1, 1];
        let recommended = Config::recommended_molecular(species.clone(), groups.clone(), 1.0);
        assert_eq!(recommended.local_step, LocalStep::Auto);
        assert!(recommended.hold_stereocentres);
        assert!(recommended.measured_energy_scale);
        assert!(
            recommended
                .resolved_json()
                .unwrap()
                .contains("\"local_step\":\"auto\"")
        );
        assert_eq!(
            Config::for_molecular(species, groups, 1.0).local_step,
            LocalStep::Lbfgs
        );
        assert_eq!(Config::recommended(13).local_step, LocalStep::Lbfgs);
    }

    #[test]
    fn recommended_adaptive_stays_off_the_default_preset() {
        let base = Config::recommended(38);
        assert!(!base.adaptive_search);
        assert!(!base.stream_hold);
        assert_eq!(base.replicas, 1);
        let base_json = base.resolved_json().unwrap();
        assert!(!base_json.contains("adaptive_search"));
        assert!(!base_json.contains("stream_hold"));
        let adaptive = Config::recommended_adaptive(38);
        assert!(adaptive.adaptive_search);
        assert!(adaptive.stream_hold);
        assert_eq!(adaptive.replicas, 2);
        assert_eq!(adaptive.ladder_mode, super::LadderMode::NonReversible);
        assert_eq!(adaptive.ladder_top, 2.0);
        assert_ne!(
            base.resolved_sha256().unwrap(),
            adaptive.resolved_sha256().unwrap()
        );
    }

    #[test]
    fn morphology_keying_carries_its_own_deposition_width() {
        assert!(Keying::Q4.is_morphology());
        assert!(Keying::Q4Q6.is_morphology());
        assert!(Keying::Soap.is_morphology());
        assert!(Keying::Coordination.is_morphology());
        assert!(!Keying::Distances.is_morphology());
        assert!(!Keying::Triplet.is_morphology());
        assert_eq!(Keying::Q4.default_merge_radius(), Some(0.01));
        assert_eq!(Keying::Q4Q6.default_merge_radius(), Some(0.01));
        assert_eq!(Keying::Soap.default_merge_radius(), Some(0.25));
        assert_eq!(Keying::Coordination.default_merge_radius(), Some(0.5));
        assert_eq!(Keying::Distances.default_merge_radius(), None);
        assert_eq!(Keying::SoapPacking.default_merge_radius(), None);
    }

    #[test]
    fn one_repeated_label_is_an_unlabeled_packing() {
        let blank = Config::recommended(8);
        assert!(blank.monoatomic());
        assert!(blank.packing_cna_applies());
        assert!(!blank.budget_window);
        let pure = Config::recommended(8).with_species(vec![79; 8], None);
        assert!(pure.monoatomic());
        assert!(pure.packing_cna_applies());
        assert!(!pure.budget_window);
        let mixed = Config::recommended(8).with_species(vec![29, 29, 29, 29, 79, 79, 79, 79], None);
        assert!(!mixed.monoatomic());
        assert!(!mixed.packing_cna_applies());
        assert!(!mixed.budget_window);
        assert!(!Config::recommended_tip4p(4).packing_cna_applies());
        assert!(
            !Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0)
                .packing_cna_applies()
        );
    }

    #[test]
    fn bonded_groups_search_as_one_molecule() {
        let cfg = Config::recommended_molecular(vec![6, 6, 6], vec![vec![0], vec![1, 2]], 1.0);
        let x = ndarray::array![0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 2.2, 1.2, 0.0];
        let flexible = cfg
            .with_flexible_molecules(x.view())
            .expect("bonded groups");
        assert_eq!(
            flexible.move_library.declared_groups(),
            Some(&[vec![0usize, 1, 2]][..])
        );
        assert!(flexible.with_flexible_molecules(x.view()).is_none());
        let water = Config::recommended_molecular(
            vec![8, 1, 1, 8, 1, 1],
            vec![vec![0, 1, 2], vec![3, 4, 5]],
            1.0,
        );
        let dimer = ndarray::array![
            0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0, 3.10, 0.15, 0.08, 3.98, 0.40, -0.05,
            2.82, 1.05, 0.18
        ];
        assert!(water.with_flexible_molecules(dimer.view()).is_none());
    }

    #[test]
    fn a_long_declared_bond_widens_the_tolerance_up_to_the_cap() {
        use super::{MAX_START_BOND_TOLERANCE, start_bond_tolerance};
        let groups = vec![vec![0usize, 1, 2], vec![3usize]];
        // C–H at 1.40 Å, 1.308 of the 1.07 Å radii sum.
        let long = ndarray::array![0.0, 0.0, 0.0, 1.09, 0.0, 0.0, 0.0, 1.40, 0.0, 6.0, 0.0, 0.0];
        let widened = start_bond_tolerance(long.view(), &[6, 1, 1, 6], &groups, 1.25);
        assert!((widened - 1.40 / 1.07).abs() < 1.0e-5, "{widened}");
        let cfg = Config::recommended_molecular(vec![6, 1, 1, 6], groups.clone(), 1.0);
        let fitted = cfg.with_flexible_molecules(long.view()).expect("widened");
        assert!((fitted.bond_tolerance - widened).abs() < 1.0e-12);
        assert_eq!(fitted.move_library.declared_groups(), Some(&groups[..]));
        let normal = ndarray::array![0.0, 0.0, 0.0, 1.09, 0.0, 0.0, 0.0, 1.09, 0.0, 6.0, 0.0, 0.0];
        assert_eq!(
            start_bond_tolerance(normal.view(), &[6, 1, 1, 6], &groups, 1.25),
            1.25
        );
        assert!(cfg.with_flexible_molecules(normal.view()).is_none());
        let far = (MAX_START_BOND_TOLERANCE + 0.1) * 1.07;
        let broken = ndarray::array![0.0, 0.0, 0.0, 1.09, 0.0, 0.0, 0.0, far, 0.0, 6.0, 0.0, 0.0];
        assert_eq!(
            start_bond_tolerance(broken.view(), &[6, 1, 1, 6], &groups, 1.25),
            1.25
        );
    }

    #[test]
    fn lennard_jones_and_tip4p_scan_the_basin_every_step() {
        assert_eq!(Config::recommended(13).basin_stride, 1);
        assert_eq!(Config::recommended_tip4p(4).basin_stride, 1);
        assert_eq!(Config::for_tip4p(4).basin_stride, 1);
    }

    #[test]
    fn scaled_cluster_constructor_keeps_the_complete_preset() {
        let reduced = Config::for_cluster(13);
        let scaled = Config::for_cluster_with_scales(13, 1.0, 1.0);
        assert_eq!(
            serde_json::to_value(&scaled).expect("scaled preset"),
            serde_json::to_value(&reduced).expect("reduced preset")
        );

        let physical = Config::for_cluster_with_scales(13, 2.0, 3.0);
        assert!(physical.bayes_screen);
        assert!(matches!(physical.orbit_core, OrbitCore::Both(_)));
        assert_eq!(physical.length_scale, 2.0);
        assert_eq!(physical.energy_scale, 3.0);
    }

    #[test]
    fn a_resolved_preset_has_a_hex_digest() {
        let digest = Config::for_tip4p(2).resolved_sha256().expect("json");
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|ch| ch.is_ascii_hexdigit()));
    }

    #[test]
    fn tip4p_presets_keep_the_rigid_search_controls() {
        let communicating = Config::communicating_tip4p(3);
        assert!(communicating.allocate_moves);
        assert!(communicating.return_screen);
        assert_eq!(communicating.shared_deposits, 0);
        let recommended = Config::recommended_tip4p(4);
        assert!(!recommended.depth_reward);
        assert_eq!(recommended.arm_selection, ArmSelection::Posterior);
        assert!(!recommended.tabu_on_stall);
        assert!(!recommended.return_screen);
        assert!(recommended.allocate_moves);
    }

    #[test]
    fn species_diameters_widen_the_neighbour_shell() {
        let bare = Config::with_scales(2, 1.0, 1.0);
        let labeled = bare.clone().with_species(vec![1, 8], None);
        assert_eq!(labeled.species, Some(vec![1, 8]));
        assert!(labeled.species_sigma.is_none());
        assert_eq!(labeled.neighbour_cutoff, bare.neighbour_cutoff);
        let wide = Config::with_scales(2, 1.0, 1.0).with_species(vec![1, 8], Some(vec![1.5, 2.5]));
        assert!(wide.neighbour_cutoff > bare.neighbour_cutoff);
        assert!(wide.min_separation > 0.0);
    }

    #[test]
    fn a_water_group_in_local_indices_selects_the_cycle_arm() {
        let cfg = Config::for_molecular(vec![6, 6, 6, 8, 1, 1], vec![vec![3, 4, 5]], 1.0);
        match cfg.move_library {
            super::MoveLibrary::Molecular { reverse_cycles, .. } => assert!(reverse_cycles),
            other => panic!("molecular library, got {other:?}"),
        }
    }

    #[test]
    fn a_rigid_chart_replaces_the_cartesian_library() {
        let geometry = crate::rigid_body::RigidBodyGeometry::new(vec![[0.1, 0.0, 0.0]], vec![8])
            .expect("site");
        let cfg = Config::with_scales(2, 1.0, 1.0).with_rigid_bodies(geometry);
        assert!(cfg.rigid_body_geometry.is_some());
        assert!(!cfg.angular_moves);
    }

    #[test]
    #[should_panic(expected = "length_scale must be finite and positive")]
    fn a_non_positive_length_scale_is_refused() {
        let _ = Config::with_scales(2, 0.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "energy_scale must be finite and positive")]
    fn a_non_finite_energy_scale_is_refused() {
        let _ = Config::with_scales(2, 1.0, f64::NAN);
    }

    #[test]
    #[should_panic(expected = "at least two waters")]
    fn one_water_is_not_a_tip4p_cluster() {
        let _ = Config::for_tip4p(1);
    }

    #[test]
    #[should_panic(expected = "species length must match")]
    fn a_species_list_must_name_every_point() {
        let _ = Config::with_scales(2, 1.0, 1.0).with_species(vec![1], None);
    }

    #[test]
    #[should_panic(expected = "sigma length must match")]
    fn a_diameter_list_must_name_every_point() {
        let _ = Config::with_scales(2, 1.0, 1.0).with_species(vec![1, 8], Some(vec![1.0]));
    }

    #[test]
    #[should_panic(expected = "sigma must be finite and positive")]
    fn a_non_positive_diameter_is_refused() {
        let _ = Config::with_scales(2, 1.0, 1.0).with_species(vec![1, 8], Some(vec![1.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "at least two bodies")]
    fn one_body_is_not_a_rigid_cluster() {
        let geometry = crate::rigid_body::RigidBodyGeometry::new(vec![[0.1, 0.0, 0.0]], vec![8])
            .expect("site");
        let _ = Config::with_scales(1, 1.0, 1.0).with_rigid_bodies(geometry);
    }
}
