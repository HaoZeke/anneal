//! Validated-minimum history for cooperating optimization chains.

use std::sync::Mutex;
use std::time::Instant;

use ndarray::{Array1, ArrayView1};

use crate::descriptor_space::{DescriptorError, DescriptorSpace, DescriptorVector};
use crate::exact_identity::{self, Minimum, Structure};
use crate::methods::cluster_hopping::QuenchBoundary;
use crate::pes_exploration::{
    ExactStructureRelation, ExactStructureWitness, MinimumAdmission, StructureContext,
    StructureView,
};

/// Exact identity and accumulated visits returned to an escape controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistoryObservation {
    /// Descriptor-ordered, exact-witness identity decision.
    pub minimum: MinimumAdmission,
    /// Visits to this minimum, including the submitted observation.
    pub visits: u64,
}

/// A history observation could not be admitted.
#[derive(Debug, thiserror::Error)]
pub enum MinimumHistoryError {
    /// The gradient certificate needs a finite positive tolerance.
    #[error("minimum history requires a finite positive gradient tolerance")]
    InvalidTolerance,
    /// The charged quench has no sufficient fresh minimum certificate.
    #[error("minimum history requires a validated converged quench")]
    RejectedMinimum,
    /// Incompatible descriptor metadata prevents identity retrieval.
    #[error(transparent)]
    Descriptor(#[from] DescriptorError),
    /// The observation count cannot be represented.
    #[error("minimum history visit counter overflow")]
    CounterOverflow,
    /// Accepted membership requires an admitted minimum identity.
    #[error("minimum history has no identity {0}")]
    UnknownMinimum(usize),
}

/// A minimum of the history: the lowest representative that was observed.
struct KnownMinimum {
    energy: f64,
    coordinates: Array1<f64>,
    context: StructureContext,
    descriptor: DescriptorVector,
}

impl Structure for KnownMinimum {
    fn distance(&self, other: &Self) -> Result<f64, DescriptorError> {
        self.descriptor.distance(&other.descriptor)
    }

    fn is_same<W: ExactStructureWitness + ?Sized>(&self, other: &Self, witness: &W) -> bool {
        witness.equivalent_structures(
            self.context.view(self.coordinates.view()),
            other.context.view(other.coordinates.view()),
        )
    }
}

impl Minimum for KnownMinimum {
    fn energy(&self) -> f64 {
        self.energy
    }
}

/// Shared search memory without state adoption or an acceptance policy.
///
/// A private instance gives the isolated-chain comparison; serializing access
/// to one instance shares the same identity and visit rules across replicas.
/// Descriptors order the exact witness checks. Descriptor distance and
/// packing-family membership never decide minimum identity.
pub struct MinimumHistory {
    minima: Vec<KnownMinimum>,
    visits: Vec<u64>,
    accepted_visits: Vec<u64>,
    completed: Vec<bool>,
    total_visits: u64,
    gradient_tolerance: f64,
}

impl MinimumHistory {
    /// Empty history with the caller's minimum-certificate tolerance.
    pub fn new(gradient_tolerance: f64) -> Result<Self, MinimumHistoryError> {
        if !gradient_tolerance.is_finite() || gradient_tolerance <= 0.0 {
            return Err(MinimumHistoryError::InvalidTolerance);
        }
        Ok(Self {
            minima: Vec::new(),
            visits: Vec::new(),
            accepted_visits: Vec::new(),
            completed: Vec::new(),
            total_visits: 0,
            gradient_tolerance,
        })
    }

    /// Number of exact minimum identities in the shared history.
    pub fn minimum_count(&self) -> usize {
        self.minima.len()
    }

    /// Number of validated observations, including replica initializations.
    pub fn total_visits(&self) -> u64 {
        self.total_visits
    }

    /// Number of exact identities adopted by at least one chain.
    pub fn accepted_count(&self) -> usize {
        self.accepted_visits
            .iter()
            .filter(|visits| **visits > 0)
            .count()
    }

    /// Observations since first adoption, including that accepted visit.
    ///
    /// Zero denotes an archived proposal that no chain has accepted. Such a
    /// proposal remains eligible for an adaptive energy-threshold trial.
    pub fn accepted_visits(&self, minimum: usize) -> Option<u64> {
        self.accepted_visits.get(minimum).copied()
    }

    /// Publishes adoption without treating rejected proposals as visited states.
    ///
    /// Registration is idempotent. A shared caller holds its history lock
    /// across observation, threshold decision, and this publication.
    pub fn mark_accepted(&mut self, minimum: usize) -> Result<(), MinimumHistoryError> {
        let visits = self
            .accepted_visits
            .get_mut(minimum)
            .ok_or(MinimumHistoryError::UnknownMinimum(minimum))?;
        *visits = (*visits).max(1);
        Ok(())
    }

    /// Claims the orbit completion of `minimum` for the calling chain.
    ///
    /// True the first time only. A completion depends on the minimum and
    /// not on the chain that reached it, so when a second chain completes the
    /// same identity, it pays for products the history already has.
    pub fn claim_completion(&mut self, minimum: usize) -> Result<bool, MinimumHistoryError> {
        let done = self
            .completed
            .get_mut(minimum)
            .ok_or(MinimumHistoryError::UnknownMinimum(minimum))?;
        Ok(!std::mem::replace(done, true))
    }

    /// Admit one charged minimum certificate and return only search history.
    pub fn observe<W: ExactStructureWitness + ?Sized>(
        &mut self,
        quench: &QuenchBoundary,
        descriptor: DescriptorVector,
        context: StructureContext,
        witness: &W,
    ) -> Result<HistoryObservation, MinimumHistoryError> {
        let gradient = quench
            .gradient()
            .ok_or(MinimumHistoryError::RejectedMinimum)?;
        let max_gradient = gradient.iter().map(|value| value.abs()).fold(0.0, f64::max);
        if max_gradient >= self.gradient_tolerance {
            return Err(MinimumHistoryError::RejectedMinimum);
        }
        let total_visits = self
            .total_visits
            .checked_add(1)
            .ok_or(MinimumHistoryError::CounterOverflow)?;
        let observed = KnownMinimum {
            energy: quench.energy(),
            coordinates: quench.state().to_owned(),
            context,
            descriptor,
        };
        let (id, place) = exact_identity::admit(&mut self.minima, observed, witness)?;
        let minimum = MinimumAdmission::new(id, place);
        if minimum.is_new {
            self.visits.push(0);
            self.accepted_visits.push(0);
            self.completed.push(false);
        }
        // Every basin count is bounded by the checked total observation count.
        self.visits[minimum.id] += 1;
        if self.accepted_visits[minimum.id] > 0 {
            self.accepted_visits[minimum.id] += 1;
        }
        self.total_visits = total_visits;
        Ok(HistoryObservation {
            minimum,
            visits: self.visits[minimum.id],
        })
    }
}

/// Which visits count as history when a chain classifies a reached minimum.
///
/// Goedecker's 2004 algorithm inserts a minimum into the history only after
/// threshold acceptance. Counting every certified observation instead spreads
/// exclusion to structures no chain ever stood in, which is a different
/// control. Both are kept so a comparison names which one it ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryMembership {
    /// Minima some chain has adopted count; archived proposals stay eligible.
    Accepted,
    /// Every certified observation counts, adopted or not.
    Observed,
}

impl HistoryMembership {
    /// Label used in run records.
    pub fn name(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Observed => "observed-exclusion",
        }
    }

    /// Parses the record label; `None` is the accepted-history default.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value {
            None | Some("accepted") => Ok(Self::Accepted),
            Some("observed-exclusion") => Ok(Self::Observed),
            Some(other) => Err(format!(
                "invalid history policy {other:?}; expected accepted or observed-exclusion"
            )),
        }
    }
}

/// Membership decision for escape feedback under one policy.
///
/// Returns whether the minimum counts as new and the visit count the
/// feedback should scale by, both including the observation just made.
pub fn history_feedback_membership(
    policy: HistoryMembership,
    first_observation: bool,
    observed_visits: u64,
    accepted_visits: u64,
) -> (bool, u64) {
    match policy {
        HistoryMembership::Accepted => (accepted_visits == 0, accepted_visits),
        HistoryMembership::Observed => (first_observation, observed_visits),
    }
}

/// What one validated quench told the hop loop about the population's history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryReport {
    /// Exact minimum identity in the history.
    pub minimum: usize,
    /// Whether the minimum is new under the configured membership policy.
    pub is_new: bool,
    /// Visits under the policy, including this observation.
    pub visits: u64,
    /// Certified observations of this minimum by every chain, including this one.
    pub observed_visits: u64,
    /// Whether this observation created the exact identity.
    pub first_observation: bool,
}

/// Hop-loop side of a minimum history, private or shared.
///
/// The loop reports every certified quench it lands on and every state it
/// adopts. It receives identity and counts only: no coordinates, no
/// instruction to move. A private implementation is the isolated control;
/// one behind a lock shared by several chains is the communicating arm.
pub trait HistoryHook {
    /// Admits a certified minimum and returns its history.
    ///
    /// `gradient` is the fresh validation gradient of `state`. `None` means
    /// the history refused the observation, which the loop treats as no
    /// information rather than as a rejected structure.
    fn observe(
        &mut self,
        energy: f64,
        state: ArrayView1<f64>,
        gradient: ArrayView1<f64>,
    ) -> Option<HistoryReport>;

    /// Publishes that the chain now stands in `minimum`.
    fn mark_accepted(&mut self, minimum: usize);

    /// Whether this chain should complete the orbit of `minimum`.
    ///
    /// True when no chain sharing the history has claimed it. When a history
    /// keeps no claims, it returns true and every completion runs.
    fn claim_completion(&mut self, minimum: usize) -> bool {
        let _ = minimum;
        true
    }

    /// Observations, refusals and seconds spent in the history.
    fn cost(&self) -> (usize, usize, f64);
}

/// Serialises one exact witness for use from several chains at once.
///
/// Exact matching is the only foreign call in the history, and it is not
/// re-entrant. The potential and the trajectories stay parallel; only the
/// identity decision queues.
pub struct SerializedWitness<W>(pub Mutex<W>);

impl<W: ExactStructureWitness> ExactStructureWitness for SerializedWitness<W> {
    fn equivalent(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .equivalent(left, right)
    }

    fn relation(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> ExactStructureRelation {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .relation(left, right)
    }

    fn equivalent_structures(&self, left: StructureView<'_>, right: StructureView<'_>) -> bool {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .equivalent_structures(left, right)
    }

    fn relation_structures(
        &self,
        left: StructureView<'_>,
        right: StructureView<'_>,
    ) -> ExactStructureRelation {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .relation_structures(left, right)
    }
}

/// [`HistoryHook`] over a [`MinimumHistory`] behind a lock.
///
/// The lock is held across observation and the policy read, so the report a
/// chain acts on is one consistent snapshot. Acceptance is published on a
/// separate lock acquisition; two chains adopting the same new minimum in the
/// same instant both classify it as new, which is the same race a serial
/// implementation would resolve by order of arrival.
pub struct SharedMinimumHistory<'a, W: ExactStructureWitness + ?Sized> {
    history: &'a Mutex<MinimumHistory>,
    descriptor: &'a DescriptorSpace,
    context: StructureContext,
    witness: &'a W,
    policy: HistoryMembership,
    observations: usize,
    refusals: usize,
    seconds: f64,
}

impl<'a, W: ExactStructureWitness + ?Sized> SharedMinimumHistory<'a, W> {
    /// A hook over `history` with the given membership policy.
    pub fn new(
        history: &'a Mutex<MinimumHistory>,
        descriptor: &'a DescriptorSpace,
        context: StructureContext,
        witness: &'a W,
        policy: HistoryMembership,
    ) -> Self {
        Self {
            history,
            descriptor,
            context,
            witness,
            policy,
            observations: 0,
            refusals: 0,
            seconds: 0.0,
        }
    }

    /// Membership policy this hook reports under.
    pub fn policy(&self) -> HistoryMembership {
        self.policy
    }
}

impl<W: ExactStructureWitness + ?Sized> HistoryHook for SharedMinimumHistory<'_, W> {
    fn observe(
        &mut self,
        energy: f64,
        state: ArrayView1<f64>,
        gradient: ArrayView1<f64>,
    ) -> Option<HistoryReport> {
        let started = Instant::now();
        let report = (|| {
            let quench = QuenchBoundary::validated(energy, state.to_owned(), gradient.to_owned())?;
            let description = self
                .descriptor
                .describe(state, self.context.species())
                .ok()?;
            let mut history = self.history.lock().ok()?;
            let observation = history
                .observe(&quench, description, self.context.clone(), self.witness)
                .ok()?;
            let accepted = history.accepted_visits(observation.minimum.id)?;
            let (is_new, visits) = history_feedback_membership(
                self.policy,
                observation.minimum.is_new,
                observation.visits,
                accepted,
            );
            Some(HistoryReport {
                minimum: observation.minimum.id,
                is_new,
                visits,
                observed_visits: observation.visits,
                first_observation: observation.minimum.is_new,
            })
        })();
        self.seconds += started.elapsed().as_secs_f64();
        if report.is_some() {
            self.observations += 1;
        } else {
            self.refusals += 1;
        }
        report
    }

    fn mark_accepted(&mut self, minimum: usize) {
        let started = Instant::now();
        if let Ok(mut history) = self.history.lock() {
            // An unknown identity is a caller error; the publication is
            // idempotent otherwise and has nothing to report.
            let _ = history.mark_accepted(minimum);
        }
        self.seconds += started.elapsed().as_secs_f64();
    }

    fn claim_completion(&mut self, minimum: usize) -> bool {
        let started = Instant::now();
        // A refused lock or an unknown identity leaves the completion to run.
        let claimed = self
            .history
            .lock()
            .ok()
            .and_then(|mut history| history.claim_completion(minimum).ok())
            .unwrap_or(true);
        self.seconds += started.elapsed().as_secs_f64();
        claimed
    }

    fn cost(&self) -> (usize, usize, f64) {
        (self.observations, self.refusals, self.seconds)
    }
}

/// [`HistoryHook`] for a design-space PES: the descriptor is the
/// coordinates, the witness decides identity.
///
/// Same lock and membership rules as [`SharedMinimumHistory`]. Use this
/// when the state is not a 3N point set, so [`DescriptorSpace::describe`]
/// would refuse the coordinates.
pub struct SharedDesignHistory<'a, W: ExactStructureWitness + ?Sized> {
    history: &'a Mutex<MinimumHistory>,
    context: StructureContext,
    witness: &'a W,
    policy: HistoryMembership,
    observations: usize,
    refusals: usize,
    seconds: f64,
}

impl<'a, W: ExactStructureWitness + ?Sized> SharedDesignHistory<'a, W> {
    /// A hook over `history` with the given membership policy.
    pub fn new(
        history: &'a Mutex<MinimumHistory>,
        context: StructureContext,
        witness: &'a W,
        policy: HistoryMembership,
    ) -> Self {
        Self {
            history,
            context,
            witness,
            policy,
            observations: 0,
            refusals: 0,
            seconds: 0.0,
        }
    }
}

impl<W: ExactStructureWitness + ?Sized> HistoryHook for SharedDesignHistory<'_, W> {
    fn observe(
        &mut self,
        energy: f64,
        state: ArrayView1<f64>,
        gradient: ArrayView1<f64>,
    ) -> Option<HistoryReport> {
        let started = Instant::now();
        let report = (|| {
            let quench = QuenchBoundary::validated(energy, state.to_owned(), gradient.to_owned())?;
            let description = DescriptorVector::from_design(state.to_vec()).ok()?;
            let mut history = self.history.lock().ok()?;
            let observation = history
                .observe(&quench, description, self.context.clone(), self.witness)
                .ok()?;
            let accepted = history.accepted_visits(observation.minimum.id)?;
            let (is_new, visits) = history_feedback_membership(
                self.policy,
                observation.minimum.is_new,
                observation.visits,
                accepted,
            );
            Some(HistoryReport {
                minimum: observation.minimum.id,
                is_new,
                visits,
                observed_visits: observation.visits,
                first_observation: observation.minimum.is_new,
            })
        })();
        self.seconds += started.elapsed().as_secs_f64();
        if report.is_some() {
            self.observations += 1;
        } else {
            self.refusals += 1;
        }
        report
    }

    fn mark_accepted(&mut self, minimum: usize) {
        let started = Instant::now();
        if let Ok(mut history) = self.history.lock() {
            let _ = history.mark_accepted(minimum);
        }
        self.seconds += started.elapsed().as_secs_f64();
    }

    fn claim_completion(&mut self, minimum: usize) -> bool {
        let started = Instant::now();
        // A refused lock or an unknown identity leaves the completion to run.
        let claimed = self
            .history
            .lock()
            .ok()
            .and_then(|mut history| history.claim_completion(minimum).ok())
            .unwrap_or(true);
        self.seconds += started.elapsed().as_secs_f64();
        claimed
    }

    fn cost(&self) -> (usize, usize, f64) {
        (self.observations, self.refusals, self.seconds)
    }
}

#[cfg(test)]
mod hook_tests {
    use super::*;
    use crate::descriptor_space::{DescriptorGeometry, universal_descriptor_space};
    use ndarray::{Array1, array};

    /// Structures are the same point when their coordinates coincide.
    struct SameCoordinates;

    impl ExactStructureWitness for SameCoordinates {
        fn equivalent(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right.iter())
                    .all(|(a, b)| (a - b).abs() < 1e-9)
        }
    }

    /// Minimum-certificate gradient tolerance of the shared history; the fixture gradients are zero.
    const RECORD_GRADIENT: f64 = 1e-3;
    /// Points of [`triangle`].
    const TRIANGLE_POINTS: usize = 3;
    /// Species of every fixture point, the atomic number of argon.
    const ARGON: u32 = 18;
    /// Energy of the second, larger triangle, above the first's -1.
    const SECOND_ENERGY: f64 = -0.5;
    /// Gradient component of the refused observation, far above [`RECORD_GRADIENT`].
    const UNCERTIFIED_GRADIENT: f64 = 0.5;
    /// A minimum identifier the history never issued.
    const UNISSUED_MINIMUM: usize = 99;

    fn triangle(scale: f64) -> Array1<f64> {
        array![
            0.0,
            0.0,
            0.0,
            scale,
            0.0,
            0.0,
            0.5 * scale,
            0.8 * scale,
            0.0
        ]
    }

    #[test]
    fn membership_policies_disagree_on_an_unadopted_minimum() {
        assert_eq!(
            history_feedback_membership(HistoryMembership::Accepted, false, 3, 0),
            (true, 0)
        );
        assert_eq!(
            history_feedback_membership(HistoryMembership::Observed, false, 3, 0),
            (false, 3)
        );
        assert_eq!(
            history_feedback_membership(HistoryMembership::Accepted, true, 1, 1),
            (false, 1)
        );
        assert_eq!(
            HistoryMembership::parse(None),
            Ok(HistoryMembership::Accepted)
        );
        assert!(HistoryMembership::parse(Some("both")).is_err());
    }

    #[test]
    fn two_hooks_over_one_history_see_each_other() {
        let history = Mutex::new(MinimumHistory::new(RECORD_GRADIENT).unwrap());
        let descriptor = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
        let context = StructureContext::new(
            Some(vec![ARGON; TRIANGLE_POINTS]),
            None,
            Some("test".into()),
        );
        let witness = SerializedWitness(Mutex::new(SameCoordinates));
        let mut first = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context.clone(),
            &witness,
            HistoryMembership::Accepted,
        );
        let mut second = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context,
            &witness,
            HistoryMembership::Observed,
        );
        let zero = Array1::zeros(3 * TRIANGLE_POINTS);
        let a = first
            .observe(-1.0, triangle(1.0).view(), zero.view())
            .unwrap();
        assert!(a.first_observation && a.is_new && a.visits == 0);
        // Nobody has adopted it: accepted membership still calls it new for
        // the second chain, observed membership does not.
        let b = second
            .observe(-1.0, triangle(1.0).view(), zero.view())
            .unwrap();
        assert_eq!(b.minimum, a.minimum);
        assert!(!b.first_observation && !b.is_new);
        assert_eq!(b.observed_visits, 2);
        first.mark_accepted(a.minimum);
        let c = first
            .observe(-1.0, triangle(1.0).view(), zero.view())
            .unwrap();
        assert!(!c.is_new);
        assert_eq!(c.visits, 2, "accepted visits count from adoption onwards");
        // A different structure is new to both.
        let d = second
            .observe(SECOND_ENERGY, triangle(2.0).view(), zero.view())
            .unwrap();
        assert!(d.first_observation && d.is_new);
        assert_ne!(d.minimum, a.minimum);
        // An uncertified gradient is refused, not admitted.
        let bad = Array1::from_elem(3 * TRIANGLE_POINTS, UNCERTIFIED_GRADIENT);
        assert!(
            first
                .observe(-1.0, triangle(1.0).view(), bad.view())
                .is_none()
        );
        assert_eq!(first.cost().1, 1);
        assert_eq!(history.lock().unwrap().minimum_count(), 2);
    }

    #[test]
    fn one_chain_claims_a_completion_and_the_other_does_not() {
        let history = Mutex::new(MinimumHistory::new(RECORD_GRADIENT).unwrap());
        let descriptor = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
        let context = StructureContext::new(
            Some(vec![ARGON; TRIANGLE_POINTS]),
            None,
            Some("test".into()),
        );
        let witness = SerializedWitness(Mutex::new(SameCoordinates));
        let mut first = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context.clone(),
            &witness,
            HistoryMembership::Accepted,
        );
        let mut second = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context,
            &witness,
            HistoryMembership::Accepted,
        );
        let zero = Array1::zeros(3 * TRIANGLE_POINTS);
        let a = first
            .observe(-1.0, triangle(1.0).view(), zero.view())
            .unwrap();
        let b = second
            .observe(-1.0, triangle(1.0).view(), zero.view())
            .unwrap();
        assert_eq!(a.minimum, b.minimum);
        assert!(first.claim_completion(a.minimum));
        assert!(!second.claim_completion(b.minimum));
        assert!(!first.claim_completion(a.minimum));
        let d = second
            .observe(SECOND_ENERGY, triangle(2.0).view(), zero.view())
            .unwrap();
        assert!(second.claim_completion(d.minimum));
        assert!(matches!(
            history.lock().unwrap().claim_completion(UNISSUED_MINIMUM),
            Err(MinimumHistoryError::UnknownMinimum(UNISSUED_MINIMUM))
        ));
    }

    #[test]
    fn a_hook_without_claims_completes_every_time() {
        struct Silent;
        impl HistoryHook for Silent {
            fn observe(
                &mut self,
                _: f64,
                _: ArrayView1<f64>,
                _: ArrayView1<f64>,
            ) -> Option<HistoryReport> {
                None
            }
            fn mark_accepted(&mut self, _: usize) {}
            fn cost(&self) -> (usize, usize, f64) {
                (0, 0, 0.0)
            }
        }
        let mut hook = Silent;
        assert!(hook.claim_completion(0));
        assert!(hook.claim_completion(0));
    }
}
