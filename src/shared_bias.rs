//! Visit deltas exchanged between walkers that share one per-basin bias.
//!
//! Multiple-walker metadynamics (Raiteri, Gervasio, Micheletti, Parrinello,
//! J. Phys. Chem. B 110, 3533, 2006) has every walker deposit into one bias.
//! Here each chain keeps its own bias and, at every checkpoint, publishes the
//! visits it made since its last publication as descriptor centres with
//! counts, and takes its direct peers' visits since its last read. The default
//! graph is all-to-all; a ring radius restricts both delivery channels. Nothing else
//! crosses in a visit delta: no coordinates, no energies, no instruction to move.
//! A separate bounded sample channel retains producer-tagged descriptors of
//! paid search positions. Samples do not assert a visit count or stationarity.

use std::collections::VecDeque;

use ndarray::Array1;

/// Maximum recent paid samples retained per producer and receiver cloud.
pub const SAMPLE_WINDOW: usize = 32;

/// Direct cyclic neighbours, with zero selecting all-to-all and no self edge.
/// Fixed producer identities survive retirement; delivery does not forward data.
pub(crate) fn accepts_peer(reader: usize, source: usize, walkers: usize, neighbors: usize) -> bool {
    if reader >= walkers || source >= walkers || reader == source {
        return false;
    }
    let distance = reader.abs_diff(source);
    neighbors == 0 || distance.min(walkers - distance) <= neighbors
}

struct Sample {
    sequence: u64,
    descriptor: Array1<f64>,
}

/// One published batch of visits.
struct Batch {
    walker: usize,
    deposits: Vec<(Array1<f64>, u64)>,
}

/// Exchange of visit deltas, pruned once every live reader has consumed them.
pub struct SharedDeposits {
    walkers: usize,
    neighbors: usize,
    /// Batches not yet read by every live reader; index 0 is the oldest.
    batches: Vec<Batch>,
    /// Sequence number of the oldest retained batch.
    base: u64,
    /// Next unread sequence number; `None` denotes a retired reader.
    cursors: Vec<Option<u64>>,
    published: u64,
    delivered: u64,
    samples: Vec<VecDeque<Sample>>,
    sample_cursors: Vec<u64>,
    samples_published: u64,
    samples_delivered: u64,
}

impl SharedDeposits {
    /// Empty all-to-all exchange for `walkers` chains.
    pub fn new(walkers: usize) -> Self {
        Self::with_neighbors(walkers, 0)
    }

    /// Empty exchange restricted to cyclic distance `neighbors`. Zero selects
    /// all other walkers. Both sample and visit delivery use this fixed graph;
    /// receiving data does not publish it to another neighbour.
    pub fn with_neighbors(walkers: usize, neighbors: usize) -> Self {
        assert!(walkers > 0, "a shared bias needs at least one walker");
        Self {
            walkers,
            neighbors,
            batches: Vec::new(),
            base: 0,
            cursors: vec![Some(0); walkers],
            published: 0,
            delivered: 0,
            samples: (0..walkers).map(|_| VecDeque::new()).collect(),
            sample_cursors: vec![0; walkers],
            samples_published: 0,
            samples_delivered: 0,
        }
    }

    /// Retain a paid sample without manufacturing a coverage visit. Consecutive
    /// duplicate descriptors from one producer need no extra transmission.
    pub fn publish_sample(&mut self, walker: usize, descriptor: Array1<f64>) -> bool {
        assert!(walker < self.walkers, "walker index out of range");
        let samples = &mut self.samples[walker];
        if samples
            .back()
            .is_some_and(|sample| sample.descriptor == descriptor)
        {
            return false;
        }
        if samples.len() == SAMPLE_WINDOW {
            samples.pop_front();
        }
        samples.push_back(Sample {
            sequence: self.samples_published,
            descriptor,
        });
        self.samples_published += 1;
        true
    }

    /// Unread direct-peer samples in producer order, excluding self-delivery. The bounded
    /// channel drops old samples for lagging readers, never paid visit deltas.
    /// Reading samples neither advances visit cursors nor republishes anything.
    pub fn drain_samples(&mut self, walker: usize) -> Vec<(usize, Array1<f64>)> {
        assert!(walker < self.walkers, "walker index out of range");
        if self.cursors[walker].is_none() {
            return Vec::new();
        }
        let cursor = self.sample_cursors[walker];
        let mut received = Vec::new();
        for (source, samples) in self.samples.iter().enumerate() {
            if !accepts_peer(walker, source, self.walkers, self.neighbors) {
                continue;
            }
            for sample in samples.iter().filter(|sample| sample.sequence >= cursor) {
                received.push((source, sample.descriptor.clone()));
            }
        }
        self.sample_cursors[walker] = self.samples_published;
        self.samples_delivered += received.len() as u64;
        received
    }

    /// Distinct samples published and delivered, independent of visit counts.
    pub fn sample_counts(&self) -> (u64, u64) {
        (self.samples_published, self.samples_delivered)
    }

    /// Walkers in the exchange.
    pub fn walkers(&self) -> usize {
        self.walkers
    }

    /// Visits published and visits delivered to other walkers, in deposits.
    pub fn counts(&self) -> (u64, u64) {
        (self.published, self.delivered)
    }

    /// Batches retained for readers that have not caught up.
    pub fn retained(&self) -> usize {
        self.batches.len()
    }

    /// Permanently stop delivery to a finished reader. Published observations
    /// remain available to live peers. Repeated retirement is harmless and
    /// does not increment delivery counts or discard a live reader's backlog.
    pub fn retire_reader(&mut self, walker: usize) {
        assert!(walker < self.walkers, "walker index out of range");
        self.cursors[walker] = None;
        self.prune();
    }

    /// Publish `walker`'s visits since its last publication.
    ///
    /// An empty batch is dropped. The publishing walker never reads its own
    /// batch back; its cursor skips it.
    pub fn publish(&mut self, walker: usize, deposits: Vec<(Array1<f64>, u64)>) {
        assert!(walker < self.walkers, "walker index out of range");
        if deposits.is_empty() {
            return;
        }
        self.published += deposits.iter().map(|(_, n)| *n).sum::<u64>();
        self.batches.push(Batch { walker, deposits });
        self.prune();
    }

    /// Direct peers' visits published since `walker` last read. Excluded batches
    /// advance the read cursor without contributing to delivered visit counts.
    pub fn drain(&mut self, walker: usize) -> Vec<(Array1<f64>, u64)> {
        assert!(walker < self.walkers, "walker index out of range");
        let Some(cursor) = self.cursors[walker] else {
            return Vec::new();
        };
        let next = self.base + self.batches.len() as u64;
        let first = usize::try_from(cursor.saturating_sub(self.base))
            .unwrap_or(self.batches.len())
            .min(self.batches.len());
        let mut out = Vec::new();
        for batch in &self.batches[first..] {
            if accepts_peer(walker, batch.walker, self.walkers, self.neighbors) {
                for (centre, count) in &batch.deposits {
                    self.delivered += *count;
                    out.push((centre.clone(), *count));
                }
            }
        }
        self.cursors[walker] = Some(next);
        self.prune();
        out
    }

    /// Drop batches consumed by every live reader.
    fn prune(&mut self) {
        let oldest = self
            .cursors
            .iter()
            .flatten()
            .copied()
            .min()
            .unwrap_or(self.base + self.batches.len() as u64);
        let drop = usize::try_from(oldest.saturating_sub(self.base))
            .unwrap_or(self.batches.len())
            .min(self.batches.len());
        if drop > 0 {
            self.batches.drain(..drop);
            self.base += drop as u64;
        }
    }
}

/// Visits each basin received since the previous snapshot, as
/// `(centre, delta)` pairs, with the snapshot advanced.
///
/// `visits` is the live per-basin count, `seen` the count at the last
/// publication; basins beyond `seen.len()` are new since then.
pub fn visit_deltas<'a>(
    centres: impl Fn(usize) -> ndarray::ArrayView1<'a, f64>,
    visits: impl Fn(usize) -> u64,
    n_basins: usize,
    seen: &mut Vec<u64>,
) -> Vec<(Array1<f64>, u64)> {
    let mut out = Vec::new();
    for i in 0..n_basins {
        let now = visits(i);
        let before = seen.get(i).copied().unwrap_or(0);
        if now > before {
            out.push((centres(i).to_owned(), now - before));
        }
    }
    seen.resize(n_basins, 0);
    for (i, slot) in seen.iter_mut().enumerate() {
        *slot = visits(i);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn each_walker_reads_the_others_once_and_batches_are_pruned() {
        let mut x = SharedDeposits::new(3);
        x.publish(0, vec![(array![1.0], 5)]);
        x.publish(1, vec![(array![2.0], 2)]);
        assert_eq!(x.retained(), 2);
        let got = x.drain(0);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, 2, "walker 0 must not read its own batch");
        assert!(x.drain(0).is_empty(), "a second read returns nothing new");
        let got = x.drain(2);
        assert_eq!(got.iter().map(|(_, n)| *n).sum::<u64>(), 7);
        assert_eq!(x.retained(), 2, "walker 1 has not read yet");
        let got = x.drain(1);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, array![1.0]);
        assert_eq!(x.retained(), 0, "every walker has read; nothing retained");
        // Delivered: walker 0 read 2, walker 2 read 7, walker 1 read 5.
        assert_eq!(x.counts(), (7, 14));
        x.publish(2, Vec::new());
        assert_eq!(x.retained(), 0, "an empty batch is dropped");
    }

    #[test]
    fn deltas_report_only_new_visits_and_advance_the_snapshot() {
        let centres = [array![0.0, 1.0], array![1.0, 0.0], array![1.0, 1.0]];
        let visits = [4_u64, 1, 3];
        let mut seen = vec![4, 0];
        let out = visit_deltas(|i| centres[i].view(), |i| visits[i], 3, &mut seen);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], (array![1.0, 0.0], 1));
        assert_eq!(out[1], (array![1.0, 1.0], 3));
        assert_eq!(seen, vec![4, 1, 3]);
        let again = visit_deltas(|i| centres[i].view(), |i| visits[i], 3, &mut seen);
        assert!(again.is_empty());
    }
}
