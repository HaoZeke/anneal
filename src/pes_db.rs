//! Durable, content-addressed snapshots of exact PES networks.

use std::collections::BTreeMap;
use std::path::Path;

use ndarray::Array1;
use readcon_core::helpers::atomic_number_to_symbol;
use readcon_core::types::{ConFrame, ConFrameBuilder, meta};
use readcon_db::{ConCorpus, FrameKey, hash_frame_bytes};
use rgmin::{
    Control, FireKind, LineSearch, LowestCurvature, Method, NegativeSpectrum, NewtonKind,
    PathSettings, STATIONARY_FORMAT, SolverIdentity, StationaryError, StationaryPoint, StopNorm,
    StopReason,
};
use serde::{Deserialize, Serialize};

use crate::descriptor_space::{
    DescriptorBlockKind, DescriptorGeometry, DescriptorSpace, DescriptorVector,
};
use crate::pes_exploration::{
    MinimumRecord, PesNetwork, RideCharge, RideMethod, SaddleConnection, StructureContext,
    lowest_eigenpair, negative_modes,
};

const METADATA_KEY: &str = "anneal_pes";
const STORE_SCHEMA: &str = "anneal-pes-network";
const STORE_VERSION: u32 = 4;

/// Names of the lowest-mode rides in a frame.
const RIDES: [(&str, RideMethod); 2] = [
    ("dimer", RideMethod::Dimer),
    ("lanczos", RideMethod::Lanczos),
];

/// Names of the stops at which a run settles on a stationary point.
const STOPS: [(&str, StopReason); 4] = [
    ("converged", StopReason::Converged),
    ("noise_floor", StopReason::NoiseFloor),
    ("step_tolerance", StopReason::StepTolerance),
    ("energy_tolerance", StopReason::EnergyTolerance),
];

/// Names of the gradient norms that a run compares with its tolerance.
const NORMS: [(&str, StopNorm); 4] = [
    ("two", StopNorm::Two),
    ("max_atom", StopNorm::MaxAtom),
    ("infinity", StopNorm::Inf),
    ("rms", StopNorm::Rms),
];

/// The name of `value` in one of the tables above.
fn name_of<T: PartialEq + std::fmt::Debug>(
    names: &[(&'static str, T)],
    value: &T,
) -> Result<String, PesDbError> {
    names
        .iter()
        .find(|(_, known)| known == value)
        .map(|(name, _)| (*name).to_owned())
        .ok_or_else(|| PesDbError::InvalidRecord(format!("a frame has no name for {value:?}")))
}

/// The value that one of the tables above calls `name`.
fn named<T: Copy>(names: &[(&'static str, T)], name: &str) -> Result<T, PesDbError> {
    names
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, value)| *value)
        .ok_or_else(|| PesDbError::InvalidRecord(format!("unknown name {name:?}")))
}

fn to_bits(values: &Array1<f64>) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn from_bits(bits: &[u64]) -> Array1<f64> {
    bits.iter().map(|bits| f64::from_bits(*bits)).collect()
}

/// Conversion from a surface's native units to CON v3 storage units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PesUnits {
    /// Multiply native coordinates and cells by this value to obtain Å.
    pub length_to_angstrom: f64,
    /// Multiply native energies by this value to obtain eV.
    pub energy_to_ev: f64,
    /// Multiply native masses by this value to obtain atomic mass units.
    pub mass_to_amu: f64,
    /// Human-readable native length unit, such as `sigma` or `angstrom`.
    pub native_length: String,
    /// Human-readable native energy unit, such as `epsilon` or `eV`.
    pub native_energy: String,
    /// Human-readable native mass unit.
    pub native_mass: String,
}

impl PesUnits {
    /// Construct a finite, positive conversion contract.
    pub fn new(
        length_to_angstrom: f64,
        energy_to_ev: f64,
        mass_to_amu: f64,
        native_length: impl Into<String>,
        native_energy: impl Into<String>,
        native_mass: impl Into<String>,
    ) -> Result<Self, PesDbError> {
        let units = Self {
            length_to_angstrom,
            energy_to_ev,
            mass_to_amu,
            native_length: native_length.into(),
            native_energy: native_energy.into(),
            native_mass: native_mass.into(),
        };
        units.validate()?;
        Ok(units)
    }

    fn validate(&self) -> Result<(), PesDbError> {
        for (name, value) in [
            ("length-to-angstrom", self.length_to_angstrom),
            ("energy-to-eV", self.energy_to_ev),
            ("mass-to-amu", self.mass_to_amu),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(PesDbError::InvalidRecord(format!(
                    "{name} conversion must be finite and positive"
                )));
            }
        }
        if self.native_length.is_empty()
            || self.native_energy.is_empty()
            || self.native_mass.is_empty()
        {
            return Err(PesDbError::InvalidRecord(
                "native unit labels must be nonempty".into(),
            ));
        }
        Ok(())
    }
}

/// Reproducibility metadata repeated in every frame of one snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PesProvenance {
    /// Campaign identifier.
    pub campaign: String,
    /// Producer replica identifier.
    pub replica: u32,
    /// Last producer-global event sequence included in the snapshot.
    pub event_sequence: u64,
    /// Potential identity and parameters.
    pub potential: serde_json::Value,
    /// Exploration configuration, including ride and quench controls.
    pub exploration: serde_json::Value,
    /// Exact software versions or source revisions by component name.
    pub software: BTreeMap<String, String>,
    /// Native-to-CON unit conversion.
    pub units: PesUnits,
}

/// Content hashes produced by one committed database snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PesSnapshotReceipt {
    /// User-assigned readcon-db trajectory identifier.
    pub snapshot_id: u64,
    /// xxHash3 fingerprints of the exact stored CON frame blobs.
    pub frame_hashes: Vec<String>,
}

/// Reloaded network, provenance, and storage-integrity hashes.
#[derive(Debug, Clone)]
pub struct StoredPesNetwork {
    /// Exact stationary-point network.
    pub network: PesNetwork,
    /// Snapshot-wide producer provenance.
    pub provenance: PesProvenance,
    /// Exact stored-frame fingerprints in frame order.
    pub frame_hashes: Vec<String>,
}

/// Error preventing a network snapshot from being stored or trusted.
#[derive(Debug, thiserror::Error)]
pub enum PesDbError {
    /// readcon-db rejected an LMDB or frame operation.
    #[error(transparent)]
    Database(#[from] readcon_db::Error),
    /// JSON metadata could not be encoded or decoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Universal descriptor evaluation failed.
    #[error(transparent)]
    Descriptor(#[from] crate::descriptor_space::DescriptorError),
    /// The stored values do not form a record of a stationary point.
    #[error("invalid stationary point: {0}")]
    Stationary(#[from] StationaryError),
    /// CON frame construction failed.
    #[error("CON frame construction failed: {0}")]
    Frame(String),
    /// Stored metadata or graph references violate the versioned contract.
    #[error("invalid PES database record: {0}")]
    InvalidRecord(String),
}

/// One LMDB-backed corpus containing immutable PES-network snapshots.
pub struct PesNetworkDatabase {
    corpus: ConCorpus,
}

impl PesNetworkDatabase {
    /// Open or create a readcon-db corpus at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PesDbError> {
        Ok(Self {
            corpus: ConCorpus::open(path)?,
        })
    }

    /// Append one immutable network snapshot as a readcon-db trajectory.
    ///
    /// Its frames are the minima, the connections, and the saddles whose two
    /// branches ended in one minimum. A search that found no edge has no
    /// frame: `PesNetwork::failed_searches` is not part of a snapshot.
    pub fn write_snapshot(
        &self,
        snapshot_id: u64,
        network: &PesNetwork,
        provenance: &PesProvenance,
    ) -> Result<PesSnapshotReceipt, PesDbError> {
        provenance.units.validate()?;
        if network.minimum_count() == 0 {
            return Err(PesDbError::InvalidRecord(
                "a snapshot needs at least one minimum".into(),
            ));
        }
        validate_network(network)?;

        let mut frames = Vec::new();
        for minimum in network.minima() {
            frames.push(frame_for_minimum(snapshot_id, minimum, provenance)?);
        }
        for (saddles, joined) in [
            (network.saddles(), true),
            (network.unresolved_saddles(), false),
        ] {
            for saddle in saddles {
                frames.push(frame_for_saddle(snapshot_id, saddle, joined, provenance)?);
            }
        }
        self.corpus.append_trajectory_frames_with_precision(
            snapshot_id,
            &frames,
            format!("{STORE_SCHEMA} snapshot {snapshot_id}"),
            17,
        )?;
        let frame_hashes = (0..frames.len())
            .map(|frame_idx| {
                let frame_idx = u32::try_from(frame_idx).map_err(|_| {
                    PesDbError::InvalidRecord("snapshot has more than u32::MAX frames".into())
                })?;
                Ok(self
                    .corpus
                    .frame_hash(FrameKey {
                        traj_id: snapshot_id,
                        frame_idx,
                    })?
                    .to_hex())
            })
            .collect::<Result<Vec<_>, PesDbError>>()?;
        Ok(PesSnapshotReceipt {
            snapshot_id,
            frame_hashes,
        })
    }

    /// Reload and validate one immutable network snapshot.
    pub fn read_snapshot(
        &self,
        snapshot_id: u64,
        descriptor_space: &DescriptorSpace,
    ) -> Result<StoredPesNetwork, PesDbError> {
        let trajectory = self
            .corpus
            .traj_meta(snapshot_id)?
            .ok_or_else(|| PesDbError::InvalidRecord("snapshot trajectory is missing".into()))?;
        if trajectory.n_frames == 0 {
            return Err(PesDbError::InvalidRecord(
                "snapshot trajectory is empty".into(),
            ));
        }

        let mut minima = Vec::<Option<MinimumRecord>>::new();
        let mut saddles = Vec::<Option<SaddleConnection>>::new();
        let mut unresolved_saddles = Vec::<Option<SaddleConnection>>::new();
        let mut provenance = None;
        let mut frame_hashes = Vec::with_capacity(trajectory.n_frames as usize);
        for frame_idx in 0..trajectory.n_frames {
            let key = FrameKey {
                traj_id: snapshot_id,
                frame_idx,
            };
            let text = self.corpus.get_frame_text(key)?;
            let expected_hash = self.corpus.frame_hash(key)?;
            if hash_frame_bytes(text.as_bytes()) != expected_hash {
                return Err(PesDbError::InvalidRecord(format!(
                    "frame {frame_idx} content hash does not match its index"
                )));
            }
            frame_hashes.push(expected_hash.to_hex());
            let frame = self.corpus.get_frame(key)?;
            let envelope = decode_envelope(&frame, snapshot_id)?;
            envelope.provenance.units.validate()?;
            match &provenance {
                None => provenance = Some(envelope.provenance.clone()),
                Some(existing) if *existing == envelope.provenance => {}
                Some(_) => {
                    return Err(PesDbError::InvalidRecord(
                        "frames disagree on snapshot provenance".into(),
                    ));
                }
            }
            let coordinates = decode_coordinates(&frame, &envelope)?;
            let context = envelope.context.to_context()?;
            validate_context(&context, coordinates.len())?;
            validate_physical_frame(&frame, &coordinates, &context, &envelope.provenance.units)?;
            if descriptor_space.geometry() != context.geometry() {
                return Err(PesDbError::InvalidRecord(
                    "descriptor payload geometry disagrees with the requested space".into(),
                ));
            }
            let descriptor = descriptor_space.describe(coordinates.view(), context.species())?;
            envelope.descriptor.validate(&descriptor)?;

            match envelope.record {
                RecordMetadata::Minimum { id, point } => insert_record(
                    &mut minima,
                    id,
                    MinimumRecord {
                        id,
                        stationary: point.stationary(coordinates)?,
                        context,
                        descriptor,
                    },
                    "minimum",
                )?,
                RecordMetadata::Saddle {
                    id,
                    joined,
                    origin,
                    endpoints,
                    point,
                    ride_method,
                    irc_at_minimum,
                    charge,
                } => {
                    let (records, kind) = if joined {
                        (&mut saddles, "saddle")
                    } else {
                        (&mut unresolved_saddles, "unresolved saddle")
                    };
                    insert_record(
                        records,
                        id,
                        SaddleConnection {
                            id,
                            origin,
                            endpoints,
                            saddle: point.stationary(coordinates)?,
                            context,
                            descriptor,
                            ride_method: named(&RIDES, &ride_method)?,
                            irc_at_minimum,
                            charge,
                        },
                        kind,
                    )?;
                }
            }
        }

        let minima = collect_records(minima, "minimum")?;
        let saddles = collect_records(saddles, "saddle")?;
        let unresolved_saddles = collect_records(unresolved_saddles, "unresolved saddle")?;
        let network = PesNetwork::from_records(minima, saddles, unresolved_saddles);
        validate_network(&network)?;
        Ok(StoredPesNetwork {
            network,
            provenance: provenance
                .unwrap_or_else(|| panic!("a nonempty trajectory sets provenance")),
            frame_hashes,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Envelope {
    schema: String,
    version: u32,
    snapshot_id: u64,
    coordinate_bits: Vec<u64>,
    context: ContextMetadata,
    descriptor: DescriptorMetadata,
    provenance: PesProvenance,
    record: RecordMetadata,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ContextMetadata {
    species: Option<Vec<u32>>,
    masses: Option<Vec<f64>>,
    geometry: Option<GeometryMetadata>,
    identity_domain: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GeometryMetadata {
    length_scale: f64,
    cell: Option<[f64; 9]>,
    periodic: [bool; 3],
}

impl ContextMetadata {
    fn from_context(context: &StructureContext) -> Self {
        Self {
            species: context.species().map(<[u32]>::to_vec),
            masses: context.masses().map(<[f64]>::to_vec),
            geometry: context.geometry().map(|geometry| GeometryMetadata {
                length_scale: geometry.length_scale(),
                cell: geometry.cell(),
                periodic: geometry.periodic(),
            }),
            identity_domain: context.identity_domain().map(str::to_owned),
        }
    }

    fn to_context(&self) -> Result<StructureContext, PesDbError> {
        let geometry = self
            .geometry
            .as_ref()
            .map(|geometry| {
                DescriptorGeometry::new(geometry.length_scale, geometry.cell, geometry.periodic)
                    .map_err(PesDbError::from)
            })
            .transpose()?;
        Ok(
            StructureContext::new(self.species.clone(), geometry, self.identity_domain.clone())
                .with_masses(self.masses.clone()),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DescriptorMetadata {
    schema_name: String,
    schema_version: u32,
    value_bits: Vec<u64>,
    blocks: Vec<BlockMetadata>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct BlockMetadata {
    kind: String,
    n_max: usize,
    l_max: usize,
    cutoff_bits: u64,
    offset: usize,
    len: usize,
    raw_norm_bits: u64,
    normalization: String,
}

impl DescriptorMetadata {
    fn from_descriptor(descriptor: &DescriptorVector) -> Self {
        Self {
            schema_name: descriptor.schema_name().into(),
            schema_version: descriptor.schema_version(),
            value_bits: descriptor
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect(),
            blocks: descriptor
                .blocks()
                .iter()
                .map(|block| BlockMetadata {
                    kind: block_kind_name(block.kind()).into(),
                    n_max: block.n_max(),
                    l_max: block.l_max(),
                    cutoff_bits: block.cutoff().to_bits(),
                    offset: block.offset(),
                    len: block.len(),
                    raw_norm_bits: block.raw_norm().to_bits(),
                    normalization: block.normalization().into(),
                })
                .collect(),
        }
    }

    fn validate(&self, descriptor: &DescriptorVector) -> Result<(), PesDbError> {
        let reproduced = Self::from_descriptor(descriptor);
        if self.schema_name != reproduced.schema_name
            || self.schema_version != reproduced.schema_version
        {
            return Err(PesDbError::InvalidRecord(format!(
                "descriptor schema {:?}/{} reproduces as {:?}/{}",
                self.schema_name,
                self.schema_version,
                reproduced.schema_name,
                reproduced.schema_version
            )));
        }
        if self.value_bits.len() != reproduced.value_bits.len() {
            return Err(PesDbError::InvalidRecord(format!(
                "descriptor value count {} reproduces as {}",
                self.value_bits.len(),
                reproduced.value_bits.len()
            )));
        }
        if let Some((index, (stored, computed))) = self
            .value_bits
            .iter()
            .zip(&reproduced.value_bits)
            .enumerate()
            .find(|(_, (stored, computed))| stored != computed)
        {
            return Err(PesDbError::InvalidRecord(format!(
                "descriptor value {index} has bits {stored:016x}, reproduced {computed:016x}"
            )));
        }
        if self.blocks.len() != reproduced.blocks.len() {
            return Err(PesDbError::InvalidRecord(format!(
                "descriptor block count {} reproduces as {}",
                self.blocks.len(),
                reproduced.blocks.len()
            )));
        }
        if let Some((index, (stored, computed))) = self
            .blocks
            .iter()
            .zip(&reproduced.blocks)
            .enumerate()
            .find(|(_, (stored, computed))| stored != computed)
        {
            return Err(PesDbError::InvalidRecord(format!(
                "descriptor block {index} metadata differs: stored {stored:?}, reproduced {computed:?}"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RecordMetadata {
    Minimum {
        id: usize,
        point: PointMetadata,
    },
    Saddle {
        id: usize,
        /// False for a saddle whose branches ended in one minimum.
        joined: bool,
        origin: usize,
        endpoints: [usize; 2],
        point: PointMetadata,
        ride_method: String,
        irc_at_minimum: [bool; 2],
        charge: RideCharge,
    },
}

/// A [`StationaryPoint`] without its coordinates, which the envelope has.
///
/// Its two gradient norms follow from the gradient.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PointMetadata {
    format: u32,
    value_bits: u64,
    gradient_bits: Vec<u64>,
    stop: String,
    evals: usize,
    solver: SolverMetadata,
    lowest: Option<LowestMetadata>,
    negative: Option<NegativeMetadata>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LowestMetadata {
    eigenvalue_bits: u64,
    mode_bits: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct NegativeMetadata {
    count: usize,
    sign_bound_bits: u64,
}

impl PointMetadata {
    /// Refuses a point that [`Self::stationary`] would not give back.
    fn of(stationary: &StationaryPoint) -> Result<Self, PesDbError> {
        let metadata = Self {
            format: stationary.format,
            value_bits: stationary.value.to_bits(),
            gradient_bits: to_bits(&stationary.gradient),
            stop: name_of(&STOPS, &stationary.stop)?,
            evals: stationary.evals,
            solver: SolverMetadata::of(&stationary.solver)?,
            lowest: match &stationary.lowest {
                LowestCurvature::Computed { eigenvalue, mode } => Some(LowestMetadata {
                    eigenvalue_bits: eigenvalue.to_bits(),
                    mode_bits: to_bits(mode),
                }),
                _ => None,
            },
            negative: match stationary.negative {
                NegativeSpectrum::Computed { count, sign_bound } => Some(NegativeMetadata {
                    count,
                    sign_bound_bits: sign_bound.to_bits(),
                }),
                _ => None,
            },
        };
        if metadata.stationary(stationary.point.clone())? != *stationary {
            return Err(PesDbError::InvalidRecord(format!(
                "a frame cannot hold every setting of the solver {:?}",
                stationary.solver
            )));
        }
        Ok(metadata)
    }

    fn stationary(&self, coordinates: Array1<f64>) -> Result<StationaryPoint, PesDbError> {
        if self.format != STATIONARY_FORMAT {
            return Err(PesDbError::InvalidRecord(format!(
                "stationary-point format {} is not {STATIONARY_FORMAT}",
                self.format
            )));
        }
        let mut stationary = StationaryPoint::new(
            f64::from_bits(self.value_bits),
            coordinates,
            from_bits(&self.gradient_bits),
            named(&STOPS, &self.stop)?,
            self.evals,
            self.solver.identity()?,
        )?;
        if let Some(lowest) = &self.lowest {
            stationary = stationary.with_lowest(
                f64::from_bits(lowest.eigenvalue_bits),
                from_bits(&lowest.mode_bits),
            )?;
        }
        if let Some(negative) = &self.negative {
            stationary = stationary
                .with_negative_count(negative.count, f64::from_bits(negative.sign_bound_bits))?;
        }
        Ok(stationary)
    }
}

/// The settings that the quenches and the saddle searches of this crate set
/// on a [`SolverIdentity`]. Every other setting has the default of rgmin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SolverMetadata {
    method: MethodMetadata,
    steps: usize,
    gradient_tolerance_bits: u64,
    stop_norm: String,
    opening_step_bits: u64,
    largest_move_bits: Option<u64>,
    wolfe: Option<WolfeMetadata>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MethodMetadata {
    Lbfgs { memory: usize },
    FireV2,
    NewtonRfo,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct WolfeMetadata {
    armijo_bits: u64,
    curvature_bits: u64,
    evaluations: usize,
}

impl SolverMetadata {
    fn of(solver: &SolverIdentity) -> Result<Self, PesDbError> {
        let control = &solver.path.control;
        Ok(Self {
            method: match solver.method {
                Method::Lbfgs { memory, .. } => MethodMetadata::Lbfgs { memory },
                Method::Fire {
                    kind: FireKind::V2, ..
                } => MethodMetadata::FireV2,
                Method::Newton {
                    kind: NewtonKind::Rfo,
                    ..
                } => MethodMetadata::NewtonRfo,
                ref method => {
                    return Err(PesDbError::InvalidRecord(format!(
                        "a frame has no name for {method:?}"
                    )));
                }
            },
            steps: control.maxiter,
            gradient_tolerance_bits: control.gtol.to_bits(),
            stop_norm: name_of(&NORMS, &control.stop_norm)?,
            opening_step_bits: control.istep.to_bits(),
            largest_move_bits: control.maxmove.map(f64::to_bits),
            wolfe: match solver.path.linesearch {
                LineSearch::Wolfe {
                    c1, c2, maxiter, ..
                } => Some(WolfeMetadata {
                    armijo_bits: c1.to_bits(),
                    curvature_bits: c2.to_bits(),
                    evaluations: maxiter,
                }),
                _ => None,
            },
        })
    }

    fn identity(&self) -> Result<SolverIdentity, PesDbError> {
        let method = match self.method {
            MethodMetadata::Lbfgs { memory } => Method::lbfgs_with_memory(memory),
            MethodMetadata::FireV2 => Method::fire(FireKind::V2),
            MethodMetadata::NewtonRfo => Method::newton(NewtonKind::Rfo),
        };
        let mut control = Control::default()
            .with_maxiter(self.steps)
            .with_gtol(f64::from_bits(self.gradient_tolerance_bits))
            .with_stop_norm(named(&NORMS, &self.stop_norm)?)
            .with_istep(f64::from_bits(self.opening_step_bits));
        control.maxmove = self.largest_move_bits.map(f64::from_bits);
        let mut path = PathSettings::from_control(control);
        if let Some(wolfe) = &self.wolfe {
            path.linesearch = LineSearch::wolfe(
                f64::from_bits(wolfe.armijo_bits),
                f64::from_bits(wolfe.curvature_bits),
                wolfe.evaluations,
            );
        }
        Ok(SolverIdentity::new(method, path))
    }
}

fn frame_for_minimum(
    snapshot_id: u64,
    minimum: &MinimumRecord,
    provenance: &PesProvenance,
) -> Result<ConFrame, PesDbError> {
    frame_for_record(
        snapshot_id,
        &minimum.stationary,
        &minimum.context,
        &minimum.descriptor,
        RecordMetadata::Minimum {
            id: minimum.id,
            point: PointMetadata::of(&minimum.stationary)?,
        },
        provenance,
    )
}

fn frame_for_saddle(
    snapshot_id: u64,
    connection: &SaddleConnection,
    joined: bool,
    provenance: &PesProvenance,
) -> Result<ConFrame, PesDbError> {
    frame_for_record(
        snapshot_id,
        &connection.saddle,
        &connection.context,
        &connection.descriptor,
        RecordMetadata::Saddle {
            id: connection.id,
            joined,
            origin: connection.origin,
            endpoints: connection.endpoints,
            point: PointMetadata::of(&connection.saddle)?,
            ride_method: name_of(&RIDES, &connection.ride_method)?,
            irc_at_minimum: connection.irc_at_minimum,
            charge: connection.charge,
        },
        provenance,
    )
}

fn frame_for_record(
    snapshot_id: u64,
    stationary: &StationaryPoint,
    context: &StructureContext,
    descriptor: &DescriptorVector,
    record: RecordMetadata,
    provenance: &PesProvenance,
) -> Result<ConFrame, PesDbError> {
    let coordinates = &stationary.point;
    validate_context(context, coordinates.len())?;
    let envelope = Envelope {
        schema: STORE_SCHEMA.into(),
        version: STORE_VERSION,
        snapshot_id,
        coordinate_bits: to_bits(coordinates),
        context: ContextMetadata::from_context(context),
        descriptor: DescriptorMetadata::from_descriptor(descriptor),
        provenance: provenance.clone(),
        record,
    };
    let units = &provenance.units;
    let (cell, angles, lattice, periodic) = physical_cell(context, units)?;
    let mut metadata = BTreeMap::new();
    metadata.insert(
        meta::UNITS.into(),
        serde_json::json!({"length": "angstrom", "energy": "eV", "mass": "amu"}),
    );
    metadata.insert(
        meta::PBC.into(),
        serde_json::json!([periodic[0], periodic[1], periodic[2]]),
    );
    if let Some(lattice) = lattice {
        metadata.insert(meta::LATTICE_VECTORS.into(), serde_json::json!(lattice));
    }
    metadata.insert(METADATA_KEY.into(), serde_json::to_value(envelope)?);

    let atoms = coordinates.len() / 3;
    let species = context
        .species()
        .map(<[u32]>::to_vec)
        .unwrap_or_else(|| vec![0; atoms]);
    let masses = context
        .masses()
        .map(<[f64]>::to_vec)
        .unwrap_or_else(|| vec![1.0; atoms]);
    let mut builder = ConFrameBuilder::new(cell, angles);
    builder.prebox_header("Anneal exact PES network");
    builder.metadata(metadata);
    builder.set_energy(stationary.value * units.energy_to_ev);
    for atom in 0..atoms {
        let symbol = atomic_number_to_symbol(u64::from(species[atom]));
        builder.add_atom(
            symbol,
            coordinates[3 * atom] * units.length_to_angstrom,
            coordinates[3 * atom + 1] * units.length_to_angstrom,
            coordinates[3 * atom + 2] * units.length_to_angstrom,
            [false; 3],
            atom as u64,
            masses[atom] * units.mass_to_amu,
        );
    }
    builder
        .build()
        .map_err(|error| PesDbError::Frame(error.to_string()))
}

/// What every version of the store writes into a frame.
#[derive(Debug, Deserialize)]
struct Layout {
    schema: String,
    version: u32,
}

fn decode_envelope(frame: &ConFrame, snapshot_id: u64) -> Result<Envelope, PesDbError> {
    let value = frame
        .header
        .metadata
        .get(METADATA_KEY)
        .ok_or_else(|| PesDbError::InvalidRecord("frame lacks anneal_pes metadata".into()))?;
    let layout = Layout::deserialize(value)?;
    if layout.schema != STORE_SCHEMA || layout.version != STORE_VERSION {
        return Err(PesDbError::InvalidRecord(format!(
            "unsupported PES snapshot schema {:?} version {}, expected version {STORE_VERSION}",
            layout.schema, layout.version
        )));
    }
    let envelope = Envelope::deserialize(value)?;
    if envelope.snapshot_id != snapshot_id {
        return Err(PesDbError::InvalidRecord(
            "frame snapshot id disagrees with its trajectory".into(),
        ));
    }
    Ok(envelope)
}

fn decode_coordinates(frame: &ConFrame, envelope: &Envelope) -> Result<Array1<f64>, PesDbError> {
    if envelope.coordinate_bits.len() != frame.atom_data.len() * 3 {
        return Err(PesDbError::InvalidRecord(
            "native coordinate payload has the wrong dimension".into(),
        ));
    }
    let coordinates = from_bits(&envelope.coordinate_bits);
    if coordinates.iter().any(|value| !value.is_finite()) {
        return Err(PesDbError::InvalidRecord(
            "native coordinate payload is nonfinite".into(),
        ));
    }
    Ok(coordinates)
}

fn validate_physical_frame(
    frame: &ConFrame,
    coordinates: &Array1<f64>,
    context: &StructureContext,
    units: &PesUnits,
) -> Result<(), PesDbError> {
    let atoms = coordinates.len() / 3;
    let mut seen = vec![false; atoms];
    for (stored, atom_id) in frame.atom_ids.iter().copied().enumerate() {
        let atom = usize::try_from(atom_id)
            .map_err(|_| PesDbError::InvalidRecord("atom id exceeds usize".into()))?;
        if atom >= atoms || seen[atom] {
            return Err(PesDbError::InvalidRecord(
                "atom ids are not a permutation".into(),
            ));
        }
        seen[atom] = true;
        let physical = frame.positions.as_f64_row(stored);
        for axis in 0..3 {
            let expected = coordinates[3 * atom + axis] * units.length_to_angstrom;
            let scale = expected.abs().max(1.0);
            if (physical[axis] - expected).abs() > 2e-15 * scale {
                return Err(PesDbError::InvalidRecord(
                    "physical coordinates disagree with the exact native payload".into(),
                ));
            }
        }
    }
    let (_, _, expected_lattice, expected_periodic) = physical_cell(context, units)?;
    if frame.header.pbc() != Some(expected_periodic) {
        return Err(PesDbError::InvalidRecord(
            "frame PBC disagrees with the identity context".into(),
        ));
    }
    if frame.header.lattice_vectors() != expected_lattice {
        return Err(PesDbError::InvalidRecord(
            "frame lattice disagrees with the identity context".into(),
        ));
    }
    Ok(())
}

fn validate_context(context: &StructureContext, coordinate_len: usize) -> Result<(), PesDbError> {
    if coordinate_len == 0 || !coordinate_len.is_multiple_of(3) {
        return Err(PesDbError::InvalidRecord(
            "coordinates must be nonempty 3N Cartesian".into(),
        ));
    }
    let atoms = coordinate_len / 3;
    if context
        .species()
        .is_some_and(|species| species.len() != atoms)
    {
        return Err(PesDbError::InvalidRecord(
            "species count does not match coordinates".into(),
        ));
    }
    if let Some(masses) = context.masses()
        && (masses.len() != atoms || masses.iter().any(|mass| !mass.is_finite() || *mass <= 0.0))
    {
        return Err(PesDbError::InvalidRecord(
            "masses must be finite, positive, and one per atom".into(),
        ));
    }
    Ok(())
}

fn validate_network(network: &PesNetwork) -> Result<(), PesDbError> {
    for (id, minimum) in network.minima().iter().enumerate() {
        if minimum.id != id {
            return Err(PesDbError::InvalidRecord(
                "minimum ids are not contiguous".into(),
            ));
        }
        if negative_modes(&minimum.stationary).is_some_and(|count| count > 0) {
            return Err(PesDbError::InvalidRecord(
                "stored minimum has a negative curvature".into(),
            ));
        }
        validate_context(&minimum.context, minimum.stationary.point.len())?;
    }
    for connections in [network.saddles(), network.unresolved_saddles()] {
        for (id, connection) in connections.iter().enumerate() {
            if connection.id != id {
                return Err(PesDbError::InvalidRecord(
                    "saddle ids are not contiguous".into(),
                ));
            }
            if connection.origin >= network.minimum_count()
                || connection
                    .endpoints
                    .iter()
                    .any(|endpoint| *endpoint >= network.minimum_count())
            {
                return Err(PesDbError::InvalidRecord(
                    "saddle references a missing minimum".into(),
                ));
            }
            if negative_modes(&connection.saddle) != Some(1) {
                return Err(PesDbError::InvalidRecord(
                    "stored saddle is not certified index one".into(),
                ));
            }
            if lowest_eigenpair(&connection.saddle)
                .is_none_or(|(_, mode)| mode.dot(mode) <= f64::EPSILON)
            {
                return Err(PesDbError::InvalidRecord(
                    "stored saddle has an invalid lowest mode".into(),
                ));
            }
            validate_context(&connection.context, connection.saddle.point.len())?;
        }
    }
    Ok(())
}

fn physical_cell(
    context: &StructureContext,
    units: &PesUnits,
) -> Result<([f64; 3], [f64; 3], Option<[[f64; 3]; 3]>, [bool; 3]), PesDbError> {
    let Some(geometry) = context.geometry() else {
        return Ok(([1.0; 3], [90.0; 3], None, [false; 3]));
    };
    let periodic = geometry.periodic();
    let Some(cell) = geometry.cell() else {
        return Ok(([1.0; 3], [90.0; 3], None, periodic));
    };
    let scale = units.length_to_angstrom;
    let lattice = [
        [cell[0] * scale, cell[1] * scale, cell[2] * scale],
        [cell[3] * scale, cell[4] * scale, cell[5] * scale],
        [cell[6] * scale, cell[7] * scale, cell[8] * scale],
    ];
    let lengths = [norm(lattice[0]), norm(lattice[1]), norm(lattice[2])];
    let angles = [
        angle_degrees(lattice[1], lattice[2])?,
        angle_degrees(lattice[0], lattice[2])?,
        angle_degrees(lattice[0], lattice[1])?,
    ];
    Ok((lengths, angles, Some(lattice), periodic))
}

fn norm(vector: [f64; 3]) -> f64 {
    vector.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn angle_degrees(left: [f64; 3], right: [f64; 3]) -> Result<f64, PesDbError> {
    let denominator = norm(left) * norm(right);
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(PesDbError::InvalidRecord(
            "cell contains a zero-length lattice vector".into(),
        ));
    }
    let cosine = left
        .iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum::<f64>()
        / denominator;
    Ok(rgsafemath_core::acos_certified(cosine.clamp(-1.0, 1.0)).to_degrees())
}

fn insert_record<T>(
    records: &mut Vec<Option<T>>,
    id: usize,
    record: T,
    kind: &str,
) -> Result<(), PesDbError> {
    if records.len() <= id {
        records.resize_with(id + 1, || None);
    }
    if records[id].is_some() {
        return Err(PesDbError::InvalidRecord(format!(
            "duplicate {kind} id {id}"
        )));
    }
    records[id] = Some(record);
    Ok(())
}

fn collect_records<T>(records: Vec<Option<T>>, kind: &str) -> Result<Vec<T>, PesDbError> {
    records
        .into_iter()
        .enumerate()
        .map(|(id, record)| {
            record.ok_or_else(|| PesDbError::InvalidRecord(format!("missing {kind} id {id}")))
        })
        .collect()
}

fn block_kind_name(kind: DescriptorBlockKind) -> &'static str {
    match kind {
        DescriptorBlockKind::SoapMean => "soap_mean",
        DescriptorBlockKind::SoapVariance => "soap_variance",
        DescriptorBlockKind::AceNu3Mean => "ace_nu3_mean",
        DescriptorBlockKind::SoapLeftover => "soap_leftover",
        DescriptorBlockKind::PairRadial => "pair_radial",
        DescriptorBlockKind::ThreeBodyAngular => "three_body_angular",
        DescriptorBlockKind::GraphTopology => "graph_topology",
        DescriptorBlockKind::InvariantSoapMean => "invariant_soap_mean",
        DescriptorBlockKind::InvariantAceNu3Mean => "invariant_ace_nu3_mean",
        DescriptorBlockKind::ChiralMoment => "chiral_moment",
        DescriptorBlockKind::ProviderFeature => "provider_feature",
    }
}

#[cfg(test)]
mod tests {
    use rgmin::GradNorm;

    use super::*;
    use crate::descriptor_space::universal_descriptor_space;
    use crate::methods::warm_lbfgs::{lbfgs_identity, wolfe_lbfgs};

    fn quench() -> SolverIdentity {
        lbfgs_identity(&wolfe_lbfgs(1e-8, GradNorm::Infinity), 300)
    }

    /// Two atoms at rest. No value here has a short decimal form.
    fn point(stop: StopReason, solver: SolverIdentity) -> StationaryPoint {
        StationaryPoint::new(
            -1.0 / 3.0,
            Array1::from(vec![0.0, 0.0, 0.0, 10.0 / 9.0, 0.0, 0.0]),
            Array1::from_elem(6, 1e-9 / 3.0),
            stop,
            41,
            solver,
        )
        .unwrap()
    }

    #[test]
    fn a_frame_gives_back_every_way_a_run_settles() {
        for (_, stop) in STOPS {
            let minimum = point(stop, quench());
            let spectrum = minimum
                .clone()
                .with_lowest(0.1 / 3.0, Array1::from_elem(6, 6.0_f64.sqrt().recip()))
                .and_then(|point| point.with_negative_count(0, 1e-4 / 3.0))
                .unwrap();
            for original in [minimum, spectrum] {
                let text = serde_json::to_string(&PointMetadata::of(&original).unwrap()).unwrap();
                let stored: PointMetadata = serde_json::from_str(&text).unwrap();
                assert_eq!(stored.stationary(original.point.clone()).unwrap(), original);
            }
        }
    }

    #[test]
    fn a_point_that_a_frame_cannot_give_back_is_not_written() {
        let settled = StopReason::Converged;
        let method = SolverIdentity::new(Method::fire(FireKind::V1), quench().path);
        let mut setting = quench();
        setting.path.control.ftol_rel = Some(1e-9);
        let mut format = point(settled, quench());
        format.format += 1;
        for (refused, reason) in [
            (point(StopReason::MaxIter, quench()), "no name for MaxIter"),
            (point(settled, method), "no name for Fire"),
            (point(settled, setting), "cannot hold every setting"),
            (format, "format 2 is not 1"),
        ] {
            let error = PointMetadata::of(&refused).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
    }

    /// Version 3 kept the energy of a minimum and the largest component of
    /// its gradient. The gradient, its charge and its solver are not in the
    /// file, so no record can come from it.
    #[test]
    fn a_frame_of_an_older_layout_is_refused_by_its_version() {
        let geometry = DescriptorGeometry::finite(1.0).unwrap();
        let stationary = point(StopReason::Converged, quench());
        let minimum = MinimumRecord {
            id: 0,
            descriptor: universal_descriptor_space(geometry)
                .describe(stationary.point.view(), None)
                .unwrap(),
            context: StructureContext::new(None, Some(geometry), None),
            stationary,
        };
        let provenance = PesProvenance {
            campaign: "layouts".into(),
            replica: 0,
            event_sequence: 0,
            potential: serde_json::Value::Null,
            exploration: serde_json::Value::Null,
            software: BTreeMap::new(),
            units: PesUnits::new(1.0, 1.0, 1.0, "angstrom", "eV", "amu").unwrap(),
        };
        let mut frame = frame_for_minimum(5, &minimum, &provenance).unwrap();
        assert_eq!(decode_envelope(&frame, 5).unwrap().version, STORE_VERSION);

        let mut metadata = frame.header.metadata.remove(METADATA_KEY).unwrap();
        metadata["version"] = serde_json::json!(3);
        metadata["record"] = serde_json::json!({
            "kind": "minimum",
            "id": 0,
            "energy_bits": (-1.0_f64 / 3.0).to_bits(),
            "max_gradient_bits": (1e-9_f64 / 3.0).to_bits(),
        });
        frame.header.metadata.insert(METADATA_KEY.into(), metadata);
        let error = decode_envelope(&frame, 5).unwrap_err().to_string();
        assert!(error.contains("version 3, expected version 4"), "{error}");
    }
}
