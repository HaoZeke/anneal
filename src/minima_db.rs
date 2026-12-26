//! Durable corpus of quenched minima, one trajectory per system,
//! temperature and seed, on readcon-db.
//!
//! Every search run leaves its validated minima here rather than in a log:
//! the structure, its plain energy to full precision, the system it belongs
//! to, the temperature of the walk that found it and the seed. A trajectory
//! per seed keeps concurrent seeds from contending on one trajectory, and a
//! system-and-temperature query folds the seeds back together. Energies are
//! stored as exact bit patterns beside the CON energy field, so a minimum
//! read back is the one written.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::catalog::SignatureDigest;
use ndarray::ArrayView1;
use readcon_core::helpers::atomic_number_to_symbol;
use readcon_core::types::{ConFrameBuilder, meta};
use readcon_core::units::{parse_unit_expression, validate_unit_for_quantity};
use readcon_db::{ConCorpus, FrameKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const METADATA_KEY: &str = "anneal_minima";
const SCHEMA: &str = "anneal-minima";
const VERSION: u32 = 2;
/// A box large enough that no cluster used here touches it; the frames are
/// nonperiodic and the box is a format requirement, not a cell.
const OPEN_BOX: f64 = 500.0;

/// Which run a set of minima came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaSet {
    /// System name, such as `lj75` or `water6-gfn2`.
    pub system: String,
    /// Metropolis temperature of the walk, in the objective's energy units.
    pub temperature: f64,
    /// Seed of the run.
    pub seed: u64,
}

impl MinimaSet {
    /// The trajectory this set writes to.
    pub fn trajectory_id(&self, signature_digest: SignatureDigest) -> u64 {
        let mut hasher = Sha256::new();
        hasher.update(SCHEMA.as_bytes());
        hasher.update([0]);
        hasher.update(signature_digest);
        hasher.update((self.system.len() as u64).to_be_bytes());
        hasher.update(self.system.as_bytes());
        hasher.update(self.temperature.to_bits().to_be_bytes());
        hasher.update(self.seed.to_be_bytes());
        let digest = hasher.finalize();
        u64::from_be_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ])
    }
}

/// Native units of the stored values, recorded beside them.
///
/// A CON header can only name physical units. For a unit of the model, such as
/// `sigma`, the header of the frame reads angstrom and eV with the numbers as
/// they are, so a viewer draws one `sigma` as one angstrom. The record keeps
/// the names given here and the exact values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaUnits {
    /// Name of the length unit the coordinates carry, such as `sigma`.
    pub length: String,
    /// Name of the energy unit, such as `epsilon`.
    pub energy: String,
}

impl MinimaUnits {
    /// The units object of the CON header.
    fn header(&self) -> Result<serde_json::Value, MinimaDbError> {
        Ok(serde_json::json!({
            "length": header_unit("length", &self.length, "angstrom")?,
            "energy": header_unit("energy", &self.energy, "eV")?,
        }))
    }
}

/// The name a CON header takes for `name`: itself for a physical unit of
/// `quantity`, `nominal` for a unit of the model.
///
/// CON units are case sensitive. A physical unit in the wrong case, or of
/// another quantity, is a mistake and is refused, because `nominal` would
/// give its numbers a wrong unit.
fn header_unit<'a>(
    quantity: &str,
    name: &'a str,
    nominal: &'static str,
) -> Result<&'a str, MinimaDbError> {
    let Err(refused) = validate_unit_for_quantity(quantity, name) else {
        return Ok(name);
    };
    if parse_unit_expression(name).is_ok() {
        return Err(MinimaDbError::InvalidRecord(refused.to_string()));
    }
    let lower = name.to_lowercase();
    if parse_unit_expression(&lower).is_ok() {
        return Err(MinimaDbError::InvalidRecord(format!(
            "{refused}; did you mean '{lower}'?"
        )));
    }
    Ok(nominal)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Envelope {
    schema: String,
    version: u32,
    signature_digest: SignatureDigest,
    set: MinimaSet,
    units: MinimaUnits,
    energy_bits: u64,
    coordinate_bits: Vec<u64>,
    provenance: serde_json::Value,
}

/// One stored minimum.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredMinimum {
    /// The run that found it.
    pub set: MinimaSet,
    /// Exact plain energy.
    pub energy: f64,
    /// Exact coordinates.
    pub coordinates: Vec<f64>,
}

/// Errors of the minima corpus.
#[derive(Debug, thiserror::Error)]
pub enum MinimaDbError {
    /// The underlying corpus failed.
    #[error("minima corpus failed: {0}")]
    Database(#[from] readcon_db::Error),
    /// A record could not be encoded or decoded.
    #[error("minima record is invalid: {0}")]
    InvalidRecord(String),
    /// Metadata serialization failed.
    #[error("minima metadata failed: {0}")]
    Json(#[from] serde_json::Error),
}

/// A readcon-db corpus of minima.
pub struct MinimaCorpus {
    corpus: Arc<ConCorpus>,
    path: PathBuf,
    signature_digest: SignatureDigest,
}

/// One open environment per path per process: the store refuses a second
/// environment on the same path, and a driver that loops over seeds opens
/// the corpus once per seed.
fn registry() -> &'static Mutex<BTreeMap<PathBuf, Arc<ConCorpus>>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<PathBuf, Arc<ConCorpus>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

impl MinimaCorpus {
    /// Open or create the corpus below `root`, in the directory named by the
    /// canonical system-signature digest. A second open of that exact system
    /// in one process shares the first environment.
    pub fn open(
        root: impl AsRef<Path>,
        signature_digest: SignatureDigest,
    ) -> Result<Self, MinimaDbError> {
        let path = root.as_ref().join(digest_directory(signature_digest));
        let canonical = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let mut open = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let corpus = match open.get(&canonical) {
            Some(shared) => Arc::clone(shared),
            None => {
                let shared = Arc::new(ConCorpus::open(&path)?);
                let canonical = std::fs::canonicalize(&path).unwrap_or(canonical);
                open.insert(canonical, Arc::clone(&shared));
                shared
            }
        };
        Ok(Self {
            corpus,
            path,
            signature_digest,
        })
    }

    /// Where the corpus lives.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Canonical PES identity bound to this corpus environment.
    pub fn signature_digest(&self) -> SignatureDigest {
        self.signature_digest
    }

    /// Append the distinct minima of one run.
    ///
    /// Exact repeated coordinates whose energies differ by at most
    /// `energy_tolerance` are stored once within a call. Equal energy alone is
    /// not a structure identity test. Returns how many frames were appended.
    pub fn record(
        &self,
        set: &MinimaSet,
        species: &[u32],
        units: &MinimaUnits,
        entries: &[(f64, ArrayView1<'_, f64>)],
        energy_tolerance: f64,
        provenance: serde_json::Value,
    ) -> Result<usize, MinimaDbError> {
        let mut kept: Vec<(f64, ArrayView1<'_, f64>)> = Vec::new();
        for &(energy, coordinates) in entries {
            if !energy.is_finite() {
                return Err(MinimaDbError::InvalidRecord(
                    "minimum energy is nonfinite".into(),
                ));
            }
            if coordinates.len() % 3 != 0 || coordinates.is_empty() {
                return Err(MinimaDbError::InvalidRecord(format!(
                    "coordinates have length {}",
                    coordinates.len()
                )));
            }
            if kept.iter().any(|(seen_energy, seen_coordinates)| {
                (seen_energy - energy).abs() <= energy_tolerance
                    && seen_coordinates.len() == coordinates.len()
                    && seen_coordinates
                        .iter()
                        .zip(coordinates.iter())
                        .all(|(seen, value)| seen.to_bits() == value.to_bits())
            }) {
                continue;
            }
            kept.push((energy, coordinates));
        }
        if kept.is_empty() {
            return Ok(0);
        }
        kept.sort_by(|a, b| a.0.total_cmp(&b.0));
        let header_units = units.header()?;
        let mut frames = Vec::with_capacity(kept.len());
        for (energy, coordinates) in &kept {
            let atoms = coordinates.len() / 3;
            let envelope = Envelope {
                schema: SCHEMA.into(),
                version: VERSION,
                signature_digest: self.signature_digest,
                set: set.clone(),
                units: units.clone(),
                energy_bits: energy.to_bits(),
                coordinate_bits: coordinates.iter().map(|v| v.to_bits()).collect(),
                provenance: provenance.clone(),
            };
            let mut metadata = BTreeMap::new();
            metadata.insert(meta::UNITS.into(), header_units.clone());
            metadata.insert(meta::PBC.into(), serde_json::json!([false, false, false]));
            metadata.insert(METADATA_KEY.into(), serde_json::to_value(&envelope)?);
            let mut builder = ConFrameBuilder::new([OPEN_BOX; 3], [90.0; 3]);
            builder.prebox_header(format!(
                "Anneal minimum {} T={} seed={}",
                set.system, set.temperature, set.seed
            ));
            builder.metadata(metadata);
            builder.set_energy(*energy);
            for atom in 0..atoms {
                let z = species.get(atom).copied().unwrap_or(0);
                builder.add_atom(
                    atomic_number_to_symbol(u64::from(z)),
                    coordinates[3 * atom] + OPEN_BOX / 2.0,
                    coordinates[3 * atom + 1] + OPEN_BOX / 2.0,
                    coordinates[3 * atom + 2] + OPEN_BOX / 2.0,
                    [false; 3],
                    atom as u64,
                    1.0,
                );
            }
            frames.push(
                builder
                    .build()
                    .map_err(|error| MinimaDbError::InvalidRecord(error.to_string()))?,
            );
        }
        let source = serde_json::to_string(set)?;
        let appended = self.corpus.extend_trajectory_frames(
            set.trajectory_id(self.signature_digest),
            &frames,
            format!("{SCHEMA} {source}"),
        )?;
        let _ = appended;
        Ok(frames.len())
    }

    /// Every stored minimum of one system at one temperature, across seeds,
    /// sorted by energy.
    pub fn minima(
        &self,
        system: &str,
        temperature: f64,
    ) -> Result<Vec<StoredMinimum>, MinimaDbError> {
        let mut found = Vec::new();
        for key in self.corpus.list_frame_keys()? {
            if let Some(minimum) = self.decode(key)?
                && minimum.set.system == system
                && minimum.set.temperature.to_bits() == temperature.to_bits()
            {
                found.push(minimum);
            }
        }
        found.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        Ok(found)
    }

    /// Distinct energies of one system at one temperature, folded across
    /// seeds at `tolerance`, lowest first.
    pub fn distinct_energies(
        &self,
        system: &str,
        temperature: f64,
        tolerance: f64,
    ) -> Result<Vec<f64>, MinimaDbError> {
        let mut distinct: Vec<f64> = Vec::new();
        for minimum in self.minima(system, temperature)? {
            if distinct
                .last()
                .is_none_or(|last| (minimum.energy - last).abs() > tolerance)
            {
                distinct.push(minimum.energy);
            }
        }
        Ok(distinct)
    }

    fn decode(&self, key: FrameKey) -> Result<Option<StoredMinimum>, MinimaDbError> {
        let frame = self.corpus.get_frame(key)?;
        let Some(value) = frame.header.metadata.get(METADATA_KEY) else {
            return Ok(None);
        };
        let envelope: Envelope = serde_json::from_value(value.clone())?;
        if envelope.schema != SCHEMA
            || envelope.version != VERSION
            || envelope.signature_digest != self.signature_digest
        {
            return Ok(None);
        }
        Ok(Some(StoredMinimum {
            set: envelope.set,
            energy: f64::from_bits(envelope.energy_bits),
            coordinates: envelope
                .coordinate_bits
                .iter()
                .map(|bits| f64::from_bits(*bits))
                .collect(),
        }))
    }
}

fn digest_directory(digest: SignatureDigest) -> String {
    let mut encoded = String::with_capacity(2 * digest.len());
    for byte in digest {
        let _ = write!(&mut encoded, "{byte:02x}");
    }
    encoded
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// The header units of the one frame recorded with `length` and `energy`,
    /// and the names its record keeps.
    fn recorded(length: &str, energy: &str) -> Result<[serde_json::Value; 2], MinimaDbError> {
        let dir = tempfile::tempdir().unwrap();
        let corpus = MinimaCorpus::open(dir.path().join("minima"), [0x13; 32])?;
        let units = MinimaUnits {
            length: length.into(),
            energy: energy.into(),
        };
        let set = MinimaSet {
            system: "dimer".into(),
            temperature: 0.8,
            seed: 1,
        };
        let x = array![0.0, 0.0, 0.0, 1.25, 0.0, 0.0];
        corpus.record(
            &set,
            &[],
            &units,
            &[(-1.0, x.view())],
            1e-6,
            serde_json::json!({}),
        )?;
        let key = corpus.corpus.list_frame_keys()?[0];
        let frame = corpus.corpus.get_frame(key)?;
        assert_eq!(
            frame.header.energy(),
            Some(-1.0),
            "the energy is not scaled"
        );
        let gap = frame.xyz_at(1)[0] - frame.xyz_at(0)[0];
        assert_eq!(gap, 1.25, "the coordinates are not scaled");
        let metadata = &frame.header.metadata;
        Ok([
            metadata.get(meta::UNITS).unwrap().clone(),
            metadata.get(METADATA_KEY).unwrap()["units"].clone(),
        ])
    }

    #[test]
    fn a_unit_of_the_model_is_named_in_the_record_and_not_in_the_header() {
        for (length, energy) in [
            ("sigma", "epsilon"),
            ("sutton-chen-a", "sutton-chen-epsilon"),
        ] {
            let [header, record] = recorded(length, energy).unwrap();
            assert_eq!(
                header,
                serde_json::json!({"length": "angstrom", "energy": "eV"})
            );
            assert_eq!(
                record,
                serde_json::json!({"length": length, "energy": energy})
            );
        }
    }

    #[test]
    fn a_physical_unit_is_named_in_the_header() {
        for (length, energy) in [("angstrom", "eV"), ("bohr", "hartree"), ("nm", "meV")] {
            let [header, record] = recorded(length, energy).unwrap();
            assert_eq!(
                header,
                serde_json::json!({"length": length, "energy": energy})
            );
            assert_eq!(record, header);
        }
    }

    #[test]
    fn a_misspelled_physical_unit_is_refused() {
        for (length, energy, message) in [
            ("Bohr", "hartree", "did you mean 'bohr'?"),
            ("bohr", "Hartree", "did you mean 'hartree'?"),
            ("eV", "eV", "'eV' is not valid for quantity 'length'"),
            ("angstrom", "angstrom", "not valid for quantity 'energy'"),
        ] {
            let error = recorded(length, energy).unwrap_err().to_string();
            assert!(error.contains(message), "{length} {energy}: {error}");
        }
    }
}
