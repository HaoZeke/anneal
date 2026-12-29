//! TOML overlay of SOAP settings through `rgconf`.
//!
//! The canonical profile resolves `[descriptor.soap]` and `[soap]` onto the
//! same keys. A key is copied only when rgconf marks it explicitly set (or
//! a later user layer). Schema defaults stay out, so an omitted field keeps
//! [`SoapSpec::default`](crate::soap::SoapSpec::default) or the value already stored on the spec.

use crate::soap::SoapSpec;
use rgconf::{ConfigLayer, ParamValue, Profile, Resolution, Resolver, ValueStatus};
use thiserror::Error;

/// Failure while reading a SOAP TOML overlay through rgconf.
#[derive(Debug, Error)]
pub enum ConfError {
    /// rgconf rejected the document: bad TOML, an unknown key, a
    /// contradiction, or a value outside the catalog bounds.
    #[error(transparent)]
    Resolve(#[from] rgconf::Error),
    /// A resolved SOAP field could not be stored on the target spec.
    #[error("{key}: {message}")]
    Field {
        /// Canonical rgconf parameter key that failed conversion.
        key: String,
        /// Reason the resolved value could not be stored.
        message: String,
    },
}

/// Write each explicitly set SOAP key in `toml_text` onto `spec`.
///
/// `SoapSpec` stores three of the catalog fields:
/// `descriptor.soap.maxRadial` as `n_max`, `descriptor.soap.maxAngular` as
/// `l_max`, and `descriptor.soap.cutoffAngstrom` as `rcut_nn`. `[soap]`
/// aliases (`max_radial`, `max_angular`, `cutoff`) resolve to those same
/// keys. Other SOAP keys are checked by rgconf and then left unused here.
///
/// # Errors
///
/// Returns [`ConfError`] when the document is not valid TOML, names an
/// unknown parameter, contradicts itself, violates a catalog bound, or
/// holds a count above 32 bits. `spec` keeps its value then.
pub fn apply_soap_toml(spec: &mut SoapSpec, toml_text: &str, path: &str) -> Result<(), ConfError> {
    let section = SoapSection::read(toml_text, path)?;
    let mut read = *spec;
    section.set(&mut read.n_max, "maxRadial", as_count)?;
    section.set(&mut read.l_max, "maxAngular", as_count)?;
    section.set(&mut read.rcut_nn, "cutoffAngstrom", as_f64)?;
    *spec = read;
    Ok(())
}

/// Build a [`SoapSpec`] from [`SoapSpec::default`], then apply `toml_text`.
///
/// # Errors
///
/// Returns the same errors as [`apply_soap_toml`].
pub fn soap_spec_from_toml(toml_text: &str, path: &str) -> Result<SoapSpec, ConfError> {
    let mut spec = SoapSpec::default();
    apply_soap_toml(&mut spec, toml_text, path)?;
    Ok(spec)
}

/// Overlay explicitly set `descriptor.soap.*` keys onto [`rgdesc_core::SoapConfig::default`].
///
/// `speciesResolved` has no `SoapConfig` field. An empty `species_vocab`
/// is the single-channel state, and it changes only when `speciesVocab`
/// is set. Aggregation and normalization are not SOAP keys, so they stay
/// on the `SoapConfig` default.
///
/// # Errors
///
/// Returns the same document errors as [`apply_soap_toml`], plus [`ConfError::Field`]
/// when a resolved enum or species list cannot be stored, and when the
/// document sets a value that nothing reads: a factor of the automatic scale
/// without `autoScaleFromRnn = true`, or a smoothing width with the smoothing
/// `none`.
#[cfg(feature = "rgdesc")]
pub fn rgdesc_soap_config_from_toml(
    toml_text: &str,
    path: &str,
) -> Result<rgdesc_core::SoapConfig, ConfError> {
    let section = SoapSection::read(toml_text, path)?;
    let mut config = rgdesc_core::SoapConfig::default();
    section.set(&mut config.cutoff, "cutoffAngstrom", as_f64)?;
    section.set(&mut config.gaussian_width, "gaussianWidthAngstrom", as_f64)?;
    section.set(&mut config.max_radial, "maxRadial", as_count)?;
    section.set(&mut config.max_angular, "maxAngular", as_count)?;
    section.set(&mut config.radial_basis, "radialBasis", as_radial_basis)?;
    section.set(&mut config.include_l0, "includeL0", as_bool)?;
    section.set(&mut config.center_atom_weight, "centerAtomWeight", as_f64)?;
    section.set(&mut config.off_diagonal_sqrt2, "offDiagonalSqrt2", as_bool)?;
    section.set(&mut config.species_vocab, "speciesVocab", as_u32_list)?;
    section.set_smoothing(&mut config.smoothing)?;
    section.set_auto_scale(&mut config.auto_scale)?;
    Ok(config)
}

/// The `descriptor.soap` section of a resolved document. Its keys are named
/// without the section.
struct SoapSection(Resolution);

impl SoapSection {
    fn read(text: &str, path: &str) -> Result<Self, ConfError> {
        let mut resolver = Resolver::new(Profile::RgconfCanonical);
        resolver.merge_toml(ConfigLayer::JobConfigFile, text, path)?;
        Ok(Self(resolver.resolve()?))
    }

    /// The value of a key the document sets.
    fn explicit(&self, key: &str) -> Option<&ParamValue> {
        let field = self.0.get(&canonical(key))?;
        is_user_set(field.status).then_some(&field.value)
    }

    /// Store an explicitly set key, and leave `slot` alone without one.
    fn set<T>(
        &self,
        slot: &mut T,
        key: &str,
        read: impl FnOnce(&ParamValue) -> Result<T, String>,
    ) -> Result<(), ConfError> {
        if let Some(value) = self.explicit(key) {
            *slot = read(value).map_err(|message| field_err(key, message))?;
        }
        Ok(())
    }

    /// Refuse an explicitly set key that nothing reads.
    #[cfg(feature = "rgdesc")]
    fn refuse(&self, key: &str, unless: &str) -> Result<(), ConfError> {
        match self.explicit(key) {
            Some(_) => Err(field_err(key, format!("nothing reads it without {unless}"))),
            None => Ok(()),
        }
    }

    /// The taper of the cutoff: its kind, then its width.
    #[cfg(feature = "rgdesc")]
    fn set_smoothing(&self, slot: &mut rgdesc_core::CutoffSmoothing) -> Result<(), ConfError> {
        use rgdesc_core::CutoffSmoothing::{None as Sharp, PolynomialC2, ShiftedCosine};

        let mut width = match *slot {
            ShiftedCosine { width } | PolynomialC2 { width } => width,
            Sharp => 0.5,
        };
        self.set(slot, "smoothing", |value| match as_text(value)? {
            "shiftedCosine" => Ok(ShiftedCosine { width }),
            "polynomialC2" => Ok(PolynomialC2 { width }),
            "none" => Ok(Sharp),
            other => Err(format!("unknown cutoff smoothing `{other}`")),
        })?;
        self.set(&mut width, "smoothingWidthAngstrom", as_f64)?;
        match slot {
            ShiftedCosine { width: slot } | PolynomialC2 { width: slot } => *slot = width,
            Sharp => self.refuse("smoothingWidthAngstrom", "a smoothing other than none")?,
        }
        Ok(())
    }

    /// The factors of the automatic scale, which `autoScaleFromRnn` turns on.
    #[cfg(feature = "rgdesc")]
    fn set_auto_scale(
        &self,
        slot: &mut Option<rgdesc_core::AutoScaleParams>,
    ) -> Result<(), ConfError> {
        let factors = [
            "autoCutoffFactor",
            "autoGaussianFactor",
            "autoSmoothingFactor",
        ];
        self.set(slot, "autoScaleFromRnn", |value| {
            Ok(as_bool(value)?.then(rgdesc_core::AutoScaleParams::default))
        })?;
        let Some(params) = slot else {
            return factors.iter().try_for_each(|key| {
                self.refuse(key, &format!("{} = true", canonical("autoScaleFromRnn")))
            });
        };
        self.set(&mut params.cutoff_factor, factors[0], as_f64)?;
        self.set(&mut params.gaussian_factor, factors[1], as_f64)?;
        self.set(&mut params.smoothing_factor, factors[2], as_f64)
    }
}

fn canonical(key: &str) -> String {
    format!("descriptor.soap.{key}")
}

fn field_err(key: &str, message: String) -> ConfError {
    ConfError::Field {
        key: canonical(key),
        message,
    }
}

fn is_user_set(status: ValueStatus) -> bool {
    matches!(
        status,
        ValueStatus::ExplicitlySet | ValueStatus::LayeredOverride | ValueStatus::DeprecatedAlias
    )
}

fn as_f64(value: &ParamValue) -> Result<f64, String> {
    match value {
        ParamValue::Float(number) => Ok(*number),
        ParamValue::Int(number) => Ok(*number as f64),
        ParamValue::Uint(number) => Ok(*number as f64),
        other => Err(format!("expected a number, found {other}")),
    }
}

/// A count, which the schema stores as `UInt32`.
fn as_count(value: &ParamValue) -> Result<usize, String> {
    match value {
        ParamValue::Uint(number) => u32::try_from(*number).ok(),
        ParamValue::Int(number) => u32::try_from(*number).ok(),
        _ => None,
    }
    .and_then(|number| usize::try_from(number).ok())
    .ok_or_else(|| format!("expected an unsigned integer of 32 bits, found {value}"))
}

#[cfg(feature = "rgdesc")]
fn as_bool(value: &ParamValue) -> Result<bool, String> {
    match value {
        ParamValue::Bool(bit) => Ok(*bit),
        other => Err(format!("expected a boolean, found {other}")),
    }
}

#[cfg(feature = "rgdesc")]
fn as_text(value: &ParamValue) -> Result<&str, String> {
    match value {
        ParamValue::Text(text) => Ok(text.as_str()),
        other => Err(format!("expected text, found {other}")),
    }
}

#[cfg(feature = "rgdesc")]
fn as_radial_basis(value: &ParamValue) -> Result<rgdesc_core::RadialBasisKind, String> {
    match as_text(value)? {
        "gto" => Ok(rgdesc_core::RadialBasisKind::Gto),
        "chebyshev" => Ok(rgdesc_core::RadialBasisKind::Chebyshev),
        "sphericalBessel" => Ok(rgdesc_core::RadialBasisKind::SphericalBessel),
        other => Err(format!("unknown radial basis `{other}`")),
    }
}

#[cfg(feature = "rgdesc")]
fn as_u32_list(value: &ParamValue) -> Result<Vec<u32>, String> {
    let ParamValue::IntList(items) = value else {
        return Err(format!("expected an integer list, found {value}"));
    };
    items
        .iter()
        .map(|item| {
            u32::try_from(*item).map_err(|_| format!("atomic number {item} is outside u32"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_toml_keeps_soap_spec_defaults() {
        let spec = soap_spec_from_toml("", "empty.toml").unwrap();
        assert_eq!(spec, SoapSpec::default());
        let spec = soap_spec_from_toml("# no soap keys\n", "comment.toml").unwrap();
        assert_eq!(spec, SoapSpec::default());
    }

    #[test]
    fn descriptor_soap_overrides_only_explicit_fields() {
        let spec = soap_spec_from_toml(
            "[descriptor.soap]\nmax_radial = 8\ncutoff_angstrom = 6.25\n",
            "descriptor.toml",
        )
        .unwrap();
        assert_eq!(spec.n_max, 8);
        assert_eq!(spec.rcut_nn, 6.25);
        assert_eq!(spec.l_max, SoapSpec::default().l_max);
        assert_ne!(spec.n_max, 6);
        assert_ne!(spec.rcut_nn, 4.0);
    }

    #[test]
    fn soap_section_overrides_only_explicit_fields() {
        let spec =
            soap_spec_from_toml("[soap]\nmax_angular = 6\ncutoff = 5.5\n", "soap.toml").unwrap();
        assert_eq!(spec.l_max, 6);
        assert_eq!(spec.rcut_nn, 5.5);
        assert_eq!(spec.n_max, SoapSpec::default().n_max);
    }

    #[test]
    fn apply_leaves_unmentioned_fields_on_the_spec() {
        let mut spec = SoapSpec {
            n_max: 9,
            l_max: 1,
            rcut_nn: 2.0,
        };
        apply_soap_toml(&mut spec, "[soap]\nmax_radial = 4\n", "partial.toml").unwrap();
        assert_eq!(
            spec,
            SoapSpec {
                n_max: 4,
                l_max: 1,
                rcut_nn: 2.0,
            }
        );
    }

    #[test]
    fn a_refused_document_leaves_the_spec_unchanged() {
        let before = SoapSpec {
            n_max: 9,
            l_max: 1,
            rcut_nn: 2.0,
        };
        let mut spec = before;
        // The schema stores the counts in 32 bits.
        let error = apply_soap_toml(
            &mut spec,
            "[soap]\nmax_radial = 4\nmax_angular = 5000000000\n",
            "wide.toml",
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("descriptor.soap.maxAngular"), "{error}");
        assert_eq!(spec, before);
    }

    #[test]
    fn unrelated_explicit_key_does_not_change_soap_spec() {
        let spec =
            soap_spec_from_toml("[descriptor]\nfamily = \"steinhardt\"\n", "family.toml").unwrap();
        assert_eq!(spec, SoapSpec::default());
    }

    #[test]
    fn rejects_bounds_on_mapped_and_unmapped_soap_keys() {
        let cutoff = soap_spec_from_toml("[descriptor.soap]\ncutoff_angstrom = 0\n", "cutoff.toml")
            .unwrap_err()
            .to_string();
        assert!(cutoff.contains("minimum"), "non-positive cutoff: {cutoff}");
        let radial = soap_spec_from_toml("[soap]\nmax_radial = 0\n", "radial.toml")
            .unwrap_err()
            .to_string();
        assert!(radial.contains("minimum"), "zero max_radial: {radial}");
        let width = soap_spec_from_toml("[soap]\nsmoothing_width = -0.1\n", "width.toml")
            .unwrap_err()
            .to_string();
        assert!(
            width.contains("minimum"),
            "negative smoothing width: {width}"
        );
    }

    #[cfg(feature = "rgdesc")]
    #[test]
    fn rgdesc_overlay_keeps_defaults_and_applies_descriptor_soap() {
        use rgdesc_core::{
            Aggregation, AutoScaleParams, CutoffSmoothing, Normalization, RadialBasisKind,
            SoapConfig,
        };

        let untouched = rgdesc_soap_config_from_toml("", "empty.toml").unwrap();
        assert_eq!(untouched, SoapConfig::default());

        let config = rgdesc_soap_config_from_toml(
            "\
[descriptor.soap]
cutoff_angstrom = 5.5
gaussian_width_angstrom = 0.22
smoothing_width_angstrom = 0.4
max_radial = 5
max_angular = 2
radial_basis = \"chebyshev\"
smoothing = \"polynomial_c2\"
include_l0 = false
center_atom_weight = 0.0
off_diagonal_sqrt2 = false
species_vocab = [1, 8]
auto_scale_from_rnn = true
auto_cutoff_factor = 1.5
auto_gaussian_factor = 0.2
auto_smoothing_factor = 0.1
",
            "soap.toml",
        )
        .unwrap();
        assert_eq!(
            config,
            SoapConfig {
                cutoff: 5.5,
                smoothing: CutoffSmoothing::PolynomialC2 { width: 0.4 },
                gaussian_width: 0.22,
                max_radial: 5,
                max_angular: 2,
                radial_basis: RadialBasisKind::Chebyshev,
                include_l0: false,
                center_atom_weight: 0.0,
                species_vocab: vec![1, 8],
                off_diagonal_sqrt2: false,
                aggregation: Aggregation::SystemMean,
                normalization: Normalization::None,
                auto_scale: Some(AutoScaleParams {
                    cutoff_factor: 1.5,
                    gaussian_factor: 0.2,
                    smoothing_factor: 0.1,
                }),
            }
        );
    }

    #[cfg(feature = "rgdesc")]
    #[test]
    fn a_setting_that_nothing_reads_is_refused_by_name() {
        let refusal = |text: &str| {
            rgdesc_soap_config_from_toml(text, "unread.toml")
                .unwrap_err()
                .to_string()
        };
        for (alias, key) in [
            ("auto_cutoff_factor", "descriptor.soap.autoCutoffFactor"),
            ("auto_gaussian_factor", "descriptor.soap.autoGaussianFactor"),
            (
                "auto_smoothing_factor",
                "descriptor.soap.autoSmoothingFactor",
            ),
        ] {
            for flag in ["", "auto_scale_from_rnn = false\n"] {
                let error = refusal(&format!("[soap]\n{flag}{alias} = 0.2\n"));
                assert!(
                    error.contains(key) && error.contains("descriptor.soap.autoScaleFromRnn"),
                    "{error}"
                );
            }
        }
        let error = refusal("[soap]\nsmoothing = \"none\"\nsmoothing_width = 0.4\n");
        assert!(
            error.contains("descriptor.soap.smoothingWidthAngstrom") && error.contains("none"),
            "{error}"
        );
    }

    #[cfg(feature = "rgdesc")]
    #[test]
    fn rgdesc_soap_alias_changes_only_the_cutoff() {
        use rgdesc_core::SoapConfig;

        let config = rgdesc_soap_config_from_toml("[soap]\ncutoff = 5.2\n", "alias.toml").unwrap();
        let expected = SoapConfig {
            cutoff: 5.2,
            ..SoapConfig::default()
        };
        assert_eq!(config, expected);
    }
}
