//! TOML overlay of SOAP settings through `rgconf`.
//!
//! The canonical profile resolves `[descriptor.soap]` and `[soap]` onto the
//! same keys. A key is copied only when rgconf marks it explicitly set (or
//! a later user layer). Schema defaults stay out, so an omitted field keeps
//! [`SoapSpec::default`] or the value already stored on the spec.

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
/// unknown parameter, contradicts itself, or violates a catalog bound.
pub fn apply_soap_toml(spec: &mut SoapSpec, toml_text: &str, path: &str) -> Result<(), ConfError> {
    let resolution = resolve_detailed(toml_text, path)?;
    if let Some(value) = explicit(&resolution, "descriptor.soap.maxRadial") {
        spec.n_max = as_usize(value, "descriptor.soap.maxRadial")?;
    }
    if let Some(value) = explicit(&resolution, "descriptor.soap.maxAngular") {
        spec.l_max = as_usize(value, "descriptor.soap.maxAngular")?;
    }
    if let Some(value) = explicit(&resolution, "descriptor.soap.cutoffAngstrom") {
        spec.rcut_nn = as_f64(value, "descriptor.soap.cutoffAngstrom")?;
    }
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
/// when a resolved enum or species list cannot be stored.
#[cfg(feature = "rgdesc")]
pub fn rgdesc_soap_config_from_toml(
    toml_text: &str,
    path: &str,
) -> Result<rgdesc_core::SoapConfig, ConfError> {
    let resolution = resolve_detailed(toml_text, path)?;
    let mut config = rgdesc_core::SoapConfig::default();
    overlay_rgdesc(&mut config, &resolution)?;
    Ok(config)
}

fn resolve_detailed(text: &str, path: &str) -> Result<Resolution, ConfError> {
    let mut resolver = Resolver::new(Profile::RgconfCanonical);
    resolver.merge_toml(ConfigLayer::JobConfigFile, text, path)?;
    Ok(resolver.resolve()?)
}

fn explicit<'a>(resolution: &'a Resolution, key: &str) -> Option<&'a ParamValue> {
    let field = resolution.get(key)?;
    if is_user_set(field.status) {
        Some(&field.value)
    } else {
        None
    }
}

fn is_user_set(status: ValueStatus) -> bool {
    matches!(
        status,
        ValueStatus::ExplicitlySet | ValueStatus::LayeredOverride | ValueStatus::DeprecatedAlias
    )
}

fn field_err(key: &str, message: String) -> ConfError {
    ConfError::Field {
        key: key.to_string(),
        message,
    }
}

fn as_f64(value: &ParamValue, key: &str) -> Result<f64, ConfError> {
    match value {
        ParamValue::Float(number) => Ok(*number),
        ParamValue::Int(number) => Ok(*number as f64),
        ParamValue::Uint(number) => Ok(*number as f64),
        other => Err(field_err(key, format!("expected a number, found {other}"))),
    }
}

fn as_usize(value: &ParamValue, key: &str) -> Result<usize, ConfError> {
    let wide = match value {
        ParamValue::Uint(number) => *number,
        ParamValue::Int(number) => u64::try_from(*number)
            .map_err(|_| field_err(key, format!("expected an unsigned integer, found {number}")))?,
        other => {
            return Err(field_err(
                key,
                format!("expected an unsigned integer, found {other}"),
            ));
        }
    };
    usize::try_from(wide).map_err(|_| field_err(key, format!("value {wide} does not fit usize")))
}

#[cfg(feature = "rgdesc")]
fn as_bool(value: &ParamValue, key: &str) -> Result<bool, ConfError> {
    match value {
        ParamValue::Bool(bit) => Ok(*bit),
        other => Err(field_err(key, format!("expected a boolean, found {other}"))),
    }
}

#[cfg(feature = "rgdesc")]
fn as_text<'a>(value: &'a ParamValue, key: &str) -> Result<&'a str, ConfError> {
    match value {
        ParamValue::Text(text) => Ok(text.as_str()),
        other => Err(field_err(key, format!("expected text, found {other}"))),
    }
}

#[cfg(feature = "rgdesc")]
fn overlay_rgdesc(
    config: &mut rgdesc_core::SoapConfig,
    resolution: &Resolution,
) -> Result<(), ConfError> {
    if let Some(value) = explicit(resolution, "descriptor.soap.cutoffAngstrom") {
        config.cutoff = as_f64(value, "descriptor.soap.cutoffAngstrom")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.gaussianWidthAngstrom") {
        config.gaussian_width = as_f64(value, "descriptor.soap.gaussianWidthAngstrom")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.maxRadial") {
        config.max_radial = as_usize(value, "descriptor.soap.maxRadial")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.maxAngular") {
        config.max_angular = as_usize(value, "descriptor.soap.maxAngular")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.radialBasis") {
        config.radial_basis = radial_basis(as_text(value, "descriptor.soap.radialBasis")?)?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.smoothing") {
        config.smoothing = smoothing_kind(
            config.smoothing,
            as_text(value, "descriptor.soap.smoothing")?,
        )?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.smoothingWidthAngstrom") {
        config.smoothing = smoothing_width(
            config.smoothing,
            as_f64(value, "descriptor.soap.smoothingWidthAngstrom")?,
        );
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.includeL0") {
        config.include_l0 = as_bool(value, "descriptor.soap.includeL0")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.centerAtomWeight") {
        config.center_atom_weight = as_f64(value, "descriptor.soap.centerAtomWeight")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.offDiagonalSqrt2") {
        config.off_diagonal_sqrt2 = as_bool(value, "descriptor.soap.offDiagonalSqrt2")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.speciesVocab") {
        config.species_vocab = as_u32_list(value, "descriptor.soap.speciesVocab")?;
    }
    apply_auto_scale(config, resolution)?;
    Ok(())
}

#[cfg(feature = "rgdesc")]
fn radial_basis(name: &str) -> Result<rgdesc_core::RadialBasisKind, ConfError> {
    match name {
        "gto" => Ok(rgdesc_core::RadialBasisKind::Gto),
        "chebyshev" => Ok(rgdesc_core::RadialBasisKind::Chebyshev),
        "sphericalBessel" => Ok(rgdesc_core::RadialBasisKind::SphericalBessel),
        other => Err(field_err(
            "descriptor.soap.radialBasis",
            format!("unknown radial basis `{other}`"),
        )),
    }
}

#[cfg(feature = "rgdesc")]
fn carried_width(smoothing: rgdesc_core::CutoffSmoothing) -> f64 {
    match smoothing {
        rgdesc_core::CutoffSmoothing::ShiftedCosine { width }
        | rgdesc_core::CutoffSmoothing::PolynomialC2 { width } => width,
        rgdesc_core::CutoffSmoothing::None => 0.5,
    }
}

#[cfg(feature = "rgdesc")]
fn smoothing_kind(
    current: rgdesc_core::CutoffSmoothing,
    name: &str,
) -> Result<rgdesc_core::CutoffSmoothing, ConfError> {
    let width = carried_width(current);
    match name {
        "shiftedCosine" => Ok(rgdesc_core::CutoffSmoothing::ShiftedCosine { width }),
        "polynomialC2" => Ok(rgdesc_core::CutoffSmoothing::PolynomialC2 { width }),
        "none" => Ok(rgdesc_core::CutoffSmoothing::None),
        other => Err(field_err(
            "descriptor.soap.smoothing",
            format!("unknown cutoff smoothing `{other}`"),
        )),
    }
}

#[cfg(feature = "rgdesc")]
fn smoothing_width(
    current: rgdesc_core::CutoffSmoothing,
    width: f64,
) -> rgdesc_core::CutoffSmoothing {
    match current {
        rgdesc_core::CutoffSmoothing::ShiftedCosine { .. } => {
            rgdesc_core::CutoffSmoothing::ShiftedCosine { width }
        }
        rgdesc_core::CutoffSmoothing::PolynomialC2 { .. } => {
            rgdesc_core::CutoffSmoothing::PolynomialC2 { width }
        }
        rgdesc_core::CutoffSmoothing::None => rgdesc_core::CutoffSmoothing::None,
    }
}

#[cfg(feature = "rgdesc")]
fn as_u32_list(value: &ParamValue, key: &str) -> Result<Vec<u32>, ConfError> {
    let ParamValue::IntList(items) = value else {
        return Err(field_err(
            key,
            format!("expected an integer list, found {value}"),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let number = u32::try_from(*item)
            .map_err(|_| field_err(key, format!("atomic number {item} is outside u32")))?;
        out.push(number);
    }
    Ok(out)
}

#[cfg(feature = "rgdesc")]
fn apply_auto_scale(
    config: &mut rgdesc_core::SoapConfig,
    resolution: &Resolution,
) -> Result<(), ConfError> {
    let flag = match explicit(resolution, "descriptor.soap.autoScaleFromRnn") {
        Some(value) => Some(as_bool(value, "descriptor.soap.autoScaleFromRnn")?),
        None => None,
    };
    if flag == Some(false) {
        config.auto_scale = None;
        return Ok(());
    }
    if flag != Some(true) {
        return Ok(());
    }
    let mut params = rgdesc_core::AutoScaleParams::default();
    if let Some(value) = explicit(resolution, "descriptor.soap.autoCutoffFactor") {
        params.cutoff_factor = as_f64(value, "descriptor.soap.autoCutoffFactor")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.autoGaussianFactor") {
        params.gaussian_factor = as_f64(value, "descriptor.soap.autoGaussianFactor")?;
    }
    if let Some(value) = explicit(resolution, "descriptor.soap.autoSmoothingFactor") {
        params.smoothing_factor = as_f64(value, "descriptor.soap.autoSmoothingFactor")?;
    }
    config.auto_scale = Some(params);
    Ok(())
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
