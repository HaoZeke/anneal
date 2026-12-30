// Copyright (c) anneal developers

//! Typed exceptions for `anneal`.
//!
//! Every exception derives from `ValueError`, so code that catches
//! `ValueError` keeps working. The classes tell a caller what to fix:
//! a bad argument, a bad box, a configuration the library rejects, or a
//! search that found no finite start.

use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::InputError;
use crate::methods::cluster_hopping::{
    InvalidConfig, RemovedConfigKeyError as RemovedKey, SearchError,
};

pyo3::create_exception!(
    anneal,
    AnnealError,
    PyValueError,
    "Base class of every error that `anneal` raises for a rejected input or a failed search."
);
pyo3::create_exception!(
    anneal,
    InvalidArgumentError,
    AnnealError,
    "An argument has a value, length or combination that the call cannot use, or a number of points whose state length does not fit in a machine word."
);
pyo3::create_exception!(
    anneal,
    BoundsError,
    InvalidArgumentError,
    "The box is empty, has sides of different lengths, has a bound that is not a number, not finite or not ordered, or has a slack that is negative or not finite."
);
pyo3::create_exception!(
    anneal,
    ConfigError,
    AnnealError,
    "A configuration payload could not be read. The `key` attribute names the offending key."
);
pyo3::create_exception!(
    anneal,
    RemovedConfigKeyError,
    ConfigError,
    "A configuration sets a key that a past release removed."
);
pyo3::create_exception!(
    anneal,
    NoFiniteStartError,
    AnnealError,
    "No initial quench was finite. The `attempts` attribute counts the quenches tried."
);
pyo3::create_exception!(
    anneal,
    FeatureUnavailableError,
    AnnealError,
    "The call needs a Cargo feature that this build of `anneal` does not include."
);

pub(crate) fn invalid_argument(msg: impl Into<String>) -> PyErr {
    InvalidArgumentError::new_err(msg.into())
}

pub(crate) fn bounds_error(msg: impl Into<String>) -> PyErr {
    BoundsError::new_err(msg.into())
}

#[cfg(not(feature = "graphkey"))]
pub(crate) fn feature_unavailable(msg: impl Into<String>) -> PyErr {
    FeatureUnavailableError::new_err(msg.into())
}

impl From<InputError> for PyErr {
    fn from(err: InputError) -> Self {
        match err {
            InputError::Bounds(message) => bounds_error(message),
            InputError::Argument(message) => invalid_argument(message),
            InputError::Memory(message) => PyMemoryError::new_err(message),
            InputError::MissingKernels(message) => PyRuntimeError::new_err(message),
        }
    }
}

impl From<InvalidConfig> for PyErr {
    fn from(InvalidConfig(message): InvalidConfig) -> Self {
        invalid_argument(message)
    }
}

/// Map a rejected configuration payload to its exception, with `key` set.
pub(crate) fn config_error(err: &RemovedKey) -> PyErr {
    let parse_failure = err.key == "<json>" || err.key == "<toml>";
    let msg = err.message.clone();
    let py_err = if parse_failure {
        ConfigError::new_err(msg)
    } else {
        RemovedConfigKeyError::new_err(msg)
    };
    Python::attach(|py| {
        let _ = py_err.value(py).setattr("key", err.key.as_str());
    });
    py_err
}

/// Map a failed search to its exception.
pub(crate) fn search_error(err: &SearchError) -> PyErr {
    match err {
        SearchError::NoFiniteStart { attempts } => {
            let py_err = NoFiniteStartError::new_err(err.to_string());
            Python::attach(|py| {
                let _ = py_err.value(py).setattr("attempts", *attempts);
            });
            py_err
        }
        SearchError::InvalidConfig(message) => invalid_argument(message.clone()),
        SearchError::InvalidInput(err) => err.clone().into(),
        SearchError::UnnamedCharge { .. } => PyRuntimeError::new_err(err.to_string()),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("AnnealError", py.get_type::<AnnealError>())?;
    m.add(
        "InvalidArgumentError",
        py.get_type::<InvalidArgumentError>(),
    )?;
    m.add("BoundsError", py.get_type::<BoundsError>())?;
    m.add("ConfigError", py.get_type::<ConfigError>())?;
    m.add(
        "RemovedConfigKeyError",
        py.get_type::<RemovedConfigKeyError>(),
    )?;
    m.add("NoFiniteStartError", py.get_type::<NoFiniteStartError>())?;
    m.add(
        "FeatureUnavailableError",
        py.get_type::<FeatureUnavailableError>(),
    )?;
    Ok(())
}
