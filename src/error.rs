use thiserror::Error;

/// Error type returned by all fallible operations in `anneal-core`.
#[derive(Debug, Error)]
pub enum Error {
    /// Returned when an SA component pairing fails the algebra's
    /// composition laws (L1-L4 of the IISE manuscript).
    #[error("law violation: {0}")]
    LawViolation(String),
    /// Returned when an SA configuration is internally inconsistent
    /// (e.g. epoch counter out of range, temperature non-positive).
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}

/// Why a checked entry point (`try_...`) refused its input.
///
/// An unusable argument is refused before the first objective call. An error
/// that a later step finds, as in [`try_run_rs`](crate::try_run_rs), comes
/// after the calls already made. The unchecked functions of the same names
/// panic on some of these inputs, abort on others and run on with the rest.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum InputError {
    /// The box is empty, has sides of different lengths, or has a bound or a
    /// width that the search cannot use.
    #[error("{0}")]
    Bounds(String),
    /// A start, a number or a count that the call cannot use.
    #[error("{0}")]
    Argument(String),
    /// The input is valid and the machine cannot hold what the call builds
    /// from it. The same call can succeed on a larger machine.
    #[error("{0}")]
    Memory(String),
    /// The potential runs on the rgpot kernels and none are installed. See
    /// [`install_rgpot_kernels!`](crate::install_rgpot_kernels).
    #[error("{0}")]
    MissingKernels(String),
}

impl From<InputError> for Error {
    fn from(err: InputError) -> Self {
        Self::InvalidConfig(err.to_string())
    }
}
