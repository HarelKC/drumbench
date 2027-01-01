//! Error type for session storage operations.

use std::fmt;

/// Errors returned by [`crate::SessionStore`] and its helpers.
#[derive(Debug)]
pub enum StorageError {
    /// A SQLite error (invalid schema constraint, duplicate key, ...).
    Sql(rusqlite::Error),
    /// A JSON serialization/deserialization error.
    Json(serde_json::Error),
    /// A filesystem error while creating directories or writing exports.
    Io(std::io::Error),
    /// A chart failed model validation.
    Validation(String),
    /// A chart with the same id already exists and `overwrite` was false.
    AlreadyExists(String),
    /// A chart identifier matched more than one stored chart.
    AmbiguousChart(String),
    /// The requested session or record was not found.
    NotFound(String),
    /// An invalid caller argument (mode, duration spec, ...).
    InvalidArgument(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sql(error) => write!(f, "sqlite error: {error}"),
            Self::Json(error) => write!(f, "json error: {error}"),
            Self::Io(error) => write!(f, "io error: {error}"),
            Self::Validation(message) => write!(f, "{message}"),
            Self::AlreadyExists(message) => write!(f, "{message}"),
            Self::AmbiguousChart(message) => write!(f, "{message}"),
            Self::NotFound(message) => write!(f, "{message}"),
            Self::InvalidArgument(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for StorageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sql(error) => Some(error),
            Self::Json(error) => Some(error),
            Self::Io(error) => Some(error),
            Self::Validation(_)
            | Self::AlreadyExists(_)
            | Self::AmbiguousChart(_)
            | Self::NotFound(_)
            | Self::InvalidArgument(_) => None,
        }
    }
}

impl From<rusqlite::Error> for StorageError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Sql(error)
    }
}

impl From<serde_json::Error> for StorageError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl From<std::io::Error> for StorageError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
