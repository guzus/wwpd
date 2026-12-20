//! Top-level application error type and exit-code mapping.

use thiserror::Error;

use crate::client::ClientError;
use crate::config::ConfigError;
use crate::persona::PersonaError;
use crate::transcript::TranscriptError;

/// Errors surfaced by the `wwpd` binary.
#[derive(Debug, Error)]
pub enum AppError {
    #[error(transparent)]
    Config(#[from] ConfigError),

    #[error(transparent)]
    Transcript(#[from] TranscriptError),

    #[error(transparent)]
    Persona(#[from] PersonaError),

    #[error(transparent)]
    Client(#[from] ClientError),

    #[error("{0}")]
    Usage(String),

    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },

    #[error("{0}")]
    Predict(String),

    #[error("`wwpd {command}` is not available in this Stage 1 build; it is planned for {stage}.")]
    NotImplemented {
        command: &'static str,
        stage: &'static str,
    },
}

impl AppError {
    /// Attach human-readable context to an I/O error.
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    /// Stable process exit code for this error class.
    ///
    /// Usage, configuration, input, and not-implemented errors exit with 2;
    /// network, I/O, and model-output errors exit with 1.
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Client(_) | Self::Io { .. } | Self::Predict(_) => 1,
            Self::Config(_) | Self::Transcript(_) | Self::Persona(_) | Self::Usage(_) => 2,
            Self::NotImplemented { .. } => 2,
        }
    }
}
