//! tract model loading, runtime, and worker failures.

use std::path::PathBuf;

use snafu::Snafu;

use crate::protocol::tract::{EngineError, TokenizerError};

/// In-process ONNX inference failures behind `provider::tract::Tract`.
#[derive(Debug, Snafu)]
#[snafu(visibility(pub(crate)))]
pub enum TractError {
    #[snafu(display("Failed to load ONNX model {path:?}: {source}"))]
    LoadModel {
        #[snafu(source(from(anyhow::Error, EngineError::new)))]
        source: EngineError,
        path: PathBuf,
    },
    #[snafu(display("Failed to load tokenizer {path:?}: {source}"))]
    LoadTokenizer {
        #[snafu(source(from(tokenizers::Error, TokenizerError::new)))]
        source: TokenizerError,
        path: PathBuf,
    },
    #[snafu(display("Model {model} has no tract model entry"))]
    UnknownModel {
        model: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Model {model} declares input {input}, which Animist does not feed"))]
    ModelInput {
        model: String,
        input: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Model {model} does not declare the {input} input its readout needs"))]
    DecisionInput {
        model: String,
        input: &'static str,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Model {model} has a graph shape Animist cannot feed or read"))]
    DecisionShape {
        model: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Model {model} has no floating-point logits output of rank 2 or 3"))]
    DecisionOutput {
        model: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Artifact {artifact:?} has neither model.onnx nor model.nnef.tgz"))]
    MissingGraph {
        artifact: PathBuf,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Failed to read readout metadata {path:?}: {source}"))]
    LoadReadout {
        source: std::io::Error,
        path: PathBuf,
    },
    #[snafu(display("Failed to load artifact {path:?}: {source}"))]
    LoadArtifact {
        #[snafu(source(from(anyhow::Error, EngineError::new)))]
        source: EngineError,
        path: PathBuf,
    },
    #[snafu(display("Model {model} has no rank-3 floating-point output"))]
    ModelOutput {
        model: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Runtime {name} is unavailable: {source}"))]
    Runtime {
        #[snafu(source(from(anyhow::Error, EngineError::new)))]
        source: EngineError,
        name: &'static str,
    },
    #[snafu(display("Failed to prepare model {model}: {source}"))]
    Prepare {
        #[snafu(source(from(anyhow::Error, EngineError::new)))]
        source: EngineError,
        model: String,
    },
    #[snafu(display("Failed to run model {model}: {source}"))]
    Run {
        #[snafu(source(from(anyhow::Error, EngineError::new)))]
        source: EngineError,
        model: String,
    },
    #[snafu(display("The tract worker thread stopped"))]
    WorkerStopped { backtrace: snafu::Backtrace },
    #[snafu(display("Failed to spawn the tract worker thread"))]
    SpawnWorker { source: std::io::Error },
}
