//! tract ONNX text encoding: tokenization, pooling, and validation.

pub mod embeddings;
mod error;

pub use embeddings::{Batch, Embeddings, EncoderOutput, Pooling};
pub use error::{EngineError, TokenizerError, TractProtocolError};
