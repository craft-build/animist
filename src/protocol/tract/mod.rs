//! tract ONNX and NNEF inference: text encoding for embeddings, and prompt
//! compilation and readout for System One decisions.

pub mod embeddings;
mod error;
pub mod system_one;

pub use embeddings::{Batch, Embeddings, EncoderOutput, Pooling};
pub use error::{EngineError, TokenizerError, TractProtocolError};
pub use system_one::{
    ChatTemplate, CompiledPrompt, CompiledPrompts, D3Readout, ForwardOutputs, InstructionStyle,
    LayaReadout, Markers, OpenJevReadout, Readout, SystemOne,
};
/// Re-exported because public signatures accept these types.
pub use {tokenizers, tract};
