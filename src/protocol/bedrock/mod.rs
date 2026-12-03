//! Bedrock Converse and embedding translation plus bounded AWS `EventStream` assembly.

pub mod converse;
pub mod embeddings;
mod error;
mod eventstream;
mod types;

pub use embeddings::CohereInputType;
pub use error::{BedrockProtocolError, EventStreamError};
