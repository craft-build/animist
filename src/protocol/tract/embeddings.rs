//! Tokenization, padding, pooling, and validation for ONNX text encoders.

use std::{fmt, num::NonZeroU32};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use snafu::{ResultExt, ensure};
use tokenizers::{EncodeOptions, Encoding, PaddingStrategy, Tokenizer, TruncationParams};
use tract::prelude::*;

use crate::{
    protocol::{EmbeddingProtocol, Result},
    provider::{EmbeddingModel, EmbeddingRequest, EmbeddingResponse, EmbeddingUsage},
};

use super::error;

/// How per-token hidden states become one vector per input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
    /// Attention-mask-weighted mean; padded positions are excluded.
    #[default]
    Mean,
    /// The first token of each row; the tokenizer must supply a class token
    /// and pad on the right.
    Cls,
}

/// Tokenized, padded batch in row-major `[batch, sequence]` layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub sequence_length: usize,
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
}

impl Batch {
    /// Rows, one per input text.
    pub fn len(&self) -> usize {
        self.input_ids
            .len()
            .checked_div(self.sequence_length)
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Encoder output with the mask that produced it, for pooling.
#[derive(Debug, Clone)]
pub struct EncoderOutput {
    pub hidden_states: tract::Tensor,
    pub attention_mask: tract::Tensor,
}

/// Tokenizes, pads, and pools the inputs of one ONNX encoder.
pub struct Embeddings {
    tokenizer: Tokenizer,
    options: EncodeOptions,
    pooling: Pooling,
    normalize: bool,
    pad_id: u32,
    pad_type_id: u8,
    max_sequence_length: NonZeroU32,
    pad_to: Option<usize>,
}

impl fmt::Debug for Embeddings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Embeddings")
            .field("vocab_size", &self.tokenizer.get_vocab_size(false))
            .field("pooling", &self.pooling)
            .field("normalize", &self.normalize)
            .field("max_sequence_length", &self.max_sequence_length)
            .field("pad_to", &self.pad_to)
            .finish_non_exhaustive()
    }
}

impl Embeddings {
    /// Keeps the tokenizer's padding ids, pads to the longest row (or exactly
    /// `pad_to` for fixed-sequence exports), and truncates to the shorter of
    /// `max_sequence_length` and `pad_to`.
    pub fn new(
        tokenizer: Tokenizer,
        pooling: Pooling,
        normalize: bool,
        max_sequence_length: NonZeroU32,
        pad_to: Option<NonZeroU32>,
    ) -> Result<Self> {
        let mut padding = tokenizer.get_padding().cloned().unwrap_or_default();
        let (pad_id, pad_type_id) = (padding.pad_id, padding.pad_type_id);
        padding.strategy = PaddingStrategy::BatchLongest;
        let max_sequence_length = pad_to.map_or(max_sequence_length, |pad_to| {
            pad_to.min(max_sequence_length)
        });
        #[expect(clippy::as_conversions, reason = "u32 lengths fit usize")]
        let max_length = max_sequence_length.get() as usize;
        // A limit the special tokens fill keeps the specials and overruns the limit.
        let special_tokens = tokenizer.get_post_processor().single().n_special();
        ensure!(
            max_length > special_tokens,
            error::SequenceLengthTooShortSnafu {
                max_length: max_sequence_length.get(),
                special_tokens,
            }
        );
        let options = EncodeOptions::default()
            .with_padding(padding)
            .with_truncation(TruncationParams::new(max_length));
        #[expect(clippy::as_conversions, reason = "u32 lengths fit usize")]
        let pad_to = pad_to.map(|pad_to| pad_to.get() as usize);
        Ok(Self {
            tokenizer,
            options,
            pooling,
            normalize,
            pad_id,
            pad_type_id,
            max_sequence_length,
            pad_to,
        })
    }
}

#[async_trait]
impl EmbeddingProtocol for Embeddings {
    type Request = Batch;
    type Response = EncoderOutput;

    fn request(
        &self,
        _model: &EmbeddingModel,
        request: &EmbeddingRequest,
    ) -> Result<Self::Request> {
        ensure!(!request.input.is_empty(), error::EmptyEmbeddingInputSnafu);
        if let Some(requested) = request.dimensions {
            error::RequestedDimensionsUnsupportedSnafu {
                requested: requested.get(),
            }
            .fail()?;
        }
        let inputs = request.input.iter().map(String::as_str).collect::<Vec<_>>();
        let encodings = self
            .tokenizer
            .encode(inputs, &self.options)
            .wait()
            .context(error::TokenizeSnafu)?;
        let widest = encodings.iter().map(Encoding::len).max().unwrap_or(0);
        // One column at least, so inputs that tokenize to nothing fail per row
        // as `EmptyRow` instead of building zero-width tensors.
        let sequence_length = self.pad_to.unwrap_or(widest).max(1);
        let mut batch = Batch {
            sequence_length,
            input_ids: Vec::with_capacity(encodings.len() * sequence_length),
            attention_mask: Vec::with_capacity(encodings.len() * sequence_length),
            token_type_ids: Vec::with_capacity(encodings.len() * sequence_length),
        };
        for encoding in &encodings {
            let ids = encoding.ids();
            let mask = encoding.attention_mask();
            let type_ids = encoding.type_ids();
            for position in 0..sequence_length {
                if let Some(id) = ids.get(position) {
                    batch.input_ids.push(i64::from(*id));
                    // An absent mask or type-id buffer means all ones or all zeros.
                    batch
                        .attention_mask
                        .push(i64::from(mask.map_or(1, |mask| mask[position])));
                    batch
                        .token_type_ids
                        .push(i64::from(type_ids.map_or(0, |types| types[position])));
                } else {
                    batch.input_ids.push(i64::from(self.pad_id));
                    batch.attention_mask.push(0);
                    batch.token_type_ids.push(i64::from(self.pad_type_id));
                }
            }
        }
        Ok(batch)
    }

    async fn assemble(
        &self,
        response: Self::Response,
        model: &EmbeddingModel,
        request: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        let hidden = if response
            .hidden_states
            .datum_type()
            .context(error::ConvertOutputSnafu)?
            == DatumType::F32
        {
            response.hidden_states
        } else {
            response
                .hidden_states
                .convert_to(DatumType::F32)
                .context(error::ConvertOutputSnafu)?
        };
        let (&batch, &sequence, &width) = match hidden.shape().context(error::ConvertOutputSnafu)? {
            [batch, sequence, width] => (batch, sequence, width),
            shape => error::OutputRankSnafu { rank: shape.len() }.fail()?,
        };
        ensure!(
            batch == request.input.len(),
            error::OutputBatchSnafu {
                expected: request.input.len(),
                actual: batch,
            }
        );
        let (_, mask_shape, _) = response
            .attention_mask
            .as_bytes()
            .context(error::ConvertOutputSnafu)?;
        ensure!(
            mask_shape == [batch, sequence],
            error::MaskShapeSnafu {
                expected: vec![batch, sequence],
                actual: mask_shape.to_vec(),
            }
        );
        if let Some(expected) = model.expected_dimensions {
            ensure!(
                u32::try_from(width) == Ok(expected.get()),
                error::EmbeddingDimensionsSnafu {
                    expected: expected.get(),
                    actual: width,
                }
            );
        }
        let hidden = hidden
            .as_slice::<f32>()
            .context(error::ConvertOutputSnafu)?;
        let mask = response
            .attention_mask
            .as_slice::<i64>()
            .context(error::ConvertOutputSnafu)?;
        let row_width = sequence * width;
        let mut embeddings = Vec::with_capacity(batch);
        let mut unmasked = 0_usize;
        for index in 0..batch {
            let states = &hidden[index * row_width..(index + 1) * row_width];
            let row_mask = &mask[index * sequence..(index + 1) * sequence];
            let row_unmasked = row_mask.iter().filter(|&&value| value != 0).count();
            ensure!(row_unmasked > 0, error::EmptyRowSnafu { index });
            unmasked += row_unmasked;
            let vector = match self.pooling {
                Pooling::Mean => masked_mean(states, row_mask, width),
                Pooling::Cls => states[..width].to_vec(),
            };
            let vector = if self.normalize { unit(vector) } else { vector };
            ensure!(
                vector.iter().all(|value| value.is_finite()),
                error::NonFiniteEmbeddingSnafu { index }
            );
            embeddings.push(vector);
        }
        #[expect(clippy::as_conversions, reason = "sequence lengths are bounded by u32")]
        let input_tokens = unmasked as u64;
        Ok(EmbeddingResponse::builder()
            .model(model.id.clone())
            .embeddings(embeddings)
            .usage(EmbeddingUsage::builder().input_tokens(input_tokens).build())
            .build())
    }
}

/// Attention-mask-weighted mean of `[sequence, width]` states, skipping
/// masked positions; callers ensure at least one position is unmasked.
fn masked_mean(states: &[f32], mask: &[i64], width: usize) -> Vec<f32> {
    let mut sums = vec![0.0_f32; width];
    let mut count = 0.0_f32;
    for (position, &active) in mask.iter().enumerate() {
        if active == 0 {
            continue;
        }
        count += 1.0;
        for (sum, &value) in sums
            .iter_mut()
            .zip(&states[position * width..(position + 1) * width])
        {
            *sum += value;
        }
    }
    sums.into_iter().map(|sum| sum / count).collect()
}

/// Scales `vector` to unit L2 norm; the zero vector stays zero.
fn unit(mut vector: Vec<f32>) -> Vec<f32> {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}
