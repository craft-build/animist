//! ONNX loading, shape inspection, and chunked runs; executes on the worker.

use std::{
    fmt,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
};

use snafu::{OptionExt, ResultExt, ensure};
use tract::prelude::*;

use super::{TractModelConfig, error};
use crate::{
    protocol::tract::embeddings::{Batch, Embeddings, EncoderOutput},
    provider::Result,
};

/// Model inputs Animist can feed, matched by ONNX name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputKind {
    InputIds,
    AttentionMask,
    TokenTypeIds,
    PositionIds,
}

/// A loaded encoder bound to one runtime.
pub(crate) struct Prepared {
    pub protocol: Arc<Embeddings>,
    pub runnable: tract::Runnable,
    pub inputs: Vec<InputKind>,
    pub output: usize,
    /// Rows per forward pass when the export fixes its batch axis.
    pub batch_limit: Option<usize>,
}

impl fmt::Debug for Prepared {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Prepared")
            .field("protocol", &self.protocol)
            .field("inputs", &self.inputs)
            .field("output", &self.output)
            .field("batch_limit", &self.batch_limit)
            .finish_non_exhaustive()
    }
}

/// Resolves `path` against `base` unless it is absolute.
fn resolve(path: &Path, base: Option<&Path>) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.map_or_else(|| path.to_path_buf(), |base| base.join(path))
    }
}

/// A concrete positive dimension, when the compiled fact fixes one.
fn fixed_dim(dim: &Dim) -> Option<i64> {
    dim.to_int64().ok().filter(|value| *value > 0)
}

/// Prefers the output named `last_hidden_state`, else the first rank-3
/// floating-point output.
fn select_output(typed: &Model, model: &str, path: &Path) -> Result<usize> {
    let load = || error::LoadModelSnafu {
        path: path.to_path_buf(),
    };
    let count = typed.output_count().context(load())?;
    let mut output = None;
    for index in 0..count {
        if typed.output_name(index).context(load())? == "last_hidden_state" {
            output = Some(index);
            break;
        }
    }
    if output.is_none() {
        for index in 0..count {
            let fact = typed.output_fact(index).context(load())?;
            if fact.rank().context(load())? == 3 && fact.datum_type().context(load())?.is_float() {
                output = Some(index);
                break;
            }
        }
    }
    Ok(output.context(error::ModelOutputSnafu { model })?)
}

/// Loads one model entry: ONNX export, tokenizer, and the runtime plan.
///
/// Shapes come from the compiled ONNX facts: a symbolic batch axis runs the
/// whole batch at once, a concrete one chunks the rows, and a concrete
/// sequence axis pads or truncates every row to exactly that length.
pub(crate) fn load(
    model: &str,
    entry: &TractModelConfig,
    models_dir: Option<&Path>,
    runtime: &Runtime,
) -> Result<Prepared> {
    let onnx_path = resolve(&entry.onnx, models_dir);
    let load = || error::LoadModelSnafu {
        path: onnx_path.clone(),
    };
    let loader = tract::onnx().context(load())?;
    let inference = loader.load(&onnx_path).context(load())?;
    let typed = inference.into_model().context(load())?;
    let mut inputs = Vec::with_capacity(typed.input_count().context(load())?);
    for index in 0..inputs.capacity() {
        let name = typed.input_name(index).context(load())?;
        let kind = match name.as_str() {
            "input_ids" => InputKind::InputIds,
            "attention_mask" => InputKind::AttentionMask,
            "token_type_ids" => InputKind::TokenTypeIds,
            "position_ids" => InputKind::PositionIds,
            other => error::ModelInputSnafu {
                model,
                input: other,
            }
            .fail()?,
        };
        inputs.push(kind);
    }
    let ids = inputs
        .iter()
        .position(|kind| matches!(kind, InputKind::InputIds))
        .context(error::ModelInputSnafu {
            model,
            input: "input_ids",
        })?;
    let fact = typed.input_fact(ids).context(load())?;
    ensure!(
        fact.rank().context(load())? == 2,
        error::ModelInputSnafu {
            model,
            input: "input_ids",
        }
    );
    let batch_limit =
        fixed_dim(&fact.dim(0).context(load())?).and_then(|value| usize::try_from(value).ok());
    let fixed_sequence = fixed_dim(&fact.dim(1).context(load())?)
        .and_then(|value| u32::try_from(value).ok())
        .and_then(NonZeroU32::new);
    let output = select_output(&typed, model, &onnx_path)?;
    let tokenizer_path = resolve(&entry.tokenizer, models_dir);
    let tokenizer =
        tokenizers::Tokenizer::from_file(&tokenizer_path).context(error::LoadTokenizerSnafu {
            path: tokenizer_path,
        })?;
    let max_sequence_length = fixed_sequence.map_or(entry.max_sequence_length, |fixed| {
        fixed.min(entry.max_sequence_length)
    });
    let protocol = Arc::new(Embeddings::new(
        tokenizer,
        entry.pooling,
        entry.normalize,
        max_sequence_length,
        fixed_sequence,
    )?);
    let runnable = runtime
        .prepare(typed)
        .context(error::PrepareSnafu { model })?;
    Ok(Prepared {
        protocol,
        runnable,
        inputs,
        output,
        batch_limit,
    })
}

/// Runs the batch through the plan in chunks of `batch_limit` rows.
pub(crate) fn run(prepared: &Prepared, model: &str, batch: &Batch) -> Result<EncoderOutput> {
    let rows = batch.len();
    let limit = prepared.batch_limit.map_or(rows, |limit| limit.min(rows));
    let run = || error::RunSnafu {
        model: model.to_owned(),
    };
    let mut outputs: Vec<Tensor> = Vec::new();
    let mut start = 0;
    while start < rows {
        let end = (start + limit).min(rows);
        let inputs = prepared
            .inputs
            .iter()
            .map(|kind| input_tensor(*kind, batch, start, end))
            .collect::<anyhow::Result<Vec<_>>>()
            .context(run())?;
        let hidden = prepared
            .runnable
            .run(inputs)
            .context(run())?
            .into_iter()
            .nth(prepared.output)
            .context(error::ModelOutputSnafu { model })?;
        let hidden = if hidden.datum_type().context(run())? == DatumType::F32 {
            hidden
        } else {
            hidden.convert_to(DatumType::F32).context(run())?
        };
        outputs.push(hidden);
        start = end;
    }
    let hidden_states = match outputs.len() {
        1 => outputs.swap_remove(0),
        _ => concatenate(outputs).context(run())?,
    };
    let attention_mask =
        Tensor::from_slice(&[rows, batch.sequence_length], &batch.attention_mask).context(run())?;
    Ok(EncoderOutput {
        hidden_states,
        attention_mask,
    })
}

/// One chunk of one model input, shaped `[rows, sequence]`.
fn input_tensor(
    kind: InputKind,
    batch: &Batch,
    start: usize,
    end: usize,
) -> anyhow::Result<Tensor> {
    let sequence = batch.sequence_length;
    let shape = [end - start, sequence];
    let rows = start * sequence..end * sequence;
    match kind {
        InputKind::InputIds => Tensor::from_slice(&shape, &batch.input_ids[rows]),
        InputKind::AttentionMask => Tensor::from_slice(&shape, &batch.attention_mask[rows]),
        InputKind::TokenTypeIds => Tensor::from_slice(&shape, &batch.token_type_ids[rows]),
        InputKind::PositionIds => {
            let positions = (start..end)
                .flat_map(|_| 0..sequence)
                .map(|position| i64::try_from(position).map_err(anyhow::Error::from))
                .collect::<anyhow::Result<Vec<_>>>()?;
            Tensor::from_slice(&shape, &positions)
        }
    }
}

/// Concatenates chunk outputs `[rows, sequence, width]` along the batch axis.
fn concatenate(chunks: Vec<Tensor>) -> anyhow::Result<Tensor> {
    let mut bytes = Vec::new();
    let mut rows = 0;
    let mut tail: Option<Vec<usize>> = None;
    for chunk in chunks {
        let (datum_type, chunk_shape, data) = chunk.as_bytes()?;
        anyhow::ensure!(
            datum_type == DatumType::F32 && chunk_shape.len() == 3,
            "expected an f32 rank-3 chunk, got {datum_type:?} with shape {chunk_shape:?}"
        );
        if let Some(tail) = &tail {
            anyhow::ensure!(
                chunk_shape[1..] == tail[..],
                "chunk shape {chunk_shape:?} differs from earlier chunks"
            );
        }
        tail.get_or_insert_with(|| chunk_shape[1..].to_vec());
        rows += chunk_shape[0];
        bytes.extend_from_slice(data);
    }
    let [sequence, width] = match tail.as_deref() {
        Some([sequence, width]) => [*sequence, *width],
        _ => anyhow::bail!("expected at least one rank-3 chunk"),
    };
    Tensor::from_bytes(DatumType::F32, &[rows, sequence, width], &bytes)
}
