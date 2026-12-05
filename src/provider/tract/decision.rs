//! Decision artifact loading, graph validation, and forward passes; executes
//! on the worker.

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use snafu::{OptionExt, ResultExt, ensure};
use tract::prelude::*;

use super::{TractDecisionModelConfig, error};
use crate::{
    protocol::tract::{CompiledPrompt, CompiledPrompts, ForwardOutputs, Readout, SystemOne},
    provider::Result,
};

/// Model inputs a decision graph may declare, matched by ONNX name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Input {
    Ids,
    AttentionMask,
    MarkerPos,
    MarkerMask,
    Qtype,
}

/// A loaded decision artifact bound to one runtime.
pub(crate) struct PreparedDecision {
    pub protocol: Arc<SystemOne>,
    pub runnable: tract::Runnable,
    inputs: Vec<(Input, DatumType)>,
    output: usize,
    /// Rows per forward pass when the export fixes its batch axis; one when
    /// there is no attention mask to pad against.
    batch_limit: Option<usize>,
    /// Sequence length every row is padded to when the export fixes it.
    fixed_sequence: Option<usize>,
    /// Marker columns every row carries when the export fixes them.
    fixed_options: Option<usize>,
    /// Right-padded encoder rows (the marker family); otherwise left-padded
    /// causal rows whose last column is the readout position.
    pads_right: bool,
    pad: i64,
}

impl fmt::Debug for PreparedDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedDecision")
            .field("protocol", &self.protocol)
            .field("inputs", &self.inputs)
            .field("output", &self.output)
            .field("batch_limit", &self.batch_limit)
            .field("fixed_sequence", &self.fixed_sequence)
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
fn fixed_dim(dim: &Dim) -> Option<usize> {
    dim.to_int64()
        .ok()
        .filter(|value| *value > 0)
        .and_then(|value| usize::try_from(value).ok())
}

/// Loads one decision entry: sidecar, tokenizer, graph, and the runtime plan.
/// The sidecar and its label tokens are validated before any graph loads.
/// Graph roles come from the compiled facts: a symbolic batch axis runs rows
/// together, a concrete one chunks them, and a concrete sequence axis pads
/// every row to exactly that length.
pub(crate) fn load(
    model: &str,
    entry: &TractDecisionModelConfig,
    models_dir: Option<&Path>,
    runtime: &Runtime,
) -> Result<PreparedDecision> {
    let artifact = resolve(&entry.artifact, models_dir);
    let readout_path = artifact.join("readout.json");
    let json = std::fs::read(&readout_path).context(error::LoadReadoutSnafu {
        path: &readout_path,
    })?;
    let readout = Readout::from_json(&json)?;
    let markers = readout.pads_right();
    let tokenizer_path = resolve(&entry.tokenizer, models_dir);
    let tokenizer =
        tokenizers::Tokenizer::from_file(&tokenizer_path).context(error::LoadTokenizerSnafu {
            path: &tokenizer_path,
        })?;
    let mut protocol = SystemOne::new(tokenizer, readout)?;
    let pad = protocol.pad_token();
    let graph_path = graph_file(&artifact)?;
    let typed = load_graph(&graph_path).context(error::LoadArtifactSnafu { path: &graph_path })?;
    let load = || error::LoadArtifactSnafu {
        path: graph_path.clone(),
    };
    let mut inputs = Vec::with_capacity(typed.input_count().context(load())?);
    for index in 0..inputs.capacity() {
        let name = typed.input_name(index).context(load())?;
        let fact = typed.input_fact(index).context(load())?;
        let kind = match name.as_str() {
            "input_ids" => Input::Ids,
            "attention_mask" => Input::AttentionMask,
            "marker_pos" => Input::MarkerPos,
            "marker_mask" => Input::MarkerMask,
            "qtype" => Input::Qtype,
            other => {
                return Err(error::ModelInputSnafu {
                    model,
                    input: other,
                }
                .build()
                .into());
            }
        };
        let datum = fact.datum_type().context(load())?;
        let rank = if kind == Input::Qtype { 1 } else { 2 };
        let accepted = is_integer(datum) || (kind == Input::MarkerMask && datum == DatumType::Bool);
        ensure!(
            fact.rank().context(load())? == rank && accepted,
            error::DecisionShapeSnafu { model }
        );
        inputs.push((kind, datum));
    }
    let has = |kind| inputs.iter().any(|(input, _)| *input == kind);
    ensure!(
        has(Input::Ids),
        error::DecisionInputSnafu {
            model,
            input: "input_ids",
        }
    );
    if markers {
        ensure!(
            has(Input::MarkerPos) && has(Input::MarkerMask) && has(Input::Qtype),
            error::DecisionInputSnafu {
                model,
                input: "marker_pos, marker_mask, and qtype",
            }
        );
    } else {
        ensure!(
            !has(Input::MarkerPos) && !has(Input::MarkerMask) && !has(Input::Qtype),
            error::ModelInputSnafu {
                model,
                input: "marker_pos, marker_mask, or qtype",
            }
        );
    }
    let ids = typed
        .input_fact(position(&inputs, Input::Ids))
        .context(load())?;
    let batch_limit = fixed_dim(&ids.dim(0).context(load())?);
    let fixed_sequence = fixed_dim(&ids.dim(1).context(load())?);
    ensure!(
        fixed_sequence.is_none_or(|_| has(Input::AttentionMask)),
        error::DecisionShapeSnafu { model }
    );
    let fixed_options = has(Input::MarkerPos)
        .then(|| {
            typed
                .input_fact(position(&inputs, Input::MarkerPos))
                .context(load())?
                .dim(1)
                .context(load())
        })
        .transpose()?
        .as_ref()
        .and_then(fixed_dim);
    let output = select_output(&typed, model, markers, &graph_path)?;
    if let Some(fixed) = fixed_sequence {
        protocol.cap_prompt_tokens(fixed);
    }
    let batch_limit = if has(Input::AttentionMask) {
        batch_limit
    } else {
        Some(1)
    };
    let runnable = runtime
        .prepare(typed)
        .context(error::PrepareSnafu { model })?;
    Ok(PreparedDecision {
        protocol: Arc::new(protocol),
        runnable,
        inputs,
        output,
        batch_limit,
        fixed_sequence,
        fixed_options,
        pads_right: markers,
        pad,
    })
}

fn position(inputs: &[(Input, DatumType)], input: Input) -> usize {
    inputs
        .iter()
        .position(|(kind, _)| *kind == input)
        .unwrap_or(0)
}

fn is_integer(datum: DatumType) -> bool {
    matches!(
        datum,
        DatumType::I64 | DatumType::I32 | DatumType::U32 | DatumType::U8
    )
}

/// Prefers the output named `logits`, else the only output; its rank must
/// fit the family: `[rows, options]` for marker readouts, `[rows, scores]`
/// or `[rows, sequence, scores]` for letter readouts.
fn select_output(typed: &Model, model: &str, markers: bool, path: &Path) -> Result<usize> {
    let load = || error::LoadArtifactSnafu {
        path: path.to_path_buf(),
    };
    let invalid = || error::DecisionOutputSnafu { model };
    let count = typed.output_count().context(load())?;
    let output = (0..count)
        .find(|index| typed.output_name(*index).is_ok_and(|name| name == "logits"))
        .or_else(|| (count == 1).then_some(0));
    let index = output.context(invalid())?;
    let fact = typed.output_fact(index).context(load())?;
    let rank = fact.rank().context(load())?;
    ensure!(
        if markers {
            rank == 2
        } else {
            matches!(rank, 2 | 3)
        },
        invalid()
    );
    ensure!(fact.datum_type().context(load())?.is_float(), invalid());
    Ok(index)
}

/// The artifact's single graph: `model.onnx`, else `model.nnef.tgz`.
fn graph_file(artifact: &Path) -> Result<PathBuf> {
    let onnx = artifact.join("model.onnx");
    if onnx.is_file() {
        return Ok(onnx);
    }
    let nnef = artifact.join("model.nnef.tgz");
    if nnef.is_file() {
        return Ok(nnef);
    }
    Err(error::MissingGraphSnafu {
        artifact: artifact.to_path_buf(),
    }
    .build()
    .into())
}

fn load_graph(path: &Path) -> anyhow::Result<Model> {
    if path.extension().is_some_and(|extension| extension == "tgz") {
        Ok(tract::nnef()?.load(path)?)
    } else {
        Ok(tract::onnx()?.load(path)?.into_model()?)
    }
}

/// Runs every prompt through the plan in passes of `batch_limit` rows.
pub(crate) fn run(
    prepared: &PreparedDecision,
    model: &str,
    prompts: CompiledPrompts,
) -> Result<ForwardOutputs> {
    let rows = prompts.prompts.len();
    let limit = prepared
        .batch_limit
        .map_or(rows, |limit| limit.min(rows))
        .max(1);
    // Each pass pads to its own widest row; a one-row pass pads nothing.
    let widest = |slice: &[CompiledPrompt], width: fn(&CompiledPrompt) -> &Vec<i64>| {
        slice
            .iter()
            .map(|prompt| width(prompt).len())
            .max()
            .unwrap_or(0)
    };
    let run = || error::RunSnafu {
        model: model.to_owned(),
    };
    let mut passes = Vec::new();
    let mut start = 0;
    while start < rows {
        let end = (start + limit).min(rows);
        let slice = &prompts.prompts[start..end];
        let sequence = prepared
            .fixed_sequence
            .unwrap_or_else(|| widest(slice, |prompt| &prompt.input_ids));
        let options = prepared
            .fixed_options
            .unwrap_or_else(|| widest(slice, |prompt| &prompt.marker_pos).max(2));
        let tensors = prepared
            .inputs
            .iter()
            .map(|(input, datum)| {
                input_tensor(*input, *datum, slice, sequence, options, prepared, model)
            })
            .collect::<Result<Vec<_>>>()?;
        let output = prepared
            .runnable
            .run(tensors)
            .context(run())?
            .into_iter()
            .nth(prepared.output)
            .context(error::DecisionOutputSnafu { model })?;
        let output = if output.datum_type().context(run())? == DatumType::F32 {
            output
        } else {
            output.convert_to(DatumType::F32).context(run())?
        };
        ensure!(
            output.shape().context(run())?.first() == Some(&(end - start)),
            error::DecisionOutputSnafu { model }
        );
        passes.push(output);
        start = end;
    }
    Ok(ForwardOutputs { prompts, passes })
}

/// One chunk of one model input, padded to the pass's width: left for causal
/// rows so the last column is the readout position, right for encoder rows.
fn input_tensor(
    input: Input,
    datum: DatumType,
    prompts: &[CompiledPrompt],
    sequence: usize,
    options: usize,
    prepared: &PreparedDecision,
    model: &str,
) -> Result<Tensor> {
    let rows = prompts.len();
    let unpadded = |prompt: &CompiledPrompt| match input {
        Input::Ids => prompt.input_ids.clone(),
        Input::AttentionMask => prompt.attention_mask.clone(),
        Input::MarkerPos => prompt.marker_pos.clone(),
        Input::MarkerMask => prompt
            .marker_mask
            .iter()
            .map(|flag| i64::from(*flag))
            .collect(),
        Input::Qtype => vec![prompt.qtype],
    };
    let (width, pad, right) = match input {
        Input::Ids => (sequence, prepared.pad, prepared.pads_right),
        Input::AttentionMask => (sequence, 0, prepared.pads_right),
        Input::MarkerPos | Input::MarkerMask => (options, 0, true),
        Input::Qtype => (1, 0, true),
    };
    let values = prompts
        .iter()
        .map(|prompt| padded(&unpadded(prompt), width, pad, right, model))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let shape = match input {
        Input::Qtype => vec![rows],
        _ => vec![rows, width],
    };
    Ok(narrow(datum, &shape, values).context(error::RunSnafu {
        model: model.to_owned(),
    })?)
}

/// A tensor of `values` in the input's integer width.
fn narrow(datum: DatumType, shape: &[usize], values: Vec<i64>) -> anyhow::Result<Tensor> {
    macro_rules! narrow {
        ($ty:ty) => {{
            let values = values
                .into_iter()
                .map(|value| <$ty>::try_from(value).map_err(anyhow::Error::from))
                .collect::<anyhow::Result<Vec<_>>>()?;
            Tensor::from_slice(shape, &values)
        }};
    }
    match datum {
        DatumType::I64 => Tensor::from_slice(shape, &values),
        DatumType::I32 => narrow!(i32),
        DatumType::U32 => narrow!(u32),
        DatumType::U8 => narrow!(u8),
        DatumType::Bool => Tensor::from_slice(
            shape,
            &values
                .into_iter()
                .map(|value| value != 0)
                .collect::<Vec<_>>(),
        ),
        other => anyhow::bail!("unsupported input datum type {other:?}"),
    }
}

/// `values` widened to `width` with `pad`, on the left or the right.
fn padded(values: &[i64], width: usize, pad: i64, right: bool, model: &str) -> Result<Vec<i64>> {
    ensure!(values.len() <= width, error::DecisionShapeSnafu { model });
    let padding = std::iter::repeat_n(pad, width - values.len());
    Ok(if right {
        values.iter().copied().chain(padding).collect()
    } else {
        padding.chain(values.iter().copied()).collect()
    })
}
