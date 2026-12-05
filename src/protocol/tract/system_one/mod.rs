//! In-process System One decisions: prompt compilation and readout per
//! model family, over artifacts the tract runtime executes.

mod answer;
mod d3;
mod laya;
mod openjev;
pub mod readout;
mod text;

use std::{collections::BTreeMap, fmt};

use async_trait::async_trait;
use snafu::{OptionExt, ResultExt, ensure};
use tokenizers::Tokenizer;
use tract::prelude::*;

use crate::protocol::{
    DeciderProtocol, Result,
    system_one::{self, Question, error as system_one_error},
};
use crate::provider::{
    DeciderModel, DecisionAnswer, DecisionRequest, DecisionResponse, DecisionUsage,
};

use super::error;

pub use readout::{
    ChatTemplate, D3Readout, InstructionStyle, LayaReadout, Markers, OpenJevReadout, Readout,
};

/// Questions of one request, translated by the shared System One validation.
pub(super) type Questions<'a> = BTreeMap<&'a str, Question<'a>>;

/// One forward-pass row: the tokens of one question's prompt and, for the
/// marker family, the per-option positions the graph reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledPrompt {
    /// Request question this row answers.
    pub question: String,
    /// Options or levels read from the row.
    pub candidates: usize,
    /// Prompt token ids, unpadded.
    pub input_ids: Vec<i64>,
    /// One per token; padding is added at run time.
    pub attention_mask: Vec<i64>,
    /// Position of each option's `[MASK]`; empty outside the marker family.
    pub marker_pos: Vec<i64>,
    /// Which `marker_pos` entries hold a real option.
    pub marker_mask: Vec<bool>,
    /// Marker-family question type: 0 choice, 1 score, 2 noul.
    pub qtype: i64,
}

impl CompiledPrompt {
    /// Tokens the model reads; padding is added at run time.
    pub fn len(&self) -> usize {
        self.input_ids.len()
    }

    /// Whether the prompt tokenized to nothing.
    pub fn is_empty(&self) -> bool {
        self.input_ids.is_empty()
    }
}

/// The rows of one request, in question order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledPrompts {
    /// Model entry the rows were compiled for.
    pub model: String,
    /// One per question.
    pub prompts: Vec<CompiledPrompt>,
}

/// Graph outputs of one request.
#[derive(Debug, Clone)]
pub struct ForwardOutputs {
    /// The rows the outputs answer, before padding.
    pub prompts: CompiledPrompts,
    /// The `logits` output of each forward pass, rows in prompt order.
    pub passes: Vec<tract::Tensor>,
}

impl ForwardOutputs {
    /// The scores of each prompt: the last row of every `[rows, sequence,
    /// scores]` pass, or every row of a `[rows, scores]` pass.
    fn score_rows(&self, sequence_axis: bool) -> Result<Vec<&[f32]>> {
        let expected = if sequence_axis {
            "[rows, scores] or [rows, sequence, scores]"
        } else {
            "[rows, options]"
        };
        let mut rows = Vec::with_capacity(self.prompts.prompts.len());
        for pass in &self.passes {
            let shape = pass.shape().context(error::ConvertOutputSnafu)?;
            let (stride, keep) = match shape {
                [_, scores] => (*scores, *scores),
                [_, sequence, scores] if sequence_axis => (sequence * scores, *scores),
                _ => error::OutputShapeSnafu {
                    role: "logits",
                    expected,
                    actual: shape.to_vec(),
                }
                .fail()?,
            };
            let data = pass.as_slice::<f32>().context(error::ConvertOutputSnafu)?;
            rows.extend(
                data.chunks_exact(stride)
                    .map(|chunk| &chunk[stride - keep..]),
            );
        }
        ensure!(
            rows.len() == self.prompts.prompts.len(),
            error::OutputRowsSnafu {
                expected: self.prompts.prompts.len(),
                actual: rows.len(),
            }
        );
        Ok(rows)
    }
}

/// Prompt compilation and readout for one decision artifact.
pub struct SystemOne {
    tokenizer: Tokenizer,
    family: Family,
}

#[derive(Debug)]
enum Family {
    OpenJev(openjev::OpenJev),
    D3(d3::D3),
    Laya(laya::Laya),
}

impl fmt::Debug for SystemOne {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SystemOne")
            .field("family", &self.family)
            .finish_non_exhaustive()
    }
}

impl SystemOne {
    /// Resolves label tokens with `tokenizer`, validates the sidecar, and
    /// turns padding and truncation off so prompts compile exactly.
    pub fn new(tokenizer: Tokenizer, readout: Readout) -> Result<Self> {
        let mut tokenizer = tokenizer;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .context(error::ConfigureTokenizerSnafu)?;
        let family = match readout {
            Readout::OpenJev(readout) => {
                Family::OpenJev(openjev::OpenJev::new(&tokenizer, readout)?)
            }
            Readout::D3(readout) => Family::D3(d3::D3::new(&tokenizer, readout)?),
            Readout::Laya(readout) => Family::Laya(laya::Laya::new(&tokenizer, readout)?),
        };
        Ok(Self { tokenizer, family })
    }

    /// The sidecar family this adapter reads: `openjev`, `d3`, or `laya`.
    #[must_use]
    pub fn family(&self) -> &'static str {
        match self.family {
            Family::OpenJev(_) => "openjev",
            Family::D3(_) => "d3",
            Family::Laya(_) => "laya",
        }
    }

    /// Padding token for rows shorter than their batch.
    pub(crate) fn pad_token(&self) -> i64 {
        match &self.family {
            Family::OpenJev(family) => family.pad_token(),
            Family::D3(family) => family.pad_token(),
            Family::Laya(family) => family.pad_token(),
        }
    }

    /// Lowers the prompt-token limit to a fixed graph sequence axis, which
    /// cannot read longer rows.
    pub(crate) fn cap_prompt_tokens(&mut self, max: usize) {
        match &mut self.family {
            Family::OpenJev(family) => family.cap_prompt_tokens(max),
            Family::D3(family) => family.cap_prompt_tokens(max),
            Family::Laya(family) => family.cap_prompt_tokens(max),
        }
    }
}

#[async_trait]
impl DeciderProtocol for SystemOne {
    type Request = CompiledPrompts;
    type Response = ForwardOutputs;

    fn request(&self, model: &DeciderModel, request: &DecisionRequest) -> Result<Self::Request> {
        ensure!(request.files.is_empty(), error::FilesUnsupportedSnafu);
        let questions = system_one::translate(request)?;
        let prompts = match &self.family {
            Family::OpenJev(family) => family.compile(&self.tokenizer, &request.state, &questions),
            Family::D3(family) => family.compile(&self.tokenizer, &request.state, &questions),
            Family::Laya(family) => family.compile(&self.tokenizer, &request.state, &questions),
        }?;
        Ok(CompiledPrompts {
            model: model.id.clone(),
            prompts,
        })
    }

    async fn assemble(
        &self,
        response: Self::Response,
        request: &DecisionRequest,
    ) -> Result<DecisionResponse> {
        let questions = system_one::translate(request)?;
        ensure!(
            response.prompts.prompts.len() == questions.len(),
            error::OutputRowsSnafu {
                expected: questions.len(),
                actual: response.prompts.prompts.len(),
            }
        );
        let answers = match &self.family {
            Family::OpenJev(family) => family.readout(&response, &questions),
            Family::D3(family) => family.readout(&response, &questions),
            Family::Laya(family) => family.readout(&response, &questions),
        }?;
        for (id, question) in &request.questions {
            answers
                .get(id)
                .context(system_one_error::MissingAnswerSnafu { question: id })?
                .validate(id, question)?;
        }
        let input_tokens: u64 = response
            .prompts
            .prompts
            .iter()
            .map(|prompt| u64::try_from(prompt.len()).unwrap_or(u64::MAX))
            .sum();
        Ok(DecisionResponse::builder()
            .model(response.prompts.model)
            .answers(
                answers
                    .into_iter()
                    .map(|(id, answer)| (id, DecisionAnswer::from(answer)))
                    .collect::<BTreeMap<_, _>>(),
            )
            .usage(
                DecisionUsage::builder()
                    .input_tokens(input_tokens)
                    .output_tokens(0_u64)
                    .build(),
            )
            .build())
    }
}

/// The single token `tokenizer` gives `label`, or `LabelToken`.
pub(super) fn single_token(tokenizer: &Tokenizer, label: &str) -> Result<u32> {
    let ids = tokenizer
        .encode(label, false)
        .context(error::TokenizeSnafu)?
        .get_ids()
        .to_vec();
    match ids.as_slice() {
        [id] => Ok(*id),
        _ => Err(error::LabelTokenSnafu {
            label: label.to_owned(),
        }
        .build()
        .into()),
    }
}

/// Widens a token id for indexing; ids are vocabulary offsets.
pub(super) fn to_usize(id: u32) -> usize {
    usize::try_from(id).unwrap_or(usize::MAX)
}

/// Token ids of `text` with no special tokens added.
pub(super) fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i64>> {
    Ok(encode_ids(tokenizer, text)?
        .into_iter()
        .map(i64::from)
        .collect())
}

/// Token ids of `text` with no special tokens added, as the tokenizer reports them.
pub(super) fn encode_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let encoding = tokenizer
        .encode(text, false)
        .context(error::TokenizeSnafu)?;
    Ok(encoding.get_ids().to_vec())
}
