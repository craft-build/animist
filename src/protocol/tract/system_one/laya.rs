//! laya marker readout (`laya.common`): one row per question,
//! `[CLS] {type} question: {instructions} [SEP] [MASK] opt0 … [SEP] {state} [SEP]`;
//! the graph scores each `[MASK]` position.

use std::collections::BTreeMap;

use serde_json::Value;
use snafu::{OptionExt, ensure};
use tokenizers::Tokenizer;

use crate::protocol::{
    Result,
    system_one::{Answer, Question},
};

use super::{
    CompiledPrompt, ForwardOutputs, Questions, answer, encode, error, readout::LayaReadout, text,
};

pub(super) const FORMAT_ID: &str = "laya-marker-readout-v1";
const FAMILY: &str = "laya";
const OPTION_CAP: usize = 48;
const OPTION_BUDGET_FLOOR: usize = 16;
const INSTRUCTION_FLOOR: usize = 8;
const MIN_OPTION_TOKENS: usize = 4;
const TYPE_NAMES: [&str; 3] = ["choice", "score", "noul"];
const NOUL_LABELS: [&str; 2] = ["false", "true"];
const NOUL_DEFAULTS: [&str; 2] = [
    "no, the statement does not hold",
    "yes, the statement holds",
];
const TEMPERATURE_RANGE: (f64, f64) = (0.5, 5.0);

#[derive(Debug)]
pub(super) struct Laya {
    readout: LayaReadout,
    temperatures: [f64; 3],
    bucket_temperatures: BTreeMap<String, f64>,
    cls: i64,
    sep: i64,
    mask: i64,
    pad: i64,
    mask_text: String,
}

impl Laya {
    pub(super) fn new(tokenizer: &Tokenizer, readout: LayaReadout) -> Result<Self> {
        ensure!(
            readout.format_id == FORMAT_ID,
            error::UnsupportedFormatSnafu {
                family: FAMILY,
                format_id: readout.format_id,
            }
        );
        ensure!(
            readout.max_len > 0
                && readout.head_max_len > 0
                && readout.head_max_len < readout.max_len,
            error::InvalidReadoutSnafu {
                field: "max_len or head_max_len",
            }
        );
        ensure!(
            readout
                .temperature
                .iter()
                .all(|temperature| temperature.is_finite()),
            error::InvalidReadoutSnafu {
                field: "temperature"
            }
        );
        ensure!(
            readout
                .temperature_by_options
                .values()
                .all(|temperature| temperature.is_finite()),
            error::InvalidReadoutSnafu {
                field: "temperature_by_options",
            }
        );
        let marker = |label: &String| {
            tokenizer
                .token_to_id(label)
                .context(error::LabelTokenSnafu {
                    label: label.clone(),
                })
        };
        let markers = &readout.markers;
        Ok(Self {
            temperatures: readout
                .temperature
                .map(|temperature| temperature.clamp(TEMPERATURE_RANGE.0, TEMPERATURE_RANGE.1)),
            bucket_temperatures: readout
                .temperature_by_options
                .iter()
                .map(|(bucket, temperature)| {
                    (
                        bucket.clone(),
                        temperature.clamp(TEMPERATURE_RANGE.0, TEMPERATURE_RANGE.1),
                    )
                })
                .collect(),
            cls: i64::from(marker(&markers.cls)?),
            sep: i64::from(marker(&markers.sep)?),
            mask: i64::from(marker(&markers.mask)?),
            pad: i64::from(marker(&markers.pad)?),
            mask_text: markers.mask.clone(),
            readout,
        })
    }

    pub(super) fn pad_token(&self) -> i64 {
        self.pad
    }

    pub(super) fn cap_prompt_tokens(&mut self, max: usize) {
        self.readout.max_len = self.readout.max_len.min(max);
    }

    pub(super) fn compile(
        &self,
        tokenizer: &Tokenizer,
        state: &Value,
        questions: &Questions<'_>,
    ) -> Result<Vec<CompiledPrompt>> {
        ensure!(!state.is_null(), error::StateRequiredSnafu);
        // Conversation turn lists keep their end; everything else keeps its start.
        let truncate_left = state.is_array();
        let state = match state {
            Value::String(text) => text.clone(),
            other => text::json_dumps(other),
        };
        let state_ids = encode(tokenizer, &state.replace(&self.mask_text, " "))?;
        questions
            .iter()
            .map(|(id, question)| {
                let (qtype, instructions, options) = Self::question(id, question)?;
                let type_name = TYPE_NAMES[qtype];
                let (mut ids, markers) =
                    self.build_head(tokenizer, type_name, &instructions, &options)?;
                let room = self.readout.max_len.saturating_sub(ids.len() + 1);
                let kept = if truncate_left {
                    &state_ids[state_ids.len().saturating_sub(room)..]
                } else {
                    &state_ids[..room.min(state_ids.len())]
                };
                ids.extend_from_slice(kept);
                ids.push(self.sep);
                ids.truncate(self.readout.max_len);
                let markers = markers
                    .into_iter()
                    .filter(|marker| {
                        usize::try_from(*marker).is_ok_and(|marker| marker < self.readout.max_len)
                    })
                    .collect::<Vec<_>>();
                ensure!(
                    markers.len() == options.len(),
                    error::TooManyOptionsSnafu {
                        question: *id,
                        count: options.len(),
                        max: markers.len(),
                    }
                );
                let attention_mask = vec![1; ids.len()];
                let marker_mask = vec![true; markers.len()];
                Ok(CompiledPrompt {
                    question: (*id).to_owned(),
                    candidates: markers.len(),
                    input_ids: ids,
                    attention_mask,
                    marker_pos: markers,
                    marker_mask,
                    qtype: to_i64(qtype),
                })
            })
            .collect()
    }

    pub(super) fn readout(
        &self,
        response: &ForwardOutputs,
        questions: &Questions<'_>,
    ) -> Result<BTreeMap<String, Answer>> {
        let rows = response.score_rows(false)?;
        response
            .prompts
            .prompts
            .iter()
            .zip(questions.iter())
            .zip(rows)
            .map(|((prompt, (id, question)), row)| {
                ensure!(
                    row.len() >= prompt.candidates,
                    error::OutputShapeSnafu {
                        role: "logits",
                        expected: "[rows, options]",
                        actual: vec![row.len()],
                    }
                );
                let scores = row[..prompt.candidates]
                    .iter()
                    .map(|score| f64::from(*score))
                    .collect::<Vec<_>>();
                let temperature = self.temperature(prompt.qtype, prompt.candidates);
                let probabilities = answer::softmax(&scores, temperature, id)?;
                let confidence = answer::entropy_confidence(&probabilities);
                let answer = match question {
                    Question::Choice { criteria, .. } => answer::choice_answer(
                        &criteria.keys().cloned().collect::<Vec<_>>(),
                        &probabilities,
                        confidence,
                    ),
                    Question::Score { criteria, .. } => answer::score_answer(
                        criteria
                            .iter()
                            .map(|level| Value::String(render_criterion(level)))
                            .collect(),
                        &probabilities,
                        confidence,
                    ),
                    Question::Noul { .. } => answer::noul_answer(probabilities[1]),
                };
                Ok(((*id).to_owned(), answer))
            })
            .collect()
    }

    /// Question type id, instructions, and option texts in label order.
    fn question(id: &str, question: &Question<'_>) -> Result<(usize, String, Vec<String>)> {
        let instructions = match question.instructions() {
            Value::Null => error::InstructionsRequiredSnafu { question: id }.fail()?,
            Value::String(text) if text.trim().is_empty() => {
                error::InstructionsRequiredSnafu { question: id }.fail()?
            }
            Value::Array(items) if items.is_empty() => {
                error::InstructionsRequiredSnafu { question: id }.fail()?
            }
            Value::Object(map) if map.is_empty() => {
                error::InstructionsRequiredSnafu { question: id }.fail()?
            }
            Value::String(text) => text.clone(),
            other => text::json_dumps(other),
        };
        let (qtype, options) = match question {
            Question::Choice { criteria, .. } => (
                0,
                criteria
                    .iter()
                    .map(
                        |(key, value)| match value.as_ref().filter(|value| !bare(Some(value))) {
                            None => key.clone(),
                            Some(value) => format!("{key}: {}", render_criterion(value)),
                        },
                    )
                    .collect::<Vec<_>>(),
            ),
            Question::Score { criteria, .. } => (
                1,
                criteria
                    .iter()
                    .enumerate()
                    .map(|(level, criterion)| {
                        format!("level {level}: {}", render_criterion(criterion))
                    })
                    .collect(),
            ),
            Question::Noul { .. } => (
                2,
                NOUL_LABELS
                    .iter()
                    .zip(NOUL_DEFAULTS)
                    .zip(question.boolean_criteria().unwrap_or([None, None]))
                    .map(|((label, fallback), criterion)| {
                        let text = criterion
                            .filter(|value| !bare(Some(value)))
                            .map_or_else(|| fallback.to_owned(), render_criterion);
                        format!("{label}: {text}")
                    })
                    .collect(),
            ),
        };
        Ok((qtype, instructions, options))
    }

    /// `build_head`: `[CLS] {type} question: {instructions} [SEP] [MASK] opt… [SEP]`,
    /// with every option span sharing `head_max_len` and the instructions
    /// taking what is left.
    fn build_head(
        &self,
        tokenizer: &Tokenizer,
        type_name: &str,
        instructions: &str,
        options: &[String],
    ) -> Result<(Vec<i64>, Vec<i64>)> {
        let instructions = instructions.replace(&self.mask_text, " ");
        let mut head = encode(tokenizer, &format!("{type_name} question: {instructions}"))?;
        let mut spans = options
            .iter()
            .map(|option| {
                let text = format!(" {}", option.replace(&self.mask_text, " "));
                let mut span = encode(tokenizer, &text)?;
                span.truncate(OPTION_CAP);
                span.insert(0, self.mask);
                Ok(span)
            })
            .collect::<Result<Vec<_>>>()?;
        let head_max_len = self.readout.head_max_len;
        let span_total = |spans: &[Vec<i64>]| spans.iter().map(Vec::len).sum::<usize>();
        if head_max_len.saturating_sub(span_total(&spans)) < OPTION_BUDGET_FLOOR {
            let per = MIN_OPTION_TOKENS
                .max(head_max_len.saturating_sub(OPTION_BUDGET_FLOOR) / spans.len().max(1));
            for span in &mut spans {
                span.truncate(per);
            }
        }
        head.truncate(
            head_max_len
                .saturating_sub(span_total(&spans))
                .max(INSTRUCTION_FLOOR),
        );
        let mut ids = vec![self.cls];
        ids.extend(head);
        ids.push(self.sep);
        let mut markers = Vec::with_capacity(spans.len());
        for span in spans {
            markers.push(to_i64(ids.len()));
            ids.extend(span);
        }
        ids.push(self.sep);
        Ok((ids, markers))
    }

    /// Bucket temperature for this option count, else the per-type one.
    fn temperature(&self, qtype: i64, options: usize) -> f64 {
        let index = usize::try_from(qtype)
            .unwrap_or(0)
            .min(TYPE_NAMES.len() - 1);
        let bucket = format!("{}:{}", TYPE_NAMES[index], bucket_size(options));
        self.bucket_temperatures
            .get(&bucket)
            .copied()
            .unwrap_or(self.temperatures[index])
    }
}

fn to_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// Only a missing, null, or empty-string description leaves the bare label.
fn bare(value: Option<&Value>) -> bool {
    value.is_none_or(|value| value.is_null() || value.as_str() == Some(""))
}

/// `temp_bucket`: option counts grouped as `2`, `3-5`, `6-10`, `11+`.
fn bucket_size(options: usize) -> &'static str {
    match options {
        0..=2 => "2",
        3..=5 => "3-5",
        6..=10 => "6-10",
        _ => "11+",
    }
}

/// `render_criterion`: strings pass through, anything else is JSON.
fn render_criterion(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => text::json_dumps(other),
    }
}
