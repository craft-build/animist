//! openjev letter readout (`helper/shim.py`, text lane): one prompt per
//! question; the first reply position's logits over `A…Z a…z` are the options.

use std::collections::BTreeMap;

use serde_json::Value;
use snafu::ensure;
use tokenizers::Tokenizer;

use crate::protocol::{
    Result,
    system_one::{Answer, Question},
};

use super::{
    CompiledPrompt, ForwardOutputs, Questions, answer, encode, error,
    readout::{InstructionStyle, OpenJevReadout},
    single_token, text, to_usize,
};

pub(super) const FORMAT_ID: &str = "openjev-letter-readout-v1";
const FAMILY: &str = "openjev";
const LETTERS: [char; 52] = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S',
    'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
    'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
];
const MIN_LEVELS: usize = 2;
const SCORE_SUFFIX: &str = " Rate along the ordered levels below (lowest first).";
const ANSWER_LINE: &str = "Answer with the letter of the best option only.";
const NOUL_TRUE: &str = "The statement is true.";
const NOUL_FALSE: &str = "The statement is false.";
const NOUL_CROP: f64 = 1e-4;

#[derive(Debug)]
pub(super) struct OpenJev {
    readout: OpenJevReadout,
    letter_ids: Vec<u32>,
    pad: i64,
}

impl OpenJev {
    pub(super) fn new(tokenizer: &Tokenizer, readout: OpenJevReadout) -> Result<Self> {
        ensure!(
            readout.format_id == FORMAT_ID,
            error::UnsupportedFormatSnafu {
                family: FAMILY,
                format_id: readout.format_id,
            }
        );
        ensure!(
            readout.readout_temperature.is_finite()
                && readout.readout_temperature > 0.0
                && readout.noul_temperature.is_finite()
                && readout.noul_temperature > 0.0
                && readout.noul_bias.is_finite()
                && readout.max_prompt_tokens > 0,
            error::InvalidReadoutSnafu {
                field: "readout_temperature, noul_temperature, noul_bias, or max_prompt_tokens",
            }
        );
        let letter_ids = LETTERS
            .iter()
            .map(|letter| single_token(tokenizer, &letter.to_string()))
            .collect::<Result<Vec<_>>>()?;
        let pad = single_token(tokenizer, &readout.pad_token)?;
        Ok(Self {
            readout,
            letter_ids,
            pad: i64::from(pad),
        })
    }

    pub(super) fn pad_token(&self) -> i64 {
        self.pad
    }

    pub(super) fn cap_prompt_tokens(&mut self, max: usize) {
        self.readout.max_prompt_tokens = self.readout.max_prompt_tokens.min(max);
    }

    pub(super) fn compile(
        &self,
        tokenizer: &Tokenizer,
        state: &Value,
        questions: &Questions<'_>,
    ) -> Result<Vec<CompiledPrompt>> {
        ensure!(!state.is_null(), error::StateRequiredSnafu);
        let state = match state {
            Value::String(text) => text.clone(),
            other => text::json_dumps(other),
        };
        let prefix = format!("State:\n{state}");
        questions
            .iter()
            .map(|(id, question)| {
                let (instructions, options) = self.question(id, question)?;
                let lines = options
                    .iter()
                    .zip(LETTERS)
                    .map(|((key, description), letter)| format!("[{letter}] {key}: {description}"))
                    .collect::<Vec<_>>()
                    .join("\n");
                let content = format!(
                    "{prefix}\n\nQuestion: {instructions}\nOptions:\n{lines}\n\n{ANSWER_LINE}"
                );
                let input_ids = encode(tokenizer, &self.readout.chat.user(&content))?;
                ensure!(
                    input_ids.len() <= self.readout.max_prompt_tokens,
                    error::PromptTooLongSnafu {
                        question: *id,
                        tokens: input_ids.len(),
                        max: self.readout.max_prompt_tokens,
                    }
                );
                let attention_mask = vec![1; input_ids.len()];
                Ok(CompiledPrompt {
                    question: (*id).to_owned(),
                    candidates: options.len(),
                    input_ids,
                    attention_mask,
                    marker_pos: Vec::new(),
                    marker_mask: Vec::new(),
                    qtype: 0,
                })
            })
            .collect()
    }

    pub(super) fn readout(
        &self,
        response: &ForwardOutputs,
        questions: &Questions<'_>,
    ) -> Result<BTreeMap<String, Answer>> {
        let rows = response.score_rows(true)?;
        response
            .prompts
            .prompts
            .iter()
            .zip(questions.iter())
            .zip(rows)
            .map(|((prompt, (id, question)), row)| {
                let mut scores = Vec::with_capacity(prompt.candidates);
                for token in &self.letter_ids[..prompt.candidates] {
                    let index = to_usize(*token);
                    ensure!(
                        index < row.len(),
                        error::OutputShapeSnafu {
                            role: "logits",
                            expected: "a vocabulary column per letter",
                            actual: vec![row.len()],
                        }
                    );
                    scores.push(f64::from(row[index]));
                }
                let probabilities = answer::softmax(&scores, self.readout.readout_temperature, id)?;
                let answer = match question {
                    Question::Choice { criteria, .. } => answer::choice_answer(
                        &criteria.keys().cloned().collect::<Vec<_>>(),
                        &probabilities,
                        answer::margin_confidence(&probabilities),
                    ),
                    Question::Score { criteria, .. } => answer::score_answer(
                        criteria.to_vec(),
                        &probabilities,
                        answer::distance_confidence(&probabilities),
                    ),
                    Question::Noul { .. } => {
                        let p_yes = probabilities[0].clamp(NOUL_CROP, 1.0 - NOUL_CROP);
                        let z = (p_yes / (1.0 - p_yes)).ln() / self.readout.noul_temperature
                            + self.readout.noul_bias;
                        answer::noul_answer(answer::sigmoid(z))
                    }
                };
                Ok(((*id).to_owned(), answer))
            })
            .collect()
    }

    /// Instructions and `(key, description)` options of one question, as the
    /// helper's `answer_*` functions list them.
    fn question(
        &self,
        id: &str,
        question: &Question<'_>,
    ) -> Result<(String, Vec<(String, String)>)> {
        let (instructions, options) = match question {
            Question::Choice {
                instructions,
                criteria,
            } => {
                ensure!(
                    criteria.len() <= LETTERS.len(),
                    error::TooManyOptionsSnafu {
                        question: id,
                        count: criteria.len(),
                        max: LETTERS.len(),
                    }
                );
                (
                    self.instructions(id, instructions)?,
                    criteria
                        .iter()
                        .map(|(key, value)| (key.clone(), description(value.as_ref())))
                        .collect(),
                )
            }
            Question::Score {
                instructions,
                criteria,
            } => {
                ensure!(
                    criteria.len() >= MIN_LEVELS,
                    error::ScoreLevelsSnafu {
                        question: id,
                        count: criteria.len(),
                        min: MIN_LEVELS,
                        max: LETTERS.len(),
                    }
                );
                ensure!(
                    criteria.len() <= LETTERS.len(),
                    error::TooManyOptionsSnafu {
                        question: id,
                        count: criteria.len(),
                        max: LETTERS.len(),
                    }
                );
                (
                    format!("{}{SCORE_SUFFIX}", self.instructions(id, instructions)?),
                    criteria
                        .iter()
                        .enumerate()
                        .map(|(level, text)| (level.to_string(), description(Some(text))))
                        .collect(),
                )
            }
            Question::Noul { instructions, .. } => {
                let [false_criterion, true_criterion] =
                    question.boolean_criteria().unwrap_or([None, None]);
                (
                    self.instructions(id, instructions)?,
                    vec![
                        ("yes".to_owned(), noul_text(true_criterion, NOUL_TRUE)),
                        ("no".to_owned(), noul_text(false_criterion, NOUL_FALSE)),
                    ],
                )
            }
        };
        Ok((instructions, options))
    }

    fn instructions(&self, id: &str, instructions: &Value) -> Result<String> {
        match instructions {
            Value::Null => error::InstructionsRequiredSnafu { question: id }.fail()?,
            Value::String(text) => Ok(text.clone()),
            other => Ok(match self.readout.instruction_style {
                InstructionStyle::Json => text::json_dumps(other),
                InstructionStyle::PyRepr => text::py_repr(other),
            }),
        }
    }
}

/// `_desc`: nothing for a missing description, text as-is, JSON otherwise.
fn description(value: Option<&Value>) -> String {
    match value.filter(|value| !value.is_null()) {
        None => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => text::json_dumps(other),
    }
}

/// A yes/no option's text: its criterion when present and non-empty, else the
/// helper's stock sentence.
fn noul_text(criterion: Option<&Value>, fallback: &str) -> String {
    criterion
        .filter(|value| !value.is_null())
        .map(|value| description(Some(value)))
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| fallback.to_owned())
}
