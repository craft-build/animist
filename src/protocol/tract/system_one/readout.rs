//! Checkpoint-specific sidecar (`readout.json`) of a decision artifact.
//!
//! Each family carries only what varies per checkpoint: layout version,
//! marker text, temperatures, and limits. Layout text and control flow live
//! in the family modules, keyed by `format_id`.

use serde::{Deserialize, Serialize};
use snafu::ResultExt;

use crate::protocol::{Result, tract::error};

/// Text the tokenizer's chat template puts around each turn; tokenized
/// together with the prompt it wraps. Defaults to the Qwen3.5 template
/// with thinking disabled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "snake_case")]
pub struct ChatTemplate {
    /// Opens the system turn.
    pub system_prefix: String,
    /// Closes the system turn.
    pub system_suffix: String,
    /// Opens the user turn.
    pub user_prefix: String,
    /// Closes the user turn.
    pub user_suffix: String,
    /// Opens the assistant turn; its last token is the readout position.
    pub assistant_prefix: String,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self {
            system_prefix: "<|im_start|>system\n".into(),
            system_suffix: "<|im_end|>\n".into(),
            user_prefix: "<|im_start|>user\n".into(),
            user_suffix: "<|im_end|>\n".into(),
            assistant_prefix: "<|im_start|>assistant\n<think>\n\n</think>\n\n".into(),
        }
    }
}

impl ChatTemplate {
    /// Renders one system turn; leading and trailing whitespace is trimmed
    /// as the template does.
    pub fn system(&self, content: &str) -> String {
        format!(
            "{}{}{}",
            self.system_prefix,
            content.trim(),
            self.system_suffix
        )
    }

    /// Renders one user turn followed by the assistant opening.
    pub fn user(&self, content: &str) -> String {
        format!(
            "{}{}{}{}",
            self.user_prefix,
            content.trim(),
            self.user_suffix,
            self.assistant_prefix
        )
    }
}

/// How openjev writes structured instructions into the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstructionStyle {
    /// `json.dumps` text; the helper's file default.
    #[default]
    Json,
    /// Python `str()` text, the wording the v8 text run was trained on.
    #[serde(rename = "pyrepr")]
    PyRepr,
}

/// Helper (`shim.py`) calibration of one openjev checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct OpenJevReadout {
    /// Must be `openjev-letter-readout-v1`.
    pub format_id: String,
    /// `READOUT_T`: letter logits are divided by it before the softmax.
    pub readout_temperature: f64,
    /// `READOUT_NOUL_T`: sigmoid slope applied to the yes/no logit.
    pub noul_temperature: f64,
    /// `READOUT_NOUL_BIAS`: sigmoid offset of the same formula.
    pub noul_bias: f64,
    /// How structured instructions are written; `json` unless set.
    #[serde(default)]
    pub instruction_style: InstructionStyle,
    /// Chat-template text; defaults to the Qwen3.5 template.
    #[serde(default)]
    pub chat: ChatTemplate,
    /// Left-pads shorter rows of a batch; masked out when the graph reads one.
    /// Defaults to `<|endoftext|>`.
    #[serde(default = "default_pad_token")]
    pub pad_token: String,
    /// Longer prompts are rejected, never truncated.
    #[serde(default = "default_max_prompt_tokens")]
    pub max_prompt_tokens: usize,
}

fn default_max_prompt_tokens() -> usize {
    16_384
}

fn default_pad_token() -> String {
    "<|endoftext|>".into()
}

/// Code-readout contract (`decision_config.json`) of one d3 checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct D3Readout {
    /// Must be `d3-code-readout-v1`.
    pub format_id: String,
    /// Code logits are divided by it before the softmax.
    pub temperature: f64,
    /// Answer codes in preference order; the tokenizer must give `token_ids`.
    pub codes: Vec<String>,
    /// Token id of each code, as shipped with the checkpoint.
    pub token_ids: Vec<u32>,
    /// Prompt-token limit when the checkpoint declares one.
    #[serde(default)]
    pub max_length: Option<usize>,
    /// Chat-template text; defaults to the Qwen3.5 template.
    #[serde(default)]
    pub chat: ChatTemplate,
    /// Left-pads shorter rows of a batch; masked out when the graph reads one.
    /// Defaults to `<|endoftext|>`.
    #[serde(default = "default_pad_token")]
    pub pad_token: String,
}

/// Marker-readout contract (`rl_agent_config.json`) of one laya checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct LayaReadout {
    /// Must be `laya-marker-readout-v1`.
    pub format_id: String,
    /// Softmax temperature per question type: choice, score, noul.
    pub temperature: [f64; 3],
    /// Bucket temperatures (`"choice:3-5"`) that take precedence over
    /// `temperature` for matching option counts.
    #[serde(default)]
    pub temperature_by_options: std::collections::BTreeMap<String, f64>,
    /// Longest row; the state is cut to the room the question head leaves.
    pub max_len: usize,
    /// Token budget shared by the instructions and the options.
    pub head_max_len: usize,
    /// Special tokens resolved with the tokenizer at load.
    #[serde(default)]
    pub markers: Markers,
}

/// Special tokens laya places around the question head and options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "snake_case")]
pub struct Markers {
    /// Opens every row.
    pub cls: String,
    /// Closes the head, every option span, and the state.
    pub sep: String,
    /// Precedes every option; its position is the option's readout marker.
    pub mask: String,
    /// Right-pads shorter rows.
    pub pad: String,
}

impl Default for Markers {
    fn default() -> Self {
        Self {
            cls: "[CLS]".into(),
            sep: "[SEP]".into(),
            mask: "[MASK]".into(),
            pad: "[PAD]".into(),
        }
    }
}

/// The `readout.json` of a decision artifact. Unknown fields are ignored so
/// model-repository metadata can be copied verbatim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "snake_case")]
pub enum Readout {
    /// One prompt per question; first reply position over `A…Z a…z`.
    #[serde(rename = "openjev")]
    OpenJev(OpenJevReadout),
    /// One prompt per question; 255 single-token answer codes at the last row.
    D3(D3Readout),
    /// One row per question; one logit per `[MASK]` marker.
    Laya(LayaReadout),
}

impl Readout {
    /// Parses `readout.json`.
    pub fn from_json(json: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(json).context(error::ReadoutMetadataSnafu)?)
    }

    /// Whether rows are right-padded encoder input (`true`) or left-padded
    /// causal input whose last column is the readout position.
    pub(crate) fn pads_right(&self) -> bool {
        matches!(self, Self::Laya(_))
    }
}
