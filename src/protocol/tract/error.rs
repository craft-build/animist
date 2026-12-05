//! tract engine and tokenizer failures surfaced through `protocol::Result`.

use std::fmt;

use snafu::Snafu;

/// A `tract` failure (an `anyhow` chain) that can act as a snafu source.
///
/// `Display` renders the whole chain, so `source()` is `None` to keep
/// reporters from printing it twice.
#[derive(Debug)]
pub struct EngineError(anyhow::Error);

impl EngineError {
    pub(crate) fn new(error: anyhow::Error) -> Self {
        Self(error)
    }
}

impl From<anyhow::Error> for EngineError {
    fn from(error: anyhow::Error) -> Self {
        Self::new(error)
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#}", self.0)
    }
}

impl std::error::Error for EngineError {}

/// A `tokenizers` failure (`Box<dyn Error>`) that can act as a snafu source.
#[derive(Debug)]
pub struct TokenizerError(tokenizers::Error);

impl TokenizerError {
    pub(crate) fn new(error: tokenizers::Error) -> Self {
        Self(error)
    }
}

impl From<tokenizers::Error> for TokenizerError {
    fn from(error: tokenizers::Error) -> Self {
        Self::new(error)
    }
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for TokenizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

/// Translation and validation failures of the tract embedding adapter.
#[derive(Debug, Snafu)]
#[snafu(visibility(pub(crate)))]
pub enum TractProtocolError {
    #[snafu(display("Failed to configure the tokenizer: {source}"))]
    ConfigureTokenizer {
        #[snafu(source(from(tokenizers::Error, TokenizerError::new)))]
        source: TokenizerError,
    },
    #[snafu(display(
        "Max sequence length {max_length} leaves no room after {special_tokens} special tokens"
    ))]
    SequenceLengthTooShort {
        max_length: u32,
        special_tokens: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Failed to tokenize embedding input: {source}"))]
    Tokenize {
        #[snafu(source(from(tokenizers::Error, TokenizerError::new)))]
        source: TokenizerError,
    },
    #[snafu(display("Embedding input batch must not be empty"))]
    EmptyEmbeddingInput { backtrace: snafu::Backtrace },
    #[snafu(display(
        "In-process embeddings cannot request dimensions; {requested} is not supported"
    ))]
    RequestedDimensionsUnsupported {
        requested: u32,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Failed to convert encoder output: {source}"))]
    ConvertOutput {
        #[snafu(source(from(anyhow::Error, EngineError::new)))]
        source: EngineError,
    },
    #[snafu(display("Encoder output must have rank 3 [batch, sequence, hidden], got rank {rank}"))]
    OutputRank {
        rank: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Encoder output holds {actual} rows for {expected} inputs"))]
    OutputBatch {
        expected: usize,
        actual: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Attention mask must have shape {expected:?}, got {actual:?}"))]
    MaskShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Embedding input {index} has no unmasked tokens"))]
    EmptyRow {
        index: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Embedding {index} contains non-finite values"))]
    NonFiniteEmbedding {
        index: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Embeddings have {actual} dimensions, expected {expected}"))]
    EmbeddingDimensions {
        expected: u32,
        actual: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Invalid readout metadata: {source}"))]
    ReadoutMetadata { source: serde_json::Error },
    #[snafu(display("Readout field {field} is non-finite or out of range"))]
    InvalidReadout {
        field: &'static str,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display(
        "{family} artifact declares format {format_id}, which Animist does not implement"
    ))]
    UnsupportedFormat {
        family: &'static str,
        format_id: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Label {label} is not a single token in the tokenizer"))]
    LabelToken {
        label: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display(
        "The tokenizer does not give the single-token answer codes the sidecar lists"
    ))]
    AnswerCodes { backtrace: snafu::Backtrace },
    #[snafu(display(
        "Question {question} has {count} options or levels, more than the {max} this model reads"
    ))]
    TooManyOptions {
        question: String,
        count: usize,
        max: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display(
        "Question {question} has {count} score levels; this model reads {min} to {max}"
    ))]
    ScoreLevels {
        question: String,
        count: usize,
        min: usize,
        max: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Score levels of question {question} must be distinct, non-empty text"))]
    DuplicateLevels {
        question: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display(
        "Question {question}'s prompt is {tokens} tokens, more than the {max} this model reads"
    ))]
    PromptTooLong {
        question: String,
        tokens: usize,
        max: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("In-process decisions cannot read files"))]
    FilesUnsupported { backtrace: snafu::Backtrace },
    #[snafu(display("This model requires a state"))]
    StateRequired { backtrace: snafu::Backtrace },
    #[snafu(display("Question {question} requires non-empty instructions"))]
    InstructionsRequired {
        question: String,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Graph output {role} must be {expected}, got shape {actual:?}"))]
    OutputShape {
        role: &'static str,
        expected: &'static str,
        actual: Vec<usize>,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Graph output holds {actual} rows for {expected} prompts"))]
    OutputRows {
        expected: usize,
        actual: usize,
        backtrace: snafu::Backtrace,
    },
    #[snafu(display("Question {question} readout contains non-finite scores"))]
    NonFiniteScores {
        question: String,
        backtrace: snafu::Backtrace,
    },
}
