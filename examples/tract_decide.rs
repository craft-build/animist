//! In-process System One decisions on tract; no server, credentials, or network.

use std::{collections::BTreeMap, path::PathBuf};

use animist::provider::{
    DeciderModel, DeciderProvider, DecisionQuestion,
    tract::{Tract, TractConfig, TractDecisionModelConfig, TractRuntime},
};
use snafu::{OptionExt, ResultExt, Snafu};
use tokio::io::AsyncWriteExt;

#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
enum Error {
    #[snafu(transparent)]
    Provider {
        source: animist::provider::ProviderError,
    },
    #[snafu(display("Output failed: {source}"))]
    Output { source: std::io::Error },
    #[snafu(display("Unknown option {option}; use --help"))]
    UnknownOption { option: String },
    #[snafu(display("Missing value for {option}"))]
    MissingValue { option: String },
    #[snafu(display("Unknown runtime {value}; expected auto, cpu, metal, or cuda"))]
    UnknownRuntime { value: String },
    #[snafu(display("--artifact and --tokenizer are required"))]
    MissingArtifacts { backtrace: snafu::Backtrace },
    #[snafu(display("Pass exactly one of --choice, --score, or --noul"))]
    MissingQuestion { backtrace: snafu::Backtrace },
    #[snafu(display("Option {value} must be NAME=DESCRIPTION or NAME"))]
    InvalidOption { value: String },
}

#[derive(Debug)]
struct Arguments {
    artifact: PathBuf,
    tokenizer: PathBuf,
    state: String,
    runtime: TractRuntime,
    kind: Option<(&'static str, String)>,
    options: Vec<(String, Option<String>)>,
    levels: Vec<String>,
}

impl Arguments {
    fn parse() -> Result<Option<Self>, Error> {
        let values = std::env::args().skip(1).collect::<Vec<_>>();
        if values
            .iter()
            .any(|value| value == "--help" || value == "-h")
        {
            let text = "cargo run --features tract --example tract_decide -- [OPTIONS]\n\
                        Artifacts: a decision artifact directory (readout.json + model.onnx) and its tokenizer.json\n\
                        --artifact PATH      Decision artifact directory\n\
                        --tokenizer PATH     Hugging Face tokenizer.json for that artifact\n\
                        --state TEXT         State the question is evaluated against\n\
                        --runtime NAME       auto (default), cpu, metal, or cuda\n\
                        --choice TEXT        Choice question; add --option NAME=DESCRIPTION per option\n\
                        --score TEXT         Score question; add --level DESCRIPTION per ascending level\n\
                        --noul TEXT          Yes/no question\n\
                        --help               Print help without loading any model";
            std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes())
                .context(OutputSnafu)?;
            return Ok(None);
        }
        let mut args = Self {
            artifact: PathBuf::new(),
            tokenizer: PathBuf::new(),
            state: "The customer was charged twice and nobody replied.".into(),
            runtime: TractRuntime::Auto,
            kind: None,
            options: Vec::new(),
            levels: Vec::new(),
        };
        let mut values = values.into_iter();
        while let Some(option) = values.next() {
            let mut value = |option: &str| {
                values
                    .next()
                    .filter(|value| !value.starts_with("--"))
                    .context(MissingValueSnafu { option })
            };
            match option.as_str() {
                "--artifact" => args.artifact = value(&option)?.into(),
                "--tokenizer" => args.tokenizer = value(&option)?.into(),
                "--state" => args.state = value(&option)?,
                "--choice" | "--score" | "--noul" => {
                    let kind = match option.as_str() {
                        "--choice" => "choice",
                        "--score" => "score",
                        _ => "noul",
                    };
                    args.kind = Some((kind, value(&option)?));
                }
                "--option" => {
                    let value = value(&option)?;
                    let (name, description) = value
                        .split_once('=')
                        .map_or((value.as_str(), None), |(name, description)| {
                            (name, Some(description.to_owned()))
                        });
                    if name.is_empty() {
                        return InvalidOptionSnafu { value }.fail();
                    }
                    args.options.push((name.to_owned(), description));
                }
                "--level" => args.levels.push(value(&option)?),
                "--runtime" => {
                    let value = value(&option)?;
                    args.runtime = match value.as_str() {
                        "auto" => TractRuntime::Auto,
                        "cpu" => TractRuntime::Cpu,
                        "metal" => TractRuntime::Metal,
                        "cuda" => TractRuntime::Cuda,
                        _ => return UnknownRuntimeSnafu { value }.fail(),
                    };
                }
                _ => return UnknownOptionSnafu { option }.fail(),
            }
        }
        if args.artifact.as_os_str().is_empty() || args.tokenizer.as_os_str().is_empty() {
            return MissingArtifactsSnafu.fail();
        }
        Ok(Some(args))
    }
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    let Some(args) = Arguments::parse()? else {
        return Ok(());
    };
    let (kind, instructions) = args.kind.context(MissingQuestionSnafu)?;
    let instructions = serde_json::Value::String(instructions);
    let question = match kind {
        "choice" => DecisionQuestion::Choice {
            instructions,
            options: args
                .options
                .into_iter()
                .map(|(name, description)| (name, description.map(serde_json::Value::String)))
                .collect::<BTreeMap<_, _>>(),
        },
        "score" => DecisionQuestion::Score {
            instructions,
            levels: args
                .levels
                .into_iter()
                .map(serde_json::Value::String)
                .collect(),
        },
        _ => DecisionQuestion::Boolean {
            instructions,
            criteria: None,
        },
    };
    let provider = DeciderProvider::new(Tract::new(
        TractConfig::builder()
            .runtime(args.runtime)
            .decision_models([(
                "decision".to_owned(),
                TractDecisionModelConfig::builder()
                    .artifact(args.artifact)
                    .tokenizer(args.tokenizer)
                    .build(),
            )])
            .build(),
    ));
    let model = DeciderModel::builder()
        .id("decision")
        .provider(provider.name())
        .build();
    let request = animist::provider::DecisionRequest::builder()
        .state(serde_json::Value::String(args.state))
        .questions([("question".to_owned(), question)])
        .build();
    let response = provider.decide(&model, &request).await?;
    let mut stdout = tokio::io::stdout();
    stdout
        .write_all(
            format!(
                "{}\n",
                serde_json::to_string_pretty(&response).expect("responses serialize")
            )
            .as_bytes(),
        )
        .await
        .context(OutputSnafu)?;
    stdout.flush().await.context(OutputSnafu)?;
    Ok(())
}
