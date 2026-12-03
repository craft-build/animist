//! In-process text embeddings on tract; no server, credentials, or network.

use std::path::PathBuf;

use animist::provider::{
    EmbeddingModel, EmbeddingProvider, EmbeddingRequest,
    tract::{Pooling, Tract, TractConfig, TractModelConfig, TractRuntime},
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
    #[snafu(display("Unknown pooling {value}; expected mean or cls"))]
    UnknownPooling { value: String },
    #[snafu(display("--onnx and --tokenizer are required"))]
    MissingArtifacts { backtrace: snafu::Backtrace },
    #[snafu(display("The provider returned no vector"))]
    MissingEmbedding { backtrace: snafu::Backtrace },
}

#[derive(Debug)]
struct Arguments {
    model: String,
    onnx: PathBuf,
    tokenizer: PathBuf,
    prompt: String,
    runtime: TractRuntime,
    pooling: Pooling,
    normalize: bool,
}

impl Arguments {
    fn parse() -> Result<Option<Self>, Error> {
        let values = std::env::args().skip(1).collect::<Vec<_>>();
        if values
            .iter()
            .any(|value| value == "--help" || value == "-h")
        {
            let text = "cargo run --features tract --example tract -- [OPTIONS]\n\
                        Artifacts: a local ONNX encoder export and its tokenizer.json\n\
                        --model ID          Model entry name (default: encoder)\n\
                        --onnx PATH         ONNX file with a last_hidden_state output\n\
                        --tokenizer PATH    Hugging Face tokenizer.json for that export\n\
                        --prompt TEXT       Text to embed (default: a connection test)\n\
                        --runtime NAME      auto (default), cpu, metal, or cuda\n\
                        --pooling NAME      mean (default) or cls\n\
                        --no-normalize      Skip L2 normalization\n\
                        --help              Print help without loading any model\n";
            std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes())
                .context(OutputSnafu)?;
            return Ok(None);
        }
        let mut args = Self {
            model: "encoder".into(),
            onnx: PathBuf::new(),
            tokenizer: PathBuf::new(),
            prompt: "Reply with one short sentence confirming that you received this test.".into(),
            runtime: TractRuntime::Auto,
            pooling: Pooling::Mean,
            normalize: true,
        };
        let mut values = values.into_iter();
        while let Some(option) = values.next() {
            match option.as_str() {
                "--no-normalize" => args.normalize = false,
                "--model" | "--onnx" | "--tokenizer" | "--prompt" | "--runtime" | "--pooling" => {
                    let value = values
                        .next()
                        .filter(|value| !value.starts_with("--"))
                        .context(MissingValueSnafu { option: &option })?;
                    match option.as_str() {
                        "--model" => args.model = value,
                        "--onnx" => args.onnx = value.into(),
                        "--tokenizer" => args.tokenizer = value.into(),
                        "--prompt" => args.prompt = value,
                        "--runtime" => {
                            args.runtime = match value.as_str() {
                                "auto" => TractRuntime::Auto,
                                "cpu" => TractRuntime::Cpu,
                                "metal" => TractRuntime::Metal,
                                "cuda" => TractRuntime::Cuda,
                                _ => return UnknownRuntimeSnafu { value }.fail(),
                            };
                        }
                        "--pooling" => {
                            args.pooling = match value.as_str() {
                                "mean" => Pooling::Mean,
                                "cls" => Pooling::Cls,
                                _ => return UnknownPoolingSnafu { value }.fail(),
                            };
                        }
                        _ => unreachable!(),
                    }
                }
                _ => return UnknownOptionSnafu { option }.fail(),
            }
        }
        if args.onnx.as_os_str().is_empty() || args.tokenizer.as_os_str().is_empty() {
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
    let provider = EmbeddingProvider::new(Tract::new(
        TractConfig::builder()
            .runtime(args.runtime)
            .models([(
                args.model.clone(),
                TractModelConfig::builder()
                    .onnx(args.onnx)
                    .tokenizer(args.tokenizer)
                    .pooling(args.pooling)
                    .normalize(args.normalize)
                    .build(),
            )])
            .build(),
    ));
    let model = EmbeddingModel::builder()
        .id(args.model)
        .provider(provider.name())
        .build();
    let response = provider
        .embed(
            &model,
            &EmbeddingRequest::builder().input(vec![args.prompt]).build(),
        )
        .await?;
    let mut stdout = tokio::io::stdout();
    let vector = response.embeddings.first().context(MissingEmbeddingSnafu)?;
    stdout
        .write_all(
            format!(
                "{} dimensions, usage {:?}, first values {:?}\n",
                vector.len(),
                response.usage,
                &vector[..vector.len().min(8)],
            )
            .as_bytes(),
        )
        .await
        .context(OutputSnafu)?;
    stdout.flush().await.context(OutputSnafu)?;
    Ok(())
}
