# tract

Enable the optional `tract` Cargo feature to run text encoder models
in-process with [`tract`](https://github.com/sonos/tract): no server, no
credentials, no network access. The default build does not pull `tract` or
`tokenizers`.

```toml
[dependencies]
animist = { version = "0.1", features = ["tract"] }
# On Apple targets, additionally compile the Metal runtime:
# animist = { version = "0.1", features = ["tract-metal"] }
```

`provider::tract::Tract` implements `EmbeddingProviderImpl`. `TractRuntime::Auto`
prefers Metal or CUDA when that runtime is compiled in and falls back to CPU.
`tract-metal` is a no-op off Apple targets; the CUDA runtime is accepted in
configuration but Animist does not compile it in.

## Why native inference

A server round trip dominates the latency of small embedding batches. Running
the encoder in-process removes serialization, HTTP, and process boundaries, and
keeps inputs inside the application. The costs are explicit: model artifacts
live on disk, you choose pooling and normalization per model, and Animist never
downloads anything on your behalf.

## Construction

```rust
use animist::provider::{
    EmbeddingModel, EmbeddingProvider, EmbeddingRequest,
    tract::{Pooling, Tract, TractConfig, TractModelConfig, TractRuntime},
};

# async fn example() -> Result<(), animist::provider::ProviderError> {
let config = TractConfig::builder()
    .models_dir("/models")
    .runtime(TractRuntime::Auto)
    .models([(
        "bge-small".to_owned(),
        TractModelConfig::builder()
            .onnx("bge-small-en-v1.5.onnx")
            .tokenizer("bge-small-en-v1.5/tokenizer.json")
            .pooling(Pooling::Cls)
            .normalize(true)
            .build(),
    )])
    .build();
let provider = EmbeddingProvider::new(Tract::new(config));
let model = EmbeddingModel::builder()
    .id("bge-small")
    .provider(provider.name())
    .expected_dimensions(std::num::NonZeroU32::new(384))
    .build();
let response = provider
    .embed(
        &model,
        &EmbeddingRequest::builder().input(vec!["a cat sat".into()]).build(),
    )
    .await?;
# let _ = response;
# Ok(())
# }
```

Configuration supports Serde with builder-consistent defaults; the same
settings can be loaded from JSON:

```json
{
  "models_dir": "/models",
  "runtime": "auto",
  "models": {
    "bge-small": {
      "onnx": "bge-small-en-v1.5.onnx",
      "tokenizer": "bge-small-en-v1.5/tokenizer.json",
      "pooling": "cls",
      "normalize": true
    }
  }
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `models_dir` | none | Base directory for relative artifact paths; absolute paths are used as-is. |
| `runtime` | `auto` | `auto` (`gpu-or-cpu`), `cpu`, `metal`, or `cuda`. |
| `models` | empty | Entries keyed by embedding model ID. |
| `onnx`, `tokenizer` | required | Local ONNX export and Hugging Face `tokenizer.json`. |
| `max_sequence_length` | 512 | Truncation limit before padding. |
| `pooling` | `mean` | `mean` (attention-mask weighted) or `cls` (first token). |
| `normalize` | true | L2-normalize each vector. |

`Tract::new` is infallible and reads no files. Artifacts load and the plan is
compiled the first time a model ID is used, then cached for the provider's
lifetime. `EmbeddingModel::id` selects the entry; the model's `provider` field
must be `"tract"`.

## Model entries

Each entry names an ONNX export with a `last_hidden_state` output (or any
rank-3 floating-point output) and the `tokenizer.json` that produced its
vocabulary. Animist feeds `input_ids`, `attention_mask`, `token_type_ids`, and
`position_ids` when the graph declares them; any other input is rejected with
`ModelInput`.

Shapes are read from the compiled ONNX facts, never declared by the user:

- A symbolic batch axis runs the whole batch in one forward pass.
- A concrete batch axis runs the batch in chunks of that many rows and
  concatenates the hidden states.
- A concrete sequence axis pads or truncates every row to exactly that length;
  `max_sequence_length` then cannot exceed it.

Pooling and normalization are explicit per entry because they are export
policy, not derivable from file names. `Pooling::Cls` takes the first token of
each row, so the tokenizer must add a class token and pad on the right.
`Pooling::Mean` averages the unmasked positions only, so padding never
contaminates the vector.

## Runtime policy

- One dedicated thread (`animist-tract`) owns the tract runtime and executes
  one job at a time; async callers await a reply channel. This is the
  sanctioned threading model for native runtimes: Animist never calls
  `spawn_blocking` or `block_on`, and GPU streams that are thread-local never
  cross threads.
- Dropping the `embed` future marks the job cancelled. The worker skips a job
  whose flag is set before it starts; a forward pass already in progress runs
  to completion and its output is discarded. tract cannot interrupt an
  operator mid-flight.
- `refresh_auth` and `reload_auth` are no-ops.
- `TractRuntime::Metal` and `TractRuntime::Cuda` fail at first use with
  `TractError::Runtime` when tract was built without that runtime; `Auto`
  silently falls back to CPU in that case.

## Embeddings

```rust,no_run
# use animist::provider::{EmbeddingModel, EmbeddingProvider, EmbeddingRequest};
# async fn example(provider: &EmbeddingProvider, model: &EmbeddingModel) -> animist::provider::Result<()> {
let request = EmbeddingRequest::builder()
    .input(vec!["a cat sat".into(), "the cat is sitting".into(), "quarterly revenue".into()])
    .build();
let response = provider.embed(&model, &request).await?;
for (text, vector) in ["a cat sat", "the cat is sitting", "quarterly revenue"].iter().zip(&response.embeddings) {
    println!("{text}: {} dimensions", vector.len());
}
# Ok(())
# }
```

- Usage: `input_tokens` counts non-padding tokens across the batch;
  `total_tokens` is `None` because there is no server to report it.
- `EmbeddingRequest::dimensions` is rejected before tokenization with
  `RequestedDimensionsUnsupported`; the model's native width is the only
  width. Set `EmbeddingModel::expected_dimensions` to validate it.
- Inputs arrive unchanged: no lowercasing beyond what the tokenizer's own
  normalizer does, no rewriting, and no instruction prefixes. Apply any
  model-specific prompt template to the text yourself.
- Errors keep their layer: tokenization, pooling, and validation surface as
  `ProviderError::Protocol(ProtocolError::Tract(TractProtocolError::..))`;
  artifact loading, runtime selection, preparation, and worker failures
  surface as `ProviderError::Tract(TractError::..)`.

## Limitations

- No downloads: acquire ONNX exports and tokenizers separately and point
  entries at them.
- No Matryoshka slicing and no cross-request batching; each `embed` call is
  one batch through one plan.
- Plans are compiled once per model entry, not per input shape; a dynamic
  batch axis is reused across batch sizes.
- Exports from recent PyTorch exporters can fail tract's shape inference
  before any input is read; the failure surfaces as `TractError::LoadModel`
  with the tract chain intact (for example a mask expand that pins the head
  count where inference introduced a `num_heads` symbol). Older Optimum and
  transformers.js exports load unchanged.
- CPU throughput depends on the export. Larger encoders benefit from the
  Metal runtime on Apple Silicon.

## Measured

BGE-small-en-v1.5 (transformers.js single-file fp32 ONNX export, 384
dimensions, `cls` pooling, normalized) on an Apple Silicon Mac, release build:

| Runtime | Load + first batch | 1 text/batch | 16 texts/batch | 64 texts/batch |
| --- | --- | --- | --- | --- |
| CPU | 136 ms | 163 texts/s | 312 texts/s | 316 texts/s |
| Metal | 3.66 s (device and kernel warm-up) | 142 texts/s | 1,937 texts/s | 4,407 texts/s |

Inputs were 18-token sentences; both runtimes produced identical cosine
orderings to four decimals, and every vector was finite with unit norm.
Single-text latency is dominated by thread hand-off, so the CPU runtime is the
better default for interactive single inputs and Metal wins from batches of
roughly 16 upwards. Numbers are indicative, not portable.

## Validation

`cargo test --features tract --test tract` runs against a hand-encoded ONNX
fixture whose graph is a single `Gather` lookup, so expected vectors are
recomputed in the test from the lookup table: masked mean pooling, `cls`
pooling, fixed-shape padding/truncation and row-by-row execution, dimension
policy, configuration round trips, cancellation, and shared handles. With
`--features tract-metal` on macOS, the `Auto` runtime test exercises Metal.
`cargo run --features tract --example tract -- --help` embeds real artifacts:

```sh
cargo run --features tract --example tract -- \
  --onnx /models/bge-small-en-v1.5.onnx --tokenizer /models/tokenizer.json \
  --pooling cls --prompt "a cat sat"
```
