# tract

Enable the optional `tract` Cargo feature to run text encoder and System One
decision models in-process with [`tract`](https://github.com/sonos/tract): no
server, no credentials, no network access. The default build does not pull
`tract` or `tokenizers`.

```toml
[dependencies]
animist = { version = "0.1", features = ["tract"] }
# On Apple targets, additionally compile the Metal runtime:
# animist = { version = "0.1", features = ["tract-metal"] }
```

`provider::tract::Tract` implements `EmbeddingProviderImpl` and
`DeciderProviderImpl`. `TractRuntime::Auto` prefers Metal or CUDA when that
runtime is compiled in and falls back to CPU.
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

## Decision models

Behind the same feature, `Tract` answers `choice`, `score`, and `noul`
questions in-process through `DeciderProvider`. The contract, the answer
validation, and the ownership of thresholds are exactly those of
[decision models](deciders.md); only the transport differs. Three model
families are supported, each compiled from its reference prompt builder:
openjev (one prompt per question, letter logits), d3 (one prompt per question,
255-way answer codes), and laya (one encoder row per question, one logit per
option marker).

### Construction

```rust
use std::collections::BTreeMap;
use animist::provider::{
    DeciderModel, DeciderProvider, DecisionQuestion, DecisionRequest,
    tract::{Tract, TractConfig, TractDecisionModelConfig},
};
use serde_json::json;

# async fn example() -> Result<(), animist::provider::ProviderError> {
let config = TractConfig::builder()
    .models_dir("/models")
    .decision_models([(
        "laya".to_owned(),
        TractDecisionModelConfig::builder()
            .artifact("laya-onnx")
            .tokenizer("laya-onnx/tokenizer.json")
            .build(),
    )])
    .build();
let decider = DeciderProvider::new(Tract::new(config));
let model = DeciderModel::builder().id("laya").provider(decider.name()).build();
let request = DecisionRequest::builder()
    .state(json!({"customer": "charged twice"}))
    .questions([(
        "route".to_owned(),
        DecisionQuestion::Choice {
            instructions: json!("Which team should handle this?"),
            options: BTreeMap::from([
                ("billing".to_owned(), Some(json!("handles money"))),
                ("technical".to_owned(), None),
            ]),
        },
    )])
    .build();
let response = decider.decide(&model, &request).await?;
# let _ = response;
# Ok(())
# }
```

`decision_models` is a map keyed by decision model ID; `DeciderModel::id`
selects an entry and the model's `provider` field must be `"tract"`. The same
`Tract` instance can serve embedding and decision entries, and both handles can
share one `Arc<Tract>`. JSON configuration is the same shape:

```json
{
  "models_dir": "/models",
  "runtime": "auto",
  "decision_models": {
    "laya": {"artifact": "laya-onnx", "tokenizer": "laya-onnx/tokenizer.json"}
  }
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `decision_models` | empty | Entries keyed by decision model ID. |
| `artifact`, `tokenizer` | required | Artifact directory and the Hugging Face `tokenizer.json` its labels resolve with; relative paths resolve against `models_dir`. |

### Artifacts

A decision artifact is a directory holding three things:

- `readout.json`: the checkpoint's sidecar. It is a `family`-tagged document;
  unknown fields are ignored so model-repository metadata can be copied in
  verbatim. It carries only checkpoint-specific data: `format_id` (the layout
  version Animist implements), label and marker text, temperatures, and limits.
  Layout text and control flow live in Animist, keyed by `format_id`, so a
  sidecar from a layout Animist does not know fails with `UnsupportedFormat`.
- `model.onnx`, or `model.nnef.tgz`: the graph (or graphs) the family reads.
- the `tokenizer.json` named by the entry.

The sidecars, with the fields each family reads:

```json
{"family": "openjev", "format_id": "openjev-letter-readout-v1",
 "readout_temperature": 0.85, "noul_temperature": 1.829074, "noul_bias": 0.0,
 "instruction_style": "pyrepr"}
```

```json
{"family": "d3", "format_id": "d3-code-readout-v1", "temperature": 1.0,
 "codes": ["A", "B", "..."], "token_ids": [32, 33, "..."], "max_length": null}
```

```json
{"family": "laya", "format_id": "laya-marker-readout-v1",
 "temperature": [1.637, 1.251, 1.983], "temperature_by_options": {"choice:2": 1.906},
 "max_len": 512, "head_max_len": 192}
```

| Family | `format_id` | Options | Long prompts | Score levels | Notes |
| --- | --- | --- | --- | --- | --- |
| openjev | `openjev-letter-readout-v1` | 52 | rejected over `max_prompt_tokens` (16384) | 2 to 52 | `readout_temperature` scales the letter logits; `noul_temperature` and `noul_bias` calibrate the yes/no sigmoid. `instruction_style` writes structured instructions as `json` (default) or `pyrepr` text. `chat` and `pad_token` default to the Qwen3.5 template and `<|endoftext|>`. |
| d3 | `d3-code-readout-v1` | 255 codes | rejected over `max_length` when the checkpoint declares one | 2 to 10, distinct | `codes` and `token_ids` are copied from the checkpoint's `decision_config.json` and must match what the tokenizer gives; `chat` and `pad_token` default as above. |
| laya | `laya-marker-readout-v1` | as many as fit | the state is cut to the room the question head leaves inside `max_len`, as the reference does | 1 or more | `head_max_len` is the token budget shared by the instructions and options; `temperature_by_options` buckets (`choice:3-5`) take precedence over `temperature`; temperatures are clamped to `[0.5, 5.0]`; `markers` default to `[CLS]`, `[SEP]`, `[MASK]`, `[PAD]`. |

Graph roles are read from the compiled facts, never declared by the user.
Letter families (openjev, d3) take `input_ids` and, when the graph declares
it, `attention_mask`, and return `logits` shaped `[rows, vocabulary]` or
`[rows, sequence, vocabulary]` (openjev gathers the letter columns; d3 reads
`[rows, 255]` code logits directly or gathers the code token ids from
vocabulary logits). laya takes `input_ids`, `attention_mask`, `marker_pos`,
`marker_mask`, and `qtype`, and returns `logits [rows, options]`. Any other
input fails with `ModelInput`.

State, instructions, and descriptions are written exactly as the reference
builders write them: strings verbatim, structured JSON with Python's
`json.dumps` spacing. Animist's JSON objects are key-sorted, so an object state
whose key order matters to the model must be sorted before it reaches Animist.

### Runtime policy

- Loading runs on the worker: the sidecar is parsed and its label tokens are
  resolved with the tokenizer before any graph is read, then the graph is
  compiled and cached per model ID beside the embedding cache.
- One request is one worker job that runs every forward pass. Each pass pads
  its rows to the widest row of that pass: causal rows (openjev, d3) are
  left-padded with `pad_token` so the last column is always the readout
  position; encoder rows (laya) are right-padded with `[PAD]` and masked. A
  symbolic batch axis runs the rows together; a concrete one chunks them. A
  graph without an `attention_mask` input runs one row per pass, so nothing is
  ever padded, and a fixed sequence axis lowers the prompt limit to that
  length.
- Usage: `input_tokens` is the sum of the prompt lengths, `output_tokens` is 0.
- Dropping the `decide` future cancels like `embed`: the job is skipped when
  the flag is set before it starts, and a forward pass in progress completes
  and its output is discarded.
- `files` is rejected with `FilesUnsupported`; no decision family reads media.

### Errors

Prompt and readout failures surface as
`ProviderError::Protocol(ProtocolError::Tract(TractProtocolError::..))`:
`ReadoutMetadata` (a sidecar that does not parse), `UnsupportedFormat`,
`InvalidReadout`,
`LabelToken` (a label that is not one token), `AnswerCodes` (sidecar codes that
disagree with the tokenizer), `TooManyOptions`, `ScoreLevels`, `DuplicateLevels`,
`PromptTooLong`, `FilesUnsupported`, `StateRequired`, `InstructionsRequired`,
`OutputShape`, `OutputRows`, and `NonFiniteScores`. Artifact problems surface
as `ProviderError::Tract(TractError::..)`: `LoadReadout` (an unreadable
sidecar), `MissingGraph` (no `model.onnx` or `model.nnef.tgz`), `LoadArtifact`,
`DecisionInput` (a graph without the inputs its family needs), `DecisionShape`,
`DecisionOutput`, and `UnknownModel`. Unknown models and foreign providers are
rejected before anything loads.

### Out of scope

Images and other media, openjev's chunked readout beyond 52 options and its
image lane, laya's `labels` override and action head, the kev family
(specified in the [plan](tract-decider-plan.md)), and cross-request batching
or caches. Byte-exact prompts and numeric parity against the reference
runtimes are verified by the external artifact phase described there.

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

`cargo test --features tract --test tract` runs against hand-encoded ONNX
fixtures whose graphs are `Gather` lookups, so expected values are recomputed
in the test from the lookup table. The embedding fixtures cover masked mean
pooling, `cls` pooling, fixed-shape padding/truncation and row-by-row
execution, dimension policy, configuration round trips, cancellation, and
shared handles. The decision fixtures cover every family: a lookup language
model for the letter families (with and without a pooled last row), a marker
scorer for laya, structural tests whose expected token ids are written from the
documented layouts independently of the prompt builders, hand-computed
readouts for each confidence formula and noul extraction, head-budget and
state truncation, configuration errors before any graph loads, `files`
rejection, cancellation, and an `Arc<Tract>` shared by embedding and decision
handles. With `--features tract-metal` on macOS, the `Auto` runtime tests
exercise Metal. `cargo run --features tract --example tract -- --help` embeds
real artifacts:

```sh
cargo run --features tract --example tract -- \
  --onnx /models/bge-small-en-v1.5.onnx --tokenizer /models/tokenizer.json \
  --pooling cls --prompt "a cat sat"
```

`cargo run --features tract --example tract_decide -- --help` decides against
a real artifact:

```sh
cargo run --features tract --example tract_decide -- \
  --artifact /models/laya-onnx --tokenizer /models/laya-onnx/tokenizer.json \
  --choice "Which team should handle this?" \
  --option "billing=handles money" --option "technical=fixes bugs"
```
