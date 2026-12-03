# Plan: tract decider provider

**Goal:** an in-process `provider::tract::Tract` implementation of
`DeciderProviderImpl`, so `choice`, `score`, and `noul` questions run on local
artifacts with the same worker-thread model as the [embedding provider](tract.md)
and no server, network, or detached work. The contract, question types, answer
validation, and ownership of thresholds stay exactly as described in
[decision models](deciders.md).

## Status

Not started. Blocked on Phase 1 artifacts: there is no public encoder-native
NNEF export of a System One decision model yet, and tract does not load GGUF.

## Model landscape (verified 2026-12-03)

| Model | License | Shape | Fit |
| --- | --- | --- | --- |
| h2o-lightning-4b | Apache-2.0 | Qwen3.5 text backbone with Gated DeltaNet layers, multimodal wrapper | Primary target: wide score range, per-question independence |
| clef-flash | Apache-2.0 | Qwen3.5 text backbone | Joint evaluation across questions; same readout |
| OpenThai-0.8B | Apache-2.0 | Qwen3.5 text backbone | Small CPU-feasible variant |
| open-jev-deberta-v3-large-ONNX | Apache-2.0 | DeBERTa-v3 encoder, ONNX | Encoder fallback when a causal backbone is too heavy |
| openjev | CC-BY-NC-4.0 | Multimodal wrapper | Excluded: non-commercial license |

GDN support on Metal, CUDA, and CPU ships in tract 0.23.11; that is what makes
the Qwen3.5 backbones tractable. Published throughput numbers for GDN in tract
do not exist, so Phase 1 measures before anything is built on top.

## Readout protocol

All targets are prompted classifiers with a fixed readout, not chat models:

- Letter logits: options or levels are labeled `A`, `B`, `C`, ...; the next-token
  logits over those labels, after temperature-free softmax, are the per-option
  probabilities. Only the label tokens are candidates; everything else is masked.
- `READOUT_T`: the readout temperature constant baked into the model's prompt
  template. It scales the logits before softmax and is model metadata, not a
  user knob. Animist reads it from the artifact's metadata; absent metadata is
  a configuration error, never a default.
- `noul` sigmoid: boolean questions read a single logit through a sigmoid to
  produce the probability of true. There is no thresholding; the caller owns it.
- Confidence is the probability gap reported by the model family's convention
  (top minus second for `choice`, expected-index concentration for `score`),
  computed in `assemble` and validated to `[0, 1]`.

The wire-level shapes, IDs, probability-key validation, and the 0.001 sum
tolerance already live in `protocol::system_one`; the in-process adapter reuses
`DecisionQuestion`, `DecisionAnswer`, and the shared validation rather than
duplicating them.

## Phases

### Phase 1 — Artifact pipeline: torch-to-nnef export and numeric validation

- Export the h2o-lightning-4b text path (projector excluded) to NNEF with
  tract's `torch-to-nnef`, including GDN layers, RMSNorm, and the language
  model head. Record the export command, commit, and environment in the artifact
  directory so results are reproducible.
- Quantize weights to ggml block formats (`Q4_K`, `Q8_0`) using tract's ggml
  block quantization; store the quantization in the artifact, not in Animist
  configuration, so a model entry names one file.
- Validate numerically against llama.cpp: for a fixed prompt set, run the same
  questions through `/v1/systemone` and through tract, and require per-option
  probabilities within 0.02 and identical argmax for every question. Keep the
  prompt set and both outputs as a committed fixture pair (prompts plus llama.cpp
  outputs) so later phases do not need llama.cpp installed.
- Measure prefill and readout latency on CPU and Metal for 128, 512, and 2048
  prompt tokens. Publish the numbers in this document; they gate Phase 3.

Exit: one reproducible NNEF artifact with a committed numeric fixture and
latency table.

### Phase 2 — `protocol::tract::system_one` prompt compilation and readout

- Port llama.cpp's System One prompt builder: the state, instruction,
  description, and per-question blocks in the exact order and whitespace the
  model was trained with, including the letter table and `READOUT_T`. The port
  is tested by rendering llama.cpp's documented example requests byte-for-byte
  against a golden file.
- `SystemOne` implements `DeciderProtocol` with `Request = CompiledPrompt`
  (token ids plus the candidate letter token ids and the `noul` logit position)
  and `Response = Logits`. `request` compiles; `assemble` applies the readout,
  computes confidence, and runs the shared `system_one` validation.
- Readout calibration comes from artifact metadata: candidate token ids for
  letters and the sigmoid position are read from the NNEF properties or a
  sidecar written by Phase 1. Missing metadata fails as a configuration error.
- Tokenization uses the same `tokenizers` dependency as embeddings; the chat
  template is not rendered with minijinja because System One prompts are fixed,
  not conversational.

Exit: protocol-level tests on committed logits fixtures that produce the same
answers as the llama.cpp fixtures from Phase 1.

### Phase 3 — Provider: `DeciderProviderImpl` on the shared worker

- `TractConfig` gains decision model entries; `DeciderModel::id` selects one the
  same way embedding entries work today. `provider` must be `"tract"`.
- Session management reuses the worker thread: prefill and readout are one job;
  the KV cache lives in the `Engine`, keyed by model, and is reset per request
  because System One requests are independent. No cross-request cache reuse.
- Cancellation follows the embedding contract: the flag is checked before the
  job starts, and a prefill in progress completes and is discarded.
- Errors keep the layering: prompt and readout failures are
  `ProtocolError::Tract(TractProtocolError::SystemOne*)`; artifact, runtime,
  and preparation failures are `ProviderError::Tract`.
- `Provider::list_models` is unchanged; decision entries are explicit.

Exit: `cargo test --test tract` covers choice, score, and noul end-to-end on a
tiny committed fixture model (a single-letter readout over a lookup backbone,
the same technique as the embedding fixture), plus cancellation and shared
handles.

### Phase 4 — Encoder fallback: DeBERTa ONNX

- open-jev-deberta-v3-large-ONNX runs through the existing ONNX loading path
  with a classifier head readout. It exists for hosts where a 4B causal model
  is too heavy, not as a second primary path.
- Letter readout is replaced by the head's option logits; `noul` keeps the
  sigmoid. The protocol's `Response` is already abstract over the source of
  logits, so only `request` differs.

Exit: a second fixture family and a documented statement of which question
types the encoder variant supports.

## Acceptance criteria

- Probabilities within 0.02 of llama.cpp `/v1/systemone` on the committed prompt
  set for h2o-lightning-4b at Q4_K and Q8_0, with identical selections.
- Prefill latency on Metal within 3x of llama.cpp Metal for 512-token prompts,
  measured on the same machine and recorded here.
- `cargo test --no-default-features` unchanged; `--features tract` passes the
  new decider tests; clippy and fmt clean under `--all-features`.
- Public usage from integration tests references only `animist::provider::tract::*`,
  `animist::protocol::tract::*`, and the existing decision types.

## Risks

- **GDN performance** in tract is unpublished; if Metal prefill is more than 3x
  slower than llama.cpp, Phase 3 is re-scoped to CPU-only and the document says
  so.
- **Multimodal wrappers**: h2o-lightning's projector is out of scope; the text
  path must be extracted cleanly at export or the readout positions shift.
- **Artifact hosting**: Animist never downloads; artifacts need a home with
  checksums before Phase 3 can ship. Craft can own acquisition.
- **Readout drift**: llama.cpp's builder changes upstream; the golden-file test
  in Phase 2 is the tripwire, and the pinned upstream commit is recorded with
  the artifact.
