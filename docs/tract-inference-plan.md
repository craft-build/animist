# Plan: tract chat inference provider

**Goal:** an in-process `provider::tract::Tract` implementation of
`ProviderImpl` (`protocol::Protocol`) for causal language models, so streaming
chat, tool calls, and thinking run on local NNEF artifacts with the same
worker-thread model as the [embedding provider](tract.md). The public
`Provider` handle, `ProviderEvent`s, `RequestOptions`, and cancellation
semantics stay unchanged; only the transport becomes a forward pass.

## Status

Not started. Blocked on Phase 1 artifacts and on the
[decider plan's](tract-decider-plan.md) Phase 1 latency numbers for GDN
backbones in tract.

## What tract provides, and what Animist builds

tract already owns the hard numerical parts; Animist must not re-implement
any of them and must not duplicate what the shared protocol layer already
validates.

| tract provides | Animist builds |
| --- | --- |
| KV cache management, including quantized KV caches | Chat-template rendering via `minijinja` from the artifact's `tokenizer_config.json` / `chat_template.jinja` |
| Speculative decoding with draft models | Tool-call parsing (name, id, raw arguments) and `ContentComplete` checkpoints |
| Mixture-of-experts dispatch and GDN (Qwen3.5) layers | Thinking segmentation: reasoning deltas versus answer text, per model family |
| ggml block quantization (`Q4_K_M`, `Q8_0`, ...) loaded from NNEF | Stop strings (in addition to stop token ids), penalty mapping from `RequestOptions` |
| Session state per `Runnable` (`spawn_state`, symbol resolution) | Cancellation checkpoints between decode steps, so the cancel flag is honored mid-generation |
| Metal, CUDA, and CPU runtimes through one `Runtime` | `Provider::list_models` from configured entries and artifact metadata |

Everything in the right column is policy, which belongs in the protocol and
provider layers exactly as it does for HTTP adapters.

## Phases

### Phase 1 — NNEF artifact pipeline for one family

- Export Qwen3 1.7B with `torch-to-nnef` to the `q40ef16` quantization scheme
  (4-bit weights, 16-bit embeddings) as the reference artifact; record the
  export command, commit, and environment alongside it.
- Ship the tokenizer (`tokenizer.json`), chat template, stop token ids, and
  thinking tags as artifact metadata so the provider reads policy instead of
  guessing it from names.
- Validate token-by-token against llama.cpp for greedy decoding on a fixed
  prompt set: identical token ids for the first 64 tokens of every prompt.
  Record throughput for 128-token prefill and 256-token decode on CPU and
  Metal as the gate for Phase 4.

Exit: one reproducible artifact, a committed numeric fixture, a latency table.

### Phase 2 — `protocol::tract::chat` with the token loop inside `assemble`

- `Chat` implements `protocol::Protocol`. `request` renders the chat template
  from `ProtocolInput` (messages, system preamble, tools, options) into token
  ids plus decoding policy; `assemble` owns the decode loop and emits
  `ProviderEvent`s through the event sender as tokens arrive, finishing with
  the assembled `StreamResponse`.
- The loop runs on the worker thread as one job; events flow to the async side
  over a bounded channel so the event-channel backpressure contract and
  `InferenceExchange` keep working unchanged.
- Cancellation checkpoints: the loop checks the cancel flag between decode
  steps. Unlike embeddings, generation is interruptible, so partial
  `ContentComplete` checkpoints must be emitted under the existing
  cancellation-safe partial results rules.
- Thinking segmentation, tool-call parsing, and stop strings are ported from
  the Chat Completions semantics that llama.cpp already serves, with the same
  validation (`malformed_tool_arguments`, unsigned reasoning rules) reused
  rather than re-specified.

Exit: protocol tests on committed logits fixtures that produce the same
events as the llama.cpp Chat Completions fixtures for the same prompts.

### Phase 3 — `Provider::list_models` and provider policy

- `TractConfig` gains chat model entries with context length, stop policy, and
  template metadata. `list_models` reports them with capabilities read from
  artifact metadata; nothing is inferred from names.
- Sampling controls map from `RequestOptions` onto the artifact's sampler:
  temperature, top-p, penalties, and stop sequences, with the same
  finite-value validation as the HTTP adapters.
- Thinking controls follow the model family's tags; `ThinkingConfig::Off`
  suppresses reasoning deltas, `Adaptive` defers to the template default.
- `Model::provider` is `"tract"`; `refresh_auth`/`reload_auth` remain no-ops.

Exit: `cargo test --test tract` covers a streaming round trip on a tiny
committed fixture model, cancellation mid-generation, tool calls, and
`list_models`.

### Phase 4 — Metal and CUDA numbers gate

- Record prefill and decode throughput for the Phase 1 artifact on CPU, Metal,
  and (where a CUDA runtime is linked) CUDA. The `tract-metal` feature stays
  opt-in; the CUDA runtime stays accepted in configuration and uncompiled by
  default until this phase produces numbers.

Exit: a throughput table in this document and a recommendation of which
artifacts are practical per runtime.

## Acceptance criteria

- Greedy decoding matches llama.cpp token-for-token for 64 tokens on the
  committed prompt set.
- Streaming events, tool calls, and partial-result checkpoints pass the
  existing `partial_response`, `rich_tool_results`, and `tool_harness` style
  tests adapted to the in-process provider.
- `cargo test --no-default-features` unchanged; `--features tract` passes the
  new chat tests; clippy and fmt clean under `--all-features`.
- Public usage from integration tests references only `animist::provider::tract::*`
  and `animist::protocol::tract::*`.

## Risks

- **Export pipeline ownership**: `torch-to-nnef` must track upstream model
  changes; a pinned upstream commit per artifact is mandatory, and drift shows
  up as failing numeric fixtures.
- **No cross-request batching**: one worker, one job at a time; concurrent
  requests queue. Acceptable for a desktop harness, not for a server; the
  document must say so.
- **Memory**: a 1.7B `q40ef16` artifact plus KV cache sets the floor; the
  provider reports the configured context length so applications can bound it.
- **Decode latency on CPU** may be impractical; Phase 1's table decides whether
  CPU is a supported runtime or a development aid.
