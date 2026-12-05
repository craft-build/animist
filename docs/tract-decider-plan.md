# Plan: tract decider provider

**Goal:** an in-process `provider::tract::Tract` implementation of
`DeciderProviderImpl`, so `choice`, `score`, and `noul` questions run on local
artifacts with the same worker-thread model as the [embedding provider](tract.md)
and no server, network, or detached work. The contract, question types, answer
validation, and ownership of thresholds stay exactly as described in
[decision models](deciders.md).

## Status

Implemented (2026-12-05): `protocol::tract::system_one` compiles prompts and
reads out answers for the openjev, d3, and laya families, and
`provider::tract::Tract` serves them through `DeciderProvider` behind the
`tract` feature. `cargo test --features tract --test tract` runs every family
end to end on hand-encoded ONNX fixtures; see [tract usage](tract.md).

Open: the external Phase 1 below. No real decision model has been exported
yet, so byte-exact prompts and numeric parity against the reference runtimes
are unverified; `format_id` pinning and structural tests are the interim guard.

## Model landscape (verified 2026-12-05)

| Family | Backbone | Prompt structure | Readout | Calibration | Confidence |
|---|---|---|---|---|---|
| openjev | causal LM, text lane | one prompt per question: `{state}\n\nQuestion: {instr}\nOptions:\n[A] key: desc …\n\nAnswer with the letter of the best option only.` | vocab logits at the last row over `A…Z` (≤52/pass) | softmax at `READOUT_T`; noul = two-letter softmax → `logit(p_yes)/NOUL_T + NOUL_BIAS` → sigmoid | TypeSafe: choice `(p_max−1/K)/(1−1/K)`, score `max(0, 1−E|i−mode|/D)` |
| d3 / d3-flash | Qwen3.5, **non-causal** attention | **one prompt per question**: system line + `State:\n…\n\nQuestion:\n…\n\nOptions:\nA: …\n\n{closing}`; null state/instructions allowed | last-row logits over 255 codes `A…Z, AA…JT` (token ids shipped in `decision_config.json`) | softmax at `temperature` (1.0) | normalized entropy `1−H/log k`; canonical legend |
| laya | ModernBERT-large encoder, 512 ctx | one row per question: `[CLS] {type} question: {instr} [SEP] [MASK] opt0 … [SEP] {state} [SEP]`; shared head budget 192 | graph outputs one logit per `[MASK]` (encoder + type embedding + 2 head layers + scorer) | softmax at per-type T `[1.637, 1.251, 1.983]`, buckets take precedence | entropy; noul `max(p, 1−p)` |
| kev (specified, last) | Qwen3.5/3.8 prefill + pointer head | one row per question continuing the shared state; options closed by `<|box_end|>` | last-token hidden · each `<|box_end|>` hidden (halves, scaled dot) | one T from `head.pt` | TypeSafe formulas |

Deferred: h2o-lightning, clef, lev, nimble, pplx-decider, OpenThai, and the
open-jev DeBERTa-v3 encoder (superseded by laya as the encoder family).

References ported: `openjev/openjev` `helper/shim.py` (sha256
`81a22f1b…`; `_readout_once`, `readout`, `_instr`, `_desc`, `answer_*`),
`vllm-sr/d3-flash` `d3_format.py` + `decision_config.json` (`format_id:
d3-code-readout-v1`) and `d3_runtime.py` (score levels, confidence), the `laya`
package (`build_sequence`, `build_head`, `DecisionModel.forward`,
`_decode_answers`), and `github.com/jaredpalmer/kev` for the kev phase.

## Readout protocol

Every target is a prompted classifier with a fixed readout, not a chat model.
Three mechanisms cover the families:

- **Letter logits** (openjev, d3): options or levels are labeled; the
  next-position logits over those labels, divided by the family temperature
  before the softmax, are the per-option probabilities. openjev reads vocabulary
  logits at the first reply position over `A…Z` and `a…z`, at most 52 per
  pass; d3 reads a 255-way code readout at the last row. Temperatures are
  artifact metadata; absent metadata is a configuration error, never a
  default.
- **Marker logits** (laya): the encoder scores one `[MASK]` position per
  option; a softmax at the per-type (or per-bucket) temperature gives the
  probabilities.
- **Pointer readout** (kev, specified only): the head scores each option's
  closing hidden state against the question's decision token.

`noul` questions are two-option reads: openjev calibrates the yes probability
through a sigmoid of its logit, laya and d3 report the probability of the
`true` option. There is no thresholding; the caller owns it. Confidence follows
each family's convention (table above), computed in `assemble` and validated
to `[0, 1]` by the shared `protocol::system_one` answer validation, which the
in-process adapter reuses rather than duplicating.

## Artifact contract

A decision artifact is a directory:

- `readout.json`: a Serde `#[serde(tag = "family", rename_all =
  "snake_case")]` document with one variant per family (`openjev`, `d3`,
  `laya`); unknown fields are ignored so model-repo metadata can be copied
  verbatim. Each variant carries only checkpoint-specific data: `format_id`
  (must equal the implemented layout version), label and marker texts (token
  ids are resolved with the tokenizer at load and must be single tokens),
  temperatures, limits (options, prompt tokens, state budget), and default
  texts. Layout text and control flow live in Rust, keyed by `format_id`; the
  id is the tripwire for drift.
- one graph, `model.onnx` or `model.nnef.tgz` (kev will be the only
  multi-graph family: `backbone` + `head`).
- the `tokenizer.json` named by the configuration entry.

Graph roles are read from the compiled facts at load, never declared by the
user: `input_ids` (+`attention_mask` when present) in; letter families read
`logits` ranked `[B,S,V]` or `[B,V]`; laya takes `marker_pos`, `marker_mask`,
and `qtype` and outputs `logits [B,K]`.

## Phases

### Phase 1 — Artifact pipeline: export and numeric validation (external, user-run)

Per family, cheapest first:

- **laya**: export `DecisionModel.forward` to ONNX (fp32, 421M) with the
  inputs above; parity against the `laya` package; CPU/Metal latency. The
  first real artifact.
- **d3**: nano/edge variants before d3-flash (9B); a torch-to-nnef `qwen3_5`
  handler with **non-causal** attention (verify the handler can disable the
  causal mask; else export an explicit mask input); last-row code logits.
- **openjev**: text lane only; 16,384-token prompts; CC-BY-NC-4.0 weights are
  a user caveat (Animist ships no weights).
- **kev**: backbone hidden states + head graph; 0.8B first; 65,536-token state
  limit rejected, never truncated; shared-state KV reuse is a follow-up.

For each, record the pinned export command, a latency table, and committed
fixture pairs (documented example requests → prompts → answers) so byte-exact
goldens and a 0.02 probability tolerance can be checked against the
references.

Exit: one reproducible artifact per family with a numeric fixture and
latency table; the structural tests here gain byte-exact goldens.

### Phase 2 — `protocol::tract::system_one` (done)

- `SystemOne::new(tokenizer, readout)` resolves label ids, validates limits,
  and keeps per-family constants; `Readout::from_json` parses the sidecar.
- Family modules `openjev.rs`, `d3.rs`, `laya.rs` own the layouts; shared
  math lives in `answer.rs` (temperature softmax, confidence formulas,
  expected score) and Python-compatible text rendering in `text.rs`.
- `SystemOne` implements `DeciderProtocol` with `Request = CompiledPrompts`
  (token ids, attention mask, marker positions per question) and
  `Response = ForwardOutputs` (raw `tract::Tensor`s, one per forward pass).
  `request` reuses the shared System One validation and rejects `files`.

### Phase 3 — Provider: `DeciderProviderImpl` on the shared worker (done)

- `TractConfig::decision_models` maps a model ID to `{ artifact, tokenizer }`;
  `DeciderModel::id` selects one and `provider` must be `"tract"`.
- Loading runs on the worker: sidecar and label tokens are validated before
  any graph loads, then every graph is compiled and cached per model id beside
  the embedding cache.
- One request is one worker job that runs all forward passes: batched rows
  when the batch axis is symbolic, chunked otherwise; left-padded causal rows
  so the last column is the readout position, right-padded encoder rows.
  Without an `attention_mask` input, rows run one per pass so nothing is
  padded. No KV cache, no cross-request state.
- Cancellation, auth no-ops, and error layering follow the embedding contract.
  Usage: `input_tokens` summed over prompts, `output_tokens` = 0.
- `Provider::list_models` is unchanged; decision entries are explicit.

Exit: `cargo test --features tract --test tract` covers choice, score, and
noul end to end per family on hand-encoded fixtures, plus cancellation,
shared handles, configuration errors before graph load, and `files`
rejection.

### Phase 4 — kev (specified, not implemented)

- **Prompt**: one row per question: `<|fim_prefix|>` state, then
  `<|fim_middle|>` instructions and, per option, `<|box_start|>` text
  `<|box_end|>`, closed by `<|fim_suffix|>`. User text is sanitized so it
  cannot produce the delimiter tokens. On the Qwen3.5/3.8 bases every question
  is its own row (the recurrent layers ignore attention masks); position ids
  restart after the state. The state limit is rejected, never truncated.
- **Readout**: the pointer head scores each option's `<|box_end|>` hidden
  state against the `<|fim_suffix|>` hidden state (split in halves, scaled dot
  product); one softmax at the temperature shipped in `head.pt`; the TypeSafe
  confidence formulas.
- **Artifact**: two graphs, `backbone` (hidden states at the option and
  decision positions) and `head`; the only multi-graph family. Shared-state KV
  reuse across rows is a follow-up, not part of the first cut.

## Acceptance criteria

- `cargo test --no-default-features` unchanged; `cargo test --features tract`
  passes the new protocol and provider tests; `--features tract-metal` runs
  the same tests on Apple targets; `cargo clippy --all-targets --all-features
  -- -D warnings` and `cargo fmt --all --check` are clean.
- Every family's prompt builder has a structural test whose expected token ids
  are written independently of the builder; byte-exact goldens against the
  reference runtimes are a Phase 1 exit recorded here.
- Readout tests cover each confidence formula, noul extraction per family,
  score bias, and legend handling with hand-computed expectations.
- Provider tests cover choice/score/noul end to end, cancellation, shared
  handles, configuration errors before graph load, and `files` rejection.
- Public usage from integration tests references only
  `animist::provider::tract::*`, `animist::protocol::tract::*`, and the
  existing decision types.

## Risks

- **Byte-exactness** cannot be checked until Phase 1 runs the references;
  structural tests plus `format_id` pinning are the interim guard.
- **openjev shim toggles**: only the documented defaults are ported
  (`READOUT_INSTR_STYLE` is a sidecar field because every measured serving
  configuration uses `pyrepr`; `PERMS` > 1, `LOOP_BREAK`, the compact and
  page-first layouts, prefix padding, and the image lane are not).
- **d3 non-causal attention**: unverified that torch-to-nnef's Qwen3.5 handler
  can export it; if not, the artifact carries an explicit mask input.
- **laya budgets** shift marker positions if ported loosely; the structural
  test exercises truncation, the option cap, and marker fit.
- **Hand-encoded fixtures** exercise plumbing, not numerics; real-artifact
  parity is Phase 1's exit.
- **Memory**: d3-flash is 9B; laptop users need the nano/edge variants.
