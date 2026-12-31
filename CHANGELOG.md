# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0](https://github.com/craft-build/animist/compare/v0.10.1...v0.11.0) - 2026-12-31

### Other

- *(deps)* update dependencies
- *(deps)* [**breaking**] upgrade tokenizers to 1.0

## [0.10.1](https://github.com/craft-build/animist/compare/v0.10.0...v0.10.1) - 2026-12-11

### Fixed

- *(provider)* read oMLX thinking levels from status reasoning_levels

## [0.10.0](https://github.com/craft-build/animist/compare/v0.9.0...v0.10.0) - 2026-12-05

### Added

- *(provider)* [**breaking**] add in-process tract decisions behind the tract feature

### Fixed

- *(bedrock)* scale the Converse test server budget with the body size

## [0.9.0](https://github.com/craft-build/animist/compare/v0.8.3...v0.9.0) - 2026-12-03

### Added

- *(provider)* add in-process tract embeddings behind the tract feature
- *(provider)* [**breaking**] add Amazon Bedrock embeddings through EmbeddingProvider
- [**breaking**] preserve in-stream API error status and retry malformed tool arguments

## [0.8.3](https://github.com/craft-build/animist/compare/v0.8.2...v0.8.3) - 2026-11-18

### Fixed

- *(provider)* read oMLX reasoning efforts from the status payload field

### Other

- *(deps)* update dependencies

## [0.8.2](https://github.com/craft-build/animist/compare/v0.8.1...v0.8.2) - 2026-11-14

### Fixed

- *(provider)* detect oMLX reasoning levels from the models status endpoint

## [0.8.1](https://github.com/craft-build/animist/compare/v0.8.0...v0.8.1) - 2026-11-11

### Added

- *(agent)* add tool metadata and selected child dispatch

## [0.8.0](https://github.com/craft-build/animist/compare/v0.7.0...v0.8.0) - 2026-11-08

### Added

- [**breaking**] expose reasoning_content replay as OpenAI config

### Fixed

- bound provider default clients with connect and read-idle timeouts
- guide Bedrock users to a configurable AWS region

## [0.7.0](https://github.com/craft-build/animist/compare/v0.6.0...v0.7.0) - 2026-10-29

### Added

- [**breaking**] retain tool names on history results
- [**breaking**] add the Bedrock Converse protocol and EventStream assembly
- [**breaking**] discover Bedrock models through the signed control plane
- allow injecting the Bedrock HTTP client
- *(agent)* [**breaking**] turn executor panics into structured tool failures
- *(agent)* [**breaking**] complete tool calls through ToolDecision::Respond
- *(history)* [**breaking**] add bounded incremental change feed
- *(agent)* add direct tool testing harness
- *(agent)* [**breaking**] add concurrent child dispatch via dispatch_all
- *(agent)* [**breaking**] add step_end layer hook for durable step-boundary messages

### Fixed

- [**breaking**] address full-crate review findings
- *(history)* record squashed entries in the change feed
- *(agent)* squash completed tool-result revisions

### Other

- *(deps)* bump dependencies
- *(followups)* record F06 completion
- *(docs)* next followup set

## [0.6.0](https://github.com/craft-build/animist/compare/v0.5.0...v0.6.0) - 2026-10-28

### Added

- *(history)* [**breaking**] preserve at-depth system instructions

## [0.5.0](https://github.com/craft-build/animist/compare/v0.4.0...v0.5.0) - 2026-10-28

### Added

- *(provider)* [**breaking**] add shared sampling controls
- *(agent)* [**breaking**] add bounded conflict-aware tool scheduling
- *(inference)* [**breaking**] retain cancellation-safe partial responses
- *(protocol)* validate prepared conversation replay
- *(tools)* [**breaking**] preserve rich tool results across execution and replay

### Fixed

- [**breaking**] bound HTTP error reads and guard empty score levels

### Other

- *(github)* fix changelog for release-plz
- *(deps)* update dependencies
- [**breaking**] apply whole-crate rust review findings

## [0.4.0](https://github.com/craft-build/animist/compare/v0.3.0...v0.4.0) - 2026-10-27

### Added

- *(agent)* [**breaking**] implement shared agent runtime and typed tools
- *(agent)* initial skeleton for agent module

### Fixed

- *(provider)* reconcile fixtures with runtime model handles

### Other

- add local rebase landing skill

## [0.3.0](https://github.com/craft-build/animist/compare/v0.2.0...v0.3.0) - 2026-10-23

### Added

- *(decider)* add System One protocol and llama.cpp support
- *(embeddings)* add typed providers and OpenAI-compatible adapters
- *(provider)* add Ollama, llama.cpp, and oMLX support
- *(history)* add extensible VCC compaction
- *(history)* [**breaking**] preserve revisions and apply atomic compaction plans
- *(examples)* add manual Bedrock provider test
- *(history)* [**breaking**] implement a history shape and migrate message structs into it

### Other

- fix clippy issues

## [0.2.0](https://github.com/craft-build/animist/compare/v0.1.0...v0.2.0) - 2026-10-22

### Added

- *(bedrock)* add native API provider with AWS SigV4
- *(examples)* add manual provider smoke tests
- *(zai-coding-plan)* add streaming provider
- *(synthetic)* add streaming provider
- *(anthropic)* add provider and Messages protocol
- *(openai)* add provider and streaming protocol adapters
- *(catalog)* load model metadata from models.dev
- *(provider)* complete shared message and request types
- *(provider)* starting structure

### Fixed

- *(sse)* process final events at end of stream
- *(protocol)* reject silent reasoning history loss

### Other

- add project README
- *(github)* add missing permissions
- *(provider)* mark unused constants for now allowed
- *(github)* fix release-plz
- *(deps)* update dependencies
- record provider protocol design and agent guidelines
- *(github)* fix github workflows
- add repository-wide agent guidelines
- setup release plz and ci workflows
