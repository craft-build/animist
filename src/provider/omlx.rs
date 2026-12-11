//! oMLX authentication, discovery, and Chat Completions policy.

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use async_trait::async_trait;
use bon::Builder;
use flume::Sender;
use reqwest::header::AUTHORIZATION;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use snafu::{ResultExt, ensure};

use super::credential::ApiKey;
use super::http::{default_client, ensure_success};
use super::{
    Effort, EmbeddingModel, EmbeddingProviderImpl, EmbeddingRequest, EmbeddingResponse, Message,
    Model, ModelInfo, ProviderEvent, ProviderImpl, RequestOptions, Result, StreamResponse,
    Thinking, ThinkingConfig, Tool, error,
};
use crate::protocol::{
    EmbeddingProtocol, Protocol, ProtocolInput,
    openai::{ChatCompletions, ChatTokenLimit, OpenAiOptions},
};

/// Serializable oMLX settings; credentials are never serialized.
#[derive(crate::StructNoDebug!, PartialEq, Builder, Serialize, Deserialize)]
#[builder(on(_, into))]
#[serde(default, rename_all = "snake_case")]
#[expect(missing_debug_implementations, reason = "credential-bearing type; Debug omitted by policy")]
pub struct OmlxConfig {
    /// API root prepended to request paths.
    #[builder(default = "http://localhost:8000/v1".to_owned())]
    pub base_url: String,
    /// Explicit key; `None` reads `api_key_env` or runs unauthenticated.
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Only read when configured; missing or empty values are errors.
    pub api_key_env: Option<String>,
    /// Optional metadata for models returned by the server.
    pub catalog: Option<crate::catalog::ProviderCatalog>,
}

impl Default for OmlxConfig {
    fn default() -> Self {
        Self::builder().build()
    }
}

/// Local oMLX provider with optional bearer authentication.
#[expect(
    missing_debug_implementations,
    reason = "credential-bearing type; Debug omitted by policy"
)]
pub struct Omlx {
    config: OmlxConfig,
    client: reqwest::Client,
    key: Option<ApiKey>,
}

impl Omlx {
    /// Resolves credentials and binds the provider to its settings.
    pub fn new(mut config: OmlxConfig) -> Result<Self> {
        let key = ApiKey::optional(
            config.api_key.take(),
            config.api_key_env.as_deref(),
            "Bearer ",
        )?;
        Ok(Self {
            config,
            client: default_client(),
            key,
        })
    }

    /// Replaces the runtime HTTP client without changing serializable settings;
    /// the injected client owns its timeout policy.
    #[must_use]
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.client = client;
        self
    }

    async fn send(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<reqwest::Response> {
        let mut request = self.client.request(
            method,
            format!("{}/{}", self.config.base_url.trim_end_matches('/'), path),
        );
        if let Some(key) = &self.key {
            request = request.header(AUTHORIZATION, key.header().await);
        }
        if let Some(body) = body {
            request = request
                .header(
                    "Accept",
                    if path == "chat/completions" {
                        "text/event-stream"
                    } else {
                        "application/json"
                    },
                )
                .json(&body);
        }
        ensure_success(request.send().await.context(error::TransportSnafu)?).await
    }

    /// Per-model thinking metadata gathered from the oMLX status extension.
    /// The query is best-effort: servers or proxies without the endpoint, and
    /// malformed payloads, leave catalog metadata untouched.
    async fn reported_thinking(&self) -> BTreeMap<String, Thinking> {
        let Ok(response) = self.send(reqwest::Method::GET, "models/status", None).await else {
            return BTreeMap::new();
        };
        let Ok(bytes) = crate::protocol::body::read_body(response).await else {
            return BTreeMap::new();
        };
        let Ok(statuses) = serde_json::from_slice::<ModelStatuses>(&bytes) else {
            return BTreeMap::new();
        };
        let mut reported = BTreeMap::new();
        for model in statuses.models {
            let Some(thinking) = model.reported_thinking() else {
                continue;
            };
            if let Some(alias) = &model.model_alias {
                reported.insert(alias.clone(), thinking.clone());
            }
            reported.insert(model.id, thinking);
        }
        reported
    }
}

#[async_trait]
impl ProviderImpl for Omlx {
    fn name(&self) -> &'static str {
        "omlx"
    }

    async fn stream_message(
        &self,
        model: &Model,
        messages: &[Message],
        system: &str,
        tools: &[Tool],
        event_tx: &Sender<ProviderEvent>,
        options: RequestOptions,
    ) -> Result<StreamResponse> {
        ensure!(
            model.provider.name() == ProviderImpl::name(self),
            error::ModelProviderMismatchSnafu {
                expected: ProviderImpl::name(self),
                actual: model.provider.name(),
            }
        );
        ensure!(
            !options.fast && model.overrides.fast != Some(true),
            error::FastModeUnsupportedSnafu {
                provider: ProviderImpl::name(self)
            }
        );
        let thinking = &model.info.features.thinking;
        let supported = model.thinking_supported();
        let required = model.thinking_required();
        let (enabled, budget, effort) = match &options.thinking {
            ThinkingConfig::Off if required => return error::ReasoningRequiredSnafu.fail(),
            ThinkingConfig::Off => (Some(false), Some(0), None),
            ThinkingConfig::Adaptive => (None, None, None),
            ThinkingConfig::Effort(Effort::Adaptive) if supported => (None, None, None),
            ThinkingConfig::Effort(effort) if supported && thinking.efforts.contains(effort) => {
                (Some(true), None, effort.openai_wire())
            }
            ThinkingConfig::Effort(effort) => {
                return error::UnsupportedReasoningEffortSnafu {
                    effort: effort.clone(),
                }
                .fail();
            }
            ThinkingConfig::Budget(tokens) => {
                ensure!(
                    supported,
                    error::ThinkingUnsupportedSnafu { model: &model.id }
                );
                (Some(true), Some(*tokens), None)
            }
        };
        if let Some(limit) = options
            .max_output_tokens
            .or(model.info.config.max_output_tokens)
        {
            ensure!(limit > 0, error::ZeroOutputTokenLimitSnafu);
        }
        let protocol_options = OpenAiOptions::builder()
            .maybe_reasoning_effort(effort)
            .maybe_chat_enable_thinking(enabled)
            .maybe_chat_thinking_budget(budget)
            .replay_reasoning_content(true)
            .chat_token_limit(ChatTokenLimit::MaxTokens)
            .build();
        let input = ProtocolInput::builder()
            .model(model)
            .messages(messages)
            .system(system)
            .tools(tools)
            .options(&options)
            .build();
        let body = ChatCompletions.request(input, &protocol_options)?;
        let response = self
            .send(reqwest::Method::POST, "chat/completions", Some(body))
            .await?;
        Ok(ChatCompletions.assemble(response, event_tx).await?)
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let response = self.send(reqwest::Method::GET, "models", None).await?;
        let bytes = crate::protocol::body::read_body(response).await?;
        let models: Models =
            serde_json::from_slice(&bytes).context(error::DecodeOmlxModelsSnafu)?;
        let reported = if models.data.is_empty() {
            BTreeMap::new()
        } else {
            self.reported_thinking().await
        };
        Ok(models
            .data
            .into_iter()
            .map(|model| {
                let mut info = self
                    .config
                    .catalog
                    .as_ref()
                    .and_then(|catalog| catalog.models.get(&model.id))
                    .map(|model| model.info.clone())
                    .unwrap_or_default();
                if let Some(thinking) = reported.get(&model.id) {
                    info.features.thinking = thinking.clone();
                }
                info.ids = vec![model.id];
                if let Some(context_window) = model.max_model_len {
                    info.config.context_window = Some(context_window.get());
                }
                info
            })
            .collect())
    }

    async fn refresh_auth(&self) -> Result<()> {
        Ok(())
    }

    async fn reload_auth(&self) -> Result<()> {
        if let Some(key) = &self.key {
            key.reload().await?;
        }
        Ok(())
    }
}

#[async_trait]
impl EmbeddingProviderImpl for Omlx {
    fn name(&self) -> &'static str {
        "omlx"
    }

    async fn embed(
        &self,
        model: &EmbeddingModel,
        request: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        ensure!(
            model.provider == EmbeddingProviderImpl::name(self),
            error::ModelProviderMismatchSnafu {
                expected: EmbeddingProviderImpl::name(self),
                actual: &model.provider,
            }
        );
        let protocol = crate::protocol::openai::Embeddings;
        let body = protocol.request(model, request)?;
        let response = self
            .send(reqwest::Method::POST, "embeddings", Some(body))
            .await?;
        Ok(protocol.assemble(response, model, request).await?)
    }

    async fn refresh_auth(&self) -> Result<()> {
        ProviderImpl::refresh_auth(self).await
    }

    async fn reload_auth(&self) -> Result<()> {
        ProviderImpl::reload_auth(self).await
    }
}

#[derive(crate::Struct!, Deserialize)]
struct Models {
    data: Vec<SourceModel>,
}

#[derive(crate::Struct!, Deserialize)]
struct SourceModel {
    id: String,
    max_model_len: Option<NonZeroU32>,
}

/// `GET /v1/models/status` payload; some oMLX builds key the list `data`.
#[derive(crate::Struct!, Deserialize)]
struct ModelStatuses {
    #[serde(default, alias = "data")]
    models: Vec<SourceStatusModel>,
}

#[derive(crate::Struct!, Deserialize)]
struct SourceStatusModel {
    id: String,
    #[serde(default)]
    model_alias: Option<String>,
    /// Chat reasoning stops reported by oMLX 0.8+, e.g. `["off", "low", "xhigh"]`.
    #[serde(default)]
    reasoning_levels: Option<Vec<String>>,
    /// Template-detected efforts; the only report on servers before 0.8.
    #[serde(default)]
    reasoning_efforts: Option<Vec<String>>,
}

impl SourceStatusModel {
    /// Maps reported reasoning levels onto catalog thinking metadata; an
    /// absent report keeps catalog metadata instead of clearing it.
    fn reported_thinking(&self) -> Option<Thinking> {
        let levels = self
            .reasoning_levels
            .as_ref()
            .or(self.reasoning_efforts.as_ref())?;
        let mut supported = false;
        let mut efforts = Vec::new();
        for level in levels {
            let effort = match level.as_str() {
                "off" => {
                    supported = true;
                    None
                }
                "on" | "auto" => Some(Effort::Adaptive),
                "minimal" => Some(Effort::Minimal),
                "low" => Some(Effort::Low),
                "medium" => Some(Effort::Medium),
                "high" => Some(Effort::High),
                "xhigh" => Some(Effort::XHigh),
                "max" => Some(Effort::Max),
                _ => None,
            };
            supported |= effort.is_some();
            if let Some(effort) = effort
                && !efforts.contains(&effort)
            {
                efforts.push(effort);
            }
        }
        Some(
            Thinking::builder()
                .supported(supported)
                .required(false)
                .efforts(efforts)
                .build(),
        )
    }
}
