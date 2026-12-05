//! In-process ONNX and NNEF inference on the tract runtime: text embeddings
//! and System One decisions.

mod decision;
mod error;
mod model;
mod worker;

use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroU32,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use async_trait::async_trait;
use bon::Builder;
use serde::{Deserialize, Serialize};
use snafu::{OptionExt, ensure};

use crate::{
    protocol::{
        DeciderProtocol, EmbeddingProtocol,
        tract::{Batch, CompiledPrompts, EncoderOutput, ForwardOutputs},
    },
    provider::{
        DeciderModel, DeciderProviderImpl, DecisionRequest, DecisionResponse, EmbeddingModel,
        EmbeddingProviderImpl, EmbeddingRequest, EmbeddingResponse, Result,
        error as provider_error,
    },
};

pub use crate::protocol::tract::Pooling;
use decision::PreparedDecision;
pub use error::TractError;
use model::Prepared;
use worker::{CancelOnDrop, Worker};

/// Execution backend handed to tract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TractRuntime {
    /// Prefers Metal or CUDA when compiled in, then falls back to CPU.
    #[default]
    Auto,
    /// CPU only, even where a GPU runtime is compiled in.
    Cpu,
    /// Apple Metal; requires the `tract-metal` feature and an Apple target.
    Metal,
    /// NVIDIA CUDA; requires linking tract with a CUDA runtime.
    Cuda,
}

impl TractRuntime {
    fn runtime_name(self) -> &'static str {
        match self {
            Self::Auto => "gpu-or-cpu",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
        }
    }
}

fn default_max_sequence_length() -> NonZeroU32 {
    NonZeroU32::new(512).expect("512 is nonzero")
}

fn default_true() -> bool {
    true
}

/// Artifacts and readout policy for one encoder.
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
#[builder(on(_, into))]
#[serde(rename_all = "snake_case")]
pub struct TractModelConfig {
    /// ONNX export with a `last_hidden_state` output; relative paths resolve
    /// against `TractConfig::models_dir`.
    pub onnx: PathBuf,
    /// Hugging Face `tokenizer.json` for the export.
    pub tokenizer: PathBuf,
    /// Truncation limit applied before padding.
    #[builder(default = default_max_sequence_length())]
    #[serde(default = "default_max_sequence_length")]
    pub max_sequence_length: NonZeroU32,
    /// How per-token hidden states become one vector.
    #[builder(default)]
    #[serde(default)]
    pub pooling: Pooling,
    /// L2-normalize each vector.
    #[builder(default = true)]
    #[serde(default = "default_true")]
    pub normalize: bool,
}

/// Artifacts of one decision model: a directory holding `readout.json` and
/// `model.onnx` (or `model.nnef.tgz`), plus the tokenizer it names.
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
#[builder(on(_, into))]
#[serde(rename_all = "snake_case")]
pub struct TractDecisionModelConfig {
    /// Decision artifact directory; relative paths resolve against
    /// `TractConfig::models_dir`.
    pub artifact: PathBuf,
    /// Hugging Face `tokenizer.json` the sidecar's labels resolve with.
    pub tokenizer: PathBuf,
}

/// Serializable provider policy; artifacts load on first use.
#[derive(crate::StructWithCustomDefault!, PartialEq, Eq, Builder, Serialize, Deserialize)]
#[builder(on(_, into))]
#[serde(default, rename_all = "snake_case")]
pub struct TractConfig {
    /// Base directory for relative artifact paths.
    pub models_dir: Option<PathBuf>,
    /// Execution backend; defaults to the best compiled-in runtime.
    #[builder(default = TractRuntime::Auto)]
    pub runtime: TractRuntime,
    /// Model entries keyed by embedding model ID.
    #[builder(default)]
    pub models: BTreeMap<String, TractModelConfig>,
    /// Artifact entries keyed by decision model ID.
    #[builder(default)]
    pub decision_models: BTreeMap<String, TractDecisionModelConfig>,
}

impl Default for TractConfig {
    fn default() -> Self {
        Self::builder().build()
    }
}

/// In-process embedding and decision provider; one worker thread starts on
/// first use and serves one job at a time.
#[derive(Debug)]
pub struct Tract {
    config: TractConfig,
    worker: Mutex<Option<Worker>>,
    prepared: Mutex<HashMap<String, Arc<Prepared>>>,
    decisions: Mutex<HashMap<String, Arc<PreparedDecision>>>,
}

impl Tract {
    /// Binds the provider to its settings; the worker thread starts on first use.
    #[must_use]
    pub fn new(config: TractConfig) -> Self {
        Self {
            config,
            worker: Mutex::new(None),
            prepared: Mutex::new(HashMap::new()),
            decisions: Mutex::new(HashMap::new()),
        }
    }

    fn worker(&self) -> Result<Worker> {
        let mut slot = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(worker) = slot.as_ref() {
            return Ok(worker.clone());
        }
        let worker = Worker::spawn(self.config.runtime.runtime_name())?;
        *slot = Some(worker.clone());
        Ok(worker)
    }

    fn prepared(&self) -> MutexGuard<'_, HashMap<String, Arc<Prepared>>> {
        self.prepared.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn prepare(&self, model: &str, entry: &TractModelConfig) -> Result<Arc<Prepared>> {
        if let Some(prepared) = self.prepared().get(model) {
            return Ok(Arc::clone(prepared));
        }
        let entry = entry.clone();
        let models_dir = self.config.models_dir.clone();
        let model_id = model.to_owned();
        let prepared = self
            .worker()?
            .submit(CancelOnDrop::new(), move |engine| {
                model::load(&model_id, &entry, models_dir.as_deref(), engine.runtime()?)
            })
            .await?;
        let mut prepared_map = self.prepared();
        Ok(Arc::clone(
            prepared_map
                .entry(model.to_owned())
                .or_insert_with(|| Arc::new(prepared)),
        ))
    }

    async fn encode(
        &self,
        prepared: &Arc<Prepared>,
        model: &str,
        batch: Batch,
    ) -> Result<EncoderOutput> {
        let prepared = Arc::clone(prepared);
        let model_id = model.to_owned();
        self.worker()?
            .submit(CancelOnDrop::new(), move |_engine| {
                model::run(&prepared, &model_id, &batch)
            })
            .await
    }

    async fn prepare_decision(
        &self,
        model: &str,
        entry: &TractDecisionModelConfig,
    ) -> Result<Arc<PreparedDecision>> {
        if let Some(prepared) = self
            .decisions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(model)
        {
            return Ok(Arc::clone(prepared));
        }
        let entry = entry.clone();
        let models_dir = self.config.models_dir.clone();
        let model_id = model.to_owned();
        let prepared = self
            .worker()?
            .submit(CancelOnDrop::new(), move |engine| {
                decision::load(&model_id, &entry, models_dir.as_deref(), engine.runtime()?)
            })
            .await?;
        let mut decisions = self
            .decisions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(
            decisions
                .entry(model.to_owned())
                .or_insert_with(|| Arc::new(prepared)),
        ))
    }

    async fn forward(
        &self,
        prepared: &Arc<PreparedDecision>,
        model: &str,
        prompts: CompiledPrompts,
    ) -> Result<ForwardOutputs> {
        let prepared = Arc::clone(prepared);
        let model_id = model.to_owned();
        self.worker()?
            .submit(CancelOnDrop::new(), move |_engine| {
                decision::run(&prepared, &model_id, prompts)
            })
            .await
    }
}

#[async_trait]
impl EmbeddingProviderImpl for Tract {
    fn name(&self) -> &'static str {
        "tract"
    }

    async fn embed(
        &self,
        model: &EmbeddingModel,
        request: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        ensure!(
            model.provider == EmbeddingProviderImpl::name(self),
            provider_error::ModelProviderMismatchSnafu {
                expected: EmbeddingProviderImpl::name(self),
                actual: &model.provider,
            }
        );
        let entry = self
            .config
            .models
            .get(&model.id)
            .context(error::UnknownModelSnafu { model: &model.id })?;
        let prepared = self.prepare(&model.id, entry).await?;
        let batch = prepared.protocol.request(model, request)?;
        let output = self.encode(&prepared, &model.id, batch).await?;
        Ok(prepared.protocol.assemble(output, model, request).await?)
    }

    async fn refresh_auth(&self) -> Result<()> {
        Ok(())
    }

    async fn reload_auth(&self) -> Result<()> {
        Ok(())
    }
}

#[async_trait]
impl DeciderProviderImpl for Tract {
    fn name(&self) -> &'static str {
        "tract"
    }

    async fn decide(
        &self,
        model: &DeciderModel,
        request: &DecisionRequest,
    ) -> Result<DecisionResponse> {
        ensure!(
            model.provider == DeciderProviderImpl::name(self),
            provider_error::ModelProviderMismatchSnafu {
                expected: DeciderProviderImpl::name(self),
                actual: &model.provider,
            }
        );
        let entry = self
            .config
            .decision_models
            .get(&model.id)
            .context(error::UnknownModelSnafu { model: &model.id })?;
        let prepared = self.prepare_decision(&model.id, entry).await?;
        let prompts = prepared.protocol.request(model, request)?;
        let outputs = self.forward(&prepared, &model.id, prompts).await?;
        Ok(prepared.protocol.assemble(outputs, request).await?)
    }

    async fn refresh_auth(&self) -> Result<()> {
        Ok(())
    }

    async fn reload_auth(&self) -> Result<()> {
        Ok(())
    }
}
