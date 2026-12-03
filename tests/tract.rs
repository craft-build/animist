#![cfg(feature = "tract")]
#![expect(clippy::unwrap_used, reason = "panicking assertions fail the test")]

#[path = "support/onnx_fixture.rs"]
mod fixture;

use std::{collections::BTreeMap, num::NonZeroU32, sync::Arc, task::Waker};

use animist::{
    protocol::{
        ProtocolError,
        tract::{Pooling, TractProtocolError},
    },
    provider::{
        EmbeddingModel, EmbeddingProvider, EmbeddingProviderImpl, EmbeddingRequest, ProviderError,
        tract::{Tract, TractConfig, TractError, TractModelConfig, TractRuntime},
    },
};
use fixture::{Dim, Scratch, write_lookup_encoder, write_word_level_tokenizer};
use serde_json::json;

/// One row per vocabulary entry; the padding row is large so unmasked mean
/// pooling would be obvious.
const TABLE: [[f32; 4]; 8] = [
    [9.0, 9.0, 9.0, 9.0],
    [0.25, -0.5, 0.75, -1.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.5, -1.0, 2.0, 0.0],
    [1.5, 0.5, -0.5, 1.0],
    [-2.0, 1.0, 0.25, 0.5],
    [0.0, 0.0, 1.0, -2.0],
];

fn entry(onnx: &std::path::Path, tokenizer: &std::path::Path) -> TractModelConfig {
    TractModelConfig::builder()
        .onnx(onnx)
        .tokenizer(tokenizer)
        .build()
}

/// Writes the dynamic `[batch, sequence]` fixture and its tokenizer.
fn dynamic_fixture(tag: &str) -> (Scratch, TractModelConfig) {
    let dir = Scratch::new(tag);
    let onnx = write_lookup_encoder(
        dir.path(),
        &TABLE,
        Dim::Symbolic("batch"),
        Dim::Symbolic("sequence"),
    );
    let tokenizer = write_word_level_tokenizer(dir.path());
    let config = entry(&onnx, &tokenizer);
    (dir, config)
}

fn provider(runtime: TractRuntime, entries: Vec<(&str, TractModelConfig)>) -> Tract {
    Tract::new(
        TractConfig::builder()
            .runtime(runtime)
            .models(
                entries
                    .into_iter()
                    .map(|(id, entry)| (id.to_owned(), entry))
                    .collect::<BTreeMap<_, _>>(),
            )
            .build(),
    )
}

fn model(id: &str, expected_dimensions: Option<NonZeroU32>) -> EmbeddingModel {
    EmbeddingModel::builder()
        .id(id)
        .provider("tract")
        .maybe_expected_dimensions(expected_dimensions)
        .build()
}

fn request(input: &[&str]) -> EmbeddingRequest {
    EmbeddingRequest::builder()
        .input(
            input
                .iter()
                .map(|text| (*text).to_owned())
                .collect::<Vec<_>>(),
        )
        .build()
}

/// Independent oracle: lowercase, whitespace tokens, truncation, pooling,
/// and normalization recomputed from `TABLE`.
fn expected(text: &str, pooling: Pooling, normalize: bool, limit: usize) -> [f32; 4] {
    let ids = text
        .split_whitespace()
        .map(|word| match word.to_lowercase().as_str() {
            "[pad]" => 0,
            "[unk]" => 1,
            "[cls]" => 2,
            "[sep]" => 3,
            "hello" => 4,
            "world" => 5,
            "tract" => 6,
            "embeds" => 7,
            other => panic!("unexpected fixture token {other}"),
        })
        .take(limit)
        .collect::<Vec<_>>();
    let mut vector = match pooling {
        Pooling::Mean => {
            let mut sum = [0.0_f32; 4];
            for id in &ids {
                for (sum, value) in sum.iter_mut().zip(TABLE[*id]) {
                    *sum += value;
                }
            }
            let count = ids.iter().fold(0.0_f32, |count, _| count + 1.0);
            sum.map(|value| value / count)
        }
        Pooling::Cls => TABLE[ids[0]],
    };
    if normalize {
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

fn assert_close(actual: &[Vec<f32>], expected: Vec<[f32; 4]>) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), 4);
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
        }
    }
}

#[tokio::test]
async fn embeds_padded_batches_with_masked_mean_pooling_and_exact_usage() {
    let (_dir, config) = dynamic_fixture("mean");
    let provider = provider(TractRuntime::Cpu, vec![("lookup", config)]);
    let response = provider
        .embed(
            &model("lookup", None),
            &request(&["Hello world", "tract embeds hello world"]),
        )
        .await
        .unwrap();
    assert_eq!(response.model, "lookup");
    assert_close(
        &response.embeddings,
        vec![
            expected("Hello world", Pooling::Mean, true, 512),
            expected("tract embeds hello world", Pooling::Mean, true, 512),
        ],
    );
    let usage = response.usage.unwrap();
    assert_eq!(usage.input_tokens, 6);
    assert_eq!(usage.total_tokens, None);
    let vectors = response.embeddings;
    for vector in &vectors {
        assert!((vector.iter().map(|value| value * value).sum::<f32>() - 1.0).abs() < 1e-5);
    }
}

#[tokio::test]
async fn cls_pooling_and_unnormalized_output_follow_model_configuration() {
    let (_dir, config) = dynamic_fixture("cls");
    let cls = TractModelConfig::builder()
        .onnx(&config.onnx)
        .tokenizer(&config.tokenizer)
        .pooling(Pooling::Cls)
        .normalize(false)
        .build();
    let mean = TractModelConfig::builder()
        .onnx(&config.onnx)
        .tokenizer(&config.tokenizer)
        .normalize(false)
        .build();
    let provider = provider(TractRuntime::Cpu, vec![("cls", cls), ("mean", mean)]);
    let response = provider
        .embed(
            &model("cls", None),
            &request(&["[CLS] hello world", "[CLS] tract embeds hello"]),
        )
        .await
        .unwrap();
    assert_close(&response.embeddings, vec![TABLE[2], TABLE[2]]);
    let response = provider
        .embed(&model("mean", None), &request(&["hello world"]))
        .await
        .unwrap();
    assert_close(
        &response.embeddings,
        vec![expected("hello world", Pooling::Mean, false, 512)],
    );
}

#[tokio::test]
async fn fixed_shape_exports_pad_truncate_and_run_row_by_row() {
    let dir = Scratch::new("fixed");
    let onnx = write_lookup_encoder(dir.path(), &TABLE, Dim::Fixed(1), Dim::Fixed(4));
    let tokenizer = write_word_level_tokenizer(dir.path());
    let provider = provider(TractRuntime::Cpu, vec![("fixed", entry(&onnx, &tokenizer))]);
    let response = provider
        .embed(
            &model("fixed", Some(NonZeroU32::new(4).unwrap())),
            &request(&["tract embeds hello world hello", "hello"]),
        )
        .await
        .unwrap();
    assert_close(
        &response.embeddings,
        vec![
            expected("tract embeds hello world hello", Pooling::Mean, true, 4),
            expected("hello", Pooling::Mean, true, 4),
        ],
    );
    let usage = response.usage.unwrap();
    assert_eq!(usage.input_tokens, 5);
}

#[tokio::test]
async fn requested_dimensions_fail_before_tokenization_and_width_mismatches_fail() {
    let (_dir, config) = dynamic_fixture("dimensions");
    let provider = provider(TractRuntime::Cpu, vec![("lookup", config)]);
    let resized = EmbeddingRequest::builder()
        .input(vec!["hello".to_owned()])
        .dimensions(NonZeroU32::new(2).unwrap())
        .build();
    assert!(matches!(
        provider.embed(&model("lookup", None), &resized).await,
        Err(ProviderError::Protocol {
            source: ProtocolError::Tract {
                source: TractProtocolError::RequestedDimensionsUnsupported { requested: 2, .. },
            },
        })
    ));
    let sized = request(&["hello"]);
    assert!(matches!(
        provider
            .embed(&model("lookup", NonZeroU32::new(3)), &sized)
            .await,
        Err(ProviderError::Protocol {
            source: ProtocolError::Tract {
                source: TractProtocolError::EmbeddingDimensions {
                    expected: 3,
                    actual: 4,
                    ..
                },
            },
        })
    ));
    assert!(
        provider
            .embed(&model("lookup", NonZeroU32::new(4)), &sized)
            .await
            .is_ok()
    );
    let empty = request(&[]);
    assert!(matches!(
        provider.embed(&model("lookup", None), &empty).await,
        Err(ProviderError::Protocol {
            source: ProtocolError::Tract {
                source: TractProtocolError::EmptyEmbeddingInput { .. },
            },
        })
    ));
}

#[tokio::test]
async fn unknown_models_and_foreign_providers_are_rejected_without_loading() {
    let dir = Scratch::new("unknown");
    let broken = entry(
        &dir.path().join("missing.onnx"),
        &dir.path().join("missing.json"),
    );
    let provider = provider(TractRuntime::Cpu, vec![("broken", broken)]);
    let foreign = EmbeddingModel::builder()
        .id("broken")
        .provider("other")
        .build();
    assert!(matches!(
        provider.embed(&foreign, &request(&["hello"])).await,
        Err(ProviderError::ModelProviderMismatch { expected, actual, .. }) if expected == "tract" && actual == "other"
    ));
    assert!(matches!(
        provider.embed(&model("missing", None), &request(&["hello"])).await,
        Err(ProviderError::Tract {
            source: TractError::UnknownModel { model, .. },
        }) if model == "missing"
    ));
    let error = provider
        .embed(&model("broken", None), &request(&["hello"]))
        .await;
    assert!(matches!(
        error,
        Err(ProviderError::Tract {
            source: TractError::LoadModel { path, .. },
        }) if path.ends_with("missing.onnx")
    ));
}

#[tokio::test]
async fn dropping_the_embed_future_keeps_the_worker_usable() {
    let (_dir, config) = dynamic_fixture("cancel");
    let provider = Arc::new(provider(TractRuntime::Cpu, vec![("lookup", config)]));
    let model = model("lookup", None);
    let request = request(&["hello world", "tract embeds"]);
    // One poll submits the load job to the worker before the future is dropped;
    // the worker then skips it, so the final embed loads the model afresh.
    let mut submitted = Box::pin(provider.embed(&model, &request));
    let _ = submitted
        .as_mut()
        .poll(&mut std::task::Context::from_waker(Waker::noop()));
    drop(submitted);
    let task = tokio::spawn({
        let provider = Arc::clone(&provider);
        let model = model.clone();
        let request = request.clone();
        async move { provider.embed(&model, &request).await }
    });
    // Yield so the task runs until it awaits the worker reply, then cancel it.
    tokio::task::yield_now().await;
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    let response = provider.embed(&model, &request).await.unwrap();
    assert_close(
        &response.embeddings,
        vec![
            expected("hello world", Pooling::Mean, true, 512),
            expected("tract embeds", Pooling::Mean, true, 512),
        ],
    );
}

#[tokio::test]
async fn configuration_round_trips_through_serde_with_documented_defaults() {
    let empty: TractConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(empty, TractConfig::default());
    assert_eq!(empty.runtime, TractRuntime::Auto);
    assert!(empty.models_dir.is_none());
    assert!(empty.models.is_empty());

    let dir = Scratch::new("serde");
    let onnx = write_lookup_encoder(
        dir.path(),
        &TABLE,
        Dim::Symbolic("batch"),
        Dim::Symbolic("sequence"),
    );
    let tokenizer = write_word_level_tokenizer(dir.path());
    let config: TractConfig = serde_json::from_value(json!({
        "models_dir": dir.path(),
        "runtime": "cpu",
        "models": {
            "lookup": {"onnx": "lookup-encoder.onnx", "tokenizer": "tokenizer.json", "max_sequence_length": 2},
            "cls": {"onnx": onnx, "tokenizer": tokenizer, "pooling": "cls", "normalize": false},
        }
    }))
    .unwrap();
    let lookup = &config.models["lookup"];
    assert_eq!(lookup.max_sequence_length, NonZeroU32::new(2).unwrap());
    assert_eq!(lookup.pooling, Pooling::Mean);
    assert!(lookup.normalize);
    assert_eq!(lookup.onnx, std::path::Path::new("lookup-encoder.onnx"));
    let cls = &config.models["cls"];
    assert_eq!(cls.pooling, Pooling::Cls);
    assert!(!cls.normalize);
    assert_eq!(cls.max_sequence_length, NonZeroU32::new(512).unwrap());
    let defaults = TractModelConfig::builder()
        .onnx(&onnx)
        .tokenizer(&tokenizer)
        .build();
    assert_eq!(defaults.max_sequence_length, cls.max_sequence_length);
    assert!(defaults.normalize);
    let restored = serde_json::from_value::<TractConfig>(serde_json::to_value(&config).unwrap());
    assert_eq!(restored.unwrap(), config);
    let serialized = serde_json::to_value(TractConfig::default()).unwrap();
    assert_eq!(
        serialized,
        json!({"models_dir": null, "runtime": "auto", "models": {}})
    );

    let provider = Tract::new(config);
    let response = provider
        .embed(
            &model("lookup", None),
            &request(&["tract embeds hello world"]),
        )
        .await
        .unwrap();
    assert_close(
        &response.embeddings,
        vec![expected("tract embeds hello world", Pooling::Mean, true, 2)],
    );
    let response = provider
        .embed(&model("cls", None), &request(&["[CLS] hello"]))
        .await
        .unwrap();
    assert_close(&response.embeddings, vec![TABLE[2]]);
}

#[tokio::test]
async fn embedding_handles_share_one_provider_arc() {
    let (_dir, config) = dynamic_fixture("shared");
    let concrete: Arc<Tract> = Arc::new(provider(TractRuntime::Cpu, vec![("lookup", config)]));
    let shared: Arc<dyn EmbeddingProviderImpl + Send + Sync> = concrete;
    let embeddings = EmbeddingProvider::from_arc(std::sync::Arc::clone(&shared));
    let model = model("lookup", None);
    let first = embeddings
        .embed(&model, &request(&["hello"]))
        .await
        .unwrap();
    let second = embeddings
        .clone()
        .embed(&model, &request(&["tract"]))
        .await
        .unwrap();
    assert_eq!(embeddings.name(), "tract");
    assert_close(
        &first.embeddings,
        vec![expected("hello", Pooling::Mean, true, 512)],
    );
    assert_close(
        &second.embeddings,
        vec![expected("tract", Pooling::Mean, true, 512)],
    );
}

#[cfg(all(feature = "tract-metal", target_vendor = "apple"))]
#[tokio::test]
async fn auto_runtime_serves_embeddings_on_apple_targets() {
    let (_dir, config) = dynamic_fixture("metal");
    let provider = provider(TractRuntime::Auto, vec![("lookup", config)]);
    let response = provider
        .embed(
            &model("lookup", None),
            &request(&["hello world", "tract embeds hello world"]),
        )
        .await
        .unwrap();
    assert_close(
        &response.embeddings,
        vec![
            expected("hello world", Pooling::Mean, true, 512),
            expected("tract embeds hello world", Pooling::Mean, true, 512),
        ],
    );
}
