//! Titan and Cohere embedding `InvokeModel` translation and response validation.

use std::num::NonZeroU32;

use async_trait::async_trait;
use bon::Builder;
use serde::{Deserialize, Serialize};
use snafu::{ResultExt, ensure};

use crate::{
    protocol::{EmbeddingProtocol, Result, body::read_body},
    provider::{EmbeddingModel, EmbeddingRequest, EmbeddingResponse, EmbeddingUsage},
};

use super::error;

/// Amazon Titan text embeddings: one input per `InvokeModel` request.
#[derive(crate::Struct!)]
pub struct Titan;

#[derive(crate::Struct!, Serialize)]
#[serde(rename_all = "camelCase")]
struct TitanRequest<'a> {
    input_text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
}

#[derive(crate::Struct!, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TitanResponse {
    embedding: Vec<f32>,
    input_text_token_count: u64,
}

/// Cohere Embed input type, which prefixes task-specific tokens to every text.
#[derive(crate::Enum!, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CohereInputType {
    SearchDocument,
    SearchQuery,
    Classification,
    Clustering,
}

/// Cohere Embed: batched texts with the input type AWS requires.
#[derive(Debug, Clone, Builder)]
#[builder(on(_, into))]
pub struct Cohere {
    pub input_type: CohereInputType,
}

#[derive(Debug, Clone, Serialize)]
struct CohereRequest<'a> {
    texts: &'a [String],
    input_type: CohereInputType,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimension: Option<u32>,
}

#[derive(crate::Struct!, Deserialize)]
struct CohereResponse {
    embeddings: Vec<Vec<f32>>,
}

/// Bedrock reports input tokens here when a model body omits them.
const INPUT_TOKEN_COUNT_HEADER: &str = "x-amzn-bedrock-input-token-count";

#[async_trait]
impl EmbeddingProtocol for Titan {
    type Request = serde_json::Value;
    type Response = reqwest::Response;

    fn request(&self, model: &EmbeddingModel, request: &EmbeddingRequest) -> Result<Self::Request> {
        ensure!(!request.input.is_empty(), error::EmptyEmbeddingInputSnafu);
        ensure!(
            request.input.len() == 1,
            error::UnsupportedEmbeddingBatchSnafu {
                count: request.input.len()
            }
        );
        if let (Some(expected), Some(requested)) = (model.expected_dimensions, request.dimensions) {
            ensure!(
                expected == requested,
                error::EmbeddingDimensionConflictSnafu {
                    expected: expected.get(),
                    requested: requested.get(),
                }
            );
        }
        Ok(serde_json::to_value(TitanRequest {
            input_text: &request.input[0],
            dimensions: request.dimensions.map(NonZeroU32::get),
        })
        .context(error::EncodeEmbeddingsSnafu)?)
    }

    async fn assemble(
        &self,
        response: Self::Response,
        model: &EmbeddingModel,
        request: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        let bytes = read_body(response)
            .await
            .context(error::ReadEmbeddingsSnafu)?;
        let response: TitanResponse =
            serde_json::from_slice(&bytes).context(error::DecodeEmbeddingsSnafu)?;
        let embeddings = vec![response.embedding];
        validate_vectors(&embeddings, model, request)?;
        Ok(EmbeddingResponse::builder()
            .model(model.id.clone())
            .embeddings(embeddings)
            .usage(
                EmbeddingUsage::builder()
                    .input_tokens(response.input_text_token_count)
                    .build(),
            )
            .build())
    }
}

#[async_trait]
impl EmbeddingProtocol for Cohere {
    type Request = serde_json::Value;
    type Response = reqwest::Response;

    fn request(&self, model: &EmbeddingModel, request: &EmbeddingRequest) -> Result<Self::Request> {
        ensure!(!request.input.is_empty(), error::EmptyEmbeddingInputSnafu);
        if let (Some(expected), Some(requested)) = (model.expected_dimensions, request.dimensions) {
            ensure!(
                expected == requested,
                error::EmbeddingDimensionConflictSnafu {
                    expected: expected.get(),
                    requested: requested.get(),
                }
            );
        }
        Ok(serde_json::to_value(CohereRequest {
            texts: &request.input,
            input_type: self.input_type.clone(),
            output_dimension: request.dimensions.map(NonZeroU32::get),
        })
        .context(error::EncodeEmbeddingsSnafu)?)
    }

    async fn assemble(
        &self,
        response: Self::Response,
        model: &EmbeddingModel,
        request: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        // Cohere bodies carry no token count, so usage comes from this header when present.
        let input_tokens = response
            .headers()
            .get(INPUT_TOKEN_COUNT_HEADER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok());
        let bytes = read_body(response)
            .await
            .context(error::ReadEmbeddingsSnafu)?;
        let response: CohereResponse =
            serde_json::from_slice(&bytes).context(error::DecodeEmbeddingsSnafu)?;
        ensure!(
            response.embeddings.len() == request.input.len(),
            error::EmbeddingCountSnafu {
                expected: request.input.len(),
                actual: response.embeddings.len(),
            }
        );
        validate_vectors(&response.embeddings, model, request)?;
        Ok(EmbeddingResponse::builder()
            .model(model.id.clone())
            .embeddings(response.embeddings)
            .maybe_usage(
                input_tokens.map(|input_tokens| {
                    EmbeddingUsage::builder().input_tokens(input_tokens).build()
                }),
            )
            .build())
    }
}

/// Pins every vector to the expected or requested width, else to the first vector's width.
#[expect(clippy::as_conversions, reason = "u32 dimensions fit usize")]
fn validate_vectors(
    vectors: &[Vec<f32>],
    model: &EmbeddingModel,
    request: &EmbeddingRequest,
) -> Result<()> {
    let mut dimensions = model
        .expected_dimensions
        .or(request.dimensions)
        .map(|value| value.get() as usize);
    for (index, vector) in vectors.iter().enumerate() {
        let expected = *dimensions.get_or_insert(vector.len());
        ensure!(
            expected > 0 && vector.len() == expected,
            error::EmbeddingDimensionsSnafu {
                index,
                expected,
                actual: vector.len(),
            }
        );
        ensure!(
            vector.iter().all(|value| value.is_finite()),
            error::NonFiniteEmbeddingSnafu { index }
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "panicking assertions fail the test")]

    use super::*;

    use serde_json::json;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    use crate::protocol::{ProtocolError, bedrock::BedrockProtocolError};

    type Expected = fn(&ProtocolError) -> bool;

    async fn serve(body: &str, headers: &[(&str, &str)]) -> reqwest::Response {
        let body = body.to_owned();
        let headers = headers
            .iter()
            .map(|(name, value)| format!("{name}: {value}\r\n"))
            .collect::<Vec<_>>()
            .concat();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            assert_ne!(socket.read(&mut request).await.unwrap(), 0);
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\n{headers}\r\n",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();
        });
        let response = reqwest::get(format!("http://{address}")).await.unwrap();
        task.await.unwrap();
        response
    }

    fn model(expected_dimensions: Option<NonZeroU32>) -> EmbeddingModel {
        EmbeddingModel::builder()
            .id("embedding-model")
            .provider("fixture")
            .maybe_expected_dimensions(expected_dimensions)
            .build()
    }

    fn request(input: usize) -> EmbeddingRequest {
        EmbeddingRequest::builder()
            .input(
                (0..input)
                    .map(|index| format!("text {index}"))
                    .collect::<Vec<_>>(),
            )
            .build()
    }

    fn cohere() -> Cohere {
        Cohere::builder()
            .input_type(CohereInputType::SearchQuery)
            .build()
    }

    #[test]
    fn titan_requests_carry_one_input_and_only_requested_dimensions() {
        let body = Titan
            .request(&model(None), &request(1))
            .unwrap()
            .to_string();
        assert_eq!(body, r#"{"inputText":"text 0"}"#);
        let single = EmbeddingRequest::builder()
            .input(vec!["text".into()])
            .dimensions(NonZeroU32::new(256).unwrap())
            .build();
        assert_eq!(
            Titan.request(&model(None), &single).unwrap(),
            json!({"inputText": "text", "dimensions": 256})
        );
        assert!(matches!(
            Titan.request(&model(None), &request(2)),
            Err(ProtocolError::Bedrock {
                source: BedrockProtocolError::UnsupportedEmbeddingBatch { count: 2, .. }
            })
        ));
        assert!(matches!(
            Titan.request(&model(None), &request(0)),
            Err(ProtocolError::Bedrock {
                source: BedrockProtocolError::EmptyEmbeddingInput { .. }
            })
        ));
        assert!(matches!(
            Titan.request(&model(NonZeroU32::new(3)), &single),
            Err(ProtocolError::Bedrock {
                source: BedrockProtocolError::EmbeddingDimensionConflict {
                    expected: 3,
                    requested: 256,
                    ..
                }
            })
        ));
    }

    #[tokio::test]
    async fn titan_assembles_the_float_vector_and_body_token_count() {
        let response = serve(
            r#"{"embedding":[1.0,2.0],"inputTextTokenCount":7,"embeddingsByType":{"float":[1.0,2.0],"binary":[3,7]}}"#,
            &[],
        )
        .await;
        let assembled = Titan
            .assemble(response, &model(None), &request(1))
            .await
            .unwrap();
        assert_eq!(assembled.model, "embedding-model");
        assert_eq!(assembled.embeddings, [vec![1.0, 2.0]]);
        let usage = assembled.usage.unwrap();
        assert_eq!(usage.input_tokens, 7);
        assert_eq!(usage.total_tokens, None);
    }

    #[test]
    fn cohere_requests_carry_batched_texts_the_input_type_and_output_dimension() {
        let mut single = request(2);
        single.dimensions = NonZeroU32::new(1024);
        assert_eq!(
            cohere().request(&model(None), &single).unwrap(),
            json!({"texts": ["text 0", "text 1"], "input_type": "search_query", "output_dimension": 1024})
        );
        assert_eq!(
            cohere().request(&model(None), &request(1)).unwrap(),
            json!({"texts": ["text 0"], "input_type": "search_query"})
        );
        assert_eq!(
            serde_json::to_value(CohereInputType::SearchDocument).unwrap(),
            "search_document"
        );
        assert_eq!(
            serde_json::to_value(CohereInputType::Clustering).unwrap(),
            "clustering"
        );
    }

    #[tokio::test]
    async fn cohere_assembles_vectors_in_order_and_reads_header_tokens_when_present() {
        let body = r#"{"embeddings":[[1.0,2.0],[0.5,2.5]],"id":"cohere-id","response_type":"embeddings_floats","texts":["text 0","text 1"]}"#;
        let assembled = cohere()
            .assemble(
                serve(body, &[("x-amzn-bedrock-input-token-count", "9")]).await,
                &model(None),
                &request(2),
            )
            .await
            .unwrap();
        assert_eq!(assembled.model, "embedding-model");
        assert_eq!(assembled.embeddings, [vec![1.0, 2.0], vec![0.5, 2.5]]);
        let usage = assembled.usage.unwrap();
        assert_eq!(usage.input_tokens, 9);
        assert_eq!(usage.total_tokens, None);
        let assembled = cohere()
            .assemble(serve(body, &[]).await, &model(None), &request(2))
            .await
            .unwrap();
        assert!(assembled.usage.is_none());
    }

    #[tokio::test]
    async fn cohere_assemble_rejects_inconsistent_counts_and_dimensions() {
        let cases: Vec<(&str, Option<NonZeroU32>, usize, Expected)> = vec![
            (r#"{"embeddings":[[1.0,2.0]]}"#, None, 2, |error| {
                matches!(
                    error,
                    ProtocolError::Bedrock {
                        source: BedrockProtocolError::EmbeddingCount {
                            expected: 2,
                            actual: 1,
                            ..
                        }
                    }
                )
            }),
            (r#"{"embeddings":[[1.0,2.0],[3.0]]}"#, None, 2, |error| {
                matches!(
                    error,
                    ProtocolError::Bedrock {
                        source: BedrockProtocolError::EmbeddingDimensions {
                            index: 1,
                            expected: 2,
                            actual: 1,
                            ..
                        }
                    }
                )
            }),
            (
                r#"{"embeddings":[[1.0,2.0]]}"#,
                NonZeroU32::new(3),
                1,
                |error| {
                    matches!(
                        error,
                        ProtocolError::Bedrock {
                            source: BedrockProtocolError::EmbeddingDimensions {
                                index: 0,
                                expected: 3,
                                actual: 2,
                                ..
                            }
                        }
                    )
                },
            ),
            (r#"{"embeddings":[[]]}"#, None, 1, |error| {
                matches!(
                    error,
                    ProtocolError::Bedrock {
                        source: BedrockProtocolError::EmbeddingDimensions {
                            index: 0,
                            expected: 0,
                            actual: 0,
                            ..
                        }
                    }
                )
            }),
            (r#"{"embeddings":[[1.0,null]]}"#, None, 1, |error| {
                matches!(
                    error,
                    ProtocolError::Bedrock {
                        source: BedrockProtocolError::DecodeEmbeddings { .. }
                    }
                )
            }),
            (r#"{"message":"ValidationException"}"#, None, 1, |error| {
                matches!(
                    error,
                    ProtocolError::Bedrock {
                        source: BedrockProtocolError::DecodeEmbeddings { .. }
                    }
                )
            }),
        ];
        for (body, expected_dimensions, input, expected) in cases {
            let response = serve(body, &[]).await;
            let error = cohere()
                .assemble(response, &model(expected_dimensions), &request(input))
                .await
                .unwrap_err();
            assert!(expected(&error), "unexpected error for {body}: {error}");
        }
    }

    #[tokio::test]
    async fn titan_assemble_rejects_width_mismatches_and_bodies_without_token_counts() {
        let response = serve(r#"{"embedding":[1.0,2.0],"inputTextTokenCount":1}"#, &[]).await;
        assert!(matches!(
            Titan
                .assemble(response, &model(NonZeroU32::new(3)), &request(1))
                .await
                .unwrap_err(),
            ProtocolError::Bedrock {
                source: BedrockProtocolError::EmbeddingDimensions {
                    index: 0,
                    expected: 3,
                    actual: 2,
                    ..
                }
            }
        ));
        let response = serve(r#"{"embedding":[1.0,2.0]}"#, &[]).await;
        assert!(matches!(
            Titan
                .assemble(response, &model(None), &request(1))
                .await
                .unwrap_err(),
            ProtocolError::Bedrock {
                source: BedrockProtocolError::DecodeEmbeddings { .. }
            }
        ));
    }
}
