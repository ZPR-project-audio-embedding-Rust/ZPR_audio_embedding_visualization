use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectionMethod {
    #[default]
    Umap,
    Tsne,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingPoint {
    pub id: Uuid,
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub has_audio: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity_score: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceResponse {
    pub points: Vec<EmbeddingPoint>,
    pub method: ProjectionMethod,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchRequest {
    pub query: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ProjectRequest {
    pub method: ProjectionMethod,
    pub n_neighbors: Option<usize>,
    pub perplexity: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportedEmbedding {
    pub name: String,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: String,
}

impl ErrorResponse {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            error: message.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_minimal_project_request_with_defaults() {
        let json = r#"{"method": "tsne"}"#;
        let req: ProjectRequest = serde_json::from_str(json).unwrap();

        assert_eq!(req.method, ProjectionMethod::Tsne);
        assert!(req.n_neighbors.is_none());
        assert!(req.perplexity.is_none());
    }

    #[test]
    fn serializes_embedding_point_in_camel_case_and_skips_none_score() {
        let point = EmbeddingPoint {
            id: Uuid::nil(),
            name: "track.wav".to_string(),
            x: 0.5,
            y: -1.25,
            has_audio: true,
            similarity_score: None,
        };

        let json = serde_json::to_string(&point).unwrap();
        assert!(json.contains(r#""hasAudio":true"#));
        assert!(!json.contains("similarityScore"));
    }
}
