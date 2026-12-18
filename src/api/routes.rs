use crate::{
    api::dto::{ErrorResponse, ImportedEmbedding, SearchRequest, WorkspaceResponse},
    embedder::{Embedding, InvalidAudio, l2_normalize},
    state::{AppState, TrackEntry},
};
use axum::{
    Json,
    body::Bytes,
    extract::{
        Multipart, Path, State,
        multipart::MultipartRejection,
        rejection::{JsonRejection, PathRejection},
    },
    http::{HeaderMap, StatusCode, header},
    response::{Html, IntoResponse, Response},
};
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug)]
pub struct ApiError(pub StatusCode, pub String);

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self(StatusCode::NOT_FOUND, msg.into())
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, msg.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(ErrorResponse::new(self.1))).into_response()
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        Self(rejection.status(), rejection.body_text())
    }
}

impl From<PathRejection> for ApiError {
    fn from(rejection: PathRejection) -> Self {
        Self(rejection.status(), rejection.body_text())
    }
}

impl From<MultipartRejection> for ApiError {
    fn from(rejection: MultipartRejection) -> Self {
        Self(rejection.status(), rejection.body_text())
    }
}

pub async fn index() -> Html<&'static str> {
    Html(include_str!("../../static/index.html"))
}

pub async fn health() -> &'static str {
    "ok"
}

pub async fn upload_audio(
    State(state): State<AppState>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<WorkspaceResponse>, ApiError> {
    let mut multipart = multipart?;
    let mut uploaded_files: Vec<(String, Option<String>, Bytes)> = Vec::new();

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        ApiError(
            e.status(),
            format!("Invalid multipart payload: {}", e.body_text()),
        )
    })? {
        let Some(file_name) = field.file_name().map(str::to_owned) else {
            continue;
        };
        let content_type = field
            .content_type()
            .filter(|ct| ct.starts_with("audio/"))
            .map(str::to_owned);
        let bytes = field.bytes().await.map_err(|e| {
            ApiError(
                e.status(),
                format!("Failed to read uploaded file: {}", e.body_text()),
            )
        })?;

        if !bytes.is_empty() {
            uploaded_files.push((file_name, content_type, bytes));
        }
    }

    if uploaded_files.is_empty() {
        return Err(ApiError::bad_request("No non-empty audio files provided"));
    }

    let mut new_entries = Vec::with_capacity(uploaded_files.len());

    for (name, content_type, bytes) in uploaded_files {
        let embedder = Arc::clone(&state.embedder);
        let task_name = name.clone();

        let (bytes, embedding) = tokio::task::spawn_blocking(move || {
            let emb = embedder.embed_audio(&bytes)?;
            Ok::<_, anyhow::Error>((bytes, emb))
        })
        .await
        .map_err(|e| ApiError::internal(format!("Audio embedding task panicked: {e}")))?
        .map_err(|e| {
            let message = format!("Failed to embed '{task_name}': {e:#}");
            if e.downcast_ref::<InvalidAudio>().is_some() {
                ApiError::bad_request(message)
            } else {
                ApiError::internal(message)
            }
        })?;

        if embedding.len() != state.embedder.dim() {
            return Err(ApiError::internal(format!(
                "Embedding of '{name}' has an unexpected dimension"
            )));
        }

        new_entries.push(TrackEntry {
            id: Uuid::new_v4(),
            name,
            embedding,
            x: 0.0,
            y: 0.0,
            audio_bytes: Some(bytes),
            content_type,
        });
    }

    let mut workspace = state
        .workspace
        .write()
        .map_err(|_| ApiError::internal("Workspace lock poisoned"))?;
    workspace.tracks.extend(new_entries);
    workspace.recompute_layout();

    Ok(Json(workspace.to_response(None)))
}

pub async fn import_embeddings(
    State(state): State<AppState>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<WorkspaceResponse>, ApiError> {
    let mut multipart = multipart?;
    let expected_dim = state.embedder.dim();
    let mut imported_entries = Vec::new();

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        ApiError(
            e.status(),
            format!("Invalid multipart payload: {}", e.body_text()),
        )
    })? {
        if field.file_name().is_none() {
            continue;
        }

        let bytes = field.bytes().await.map_err(|e| {
            ApiError(
                e.status(),
                format!("Failed to read file: {}", e.body_text()),
            )
        })?;

        if bytes.is_empty() {
            continue;
        }

        let records: Vec<ImportedEmbedding> = serde_json::from_slice(&bytes)
            .map_err(|e| ApiError::bad_request(format!("Invalid embeddings JSON: {e}")))?;

        for record in records {
            if record.embedding.len() != expected_dim {
                return Err(ApiError::bad_request(format!(
                    "Embedding '{}' has dim {}, expected {}",
                    record.name,
                    record.embedding.len(),
                    expected_dim
                )));
            }

            if !record.embedding.iter().all(|v| v.is_finite()) {
                return Err(ApiError::bad_request(format!(
                    "Embedding '{}' contains NaN or infinite values",
                    record.name
                )));
            }

            imported_entries.push(TrackEntry {
                id: Uuid::new_v4(),
                name: record.name,
                embedding: l2_normalize(Embedding::from_vec(record.embedding)),
                x: 0.0,
                y: 0.0,
                audio_bytes: None,
                content_type: None,
            });
        }
    }

    if imported_entries.is_empty() {
        return Err(ApiError::bad_request(
            "No embeddings found in uploaded data",
        ));
    }

    let mut workspace = state
        .workspace
        .write()
        .map_err(|_| ApiError::internal("Workspace lock poisoned"))?;
    workspace.tracks.extend(imported_entries);
    workspace.recompute_layout();

    Ok(Json(workspace.to_response(None)))
}

pub async fn delete_embedding(
    State(state): State<AppState>,
    id: Result<Path<Uuid>, PathRejection>,
) -> Result<Json<WorkspaceResponse>, ApiError> {
    let Path(id) = id?;
    let mut workspace = state
        .workspace
        .write()
        .map_err(|_| ApiError::internal("Workspace lock poisoned"))?;

    let pos = workspace
        .tracks
        .iter()
        .position(|t| t.id == id)
        .ok_or_else(|| ApiError::not_found(format!("Track with id {id} not found")))?;

    workspace.tracks.remove(pos);
    workspace.recompute_layout();

    Ok(Json(workspace.to_response(None)))
}

pub async fn search_by_text(
    State(state): State<AppState>,
    request: Result<Json<SearchRequest>, JsonRejection>,
) -> Result<Json<WorkspaceResponse>, ApiError> {
    let Json(req) = request?;
    if req.query.trim().is_empty() {
        return Err(ApiError::bad_request("Search query cannot be empty"));
    }

    let embedder = Arc::clone(&state.embedder);
    let query = req.query;

    let query_embedding = tokio::task::spawn_blocking(move || embedder.embed_text(&query))
        .await
        .map_err(|e| ApiError::internal(format!("Text embedding task panicked: {e}")))?
        .map_err(|e| ApiError::internal(format!("Text embedding failed: {e}")))?;

    if query_embedding.len() != state.embedder.dim() {
        return Err(ApiError::internal(
            "Text embedding has an unexpected dimension",
        ));
    }

    let workspace = state
        .workspace
        .read()
        .map_err(|_| ApiError::internal("Workspace lock poisoned"))?;

    let scores: Vec<f32> = workspace
        .tracks
        .iter()
        .map(|track| track.embedding.dot(&query_embedding))
        .collect();

    Ok(Json(workspace.to_response(Some(&scores))))
}

pub async fn reproject_workspace() -> ApiError {
    ApiError(
        StatusCode::NOT_IMPLEMENTED,
        "Projection (UMAP / t-SNE) is not implemented yet".to_owned(),
    )
}

enum ByteRange {
    Full,
    Partial { start: usize, end: usize },
    Unsatisfiable,
}

/// Reads a single `Range: bytes=...` request. Anything else (no header, several ranges,
/// a malformed value) is answered with the full file, which RFC 9110 allows.
fn requested_range(headers: &HeaderMap, len: usize) -> ByteRange {
    let Some(spec) = headers
        .get(header::RANGE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("bytes="))
    else {
        return ByteRange::Full;
    };
    if spec.contains(',') {
        return ByteRange::Full;
    }
    let Some((start, end)) = spec.split_once('-') else {
        return ByteRange::Full;
    };

    let last = len.saturating_sub(1);
    let range = match (start.trim(), end.trim()) {
        ("", suffix) => suffix
            .parse::<usize>()
            .ok()
            .map(|n| (len.saturating_sub(n), last)),
        (start, "") => start.parse::<usize>().ok().map(|start| (start, last)),
        (start, end) => match (start.parse::<usize>(), end.parse::<usize>()) {
            (Ok(start), Ok(end)) if start <= end => Some((start, end.min(last))),
            _ => None,
        },
    };

    match range {
        None => ByteRange::Full,
        Some((start, end)) if len > 0 && start <= end && start < len => {
            ByteRange::Partial { start, end }
        }
        Some(_) => ByteRange::Unsatisfiable,
    }
}

pub async fn get_track_audio(
    State(state): State<AppState>,
    id: Result<Path<Uuid>, PathRejection>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let Path(id) = id?;
    let (bytes, content_type) = {
        let workspace = state
            .workspace
            .read()
            .map_err(|_| ApiError::internal("Workspace lock poisoned"))?;

        let track = workspace
            .tracks
            .iter()
            .find(|t| t.id == id)
            .ok_or_else(|| ApiError::not_found(format!("Track with id {id} not found")))?;

        let audio = track
            .audio_bytes
            .clone()
            .ok_or_else(|| ApiError::not_found("This entry has no audio data attached"))?;
        let mime = track
            .content_type
            .clone()
            .unwrap_or_else(|| "audio/wav".to_string());

        (audio, mime)
    };

    let len = bytes.len();
    let common_headers = [
        (header::CONTENT_TYPE, content_type),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_owned()),
        (header::ACCEPT_RANGES, "bytes".to_owned()),
    ];

    Ok(match requested_range(&headers, len) {
        ByteRange::Full => (common_headers, bytes).into_response(),
        ByteRange::Partial { start, end } => (
            StatusCode::PARTIAL_CONTENT,
            common_headers,
            [(header::CONTENT_RANGE, format!("bytes {start}-{end}/{len}"))],
            bytes.slice(start..=end),
        )
            .into_response(),
        ByteRange::Unsatisfiable => (
            StatusCode::RANGE_NOT_SATISFIABLE,
            [(header::CONTENT_RANGE, format!("bytes */{len}"))],
        )
            .into_response(),
    })
}
