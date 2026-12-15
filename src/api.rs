pub mod dto;
pub mod routes;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{delete, get, post},
};

use crate::state::AppState;

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(routes::index))
        .route("/api/health", get(routes::health))
        .route("/api/workspace", get(routes::get_workspace))
        .route("/api/audio", post(routes::upload_audio))
        .route("/api/embeddings", post(routes::import_embeddings))
        .route("/api/embeddings/{id}", delete(routes::delete_embedding))
        .route("/api/search", post(routes::search_by_text))
        .route("/api/project", post(routes::reproject_workspace))
        .route("/api/tracks/{id}/audio", get(routes::get_track_audio))
        .layer(DefaultBodyLimit::max(50 * 1024 * 1024))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tower::ServiceExt;

    use super::*;
    use crate::embedder::MockEmbedder;

    #[tokio::test]
    async fn health_returns_ok() {
        let state = AppState::new(Arc::new(MockEmbedder::new(512)));
        let response = router(state)
            .oneshot(Request::get("/api/health").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }
}
