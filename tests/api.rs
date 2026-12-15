use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use http_body_util::BodyExt;
use tower::ServiceExt;
use zpr_audio_embedding_visualization::{api::router, embedder::MockEmbedder, state::AppState};

fn test_state() -> AppState {
    AppState::new(Arc::new(MockEmbedder::new(512)))
}

#[tokio::test]
async fn index_serves_html_page() {
    let response = router(test_state())
        .oneshot(Request::get("/").body(Body::empty()).unwrap())
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&body).contains("<h1>"));
}
