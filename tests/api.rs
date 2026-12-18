use std::sync::Arc;

use anyhow::{Result, anyhow};
use axum::{
    body::Body,
    http::{Request, Response, StatusCode, header},
};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use zpr_audio_embedding_visualization::{
    api::router,
    embedder::{Embedding, EmbeddingModel, InvalidAudio, MockEmbedder},
    state::AppState,
};

const BOUNDARY: &str = "zpr-test-boundary";

fn test_state() -> AppState {
    AppState::new(Arc::new(MockEmbedder::new(512)))
}

/// Sends one request; clone the state to send several to the same workspace.
async fn send(state: &AppState, request: Request<Body>) -> Response<Body> {
    router(state.clone()).oneshot(request).await.unwrap()
}

async fn body_bytes(response: Response<Body>) -> Vec<u8> {
    response
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec()
}

async fn body_json(response: Response<Body>) -> Value {
    serde_json::from_slice(&body_bytes(response).await).unwrap()
}

fn json_request(method: &str, uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

struct Part {
    name: &'static str,
    file_name: Option<&'static str>,
    content_type: Option<&'static str>,
    data: Vec<u8>,
}

fn file_part(file_name: &'static str, content_type: &'static str, data: &[u8]) -> Part {
    Part {
        name: "files",
        file_name: Some(file_name),
        content_type: Some(content_type),
        data: data.to_vec(),
    }
}

fn text_part(name: &'static str, value: &str) -> Part {
    Part {
        name,
        file_name: None,
        content_type: None,
        data: value.as_bytes().to_vec(),
    }
}

/// Builds a multipart/form-data body by hand, the way a browser form would.
fn multipart_request(uri: &str, parts: &[Part]) -> Request<Body> {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{}\"", part.name).as_bytes(),
        );
        if let Some(file_name) = part.file_name {
            body.extend_from_slice(format!("; filename=\"{file_name}\"").as_bytes());
        }
        body.extend_from_slice(b"\r\n");
        if let Some(content_type) = part.content_type {
            body.extend_from_slice(format!("Content-Type: {content_type}\r\n").as_bytes());
        }
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(&part.data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());

    Request::post(uri)
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(body))
        .unwrap()
}

/// Uploads one fake audio file and returns the workspace JSON.
async fn upload(state: &AppState, file_name: &'static str, content_type: &'static str) -> Value {
    let request = multipart_request(
        "/api/audio",
        &[file_part(file_name, content_type, b"fake audio")],
    );
    let response = send(state, request).await;
    assert_eq!(response.status(), StatusCode::OK);
    body_json(response).await
}

fn embeddings_file(records: &Value) -> Part {
    file_part(
        "embeddings.json",
        "application/json",
        records.to_string().as_bytes(),
    )
}

async fn import(state: &AppState, records: &Value) -> Response<Body> {
    send(
        state,
        multipart_request("/api/embeddings", &[embeddings_file(records)]),
    )
    .await
}

fn first_id(workspace: &Value) -> String {
    workspace["points"][0]["id"].as_str().unwrap().to_owned()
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

#[tokio::test]
async fn upload_adds_point_with_audio() {
    let workspace = upload(&test_state(), "a.wav", "audio/wav").await;

    let points = workspace["points"].as_array().unwrap();
    assert_eq!(points.len(), 1);
    assert_eq!(points[0]["name"], "a.wav");
    assert_eq!(points[0]["hasAudio"], true);
}

#[tokio::test]
async fn upload_without_files_is_rejected() {
    let response = send(&test_state(), multipart_request("/api/audio", &[])).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn import_rejects_wrong_dimension() {
    let response = import(
        &test_state(),
        &json!([{ "name": "short", "embedding": [0.1, 0.2] }]),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn import_rejects_values_that_overflow_f32() {
    let mut embedding = vec![json!(0.1); 512];
    embedding[0] = json!(1e39);
    let response = import(
        &test_state(),
        &json!([{ "name": "huge", "embedding": embedding }]),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn imported_embeddings_are_normalized() {
    let state = test_state();
    // 512 equal numbers chosen so the vector's length is 50.
    let long_vector = vec![50.0 / 512_f32.sqrt(); 512];
    let response = import(
        &state,
        &json!([{ "name": "long", "embedding": long_vector }]),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(
        &state,
        json_request("POST", "/api/search", &json!({ "query": "rock" })),
    )
    .await;
    let score = body_json(response).await["points"][0]["similarityScore"]
        .as_f64()
        .unwrap();
    assert!(score <= 1.0 + 1e-5, "score {score}");
}

#[tokio::test]
async fn delete_removes_point() {
    let state = test_state();
    let id = first_id(&upload(&state, "a.wav", "audio/wav").await);

    let response = send(
        &state,
        Request::delete(format!("/api/embeddings/{id}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_json(response).await["points"], json!([]));
}

#[tokio::test]
async fn delete_unknown_id_is_not_found() {
    let response = send(
        &test_state(),
        Request::delete("/api/embeddings/00000000-0000-0000-0000-000000000000")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn search_rejects_empty_query() {
    let response = send(
        &test_state(),
        json_request("POST", "/api/search", &json!({ "query": "   " })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn search_scores_every_point() {
    let state = test_state();
    upload(&state, "a.wav", "audio/wav").await;
    upload(&state, "b.wav", "audio/wav").await;

    let response = send(
        &state,
        json_request("POST", "/api/search", &json!({ "query": "rock" })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let workspace = body_json(response).await;
    let points = workspace["points"].as_array().unwrap();
    assert_eq!(points.len(), 2);
    for point in points {
        assert!(point["similarityScore"].is_number(), "{point}");
    }
}

#[tokio::test]
async fn audio_of_uploaded_track_is_served() {
    let state = test_state();
    let id = first_id(&upload(&state, "a.wav", "audio/wav").await);

    let response = send(
        &state,
        Request::get(format!("/api/tracks/{id}/audio"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_bytes(response).await, b"fake audio");
}

#[tokio::test]
async fn audio_of_imported_entry_is_not_found() {
    let state = test_state();
    let response = import(
        &state,
        &json!([{ "name": "x", "embedding": vec![0.1; 512] }]),
    )
    .await;
    let id = first_id(&body_json(response).await);

    let response = send(
        &state,
        Request::get(format!("/api/tracks/{id}/audio"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[derive(Debug)]
struct WrongDimEmbedder;

impl EmbeddingModel for WrongDimEmbedder {
    fn name(&self) -> &str {
        "WrongDimEmbedder"
    }

    fn dim(&self) -> usize {
        512
    }

    fn embed_text(&self, _text: &str) -> Result<Embedding> {
        Ok(Embedding::zeros(4))
    }

    fn embed_audio(&self, _audio_bytes: &[u8]) -> Result<Embedding> {
        Ok(Embedding::zeros(4))
    }
}

#[tokio::test]
async fn search_with_wrong_dimension_is_server_error() {
    let state = AppState::new(Arc::new(WrongDimEmbedder));
    let response = import(
        &state,
        &json!([{ "name": "x", "embedding": vec![0.1; 512] }]),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(
        &state,
        json_request("POST", "/api/search", &json!({ "query": "rock" })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn upload_with_wrong_dimension_is_server_error() {
    let state = AppState::new(Arc::new(WrongDimEmbedder));
    let response = send(
        &state,
        multipart_request("/api/audio", &[file_part("a.wav", "audio/wav", b"x")]),
    )
    .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
}

#[derive(Debug)]
struct FailingEmbedder {
    bad_input: bool,
}

impl EmbeddingModel for FailingEmbedder {
    fn name(&self) -> &str {
        "FailingEmbedder"
    }

    fn dim(&self) -> usize {
        512
    }

    fn embed_text(&self, _text: &str) -> Result<Embedding> {
        Err(anyhow!("text model failed"))
    }

    fn embed_audio(&self, _audio_bytes: &[u8]) -> Result<Embedding> {
        if self.bad_input {
            Err(anyhow!("File format not recognized").context(InvalidAudio))
        } else {
            Err(anyhow!("ONNX inference failed"))
        }
    }
}

async fn upload_status(embedder: FailingEmbedder) -> (StatusCode, Value) {
    let state = AppState::new(Arc::new(embedder));
    let response = send(
        &state,
        multipart_request("/api/audio", &[file_part("a.wav", "audio/wav", b"x")]),
    )
    .await;
    (response.status(), body_json(response).await)
}

#[tokio::test]
async fn bad_audio_file_is_client_error() {
    let (status, body) = upload_status(FailingEmbedder { bad_input: true }).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // The message still says why the file is bad, not just "invalid audio file".
    assert!(
        body["error"]
            .as_str()
            .unwrap()
            .contains("File format not recognized"),
        "{body}"
    );
}

#[tokio::test]
async fn inference_failure_is_server_error() {
    let (status, _) = upload_status(FailingEmbedder { bad_input: false }).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn oversized_upload_is_payload_too_large() {
    let big = vec![0_u8; 50 * 1024 * 1024 + 1];
    let response = send(
        &test_state(),
        multipart_request("/api/audio", &[file_part("big.wav", "audio/wav", &big)]),
    )
    .await;
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn malformed_uuid_gives_json_error() {
    let response = send(
        &test_state(),
        Request::delete("/api/embeddings/not-a-uuid")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(body_json(response).await["error"].is_string());
}

#[tokio::test]
async fn search_without_json_content_type_gives_json_error() {
    let response = send(
        &test_state(),
        Request::post("/api/search")
            .body(Body::from(r#"{"query": "rock"}"#))
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(body_json(response).await["error"].is_string());
}

#[tokio::test]
async fn search_with_broken_json_gives_json_error() {
    let response = send(
        &test_state(),
        Request::post("/api/search")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{"))
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(body_json(response).await["error"].is_string());
}

#[tokio::test]
async fn upload_without_multipart_gives_json_error() {
    let response = send(
        &test_state(),
        Request::post("/api/audio")
            .header(header::CONTENT_TYPE, "text/plain")
            .body(Body::from("hello"))
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(body_json(response).await["error"].is_string());
}

#[tokio::test]
async fn upload_ignores_text_fields() {
    let response = send(
        &test_state(),
        multipart_request(
            "/api/audio",
            &[
                text_part("variant", "general"),
                file_part("a.wav", "audio/wav", b"fake audio"),
            ],
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let workspace = body_json(response).await;
    assert_eq!(workspace["points"].as_array().unwrap().len(), 1);
    assert_eq!(workspace["points"][0]["name"], "a.wav");
}

#[tokio::test]
async fn import_ignores_text_fields() {
    let records = json!([{ "name": "x", "embedding": vec![0.1; 512] }]);
    let response = send(
        &test_state(),
        multipart_request(
            "/api/embeddings",
            &[text_part("note", "hello"), embeddings_file(&records)],
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
}

async fn served_headers(content_type: &'static str) -> (String, String) {
    let state = test_state();
    let id = first_id(&upload(&state, "a.wav", content_type).await);
    let response = send(
        &state,
        Request::get(format!("/api/tracks/{id}/audio"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    let headers = response.headers();
    (
        headers[header::CONTENT_TYPE].to_str().unwrap().to_owned(),
        headers[header::X_CONTENT_TYPE_OPTIONS]
            .to_str()
            .unwrap()
            .to_owned(),
    )
}

#[tokio::test]
async fn non_audio_content_type_is_not_served_back() {
    let (content_type, nosniff) = served_headers("text/html").await;
    assert_eq!(content_type, "audio/wav");
    assert_eq!(nosniff, "nosniff");
}

#[tokio::test]
async fn audio_content_type_is_kept() {
    let (content_type, _) = served_headers("audio/mpeg").await;
    assert_eq!(content_type, "audio/mpeg");
}

#[tokio::test]
async fn project_is_not_implemented_yet() {
    let response = send(
        &test_state(),
        json_request("POST", "/api/project", &json!({ "method": "tsne" })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    assert!(body_json(response).await["error"].is_string());
}

async fn get_range(range: &str) -> Response<Body> {
    let state = test_state();
    let request = multipart_request(
        "/api/audio",
        &[file_part("a.wav", "audio/wav", b"0123456789")],
    );
    let id = first_id(&body_json(send(&state, request).await).await);
    send(
        &state,
        Request::get(format!("/api/tracks/{id}/audio"))
            .header(header::RANGE, range)
            .body(Body::empty())
            .unwrap(),
    )
    .await
}

#[tokio::test]
async fn range_returns_partial_content() {
    let response = get_range("bytes=2-4").await;
    assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(response.headers()[header::CONTENT_RANGE], "bytes 2-4/10");
    assert_eq!(body_bytes(response).await, b"234");
}

#[tokio::test]
async fn open_ended_and_suffix_ranges() {
    assert_eq!(body_bytes(get_range("bytes=7-").await).await, b"789");
    assert_eq!(body_bytes(get_range("bytes=-3").await).await, b"789");
}

#[tokio::test]
async fn range_past_the_end_is_not_satisfiable() {
    let response = get_range("bytes=10-").await;
    assert_eq!(response.status(), StatusCode::RANGE_NOT_SATISFIABLE);
    assert_eq!(response.headers()[header::CONTENT_RANGE], "bytes */10");
}

#[tokio::test]
async fn several_ranges_get_full_body() {
    let response = get_range("bytes=0-1,4-5").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::ACCEPT_RANGES], "bytes");
    assert_eq!(body_bytes(response).await, b"0123456789");
}
