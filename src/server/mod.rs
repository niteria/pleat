//! Axum async HTTP/SSE Pleat proxy server.

mod chat;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};

use crate::VERSION;
use crate::config::ProxyConfig;
use crate::store::SessionStore;
use crate::tools::{execute_proxy_tool, is_known_proxy_tool};
use crate::upstream::UpstreamClient;

const CHAT_BODY_LIMIT_BYTES: usize = 512 * 1024 * 1024;
const ADMIN_BODY_LIMIT_BYTES: usize = 1024 * 1024;

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ProxyConfig>,
    pub store: Arc<SessionStore>,
    pub client: Arc<UpstreamClient>,
}

impl AppState {
    pub fn new(config: ProxyConfig) -> Result<Self, String> {
        config.validate()?;
        let store = SessionStore::new(&config.data_dir)?;
        let client = UpstreamClient::new(&config.upstream_base_url, &config.upstream_api_key);
        Ok(Self {
            config: Arc::new(config),
            store: Arc::new(store),
            client: Arc::new(client),
        })
    }
}

pub fn build_router(state: AppState) -> Router {
    let chat_route = Router::new()
        .route("/v1/chat/completions", post(chat::handle_chat_completions))
        // Long-running Pleat sessions send full client history (easily >10 MiB at 2M+ tokens).
        .layer(DefaultBodyLimit::max(CHAT_BODY_LIMIT_BYTES));

    let admin_routes = Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/pleat/sessions", get(handle_list_sessions))
        .route(
            "/v1/pleat/sessions/{session_id}",
            get(handle_session_detail),
        )
        .route(
            "/v1/pleat/sessions/{session_id}/tree",
            get(handle_session_tree),
        )
        .route(
            "/v1/pleat/sessions/{session_id}/tools/{tool_name}",
            post(handle_http_tool),
        )
        .layer(DefaultBodyLimit::max(ADMIN_BODY_LIMIT_BYTES));

    Router::new()
        .merge(chat_route)
        .merge(admin_routes)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            security_guard_middleware,
        ))
        .with_state(state)
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim();
    if h.is_empty() {
        return false;
    }
    if let Some(rest) = h.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty() {
            let Some(port_str) = after.strip_prefix(':') else {
                return false;
            };
            if port_str.parse::<u16>().is_err() {
                return false;
            }
        }
        return addr
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false);
    }

    let (hostname, port_opt) = match h.rsplit_once(':') {
        Some((left, right)) if !left.contains(':') => (left, Some(right)),
        _ => (h, None),
    };
    if let Some(port_str) = port_opt {
        if port_str.parse::<u16>().is_err() {
            return false;
        }
    }
    if hostname.eq_ignore_ascii_case("localhost") {
        return true;
    }
    hostname
        .parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Defends loopback deployments against browser CSRF and DNS rebinding, and enforces optional
/// inbound bearer authentication (`--auth-token`).
async fn security_guard_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let headers = req.headers();
    let path = req.uri().path();

    // 1. Reject cross-origin browser requests (any non-empty or non-UTF-8 `Origin` header).
    for origin_val in headers.get_all("origin") {
        match origin_val.to_str() {
            Ok(origin) if origin.trim().is_empty() => {}
            _ => {
                return (
                    StatusCode::FORBIDDEN,
                    Json(
                        json!({ "error": { "message": "Cross-origin browser requests are forbidden" } }),
                    ),
                )
                    .into_response();
            }
        }
    }

    // 2. When bound to loopback, reject non-loopback or non-UTF-8 `Host` headers (blocks DNS rebinding).
    if state.config.is_loopback_bind() {
        for host_val in headers.get_all("host") {
            let valid = host_val
                .to_str()
                .map(|h| h.trim().is_empty() || is_loopback_host(h))
                .unwrap_or(false);
            if !valid {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({ "error": { "message": "Non-loopback Host header rejected" } })),
                )
                    .into_response();
            }
        }
    }

    // 3. Enforce optional inbound bearer auth token on all non-health endpoints.
    if path != "/health" {
        if let Some(expected) = state.config.auth_token.as_deref() {
            let provided = headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "))
                .map(str::trim);
            let authorized = provided
                .map(|p| constant_time_eq(p.as_bytes(), expected.as_bytes()))
                .unwrap_or(false);
            if !authorized {
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(json!({ "error": { "message": "Unauthorized" } })),
                )
                    .into_response();
            }
        }
    }

    next.run(req).await
}

pub(crate) fn headers_to_map(headers: &HeaderMap) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for (k, v) in headers {
        if let Ok(s) = v.to_str() {
            map.insert(k.as_str().to_string(), s.to_string());
        }
    }
    map
}

/// Forward the incoming `Authorization` header to upstream ONLY when `--auth-token` is NOT active
/// (prevents leaking the proxy's own inbound admin bearer token to upstream servers/logs).
pub(crate) fn extract_upstream_auth_header(
    state: &AppState,
    headers: &HeaderMap,
) -> Option<String> {
    if state.config.auth_token.is_some() {
        return None;
    }
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

async fn handle_health(State(state): State<AppState>) -> impl IntoResponse {
    let models: Vec<&String> = state.config.model_map.keys().collect();
    if state.config.auth_token.is_some() || !state.config.is_loopback_bind() {
        // Keep unauthenticated `/health` minimal when exposed or auth-protected (no local path/upstream URL leak).
        Json(json!({
            "status": "ok",
            "version": VERSION,
            "runtime": "rust",
            "models": models,
        }))
    } else {
        Json(json!({
            "status": "ok",
            "version": VERSION,
            "runtime": "rust",
            "upstream": state.config.upstream_base_url,
            "models": models,
            "data_dir": state.config.data_dir.to_string_lossy(),
        }))
    }
}

async fn handle_models(State(state): State<AppState>, headers: HeaderMap) -> impl IntoResponse {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let auth = extract_upstream_auth_header(&state, &headers);

    let mut by_id: BTreeMap<String, Value> = BTreeMap::new();

    // Proxy upstream `/models` so generic OpenAI clients work out of the box with empty `model_map`.
    if let Ok((status, upstream_data)) = state.client.get_json("/models", 10, auth.as_deref()).await
    {
        if status < 400 {
            if let Some(arr) = upstream_data.get("data").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        by_id.insert(id.to_string(), item.clone());
                    }
                }
            }
        }
    }

    // Overlay configured `--model-map` aliases.
    for (mid, upstream) in &state.config.model_map {
        by_id.insert(
            mid.clone(),
            json!({
                "id": mid,
                "object": "model",
                "created": now,
                "owned_by": "pleat",
                "meta": { "upstream_model": upstream },
            }),
        );
    }

    let data: Vec<Value> = by_id.into_values().collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn handle_list_sessions(State(state): State<AppState>) -> impl IntoResponse {
    let store = state.store.clone();
    let sessions = tokio::task::spawn_blocking(move || store.list_sessions())
        .await
        .unwrap_or_default();
    Json(json!({ "sessions": sessions }))
}

async fn handle_session_detail(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Response {
    let store = state.store.clone();
    let branch_factor = state.config.tree_branch_factor;
    let inv_max = state.config.invariants_max_chars;
    let sid_clone = session_id.clone();

    let detail = tokio::task::spawn_blocking(move || {
        store.get_session_detail(&sid_clone, branch_factor, inv_max)
    })
    .await
    .ok()
    .flatten();

    match detail {
        Some(detail) => (StatusCode::OK, Json(detail)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Session '{session_id}' not found") })),
        )
            .into_response(),
    }
}

async fn handle_session_tree(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Response {
    let store = state.store.clone();
    let branch_factor = state.config.tree_branch_factor;
    let sid_clone = session_id.clone();

    let result = tokio::task::spawn_blocking(move || {
        let canonical = store.resolve_session_alias(&sid_clone);
        if !store.session_exists(&canonical) {
            return None;
        }
        let tree = store.get_memory_tree(&canonical, branch_factor);
        let retractions = store.list_retractions(&canonical);
        let plan_meta = store.get_plan_meta(&canonical);
        Some(json!({
            "session_id": canonical,
            "plan_meta": plan_meta,
            "tree": tree,
            "retractions": retractions.values().collect::<Vec<_>>(),
        }))
    })
    .await
    .ok()
    .flatten();

    match result {
        Some(body) => (StatusCode::OK, Json(body)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Session '{session_id}' not found") })),
        )
            .into_response(),
    }
}

async fn handle_http_tool(
    State(state): State<AppState>,
    Path((raw_sid, tool_name)): Path<(String, String)>,
    Json(args): Json<Value>,
) -> Response {
    if !is_known_proxy_tool(&tool_name) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Unknown proxy tool: {tool_name}") })),
        )
            .into_response();
    }
    if !args.is_object() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Tool arguments must be a JSON object" })),
        )
            .into_response();
    }

    let store = state.store.clone();
    let raw_clone = raw_sid.clone();
    let canonical_opt = tokio::task::spawn_blocking(move || {
        let canonical = store.resolve_session_alias(&raw_clone);
        if store.session_exists(&canonical) {
            Some(canonical)
        } else {
            None
        }
    })
    .await
    .ok()
    .flatten();

    let Some(canonical) = canonical_opt else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Session '{raw_sid}' not found") })),
        )
            .into_response();
    };

    let lock = state.store.session_lock(&canonical);
    let _guard = lock.lock().await;
    let store = state.store.clone();
    let cfg = state.config.clone();
    let can_clone = canonical.clone();
    let tool_clone = tool_name.clone();

    let Ok((result, status_note)) = tokio::task::spawn_blocking(move || {
        execute_proxy_tool(&store, &cfg, &can_clone, &tool_clone, &args)
    })
    .await
    else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "Tool execution task failed" })),
        )
            .into_response();
    };

    tracing::info!(
        session = %canonical,
        alias = %raw_sid,
        tool = %tool_name,
        note = %status_note,
        "http tool call"
    );

    (
        StatusCode::OK,
        Json(json!({
            "session_id": canonical,
            "tool": tool_name,
            "status_note": status_note,
            "result": result,
        })),
    )
        .into_response()
}
