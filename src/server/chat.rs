//! `/v1/chat/completions` streaming and non-streaming handlers with unified proxy-tool execution.

use std::collections::{BTreeMap, HashMap};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::distiller::distill_episode;
use crate::episodes::{derive_session_id, prepare_pleat_messages, split_system_and_episodes};
use crate::server::{AppState, extract_upstream_auth_header, headers_to_map};
use crate::tools::{
    execute_proxy_tool, inject_proxy_tools, is_known_proxy_tool, remove_proxy_tools_from_payload,
};
use crate::types::TokenBreakdown;

#[derive(Debug, Clone)]
struct PreparedMeta {
    session_id: String,
    requested_model: String,
    original_est_tokens: usize,
    forwarded_est_tokens: usize,
    folded_episodes: usize,
    newly_distilled: usize,
    client_tools: bool,
    hints_count: usize,
    breakdown: TokenBreakdown,
}

fn has_client_owned_tools(headers: &HashMap<String, String>, tools_val: Option<&Value>) -> bool {
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("x-pleat-client-tools") {
            let trimmed = v.trim().to_lowercase();
            if matches!(trimmed.as_str(), "1" | "true" | "yes") {
                return true;
            }
        }
    }
    if let Some(arr) = tools_val.and_then(|v| v.as_array()) {
        for t in arr {
            let name = t
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .or_else(|| t.get("name").and_then(|v| v.as_str()))
                .unwrap_or("");
            if is_known_proxy_tool(name) {
                return true;
            }
        }
    }
    false
}

fn log_turn_breakdown(kind: &str, meta: &PreparedMeta, status: u16) {
    let b = &meta.breakdown;
    tracing::info!(
        "[pleat] {kind} session={} model={} tok={}->{} (plan={} inv={} tree={} dig={} hot={} act={} hints={}) folded={} (+{}) client_tools={} hints_n={} status={}",
        meta.session_id,
        meta.requested_model,
        meta.original_est_tokens,
        meta.forwarded_est_tokens,
        b.plan_tokens,
        b.invariants_tokens,
        b.tree_tokens,
        b.recent_digests_tokens,
        b.hot_completed_tokens,
        b.active_tokens,
        b.hints_tokens,
        meta.folded_episodes,
        meta.newly_distilled,
        if meta.client_tools { 1 } else { 0 },
        meta.hints_count,
        status,
    );
}

fn parse_tool_call(tc: &Value) -> (&str, Value, &str) {
    let fname = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let raw_args = tc
        .get("function")
        .and_then(|f| f.get("arguments"))
        .and_then(|v| v.as_str())
        .unwrap_or("{}");
    let parsed_args = serde_json::from_str::<Value>(raw_args).unwrap_or_else(|_| json!({}));
    let call_id = tc
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("call_pleat");
    (fname, parsed_args, call_id)
}

async fn run_proxy_tool_batch(
    state: &AppState,
    session_id: &str,
    proxy_calls: &[Value],
) -> Vec<(String, String, Value, String)> {
    let lock = state.store.session_lock(session_id);
    let _guard = lock.lock().await;
    let store = state.store.clone();
    let cfg = state.config.clone();
    let sid = session_id.to_string();
    let calls: Vec<(String, Value, String)> = proxy_calls
        .iter()
        .map(|tc| {
            let (name, args, cid) = parse_tool_call(tc);
            (name.to_string(), args, cid.to_string())
        })
        .collect();

    tokio::task::spawn_blocking(move || {
        calls
            .into_iter()
            .map(|(fname, parsed_args, call_id)| {
                let (res, note) = execute_proxy_tool(&store, &cfg, &sid, &fname, &parsed_args);
                (call_id, fname, res, note)
            })
            .collect()
    })
    .await
    .unwrap_or_default()
}

async fn prepare_upstream_request(
    state: &AppState,
    headers: &HashMap<String, String>,
    auth_override: Option<String>,
    mut payload: Value,
) -> Result<(String, String, Value, PreparedMeta), (StatusCode, String)> {
    let Some(obj) = payload.as_object_mut() else {
        return Err((
            StatusCode::BAD_REQUEST,
            "Request body must be a JSON object".to_string(),
        ));
    };

    let requested_model = obj
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "Missing required field 'model'".to_string(),
            )
        })?
        .to_string();

    let upstream_model = state.config.resolve_upstream_model(&requested_model);
    let client_tools = has_client_owned_tools(headers, obj.get("tools"));
    let prompt_cache_key = obj
        .get("prompt_cache_key")
        .and_then(|v| v.as_str())
        .map(ToString::to_string);

    // Move `messages` out without cloning the multi-MB payload.
    let raw_messages: Vec<Value> = obj
        .remove("messages")
        .and_then(|v| match v {
            Value::Array(arr) => Some(arr),
            _ => None,
        })
        .unwrap_or_default();

    let (sys_msgs, episodes) = split_system_and_episodes(&raw_messages);
    let (raw_sid, workspace, preview, has_explicit_id) = derive_session_id(
        headers,
        &requested_model,
        prompt_cache_key.as_deref(),
        &sys_msgs,
        &episodes,
    );

    let store = state.store.clone();
    let req_model_clone = requested_model.clone();
    let ws_clone = workspace.clone();
    let prev_clone = preview.clone();
    let session_id = tokio::task::spawn_blocking(move || {
        store.resolve_or_bind_session(
            &raw_sid,
            &req_model_clone,
            &ws_clone,
            &prev_clone,
            has_explicit_id,
        )
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("session bind: {e}"),
        )
    })?;

    {
        let lock = state.store.session_lock(&session_id);
        let _guard = lock.lock().await;
        let store = state.store.clone();
        let sid = session_id.clone();
        let model = requested_model.clone();
        let ws = workspace.clone();
        let prev = preview.clone();
        tokio::task::spawn_blocking(move || store.ensure_session(&sid, &model, &ws, &prev))
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("ensure_session task: {e}"),
                )
            })?
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    }

    let client = state.client.clone();
    let cfg = state.config.clone();
    let store = state.store.clone();
    let up_model_clone = upstream_model.clone();

    let fold = prepare_pleat_messages(
        &session_id,
        &raw_messages,
        Some((sys_msgs, episodes)),
        state.store.clone(),
        &state.config,
        move |sid, md| {
            let client = client.clone();
            let cfg = cfg.clone();
            let store = store.clone();
            let up_model = up_model_clone.clone();
            let auth = auth_override.clone();
            async move {
                let cur_plan = if cfg.auto_refresh_plan {
                    let s = store.clone();
                    let sid_c = sid.clone();
                    tokio::task::spawn_blocking(move || s.get_plan(&sid_c))
                        .await
                        .ok()
                } else {
                    None
                };
                distill_episode(
                    &client,
                    &cfg,
                    &up_model,
                    &md,
                    cur_plan.as_deref(),
                    auth.as_deref(),
                )
                .await
            }
        },
        client_tools,
    )
    .await;

    obj.insert("model".into(), Value::String(upstream_model));
    obj.insert("messages".into(), Value::Array(fold.messages));
    if state.config.enable_proxy_tools && !client_tools {
        let injected = inject_proxy_tools(obj.get("tools"));
        obj.insert("tools".into(), injected);
    }

    let meta = PreparedMeta {
        session_id: session_id.clone(),
        requested_model: requested_model.clone(),
        original_est_tokens: fold.original_est_tokens,
        forwarded_est_tokens: fold.forwarded_est_tokens,
        folded_episodes: fold.folded_episode_ids.len(),
        newly_distilled: fold.newly_distilled,
        client_tools,
        hints_count: fold.recall_hints.len(),
        breakdown: fold.breakdown,
    };

    Ok((session_id, requested_model, payload, meta))
}

pub async fn handle_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let hdr_map = headers_to_map(&headers);
    let auth_override = extract_upstream_auth_header(&state, &headers);
    let is_stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let (session_id, requested_model, mut up_payload, meta) =
        match prepare_upstream_request(&state, &hdr_map, auth_override.clone(), payload).await {
            Ok(res) => res,
            Err((code, msg)) => {
                return (code, Json(json!({ "error": { "message": msg } }))).into_response();
            }
        };

    if !is_stream {
        return handle_non_streaming(
            state,
            session_id,
            requested_model,
            up_payload,
            meta,
            auth_override,
        )
        .await;
    }

    if let Some(obj) = up_payload.as_object_mut() {
        obj.insert("stream".into(), Value::Bool(true));
        if !meta.client_tools && state.config.max_internal_tool_hops == 0 {
            remove_proxy_tools_from_payload(obj);
        }
    }

    let (status, err_opt, rx_opt) = match state
        .client
        .post_sse(
            "/chat/completions",
            &up_payload,
            state.config.upstream_timeout_sec,
            auth_override.as_deref(),
        )
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": e } })),
            )
                .into_response();
        }
    };

    if status >= 400 {
        let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
        return (
            code,
            Json(err_opt.unwrap_or_else(|| json!({ "error": { "message": "Upstream error" } }))),
        )
            .into_response();
    }

    log_turn_breakdown("stream", &meta, 200);

    let (out_tx, out_rx) = mpsc::channel::<Result<String, std::io::Error>>(64);
    let mut first_rx = rx_opt.unwrap();

    if meta.client_tools || !state.config.enable_proxy_tools {
        tokio::spawn(async move {
            while let Some(item) = first_rx.recv().await {
                match item {
                    Ok(Some(mut chunk)) => {
                        if let Some(obj) = chunk.as_object_mut() {
                            obj.insert("model".into(), Value::String(requested_model.clone()));
                        }
                        if out_tx
                            .send(Ok(format!(
                                "data: {}\n\n",
                                serde_json::to_string(&chunk).unwrap_or_default()
                            )))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    Ok(None) => {
                        let _ = out_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                        return;
                    }
                    Err(e) => {
                        tracing::error!(session = %session_id, error = %e, "upstream SSE stream failed");
                        let _ = out_tx.send(Err(std::io::Error::other(e))).await;
                        return;
                    }
                }
            }
            let _ = out_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
        });
    } else {
        tokio::spawn(async move {
            run_streaming_tool_loop(
                state,
                session_id,
                requested_model,
                up_payload,
                auth_override,
                first_rx,
                out_tx,
            )
            .await;
        });
    }

    let stream = ReceiverStream::new(out_rx);
    Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "text/event-stream; charset=utf-8")
        .header("Cache-Control", "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn handle_non_streaming(
    state: AppState,
    session_id: String,
    requested_model: String,
    mut up_payload: Value,
    meta: PreparedMeta,
    auth_override: Option<String>,
) -> Response {
    if let Some(obj) = up_payload.as_object_mut() {
        obj.insert("stream".into(), Value::Bool(false));
        obj.remove("stream_options");
    }

    let mut final_status = 200u16;
    let mut final_data = json!({});

    if meta.client_tools || !state.config.enable_proxy_tools {
        match state
            .client
            .post_json(
                "/chat/completions",
                &up_payload,
                state.config.upstream_timeout_sec,
                auth_override.as_deref(),
            )
            .await
        {
            Ok((status, mut data)) => {
                if status < 400 {
                    if let Some(obj) = data.as_object_mut() {
                        obj.insert("model".into(), Value::String(requested_model));
                    }
                }
                final_status = status;
                final_data = data;
            }
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": { "message": e } })),
                )
                    .into_response();
            }
        }
    } else {
        for hop in 0..=state.config.max_internal_tool_hops {
            // Strip proxy tools on the final hop so the model cannot emit unexecutable proxy calls.
            if hop == state.config.max_internal_tool_hops {
                if let Some(obj) = up_payload.as_object_mut() {
                    remove_proxy_tools_from_payload(obj);
                }
            }

            let (status, mut data) = match state
                .client
                .post_json(
                    "/chat/completions",
                    &up_payload,
                    state.config.upstream_timeout_sec,
                    auth_override.as_deref(),
                )
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({ "error": { "message": e } })),
                    )
                        .into_response();
                }
            };
            final_status = status;
            if status >= 400 {
                final_data = data;
                break;
            }

            let msg = data
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let tool_calls = msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let (proxy_calls, external_calls): (Vec<Value>, Vec<Value>) =
                tool_calls.into_iter().partition(|tc| {
                    let name = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    is_known_proxy_tool(name)
                });

            if !proxy_calls.is_empty()
                && external_calls.is_empty()
                && hop < state.config.max_internal_tool_hops
            {
                let results = run_proxy_tool_batch(&state, &session_id, &proxy_calls).await;
                if let Some(msgs) = up_payload
                    .get_mut("messages")
                    .and_then(|v| v.as_array_mut())
                {
                    msgs.push(msg);
                    for (call_id, fname, res, _) in results {
                        msgs.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": fname,
                            "content": serde_json::to_string(&res).unwrap_or_default(),
                        }));
                    }
                }
                continue;
            }

            if !proxy_calls.is_empty() && !external_calls.is_empty() {
                let results = run_proxy_tool_batch(&state, &session_id, &proxy_calls).await;
                let notes: Vec<String> = results.into_iter().map(|(_, _, _, n)| n).collect();
                if let Some(m) = data
                    .get_mut("choices")
                    .and_then(|c| c.as_array_mut())
                    .and_then(|a| a.first_mut())
                    .and_then(|c| c.get_mut("message"))
                    .and_then(|m| m.as_object_mut())
                {
                    m.insert("tool_calls".into(), Value::Array(external_calls));
                    if !notes.is_empty() {
                        let existing_rc = m
                            .get("reasoning_content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let joined = notes.join("\n");
                        let combined = if existing_rc.is_empty() {
                            joined
                        } else {
                            format!("{existing_rc}\n{joined}")
                        };
                        m.insert("reasoning_content".into(), Value::String(combined));
                    }
                }
            } else if !proxy_calls.is_empty() && external_calls.is_empty() {
                // Final-hop hallucinated proxy-only tool calls: never leak unexecutable `pleat_*`
                // tool calls to a client that does not own them, and normalize `finish_reason`.
                if let Some(choice) = data
                    .get_mut("choices")
                    .and_then(|c| c.as_array_mut())
                    .and_then(|a| a.first_mut())
                    .and_then(|c| c.as_object_mut())
                {
                    if let Some(m) = choice.get_mut("message").and_then(|m| m.as_object_mut()) {
                        m.remove("tool_calls");
                    }
                    if choice.get("finish_reason").and_then(|v| v.as_str()) == Some("tool_calls") {
                        choice.insert("finish_reason".into(), Value::String("stop".into()));
                    }
                }
            }

            if let Some(obj) = data.as_object_mut() {
                obj.insert("model".into(), Value::String(requested_model));
            }
            final_data = data;
            break;
        }
    }

    log_turn_breakdown("chat", &meta, final_status);
    let code = StatusCode::from_u16(final_status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, Json(final_data)).into_response()
}

#[derive(Default)]
struct ToolCallAcc {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

impl ToolCallAcc {
    fn into_value(self) -> Value {
        json!({
            "id": if self.id.is_empty() { "call_0" } else { self.id.as_str() },
            "type": if self.kind.is_empty() { "function" } else { self.kind.as_str() },
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }
}

fn merge_tool_call_deltas(acc: &mut BTreeMap<usize, ToolCallAcc>, deltas: &[Value]) {
    for item in deltas {
        let id_str = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let idx = match item.get("index").and_then(|v| v.as_u64()) {
            Some(i) => i as usize,
            None => {
                if !id_str.is_empty() {
                    if let Some((&existing_idx, _)) = acc.iter().find(|(_, v)| v.id == id_str) {
                        existing_idx
                    } else {
                        acc.len()
                    }
                } else {
                    acc.keys().next_back().copied().unwrap_or(0)
                }
            }
        };
        let entry = acc.entry(idx).or_insert_with(|| ToolCallAcc {
            id: if id_str.is_empty() {
                format!("call_{idx}")
            } else {
                id_str.to_string()
            },
            kind: item
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("function")
                .to_string(),
            name: String::new(),
            arguments: String::new(),
        });
        if !id_str.is_empty() {
            entry.id = id_str.to_string();
        }
        if let Some(fn_obj) = item.get("function") {
            if let Some(n) = fn_obj.get("name").and_then(|v| v.as_str()) {
                entry.name.push_str(n);
            }
            if let Some(a) = fn_obj.get("arguments").and_then(|v| v.as_str()) {
                entry.arguments.push_str(a);
            }
        }
    }
}

async fn send_sse_json(out_tx: &mpsc::Sender<Result<String, std::io::Error>>, val: &Value) -> bool {
    out_tx
        .send(Ok(format!(
            "data: {}\n\n",
            serde_json::to_string(val).unwrap_or_default()
        )))
        .await
        .is_ok()
}

async fn run_streaming_tool_loop(
    state: AppState,
    session_id: String,
    requested_model: String,
    mut up_payload: Value,
    auth_override: Option<String>,
    mut rx: mpsc::Receiver<Result<Option<Value>, String>>,
    out_tx: mpsc::Sender<Result<String, std::io::Error>>,
) {
    let mut created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut stream_id = format!("chatcmpl-pleat-{created}");
    let mut emitted_content_in_prev_hop = false;

    for hop in 0..=state.config.max_internal_tool_hops {
        if hop > 0 {
            // Strip proxy tools on the final hop so the model cannot emit unexecutable proxy calls.
            if hop == state.config.max_internal_tool_hops {
                if let Some(obj) = up_payload.as_object_mut() {
                    remove_proxy_tools_from_payload(obj);
                }
            }
            match state
                .client
                .post_sse(
                    "/chat/completions",
                    &up_payload,
                    state.config.upstream_timeout_sec,
                    auth_override.as_deref(),
                )
                .await
            {
                Ok((status, _, Some(next_rx))) if status < 400 => {
                    rx = next_rx;
                }
                Ok((status, err_opt, _)) => {
                    let msg = format!("upstream returned HTTP {status} on hop {hop}: {err_opt:?}");
                    tracing::error!(session = %session_id, error = %msg, "streaming tool hop failed");
                    let _ = out_tx.send(Err(std::io::Error::other(msg))).await;
                    return;
                }
                Err(e) => {
                    tracing::error!(session = %session_id, error = %e, "streaming tool hop error");
                    let _ = out_tx.send(Err(std::io::Error::other(e))).await;
                    return;
                }
            }
        }

        let mut acc_content = String::new();
        let mut acc_reasoning = String::new();
        let mut acc_tools: BTreeMap<usize, ToolCallAcc> = BTreeMap::new();
        let mut finish_reason: Option<String> = None;
        let mut trailing_usage: Option<Value> = None;
        let mut needs_hop_separator = emitted_content_in_prev_hop;

        while let Some(item) = rx.recv().await {
            let chunk = match item {
                Ok(Some(c)) => c,
                Ok(None) => break,
                Err(e) => {
                    tracing::error!(session = %session_id, error = %e, "upstream stream error during hop");
                    let _ = out_tx.send(Err(std::io::Error::other(e))).await;
                    return;
                }
            };
            if let Some(id) = chunk.get("id").and_then(|v| v.as_str()) {
                stream_id = id.to_string();
            }
            if let Some(cr) = chunk.get("created").and_then(|v| v.as_u64()) {
                created = cr;
            }
            if let Some(u) = chunk.get("usage").filter(|v| !v.is_null()) {
                trailing_usage = Some(u.clone());
            }
            let Some(choice) = chunk
                .get("choices")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
            else {
                continue;
            };
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta").and_then(|v| v.as_object()) else {
                continue;
            };
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                merge_tool_call_deltas(&mut acc_tools, tcs);
            }

            let mut pass = serde_json::Map::new();
            if hop == 0 {
                if let Some(r) = delta.get("role") {
                    pass.insert("role".into(), r.clone());
                }
            }
            if let Some(rc) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                if !rc.is_empty() {
                    acc_reasoning.push_str(rc);
                    pass.insert("reasoning_content".into(), Value::String(rc.to_string()));
                }
            }
            if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                if !c.is_empty() {
                    let out_c = if needs_hop_separator {
                        needs_hop_separator = false;
                        format!("\n\n{c}")
                    } else {
                        c.to_string()
                    };
                    acc_content.push_str(c);
                    pass.insert("content".into(), Value::String(out_c));
                }
            }
            if !pass.is_empty() {
                let c = json!({
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": requested_model,
                    "choices": [{ "index": 0, "delta": Value::Object(pass), "finish_reason": Value::Null }]
                });
                if !send_sse_json(&out_tx, &c).await {
                    return;
                }
            }
        }

        if !acc_content.is_empty() {
            emitted_content_in_prev_hop = true;
        }

        let ordered_tools: Vec<Value> = acc_tools
            .into_values()
            .map(ToolCallAcc::into_value)
            .collect();
        let (proxy_calls, external_calls): (Vec<Value>, Vec<Value>) =
            ordered_tools.iter().cloned().partition(|tc| {
                let name = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                is_known_proxy_tool(name)
            });

        if !proxy_calls.is_empty()
            && external_calls.is_empty()
            && hop < state.config.max_internal_tool_hops
        {
            let results = run_proxy_tool_batch(&state, &session_id, &proxy_calls).await;
            if let Some(msgs) = up_payload
                .get_mut("messages")
                .and_then(|v| v.as_array_mut())
            {
                let mut am = json!({
                    "role": "assistant",
                    "content": if acc_content.is_empty() { Value::Null } else { Value::String(acc_content) },
                    "tool_calls": ordered_tools,
                });
                if !acc_reasoning.is_empty() {
                    am["reasoning_content"] = Value::String(acc_reasoning);
                }
                msgs.push(am);

                for (call_id, fname, res, note) in results {
                    let note_chunk = json!({
                        "id": stream_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": requested_model,
                        "choices": [{
                            "index": 0,
                            "delta": { "reasoning_content": format!("\n{note}\n") },
                            "finish_reason": Value::Null
                        }]
                    });
                    if !send_sse_json(&out_tx, &note_chunk).await {
                        return;
                    }
                    msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": fname,
                        "content": serde_json::to_string(&res).unwrap_or_default(),
                    }));
                }
            }
            continue;
        }

        // Mixed proxy + external tool calls in a single turn: execute proxy calls first so
        // memory writes/retractions are never silently dropped, emit status notes, then forward
        // the external tool calls to the client.
        if !proxy_calls.is_empty() && !external_calls.is_empty() {
            let results = run_proxy_tool_batch(&state, &session_id, &proxy_calls).await;
            for (_, _, _, note) in results {
                let note_chunk = json!({
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": requested_model,
                    "choices": [{
                        "index": 0,
                        "delta": { "reasoning_content": format!("\n{note}\n") },
                        "finish_reason": Value::Null
                    }]
                });
                if !send_sse_json(&out_tx, &note_chunk).await {
                    return;
                }
            }
        }

        if !external_calls.is_empty() {
            let reindexed: Vec<Value> = external_calls
                .into_iter()
                .enumerate()
                .map(|(i, tc)| {
                    json!({
                        "index": i,
                        "id": tc.get("id").and_then(|v| v.as_str()).unwrap_or("call_0"),
                        "type": tc.get("type").and_then(|v| v.as_str()).unwrap_or("function"),
                        "function": {
                            "name": tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or(""),
                            "arguments": tc.get("function").and_then(|f| f.get("arguments")).and_then(|v| v.as_str()).unwrap_or(""),
                        }
                    })
                })
                .collect();
            let tc_chunk = json!({
                "id": stream_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": requested_model,
                "choices": [{ "index": 0, "delta": { "tool_calls": reindexed }, "finish_reason": Value::Null }]
            });
            if !send_sse_json(&out_tx, &tc_chunk).await {
                return;
            }
            finish_reason = Some("tool_calls".to_string());
        } else if finish_reason.as_deref() == Some("tool_calls") {
            // Never emit `finish_reason: "tool_calls"` when no external tool calls were streamed
            // (e.g., hallucinated proxy-only calls on the final hop).
            finish_reason = Some("stop".to_string());
        }

        let end_chunk = json!({
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": requested_model,
            "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason.unwrap_or_else(|| "stop".to_string()) }]
        });
        if !send_sse_json(&out_tx, &end_chunk).await {
            return;
        }
        if let Some(usage) = trailing_usage {
            let usage_chunk = json!({
                "id": stream_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": requested_model,
                "choices": [],
                "usage": usage,
            });
            if !send_sse_json(&out_tx, &usage_chunk).await {
                return;
            }
        }
        let _ = out_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
        return;
    }

    let _ = out_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
}
