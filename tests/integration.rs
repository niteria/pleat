use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use pleat::config::ProxyConfig;
use pleat::distiller::{distill_episode, extract_json_object};
use pleat::episodes::{
    derive_session_id, format_pleat_memory_block, prepare_pleat_messages,
    split_oversized_active_episode, split_system_and_episodes,
};
use pleat::recall::compute_passive_recall_hints;
use pleat::server::{AppState, build_router};
use pleat::store::{SessionStore, normalize_episode_id, normalize_target_id};
use pleat::tools::execute_proxy_tool;
use pleat::tree::{build_memory_tree, zoom_node};
use pleat::upstream::UpstreamClient;
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt;

fn make_digest(
    topic: &str,
    outcome: &str,
    artifact: &str,
    decision: &str,
    rejected: &str,
) -> Value {
    json!({
        "topic": topic,
        "goal": format!("Work on {topic}"),
        "outcome": outcome,
        "decisions": [decision],
        "rejected_approaches": [{ "approach": rejected, "why_rejected": "failed benchmark" }],
        "artifacts": [artifact],
        "open_questions": [],
    })
}

#[test]
fn test_multilevel_l3_rollup_preserves_all_intermediate_chapters() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();
    let sid = "sess_l3_partition";
    store
        .ensure_session(sid, "test-model", "/workspace/app", "Long session test")
        .unwrap();

    // 108 episodes with k=4 => 27 L1 chapters (N1_0001..N1_0027):
    // L2 groups 24 into N2_0001..N2_0006 with L1 tail [N1_0025, N1_0026, N1_0027].
    // L3 groups 4 L2s into N3_0001 with L2 tail [N2_0005, N2_0006].
    // Every single L1 chapter MUST remain reachable from top_level_ids!
    for i in 1..=108 {
        let d = make_digest(
            &format!("Task {i}"),
            &format!("Completed task {i}"),
            &format!("src/mod_{i}.rs"),
            &format!("Decision {i}"),
            &format!("Dead end {i}"),
        );
        store
            .archive_episode(
                sid,
                &format!("h_{i:04}"),
                &format!("raw {i}"),
                &d,
                false,
                1,
                4,
                4000,
            )
            .unwrap();
    }

    let tree = store.get_memory_tree(sid, 4);
    assert_eq!(tree.episode_count, 108);
    assert_eq!(
        tree.top_level_ids,
        vec![
            "N3_0001", "N2_0005", "N2_0006", "N1_0025", "N1_0026", "N1_0027"
        ]
    );
    assert!(tree.ungrouped_episode_ids.is_empty());

    // Verify all 108 episodes are covered exactly once via top_level_ids descendants.
    let by_id: HashMap<&str, _> = tree.nodes.iter().map(|n| (n.node_id.as_str(), n)).collect();
    let mut leaves: Vec<String> = Vec::new();
    let mut stack: Vec<String> = tree.top_level_ids.iter().rev().cloned().collect();
    while let Some(id) = stack.pop() {
        if let Some(node) = by_id.get(id.as_str()) {
            for cid in node.child_ids.iter().rev() {
                stack.push(cid.clone());
            }
        } else {
            leaves.push(id);
        }
    }
    assert_eq!(leaves.len(), 108);
    assert_eq!(leaves.first().map(String::as_str), Some("EP_0001"));
    assert_eq!(leaves.last().map(String::as_str), Some("EP_0108"));
}

#[test]
fn test_node_retraction_cascades_to_descendant_episodes() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();
    let sid = "sess_cascade_retract";
    store
        .ensure_session(sid, "test-model", "/workspace/app", "Initial prompt")
        .unwrap();

    for i in 1..=10 {
        let d = make_digest(
            &format!("Module {i}"),
            &format!("Verified module {i} token_xyz_{i}"),
            &format!("src/file_{i}.rs"),
            &format!("Keep rule #{i}"),
            &format!("Bad idea #{i}"),
        );
        store
            .archive_episode(
                sid,
                &format!("hash_{i:04}"),
                &format!("raw text episode {i} token_xyz_{i}"),
                &d,
                false,
                1,
                4,
                4000,
            )
            .unwrap();
    }

    // Retract node N1_0002 using unpadded lowercase input `n1_2`
    assert_eq!(normalize_target_id("n1_2"), "N1_0002");
    assert_eq!(normalize_episode_id("ep_7"), "EP_0007");
    assert_eq!(normalize_episode_id("EP_0001_v2"), "EP_0001_V2");

    let retracted = store
        .retract_targets(
            sid,
            &["n1_2".into()],
            "superseded branch",
            Some("abc1234"),
            4,
            4000,
        )
        .unwrap();
    assert!(retracted.contains(&"N1_0002".to_string()));
    for ep in ["EP_0005", "EP_0006", "EP_0007", "EP_0008"] {
        assert!(
            retracted.contains(&ep.to_string()),
            "expected {ep} to be cascaded when retracting N1_0002"
        );
    }

    let tree_after = store.get_memory_tree(sid, 4);
    let n2 = tree_after
        .nodes
        .iter()
        .find(|n| n.node_id == "N1_0002")
        .unwrap();
    assert!(n2.retracted);
    assert!(n2.artifacts.is_empty());

    // Descendant episodes must not leak into INVARIANTS.md or recent digests
    let inv = store.get_invariants(sid, 4000);
    assert!(!inv.contains("[EP_0005]"));
    assert!(!inv.contains("[EP_0008]"));
    assert!(inv.contains("[EP_0010]"));

    // Search marks cascaded episodes as retracted
    let hits = store.search_episodes(sid, "token_xyz_6", 5);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["episode_id"], "EP_0006");
    assert_eq!(hits[0]["retracted"], true);
}

#[test]
fn test_manual_invariants_preserved_across_folds_and_scrubbed_on_retraction() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();
    let sid = "sess_manual_inv";
    store.ensure_session(sid, "test-model", "", "").unwrap();

    let d1 = make_digest("Ep1", "Out1", "a.rs", "Auto fact 1", "Rej 1");
    store
        .archive_episode(sid, "h1", "raw1", &d1, false, 1, 4, 4000)
        .unwrap();

    // User/model writes curated INVARIANTS.md via tool
    store
        .write_invariants(
            sid,
            "# Curated Invariants\n- Standing rule: never skip tests\n- [EP_0001] Temporary claim\n",
            4000,
        )
        .unwrap();

    // Next fold MUST NOT clobber curated INVARIANTS.md
    let d2 = make_digest("Ep2", "Out2", "b.rs", "Auto fact 2", "Rej 2");
    store
        .archive_episode(sid, "h2", "raw2", &d2, false, 1, 4, 4000)
        .unwrap();
    let inv_after_fold = store.get_invariants(sid, 4000);
    assert!(inv_after_fold.contains("Standing rule: never skip tests"));
    assert!(inv_after_fold.contains("[EP_0001] Temporary claim"));

    // Retracting EP_0001 strips the [EP_0001] line while keeping the manual rule intact
    store
        .retract_targets(sid, &["EP_0001".into()], "disproved", None, 4, 4000)
        .unwrap();
    let inv_after_retract = store.get_invariants(sid, 4000);
    assert!(inv_after_retract.contains("Standing rule: never skip tests"));
    assert!(!inv_after_retract.contains("[EP_0001]"));
}

#[test]
fn test_plan_version_guard_and_ledger_dedupe() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();
    let sid = "sess_plan_guard";
    store.ensure_session(sid, "test-model", "", "").unwrap();

    let v_start = store.get_plan_meta(sid).plan_version;
    assert_eq!(v_start, 1);

    let (written, meta2) = store
        .write_plan_versioned(sid, "# Clean Plan\n- Step 2", "tool", 5, None)
        .unwrap();
    assert!(written);
    assert_eq!(meta2.plan_version, 2);

    let (overwrote, meta_after) = store
        .write_plan_versioned(
            sid,
            "# Stale Plan\n- Old step",
            "distiller",
            4,
            Some(v_start),
        )
        .unwrap();
    assert!(!overwrote);
    assert_eq!(meta_after.plan_version, 2);
    assert!(store.get_plan(sid).contains("Clean Plan"));

    // Short existing ledger bullet must not suppress longer distinct bullets (L1 fix)
    assert!(store.append_ledger_entry(sid, "Short", &["use wal".to_string()]));
    assert!(store.append_ledger_entry(
        sid,
        "Detailed",
        &["Always use wal mode with synchronous=NORMAL and Immediate transactions".to_string()]
    ));
}

#[test]
fn test_unicode_snippet_and_escaped_like_search_and_read_pagination() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();
    let sid = "sess_search";
    store.ensure_session(sid, "test-model", "", "").unwrap();

    // >250 Turkish capital dotted I chars ('İ' expands from 1 char to 2 on to_lowercase())
    let prefix = "İ".repeat(260);
    let raw = format!("{prefix} marker_100% snake_case_fn end");
    let d1 = make_digest("Unicode test", "Ok", "src/unicode.rs", "D", "R");
    store
        .archive_episode(sid, "hu1", &raw, &d1, false, 1, 4, 4000)
        .unwrap();

    let d2 = make_digest("Other", "Ok", "src/other.rs", "D2", "R2");
    store
        .archive_episode(sid, "hu2", "snakeXcaseXfn 1000", &d2, false, 1, 4, 4000)
        .unwrap();

    // Must not panic on Unicode case-folding expansion
    let hits_unicode = store.search_episodes(sid, "marker_100%", 5);
    assert_eq!(hits_unicode.len(), 1);
    assert_eq!(hits_unicode[0]["episode_id"], "EP_0001");
    assert!(
        hits_unicode[0]["snippet"]
            .as_str()
            .unwrap()
            .contains("marker_100%")
    );

    // `_` must match literally, NOT as a SQL LIKE single-char wildcard
    let hits_snake = store.search_episodes(sid, "snake_case_fn", 5);
    assert_eq!(hits_snake.len(), 1);
    assert_eq!(hits_snake[0]["episode_id"], "EP_0001");

    // Pagination over multibyte content
    let page1 = store.read_episode(sid, "EP_0001", 0, 256);
    assert_eq!(page1["returned_chars"], 256);
    assert_eq!(page1["has_more"], true);
    let next_off = page1["next_offset"].as_u64().unwrap() as usize;
    let page2 = store.read_episode(sid, "1", next_off, 256);
    assert_eq!(page2["episode_id"], "EP_0001");
    assert_eq!(page2["has_more"], false);
}

#[test]
fn test_path_traversal_and_session_dir_isolation() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();

    for tricky in ["..", ".", "", "../../etc/passwd", "proj/a", "proj:a"] {
        let p = store.session_dir_path(tricky);
        assert_eq!(p.parent().unwrap(), store.sessions_dir.as_path());
        let name = p.file_name().unwrap().to_string_lossy();
        assert_ne!(name, "..");
        assert_ne!(name, ".");
        assert!(!name.starts_with('.'));
    }
    assert_ne!(
        store.session_dir_path("proj/a"),
        store.session_dir_path("proj:a")
    );
}

#[test]
fn test_workspace_scoped_preview_matching_and_alias_cycles() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();
    let long_prompt =
        "Please refactor the HTTP server router and add integration tests for streaming.";

    store
        .ensure_session("sess_repo_a", "test-model", "/work/repo-a", long_prompt)
        .unwrap();

    // Same prompt in a different workspace must NOT match repo-a
    assert_eq!(
        store.find_session_by_preview("test-model", "/work/repo-b", long_prompt),
        None
    );
    // Same workspace DOES match
    assert_eq!(
        store.find_session_by_preview("test-model", "/work/repo-a", long_prompt),
        Some("sess_repo_a".to_string())
    );

    // Alias cycles are rejected
    store.set_session_alias("a1", "sess_repo_a").unwrap();
    assert!(store.set_session_alias("sess_repo_a", "a1").is_err());

    // Header derivation precedence
    let mut hdrs = HashMap::new();
    hdrs.insert("X-Session-Id".into(), "explicit-123".into());
    let (sys, eps) = split_system_and_episodes(&[
        json!({ "role": "system", "content": "<cwd>\n/work/repo-a\n</cwd>" }),
        json!({ "role": "user", "content": long_prompt }),
    ]);
    let (sid, ws, _, explicit) = derive_session_id(&hdrs, "test-model", None, &sys, &eps);
    assert_eq!(sid, "explicit-123");
    assert_eq!(ws, "/work/repo-a");
    assert!(explicit);
}

#[test]
fn test_passive_recall_hints_and_extract_json_object() {
    let dir = TempDir::new().unwrap();
    let store = SessionStore::new(dir.path()).unwrap();
    let sid = "sess_hints";
    store.ensure_session(sid, "test-model", "", "").unwrap();

    let d1 = make_digest(
        "Harden parser",
        "Enforced strict UTF-8 line framing in commit a1b2c3d",
        "src/parser/framing.rs",
        "Buffer bytes until newline",
        "Lossy per-chunk decode",
    );
    store
        .archive_episode(sid, "h1", "raw framing", &d1, false, 1, 4, 4000)
        .unwrap();

    for i in 2..=10 {
        let d = make_digest(
            &format!("Task {i}"),
            &format!("Finished task {i}"),
            &format!("src/other_{i}.rs"),
            &format!("D{i}"),
            &format!("R{i}"),
        );
        store
            .archive_episode(sid, &format!("h{i}"), "raw other", &d, false, 1, 4, 4000)
            .unwrap();
    }

    let eps = store.list_episodes(sid);
    let ret = HashMap::new();
    let tree = build_memory_tree(&eps, &ret, 4);
    let excluded: HashSet<String> = eps[4..].iter().map(|e| e.episode_id.clone()).collect();

    let hints = compute_passive_recall_hints(
        "Now updating framing.rs after a1b2c3d",
        &eps,
        &tree,
        &ret,
        &excluded,
        3,
    );
    assert!(!hints.is_empty());
    assert_eq!(hints[0].target_id, "EP_0001");
    assert_eq!(hints[0].node_id.as_deref(), Some("N1_0001"));
    let _ = zoom_node(&tree, &eps, &ret, "n1_1");

    // extract_json_object handles <think>{...}</think> and prose with braces
    let noisy = "<think>considering {foo: bar}</think>\nHere is the JSON:\n```json\n{\"topic\":\"Clean\",\"goal\":\"Test\",\"outcome\":\"Ok\"}\n```";
    let parsed = extract_json_object(noisy).unwrap();
    assert_eq!(parsed["topic"], "Clean");
}

#[tokio::test]
async fn test_folding_and_oversized_active_episode_no_duplicate_archiving() {
    let dir = TempDir::new().unwrap();
    let store = Arc::new(SessionStore::new(dir.path()).unwrap());
    let sid = "sess_fold_active";
    store.ensure_session(sid, "test-model", "", "").unwrap();

    let cfg = ProxyConfig {
        data_dir: dir.path().to_path_buf(),
        fold_trigger_tokens: 200,
        active_episode_max_tokens: 200,
        active_keep_recent_msgs: 2,
        hot_episodes: 1,
        hot_max_tokens: 400,
        enable_recall_hints: true,
        ..Default::default()
    };

    // Build an oversized active episode with multiple assistant/tool rounds
    let mut big_active = vec![json!({ "role": "user", "content": "Investigate parser latency" })];
    for r in 0..6 {
        big_active.push(json!({
            "role": "assistant",
            "content": format!("Round {r}: {}", "x".repeat(260))
        }));
        big_active.push(json!({
            "role": "tool",
            "tool_call_id": format!("c{r}"),
            "name": "bash",
            "content": format!("Tool output {r}: {}", "y".repeat(260))
        }));
    }

    let (_, spans) = split_system_and_episodes(&big_active);
    let (chunks, tail) = split_oversized_active_episode(&spans[0], 200, 2, Some(100));
    assert!(!chunks.is_empty());
    assert!(tail.messages.len() < big_active.len());

    // Turn 1: active episode splits and archives prefix chunks
    let mut raw1 = vec![json!({ "role": "system", "content": "System prompt." })];
    raw1.extend(big_active.clone());
    let fold1 = prepare_pleat_messages(
        sid,
        &raw1,
        None,
        store.clone(),
        &cfg,
        |_s, _md| async { make_digest("Active chunk", "Archived chunk", "src/a.rs", "D", "R") },
        true,
    )
    .await;
    let archived_after_turn1 = fold1.folded_episode_ids.len();
    assert!(archived_after_turn1 >= 1);

    // Turn 2: user sends a new message so the big episode moves into `completed`.
    // Only its unarchived tail should be archived (not duplicating the prefix chunks).
    let mut raw2 = raw1;
    raw2.push(json!({ "role": "user", "content": "Follow up question" }));
    let fold2 = prepare_pleat_messages(
        sid,
        &raw2,
        None,
        store.clone(),
        &cfg,
        |_s, _md| async { make_digest("Tail", "Archived tail", "src/b.rs", "D2", "R2") },
        true,
    )
    .await;
    // Tail stays hot or archives cleanly at most once (no duplicate chunk re-archiving)
    assert!(fold2.folded_episode_ids.len() <= archived_after_turn1 + 1);

    // Regression: if a legacy DB already has BOTH the prefix chunks AND the full completed
    // episode archived under `ep.content_hash`, upgrading must NOT re-archive its stripped tail!
    let d_full = make_digest("Legacy full", "Archived full", "src/full.rs", "D", "R");
    let full_ep = &spans[0];
    store
        .archive_episode(
            sid,
            &full_ep.content_hash,
            "legacy full raw",
            &d_full,
            false,
            1,
            4,
            4000,
        )
        .unwrap();
    let count_before_turn3 = store.list_episodes(sid).len();
    let mut raw3 = raw2.clone();
    raw3.push(json!({ "role": "assistant", "content": "Ack" }));
    raw3.push(json!({ "role": "user", "content": "Next turn" }));
    let fold3 = prepare_pleat_messages(
        sid,
        &raw3,
        None,
        store.clone(),
        &cfg,
        |_s, _md| async { panic!("must not re-distill an already-archived completed episode") },
        true,
    )
    .await;
    assert_eq!(fold3.newly_distilled, 0);
    assert_eq!(store.list_episodes(sid).len(), count_before_turn3);

    // Verify multimodal content array receives recall hints cleanly when enabled
    let eps = store.list_episodes(sid);
    let ret = store.list_retractions(sid);
    let tree = store.get_memory_tree(sid, 4);
    let (block, _, _, _, _, _) = format_pleat_memory_block(
        sid,
        &store.get_plan(sid),
        &store.get_invariants(sid, 4000),
        &tree,
        &eps,
        &ret,
        6,
        true,
        true,
    );
    assert!(block.contains("superseded_by"));
}

#[tokio::test]
async fn test_security_guards_admin_routes_and_http_tools() {
    let dir = TempDir::new().unwrap();
    let cfg = ProxyConfig {
        data_dir: dir.path().to_path_buf(),
        auth_token: Some("secret-token".to_string()),
        ..Default::default()
    };
    let state = AppState::new(cfg.clone()).unwrap();

    let sid = "sess-http-test";
    state
        .store
        .ensure_session(sid, "test-model", "/work/app", "hello world pleat session")
        .unwrap();
    for i in 1..=5 {
        let d = make_digest(
            &format!("Episode {i}"),
            &format!("Outcome {i}"),
            &format!("src/f{i}.rs"),
            &format!("Dec {i}"),
            &format!("Rej {i}"),
        );
        state
            .store
            .archive_episode(
                sid,
                &format!("eh_{i}"),
                &format!("raw {i}"),
                &d,
                false,
                1,
                4,
                4000,
            )
            .unwrap();
    }

    let app = build_router(state.clone());

    // 1. /health works without auth
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. Missing bearer token -> 401
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/pleat/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // 3. Cross-origin Origin header -> 403 (CSRF guard)
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/pleat/sessions")
                .header("authorization", "Bearer secret-token")
                .header("origin", "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // 4. Non-loopback Host header -> 403 (DNS rebinding guard)
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/pleat/sessions")
                .header("authorization", "Bearer secret-token")
                .header("host", "rebind.evil.example:8123")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // 5. Tool call on unknown session -> 404 (no orphan session creation)
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/pleat/sessions/nonexistent/tools/pleat_zoom_node")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"node_id":"N1_0001"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    // 6. Valid tool call with auth -> 200
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/v1/pleat/sessions/{sid}/tools/pleat_zoom_node"))
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"node_id":"N1_0001"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let zoom_resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(zoom_resp["result"]["children"].as_array().unwrap().len(), 4);

    // 7. Missing model on /v1/chat/completions -> 400
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 8. execute_proxy_tool update_memory
    let (res, _) = execute_proxy_tool(
        &state.store,
        &cfg,
        sid,
        "pleat_update_memory",
        &json!({
            "plan_md": "# Updated Plan\n- Ship clean release",
            "retract_ids": ["EP_0001"],
            "retract_reason": "superseded",
        }),
    );
    assert_eq!(res["ok"], true);
    assert_eq!(res["retracted"], json!(["EP_0001"]));
}

#[tokio::test]
async fn test_mock_upstream_utf8_sse_mixed_tools_usage_and_models() {
    use axum::Router;
    use axum::routing::{get, post};
    use futures_util::stream;

    let mock_app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                axum::Json(json!({
                    "object": "list",
                    "data": [{ "id": "upstream-base-model", "object": "model" }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|axum::Json(payload): axum::Json<Value>| async move {
                let is_stream = payload
                    .get("stream")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let msgs = payload["messages"].as_array().cloned().unwrap_or_default();
                let last_text = msgs
                    .last()
                    .and_then(|m| m["content"].as_str())
                    .unwrap_or("")
                    .to_string();

                if !is_stream {
                    // Distiller or non-streaming chat
                    if msgs
                        .first()
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or("")
                        .contains("strategic archivist")
                    {
                        return axum::response::Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(Body::from(
                                json!({
                                    "choices": [{
                                        "message": {
                                            "role": "assistant",
                                            "content": "{\"topic\":\"Distilled\",\"goal\":\"G\",\"outcome\":\"O\",\"decisions\":[],\"rejected_approaches\":[],\"artifacts\":[],\"open_questions\":[],\"plan_md\":null}"
                                        }
                                    }]
                                })
                                .to_string(),
                            ))
                            .unwrap();
                    }
                    return axum::response::Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "id": "cmpl-ns",
                                "object": "chat.completion",
                                "choices": [{
                                    "index": 0,
                                    "message": { "role": "assistant", "content": "Non-stream ok" },
                                    "finish_reason": "stop"
                                }]
                            })
                            .to_string(),
                        ))
                        .unwrap();
                }

                // Case A: Split a multi-byte UTF-8 sequence ("— → 🚀") directly across TCP chunks!
                if last_text.contains("SPLIT_UTF8") {
                    let full = "data: {\"id\":\"cmpl-u\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"up\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hello — → 🚀 world\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                        .as_bytes()
                        .to_vec();
                    // Split right inside the 3-byte em-dash / 4-byte rocket sequence
                    let split_at = full.iter().position(|&b| b == 0xE2).unwrap() + 1;
                    let c1 = full[..split_at].to_vec();
                    let c2 = full[split_at..].to_vec();
                    let body = Body::from_stream(stream::iter(vec![
                        Ok::<_, std::io::Error>(c1),
                        Ok::<_, std::io::Error>(c2),
                    ]));
                    return axum::response::Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(body)
                        .unwrap();
                }

                // Case B: Mixed proxy (`pleat_update_memory`) + external (`bash`) tool calls + usage chunk
                if last_text.contains("MIXED_TOOLS") {
                    let sse = concat!(
                        "data: {\"id\":\"cmpl-m\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"up\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_p\",\"type\":\"function\",\"function\":{\"name\":\"pleat_update_memory\",\"arguments\":\"{\\\"plan_md\\\":\\\"# Mixed Updated Plan\\\\n- Applied\\\"}\"}},{\"index\":1,\"id\":\"call_e\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: {\"id\":\"cmpl-m\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"up\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    return axum::response::Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap();
                }

                let sse = concat!(
                    "data: {\"id\":\"cmpl-ok\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"up\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                axum::response::Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap()
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_app).await;
    });

    let dir = TempDir::new().unwrap();
    let mut cfg = ProxyConfig {
        data_dir: dir.path().to_path_buf(),
        upstream_base_url: format!("http://{addr}/v1"),
        ..Default::default()
    };
    cfg.model_map
        .insert("my-alias".to_string(), "upstream-base-model".to_string());
    let state = AppState::new(cfg.clone()).unwrap();
    let app = build_router(state.clone());

    // 1. /v1/models merges upstream models + configured aliases
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let models_json: Value = serde_json::from_slice(&body).unwrap();
    let ids: Vec<&str> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(ids.contains(&"upstream-base-model"));
    assert!(ids.contains(&"my-alias"));

    // 2. UTF-8 multi-byte chars split across SSE chunks arrive uncorrupted (no U+FFFD!)
    let resp_utf8 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-session-id", "sess_utf8")
                .header("x-pleat-client-tools", "1")
                .body(Body::from(
                    json!({
                        "model": "my-alias",
                        "stream": true,
                        "messages": [{ "role": "user", "content": "SPLIT_UTF8" }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let utf8_body = String::from_utf8(
        axum::body::to_bytes(resp_utf8.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(utf8_body.contains("hello — → 🚀 world"));
    assert!(!utf8_body.contains('\u{FFFD}'));

    // 3. Mixed proxy + external tool calls execute `pleat_update_memory`, forward `bash`, AND preserve usage chunk!
    let resp_mixed = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-session-id", "sess_mixed")
                .body(Body::from(
                    json!({
                        "model": "my-alias",
                        "stream": true,
                        "messages": [{ "role": "user", "content": "MIXED_TOOLS" }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let mixed_body = String::from_utf8(
        axum::body::to_bytes(resp_mixed.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(mixed_body.contains("[pleat] update_memory -> PLAN.md"));
    assert!(mixed_body.contains("\"name\":\"bash\""));
    assert!(mixed_body.contains("\"total_tokens\":15"));
    assert!(
        state
            .store
            .get_plan("sess_mixed")
            .contains("Mixed Updated Plan")
    );

    // 4. Distiller works cleanly against upstream without `reasoning_effort`
    let client = UpstreamClient::new(format!("http://{addr}/v1"), "");
    let d = distill_episode(
        &client,
        &cfg,
        "upstream-base-model",
        "## [00] USER\nhi",
        None,
        None,
    )
    .await;
    assert_eq!(d["topic"], "Distilled");
}

#[tokio::test]
async fn test_verification_regressions_auth_tools_final_hop_ipv6_and_invariants() {
    use axum::Router;
    use axum::http::HeaderMap;
    use axum::routing::{get, post};
    use std::sync::Mutex;

    // 1. IPv6 loopback bind_addr & is_loopback_bind
    let cfg_bare_v6 = ProxyConfig {
        host: "::1".into(),
        port: 8123,
        ..Default::default()
    };
    assert_eq!(cfg_bare_v6.bind_addr(), "[::1]:8123");
    assert!(cfg_bare_v6.is_loopback_bind());

    let cfg_bracket_v6 = ProxyConfig {
        host: "[::1]".into(),
        port: 8123,
        ..Default::default()
    };
    assert_eq!(cfg_bracket_v6.bind_addr(), "[::1]:8123");
    assert!(cfg_bracket_v6.is_loopback_bind());

    // 2. Pre-existing on-disk INVARIANTS.md without an `invariants_meta` row is preserved on fold
    let dir_inv = TempDir::new().unwrap();
    let store_inv = SessionStore::new(dir_inv.path()).unwrap();
    let sid_inv = "sess_preexisting_inv";
    store_inv.ensure_session(sid_inv, "m", "", "").unwrap();
    let inv_path = store_inv.session_dir_path(sid_inv).join("INVARIANTS.md");
    std::fs::write(&inv_path, "# Handcrafted Rules\n- Keep me safe\n").unwrap();
    let d1 = make_digest("Ep1", "Out1", "a.rs", "Auto dec", "Auto rej");
    let (_, is_new1) = store_inv
        .archive_episode(sid_inv, "h1", "raw1", &d1, false, 1, 4, 4000)
        .unwrap();
    assert!(is_new1);
    let (_, is_new_dup) = store_inv
        .archive_episode(sid_inv, "h1", "raw1", &d1, false, 1, 4, 4000)
        .unwrap();
    assert!(!is_new_dup);
    assert!(
        store_inv
            .get_invariants(sid_inv, 4000)
            .contains("Keep me safe")
    );

    // Empty-query search_episodes includes `retract_reason`
    store_inv
        .retract_targets(sid_inv, &["EP_0001".into()], "stale finding", None, 4, 4000)
        .unwrap();
    let empty_hits = store_inv.search_episodes(sid_inv, "", 5);
    assert_eq!(empty_hits.len(), 1);
    assert_eq!(empty_hits[0]["retract_reason"], "stale finding");

    // 3. Mock upstream that captures Authorization header + `tools` key and simulates
    //    final-hop hallucinated proxy-only tool calls (streaming & non-streaming).
    let seen_auth: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_tools_keys: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(Vec::new()));
    let auth_models = seen_auth.clone();
    let auth_chat = seen_auth.clone();
    let tools_chat = seen_tools_keys.clone();

    let mock_app = Router::new()
        .route(
            "/v1/models",
            get(move |headers: HeaderMap| {
                let auth_models = auth_models.clone();
                async move {
                    auth_models.lock().unwrap().push(
                        headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .map(String::from),
                    );
                    axum::Json(json!({ "object": "list", "data": [] }))
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, axum::Json(payload): axum::Json<Value>| {
                let auth_chat = auth_chat.clone();
                let tools_chat = tools_chat.clone();
                async move {
                    auth_chat.lock().unwrap().push(
                        headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .map(String::from),
                    );
                    tools_chat
                        .lock()
                        .unwrap()
                        .push(payload.get("tools").is_some());
                    let is_stream = payload
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if !is_stream {
                        return axum::response::Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(Body::from(
                                json!({
                                    "id": "cmpl-hallucinated-ns",
                                    "object": "chat.completion",
                                    "choices": [{
                                        "index": 0,
                                        "message": {
                                            "role": "assistant",
                                            "content": "Final answer",
                                            "tool_calls": [{
                                                "id": "call_hall",
                                                "type": "function",
                                                "function": {
                                                    "name": "pleat_search_episodes",
                                                    "arguments": "{\"query\":\"x\"}"
                                                }
                                            }]
                                        },
                                        "finish_reason": "tool_calls"
                                    }]
                                })
                                .to_string(),
                            ))
                            .unwrap();
                    }
                    let sse = concat!(
                        "data: {\"id\":\"cmpl-hallucinated-s\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"up\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Stream answer\",\"tool_calls\":[{\"index\":0,\"id\":\"call_hall\",\"type\":\"function\",\"function\":{\"name\":\"pleat_search_episodes\",\"arguments\":\"{\\\"query\\\":\\\"x\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    axum::response::Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_app).await;
    });

    let dir = TempDir::new().unwrap();
    let cfg = ProxyConfig {
        data_dir: dir.path().to_path_buf(),
        upstream_base_url: format!("http://{addr}/v1"),
        auth_token: Some("proxy-admin-secret".into()),
        max_internal_tool_hops: 0,
        ..Default::default()
    };
    let state = AppState::new(cfg).unwrap();
    let app = build_router(state);

    // /health omits upstream and data_dir when auth_token is configured
    let health_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(health_resp.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(health_json.get("upstream").is_none());
    assert!(health_json.get("data_dir").is_none());

    // Malformed bracketed IPv6 Host header `[::1]evil.example` -> 403
    let bad_host_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer proxy-admin-secret")
                .header("host", "[::1]evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_host_resp.status(), StatusCode::FORBIDDEN);

    // /v1/models with --auth-token does NOT leak proxy token to upstream
    let models_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer proxy-admin-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);

    // Non-streaming final hop: no `"tools": []` sent, proxy-only tool_calls stripped, finish_reason="stop"
    let ns_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer proxy-admin-secret")
                .header("content-type", "application/json")
                .header("x-session-id", "sess_final_hop_ns")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "stream": false,
                        "messages": [{ "role": "user", "content": "hi" }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ns_resp.status(), StatusCode::OK);
    let ns_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(ns_resp.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(ns_json["choices"][0]["message"].get("tool_calls").is_none());
    assert_eq!(ns_json["choices"][0]["finish_reason"], "stop");

    // Streaming final hop: no `"tools": []` sent, no leaked tool_calls, finish_reason="stop"
    let s_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer proxy-admin-secret")
                .header("content-type", "application/json")
                .header("x-session-id", "sess_final_hop_s")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "stream": true,
                        "messages": [{ "role": "user", "content": "hi" }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(s_resp.status(), StatusCode::OK);
    let s_body = String::from_utf8(
        axum::body::to_bytes(s_resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(!s_body.contains("pleat_search_episodes"));
    assert!(!s_body.contains("\"finish_reason\":\"tool_calls\""));
    assert!(s_body.contains("\"finish_reason\":\"stop\""));

    // Assert upstream NEVER received the proxy `--auth-token` and NEVER received `"tools": []`
    assert!(seen_auth.lock().unwrap().iter().all(|a| a.is_none()));
    assert!(
        seen_tools_keys
            .lock()
            .unwrap()
            .iter()
            .all(|&has_tools| !has_tools)
    );
}
