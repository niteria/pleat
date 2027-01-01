//! Episode segmentation, token estimation, KV-cache-stable bounded tree prompt assembly,
//! and optional passive recall hint injection.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::{Arc, OnceLock};

use regex::Regex;
use serde_json::{Value, json};

use crate::config::ProxyConfig;
use crate::recall::compute_passive_recall_hints;
use crate::store::{SessionStore, stable_hash_json};
use crate::tree::{build_memory_tree, render_tree_map};
use crate::types::{ArchivedEpisode, MemoryTree, RecallHint, RetractionRecord, TokenBreakdown};

#[derive(Debug, Clone)]
pub struct EpisodeSpan {
    pub messages: Vec<Value>,
    pub content_hash: String,
    pub estimated_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct FoldResult {
    pub session_id: String,
    pub messages: Vec<Value>,
    pub original_est_tokens: usize,
    pub forwarded_est_tokens: usize,
    pub folded_episode_ids: Vec<String>,
    pub newly_distilled: usize,
    pub breakdown: TokenBreakdown,
    pub recall_hints: Vec<RecallHint>,
}

pub fn extract_text(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if val.is_null() {
        return String::new();
    }
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_array() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                parts.push(s.to_string());
            } else if let Some(obj) = item.as_object() {
                let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if (t == "text" || t == "input_text")
                    && obj.get("text").and_then(|v| v.as_str()).is_some()
                {
                    parts.push(obj["text"].as_str().unwrap().to_string());
                } else if t == "image_url" {
                    let url_hash = obj
                        .get("image_url")
                        .map(stable_hash_json)
                        .unwrap_or_default();
                    parts.push(format!("[image:{url_hash}]"));
                } else if let Ok(serialized) = serde_json::to_string(obj) {
                    parts.push(serialized);
                }
            }
        }
        return parts.join("\n");
    }
    serde_json::to_string(val).unwrap_or_default()
}

pub fn estimate_str_tokens(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    ((s.chars().count() as f64) / 3.5) as usize + 1
}

pub fn estimate_message_tokens(msg: &Value) -> usize {
    let mut chars = extract_text(msg.get("content")).chars().count();
    if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
        chars += rc.chars().count();
    }
    if let Some(tc) = msg.get("tool_calls") {
        if !tc.is_null() {
            chars += serde_json::to_string(tc)
                .map(|s| s.chars().count())
                .unwrap_or(0);
        }
    }
    let mut image_tokens = 0usize;
    if let Some(arr) = msg.get("content").and_then(|v| v.as_array()) {
        for item in arr {
            if item.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                image_tokens += 512;
            }
        }
    }
    (((chars as f64) / 3.5) as usize + 8 + image_tokens).max(4)
}

pub fn estimate_messages_tokens(messages: &[Value]) -> usize {
    messages.iter().map(estimate_message_tokens).sum()
}

pub fn split_system_and_episodes(messages: &[Value]) -> (Vec<Value>, Vec<EpisodeSpan>) {
    let mut system_msgs = Vec::new();
    let mut idx = 0usize;
    while idx < messages.len() {
        let role = messages[idx]
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if role == "system" || role == "developer" {
            system_msgs.push(messages[idx].clone());
            idx += 1;
        } else {
            break;
        }
    }

    let mut episodes = Vec::new();
    let mut current: Vec<Value> = Vec::new();
    for msg in &messages[idx..] {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "user" && !current.is_empty() {
            episodes.push(make_span(current));
            current = vec![msg.clone()];
        } else {
            current.push(msg.clone());
        }
    }
    if !current.is_empty() {
        episodes.push(make_span(current));
    }
    (system_msgs, episodes)
}

fn make_span(msgs: Vec<Value>) -> EpisodeSpan {
    let canon: Vec<Value> = msgs
        .iter()
        .map(|m| {
            json!({
                "role": m.get("role").cloned().unwrap_or(Value::Null),
                "name": m.get("name").cloned().unwrap_or(Value::Null),
                "tool_call_id": m.get("tool_call_id").cloned().unwrap_or(Value::Null),
                "content": extract_text(m.get("content")),
                "tool_calls": m.get("tool_calls").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    let content_hash = stable_hash_json(&Value::Array(canon));
    let estimated_tokens = estimate_messages_tokens(&msgs);
    EpisodeSpan {
        messages: msgs,
        content_hash,
        estimated_tokens,
    }
}

fn extract_workspace(sys_text: &str) -> String {
    static XML_RE: OnceLock<Regex> = OnceLock::new();
    static HDR_RE: OnceLock<Regex> = OnceLock::new();
    if sys_text.is_empty() {
        return String::new();
    }
    let xml = XML_RE.get_or_init(|| Regex::new(r"(?i)<cwd>\s*([^\n<]+?)\s*</cwd>").unwrap());
    if let Some(cap) = xml.captures(sys_text) {
        return cap[1].trim().to_string();
    }
    let hdr = HDR_RE.get_or_init(|| {
        Regex::new(
            r"(?im)^\s*(?:Current working directory|Working Directory|Workspace|cwd)\s*:\s*([^\n]+)",
        )
        .unwrap()
    });
    if let Some(cap) = hdr.captures(sys_text) {
        return cap[1].trim().to_string();
    }
    String::new()
}

pub fn derive_session_id(
    headers: &HashMap<String, String>,
    model: &str,
    prompt_cache_key: Option<&str>,
    system_msgs: &[Value],
    episodes: &[EpisodeSpan],
) -> (String, String, String, bool) {
    let sys_text: String = system_msgs
        .iter()
        .map(|m| extract_text(m.get("content")))
        .collect::<Vec<_>>()
        .join("\n");
    let workspace = extract_workspace(&sys_text);

    let first_user = episodes
        .first()
        .and_then(|e| e.messages.first())
        .map(|m| extract_text(m.get("content")).trim().to_string())
        .unwrap_or_default();
    let preview: String = first_user.chars().take(240).collect();

    let lower_headers: HashMap<String, &str> = headers
        .iter()
        .map(|(k, v)| (k.to_lowercase(), v.as_str()))
        .collect();
    for h in [
        "x-session-id",
        "x-t3-thread-id",
        "x-pi-session",
        "x-pleat-session",
    ] {
        if let Some(val) = lower_headers.get(h) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return (trimmed.to_string(), workspace, preview, true);
            }
        }
    }
    if let Some(pk) = prompt_cache_key {
        let trimmed = pk.trim();
        if !trimmed.is_empty() {
            let h = stable_hash_json(&Value::String(trimmed.to_string()));
            return (format!("pk_{}", &h[..16]), workspace, preview, true);
        }
    }

    let model = if model.trim().is_empty() {
        "default"
    } else {
        model
    };
    let first_user_prefix: String = first_user.chars().take(4000).collect();
    let seed = json!({
        "model": model,
        "workspace": workspace,
        "first_user": first_user_prefix,
    });
    let h = stable_hash_json(&seed);
    (format!("sess_{}", &h[..16]), workspace, preview, false)
}

pub fn render_episode_markdown(messages: &[Value]) -> String {
    let mut blocks = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_uppercase();
        let name = m.get("name").and_then(|v| v.as_str());
        let header = match name {
            Some(n) if !n.is_empty() => format!("## [{i:02}] {role} ({n})"),
            _ => format!("## [{i:02}] {role}"),
        };
        let mut parts = vec![header];
        let text = extract_text(m.get("content")).trim().to_string();
        if !text.is_empty() {
            parts.push(text);
        }
        if let Some(tc) = m.get("tool_calls") {
            if !tc.is_null() {
                if let Ok(tc_str) = serde_json::to_string_pretty(tc) {
                    parts.push(format!("```json\n{tc_str}\n```"));
                }
            }
        }
        blocks.push(parts.join("\n\n"));
    }
    format!("{}\n", blocks.join("\n\n---\n\n"))
}

/// Format the KV-cache-stable bounded tree memory block appended to the system prompt.
/// Returns `(rendered_block, plan_tokens, invariants_tokens, tree_tokens, recent_digests_tokens, recent_ep_ids)`.
#[allow(clippy::too_many_arguments)]
pub fn format_pleat_memory_block(
    session_id: &str,
    plan_md: &str,
    invariants_md: &str,
    tree: &MemoryTree,
    folded_episodes: &[ArchivedEpisode],
    retractions: &HashMap<String, RetractionRecord>,
    recent_digests_count: usize,
    tools_enabled: bool,
    client_owned_tools: bool,
) -> (String, usize, usize, usize, usize, HashSet<String>) {
    let mut lines: Vec<String> = vec![
        "\n\n<pleat_memory>".to_string(),
        format!("Session ID: {session_id}"),
        "You are operating inside a Pleat (bounded hierarchical tree ledger). Older episodes are archived verbatim on disk and rolled into <memory_tree> so your prompt stays compact and sharp.".to_string(),
    ];

    if tools_enabled {
        let mode_label = if client_owned_tools {
            "native Pleat tools"
        } else {
            "handled transparently by the proxy"
        };
        lines.push(format!(
            "Memory tools available ({mode_label}):\n\
            - `pleat_zoom_node(node_id)`: expand a collapsed chapter/epoch node (e.g. N1_0001) from <memory_tree> into its children/digests.\n\
            - `pleat_search_episodes(query, limit)`: exact-symbol & full-text search over all raw archived episodes.\n\
            - `pleat_read_episode(episode_id, offset_chars, max_chars)`: read verbatim archived episode logs.\n\
            - `pleat_update_memory(plan_md, invariants_md, ledger_heading, ledger_bullets, retract_ids, retract_reason, superseded_by)`: update pinned PLAN.md / INVARIANTS.md or retract invalidated episodes/nodes.\n\
            Rule: Use PLAN.md + INVARIANTS.md + <memory_tree> for high-level planning, never repeat rejected approaches without new evidence, ignore RETRACTED branches, and zoom/search instead of guessing exact line numbers, SHAs, or constants."
        ));
    }

    let plan_block = format!("\n<strategic_plan>\n{}\n</strategic_plan>", plan_md.trim());
    let plan_tok = estimate_str_tokens(&plan_block);
    lines.push(plan_block);

    let inv_block = format!(
        "\n<active_invariants>\n{}\n</active_invariants>",
        invariants_md.trim()
    );
    let inv_tok = estimate_str_tokens(&inv_block);
    lines.push(inv_block);

    let tree_tok = if !folded_episodes.is_empty() {
        let map = render_tree_map(tree, folded_episodes, retractions);
        let tree_block = format!("\n<memory_tree>\n{map}\n</memory_tree>");
        let t = estimate_str_tokens(&tree_block);
        lines.push(tree_block);
        t
    } else {
        0
    };

    let active_recent: Vec<&ArchivedEpisode> = folded_episodes
        .iter()
        .rev()
        .filter(|e| !retractions.contains_key(&e.episode_id))
        .take(recent_digests_count)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    let recent_ids: HashSet<String> = active_recent.iter().map(|e| e.episode_id.clone()).collect();

    let digests_tok = if !active_recent.is_empty() {
        let mut digest_blocks = Vec::new();
        for e in active_recent {
            let d = e.parsed_digest();
            let mut b = vec![format!("### {}: {}", e.episode_id, e.topic)];
            if !d.goal.trim().is_empty() {
                b.push(format!("- Goal: {}", d.goal.trim()));
            }
            if !d.outcome.trim().is_empty() {
                b.push(format!("- Outcome: {}", d.outcome.trim()));
            }
            let dec_items: Vec<&str> = d
                .decisions
                .iter()
                .map(String::as_str)
                .filter(|s| !s.trim().is_empty())
                .take(4)
                .collect();
            if !dec_items.is_empty() {
                b.push(format!("- Decisions: {}", dec_items.join("; ")));
            }
            let rej_items: Vec<String> = d
                .rejected_approaches
                .iter()
                .take(4)
                .filter_map(|r| r.format_compact())
                .collect();
            if !rej_items.is_empty() {
                b.push(format!("- Rejected: {}", rej_items.join("; ")));
            }
            let art_items: Vec<&str> = d
                .artifacts
                .iter()
                .map(String::as_str)
                .filter(|s| !s.trim().is_empty())
                .take(6)
                .collect();
            if !art_items.is_empty() {
                b.push(format!("- Artifacts: {}", art_items.join(", ")));
            }
            let open_items: Vec<&str> = d
                .open_questions
                .iter()
                .map(String::as_str)
                .filter(|s| !s.trim().is_empty())
                .take(3)
                .collect();
            if !open_items.is_empty() {
                b.push(format!("- Open: {}", open_items.join("; ")));
            }
            digest_blocks.push(b.join("\n"));
        }
        let block = format!(
            "\n<recent_episode_digests>\n{}\n</recent_episode_digests>",
            digest_blocks.join("\n\n")
        );
        let t = estimate_str_tokens(&block);
        lines.push(block);
        t
    } else {
        0
    };

    lines.push("</pleat_memory>".to_string());
    (
        lines.join("\n"),
        plan_tok,
        inv_tok,
        tree_tok,
        digests_tok,
        recent_ids,
    )
}

fn format_recall_hints_footer(hints: &[RecallHint]) -> String {
    if hints.is_empty() {
        return String::new();
    }
    let mut lines = vec![
        "\n\n<memory_hints>".to_string(),
        "Collapsed archive nodes matching files/symbols in your recent turn (call `pleat_zoom_node` or `pleat_read_episode` if you need verbatim details):".to_string(),
    ];
    for h in hints {
        let loc = match &h.node_id {
            Some(nid) => format!("{nid} / {}", h.target_id),
            None => h.target_id.clone(),
        };
        lines.push(format!(
            "- [{}] {} (matched: {}): {}",
            loc,
            h.topic,
            h.matched_terms.join(", "),
            h.snippet
        ));
    }
    lines.push("</memory_hints>".to_string());
    lines.join("\n")
}

fn group_rounds(msgs: &[Value]) -> Vec<Vec<Value>> {
    let mut rounds: Vec<Vec<Value>> = Vec::new();
    for msg in msgs {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "tool" && !rounds.is_empty() {
            rounds.last_mut().unwrap().push(msg.clone());
        } else {
            rounds.push(vec![msg.clone()]);
        }
    }
    rounds
}

/// Cap an oversized opening user message copy when stamping it onto folded chunks so a huge
/// initial prompt isn't repeated verbatim across every archived chunk.
fn bounded_chunk_header_msg(user_msg: &Value, max_chars: usize) -> Value {
    let text = extract_text(user_msg.get("content"));
    if text.chars().count() <= max_chars {
        return user_msg.clone();
    }
    let truncated: String = text.chars().take(max_chars).collect();
    json!({
        "role": user_msg.get("role").and_then(|v| v.as_str()).unwrap_or("user"),
        "content": format!("{truncated}\n... [truncated in chunk header]"),
    })
}

pub fn split_oversized_active_episode(
    active: &EpisodeSpan,
    max_tokens: usize,
    keep_recent_msgs: usize,
    chunk_target_tokens: Option<usize>,
) -> (Vec<EpisodeSpan>, EpisodeSpan) {
    if active.estimated_tokens <= max_tokens || active.messages.len() <= keep_recent_msgs + 2 {
        return (Vec::new(), active.clone());
    }
    let user_msg = active.messages[0].clone();
    let chunk_user = bounded_chunk_header_msg(&user_msg, 4_000);
    let user_tokens = estimate_message_tokens(&chunk_user);
    let rounds = group_rounds(&active.messages[1..]);
    if rounds.len() <= 1 {
        return (Vec::new(), active.clone());
    }

    let target = chunk_target_tokens.unwrap_or_else(|| (max_tokens / 2).max(1));
    let round_toks: Vec<usize> = rounds.iter().map(|r| estimate_messages_tokens(r)).collect();
    let round_lens: Vec<usize> = rounds.iter().map(|r| r.len()).collect();

    let mut chunks = Vec::new();
    let mut unconsumed_tokens: usize = user_tokens + round_toks.iter().sum::<usize>();
    let mut rem_msgs: usize = round_lens.iter().sum();

    let mut cur_msgs: Vec<Value> = Vec::new();
    let mut cur_tokens = 0usize;
    let mut consumed_idx = 0usize;

    for i in 0..rounds.len() {
        if cur_msgs.is_empty() && unconsumed_tokens <= max_tokens {
            break;
        }
        cur_msgs.extend(rounds[i].iter().cloned());
        cur_tokens += round_toks[i];
        rem_msgs = rem_msgs.saturating_sub(round_lens[i]);
        if cur_tokens >= target {
            if rem_msgs >= keep_recent_msgs && (i + 1) < rounds.len() {
                let mut span_msgs = Vec::with_capacity(cur_msgs.len() + 1);
                span_msgs.push(chunk_user.clone());
                span_msgs.append(&mut cur_msgs);
                chunks.push(make_span(span_msgs));
                unconsumed_tokens = unconsumed_tokens.saturating_sub(cur_tokens);
                cur_tokens = 0;
                consumed_idx = i + 1;
            } else {
                break;
            }
        }
    }

    if chunks.is_empty() {
        return (Vec::new(), active.clone());
    }

    let mut tail_msgs = vec![user_msg];
    for r in &rounds[consumed_idx..] {
        tail_msgs.extend(r.iter().cloned());
    }
    (chunks, make_span(tail_msgs))
}

/// If an oversized episode previously had prefix chunks archived while it was active, strip those
/// already-archived chunks when it completes so we archive only the unarchived tail instead of
/// duplicating its prefix in SQLite / `<memory_tree>`.
fn strip_already_archived_prefix_chunks(
    ep: &EpisodeSpan,
    archived_hashes: &HashSet<String>,
    config: &ProxyConfig,
) -> EpisodeSpan {
    // If the full episode is already archived (e.g., from an earlier run or pre-upgrade DB),
    // keep it as-is so we never re-distill its stripped tail as a duplicate episode.
    if archived_hashes.contains(&ep.content_hash) {
        return ep.clone();
    }
    let chunk_target = config
        .fold_trigger_tokens
        .min((config.active_episode_max_tokens / 2).max(1));
    let (chunks, tail) = split_oversized_active_episode(
        ep,
        config.active_episode_max_tokens,
        config.active_keep_recent_msgs,
        Some(chunk_target),
    );
    if !chunks.is_empty()
        && chunks
            .iter()
            .all(|c| archived_hashes.contains(&c.content_hash))
    {
        tail
    } else {
        ep.clone()
    }
}

/// Prepare the folded prompt messages for an upstream request.
///
/// All blocking SQLite/filesystem operations run via `tokio::task::spawn_blocking`, and
/// `session_lock` is held only around local store commits (never across slow upstream distillation).
#[allow(clippy::too_many_arguments)]
pub async fn prepare_pleat_messages<F, Fut>(
    session_id: &str,
    raw_messages: &[Value],
    pre_split: Option<(Vec<Value>, Vec<EpisodeSpan>)>,
    store: Arc<SessionStore>,
    config: &ProxyConfig,
    mut distill_fn: F,
    client_owned_tools: bool,
) -> FoldResult
where
    F: FnMut(String, String) -> Fut,
    Fut: Future<Output = Value>,
{
    let (system_msgs, episodes) =
        pre_split.unwrap_or_else(|| split_system_and_episodes(raw_messages));
    let orig_tokens = estimate_messages_tokens(raw_messages);

    if episodes.is_empty() {
        return FoldResult {
            session_id: session_id.to_string(),
            messages: raw_messages.to_vec(),
            original_est_tokens: orig_tokens,
            forwarded_est_tokens: orig_tokens,
            folded_episode_ids: Vec::new(),
            newly_distilled: 0,
            breakdown: TokenBreakdown {
                forwarded_total_tokens: orig_tokens,
                ..Default::default()
            },
            recall_hints: Vec::new(),
        };
    }

    let archived_hashes: HashSet<String> = {
        let s = store.clone();
        let sid = session_id.to_string();
        tokio::task::spawn_blocking(move || s.list_episode_hashes(&sid))
            .await
            .unwrap_or_default()
    };
    let completed = &episodes[..episodes.len() - 1];
    let mut active = episodes.last().unwrap().clone();

    // Split oversized active episode first so `hot_completed` budgets against trimmed active size.
    let chunk_target = config
        .fold_trigger_tokens
        .min((config.active_episode_max_tokens / 2).max(1));
    let (early_chunks, trimmed_active) = split_oversized_active_episode(
        &active,
        config.active_episode_max_tokens,
        config.active_keep_recent_msgs,
        Some(chunk_target),
    );
    if !early_chunks.is_empty() {
        active = trimmed_active;
    }

    // Scan contiguous already-folded prefix from index 0 (avoids premature fold on duplicate short turns).
    let mut folded_prefix_len = 0usize;
    for ep in completed {
        let eff = strip_already_archived_prefix_chunks(ep, &archived_hashes, config);
        if archived_hashes.contains(&ep.content_hash) || archived_hashes.contains(&eff.content_hash)
        {
            folded_prefix_len += 1;
        } else {
            break;
        }
    }

    let mut to_fold: Vec<EpisodeSpan> = completed[..folded_prefix_len]
        .iter()
        .map(|ep| strip_already_archived_prefix_chunks(ep, &archived_hashes, config))
        .collect();
    let remaining: Vec<EpisodeSpan> = completed[folded_prefix_len..].to_vec();

    let remaining_tokens: usize =
        remaining.iter().map(|e| e.estimated_tokens).sum::<usize>() + active.estimated_tokens;
    let sys_tokens = estimate_messages_tokens(&system_msgs);
    let needs_fold = (sys_tokens + remaining_tokens) > config.fold_trigger_tokens;

    let mut hot_completed = if needs_fold && !remaining.is_empty() {
        let mut kept: Vec<EpisodeSpan> = Vec::new();
        let mut kept_tokens = active.estimated_tokens;
        for ep in remaining.iter().rev() {
            if kept.len() < config.hot_episodes
                && (kept_tokens + ep.estimated_tokens) <= config.hot_max_tokens
            {
                kept.push(ep.clone());
                kept_tokens += ep.estimated_tokens;
            } else {
                break;
            }
        }
        kept.reverse();
        let fold_count = remaining.len() - kept.len();
        for ep in &remaining[..fold_count] {
            to_fold.push(strip_already_archived_prefix_chunks(
                ep,
                &archived_hashes,
                config,
            ));
        }
        kept
    } else {
        remaining
    };

    if !early_chunks.is_empty() {
        to_fold.extend(early_chunks);
    }

    let lock = store.session_lock(session_id);
    let mut newly_distilled = 0usize;
    let mut failed_to_archive: Vec<EpisodeSpan> = Vec::new();

    for ep in &to_fold {
        if archived_hashes.contains(&ep.content_hash) {
            continue;
        }
        let (already_archived, plan_ver_before) = {
            let s = store.clone();
            let sid = session_id.to_string();
            let hash = ep.content_hash.clone();
            tokio::task::spawn_blocking(move || {
                let exists = s.get_episode_by_hash(&sid, &hash).is_some();
                let ver = if exists {
                    0
                } else {
                    s.get_plan_meta(&sid).plan_version
                };
                (exists, ver)
            })
            .await
            .unwrap_or((false, 1))
        };
        if already_archived {
            continue;
        }

        let raw_md = render_episode_markdown(&ep.messages);
        // Run slow upstream distillation WITHOUT holding `session_lock`.
        let digest = distill_fn(session_id.to_string(), raw_md.clone()).await;

        let _guard = lock.lock().await;
        let s = store.clone();
        let sid = session_id.to_string();
        let hash = ep.content_hash.clone();
        let auto_plan = config.auto_refresh_plan;
        let branch_factor = config.tree_branch_factor;
        let inv_max = config.invariants_max_chars;
        let archive_res = tokio::task::spawn_blocking(move || {
            s.archive_episode(
                &sid,
                &hash,
                &raw_md,
                &digest,
                auto_plan,
                plan_ver_before,
                branch_factor,
                inv_max,
            )
        })
        .await;

        match archive_res {
            Ok(Ok((_, is_new))) => {
                if is_new {
                    newly_distilled += 1;
                }
            }
            Ok(Err(e)) => {
                tracing::error!(
                    session = %session_id,
                    error = %e,
                    "archive_episode failed; keeping episode in hot context to prevent loss"
                );
                failed_to_archive.push(ep.clone());
            }
            Err(e) => {
                tracing::error!(
                    session = %session_id,
                    error = %e,
                    "archive_episode task panicked; keeping episode in hot context"
                );
                failed_to_archive.push(ep.clone());
            }
        }
    }

    if !failed_to_archive.is_empty() {
        failed_to_archive.extend(hot_completed);
        hot_completed = failed_to_archive;
    }

    // Single blocking snapshot for prompt assembly (computes tree once from all_archived + retractions).
    let (all_archived, retractions, tree, plan_md, invariants_md) = {
        let s = store.clone();
        let sid = session_id.to_string();
        let branch_factor = config.tree_branch_factor;
        let inv_max = config.invariants_max_chars;
        tokio::task::spawn_blocking(move || {
            let eps = s.list_episodes(&sid);
            let rets = s.list_retractions(&sid);
            let tree = build_memory_tree(&eps, &rets, branch_factor);
            let plan = s.get_plan(&sid);
            let inv = s.get_invariants(&sid, inv_max);
            (eps, rets, tree, plan, inv)
        })
        .await
        .unwrap_or_else(|_| {
            (
                Vec::new(),
                HashMap::new(),
                build_memory_tree(&[], &HashMap::new(), config.tree_branch_factor),
                String::new(),
                String::new(),
            )
        })
    };

    let (memory_block, plan_tok, inv_tok, tree_tok, digests_tok, recent_ids) =
        format_pleat_memory_block(
            session_id,
            &plan_md,
            &invariants_md,
            &tree,
            &all_archived,
            &retractions,
            config.recent_digests_count,
            config.enable_proxy_tools || client_owned_tools,
            client_owned_tools,
        );
    let memory_total_tok = estimate_str_tokens(&memory_block);

    let mut out_messages: Vec<Value> = Vec::new();
    let base_sys = if !system_msgs.is_empty() {
        let first_role = system_msgs[0]
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("system");
        let merged = system_msgs
            .iter()
            .map(|m| extract_text(m.get("content")))
            .collect::<Vec<_>>()
            .join("\n\n");
        let base_tok = estimate_str_tokens(&merged);
        out_messages
            .push(json!({ "role": first_role, "content": format!("{merged}{memory_block}") }));
        base_tok
    } else {
        out_messages.push(json!({ "role": "system", "content": memory_block.trim_start() }));
        0
    };

    let mut hot_tok = 0usize;
    for ep in &hot_completed {
        hot_tok += ep.estimated_tokens;
        out_messages.extend(ep.messages.iter().cloned());
    }

    let mut active_msgs = active.messages.clone();

    // Opt-in passive recall hints (disabled by default to preserve linear prefix KV caches).
    let mut recall_hints = Vec::new();
    let mut hints_tok = 0usize;
    if config.enable_recall_hints && all_archived.len() > recent_ids.len() {
        let tail_start = active_msgs.len().saturating_sub(3);
        let query_blob: String = active_msgs[tail_start..]
            .iter()
            .map(|m| extract_text(m.get("content")))
            .collect::<Vec<_>>()
            .join("\n");
        recall_hints = compute_passive_recall_hints(
            &query_blob,
            &all_archived,
            &tree,
            &retractions,
            &recent_ids,
            3,
        );
        if !recall_hints.is_empty() {
            let footer = format_recall_hints_footer(&recall_hints);
            if let Some(last_msg) = active_msgs.last_mut() {
                let role = last_msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
                if role == "user" || role == "tool" {
                    if let Some(s) = last_msg.get("content").and_then(|v| v.as_str()) {
                        let appended = format!("{s}{footer}");
                        last_msg["content"] = Value::String(appended);
                        hints_tok = estimate_str_tokens(&footer);
                    } else if let Some(arr) =
                        last_msg.get_mut("content").and_then(|v| v.as_array_mut())
                    {
                        arr.push(json!({ "type": "text", "text": footer }));
                        hints_tok = estimate_str_tokens(&footer);
                    }
                }
            }
        }
    }

    let active_tok = estimate_messages_tokens(&active_msgs);
    out_messages.extend(active_msgs);

    let fwd_tokens = estimate_messages_tokens(&out_messages);
    let breakdown = TokenBreakdown {
        system_base_tokens: base_sys,
        plan_tokens: plan_tok,
        invariants_tokens: inv_tok,
        tree_tokens: tree_tok,
        recent_digests_tokens: digests_tok,
        memory_total_tokens: memory_total_tok,
        hot_completed_tokens: hot_tok,
        active_tokens: active_tok,
        hints_tokens: hints_tok,
        forwarded_total_tokens: fwd_tokens,
    };

    FoldResult {
        session_id: session_id.to_string(),
        messages: out_messages,
        original_est_tokens: orig_tokens,
        forwarded_est_tokens: fwd_tokens,
        folded_episode_ids: all_archived.into_iter().map(|e| e.episode_id).collect(),
        newly_distilled,
        breakdown,
        recall_hints,
    }
}
