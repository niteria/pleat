//! Strategic Episode Distiller (LLM summarization with retry + extractive fallback).

use std::collections::BTreeSet;
use std::sync::OnceLock;

use regex::Regex;
use serde_json::{Value, json};

use crate::config::ProxyConfig;
use crate::upstream::UpstreamClient;

pub const DISTILL_SYSTEM_PROMPT: &str = r#"You are a concise strategic archivist for a long-running software engineering session.
Given the current pinned PLAN.md (if provided) and one completed episode transcript (user request, tool runs, edits, benchmarks, and final reply),
distill the episode into a single strict JSON object with these exact keys:
{
  "topic": "3-6 word concise title",
  "goal": "1 sentence describing what was requested",
  "outcome": "1-3 sentences with exact verified outcomes, metrics, or root causes",
  "decisions": ["architectural or strategic decisions made"],
  "rejected_approaches": [{"approach": "what was tried/considered", "why_rejected": "exact reason/metric"}],
  "artifacts": ["exact file paths, commits, PRs, commands, or URLs touched"],
  "open_questions": ["remaining follow-ups or unresolved risks"],
  "plan_md": "Set to null for routine debugging/recon episodes. ONLY emit a replacement Markdown string (<=25 lines, <=2200 chars, properly JSON-escaped with \n) if high-level goals, active architecture, verified milestone status, or open next steps materially changed."
}
Rules:
- Output ONLY valid JSON (no markdown fences, no commentary).
- Preserve exact filenames, symbol names, numbers, and WHY dead ends failed.
- Keep every array short (0-5 high-signal items).
- Default plan_md to null unless a milestone completed or strategy pivoted; when updating plan_md, preserve lasting user rules/constraints while trimming obsolete details so PLAN.md stays compact."#;

/// Slice head and tail by char count without allocating a `Vec<char>`.
fn excerpt_head_tail(raw_markdown: &str, max_input_chars: usize) -> String {
    let total_chars = raw_markdown.chars().count();
    if total_chars <= max_input_chars {
        return raw_markdown.to_string();
    }
    let half = max_input_chars / 2 - 200;
    let head_end = raw_markdown
        .char_indices()
        .nth(half)
        .map(|(idx, _)| idx)
        .unwrap_or(raw_markdown.len());
    let tail_start = raw_markdown
        .char_indices()
        .nth(total_chars.saturating_sub(half))
        .map(|(idx, _)| idx)
        .unwrap_or(raw_markdown.len());
    format!(
        "{}\n\n... [{} chars truncated in middle; full text archived] ...\n\n{}",
        &raw_markdown[..head_end],
        total_chars.saturating_sub(2 * half),
        &raw_markdown[tail_start..]
    )
}

pub async fn distill_episode(
    client: &UpstreamClient,
    config: &ProxyConfig,
    upstream_model: &str,
    raw_markdown: &str,
    current_plan_md: Option<&str>,
    auth_override: Option<&str>,
) -> Value {
    let excerpt = excerpt_head_tail(raw_markdown, 96_000);
    let distill_model = config.resolve_distill_model(upstream_model);
    let want_plan = current_plan_md.is_some() && config.auto_refresh_plan;

    match run_distill_once(
        client,
        config,
        &distill_model,
        &excerpt,
        raw_markdown,
        if want_plan { current_plan_md } else { None },
        auth_override,
    )
    .await
    {
        Ok(digest) => return digest,
        Err(reason) => {
            tracing::warn!("distill attempt 1 failed ({reason})");
        }
    }

    if want_plan {
        match run_distill_once(
            client,
            config,
            &distill_model,
            &excerpt,
            raw_markdown,
            None,
            auth_override,
        )
        .await
        {
            Ok(digest) => {
                tracing::info!("distill retry without plan_md succeeded");
                return digest;
            }
            Err(reason2) => {
                tracing::warn!("distill retry failed ({reason2}); using extractive fallback");
            }
        }
    }

    fallback_extractive_digest(raw_markdown)
}

async fn run_distill_once(
    client: &UpstreamClient,
    config: &ProxyConfig,
    distill_model: &str,
    excerpt: &str,
    raw_markdown: &str,
    plan_opt: Option<&str>,
    auth_override: Option<&str>,
) -> Result<Value, String> {
    let user_content = if let Some(plan) = plan_opt {
        let trimmed: String = plan.trim().chars().take(3000).collect();
        format!(
            "<current_plan_md>\n{trimmed}\n</current_plan_md>\n\n<episode_transcript>\n{excerpt}\n</episode_transcript>"
        )
    } else {
        format!("Set \"plan_md\": null.\n\n<episode_transcript>\n{excerpt}\n</episode_transcript>")
    };

    let mut payload = json!({
        "model": distill_model,
        "messages": [
            { "role": "system", "content": DISTILL_SYSTEM_PROMPT },
            { "role": "user", "content": user_content },
        ],
        "temperature": 0.0,
        "max_tokens": config.distill_max_tokens,
        "stream": false,
    });
    if let Some(effort) = config.distill_reasoning_effort.as_deref() {
        payload["reasoning_effort"] = Value::String(effort.to_string());
    }

    let (status, data) = client
        .post_json(
            "/chat/completions",
            &payload,
            config.distill_timeout_sec,
            auth_override,
        )
        .await?;
    if status != 200 {
        return Err(format!("http_status={status}"));
    }
    let content = data
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let parsed = extract_json_object(content).ok_or_else(|| {
        format!(
            "json_parse_failed len={} tail={:?}",
            content.len(),
            content
                .chars()
                .rev()
                .take(120)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
        )
    })?;
    Ok(normalize_digest(&parsed, raw_markdown))
}

fn strip_think_blocks(text: &str) -> String {
    static THINK_RE: OnceLock<Regex> = OnceLock::new();
    let re = THINK_RE.get_or_init(|| Regex::new(r"(?is)<think>.*?</think>").unwrap());
    re.replace_all(text, "").into_owned()
}

/// Extract a JSON object from model output, tolerating `<think>...</think>`, markdown fences,
/// or surrounding prose with stray braces by scanning balanced `{...}` spans.
pub fn extract_json_object(text: &str) -> Option<Value> {
    let cleaned = strip_think_blocks(text);
    let mut s = cleaned.trim().to_string();
    if s.starts_with("```") {
        if let Some(idx) = s.find('\n') {
            s = s[idx + 1..].to_string();
        }
        if let Some(stripped) = s.strip_suffix("```") {
            s = stripped.trim().to_string();
        }
    }
    if let Ok(v) = serde_json::from_str::<Value>(&s) {
        if v.is_object() {
            return Some(v);
        }
    }

    // Scan balanced `{...}` candidates (respecting JSON string literals) and return the last valid object.
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut start_idx: Option<usize> = None;
    let mut last_valid: Option<Value> = None;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start_idx = Some(i);
                }
                depth += 1;
            }
            b'}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(st) = start_idx {
                        if let Ok(v) = serde_json::from_str::<Value>(&s[st..=i]) {
                            if v.is_object() {
                                last_valid = Some(v);
                            }
                        }
                    }
                    start_idx = None;
                }
            }
            _ => {}
        }
    }

    if last_valid.is_some() {
        return last_valid;
    }

    if let (Some(start), Some(end)) = (s.find('{'), s.rfind('}')) {
        if end > start {
            if let Ok(v) = serde_json::from_str::<Value>(&s[start..=end]) {
                if v.is_object() {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn normalize_digest(obj: &Value, raw_markdown: &str) -> Value {
    // Compute extractive fallback lazily only if at least one required field is missing.
    let fb_cache: OnceLock<Value> = OnceLock::new();
    let get_fb = |key: &str| -> Option<&Value> {
        fb_cache
            .get_or_init(|| fallback_extractive_digest(raw_markdown))
            .get(key)
    };

    let get_str = |key: &str, max: usize| -> String {
        if let Some(s) = obj
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return s.chars().take(max).collect();
        }
        get_fb(key)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .chars()
            .take(max)
            .collect()
    };

    let get_arr = |key: &str, max: usize, fallback_arr: bool| -> Vec<Value> {
        if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
            arr.iter().take(max).cloned().collect()
        } else if fallback_arr {
            get_fb(key)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().take(max).cloned().collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    };

    let mut map = serde_json::Map::new();
    map.insert("topic".into(), Value::String(get_str("topic", 100)));
    map.insert("goal".into(), Value::String(get_str("goal", 300)));
    map.insert("outcome".into(), Value::String(get_str("outcome", 600)));
    map.insert(
        "decisions".into(),
        Value::Array(get_arr("decisions", 6, false)),
    );
    map.insert(
        "rejected_approaches".into(),
        Value::Array(get_arr("rejected_approaches", 6, false)),
    );
    map.insert(
        "artifacts".into(),
        Value::Array(get_arr("artifacts", 10, true)),
    );
    map.insert(
        "open_questions".into(),
        Value::Array(get_arr("open_questions", 5, false)),
    );

    if let Some(plan) = obj.get("plan_md").and_then(|v| v.as_str()) {
        let trimmed = plan.trim();
        if trimmed.len() >= 40 && trimmed.contains('#') {
            map.insert(
                "plan_md".into(),
                Value::String(trimmed.chars().take(4000).collect()),
            );
        }
    }
    Value::Object(map)
}

pub fn fallback_extractive_digest(raw_markdown: &str) -> Value {
    static WORD_RE: OnceLock<Regex> = OnceLock::new();
    static PATH_RE: OnceLock<Regex> = OnceLock::new();
    let word_re = WORD_RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_./-]+").unwrap());
    let path_re = PATH_RE
        .get_or_init(|| Regex::new(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]+").unwrap());

    let sections: Vec<&str> = raw_markdown.split("\n\n---\n\n").collect();
    let first = sections.first().copied().unwrap_or(raw_markdown);
    let last = sections.last().copied().unwrap_or(raw_markdown);

    let first_text: String = first
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("## "))
        .collect::<Vec<_>>()
        .join(" ");
    let last_text: String = last
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("## "))
        .collect::<Vec<_>>()
        .join(" ");

    let goal: String = if first_text.is_empty() {
        "Episode task".to_string()
    } else {
        first_text.chars().take(220).collect()
    };

    let topic_words: Vec<&str> = word_re
        .find_iter(&goal)
        .take(6)
        .map(|m| m.as_str())
        .collect();
    let topic: String = if topic_words.is_empty() {
        "Archived episode".to_string()
    } else {
        topic_words.join(" ").chars().take(60).collect()
    };
    let outcome: String = if last_text.is_empty() {
        "Completed (see archived transcript).".to_string()
    } else {
        last_text.chars().take(360).collect()
    };

    let artifacts: Vec<Value> = path_re
        .find_iter(raw_markdown)
        .map(|m| m.as_str().to_string())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .take(8)
        .map(Value::String)
        .collect();

    json!({
        "topic": topic,
        "goal": goal,
        "outcome": outcome,
        "decisions": [],
        "rejected_approaches": [],
        "artifacts": artifacts,
        "open_questions": [],
    })
}
