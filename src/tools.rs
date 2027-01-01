//! Proxy-handled Pleat memory tools (`pleat_search_episodes`,
//! `pleat_read_episode`, `pleat_zoom_node`, `pleat_update_memory`).

use serde_json::{Value, json};

use crate::config::ProxyConfig;
use crate::store::SessionStore;

pub const PROXY_TOOL_PREFIX: &str = "pleat_";

pub const KNOWN_PROXY_TOOLS: &[&str] = &[
    "pleat_search_episodes",
    "pleat_read_episode",
    "pleat_zoom_node",
    "pleat_update_memory",
];

pub fn is_proxy_tool_name(name: &str) -> bool {
    name.starts_with(PROXY_TOOL_PREFIX)
}

pub fn is_known_proxy_tool(name: &str) -> bool {
    KNOWN_PROXY_TOOLS.contains(&name)
}

pub fn proxy_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "pleat_search_episodes",
                "description": "Search archived raw episode transcripts from earlier in this Pleat (exact symbols, file paths, flags, SHAs, and natural-language queries). Use this instead of guessing details from summaries.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query (symbol, filename, SHA, error string, or topic)." },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 15, "description": "Max matching episodes to return (1-15, default 5)." }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "pleat_read_episode",
                "description": "Read verbatim text from an archived episode log (e.g. EP_0001) by character offset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "episode_id": { "type": "string", "description": "Episode ID such as EP_0001." },
                        "offset_chars": { "type": "integer", "minimum": 0, "description": "Character offset to start reading from (default 0)." },
                        "max_chars": { "type": "integer", "minimum": 256, "maximum": 24000, "description": "Max characters to read (default 8000, max 24000)." }
                    },
                    "required": ["episode_id"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "pleat_zoom_node",
                "description": "Expand a collapsed memory tree node (e.g. N1_0001 or N2_0001) from <memory_tree> into its child nodes or full episode digests.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "node_id": { "type": "string", "description": "Tree node ID such as N1_0001 or N2_0001." }
                    },
                    "required": ["node_id"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "pleat_update_memory",
                "description": "Persist strategic updates into pinned PLAN.md, replace/prune bounded INVARIANTS.md, append LEDGER.md bullets, or retract/tombstone invalidated episodes or tree nodes so dead work cannot leak into future context.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "plan_md": { "type": "string", "description": "Optional full replacement Markdown for PLAN.md (<=40 lines)." },
                        "invariants_md": { "type": "string", "description": "Optional full replacement Markdown for INVARIANTS.md (hard constraints, verified facts, active rejected approaches)." },
                        "ledger_heading": { "type": "string", "description": "Short heading for a new LEDGER.md audit entry." },
                        "ledger_bullets": { "type": "array", "items": { "type": "string" }, "description": "Decision or rejected-approach bullets to append to LEDGER.md." },
                        "retract_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional episode or tree node IDs to tombstone (e.g. ['EP_0001', 'EP_0002'] or ['N1_0001'])." },
                        "retract_reason": { "type": "string", "description": "Reason why retract_ids were invalidated/superseded." },
                        "superseded_by": { "type": "string", "description": "Optional replacement commit, episode, or node ID." }
                    }
                }
            }
        }),
    ]
}

pub fn inject_proxy_tools(existing: Option<&Value>) -> Value {
    let mut tools: Vec<Value> = existing
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let present: std::collections::HashSet<String> = tools
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(|s| s.to_string())
        })
        .collect();
    for schema in proxy_tool_schemas() {
        if let Some(name) = schema
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
        {
            if !present.contains(name) {
                tools.push(schema);
            }
        }
    }
    Value::Array(tools)
}

/// Remove all proxy-owned `pleat_*` tool definitions from an upstream request object.
/// If no external tools remain, deletes `"tools"` (and `"tool_choice"`) so strict OpenAI-compatible
/// servers never receive an invalid `"tools": []`.
pub fn remove_proxy_tools_from_payload(obj: &mut serde_json::Map<String, Value>) {
    let Some(arr) = obj.get("tools").and_then(|v| v.as_array()) else {
        return;
    };
    let filtered: Vec<Value> = arr
        .iter()
        .filter(|t| {
            let name = t
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| t.get("name").and_then(|n| n.as_str()))
                .unwrap_or("");
            !is_known_proxy_tool(name)
        })
        .cloned()
        .collect();
    if filtered.is_empty() {
        obj.remove("tools");
        obj.remove("tool_choice");
    } else {
        obj.insert("tools".into(), Value::Array(filtered));
    }
}

pub fn execute_proxy_tool(
    store: &SessionStore,
    config: &ProxyConfig,
    session_id: &str,
    name: &str,
    args: &Value,
) -> (Value, String) {
    let canonical = store.resolve_session_alias(session_id);
    let obj = match args.as_object() {
        Some(m) => m,
        None => {
            return (
                json!({ "error": "Tool arguments must be a JSON object." }),
                format!("[pleat] {name}: invalid arguments"),
            );
        }
    };

    match name {
        "pleat_search_episodes" => {
            let q = obj.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let limit = obj
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or(5);
            let hits = store.search_episodes(&canonical, q, limit);
            let ep_ids: Vec<&str> = hits
                .iter()
                .filter_map(|h| h.get("episode_id").and_then(|v| v.as_str()))
                .collect();
            let id_list = if ep_ids.is_empty() {
                "none".to_string()
            } else {
                ep_ids.join(", ")
            };
            let q_short: String = q.chars().take(60).collect();
            let status = format!(
                "[pleat] search_episodes(\"{q_short}\") -> {} hit(s) ({id_list})",
                hits.len()
            );
            (json!({ "query": q, "hits": hits }), status)
        }
        "pleat_read_episode" => {
            let eid = obj.get("episode_id").and_then(|v| v.as_str()).unwrap_or("");
            let offset = obj
                .get("offset_chars")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or(0);
            let max_chars = obj
                .get("max_chars")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or(8000);
            let res = store.read_episode(&canonical, eid, offset, max_chars);
            let status = if res.get("error").is_some() {
                format!("[pleat] read_episode({eid}) -> not found")
            } else {
                format!(
                    "[pleat] read_episode({} @{}+{}/{} chars)",
                    res.get("episode_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or(eid),
                    res.get("offset_chars")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                    res.get("returned_chars")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                    res.get("total_chars").and_then(|v| v.as_u64()).unwrap_or(0),
                )
            };
            (res, status)
        }
        "pleat_zoom_node" => {
            let nid = obj.get("node_id").and_then(|v| v.as_str()).unwrap_or("");
            let res = store.zoom_tree_node(&canonical, nid, config.tree_branch_factor);
            let status = if res.get("error").is_some() {
                format!("[pleat] zoom_node({nid}) -> not found")
            } else {
                let child_count = res
                    .get("children")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                format!(
                    "[pleat] zoom_node({}) -> {} child(ren)",
                    res.get("node_id").and_then(|v| v.as_str()).unwrap_or(nid),
                    child_count
                )
            };
            (res, status)
        }
        "pleat_update_memory" => {
            let mut updated: Vec<String> = Vec::new();
            let mut plan_version: Option<i64> = None;

            if let Some(plan_md) = obj.get("plan_md").and_then(|v| v.as_str()) {
                if !plan_md.trim().is_empty() {
                    let cur_seq = store.max_episode_seq(&canonical);
                    if let Ok((true, meta)) =
                        store.write_plan_versioned(&canonical, plan_md, "tool", cur_seq, None)
                    {
                        updated.push("PLAN.md".to_string());
                        plan_version = Some(meta.plan_version);
                    }
                }
            }

            if let Some(inv_md) = obj.get("invariants_md").and_then(|v| v.as_str()) {
                if !inv_md.trim().is_empty()
                    && store
                        .write_invariants(&canonical, inv_md, config.invariants_max_chars)
                        .is_ok()
                {
                    updated.push("INVARIANTS.md".to_string());
                }
            }

            if let Some(arr) = obj.get("ledger_bullets").and_then(|v| v.as_array()) {
                let bullets: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                if !bullets.is_empty() {
                    let heading = obj
                        .get("ledger_heading")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Strategic Update");
                    if store.append_ledger_entry(&canonical, heading, &bullets) {
                        updated.push("LEDGER.md".to_string());
                    }
                }
            }

            let mut retracted: Vec<String> = Vec::new();
            if let Some(arr) = obj.get("retract_ids").and_then(|v| v.as_array()) {
                let ids: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                if !ids.is_empty() {
                    let reason = obj
                        .get("retract_reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("invalidated/superseded");
                    let superseded_by = obj.get("superseded_by").and_then(|v| v.as_str());
                    if let Ok(done) = store.retract_targets(
                        &canonical,
                        &ids,
                        reason,
                        superseded_by,
                        config.tree_branch_factor,
                        config.invariants_max_chars,
                    ) {
                        if !done.is_empty() {
                            retracted = done;
                            updated.push(format!("retracted({})", retracted.join(",")));
                        }
                    }
                }
            }

            let sdir = store.session_dir_path(&canonical);
            let status = format!(
                "[pleat] update_memory -> {}",
                if updated.is_empty() {
                    "no changes".to_string()
                } else {
                    updated.join(", ")
                }
            );
            (
                json!({
                    "ok": true,
                    "updated": updated,
                    "plan_version": plan_version,
                    "retracted": retracted,
                    "plan_path": sdir.join("PLAN.md").to_string_lossy(),
                    "invariants_path": sdir.join("INVARIANTS.md").to_string_lossy(),
                    "ledger_path": sdir.join("LEDGER.md").to_string_lossy(),
                }),
                status,
            )
        }
        _ => (
            json!({ "error": format!("Unknown proxy tool: {name}") }),
            format!("[pleat] unknown tool {name}"),
        ),
    }
}
