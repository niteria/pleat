//! Bounded k-ary rollup tree over archived episodes, tombstoning, and node zooming.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;

use crate::types::{ArchivedEpisode, MemoryTree, RetractionRecord, TreeNode};

pub fn truncate_chars(s: &str, max: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn compact_artifact_label(raw: &str) -> String {
    let s = raw.trim();
    if s.contains('/') && s.len() > 28 {
        if let Some(base) = s.rsplit('/').next() {
            if !base.is_empty() {
                return base.chars().take(32).collect();
            }
        }
    }
    s.chars().take(32).collect()
}

/// Normalize a tree node ID such as `n1_2` or `N1-0002` into canonical `N1_0002`.
pub fn normalize_node_id(raw: &str) -> Option<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)^N(\d+)[_-]?(\d+)$").unwrap());
    let caps = re.captures(raw.trim())?;
    let level: usize = caps[1].parse().ok()?;
    let seq: usize = caps[2].parse().ok()?;
    if level == 0 || seq == 0 {
        return None;
    }
    Some(format!("N{level}_{seq:04}"))
}

fn make_retracted_node(
    node_id: String,
    level: usize,
    seq_num: usize,
    child_ids: Vec<String>,
    start_ep_seq: usize,
    end_ep_seq: usize,
    reason: String,
) -> TreeNode {
    TreeNode {
        node_id,
        level,
        seq_num,
        child_ids,
        start_ep_seq,
        end_ep_seq,
        title: format!("RETRACTED (EP_{start_ep_seq:04}..EP_{end_ep_seq:04})"),
        summary: format!("Retracted: {}", truncate_chars(&reason, 140)),
        artifacts: Vec::new(),
        retracted: true,
        retract_reason: Some(reason),
    }
}

fn collect_unique_artifacts<'a>(sources: impl Iterator<Item = &'a str>, cap: usize) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<String> = Vec::new();
    for raw in sources {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_lowercase()) {
            out.push(trimmed.to_string());
            if out.len() >= cap {
                break;
            }
        }
    }
    out
}

/// Deterministically build a bounded k-ary rollup tree over archived episodes.
///
/// Invariants:
/// - Prefix-anchored grouping (chunks of `branch_factor` from the oldest episode forward):
///   adding new episodes at the tail never alters earlier completed chapters (`N1_0001`, etc.),
///   keeping the rendered tree prefix KV-cache-stable.
/// - `top_level_ids` always partitions 100% of `level1_nodes` across all rollup depths (L1, L2, L3, ...):
///   ungrouped tails from every level are preserved in order from highest to lowest level.
/// - Retracted episodes/nodes are tombstoned and excluded from active summaries and artifacts.
pub fn build_memory_tree(
    episodes: &[ArchivedEpisode],
    retractions: &HashMap<String, RetractionRecord>,
    branch_factor: usize,
) -> MemoryTree {
    let k = branch_factor.max(2);
    let mut nodes: Vec<TreeNode> = Vec::new();

    let retracted_episode_ids: Vec<String> = episodes
        .iter()
        .filter(|e| retractions.contains_key(&e.episode_id))
        .map(|e| e.episode_id.clone())
        .collect();

    if episodes.is_empty() {
        return MemoryTree {
            branch_factor: k,
            episode_count: 0,
            retracted_episode_ids,
            nodes,
            top_level_ids: Vec::new(),
            ungrouped_episode_ids: Vec::new(),
        };
    }

    // Level 1: group complete prefix chunks of size `k` into Chapters (`N1_0001`..)
    let full_l1_groups = episodes.len() / k;
    let mut level1_nodes: Vec<TreeNode> = Vec::with_capacity(full_l1_groups);

    for g in 0..full_l1_groups {
        let slice = &episodes[g * k..(g + 1) * k];
        let node_id = format!("N1_{:04}", g + 1);
        let child_ids: Vec<String> = slice.iter().map(|e| e.episode_id.clone()).collect();
        let start_ep_seq = slice.first().map(|e| e.seq_num).unwrap_or(0);
        let end_ep_seq = slice.last().map(|e| e.seq_num).unwrap_or(0);

        let explicit_retract = retractions.get(&node_id);
        let active_eps: Vec<&ArchivedEpisode> = slice
            .iter()
            .filter(|e| !retractions.contains_key(&e.episode_id))
            .collect();

        if explicit_retract.is_some() || active_eps.is_empty() {
            let reason = explicit_retract
                .map(|r| r.reason.clone())
                .or_else(|| {
                    slice
                        .iter()
                        .find_map(|e| retractions.get(&e.episode_id).map(|r| r.reason.clone()))
                })
                .unwrap_or_else(|| "retracted".to_string());
            level1_nodes.push(make_retracted_node(
                node_id,
                1,
                g + 1,
                child_ids,
                start_ep_seq,
                end_ep_seq,
                reason,
            ));
            continue;
        }

        let mut topics: Vec<String> = Vec::new();
        for e in &active_eps {
            let t = e.topic.trim();
            if !t.is_empty() && !topics.iter().any(|x| x.eq_ignore_ascii_case(t)) {
                topics.push(t.to_string());
            }
        }
        let title = if topics.len() <= 2 {
            truncate_chars(&topics.join(" -> "), 72)
        } else {
            truncate_chars(
                &format!("{} -> {}", topics.first().unwrap(), topics.last().unwrap()),
                72,
            )
        };

        let last_active = active_eps.last().unwrap();
        let last_digest = last_active.parsed_digest();
        let last_outcome = if !last_digest.outcome.trim().is_empty() {
            last_digest.outcome.as_str()
        } else if !last_digest.goal.trim().is_empty() {
            last_digest.goal.as_str()
        } else {
            last_active.topic.as_str()
        };
        let retracted_note = if active_eps.len() < slice.len() {
            format!(" [{} retracted]", slice.len() - active_eps.len())
        } else {
            String::new()
        };
        let summary = format!("{}{}", truncate_chars(last_outcome, 170), retracted_note);

        let parsed_digests: Vec<Vec<String>> = active_eps
            .iter()
            .rev()
            .map(|e| e.parsed_digest().artifacts)
            .collect();
        let artifacts = collect_unique_artifacts(
            parsed_digests
                .iter()
                .flat_map(|v| v.iter().map(String::as_str)),
            8,
        );

        level1_nodes.push(TreeNode {
            node_id,
            level: 1,
            seq_num: g + 1,
            child_ids,
            start_ep_seq,
            end_ep_seq,
            title,
            summary,
            artifacts,
            retracted: false,
            retract_reason: None,
        });
    }

    let ungrouped_episode_ids: Vec<String> = episodes[full_l1_groups * k..]
        .iter()
        .map(|e| e.episode_id.clone())
        .collect();

    nodes.extend(level1_nodes.clone());

    // Higher levels (N2, N3, ...): roll up full groups of `k` child nodes once we have >= k+2
    // nodes at the current level, preserving ungrouped tails from EVERY level so no chapters drop.
    let mut current_level_nodes = level1_nodes;
    let mut level = 2usize;
    let mut level_tails: Vec<Vec<String>> = Vec::new();

    while current_level_nodes.len() >= k + 2 {
        let full_groups = current_level_nodes.len() / k;
        let mut next_level: Vec<TreeNode> = Vec::with_capacity(full_groups);
        for g in 0..full_groups {
            let slice = &current_level_nodes[g * k..(g + 1) * k];
            let node_id = format!("N{level}_{:04}", g + 1);
            let child_ids: Vec<String> = slice.iter().map(|n| n.node_id.clone()).collect();
            let start_ep_seq = slice.first().map(|n| n.start_ep_seq).unwrap_or(0);
            let end_ep_seq = slice.last().map(|n| n.end_ep_seq).unwrap_or(0);

            let explicit_retract = retractions.get(&node_id);
            let active_children: Vec<&TreeNode> = slice.iter().filter(|n| !n.retracted).collect();

            if explicit_retract.is_some() || active_children.is_empty() {
                let reason = explicit_retract
                    .map(|r| r.reason.clone())
                    .or_else(|| slice.iter().find_map(|n| n.retract_reason.clone()))
                    .unwrap_or_else(|| "retracted".to_string());
                next_level.push(make_retracted_node(
                    node_id,
                    level,
                    g + 1,
                    child_ids,
                    start_ep_seq,
                    end_ep_seq,
                    reason,
                ));
                continue;
            }

            let first_t = &active_children.first().unwrap().title;
            let last_c = active_children.last().unwrap();
            let title = if active_children.len() == 1 {
                first_t.clone()
            } else {
                truncate_chars(&format!("{first_t} => {}", last_c.title), 78)
            };
            let summary = truncate_chars(&last_c.summary, 180);
            let artifacts = collect_unique_artifacts(
                active_children
                    .iter()
                    .rev()
                    .flat_map(|c| c.artifacts.iter().map(String::as_str)),
                10,
            );

            next_level.push(TreeNode {
                node_id,
                level,
                seq_num: g + 1,
                child_ids,
                start_ep_seq,
                end_ep_seq,
                title,
                summary,
                artifacts,
                retracted: false,
                retract_reason: None,
            });
        }

        let tail_start = full_groups * k;
        let tail: Vec<String> = current_level_nodes[tail_start..]
            .iter()
            .map(|n| n.node_id.clone())
            .collect();
        if !tail.is_empty() {
            level_tails.push(tail);
        }

        nodes.extend(next_level.clone());
        current_level_nodes = next_level;
        level += 1;
    }

    // Build chronological frontier: topmost level nodes followed by tails from highest to lowest level.
    let mut top_level_ids: Vec<String> = current_level_nodes
        .iter()
        .map(|n| n.node_id.clone())
        .collect();
    for tail in level_tails.into_iter().rev() {
        top_level_ids.extend(tail);
    }

    MemoryTree {
        branch_factor: k,
        episode_count: episodes.len(),
        retracted_episode_ids,
        nodes,
        top_level_ids,
        ungrouped_episode_ids,
    }
}

/// Collect a tree node ID plus all of its descendant node IDs and leaf `EP_XXXX` IDs.
pub fn collect_subtree_target_ids(tree: &MemoryTree, root_node_id: &str) -> Vec<String> {
    let node_by_id: HashMap<&str, &TreeNode> =
        tree.nodes.iter().map(|n| (n.node_id.as_str(), n)).collect();
    let mut visited: HashSet<String> = HashSet::new();
    let mut stack: Vec<String> = vec![root_node_id.to_string()];
    let mut out: Vec<String> = Vec::new();

    while let Some(curr) = stack.pop() {
        if !visited.insert(curr.clone()) {
            continue;
        }
        out.push(curr.clone());
        if let Some(node) = node_by_id.get(curr.as_str()) {
            for cid in &node.child_ids {
                stack.push(cid.clone());
            }
        }
    }
    out
}

/// Render a compact, bounded, high-entropy tree map for `<memory_tree>`.
pub fn render_tree_map(
    tree: &MemoryTree,
    episodes: &[ArchivedEpisode],
    retractions: &HashMap<String, RetractionRecord>,
) -> String {
    if tree.top_level_ids.is_empty() && tree.ungrouped_episode_ids.is_empty() {
        return "(No archived episodes yet.)".to_string();
    }
    let node_by_id: HashMap<&str, &TreeNode> =
        tree.nodes.iter().map(|n| (n.node_id.as_str(), n)).collect();
    let ep_by_id: HashMap<&str, &ArchivedEpisode> = episodes
        .iter()
        .map(|e| (e.episode_id.as_str(), e))
        .collect();

    let mut lines: Vec<String> = Vec::new();
    for nid in &tree.top_level_ids {
        if let Some(node) = node_by_id.get(nid.as_str()) {
            if node.retracted {
                lines.push(format!(
                    "- [{} EP_{:04}..EP_{:04}] RETRACTED: {}",
                    node.node_id,
                    node.start_ep_seq,
                    node.end_ep_seq,
                    node.retract_reason
                        .as_deref()
                        .unwrap_or("superseded/retracted")
                ));
            } else {
                let art_tags: Vec<String> = node
                    .artifacts
                    .iter()
                    .take(4)
                    .map(|a| compact_artifact_label(a))
                    .collect();
                let art_suffix = if art_tags.is_empty() {
                    String::new()
                } else {
                    format!(" | keys: {}", art_tags.join(", "))
                };
                lines.push(format!(
                    "- [{} EP_{:04}..EP_{:04}] {}: {}{}",
                    node.node_id,
                    node.start_ep_seq,
                    node.end_ep_seq,
                    node.title,
                    truncate_chars(&node.summary, 110),
                    art_suffix
                ));
            }
        }
    }

    for eid in &tree.ungrouped_episode_ids {
        if let Some(ep) = ep_by_id.get(eid.as_str()) {
            if let Some(ret) = retractions.get(eid) {
                lines.push(format!("- [{}] RETRACTED: {}", ep.episode_id, ret.reason));
            } else {
                lines.push(format!(
                    "- [{}] {} ({} chars)",
                    ep.episode_id, ep.topic, ep.raw_chars
                ));
            }
        }
    }

    lines.join("\n")
}

/// Expand one tree node (`N1_0001`, `N2_0001`, ...) into its children (sub-nodes or leaf digests).
pub fn zoom_node(
    tree: &MemoryTree,
    episodes: &[ArchivedEpisode],
    retractions: &HashMap<String, RetractionRecord>,
    node_id: &str,
) -> Value {
    let needle = normalize_node_id(node_id).unwrap_or_else(|| node_id.trim().to_uppercase());
    let node_by_id: HashMap<&str, &TreeNode> =
        tree.nodes.iter().map(|n| (n.node_id.as_str(), n)).collect();
    let ep_by_id: HashMap<&str, &ArchivedEpisode> = episodes
        .iter()
        .map(|e| (e.episode_id.as_str(), e))
        .collect();

    let Some(node) = node_by_id.get(needle.as_str()) else {
        let available: Vec<&str> = tree.nodes.iter().map(|n| n.node_id.as_str()).collect();
        return serde_json::json!({
            "error": format!("Tree node '{}' not found.", node_id),
            "available_nodes": available,
        });
    };

    let mut children: Vec<Value> = Vec::new();
    for cid in &node.child_ids {
        if let Some(child_node) = node_by_id.get(cid.as_str()) {
            children.push(serde_json::json!({
                "kind": "tree_node",
                "node_id": child_node.node_id,
                "level": child_node.level,
                "ep_range": format!("EP_{:04}..EP_{:04}", child_node.start_ep_seq, child_node.end_ep_seq),
                "title": child_node.title,
                "summary": child_node.summary,
                "artifacts": child_node.artifacts,
                "retracted": child_node.retracted,
                "retract_reason": child_node.retract_reason,
            }));
        } else if let Some(ep) = ep_by_id.get(cid.as_str()) {
            let ret = retractions.get(&ep.episode_id);
            children.push(serde_json::json!({
                "kind": "episode",
                "episode_id": ep.episode_id,
                "topic": ep.topic,
                "raw_chars": ep.raw_chars,
                "retracted": ret.is_some(),
                "retract_reason": ret.map(|r| r.reason.as_str()),
                "digest": ep.digest,
            }));
        }
    }

    serde_json::json!({
        "node_id": node.node_id,
        "level": node.level,
        "ep_range": format!("EP_{:04}..EP_{:04}", node.start_ep_seq, node.end_ep_seq),
        "title": node.title,
        "summary": node.summary,
        "artifacts": node.artifacts,
        "retracted": node.retracted,
        "retract_reason": node.retract_reason,
        "children": children,
    })
}
