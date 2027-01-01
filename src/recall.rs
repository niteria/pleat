//! High-entropy signal extraction, optional passive recall hint matching,
//! and bounded `INVARIANTS.md` synthesis.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

use crate::tree::truncate_chars;
use crate::types::{ArchivedEpisode, MemoryTree, RecallHint, RetractionRecord};

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_./:-]{3,}").unwrap())
}

fn sha_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b[0-9a-f]{7,12}\b").unwrap())
}

/// Extract high-signal technical identifiers (filenames, paths, hex constants, commit SHAs,
/// snake_case/CamelCase symbols) from text for zero-LLM-cost passive recall hints.
pub fn extract_signal_terms(text: &str) -> HashSet<String> {
    static STOP: OnceLock<HashSet<&'static str>> = OnceLock::new();
    let stop = STOP.get_or_init(|| {
        [
            "the", "and", "for", "with", "from", "that", "this", "not", "use", "using", "used",
            "into", "only", "still", "was", "were", "are", "has", "have", "had", "its", "all",
            "but", "instead", "rather", "than", "via", "per", "when", "then", "true", "false",
            "none", "null", "some", "json", "text", "bash", "test", "main", "head", "origin",
            "master", "error", "status", "result", "output", "input", "file", "files", "line",
            "lines", "code", "run", "build", "check", "update", "write", "read", "edit",
        ]
        .into_iter()
        .collect()
    });

    let mut terms = HashSet::new();
    for m in token_re().find_iter(text) {
        let raw = m
            .as_str()
            .trim_matches(|c: char| matches!(c, '.' | ':' | '-' | '/'));
        if raw.len() < 3 {
            continue;
        }
        let lower = raw.to_lowercase();
        if stop.contains(lower.as_str()) {
            continue;
        }
        let has_sep =
            raw.contains('/') || raw.contains('.') || raw.contains('_') || raw.contains('-');
        let has_digit = raw.chars().any(|c| c.is_ascii_digit());
        let has_upper_inner = raw.chars().skip(1).any(|c| c.is_ascii_uppercase());
        if has_sep || has_digit || has_upper_inner || raw.len() >= 7 {
            terms.insert(lower.clone());
            // Also index basename of paths like `/path/to/module.rs` -> `module.rs`
            if let Some(base) = lower.rsplit('/').next() {
                if base.len() >= 4 && !stop.contains(base) {
                    terms.insert(base.to_string());
                }
            }
        }
    }
    for m in sha_re().find_iter(text) {
        let s = m.as_str();
        if s.chars().any(|c| c.is_ascii_digit()) && s.chars().any(|c| c.is_ascii_alphabetic()) {
            terms.insert(s.to_string());
        }
    }
    terms
}

/// Find up to `max_hints` older (not in `excluded_episode_ids`, non-retracted) archived episodes
/// matching high-signal file paths, SHAs, or symbols present in `query_text`.
pub fn compute_passive_recall_hints(
    query_text: &str,
    episodes: &[ArchivedEpisode],
    tree: &MemoryTree,
    retractions: &HashMap<String, RetractionRecord>,
    excluded_episode_ids: &HashSet<String>,
    max_hints: usize,
) -> Vec<RecallHint> {
    if query_text.trim().is_empty() || episodes.is_empty() || max_hints == 0 {
        return Vec::new();
    }

    let query_terms = extract_signal_terms(query_text);
    if query_terms.is_empty() {
        return Vec::new();
    }

    let mut ep_to_l1: HashMap<&str, &str> = HashMap::new();
    for node in &tree.nodes {
        if node.level == 1 {
            for cid in &node.child_ids {
                ep_to_l1.insert(cid.as_str(), node.node_id.as_str());
            }
        }
    }

    let mut scored: Vec<(usize, usize, RecallHint)> = Vec::new();

    for ep in episodes {
        if retractions.contains_key(&ep.episode_id) || excluded_episode_ids.contains(&ep.episode_id)
        {
            continue;
        }
        let digest = ep.parsed_digest();
        let mut ep_blob = String::new();
        ep_blob.push_str(&ep.topic);
        ep_blob.push('\n');
        for a in &digest.artifacts {
            ep_blob.push_str(a);
            ep_blob.push('\n');
        }
        if !digest.outcome.is_empty() {
            ep_blob.push_str(&digest.outcome);
            ep_blob.push('\n');
        }
        for d in &digest.decisions {
            ep_blob.push_str(d);
            ep_blob.push('\n');
        }

        let ep_terms = extract_signal_terms(&ep_blob);
        let art_terms: HashSet<String> = digest
            .artifacts
            .iter()
            .flat_map(|a| extract_signal_terms(a))
            .collect();

        let mut matched: Vec<String> = Vec::new();
        let mut score = 0usize;
        for qt in &query_terms {
            if art_terms.contains(qt) {
                score += 4;
                matched.push(qt.clone());
            } else if ep_terms.contains(qt) {
                score += 1;
                matched.push(qt.clone());
            }
        }

        if score >= 3 && !matched.is_empty() {
            matched.sort();
            matched.dedup();
            let outcome = if !digest.outcome.is_empty() {
                digest.outcome.as_str()
            } else {
                ep.topic.as_str()
            };
            scored.push((
                score,
                ep.seq_num,
                RecallHint {
                    target_id: ep.episode_id.clone(),
                    node_id: ep_to_l1
                        .get(ep.episode_id.as_str())
                        .map(|s| (*s).to_string()),
                    topic: ep.topic.clone(),
                    matched_terms: matched.into_iter().take(4).collect(),
                    snippet: truncate_chars(outcome, 130),
                },
            ));
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    scored
        .into_iter()
        .take(max_hints)
        .map(|(_, _, hint)| hint)
        .collect()
}

/// Build a bounded `INVARIANTS.md` from non-retracted episodes.
///
/// Selects the freshest decisions and rejected approaches up to `max_chars` (counted in Unicode
/// scalar values, strictly including headings), then emits each section in chronological order
/// so earlier lines stay prefix-stable as new episodes fold.
pub fn synthesize_bounded_invariants(
    episodes: &[ArchivedEpisode],
    retractions: &HashMap<String, RetractionRecord>,
    max_chars: usize,
) -> String {
    let header = "# Active Invariants & Rejected Approaches\n\n\
        *Non-compressed hard constraints, verified facts, and dead ends. Editable via `pleat_update_memory(invariants_md=...)`.*\n\n";
    let dec_heading = "## Active Decisions & Verified Facts\n";
    let rej_heading = "\n## Rejected Approaches (Do Not Repeat Without New Evidence)\n";
    let empty_line = "*(None recorded yet.)*\n";

    let mut decisions: Vec<String> = Vec::new();
    let mut rejected: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // Select newest-first so current truths win when the budget is full.
    for ep in episodes.iter().rev() {
        if retractions.contains_key(&ep.episode_id) {
            continue;
        }
        let digest = ep.parsed_digest();
        for s in &digest.decisions {
            let s = s.trim();
            if !s.is_empty() && seen.insert(s.to_lowercase()) {
                decisions.push(format!("- [{}] {}", ep.episode_id, truncate_chars(s, 180)));
            }
        }
        for r in &digest.rejected_approaches {
            if let Some(bullet) = r.format_ledger() {
                if seen.insert(bullet.to_lowercase()) {
                    rejected.push(format!(
                        "- [{}] {}",
                        ep.episode_id,
                        truncate_chars(&bullet, 180)
                    ));
                }
            }
        }
    }

    let overhead_chars =
        header.chars().count() + dec_heading.chars().count() + rej_heading.chars().count();
    let body_budget = max_chars.saturating_sub(overhead_chars);
    let dec_budget = body_budget * 55 / 100;
    let rej_budget = body_budget.saturating_sub(dec_budget);

    let mut chosen_dec: Vec<String> = Vec::new();
    let mut used_dec = 0usize;
    for line in &decisions {
        let cost = line.chars().count() + 1;
        if used_dec + cost > dec_budget {
            break;
        }
        chosen_dec.push(line.clone());
        used_dec += cost;
    }
    // Reverse back to chronological order so prefix lines stay stable across folds.
    chosen_dec.reverse();

    let mut chosen_rej: Vec<String> = Vec::new();
    let mut used_rej = 0usize;
    for line in &rejected {
        let cost = line.chars().count() + 1;
        if used_rej + cost > rej_budget {
            break;
        }
        chosen_rej.push(line.clone());
        used_rej += cost;
    }
    chosen_rej.reverse();

    let mut out = String::with_capacity(max_chars.min(16_384));
    out.push_str(header);
    out.push_str(dec_heading);
    if chosen_dec.is_empty() {
        out.push_str(empty_line);
    } else {
        for line in &chosen_dec {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str(rej_heading);
    if chosen_rej.is_empty() {
        out.push_str(empty_line);
    } else {
        for line in &chosen_rej {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Remove any bullet lines referencing retracted `[EP_XXXX]` IDs from a manually curated
/// `INVARIANTS.md` without discarding the user's or model's manual edits.
pub fn strip_retracted_lines(invariants_md: &str, retracted_ids: &HashSet<String>) -> String {
    if retracted_ids.is_empty() {
        return invariants_md.to_string();
    }
    let kept: Vec<&str> = invariants_md
        .lines()
        .filter(|line| {
            !retracted_ids
                .iter()
                .any(|id| line.contains(&format!("[{id}]")))
        })
        .collect();
    let mut out = kept.join("\n");
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}
