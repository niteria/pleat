//! Read-only offline replay tool comparing flat prefix growth vs bounded hierarchical tree memory
//! on an existing `pleat.sqlite` database (strictly zero modification to live data).

use std::collections::HashMap;
use std::path::PathBuf;

use clap::Parser;
use pleat::episodes::{estimate_str_tokens, format_pleat_memory_block};
use pleat::recall::{compute_passive_recall_hints, synthesize_bounded_invariants};
use pleat::store::SessionStore;
use pleat::tree::{build_memory_tree, zoom_node};
use pleat::types::{ArchivedEpisode, RetractionRecord};

#[derive(Debug, Parser)]
#[command(
    name = "replay",
    about = "Read-only offline prefix & recall benchmark on a pleat data directory"
)]
struct ReplayArgs {
    #[arg(long)]
    data_dir: PathBuf,
    #[arg(long)]
    session_id: String,
    #[arg(long, default_value_t = 4)]
    branch_factor: usize,
    #[arg(long, default_value_t = 6)]
    recent_digests: usize,
    #[arg(long, default_value_t = 8000)]
    invariants_max_chars: usize,
    /// Optional recall queries to evaluate against collapsed archive episodes (repeatable).
    #[arg(long = "needle")]
    needles: Vec<String>,
    /// Optional episode sequence range to simulate tombstoning, e.g. `10..=15`.
    #[arg(long)]
    retract_range: Option<String>,
}

fn estimate_flat_prefix_tokens(
    plan_md: &str,
    ledger_md: &str,
    episodes: &[ArchivedEpisode],
) -> usize {
    let mut s = String::new();
    s.push_str(plan_md);
    s.push_str(ledger_md);
    for e in episodes {
        s.push_str(&format!(
            "- {}: {} ({} chars)\n",
            e.episode_id, e.topic, e.raw_chars
        ));
    }
    let start = episodes.len().saturating_sub(24);
    for e in &episodes[start..] {
        s.push_str(&format!("### {}: {}\n", e.episode_id, e.topic));
        s.push_str(&e.digest.to_string());
        s.push('\n');
    }
    estimate_str_tokens(&s) + 180
}

fn parse_range(spec: &str) -> Option<(usize, usize)> {
    let (a, b) = spec.split_once("..=").or_else(|| spec.split_once('-'))?;
    let start: usize = a.trim().parse().ok()?;
    let end: usize = b.trim().parse().ok()?;
    if start == 0 || end < start {
        return None;
    }
    Some((start, end))
}

fn main() {
    let args = ReplayArgs::parse();
    let store = SessionStore::open_read_only(&args.data_dir).expect("open store read-only");
    let canonical = store.resolve_session_alias(&args.session_id);
    let eps = store.list_episodes(&canonical);
    let plan_md = store.get_plan(&canonical);
    let full_ledger_md = store.get_ledger(&canonical);

    println!("=== Pleat Read-Only Offline Replay ===");
    println!("Session: {} ({} episodes)", canonical, eps.len());
    println!(
        "Config : branch_factor={}, recent_digests={}, invariants_max_chars={}",
        args.branch_factor, args.recent_digests, args.invariants_max_chars
    );
    println!();
    println!(
        "{:>5} | {:>10} | {:>10} | {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>6}",
        "EP#", "flat pref", "tree pref", "saved", "plan", "invar", "tree", "dig", "nodes"
    );
    println!("{}", "-".repeat(82));

    let empty_ret = HashMap::new();
    let checkpoints = [5usize, 10, 20, 40, 80, eps.len()];
    let mut last_printed = 0usize;
    for &n in &checkpoints {
        let n = n.min(eps.len());
        if n == 0 || n == last_printed {
            continue;
        }
        last_printed = n;
        let sub = &eps[..n];
        let approx_ledger_chars = (full_ledger_md.chars().count() * n) / eps.len().max(1);
        let sub_ledger: String = full_ledger_md.chars().take(approx_ledger_chars).collect();
        let flat_tok = estimate_flat_prefix_tokens(&plan_md, &sub_ledger, sub);

        let tree = build_memory_tree(sub, &empty_ret, args.branch_factor);
        let inv = synthesize_bounded_invariants(sub, &empty_ret, args.invariants_max_chars);
        let (block, p_tok, i_tok, t_tok, d_tok, _) = format_pleat_memory_block(
            &canonical,
            &plan_md,
            &inv,
            &tree,
            sub,
            &empty_ret,
            args.recent_digests,
            true,
            true,
        );
        let tree_tok = estimate_str_tokens(&block);
        let pct = if flat_tok > 0 {
            100.0 * (1.0 - (tree_tok as f64 / flat_tok as f64))
        } else {
            0.0
        };
        println!(
            "{:>5} | {:>10} | {:>10} | {:>6.1}% | {:>6} {:>6} {:>6} {:>6} | {:>6}",
            n,
            flat_tok,
            tree_tok,
            pct,
            p_tok,
            i_tok,
            t_tok,
            d_tok,
            tree.top_level_ids.len()
        );
    }

    let tree = build_memory_tree(&eps, &empty_ret, args.branch_factor);
    let (_, _, _, _, _, recent_ids) = format_pleat_memory_block(
        &canonical,
        &plan_md,
        "",
        &tree,
        &eps,
        &empty_ret,
        args.recent_digests,
        true,
        true,
    );

    if !args.needles.is_empty() {
        println!();
        println!("=== Passive Recall Hint Verification ===");
        for q in &args.needles {
            let hints = compute_passive_recall_hints(q, &eps, &tree, &empty_ret, &recent_ids, 3);
            let summary: Vec<String> = hints
                .iter()
                .map(|h| {
                    format!(
                        "{}/{} ({})",
                        h.node_id.as_deref().unwrap_or("-"),
                        h.target_id,
                        h.matched_terms.join(",")
                    )
                })
                .collect();
            println!("Query: {q}");
            println!(
                "  -> Hints: {}",
                if summary.is_empty() {
                    "NONE".to_string()
                } else {
                    summary.join(" | ")
                }
            );
        }
    }

    if let Some(first_top) = tree.top_level_ids.first() {
        let zoomed = zoom_node(&tree, &eps, &empty_ret, first_top);
        let child_n = zoomed
            .get("children")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        println!("\nZoom({first_top}) -> {child_n} child(ren)");
    }

    if let Some(spec) = args.retract_range.as_deref() {
        let Some((start, end)) = parse_range(spec) else {
            eprintln!(
                "Invalid --retract-range '{spec}': expected format like '10..=15' or '10-15' (1-indexed, start <= end)"
            );
            std::process::exit(2);
        };
        println!();
        println!("=== Tombstone Isolation Simulation (EP_{start:04}..EP_{end:04}) ===");
        let mut ret_map = HashMap::new();
        for i in start..=end {
            let eid = format!("EP_{i:04}");
            ret_map.insert(
                eid.clone(),
                RetractionRecord {
                    target_id: eid,
                    reason: "simulated retraction".to_string(),
                    superseded_by: None,
                    retracted_at: 0.0,
                },
            );
        }
        let ret_tree = build_memory_tree(&eps, &ret_map, args.branch_factor);
        let ret_inv = synthesize_bounded_invariants(&eps, &ret_map, args.invariants_max_chars);
        let leaked = (start..=end).any(|i| ret_inv.contains(&format!("[EP_{i:04}]")));
        let retracted_nodes: Vec<&str> = ret_tree
            .nodes
            .iter()
            .filter(|n| n.retracted)
            .map(|n| n.node_id.as_str())
            .collect();
        println!("Retracted tree nodes: {retracted_nodes:?}");
        println!("Retracted episodes leaked in INVARIANTS.md: {leaked}");
    }
}
