//! Transactional episode archiving, recursive node/episode tombstoning, read-only tree queries,
//! FTS5/literal search, and safe Unicode pagination/snippets.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use rusqlite::{OptionalExtension, TransactionBehavior, params};
use serde_json::Value;

use crate::store::{SessionStore, atomic_write_file, canonical_json_string, now_unix_f64};
use crate::tree::{build_memory_tree, collect_subtree_target_ids, normalize_node_id, zoom_node};
use crate::types::{ArchivedEpisode, EpisodeDigest, MemoryTree, RetractionRecord};

impl SessionStore {
    pub fn list_retractions(&self, session_id: &str) -> HashMap<String, RetractionRecord> {
        let conn = self.conn.lock().unwrap();
        let Ok(mut stmt) = conn.prepare(
            "SELECT target_id, reason, superseded_by, retracted_at FROM episode_retractions WHERE session_id = ?1",
        ) else {
            return HashMap::new();
        };
        stmt.query_map(params![session_id], |r| {
            Ok(RetractionRecord {
                target_id: r.get(0)?,
                reason: r.get(1)?,
                superseded_by: r.get(2)?,
                retracted_at: r.get(3)?,
            })
        })
        .ok()
        .map(|rows| {
            rows.filter_map(Result::ok)
                .map(|rec| (rec.target_id.clone(), rec))
                .collect()
        })
        .unwrap_or_default()
    }

    /// Tombstone one or more episode IDs (`EP_0001`) or tree node IDs (`N1_0002`, `N2_0001`).
    ///
    /// When a tree node ID is retracted, all descendant node IDs and leaf `EP_XXXX` episodes are
    /// atomically tombstoned inside one SQLite transaction so dead work cannot leak back through
    /// digests, invariants, search, or recall hints.
    pub fn retract_targets(
        &self,
        session_id: &str,
        target_ids: &[String],
        reason: &str,
        superseded_by: Option<&str>,
        branch_factor: usize,
        invariants_max_chars: usize,
    ) -> Result<Vec<String>, String> {
        if self.read_only {
            return Err("store opened read-only".to_string());
        }
        let now = now_unix_f64();
        let clean_reason = if reason.trim().is_empty() {
            "retracted".to_string()
        } else {
            reason.trim().to_string()
        };

        // Pre-build current tree so node-level retractions cascade to all descendant episodes.
        let current_tree = self.get_memory_tree(session_id, branch_factor);
        let mut expanded: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for raw in target_ids {
            let tid = normalize_target_id(raw);
            if tid.is_empty() {
                continue;
            }
            if tid.starts_with('N') {
                for desc in collect_subtree_target_ids(&current_tree, &tid) {
                    if seen.insert(desc.clone()) {
                        expanded.push(desc);
                    }
                }
            } else if seen.insert(tid.clone()) {
                expanded.push(tid);
            }
        }

        if expanded.is_empty() {
            return Ok(Vec::new());
        }

        {
            let mut conn = self.conn.lock().unwrap();
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|e| format!("begin retract tx: {e}"))?;
            for tid in &expanded {
                tx.execute(
                    "
                    INSERT INTO episode_retractions (session_id, target_id, reason, superseded_by, retracted_at)
                    VALUES (?1, ?2, ?3, ?4, ?5)
                    ON CONFLICT(session_id, target_id) DO UPDATE SET
                        reason = excluded.reason,
                        superseded_by = excluded.superseded_by,
                        retracted_at = excluded.retracted_at
                    ",
                    params![session_id, tid, &clean_reason, superseded_by, now],
                )
                .map_err(|e| format!("retract_targets: {e}"))?;
            }
            tx.commit().map_err(|e| format!("commit retract tx: {e}"))?;
        }

        let _ = self.sync_memory_tree(session_id, branch_factor);
        let ret_set: HashSet<String> = expanded.iter().cloned().collect();
        let _ = self.refresh_invariants_if_auto(session_id, invariants_max_chars, Some(&ret_set));
        Ok(expanded)
    }

    /// Persist the deterministically built memory tree to `tree_nodes` (in one SQLite transaction)
    /// and atomically write `tree/tree_index.json`. Called ONLY on mutating paths.
    pub fn sync_memory_tree(
        &self,
        session_id: &str,
        branch_factor: usize,
    ) -> Result<MemoryTree, String> {
        let eps = self.list_episodes(session_id);
        let retractions = self.list_retractions(session_id);
        let tree = build_memory_tree(&eps, &retractions, branch_factor);

        if self.read_only {
            return Ok(tree);
        }

        let sdir = self.ensure_session_dirs(session_id)?;
        let now = now_unix_f64();
        {
            let mut conn = self.conn.lock().unwrap();
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|e| format!("begin tree sync tx: {e}"))?;
            tx.execute(
                "DELETE FROM tree_nodes WHERE session_id = ?1",
                params![session_id],
            )
            .map_err(|e| format!("clear tree_nodes: {e}"))?;

            for node in &tree.nodes {
                let child_json =
                    serde_json::to_string(&node.child_ids).unwrap_or_else(|_| "[]".to_string());
                let art_json =
                    serde_json::to_string(&node.artifacts).unwrap_or_else(|_| "[]".to_string());
                tx.execute(
                    "
                    INSERT INTO tree_nodes (
                        session_id, node_id, level, seq_num, child_ids_json,
                        start_ep_seq, end_ep_seq, title, summary, artifacts_json,
                        retracted, retract_reason, updated_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                    ",
                    params![
                        session_id,
                        &node.node_id,
                        node.level as i64,
                        node.seq_num as i64,
                        child_json,
                        node.start_ep_seq as i64,
                        node.end_ep_seq as i64,
                        &node.title,
                        &node.summary,
                        art_json,
                        if node.retracted { 1i64 } else { 0i64 },
                        node.retract_reason.as_deref(),
                        now,
                    ],
                )
                .map_err(|e| format!("insert tree_node: {e}"))?;
            }
            tx.commit()
                .map_err(|e| format!("commit tree sync tx: {e}"))?;
        }

        let tree_path = sdir.join("tree").join("tree_index.json");
        if let Ok(json_str) = serde_json::to_string_pretty(&tree) {
            let _ = atomic_write_file(&tree_path, &json_str);
        }

        Ok(tree)
    }

    /// Strictly read-only memory tree builder (never writes to SQLite or disk).
    pub fn get_memory_tree(&self, session_id: &str, branch_factor: usize) -> MemoryTree {
        let eps = self.list_episodes(session_id);
        let retractions = self.list_retractions(session_id);
        build_memory_tree(&eps, &retractions, branch_factor)
    }

    pub fn zoom_tree_node(&self, session_id: &str, node_id: &str, branch_factor: usize) -> Value {
        self.record_tool_lookup(session_id);
        let eps = self.list_episodes(session_id);
        let retractions = self.list_retractions(session_id);
        let tree = build_memory_tree(&eps, &retractions, branch_factor);
        zoom_node(&tree, &eps, &retractions, node_id)
    }

    pub fn max_episode_seq(&self, session_id: &str) -> i64 {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT COALESCE(MAX(seq_num), 0) FROM episodes WHERE session_id = ?1",
            params![session_id],
            |r| r.get(0),
        )
        .unwrap_or(0)
    }

    pub fn list_episode_hashes(&self, session_id: &str) -> HashSet<String> {
        let conn = self.conn.lock().unwrap();
        let Ok(mut stmt) = conn.prepare("SELECT content_hash FROM episodes WHERE session_id = ?1")
        else {
            return HashSet::new();
        };
        stmt.query_map(params![session_id], |r| r.get(0))
            .ok()
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    pub fn get_episode_by_hash(
        &self,
        session_id: &str,
        content_hash: &str,
    ) -> Option<ArchivedEpisode> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "
            SELECT episode_id, seq_num, content_hash, topic, digest_json,
                   raw_path, raw_chars, created_at
            FROM episodes
            WHERE session_id = ?1 AND content_hash = ?2
            ",
            params![session_id, content_hash],
            |r| {
                let digest_str: String = r.get(4)?;
                let digest =
                    serde_json::from_str(&digest_str).unwrap_or(Value::Object(Default::default()));
                Ok(ArchivedEpisode {
                    episode_id: r.get(0)?,
                    seq_num: r.get::<_, i64>(1)? as usize,
                    content_hash: r.get(2)?,
                    topic: r.get(3)?,
                    digest,
                    raw_path: r.get(5)?,
                    raw_chars: r.get::<_, i64>(6)? as usize,
                    created_at: r.get(7)?,
                })
            },
        )
        .optional()
        .ok()
        .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn archive_episode(
        &self,
        session_id: &str,
        content_hash: &str,
        raw_markdown: &str,
        digest: &Value,
        auto_refresh_plan: bool,
        plan_version_at_start: i64,
        branch_factor: usize,
        invariants_max_chars: usize,
    ) -> Result<(ArchivedEpisode, bool), String> {
        if let Some(existing) = self.get_episode_by_hash(session_id, content_hash) {
            return Ok((existing, false));
        }

        let sdir = self.ensure_session_dirs(session_id)?;
        let now = now_unix_f64();
        let topic: String = digest
            .get("topic")
            .and_then(|v| v.as_str())
            .unwrap_or("Untitled episode")
            .trim()
            .chars()
            .take(100)
            .collect();
        let plan_update = digest
            .get("plan_md")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let mut stored_obj = digest.as_object().cloned().unwrap_or_default();
        stored_obj.remove("plan_md");
        let stored_digest = Value::Object(stored_obj);
        let digest_json = canonical_json_string(&stored_digest);

        let (episode_id, seq_num, raw_path, raw_chars) = {
            let mut conn = self.conn.lock().unwrap();
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|e| format!("begin archive tx: {e}"))?;

            // Re-check inside transaction in case another writer raced.
            let existing: Option<(String, i64, String, String, String, i64, f64)> = tx
                .query_row(
                    "
                    SELECT episode_id, seq_num, topic, digest_json, raw_path, raw_chars, created_at
                    FROM episodes WHERE session_id = ?1 AND content_hash = ?2
                    ",
                    params![session_id, content_hash],
                    |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                            r.get(6)?,
                        ))
                    },
                )
                .optional()
                .map_err(|e| format!("recheck episode: {e}"))?;
            if let Some((eid, seq, top, djson, rpath, rchars, cat)) = existing {
                let dval =
                    serde_json::from_str(&djson).unwrap_or(Value::Object(Default::default()));
                return Ok((
                    ArchivedEpisode {
                        episode_id: eid,
                        seq_num: seq as usize,
                        content_hash: content_hash.to_string(),
                        topic: top,
                        digest: dval,
                        raw_path: rpath,
                        raw_chars: rchars as usize,
                        created_at: cat,
                    },
                    false,
                ));
            }

            let max_seq: i64 = tx
                .query_row(
                    "SELECT COALESCE(MAX(seq_num), 0) FROM episodes WHERE session_id = ?1",
                    params![session_id],
                    |r| r.get(0),
                )
                .map_err(|e| format!("max seq: {e}"))?;
            let seq_num = (max_seq + 1) as usize;
            let episode_id = format!("EP_{seq_num:04}");
            let raw_path = sdir.join("episodes").join(format!("{episode_id}.md"));
            let full_raw = format!("# {episode_id}: {topic}\n\n{raw_markdown}");
            atomic_write_file(&raw_path, &full_raw)?;
            let raw_chars = full_raw.chars().count();

            tx.execute(
                "
                INSERT INTO episodes (
                    session_id, episode_id, seq_num, content_hash, topic,
                    digest_json, raw_path, raw_chars, raw_text, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                ",
                params![
                    session_id,
                    &episode_id,
                    seq_num as i64,
                    content_hash,
                    &topic,
                    &digest_json,
                    raw_path.to_string_lossy().as_ref(),
                    raw_chars as i64,
                    &full_raw,
                    now,
                ],
            )
            .map_err(|e| format!("insert episode: {e}"))?;

            tx.execute(
                "INSERT INTO episodes_fts (session_id, episode_id, topic, digest_text, raw_text) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![session_id, &episode_id, &topic, &digest_json, &full_raw],
            )
            .map_err(|e| format!("insert fts: {e}"))?;

            tx.execute(
                "
                UPDATE sessions
                SET total_folded_episodes = (SELECT COUNT(*) FROM episodes WHERE session_id = ?1),
                    updated_at = ?2
                WHERE session_id = ?1
                ",
                params![session_id, now],
            )
            .map_err(|e| format!("update session fold count: {e}"))?;

            tx.commit().map_err(|e| format!("commit archive tx: {e}"))?;
            (episode_id, seq_num, raw_path, raw_chars)
        };

        // Append structured bullets into audit LEDGER.md.
        let parsed = EpisodeDigest::from_value(&stored_digest);
        let mut ledger_bullets: Vec<String> = Vec::new();
        for d in &parsed.decisions {
            let s = d.trim();
            if !s.is_empty() {
                ledger_bullets.push(format!("[Decision] {s}"));
            }
        }
        for r in &parsed.rejected_approaches {
            if let Some(formatted) = r.format_ledger() {
                ledger_bullets.push(format!("[Rejected] {formatted}"));
            }
        }
        if !ledger_bullets.is_empty() {
            self.append_ledger_entry(
                session_id,
                &format!("{episode_id}: {topic}"),
                &ledger_bullets,
            );
        }

        // Sync tree & refresh auto-managed INVARIANTS.md (preserving manual edits!).
        let _ = self.sync_memory_tree(session_id, branch_factor);
        let _ = self.refresh_invariants_if_auto(session_id, invariants_max_chars, None);

        // Guarded PLAN.md refresh: never clobbers newer explicit `pleat_update_memory` writes.
        if auto_refresh_plan {
            if let Some(plan) = plan_update {
                let clean = plan.trim();
                if clean.len() >= 40 && clean.contains('#') {
                    let capped: String = clean.chars().take(4000).collect();
                    let _ = self.write_plan_versioned(
                        session_id,
                        &capped,
                        "distiller",
                        seq_num as i64,
                        Some(plan_version_at_start),
                    );
                }
            }
        }

        Ok((
            ArchivedEpisode {
                episode_id,
                seq_num,
                content_hash: content_hash.to_string(),
                topic,
                digest: stored_digest,
                raw_path: raw_path.to_string_lossy().to_string(),
                raw_chars,
                created_at: now,
            },
            true,
        ))
    }

    pub fn list_episodes(&self, session_id: &str) -> Vec<ArchivedEpisode> {
        let conn = self.conn.lock().unwrap();
        let Ok(mut stmt) = conn.prepare(
            "
            SELECT episode_id, seq_num, content_hash, topic, digest_json,
                   raw_path, raw_chars, created_at
            FROM episodes
            WHERE session_id = ?1
            ORDER BY seq_num ASC
            ",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![session_id], |r| {
            let digest_str: String = r.get(4)?;
            let digest =
                serde_json::from_str(&digest_str).unwrap_or(Value::Object(Default::default()));
            Ok(ArchivedEpisode {
                episode_id: r.get(0)?,
                seq_num: r.get::<_, i64>(1)? as usize,
                content_hash: r.get(2)?,
                topic: r.get(3)?,
                digest,
                raw_path: r.get(5)?,
                raw_chars: r.get::<_, i64>(6)? as usize,
                created_at: r.get(7)?,
            })
        })
        .ok()
        .map(|rows| rows.filter_map(Result::ok).collect())
        .unwrap_or_default()
    }

    pub fn search_episodes(&self, session_id: &str, query: &str, limit: usize) -> Vec<Value> {
        self.record_tool_lookup(session_id);
        let q = query.trim();
        let limit = limit.clamp(1, 15);
        let retractions = self.list_retractions(session_id);

        if q.is_empty() {
            let eps = self.list_episodes(session_id);
            let start = eps.len().saturating_sub(limit);
            return eps[start..]
                .iter()
                .map(|e| {
                    let d = e.parsed_digest();
                    let snip = if !d.outcome.is_empty() {
                        d.outcome.as_str()
                    } else {
                        d.goal.as_str()
                    };
                    let ret = retractions.get(&e.episode_id);
                    serde_json::json!({
                        "episode_id": e.episode_id,
                        "topic": e.topic,
                        "raw_chars": e.raw_chars,
                        "retracted": ret.is_some(),
                        "retract_reason": ret.map(|r| r.reason.as_str()),
                        "snippet": snip.chars().take(300).collect::<String>(),
                    })
                })
                .collect();
        }

        let conn = self.conn.lock().unwrap();
        let mut hits: Vec<Value> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        // 1. Escaped literal case-insensitive substring match first (prevents `_` and `%` wildcards).
        let escaped = escape_sql_like(&q.to_lowercase());
        let like_pat = format!("%{escaped}%");
        if let Ok(mut stmt) = conn.prepare(
            "
            SELECT episode_id, topic, raw_chars, raw_text
            FROM episodes
            WHERE session_id = ?1 AND lower(raw_text) LIKE ?2 ESCAPE '\\'
            ORDER BY seq_num DESC
            LIMIT ?3
            ",
        ) {
            if let Ok(rows) = stmt.query_map(params![session_id, like_pat, limit as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                ))
            }) {
                for row in rows.filter_map(Result::ok) {
                    let (eid, topic, raw_chars, raw_text) = row;
                    seen.insert(eid.clone());
                    let ret = retractions.get(&eid);
                    hits.push(serde_json::json!({
                        "episode_id": eid,
                        "topic": topic,
                        "raw_chars": raw_chars,
                        "match_type": "exact",
                        "retracted": ret.is_some(),
                        "retract_reason": ret.map(|r| r.reason.as_str()),
                        "snippet": extract_snippet(&raw_text, q, 220),
                    }));
                }
            }
        }

        // 2. FTS5 fallback (prefer AND for multi-token precision, fall back to OR if needed).
        if hits.len() < limit {
            static WORD_RE: OnceLock<Regex> = OnceLock::new();
            let re = WORD_RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_]+").unwrap());
            let tokens: Vec<String> = re
                .find_iter(q)
                .map(|m| m.as_str())
                .filter(|t| t.len() >= 2)
                .take(8)
                .map(|t| format!("\"{t}\""))
                .collect();
            if !tokens.is_empty() {
                let queries = if tokens.len() > 1 {
                    vec![tokens.join(" AND "), tokens.join(" OR ")]
                } else {
                    vec![tokens[0].clone()]
                };
                for fts_q in queries {
                    if hits.len() >= limit {
                        break;
                    }
                    if let Ok(mut stmt) = conn.prepare(
                        "
                        SELECT e.episode_id, e.topic, e.raw_chars, e.raw_text,
                               snippet(episodes_fts, 4, '[', ']', '...', 24) AS snip
                        FROM episodes_fts
                        JOIN episodes e
                          ON e.session_id = episodes_fts.session_id
                         AND e.episode_id = episodes_fts.episode_id
                        WHERE episodes_fts.session_id = ?1 AND episodes_fts MATCH ?2
                        ORDER BY bm25(episodes_fts)
                        LIMIT ?3
                        ",
                    ) {
                        if let Ok(rows) =
                            stmt.query_map(params![session_id, fts_q, (limit * 2) as i64], |r| {
                                Ok((
                                    r.get::<_, String>(0)?,
                                    r.get::<_, String>(1)?,
                                    r.get::<_, i64>(2)?,
                                    r.get::<_, String>(3)?,
                                    r.get::<_, Option<String>>(4)?,
                                ))
                            })
                        {
                            for row in rows.filter_map(Result::ok) {
                                let (eid, topic, raw_chars, raw_text, snip) = row;
                                if seen.contains(&eid) {
                                    continue;
                                }
                                seen.insert(eid.clone());
                                let ret = retractions.get(&eid);
                                hits.push(serde_json::json!({
                                    "episode_id": eid,
                                    "topic": topic,
                                    "raw_chars": raw_chars,
                                    "match_type": "fts",
                                    "retracted": ret.is_some(),
                                    "retract_reason": ret.map(|r| r.reason.as_str()),
                                    "snippet": snip.unwrap_or_else(|| extract_snippet(&raw_text, q, 220)),
                                }));
                                if hits.len() >= limit {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        hits.truncate(limit);
        hits
    }

    pub fn read_episode(
        &self,
        session_id: &str,
        episode_id: &str,
        offset_chars: usize,
        max_chars: usize,
    ) -> Value {
        self.record_tool_lookup(session_id);
        let eid = normalize_episode_id(episode_id);
        let limit = max_chars.clamp(256, 24_000);

        let row: Option<(String, String, String, String)> = {
            let conn = self.conn.lock().unwrap();
            conn.query_row(
                "SELECT episode_id, topic, raw_path, raw_text FROM episodes WHERE session_id = ?1 AND episode_id = ?2",
                params![session_id, &eid],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .ok()
            .flatten()
        };

        let Some((ep_id, topic, raw_path, raw_text)) = row else {
            let avail: Vec<String> = self
                .list_episodes(session_id)
                .into_iter()
                .map(|e| e.episode_id)
                .collect();
            return serde_json::json!({
                "error": format!("Episode '{}' not found.", episode_id),
                "available_episodes": avail,
            });
        };

        // Slice by char index without allocating a `Vec<char>` over multi-MB transcripts.
        let total = raw_text.chars().count();
        let start = offset_chars.min(total);
        let end = (start + limit).min(total);
        let start_byte = raw_text
            .char_indices()
            .nth(start)
            .map(|(i, _)| i)
            .unwrap_or(raw_text.len());
        let end_byte = raw_text
            .char_indices()
            .nth(end)
            .map(|(i, _)| i)
            .unwrap_or(raw_text.len());
        let chunk = &raw_text[start_byte..end_byte];
        let has_more = end < total;
        let retractions = self.list_retractions(session_id);
        let ret = retractions.get(&ep_id);

        serde_json::json!({
            "episode_id": ep_id,
            "topic": topic,
            "raw_path": raw_path,
            "offset_chars": start,
            "returned_chars": end - start,
            "total_chars": total,
            "has_more": has_more,
            "next_offset": if has_more { Some(end) } else { None },
            "retracted": ret.is_some(),
            "retract_reason": ret.map(|r| r.reason.as_str()),
            "content": chunk,
        })
    }

    pub fn get_session_detail(
        &self,
        session_id: &str,
        branch_factor: usize,
        invariants_max_chars: usize,
    ) -> Option<Value> {
        let canonical = self.resolve_session_alias(session_id);
        let session = self.get_session_summary(&canonical)?;
        let eps = self.list_episodes(&canonical);
        let retractions = self.list_retractions(&canonical);
        let tree = build_memory_tree(&eps, &retractions, branch_factor);
        let plan_meta = self.get_plan_meta(&canonical);
        let sdir = self.session_dir_path(&canonical);

        Some(serde_json::json!({
            "session": session,
            "aliases": self.list_session_aliases(&canonical),
            "plan_meta": plan_meta,
            "plan_path": sdir.join("PLAN.md").to_string_lossy(),
            "invariants_path": sdir.join("INVARIANTS.md").to_string_lossy(),
            "ledger_path": sdir.join("LEDGER.md").to_string_lossy(),
            "plan_md": self.get_plan(&canonical),
            "invariants_md": self.get_invariants(&canonical, invariants_max_chars),
            "ledger_md": self.get_ledger(&canonical),
            "tree": tree,
            "retractions": retractions.values().collect::<Vec<_>>(),
            "episodes": eps.iter().map(|e| serde_json::json!({
                "episode_id": e.episode_id,
                "topic": e.topic,
                "raw_chars": e.raw_chars,
                "raw_path": e.raw_path,
                "retracted": retractions.contains_key(&e.episode_id),
                "digest": e.digest,
            })).collect::<Vec<_>>(),
        }))
    }
}

fn escape_sql_like(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

pub fn normalize_episode_id(raw: &str) -> String {
    static EP_RE: OnceLock<Regex> = OnceLock::new();
    let re = EP_RE.get_or_init(|| Regex::new(r"(?i)^(?:EP[_-]?)?(\d+)$").unwrap());
    let trimmed = raw.trim();
    if let Some(caps) = re.captures(trimmed) {
        if let Ok(n) = caps[1].parse::<usize>() {
            return format!("EP_{n:04}");
        }
    }
    trimmed.to_uppercase()
}

pub fn normalize_target_id(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(nid) = normalize_node_id(trimmed) {
        return nid;
    }
    normalize_episode_id(trimmed)
}

/// Panic-free Unicode-safe snippet extractor (immune to case-folding length expansion like `İ`).
pub(crate) fn extract_snippet(text: &str, needle: &str, radius: usize) -> String {
    let lower_needle = needle.to_lowercase();
    if lower_needle.is_empty() {
        return text.chars().take(radius * 2).collect();
    }

    // Build lowered text while mapping each lowered byte offset back to the original char index.
    let mut lowered = String::with_capacity(text.len());
    let mut lower_byte_to_orig_char: Vec<usize> = Vec::with_capacity(text.len());
    let mut orig_char_count = 0usize;
    for (orig_idx, ch) in text.chars().enumerate() {
        orig_char_count = orig_idx + 1;
        for lc in ch.to_lowercase() {
            let start = lowered.len();
            lowered.push(lc);
            let added = lowered.len() - start;
            for _ in 0..added {
                lower_byte_to_orig_char.push(orig_idx);
            }
        }
    }

    if let Some(byte_idx) = lowered.find(&lower_needle) {
        let orig_start_char = lower_byte_to_orig_char
            .get(byte_idx)
            .copied()
            .unwrap_or(0)
            .min(orig_char_count);
        let start = orig_start_char.saturating_sub(radius);
        let end = (orig_start_char + needle.chars().count() + radius).min(orig_char_count);
        let start = start.min(end);

        let start_byte = text
            .char_indices()
            .nth(start)
            .map(|(i, _)| i)
            .unwrap_or(text.len());
        let end_byte = text
            .char_indices()
            .nth(end)
            .map(|(i, _)| i)
            .unwrap_or(text.len());

        let mut out = String::new();
        if start > 0 {
            out.push_str("...");
        }
        out.push_str(&text[start_byte..end_byte]);
        if end < orig_char_count {
            out.push_str("...");
        }
        out
    } else {
        text.chars().take(radius * 2).collect()
    }
}
