//! Versioned `PLAN.md`, manual-aware bounded `INVARIANTS.md`, and deduplicated `LEDGER.md`.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

use regex::Regex;
use rusqlite::{OptionalExtension, TransactionBehavior, params};

use crate::recall::{strip_retracted_lines, synthesize_bounded_invariants};
use crate::store::{SessionStore, atomic_write_file, now_unix_f64, sha256_hex};
use crate::types::PlanMeta;

pub const DEFAULT_PLAN_MD: &str = "# Strategic Plan\n\n\
## High-Level Goals\n\
*(Not yet recorded — update via `pleat_update_memory` or edit this file directly.)*\n\n\
## Active Architecture & Strategy\n\
*(Pending first strategic update.)*\n\n\
## Open Next Steps\n\
*(None yet.)*\n";

pub const DEFAULT_LEDGER_MD: &str = "# Decision & Rejected-Paths Ledger\n\n\
*Tracks key architectural decisions, user preferences, and rejected approaches (with reasons) so the session never repeats dead ends.*\n";

pub const DEFAULT_INVARIANTS_MD: &str = "# Active Invariants & Rejected Approaches\n\n\
*Non-compressed hard constraints, verified facts, and dead ends. Editable via `pleat_update_memory(invariants_md=...)`.*\n\n\
## Active Decisions & Verified Facts\n\
*(None recorded yet.)*\n\n\
## Rejected Approaches (Do Not Repeat Without New Evidence)\n\
*(None recorded yet.)*\n";

impl SessionStore {
    pub fn get_plan(&self, session_id: &str) -> String {
        let p = self.session_dir_path(session_id).join("PLAN.md");
        fs::read_to_string(p).unwrap_or_else(|_| DEFAULT_PLAN_MD.to_string())
    }

    pub fn get_plan_meta(&self, session_id: &str) -> PlanMeta {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT plan_version, updated_at, updated_by, source_seq_num FROM plan_meta WHERE session_id = ?1",
            params![session_id],
            |r| {
                Ok(PlanMeta {
                    plan_version: r.get(0)?,
                    updated_at: r.get(1)?,
                    updated_by: r.get(2)?,
                    source_seq_num: r.get(3)?,
                })
            },
        )
        .optional()
        .ok()
        .flatten()
        .unwrap_or(PlanMeta {
            plan_version: 1,
            updated_at: 0.0,
            updated_by: "init".to_string(),
            source_seq_num: 0,
        })
    }

    /// Write `PLAN.md` with atomic SQLite CAS version guard:
    /// - `updated_by = "tool"` or `"user"` always succeeds and bumps `plan_version`.
    /// - `updated_by = "distiller"` only succeeds if `source_seq_num > current.source_seq_num`
    ///   and `expected_version` matches the current `plan_version` inside the SQL transaction.
    pub fn write_plan_versioned(
        &self,
        session_id: &str,
        content: &str,
        updated_by: &str,
        source_seq_num: i64,
        expected_version: Option<i64>,
    ) -> Result<(bool, PlanMeta), String> {
        let sdir = self.ensure_session_dirs(session_id)?;
        let now = now_unix_f64();
        let is_distiller = updated_by == "distiller";

        let mut conn = self.conn.lock().unwrap();
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin plan_meta tx: {e}"))?;

        let current: PlanMeta = tx
            .query_row(
                "SELECT plan_version, updated_at, updated_by, source_seq_num FROM plan_meta WHERE session_id = ?1",
                params![session_id],
                |r| {
                    Ok(PlanMeta {
                        plan_version: r.get(0)?,
                        updated_at: r.get(1)?,
                        updated_by: r.get(2)?,
                        source_seq_num: r.get(3)?,
                    })
                },
            )
            .optional()
            .map_err(|e| format!("read plan_meta: {e}"))?
            .unwrap_or(PlanMeta {
                plan_version: 1,
                updated_at: 0.0,
                updated_by: "init".to_string(),
                source_seq_num: 0,
            });

        if is_distiller {
            if let Some(exp) = expected_version {
                if exp != current.plan_version {
                    return Ok((false, current));
                }
            }
            if source_seq_num <= current.source_seq_num {
                return Ok((false, current));
            }
        }

        let new_version = current.plan_version + 1;
        let max_seq = current.source_seq_num.max(source_seq_num);

        tx.execute(
            "
            INSERT INTO plan_meta (session_id, plan_version, updated_at, updated_by, source_seq_num)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(session_id) DO UPDATE SET
                plan_version = excluded.plan_version,
                updated_at = excluded.updated_at,
                updated_by = excluded.updated_by,
                source_seq_num = excluded.source_seq_num
            ",
            params![session_id, new_version, now, updated_by, max_seq],
        )
        .map_err(|e| format!("update plan_meta: {e}"))?;

        let p = sdir.join("PLAN.md");
        atomic_write_file(&p, &format!("{}\n", content.trim()))?;
        tx.commit()
            .map_err(|e| format!("commit plan_meta tx: {e}"))?;

        Ok((
            true,
            PlanMeta {
                plan_version: new_version,
                updated_at: now,
                updated_by: updated_by.to_string(),
                source_seq_num: max_seq,
            },
        ))
    }

    pub fn get_ledger(&self, session_id: &str) -> String {
        let p = self.session_dir_path(session_id).join("LEDGER.md");
        fs::read_to_string(p).unwrap_or_else(|_| DEFAULT_LEDGER_MD.to_string())
    }

    fn invariants_is_manual(&self, session_id: &str, disk_content: Option<&str>) -> bool {
        let conn = self.conn.lock().unwrap();
        let row: Option<(i64, Option<String>)> = conn
            .query_row(
                "SELECT manual, content_sha256 FROM invariants_meta WHERE session_id = ?1",
                params![session_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .ok()
            .flatten();

        match row {
            Some((1, _)) => true,
            Some((0, Some(last_hash))) => {
                // If user edited INVARIANTS.md directly on disk, detect hash mismatch and preserve it.
                if let Some(text) = disk_content {
                    !text.trim().is_empty() && sha256_hex(text.as_bytes()) != last_hash
                } else {
                    false
                }
            }
            // If INVARIANTS.md already exists on disk before any `invariants_meta` row (e.g.
            // pre-existing user-curated file or legacy DB), treat non-default content as manual.
            _ => disk_content
                .map(|text| {
                    let t = text.trim();
                    !t.is_empty() && t != DEFAULT_INVARIANTS_MD.trim()
                })
                .unwrap_or(false),
        }
    }

    fn record_invariants_meta(&self, session_id: &str, manual: bool, content: &str) {
        if self.read_only {
            return;
        }
        let hash = sha256_hex(content.as_bytes());
        let conn = self.conn.lock().unwrap();
        let _ = conn.execute(
            "
            INSERT INTO invariants_meta (session_id, manual, content_sha256, updated_at)
            VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT(session_id) DO UPDATE SET
                manual = excluded.manual,
                content_sha256 = excluded.content_sha256,
                updated_at = excluded.updated_at
            ",
            params![
                session_id,
                if manual { 1i64 } else { 0i64 },
                hash,
                now_unix_f64()
            ],
        );
    }

    /// Read-only retrieval of `INVARIANTS.md`: returns the file if present, otherwise synthesizes
    /// in-memory without writing to disk.
    pub fn get_invariants(&self, session_id: &str, max_chars: usize) -> String {
        let p = self.session_dir_path(session_id).join("INVARIANTS.md");
        if let Ok(existing) = fs::read_to_string(&p) {
            if !existing.trim().is_empty() {
                return existing;
            }
        }
        let eps = self.list_episodes(session_id);
        if eps.is_empty() {
            return DEFAULT_INVARIANTS_MD.to_string();
        }
        let retractions = self.list_retractions(session_id);
        synthesize_bounded_invariants(&eps, &retractions, max_chars)
    }

    /// Explicit write to `INVARIANTS.md` via `pleat_update_memory`: marks `INVARIANTS.md` as
    /// manually curated so subsequent episode folds will NOT clobber it.
    pub fn write_invariants(
        &self,
        session_id: &str,
        content: &str,
        max_chars: usize,
    ) -> Result<PathBuf, String> {
        let sdir = self.ensure_session_dirs(session_id)?;
        let p = sdir.join("INVARIANTS.md");
        let trimmed: String = content.trim().chars().take(max_chars).collect();
        let final_text = format!("{trimmed}\n");
        atomic_write_file(&p, &final_text)?;
        self.record_invariants_meta(session_id, true, &final_text);
        Ok(p)
    }

    /// Refresh `INVARIANTS.md` after an episode fold or retraction:
    /// - If `INVARIANTS.md` is auto-managed, re-synthesizes cleanly from non-retracted episodes.
    /// - If `INVARIANTS.md` was manually written (via tool or on-disk edit), preserves it untouched
    ///   on folds and surgically strips only retracted `[EP_XXXX]` lines on retractions.
    pub fn refresh_invariants_if_auto(
        &self,
        session_id: &str,
        max_chars: usize,
        newly_retracted_ids: Option<&HashSet<String>>,
    ) -> Result<String, String> {
        let sdir = self.ensure_session_dirs(session_id)?;
        let p = sdir.join("INVARIANTS.md");
        let disk_existing = fs::read_to_string(&p).ok();

        if self.invariants_is_manual(session_id, disk_existing.as_deref()) {
            let current = disk_existing.unwrap_or_else(|| DEFAULT_INVARIANTS_MD.to_string());
            if let Some(ret_ids) = newly_retracted_ids {
                if !ret_ids.is_empty() {
                    let scrubbed = strip_retracted_lines(&current, ret_ids);
                    if scrubbed != current {
                        atomic_write_file(&p, &scrubbed)?;
                    }
                    self.record_invariants_meta(session_id, true, &scrubbed);
                    return Ok(scrubbed);
                }
            }
            self.record_invariants_meta(session_id, true, &current);
            return Ok(current);
        }

        let eps = self.list_episodes(session_id);
        let retractions = self.list_retractions(session_id);
        let synthesized = synthesize_bounded_invariants(&eps, &retractions, max_chars);
        atomic_write_file(&p, &synthesized)?;
        self.record_invariants_meta(session_id, false, &synthesized);
        Ok(synthesized)
    }

    pub fn append_ledger_entry(&self, session_id: &str, heading: &str, bullets: &[String]) -> bool {
        let clean: Vec<&str> = bullets
            .iter()
            .map(|b| b.trim())
            .filter(|b| !b.is_empty())
            .collect();
        if clean.is_empty() {
            return false;
        }
        let Ok(sdir) = self.ensure_session_dirs(session_id) else {
            return false;
        };
        let existing = self.get_ledger(session_id);
        let mut existing_sigs = extract_ledger_signatures(&existing);
        let mut new_bullets: Vec<String> = Vec::new();
        for b in clean {
            if is_duplicate_ledger_bullet(b, &existing_sigs) {
                continue;
            }
            existing_sigs.push(ledger_bullet_signature(b));
            new_bullets.push(b.to_string());
        }
        if new_bullets.is_empty() {
            return false;
        }
        let mut block = format!("\n### {heading}\n");
        for b in new_bullets {
            if b.starts_with("- ") {
                block.push_str(&b);
            } else {
                block.push_str("- ");
                block.push_str(&b);
            }
            block.push('\n');
        }
        let p = sdir.join("LEDGER.md");
        let combined = format!("{}\n{}", existing.trim_end(), block);
        atomic_write_file(&p, &combined).is_ok()
    }
}

fn ledger_bullet_signature(line: &str) -> (String, HashSet<String>) {
    static NON_ALNUM: OnceLock<Regex> = OnceLock::new();
    let re = NON_ALNUM.get_or_init(|| Regex::new(r"[^a-z0-9/_.-]+").unwrap());
    let cleaned = line
        .trim()
        .trim_start_matches("- ")
        .trim_start_matches("* ")
        .trim_start_matches("[Decision] ")
        .trim_start_matches("[Rejected] ")
        .to_lowercase();
    let norm = re.replace_all(&cleaned, " ").trim().to_string();
    let toks: HashSet<String> = norm
        .split_whitespace()
        .filter(|t| t.len() >= 3)
        .map(|t| t.to_string())
        .collect();
    (norm, toks)
}

fn extract_ledger_signatures(ledger_md: &str) -> Vec<(String, HashSet<String>)> {
    ledger_md
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("- ") || l.starts_with("* "))
        .map(ledger_bullet_signature)
        .collect()
}

pub(crate) fn is_duplicate_ledger_bullet(
    candidate: &str,
    existing: &[(String, HashSet<String>)],
) -> bool {
    let (c_norm, c_toks) = ledger_bullet_signature(candidate);
    if c_norm.is_empty() {
        return true;
    }
    for (e_norm, e_toks) in existing {
        if e_norm.is_empty() {
            continue;
        }
        if c_norm == *e_norm {
            return true;
        }
        if c_norm.len() >= 24
            && e_norm.len() >= 24
            && (e_norm.contains(&c_norm) || c_norm.contains(e_norm.as_str()))
        {
            return true;
        }
        if !c_toks.is_empty() && !e_toks.is_empty() {
            let inter = c_toks.intersection(e_toks).count();
            let min_len = c_toks.len().min(e_toks.len());
            let union_len = c_toks.len() + e_toks.len() - inter;
            if inter >= 4 && (inter as f64 / min_len as f64) >= 0.62 {
                return true;
            }
            if inter >= 4 && (inter as f64 / union_len as f64) >= 0.45 {
                return true;
            }
        }
    }
    false
}
