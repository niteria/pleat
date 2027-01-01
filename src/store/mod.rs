//! Persistent SQLite + FTS5 + human-editable Markdown store for Pleats.
//!
//! - Persistent `Mutex<Connection>` with WAL mode initialized once (no connection-per-query churn)
//! - Safe, collision-resistant session directory naming (zero path traversal)
//! - Atomic temp-file + rename writes for Markdown and JSON artifacts
//! - `Weak` per-session mutexes so idle sessions never leak memory

mod docs;
mod episodes;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::types::SessionSummary;

pub use docs::{DEFAULT_INVARIANTS_MD, DEFAULT_LEDGER_MD, DEFAULT_PLAN_MD};
pub use episodes::{normalize_episode_id, normalize_target_id};

pub fn now_unix_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn sha256_hex(input: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input);
    format!("{:x}", hasher.finalize())
}

pub fn stable_hash_json(val: &Value) -> String {
    let canonical = canonical_json_string(val);
    sha256_hex(canonical.as_bytes()).chars().take(24).collect()
}

pub(crate) fn canonical_json_string(val: &Value) -> String {
    match val {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                out.push_str(&canonical_json_string(&map[*k]));
            }
            out.push('}');
            out
        }
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json_string(item));
            }
            out.push(']');
            out
        }
        _ => serde_json::to_string(val).unwrap_or_default(),
    }
}

/// Write a file atomically via a sibling temp file and rename so concurrent readers or crashes
/// never observe truncated/empty files.
pub(crate) fn atomic_write_file(path: &Path, content: &str) -> Result<(), String> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create parent dir: {e}"))?;
    }
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.{pid}.{nanos}.{seq}.tmp"));
    fs::write(&tmp_path, content).map_err(|e| format!("write temp file: {e}"))?;
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("rename temp file: {e}")
    })
}

/// Convert an arbitrary `session_id` into a guaranteed-safe, single-component directory name
/// under `sessions_dir`.
///
/// - Rejects path traversal (`.`, `..`, leading dots, slashes, empty strings).
/// - Appends a deterministic 12-hex SHA-256 suffix whenever the ID had characters replaced,
///   started with `.`, was empty, or exceeded 48 characters, preventing directory collisions.
pub(crate) fn sanitize_session_dirname(session_id: &str) -> String {
    static SAFE_RE: OnceLock<Regex> = OnceLock::new();
    let re = SAFE_RE.get_or_init(|| Regex::new(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$").unwrap());
    if re.is_match(session_id) {
        return session_id.to_string();
    }

    static BAD_RE: OnceLock<Regex> = OnceLock::new();
    let bad = BAD_RE.get_or_init(|| Regex::new(r"[^a-zA-Z0-9_-]").unwrap());
    let cleaned = bad.replace_all(session_id, "_");
    let trimmed = cleaned.trim_matches('_');
    let prefix: String = if trimmed.is_empty() {
        "sess".to_string()
    } else {
        trimmed.chars().take(48).collect()
    };
    let hash = sha256_hex(session_id.as_bytes());
    format!("{prefix}_{}", &hash[..12])
}

pub struct SessionStore {
    pub data_dir: PathBuf,
    pub sessions_dir: PathBuf,
    pub db_path: PathBuf,
    read_only: bool,
    pub(crate) conn: Mutex<Connection>,
    alias_lock: Mutex<()>,
    session_locks: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
}

impl SessionStore {
    pub fn new(data_dir: impl Into<PathBuf>) -> Result<Self, String> {
        let data_dir = data_dir.into();
        let sessions_dir = data_dir.join("sessions");
        fs::create_dir_all(&sessions_dir).map_err(|e| format!("create sessions dir: {e}"))?;
        let db_path = data_dir.join("pleat.sqlite");

        let conn = Connection::open(&db_path).map_err(|e| format!("open sqlite: {e}"))?;
        conn.busy_timeout(std::time::Duration::from_secs(30))
            .map_err(|e| format!("busy_timeout: {e}"))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
            .map_err(|e| format!("pragma: {e}"))?;

        let store = Self {
            data_dir,
            sessions_dir,
            db_path,
            read_only: false,
            conn: Mutex::new(conn),
            alias_lock: Mutex::new(()),
            session_locks: Mutex::new(HashMap::new()),
        };
        store.init_db()?;
        Ok(store)
    }

    /// Open an existing store strictly read-only (no directory creation, no DDL, no WAL writes).
    pub fn open_read_only(data_dir: impl Into<PathBuf>) -> Result<Self, String> {
        let data_dir = data_dir.into();
        let sessions_dir = data_dir.join("sessions");
        let db_path = data_dir.join("pleat.sqlite");
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&db_path, flags)
            .map_err(|e| format!("open sqlite read-only: {e}"))?;
        conn.busy_timeout(std::time::Duration::from_secs(10))
            .map_err(|e| format!("busy_timeout: {e}"))?;
        Ok(Self {
            data_dir,
            sessions_dir,
            db_path,
            read_only: true,
            conn: Mutex::new(conn),
            alias_lock: Mutex::new(()),
            session_locks: Mutex::new(HashMap::new()),
        })
    }

    pub fn session_lock(&self, session_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut map = self.session_locks.lock().unwrap();
        if let Some(weak) = map.get(session_id) {
            if let Some(arc) = weak.upgrade() {
                return arc;
            }
        }
        // Opportunistically prune dead weak entries so long-lived proxies never leak memory.
        if map.len() > 256 {
            map.retain(|_, w| w.strong_count() > 0);
        }
        let arc = Arc::new(tokio::sync::Mutex::new(()));
        map.insert(session_id.to_string(), Arc::downgrade(&arc));
        arc
    }

    fn init_db(&self) -> Result<(), String> {
        let conn = self.conn.lock().unwrap();
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                workspace TEXT,
                first_user_preview TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                total_requests INTEGER NOT NULL DEFAULT 0,
                total_folded_episodes INTEGER NOT NULL DEFAULT 0,
                total_tool_lookups INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS episodes (
                session_id TEXT NOT NULL,
                episode_id TEXT NOT NULL,
                seq_num INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                topic TEXT NOT NULL,
                digest_json TEXT NOT NULL,
                raw_path TEXT NOT NULL,
                raw_chars INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (session_id, content_hash),
                UNIQUE (session_id, episode_id)
            );

            CREATE TABLE IF NOT EXISTS session_aliases (
                alias_id TEXT PRIMARY KEY,
                canonical_session_id TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                session_id UNINDEXED,
                episode_id UNINDEXED,
                topic,
                digest_text,
                raw_text
            );

            CREATE TABLE IF NOT EXISTS plan_meta (
                session_id TEXT PRIMARY KEY,
                plan_version INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL,
                updated_by TEXT NOT NULL DEFAULT 'init',
                source_seq_num INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS invariants_meta (
                session_id TEXT PRIMARY KEY,
                manual INTEGER NOT NULL DEFAULT 0,
                content_sha256 TEXT,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS episode_retractions (
                session_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                superseded_by TEXT,
                retracted_at REAL NOT NULL,
                PRIMARY KEY (session_id, target_id)
            );

            CREATE TABLE IF NOT EXISTS tree_nodes (
                session_id TEXT NOT NULL,
                node_id TEXT NOT NULL,
                level INTEGER NOT NULL,
                seq_num INTEGER NOT NULL,
                child_ids_json TEXT NOT NULL,
                start_ep_seq INTEGER NOT NULL,
                end_ep_seq INTEGER NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                artifacts_json TEXT NOT NULL,
                retracted INTEGER NOT NULL DEFAULT 0,
                retract_reason TEXT,
                updated_at REAL NOT NULL,
                PRIMARY KEY (session_id, node_id)
            );
            ",
        )
        .map_err(|e| format!("init_db: {e}"))?;
        Ok(())
    }

    /// Pure read-only path lookup for a session's directory (never creates directories).
    pub fn session_dir_path(&self, session_id: &str) -> PathBuf {
        self.sessions_dir.join(sanitize_session_dirname(session_id))
    }

    /// Ensure on-disk directories exist for a session (write paths only).
    pub(crate) fn ensure_session_dirs(&self, session_id: &str) -> Result<PathBuf, String> {
        if self.read_only {
            return Err("store opened read-only".to_string());
        }
        let p = self.session_dir_path(session_id);
        fs::create_dir_all(p.join("episodes")).map_err(|e| format!("create episodes dir: {e}"))?;
        fs::create_dir_all(p.join("tree")).map_err(|e| format!("create tree dir: {e}"))?;
        Ok(p)
    }

    pub fn ensure_session(
        &self,
        session_id: &str,
        model: &str,
        workspace: &str,
        first_user_preview: &str,
    ) -> Result<PathBuf, String> {
        let sdir = self.ensure_session_dirs(session_id)?;
        let plan_path = sdir.join("PLAN.md");
        let ledger_path = sdir.join("LEDGER.md");
        if !plan_path.exists() {
            let _ = atomic_write_file(&plan_path, DEFAULT_PLAN_MD);
        }
        if !ledger_path.exists() {
            let _ = atomic_write_file(&ledger_path, DEFAULT_LEDGER_MD);
        }

        let now = now_unix_f64();
        let ws: String = workspace.chars().take(300).collect();
        let preview: String = first_user_preview.chars().take(240).collect();
        let mut conn = self.conn.lock().unwrap();
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin ensure_session tx: {e}"))?;
        tx.execute(
            "
            INSERT INTO sessions (
                session_id, model, workspace, first_user_preview, created_at, updated_at, total_requests
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1)
            ON CONFLICT(session_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                total_requests = total_requests + 1,
                workspace = CASE
                    WHEN excluded.workspace != '' AND (
                        sessions.workspace IS NULL OR sessions.workspace = ''
                    ) THEN excluded.workspace
                    ELSE sessions.workspace
                END
            ",
            params![session_id, model, ws, preview, now, now],
        )
        .map_err(|e| format!("ensure_session: {e}"))?;

        tx.execute(
            "
            INSERT OR IGNORE INTO plan_meta (session_id, plan_version, updated_at, updated_by, source_seq_num)
            VALUES (?1, 1, ?2, 'init', 0)
            ",
            params![session_id, now],
        )
        .map_err(|e| format!("ensure plan_meta: {e}"))?;

        tx.commit()
            .map_err(|e| format!("commit ensure_session tx: {e}"))?;
        Ok(sdir)
    }

    pub fn session_exists(&self, session_id: &str) -> bool {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT 1 FROM sessions WHERE session_id = ?1",
            params![session_id],
            |_| Ok(1i64),
        )
        .optional()
        .ok()
        .flatten()
        .is_some()
    }

    pub fn resolve_session_alias(&self, session_id: &str) -> String {
        let conn = self.conn.lock().unwrap();
        Self::resolve_alias_with_conn(&conn, session_id)
    }

    fn resolve_alias_with_conn(conn: &Connection, session_id: &str) -> String {
        let mut current = session_id.to_string();
        let mut visited = std::collections::HashSet::new();
        visited.insert(current.clone());
        for _ in 0..8 {
            let next: Option<String> = conn
                .query_row(
                    "SELECT canonical_session_id FROM session_aliases WHERE alias_id = ?1",
                    params![&current],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten();
            match next {
                Some(n) if visited.insert(n.clone()) => current = n,
                _ => break,
            }
        }
        current
    }

    pub fn set_session_alias(
        &self,
        alias_id: &str,
        canonical_session_id: &str,
    ) -> Result<(), String> {
        if self.read_only {
            return Err("store opened read-only".to_string());
        }
        if alias_id.is_empty()
            || canonical_session_id.is_empty()
            || alias_id == canonical_session_id
        {
            return Ok(());
        }
        let conn = self.conn.lock().unwrap();
        let resolved_target = Self::resolve_alias_with_conn(&conn, canonical_session_id);
        // Reject cycles (`alias -> target` where `target` already resolves back to `alias`).
        if resolved_target == alias_id {
            return Err("alias cycle rejected".to_string());
        }
        conn.execute(
            "
            INSERT INTO session_aliases (alias_id, canonical_session_id, created_at)
            VALUES (?1, ?2, ?3)
            ON CONFLICT(alias_id) DO UPDATE SET
                canonical_session_id = excluded.canonical_session_id,
                created_at = excluded.created_at
            ",
            params![alias_id, &resolved_target, now_unix_f64()],
        )
        .map_err(|e| format!("set_session_alias: {e}"))?;
        Ok(())
    }

    pub fn list_session_aliases(&self, canonical_session_id: &str) -> Vec<String> {
        let conn = self.conn.lock().unwrap();
        let Ok(mut stmt) = conn.prepare(
            "SELECT alias_id FROM session_aliases WHERE canonical_session_id = ?1 ORDER BY created_at ASC",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![canonical_session_id], |r| r.get(0))
            .ok()
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    /// Match an existing session by `(model, workspace, first_user_preview)`.
    /// When `workspace` is non-empty, only matches sessions in the same workspace (or empty workspace)
    /// so unrelated projects with identical opening prompts are never cross-aliased.
    pub fn find_session_by_preview(
        &self,
        model: &str,
        workspace: &str,
        first_user_preview: &str,
    ) -> Option<String> {
        let preview: String = first_user_preview.trim().chars().take(240).collect();
        if preview.chars().count() < 40 {
            return None;
        }
        let ws = workspace.trim();
        let conn = self.conn.lock().unwrap();
        if ws.is_empty() {
            conn.query_row(
                "
                SELECT session_id FROM sessions
                WHERE model = ?1 AND first_user_preview = ?2
                ORDER BY updated_at DESC LIMIT 1
                ",
                params![model, preview],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
        } else {
            conn.query_row(
                "
                SELECT session_id FROM sessions
                WHERE model = ?1
                  AND first_user_preview = ?2
                  AND (workspace = ?3 OR workspace IS NULL OR workspace = '')
                ORDER BY CASE WHEN workspace = ?3 THEN 0 ELSE 1 END, updated_at DESC
                LIMIT 1
                ",
                params![model, preview, ws],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
        }
    }

    /// Atomically resolve or auto-alias an incoming session ID (serialized by `alias_lock`).
    ///
    /// Explicit client UUIDs (`has_explicit_id == true`) are only auto-aliased onto an existing
    /// non-explicit hash session (`sess_*`) in the same workspace, so starting a brand-new explicit
    /// client session never hijacks another explicit session.
    pub fn resolve_or_bind_session(
        &self,
        raw_sid: &str,
        model: &str,
        workspace: &str,
        preview: &str,
        has_explicit_id: bool,
    ) -> String {
        let _guard = self.alias_lock.lock().unwrap();
        let resolved = self.resolve_session_alias(raw_sid);
        if resolved != raw_sid || self.session_exists(&resolved) {
            return resolved;
        }
        if preview.trim().chars().count() >= 40 {
            if let Some(matched) = self.find_session_by_preview(model, workspace, preview) {
                let allow_auto_alias = !has_explicit_id || matched.starts_with("sess_");
                if allow_auto_alias {
                    if has_explicit_id {
                        let _ = self.set_session_alias(raw_sid, &matched);
                    }
                    return matched;
                }
            }
        }
        resolved
    }

    pub fn record_tool_lookup(&self, session_id: &str) {
        if self.read_only {
            return;
        }
        let conn = self.conn.lock().unwrap();
        let _ = conn.execute(
            "UPDATE sessions SET total_tool_lookups = total_tool_lookups + 1, updated_at = ?1 WHERE session_id = ?2",
            params![now_unix_f64(), session_id],
        );
    }

    pub fn list_sessions(&self) -> Vec<SessionSummary> {
        let conn = self.conn.lock().unwrap();
        let Ok(mut stmt) = conn.prepare(
            "
            SELECT session_id, model, COALESCE(workspace, ''), COALESCE(first_user_preview, ''),
                   created_at, updated_at, total_requests, total_folded_episodes, total_tool_lookups
            FROM sessions
            ORDER BY updated_at DESC
            LIMIT 50
            ",
        ) else {
            return Vec::new();
        };
        stmt.query_map([], |r| {
            Ok(SessionSummary {
                session_id: r.get(0)?,
                model: r.get(1)?,
                workspace: r.get(2)?,
                first_user_preview: r.get(3)?,
                created_at: r.get(4)?,
                updated_at: r.get(5)?,
                total_requests: r.get(6)?,
                total_folded_episodes: r.get(7)?,
                total_tool_lookups: r.get(8)?,
            })
        })
        .ok()
        .map(|rows| rows.filter_map(Result::ok).collect())
        .unwrap_or_default()
    }

    pub fn get_session_summary(&self, canonical_session_id: &str) -> Option<SessionSummary> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "
            SELECT session_id, model, COALESCE(workspace, ''), COALESCE(first_user_preview, ''),
                   created_at, updated_at, total_requests, total_folded_episodes, total_tool_lookups
            FROM sessions WHERE session_id = ?1
            ",
            params![canonical_session_id],
            |r| {
                Ok(SessionSummary {
                    session_id: r.get(0)?,
                    model: r.get(1)?,
                    workspace: r.get(2)?,
                    first_user_preview: r.get(3)?,
                    created_at: r.get(4)?,
                    updated_at: r.get(5)?,
                    total_requests: r.get(6)?,
                    total_folded_episodes: r.get(7)?,
                    total_tool_lookups: r.get(8)?,
                })
            },
        )
        .optional()
        .ok()
        .flatten()
    }
}
