//! Shared domain types used across store, tree, recall, episodes, and server modules.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum RejectedApproach {
    Structured {
        approach: String,
        #[serde(default)]
        why_rejected: String,
    },
    Plain(String),
}

impl RejectedApproach {
    pub fn format_compact(&self) -> Option<String> {
        match self {
            Self::Structured {
                approach,
                why_rejected,
            } => {
                let app = approach.trim();
                let why = why_rejected.trim();
                if app.is_empty() {
                    None
                } else if why.is_empty() {
                    Some(app.to_string())
                } else {
                    Some(format!("{app} ({why})"))
                }
            }
            Self::Plain(s) => {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            }
        }
    }

    pub fn format_ledger(&self) -> Option<String> {
        match self {
            Self::Structured {
                approach,
                why_rejected,
            } => {
                let app = approach.trim();
                let why = why_rejected.trim();
                if app.is_empty() {
                    None
                } else if why.is_empty() {
                    Some(app.to_string())
                } else {
                    Some(format!("{app} — {why}"))
                }
            }
            Self::Plain(s) => {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpisodeDigest {
    #[serde(default)]
    pub topic: String,
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub outcome: String,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub rejected_approaches: Vec<RejectedApproach>,
    #[serde(default)]
    pub artifacts: Vec<String>,
    #[serde(default)]
    pub open_questions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_md: Option<String>,
}

impl EpisodeDigest {
    pub fn from_value(v: &Value) -> Self {
        serde_json::from_value(v.clone()).unwrap_or_default()
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| Value::Object(Default::default()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchivedEpisode {
    pub episode_id: String,
    pub seq_num: usize,
    pub content_hash: String,
    pub topic: String,
    pub digest: Value,
    pub raw_path: String,
    pub raw_chars: usize,
    pub created_at: f64,
}

impl ArchivedEpisode {
    pub fn parsed_digest(&self) -> EpisodeDigest {
        EpisodeDigest::from_value(&self.digest)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanMeta {
    pub plan_version: i64,
    pub updated_at: f64,
    pub updated_by: String,
    pub source_seq_num: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetractionRecord {
    pub target_id: String,
    pub reason: String,
    pub superseded_by: Option<String>,
    pub retracted_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub model: String,
    pub workspace: String,
    pub first_user_preview: String,
    pub created_at: f64,
    pub updated_at: f64,
    pub total_requests: i64,
    pub total_folded_episodes: i64,
    pub total_tool_lookups: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeNode {
    pub node_id: String,
    pub level: usize, // 1 = Chapter (over EP leaves), 2 = Epoch (over N1), ...
    pub seq_num: usize,
    pub child_ids: Vec<String>,
    pub start_ep_seq: usize,
    pub end_ep_seq: usize,
    pub title: String,
    pub summary: String,
    pub artifacts: Vec<String>,
    pub retracted: bool,
    pub retract_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryTree {
    pub branch_factor: usize,
    pub episode_count: usize,
    pub retracted_episode_ids: Vec<String>,
    pub nodes: Vec<TreeNode>,
    pub top_level_ids: Vec<String>,
    pub ungrouped_episode_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallHint {
    pub target_id: String,
    pub node_id: Option<String>,
    pub topic: String,
    pub matched_terms: Vec<String>,
    pub snippet: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenBreakdown {
    pub system_base_tokens: usize,
    pub plan_tokens: usize,
    pub invariants_tokens: usize,
    pub tree_tokens: usize,
    pub recent_digests_tokens: usize,
    pub memory_total_tokens: usize,
    pub hot_completed_tokens: usize,
    pub active_tokens: usize,
    pub hints_tokens: usize,
    pub forwarded_total_tokens: usize,
}
