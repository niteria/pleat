//! CLI flags, environment variables, and validated proxy configuration.

use std::collections::HashMap;
use std::path::PathBuf;

use clap::Parser;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8123;
pub const DEFAULT_UPSTREAM_URL: &str = "http://127.0.0.1:8000/v1";
pub const DEFAULT_API_KEY: &str = "";
pub const DEFAULT_FOLD_TRIGGER_TOKENS: usize = 32_000;
pub const DEFAULT_HOT_EPISODES: usize = 2;
pub const DEFAULT_HOT_MAX_TOKENS: usize = 32_000;
pub const DEFAULT_ACTIVE_EPISODE_MAX_TOKENS: usize = 40_000;
pub const DEFAULT_ACTIVE_KEEP_RECENT_MSGS: usize = 10;
pub const DEFAULT_TREE_BRANCH_FACTOR: usize = 4;
pub const DEFAULT_RECENT_DIGESTS_COUNT: usize = 6;
pub const DEFAULT_INVARIANTS_MAX_CHARS: usize = 8_000;
pub const DEFAULT_DISTILL_MAX_TOKENS: usize = 32_768;
pub const DEFAULT_DISTILL_TIMEOUT_SEC: u64 = 240;
pub const DEFAULT_UPSTREAM_TIMEOUT_SEC: u64 = 600;
pub const DEFAULT_MAX_INTERNAL_TOOL_HOPS: usize = 6;

#[derive(Debug, Clone, Parser)]
#[command(
    name = "pleat",
    version,
    about = "OpenAI-compatible proxy with bounded hierarchical memory tree, verbatim archive, and tombstoning"
)]
pub struct CliArgs {
    #[arg(long, default_value = DEFAULT_HOST, env = "PLEAT_HOST")]
    pub host: String,

    #[arg(long, default_value_t = DEFAULT_PORT, env = "PLEAT_PORT")]
    pub port: u16,

    /// Upstream OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1).
    #[arg(long, default_value = DEFAULT_UPSTREAM_URL, env = "PLEAT_UPSTREAM")]
    pub upstream: String,

    /// Upstream bearer API key (if omitted and `--auth-token` is unset, incoming client Authorization header is forwarded).
    #[arg(long, default_value = DEFAULT_API_KEY, env = "PLEAT_API_KEY")]
    pub api_key: String,

    /// Optional inbound bearer token required on requests to this proxy (recommended if binding non-loopback; disables Authorization passthrough to upstream).
    #[arg(long, env = "PLEAT_AUTH_TOKEN")]
    pub auth_token: Option<String>,

    #[arg(long, env = "PLEAT_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Model alias mapping in `alias=upstream_model` form (repeatable or comma-separated).
    #[arg(long = "model-map", value_delimiter = ',', env = "PLEAT_MODEL_MAP")]
    pub model_map: Vec<String>,

    /// Optional dedicated upstream model ID to use for episode distillation instead of the chat model.
    #[arg(long, env = "PLEAT_DISTILL_MODEL")]
    pub distill_model: Option<String>,

    /// Optional `reasoning_effort` parameter sent on distillation requests (omitted by default for broad compatibility).
    #[arg(long, env = "PLEAT_DISTILL_REASONING_EFFORT")]
    pub distill_reasoning_effort: Option<String>,

    #[arg(long, default_value_t = DEFAULT_FOLD_TRIGGER_TOKENS, env = "PLEAT_FOLD_TRIGGER_TOKENS")]
    pub fold_trigger_tokens: usize,

    #[arg(long, default_value_t = DEFAULT_HOT_EPISODES, env = "PLEAT_HOT_EPISODES")]
    pub hot_episodes: usize,

    #[arg(long, default_value_t = DEFAULT_HOT_MAX_TOKENS, env = "PLEAT_HOT_MAX_TOKENS")]
    pub hot_max_tokens: usize,

    #[arg(long, default_value_t = DEFAULT_ACTIVE_EPISODE_MAX_TOKENS, env = "PLEAT_ACTIVE_EPISODE_MAX_TOKENS")]
    pub active_episode_max_tokens: usize,

    #[arg(long, default_value_t = DEFAULT_ACTIVE_KEEP_RECENT_MSGS, env = "PLEAT_ACTIVE_KEEP_RECENT_MSGS")]
    pub active_keep_recent_msgs: usize,

    #[arg(long, default_value_t = DEFAULT_TREE_BRANCH_FACTOR, env = "PLEAT_TREE_BRANCH_FACTOR")]
    pub tree_branch_factor: usize,

    #[arg(long, default_value_t = DEFAULT_RECENT_DIGESTS_COUNT, env = "PLEAT_RECENT_DIGESTS_COUNT")]
    pub recent_digests_count: usize,

    #[arg(long, default_value_t = DEFAULT_INVARIANTS_MAX_CHARS, env = "PLEAT_INVARIANTS_MAX_CHARS")]
    pub invariants_max_chars: usize,

    #[arg(long, default_value_t = DEFAULT_DISTILL_MAX_TOKENS, env = "PLEAT_DISTILL_MAX_TOKENS")]
    pub distill_max_tokens: usize,

    #[arg(long, default_value_t = DEFAULT_DISTILL_TIMEOUT_SEC, env = "PLEAT_DISTILL_TIMEOUT_SEC")]
    pub distill_timeout_sec: u64,

    #[arg(long, default_value_t = DEFAULT_UPSTREAM_TIMEOUT_SEC, env = "PLEAT_UPSTREAM_TIMEOUT_SEC")]
    pub upstream_timeout_sec: u64,

    #[arg(long, default_value_t = DEFAULT_MAX_INTERNAL_TOOL_HOPS, env = "PLEAT_MAX_INTERNAL_TOOL_HOPS")]
    pub max_internal_tool_hops: usize,

    #[arg(long, default_value_t = false, env = "PLEAT_DISABLE_PROXY_TOOLS")]
    pub disable_proxy_tools: bool,

    #[arg(long, default_value_t = false, env = "PLEAT_DISABLE_AUTO_REFRESH_PLAN")]
    pub disable_auto_refresh_plan: bool,

    /// Opt-in passive `<memory_hints>` footer appended to the last user/tool message.
    /// Off by default because mutating historical messages between turns breaks linear KV prefix caches.
    #[arg(long, default_value_t = false, env = "PLEAT_ENABLE_RECALL_HINTS")]
    pub enable_recall_hints: bool,

    /// Kept as a compatibility alias (no-op when recall hints are already disabled).
    #[arg(long, default_value_t = false, hide = true)]
    pub disable_recall_hints: bool,
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub host: String,
    pub port: u16,
    pub upstream_base_url: String,
    pub upstream_api_key: String,
    pub auth_token: Option<String>,
    pub data_dir: PathBuf,
    pub model_map: HashMap<String, String>,
    pub distill_model: Option<String>,
    pub distill_reasoning_effort: Option<String>,

    // Episode folding & bounded tree thresholds
    pub fold_trigger_tokens: usize,
    pub hot_episodes: usize,
    pub hot_max_tokens: usize,
    pub active_episode_max_tokens: usize,
    pub active_keep_recent_msgs: usize,
    pub tree_branch_factor: usize,
    pub recent_digests_count: usize,
    pub invariants_max_chars: usize,

    // Distillation & internal tool loop
    pub distill_max_tokens: usize,
    pub distill_timeout_sec: u64,
    pub upstream_timeout_sec: u64,
    pub max_internal_tool_hops: usize,
    pub enable_proxy_tools: bool,
    pub auto_refresh_plan: bool,
    pub enable_recall_hints: bool,
}

fn default_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("PLEAT_DATA_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("pleat");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".local/share/pleat")
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            upstream_base_url: DEFAULT_UPSTREAM_URL.to_string(),
            upstream_api_key: DEFAULT_API_KEY.to_string(),
            auth_token: None,
            data_dir: default_data_dir(),
            model_map: HashMap::new(),
            distill_model: None,
            distill_reasoning_effort: None,
            fold_trigger_tokens: DEFAULT_FOLD_TRIGGER_TOKENS,
            hot_episodes: DEFAULT_HOT_EPISODES,
            hot_max_tokens: DEFAULT_HOT_MAX_TOKENS,
            active_episode_max_tokens: DEFAULT_ACTIVE_EPISODE_MAX_TOKENS,
            active_keep_recent_msgs: DEFAULT_ACTIVE_KEEP_RECENT_MSGS,
            tree_branch_factor: DEFAULT_TREE_BRANCH_FACTOR,
            recent_digests_count: DEFAULT_RECENT_DIGESTS_COUNT,
            invariants_max_chars: DEFAULT_INVARIANTS_MAX_CHARS,
            distill_max_tokens: DEFAULT_DISTILL_MAX_TOKENS,
            distill_timeout_sec: DEFAULT_DISTILL_TIMEOUT_SEC,
            upstream_timeout_sec: DEFAULT_UPSTREAM_TIMEOUT_SEC,
            max_internal_tool_hops: DEFAULT_MAX_INTERNAL_TOOL_HOPS,
            enable_proxy_tools: true,
            auto_refresh_plan: true,
            enable_recall_hints: false,
        }
    }
}

impl ProxyConfig {
    pub fn from_cli(args: CliArgs) -> Result<Self, String> {
        let mut model_map = HashMap::new();
        for pair in args.model_map {
            let trimmed = pair.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                return Err(format!(
                    "Invalid --model-map entry '{trimmed}': expected alias=upstream_model"
                ));
            };
            let k = k.trim();
            let v = v.trim();
            if k.is_empty() || v.is_empty() {
                return Err(format!(
                    "Invalid --model-map entry '{trimmed}': both alias and upstream_model must be non-empty"
                ));
            }
            model_map.insert(k.to_string(), v.to_string());
        }

        let cfg = Self {
            host: args.host.trim().to_string(),
            port: args.port,
            upstream_base_url: args.upstream.trim().trim_end_matches('/').to_string(),
            upstream_api_key: args.api_key,
            auth_token: args
                .auth_token
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            data_dir: args.data_dir.unwrap_or_else(default_data_dir),
            model_map,
            distill_model: args
                .distill_model
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            distill_reasoning_effort: args
                .distill_reasoning_effort
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            fold_trigger_tokens: args.fold_trigger_tokens,
            hot_episodes: args.hot_episodes,
            hot_max_tokens: args.hot_max_tokens,
            active_episode_max_tokens: args.active_episode_max_tokens,
            active_keep_recent_msgs: args.active_keep_recent_msgs,
            tree_branch_factor: args.tree_branch_factor.max(2),
            recent_digests_count: args.recent_digests_count.max(1),
            invariants_max_chars: args.invariants_max_chars.max(1000),
            distill_max_tokens: args.distill_max_tokens.max(256),
            distill_timeout_sec: args.distill_timeout_sec,
            upstream_timeout_sec: args.upstream_timeout_sec,
            max_internal_tool_hops: args.max_internal_tool_hops,
            enable_proxy_tools: !args.disable_proxy_tools,
            auto_refresh_plan: !args.disable_auto_refresh_plan,
            enable_recall_hints: args.enable_recall_hints && !args.disable_recall_hints,
        };

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(self.upstream_base_url.starts_with("http://")
            || self.upstream_base_url.starts_with("https://"))
        {
            return Err(format!(
                "Invalid --upstream URL '{}': must start with http:// or https://",
                self.upstream_base_url
            ));
        }
        if self.distill_timeout_sec == 0 {
            return Err("--distill-timeout-sec must be >= 1".to_string());
        }
        if self.upstream_timeout_sec == 0 {
            return Err("--upstream-timeout-sec must be >= 1".to_string());
        }
        Ok(())
    }

    pub fn is_loopback_bind(&self) -> bool {
        let stripped = self
            .host
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']');
        if stripped.eq_ignore_ascii_case("localhost") {
            return true;
        }
        stripped
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
    }

    pub fn bind_addr(&self) -> String {
        let h = self.host.trim();
        if h.contains(':') && !h.starts_with('[') {
            format!("[{h}]:{}", self.port)
        } else {
            format!("{h}:{}", self.port)
        }
    }

    pub fn resolve_upstream_model(&self, requested: &str) -> String {
        self.model_map
            .get(requested)
            .cloned()
            .unwrap_or_else(|| requested.to_string())
    }

    pub fn resolve_distill_model(&self, upstream_chat_model: &str) -> String {
        self.distill_model
            .clone()
            .unwrap_or_else(|| upstream_chat_model.to_string())
    }
}
