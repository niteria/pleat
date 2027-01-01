use clap::Parser;
use pleat::VERSION;
use pleat::config::{CliArgs, ProxyConfig};
use pleat::server::{AppState, build_router};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let args = CliArgs::parse();
    let cfg = match ProxyConfig::from_cli(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Configuration error: {e}");
            std::process::exit(2);
        }
    };
    let bind_addr = cfg.bind_addr();

    if !cfg.is_loopback_bind() && cfg.auth_token.is_none() {
        tracing::warn!(
            "binding to non-loopback address '{}' without --auth-token; admin/session endpoints are unauthenticated",
            cfg.host
        );
    }

    tracing::info!(
        "pleat v{} starting on http://{} -> {} (data_dir={}, active_max={}, tree_k={}, recent_digests={}, recall_hints={})",
        VERSION,
        bind_addr,
        cfg.upstream_base_url,
        cfg.data_dir.display(),
        cfg.active_episode_max_tokens,
        cfg.tree_branch_factor,
        cfg.recent_digests_count,
        cfg.enable_recall_hints,
    );

    let state = AppState::new(cfg).expect("initialize pleat state");
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .expect("bind TCP listener");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutting down pleat");
        })
        .await
        .expect("serve HTTP");
}
