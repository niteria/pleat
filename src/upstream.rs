//! Async OpenAI-compatible HTTP client with UTF-8-safe byte-buffered SSE streaming.

use std::time::Duration;

use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{Value, json};
use tokio::sync::mpsc;

const MAX_SSE_LINE_BYTES: usize = 16 * 1024 * 1024;
const CONNECT_TIMEOUT_SEC: u64 = 15;

#[derive(Clone)]
pub struct UpstreamClient {
    pub base_url: String,
    pub api_key: String,
    http: Client,
}

impl UpstreamClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SEC))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .expect("build reqwest client");
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            http,
        }
    }

    fn apply_auth(
        &self,
        req: reqwest::RequestBuilder,
        auth_override: Option<&str>,
    ) -> reqwest::RequestBuilder {
        if !self.api_key.is_empty() {
            req.bearer_auth(&self.api_key)
        } else if let Some(raw_auth) = auth_override.filter(|s| !s.trim().is_empty()) {
            req.header("Authorization", raw_auth)
        } else {
            req
        }
    }

    pub async fn get_json(
        &self,
        path: &str,
        timeout_sec: u64,
        auth_override: Option<&str>,
    ) -> Result<(u16, Value), String> {
        let url = format!("{}{}", self.base_url, path);
        let req = self
            .http
            .get(&url)
            .header("Accept", "application/json")
            .timeout(Duration::from_secs(timeout_sec.max(1)));
        let req = self.apply_auth(req, auth_override);
        let resp = req
            .send()
            .await
            .map_err(|e| format!("upstream request error: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("upstream read error: {e}"))?;
        let parsed = serde_json::from_str::<Value>(&text).unwrap_or_else(
            |_| json!({ "error": { "message": text.chars().take(1000).collect::<String>() } }),
        );
        Ok((status, parsed))
    }

    pub async fn post_json(
        &self,
        path: &str,
        payload: &Value,
        timeout_sec: u64,
        auth_override: Option<&str>,
    ) -> Result<(u16, Value), String> {
        let url = format!("{}{}", self.base_url, path);
        let req = self
            .http
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .timeout(Duration::from_secs(timeout_sec.max(1)))
            .json(payload);
        let req = self.apply_auth(req, auth_override);
        let resp = req
            .send()
            .await
            .map_err(|e| format!("upstream request error: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("upstream read error: {e}"))?;
        let parsed = serde_json::from_str::<Value>(&text).unwrap_or_else(
            |_| json!({ "error": { "message": text.chars().take(1000).collect::<String>() } }),
        );
        Ok((status, parsed))
    }

    /// Open an upstream SSE stream and spawn a background reader pushing parsed JSON chunks:
    /// - `Ok(Some(chunk))` for each JSON `data:` event
    /// - `Ok(None)` on `[DONE]` or clean EOF
    /// - `Err(msg)` on transport error, read timeout, or line overflow
    ///
    /// Frames are buffered as raw bytes until `b'\n'` so multi-byte UTF-8 sequences split across
    /// TCP chunks are never corrupted, and the upstream stream is dropped promptly if the receiver
    /// disconnects.
    pub async fn post_sse(
        &self,
        path: &str,
        payload: &Value,
        read_timeout_sec: u64,
        auth_override: Option<&str>,
    ) -> Result<
        (
            u16,
            Option<Value>,
            Option<mpsc::Receiver<Result<Option<Value>, String>>>,
        ),
        String,
    > {
        let url = format!("{}{}", self.base_url, path);
        let chunk_timeout = Duration::from_secs(read_timeout_sec.max(1));
        let req = self
            .http
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream, application/json")
            .json(payload);
        let req = self.apply_auth(req, auth_override);

        let resp = tokio::time::timeout(chunk_timeout, req.send())
            .await
            .map_err(|_| {
                format!(
                    "upstream sse connect/header timeout after {}s",
                    chunk_timeout.as_secs()
                )
            })?
            .map_err(|e| format!("upstream sse error: {e}"))?;

        let status = resp.status().as_u16();
        if status >= 400 {
            let text = resp.text().await.unwrap_or_default();
            let err_obj = serde_json::from_str::<Value>(&text).unwrap_or_else(
                |_| json!({ "error": { "message": text.chars().take(1000).collect::<String>() } }),
            );
            return Ok((status, Some(err_obj), None));
        }

        let (tx, rx) = mpsc::channel::<Result<Option<Value>, String>>(64);
        let mut byte_stream = resp.bytes_stream();

        tokio::spawn(async move {
            let mut buf: Vec<u8> = Vec::with_capacity(4096);
            loop {
                let next_item = tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    res = tokio::time::timeout(chunk_timeout, byte_stream.next()) => res,
                };

                match next_item {
                    Err(_) => {
                        let _ = tx
                            .send(Err(format!(
                                "upstream sse idle timeout after {}s",
                                chunk_timeout.as_secs()
                            )))
                            .await;
                        return;
                    }
                    Ok(None) => {
                        // Flush any trailing line without a final newline.
                        if !buf.is_empty() {
                            if let Some(ev) = parse_sse_line(&buf) {
                                let _ = tx.send(Ok(ev)).await;
                            }
                        }
                        let _ = tx.send(Ok(None)).await;
                        return;
                    }
                    Ok(Some(Err(e))) => {
                        let _ = tx.send(Err(format!("upstream stream error: {e}"))).await;
                        return;
                    }
                    Ok(Some(Ok(chunk))) => {
                        if buf.len().saturating_add(chunk.len()) > MAX_SSE_LINE_BYTES {
                            let _ = tx
                                .send(Err("upstream SSE frame exceeded 16 MiB limit".to_string()))
                                .await;
                            return;
                        }
                        buf.extend_from_slice(&chunk);
                        while let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
                            let line_bytes: Vec<u8> = buf.drain(..=nl_pos).collect();
                            let trimmed_bytes = strip_line_ending(&line_bytes);
                            if let Some(ev) = parse_sse_line(trimmed_bytes) {
                                let is_done = ev.is_none();
                                if tx.send(Ok(ev)).await.is_err() || is_done {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        });

        Ok((status, None, Some(rx)))
    }
}

fn strip_line_ending(mut line: &[u8]) -> &[u8] {
    if let Some(rest) = line.strip_suffix(b"\n") {
        line = rest;
    }
    if let Some(rest) = line.strip_suffix(b"\r") {
        line = rest;
    }
    line
}

/// Returns:
/// - `None` if the line is empty, a comment, or non-JSON/non-data
/// - `Some(None)` on `data: [DONE]`
/// - `Some(Some(val))` on valid JSON `data: {...}`
fn parse_sse_line(raw: &[u8]) -> Option<Option<Value>> {
    let text = String::from_utf8_lossy(raw);
    let line = text.trim();
    if line.is_empty() || line.starts_with(':') {
        return None;
    }
    let rest = line.strip_prefix("data:")?;
    let data_str = rest.trim();
    if data_str == "[DONE]" {
        return Some(None);
    }
    serde_json::from_str::<Value>(data_str).ok().map(Some)
}
