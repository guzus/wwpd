//! Minimal OpenAI-compatible chat-completions client.
//!
//! Handles Fireworks Nexus quirks: `max_tokens` is always at least 2048,
//! `reasoning_content` is tolerated and ignored, and JSON wrapped in markdown
//! fences is unwrapped before parsing. Key material is never logged or echoed
//! in errors.

use std::io::Read;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

use crate::config::{sanitize_url_for_display, validate_base_url, ApiKey};

/// Minimum completion budget for the Fireworks Nexus `auto` router.
/// Reasoning tokens count toward this budget on some open models.
pub const MIN_MAX_TOKENS: u32 = 2048;
/// Maximum completion tokens requested by `wwpd`.
pub const DEFAULT_MAX_TOKENS: u32 = MIN_MAX_TOKENS;

const MAX_RESPONSE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_ERROR_BYTES: u64 = 8 * 1024;
const MAX_ERROR_CHARS: usize = 400;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(90);

/// Errors from calling the model endpoint.
#[derive(Debug, Error)]
pub enum ClientError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("request to {url} failed: {message}")]
    Transport { url: String, message: String },

    #[error("model endpoint returned HTTP {status}: {message}")]
    HttpStatus { status: u16, message: String },

    #[error("invalid response from model endpoint: {0}")]
    InvalidResponse(String),
}

/// Token usage reported by the endpoint, when present.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
}

/// Inputs for one chat-completions call.
pub struct CompletionRequest<'a> {
    pub base_url: &'a str,
    pub api_key: &'a ApiKey,
    pub model: &'a str,
    pub system_prompt: &'a str,
    pub user_prompt: &'a str,
    pub max_tokens: u32,
}

/// Parsed chat-completions result with measured latency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionResponse {
    pub content: String,
    /// Resolved model name reported by the endpoint (falls back to requested).
    pub model: String,
    /// Exact wall-clock time from sending the request to reading the body.
    pub latency_ms: u64,
    pub usage: Option<TokenUsage>,
    pub finish_reason: Option<String>,
    /// True when the response included non-empty reasoning content.
    pub had_reasoning: bool,
}

/// Build `{base_url}/chat/completions`, tolerating a trailing slash or an
/// already-complete endpoint URL.
pub fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

/// Reusable HTTP predictor that keeps a single `ureq::Agent` alive across
/// calls so multi-turn sessions reuse TLS and HTTP keep-alive connections.
#[derive(Debug, Clone)]
pub struct HttpPredictor {
    agent: ureq::Agent,
}

impl HttpPredictor {
    /// Build a predictor with conservative connect/read timeouts and a small
    /// per-host keep-alive pool.
    pub fn new() -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .redirects(0)
            .max_idle_connections(8)
            .max_idle_connections_per_host(4)
            .build();
        Self { agent }
    }

    /// Call an OpenAI-compatible `/chat/completions` endpoint.
    pub fn complete(&self, req: &CompletionRequest<'_>) -> Result<CompletionResponse, ClientError> {
        let base_url = req.base_url.trim();
        if let Err(reason) = validate_base_url(base_url) {
            return Err(ClientError::InvalidRequest(format!(
                "base URL `{}` is invalid: {reason}",
                sanitize_url_for_display(base_url)
            )));
        }
        if req.model.trim().is_empty() {
            return Err(ClientError::InvalidRequest(
                "model id must not be empty".to_owned(),
            ));
        }

        let url = chat_completions_url(base_url);
        let display_url = sanitize_url_for_display(&url);
        let body = build_request_body(
            req.model.trim(),
            req.system_prompt,
            req.user_prompt,
            req.max_tokens.max(MIN_MAX_TOKENS),
        );
        let secret = req.api_key.expose_secret();
        let authorization = format!("Bearer {secret}");

        let started = Instant::now();
        let result = self
            .agent
            .post(&url)
            .set("Authorization", &authorization)
            .set("Content-Type", "application/json")
            .set("Accept", "application/json")
            .send_json(body);

        match result {
            Ok(response) => {
                let status = response.status();
                let raw =
                    read_limited(response.into_reader(), MAX_RESPONSE_BYTES).map_err(|err| {
                        ClientError::Transport {
                            url: display_url.clone(),
                            message: sanitize_error(
                                &format!("could not read response body: {err}"),
                                secret,
                            ),
                        }
                    })?;
                let latency_ms = elapsed_ms(started);
                if !(200..300).contains(&status) {
                    return Err(ClientError::HttpStatus {
                        status,
                        message: error_message_from_body(&raw, secret),
                    });
                }
                parse_chat_response(&raw, req.model.trim(), latency_ms)
            }
            Err(ureq::Error::Status(status, response)) => {
                let raw = read_limited(response.into_reader(), MAX_ERROR_BYTES).unwrap_or_default();
                Err(ClientError::HttpStatus {
                    status,
                    message: error_message_from_body(&raw, secret),
                })
            }
            Err(ureq::Error::Transport(transport)) => Err(ClientError::Transport {
                url: display_url,
                message: sanitize_error(&transport.to_string(), secret),
            }),
        }
    }
}

impl Default for HttpPredictor {
    fn default() -> Self {
        Self::new()
    }
}

/// Call an OpenAI-compatible `/chat/completions` endpoint with a one-shot
/// agent. Multi-turn callers should hold an [`HttpPredictor`] instead.
pub fn chat_completion(req: &CompletionRequest<'_>) -> Result<CompletionResponse, ClientError> {
    HttpPredictor::new().complete(req)
}

fn build_request_body(
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
) -> Value {
    json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "stream": false
    })
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn read_limited<R: Read>(reader: R, limit: u64) -> Result<String, std::io::Error> {
    let mut bytes = Vec::new();
    reader.take(limit).read_to_end(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn error_message_from_body(raw: &str, secret: &str) -> String {
    let extracted = serde_json::from_str::<Value>(raw).ok().and_then(|value| {
        let error = value.get("error");
        error
            .and_then(|err| err.get("message"))
            .and_then(Value::as_str)
            .or_else(|| error.and_then(Value::as_str))
            .or_else(|| value.get("message").and_then(Value::as_str))
            .map(str::to_owned)
    });
    let message = extracted.unwrap_or_else(|| raw.to_owned());
    sanitize_error(&message, secret)
}

fn sanitize_error(message: &str, secret: &str) -> String {
    static BEARER_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"(?i)\bBearer\s+\S+").ok());
    static URL_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"(?i)https?://[^\s]+").ok());

    let without_secret = if secret.is_empty() {
        message.to_owned()
    } else {
        message.replace(secret, "[REDACTED]")
    };
    let without_urls = match URL_RE.as_ref() {
        Some(re) => re
            .replace_all(&without_secret, |caps: &regex::Captures<'_>| {
                sanitize_url_for_display(&caps[0])
            })
            .into_owned(),
        None => without_secret,
    };
    let without_bearer = match BEARER_RE.as_ref() {
        Some(re) => re
            .replace_all(&without_urls, "Bearer [REDACTED]")
            .into_owned(),
        None => without_urls,
    };
    let collapsed = without_bearer
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.is_empty() {
        return "empty error response".to_owned();
    }
    let mut chars = collapsed.chars();
    let preview: String = chars.by_ref().take(MAX_ERROR_CHARS).collect();
    if chars.next().is_some() {
        format!("{preview}…")
    } else {
        preview
    }
}

/// Parse a raw chat-completions JSON body.
pub fn parse_chat_response(
    body: &str,
    requested_model: &str,
    latency_ms: u64,
) -> Result<CompletionResponse, ClientError> {
    let value: Value = serde_json::from_str(body)
        .map_err(|_| ClientError::InvalidResponse("response body was not valid JSON".to_owned()))?;

    let choice = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| ClientError::InvalidResponse("response contained no choices".to_owned()))?;

    let message = choice.get("message").unwrap_or(&Value::Null);
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_owned);

    let content = message_content(message);
    let had_reasoning = ["reasoning_content", "reasoning"].iter().any(|field| {
        message
            .get(*field)
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty())
    });

    if content.trim().is_empty() {
        let detail = if had_reasoning {
            "model returned reasoning_content but no final content"
        } else {
            "model returned an empty message"
        };
        let finish = finish_reason
            .as_deref()
            .map(|reason| format!(" (finish_reason: {reason})"))
            .unwrap_or_default();
        return Err(ClientError::InvalidResponse(format!("{detail}{finish}")));
    }

    let model = value
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(requested_model)
        .to_owned();

    let usage = value.get("usage").and_then(parse_usage);

    Ok(CompletionResponse {
        content: content.trim().to_owned(),
        model,
        latency_ms,
        usage,
        finish_reason,
        had_reasoning,
    })
}

fn message_content(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| part.as_str())
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn parse_usage(value: &Value) -> Option<TokenUsage> {
    let usage = TokenUsage {
        prompt_tokens: value.get("prompt_tokens").and_then(Value::as_u64),
        completion_tokens: value.get("completion_tokens").and_then(Value::as_u64),
        total_tokens: value.get("total_tokens").and_then(Value::as_u64),
    };
    if usage.prompt_tokens.is_none()
        && usage.completion_tokens.is_none()
        && usage.total_tokens.is_none()
    {
        None
    } else {
        Some(usage)
    }
}

/// Strip a surrounding markdown code fence from model output.
pub fn strip_code_fences(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.starts_with("```") {
        return trimmed.to_owned();
    }
    let after_open = &trimmed[3..];
    let body_start = match after_open.find('\n') {
        Some(newline)
            if after_open[..newline]
                .trim()
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '+' | '.')) =>
        {
            newline + 1
        }
        _ => after_open.find(['{', '[']).unwrap_or(0),
    };
    let body = after_open[body_start..].trim_end();
    let body = body.strip_suffix("```").map(str::trim_end).unwrap_or(body);
    body.trim().to_owned()
}

/// Extract the cleaned JSON text from raw model output.
///
/// Tries the raw trimmed text, then fence stripping, then the outermost
/// `{...}` or `[...]` slice (for short prose wrappers around the JSON). The
/// returned text is validated as JSON so callers can safely scan it before
/// `serde_json` collapses duplicate object keys.
pub fn extract_json_text(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if serde_json::from_str::<Value>(trimmed).is_ok() {
        return Some(trimmed.to_owned());
    }
    let stripped = strip_code_fences(trimmed);
    if serde_json::from_str::<Value>(&stripped).is_ok() {
        return Some(stripped);
    }
    let start = stripped.find(['{', '['])?;
    let end = stripped.rfind(['}', ']'])?;
    if end <= start {
        return None;
    }
    let candidate = &stripped[start..=end];
    serde_json::from_str::<Value>(candidate)
        .ok()
        .map(|_| candidate.to_owned())
}

/// Extract a JSON value from raw model output.
///
/// Tries direct parsing, then fence stripping, then the outermost `{...}` or
/// `[...]` slice (for short prose wrappers around the JSON).
pub fn extract_json_value(raw: &str) -> Option<Value> {
    extract_json_text(raw).and_then(|text| serde_json::from_str(&text).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::KeySource;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::thread;

    struct CapturedRequest {
        request_line: String,
        headers: Vec<(String, String)>,
        body: Value,
    }

    impl CapturedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.as_str())
        }
    }

    fn spawn_mock(
        status_line: &'static str,
        response_body: String,
    ) -> (String, thread::JoinHandle<CapturedRequest>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock listener");
        let addr = listener.local_addr().expect("mock addr");
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept request");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));

            let mut request_line = String::new();
            reader
                .read_line(&mut request_line)
                .expect("read request line");

            let mut headers = Vec::new();
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).expect("read header");
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    break;
                }
                if let Some((name, value)) = trimmed.split_once(':') {
                    let name = name.trim().to_ascii_lowercase();
                    let value = value.trim().to_owned();
                    if name == "content-length" {
                        content_length = value.parse().unwrap_or(0);
                    }
                    headers.push((name, value));
                }
            }

            let mut body_bytes = vec![0u8; content_length];
            reader.read_exact(&mut body_bytes).expect("read body");
            let body = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);

            let response = format!(
                "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            stream
                .write_all(response.as_bytes())
                .expect("write response");
            stream.flush().ok();

            CapturedRequest {
                request_line,
                headers,
                body,
            }
        });
        (format!("http://{addr}/v1"), handle)
    }

    fn dummy_key() -> ApiKey {
        ApiKey::new("dummy-test-key-not-real", KeySource::WwpdEnv).expect("valid dummy key")
    }

    #[test]
    fn joins_chat_completions_url() {
        assert_eq!(
            chat_completions_url("https://api.fireworks.ai/inference/v1"),
            "https://api.fireworks.ai/inference/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://api.fireworks.ai/inference/v1/"),
            "https://api.fireworks.ai/inference/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://localhost:11434/v1/chat/completions"),
            "http://localhost:11434/v1/chat/completions"
        );
    }

    #[test]
    fn calls_openai_compatible_endpoint_and_parses_response() {
        let response_body = json!({
            "id": "chatcmpl-test",
            "model": "accounts/fireworks/models/test-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "{\"suggestions\":[]}",
                    "reasoning_content": "private chain of thought"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160}
        })
        .to_string();
        let (base_url, handle) = spawn_mock("HTTP/1.1 200 OK", response_body);

        let key = dummy_key();
        let request = CompletionRequest {
            base_url: &base_url,
            api_key: &key,
            model: "auto",
            system_prompt: "You predict the next prompt.",
            user_prompt: "Current context.",
            max_tokens: 512,
        };
        let response = chat_completion(&request).expect("completion succeeds");

        assert_eq!(response.content, "{\"suggestions\":[]}");
        assert_eq!(response.model, "accounts/fireworks/models/test-model");
        assert_eq!(response.finish_reason.as_deref(), Some("stop"));
        assert!(response.had_reasoning);
        assert_eq!(
            response.usage,
            Some(TokenUsage {
                prompt_tokens: Some(120),
                completion_tokens: Some(40),
                total_tokens: Some(160),
            })
        );
        assert!(response.latency_ms < 10_000);

        let captured = handle.join().expect("mock server finished");
        assert_eq!(
            captured.request_line.trim_end(),
            "POST /v1/chat/completions HTTP/1.1"
        );
        assert_eq!(
            captured.header("authorization"),
            Some("Bearer dummy-test-key-not-real")
        );
        assert_eq!(captured.header("content-type"), Some("application/json"));
        assert_eq!(captured.body["model"], "auto");
        assert_eq!(captured.body["max_tokens"], 2048);
        assert_eq!(captured.body["messages"][0]["role"], "system");
        assert_eq!(
            captured.body["messages"][0]["content"],
            "You predict the next prompt."
        );
        assert_eq!(captured.body["messages"][1]["role"], "user");
        assert_eq!(captured.body["messages"][1]["content"], "Current context.");
    }

    #[test]
    fn http_errors_are_reported_without_leaking_the_key() {
        let response_body = json!({
            "error": {"message": "Incorrect API key provided: dummy-test-key-not-real. Bearer abc.def.ghi"}
        })
        .to_string();
        let (base_url, handle) = spawn_mock("HTTP/1.1 401 Unauthorized", response_body);

        let key = dummy_key();
        let request = CompletionRequest {
            base_url: &base_url,
            api_key: &key,
            model: "auto",
            system_prompt: "system",
            user_prompt: "user",
            max_tokens: 2048,
        };
        let err = chat_completion(&request).expect_err("HTTP error");
        let message = err.to_string();
        assert!(message.contains("HTTP 401"));
        assert!(!message.contains("dummy-test-key-not-real"));
        assert!(!message.contains("abc.def.ghi"));
        assert!(message.contains("[REDACTED]"));
        handle.join().expect("mock server finished");
    }

    #[test]
    fn rejects_non_http_base_urls_before_network() {
        let key = dummy_key();
        for base_url in [
            "api.fireworks.ai/inference/v1",
            "http://example.com/v1",
            "http://user:secret@example.com/v1?token=leak",
            "ftp://example.com/v1",
        ] {
            let request = CompletionRequest {
                base_url,
                api_key: &key,
                model: "auto",
                system_prompt: "s",
                user_prompt: "u",
                max_tokens: 2048,
            };
            let err = chat_completion(&request).expect_err("invalid base url");
            assert!(matches!(err, ClientError::InvalidRequest(_)));
            let message = err.to_string();
            assert!(!message.contains("secret"), "{message}");
            assert!(!message.contains("leak"), "{message}");
        }
    }

    #[test]
    fn transport_error_url_strips_userinfo_query_and_fragment() {
        let key = dummy_key();
        let request = CompletionRequest {
            base_url: "http://user:secret@127.0.0.1:9/v1?api_key=leaked#frag",
            api_key: &key,
            model: "auto",
            system_prompt: "s",
            user_prompt: "u",
            max_tokens: 2048,
        };
        let err = chat_completion(&request).expect_err("connection refused");
        let message = err.to_string();
        assert!(!message.contains("secret"), "{message}");
        assert!(!message.contains("leaked"), "{message}");
        assert!(!message.contains("frag"), "{message}");
        assert!(!message.contains("dummy-test-key-not-real"), "{message}");
    }

    #[test]
    fn parses_reasoning_only_response_with_actionable_error() {
        let body = json!({
            "model": "some-model",
            "choices": [{
                "message": {"role": "assistant", "content": null, "reasoning_content": "thinking..."},
                "finish_reason": "length"
            }]
        })
        .to_string();
        let err = parse_chat_response(&body, "auto", 10).expect_err("no content");
        let message = err.to_string();
        assert!(message.contains("reasoning_content"));
        assert!(message.contains("finish_reason: length"));
    }

    #[test]
    fn parses_missing_model_and_usage_gracefully() {
        let body = json!({
            "choices": [{"message": {"role": "assistant", "content": "hello"}}]
        })
        .to_string();
        let response = parse_chat_response(&body, "auto", 42).expect("parses");
        assert_eq!(response.content, "hello");
        assert_eq!(response.model, "auto");
        assert_eq!(response.latency_ms, 42);
        assert_eq!(response.usage, None);
        assert!(!response.had_reasoning);

        assert!(matches!(
            parse_chat_response("not json", "auto", 0),
            Err(ClientError::InvalidResponse(_))
        ));
        assert!(matches!(
            parse_chat_response("{}", "auto", 0),
            Err(ClientError::InvalidResponse(_))
        ));
    }

    #[test]
    fn strips_markdown_code_fences() {
        assert_eq!(strip_code_fences("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(strip_code_fences("```\n[1, 2, 3]\n```"), "[1, 2, 3]");
        assert_eq!(strip_code_fences("```json {\"a\": 1}```"), "{\"a\": 1}");
        assert_eq!(strip_code_fences("  {\"a\": 1}  "), "{\"a\": 1}");
        assert_eq!(
            strip_code_fences("```JSON\r\n{\"a\": 1}\r\n```"),
            "{\"a\": 1}"
        );
    }

    #[test]
    fn extracts_json_from_fences_and_prose() {
        let direct = extract_json_value("{\"suggestions\": []}").expect("direct");
        assert_eq!(direct["suggestions"], json!([]));

        let fenced = extract_json_value("```json\n{\"suggestions\": [{\"text\": \"hi\"}]}\n```")
            .expect("fenced");
        assert_eq!(fenced["suggestions"][0]["text"], "hi");

        let prose =
            extract_json_value("Here you go:\n```json\n[{\"text\": \"a } b\"}]\n```\nDone.")
                .expect("prose with fence");
        assert_eq!(prose[0]["text"], "a } b");

        let bare_prose = extract_json_value("Sure! {\"ok\": true} hope that helps").expect("prose");
        assert_eq!(bare_prose["ok"], true);

        assert!(extract_json_value("no json here").is_none());
        assert!(extract_json_value("```json\n{bad json}\n```").is_none());
    }

    #[test]
    fn http_predictor_reuses_one_keep_alive_connection_across_turns() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock listener");
        let addr = listener.local_addr().expect("mock addr");
        let response_body = json!({
            "model": "test-model",
            "choices": [{"message": {"role": "assistant", "content": "{\"suggestions\":[]}"}}]
        })
        .to_string();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept first connection");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("read timeout");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut writer = stream;
            let mut paths = Vec::new();
            for _ in 0..2 {
                let mut request_line = String::new();
                reader
                    .read_line(&mut request_line)
                    .expect("read request line");
                paths.push(request_line.trim().to_owned());
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).expect("read header");
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = trimmed.split_once(':') {
                        if name.trim().eq_ignore_ascii_case("content-length") {
                            content_length = value.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).expect("read body");
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                    response_body.len(),
                    response_body
                );
                writer
                    .write_all(response.as_bytes())
                    .expect("write response");
                writer.flush().ok();
            }
            paths
        });

        let predictor = HttpPredictor::new();
        let key = dummy_key();
        for _ in 0..2 {
            let request = CompletionRequest {
                base_url: &format!("http://{addr}/v1"),
                api_key: &key,
                model: "auto",
                system_prompt: "s",
                user_prompt: "u",
                max_tokens: 2048,
            };
            predictor.complete(&request).expect("completion succeeds");
        }
        let paths = handle.join().expect("mock server finished");
        assert_eq!(paths.len(), 2);
        assert!(paths
            .iter()
            .all(|line| line.contains("POST /v1/chat/completions")));
    }
}
