//! Runtime configuration and API-key resolution.
//!
//! Keys are held in an [`ApiKey`] wrapper that deliberately has no `Display`
//! or `Serialize` implementation and a redacting `Debug` implementation.
//! Nothing in this module prints, logs, or serializes key material.

use std::collections::HashSet;
use std::env;
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;
use thiserror::Error;

/// Minimum Node.js major version accepted for the Nexus key exporter.
const MIN_NODE_MAJOR: u32 = 22;

/// Path of the Fireworks Nexus stored-key exporter, relative to `$HOME`.
const NEXUS_EXPORT_REL: &str = ".nexus/cli/packages/setup-cli/bin/nexus-key-export.mjs";

/// Maximum time to wait for the Nexus key exporter.
const NEXUS_EXPORT_TIMEOUT: Duration = Duration::from_secs(8);

/// Maximum accepted API-key length. Real keys are far shorter.
const MAX_KEY_LEN: usize = 8 * 1024;

/// Maximum bytes captured from each exporter pipe. Remaining output is drained
/// and discarded so pipes never fill and deadlock the child.
const MAX_CAPTURE_BYTES: usize = 64 * 1024;

/// Environment variables stripped from Node.js child processes so the
/// exporter cannot be hijacked by injected preload hooks or module paths.
const STRIPPED_NODE_ENV_VARS: [&str; 6] = [
    "NODE_OPTIONS",
    "NODE_PATH",
    "LD_PRELOAD",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
];

/// Errors produced while resolving credentials.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// No key was found in the environment or the Fireworks Nexus store.
    #[error("no API key found for {base_url}. {hint}")]
    MissingApiKey { base_url: String, hint: String },

    /// A key was found but is malformed. The key value is never included.
    #[error("API key from {origin} is invalid: {reason}")]
    InvalidApiKey {
        origin: &'static str,
        reason: &'static str,
    },

    /// The base URL is not safe or well-formed.
    #[error("invalid base URL `{url}`: {reason}")]
    InvalidBaseUrl { url: String, reason: &'static str },
}

/// Where an API key came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    WwpdEnv,
    FireworksEnv,
    OpenAiEnv,
    NexusStored,
}

impl KeySource {
    /// Stable auth-source label (never contains key material).
    pub fn label(self) -> &'static str {
        match self {
            Self::WwpdEnv => "WWPD_API_KEY",
            Self::FireworksEnv => "FIREWORKS_API_KEY",
            Self::OpenAiEnv => "OPENAI_API_KEY",
            Self::NexusStored => "nexus-cli",
        }
    }
}

/// A validated API key with redacted formatting.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey {
    value: String,
    source: KeySource,
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiKey")
            .field("value", &"[REDACTED]")
            .field("source", &self.source.label())
            .finish()
    }
}

impl ApiKey {
    /// Validate and wrap key material.
    pub fn new(raw: impl AsRef<str>, source: KeySource) -> Result<Self, ConfigError> {
        let source_label = source.label();
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty() {
            return Err(ConfigError::InvalidApiKey {
                origin: source_label,
                reason: "it is empty",
            });
        }
        if trimmed.len() > MAX_KEY_LEN {
            return Err(ConfigError::InvalidApiKey {
                origin: source_label,
                reason: "it is unexpectedly long",
            });
        }
        if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(ConfigError::InvalidApiKey {
                origin: source_label,
                reason: "it contains whitespace or control characters",
            });
        }
        Ok(Self {
            value: trimmed.to_owned(),
            source,
        })
    }

    /// Expose the secret for the single purpose of building an auth header.
    pub fn expose_secret(&self) -> &str {
        &self.value
    }

    /// Where this key was found.
    pub fn source(&self) -> KeySource {
        self.source
    }

    /// Redacted source label suitable for diagnostics.
    pub fn source_label(&self) -> &'static str {
        self.source.label()
    }

    /// Stable auth-source identifier:
    /// `WWPD_API_KEY`, `nexus-cli`, `FIREWORKS_API_KEY`, or `OPENAI_API_KEY`.
    /// Never returns the secret value.
    pub fn auth_source(&self) -> &'static str {
        self.source.label()
    }
}

/// Returns true when `base_url` targets `fireworks.ai` or one of its subdomains.
///
/// The check parses the authority manually so userinfo tricks such as
/// `https://api.fireworks.ai@evil.example` are not treated as Fireworks.
pub fn is_fireworks_base_url(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    let without_scheme = match trimmed.split_once("://") {
        Some((_, rest)) => rest,
        None => trimmed,
    };
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.contains('\\')
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }
    let host_port = match authority.rsplit_once('@') {
        Some((_, host)) => host,
        None => authority,
    };
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or_default()
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "fireworks.ai" || host.ends_with(".fireworks.ai")
}

fn authority_host(base_url: &str) -> Option<&str> {
    let trimmed = base_url.trim();
    let rest = trimmed.split_once("://").map(|(_, rest)| rest)?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty()
        || authority.contains('\\')
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = if let Some(inner) = host_port.strip_prefix('[') {
        inner.split(']').next().unwrap_or_default()
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    (!host.is_empty()).then_some(host)
}

/// Whether `host` is an explicit loopback host allowed over plain HTTP.
pub fn is_loopback_host(host: &str) -> bool {
    let normalized = host.trim_end_matches('.').to_ascii_lowercase();
    matches!(normalized.as_str(), "localhost" | "127.0.0.1" | "::1")
}

/// Enforce HTTPS for remote base URLs and allow HTTP only for explicit
/// loopback hosts (`localhost`, `127.0.0.1`, `[::1]`).
pub fn validate_base_url(base_url: &str) -> Result<(), &'static str> {
    let trimmed = base_url.trim();
    let Some((scheme, _)) = trimmed.split_once("://") else {
        return Err("must start with https:// (or http:// for loopback hosts)");
    };
    let scheme = scheme.to_ascii_lowercase();
    let host = authority_host(trimmed).ok_or("host is missing or malformed")?;
    match scheme.as_str() {
        "https" => Ok(()),
        "http" if is_loopback_host(host) => Ok(()),
        "http" => {
            Err("must use https:// for remote hosts (http:// is allowed only for localhost, 127.0.0.1, [::1])")
        }
        _ => Err("must start with https:// (or http:// for loopback hosts)"),
    }
}

/// Render a URL for error messages with userinfo, query, and fragment stripped.
pub fn sanitize_url_for_display(raw: &str) -> String {
    let trimmed = raw.trim();
    let (scheme, rest) = match trimmed.split_once("://") {
        Some((scheme, rest)) => (Some(scheme), rest),
        None => (None, trimmed),
    };
    let without_fragment = rest.split('#').next().unwrap_or("");
    let without_query = without_fragment.split('?').next().unwrap_or("");
    let (authority, path) = match without_query.find('/') {
        Some(index) => (&without_query[..index], &without_query[index..]),
        None => (without_query, ""),
    };
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, host)| host)
        .unwrap_or(authority);
    let mut out = String::new();
    if let Some(scheme) = scheme {
        out.push_str(scheme);
        out.push_str("://");
    }
    out.push_str(host_port);
    out.push_str(path);
    out
}

/// Resolve an API key using the process environment and, for Fireworks base
/// URLs only, the Fireworks Nexus stored-key exporter.
///
/// Priority:
/// 1. `WWPD_API_KEY` always wins (explicit override).
/// 2. For Fireworks base URLs:
///    - When the requested model is `auto` (the Nexus Auto router default) or
///      `prefer_nexus` is set, the Fireworks Nexus CLI stored key is tried
///      first, falling back to `FIREWORKS_API_KEY` only when Nexus has no
///      stored key.
///    - For a specific non-`auto` model, `FIREWORKS_API_KEY` is used when
///      present; otherwise the Nexus CLI stored key is tried.
/// 3. For non-Fireworks base URLs: `OPENAI_API_KEY` only (never the Fireworks
///    key or the Fireworks Nexus CLI stored key).
pub fn resolve_api_key(
    base_url: &str,
    model: &str,
    prefer_nexus: bool,
) -> Result<ApiKey, ConfigError> {
    resolve_api_key_with(
        base_url,
        model,
        prefer_nexus,
        |name| env::var(name).ok(),
        discover_nexus_key,
    )
}

/// Testable core of [`resolve_api_key`] with injected environment and
/// Nexus-discovery implementations.
pub fn resolve_api_key_with<F, N>(
    base_url: &str,
    model: &str,
    prefer_nexus: bool,
    get_env: F,
    discover_nexus: N,
) -> Result<ApiKey, ConfigError>
where
    F: Fn(&str) -> Option<String>,
    N: FnOnce() -> Option<ApiKey>,
{
    validate_base_url(base_url).map_err(|reason| ConfigError::InvalidBaseUrl {
        url: sanitize_url_for_display(base_url),
        reason,
    })?;
    let fireworks = is_fireworks_base_url(base_url);

    if let Some(key) = env_key("WWPD_API_KEY", KeySource::WwpdEnv, &get_env)? {
        return Ok(key);
    }

    if fireworks {
        let nexus_first = prefer_nexus || is_auto_model(model);
        if nexus_first {
            if let Some(key) = discover_nexus() {
                return Ok(key);
            }
            if let Some(key) = env_key("FIREWORKS_API_KEY", KeySource::FireworksEnv, &get_env)? {
                return Ok(key);
            }
        } else {
            if let Some(key) = env_key("FIREWORKS_API_KEY", KeySource::FireworksEnv, &get_env)? {
                return Ok(key);
            }
            if let Some(key) = discover_nexus() {
                return Ok(key);
            }
        }
    } else if let Some(key) = env_key("OPENAI_API_KEY", KeySource::OpenAiEnv, &get_env)? {
        return Ok(key);
    }

    Err(ConfigError::MissingApiKey {
        base_url: sanitize_url_for_display(base_url),
        hint: missing_key_hint(fireworks).to_owned(),
    })
}

/// Whether the model id selects the Fireworks Nexus `auto` router.
fn is_auto_model(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto")
}

fn missing_key_hint(fireworks: bool) -> &'static str {
    if fireworks {
        "Set WWPD_API_KEY or FIREWORKS_API_KEY, store a key with the Fireworks Nexus CLI, or run with --offline."
    } else {
        "Set WWPD_API_KEY or OPENAI_API_KEY, or run with --offline."
    }
}

fn env_key<F>(name: &str, source: KeySource, get_env: &F) -> Result<Option<ApiKey>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match get_env(name) {
        Some(raw) if !raw.trim().is_empty() => ApiKey::new(raw, source).map(Some),
        _ => Ok(None),
    }
}

/// Try to export a stored Fireworks key through the Fireworks Nexus CLI.
///
/// Returns `None` on any failure: missing script, missing Node.js >= 22,
/// non-zero exit, timeout, or unparseable output. Diagnostic output from the
/// exporter is never surfaced because it could contain sensitive data.
pub fn discover_nexus_key() -> Option<ApiKey> {
    let home = dirs::home_dir()?;
    // Validate the exporter script path BEFORE probing Node binaries.
    let script = validate_nexus_script(&home)?;
    let node = find_node_binary()?;
    run_nexus_exporter(&script, &node)
}

/// Testable core of [`discover_nexus_key`] with an explicit home directory and
/// Node.js binary.
#[cfg(test)]
fn discover_nexus_key_with(home: &Path, node: &Path) -> Option<ApiKey> {
    let script = validate_nexus_script(home)?;
    run_nexus_exporter(&script, node)
}

/// Validate that the Nexus exporter script exists, is a regular file (not a
/// symlink), and resolves inside `~/.nexus`.
fn validate_nexus_script(home: &Path) -> Option<PathBuf> {
    let script = home.join(NEXUS_EXPORT_REL);
    let metadata = fs::symlink_metadata(&script).ok()?;
    if !metadata.file_type().is_file() {
        return None;
    }
    let canonical_home = fs::canonicalize(home).ok()?;
    let canonical_script = fs::canonicalize(&script).ok()?;
    let nexus_root = canonical_home.join(".nexus");
    if !canonical_script.starts_with(&nexus_root) {
        return None;
    }
    Some(canonical_script)
}

fn run_nexus_exporter(script: &Path, node: &Path) -> Option<ApiKey> {
    let mut command = Command::new(node);
    command
        .arg(script)
        .args(["key", "export", "--stored-only"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    harden_node_command(&mut command);
    let output = run_with_timeout(&mut command, NEXUS_EXPORT_TIMEOUT)?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    let raw = parse_nexus_key_output(&stdout)?;
    ApiKey::new(raw, KeySource::NexusStored).ok()
}

fn harden_node_command(command: &mut Command) {
    for var in STRIPPED_NODE_ENV_VARS {
        command.env_remove(var);
    }
}

/// Find a Node.js >= 22 binary in `PATH` (absolute entries only),
/// `~/.nvm/versions/node`, or the usual Homebrew locations.
pub fn find_node_binary() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(path_var) = env::var_os("PATH") {
        candidates.extend(node_path_candidates(&path_var));
    }
    if let Some(home) = dirs::home_dir() {
        candidates.extend(nvm_node_candidates(
            &home.join(".nvm").join("versions").join("node"),
        ));
    }
    candidates.push(PathBuf::from("/opt/homebrew/bin/node"));
    candidates.push(PathBuf::from("/usr/local/bin/node"));

    let mut seen = HashSet::new();
    for candidate in candidates {
        let key = candidate.to_string_lossy().into_owned();
        if !seen.insert(key) || !candidate.is_file() {
            continue;
        }
        let major = node_major_version(&candidate);
        if major.is_some_and(|major| major >= MIN_NODE_MAJOR) {
            return Some(candidate);
        }
    }
    None
}

/// Node candidates from a `PATH` value, ignoring relative entries so the
/// current directory cannot shadow the trusted binary.
fn node_path_candidates(path_var: &std::ffi::OsStr) -> Vec<PathBuf> {
    env::split_paths(path_var)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join("node"))
        .collect()
}

/// Node installations under `~/.nvm/versions/node`, newest version first.
fn nvm_node_candidates(nvm_root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(nvm_root) else {
        return Vec::new();
    };
    let mut versions: Vec<((u32, u32, u32), PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(version) = parse_semver_triplet(&name) else {
            continue;
        };
        let binary = entry.path().join("bin").join("node");
        if binary.is_file() {
            versions.push((version, binary));
        }
    }
    versions.sort_by_key(|(version, _)| std::cmp::Reverse(*version));
    versions.into_iter().map(|(_, path)| path).collect()
}

fn parse_semver_triplet(raw: &str) -> Option<(u32, u32, u32)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let mut parts = trimmed.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.split(['-', '+']).next()?.parse().ok()?;
    Some((major, minor, patch))
}

fn node_major_version(node: &Path) -> Option<u32> {
    let mut command = Command::new(node);
    command
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    harden_node_command(&mut command);
    let output = run_with_timeout(&mut command, Duration::from_secs(3))?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    parse_node_major(&stdout)
}

/// Parse the major version from output like `v24.22.1`.
pub fn parse_node_major(version_output: &str) -> Option<u32> {
    let trimmed = version_output.trim();
    let without_v = trimmed.strip_prefix(['v', 'V']).unwrap_or(trimmed);
    without_v.split('.').next()?.parse::<u32>().ok()
}

/// Run a configured command, draining stdout/stderr concurrently with bounded
/// capture so pipe buffers cannot fill and deadlock, killing it on timeout.
///
/// Reader threads are joined ONLY when the child exited cleanly within the
/// deadline. On timeout the child is killed and reaped and the timeout error
/// is returned immediately without joining, because a descendant process that
/// inherited the pipe write end could otherwise hold the reader threads open
/// indefinitely.
fn run_with_timeout(command: &mut Command, timeout: Duration) -> Option<std::process::Output> {
    let mut child = command.spawn().ok()?;
    let stdout_reader = child.stdout.take().map(spawn_bounded_reader);
    let stderr_reader = child.stderr.take().map(spawn_bounded_reader);
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    // Deliberately do NOT join the reader threads: a grandchild
                    // may still hold the inherited pipe open.
                    drop(stdout_reader);
                    drop(stderr_reader);
                    return None;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                drop(stdout_reader);
                drop(stderr_reader);
                return None;
            }
        }
    };
    let stdout = stdout_reader
        .and_then(|reader| reader.join().ok())
        .unwrap_or_default();
    let stderr = stderr_reader
        .and_then(|reader| reader.join().ok())
        .unwrap_or_default();
    Some(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

fn spawn_bounded_reader<R: Read + Send + 'static>(mut pipe: R) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut captured: Vec<u8> = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match pipe.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let room = MAX_CAPTURE_BYTES.saturating_sub(captured.len());
                    if room > 0 {
                        let take = n.min(room);
                        captured.extend_from_slice(&buf[..take]);
                    }
                }
                Err(_) => break,
            }
        }
        captured
    })
}

/// Extract a key from the Fireworks Nexus exporter's stdout.
///
/// Accepts a bare key, a JSON object/array containing a key-like field, a
/// `NAME=value` line, or an `export NAME=value` line.
pub fn parse_nexus_key_output(stdout: &str) -> Option<String> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return find_key_in_json(&value, 0);
    }

    let lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.len() == 1 {
        return parse_key_value_line(lines[0]).or_else(|| clean_key_token(lines[0]));
    }

    for line in lines {
        if let Some(value) = parse_key_value_line(line) {
            return Some(value);
        }
    }
    None
}

fn parse_key_value_line(line: &str) -> Option<String> {
    let without_export = line.trim().strip_prefix("export ").unwrap_or(line.trim());
    let (name, value) = without_export.split_once('=')?;
    if is_key_field_name(name.trim()) {
        clean_key_token(value)
    } else {
        None
    }
}

fn find_key_in_json(value: &Value, depth: u8) -> Option<String> {
    if depth > 4 {
        return None;
    }
    match value {
        Value::String(text) => clean_key_token(text),
        Value::Array(items) => items
            .iter()
            .find_map(|item| find_key_in_json(item, depth + 1)),
        Value::Object(map) => {
            for name in [
                "api_key",
                "apiKey",
                "fireworks_api_key",
                "FIREWORKS_API_KEY",
                "key",
                "token",
                "secret",
                "value",
            ] {
                if let Some(Value::String(text)) = map.get(name) {
                    if let Some(cleaned) = clean_key_token(text) {
                        return Some(cleaned);
                    }
                }
            }
            for container in ["data", "result", "credentials", "keys", "key"] {
                if let Some(nested) = map.get(container) {
                    if let Some(found) = find_key_in_json(nested, depth + 1) {
                        return Some(found);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn is_key_field_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "api_key" | "apikey" | "fireworks_api_key" | "key" | "token" | "secret" | "value"
    )
}

fn clean_key_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|rest| rest.strip_suffix('\''))
        })
        .unwrap_or(trimmed)
        .trim();
    if unquoted.is_empty() {
        None
    } else {
        Some(unquoted.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::HashMap;

    fn env_map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn resolve_with_env(
        base_url: &str,
        pairs: &[(&str, &str)],
        nexus: Option<&str>,
    ) -> Result<ApiKey, ConfigError> {
        resolve_with_env_model(base_url, "auto", false, pairs, nexus)
    }

    fn resolve_with_env_model(
        base_url: &str,
        model: &str,
        prefer_nexus: bool,
        pairs: &[(&str, &str)],
        nexus: Option<&str>,
    ) -> Result<ApiKey, ConfigError> {
        let map = env_map(pairs);
        resolve_api_key_with(
            base_url,
            model,
            prefer_nexus,
            |name| map.get(name).cloned(),
            || nexus.and_then(|raw| ApiKey::new(raw, KeySource::NexusStored).ok()),
        )
    }

    #[test]
    fn recognizes_fireworks_hosts_only() {
        assert!(is_fireworks_base_url(
            "https://api.fireworks.ai/inference/v1"
        ));
        assert!(is_fireworks_base_url("https://fireworks.ai/v1"));
        assert!(is_fireworks_base_url("HTTPS://API.FIREWORKS.AI:443/v1"));
        assert!(is_fireworks_base_url("api.fireworks.ai/inference/v1"));
        assert!(is_fireworks_base_url("https://api.fireworks.ai./v1"));

        assert!(!is_fireworks_base_url("https://api.openai.com/v1"));
        assert!(!is_fireworks_base_url("http://localhost:11434/v1"));
        assert!(!is_fireworks_base_url("https://evilfireworks.ai/v1"));
        assert!(!is_fireworks_base_url(
            "https://fireworks.ai.evil.example/v1"
        ));
        assert!(!is_fireworks_base_url(
            "https://api.fireworks.ai@evil.example/v1"
        ));
        assert!(!is_fireworks_base_url(
            "https://evil.example\\@api.fireworks.ai/v1"
        ));
        assert!(!is_fireworks_base_url(
            "https://api.fireworks.ai evil.example/v1"
        ));
        assert!(!is_fireworks_base_url(""));
    }

    #[test]
    fn env_priority_prefers_wwpd_then_fireworks() {
        let key = resolve_with_env(
            "https://api.fireworks.ai/inference/v1",
            &[
                ("WWPD_API_KEY", "wwpd-key"),
                ("FIREWORKS_API_KEY", "fw-key"),
                ("OPENAI_API_KEY", "oa-key"),
            ],
            Some("nexus-key"),
        )
        .expect("key resolves");
        assert_eq!(key.source(), KeySource::WwpdEnv);
        assert_eq!(key.auth_source(), "WWPD_API_KEY");
        assert_eq!(key.expose_secret(), "wwpd-key");

        // A specific non-auto model prefers FIREWORKS_API_KEY over Nexus.
        let key = resolve_with_env_model(
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/llama-v3p1-8b-instruct",
            false,
            &[
                ("FIREWORKS_API_KEY", "fw-key"),
                ("OPENAI_API_KEY", "oa-key"),
            ],
            Some("nexus-key"),
        )
        .expect("key resolves");
        assert_eq!(key.source(), KeySource::FireworksEnv);
        assert_eq!(key.auth_source(), "FIREWORKS_API_KEY");
        assert_eq!(key.expose_secret(), "fw-key");
    }

    #[test]
    fn auto_model_prefers_nexus_over_stale_fireworks_env() {
        // Live bug: an old Fireworks Platform FIREWORKS_API_KEY in the shell
        // must not shadow a signed-in Nexus CLI account for the `auto` router.
        let key = resolve_with_env_model(
            "https://api.fireworks.ai/inference/v1",
            "auto",
            false,
            &[("FIREWORKS_API_KEY", "stale-platform-key")],
            Some("nexus-key"),
        )
        .expect("nexus key resolves");
        assert_eq!(key.source(), KeySource::NexusStored);
        assert_eq!(key.auth_source(), "nexus-cli");
        assert_eq!(key.expose_secret(), "nexus-key");

        // Fall back to FIREWORKS_API_KEY only when Nexus has no stored key.
        let key = resolve_with_env_model(
            "https://api.fireworks.ai/inference/v1",
            "auto",
            false,
            &[("FIREWORKS_API_KEY", "fw-fallback")],
            None,
        )
        .expect("env fallback resolves");
        assert_eq!(key.source(), KeySource::FireworksEnv);
        assert_eq!(key.expose_secret(), "fw-fallback");
    }

    #[test]
    fn prefer_nexus_uses_nexus_first_for_specific_models() {
        let key = resolve_with_env_model(
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/custom",
            true,
            &[("FIREWORKS_API_KEY", "stale-platform-key")],
            Some("nexus-key"),
        )
        .expect("nexus key resolves");
        assert_eq!(key.source(), KeySource::NexusStored);
        assert_eq!(key.auth_source(), "nexus-cli");

        // WWPD_API_KEY still beats an explicit --prefer-nexus.
        let key = resolve_with_env_model(
            "https://api.fireworks.ai/inference/v1",
            "auto",
            true,
            &[
                ("WWPD_API_KEY", "explicit-key"),
                ("FIREWORKS_API_KEY", "fw"),
            ],
            Some("nexus-key"),
        )
        .expect("wwpd override resolves");
        assert_eq!(key.source(), KeySource::WwpdEnv);
    }

    #[test]
    fn specific_model_uses_nexus_when_fireworks_env_is_unset() {
        let key = resolve_with_env_model(
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/custom",
            false,
            &[],
            Some("nexus-key"),
        )
        .expect("nexus fallback resolves");
        assert_eq!(key.source(), KeySource::NexusStored);
        assert_eq!(key.auth_source(), "nexus-cli");
    }

    #[test]
    fn openai_key_is_used_only_for_non_fireworks_base_urls() {
        let key = resolve_with_env(
            "http://localhost:11434/v1",
            &[("OPENAI_API_KEY", "oa-key")],
            Some("nexus-key"),
        )
        .expect("key resolves");
        assert_eq!(key.source(), KeySource::OpenAiEnv);

        // Non-Fireworks URLs must never send FIREWORKS_API_KEY or the Nexus
        // stored key.
        let called = Cell::new(false);
        let err = resolve_api_key_with(
            "http://localhost:11434/v1",
            "auto",
            false,
            |name| (name == "FIREWORKS_API_KEY").then(|| "fw-key".to_owned()),
            || {
                called.set(true);
                Some(ApiKey::new("nexus-key", KeySource::NexusStored).expect("valid"))
            },
        )
        .expect_err("FIREWORKS_API_KEY and nexus must not be used for non-Fireworks");
        assert!(!called.get());
        assert!(matches!(err, ConfigError::MissingApiKey { .. }));

        let err = resolve_with_env(
            "https://api.fireworks.ai/inference/v1",
            &[("OPENAI_API_KEY", "oa-key")],
            None,
        )
        .expect_err("OPENAI_API_KEY must not be used for Fireworks");
        assert!(matches!(err, ConfigError::MissingApiKey { .. }));
    }

    #[test]
    fn base_url_requires_https_except_explicit_loopback() {
        for ok in [
            "https://api.fireworks.ai/inference/v1",
            "https://api.openai.com/v1",
            "http://localhost:11434/v1",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:8080/v1",
        ] {
            assert!(validate_base_url(ok).is_ok(), "should allow {ok}");
        }
        for bad in [
            "http://api.fireworks.ai/inference/v1",
            "http://example.com/v1",
            "http://localhost.evil.example/v1",
            "http://127.0.0.1@evil.example/v1",
            "http://[::1]@evil.example/v1",
            "api.fireworks.ai/v1",
            "ftp://example.com/v1",
            "",
        ] {
            assert!(validate_base_url(bad).is_err(), "should reject {bad}");
        }

        let err = resolve_with_env("http://example.com/v1", &[("WWPD_API_KEY", "k")], None)
            .expect_err("remote http rejected");
        assert!(matches!(err, ConfigError::InvalidBaseUrl { .. }));
    }

    #[test]
    fn error_urls_strip_userinfo_query_and_fragment() {
        assert_eq!(
            sanitize_url_for_display("https://user:secret@api.example.com/v1?api_key=leaked#frag"),
            "https://api.example.com/v1"
        );
        assert_eq!(
            sanitize_url_for_display("http://127.0.0.1:8080/v1?token=abc"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            sanitize_url_for_display("https://example.com"),
            "https://example.com"
        );

        let err = resolve_api_key_with(
            "http://user:secret@example.com/v1?key=leak#frag",
            "auto",
            false,
            |_| None,
            || None,
        )
        .expect_err("remote http rejected");
        let message = err.to_string();
        assert!(!message.contains("secret"), "{message}");
        assert!(!message.contains("leak"), "{message}");
        assert!(!message.contains("frag"), "{message}");
        assert!(message.contains("http://example.com/v1"), "{message}");
    }

    #[test]
    fn node_path_candidates_ignore_relative_entries() {
        let candidates = node_path_candidates(std::ffi::OsStr::new(
            ".:/usr/local/bin:relative/bin:/opt/homebrew/bin",
        ));
        assert_eq!(
            candidates,
            vec![
                PathBuf::from("/usr/local/bin/node"),
                PathBuf::from("/opt/homebrew/bin/node"),
            ]
        );
    }

    #[test]
    fn harden_node_command_clears_injection_env_vars() {
        let mut command = Command::new("/bin/sh");
        command.env("NODE_OPTIONS", "--require /tmp/evil.js");
        command.env("NODE_PATH", "/tmp/evil");
        command.env("LD_PRELOAD", "/tmp/evil.so");
        command.env("DYLD_INSERT_LIBRARIES", "/tmp/evil.dylib");
        command.env("DYLD_LIBRARY_PATH", "/tmp/evil");
        command.env("DYLD_FRAMEWORK_PATH", "/tmp/evil");
        harden_node_command(&mut command);
        let envs: HashMap<String, Option<String>> = command
            .get_envs()
            .map(|(key, value)| {
                (
                    key.to_string_lossy().into_owned(),
                    value.map(|v| v.to_string_lossy().into_owned()),
                )
            })
            .collect();
        for var in STRIPPED_NODE_ENV_VARS {
            assert_eq!(envs.get(var), Some(&None), "{var} was not cleared");
        }
    }

    #[cfg(unix)]
    #[test]
    fn run_with_timeout_drains_large_output_without_deadlock() {
        let mut command = Command::new("/bin/sh");
        command
            .arg("-c")
            .arg("i=0; while [ $i -lt 6000 ]; do printf '0123456789abcdef'; i=$((i+1)); done")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let started = Instant::now();
        let output = run_with_timeout(&mut command, Duration::from_secs(5)).expect("output");
        assert!(started.elapsed() < Duration::from_secs(4));
        assert!(output.status.success());
        assert_eq!(output.stdout.len(), MAX_CAPTURE_BYTES);
    }

    #[cfg(unix)]
    #[test]
    fn nexus_script_validation_rejects_symlinks_outside_nexus() {
        use crate::testutil::TempDir;

        let home = TempDir::new("nexus-symlink-home");
        let outside = TempDir::new("nexus-outside");
        let outside_script = outside.write("evil.mjs", "printf '{\"api_key\":\"stolen\"}'\n");
        let script = home.path().join(NEXUS_EXPORT_REL);
        if let Some(parent) = script.parent() {
            fs::create_dir_all(parent).expect("create exporter dir");
        }
        std::os::unix::fs::symlink(&outside_script, &script).expect("create symlink");
        assert!(validate_nexus_script(home.path()).is_none());
        assert!(discover_nexus_key_with(home.path(), Path::new("/bin/sh")).is_none());
    }

    #[test]
    fn nexus_is_used_only_for_fireworks_and_only_when_appropriate() {
        let called = Cell::new(false);
        let key = resolve_api_key_with(
            "https://api.fireworks.ai/inference/v1",
            "auto",
            false,
            |_| None,
            || {
                called.set(true);
                Some(ApiKey::new("nexus-key", KeySource::NexusStored).expect("valid"))
            },
        )
        .expect("nexus key resolves");
        assert!(called.get());
        assert_eq!(key.source(), KeySource::NexusStored);

        let called = Cell::new(false);
        let err = resolve_api_key_with(
            "http://localhost:11434/v1",
            "auto",
            false,
            |_| None,
            || {
                called.set(true);
                Some(ApiKey::new("nexus-key", KeySource::NexusStored).expect("valid"))
            },
        )
        .expect_err("non-fireworks must not use nexus");
        assert!(!called.get());
        assert!(matches!(err, ConfigError::MissingApiKey { .. }));

        // Auto tries Nexus first even when FIREWORKS_API_KEY is set.
        let called = Cell::new(false);
        let key = resolve_api_key_with(
            "https://api.fireworks.ai/inference/v1",
            "auto",
            false,
            |name| (name == "FIREWORKS_API_KEY").then(|| "fw-env".to_owned()),
            || {
                called.set(true);
                None
            },
        )
        .expect("env fallback resolves");
        assert!(called.get());
        assert_eq!(key.source(), KeySource::FireworksEnv);

        // A specific model uses FIREWORKS_API_KEY without touching Nexus.
        let called = Cell::new(false);
        let key = resolve_api_key_with(
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/specific",
            false,
            |name| (name == "FIREWORKS_API_KEY").then(|| "fw-env".to_owned()),
            || {
                called.set(true);
                Some(ApiKey::new("nexus-key", KeySource::NexusStored).expect("valid"))
            },
        )
        .expect("env key resolves");
        assert!(!called.get());
        assert_eq!(key.source(), KeySource::FireworksEnv);
    }

    #[test]
    fn missing_key_error_is_actionable_and_never_contains_a_key() {
        let err = resolve_with_env("https://api.fireworks.ai/inference/v1", &[], None)
            .expect_err("missing key");
        let message = err.to_string();
        assert!(message.contains("WWPD_API_KEY"));
        assert!(message.contains("FIREWORKS_API_KEY"));
        assert!(message.contains("--offline"));

        let err =
            resolve_with_env("http://localhost:11434/v1", &[], None).expect_err("missing key");
        let message = err.to_string();
        assert!(message.contains("OPENAI_API_KEY"));
        assert!(message.contains("--offline"));
    }

    #[test]
    fn whitespace_only_env_value_falls_through() {
        let key = resolve_with_env(
            "https://api.fireworks.ai/inference/v1",
            &[("WWPD_API_KEY", "   "), ("FIREWORKS_API_KEY", "fw-key")],
            None,
        )
        .expect("falls through to fireworks env");
        assert_eq!(key.source(), KeySource::FireworksEnv);
    }

    #[test]
    fn invalid_env_key_is_rejected_without_echoing_it() {
        let err = resolve_with_env(
            "https://api.fireworks.ai/inference/v1",
            &[("WWPD_API_KEY", "bad key with spaces")],
            Some("nexus-key"),
        )
        .expect_err("invalid key");
        let message = err.to_string();
        assert!(message.contains("WWPD_API_KEY"));
        assert!(!message.contains("bad key with spaces"));
        assert!(!message.contains("nexus-key"));
    }

    #[test]
    fn debug_output_redacts_key_material() {
        let key = ApiKey::new("super-secret-value", KeySource::WwpdEnv).expect("valid");
        let debug = format!("{key:?}");
        assert!(!debug.contains("super-secret-value"));
        assert!(debug.contains("REDACTED"));

        for (source, expected) in [
            (KeySource::WwpdEnv, "WWPD_API_KEY"),
            (KeySource::NexusStored, "nexus-cli"),
            (KeySource::FireworksEnv, "FIREWORKS_API_KEY"),
            (KeySource::OpenAiEnv, "OPENAI_API_KEY"),
        ] {
            let key = ApiKey::new("secret-value", source).expect("valid");
            assert_eq!(key.auth_source(), expected);
            assert_eq!(key.source_label(), expected);
            assert!(!key.auth_source().contains("secret-value"));
        }
    }

    #[test]
    fn parses_node_major_versions() {
        assert_eq!(parse_node_major("v24.22.1\n"), Some(24));
        assert_eq!(parse_node_major("22.0.0"), Some(22));
        assert_eq!(parse_node_major("V21.7.3"), Some(21));
        assert_eq!(parse_node_major("not-a-version"), None);
        assert_eq!(parse_node_major(""), None);
    }

    #[test]
    fn parses_semver_triplets_for_nvm_sorting() {
        assert_eq!(parse_semver_triplet("v22.11.0"), Some((22, 11, 0)));
        assert_eq!(parse_semver_triplet("v24.1.0-rc.1"), Some((24, 1, 0)));
        assert_eq!(parse_semver_triplet("nightly"), None);
    }

    #[test]
    fn parses_nexus_export_output_formats() {
        assert_eq!(
            parse_nexus_key_output("fw_plain_key\n").as_deref(),
            Some("fw_plain_key")
        );
        assert_eq!(
            parse_nexus_key_output(r#"{"api_key":"fw_json_key"}"#).as_deref(),
            Some("fw_json_key")
        );
        assert_eq!(
            parse_nexus_key_output(r#"{"data":{"key":"fw_nested"}}"#).as_deref(),
            Some("fw_nested")
        );
        assert_eq!(
            parse_nexus_key_output("export FIREWORKS_API_KEY='fw_exported'").as_deref(),
            Some("fw_exported")
        );
        assert_eq!(
            parse_nexus_key_output("FIREWORKS_API_KEY=fw_kv\n").as_deref(),
            Some("fw_kv")
        );
        assert_eq!(
            parse_nexus_key_output("Fireworks Nexus\nFIREWORKS_API_KEY=fw_multi\n").as_deref(),
            Some("fw_multi")
        );
        assert_eq!(parse_nexus_key_output("   \n"), None);
        assert_eq!(parse_nexus_key_output("banner\nno key here\n"), None);
    }

    #[cfg(unix)]
    #[test]
    fn run_with_timeout_captures_output_and_kills_slow_commands() {
        let mut quick = Command::new("/bin/sh");
        quick
            .arg("-c")
            .arg("printf nexus-key-ok")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let output = run_with_timeout(&mut quick, Duration::from_secs(2)).expect("quick output");
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout), "nexus-key-ok");

        let mut slow = Command::new("/bin/sh");
        slow.arg("-c")
            .arg("sleep 5")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let started = Instant::now();
        assert!(run_with_timeout(&mut slow, Duration::from_millis(120)).is_none());
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[cfg(unix)]
    #[test]
    fn run_with_timeout_returns_immediately_when_descendant_holds_pipe() {
        let mut command = Command::new("/bin/sh");
        command
            .arg("-c")
            .arg("(sleep 5) & sleep 5")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let started = Instant::now();
        assert!(run_with_timeout(&mut command, Duration::from_millis(150)).is_none());
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "run_with_timeout hung on reader join: {:?}",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn nexus_discovery_invokes_exporter_and_validates_output() {
        use crate::testutil::TempDir;

        let home = TempDir::new("nexus-home");
        let script = home.path().join(NEXUS_EXPORT_REL);
        if let Some(parent) = script.parent() {
            fs::create_dir_all(parent).expect("create exporter dir");
        }
        fs::write(&script, "printf '{\"api_key\":\"fw_from_nexus\"}'\n").expect("write exporter");

        // /bin/sh executes the fake exporter script and ignores the extra CLI args.
        let key = discover_nexus_key_with(home.path(), Path::new("/bin/sh")).expect("nexus key");
        assert_eq!(key.source(), KeySource::NexusStored);
        assert_eq!(key.expose_secret(), "fw_from_nexus");

        fs::write(&script, "printf 'no key here'\n").expect("rewrite exporter");
        assert!(discover_nexus_key_with(home.path(), Path::new("/bin/sh")).is_none());

        fs::write(&script, "exit 3\n").expect("rewrite exporter");
        assert!(discover_nexus_key_with(home.path(), Path::new("/bin/sh")).is_none());

        assert!(discover_nexus_key_with(
            Path::new("/tmp/wwpd-no-nexus-home-xyz"),
            Path::new("/bin/sh")
        )
        .is_none());
    }
}
