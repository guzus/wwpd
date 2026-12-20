//! Parser for Claude Code JSONL transcripts (`~/.claude/projects/**/*.jsonl`).
//!
//! The parser is deliberately tolerant: unknown entry types, malformed JSON
//! lines, and content shapes it does not understand are skipped rather than
//! treated as fatal. It never panics on transcript input.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Cursor};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::SystemTime;

use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Maximum number of trailing characters kept in `Turn::assistant_tail`.
pub const ASSISTANT_TAIL_CHARS: usize = 1600;
/// Maximum number of characters kept in a tool-input summary.
const MAX_TOOL_SUMMARY_CHARS: usize = 160;
/// Maximum directory depth explored when scanning for transcripts.
const MAX_SCAN_DEPTH: usize = 12;

static SYSTEM_REMINDER_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)<system[-_]reminder>.*?</system[-_]reminder>").ok());
static WHITESPACE_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\s+").ok());

/// Errors from reading or locating transcripts.
#[derive(Debug, Error)]
pub enum TranscriptError {
    #[error("transcript `{path}` was not found")]
    NotFound { path: String },

    #[error("could not read transcript `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("no Claude Code transcripts (*.jsonl) were found under `{path}`")]
    NoSessions { path: String },
}

/// A tool invocation recorded in an assistant message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolUse {
    pub name: String,
    pub summary: String,
}

/// One user-prompt / assistant-response exchange.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Turn {
    /// Timestamp of the user prompt that opened this turn.
    pub started_at: Option<DateTime<Utc>>,
    /// Timestamp of the last assistant entry in this turn.
    pub ended_at: Option<DateTime<Utc>>,
    /// The real user prompt that opened this turn.
    pub user_prompt: String,
    /// Full assistant text across all assistant messages in this turn.
    pub assistant_text: String,
    /// Trailing slice of `assistant_text` (at most `ASSISTANT_TAIL_CHARS`).
    pub assistant_tail: String,
    /// Tools invoked by the assistant during this turn, in order.
    pub tools: Vec<ToolUse>,
}

impl Turn {
    /// Whether the assistant produced any text or tool activity in this turn.
    pub fn has_assistant_activity(&self) -> bool {
        !self.assistant_text.is_empty() || !self.tools.is_empty()
    }

    /// Tool names from the most recent `limit` tool calls, deduplicated while
    /// preserving the order of their last use.
    pub fn recent_tool_names(&self, limit: usize) -> Vec<String> {
        let start = self.tools.len().saturating_sub(limit);
        let mut names: Vec<String> = Vec::new();
        for tool in self.tools[start..].iter().rev() {
            if !names.contains(&tool.name) {
                names.push(tool.name.clone());
            }
        }
        names.reverse();
        names
    }
}

/// A parsed transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transcript {
    pub session_id: Option<String>,
    pub cwd: Option<String>,
    pub project: Option<String>,
    pub turns: Vec<Turn>,
    /// Number of JSON lines parsed successfully (including skipped kinds).
    pub parsed_entries: usize,
    /// Number of non-empty lines that were not valid entries.
    pub skipped_lines: usize,
}

impl Transcript {
    /// The most recent turn, if any.
    pub fn current_turn(&self) -> Option<(usize, &Turn)> {
        self.turns
            .len()
            .checked_sub(1)
            .map(|idx| (idx, &self.turns[idx]))
    }

    /// Real user prompts extracted from every turn.
    pub fn user_prompts(&self) -> Vec<UserPrompt> {
        self.turns
            .iter()
            .map(|turn| UserPrompt {
                text: turn.user_prompt.clone(),
                timestamp: turn.started_at,
                session_id: self.session_id.clone(),
                cwd: self.cwd.clone(),
                project: self.project.clone(),
            })
            .collect()
    }
}

/// A real user prompt with the context needed for style indexing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserPrompt {
    pub text: String,
    pub timestamp: Option<DateTime<Utc>>,
    pub session_id: Option<String>,
    pub cwd: Option<String>,
    pub project: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawEntry {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    message: Option<RawMessage>,
    #[serde(default)]
    timestamp: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(rename = "sessionId", default)]
    session_id: Option<String>,
    #[serde(rename = "isMeta", default)]
    is_meta: Option<bool>,
    #[serde(rename = "isSidechain", default)]
    is_sidechain: Option<bool>,
    #[serde(rename = "isCompactSummary", default)]
    is_compact_summary: Option<bool>,
    #[serde(rename = "userType", default)]
    user_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawMessage {
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: Option<Value>,
}

struct TurnBuilder {
    started_at: Option<DateTime<Utc>>,
    ended_at: Option<DateTime<Utc>>,
    user_prompt: String,
    assistant_text: String,
    tools: Vec<ToolUse>,
}

impl TurnBuilder {
    fn finish(self) -> Turn {
        let assistant_text = self.assistant_text.trim().to_owned();
        let assistant_tail = tail_chars(&assistant_text, ASSISTANT_TAIL_CHARS);
        Turn {
            started_at: self.started_at,
            ended_at: self.ended_at,
            user_prompt: self.user_prompt,
            assistant_text,
            assistant_tail,
            tools: self.tools,
        }
    }
}

/// Parse a transcript file. Malformed lines are counted and skipped.
pub fn parse_transcript_file(path: &Path) -> Result<Transcript, TranscriptError> {
    let path_label = path.display().to_string();
    if !path.is_file() {
        return Err(TranscriptError::NotFound { path: path_label });
    }
    let file = File::open(path).map_err(|source| TranscriptError::Io {
        path: path_label.clone(),
        source,
    })?;
    let reader = BufReader::new(file);
    Ok(parse_transcript_reader(reader, Some(path)))
}

/// Parse transcript JSONL from an in-memory string.
pub fn parse_transcript_str(content: &str) -> Transcript {
    parse_transcript_reader(Cursor::new(content.as_bytes()), None)
}

fn parse_transcript_reader<R: BufRead>(mut reader: R, path: Option<&Path>) -> Transcript {
    let mut turns: Vec<Turn> = Vec::new();
    let mut current: Option<TurnBuilder> = None;
    let mut session_id: Option<String> = None;
    let mut cwd: Option<String> = None;
    let mut parsed_entries = 0usize;
    let mut skipped_lines = 0usize;

    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let line = String::from_utf8_lossy(&buf);
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<RawEntry>(line) else {
            skipped_lines += 1;
            continue;
        };
        parsed_entries += 1;

        if session_id.is_none() {
            session_id = non_empty(entry.session_id.as_deref()).map(str::to_owned);
        }
        if cwd.is_none() {
            cwd = non_empty(entry.cwd.as_deref()).map(str::to_owned);
        }

        if entry.is_sidechain.unwrap_or(false)
            || entry.is_meta.unwrap_or(false)
            || entry.is_compact_summary.unwrap_or(false)
        {
            continue;
        }
        if entry
            .user_type
            .as_deref()
            .is_some_and(|kind| !kind.eq_ignore_ascii_case("external"))
        {
            continue;
        }

        let timestamp = entry.timestamp.as_deref().and_then(parse_timestamp);
        let Some(message) = entry.message.as_ref() else {
            continue;
        };

        match entry.kind.as_deref() {
            Some("user") => {
                if message
                    .role
                    .as_deref()
                    .is_some_and(|role| !role.eq_ignore_ascii_case("user"))
                {
                    continue;
                }
                let Some(content) = message.content.as_ref() else {
                    continue;
                };
                if let Some(prompt) = extract_user_text(content) {
                    if let Some(builder) = current.take() {
                        turns.push(builder.finish());
                    }
                    current = Some(TurnBuilder {
                        started_at: timestamp,
                        ended_at: None,
                        user_prompt: prompt,
                        assistant_text: String::new(),
                        tools: Vec::new(),
                    });
                }
            }
            Some("assistant") => {
                let Some(content) = message.content.as_ref() else {
                    continue;
                };
                let extracted = extract_assistant_content(content);
                if let Some(builder) = current.as_mut() {
                    if !extracted.text.is_empty() {
                        if !builder.assistant_text.is_empty() {
                            builder.assistant_text.push_str("\n\n");
                        }
                        builder.assistant_text.push_str(&extracted.text);
                    }
                    builder.tools.extend(extracted.tools);
                    if timestamp.is_some() {
                        builder.ended_at = timestamp;
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(builder) = current.take() {
        turns.push(builder.finish());
    }

    let project = project_name(cwd.as_deref(), path);
    Transcript {
        session_id,
        cwd,
        project,
        turns,
        parsed_entries,
        skipped_lines,
    }
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|text| !text.is_empty())
}

fn project_name(cwd: Option<&str>, transcript_path: Option<&Path>) -> Option<String> {
    if let Some(cwd) = cwd {
        if let Some(name) = Path::new(cwd)
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
        {
            return Some(name.to_owned());
        }
    }
    transcript_path
        .and_then(Path::parent)
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
}

/// Parse an RFC 3339 timestamp into UTC.
pub fn parse_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

/// Extract real user text from a Claude Code `message.content` value.
///
/// String content and arrays of `{type: "text"}` blocks are supported.
/// Tool-result-only entries, meta entries, and synthetic slash-command
/// messages return `None`.
pub fn extract_user_text(content: &Value) -> Option<String> {
    let raw = match content {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => {
            let mut parts: Vec<&str> = Vec::new();
            for block in blocks {
                if let Value::String(text) = block {
                    parts.push(text);
                    continue;
                }
                let Some(object) = block.as_object() else {
                    continue;
                };
                let block_type = object.get("type").and_then(Value::as_str).unwrap_or("");
                if block_type == "text" {
                    if let Some(text) = object.get("text").and_then(Value::as_str) {
                        parts.push(text);
                    }
                }
            }
            parts.join("\n\n")
        }
        _ => return None,
    };
    clean_user_prompt(&raw)
}

fn clean_user_prompt(raw: &str) -> Option<String> {
    let without_reminders = match SYSTEM_REMINDER_RE.as_ref() {
        Some(re) => re.replace_all(raw, ""),
        None => std::borrow::Cow::Borrowed(raw),
    };
    let cleaned = without_reminders.trim();
    if cleaned.is_empty() || is_meta_user_text(cleaned) {
        return None;
    }
    Some(cleaned.to_owned())
}

fn is_meta_user_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.starts_with("<command-")
        || lower.starts_with("<local-command-")
        || lower.starts_with("<ide_")
        || lower.starts_with("caveat: the messages below were generated")
        || lower.starts_with("[request interrupted by user")
        || lower.starts_with("this session is being continued from a previous conversation")
}

struct ExtractedAssistant {
    text: String,
    tools: Vec<ToolUse>,
}

fn extract_assistant_content(content: &Value) -> ExtractedAssistant {
    let mut parts: Vec<&str> = Vec::new();
    let mut tools = Vec::new();

    match content {
        Value::String(text) => parts.push(text),
        Value::Array(blocks) => {
            for block in blocks {
                if let Value::String(text) = block {
                    parts.push(text);
                    continue;
                }
                let Some(object) = block.as_object() else {
                    continue;
                };
                match object.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => {
                        if let Some(text) = object.get("text").and_then(Value::as_str) {
                            if !text.trim().is_empty() {
                                parts.push(text);
                            }
                        }
                    }
                    "tool_use" => {
                        let name = object
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|name| !name.is_empty())
                            .unwrap_or("unknown");
                        let summary = summarize_tool_input(name, object.get("input"));
                        tools.push(ToolUse {
                            name: name.to_owned(),
                            summary,
                        });
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }

    ExtractedAssistant {
        text: parts.join("\n\n").trim().to_owned(),
        tools,
    }
}

fn summarize_tool_input(name: &str, input: Option<&Value>) -> String {
    let Some(object) = input.and_then(Value::as_object) else {
        return String::new();
    };
    let keys: &[&str] = match name {
        "Bash" => &["command", "description"],
        "Read" | "Write" | "Edit" | "MultiEdit" | "NotebookEdit" => {
            &["file_path", "path", "notebook_path"]
        }
        "Glob" | "Grep" => &["pattern", "path"],
        "WebFetch" => &["url"],
        "WebSearch" => &["query"],
        "Task" | "Agent" => &["description", "subagent_type"],
        _ => &[
            "command",
            "file_path",
            "path",
            "query",
            "url",
            "pattern",
            "description",
        ],
    };
    for key in keys {
        if let Some(text) = object.get(*key).and_then(Value::as_str) {
            let collapsed = match WHITESPACE_RE.as_ref() {
                Some(re) => re.replace_all(text, " ").into_owned(),
                None => text.split_whitespace().collect::<Vec<_>>().join(" "),
            };
            if !collapsed.is_empty() {
                return truncate_chars(&collapsed, MAX_TOOL_SUMMARY_CHARS);
            }
        }
    }
    String::new()
}

/// Return at most the last `max_chars` characters of `text`.
pub fn tail_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let skip = count - max_chars;
    text.char_indices()
        .nth(skip)
        .map(|(index, _)| text[index..].trim_start().to_owned())
        .unwrap_or_else(|| text.to_owned())
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Extract every real user prompt from a transcript file.
pub fn extract_user_prompts(path: &Path) -> Result<Vec<UserPrompt>, TranscriptError> {
    let transcript = parse_transcript_file(path)?;
    Ok(transcript.user_prompts())
}

/// True when a path looks like a Claude Code subagent transcript.
pub fn is_subagent_transcript(path: &Path) -> bool {
    let in_subagents_dir = path.components().any(|component| {
        component
            .as_os_str()
            .to_str()
            .is_some_and(|part| part.eq_ignore_ascii_case("subagents"))
    });
    let agent_file = path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("agent-"));
    in_subagents_dir || agent_file
}

/// Collect every `.jsonl` file under `dir`, sorted by path.
pub fn collect_jsonl_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(dir.to_path_buf(), 0)];
    while let Some((current, depth)) = stack.pop() {
        if depth > MAX_SCAN_DEPTH {
            continue;
        }
        let Ok(entries) = fs::read_dir(&current) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if file_type.is_dir() {
                stack.push((path, depth + 1));
            } else if file_type.is_file()
                && path.extension().and_then(|ext| ext.to_str()) == Some("jsonl")
            {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// Session transcripts under `history_dir`, excluding subagent transcripts
/// when any main-session transcripts exist.
pub fn session_files(history_dir: &Path) -> Vec<PathBuf> {
    let all = collect_jsonl_files(history_dir);
    let main: Vec<PathBuf> = all
        .iter()
        .filter(|path| !is_subagent_transcript(path))
        .cloned()
        .collect();
    if main.is_empty() {
        all
    } else {
        main
    }
}

/// Find the most recently modified session transcript under `history_dir`.
pub fn find_latest_session(history_dir: &Path) -> Result<PathBuf, TranscriptError> {
    let candidates = session_files(history_dir);
    let latest = candidates
        .into_iter()
        .filter_map(|path| {
            let modified = fs::metadata(&path).ok()?.modified().ok()?;
            Some((modified, path))
        })
        .max_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    match latest {
        Some((_, path)) => Ok(path),
        None => Err(TranscriptError::NoSessions {
            path: history_dir.display().to_string(),
        }),
    }
}

/// Utility used by tests and callers that need a modified-time key.
pub fn modified_time(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

/// Deterministic 64-bit hash of string parts, used for turn/context
/// signatures in the live runner and watcher.
pub fn stable_hash(parts: &[&str]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for part in parts {
        part.hash(&mut hasher);
        0xffu8.hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;
    use std::time::Duration;

    const SAMPLE: &str = r#"{"type":"summary","summary":"A prior conversation","leafUuid":"x"}
{"parentUuid":null,"isSidechain":false,"userType":"external","cwd":"/Users/dev/code/demo-app","sessionId":"sess-1","type":"user","message":{"role":"user","content":"Why is the build failing?"},"uuid":"u1","timestamp":"2026-01-02T10:00:00.000Z"}
{"parentUuid":"u1","type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"hidden"},{"type":"text","text":"Let me check the test output."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"cargo test   --all-targets","description":"run tests"}}]},"uuid":"a1","timestamp":"2026-01-02T10:00:05.000Z"}
{"parentUuid":"a1","type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"test result: FAILED"}]},"uuid":"tr1","timestamp":"2026-01-02T10:00:06.000Z"}
{"parentUuid":"tr1","type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"The assertion in src/parser.rs fails because an empty line is rejected."},{"type":"tool_use","id":"t2","name":"Read","input":{"file_path":"/Users/dev/code/demo-app/src/parser.rs"}}]},"uuid":"a2","timestamp":"2026-01-02T10:00:09.000Z"}
{"type":"system","subtype":"compact_boundary","content":"compacted","timestamp":"2026-01-02T10:00:10.000Z"}
{"type":"user","isMeta":true,"message":{"role":"user","content":"meta entry"},"uuid":"m1","timestamp":"2026-01-02T10:00:11.000Z"}
{"type":"user","message":{"role":"user","content":"<command-name>/clear</command-name>"},"uuid":"c1","timestamp":"2026-01-02T10:00:12.000Z"}
not json at all
{"type":"user","message":{"role":"user","content":"Fix it and add a regression test."},"uuid":"u2","timestamp":"2026-01-02T10:01:00.000Z"}
{"type":"assistant","message":{"role":"assistant","content":"Done — added the test and it passes."},"uuid":"a3","timestamp":"2026-01-02T10:01:20.000Z"}
"#;

    #[test]
    fn parses_string_and_array_content_and_groups_turns() {
        let transcript = parse_transcript_str(SAMPLE);
        assert_eq!(transcript.session_id.as_deref(), Some("sess-1"));
        assert_eq!(transcript.cwd.as_deref(), Some("/Users/dev/code/demo-app"));
        assert_eq!(transcript.project.as_deref(), Some("demo-app"));
        assert_eq!(transcript.skipped_lines, 1);
        assert_eq!(transcript.turns.len(), 2);

        let first = &transcript.turns[0];
        assert_eq!(first.user_prompt, "Why is the build failing?");
        assert!(first
            .assistant_text
            .contains("Let me check the test output."));
        assert!(first.assistant_text.contains("assertion in src/parser.rs"));
        assert_eq!(first.tools.len(), 2);
        assert_eq!(first.tools[0].name, "Bash");
        assert_eq!(first.tools[0].summary, "cargo test --all-targets");
        assert_eq!(first.tools[1].name, "Read");
        assert_eq!(
            first.tools[1].summary,
            "/Users/dev/code/demo-app/src/parser.rs"
        );
        assert_eq!(
            first.started_at.expect("start timestamp").to_rfc3339(),
            "2026-01-02T10:00:00+00:00"
        );
        assert_eq!(
            first.ended_at.expect("end timestamp").to_rfc3339(),
            "2026-01-02T10:00:09+00:00"
        );
        assert_eq!(first.assistant_tail, first.assistant_text);

        let second = &transcript.turns[1];
        assert_eq!(second.user_prompt, "Fix it and add a regression test.");
        assert_eq!(
            second.assistant_text,
            "Done — added the test and it passes."
        );
        assert!(second.tools.is_empty());
    }

    #[test]
    fn tool_results_do_not_start_new_turns() {
        let transcript = parse_transcript_str(SAMPLE);
        assert_eq!(transcript.turns.len(), 2);
        assert!(transcript
            .turns
            .iter()
            .all(|turn| !turn.user_prompt.contains("tool_result")));
    }

    #[test]
    fn assistant_tail_keeps_only_the_end() {
        let long = format!("{}TAIL", "x".repeat(ASSISTANT_TAIL_CHARS + 50));
        let tail = tail_chars(&long, ASSISTANT_TAIL_CHARS);
        assert_eq!(tail.chars().count(), ASSISTANT_TAIL_CHARS);
        assert!(tail.ends_with("TAIL"));
        assert_eq!(tail_chars("short", 10), "short");
        assert_eq!(tail_chars("anything", 0), "");
        let unicode = "éééééé";
        assert_eq!(tail_chars(unicode, 3), "ééé");
    }

    #[test]
    fn strips_system_reminders_and_skips_synthetic_prompts() {
        let content = Value::String(
            "<system-reminder>secret internal note</system-reminder>\nFix the flaky test."
                .to_owned(),
        );
        assert_eq!(
            extract_user_text(&content).as_deref(),
            Some("Fix the flaky test.")
        );
        let only_reminder =
            Value::String("<system-reminder>nothing else</system-reminder>".to_owned());
        assert_eq!(extract_user_text(&only_reminder), None);
        let interrupted = Value::String("[Request interrupted by user]".to_owned());
        assert_eq!(extract_user_text(&interrupted), None);
        let caveat = Value::String(
            "Caveat: The messages below were generated by the user while running local commands."
                .to_owned(),
        );
        assert_eq!(extract_user_text(&caveat), None);
    }

    #[test]
    fn array_user_content_keeps_text_blocks() {
        let content = serde_json::json!([
            {"type": "tool_result", "tool_use_id": "t", "content": "ignored"},
            {"type": "text", "text": "Now tighten the error type."}
        ]);
        assert_eq!(
            extract_user_text(&content).as_deref(),
            Some("Now tighten the error type.")
        );
        let only_tool = serde_json::json!([{"type": "tool_result", "content": "ignored"}]);
        assert_eq!(extract_user_text(&only_tool), None);
    }

    #[test]
    fn sidechain_and_compact_summary_entries_are_skipped() {
        let jsonl = [
            r#"{"type":"user","message":{"role":"user","content":"real prompt"},"timestamp":"2026-01-01T00:00:00Z"}"#,
            r#"{"type":"assistant","isSidechain":true,"message":{"role":"assistant","content":"subagent chatter"},"timestamp":"2026-01-01T00:00:01Z"}"#,
            r#"{"type":"user","isCompactSummary":true,"message":{"role":"user","content":"summary of old chat"},"timestamp":"2026-01-01T00:00:02Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"real reply"},"timestamp":"2026-01-01T00:00:03Z"}"#,
        ]
        .join("\n");
        let transcript = parse_transcript_str(&jsonl);
        assert_eq!(transcript.turns.len(), 1);
        assert_eq!(transcript.turns[0].assistant_text, "real reply");
        assert!(!transcript.turns[0].assistant_text.contains("subagent"));
    }

    #[test]
    fn extract_user_prompts_reads_file() {
        let dir = TempDir::new("prompts");
        let path = dir.write("s.jsonl", SAMPLE);
        let prompts = extract_user_prompts(&path).expect("prompts parse");
        assert_eq!(prompts.len(), 2);
        assert_eq!(prompts[0].text, "Why is the build failing?");
        assert_eq!(prompts[0].project.as_deref(), Some("demo-app"));
        assert!(prompts[0].timestamp.is_some());
    }

    #[test]
    fn missing_file_is_a_clear_error() {
        let err = parse_transcript_file(Path::new("/tmp/wwpd-no-such-transcript.jsonl"))
            .expect_err("missing file");
        assert!(matches!(err, TranscriptError::NotFound { .. }));
    }

    #[test]
    fn recent_tool_names_dedupes_and_preserves_order() {
        let turn = Turn {
            started_at: None,
            ended_at: None,
            user_prompt: "p".to_owned(),
            assistant_text: String::new(),
            assistant_tail: String::new(),
            tools: vec![
                ToolUse {
                    name: "Read".into(),
                    summary: String::new(),
                },
                ToolUse {
                    name: "Bash".into(),
                    summary: String::new(),
                },
                ToolUse {
                    name: "Read".into(),
                    summary: String::new(),
                },
                ToolUse {
                    name: "Edit".into(),
                    summary: String::new(),
                },
            ],
        };
        assert_eq!(turn.recent_tool_names(3), vec!["Bash", "Read", "Edit"]);
        assert_eq!(turn.recent_tool_names(1), vec!["Edit"]);
    }

    #[test]
    fn finds_latest_session_by_modified_time() {
        let dir = TempDir::new("latest");
        let older = dir.write("proj-a/old.jsonl", SAMPLE);
        let newer = dir.write("proj-b/new.jsonl", SAMPLE);
        let agent = dir.write("proj-b/subagents/agent-xyz.jsonl", SAMPLE);
        let now = SystemTime::now();
        for (path, offset_secs) in [(&older, 100), (&newer, 200), (&agent, 500)] {
            let file = File::options()
                .write(true)
                .open(path)
                .expect("open for set_modified");
            file.set_modified(now + Duration::from_secs(offset_secs))
                .expect("set mtime");
        }
        let latest = find_latest_session(dir.path()).expect("latest session");
        assert_eq!(latest, newer);
    }

    #[test]
    fn latest_falls_back_to_subagent_files_when_nothing_else_exists() {
        let dir = TempDir::new("latest-fallback");
        let agent = dir.write("proj/subagents/agent-1.jsonl", SAMPLE);
        let latest = find_latest_session(dir.path()).expect("fallback session");
        assert_eq!(latest, agent);
    }

    #[test]
    fn missing_history_dir_reports_no_sessions() {
        let err = find_latest_session(Path::new("/tmp/wwpd-no-such-history-dir"))
            .expect_err("no sessions");
        assert!(matches!(err, TranscriptError::NoSessions { .. }));
    }

    #[test]
    fn session_files_prefers_main_sessions() {
        let dir = TempDir::new("session-files");
        let main = dir.write("p/main.jsonl", SAMPLE);
        let agent = dir.write("p/subagents/agent-1.jsonl", SAMPLE);
        let files = session_files(dir.path());
        assert_eq!(files, vec![main.clone()]);
        assert!(!files.contains(&agent));
        assert!(is_subagent_transcript(&agent));
        assert!(!is_subagent_transcript(&main));
    }
}
