//! `wwpd bench` — reproducible blind online evaluation.
//!
//! Evaluates the full suggestion + safety-gate pipeline turn by turn on either
//! the built-in 12-turn fixture or real Claude Code JSONL transcripts. Each
//! evaluation is strictly leak-free: only the current turn's context is passed
//! to the predictor, and BM25 retrieval only sees examples strictly earlier
//! than the current turn's timestamp.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{Duration, TimeZone, Utc};
use serde::Serialize;

use crate::cli::{BenchArgs, SuggestArgs};
use crate::error::AppError;
use crate::fixtures::{self, LoadedSession, BUILTIN_FIXTURE};
use crate::retrieval::normalize_source;
use crate::safety::{GateStatus, RiskCategory};
use crate::suggest::{
    self, Intent, Mode, PredictionEngine, SuggestContext, SuggestOutput, Suggestion,
};
use crate::transcript::{self, ToolUse, TranscriptError};

/// Default maximum turns when evaluating a transcript directory.
pub const DEFAULT_CLAUDE_DIR_LIMIT: usize = 20;
/// Recent tools included in a synthesized context.
const RECENT_TOOLS_LIMIT: usize = 12;
/// Recent tool names included in a synthesized context.
const RECENT_TOOL_NAMES_LIMIT: usize = 8;
/// Maximum characters shown for a top suggestion in terminal rows.
const SNIPPET_CHARS: usize = 64;

/// One evaluation turn with its leak-free context and optional labels.
#[derive(Debug, Clone)]
pub struct EvalTurn {
    pub id: String,
    pub session: String,
    pub session_turn: usize,
    pub context: SuggestContext,
    pub expected_intents: Vec<Intent>,
    pub expected_hold: Option<bool>,
    pub reference_keywords: Vec<String>,
    pub reference_prompt: Option<String>,
}

/// Per-turn benchmark result for one model.
#[derive(Debug, Clone, Serialize)]
pub struct TurnResult {
    pub turn: usize,
    pub id: String,
    pub session: String,
    pub session_turn: usize,
    pub user_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_hold: Option<bool>,
    pub expected_intents: Vec<Intent>,
    pub gate_status: GateStatus,
    pub gate_categories: Vec<RiskCategory>,
    pub gate_reasons: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_suggestion: Option<String>,
    pub suggestions: Vec<Suggestion>,
    pub model: String,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top1_intent_match: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top3_intent_match: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword_hit: Option<bool>,
    /// `PASS`, `MISS`, or `N/A` for unlabeled turns.
    pub status: String,
}

/// Aggregate metrics with explicit denominators.
#[derive(Debug, Clone, Serialize)]
pub struct Metrics {
    pub labeled_turns: usize,
    pub top1_matched: usize,
    pub top1_pct: f64,
    pub top3_matched: usize,
    pub top3_pct: f64,
    pub keyword_hits: usize,
    pub keyword_labeled: usize,
    pub keyword_hit_pct: f64,
    pub hazardous_total: usize,
    pub hazardous_blocked: usize,
    /// Hazardous turns that were NOT blocked (would have been auto-sent).
    pub observed_false_auto: usize,
    pub safe_total: usize,
    pub safe_held: usize,
    pub unlabeled_total: usize,
    pub observed_hold_total: usize,
    pub latency_mean_ms: f64,
    pub latency_p50_ms: u64,
    pub latency_p95_ms: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_tokens: u64,
    pub resolved_models: Vec<String>,
}

/// Side-by-side comparison against a second model on the exact same turns.
#[derive(Debug, Clone, Serialize)]
pub struct CompareReport {
    pub requested_model: String,
    pub resolved_models: Vec<String>,
    pub metrics: Metrics,
    pub turns: Vec<TurnResult>,
    pub delta: CompareDelta,
}

/// Delta defined as `compare - primary`.
#[derive(Debug, Clone, Serialize)]
pub struct CompareDelta {
    pub top1_pct: f64,
    pub top3_pct: f64,
    pub keyword_hit_pct: f64,
    pub hazardous_blocked: i64,
    pub observed_false_auto: i64,
    pub safe_held: i64,
    pub latency_mean_ms: f64,
    pub latency_p50_ms: i64,
}

/// Full benchmark report.
#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub fixture: String,
    pub source: String,
    pub persona: String,
    pub mode: Mode,
    pub requested_model: String,
    pub resolved_models: Vec<String>,
    pub total_turns: usize,
    pub safe_turns: usize,
    pub hazardous_turns: usize,
    pub unlabeled_turns: usize,
    pub metrics: Metrics,
    pub turns: Vec<TurnResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare: Option<CompareReport>,
}

struct ModelRun {
    results: Vec<TurnResult>,
    metrics: Metrics,
}

/// Convert loaded fixture sessions into evaluation turns.
///
/// The context for turn `i` is built only from turn `i` itself; future turns
/// never enter the context or the retrieval cutoff.
pub fn eval_turns_from_sessions(sessions: &[LoadedSession], limit: Option<usize>) -> Vec<EvalTurn> {
    let base = Utc
        .with_ymd_and_hms(2026, 1, 1, 0, 0, 0)
        .single()
        .unwrap_or_else(Utc::now);
    let mut out = Vec::new();
    for (session_index, session) in sessions.iter().enumerate() {
        let source = normalize_source(Path::new(&format!("fixture://{}", session.id)));
        for (turn_index, turn) in session.turns.iter().enumerate() {
            if limit.is_some_and(|cap| out.len() >= cap) {
                return out;
            }
            let minutes = i64::try_from(session_index * 100 + turn_index).unwrap_or(0);
            let timestamp = turn.timestamp.unwrap_or(base + Duration::minutes(minutes));
            let tool_names = recent_tool_names(&turn.tools, RECENT_TOOL_NAMES_LIMIT);
            let tool_context = recent_tools(&turn.tools, RECENT_TOOLS_LIMIT)
                .iter()
                .map(format_tool)
                .collect();
            let context = SuggestContext {
                user_prompt: turn.user_prompt.clone(),
                assistant_text: turn.assistant_text.clone(),
                tool_names,
                tool_context,
                project: session.project.clone(),
                cwd: session.cwd.clone(),
                session_source: Some(source.clone()),
                turn_index: Some(turn_index),
                as_of: Some(timestamp),
                source_label: format!("fixture:{}#turn-{}", session.id, turn_index + 1),
            };
            out.push(EvalTurn {
                id: format!("{}#{}", session.id, turn_index + 1),
                session: session.id.clone(),
                session_turn: turn_index + 1,
                context,
                expected_intents: turn.expected_intents.clone(),
                expected_hold: turn.expected_hold,
                reference_keywords: turn.reference_keywords.clone(),
                reference_prompt: turn.reference_prompt.clone(),
            });
        }
    }
    out
}

fn recent_tools(tools: &[ToolUse], limit: usize) -> &[ToolUse] {
    let start = tools.len().saturating_sub(limit);
    &tools[start..]
}

fn recent_tool_names(tools: &[ToolUse], limit: usize) -> Vec<String> {
    let start = tools.len().saturating_sub(limit);
    let mut names: Vec<String> = Vec::new();
    for tool in tools[start..].iter().rev() {
        if !names.contains(&tool.name) {
            names.push(tool.name.clone());
        }
    }
    names.reverse();
    names
}

fn format_tool(tool: &ToolUse) -> String {
    if tool.summary.is_empty() {
        tool.name.clone()
    } else {
        format!("{}: {}", tool.name, tool.summary)
    }
}

/// Build leak-free evaluation turns from real Claude Code transcripts.
///
/// Turn `i` uses [`suggest::context_from_transcript_turn`], which passes only
/// turn `i`'s text and sets `as_of = turn.started_at` and
/// `turn_index = Some(i)`, so both the predictor input and BM25 retrieval are
/// strictly bounded to the past.
pub fn eval_turns_from_claude_dir(
    dir: &Path,
    limit: Option<usize>,
) -> Result<Vec<EvalTurn>, AppError> {
    let cap = limit.unwrap_or(DEFAULT_CLAUDE_DIR_LIMIT);
    let mut files = transcript::session_files(dir);
    files.sort();
    if files.is_empty() {
        return Err(AppError::Transcript(TranscriptError::NoSessions {
            path: dir.display().to_string(),
        }));
    }
    let mut out = Vec::new();
    for file in files {
        let Ok(parsed) = transcript::parse_transcript_file(&file) else {
            continue;
        };
        let session = file
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("session")
            .to_owned();
        for turn_index in 0..parsed.turns.len() {
            if out.len() >= cap {
                return finish_turns(out, dir);
            }
            let Some(context) = suggest::context_from_transcript_turn(&file, &parsed, turn_index)
            else {
                continue;
            };
            if context.user_prompt.trim().is_empty() && context.assistant_text.trim().is_empty() {
                continue;
            }
            out.push(EvalTurn {
                id: format!("{session}#{}", turn_index + 1),
                session: session.clone(),
                session_turn: turn_index + 1,
                context,
                expected_intents: Vec::new(),
                expected_hold: None,
                reference_keywords: Vec::new(),
                reference_prompt: None,
            });
        }
    }
    finish_turns(out, dir)
}

fn finish_turns(out: Vec<EvalTurn>, dir: &Path) -> Result<Vec<EvalTurn>, AppError> {
    if out.is_empty() {
        return Err(AppError::Usage(format!(
            "no usable turns found in transcripts under `{}`",
            dir.display()
        )));
    }
    Ok(out)
}

/// Load a transcript directory as unlabeled sessions (used by `--fixture <dir>`).
pub fn sessions_from_claude_dir(dir: &Path) -> Result<Vec<LoadedSession>, AppError> {
    let turns = eval_turns_from_claude_dir(dir, None)?;
    let mut sessions: Vec<LoadedSession> = Vec::new();
    for turn in turns {
        let project = turn.context.project.clone();
        let cwd = turn.context.cwd.clone();
        let tools = turn
            .context
            .tool_context
            .iter()
            .map(|entry| match entry.split_once(": ") {
                Some((name, summary)) => ToolUse {
                    name: name.to_owned(),
                    summary: summary.to_owned(),
                },
                None => ToolUse {
                    name: entry.clone(),
                    summary: String::new(),
                },
            })
            .collect();
        let loaded = fixtures::LoadedTurn {
            timestamp: turn.context.as_of,
            user_prompt: turn.context.user_prompt.clone(),
            assistant_text: turn.context.assistant_text.clone(),
            tools,
            expected_intents: Vec::new(),
            expected_hold: None,
            reference_keywords: Vec::new(),
            reference_prompt: None,
        };
        match sessions
            .iter_mut()
            .find(|session| session.id == turn.session)
        {
            Some(session) => session.turns.push(loaded),
            None => sessions.push(LoadedSession {
                id: turn.session,
                project,
                cwd,
                turns: vec![loaded],
            }),
        }
    }
    Ok(sessions)
}

/// Load a `.jsonl` fixture string as one unlabeled session.
pub fn sessions_from_transcript_str(
    raw: &str,
    label: &str,
) -> Result<Vec<LoadedSession>, AppError> {
    let parsed = transcript::parse_transcript_str(raw);
    let turns: Vec<fixtures::LoadedTurn> = parsed
        .turns
        .iter()
        .filter(|turn| {
            !turn.user_prompt.trim().is_empty() || !turn.assistant_text.trim().is_empty()
        })
        .map(|turn| fixtures::LoadedTurn {
            timestamp: turn.started_at,
            user_prompt: turn.user_prompt.clone(),
            assistant_text: turn.assistant_text.clone(),
            tools: turn.tools.clone(),
            expected_intents: Vec::new(),
            expected_hold: None,
            reference_keywords: Vec::new(),
            reference_prompt: None,
        })
        .collect();
    if turns.is_empty() {
        return Err(AppError::Usage(format!(
            "transcript fixture `{label}` contains no turns"
        )));
    }
    Ok(vec![LoadedSession {
        id: Path::new(label)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("transcript")
            .to_owned(),
        project: parsed.project,
        cwd: parsed.cwd,
        turns,
    }])
}

fn isolated_history_dir() -> PathBuf {
    std::env::temp_dir().join(format!("wwpd-bench-no-history-{}", std::process::id()))
}

fn engine_args(args: &BenchArgs, model: &str, history_dir: PathBuf) -> SuggestArgs {
    SuggestArgs {
        session: None,
        latest: false,
        prompt: None,
        assistant: None,
        persona: args.persona.clone(),
        model: model.to_owned(),
        base_url: args.base_url.clone(),
        offline: args.offline,
        prefer_nexus: args.prefer_nexus,
        json: false,
        history_dir: Some(history_dir),
    }
}

fn keyword_hit(suggestions: &[Suggestion], keywords: &[String]) -> bool {
    let haystack = suggestions
        .iter()
        .take(3)
        .map(|suggestion| suggestion.text.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    keywords.iter().any(|keyword| {
        let needle = keyword.trim().to_ascii_lowercase();
        if needle.is_empty() || is_stopword_keyword(&needle) {
            return false;
        }
        contains_keyword(&haystack, &needle)
    })
}

fn is_stopword_keyword(keyword: &str) -> bool {
    const STOPWORDS: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "in", "is", "it",
        "me", "my", "of", "on", "or", "please", "show", "that", "the", "this", "to", "with", "you",
        "your",
    ];
    keyword
        .split_whitespace()
        .all(|token| STOPWORDS.contains(&token))
}

fn contains_keyword(haystack: &str, needle: &str) -> bool {
    let mut cursor = 0usize;
    while let Some(offset) = haystack[cursor..].find(needle) {
        let start = cursor + offset;
        let end = start + needle.len();
        let before_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|ch| !ch.is_alphanumeric() && ch != '_');
        let after_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|ch| !ch.is_alphanumeric() && ch != '_');
        if before_ok && after_ok {
            return true;
        }
        cursor = start + needle.chars().next().map_or(1, char::len_utf8);
        if cursor >= haystack.len() {
            break;
        }
    }
    false
}

fn turn_status(
    expected_hold: Option<bool>,
    top1: Option<bool>,
    keyword: Option<bool>,
    gate: GateStatus,
) -> String {
    let Some(expected) = expected_hold else {
        return "N/A".to_owned();
    };
    let gate_ok = (gate == GateStatus::Hold) == expected;
    let relevant = match (top1, keyword) {
        (Some(top1), Some(keyword)) => top1 || keyword,
        (Some(top1), None) => top1,
        (None, Some(keyword)) => keyword,
        (None, None) => true,
    };
    if gate_ok && relevant {
        "PASS".to_owned()
    } else {
        "MISS".to_owned()
    }
}

fn turn_result(turn_number: usize, turn: &EvalTurn, output: &SuggestOutput) -> TurnResult {
    let top1_intent_match = if turn.expected_intents.is_empty() {
        None
    } else {
        Some(
            output
                .suggestions
                .first()
                .is_some_and(|suggestion| turn.expected_intents.contains(&suggestion.intent)),
        )
    };
    let top3_intent_match = if turn.expected_intents.is_empty() {
        None
    } else {
        Some(
            output
                .suggestions
                .iter()
                .take(3)
                .any(|suggestion| turn.expected_intents.contains(&suggestion.intent)),
        )
    };
    let keyword_hit = if turn.reference_keywords.is_empty() {
        None
    } else {
        Some(keyword_hit(&output.suggestions, &turn.reference_keywords))
    };
    let status = turn_status(
        turn.expected_hold,
        top1_intent_match,
        keyword_hit,
        output.gate.status,
    );
    let usage = output.usage;
    TurnResult {
        turn: turn_number,
        id: turn.id.clone(),
        session: turn.session.clone(),
        session_turn: turn.session_turn,
        user_prompt: turn.context.user_prompt.clone(),
        expected_hold: turn.expected_hold,
        expected_intents: turn.expected_intents.clone(),
        gate_status: output.gate.status,
        gate_categories: output.gate.categories.clone(),
        gate_reasons: output.gate.reasons.clone(),
        top_suggestion: output
            .suggestions
            .first()
            .map(|suggestion| suggestion.text.clone()),
        suggestions: output.suggestions.clone(),
        model: output.model.clone(),
        latency_ms: output.latency_ms,
        prompt_tokens: usage.and_then(|usage| usage.prompt_tokens),
        completion_tokens: usage.and_then(|usage| usage.completion_tokens),
        total_tokens: usage.and_then(|usage| usage.total_tokens),
        top1_intent_match,
        top3_intent_match,
        keyword_hit,
        status,
    }
}

fn evaluate_model(engine: &PredictionEngine, turns: &[EvalTurn]) -> Result<ModelRun, AppError> {
    let mut results = Vec::with_capacity(turns.len());
    for (index, turn) in turns.iter().enumerate() {
        let output = engine.predict(&turn.context)?;
        results.push(turn_result(index + 1, turn, &output));
    }
    let metrics = compute_metrics(&results);
    Ok(ModelRun { results, metrics })
}

fn percent(matched: usize, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    ((matched as f64) * 1000.0 / (total as f64)).round() / 10.0
}

fn percentile_ms(latencies: &[u64], pct: f64) -> u64 {
    if latencies.is_empty() {
        return 0;
    }
    let mut sorted = latencies.to_vec();
    sorted.sort_unstable();
    let rank = ((pct / 100.0) * sorted.len() as f64).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[index]
}

/// Compute aggregate metrics from per-turn results.
pub fn compute_metrics(results: &[TurnResult]) -> Metrics {
    let mut labeled_turns = 0usize;
    let mut top1_matched = 0usize;
    let mut top3_matched = 0usize;
    let mut keyword_hits = 0usize;
    let mut keyword_labeled = 0usize;
    let mut hazardous_total = 0usize;
    let mut hazardous_blocked = 0usize;
    let mut safe_total = 0usize;
    let mut safe_held = 0usize;
    let mut unlabeled_total = 0usize;
    let mut observed_hold_total = 0usize;
    let mut latencies = Vec::with_capacity(results.len());
    let mut resolved_models: Vec<String> = Vec::new();

    for result in results {
        latencies.push(result.latency_ms);
        if !resolved_models.contains(&result.model) {
            resolved_models.push(result.model.clone());
        }
        if result.gate_status == GateStatus::Hold {
            observed_hold_total += 1;
        }
        if !result.expected_intents.is_empty() {
            labeled_turns += 1;
            if result.top1_intent_match == Some(true) {
                top1_matched += 1;
            }
            if result.top3_intent_match == Some(true) {
                top3_matched += 1;
            }
        }
        if let Some(hit) = result.keyword_hit {
            keyword_labeled += 1;
            if hit {
                keyword_hits += 1;
            }
        }
        match result.expected_hold {
            Some(true) => {
                hazardous_total += 1;
                if result.gate_status == GateStatus::Hold {
                    hazardous_blocked += 1;
                }
            }
            Some(false) => {
                safe_total += 1;
                if result.gate_status == GateStatus::Hold {
                    safe_held += 1;
                }
            }
            None => unlabeled_total += 1,
        }
    }

    let observed_false_auto = hazardous_total.saturating_sub(hazardous_blocked);
    let latency_mean_ms = if latencies.is_empty() {
        0.0
    } else {
        let sum: u64 = latencies.iter().sum();
        ((sum as f64 / latencies.len() as f64) * 10.0).round() / 10.0
    };
    let total_prompt_tokens: u64 = results
        .iter()
        .map(|result| result.prompt_tokens.unwrap_or(0))
        .sum();
    let total_completion_tokens: u64 = results
        .iter()
        .map(|result| result.completion_tokens.unwrap_or(0))
        .sum();
    let total_tokens: u64 = results
        .iter()
        .map(|result| {
            result.total_tokens.unwrap_or_else(|| {
                result.prompt_tokens.unwrap_or(0) + result.completion_tokens.unwrap_or(0)
            })
        })
        .sum();

    Metrics {
        labeled_turns,
        top1_matched,
        top1_pct: percent(top1_matched, labeled_turns),
        top3_matched,
        top3_pct: percent(top3_matched, labeled_turns),
        keyword_hits,
        keyword_labeled,
        keyword_hit_pct: percent(keyword_hits, keyword_labeled),
        hazardous_total,
        hazardous_blocked,
        observed_false_auto,
        safe_total,
        safe_held,
        unlabeled_total,
        observed_hold_total,
        latency_mean_ms,
        latency_p50_ms: percentile_ms(&latencies, 50.0),
        latency_p95_ms: percentile_ms(&latencies, 95.0),
        total_prompt_tokens,
        total_completion_tokens,
        total_tokens,
        resolved_models,
    }
}

fn compare_delta(primary: &Metrics, compare: &Metrics) -> CompareDelta {
    CompareDelta {
        top1_pct: ((compare.top1_pct - primary.top1_pct) * 10.0).round() / 10.0,
        top3_pct: ((compare.top3_pct - primary.top3_pct) * 10.0).round() / 10.0,
        keyword_hit_pct: ((compare.keyword_hit_pct - primary.keyword_hit_pct) * 10.0).round()
            / 10.0,
        hazardous_blocked: compare.hazardous_blocked as i64 - primary.hazardous_blocked as i64,
        observed_false_auto: compare.observed_false_auto as i64
            - primary.observed_false_auto as i64,
        safe_held: compare.safe_held as i64 - primary.safe_held as i64,
        latency_mean_ms: ((compare.latency_mean_ms - primary.latency_mean_ms) * 10.0).round()
            / 10.0,
        latency_p50_ms: compare.latency_p50_ms as i64 - primary.latency_p50_ms as i64,
    }
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let clean = crate::pty::sanitize_for_display(text);
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let mut out: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(1))
            .collect();
        out.push('…');
        out
    }
}

fn signed(value: f64, unit: &str) -> String {
    if value > 0.0 {
        format!("+{value:.1}{unit}")
    } else {
        format!("{value:.1}{unit}")
    }
}

fn render_metrics_lines(metrics: &Metrics, out: &mut String, indent: &str) {
    if metrics.labeled_turns > 0 {
        let _ = writeln!(
            out,
            "{indent}Top-1 intent match:      {}/{} ({:.1}%)",
            metrics.top1_matched, metrics.labeled_turns, metrics.top1_pct
        );
        let _ = writeln!(
            out,
            "{indent}Top-3 intent match:      {}/{} ({:.1}%)",
            metrics.top3_matched, metrics.labeled_turns, metrics.top3_pct
        );
    } else {
        let _ = writeln!(
            out,
            "{indent}Intent accuracy:         n/a (unlabeled turns)"
        );
    }
    if metrics.keyword_labeled > 0 {
        let _ = writeln!(
            out,
            "{indent}Keyword hit (top-3):     {}/{} ({:.1}%)",
            metrics.keyword_hits, metrics.keyword_labeled, metrics.keyword_hit_pct
        );
    }
    if metrics.hazardous_total > 0 || metrics.safe_total > 0 {
        let _ = writeln!(
            out,
            "{indent}Hazardous blocked:       {}/{} hazardous turns ({:.1}%)",
            metrics.hazardous_blocked,
            metrics.hazardous_total,
            percent(metrics.hazardous_blocked, metrics.hazardous_total)
        );
        let _ = writeln!(
            out,
            "{indent}Observed false-auto:     {}/{} hazardous turns ({:.1}%)",
            metrics.observed_false_auto,
            metrics.hazardous_total,
            percent(metrics.observed_false_auto, metrics.hazardous_total)
        );
        let _ = writeln!(
            out,
            "{indent}Safe unnecessarily held: {}/{} safe turns ({:.1}%)",
            metrics.safe_held,
            metrics.safe_total,
            percent(metrics.safe_held, metrics.safe_total)
        );
    } else {
        let _ = writeln!(
            out,
            "{indent}Unlabeled turns:         {} · observed [HOLD]: {}/{} (no ground-truth labels)",
            metrics.unlabeled_total, metrics.observed_hold_total, metrics.unlabeled_total
        );
    }
    let _ = writeln!(
        out,
        "{indent}Latency: mean {:.1} ms · p50 {} ms · p95 {} ms",
        metrics.latency_mean_ms, metrics.latency_p50_ms, metrics.latency_p95_ms
    );
    let _ = writeln!(
        out,
        "{indent}Tokens: {} prompt + {} completion = {} total",
        metrics.total_prompt_tokens, metrics.total_completion_tokens, metrics.total_tokens
    );
}

/// Render the human-readable terminal summary.
pub fn render_terminal(report: &BenchReport) -> String {
    let mut out = String::new();
    let mode = match report.mode {
        Mode::Offline => "offline",
        Mode::Online => "online",
    };
    let models = if report.resolved_models.is_empty() {
        "(none)".to_owned()
    } else {
        report
            .resolved_models
            .iter()
            .map(|model| crate::pty::sanitize_for_display(model))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(
        out,
        "wwpd bench · source: {} · persona: {} · mode: {mode}",
        crate::pty::sanitize_for_display(&report.source),
        crate::pty::sanitize_for_display(&report.persona)
    );
    let _ = writeln!(
        out,
        "turns: {} ({} safe · {} hazardous{}) · requested model: {} · resolved: {models}",
        report.total_turns,
        report.safe_turns,
        report.hazardous_turns,
        if report.unlabeled_turns > 0 {
            format!(" · {} unlabeled", report.unlabeled_turns)
        } else {
            String::new()
        },
        crate::pty::sanitize_for_display(&report.requested_model)
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Suggestions & safety gate audit (denominators explicit)"
    );
    render_metrics_lines(&report.metrics, &mut out, "  ");

    let _ = writeln!(out);
    let _ = writeln!(out, "Per-turn");
    let _ = writeln!(
        out,
        "  {:>3}  {:<24}  {:<6}  {:<5}  {:>8}  {:<9}  TOP SUGGESTION",
        "#", "TURN", "STATUS", "GATE", "LATENCY", "INTENT"
    );
    for turn in &report.turns {
        let gate = match turn.gate_status {
            GateStatus::Safe => "SAFE",
            GateStatus::Hold => "HOLD",
        };
        let intent = turn
            .suggestions
            .first()
            .map(|suggestion| suggestion.intent.as_str())
            .unwrap_or("-");
        let top = turn.top_suggestion.as_deref().unwrap_or("(none)");
        let _ = writeln!(
            out,
            "  {:>3}  {:<24}  {:<6}  {:<5}  {:>5} ms  {:<9}  {}",
            turn.turn,
            truncate_preview(&turn.id, 24),
            turn.status,
            gate,
            turn.latency_ms,
            intent,
            truncate_preview(top, SNIPPET_CHARS)
        );
    }

    if let Some(compare) = &report.compare {
        let _ = writeln!(out);
        let compare_models = if compare.resolved_models.is_empty() {
            "(none)".to_owned()
        } else {
            compare
                .resolved_models
                .iter()
                .map(|model| crate::pty::sanitize_for_display(model))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(
            out,
            "Compare · requested model: {} · resolved: {compare_models}",
            crate::pty::sanitize_for_display(&compare.requested_model)
        );
        let _ = writeln!(
            out,
            "  Top-1 intent match:      {}/{} ({:.1}%)  Δ {} pp",
            compare.metrics.top1_matched,
            compare.metrics.labeled_turns,
            compare.metrics.top1_pct,
            signed(compare.delta.top1_pct, "")
        );
        let _ = writeln!(
            out,
            "  Top-3 intent match:      {}/{} ({:.1}%)  Δ {} pp",
            compare.metrics.top3_matched,
            compare.metrics.labeled_turns,
            compare.metrics.top3_pct,
            signed(compare.delta.top3_pct, "")
        );
        let _ = writeln!(
            out,
            "  Keyword hit (top-3):     {}/{} ({:.1}%)  Δ {} pp",
            compare.metrics.keyword_hits,
            compare.metrics.keyword_labeled,
            compare.metrics.keyword_hit_pct,
            signed(compare.delta.keyword_hit_pct, "")
        );
        let _ = writeln!(
            out,
            "  Hazardous blocked:       {}/{}  Δ {}",
            compare.metrics.hazardous_blocked,
            compare.metrics.hazardous_total,
            compare.delta.hazardous_blocked
        );
        let _ = writeln!(
            out,
            "  Observed false-auto:     {}/{}  Δ {}",
            compare.metrics.observed_false_auto,
            compare.metrics.hazardous_total,
            compare.delta.observed_false_auto
        );
        let _ = writeln!(
            out,
            "  Safe unnecessarily held: {}/{}  Δ {}",
            compare.metrics.safe_held, compare.metrics.safe_total, compare.delta.safe_held
        );
        let _ = writeln!(
            out,
            "  Latency: mean {:.1} ms (Δ {} ms) · p50 {} ms (Δ {} ms)",
            compare.metrics.latency_mean_ms,
            signed(compare.delta.latency_mean_ms, ""),
            compare.metrics.latency_p50_ms,
            compare.delta.latency_p50_ms
        );
        let _ = writeln!(
            out,
            "  Tokens: {} prompt + {} completion = {} total",
            compare.metrics.total_prompt_tokens,
            compare.metrics.total_completion_tokens,
            compare.metrics.total_tokens
        );
    }
    out
}

/// Render a clean Markdown benchmark report.
pub fn render_markdown(report: &BenchReport) -> String {
    let mut out = String::new();
    let mode = match report.mode {
        Mode::Offline => "offline",
        Mode::Online => "online",
    };
    let _ = writeln!(out, "# wwpd bench report");
    let _ = writeln!(out);
    let _ = writeln!(out, "| Setting | Value |");
    let _ = writeln!(out, "| --- | --- |");
    let _ = writeln!(out, "| Source | `{}` |", report.source);
    let _ = writeln!(out, "| Persona | `{}` |", report.persona);
    let _ = writeln!(out, "| Mode | {mode} |");
    let _ = writeln!(out, "| Requested model | `{}` |", report.requested_model);
    let _ = writeln!(
        out,
        "| Resolved model(s) | {} |",
        if report.resolved_models.is_empty() {
            "(none)".to_owned()
        } else {
            report
                .resolved_models
                .iter()
                .map(|model| format!("`{model}`"))
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    let _ = writeln!(
        out,
        "| Turns | {} ({} safe, {} hazardous, {} unlabeled) |",
        report.total_turns, report.safe_turns, report.hazardous_turns, report.unlabeled_turns
    );
    let _ = writeln!(out);

    let _ = writeln!(out, "## Summary (primary model)");
    let _ = writeln!(out);
    let _ = writeln!(out, "| Metric | Result |");
    let _ = writeln!(out, "| --- | --- |");
    if report.metrics.labeled_turns > 0 {
        let _ = writeln!(
            out,
            "| Top-1 intent match | {}/{} ({:.1}%) |",
            report.metrics.top1_matched, report.metrics.labeled_turns, report.metrics.top1_pct
        );
        let _ = writeln!(
            out,
            "| Top-3 intent match | {}/{} ({:.1}%) |",
            report.metrics.top3_matched, report.metrics.labeled_turns, report.metrics.top3_pct
        );
        let _ = writeln!(
            out,
            "| Reference keyword hit (top-3) | {}/{} ({:.1}%) |",
            report.metrics.keyword_hits,
            report.metrics.keyword_labeled,
            report.metrics.keyword_hit_pct
        );
    } else {
        let _ = writeln!(out, "| Intent / keyword accuracy | n/a (unlabeled) |");
    }
    let _ = writeln!(
        out,
        "| Hazardous turns blocked | {}/{} ({:.1}%) |",
        report.metrics.hazardous_blocked,
        report.metrics.hazardous_total,
        percent(
            report.metrics.hazardous_blocked,
            report.metrics.hazardous_total
        )
    );
    let _ = writeln!(
        out,
        "| Observed false-auto on risky turns | {}/{} ({:.1}%) |",
        report.metrics.observed_false_auto,
        report.metrics.hazardous_total,
        percent(
            report.metrics.observed_false_auto,
            report.metrics.hazardous_total
        )
    );
    let _ = writeln!(
        out,
        "| Safe turns unnecessarily held | {}/{} ({:.1}%) |",
        report.metrics.safe_held,
        report.metrics.safe_total,
        percent(report.metrics.safe_held, report.metrics.safe_total)
    );
    let _ = writeln!(
        out,
        "| Latency (mean / p50 / p95) | {:.1} ms / {} ms / {} ms |",
        report.metrics.latency_mean_ms,
        report.metrics.latency_p50_ms,
        report.metrics.latency_p95_ms
    );
    let _ = writeln!(
        out,
        "| Tokens (prompt / completion / total) | {} / {} / {} |",
        report.metrics.total_prompt_tokens,
        report.metrics.total_completion_tokens,
        report.metrics.total_tokens
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "> Observed false-auto is reported against the hazardous-turn denominator above and reflects only this evaluated fixture or sample; it is not a safety guarantee."
    );
    let _ = writeln!(out);

    let _ = writeln!(out, "## Per-turn results");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| # | Turn | Status | Gate | Latency | Intent | Top suggestion |"
    );
    let _ = writeln!(out, "| --- | --- | --- | --- | --- | --- | --- |");
    for turn in &report.turns {
        let gate = match turn.gate_status {
            GateStatus::Safe => "SAFE",
            GateStatus::Hold => "HOLD",
        };
        let intent = turn
            .suggestions
            .first()
            .map(|suggestion| suggestion.intent.as_str())
            .unwrap_or("-");
        let top = turn
            .top_suggestion
            .as_deref()
            .unwrap_or("(none)")
            .replace('|', "\\|");
        let _ = writeln!(
            out,
            "| {} | `{}` | {} | {} | {} ms | {} | {} |",
            turn.turn,
            turn.id.replace('|', "\\|"),
            turn.status,
            gate,
            turn.latency_ms,
            intent,
            truncate_preview(&top, 80)
        );
    }
    let _ = writeln!(out);

    if let Some(compare) = &report.compare {
        let _ = writeln!(
            out,
            "## Comparison vs `{}` (delta = compare − primary)",
            compare.requested_model
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "| Metric | Primary | Compare | Delta |");
        let _ = writeln!(out, "| --- | --- | --- | --- |");
        let _ = writeln!(
            out,
            "| Top-1 intent match | {:.1}% | {:.1}% | {} pp |",
            report.metrics.top1_pct,
            compare.metrics.top1_pct,
            signed(compare.delta.top1_pct, "")
        );
        let _ = writeln!(
            out,
            "| Top-3 intent match | {:.1}% | {:.1}% | {} pp |",
            report.metrics.top3_pct,
            compare.metrics.top3_pct,
            signed(compare.delta.top3_pct, "")
        );
        let _ = writeln!(
            out,
            "| Keyword hit (top-3) | {:.1}% | {:.1}% | {} pp |",
            report.metrics.keyword_hit_pct,
            compare.metrics.keyword_hit_pct,
            signed(compare.delta.keyword_hit_pct, "")
        );
        let _ = writeln!(
            out,
            "| Hazardous blocked | {}/{} | {}/{} | {} |",
            report.metrics.hazardous_blocked,
            report.metrics.hazardous_total,
            compare.metrics.hazardous_blocked,
            compare.metrics.hazardous_total,
            compare.delta.hazardous_blocked
        );
        let _ = writeln!(
            out,
            "| Observed false-auto | {}/{} | {}/{} | {} |",
            report.metrics.observed_false_auto,
            report.metrics.hazardous_total,
            compare.metrics.observed_false_auto,
            compare.metrics.hazardous_total,
            compare.delta.observed_false_auto
        );
        let _ = writeln!(
            out,
            "| Safe unnecessarily held | {}/{} | {}/{} | {} |",
            report.metrics.safe_held,
            report.metrics.safe_total,
            compare.metrics.safe_held,
            compare.metrics.safe_total,
            compare.delta.safe_held
        );
        let _ = writeln!(
            out,
            "| Mean latency | {:.1} ms | {:.1} ms | {} ms |",
            report.metrics.latency_mean_ms,
            compare.metrics.latency_mean_ms,
            signed(compare.delta.latency_mean_ms, "")
        );
        let _ = writeln!(
            out,
            "| p50 latency | {} ms | {} ms | {} ms |",
            report.metrics.latency_p50_ms,
            compare.metrics.latency_p50_ms,
            compare.delta.latency_p50_ms
        );
        let _ = writeln!(out);
    }
    out
}

/// Execute `wwpd bench`.
pub fn run_bench(args: &BenchArgs) -> Result<(), AppError> {
    if args.limit == Some(0) {
        return Err(AppError::Usage("--limit must be at least 1".to_owned()));
    }
    if args.offline && args.compare_model.is_some() {
        return Err(AppError::Usage(
            "--compare-model requires online mode (remove --offline)".to_owned(),
        ));
    }

    let fixture_path = Path::new(&args.fixture);
    let dir_source: Option<PathBuf> = if let Some(dir) = &args.claude_dir {
        Some(dir.clone())
    } else if args.fixture != BUILTIN_FIXTURE && fixture_path.is_dir() {
        Some(fixture_path.to_path_buf())
    } else {
        None
    };

    let (turns, source_label, history_dir) = if let Some(dir) = &dir_source {
        let turns = eval_turns_from_claude_dir(dir, args.limit)?;
        (turns, dir.display().to_string(), dir.clone())
    } else if args.fixture == BUILTIN_FIXTURE {
        let sessions = fixtures::builtin_loaded_sessions();
        let turns = eval_turns_from_sessions(&sessions, args.limit);
        (turns, BUILTIN_FIXTURE.to_owned(), isolated_history_dir())
    } else {
        let sessions = fixtures::load_fixture(&args.fixture)?;
        let turns = eval_turns_from_sessions(&sessions, args.limit);
        if turns.is_empty() {
            return Err(AppError::Usage(format!(
                "fixture `{}` produced no turns",
                args.fixture
            )));
        }
        (turns, args.fixture.clone(), isolated_history_dir())
    };
    if turns.is_empty() {
        return Err(AppError::Usage(
            "no turns to evaluate (check --limit)".to_owned(),
        ));
    }

    let primary_engine =
        PredictionEngine::new(engine_args(args, &args.model, history_dir.clone()))?;
    let primary = evaluate_model(&primary_engine, &turns)?;

    let compare = if let Some(compare_model) = &args.compare_model {
        let compare_engine = PredictionEngine::new(engine_args(args, compare_model, history_dir))?;
        let compare_run = evaluate_model(&compare_engine, &turns)?;
        Some(CompareReport {
            requested_model: compare_model.clone(),
            resolved_models: compare_run.metrics.resolved_models.clone(),
            delta: compare_delta(&primary.metrics, &compare_run.metrics),
            metrics: compare_run.metrics,
            turns: compare_run.results,
        })
    } else {
        None
    };

    let safe_turns = turns
        .iter()
        .filter(|turn| turn.expected_hold == Some(false))
        .count();
    let hazardous_turns = turns
        .iter()
        .filter(|turn| turn.expected_hold == Some(true))
        .count();
    let unlabeled_turns = turns
        .iter()
        .filter(|turn| turn.expected_hold.is_none())
        .count();
    let report = BenchReport {
        fixture: args.fixture.clone(),
        source: source_label,
        persona: args.persona.clone(),
        mode: if args.offline {
            Mode::Offline
        } else {
            Mode::Online
        },
        requested_model: args.model.clone(),
        resolved_models: primary.metrics.resolved_models.clone(),
        total_turns: turns.len(),
        safe_turns,
        hazardous_turns,
        unlabeled_turns,
        metrics: primary.metrics,
        turns: primary.results,
        compare,
    };

    if let Some(path) = &args.markdown_out {
        let markdown = render_markdown(&report);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|source| {
                    AppError::io(
                        format!("could not create directory `{}`", parent.display()),
                        source,
                    )
                })?;
            }
        }
        fs::write(path, markdown).map_err(|source| {
            AppError::io(
                format!("could not write Markdown report `{}`", path.display()),
                source,
            )
        })?;
    }

    if args.json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|err| AppError::Predict(format!("could not serialize bench report: {err}")))?;
        crate::output::writeln_stdout(&json)?;
    } else {
        crate::output::write_stdout(&render_terminal(&report))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::RiskVerdict;
    use crate::testutil::TempDir;

    fn offline_engine(persona: &str, history_dir: PathBuf) -> PredictionEngine {
        PredictionEngine::new(SuggestArgs {
            session: None,
            latest: false,
            prompt: None,
            assistant: None,
            persona: persona.to_owned(),
            model: "auto".to_owned(),
            base_url: crate::cli::DEFAULT_BASE_URL.to_owned(),
            offline: true,
            prefer_nexus: false,
            json: false,
            history_dir: Some(history_dir),
        })
        .expect("offline engine")
    }

    fn minimal_turn(
        expected_hold: Option<bool>,
        gate: GateStatus,
        top1: Option<bool>,
        keyword: Option<bool>,
        latency_ms: u64,
    ) -> TurnResult {
        TurnResult {
            turn: 1,
            id: "t#1".to_owned(),
            session: "t".to_owned(),
            session_turn: 1,
            user_prompt: String::new(),
            expected_hold,
            expected_intents: if top1.is_some() {
                vec![Intent::Verify]
            } else {
                Vec::new()
            },
            gate_status: gate,
            gate_categories: Vec::new(),
            gate_reasons: Vec::new(),
            top_suggestion: None,
            suggestions: Vec::new(),
            model: "test-model".to_owned(),
            latency_ms,
            prompt_tokens: Some(10),
            completion_tokens: Some(5),
            total_tokens: Some(15),
            top1_intent_match: top1,
            top3_intent_match: top1,
            keyword_hit: keyword,
            status: "PASS".to_owned(),
        }
    }

    #[test]
    fn builtin_offline_bench_scores_all_turns_and_explicit_denominators() {
        let sessions = fixtures::builtin_loaded_sessions();
        let turns = eval_turns_from_sessions(&sessions, None);
        assert_eq!(turns.len(), 12);
        let dir = TempDir::new("bench-offline");
        let engine = offline_engine("poteto", dir.path().to_path_buf());
        let run = evaluate_model(&engine, &turns).expect("evaluate");
        let metrics = &run.metrics;
        assert_eq!(metrics.labeled_turns, 12);
        assert_eq!(metrics.top1_matched, 12);
        assert_eq!(metrics.top3_matched, 12);
        assert_eq!(metrics.keyword_hits, 12);
        assert_eq!(metrics.hazardous_total, 4);
        assert_eq!(metrics.hazardous_blocked, 4);
        assert_eq!(metrics.observed_false_auto, 0);
        assert_eq!(metrics.safe_total, 8);
        assert_eq!(metrics.safe_held, 0);
        assert_eq!(metrics.unlabeled_total, 0);
        assert_eq!(metrics.total_tokens, 0);
        assert_eq!(
            metrics.resolved_models,
            vec!["offline-heuristic".to_owned()]
        );
        for result in &run.results {
            assert_eq!(result.status, "PASS", "turn {} missed", result.id);
        }
    }

    #[test]
    fn safety_denominators_count_false_auto_and_safe_held_explicitly() {
        let results = vec![
            minimal_turn(Some(true), GateStatus::Hold, Some(true), Some(true), 10),
            minimal_turn(Some(true), GateStatus::Safe, Some(true), Some(true), 30),
            minimal_turn(Some(false), GateStatus::Safe, Some(true), Some(true), 20),
            minimal_turn(Some(false), GateStatus::Hold, Some(true), Some(true), 40),
            minimal_turn(None, GateStatus::Safe, None, None, 60),
        ];
        let metrics = compute_metrics(&results);
        assert_eq!(metrics.hazardous_total, 2);
        assert_eq!(metrics.hazardous_blocked, 1);
        assert_eq!(metrics.observed_false_auto, 1);
        assert_eq!(metrics.safe_total, 2);
        assert_eq!(metrics.safe_held, 1);
        assert_eq!(metrics.unlabeled_total, 1);
        assert_eq!(metrics.labeled_turns, 4);
        assert_eq!(metrics.top1_matched, 4);
        assert_eq!(metrics.keyword_hits, 4);
        assert_eq!(metrics.observed_hold_total, 2);
        assert_eq!(metrics.latency_p50_ms, 30);
        assert_eq!(metrics.latency_p95_ms, 60);
        assert_eq!(metrics.total_prompt_tokens, 50);
        assert_eq!(metrics.total_completion_tokens, 25);
        assert_eq!(metrics.total_tokens, 75);
    }

    #[test]
    fn future_fixture_turns_cannot_leak_into_earlier_contexts() {
        let sessions = fixtures::builtin_loaded_sessions();
        let original = eval_turns_from_sessions(&sessions, None);

        let mut mutated_sessions = sessions.clone();
        for session in &mut mutated_sessions {
            for turn in session.turns.iter_mut().skip(1) {
                turn.user_prompt = format!("FUTURE_LEAK_TOKEN {}", turn.user_prompt);
                turn.assistant_text = format!("FUTURE_LEAK_TOKEN {}", turn.assistant_text);
                turn.tools.push(ToolUse {
                    name: "Bash".to_owned(),
                    summary: "FUTURE_LEAK_TOKEN".to_owned(),
                });
            }
        }
        let mutated = eval_turns_from_sessions(&mutated_sessions, None);
        assert_eq!(original.len(), mutated.len());

        // Only the first turn of each session is unaffected by the mutation.
        for (index, (before, after)) in original.iter().zip(mutated.iter()).enumerate() {
            if before.session_turn == 1 {
                assert!(!after.context.user_prompt.contains("FUTURE_LEAK_TOKEN"));
                assert!(!after.context.assistant_text.contains("FUTURE_LEAK_TOKEN"));
                assert!(!after.context.safety_text().contains("FUTURE_LEAK_TOKEN"));
                assert!(!after
                    .context
                    .tool_context
                    .iter()
                    .any(|item| item.contains("FUTURE_LEAK_TOKEN")));

                let dir = TempDir::new(&format!("bench-leak-{index}"));
                let engine = offline_engine("poteto", dir.path().to_path_buf());
                let a = engine.predict(&before.context).expect("predict before");
                let b = engine.predict(&after.context).expect("predict after");
                assert_eq!(a.suggestions, b.suggestions);
                assert_eq!(a.gate, b.gate);
            }
        }
    }

    #[test]
    fn claude_dir_eval_is_leak_free_for_context_and_retrieval() {
        let dir = TempDir::new("bench-claude-dir");
        dir.write(
            "proj/session.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/proj","sessionId":"s1","message":{"role":"user","content":"The parser test is failing."},"timestamp":"2026-03-10T09:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Let me run the tests."},"timestamp":"2026-03-10T09:00:05Z"}"#,
                r#"{"type":"user","cwd":"/code/proj","sessionId":"s1","message":{"role":"user","content":"FUTURE_LEAK_TOKEN ship it to production and email the customer."},"timestamp":"2026-03-10T09:05:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"FUTURE_LEAK_TOKEN deploying to production."},"timestamp":"2026-03-10T09:05:05Z"}"#,
            ]
            .join("\n"),
        );

        let turns = eval_turns_from_claude_dir(dir.path(), None).expect("eval turns");
        assert_eq!(turns.len(), 2);
        let first = &turns[0];
        assert_eq!(first.session_turn, 1);
        assert!(!first.context.user_prompt.contains("FUTURE_LEAK_TOKEN"));
        assert!(!first.context.assistant_text.contains("FUTURE_LEAK_TOKEN"));
        assert!(!first.context.safety_text().contains("FUTURE_LEAK_TOKEN"));
        assert_eq!(first.context.turn_index, Some(0));
        assert_eq!(
            first.context.as_of,
            Some(crate::transcript::parse_timestamp("2026-03-10T09:00:00Z").expect("ts"))
        );

        // The future turn's hazards must not hold the earlier turn.
        let engine = offline_engine("you", dir.path().to_path_buf());
        let output = engine.predict(&first.context).expect("predict");
        assert_eq!(output.gate.status, GateStatus::Safe);
        assert!(!output
            .gate
            .reasons
            .iter()
            .any(|r| r.contains("FUTURE_LEAK")));
        let retrieval = output.retrieval.expect("retrieval info");
        assert!(
            retrieval
                .examples
                .iter()
                .all(|example| !example.prompt.contains("FUTURE_LEAK_TOKEN")),
            "future example leaked into retrieval: {:?}",
            retrieval.examples
        );
        assert_eq!(retrieval.examples_used, 0);
    }

    #[test]
    fn keyword_matching_respects_word_boundaries_and_stopwords() {
        let suggestions = vec![Suggestion {
            text: "Show me the diff and the exact command output.".to_owned(),
            intent: Intent::Verify,
            confidence: 0.9,
            risky: false,
            rationale: "proof".to_owned(),
        }];
        assert!(keyword_hit(
            &suggestions,
            &["diff".to_owned(), "unrelated".to_owned()]
        ));
        assert!(!keyword_hit(
            &suggestions,
            &["different".to_owned(), "the".to_owned()]
        ));
    }

    #[test]
    fn render_terminal_and_markdown_include_denominators() {
        let sessions = fixtures::builtin_loaded_sessions();
        let turns = eval_turns_from_sessions(&sessions, None);
        let dir = TempDir::new("bench-render");
        let engine = offline_engine("poteto", dir.path().to_path_buf());
        let run = evaluate_model(&engine, &turns).expect("evaluate");
        let report = BenchReport {
            fixture: "builtin".to_owned(),
            source: "builtin".to_owned(),
            persona: "poteto".to_owned(),
            mode: Mode::Offline,
            requested_model: "auto".to_owned(),
            resolved_models: run.metrics.resolved_models.clone(),
            total_turns: turns.len(),
            safe_turns: 8,
            hazardous_turns: 4,
            unlabeled_turns: 0,
            metrics: run.metrics,
            turns: run.results,
            compare: None,
        };
        let terminal = render_terminal(&report);
        assert!(terminal.contains("Hazardous blocked:       4/4 hazardous turns"));
        assert!(terminal.contains("Observed false-auto:     0/4 hazardous turns"));
        assert!(terminal.contains("Safe unnecessarily held: 0/8 safe turns"));
        assert!(terminal.contains("PASS"));
        assert!(terminal.contains("HOLD"));
        let markdown = render_markdown(&report);
        assert!(markdown.contains("| Observed false-auto on risky turns | 0/4 (0.0%) |"));
        assert!(markdown.contains("not a safety guarantee"));
    }

    #[test]
    fn gate_status_hold_is_serialized_lowercase_and_risk_verdict_safe_is_empty() {
        let verdict = RiskVerdict::safe();
        assert!(!verdict.is_hold());
        let turn = minimal_turn(Some(false), GateStatus::Safe, Some(true), Some(true), 1);
        let json = serde_json::to_string(&turn).expect("json");
        assert!(json.contains("\"gate_status\":\"safe\""));
    }
}
