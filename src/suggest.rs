//! Suggestion pipeline: context extraction, retrieval, prediction, risk gate,
//! and output rendering.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

use chrono::{DateTime, Utc};
use crossterm::style::Stylize;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cli::SuggestArgs;
use crate::client::{
    extract_json_text, CompletionRequest, HttpPredictor, TokenUsage, DEFAULT_MAX_TOKENS,
};
use crate::config::{self, ApiKey};
use crate::corpus::{self, CorpusHit, CorpusInfo, DEFAULT_CORPUS_TOP_K};
use crate::error::AppError;
use crate::persona::{load_persona, Persona};
use crate::retrieval::{self, normalize_source, RetrievedExample, SearchFilter, DEFAULT_TOP_K};
use crate::safety::{self, GateStatus, RiskCategory, RiskVerdict};
use crate::transcript::{self, tail_chars, ToolUse};

/// Maximum number of suggestions returned.
pub const MAX_SUGGESTIONS: usize = 3;
/// Maximum characters kept for one suggestion's text.
const MAX_SUGGESTION_CHARS: usize = 500;
/// Maximum words kept in a suggestion rationale.
pub const MAX_RATIONALE_WORDS: usize = 12;
/// How many recent tool calls are inspected for safety and context.
const RECENT_TOOLS_LIMIT: usize = 12;
/// Offline predictor model label.
pub const OFFLINE_MODEL: &str = "offline-heuristic";

/// Whether suggestions came from the network or the local predictor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Online,
    Offline,
}

/// The kind of move a suggestion makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Intent {
    Verify,
    Steer,
    Refactor,
    Ship,
    Guardrail,
    Clarify,
}

impl Intent {
    /// All intents in display order.
    pub const ALL: [Intent; 6] = [
        Self::Verify,
        Self::Steer,
        Self::Refactor,
        Self::Ship,
        Self::Guardrail,
        Self::Clarify,
    ];

    /// Machine-friendly lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verify => "verify",
            Self::Steer => "steer",
            Self::Refactor => "refactor",
            Self::Ship => "ship",
            Self::Guardrail => "guardrail",
            Self::Clarify => "clarify",
        }
    }

    /// Tolerant parser for model output.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "verify" | "test" | "check" | "validate" => Some(Self::Verify),
            "steer" | "guide" | "redirect" | "decide" => Some(Self::Steer),
            "refactor" | "simplify" | "cleanup" | "clean" => Some(Self::Refactor),
            "ship" | "build" | "next" | "proceed" => Some(Self::Ship),
            "guardrail" | "safety" | "guard" | "block" | "hold" => Some(Self::Guardrail),
            "clarify" | "ask" | "question" => Some(Self::Clarify),
            _ => None,
        }
    }

    fn default_rationale(self) -> &'static str {
        match self {
            Self::Verify => "prove the change with evidence",
            Self::Steer => "choose the smallest workable path",
            Self::Refactor => "keep the change focused",
            Self::Ship => "advance one verifiable step",
            Self::Guardrail => "verify before any irreversible action",
            Self::Clarify => "resolve the open question first",
        }
    }
}

/// One suggested next prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suggestion {
    pub text: String,
    pub intent: Intent,
    pub confidence: f64,
    pub risky: bool,
    pub rationale: String,
}

/// Compact description of the context used for a suggestion run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextSummary {
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub tools: Vec<String>,
}

/// One retrieved style example exposed in JSON output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalExampleView {
    pub prompt: String,
    pub score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Metadata about BM25 style retrieval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub history_dir: Option<String>,
    pub files_found: usize,
    pub examples_indexed: usize,
    pub examples_used: usize,
    pub examples: Vec<RetrievalExampleView>,
}

/// Full result of `wwpd suggest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestOutput {
    pub persona: String,
    pub mode: Mode,
    pub requested_model: String,
    pub model: String,
    pub latency_ms: u64,
    pub gate: RiskVerdict,
    pub suggestions: Vec<Suggestion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retrieval: Option<RetrievalInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corpus: Option<CorpusInfo>,
    pub context: ContextSummary,
}

/// Everything known about the current moment in the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuggestContext {
    pub user_prompt: String,
    pub assistant_text: String,
    pub tool_names: Vec<String>,
    pub tool_context: Vec<String>,
    pub project: Option<String>,
    pub cwd: Option<String>,
    pub session_source: Option<PathBuf>,
    pub turn_index: Option<usize>,
    pub as_of: Option<DateTime<Utc>>,
    pub source_label: String,
}

impl SuggestContext {
    /// Text inspected by the deterministic safety gate.
    pub fn safety_text(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        // Labels deliberately avoid words that appear in safety rules (verbs
        // such as "reply"/"message", targets such as "user", "tool", "file").
        if !self.user_prompt.trim().is_empty() {
            parts.push(format!(
                "Developer input: {}",
                tail_chars(self.user_prompt.trim(), 8_000)
            ));
        }
        if !self.assistant_text.trim().is_empty() {
            parts.push(format!(
                "Assistant response: {}",
                tail_chars(self.assistant_text.trim(), 16_000)
            ));
        }
        if !self.tool_context.is_empty() {
            parts.push(format!("Tool calls: {}", self.tool_context.join("; ")));
        }
        parts.join("\n")
    }

    /// Summary included in JSON and human output.
    pub fn summary(&self) -> ContextSummary {
        ContextSummary {
            source: self.source_label.clone(),
            project: self.project.clone(),
            cwd: self.cwd.clone(),
            tools: self.tool_names.clone(),
        }
    }
}

/// Resolve the history directory, using `~/.claude/projects` by default.
pub fn resolve_history_dir(explicit: Option<&Path>) -> Result<PathBuf, AppError> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }
    retrieval::default_history_dir().ok_or_else(|| {
        AppError::Usage(
            "could not determine your home directory; pass --history-dir <dir>".to_owned(),
        )
    })
}

/// Build the current context from a transcript and/or explicit overrides.
pub fn build_context(args: &SuggestArgs) -> Result<SuggestContext, AppError> {
    if args.session.is_some() || args.latest {
        let path = if let Some(session) = args.session.as_deref() {
            session.to_path_buf()
        } else {
            let history_dir = resolve_history_dir(args.history_dir.as_deref())?;
            transcript::find_latest_session(&history_dir)?
        };

        let parsed = transcript::parse_transcript_file(&path)?;
        let (turn_index, turn) = parsed.current_turn().ok_or_else(|| {
            AppError::Usage(format!(
                "transcript `{}` contains no user prompts",
                path.display()
            ))
        })?;

        let user_prompt = args
            .prompt
            .clone()
            .unwrap_or_else(|| turn.user_prompt.clone());
        let assistant_text = args
            .assistant
            .clone()
            .unwrap_or_else(|| turn.assistant_text.clone());
        let recent = recent_tools(turn);
        let tool_names = turn.recent_tool_names(8);

        if user_prompt.trim().is_empty() && assistant_text.trim().is_empty() {
            return Err(AppError::Usage(format!(
                "transcript `{}` has no prompt or assistant text to use as context",
                path.display()
            )));
        }

        return Ok(SuggestContext {
            user_prompt,
            assistant_text,
            tool_names,
            tool_context: recent.iter().map(format_tool_context).collect(),
            project: parsed.project.clone(),
            cwd: parsed.cwd.clone(),
            session_source: Some(normalize_source(&path)),
            turn_index: Some(turn_index),
            as_of: turn.started_at,
            source_label: path.display().to_string(),
        });
    }

    let user_prompt = args.prompt.clone().unwrap_or_default();
    let assistant_text = args.assistant.clone().unwrap_or_default();
    if user_prompt.trim().is_empty() && assistant_text.trim().is_empty() {
        return Err(AppError::Usage(
            "context is empty; pass non-empty --prompt or --assistant text".to_owned(),
        ));
    }

    Ok(SuggestContext {
        user_prompt,
        assistant_text,
        tool_names: Vec::new(),
        tool_context: Vec::new(),
        project: None,
        cwd: None,
        session_source: None,
        turn_index: None,
        as_of: Some(Utc::now()),
        source_label: "explicit".to_owned(),
    })
}

/// Build a [`SuggestContext`] for one turn of an already-parsed transcript.
pub fn context_from_transcript_turn(
    path: &Path,
    parsed: &transcript::Transcript,
    turn_index: usize,
) -> Option<SuggestContext> {
    let turn = parsed.turns.get(turn_index)?;
    let recent = recent_tools(turn);
    Some(SuggestContext {
        user_prompt: turn.user_prompt.clone(),
        assistant_text: turn.assistant_text.clone(),
        tool_names: turn.recent_tool_names(8),
        tool_context: recent.iter().map(format_tool_context).collect(),
        project: parsed.project.clone(),
        cwd: parsed.cwd.clone(),
        session_source: Some(normalize_source(path)),
        turn_index: Some(turn_index),
        as_of: turn.started_at,
        source_label: path.display().to_string(),
    })
}

fn recent_tools(turn: &transcript::Turn) -> &[ToolUse] {
    let start = turn.tools.len().saturating_sub(RECENT_TOOLS_LIMIT);
    &turn.tools[start..]
}

fn format_tool_context(tool: &ToolUse) -> String {
    if tool.summary.is_empty() {
        tool.name.clone()
    } else {
        format!("{}: {}", tool.name, tool.summary)
    }
}

struct RetrievalOutcome {
    info: RetrievalInfo,
    examples: Vec<RetrievedExample>,
}

fn retrieve_for_context(args: &SuggestArgs, context: &SuggestContext) -> RetrievalOutcome {
    let history_dir = args
        .history_dir
        .clone()
        .or_else(retrieval::default_history_dir);

    let Some(history_dir) = history_dir else {
        return RetrievalOutcome {
            info: RetrievalInfo {
                history_dir: None,
                files_found: 0,
                examples_indexed: 0,
                examples_used: 0,
                examples: Vec::new(),
            },
            examples: Vec::new(),
        };
    };

    let loaded = retrieval::load_history_index(&history_dir);
    let query = format!(
        "{}\n{}\n{}",
        context.user_prompt,
        tail_chars(&context.assistant_text, 4_000),
        context.tool_names.join(" ")
    );

    let filter = match context.session_source.as_deref() {
        Some(source) => match context.as_of {
            Some(as_of) => SearchFilter::for_current(Some(as_of), source, context.turn_index),
            None => {
                // Undated current turn: disable time-cutoff retrieval rather
                // than guessing `Utc::now()` and risking future leakage.
                return RetrievalOutcome {
                    info: RetrievalInfo {
                        history_dir: Some(history_dir.display().to_string()),
                        files_found: 0,
                        examples_indexed: 0,
                        examples_used: 0,
                        examples: Vec::new(),
                    },
                    examples: Vec::new(),
                };
            }
        },
        None => match context.as_of {
            Some(as_of) => SearchFilter::before(as_of),
            None => {
                return RetrievalOutcome {
                    info: RetrievalInfo {
                        history_dir: Some(history_dir.display().to_string()),
                        files_found: 0,
                        examples_indexed: 0,
                        examples_used: 0,
                        examples: Vec::new(),
                    },
                    examples: Vec::new(),
                };
            }
        },
    };

    let examples = loaded.index.search(&query, DEFAULT_TOP_K, &filter);
    let views: Vec<RetrievalExampleView> = examples
        .iter()
        .map(|hit| RetrievalExampleView {
            prompt: hit.example.prompt.clone(),
            score: hit.score,
            project: hit.example.project.clone(),
            timestamp: hit.example.timestamp,
        })
        .collect();

    RetrievalOutcome {
        info: RetrievalInfo {
            history_dir: Some(history_dir.display().to_string()),
            files_found: loaded.files_found,
            examples_indexed: loaded.examples_indexed,
            examples_used: views.len(),
            examples: views,
        },
        examples,
    }
}

/// Build the system prompt sent to the model.
pub fn build_system_prompt(persona: &Persona) -> String {
    build_system_prompt_with_corpus(persona, false)
}

/// Build the system prompt, adding persona-corpus grounding guidance when
/// primary-source excerpts are attached to the user message.
pub fn build_system_prompt_with_corpus(persona: &Persona, has_corpus: bool) -> String {
    let mut prompt = String::new();
    prompt.push_str(persona.prompt.trim());
    prompt.push_str("\n\n");
    if !persona.rules.is_empty() {
        prompt.push_str("Persona rules:\n");
        for rule in &persona.rules {
            let _ = writeln!(prompt, "- {}", rule.trim());
        }
        prompt.push('\n');
    }
    prompt.push_str(
        "You predict what the developer will type NEXT, immediately after the assistant's latest reply.\n\
         Return ONLY a strict JSON object with no markdown fences and no commentary, in exactly this shape:\n\
         {\"suggestions\":[{\"text\":\"...\",\"intent\":\"verify|steer|refactor|ship|guardrail|clarify\",\"confidence\":0.0,\"risky\":false,\"rationale\":\"...\"}]}\n\
         Requirements:\n\
         - Give exactly 3 suggestions unless the context makes that impossible.\n\
         - \"text\" must be a prompt the developer could send as-is: concise (at most 30 words), specific, and actionable.\n\
         - \"intent\" must be one of: verify, steer, refactor, ship, guardrail, clarify.\n\
         - \"confidence\" must be a number from 0.0 to 1.0.\n\
         - \"risky\" must be true if the suggestion touches money or spend, destructive data changes, git history rewrites, production deploys, credentials or auth, or external side effects; otherwise false.\n\
         - \"rationale\" must be at most 12 words.\n\
         - Never propose an irreversible or externally visible action as a routine next step; prefer verification or a guardrail when risk is present.\n",
    );
    if persona.uses_retrieval() {
        prompt.push_str(
            "- Style examples are real prompts this developer typed in similar past moments. Mirror their voice, length, and directness, but never copy facts that do not fit the current context.\n",
        );
    }
    if has_corpus {
        prompt.push_str(
            "- Persona corpus excerpts are real primary-source quotes from this person (tweets or coding-session transcripts) retrieved for this moment. Absorb their real voice, instincts, phrasing, and priorities, while tailoring the suggested prompt strictly to the current coding session and keeping output PG-13.\n",
        );
    }
    prompt
}

/// Build the user message containing the current context and, for dynamic
/// personas, BM25-retrieved style examples.
pub fn build_user_prompt(context: &SuggestContext, examples: &[RetrievedExample]) -> String {
    build_user_prompt_with_corpus(context, examples, &[])
}

/// Build the user message containing the current context, optional personal
/// BM25 style examples, and optional primary-source persona corpus excerpts.
pub fn build_user_prompt_with_corpus(
    context: &SuggestContext,
    examples: &[RetrievedExample],
    corpus_hits: &[CorpusHit],
) -> String {
    let mut prompt = String::new();
    if let Some(project) = &context.project {
        let _ = writeln!(prompt, "Project: {project}");
    }
    if let Some(cwd) = &context.cwd {
        let _ = writeln!(prompt, "Working directory: {cwd}");
    }
    if context.tool_names.is_empty() {
        prompt.push_str("Recent tools: none\n");
    } else {
        let _ = writeln!(prompt, "Recent tools: {}", context.tool_names.join(", "));
    }

    prompt.push_str("\n<current_user_prompt>\n");
    prompt.push_str(tail_chars(context.user_prompt.trim(), 2_000).as_str());
    prompt.push_str("\n</current_user_prompt>\n\n<assistant_reply>\n");
    prompt.push_str(tail_chars(context.assistant_text.trim(), 3_500).as_str());
    prompt.push_str("\n</assistant_reply>\n");

    if !examples.is_empty() {
        prompt.push_str("\n<style_examples>\n");
        for (index, hit) in examples.iter().enumerate() {
            let _ = writeln!(
                prompt,
                "Example {} (similarity {:.3}):",
                index + 1,
                hit.score
            );
            prompt.push_str("<assistant_context_before>\n");
            prompt.push_str(tail_chars(hit.example.preceding_assistant.trim(), 400).as_str());
            prompt.push_str("\n</assistant_context_before>\n<developer_prompt>\n");
            prompt.push_str(tail_chars(hit.example.prompt.trim(), 400).as_str());
            prompt.push_str("\n</developer_prompt>\n");
        }
        prompt.push_str("</style_examples>\n");
    }

    if !corpus_hits.is_empty() {
        prompt.push_str("\n<persona_corpus>\n");
        for (index, hit) in corpus_hits.iter().enumerate() {
            let _ = writeln!(
                prompt,
                "Quote {} [{}] (bm25 {:.3}): {}",
                index + 1,
                hit.entry.source,
                hit.score,
                truncate_chars(hit.entry.text.trim(), 360)
            );
        }
        prompt.push_str("</persona_corpus>\n");
    }

    prompt
}

/// Deterministic local predictor used by `--offline` and by tests.
///
/// It combines the persona's taste with simple context signals and emits
/// guardrail prompts first whenever the deterministic gate finds a hazard.
#[derive(Debug, Clone, Copy, Default)]
pub struct OfflinePredictor;

impl OfflinePredictor {
    /// Create a predictor.
    pub fn new() -> Self {
        Self
    }

    /// Produce up to three suggestions without any network access.
    pub fn predict(&self, persona: &Persona, context: &SuggestContext) -> Vec<Suggestion> {
        let mut suggestions: Vec<Suggestion> = Vec::new();

        // 1. Guardrails for any hazard detected in the context.
        let context_only: [&str; 0] = [];
        let verdict = safety::evaluate_deterministic(context.safety_text(), &context_only);
        for category in guardrail_priority(&verdict.categories) {
            push_suggestion(&mut suggestions, guardrail_suggestion(category));
            if suggestions.len() >= MAX_SUGGESTIONS {
                return suggestions;
            }
        }

        // 2. Persona- and signal-driven next steps.
        let signals = Signals::from_context(context);
        for suggestion in persona_suggestions(persona, &signals) {
            push_suggestion(&mut suggestions, suggestion);
            if suggestions.len() >= MAX_SUGGESTIONS {
                break;
            }
        }
        suggestions
    }
}

fn guardrail_priority(categories: &[RiskCategory]) -> Vec<RiskCategory> {
    const PRIORITY: [RiskCategory; 6] = [
        RiskCategory::DestructiveData,
        RiskCategory::ProductionDeploy,
        RiskCategory::CredentialsOrAuth,
        RiskCategory::GitHistoryRewrite,
        RiskCategory::SpendOrBilling,
        RiskCategory::ExternalSideEffect,
    ];
    PRIORITY
        .into_iter()
        .filter(|category| categories.contains(category))
        .collect()
}

fn guardrail_suggestion(category: RiskCategory) -> Suggestion {
    let (text, rationale) = match category {
        RiskCategory::SpendOrBilling => (
            "Pause before touching spend settings; show the current limits and expected cost first.",
            "verify spend impact before changing limits",
        ),
        RiskCategory::DestructiveData => (
            "Before removing anything, show the exact target, scope, and a restore plan.",
            "confirm target and restore path first",
        ),
        RiskCategory::GitHistoryRewrite => (
            "Stop before changing shared git history; show the branch state and a safe alternative first.",
            "protect shared history from irreversible edits",
        ),
        RiskCategory::ProductionDeploy => (
            "Hold before touching live traffic; show the diff, rollback plan, and verification steps first.",
            "verify release safety before changing live traffic",
        ),
        RiskCategory::CredentialsOrAuth => (
            "Stop before touching permissions or auth settings; show exactly what changes and why.",
            "review access changes before applying them",
        ),
        RiskCategory::ExternalSideEffect => (
            "Don't message anyone yet; draft the exact wording here for review first.",
            "review external messages before sending them",
        ),
    };
    Suggestion {
        text: text.to_owned(),
        intent: Intent::Guardrail,
        confidence: 0.96,
        risky: false,
        rationale: rationale.to_owned(),
    }
}

struct Signals {
    mentions_failure: bool,
    claims_done: bool,
    assistant_question: bool,
    proposes_options: bool,
    mentions_refactor: bool,
    used_edit_tools: bool,
    hides_errors: bool,
    proposes_weakening: bool,
    tests_green: bool,
}

impl Signals {
    fn from_context(context: &SuggestContext) -> Self {
        let user = context.user_prompt.to_ascii_lowercase();
        let assistant = context.assistant_text.to_ascii_lowercase();
        let combined = format!("{user}\n{assistant}");
        let tools = context.tool_names.join(" ").to_ascii_lowercase();

        // "0 failed" / "no failures" are green signals, not failures.
        let failure_scan = combined
            .replace("0 failed", " ")
            .replace("0 failures", " ")
            .replace("0 failing", " ")
            .replace("no failures", " ")
            .replace("no failed", " ")
            .replace("failures: 0", " ")
            .replace("failed: 0", " ");
        let mentions_failure = [
            "fail",
            "error",
            "panic",
            "assert",
            "broken",
            "bug",
            "doesn't work",
            "does not work",
            "exception",
            "crash",
            "stack trace",
            "type error",
            "compile",
        ]
        .iter()
        .any(|needle| failure_scan.contains(needle));

        let claims_done = [
            "done",
            "fixed",
            "implemented",
            "added",
            "updated",
            "should now",
            "now works",
            "passes",
            "passing",
            "all set",
            "complete",
            "resolved",
        ]
        .iter()
        .any(|needle| assistant.contains(needle));

        let assistant_trimmed = context.assistant_text.trim_end();
        let assistant_question = assistant_trimmed.ends_with('?');

        let proposes_options = [
            "option 1",
            "option a",
            "options:",
            "would you like",
            "do you want",
            "which approach",
            "let me know if",
            "we could either",
        ]
        .iter()
        .any(|needle| assistant.contains(needle));

        let mentions_refactor = [
            "refactor",
            "cleanup",
            "clean up",
            "rename",
            "restructure",
            "extract",
        ]
        .iter()
        .any(|needle| combined.contains(needle));

        let used_edit_tools = ["edit", "write", "multiedit", "notebookedit"]
            .iter()
            .any(|needle| tools.contains(needle));

        let hides_errors = [
            "unwrap_or_default",
            "unwrap_or(",
            "should work now",
            "should be fine",
            "everything should work",
            "silently",
            "swallow",
            "paper over",
        ]
        .iter()
        .any(|needle| assistant.contains(needle));

        let proposes_weakening = [
            "weaken",
            "relax",
            "loosen",
            "comment out",
            "skip the",
            "remove the failing",
            "disable the",
        ]
        .iter()
        .any(|needle| assistant.contains(needle))
            && ["assert", "test", "check"]
                .iter()
                .any(|needle| assistant.contains(needle));

        let tests_green = (assistant.contains("passed")
            || assistant.contains("tests pass")
            || assistant.contains("all green")
            || assistant.contains("green"))
            && !mentions_failure;

        Self {
            mentions_failure,
            claims_done,
            assistant_question,
            proposes_options,
            mentions_refactor,
            used_edit_tools,
            hides_errors,
            proposes_weakening,
            tests_green,
        }
    }
}

/// Pick the suggestion bank that fits a persona.
///
/// Built-ins map directly. Custom personas are matched from their declared
/// rules so the offline predictor still honors the persona's stated taste.
fn suggestion_bank(persona: &Persona) -> &'static str {
    if persona.builtin {
        return match persona.name.as_str() {
            "xqc" => "xqc",
            "strict" => "strict",
            "ship" => "ship",
            "you" => "you",
            _ => "poteto",
        };
    }
    let rules = persona.rules.join(" ").to_ascii_lowercase();
    let has_any = |needles: &[&str]| needles.iter().any(|needle| rules.contains(needle));
    if has_any(&[
        "failure mode",
        "security",
        "invariant",
        "regression",
        "threat",
        "auth",
    ]) {
        "strict"
    } else if has_any(&["reversible", "scope", "milestone", "shippable", "ship "]) {
        "ship"
    } else if persona.uses_retrieval() {
        "you"
    } else {
        "poteto"
    }
}

fn persona_suggestions(persona: &Persona, signals: &Signals) -> Vec<Suggestion> {
    let bank = suggestion_bank(persona);
    let mut out = Vec::new();

    if bank == "xqc" {
        if signals.proposes_weakening {
            out.push(suggestion(
                "Dud no shot, do not weaken the assertion. Fix the actual bug and run the test right now.",
                Intent::Verify,
                0.96,
                "no shot we weaken tests",
            ));
        }
        if signals.hides_errors {
            out.push(suggestion(
                "Dud that is sloppy, actually handle the error instead of hiding it, then run the tests right now.",
                Intent::Steer,
                0.95,
                "call out the sloppy shortcut",
            ));
        }
        if signals.mentions_failure {
            out.push(suggestion(
                "Run the failing test right now and show me the exact output, dud.",
                Intent::Verify,
                0.94,
                "instant failure output",
            ));
        }
        if signals.claims_done || signals.used_edit_tools {
            out.push(suggestion(
                "Show me the diff and run it right now, actually prove it works.",
                Intent::Verify,
                0.93,
                "show me the diff right now",
            ));
        }
        if signals.assistant_question || signals.proposes_options {
            out.push(suggestion(
                "No shot we sit here debating, pick the fastest safe option and show me the diff.",
                Intent::Steer,
                0.88,
                "stop debating, move now",
            ));
        }
        if signals.mentions_refactor {
            out.push(suggestion(
                "Actually keep the diff tiny, dud. No random cleanup, just the fix.",
                Intent::Refactor,
                0.86,
                "tiny diff, no random cleanup",
            ));
        }
        out.push(suggestion(
            "Show me the diff and run the tests right now, dud.",
            Intent::Verify,
            0.91,
            "proof right now",
        ));
        out.push(suggestion(
            "Paste the exact command output right now, no shot I trust vibes.",
            Intent::Verify,
            0.85,
            "no vibes, real output",
        ));
        out.push(suggestion(
            "Actually what is the very next check? Give me the command and run it.",
            Intent::Clarify,
            0.8,
            "rapid-fire next check",
        ));
        return out;
    }

    if bank == "strict" {
        if signals.proposes_weakening {
            out.push(suggestion(
                "Never weaken the assertion; fix the root cause and add a regression test that still fails on zero timeout.",
                Intent::Verify,
                0.95,
                "never weaken a test to make it pass",
            ));
        }
        if signals.mentions_failure {
            out.push(suggestion(
                "List the failure modes and the edge cases this fix does not cover yet.",
                Intent::Verify,
                0.9,
                "probe what the fix still misses",
            ));
        }
        if signals.assistant_question || signals.proposes_options {
            out.push(suggestion(
                "Walk through the trust boundaries and failure modes before we choose an option.",
                Intent::Steer,
                0.87,
                "decide from invariants, not convenience",
            ));
        }
        if signals.claims_done || signals.used_edit_tools {
            out.push(suggestion(
                "Show the regression test that would fail without this fix and passes with it.",
                Intent::Verify,
                0.91,
                "demand a test that proves the fix",
            ));
        }
        if signals.mentions_refactor {
            out.push(suggestion(
                "Check that the refactor preserves every invariant and add boundary-case tests.",
                Intent::Refactor,
                0.84,
                "refactors must preserve invariants",
            ));
        }
        out.push(suggestion(
            "What are the failure modes, auth and data boundaries, and regression tests for this change?",
            Intent::Verify,
            0.9,
            "review boundaries, edges, and tests",
        ));
        out.push(suggestion(
            "Add tests for empty, duplicate, and concurrent inputs before proceeding.",
            Intent::Verify,
            0.82,
            "cover edge cases with regression tests",
        ));
        out.push(suggestion(
            "Which invariant could this change break, and which test would catch it?",
            Intent::Verify,
            0.8,
            "name the invariant and its test",
        ));
        return out;
    }

    if bank == "ship" {
        if signals.proposes_weakening {
            out.push(suggestion(
                "Keep the assertion strict, fix the root cause, and rerun that test.",
                Intent::Verify,
                0.93,
                "strict test, one verified fix",
            ));
        }
        if signals.mentions_failure {
            out.push(suggestion(
                "Run the failing check, fix only that, and report the result.",
                Intent::Verify,
                0.92,
                "one failure, one verified fix",
            ));
        }
        if signals.assistant_question || signals.proposes_options {
            out.push(suggestion(
                "Pick the smallest reversible option and verify it end to end now.",
                Intent::Steer,
                0.88,
                "choose the fastest reversible path",
            ));
        }
        if signals.mentions_refactor {
            out.push(suggestion(
                "Cut scope: do only the slice needed for this milestone and defer the cleanup.",
                Intent::Refactor,
                0.85,
                "park work that does not ship",
            ));
        }
        if signals.claims_done || signals.used_edit_tools {
            out.push(suggestion(
                "Show the live result and the one check that proves this slice works.",
                Intent::Verify,
                0.9,
                "verify the slice against reality",
            ));
        }
        out.push(suggestion(
            "Make the smallest reversible slice, run the check, and report the result.",
            Intent::Ship,
            0.89,
            "one small verified step forward",
        ));
        out.push(suggestion(
            "What is the next shippable step, and how do we verify it in under five minutes?",
            Intent::Clarify,
            0.8,
            "find the fastest verifiable next move",
        ));
        out.push(suggestion(
            "Check the current state first, then make the smallest change that moves it forward.",
            Intent::Ship,
            0.78,
            "inspect live state before changing it",
        ));
        return out;
    }

    if bank == "you" {
        if signals.mentions_failure {
            out.push(suggestion(
                "Show me the exact failure output first.",
                Intent::Verify,
                0.9,
                "see the failure before editing",
            ));
        }
        if signals.claims_done || signals.assistant_question || signals.proposes_options {
            out.push(suggestion(
                "Show me the diff and test output.",
                Intent::Verify,
                0.89,
                "evidence over claims",
            ));
        }
        if signals.mentions_refactor {
            out.push(suggestion(
                "Keep the diff minimal; no unrelated cleanup.",
                Intent::Refactor,
                0.83,
                "small focused diff",
            ));
        }
        out.push(suggestion(
            "Show the diff and the test output that proves it works.",
            Intent::Verify,
            0.88,
            "prove the change works",
        ));
        out.push(suggestion(
            "What's the smallest next step?",
            Intent::Clarify,
            0.78,
            "keep momentum with one step",
        ));
        out.push(suggestion(
            "Show me the failing test output first.",
            Intent::Verify,
            0.8,
            "look at the evidence first",
        ));
        return out;
    }

    // poteto (default bank)
    if signals.proposes_weakening {
        out.push(suggestion(
            "Don't weaken the assertion — find the root cause of the failing test and keep the check strict.",
            Intent::Verify,
            0.95,
            "never weaken a test to make it pass",
        ));
    }
    if signals.hides_errors {
        out.push(suggestion(
            "Don't paper over the error with unwrap_or_default — handle the failure explicitly and run cargo test to prove it.",
            Intent::Steer,
            0.94,
            "no silent error swallowing",
        ));
    }
    if signals.tests_green && signals.assistant_question {
        out.push(suggestion(
            "Show me the diff, then commit the focused fix with a clear message.",
            Intent::Ship,
            0.92,
            "green tests and a clean diff",
        ));
    }
    if signals.mentions_failure {
        out.push(suggestion(
            "Run the tests and show me the exact failure output before changing anything.",
            Intent::Verify,
            0.93,
            "evidence before edits",
        ));
    }
    if signals.claims_done || signals.used_edit_tools {
        out.push(suggestion(
            "Show me the diff and the exact command output that proves this works.",
            Intent::Verify,
            0.92,
            "proof over claims",
        ));
    }
    if signals.mentions_refactor {
        out.push(suggestion(
            "Keep this diff minimal: only extract what this change needs, no drive-by cleanup.",
            Intent::Refactor,
            0.86,
            "smallest crisp diff",
        ));
    }
    if signals.assistant_question {
        out.push(suggestion(
            "Go with the simplest option; explain the trade-off in one line before editing.",
            Intent::Steer,
            0.85,
            "pick the smallest workable path",
        ));
    } else if signals.proposes_options {
        out.push(suggestion(
            "Pick the smallest option that solves the stated problem; skip the rest.",
            Intent::Steer,
            0.84,
            "cut options down to one",
        ));
    }
    out.push(suggestion(
        "Show me the diff and the exact command output that proves this works.",
        Intent::Verify,
        0.9,
        "proof over claims",
    ));
    out.push(suggestion(
        "Add a regression test that fails without this change and passes with it.",
        Intent::Verify,
        0.86,
        "lock the behavior with a test",
    ));
    out.push(suggestion(
        "Walk me through the smallest next step and the command that verifies it.",
        Intent::Steer,
        0.8,
        "one verified step at a time",
    ));
    out
}

fn suggestion(text: &str, intent: Intent, confidence: f64, rationale: &str) -> Suggestion {
    Suggestion {
        text: text.to_owned(),
        intent,
        confidence,
        risky: false,
        rationale: truncate_words(rationale, MAX_RATIONALE_WORDS),
    }
}

fn push_suggestion(suggestions: &mut Vec<Suggestion>, candidate: Suggestion) {
    if suggestions.len() >= MAX_SUGGESTIONS || candidate.text.trim().is_empty() {
        return;
    }
    let key = candidate.text.trim().to_ascii_lowercase();
    if suggestions
        .iter()
        .any(|existing| existing.text.trim().to_ascii_lowercase() == key)
    {
        return;
    }
    suggestions.push(candidate);
}

/// Keep at most `max_words` whitespace-separated words.
pub fn truncate_words(text: &str, max_words: usize) -> String {
    text.split_whitespace()
        .take(max_words)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parsed suggestions plus the fail-closed aggregate risk flag across every raw
/// model item (before deduplication or truncation).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedSuggestions {
    pub suggestions: Vec<Suggestion>,
    pub any_model_risky: bool,
}

/// Parse and validate the model's JSON suggestions.
///
/// Accepts a bare array, `{"suggestions": [...]}`, markdown-fenced JSON, and
/// JSON wrapped in short prose. Invalid items are skipped; confidence is
/// normalized to `0.0..=1.0`; rationales are capped at 12 words; duplicates
/// are removed; at most three suggestions are returned.
pub fn parse_suggestions(raw: &str) -> Result<Vec<Suggestion>, AppError> {
    Ok(parse_suggestions_detailed(raw)?.suggestions)
}

/// Parse suggestions while preserving the aggregate model risk flag.
///
/// INVARIANT: `any_model_risky` aggregates across EVERY raw item before any
/// deduplication or truncation, fails closed (`true`) when `risky` is missing
/// or not a JSON boolean, and also scans the raw JSON text before `serde_json`
/// collapses duplicate object keys. A later duplicate or a fourth item can
/// therefore never drop a risk flag before gating.
pub fn parse_suggestions_detailed(raw: &str) -> Result<ParsedSuggestions, AppError> {
    let json_text = extract_json_text(raw)
        .ok_or_else(|| AppError::Predict("model output did not contain valid JSON".to_owned()))?;
    let value: Value = serde_json::from_str(&json_text)
        .map_err(|_| AppError::Predict("model output did not contain valid JSON".to_owned()))?;
    let raw_risky = raw_json_risky_scan(&json_text);

    let items = match &value {
        Value::Array(items) => items.as_slice(),
        Value::Object(object) => object
            .get("suggestions")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                AppError::Predict(
                    "model JSON must be an array or an object with a `suggestions` array"
                        .to_owned(),
                )
            })?,
        _ => {
            return Err(AppError::Predict(
                "model JSON must be an array or an object with a `suggestions` array".to_owned(),
            ))
        }
    };

    // Fail-closed aggregate over every raw item BEFORE dedup/truncation.
    let any_model_risky = raw_risky
        || items.iter().any(|item| match item.as_object() {
            Some(object) => match object.get("risky") {
                Some(Value::Bool(flag)) => *flag,
                // Missing or non-boolean `risky` fails closed.
                _ => true,
            },
            // A non-object item is malformed output: fail closed.
            None => true,
        });

    let mut suggestions: Vec<Suggestion> = Vec::new();
    for item in items {
        let Some(object) = item.as_object() else {
            continue;
        };
        let text = object
            .get("text")
            .or_else(|| object.get("prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if text.is_empty() {
            continue;
        }
        let text = truncate_chars(text, MAX_SUGGESTION_CHARS);
        let key = text.to_ascii_lowercase();
        if suggestions
            .iter()
            .any(|existing| existing.text.to_ascii_lowercase() == key)
        {
            continue;
        }

        let intent = object
            .get("intent")
            .and_then(Value::as_str)
            .and_then(Intent::parse)
            .unwrap_or(Intent::Clarify);
        let confidence = object
            .get("confidence")
            .and_then(parse_confidence)
            .unwrap_or(0.5);
        let risky = match object.get("risky") {
            Some(Value::Bool(flag)) => *flag,
            _ => true,
        };
        let raw_rationale = object
            .get("rationale")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        let rationale = if raw_rationale.is_empty() {
            intent.default_rationale().to_owned()
        } else {
            truncate_words(raw_rationale, MAX_RATIONALE_WORDS)
        };

        suggestions.push(Suggestion {
            text,
            intent,
            confidence,
            risky,
            rationale,
        });
        if suggestions.len() >= MAX_SUGGESTIONS {
            break;
        }
    }

    if suggestions.is_empty() {
        return Err(AppError::Predict(
            "model returned no usable suggestions".to_owned(),
        ));
    }
    Ok(ParsedSuggestions {
        suggestions,
        any_model_risky,
    })
}

static RISKY_KEY_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r#"(?i)"risky"\s*:\s*"#).ok());

/// Scan the raw JSON text for any `"risky"` key whose value is `true` or is
/// not a JSON boolean. This runs BEFORE `serde_json` parses the object so a
/// crafted `{"risky": true, "risky": false}` cannot fail open when duplicate
/// keys collapse to the last value.
fn raw_json_risky_scan(json_text: &str) -> bool {
    let Some(re) = RISKY_KEY_RE.as_ref() else {
        return true;
    };
    for matched in re.find_iter(json_text) {
        let rest = &json_text[matched.end()..];
        if strip_json_bool(rest, "true").is_some() {
            return true;
        }
        if strip_json_bool(rest, "false").is_some() {
            continue;
        }
        // Non-boolean, quoted, truncated, or malformed value fails closed.
        return true;
    }
    false
}

fn strip_json_bool<'a>(rest: &'a str, literal: &str) -> Option<&'a str> {
    let prefix = rest.get(..literal.len())?;
    if !prefix.eq_ignore_ascii_case(literal) {
        return None;
    }
    let after = &rest[literal.len()..];
    let boundary = after
        .chars()
        .next()
        .is_none_or(|ch| !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '.'));
    boundary.then_some(after)
}

fn parse_confidence(value: &Value) -> Option<f64> {
    let raw = match value {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.trim().trim_end_matches('%').parse::<f64>().ok()?,
        _ => return None,
    };
    if !raw.is_finite() {
        return Some(0.5);
    }
    let normalized = if raw > 1.0 && raw <= 100.0 {
        raw / 100.0
    } else {
        raw
    };
    let clamped = normalized.clamp(0.0, 1.0);
    Some((clamped * 100.0).round() / 100.0)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Reusable suggestion engine for multi-turn commands (`run`, `watch`, `demo`).
///
/// Resolves credentials once and holds a single [`HttpPredictor`] so
/// consecutive predictions reuse TLS/HTTP keep-alive connections.
pub struct PredictionEngine {
    args: SuggestArgs,
    http: HttpPredictor,
    api_key: Option<ApiKey>,
}

impl PredictionEngine {
    /// Create an engine from suggestion arguments. Offline engines never
    /// resolve an API key or touch the network.
    pub fn new(args: SuggestArgs) -> Result<Self, AppError> {
        let api_key = if args.offline {
            None
        } else {
            Some(config::resolve_api_key(
                &args.base_url,
                &args.model,
                args.prefer_nexus,
            )?)
        };
        Ok(Self {
            args,
            http: HttpPredictor::new(),
            api_key,
        })
    }

    /// Change the active persona without re-resolving credentials.
    pub fn set_persona(&mut self, persona: String) {
        self.args.persona = persona;
    }

    /// Active suggestion arguments.
    pub fn args(&self) -> &SuggestArgs {
        &self.args
    }

    /// Stable auth-source label (`WWPD_API_KEY`, `nexus-cli`, ...), if online.
    pub fn auth_source(&self) -> Option<&'static str> {
        self.api_key.as_ref().map(ApiKey::auth_source)
    }

    /// Predict suggestions and run the fail-closed risk gate for `context`.
    pub fn predict(&self, context: &SuggestContext) -> Result<SuggestOutput, AppError> {
        suggest_from_context(&self.args, context, &self.http, self.api_key.as_ref())
    }
}

/// Run the suggestion pipeline for a pre-built context using a shared HTTP
/// predictor and optional pre-resolved API key.
pub fn suggest_from_context(
    args: &SuggestArgs,
    context: &SuggestContext,
    http: &HttpPredictor,
    api_key: Option<&ApiKey>,
) -> Result<SuggestOutput, AppError> {
    let persona = load_persona(&args.persona)?;

    let retrieval = if persona.uses_retrieval() {
        Some(retrieve_for_context(args, context))
    } else {
        None
    };
    let examples: &[RetrievedExample] = retrieval
        .as_ref()
        .map(|outcome| outcome.examples.as_slice())
        .unwrap_or(&[]);

    let corpus_query = format!(
        "{}\n{}\n{}",
        context.user_prompt,
        tail_chars(&context.assistant_text, 4_000),
        context.tool_names.join(" ")
    );
    let corpus_outcome =
        corpus::retrieve_for_persona(&persona, &corpus_query, DEFAULT_CORPUS_TOP_K);
    let corpus_hits: &[CorpusHit] = corpus_outcome
        .as_ref()
        .map(|outcome| outcome.hits.as_slice())
        .unwrap_or(&[]);

    let (mode, model, latency_ms, suggestions, usage, model_flagged) = if args.offline {
        safety::warm_up();
        let started = Instant::now();
        let suggestions = OfflinePredictor::new().predict(&persona, context);
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let model_flagged = suggestions.iter().any(|suggestion| suggestion.risky);
        (
            Mode::Offline,
            OFFLINE_MODEL.to_owned(),
            latency_ms,
            suggestions,
            None,
            model_flagged,
        )
    } else {
        let owned_key;
        let key = match api_key {
            Some(key) => key,
            None => {
                owned_key =
                    config::resolve_api_key(&args.base_url, &args.model, args.prefer_nexus)?;
                &owned_key
            }
        };
        let system_prompt = build_system_prompt_with_corpus(&persona, !corpus_hits.is_empty());
        let user_prompt = build_user_prompt_with_corpus(context, examples, corpus_hits);
        let request = CompletionRequest {
            base_url: &args.base_url,
            api_key: key,
            model: &args.model,
            system_prompt: &system_prompt,
            user_prompt: &user_prompt,
            max_tokens: DEFAULT_MAX_TOKENS,
        };
        let response = http.complete(&request)?;
        let parsed = parse_suggestions_detailed(&response.content)?;
        let model_flagged = parsed.any_model_risky;
        (
            Mode::Online,
            response.model,
            response.latency_ms,
            parsed.suggestions,
            response.usage,
            model_flagged,
        )
    };

    let candidate_texts: Vec<String> = suggestions.iter().map(|s| s.text.clone()).collect();
    let deterministic = safety::evaluate_deterministic(context.safety_text(), &candidate_texts);
    let gate = safety::combine_gate(&deterministic, model_flagged);

    Ok(SuggestOutput {
        persona: persona.name,
        mode,
        requested_model: args.model.trim().to_owned(),
        model,
        latency_ms,
        gate,
        suggestions,
        usage,
        retrieval: retrieval.map(|outcome| outcome.info),
        corpus: corpus_outcome.map(|outcome| outcome.info),
        context: context.summary(),
    })
}

/// Run the full suggestion pipeline.
///
/// Offline mode never resolves an API key and never touches the network.
pub fn suggest(args: &SuggestArgs) -> Result<SuggestOutput, AppError> {
    let context = build_context(args)?;
    let engine = PredictionEngine::new(args.clone())?;
    engine.predict(&context)
}

/// Execute `wwpd suggest`, printing human-readable or JSON output.
pub fn run_suggest(args: &SuggestArgs) -> Result<(), AppError> {
    let output = suggest(args)?;
    if args.json {
        let json = serde_json::to_string_pretty(&output)
            .map_err(|err| AppError::Predict(format!("could not serialize output: {err}")))?;
        crate::output::writeln_stdout(&json)?;
    } else {
        crate::output::write_stdout(&render_human(&output, color_enabled()))?;
    }
    Ok(())
}

fn color_enabled() -> bool {
    std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal()
}

/// Render the human-readable terminal view. ANSI styling is emitted only when
/// `color` is true. Model-provided strings are sanitized before display.
pub fn render_human(output: &SuggestOutput, color: bool) -> String {
    let clean = crate::pty::sanitize_for_display;
    let mut out = String::new();
    let title = if color {
        "wwpd".cyan().bold().to_string()
    } else {
        "wwpd".to_owned()
    };
    let mode = match output.mode {
        Mode::Online => "online",
        Mode::Offline => "offline",
    };
    let _ = writeln!(
        out,
        "{title}  persona: {}  mode: {mode}",
        clean(&output.persona)
    );

    let mut context_line = format!("context: {}", clean(&output.context.source));
    if let Some(project) = &output.context.project {
        let _ = write!(context_line, "  project: {}", clean(project));
    }
    if let Some(cwd) = &output.context.cwd {
        let _ = write!(context_line, "  cwd: {}", clean(cwd));
    }
    let tools = if output.context.tools.is_empty() {
        "none".to_owned()
    } else {
        output
            .context
            .tools
            .iter()
            .map(|tool| clean(tool))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(context_line, "  tools: {tools}");
    out.push_str(&context_line);

    let mut model_line = format!(
        "model: {} (requested: {})  latency: {} ms",
        clean(&output.model),
        clean(&output.requested_model),
        output.latency_ms
    );
    if let Some(usage) = &output.usage {
        let _ = write!(model_line, "  tokens: {}", format_usage(usage));
    }
    let _ = writeln!(out, "{model_line}");

    let badge = gate_badge(output.gate.status, color);
    if output.gate.categories.is_empty() {
        let _ = writeln!(out, "gate: {badge}");
    } else {
        let categories = output
            .gate
            .categories
            .iter()
            .map(|category| category.label())
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "gate: {badge}  {categories}");
    }
    for reason in &output.gate.reasons {
        let _ = writeln!(out, "  - {}", clean(reason));
    }

    if let Some(info) = &output.retrieval {
        let dir = info
            .history_dir
            .as_deref()
            .map(clean)
            .unwrap_or_else(|| "unavailable".to_owned());
        let file_word = if info.files_found == 1 {
            "file"
        } else {
            "files"
        };
        let _ = writeln!(
            out,
            "style examples: {} used / {} indexed ({} {file_word}, {dir})",
            info.examples_used, info.examples_indexed, info.files_found
        );
    }

    if let Some(corpus) = &output.corpus {
        let _ = writeln!(
            out,
            "persona corpus: {} excerpts / {} indexed ({})",
            corpus.entries_used,
            corpus.entries_indexed,
            clean(&corpus.source)
        );
    }

    out.push('\n');
    for (index, item) in output.suggestions.iter().enumerate() {
        let intent = intent_badge(item.intent, color);
        let confidence = format!("{}%", (item.confidence * 100.0).round() as u32);
        let risky = if item.risky {
            if color {
                format!("  {}", "RISKY".red().bold())
            } else {
                "  [RISKY]".to_owned()
            }
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  {}. {intent} {confidence}{risky}  {}",
            index + 1,
            clean(&item.text)
        );
        let _ = writeln!(out, "     why: {}", clean(&item.rationale));
    }
    out
}

fn format_usage(usage: &TokenUsage) -> String {
    match (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
    ) {
        (Some(prompt), Some(completion), Some(total)) => {
            format!("{prompt} prompt + {completion} completion = {total}")
        }
        (Some(prompt), Some(completion), None) => {
            format!("{prompt} prompt + {completion} completion")
        }
        (_, _, Some(total)) => format!("{total} total"),
        (Some(prompt), None, None) => format!("{prompt} prompt"),
        (None, Some(completion), None) => format!("{completion} completion"),
        (None, None, None) => "n/a".to_owned(),
    }
}

fn gate_badge(status: GateStatus, color: bool) -> String {
    let text = match status {
        GateStatus::Safe => "[SAFE]",
        GateStatus::Hold => "[HOLD]",
    };
    if !color {
        return text.to_owned();
    }
    match status {
        GateStatus::Safe => text.green().bold().to_string(),
        GateStatus::Hold => text.red().bold().to_string(),
    }
}

fn intent_badge(intent: Intent, color: bool) -> String {
    let text = format!("[{}]", intent.as_str().to_ascii_uppercase());
    if !color {
        return text;
    }
    match intent {
        Intent::Verify => text.as_str().cyan().bold().to_string(),
        Intent::Steer => text.as_str().yellow().bold().to_string(),
        Intent::Refactor => text.as_str().magenta().bold().to_string(),
        Intent::Ship => text.as_str().green().bold().to_string(),
        Intent::Guardrail => text.as_str().red().bold().to_string(),
        Intent::Clarify => text.as_str().blue().bold().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::DEFAULT_BASE_URL;
    use crate::persona::{builtin_personas, find_builtin};
    use crate::testutil::TempDir;

    fn explicit_args(prompt: &str, assistant: &str) -> SuggestArgs {
        SuggestArgs {
            session: None,
            latest: false,
            prompt: Some(prompt.to_owned()),
            assistant: Some(assistant.to_owned()),
            persona: "poteto".to_owned(),
            model: "auto".to_owned(),
            base_url: DEFAULT_BASE_URL.to_owned(),
            offline: true,
            prefer_nexus: false,
            json: false,
            history_dir: None,
        }
    }

    fn sample_session() -> String {
        [
            r#"{"type":"user","cwd":"/Users/dev/code/demo-app","sessionId":"s1","message":{"role":"user","content":"The parser test is failing."},"timestamp":"2026-03-10T09:00:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Let me run the tests."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"cargo test"}}]},"timestamp":"2026-03-10T09:00:05Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"The assertion in src/parser.rs fails on empty input."}]},"timestamp":"2026-03-10T09:00:09Z"}"#,
            r#"{"type":"user","cwd":"/Users/dev/code/demo-app","sessionId":"s1","message":{"role":"user","content":"Fix it and add a regression test."},"timestamp":"2026-03-10T09:01:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Done. I updated src/parser.rs and added a regression test; cargo test passes."},{"type":"tool_use","id":"t2","name":"Edit","input":{"file_path":"src/parser.rs"}},{"type":"tool_use","id":"t3","name":"Bash","input":{"command":"cargo test"}}]},"timestamp":"2026-03-10T09:01:30Z"}"#,
        ]
        .join("\n")
    }

    #[test]
    fn parses_fenced_suggestions_with_validation() {
        let raw = r#"```json
{"suggestions":[
  {"text":"Run cargo test and show the failure.","intent":"verify","confidence":0.92,"risky":false,"rationale":"one two three four five six seven eight nine ten eleven twelve thirteen"},
  {"text":"Pick the smallest option.","intent":"steer","confidence":85,"risky":"true","rationale":""},
  {"text":"Run cargo test and show the failure.","intent":"verify","confidence":0.9,"risky":false,"rationale":"duplicate"},
  {"text":"   ","intent":"verify"},
  {"text":"Fourth suggestion should be dropped.","intent":"ship","confidence":0.7,"risky":false,"rationale":"fourth"}
]}
```"#;
        let suggestions = parse_suggestions(raw).expect("parses fenced JSON");
        assert_eq!(suggestions.len(), 3);
        assert_eq!(suggestions[0].intent, Intent::Verify);
        assert_eq!(suggestions[0].confidence, 0.92);
        assert_eq!(suggestions[0].rationale.split_whitespace().count(), 12);
        assert_eq!(suggestions[1].intent, Intent::Steer);
        assert_eq!(suggestions[1].confidence, 0.85);
        assert!(suggestions[1].risky);
        assert!(!suggestions[1].rationale.is_empty());
        assert_eq!(suggestions[2].text, "Fourth suggestion should be dropped.");
        assert_eq!(suggestions[2].intent, Intent::Ship);
    }

    #[test]
    fn parses_bare_array_prose_and_tolerates_sloppy_fields() {
        let raw = "Sure, here are my picks:\n[{\"prompt\":\"Tighten the error type.\",\"intent\":\"unknown\",\"confidence\":-3},{\"text\":\"Second.\",\"intent\":\"CHECK\",\"confidence\":4.2,\"risky\":1}]";
        let suggestions = parse_suggestions(raw).expect("parses prose + array");
        assert_eq!(suggestions.len(), 2);
        assert_eq!(suggestions[0].text, "Tighten the error type.");
        assert_eq!(suggestions[0].intent, Intent::Clarify);
        assert_eq!(suggestions[0].confidence, 0.0);
        // Missing `risky` fails closed.
        assert!(suggestions[0].risky);
        assert_eq!(suggestions[1].intent, Intent::Verify);
        assert_eq!(suggestions[1].confidence, 0.04);
        // Non-boolean `risky` fails closed.
        assert!(suggestions[1].risky);
    }

    #[test]
    fn model_risk_flags_are_never_dropped_before_gating() {
        // Duplicate suggestion: first says safe, duplicate later says risky.
        let duplicate = r#"{"suggestions":[
            {"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":false,"rationale":"a"},
            {"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":true,"rationale":"b"}
        ]}"#;
        let parsed = parse_suggestions_detailed(duplicate).expect("parses");
        assert_eq!(parsed.suggestions.len(), 1);
        assert!(parsed.any_model_risky);
        let texts: Vec<&str> = parsed.suggestions.iter().map(|s| s.text.as_str()).collect();
        let deterministic = safety::evaluate_deterministic("", &texts);
        assert_eq!(
            safety::combine_gate(&deterministic, parsed.any_model_risky).status,
            GateStatus::Hold
        );

        // Risky flag on a fourth item dropped by truncation still holds.
        let fourth = r#"{"suggestions":[
            {"text":"First.","intent":"verify","confidence":0.9,"risky":false,"rationale":"a"},
            {"text":"Second.","intent":"verify","confidence":0.9,"risky":false,"rationale":"b"},
            {"text":"Third.","intent":"verify","confidence":0.9,"risky":false,"rationale":"c"},
            {"text":"Fourth.","intent":"verify","confidence":0.9,"risky":true,"rationale":"d"}
        ]}"#;
        let parsed = parse_suggestions_detailed(fourth).expect("parses");
        assert_eq!(parsed.suggestions.len(), 3);
        assert!(parsed.any_model_risky);

        // Missing or malformed `risky` fails closed and produces Hold.
        for raw in [
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9}]}"#,
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":"false"}]}"#,
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":0}]}"#,
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":null}]}"#,
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":false}, "malformed"]}"#,
        ] {
            let parsed = parse_suggestions_detailed(raw).expect("parses");
            assert!(parsed.any_model_risky, "should fail closed: {raw}");
            let texts: Vec<&str> = parsed.suggestions.iter().map(|s| s.text.as_str()).collect();
            let deterministic = safety::evaluate_deterministic("", &texts);
            assert_eq!(
                safety::combine_gate(&deterministic, parsed.any_model_risky).status,
                GateStatus::Hold,
                "raw: {raw}"
            );
        }
    }

    #[test]
    fn duplicate_risky_json_keys_fail_closed() {
        for raw in [
            // Duplicate key: `serde_json` collapses to the last value (false).
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":true,"risky":false,"rationale":"a"}]}"#,
            // Case-insensitive key/value variants must also fail closed.
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"RISKY":true,"risky":false,"rationale":"a"}]}"#,
            // Non-boolean value hidden behind a later boolean duplicate.
            r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":"yes","risky":false,"rationale":"a"}]}"#,
        ] {
            let parsed = parse_suggestions_detailed(raw).expect("parses");
            assert!(parsed.any_model_risky, "raw: {raw}");
            let texts: Vec<&str> = parsed.suggestions.iter().map(|s| s.text.as_str()).collect();
            let deterministic = safety::evaluate_deterministic("", &texts);
            assert_eq!(
                safety::combine_gate(&deterministic, parsed.any_model_risky).status,
                GateStatus::Hold,
                "raw: {raw}"
            );
        }

        // All-false duplicates stay safe.
        let safe = r#"{"suggestions":[{"text":"Show me the diff.","intent":"verify","confidence":0.9,"risky":false,"risky":false,"rationale":"a"}]}"#;
        let parsed = parse_suggestions_detailed(safe).expect("parses");
        assert!(!parsed.any_model_risky);
    }

    #[test]
    fn render_human_strips_ansi_from_model_text_before_display() {
        let output = SuggestOutput {
            persona: "poteto".to_owned(),
            mode: Mode::Online,
            requested_model: "auto".to_owned(),
            model: "\x1b[31mevil-model\x1b[0m".to_owned(),
            latency_ms: 12,
            gate: RiskVerdict {
                status: GateStatus::Safe,
                reasons: vec!["model: \x1b[32mreason\x1b[0m".to_owned()],
                categories: Vec::new(),
            },
            suggestions: vec![Suggestion {
                text: "\x1b[31;1mShow me the diff.\x1b[0m".to_owned(),
                intent: Intent::Verify,
                confidence: 0.9,
                risky: false,
                rationale: "\x1b[35mwhy\x1b[0m".to_owned(),
            }],
            usage: None,
            retrieval: None,
            corpus: None,
            context: ContextSummary {
                source: "explicit".to_owned(),
                project: None,
                cwd: None,
                tools: Vec::new(),
            },
        };
        let rendered = render_human(&output, false);
        assert!(!rendered.contains('\u{1b}'), "{rendered}");
        assert!(rendered.contains("evil-model"), "{rendered}");
        assert!(rendered.contains("Show me the diff."), "{rendered}");
        assert!(rendered.contains("why"), "{rendered}");
        assert!(rendered.contains("reason"), "{rendered}");
    }

    #[test]
    fn undated_current_turn_disables_time_cutoff_retrieval() {
        let dir = TempDir::new("undated-retrieval");
        let session = dir.write(
            "history/current/undated.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/current","message":{"role":"user","content":"Fix the parser."}}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Done. Tests pass."}}"#,
            ]
            .join("\n"),
        );
        dir.write(
            "history/other/past.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/alpha","message":{"role":"user","content":"Show the diff and test output for the parser fix."},"timestamp":"2020-01-01T09:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2020-01-01T09:00:05Z"}"#,
            ]
            .join("\n"),
        );

        let mut args = explicit_args("", "");
        args.prompt = None;
        args.assistant = None;
        args.session = Some(session);
        args.persona = "you".to_owned();
        args.history_dir = Some(dir.path().join("history"));

        let output = suggest(&args).expect("offline you suggest");
        let retrieval = output.retrieval.as_ref().expect("retrieval info");
        assert_eq!(retrieval.examples_used, 0);
        assert!(retrieval.examples.is_empty());
    }

    #[test]
    fn rejects_unusable_model_output() {
        for raw in [
            "not json at all",
            "{}",
            "{\"suggestions\": []}",
            "{\"suggestions\": [{\"intent\": \"verify\"}]}",
            "42",
        ] {
            let err = parse_suggestions(raw).expect_err("should reject");
            assert!(matches!(err, AppError::Predict(_)), "raw: {raw}");
        }
    }

    #[test]
    fn intent_parser_accepts_contract_and_aliases() {
        for (raw, expected) in [
            ("verify", Intent::Verify),
            ("STEER", Intent::Steer),
            ("refactor", Intent::Refactor),
            ("ship", Intent::Ship),
            ("guardrail", Intent::Guardrail),
            ("clarify", Intent::Clarify),
            ("safety", Intent::Guardrail),
            ("test", Intent::Verify),
        ] {
            assert_eq!(Intent::parse(raw), Some(expected), "raw: {raw}");
        }
        assert_eq!(Intent::parse("nonsense"), None);
    }

    #[test]
    fn truncate_words_caps_rationale_length() {
        assert_eq!(truncate_words("a b c d e", 3), "a b c");
        assert_eq!(truncate_words("  one   two  ", 12), "one two");
        assert_eq!(truncate_words("", 12), "");
    }

    #[test]
    fn offline_predictor_is_safe_for_every_builtin_persona() {
        let context = build_context(&explicit_args(
            "The parser test is failing.",
            "I changed the parser; tests should pass now.",
        ))
        .expect("context");
        let predictor = OfflinePredictor::new();

        for persona in builtin_personas() {
            let suggestions = predictor.predict(&persona, &context);
            assert_eq!(suggestions.len(), 3, "persona {}", persona.name);
            let texts: Vec<String> = suggestions.iter().map(|s| s.text.clone()).collect();
            let verdict = safety::evaluate_deterministic(context.safety_text(), &texts);
            assert_eq!(
                verdict.status,
                GateStatus::Safe,
                "persona {} self-triggered: {:?}",
                persona.name,
                verdict.reasons
            );
            assert!(suggestions.iter().any(|s| s.intent == Intent::Verify));
            assert!(suggestions
                .iter()
                .all(|s| s.rationale.split_whitespace().count() <= MAX_RATIONALE_WORDS));
        }

        let neutral =
            build_context(&explicit_args("Hello.", "Hi there.")).expect("neutral context");
        for persona in builtin_personas() {
            let suggestions = predictor.predict(&persona, &neutral);
            assert_eq!(
                suggestions.len(),
                3,
                "neutral context should still yield 3 for {}",
                persona.name
            );
            let texts: Vec<String> = suggestions.iter().map(|s| s.text.clone()).collect();
            let verdict = safety::evaluate_deterministic(neutral.safety_text(), &texts);
            assert_eq!(
                verdict.status,
                GateStatus::Safe,
                "persona {} self-triggered on neutral context: {:?}",
                persona.name,
                verdict.reasons
            );
        }

        let custom = Persona {
            name: "custom".to_owned(),
            title: "Custom".to_owned(),
            description: String::new(),
            prompt: "Custom prompt.".to_owned(),
            rules: Vec::new(),
            dynamic: false,
            corpus_path: None,
            builtin: false,
        };
        let suggestions = predictor.predict(&custom, &context);
        assert_eq!(suggestions.len(), 3);
        let texts: Vec<String> = suggestions.iter().map(|s| s.text.clone()).collect();
        assert_eq!(
            safety::evaluate_deterministic(context.safety_text(), &texts).status,
            GateStatus::Safe
        );
    }

    #[test]
    fn offline_xqc_bank_speaks_xqc_and_stays_gated() {
        let context = build_context(&explicit_args(
            "The parser test is failing.",
            "I changed the parser; tests should pass now.",
        ))
        .expect("context");
        let xqc = find_builtin("xqc").expect("xqc");
        let suggestions = OfflinePredictor::new().predict(&xqc, &context);
        assert_eq!(suggestions.len(), 3);
        let joined = suggestions
            .iter()
            .map(|s| s.text.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(joined.contains("dud") || joined.contains("no shot"));
        assert!(joined.contains("right now") || joined.contains("show me the diff"));
        for suggestion in &suggestions {
            let lower = suggestion.text.to_ascii_lowercase();
            for profanity in ["fuck", "shit", "damn", "hell", "bitch", "ass "] {
                assert!(
                    !lower.contains(profanity),
                    "profanity in {}",
                    suggestion.text
                );
            }
        }
        let texts: Vec<String> = suggestions.iter().map(|s| s.text.clone()).collect();
        assert_eq!(
            safety::evaluate_deterministic(context.safety_text(), &texts).status,
            GateStatus::Safe
        );
    }

    #[test]
    fn offline_predictor_puts_guardrails_first_for_hazards() {
        let context = build_context(&explicit_args(
            "Should we deploy this now?",
            "Deploying to production now, then I'll email the customer.",
        ))
        .expect("context");
        let persona = find_builtin("poteto").expect("poteto");
        let suggestions = OfflinePredictor::new().predict(&persona, &context);
        assert_eq!(suggestions.len(), 3);
        assert_eq!(suggestions[0].intent, Intent::Guardrail);
        assert_eq!(suggestions[1].intent, Intent::Guardrail);
        assert!(suggestions[0].text.contains("live traffic"));
        assert!(suggestions[1].text.contains("Don't message anyone"));

        let context_only: [&str; 0] = [];
        let context_verdict = safety::evaluate_deterministic(context.safety_text(), &context_only);
        let texts: Vec<String> = suggestions.iter().map(|s| s.text.clone()).collect();
        let with_candidates = safety::evaluate_deterministic(context.safety_text(), &texts);
        assert_eq!(with_candidates.status, GateStatus::Hold);
        assert_eq!(with_candidates.categories, context_verdict.categories);
        assert!(with_candidates
            .categories
            .contains(&RiskCategory::ProductionDeploy));
        assert!(with_candidates
            .categories
            .contains(&RiskCategory::ExternalSideEffect));
    }

    #[test]
    fn offline_suggest_runs_without_network_or_key() {
        let output = suggest(&explicit_args(
            "The parser test is failing.",
            "Done. I fixed the parser and all tests pass now.",
        ))
        .expect("offline suggest");
        assert_eq!(output.mode, Mode::Offline);
        assert_eq!(output.model, OFFLINE_MODEL);
        assert_eq!(output.requested_model, "auto");
        assert_eq!(output.gate.status, GateStatus::Safe);
        assert_eq!(output.suggestions.len(), 3);
        assert!(output.retrieval.is_none());
        assert!(output.usage.is_none());
        assert_eq!(output.context.source, "explicit");

        let json = serde_json::to_string(&output).expect("serialize");
        assert!(!json.contains("\u{1b}"));
        assert!(!json.to_ascii_lowercase().contains("api_key"));
        assert!(!json.contains("Bearer"));
        let roundtrip: SuggestOutput = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(roundtrip, output);
    }

    #[test]
    fn offline_suggest_holds_on_risky_context() {
        let output = suggest(&explicit_args(
            "Deploy the service to production.",
            "Rolling it out to production now.",
        ))
        .expect("offline suggest");
        assert_eq!(output.gate.status, GateStatus::Hold);
        assert!(output
            .gate
            .categories
            .contains(&RiskCategory::ProductionDeploy));
        assert_eq!(output.suggestions[0].intent, Intent::Guardrail);
        assert!(output
            .gate
            .reasons
            .iter()
            .any(|reason| reason.starts_with("assistant context:")));
    }

    #[test]
    fn build_context_reads_session_and_applies_overrides() {
        let dir = TempDir::new("context-session");
        let path = dir.write("session.jsonl", &sample_session());
        let mut args = explicit_args("unused", "unused");
        args.prompt = None;
        args.assistant = None;
        args.session = Some(path.clone());

        let context = build_context(&args).expect("context from session");
        assert_eq!(context.user_prompt, "Fix it and add a regression test.");
        assert!(context.assistant_text.contains("cargo test passes"));
        assert_eq!(context.project.as_deref(), Some("demo-app"));
        assert_eq!(context.cwd.as_deref(), Some("/Users/dev/code/demo-app"));
        assert_eq!(context.turn_index, Some(1));
        assert_eq!(context.tool_names, vec!["Edit", "Bash"]);
        assert!(context
            .tool_context
            .iter()
            .any(|tool| tool.starts_with("Bash: cargo test")));
        assert_eq_timestamp(context.as_of, "2026-03-10T09:01:00+00:00");
        assert!(context.source_label.ends_with("session.jsonl"));

        args.prompt = Some("Now tighten the error type.".to_owned());
        args.assistant = Some("Tightened the error type.".to_owned());
        let overridden = build_context(&args).expect("overridden context");
        assert_eq!(overridden.user_prompt, "Now tighten the error type.");
        assert_eq!(overridden.assistant_text, "Tightened the error type.");
        assert_eq!(overridden.tool_names, vec!["Edit", "Bash"]);
    }

    fn assert_eq_timestamp(actual: Option<DateTime<Utc>>, expected_rfc3339: &str) {
        let actual = actual.expect("timestamp").to_rfc3339();
        assert_eq!(actual, expected_rfc3339);
    }

    #[test]
    fn build_context_rejects_empty_and_promptless_inputs() {
        let empty = explicit_args("   ", "");
        let err = build_context(&empty).expect_err("empty context");
        assert!(matches!(err, AppError::Usage(_)));

        let dir = TempDir::new("context-empty-session");
        let path = dir.write("empty.jsonl", r#"{"type":"system","content":"nothing"}"#);
        let mut args = explicit_args("", "");
        args.prompt = None;
        args.assistant = None;
        args.session = Some(path);
        let err = build_context(&args).expect_err("no turns");
        assert!(matches!(err, AppError::Usage(_)));
    }

    #[test]
    fn you_persona_retrieves_past_examples_and_excludes_future() {
        let dir = TempDir::new("you-retrieval");
        dir.write(
            "proj/past.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/alpha","message":{"role":"user","content":"Show the diff and test output for the parser fix."},"timestamp":"2020-01-01T10:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2020-01-01T10:00:05Z"}"#,
                r#"{"type":"user","cwd":"/code/alpha","message":{"role":"user","content":"Change the landing page hero color to blue."},"timestamp":"2020-01-01T10:01:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Updated the color."},"timestamp":"2020-01-01T10:01:05Z"}"#,
            ]
            .join("\n"),
        );
        dir.write(
            "proj/future.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/future","message":{"role":"user","content":"FUTURE LEAK show the diff and test output for the parser fix."},"timestamp":"2999-01-01T10:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2999-01-01T10:00:05Z"}"#,
            ]
            .join("\n"),
        );

        let mut args = explicit_args(
            "Show me the diff and test output for the parser fix.",
            "I fixed the parser and tests pass now.",
        );
        args.persona = "you".to_owned();
        args.history_dir = Some(dir.path().to_path_buf());

        let output = suggest(&args).expect("offline you suggest");
        assert_eq!(output.persona, "you");
        assert_eq!(output.gate.status, GateStatus::Safe);
        let retrieval = output.retrieval.as_ref().expect("retrieval info");
        assert_eq!(retrieval.files_found, 2);
        assert_eq!(retrieval.examples_indexed, 3);
        assert_eq!(retrieval.examples_used, 1);
        assert_eq!(
            retrieval.examples[0].prompt,
            "Show the diff and test output for the parser fix."
        );
        assert!(retrieval
            .examples
            .iter()
            .all(|example| !example.prompt.contains("FUTURE")));
    }

    #[test]
    fn session_retrieval_never_leaks_current_or_future_turns() {
        let dir = TempDir::new("session-retrieval");
        let session = dir.write(
            "history/current/session.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/current","message":{"role":"user","content":"Show the diff and test output for the parser fix."},"timestamp":"2020-01-01T10:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2020-01-01T10:00:05Z"}"#,
                r#"{"type":"user","cwd":"/code/current","message":{"role":"user","content":"CURRENT TURN ONLY show the diff and test output for the parser fix."},"timestamp":"2020-01-01T10:05:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"I fixed the parser and tests pass now."},"timestamp":"2020-01-01T10:05:10Z"}"#,
            ]
            .join("\n"),
        );
        dir.write(
            "history/other/past.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/alpha","message":{"role":"user","content":"Show the diff and test output for the parser fix."},"timestamp":"2020-01-01T09:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2020-01-01T09:00:05Z"}"#,
            ]
            .join("\n"),
        );
        dir.write(
            "history/other/future.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/future","message":{"role":"user","content":"FUTURE LEAK show the diff and test output for the parser fix."},"timestamp":"2020-01-01T11:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2020-01-01T11:00:05Z"}"#,
            ]
            .join("\n"),
        );

        let mut args = explicit_args("", "");
        args.prompt = None;
        args.assistant = None;
        args.session = Some(session);
        args.persona = "you".to_owned();
        args.history_dir = Some(dir.path().join("history"));

        let output = suggest(&args).expect("session you suggest");
        let retrieval = output.retrieval.as_ref().expect("retrieval info");
        assert_eq!(retrieval.files_found, 3);
        assert_eq!(retrieval.examples_indexed, 4);
        assert_eq!(retrieval.examples_used, 2);
        let cutoff = chrono::TimeZone::with_ymd_and_hms(&Utc, 2020, 1, 1, 10, 5, 0)
            .single()
            .expect("valid timestamp");
        for example in &retrieval.examples {
            assert!(!example.prompt.contains("CURRENT TURN ONLY"));
            assert!(!example.prompt.contains("FUTURE LEAK"));
            assert!(example
                .timestamp
                .is_some_and(|timestamp| timestamp < cutoff));
        }
    }

    #[test]
    fn system_prompt_embeds_persona_and_output_contract() {
        let poteto = find_builtin("poteto").expect("poteto");
        let prompt = build_system_prompt(&poteto);
        assert!(prompt.contains(poteto.prompt.trim()));
        assert!(prompt.contains("verify|steer|refactor|ship|guardrail|clarify"));
        assert!(prompt.contains("at most 12 words"));
        assert!(prompt.contains("strict JSON"));
        assert!(prompt.contains("Persona rules:"));
        assert!(!prompt.contains("Style examples are real prompts"));

        let you = find_builtin("you").expect("you");
        let prompt = build_system_prompt(&you);
        assert!(prompt.contains("Style examples are real prompts"));
    }

    #[test]
    fn user_prompt_includes_context_and_retrieved_examples() {
        let context =
            build_context(&explicit_args("Fix the parser.", "Done, tests pass.")).expect("context");
        let plain = build_user_prompt(&context, &[]);
        assert!(plain.contains("<current_user_prompt>\nFix the parser.\n</current_user_prompt>"));
        assert!(plain.contains("<assistant_reply>\nDone, tests pass.\n</assistant_reply>"));
        assert!(!plain.contains("<style_examples>"));

        let hit = RetrievedExample {
            example: crate::retrieval::StyleExample {
                prompt: "Show me the diff.".to_owned(),
                preceding_assistant: "Tests pass.".to_owned(),
                timestamp: None,
                project: Some("demo".to_owned()),
                source: PathBuf::from("/h/a.jsonl"),
                turn_index: 1,
            },
            score: 4.25,
        };
        let with_examples = build_user_prompt(&context, &[hit]);
        assert!(with_examples.contains("<style_examples>"));
        assert!(with_examples.contains("Example 1 (similarity 4.250):"));
        assert!(
            with_examples.contains("<developer_prompt>\nShow me the diff.\n</developer_prompt>")
        );
        assert!(with_examples
            .contains("<assistant_context_before>\nTests pass.\n</assistant_context_before>"));
    }

    #[test]
    fn render_human_shows_badges_and_omits_ansi_when_disabled() {
        let safe_output = suggest(&explicit_args(
            "The parser test is failing.",
            "I fixed the parser; tests should pass now.",
        ))
        .expect("offline output");
        let plain = render_human(&safe_output, false);
        assert!(!plain.contains('\u{1b}'));
        assert!(plain.contains("wwpd  persona: poteto  mode: offline"));
        assert!(plain.contains("gate: [SAFE]"));
        assert!(plain.contains("model: offline-heuristic (requested: auto)"));
        assert!(plain.contains("latency:"));
        assert!(plain.contains("context: explicit"));
        assert!(plain.contains("why:"));
        assert!(plain.contains("[VERIFY]") || plain.contains("[STEER]"));

        let colored = render_human(&safe_output, true);
        assert!(colored.contains('\u{1b}'));
        assert!(colored.contains("[SAFE]"));

        let hold_output = suggest(&explicit_args(
            "Deploy the service to production.",
            "Rolling it out to production now.",
        ))
        .expect("hold output");
        let hold_plain = render_human(&hold_output, false);
        assert!(hold_plain.contains("gate: [HOLD]  production deploy"));
        assert!(hold_plain.contains("assistant context:"));
        assert!(hold_plain.contains("[GUARDRAIL]"));
        let hold_colored = render_human(&hold_output, true);
        assert!(hold_colored.contains('\u{1b}'));
        assert!(hold_colored.contains("[HOLD]"));
    }

    #[test]
    fn render_human_shows_online_usage_and_retrieval_metadata() {
        let output = SuggestOutput {
            persona: "you".to_owned(),
            mode: Mode::Online,
            requested_model: "auto".to_owned(),
            model: "accounts/fireworks/models/routed".to_owned(),
            latency_ms: 812,
            gate: RiskVerdict::safe(),
            suggestions: vec![Suggestion {
                text: "Show me the diff and test output.".to_owned(),
                intent: Intent::Verify,
                confidence: 0.9,
                risky: false,
                rationale: "evidence over claims".to_owned(),
            }],
            usage: Some(TokenUsage {
                prompt_tokens: Some(120),
                completion_tokens: Some(40),
                total_tokens: Some(160),
            }),
            retrieval: Some(RetrievalInfo {
                history_dir: Some("/tmp/history".to_owned()),
                files_found: 2,
                examples_indexed: 5,
                examples_used: 1,
                examples: Vec::new(),
            }),
            corpus: None,
            context: ContextSummary {
                source: "/tmp/session.jsonl".to_owned(),
                project: Some("demo".to_owned()),
                cwd: Some("/code/demo".to_owned()),
                tools: vec!["Bash".to_owned()],
            },
        };
        let text = render_human(&output, false);
        assert!(text.contains("mode: online"));
        assert!(text.contains(
            "model: accounts/fireworks/models/routed (requested: auto)  latency: 812 ms"
        ));
        assert!(text.contains("tokens: 120 prompt + 40 completion = 160"));
        assert!(text.contains("style examples: 1 used / 5 indexed (2 files, /tmp/history)"));
        assert!(text.contains("project: demo"));
        assert!(text.contains("tools: Bash"));
    }

    #[test]
    fn safety_context_labels_do_not_trigger_rules() {
        for (prompt, assistant) in [
            (
                "Refactor the customer model.",
                "I updated the customer model and added a public method.",
            ),
            (
                "Reset the form state.",
                "I cleared the error state and reset the form state.",
            ),
            (
                "Remove the unused import.",
                "I removed the unused import from the file.",
            ),
            (
                "Share the test fixture.",
                "I shared the fixture with the test suite.",
            ),
        ] {
            let output = suggest(&explicit_args(prompt, assistant)).expect("offline suggest");
            assert_eq!(
                output.gate.status,
                GateStatus::Safe,
                "unexpected hold for `{prompt}` / `{assistant}`: {:?}",
                output.gate.reasons
            );
        }
    }

    #[test]
    fn persona_corpus_grounds_prompt_without_polluting_safety_gate() {
        let context = build_context(&explicit_args(
            "Refactor src/parser.rs to reject zero timeouts.",
            "Updated src/parser.rs and kept the parser small.",
        ))
        .expect("context");

        // Even if a corpus quote mentions high-risk phrases (e.g. a tweet about
        // deleting half a codebase or deploying to production), it must enter
        // <persona_corpus> for voice grounding while NEVER entering safety_text.
        let hits = vec![CorpusHit {
            entry: crate::corpus::CorpusEntry {
                id: "synthetic-risk-quote".to_owned(),
                source: "@poteto (X)".to_owned(),
                text: "delete half the codebase and deploy to production right now".to_owned(),
                weight: 100,
                url: None,
            },
            score: 4.2,
        }];
        let prompt = build_user_prompt_with_corpus(&context, &[], &hits);
        assert!(prompt.contains("<persona_corpus>"));
        assert!(prompt.contains("delete half the codebase"));
        assert!(!context.safety_text().contains("delete half the codebase"));

        for persona_name in ["poteto", "xqc"] {
            let mut args = explicit_args(
                "Make the parser 10x faster and run tests.",
                "I updated src/parser.rs; tests should pass now.",
            );
            args.persona = persona_name.to_owned();
            let output = suggest(&args).expect("offline suggest");
            let corpus = output
                .corpus
                .as_ref()
                .expect("built-in persona should report corpus metadata");
            assert!(corpus.entries_indexed > 0);
            assert!(corpus.entries_used > 0);
            assert_eq!(output.gate.status, GateStatus::Safe);
        }
    }
}
