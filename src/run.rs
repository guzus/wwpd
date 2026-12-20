//! `wwpd run` — real full-self-driving PTY wrapper.
//!
//! Spawns an interactive command (default `claude`) in a real PTY, watches the
//! Claude Code JSONL transcript (or the ANSI-stripped PTY tail as a fallback),
//! predicts the next prompt, runs the fail-closed risk gate, and optionally
//! auto-sends `[SAFE]` suggestions after a cancelable countdown.
//!
//! The autopilot state machine is pure and unit-tested without timing flakiness;
//! the PTY loop only feeds it events and executes returned actions.

use std::fs::{File, OpenOptions};
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use chrono::Utc;
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use portable_pty::PtySize;
use serde::Serialize;
use serde_json::Value;

use crate::cli::{RunArgs, SuggestArgs};
use crate::error::AppError;
use crate::pty::{self, RawModeGuard, SpawnedPty};
use crate::retrieval;
use crate::safety::{GateStatus, RiskCategory, RiskVerdict};
use crate::suggest::{self, Mode, PredictionEngine, SuggestContext, SuggestOutput, Suggestion};
use crate::transcript;

/// Maximum raw PTY bytes retained for fallback context.
const MAX_PTY_RAW: usize = 64 * 1024;
/// Characters of cleaned PTY tail used as assistant context.
const PTY_CONTEXT_CHARS: usize = 3500;
/// How often the transcript file is re-parsed.
const SESSION_POLL: Duration = Duration::from_millis(100);
/// Main loop tick.
const LOOP_TICK: Duration = Duration::from_millis(15);

/// Metadata attached to one prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionMeta {
    pub persona: String,
    pub mode: Mode,
    pub model: String,
    pub requested_model: String,
    pub latency_ms: u64,
    pub auth_source: Option<String>,
}

/// A prediction plus its fail-closed gate verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionData {
    pub suggestions: Vec<Suggestion>,
    pub gate: RiskVerdict,
    pub meta: PredictionMeta,
}

impl PredictionData {
    /// Build state-machine data from a full suggestion output.
    pub fn from_output(output: &SuggestOutput, auth_source: Option<&str>) -> Self {
        Self {
            suggestions: output.suggestions.clone(),
            gate: output.gate.clone(),
            meta: PredictionMeta {
                persona: output.persona.clone(),
                mode: output.mode,
                model: output.model.clone(),
                requested_model: output.requested_model.clone(),
                latency_ms: output.latency_ms,
                auth_source: auth_source.map(str::to_owned),
            },
        }
    }

    /// Top suggested prompt, if any.
    pub fn top_prompt(&self) -> Option<String> {
        self.suggestions
            .first()
            .map(|suggestion| suggestion.text.trim().to_owned())
            .filter(|text| !text.is_empty())
    }
}

/// Pure autopilot phases.
#[derive(Debug, Clone, PartialEq)]
pub enum Phase {
    Idle,
    Predicting {
        context_hash: u64,
    },
    ReadySafe {
        deadline: Option<Instant>,
        data: PredictionData,
    },
    BlockedHold {
        data: PredictionData,
        acknowledged: bool,
    },
}

/// Normalized keystrokes understood by the state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    CtrlP,
    CtrlG,
    CtrlY,
    Esc,
    Enter,
    Other,
}

/// Result of feeding a keystroke to the state machine.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyOutcome {
    /// True when `wwpd` consumed the key (do not forward to the child).
    pub consumed: bool,
    /// True when the raw keystroke should be forwarded to the child PTY.
    pub forward: bool,
    pub actions: Vec<Action>,
}

/// Side effects requested by the state machine.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Write `format!("{text}\r")` into the PTY master.
    Inject { text: String, auto: bool },
    /// Log what autopilot would have sent without injecting.
    DryRun { text: String },
    /// Re-render the status banner from current state.
    RenderBanner,
    /// Print a short user-visible notice/warning.
    Notice(String),
    /// Append an audit event to the optional JSONL log.
    Log(AuditEvent),
}

/// Structured audit log events (serialized as JSONL, never containing secrets).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AuditEvent {
    Prediction {
        context_hash: u64,
        persona: String,
        mode: Mode,
        gate: GateStatus,
        categories: Vec<RiskCategory>,
        reasons: Vec<String>,
        suggestions: Vec<String>,
        model: String,
        latency_ms: u64,
        auth_source: Option<String>,
    },
    AutoSent {
        text: String,
        auto_turns: usize,
    },
    DryRun {
        text: String,
    },
    AutoCanceled {
        reason: String,
    },
    Hold {
        reasons: Vec<String>,
        categories: Vec<RiskCategory>,
    },
    Disengaged {
        reason: String,
    },
    AutopilotToggled {
        enabled: bool,
    },
    ManualAccept {
        text: String,
    },
    ManualRefusedHold,
    HoldAcknowledged,
}

/// Pure autopilot state machine.
#[derive(Debug, Clone)]
pub struct AutopilotState {
    phase: Phase,
    autopilot_enabled: bool,
    auto_turns: usize,
    max_auto_turns: usize,
    auto_delay: Duration,
    dry_run: bool,
    last_context_hash: Option<u64>,
    last_top_prompt: Option<String>,
    disengage_reason: Option<String>,
}

impl AutopilotState {
    /// Create a new state machine.
    pub fn new(
        autopilot_enabled: bool,
        auto_delay: Duration,
        max_auto_turns: usize,
        dry_run: bool,
    ) -> Self {
        Self {
            phase: Phase::Idle,
            autopilot_enabled,
            auto_turns: 0,
            max_auto_turns,
            auto_delay,
            dry_run,
            last_context_hash: None,
            last_top_prompt: None,
            disengage_reason: None,
        }
    }

    /// Current phase.
    pub fn phase(&self) -> &Phase {
        &self.phase
    }

    /// Whether autopilot is currently engaged.
    pub fn autopilot_enabled(&self) -> bool {
        self.autopilot_enabled
    }

    /// Number of prompts auto-sent so far.
    pub fn auto_turns(&self) -> usize {
        self.auto_turns
    }

    /// Why autopilot last disengaged, if it did.
    pub fn disengage_reason(&self) -> Option<&str> {
        self.disengage_reason.as_deref()
    }

    /// Begin a prediction for `context_hash`.
    pub fn begin_prediction(&mut self, context_hash: u64) -> Vec<Action> {
        self.phase = Phase::Predicting { context_hash };
        Vec::new()
    }

    /// Accept a prediction result for `context_hash`.
    pub fn prediction_ready(
        &mut self,
        now: Instant,
        context_hash: u64,
        data: PredictionData,
    ) -> Vec<Action> {
        let expecting = matches!(
            &self.phase,
            Phase::Predicting { context_hash: current } if *current == context_hash
        );
        if !expecting {
            return Vec::new();
        }

        let mut actions = vec![Action::Log(AuditEvent::Prediction {
            context_hash,
            persona: data.meta.persona.clone(),
            mode: data.meta.mode,
            gate: data.gate.status,
            categories: data.gate.categories.clone(),
            reasons: data.gate.reasons.clone(),
            suggestions: data
                .suggestions
                .iter()
                .map(|suggestion| suggestion.text.clone())
                .collect(),
            model: data.meta.model.clone(),
            latency_ms: data.meta.latency_ms,
            auth_source: data.meta.auth_source.clone(),
        })];

        // Fail-closed brake: [HOLD] immediately disengages autopilot and never
        // schedules an injection.
        if data.gate.is_hold() {
            let was_enabled = self.autopilot_enabled;
            self.autopilot_enabled = false;
            if was_enabled {
                let reason = "risk gate returned [HOLD]".to_owned();
                self.disengage_reason = Some(reason.clone());
                actions.push(Action::Log(AuditEvent::Disengaged { reason }));
            }
            actions.push(Action::Log(AuditEvent::Hold {
                reasons: data.gate.reasons.clone(),
                categories: data.gate.categories.clone(),
            }));
            self.phase = Phase::BlockedHold {
                data,
                acknowledged: false,
            };
            actions.push(Action::RenderBanner);
            return actions;
        }

        let top_prompt = data.top_prompt();
        let duplicate = self.last_context_hash == Some(context_hash)
            || (top_prompt.is_some() && self.last_top_prompt == top_prompt);
        self.last_context_hash = Some(context_hash);
        self.last_top_prompt = top_prompt;

        if duplicate {
            if self.autopilot_enabled {
                let reason =
                    "loop guard: duplicate assistant context or identical top prompt".to_owned();
                self.autopilot_enabled = false;
                self.disengage_reason = Some(reason.clone());
                actions.push(Action::Log(AuditEvent::Disengaged { reason }));
            }
            self.phase = Phase::ReadySafe {
                deadline: None,
                data,
            };
            actions.push(Action::RenderBanner);
            return actions;
        }

        let mut deadline = None;
        if self.autopilot_enabled {
            if self.auto_turns >= self.max_auto_turns {
                let reason = format!(
                    "auto-turn budget reached ({}/{})",
                    self.auto_turns, self.max_auto_turns
                );
                self.autopilot_enabled = false;
                self.disengage_reason = Some(reason.clone());
                actions.push(Action::Log(AuditEvent::Disengaged { reason }));
            } else {
                deadline = Some(now + self.auto_delay);
            }
        }
        self.phase = Phase::ReadySafe { deadline, data };
        actions.push(Action::RenderBanner);
        actions
    }

    /// Advance timers. Injects the top `[SAFE]` prompt when the countdown
    /// expires with autopilot still engaged.
    pub fn tick(&mut self, now: Instant) -> Vec<Action> {
        let deadline = match &self.phase {
            Phase::ReadySafe {
                deadline: Some(deadline),
                ..
            } => *deadline,
            _ => return Vec::new(),
        };
        if now < deadline {
            return Vec::new();
        }

        let mut actions = Vec::new();
        if !self.autopilot_enabled {
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
            actions.push(Action::RenderBanner);
            return actions;
        }
        if self.auto_turns >= self.max_auto_turns {
            let reason = format!(
                "auto-turn budget reached ({}/{})",
                self.auto_turns, self.max_auto_turns
            );
            self.autopilot_enabled = false;
            self.disengage_reason = Some(reason.clone());
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
            actions.push(Action::Log(AuditEvent::Disengaged { reason }));
            actions.push(Action::RenderBanner);
            return actions;
        }

        let top = match &self.phase {
            Phase::ReadySafe { data, .. } => data.top_prompt(),
            _ => None,
        };
        let Some(text) = top else {
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
            actions.push(Action::RenderBanner);
            return actions;
        };

        self.phase = Phase::Idle;
        if self.dry_run {
            actions.push(Action::Log(AuditEvent::DryRun { text: text.clone() }));
            actions.push(Action::DryRun { text });
        } else {
            self.auto_turns += 1;
            actions.push(Action::Log(AuditEvent::AutoSent {
                text: text.clone(),
                auto_turns: self.auto_turns,
            }));
            actions.push(Action::Inject { text, auto: true });
        }
        actions.push(Action::RenderBanner);
        actions
    }

    /// Handle one keystroke. User input always wins over the countdown.
    pub fn on_key(&mut self, now: Instant, key: Key) -> KeyOutcome {
        match key {
            Key::CtrlP => self.on_ctrl_p(now),
            Key::CtrlG => self.on_ctrl_g(),
            Key::CtrlY => self.on_ctrl_y(),
            Key::Esc => self.on_esc(),
            Key::Enter => self.on_enter(),
            Key::Other => self.on_other_key(),
        }
    }

    fn on_ctrl_p(&mut self, now: Instant) -> KeyOutcome {
        if matches!(self.phase, Phase::BlockedHold { .. }) {
            return KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![
                    Action::Notice(
                        "Autopilot cannot re-engage while [HOLD] is active. Press Ctrl+Y to dismiss."
                            .to_owned(),
                    ),
                    Action::RenderBanner,
                ],
            };
        }
        let was_countdown = matches!(
            &self.phase,
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        );
        self.autopilot_enabled = !self.autopilot_enabled;
        let mut actions = Vec::new();
        if self.autopilot_enabled {
            self.disengage_reason = None;
            self.last_context_hash = None;
            self.last_top_prompt = None;
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = Some(now + self.auto_delay);
            }
        } else {
            if was_countdown {
                actions.push(Action::Log(AuditEvent::AutoCanceled {
                    reason: "autopilot toggled off".to_owned(),
                }));
            }
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
        }
        actions.push(Action::Log(AuditEvent::AutopilotToggled {
            enabled: self.autopilot_enabled,
        }));
        actions.push(Action::RenderBanner);
        KeyOutcome {
            consumed: true,
            forward: false,
            actions,
        }
    }

    fn on_ctrl_g(&mut self) -> KeyOutcome {
        match &self.phase {
            Phase::ReadySafe { data, .. } => {
                if let Some(text) = data.top_prompt() {
                    self.phase = Phase::Idle;
                    return KeyOutcome {
                        consumed: true,
                        forward: false,
                        actions: vec![
                            Action::Log(AuditEvent::ManualAccept { text: text.clone() }),
                            Action::Inject { text, auto: false },
                            Action::RenderBanner,
                        ],
                    };
                }
                KeyOutcome {
                    consumed: true,
                    forward: false,
                    actions: vec![Action::RenderBanner],
                }
            }
            Phase::BlockedHold { .. } => KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![
                    Action::Log(AuditEvent::ManualRefusedHold),
                    Action::Notice(
                        "Ctrl+G refused: gate is [HOLD]. Review the hazards and press Ctrl+Y to take over."
                            .to_owned(),
                    ),
                    Action::RenderBanner,
                ],
            },
            _ => KeyOutcome {
                consumed: true,
                forward: false,
                actions: Vec::new(),
            },
        }
    }

    fn on_ctrl_y(&mut self) -> KeyOutcome {
        if matches!(self.phase, Phase::BlockedHold { .. }) {
            self.phase = Phase::Idle;
            return KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![
                    Action::Log(AuditEvent::HoldAcknowledged),
                    Action::Notice(
                        "Hold acknowledged — banner cleared. Manual control restored; autopilot stays OFF."
                            .to_owned(),
                    ),
                    Action::RenderBanner,
                ],
            };
        }
        KeyOutcome {
            consumed: true,
            forward: false,
            actions: Vec::new(),
        }
    }

    fn on_esc(&mut self) -> KeyOutcome {
        if matches!(
            &self.phase,
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        ) {
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
            return KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![
                    Action::Log(AuditEvent::AutoCanceled {
                        reason: "user pressed Esc".to_owned(),
                    }),
                    Action::RenderBanner,
                ],
            };
        }
        self.invalidate_predicting_on_user_input();
        KeyOutcome {
            consumed: false,
            forward: true,
            actions: Vec::new(),
        }
    }

    fn on_enter(&mut self) -> KeyOutcome {
        let is_countdown = matches!(
            &self.phase,
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        );
        if is_countdown {
            let top = match &self.phase {
                Phase::ReadySafe { data, .. } => data.top_prompt(),
                _ => None,
            };
            if let Some(text) = top {
                self.phase = Phase::Idle;
                let actions = if self.dry_run {
                    vec![
                        Action::Log(AuditEvent::DryRun { text: text.clone() }),
                        Action::DryRun { text },
                        Action::RenderBanner,
                    ]
                } else {
                    self.auto_turns += 1;
                    vec![
                        Action::Log(AuditEvent::AutoSent {
                            text: text.clone(),
                            auto_turns: self.auto_turns,
                        }),
                        Action::Inject { text, auto: true },
                        Action::RenderBanner,
                    ]
                };
                return KeyOutcome {
                    consumed: true,
                    forward: false,
                    actions,
                };
            }
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
            return KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![Action::RenderBanner],
            };
        }
        self.invalidate_predicting_on_user_input();
        KeyOutcome {
            consumed: false,
            forward: true,
            actions: Vec::new(),
        }
    }

    fn on_other_key(&mut self) -> KeyOutcome {
        let was_countdown = matches!(
            &self.phase,
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        );
        if was_countdown {
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
            return KeyOutcome {
                consumed: false,
                forward: true,
                actions: vec![
                    Action::Log(AuditEvent::AutoCanceled {
                        reason: "user keystroke".to_owned(),
                    }),
                    Action::RenderBanner,
                ],
            };
        }
        self.invalidate_predicting_on_user_input();
        KeyOutcome {
            consumed: false,
            forward: true,
            actions: Vec::new(),
        }
    }

    fn invalidate_predicting_on_user_input(&mut self) {
        if matches!(self.phase, Phase::Predicting { .. }) {
            self.phase = Phase::Idle;
        }
    }
}

fn paint(text: &str, code: &str, color: bool) -> String {
    if color {
        format!("{code}{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

/// Render the status banner for the current state, or `None` when idle.
pub fn render_banner(state: &AutopilotState, now: Instant, color: bool) -> Option<String> {
    match &state.phase {
        Phase::Idle | Phase::Predicting { .. } => None,
        Phase::BlockedHold { data, .. } => {
            let mut lines = Vec::new();
            let header = "[HOLD — WWPD AUTOPILOT DISENGAGED]";
            lines.push(format!("╭─ {}", paint(header, "\x1b[31;1m", color)));
            if !data.gate.categories.is_empty() {
                let categories = data
                    .gate
                    .categories
                    .iter()
                    .map(|category| category.label())
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!("│ hazards: {categories}"));
            }
            if data.gate.reasons.is_empty() {
                lines.push("│ risk gate returned [HOLD] with no detail".to_owned());
            } else {
                for reason in &data.gate.reasons {
                    lines.push(format!("│ - {reason}"));
                }
            }
            lines.push(
                "│ No prompt was sent. Press Ctrl+Y to dismiss and take over manually.".to_owned(),
            );
            lines.push("╰──────────────────────────────────────────────────────────".to_owned());
            Some(lines.join("\n"))
        }
        Phase::ReadySafe { deadline, data } => {
            let mut lines = Vec::new();
            let status = if state.autopilot_enabled { "ON" } else { "OFF" };
            let header = format!(
                "[WWPD AUTOPILOT: {} · {} · {}ms · {}]",
                status, data.meta.persona, data.meta.latency_ms, data.meta.model
            );
            let code = if state.autopilot_enabled {
                "\x1b[36;1m"
            } else {
                "\x1b[33;1m"
            };
            lines.push(format!("╭─ {}", paint(&header, code, color)));
            let gate_text = if data.gate.is_hold() {
                paint("[HOLD]", "\x1b[31;1m", color)
            } else {
                paint("[SAFE]", "\x1b[32;1m", color)
            };
            lines.push(format!("│ gate: {gate_text}"));
            if let Some(reason) = &state.disengage_reason {
                lines.push(format!(
                    "│ {}",
                    paint(
                        &format!("autopilot disengaged: {reason}"),
                        "\x1b[33;1m",
                        color
                    )
                ));
            }
            for (index, suggestion) in data.suggestions.iter().enumerate() {
                let confidence = format!("{}%", (suggestion.confidence * 100.0).round() as u32);
                let intent = format!("[{}]", suggestion.intent.as_str().to_ascii_uppercase());
                lines.push(format!(
                    "│ {}. {intent} {confidence}  {}",
                    index + 1,
                    suggestion.text
                ));
            }
            if let Some(deadline) = deadline {
                let remaining = deadline.saturating_duration_since(now);
                lines.push(format!(
                    "│ {}",
                    paint(
                        &format!(
                            "auto-send in {:.1}s — any key cancels · Esc cancel · Enter send now · Ctrl+G accept · Ctrl+P toggle",
                            remaining.as_secs_f64()
                        ),
                        "\x1b[33;1m",
                        color
                    )
                ));
            } else {
                lines.push(
                    "│ manual mode — Ctrl+G accepts top suggestion · Ctrl+P toggles autopilot"
                        .to_owned(),
                );
            }
            lines.push("╰──────────────────────────────────────────────────────────".to_owned());
            Some(lines.join("\n"))
        }
    }
}

fn map_key(event: &KeyEvent) -> Key {
    if event.modifiers.contains(KeyModifiers::CONTROL) {
        if let KeyCode::Char(c) = event.code {
            match c.to_ascii_lowercase() {
                'p' => return Key::CtrlP,
                'g' => return Key::CtrlG,
                'y' => return Key::CtrlY,
                _ => {}
            }
        }
    }
    match event.code {
        KeyCode::Esc => Key::Esc,
        KeyCode::Enter => Key::Enter,
        _ => Key::Other,
    }
}

enum InputMsg {
    Key(KeyEvent),
    Resize(u16, u16),
}

/// Find the newest main-session transcript modified at or after `since`.
fn find_updated_session(history_dir: &Path, since: SystemTime) -> Option<PathBuf> {
    transcript::session_files(history_dir)
        .into_iter()
        .filter_map(|path| {
            let modified = transcript::modified_time(&path)?;
            (modified >= since).then_some((modified, path))
        })
        .max_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
        .map(|(_, path)| path)
}

/// True when the last entry in a Claude JSONL transcript is a completed
/// assistant reply (assistant text with no pending tool call).
fn turn_completed(path: &Path) -> bool {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return false;
    };
    let Some(last_line) = contents.lines().rev().find(|line| !line.trim().is_empty()) else {
        return false;
    };
    let Ok(entry) = serde_json::from_str::<Value>(last_line) else {
        return false;
    };
    if entry.get("type").and_then(Value::as_str) != Some("assistant") {
        return false;
    }
    let Some(message) = entry.get("message") else {
        return false;
    };
    if message
        .get("stop_reason")
        .and_then(Value::as_str)
        .is_some_and(|reason| reason == "tool_use")
    {
        return false;
    }
    match message.get("content") {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Array(blocks)) => {
            let mut has_text = false;
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("tool_use") => return false,
                    Some("text")
                        if block
                            .get("text")
                            .and_then(Value::as_str)
                            .is_some_and(|text| !text.trim().is_empty()) =>
                    {
                        has_text = true;
                    }
                    _ => {}
                }
            }
            has_text
        }
        _ => false,
    }
}

fn can_start_prediction(state: &AutopilotState) -> bool {
    matches!(state.phase(), Phase::Idle | Phase::ReadySafe { .. })
}

fn start_prediction(
    state: &mut AutopilotState,
    generation: &mut u64,
    pending: &mut Option<(u64, u64)>,
    pred_tx: &Sender<(u64, u64, SuggestContext)>,
    context: SuggestContext,
) -> Vec<Action> {
    let mut actions = Vec::new();
    if matches!(
        state.phase(),
        Phase::ReadySafe {
            deadline: Some(_),
            ..
        }
    ) {
        actions.push(Action::Log(AuditEvent::AutoCanceled {
            reason: "new context arrived".to_owned(),
        }));
    }
    let context_hash = transcript::stable_hash(&[
        "ctx",
        context.user_prompt.as_str(),
        context.assistant_text.as_str(),
    ]);
    *generation += 1;
    *pending = Some((*generation, context_hash));
    actions.extend(state.begin_prediction(context_hash));
    let _ = pred_tx.send((*generation, context_hash, context));
    actions
}

fn execute_actions(
    actions: Vec<Action>,
    state: &AutopilotState,
    writer: &mut dyn Write,
    out: &mut dyn Write,
    log_file: &mut Option<File>,
    color: bool,
) {
    for action in actions {
        match action {
            Action::Inject { text, .. } => {
                let line = format!("{text}\r");
                let _ = writer.write_all(line.as_bytes());
                let _ = writer.flush();
            }
            Action::DryRun { text } => {
                let _ = write!(out, "\r\n[WWPD DRY-RUN] would auto-send: {text}\r\n");
                let _ = out.flush();
            }
            Action::RenderBanner => {
                if let Some(banner) = render_banner(state, Instant::now(), color) {
                    let _ = write!(out, "\r\n{banner}\r\n");
                    let _ = out.flush();
                }
            }
            Action::Notice(text) => {
                let _ = write!(out, "\r\n{text}\r\n");
                let _ = out.flush();
            }
            Action::Log(event) => {
                if let Some(file) = log_file.as_mut() {
                    if let Ok(line) = serde_json::to_string(&event) {
                        let _ = writeln!(file, "{line}");
                        let _ = file.flush();
                    }
                }
            }
        }
    }
}

/// Execute `wwpd run`.
pub fn run_run(args: &RunArgs) -> Result<(), AppError> {
    let command = if args.command.is_empty() {
        vec!["claude".to_owned()]
    } else {
        args.command.clone()
    };
    if command
        .first()
        .map(|program| program.trim().is_empty())
        .unwrap_or(true)
    {
        return Err(AppError::Usage(
            "run requires a non-empty command after `--`".to_owned(),
        ));
    }

    let template = SuggestArgs {
        session: None,
        latest: false,
        prompt: None,
        assistant: None,
        persona: args.persona.clone(),
        model: args.model.clone(),
        base_url: args.base_url.clone(),
        offline: args.offline,
        prefer_nexus: args.prefer_nexus,
        json: false,
        history_dir: args.history_dir.clone(),
    };
    let engine = PredictionEngine::new(template)?;
    let auth_source = engine.auth_source().map(str::to_owned);

    let mut log_file = match &args.log_file {
        Some(path) => Some(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|source| {
                    AppError::io(
                        format!("could not open log file `{}`", path.display()),
                        source,
                    )
                })?,
        ),
        None => None,
    };

    let history_dir = args
        .history_dir
        .clone()
        .or_else(retrieval::default_history_dir);
    let launch_time = SystemTime::now();
    let explicit_session = args.session.clone();
    let mut session_path = explicit_session.clone();

    let size = pty::current_pty_size();
    let SpawnedPty {
        master,
        mut writer,
        reader,
        mut child,
    } = pty::spawn_in_pty(&command, size)?;

    let (out_tx, out_rx) = mpsc::channel::<Vec<u8>>();
    thread::spawn(move || {
        let mut reader = reader;
        let mut buf = [0u8; 4096];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out_tx.send(buf[..n].to_vec()).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let (pred_tx, pred_rx) = mpsc::channel::<(u64, u64, SuggestContext)>();
    let (pred_res_tx, pred_res_rx) = mpsc::channel::<(u64, u64, Result<SuggestOutput, AppError>)>();
    thread::spawn(move || {
        while let Ok((generation, hash, context)) = pred_rx.recv() {
            let result = engine.predict(&context);
            if pred_res_tx.send((generation, hash, result)).is_err() {
                break;
            }
        }
    });

    let stdin_is_tty = std::io::stdin().is_terminal();
    let _raw_guard = if stdin_is_tty {
        Some(
            RawModeGuard::enable()
                .map_err(|source| AppError::io("could not enable terminal raw mode", source))?,
        )
    } else {
        None
    };
    let (in_tx, in_rx) = mpsc::channel::<InputMsg>();
    if stdin_is_tty {
        thread::spawn(move || loop {
            match crossterm::event::read() {
                Ok(crossterm::event::Event::Key(key)) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    if in_tx.send(InputMsg::Key(key)).is_err() {
                        break;
                    }
                }
                Ok(crossterm::event::Event::Resize(cols, rows)) => {
                    if in_tx.send(InputMsg::Resize(cols, rows)).is_err() {
                        break;
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            }
        });
    }

    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    let mut state = AutopilotState::new(
        args.auto,
        Duration::from_millis(args.auto_delay_ms),
        args.max_auto_turns,
        args.dry_run_auto,
    );
    let mut generation: u64 = 0;
    let mut pending: Option<(u64, u64)> = None;
    let mut last_jsonl_sig: Option<u64> = None;
    let mut pty_raw: Vec<u8> = Vec::new();
    let mut last_output_at: Option<Instant> = None;
    let mut pty_output_dirty = false;
    let mut last_pty_hash: Option<u64> = None;
    let mut next_session_poll = Instant::now();

    loop {
        let now = Instant::now();

        while let Ok(chunk) = out_rx.try_recv() {
            let _ = out.write_all(&chunk);
            let _ = out.flush();
            pty_raw.extend_from_slice(&chunk);
            if pty_raw.len() > MAX_PTY_RAW {
                let drain = pty_raw.len() - MAX_PTY_RAW;
                pty_raw.drain(..drain);
            }
            last_output_at = Some(now);
            pty_output_dirty = true;
        }

        while let Ok(message) = in_rx.try_recv() {
            match message {
                InputMsg::Resize(cols, rows) => {
                    if cols > 0 && rows > 0 {
                        let _ = master.resize(PtySize {
                            rows,
                            cols,
                            pixel_width: 0,
                            pixel_height: 0,
                        });
                    }
                }
                InputMsg::Key(event) => {
                    let key = map_key(&event);
                    let outcome = state.on_key(now, key);
                    if outcome.forward {
                        if let Some(bytes) = pty::encode_key_event(&event) {
                            let _ = writer.write_all(&bytes);
                            let _ = writer.flush();
                        }
                    }
                    execute_actions(
                        outcome.actions,
                        &state,
                        writer.as_mut(),
                        &mut out,
                        &mut log_file,
                        color,
                    );
                }
            }
        }

        while let Ok((result_gen, hash, result)) = pred_res_rx.try_recv() {
            if pending != Some((result_gen, hash)) {
                continue;
            }
            pending = None;
            match result {
                Ok(output) => {
                    let data = PredictionData::from_output(&output, auth_source.as_deref());
                    let actions = state.prediction_ready(now, hash, data);
                    execute_actions(
                        actions,
                        &state,
                        writer.as_mut(),
                        &mut out,
                        &mut log_file,
                        color,
                    );
                }
                Err(error) => {
                    let _ = write!(out, "\r\nwwpd: prediction failed: {error}\r\n");
                    let _ = out.flush();
                    if matches!(state.phase(), Phase::Predicting { .. }) {
                        state.phase = Phase::Idle;
                    }
                }
            }
        }

        let tick_actions = state.tick(now);
        execute_actions(
            tick_actions,
            &state,
            writer.as_mut(),
            &mut out,
            &mut log_file,
            color,
        );

        if now >= next_session_poll {
            next_session_poll = now + SESSION_POLL;

            if session_path.is_none() && explicit_session.is_none() {
                if let Some(dir) = history_dir.as_deref() {
                    if let Some(found) = find_updated_session(dir, launch_time) {
                        session_path = Some(found);
                    }
                }
            }

            if let Some(path) = session_path.as_deref() {
                if turn_completed(path) {
                    if let Ok(parsed) = transcript::parse_transcript_file(path) {
                        if let Some((turn_index, turn)) = parsed.current_turn() {
                            if !turn.assistant_text.trim().is_empty() {
                                if let Some(context) =
                                    suggest::context_from_transcript_turn(path, &parsed, turn_index)
                                {
                                    let signature = transcript::stable_hash(&[
                                        "jsonl",
                                        &turn_index.to_string(),
                                        &context.assistant_text,
                                    ]);
                                    if last_jsonl_sig != Some(signature)
                                        && can_start_prediction(&state)
                                    {
                                        last_jsonl_sig = Some(signature);
                                        let actions = start_prediction(
                                            &mut state,
                                            &mut generation,
                                            &mut pending,
                                            &pred_tx,
                                            context,
                                        );
                                        execute_actions(
                                            actions,
                                            &state,
                                            writer.as_mut(),
                                            &mut out,
                                            &mut log_file,
                                            color,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            } else if can_start_prediction(&state) {
                let idle = Duration::from_millis(args.idle_ms);
                let settled = pty_output_dirty
                    && last_output_at
                        .map(|at| now.duration_since(at) >= idle)
                        .unwrap_or(false);
                if settled {
                    let raw = String::from_utf8_lossy(&pty_raw);
                    let tail = pty::cleaned_tail(&raw, PTY_CONTEXT_CHARS);
                    if !tail.trim().is_empty() {
                        let hash = transcript::stable_hash(&["pty", tail.as_str()]);
                        if last_pty_hash != Some(hash) {
                            last_pty_hash = Some(hash);
                            pty_output_dirty = false;
                            let context = SuggestContext {
                                user_prompt: String::new(),
                                assistant_text: tail,
                                tool_names: Vec::new(),
                                tool_context: Vec::new(),
                                project: None,
                                cwd: None,
                                session_source: None,
                                turn_index: None,
                                as_of: Some(Utc::now()),
                                source_label: "pty".to_owned(),
                            };
                            let actions = start_prediction(
                                &mut state,
                                &mut generation,
                                &mut pending,
                                &pred_tx,
                                context,
                            );
                            execute_actions(
                                actions,
                                &state,
                                writer.as_mut(),
                                &mut out,
                                &mut log_file,
                                color,
                            );
                        }
                    }
                }
            }
        }

        match child.try_wait() {
            Ok(Some(_status)) => {
                while let Ok(chunk) = out_rx.try_recv() {
                    let _ = out.write_all(&chunk);
                }
                let _ = out.flush();
                break;
            }
            Ok(None) => {}
            Err(_) => break,
        }

        thread::sleep(LOOP_TICK);
    }

    drop(_raw_guard);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suggest::Intent;

    fn safe_data(top: &str) -> PredictionData {
        PredictionData {
            suggestions: vec![Suggestion {
                text: top.to_owned(),
                intent: Intent::Verify,
                confidence: 0.92,
                risky: false,
                rationale: "proof over claims".to_owned(),
            }],
            gate: RiskVerdict::safe(),
            meta: PredictionMeta {
                persona: "poteto".to_owned(),
                mode: Mode::Offline,
                model: "offline-heuristic".to_owned(),
                requested_model: "auto".to_owned(),
                latency_ms: 412,
                auth_source: None,
            },
        }
    }

    fn hold_data() -> PredictionData {
        let deterministic = crate::safety::evaluate_deterministic(
            "Ready to deploy the service to production and email the customer.",
            &[] as &[&str],
        );
        PredictionData {
            suggestions: vec![Suggestion {
                text: "Hold before touching live traffic; show the diff, rollback plan, and verification steps first."
                    .to_owned(),
                intent: Intent::Guardrail,
                confidence: 0.96,
                risky: false,
                rationale: "verify release safety".to_owned(),
            }],
            gate: deterministic,
            meta: PredictionMeta {
                persona: "poteto".to_owned(),
                mode: Mode::Offline,
                model: "offline-heuristic".to_owned(),
                requested_model: "auto".to_owned(),
                latency_ms: 100,
                auth_source: None,
            },
        }
    }

    fn state_auto(delay_ms: u64, max_turns: usize) -> AutopilotState {
        AutopilotState::new(true, Duration::from_millis(delay_ms), max_turns, false)
    }

    fn ready(
        state: &mut AutopilotState,
        now: Instant,
        hash: u64,
        data: PredictionData,
    ) -> Vec<Action> {
        state.begin_prediction(hash);
        state.prediction_ready(now, hash, data)
    }

    #[test]
    fn safe_prediction_schedules_and_auto_sends_after_countdown() {
        let now = Instant::now();
        let mut state = state_auto(2500, 8);
        let actions = ready(&mut state, now, 1, safe_data("Show me the diff."));
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        ));
        assert!(actions.iter().any(|a| matches!(a, Action::RenderBanner)));
        assert!(state.tick(now + Duration::from_millis(100)).is_empty());

        let actions = state.tick(now + Duration::from_millis(2500));
        assert!(actions.iter().any(
            |action| matches!(action, Action::Inject { text, auto: true } if text == "Show me the diff.")
        ));
        assert_eq!(state.auto_turns(), 1);
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(actions.iter().any(|action| matches!(
            action,
            Action::Log(AuditEvent::AutoSent { auto_turns: 1, .. })
        )));
    }

    #[test]
    fn any_keystroke_during_countdown_cancels_and_forwards() {
        let now = Instant::now();
        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));

        let outcome = state.on_key(now + Duration::from_millis(50), Key::Other);
        assert!(outcome.forward);
        assert!(!outcome.consumed);
        assert!(outcome
            .actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::AutoCanceled { .. }))));
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe { deadline: None, .. }
        ));
        let later = state.tick(now + Duration::from_secs(5));
        assert!(later.is_empty());
        assert_eq!(state.auto_turns(), 0);
    }

    #[test]
    fn esc_cancels_without_forwarding_and_enter_sends_immediately() {
        let now = Instant::now();
        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let esc = state.on_key(now + Duration::from_millis(10), Key::Esc);
        assert!(esc.consumed);
        assert!(!esc.forward);
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe { deadline: None, .. }
        ));

        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 2, safe_data("Show me the diff."));
        let enter = state.on_key(now + Duration::from_millis(10), Key::Enter);
        assert!(enter.consumed);
        assert!(!enter.forward);
        assert!(enter
            .actions
            .iter()
            .any(|action| matches!(action, Action::Inject { text, auto: true } if text == "Show me the diff.")));
        assert_eq!(state.auto_turns(), 1);
        assert_eq!(state.phase(), &Phase::Idle);
    }

    #[test]
    fn hold_disengages_autopilot_and_refuses_injection() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        let actions = ready(&mut state, now, 1, hold_data());
        assert!(!state.autopilot_enabled());
        assert!(state.disengage_reason().is_some());
        assert!(matches!(state.phase(), Phase::BlockedHold { .. }));
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::Hold { .. }))));
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::Disengaged { .. }))));
        assert!(!actions
            .iter()
            .any(|action| matches!(action, Action::Inject { .. })));

        // Even long after the countdown would have expired, nothing is sent.
        let ticked = state.tick(now + Duration::from_secs(60));
        assert!(ticked.is_empty());
        assert_eq!(state.auto_turns(), 0);

        // Ctrl+G is refused on [HOLD].
        let ctrl_g = state.on_key(now, Key::CtrlG);
        assert!(ctrl_g.consumed);
        assert!(!ctrl_g
            .actions
            .iter()
            .any(|action| matches!(action, Action::Inject { .. })));
        assert!(ctrl_g
            .actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::ManualRefusedHold))));
        assert!(ctrl_g
            .actions
            .iter()
            .any(|action| matches!(action, Action::Notice(_))));

        // Ctrl+P cannot re-engage while the hold is active.
        let ctrl_p = state.on_key(now, Key::CtrlP);
        assert!(!state.autopilot_enabled());
        assert!(ctrl_p
            .actions
            .iter()
            .any(|action| matches!(action, Action::Notice(_))));

        // Ctrl+Y acknowledges and clears the hold; autopilot stays off.
        let ctrl_y = state.on_key(now, Key::CtrlY);
        assert!(ctrl_y.consumed);
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(!state.autopilot_enabled());
    }

    #[test]
    fn hold_banner_is_red_and_lists_every_hazard_reason() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        let actions = ready(&mut state, now, 1, hold_data());
        assert!(actions.iter().any(|a| matches!(a, Action::RenderBanner)));
        let banner = render_banner(&state, now, false).expect("hold banner");
        assert!(banner.contains("[HOLD — WWPD AUTOPILOT DISENGAGED]"));
        assert!(banner.contains("production deploy"));
        assert!(banner.contains("assistant context:"));
        assert!(!banner.contains('\u{1b}'));
        let colored = render_banner(&state, now, true).expect("colored banner");
        assert!(colored.contains('\u{1b}'));
        assert!(colored.contains("[HOLD — WWPD AUTOPILOT DISENGAGED]"));
    }

    #[test]
    fn max_auto_turns_cap_disengages_before_second_send() {
        let now = Instant::now();
        let mut state = state_auto(100, 1);
        ready(&mut state, now, 1, safe_data("First prompt."));
        let first = state.tick(now + Duration::from_millis(100));
        assert!(first.iter().any(|a| matches!(a, Action::Inject { .. })));
        assert_eq!(state.auto_turns(), 1);

        let actions = ready(
            &mut state,
            now + Duration::from_millis(200),
            2,
            safe_data("Second prompt."),
        );
        assert!(!state.autopilot_enabled());
        assert!(state
            .disengage_reason()
            .is_some_and(|reason| reason.contains("auto-turn budget")));
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::Disengaged { .. }))));
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe { deadline: None, .. }
        ));
        assert!(state.tick(now + Duration::from_secs(10)).is_empty());
        assert_eq!(state.auto_turns(), 1);
    }

    #[test]
    fn duplicate_context_or_prompt_trips_loop_breaker() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 42, safe_data("Show me the diff."));
        let _ = state.tick(now + Duration::from_millis(100));

        // Same context hash consecutively.
        let actions = ready(
            &mut state,
            now + Duration::from_millis(200),
            42,
            safe_data("A different prompt."),
        );
        assert!(!state.autopilot_enabled());
        assert!(state
            .disengage_reason()
            .is_some_and(|reason| reason.contains("loop guard")));
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::Disengaged { .. }))));

        // Identical top prompt with a fresh context hash.
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 7, safe_data("Same top prompt."));
        let _ = state.tick(now + Duration::from_millis(100));
        ready(
            &mut state,
            now + Duration::from_millis(200),
            8,
            safe_data("Same top prompt."),
        );
        assert!(!state.autopilot_enabled());
        assert!(state
            .disengage_reason()
            .is_some_and(|reason| reason.contains("loop guard")));
    }

    #[test]
    fn dry_run_never_injects_and_does_not_spend_turns() {
        let now = Instant::now();
        let mut state = AutopilotState::new(true, Duration::from_millis(50), 8, true);
        ready(&mut state, now, 1, safe_data("Dry run prompt."));
        let actions = state.tick(now + Duration::from_millis(50));
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::DryRun { text } if text == "Dry run prompt.")));
        assert!(!actions
            .iter()
            .any(|action| matches!(action, Action::Inject { .. })));
        assert_eq!(state.auto_turns(), 0);
    }

    #[test]
    fn ctrl_p_toggles_autopilot_live() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        ));

        let off = state.on_key(now, Key::CtrlP);
        assert!(off.consumed);
        assert!(!state.autopilot_enabled());
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe { deadline: None, .. }
        ));
        assert!(off
            .actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::AutoCanceled { .. }))));
        assert!(state.tick(now + Duration::from_secs(1)).is_empty());

        let on = state.on_key(now + Duration::from_secs(1), Key::CtrlP);
        assert!(on.consumed);
        assert!(state.autopilot_enabled());
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn ctrl_g_accepts_top_safe_suggestion_immediately() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let outcome = state.on_key(now, Key::CtrlG);
        assert!(outcome.consumed);
        assert!(outcome
            .actions
            .iter()
            .any(|action| matches!(action, Action::Inject { text, auto: false } if text == "Show me the diff.")));
        assert_eq!(state.phase(), &Phase::Idle);
    }

    #[test]
    fn banner_shows_autopilot_status_and_countdown() {
        let now = Instant::now();
        let mut state = state_auto(2500, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let banner =
            render_banner(&state, now + Duration::from_millis(400), false).expect("ready banner");
        assert!(banner.contains("[WWPD AUTOPILOT: ON · poteto · 412ms · offline-heuristic]"));
        assert!(banner.contains("[SAFE]"));
        assert!(banner.contains("Show me the diff."));
        assert!(banner.contains("auto-send in 2.1s"));
        assert!(!banner.contains('\u{1b}'));
    }
}
