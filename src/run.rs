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
use crate::safety::{self, validate_injectable_prompt, GateStatus, RiskCategory, RiskVerdict};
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
        context_hash: u64,
        input_gen: u64,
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
    CtrlC,
    CtrlU,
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
    Inject {
        text: String,
        auto: bool,
        context_hash: u64,
    },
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
    user_composing: bool,
    input_gen: u64,
    input_available: bool,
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
            user_composing: false,
            input_gen: 0,
            input_available: true,
        }
    }

    /// Monotonic generation counter bumped on every user input event.
    pub fn input_gen(&self) -> u64 {
        self.input_gen
    }

    /// True while the user is composing input (typing/pasting) until Enter,
    /// Ctrl+C, or Ctrl+U.
    pub fn user_composing(&self) -> bool {
        self.user_composing
    }

    /// Centralized auto-send budget check used for timer expiry and
    /// Enter-during-countdown.
    pub fn can_auto_send(&self) -> bool {
        self.autopilot_enabled && self.auto_turns < self.max_auto_turns
    }

    /// Record a successful auto-send after the PTY write has succeeded.
    pub fn record_auto_sent(&mut self, text: String) -> AuditEvent {
        self.auto_turns += 1;
        AuditEvent::AutoSent {
            text,
            auto_turns: self.auto_turns,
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
                context_hash,
                input_gen: self.input_gen,
            };
            actions.push(Action::RenderBanner);
            return actions;
        }

        let mut deadline = None;
        if self.autopilot_enabled {
            if !self.can_auto_send() {
                let reason = format!(
                    "auto-turn budget reached ({}/{})",
                    self.auto_turns, self.max_auto_turns
                );
                self.autopilot_enabled = false;
                self.disengage_reason = Some(reason.clone());
                actions.push(Action::Log(AuditEvent::Disengaged { reason }));
            } else if !self.user_composing {
                deadline = Some(now + self.auto_delay);
            }
        }
        self.phase = Phase::ReadySafe {
            deadline,
            data,
            context_hash,
            input_gen: self.input_gen,
        };
        actions.push(Action::RenderBanner);
        actions
    }

    /// Advance timers. Injects the top `[SAFE]` prompt when the countdown
    /// expires with autopilot still engaged, the auto-turn budget remaining,
    /// and the input generation unchanged.
    pub fn tick(&mut self, now: Instant) -> Vec<Action> {
        let (deadline, ready_input_gen) = match &self.phase {
            Phase::ReadySafe {
                deadline: Some(deadline),
                input_gen,
                ..
            } => (*deadline, *input_gen),
            _ => return Vec::new(),
        };
        if now < deadline {
            return Vec::new();
        }

        let mut actions = Vec::new();
        if ready_input_gen != self.input_gen {
            self.phase = Phase::Idle;
            actions.push(Action::Log(AuditEvent::AutoCanceled {
                reason: "user input changed".to_owned(),
            }));
            actions.push(Action::RenderBanner);
            return actions;
        }
        if !self.autopilot_enabled {
            if let Phase::ReadySafe { deadline, .. } = &mut self.phase {
                *deadline = None;
            }
            actions.push(Action::RenderBanner);
            return actions;
        }
        if !self.can_auto_send() {
            let reason = format!(
                "auto-turn budget reached ({}/{})",
                self.auto_turns, self.max_auto_turns
            );
            self.autopilot_enabled = false;
            self.disengage_reason = Some(reason.clone());
            self.phase = Phase::Idle;
            actions.push(Action::Log(AuditEvent::Disengaged { reason }));
            actions.push(Action::RenderBanner);
            return actions;
        }
        if self.user_composing {
            self.phase = Phase::Idle;
            actions.push(Action::Log(AuditEvent::AutoCanceled {
                reason: "user is composing input".to_owned(),
            }));
            actions.push(Action::RenderBanner);
            return actions;
        }

        let (top, context_hash) = match &self.phase {
            Phase::ReadySafe {
                data, context_hash, ..
            } => (data.top_prompt(), *context_hash),
            _ => (None, 0),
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
            // AutoSent logging and auto_turns increment happen only after the
            // PTY write succeeds in `execute_actions`.
            actions.push(Action::Inject {
                text,
                auto: true,
                context_hash,
            });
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
            Key::CtrlC | Key::CtrlU => self.on_user_input(false, "user keystroke"),
            Key::Esc => self.on_esc(),
            Key::Enter => self.on_enter(),
            Key::Other => self.on_other_key(),
        }
    }

    /// Handle a bracketed paste as user input (cancels pending suggestions and
    /// suspends automatic predictions until Enter/Ctrl+C/Ctrl+U).
    pub fn on_paste(&mut self) -> KeyOutcome {
        self.on_user_input(true, "user paste")
    }

    /// Invalidate a pending countdown/suggestion or in-flight prediction when
    /// substantive PTY output arrives from the child.
    pub fn on_substantive_output(&mut self) -> Vec<Action> {
        match &self.phase {
            Phase::ReadySafe { .. } => {
                let was_countdown = matches!(
                    &self.phase,
                    Phase::ReadySafe {
                        deadline: Some(_),
                        ..
                    }
                );
                self.phase = Phase::Idle;
                let mut actions = Vec::new();
                if was_countdown {
                    actions.push(Action::Log(AuditEvent::AutoCanceled {
                        reason: "new PTY output".to_owned(),
                    }));
                }
                actions.push(Action::RenderBanner);
                actions
            }
            Phase::Predicting { .. } => {
                // A stale in-flight prediction must never arm a countdown
                // after new child output has arrived.
                self.phase = Phase::Idle;
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Disengage autopilot when the input-reader thread disconnects so
    /// autopilot cannot run unattended without user cancelability.
    pub fn on_input_disconnected(&mut self) -> Vec<Action> {
        self.input_available = false;
        let was_countdown = matches!(
            &self.phase,
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        );
        if matches!(
            &self.phase,
            Phase::ReadySafe { .. } | Phase::Predicting { .. }
        ) {
            self.phase = Phase::Idle;
        }
        let mut actions = Vec::new();
        if self.autopilot_enabled {
            let reason = "input reader disconnected".to_owned();
            self.autopilot_enabled = false;
            self.disengage_reason = Some(reason.clone());
            actions.push(Action::Log(AuditEvent::Disengaged { reason }));
        }
        if was_countdown {
            actions.push(Action::Log(AuditEvent::AutoCanceled {
                reason: "input reader disconnected".to_owned(),
            }));
        }
        actions.push(Action::Notice(
            "Input reader disconnected — autopilot disengaged for safety.".to_owned(),
        ));
        actions.push(Action::RenderBanner);
        actions
    }

    /// Disengage autopilot and refuse automatic binding when more than one
    /// Claude session updated concurrently.
    pub fn on_ambiguous_sessions(&mut self) -> Vec<Action> {
        let reason =
            "ambiguous concurrent Claude sessions; pass --session <path> to bind".to_owned();
        let was_enabled = self.autopilot_enabled;
        self.autopilot_enabled = false;
        self.disengage_reason = Some(reason.clone());
        if matches!(
            &self.phase,
            Phase::ReadySafe { .. } | Phase::Predicting { .. }
        ) {
            self.phase = Phase::Idle;
        }
        let mut actions = Vec::new();
        if was_enabled {
            actions.push(Action::Log(AuditEvent::Disengaged {
                reason: reason.clone(),
            }));
        }
        actions.push(Action::Notice(reason));
        actions.push(Action::RenderBanner);
        actions
    }

    /// Verify the ready suggestion's input generation and context hash still
    /// match before an injection tick; invalidate the stale suggestion if not.
    pub fn invalidate_if_stale(&mut self, current_hash: Option<u64>) -> Vec<Action> {
        let stale = match &self.phase {
            Phase::ReadySafe {
                context_hash,
                input_gen,
                ..
            } => {
                *input_gen != self.input_gen
                    || current_hash.is_some_and(|hash| hash != *context_hash)
            }
            _ => false,
        };
        if !stale {
            return Vec::new();
        }
        let was_countdown = matches!(
            &self.phase,
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        );
        self.phase = Phase::Idle;
        let mut actions = Vec::new();
        if was_countdown {
            actions.push(Action::Log(AuditEvent::AutoCanceled {
                reason: "context changed".to_owned(),
            }));
        }
        actions.push(Action::RenderBanner);
        actions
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
        if !self.input_available {
            return KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![
                    Action::Notice(
                        "Autopilot cannot engage: input reader is disconnected.".to_owned(),
                    ),
                    Action::RenderBanner,
                ],
            };
        }
        if !self.autopilot_enabled && self.auto_turns >= self.max_auto_turns {
            return KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![
                    Action::Notice(format!(
                        "Autopilot cannot re-engage: auto-turn budget exhausted ({}/{}).",
                        self.auto_turns, self.max_auto_turns
                    )),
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
            let user_composing = self.user_composing;
            let can_send = self.can_auto_send();
            let delay = self.auto_delay;
            if let Phase::ReadySafe {
                deadline,
                input_gen,
                ..
            } = &mut self.phase
            {
                *deadline = (can_send && !user_composing).then_some(now + delay);
                *input_gen = self.input_gen;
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
            Phase::ReadySafe {
                data, context_hash, ..
            } => {
                if let Some(text) = data.top_prompt() {
                    let context_hash = *context_hash;
                    self.phase = Phase::Idle;
                    return KeyOutcome {
                        consumed: true,
                        forward: false,
                        actions: vec![
                            Action::Log(AuditEvent::ManualAccept { text: text.clone() }),
                            Action::Inject {
                                text,
                                auto: false,
                                context_hash,
                            },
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
            // Cancel the countdown and clear the suggestion.
            self.phase = Phase::Idle;
            self.input_gen = self.input_gen.wrapping_add(1);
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
        self.on_user_input(true, "user keystroke")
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
            let (top, context_hash) = match &self.phase {
                Phase::ReadySafe {
                    data, context_hash, ..
                } => (data.top_prompt(), *context_hash),
                _ => (None, 0),
            };
            if let Some(text) = top {
                if !self.can_auto_send() {
                    self.phase = Phase::Idle;
                    let mut actions = Vec::new();
                    if self.auto_turns >= self.max_auto_turns {
                        let reason = format!(
                            "auto-turn budget reached ({}/{})",
                            self.auto_turns, self.max_auto_turns
                        );
                        self.autopilot_enabled = false;
                        self.disengage_reason = Some(reason.clone());
                        actions.push(Action::Log(AuditEvent::Disengaged { reason }));
                        actions.push(Action::Notice(format!(
                            "Autopilot cannot send: auto-turn budget exhausted ({}/{}).",
                            self.auto_turns, self.max_auto_turns
                        )));
                    }
                    actions.push(Action::RenderBanner);
                    return KeyOutcome {
                        consumed: true,
                        forward: false,
                        actions,
                    };
                }
                self.phase = Phase::Idle;
                self.input_gen = self.input_gen.wrapping_add(1);
                self.user_composing = false;
                let actions = if self.dry_run {
                    vec![
                        Action::Log(AuditEvent::DryRun { text: text.clone() }),
                        Action::DryRun { text },
                        Action::RenderBanner,
                    ]
                } else {
                    vec![
                        Action::Inject {
                            text,
                            auto: true,
                            context_hash,
                        },
                        Action::RenderBanner,
                    ]
                };
                return KeyOutcome {
                    consumed: true,
                    forward: false,
                    actions,
                };
            }
            self.phase = Phase::Idle;
            return KeyOutcome {
                consumed: true,
                forward: false,
                actions: vec![Action::RenderBanner],
            };
        }
        self.on_user_input(false, "user keystroke")
    }

    fn on_other_key(&mut self) -> KeyOutcome {
        self.on_user_input(true, "user keystroke")
    }

    fn on_user_input(&mut self, composing: bool, reason: &'static str) -> KeyOutcome {
        let was_countdown = matches!(
            &self.phase,
            Phase::ReadySafe {
                deadline: Some(_),
                ..
            }
        );
        let had_pending = matches!(
            &self.phase,
            Phase::ReadySafe { .. } | Phase::Predicting { .. }
        );
        if had_pending {
            self.phase = Phase::Idle;
        }
        self.input_gen = self.input_gen.wrapping_add(1);
        self.user_composing = composing;
        let mut actions = Vec::new();
        if was_countdown {
            actions.push(Action::Log(AuditEvent::AutoCanceled {
                reason: reason.to_owned(),
            }));
        }
        if had_pending {
            actions.push(Action::RenderBanner);
        }
        KeyOutcome {
            consumed: false,
            forward: true,
            actions,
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
                    lines.push(format!("│ - {}", pty::sanitize_for_display(reason)));
                }
            }
            lines.push(
                "│ No prompt was sent. Press Ctrl+Y to dismiss and take over manually.".to_owned(),
            );
            lines.push("╰──────────────────────────────────────────────────────────".to_owned());
            Some(lines.join("\n"))
        }
        Phase::ReadySafe { deadline, data, .. } => {
            let mut lines = Vec::new();
            let status = if state.autopilot_enabled { "ON" } else { "OFF" };
            let header = format!(
                "[WWPD AUTOPILOT: {} · {} · {}ms · {}]",
                status,
                pty::sanitize_for_display(&data.meta.persona),
                data.meta.latency_ms,
                pty::sanitize_for_display(&data.meta.model)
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
                        &format!(
                            "autopilot disengaged: {}",
                            pty::sanitize_for_display(reason)
                        ),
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
                    pty::sanitize_for_display(&suggestion.text)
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
                'c' => return Key::CtrlC,
                'u' => return Key::CtrlU,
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
    Paste(String),
    Resize(u16, u16),
    Disconnected,
}

enum InputDrain {
    Message(InputMsg),
    Empty,
    Disconnected,
}

fn classify_input_drain(result: Result<InputMsg, mpsc::TryRecvError>) -> InputDrain {
    match result {
        Ok(message) => InputDrain::Message(message),
        Err(mpsc::TryRecvError::Empty) => InputDrain::Empty,
        Err(mpsc::TryRecvError::Disconnected) => InputDrain::Disconnected,
    }
}

/// Strip embedded bracketed-paste delimiters and re-frame pasted text so
/// newlines stay editable pasted content instead of executing commands.
fn bracketed_paste_payload(text: &str) -> String {
    let sanitized = text.replace("\x1b[201~", "").replace("\x1b[200~", "");
    format!("\x1b[200~{sanitized}\x1b[201~")
}

/// Generate a valid RFC-4122 UUIDv4 string without extra crate dependencies.
fn generate_uuid_v4() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);

    let mut bytes = [0u8; 16];
    let got_urandom = File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .is_ok();
    if !got_urandom {
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id() as u128;
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed) as u128;
        let mixed = nanos ^ (pid.rotate_left(48)) ^ (seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        bytes = mixed.to_be_bytes();
    }
    // RFC-4122 version 4 and variant 10xx
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

/// If launching interactive `claude` without an explicit transcript or
/// session-resume flag, attach `--session-id <uuid>` so this `wwpd run`
/// instance binds deterministically to its own `<uuid>.jsonl` transcript even
/// when multiple `wwpd fleet` agents share the same working directory.
fn maybe_attach_claude_session_id(
    command: &[String],
    has_explicit_session: bool,
) -> (Vec<String>, Option<String>) {
    if has_explicit_session {
        return (command.to_vec(), None);
    }
    let Some(program) = command.first() else {
        return (command.to_vec(), None);
    };
    let is_claude = Path::new(program)
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("claude"));
    if !is_claude {
        return (command.to_vec(), None);
    }
    let has_conflicting_flag = command[1..].iter().any(|arg| {
        matches!(
            arg.as_str(),
            "--session-id"
                | "--resume"
                | "-r"
                | "--continue"
                | "-c"
                | "--fork-session"
                | "-p"
                | "--print"
                | "--help"
                | "-h"
                | "--version"
                | "-v"
        ) || arg.starts_with("--session-id=")
            || arg.starts_with("--resume=")
    });
    if has_conflicting_flag {
        return (command.to_vec(), None);
    }
    let uuid = generate_uuid_v4();
    let mut updated = command.to_vec();
    updated.push("--session-id".to_owned());
    updated.push(uuid.clone());
    (updated, Some(uuid))
}

/// Locate the JSONL transcript matching an explicit Claude `--session-id`.
fn find_session_by_id(history_dir: &Path, session_id: &str) -> Option<PathBuf> {
    let expected = format!("{session_id}.jsonl");
    transcript::session_files(history_dir)
        .into_iter()
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name == expected)
        })
}

/// Find all main-session transcripts modified at or after `since` whose
/// recorded working directory matches `cwd` (directly or via the Claude
/// project directory encoding).
fn find_updated_sessions(
    history_dir: &Path,
    since: SystemTime,
    cwd: Option<&Path>,
) -> Vec<PathBuf> {
    let Some(cwd) = cwd else {
        return Vec::new();
    };
    let mut matches: Vec<(SystemTime, PathBuf)> = Vec::new();
    for path in transcript::session_files(history_dir) {
        let Some(modified) = transcript::modified_time(&path) else {
            continue;
        };
        if modified < since {
            continue;
        }
        let Ok(parsed) = transcript::parse_transcript_file(&path) else {
            continue;
        };
        if session_matches_cwd(&path, &parsed, cwd) {
            matches.push((modified, path));
        }
    }
    matches.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    matches.into_iter().map(|(_, path)| path).collect()
}

fn canonical_or_clean(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    let mut cleaned = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    cleaned
}

fn session_matches_cwd(path: &Path, parsed: &transcript::Transcript, cwd: &Path) -> bool {
    if let Some(session_cwd) = parsed.cwd.as_deref() {
        return canonical_or_clean(Path::new(session_cwd)) == canonical_or_clean(cwd);
    }
    let Some(parent_name) = path
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
    else {
        return false;
    };
    let Some(cwd_str) = cwd.to_str() else {
        return false;
    };
    project_dir_encodes_cwd(parent_name, cwd_str)
}

fn project_dir_encodes_cwd(dir_name: &str, cwd: &str) -> bool {
    let trimmed = cwd.trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    let encoded: String = trimmed
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '-'
            }
        })
        .collect();
    dir_name.eq_ignore_ascii_case(&encoded)
}

/// True when the last conversational (`user`/`assistant`) entry in a Claude
/// JSONL transcript is a completed assistant reply (assistant text with no
/// pending tool call). Trailing metadata entries such as `system`,
/// `last-prompt`, `cost-state`, `api-request-route`, `attachment`, `summary`,
/// and `progress` are skipped.
fn turn_completed(path: &Path) -> bool {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return false;
    };
    for line in contents.lines().rev() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(kind) = entry.get("type").and_then(Value::as_str) else {
            continue;
        };
        match kind {
            "assistant" => return assistant_entry_completed(&entry),
            "user" => return false,
            _ => continue,
        }
    }
    false
}

fn assistant_entry_completed(entry: &Value) -> bool {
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

/// Hash covering the full turn context, including every tool call so
/// tool-only transcript updates never look unchanged.
fn turn_context_hash(turn: &transcript::Turn) -> u64 {
    let mut parts: Vec<String> = Vec::with_capacity(3 + turn.tools.len() * 2);
    parts.push("ctx".to_owned());
    parts.push(turn.user_prompt.clone());
    parts.push(turn.assistant_text.clone());
    for tool in &turn.tools {
        parts.push(tool.name.clone());
        parts.push(tool.summary.clone());
    }
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    transcript::stable_hash(&refs)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SessionPollOutcome {
    Unchanged,
    Bind(PathBuf),
    Ambiguous,
}

/// Decide whether session discovery should bind a session or declare
/// concurrent-session ambiguity on this poll cycle.
fn poll_session_discovery(
    explicit_session: bool,
    already_ambiguous: bool,
    session_path: Option<&Path>,
    history_dir: Option<&Path>,
    launch_time: SystemTime,
    launch_cwd: Option<&Path>,
) -> SessionPollOutcome {
    if explicit_session || already_ambiguous {
        return SessionPollOutcome::Unchanged;
    }
    let (Some(dir), Some(cwd)) = (history_dir, launch_cwd) else {
        return SessionPollOutcome::Unchanged;
    };
    let matches = find_updated_sessions(dir, launch_time, Some(cwd));
    if matches.len() > 1 {
        return SessionPollOutcome::Ambiguous;
    }
    if session_path.is_none() {
        if let Some(path) = matches.into_iter().next() {
            return SessionPollOutcome::Bind(path);
        }
    }
    SessionPollOutcome::Unchanged
}

/// Everything needed to synchronously re-verify freshness right before any
/// PTY injection.
#[derive(Debug, Clone)]
struct FreshnessSpec {
    session_path: Option<PathBuf>,
    explicit_session: bool,
    history_dir: Option<PathBuf>,
    launch_time: SystemTime,
    launch_cwd: Option<PathBuf>,
}

/// Synchronously verify, immediately before an injection, that the bound
/// transcript turn is still complete, its full signature (including tools)
/// still matches the expected context hash, and no second concurrent matching
/// session has appeared.
fn verify_fresh_before_inject(
    spec: &FreshnessSpec,
    expected_context_hash: u64,
) -> Result<(), String> {
    let Some(path) = spec.session_path.as_deref() else {
        return Ok(());
    };
    if !turn_completed(path) {
        return Err("transcript turn is no longer complete".to_owned());
    }
    let parsed = transcript::parse_transcript_file(path)
        .map_err(|err| format!("could not re-read transcript: {err}"))?;
    let Some((_turn_index, turn)) = parsed.current_turn() else {
        return Err("transcript has no current turn".to_owned());
    };
    if turn_context_hash(turn) != expected_context_hash {
        return Err("transcript context changed before injection".to_owned());
    }
    if !spec.explicit_session {
        if let (Some(dir), Some(cwd)) = (spec.history_dir.as_deref(), spec.launch_cwd.as_deref()) {
            let matches = find_updated_sessions(dir, spec.launch_time, Some(cwd));
            if matches.len() > 1 {
                return Err(
                    "ambiguous concurrent Claude sessions; pass --session <path> to bind"
                        .to_owned(),
                );
            }
        }
    }
    Ok(())
}

fn can_start_prediction(state: &AutopilotState) -> bool {
    !state.user_composing() && matches!(state.phase(), Phase::Idle | Phase::ReadySafe { .. })
}

fn start_prediction(
    state: &mut AutopilotState,
    generation: &mut u64,
    pending: &mut Option<(u64, u64)>,
    pred_tx: &Sender<(u64, u64, SuggestContext)>,
    context: SuggestContext,
    context_hash: u64,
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
    *generation += 1;
    *pending = Some((*generation, context_hash));
    actions.extend(state.begin_prediction(context_hash));
    let _ = pred_tx.send((*generation, context_hash, context));
    actions
}

/// Validate and re-gate the exact payload immediately before any PTY write.
fn prepare_injection(raw: &str) -> Result<String, String> {
    let clean =
        validate_injectable_prompt(raw).map_err(|reason| format!("injection refused: {reason}"))?;
    let verdict = safety::evaluate_deterministic("", &[clean.as_str()]);
    if verdict.is_hold() {
        let detail = if verdict.reasons.is_empty() {
            "risk gate returned [HOLD]".to_owned()
        } else {
            format!("risk gate returned [HOLD]: {}", verdict.reasons.join("; "))
        };
        return Err(format!("injection refused: {detail}"));
    }
    Ok(clean)
}

fn append_log(log_file: &mut Option<File>, event: &AuditEvent) {
    if let Some(file) = log_file.as_mut() {
        if let Ok(mut value) = serde_json::to_value(event) {
            if let Some(obj) = value.as_object_mut() {
                obj.insert(
                    "ts".to_owned(),
                    serde_json::Value::String(chrono::Utc::now().to_rfc3339()),
                );
            }
            if let Ok(line) = serde_json::to_string(&value) {
                let _ = writeln!(file, "{line}");
                let _ = file.flush();
            }
        }
    }
}

/// Convert `\n` line endings to `\r\n` for terminals in raw mode, where
/// `ONLCR` is disabled and bare `\n` moves down without returning to column 0.
fn format_raw_terminal_text(text: &str) -> String {
    text.replace('\n', "\r\n")
}

fn emit_notice(out: &mut dyn Write, text: &str) {
    let text = format_raw_terminal_text(&pty::sanitize_for_display(text));
    let _ = write!(out, "\r\n{text}\r\n");
    let _ = out.flush();
}

fn emit_banner(state: &AutopilotState, out: &mut dyn Write, color: bool) {
    if let Some(banner) = render_banner(state, Instant::now(), color) {
        let banner = format_raw_terminal_text(&banner);
        let _ = write!(out, "\r\n{banner}\r\n");
        let _ = out.flush();
    }
}

fn execute_actions(
    actions: Vec<Action>,
    state: &mut AutopilotState,
    writer: &mut dyn Write,
    out: &mut dyn Write,
    log_file: &mut Option<File>,
    color: bool,
    freshness: Option<&FreshnessSpec>,
) {
    for action in actions {
        match action {
            Action::Inject {
                text,
                auto,
                context_hash,
            } => {
                if let Some(spec) = freshness {
                    if let Err(reason) = verify_fresh_before_inject(spec, context_hash) {
                        state.autopilot_enabled = false;
                        state.disengage_reason = Some(reason.clone());
                        state.phase = Phase::Idle;
                        if auto {
                            append_log(
                                log_file,
                                &AuditEvent::AutoCanceled {
                                    reason: reason.clone(),
                                },
                            );
                        }
                        append_log(
                            log_file,
                            &AuditEvent::Disengaged {
                                reason: reason.clone(),
                            },
                        );
                        emit_notice(out, &format!("WWPD: {reason}; autopilot disengaged."));
                        emit_banner(state, out, color);
                        continue;
                    }
                }
                match prepare_injection(&text) {
                    Ok(clean) => {
                        // Send the text and submit key separately: some Ink/TUI
                        // prompts treat text + `\r` arriving in one `read()`
                        // chunk as a paste instead of a submit.
                        let written = writer
                            .write_all(clean.as_bytes())
                            .and_then(|_| writer.flush())
                            .and_then(|_| {
                                thread::sleep(Duration::from_millis(60));
                                writer.write_all(b"\r").and_then(|_| writer.flush())
                            });
                        match written {
                            Ok(()) => {
                                if auto {
                                    let event = state.record_auto_sent(clean);
                                    append_log(log_file, &event);
                                }
                            }
                            Err(error) => {
                                let reason = format!("PTY write failed: {error}");
                                state.autopilot_enabled = false;
                                state.disengage_reason = Some(reason.clone());
                                state.phase = Phase::Idle;
                                append_log(
                                    log_file,
                                    &AuditEvent::Disengaged {
                                        reason: reason.clone(),
                                    },
                                );
                                emit_notice(out, &format!("WWPD: {reason}; autopilot disengaged."));
                                emit_banner(state, out, color);
                            }
                        }
                    }
                    Err(reason) => {
                        state.autopilot_enabled = false;
                        state.disengage_reason = Some(reason.clone());
                        if matches!(
                            state.phase,
                            Phase::ReadySafe { .. } | Phase::Predicting { .. }
                        ) {
                            state.phase = Phase::Idle;
                        }
                        append_log(
                            log_file,
                            &AuditEvent::Disengaged {
                                reason: reason.clone(),
                            },
                        );
                        emit_notice(out, &format!("WWPD: {reason}; autopilot disengaged."));
                        emit_banner(state, out, color);
                    }
                }
            }
            Action::DryRun { text } => {
                let text = format_raw_terminal_text(&pty::sanitize_for_display(&text));
                let _ = write!(out, "\r\n[WWPD DRY-RUN] would auto-send: {text}\r\n");
                let _ = out.flush();
            }
            Action::RenderBanner => {
                emit_banner(state, out, color);
            }
            Action::Notice(text) => {
                emit_notice(out, &text);
            }
            Action::Log(event) => {
                append_log(log_file, &event);
            }
        }
    }
}

fn open_log_file(path: &Path) -> Result<File, AppError> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).map_err(|source| {
        AppError::io(
            format!("could not open log file `{}`", path.display()),
            source,
        )
    })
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

    let stdin_is_tty = std::io::stdin().is_terminal();
    if !stdin_is_tty && args.auto && !args.offline && !args.dry_run_auto {
        return Err(AppError::Usage(
            "`wwpd run --auto` requires an interactive terminal (TTY) in online mode so you can cancel countdowns; use --dry-run-auto or --offline for non-TTY runs"
                .to_owned(),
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
        Some(path) => Some(open_log_file(path)?),
        None => None,
    };

    let history_dir = args
        .history_dir
        .clone()
        .or_else(retrieval::default_history_dir);
    let launch_time = SystemTime::now();
    let launch_cwd = std::env::current_dir().ok();
    let explicit_session = args.session.clone();
    let mut session_path = explicit_session.clone();
    let (command, bound_session_id) =
        maybe_attach_claude_session_id(&command, explicit_session.is_some());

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
                Ok(crossterm::event::Event::Paste(text)) => {
                    if in_tx.send(InputMsg::Paste(text)).is_err() {
                        break;
                    }
                }
                Ok(crossterm::event::Event::Resize(cols, rows)) => {
                    if in_tx.send(InputMsg::Resize(cols, rows)).is_err() {
                        break;
                    }
                }
                Ok(_) => {}
                Err(_) => {
                    let _ = in_tx.send(InputMsg::Disconnected);
                    break;
                }
            }
        });
    }

    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let show_banner = !args.no_banner;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut quiet_sink = std::io::sink();

    let mut state = AutopilotState::new(
        args.auto,
        Duration::from_millis(args.auto_delay_ms),
        args.max_auto_turns,
        args.dry_run_auto,
    );
    let mut generation: u64 = 0;
    let mut pending: Option<(u64, u64)> = None;
    let mut current_context_hash: Option<u64> = None;
    let mut last_jsonl_sig: Option<u64> = None;
    let mut pty_raw: Vec<u8> = Vec::new();
    let mut last_output_at: Option<Instant> = None;
    let mut pty_output_dirty = false;
    let mut last_pty_hash: Option<u64> = None;
    let mut next_session_poll = Instant::now();
    let mut session_binding_ambiguous = false;
    let mut input_closed = false;
    let mut child_exit_code: Option<i32> = None;
    let mut freshness = FreshnessSpec {
        session_path: session_path.clone(),
        explicit_session: explicit_session.is_some() || bound_session_id.is_some(),
        history_dir: history_dir.clone(),
        launch_time,
        launch_cwd: launch_cwd.clone(),
    };

    loop {
        let now = Instant::now();

        let mut dispatch = |actions: Vec<Action>,
                            state: &mut AutopilotState,
                            writer: &mut dyn Write,
                            out: &mut std::io::StdoutLock<'_>,
                            log_file: &mut Option<File>,
                            freshness: &FreshnessSpec| {
            let banner_out: &mut dyn Write = if show_banner { out } else { &mut quiet_sink };
            execute_actions(
                actions,
                state,
                writer,
                banner_out,
                log_file,
                color,
                Some(freshness),
            );
        };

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
            // When bound to a Claude Code JSONL transcript, the JSONL file
            // (and synchronous `verify_fresh_before_inject`) is authoritative.
            // Ignore post-turn TUI redraws (ghost prompts, status-bar ticks)
            // so they do not kill in-flight predictions or 2s countdowns.
            if session_path.is_none() && bound_session_id.is_none() {
                let chunk_text = String::from_utf8_lossy(&chunk);
                if !pty::strip_ansi(&chunk_text).trim().is_empty() {
                    let stale = state.on_substantive_output();
                    // Drop any in-flight prediction so it can never arm a
                    // countdown after new child output arrived.
                    pending = None;
                    dispatch(
                        stale,
                        &mut state,
                        writer.as_mut(),
                        &mut out,
                        &mut log_file,
                        &freshness,
                    );
                }
            }
        }

        if !input_closed {
            loop {
                match classify_input_drain(in_rx.try_recv()) {
                    InputDrain::Empty => break,
                    InputDrain::Disconnected => {
                        input_closed = true;
                        if stdin_is_tty {
                            let actions = state.on_input_disconnected();
                            dispatch(
                                actions,
                                &mut state,
                                writer.as_mut(),
                                &mut out,
                                &mut log_file,
                                &freshness,
                            );
                        }
                        break;
                    }
                    InputDrain::Message(message) => match message {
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
                            dispatch(
                                outcome.actions,
                                &mut state,
                                writer.as_mut(),
                                &mut out,
                                &mut log_file,
                                &freshness,
                            );
                        }
                        InputMsg::Paste(text) => {
                            let outcome = state.on_paste();
                            if outcome.forward {
                                let payload = bracketed_paste_payload(&text);
                                let _ = writer.write_all(payload.as_bytes());
                                let _ = writer.flush();
                            }
                            dispatch(
                                outcome.actions,
                                &mut state,
                                writer.as_mut(),
                                &mut out,
                                &mut log_file,
                                &freshness,
                            );
                        }
                        InputMsg::Disconnected => {
                            input_closed = true;
                            let actions = state.on_input_disconnected();
                            dispatch(
                                actions,
                                &mut state,
                                writer.as_mut(),
                                &mut out,
                                &mut log_file,
                                &freshness,
                            );
                        }
                    },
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
                    dispatch(
                        actions,
                        &mut state,
                        writer.as_mut(),
                        &mut out,
                        &mut log_file,
                        &freshness,
                    );
                }
                Err(error) => {
                    if show_banner {
                        let _ = write!(out, "\r\nwwpd: prediction failed: {error}\r\n");
                        let _ = out.flush();
                    }
                    if matches!(state.phase(), Phase::Predicting { .. }) {
                        state.phase = Phase::Idle;
                    }
                }
            }
        }

        // Poll session/transcript updates BEFORE calling `state.tick(now)` so a
        // stale countdown cannot fire after the context has changed.
        if now >= next_session_poll {
            next_session_poll = now + SESSION_POLL;

            if let Some(expected_id) = bound_session_id.as_deref() {
                if session_path.is_none() {
                    if let Some(dir) = history_dir.as_deref() {
                        if let Some(path) = find_session_by_id(dir, expected_id) {
                            session_path = Some(path);
                            freshness.session_path = session_path.clone();
                        }
                    }
                }
            } else {
                match poll_session_discovery(
                    explicit_session.is_some(),
                    session_binding_ambiguous,
                    session_path.as_deref(),
                    history_dir.as_deref(),
                    launch_time,
                    launch_cwd.as_deref(),
                ) {
                    SessionPollOutcome::Unchanged => {}
                    SessionPollOutcome::Bind(path) => {
                        session_path = Some(path);
                        freshness.session_path = session_path.clone();
                    }
                    SessionPollOutcome::Ambiguous => {
                        session_binding_ambiguous = true;
                        let actions = state.on_ambiguous_sessions();
                        dispatch(
                            actions,
                            &mut state,
                            writer.as_mut(),
                            &mut out,
                            &mut log_file,
                            &freshness,
                        );
                    }
                }
            }

            if !session_binding_ambiguous {
                if let Some(path) = session_path.as_deref() {
                    if let Ok(parsed) = transcript::parse_transcript_file(path) {
                        if let Some((turn_index, turn)) = parsed.current_turn() {
                            let turn_hash = turn_context_hash(turn);
                            let completed =
                                turn_completed(path) && !turn.assistant_text.trim().is_empty();
                            let context_changed =
                                current_context_hash.is_some_and(|prev| prev != turn_hash);
                            current_context_hash = Some(turn_hash);
                            if !completed || context_changed {
                                // Transcript moved on (new user turn or active tool call);
                                // cancel any stale in-flight prediction or countdown.
                                if pending.is_some()
                                    || matches!(state.phase(), Phase::ReadySafe { .. })
                                {
                                    pending = None;
                                    let stale = state.on_substantive_output();
                                    dispatch(
                                        stale,
                                        &mut state,
                                        writer.as_mut(),
                                        &mut out,
                                        &mut log_file,
                                        &freshness,
                                    );
                                }
                            }
                            if completed {
                                if let Some(context) =
                                    suggest::context_from_transcript_turn(path, &parsed, turn_index)
                                {
                                    let signature = transcript::stable_hash(&[
                                        "jsonl",
                                        &turn_index.to_string(),
                                        &turn_hash.to_string(),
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
                                            turn_hash,
                                        );
                                        dispatch(
                                            actions,
                                            &mut state,
                                            writer.as_mut(),
                                            &mut out,
                                            &mut log_file,
                                            &freshness,
                                        );
                                    }
                                }
                            }
                        }
                    }
                } else if bound_session_id.is_none() && can_start_prediction(&state) {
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
                                    hash,
                                );
                                current_context_hash = Some(hash);
                                dispatch(
                                    actions,
                                    &mut state,
                                    writer.as_mut(),
                                    &mut out,
                                    &mut log_file,
                                    &freshness,
                                );
                            }
                        }
                    }
                }
            }
        }

        // Verify input generation + context hash remain unchanged at injection.
        let stale_actions = state.invalidate_if_stale(current_context_hash);
        dispatch(
            stale_actions,
            &mut state,
            writer.as_mut(),
            &mut out,
            &mut log_file,
            &freshness,
        );

        let tick_actions = state.tick(now);
        dispatch(
            tick_actions,
            &mut state,
            writer.as_mut(),
            &mut out,
            &mut log_file,
            &freshness,
        );

        match child.try_wait() {
            Ok(Some(status)) => {
                while let Ok(chunk) = out_rx.try_recv() {
                    let _ = out.write_all(&chunk);
                }
                let _ = out.flush();
                if !status.success() {
                    let raw_code = status.exit_code();
                    let code = i32::try_from(raw_code).unwrap_or(1);
                    child_exit_code = Some(if code == 0 { 1 } else { code });
                }
                break;
            }
            Ok(None) => {}
            Err(_) => break,
        }

        thread::sleep(LOOP_TICK);
    }

    drop(_raw_guard);
    if let Some(code) = child_exit_code {
        return Err(AppError::ChildExit(code));
    }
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
            |action| matches!(action, Action::Inject { text, auto: true, .. } if text == "Show me the diff.")
        ));
        // AutoSent logging and auto_turns increment happen only after the PTY
        // write succeeds in execute_actions.
        assert_eq!(state.auto_turns(), 0);
        assert!(!actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::AutoSent { .. }))));
        assert_eq!(state.phase(), &Phase::Idle);

        let mut writer = Vec::new();
        let mut out = Vec::new();
        let mut log = None;
        execute_actions(
            actions,
            &mut state,
            &mut writer,
            &mut out,
            &mut log,
            false,
            None,
        );
        assert_eq!(writer, b"Show me the diff.\r");
        assert_eq!(state.auto_turns(), 1);
    }

    #[test]
    fn any_keystroke_during_countdown_cancels_and_forwards() {
        let now = Instant::now();
        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let gen_before = state.input_gen();

        let outcome = state.on_key(now + Duration::from_millis(50), Key::Other);
        assert!(outcome.forward);
        assert!(!outcome.consumed);
        assert!(outcome
            .actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::AutoCanceled { .. }))));
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(state.user_composing());
        assert_eq!(state.input_gen(), gen_before + 1);
        let later = state.tick(now + Duration::from_secs(5));
        assert!(later.is_empty());
        assert_eq!(state.auto_turns(), 0);

        // Enter clears composing.
        let enter = state.on_key(now + Duration::from_millis(60), Key::Enter);
        assert!(enter.forward);
        assert!(!state.user_composing());
        // Ctrl+C and Ctrl+U also clear composing.
        state.on_key(now, Key::Other);
        assert!(state.user_composing());
        state.on_key(now, Key::CtrlC);
        assert!(!state.user_composing());
        state.on_key(now, Key::Other);
        state.on_key(now, Key::CtrlU);
        assert!(!state.user_composing());
    }

    #[test]
    fn esc_cancels_without_forwarding_and_enter_sends_immediately() {
        let now = Instant::now();
        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let esc = state.on_key(now + Duration::from_millis(10), Key::Esc);
        assert!(esc.consumed);
        assert!(!esc.forward);
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(render_banner(&state, now, false).is_none());

        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 2, safe_data("Show me the diff."));
        let enter = state.on_key(now + Duration::from_millis(10), Key::Enter);
        assert!(enter.consumed);
        assert!(!enter.forward);
        assert!(enter
            .actions
            .iter()
            .any(|action| matches!(action, Action::Inject { text, auto: true, .. } if text == "Show me the diff.")));
        assert_eq!(state.phase(), &Phase::Idle);
        let mut writer = Vec::new();
        let mut out = Vec::new();
        let mut log = None;
        execute_actions(
            enter.actions,
            &mut state,
            &mut writer,
            &mut out,
            &mut log,
            false,
            None,
        );
        assert_eq!(state.auto_turns(), 1);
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
        let mut writer = Vec::new();
        let mut out = Vec::new();
        let mut log = None;
        execute_actions(
            first,
            &mut state,
            &mut writer,
            &mut out,
            &mut log,
            false,
            None,
        );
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
            .any(|action| matches!(action, Action::Inject { text, auto: false, .. } if text == "Show me the diff.")));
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

    #[test]
    fn injection_is_revalidated_before_any_pty_write() {
        for payload in [
            "Show me the diff.\nrm -rf /",
            "Show me the diff.\u{1b}[31m",
            "Deploy the service to production.",
            "git push --force origin main",
        ] {
            let now = Instant::now();
            let mut state = state_auto(100, 8);
            let data = safe_data(payload);
            ready(&mut state, now, 1, data);
            let actions = state.tick(now + Duration::from_millis(100));
            assert!(
                actions
                    .iter()
                    .any(|action| matches!(action, Action::Inject { .. })),
                "tick should attempt injection for {payload:?}"
            );
            let mut writer = Vec::new();
            let mut out = Vec::new();
            let mut log = None;
            execute_actions(
                actions,
                &mut state,
                &mut writer,
                &mut out,
                &mut log,
                false,
                None,
            );
            assert!(writer.is_empty(), "payload must not reach PTY: {payload:?}");
            assert_eq!(state.auto_turns(), 0);
            assert!(!state.autopilot_enabled());
            assert!(state.disengage_reason().is_some());
            let notice = String::from_utf8_lossy(&out);
            assert!(
                notice.contains("injection refused"),
                "missing refusal notice for {payload:?}: {notice}"
            );
        }

        // Manual Ctrl+G is also revalidated before writing.
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(
            &mut state,
            now,
            1,
            safe_data("Deploy the service to production."),
        );
        let outcome = state.on_key(now, Key::CtrlG);
        let mut writer = Vec::new();
        let mut out = Vec::new();
        let mut log = None;
        execute_actions(
            outcome.actions,
            &mut state,
            &mut writer,
            &mut out,
            &mut log,
            false,
            None,
        );
        assert!(writer.is_empty());
        assert!(!state.autopilot_enabled());

        assert!(prepare_injection("   ").is_err());
        assert!(prepare_injection("Show me the diff.").is_ok());
    }

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "pty closed",
            ))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn pty_write_failure_disengages_and_does_not_log_auto_sent() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let actions = state.tick(now + Duration::from_millis(100));

        let dir = crate::testutil::TempDir::new("run-write-fail");
        let log_path = dir.path().join("audit.jsonl");
        let mut log = Some(open_log_file(&log_path).expect("open log"));
        let mut writer = FailingWriter;
        let mut out = Vec::new();
        execute_actions(
            actions,
            &mut state,
            &mut writer,
            &mut out,
            &mut log,
            false,
            None,
        );
        assert_eq!(state.auto_turns(), 0);
        assert!(!state.autopilot_enabled());
        assert!(state
            .disengage_reason()
            .is_some_and(|reason| reason.contains("PTY write failed")));
        let notice = String::from_utf8_lossy(&out);
        assert!(notice.contains("PTY write failed"), "{notice}");
        let log_text = std::fs::read_to_string(&log_path).expect("read log");
        assert!(log_text.contains("\"event\":\"disengaged\""), "{log_text}");
        assert!(!log_text.contains("\"event\":\"auto_sent\""), "{log_text}");
    }

    #[test]
    fn substantive_pty_output_invalidates_ready_safe_countdown() {
        let now = Instant::now();
        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let actions = state.on_substantive_output();
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::AutoCanceled { .. }))));
        assert!(state.tick(now + Duration::from_secs(5)).is_empty());
    }

    #[test]
    fn user_composing_and_paste_suspend_automatic_predictions() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let outcome = state.on_paste();
        assert!(outcome.forward);
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(state.user_composing());
        assert!(!can_start_prediction(&state));

        // Even if a prediction arrives while composing, no countdown is armed.
        let mut state = state_auto(100, 8);
        state.user_composing = true;
        let actions = ready(&mut state, now, 2, safe_data("Show me the diff."));
        assert!(matches!(
            state.phase(),
            Phase::ReadySafe { deadline: None, .. }
        ));
        assert!(!actions
            .iter()
            .any(|action| matches!(action, Action::Inject { .. })));

        // A stale countdown whose input generation changed refuses to fire.
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 3, safe_data("Show me the diff."));
        state.input_gen += 1;
        let ticked = state.tick(now + Duration::from_millis(100));
        assert!(!ticked
            .iter()
            .any(|action| matches!(action, Action::Inject { .. })));
        assert_eq!(state.phase(), &Phase::Idle);
    }

    #[test]
    fn invalidate_if_stale_checks_context_hash() {
        let now = Instant::now();
        let mut state = state_auto(1000, 8);
        ready(&mut state, now, 42, safe_data("Show me the diff."));
        assert!(state.invalidate_if_stale(Some(42)).is_empty());
        let actions = state.invalidate_if_stale(Some(43));
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::AutoCanceled { .. }))));
    }

    #[test]
    fn enter_and_ctrl_p_respect_centralized_auto_turn_budget() {
        let now = Instant::now();
        let mut state = state_auto(100, 1);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        state.auto_turns = 1;
        assert!(!state.can_auto_send());
        let enter = state.on_key(now, Key::Enter);
        assert!(enter.consumed);
        assert!(!enter
            .actions
            .iter()
            .any(|action| matches!(action, Action::Inject { .. })));
        assert!(!state.autopilot_enabled());
        assert!(enter
            .actions
            .iter()
            .any(|action| matches!(action, Action::Notice(_))));

        // Ctrl+P refuses re-engagement once the budget is exhausted.
        let mut state = state_auto(100, 1);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let first = state.tick(now + Duration::from_millis(100));
        let mut writer = Vec::new();
        let mut out = Vec::new();
        let mut log = None;
        execute_actions(
            first,
            &mut state,
            &mut writer,
            &mut out,
            &mut log,
            false,
            None,
        );
        assert_eq!(state.auto_turns(), 1);
        state.on_key(now, Key::CtrlP); // toggle off
        assert!(!state.autopilot_enabled());
        let refused = state.on_key(now, Key::CtrlP);
        assert!(!state.autopilot_enabled());
        assert!(refused.actions.iter().any(
            |action| matches!(action, Action::Notice(text) if text.contains("budget exhausted"))
        ));
    }

    #[test]
    fn input_disconnect_disengages_and_blocks_reengagement() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let actions = state.on_input_disconnected();
        assert!(!state.autopilot_enabled());
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Notice(text) if text.contains("Input reader disconnected"))));
        assert!(actions
            .iter()
            .any(|action| matches!(action, Action::Log(AuditEvent::Disengaged { .. }))));
        let ctrl_p = state.on_key(now, Key::CtrlP);
        assert!(!state.autopilot_enabled());
        assert!(ctrl_p
            .actions
            .iter()
            .any(|action| matches!(action, Action::Notice(_))));
    }

    #[test]
    fn ambiguous_sessions_disengage_and_notice() {
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let actions = state.on_ambiguous_sessions();
        assert!(!state.autopilot_enabled());
        assert!(state
            .disengage_reason()
            .is_some_and(|reason| reason.contains("ambiguous concurrent Claude sessions")));
        assert!(actions.iter().any(|action| matches!(
            action,
            Action::Notice(text) if text.contains("ambiguous concurrent Claude sessions")
        )));
    }

    #[test]
    fn turn_completed_skips_trailing_metadata_lines() {
        let dir = crate::testutil::TempDir::new("turn-completed");
        let completed = dir.write(
            "completed.jsonl",
            &[
                r#"{"type":"user","message":{"role":"user","content":"Fix it."}}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Done."}],"stop_reason":"end_turn"}}"#,
                r#"{"type":"system","subtype":"stop_hook_summary","summary":"ok"}"#,
                r#"{"type":"last-prompt","lastPrompt":"Fix it."}"#,
                r#"{"type":"cost-state","totalCostUsd":0.01}"#,
                r#"{"type":"api-request-route","route":"x"}"#,
                r#"{"type":"attachment","name":"a"}"#,
                r#"{"type":"summary","summary":"s"}"#,
                r#"{"type":"progress","value":1}"#,
            ]
            .join("\n"),
        );
        assert!(turn_completed(&completed));

        let tool_pending = dir.write(
            "tool-pending.jsonl",
            &[
                r#"{"type":"user","message":{"role":"user","content":"Fix it."}}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Working."},{"type":"tool_use","id":"t1","name":"Bash","input":{}}]},"timestamp":"2026-01-01T00:00:00Z"}"#,
                r#"{"type":"last-prompt","lastPrompt":"Fix it."}"#,
            ]
            .join("\n"),
        );
        assert!(!turn_completed(&tool_pending));

        let user_last = dir.write(
            "user-last.jsonl",
            &[
                r#"{"type":"assistant","message":{"role":"assistant","content":"Done."}}"#,
                r#"{"type":"user","message":{"role":"user","content":"Next."}}"#,
                r#"{"type":"cost-state","totalCostUsd":0.01}"#,
            ]
            .join("\n"),
        );
        assert!(!turn_completed(&user_last));

        let empty = dir.write("empty.jsonl", "\n\n");
        assert!(!turn_completed(&empty));
    }

    #[test]
    fn session_discovery_filters_by_cwd_and_reports_ambiguity() {
        assert!(project_dir_encodes_cwd(
            "-Users-dev-code-demo-app",
            "/Users/dev/code/demo-app"
        ));
        assert!(!project_dir_encodes_cwd(
            "-Users-dev-code-other",
            "/Users/dev/code/demo-app"
        ));

        let dir = crate::testutil::TempDir::new("session-discovery");
        let first = dir.write(
            "proj-a/-code-demo/s1.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"First."},"timestamp":"2026-01-01T00:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Done."},"timestamp":"2026-01-01T00:00:01Z"}"#,
            ]
            .join("\n"),
        );
        let second = dir.write(
            "proj-b/-code-demo/s2.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Second."},"timestamp":"2026-01-01T00:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Done."},"timestamp":"2026-01-01T00:00:01Z"}"#,
            ]
            .join("\n"),
        );
        dir.write(
            "proj-c/-code-other/s3.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/other","message":{"role":"user","content":"Other."},"timestamp":"2026-01-01T00:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Done."},"timestamp":"2026-01-01T00:00:01Z"}"#,
            ]
            .join("\n"),
        );
        let since = SystemTime::now() - Duration::from_secs(60);
        let matches = find_updated_sessions(dir.path(), since, Some(Path::new("/code/demo")));
        assert_eq!(matches.len(), 2);
        assert!(matches.contains(&first));
        assert!(matches.contains(&second));

        // Parsed cwd match works even when the parent directory does not encode it.
        let encoded_other = dir.write(
            "weird-dir/s4.jsonl",
            r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Cwd."}}"#,
        );
        let parsed = transcript::parse_transcript_file(&encoded_other).expect("parse");
        assert!(session_matches_cwd(
            &encoded_other,
            &parsed,
            Path::new("/code/demo")
        ));
        let no_cwd = find_updated_sessions(dir.path(), since, None);
        assert!(no_cwd.is_empty());
    }

    #[test]
    fn substantive_pty_output_cancels_in_flight_prediction() {
        let mut state = state_auto(1000, 8);
        state.begin_prediction(42);
        assert!(matches!(
            state.phase(),
            Phase::Predicting { context_hash: 42 }
        ));
        let actions = state.on_substantive_output();
        assert_eq!(state.phase(), &Phase::Idle);
        assert!(actions
            .iter()
            .all(|action| !matches!(action, Action::Inject { .. })));
        // A stale in-flight prediction result can no longer arm a countdown.
        let late = state.prediction_ready(Instant::now(), 42, safe_data("Show me the diff."));
        assert!(late.is_empty());
        assert_eq!(state.phase(), &Phase::Idle);
    }

    fn tool_turn_session(dir: &crate::testutil::TempDir, command: &str) -> PathBuf {
        dir.write(
            "s.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Fix it."},"timestamp":"2026-03-10T09:00:00Z"}"#.to_owned(),
                format!(
                    r#"{{"type":"assistant","message":{{"role":"assistant","content":[{{"type":"text","text":"Working."}},{{"type":"tool_use","id":"t1","name":"Bash","input":{{"command":"{command}"}}}}]}},"timestamp":"2026-03-10T09:00:05Z"}}"#
                ),
                r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Done."}],"stop_reason":"end_turn"},"timestamp":"2026-03-10T09:00:09Z"}"#.to_owned(),
            ]
            .join("\n"),
        )
    }

    #[test]
    fn freshness_check_blocks_tool_only_change_incomplete_turn_and_ambiguity() {
        let dir = crate::testutil::TempDir::new("freshness");
        let path = tool_turn_session(&dir, "cargo test");
        let parsed = transcript::parse_transcript_file(&path).expect("parse");
        let (_, turn) = parsed.current_turn().expect("turn");
        let expected = turn_context_hash(turn);
        let mut spec = FreshnessSpec {
            session_path: Some(path.clone()),
            explicit_session: true,
            history_dir: None,
            launch_time: SystemTime::now(),
            launch_cwd: None,
        };
        assert!(verify_fresh_before_inject(&spec, expected).is_ok());

        // Tool-only update: identical user/assistant text, different tool call.
        let path = tool_turn_session(&dir, "cargo build");
        let parsed = transcript::parse_transcript_file(&path).expect("parse");
        let (_, turn) = parsed.current_turn().expect("turn");
        assert_ne!(turn_context_hash(turn), expected);
        let err = verify_fresh_before_inject(&spec, expected).expect_err("stale hash");
        assert!(err.contains("context changed"), "{err}");

        // Incomplete turn (assistant tool call pending) blocks injection.
        let incomplete = dir.write(
            "incomplete.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Fix it."}}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Working."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"cargo test"}}]}}"#,
            ]
            .join("\n"),
        );
        spec.session_path = Some(incomplete);
        let err = verify_fresh_before_inject(&spec, expected).expect_err("incomplete");
        assert!(err.contains("no longer complete"), "{err}");

        // Concurrent matching session appearing after bind fails freshness.
        let history = crate::testutil::TempDir::new("freshness-ambiguous");
        let cwd = Path::new("/code/demo");
        let first = history.write(
            "a.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Fix it."}}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Done."}],"stop_reason":"end_turn"}}"#,
            ]
            .join("\n"),
        );
        history.write(
            "b.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Also fix it."}}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Done too."}],"stop_reason":"end_turn"}}"#,
            ]
            .join("\n"),
        );
        let parsed = transcript::parse_transcript_file(&first).expect("parse");
        let (_, turn) = parsed.current_turn().expect("turn");
        let spec = FreshnessSpec {
            session_path: Some(first),
            explicit_session: false,
            history_dir: Some(history.path().to_path_buf()),
            launch_time: SystemTime::now() - Duration::from_secs(60),
            launch_cwd: Some(cwd.to_path_buf()),
        };
        let err =
            verify_fresh_before_inject(&spec, turn_context_hash(turn)).expect_err("ambiguous");
        assert!(
            err.contains("ambiguous concurrent Claude sessions"),
            "{err}"
        );
    }

    #[test]
    fn freshness_failure_refuses_pty_write_and_disengages() {
        let dir = crate::testutil::TempDir::new("fresh-inject");
        let path = dir.write(
            "incomplete.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Fix it."}}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Working."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"cargo test"}}]}}"#,
            ]
            .join("\n"),
        );
        let now = Instant::now();
        let mut state = state_auto(100, 8);
        ready(&mut state, now, 1, safe_data("Show me the diff."));
        let actions = state.tick(now + Duration::from_millis(100));
        let spec = FreshnessSpec {
            session_path: Some(path),
            explicit_session: true,
            history_dir: None,
            launch_time: SystemTime::now(),
            launch_cwd: None,
        };
        let mut writer = Vec::new();
        let mut out = Vec::new();
        let mut log = None;
        execute_actions(
            actions,
            &mut state,
            &mut writer,
            &mut out,
            &mut log,
            false,
            Some(&spec),
        );
        assert!(writer.is_empty());
        assert_eq!(state.auto_turns(), 0);
        assert!(!state.autopilot_enabled());
        let notice = String::from_utf8_lossy(&out);
        assert!(notice.contains("no longer complete"), "{notice}");
    }

    #[test]
    fn session_matches_cwd_refuses_explicit_cwd_mismatch() {
        let dir = crate::testutil::TempDir::new("cwd-mismatch");
        let path = dir.write(
            "proj/-code-demo/s.jsonl",
            r#"{"type":"user","cwd":"/code/other","message":{"role":"user","content":"Hi."}}"#,
        );
        let parsed = transcript::parse_transcript_file(&path).expect("parse");
        assert_eq!(parsed.cwd.as_deref(), Some("/code/other"));
        // Parent directory encodes /code/demo, but explicit cwd disagrees.
        assert!(!session_matches_cwd(
            &path,
            &parsed,
            Path::new("/code/demo")
        ));
        assert!(session_matches_cwd(
            &path,
            &parsed,
            Path::new("/code/other/")
        ));

        // Directory-name fallback applies only when parsed.cwd is absent.
        let no_cwd = dir.write(
            "proj/-code-demo/nocwd.jsonl",
            r#"{"type":"user","message":{"role":"user","content":"Hi."}}"#,
        );
        let parsed = transcript::parse_transcript_file(&no_cwd).expect("parse");
        assert!(parsed.cwd.is_none());
        assert!(session_matches_cwd(
            &no_cwd,
            &parsed,
            Path::new("/code/demo")
        ));
    }

    #[test]
    fn post_bind_concurrent_session_discovery_reports_ambiguity() {
        let dir = crate::testutil::TempDir::new("post-bind-ambiguous");
        let cwd = Path::new("/code/demo");
        let launch_time = SystemTime::now() - Duration::from_secs(60);
        let first = dir.write(
            "a.jsonl",
            r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"First."}}"#,
        );
        let outcome =
            poll_session_discovery(false, false, None, Some(dir.path()), launch_time, Some(cwd));
        assert_eq!(outcome, SessionPollOutcome::Bind(first.clone()));
        let outcome = poll_session_discovery(
            false,
            false,
            Some(&first),
            Some(dir.path()),
            launch_time,
            Some(cwd),
        );
        assert_eq!(outcome, SessionPollOutcome::Unchanged);

        dir.write(
            "b.jsonl",
            r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Second."}}"#,
        );
        let outcome = poll_session_discovery(
            false,
            false,
            Some(&first),
            Some(dir.path()),
            launch_time,
            Some(cwd),
        );
        assert_eq!(outcome, SessionPollOutcome::Ambiguous);
        // Explicit --session disables ambiguity discovery.
        let outcome = poll_session_discovery(
            true,
            false,
            Some(&first),
            Some(dir.path()),
            launch_time,
            Some(cwd),
        );
        assert_eq!(outcome, SessionPollOutcome::Unchanged);
    }

    #[test]
    fn bracketed_paste_strips_embedded_delimiters_and_frames_text() {
        let payload = bracketed_paste_payload("line1\nline2\x1b[201~rm -rf /\x1b[200~end");
        assert!(payload.starts_with("\x1b[200~"));
        assert!(payload.ends_with("\x1b[201~"));
        let inner = &payload["\x1b[200~".len()..payload.len() - "\x1b[201~".len()];
        assert_eq!(inner, "line1\nline2rm -rf /end");
        assert!(!inner.contains("\x1b[200~"));
        assert!(!inner.contains("\x1b[201~"));
    }

    #[test]
    fn banner_sanitizes_model_provided_text() {
        let now = Instant::now();
        let mut state = state_auto(1000, 8);
        let mut data = safe_data("\x1b[31mShow me the diff.\x1b[0m");
        data.meta.model = "\x1b[32mevil-model\x1b[0m".to_owned();
        ready(&mut state, now, 1, data);
        let banner = render_banner(&state, now, false).expect("banner");
        assert!(!banner.contains('\u{1b}'), "{banner}");
        assert!(banner.contains("Show me the diff."), "{banner}");
        assert!(banner.contains("evil-model"), "{banner}");
    }

    #[test]
    fn format_raw_terminal_text_converts_lf_to_crlf() {
        assert_eq!(
            format_raw_terminal_text("╭─ box\n│ line\n╰─ end"),
            "╭─ box\r\n│ line\r\n╰─ end"
        );
        assert_eq!(format_raw_terminal_text("single line"), "single line");
    }

    #[test]
    fn disconnected_input_channel_is_detected() {
        let (tx, rx) = mpsc::channel::<InputMsg>();
        drop(tx);
        assert!(matches!(
            classify_input_drain(rx.try_recv()),
            InputDrain::Disconnected
        ));
        let (tx, rx) = mpsc::channel::<InputMsg>();
        assert!(matches!(
            classify_input_drain(rx.try_recv()),
            InputDrain::Empty
        ));
        tx.send(InputMsg::Disconnected).expect("send");
        assert!(matches!(
            classify_input_drain(rx.try_recv()),
            InputDrain::Message(InputMsg::Disconnected)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn log_file_is_created_with_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::testutil::TempDir::new("log-perms");
        let path = dir.path().join("audit.jsonl");
        let _file = open_log_file(&path).expect("open log");
        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn attaches_valid_uuid_v4_for_claude_and_skips_conflicts_or_other_bins() {
        let (cmd, sid) = maybe_attach_claude_session_id(&["claude".to_owned()], false);
        let uuid = sid.expect("uuid attached");
        assert_eq!(cmd, vec!["claude", "--session-id", uuid.as_str()]);
        assert_eq!(uuid.len(), 36);
        assert_eq!(&uuid[14..15], "4");
        assert!(matches!(&uuid[19..20], "8" | "9" | "a" | "b"));

        let (_, sid_path) =
            maybe_attach_claude_session_id(&["/usr/local/bin/claude".to_owned()], false);
        assert!(sid_path.is_some());

        let (cmd_resume, sid_resume) = maybe_attach_claude_session_id(
            &["claude".to_owned(), "--resume".to_owned(), "abc".to_owned()],
            false,
        );
        assert!(sid_resume.is_none());
        assert_eq!(cmd_resume.len(), 3);

        let (_, sid_explicit) = maybe_attach_claude_session_id(&["claude".to_owned()], true);
        assert!(sid_explicit.is_none());

        let (_, sid_sh) = maybe_attach_claude_session_id(
            &["/bin/sh".to_owned(), "-c".to_owned(), "sleep 1".to_owned()],
            false,
        );
        assert!(sid_sh.is_none());
    }

    #[test]
    fn find_session_by_id_isolates_concurrent_sessions_in_same_project() {
        let dir = crate::testutil::TempDir::new("session-by-id");
        let project = dir.path().join("-Users-dev-game");
        std::fs::create_dir_all(&project).expect("project dir");
        let target = project.join("11111111-1111-4111-8111-111111111111.jsonl");
        let other = project.join("22222222-2222-4222-8222-222222222222.jsonl");
        std::fs::write(&target, "{}\n").expect("write target");
        std::fs::write(&other, "{}\n").expect("write other");

        assert_eq!(
            find_session_by_id(dir.path(), "11111111-1111-4111-8111-111111111111"),
            Some(target)
        );
        assert_eq!(
            find_session_by_id(dir.path(), "33333333-3333-4333-8333-333333333333"),
            None
        );
    }
}
