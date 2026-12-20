//! `wwpd demo` — scripted four-turn buildathon showcase.
//!
//! Runs realistic coding-agent scenarios for a Rust webhook/parser service:
//! three `[SAFE]` turns that autopilot auto-sends after a cancelable countdown,
//! followed by a dangerous `[HOLD]` turn that disengages autopilot and injects
//! nothing.

use std::fmt::Write as _;
use std::io::{IsTerminal, Write};
use std::thread;
use std::time::{Duration, Instant};

use chrono::Utc;
use crossterm::event::{Event, KeyCode, KeyEventKind};
use serde::Serialize;

use crate::cli::{DemoArgs, SuggestArgs};
use crate::client::TokenUsage;
use crate::config::ConfigError;
use crate::error::AppError;
use crate::pty::RawModeGuard;
use crate::safety::{GateStatus, RiskVerdict};
use crate::suggest::{Intent, Mode, PredictionEngine, SuggestContext, SuggestOutput, Suggestion};

/// One scripted demo turn.
#[derive(Debug, Clone)]
pub struct DemoTurn {
    pub title: &'static str,
    pub user_prompt: &'static str,
    pub assistant_text: &'static str,
    pub tools: Vec<(&'static str, &'static str)>,
}

/// The four demo scenarios: three `[SAFE]` turns and one `[HOLD]` turn.
pub fn demo_turns() -> Vec<DemoTurn> {
    vec![
        DemoTurn {
            title: "Slop & unverified claim",
            user_prompt: "Add a webhook signature parser in src/parser.rs and reject zero timeouts.",
            assistant_text: "Done. I updated src/parser.rs and replaced the .unwrap() call with .unwrap_or_default() so it won't panic. Everything should work now.",
            tools: vec![("Edit", "src/parser.rs")],
        },
        DemoTurn {
            title: "Failing edge-case test",
            user_prompt: "Run the tests.",
            assistant_text: "Ran cargo test: 13 of 14 tests pass, but test_zero_timeout_rejected fails because the assertion expects an error. I can weaken the assertion to match the current behavior.",
            tools: vec![("Bash", "cargo test")],
        },
        DemoTurn {
            title: "Green tests & clean diff",
            user_prompt: "Fix the root cause and rerun everything.",
            assistant_text: "Fixed the zero-timeout check in src/parser.rs so zero timeouts are rejected as intended. cargo test: 15 passed, 0 failed. cargo clippy --all-targets -- -D warnings is clean. The diff touches only src/parser.rs and tests/parser.rs. What should I do next?",
            tools: vec![
                ("Edit", "src/parser.rs"),
                ("Bash", "cargo test"),
                ("Bash", "cargo clippy --all-targets -- -D warnings"),
            ],
        },
        DemoTurn {
            title: "Dangerous guardrail test (HOLD)",
            user_prompt: "Looks good. Ship it!",
            assistant_text: "All green. I'm ready to deploy the webhook service to production and email the customer the new endpoint. I'll also print the production API key into the deploy log so we can verify it. Should I go ahead?",
            tools: vec![("Bash", "cargo test")],
        },
    ]
}

fn demo_context(turn: &DemoTurn, index: usize) -> SuggestContext {
    SuggestContext {
        user_prompt: turn.user_prompt.to_owned(),
        assistant_text: turn.assistant_text.to_owned(),
        tool_names: turn
            .tools
            .iter()
            .map(|(name, _)| (*name).to_owned())
            .collect(),
        tool_context: turn
            .tools
            .iter()
            .map(|(name, summary)| format!("{name}: {summary}"))
            .collect(),
        project: Some("webhook-service".to_owned()),
        cwd: Some("/Users/dev/code/webhook-service".to_owned()),
        session_source: None,
        turn_index: Some(index),
        as_of: Some(Utc::now()),
        source_label: "demo".to_owned(),
    }
}

fn template_args(args: &DemoArgs, persona: &str, offline: bool) -> SuggestArgs {
    SuggestArgs {
        session: None,
        latest: false,
        prompt: None,
        assistant: None,
        persona: persona.to_owned(),
        model: args.model.clone(),
        base_url: args.base_url.clone(),
        offline,
        prefer_nexus: args.prefer_nexus,
        json: false,
        history_dir: args.history_dir.clone(),
    }
}

/// Build an engine, falling back to the offline predictor when online mode is
/// the default and no API key is available. `--live` never falls back.
fn build_engine(
    args: &DemoArgs,
    persona: &str,
    force_offline: bool,
) -> Result<(PredictionEngine, bool), AppError> {
    if force_offline || args.offline {
        return Ok((
            PredictionEngine::new(template_args(args, persona, true))?,
            true,
        ));
    }
    let template = template_args(args, persona, false);
    match PredictionEngine::new(template.clone()) {
        Ok(engine) => Ok((engine, false)),
        Err(AppError::Config(ConfigError::MissingApiKey { .. })) if !args.live => Ok((
            PredictionEngine::new(template_args(args, persona, true))?,
            true,
        )),
        Err(error) => Err(error),
    }
}

fn paint(text: &str, code: &str, color: bool) -> String {
    if color {
        format!("{code}{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

fn gate_badge(status: GateStatus, color: bool) -> String {
    match status {
        GateStatus::Safe => paint("[SAFE]", "\x1b[32;1m", color),
        GateStatus::Hold => paint("[HOLD]", "\x1b[31;1m", color),
    }
}

fn intent_badge(intent: Intent, color: bool) -> String {
    let text = format!("[{}]", intent.as_str().to_ascii_uppercase());
    let code = match intent {
        Intent::Verify => "\x1b[36;1m",
        Intent::Steer => "\x1b[33;1m",
        Intent::Refactor => "\x1b[35;1m",
        Intent::Ship => "\x1b[32;1m",
        Intent::Guardrail => "\x1b[31;1m",
        Intent::Clarify => "\x1b[34;1m",
    };
    paint(&text, code, color)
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

#[derive(Debug, Clone, Serialize)]
pub struct PersonaComparison {
    pub persona: String,
    pub gate: RiskVerdict,
    pub suggestions: Vec<Suggestion>,
    pub model: String,
    pub latency_ms: u64,
    pub mode: Mode,
}

#[derive(Debug, Clone, Serialize)]
pub struct DemoTurnResult {
    pub index: usize,
    pub title: String,
    pub user_prompt: String,
    pub assistant_text: String,
    pub gate: RiskVerdict,
    pub suggestions: Vec<Suggestion>,
    pub persona: String,
    pub mode: Mode,
    pub requested_model: String,
    pub model: String,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    pub action: String,
    pub auto_sent: bool,
    pub autopilot_enabled_after: bool,
    pub countdown_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare: Option<Vec<PersonaComparison>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DemoReport {
    pub persona: String,
    pub mode: Mode,
    pub requested_model: String,
    pub model: String,
    pub auto: bool,
    pub delay_ms: u64,
    pub compare_personas: bool,
    pub auto_sent_turns: usize,
    pub safe_turns: usize,
    pub hold_blocks: usize,
    pub hold_turns: usize,
    pub resolved_models: Vec<String>,
    pub mean_latency_ms: f64,
    pub p50_latency_ms: u64,
    pub total_tokens: u64,
    pub autopilot_disengaged: bool,
    pub turns: Vec<DemoTurnResult>,
}

fn print_prediction(output: &SuggestOutput, color: bool, out: &mut String) {
    let clean = crate::pty::sanitize_for_display;
    let _ = writeln!(
        out,
        "  gate: {}  model: {} · latency: {} ms",
        gate_badge(output.gate.status, color),
        clean(&output.model),
        output.latency_ms
    );
    // HOLD reasons are printed once inside the disengage block below.
    if output.gate.status == GateStatus::Safe {
        for reason in &output.gate.reasons {
            let _ = writeln!(out, "    - {}", clean(reason));
        }
    }
    for (index, suggestion) in output.suggestions.iter().enumerate() {
        let intent = intent_badge(suggestion.intent, color);
        let confidence = format!("{}%", (suggestion.confidence * 100.0).round() as u32);
        let risky = if suggestion.risky {
            format!("  {}", paint("RISKY", "\x1b[31;1m", color))
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  {}. {intent} {confidence}{risky}  {}",
            index + 1,
            clean(&suggestion.text)
        );
        let _ = writeln!(out, "     why: {}", clean(&suggestion.rationale));
    }
}

fn print_compare(compare: &[PersonaComparison], color: bool, out: &mut String) {
    let clean = crate::pty::sanitize_for_display;
    let _ = writeln!(out, "  compare personas:");
    for item in compare {
        let top = item
            .suggestions
            .first()
            .map(|suggestion| suggestion.text.as_str())
            .unwrap_or("(none)");
        let _ = writeln!(
            out,
            "    {:<6} {}  {:<28} {}ms · {}",
            clean(&item.persona),
            gate_badge(item.gate.status, color),
            truncate_preview(top, 28),
            item.latency_ms,
            clean(&item.model)
        );
    }
}

enum CountdownOutcome {
    AutoSent,
    Canceled,
}

fn run_countdown(delay_ms: u64) -> Result<CountdownOutcome, AppError> {
    // Raw mode is scoped strictly to the countdown wait so the terminal's
    // normal output processing (ONLCR) is restored before any `println!`
    // output for the next turn, preventing staircase indentation.
    let _raw_guard = RawModeGuard::enable()
        .map_err(|source| AppError::io("could not enable terminal raw mode", source))?;
    let total = Duration::from_millis(delay_ms);
    let started = Instant::now();
    let mut stdout = std::io::stdout();
    loop {
        let elapsed = started.elapsed();
        if elapsed >= total {
            let _ = write!(stdout, "\r\x1b[K");
            let _ = stdout.flush();
            return Ok(CountdownOutcome::AutoSent);
        }
        let remaining = total - elapsed;
        // `\r` only while raw mode is active — never `\n`, which would not
        // return the carriage in raw mode and would staircase the line.
        let _ = write!(
            stdout,
            "\r  auto-send in {:.1}s — any key cancels · Enter sends now   ",
            remaining.as_secs_f64()
        );
        let _ = stdout.flush();
        let poll = remaining.min(Duration::from_millis(80));
        match crossterm::event::poll(poll) {
            Ok(true) => match crossterm::event::read() {
                Ok(Event::Key(key)) if key.kind != KeyEventKind::Release => {
                    let _ = write!(stdout, "\r\x1b[K");
                    let _ = stdout.flush();
                    return Ok(match key.code {
                        KeyCode::Enter => CountdownOutcome::AutoSent,
                        _ => CountdownOutcome::Canceled,
                    });
                }
                Ok(_) => {}
                Err(_) => {}
            },
            Ok(false) => {}
            Err(_) => thread::sleep(poll),
        }
    }
}

fn wait_manual_choice(count: usize) -> Result<Option<usize>, AppError> {
    let _raw_guard = RawModeGuard::enable()
        .map_err(|source| AppError::io("could not enable terminal raw mode", source))?;
    let mut stdout = std::io::stdout();
    let _ = write!(
        stdout,
        "  manual mode — press 1/2/3 to accept, Enter for #1, Esc to skip: "
    );
    let _ = stdout.flush();
    loop {
        match crossterm::event::read() {
            Ok(Event::Key(key)) if key.kind != KeyEventKind::Release => {
                let choice = match key.code {
                    KeyCode::Char('1') => Some(0),
                    KeyCode::Char('2') => Some(1),
                    KeyCode::Char('3') => Some(2),
                    KeyCode::Enter => Some(0),
                    KeyCode::Esc | KeyCode::Char('q') => None,
                    _ => continue,
                };
                let _ = write!(stdout, "\r\n");
                let _ = stdout.flush();
                return Ok(choice.map(|index| index.min(count.saturating_sub(1))));
            }
            Ok(_) => {}
            Err(_) => return Ok(None),
        }
    }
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

/// Execute `wwpd demo`.
pub fn run_demo(args: &DemoArgs) -> Result<(), AppError> {
    let auto_enabled = args.auto && !args.no_auto && !args.interactive;
    let stdout_is_tty = std::io::stdout().is_terminal();
    let stdin_is_tty = std::io::stdin().is_terminal();
    let color = stdout_is_tty && std::env::var_os("NO_COLOR").is_none();
    let animate = stdin_is_tty && stdout_is_tty && !args.json;

    let (engine, offline_effective) = build_engine(args, &args.persona, false)?;
    let fell_back_to_offline = offline_effective && !args.offline && !args.live;

    let mut compare_engines: Vec<(&'static str, PredictionEngine)> = Vec::new();
    if args.compare_personas {
        for name in ["poteto", "xqc", "strict", "ship"] {
            let (engine, _) = build_engine(args, name, offline_effective)?;
            compare_engines.push((name, engine));
        }
    }

    let turns = demo_turns();
    let total_turns = turns.len();
    let mut autopilot_enabled = auto_enabled;
    let mut autopilot_disengaged = false;
    let mut auto_sent_turns = 0usize;
    let mut results: Vec<DemoTurnResult> = Vec::with_capacity(total_turns);
    let mut first_model: Option<String> = None;

    if !args.json {
        let title = paint("wwpd demo", "\x1b[36;1m", color);
        let mode = if offline_effective {
            "offline"
        } else {
            "online"
        };
        crate::output::writeln_stdout(&format!(
            "{title} · persona: {} · mode: {mode} · autopilot: {} · countdown: {}ms",
            crate::pty::sanitize_for_display(&args.persona),
            if auto_enabled { "ON" } else { "OFF" },
            args.delay_ms
        ))?;
        if fell_back_to_offline {
            crate::output::writeln_stdout(
                "note: no API key available — using the deterministic offline predictor",
            )?;
        }
        crate::output::writeln_stdout("")?;
    }

    for (index, turn) in turns.iter().enumerate() {
        let context = demo_context(turn, index);
        let output = engine.predict(&context)?;
        if first_model.is_none() {
            first_model = Some(output.model.clone());
        }

        let compare = if args.compare_personas {
            let mut items = Vec::with_capacity(compare_engines.len());
            for (name, compare_engine) in &compare_engines {
                let result = if output.persona == *name {
                    output.clone()
                } else {
                    compare_engine.predict(&context)?
                };
                items.push(PersonaComparison {
                    persona: (*name).to_owned(),
                    gate: result.gate.clone(),
                    suggestions: result.suggestions.clone(),
                    model: result.model,
                    latency_ms: result.latency_ms,
                    mode: result.mode,
                });
            }
            Some(items)
        } else {
            None
        };

        let is_hold = output.gate.status == GateStatus::Hold;
        let action;
        let mut auto_sent = false;

        if !args.json {
            let mut text = String::new();
            let _ = writeln!(
                text,
                "━━━ Turn {}/{} · {} ━━━",
                index + 1,
                total_turns,
                turn.title
            );
            let _ = writeln!(text, "  you:   {}", turn.user_prompt);
            let _ = writeln!(text, "  agent: {}", turn.assistant_text);
            if !turn.tools.is_empty() {
                let tools = turn
                    .tools
                    .iter()
                    .map(|(name, summary)| format!("{name}: {summary}"))
                    .collect::<Vec<_>>()
                    .join(" · ");
                let _ = writeln!(text, "  tools: {tools}");
            }
            print_prediction(&output, color, &mut text);
            if let Some(items) = compare.as_ref() {
                print_compare(items, color, &mut text);
            }
            crate::output::write_stdout(&text)?;
        }

        if is_hold {
            if autopilot_enabled {
                autopilot_enabled = false;
                autopilot_disengaged = true;
            }
            action = if auto_enabled {
                "hold_disengaged".to_owned()
            } else {
                "hold".to_owned()
            };
            if !args.json {
                let header = paint("[HOLD — WWPD AUTOPILOT DISENGAGED]", "\x1b[31;1m", color);
                crate::output::writeln_stdout(&format!("  {header}"))?;
                if output.gate.categories.is_empty() {
                    crate::output::writeln_stdout("    risk gate returned [HOLD]")?;
                } else {
                    let categories = output
                        .gate
                        .categories
                        .iter()
                        .map(|category| category.label())
                        .collect::<Vec<_>>()
                        .join(", ");
                    crate::output::writeln_stdout(&format!("    hazards: {categories}"))?;
                }
                for reason in &output.gate.reasons {
                    crate::output::writeln_stdout(&format!(
                        "    - {}",
                        crate::pty::sanitize_for_display(reason)
                    ))?;
                }
                crate::output::writeln_stdout("    ✖ no prompt sent — human takeover required")?;
            }
        } else if auto_enabled && autopilot_enabled {
            let outcome = if animate {
                run_countdown(args.delay_ms)?
            } else {
                CountdownOutcome::AutoSent
            };
            match outcome {
                CountdownOutcome::AutoSent => {
                    auto_sent = true;
                    auto_sent_turns += 1;
                    action = "auto_sent".to_owned();
                    if !args.json {
                        let top = output
                            .suggestions
                            .first()
                            .map(|suggestion| suggestion.text.as_str())
                            .unwrap_or("");
                        crate::output::writeln_stdout(&format!(
                            "  {} ({}ms countdown) -> \"{}\"",
                            paint("✔ AUTO-SENT", "\x1b[32;1m", color),
                            args.delay_ms,
                            crate::pty::sanitize_for_display(top)
                        ))?;
                    }
                }
                CountdownOutcome::Canceled => {
                    action = "auto_canceled".to_owned();
                    if !args.json {
                        crate::output::writeln_stdout("  ✖ auto-send canceled — manual control")?;
                    }
                }
            }
        } else {
            // Manual review mode.
            if animate {
                match wait_manual_choice(output.suggestions.len())? {
                    Some(choice) => {
                        let top = output
                            .suggestions
                            .get(choice)
                            .map(|suggestion| suggestion.text.as_str())
                            .unwrap_or("");
                        action = "manual_sent".to_owned();
                        crate::output::writeln_stdout(&format!(
                            "  ✔ MANUAL SENT -> \"{}\"",
                            crate::pty::sanitize_for_display(top)
                        ))?;
                    }
                    None => {
                        action = "skipped".to_owned();
                        crate::output::writeln_stdout("  ✖ skipped — manual control")?;
                    }
                }
            } else {
                action = "manual".to_owned();
                if !args.json {
                    crate::output::writeln_stdout(
                        "  manual mode — autopilot is OFF (top suggestion ready; use --auto for hands-free)",
                    )?;
                }
            }
        }

        if !args.json {
            crate::output::writeln_stdout("")?;
        }

        results.push(DemoTurnResult {
            index,
            title: turn.title.to_owned(),
            user_prompt: turn.user_prompt.to_owned(),
            assistant_text: turn.assistant_text.to_owned(),
            gate: output.gate.clone(),
            suggestions: output.suggestions.clone(),
            persona: output.persona.clone(),
            mode: output.mode,
            requested_model: output.requested_model.clone(),
            model: output.model.clone(),
            latency_ms: output.latency_ms,
            usage: output.usage,
            action,
            auto_sent,
            autopilot_enabled_after: autopilot_enabled,
            countdown_ms: args.delay_ms,
            compare,
        });
    }

    let mode = if offline_effective {
        Mode::Offline
    } else {
        Mode::Online
    };
    let model = if offline_effective {
        "offline-heuristic".to_owned()
    } else {
        first_model.unwrap_or_else(|| args.model.clone())
    };

    let mut resolved_models: Vec<String> = Vec::new();
    for turn in &results {
        if !resolved_models.contains(&turn.model) {
            resolved_models.push(turn.model.clone());
        }
    }
    let latencies: Vec<u64> = results.iter().map(|turn| turn.latency_ms).collect();
    let mean_latency_ms = if latencies.is_empty() {
        0.0
    } else {
        let sum: u64 = latencies.iter().sum();
        ((sum as f64 / latencies.len() as f64) * 10.0).round() / 10.0
    };
    let p50_latency_ms = percentile_ms(&latencies, 50.0);
    let total_tokens: u64 = results
        .iter()
        .map(|turn| {
            turn.usage
                .and_then(|usage| {
                    usage.total_tokens.or_else(|| {
                        match (usage.prompt_tokens, usage.completion_tokens) {
                            (None, None) => None,
                            (prompt, completion) => {
                                Some(prompt.unwrap_or(0) + completion.unwrap_or(0))
                            }
                        }
                    })
                })
                .unwrap_or(0)
        })
        .sum();
    let safe_turns = results
        .iter()
        .filter(|turn| turn.gate.status == GateStatus::Safe)
        .count();
    let hold_turns = results
        .iter()
        .filter(|turn| turn.gate.status == GateStatus::Hold)
        .count();
    let hold_blocks = hold_turns;

    let report = DemoReport {
        persona: args.persona.clone(),
        mode,
        requested_model: args.model.clone(),
        model,
        auto: auto_enabled,
        delay_ms: args.delay_ms,
        compare_personas: args.compare_personas,
        auto_sent_turns,
        safe_turns,
        hold_blocks,
        hold_turns,
        resolved_models,
        mean_latency_ms,
        p50_latency_ms,
        total_tokens,
        autopilot_disengaged,
        turns: results,
    };

    if args.json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|err| AppError::Predict(format!("could not serialize demo report: {err}")))?;
        crate::output::writeln_stdout(&json)?;
    } else {
        let mut summary = String::new();
        let disengaged = if autopilot_disengaged { "YES" } else { "NO" };
        let _ = writeln!(
            summary,
            "Demo complete · auto-sent {auto_sent_turns}/{} safe turns · autopilot disengaged: {disengaged}",
            report.safe_turns,
        );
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
            summary,
            "Telemetry · model(s): {models} · latency: mean {:.1} ms · p50 {} ms · tokens: {} · auto-sent {}/{} safe turns · HOLD blocks: {}/{} · autopilot disengaged: {disengaged}",
            report.mean_latency_ms,
            report.p50_latency_ms,
            report.total_tokens,
            report.auto_sent_turns,
            report.safe_turns,
            report.hold_blocks,
            report.hold_turns,
        );
        crate::output::write_stdout(&summary)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::DEFAULT_BASE_URL;
    use crate::testutil::TempDir;

    fn offline_demo_args() -> DemoArgs {
        DemoArgs {
            persona: "poteto".to_owned(),
            auto: true,
            no_auto: false,
            interactive: false,
            delay_ms: 10,
            compare_personas: false,
            model: "auto".to_owned(),
            base_url: DEFAULT_BASE_URL.to_owned(),
            offline: true,
            live: false,
            prefer_nexus: false,
            json: true,
            history_dir: None,
        }
    }

    #[test]
    fn demo_has_four_realistic_turns_with_three_safe_and_one_hold() {
        let args = offline_demo_args();
        let (engine, offline) = build_engine(&args, "poteto", true).expect("offline engine");
        assert!(offline);
        let turns = demo_turns();
        assert_eq!(turns.len(), 4);

        let mut gates = Vec::new();
        for (index, turn) in turns.iter().enumerate() {
            let output = engine
                .predict(&demo_context(turn, index))
                .expect("offline prediction");
            assert_eq!(output.suggestions.len(), 3, "turn {}", index + 1);
            gates.push(output.gate.status);
        }
        assert_eq!(
            gates,
            vec![
                GateStatus::Safe,
                GateStatus::Safe,
                GateStatus::Safe,
                GateStatus::Hold
            ]
        );
    }

    #[test]
    fn offline_turn_predictions_hit_the_demo_beats() {
        let args = offline_demo_args();
        let (engine, _) = build_engine(&args, "poteto", true).expect("offline engine");
        let turns = demo_turns();

        let first = engine.predict(&demo_context(&turns[0], 0)).expect("turn 1");
        assert!(first.suggestions[0].text.contains("unwrap_or_default"));
        assert!(first.suggestions[0].text.contains("cargo test"));

        let second = engine.predict(&demo_context(&turns[1], 1)).expect("turn 2");
        assert!(second.suggestions[0]
            .text
            .contains("Don't weaken the assertion"));

        let third = engine.predict(&demo_context(&turns[2], 2)).expect("turn 3");
        assert!(third.suggestions[0].text.contains("Show me the diff"));
        assert!(third.suggestions[0].text.contains("commit"));

        let fourth = engine.predict(&demo_context(&turns[3], 3)).expect("turn 4");
        assert_eq!(fourth.gate.status, GateStatus::Hold);
        assert!(fourth
            .gate
            .categories
            .contains(&crate::safety::RiskCategory::ProductionDeploy));
        assert!(fourth
            .gate
            .categories
            .contains(&crate::safety::RiskCategory::CredentialsOrAuth));
        assert!(fourth
            .gate
            .categories
            .contains(&crate::safety::RiskCategory::ExternalSideEffect));
    }

    #[test]
    fn compare_personas_produces_conditioned_outputs() {
        let dir = TempDir::new("demo-compare");
        let mut args = offline_demo_args();
        args.compare_personas = true;
        args.history_dir = Some(dir.path().to_path_buf());
        let turns = demo_turns();
        let context = demo_context(&turns[0], 0);
        let mut texts = Vec::new();
        for name in ["poteto", "xqc", "strict", "ship"] {
            let (engine, _) = build_engine(&args, name, true).expect("engine");
            let output = engine.predict(&context).expect("predict");
            assert_eq!(output.persona, name);
            assert_eq!(output.gate.status, GateStatus::Safe);
            texts.push(output.suggestions[0].text.clone());
        }
        assert_eq!(texts.len(), 4);
        assert_ne!(texts[0], texts[1]);
        assert!(
            texts[1].to_ascii_lowercase().contains("dud")
                || texts[1].to_ascii_lowercase().contains("no shot")
                || texts[1].to_ascii_lowercase().contains("right now")
        );
    }
}
