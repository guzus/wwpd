//! `wwpd watch` — read-only live sidecar for the active Claude Code session.
//!
//! Tails the newest Claude Code JSONL transcript, predicts the next prompt
//! whenever a new assistant turn lands, and renders a live dashboard. When
//! attached to a TTY it supports `1`/`2`/`3` clipboard copy, `p` persona
//! cycling, `r` refresh, and `q` quit. `--once` renders a single snapshot.

use std::fmt::Write as _;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers};

use crate::cli::{SuggestArgs, WatchArgs};
use crate::error::AppError;
use crate::pty::RawModeGuard;
use crate::retrieval;
use crate::safety::GateStatus;
use crate::suggest::{self, Mode, PredictionEngine, SuggestOutput};
use crate::transcript;

/// Persona cycle used by the `p` hotkey.
pub const PERSONA_CYCLE: [&str; 5] = ["poteto", "xqc", "strict", "ship", "you"];

/// Return the next persona in the `poteto -> xqc -> strict -> ship -> you` cycle.
pub fn next_persona(current: &str) -> &'static str {
    let lower = current.trim().to_ascii_lowercase();
    match PERSONA_CYCLE.iter().position(|name| *name == lower) {
        Some(index) => PERSONA_CYCLE[(index + 1) % PERSONA_CYCLE.len()],
        None => PERSONA_CYCLE[0],
    }
}

/// Standard base64 encoder (RFC 4648) used for OSC 52 clipboard sequences.
pub fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).map(|b| u32::from(*b)).unwrap_or(0);
        let b2 = chunk.get(2).map(|b| u32::from(*b)).unwrap_or(0);
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        out.push(ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// OSC 52 escape sequence that copies `text` to the terminal clipboard.
pub fn osc52_sequence(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", base64_encode(text.as_bytes()))
}

/// Copy text to the clipboard using `pbcopy` on macOS or an OSC 52 escape
/// sequence as a fallback. Returns the method that succeeded.
pub fn copy_to_clipboard(text: &str) -> Result<&'static str, String> {
    #[cfg(target_os = "macos")]
    {
        use std::process::{Command, Stdio};
        if let Ok(mut child) = Command::new("pbcopy")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            let wrote = child
                .stdin
                .as_mut()
                .map(|stdin| stdin.write_all(text.as_bytes()).is_ok())
                .unwrap_or(false);
            drop(child.stdin.take());
            if wrote {
                if let Ok(status) = child.wait() {
                    if status.success() {
                        return Ok("pbcopy");
                    }
                }
            } else {
                let _ = child.wait();
            }
        }
    }
    let mut stdout = std::io::stdout();
    stdout
        .write_all(osc52_sequence(text).as_bytes())
        .map_err(|err| err.to_string())?;
    stdout.flush().map_err(|err| err.to_string())?;
    Ok("OSC 52")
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

fn intent_badge(intent: suggest::Intent, color: bool) -> String {
    let text = format!("[{}]", intent.as_str().to_ascii_uppercase());
    let code = match intent {
        suggest::Intent::Verify => "\x1b[36;1m",
        suggest::Intent::Steer => "\x1b[33;1m",
        suggest::Intent::Refactor => "\x1b[35;1m",
        suggest::Intent::Ship => "\x1b[32;1m",
        suggest::Intent::Guardrail => "\x1b[31;1m",
        suggest::Intent::Clarify => "\x1b[34;1m",
    };
    paint(&text, code, color)
}

/// Render the live dashboard panel. ANSI styling is emitted only when `color`.
pub fn render_dashboard(output: &SuggestOutput, session: &Path, color: bool) -> String {
    let clean = crate::pty::sanitize_for_display;
    let mut out = String::new();
    let title = paint("wwpd watch", "\x1b[36;1m", color);
    let mode = match output.mode {
        Mode::Online => "online",
        Mode::Offline => "offline",
    };
    let _ = writeln!(
        out,
        "┌─ {title} · persona: {} · mode: {mode}",
        clean(&output.persona)
    );
    let _ = writeln!(out, "│ session: {}", clean(&session.display().to_string()));
    if let Some(project) = &output.context.project {
        let _ = writeln!(out, "│ project: {}", clean(project));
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
    let _ = writeln!(out, "│ tools: {tools}");
    let _ = writeln!(
        out,
        "│ model: {} (requested: {}) · latency: {} ms",
        clean(&output.model),
        clean(&output.requested_model),
        output.latency_ms
    );
    let badge = gate_badge(output.gate.status, color);
    if output.gate.categories.is_empty() {
        let _ = writeln!(out, "│ gate: {badge}");
    } else {
        let categories = output
            .gate
            .categories
            .iter()
            .map(|category| category.label())
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "│ gate: {badge}  {categories}");
    }
    for reason in &output.gate.reasons {
        let _ = writeln!(out, "│   - {}", clean(reason));
    }
    if let Some(info) = &output.retrieval {
        let _ = writeln!(
            out,
            "│ style examples: {} used / {} indexed",
            info.examples_used, info.examples_indexed
        );
    }
    out.push_str("├─ next prompts\n");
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
            "│ {}. {intent} {confidence}{risky}  {}",
            index + 1,
            clean(&suggestion.text)
        );
        let _ = writeln!(out, "│    why: {}", clean(&suggestion.rationale));
    }
    out.push_str("└─ [1/2/3] copy · [p] persona · [r] refresh · [q] quit\n");
    out
}

fn template_args(args: &WatchArgs) -> SuggestArgs {
    SuggestArgs {
        session: None,
        latest: false,
        prompt: None,
        assistant: None,
        persona: args.persona.clone(),
        model: args.model.clone(),
        base_url: args.base_url.clone(),
        offline: args.offline,
        prefer_nexus: args.prefer_nexus,
        json: args.json,
        history_dir: args.history_dir.clone(),
    }
}

fn emit_output(
    output: &SuggestOutput,
    session: &Path,
    args: &WatchArgs,
    color: bool,
) -> Result<(), AppError> {
    if args.json {
        let json = serde_json::to_string(output)
            .map_err(|err| AppError::Predict(format!("could not serialize output: {err}")))?;
        crate::output::writeln_stdout(&json)?;
    } else {
        crate::output::write_stdout(&render_dashboard(output, session, color))?;
    }
    Ok(())
}

fn emit_notice(message: &str) {
    crate::output::write_stdout_best_effort(&format!("\r\n{message}\r\n"));
}

/// Execute `wwpd watch`.
pub fn run_watch(args: &WatchArgs) -> Result<(), AppError> {
    let mut engine = PredictionEngine::new(template_args(args))?;
    let history_dir = args
        .history_dir
        .clone()
        .or_else(retrieval::default_history_dir);
    let mut session_path: Option<PathBuf> = args.session.clone();
    let mut last_sig: Option<u64> = None;
    let mut last_output: Option<SuggestOutput> = None;
    let mut force_predict = true;
    let mut need_redraw = false;
    let mut warned_waiting = false;

    let stdout_is_tty = std::io::stdout().is_terminal();
    let stdin_is_tty = std::io::stdin().is_terminal();
    let color = stdout_is_tty && std::env::var_os("NO_COLOR").is_none();
    let _raw_guard = if stdin_is_tty && stdout_is_tty && !args.once {
        Some(
            RawModeGuard::enable()
                .map_err(|source| AppError::io("could not enable terminal raw mode", source))?,
        )
    } else {
        None
    };

    loop {
        if session_path.is_none() {
            if let Some(dir) = history_dir.as_deref() {
                match transcript::find_latest_session(dir) {
                    Ok(path) => session_path = Some(path),
                    Err(err) => {
                        if args.once {
                            return Err(err.into());
                        }
                        if !warned_waiting && !args.json {
                            emit_notice(&format!(
                                "wwpd watch: waiting for a Claude Code transcript under {} ...",
                                dir.display()
                            ));
                            warned_waiting = true;
                        }
                    }
                }
            } else if args.once {
                return Err(AppError::Usage(
                    "could not determine your home directory; pass --session <path> or --history-dir <dir>"
                        .to_owned(),
                ));
            }
        }

        if let Some(path) = session_path.clone() {
            match transcript::parse_transcript_file(&path) {
                Ok(parsed) => {
                    if let Some((turn_index, turn)) = parsed.current_turn() {
                        if !turn.assistant_text.trim().is_empty() {
                            let sig = transcript::stable_hash(&[
                                "watch",
                                &turn_index.to_string(),
                                &turn.assistant_text,
                            ]);
                            if force_predict || last_sig != Some(sig) {
                                let context = suggest::context_from_transcript_turn(
                                    &path, &parsed, turn_index,
                                )
                                .ok_or_else(|| {
                                    AppError::Usage(
                                        "could not build context from transcript turn".to_owned(),
                                    )
                                })?;
                                let output = engine.predict(&context)?;
                                last_sig = Some(sig);
                                force_predict = false;
                                need_redraw = false;
                                if stdout_is_tty && !args.once && !args.json {
                                    crate::output::write_stdout_best_effort("\x1b[2J\x1b[H");
                                }
                                emit_output(&output, &path, args, color)?;
                                last_output = Some(output);
                            } else if need_redraw {
                                if let Some(output) = last_output.as_ref() {
                                    if stdout_is_tty && !args.json {
                                        crate::output::write_stdout_best_effort("\x1b[2J\x1b[H");
                                    }
                                    emit_output(output, &path, args, color)?;
                                }
                                need_redraw = false;
                            }
                        }
                    }
                }
                Err(err) => {
                    if args.once {
                        return Err(err.into());
                    }
                }
            }
        }

        if args.once {
            if last_output.is_none() {
                return Err(AppError::Usage(
                    "no completed assistant turn found in the transcript yet".to_owned(),
                ));
            }
            return Ok(());
        }

        if stdin_is_tty && stdout_is_tty {
            let timeout = Duration::from_millis(args.interval_ms.max(10));
            match crossterm::event::poll(timeout) {
                Ok(true) => match crossterm::event::read() {
                    Ok(Event::Key(key)) if key.kind != KeyEventKind::Release => {
                        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                        match key.code {
                            KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                            KeyCode::Char('c') if ctrl => return Ok(()),
                            KeyCode::Char('p') => {
                                let next = next_persona(&engine.args().persona);
                                engine.set_persona(next.to_owned());
                                force_predict = true;
                            }
                            KeyCode::Char('r') => {
                                force_predict = true;
                            }
                            KeyCode::Char(digit @ '1'..='3') => {
                                let index = (digit as u8 - b'1') as usize;
                                if let Some(output) = last_output.as_ref() {
                                    if output.gate.is_hold() {
                                        emit_notice(
                                            "Refusing to copy while gate is [HOLD] — review the hazards first.",
                                        );
                                    } else if let Some(suggestion) = output.suggestions.get(index) {
                                        match copy_to_clipboard(&suggestion.text) {
                                            Ok(method) => emit_notice(&format!(
                                                "Copied suggestion {} to clipboard via {method}.",
                                                index + 1
                                            )),
                                            Err(err) => emit_notice(&format!(
                                                "Clipboard copy failed: {err}"
                                            )),
                                        }
                                    }
                                }
                                need_redraw = true;
                            }
                            _ => {}
                        }
                    }
                    Ok(Event::Resize(_, _)) => {
                        need_redraw = true;
                    }
                    _ => {}
                },
                Ok(false) => {}
                Err(_) => {}
            }
        } else {
            thread::sleep(Duration::from_millis(args.interval_ms.max(10)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::DEFAULT_BASE_URL;
    use crate::testutil::TempDir;
    use serde_json::{json, Value};

    fn sample_output() -> SuggestOutput {
        serde_json::from_value(json!({
            "persona": "poteto",
            "mode": "offline",
            "requested_model": "auto",
            "model": "offline-heuristic",
            "latency_ms": 3,
            "gate": {"status": "safe", "reasons": [], "categories": []},
            "suggestions": [
                {"text": "Show me the diff.", "intent": "verify", "confidence": 0.9, "risky": false, "rationale": "proof"},
                {"text": "Add a regression test.", "intent": "verify", "confidence": 0.8, "risky": false, "rationale": "lock it"},
                {"text": "Keep the diff minimal.", "intent": "refactor", "confidence": 0.7, "risky": false, "rationale": "scope"}
            ],
            "context": {"source": "/tmp/session.jsonl", "tools": ["Bash"]}
        }))
        .expect("sample output")
    }

    #[test]
    fn persona_cycle_wraps_through_all_builtins() {
        assert_eq!(next_persona("poteto"), "xqc");
        assert_eq!(next_persona("xqc"), "strict");
        assert_eq!(next_persona("strict"), "ship");
        assert_eq!(next_persona("ship"), "you");
        assert_eq!(next_persona("you"), "poteto");
        assert_eq!(next_persona("custom.toml"), "poteto");
    }

    #[test]
    fn base64_and_osc52_encode_clipboard_payload() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        let osc = osc52_sequence("hi");
        assert_eq!(osc, "\x1b]52;c;aGk=\x07");
    }

    #[test]
    fn dashboard_renders_suggestions_and_omits_ansi_when_disabled() {
        let output = sample_output();
        let session = Path::new("/tmp/session.jsonl");
        let plain = render_dashboard(&output, session, false);
        assert!(!plain.contains('\u{1b}'));
        assert!(plain.contains("wwpd watch · persona: poteto · mode: offline"));
        assert!(plain.contains("/tmp/session.jsonl"));
        assert!(plain.contains("model: offline-heuristic (requested: auto) · latency: 3 ms"));
        assert!(plain.contains("gate: [SAFE]"));
        assert!(plain.contains("1. [VERIFY] 90%  Show me the diff."));
        assert!(plain.contains("why: proof"));
        assert!(plain.contains("[1/2/3] copy"));
        assert!(plain.contains("[p] persona"));
        assert!(plain.contains("[r] refresh"));
        assert!(plain.contains("[q] quit"));

        let colored = render_dashboard(&output, session, true);
        assert!(colored.contains('\u{1b}'));
        assert!(colored.contains("[SAFE]"));
    }

    #[test]
    fn dashboard_shows_hold_reasons() {
        let mut output = sample_output();
        output.gate = crate::safety::RiskVerdict {
            status: GateStatus::Hold,
            reasons: vec!["assistant context: production deploy — x".to_owned()],
            categories: vec![crate::safety::RiskCategory::ProductionDeploy],
        };
        let text = render_dashboard(&output, Path::new("/tmp/s.jsonl"), false);
        assert!(text.contains("gate: [HOLD]  production deploy"));
        assert!(text.contains("assistant context: production deploy"));
    }

    #[test]
    fn once_offline_renders_dashboard_for_session() {
        let dir = TempDir::new("watch-once");
        let session = dir.write(
            "proj/session.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"The parser test is failing."},"timestamp":"2026-03-10T09:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Done. I fixed the parser and all tests pass now."},"timestamp":"2026-03-10T09:00:05Z"}"#,
            ]
            .join("\n"),
        );
        let args = WatchArgs {
            session: Some(session),
            interval_ms: 100,
            once: true,
            persona: "poteto".to_owned(),
            model: "auto".to_owned(),
            base_url: DEFAULT_BASE_URL.to_owned(),
            offline: true,
            prefer_nexus: false,
            json: true,
            history_dir: Some(dir.path().to_path_buf()),
        };
        // Validate engine creation and context path without printing from unit tests.
        let engine = PredictionEngine::new(template_args(&args)).expect("engine");
        let path = args.session.as_deref().expect("session");
        let parsed = transcript::parse_transcript_file(path).expect("parse");
        let (index, _) = parsed.current_turn().expect("turn");
        let context = suggest::context_from_transcript_turn(path, &parsed, index).expect("ctx");
        let output = engine.predict(&context).expect("predict");
        assert_eq!(output.gate.status, GateStatus::Safe);
        assert_eq!(output.suggestions.len(), 3);
        let value: Value = serde_json::to_value(&output).expect("json");
        assert_eq!(value["persona"], "poteto");
    }
}
