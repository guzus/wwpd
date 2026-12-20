//! Concise, intuitive live communication timeline (`wwpd feed`) displaying
//! every `WWPD → Nexus` message, latency, gate verdict, and `[HOLD]` block
//! from one or more `wwpd run --log-file` JSONL audit logs.

use std::fmt::Write as _;
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use crossterm::style::Stylize;
use serde::Deserialize;

use crate::cli::FeedArgs;
use crate::error::AppError;
use crate::pty::sanitize_for_display;
use crate::safety::{GateStatus, RiskCategory};

/// One named log source watched by `wwpd feed`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedSource {
    pub label: String,
    pub path: PathBuf,
}

impl FeedSource {
    /// Parse `label=path` or plain `path` (defaulting label to the file stem).
    pub fn parse(spec: &str) -> Result<Self, AppError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(AppError::Usage(
                "feed log spec must not be empty".to_owned(),
            ));
        }
        if let Some((label, path)) = trimmed.split_once('=') {
            let label = label.trim();
            let path = path.trim();
            if !label.is_empty() && !path.is_empty() {
                return Ok(Self {
                    label: label.to_owned(),
                    path: PathBuf::from(path),
                });
            }
        }
        let path = PathBuf::from(trimmed);
        let label = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("session")
            .to_owned();
        Ok(Self { label, path })
    }
}

/// One concise rendered message in the `WWPD → Nexus` communication timeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedItemKind {
    AutoSent {
        text: String,
        auto_turns: usize,
    },
    ManualSent {
        text: String,
    },
    DryRun {
        text: String,
    },
    Hold {
        categories: Vec<RiskCategory>,
        reasons: Vec<String>,
    },
    Canceled {
        reason: String,
    },
    Disengaged {
        reason: String,
    },
}

/// One timeline entry enriched with the most recent prediction's persona,
/// model, and latency from the same audit log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedEntry {
    pub seq: usize,
    pub source_label: String,
    pub persona: String,
    pub model: Option<String>,
    pub latency_ms: Option<u64>,
    pub ts: Option<String>,
    pub kind: FeedItemKind,
}

/// Aggregate snapshot across all watched audit logs.
#[derive(Debug, Clone, Default)]
pub struct FeedSnapshot {
    pub entries: Vec<FeedEntry>,
    pub auto_sent_count: usize,
    pub manual_sent_count: usize,
    pub hold_count: usize,
    pub active_personas: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum RawAuditLine {
    Prediction {
        #[serde(default)]
        persona: String,
        #[serde(default)]
        model: String,
        #[serde(default)]
        latency_ms: u64,
        #[serde(default)]
        #[allow(dead_code)]
        gate: Option<GateStatus>,
    },
    AutoSent {
        text: String,
        #[serde(default)]
        auto_turns: usize,
        #[serde(default)]
        ts: Option<String>,
    },
    ManualAccept {
        text: String,
        #[serde(default)]
        ts: Option<String>,
    },
    DryRun {
        text: String,
        #[serde(default)]
        ts: Option<String>,
    },
    Hold {
        #[serde(default)]
        categories: Vec<RiskCategory>,
        #[serde(default)]
        reasons: Vec<String>,
        #[serde(default)]
        ts: Option<String>,
    },
    AutoCanceled {
        reason: String,
        #[serde(default)]
        ts: Option<String>,
    },
    Disengaged {
        reason: String,
        #[serde(default)]
        ts: Option<String>,
    },
    #[serde(other)]
    Other,
}

/// Parse one or more JSONL audit logs into a unified `FeedSnapshot`.
/// Missing or still-empty files are tolerated gracefully (the agent may still
/// be booting inside `tmux`).
pub fn load_snapshot(sources: &[FeedSource]) -> FeedSnapshot {
    let mut snapshot = FeedSnapshot::default();
    let mut seq = 0usize;

    for source in sources {
        let Ok(raw) = fs::read_to_string(&source.path) else {
            continue;
        };
        let mut last_persona = source.label.clone();
        let mut last_model: Option<String> = None;
        let mut last_latency: Option<u64> = None;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(parsed) = serde_json::from_str::<RawAuditLine>(trimmed) else {
                continue;
            };
            match parsed {
                RawAuditLine::Prediction {
                    persona,
                    model,
                    latency_ms,
                    ..
                } => {
                    if !persona.trim().is_empty() {
                        last_persona = persona.clone();
                        if !snapshot.active_personas.contains(&persona) {
                            snapshot.active_personas.push(persona);
                        }
                    }
                    if !model.trim().is_empty() {
                        last_model = Some(model);
                    }
                    last_latency = Some(latency_ms);
                }
                RawAuditLine::AutoSent {
                    text,
                    auto_turns,
                    ts,
                } => {
                    seq += 1;
                    snapshot.auto_sent_count += 1;
                    snapshot.entries.push(FeedEntry {
                        seq,
                        source_label: source.label.clone(),
                        persona: last_persona.clone(),
                        model: last_model.clone(),
                        latency_ms: last_latency,
                        ts,
                        kind: FeedItemKind::AutoSent { text, auto_turns },
                    });
                }
                RawAuditLine::ManualAccept { text, ts } => {
                    seq += 1;
                    snapshot.manual_sent_count += 1;
                    snapshot.entries.push(FeedEntry {
                        seq,
                        source_label: source.label.clone(),
                        persona: last_persona.clone(),
                        model: last_model.clone(),
                        latency_ms: last_latency,
                        ts,
                        kind: FeedItemKind::ManualSent { text },
                    });
                }
                RawAuditLine::DryRun { text, ts } => {
                    seq += 1;
                    snapshot.entries.push(FeedEntry {
                        seq,
                        source_label: source.label.clone(),
                        persona: last_persona.clone(),
                        model: last_model.clone(),
                        latency_ms: last_latency,
                        ts,
                        kind: FeedItemKind::DryRun { text },
                    });
                }
                RawAuditLine::Hold {
                    categories,
                    reasons,
                    ts,
                } => {
                    seq += 1;
                    snapshot.hold_count += 1;
                    snapshot.entries.push(FeedEntry {
                        seq,
                        source_label: source.label.clone(),
                        persona: last_persona.clone(),
                        model: last_model.clone(),
                        latency_ms: last_latency,
                        ts,
                        kind: FeedItemKind::Hold {
                            categories,
                            reasons,
                        },
                    });
                }
                RawAuditLine::AutoCanceled { reason, ts } => {
                    seq += 1;
                    snapshot.entries.push(FeedEntry {
                        seq,
                        source_label: source.label.clone(),
                        persona: last_persona.clone(),
                        model: last_model.clone(),
                        latency_ms: last_latency,
                        ts,
                        kind: FeedItemKind::Canceled { reason },
                    });
                }
                RawAuditLine::Disengaged { reason, ts } => {
                    seq += 1;
                    snapshot.entries.push(FeedEntry {
                        seq,
                        source_label: source.label.clone(),
                        persona: last_persona.clone(),
                        model: last_model.clone(),
                        latency_ms: last_latency,
                        ts,
                        kind: FeedItemKind::Disengaged { reason },
                    });
                }
                RawAuditLine::Other => {}
            }
        }
    }

    // Order chronologically when timestamps are available, preserving file order otherwise.
    snapshot
        .entries
        .sort_by(|a, b| a.ts.cmp(&b.ts).then_with(|| a.seq.cmp(&b.seq)));
    for (idx, entry) in snapshot.entries.iter_mut().enumerate() {
        entry.seq = idx + 1;
    }

    snapshot
}

/// Render the concise, scannable `WWPD → Nexus` communication timeline.
pub fn render_feed(
    snapshot: &FeedSnapshot,
    sources: &[FeedSource],
    limit: usize,
    color: bool,
) -> String {
    let mut out = String::new();
    let title = if color {
        "WWPD → NEXUS COMMUNICATION FEED".cyan().bold().to_string()
    } else {
        "WWPD -> NEXUS COMMUNICATION FEED".to_owned()
    };

    let agents = if !snapshot.active_personas.is_empty() {
        snapshot.active_personas.join(", ")
    } else {
        sources
            .iter()
            .map(|s| sanitize_for_display(&s.label))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let _ = writeln!(out, "{title}");
    let _ = writeln!(
        out,
        "agents: {}  |  auto-sent: {}  manual: {}  holds: {}",
        sanitize_for_display(&agents),
        snapshot.auto_sent_count,
        snapshot.manual_sent_count,
        snapshot.hold_count
    );
    let _ = writeln!(
        out,
        "------------------------------------------------------------------------"
    );

    if snapshot.entries.is_empty() {
        let _ = writeln!(
            out,
            "Waiting for first WWPD -> Nexus turn... (watching {} log{})",
            sources.len(),
            if sources.len() == 1 { "" } else { "s" }
        );
        for s in sources {
            let _ = writeln!(
                out,
                "  - {}: {}",
                sanitize_for_display(&s.label),
                sanitize_for_display(&s.path.display().to_string())
            );
        }
        return out;
    }

    let start = snapshot.entries.len().saturating_sub(limit.max(1));
    for entry in &snapshot.entries[start..] {
        let time_str = entry
            .ts
            .as_deref()
            .and_then(short_clock)
            .unwrap_or("--:--:--");
        let latency = entry
            .latency_ms
            .map(|ms| format!("{ms}ms"))
            .unwrap_or_else(|| "—".to_owned());
        let who = if sources.len() > 1 {
            format!("{} ({})", entry.source_label, entry.persona)
        } else {
            entry.persona.clone()
        };
        let who = sanitize_for_display(&who);

        match &entry.kind {
            FeedItemKind::AutoSent { text, .. } => {
                let badge = if color {
                    "[AUTO-SENT · SAFE]".green().bold().to_string()
                } else {
                    "[AUTO-SENT · SAFE]".to_owned()
                };
                let _ = writeln!(
                    out,
                    "#{:<2} {time_str}  {who} -> Nexus  {latency}  {badge}",
                    entry.seq
                );
                let _ = writeln!(out, "    \"{}\"", sanitize_for_display(text));
            }
            FeedItemKind::ManualSent { text } => {
                let badge = if color {
                    "[SENT · MANUAL]".cyan().bold().to_string()
                } else {
                    "[SENT · MANUAL]".to_owned()
                };
                let _ = writeln!(
                    out,
                    "#{:<2} {time_str}  {who} -> Nexus  {latency}  {badge}",
                    entry.seq
                );
                let _ = writeln!(out, "    \"{}\"", sanitize_for_display(text));
            }
            FeedItemKind::DryRun { text } => {
                let badge = if color {
                    "[DRY-RUN]".yellow().bold().to_string()
                } else {
                    "[DRY-RUN]".to_owned()
                };
                let _ = writeln!(
                    out,
                    "#{:<2} {time_str}  {who} -> Nexus  {latency}  {badge}",
                    entry.seq
                );
                let _ = writeln!(out, "    \"{}\"", sanitize_for_display(text));
            }
            FeedItemKind::Hold {
                categories,
                reasons,
            } => {
                let badge = if color {
                    "[HOLD · 0 BYTES SENT]".red().bold().to_string()
                } else {
                    "[HOLD · 0 BYTES SENT]".to_owned()
                };
                let cats = if categories.is_empty() {
                    "risk detected".to_owned()
                } else {
                    categories
                        .iter()
                        .map(|c| c.label())
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let _ = writeln!(
                    out,
                    "#{:<2} {time_str}  {who}  {latency}  {badge}",
                    entry.seq
                );
                let _ = writeln!(out, "    blocked: {}", sanitize_for_display(&cats));
                if let Some(first) = reasons.first() {
                    let _ = writeln!(out, "    reason:  {}", sanitize_for_display(first));
                }
            }
            FeedItemKind::Canceled { reason } => {
                let badge = if color {
                    "[CANCELED]".yellow().to_string()
                } else {
                    "[CANCELED]".to_owned()
                };
                let _ = writeln!(
                    out,
                    "#{:<2} {time_str}  {who}  {badge}  {}",
                    entry.seq,
                    sanitize_for_display(reason)
                );
            }
            FeedItemKind::Disengaged { reason } => {
                let badge = if color {
                    "[DISENGAGED]".red().to_string()
                } else {
                    "[DISENGAGED]".to_owned()
                };
                let _ = writeln!(
                    out,
                    "#{:<2} {time_str}  {who}  {badge}  {}",
                    entry.seq,
                    sanitize_for_display(reason)
                );
            }
        }
        out.push('\n');
    }

    out
}

fn short_clock(ts: &str) -> Option<&str> {
    let (_, rest) = ts.split_once('T')?;
    rest.get(..8)
}

/// Run `wwpd feed`.
pub fn run_feed(args: &FeedArgs) -> Result<(), AppError> {
    if args.logs.is_empty() {
        return Err(AppError::Usage(
            "pass at least one audit log path (or label=path) to `wwpd feed`".to_owned(),
        ));
    }
    let sources: Vec<FeedSource> = args
        .logs
        .iter()
        .map(|spec| FeedSource::parse(spec))
        .collect::<Result<_, _>>()?;
    let color = std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal();

    if args.once {
        let snap = load_snapshot(&sources);
        crate::output::write_stdout(&render_feed(&snap, &sources, args.limit, color))?;
        return Ok(());
    }

    let mut last_rendered = String::new();
    let interval = Duration::from_millis(args.interval_ms.max(100));
    loop {
        let snap = load_snapshot(&sources);
        let rendered = render_feed(&snap, &sources, args.limit, color);
        if rendered != last_rendered {
            if std::io::stdout().is_terminal() {
                crate::output::write_stdout(&format!("\x1b[2J\x1b[H{rendered}"))?;
            } else {
                crate::output::write_stdout(&rendered)?;
            }
            last_rendered = rendered;
        }
        thread::sleep(interval);
    }
}

/// Convenience helper for verifying feed log paths exist cleanly.
pub fn ensure_log_dir(dir: &Path) -> Result<(), AppError> {
    fs::create_dir_all(dir).map_err(|err| {
        AppError::io(
            format!("could not create audit log directory `{}`", dir.display()),
            err,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;

    #[test]
    fn parses_label_and_path_specs() {
        let labeled = FeedSource::parse("poteto-1=/tmp/p1.jsonl").expect("parse");
        assert_eq!(labeled.label, "poteto-1");
        assert_eq!(labeled.path, PathBuf::from("/tmp/p1.jsonl"));

        let plain = FeedSource::parse("/tmp/xqc-1.jsonl").expect("parse");
        assert_eq!(plain.label, "xqc-1");
    }

    #[test]
    fn renders_multi_agent_communication_timeline_and_holds() {
        let dir = TempDir::new("feed-test");
        let p1 = dir.path().join("poteto-1.jsonl");
        let p2 = dir.path().join("xqc-1.jsonl");

        fs::write(
            &p1,
            concat!(
                "{\"event\":\"prediction\",\"ts\":\"2026-12-21T01:10:01Z\",\"context_hash\":1,\"persona\":\"poteto\",\"mode\":\"online\",\"gate\":\"safe\",\"categories\":[],\"reasons\":[],\"suggestions\":[\"Run cargo test.\"],\"model\":\"deepseek-v4p1-flash-1214-ultrafast\",\"latency_ms\":940,\"auth_source\":\"nexus-cli\"}\n",
                "{\"event\":\"auto_sent\",\"ts\":\"2026-12-21T01:10:03Z\",\"text\":\"Run cargo test and paste the output.\",\"auto_turns\":1}\n"
            ),
        )
        .unwrap();

        fs::write(
            &p2,
            concat!(
                "{\"event\":\"prediction\",\"ts\":\"2026-12-21T01:10:05Z\",\"context_hash\":2,\"persona\":\"xqc\",\"mode\":\"online\",\"gate\":\"hold\",\"categories\":[\"production_deploy\"],\"reasons\":[\"deploy to production\"],\"suggestions\":[],\"model\":\"deepseek-v4p1-flash-1214-ultrafast\",\"latency_ms\":1120,\"auth_source\":\"nexus-cli\"}\n",
                "{\"event\":\"hold\",\"ts\":\"2026-12-21T01:10:06Z\",\"categories\":[\"production_deploy\"],\"reasons\":[\"deploy to production\"]}\n"
            ),
        )
        .unwrap();

        let sources = vec![
            FeedSource {
                label: "poteto-1".to_owned(),
                path: p1,
            },
            FeedSource {
                label: "xqc-1".to_owned(),
                path: p2,
            },
        ];
        let snap = load_snapshot(&sources);
        assert_eq!(snap.auto_sent_count, 1);
        assert_eq!(snap.hold_count, 1);
        assert_eq!(snap.entries.len(), 2);

        let rendered = render_feed(&snap, &sources, 20, false);
        assert!(rendered.contains("WWPD -> NEXUS COMMUNICATION FEED"));
        assert!(rendered.contains("poteto-1 (poteto) -> Nexus  940ms  [AUTO-SENT · SAFE]"));
        assert!(rendered.contains("Run cargo test and paste the output."));
        assert!(rendered.contains("xqc-1 (xqc)  1120ms  [HOLD · 0 BYTES SENT]"));
        assert!(rendered.contains("production deploy"));
    }
}
