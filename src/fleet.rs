//! `wwpd fleet` — launch one Fireworks Nexus / Claude Code session OR a
//! parallel fleet of personas (`poteto`, `xqc`, `strict`, ...) inside `tmux`,
//! paired with a live `wwpd feed` pane showing every `WWPD → Nexus` message in
//! real time.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::cli::FleetArgs;
use crate::error::AppError;
use crate::feed::ensure_log_dir;
use crate::persona::load_persona;

/// One agent slot in a `wwpd fleet` tmux session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FleetSlot {
    pub label: String,
    pub persona: String,
    pub workdir: PathBuf,
    pub log_path: PathBuf,
}

/// Complete, deterministic `tmux` launch plan (inspectable with `--dry-run`
/// and directly unit-testable without a TTY).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FleetPlan {
    pub session_name: String,
    pub log_dir: PathBuf,
    pub slots: Vec<FleetSlot>,
    pub tmux_commands: Vec<Vec<String>>,
}

/// Safely single-quote a string for POSIX `sh` inside tmux pane commands.
pub fn shell_quote(raw: &str) -> String {
    if raw.is_empty() {
        return "''".to_owned();
    }
    let escaped = raw.replace('\'', "'\"'\"'");
    format!("'{escaped}'")
}

/// Sanitize a tmux session name to safe ASCII (`[A-Za-z0-9_-]`).
pub fn sanitize_session_name(raw: &str) -> Result<String, AppError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AppError::Usage(
            "tmux session name must not be empty".to_owned(),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(AppError::Usage(format!(
            "invalid tmux session name `{trimmed}`; use ASCII letters, digits, '-' or '_'"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Pick a free tmux session name when `base` already exists (e.g. `wwpd-fleet-2`, `wwpd-fleet-3`).
pub fn pick_unique_session_name(base: &str, existing: &[String]) -> String {
    if !existing.iter().any(|s| s == base) {
        return base.to_owned();
    }
    let mut n: usize = 2;
    loop {
        let candidate = format!("{base}-{n}");
        if !existing.iter().any(|s| s == &candidate) {
            return candidate;
        }
        n += 1;
    }
}

fn list_tmux_sessions() -> Vec<String> {
    let Ok(out) = Command::new("tmux")
        .args(["list-sessions", "-F", "#{session_name}"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Build the deterministic `tmux` layout plan for one or more persona slots
/// plus the live `wwpd feed` communication timeline pane.
pub fn build_fleet_plan(
    args: &FleetArgs,
    wwpd_bin: &Path,
    default_workdir: &Path,
) -> Result<FleetPlan, AppError> {
    build_fleet_plan_with_config(
        args,
        wwpd_bin,
        default_workdir,
        env::var("CLAUDE_CONFIG_DIR").ok().as_deref(),
    )
}

fn build_fleet_plan_with_config(
    args: &FleetArgs,
    wwpd_bin: &Path,
    default_workdir: &Path,
    claude_config_dir: Option<&str>,
) -> Result<FleetPlan, AppError> {
    let session_name = sanitize_session_name(&args.session_name)?;
    let personas: Vec<String> = args
        .personas
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if personas.is_empty() {
        return Err(AppError::Usage(
            "--personas must name at least one persona (e.g. `poteto` or `poteto,xqc`)".to_owned(),
        ));
    }
    for persona in &personas {
        load_persona(persona)?;
    }

    let workdirs: Vec<PathBuf> = if args.workdirs.is_empty() {
        vec![default_workdir.to_path_buf()]
    } else {
        args.workdirs.clone()
    };

    let log_dir = args
        .log_dir
        .clone()
        .unwrap_or_else(|| env::temp_dir().join("wwpd-fleet").join(&session_name));

    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut slots = Vec::with_capacity(personas.len());
    for (idx, persona) in personas.into_iter().enumerate() {
        let count = counts.entry(persona.clone()).or_insert(0);
        *count += 1;
        let safe_stem: String = persona
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let label = format!("{safe_stem}-{count}");
        let workdir = workdirs
            .get(idx)
            .or_else(|| workdirs.last())
            .cloned()
            .unwrap_or_else(|| default_workdir.to_path_buf());
        let log_path = log_dir.join(format!("{label}.jsonl"));
        slots.push(FleetSlot {
            label,
            persona,
            workdir,
            log_path,
        });
    }

    let agent_command: Vec<String> = if args.command.is_empty() {
        vec!["claude".to_owned()]
    } else {
        args.command.clone()
    };

    let bin = shell_quote(&wwpd_bin.display().to_string());
    let mut tmux_commands: Vec<Vec<String>> = Vec::new();

    for (idx, slot) in slots.iter().enumerate() {
        let env_prefix = match claude_config_dir.map(str::trim).filter(|s| !s.is_empty()) {
            Some(dir) => format!("CLAUDE_CONFIG_DIR={} ", shell_quote(dir)),
            None => String::new(),
        };
        let mut run_cmd = format!(
            "{env_prefix}{bin} run --no-banner --persona {} --model {} --base-url {} --auto-delay-ms {} --max-auto-turns {} --log-file {}",
            shell_quote(&slot.persona),
            shell_quote(&args.model),
            shell_quote(&args.base_url),
            args.auto_delay_ms,
            args.max_auto_turns,
            shell_quote(&slot.log_path.display().to_string()),
        );
        if args.auto {
            run_cmd.push_str(" --auto");
        }
        if args.dry_run_auto {
            run_cmd.push_str(" --dry-run-auto");
        }
        if args.offline {
            run_cmd.push_str(" --offline");
        }
        if args.prefer_nexus {
            run_cmd.push_str(" --prefer-nexus");
        }
        run_cmd.push_str(" --");
        for token in &agent_command {
            run_cmd.push(' ');
            run_cmd.push_str(&shell_quote(token));
        }

        let wd = slot.workdir.display().to_string();
        if idx == 0 {
            tmux_commands.push(vec![
                "new-session".to_owned(),
                "-d".to_owned(),
                "-s".to_owned(),
                session_name.clone(),
                "-c".to_owned(),
                wd,
                run_cmd,
            ]);
        } else {
            tmux_commands.push(vec![
                "split-window".to_owned(),
                "-t".to_owned(),
                session_name.clone(),
                "-h".to_owned(),
                "-c".to_owned(),
                wd,
                run_cmd,
            ]);
            tmux_commands.push(vec![
                "select-layout".to_owned(),
                "-t".to_owned(),
                session_name.clone(),
                "even-horizontal".to_owned(),
            ]);
        }
    }

    // Add the concise live WWPD -> Nexus communication history pane.
    let mut feed_cmd = format!("{bin} feed");
    for slot in &slots {
        let spec = format!("{}={}", slot.label, slot.log_path.display());
        feed_cmd.push(' ');
        feed_cmd.push_str(&shell_quote(&spec));
    }

    if slots.len() == 1 {
        // Side-by-side intuitive 2-pane view: Nexus session (left 62%) | WWPD -> Nexus feed (right 38%)
        tmux_commands.push(vec![
            "split-window".to_owned(),
            "-t".to_owned(),
            session_name.clone(),
            "-h".to_owned(),
            "-p".to_owned(),
            "38".to_owned(),
            feed_cmd,
        ]);
    } else {
        // Multi-agent fleet: parallel personas across top | unified WWPD -> Nexus feed across bottom (32%)
        tmux_commands.push(vec![
            "split-window".to_owned(),
            "-t".to_owned(),
            session_name.clone(),
            "-v".to_owned(),
            "-f".to_owned(),
            "-p".to_owned(),
            "32".to_owned(),
            feed_cmd,
        ]);
    }

    // Return focus to pane 0 (first Nexus session) so the developer can type their initial prompt immediately.
    tmux_commands.push(vec![
        "select-pane".to_owned(),
        "-t".to_owned(),
        format!("{session_name}:0.0"),
    ]);

    Ok(FleetPlan {
        session_name,
        log_dir,
        slots,
        tmux_commands,
    })
}

/// Run `wwpd fleet`.
pub fn run_fleet(args: &FleetArgs) -> Result<(), AppError> {
    let wwpd_bin = env::current_exe().unwrap_or_else(|_| PathBuf::from("wwpd"));
    let default_workdir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    let mut effective_args = args.clone();
    let requested_name = sanitize_session_name(&args.session_name)?;
    if !args.dry_run {
        let existing = list_tmux_sessions();
        if existing.iter().any(|s| s == &requested_name) {
            if args.replace {
                let status = Command::new("tmux")
                    .args(["kill-session", "-t", &requested_name])
                    .status()
                    .map_err(|err| AppError::io("failed to replace existing tmux session", err))?;
                if !status.success() {
                    return Err(AppError::io(
                        format!("could not kill existing tmux session `{requested_name}`"),
                        std::io::Error::other("tmux kill-session failed"),
                    ));
                }
            } else {
                effective_args.session_name = pick_unique_session_name(&requested_name, &existing);
            }
        }
    }

    let plan = build_fleet_plan(&effective_args, &wwpd_bin, &default_workdir)?;

    if args.dry_run {
        let mut out = format!(
            "wwpd fleet (dry-run)  session: {}  agents: {}\n",
            plan.session_name,
            plan.slots.len()
        );
        out.push_str(&format!("audit log dir: {}\n\n", plan.log_dir.display()));
        for cmd in &plan.tmux_commands {
            let line = cmd
                .iter()
                .map(|part| {
                    if part.contains(' ') || part.contains('\'') {
                        shell_quote(part)
                    } else {
                        part.clone()
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            out.push_str(&format!("tmux {line}\n"));
        }
        crate::output::write_stdout(&out)?;
        return Ok(());
    }

    ensure_log_dir(&plan.log_dir)?;
    // Reset per-slot audit logs for this fresh fleet session so the live feed
    // pane shows only this run's WWPD -> Nexus communication history.
    for slot in &plan.slots {
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&slot.log_path).map_err(|err| {
            AppError::io(
                format!(
                    "could not initialize log file `{}`",
                    slot.log_path.display()
                ),
                err,
            )
        })?;
    }

    for cmd in &plan.tmux_commands {
        let status = Command::new("tmux")
            .args(cmd)
            .status()
            .map_err(|err| AppError::io("failed to run `tmux` (is tmux installed?)", err))?;
        if !status.success() {
            return Err(AppError::io(
                format!(
                    "tmux command failed (`tmux {}`) with status {status}",
                    cmd.first().map(String::as_str).unwrap_or("")
                ),
                std::io::Error::other("tmux exited non-zero"),
            ));
        }
    }

    if args.no_attach {
        let summary = format!(
            "wwpd fleet started in tmux session `{}` ({} agent{}, audit logs in {})\nAttach with: tmux attach -t {}\n",
            plan.session_name,
            plan.slots.len(),
            if plan.slots.len() == 1 { "" } else { "s" },
            plan.log_dir.display(),
            plan.session_name,
        );
        crate::output::write_stdout(&summary)?;
        return Ok(());
    }

    let attach_cmd = if env::var_os("TMUX").is_some() {
        vec!["switch-client", "-t", &plan.session_name]
    } else {
        vec!["attach-session", "-t", &plan.session_name]
    };
    let status = Command::new("tmux")
        .args(&attach_cmd)
        .status()
        .map_err(|err| AppError::io("failed to attach to tmux session", err))?;
    if !status.success() {
        return Err(AppError::io(
            format!("could not attach to tmux session `{}`", plan.session_name),
            std::io::Error::other("tmux attach failed"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_args(personas: &str) -> FleetArgs {
        FleetArgs {
            personas: personas.to_owned(),
            session_name: "wwpd-demo".to_owned(),
            replace: false,
            workdirs: Vec::new(),
            log_dir: Some(PathBuf::from("/tmp/wwpd-test-logs")),
            auto: true,
            auto_delay_ms: 1500,
            max_auto_turns: 8,
            dry_run_auto: false,
            model: "auto".to_owned(),
            base_url: crate::cli::DEFAULT_BASE_URL.to_owned(),
            offline: false,
            prefer_nexus: true,
            dry_run: true,
            no_attach: true,
            command: vec!["claude".to_owned()],
        }
    }

    #[test]
    fn single_persona_builds_two_pane_nexus_plus_feed_layout() {
        let plan = build_fleet_plan(
            &sample_args("poteto"),
            Path::new("/usr/local/bin/wwpd"),
            Path::new("/work/game"),
        )
        .expect("plan");
        assert_eq!(plan.slots.len(), 1);
        assert_eq!(plan.slots[0].label, "poteto-1");
        // new-session + side-by-side feed split + select-pane 0
        assert_eq!(plan.tmux_commands.len(), 3);
        assert_eq!(plan.tmux_commands[0][0], "new-session");
        assert!(plan.tmux_commands[0]
            .last()
            .unwrap()
            .contains(" run --no-banner "));
        assert!(plan.tmux_commands[1].contains(&"-h".to_owned()));
        assert!(plan.tmux_commands[1].last().unwrap().contains("feed"));
    }

    #[test]
    fn multi_persona_fleet_spawns_poteto_and_xqc_with_unified_feed() {
        let plan = build_fleet_plan(
            &sample_args("poteto,xqc,poteto"),
            Path::new("/usr/local/bin/wwpd"),
            Path::new("/work/game"),
        )
        .expect("plan");
        assert_eq!(
            plan.slots
                .iter()
                .map(|s| s.label.as_str())
                .collect::<Vec<_>>(),
            vec!["poteto-1", "xqc-1", "poteto-2"]
        );
        let feed_split = plan
            .tmux_commands
            .iter()
            .find(|cmd| cmd.last().is_some_and(|s| s.contains(" feed ")))
            .expect("unified feed pane");
        assert!(feed_split.contains(&"-v".to_owned()));
        let feed_cmd = feed_split.last().unwrap();
        assert!(feed_cmd.contains("poteto-1="));
        assert!(feed_cmd.contains("xqc-1="));
        assert!(feed_cmd.contains("poteto-2="));
    }

    #[test]
    fn rejects_invalid_session_name_or_unknown_persona() {
        let mut bad_name = sample_args("poteto");
        bad_name.session_name = "bad;rm -rf /".to_owned();
        assert!(build_fleet_plan(&bad_name, Path::new("wwpd"), Path::new(".")).is_err());

        let bad_persona = sample_args("poteto,does-not-exist");
        assert!(build_fleet_plan(&bad_persona, Path::new("wwpd"), Path::new(".")).is_err());
    }

    #[test]
    fn unique_session_name_auto_suffixes_when_already_taken() {
        assert_eq!(
            pick_unique_session_name("wwpd-fleet", &["other".to_owned()]),
            "wwpd-fleet"
        );
        assert_eq!(
            pick_unique_session_name("wwpd-fleet", &["wwpd-fleet".to_owned()]),
            "wwpd-fleet-2"
        );
        assert_eq!(
            pick_unique_session_name(
                "wwpd-fleet",
                &[
                    "wwpd-fleet".to_owned(),
                    "wwpd-fleet-2".to_owned(),
                    "wwpd-fleet-3".to_owned(),
                ]
            ),
            "wwpd-fleet-4"
        );
    }

    #[test]
    fn forwards_claude_config_dir_into_tmux_pane_commands() {
        let plan = build_fleet_plan_with_config(
            &sample_args("poteto"),
            Path::new("/usr/local/bin/wwpd"),
            Path::new("/work/game"),
            Some("/Users/dev/.claude-nexus-wwpd"),
        )
        .expect("plan");
        let pane_cmd = plan.tmux_commands[0].last().unwrap();
        assert!(
            pane_cmd.starts_with("CLAUDE_CONFIG_DIR='/Users/dev/.claude-nexus-wwpd' "),
            "unexpected pane cmd: {pane_cmd}"
        );
    }
}
