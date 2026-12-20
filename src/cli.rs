//! Command-line interface definitions for `wwpd`.

use std::path::PathBuf;

use clap::{ArgGroup, Args, Parser, Subcommand, ValueHint};

/// Default Fireworks OpenAI-compatible inference endpoint.
pub const DEFAULT_BASE_URL: &str = "https://api.fireworks.ai/inference/v1";
/// Default Fireworks Nexus router model.
pub const DEFAULT_MODEL: &str = "auto";
/// Default persona name.
pub const DEFAULT_PERSONA: &str = "poteto";

/// What Would Poteto Do — predict your next prompt and gate risky actions.
#[derive(Debug, Parser)]
#[command(
    name = "wwpd",
    version,
    about = "What Would Poteto Do — predict your next prompt and gate risky actions",
    propagate_version = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

/// Top-level subcommands.
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Suggest the top three prompts you would most likely type next
    Suggest(SuggestArgs),
    /// List, show, and scaffold personas
    Persona(PersonaArgs),
    /// Run a command in a PTY with live suggestions (Stage 2)
    Run(RunArgs),
    /// Watch the latest transcript and refresh suggestions (Stage 2)
    Watch(WatchArgs),
    /// Run a scripted end-to-end demo (Stage 2)
    Demo(DemoArgs),
    /// Benchmark latency and safety-gate accuracy (Stage 3)
    Bench(BenchArgs),
}

/// Options for `wwpd suggest`.
#[derive(Debug, Clone, Args)]
#[command(group(
    ArgGroup::new("context")
        .required(true)
        .multiple(true)
        .args(["session", "latest", "prompt", "assistant"])
))]
pub struct SuggestArgs {
    /// Claude Code JSONL transcript to read the current context from
    #[arg(
        long,
        value_name = "PATH",
        value_hint = ValueHint::FilePath,
        conflicts_with = "latest"
    )]
    pub session: Option<PathBuf>,

    /// Use the most recently modified transcript under --history-dir
    #[arg(long)]
    pub latest: bool,

    /// Override the current user prompt
    #[arg(long, value_name = "TEXT")]
    pub prompt: Option<String>,

    /// Override the assistant reply / context
    #[arg(long, value_name = "TEXT")]
    pub assistant: Option<String>,

    /// Persona name or path to a .toml persona file
    #[arg(long, value_name = "NAME_OR_PATH", default_value = DEFAULT_PERSONA)]
    pub persona: String,

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor (no network, no API key)
    #[arg(long)]
    pub offline: bool,

    /// Prefer the Fireworks Nexus CLI stored key over FIREWORKS_API_KEY
    #[arg(long)]
    pub prefer_nexus: bool,

    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// Directory containing Claude Code transcripts (default: ~/.claude/projects)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub history_dir: Option<PathBuf>,
}
#[derive(Debug, Clone, Args)]
pub struct PersonaArgs {
    #[command(subcommand)]
    pub command: PersonaCommand,
}

/// `wwpd persona` subcommands.
#[derive(Debug, Clone, Subcommand)]
pub enum PersonaCommand {
    /// List built-in and custom personas
    List,
    /// Show a persona's prompt, rules, and metadata
    Show(PersonaShowArgs),
    /// Write an editable persona template
    Init(PersonaInitArgs),
}

/// Arguments for `wwpd persona show`.
#[derive(Debug, Clone, Args)]
pub struct PersonaShowArgs {
    /// Persona name or path to a .toml persona file
    #[arg(value_name = "NAME_OR_PATH")]
    pub persona: String,
}

/// Arguments for `wwpd persona init`.
#[derive(Debug, Clone, Args)]
pub struct PersonaInitArgs {
    /// Name for the new persona (letters, digits, '-' and '_')
    #[arg(value_name = "NAME")]
    pub name: String,

    /// Output path (default: ./<name>.toml)
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    pub out: Option<PathBuf>,

    /// Overwrite an existing file
    #[arg(long)]
    pub force: bool,
}

/// Options for the Stage 2 `wwpd run` command.
#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    /// Persona name or path to a .toml persona file
    #[arg(long, value_name = "NAME_OR_PATH", default_value = DEFAULT_PERSONA)]
    pub persona: String,

    /// Start with WWPD Autopilot engaged (auto-send [SAFE] prompts)
    #[arg(long)]
    pub auto: bool,

    /// Cancelable countdown before autopilot sends a prompt
    #[arg(long, value_name = "MS", default_value_t = 2500)]
    pub auto_delay_ms: u64,

    /// Hard safety cap on consecutive autopilot turns
    #[arg(long, value_name = "N", default_value_t = 8)]
    pub max_auto_turns: usize,

    /// Log what autopilot would send without injecting into the PTY
    #[arg(long)]
    pub dry_run_auto: bool,

    /// Fallback PTY silence threshold when no JSONL transcript exists yet
    #[arg(long, value_name = "MS", default_value_t = 1200)]
    pub idle_ms: u64,

    /// Optional JSONL audit log of predictions, gate verdicts, and actions
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    pub log_file: Option<PathBuf>,

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor
    #[arg(long)]
    pub offline: bool,

    /// Prefer the Fireworks Nexus CLI stored key over FIREWORKS_API_KEY
    #[arg(long)]
    pub prefer_nexus: bool,

    /// Seed context from a specific Claude Code transcript
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    pub session: Option<PathBuf>,

    /// Directory containing Claude Code transcripts (default: ~/.claude/projects)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub history_dir: Option<PathBuf>,

    /// Command to run inside the PTY (after `--`; defaults to `claude`)
    #[arg(last = true, value_name = "COMMAND", allow_hyphen_values = true)]
    pub command: Vec<String>,
}

/// Options for the Stage 2 `wwpd watch` command.
#[derive(Debug, Clone, Args)]
pub struct WatchArgs {
    /// Specific Claude Code transcript to watch (default: latest)
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    pub session: Option<PathBuf>,

    /// Refresh interval in milliseconds
    #[arg(long, value_name = "MS", default_value_t = 1500)]
    pub interval_ms: u64,

    /// Render a single snapshot and exit
    #[arg(long)]
    pub once: bool,

    /// Persona name or path to a .toml persona file
    #[arg(long, value_name = "NAME_OR_PATH", default_value = DEFAULT_PERSONA)]
    pub persona: String,

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor
    #[arg(long)]
    pub offline: bool,

    /// Prefer the Fireworks Nexus CLI stored key over FIREWORKS_API_KEY
    #[arg(long)]
    pub prefer_nexus: bool,

    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// Directory containing Claude Code transcripts (default: ~/.claude/projects)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub history_dir: Option<PathBuf>,
}

/// Options for the Stage 2 `wwpd demo` command.
#[derive(Debug, Clone, Args)]
pub struct DemoArgs {
    /// Persona name or path to a .toml persona file
    #[arg(long, value_name = "NAME_OR_PATH", default_value = DEFAULT_PERSONA)]
    pub persona: String,

    /// Hands-free autopilot countdown demo (default: on)
    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub auto: bool,

    /// Disable autopilot auto-sending (manual review mode)
    #[arg(long = "no-auto", conflicts_with = "interactive")]
    pub no_auto: bool,

    /// Interactive manual review instead of autopilot
    #[arg(long, conflicts_with = "no_auto")]
    pub interactive: bool,

    /// Countdown before autopilot auto-sends each safe turn
    #[arg(long, value_name = "MS", default_value_t = 1800)]
    pub delay_ms: u64,

    /// Show poteto vs strict vs ship side by side on every turn
    #[arg(long)]
    pub compare_personas: bool,

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor
    #[arg(long)]
    pub offline: bool,

    /// Force online mode (fail if no API key is available)
    #[arg(long, conflicts_with = "offline")]
    pub live: bool,

    /// Prefer the Fireworks Nexus CLI stored key over FIREWORKS_API_KEY
    #[arg(long)]
    pub prefer_nexus: bool,

    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// Directory containing Claude Code transcripts (default: ~/.claude/projects)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub history_dir: Option<PathBuf>,
}

/// Options for the Stage 3 `wwpd bench` command.
#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    /// Number of measured runs
    #[arg(long, value_name = "N", default_value_t = 5)]
    pub runs: usize,

    /// Persona name or path to a .toml persona file
    #[arg(long, value_name = "NAME_OR_PATH", default_value = DEFAULT_PERSONA)]
    pub persona: String,

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor
    #[arg(long)]
    pub offline: bool,

    /// Prefer the Fireworks Nexus CLI stored key over FIREWORKS_API_KEY
    #[arg(long)]
    pub prefer_nexus: bool,

    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// Directory containing Claude Code transcripts (default: ~/.claude/projects)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub history_dir: Option<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn suggest_requires_context() {
        let parsed = Cli::try_parse_from(["wwpd", "suggest", "--offline"]);
        assert!(parsed.is_err());
    }

    #[test]
    fn suggest_parses_offline_prompt() {
        let parsed = Cli::try_parse_from([
            "wwpd",
            "suggest",
            "--offline",
            "--prompt",
            "run the tests",
            "--assistant",
            "Done.",
            "--json",
        ])
        .expect("valid args");
        match parsed.command {
            Commands::Suggest(args) => {
                assert!(args.offline);
                assert!(args.json);
                assert_eq!(args.prompt.as_deref(), Some("run the tests"));
                assert_eq!(args.persona, "poteto");
                assert_eq!(args.model, "auto");
                assert_eq!(args.base_url, DEFAULT_BASE_URL);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn session_and_latest_conflict() {
        let parsed = Cli::try_parse_from([
            "wwpd",
            "suggest",
            "--session",
            "a.jsonl",
            "--latest",
            "--offline",
        ]);
        assert!(parsed.is_err());
    }

    #[test]
    fn run_parses_autopilot_flags_and_trailing_command() {
        let parsed = Cli::try_parse_from([
            "wwpd",
            "run",
            "--auto",
            "--persona",
            "strict",
            "--auto-delay-ms",
            "900",
            "--max-auto-turns",
            "4",
            "--dry-run-auto",
            "--idle-ms",
            "300",
            "--log-file",
            "audit.jsonl",
            "--offline",
            "--",
            "claude",
            "--model",
            "auto",
        ])
        .expect("valid run args");
        match parsed.command {
            Commands::Run(args) => {
                assert!(args.auto);
                assert_eq!(args.persona, "strict");
                assert_eq!(args.auto_delay_ms, 900);
                assert_eq!(args.max_auto_turns, 4);
                assert!(args.dry_run_auto);
                assert_eq!(args.idle_ms, 300);
                assert_eq!(
                    args.log_file.as_deref(),
                    Some(std::path::Path::new("audit.jsonl"))
                );
                assert!(args.offline);
                assert_eq!(args.command, vec!["claude", "--model", "auto"]);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn watch_parses_once_flag() {
        let parsed = Cli::try_parse_from(["wwpd", "watch", "--once", "--offline"])
            .expect("valid watch args");
        match parsed.command {
            Commands::Watch(args) => {
                assert!(args.once);
                assert!(args.offline);
                assert_eq!(args.interval_ms, 1500);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn demo_defaults_to_auto_and_supports_manual_modes() {
        let parsed = Cli::try_parse_from(["wwpd", "demo"]).expect("valid demo args");
        match parsed.command {
            Commands::Demo(args) => {
                assert!(args.auto);
                assert!(!args.no_auto);
                assert!(!args.interactive);
                assert_eq!(args.delay_ms, 1800);
                assert!(!args.compare_personas);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let parsed = Cli::try_parse_from([
            "wwpd",
            "demo",
            "--offline",
            "--no-auto",
            "--compare-personas",
            "--delay-ms",
            "250",
        ])
        .expect("valid manual demo args");
        match parsed.command {
            Commands::Demo(args) => {
                assert!(args.no_auto);
                assert!(args.compare_personas);
                assert_eq!(args.delay_ms, 250);
                assert!(args.offline);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let interactive =
            Cli::try_parse_from(["wwpd", "demo", "--interactive"]).expect("interactive parses");
        match interactive.command {
            Commands::Demo(args) => assert!(args.interactive),
            other => panic!("unexpected command: {other:?}"),
        }

        assert!(Cli::try_parse_from(["wwpd", "demo", "--no-auto", "--interactive"]).is_err());
        assert!(Cli::try_parse_from(["wwpd", "demo", "--offline", "--live"]).is_err());
    }
}
