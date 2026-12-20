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
    /// Run a command in a PTY with live suggestions and optional autopilot
    Run(RunArgs),
    /// Watch the latest transcript and refresh suggestions
    Watch(WatchArgs),
    /// Run a scripted end-to-end demo
    Demo(DemoArgs),
    /// Benchmark intent accuracy, safety-gate behavior, and latency
    Bench(BenchArgs),
    /// Show a concise live WWPD -> Nexus communication timeline from audit logs
    Feed(FeedArgs),
    /// Launch a single session or parallel Poteto/xQc fleet inside tmux with a live feed pane
    Fleet(FleetArgs),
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

/// Options for `wwpd run`.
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

    /// Suppress inline stdout status banners/notices (used by `wwpd fleet` so full-screen TUIs like Claude Code stay intact)
    #[arg(long)]
    pub no_banner: bool,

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

/// Options for `wwpd watch`.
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

/// Options for `wwpd demo`.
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

    /// Show poteto vs xqc vs strict vs ship side by side on every turn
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

/// Options for `wwpd bench`.
#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    /// Fixture source: `builtin` (12 sanitized turns) or a path to a JSON fixture or transcript directory
    #[arg(
        long,
        value_name = "BUILTIN_OR_PATH",
        default_value = "builtin",
        conflicts_with = "claude_dir"
    )]
    pub fixture: String,

    /// Evaluate leak-free on real Claude Code JSONL transcripts in this directory
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub claude_dir: Option<PathBuf>,

    /// Persona name or path to a .toml persona file
    #[arg(long, value_name = "NAME_OR_PATH", default_value = DEFAULT_PERSONA)]
    pub persona: String,

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// Optional second model id to benchmark side-by-side on the exact same turns
    #[arg(long, value_name = "ID")]
    pub compare_model: Option<String>,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor (no network, no API key)
    #[arg(long)]
    pub offline: bool,

    /// Prefer the Fireworks Nexus CLI stored key over FIREWORKS_API_KEY
    #[arg(long)]
    pub prefer_nexus: bool,

    /// Maximum number of turns to evaluate (default: all fixture turns, or 20 with --claude-dir)
    #[arg(long, value_name = "N")]
    pub limit: Option<usize>,

    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// Write a Markdown benchmark report to this path
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    pub markdown_out: Option<PathBuf>,
}

/// Options for `wwpd feed`.
#[derive(Debug, Clone, Args)]
pub struct FeedArgs {
    /// One or more JSONL audit logs (either `PATH` or `label=PATH`)
    #[arg(required = true, value_name = "LOG")]
    pub logs: Vec<String>,

    /// Render a single snapshot and exit
    #[arg(long)]
    pub once: bool,

    /// Maximum recent WWPD -> Nexus messages to display
    #[arg(long, value_name = "N", default_value_t = 24)]
    pub limit: usize,

    /// Refresh interval in milliseconds
    #[arg(long, value_name = "MS", default_value_t = 250)]
    pub interval_ms: u64,
}

/// Options for `wwpd fleet`.
#[derive(Debug, Clone, Args)]
pub struct FleetArgs {
    /// Comma-separated personas to spawn (e.g. `poteto` or `poteto,xqc,poteto`)
    #[arg(long, value_name = "LIST", default_value = "poteto,xqc")]
    pub personas: String,

    /// tmux session name to create (auto-suffixed if already in use unless --replace)
    #[arg(long, value_name = "NAME", default_value = "wwpd-fleet")]
    pub session_name: String,

    /// Kill and recreate an existing tmux session with the same name instead of auto-suffixing
    #[arg(long)]
    pub replace: bool,

    /// Optional working directories for each slot (repeatable; defaults to current dir)
    #[arg(long = "workdir", value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub workdirs: Vec<PathBuf>,

    /// Directory for per-agent JSONL audit logs (default: temp dir)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub log_dir: Option<PathBuf>,

    /// Start every agent with WWPD Autopilot engaged (default: on)
    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub auto: bool,

    /// Cancelable countdown before autopilot sends a prompt
    #[arg(long, value_name = "MS", default_value_t = 2000)]
    pub auto_delay_ms: u64,

    /// Hard safety cap on consecutive autopilot turns per agent
    #[arg(long, value_name = "N", default_value_t = 8)]
    pub max_auto_turns: usize,

    /// Log what autopilot would send without injecting into the PTY
    #[arg(long)]
    pub dry_run_auto: bool,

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

    /// Print the generated tmux plan without running tmux
    #[arg(long)]
    pub dry_run: bool,

    /// Create the detached tmux session without attaching immediately
    #[arg(long)]
    pub no_attach: bool,

    /// Command to run inside each agent pane (after `--`; defaults to `claude`)
    #[arg(last = true, value_name = "COMMAND", allow_hyphen_values = true)]
    pub command: Vec<String>,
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
    fn bench_parses_flags_and_defaults() {
        let parsed = Cli::try_parse_from(["wwpd", "bench"]).expect("valid bench args");
        match parsed.command {
            Commands::Bench(args) => {
                assert_eq!(args.fixture, "builtin");
                assert!(args.claude_dir.is_none());
                assert_eq!(args.persona, "poteto");
                assert_eq!(args.model, "auto");
                assert!(args.compare_model.is_none());
                assert_eq!(args.base_url, DEFAULT_BASE_URL);
                assert!(!args.offline);
                assert!(!args.prefer_nexus);
                assert!(args.limit.is_none());
                assert!(!args.json);
                assert!(args.markdown_out.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let parsed = Cli::try_parse_from([
            "wwpd",
            "bench",
            "--fixture",
            "custom.json",
            "--persona",
            "strict",
            "--model",
            "m1",
            "--compare-model",
            "m2",
            "--base-url",
            "https://example.test/v1",
            "--offline",
            "--prefer-nexus",
            "--limit",
            "7",
            "--json",
            "--markdown-out",
            "out/bench.md",
        ])
        .expect("valid bench args");
        match parsed.command {
            Commands::Bench(args) => {
                assert_eq!(args.fixture, "custom.json");
                assert_eq!(args.persona, "strict");
                assert_eq!(args.model, "m1");
                assert_eq!(args.compare_model.as_deref(), Some("m2"));
                assert_eq!(args.base_url, "https://example.test/v1");
                assert!(args.offline);
                assert!(args.prefer_nexus);
                assert_eq!(args.limit, Some(7));
                assert!(args.json);
                assert_eq!(
                    args.markdown_out.as_deref(),
                    Some(std::path::Path::new("out/bench.md"))
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let dir = Cli::try_parse_from(["wwpd", "bench", "--claude-dir", "/tmp/transcripts"])
            .expect("claude-dir parses");
        match dir.command {
            Commands::Bench(args) => {
                assert_eq!(
                    args.claude_dir.as_deref(),
                    Some(std::path::Path::new("/tmp/transcripts"))
                );
                assert_eq!(args.fixture, "builtin");
            }
            other => panic!("unexpected command: {other:?}"),
        }
        assert!(Cli::try_parse_from([
            "wwpd",
            "bench",
            "--fixture",
            "custom.json",
            "--claude-dir",
            "/tmp"
        ])
        .is_err());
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
