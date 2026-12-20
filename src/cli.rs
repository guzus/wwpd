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

    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// Directory containing Claude Code transcripts (default: ~/.claude/projects)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub history_dir: Option<PathBuf>,
}

/// Options for `wwpd persona`.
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

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor
    #[arg(long)]
    pub offline: bool,

    /// Seed context from a specific Claude Code transcript
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    pub session: Option<PathBuf>,

    /// Directory containing Claude Code transcripts (default: ~/.claude/projects)
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    pub history_dir: Option<PathBuf>,

    /// Command to run inside the PTY (after `--`)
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

    /// Model id ("auto" lets the Fireworks router choose)
    #[arg(long, value_name = "ID", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// OpenAI-compatible API base URL
    #[arg(long, value_name = "URL", default_value = DEFAULT_BASE_URL)]
    pub base_url: String,

    /// Use the deterministic local predictor
    #[arg(long)]
    pub offline: bool,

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
}
