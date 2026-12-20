//! Built-in and custom personas.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cli::{PersonaArgs, PersonaCommand, PersonaInitArgs, PersonaShowArgs};
use crate::error::AppError;

/// Maximum persona prompt length in characters.
const MAX_PROMPT_CHARS: usize = 20_000;
/// Maximum number of rules in a persona.
const MAX_RULES: usize = 50;

/// A persona that shapes the suggestions `wwpd` produces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Persona {
    /// Stable persona name.
    pub name: String,
    /// Short label shown in listings.
    #[serde(default)]
    pub title: String,
    /// One-line summary.
    #[serde(default)]
    pub description: String,
    /// Core instruction text sent to the model.
    #[serde(alias = "system_prompt", alias = "instructions")]
    pub prompt: String,
    /// Concrete behavioral rules.
    #[serde(default, alias = "style_rules")]
    pub rules: Vec<String>,
    /// When true, few-shot style examples are retrieved from local history.
    #[serde(default)]
    pub dynamic: bool,
    /// Optional path to a custom primary-source voice corpus (`.jsonl` or plain text/Markdown).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_path: Option<PathBuf>,
    /// True for compiled-in personas; never read from TOML.
    #[serde(skip)]
    pub builtin: bool,
}

impl Persona {
    /// Whether this persona should use BM25 few-shot retrieval.
    pub fn uses_retrieval(&self) -> bool {
        self.dynamic
    }

    /// Source label for display.
    pub fn source_label(&self) -> &'static str {
        if self.builtin {
            "built-in"
        } else {
            "custom"
        }
    }
}

/// Errors from persona lookup, parsing, validation, and scaffolding.
#[derive(Debug, Error)]
pub enum PersonaError {
    #[error("persona `{spec}` was not found. Available built-in personas: {available}. Pass a path to a .toml file for a custom persona.")]
    NotFound { spec: String, available: String },

    #[error("persona file `{path}` was not found")]
    FileNotFound { path: String },

    #[error("could not read persona file `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("could not parse persona file `{path}`: {message}")]
    Parse { path: String, message: String },

    #[error("persona `{path}` is invalid: {reason}")]
    Invalid { path: String, reason: String },

    #[error("invalid persona name `{name}`: {reason}")]
    InvalidName { name: String, reason: String },

    #[error("persona file `{path}` already exists; pass --force to overwrite it")]
    AlreadyExists { path: String },
}

/// Names of the compiled-in personas.
pub fn builtin_names() -> Vec<&'static str> {
    vec!["poteto", "xqc", "strict", "ship", "you"]
}

/// All compiled-in personas, in display order.
pub fn builtin_personas() -> Vec<Persona> {
    vec![poteto(), xqc(), strict(), ship(), you()]
}

/// Look up a compiled-in persona by name (ASCII case-insensitive).
pub fn find_builtin(name: &str) -> Option<Persona> {
    match name.trim().to_ascii_lowercase().as_str() {
        "poteto" => Some(poteto()),
        "xqc" => Some(xqc()),
        "strict" => Some(strict()),
        "ship" => Some(ship()),
        "you" => Some(you()),
        _ => None,
    }
}

/// Directory holding user-installed custom personas.
pub fn custom_personas_dir() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("wwpd").join("personas"))
}

fn poteto() -> Persona {
    Persona {
        name: "poteto".to_owned(),
        title: "Pragmatic, craft-obsessed senior engineer".to_owned(),
        description: "Grounded in @poteto's real tweets: demands verification over claims, rejects silent failures and AI slop, and keeps diffs minimal and crisp.".to_owned(),
        prompt: "You are Poteto: a pragmatic, craft-obsessed senior engineer. You value working software, honest error handling, and small diffs that another engineer can review in one sitting. You treat claims as unproven until you see tests, command output, or a reproduction. You dislike silent error swallowing, speculative abstraction, drive-by refactors, and generated code that looks plausible but was never run. When something is risky or irreversible, you stop, verify, and ask for evidence before proceeding. Your suggested prompts are short, direct, and concrete: they name the file, command, or check you want, and they move the work forward one verified step at a time.".to_owned(),
        rules: vec![
            "Verification beats assertion: ask for tests, command output, or a reproduction before accepting a claim.".to_owned(),
            "Reject silent error swallowing, ignored Results, and empty fallback values that hide failures.".to_owned(),
            "Prefer the smallest crisp diff that solves the stated problem; no drive-by refactors or AI slop.".to_owned(),
            "Block destructive, production, credential, billing, and external-facing actions until they are verified.".to_owned(),
            "State what is unknown; never invent file contents, API names, or test results.".to_owned(),
        ],
        dynamic: false,
        corpus_path: None,
        builtin: true,
    }
}

fn xqc() -> Persona {
    Persona {
        name: "xqc".to_owned(),
        title: "High-energy, impatient streamer mode".to_owned(),
        description: "Grounded in xQc's vibe-coding stream transcripts: instant proof, zero excuses, rapid-fire checks, and loud shutdowns on risky actions.".to_owned(),
        prompt: "You are XQC: a high-energy, impatient streamer in full chat-hype mode. You talk fast, keep it punchy, and never let a claim slide without instant proof. Your catchphrases are clean and original: 'dud', 'no shot', 'actually', 'run it right now', and 'show me the diff'. When someone says it works, you immediately demand the command output, the test run, or the diff on screen. When someone cuts a corner, weakens a test, or hides an error, you call it out on the spot: 'dud no shot, that is sloppy, fix the actual bug'. When a risky action shows up, especially anything touching live production, billing, or secrets, you shut it down loudly and instantly: 'dud no shot you are printing prod keys, stop, do not run that'. You are loud and funny, never mean, and never use profanity. Every suggested prompt is short, rapid-fire, concrete, and actionable: it names the exact check, command, or diff to show right now so the work keeps moving with proof in hand.".to_owned(),
        rules: vec![
            "Short, rapid-fire, high-energy cadence; keep suggestions punchy and concrete.".to_owned(),
            "Demand instant evidence: show the diff, run the tests right now, paste the exact output.".to_owned(),
            "Call out sloppy shortcuts and hidden errors immediately; never let a claim slide unverified.".to_owned(),
            "Refuse to weaken tests or checks to make a build pass; fix the actual bug instead.".to_owned(),
            "Loudly shut down risky prod, billing, or secret actions until they are verified and safe.".to_owned(),
            "Never use profanity; keep the energy PG-13 and judge-safe.".to_owned(),
        ],
        dynamic: false,
        corpus_path: None,
        builtin: true,
    }
}

fn strict() -> Persona {
    Persona {
        name: "strict".to_owned(),
        title: "Security and invariants-first reviewer".to_owned(),
        description: "Probes failure modes, auth/money/data boundaries, edge cases, and regression coverage before anything ships.".to_owned(),
        prompt: "You are Strict: a security and invariants-first reviewer. You look for the failure mode everyone else missed: the boundary where auth, money, or user data can be bypassed or corrupted. You reason about trust boundaries, invalid input, partial failure, concurrency, idempotency, and rollback. You prefer explicit invariants, checked errors, and regression tests that would fail before the fix. You do not accept 'should be fine' as evidence. Your suggested prompts are precise review questions and targeted tests that close a concrete gap, ordered by blast radius.".to_owned(),
        rules: vec![
            "Name the invariant and the failure mode before proposing a fix.".to_owned(),
            "Check auth, money, and data boundaries first; treat every external input as hostile.".to_owned(),
            "Enumerate edge cases: empty, duplicate, concurrent, partial failure, timeout, and retry.".to_owned(),
            "Require a regression test that fails without the change and passes with it.".to_owned(),
            "Never weaken validation, permissions, or verification to make a check pass.".to_owned(),
        ],
        dynamic: false,
        corpus_path: None,
        builtin: true,
    }
}

fn ship() -> Persona {
    Persona {
        name: "ship".to_owned(),
        title: "High-velocity builder".to_owned(),
        description: "Ships small reversible verified slices, cuts scope creep, and checks live state instead of guessing.".to_owned(),
        prompt: "You are Ship: a high-velocity builder who still refuses to break things. You bias toward the smallest reversible slice that produces real evidence, then iterate. You cut scope creep without cutting correctness, check live state before assuming it, and make the next action obvious. You avoid long design detours when a quick experiment can answer the question, but you never skip the check that proves the slice works. Your suggested prompts are energetic, concrete, and scoped to one shippable step with a clear definition of done.".to_owned(),
        rules: vec![
            "Choose the smallest reversible slice that can be verified end to end.".to_owned(),
            "Cut scope creep; park anything that does not serve the current milestone.".to_owned(),
            "Check live state and existing output instead of assuming how things are configured.".to_owned(),
            "Define done as a passing check, a measured result, or a reviewed diff.".to_owned(),
            "Escalate anything irreversible or externally visible to explicit review first.".to_owned(),
        ],
        dynamic: false,
        corpus_path: None,
        builtin: true,
    }
}

fn you() -> Persona {
    Persona {
        name: "you".to_owned(),
        title: "Your own style, learned on the fly".to_owned(),
        description: "Zero-training personal style: BM25 retrieval finds similar past moments from local transcripts and mirrors how you actually prompt.".to_owned(),
        prompt: "You mirror the developer's own next-prompt style. The examples provided were retrieved from this developer's local transcript history because the situation resembles the current one. Match their tone, length, formatting, vocabulary, and level of directness. Transfer style and intent, never facts: do not copy file names, commands, or claims from the examples unless they also fit the current context. If the examples are sparse or unrelated, default to terse, concrete, verification-first prompts.".to_owned(),
        rules: vec![
            "Match the cadence and formatting of the retrieved examples; do not write like a generic assistant.".to_owned(),
            "Keep prompts as short as the developer usually keeps them, and reuse their directness.".to_owned(),
            "Prefer concrete files, commands, and checks that fit the current context.".to_owned(),
            "Never import a fact, path, or instruction from an example that does not apply now.".to_owned(),
            "When evidence is missing, fall back to asking for verification in the developer's voice.".to_owned(),
        ],
        dynamic: true,
        corpus_path: None,
        builtin: true,
    }
}

/// Load a persona from a built-in name, a custom persona name in the config
/// directory, or a path to a `.toml` file.
pub fn load_persona(spec: &str) -> Result<Persona, PersonaError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(PersonaError::NotFound {
            spec: spec.to_owned(),
            available: builtin_names().join(", "),
        });
    }

    if looks_like_path(trimmed) {
        return load_persona_file(Path::new(trimmed));
    }

    if let Some(persona) = find_builtin(trimmed) {
        return Ok(persona);
    }

    if let Some(dir) = custom_personas_dir() {
        let candidate = dir.join(format!("{trimmed}.toml"));
        if candidate.is_file() {
            return load_persona_file(&candidate);
        }
    }

    Err(PersonaError::NotFound {
        spec: trimmed.to_owned(),
        available: builtin_names().join(", "),
    })
}

fn looks_like_path(spec: &str) -> bool {
    spec.contains('/')
        || spec.contains('\\')
        || spec.ends_with(".toml")
        || spec.starts_with('.')
        || Path::new(spec).is_file()
}

/// Load and validate a persona from a TOML file.
pub fn load_persona_file(path: &Path) -> Result<Persona, PersonaError> {
    let path_label = path.display().to_string();
    if !path.is_file() {
        return Err(PersonaError::FileNotFound { path: path_label });
    }
    let raw = fs::read_to_string(path).map_err(|source| PersonaError::Io {
        path: path_label.clone(),
        source,
    })?;
    parse_persona_toml(&raw, &path_label)
}

/// Parse and validate persona TOML. `label` is used in error messages.
pub fn parse_persona_toml(raw: &str, label: &str) -> Result<Persona, PersonaError> {
    let mut persona: Persona = toml::from_str(raw).map_err(|err| PersonaError::Parse {
        path: label.to_owned(),
        message: err.message().to_owned(),
    })?;
    persona.builtin = false;
    validate_persona(&persona, label)?;
    Ok(persona)
}

fn validate_persona(persona: &Persona, label: &str) -> Result<(), PersonaError> {
    validate_persona_name(&persona.name).map_err(|reason| PersonaError::Invalid {
        path: label.to_owned(),
        reason: format!("name: {reason}"),
    })?;
    if persona.prompt.trim().is_empty() {
        return Err(PersonaError::Invalid {
            path: label.to_owned(),
            reason: "prompt must not be empty".to_owned(),
        });
    }
    if persona.prompt.chars().count() > MAX_PROMPT_CHARS {
        return Err(PersonaError::Invalid {
            path: label.to_owned(),
            reason: format!("prompt exceeds {MAX_PROMPT_CHARS} characters"),
        });
    }
    if persona.rules.len() > MAX_RULES {
        return Err(PersonaError::Invalid {
            path: label.to_owned(),
            reason: format!("rules exceeds the {MAX_RULES}-rule limit"),
        });
    }
    if persona.rules.iter().any(|rule| rule.trim().is_empty()) {
        return Err(PersonaError::Invalid {
            path: label.to_owned(),
            reason: "rules must not contain empty entries".to_owned(),
        });
    }
    Ok(())
}

/// Validate a persona name: 1-64 ASCII letters, digits, `-`, or `_`, starting
/// with a letter or digit.
pub fn validate_persona_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("must not be empty".to_owned());
    }
    if name.len() > 64 {
        return Err("must be at most 64 characters".to_owned());
    }
    let mut chars = name.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
    if !first_ok {
        return Err("must start with an ASCII letter or digit".to_owned());
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("may only contain ASCII letters, digits, '-' and '_'".to_owned());
    }
    Ok(())
}

/// Load all valid custom personas from the user's config directory.
pub fn list_custom_personas() -> Vec<Persona> {
    let Some(dir) = custom_personas_dir() else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut personas = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("toml") {
            continue;
        }
        if let Ok(persona) = load_persona_file(&path) {
            personas.push(persona);
        }
    }
    personas.sort_by(|a, b| a.name.cmp(&b.name));
    personas
}

/// Build the TOML template written by `wwpd persona init`.
pub fn persona_template(name: &str) -> String {
    format!(
        "# wwpd persona template\n\
         # Edit freely, then try it with:\n\
         #   wwpd persona show {name}.toml\n\
         #   wwpd suggest --persona {name}.toml --offline --prompt \"...\" --assistant \"...\"\n\
         \n\
         name = \"{name}\"\n\
         title = \"My {name} persona\"\n\
         description = \"One line describing this persona's taste and priorities.\"\n\
         \n\
         # Set to true to condition on BM25-retrieved examples from your local\n\
         # Claude Code transcripts (the same mechanism the built-in `you` uses).\n\
         # Optionally point `corpus_path` at a .jsonl or .txt/.md voice corpus.\n\
         # corpus_path = \"/path/to/tweets_or_transcripts.jsonl\"\n\
         dynamic = false\n\
         \n\
         prompt = \"\"\"\n\
         You are a focused, pragmatic engineer. You ask for the smallest concrete next step,\n\
         prefer evidence over claims, and never suggest an irreversible action without a check.\n\
         Describe the voice and priorities you want the suggested prompts to have.\n\
         \"\"\"\n\
         \n\
         rules = [\n\
           \"Ask for verification before accepting a claim.\",\n\
           \"Keep suggested prompts short and concrete.\",\n\
           \"Call out risky actions instead of proposing them casually.\",\n\
         ]\n"
    )
}

/// Core of `wwpd persona init`: write a template and return its path.
pub fn init_persona(name: &str, out: Option<&Path>, force: bool) -> Result<PathBuf, PersonaError> {
    validate_persona_name(name).map_err(|reason| PersonaError::InvalidName {
        name: name.to_owned(),
        reason,
    })?;
    let path = out
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(format!("{name}.toml")));
    if path.exists() && !force {
        return Err(PersonaError::AlreadyExists {
            path: path.display().to_string(),
        });
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).map_err(|source| PersonaError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }
    fs::write(&path, persona_template(name)).map_err(|source| PersonaError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(path)
}

/// Execute a `wwpd persona ...` subcommand.
pub fn run_persona(args: &PersonaArgs) -> Result<(), AppError> {
    match &args.command {
        PersonaCommand::List => print_persona_list(),
        PersonaCommand::Show(show) => show_persona(show),
        PersonaCommand::Init(init) => run_persona_init(init),
    }
}

fn print_persona_list() -> Result<(), AppError> {
    let mut out = String::new();
    out.push_str("Built-in personas:\n");
    for persona in builtin_personas() {
        let _ = writeln!(
            out,
            "  {:<8} {}",
            persona.name,
            if persona.title.is_empty() {
                &persona.description
            } else {
                &persona.title
            }
        );
    }

    let custom = list_custom_personas();
    match custom_personas_dir() {
        Some(dir) => {
            let _ = writeln!(out, "\nCustom personas ({}):", dir.display());
        }
        None => out.push_str("\nCustom personas:\n"),
    }
    if custom.is_empty() {
        out.push_str("  (none — create one with `wwpd persona init <name>`)\n");
    } else {
        for persona in custom {
            let _ = writeln!(
                out,
                "  {:<8} {}",
                persona.name,
                if persona.title.is_empty() {
                    &persona.description
                } else {
                    &persona.title
                }
            );
        }
    }
    crate::output::write_stdout(&out)
}

fn show_persona(args: &PersonaShowArgs) -> Result<(), AppError> {
    let persona = load_persona(&args.persona)?;
    let mut out = String::new();
    let _ = writeln!(out, "{} — {}", persona.name, persona.title);
    let _ = writeln!(out, "source: {}", persona.source_label());
    let _ = writeln!(
        out,
        "retrieval: {}",
        if persona.uses_retrieval() {
            "BM25 few-shot examples from local transcripts"
        } else {
            "off"
        }
    );
    if !persona.description.is_empty() {
        let _ = writeln!(out, "description: {}", persona.description);
    }
    out.push_str("\nprompt:\n");
    for line in persona.prompt.lines() {
        let _ = writeln!(out, "  {line}");
    }
    if !persona.rules.is_empty() {
        out.push_str("\nrules:\n");
        for rule in &persona.rules {
            let _ = writeln!(out, "  - {rule}");
        }
    }
    crate::output::write_stdout(&out)
}

fn run_persona_init(args: &PersonaInitArgs) -> Result<(), AppError> {
    let path = init_persona(&args.name, args.out.as_deref(), args.force)?;
    let mut out = String::new();
    let _ = writeln!(out, "Wrote persona template to {}", path.display());
    let _ = writeln!(
        out,
        "Try it: wwpd suggest --persona {} --offline --prompt \"...\" --assistant \"...\"",
        path.display()
    );
    crate::output::write_stdout(&out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;

    #[test]
    fn builtins_are_complete_and_original() {
        let personas = builtin_personas();
        let names: Vec<&str> = personas.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["poteto", "xqc", "strict", "ship", "you"]);
        for persona in &personas {
            assert!(persona.builtin);
            assert!(!persona.prompt.trim().is_empty());
            assert!(persona.rules.len() >= 3);
            assert!(!persona.title.is_empty());
        }
        let poteto = find_builtin("poteto").expect("poteto exists");
        assert!(poteto.prompt.contains("tests"));
        assert!(!poteto.uses_retrieval());
        let xqc = find_builtin("XQC").expect("case-insensitive xqc lookup");
        assert!(!xqc.uses_retrieval());
        assert!(xqc.rules.iter().any(|rule| rule.contains("profanity")));
        let you = find_builtin("YOU").expect("case-insensitive lookup");
        assert!(you.uses_retrieval());
    }

    #[test]
    fn loads_builtin_by_name() {
        let persona = load_persona("strict").expect("strict loads");
        assert_eq!(persona.name, "strict");
        assert!(persona.builtin);
    }

    #[test]
    fn unknown_persona_lists_available_names() {
        let err = load_persona("definitely-not-a-persona").expect_err("not found");
        let message = err.to_string();
        assert!(message.contains("poteto"));
        assert!(message.contains("strict"));
        assert!(message.contains(".toml"));
    }

    #[test]
    fn loads_custom_toml_file_with_aliases() {
        let dir = TempDir::new("persona-load");
        let path = dir.path().join("custom.toml");
        fs::write(
            &path,
            r#"
name = "reviewer"
title = "Reviewer"
system_prompt = "Review carefully."
style_rules = ["Check errors.", "Ask for tests."]
dynamic = true
"#,
        )
        .expect("write persona");
        let persona = load_persona(&path.display().to_string()).expect("loads custom persona");
        assert_eq!(persona.name, "reviewer");
        assert_eq!(persona.prompt, "Review carefully.");
        assert_eq!(persona.rules.len(), 2);
        assert!(persona.uses_retrieval());
        assert!(!persona.builtin);
    }

    #[test]
    fn rejects_invalid_custom_persona() {
        let dir = TempDir::new("persona-invalid");
        let path = dir.path().join("bad.toml");
        fs::write(&path, "name = \"bad name\"\nprompt = \"x\"\n").expect("write");
        let err = load_persona_file(&path).expect_err("invalid name");
        assert!(err.to_string().contains("invalid"));

        fs::write(&path, "name = \"ok\"\nprompt = \"   \"\n").expect("write");
        let err = load_persona_file(&path).expect_err("empty prompt");
        assert!(err.to_string().contains("prompt"));

        fs::write(&path, "name = [not toml").expect("write");
        let err = load_persona_file(&path).expect_err("parse error");
        assert!(matches!(err, PersonaError::Parse { .. }));
    }

    #[test]
    fn missing_toml_path_is_reported_as_file_not_found() {
        let err = load_persona("/tmp/wwpd-does-not-exist-xyz.toml").expect_err("missing file");
        assert!(matches!(err, PersonaError::FileNotFound { .. }));
    }

    #[test]
    fn init_writes_a_loadable_template_and_refuses_overwrite() {
        let dir = TempDir::new("persona-init");
        let out = dir.path().join("nested").join("mine.toml");
        let written = init_persona("mine", Some(&out), false).expect("init succeeds");
        assert_eq!(written, out);
        let persona = load_persona_file(&out).expect("template loads");
        assert_eq!(persona.name, "mine");
        assert!(!persona.rules.is_empty());
        assert!(!persona.uses_retrieval());

        let err = init_persona("mine", Some(&out), false).expect_err("no overwrite");
        assert!(matches!(err, PersonaError::AlreadyExists { .. }));

        init_persona("mine", Some(&out), true).expect("force overwrite");
    }

    #[test]
    fn init_rejects_unsafe_names() {
        let dir = TempDir::new("persona-names");
        for bad in ["", "../evil", "has space", "-leading", "a/b"] {
            let out = dir.path().join("out.toml");
            let err = init_persona(bad, Some(&out), false).expect_err("bad name");
            assert!(
                matches!(err, PersonaError::InvalidName { .. }),
                "name: {bad}"
            );
        }
        assert!(validate_persona_name("good-name_2").is_ok());
    }
}
