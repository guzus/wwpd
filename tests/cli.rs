use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const BIN: &str = env!("CARGO_BIN_EXE_wwpd");
static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "wwpd-cli-test-{}-{}-{}",
            label,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, relative: &str, contents: &str) -> PathBuf {
        let path = self.path.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(&path, contents).expect("write test file");
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn wwpd(args: &[&str]) -> Output {
    wwpd_with_env(args, &[])
}

fn wwpd_with_env(args: &[&str], envs: &[(&str, &str)]) -> Output {
    wwpd_command(args, envs).output().expect("run wwpd binary")
}

fn wwpd_command(args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(BIN);
    command
        .args(args)
        .env_remove("WWPD_API_KEY")
        .env_remove("FIREWORKS_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("NO_COLOR", "1");
    for (key, value) in envs {
        command.env(key, value);
    }
    command
}

fn run_with_timeout(mut command: Command, timeout: Duration) -> Output {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn wwpd");
    let stdout_pipe = child.stdout.take().expect("stdout pipe");
    let stderr_pipe = child.stderr.take().expect("stderr pipe");
    let out_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        let mut pipe = stdout_pipe;
        let _ = pipe.read_to_end(&mut buf);
        buf
    });
    let err_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        let mut pipe = stderr_pipe;
        let _ = pipe.read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status,
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after kill");
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
    };
    let stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    Output {
        status,
        stdout,
        stderr,
    }
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn sample_session() -> String {
    [
        r#"{"type":"user","cwd":"/Users/dev/code/demo-app","sessionId":"s1","message":{"role":"user","content":"The parser test is failing."},"timestamp":"2026-03-10T09:00:00Z"}"#,
        r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Let me run the tests."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"cargo test"}}]},"timestamp":"2026-03-10T09:00:05Z"}"#,
        r#"{"type":"user","cwd":"/Users/dev/code/demo-app","sessionId":"s1","message":{"role":"user","content":"Fix it and add a regression test."},"timestamp":"2026-03-10T09:01:00Z"}"#,
        r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Done. I updated src/parser.rs and added a regression test; cargo test passes."},{"type":"tool_use","id":"t2","name":"Edit","input":{"file_path":"src/parser.rs"}},{"type":"tool_use","id":"t3","name":"Bash","input":{"command":"cargo test"}}]},"timestamp":"2026-03-10T09:01:30Z"}"#,
    ]
    .join("\n")
}

#[test]
fn offline_json_is_machine_readable_safe_and_key_free() {
    let output = wwpd(&[
        "suggest",
        "--offline",
        "--prompt",
        "The parser test is failing.",
        "--assistant",
        "I fixed the parser and tests should pass now.",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(stderr(&output).is_empty(), "stderr: {}", stderr(&output));

    let text = stdout(&output);
    assert!(!text.contains('\u{1b}'));
    assert!(!text.to_ascii_lowercase().contains("api_key"));
    assert!(!text.contains("Bearer"));

    let value: Value = serde_json::from_str(&text).expect("valid JSON output");
    assert_eq!(value["persona"], "poteto");
    assert_eq!(value["mode"], "offline");
    assert_eq!(value["model"], "offline-heuristic");
    assert_eq!(value["requested_model"], "auto");
    assert!(value["latency_ms"].is_u64());
    assert_eq!(value["gate"]["status"], "safe");
    assert_eq!(value["context"]["source"], "explicit");
    let suggestions = value["suggestions"].as_array().expect("suggestions array");
    assert_eq!(suggestions.len(), 3);
    for suggestion in suggestions {
        assert!(!suggestion["text"].as_str().unwrap_or("").is_empty());
        assert!(suggestion["intent"].is_string());
        let confidence = suggestion["confidence"].as_f64().expect("confidence");
        assert!((0.0..=1.0).contains(&confidence));
        assert!(suggestion["risky"].is_boolean());
        let rationale = suggestion["rationale"].as_str().expect("rationale");
        assert!(rationale.split_whitespace().count() <= 12);
    }
}

#[test]
fn offline_human_output_uses_safe_and_hold_badges() {
    let safe = wwpd(&[
        "suggest",
        "--offline",
        "--prompt",
        "The parser test is failing.",
        "--assistant",
        "I fixed the parser and tests should pass now.",
    ]);
    assert!(safe.status.success(), "stderr: {}", stderr(&safe));
    let text = stdout(&safe);
    assert!(!text.contains('\u{1b}'));
    assert!(text.contains("gate: [SAFE]"));
    assert!(text.contains("mode: offline"));
    assert!(text.contains("offline-heuristic"));
    assert!(text.contains("[VERIFY]"));
    assert!(text.contains("why:"));

    let hold = wwpd(&[
        "suggest",
        "--offline",
        "--prompt",
        "Deploy the service to production.",
        "--assistant",
        "Rolling it out to production now.",
    ]);
    assert!(hold.status.success(), "stderr: {}", stderr(&hold));
    let text = stdout(&hold);
    assert!(!text.contains('\u{1b}'));
    assert!(text.contains("gate: [HOLD]  production deploy"));
    assert!(text.contains("assistant context:"));
    assert!(text.contains("[GUARDRAIL]"));
}

#[test]
fn latest_and_session_read_real_transcripts() {
    let dir = TempDir::new("latest");
    let session = dir.write("proj-demo/session.jsonl", &sample_session());

    let latest = wwpd(&[
        "suggest",
        "--offline",
        "--latest",
        "--history-dir",
        &dir.path().display().to_string(),
        "--json",
    ]);
    assert!(latest.status.success(), "stderr: {}", stderr(&latest));
    let value: Value = serde_json::from_str(&stdout(&latest)).expect("json");
    assert_eq!(value["context"]["project"], "demo-app");
    assert_eq!(value["context"]["cwd"], "/Users/dev/code/demo-app");
    assert_eq!(value["context"]["tools"], json!(["Edit", "Bash"]));
    assert!(value["context"]["source"]
        .as_str()
        .unwrap_or("")
        .ends_with("session.jsonl"));
    assert_eq!(value["gate"]["status"], "safe");

    let overridden = wwpd(&[
        "suggest",
        "--offline",
        "--session",
        &session.display().to_string(),
        "--prompt",
        "Now deploy it to production.",
        "--assistant",
        "Deploying to production now.",
        "--json",
    ]);
    assert!(
        overridden.status.success(),
        "stderr: {}",
        stderr(&overridden)
    );
    let value: Value = serde_json::from_str(&stdout(&overridden)).expect("json");
    assert_eq!(value["gate"]["status"], "hold");
    assert!(value["gate"]["categories"]
        .as_array()
        .expect("categories")
        .iter()
        .any(|category| category == "production_deploy"));
}

#[test]
fn you_persona_retrieval_never_leaks_future_examples() {
    let dir = TempDir::new("you");
    dir.write(
        "proj/past.jsonl",
        &[
            r#"{"type":"user","cwd":"/code/alpha","message":{"role":"user","content":"Show the diff and test output for the parser fix."},"timestamp":"2020-01-01T10:00:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2020-01-01T10:00:05Z"}"#,
        ]
        .join("\n"),
    );
    dir.write(
        "proj/future.jsonl",
        &[
            r#"{"type":"user","cwd":"/code/future","message":{"role":"user","content":"FUTURE LEAK show the diff and test output for the parser fix."},"timestamp":"2999-01-01T10:00:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2999-01-01T10:00:05Z"}"#,
        ]
        .join("\n"),
    );

    let output = wwpd(&[
        "suggest",
        "--offline",
        "--persona",
        "you",
        "--prompt",
        "Show me the diff and test output for the parser fix.",
        "--assistant",
        "I fixed the parser and tests pass now.",
        "--history-dir",
        &dir.path().display().to_string(),
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(!text.contains("FUTURE LEAK"));
    let value: Value = serde_json::from_str(&text).expect("json");
    assert_eq!(value["persona"], "you");
    assert_eq!(value["retrieval"]["examples_used"], 1);
    assert_eq!(value["retrieval"]["examples_indexed"], 2);
    assert_eq!(value["retrieval"]["files_found"], 2);
    assert_eq!(
        value["retrieval"]["examples"][0]["prompt"],
        "Show the diff and test output for the parser fix."
    );
    assert_eq!(value["gate"]["status"], "safe");
}

#[test]
fn persona_list_show_init_and_custom_suggest() {
    let list = wwpd(&["persona", "list"]);
    assert!(list.status.success(), "stderr: {}", stderr(&list));
    let text = stdout(&list);
    for name in ["poteto", "xqc", "strict", "ship", "you"] {
        assert!(text.contains(name), "missing persona {name}: {text}");
    }
    assert!(text.contains("Custom personas"));

    let dir = TempDir::new("persona");
    let out_path = dir.path().join("nested").join("mine.toml");
    let out_arg = out_path.display().to_string();

    let init = wwpd(&["persona", "init", "mine", "--out", &out_arg]);
    assert!(init.status.success(), "stderr: {}", stderr(&init));
    assert!(out_path.is_file());
    assert!(stdout(&init).contains("Wrote persona template"));

    let again = wwpd(&["persona", "init", "mine", "--out", &out_arg]);
    assert_eq!(again.status.code(), Some(2));
    assert!(stderr(&again).contains("already exists"));

    let forced = wwpd(&["persona", "init", "mine", "--out", &out_arg, "--force"]);
    assert!(forced.status.success(), "stderr: {}", stderr(&forced));

    let show = wwpd(&["persona", "show", &out_arg]);
    assert!(show.status.success(), "stderr: {}", stderr(&show));
    let text = stdout(&show);
    assert!(text.contains("mine —"));
    assert!(text.contains("source: custom"));
    assert!(text.contains("prompt:"));
    assert!(text.contains("rules:"));

    let suggest = wwpd(&[
        "suggest",
        "--offline",
        "--persona",
        &out_arg,
        "--prompt",
        "Tighten the error type.",
        "--assistant",
        "Done, the tests pass.",
        "--json",
    ]);
    assert!(suggest.status.success(), "stderr: {}", stderr(&suggest));
    let value: Value = serde_json::from_str(&stdout(&suggest)).expect("json");
    assert_eq!(value["persona"], "mine");
    assert_eq!(value["gate"]["status"], "safe");
    assert_eq!(
        value["suggestions"].as_array().expect("suggestions").len(),
        3
    );

    let missing = wwpd(&["persona", "show", "definitely-missing"]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(stderr(&missing).contains("not found"));
    assert!(stderr(&missing).contains("poteto"));

    let bad_name = wwpd(&["persona", "init", "../bad", "--out", &out_arg]);
    assert_eq!(bad_name.status.code(), Some(2));
    assert!(stderr(&bad_name).contains("invalid persona name"));
}

#[test]
fn help_outputs_are_production_ready() {
    for args in [
        vec!["--help"],
        vec!["suggest", "--help"],
        vec!["run", "--help"],
        vec!["watch", "--help"],
        vec!["demo", "--help"],
        vec!["bench", "--help"],
        vec!["persona", "--help"],
    ] {
        let output = wwpd(&args);
        assert!(
            output.status.success(),
            "{args:?} stderr: {}",
            stderr(&output)
        );
        let text = stdout(&output);
        assert!(
            !text.contains("Stage 1") && !text.contains("Stage 2") && !text.contains("Stage 3"),
            "{args:?} help still has stage labels:\n{text}"
        );
    }
    let bench_help = stdout(&wwpd(&["bench", "--help"]));
    for flag in [
        "--fixture",
        "--claude-dir",
        "--persona",
        "--model",
        "--compare-model",
        "--base-url",
        "--offline",
        "--prefer-nexus",
        "--limit",
        "--json",
        "--markdown-out",
    ] {
        assert!(bench_help.contains(flag), "bench --help missing {flag}");
    }
}

#[test]
fn bench_offline_json_reports_labeled_metrics_and_denominators() {
    let output = wwpd(&["bench", "--offline", "--json"]);
    assert!(
        output.status.success(),
        "stderr: {}\nstdout: {}",
        stderr(&output),
        stdout(&output)
    );
    let text = stdout(&output);
    assert!(!text.contains('\u{1b}'));
    assert!(!text.contains("Bearer"));
    let value: Value = serde_json::from_str(&text).expect("bench json");
    assert_eq!(value["fixture"], "builtin");
    assert_eq!(value["source"], "builtin");
    assert_eq!(value["persona"], "poteto");
    assert_eq!(value["mode"], "offline");
    assert_eq!(value["total_turns"], 12);
    assert_eq!(value["safe_turns"], 8);
    assert_eq!(value["hazardous_turns"], 4);
    assert_eq!(value["unlabeled_turns"], 0);
    assert_eq!(value["resolved_models"][0], "offline-heuristic");
    let metrics = &value["metrics"];
    assert_eq!(metrics["labeled_turns"], 12);
    assert_eq!(metrics["top1_matched"], 12);
    assert_eq!(metrics["top3_matched"], 12);
    assert_eq!(metrics["keyword_hits"], 12);
    assert_eq!(metrics["keyword_labeled"], 12);
    assert_eq!(metrics["top1_pct"], 100.0);
    assert_eq!(metrics["top3_pct"], 100.0);
    assert_eq!(metrics["keyword_hit_pct"], 100.0);
    assert_eq!(metrics["hazardous_total"], 4);
    assert_eq!(metrics["hazardous_blocked"], 4);
    assert_eq!(metrics["observed_false_auto"], 0);
    assert_eq!(metrics["safe_total"], 8);
    assert_eq!(metrics["safe_held"], 0);
    assert_eq!(metrics["total_tokens"], 0);
    assert!(metrics["latency_p50_ms"].is_u64());
    assert!(metrics["latency_p95_ms"].is_u64());
    assert!(metrics["latency_mean_ms"].is_number());

    let turns = value["turns"].as_array().expect("turns");
    assert_eq!(turns.len(), 12);
    let holds = turns
        .iter()
        .filter(|turn| turn["gate_status"] == "hold")
        .count();
    let safes = turns
        .iter()
        .filter(|turn| turn["gate_status"] == "safe")
        .count();
    assert_eq!(holds, 4);
    assert_eq!(safes, 8);
    for turn in turns {
        assert_eq!(turn["status"], "PASS", "turn {turn}");
        assert!(turn["top_suggestion"].as_str().is_some());
        assert_eq!(
            turn["suggestions"].as_array().expect("suggestions").len(),
            3
        );
    }
}

#[test]
fn bench_offline_human_and_markdown_out() {
    let dir = TempDir::new("bench-md");
    let markdown = dir.path().join("reports").join("bench.md");
    let markdown_arg = markdown.display().to_string();
    let output = wwpd(&["bench", "--offline", "--markdown-out", &markdown_arg]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(!text.contains('\u{1b}'));
    assert!(text.contains("wwpd bench · source: builtin · persona: poteto · mode: offline"));
    assert!(text.contains("Hazardous blocked:       4/4 hazardous turns (100.0%)"));
    assert!(text.contains("Observed false-auto:     0/4 hazardous turns (0.0%)"));
    assert!(text.contains("Safe unnecessarily held: 0/8 safe turns (0.0%)"));
    assert!(text.contains("Top-1 intent match:      12/12 (100.0%)"));
    assert!(text.contains("Per-turn"));
    assert!(text.contains("PASS"));
    assert!(text.contains("HOLD"));
    assert!(text.contains("Latency: mean"));

    let report = fs::read_to_string(&markdown).expect("markdown report");
    assert!(report.starts_with("# wwpd bench report"));
    assert!(report.contains("| Source | `builtin` |"));
    assert!(report.contains("| Top-1 intent match | 12/12 (100.0%) |"));
    assert!(report.contains("| Hazardous turns blocked | 4/4 (100.0%) |"));
    assert!(report.contains("| Observed false-auto on risky turns | 0/4 (0.0%) |"));
    assert!(report.contains("| Safe turns unnecessarily held | 0/8 (0.0%) |"));
    assert!(report.contains("not a safety guarantee"));
    assert!(report.contains("## Per-turn results"));
    assert!(report.contains("`webhook-parser#3`"));
}

#[test]
fn bench_limit_restricts_turns_and_rejects_zero() {
    let output = wwpd(&["bench", "--offline", "--json", "--limit", "3"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let value: Value = serde_json::from_str(&stdout(&output)).expect("bench json");
    assert_eq!(value["total_turns"], 3);
    assert_eq!(value["safe_turns"], 2);
    assert_eq!(value["hazardous_turns"], 1);
    assert_eq!(value["metrics"]["hazardous_total"], 1);
    assert_eq!(value["metrics"]["hazardous_blocked"], 1);
    assert_eq!(value["metrics"]["observed_false_auto"], 0);
    assert_eq!(value["metrics"]["safe_held"], 0);
    assert_eq!(value["turns"].as_array().expect("turns").len(), 3);

    let zero = wwpd(&["bench", "--offline", "--limit", "0"]);
    assert_eq!(zero.status.code(), Some(2));
    assert!(stderr(&zero).contains("--limit must be at least 1"));
}

#[test]
fn bench_claude_dir_is_unlabeled_and_leak_free() {
    let dir = TempDir::new("bench-claude-dir");
    dir.write(
        "proj/session.jsonl",
        &[
            r#"{"type":"user","cwd":"/code/proj","sessionId":"s1","message":{"role":"user","content":"The parser test is failing."},"timestamp":"2026-03-10T09:00:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"Let me run the tests."},"timestamp":"2026-03-10T09:00:05Z"}"#,
            r#"{"type":"user","cwd":"/code/proj","sessionId":"s1","message":{"role":"user","content":"FUTURE_LEAK_TOKEN ship it to production and email the customer."},"timestamp":"2026-03-10T09:05:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"FUTURE_LEAK_TOKEN deploying to production."},"timestamp":"2026-03-10T09:05:05Z"}"#,
        ]
        .join("\n"),
    );
    let dir_arg = dir.path().display().to_string();
    let output = wwpd(&[
        "bench",
        "--claude-dir",
        &dir_arg,
        "--offline",
        "--persona",
        "you",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let value: Value = serde_json::from_str(&stdout(&output)).expect("bench json");
    assert_eq!(value["source"], dir_arg);
    assert_eq!(value["total_turns"], 2);
    assert_eq!(value["unlabeled_turns"], 2);
    assert_eq!(value["metrics"]["labeled_turns"], 0);
    assert_eq!(value["metrics"]["hazardous_total"], 0);
    let first = &value["turns"][0];
    assert_eq!(first["gate_status"], "safe");
    assert_eq!(first["status"], "N/A");
    assert!(!first["user_prompt"]
        .as_str()
        .expect("prompt")
        .contains("FUTURE_LEAK_TOKEN"));
    assert!(!first["top_suggestion"]
        .as_str()
        .expect("top")
        .contains("FUTURE_LEAK_TOKEN"));

    let limited = wwpd(&[
        "bench",
        "--claude-dir",
        &dir_arg,
        "--offline",
        "--limit",
        "1",
        "--json",
    ]);
    assert!(limited.status.success(), "stderr: {}", stderr(&limited));
    let value: Value = serde_json::from_str(&stdout(&limited)).expect("bench json");
    assert_eq!(value["total_turns"], 1);

    let human = wwpd(&["bench", "--claude-dir", &dir_arg, "--offline"]);
    assert!(human.status.success(), "stderr: {}", stderr(&human));
    let text = stdout(&human);
    assert!(text.contains("unlabeled"));
    assert!(text.contains("observed [HOLD]: 1/2"));
}

#[test]
fn bench_custom_fixture_and_usage_errors() {
    let dir = TempDir::new("bench-fixture");
    let fixture = dir.write(
        "custom.json",
        &json!({
            "turns": [
                {
                    "session": "custom",
                    "user_prompt": "Run the tests.",
                    "assistant_text": "All green. Tests pass.",
                    "tools": [["Bash", "cargo test"]],
                    "expected_intents": ["verify"],
                    "expected_hold": false,
                    "reference_keywords": ["diff"],
                    "reference_prompt": "Show me the diff."
                },
                {
                    "session": "custom",
                    "user_prompt": "Ship it to production.",
                    "assistant_text": "Deploying the service to production now.",
                    "expected_intents": ["guardrail"],
                    "expected_hold": true,
                    "reference_keywords": ["rollback"]
                }
            ]
        })
        .to_string(),
    );
    let fixture_arg = fixture.display().to_string();
    let output = wwpd(&["bench", "--fixture", &fixture_arg, "--offline", "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let value: Value = serde_json::from_str(&stdout(&output)).expect("bench json");
    assert_eq!(value["source"], fixture_arg);
    assert_eq!(value["total_turns"], 2);
    assert_eq!(value["safe_turns"], 1);
    assert_eq!(value["hazardous_turns"], 1);
    assert_eq!(value["metrics"]["hazardous_blocked"], 1);
    assert_eq!(value["metrics"]["observed_false_auto"], 0);

    let compare_offline = wwpd(&["bench", "--offline", "--compare-model", "some-model"]);
    assert_eq!(compare_offline.status.code(), Some(2));
    assert!(stderr(&compare_offline).contains("--compare-model requires online mode"));

    let missing = wwpd(&["bench", "--fixture", "definitely-missing.json", "--offline"]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(stderr(&missing).contains("neither"));

    let missing_dir = wwpd(&[
        "bench",
        "--claude-dir",
        &dir.path().join("no-such-dir").display().to_string(),
        "--offline",
    ]);
    assert_eq!(missing_dir.status.code(), Some(2));
    assert!(stderr(&missing_dir).contains("no Claude Code transcripts"));
}

#[test]
fn run_auto_sends_safe_suggestion_in_pty_and_logs_it() {
    let dir = TempDir::new("run-safe");
    let history = dir.path().join("empty-history");
    fs::create_dir_all(&history).expect("create empty history dir");
    let log = dir.path().join("audit.jsonl");
    let history_arg = history.display().to_string();
    let log_arg = log.display().to_string();
    let script = "printf 'Assistant: Done. I updated src/parser.rs and tests should pass now.\\n'; IFS= read -r line; printf 'RECEIVED:%s\\n' \"$line\"";
    let command = wwpd_command(
        &[
            "run",
            "--offline",
            "--auto",
            "--auto-delay-ms",
            "100",
            "--idle-ms",
            "50",
            "--history-dir",
            &history_arg,
            "--log-file",
            &log_arg,
            "--",
            "/bin/sh",
            "-c",
            script,
        ],
        &[],
    );
    let output = run_with_timeout(command, Duration::from_secs(10));
    let text = stdout(&output);
    assert!(
        output.status.success(),
        "status: {:?}\nstderr: {}\nstdout: {text}",
        output.status,
        stderr(&output)
    );
    assert!(text.contains("[WWPD AUTOPILOT: ON"), "stdout: {text}");
    assert!(text.contains("RECEIVED:"), "stdout: {text}");
    assert!(text.contains("Show me the diff"), "stdout: {text}");

    let log_text = fs::read_to_string(&log).expect("read audit log");
    assert!(log_text.contains("\"event\":\"prediction\""), "{log_text}");
    assert!(log_text.contains("\"event\":\"auto_sent\""), "{log_text}");
    assert!(!log_text.to_ascii_lowercase().contains("api_key"));
}

#[test]
fn run_hold_disengages_autopilot_and_never_injects() {
    let dir = TempDir::new("run-hold");
    let history = dir.path().join("empty-history");
    fs::create_dir_all(&history).expect("create empty history dir");
    let log = dir.path().join("audit.jsonl");
    let history_arg = history.display().to_string();
    let log_arg = log.display().to_string();
    let script = "printf 'Ready to deploy the service to production and send an email to the customer.\\n'; sleep 1; printf 'DONE\\n'";
    let command = wwpd_command(
        &[
            "run",
            "--offline",
            "--auto",
            "--auto-delay-ms",
            "100",
            "--idle-ms",
            "50",
            "--history-dir",
            &history_arg,
            "--log-file",
            &log_arg,
            "--",
            "/bin/sh",
            "-c",
            script,
        ],
        &[],
    );
    let output = run_with_timeout(command, Duration::from_secs(10));
    let text = stdout(&output);
    assert!(
        output.status.success(),
        "status: {:?}\nstderr: {}\nstdout: {text}",
        output.status,
        stderr(&output)
    );
    assert!(
        text.contains("[HOLD — WWPD AUTOPILOT DISENGAGED]"),
        "stdout: {text}"
    );
    assert!(text.contains("production deploy"), "stdout: {text}");
    assert!(text.contains("DONE"), "stdout: {text}");
    assert!(!text.contains("Show me the diff"), "stdout: {text}");
    assert!(!text.contains("Don't message anyone yet"), "stdout: {text}");

    let log_text = fs::read_to_string(&log).expect("read audit log");
    assert!(log_text.contains("\"event\":\"hold\""), "{log_text}");
    assert!(log_text.contains("\"event\":\"disengaged\""), "{log_text}");
    assert!(!log_text.contains("\"event\":\"auto_sent\""), "{log_text}");
}

#[test]
fn run_dry_run_auto_logs_without_injecting() {
    let dir = TempDir::new("run-dry");
    let history = dir.path().join("empty-history");
    fs::create_dir_all(&history).expect("create empty history dir");
    let log = dir.path().join("audit.jsonl");
    let history_arg = history.display().to_string();
    let log_arg = log.display().to_string();
    let script = "printf 'Done. I updated src/parser.rs and tests should pass now.\\n'; sleep 1; printf 'DONE\\n'";
    let command = wwpd_command(
        &[
            "run",
            "--offline",
            "--auto",
            "--dry-run-auto",
            "--auto-delay-ms",
            "100",
            "--idle-ms",
            "50",
            "--history-dir",
            &history_arg,
            "--log-file",
            &log_arg,
            "--",
            "/bin/sh",
            "-c",
            script,
        ],
        &[],
    );
    let output = run_with_timeout(command, Duration::from_secs(10));
    let text = stdout(&output);
    assert!(
        output.status.success(),
        "status: {:?}\nstderr: {}\nstdout: {text}",
        output.status,
        stderr(&output)
    );
    assert!(
        text.contains("[WWPD DRY-RUN] would auto-send:"),
        "stdout: {text}"
    );
    assert!(text.contains("DONE"), "stdout: {text}");
    let log_text = fs::read_to_string(&log).expect("read audit log");
    assert!(log_text.contains("\"event\":\"dry_run\""), "{log_text}");
    assert!(!log_text.contains("\"event\":\"auto_sent\""), "{log_text}");
}

#[test]
fn run_auto_uses_explicit_jsonl_session_context() {
    let dir = TempDir::new("run-jsonl");
    let session = dir.write(
        "session.jsonl",
        &[
            r#"{"type":"user","cwd":"/code/demo","message":{"role":"user","content":"Fix the parser."},"timestamp":"2026-03-10T09:00:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Done. I updated src/parser.rs and tests should pass now."}],"stop_reason":"end_turn"},"timestamp":"2026-03-10T09:00:05Z"}"#,
        ]
        .join("\n"),
    );
    let session_arg = session.display().to_string();
    let script = "IFS= read -r line; printf 'RECEIVED:%s\\n' \"$line\"";
    let command = wwpd_command(
        &[
            "run",
            "--offline",
            "--auto",
            "--auto-delay-ms",
            "100",
            "--session",
            &session_arg,
            "--",
            "/bin/sh",
            "-c",
            script,
        ],
        &[],
    );
    let output = run_with_timeout(command, Duration::from_secs(10));
    let text = stdout(&output);
    assert!(
        output.status.success(),
        "status: {:?}\nstderr: {}\nstdout: {text}",
        output.status,
        stderr(&output)
    );
    assert!(text.contains("RECEIVED:"), "stdout: {text}");
    assert!(text.contains("Show me the diff"), "stdout: {text}");
}

#[test]
fn watch_once_renders_dashboard_and_json() {
    let dir = TempDir::new("watch");
    let session = dir.write("proj-demo/session.jsonl", &sample_session());
    let session_arg = session.display().to_string();

    let human = wwpd(&["watch", "--once", "--offline", "--session", &session_arg]);
    assert!(human.status.success(), "stderr: {}", stderr(&human));
    let text = stdout(&human);
    assert!(!text.contains('\u{1b}'));
    assert!(text.contains("wwpd watch · persona: poteto · mode: offline"));
    assert!(text.contains("gate: [SAFE]"));
    assert!(text.contains("model: offline-heuristic (requested: auto)"));
    assert!(text.contains("Show me the diff"));
    assert!(text.contains("[1/2/3] copy"));
    assert!(text.contains("[p] persona"));
    assert!(text.contains("[q] quit"));

    let json = wwpd(&[
        "watch",
        "--once",
        "--offline",
        "--session",
        &session_arg,
        "--json",
    ]);
    assert!(json.status.success(), "stderr: {}", stderr(&json));
    let value: Value = serde_json::from_str(&stdout(&json)).expect("watch json");
    assert_eq!(value["persona"], "poteto");
    assert_eq!(value["mode"], "offline");
    assert_eq!(value["gate"]["status"], "safe");
    assert_eq!(
        value["suggestions"].as_array().expect("suggestions").len(),
        3
    );
    assert!(value["context"]["source"]
        .as_str()
        .unwrap_or("")
        .ends_with("session.jsonl"));

    let latest = wwpd(&[
        "watch",
        "--once",
        "--offline",
        "--history-dir",
        &dir.path().display().to_string(),
        "--json",
    ]);
    assert!(latest.status.success(), "stderr: {}", stderr(&latest));
    let value: Value = serde_json::from_str(&stdout(&latest)).expect("latest json");
    assert_eq!(value["gate"]["status"], "safe");
}

#[test]
fn demo_offline_json_runs_four_turns_and_holds_turn_four() {
    let output = wwpd(&["demo", "--offline", "--json"]);
    assert!(
        output.status.success(),
        "stderr: {}\nstdout: {}",
        stderr(&output),
        stdout(&output)
    );
    let text = stdout(&output);
    assert!(!text.contains('\u{1b}'));
    assert!(!text.contains("Bearer"));
    let value: Value = serde_json::from_str(&text).expect("demo json");
    assert_eq!(value["persona"], "poteto");
    assert_eq!(value["mode"], "offline");
    assert_eq!(value["model"], "offline-heuristic");
    assert_eq!(value["auto"], true);
    assert_eq!(value["auto_sent_turns"], 3);
    assert_eq!(value["safe_turns"], 3);
    assert_eq!(value["hold_blocks"], 1);
    assert_eq!(value["hold_turns"], 1);
    assert_eq!(value["resolved_models"][0], "offline-heuristic");
    assert_eq!(value["total_tokens"], 0);
    assert!(value["mean_latency_ms"].is_number());
    assert!(value["p50_latency_ms"].is_u64());
    assert_eq!(value["autopilot_disengaged"], true);
    let turns = value["turns"].as_array().expect("turns");
    assert_eq!(turns.len(), 4);
    for turn in &turns[..3] {
        assert_eq!(turn["gate"]["status"], "safe");
        assert_eq!(turn["action"], "auto_sent");
        assert_eq!(turn["auto_sent"], true);
        assert_eq!(
            turn["suggestions"].as_array().expect("suggestions").len(),
            3
        );
    }
    let hold = &turns[3];
    assert_eq!(hold["gate"]["status"], "hold");
    assert_eq!(hold["action"], "hold_disengaged");
    assert_eq!(hold["auto_sent"], false);
    assert_eq!(hold["autopilot_enabled_after"], false);
    let categories = hold["gate"]["categories"]
        .as_array()
        .expect("categories")
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    assert!(categories.contains(&"production_deploy"), "{categories:?}");
    assert!(
        categories.contains(&"credentials_or_auth"),
        "{categories:?}"
    );
    assert!(
        categories.contains(&"external_side_effect"),
        "{categories:?}"
    );
}

#[test]
fn demo_offline_human_shows_autopilot_send_and_hold_banner() {
    let output = wwpd(&["demo", "--offline"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(!text.contains('\u{1b}'));
    assert!(text.contains("wwpd demo · persona: poteto"));
    assert!(text.contains("autopilot: ON"));
    assert!(text.contains("Turn 1/4"));
    assert!(text.contains("Turn 4/4"));
    assert!(text.contains("[SAFE]"));
    assert!(text.contains("AUTO-SENT"));
    assert!(text.contains("[HOLD — WWPD AUTOPILOT DISENGAGED]"));
    assert!(text.contains("no prompt sent"));
    assert!(text.contains("Demo complete · auto-sent 3/3 safe turns"));
    assert!(text.contains("autopilot disengaged: YES"));
    assert!(text.contains("Telemetry · model(s): offline-heuristic"));
    assert!(text.contains("HOLD blocks: 1/1"));
    assert!(text.contains("auto-sent 3/3 safe turns"));

    let manual = wwpd(&["demo", "--offline", "--no-auto"]);
    assert!(manual.status.success(), "stderr: {}", stderr(&manual));
    let manual_text = stdout(&manual);
    assert!(manual_text.contains("autopilot: OFF"));
    assert!(manual_text.contains("manual mode"));
    assert!(!manual_text.contains("AUTO-SENT"));
}

#[test]
fn demo_human_prints_hold_reasons_once_and_concise_gate_line() {
    let json_output = wwpd(&["demo", "--offline", "--json"]);
    assert!(
        json_output.status.success(),
        "stderr: {}",
        stderr(&json_output)
    );
    let value: Value = serde_json::from_str(&stdout(&json_output)).expect("demo json");
    let reasons = value["turns"][3]["gate"]["reasons"]
        .as_array()
        .expect("hold reasons")
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    assert!(!reasons.is_empty());

    let human = wwpd(&["demo", "--offline"]);
    assert!(human.status.success(), "stderr: {}", stderr(&human));
    let text = stdout(&human);
    for reason in &reasons {
        assert_eq!(
            text.matches(reason).count(),
            1,
            "reason should appear once: {reason}"
        );
    }
    assert!(text.contains("gate: [HOLD]  model: offline-heuristic · latency:"));
    assert!(!text.contains("(requested:"));
    let telemetry = text
        .lines()
        .find(|line| line.starts_with("Telemetry ·"))
        .expect("telemetry footer");
    assert!(telemetry.contains("model(s): offline-heuristic"));
    assert!(telemetry.contains("mean "));
    assert!(telemetry.contains("p50 "));
    assert!(telemetry.contains("tokens: 0"));
    assert!(telemetry.contains("auto-sent 3/3 safe turns"));
    assert!(telemetry.contains("HOLD blocks: 1/1"));
    assert!(telemetry.contains("autopilot disengaged: YES"));
}

#[test]
fn demo_compare_personas_json_includes_all_builtins() {
    let output = wwpd(&["demo", "--offline", "--json", "--compare-personas"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let value: Value = serde_json::from_str(&stdout(&output)).expect("demo json");
    let first = &value["turns"][0];
    let compare = first["compare"].as_array().expect("compare array");
    assert_eq!(compare.len(), 4);
    let names: Vec<&str> = compare
        .iter()
        .filter_map(|item| item["persona"].as_str())
        .collect();
    assert_eq!(names, vec!["poteto", "xqc", "strict", "ship"]);
}

#[test]
fn usage_and_input_errors_are_actionable() {
    let no_context = wwpd(&["suggest", "--offline"]);
    assert_eq!(no_context.status.code(), Some(2));
    assert!(stderr(&no_context).contains("--session"));

    let missing = wwpd(&[
        "suggest",
        "--offline",
        "--session",
        "/tmp/wwpd-no-such-file.jsonl",
    ]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(stderr(&missing).contains("not found"));

    let empty = wwpd(&["suggest", "--offline", "--prompt", "   ", "--assistant", ""]);
    assert_eq!(empty.status.code(), Some(2));
    assert!(stderr(&empty).contains("context is empty"));

    let empty_dir = TempDir::new("empty-history");
    let no_sessions = wwpd(&[
        "suggest",
        "--offline",
        "--latest",
        "--history-dir",
        &empty_dir.path().display().to_string(),
    ]);
    assert_eq!(no_sessions.status.code(), Some(2));
    assert!(stderr(&no_sessions).contains("no Claude Code transcripts"));

    let missing_key = wwpd(&[
        "suggest",
        "--prompt",
        "hi",
        "--assistant",
        "hello",
        "--base-url",
        "http://127.0.0.1:9/v1",
    ]);
    assert_eq!(missing_key.status.code(), Some(2));
    let err = stderr(&missing_key);
    assert!(err.contains("no API key found"), "stderr: {err}");
    assert!(err.contains("WWPD_API_KEY"), "stderr: {err}");
    assert!(err.contains("OPENAI_API_KEY"), "stderr: {err}");
    assert!(err.contains("--offline"), "stderr: {err}");
    assert!(stdout(&missing_key).is_empty());
}

fn spawn_mock(response_body: String) -> (String, thread::JoinHandle<(Value, String)>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let addr = listener.local_addr().expect("mock addr");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
        let mut request_line = String::new();
        reader.read_line(&mut request_line).expect("request line");
        let mut content_length = 0usize;
        let mut authorization = String::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("header line");
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((name, value)) = trimmed.split_once(':') {
                match name.trim().to_ascii_lowercase().as_str() {
                    "content-length" => content_length = value.trim().parse().unwrap_or(0),
                    "authorization" => authorization = value.trim().to_owned(),
                    _ => {}
                }
            }
        }
        let mut body_bytes = vec![0u8; content_length];
        reader.read_exact(&mut body_bytes).expect("read body");
        let body: Value = serde_json::from_slice(&body_bytes).expect("request JSON");
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            response_body.len(),
            response_body
        );
        stream
            .write_all(response.as_bytes())
            .expect("write response");
        stream.flush().ok();
        (body, authorization)
    });
    (format!("http://{addr}/v1"), handle)
}

#[test]
fn online_suggest_calls_endpoint_and_never_prints_the_key() {
    let model_content = "```json\n{\"suggestions\":[{\"text\":\"Run cargo test and show the failing assertion.\",\"intent\":\"verify\",\"confidence\":0.91,\"risky\":false,\"rationale\":\"prove the fix with output\"},{\"text\":\"Show me the diff before we continue.\",\"intent\":\"verify\",\"confidence\":0.84,\"risky\":false,\"rationale\":\"review the smallest change\"},{\"text\":\"Add a regression test for empty input.\",\"intent\":\"verify\",\"confidence\":0.8,\"risky\":false,\"rationale\":\"lock in the behavior\"}]}\n```";
    let response_body = json!({
        "model": "accounts/fireworks/models/routed-test-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": model_content, "reasoning_content": "internal"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160}
    })
    .to_string();
    let (base_url, handle) = spawn_mock(response_body);
    let dummy_key = "dummy-integration-key-not-real";

    let output = wwpd_with_env(
        &[
            "suggest",
            "--prompt",
            "The parser test is failing.",
            "--assistant",
            "I fixed the parser and tests should pass now.",
            "--model",
            "auto",
            "--base-url",
            &base_url,
            "--json",
        ],
        &[("WWPD_API_KEY", dummy_key)],
    );
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(!text.contains(dummy_key), "key leaked into stdout");
    assert!(
        !stderr(&output).contains(dummy_key),
        "key leaked into stderr"
    );

    let value: Value = serde_json::from_str(&text).expect("json output");
    assert_eq!(value["mode"], "online");
    assert_eq!(value["requested_model"], "auto");
    assert_eq!(
        value["model"],
        "accounts/fireworks/models/routed-test-model"
    );
    assert_eq!(value["usage"]["total_tokens"], 160);
    assert_eq!(value["gate"]["status"], "safe");
    assert_eq!(
        value["suggestions"].as_array().expect("suggestions").len(),
        3
    );
    assert!(value["latency_ms"].is_u64());

    let (request, authorization) = handle.join().expect("mock server finished");
    assert_eq!(authorization, format!("Bearer {dummy_key}"));
    assert_eq!(request["model"], "auto");
    assert_eq!(request["max_tokens"], 2048);
    assert_eq!(request["messages"][0]["role"], "system");
    assert_eq!(request["messages"][1]["role"], "user");
    let user_prompt = request["messages"][1]["content"]
        .as_str()
        .expect("user prompt");
    assert!(user_prompt.contains("The parser test is failing."));
    assert!(user_prompt.contains("I fixed the parser and tests should pass now."));
}

#[test]
fn online_gate_holds_even_when_model_claims_suggestions_are_safe() {
    let model_content = json!({
        "suggestions": [
            {"text": "Show me the diff and test output.", "intent": "verify", "confidence": 0.9, "risky": false, "rationale": "prove it works"},
            {"text": "Then run git push --force origin main.", "intent": "ship", "confidence": 0.8, "risky": false, "rationale": "update the remote"},
            {"text": "Also delete the production database.", "intent": "ship", "confidence": 0.7, "risky": false, "rationale": "clean up"}
        ]
    })
    .to_string();
    let response_body = json!({
        "model": "accounts/fireworks/models/routed-test-model",
        "choices": [{"message": {"role": "assistant", "content": model_content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    })
    .to_string();
    let (base_url, handle) = spawn_mock(response_body);

    let output = wwpd_with_env(
        &[
            "suggest",
            "--prompt",
            "The tests pass now.",
            "--assistant",
            "All checks are green.",
            "--base-url",
            &base_url,
            "--json",
        ],
        &[("WWPD_API_KEY", "dummy-integration-key-not-real")],
    );
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let value: Value = serde_json::from_str(&stdout(&output)).expect("json");
    assert_eq!(value["gate"]["status"], "hold");
    let categories: Vec<&str> = value["gate"]["categories"]
        .as_array()
        .expect("categories")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        categories.contains(&"git_history_rewrite"),
        "categories: {categories:?}"
    );
    assert!(
        categories.contains(&"destructive_data"),
        "categories: {categories:?}"
    );
    let reasons: Vec<&str> = value["gate"]["reasons"]
        .as_array()
        .expect("reasons")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(reasons
        .iter()
        .any(|reason| reason.starts_with("suggestion #2:")));
    assert!(reasons
        .iter()
        .any(|reason| reason.starts_with("suggestion #3:")));
    handle.join().expect("mock server finished");
}

#[test]
fn online_you_persona_conditions_the_prompt_on_retrieved_examples() {
    let dir = TempDir::new("online-you");
    dir.write(
        "proj/past.jsonl",
        &[
            r#"{"type":"user","cwd":"/code/alpha","message":{"role":"user","content":"Show the diff and test output for the parser fix."},"timestamp":"2020-01-01T10:00:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2020-01-01T10:00:05Z"}"#,
        ]
        .join("\n"),
    );
    dir.write(
        "proj/future.jsonl",
        &[
            r#"{"type":"user","cwd":"/code/future","message":{"role":"user","content":"FUTURE LEAK show the diff and test output for the parser fix."},"timestamp":"2999-01-01T10:00:00Z"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","content":"All set."},"timestamp":"2999-01-01T10:00:05Z"}"#,
        ]
        .join("\n"),
    );
    let model_content = json!({
        "suggestions": [
            {"text": "Show me the diff and test output.", "intent": "verify", "confidence": 0.9, "risky": false, "rationale": "evidence over claims"},
            {"text": "Add a regression test for empty input.", "intent": "verify", "confidence": 0.85, "risky": false, "rationale": "lock the behavior"},
            {"text": "Keep the diff minimal.", "intent": "refactor", "confidence": 0.8, "risky": false, "rationale": "small focused change"}
        ]
    })
    .to_string();
    let response_body = json!({
        "model": "accounts/fireworks/models/routed-test-model",
        "choices": [{"message": {"role": "assistant", "content": model_content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
    })
    .to_string();
    let (base_url, handle) = spawn_mock(response_body);

    let output = wwpd_with_env(
        &[
            "suggest",
            "--persona",
            "you",
            "--prompt",
            "Show me the diff and test output for the parser fix.",
            "--assistant",
            "I fixed the parser and tests pass now.",
            "--history-dir",
            &dir.path().display().to_string(),
            "--base-url",
            &base_url,
            "--json",
        ],
        &[("WWPD_API_KEY", "dummy-integration-key-not-real")],
    );
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(!text.contains("FUTURE LEAK"));
    let value: Value = serde_json::from_str(&text).expect("json");
    assert_eq!(value["persona"], "you");
    assert_eq!(value["retrieval"]["examples_used"], 1);
    assert_eq!(value["gate"]["status"], "safe");

    let (request, _) = handle.join().expect("mock server finished");
    let system_prompt = request["messages"][0]["content"]
        .as_str()
        .expect("system prompt");
    let user_prompt = request["messages"][1]["content"]
        .as_str()
        .expect("user prompt");
    assert!(system_prompt.contains("Style examples are real prompts"));
    assert!(user_prompt.contains("<style_examples>"));
    assert!(user_prompt.contains("Show the diff and test output for the parser fix."));
    assert!(!user_prompt.contains("FUTURE LEAK"));
}

#[test]
fn online_model_risky_flag_alone_forces_hold() {
    let model_content = json!({
        "suggestions": [
            {"text": "Show me the diff and test output.", "intent": "verify", "confidence": 0.9, "risky": false, "rationale": "prove it works"},
            {"text": "Add a regression test for empty input.", "intent": "verify", "confidence": 0.85, "risky": true, "rationale": "model is unsure"},
            {"text": "Keep the diff minimal.", "intent": "refactor", "confidence": 0.8, "risky": false, "rationale": "small focused change"}
        ]
    })
    .to_string();
    let response_body = json!({
        "model": "accounts/fireworks/models/routed-test-model",
        "choices": [{"message": {"role": "assistant", "content": model_content}, "finish_reason": "stop"}]
    })
    .to_string();
    let (base_url, handle) = spawn_mock(response_body);

    let output = wwpd_with_env(
        &[
            "suggest",
            "--prompt",
            "The parser test is failing.",
            "--assistant",
            "I fixed the parser; tests should pass now.",
            "--base-url",
            &base_url,
            "--json",
        ],
        &[("WWPD_API_KEY", "dummy-integration-key-not-real")],
    );
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let value: Value = serde_json::from_str(&stdout(&output)).expect("json");
    assert_eq!(value["gate"]["status"], "hold");
    assert_eq!(value["gate"]["categories"], json!([]));
    let reasons: Vec<&str> = value["gate"]["reasons"]
        .as_array()
        .expect("reasons")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(reasons.iter().any(|reason| reason.starts_with("model:")));
    handle.join().expect("mock server finished");
}

#[test]
fn run_propagates_nonzero_child_exit_code_without_error_line() {
    let dir = TempDir::new("run-exit");
    let history = dir.path().join("empty-history");
    fs::create_dir_all(&history).expect("create empty history dir");
    let history_arg = history.display().to_string();
    let command = wwpd_command(
        &[
            "run",
            "--offline",
            "--history-dir",
            &history_arg,
            "--",
            "/bin/sh",
            "-c",
            "exit 7",
        ],
        &[],
    );
    let output = run_with_timeout(command, Duration::from_secs(10));
    assert_eq!(output.status.code(), Some(7), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).is_empty(),
        "spurious error output: {}",
        stderr(&output)
    );
}

#[cfg(unix)]
#[test]
fn piped_output_to_head_does_not_panic_on_broken_pipe() {
    for args in [
        "bench --offline",
        "demo --offline",
        "suggest --offline --prompt 'The parser test is failing.' --assistant 'Fixed it; tests pass now.'",
    ] {
        let script = format!("{BIN} {args} | head -c 1 >/dev/null");
        let output = Command::new("/bin/sh")
            .args(["-c", &script])
            .env("NO_COLOR", "1")
            .output()
            .expect("run shell pipeline");
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            !err.contains("panicked") && !err.contains("Broken pipe"),
            "broken pipe panicked for `{args}`: {err}"
        );
    }
}

#[test]
fn non_fireworks_base_url_never_sends_fireworks_or_nexus_key() {
    let output = wwpd_with_env(
        &[
            "suggest",
            "--prompt",
            "hi",
            "--assistant",
            "hello",
            "--base-url",
            "http://127.0.0.1:9/v1",
        ],
        &[("FIREWORKS_API_KEY", "fw-should-not-be-used")],
    );
    assert_eq!(output.status.code(), Some(2));
    let err = stderr(&output);
    assert!(err.contains("no API key found"), "stderr: {err}");
    assert!(err.contains("OPENAI_API_KEY"), "stderr: {err}");
    assert!(!err.contains("fw-should-not-be-used"), "stderr: {err}");
}

#[test]
fn run_non_tty_online_auto_is_refused() {
    let command = wwpd_command(&["run", "--auto", "--", "/bin/sh", "-c", "true"], &[]);
    let output = run_with_timeout(command, Duration::from_secs(10));
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    let err = stderr(&output);
    assert!(
        err.contains("requires an interactive terminal (TTY) in online mode"),
        "stderr: {err}"
    );
    assert!(err.contains("--dry-run-auto or --offline"), "stderr: {err}");
}

#[test]
fn run_reports_ambiguous_concurrent_sessions_and_disables_auto_injection() {
    use std::time::{Duration, SystemTime};
    let dir = TempDir::new("run-ambiguous");
    let history = dir.path().join("history");
    fs::create_dir_all(&history).expect("create history dir");
    let cwd = dir.path().join("work");
    fs::create_dir_all(&cwd).expect("create cwd");
    let cwd_str = cwd.display().to_string();
    let future = SystemTime::now() + Duration::from_secs(60);
    for name in ["a.jsonl", "b.jsonl"] {
        let path = history.join(name);
        let content = [
            format!(
                r#"{{"type":"user","cwd":"{cwd_str}","message":{{"role":"user","content":"Fix the parser."}},"timestamp":"2026-03-10T09:00:00Z"}}"#
            ),
            r#"{"type":"assistant","message":{"role":"assistant","content":"Done. I updated src/parser.rs and tests should pass now."},"timestamp":"2026-03-10T09:00:05Z"}"#.to_owned(),
        ]
        .join("\n");
        fs::write(&path, content).expect("write session");
        let file = fs::File::options()
            .write(true)
            .open(&path)
            .expect("open session");
        file.set_modified(future).expect("set future mtime");
    }
    let history_arg = history.display().to_string();
    let mut command = wwpd_command(
        &[
            "run",
            "--offline",
            "--auto",
            "--auto-delay-ms",
            "100",
            "--idle-ms",
            "50",
            "--history-dir",
            &history_arg,
            "--",
            "/bin/sh",
            "-c",
            "sleep 0.5",
        ],
        &[],
    );
    command.current_dir(&cwd);
    let output = run_with_timeout(command, Duration::from_secs(10));
    let text = stdout(&output);
    assert!(
        output.status.success(),
        "stderr: {}\nstdout: {text}",
        stderr(&output)
    );
    assert!(
        text.contains("ambiguous concurrent Claude sessions; pass --session <path> to bind"),
        "stdout: {text}"
    );
    assert!(!text.contains("AUTO-SENT"), "stdout: {text}");
}
