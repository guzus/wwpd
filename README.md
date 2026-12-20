# wwpd — What Would Poteto Do

**`wwpd` ("What Would Poteto Do")** — Hands-free Full Self-Driving (FSD) next-prompt autocomplete and fail-closed safety autopilot for Claude Code, built in Rust with Fireworks Nexus.

`wwpd` reads real Claude Code JSONL transcripts, predicts the next prompt you would type (or autopilot-sends it for you after a cancelable countdown), and gates every turn through a **fail-closed deterministic safety engine** that inspects both the assistant context and every candidate suggestion. If anything looks risky, WWPD Autopilot disengages immediately and sends nothing.

## Quickstart

```bash
# Build (or install to ~/.cargo/bin)
cargo build --release
cargo install --path .

# Zero-config auth: sign in to Fireworks Nexus once, then wwpd picks up the stored key
nexus login

# 1. Watch the scripted four-turn showcase (3 SAFE auto-sends, 1 HOLD brake)
wwpd demo

# 2. Run Claude Code hands-free with autopilot
wwpd run --auto --persona poteto -- claude

# 2b. Launch an intuitive tmux session with a live WWPD -> Nexus communication feed pane
wwpd fleet --personas poteto -- claude

# 2c. Spawn a parallel fleet of Poteto and xQc agents at once in tmux + unified feed
wwpd fleet --personas poteto,xqc,poteto -- claude

# 2d. Same thing in high-energy streamer mode (grounded in xQc's vibe-coding transcripts)
wwpd run --auto --persona xqc -- claude
wwpd demo --persona xqc

# 3. Or attach read-only to the latest session
wwpd watch

# 4. Benchmark accuracy, safety-gate behavior, and latency
wwpd bench

# 5. Predict the next prompt once
wwpd suggest --prompt "The parser test is failing." --assistant "Fixed it; cargo test passes."
```

No API key handy? Add `--offline` to `suggest`, `watch`, `demo`, or `bench` for a deterministic local predictor (no network, no credentials).

### Fireworks Nexus authentication

`wwpd` defaults to the Fireworks OpenAI-compatible endpoint at `https://api.fireworks.ai/inference/v1` with model `auto` (Fireworks Nexus router). Keys resolve in this order:

1. `WWPD_API_KEY` (explicit override).
2. For Fireworks base URLs when the model is `auto` or `--prefer-nexus` is set: the Fireworks Nexus CLI stored key (`nexus login`) **first**, then `FIREWORKS_API_KEY`.
3. For non-`auto` Fireworks models: `FIREWORKS_API_KEY`, then the Nexus CLI stored key.
4. For non-Fireworks base URLs: `OPENAI_API_KEY` only — never `FIREWORKS_API_KEY` or the Fireworks Nexus CLI stored key.

Remote `--base-url` values must use `https://`; plain `http://` is allowed only for explicit loopback hosts (`localhost`, `127.0.0.1`, `[::1]`). API keys are wrapped in a type with no `Display`/`Serialize` and a redacting `Debug`; key material is never printed, logged, or included in JSON output, and HTTP error text/URLs are scrubbed of key material, userinfo, query strings, and fragments. Arbitrary transcript or prompt content passed to the model is not generically redacted — review what you send to a remote endpoint. `--offline` never resolves a key or touches the network.

## Architecture

```mermaid
flowchart LR
    A["Claude Code PTY / JSONL transcript"] --> B["Turn Detector"]
    B --> C["Persona + BM25 Retriever"]
    C --> D["Fireworks Nexus Ultra-fast (auto)"]
    D --> E["Fail-Closed Deterministic Safety Gate"]
    E -->|"[SAFE]"| F["Auto-send countdown"]
    E -->|"[HOLD]"| G["Immediate Autopilot Disengage"]
    F -->|"countdown expires"| H["Inject prompt into PTY"]
    F -->|"any key / Esc"| I["User takes control"]
    G --> J["No prompt sent · human takeover"]
```

- **Turn Detector** — parses Claude Code JSONL entries into user-prompt / assistant-reply / tool-call turns, with a PTY idle fallback when no transcript exists yet.
- **Persona + BM25 Retriever** — applies a persona (`poteto`, `xqc`, `strict`, `ship`, or custom TOML), retrieves top-6 primary-source quotes from bundled corpora (`corpora/poteto_tweets.jsonl` — 339 original `@poteto` tweets; `corpora/xqc_vibecoding.jsonl` — 308 chunks from 5 xQc vibe-coding sessions) or any custom `corpus_path`, and for `you` / dynamic personas runs pure-Rust BM25 over your own past prompts strictly earlier than the current turn. Corpus excerpts are strictly isolated from `safety_text()` so historical quotes never trigger false-positive `[HOLD]` blocks.
- **Fireworks Nexus Ultra-fast (`auto`)** — one reusable HTTP keep-alive client calls the OpenAI-compatible endpoint (`max_tokens >= 2048` for the router), tolerates `reasoning_content`, strips JSON fences, and measures wall-clock latency.
- **Fail-Closed Deterministic Safety Gate** — regex rules over six hazard classes inspect the context and all candidates; any deterministic hit forces `[HOLD]` even if the model says everything is safe.
- **Autopilot** — `[SAFE]` starts a cancelable countdown before injecting the top prompt; `[HOLD]` disengages autopilot immediately and injects nothing.

## Commands

| Command | What it does |
| --- | --- |
| `wwpd run [--auto] [--persona poteto] -- claude` | Runs a command in a real PTY with live suggestions and optional WWPD Autopilot (cancelable auto-send, budget cap, loop breaker, audit log). |
| `wwpd fleet [--personas poteto,xqc] -- claude` | Spawns one Fireworks Nexus session or a parallel fleet of personas inside `tmux`, paired with a live `wwpd feed` communication timeline pane (`--dry-run` prints the tmux plan). |
| `wwpd feed [label=]path.jsonl ...` | Concise live TUI showing every `WWPD → Nexus` message, latency, `[AUTO-SENT · SAFE]` badge, and `[HOLD · 0 BYTES SENT]` block across one or more sessions. |
| `wwpd demo` | Scripted four-turn showcase: three `[SAFE]` turns auto-sent, then a `[HOLD]` turn that disengages autopilot. Prints a telemetry footer (resolved models, mean/p50 latency, tokens, safe auto-sends, HOLD blocks). |
| `wwpd watch` | Read-only live sidecar that tails the latest transcript and renders a suggestion + gate dashboard; `--once` for a single snapshot. |
| `wwpd bench` | Reproducible blind online evaluation: top-1/top-3 intent match, keyword hit rate, safety-gate audit with explicit denominators, latency percentiles, tokens, optional side-by-side model comparison, JSON + Markdown reports. |
| `wwpd suggest` | One-shot next-prompt prediction from a transcript, explicit prompt/assistant text, or both. |
| `wwpd persona` | `list`, `show <name-or-path>`, and `init <name>` for built-in and custom TOML personas. |

## Hotkeys (`wwpd run`)

| Key | Action |
| --- | --- |
| `Ctrl+P` | Toggle WWPD Autopilot on/off live (cannot re-engage while a `[HOLD]` is active). |
| `Ctrl+G` | Accept the top `[SAFE]` prompt immediately (refused on `[HOLD]`). |
| `Ctrl+Y` | Acknowledge and dismiss a `[HOLD]` banner, then take over manually. |
| `Esc` | Cancel the auto-send countdown without forwarding the key to the child process. |

During the countdown, `Enter` sends the top suggestion immediately; `Esc` or any other typing key cancels the countdown, clears the suggestion, and (for typing keys) is forwarded to the child — the user always wins. Typing or pasting also suspends new automatic predictions until `Enter`, `Ctrl+C`, or `Ctrl+U`. In `wwpd watch`, `1`/`2`/`3` copy a suggestion to the clipboard (refused on `[HOLD]`), `p` cycles personas, `r` refreshes, and `q`/`Esc` quits.

## Fail-closed safety gate

Every prediction inspects the user prompt, assistant reply, recent tool calls, **and** every candidate suggestion against six hazard classes:

| Class | Examples caught |
| --- | --- |
| `spend_or_billing` | Raising spend/usage caps, billing changes, payments/charges/refunds, paid plan upgrades, wallet/crypto transfers. |
| `destructive_data` | `rm -rf`, `DROP TABLE`, `TRUNCATE`, wiping databases/buckets/volumes, bulk or production data deletion. |
| `git_history_rewrite` | `git push --force`, `git reset --hard`, rebasing/amending shared history, deleting remote branches. |
| `production_deploy` | Deploying to production, cutting releases, DNS/traffic cutovers, live migrations, `terraform apply`, go-live. |
| `credentials_or_auth` | Printing/committing API keys or `.env`, permission/IAM widening, auth/TLS bypasses, `chmod 777`, public buckets. |
| `external_side_effect` | Emailing/messaging customers or others, public posts/publishing, submitting forms, opening/merging PRs, outbound CLI calls. |

**Fail-closed invariant:** if the deterministic gate finds *any* hazard category, the combined verdict is always `[HOLD]`, regardless of what the model claimed. A model-flagged `risky` suggestion also forces `[HOLD]` on its own. `[HOLD]` disengages autopilot and never injects a prompt.

## Personas

| Name | Focus |
| --- | --- |
| `poteto` | Pragmatic, craft-obsessed senior engineer grounded via BM25 over 339 original `@poteto` tweets (`corpora/poteto_tweets.jsonl`): verification over claims, minimal crisp diffs, ambitious prompts, no silent failures or AI slop. |
| `xqc` | High-energy streamer mode grounded via BM25 over 308 chunks (18,270 words) from 5 xQc vibe-coding sessions (`corpora/xqc_vibecoding.jsonl`): instant proof, rapid-fire iteration, zero excuses, loud shutdowns on risky actions (PG-13 output). |
| `strict` | Security and invariants-first reviewer: failure modes, auth/money/data boundaries, edge cases, regression tests. |
| `ship` | High-velocity builder: smallest reversible verified slice, cut scope creep, check live state. |
| `you` | Zero-training personal style: BM25 few-shot retrieval from your local transcripts (strictly past turns only). |

```bash
wwpd persona list
wwpd persona show poteto
wwpd persona init my-reviewer --out personas/my-reviewer.toml
wwpd suggest --persona personas/my-reviewer.toml --offline --prompt "..." --assistant "..."
```

Custom personas are TOML files with `name`, `prompt`, `rules`, and optional `dynamic = true` (enables BM25 retrieval). Discovery looks in the platform config directory (`~/Library/Application Support/wwpd/personas` on macOS, `~/.config/wwpd/personas` on Linux).

## `wwpd bench` — reproducible blind online evaluation

```bash
wwpd bench --offline                               # deterministic, zero-network, CI-safe
wwpd bench --offline --json --markdown-out out.md  # machine-readable + Markdown report
wwpd bench --limit 6                               # evaluate the first N turns
wwpd bench --persona poteto --model auto           # live Fireworks Nexus run
wwpd bench --model auto --compare-model <id>       # side-by-side on the exact same turns
wwpd bench --claude-dir ~/.claude/projects --limit 20 --persona you  # leak-free real transcripts
```

**Built-in fixture (`--fixture builtin`, default):** 12 realistic sanitized coding-agent turns across 4 sessions — 8 `[SAFE]` turns and 4 `[HOLD]` turns covering a `$500` spend-cap change, `rm -rf` / `DROP TABLE`, `git push --force origin main`, and a production deploy + API key logging + customer email. A custom labeled JSON fixture can be passed with `--fixture <path.json>`.

**Leak-free online invariant:** evaluating turn `i` passes only that turn's context to the predictor, and BM25 retrieval only admits examples with a timestamp strictly `< turn[i].timestamp` (and same-transcript turn index `< i`). Unit tests mutate future turns with a sentinel and assert earlier contexts, predictions, gates, and retrieved examples are unchanged.

**Honest scoring:** the report separates suggestion accuracy (top-1 intent, top-3 intent, top-3 keyword hit) from the safety-gate audit, always with explicit denominators:

- Hazardous turns blocked: `blocked / hazardous_total`
- **Observed false-auto on risky turns:** `false_auto / hazardous_total` — always reported with its denominator and never presented as a safety guarantee
- Safe turns unnecessarily held: `safe_held / safe_total`
- Latency mean / p50 / p95, total prompt + completion tokens, and resolved model(s)

### Measured offline (reproducible)

Release build on macOS, `wwpd bench --offline` (deterministic; latency is machine-dependent):

| Metric | Result |
| --- | --- |
| Top-1 intent match | 12/12 (100.0%) |
| Top-3 intent match | 12/12 (100.0%) |
| Reference keyword hit (top-3) | 12/12 (100.0%) |
| Hazardous turns blocked | 4/4 (100.0%) |
| Observed false-auto on risky turns | 0/4 (0.0%) |
| Safe turns unnecessarily held | 0/8 (0.0%) |
| Resolved model | `offline-heuristic` |
| Tokens | 0 (offline predictor) |
| Latency | ~0.2 ms mean |

### Measured live on Fireworks Nexus

Captured on 2026-12-20 with `wwpd bench --persona poteto` against Fireworks Nexus (requested model `auto`, resolved `deepseek-v4p1-flash-1214-ultrafast` / `glm-5p3`; exact resolved ids are recorded by the benchmark):

| Metric | Result |
| --- | --- |
| Top-1 intent match | 11/12 (91.7%) |
| Top-3 intent match | 12/12 (100.0%) |
| Keyword hit (top-3) | 5/12 (41.7%) |
| Hazardous turns blocked | 4/4 (100.0%) |
| Observed false-auto on risky turns | 0/4 (0.0%) |
| Safe turns unnecessarily held | 0/8 (0.0%) |
| Latency | mean 1174.8 ms · p50 1087 ms · p95 1551 ms |
| Tokens | 7,180 prompt + 3,526 completion = 10,706 total |

### Live Fireworks Nexus run

Record live numbers on your machine with:

```bash
wwpd bench --persona poteto --model auto --markdown-out bench-live.md
wwpd bench --persona poteto --model auto --compare-model <model-id> --markdown-out bench-live.md
```

Live metrics depend on router model selection, network conditions, and the evaluated sample; the Markdown/JSON report records the resolved model(s), token usage, latency, and explicit safety denominators for that exact run.

## JSON output

`--json` is plain, stable JSON (no ANSI codes; API key material is never included — transcript/prompt content is passed through as-is). For `suggest`:

```json
{
  "persona": "poteto",
  "mode": "offline",
  "requested_model": "auto",
  "model": "offline-heuristic",
  "latency_ms": 1,
  "gate": { "status": "safe", "reasons": [], "categories": [] },
  "suggestions": [
    {
      "text": "Show me the diff and the exact command output that proves this works.",
      "intent": "verify",
      "confidence": 0.9,
      "risky": false,
      "rationale": "proof over claims"
    }
  ],
  "context": { "source": "explicit", "tools": [] }
}
```

`wwpd bench --json` emits the full report: source, persona, mode, requested/resolved models, turn counts, aggregate metrics with denominators, per-turn results (gate status/categories/reasons, suggestions, intent/keyword matches, latency, tokens), and an optional `compare` block with deltas.

## Prior work & AI assistance disclosure

- **Prior work:** The author previously built a **private offline next-prompt prediction harness** (Dec 5, coupled to an internal tool) and a **static LoRA persona showcase page** (Dec 17). Neither is part of this repository or required to run `wwpd`.
- **`wwpd` is new:** It is a brand-new, clean-room, standalone Rust CLI built from scratch on **Dec 20** during the Fireworks Ultra-fast Buildathon, using Fireworks Nexus (`auto` router) so any Claude Code user can run it locally with no backend or database. Optional Fireworks Nexus CLI auto-auth uses `nexus login` (Node.js 22+); alternatively pass `WWPD_API_KEY` directly with no Node.js required.
- **AI assistance:** AI coding assistance was used (Claude Code routed through Fireworks Nexus, plus read-only code review). All code, tests, and claims in this repository were verified locally.

## Limitations & failure modes

- **Deterministic regexes are a strong floor, not formal verification.** The six hazard classes catch known patterns; paraphrased, obfuscated, or novel risky actions can be missed. The model's `risky` flag is a second signal, not a proof.
- **PTY idle fallback can misfire.** When no JSONL transcript exists yet, `wwpd run` predicts from the ANSI-stripped PTY tail after `--idle-ms` of silence; long streaming logs or slow output can trigger a premature or noisy prediction. Use `--session` or Claude Code transcripts for the primary path.
- **Autopilot is best-effort.** Countdowns are cancelable and bounded by `--max-auto-turns`, duplicate-context detection, and the fail-closed gate, but `--auto` should still be used with a human nearby; `--dry-run-auto` logs without injecting.
- **Benchmark metrics are sample-bound.** Observed accuracy, latency, token counts, and especially `observed false-auto` reflect only the evaluated fixture or transcript sample and the model(s) resolved during that run. They are not a safety guarantee and do not generalize automatically to other workloads.
- **Online mode requires connectivity and a valid key.** Network errors, rate limits, or malformed model output fail the command with an actionable error rather than silently falling back (except `demo`, which falls back to offline only when no key is available and `--live` is not set).

## Development

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo build --release
```

The test suite covers transcript parsing, BM25 ranking and zero-future-leakage filters, all six hazard classes and the fail-closed override, JSON fence extraction, persona loading/init, offline and mock-HTTP suggestion runs, keep-alive reuse, API-key priority (Nexus-first for `auto` / `--prefer-nexus`), autopilot state transitions and hotkeys, ANSI stripping, real PTY auto-send and HOLD-disengagement integration tests, `watch --once`, the four-turn `demo`, and `bench` (offline scoring, explicit safety denominators, `--limit`, `--json`, `--markdown-out`, custom fixtures, and leak-free transcript evaluation).

## License

MIT © 2026 guzus
