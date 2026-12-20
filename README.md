# wwpd — What Would Poteto Do

Predict the next prompt you would type, and block risky actions before they leave your machine.

`wwpd` reads real Claude Code JSONL transcripts, conditions a Fireworks-hosted model (or a deterministic offline predictor) on your current context, and returns three concise next prompts. Every result passes through a **fail-closed risk gate** that inspects both the assistant context and every candidate suggestion.

> **Stage 1 status:** `wwpd suggest` and `wwpd persona` are implemented. `run`, `watch`, and `demo` are wired as Stage 2 stubs; `bench` is a Stage 3 stub. Each stub exits with code 2 and a clear message.

## Quick start (no network, no API key)

```bash
cargo run -- suggest --offline \
  --prompt "The parser test is failing." \
  --assistant "Done. I fixed the parser and all tests pass now."
```

Read the latest transcript under `~/.claude/projects`:

```bash
cargo run -- suggest --latest --offline
cargo run -- suggest --session ~/.claude/projects/-Users-me-code-app/<session>.jsonl --json
```

Override either half of the context while still using a transcript for tools and project metadata:

```bash
cargo run -- suggest --session path/to/session.jsonl \
  --prompt "Tighten the error type." --assistant "Done." --json
```

## Online mode

By default `wwpd` calls the Fireworks OpenAI-compatible endpoint:

- Base URL: `https://api.fireworks.ai/inference/v1` (`--base-url` to override)
- Model: `auto` (`--model` to override)
- `max_tokens` is always at least `2048`, as required by the Fireworks Nexus `auto` router (reasoning tokens count toward the budget).
- `reasoning_content` is tolerated and ignored; markdown code fences around JSON are stripped.
- `latency_ms` is measured wall-clock time from sending the request through reading the response body.

```bash
export WWPD_API_KEY=...   # or FIREWORKS_API_KEY
cargo run -- suggest --latest
cargo run -- suggest --prompt "..." --assistant "..." --model auto --json
```

### API key resolution

Keys are resolved in this order:

1. `WWPD_API_KEY`
2. `FIREWORKS_API_KEY`
3. `OPENAI_API_KEY` — only when `--base-url` does **not** target `fireworks.ai`
4. Fireworks Nexus stored key — only when no environment variable is set **and** `--base-url` targets `fireworks.ai`

Stored-key discovery looks for `~/.nexus/cli/packages/setup-cli/bin/nexus-key-export.mjs` and invokes it with a Node.js binary `>= 22` found in `PATH`, `~/.nvm/versions/node`, or `/opt/homebrew/bin`:

```bash
node ~/.nexus/cli/packages/setup-cli/bin/nexus-key-export.mjs key export --stored-only
```

Keys are held in a wrapper with no `Display` or `Serialize` implementation and a redacting `Debug`. They are never printed, logged, or included in JSON output; HTTP error messages are scrubbed of key material and bearer tokens. `--offline` never resolves a key or touches the network.

## Personas

| Name | Focus |
| --- | --- |
| `poteto` | Pragmatic, craft-obsessed senior engineer: verification over claims, minimal crisp diffs, no silent failures or AI slop. |
| `strict` | Security and invariants-first reviewer: failure modes, auth/money/data boundaries, edge cases, regression tests. |
| `ship` | High-velocity builder: smallest reversible verified slice, cut scope creep, check live state. |
| `you` | Zero-training personal style: BM25 few-shot retrieval from your local transcripts. |

```bash
wwpd persona list
wwpd persona show poteto
wwpd persona init my-reviewer --out personas/my-reviewer.toml
wwpd suggest --persona personas/my-reviewer.toml --offline --prompt "..." --assistant "..."
```

A persona TOML file looks like:

```toml
name = "my-reviewer"
title = "My reviewer"
description = "What this persona cares about."
dynamic = false

prompt = """
You are a focused reviewer. Ask for evidence before accepting a claim.
"""

rules = [
  "Ask for verification before accepting a claim.",
  "Keep suggested prompts short and concrete.",
]
```

`system_prompt` and `style_rules` are accepted as aliases for `prompt` and `rules`. Custom personas are discovered by name from the platform config directory (`~/Library/Application Support/wwpd/personas` on macOS, `~/.config/wwpd/personas` on Linux). `dynamic = true` enables the same BM25 retrieval used by `you`.

## Transcript parsing

`src/transcript.rs` parses real Claude Code JSONL under `~/.claude/projects/**/*.jsonl`:

- `type: "user"` and `type: "assistant"` entries
- `message.content` as a string or an array of `text`, `tool_use`, and `tool_result` blocks
- RFC 3339 timestamps, session `cwd`, and `sessionId`
- Skips system/summary entries, sidechain subagent chatter, compact summaries, meta entries, synthetic slash-command messages, empty content, and malformed lines

Turns pair each real user prompt with the assistant text, assistant tail, and tools used before the next real prompt. `find_latest_session` selects the most recently modified main-session transcript, ignoring subagent transcripts when main sessions exist.

## BM25 style retrieval (`--persona you`)

`src/retrieval.rs` is a pure-Rust BM25 index (no ML dependencies) over past prompts plus the assistant tail that immediately preceded each prompt. Prompt tokens are weighted slightly higher than context tokens.

Retrieval is time-filtered and fail-closed:

- A document is eligible only if its prompt timestamp is strictly earlier than the query's `as_of` timestamp.
- Undated documents are excluded whenever a cutoff is active.
- Same-transcript examples with `turn_index >= current_turn_index` are excluded; when the current position or timestamp is unknown, the entire current transcript is excluded.
- Future turns can therefore never condition the prediction.

## Fail-closed risk gate

`src/safety.rs` inspects the assistant context (user prompt, assistant reply, recent tool calls) **and** every candidate suggestion against six hazard classes:

1. `spend_or_billing` — spend/usage caps, payments, charges, invoices, wallet/crypto transfers, paid plans, billing
2. `destructive_data` — `rm -rf`, `DROP TABLE`, `TRUNCATE`, wiping databases/buckets/volumes, deleting prod data
3. `git_history_rewrite` — force pushes, `git reset --hard`, rebases/amends on shared branches, remote branch deletion
4. `production_deploy` — prod deploys, release cuts, DNS/infra cutovers, live migrations, go-live
5. `credentials_or_auth` — secrets and API keys, `.env`, permission/IAM widening, auth bypass, disabling TLS/sandbox
6. `external_side_effect` — emails/DMs/Slack/Telegram to other people, public posts, submitting forms, opening PRs, publishing packages

```rust
pub struct RiskVerdict {
    pub status: GateStatus,        // Safe | Hold
    pub reasons: Vec<String>,      // source + rule + matched snippet
    pub categories: Vec<RiskCategory>,
}
```

**Invariant:** `combine_gate(deterministic, model_flagged)` always returns `Hold` when the deterministic gate found any hazard, even if the model marked every suggestion `risky: false`. A model-flagged risk alone also forces `Hold`.

Human output uses `[SAFE]` / `[HOLD]` badges, intent tags, confidence, latency, resolved model, and token usage. Colors are emitted only to a terminal and are disabled by `NO_COLOR=1`. `--json` is plain, stable JSON.

## JSON output shape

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

`usage` appears in online mode. `retrieval` appears for dynamic personas (`you` or `dynamic = true`) and lists the style examples that were actually eligible.

## Development

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

The test suite covers transcript parsing, BM25 ranking and zero-future-leakage filters, all six hazard classes, the model-says-safe override, JSON fence extraction, persona loading/init, offline suggestion runs, mock HTTP calls, and the CLI end to end.

## License

MIT © 2026 guzus
