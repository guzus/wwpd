# Persona Voice Corpora (`corpora/`)

Primary-source corpora bundled with `wwpd` and indexed in-memory with pure-Rust BM25 (`src/corpus.rs`) so built-in personas ground every next-prompt prediction in real voice, phrasing, and instincts rather than generic prompt summaries.

| File | Persona | Records | Words | Source |
|---|---|---:|---:|---|
| `poteto_tweets.jsonl` | `poteto` | 339 | 9,397 | Public original X posts by `@poteto` (Lauren Tan), deduplicated, retweets excluded |
| `xqc_vibecoding.jsonl` | `xqc` | 308 | 18,270 | Transcripts from 5 public xQc vibe-coding YouTube sessions (`sOTJA_XfWUA`, `ygZFjsGT8KQ`, `cDvkGrQkSs4`, `4IS1YG1tM70`, `de6EZdLnBkU`) |

## How `wwpd` uses these files

1. Both JSONL files are compiled into the `wwpd` binary (`include_str!`) and lazily indexed once per process with pure-Rust BM25 (`src/corpus.rs`).
2. On every `suggest`, `run`, `watch`, `demo`, or `bench` turn, `wwpd` retrieves the top 6 most relevant excerpts for the current coding context (backfilling with high-signal anchors if lexical overlap is sparse) and attaches them inside `<persona_corpus>` in the Fireworks Nexus prompt.
3. **Safety isolation invariant:** corpus excerpts are **never** fed into `SuggestContext::safety_text()` (`src/safety.rs`), so words inside a historical tweet or transcript can never cause a false-positive `[HOLD]` on a safe coding turn.
4. Custom TOML personas can attach any local `.jsonl`, `.txt`, or `.md` voice corpus via `corpus_path = "/path/to/corpus.jsonl"`.
