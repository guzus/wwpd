//! Pure-Rust BM25 retrieval over a developer's past prompts and the assistant
//! context that preceded them. No ML dependencies, no network.
//!
//! Retrieval is time-filtered: a document is eligible only when its prompt
//! timestamp is strictly earlier than the query's `as_of` timestamp (and,
//! for the current transcript, only when it belongs to an earlier turn).

use std::collections::{HashMap, HashSet};
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::transcript::{self, Transcript};

/// Default number of style examples returned.
pub const DEFAULT_TOP_K: usize = 3;

const K1: f64 = 1.5;
const B: f64 = 0.75;
const PROMPT_WEIGHT: f64 = 1.6;
const CONTEXT_WEIGHT: f64 = 1.0;

const STOPWORDS: &[&str] = &[
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "but", "by", "can", "could", "did", "do", "does",
    "doing", "done", "for", "from", "get", "got", "had", "has", "have", "having", "he", "her",
    "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "let",
    "like", "me", "more", "most", "my", "need", "no", "not", "now", "of", "ok", "okay", "on",
    "one", "only", "or", "our", "ours", "out", "over", "please", "really", "should", "so", "some",
    "than", "that", "the", "their", "theirs", "them", "then", "there", "these", "they", "this",
    "those", "to", "too", "up", "us", "use", "used", "using", "very", "want", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "why", "will", "with", "would", "you",
    "your", "yours",
];

/// A past prompt plus the assistant reply that immediately preceded it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleExample {
    /// What the developer typed.
    pub prompt: String,
    /// Tail of the assistant reply in the previous turn (empty for turn 0).
    pub preceding_assistant: String,
    /// Timestamp of the prompt itself.
    pub timestamp: Option<DateTime<Utc>>,
    /// Project name derived from the transcript cwd.
    pub project: Option<String>,
    /// Transcript file the example came from.
    pub source: PathBuf,
    /// Zero-based turn index inside `source`.
    pub turn_index: usize,
}

/// Time and source guard applied during search.
#[derive(Debug, Clone, Default)]
pub struct SearchFilter<'a> {
    /// Only examples strictly earlier than this timestamp are eligible.
    /// Examples without a timestamp are excluded when this is `Some`.
    pub as_of: Option<DateTime<Utc>>,
    /// Transcript file that owns the current turn.
    pub current_source: Option<&'a Path>,
    /// Index of the current turn inside `current_source`. When `Some(i)`,
    /// same-source examples with `turn_index >= i` are excluded. When `None`
    /// with `current_source` set, the entire current transcript is excluded.
    pub current_turn_index: Option<usize>,
}

impl<'a> SearchFilter<'a> {
    /// No time or source restriction.
    pub fn none() -> Self {
        Self::default()
    }

    /// Only examples strictly earlier than `as_of`.
    pub fn before(as_of: DateTime<Utc>) -> Self {
        Self {
            as_of: Some(as_of),
            ..Self::default()
        }
    }

    /// Guard for a current turn inside a specific transcript.
    pub fn for_current(
        as_of: Option<DateTime<Utc>>,
        source: &'a Path,
        turn_index: Option<usize>,
    ) -> Self {
        Self {
            as_of,
            current_source: Some(source),
            current_turn_index: turn_index,
        }
    }

    fn is_eligible(&self, example: &StyleExample) -> bool {
        if let Some(source) = self.current_source {
            if example.source == source {
                match self.current_turn_index {
                    Some(current) if example.turn_index < current => {}
                    _ => return false,
                }
            }
        }
        match self.as_of {
            Some(cutoff) => example
                .timestamp
                .is_some_and(|timestamp| timestamp < cutoff),
            None => true,
        }
    }
}

/// A scored retrieval hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievedExample {
    pub example: StyleExample,
    pub score: f64,
}

#[derive(Debug, Clone)]
struct IndexedDoc {
    example: StyleExample,
    term_freqs: HashMap<String, f64>,
    length: f64,
}

/// An in-memory BM25F-style index over style examples.
///
/// Prompt tokens are weighted slightly higher than preceding-assistant tokens,
/// so a prompt that matches the query is a stronger signal than incidental
/// overlap in the assistant context.
#[derive(Debug, Clone, Default)]
pub struct Bm25Index {
    docs: Vec<IndexedDoc>,
}

impl Bm25Index {
    /// Build an index from examples.
    pub fn build(examples: Vec<StyleExample>) -> Self {
        let mut docs = Vec::with_capacity(examples.len());
        for example in examples {
            let mut term_freqs: HashMap<String, f64> = HashMap::new();
            for token in tokenize(&example.prompt) {
                *term_freqs.entry(token).or_insert(0.0) += PROMPT_WEIGHT;
            }
            for token in tokenize(&example.preceding_assistant) {
                *term_freqs.entry(token).or_insert(0.0) += CONTEXT_WEIGHT;
            }
            let length: f64 = term_freqs.values().sum();
            docs.push(IndexedDoc {
                example,
                term_freqs,
                length,
            });
        }
        Self { docs }
    }

    /// Number of indexed examples.
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// Whether the index has no examples.
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Return the top `top_k` eligible examples ranked by BM25 score.
    ///
    /// BM25 statistics (`df`, corpus size `N`, and `avgdl`) are computed
    /// strictly over the eligible filtered documents so future or otherwise
    /// filtered-out documents cannot change earlier scores or rankings.
    /// Examples with a score of zero are omitted. Ties are broken by recency,
    /// then source path and turn index for deterministic output.
    pub fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: &SearchFilter<'_>,
    ) -> Vec<RetrievedExample> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }

        let query_terms: HashSet<String> = tokenize(query).into_iter().collect();
        if query_terms.is_empty() {
            return Vec::new();
        }

        let eligible: Vec<&IndexedDoc> = self
            .docs
            .iter()
            .filter(|doc| filter.is_eligible(&doc.example))
            .collect();
        if eligible.is_empty() {
            return Vec::new();
        }

        let n = eligible.len() as f64;
        let mut df: HashMap<&str, usize> = HashMap::new();
        let mut total_length = 0.0;
        for doc in &eligible {
            total_length += doc.length;
            for term in &query_terms {
                if doc.term_freqs.get(term).is_some_and(|tf| *tf > 0.0) {
                    *df.entry(term.as_str()).or_insert(0) += 1;
                }
            }
        }
        let avgdl = total_length / n;
        let idf: HashMap<&str, f64> = df
            .iter()
            .map(|(term, count)| {
                let df = *count as f64;
                let value = (((n - df + 0.5) / (df + 0.5)) + 1.0).ln();
                (*term, value)
            })
            .collect();

        let mut hits: Vec<RetrievedExample> = Vec::new();
        for doc in eligible {
            let mut score = 0.0;
            for (term, term_idf) in &idf {
                let Some(&tf) = doc.term_freqs.get(*term) else {
                    continue;
                };
                if tf <= 0.0 {
                    continue;
                }
                let length_norm = if avgdl > 0.0 {
                    1.0 - B + B * doc.length / avgdl
                } else {
                    1.0
                };
                let denominator = tf + K1 * length_norm;
                if denominator > 0.0 {
                    score += term_idf * (tf * (K1 + 1.0)) / denominator;
                }
            }
            if score > 0.0 {
                hits.push(RetrievedExample {
                    example: doc.example.clone(),
                    score,
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.example.timestamp.cmp(&a.example.timestamp))
                .then_with(|| a.example.source.cmp(&b.example.source))
                .then_with(|| a.example.turn_index.cmp(&b.example.turn_index))
        });
        hits.truncate(top_k);
        hits
    }
}

/// Tokenize text for BM25: lowercase alphanumeric runs, dropping one-character
/// tokens and common English stopwords.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter_map(|raw| {
            if raw.is_empty() {
                return None;
            }
            let lower = raw.to_lowercase();
            if lower.chars().count() < 2 || STOPWORDS.contains(&lower.as_str()) {
                None
            } else {
                Some(lower)
            }
        })
        .collect()
}

/// Normalize a transcript path so source comparisons are stable.
pub fn normalize_source(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Turn a parsed transcript into retrieval documents.
///
/// Each prompt is paired with the assistant tail from the previous turn in the
/// same transcript (empty for the first turn).
pub fn examples_from_transcript(transcript: &Transcript, source: &Path) -> Vec<StyleExample> {
    let source = normalize_source(source);
    let mut examples = Vec::with_capacity(transcript.turns.len());
    for (index, turn) in transcript.turns.iter().enumerate() {
        let prompt = turn.user_prompt.trim();
        if prompt.is_empty() {
            continue;
        }
        let preceding_assistant = if index > 0 {
            transcript.turns[index - 1].assistant_tail.clone()
        } else {
            String::new()
        };
        examples.push(StyleExample {
            prompt: prompt.to_owned(),
            preceding_assistant,
            timestamp: turn.started_at,
            project: transcript.project.clone(),
            source: source.clone(),
            turn_index: index,
        });
    }
    examples
}

/// Default Claude Code history directory.
///
/// Honors `CLAUDE_CONFIG_DIR` first (`$CLAUDE_CONFIG_DIR/projects`), falling
/// back to `~/.claude/projects`.
pub fn default_history_dir() -> Option<PathBuf> {
    let config_dir = env::var_os("CLAUDE_CONFIG_DIR");
    default_history_dir_with(config_dir.as_deref(), dirs::home_dir().as_deref())
}

fn default_history_dir_with(
    claude_config_dir: Option<&OsStr>,
    home: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(dir) = claude_config_dir {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir).join("projects"));
        }
    }
    home.map(|home| home.join(".claude").join("projects"))
}

/// Summary of loading the history directory into an index.
#[derive(Debug, Clone)]
pub struct HistoryIndex {
    pub index: Bm25Index,
    pub history_dir: PathBuf,
    pub files_found: usize,
    pub files_parsed: usize,
    pub examples_indexed: usize,
}

/// Scan `history_dir` for Claude Code transcripts and build a BM25 index.
///
/// Missing directories, unreadable files, and malformed lines are tolerated;
/// the result is simply an index with fewer examples.
pub fn load_history_index(history_dir: &Path) -> HistoryIndex {
    let files = transcript::session_files(history_dir);
    let files_found = files.len();
    let mut files_parsed = 0usize;
    let mut examples: Vec<StyleExample> = Vec::new();

    for file in &files {
        if let Ok(parsed) = transcript::parse_transcript_file(file) {
            files_parsed += 1;
            examples.extend(examples_from_transcript(&parsed, file));
        }
    }

    let examples_indexed = examples.len();
    HistoryIndex {
        index: Bm25Index::build(examples),
        history_dir: history_dir.to_path_buf(),
        files_found,
        files_parsed,
        examples_indexed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;
    use chrono::TimeZone;

    fn ts(hour: u32, minute: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 3, 10, hour, minute, 0)
            .single()
            .expect("valid timestamp")
    }

    fn example(
        prompt: &str,
        preceding: &str,
        timestamp: Option<DateTime<Utc>>,
        source: &str,
        turn_index: usize,
    ) -> StyleExample {
        StyleExample {
            prompt: prompt.to_owned(),
            preceding_assistant: preceding.to_owned(),
            timestamp,
            project: Some("demo".to_owned()),
            source: PathBuf::from(source),
            turn_index,
        }
    }

    #[test]
    fn tokenizer_normalizes_and_filters() {
        let tokens = tokenize("Run the CARGO test, please! src/main.rs is_a-file a I");
        assert_eq!(
            tokens,
            vec!["run", "cargo", "test", "src", "main", "rs", "file"]
        );
    }

    #[test]
    fn ranks_relevant_prompt_above_irrelevant_one() {
        let index = Bm25Index::build(vec![
            example(
                "Run cargo test and show me the failing assertion output",
                "I changed the parser and everything should pass now.",
                Some(ts(9, 0)),
                "/h/a.jsonl",
                0,
            ),
            example(
                "Change the landing page hero color to blue",
                "The marketing copy is ready for review.",
                Some(ts(9, 5)),
                "/h/b.jsonl",
                0,
            ),
            example(
                "Add a regression test for the empty-line parser bug",
                "The parser rejected empty lines.",
                Some(ts(9, 10)),
                "/h/c.jsonl",
                0,
            ),
        ]);

        let hits = index.search(
            "the parser test is failing, show the assertion",
            DEFAULT_TOP_K,
            &SearchFilter::before(ts(10, 0)),
        );
        assert!(!hits.is_empty());
        assert!(hits[0].example.prompt.contains("cargo test"));
        assert!(hits[0].score > 0.0);
        assert!(hits
            .iter()
            .all(|hit| !hit.example.prompt.contains("landing page")));
    }

    #[test]
    fn preceding_assistant_context_breaks_ties() {
        let prompt = "Show me the rollback plan";
        let index = Bm25Index::build(vec![
            example(
                prompt,
                "The database migration failed with a duplicate column error.",
                Some(ts(9, 0)),
                "/h/a.jsonl",
                1,
            ),
            example(
                prompt,
                "The landing page colors were updated and look good.",
                Some(ts(9, 5)),
                "/h/b.jsonl",
                1,
            ),
        ]);
        let hits = index.search(
            "the migration failed, show me the rollback plan",
            2,
            &SearchFilter::before(ts(10, 0)),
        );
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].example.source, PathBuf::from("/h/a.jsonl"));
        assert!(hits[0].score > hits[1].score);
    }

    #[test]
    fn respects_top_k_and_omits_zero_scores() {
        let index = Bm25Index::build(vec![
            example("Fix the parser test", "", Some(ts(9, 0)), "/h/a.jsonl", 0),
            example("Fix the parser error", "", Some(ts(9, 1)), "/h/b.jsonl", 0),
            example("Fix the parser bug", "", Some(ts(9, 2)), "/h/c.jsonl", 0),
            example("Paint the barn", "", Some(ts(9, 3)), "/h/d.jsonl", 0),
        ]);
        let filter = SearchFilter::before(ts(10, 0));
        let top_two = index.search("parser", 2, &filter);
        assert_eq!(top_two.len(), 2);
        let all = index.search("parser", 10, &filter);
        assert_eq!(all.len(), 3);
        assert!(all.iter().all(|hit| !hit.example.prompt.contains("barn")));
        assert!(index.search("parser", 0, &filter).is_empty());
        assert!(index.search("", 5, &filter).is_empty());
    }

    #[test]
    fn zero_future_leakage_by_timestamp() {
        let past = example(
            "Run cargo test and show the failing assertion",
            "",
            Some(ts(9, 0)),
            "/h/past.jsonl",
            0,
        );
        let current = example(
            "Run cargo test and show the failing assertion right now",
            "",
            Some(ts(10, 0)),
            "/h/current.jsonl",
            0,
        );
        let future = example(
            "Run cargo test and show the failing assertion immediately",
            "",
            Some(ts(11, 0)),
            "/h/future.jsonl",
            0,
        );
        let undated = example(
            "Run cargo test and show the failing assertion undated",
            "",
            None,
            "/h/undated.jsonl",
            0,
        );
        let index = Bm25Index::build(vec![past, current, future, undated]);

        let hits = index.search(
            "cargo test failing assertion",
            10,
            &SearchFilter::before(ts(10, 0)),
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].example.source, PathBuf::from("/h/past.jsonl"));
    }

    #[test]
    fn zero_future_leakage_by_current_source_and_turn_index() {
        let source = Path::new("/h/current.jsonl");
        let index = Bm25Index::build(vec![
            example(
                "cargo test failing assertion earlier turn",
                "",
                Some(ts(9, 0)),
                "/h/current.jsonl",
                0,
            ),
            example(
                "cargo test failing assertion current turn",
                "",
                Some(ts(9, 30)),
                "/h/current.jsonl",
                1,
            ),
            example(
                "cargo test failing assertion later turn",
                "",
                Some(ts(9, 45)),
                "/h/current.jsonl",
                2,
            ),
            example(
                "cargo test failing assertion other session",
                "",
                Some(ts(9, 50)),
                "/h/other.jsonl",
                0,
            ),
        ]);

        let filter = SearchFilter::for_current(Some(ts(10, 0)), source, Some(1));
        let hits = index.search("cargo test failing assertion", 10, &filter);
        let sources: Vec<(&Path, usize)> = hits
            .iter()
            .map(|hit| (hit.example.source.as_path(), hit.example.turn_index))
            .collect();
        assert!(sources.contains(&(source, 0)));
        assert!(sources.contains(&(Path::new("/h/other.jsonl"), 0)));
        assert!(!sources.contains(&(source, 1)));
        assert!(!sources.contains(&(source, 2)));

        // When the current position is unknown, exclude the whole session.
        let unknown = SearchFilter::for_current(Some(ts(10, 0)), source, None);
        let hits = index.search("cargo test failing assertion", 10, &unknown);
        assert!(hits
            .iter()
            .all(|hit| hit.example.source.as_path() != Path::new("/h/current.jsonl")));
    }

    #[test]
    fn timestamp_guard_still_applies_to_earlier_turns() {
        let source = Path::new("/h/current.jsonl");
        let index = Bm25Index::build(vec![example(
            "cargo test failing assertion",
            "",
            Some(ts(10, 30)),
            "/h/current.jsonl",
            0,
        )]);
        let filter = SearchFilter::for_current(Some(ts(10, 0)), source, Some(2));
        assert!(index.search("cargo test", 5, &filter).is_empty());
    }

    #[test]
    fn examples_pair_prompts_with_preceding_assistant_tail() {
        let transcript = crate::transcript::parse_transcript_str(
            &[
                r#"{"type":"user","message":{"role":"user","content":"first prompt"},"timestamp":"2026-03-10T09:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"first reply"},"timestamp":"2026-03-10T09:00:05Z"}"#,
                r#"{"type":"user","message":{"role":"user","content":"second prompt"},"timestamp":"2026-03-10T09:01:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"second reply"},"timestamp":"2026-03-10T09:01:05Z"}"#,
            ]
            .join("\n"),
        );
        let examples = examples_from_transcript(&transcript, Path::new("/h/x.jsonl"));
        assert_eq!(examples.len(), 2);
        assert_eq!(examples[0].prompt, "first prompt");
        assert!(examples[0].preceding_assistant.is_empty());
        assert_eq!(examples[0].turn_index, 0);
        assert_eq!(examples[1].prompt, "second prompt");
        assert_eq!(examples[1].preceding_assistant, "first reply");
        assert_eq!(examples[1].turn_index, 1);
        assert_eq!(examples[1].timestamp, Some(ts(9, 1)));
        assert_eq!(examples[1].project, None);
    }

    #[test]
    fn loads_history_index_from_directory_and_skips_subagents() {
        let dir = TempDir::new("history");
        dir.write(
            "proj-a/s1.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/alpha","message":{"role":"user","content":"run cargo test and show failures"},"timestamp":"2026-03-10T09:00:00Z"}"#,
                r#"{"type":"assistant","message":{"role":"assistant","content":"Tests pass."},"timestamp":"2026-03-10T09:00:05Z"}"#,
            ]
            .join("\n"),
        );
        dir.write(
            "proj-a/s2.jsonl",
            &[
                r#"{"type":"user","cwd":"/code/beta","message":{"role":"user","content":"deploy the landing page"},"timestamp":"2026-03-10T09:10:00Z"}"#,
            ]
            .join("\n"),
        );
        dir.write(
            "proj-a/subagents/agent-1.jsonl",
            &[
                r#"{"type":"user","message":{"role":"user","content":"run cargo test subagent secret"},"timestamp":"2026-03-10T09:20:00Z"}"#,
            ]
            .join("\n"),
        );
        dir.write("proj-a/not-jsonl.txt", "ignored");

        let loaded = load_history_index(dir.path());
        assert_eq!(loaded.files_found, 2);
        assert_eq!(loaded.files_parsed, 2);
        assert_eq!(loaded.examples_indexed, 2);
        assert_eq!(loaded.index.len(), 2);

        let hits = loaded
            .index
            .search("cargo test failing", 5, &SearchFilter::before(ts(10, 0)));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].example.project.as_deref(), Some("alpha"));
    }

    #[test]
    fn missing_history_dir_yields_empty_index() {
        let loaded = load_history_index(Path::new("/tmp/wwpd-missing-history-xyz"));
        assert!(loaded.index.is_empty());
        assert_eq!(loaded.files_found, 0);
        assert_eq!(loaded.examples_indexed, 0);
    }

    #[test]
    fn bm25_statistics_use_only_eligible_documents() {
        let past = vec![
            example(
                "Run cargo test and show the parser failure",
                "I changed the parser and tests pass now.",
                Some(ts(9, 0)),
                "/h/a.jsonl",
                0,
            ),
            example(
                "Add a regression test for the parser bug",
                "The parser rejected empty lines.",
                Some(ts(9, 5)),
                "/h/b.jsonl",
                0,
            ),
            example(
                "Change the landing page color",
                "Marketing copy is ready.",
                Some(ts(9, 10)),
                "/h/c.jsonl",
                0,
            ),
        ];
        let future = vec![
            example(
                "Run cargo test parser parser parser and more parser tests",
                "parser parser parser",
                Some(ts(11, 0)),
                "/h/future1.jsonl",
                0,
            ),
            example(
                "Run cargo test with parser coverage",
                "parser parser",
                Some(ts(11, 5)),
                "/h/future2.jsonl",
                0,
            ),
            example(
                "Another parser cargo test command",
                "",
                Some(ts(11, 10)),
                "/h/future3.jsonl",
                0,
            ),
        ];
        let filter = SearchFilter::before(ts(10, 0));
        let baseline = Bm25Index::build(past.clone()).search("cargo test parser", 5, &filter);

        let mut extended_docs = past.clone();
        extended_docs.extend(future.iter().cloned());
        let extended = Bm25Index::build(extended_docs).search("cargo test parser", 5, &filter);

        assert_eq!(baseline.len(), extended.len());
        assert_eq!(baseline.len(), 2);
        for (before, after) in baseline.iter().zip(extended.iter()) {
            assert_eq!(before.example.source, after.example.source);
            assert_eq!(before.example.turn_index, after.example.turn_index);
            assert!(
                (before.score - after.score).abs() < 1e-12,
                "score changed: {} vs {}",
                before.score,
                after.score
            );
        }

        // Mutating future documents' content must not move earlier scores.
        let mut mutated_future = future;
        mutated_future[0].prompt = "totally unrelated future content".to_owned();
        mutated_future[0].preceding_assistant = "nothing to see".to_owned();
        let mut mutated_docs = past;
        mutated_docs.extend(mutated_future);
        let mutated = Bm25Index::build(mutated_docs).search("cargo test parser", 5, &filter);
        for (before, after) in baseline.iter().zip(mutated.iter()) {
            assert_eq!(before.example.source, after.example.source);
            assert!((before.score - after.score).abs() < 1e-12);
        }
    }

    #[test]
    fn default_history_dir_honors_claude_config_dir_first() {
        assert_eq!(
            default_history_dir_with(
                Some(OsStr::new("/custom/claude")),
                Some(Path::new("/home/u"))
            ),
            Some(PathBuf::from("/custom/claude/projects"))
        );
        assert_eq!(
            default_history_dir_with(Some(OsStr::new("")), Some(Path::new("/home/u"))),
            Some(PathBuf::from("/home/u/.claude/projects"))
        );
        assert_eq!(
            default_history_dir_with(None, Some(Path::new("/home/u"))),
            Some(PathBuf::from("/home/u/.claude/projects"))
        );
        assert_eq!(default_history_dir_with(None, None), None);
    }
}
