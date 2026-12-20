//! Persona voice corpora: primary-source tweets (`@poteto`) and vibe-coding
//! session transcripts (`xQc`), indexed in-memory with pure-Rust BM25 and
//! retrieved on every prediction so the model grounds its next-prompt
//! suggestions in real quotes rather than generic paraphrases.
//!
//! Safety invariant: retrieved corpus excerpts are injected ONLY into the
//! model prompt (`build_user_prompt`), NEVER into `SuggestContext::safety_text`,
//! so words inside a historical tweet or stream transcript can never trigger a
//! false-positive `[HOLD]` on an unrelated safe coding turn.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::persona::Persona;
use crate::retrieval::tokenize;

/// Default number of primary-source corpus excerpts retrieved per turn.
pub const DEFAULT_CORPUS_TOP_K: usize = 6;
/// Maximum size in bytes accepted for a custom user-supplied corpus file.
const MAX_CUSTOM_CORPUS_BYTES: u64 = 16 * 1024 * 1024;
const K1: f64 = 1.5;
const B: f64 = 0.75;

const POTETO_CORPUS_RAW: &str = include_str!("../corpora/poteto_tweets.jsonl");
const XQC_CORPUS_RAW: &str = include_str!("../corpora/xqc_vibecoding.jsonl");

static POTETO_INDEX: LazyLock<CorpusIndex> = LazyLock::new(|| {
    CorpusIndex::from_jsonl(
        POTETO_CORPUS_RAW,
        "corpora/poteto_tweets.jsonl",
        "@poteto (X)",
    )
});

static XQC_INDEX: LazyLock<CorpusIndex> = LazyLock::new(|| {
    CorpusIndex::from_jsonl(
        XQC_CORPUS_RAW,
        "corpora/xqc_vibecoding.jsonl",
        "xQc vibe-coding transcript",
    )
});

/// One primary-source quote or transcript chunk inside a persona corpus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusEntry {
    pub id: String,
    pub source: String,
    pub text: String,
    #[serde(default)]
    pub weight: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// One scored corpus hit returned for a query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusHit {
    pub entry: CorpusEntry,
    pub score: f64,
}

/// Compact excerpt view surfaced in `wwpd suggest --json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusExcerptView {
    pub id: String,
    pub source: String,
    pub text: String,
    pub score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// Summary metadata surfaced in `SuggestOutput`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusInfo {
    pub source: String,
    pub entries_indexed: usize,
    pub entries_used: usize,
    pub excerpts: Vec<CorpusExcerptView>,
}

/// Full corpus retrieval result for one prediction call.
#[derive(Debug, Clone)]
pub struct CorpusOutcome {
    pub info: CorpusInfo,
    pub hits: Vec<CorpusHit>,
}

#[derive(Debug, Clone)]
struct IndexedEntry {
    entry: CorpusEntry,
    term_freqs: HashMap<String, f64>,
    length: f64,
}

/// Pure-Rust BM25 index over a persona's primary-source voice corpus.
#[derive(Debug, Clone)]
pub struct CorpusIndex {
    source_label: String,
    docs: Vec<IndexedEntry>,
    df: HashMap<String, usize>,
    avgdl: f64,
}

#[derive(Debug, Deserialize)]
struct RawCorpusLine {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    weight: Option<u64>,
    #[serde(default)]
    date: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    start_s: Option<u64>,
    #[serde(default)]
    url: Option<String>,
}

impl CorpusIndex {
    /// Parse a JSONL corpus string into a BM25 index. Malformed or empty lines
    /// are skipped cleanly.
    pub fn from_jsonl(raw: &str, source_label: &str, default_origin: &str) -> Self {
        let mut entries: Vec<CorpusEntry> = Vec::new();
        for (line_idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(parsed) = serde_json::from_str::<RawCorpusLine>(trimmed) else {
                continue;
            };
            let Some(text) = parsed.text.map(|s| s.trim().to_owned()) else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            let id = parsed
                .id
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("entry-{}", line_idx + 1));
            let source = if let Some(title) = parsed.title.filter(|s| !s.trim().is_empty()) {
                match parsed.start_s {
                    Some(secs) => format!("{title} ({}:{:02})", secs / 60, secs % 60),
                    None => title,
                }
            } else if let Some(date) = parsed.date.filter(|s| !s.trim().is_empty()) {
                format!("{default_origin} · {date}")
            } else {
                default_origin.to_owned()
            };
            let weight = parsed.weight.or(parsed.likes).unwrap_or(0);
            entries.push(CorpusEntry {
                id,
                source,
                text,
                weight,
                url: parsed.url,
            });
        }
        Self::build(source_label, entries)
    }

    /// Parse a plain-text or Markdown corpus (split on blank lines or lines).
    pub fn from_plain_text(raw: &str, source_label: &str) -> Self {
        let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
        let blocks: Vec<&str> = if normalized.contains("\n\n") {
            normalized.split("\n\n").collect()
        } else {
            normalized.lines().collect()
        };
        let mut entries = Vec::new();
        for (idx, block) in blocks.into_iter().enumerate() {
            let text = block.split_whitespace().collect::<Vec<_>>().join(" ");
            if text.chars().count() < 8 {
                continue;
            }
            entries.push(CorpusEntry {
                id: format!("chunk-{}", idx + 1),
                source: source_label.to_owned(),
                text,
                weight: 0,
                url: None,
            });
        }
        Self::build(source_label, entries)
    }

    /// Load a custom persona corpus from disk (`.jsonl` or plain text/Markdown).
    pub fn from_file(path: &Path) -> Option<Self> {
        let meta = fs::metadata(path).ok()?;
        if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_CUSTOM_CORPUS_BYTES {
            return None;
        }
        let raw = fs::read_to_string(path).ok()?;
        let label = path.display().to_string();
        if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
        {
            Some(Self::from_jsonl(&raw, &label, &label))
        } else {
            Some(Self::from_plain_text(&raw, &label))
        }
    }

    /// Build a BM25 index from entries.
    pub fn build(source_label: &str, entries: Vec<CorpusEntry>) -> Self {
        let mut docs = Vec::with_capacity(entries.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_length = 0.0;

        for entry in entries {
            let mut term_freqs: HashMap<String, f64> = HashMap::new();
            for token in tokenize(&entry.text) {
                *term_freqs.entry(token).or_insert(0.0) += 1.0;
            }
            for term in term_freqs.keys() {
                *df.entry(term.clone()).or_insert(0) += 1;
            }
            let length: f64 = term_freqs.values().sum();
            total_length += length;
            docs.push(IndexedEntry {
                entry,
                term_freqs,
                length,
            });
        }

        let avgdl = if docs.is_empty() {
            0.0
        } else {
            total_length / (docs.len() as f64)
        };

        Self {
            source_label: source_label.to_owned(),
            docs,
            df,
            avgdl,
        }
    }

    /// Number of entries in this corpus.
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// Whether the corpus is empty.
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Source label for telemetry/JSON output.
    pub fn source_label(&self) -> &str {
        &self.source_label
    }

    /// Search for up to `top_k` primary-source voice excerpts matching `query`.
    ///
    /// First ranks entries with BM25 over `query`. If fewer than `top_k`
    /// entries have lexical overlap with the current coding context, backfills
    /// the remaining slots with representative high-signal anchor entries so
    /// the model always receives authentic voice grounding.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<CorpusHit> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }

        let query_terms: HashSet<String> = tokenize(query).into_iter().collect();
        let n = self.docs.len() as f64;

        let mut scored: Vec<CorpusHit> = Vec::new();
        if !query_terms.is_empty() {
            for doc in &self.docs {
                let mut score = 0.0;
                for term in &query_terms {
                    let Some(&tf) = doc.term_freqs.get(term) else {
                        continue;
                    };
                    let df = *self.df.get(term).unwrap_or(&0) as f64;
                    if df <= 0.0 {
                        continue;
                    }
                    let idf = (((n - df + 0.5) / (df + 0.5)) + 1.0).ln();
                    let length_norm = if self.avgdl > 0.0 {
                        1.0 - B + B * doc.length / self.avgdl
                    } else {
                        1.0
                    };
                    let denom = tf + K1 * length_norm;
                    if denom > 0.0 {
                        score += idf * (tf * (K1 + 1.0)) / denom;
                    }
                }
                if score > 0.0 {
                    scored.push(CorpusHit {
                        entry: doc.entry.clone(),
                        score,
                    });
                }
            }
        }

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.entry.weight.cmp(&a.entry.weight))
                .then_with(|| a.entry.id.cmp(&b.entry.id))
        });
        scored.truncate(top_k);

        if scored.len() < top_k {
            let mut seen_ids: HashSet<String> =
                scored.iter().map(|hit| hit.entry.id.clone()).collect();
            // Backfill deterministically with high-signal anchor entries spread
            // across the corpus when weights are equal (e.g. transcript chunks).
            let mut anchors: Vec<&CorpusEntry> = self
                .docs
                .iter()
                .map(|doc| &doc.entry)
                .filter(|entry| entry.text.split_whitespace().count() >= 8)
                .collect();
            let has_weights = anchors.iter().any(|entry| entry.weight > 0);
            if has_weights {
                anchors.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.id.cmp(&b.id)));
                for entry in anchors {
                    if scored.len() >= top_k {
                        break;
                    }
                    if seen_ids.insert(entry.id.clone()) {
                        scored.push(CorpusHit {
                            entry: entry.clone(),
                            score: 0.0,
                        });
                    }
                }
            } else if !anchors.is_empty() {
                let needed = top_k - scored.len();
                let step = (anchors.len() / needed.max(1)).max(1);
                let mut cursor = 0;
                while scored.len() < top_k && cursor < anchors.len() {
                    let entry = anchors[cursor];
                    if seen_ids.insert(entry.id.clone()) {
                        scored.push(CorpusHit {
                            entry: entry.clone(),
                            score: 0.0,
                        });
                    }
                    cursor += step;
                }
            }
        }

        scored
    }
}

/// Retrieve grounded voice-corpus excerpts for `persona` and `query`.
///
/// Built-in `poteto` and `xqc` use the compiled-in corpora under `corpora/`;
/// custom TOML personas can point `corpus_path` at any local `.jsonl` or text
/// file. Personas without a corpus return `None`.
pub fn retrieve_for_persona(persona: &Persona, query: &str, top_k: usize) -> Option<CorpusOutcome> {
    if let Some(path) = persona.corpus_path.as_deref() {
        let index = CorpusIndex::from_file(path)?;
        return outcome_from_index(&index, query, top_k);
    }

    if persona.builtin {
        let index = match persona.name.to_ascii_lowercase().as_str() {
            "poteto" => &*POTETO_INDEX,
            "xqc" => &*XQC_INDEX,
            _ => return None,
        };
        return outcome_from_index(index, query, top_k);
    }

    None
}

fn outcome_from_index(index: &CorpusIndex, query: &str, top_k: usize) -> Option<CorpusOutcome> {
    if index.is_empty() {
        return None;
    }
    let hits = index.search(query, top_k);
    let excerpts = hits
        .iter()
        .map(|hit| CorpusExcerptView {
            id: hit.entry.id.clone(),
            source: hit.entry.source.clone(),
            text: hit.entry.text.clone(),
            score: (hit.score * 1000.0).round() / 1000.0,
            url: hit.entry.url.clone(),
        })
        .collect();
    Some(CorpusOutcome {
        info: CorpusInfo {
            source: index.source_label().to_owned(),
            entries_indexed: index.len(),
            entries_used: hits.len(),
            excerpts,
        },
        hits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persona::find_builtin;

    #[test]
    fn poteto_builtin_corpus_is_indexed_and_retrieves_relevant_tweets() {
        let persona = find_builtin("poteto").expect("poteto builtin");
        let outcome = retrieve_for_persona(
            &persona,
            "refactor codebase faster tests prompt agent",
            DEFAULT_CORPUS_TOP_K,
        )
        .expect("poteto corpus should load");
        assert!(
            outcome.info.entries_indexed >= 200,
            "expected rich poteto tweet corpus, got {}",
            outcome.info.entries_indexed
        );
        assert_eq!(outcome.hits.len(), DEFAULT_CORPUS_TOP_K);
        assert!(outcome.hits[0].score > 0.0);
    }

    #[test]
    fn xqc_builtin_corpus_is_indexed_and_retrieves_vibecoding_transcripts() {
        let persona = find_builtin("xqc").expect("xqc builtin");
        let outcome = retrieve_for_persona(
            &persona,
            "vibe coding game bug test run build ai",
            DEFAULT_CORPUS_TOP_K,
        )
        .expect("xqc corpus should load");
        assert!(
            outcome.info.entries_indexed >= 50,
            "expected rich xqc vibecoding corpus, got {}",
            outcome.info.entries_indexed
        );
        assert_eq!(outcome.hits.len(), DEFAULT_CORPUS_TOP_K);
        assert!(outcome.hits[0].score > 0.0);
    }

    #[test]
    fn empty_lexical_overlap_still_backfills_anchor_excerpts() {
        let persona = find_builtin("poteto").expect("poteto builtin");
        let outcome = retrieve_for_persona(&persona, "zzzzqxvbnm_nonexistent_symbol_999", 4)
            .expect("poteto corpus");
        assert_eq!(outcome.hits.len(), 4);
    }

    #[test]
    fn plain_text_custom_corpus_parses_and_searches() {
        let index = CorpusIndex::from_plain_text(
            "Always run cargo test before claiming anything works.\n\nKeep diffs small and reject silent unwrap fallbacks.",
            "custom.txt",
        );
        assert_eq!(index.len(), 2);
        let hits = index.search("unwrap fallback diff", 1);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].entry.text.contains("unwrap"));
    }
}
