//! Multi-entity query decomposition, weighted hybrid retrieval config, lexical-gated temporal
//! candidate ranking, and compact query-centered context packing for archive-backed retrieval.

use std::collections::{BTreeMap, BTreeSet};

use compressllm_core::kernel::extract_salient_proper_nouns;
use compressllm_core::{AtomId, BlobId, SourceSpan, TokenEstimator};

use crate::sqlite::{build_query_excerpt, is_english_stopword};
use crate::temporal::{CalendarDate, TemporalWindow, score_date_in_window};
use crate::traits::QueryMatch;

/// Tuning weights for v0.4.1 BM25-primary weighted RRF retrieval fusion.
///
/// Defaults prevent PPR seed-exclusion inversion (by only activating PPR as a sparse fallback when
/// primary BM25 returns fewer than 5 hits), normalize entity sub-query weight across all active
/// sub-queries so multi-entity expansion never outweighs primary BM25, and keep `vector_weight = 0.0`
/// for unlearned hash embeddings (hosts with real neural embeddings may raise it to `0.40..=0.80`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedRetrievalConfig {
    pub rrf_k: f64,
    pub bm25_weight: f64,
    pub entity_subquery_total_weight: f64,
    pub temporal_exact_weight: f64,
    pub temporal_range_weight: f64,
    pub ppr_fallback_weight: f64,
    pub vector_weight: f64,
}

impl Default for WeightedRetrievalConfig {
    fn default() -> Self {
        Self {
            rrf_k: 15.0,
            bm25_weight: 1.0,
            entity_subquery_total_weight: 0.50,
            temporal_exact_weight: 0.40,
            temporal_range_weight: 0.25,
            ppr_fallback_weight: 0.25,
            vector_weight: 0.0,
        }
    }
}

/// One retrieved turn supplied to [`pack_retrieved_turns`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetrievedTurn {
    pub turn_seq: u64,
    pub session_idx: usize,
    pub session_date: String,
    pub role: String,
    pub content: String,
}

/// Per-turn and total token limits for [`pack_retrieved_turns`].
///
/// Compact query-centered turn capping (`180` anchor / `120` same-session partner) prevents
/// verbose assistant essays at ranks `0..3` from starving relevant turns at ranks `4..15`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactPackConfig {
    pub budget_tokens: u64,
    pub anchor_max_tokens: u64,
    pub partner_max_tokens: u64,
}

impl Default for CompactPackConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 2_048,
            anchor_max_tokens: 180,
            partner_max_tokens: 120,
        }
    }
}

/// Chronologically ordered, strictly budgeted context produced by [`pack_retrieved_turns`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedContext {
    pub text: String,
    pub tokens: u64,
    pub selected_turn_seqs: Vec<u64>,
}

fn is_calendar_or_generic_cap(lower: &str) -> bool {
    matches!(
        lower,
        "monday"
            | "tuesday"
            | "wednesday"
            | "thursday"
            | "friday"
            | "saturday"
            | "sunday"
            | "january"
            | "february"
            | "march"
            | "april"
            | "may"
            | "june"
            | "july"
            | "august"
            | "september"
            | "october"
            | "november"
            | "december"
            | "how"
            | "what"
            | "when"
            | "where"
            | "who"
            | "which"
            | "why"
            | "did"
            | "does"
            | "can"
            | "could"
            | "would"
            | "should"
            | "compare"
            | "between"
            | "among"
            | "current"
            | "today"
            | "yesterday"
            | "tonight"
    )
}

/// Decomposes a multi-entity question into focused per-entity sub-queries.
///
/// Returns an empty `Vec` when fewer than 2 distinct non-calendar entities are detected so
/// single-entity queries incur zero extra FTS5 queries. When 2–4 distinct entities appear
/// (for example `"Who graduated first, second and third among Emma, Rachel and Alex?"`), returns
/// one sub-query per entity paired with up to 4 shared non-stopword predicate tokens.
pub fn extract_entity_subqueries(question: &str) -> Vec<String> {
    let mut entities = Vec::new();
    let mut seen_ent = BTreeSet::new();
    let mut ent_words = BTreeSet::new();

    for noun in extract_salient_proper_nouns(question) {
        let lower = noun.to_ascii_lowercase();
        if lower.len() < 2 || is_calendar_or_generic_cap(&lower) {
            continue;
        }
        if seen_ent.insert(lower.clone()) {
            for part in lower.split(|c: char| !c.is_alphanumeric()) {
                if !part.is_empty() {
                    ent_words.insert(part.to_owned());
                }
            }
            entities.push(noun);
            if entities.len() >= 4 {
                break;
            }
        }
    }

    if entities.len() < 2 {
        return Vec::new();
    }

    let mut predicates = Vec::new();
    let mut seen_pred = BTreeSet::new();
    for raw in question.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let lower = raw.to_ascii_lowercase();
        if lower.len() < 2
            || is_english_stopword(&lower)
            || is_calendar_or_generic_cap(&lower)
            || ent_words.contains(&lower)
            || matches!(
                lower.as_str(),
                "mentioned" | "earlier" | "previous" | "conversation" | "remember"
            )
        {
            continue;
        }
        if seen_pred.insert(lower) {
            predicates.push(raw.to_owned());
            if predicates.len() >= 4 {
                break;
            }
        }
    }

    let pred_tail = predicates.join(" ");
    entities
        .into_iter()
        .map(|ent| {
            if pred_tail.is_empty() {
                ent
            } else {
                format!("{ent} {pred_tail}")
            }
        })
        .collect()
}

fn query_content_terms(query_text: Option<&str>) -> Vec<String> {
    let Some(q) = query_text else {
        return Vec::new();
    };
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for raw in q.split(|c: char| !c.is_alphanumeric()) {
        let lower = raw.to_ascii_lowercase();
        if lower.len() < 3
            || is_english_stopword(&lower)
            || is_calendar_or_generic_cap(&lower)
            || matches!(
                lower.as_str(),
                "mentioned"
                    | "something"
                    | "ago"
                    | "weeks"
                    | "week"
                    | "days"
                    | "day"
                    | "months"
                    | "month"
                    | "couple"
                    | "few"
                    | "last"
                    | "past"
                    | "did"
            )
        {
            continue;
        }
        if seen.insert(lower.clone()) {
            out.push(lower);
        }
    }
    out
}

/// Ranks candidate turns `(turn_seq, blob_id, atom_id, date, text)` whose date falls inside
/// `window`, combining Gregorian date proximity with a lightweight lexical tie-breaker.
///
/// When `query_text` contains content terms, candidates must share at least one lexical cue
/// (`lex_bonus > 0`) so crowded same-day distractor sessions cannot flood top ranks; if no
/// in-window turn matches lexically, returns an empty `Vec` and leaves primary BM25 untouched.
/// Passing `query_text = None` returns pure date-ranked matches.
pub fn rank_temporal_candidates(
    candidates: &[(u64, BlobId, AtomId, CalendarDate, String)],
    window: &TemporalWindow,
    query_text: Option<&str>,
    max_samples: usize,
) -> Vec<QueryMatch> {
    if candidates.is_empty() || max_samples == 0 {
        return Vec::new();
    }
    let terms = query_content_terms(query_text);
    let mut scored: Vec<(u32, u64, QueryMatch)> = Vec::new();

    for (turn_seq, blob_id, atom_id, date, text) in candidates {
        let date_score = score_date_in_window(*date, window);
        if date_score == 0 {
            continue;
        }
        let lex_bonus = if terms.is_empty() {
            0u32
        } else {
            let lower = text.to_ascii_lowercase();
            let hits = terms.iter().filter(|t| lower.contains(t.as_str())).count();
            if hits == 0 {
                continue;
            }
            ((hits.min(4) * 750) as u32).min(3_000)
        };
        let combined = date_score.saturating_add(lex_bonus).min(10_000);
        let byte_end = text.len().max(1) as u64;
        let Ok(span) = SourceSpan::new(*blob_id, 0..byte_end, 1..2, Some(*atom_id)) else {
            continue;
        };
        scored.push((
            combined,
            *turn_seq,
            QueryMatch {
                blob_id: *blob_id,
                atom_id: *atom_id,
                turn_seq: *turn_seq,
                span,
                excerpt: build_query_excerpt(text, query_text, 400),
                score_bps: combined.max(1),
            },
        ));
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    scored
        .into_iter()
        .take(max_samples)
        .map(|(_, _, m)| m)
        .collect()
}

/// Ranks candidate turns `(turn_seq, blob_id, atom_id, date, text, cos_sim)` whose date falls
/// inside `window` and whose neural cosine similarity is positive.
///
/// Combines normalized Gregorian date proximity (`0.35`) with semantic cosine similarity (`0.65`)
/// so paraphrase matches jump to the top even when dozens of distractor sessions share the same
/// calendar day with zero lexical overlap.
pub fn rank_temporal_semantic_candidates(
    candidates: &[(u64, BlobId, AtomId, CalendarDate, String, f32)],
    window: &TemporalWindow,
    query_text: Option<&str>,
    max_samples: usize,
) -> Vec<QueryMatch> {
    if candidates.is_empty() || max_samples == 0 {
        return Vec::new();
    }
    let mut scored: Vec<(u32, u64, QueryMatch)> = Vec::new();

    for (turn_seq, blob_id, atom_id, date, text, cos_sim) in candidates {
        let date_score = score_date_in_window(*date, window);
        if date_score == 0 || !cos_sim.is_finite() || *cos_sim <= 0.0 {
            continue;
        }
        let date_norm = f64::from(date_score) / 10_000.0;
        let sim_norm = f64::from(cos_sim.clamp(0.0, 1.0));
        let combined = ((0.35 * date_norm + 0.65 * sim_norm) * 10_000.0).round() as u32;
        let combined = combined.clamp(1, 10_000);
        let byte_end = text.len().max(1) as u64;
        let Ok(span) = SourceSpan::new(*blob_id, 0..byte_end, 1..2, Some(*atom_id)) else {
            continue;
        };
        scored.push((
            combined,
            *turn_seq,
            QueryMatch {
                blob_id: *blob_id,
                atom_id: *atom_id,
                turn_seq: *turn_seq,
                span,
                excerpt: build_query_excerpt(text, query_text, 400),
                score_bps: combined,
            },
        ));
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    scored
        .into_iter()
        .take(max_samples)
        .map(|(_, _, m)| m)
        .collect()
}

fn same_session_partner(seq: u64, turns: &BTreeMap<u64, RetrievedTurn>) -> Option<u64> {
    let t = turns.get(&seq)?;
    let cand = if t.role == "assistant" {
        seq.checked_sub(1)?
    } else {
        seq.checked_add(1)?
    };
    let ct = turns.get(&cand)?;
    (ct.session_idx == t.session_idx).then_some(cand)
}

fn clip_turn_to_tokens(
    text: &str,
    query: &str,
    max_tokens: u64,
    estimator: &dyn TokenEstimator,
) -> String {
    let trimmed = text.trim();
    if max_tokens == 0 || trimmed.is_empty() {
        return String::new();
    }
    if estimator.estimate(trimmed).estimated <= max_tokens {
        return trimmed.to_owned();
    }
    let approx_chars = usize::try_from(max_tokens.saturating_mul(4)).unwrap_or(2_048);
    let mut snippet = build_query_excerpt(trimmed, Some(query), approx_chars.max(64));
    while estimator.estimate(&snippet).estimated > max_tokens && snippet.chars().count() > 24 {
        let keep = (snippet.chars().count() * 4) / 5;
        snippet = snippet.chars().take(keep.max(16)).collect();
    }
    snippet
}

fn render_selected(selected: &BTreeMap<u64, (usize, String, String, String)>) -> String {
    let mut ordered: Vec<_> = selected.iter().collect();
    ordered.sort_by_key(|&(&seq, (s_idx, _, _, _))| (*s_idx, seq));
    ordered
        .into_iter()
        .map(|(&seq, (_s_idx, s_date, role, text))| {
            let date_label = if s_date.is_empty() {
                "unknown date"
            } else {
                s_date.as_str()
            };
            format!("[Session {date_label} | Turn {seq}] {role}: {text}")
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Packs ranked retrieved turns (paired with their immediate same-session Q&A partner) into a
/// chronologically ordered context strictly bounded by `cfg.budget_tokens`.
pub fn pack_retrieved_turns(
    ranked_seqs: &[u64],
    turns: &BTreeMap<u64, RetrievedTurn>,
    query: &str,
    cfg: &CompactPackConfig,
    estimator: &dyn TokenEstimator,
) -> PackedContext {
    let mut selected: BTreeMap<u64, (usize, String, String, String)> = BTreeMap::new();

    for &seq in ranked_seqs {
        let Some(turn) = turns.get(&seq) else {
            continue;
        };
        if selected.contains_key(&seq) {
            continue;
        }
        let anchor_text =
            clip_turn_to_tokens(&turn.content, query, cfg.anchor_max_tokens, estimator);
        let mut trial = selected.clone();
        trial.insert(
            seq,
            (
                turn.session_idx,
                turn.session_date.clone(),
                turn.role.clone(),
                anchor_text.clone(),
            ),
        );
        if let Some(p_seq) = same_session_partner(seq, turns)
            && !trial.contains_key(&p_seq)
            && let Some(pt) = turns.get(&p_seq)
        {
            let partner_text =
                clip_turn_to_tokens(&pt.content, query, cfg.partner_max_tokens, estimator);
            trial.insert(
                p_seq,
                (
                    pt.session_idx,
                    pt.session_date.clone(),
                    pt.role.clone(),
                    partner_text,
                ),
            );
        }

        let trial_rendered = render_selected(&trial);
        if estimator.estimate(&trial_rendered).estimated <= cfg.budget_tokens {
            selected = trial;
            continue;
        }

        // Fall back to anchor alone if anchor+partner overflowed the remaining budget.
        let mut trial_single = selected.clone();
        trial_single.insert(
            seq,
            (
                turn.session_idx,
                turn.session_date.clone(),
                turn.role.clone(),
                anchor_text,
            ),
        );
        let single_rendered = render_selected(&trial_single);
        if estimator.estimate(&single_rendered).estimated <= cfg.budget_tokens {
            selected = trial_single;
            continue;
        }

        if selected.is_empty() && cfg.budget_tokens > 32 {
            let emergency =
                clip_turn_to_tokens(&turn.content, query, cfg.budget_tokens - 24, estimator);
            selected.insert(
                seq,
                (
                    turn.session_idx,
                    turn.session_date.clone(),
                    turn.role.clone(),
                    emergency,
                ),
            );
            break;
        }
        let cur_toks = estimator.estimate(&render_selected(&selected)).estimated;
        if cfg.budget_tokens.saturating_sub(cur_toks) < 32 {
            break;
        }
    }

    let text = render_selected(&selected);
    let tokens = estimator.estimate(&text).estimated;
    let selected_turn_seqs = selected.into_keys().collect();
    PackedContext {
        text,
        tokens,
        selected_turn_seqs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compressllm_core::token::DefaultHeuristicEstimator;

    #[test]
    fn entity_subqueries_decompose_multi_entity_only_and_ignore_calendar_words() {
        let multi = extract_entity_subqueries(
            "Who graduated first, second and third among Emma, Rachel and Alex?",
        );
        assert_eq!(multi.len(), 3, "{multi:?}");
        assert!(multi[0].contains("Emma") && multi[0].contains("graduated"));
        assert!(multi[1].contains("Rachel") && multi[1].contains("graduated"));
        assert!(multi[2].contains("Alex") && multi[2].contains("graduated"));

        assert!(extract_entity_subqueries("What did I buy on Monday?").is_empty());
        assert!(extract_entity_subqueries("Where did Emma move in March?").is_empty());
        assert!(extract_entity_subqueries("How much did I spend on coffee?").is_empty());
    }

    #[test]
    fn temporal_ranker_gates_on_lexical_cue_when_query_present_and_allows_pure_date_when_none() {
        let target = CalendarDate::from_ymd(2022, 4, 10).unwrap();
        let window = TemporalWindow {
            start: target.add_days(-2),
            end: target.add_days(1),
            target,
            exact_anchor: true,
        };
        let cands = vec![
            (
                1,
                BlobId([1; 32]),
                AtomId(1),
                CalendarDate::from_ymd(2022, 4, 1).unwrap(), // outside
                "I baked a chocolate cake for my friend.".to_owned(),
            ),
            (
                2,
                BlobId([2; 32]),
                AtomId(2),
                CalendarDate::from_ymd(2022, 4, 9).unwrap(), // adjacent + lexical
                "I talked with my friend about movies.".to_owned(),
            ),
            (
                3,
                BlobId([3; 32]),
                AtomId(3),
                target, // exact day, zero lexical overlap
                "Unrelated chat on target day.".to_owned(),
            ),
            (
                4,
                BlobId([4; 32]),
                AtomId(4),
                target, // exact day + lexical cue
                "I baked a chocolate cake for my friend today.".to_owned(),
            ),
        ];
        // With query text: unrelated zero-overlap turn 3 is filtered out; exact day beats adjacent.
        let ranked = rank_temporal_candidates(
            &cands,
            &window,
            Some("I mentioned cooking something for my friend a couple of days ago"),
            10,
        );
        let seqs: Vec<u64> = ranked.iter().map(|m| m.turn_seq).collect();
        assert_eq!(seqs, vec![4, 2]);

        // Without query text: pure date proximity returns all in-window turns.
        let pure_date = rank_temporal_candidates(&cands, &window, None, 10);
        let date_seqs: Vec<u64> = pure_date.iter().map(|m| m.turn_seq).collect();
        assert_eq!(date_seqs, vec![4, 3, 2]);
    }

    #[test]
    fn compact_packer_respects_budget_orders_chronologically_and_avoids_essay_starvation() {
        let est = DefaultHeuristicEstimator;
        let essay = "background filler ".repeat(180);
        let mut turns = BTreeMap::new();
        for (seq, s_idx, date, content) in [
            (
                20u64,
                2usize,
                "2023/05/03",
                format!("Rank 0 long essay: {essay}"),
            ),
            (
                5u64,
                0usize,
                "2023/05/01",
                format!("Earlier answer: {essay} needle-alpha"),
            ),
            (
                10u64,
                1usize,
                "2023/05/02",
                format!("Mid answer: {essay} needle-beta"),
            ),
        ] {
            turns.insert(
                seq,
                RetrievedTurn {
                    turn_seq: seq,
                    session_idx: s_idx,
                    session_date: date.to_owned(),
                    role: "assistant".to_owned(),
                    content,
                },
            );
        }

        let compact = pack_retrieved_turns(
            &[20, 10, 5],
            &turns,
            "needle-alpha needle-beta",
            &CompactPackConfig {
                budget_tokens: 450,
                anchor_max_tokens: 120,
                partner_max_tokens: 80,
            },
            &est,
        );
        assert!(compact.tokens <= 450, "overflow: {}", compact.tokens);
        // Must fit ALL three turns despite each raw essay exceeding 450 tokens, in chronological order!
        assert_eq!(compact.selected_turn_seqs, vec![5, 10, 20]);
        let pos5 = compact.text.find("Turn 5").unwrap();
        let pos10 = compact.text.find("Turn 10").unwrap();
        let pos20 = compact.text.find("Turn 20").unwrap();
        assert!(pos5 < pos10 && pos10 < pos20);

        let bloated = pack_retrieved_turns(
            &[20, 10, 5],
            &turns,
            "needle-alpha needle-beta",
            &CompactPackConfig {
                budget_tokens: 450,
                anchor_max_tokens: 450,
                partner_max_tokens: 450,
            },
            &est,
        );
        assert!(bloated.selected_turn_seqs.len() < compact.selected_turn_seqs.len());
    }

    #[test]
    fn temporal_semantic_ranker_picks_paraphrase_out_of_same_day_crowd() {
        let target = CalendarDate::from_ymd(2022, 4, 10).unwrap();
        let window = TemporalWindow {
            start: target.add_days(-2),
            end: target.add_days(1),
            target,
            exact_anchor: true,
        };
        let cands = vec![
            (
                1,
                BlobId([1; 32]),
                AtomId(1),
                CalendarDate::from_ymd(2022, 4, 1).unwrap(), // outside window despite high sim
                "I baked a chocolate cake.".to_owned(),
                0.95,
            ),
            (
                2,
                BlobId([2; 32]),
                AtomId(2),
                target,
                "Debugging a Python asyncio deadlock.".to_owned(),
                0.12,
            ),
            (
                3,
                BlobId([3; 32]),
                AtomId(3),
                target, // zero lexical overlap, high semantic similarity
                "Trying croissants and banana bread for the dinner party.".to_owned(),
                0.78,
            ),
            (
                4,
                BlobId([4; 32]),
                AtomId(4),
                target, // non-positive similarity dropped
                "Unrelated note.".to_owned(),
                -0.05,
            ),
        ];
        let ranked = rank_temporal_semantic_candidates(
            &cands,
            &window,
            Some("cooking something for my friend a couple of days ago"),
            10,
        );
        let seqs: Vec<u64> = ranked.iter().map(|m| m.turn_seq).collect();
        assert_eq!(seqs, vec![3, 2]);
    }
}
