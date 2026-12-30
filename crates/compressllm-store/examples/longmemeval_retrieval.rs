//! Zero-LLM offline LongMemEval-S retrieval benchmark exercising the v0.4 `SqliteStore` stack:
//! - 4-reader WAL pool (`DurabilityMode::Normal`)
//! - Graded FTS5 BM25 (AND -> OR fallback)
//! - Bounded 2-hop thin-tree PPR entity graph (`ppr_related_turns`)
//! - Pure-Rust multi-probe LSH `BranchVectorIndex` (`vector_query`) with 128-dim deterministic
//!   feature-hash embeddings (word unigrams + bigrams + char 4-grams; no external model)
//! - Reciprocal Rank Fusion (`fuse_rrf_lists`)
//! - `EvidenceRanker::LONGMEMEVAL` re-ranking (candidate set vs full-scan parity reference)
//!
//! Uses the exact held-out split from `compressllm-core/examples/fit_ranker.rs`:
//! 107 held-out questions (`52,964` turns) from `datasets/longmemeval_s_cleaned.json`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use compressllm_core::kernel::extract_salient_proper_nouns;
use compressllm_core::ranking::{EvidenceQuery, EvidenceRanker};
use compressllm_core::segment::LogicalAtom;
use compressllm_core::{AtomId, BlobId, BranchId, SourceSpan, TenantKey};
use compressllm_store::sqlite::fuse_rrf_lists;
use compressllm_store::{
    CalendarDate, CtxQueryRequest, DurabilityMode, FtsIndex, QueryMatch, QueryMode, SqliteStore,
    WeightedRetrievalConfig, extract_entity_subqueries, fuse_weighted_rrf_lists_with_k,
    parse_temporal_window, rank_temporal_candidates, rank_temporal_semantic_candidates,
};
use serde::{Deserialize, Serialize};

const EMBED_DIMS: usize = 128;
const CANDIDATE_LIMIT: usize = 20;

#[derive(Deserialize)]
struct Case {
    question_id: String,
    question_type: String,
    question: String,
    question_date: String,
    answer: serde_json::Value,
    haystack_dates: Vec<String>,
    haystack_sessions: Vec<Vec<Turn>>,
}

#[derive(Deserialize)]
struct Turn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: bool,
}

#[derive(Clone, Debug, Serialize)]
struct ExportedTurn {
    session_idx: usize,
    session_date: String,
    role: String,
    content: String,
    has_answer: bool,
}

#[derive(Clone, Debug, Serialize)]
struct RankedTurnExport {
    turn_seq: u64,
    excerpt: String,
}

#[derive(Clone, Debug, Serialize)]
struct ExportedCase {
    question_id: String,
    question_type: String,
    question: String,
    question_date: String,
    answer: String,
    total_turns: usize,
    total_haystack_chars: usize,
    bm25_ms: f64,
    bm25_hit5: bool,
    bm25_rank_turns: Vec<RankedTurnExport>,
    ranker_ms: f64,
    ranker_hit5: bool,
    ranker_rank_turns: Vec<u64>,
    v041_ms: f64,
    v041_hit5: bool,
    v041_rank_turns: Vec<RankedTurnExport>,
    v042_ms: f64,
    v042_hit5: bool,
    v042_rank_turns: Vec<RankedTurnExport>,
    oracle_turns: Vec<u64>,
    tail_turns: Vec<u64>,
    hydrated_turn_atoms: usize,
    turns: BTreeMap<u64, ExportedTurn>,
}

struct NeuralEmbeddings {
    dims: usize,
    queries: Vec<Vec<f32>>,
    docs: Vec<Vec<Vec<f32>>>,
}

fn read_u32_le(bytes: &[u8], off: &mut usize) -> Result<u32, Box<dyn std::error::Error>> {
    let end = off.checked_add(4).ok_or("CLME truncated")?;
    let slice = bytes.get(*off..end).ok_or("CLME EOF")?;
    *off = end;
    Ok(u32::from_le_bytes(slice.try_into()?))
}

fn read_vec_f32(
    bytes: &[u8],
    off: &mut usize,
    dims: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let byte_len = dims.checked_mul(4).ok_or("CLME size overflow")?;
    let end = off.checked_add(byte_len).ok_or("CLME truncated")?;
    let slice = bytes.get(*off..end).ok_or("CLME EOF")?;
    *off = end;
    let mut out = Vec::with_capacity(dims);
    for chunk in slice.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn load_embeddings_bin(path: &str) -> Result<NeuralEmbeddings, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    if bytes.get(0..4) != Some(b"CLME") {
        return Err("invalid CLME header".into());
    }
    let mut off = 4usize;
    let dims = read_u32_le(&bytes, &mut off)? as usize;
    let num_cases = read_u32_le(&bytes, &mut off)? as usize;
    let _total_turns = read_u32_le(&bytes, &mut off)? as usize;
    let mut queries = Vec::with_capacity(num_cases);
    for _ in 0..num_cases {
        queries.push(read_vec_f32(&bytes, &mut off, dims)?);
    }
    let mut docs = Vec::with_capacity(num_cases);
    for _ in 0..num_cases {
        let count = read_u32_le(&bytes, &mut off)? as usize;
        let mut case_docs = Vec::with_capacity(count);
        for _ in 0..count {
            case_docs.push(read_vec_f32(&bytes, &mut off, dims)?);
        }
        docs.push(case_docs);
    }
    Ok(NeuralEmbeddings {
        dims,
        queries,
        docs,
    })
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn value_to_answer_string(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn same_session_partner(seq: u64, meta_by_seq: &HashMap<u64, (usize, &str, &Turn)>) -> Option<u64> {
    let &(s_idx, _, turn) = meta_by_seq.get(&seq)?;
    let candidate = if turn.role == "assistant" {
        seq.checked_sub(1)?
    } else {
        seq.checked_add(1)?
    };
    let &(c_idx, _, _) = meta_by_seq.get(&candidate)?;
    (c_idx == s_idx).then_some(candidate)
}

#[derive(Clone, Debug, Serialize)]
struct ArmSummary {
    arm: String,
    cases: usize,
    hit_at_5: usize,
    hit_at_5_pct: f64,
    complete_at_5: usize,
    complete_at_5_pct: f64,
    hit_at_10: usize,
    hit_at_10_pct: f64,
    mrr_at_5: f64,
    p50_ms: f64,
    p95_ms: f64,
    mean_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
struct BenchmarkReport {
    dataset: String,
    cases: usize,
    total_turns: usize,
    mean_turns_per_case: f64,
    embed_dims: usize,
    read_pool_size: usize,
    durability: String,
    index_elapsed_sec: f64,
    arms: Vec<ArmSummary>,
}

struct ArmAccum {
    name: &'static str,
    hit5: usize,
    complete5: usize,
    hit10: usize,
    rr5_sum: f64,
    latencies_ms: Vec<f64>,
}

impl ArmAccum {
    fn new(name: &'static str, cap: usize) -> Self {
        Self {
            name,
            hit5: 0,
            complete5: 0,
            hit10: 0,
            rr5_sum: 0.0,
            latencies_ms: Vec::with_capacity(cap),
        }
    }

    fn record(&mut self, ranked_turns: &[u64], relevant: &HashSet<u64>, latency_ms: f64) {
        let mut seen = HashSet::new();
        let mut dedup_turns = Vec::with_capacity(10);
        for &t in ranked_turns {
            if seen.insert(t) {
                dedup_turns.push(t);
                if dedup_turns.len() == 10 {
                    break;
                }
            }
        }
        let top5 = &dedup_turns[..dedup_turns.len().min(5)];
        let matched5 = top5.iter().filter(|t| relevant.contains(t)).count();
        if matched5 > 0 {
            self.hit5 += 1;
        }
        if !relevant.is_empty() && matched5 == relevant.len() {
            self.complete5 += 1;
        }
        if dedup_turns.iter().any(|t| relevant.contains(t)) {
            self.hit10 += 1;
        }
        if let Some(pos) = top5.iter().position(|t| relevant.contains(t)) {
            self.rr5_sum += 1.0 / (pos as f64 + 1.0);
        }
        self.latencies_ms.push(latency_ms);
    }

    fn finish(mut self) -> ArmSummary {
        let n = self.latencies_ms.len().max(1);
        self.latencies_ms
            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = percentile(&self.latencies_ms, 50.0);
        let p95 = percentile(&self.latencies_ms, 95.0);
        let mean = self.latencies_ms.iter().sum::<f64>() / n as f64;
        ArmSummary {
            arm: self.name.to_owned(),
            cases: n,
            hit_at_5: self.hit5,
            hit_at_5_pct: round2(100.0 * self.hit5 as f64 / n as f64),
            complete_at_5: self.complete5,
            complete_at_5_pct: round2(100.0 * self.complete5 as f64 / n as f64),
            hit_at_10: self.hit10,
            hit_at_10_pct: round2(100.0 * self.hit10 as f64 / n as f64),
            mrr_at_5: round4(self.rr5_sum / n as f64),
            p50_ms: round3(p50),
            p95_ms: round3(p95),
            mean_ms: round3(mean),
        }
    }
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn held_out(id: &str) -> bool {
    blake3::hash(id.trim_end_matches("_abs").as_bytes()).as_bytes()[0] < 51
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "what"
            | "which"
            | "where"
            | "when"
            | "who"
            | "why"
            | "how"
            | "this"
            | "that"
            | "you"
            | "did"
            | "was"
            | "are"
            | "with"
            | "from"
            | "have"
            | "had"
            | "has"
            | "not"
            | "but"
            | "can"
            | "will"
            | "your"
            | "our"
            | "they"
            | "them"
            | "their"
            | "about"
            | "into"
            | "just"
            | "very"
            | "also"
            | "would"
            | "could"
            | "should"
            | "there"
            | "here"
            | "been"
            | "were"
            | "some"
            | "more"
            | "like"
    )
}

fn add_hashed_feature(vec: &mut [f32; EMBED_DIMS], kind_tag: u8, feature: &[u8], weight: f32) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[kind_tag]);
    hasher.update(feature);
    let h = hasher.finalize();
    let bytes = h.as_bytes();
    let i0 = usize::from(bytes[0]) % EMBED_DIMS;
    let s0 = if bytes[1] & 1 == 0 { 1.0 } else { -1.0 };
    let i1 = usize::from(bytes[2]) % EMBED_DIMS;
    let s1 = if bytes[3] & 1 == 0 { 1.0 } else { -1.0 };
    vec[i0] += s0 * weight;
    vec[i1] += s1 * weight;
}

/// Pure-Rust zero-LLM deterministic 128-dim signed feature-hash embedding.
fn embed_text(text: &str) -> Vec<f32> {
    let mut vec = [0.0f32; EMBED_DIMS];
    let mut prev: Option<String> = None;
    let mut tokens = 0usize;
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        if tokens >= 512 {
            break;
        }
        if raw.len() < 2 || raw.len() > 64 {
            continue;
        }
        let w = raw.to_ascii_lowercase();
        if is_stopword(&w) {
            continue;
        }
        tokens += 1;
        add_hashed_feature(&mut vec, 1, w.as_bytes(), 2.0);
        if let Some(ref p) = prev {
            let mut bigram = Vec::with_capacity(p.len() + 1 + w.len());
            bigram.extend_from_slice(p.as_bytes());
            bigram.push(b'_');
            bigram.extend_from_slice(w.as_bytes());
            add_hashed_feature(&mut vec, 2, &bigram, 1.5);
        }
        let wb = w.as_bytes();
        if wb.len() >= 4 {
            for win in wb.windows(4).take(12) {
                add_hashed_feature(&mut vec, 3, win, 0.5);
            }
        }
        prev = Some(w);
    }
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    vec.to_vec()
}

fn turns_of(matches: &[QueryMatch]) -> Vec<u64> {
    matches.iter().map(|m| m.turn_seq).collect()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dataset_path = "datasets/longmemeval_s_cleaned.json".to_owned();
    let mut json_mode = false;
    let mut limit: Option<usize> = None;
    let mut export_contexts: Option<String> = None;
    let mut embeddings_bin: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--json" {
            json_mode = true;
        } else if arg == "--limit" {
            let val = args.next().ok_or("--limit requires a positive integer")?;
            limit = Some(val.parse::<usize>()?);
        } else if arg == "--export-contexts" {
            let val = args
                .next()
                .ok_or("--export-contexts requires an output file path")?;
            export_contexts = Some(val);
        } else if arg == "--embeddings-bin" {
            let val = args
                .next()
                .ok_or("--embeddings-bin requires a CLME binary path")?;
            embeddings_bin = Some(val);
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag: {arg}").into());
        } else {
            dataset_path = arg;
        }
    }

    let raw = std::fs::read(&dataset_path)?;
    let mut cases: Vec<Case> = serde_json::from_slice(&raw)?;
    drop(raw);
    cases.retain(|c| {
        held_out(&c.question_id)
            && !c.question_id.ends_with("_abs")
            && c.haystack_sessions.iter().flatten().any(|t| t.has_answer)
    });
    if let Some(lim) = limit {
        cases.truncate(lim);
    }
    if cases.is_empty() {
        return Err("no held-out LongMemEval-S cases matched".into());
    }

    let total_turns: usize = cases
        .iter()
        .map(|c| c.haystack_sessions.iter().map(Vec::len).sum::<usize>())
        .sum();
    if limit.is_none() {
        assert_eq!(
            cases.len(),
            107,
            "expected 107 held-out LongMemEval-S questions, got {}",
            cases.len()
        );
        assert_eq!(
            total_turns, 52_964,
            "expected 52,964 turns across held-out cases, got {total_turns}"
        );
    }

    let neural = match embeddings_bin.as_deref() {
        Some(path) => {
            let loaded = load_embeddings_bin(path)?;
            assert_eq!(
                loaded.queries.len(),
                cases.len(),
                "CLME case count mismatch"
            );
            Some(loaded)
        }
        None => None,
    };
    let active_dims = neural.as_ref().map_or(EMBED_DIMS, |n| n.dims);

    let tmp = tempfile::NamedTempFile::new()?;
    let store = SqliteStore::open(tmp.path(), DurabilityMode::Normal)?;
    let read_pool_size = store.read_pool_size();
    let tenant = TenantKey::from_bytes([0x77; 32]);

    // Index all held-out cases into SqliteStore (one branch per question).
    let index_start = Instant::now();
    let mut case_turns: Vec<Vec<(u64, usize, &str, &Turn)>> = Vec::with_capacity(cases.len());
    let mut case_relevant: Vec<HashSet<u64>> = Vec::with_capacity(cases.len());

    for (ci, case) in cases.iter().enumerate() {
        let branch = BranchId(ci as u64 + 1);
        let mut flat = Vec::new();
        let mut rel = HashSet::new();
        let mut seq = 0u64;
        for (si, session) in case.haystack_sessions.iter().enumerate() {
            let session_date = case
                .haystack_dates
                .get(si)
                .map(String::as_str)
                .unwrap_or("");
            for turn in session {
                seq += 1;
                if turn.has_answer {
                    rel.insert(seq);
                }
                flat.push((seq, si, session_date, turn));

                if turn.content.is_empty() {
                    continue;
                }
                let blob_id = BlobId(*blake3::hash(format!("c{ci}:t{seq}").as_bytes()).as_bytes());
                let byte_end = turn.content.len().max(1) as u64;
                let atom = LogicalAtom {
                    atom_id: AtomId(seq),
                    span: SourceSpan::new(blob_id, 0..byte_end, 1..2, Some(AtomId(seq)))?,
                    text: turn.content.clone(),
                    label: Some(turn.role.clone()),
                };
                store
                    .index_atoms(&tenant, branch, seq, blob_id, &[atom])
                    .await?;
                let emb = match neural.as_ref() {
                    Some(n) => n.docs[ci][(seq - 1) as usize].clone(),
                    None => embed_text(&turn.content),
                };
                store
                    .index_atom_embeddings(&tenant, branch, seq, blob_id, &[(AtomId(seq), emb)])
                    .await?;
            }
        }
        case_turns.push(flat);
        case_relevant.push(rel);
    }
    let index_elapsed_sec = index_start.elapsed().as_secs_f64();

    // Evaluate all zero-LLM (plus optional cached neural-embedding) arms on the exact same held-out cases.
    let mut arm_bm25 = ArmAccum::new("fts5_bm25", cases.len());
    let mut arm_bm25_ppr = ArmAccum::new("bm25_plus_ppr", cases.len());
    let mut arm_vec = ArmAccum::new("lsh_vector", cases.len());
    let mut arm_hybrid = ArmAccum::new("hybrid_rrf", cases.len());
    let mut arm_hybrid_ranker = ArmAccum::new("hybrid_plus_ranker", cases.len());
    let mut arm_weighted_v041 = ArmAccum::new("weighted_rrf_v041", cases.len());
    let mut arm_temporal_v041 = ArmAccum::new("weighted_temporal_v041", cases.len());
    let mut arm_neural_v042 = ArmAccum::new("bm25_plus_neural_v042", cases.len());
    let mut arm_neural_temp_v042 = ArmAccum::new("bm25_neural_temporal_v042", cases.len());
    let mut arm_ref = ArmAccum::new("full_scan_ranker_ref", cases.len());
    let fusion_cfg = WeightedRetrievalConfig::default();
    let mut exported_cases: Vec<ExportedCase> = Vec::new();
    if export_contexts.is_some() {
        exported_cases.reserve(cases.len());
    }

    let ranker = EvidenceRanker::LONGMEMEVAL;

    for (ci, case) in cases.iter().enumerate() {
        let branch = BranchId(ci as u64 + 1);
        let relevant = &case_relevant[ci];
        let flat = &case_turns[ci];
        let turn_by_seq: HashMap<u64, &Turn> = flat.iter().map(|&(s, _, _, t)| (s, t)).collect();

        // 1. FTS5 graded BM25 (AND -> OR fallback inside SqliteStore)
        let t_bm25_start = Instant::now();
        let bm25_res = store
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: branch,
                    mode: QueryMode::Bm25 {
                        text: case.question.clone(),
                    },
                    max_samples: CANDIDATE_LIMIT,
                    page_token_limit: 512,
                },
            )
            .await?;
        let bm25_ms = t_bm25_start.elapsed().as_secs_f64() * 1000.0;
        let bm25_samples = bm25_res.samples;
        arm_bm25.record(&turns_of(&bm25_samples), relevant, bm25_ms);

        // 2. BM25 + bounded 2-hop thin-tree PPR entity expansion
        let t_ppr_start = Instant::now();
        let seed_turns: Vec<u64> = bm25_samples.iter().take(5).map(|m| m.turn_seq).collect();
        let seed_entities = extract_salient_proper_nouns(&case.question);
        let ppr_samples = store
            .ppr_related_turns(
                &tenant,
                branch,
                &seed_turns,
                &seed_entities,
                Some(&case.question),
                CANDIDATE_LIMIT,
            )
            .await?;
        let bm25_ppr_fused = fuse_rrf_lists(&[&bm25_samples, &ppr_samples], CANDIDATE_LIMIT);
        let ppr_ms = t_ppr_start.elapsed().as_secs_f64() * 1000.0;
        arm_bm25_ppr.record(&turns_of(&bm25_ppr_fused), relevant, bm25_ms + ppr_ms);

        // 3. Pure-Rust multi-probe LSH BranchVectorIndex (128-dim deterministic hash projection)
        let t_vec_start = Instant::now();
        let q_vec = match neural.as_ref() {
            Some(n) => n.queries[ci].clone(),
            None => embed_text(&case.question),
        };
        let vec_samples = store
            .vector_query(
                &tenant,
                branch,
                &q_vec,
                Some(&case.question),
                CANDIDATE_LIMIT,
            )
            .await?;
        let vec_ms = t_vec_start.elapsed().as_secs_f64() * 1000.0;
        arm_vec.record(&turns_of(&vec_samples), relevant, vec_ms);

        // 4. Full 3-channel RRF fusion (BM25 + PPR + LSH vector)
        let t_rrf_start = Instant::now();
        let hybrid_fused = fuse_rrf_lists(
            &[&bm25_samples, &ppr_samples, &vec_samples],
            CANDIDATE_LIMIT,
        );
        let rrf_ms = t_rrf_start.elapsed().as_secs_f64() * 1000.0;
        arm_hybrid.record(
            &turns_of(&hybrid_fused),
            relevant,
            bm25_ms + ppr_ms + vec_ms + rrf_ms,
        );

        // 5. Sublinear candidate re-ranking: EvidenceRanker over union(hybrid_rrf top 20, bm25 top 20)
        // using SqliteStore's query-centered excerpts rather than raw head-160-char prefixes.
        let t_rerank_start = Instant::now();
        let mut cand_excerpts: HashMap<u64, &str> = HashMap::new();
        for m in hybrid_fused.iter().chain(bm25_samples.iter()) {
            cand_excerpts
                .entry(m.turn_seq)
                .or_insert(m.excerpt.as_str());
            if cand_excerpts.len() >= 30 {
                break;
            }
        }
        let eq = EvidenceQuery::new(&case.question);
        let mut cand_scored: Vec<(i32, u64)> = cand_excerpts
            .into_iter()
            .filter_map(|(seq, excerpt)| {
                let turn = turn_by_seq.get(&seq)?;
                let f = eq.features(excerpt, turn.role == "user");
                Some((ranker.score(f), seq))
            })
            .collect();
        cand_scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let rerank_turns: Vec<u64> = cand_scored.into_iter().map(|(_, s)| s).collect();
        let rerank_ms = t_rerank_start.elapsed().as_secs_f64() * 1000.0;
        arm_hybrid_ranker.record(
            &rerank_turns,
            relevant,
            bm25_ms + ppr_ms + vec_ms + rrf_ms + rerank_ms,
        );

        // 5b. v0.4.1 BM25-primary weighted RRF + normalized multi-entity decomposition + sparse-only PPR fallback
        let t_w_start = Instant::now();
        let entity_subqueries = extract_entity_subqueries(&case.question);
        let mut sub_results: Vec<Vec<QueryMatch>> = Vec::with_capacity(entity_subqueries.len());
        for sub_q in &entity_subqueries {
            let res = store
                .ctx_query(
                    &tenant,
                    &CtxQueryRequest {
                        branch_id: branch,
                        mode: QueryMode::Bm25 {
                            text: sub_q.clone(),
                        },
                        max_samples: CANDIDATE_LIMIT,
                        page_token_limit: 512,
                    },
                )
                .await?;
            sub_results.push(res.samples);
        }
        let active_sub_count = sub_results.iter().filter(|r| !r.is_empty()).count();
        let per_sub_weight = if active_sub_count > 0 {
            fusion_cfg.entity_subquery_total_weight / active_sub_count as f64
        } else {
            0.0
        };
        let mut weighted_inputs: Vec<(&[QueryMatch], f64)> = Vec::new();
        weighted_inputs.push((bm25_samples.as_slice(), fusion_cfg.bm25_weight));
        for sr in &sub_results {
            if !sr.is_empty() {
                weighted_inputs.push((sr.as_slice(), per_sub_weight));
            }
        }
        // Only engage PPR (which excludes seeds) when primary BM25 is sparse (< 5 hits).
        let used_ppr_fallback = bm25_samples.len() < 5;
        if used_ppr_fallback {
            weighted_inputs.push((ppr_samples.as_slice(), fusion_cfg.ppr_fallback_weight));
        }
        if fusion_cfg.vector_weight > 0.0 {
            weighted_inputs.push((vec_samples.as_slice(), fusion_cfg.vector_weight));
        }
        let weighted_v041 =
            fuse_weighted_rrf_lists_with_k(&weighted_inputs, fusion_cfg.rrf_k, CANDIDATE_LIMIT);
        let w_ms = t_w_start.elapsed().as_secs_f64() * 1000.0;
        let base_ppr_ms = if used_ppr_fallback { ppr_ms } else { 0.0 };
        let base_vec_ms = if fusion_cfg.vector_weight > 0.0 {
            vec_ms
        } else {
            0.0
        };
        arm_weighted_v041.record(
            &turns_of(&weighted_v041),
            relevant,
            bm25_ms + base_ppr_ms + base_vec_ms + w_ms,
        );

        // 5c. v0.4.1 weighted RRF + lexical-gated pure-Rust Gregorian temporal channel
        let t_temp_start = Instant::now();
        let temp_window = CalendarDate::parse_prefix(&case.question_date)
            .and_then(|ref_date| parse_temporal_window(&case.question, ref_date));
        let temp_matches: Vec<QueryMatch> = if let Some(window) = temp_window {
            let temp_cands: Vec<(u64, BlobId, AtomId, CalendarDate, String)> = flat
                .iter()
                .filter_map(|&(s, _, sd, t)| {
                    if t.content.is_empty() {
                        return None;
                    }
                    let d = CalendarDate::parse_prefix(sd)?;
                    let bid = BlobId(*blake3::hash(format!("c{ci}:t{s}").as_bytes()).as_bytes());
                    Some((s, bid, AtomId(s), d, t.content.clone()))
                })
                .collect();
            rank_temporal_candidates(&temp_cands, &window, Some(&case.question), CANDIDATE_LIMIT)
        } else {
            Vec::new()
        };
        let temporal_v041 = if temp_matches.is_empty() {
            weighted_v041.clone()
        } else {
            let window = temp_window.expect("checked");
            let temp_weight = if window.exact_anchor {
                fusion_cfg.temporal_exact_weight
            } else {
                fusion_cfg.temporal_range_weight
            };
            let mut with_temp = weighted_inputs.clone();
            with_temp.push((temp_matches.as_slice(), temp_weight));
            fuse_weighted_rrf_lists_with_k(&with_temp, fusion_cfg.rrf_k, CANDIDATE_LIMIT)
        };
        let temp_ms = t_temp_start.elapsed().as_secs_f64() * 1000.0;
        let v041_total_ms = bm25_ms + base_ppr_ms + base_vec_ms + w_ms + temp_ms;
        arm_temporal_v041.record(&turns_of(&temporal_v041), relevant, v041_total_ms);

        // 5d. v0.4.2 neural-hybrid fusion (BM25 1.0 + BranchVectorIndex 0.75 + norm entity 0.35 + sparse PPR)
        let (neural_v042, neural_temp_v042, v042_total_ms) = if let Some(n) = neural.as_ref() {
            let t_n_start = Instant::now();
            let mut n_inputs: Vec<(&[QueryMatch], f64)> = Vec::new();
            n_inputs.push((bm25_samples.as_slice(), 1.0));
            n_inputs.push((vec_samples.as_slice(), 0.75));
            let n_sub_w = if active_sub_count > 0 {
                0.35 / active_sub_count as f64
            } else {
                0.0
            };
            for sr in &sub_results {
                if !sr.is_empty() {
                    n_inputs.push((sr.as_slice(), n_sub_w));
                }
            }
            if used_ppr_fallback {
                n_inputs.push((ppr_samples.as_slice(), fusion_cfg.ppr_fallback_weight));
            }
            let fused_neural =
                fuse_weighted_rrf_lists_with_k(&n_inputs, fusion_cfg.rrf_k, CANDIDATE_LIMIT);
            let n_ms = t_n_start.elapsed().as_secs_f64() * 1000.0;
            arm_neural_v042.record(
                &turns_of(&fused_neural),
                relevant,
                bm25_ms + vec_ms + base_ppr_ms + w_ms + n_ms,
            );

            let t_nt_start = Instant::now();
            let fused_nt = if let Some(window) = temp_window {
                let ts_cands: Vec<(u64, BlobId, AtomId, CalendarDate, String, f32)> = flat
                    .iter()
                    .filter_map(|&(s, _, sd, t)| {
                        if t.content.is_empty() {
                            return None;
                        }
                        let d = CalendarDate::parse_prefix(sd)?;
                        let bid =
                            BlobId(*blake3::hash(format!("c{ci}:t{s}").as_bytes()).as_bytes());
                        let sim = dot_f32(&q_vec, &n.docs[ci][(s - 1) as usize]);
                        Some((s, bid, AtomId(s), d, t.content.clone(), sim))
                    })
                    .collect();
                let ts_matches = rank_temporal_semantic_candidates(
                    &ts_cands,
                    &window,
                    Some(&case.question),
                    CANDIDATE_LIMIT,
                );
                if ts_matches.is_empty() {
                    fused_neural.clone()
                } else {
                    let tw = if window.exact_anchor { 0.70 } else { 0.25 };
                    n_inputs.push((ts_matches.as_slice(), tw));
                    fuse_weighted_rrf_lists_with_k(&n_inputs, fusion_cfg.rrf_k, CANDIDATE_LIMIT)
                }
            } else {
                fused_neural.clone()
            };
            let nt_ms = t_nt_start.elapsed().as_secs_f64() * 1000.0;
            let total_v042 = bm25_ms + vec_ms + base_ppr_ms + w_ms + n_ms + nt_ms;
            arm_neural_temp_v042.record(&turns_of(&fused_nt), relevant, total_v042);
            (fused_neural, fused_nt, total_v042)
        } else {
            (Vec::new(), temporal_v041.clone(), v041_total_ms)
        };
        let _ = neural_v042;

        // 6. Full-scan EvidenceRanker parity reference (matches fit_ranker.rs verbatim)
        let t_ref_start = Instant::now();
        let mut ref_scored: Vec<(i32, usize)> = flat
            .iter()
            .enumerate()
            .filter_map(|(idx, (_, _, _, turn))| {
                let f = eq.features(&turn.content, turn.role == "user");
                (f[3] > 0).then_some((ranker.score(f), idx))
            })
            .collect();
        ref_scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let ref_turns: Vec<u64> = ref_scored.into_iter().map(|(_, idx)| flat[idx].0).collect();
        let ref_ms = t_ref_start.elapsed().as_secs_f64() * 1000.0;
        arm_ref.record(&ref_turns, relevant, ref_ms);

        if export_contexts.is_some() {
            let meta_by_seq: HashMap<u64, (usize, &str, &Turn)> = flat
                .iter()
                .map(|&(s, si, sd, t)| (s, (si, sd, t)))
                .collect();

            let mut bm25_hydrate_seqs = BTreeSet::new();
            for m in bm25_samples.iter().take(CANDIDATE_LIMIT) {
                bm25_hydrate_seqs.insert(m.turn_seq);
                if let Some(p) = same_session_partner(m.turn_seq, &meta_by_seq) {
                    bm25_hydrate_seqs.insert(p);
                }
            }
            let hydrate_vec: Vec<u64> = bm25_hydrate_seqs.iter().copied().collect();
            let hydrated_atoms = store.get_turn_atoms(&tenant, branch, &hydrate_vec).await?;

            let bm25_rank_turns: Vec<RankedTurnExport> = bm25_samples
                .iter()
                .take(CANDIDATE_LIMIT)
                .map(|m| RankedTurnExport {
                    turn_seq: m.turn_seq,
                    excerpt: m.excerpt.clone(),
                })
                .collect();
            let ranker_rank_turns: Vec<u64> =
                ref_turns.iter().copied().take(CANDIDATE_LIMIT).collect();
            let v041_rank_turns: Vec<RankedTurnExport> = temporal_v041
                .iter()
                .take(CANDIDATE_LIMIT)
                .map(|m| RankedTurnExport {
                    turn_seq: m.turn_seq,
                    excerpt: m.excerpt.clone(),
                })
                .collect();
            let v042_rank_turns: Vec<RankedTurnExport> = neural_temp_v042
                .iter()
                .take(CANDIDATE_LIMIT)
                .map(|m| RankedTurnExport {
                    turn_seq: m.turn_seq,
                    excerpt: m.excerpt.clone(),
                })
                .collect();
            let mut oracle_turns: Vec<u64> = relevant.iter().copied().collect();
            oracle_turns.sort_unstable();
            let tail_start = flat.len().saturating_sub(24);
            let tail_turns: Vec<u64> = flat[tail_start..].iter().map(|&(s, _, _, _)| s).collect();

            let mut keep_seqs = bm25_hydrate_seqs;
            for &s in ranker_rank_turns
                .iter()
                .chain(oracle_turns.iter())
                .chain(tail_turns.iter())
                .chain(
                    temporal_v041
                        .iter()
                        .take(CANDIDATE_LIMIT)
                        .map(|m| &m.turn_seq),
                )
                .chain(
                    neural_temp_v042
                        .iter()
                        .take(CANDIDATE_LIMIT)
                        .map(|m| &m.turn_seq),
                )
            {
                keep_seqs.insert(s);
                if let Some(p) = same_session_partner(s, &meta_by_seq) {
                    keep_seqs.insert(p);
                }
            }

            let mut turns_map = BTreeMap::new();
            for s in keep_seqs {
                if let Some(&(si, sd, t)) = meta_by_seq.get(&s) {
                    turns_map.insert(
                        s,
                        ExportedTurn {
                            session_idx: si,
                            session_date: sd.to_owned(),
                            role: t.role.clone(),
                            content: t.content.clone(),
                            has_answer: t.has_answer,
                        },
                    );
                }
            }

            let total_haystack_chars: usize =
                flat.iter().map(|&(_, _, _, t)| t.content.len()).sum();
            let bm25_hit5 = bm25_samples
                .iter()
                .take(5)
                .any(|m| relevant.contains(&m.turn_seq));
            let ranker_hit5 = ref_turns.iter().take(5).any(|s| relevant.contains(s));
            let v041_hit5 = temporal_v041
                .iter()
                .take(5)
                .any(|m| relevant.contains(&m.turn_seq));
            let v042_hit5 = neural_temp_v042
                .iter()
                .take(5)
                .any(|m| relevant.contains(&m.turn_seq));

            exported_cases.push(ExportedCase {
                question_id: case.question_id.clone(),
                question_type: case.question_type.clone(),
                question: case.question.clone(),
                question_date: case.question_date.clone(),
                answer: value_to_answer_string(&case.answer),
                total_turns: flat.len(),
                total_haystack_chars,
                bm25_ms: round3(bm25_ms),
                bm25_hit5,
                bm25_rank_turns,
                ranker_ms: round3(ref_ms),
                ranker_hit5,
                ranker_rank_turns,
                v041_ms: round3(v041_total_ms),
                v041_hit5,
                v041_rank_turns,
                v042_ms: round3(v042_total_ms),
                v042_hit5,
                v042_rank_turns,
                oracle_turns,
                tail_turns,
                hydrated_turn_atoms: hydrated_atoms.len(),
                turns: turns_map,
            });
        }
    }

    if let Some(out_path) = export_contexts.as_deref() {
        let bytes = serde_json::to_vec(&exported_cases)?;
        std::fs::write(out_path, &bytes)?;
        eprintln!(
            "Exported {} cases ({:.2} MB) to {out_path}",
            exported_cases.len(),
            bytes.len() as f64 / (1024.0 * 1024.0)
        );
    }

    let mut arms_out = vec![
        arm_bm25.finish(),
        arm_bm25_ppr.finish(),
        arm_vec.finish(),
        arm_hybrid.finish(),
        arm_hybrid_ranker.finish(),
        arm_weighted_v041.finish(),
        arm_temporal_v041.finish(),
    ];
    if neural.is_some() {
        arms_out.push(arm_neural_v042.finish());
        arms_out.push(arm_neural_temp_v042.finish());
    }
    arms_out.push(arm_ref.finish());

    let report = BenchmarkReport {
        dataset: dataset_path,
        cases: cases.len(),
        total_turns,
        mean_turns_per_case: round2(total_turns as f64 / cases.len() as f64),
        embed_dims: active_dims,
        read_pool_size,
        durability: "Normal".to_owned(),
        index_elapsed_sec: round3(index_elapsed_sec),
        arms: arms_out,
    };

    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "LongMemEval-S offline retrieval (zero LLM): cases={}, turns={} (mean {:.1}/case), embed_dims={}, read_pool_size={}, durability={}, index={:.2}s",
            report.cases,
            report.total_turns,
            report.mean_turns_per_case,
            report.embed_dims,
            report.read_pool_size,
            report.durability,
            report.index_elapsed_sec
        );
        println!();
        println!("| Arm | hit@5 | complete@5 | hit@10 | MRR@5 | p50 ms | p95 ms | mean ms |");
        println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        for a in &report.arms {
            println!(
                "| `{}` | {}/{} ({:.2}%) | {}/{} ({:.2}%) | {}/{} ({:.2}%) | {:.4} | {:.3} | {:.3} | {:.3} |",
                a.arm,
                a.hit_at_5,
                a.cases,
                a.hit_at_5_pct,
                a.complete_at_5,
                a.cases,
                a.complete_at_5_pct,
                a.hit_at_10,
                a.cases,
                a.hit_at_10_pct,
                a.mrr_at_5,
                a.p50_ms,
                a.p95_ms,
                a.mean_ms
            );
        }
    }

    Ok(())
}
