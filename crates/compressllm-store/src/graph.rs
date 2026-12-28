//! Cut-preserving thin-tree / effective-resistance sparsifier and bipartite Personalized PageRank
//! for entity-turn retrieval graphs.

use std::collections::{BTreeMap, BTreeSet};

/// Default upper bound on edges retained for bounded 2-hop PPR expansion.
pub const DEFAULT_MAX_PPR_EDGES: usize = 2_048;

/// Configuration for [`sparsify_entity_graph`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparsifyConfig {
    /// Maximum total number of edges returned by the sparsifier.
    pub max_edges: usize,
    /// Maximum number of non-tree high-leverage bridge edges kept after the spanning backbone.
    pub bridge_budget: usize,
    /// Floor on per-edge cost to prevent division by zero.
    pub min_edge_cost: f64,
}

impl Default for SparsifyConfig {
    fn default() -> Self {
        Self {
            max_edges: DEFAULT_MAX_PPR_EDGES,
            bridge_budget: DEFAULT_MAX_PPR_EDGES / 2,
            min_edge_cost: 1.0,
        }
    }
}

/// Summary statistics emitted by [`sparsify_entity_graph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparsifiedGraphStats {
    pub input_edges: usize,
    pub output_edges: usize,
    pub backbone_edges: usize,
    pub bridge_edges: usize,
    pub input_components: usize,
    pub output_components: usize,
}

struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            std::cmp::Ordering::Less => self.parent[ra] = rb,
            std::cmp::Ordering::Greater => self.parent[rb] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] = self.rank[ra].saturating_add(1);
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct ScoredEdge {
    edge_idx: usize,
    turn_node: usize,
    ent_node: usize,
    turn_seq: u64,
    is_seed: bool,
    r_eff: f64,
    cost: f64,
    leverage: f64,
}

/// Extracts a cut-preserving thin spanning forest backbone plus top high-leverage bridge edges
/// from a bipartite `(turn_seq, entity_key)` graph.
///
/// Edge leverage combines a degree-normalized effective-resistance proxy
/// (`1 / deg(turn) + 1 / deg(entity)`) with turn recency/degree cost so high-hub entities cannot
/// drown out rare cross-component bridges. Whenever `config.max_edges` can hold the spanning forest,
/// every connected component in the input remains connected in the output (`output_components ==
/// input_components`).
pub fn sparsify_entity_graph(
    edges: &[(u64, String)],
    seed_turns: &[u64],
    config: &SparsifyConfig,
) -> (Vec<(u64, String)>, SparsifiedGraphStats) {
    if edges.is_empty() || config.max_edges == 0 {
        return (Vec::new(), SparsifiedGraphStats::default());
    }

    // Deduplicate deterministically.
    let mut dedup: Vec<(u64, &str)> = edges.iter().map(|(t, e)| (*t, e.as_str())).collect();
    dedup.sort_unstable();
    dedup.dedup();
    let input_edges = dedup.len();

    // Assign compact integer node IDs: turns in [0, n_turns), entities in [n_turns, n_total).
    let mut turn_ids: BTreeMap<u64, usize> = BTreeMap::new();
    let mut ent_ids: BTreeMap<&str, usize> = BTreeMap::new();
    let mut max_turn = 0u64;
    let mut min_turn = u64::MAX;
    for &(t, e) in &dedup {
        let next_t = turn_ids.len();
        turn_ids.entry(t).or_insert(next_t);
        let next_e = ent_ids.len();
        ent_ids.entry(e).or_insert(next_e);
        max_turn = max_turn.max(t);
        min_turn = min_turn.min(t);
    }

    let n_turns = turn_ids.len();
    let n_ents = ent_ids.len();
    let n_total = n_turns + n_ents;
    let turn_span = max_turn.saturating_sub(min_turn).max(1) as f64;

    let mut mapped_edges = Vec::with_capacity(input_edges);
    let mut deg = vec![0usize; n_total];
    let mut dsu_input = DisjointSet::new(n_total);
    for &(t, e) in &dedup {
        let tn = turn_ids[&t];
        let en = n_turns + ent_ids[e];
        mapped_edges.push((tn, en, t));
        deg[tn] += 1;
        deg[en] += 1;
        dsu_input.union(tn, en);
    }
    let input_components = count_components(&mut dsu_input, n_total);

    let seed_set: BTreeSet<u64> = seed_turns.iter().copied().collect();
    let min_cost = config.min_edge_cost.max(1e-6);

    let mut scored: Vec<ScoredEdge> = Vec::with_capacity(input_edges);
    for (idx, &(tn, en, t)) in mapped_edges.iter().enumerate() {
        let dt = deg[tn].max(1) as f64;
        let de = deg[en].max(1) as f64;
        // Approximate effective resistance for a bipartite edge.
        let r_eff = (1.0 / dt) + (1.0 / de);
        // Cost penalizes old turns and ultra-high-degree hubs; seed turns receive minimal cost.
        let age_frac = max_turn.saturating_sub(t) as f64 / turn_span;
        let is_seed = seed_set.contains(&t);
        let hub_penalty = (1.0 + de).ln().max(1.0);
        let recency_cost = if is_seed { 0.5 } else { 1.0 + 0.5 * age_frac };
        let cost = (recency_cost * hub_penalty).max(min_cost);
        let leverage = r_eff / cost;
        scored.push(ScoredEdge {
            edge_idx: idx,
            turn_node: tn,
            ent_node: en,
            turn_seq: t,
            is_seed,
            r_eff,
            cost,
            leverage,
        });
    }

    // Order deterministically: seed-incident edges first, then highest leverage (effective
    // resistance per unit cost), then most recent turn, then canonical edge index.
    scored.sort_by(|a, b| {
        b.is_seed
            .cmp(&a.is_seed)
            .then_with(|| {
                b.leverage
                    .partial_cmp(&a.leverage)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| b.turn_seq.cmp(&a.turn_seq))
            .then_with(|| a.edge_idx.cmp(&b.edge_idx))
    });

    // Phase 1: Cut-preserving spanning forest backbone (Kruskal's DSU).
    let mut dsu_out = DisjointSet::new(n_total);
    let mut chosen = vec![false; input_edges];
    let mut chosen_deg = vec![0usize; n_total];
    let mut backbone_indices = Vec::new();
    let mut leftover = Vec::new();

    for se in scored {
        if backbone_indices.len() < config.max_edges && dsu_out.union(se.turn_node, se.ent_node) {
            chosen[se.edge_idx] = true;
            chosen_deg[se.turn_node] += 1;
            chosen_deg[se.ent_node] += 1;
            backbone_indices.push(se.edge_idx);
        } else {
            leftover.push(se);
        }
    }

    // Phase 2: Simultaneous cost-and-cut thinning for non-tree high-leverage bridge edges.
    let bridge_limit = config
        .max_edges
        .saturating_sub(backbone_indices.len())
        .min(config.bridge_budget);
    let mut bridge_indices = Vec::new();
    if bridge_limit > 0 && !leftover.is_empty() {
        leftover.sort_by(|a, b| {
            let score_a = thinned_bridge_score(a, &chosen_deg);
            let score_b = thinned_bridge_score(b, &chosen_deg);
            b.is_seed
                .cmp(&a.is_seed)
                .then_with(|| {
                    score_b
                        .partial_cmp(&score_a)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.turn_seq.cmp(&a.turn_seq))
                .then_with(|| a.edge_idx.cmp(&b.edge_idx))
        });

        for se in leftover {
            if bridge_indices.len() >= bridge_limit {
                break;
            }
            if chosen[se.edge_idx] {
                continue;
            }
            chosen[se.edge_idx] = true;
            chosen_deg[se.turn_node] += 1;
            chosen_deg[se.ent_node] += 1;
            dsu_out.union(se.turn_node, se.ent_node);
            bridge_indices.push(se.edge_idx);
        }
    }

    let output_components = count_components(&mut dsu_out, n_total);
    let mut out_edges = Vec::with_capacity(backbone_indices.len() + bridge_indices.len());
    for (idx, &(t, e)) in dedup.iter().enumerate() {
        if chosen[idx] {
            out_edges.push((t, e.to_owned()));
        }
    }

    let stats = SparsifiedGraphStats {
        input_edges,
        output_edges: out_edges.len(),
        backbone_edges: backbone_indices.len(),
        bridge_edges: bridge_indices.len(),
        input_components,
        output_components,
    };
    (out_edges, stats)
}

#[inline]
fn thinned_bridge_score(se: &ScoredEdge, chosen_deg: &[usize]) -> f64 {
    let load_t = 1.0 + 0.15 * chosen_deg[se.turn_node] as f64;
    let load_e = 1.0 + 0.15 * chosen_deg[se.ent_node] as f64;
    (se.r_eff / se.cost) / (load_t * load_e)
}

fn count_components(dsu: &mut DisjointSet, n: usize) -> usize {
    let mut roots = BTreeSet::new();
    for i in 0..n {
        roots.insert(dsu.find(i));
    }
    roots.len()
}

/// Pure-Rust 2-iteration IDF-weighted bipartite Personalized PageRank over `(turn_seq, entity_key)` edges.
pub(crate) fn compute_bipartite_ppr(
    edges: &[(u64, String)],
    seed_turns: &[u64],
    seed_entities: &[String],
    max_results: usize,
) -> Vec<(u64, u32)> {
    if edges.is_empty() || max_results == 0 {
        return Vec::new();
    }

    let mut turn_to_ents: BTreeMap<u64, Vec<&str>> = BTreeMap::new();
    let mut ent_to_turns: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
    for (t, e) in edges {
        turn_to_ents.entry(*t).or_default().push(e.as_str());
        ent_to_turns.entry(e.as_str()).or_default().push(*t);
    }
    for ents in turn_to_ents.values_mut() {
        ents.sort_unstable();
        ents.dedup();
    }
    for turns in ent_to_turns.values_mut() {
        turns.sort_unstable();
        turns.dedup();
    }

    let seed_turn_set: BTreeSet<u64> = seed_turns.iter().copied().collect();
    let mut seed_ent_set: BTreeSet<String> = BTreeSet::new();
    for e in seed_entities {
        let low = e.trim().to_ascii_lowercase();
        if low.len() >= 3 {
            seed_ent_set.insert(low);
        }
    }

    let mut t_score: BTreeMap<u64, f64> = BTreeMap::new();
    if !seed_turn_set.is_empty() {
        let w = 1.0 / seed_turn_set.len() as f64;
        for &t in &seed_turn_set {
            t_score.insert(t, w);
        }
    }

    let mut e_seed_w: BTreeMap<&str, f64> = BTreeMap::new();
    if !seed_ent_set.is_empty() {
        let w = 1.0 / seed_ent_set.len() as f64;
        for se in &seed_ent_set {
            if let Some((k, _)) = ent_to_turns.get_key_value(se.as_str()) {
                e_seed_w.insert(*k, w);
            }
        }
    }

    if t_score.is_empty() && e_seed_w.is_empty() {
        return Vec::new();
    }

    for _iter in 0..2 {
        let mut e_score: BTreeMap<&str, f64> = e_seed_w.clone();
        for (&t, &ts) in &t_score {
            if let Some(ents) = turn_to_ents.get(&t) {
                let deg = ents.len().max(1) as f64;
                let share = ts / deg;
                for &e in ents {
                    *e_score.entry(e).or_insert(0.0) += share;
                }
            }
        }

        let mut next_t: BTreeMap<u64, f64> = BTreeMap::new();
        for (&t, &seed_val) in &t_score {
            if seed_turn_set.contains(&t) {
                next_t.insert(t, 0.25 * seed_val);
            }
        }
        for (e, es) in e_score {
            if let Some(turns) = ent_to_turns.get(e) {
                let df = turns.len().max(1) as f64;
                let idf = 1.0 / (1.0 + df).ln().max(0.25);
                let delta = 0.75 * es * idf / df;
                for &t in turns {
                    *next_t.entry(t).or_insert(0.0) += delta;
                }
            }
        }
        t_score = next_t;
    }

    let mut ranked: Vec<(u64, f64)> = t_score
        .into_iter()
        .filter(|(t, s)| !seed_turn_set.contains(t) && *s > 0.0)
        .collect();
    if ranked.is_empty() {
        return Vec::new();
    }
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let max_s = ranked[0].1.max(1e-12);
    ranked
        .into_iter()
        .take(max_results)
        .map(|(t, s)| {
            let bps = ((s / max_s) * 10_000.0).clamp(1.0, 10_000.0) as u32;
            (t, bps)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparsify_preserves_cut_connectivity_and_respects_budget() {
        let mut edges = Vec::new();
        // Dense clique between turns 1..=20 and entities e0..=e9.
        for t in 1u64..=20 {
            for e in 0..10 {
                edges.push((t, format!("e{e}")));
            }
        }
        // Single bridge entity linking component A to component B (turns 30..=35).
        edges.push((20, "bridge_key".to_owned()));
        edges.push((30, "bridge_key".to_owned()));
        for t in 30u64..=35 {
            edges.push((t, "comp_b_hub".to_owned()));
        }
        // Disconnected component C.
        edges.push((50, "island_c".to_owned()));
        edges.push((51, "island_c".to_owned()));

        let cfg = SparsifyConfig {
            max_edges: 60,
            bridge_budget: 20,
            min_edge_cost: 1.0,
        };
        let (sparse, stats) = sparsify_entity_graph(&edges, &[1], &cfg);
        assert_eq!(stats.input_components, 2);
        assert_eq!(stats.output_components, 2);
        assert!(stats.output_edges <= cfg.max_edges);
        assert!(stats.output_edges < stats.input_edges);
        // The unique cut edge into component B must survive.
        assert!(
            sparse
                .iter()
                .any(|(t, e)| *t == 20 && e == "bridge_key")
        );
        assert!(
            sparse
                .iter()
                .any(|(t, e)| *t == 30 && e == "bridge_key")
        );
    }

    #[test]
    fn sparsify_prefers_rare_bridge_over_hub_when_tightly_capped() {
        let mut edges = Vec::new();
        for t in 1u64..=40 {
            edges.push((t, "noisy_hub".to_owned()));
        }
        edges.push((1, "rare_link".to_owned()));
        edges.push((41, "rare_link".to_owned()));
        // Also add redundant turn-entity pairs so the bridge budget actually filters.
        for t in 2u64..=10 {
            edges.push((t, "secondary_hub".to_owned()));
        }
        let cfg = SparsifyConfig {
            max_edges: 45,
            bridge_budget: 2,
            min_edge_cost: 1.0,
        };
        let (sparse, stats) = sparsify_entity_graph(&edges, &[1], &cfg);
        assert_eq!(stats.input_components, 1);
        assert_eq!(stats.output_components, 1);
        assert!(sparse.iter().any(|(t, e)| *t == 41 && e == "rare_link"));
    }
}
