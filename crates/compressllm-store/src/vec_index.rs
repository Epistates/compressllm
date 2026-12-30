//! Pure-Rust deterministic multi-probe random-hyperplane LSH + bucketed IVF vector index.
//!
//! Uses exact brute-force search when a branch holds fewer than [`BRUTE_FORCE_THRESHOLD`] vectors
//! and switches automatically to multi-probe bucketed candidate retrieval with exact dot-product
//! re-ranking above that threshold.

use std::collections::HashMap;

use compressllm_core::{AtomId, BlobId};

/// Below this many live vectors in a branch, exact brute-force scan is faster and lossless.
pub const BRUTE_FORCE_THRESHOLD: usize = 256;

/// Number of independent random-hyperplane LSH tables.
const NUM_TABLES: usize = 8;

/// Hyperplanes per table (`2^8 = 256` buckets per table).
const NUM_BITS: usize = 8;

/// Maximum number of 1-bit flipped probe buckets visited per table after the exact bucket.
const MAX_ONE_BIT_PROBES: usize = NUM_BITS;

/// Unique key identifying one indexed atom embedding within a `(tenant_ns, branch_id, dims)` shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VectorEntryKey {
    pub turn_seq: u64,
    pub blob_id: BlobId,
    pub atom_id: AtomId,
}

/// Telemetry from a single [`BranchVectorIndex::query_with_stats`] execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VectorQueryStats {
    pub live_vectors: usize,
    pub candidates_scored: usize,
    pub used_brute_force: bool,
}

struct EntrySlot {
    key: VectorEntryKey,
    vec: Vec<f32>,
    hashes: [u32; NUM_TABLES],
}

/// Per-`(tenant_ns, branch_id, dims)` in-memory ANN cache backed by deterministic multi-probe LSH.
pub struct BranchVectorIndex {
    dims: usize,
    /// Flattened unit hyperplanes of shape `[NUM_TABLES][NUM_BITS][dims]`.
    planes: Vec<f32>,
    entries: Vec<Option<EntrySlot>>,
    free_slots: Vec<usize>,
    key_to_slot: HashMap<VectorEntryKey, usize>,
    blob_to_slots: HashMap<BlobId, Vec<usize>>,
    tables: Vec<HashMap<u32, Vec<u32>>>,
    live_count: usize,
}

impl BranchVectorIndex {
    /// Creates an empty index for L2-normalized vectors of dimensionality `dims`.
    pub fn new(dims: usize) -> Self {
        let planes = generate_hyperplanes(dims);
        let tables = (0..NUM_TABLES).map(|_| HashMap::new()).collect();
        Self {
            dims,
            planes,
            entries: Vec::new(),
            free_slots: Vec::new(),
            key_to_slot: HashMap::new(),
            blob_to_slots: HashMap::new(),
            tables,
            live_count: 0,
        }
    }

    /// Dimensionality of vectors stored in this index.
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Number of live (non-deleted) vectors currently indexed.
    pub fn len(&self) -> usize {
        self.live_count
    }

    /// Returns `true` when no live vectors are present.
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Inserts or replaces an L2-normalized vector for `key`.
    ///
    /// Vectors whose length does not match `self.dims()` are ignored.
    pub fn upsert(&mut self, key: VectorEntryKey, unit_vec: Vec<f32>) {
        if unit_vec.len() != self.dims {
            return;
        }
        if self.key_to_slot.contains_key(&key) {
            self.remove(&key);
        }
        let hashes = self.compute_hashes(&unit_vec);
        let slot = if let Some(reused) = self.free_slots.pop() {
            self.entries[reused] = Some(EntrySlot {
                key,
                vec: unit_vec,
                hashes,
            });
            reused
        } else {
            let idx = self.entries.len();
            self.entries.push(Some(EntrySlot {
                key,
                vec: unit_vec,
                hashes,
            }));
            idx
        };

        let slot_u32 = u32::try_from(slot).unwrap_or(u32::MAX);
        for (t, &h) in hashes.iter().enumerate() {
            self.tables[t].entry(h).or_default().push(slot_u32);
        }
        self.key_to_slot.insert(key, slot);
        self.blob_to_slots
            .entry(key.blob_id)
            .or_default()
            .push(slot);
        self.live_count += 1;
    }

    /// Removes a single entry by key if present.
    pub fn remove(&mut self, key: &VectorEntryKey) -> bool {
        let Some(slot) = self.key_to_slot.remove(key) else {
            return false;
        };
        self.detach_slot(slot, true);
        true
    }

    /// Purges every entry belonging to `blob_id`. Returns the number of removed vectors.
    pub fn remove_blob(&mut self, blob_id: &BlobId) -> usize {
        let Some(slots) = self.blob_to_slots.remove(blob_id) else {
            return 0;
        };
        let mut removed = 0usize;
        for slot in slots {
            if let Some(entry) = self.entries[slot].as_ref()
                && entry.key.blob_id == *blob_id
            {
                let key = entry.key;
                self.key_to_slot.remove(&key);
                self.detach_slot(slot, false);
                removed += 1;
            }
        }
        removed
    }

    /// Queries the top `top_k` entries by positive cosine similarity (exact dot product over
    /// unit-normalized vectors).
    pub fn query(&self, unit_query: &[f32], top_k: usize) -> Vec<(VectorEntryKey, f32)> {
        self.query_with_stats(unit_query, top_k).0
    }

    /// Queries the index and returns both ranked hits and retrieval telemetry.
    pub fn query_with_stats(
        &self,
        unit_query: &[f32],
        top_k: usize,
    ) -> (Vec<(VectorEntryKey, f32)>, VectorQueryStats) {
        let mut stats = VectorQueryStats {
            live_vectors: self.live_count,
            candidates_scored: 0,
            used_brute_force: self.live_count < BRUTE_FORCE_THRESHOLD,
        };
        if unit_query.len() != self.dims || self.live_count == 0 || top_k == 0 {
            return (Vec::new(), stats);
        }

        let mut scored = Vec::new();
        if self.live_count < BRUTE_FORCE_THRESHOLD {
            for entry in self.entries.iter().flatten() {
                stats.candidates_scored += 1;
                let sim = dot_product(unit_query, &entry.vec);
                if sim > 0.0 {
                    scored.push((entry.key, sim));
                }
            }
        } else {
            let mut visited = vec![false; self.entries.len()];
            let mut candidates = Vec::new();
            let mut table_hashes = [0u32; NUM_TABLES];
            let mut table_margins = [[(0.0f32, 0usize); NUM_BITS]; NUM_TABLES];

            for table_idx in 0..NUM_TABLES {
                let mut hash = 0u32;
                let margins = &mut table_margins[table_idx];
                for (bit_idx, margin_slot) in margins.iter_mut().enumerate() {
                    let plane = self.plane_slice(table_idx, bit_idx);
                    let proj = dot_product(unit_query, plane);
                    if proj >= 0.0 {
                        hash |= 1u32 << bit_idx;
                    }
                    *margin_slot = (proj.abs(), bit_idx);
                }
                table_hashes[table_idx] = hash;

                // Exact bucket probe first.
                collect_bucket_candidates(
                    &self.tables[table_idx],
                    hash,
                    &mut visited,
                    &mut candidates,
                );

                // Multi-probe: flip the closest hyperplane boundaries first.
                margins.sort_by(|a, b| a.0.total_cmp(&b.0));
                for &(_, bit_idx) in margins.iter().take(MAX_ONE_BIT_PROBES) {
                    collect_bucket_candidates(
                        &self.tables[table_idx],
                        hash ^ (1u32 << bit_idx),
                        &mut visited,
                        &mut candidates,
                    );
                }
            }

            // If a query falls into unusually sparse buckets, add top 2-bit flip pairs.
            let min_candidates = top_k.saturating_mul(8).min(self.live_count);
            if candidates.len() < min_candidates && NUM_BITS >= 3 {
                for table_idx in 0..NUM_TABLES {
                    let hash = table_hashes[table_idx];
                    let margins = &table_margins[table_idx];
                    let b0 = margins[0].1;
                    let b1 = margins[1].1;
                    let b2 = margins[2].1;
                    for pair in [(b0, b1), (b0, b2), (b1, b2)] {
                        collect_bucket_candidates(
                            &self.tables[table_idx],
                            hash ^ (1u32 << pair.0) ^ (1u32 << pair.1),
                            &mut visited,
                            &mut candidates,
                        );
                    }
                }
            }

            scored.reserve(candidates.len());
            for slot in candidates {
                if let Some(entry) = self.entries[slot].as_ref() {
                    stats.candidates_scored += 1;
                    let sim = dot_product(unit_query, &entry.vec);
                    if sim > 0.0 {
                        scored.push((entry.key, sim));
                    }
                }
            }
        }

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.turn_seq.cmp(&b.0.turn_seq))
                .then_with(|| a.0.atom_id.0.cmp(&b.0.atom_id.0))
        });
        scored.truncate(top_k);
        (scored, stats)
    }

    fn detach_slot(&mut self, slot: usize, cleanup_blob_map: bool) {
        let Some(entry) = self.entries[slot].take() else {
            return;
        };
        let slot_u32 = u32::try_from(slot).unwrap_or(u32::MAX);
        for (t, &h) in entry.hashes.iter().enumerate() {
            if let Some(bucket) = self.tables[t].get_mut(&h) {
                if let Some(pos) = bucket.iter().position(|&v| v == slot_u32) {
                    bucket.swap_remove(pos);
                }
                if bucket.is_empty() {
                    self.tables[t].remove(&h);
                }
            }
        }
        if cleanup_blob_map && let Some(list) = self.blob_to_slots.get_mut(&entry.key.blob_id) {
            if let Some(pos) = list.iter().position(|&s| s == slot) {
                list.swap_remove(pos);
            }
            if list.is_empty() {
                self.blob_to_slots.remove(&entry.key.blob_id);
            }
        }
        self.free_slots.push(slot);
        self.live_count = self.live_count.saturating_sub(1);
    }

    fn compute_hashes(&self, unit_vec: &[f32]) -> [u32; NUM_TABLES] {
        let mut out = [0u32; NUM_TABLES];
        for (table_idx, slot) in out.iter_mut().enumerate() {
            let mut hash = 0u32;
            for bit_idx in 0..NUM_BITS {
                if dot_product(unit_vec, self.plane_slice(table_idx, bit_idx)) >= 0.0 {
                    hash |= 1u32 << bit_idx;
                }
            }
            *slot = hash;
        }
        out
    }

    #[inline]
    fn plane_slice(&self, table_idx: usize, bit_idx: usize) -> &[f32] {
        let start = (table_idx * NUM_BITS + bit_idx) * self.dims;
        &self.planes[start..start + self.dims]
    }
}

#[inline]
fn collect_bucket_candidates(
    table: &HashMap<u32, Vec<u32>>,
    hash: u32,
    visited: &mut [bool],
    candidates: &mut Vec<usize>,
) {
    let Some(bucket) = table.get(&hash) else {
        return;
    };
    for &slot_u32 in bucket {
        let slot = slot_u32 as usize;
        if slot < visited.len() && !visited[slot] {
            visited[slot] = true;
            candidates.push(slot);
        }
    }
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Generates deterministic isotropic Gaussian hyperplanes via SplitMix64 + Box-Muller.
fn generate_hyperplanes(dims: usize) -> Vec<f32> {
    let total_planes = NUM_TABLES * NUM_BITS;
    let mut planes = Vec::with_capacity(total_planes * dims);
    if dims == 0 {
        return planes;
    }

    let mut state = 0xC11A_5EED_2026_0401u64 ^ ((dims as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let next_u01 = |s: &mut u64| -> f64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map to (0, 1) strictly avoiding 0 for ln().
        ((z >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    };

    for _ in 0..total_planes {
        let start = planes.len();
        let mut d = 0usize;
        while d < dims {
            let u1 = next_u01(&mut state).max(1e-12);
            let u2 = next_u01(&mut state);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            planes.push((r * theta.cos()) as f32);
            d += 1;
            if d < dims {
                planes.push((r * theta.sin()) as f32);
                d += 1;
            }
        }
        let plane = &mut planes[start..start + dims];
        let norm_sq: f32 = plane.iter().map(|&x| x * x).sum();
        if norm_sq > 1e-12 {
            let inv = 1.0 / norm_sq.sqrt();
            for x in plane.iter_mut() {
                *x *= inv;
            }
        }
    }
    planes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec_from_seed(seed: u64, dims: usize) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x517C_C1B7_2722_0A95);
        let mut out = Vec::with_capacity(dims);
        for _ in 0..dims {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            out.push((((z >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0);
        }
        let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut out {
            *x /= norm;
        }
        out
    }

    #[test]
    fn brute_force_under_threshold_and_remove_blob_consistency() {
        let mut idx = BranchVectorIndex::new(8);
        let b1 = BlobId([1u8; 32]);
        let b2 = BlobId([2u8; 32]);
        let k1 = VectorEntryKey {
            turn_seq: 1,
            blob_id: b1,
            atom_id: AtomId(1),
        };
        let k2 = VectorEntryKey {
            turn_seq: 2,
            blob_id: b2,
            atom_id: AtomId(1),
        };
        idx.upsert(k1, unit_vec_from_seed(1, 8));
        idx.upsert(k2, unit_vec_from_seed(2, 8));
        let (hits, stats) = idx.query_with_stats(&unit_vec_from_seed(1, 8), 5);
        assert!(stats.used_brute_force);
        assert_eq!(hits[0].0, k1);
        assert_eq!(idx.remove_blob(&b1), 1);
        assert_eq!(idx.len(), 1);
        let hits_after = idx.query(&unit_vec_from_seed(1, 8), 5);
        assert!(hits_after.iter().all(|(k, _)| k.blob_id != b1));
    }

    #[test]
    fn ann_uses_bucketed_multiprobe_above_threshold() {
        let dims = 32;
        let mut idx = BranchVectorIndex::new(dims);
        for i in 0..600u64 {
            let mut b = [0u8; 32];
            b[..8].copy_from_slice(&i.to_le_bytes());
            idx.upsert(
                VectorEntryKey {
                    turn_seq: i + 1,
                    blob_id: BlobId(b),
                    atom_id: AtomId(1),
                },
                unit_vec_from_seed(i + 100, dims),
            );
        }
        let q = unit_vec_from_seed(142, dims);
        let (hits, stats) = idx.query_with_stats(&q, 10);
        assert!(!stats.used_brute_force);
        assert!(stats.candidates_scored < stats.live_vectors);
        assert_eq!(hits[0].0.turn_seq, 43);
    }
}
