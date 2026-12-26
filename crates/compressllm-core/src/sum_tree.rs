use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::{EntityId, SensitivityTier, TrustMask};
use crate::error::KernelError;
use crate::piece::Piece;
use crate::token::{TokenEstimate, TokenEstimator};
use crate::types::{LsmLevel, RootHash};
use crate::wire::{
    CanonicalDecode, CanonicalDecoder, CanonicalEncode, CanonicalEncoder, TenantKey, hash_node,
    hash_root,
};

const FANOUT: usize = 8;

/// Tokenizer-independent canonical monoidal summary stored on every internal `SumTree` node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeSummary {
    pub byte_len: u64,
    pub line_count: u64,
    pub piece_count: u32,
    pub min_ts: u64,
    pub max_ts: u64,
    pub max_level: LsmLevel,
    pub trust_mask: TrustMask,
    pub max_sensitivity: SensitivityTier,
    pub entity_bloom: u128,
    pub constraint_count: u32,
    pub subtree_hash: [u8; 32],
}

impl NodeSummary {
    pub fn empty(tenant: &TenantKey) -> Self {
        let mut enc = CanonicalEncoder::with_version();
        enc.write_u8(0); // empty summary
        Self {
            byte_len: 0,
            line_count: 0,
            piece_count: 0,
            min_ts: u64::MAX,
            max_ts: 0,
            max_level: LsmLevel::L0,
            trust_mask: TrustMask::EMPTY,
            max_sensitivity: SensitivityTier::Public,
            entity_bloom: 0,
            constraint_count: 0,
            subtree_hash: hash_node(tenant, &enc.finish()),
        }
    }

    pub fn from_piece(tenant: &TenantKey, piece: &Piece) -> Self {
        let (min_ts, max_ts) = piece.time_range();
        let mut bloom = 0u128;
        for entity in piece.entities() {
            bloom |= entity.bloom_bit();
        }
        let constraint_count = u32::from(matches!(piece, Piece::PinnedConstraint(_)));
        let byte_len = piece.byte_len();
        let line_count = piece.line_count();
        let max_level = piece.level();
        let trust_mask = piece.trust_mask();
        let max_sensitivity = piece.sensitivity();

        let mut enc = CanonicalEncoder::with_version();
        enc.write_u8(1); // leaf piece summary
        piece.id().encode_canonical(&mut enc);
        enc.write_u64(byte_len);
        enc.write_u64(line_count);
        enc.write_u64(min_ts);
        enc.write_u64(max_ts);
        max_level.encode_canonical(&mut enc);
        trust_mask.encode_canonical(&mut enc);
        max_sensitivity.encode_canonical(&mut enc);
        enc.write_u64((bloom >> 64) as u64);
        enc.write_u64(bloom as u64);
        enc.write_u32(constraint_count);

        Self {
            byte_len,
            line_count,
            piece_count: 1,
            min_ts,
            max_ts,
            max_level,
            trust_mask,
            max_sensitivity,
            entity_bloom: bloom,
            constraint_count,
            subtree_hash: hash_node(tenant, &enc.finish()),
        }
    }

    pub fn combine_children(tenant: &TenantKey, children: &[&NodeSummary]) -> Self {
        if children.is_empty() {
            return Self::empty(tenant);
        }
        let mut byte_len = 0u64;
        let mut line_count = 0u64;
        let mut piece_count = 0u32;
        let mut min_ts = u64::MAX;
        let mut max_ts = 0u64;
        let mut max_level = LsmLevel::L0;
        let mut trust_mask = TrustMask::EMPTY;
        let mut max_sensitivity = SensitivityTier::Public;
        let mut entity_bloom = 0u128;
        let mut constraint_count = 0u32;

        let mut enc = CanonicalEncoder::with_version();
        enc.write_u8(2); // internal node summary
        enc.write_u32(u32::try_from(children.len()).unwrap_or(u32::MAX));

        for child in children {
            byte_len = byte_len.saturating_add(child.byte_len);
            line_count = line_count.saturating_add(child.line_count);
            piece_count = piece_count.saturating_add(child.piece_count);
            if child.piece_count > 0 {
                min_ts = min_ts.min(child.min_ts);
                max_ts = max_ts.max(child.max_ts);
            }
            max_level = max_level.max(child.max_level);
            trust_mask = trust_mask.union(child.trust_mask);
            max_sensitivity = max_sensitivity.join(child.max_sensitivity);
            entity_bloom |= child.entity_bloom;
            constraint_count = constraint_count.saturating_add(child.constraint_count);
            enc.write_fixed(&child.subtree_hash);
        }

        Self {
            byte_len,
            line_count,
            piece_count,
            min_ts,
            max_ts,
            max_level,
            trust_mask,
            max_sensitivity,
            entity_bloom,
            constraint_count,
            subtree_hash: hash_node(tenant, &enc.finish()),
        }
    }
}

impl CanonicalEncode for NodeSummary {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.byte_len);
        enc.write_u64(self.line_count);
        enc.write_u32(self.piece_count);
        enc.write_u64(self.min_ts);
        enc.write_u64(self.max_ts);
        self.max_level.encode_canonical(enc);
        self.trust_mask.encode_canonical(enc);
        self.max_sensitivity.encode_canonical(enc);
        enc.write_u64((self.entity_bloom >> 64) as u64);
        enc.write_u64(self.entity_bloom as u64);
        enc.write_u32(self.constraint_count);
        enc.write_fixed(&self.subtree_hash);
    }
}

impl CanonicalDecode for NodeSummary {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        let byte_len = dec.read_u64()?;
        let line_count = dec.read_u64()?;
        let piece_count = dec.read_u32()?;
        let min_ts = dec.read_u64()?;
        let max_ts = dec.read_u64()?;
        let max_level = LsmLevel::decode_canonical(dec)?;
        let trust_mask = TrustMask::decode_canonical(dec)?;
        let max_sensitivity = SensitivityTier::decode_canonical(dec)?;
        let bloom_hi = u128::from(dec.read_u64()?);
        let bloom_lo = u128::from(dec.read_u64()?);
        let constraint_count = dec.read_u32()?;
        let subtree_hash = dec.read_fixed::<32>()?;
        Ok(Self {
            byte_len,
            line_count,
            piece_count,
            min_ts,
            max_ts,
            max_level,
            trust_mask,
            max_sensitivity,
            entity_bloom: (bloom_hi << 64) | bloom_lo,
            constraint_count,
            subtree_hash,
        })
    }
}

/// Derived, lazily memoized token index entry keyed by `(subtree_hash, estimator_id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenIndexEntry {
    pub estimated_tokens: u64,
    pub worst_case_upper_bound: u64,
}

#[derive(Clone, Debug, Default)]
pub struct TokenIndex {
    entries: BTreeMap<([u8; 32], String), TokenIndexEntry>,
}

impl TokenIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node_tokens(&mut self, node: &Node, estimator: &dyn TokenEstimator) -> TokenEstimate {
        let hash = node.summary().subtree_hash;
        let key = (hash, estimator.id().to_owned());
        if let Some(cached) = self.entries.get(&key) {
            return TokenEstimate {
                estimated: cached.estimated_tokens,
                worst_case_upper_bound: cached.worst_case_upper_bound,
            };
        }

        let est = match node {
            Node::Leaf { piece, .. } => estimator.estimate(&piece.render_text()),
            Node::Internal { children, .. } => {
                let mut total_est = 0u64;
                let mut total_wc = 0u64;
                for child in children {
                    let c = self.node_tokens(child, estimator);
                    total_est = total_est.saturating_add(c.estimated);
                    total_wc = total_wc.saturating_add(c.worst_case_upper_bound);
                }
                TokenEstimate {
                    estimated: total_est,
                    worst_case_upper_bound: total_wc,
                }
            }
        };

        // Path copying makes old root hashes unreachable on every append.
        // Bound the disposable cache independently of the lifetime of a session.
        if self.entries.len() >= 65_536 {
            self.entries.clear();
        }
        self.entries.insert(
            key,
            TokenIndexEntry {
                estimated_tokens: est.estimated,
                worst_case_upper_bound: est.worst_case_upper_bound,
            },
        );
        est
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Clone, Debug)]
pub enum Node {
    Leaf {
        piece: Box<Piece>,
        summary: NodeSummary,
    },
    Internal {
        height: u8,
        children: SmallVec<Arc<Node>, FANOUT>,
        summary: NodeSummary,
    },
}

impl Node {
    pub fn summary(&self) -> &NodeSummary {
        match self {
            Self::Leaf { summary, .. } | Self::Internal { summary, .. } => summary,
        }
    }

    fn height(&self) -> u8 {
        match self {
            Self::Leaf { .. } => 0,
            Self::Internal { height, .. } => *height,
        }
    }

    fn leaf(tenant: &TenantKey, piece: Piece) -> Arc<Node> {
        let summary = NodeSummary::from_piece(tenant, &piece);
        Arc::new(Node::Leaf {
            piece: Box::new(piece),
            summary,
        })
    }

    fn internal(
        tenant: &TenantKey,
        height: u8,
        children: SmallVec<Arc<Node>, FANOUT>,
    ) -> Arc<Node> {
        let child_summaries: Vec<&NodeSummary> = children.iter().map(|c| c.summary()).collect();
        let summary = NodeSummary::combine_children(tenant, &child_summaries);
        Arc::new(Node::Internal {
            height,
            children,
            summary,
        })
    }
}

/// Persistent copy-on-write B+ Merkle Piece-Tree.
#[derive(Clone, Debug)]
pub struct SumTree {
    tenant: TenantKey,
    root: Option<Arc<Node>>,
    empty_summary: NodeSummary,
    ordered_root: OnceLock<RootHash>,
}

impl SumTree {
    pub fn new(tenant: TenantKey) -> Self {
        let empty_summary = NodeSummary::empty(&tenant);
        Self {
            tenant,
            root: None,
            empty_summary,
            ordered_root: OnceLock::new(),
        }
    }

    pub fn from_pieces(tenant: TenantKey, pieces: impl IntoIterator<Item = Piece>) -> Self {
        let mut nodes: Vec<Arc<Node>> =
            pieces.into_iter().map(|p| Node::leaf(&tenant, p)).collect();
        if nodes.is_empty() {
            return Self::new(tenant);
        }
        let mut height = 1u8;
        while nodes.len() > 1 {
            let mut next_level = Vec::with_capacity(nodes.len().div_ceil(FANOUT));
            for chunk in nodes.chunks(FANOUT) {
                let children: SmallVec<Arc<Node>, FANOUT> = chunk.iter().cloned().collect();
                next_level.push(Node::internal(&tenant, height, children));
            }
            nodes = next_level;
            height = height.saturating_add(1);
        }
        let empty_summary = NodeSummary::empty(&tenant);
        Self {
            tenant,
            root: nodes.into_iter().next(),
            empty_summary,
            ordered_root: OnceLock::new(),
        }
    }

    pub fn tenant(&self) -> &TenantKey {
        &self.tenant
    }

    pub fn len(&self) -> usize {
        self.summary().piece_count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    pub fn summary(&self) -> &NodeSummary {
        self.root
            .as_ref()
            .map_or(&self.empty_summary, |r| r.summary())
    }

    fn with_root(&self, root: Option<Arc<Node>>) -> Self {
        Self {
            tenant: self.tenant.clone(),
            root,
            empty_summary: self.empty_summary.clone(),
            ordered_root: OnceLock::new(),
        }
    }

    /// Stable across snapshot packing, splits and concatenation. Internal node
    /// hashes still describe tree shape for the token cache. Scan cached leaf
    /// hashes once per immutable tree, then reuse the result.
    pub fn root_hash(&self) -> RootHash {
        fn append(node: &Node, enc: &mut CanonicalEncoder) {
            match node {
                Node::Leaf { summary, .. } => enc.write_fixed(&summary.subtree_hash),
                Node::Internal { children, .. } => {
                    for child in children {
                        append(child, enc);
                    }
                }
            }
        }
        *self.ordered_root.get_or_init(|| {
            let mut enc = CanonicalEncoder::with_version();
            enc.write_str("ordered piece leaves");
            enc.write_u64(self.len() as u64);
            if let Some(node) = &self.root {
                append(node, &mut enc);
            }
            hash_root(&self.tenant, &enc.finish())
        })
    }

    pub fn total_tokens(
        &self,
        estimator: &dyn TokenEstimator,
        token_index: &mut TokenIndex,
    ) -> TokenEstimate {
        match &self.root {
            None => TokenEstimate::ZERO,
            Some(node) => token_index.node_tokens(node, estimator),
        }
    }

    /// Smallest prefix covering the requested token mass. Descend only the
    /// boundary path, skipping whole cached subtrees to the left.
    pub(crate) fn prefix_covering_tokens(
        &self,
        mut target: u64,
        estimator: &dyn TokenEstimator,
        index: &mut TokenIndex,
    ) -> usize {
        let Some(mut node) = self.root.as_deref() else {
            return 0;
        };
        if target == 0 {
            return 0;
        }
        let mut count = 0;
        while let Node::Internal { children, .. } = node {
            let mut next = None;
            for child in children {
                let tokens = index.node_tokens(child, estimator).estimated;
                if tokens >= target {
                    next = Some(child.as_ref());
                    break;
                }
                target -= tokens;
                count += child.summary().piece_count as usize;
            }
            let Some(child) = next else { return count };
            node = child;
        }
        count + 1
    }

    pub fn push_back(&self, piece: Piece) -> Self {
        let other = self.with_root(Some(Node::leaf(&self.tenant, piece)));
        self.concat(&other)
    }

    pub fn get(&self, index: usize) -> Option<&Piece> {
        let mut cur = self.root.as_deref()?;
        let mut rem = index;
        loop {
            match cur {
                Node::Leaf { piece, .. } => {
                    return if rem == 0 { Some(piece.as_ref()) } else { None };
                }
                Node::Internal { children, .. } => {
                    let mut found = None;
                    for child in children {
                        let cnt = child.summary().piece_count as usize;
                        if rem < cnt {
                            found = Some(child.as_ref());
                            break;
                        }
                        rem -= cnt;
                    }
                    cur = found?;
                }
            }
        }
    }

    /// Iterates pieces left to right without copying them.
    pub fn iter(&self) -> impl Iterator<Item = &Piece> + '_ {
        self.walk(false)
    }

    /// Walk the newest leaves first so prompt assembly can stop once the window is full.
    pub(crate) fn iter_rev(&self) -> impl Iterator<Item = &Piece> + '_ {
        self.walk(true)
    }

    fn walk(&self, reverse: bool) -> impl Iterator<Item = &Piece> + '_ {
        let mut stack: Vec<&Node> = self.root.as_deref().into_iter().collect();
        std::iter::from_fn(move || {
            while let Some(node) = stack.pop() {
                match node {
                    Node::Leaf { piece, .. } => return Some(piece.as_ref()),
                    Node::Internal { children, .. } => {
                        if reverse {
                            stack.extend(children.iter().map(|c| c.as_ref()));
                        } else {
                            stack.extend(children.iter().rev().map(|c| c.as_ref()));
                        }
                    }
                }
            }
            None
        })
    }

    pub fn to_vec(&self) -> Vec<Piece> {
        let mut out = Vec::with_capacity(self.len());
        if let Some(root) = &self.root {
            collect_leaves(root, &mut out);
        }
        out
    }

    /// Concatenates two `SumTree`s in `O(log N)` using persistent copy-on-write path copying.
    pub fn concat(&self, other: &Self) -> Self {
        match (&self.root, &other.root) {
            (None, _) => other.clone(),
            (_, None) => self.clone(),
            (Some(l), Some(r)) => {
                let merged = merge_nodes(&self.tenant, l, r);
                let new_root = if merged.len() == 1 {
                    merged.into_iter().next()
                } else {
                    let h = merged[0].height().saturating_add(1);
                    Some(Node::internal(&self.tenant, h, SmallVec::from_vec(merged)))
                };
                self.with_root(new_root)
            }
        }
    }

    /// Splits this tree at `index` into `(left[0..index], right[index..len])` in `O(log N)`.
    pub fn split_at(&self, index: usize) -> (Self, Self) {
        let total = self.len();
        if index == 0 {
            return (Self::new(self.tenant.clone()), self.clone());
        }
        if index >= total {
            return (self.clone(), Self::new(self.tenant.clone()));
        }
        let Some(root) = &self.root else {
            return (
                Self::new(self.tenant.clone()),
                Self::new(self.tenant.clone()),
            );
        };
        let (l_root, r_root) = split_node(&self.tenant, root, index);
        (self.with_root(l_root), self.with_root(r_root))
    }

    /// Replaces the oldest `count` pieces with `replacement` in `O(log N)`.
    pub fn replace_prefix(
        &self,
        count: usize,
        replacement: impl IntoIterator<Item = Piece>,
    ) -> Result<Self, KernelError> {
        if count > self.len() {
            return Err(KernelError::InvalidRebaseLineage(format!(
                "cannot replace prefix of {count} pieces from tree of length {}",
                self.len()
            )));
        }
        let (_, tail) = self.split_at(count);
        let head = Self::from_pieces(self.tenant.clone(), replacement);
        Ok(head.concat(&tail))
    }

    /// Bloom-pruned traversal returning all pieces whose entity list may contain `entity`.
    pub fn iter_matching_entity(&self, entity: &EntityId) -> Vec<&Piece> {
        let mask = entity.bloom_bit();
        let mut out = Vec::new();
        if let Some(root) = &self.root {
            collect_matching_entity(root, entity, mask, &mut out);
        }
        out
    }

    /// `O(log N)` token-budgeted slice starting at `offset_tokens` up to `max_tokens`.
    pub fn slice_by_tokens(
        &self,
        offset_tokens: u64,
        max_tokens: u64,
        estimator: &dyn TokenEstimator,
        token_index: &mut TokenIndex,
    ) -> Vec<&Piece> {
        let mut out = Vec::new();
        if max_tokens == 0 {
            return out;
        }
        if let Some(root) = &self.root {
            let mut cursor = offset_tokens;
            let mut remaining = max_tokens;
            collect_token_slice(
                root,
                &mut cursor,
                &mut remaining,
                estimator,
                token_index,
                &mut out,
            );
        }
        out
    }
}

fn merge_nodes(tenant: &TenantKey, left: &Arc<Node>, right: &Arc<Node>) -> Vec<Arc<Node>> {
    match left.height().cmp(&right.height()) {
        std::cmp::Ordering::Equal => {
            if let (
                Node::Internal {
                    height,
                    children: lc,
                    ..
                },
                Node::Internal { children: rc, .. },
            ) = (left.as_ref(), right.as_ref())
            {
                let combined: Vec<Arc<Node>> = lc.iter().chain(rc.iter()).cloned().collect();
                if combined.len() <= FANOUT {
                    vec![Node::internal(
                        tenant,
                        *height,
                        SmallVec::from_vec(combined),
                    )]
                } else {
                    let mid = combined.len() / 2;
                    vec![
                        Node::internal(
                            tenant,
                            *height,
                            SmallVec::from_vec(combined[..mid].to_vec()),
                        ),
                        Node::internal(
                            tenant,
                            *height,
                            SmallVec::from_vec(combined[mid..].to_vec()),
                        ),
                    ]
                }
            } else {
                vec![Arc::clone(left), Arc::clone(right)]
            }
        }
        std::cmp::Ordering::Greater => {
            if let Node::Internal {
                height, children, ..
            } = left.as_ref()
            {
                let last_idx = children.len() - 1;
                let merged_tail = merge_nodes(tenant, &children[last_idx], right);
                let mut all: Vec<Arc<Node>> = children[..last_idx].to_vec();
                all.extend(merged_tail);
                pack_internal(tenant, *height, all)
            } else {
                vec![Arc::clone(left), Arc::clone(right)]
            }
        }
        std::cmp::Ordering::Less => {
            if let Node::Internal {
                height, children, ..
            } = right.as_ref()
            {
                let merged_head = merge_nodes(tenant, left, &children[0]);
                let mut all = merged_head;
                all.extend(children[1..].iter().cloned());
                pack_internal(tenant, *height, all)
            } else {
                vec![Arc::clone(left), Arc::clone(right)]
            }
        }
    }
}

fn pack_internal(tenant: &TenantKey, height: u8, children: Vec<Arc<Node>>) -> Vec<Arc<Node>> {
    if children.len() <= FANOUT {
        vec![Node::internal(tenant, height, SmallVec::from_vec(children))]
    } else {
        children
            .chunks(FANOUT.div_ceil(2).max(2))
            .map(|c| Node::internal(tenant, height, c.iter().cloned().collect()))
            .collect()
    }
}

fn split_node(
    tenant: &TenantKey,
    node: &Arc<Node>,
    index: usize,
) -> (Option<Arc<Node>>, Option<Arc<Node>>) {
    if index == 0 {
        return (None, Some(Arc::clone(node)));
    }
    let total = node.summary().piece_count as usize;
    if index >= total {
        return (Some(Arc::clone(node)), None);
    }

    match node.as_ref() {
        Node::Leaf { .. } => {
            if index == 0 {
                (None, Some(Arc::clone(node)))
            } else {
                (Some(Arc::clone(node)), None)
            }
        }
        Node::Internal { children, .. } => {
            let mut rem = index;
            let mut left_tree = SumTree::new(tenant.clone());
            let mut right_tree = SumTree::new(tenant.clone());

            for child in children {
                let cnt = child.summary().piece_count as usize;
                if rem == 0 {
                    right_tree = right_tree.concat(&right_tree.with_root(Some(Arc::clone(child))));
                } else if rem >= cnt {
                    rem -= cnt;
                    left_tree = left_tree.concat(&left_tree.with_root(Some(Arc::clone(child))));
                } else {
                    let (cl, cr) = split_node(tenant, child, rem);
                    rem = 0;
                    left_tree = left_tree.concat(&left_tree.with_root(cl));
                    right_tree = right_tree.concat(&right_tree.with_root(cr));
                }
            }
            (left_tree.root, right_tree.root)
        }
    }
}

fn collect_leaves(node: &Node, out: &mut Vec<Piece>) {
    match node {
        Node::Leaf { piece, .. } => out.push(piece.as_ref().clone()),
        Node::Internal { children, .. } => {
            for child in children {
                collect_leaves(child, out);
            }
        }
    }
}

fn collect_matching_entity<'a>(
    node: &'a Node,
    entity: &EntityId,
    mask: u128,
    out: &mut Vec<&'a Piece>,
) {
    if (node.summary().entity_bloom & mask) != mask {
        return;
    }
    match node {
        Node::Leaf { piece, .. } => {
            if piece.entities().iter().any(|e| e == entity) {
                out.push(piece.as_ref());
            }
        }
        Node::Internal { children, .. } => {
            for child in children {
                collect_matching_entity(child, entity, mask, out);
            }
        }
    }
}

fn collect_token_slice<'a>(
    node: &'a Node,
    skip_tokens: &mut u64,
    remaining_tokens: &mut u64,
    estimator: &dyn TokenEstimator,
    token_index: &mut TokenIndex,
    out: &mut Vec<&'a Piece>,
) {
    if *remaining_tokens == 0 {
        return;
    }
    let node_est = token_index.node_tokens(node, estimator).estimated;
    if *skip_tokens >= node_est {
        *skip_tokens -= node_est;
        return;
    }

    match node {
        Node::Leaf { piece, .. } => {
            *skip_tokens = 0;
            if *remaining_tokens >= node_est || out.is_empty() {
                *remaining_tokens = remaining_tokens.saturating_sub(node_est);
                out.push(piece.as_ref());
            } else {
                *remaining_tokens = 0;
            }
        }
        Node::Internal { children, .. } => {
            for child in children {
                collect_token_slice(
                    child,
                    skip_tokens,
                    remaining_tokens,
                    estimator,
                    token_index,
                    out,
                );
                if *remaining_tokens == 0 {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::SensitivityTier;
    use crate::piece::VerbatimPiece;
    use crate::token::DefaultHeuristicEstimator;
    use crate::types::{BlobId, BlobKind, SourceSpan, TurnRole};

    fn make_piece(tenant: &TenantKey, seq: u64, text: &str, entity: Option<&str>) -> Piece {
        let mut entities = SmallVec::new();
        if let Some(e) = entity {
            entities.push(EntityId::Resource(e.to_string()));
        }
        Piece::Verbatim(VerbatimPiece::new(
            tenant,
            seq,
            seq * 100,
            TurnRole::User,
            crate::algebra::AuthorityTier::User,
            SensitivityTier::Internal,
            SourceSpan::new(BlobId([seq as u8; 32]), 0..text.len() as u64, 1..2, None).unwrap(),
            BlobKind::TurnText,
            None,
            entities,
            text,
        ))
    }

    #[test]
    fn token_prefix_stops_at_the_boundary_inside_a_skewed_tree() {
        let tenant = TenantKey::from_bytes([8; 32]);
        let mut tree = SumTree::new(tenant.clone());
        let mut costs = Vec::new();
        for i in 0..90 {
            let size = if i == 20 { 4000 } else { i + 1 };
            tree = tree.push_back(make_piece(&tenant, i as u64, &"x".repeat(size), None));
            costs.push(size as u64);
        }
        let estimator = crate::token::CharDivEstimator::new("one", 1);
        let mut index = TokenIndex::new();
        let mut total = 0;
        for (i, cost) in costs.into_iter().enumerate() {
            for target in [total + 1, total + cost] {
                assert_eq!(
                    tree.prefix_covering_tokens(target, &estimator, &mut index),
                    i + 1
                );
            }
            total += cost;
        }
    }

    #[test]
    fn ordered_root_survives_repacking_but_tracks_edits() {
        let tenant = TenantKey::from_bytes([5; 32]);
        let mut tree = SumTree::new(tenant.clone());
        for i in 1..=100 {
            let old = tree.root_hash();
            tree = tree.push_back(make_piece(&tenant, i, "step", None));
            assert_ne!(old, tree.root_hash());
            assert_eq!(
                tree.root_hash(),
                SumTree::from_pieces(tenant.clone(), tree.to_vec()).root_hash()
            );
        }
        for i in [1, 8, 37, 64, 99] {
            let (a, b) = tree.split_at(i);
            assert_eq!(a.concat(&b).root_hash(), tree.root_hash());
            assert_ne!(b.concat(&a).root_hash(), tree.root_hash());
        }
    }

    #[test]
    fn iter_matches_to_vec_in_order() {
        let tenant = TenantKey::from_bytes([3u8; 32]);
        let mut tree = SumTree::new(tenant.clone());
        for i in 0..200u64 {
            tree = tree.push_back(make_piece(&tenant, i, &format!("turn {i}"), None));
        }
        let by_iter: Vec<crate::types::PieceId> = tree.iter().map(|p| p.id()).collect();
        let by_vec: Vec<crate::types::PieceId> = tree.to_vec().iter().map(|p| p.id()).collect();
        assert_eq!(by_iter.len(), 200);
        assert_eq!(by_iter, by_vec);
    }

    #[test]
    fn sum_tree_split_concat_and_entity_bloom_work() {
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let mut tree = SumTree::new(tenant.clone());
        for i in 0..35u64 {
            let ent = if i % 7 == 0 {
                Some("file://auth.rs")
            } else {
                None
            };
            tree = tree.push_back(make_piece(
                &tenant,
                i,
                &format!("turn {i} payload text"),
                ent,
            ));
        }
        assert_eq!(tree.len(), 35);
        assert_eq!(tree.to_vec().len(), 35);

        let auth_hits = tree.iter_matching_entity(&EntityId::Resource("file://auth.rs".into()));
        assert_eq!(auth_hits.len(), 5);

        let (left, right) = tree.split_at(12);
        assert_eq!(left.len(), 12);
        assert_eq!(right.len(), 23);
        let rejoined = left.concat(&right);
        assert_eq!(rejoined.len(), 35);
        assert_eq!(rejoined.to_vec(), tree.to_vec());

        let mut idx = TokenIndex::new();
        let slice = tree.slice_by_tokens(15, 40, &DefaultHeuristicEstimator, &mut idx);
        assert!(!slice.is_empty());
    }
}
