//! Host-owned operation history. A commit identifies one occurrence. A blob
//! identifies content and can be shared by any number of occurrences.
use super::*;
use std::collections::VecDeque;
use std::sync::Arc;

/// Session-local compare-and-swap token. Zero denotes the empty main branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommitHead {
    pub branch: BranchId,
    pub id: u64,
}

/// Exact state of an unpositioned replacement anchor at one checked head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AnchorMatch {
    MissingFile,
    Missing,
    Ambiguous,
    Unique { offset: u64 },
}

/// Paths are opaque workspace keys. No operation performs filesystem I/O.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum FileEdit {
    Create {
        path: String,
        text: String,
    },
    /// Byte offset in the state immediately before this operation.
    Replace {
        path: String,
        offset: u64,
        old: String,
        new: String,
    },
    Delete {
        path: String,
        old: String,
    },
    Rename {
        from: String,
        to: String,
    },
}

/// Trusted, already scrubbed receipt. A merge is the explicit resolution
/// against the target (first parent). An empty merge keeps the target files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditBatch {
    pub expected: CommitHead,
    pub merge: Option<CommitHead>,
    /// Host-assigned invocation ID, unique within the target branch.
    pub operation: u64,
    pub sensitivity: SensitivityTier,
    pub edits: Vec<FileEdit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CommitKind {
    Turn {
        blob: BlobId,
        role: TurnRole,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
    },
    Pin {
        blob: BlobId,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
    },
    Fork {
        source: BranchId,
    },
    Merge {
        source: CommitHead,
    },
    Edits {
        blob: BlobId,
        operation: u64,
        sensitivity: SensitivityTier,
        merge: Option<CommitHead>,
    },
}

impl CommitKind {
    fn second(self) -> Option<CommitHead> {
        match self {
            Self::Merge { source } => Some(source),
            Self::Edits { merge, .. } => merge,
            _ => None,
        }
    }

    fn turn_blob(self) -> Option<BlobId> {
        match self {
            Self::Turn { blob, .. } | Self::Pin { blob, .. } => Some(blob),
            _ => None,
        }
    }
}

/// IDs increase in acceptance order. Parent edges define causal order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Commit {
    pub head: CommitHead,
    pub parent: u64,
    pub turn: u64,
    pub change: CommitKind,
}

/// A first-parent patch stream for a reader that already has the base.
/// The JSON lines are untrusted data. Only acknowledge through `through`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorkspaceDelta {
    pub head: CommitHead,
    pub through: u64,
    pub text: String,
    pub estimated_tokens: u64,
    pub stop: Option<DeltaStop>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaStop {
    Budget,
    Sensitivity,
    PageLimit,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalSnapshot {
    pub sequence: u64,
    pub commits: Vec<Commit>,
    pub batches: Vec<(BlobId, Vec<FileEdit>)>,
}

#[derive(Default)]
pub(super) struct Journal {
    sequence: u64,
    records: BTreeMap<u64, Commit>,
    batches: BTreeMap<BlobId, Vec<FileEdit>>,
    gaps: BTreeSet<u64>,
    operations: BTreeMap<(BranchId, u64), u64>,
}

type Files = BTreeMap<String, Arc<String>>;
type Changes = BTreeMap<String, Option<Arc<String>>>;

#[derive(Clone, Debug, Default)]
pub(super) struct Workspace {
    pub(super) tip: u64,
    pub(super) root: Option<RootHash>,
    files: Arc<Files>,
    pub(super) blocked: bool,
}

fn invalid(msg: &str) -> KernelError {
    KernelError::InvalidConfig(msg.into())
}

fn batch_id(config: &SessionConfig, edits: &[FileEdit]) -> Result<BlobId, KernelError> {
    if edits.len() > 128 {
        return Err(invalid("edit batch exceeds 128 operations"));
    }
    let bytes = serde_json::to_vec(edits).map_err(|_| invalid("invalid edit batch"))?;
    if bytes.len() > config.max_blob_bytes {
        return Err(invalid("edit batch exceeds blob budget"));
    }
    Ok(hash_blob(
        &config.tenant,
        b"compressllm.edit-batch.v1",
        &bytes,
    ))
}

fn validate_path(path: &str) -> Result<(), KernelError> {
    if path.trim().is_empty() || path.len() > 1024 || path.chars().any(char::is_control) {
        return Err(invalid("invalid workspace key"));
    }
    Ok(())
}

fn lookup<'a>(
    files: &'a Files,
    staged: &'a Changes,
    path: &str,
) -> Result<Option<&'a Arc<String>>, KernelError> {
    validate_path(path)?;
    Ok(match staged.get(path) {
        Some(value) => value.as_ref(),
        None => files.get(path),
    })
}

impl Workspace {
    pub(super) fn restoring(root: Option<RootHash>) -> Self {
        Self {
            root,
            ..Default::default()
        }
    }

    pub(super) fn matches(&self, other: &Self) -> bool {
        !self.blocked && !other.blocked && self.files == other.files
    }

    fn stage(&self, edits: &[FileEdit], limit: usize) -> Result<Changes, KernelError> {
        if self.blocked {
            return Err(KernelError::HistoryGap);
        }
        let mut staged = Changes::new();
        for edit in edits {
            match edit {
                FileEdit::Create { path, text } => {
                    if lookup(&self.files, &staged, path)?.is_some() {
                        return Err(invalid("resource already exists"));
                    }
                    staged.insert(path.clone(), Some(Arc::new(text.clone())));
                }
                FileEdit::Replace {
                    path,
                    offset,
                    old,
                    new,
                } => {
                    let text = lookup(&self.files, &staged, path)?
                        .ok_or_else(|| invalid("unknown resource"))?;
                    let start = usize::try_from(*offset).map_err(|_| invalid("bad offset"))?;
                    let end = start
                        .checked_add(old.len())
                        .ok_or_else(|| invalid("bad range"))?;
                    if text.get(start..end) != Some(old.as_str()) {
                        return Err(invalid("edit preimage mismatch"));
                    }
                    if new.len() > limit - (text.len() - old.len()) {
                        return Err(invalid("resource exceeds blob budget"));
                    }
                    // Copy the original only on the first write. Further
                    // replacements in this batch reuse the staged buffer.
                    let text = staged
                        .entry(path.clone())
                        .or_insert_with(|| self.files.get(path).cloned())
                        .as_mut()
                        .expect("present in staged or base");
                    Arc::make_mut(text).replace_range(start..end, new);
                }
                FileEdit::Delete { path, old } => {
                    if lookup(&self.files, &staged, path)?.map(|s| s.as_str()) != Some(old.as_str())
                    {
                        return Err(invalid("delete preimage mismatch"));
                    }
                    staged.insert(path.clone(), None);
                }
                FileEdit::Rename { from, to } => {
                    let text = lookup(&self.files, &staged, from)?
                        .ok_or_else(|| invalid("unknown resource"))?;
                    if lookup(&self.files, &staged, to)?.is_some() {
                        return Err(invalid("rename destination exists"));
                    }
                    staged.insert(to.clone(), Some(Arc::clone(text)));
                    staged.insert(from.clone(), None);
                }
            }
        }
        Ok(staged)
    }

    fn apply(&mut self, changes: Changes) {
        if changes.is_empty() {
            return;
        }
        let files = Arc::make_mut(&mut self.files);
        for (key, value) in changes {
            match value {
                Some(text) => {
                    files.insert(key, text);
                }
                None => {
                    files.remove(&key);
                }
            }
        }
    }

    fn block(&mut self) {
        self.files = Arc::default();
        self.blocked = true;
    }

    fn advance(&mut self, tenant: &TenantKey, commit: Commit, second: Option<RootHash>) {
        let mut enc = CanonicalEncoder::with_version();
        enc.write_str("commit.v1");
        enc.write_option(&self.root);
        enc.write_option(&second);
        enc.write_bytes(&serde_json::to_vec(&commit).expect("fixed commit fields"));
        self.root = Some(hash_root(tenant, &enc.finish()));
        self.tip = commit.head.id;
    }
}

impl BranchState {
    pub fn commit_head(&self) -> CommitHead {
        CommitHead {
            branch: self.id,
            id: self.workspace.tip,
        }
    }

    /// Host-only current text. Never added to prompts or search automatically.
    pub fn workspace_file(&self, path: &str) -> Result<Option<&str>, KernelError> {
        if self.workspace.blocked {
            return Err(KernelError::HistoryGap);
        }
        Ok(self.workspace.files.get(path).map(|s| s.as_str()))
    }
}

impl Journal {
    pub(super) fn ensure_capacity(&self) -> Result<(), KernelError> {
        self.sequence
            .checked_add(1)
            .map(|_| ())
            .ok_or_else(|| invalid("commit sequence exhausted"))
    }

    pub(super) fn historical_pins(&self, branch: &BranchState) -> BTreeSet<BlobId> {
        if branch.ingested_order.len() as u64 == branch.turn_seq {
            return BTreeSet::new();
        }
        self.order(branch.workspace.tip)
            .into_iter()
            .filter_map(|id| {
                let c = &self.records[&id];
                if c.head.branch == branch.id {
                    return None;
                }
                match c.change {
                    CommitKind::Pin { blob, .. }
                    | CommitKind::Turn {
                        blob,
                        role: TurnRole::System,
                        authority: AuthorityTier::System,
                        ..
                    } => Some(blob),
                    _ => None,
                }
            })
            .collect()
    }

    pub(super) fn snapshot(&self) -> JournalSnapshot {
        JournalSnapshot {
            sequence: self.sequence,
            commits: self.records.values().copied().collect(),
            batches: self
                .batches
                .iter()
                .map(|(&id, edits)| (id, edits.clone()))
                .collect(),
        }
    }

    // Iterative first-parent postorder. Visiting a merge adds only its unseen
    // source occurrences. Equal payloads never suppress another occurrence.
    fn order(&self, tip: u64) -> Vec<u64> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        let mut stack = vec![(tip, false)];
        while let Some((id, done)) = stack.pop() {
            if done {
                out.push(id);
            } else if id != 0 && seen.insert(id) {
                let c = &self.records[&id];
                stack.push((id, true));
                if let Some(source) = c.change.second() {
                    stack.push((source.id, false));
                }
                stack.push((c.parent, false));
            }
        }
        out
    }

    fn turns(&self, tip: u64) -> Vec<BlobId> {
        self.order(tip)
            .into_iter()
            .filter_map(|id| self.records[&id].change.turn_blob())
            .collect()
    }

    pub(super) fn prune(&mut self, branches: &BTreeMap<BranchId, BranchState>) {
        let live: BTreeSet<_> = branches
            .values()
            .flat_map(|b| self.order(b.workspace.tip))
            .collect();
        self.records.retain(|id, _| live.contains(id));
        self.operations.retain(|_, id| live.contains(id));
        self.gaps.retain(|id| live.contains(id));
        self.prune_batches();
    }

    fn prune_batches(&mut self) {
        let keep: BTreeSet<_> = self
            .records
            .values()
            .filter(|c| !self.gaps.contains(&c.head.id))
            .filter_map(|c| match c.change {
                CommitKind::Edits { blob, .. } => Some(blob),
                _ => None,
            })
            .collect();
        self.batches.retain(|id, _| keep.contains(id));
    }

    // Find the last create of just this resource, following exact renames
    // backwards. Other files never need to be materialized for a point read.
    fn checkout_file<'a>(
        &'a self,
        mut id: u64,
        mut path: &'a str,
    ) -> Result<Option<String>, KernelError> {
        let mut patches: Vec<(usize, usize, &str)> = Vec::new();
        while id != 0 {
            let c = &self.records[&id];
            if let CommitKind::Edits { blob, .. } = c.change {
                let edits = self.batches.get(&blob).ok_or(KernelError::HistoryGap)?;
                for edit in edits.iter().rev() {
                    match edit {
                        FileEdit::Create { path: key, text } if key == path => {
                            let mut text = text.clone();
                            // The whole batch was validated at commit or restore.
                            for (start, end, new) in patches.into_iter().rev() {
                                text.replace_range(start..end, new);
                            }
                            return Ok(Some(text));
                        }
                        FileEdit::Replace {
                            path: key,
                            offset,
                            old,
                            new,
                        } if key == path => {
                            let start = *offset as usize;
                            patches.push((start, start + old.len(), new));
                        }
                        FileEdit::Rename { from, to } if to == path => path = from,
                        FileEdit::Delete { path: key, .. } | FileEdit::Rename { from: key, .. }
                            if key == path =>
                        {
                            return Ok(None);
                        }
                        _ => {}
                    }
                }
            }
            id = c.parent;
        }
        Ok(None)
    }

    // Reachability queries normally touch just the newest few commits.
    fn contains(&self, tip: u64, id: u64) -> bool {
        if id == 0 || !self.records.contains_key(&id) {
            return false;
        }
        let mut stack = vec![tip];
        let mut seen = BTreeSet::new();
        while let Some(current) = stack.pop() {
            if current == id {
                return true;
            }
            if current < id || !seen.insert(current) {
                continue;
            }
            let c = &self.records[&current];
            if let Some(h) = c.change.second() {
                stack.push(h.id);
            }
            stack.push(c.parent);
        }
        false
    }

    pub(super) fn redact(&mut self, blob: BlobId, branches: &mut BTreeMap<BranchId, BranchState>) {
        if self.batches.remove(&blob).is_none() {
            return;
        }
        // Later edits can contain withheld text in preimages. Discard the
        // dependent suffix, preserving independent uses of shared payloads.
        let blocked = &mut self.gaps;
        for c in self.records.values() {
            if blocked.contains(&c.parent)
                || c.change.second().is_some_and(|h| blocked.contains(&h.id))
                || matches!(c.change, CommitKind::Edits { blob: b, .. } if b == blob)
            {
                blocked.insert(c.head.id);
            }
        }
        for b in branches.values_mut() {
            if blocked.contains(&b.workspace.tip) {
                b.workspace.block();
            }
        }
        self.prune_batches();
    }
}

impl SessionKernel {
    pub(super) fn append_commit(&mut self, branch: BranchId, change: CommitKind) -> CommitHead {
        let second = change
            .second()
            .and_then(|h| self.branches[&h.branch].workspace.root);
        let b = self.branches.get_mut(&branch).expect("validated branch");
        self.journal.sequence += 1;
        let head = CommitHead {
            branch,
            id: self.journal.sequence,
        };
        let commit = Commit {
            head,
            parent: b.workspace.tip,
            turn: b.turn_seq,
            change,
        };
        b.workspace.advance(&self.config.tenant, commit, second);
        if b.workspace.blocked {
            self.journal.gaps.insert(head.id);
        }
        self.journal.records.insert(head.id, commit);
        if change.second().is_some() {
            b.ingested_order = self.journal.turns(head.id);
        } else if let Some(blob) = change.turn_blob() {
            b.ingested_order.push(blob);
        }
        head
    }

    /// Ordered history after a reachable cursor. Zero starts at the beginning.
    pub fn commits_since(
        &self,
        branch: BranchId,
        after: u64,
        limit: usize,
    ) -> Result<Vec<Commit>, KernelError> {
        if !(1..=1024).contains(&limit) {
            return Err(invalid("expected 1..=1024 commits"));
        }
        let tip = self.branch(branch)?.workspace.tip;
        // Polling a linear tail should cost only the number of new events.
        // Across merges the source cursor may precede older target IDs in
        // acceptance order, so use causal traversal for that case.
        let mut cursor = tip;
        let mut tail = Vec::new();
        while cursor > after && tail.len() < limit {
            let commit = self.journal.records[&cursor];
            if commit.change.second().is_some() {
                break;
            }
            tail.push(commit);
            cursor = commit.parent;
        }
        if cursor == after {
            tail.reverse();
            return Ok(tail);
        }
        let ids = self.journal.order(tip);
        let start = if after == 0 {
            0
        } else {
            ids.iter()
                .position(|id| *id == after)
                .ok_or(KernelError::StaleHead)?
                + 1
        };
        Ok(ids
            .into_iter()
            .skip(start)
            .take(limit)
            .map(|id| self.journal.records[&id])
            .collect())
    }

    fn reachable(&self, branch: BranchId, id: u64) -> Result<&Commit, KernelError> {
        let tip = self.branch(branch)?.workspace.tip;
        if !self.journal.contains(tip, id) {
            return Err(KernelError::StaleHead);
        }
        Ok(&self.journal.records[&id])
    }

    /// Exact, trusted-host edits for one reachable commit.
    pub fn edits_at(&self, branch: BranchId, id: u64) -> Result<&[FileEdit], KernelError> {
        let commit = self.reachable(branch, id)?;
        if self.journal.gaps.contains(&id) {
            return Err(KernelError::HistoryGap);
        }
        let CommitKind::Edits { blob, .. } = commit.change else {
            return Err(invalid("not an edit commit"));
        };
        self.journal
            .batches
            .get(&blob)
            .map(Vec::as_slice)
            .ok_or(KernelError::HistoryGap)
    }

    /// Historical checkout follows first parents. A merge's edits resolve its second parent.
    pub fn workspace_file_at(
        &self,
        branch: BranchId,
        id: u64,
        path: &str,
    ) -> Result<Option<String>, KernelError> {
        let b = self.branch(branch)?;
        if id == b.workspace.tip {
            return Ok(b.workspace_file(path)?.map(str::to_owned));
        }
        if id == 0 {
            return Ok(None);
        }
        self.reachable(branch, id)?;
        if self.journal.gaps.contains(&id) {
            return Err(KernelError::HistoryGap);
        }
        self.journal.checkout_file(id, path)
    }

    /// Return complete batches after a first-parent cursor. Unlike
    /// `commits_since`, this never includes a merged source's intermediate
    /// edits. Its resolution already describes the change on the target.
    pub fn workspace_delta(
        &self,
        branch: BranchId,
        after: u64,
        max_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<WorkspaceDelta, KernelError> {
        const PAGE: usize = 32;
        if max_tokens == 0 || max_tokens > self.config.budget.max_tokens {
            return Err(invalid("invalid delta budget"));
        }
        let b = self.branch(branch)?;
        if b.workspace.blocked {
            return Err(KernelError::HistoryGap);
        }
        let head = b.commit_head();
        let mut cursor = head.id;
        let mut page = VecDeque::with_capacity(PAGE + 1);
        while cursor != after {
            if cursor <= after {
                return Err(KernelError::StaleHead);
            }
            let commit = &self.journal.records[&cursor];
            if let CommitKind::Edits {
                blob, sensitivity, ..
            } = commit.change
            {
                if page.len() > PAGE {
                    page.pop_back();
                }
                page.push_front((commit, blob, sensitivity));
            }
            cursor = commit.parent;
        }
        let mut delta = WorkspaceDelta {
            head,
            through: head.id,
            text: String::new(),
            estimated_tokens: 0,
            stop: None,
        };
        #[derive(Serialize)]
        struct Row<'a> {
            id: u64,
            edits: &'a [FileEdit],
        }
        for (i, (commit, blob, sensitivity)) in page.into_iter().enumerate() {
            let stop = if i == PAGE {
                DeltaStop::PageLimit
            } else if !sensitivity.can_egress_to(self.config.compactor_stage_max_sensitivity) {
                DeltaStop::Sensitivity
            } else {
                let len = delta.text.len();
                let row = Row {
                    id: commit.head.id,
                    edits: self
                        .journal
                        .batches
                        .get(&blob)
                        .ok_or(KernelError::HistoryGap)?,
                };
                delta.text.push_str(
                    &serde_json::to_string(&row).map_err(|_| invalid("invalid edit row"))?,
                );
                delta.text.push('\n');
                let tokens = estimator.estimate(&delta.text).estimated;
                if tokens <= max_tokens {
                    delta.estimated_tokens = tokens;
                    continue;
                }
                delta.text.truncate(len);
                DeltaStop::Budget
            };
            delta.through = commit.parent;
            delta.stop = Some(stop);
            break;
        }
        Ok(delta)
    }

    /// Locate a nonempty literal in the current buffer without changing state.
    /// Host-only. Keep the same expected head and old text for the receipt.
    /// This checks location only. The host still owns intent and external I/O.
    pub fn check_anchor(
        &self,
        expected: CommitHead,
        path: &str,
        old: &str,
    ) -> Result<AnchorMatch, KernelError> {
        let branch = self.branch(expected.branch)?;
        if branch.commit_head() != expected {
            return Err(KernelError::StaleHead);
        }
        validate_path(path)?;
        let first = old
            .chars()
            .next()
            .ok_or_else(|| invalid("empty edit anchor"))?;
        let Some(text) = branch.workspace_file(path)? else {
            return Ok(AnchorMatch::MissingFile);
        };
        let Some(start) = text.find(old) else {
            return Ok(AnchorMatch::Missing);
        };
        // Advance one character, not the whole match. "aa" overlaps in "aaa".
        if text[start + first.len_utf8()..].contains(old) {
            return Ok(AnchorMatch::Ambiguous);
        }
        Ok(AnchorMatch::Unique {
            offset: start as u64,
        })
    }

    /// Commit an ordered host receipt. Retries return the original occurrence;
    /// stale parents and failed preconditions publish nothing.
    pub fn commit_edits(&mut self, batch: EditBatch) -> Result<CommitHead, KernelError> {
        let EditBatch {
            expected,
            operation,
            merge,
            sensitivity,
            ref edits,
        } = batch;
        let b = self.branch(expected.branch)?;
        if edits.is_empty() && merge.is_none() {
            return Err(invalid("empty batch"));
        }
        let blob = batch_id(&self.config, edits)?;
        if self.redacted_blobs.contains(&blob) {
            return Err(KernelError::HistoryGap);
        }
        let change = CommitKind::Edits {
            blob,
            operation,
            sensitivity,
            merge,
        };
        let key = (expected.branch, operation);
        if let Some(id) = self.journal.operations.get(&key) {
            if self.journal.gaps.contains(id) {
                return Err(KernelError::HistoryGap);
            }
            let c = &self.journal.records[id];
            return if c.parent == expected.id && c.change == change {
                Ok(c.head)
            } else {
                Err(KernelError::StaleHead)
            };
        }
        if b.commit_head() != expected {
            return Err(KernelError::StaleHead);
        }
        if let Some(source) = merge
            && (source.branch == expected.branch
                || self.branch(source.branch)?.commit_head() != source)
        {
            return Err(KernelError::StaleHead);
        }
        self.journal.ensure_capacity()?;
        if merge.is_some_and(|h| self.journal.gaps.contains(&h.id)) {
            return Err(KernelError::HistoryGap);
        }
        let changes = b.workspace.stage(edits, self.config.max_blob_bytes)?;
        if let Some(source) = merge {
            self.merge_context(source.branch, expected.branch)?;
        }
        let dst = self.branches.get_mut(&expected.branch).expect("validated");
        // merge_context already invalidated the target on a merge.
        if merge.is_none() {
            dst.work.invalidate_latest();
            dst.work.advance_revision();
        }
        for key in changes.keys() {
            dst.clock.bump(EntityId::Resource(key.clone()));
        }
        dst.workspace.apply(changes);
        self.log_event(|| KernelEvent::CommitEdits(batch.clone()));
        self.journal.batches.entry(blob).or_insert(batch.edits);
        let head = self.append_commit(expected.branch, change);
        self.journal.operations.insert(key, head.id);
        Ok(head)
    }
}

impl Journal {
    // Only commit records and unique batches are serialized. Rebuild indexes
    // and workspace roots in acceptance order, before exposing any branch.
    pub(super) fn restore(
        snapshot: JournalSnapshot,
        config: &SessionConfig,
        next_branch: u64,
        branches: &mut BTreeMap<BranchId, BranchState>,
        blobs: &BTreeMap<BlobId, StoredBlob>,
        redacted: &BTreeSet<BlobId>,
    ) -> Result<Self, KernelError> {
        let bad = || KernelError::WireDecodeError("invalid commit history".into());
        let mut graph = Journal {
            sequence: snapshot.sequence,
            ..Default::default()
        };
        for (id, edits) in snapshot.batches {
            if redacted.contains(&id)
                || batch_id(config, &edits)? != id
                || graph.batches.insert(id, edits).is_some()
            {
                return Err(bad());
            }
        }
        let mut live = BTreeMap::from([(BranchId::MAIN, (Workspace::default(), 0u64))]);
        let mut last = 0;
        for c in snapshot.commits {
            let CommitHead { branch, id } = c.head;
            if id <= last || id > graph.sequence || branch.0 >= next_branch {
                return Err(bad());
            }
            last = id;
            if let CommitKind::Fork { source } = c.change {
                let fork = live.get(&source).ok_or_else(bad)?.clone();
                if live.insert(branch, fork).is_some() {
                    return Err(bad());
                }
            }
            let second = if let Some(other) = c.change.second() {
                let (src, _) = live.get(&other.branch).ok_or_else(bad)?;
                if other.branch == branch || src.tip != other.id {
                    return Err(bad());
                }
                if matches!(c.change, CommitKind::Merge { .. }) {
                    let (dst, _) = live.get(&branch).ok_or_else(bad)?;
                    if !src.blocked && !dst.blocked && !src.matches(dst) {
                        return Err(bad());
                    }
                }
                src.root
            } else {
                None
            };
            let (workspace, turn) = live.get_mut(&branch).ok_or_else(bad)?;
            if workspace.tip != c.parent {
                return Err(bad());
            }
            if c.change
                .second()
                .is_some_and(|h| graph.gaps.contains(&h.id))
            {
                workspace.block();
            }
            if let Some(blob) = c.change.turn_blob() {
                if !blobs.contains_key(&blob) {
                    return Err(bad());
                }
                *turn = turn.checked_add(1).ok_or_else(bad)?;
            }
            if c.turn != *turn {
                return Err(bad());
            }
            if let CommitKind::Edits {
                blob,
                operation,
                merge,
                ..
            } = c.change
            {
                if graph.operations.insert((branch, operation), id).is_some() {
                    return Err(bad());
                }
                if redacted.contains(&blob) {
                    workspace.block();
                } else if !workspace.blocked {
                    let edits = graph.batches.get(&blob).ok_or_else(bad)?;
                    if edits.is_empty() && merge.is_none() {
                        return Err(bad());
                    }
                    workspace.apply(workspace.stage(edits, config.max_blob_bytes)?);
                }
            }
            if workspace.blocked {
                graph.gaps.insert(id);
            }
            workspace.advance(&config.tenant, c, second);
            graph.records.insert(id, c);
        }
        for b in branches.values_mut() {
            let (workspace, turn) = live.remove(&b.id).ok_or_else(bad)?;
            if turn != b.turn_seq || workspace.root != b.workspace.root {
                return Err(bad());
            }
            // A role in the rebuildable index cannot itself establish user
            // authority. Check exact occurrences on the branch's first parent chain.
            let mut users = BTreeSet::new();
            for source in b
                .user_note_sources()
                .chain(b.history.user_sources().map(|(s, _)| s))
            {
                let h = b.handles.get(&source).ok_or_else(bad)?;
                users.insert((source.branch, h.created_turn, h.sources[0].blob_id));
            }
            let mut cursor = workspace.tip;
            while cursor != 0 && !users.is_empty() {
                let c = graph.records.get(&cursor).ok_or_else(bad)?;
                if let CommitKind::Turn {
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    blob,
                    ..
                } = c.change
                {
                    users.remove(&(c.head.branch, c.turn, blob));
                }
                cursor = c.parent;
            }
            if !users.is_empty() {
                return Err(bad());
            }
            b.workspace = workspace;
            b.ingested_order = graph.turns(b.workspace.tip);
        }
        let sizes = (graph.records.len(), graph.batches.len());
        graph.prune(branches);
        if sizes != (graph.records.len(), graph.batches.len()) {
            return Err(bad());
        }
        Ok(graph)
    }
}
