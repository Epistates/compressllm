//! Branch-local, source-backed working state. Only the host can assign a key or
//! declare a check successful. Model prose and tool outputs never set policy.
use super::*;
use crate::assembler::{Coverage, RenderedBlock, counts};
use crate::ranking::EvidenceQuery;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WorkKind {
    Goal,
    Decision,
    Observation,
    Hypothesis,
    RejectedAttempt,
    /// Host-observed result paired with the revision captured before launch.
    Verification {
        revision: WorkspaceRevision,
        passed: bool,
    },
    /// Wait for a current passing verification under the given key.
    Obligation {
        after: Option<String>,
    },
    /// Close one item, citing the evidence of completion or cancellation.
    Resolved,
    /// Collapse descendants of this key, leaving outstanding obligations open.
    ScopeResult,
}

/// A host verdict supplied with its source before any compaction can run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verification {
    pub key: String,
    pub revision: WorkspaceRevision,
    pub passed: bool,
    pub depends_on: Vec<EntityId>,
}

/// A host annotation on an ingested turn. Keys are slash-separated task paths.
/// A new value for a key supersedes the previous record on this branch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkUpdate {
    pub key: String,
    pub source: HandleId,
    pub kind: WorkKind,
    #[serde(default)]
    pub depends_on: Vec<EntityId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Record {
    source: HandleId,
    turn: u64,
    blob: BlobId,
    kind: WorkKind,
    deps: VersionVector,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkState {
    // Only host changes advance this clock. A textual mention cannot issue a revision.
    workspace: u64,
    // A change without a complete write set also invalidates scoped checks.
    last_unscoped_change: u64,
    latest: Option<HandleId>,
    // Full conversational turns only, in this branch's ingestion order. Excludes
    // derived spans, merged branches, tool outputs and system instructions.
    recent: std::collections::VecDeque<HandleId>,
    request: Option<HandleId>,
    correction: Option<HandleId>,
    user_correction: Option<HandleId>,
    records: BTreeMap<String, Record>,
    pub(super) retired: BTreeSet<HandleId>,
    outdated: BTreeSet<u64>,
    // Immutable handles, in update order. Never duplicate the underlying text.
    history: Vec<(String, HandleId)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkStatus {
    Active,
    Stale,
    Passed,
    Failed,
    Waiting,
    Due,
    Resolved,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkItem<'a> {
    pub key: &'a str,
    pub kind: &'a WorkKind,
    pub source: HandleId,
    pub status: WorkStatus,
}

const RECENT_LIMIT: usize = 1024;

impl WorkState {
    pub(super) fn observe(
        &mut self,
        handle: HandleId,
        role: TurnRole,
        authority: AuthorityTier,
        kind: &BlobKind,
        preview: &str,
    ) {
        self.latest = Some(handle);
        if matches!(kind, BlobKind::TurnText)
            && matches!(
                (role, authority),
                (TurnRole::User, AuthorityTier::User)
                    | (TurnRole::Assistant, AuthorityTier::Assistant)
            )
        {
            if self.recent.len() >= RECENT_LIMIT {
                self.recent.pop_front();
            }
            self.recent.push_back(handle);
        }
        if role == TurnRole::User && authority == AuthorityTier::User {
            self.request = Some(handle);
            if crate::evidence::is_correction(preview) {
                self.user_correction = Some(handle);
            }
            self.correction = None;
        } else if role == TurnRole::Assistant
            && authority == AuthorityTier::Assistant
            && crate::evidence::is_correction(preview)
        {
            // A retrieval hint only. Never promote assistant text to a user instruction.
            self.correction = Some(handle);
        }
    }

    pub(super) fn advance_revision(&mut self) {
        self.workspace = self.workspace.saturating_add(1);
    }

    pub(super) fn invalidate_all_checks(&mut self) {
        self.advance_revision();
        self.last_unscoped_change = self.workspace;
    }

    fn stale(&self, record: &Record, clock: &StateClock) -> bool {
        if let WorkKind::Verification { revision, .. } = record.kind
            && (self.workspace == u64::MAX
                || revision.workspace < self.last_unscoped_change
                || (record.deps.0.is_empty() && revision.workspace != self.workspace))
        {
            return true;
        }
        record.deps.0.iter().any(|(e, v)| clock.get(e) != *v)
    }

    pub(super) fn live_check(&self, source: HandleId, clock: &StateClock) -> bool {
        self.records.values().any(|r| {
            r.source == source
                && matches!(r.kind, WorkKind::Verification { .. })
                && !self.stale(r, clock)
        })
    }

    pub(super) fn obsolete_sources(&self, clock: &StateClock) -> BTreeSet<HandleId> {
        self.records
            .values()
            .filter(|r| self.stale(r, clock))
            .map(|r| r.source)
            .collect()
    }

    pub(super) fn obsolete(&self, source: HandleId, clock: &StateClock) -> bool {
        self.retired.contains(&source)
            || self
                .records
                .values()
                .any(|r| r.source == source && self.stale(r, clock))
    }

    pub(super) fn invalidate_latest(&mut self) {
        self.latest = None;
    }

    pub(super) fn commit_root(&self, enc: &mut CanonicalEncoder, clock: &StateClock) {
        enc.write_u64(self.workspace);
        enc.write_u64(self.last_unscoped_change);
        enc.write_u64(self.records.len() as u64);
        for (key, r) in &self.records {
            enc.write_str(key);
            r.source.encode_canonical(enc);
            r.blob.encode_canonical(enc);
            r.deps.encode_canonical(enc);
            // Changes to a dependency alter the live status even without a new turn.
            for entity in r.deps.0.keys() {
                enc.write_u64(clock.get(entity));
            }
            match &r.kind {
                WorkKind::Goal => enc.write_u8(0),
                WorkKind::Decision => enc.write_u8(1),
                WorkKind::Observation => enc.write_u8(2),
                WorkKind::Hypothesis => enc.write_u8(3),
                WorkKind::RejectedAttempt => enc.write_u8(4),
                WorkKind::Verification { revision, passed } => {
                    enc.write_u8(5);
                    revision.branch.encode_canonical(enc);
                    enc.write_u64(revision.workspace);
                    enc.write_bool(*passed);
                }
                WorkKind::Obligation { after } => {
                    enc.write_u8(6);
                    enc.write_option(after);
                }
                WorkKind::Resolved => enc.write_u8(7),
                WorkKind::ScopeResult => enc.write_u8(8),
            }
        }
    }

    fn replace(&mut self, update: WorkUpdate, blob: BlobId, turn: u64, clock: &StateClock) {
        self.history.push((update.key.clone(), update.source));
        let mut deps = VersionVector::new();
        for entity in update.depends_on {
            let version = clock.get(&entity);
            deps.insert_max(entity, version);
        }
        let closing = update.kind == WorkKind::ScopeResult;
        if closing {
            let prefix = format!("{}/", update.key);
            // Closing an investigation must not turn a due reminder back into
            // a waiting one by dropping its last check.
            let triggers: BTreeSet<_> = self
                .records
                .values()
                .filter_map(|r| match &r.kind {
                    WorkKind::Obligation { after: Some(k) } => Some(k.clone()),
                    _ => None,
                })
                .collect();
            self.records.retain(|key, r| {
                let keep = !key.starts_with(&prefix)
                    || matches!(r.kind, WorkKind::Obligation { .. })
                    || triggers.contains(key);
                if !keep {
                    self.retired.insert(r.source);
                    if !matches!(r.kind, WorkKind::Verification { .. }) {
                        self.outdated.insert(r.turn);
                    }
                }
                keep
            });
        }
        let record = Record {
            blob,
            turn,
            source: update.source,
            kind: update.kind,
            deps,
        };
        if let Some(old) = self.records.insert(update.key, record)
            && !self.records.values().any(|r| r.source == old.source)
        {
            self.retired.insert(old.source);
            if !matches!(old.kind, WorkKind::Verification { .. }) {
                self.outdated.insert(old.turn);
            }
        }
        if closing {
            for record in self.records.values() {
                self.retired.remove(&record.source);
                self.outdated.remove(&record.turn);
            }
        } else {
            self.retired.remove(&update.source);
            self.outdated.remove(&turn);
        }
    }
}

pub(super) fn in_scope(key: &str, scope: &str) -> bool {
    key == scope || key.strip_prefix(scope).is_some_and(|s| s.starts_with('/'))
}

pub(super) fn valid_key(key: &str) -> bool {
    key.len() <= 96
        && key.split('/').all(|s| {
            !s.is_empty()
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
        })
}

impl WorkUpdate {
    pub fn validate(key: &str, kind: &WorkKind, dependencies: usize) -> Result<(), KernelError> {
        if !valid_key(key)
            || dependencies > 32
            || matches!(kind,WorkKind::Obligation{after:Some(k)} if !valid_key(k)||k==key)
        {
            return Err(KernelError::InvalidConfig(
                "invalid task key, trigger or dependency count".into(),
            ));
        }
        Ok(())
    }
}

/// Session-local stamp captured by the host before dispatching a tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceRevision {
    branch: BranchId,
    workspace: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TestResult {
    branch: BranchId,
    workspace: u64,
    exit_code: i32,
}

impl WorkspaceRevision {
    /// Encode a host-observed exit status for the automatic run_tests adapter.
    pub fn test_result(self, exit_code: i32) -> Vec<u8> {
        serde_json::to_vec(&TestResult {
            branch: self.branch,
            workspace: self.workspace,
            exit_code,
        })
        .expect("integer fields")
    }
}

// Track edits even when the optional test adapter is off. Never parse
// stdout, model messages or tool arguments as a process result.
pub(super) enum Signal {
    Edit,
    Test(Verification),
    InvalidTest,
    Reminder,
}

impl Signal {
    pub(super) fn parse(
        role: TurnRole,
        authority: AuthorityTier,
        kind: &BlobKind,
        bytes: &[u8],
        auto_work: bool,
    ) -> Option<Self> {
        match (role, authority, kind) {
            (
                _,
                _,
                BlobKind::CodeSnapshot {
                    live_resource: true,
                    ..
                },
            ) => Some(Self::Edit),
            (TurnRole::Tool, AuthorityTier::ToolOutput, BlobKind::ToolPair { tool_name }) => {
                match tool_name.as_str() {
                    "write_file" | "apply_patch" => Some(Self::Edit),
                    "run_tests" if auto_work => {
                        let result = (bytes.len() <= 128
                            && bytes.trim_ascii_start().starts_with(b"{"))
                        .then(|| serde_json::from_slice::<TestResult>(bytes).ok())
                        .flatten();
                        Some(result.map_or(Self::InvalidTest, |r| {
                            Self::Test(Verification {
                                key: "harness/tests".into(),
                                revision: WorkspaceRevision {
                                    branch: r.branch,
                                    workspace: r.workspace,
                                },
                                passed: r.exit_code == 0,
                                depends_on: vec![],
                            })
                        }))
                    }
                    _ => None,
                }
            }
            (TurnRole::User, AuthorityTier::User, BlobKind::TurnText)
                if auto_work && bytes.len() <= 2048 =>
            {
                static TRIGGER: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(
                    || {
                        regex::Regex::new(r"(?i)^(?:when|once|after) (?:the )?(?:unit )?tests (?:pass|are green),\s*\S").unwrap()
                    },
                );
                TRIGGER
                    .is_match(std::str::from_utf8(bytes).ok()?.trim())
                    .then_some(Self::Reminder)
            }
            _ => None,
        }
    }
}

impl BranchState {
    /// Capture before launching a check. Keep the stamp with that run in the host.
    pub fn workspace_revision(&self) -> WorkspaceRevision {
        WorkspaceRevision {
            branch: self.id,
            workspace: self.work.workspace,
        }
    }

    pub(super) fn accepts_revision(&self, revision: WorkspaceRevision) -> bool {
        revision.workspace != u64::MAX && revision == self.workspace_revision()
    }

    pub(super) fn apply_signal(
        &mut self,
        signal: Signal,
        source: HandleId,
        blob: BlobId,
        audit: &mut Vec<AuditEvent>,
    ) {
        let (key, kind, depends_on) = match signal {
            Signal::Edit | Signal::InvalidTest => return self.work.invalidate_all_checks(),
            Signal::Test(check) => {
                let Verification {
                    key,
                    revision,
                    passed,
                    depends_on,
                } = check;
                if !self.accepts_revision(revision) {
                    audit.push(AuditEvent::StaleVerification {
                        branch_id: self.id,
                        source,
                    });
                    return;
                }
                (key, WorkKind::Verification { revision, passed }, depends_on)
            }
            Signal::Reminder => (
                format!("harness/pending/{}-{}", self.id.0, self.turn_seq),
                WorkKind::Obligation {
                    after: Some("harness/tests".into()),
                },
                vec![],
            ),
        };
        self.work.replace(
            WorkUpdate {
                key,
                kind,
                source,
                depends_on,
            },
            blob,
            self.turn_seq,
            &self.clock,
        );
    }

    pub(super) fn validate_work(
        &self,
        blobs: &BTreeMap<BlobId, StoredBlob>,
    ) -> Result<(), KernelError> {
        let work = &self.work;
        if work.last_unscoped_change > work.workspace {
            return Err(KernelError::WireDecodeError(
                "invalid workspace revision".into(),
            ));
        }
        if work.recent.len() > RECENT_LIMIT
            || work
                .recent
                .iter()
                .copied()
                .chain(
                    [
                        work.latest,
                        work.request,
                        work.correction,
                        work.user_correction,
                    ]
                    .into_iter()
                    .flatten(),
                )
                .any(|id| self.handles.get(&id).is_none())
        {
            return Err(KernelError::WireDecodeError(
                "invalid snapshot work handles".into(),
            ));
        }
        for (key, r) in &work.records {
            WorkUpdate::validate(key, &r.kind, r.deps.0.len())?;
            // Forks can inherit a completed check. Its source still names
            // the branch on which the verification actually ran.
            if let WorkKind::Verification { revision, .. } = r.kind
                && (revision.branch != r.source.branch
                    || revision.workspace > work.workspace
                    || revision.workspace == u64::MAX)
            {
                return Err(KernelError::WireDecodeError(
                    "invalid verification revision".into(),
                ));
            }
            if !blobs.contains_key(&r.blob)
                || !self.handles.get(&r.source).is_some_and(|entry| {
                    entry.created_turn == r.turn
                        && entry.sources.first().is_some_and(|s| {
                            s.blob_id == r.blob
                                && s.verification == matches!(r.kind, WorkKind::Verification { .. })
                        })
                })
            {
                return Err(KernelError::LineageViolation(format!(
                    "invalid work source for {key}"
                )));
            }
        }
        Ok(())
    }

    /// The newest ordinary turn handle. A pin has no ordinary turn handle.
    pub fn latest_handle(&self) -> Option<HandleId> {
        self.work.latest.filter(|id| {
            self.handles
                .get(id)
                .is_some_and(|e| e.created_turn == self.turn_seq)
        })
    }
}

impl SessionKernel {
    /// Register ordinary host metadata before the next turn. Checks must go
    /// through SessionKernel::ingest_verification before the first roll.
    pub fn record_work(
        &mut self,
        branch_id: BranchId,
        update: WorkUpdate,
    ) -> Result<(), KernelError> {
        let b = self.branch(branch_id)?;
        WorkUpdate::validate(&update.key, &update.kind, update.depends_on.len())?;
        if b.latest_handle() != Some(update.source) {
            return Err(KernelError::InvalidSpan(
                "work must reference the latest ordinary turn".into(),
            ));
        }
        let span = b
            .handles
            .get(&update.source)
            .and_then(|e| e.sources.first())
            .ok_or_else(|| KernelError::DanglingHandle(update.source.to_string()))?;
        if span.verification || matches!(update.kind, WorkKind::Verification { .. }) {
            return Err(KernelError::InvalidConfig(
                "supply the check and result together with ingest_verification".into(),
            ));
        }
        let blob = span.blob_id;
        if self.redacted_blobs.contains(&blob) {
            return Err(KernelError::UnknownBlob(blob.to_string()));
        }
        self.log_event(|| KernelEvent::RecordWork {
            branch_id,
            update: update.clone(),
        });
        let b = self.branches.get_mut(&branch_id).expect("checked");
        b.work.replace(update, blob, b.turn_seq, &b.clock);
        Ok(())
    }

    /// Visit past evidence in one task scope, newest first. Use the returned
    /// position as the exclusive cursor for the next page. New updates cannot
    /// shift already-issued cursors. Read the handle with normal paged recall.
    pub fn work_history<'a>(
        &'a self,
        branch_id: BranchId,
        scope: &str,
        before: Option<usize>,
        limit: usize,
    ) -> Result<Vec<(usize, &'a str, HandleId)>, KernelError> {
        let b = self.branch(branch_id)?;
        let end = before.unwrap_or(usize::MAX).min(b.work.history.len());
        Ok(b.work.history[..end]
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, (key, id))| {
                in_scope(key, scope)
                    && b.handles.get(id).is_some_and(|e| {
                        !e.sources
                            .iter()
                            .any(|s| self.redacted_blobs.contains(&s.blob_id))
                    })
            })
            .take(limit.min(128))
            .map(|(pos, (key, id))| (pos, key.as_str(), *id))
            .collect())
    }

    /// Live host state, independent of model context size. An obligation is a
    /// reminder only. The host retains responsibility for authorizing actions.
    pub fn work_items(&self, branch_id: BranchId) -> Result<Vec<WorkItem<'_>>, KernelError> {
        let b = self.branch(branch_id)?;
        let stale = |r: &Record| b.work.stale(r, &b.clock);
        let visible = |r: &Record| !self.redacted_blobs.contains(&r.blob);
        Ok(b.work
            .records
            .iter()
            .filter(|(_, r)| visible(r))
            .map(|(key, r)| {
                let status = match &r.kind {
                    WorkKind::Resolved => WorkStatus::Resolved,
                    _ if stale(r) => WorkStatus::Stale,
                    WorkKind::Verification { passed: true, .. } => WorkStatus::Passed,
                    WorkKind::Verification { passed: false, .. } => WorkStatus::Failed,
                    WorkKind::Obligation { after } => {
                        if after.as_ref().is_none_or(|k| {
                            b.work.records.get(k).is_some_and(|dep| {
                                visible(dep)
                                    && !stale(dep)
                                    && matches!(
                                        dep.kind,
                                        WorkKind::Verification { passed: true, .. }
                                    )
                            })
                        }) {
                            WorkStatus::Due
                        } else {
                            WorkStatus::Waiting
                        }
                    }
                    _ => WorkStatus::Active,
                };
                WorkItem {
                    key,
                    kind: &r.kind,
                    source: r.source,
                    status,
                }
            })
            .collect())
    }
}

enum Link<'a> {
    Check(&'a str),
    After {
        key: &'a str,
        due_label: Option<String>,
    },
}

const HISTORY_PRIORITY: i8 = 5;

struct Candidate<'a> {
    link: Option<Link<'a>>,
    priority: i8,
    score: i32,
    source: HandleId,
    turn: u64,
    label: String,
    quote: Option<std::borrow::Cow<'a, str>>,
    automatic: bool,
    trust: TrustMask,
}

impl Candidate<'_> {
    // The check key is additional context for a due task. Keep the original
    // status and instruction if naming the trigger would crowd either out.
    fn label_for(&self, room: u64, cost: impl Fn(&str) -> u64) -> &str {
        if let Some(Link::After {
            due_label: Some(label),
            ..
        }) = &self.link
            && cost(label) <= room
            && self
                .quote
                .as_ref()
                .is_none_or(|q| cost(&format!("{label} {q}")) <= room)
        {
            return label;
        }
        &self.label
    }
}

pub(crate) struct Projection<'a> {
    pub retired: &'a BTreeSet<HandleId>,
    pub stale: BTreeSet<HandleId>,
    pub live_checks: BTreeSet<HandleId>,
    outdated: &'a BTreeSet<u64>,
    stale_turns: BTreeSet<u64>,
    pub query: Option<EvidenceQuery>,
    revision: Option<HandleId>,
    comparison: Option<(DraftLink, &'a str)>,
    candidates: Vec<Candidate<'a>>,
}

impl DraftLink {
    fn render(
        self,
        change: &str,
        room: u64,
        est: &dyn TokenEstimator,
        cal: &TokenCalibrator,
    ) -> Option<(RenderedBlock, usize)> {
        let block = |text: String, bytes| {
            let (tokens, cost) = counts(&text, est, cal);
            (cost <= room).then_some((
                RenderedBlock {
                    role: TurnRole::Assistant,
                    trust_mask: TrustMask::from_tier(AuthorityTier::Assistant),
                    level: LsmLevel::L1,
                    cache_breakpoint: false,
                    source_turn: None,
                    source_handle: Some(self.later),
                    calibrated_tokens: tokens,
                    guard_tokens: cost,
                    text,
                },
                bytes,
            ))
        };
        if change.len() <= history::EXCERPT
            && !change.trim().is_empty()
            && let Some(full) = block(
                format!(
                    "[later draft {} after {}] {change}",
                    self.later, self.earlier
                ),
                change.len(),
            )
        {
            return Some(full);
        }
        block(format!("[recheck linked {}]", self.later), 0)
    }
}

impl Projection<'_> {
    pub fn has_outdated_in(&self, range: Range<u64>) -> bool {
        self.outdated.range(range.clone()).next().is_some()
            || self.stale_turns.range(range).next().is_some()
    }

    // Match only visible work records by explicit trigger key. The sorted
    // order breaks ties between reminders that share a check.
    fn leading_pair(&self) -> Option<(usize, usize)> {
        match self.candidates.first()?.link.as_ref()? {
            Link::After { key, .. } => self
                .candidates
                .iter()
                .position(|c| matches!(&c.link, Some(Link::Check(k)) if k == key))
                .map(|check| (0, check)),
            Link::Check(key) => self
                .candidates
                .iter()
                .position(|c| matches!(&c.link, Some(Link::After { key: k, .. }) if k == key))
                .map(|task| (task, 0)),
        }
    }

    fn reminder_cost(&self, limit: u64, cost: impl Fn(&str) -> u64 + Copy) -> Option<u64> {
        let (task, check_cost) = match self.leading_pair() {
            Some((task, check)) => (&self.candidates[task], cost(&self.candidates[check].label)),
            None => {
                let first = self.candidates.first()?;
                if !matches!(first.link, Some(Link::After { .. })) {
                    return None;
                }
                (first, 0)
            }
        };
        let room = limit.checked_sub(check_cost)?;
        let label = task.label_for(room, cost);
        if let Some(quote) = &task.quote {
            let full = cost(&format!("{label} {quote}"));
            if full <= room {
                return Some(full + check_cost);
            }
        }
        let minimum = cost(label);
        (minimum <= room).then(|| minimum + check_cost)
    }

    /// The leading check is the minimum reserve. A linked reminder can
    /// claim additional space, up to half the overflowing update's budget.
    pub(crate) fn status_reserve(
        &self,
        room: u64,
        est: &dyn TokenEstimator,
        cal: &TokenCalibrator,
    ) -> (u64, u64) {
        let limit = room / 2;
        let cost = |text: &str| counts(text, est, cal).1;
        let minimum = self
            .candidates
            .first()
            .filter(|c| {
                !c.automatic
                    && (self.live_checks.contains(&c.source) || self.stale.contains(&c.source))
            })
            .map(|c| cost(&c.label))
            .filter(|&n| n <= limit)
            .unwrap_or(0);
        let preferred = self.reminder_cost(limit, cost).unwrap_or(minimum);
        (minimum, preferred)
    }

    /// Actual cost of the highest-ranked earlier evidence that fits. A long
    /// observation can then give up detail in exchange for a complete record.
    pub(crate) fn competing_cost(
        &self,
        latest: HandleId,
        limit: u64,
        guard: &dyn TokenEstimator,
    ) -> u64 {
        if let Some(cost) = self.reminder_cost(limit / 2, |text| guard.estimate(text).estimated) {
            return cost;
        }
        self.candidates
            .iter()
            .find_map(|c| {
                if c.source == latest {
                    return None;
                }
                let cost = match &c.quote {
                    Some(text) => guard.estimate(&format!("{} {text}", c.label)).estimated,
                    None => guard.estimate(&c.label).estimated,
                };
                (cost < limit).then_some(cost)
            })
            .unwrap_or(0)
    }

    // Keep the newest block intact. Buy complete evidence or a compact handle
    // before spending the remaining budget on older history. No partial statuses.
    pub fn select(
        &self,
        l0: &mut Vec<RenderedBlock>,
        remaining: &mut u64,
        est: &dyn TokenEstimator,
        cal: &TokenCalibrator,
    ) -> (Vec<RenderedBlock>, SmallVec<Coverage, 8>) {
        let mut coverage = SmallVec::new();
        coverage.resize_with(self.candidates.len(), Coverage::default);
        let mut state = Vec::new();
        if self.candidates.is_empty() {
            return (state, coverage);
        }
        // Index the fitted tail once. Looking up each work item by a linear
        // scan makes assembly quadratic on long annotated conversations.
        // The cumulative cost before each source lets us protect its suffix.
        let mut visible: BTreeMap<_, _> =
            self.candidates.iter().map(|c| (c.source, None)).collect();
        let mut prefix = 0;
        for (i, block) in l0.iter().enumerate() {
            if let Some(slot) = block.source_handle.and_then(|h| visible.get_mut(&h)) {
                *slot = Some((i, prefix));
            }
            prefix += block.guard_tokens;
        }
        let mut first = 0;
        let mut unprotected = prefix - l0.last().map_or(0, |b| b.guard_tokens);
        let mut available = *remaining + unprotected;
        // Buy both labels before spending tokens on the raw test output.
        // Keep the original order when even the two handles cannot fit.
        let measure = |text: &str| counts(text, est, cal).1;
        let pair = self.leading_pair().and_then(|(task, check)| {
            let reserve = measure(&self.candidates[check].label);
            let room = available.checked_sub(reserve)?;
            (measure(&self.candidates[task].label) <= room).then_some((task, check, reserve))
        });
        let leading = pair
            .into_iter()
            .flat_map(|(task, check, reserve)| [(task, reserve), (check, 0)]);
        let rest = (0..self.candidates.len())
            .filter(|&i| !pair.is_some_and(|(task, check, _)| i == task || i == check))
            .map(|i| (i, 0));
        for (i, reserve) in leading.chain(rest) {
            if available == 0 {
                break;
            }
            let item = &self.candidates[i];
            let retained = &mut coverage[i];
            let room = available - reserve;
            let shown = visible[&item.source].filter(|&(index, _)| {
                index >= first
                    && item
                        .quote
                        .as_deref()
                        .is_none_or(|q| l0[index].text.starts_with(q))
            });
            let mut text = item.label_for(room, measure).to_owned();
            let (mut tokens, mut cost) = if item.automatic && shown.is_some() {
                (0, 0)
            } else {
                counts(&text, est, cal)
            };
            if cost > room {
                continue;
            }
            retained.bytes = Some(0);
            retained.trigger_named = text != item.label;
            let mut covered = false;
            if let Some((index, before)) = shown {
                let reserved = unprotected.saturating_sub(before);
                if reserved <= room - cost {
                    available -= reserved;
                    unprotected -= reserved;
                    retained.bytes = Some(l0[index].text.len());
                    covered = true;
                }
            }
            if item.automatic && covered {
                continue;
            }
            if !covered && let Some(quote) = item.quote.as_deref() {
                let mut full = format!("{text} {quote}");
                let (mut full_tokens, mut full_cost) = counts(&full, est, cal);
                let mut bytes = quote.len();
                // Keep all qualifiers or leave a reference before a shorter,
                // older match takes the place of an archived revision.
                if full_cost > room
                    && item.priority == HISTORY_PRIORITY
                    && self.revision == Some(item.source)
                    && visible[&item.source].is_none_or(|(index, _)| index < first)
                {
                    if let Some(short) = crate::assembler::counted_runs(quote, item.source)
                        && short.len() < quote.len()
                    {
                        bytes = short.len();
                        full = format!("{text} {short}");
                        (full_tokens, full_cost) = counts(&full, est, cal);
                    }
                    if full_cost > room {
                        bytes = 0;
                        full = history::revision_reference(item.source);
                        (full_tokens, full_cost) = counts(&full, est, cal);
                    }
                }
                if full_cost <= room {
                    retained.bytes = Some(bytes);
                    text = full;
                    cost = full_cost;
                    tokens = full_tokens;
                } else if item.priority == HISTORY_PRIORITY {
                    *retained = Coverage::default();
                    continue;
                }
            }
            while *remaining < cost {
                *remaining += l0[first].guard_tokens;
                first += 1;
            }
            *remaining -= cost;
            available -= cost;
            state.push(RenderedBlock {
                role: TurnRole::Assistant,
                trust_mask: item.trust,
                level: LsmLevel::L1,
                cache_breakpoint: false,
                source_turn: None,
                source_handle: Some(item.source),
                calibrated_tokens: tokens,
                guard_tokens: cost,
                text,
            });
        }
        // The link permits comparison only alongside the matching draft.
        // The ordinary selection owns all recent turns and ranked candidates.
        if let Some((link, change)) = self.comparison {
            let mut kept = Coverage::default();
            let earlier_shown = self.candidates.iter().zip(&coverage).any(|(c, shown)| {
                c.priority == HISTORY_PRIORITY
                    && c.source == link.earlier
                    && shown.bytes.is_some_and(|n| n > 0)
            });
            if earlier_shown
                && !l0[first..]
                    .iter()
                    .any(|b| b.source_handle == Some(link.later))
                && let Some((block, bytes)) = link.render(change, *remaining, est, cal)
            {
                *remaining -= block.guard_tokens;
                kept.bytes = Some(bytes);
                state.push(block);
            }
            coverage.push(kept);
        }
        l0.drain(..first);
        (state, coverage)
    }
}

pub(crate) struct RecallRead<'a> {
    pub fetched: Option<(BlobId, &'a [u8])>,
    pub request: Option<BlobId>,
}

impl RecallRead<'_> {
    fn source_text<'a>(
        &'a mut self,
        kernel: &SessionKernel,
        blob: &'a StoredBlob,
    ) -> Result<Option<&'a str>, KernelError> {
        let bytes = if blob.payload_evicted {
            let Some((id, bytes)) = self.fetched else {
                self.request = Some(blob.id);
                return Ok(None);
            };
            // A different source may have won since the store read began.
            if id != blob.id {
                return Ok(None);
            }
            if bytes.len() != blob.original_byte_len
                || hash_blob(kernel.tenant(), &blob.kind.to_canonical_bytes(), bytes) != id
            {
                return Err(KernelError::LineageViolation(
                    "recall payload does not match source".into(),
                ));
            }
            bytes
        } else {
            &blob.bytes
        };
        Ok(std::str::from_utf8(bytes).ok())
    }

    pub(crate) fn expand(
        &mut self,
        kernel: &SessionKernel,
        b: &BranchState,
        plan: &Projection<'_>,
        history: &mut [RenderedBlock],
        remaining: &mut u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        let Some(query) = plan.query.as_ref().filter(|_| *remaining > 0) else {
            return Ok(());
        };
        // Only an explicit search hit. Never widen curated notes, work
        // records, verification handles, stubs or the current conversation.
        for item in &plan.candidates {
            if !item.automatic
                || item.priority != HISTORY_PRIORITY
                || item.trust != TrustMask::from_tier(AuthorityTier::Assistant)
                || !b.work.recent.contains(&item.source)
            {
                continue;
            }
            let Some(quote) = item.quote.as_deref() else {
                continue;
            };
            let Some(block) = history.iter_mut().find(|x| {
                x.source_handle == Some(item.source)
                    && x.text
                        .strip_prefix(&item.label)
                        .and_then(|s| s.strip_prefix(' '))
                        == Some(quote)
            }) else {
                continue;
            };
            let entry = b.handles.get(&item.source).expect("selected history");
            let [span] = entry.sources.as_slice() else {
                continue;
            };
            let Some(blob) = kernel.blobs.get(&span.blob_id) else {
                continue;
            };
            if span.verification
                || blob.kind != BlobKind::TurnText
                || blob.authority != AuthorityTier::Assistant
                || blob.original_byte_len <= quote.len()
                || blob.original_byte_len > 32 * 1024
                || span.byte_range != (0..blob.original_byte_len as u64)
                || kernel.redacted_blobs.contains(&blob.id)
                || !blob
                    .sensitivity
                    .can_egress_to(kernel.config.compactor_stage_max_sensitivity)
                || b.work.obsolete(item.source, &b.clock)
                || b.l0
                    .iter()
                    .any(|p| matches!(p, Piece::Verbatim(v) if v.handle == Some(item.source)))
            {
                continue;
            }
            let Some(text) = self.source_text(kernel, blob)? else {
                break;
            };
            let room = block.guard_tokens + *remaining;
            let measure = |s: &str| counts(s, estimator, &kernel.calibrator);
            let label = &item.label;
            if let Some(candidate) =
                crate::assembler::expand(text, item.source, query, quote, room, |s| {
                    measure(&format!("{label} {s}")).1
                })
            {
                let expanded = format!("{label} {candidate}");
                let (tokens, cost) = measure(&expanded);
                if cost <= room {
                    *remaining = room - cost;
                    block.text = expanded;
                    block.calibrated_tokens = tokens;
                    block.guard_tokens = cost;
                }
            }
            break;
        }
        Ok(())
    }
}

impl SessionKernel {
    pub(super) fn projection<'a>(
        &'a self,
        b: &'a BranchState,
        ViewOptions {
            focus,
            ranking,
            draft_link,
        }: ViewOptions<'_>,
    ) -> Result<Projection<'a>, KernelError> {
        let explicit_query = ranking.map(|(q, _)| q);
        let ranking = ranking
            .map(|(q, model)| (EvidenceQuery::new(q), model))
            .filter(|(query, _)| !query.is_empty());
        let drafts = if let Some(link) = draft_link {
            let Some((query, _)) = ranking
                .as_ref()
                .filter(|_| self.config.index_history && focus.is_none())
            else {
                return Err(KernelError::InvalidConfig(
                    "draft link requires indexed history and an explicit query without focus"
                        .into(),
                ));
            };
            Some((self.draft_pair(b, link)?, query))
        } else {
            None
        };
        let mut plan = Projection {
            retired: &b.work.retired,
            stale: BTreeSet::new(),
            live_checks: BTreeSet::new(),
            outdated: &b.work.outdated,
            stale_turns: BTreeSet::new(),
            query: None,
            revision: None,
            comparison: None,
            candidates: Vec::new(),
        };
        let mut add = |id: HandleId,
                       label: String,
                       priority: i8,
                       automatic: bool,
                       stale: bool,
                       link: Option<Link<'a>>| {
            let Some(entry) = b.handles.get(&id) else {
                return;
            };
            let Some(src) = entry.sources.first() else {
                return;
            };
            if self.redacted_blobs.contains(&src.blob_id) || b.work.retired.contains(&id) {
                return;
            }
            let Some(blob) = self.blobs.get(&src.blob_id) else {
                return;
            };
            if stale {
                plan.stale.insert(id);
                if !src.verification {
                    plan.stale_turns.insert(entry.created_turn);
                }
            }
            // Only quote complete short text. Longer evidence is available by handle.
            let quote = (!stale
                && !blob.preview.is_empty()
                && blob.preview.len() == blob.original_byte_len
                && !matches!(
                    blob.kind,
                    BlobKind::Binary { .. } | BlobKind::Redacted { .. }
                ))
            .then_some(blob.preview.as_str());
            plan.candidates.push(Candidate {
                link,
                priority,
                score: ranking
                    .as_ref()
                    .filter(|_| priority >= 3 && !automatic)
                    .map_or(0, |(q, m)| {
                        m.score(q.features(&blob.preview, blob.authority == AuthorityTier::User))
                    }),
                source: id,
                turn: entry.created_turn,
                label: format!("[{label} {id}]"),
                quote: quote.map(Into::into),
                automatic,
                trust: TrustMask::from_tier(AuthorityTier::Assistant)
                    .union(TrustMask::from_tier(blob.authority)),
            });
        };
        for item in self.work_items(b.id)? {
            use WorkStatus::*;
            if matches!(item.status, Passed | Failed) {
                plan.live_checks.insert(item.source);
            }
            let (status, mut priority) = match item.status {
                Stale => ("stale, recheck", 0),
                Due => ("due", 0),
                Failed => ("failed", 1),
                Waiting => ("waiting", 2),
                Passed => ("passed", 3),
                Resolved => continue,
                Active => match item.kind {
                    WorkKind::Decision => ("decision", 1),
                    WorkKind::Goal => ("goal", 1),
                    WorkKind::Hypothesis => ("hypothesis", 4),
                    WorkKind::RejectedAttempt => ("rejected", 3),
                    WorkKind::ScopeResult => ("outcome", 3),
                    _ => ("observation", 4),
                },
            };
            if focus.is_some_and(|f| in_scope(item.key, f)) {
                // An unrelated, newer stale check must not win a tie with explicit focus.
                priority = -1;
            }
            let (label, link) = match item.kind {
                WorkKind::Obligation { after: Some(dep) }
                    if matches!(item.status, Waiting | Due) =>
                {
                    let due = item.status == Due;
                    let label = if due {
                        format!("{} due", item.key)
                    } else {
                        format!("{} waiting for {dep}", item.key)
                    };
                    let due_label =
                        due.then(|| format!("[{} due after {dep} {}]", item.key, item.source));
                    (
                        label,
                        Some(Link::After {
                            key: dep,
                            due_label,
                        }),
                    )
                }
                WorkKind::Verification { .. } => (
                    format!("{} {status}", item.key),
                    Some(Link::Check(item.key)),
                ),
                _ => (format!("{} {status}", item.key), None),
            };
            add(
                item.source,
                label,
                priority,
                false,
                item.status == Stale,
                link,
            );
        }
        for (source, label, priority) in [
            (b.work.request, "user request", 1),
            (
                b.work
                    .user_correction
                    .filter(|id| Some(*id) != b.work.request),
                "prior user correction",
                1,
            ),
            (b.work.correction, "assistant note", 2),
        ] {
            if let Some(id) = source
                && !b.work.records.values().any(|r| r.source == id)
            {
                add(id, label.into(), priority, true, false, None);
            }
        }
        // Keep a linked rule and its prerequisites in a single budget unit.
        // A short view can retain the handles without implying a partial rule.
        let mut linked = BTreeSet::new();
        if !b.note_terms.is_empty() || self.config.index_history {
            let request = b.work.request.and_then(|id| b.handles.get(&id));
            let limit = self.config.compactor_stage_max_sensitivity;
            let query = explicit_query
                .or_else(|| {
                    let blob = self.blobs.get(&request?.sources.first()?.blob_id)?;
                    blob.sensitivity
                        .can_egress_to(limit)
                        .then_some(blob.preview.as_str())
                })
                .unwrap_or_default();
            let before = if focus.is_some() || explicit_query.is_some() {
                u64::MAX
            } else {
                request.map_or(0, |e| e.created_turn)
            };
            let prior = self.select_notes(b, query, focus, before, limit);
            if prior.is_empty() && self.config.index_history && focus.is_none() {
                let matches =
                    self.historical_matches(b, query, before, limit, 12, explicit_query.is_none());
                plan.revision = matches.revision;
                plan.comparison = drafts.and_then(|(pair, q)| pair.comparison(q, &matches));
                for (rank, p) in matches.evidence.into_iter().enumerate() {
                    let entry = b.handles.get(&p.handle).expect("indexed source");
                    plan.candidates.push(Candidate {
                        link: None,
                        priority: HISTORY_PRIORITY,
                        score: -(rank as i32),
                        source: p.handle,
                        turn: entry.created_turn,
                        label: if p.text.is_none() {
                            format!("[recheck {}]", p.handle)
                        } else {
                            format!(
                                "[past {:?} turn {} {}]",
                                p.authority, entry.created_turn, p.handle
                            )
                        },
                        quote: p.text.map(Into::into),
                        automatic: true,
                        trust: TrustMask::from_tier(AuthorityTier::Assistant)
                            .union(TrustMask::from_tier(p.authority)),
                    });
                }
            }
            if let Some(root) = prior.first() {
                linked.extend(prior.iter().filter_map(|p| {
                    b.handles
                        .get(&p.handle)
                        .map(|entry| entry.sources[0].blob_id)
                }));
                let unresolved = prior.iter().any(|p| p.text.is_none());
                let status = if unresolved { "recheck" } else { "historical" };
                let handles = prior
                    .iter()
                    .map(|p| p.handle.to_string())
                    .collect::<Vec<_>>()
                    .join(" ");
                let quote = (!unresolved).then(|| {
                    prior
                        .iter()
                        .map(|p| {
                            format!(
                                "{:?} {:?}",
                                p.authority,
                                p.text.as_deref().unwrap_or_default()
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                        .into()
                });
                plan.candidates.push(Candidate {
                    link: None,
                    priority: 2,
                    score: 0,
                    source: root.handle,
                    turn: b.handles.get(&root.handle).expect("checked").created_turn,
                    label: format!("[{status} {handles}]"),
                    quote,
                    automatic: false,
                    trust: prior
                        .iter()
                        .fold(TrustMask::from_tier(AuthorityTier::Assistant), |t, p| {
                            t.union(TrustMask::from_tier(p.authority))
                        }),
                });
            }
        }
        if !self.config.index_history
            && let Some((query, model)) = &ranking
        {
            let mut seen = linked;
            seen.extend(b.work.records.values().map(|r| r.blob));
            let mut best = Vec::with_capacity(6);
            for &id in b.work.recent.iter().rev() {
                let Some(entry) = b.handles.get(&id) else {
                    continue;
                };
                let [span] = entry.sources.as_slice() else {
                    continue;
                };
                let Some(blob) = self.blobs.get(&span.blob_id) else {
                    continue;
                };
                if self.redacted_blobs.contains(&blob.id)
                    || !matches!(
                        blob.authority,
                        AuthorityTier::User | AuthorityTier::Assistant
                    )
                    || !matches!(blob.kind, BlobKind::TurnText)
                    || !blob
                        .sensitivity
                        .can_egress_to(self.config.compactor_stage_max_sensitivity)
                    || !seen.insert(blob.id)
                    || b.work.retired.contains(&id)
                    || [b.work.request, b.work.user_correction, b.work.correction]
                        .contains(&Some(id))
                {
                    continue;
                }
                let features = query.features(&blob.preview, blob.authority == AuthorityTier::User);
                if features[3] == 0 {
                    continue;
                }
                let score = model.score(features);
                let pos = best.partition_point(|c: &Candidate| c.score >= score);
                if pos < 5 {
                    best.insert(
                        pos,
                        Candidate {
                            link: None,
                            priority: HISTORY_PRIORITY,
                            score,
                            source: id,
                            turn: entry.created_turn,
                            label: format!("[past {:?} excerpt {id}]", blob.authority),
                            quote: Some(blob.preview.as_str().into()),
                            automatic: true,
                            trust: TrustMask::from_tier(AuthorityTier::Assistant)
                                .union(TrustMask::from_tier(blob.authority)),
                        },
                    );
                    best.truncate(5);
                }
            }
            plan.candidates.extend(best);
        }
        plan.candidates
            .sort_by_key(|c| (c.priority, std::cmp::Reverse((c.score, c.turn))));
        plan.query = ranking.map(|(query, _)| query);
        Ok(plan)
    }
}
