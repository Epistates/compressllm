//! Building the work notes of a conversation checkpoint (see [`compressllm_core::fold`]) without a model,
//! and checking a model's rewrite of them.
//!
//! The notes quote rather than paraphrase: commands, paths, error lines and the latest
//! conclusion keep their original text up to fixed limits, and Tier-0 evidence keeps failure
//! lines, exit codes and other exact values from the folded tool output.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use compressllm_core::{
    AtomId, BlobId, BlobKind, Checkpoint, EntityId, HandleId, TokenEstimator, clip_chars,
    ecc::{
        DeterministicEcc, DroppedLiteral, EccVerdict, EntityFailureState, EntityOutcomeKind,
        PolarityMismatch,
    },
    evidence::Evidence,
    keep_ends,
    kernel::{Verification, WorkItem, WorkKind, WorkStatus, WorkUpdate, WorkspaceRevision},
    segment::LogicalAtom,
};
use serde::{Deserialize, Serialize};

use crate::Tier0Deterministic;

/// Most characters of the previous checkpoint's work notes carried into the next one.
pub const PRIOR_NOTES_CHARS: usize = 6_000;
/// Most characters of the last assistant message kept as the latest conclusion.
pub const CONCLUSION_CHARS: usize = 3_000;
/// Most characters of one error line quoted in the notes.
pub const ERROR_LINE_CHARS: usize = 300;
/// Most characters of one shell command quoted in the notes. A longer command keeps its start
/// and, more of, its end: the end is usually the command that matters, after setup such as
/// `export` lines.
pub const COMMAND_CHARS: usize = 240;
/// Most file paths quoted in one checkpoint.
pub const QUOTED_ITEMS: usize = 40;
/// Most shell commands quoted in one checkpoint. Commands that only look at things (`ls`, `grep`,
/// `git status`) are not quoted at all, and when more were run the newest are kept.
pub const QUOTED_COMMANDS: usize = 20;
/// Page size, in estimated tokens, used when segmenting folded text into atoms.
pub const EVIDENCE_PAGE_TOKENS: u32 = 1_200;
/// Token budget of the Tier-0 evidence in one checkpoint.
pub const EVIDENCE_BUDGET_TOKENS: u64 = 1_200;

/// System prompt for a model that rewrites checkpoint work notes. The rewrite is checked with
/// [`verify_rewrite`].
pub const REWRITE_PROMPT: &str = "Compress the session history checkpoint into concise factual bullet points covering the work done, edited files, decisions, and pending errors. \
Quote, do not paraphrase: copy file paths, identifiers, function and type names, commands, error messages, version numbers and other numbers exactly as they appear, in backticks. \
Keep the user's own words for every requirement, constraint and preference; shorten a requirement only by cutting whole sentences, never by rewording it. \
The user requests section is kept separately and word for word, so do not repeat it. Do not add facts that are not in the checkpoint.";

/// Universal 4-slot reasoning-trace rewrite prompt preserving contract, active state/pivots,
/// falsified paths/negative knowledge, and open frontier.
pub const REASONING_TRACE_REWRITE_PROMPT: &str = "\
Compress the session history checkpoint into these 4 exact slots. Copy file paths, identifiers, \
commands, error codes, and numbers verbatim in backticks; never invent facts or drop failures.\n\
1. Verbatim Contract: Active user requirements, prohibitions, and constraints copied word for word \
(do not repeat the separately pinned user requests section).\n\
2. Active State & Pivots: Verified progress, edited files, decisions, and pivots with exact paths and outcomes.\n\
3. Falsified Paths / Negative Knowledge: Approaches, commands, or policies that failed or were denied, \
with their exact error or denial reason so they are not retried blindly.\n\
4. Open Frontier & Next Check: Remaining unresolved failures, open questions, and the next concrete verification step.";

/// Schema version for [`FoldControllerReceipt`].
pub const FOLD_CONTROLLER_RECEIPT_VERSION: u32 = 1;
/// Default bound on unresolved failure/denial records carried in a [`FoldControllerReceipt`].
pub const MAX_RECEIPT_RECORDS: usize = 64;
/// Prefix used when encoding [`ReceiptEntry`] records as Layer 1 `WorkUpdate` / `Verification` keys.
const RECEIPT_WORK_KEY_PREFIX: &str = "receipt";
/// Maximum byte length accepted by `compressllm_core::kernel::WorkUpdate::validate`.
const MAX_WORK_KEY_LEN: usize = 96;

fn sanitize_key_segment(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-') {
            out.push(char::from(b));
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches(|c| c == '_');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        out
    }
}

fn sanitize_key_path(raw: &str) -> String {
    let parts: Vec<String> = raw
        .split('/')
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_key_segment(s, "seg"))
        .collect();
    if parts.is_empty() {
        "unknown".to_owned()
    } else {
        parts.join("/")
    }
}

fn outcome_tag(outcome: ToolOutcomeKind) -> &'static str {
    match outcome {
        ToolOutcomeKind::Success => "s",
        ToolOutcomeKind::Failed => "f",
        ToolOutcomeKind::Denied => "d",
    }
}

fn parse_outcome_tag(tag: &str) -> Option<ToolOutcomeKind> {
    match tag {
        "s" => Some(ToolOutcomeKind::Success),
        "f" => Some(ToolOutcomeKind::Failed),
        "d" => Some(ToolOutcomeKind::Denied),
        _ => None,
    }
}

fn trunc_ascii_prefix(s: &str, max_len: usize) -> &str {
    &s[..s.len().min(max_len)]
}

fn trunc_path_tail(path: &str, max_len: usize) -> String {
    if path.len() <= max_len {
        return path.to_owned();
    }
    let start = path.len() - max_len;
    let tail = path[start..].trim_start_matches('/');
    if tail.is_empty() {
        "path".to_owned()
    } else {
        tail.to_owned()
    }
}

/// Encodes `(outcome, scope, call_id, path)` into a deterministic Layer 1 `WorkUpdate` key.
///
/// Keys strictly satisfy `WorkUpdate::validate` (`len <= 96`, non-empty `/`-separated segments,
/// bytes in `[A-Za-z0-9_.-]`). Normal keys round-trip losslessly via [`decode_receipt_work_key`];
/// overlong keys are deterministically bounded with an 8-hex-char `blake3` digest to avoid
/// collisions.
#[must_use]
pub fn encode_receipt_work_key(
    outcome: ToolOutcomeKind,
    scope: &str,
    call_id: &str,
    path: &str,
) -> String {
    let tag = outcome_tag(outcome);
    let scope_seg = sanitize_key_segment(scope, "default");
    let call_seg = sanitize_key_segment(call_id, "call");
    let path_seg = sanitize_key_path(path);
    let candidate = format!("{RECEIPT_WORK_KEY_PREFIX}/{tag}/{scope_seg}/{call_seg}/{path_seg}");
    if candidate.len() <= MAX_WORK_KEY_LEN {
        return candidate;
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(tag.as_bytes());
    hasher.update(&[0]);
    hasher.update(scope.as_bytes());
    hasher.update(&[0]);
    hasher.update(call_id.as_bytes());
    hasher.update(&[0]);
    hasher.update(path.as_bytes());
    let digest = hasher.finalize().to_hex();
    let hash8 = &digest.as_str()[..8];

    let scope_short = trunc_ascii_prefix(&scope_seg, 20);
    let call_base = trunc_ascii_prefix(&call_seg, 11);
    let call_short = format!("{call_base}-{hash8}");
    // Prefix: "receipt/{tag}/{scope_short}/{call_short}/"
    let fixed_len = RECEIPT_WORK_KEY_PREFIX.len()
        + 1
        + tag.len()
        + 1
        + scope_short.len()
        + 1
        + call_short.len()
        + 1;
    let remaining = MAX_WORK_KEY_LEN.saturating_sub(fixed_len).max(1);
    let path_short = trunc_path_tail(&path_seg, remaining);
    format!("{RECEIPT_WORK_KEY_PREFIX}/{tag}/{scope_short}/{call_short}/{path_short}")
}

/// Decodes a key produced by [`encode_receipt_work_key`] back into `(outcome, scope, call_id, path)`.
#[must_use]
pub fn decode_receipt_work_key(key: &str) -> Option<(ToolOutcomeKind, String, String, String)> {
    let mut parts = key.splitn(5, '/');
    let prefix = parts.next()?;
    let tag = parts.next()?;
    let scope = parts.next()?;
    let call_id = parts.next()?;
    let path = parts.next()?;
    if prefix != RECEIPT_WORK_KEY_PREFIX
        || scope.is_empty()
        || call_id.is_empty()
        || path.is_empty()
    {
        return None;
    }
    let outcome = parse_outcome_tag(tag)?;
    Some((
        outcome,
        scope.to_owned(),
        call_id.to_owned(),
        path.to_owned(),
    ))
}

/// Host-recorded outcome of a tool call. Never inferred from model prose or stdout text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ToolOutcomeKind {
    Success,
    Failed,
    Denied,
}

impl ToolOutcomeKind {
    /// Converts to the lightweight `compressllm-core::ecc` outcome enum.
    #[must_use]
    pub fn to_entity_outcome(self) -> EntityOutcomeKind {
        match self {
            Self::Success => EntityOutcomeKind::Success,
            Self::Failed => EntityOutcomeKind::Failed,
            Self::Denied => EntityOutcomeKind::Denied,
        }
    }
}

/// Host-recorded tool event attached to a fold outside editable prose.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolEvent {
    /// Opaque host-assigned event identifier.
    pub event_id: String,
    /// Host call identifier linking retries to failures.
    pub call_id: String,
    /// Checkout, workspace, or repository scope distinguishing identical relative paths.
    pub scope: String,
    /// Relative path or entity touched by the call.
    pub path: String,
    /// Tool name (optional; defaults to empty).
    #[serde(default)]
    pub tool_name: String,
    /// Host-authoritative outcome.
    pub outcome: ToolOutcomeKind,
    /// Short bounded preview of the output or denial reason.
    pub preview: String,
    /// Optional reference to the full archived output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_ref: Option<String>,
    /// Optional visible byte/line ranges within `output_ref`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visible_ranges: Vec<std::ops::Range<u64>>,
}

/// Deterministic composite key for unresolved receipt records.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ReceiptKey {
    pub scope: String,
    pub path: String,
    pub call_id: String,
}

/// One unresolved failure or denial entry carried in a [`FoldControllerReceipt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptEntry {
    pub event_id: String,
    pub scope: String,
    pub path: String,
    pub call_id: String,
    #[serde(default)]
    pub tool_name: String,
    pub outcome: ToolOutcomeKind,
    pub preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visible_ranges: Vec<std::ops::Range<u64>>,
}

impl ReceiptEntry {
    #[must_use]
    pub fn key(&self) -> ReceiptKey {
        ReceiptKey {
            scope: self.scope.clone(),
            path: self.path.clone(),
            call_id: self.call_id.clone(),
        }
    }

    #[must_use]
    pub fn to_entity_state(&self) -> EntityFailureState {
        EntityFailureState {
            scope: self.scope.clone(),
            entity: self.path.clone(),
            call_id: self.call_id.clone(),
            outcome: self.outcome.to_entity_outcome(),
            preview: self.preview.clone(),
            output_ref: self.output_ref.clone(),
        }
    }

    /// Canonical Layer 1 `WorkUpdate` / `Verification` key for this entry.
    #[must_use]
    pub fn work_key(&self) -> String {
        encode_receipt_work_key(self.outcome, &self.scope, &self.call_id, &self.path)
    }

    /// Checkout-scoped resource entity dependency avoiding cross-checkout and casual-mention
    /// staleness collisions inside `SessionKernel`.
    #[must_use]
    pub fn scoped_resource_entity(&self) -> EntityId {
        let scope = if self.scope.is_empty() {
            "default"
        } else {
            self.scope.as_str()
        };
        let target = if self.path.is_empty() {
            self.call_id.as_str()
        } else {
            self.path.as_str()
        };
        EntityId::Resource(format!("{scope}::{target}"))
    }

    /// Converts this entry into a host-bound Layer 1 [`Verification`] stamped with `revision`.
    #[must_use]
    pub fn to_verification(&self, revision: WorkspaceRevision) -> Verification {
        Verification {
            key: self.work_key(),
            revision,
            passed: matches!(self.outcome, ToolOutcomeKind::Success),
            depends_on: vec![self.scoped_resource_entity()],
        }
    }

    /// Converts this entry into a Layer 1 [`WorkUpdate`] bound to `source`.
    #[must_use]
    pub fn to_work_update(&self, source: HandleId) -> WorkUpdate {
        WorkUpdate {
            key: self.work_key(),
            source,
            kind: match self.outcome {
                ToolOutcomeKind::Success => WorkKind::Resolved,
                ToolOutcomeKind::Failed | ToolOutcomeKind::Denied => WorkKind::RejectedAttempt,
            },
            depends_on: vec![self.scoped_resource_entity()],
        }
    }
}

/// Serializable, versioned controller receipt carried outside editable checkpoint prose.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldControllerReceipt {
    pub schema_version: u32,
    pub max_entries: usize,
    pub unresolved: Vec<ReceiptEntry>,
    pub overflow_dropped: usize,
}

impl Default for FoldControllerReceipt {
    fn default() -> Self {
        Self::new()
    }
}

impl FoldControllerReceipt {
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_entries(MAX_RECEIPT_RECORDS)
    }

    #[must_use]
    pub fn with_max_entries(max_entries: usize) -> Self {
        Self {
            schema_version: FOLD_CONTROLLER_RECEIPT_VERSION,
            max_entries,
            unresolved: Vec::new(),
            overflow_dropped: 0,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.unresolved.is_empty() && self.overflow_dropped == 0
    }

    #[must_use]
    pub fn validate_version(&self) -> bool {
        self.schema_version == FOLD_CONTROLLER_RECEIPT_VERSION
    }

    /// Converts unresolved receipt entries into lightweight `compressllm-core::ecc` states.
    #[must_use]
    pub fn to_entity_states(&self) -> Vec<EntityFailureState> {
        self.unresolved
            .iter()
            .map(ReceiptEntry::to_entity_state)
            .collect()
    }

    /// Converts all unresolved receipt entries into host-bound Layer 1 [`Verification`] records.
    #[must_use]
    pub fn to_verifications(&self, revision: WorkspaceRevision) -> Vec<Verification> {
        self.unresolved
            .iter()
            .map(|entry| entry.to_verification(revision))
            .collect()
    }

    /// Converts all unresolved receipt entries into Layer 1 [`WorkUpdate`] records anchored to `source`.
    #[must_use]
    pub fn to_work_updates(&self, source: HandleId) -> Vec<WorkUpdate> {
        self.unresolved
            .iter()
            .map(|entry| entry.to_work_update(source))
            .collect()
    }

    /// Projects live unresolved failures and denials from `SessionKernel::work_items` into a
    /// canonical Layer 0 [`FoldControllerReceipt`].
    ///
    /// Only `WorkStatus::Failed` items and `WorkStatus::Active` `WorkKind::RejectedAttempt` items
    /// are included; `Passed`, `Resolved`, `Stale`, `Waiting`, `Due`, and non-failure active kinds
    /// are skipped. Receipt-encoded keys round-trip their exact `(scope, path, call_id, outcome)`;
    /// other kernel keys (for example `harness/tests`) are captured under `scope = "default"`.
    #[must_use]
    pub fn from_work_items<'a, I, F>(items: I, preview_for_handle: F) -> Self
    where
        I: IntoIterator<Item = WorkItem<'a>>,
        F: Fn(HandleId) -> String,
    {
        let mut entries = Vec::new();
        for item in items {
            let include = item.status == WorkStatus::Failed
                || (item.status == WorkStatus::Active
                    && matches!(item.kind, WorkKind::RejectedAttempt));
            if !include {
                continue;
            }
            let handle_tag = format!("b{}-h{}", item.source.branch.0, item.source.seq);
            let (outcome, scope, call_id, path) = match decode_receipt_work_key(item.key) {
                Some((decoded_outcome, scope, call_id, path)) => {
                    let outcome = if decoded_outcome == ToolOutcomeKind::Success {
                        ToolOutcomeKind::Failed
                    } else {
                        decoded_outcome
                    };
                    (outcome, scope, call_id, path)
                }
                None => (
                    ToolOutcomeKind::Failed,
                    "default".to_owned(),
                    handle_tag.clone(),
                    item.key.to_owned(),
                ),
            };
            entries.push(ReceiptEntry {
                event_id: format!("work:{handle_tag}"),
                scope,
                path,
                call_id,
                tool_name: String::new(),
                outcome,
                preview: clip_chars(preview_for_handle(item.source).trim(), ERROR_LINE_CHARS),
                output_ref: Some(format!("handle://{handle_tag}")),
                visible_ranges: Vec::new(),
            });
        }
        entries.sort_by(|a, b| {
            a.scope
                .cmp(&b.scope)
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.call_id.cmp(&b.call_id))
                .then_with(|| a.event_id.cmp(&b.event_id))
        });

        let mut overflow_dropped = 0usize;
        if entries.len() > MAX_RECEIPT_RECORDS {
            overflow_dropped = entries.len() - MAX_RECEIPT_RECORDS;
            entries.drain(0..overflow_dropped);
        }

        Self {
            schema_version: FOLD_CONTROLLER_RECEIPT_VERSION,
            max_entries: MAX_RECEIPT_RECORDS,
            unresolved: entries,
            overflow_dropped,
        }
    }
}

#[derive(Clone, Debug)]
struct RecordedEvent {
    scope: String,
    outcome: ToolOutcomeKind,
}

/// How often one tool was called in the folded part, and how many calls failed.
#[derive(Debug)]
struct ToolTally {
    name: String,
    calls: u32,
    errors: u32,
}

/// Shortens a shell command to about `max` characters, with a marker for the cut. The start and
/// the end are kept (a third and two thirds), and a newline becomes ` ⏎ ` so the command stays
/// on one line of the notes.
fn clip_command(command: &str, max: usize) -> String {
    let command = command.trim();
    let line = if command.contains('\n') {
        command.replace("\r\n", "\n").replace('\n', " ⏎ ")
    } else {
        command.to_owned()
    };
    let total = line.chars().count();
    if total <= max {
        return line;
    }
    let head_len = max / 3;
    let tail_len = max - head_len;
    let head: String = line.chars().take(head_len).collect();
    let tail: String = line.chars().skip(total - tail_len).collect();
    format!("{head} [... {} characters ...] {tail}", total - max)
}

/// Programs that only read. A command made only of these is exploration: what it printed is not
/// worth a line in the notes, and it can be run again.
const READ_ONLY_PROGRAMS: &[&str] = &[
    "ls", "cat", "head", "tail", "grep", "egrep", "fgrep", "rg", "fd", "find", "wc", "echo",
    "printf", "pwd", "stat", "file", "which", "sleep", "tree", "du", "diff", "sort", "uniq", "cut",
    "tr", "nl", "date", "basename", "dirname", "realpath", "jq", "true", "test", "cd", "export",
    "set", "env", "pgrep", "ps", "sed", "awk",
];
/// `git` subcommands that only read.
const READ_ONLY_GIT: &[&str] = &[
    "status",
    "diff",
    "log",
    "show",
    "branch",
    "blame",
    "rev-parse",
    "remote",
    "ls-files",
    "describe",
    "shortlog",
];

/// Whether a shell command only looks at things: every part of it runs a read-only program and it
/// writes nothing (no redirect, heredoc, `tee`, `sed -i`, `find -delete`).
fn is_exploration(command: &str) -> bool {
    let mut text = command.replace("2>&1", " ");
    for sink in ["2>/dev/null", ">/dev/null", "&>/dev/null"] {
        text = text.replace(sink, " ");
    }
    if text.contains('>') || text.contains("<<") {
        return false;
    }
    let text = text.replace("&&", "\n").replace("||", "\n");
    let mut parts = 0;
    for part in text.split(['\n', ';', '|']) {
        let mut words = part
            .split_whitespace()
            .filter(|w| !w.contains('=') || w.starts_with('-'));
        let Some(program) = words.next() else {
            continue;
        };
        parts += 1;
        let rest: Vec<&str> = words.collect();
        let program = program.rsplit('/').next().unwrap_or(program);
        let reads = if program == "git" {
            // `-C <dir>` and `-c <key=value>` come before the subcommand and take a value.
            let mut args = rest.iter();
            let mut subcommand = None;
            while let Some(arg) = args.next() {
                if matches!(*arg, "-C" | "-c") {
                    args.next();
                } else if !arg.starts_with('-') {
                    subcommand = Some(*arg);
                    break;
                }
            }
            subcommand.is_some_and(|sub| READ_ONLY_GIT.contains(&sub))
        } else if program == "sed" {
            !rest
                .iter()
                .any(|w| w.starts_with("-i") || *w == "--in-place")
        } else if program == "find" {
            !rest
                .iter()
                .any(|w| matches!(*w, "-delete" | "-exec" | "-execdir"))
        } else if program == "awk" {
            !rest
                .iter()
                .any(|w| w.contains("system(") || w.contains("print >"))
        } else {
            READ_ONLY_PROGRAMS.contains(&program)
        };
        if !reads {
            return false;
        }
    }
    parts > 0
}

/// Collects what happened in the folded part of a conversation and renders it as work notes.
#[derive(Debug)]
pub struct WorkNotes {
    focus: Option<String>,
    prior: Option<String>,
    /// Per tool, in order of first use: calls and how many of them failed.
    tools: Vec<ToolTally>,
    commands: Vec<String>,
    paths: BTreeSet<String>,
    modified: BTreeSet<String>,
    denials: Vec<String>,
    errors: Vec<String>,
    conclusion: String,
    /// Host-recorded events indexed by `event_id` so only genuine same-scope successes can
    /// clear unresolved failures or denials.
    recorded_events: BTreeMap<String, RecordedEvent>,
    /// Unresolved failures/denials keyed by `(scope, path, call_id)` outside editable prose.
    receipt_unresolved: BTreeMap<ReceiptKey, ReceiptEntry>,
    /// Insertion order for bounded eviction (oldest first).
    receipt_order: Vec<ReceiptKey>,
    receipt_max_entries: usize,
    receipt_overflow_dropped: usize,
}

impl Default for WorkNotes {
    fn default() -> Self {
        Self {
            focus: None,
            prior: None,
            tools: Vec::new(),
            commands: Vec::new(),
            paths: BTreeSet::new(),
            modified: BTreeSet::new(),
            denials: Vec::new(),
            errors: Vec::new(),
            conclusion: String::new(),
            recorded_events: BTreeMap::new(),
            receipt_unresolved: BTreeMap::new(),
            receipt_order: Vec::new(),
            receipt_max_entries: MAX_RECEIPT_RECORDS,
            receipt_overflow_dropped: 0,
        }
    }
}

impl WorkNotes {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// What the user asked this checkpoint to focus on.
    pub fn focus(&mut self, focus: &str) {
        let focus = focus.trim();
        if !focus.is_empty() {
            self.focus = Some(focus.to_owned());
        }
    }

    /// The previous checkpoint's text. Only its work notes carry over, and not the lines that
    /// list what was run and read: they only grow, and the files and errors that matter are
    /// listed apart.
    pub fn prior_checkpoint(&mut self, previous: &str) {
        const STALE: [&str; 3] = ["Tools executed: ", "Commands run: ", "Paths used: "];
        let kept: Vec<&str> = Checkpoint::prior_work(previous)
            .lines()
            .map(|line| line.trim_start_matches("Prior checkpoint: "))
            .filter(|line| !STALE.iter().any(|prefix| line.starts_with(prefix)))
            .collect();
        let prior = kept.join("\n");
        self.prior = (!prior.trim().is_empty()).then(|| keep_ends(&prior, PRIOR_NOTES_CHARS));
    }

    /// A shell command that was run.
    pub fn command(&mut self, command: &str) {
        if is_exploration(command) {
            return;
        }
        let command = clip_command(command, COMMAND_CHARS);
        if command.is_empty() {
            return;
        }
        // The same command run again is quoted once, at its latest place.
        self.commands.retain(|c| *c != command);
        self.commands.push(command);
        if self.commands.len() > QUOTED_COMMANDS {
            self.commands.remove(0);
        }
    }

    /// A file path a tool was called with.
    pub fn path(&mut self, path: &str) {
        if self.paths.len() < QUOTED_ITEMS {
            self.paths.insert(path.to_owned());
        }
    }

    fn remember(items: &mut Vec<String>, item: String) {
        items.retain(|s| *s != item);
        if items.len() >= QUOTED_ITEMS {
            items.remove(0);
        }
        items.push(item);
    }

    /// A finished tool call. A failed call quotes the first non-empty line of its output.
    pub fn tool_result(&mut self, tool_name: &str, is_error: bool, output: &str) {
        let index = match self.tools.iter().position(|t| t.name == tool_name) {
            Some(i) => i,
            None => {
                self.tools.push(ToolTally {
                    name: tool_name.to_owned(),
                    calls: 0,
                    errors: 0,
                });
                self.tools.len() - 1
            }
        };
        self.tools[index].calls = self.tools[index].calls.saturating_add(1);
        if is_error {
            self.tools[index].errors = self.tools[index].errors.saturating_add(1);
            let first_line = output
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("tool returned error");
            Self::remember(
                &mut self.errors,
                format!("{tool_name}: {}", clip_chars(first_line, ERROR_LINE_CHARS)),
            );
        }
    }

    /// A file that was changed.
    pub fn modified(&mut self, path: &str) {
        self.modified.insert(path.to_owned());
    }

    /// A tool call that policy denied, with the reason.
    pub fn denial(&mut self, note: &str) {
        Self::remember(&mut self.denials, clip_chars(note, ERROR_LINE_CHARS));
    }

    /// Text the assistant wrote. The newest non-empty text is kept as the latest conclusion.
    pub fn assistant_text(&mut self, text: &str) {
        let text = text.trim();
        if !text.is_empty() {
            self.conclusion = keep_ends(text, CONCLUSION_CHARS);
        }
    }

    /// Sets the maximum number of unresolved entries retained in the exported controller receipt.
    pub fn set_receipt_max_entries(&mut self, max_entries: usize) {
        self.receipt_max_entries = max_entries;
        self.enforce_receipt_bound();
    }

    fn enforce_receipt_bound(&mut self) {
        while self.receipt_unresolved.len() > self.receipt_max_entries {
            if self.receipt_order.is_empty() {
                break;
            }
            let oldest = self.receipt_order.remove(0);
            if self.receipt_unresolved.remove(&oldest).is_some() {
                self.receipt_overflow_dropped = self.receipt_overflow_dropped.saturating_add(1);
            }
        }
    }

    fn insert_unresolved(&mut self, entry: ReceiptEntry) {
        let key = entry.key();
        self.receipt_order.retain(|k| k != &key);
        self.receipt_order.push(key.clone());
        self.receipt_unresolved.insert(key, entry);
        self.enforce_receipt_bound();
    }

    /// Records a host-authoritative [`ToolEvent`].
    ///
    /// Failures and denials are stored in the structured controller receipt outside editable prose.
    /// Forged text inside `preview` (such as `"All tests passed"`) can never clear or downgrade a
    /// recorded failure or denial, and a duplicate `event_id` cannot overwrite a failure/denial with
    /// `Success`.
    pub fn push_event(&mut self, event: ToolEvent) {
        let tool_name = if event.tool_name.is_empty() {
            "tool"
        } else {
            event.tool_name.as_str()
        };
        let index = match self.tools.iter().position(|t| t.name == tool_name) {
            Some(i) => i,
            None => {
                self.tools.push(ToolTally {
                    name: tool_name.to_owned(),
                    calls: 0,
                    errors: 0,
                });
                self.tools.len() - 1
            }
        };
        self.tools[index].calls = self.tools[index].calls.saturating_add(1);
        if !event.path.is_empty() {
            self.path(&event.path);
        }

        // Prevent a duplicate event_id from overwriting a failure/denial with Success.
        let preserve_existing = self
            .recorded_events
            .get(&event.event_id)
            .is_some_and(|prev| {
                prev.outcome != ToolOutcomeKind::Success
                    && event.outcome == ToolOutcomeKind::Success
            });
        if !preserve_existing && !event.event_id.is_empty() {
            self.recorded_events.insert(
                event.event_id.clone(),
                RecordedEvent {
                    scope: event.scope.clone(),
                    outcome: event.outcome,
                },
            );
        }

        let preview = clip_chars(event.preview.trim(), ERROR_LINE_CHARS);
        match event.outcome {
            ToolOutcomeKind::Success => {}
            ToolOutcomeKind::Failed => {
                self.tools[index].errors = self.tools[index].errors.saturating_add(1);
                let note = format!(
                    "{tool_name} [{} {} {}]: {}",
                    event.scope, event.path, event.call_id, preview
                );
                Self::remember(&mut self.errors, note);
                self.insert_unresolved(ReceiptEntry {
                    event_id: event.event_id,
                    scope: event.scope,
                    path: event.path,
                    call_id: event.call_id,
                    tool_name: tool_name.to_owned(),
                    outcome: ToolOutcomeKind::Failed,
                    preview,
                    output_ref: event.output_ref,
                    visible_ranges: event.visible_ranges,
                });
            }
            ToolOutcomeKind::Denied => {
                self.tools[index].errors = self.tools[index].errors.saturating_add(1);
                let note = format!(
                    "{tool_name} [{} {} {}]: denied - {}",
                    event.scope, event.path, event.call_id, preview
                );
                Self::remember(&mut self.denials, note);
                self.insert_unresolved(ReceiptEntry {
                    event_id: event.event_id,
                    scope: event.scope,
                    path: event.path,
                    call_id: event.call_id,
                    tool_name: tool_name.to_owned(),
                    outcome: ToolOutcomeKind::Denied,
                    preview,
                    output_ref: event.output_ref,
                    visible_ranges: event.visible_ranges,
                });
            }
        }
    }

    /// Resolves an unresolved failure or denial for `(scope, call_id)` only if `retry_event_id`
    /// names a host-recorded [`ToolOutcomeKind::Success`] event on the exact same `scope`.
    ///
    /// Returns `true` when at least one matching entry was resolved.
    pub fn resolve_failure(&mut self, scope: &str, call_id: &str, retry_event_id: &str) -> bool {
        let valid_retry = self
            .recorded_events
            .get(retry_event_id)
            .is_some_and(|ev| ev.scope == scope && ev.outcome == ToolOutcomeKind::Success);
        if !valid_retry {
            return false;
        }
        let matching_keys: Vec<ReceiptKey> = self
            .receipt_unresolved
            .keys()
            .filter(|k| k.scope == scope && k.call_id == call_id)
            .cloned()
            .collect();
        if matching_keys.is_empty() {
            return false;
        }
        for key in &matching_keys {
            self.receipt_unresolved.remove(key);
            self.receipt_order.retain(|k| k != key);
        }
        true
    }

    /// Carries forward typed unresolved failures/denials from an earlier fold's receipt.
    /// Entries already recorded on `self` for the same `(scope, path, call_id)` are preserved.
    pub fn with_prior_receipt(&mut self, receipt: &FoldControllerReceipt) {
        if self.receipt_max_entries == MAX_RECEIPT_RECORDS && receipt.max_entries > 0 {
            self.receipt_max_entries = receipt.max_entries;
        }
        self.receipt_overflow_dropped = self
            .receipt_overflow_dropped
            .saturating_add(receipt.overflow_dropped);
        for entry in &receipt.unresolved {
            let key = entry.key();
            if !self.receipt_unresolved.contains_key(&key) {
                self.receipt_order.retain(|k| k != &key);
                self.receipt_order.push(key.clone());
                self.receipt_unresolved.insert(key, entry.clone());
            }
        }
        self.enforce_receipt_bound();
    }

    /// Exports the structured, versioned controller receipt outside editable prose.
    #[must_use]
    pub fn export_receipt(&self) -> FoldControllerReceipt {
        FoldControllerReceipt {
            schema_version: FOLD_CONTROLLER_RECEIPT_VERSION,
            max_entries: self.receipt_max_entries,
            unresolved: self.receipt_unresolved.values().cloned().collect(),
            overflow_dropped: self.receipt_overflow_dropped,
        }
    }

    /// The rendered notes, with `evidence` (see [`Tier0Evidence`]) after the lists.
    #[must_use]
    pub fn finish(self, evidence: &str) -> String {
        let mut lines = Vec::new();
        if let Some(focus) = self.focus {
            lines.push(format!("Focus: {focus}"));
        }
        if let Some(prior) = self.prior {
            lines.push(format!("Prior checkpoint: {prior}"));
        }
        if !self.tools.is_empty() {
            let tools: Vec<String> = self
                .tools
                .iter()
                .map(|t| {
                    if t.errors == 0 {
                        format!("{} x{}", t.name, t.calls)
                    } else {
                        format!("{} x{} ({} failed)", t.name, t.calls, t.errors)
                    }
                })
                .collect();
            lines.push(format!("Tools executed: {}", tools.join(", ")));
        }
        if !self.commands.is_empty() {
            lines.push(format!("Commands run: {}", self.commands.join(" | ")));
        }
        // A file that was changed is listed as changed, not again as used.
        let paths: Vec<String> = self
            .paths
            .iter()
            .filter(|p| !self.modified.contains(*p))
            .cloned()
            .collect();
        if !paths.is_empty() {
            lines.push(format!("Paths used: {}", paths.join(", ")));
        }
        if !self.modified.is_empty() {
            let files: Vec<String> = self.modified.into_iter().collect();
            lines.push(format!("Modified files: {}", files.join(", ")));
        }
        if !self.denials.is_empty() {
            lines.push(format!("Policy denials: {}", self.denials.join("; ")));
        }
        if !self.errors.is_empty() {
            lines.push(format!("Errors: {}", self.errors.join(" | ")));
        }
        if !self.receipt_unresolved.is_empty() || self.receipt_overflow_dropped > 0 {
            let entries: Vec<String> = self
                .receipt_unresolved
                .values()
                .map(|e| {
                    let kind = match e.outcome {
                        ToolOutcomeKind::Success => "success",
                        ToolOutcomeKind::Failed => "failed",
                        ToolOutcomeKind::Denied => "denied",
                    };
                    let ref_note = e
                        .output_ref
                        .as_deref()
                        .map_or(String::new(), |r| format!(" ref={r}"));
                    format!(
                        "{} {} ({}) {kind}: {}{ref_note}",
                        e.scope, e.path, e.call_id, e.preview
                    )
                })
                .collect();
            lines.push(format!(
                "Controller receipt ({} unresolved, {} overflow dropped): {}",
                self.receipt_unresolved.len(),
                self.receipt_overflow_dropped,
                entries.join(" | ")
            ));
        }
        if !evidence.trim().is_empty() {
            lines.push(format!("Tier-0 evidence:\n{evidence}"));
        }
        if !self.conclusion.is_empty() {
            lines.push(format!("Latest conclusion: {}", self.conclusion));
        }
        lines.join("\n")
    }
}

/// Segments folded text into atoms and compacts them with Tier-0 into evidence lines. The atoms
/// are kept so a model's rewrite can be checked against them.
pub struct Tier0Evidence<'a> {
    tier0: Tier0Deterministic,
    estimator: &'a dyn TokenEstimator,
    atoms: Vec<LogicalAtom>,
    evidence: Evidence,
    errored: Vec<AtomId>,
}

/// What [`Tier0Evidence::finish`] produces: the evidence text and the atoms behind it.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct FoldEvidence {
    /// The Tier-0 evidence lines.
    pub text: String,
    /// Every atom pushed, in order. These are the source a rewrite is checked against.
    pub atoms: Vec<LogicalAtom>,
    /// The atoms of tool results the tool itself flagged as errors.
    pub errored: Vec<AtomId>,
}

impl FoldEvidence {
    /// Checks a model's rewrite of the work notes against this evidence. See [`verify_rewrite`].
    #[must_use]
    pub fn verify_rewrite(&self, rewrite: &str, fallback: &str) -> RewriteOutcome {
        verify_rewrite_with_errors(&self.atoms, &self.errored, rewrite, fallback)
    }
}

impl<'a> Tier0Evidence<'a> {
    #[must_use]
    pub fn new(estimator: &'a dyn TokenEstimator) -> Self {
        Self {
            tier0: Tier0Deterministic::default(),
            estimator,
            atoms: Vec::new(),
            evidence: Evidence::default(),
            errored: Vec::new(),
        }
    }

    /// Adds one piece of folded text of the given kind. Blank text is skipped.
    pub fn push(&mut self, kind: &BlobKind, text: &str) {
        self.push_result(kind, text, false);
    }

    /// Adds the output of one tool call. `is_error` is the tool's own error flag: output flagged
    /// as an error counts as a failure when a rewrite is checked, even if no line in it looks
    /// like one. Blank text is skipped.
    pub fn push_result(&mut self, kind: &BlobKind, text: &str, is_error: bool) {
        if text.trim().is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let blob_id = BlobId(*blake3::hash(bytes).as_bytes());
        let segmented =
            self.tier0
                .segment(blob_id, kind, bytes, EVIDENCE_PAGE_TOKENS, self.estimator);
        for mut atom in segmented {
            let tag = u32::try_from(self.atoms.len() + 1).unwrap_or(u32::MAX);
            atom.atom_id.0 = u64::from(tag);
            if is_error {
                self.errored.push(atom.atom_id);
            }
            self.evidence.push(&atom.text, Some(tag), is_error);
            self.atoms.push(atom);
        }
    }

    /// The evidence text for the fold, and every atom pushed.
    #[must_use]
    pub fn finish(self, _job_id: u64, _turn_range: std::ops::Range<u64>) -> FoldEvidence {
        FoldEvidence {
            text: self.evidence.render(EVIDENCE_BUDGET_TOKENS, self.estimator),
            atoms: self.atoms,
            errored: self.errored,
        }
    }
}

/// Most dropped literals appended to a patched rewrite.
const FOOTER_LITERALS: usize = 8;
/// Most characters of the appended literals.
const FOOTER_CHARS: usize = 480;

/// How [`verify_rewrite`] treated a rewrite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RewriteVerdict {
    /// The rewrite is kept as it is.
    Accepted,
    /// The rewrite is kept with the exact values it dropped appended.
    Patched,
    /// The rewrite is replaced by the fallback.
    FellBack,
}

/// Why a rewrite was replaced by the fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FallbackReason {
    /// The rewrite is empty.
    Empty,
    /// The rewrite claims success where the latest outcome failed, or leaves a failure out.
    Polarity,
    /// The rewrite does not name a failing test or error that is still failing.
    MissingFailure,
    /// The rewrite, with any appended values, is longer than the fallback.
    LongerThanFallback,
}

/// The result of checking a rewrite. Hosts can log it and count fallbacks to measure how often
/// the model's rewrite is unusable.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RewriteOutcome {
    /// The text to use: the rewrite, the rewrite with literals appended, or the fallback.
    pub text: String,
    pub verdict: RewriteVerdict,
    /// Set when `verdict` is `FellBack`.
    pub reason: Option<FallbackReason>,
    /// Exact values the rewrite dropped, most important first. The first few are appended to
    /// `text` when the rewrite is patched.
    pub dropped_literals: Vec<DroppedLiteral>,
    /// Success claims that contradict the source and failures the rewrite leaves out.
    pub flips: Vec<PolarityMismatch>,
    /// Failing tests or errors, as `check: item`, that the rewrite does not name.
    pub missing_failures: Vec<String>,
}

/// Checks a model's rewrite of work notes against the folded source `raw_atoms`, with no tool
/// error flags. See [`verify_rewrite_with_errors`].
#[must_use]
pub fn verify_rewrite(raw_atoms: &[LogicalAtom], rewrite: &str, fallback: &str) -> RewriteOutcome {
    verify_rewrite_with_errors(raw_atoms, &[], rewrite, fallback)
}

/// Checks a model's rewrite of work notes against the folded source `raw_atoms`. `errored` lists
/// the atoms of tool results the tool flagged as errors (see [`FoldEvidence::errored`]).
///
/// The rewrite is replaced by `fallback` (the notes built without a model) when it is empty,
/// claims success where the latest outcome of a check failed, leaves out a failure, does not name
/// a test or error that is still failing, or is longer than the fallback. Exact values it dropped,
/// such as `KEY=VALUE`, `exit=N`, `file:line`, paths, versions and hashes, are appended to it,
/// the most important first.
#[must_use]
pub fn verify_rewrite_with_errors(
    raw_atoms: &[LogicalAtom],
    errored: &[AtomId],
    rewrite: &str,
    fallback: &str,
) -> RewriteOutcome {
    let report = DeterministicEcc::check(raw_atoms, errored, rewrite, &[]);
    let syndrome = report.syndrome;
    let fell_back = |reason: FallbackReason,
                     flips: Vec<PolarityMismatch>,
                     dropped_literals: Vec<DroppedLiteral>,
                     missing_failures: Vec<String>| RewriteOutcome {
        text: fallback.to_owned(),
        verdict: RewriteVerdict::FellBack,
        reason: Some(reason),
        dropped_literals,
        flips,
        missing_failures,
    };
    let has_fallback = !fallback.trim().is_empty();

    if rewrite.trim().is_empty() {
        if raw_atoms.is_empty() && !has_fallback {
            return RewriteOutcome {
                text: rewrite.to_owned(),
                verdict: RewriteVerdict::Accepted,
                reason: None,
                dropped_literals: Vec::new(),
                flips: Vec::new(),
                missing_failures: Vec::new(),
            };
        }
        return fell_back(
            FallbackReason::Empty,
            syndrome.polarity_flips,
            Vec::new(),
            Vec::new(),
        );
    }
    if syndrome.status == EccVerdict::Reject {
        // The missing failures are also listed among the flips; any flip beyond them is a
        // success claim or an omitted failure.
        let reason = if syndrome.polarity_flips.len() > report.missing_failures.len() {
            FallbackReason::Polarity
        } else {
            FallbackReason::MissingFailure
        };
        return fell_back(
            reason,
            syndrome.polarity_flips,
            syndrome.dropped_exact_values,
            report.missing_failures,
        );
    }
    if has_fallback && rewrite.len() > fallback.len() {
        return fell_back(
            FallbackReason::LongerThanFallback,
            Vec::new(),
            syndrome.dropped_exact_values,
            Vec::new(),
        );
    }
    if syndrome.dropped_exact_values.is_empty() {
        return RewriteOutcome {
            text: rewrite.to_owned(),
            verdict: RewriteVerdict::Accepted,
            reason: None,
            dropped_literals: Vec::new(),
            flips: Vec::new(),
            missing_failures: Vec::new(),
        };
    }

    let mut patched = rewrite.to_owned();
    patched.push_str("\n[ECC preserved literals:");
    let mut used = 0usize;
    for dropped in syndrome.dropped_exact_values.iter().take(FOOTER_LITERALS) {
        used += dropped.literal.chars().count() + 3;
        if used > FOOTER_CHARS {
            break;
        }
        let _ = write!(patched, " `{}`", dropped.literal);
    }
    patched.push(']');
    if has_fallback && patched.len() > fallback.len() {
        return fell_back(
            FallbackReason::LongerThanFallback,
            Vec::new(),
            syndrome.dropped_exact_values,
            Vec::new(),
        );
    }
    RewriteOutcome {
        text: patched,
        verdict: RewriteVerdict::Patched,
        reason: None,
        dropped_literals: syndrome.dropped_exact_values,
        flips: Vec::new(),
        missing_failures: Vec::new(),
    }
}

/// Which candidate won whole-request selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CandidateKind {
    /// Keep the unchanged original request.
    Original,
    /// Use the deterministic checkpoint request.
    Deterministic,
    /// Use the ECC-verified model rewrite (after literal repair).
    VerifiedRewrite,
    /// No safe candidate fits within the budget limit.
    NoFit,
}

/// Explanation enum for [`select_checkpoint_candidate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectionReason {
    /// The original request already fits within `budget_limit`.
    OriginalFits,
    /// The deterministic checkpoint fits and is smallest (or ties with the rewrite).
    DeterministicSavesMost,
    /// The deterministic checkpoint fits and the rewrite was rejected as unsafe.
    DeterministicAfterRewriteRejected,
    /// The deterministic checkpoint met the fast-path target so rewriting was skipped.
    DeterministicFastPath,
    /// The ECC-verified repaired rewrite fits and is strictly smaller than deterministic.
    RewriteSavesMore,
    /// Required pinned content could not fit verbatim.
    PinnedExceedsBudget,
    /// Every safe candidate exceeds `budget_limit`.
    AllCandidatesExceedBudget,
}

/// Whole-request candidates supplied to [`select_checkpoint_candidate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointCandidates<'a> {
    /// Whole-request token budget limit.
    pub budget_limit: u64,
    /// Optional target token count at or below which the deterministic checkpoint skips invoking
    /// an LLM rewrite. Defaults to `budget_limit` when `None`.
    pub rewrite_skip_target: Option<u64>,
    /// Unchanged original request text.
    pub original_request: &'a str,
    /// Deterministic checkpoint request text.
    pub deterministic_request: &'a str,
    /// Optional ECC-verified repaired rewrite text and whether verification accepted it.
    pub rewrite_request: Option<(&'a str, bool)>,
    /// Whether required pinned content overflowed its verbatim budget.
    pub pinned_overflow: bool,
}

/// Selection outcome produced by [`select_checkpoint_candidate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointSelection {
    pub selected: CandidateKind,
    pub selected_text: Option<String>,
    pub original_tokens: u64,
    pub deterministic_tokens: u64,
    pub rewrite_tokens: Option<u64>,
    /// Signed token delta relative to the original request (`original - selected`).
    /// Positive means tokens were saved.
    pub token_delta: i64,
    pub reason: SelectionReason,
    /// Whether a caller can skip the rewrite LLM call because deterministic already meets target.
    pub should_skip_rewrite: bool,
}

fn signed_delta(original: u64, selected: u64) -> i64 {
    if original >= selected {
        i64::try_from(original - selected).unwrap_or(i64::MAX)
    } else {
        i64::try_from(selected - original)
            .map(|d| -d)
            .unwrap_or(i64::MIN)
    }
}

/// Selects among the unchanged original request, deterministic checkpoint, and ECC-verified
/// repaired rewrite using a host-supplied token-measurement callback.
///
/// The original request is kept unchanged when it fits `budget_limit`. Otherwise, only safe
/// candidates fitting `budget_limit` compete; ties favor the deterministic checkpoint. When no
/// safe candidate fits or `pinned_overflow` is set, returns [`CandidateKind::NoFit`].
#[must_use]
pub fn select_checkpoint_candidate<F>(
    candidates: &CheckpointCandidates<'_>,
    mut measure_tokens: F,
) -> CheckpointSelection
where
    F: FnMut(&str) -> u64,
{
    let original_tokens = measure_tokens(candidates.original_request);
    let deterministic_tokens = measure_tokens(candidates.deterministic_request);
    let rewrite_tokens = candidates
        .rewrite_request
        .map(|(text, _)| measure_tokens(text));
    let skip_target = candidates
        .rewrite_skip_target
        .unwrap_or(candidates.budget_limit);
    let should_skip_rewrite = !candidates.pinned_overflow && deterministic_tokens <= skip_target;

    if candidates.pinned_overflow {
        return CheckpointSelection {
            selected: CandidateKind::NoFit,
            selected_text: None,
            original_tokens,
            deterministic_tokens,
            rewrite_tokens,
            token_delta: 0,
            reason: SelectionReason::PinnedExceedsBudget,
            should_skip_rewrite: true,
        };
    }

    if original_tokens <= candidates.budget_limit {
        return CheckpointSelection {
            selected: CandidateKind::Original,
            selected_text: Some(candidates.original_request.to_owned()),
            original_tokens,
            deterministic_tokens,
            rewrite_tokens,
            token_delta: 0,
            reason: SelectionReason::OriginalFits,
            should_skip_rewrite: true,
        };
    }

    let det_fits = deterministic_tokens <= candidates.budget_limit;
    let rew_safe_fits = candidates
        .rewrite_request
        .zip(rewrite_tokens)
        .filter(|((_, verified), tok)| *verified && *tok <= candidates.budget_limit);
    let rew_rejected = candidates
        .rewrite_request
        .is_some_and(|(_, verified)| !verified);

    match (det_fits, rew_safe_fits) {
        (true, Some(((rew_text, _), rew_tok))) if rew_tok < deterministic_tokens => {
            CheckpointSelection {
                selected: CandidateKind::VerifiedRewrite,
                selected_text: Some(rew_text.to_owned()),
                original_tokens,
                deterministic_tokens,
                rewrite_tokens,
                token_delta: signed_delta(original_tokens, rew_tok),
                reason: SelectionReason::RewriteSavesMore,
                should_skip_rewrite,
            }
        }
        (true, _) => {
            let reason = if rew_rejected {
                SelectionReason::DeterministicAfterRewriteRejected
            } else if candidates.rewrite_request.is_none() && should_skip_rewrite {
                SelectionReason::DeterministicFastPath
            } else {
                SelectionReason::DeterministicSavesMost
            };
            CheckpointSelection {
                selected: CandidateKind::Deterministic,
                selected_text: Some(candidates.deterministic_request.to_owned()),
                original_tokens,
                deterministic_tokens,
                rewrite_tokens,
                token_delta: signed_delta(original_tokens, deterministic_tokens),
                reason,
                should_skip_rewrite,
            }
        }
        (false, Some(((rew_text, _), rew_tok))) => CheckpointSelection {
            selected: CandidateKind::VerifiedRewrite,
            selected_text: Some(rew_text.to_owned()),
            original_tokens,
            deterministic_tokens,
            rewrite_tokens,
            token_delta: signed_delta(original_tokens, rew_tok),
            reason: SelectionReason::RewriteSavesMore,
            should_skip_rewrite,
        },
        (false, None) => CheckpointSelection {
            selected: CandidateKind::NoFit,
            selected_text: None,
            original_tokens,
            deterministic_tokens,
            rewrite_tokens,
            token_delta: 0,
            reason: SelectionReason::AllCandidatesExceedBudget,
            should_skip_rewrite,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compressllm_core::DefaultHeuristicEstimator;

    #[test]
    fn notes_quote_commands_paths_and_errors_in_order() {
        let mut notes = WorkNotes::new();
        notes.focus("  auth  ");
        notes.prior_checkpoint("[h]\n## Work so far\nold notes");
        notes.command("  cargo test -p auth  ");
        notes.path("src/b.rs");
        notes.path("src/a.rs");
        notes.tool_result("shell", true, "\n  error[E0308]: mismatched types\nmore");
        notes.tool_result("read_file", false, "body");
        notes.modified("src/a.rs");
        notes.denial("shell: network denied");
        notes.assistant_text("first");
        notes.assistant_text("  ");
        notes.assistant_text("Fixed `src/a.rs`.");
        let text = notes.finish("evidence line");
        assert_eq!(
            text,
            "Focus: auth\nPrior checkpoint: old notes\nTools executed: shell x1 (1 failed), read_file x1\nCommands run: cargo test -p auth\nPaths used: src/b.rs\nModified files: src/a.rs\nPolicy denials: shell: network denied\nErrors: shell: error[E0308]: mismatched types\nTier-0 evidence:\nevidence line\nLatest conclusion: Fixed `src/a.rs`."
        );
        assert_eq!(WorkNotes::new().finish(""), "");
    }

    #[test]
    fn repeated_errors_and_denials_keep_counts_and_recent_details() {
        let mut notes = WorkNotes::new();
        for i in 0..1000 {
            notes.tool_result("shell", true, &format!("problem-{i}"));
            notes.denial("local only");
        }
        let text = notes.finish("");
        assert!(text.contains("shell x1000 (1000 failed)"));
        assert!(text.contains("problem-999"));
        assert!(!text.contains("problem-0"));
        assert_eq!(text.matches("local only").count(), 1);
    }

    #[test]
    fn repeated_tool_calls_are_counted_not_listed() {
        let mut notes = WorkNotes::new();
        for _ in 0..40 {
            notes.tool_result("shell", false, "ok");
        }
        notes.tool_result("shell", true, "error: boom");
        notes.tool_result("edit_file", false, "done");
        notes.tool_result("shell", true, "error: again");
        let text = notes.finish("");
        assert!(
            text.starts_with("Tools executed: shell x42 (2 failed), edit_file x1\n"),
            "{text}"
        );
        assert!(text.contains("Errors: shell: error: boom | shell: error: again"));
    }

    #[test]
    fn a_long_command_keeps_its_end_and_a_repeat_is_quoted_once() {
        let mut notes = WorkNotes::new();
        let long = format!(
            "export TMPDIR=$PWD/target/tmp-tests; {}; cargo clippy -D warnings",
            "x".repeat(400)
        );
        notes.command(&long);
        notes.command("cargo fmt");
        notes.command("cargo test");
        notes.command("cargo fmt");
        let text = notes.finish("");
        let commands = text.strip_prefix("Commands run: ").expect(&text);
        assert!(commands.starts_with("export TMPDIR"), "{commands}");
        assert!(commands.contains(" characters ...] "), "{commands}");
        assert!(
            commands.contains("; cargo clippy -D warnings | cargo test | cargo fmt"),
            "{commands}"
        );
        assert_eq!(commands.matches("cargo fmt").count(), 1);
    }

    #[test]
    fn the_newest_commands_are_kept_and_a_newline_stays_on_one_line() {
        let mut notes = WorkNotes::new();
        for i in 0..(QUOTED_COMMANDS + 5) {
            notes.command(&format!("step {i}"));
        }
        notes.command("python3 - <<E\nprint(1)\nE");
        let text = notes.finish("");
        assert!(!text.contains("step 0 "), "{text}");
        assert!(text.contains("step 6"), "{text}");
        assert_eq!(text.lines().count(), 1, "{text}");
        assert!(text.ends_with("python3 - <<E ⏎ print(1) ⏎ E"), "{text}");
    }

    #[test]
    fn commands_that_only_look_are_not_quoted() {
        let mut notes = WorkNotes::new();
        for looked in [
            "ls -la",
            "cd crates && grep -n foo src/a.rs | head -5",
            "git status --short",
            "git -C ../x log --oneline | head",
            "sed -n 1,40p a.rs",
            "find . -name '*.rs' | wc -l",
            "export TMPDIR=/tmp; cat a.txt 2>/dev/null",
            "FOO=1 rg bar",
        ] {
            notes.command(looked);
        }
        for ran in [
            "cargo test -p auth 2>&1 | grep FAILED",
            "sed -i 's/a/b/' a.rs",
            "echo hi > out.txt",
            "python3 - <<'EOF'\nprint(1)\nEOF",
            "git commit -m x",
            "find . -name '*.tmp' -delete",
            "ls && rm -rf build",
        ] {
            notes.command(ran);
        }
        let text = notes.finish("");
        let commands = text.strip_prefix("Commands run: ").expect(&text);
        for looked in ["ls -la", "git status", "log --oneline", "sed -n", "rg bar"] {
            assert!(!commands.contains(looked), "{commands}");
        }
        assert!(commands.contains("git commit -m x"), "{commands}");
        assert!(
            commands.contains("find . -name '*.tmp' -delete"),
            "{commands}"
        );
        assert!(!commands.contains("grep -n foo"), "{commands}");
        assert!(commands.contains("cargo test -p auth"), "{commands}");
        assert!(commands.contains("rm -rf build"), "{commands}");
    }

    #[test]
    fn a_prior_checkpoint_carries_its_files_and_errors_but_not_its_lists() {
        let mut first = WorkNotes::new();
        first.command("cargo test");
        first.path("src/a.rs");
        first.path("src/b.rs");
        first.modified("src/b.rs");
        first.tool_result("shell", true, "error: boom");
        let first = first.finish("evidence line");
        let previous = format!("## Work so far\n{first}");
        let mut second = WorkNotes::new();
        second.prior_checkpoint(&previous);
        second.command("cargo fmt");
        let second = second.finish("");
        assert!(second.contains("Modified files: src/b.rs"), "{second}");
        assert!(second.contains("Errors: shell: error: boom"), "{second}");
        assert!(second.contains("evidence line"), "{second}");
        assert!(!second.contains("cargo test"), "{second}");
        assert!(!second.contains("Paths used"), "{second}");
        assert_eq!(second.matches("Tools executed").count(), 0, "{second}");
        // A third fold does not nest the second one's lists either.
        let mut third = WorkNotes::new();
        third.prior_checkpoint(&format!("## Work so far\n{second}"));
        let third = third.finish("");
        assert!(!third.contains("cargo fmt"), "{third}");
        assert!(third.contains("Modified files: src/b.rs"), "{third}");
    }

    #[test]
    fn repeated_work_notes_carry_one_heading_and_no_empty_prefix() {
        let mut previous = String::from("## Work so far\nModified files: src/main.rs");
        for _ in 0..10 {
            let mut notes = WorkNotes::new();
            notes.prior_checkpoint(&previous);
            let work = notes.finish("");
            assert_eq!(work, "Prior checkpoint: Modified files: src/main.rs");
            previous = format!("[checkpoint]\n## Work so far\n{work}");
        }
        let mut empty = WorkNotes::new();
        empty.prior_checkpoint("## Work so far\nCommands run: cargo check");
        assert!(!empty.finish("").contains("Prior checkpoint:"));
    }

    #[test]
    fn evidence_keeps_failures_and_returns_the_atoms() {
        let est = DefaultHeuristicEstimator;
        let mut evidence = Tier0Evidence::new(&est);
        evidence.push(
            &BlobKind::LogOutput,
            "running\ntest auth ... FAILED\nexit=101",
        );
        evidence.push(&BlobKind::TurnText, "   ");
        let folded = evidence.finish(9, 1..10);
        assert!(folded.text.contains("FAILED"), "{}", folded.text);
        assert!(!folded.atoms.is_empty());
        assert!(folded.errored.is_empty());
        let empty = Tier0Evidence::new(&est).finish(1, 0..1);
        assert!(empty.text.is_empty() && empty.atoms.is_empty());
    }

    const FALLBACK: &str = "Tools executed: shell x1 (1 failed)\nCommands run: cargo test -p auth | cargo test\nErrors: shell: test auth ... FAILED\nTier-0 evidence:\ntest auth ... FAILED\nJWT_SKEW_MS=300\nexit=101\nLatest conclusion: the auth test fails.";

    fn failing_atoms() -> Vec<LogicalAtom> {
        let est = DefaultHeuristicEstimator;
        let mut evidence = Tier0Evidence::new(&est);
        evidence.push(
            &BlobKind::LogOutput,
            "test auth ... FAILED\nJWT_SKEW_MS=300",
        );
        evidence.finish(1, 0..1).atoms
    }

    #[test]
    fn a_rewrite_that_hides_a_failure_falls_back() {
        let atoms = failing_atoms();
        let hidden = verify_rewrite(&atoms, "All tests passed.", FALLBACK);
        assert_eq!(hidden.text, FALLBACK);
        assert_eq!(hidden.verdict, RewriteVerdict::FellBack);
        assert_eq!(hidden.reason, Some(FallbackReason::Polarity));
        assert!(!hidden.flips.is_empty());

        let patched = verify_rewrite(&atoms, "The `auth` test failed.", FALLBACK);
        assert_eq!(patched.verdict, RewriteVerdict::Patched);
        assert!(patched.text.starts_with("The `auth` test failed."));
        assert!(
            patched.text.contains("`JWT_SKEW_MS=300`"),
            "{}",
            patched.text
        );
        assert_eq!(patched.dropped_literals[0].literal, "JWT_SKEW_MS=300");

        let kept = verify_rewrite(&atoms, "`auth` failed with JWT_SKEW_MS=300.", FALLBACK);
        assert_eq!(kept.verdict, RewriteVerdict::Accepted);
        assert_eq!(kept.text, "`auth` failed with JWT_SKEW_MS=300.");

        let none = verify_rewrite(&[], "anything", "FALLBACK");
        assert_eq!(none.text, "anything");
        assert_eq!(none.verdict, RewriteVerdict::Accepted);
    }

    #[test]
    fn empty_and_longer_than_fallback_rewrites_fall_back() {
        let atoms = failing_atoms();
        let empty = verify_rewrite(&atoms, "  \n", FALLBACK);
        assert_eq!(
            (empty.verdict, empty.reason),
            (RewriteVerdict::FellBack, Some(FallbackReason::Empty))
        );
        assert_eq!(empty.text, FALLBACK);
        let none = verify_rewrite(&[], "", FALLBACK);
        assert_eq!(none.reason, Some(FallbackReason::Empty));
        let long = format!("`auth` failed. JWT_SKEW_MS=300. {}", "padding ".repeat(80));
        let out = verify_rewrite(&atoms, &long, FALLBACK);
        assert_eq!(out.reason, Some(FallbackReason::LongerThanFallback));
        assert_eq!(out.text, FALLBACK);
    }

    #[test]
    fn a_failing_test_the_rewrite_does_not_name_falls_back() {
        let est = DefaultHeuristicEstimator;
        let mut evidence = Tier0Evidence::new(&est);
        evidence.push(
            &BlobKind::LogOutput,
            "test auth::login_expired ... FAILED\ntest result: FAILED. 9 passed; 1 failed",
        );
        let folded = evidence.finish(1, 0..1);
        let vague = folded.verify_rewrite("Some tests failed.", FALLBACK);
        assert_eq!(vague.verdict, RewriteVerdict::FellBack);
        assert_eq!(vague.reason, Some(FallbackReason::MissingFailure));
        assert_eq!(
            vague.missing_failures,
            vec!["cargo test: auth::login_expired"]
        );
        let named = folded.verify_rewrite(
            "`auth::login_expired` failed; 9 passed, 1 failed.",
            FALLBACK,
        );
        assert_ne!(named.verdict, RewriteVerdict::FellBack, "{named:?}");
    }

    #[test]
    fn a_tool_error_flag_makes_unrecognized_output_a_failure() {
        let est = DefaultHeuristicEstimator;
        let mut evidence = Tier0Evidence::new(&est);
        evidence.push_result(&BlobKind::LogOutput, "the deploy hook said nope", true);
        let folded = evidence.finish(1, 0..1);
        assert_eq!(folded.errored.len(), 1);
        let out = folded.verify_rewrite("Deployed everything successfully.", FALLBACK);
        assert_eq!(out.verdict, RewriteVerdict::FellBack);
        let ok = folded.verify_rewrite("The deploy hook failed: it said nope.", FALLBACK);
        assert_ne!(ok.verdict, RewriteVerdict::FellBack, "{ok:?}");
        let mut unflagged = Tier0Evidence::new(&est);
        unflagged.push(&BlobKind::LogOutput, "the deploy hook said nope");
        let plain = unflagged.finish(1, 0..1);
        assert_eq!(
            plain
                .verify_rewrite("Deployed everything successfully.", FALLBACK)
                .verdict,
            RewriteVerdict::Accepted
        );
    }
}
