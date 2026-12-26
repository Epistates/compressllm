//! Building the work notes of a conversation checkpoint (see [`compressllm_core::fold`]) without a model,
//! and checking a model's rewrite of them.
//!
//! The notes quote rather than paraphrase: commands, paths, error lines and the latest
//! conclusion keep their original text up to fixed limits, and Tier-0 evidence keeps failure
//! lines, exit codes and other exact values from the folded tool output.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use compressllm_core::{
    AtomId, BlobId, BlobKind, Checkpoint, TokenEstimator, clip_chars, ecc::DeterministicEcc,
    ecc::DroppedLiteral, ecc::EccVerdict, ecc::PolarityMismatch, evidence::Evidence, keep_ends,
    segment::LogicalAtom,
};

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
#[derive(Debug, Default)]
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
