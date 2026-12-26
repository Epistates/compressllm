//! Structured outcome signals in tool output: exit codes, test-runner summaries, compiler
//! errors, tracebacks and the like. They tell the verifier which checks were failing at the end
//! of the folded history, not only whether a failure word occurred somewhere.
//!
//! Each signal belongs to a check, named by a key such as `cargo test` or `pytest`. A later pass
//! of the same check clears an earlier failure of it. Unattributed failures (a panic, `fatal:`,
//! an `error:` line, a nonzero exit code) belong to the process group, which any later pass of any
//! check clears.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::segment::LogicalAtom;
use crate::types::AtomId;

/// Most failing items kept per check.
const MAX_ITEMS: usize = 64;
/// Most characters of one failing item.
const ITEM_CHARS: usize = 200;

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex")
}

macro_rules! lazy_re {
    ($name:ident, $pattern:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| re($pattern));
    };
}

lazy_re!(ANSI, r"\x1b\[[0-9;?]*[A-Za-z]");
lazy_re!(
    EXIT,
    r"(?i)\bexit(?:ed)?\s*(?:[=:]|(?:with\s+)?(?:code|status)\s*[=:]?|with\s+)\s*(-?\d+)\b"
);
lazy_re!(CARGO_RESULT, r"^test result: (ok|FAILED)\b");
lazy_re!(CARGO_TEST_FAILED, r"^test (\S+) \.\.\. FAILED\b");
lazy_re!(CARGO_ERROR, r"^error: (?:test failed|\d+ targets? failed)");
lazy_re!(RUSTC_ERROR, r"^error(?:\[E\d{4,5}\])?: ");
lazy_re!(CARGO_FINISHED, r"^\s*Finished\s+\S+");
lazy_re!(
    PYTEST_SUMMARY,
    r"(?i)^[=\s]*(?:\d+ (?:failed|passed|skipped|errors?|xfailed|xpassed|warnings?|deselected|rerun)(?:,\s*|\s+and\s+)?)+\s+in\s+[\d.]+s\b"
);
lazy_re!(
    COUNT,
    r"(?i)\b(\d+) (failed|failing|errors?|passed|passing)\b"
);
lazy_re!(PYTEST_FAILED, r"^(?:FAILED|ERROR) (\S+)");
lazy_re!(PYTEST_HEADER, r"^_{2,}\s+(\S.*?)\s+_{2,}$");
lazy_re!(UNITTEST_FAILED, r"^FAILED \((?:failures|errors)=\d+");
lazy_re!(UNITTEST_ITEM, r"^(?:FAIL|ERROR): (\S+ \(\S+\))");
lazy_re!(UNITTEST_OK, r"^OK(?: \(.*\))?$");
lazy_re!(JEST_SUMMARY, r"^\s*Test(?:s| Suites| Files)\b:?\s*(.*)$");
lazy_re!(
    JEST_FAIL_FILE,
    r"^\s*FAIL\s+(\S+\.(?:[jt]sx?|mjs|cjs|vue)\b.*)$"
);
lazy_re!(JEST_BULLET, r"^\s*●\s+(.+)$");
lazy_re!(JEST_CROSS, r"^\s*[×✕✗]\s+(.+?)(?:\s+\d+\s*ms)?$");
lazy_re!(GO_FAIL_TEST, r"^\s*--- FAIL: (\S+)");
lazy_re!(GO_FAIL, r"^FAIL(?:\s+\S+(?:\s+[\d.]+s)?)?\s*$");
lazy_re!(GO_OK, r"^ok\s+\S+\s+(?:\(cached\)|[\d.]+s)");
lazy_re!(MOCHA_PASSING, r"^\s*(\d+) passing\b");
lazy_re!(MOCHA_FAILING, r"^\s*(\d+) failing\b");
lazy_re!(MOCHA_CONTEXT, r"(?m)^\s*\d+ (?:passing|failing)\b");
lazy_re!(MOCHA_ITEM, r"^\s{2,}\d+\) (.+)$");
lazy_re!(RSPEC_SUMMARY, r"^\s*(\d+) examples?, (\d+) failures?");
lazy_re!(RSPEC_ITEM, r"^rspec (\S+)");
lazy_re!(
    JUNIT_SUMMARY,
    r"Tests run: (\d+), Failures: (\d+)(?:, Errors: (\d+))?"
);
lazy_re!(
    JUNIT_ITEM,
    r"^\s*(?:\[ERROR\]\s+)?(\S+)\s+.*<<<\s+(?:FAILURE|ERROR)!"
);
lazy_re!(
    JUNIT_XML,
    r#"<testsuites?\b[^>]*\b(?:failures|errors)="(\d+)""#
);
lazy_re!(XML_COUNT, r#"\b(?:failures|errors)="(\d+)""#);
lazy_re!(TSC_ERROR, r"\berror (TS\d{4,5})\b");
lazy_re!(TSC_FOUND, r"^Found (\d+) errors?\b");
lazy_re!(CC_ERROR, r"^(\S+?):\d+(?::\d+)?: (?:fatal )?error: ");
lazy_re!(CC_COUNT, r"\b\d+ errors? generated\b");
lazy_re!(PY_TRACEBACK, r"^Traceback \(most recent call last\):");
lazy_re!(
    PY_EXCEPTION,
    r"^[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt)\b(?::\s.*)?$"
);
lazy_re!(PANIC, r"(?i:panicked at)|\bPANIC\b|^panic:");
lazy_re!(NPM_ERR, r"(?i)^npm (?:ERR!|error\b)");
lazy_re!(GIT_FATAL, r"(?i)\bfatal:");
lazy_re!(
    CRASH,
    r"(?i)segmentation fault|bus error|core dumped|command not found"
);
lazy_re!(MAKE_ERROR, r"^make(?:\[\d+\])?: \*\*\*");
lazy_re!(BARE_ERROR, r"(?i)^\W*(?:[\w./\-]+:\s+)?(?:fatal\s+)?error:");
lazy_re!(UPPER_FAILED, r"\bFAILED\b");
lazy_re!(HTTP_5XX, r"(?i)\bstatus[ =:]+5\d\d\b");
lazy_re!(
    COUNT_FAILED,
    r"(?i)\b[1-9]\d*\s+(?:tests?\s+|checks?\s+|specs?\s+|examples?\s+)?(?:failed|failing|failures?)\b"
);
lazy_re!(
    GENERIC_PASS,
    r"(?i)\ball\s+(?:tests?\s+|checks?\s+)?pass(?:ed)?\b|\b0\s+(?:tests?\s+)?(?:failed|failures?)\b"
);
lazy_re!(MAVEN_FAIL, r"\bBUILD FAILURE\b");
lazy_re!(MAVEN_OK, r"\bBUILD SUCCESS\b");
lazy_re!(GRADLE_FAIL, r"\bBUILD FAILED\b");
lazy_re!(GRADLE_OK, r"\bBUILD SUCCESSFUL\b");
lazy_re!(GRADLE_TASK, r"^> Task (\S+) FAILED");

/// What a passing signal clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clears {
    /// The named check and the process group.
    Check(&'static str),
    /// The process group and the compile checks (a command exited with 0).
    Exit0,
    /// The process group only (a generic "all tests passed" line).
    Process,
    /// Only the tool-error marker (a tool result that was not flagged as an error).
    Tool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Signal {
    Fail {
        key: &'static str,
        item: Option<String>,
    },
    Pass(Clears),
}

const PROCESS_KEYS: &[&str] = &[
    "process", "failed", "panic", "python", "npm", "git", "exit", "tool",
];
const COMPILE_KEYS: &[&str] = &["rustc", "tsc", "cc"];

fn is_process(key: &str) -> bool {
    PROCESS_KEYS.contains(&key)
}

fn strip_ansi(line: &str) -> std::borrow::Cow<'_, str> {
    ANSI.replace_all(line, "")
}

/// A failing item as quoted in notes: one line, collapsed whitespace, clipped.
pub(crate) fn normalize_item(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    match collapsed.char_indices().nth(ITEM_CHARS) {
        Some((cut, _)) => collapsed[..cut].to_owned(),
        None => collapsed,
    }
}

fn counts(text: &str) -> (u64, u64) {
    let mut failed = 0u64;
    let mut passed = 0u64;
    for c in COUNT.captures_iter(text) {
        let n: u64 = c[1].parse().unwrap_or(0);
        match c[2].to_ascii_lowercase().as_str() {
            "failed" | "failing" | "error" | "errors" => failed = failed.saturating_add(n),
            _ => passed = passed.saturating_add(n),
        }
    }
    (failed, passed)
}

fn verdict(key: &'static str, failed: u64, passed: u64, out: &mut Vec<Signal>) {
    if failed > 0 {
        out.push(Signal::Fail { key, item: None });
    } else if passed > 0 {
        out.push(Signal::Pass(Clears::Check(key)));
    }
}

fn fail(key: &'static str, item: &str, out: &mut Vec<Signal>) {
    out.push(Signal::Fail {
        key,
        item: Some(normalize_item(item)),
    });
}

/// The signals of one line. `mocha` says the surrounding text is a mocha report.
fn line_signals(line: &str, mocha: bool, out: &mut Vec<Signal>) {
    let line = strip_ansi(line);
    let line = line.trim_end();
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return;
    }
    let start = out.len();

    for c in EXIT.captures_iter(line) {
        if c[1].parse::<i64>().is_ok_and(|n| n != 0) {
            out.push(Signal::Fail {
                key: "exit",
                item: None,
            });
        } else {
            out.push(Signal::Pass(Clears::Exit0));
        }
    }

    // Test runners.
    if let Some(c) = CARGO_RESULT.captures(trimmed) {
        if &c[1] == "ok" {
            out.push(Signal::Pass(Clears::Check("cargo test")));
        } else {
            out.push(Signal::Fail {
                key: "cargo test",
                item: None,
            });
        }
    } else if let Some(c) = CARGO_TEST_FAILED.captures(trimmed) {
        fail("cargo test", &c[1], out);
    } else if CARGO_ERROR.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "cargo test",
            item: None,
        });
    } else if let Some(c) = JEST_FAIL_FILE.captures(line) {
        fail("jest", &c[1], out);
    } else if let Some(c) = JEST_SUMMARY.captures(trimmed) {
        let (failed, passed) = counts(&c[1]);
        verdict("jest", failed, passed, out);
    } else if let Some(c) = JEST_BULLET
        .captures(line)
        .filter(|c| !c[1].starts_with("Console"))
    {
        fail("jest", &c[1], out);
    } else if let Some(c) = JEST_CROSS.captures(line) {
        fail("jest", &c[1], out);
    } else if PYTEST_SUMMARY.is_match(trimmed) {
        let (failed, passed) = counts(trimmed);
        verdict("pytest", failed, passed, out);
    } else if UNITTEST_FAILED.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "unittest",
            item: None,
        });
    } else if let Some(c) = UNITTEST_ITEM.captures(trimmed) {
        fail("unittest", &c[1], out);
    } else if UNITTEST_OK.is_match(trimmed) {
        out.push(Signal::Pass(Clears::Check("unittest")));
    } else if let Some(c) = PYTEST_FAILED.captures(trimmed) {
        fail("pytest", &c[1], out);
    } else if let Some(c) = PYTEST_HEADER.captures(trimmed) {
        fail("pytest", &c[1], out);
    } else if let Some(c) = GO_FAIL_TEST.captures(line) {
        fail("go test", &c[1], out);
    } else if GO_FAIL.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "go test",
            item: None,
        });
    } else if GO_OK.is_match(trimmed) {
        out.push(Signal::Pass(Clears::Check("go test")));
    } else if let Some(c) = MOCHA_FAILING.captures(line) {
        if c[1].parse::<u64>().unwrap_or(0) > 0 {
            out.push(Signal::Fail {
                key: "mocha",
                item: None,
            });
        }
    } else if MOCHA_PASSING.is_match(line) {
        out.push(Signal::Pass(Clears::Check("mocha")));
    } else if let Some(c) = RSPEC_SUMMARY.captures(trimmed) {
        verdict(
            "rspec",
            c[2].parse().unwrap_or(0),
            c[1].parse::<u64>().unwrap_or(0).max(1),
            out,
        );
    } else if let Some(c) = RSPEC_ITEM.captures(trimmed) {
        fail("rspec", &c[1], out);
    } else if let Some(c) = JUNIT_SUMMARY.captures(trimmed) {
        let failed = c[2]
            .parse::<u64>()
            .unwrap_or(0)
            .saturating_add(c.get(3).map_or(0, |m| m.as_str().parse().unwrap_or(0)));
        verdict("junit", failed, 1, out);
    } else if let Some(c) = JUNIT_ITEM.captures(trimmed) {
        fail("junit", &c[1], out);
    } else if JUNIT_XML.is_match(trimmed) {
        let failed = XML_COUNT
            .captures_iter(trimmed)
            .map(|c| c[1].parse::<u64>().unwrap_or(0))
            .fold(0u64, u64::saturating_add);
        verdict("junit", failed, 1, out);
    } else if MAVEN_FAIL.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "maven",
            item: None,
        });
    } else if MAVEN_OK.is_match(trimmed) {
        out.push(Signal::Pass(Clears::Check("maven")));
    } else if GRADLE_FAIL.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "gradle",
            item: None,
        });
    } else if GRADLE_OK.is_match(trimmed) {
        out.push(Signal::Pass(Clears::Check("gradle")));
    } else if let Some(c) = GRADLE_TASK.captures(trimmed) {
        fail("gradle", &c[1], out);
    } else if let Some(c) = mocha.then(|| MOCHA_ITEM.captures(line)).flatten() {
        fail("mocha", &c[1], out);
    }

    // Compilers.
    if TSC_ERROR.is_match(line) {
        fail("tsc", trimmed, out);
    } else if let Some(c) = TSC_FOUND.captures(trimmed) {
        if c[1].parse::<u64>().unwrap_or(0) > 0 {
            out.push(Signal::Fail {
                key: "tsc",
                item: None,
            });
        } else {
            out.push(Signal::Pass(Clears::Check("tsc")));
        }
    } else if CC_ERROR.is_match(trimmed) {
        fail("cc", trimmed, out);
    } else if CC_COUNT.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "cc",
            item: None,
        });
    } else if CARGO_FINISHED.is_match(line) {
        out.push(Signal::Pass(Clears::Check("rustc")));
    } else if RUSTC_ERROR.is_match(trimmed) && !CARGO_ERROR.is_match(trimmed) {
        if trimmed.contains("aborting due to") || trimmed.contains("could not compile") {
            out.push(Signal::Fail {
                key: "rustc",
                item: None,
            });
        } else {
            fail("rustc", trimmed, out);
        }
    }

    // Unattributed failures.
    if PY_TRACEBACK.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "python",
            item: None,
        });
    } else if line.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && PY_EXCEPTION.is_match(line)
    {
        fail("python", line, out);
    }
    if PANIC.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "panic",
            item: None,
        });
    }
    if NPM_ERR.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "npm",
            item: None,
        });
    }
    if GIT_FATAL.is_match(trimmed) {
        out.push(Signal::Fail {
            key: "git",
            item: None,
        });
    }
    let handled_error = out[start..]
        .iter()
        .any(|s| matches!(s, Signal::Fail { key, .. } if matches!(*key, "rustc" | "cc" | "tsc" | "cargo test")));
    if CRASH.is_match(trimmed)
        || UPPER_FAILED.is_match(trimmed)
        || COUNT_FAILED.is_match(trimmed)
        || MAKE_ERROR.is_match(trimmed)
    {
        out.push(Signal::Fail {
            key: "failed",
            item: None,
        });
    }
    if HTTP_5XX.is_match(trimmed) || (!handled_error && BARE_ERROR.is_match(trimmed)) {
        out.push(Signal::Fail {
            key: "process",
            item: None,
        });
    }
    if GENERIC_PASS.is_match(trimmed) {
        out.push(Signal::Pass(Clears::Process));
    }

    // A line that reports both a failure and a pass counts as a failure.
    if out[start..]
        .iter()
        .any(|s| matches!(s, Signal::Fail { .. }))
    {
        // Only this line's signals can change. Traversing earlier diagnostics
        // again for every failure makes long failure logs quadratic.
        let mut idx = start;
        while idx < out.len() {
            if matches!(out[idx], Signal::Pass(_)) {
                out.remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

/// Whether `line` carries a failure signal.
pub(crate) fn line_is_failure(line: &str) -> bool {
    line_outcome(line) == Some(false)
}

/// Some(true) for a pass, Some(false) for a failure, None for ordinary output.
pub(crate) fn line_outcome(line: &str) -> Option<bool> {
    let mut signals = Vec::new();
    line_signals(line, false, &mut signals);
    signals.first().map(|s| matches!(s, Signal::Pass(_)))
}

#[derive(Debug)]
struct CheckState {
    key: &'static str,
    failing: bool,
    items: Vec<String>,
}

/// A check that was failing at the end of the history, with its failing items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FailingCheck {
    pub key: &'static str,
    pub items: Vec<String>,
}

/// The outcome of a folded history.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Outcome {
    /// Checks whose newest signal is a failure.
    pub failing: Vec<FailingCheck>,
    /// Whether any failure signal occurred, including ones a later run cleared.
    pub ever_failed: bool,
    /// Every failing item seen, including cleared ones, oldest first.
    pub past_items: Vec<String>,
    /// Whether a failure other than a bare `error:` line or an HTTP 5xx status occurred. Those
    /// two also appear in ordinary telemetry, so leaving them out of a rewrite is not a flip.
    pub strong_failure: bool,
    /// Checks that passed and were not failing at the end.
    pub passing: Vec<&'static str>,
}

impl Outcome {
    /// Reads `atoms` in order. Atoms in `errored` are results the tool itself flagged as errors.
    pub(crate) fn scan(atoms: &[LogicalAtom], errored: &[AtomId]) -> Self {
        let errored: BTreeSet<AtomId> = errored.iter().copied().collect();
        let mut states: Vec<CheckState> = Vec::new();
        let mut out = Outcome::default();
        let mut signals: Vec<Signal> = Vec::new();

        for atom in atoms {
            let flagged = errored.contains(&atom.atom_id);
            signals.clear();
            if !flagged {
                signals.push(Signal::Pass(Clears::Tool));
            }
            let mocha = MOCHA_CONTEXT.is_match(&atom.text);
            for line in atom.text.lines() {
                line_signals(line, mocha, &mut signals);
            }
            if flagged {
                let recognized = signals.iter().any(|s| matches!(s, Signal::Fail { .. }));
                if !recognized {
                    let first = atom.text.lines().map(str::trim).find(|l| !l.is_empty());
                    signals.push(Signal::Fail {
                        key: "tool",
                        item: first.map(normalize_item),
                    });
                }
            }
            for signal in signals.drain(..) {
                apply(&mut states, &mut out, signal);
            }
        }

        out.passing
            .retain(|key| !states.iter().any(|s| s.failing && s.key == *key));
        out.failing = states
            .into_iter()
            .filter(|s| s.failing)
            .map(|s| FailingCheck {
                key: s.key,
                items: s.items,
            })
            .collect();
        out
    }
}

fn apply(states: &mut Vec<CheckState>, out: &mut Outcome, signal: Signal) {
    match signal {
        Signal::Fail { key, item } => {
            out.ever_failed = true;
            out.strong_failure |= key != "process";
            let idx = match states.iter().position(|s| s.key == key) {
                Some(i) => i,
                None => {
                    states.push(CheckState {
                        key,
                        failing: false,
                        items: Vec::new(),
                    });
                    states.len() - 1
                }
            };
            let state = &mut states[idx];
            state.failing = true;
            if let Some(item) = item.filter(|i| !i.is_empty()) {
                if !out.past_items.contains(&item) && out.past_items.len() < MAX_ITEMS * 4 {
                    out.past_items.push(item.clone());
                }
                if !state.items.contains(&item) && state.items.len() < MAX_ITEMS {
                    state.items.push(item);
                }
            }
        }
        Signal::Pass(clears) => {
            if let Clears::Check(key) = clears
                && !out.passing.contains(&key)
            {
                out.passing.push(key);
            }
            for state in states.iter_mut() {
                let hit = match clears {
                    Clears::Check(key) => state.key == key || is_process(state.key),
                    Clears::Exit0 => is_process(state.key) || COMPILE_KEYS.contains(&state.key),
                    Clears::Process => is_process(state.key) && state.key != "tool",
                    Clears::Tool => state.key == "tool",
                };
                // A tool-error marker is cleared only by a later tool result that was fine, and a
                // pass of a check does not prove the earlier tool call worked.
                let hit = hit && !(state.key == "tool" && !matches!(clears, Clears::Tool));
                if hit {
                    state.failing = false;
                    state.items.clear();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BlobId, SourceSpan};

    fn atom(id: u64, text: &str) -> LogicalAtom {
        LogicalAtom {
            atom_id: AtomId(id),
            span: SourceSpan::new(
                BlobId([1u8; 32]),
                0..text.len() as u64,
                1..2,
                Some(AtomId(id)),
            )
            .unwrap(),
            text: text.to_owned(),
            label: None,
        }
    }

    fn scan(texts: &[&str]) -> Outcome {
        let atoms: Vec<LogicalAtom> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| atom(i as u64 + 1, t))
            .collect();
        Outcome::scan(&atoms, &[])
    }

    fn failing_keys(o: &Outcome) -> Vec<&'static str> {
        o.failing.iter().map(|f| f.key).collect()
    }

    #[test]
    fn any_nonzero_exit_code_is_a_failure_and_zero_is_a_pass() {
        for text in [
            "exit code 3",
            "exit=2",
            "Process exited with code 137",
            "exit status 127",
            "EXIT CODE: 1",
            "exited with 9",
        ] {
            assert_eq!(failing_keys(&scan(&[text])), vec!["exit"], "{text}");
        }
        let fixed = scan(&["exit code 3", "exit=0"]);
        assert!(fixed.failing.is_empty() && fixed.ever_failed);
        assert!(failing_keys(&scan(&["exit code 0", "exit=1"])).contains(&"exit"));
    }

    #[test]
    fn cargo_failures_name_the_test_and_a_later_ok_clears_them() {
        let o = scan(&[
            "running 2 tests\ntest auth::tests::login ... FAILED\ntest a ... ok\ntest result: FAILED. 1 passed; 1 failed; 0 ignored",
        ]);
        assert_eq!(failing_keys(&o), vec!["cargo test", "failed"]);
        assert_eq!(o.failing[0].items, vec!["auth::tests::login"]);
        let fixed = scan(&[
            "test auth::tests::login ... FAILED\ntest result: FAILED. 1 passed; 1 failed",
            "test result: ok. 2 passed; 0 failed",
        ]);
        assert!(fixed.failing.is_empty(), "{fixed:?}");
        assert!(fixed.ever_failed);
        assert_eq!(fixed.past_items, vec!["auth::tests::login"]);
    }

    #[test]
    fn pytest_jest_go_mocha_rspec_and_junit_summaries_are_read() {
        let o = scan(&[
            "FAILED tests/test_a.py::test_one - assert 1 == 2\n=== 1 failed, 9 passed in 0.31s ===",
        ]);
        assert!(failing_keys(&o).contains(&"pytest"));
        assert_eq!(o.failing[0].items, vec!["tests/test_a.py::test_one"]);
        assert!(scan(&["=== 10 passed in 0.31s ==="]).failing.is_empty());

        let o = scan(&[
            "FAIL src/a.test.ts\n  ● math › adds\nTests:       1 failed, 3 passed, 4 total",
        ]);
        assert!(failing_keys(&o).contains(&"jest"));
        assert!(scan(&["Tests:       4 passed, 4 total"]).failing.is_empty());
        assert!(failing_keys(&scan(&[" Test Files  1 failed | 1 passed (2)"])).contains(&"jest"));

        let o = scan(&["--- FAIL: TestLogin (0.00s)\nFAIL\nFAIL\tgithub.com/x/auth\t0.004s"]);
        assert!(failing_keys(&o).contains(&"go test"));
        assert_eq!(o.failing[0].items, vec!["TestLogin"]);
        assert!(
            scan(&["ok  \tgithub.com/x/auth\t0.004s"])
                .failing
                .is_empty()
        );

        let o = scan(&["  3 passing (12ms)\n  1 failing\n\n  1) Auth\n       logs in:"]);
        assert!(failing_keys(&o).contains(&"mocha"));
        assert!(scan(&["  3 passing (12ms)"]).failing.is_empty());

        assert!(failing_keys(&scan(&["12 examples, 2 failures"])).contains(&"rspec"));
        assert!(scan(&["12 examples, 0 failures"]).failing.is_empty());

        let o = scan(&["[ERROR] Tests run: 5, Failures: 1, Errors: 0, Skipped: 0"]);
        assert!(failing_keys(&o).contains(&"junit"));
        assert!(
            scan(&["Tests run: 5, Failures: 0, Errors: 0, Skipped: 0"])
                .failing
                .is_empty()
        );
        assert!(failing_keys(&scan(&["BUILD FAILURE"])).contains(&"maven"));
        assert!(failing_keys(&scan(&["BUILD FAILED in 3s"])).contains(&"gradle"));
        assert!(
            scan(&["BUILD FAILED in 3s", "BUILD SUCCESSFUL in 5s"])
                .failing
                .is_empty()
        );
    }

    #[test]
    fn compiler_errors_name_the_first_error_line() {
        let o = scan(&[
            "error[E0308]: mismatched types\n --> src/a.rs:4:5\nerror: could not compile `x` (lib) due to 1 previous error",
        ]);
        assert_eq!(failing_keys(&o), vec!["rustc"]);
        assert_eq!(o.failing[0].items, vec!["error[E0308]: mismatched types"]);
        let o = scan(&[
            "src/a.ts(3,7): error TS2322: Type 'string' is not assignable to type 'number'.",
        ]);
        assert_eq!(failing_keys(&o), vec!["tsc"]);
        assert!(
            failing_keys(&scan(&["main.c:10:5: error: expected ';' before 'return'"]))
                .contains(&"cc")
        );
        assert!(failing_keys(&scan(&["error: could not compile `x`"])).contains(&"rustc"));
        assert!(
            scan(&[
                "error: could not compile `x`",
                "   Finished `dev` profile in 2s"
            ])
            .failing
            .is_empty()
        );
    }

    #[test]
    fn tracebacks_panics_and_shell_failures_are_read_without_case() {
        let o = scan(&[
            "Traceback (most recent call last):\n  File \"a.py\", line 3\nValueError: bad input",
        ]);
        assert_eq!(failing_keys(&o), vec!["python"]);
        assert_eq!(o.failing[0].items, vec!["ValueError: bad input"]);
        for text in [
            "thread 'main' panicked at src/a.rs:3:5",
            "npm ERR! code ELIFECYCLE",
            "fatal: not a git repository",
            "Segmentation fault (core dumped)",
            "zsh: command not found: foo",
            "ERROR: connection refused",
            "Error: boom",
            "2 tests failed",
            "status=503 upstream",
        ] {
            assert!(!scan(&[text]).failing.is_empty(), "{text}");
        }
        assert!(
            scan(&["0 failed, 12 passed", "all good"])
                .failing
                .is_empty()
        );
    }

    #[test]
    fn a_pass_and_a_failure_on_one_line_count_as_a_failure() {
        assert!(
            !scan(&["1 FAILED, exit code 0 from the wrapper"])
                .failing
                .is_empty()
        );
    }

    #[test]
    fn a_tool_flagged_as_an_error_fails_until_a_later_tool_result_that_was_fine() {
        let atoms = [atom(1, "something odd happened"), atom(2, "all fine")];
        let o = Outcome::scan(&atoms, &[AtomId(1)]);
        assert!(o.failing.is_empty() && o.ever_failed);
        let o = Outcome::scan(&atoms[..1], &[AtomId(1)]);
        assert_eq!(failing_keys(&o), vec!["tool"]);
        assert_eq!(o.failing[0].items, vec!["something odd happened"]);
    }

    #[test]
    fn code_that_mentions_errors_is_not_a_failure() {
        assert!(
            scan(&["    eprintln!(\"error: bad\");", "let x = 0; // exit"])
                .failing
                .is_empty()
        );
    }
}
