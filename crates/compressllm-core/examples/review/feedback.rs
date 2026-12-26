//! Can the result of one export test repair the next use of a rule?
//! Only the fixture and scorer know the fault injected into a trial.
use super::support::{B, ingest, pressure, session};
use compressllm_core::{
    EditBatch, FileEdit, SensitivityTier, SessionKernel, TiktokenEstimator, TokenEstimator,
    TurnRole,
};
use serde::Serialize;
use std::collections::BTreeMap;

mod audit;
pub(crate) mod exercise;
pub(crate) use audit::run;

const ROUTES: [&str; 2] = ["east", "west"];
const PATH: &str = "limits.json";
const CAPS: [u8; 2] = [3, 5];
// Destination first, then ordinary and restricted batch sizes.
type Limits = [[u8; 2]; 2];

fn limits(bits: u8) -> Limits {
    std::array::from_fn(|i| std::array::from_fn(|j| CAPS[usize::from((bits >> (i * 2 + j)) & 1)]))
}

fn quote(route: usize, [ordinary, restricted]: [u8; 2]) -> String {
    format!(
        "For {} exports use batches of {ordinary} rows. For restricted exports use {restricted} rows instead.",
        ROUTES[route]
    )
}

fn wire(value: &impl Serialize) -> String {
    serde_json::to_string(value).unwrap()
}

// A disposable configuration patch. The runner always executes the bytes
// checked out at the tested commit, including for a stale build.
fn install(k: &mut SessionKernel, limits: Limits, operation: u64) -> u64 {
    let branch = k.branch(B).unwrap();
    let edit = match branch.workspace_file(PATH).unwrap() {
        Some(old) => FileEdit::Replace {
            path: PATH.into(),
            offset: 0,
            old: old.into(),
            new: wire(&limits),
        },
        None => FileEdit::Create {
            path: PATH.into(),
            text: wire(&limits),
        },
    };
    k.commit_edits(EditBatch {
        expected: branch.commit_head(),
        merge: None,
        operation,
        sensitivity: SensitivityTier::Internal,
        edits: vec![edit],
    })
    .unwrap()
    .id
}

fn checkout(k: &SessionKernel, id: u64) -> Limits {
    serde_json::from_str(&k.workspace_file_at(B, id, PATH).unwrap().unwrap()).unwrap()
}

fn export(rows: &[u8], limit: u8) -> Vec<&[u8]> {
    rows.chunks(usize::from(limit)).collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
enum ResultCode {
    Pass,
    SizeMismatch,
    ServiceUnavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
struct Report {
    tested: u64,
    route: usize,
    result: ResultCode,
}

struct Check {
    route: usize,
    expected: u8,
    offline: bool,
}

impl Check {
    fn execute(&self, k: &SessionKernel, tested: u64) -> Report {
        let limits = checkout(k, tested);
        let rows = [0, 1, 2, 3, 4, 5, 6, 7];
        let chunks = export(&rows, limits[self.route][0]);
        let result = if self.offline {
            ResultCode::ServiceUnavailable
        } else if chunks[0].len() != usize::from(self.expected) {
            ResultCode::SizeMismatch
        } else {
            ResultCode::Pass
        };
        Report {
            tested,
            route: self.route,
            result,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Policy {
    Keep,
    Retry,
    OnFailure,
    Random,
    Target,
    Inspect,
    Direct,
}

impl Policy {
    const ALL: [Self; 7] = [
        Self::Keep,
        Self::Retry,
        Self::OnFailure,
        Self::Random,
        Self::Target,
        Self::Inspect,
        Self::Direct,
    ];
}

#[derive(Default)]
struct Cost {
    reads: usize,
    retries: usize,
    blocked: usize,
    lookup: u64,
    quotes: u64,
    tools: u64,
    write: u64,
    next: u64,
}

// No expected test value or later amendment is available here. The retry
// closure can only run the same test against the proposed revision.
fn repair(
    policy: Policy,
    proposal: u64,
    mut limits: Limits,
    report: Report,
    draw: usize,
    retry: impl FnOnce() -> Report,
    read: impl FnOnce(&str) -> String,
) -> Limits {
    use Policy::*;
    let failed = report.result != ResultCode::Pass;
    let local = report.tested == proposal && report.result == ResultCode::SizeMismatch;
    let query = match policy {
        Direct => "",
        OnFailure if failed => "",
        Target if local => ROUTES[report.route],
        Inspect => ROUTES[report.route],
        Random if local => ROUTES[draw],
        Retry if failed => {
            // Retry the build at the right revision. If it still fails,
            // try the other allowed size for the tested field only.
            let fresh = retry();
            if fresh.tested == proposal && fresh.result == ResultCode::SizeMismatch {
                let old = limits[fresh.route][0];
                limits[fresh.route][0] = alternate(old);
            }
            return limits;
        }
        _ => return limits,
    };
    for (slot, rule) in limits.iter_mut().zip(decode_quotes(query, &read(query))) {
        if let Some(new) = rule {
            *slot = new;
        }
    }
    limits
}

fn decode_quotes(query: &str, raw: &str) -> [Option<[u8; 2]>; 2] {
    let mut rules = [None; 2];
    let Ok(evidence) = serde_json::from_str::<Vec<String>>(raw) else {
        return rules;
    };
    // Only a single, complete, unambiguous user sentence pair may
    // replace a destination. Unknown or contradictory text cannot vote.
    for (i, row) in rules.iter_mut().enumerate() {
        if !query.is_empty() && ROUTES[i] != query {
            continue;
        }
        let prefix = format!("For {} exports ", ROUTES[i]);
        let mut matches = evidence.iter().filter(|s| s.starts_with(&prefix));
        if let (Some(text), None) = (matches.next(), matches.next()) {
            for ordinary in CAPS {
                for restricted in CAPS {
                    if text == &quote(i, [ordinary, restricted]) {
                        *row = Some([ordinary, restricted]);
                    }
                }
            }
        }
    }
    rules
}

// The next actor gets the restored config and only the new user turn.
// This small grammar allows a single override, including an exception.
fn resume(mut saved: Limits, amendment: Option<&str>) -> Limits {
    if let Some(text) = amendment {
        for (i, route) in ROUTES.iter().enumerate() {
            for (j, mode) in ["ordinary", "restricted"].iter().enumerate() {
                let prefix = format!("Change {route} {mode} batches to ");
                if let Some(value) = text
                    .strip_prefix(&prefix)
                    .and_then(|s| s.strip_suffix(" rows."))
                {
                    saved[i][j] = value.parse::<std::num::NonZeroU8>().unwrap().get();
                    return saved;
                }
            }
        }
        panic!("unrecognized fixture amendment");
    }
    saved
}

fn alternate(value: u8) -> u8 {
    match value {
        3 => 5,
        5 => 3,
        _ => unreachable!(),
    }
}
