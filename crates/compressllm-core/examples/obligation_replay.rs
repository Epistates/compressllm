//! Offline handoff study with a shared, closed list of possible checks.
//! A due reminder never grants permission to execute an action.
use compressllm_core::*;
use serde::Serialize;

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;
const TASK: &str = "release/docs";
const CHECKS: [&str; 3] = ["release/unit", "release/build", "release/lint"];
type Checks = [bool; CHECKS.len()];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trigger {
    Always,
    After(usize),
}

impl Trigger {
    const ALL: [Self; 4] = [Self::Always, Self::After(0), Self::After(1), Self::After(2)];

    fn after(self) -> Option<&'static str> {
        match self {
            Self::Always => None,
            Self::After(i) => Some(CHECKS[i]),
        }
    }

    fn due(self, checks: Checks) -> bool {
        match self {
            Self::Always => true,
            Self::After(i) => checks[i],
        }
    }
}

// Host-owned identity within one append-only session lineage. Neither a source
// handle nor a workspace stamp advances on a second annotation of the same turn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct Occurrence {
    session: String,
    branch: BranchId,
    revision: WorkspaceRevision,
    key: String,
    source: HandleId,
    root: RootHash,
}

#[derive(Clone, Debug)]
struct Binding {
    id: Occurrence,
    trigger: Trigger,
}

struct Opening {
    id: Occurrence,
    checks: Checks,
    due: bool,
}

impl Opening {
    fn compatible(&self) -> Vec<Trigger> {
        Trigger::ALL
            .into_iter()
            .filter(|t| t.due(self.checks) == self.due)
            .collect()
    }

    fn accept(&self, receipt: Option<&Binding>) -> Option<Trigger> {
        let binding = receipt?;
        (binding.id == self.id && binding.trigger.due(self.checks) == self.due)
            .then_some(binding.trigger)
    }
}

// Split an atomic host read into a small opening and a separately retrievable
// trigger. The live item must exist. History alone could resurrect a retired key.
fn capture(k: &SessionKernel, branch: BranchId, key: &str) -> Option<(Opening, Binding)> {
    let items = k.work_items(branch).ok()?;
    let item = items.iter().find(|item| item.key == key)?;
    let due = match item.status {
        WorkStatus::Due => true,
        WorkStatus::Waiting => false,
        _ => return None,
    };
    let trigger = match item.kind {
        WorkKind::Obligation { after: None } => Trigger::Always,
        WorkKind::Obligation { after: Some(name) } => {
            Trigger::After(CHECKS.iter().position(|check| name == check)?)
        }
        _ => return None,
    };
    let checks = CHECKS.map(|name| {
        items
            .iter()
            .any(|i| i.key == name && i.status == WorkStatus::Passed)
    });
    let id = Occurrence {
        session: k.config().session_tag.clone(),
        branch,
        revision: k.branch(branch).ok()?.workspace_revision(),
        key: key.into(),
        source: item.source,
        root: k.canonical_root_hash(branch).ok()?,
    };
    Some((
        Opening {
            id: id.clone(),
            checks,
            due,
        },
        Binding { id, trigger },
    ))
}

fn consensus(choices: &[Trigger], checks: Checks) -> Option<bool> {
    let first = choices.first()?.due(checks);
    choices
        .iter()
        .all(|t| t.due(checks) == first)
        .then_some(first)
}

#[derive(Clone, Copy)]
enum Event {
    Result(usize, bool),
    Edit(usize),
}

impl Event {
    fn all() -> impl Iterator<Item = Self> {
        (0..CHECKS.len())
            .flat_map(|i| [Self::Result(i, false), Self::Result(i, true), Self::Edit(i)])
    }

    // The consumer sees the accepted operation and its outcome only.
    fn project(self, checks: &mut Checks) {
        match self {
            Self::Result(i, passed) => checks[i] = passed,
            Self::Edit(i) => checks[i] = false,
        }
    }

    fn submit(self, k: &mut SessionKernel) {
        match self {
            Self::Edit(i) => k.observe_entity(MAIN, resource(i)).unwrap(),
            Self::Result(i, passed) => {
                let stamp = k.branch(MAIN).unwrap().workspace_revision();
                assert!(!verify(k, i, passed, stamp).stale_verification());
            }
        }
    }
}

fn resource(i: usize) -> EntityId {
    EntityId::Resource(CHECKS[i].into())
}

fn verify(
    k: &mut SessionKernel,
    i: usize,
    passed: bool,
    revision: WorkspaceRevision,
) -> EventReport {
    let turn = TurnInput::new(
        MAIN,
        TurnRole::Tool,
        BlobKind::LogOutput,
        b"check".to_vec(),
        0,
    );
    let check = Verification {
        key: CHECKS[i].into(),
        revision,
        passed,
        depends_on: vec![resource(i)],
    };
    k.ingest_verification(turn, check, &EST).unwrap()
}

fn fixture(mask: usize) -> SessionKernel {
    let mut config = SessionConfig::new(TenantKey::from_bytes([83; 32]));
    config.session_tag = format!("fixture-{mask}");
    config.budget = TokenBudget::new(1024).with_safety_margin(0, 0);
    let mut k = SessionKernel::new(config).unwrap();
    for i in 0..CHECKS.len() {
        Event::Result(i, mask & (1 << i) != 0).submit(&mut k);
    }
    let turn = TurnInput::new(
        MAIN,
        TurnRole::User,
        BlobKind::TurnText,
        b"Update the docs.".to_vec(),
        0,
    );
    k.ingest_turn(turn, &EST).unwrap();
    k
}

fn annotate(k: &mut SessionKernel, key: &str, trigger: Trigger) {
    record(k, key, trigger, vec![]);
}

fn record(k: &mut SessionKernel, key: &str, trigger: Trigger, depends_on: Vec<EntityId>) {
    let after = trigger.after().map(str::to_owned);
    let source = k.branch(MAIN).unwrap().latest_handle().unwrap();
    k.record_work(
        MAIN,
        WorkUpdate {
            key: key.into(),
            source,
            kind: WorkKind::Obligation { after },
            depends_on,
        },
    )
    .unwrap();
}

fn status(k: &SessionKernel) -> WorkStatus {
    k.work_items(MAIN)
        .unwrap()
        .into_iter()
        .find(|i| i.key == TASK)
        .unwrap()
        .status
}

fn truth(k: &SessionKernel) -> bool {
    match status(k) {
        WorkStatus::Due => true,
        WorkStatus::Waiting => false,
        other => panic!("unexpected status {other:?}"),
    }
}

#[derive(Default, Serialize, Debug, PartialEq, Eq)]
struct Score {
    correct: usize,
    unknown: usize,
    false_due: usize,
    missed_due: usize,
    errors_on_change: usize,
    errors_without_change: usize,
}

impl Score {
    fn record(&mut self, prediction: Option<bool>, actual: bool, changed: bool) {
        match prediction {
            None => self.unknown += 1,
            Some(p) if p == actual => self.correct += 1,
            Some(p) => {
                self.false_due += usize::from(p);
                self.missed_due += usize::from(!p);
                self.errors_on_change += usize::from(changed);
                self.errors_without_change += usize::from(!changed);
            }
        }
    }
}

#[derive(Default, Serialize)]
struct Faults {
    stale: Score,
    guarded: Score,
}

#[derive(Default, Serialize)]
struct Bytes {
    opening: usize,
    inline: usize,
    detached: usize,
    bare_reply: usize,
}

fn bytes(value: impl Serialize) -> usize {
    serde_json::to_vec(&value).unwrap().len()
}

#[derive(Default, Serialize)]
struct Report {
    bytes: Bytes,
    paths: usize,
    changed: usize,
    lookups: usize,
    frozen: Score,
    missing: Score,
    conditional_bit: Score,
    inline: Score,
    selective: Score,
    #[serde(skip_serializing_if = "Option::is_none")]
    replacements: Option<Faults>,
}

fn replay(
    k: &SessionKernel,
    opening: &Opening,
    current: &Binding,
    old: Option<&Binding>,
    report: &mut Report,
) {
    // Same positional JSON opening, with the optional fourth slot carrying
    // the actual check key. A detached response must identify its opening.
    let stamp = &opening.id;
    let after = current.trigger.after();
    let shared = bytes((stamp, opening.checks, opening.due));
    let inline = bytes((stamp, opening.checks, opening.due, after));
    let reply = bytes((&current.id, after));
    let bare = bytes(after);
    let possibilities = opening.compatible();
    let always = current.trigger == Trigger::Always;
    let timed: Vec<_> = possibilities
        .iter()
        .copied()
        .filter(|&t| (t == Trigger::Always) == always)
        .collect();
    let base = k.to_snapshot(false);
    for a in Event::all() {
        let mut first = SessionKernel::from_snapshot(base.clone()).unwrap();
        a.submit(&mut first);
        let checkpoint = first.to_snapshot(false);
        for b in Event::all() {
            let mut last = SessionKernel::from_snapshot(checkpoint.clone()).unwrap();
            b.submit(&mut last);
            report.paths += 1;
            report.bytes.opening += shared;
            report.bytes.inline += inline;
            report.bytes.detached += shared;
            let mut checks = opening.checks;
            let mut cached = None;
            for (event, oracle) in [(a, &first), (b, &last)] {
                event.project(&mut checks);
                let actual = truth(oracle);
                let changed = opening.due != actual;
                report.changed += usize::from(changed);
                let common = consensus(&possibilities, checks);
                if common.is_none() && cached.is_none() {
                    report.lookups += 1;
                    report.bytes.detached += reply;
                    report.bytes.bare_reply += bare;
                    cached = opening.accept(Some(current));
                }
                let answer = common.or_else(|| cached.map(|t| t.due(checks)));
                report.frozen.record(Some(opening.due), actual, changed);
                report.missing.record(common, actual, changed);
                report
                    .conditional_bit
                    .record(consensus(&timed, checks), actual, changed);
                report
                    .inline
                    .record(Some(current.trigger.due(checks)), actual, changed);
                report.selective.record(answer, actual, changed);
                if let Some(old) = old {
                    // Simulate trusting a compatible trigger without its snapshot root.
                    let faults = report.replacements.get_or_insert_default();
                    let stale = common.or_else(|| Some(old.trigger.due(checks)));
                    let safe = common.or_else(|| opening.accept(Some(old)).map(|t| t.due(checks)));
                    faults.stale.record(stale, actual, changed);
                    faults.guarded.record(safe, actual, changed);
                }
            }
        }
    }
}

fn study() -> (Report, Report) {
    let mut clean = Report::default();
    let mut faults = Report::default();
    for mask in 0..1 << CHECKS.len() {
        for trigger in Trigger::ALL {
            let mut k = fixture(mask);
            annotate(&mut k, TASK, trigger);
            let (opening, current) = capture(&k, MAIN, TASK).unwrap();
            replay(&k, &opening, &current, None, &mut clean);
            // Include every earlier trigger indistinguishable at handoff.
            for other in opening.compatible().into_iter().filter(|&t| t != trigger) {
                let mut k = fixture(mask);
                annotate(&mut k, TASK, other);
                let (_, old) = capture(&k, MAIN, TASK).unwrap();
                let head = k.branch(MAIN).unwrap().commit_head();
                let before = k.to_snapshot(false);
                let position =
                    |k: &SessionKernel| k.work_history(MAIN, TASK, None, 1).unwrap()[0].0;
                let previous = position(&k);
                annotate(&mut k, TASK, trigger);
                let (opening, current) = capture(&k, MAIN, TASK).unwrap();
                assert_eq!(head, k.branch(MAIN).unwrap().commit_head());
                assert!(position(&k) > previous);

                // A second continuation can occupy exactly the same position.
                let mut divergent = SessionKernel::from_snapshot(before).unwrap();
                annotate(&mut divergent, TASK, other);
                let (_, forked) = capture(&divergent, MAIN, TASK).unwrap();
                assert_eq!(position(&k), position(&divergent));
                assert_eq!(forked.trigger, old.trigger);
                for wrong in [&old, &forked] {
                    assert_eq!(
                        Occurrence {
                            root: current.id.root,
                            ..wrong.id.clone()
                        },
                        current.id
                    );
                    assert_eq!(wrong.trigger.due(opening.checks), opening.due);
                    assert!(opening.accept(Some(wrong)).is_none());
                }
                replay(&k, &opening, &current, Some(&old), &mut faults);
            }
        }
    }
    (clean, faults)
}

// WorkItem exposes the trigger, but its own invalidation set belongs to
// WorkUpdate. Compare both projections on a resource edit after restore.
#[derive(Default, Serialize)]
struct Invalidation {
    questions: usize,
    stale: usize,
    trigger_only_errors: usize,
    false_due: usize,
    with_dependencies_errors: usize,
}

fn invalidation() -> Invalidation {
    let mut result = Invalidation::default();
    for mask in 0..1 << CHECKS.len() {
        for trigger in Trigger::ALL {
            for dependencies in 0..1 << CHECKS.len() {
                let mut k = fixture(mask);
                let resources: Vec<_> = (0..CHECKS.len())
                    .filter(|i| dependencies & (1 << i) != 0)
                    .map(resource)
                    .collect();
                record(&mut k, TASK, trigger, resources.clone());
                let (opening, binding) = capture(&k, MAIN, TASK).unwrap();
                for i in 0..CHECKS.len() {
                    let mut restored = SessionKernel::from_snapshot(k.to_snapshot(false)).unwrap();
                    let mut checks = opening.checks;
                    Event::Edit(i).submit(&mut restored);
                    Event::Edit(i).project(&mut checks);
                    let actual = status(&restored);
                    let projected = if binding.trigger.due(checks) {
                        WorkStatus::Due
                    } else {
                        WorkStatus::Waiting
                    };
                    let guarded = if resources.contains(&resource(i)) {
                        WorkStatus::Stale
                    } else {
                        projected
                    };
                    result.questions += 1;
                    result.stale += usize::from(actual == WorkStatus::Stale);
                    result.trigger_only_errors += usize::from(projected != actual);
                    result.false_due +=
                        usize::from(projected == WorkStatus::Due && projected != actual);
                    result.with_dependencies_errors += usize::from(guarded != actual);
                }
            }
        }
    }
    result
}

fn main() {
    let (clean, faults) = study();
    let report = serde_json::json!({
        "clean": clean, "same_source_replacement": faults, "invalidation": invalidation()
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_two_event_continuations_match_the_kernel_with_exact_triggers() {
        let (clean, faults) = study();
        for report in [&clean, &faults] {
            let perfect = Score {
                correct: 2 * report.paths,
                ..Score::default()
            };
            assert_eq!(report.inline, perfect);
            assert_eq!(report.selective, perfect);
            for score in [&report.missing, &report.conditional_bit] {
                assert_eq!(score.correct + score.unknown, perfect.correct);
            }
            assert_eq!(report.frozen.errors_on_change, report.changed);
            assert_eq!(report.frozen.errors_without_change, 0);
        }
        assert_eq!(
            (clean.paths, clean.lookups, clean.changed),
            (2592, 1311, 864)
        );
        assert!(clean.bytes.opening + clean.bytes.bare_reply < clean.bytes.inline);
        assert!(clean.bytes.inline < clean.bytes.detached);
        let replacements = faults.replacements.unwrap();
        assert_eq!(replacements.guarded, faults.missing);
        assert_eq!(replacements.stale.false_due, 1320);
        assert_eq!(replacements.stale.missed_due, 1320);
    }

    #[test]
    fn an_obligation_can_go_stale_independently_of_its_trigger() {
        let report = invalidation();
        assert_eq!(
            (report.questions, report.stale, report.false_due),
            (768, 384, 192)
        );
        assert_eq!(report.with_dependencies_errors, 0);
        let mut k = fixture(7);
        record(&mut k, TASK, Trigger::After(0), vec![resource(1)]);
        Event::Edit(1).submit(&mut k);
        assert!(capture(&k, MAIN, TASK).is_none());
    }

    #[test]
    fn current_status_and_source_do_not_establish_scope() {
        let mut k = fixture(7);
        annotate(&mut k, TASK, Trigger::After(1));
        annotate(&mut k, "another", Trigger::Always);
        let (opening, binding) = capture(&k, MAIN, TASK).unwrap();
        let (_, other) = capture(&k, MAIN, "another").unwrap();
        assert_eq!(binding.id.source, other.id.source);
        assert_eq!(opening.accept(Some(&other)), None);
        assert_eq!(opening.accept(None), None);
        let fork = k.fork_branch(MAIN, None).unwrap();
        let (child, _) = capture(&k, fork, TASK).unwrap();
        assert_eq!(child.accept(Some(&binding)), None);
        let mut foreign = binding.clone();
        foreign.id.session.push_str("-foreign");
        assert_eq!(opening.accept(Some(&foreign)), None);
        let stamp = k.branch(MAIN).unwrap().workspace_revision();
        Event::Edit(1).submit(&mut k);
        assert!(verify(&mut k, 1, true, stamp).stale_verification());
        assert!(!truth(&k));
        assert_eq!(
            capture(&k, MAIN, TASK).unwrap().0.accept(Some(&binding)),
            None
        );
    }

    #[test]
    fn missing_or_retired_items_cannot_be_reconstructed_from_history() {
        let mut k = fixture(7);
        annotate(&mut k, TASK, Trigger::After(1));
        let source = k.branch(MAIN).unwrap().latest_handle().unwrap();
        k.record_work(
            MAIN,
            WorkUpdate {
                key: TASK.into(),
                source,
                kind: WorkKind::Resolved,
                depends_on: vec![],
            },
        )
        .unwrap();
        assert!(capture(&k, MAIN, TASK).is_none());
        annotate(&mut k, TASK, Trigger::After(0));
        let blob = *k.branch(MAIN).unwrap().ingested_order().last().unwrap();
        k.redact_blob(blob, RedactionReason::Compliance).unwrap();
        assert!(capture(&k, MAIN, TASK).is_none());
    }

    #[test]
    fn binding_survives_compaction_and_serialized_restart_at_the_same_root() {
        let mut k = fixture(7);
        annotate(&mut k, TASK, Trigger::After(0));
        let (_, early) = capture(&k, MAIN, TASK).unwrap();
        for i in 0..24 {
            let turn = TurnInput::new(
                MAIN,
                TurnRole::Tool,
                BlobKind::LogOutput,
                format!("run {i} {}", "diagnostic ".repeat(64)).into_bytes(),
                i + 1,
            );
            let mut pending = k.ingest_turn(turn, &EST).unwrap().effects;
            while let Some(effect) = pending.pop() {
                if let Effect::RunCompactionJob(job) = effect {
                    pending.extend(
                        k.complete_compaction(job.job_id, Err(CompactionFailure::Timeout), &EST)
                            .unwrap()
                            .effects,
                    );
                }
            }
        }
        let b = k.branch(MAIN).unwrap();
        assert!(!b.l1().is_empty() || !b.l2().is_empty() || !b.l3().is_empty());
        let (_, binding) = capture(&k, MAIN, TASK).unwrap();
        let bytes = serde_json::to_vec(&k.to_snapshot(false)).unwrap();
        let mut restored =
            SessionKernel::from_snapshot(serde_json::from_slice(&bytes).unwrap()).unwrap();
        let (opening, _) = capture(&restored, MAIN, TASK).unwrap();
        assert_eq!(opening.accept(Some(&binding)), Some(Trigger::After(0)));
        assert_eq!(opening.accept(Some(&early)), None);
        Event::Edit(0).submit(&mut restored);
        assert!(!truth(&restored));
    }
}
