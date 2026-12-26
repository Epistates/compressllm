//! Compare full kernel replay with polling a host-owned projection of current work.
//! Synthetic inputs only. The raw event stream contains source bytes.
use compressllm_core::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;

#[path = "work_sync/bounded.rs"]
mod bounded;

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;
const CHECK: &str = "build/test";
const DOC: &str = "build/docs";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Row(WorkKind, HandleId, String);

type Rows = BTreeMap<String, Row>;

fn view(k: &SessionKernel) -> Rows {
    k.work_items(MAIN)
        .unwrap()
        .into_iter()
        .map(|item| {
            (
                item.key.to_owned(),
                Row(
                    item.kind.clone(),
                    item.source,
                    json!(item.status).as_str().unwrap().to_owned(),
                ),
            )
        })
        .collect()
}

fn encode(value: &impl Serialize) -> Vec<u8> {
    serde_json::to_vec(value).unwrap()
}

fn digest(rows: &Rows) -> String {
    blake3::hash(&encode(rows)).to_hex().to_string()
}

// The host supplies a unique session lineage and a high-water mark from its
// ordered log. Neither workspace revisions nor commit IDs cover every update.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Point {
    session: String,
    branch: BranchId,
    through: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Stamp {
    point: Point,
    digest: String,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Projection {
    stamp: Stamp,
    rows: Rows,
}

impl Projection {
    fn capture(k: &SessionKernel, through: usize) -> Self {
        let rows = view(k);
        let point = Point {
            session: k.config().session_tag.clone(),
            branch: MAIN,
            through,
        };
        Self {
            stamp: Stamp {
                point,
                digest: digest(&rows),
            },
            rows,
        }
    }
}

#[derive(Serialize, Deserialize)]
enum Data {
    Full(Rows),
    // A null range removes rows without retransmitting revoked keys.
    Changes {
        base: Stamp,
        rows: Rows,
        // Half-open indices into the exact ordered base, before insertions or removals.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        ranges: Vec<(usize, usize, Option<String>)>,
    },
    Retain {
        base: Stamp,
        keep: Vec<(usize, usize)>,
        rows: Rows,
    },
    Events(Vec<KernelEvent>),
}

#[derive(Serialize, Deserialize)]
struct Reply {
    result: Stamp,
    data: Data,
}

#[derive(Serialize)]
enum Request<'a> {
    Read(&'a Point),
    Item(&'a Point, &'a str),
    Update(&'a Point, &'a Stamp),
    Replay(&'a Point, usize),
}

fn full(copy: &Projection) -> Vec<u8> {
    encode(&Reply {
        result: copy.stamp.clone(),
        data: Data::Full(copy.rows.clone()),
    })
}

fn changes(old: &Projection, current: &Projection, group_status: bool) -> Vec<u8> {
    let mut rows = BTreeMap::new();
    let mut ranges: Vec<(usize, usize, Option<String>)> = vec![];
    for (i, (key, previous)) in old.rows.iter().enumerate() {
        let update = match current.rows.get(key) {
            Some(row) if row == previous => continue,
            Some(row) if group_status && previous.0 == row.0 && previous.1 == row.1 => {
                Some(row.2.clone())
            }
            Some(row) => {
                rows.insert(key.clone(), row.clone());
                continue;
            }
            None => None,
        };
        if let Some((_, end, status)) = ranges.last_mut()
            && *end == i
            && *status == update
        {
            *end += 1;
        } else {
            ranges.push((i, i + 1, update));
        }
    }
    for (key, row) in &current.rows {
        if !old.rows.contains_key(key) {
            rows.insert(key.clone(), row.clone());
        }
    }
    encode(&Reply {
        result: current.stamp.clone(),
        data: Data::Changes {
            base: old.stamp.clone(),
            rows,
            ranges,
        },
    })
}

// Decode into a new view. A rejected response yields no current answer.
// The digest checks reconstruction, not authenticity of a remote sender.
fn receive(previous: Option<&Projection>, requested: &Point, wire: &[u8]) -> Option<Projection> {
    let Reply { result, data } = serde_json::from_slice(wire).ok()?;
    if &result.point != requested {
        return None;
    }
    let checked_base = |base: &Stamp| {
        let old = previous?;
        if &old.stamp != base
            || base.point.session != requested.session
            || base.point.branch != requested.branch
            || base.point.through >= requested.through
            || digest(&old.rows) != base.digest
        {
            return None;
        }
        Some(&old.rows)
    };
    let rows = match data {
        Data::Full(rows) => rows,
        Data::Retain {
            base,
            keep,
            mut rows,
        } => {
            let old: Vec<_> = checked_base(&base)?.iter().collect();
            let mut prev_end = 0;
            for (start, end) in keep {
                if start < prev_end || start >= end {
                    return None;
                }
                for &(key, row) in old.get(start..end)? {
                    if rows.insert(key.clone(), row.clone()).is_some() {
                        return None;
                    }
                }
                prev_end = end;
            }
            rows
        }
        Data::Changes { base, rows, ranges } => {
            let old = checked_base(&base)?;
            let mut next = old.clone();
            if !ranges.is_empty() {
                let keys: Vec<_> = old.keys().collect();
                let mut prev_end = 0;
                for (start, end, status) in ranges {
                    if start < prev_end || start >= end {
                        return None;
                    }
                    for &key in keys.get(start..end)? {
                        if rows.contains_key(key) {
                            return None;
                        }
                        if let Some(value) = &status {
                            next.get_mut(key)?.2.clone_from(value);
                        } else {
                            next.remove(key)?;
                        }
                    }
                    prev_end = end;
                }
            }
            next.extend(rows);
            next
        }
        Data::Events(_) => return None,
    };
    (digest(&rows) == result.digest).then_some(Projection {
        stamp: result,
        rows,
    })
}

struct Boundary {
    label: &'static str,
    current: Projection,
    events: Vec<KernelEvent>,
    snapshot: KernelSnapshot,
    root: RootHash,
}

struct Trace {
    host: SessionKernel,
    cuts: Vec<Boundary>,
}

impl Trace {
    fn mark(&mut self, label: &'static str) {
        let events = self.host.drain_event_log();
        assert!(!events.is_empty());
        let before = self
            .cuts
            .last()
            .map_or(0, |b| b.current.stamp.point.through);
        self.cuts.push(Boundary {
            label,
            current: Projection::capture(&self.host, before + events.len()),
            events,
            snapshot: self.host.to_snapshot(false),
            root: self.host.canonical_root_hash(MAIN).unwrap(),
        });
    }

    fn settle(&mut self, mut effects: Vec<Effect>) {
        while let Some(effect) = effects.pop() {
            if let Effect::RunCompactionJob(job) = effect {
                effects.extend(
                    self.host
                        .complete_compaction(job.job_id, Err(CompactionFailure::Timeout), &EST)
                        .unwrap()
                        .effects,
                );
            }
        }
    }

    fn turn(&mut self, text: String, tool: bool) -> BlobId {
        let (role, kind) = if tool {
            (TurnRole::Tool, BlobKind::LogOutput)
        } else {
            (TurnRole::User, BlobKind::TurnText)
        };
        let input = TurnInput::new(MAIN, role, kind, text.into_bytes(), 0);
        let report = self.host.ingest_turn(input, &EST).unwrap();
        self.settle(report.effects);
        *self
            .host
            .branch(MAIN)
            .unwrap()
            .ingested_order()
            .last()
            .unwrap()
    }

    fn annotate(&mut self, key: &str, kind: WorkKind) {
        let source = self.host.branch(MAIN).unwrap().latest_handle().unwrap();
        self.host
            .record_work(
                MAIN,
                WorkUpdate {
                    key: key.into(),
                    source,
                    kind,
                    depends_on: vec![],
                },
            )
            .unwrap();
    }

    fn check(&mut self, revision: WorkspaceRevision, name: &str, stale: bool) -> BlobId {
        self.verify(CHECK, revision, name, stale)
    }

    fn verify(
        &mut self,
        key: &str,
        revision: WorkspaceRevision,
        name: &str,
        stale: bool,
    ) -> BlobId {
        let turn = TurnInput::new(
            MAIN,
            TurnRole::Tool,
            BlobKind::LogOutput,
            name.as_bytes().to_vec(),
            0,
        );
        let report = self
            .host
            .ingest_verification(
                turn,
                Verification {
                    key: key.into(),
                    revision,
                    passed: true,
                    depends_on: vec![resource()],
                },
                &EST,
            )
            .unwrap();
        assert_eq!(report.stale_verification(), stale);
        self.settle(report.effects);
        *self
            .host
            .branch(MAIN)
            .unwrap()
            .ingested_order()
            .last()
            .unwrap()
    }

    fn restart(&mut self) {
        let bytes = encode(&self.host.to_snapshot(false));
        let snap = serde_json::from_slice(&bytes).unwrap();
        self.host = SessionKernel::from_snapshot(snap).unwrap();
        self.host.enable_event_log();
        assert_eq!(view(&self.host), self.cuts.last().unwrap().current.rows);
    }
}

fn resource() -> EntityId {
    EntityId::Resource("src/lib.rs".into())
}

fn trace(reminders: usize, shared: bool, noisy: bool) -> Vec<Boundary> {
    let mut config = SessionConfig::new(TenantKey::from_bytes([78; 32]));
    let profile = if noisy { "work" } else { "calm" };
    config.session_tag = format!("{profile}-{reminders}-{}", u8::from(shared));
    config.budget = TokenBudget::new(1024).with_safety_margin(0, 0);
    let mut t = Trace {
        host: SessionKernel::new(config).unwrap(),
        cuts: vec![],
    };
    t.host.enable_event_log();
    let conditional = || WorkKind::Obligation {
        after: Some(CHECK.into()),
    };
    t.turn("Follow up on the release.".into(), false);
    for i in 1..reminders {
        let kind = if shared {
            conditional()
        } else {
            WorkKind::Obligation { after: None }
        };
        t.annotate(&format!("release/item-{i}"), kind);
    }
    let source = t.turn("Update the release notes.".into(), false);
    t.annotate(DOC, WorkKind::Obligation { after: None });
    t.mark("opening");
    t.annotate(DOC, conditional());
    t.mark("same_turn");
    let before = t.host.branch(MAIN).unwrap().workspace_revision();
    t.check(before, "tests initially pass", false);
    t.mark("pass");
    if noisy {
        for i in 0..24 {
            t.turn(format!("run {i} {}", "diagnostic ".repeat(64)), true);
        }
        let branch = t.host.branch(MAIN).unwrap();
        assert!(!branch.l1().is_empty() || !branch.l2().is_empty() || !branch.l3().is_empty());
        t.mark("roll");
    } else {
        t.turn("heartbeat".into(), true);
        t.mark("heartbeat");
    }
    t.restart();
    t.host.observe_entity(MAIN, resource()).unwrap();
    t.mark("edit");
    t.check(before, "late pass", true);
    t.mark("late");
    let after = t.host.branch(MAIN).unwrap().workspace_revision();
    let proof = t.check(after, "current pass", false);
    t.mark("recheck");
    t.host
        .redact_blob(proof, RedactionReason::Compliance)
        .unwrap();
    t.mark("revoke_check");
    t.restart();
    t.host
        .redact_blob(source, RedactionReason::Compliance)
        .unwrap();
    t.mark("revoke_task");
    t.turn("Release notes amended.".into(), false);
    t.annotate(DOC, conditional());
    t.mark("replace");
    t.annotate(DOC, WorkKind::Resolved);
    t.mark("resolve");
    t.turn("Build investigation finished.".into(), false);
    t.annotate("build", WorkKind::ScopeResult);
    t.mark("close");
    t.cuts
}

#[derive(Default, Debug, Serialize)]
struct Cost {
    polls: usize,
    replay: usize,
    fresh: usize,
    patches: usize,
    adaptive: usize,
    grouped: usize,
    full_replies: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    frames: Vec<[String; 6]>,
}

fn measure(cuts: &[Boundary], polls: &[usize], export: bool) -> Cost {
    let mut replica = SessionKernel::new(cuts[0].snapshot.config.clone()).unwrap();
    let mut cost = Cost::default();
    let mut client: Option<Projection> = None;
    let mut start = 0;
    for &end in polls {
        let last = &cuts[end];
        let current = &last.current;
        let point = &current.stamp.point;
        cost.polls += 1;

        let from = client.as_ref().map_or(0, |old| old.stamp.point.through);
        let events: Vec<_> = cuts[start..=end]
            .iter()
            .flat_map(|b| b.events.iter().cloned())
            .collect();
        let bytes = encode(&Reply {
            result: current.stamp.clone(),
            data: Data::Events(events),
        });
        let replay_request = encode(&Request::Replay(point, from));
        cost.replay += replay_request.len() + bytes.len();
        let reply: Reply = serde_json::from_slice(&bytes).unwrap();
        let Data::Events(events) = reply.data else {
            unreachable!()
        };
        assert_eq!(events.len() + from, point.through);
        replica.replay_events(events, &EST).unwrap();
        assert_eq!(Projection::capture(&replica, point.through), *current);
        assert_eq!(reply.result, current.stamp);
        assert!(
            replica.to_snapshot(false) == last.snapshot,
            "kernel divergence at {}",
            last.label
        );

        let read_request = encode(&Request::Read(point));
        let read = read_request.len();
        let whole = full(current);
        assert_eq!(receive(None, point, &whole).as_ref(), Some(current));
        cost.fresh += read + whole.len();
        let (update_request, update) = match &client {
            None => (read_request.clone(), whole.clone()),
            Some(old) => (
                encode(&Request::Update(point, &old.stamp)),
                changes(old, current, false),
            ),
        };
        assert_eq!(
            receive(client.as_ref(), point, &update).as_ref(),
            Some(current)
        );
        let request = update_request.len();
        cost.patches += request + update.len();
        // A client can estimate whether an update could pay for its base stamp
        // using only its previous view and the cost of an empty delta.
        let saves_space = client
            .as_ref()
            .is_some_and(|old| request + changes(old, old, false).len() < read + full(old).len());
        cost.adaptive += request + whole.len().min(update.len());
        let grouped;
        let (sent, wire) = if saves_space {
            grouped = changes(client.as_ref().unwrap(), current, true);
            assert_eq!(
                receive(client.as_ref(), point, &grouped).as_ref(),
                Some(current)
            );
            let shortest = [&whole, &update, &grouped]
                .into_iter()
                .min_by_key(|v| v.len())
                .unwrap();
            (&update_request, shortest)
        } else {
            (&read_request, &whole)
        };
        cost.grouped += sent.len() + wire.len();
        cost.full_replies += usize::from(wire == &whole);
        client = receive(client.as_ref(), point, wire);
        if export {
            cost.frames.push(
                [&replay_request, &bytes, &read_request, &whole, sent, wire]
                    .map(|v| std::str::from_utf8(v).unwrap().to_owned()),
            );
        }
        assert_eq!(client.as_ref(), Some(current));
        start = end + 1;
    }
    assert_eq!(start, cuts.len());
    cost
}

// Simulate a client resuming one checkpoint behind the available patch.
// Compare recovering with a full read to building a patch from the actual base.
fn gaps(cuts: &[Boundary]) -> serde_json::Value {
    let (mut rejected, mut retry, mut direct) = (0, 0, 0);
    for window in cuts.windows(3) {
        let (old, missed, goal) = (&window[0].current, &window[1].current, &window[2].current);
        let point = &goal.stamp.point;
        let bad = changes(missed, goal, true);
        assert!(receive(Some(old), point, &bad).is_none());
        rejected += 1;
        let read = full(goal);
        assert_eq!(receive(None, point, &read).as_ref(), Some(goal));
        let request = encode(&Request::Update(point, &old.stamp)).len();
        retry += request + bad.len() + encode(&Request::Read(point)).len() + read.len();
        let catch_up = changes(old, goal, true);
        assert_eq!(receive(Some(old), point, &catch_up).as_ref(), Some(goal));
        direct += request + read.len().min(catch_up.len());
    }
    json!({"rejected":rejected,"retry":retry,"from_actual_base":direct})
}

fn main() {
    let export = match std::env::args().nth(1).as_deref() {
        Some("--bounded") => return bounded::run(),
        Some("--frames") => true,
        None => false,
        _ => panic!("expected --frames, --bounded or no arguments"),
    };
    for (size, shared, noisy) in [
        (1, false, true),
        (8, false, true),
        (64, false, true),
        (64, true, true),
        (64, true, false),
    ] {
        let cuts = trace(size, shared, noisy);
        let unchanged: Vec<_> = cuts
            .windows(2)
            .filter(|p| p[0].root == p[1].root && p[0].current.rows != p[1].current.rows)
            .map(|p| p[1].label)
            .collect();
        let every: Vec<_> = (0..cuts.len()).collect();
        println!(
            "{}",
            json!({
                "reminders":size, "shared":shared, "noisy":noisy, "unchanged_root":unchanged,
                "events":cuts.last().unwrap().current.stamp.point.through,
                "gaps":gaps(&cuts), "every":measure(&cuts, &every, export),
                "batched":measure(&cuts, &[0,3,7,11], export),
                "once":measure(&cuts, &[11], export),
            })
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_polling_schedules_reconstruct_the_same_live_work() {
        for (size, shared) in [(1, false), (8, false), (64, false), (64, true)] {
            let cuts = trace(size, shared, true);
            let every = measure(&cuts, &(0..cuts.len()).collect::<Vec<_>>(), false);
            let batched = measure(&cuts, &[0, 3, 7, 11], false);
            let once = measure(&cuts, &[11], false);
            assert_eq!(once.grouped, once.fresh);
            assert!(batched.grouped <= batched.fresh);
            assert!(every.grouped <= every.fresh);
            if shared {
                assert!(every.grouped < every.adaptive / 2);
            }
            assert_eq!(gaps(&cuts)["rejected"], cuts.len() - 2);
        }
    }

    #[test]
    fn revocation_invalidates_the_work_view_and_removes_the_old_source() {
        let cuts = trace(8, true, true);
        let before = &cuts[6].current;
        let revoked = &cuts[7].current;
        let removed = &cuts[8].current;
        assert_eq!(before.rows[DOC].2, "due");
        assert_eq!(revoked.rows[DOC].2, "waiting");
        assert!(!revoked.rows.contains_key(CHECK));
        assert!(!removed.rows.contains_key(DOC));
        for (old, new, key) in [(before, revoked, CHECK), (revoked, removed, DOC)] {
            assert_ne!(old.stamp.digest, new.stamp.digest);
            let wire = changes(old, new, true);
            assert!(!std::str::from_utf8(&wire).unwrap().contains(key));
            assert_eq!(
                receive(Some(old), &new.stamp.point, &wire).as_ref(),
                Some(new)
            );
        }
    }

    #[test]
    fn lost_or_out_of_order_delivery_never_returns_a_stale_view() {
        let cuts = trace(8, true, false);
        let old = &cuts[1].current;
        let goal = &cuts[2].current;
        let point = &goal.stamp.point;
        let wire = changes(old, goal, true);
        assert!(receive(None, point, &wire).is_none());
        assert!(receive(Some(goal), point, &wire).is_none());
        assert!(receive(Some(old), point, &full(old)).is_none());
        assert!(receive(Some(old), point, &wire[..wire.len() - 1]).is_none());
        let mut wrong = point.clone();
        wrong.branch = BranchId(1);
        assert!(receive(Some(old), &wrong, &wire).is_none());
        wrong = point.clone();
        wrong.session.push_str("-other");
        assert!(receive(Some(old), &wrong, &wire).is_none());
        let mut damaged: Projection = serde_json::from_slice(&encode(old)).unwrap();
        damaged.rows.remove(DOC);
        assert!(receive(Some(&damaged), point, &wire).is_none());
        assert_eq!(receive(None, point, &full(goal)).as_ref(), Some(goal));
    }

    #[test]
    fn bad_ranges_and_incomplete_edits_do_not_publish_partial_answers() {
        let cuts = trace(8, true, false);
        let old = &cuts[6].current;
        let goal = &cuts[7].current;
        let wire = changes(old, goal, true);
        for n in 0..4 {
            let mut bad: Reply = serde_json::from_slice(&wire).unwrap();
            let Data::Changes { ranges, .. } = &mut bad.data else {
                unreachable!()
            };
            match n {
                0 => ranges.clear(),
                1 => ranges[0].1 = usize::MAX,
                2 => ranges.insert(0, ranges[0].clone()),
                _ => ranges[0].2 = Some("due".into()),
            }
            assert!(receive(Some(old), &goal.stamp.point, &encode(&bad)).is_none());
        }
        assert_eq!(
            receive(Some(old), &goal.stamp.point, &wire).as_ref(),
            Some(goal)
        );
    }
}
