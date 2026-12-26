//! Native source reads for the offline alias experiment. Each case has its own archive.
mod support;

use compressllm_core::*;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, io};
use support::*;

const ANCHOR: &str = "AliasLedgerStart";

#[derive(Deserialize)]
struct Case {
    names: Vec<String>,
    slots: BTreeSet<usize>,
}

#[derive(Serialize)]
struct Reply {
    anchor_tokens: u64,
    reads: Vec<(usize, String, u64)>,
}

fn archive(names: &[String], est: &dyn TokenEstimator) -> (SessionKernel, Vec<HandleId>) {
    let mut k = session(512);
    ingest(&mut k, est, TurnRole::User, ANCHOR);
    let mut ids = Vec::new();
    for name in names {
        ingest(&mut k, est, TurnRole::User, &format!("Nickname: {name}"));
        ids.push(k.branch(B).unwrap().latest_handle().unwrap());
    }
    pressure(&mut k, est, 1, 12);
    let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    (k, ids)
}

fn run(case: Case, est: &dyn TokenEstimator) -> Reply {
    let (k, ids) = archive(&case.names, est);
    let opening = k.recovery_offer(B, ANCHOR, 64, est).unwrap();
    assert_eq!(opening.tickets.len(), 1);
    assert_eq!(opening.text, serde_json::to_string(&[ANCHOR]).unwrap());
    let mut reads = Vec::new();
    for slot in case.slots {
        let id = ids[slot];
        let page = k
            .recovery_after_in(&opening.tickets[0], &BTreeSet::from([id]), 64, est)
            .unwrap();
        if page.tickets.is_empty() {
            assert!(page.text.is_empty());
            continue;
        }
        assert_eq!(page.tickets.len(), 1);
        assert_eq!(page.tickets[0].source, id);
        let [quote]: [String; 1] = serde_json::from_str(&page.text).unwrap();
        let name = quote.strip_prefix("Nickname: ").unwrap();
        assert_eq!(name, case.names[slot]);
        reads.push((slot, name.to_owned(), page.estimated_tokens));
    }
    Reply {
        anchor_tokens: opening.estimated_tokens,
        reads,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cases: Vec<Case> = serde_json::from_reader(io::stdin().lock())?;
    let est = TiktokenEstimator::cl100k_base()?;
    let replies: Vec<_> = cases.into_iter().map(|case| run(case, &est)).collect();
    serde_json::to_writer(io::stdout().lock(), &replies)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_requested_occurrence_survives_compaction_and_restore() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let reply = run(
            Case {
                names: vec![
                    "release pause".into(),
                    "release pause".into(),
                    "other".into(),
                ],
                slots: BTreeSet::from([1]),
            },
            &est,
        );
        assert_eq!(reply.reads.len(), 1);
        assert_eq!(reply.reads[0].0, 1);
        assert_eq!(reply.reads[0].1, "release pause");
        assert!(reply.anchor_tokens > 0 && reply.reads[0].2 > 0);
    }

    #[test]
    fn a_fork_cannot_read_later_parent_sources_and_old_tickets_expire() {
        let est = DefaultHeuristicEstimator;
        let (mut k, _) = archive(&["shared".into()], &est);
        let fork = k.fork_branch(B, None).unwrap();
        let old = k.recovery_offer(B, ANCHOR, 64, &est).unwrap();
        ingest(&mut k, &est, TurnRole::User, "Nickname: parent only");
        let id = k.branch(B).unwrap().latest_handle().unwrap();
        let scope = BTreeSet::from([id]);
        assert!(matches!(
            k.recovery_after_in(&old.tickets[0], &scope, 64, &est),
            Err(KernelError::StaleHead)
        ));
        let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
        for branch in [B, fork] {
            let opening = k.recovery_offer(branch, ANCHOR, 64, &est).unwrap();
            let page = k
                .recovery_after_in(&opening.tickets[0], &scope, 64, &est)
                .unwrap();
            if branch == B {
                assert_eq!(page.text, r#"["Nickname: parent only"]"#);
            } else {
                assert!(page.text.is_empty() && page.tickets.is_empty());
                assert_eq!(page.matched, 0);
            }
        }
    }

    #[test]
    fn a_redacted_or_over_budget_slot_has_no_quote() {
        let est = DefaultHeuristicEstimator;
        let (mut k, ids) = archive(&["example".into()], &est);
        let scope = BTreeSet::from([ids[0]]);
        let opening = k.recovery_offer(B, ANCHOR, 64, &est).unwrap();
        let short = k
            .recovery_after_in(&opening.tickets[0], &scope, 1, &est)
            .unwrap();
        assert_eq!(short.matched, 1);
        assert!(short.text.is_empty());
        let blob = k.branch(B).unwrap().handles().get(&ids[0]).unwrap().sources[0].blob_id;
        k.redact_blob(blob, RedactionReason::Compliance).unwrap();
        let opening = k.recovery_offer(B, ANCHOR, 64, &est).unwrap();
        let gone = k
            .recovery_after_in(&opening.tickets[0], &scope, 64, &est)
            .unwrap();
        assert_eq!(gone.matched, 0);
        assert!(gone.text.is_empty());
    }
}
