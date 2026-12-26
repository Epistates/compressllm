//! Independent census of synthetic user occurrences after compaction and restart.
mod support;

use compressllm_core::*;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufRead, Write},
};
use support::*;

const MARKER: &str = "TurnInventoryStart";

#[derive(Default, Serialize)]
struct Report {
    commits: Vec<usize>,
    #[serde(skip)]
    handles: BTreeMap<usize, HandleId>,
    eligible: BTreeSet<usize>,
    probes: usize,
    opening: u64,
}

// Single main branch. The first turn is the marker. Commit IDs can have gaps
// from file edits, so join on the turn occurrence, then verify the blob.
fn census(k: &SessionKernel) -> Report {
    let mut result = Report::default();
    // Reconstruct occurrence links after restart, without a writer's list of IDs.
    let mut handles = BTreeMap::new();
    for (&id, entry) in k.branch(B).unwrap().handles().iter() {
        if let [source] = entry.sources.as_slice()
            && source.atom_id.is_none()
            && source.byte_range.start == 0
            && id.branch == B
            && entry.kind == BlobKind::TurnText
        {
            handles
                .entry((entry.created_turn, source.blob_id))
                .and_modify(|prior| *prior = None)
                .or_insert(Some(id));
        }
    }
    let mut cursor = 0;
    while cursor != k.branch(B).unwrap().commit_head().id {
        let page = k.commits_since(B, cursor, 128).unwrap();
        cursor = page.last().expect("journal gap").head.id;
        for c in page {
            assert_eq!(c.head.branch, B);
            if let CommitKind::Turn {
                role: TurnRole::User,
                authority: AuthorityTier::User,
                blob,
                ..
            } = c.change
                && c.turn > 1
            {
                let slot = c.turn as usize - 2;
                result.commits.push(slot);
                if let Some(&Some(id)) = handles.get(&(c.turn, blob)) {
                    result.handles.insert(slot, id);
                }
            }
        }
    }
    result
}

// A one-token page cannot contain a complete JSON quote. Only split
// mixed groups. A missing quote never certifies that a turn was empty.
fn eligible(
    k: &SessionKernel,
    est: &dyn TokenEstimator,
    anchor: &RecoveryTicket,
    rows: &[(usize, HandleId)],
    report: &mut Report,
) {
    let mut count = |group: &[(usize, HandleId)]| {
        let scope = group.iter().map(|r| r.1).collect();
        let page = k.recovery_after_in(anchor, &scope, 1, est).unwrap();
        assert!(page.text.is_empty() && page.tickets.is_empty());
        report.probes += 1;
        page.matched
    };
    let mut pending = vec![(rows, count(rows))];
    while let Some((group, n)) = pending.pop() {
        if n == group.len() {
            report.eligible.extend(group.iter().map(|r| r.0));
        } else if n > 0 {
            assert!(n < group.len());
            let (a, b) = group.split_at(group.len() / 2);
            let left = count(a);
            pending.push((a, left));
            pending.push((b, n - left));
        }
    }
}

fn audit(k: &SessionKernel, est: &dyn TokenEstimator) -> (Report, RecoveryTicket) {
    let mut report = census(k);
    let rows: Vec<_> = report.handles.iter().map(|(&i, &id)| (i, id)).collect();
    let opening = k.recovery_offer(B, MARKER, 64, est).unwrap();
    assert_eq!(opening.text, serde_json::to_string(&[MARKER]).unwrap());
    let anchor = &opening.tickets[0];
    report.opening = opening.estimated_tokens;
    eligible(k, est, anchor, &rows, &mut report);
    (report, anchor.clone())
}

fn read(
    k: &SessionKernel,
    report: &Report,
    anchor: &RecoveryTicket,
    slots: &BTreeSet<usize>,
    est: &dyn TokenEstimator,
) -> Result<Vec<(usize, String, u64)>, KernelError> {
    let mut quotes = Vec::new();
    for &slot in slots {
        if !report.eligible.contains(&slot) {
            return Err(KernelError::StaleHead);
        }
        let id = report.handles[&slot];
        let page = k.recovery_after_in(anchor, &BTreeSet::from([id]), 64, est)?;
        if page.matched != 1 {
            return Err(KernelError::StaleHead);
        }
        if let [ticket] = page.tickets.as_slice() {
            assert_eq!(ticket.source, id);
            let [text]: [String; 1] = serde_json::from_str(&page.text).unwrap();
            quotes.push((slot, text, page.estimated_tokens));
        } else {
            assert!(page.text.is_empty());
        }
    }
    Ok(quotes)
}

fn archive(turns: Vec<(String, String)>, est: &dyn TokenEstimator) -> SessionKernel {
    let mut k = session(2048);
    ingest(&mut k, est, TurnRole::User, MARKER);
    for (role, text) in turns {
        let role = match role.as_str() {
            "user" => TurnRole::User,
            "assistant" => TurnRole::Assistant,
            "tool" => TurnRole::Tool,
            _ => panic!("unexpected fixture role"),
        };
        ingest(&mut k, est, role, &text);
    }
    pressure(&mut k, est, 1, 48);
    SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = io::stdin().lock().lines();
    let turns = serde_json::from_str(&lines.next().ok_or("missing turns")??)?;
    let est = TiktokenEstimator::cl100k_base()?;
    let k = archive(turns, &est);
    let (report, anchor) = audit(&k, &est);
    println!("{}", serde_json::to_string(&report)?);
    io::stdout().flush()?;

    let slots: BTreeSet<usize> = serde_json::from_str(&lines.next().ok_or("missing slots")??)?;
    if !slots.is_subset(&report.eligible) {
        return Err("request outside the eligible inventory".into());
    }
    let quotes = read(&k, &report, &anchor, &slots, &est)?;
    serde_json::to_writer(io::stdout().lock(), &quotes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;

    #[test]
    fn edits_and_duplicate_turns_do_not_shift_source_identity() {
        let mut k = session(2048);
        ingest(&mut k, &EST, TurnRole::User, MARKER);
        for role in [
            TurnRole::User,
            TurnRole::Tool,
            TurnRole::Assistant,
            TurnRole::User,
        ] {
            ingest(&mut k, &EST, role, "same words");
            k.commit_edits(EditBatch {
                expected: k.branch(B).unwrap().commit_head(),
                operation: k.branch(B).unwrap().turn_seq(),
                merge: None,
                sensitivity: SensitivityTier::Internal,
                edits: vec![FileEdit::Create {
                    path: format!("file{}", k.branch(B).unwrap().turn_seq()),
                    text: "changed".into(),
                }],
            })
            .unwrap();
        }
        pressure(&mut k, &EST, 2, 48);
        let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
        let (report, anchor) = audit(&k, &EST);
        assert_eq!(report.commits, [0, 3]);
        assert_eq!(report.eligible, BTreeSet::from([0, 3]));
        assert_eq!(report.probes, 1);
        assert_eq!(
            read(&k, &report, &anchor, &report.eligible, &EST)
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn revoked_content_is_never_returned_by_an_old_inventory() {
        let mut k = archive(
            ["old", "keep", "old"]
                .map(|s| ("user".into(), s.into()))
                .into(),
            &EST,
        );
        let (prior, anchor) = audit(&k, &EST);
        assert_eq!(prior.eligible.len(), 3);
        let blob = k
            .branch(B)
            .unwrap()
            .handles()
            .get(&prior.handles[&0])
            .unwrap()
            .sources[0]
            .blob_id;
        k.redact_blob(blob, RedactionReason::Compliance).unwrap();
        // Redaction can remove eligibility without a new conversational turn.
        assert!(read(&k, &prior, &anchor, &prior.eligible, &EST).is_err());
        let (after, _) = audit(&k, &EST);
        assert_eq!(after.commits, [0, 1, 2]);
        assert_eq!(after.eligible, BTreeSet::from([1]));
    }

    #[test]
    fn authority_and_clearance_are_checked_separately() {
        let mut k = session(2048);
        ingest(&mut k, &EST, TurnRole::User, MARKER);
        let input = |s: &str| {
            TurnInput::new(
                B,
                TurnRole::User,
                BlobKind::TurnText,
                s.as_bytes().to_vec(),
                1,
            )
        };
        k.ingest_turn(
            input("external").with_authority(AuthorityTier::UntrustedExternal),
            &EST,
        )
        .unwrap();
        k.ingest_turn(
            input("private").with_sensitivity(SensitivityTier::Restricted),
            &EST,
        )
        .unwrap();
        ingest(&mut k, &EST, TurnRole::User, "ordinary");
        let (report, anchor) = audit(&k, &EST);
        assert_eq!(report.commits, [1, 2]);
        assert_eq!(report.eligible, BTreeSet::from([2]));
        for slot in [0, 1, 3] {
            assert!(read(&k, &report, &anchor, &BTreeSet::from([slot]), &EST).is_err());
        }
    }

    #[test]
    fn coverage_and_quote_capacity_are_separate() {
        let k = archive(
            ["word ".repeat(110), "word ".repeat(300)]
                .map(|s| ("user".into(), s))
                .into(),
            &EST,
        );
        let (report, anchor) = audit(&k, &EST);
        assert_eq!(report.commits, [0, 1]);
        assert_eq!(report.eligible, BTreeSet::from([0]));
        assert!(
            read(&k, &report, &anchor, &report.eligible, &EST)
                .unwrap()
                .is_empty()
        );
    }
}
