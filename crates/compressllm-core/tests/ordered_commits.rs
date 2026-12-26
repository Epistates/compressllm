use compressllm_core::*;

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;

fn kernel() -> SessionKernel {
    SessionKernel::new(SessionConfig::new(TenantKey::from_bytes([54; 32]))).unwrap()
}
fn head(k: &SessionKernel, b: BranchId) -> CommitHead {
    k.branch(b).unwrap().commit_head()
}
fn batch(expected: CommitHead, operation: u64, edits: Vec<FileEdit>) -> EditBatch {
    EditBatch {
        expected,
        operation,
        edits,
        merge: None,
        sensitivity: SensitivityTier::Internal,
    }
}
fn create(text: &str) -> FileEdit {
    FileEdit::Create {
        path: "a".into(),
        text: text.into(),
    }
}
fn replace(offset: u64, old: &str, new: &str) -> FileEdit {
    FileEdit::Replace {
        path: "a".into(),
        offset,
        old: old.into(),
        new: new.into(),
    }
}
fn restore(k: &SessionKernel) -> SessionKernel {
    let snap = k.to_snapshot(false);
    let bytes = serde_json::to_vec(&snap).unwrap();
    let r = SessionKernel::from_snapshot(serde_json::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(snap, r.to_snapshot(false));
    r
}
fn turn(k: &mut SessionKernel, b: BranchId, text: &str) {
    k.ingest_turn(
        TurnInput::new(
            b,
            TurnRole::Tool,
            BlobKind::TurnText,
            text.as_bytes().to_vec(),
            0,
        ),
        &EST,
    )
    .unwrap();
}

#[test]
fn ordered_utf8_atomicity_and_retry_identity() {
    let mut k = kernel();
    k.enable_event_log();
    let base = head(&k, MAIN);
    let original = batch(base, 1, vec![create("α\r\n"), replace(2, "\r\n", "!")]);
    let launch = k.branch(MAIN).unwrap().workspace_revision();
    let first = k.commit_edits(original.clone()).unwrap();
    assert_ne!(launch, k.branch(MAIN).unwrap().workspace_revision());
    assert_eq!(
        k.branch(MAIN).unwrap().workspace_file("a").unwrap(),
        Some("α!")
    );
    assert!(k.blobs().is_empty());
    assert!(k.branch(MAIN).unwrap().l0().is_empty());
    assert_eq!(k.drain_event_log().len(), 1);
    let state = k.to_snapshot(false);
    for edit in [
        replace(1, "", "bad"),
        replace(u64::MAX, "a", ""),
        replace(0, "x", ""),
        create("duplicate"),
        FileEdit::Delete {
            path: "a".into(),
            old: "α!".into(),
        },
        FileEdit::Rename {
            from: "a".into(),
            to: "a".into(),
        },
    ] {
        assert!(
            k.commit_edits(batch(first, 2, vec![replace(2, "!", "?"), edit]))
                .is_err()
        );
        assert_eq!(k.to_snapshot(false), state);
    }
    assert_eq!(
        k.commit_edits(batch(base, 2, vec![create("stale")])),
        Err(KernelError::StaleHead)
    );
    assert_eq!(
        k.commit_edits(batch(first, 1, vec![replace(2, "!", "?")])),
        Err(KernelError::StaleHead)
    );
    assert!(k.drain_event_log().is_empty());
    let end = k
        .commit_edits(batch(
            first,
            2,
            vec![
                FileEdit::Rename {
                    from: "a".into(),
                    to: "b".into(),
                },
                FileEdit::Delete {
                    path: "b".into(),
                    old: "α!".into(),
                },
                create("new"),
            ],
        ))
        .unwrap();
    let mut saved = restore(&k);
    saved.enable_event_log();
    let launch = saved.branch(MAIN).unwrap().workspace_revision();
    assert_eq!(saved.commit_edits(original).unwrap(), first);
    assert_eq!(launch, saved.branch(MAIN).unwrap().workspace_revision());
    assert_eq!(head(&saved, MAIN), end);
    assert!(saved.drain_event_log().is_empty());
    assert_eq!(
        saved
            .workspace_file_at(MAIN, first.id, "a")
            .unwrap()
            .unwrap(),
        "α!"
    );
    assert_eq!(
        saved.workspace_file_at(MAIN, end.id, "a").unwrap().unwrap(),
        "new"
    );
    assert_eq!(saved.workspace_file_at(MAIN, end.id, "b").unwrap(), None);
}
#[test]
fn merges_preserve_occurrences_without_transferring_authority() {
    let mut k = kernel();
    turn(&mut k, MAIN, "A");
    let child = k.fork_branch(MAIN, None).unwrap();
    turn(&mut k, child, "B");
    turn(&mut k, MAIN, "B");
    let cursor = head(&k, MAIN);
    turn(&mut k, child, "A");
    turn(&mut k, child, "B");
    k.pin_constraint(
        ConstraintInput::new(child, AuthorityTier::System, "pin", 0),
        &EST,
    )
    .unwrap();
    let launch = k.branch(MAIN).unwrap().workspace_revision();
    k.merge_branch(child, MAIN).unwrap();
    assert_ne!(launch, k.branch(MAIN).unwrap().workspace_revision());
    k.merge_branch(child, MAIN).unwrap();
    k.drop_branch(child).unwrap();
    let k = restore(&k);
    assert_eq!(k.reconstruct_raw(MAIN).unwrap(), b"ABBABpin");
    assert_eq!(
        k.branch(MAIN)
            .unwrap()
            .constraints()
            .active_constraints()
            .count(),
        0
    );
    let history = k.commits_since(MAIN, 0, 100).unwrap();
    assert_eq!(history.len(), 9);
    assert_eq!(k.commits_since(MAIN, cursor.id, 2).unwrap(), history[2..4]);
    for pair in history.windows(2) {
        assert_eq!(
            k.commits_since(MAIN, pair[0].head.id, 1).unwrap(),
            pair[1..]
        );
    }
}

#[test]
fn divergent_workspaces_need_an_explicit_first_parent_resolution() {
    let mut k = kernel();
    k.enable_event_log();
    k.commit_edits(batch(head(&k, MAIN), 1, vec![create("A")]))
        .unwrap();
    let child = k.fork_branch(MAIN, None).unwrap();
    let other = k
        .commit_edits(batch(head(&k, child), 1, vec![replace(0, "A", "B")]))
        .unwrap();
    let ours = k
        .commit_edits(batch(head(&k, MAIN), 2, vec![replace(0, "A", "C")]))
        .unwrap();
    assert!(k.edits_at(MAIN, other.id).is_err());
    assert!(k.merge_branch(child, MAIN).is_err());
    let mut resolution = batch(ours, 3, vec![replace(0, "C", "D")]);
    resolution.merge = Some(other);
    turn(&mut k, child, "result");
    assert_eq!(
        k.commit_edits(resolution.clone()),
        Err(KernelError::StaleHead)
    );
    resolution.merge = Some(head(&k, child));
    let resolved = k.commit_edits(resolution.clone()).unwrap();
    k.drop_branch(child).unwrap();
    assert_eq!(k.commit_edits(resolution).unwrap(), resolved);
    let mut replay = kernel();
    for event in k.drain_event_log() {
        replay
            .step(
                serde_json::from_slice(&serde_json::to_vec(&event).unwrap()).unwrap(),
                &EST,
            )
            .unwrap();
    }
    let saved = restore(&k);
    assert_eq!(saved.to_snapshot(false), replay.to_snapshot(false));
    for (id, text) in [(other.id, "B"), (ours.id, "C"), (resolved.id, "D")] {
        assert_eq!(
            saved.workspace_file_at(MAIN, id, "a").unwrap().unwrap(),
            text
        );
    }
    assert_eq!(saved.reconstruct_raw(MAIN).unwrap(), b"result");
}
#[test]
fn redaction_removes_dependent_preimages_and_blocks_checkout_across_restart() {
    let mut k = kernel();
    let safe = k
        .commit_edits(batch(head(&k, MAIN), 1, vec![create("ok")]))
        .unwrap();
    let child = k.fork_branch(MAIN, None).unwrap();
    let secret = batch(head(&k, child), 1, vec![replace(0, "ok", "withheld")]);
    let change = k.commit_edits(secret.clone()).unwrap();
    let end = k
        .commit_edits(batch(change, 2, vec![replace(0, "withheld", "gone")]))
        .unwrap();
    let CommitKind::Edits { blob, .. } = k.commits_since(child, change.id, 1).unwrap()[0].change
    else {
        panic!()
    };
    let CommitKind::Edits { blob: remove, .. } =
        k.commits_since(child, safe.id, 2).unwrap()[1].change
    else {
        panic!()
    };
    assert_ne!(blob, remove);
    let before = k.canonical_root_hash(child).unwrap();
    k.redact_blob(remove, RedactionReason::Pii).unwrap();
    assert_ne!(before, k.canonical_root_hash(child).unwrap());
    let mut k = restore(&k);
    assert_eq!(
        k.check_anchor(end, "a", "gone"),
        Err(KernelError::HistoryGap)
    );
    assert!(
        !serde_json::to_string(&k.to_snapshot(false))
            .unwrap()
            .contains("withheld")
    );
    assert_eq!(k.commit_edits(secret), Err(KernelError::HistoryGap));
    assert_eq!(k.edits_at(child, end.id), Err(KernelError::HistoryGap));
    assert_eq!(
        k.workspace_file_at(child, change.id, "a"),
        Err(KernelError::HistoryGap)
    );
    assert_eq!(
        k.branch(child).unwrap().workspace_file("a"),
        Err(KernelError::HistoryGap)
    );
    assert_eq!(
        k.branch(MAIN).unwrap().workspace_file("a").unwrap(),
        Some("ok")
    );
    k.drop_branch(child).unwrap();
    let mut k = restore(&k);
    assert_eq!(k.to_snapshot(false).journal.commits.len(), 1);
    assert!(
        k.commit_edits(batch(safe, 2, vec![replace(0, "ok", "new")]))
            .unwrap()
            .id
            > end.id
    );
}
#[test]
fn restore_rejects_broken_edges_payloads_and_roots() {
    let mut k = kernel();
    k.commit_edits(batch(head(&k, MAIN), 1, vec![create("A")]))
        .unwrap();
    let snap = k.to_snapshot(false);
    let mut bad = snap.clone();
    bad.journal.commits[0].parent = 1;
    assert!(SessionKernel::from_snapshot(bad).is_err());
    let mut bad = snap.clone();
    bad.journal.batches[0].1[0] = create("B");
    assert!(SessionKernel::from_snapshot(bad).is_err());
    let mut bad = snap.clone();
    bad.journal.commits[0].change = CommitKind::Fork { source: MAIN };
    assert!(SessionKernel::from_snapshot(bad).is_err());
    let mut bad = snap;
    bad.branches[0].commit_root = None;
    assert!(SessionKernel::from_snapshot(bad).is_err());
}

#[test]
fn a_reader_can_only_acknowledge_whole_first_parent_batches() {
    let mut k = kernel();
    let base = k
        .commit_edits(batch(head(&k, MAIN), 1, vec![create("a")]))
        .unwrap();
    let child = k.fork_branch(MAIN, None).unwrap();
    let src = k
        .commit_edits(batch(
            head(&k, child),
            1,
            vec![replace(0, "a", "child only")],
        ))
        .unwrap();
    let mut merge = batch(
        base,
        2,
        vec![replace(0, "a", "merged"), replace(6, "", "!")],
    );
    merge.merge = Some(src);
    let resolved = k.commit_edits(merge).unwrap();
    assert_eq!(
        k.workspace_delta(MAIN, src.id, 1024, &EST),
        Err(KernelError::StaleHead)
    );
    let small = k.workspace_delta(MAIN, base.id, 1, &EST).unwrap();
    assert_eq!(
        (small.through, small.stop, small.text.as_str()),
        (base.id, Some(DeltaStop::Budget), "")
    );
    let mut secret = batch(resolved, 3, vec![replace(0, "merged", "private")]);
    secret.sensitivity = SensitivityTier::Restricted;
    k.commit_edits(secret).unwrap();
    let view = k.workspace_delta(MAIN, base.id, 1024, &EST).unwrap();
    assert_eq!(
        (view.through, view.stop),
        (resolved.id, Some(DeltaStop::Sensitivity))
    );
    assert!(!view.text.contains("child only") && !view.text.contains("private"));
    let row: serde_json::Value = serde_json::from_str(&view.text).unwrap();
    assert_eq!(row["edits"].as_array().unwrap().len(), 2);
    assert_eq!(view.estimated_tokens, EST.estimate(&view.text).estimated);
}

#[test]
fn paging_and_historical_rename_follow_ordered_operations() {
    let mut k = kernel();
    let start = k
        .commit_edits(batch(
            head(&k, MAIN),
            1,
            vec![
                create("α"),
                FileEdit::Rename {
                    from: "a".into(),
                    to: "b".into(),
                },
                create("new"),
                FileEdit::Replace {
                    path: "b".into(),
                    offset: 2,
                    old: "".into(),
                    new: "!".into(),
                },
            ],
        ))
        .unwrap();
    for op in 2..=35 {
        k.commit_edits(batch(head(&k, MAIN), op, vec![replace(0, "", "x")]))
            .unwrap();
    }
    assert_eq!(
        k.workspace_file_at(MAIN, start.id, "b").unwrap().unwrap(),
        "α!"
    );
    assert_eq!(
        k.workspace_file_at(MAIN, start.id, "a").unwrap().unwrap(),
        "new"
    );
    let page = k.workspace_delta(MAIN, 0, 4096, &EST).unwrap();
    assert_eq!(
        (page.through, page.stop, page.text.lines().count()),
        (32, Some(DeltaStop::PageLimit), 32)
    );
    let tail = k.workspace_delta(MAIN, page.through, 4096, &EST).unwrap();
    assert_eq!(
        (tail.through, tail.stop, tail.text.lines().count()),
        (35, None, 3)
    );
}

#[test]
fn historical_reads_match_independent_full_copies_on_mixed_traces() {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use std::collections::BTreeMap;
    const PATHS: [&str; 4] = ["x", "y", "z", "a"];
    let mut rng = StdRng::seed_from_u64(1927);
    let mut k = kernel();
    let mut files = BTreeMap::<&str, String>::new();
    let mut snapshots = Vec::new();
    for operation in 1..=128 {
        let mut edits = Vec::new();
        for _ in 0..rng.random_range(1..=6) {
            let path = PATHS[rng.random_range(0..PATHS.len())];
            let to = PATHS[rng.random_range(0..PATHS.len())];
            let insert = ["α", "x", "\r\n", "", "🦀"][rng.random_range(0..5)];
            let edit = match files.get(path) {
                None => {
                    files.insert(path, insert.into());
                    FileEdit::Create {
                        path: path.into(),
                        text: insert.into(),
                    }
                }
                Some(_) if rng.random_bool(0.2) => FileEdit::Delete {
                    path: path.into(),
                    old: files.remove(path).unwrap(),
                },
                Some(_) if !files.contains_key(to) && rng.random_bool(0.5) => {
                    let text = files.remove(path).unwrap();
                    files.insert(to, text);
                    FileEdit::Rename {
                        from: path.into(),
                        to: to.into(),
                    }
                }
                Some(text) => {
                    let mut chars: Vec<char> = text.chars().collect();
                    let i = rng.random_range(0..=chars.len());
                    let j = rng.random_range(i..=chars.len());
                    let offset = chars[..i].iter().map(|c| c.len_utf8() as u64).sum();
                    let old = chars.splice(i..j, insert.chars()).collect();
                    files.insert(path, chars.into_iter().collect());
                    FileEdit::Replace {
                        path: path.into(),
                        offset,
                        old,
                        new: insert.into(),
                    }
                }
            };
            edits.push(edit);
        }
        let id = k
            .commit_edits(batch(head(&k, MAIN), operation, edits))
            .unwrap()
            .id;
        snapshots.push((id, files.clone()));
    }
    let saved = restore(&k);
    for (id, files) in snapshots {
        for path in PATHS {
            assert_eq!(
                saved.workspace_file_at(MAIN, id, path).unwrap(),
                files.get(path).cloned(),
                "commit {id}, path {path}"
            );
        }
    }
}

#[test]
fn literal_anchor_check_is_read_only_overlap_aware_and_head_bound() {
    let mut k = kernel();
    let base = head(&k, MAIN);
    let first = k
        .commit_edits(batch(base, 1, vec![create("ααα\r\nx aaa")]))
        .unwrap();
    k.enable_event_log();
    let state = k.to_snapshot(false);
    assert_eq!(k.check_anchor(base, "a", "x"), Err(KernelError::StaleHead));
    for anchor in ["αα", "aa", "α", "a"] {
        assert_eq!(
            k.check_anchor(first, "a", anchor).unwrap(),
            AnchorMatch::Ambiguous
        );
    }
    assert!(k.check_anchor(first, "a", "").is_err());
    assert!(k.check_anchor(first, "", "x").is_err());
    assert_eq!(
        k.check_anchor(first, "b", "x").unwrap(),
        AnchorMatch::MissingFile
    );
    assert_eq!(
        k.check_anchor(first, "a", "α\n").unwrap(),
        AnchorMatch::Missing
    );
    let AnchorMatch::Unique { offset } = k.check_anchor(first, "a", "\r\nx").unwrap() else {
        panic!()
    };
    assert_eq!(offset, 6);
    assert_eq!(k.to_snapshot(false), state);
    assert!(k.drain_event_log().is_empty());
    let child = k.fork_branch(MAIN, None).unwrap();
    let receipt = batch(first, 2, vec![replace(offset, "\r\nx", "!")]);
    k.commit_edits(receipt).unwrap();
    assert_eq!(k.check_anchor(first, "a", "x"), Err(KernelError::StaleHead));
    assert_eq!(
        k.check_anchor(head(&k, MAIN), "a", "x").unwrap(),
        AnchorMatch::Missing
    );
    assert_eq!(
        k.check_anchor(head(&k, child), "a", "x").unwrap(),
        AnchorMatch::Unique { offset: 8 }
    );
}
