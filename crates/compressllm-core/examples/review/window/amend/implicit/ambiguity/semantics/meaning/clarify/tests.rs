use super::*;

fn reading(a: &str, b: &str) -> Reading {
    Reading {
        s1: a.into(),
        s2: b.into(),
    }
}

#[test]
fn contrast_is_symmetric_and_finds_a_delayed_difference() {
    let v = Verifier::new();
    let a = r#"{"readings":[{"s1":"oak.then_AH","s2":"ignore"}]}"#;
    let b =
        r#"{"readings":[{"s1":"oak.then_AH","s2":"ignore"},{"s1":"oak.atomic_AH","s2":"ignore"}]}"#;
    let detail = diagnostic(&v, a, b);
    assert_eq!(diagnostic(&v, b, a), detail);
    assert_eq!(detail["focus"], "s1");
    assert_eq!(detail["question"], "normal");
    assert_eq!(detail["project"], "oak");
    assert_eq!(detail["continuation"], json!(["allow_freeze", "cancel"]));
    assert_eq!(detail["outcomes"], json!(["yes", "undetermined"]));
    assert_eq!(diagnostic(&v, a, a)["status"], "equivalent_within_bounds");
    let other = r#"{"readings":[{"s1":"oak.then_AH","s2":"oak.cancel"}]}"#;
    let disjoint = diagnostic(&v, a, other);
    assert_eq!(disjoint["focus"], "s2");
    assert_eq!(disjoint["comparison"], "two_singletons");
    assert!(disjoint["anchor"].is_object());
    for raw in ["", r#"{"readings":[]}"#, r#"{"readings":false}"#] {
        assert_eq!(diagnostic(&v, raw, b)["status"], "unavailable");
    }
}

#[test]
fn matching_source_labels_still_require_a_link_check() {
    let v = Verifier::new();
    let a = r#"{"readings":[{"s1":"rook.reverse","s2":"rook.reverse"},{"s1":"oak.reverse","s2":"oak.reverse"}]}"#;
    let b = r#"{"readings":[{"s1":"rook.reverse","s2":"rook.reverse"},{"s1":"oak.reverse","s2":"oak.reverse"},{"s1":"oak.reverse","s2":"rook.reverse"}]}"#;
    let report = diagnostic(&v, a, b);
    assert_eq!(report["focus"], "link");
    assert_eq!(report["continuation"], json!([]));
}

#[test]
fn inconsistent_source_and_joint_answers_withhold_decisions() {
    let v = Verifier::new();
    let left = reading("rook.reverse", "rook.cancel");
    let right = reading("rook.reverse", "oak.cancel");
    let mut b = Bounds::between(
        &Readings::new(),
        &Readings::from([left.clone(), right.clone()]),
    );
    b.resolve(Query::First(left.s1.clone()), true);
    assert!(b.certain.is_empty());
    b.resolve(Query::Second(left.s2.clone()), false);
    assert_eq!(b.certain, Readings::from([right.clone()]));
    assert_eq!(b.possible, b.certain);
    // A disjoint reply that rules out every remaining candidate.
    let mut b = Bounds::between(&Readings::new(), &Readings::from([left]));
    b.resolve(Query::Joint(b.possible.first().unwrap().clone()), false);
    assert_eq!(probes(v.evaluate(&b.possible)), [[ALL; 2]; 2]);
}

#[test]
fn closure_includes_combinations_that_single_changes_miss() {
    let seed = Readings::from([reading("oak.atomic_HA", "rook.then_AH")]);
    let changed = reading("rook.then_HA", "oak.atomic_AH");
    let near = expand(&seed, Expansion::Nearby);
    assert!(!near.possible.contains(&changed));
    let all = expand(&seed, Expansion::Closure);
    assert!(all.possible.contains(&changed));
    assert_eq!(all.possible.len(), 16);
    assert_eq!(
        expand(&all.possible, Expansion::Nearby).possible,
        all.possible
    );
    assert!(plan::Plan::build(&Verifier::new(), &all).is_none());
}

fn resolve(v: &Verifier, start: &Bounds, gold: &Readings, policy: Policy) -> usize {
    let mut b = start.clone();
    let mut plan = if policy == Policy::Guarded {
        plan::Plan::build(v, start)
    } else {
        None
    };
    let mut n = 0;
    while let Some(check) = match &plan {
        Some(tree) => tree.next(v),
        None => b.next(v, policy),
    } {
        let witness = check.witness.unwrap();
        assert_ne!(witness.before, witness.after);
        let yes = check.query.holds(gold);
        b.resolve(check.query, yes);
        if let Some(tree) = &mut plan {
            tree.answer(yes);
        }
        assert!(b.certain.is_subset(gold) && gold.is_subset(&b.possible));
        n += 1;
        assert!(n <= 3 * start.possible.len());
    }
    assert!(difference(v, v.evaluate(&b.possible), v.evaluate(gold), Policy::Future).is_none());
    n
}

#[test]
fn plans_recover_every_nonempty_subset_and_honor_each_budget() {
    let v = Verifier::new();
    let pool = [
        reading("oak.atomic_AH", "ignore"),
        reading("oak.then_AH", "ignore"),
        reading("rook.atomic_AH", "ignore"),
        reading("rook.then_AH", "ignore"),
        reading("oak.then_AH", "oak.keep"),
        reading("rook.atomic_AH", "oak.keep"),
    ];
    let possible = pool.iter().cloned().collect();
    let disjoint = Bounds::between(&possible, &Readings::new());
    let fixed = Bounds::between(&possible, &Readings::from([pool[0].clone()]));
    let projected = from_sources(possible);
    for start in [disjoint, fixed, projected] {
        assert!(plan::Plan::build(&v, &start).is_some());
        for mask in 1usize..1 << pool.len() {
            let labels = pool
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, r)| r.clone())
                .collect();
            if !start.certain.is_subset(&labels)
                || !start.confirmed.iter().all(|q| q.holds(&labels))
            {
                continue;
            }
            let baseline = resolve(&v, &start, &labels, Policy::Future);
            resolve(&v, &start, &labels, Policy::Sources);
            assert!(resolve(&v, &start, &labels, Policy::Guarded) <= baseline);
        }
    }
}

#[test]
fn perfect_source_labels_still_need_project_links_after_a_shared_omission() {
    let v = Verifier::new();
    let gold = Readings::from([
        reading("rook.allow_normal", "rook.cancel"),
        reading("oak.allow_normal", "oak.cancel"),
    ]);
    let hidden = Readings::from([
        reading("ignore", "rook.cancel"),
        reading("ignore", "oak.cancel"),
    ]);
    assert!(
        Bounds::between(&hidden, &hidden)
            .next(&v, Policy::Future)
            .is_none()
    );
    assert!(difference(&v, v.evaluate(&hidden), v.evaluate(&gold), Policy::Future).is_none());
    let labels = [
        BTreeSet::from(["oak.allow_normal".into(), "rook.allow_normal".into()]),
        BTreeSet::new(),
    ];
    let projected = from_sources(reconsider(&hidden, &labels));
    assert_eq!(projected.possible.len(), 4);
    assert!(projected.certain.is_empty());
    assert!(resolve(&v, &projected, &gold, Policy::Guarded) > 0);
}

#[test]
fn ignored_actions_stay_unknown_until_covered() {
    let v = Verifier::new();
    let hidden = Readings::from([reading("ignore", "oak.allow_normal")]);
    let truth = Readings::from([reading("rook.allow_freeze", "oak.allow_normal")]);
    assert!(
        Bounds::between(&hidden, &hidden)
            .next(&v, Policy::Future)
            .is_none()
    );
    let possible = reconsider(
        &hidden,
        &std::array::from_fn(|_| v.codes.keys().cloned().collect()),
    );
    assert!(truth.is_subset(&possible));
    let [rook, oak] = v.evaluate(&possible);
    assert_eq!(unanimous(rook.now), [None; 4]);
    assert_eq!(unanimous(oak.now)[0], Some(true));
}
