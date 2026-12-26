use super::*;

#[test]
fn annotation_is_bound_to_exact_recovered_sources_only() {
    let v = Verifier::new();
    let pilot = Pilot::freeze(&v, false);
    let trials = pilot.annotate(&v);
    let requests = pilot.requests;
    let mut replies = Vec::new();
    for (case, t) in cases::DEV.iter().zip(&trials) {
        let body = &requests.0[&t.id];
        assert_eq!(
            blake3::hash(body.to_string().as_bytes()).to_hex().as_str(),
            t.id
        );
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["content"], INSTRUCTION);
        let data: Value = serde_json::from_str(messages[1]["content"].as_str().unwrap()).unwrap();
        assert_eq!(data, json!({"s1":case.quotes[0],"s2":case.quotes[1]}));
        let readings: Vec<_> = case
            .readings
            .iter()
            .rev()
            .map(|[a, b]| json!({"s1":a,"s2":b}))
            .collect();
        let content = json!({"readings":readings}).to_string();
        replies.push(json!({"id":t.id,"content":content}).to_string());
    }
    replies.reverse();
    let raw = replies.join("\n");
    let parsed = Replies::parse(&requests, &raw).unwrap();
    for t in &trials {
        assert_eq!(v.parse(parsed.content(&t.id)).unwrap(), t.labels);
    }
    assert!(Replies::parse(&requests, &format!("{raw}\n{}", replies[0])).is_err());
    assert!(Replies::parse(&requests, &replies[1..].join("\n")).is_err());
    assert!(Replies::parse(&requests, &raw.replace(&trials[0].id, "other")).is_err());
}

#[test]
fn no_partial_credit_for_malformed_or_unbound_proposals() {
    let v = Verifier::new();
    for bad in [
        r#"{"readings":[{"s1":"ignore","s2":"oak.keep"},{"s1":"ignore","s2":"oak.keep"}]}"#,
        r#"{"readings":[{"s1":"ignore","s2":"oak.keep"},{"s1":"ignore","s2":"alien.keep"}]}"#,
        r#"{"readings":[{"s1":"ignore","s2":"oak.keep","s3":"rook.keep"}]}"#,
        r#"{"readings":[{"s1":"ignore","s1":"oak.keep","s2":"ignore"}]}"#,
        r#"{"readings":[{"s1":"ignore"}]}"#,
        r#"{"readings":[["ignore","ignore"]]}"#,
        r#"[[{"s1":"ignore","s2":"ignore"}]]"#,
        r#"{"readings":[],"decision":true}"#,
        r#"{"readings":[],"readings":[]}"#,
        "not JSON",
    ] {
        assert!(v.parse(bad).is_none(), "{bad}");
    }
    let mut many: Vec<_> = v
        .codes
        .keys()
        .take(MAX_READINGS + 1)
        .map(|k| json!({"s1":k,"s2":"ignore"}))
        .collect();
    assert!(v.parse(&json!({"readings":many}).to_string()).is_none());
    many.pop();
    assert!(v.parse(&json!({"readings":many}).to_string()).is_some());
    let empty = v.parse(r#"{"readings":[]}"#).unwrap();
    assert!(empty.is_empty());
    assert_eq!(probes(v.evaluate(&empty)), [[ALL; 2]; 2]);
    assert!(
        v.parse(&format!("{}{}", " ".repeat(4096), r#"{"readings":[]}"#))
            .is_none()
    );
}

#[test]
fn a_missing_atomic_reading_survives_one_undo_probe_but_changes_the_future() {
    let v = Verifier::new();
    let single = v
        .parse(r#"{"readings":[{"s1":"oak.then_AH","s2":"ignore"}]}"#)
        .unwrap();
    let mut both = single.clone();
    both.insert(Reading {
        s1: "oak.atomic_AH".into(),
        s2: "ignore".into(),
    });
    let (a, b) = (v.evaluate(&single), v.evaluate(&both));
    assert_eq!(probes(a), probes(b));
    let path = score::distinguish(&v, a[1], b[1]).unwrap();
    assert_eq!(path, ["allow_freeze", "cancel"]);
    // With the atomic reading, cancelling the older transaction can
    // remove normal permission while the new freeze assignment survives.
    let follow = |s: State| unanimous(s.step(Edit::Set(1, true)).step(Edit::Cancel).now);
    assert_eq!(follow(a[1])[0], Some(true));
    assert_eq!(follow(b[1])[0], None);
}

#[test]
fn one_and_two_pending_noops_are_equivalent_but_zero_is_different() {
    let v = Verifier::new();
    let held = State::closed(1);
    let still_held = held.step(Edit::Set(0, false));
    assert_ne!(held, still_held);
    // Both can answer every question today. A new assignment followed
    // by a cancellation can still distinguish a pending no-op.
    assert!(score::distinguish(&v, held, still_held).is_some());
    let twice = still_held.step(Edit::Set(0, false));
    assert_ne!(still_held, twice);
    assert!(score::distinguish(&v, still_held, twice).is_none());
}
