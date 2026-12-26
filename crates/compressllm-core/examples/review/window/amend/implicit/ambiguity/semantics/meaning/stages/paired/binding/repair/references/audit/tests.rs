use super::*;

// Independent exhaustive check. Decode every distinct packet without
// consulting the selector's readings, dependencies or forbidden bits.
#[test]
#[ignore = "exhaustive cl100k audit of 11.8 million subsets, run in release mode"]
fn every_serialized_subset() {
    let v = Verifier::new();
    let reader = Reader::new(&v);
    let mut d = Decisions {
        v: &v,
        same: BTreeMap::new(),
    };
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut trials = 0;
    let mut subsets = 0;
    for (&(first, index), sem) in &reader.semantics {
        let lang = LANGUAGES[index];
        let mut cache = BTreeMap::new();
        for case in cases() {
            let mut rows = case.rows(lang);
            if case.frame.hidden {
                rows[1].clear();
            }
            let sources = rows.each_ref().map(|q| q.lines().collect());
            let doc = reader.grammar[index].parse(&sources).unwrap();
            let Replay {
                states: full,
                actions,
            } = reader
                .decode(&encode(first, lang, &doc, doc.present))
                .unwrap();
            let mut prices = [0; 256];
            let mut best = [(u64::MAX, u32::MAX, u8::MAX); 7];
            for mask in 0..=doc.present {
                if mask & !doc.present != 0 {
                    continue;
                }
                let text = encode(first, lang, &doc, mask);
                let (tokens, replay) = *cache.entry(text).or_insert_with_key(|text| {
                    (est.estimate(text).estimated, reader.decode(text).unwrap())
                });
                prices[mask as usize] = tokens;
                for i in 0..8 {
                    if mask & (1 << i) != 0 {
                        assert!(prices[(mask ^ (1 << i)) as usize] <= tokens);
                    }
                }
                let states = replay.states;
                if d.equivalent(full[0], states[0]) {
                    let candidate = (tokens, mask.count_ones(), mask);
                    best[0] = candidate.min(best[0]);
                    if (1..4).all(|i| d.equivalent(full[i], states[i])) {
                        best[1] = candidate.min(best[1]);
                        for i in 0..4 {
                            if (0..4).all(|j| (actions[j] ^ replay.actions[j]) & pair(i) == 0) {
                                best[3 + i] = candidate.min(best[3 + i]);
                            }
                        }
                        if actions == replay.actions {
                            best[2] = candidate.min(best[2]);
                        }
                    }
                }
                subsets += 1;
            }
            let policies = sem.policies(&mut d, &doc);
            let queries = (0..4).map(|i| for_pair(policies[1], policies[2], i));
            for (banned, expected) in policies.into_iter().chain(queries).zip(best) {
                assert_eq!(doc.select(banned, |m| prices[m as usize]), expected.2);
            }
            trials += 1;
        }
    }
    assert_eq!(trials, 98_304);
    assert_eq!(subsets, 11_796_480);
}

#[test]
fn incomplete_quotes_cover_exactly_the_compatible_actions() {
    let lang = LANGUAGES[0];
    let grammar = Grammar::new(lang);
    let example = example(1);
    for frame in FRAMES {
        let rows = frame.rows(lang, 6, 0, 2, 1);
        let mut base: Vec<_> = rows[0].lines().take(5).collect();
        base.push(&example);
        let all = grammar
            .parse(&[base, rows[1].trim().lines().collect()])
            .unwrap();
        for mask in 0..=u8::MAX {
            let partial = grammar.parse(&all.sources(mask)).unwrap();
            let mut expected = 0;
            // Fill every blank before executing the edit. A missing
            // antecedent admits any ordered pair of distinct cases.
            for table in 0u8..16 {
                if (table ^ 6) & mask != 0 {
                    continue;
                }
                for target in 0..4 {
                    if mask & FOCUS != 0 {
                        let valid = match (mask & DIRECTIVE != 0, frame.reference) {
                            (true, Reference::Former) => target == 0,
                            (true, Reference::Latter) => target == 2,
                            _ => target == 0 || target == 2,
                        };
                        if !valid {
                            continue;
                        }
                    }
                    for value in [0, 1] {
                        if mask & DIRECTIVE != 0 && value != 1 {
                            continue;
                        }
                        for apply in [true, false] {
                            if mask & STATUS != 0 && apply != (frame.status == APPLY) {
                                continue;
                            }
                            let result = if apply {
                                (table & !(1 << target)) | (value << target)
                            } else {
                                table
                            };
                            for i in 0..4 {
                                expected |= atom(i, bit(result, i));
                            }
                        }
                    }
                }
            }
            assert_eq!(partial.readings(partial.present)[0], expected);
            assert_eq!(all.readings(mask)[0], expected);
        }
    }
}

#[test]
fn reader_checks_order_turn_and_vocabulary_and_rejects_scope_hints() {
    let v = Verifier::new();
    let reader = Reader::new(&v);
    let lang = LANGUAGES[0];
    let base = lang.clause(0, 0);
    let change = directive(lang, Reference::Latter, 1);
    let encode = |sources| {
        serde_json::to_string(&Packet {
            first: "keep",
            alternatives: lang.actions,
            sources,
        })
        .unwrap()
    };
    let good = encode([vec![&base], vec![&change, APPLY]]);
    assert!(reader.decode(&good).is_some());
    for bad in [
        encode([vec![&base, &base], vec![]]),
        encode([vec![], vec![APPLY, &change]]),
        encode([vec![&change], vec![&base]]),
        encode([vec![], vec![APPLY, WITHDRAW]]),
        encode([vec![], vec!["I think so."]]),
        good.replacen('{', r#"{"revised":0,"#, 1),
        good.replace("keep", "irrelevant"),
        good.replace("allow_normal", "atomic_AA"),
    ] {
        assert!(reader.decode(&bad).is_none());
    }
}

#[test]
fn hidden_referents_and_actions_produce_the_same_packet() {
    let v = Verifier::new();
    let reader = Reader::new(&v);
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut d = Decisions {
        v: &v,
        same: BTreeMap::new(),
    };
    let first = "allow_normal";
    let sem = &reader.semantics[&(first, 0)];
    let mut packets = BTreeSet::new();
    let lang = LANGUAGES[0];
    for frame in FRAMES.into_iter().filter(|f| f.hidden) {
        for value in [0, 1] {
            let [Some(base), None] = lookup::source_pair(&est, &frame.rows(lang, 6, 0, 2, value))
            else {
                panic!("second quote must be ineligible")
            };
            let doc = reader.grammar[0]
                .parse(&[base.lines().collect(), vec![]])
                .unwrap();
            let forbidden = sem.policies(&mut d, &doc)[1];
            let wire = |mask| encode(first, lang, &doc, mask);
            let selected = doc.select(forbidden, |m| est.estimate(&wire(m)).estimated);
            let reply = reader.decode(&wire(selected)).unwrap().states;
            assert!(
                reply
                    .into_iter()
                    .zip(reader.decode(&wire(doc.present)).unwrap().states)
                    .all(|(x, y)| d.equivalent(x, y))
            );
            packets.insert((wire(selected), base));
        }
    }
    assert_eq!(packets.len(), 1);
}

#[test]
fn reactivation_can_need_only_the_antecedent() {
    let v = Verifier::new();
    let reader = Reader::new(&v);
    let mut d = Decisions {
        v: &v,
        same: BTreeMap::new(),
    };
    let first = "keep";
    let lang = LANGUAGES[0];
    // Every old rule says hold. Reinstating the exception can allow
    // Rook or Oak depending on which antecedent the user chooses.
    let frame = Frame {
        status: WITHDRAW,
        ..NORMAL
    };
    let rows = frame.rows(lang, 15, 0, 1, 0);
    let doc = reader.grammar[0]
        .parse(&rows.each_ref().map(|s| s.lines().collect()))
        .unwrap();
    let sem = &reader.semantics[&(first, 0)];
    let wire = |mask| encode(first, lang, &doc, mask);
    let [snapshot, reusable, exact] = sem
        .policies(&mut d, &doc)
        .map(|banned| doc.select(banned, |mask| wire(mask).len() as u64));
    assert_eq!(snapshot & (FOCUS | DIRECTIVE), 0);
    // Knowing the target protects the other project. The targeted
    // project is already undecided with the complete directive.
    assert_eq!(reusable & (FOCUS | DIRECTIVE), FOCUS);
    let original = reader.decode(&wire(doc.present)).unwrap();
    let full = original.states;
    assert_eq!(
        reader.decode(&wire(exact)).unwrap().actions,
        original.actions
    );
    assert_ne!(
        reader.decode(&wire(reusable)).unwrap().actions,
        original.actions
    );
    let saved = reader.decode(&wire(snapshot)).unwrap().states;
    assert!(d.equivalent(saved[0], full[0]));
    assert!(!d.equivalent(saved[1], full[1]));
    let ready = reader.decode(&wire(reusable)).unwrap().states;
    assert!(ready.into_iter().zip(full).all(|(a, b)| d.equivalent(a, b)));
}
