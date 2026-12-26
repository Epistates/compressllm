//! Compare damaged routing labels with an independent read of the same
//! ordered source IDs. No clean labels or correct answers reach the audit.
use super::*;

#[derive(Default)]
struct Evidence {
    quotes: Cache,
    // Only a complete search over a fully eligible remainder can exclude
    // an unread turn. A hit, even from a truncated search, is still usable.
    exhausted: BTreeSet<String>,
    counts: BTreeMap<String, usize>,
    pairs: BTreeSet<(String, Field)>,
}

impl Evidence {
    // recovery_offer matches ANY query term and reports source counts
    // before truncation. Use |A intersection B| = |A| + |B| - |A union B|.
    // Only count distinct observed occurrences that literally contain both
    // words. Unseen hits elsewhere on the branch can only block this check.
    fn record_search(&mut self, query: String, reply: &RecoveryOffer, task: &str, field: Field) {
        self.counts.insert(query.clone(), reply.matched);
        if query.contains(' ') {
            let a = self.counts[task];
            let b = self.counts[field.word()];
            if a == 0 || b == 0 || reply.matched < a.max(b) {
                return;
            }
            let Some(joint) = a.checked_add(b).and_then(|n| n.checked_sub(reply.matched)) else {
                return;
            };
            let seen = self
                .quotes
                .values()
                .flatten()
                .filter(|q| {
                    let has = |w| q.text.split_whitespace().any(|s| s == w);
                    has(task) && has(field.word())
                })
                .count();
            if seen == joint {
                self.pairs.insert((task.to_owned(), field));
            }
        } else if reply.matched > 0 && reply.matched == reply.tickets.len() {
            self.exhausted.insert(query);
        }
    }

    fn paths(&self, len: usize) -> [Path<'_>; 2] {
        FIELDS.map(|field| {
            walk(len, &self.quotes, field, |i, task| {
                match self.quotes.get(&i) {
                    Some(Some(q)) => parse(&q.text).is_none_or(|(owner, _, _)| owner == task),
                    Some(None) => true, // known hole, never infer what was in it
                    None => {
                        !self.exhausted.contains(task)
                            && !self.exhausted.contains(field.word())
                            && !self
                                .pairs
                                .iter()
                                .any(|(owner, key)| owner == task && *key == field)
                    }
                }
            })
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Strategy {
    Scan,
    Terms,
    Joint,
    Lean,
}

// In this protocol every assignment literally includes its owner and
// field. Check eligibility independently before using the absence of a
// term. This deduction is invalid for free text or implicit amendments.
pub(super) fn lean(
    k: &SessionKernel,
    page: &RecoveryOffer,
    input: &Input,
    ids: &[HandleId],
) -> Trial {
    independent(k, page, input, ids, Strategy::Lean)
}

fn independent(
    k: &SessionKernel,
    page: &RecoveryOffer,
    input: &Input,
    ids: &[HandleId],
    strategy: Strategy,
) -> Trial {
    let mut evidence = Evidence::default();
    let mut reads = 1;
    let mut tokens = page.estimated_tokens;
    let mut eligible = None;
    let positions: BTreeMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    assert_eq!(positions.len(), ids.len());
    let anchor = &page.tickets[0];
    while reads < 6 {
        let paths = evidence.paths(ids.len());
        let needs = FIELDS
            .into_iter()
            .zip(&paths)
            .filter_map(|(field, path)| match path {
                Path::Need(i, task) => Some((*i, field, *task)),
                _ => None,
            });
        let Some((cutoff, field, task)) = needs.max_by_key(|&(i, _, _)| i) else {
            break;
        };
        let audit = strategy != Strategy::Scan && reads > 1 && eligible.is_none();
        let term = if eligible == Some(true) && task.bytes().all(|b| b.is_ascii_alphanumeric()) {
            let mut queries = vec![field.word().to_owned(), task.to_owned()];
            if matches!(strategy, Strategy::Joint | Strategy::Lean) {
                queries.push(format!("{task} {}", field.word()));
            }
            queries
                .into_iter()
                .find(|q| !evidence.counts.contains_key(q))
        } else {
            None
        };
        let task = task.to_owned();
        let (reply, requested) = if let Some(word) = &term {
            let limit = if strategy == Strategy::Lean { 32 } else { 128 };
            (k.recovery_offer(B, word, limit, input.est).unwrap(), None)
        } else {
            // A newly discovered live dependency may refer to a later turn.
            // Check the WHOLE unread manifest, not just the current prefix.
            let requested: BTreeSet<_> = if audit {
                ids.iter()
                    .enumerate()
                    .filter(|(i, _)| !evidence.quotes.contains_key(i))
                    .map(|(_, &id)| id)
                    .collect()
            } else {
                (0..=cutoff)
                    .rev()
                    .filter(|i| !evidence.quotes.contains_key(i))
                    .take(8)
                    .map(|i| ids[i])
                    .collect()
            };
            // When the full remainder cannot fit one page, ask only for
            // its pre-limit count. No full quote in this study fits one token.
            let limit = if audit && requested.len() > 8 && strategy == Strategy::Lean {
                1
            } else {
                128
            };
            let reply = k
                .recovery_after_in(anchor, &requested, limit, input.est)
                .unwrap();
            if audit {
                eligible = Some(reply.matched == requested.len());
            }
            (reply, Some(requested))
        };
        reads += 1;
        tokens += reply.estimated_tokens;
        for ticket in &reply.tickets {
            if let Some(&i) = positions.get(&ticket.source) {
                evidence.quotes.insert(i, Some(quote(k, ticket.source)));
            }
        }
        if let Some(query) = term {
            evidence.record_search(query, &reply, &task, field);
        } else if let Some(requested) = requested
            && reply.matched == reply.tickets.len()
        {
            for id in requested {
                evidence.quotes.entry(positions[&id]).or_insert(None);
            }
        }
    }
    Trial {
        views: pack_paths(
            input,
            ids.len(),
            &evidence.quotes,
            evidence.paths(ids.len()),
            true,
        ),
        reads,
        tokens,
    }
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Local,
    Live,
    Copy,
    Buried,
    Crowded,
    Hidden,
}

struct Case {
    kernel: SessionKernel,
    log: Vec<Source>,
    change: usize,
    gold: [bool; 2],
}

fn history(
    est: &dyn TokenEstimator,
    family: Family,
    target: Field,
    initial: [bool; 2],
    reverse: bool,
) -> Case {
    use Family::*;
    let mut k = session(512);
    for field in FIELDS {
        ingest(
            &mut k,
            est,
            TurnRole::User,
            &format!("Proposal allow {}", field.word()),
        );
    }
    let mut log = vec![];
    let mut original = vec![];
    let mut send = |task, field: Field, value: &str| {
        let text = format!("{task} {} {value}", field.word());
        ingest(&mut k, est, TurnRole::User, &text);
        log.push(Source::from_turn(
            task,
            k.branch(B).unwrap().latest_handle().unwrap(),
            &text,
        ));
        original.push(text);
        log.len() - 1
    };
    let owner = if matches!(family, Live | Copy) {
        "Pine"
    } else {
        TASK
    };
    let value = |v| if v { "allow" } else { "hold" };
    let other = FIELDS[1 - target as usize];
    let mut gold = initial;
    gold[target as usize] ^= reverse;
    send(TASK, other, value(!initial[other as usize]));
    send(owner, target, value(initial[target as usize]));
    if matches!(family, Live) {
        send(TASK, target, "follow Pine");
    }
    let mut correction = value(gold[target as usize]).to_owned();
    if matches!(family, Hidden) {
        correction.push_str(&" ".repeat(1024));
    }
    let change = send(owner, target, &correction);
    if matches!(family, Copy) {
        send(TASK, target, "copy Pine");
        send(owner, target, value(!gold[target as usize]));
    }
    if matches!(family, Buried | Crowded) {
        for i in 0..42 {
            send(TASK, other, value(i % 2 == 0));
            if matches!(family, Crowded) {
                send("Oak", target, value(i % 2 == 1));
            }
        }
    }
    send(TASK, other, value(gold[other as usize]));
    assert_eq!(replay(original.iter().map(String::as_str)), gold.map(Some));
    pressure(&mut k, est, 6, 12);
    Case {
        kernel: SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap(),
        log,
        change,
        gold,
    }
}

const METHODS: [&str; 9] = [
    "clean",
    "wrong_field",
    "wrong_task",
    "no_field",
    "drop_task",
    "scan",
    "terms",
    "joint",
    "lean",
];

fn measure(case: &Case, est: &dyn TokenEstimator) -> [Trial; METHODS.len()] {
    let k = &case.kernel;
    let (page, input) = proposals(k, est);
    let ids: Vec<_> = case.log.iter().map(|s| s.id).collect();
    let indexed = |mutate: fn(&mut Source)| {
        let mut log = case.log.clone();
        mutate(&mut log[case.change]);
        let (cache, reads, tokens) = demand(k, &page, &log, est);
        Trial {
            views: pack(&input, &log, &cache, true),
            reads,
            tokens,
        }
    };
    [
        indexed(|_| {}),
        indexed(|s| s.field = s.field.map(|f| FIELDS[1 - f as usize])),
        indexed(|s| s.task = "Oak"),
        indexed(|s| s.field = None),
        indexed(|s| s.task = ""),
        independent(k, &page, &input, &ids, Strategy::Scan),
        independent(k, &page, &input, &ids, Strategy::Terms),
        independent(k, &page, &input, &ids, Strategy::Joint),
        lean(k, &page, &input, &ids),
    ]
}

pub(crate) fn run() {
    use Family::*;
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut total = [Results::default(); METHODS.len()];
    for family in [Local, Live, Copy, Buried, Crowded, Hidden] {
        let mut stats = [Results::default(); METHODS.len()];
        for target in FIELDS {
            for normal in [false, true] {
                for freeze in [false, true] {
                    for reverse in [false, true] {
                        let case = history(&est, family, target, [normal, freeze], reverse);
                        for (i, trial) in measure(&case, &est).into_iter().enumerate() {
                            total[i].record(&trial, case.gold, read);
                            stats[i].record(&trial, case.gold, read);
                        }
                    }
                }
            }
        }
        report(&format!("{family:?}"), METHODS, &stats);
    }
    report("all", METHODS, &total);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_independent_read_repairs_false_approvals_and_preserves_controls() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        for family in [
            Family::Local,
            Family::Copy,
            Family::Live,
            Family::Buried,
            Family::Crowded,
            Family::Hidden,
        ] {
            for reverse in [false, true] {
                let case = history(&est, family, Field::Freeze, [true, true], reverse);
                let trials = measure(&case, &est);
                let trial = |method| &trials[METHODS.iter().position(|&m| m == method).unwrap()];
                for method in ["wrong_field", "wrong_task", "drop_task"] {
                    assert_eq!(read(&trial(method).views[0]), [Some(true), Some(true)]);
                }
                let expected = [
                    Some(true),
                    (!matches!(family, Family::Hidden)).then_some(!reverse),
                ];
                for method in ["clean", "no_field", "joint", "lean"] {
                    let result = trial(method);
                    assert!(result.reads <= 6 && result.tokens <= 704);
                    for view in &result.views {
                        assert_eq!(read(view), expected, "{family:?} {method}");
                    }
                }
                if matches!(family, Family::Crowded) {
                    assert_eq!(read(&trial("terms").views[0]), [Some(true), None]);
                }
            }
        }
    }

    #[test]
    fn a_missing_source_or_unseen_joint_hit_prevents_a_negative_inference() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        for hidden in [false, true] {
            let mut k = session(512);
            for field in FIELDS {
                ingest(
                    &mut k,
                    &est,
                    TurnRole::User,
                    &format!("Proposal allow {}", field.word()),
                );
            }
            let mut ids = vec![];
            let mut send = |text: &str| {
                ingest(&mut k, &est, TurnRole::User, text);
                ids.push(k.branch(B).unwrap().latest_handle().unwrap());
            };
            send("Rook freeze allow");
            for _ in 0..20 {
                send("Rook normal allow");
            }
            if hidden {
                // No lexical search can return the superseding source.
                send(&format!("Rook freeze hold{}", " ".repeat(1024)));
            } else {
                // More joint occurrences than all the partial pages can show.
                for _ in 0..20 {
                    send("Rook freeze hold");
                }
            }
            for _ in 0..42 {
                send("Oak freeze hold");
                send("Rook normal allow");
            }
            pressure(&mut k, &est, 7, 12);
            let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
            let (page, input) = proposals(&k, &est);
            for mode in [Strategy::Joint, Strategy::Lean] {
                let trial = independent(&k, &page, &input, &ids, mode);
                assert_eq!(read(&trial.views[0]), [Some(true), None]);
            }
        }
    }
}
