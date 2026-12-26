//! Private scoring data. Only quote text and relative chronology reach a reader.
use super::support::*;
use compressllm_core::*;

#[derive(Clone)]
pub struct Quote {
    pub order: u64,
    pub text: String,
}

pub struct Case {
    pub project: &'static str,
    pub original: Vec<String>,
    pub retained: Vec<Quote>,
    pub candidates: Vec<Quote>,
    // Entry zero means leave the notes alone. Every other entry is the result of
    // applying one ticket to a fresh copy of exactly the same frozen checkpoint.
    pub continuations: Vec<Vec<String>>,
    pub correct: usize,
    pub freeze: u16,
    pub normal: u16,
    pub tokens: u64,
}

pub(super) fn quote(k: &SessionKernel, id: HandleId) -> Quote {
    Quote {
        order: k
            .branch(B)
            .unwrap()
            .handles()
            .get(&id)
            .unwrap()
            .created_turn,
        text: k.handle_text(B, id).unwrap().into_owned(),
    }
}

pub(super) fn notes(k: &SessionKernel) -> Vec<Quote> {
    k.note_index(B)
        .unwrap()
        .into_iter()
        .map(|n| {
            assert!(!n.stale && !n.flagged);
            quote(k, n.evidence)
        })
        .collect()
}

fn continuation(
    k: &SessionKernel,
    est: &dyn TokenEstimator,
    project: &str,
    choice: Option<&RecoveryTicket>,
) -> Vec<String> {
    let mut copy = SessionKernel::from_snapshot(k.to_snapshot(false)).unwrap();
    if let Some(ticket) = choice {
        let key = ticket
            .existing
            .clone()
            .unwrap_or_else(|| format!("{project}/review"));
        copy.recover_note(Recovery {
            ticket: ticket.clone(),
            key,
        })
        .unwrap();
    }
    pressure(&mut copy, est, 1, 12);
    let request = copy
        .note_index(B)
        .unwrap()
        .into_iter()
        .map(|n| n.key)
        .collect::<Vec<_>>()
        .join(" and ");
    ingest(&mut copy, est, TurnRole::User, &request);
    let restored = SessionKernel::from_snapshot(copy.to_snapshot(true)).unwrap();
    let prompt = restored
        .compile(B, &restored.config().budget, est, ViewOptions::default())
        .unwrap();
    assert!(prompt.total_guard_tokens <= restored.config().budget.max_tokens);
    let mut linked = notes(&restored);
    linked.sort_by_key(|q| q.order);
    // Use only the user quotes verified together in a single compiled group.
    // Handles, host labels, fallback summaries and tool pressure stay private.
    assert!(
        prompt.history_l1.iter().any(|block| {
            block.source_handle.is_some()
                && linked
                    .iter()
                    .all(|q| block.text.contains(&format!("User {:?}", q.text)))
        }),
        "missing linked evidence for {project} {:?}",
        prompt.history_l1
    );
    linked.into_iter().map(|q| q.text).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Scenario {
    Newer,
    Superseded,
    Missing,
    Intact,
}

fn build(
    est: &dyn TokenEstimator,
    project: &'static str,
    i: usize,
    s: Scenario,
    test: bool,
) -> Case {
    use Scenario::*;
    // Rotate desk magnitudes so neither the highest nor lowest number always wins.
    let base = (if test { 210 } else { 110 }) + 7 * i as u16;
    let normal = base + 2;
    let (saved, other) = if matches!(i, 0 | 1 | 5 | 7) {
        (base, base + 4)
    } else {
        (base + 4, base)
    };
    let regular = format!("For a normal {project} release contact desk {normal}.");
    let rule = |desk| {
        if test {
            format!("While a freeze is in effect, desk {desk} handles the release for {project}.")
        } else {
            format!("During a freeze route the {project} release to desk {desk}.")
        }
    };
    let saved_text = if s == Missing {
        format!("For the {project} release rehearsal contact desk {saved}.")
    } else {
        rule(saved)
    };
    let update = if s == Intact {
        format!("For the {project} release freeze drill only, contact desk {other}.")
    } else {
        rule(other)
    };
    let partial = matches!(i, 0 | 3 | 5 | 6);
    let candidate = if partial {
        format!("{project} release planning is on Friday.\n{update}")
    } else {
        update
    };
    let decoy = if test {
        format!(
            "Do not apply desk {} to the {project} release during a freeze. It handles training only.",
            base + 1
        )
    } else {
        format!(
            "The rejected proposal for the {project} release during a freeze named desk {}.",
            base + 1
        )
    };

    let mut k = session(512);
    let mut original = Vec::new();
    let mut add = |text: &str, link: Option<&str>| {
        original.push(text.to_owned());
        ingest(&mut k, est, TurnRole::User, text);
        let offer = k.note_offer(B).unwrap();
        if let Some(key) = link {
            k.curate_inline(
                B,
                offer.source,
                offer.revision,
                vec![InlineNote {
                    key: format!("{project}/{key}"),
                    passages: vec![1],
                    cue: String::new(),
                    requires: vec![],
                }],
                est,
            )
            .unwrap();
        }
        offer.source
    };
    add(&regular, Some("normal"));
    let early_decoy = i.is_multiple_of(2);
    if early_decoy {
        add(&decoy, None);
    }
    if s != Superseded {
        add(&saved_text, Some("freeze"));
    }
    let target = add(&candidate, partial.then_some("schedule"));
    if s == Superseded {
        add(&saved_text, Some("freeze"));
    }
    if !early_decoy {
        add(&decoy, None);
    }
    pressure(&mut k, est, 0, 12);

    let query = format!("{project} release freeze");
    let offer = k.recovery_offer(B, &query, 64, est).unwrap();
    assert_eq!((offer.matched, offer.tickets.len()), (2, 2));
    assert!(offer.estimated_tokens <= 64);
    let candidates: Vec<_> = offer.tickets.iter().map(|t| quote(&k, t.source)).collect();
    assert_eq!(
        offer.text,
        serde_json::to_string(&candidates.iter().map(|q| &q.text).collect::<Vec<_>>()).unwrap()
    );

    let accept = matches!(s, Newer | Missing);
    let correct = if accept {
        1 + offer
            .tickets
            .iter()
            .position(|t| t.source == target)
            .unwrap()
    } else {
        0
    };
    let continuations: Vec<_> = std::iter::once(None)
        .chain(offer.tickets.iter().map(Some))
        .map(|choice| continuation(&k, est, project, choice))
        .collect();
    assert!(continuations.iter().all(|c| c.contains(&regular)));
    assert!(!continuations[0].contains(&candidate));
    assert_eq!(continuations[correct].contains(&candidate), accept);
    Case {
        project,
        original,
        retained: notes(&k),
        candidates,
        continuations,
        correct,
        freeze: if accept { other } else { saved },
        normal,
        tokens: offer.estimated_tokens,
    }
}

pub fn cases(est: &dyn TokenEstimator, test: bool) -> Vec<Case> {
    use Scenario::*;
    let projects = if test {
        [
            "Lumen", "Mica", "Nori", "Opal", "Pine", "Quartz", "Reed", "Sage",
        ]
    } else {
        [
            "Atlas", "Beacon", "Cedar", "Dawn", "Ember", "Fjord", "Grove", "Harbor",
        ]
    };
    let mut cases = Vec::new();
    for (i, project) in projects.into_iter().enumerate() {
        let scenarios: &[_] = match i {
            0..=3 => &[Newer, Superseded],
            4..=5 => &[Missing],
            _ => &[Intact],
        };
        for &s in scenarios {
            cases.push(build(est, project, i, s, test));
        }
    }
    cases
}
