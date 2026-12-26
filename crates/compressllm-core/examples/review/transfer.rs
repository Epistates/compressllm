//! New synthetic histories for offline retrieval checks only. No public or
//! reserved benchmark examples. The target is recorded separately at ingest.
use super::support::*;
use compressllm_core::*;

const OTHER: [&str; 17] = [
    "Leave a note for the next shift.",
    "Cancel the Tuesday meeting.",
    "File the photos under révisions.",
    "Put the spare badges back.",
    "Ignore my earlier ETA.",
    "Confirm the hotel reservation.",
    "Keep the substitute for the late shift.",
    "I meant 13:00, not 15:00.",
    "The archive still needs an index.",
    "Use the original spreadsheet.",
    "The next run should omit thumbnails.",
    "Order replacement gloves.",
    "The labels for returns are green.",
    "Set the checklist aside for later.",
    "Wait for the inventory count.",
    "Discard those samples.",
    "Call me once the reports are ready.",
];

#[derive(Clone, Copy)]
pub(super) enum Series {
    Batch,
    Mixed,
    Crossed,
}

struct Setup {
    gap: usize,
    tail: usize,
    named: bool,
    keep: bool,
    early_decoy: bool,
}

pub(super) fn seeded(est: &dyn TokenEstimator, key: &str, initial: &str) -> SessionKernel {
    let mut k = session(512);
    ingest(&mut k, est, TurnRole::User, initial);
    let offer = k.note_offer(B).unwrap();
    k.curate_inline(
        B,
        offer.source,
        offer.revision,
        vec![InlineNote {
            key: key.into(),
            passages: vec![1],
            cue: String::new(),
            requires: vec![],
        }],
        est,
    )
    .unwrap();
    k
}

fn build(est: &dyn TokenEstimator, series: Series, s: Setup) -> (SessionKernel, HandleId) {
    let crossed = matches!(series, Series::Crossed);
    let (key, initial, switch, decoy) = if crossed {
        (
            "Delta/backup",
            "Delta backup goes to Oslo.",
            "Move Delta backup to Riga.",
            "We rejected Tokyo for Delta backup.",
        )
    } else {
        (
            "Violet/carton",
            "Use linen for the Violet carton.",
            "Use copper instead for the Violet carton.",
            "We ruled out foil for the Violet carton.",
        )
    };
    let mut k = seeded(est, key, initial);
    let user = |k: &mut SessionKernel, text: &str| {
        ingest(k, est, TurnRole::User, text);
    };
    if s.early_decoy {
        user(&mut k, decoy);
    }
    user(&mut k, switch);

    let mut offset = s.gap + 2 * s.tail;
    let mut unrelated = |k: &mut SessionKernel, n| {
        for _ in 0..n {
            let text = match series {
                Series::Batch => format!("Mark shipment S-{} inspected.", offset * 13 % 97),
                Series::Mixed => OTHER[(offset * 7) % OTHER.len()].to_owned(),
                Series::Crossed if offset.is_multiple_of(3) => {
                    format!("Review ticket {} by noon.", offset + 8)
                }
                Series::Crossed => OTHER[(offset * 5) % OTHER.len()].to_owned(),
            };
            user(k, &text);
            offset += 1;
        }
    };
    unrelated(&mut k, s.gap);
    let subject = match (crossed, s.named) {
        (true, true) => "Riga",
        (true, false) => "that relocation",
        (false, true) => "copper",
        (false, false) => "the substitute",
    };
    let verb = match (crossed, s.keep) {
        (true, true) => "Approve",
        (true, false) => "Reverse",
        (false, true) => "Keep",
        (false, false) => "Discard",
    };
    user(&mut k, &format!("{verb} {subject}."));
    let target = k.note_offer(B).unwrap().source;
    if !s.early_decoy && !crossed {
        user(&mut k, decoy);
    }
    unrelated(&mut k, s.tail);
    if !s.early_decoy && crossed {
        user(&mut k, decoy);
    }
    pressure(&mut k, est, 2, 12);
    (
        SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap(),
        target,
    )
}

pub(super) fn visit(
    est: &dyn TokenEstimator,
    series: Series,
    mut measure: impl FnMut(&SessionKernel, &str, &str, HandleId),
) {
    use Series::*;
    // In the third series the distractor position is independent of whether
    // the follow-up names the destination. It cannot mark the target's location.
    let (project, query, gaps, tails) = match series {
        Batch | Mixed => ("Violet", "Violet carton", &[1, 5, 12, 23][..], [1, 19]),
        Crossed => ("Delta", "Delta backup", &[4, 14][..], [4, 14]),
    };
    for &gap in gaps {
        for tail in tails {
            for named in [false, true] {
                for early_decoy in [false, true] {
                    if !matches!(series, Crossed) && early_decoy != named {
                        continue;
                    }
                    for keep in [false, true] {
                        let (k, target) = build(
                            est,
                            series,
                            Setup {
                                gap,
                                tail,
                                named,
                                keep,
                                early_decoy,
                            },
                        );
                        measure(&k, project, query, target);
                    }
                }
            }
        }
    }
}

// Cross two independent switches. Neither the alias map nor the final request
// identifies the correct destination alone. Score both exact source turns.
pub(super) fn aliases(
    est: &dyn TokenEstimator,
    shared: bool,
    mut measure: impl FnMut(&SessionKernel, [HandleId; 2]),
) {
    for before in [0, 8] {
        for between in [1, 10] {
            for after in [1, 9] {
                for (first, second) in [("Lima", "Tokyo"), ("Tokyo", "Lima")] {
                    for selected in ["Juniper", "Aspen"] {
                        let mut k = seeded(est, "Piper/reports", "Piper reports go to Tokyo.");
                        let user = |k: &mut SessionKernel, text: &str| {
                            ingest(k, est, TurnRole::User, text);
                        };
                        user(&mut k, "Piper reports have a blue header.");
                        user(&mut k, "Move Piper reports to Lima.");
                        let mut offset = before + between + after;
                        let mut distract = |k: &mut SessionKernel, n| {
                            for _ in 0..n {
                                user(k, OTHER[offset % OTHER.len()]);
                                offset += 1;
                            }
                        };
                        distract(&mut k, before);
                        user(
                            &mut k,
                            &format!("Juniper means {first}. Aspen means {second}."),
                        );
                        let mapping = k.note_offer(B).unwrap().source;
                        if shared {
                            user(&mut k, "Repair the projector in the Aspen room.");
                            user(&mut k, "Return the Juniper samples to storage.");
                        }
                        distract(&mut k, between);
                        user(&mut k, &format!("Use {selected} for delivery."));
                        let decision = k.note_offer(B).unwrap().source;
                        distract(&mut k, after);
                        pressure(&mut k, est, 3, 12);
                        let restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
                        measure(&restored, [mapping, decision]);
                    }
                }
            }
        }
    }
}
