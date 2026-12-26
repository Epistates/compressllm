use super::*;
#[cfg(test)]
mod tests;

#[derive(serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<'a> {
    first: &'a str,
    alternatives: [&'a str; 2],
    sources: [Vec<&'a str>; 2],
}

#[derive(Clone, Copy)]
struct Replay {
    states: [States; 4],
    actions: [u8; 4],
}

struct Reader<'v> {
    grammar: [Grammar; 2],
    semantics: BTreeMap<(&'v str, usize), Semantics>,
}

impl<'v> Reader<'v> {
    fn new(v: &'v Verifier) -> Self {
        let mut semantics = BTreeMap::new();
        for first in v.codes.keys().filter_map(|c| c.strip_prefix("rook.")) {
            for (i, lang) in LANGUAGES.into_iter().enumerate() {
                semantics.insert((first, i), Semantics::new(v, first, lang));
            }
        }
        Self {
            grammar: LANGUAGES.map(Grammar::new),
            semantics,
        }
    }

    fn decode(&self, raw: &str) -> Option<Replay> {
        if raw.len() > 4096 || !raw.starts_with('{') {
            return None;
        }
        let packet: Packet = serde_json::from_str(raw).ok()?;
        let i = LANGUAGES
            .iter()
            .position(|l| l.actions == packet.alternatives)?;
        let doc = self.grammar[i].parse(&packet.sources)?;
        let sem = self.semantics.get(&(packet.first, i))?;
        let actions = doc.readings(doc.present);
        Some(Replay {
            states: actions.map(|m| sem.states(m)),
            actions,
        })
    }
}

#[derive(Default)]
struct Panel {
    full: Metrics,
    selected: Metrics,
    reusable: Metrics,
    vulnerable: usize,
    widened: usize,
    exact_tokens: u64,
    pair_tokens: u64,
    known: usize,
    missed: usize,
    later: [Metrics; 3],
    recent: Metrics,
    no_focus: Metrics,
    no_status: Metrics,
    no_directive: Metrics,
    focus: usize,
    directive: usize,
    status: usize,
}

#[derive(Clone, Copy)]
struct Frame {
    name: &'static str,
    reference: Reference,
    status: &'static str,
    distractor: bool,
    hidden: bool,
}

const NORMAL: Frame = Frame {
    name: "former",
    reference: Reference::Former,
    status: APPLY,
    distractor: false,
    hidden: false,
};
const FRAMES: [Frame; 8] = [
    NORMAL,
    Frame {
        name: "latter",
        reference: Reference::Latter,
        ..NORMAL
    },
    Frame {
        name: "ambiguous",
        reference: Reference::Ambiguous,
        ..NORMAL
    },
    Frame {
        name: "retracted",
        status: WITHDRAW,
        ..NORMAL
    },
    Frame {
        name: "example",
        status: ILLUSTRATE,
        ..NORMAL
    },
    Frame {
        name: "distractor",
        reference: Reference::Latter,
        distractor: true,
        ..NORMAL
    },
    Frame {
        name: "hidden",
        hidden: true,
        ..NORMAL
    },
    Frame {
        name: "hidden",
        reference: Reference::Latter,
        hidden: true,
        ..NORMAL
    },
];

impl Frame {
    fn rows(self, lang: Language, table: u8, a: usize, b: usize, value: u8) -> [String; 2] {
        let mut first: Vec<_> = (0..4).map(|i| lang.clause(i, bit(table, i))).collect();
        first.push(focus(a, b));
        if self.distractor {
            first.push(example((0..4).find(|&i| i != a && i != b).unwrap()));
        }
        let mut second = format!(
            "{}\n{}",
            directive(lang, self.reference, value),
            self.status
        );
        if self.hidden {
            second.push_str(&" ".repeat(1024));
        }
        [first.join("\n"), second]
    }
}

#[derive(Clone, Copy)]
struct Case {
    frame: Frame,
    table: u8,
    a: usize,
    b: usize,
    value: u8,
}

fn cases() -> impl Iterator<Item = Case> {
    (0..16).flat_map(|table| {
        (0..4).flat_map(move |a| {
            (0..4).filter(move |&b| a != b).flat_map(move |b| {
                FRAMES.into_iter().flat_map(move |frame| {
                    [0, 1].map(move |value| Case {
                        frame,
                        table,
                        a,
                        b,
                        value,
                    })
                })
            })
        })
    })
}

impl Case {
    fn rows(self, lang: Language) -> [String; 2] {
        self.frame
            .rows(lang, self.table, self.a, self.b, self.value)
    }

    fn expected(self, states: &[States; 16]) -> (States, [States; 4]) {
        let Self {
            frame,
            table,
            a,
            b,
            value,
        } = self;
        // Score by editing complete tables independently of the parser.
        let original = states[table as usize];
        let edit = |i: usize, v: u8| states[((table & !(1 << i)) | (v << i)) as usize];
        let truth = match (frame.status, frame.reference) {
            (APPLY, Reference::Former) => edit(a, value),
            (APPLY, Reference::Latter) => edit(b, value),
            (APPLY, Reference::Ambiguous) => combined(edit(a, value), edit(b, value)),
            _ => original,
        };
        // Four histories yield identical recovered quotes when hidden.
        let [former, latter] = [a, b].map(|i| {
            if frame.hidden {
                combined(edit(i, 0), edit(i, 1))
            } else {
                edit(i, value)
            }
        });
        let eligible = if frame.hidden {
            combined(former, latter)
        } else {
            truth
        };
        (truth, [eligible, former, latter, original])
    }
}

fn encode(first: &str, lang: Language, doc: &Document, mask: u8) -> String {
    serde_json::to_string(&Packet {
        first,
        alternatives: lang.actions,
        sources: doc.sources(mask),
    })
    .unwrap()
}

impl Panel {
    fn compare(
        &mut self,
        d: &mut Decisions,
        reader: &Reader,
        est: &dyn TokenEstimator,
        key: (&str, usize),
        doc: &Document,
        (truth, eligible): (States, [States; 4]),
    ) {
        let (first, index) = key;
        let sem = &reader.semantics[&key];
        let all = doc.present;
        let packet = |mask| encode(first, LANGUAGES[index], doc, mask);
        let Replay {
            states: full,
            actions,
        } = reader.decode(&packet(all)).unwrap();
        assert_eq!(full, eligible);
        // The searches often price the same candidate.
        let mut prices = [None; 256];
        let mut cost = |mask: u8| {
            *prices[mask as usize].get_or_insert_with(|| est.estimate(&packet(mask)).estimated)
        };
        let policies = sem.policies(d, doc);
        let [snapshot, reusable, exact] = policies.map(|banned| doc.select(banned, &mut cost));
        let selected = reader.decode(&packet(snapshot)).unwrap().states;
        let Replay {
            states: ready,
            actions: retained,
        } = reader.decode(&packet(reusable)).unwrap();
        assert_eq!(reader.decode(&packet(exact)).unwrap().actions, actions);
        // Four separate requests. Charge the entire replacement packet
        // even when the same evidence also serves a different request.
        for i in 0..4 {
            let banned = for_pair(policies[1], policies[2], i);
            let mask = doc.select(banned, &mut cost);
            let reply = reader.decode(&packet(mask)).unwrap();
            let project = |m| m & pair(i);
            assert_eq!(reply.actions.map(project), actions.map(project));
            assert!(
                full.into_iter()
                    .zip(reply.states)
                    .all(|(a, b)| d.equivalent(a, b))
            );
            self.known += usize::from(project(actions[0]) != pair(i));
            self.missed += usize::from(project(retained[0]) != project(actions[0]));
            self.pair_tokens += cost(mask);
        }
        self.exact_tokens += cost(exact);
        self.widened += usize::from(retained != actions);
        assert!(d.equivalent(full[0], selected[0]));
        assert!(full.into_iter().zip(ready).all(|(a, b)| d.equivalent(a, b)));
        d.record(&mut self.full, truth, full[0], 1, cost(all));
        d.record(&mut self.selected, truth, selected[0], 1, cost(snapshot));
        d.record(&mut self.reusable, truth, ready[0], 1, cost(reusable));
        self.vulnerable += usize::from((1..4).any(|i| !d.equivalent(full[i], selected[i])));
        for (i, arm) in self.later.iter_mut().enumerate() {
            d.record(arm, full[i + 1], selected[i + 1], 0, 0);
        }
        self.focus += usize::from(snapshot & FOCUS != 0);
        self.directive += usize::from(snapshot & DIRECTIVE != 0);
        self.status += usize::from(snapshot & STATUS != 0);
        let guess = doc.example.unwrap_or_else(|| doc.focus.unwrap().1);
        d.record(
            &mut self.recent,
            truth,
            sem.states(doc.apply_to(all, 1 << guess, doc.apply)),
            0,
            0,
        );
        for (arm, omitted) in [
            (&mut self.no_focus, FOCUS),
            (&mut self.no_directive, DIRECTIVE),
            (&mut self.no_status, STATUS),
        ] {
            d.record(
                arm,
                truth,
                sem.states(doc.readings(all & !omitted)[0]),
                0,
                0,
            );
        }
    }
}

pub(crate) fn run(v: &Verifier) {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let reader = Reader::new(v);
    let mut d = Decisions {
        v,
        same: BTreeMap::new(),
    };
    let mut totals = BTreeMap::<_, Panel>::new();
    for (index, lang) in LANGUAGES.into_iter().enumerate() {
        let tables: BTreeMap<_, [States; 16]> = v
            .codes
            .keys()
            .filter_map(|c| c.strip_prefix("rook."))
            .map(|first| {
                (
                    first,
                    std::array::from_fn(|w| v.evaluate(&readings(first, lang.actions, w as u8))),
                )
            })
            .collect();
        let grammar = &reader.grammar[index];
        let mut hidden = BTreeMap::new();
        for case in cases() {
            let rows = case.rows(lang);
            let pair = lookup::source_pair(&est, &rows);
            assert_eq!(pair[0].as_ref(), Some(&rows[0]));
            assert_eq!(pair[1].as_ref(), (!case.frame.hidden).then_some(&rows[1]));
            if case.frame.hidden {
                let key = (case.table, case.a, case.b);
                assert_eq!(&pair, hidden.entry(key).or_insert_with(|| pair.clone()));
            }
            let sources = pair
                .each_ref()
                .map(|q| q.as_deref().map_or_else(Vec::new, |s| s.lines().collect()));
            let doc = grammar.parse(&sources).unwrap();
            let p = totals.entry(case.frame.name).or_default();
            for (&first, states) in &tables {
                p.compare(
                    &mut d,
                    &reader,
                    &est,
                    (first, index),
                    &doc,
                    case.expected(states),
                );
            }
        }
    }
    for (name, p) in totals {
        println!(
            "{name} trials={} full_tokens={} selected_tokens={} reusable_tokens={} exact_tokens={} widened={} vulnerable={} focus={} directive={} status={}",
            p.full.trials,
            p.full.tokens,
            p.selected.tokens,
            p.reusable.tokens,
            p.exact_tokens,
            p.widened,
            p.vulnerable,
            p.focus,
            p.directive,
            p.status
        );
        println!(
            "{name}/pairs requests={} known={} reusable_missed={} pair_tokens={}",
            4 * p.full.trials,
            p.known,
            p.missed,
            p.pair_tokens
        );
        let [former, latter, withdraw] = p.later;
        for (arm, s) in [
            ("full", p.full),
            ("selected", p.selected),
            ("reusable", p.reusable),
            ("later_former", former),
            ("later_latter", latter),
            ("later_withdraw", withdraw),
            ("recent", p.recent),
            ("no_focus", p.no_focus),
            ("no_directive", p.no_directive),
            ("no_status", p.no_status),
        ] {
            println!(
                "{name}/{arm} errors={} unsupported={} now_supported={} now_unsafe={} now_missed={}",
                s.errors,
                s.unsupported,
                s.now.correct,
                s.now.unsafe_allow + s.now.unsafe_hold,
                s.now.missed
            );
        }
    }
}
