//! Undo restores one complete transaction. Test which exact source
//! occurrences must survive when a single message changes several rules.
pub(crate) mod ambiguity;
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Edit {
    Set(usize, bool),
    ReverseBoth,
    Swap,
    Cancel,
    Keep,
    Other,
    Unknown,
}

fn edit(text: &str) -> Edit {
    match text.trim() {
        "Cancel that." => Edit::Cancel,
        "Keep that." => Edit::Keep,
        "Reverse both." => Edit::ReverseBoth,
        "Swap them." => Edit::Swap,
        text if text
            .strip_prefix("Receipt ")
            .is_some_and(|n| n.parse::<u32>().is_ok()) =>
        {
            Edit::Other
        }
        text => match parse(text) {
            Some((TASK, field, Rule::Set(value))) => Edit::Set(field as usize, value),
            Some((_, _, Rule::Set(_))) => Edit::Other,
            _ => Edit::Unknown,
        },
    }
}

// The forward reader knows only the serialized quotes and which questions
// are supported. A later edit can re-establish one rule after a gap.
fn replay_edits(edits: impl IntoIterator<Item = Edit>) -> [Option<bool>; 2] {
    let mut now = [None; 2];
    let mut before = now;
    for op in edits {
        match op {
            Edit::Set(i, v) => {
                before = now;
                now[i] = Some(v);
            }
            Edit::ReverseBoth => {
                before = now;
                now = now.map(|v| v.map(|b| !b));
            }
            Edit::Swap => {
                before = now;
                now.swap(0, 1);
            }
            Edit::Cancel => now = before,
            Edit::Keep => before = now,
            Edit::Other => (),
            Edit::Unknown => {
                now = [None; 2];
                before = now;
            }
        }
    }
    now
}

fn answers(view: &View) -> [Option<bool>; 2] {
    let data: Value = serde_json::from_str(&view.payload).unwrap();
    let rows = expand(data["history"].as_array().unwrap());
    let mut result = replay_edits(rows.iter().filter_map(|r| r["context"].as_str()).map(edit));
    for (i, field) in FIELDS.iter().enumerate() {
        if data["unresolved"] == field.word() {
            result[i] = None;
        }
    }
    result
}

// Backward slice over four registers (current pair and pre-edit pair).
// Follow the writer of the needed register even when the value was unchanged.
// This keeps the exact transaction that an implicit cancellation refers to.
fn slice(ops: &[Edit], mut field: usize) -> Option<Vec<usize>> {
    let mut before = false;
    let mut path = vec![];
    for (i, op) in ops.iter().enumerate().rev() {
        match *op {
            Edit::Unknown => return None,
            Edit::Other => continue,
            Edit::Cancel if !before => before = true,
            Edit::Keep if before => before = false,
            Edit::Cancel | Edit::Keep => continue,
            _ if before => before = false,
            Edit::Set(key, _) if key == field => {
                path.push(i);
                return Some(path);
            }
            Edit::Set(..) => continue,
            Edit::Swap => field = 1 - field,
            Edit::ReverseBoth => (),
        }
        path.push(i);
    }
    None
}

fn encode(input: &Input, mut view: View, compress: bool) -> View {
    view.payload = crate::timeline::literals(&view.payload);
    view.cost = input.est.estimate(&view.payload).estimated;
    if compress && let Some(payload) = crate::timeline::repeated(&view.payload) {
        let cost = input.est.estimate(&payload).estimated;
        if cost < view.cost {
            view.payload = payload;
            view.cost = cost;
        }
    }
    view
}

fn pack_slices(
    input: &Input,
    slots: &[Option<Quote>],
    total: usize,
    compress: bool,
) -> [View; CAPS.len()] {
    let ops: Vec<_> = slots
        .iter()
        .map(|q| q.as_ref().map_or(Edit::Unknown, |q| edit(&q.text)))
        .collect();
    let paths = [0, 1].map(|i| slice(&ops, i));
    let mut options = Vec::new();
    for mask in 0..4usize {
        let selected = |i: usize| mask & (1 << i) != 0;
        if (0..2).any(|i| selected(i) && paths[i].is_none()) {
            continue;
        }
        let indices: BTreeSet<_> = (0..2)
            .filter(|&i| selected(i))
            .flat_map(|i| paths[i].as_ref().unwrap())
            .copied()
            .collect();
        let quotes: Vec<_> = indices
            .into_iter()
            .map(|i| slots[i].clone().unwrap())
            .collect();
        let mut view = input.render(&quotes, total - quotes.len(), false);
        if mask.count_ones() == 1 {
            // A joint edit may show an old value for the unselected rule.
            let mut data: Value = serde_json::from_str(&view.payload).unwrap();
            data["unresolved"] = json!(FIELDS[usize::from(selected(0))].word());
            view.payload = data.to_string();
        }
        options.push((mask.count_ones(), encode(input, view, compress)));
    }
    CAPS.map(|cap| {
        options
            .iter()
            .filter(|(_, v)| v.cost <= cap)
            .max_by_key(|(n, v)| (*n, std::cmp::Reverse(v.cost)))
            .unwrap()
            .1
            .clone()
    })
}

#[derive(Clone)]
struct History {
    slots: Vec<Option<Quote>>,
    reads: usize,
    tokens: u64,
}

#[derive(Default)]
struct Manifest {
    ids: Vec<HandleId>,
    keyed: Vec<bool>,
}

impl Manifest {
    fn push(&mut self, k: &SessionKernel, text: &str) {
        self.ids.push(k.branch(B).unwrap().latest_handle().unwrap());
        // True iff a change to this project must name it. The strict
        // receipt syntax has no effect. Anything ambiguous stays in play.
        self.keyed
            .push(matches!(edit(text), Edit::Set(..) | Edit::Other));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Raw,
    Distinct,
    Guarded,
}

fn collect(reply: &RecoveryOffer, quotes: &mut BTreeMap<HandleId, String>) {
    if !reply.tickets.is_empty() {
        let raw: Vec<String> = serde_json::from_str(&reply.text).unwrap();
        assert_eq!(raw.len(), reply.tickets.len());
        for (ticket, text) in reply.tickets.iter().zip(raw) {
            quotes.insert(ticket.source, text);
        }
    }
}

// A stored blob can be shared across many user turns. Reuse text only
// after verifying eligibility for every requested ID at the same head.
// Neither the original ticket nor the meaning of a quote is reusable.
fn fetch(
    k: &SessionKernel,
    page: &RecoveryOffer,
    manifest: &Manifest,
    est: &dyn TokenEstimator,
    mode: Mode,
) -> History {
    let ids = &manifest.ids;
    let anchor = &page.tickets[0];
    let handles = k.branch(B).unwrap().handles();
    let mut reads = 1;
    let mut tokens = page.estimated_tokens;
    let mut representatives = ids.to_vec();
    let mut skip = BTreeSet::new();
    let mut quotes = BTreeMap::new();
    if mode != Mode::Raw && ids.len() > 8 {
        let mut seen = BTreeMap::new();
        for id in representatives.iter_mut().rev() {
            let entry = handles.get(id).unwrap();
            if let [span] = entry.sources.as_slice() {
                let key = (span.blob_id, span.byte_range.start, span.byte_range.end);
                *id = *seen.entry(key).or_insert(*id);
            }
        }
        // Auditing eligibility costs one of five follow-up pages.
        // Prefer the plain scan if it alone can cover the whole history.
        let grouped = representatives != *ids;
        let capacity = if grouped { 32 } else { 40 };
        let guard = mode == Mode::Guarded && ids.len() > 40 && seen.len() > capacity;
        if ids.len() <= 40 && seen.len() > capacity {
            representatives.copy_from_slice(ids);
        } else if guard || grouped {
            let all: BTreeSet<_> = ids.iter().copied().collect();
            let check = k.recovery_after_in(anchor, &all, 1, est).unwrap();
            reads += 1;
            tokens += check.estimated_tokens;
            if check.matched != ids.len() {
                representatives.copy_from_slice(ids);
            } else if guard {
                // Search across the same immutable branch. Only a complete
                // set of owner mentions can exclude explicit assignments.
                let hits = k.recovery_offer(B, TASK, 128, est).unwrap();
                reads += 1;
                tokens += hits.estimated_tokens;
                if hits.matched > 0 && hits.tickets.len() == hits.matched {
                    collect(&hits, &mut quotes);
                    for (&id, &keyed) in ids.iter().zip(&manifest.keyed) {
                        if keyed && !quotes.contains_key(&id) {
                            skip.insert(id);
                        }
                    }
                }
            }
        }
    }
    let mut seen = BTreeSet::new();
    let requested: Vec<_> = representatives
        .iter()
        .rev()
        .copied()
        .filter(|id| !skip.contains(id) && !quotes.contains_key(id) && seen.insert(*id))
        .take((6 - reads) * 8)
        .collect();
    for chunk in requested.chunks(8) {
        let subset = chunk.iter().copied().collect();
        let reply = k.recovery_after_in(anchor, &subset, 128, est).unwrap();
        reads += 1;
        tokens += reply.estimated_tokens;
        collect(&reply, &mut quotes);
    }
    let slots = ids
        .iter()
        .zip(representatives)
        .filter(|(id, _)| !skip.contains(id))
        .map(|(id, rep)| {
            quotes.get(&rep).map(|text| Quote {
                order: handles.get(id).unwrap().created_turn,
                text: text.clone(),
            })
        })
        .collect();
    History {
        slots,
        reads,
        tokens,
    }
}

fn start(est: &dyn TokenEstimator) -> SessionKernel {
    let mut k = session(512);
    for f in FIELDS {
        ingest(
            &mut k,
            est,
            TurnRole::User,
            &format!("Proposal allow {}", f.word()),
        );
    }
    k
}

fn assignment(i: usize, b: bool) -> String {
    format!(
        "Rook {} {}",
        FIELDS[i].word(),
        if b { "allow" } else { "hold" }
    )
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Simple,
    Buried,
    Joint,
    Partial,
    Swap,
    Repeat,
    Pressure,
    Hidden,
    Unique,
    Receipts,
    Chain,
}

fn history(
    est: &dyn TokenEstimator,
    family: Family,
    target: usize,
    initial: [bool; 2],
    undo: bool,
) -> (SessionKernel, Manifest, [bool; 2]) {
    use Family::*;
    let mut k = start(est);
    let mut manifest = Manifest::default();
    let mut ops = Vec::new();
    let mut send = |text: &str| {
        ingest(&mut k, est, TurnRole::User, text);
        manifest.push(&k, text);
        ops.push(edit(text));
    };
    let other = 1 - target;
    for i in [other, target] {
        send(&assignment(i, initial[i]));
    }
    if matches!(family, Chain) {
        // Ten swaps and ten reversals leave the two values unchanged.
        for _ in 0..10 {
            send("Swap them.");
            send("Reverse both.");
        }
    }
    let mut changed = initial;
    match family {
        Joint | Partial => {
            send("Reverse both.");
            changed = initial.map(|v| !v);
        }
        Swap => {
            send("Swap them.");
            changed.swap(0, 1);
        }
        _ => {
            if matches!(family, Repeat) {
                send(&assignment(other, !initial[other]));
                send("Cancel that.");
            }
            changed[target] = !initial[target];
            send(&assignment(target, changed[target]));
        }
    }
    let mut reply = if undo { "Cancel that." } else { "Keep that." }.to_owned();
    if matches!(family, Hidden) {
        reply.push_str(&" ".repeat(1024));
    }
    send(&reply);
    let mut gold = if undo { initial } else { changed };
    match family {
        Partial | Hidden => {
            gold[other] = !initial[other];
            send(&assignment(other, gold[other]));
        }
        Pressure => {
            for j in 0..26 {
                gold[other] = j % 2 == 0;
                send(&assignment(other, gold[other]));
            }
        }
        Simple | Chain => (),
        Receipts => {
            for j in 0..42 {
                send(&format!("Receipt {j}"));
            }
        }
        _ => {
            for j in 0..42 {
                let owner = if matches!(family, Unique) {
                    format!("Desk{j}")
                } else {
                    "Oak".to_owned()
                };
                send(&format!(
                    "{owner} normal {}",
                    if j % 2 == 0 { "allow" } else { "hold" }
                ));
            }
        }
    }
    assert_eq!(replay_edits(ops), gold.map(Some));
    pressure(&mut k, est, 8, 12);
    (
        SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap(),
        manifest,
        gold,
    )
}

const METHODS: [&str; 6] = [
    "literal", "suffix", "slice", "distinct", "guarded", "blocks",
];

fn measure(
    k: &SessionKernel,
    manifest: &Manifest,
    est: &dyn TokenEstimator,
) -> [Trial; METHODS.len()] {
    let ids = &manifest.ids;
    let (page, input) = proposals(k, est);
    let raw = fetch(k, &page, manifest, est, Mode::Raw);
    let distinct = fetch(k, &page, manifest, est, Mode::Distinct);
    let guarded = fetch(k, &page, manifest, est, Mode::Guarded);
    let sliced = |h: &History, compress| Trial {
        views: pack_slices(&input, &h.slots, ids.len(), compress),
        reads: h.reads,
        tokens: h.tokens,
    };
    let handles = k.branch(B).unwrap().handles();
    let expected: Vec<_> = ids
        .iter()
        .map(|id| Some(handles.get(id).unwrap().created_turn))
        .collect();
    let window = Window {
        context: raw.slots.iter().flatten().cloned().collect(),
        eligible: ids.len(),
        reads: raw.reads,
        host_tokens: raw.tokens,
    };
    [
        faults::lean(k, &page, &input, ids),
        Trial {
            views: scope::suffix(&input, &window, &expected),
            reads: raw.reads,
            tokens: raw.tokens,
        },
        sliced(&raw, false),
        sliced(&distinct, false),
        sliced(&guarded, false),
        sliced(&guarded, true),
    ]
}

pub(crate) fn run() {
    use Family::*;
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut total = [Results::default(); METHODS.len()];
    for family in [
        Simple, Buried, Joint, Partial, Swap, Repeat, Pressure, Hidden, Unique, Receipts, Chain,
    ] {
        let mut stats = [Results::default(); METHODS.len()];
        for target in 0..2 {
            for normal in [false, true] {
                for freeze in [false, true] {
                    for undo in [false, true] {
                        let (k, manifest, gold) =
                            history(&est, family, target, [normal, freeze], undo);
                        for (i, trial) in measure(&k, &manifest, &est).iter().enumerate() {
                            total[i].record(trial, gold, answers);
                            stats[i].record(trial, gold, answers);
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
    fn slices_and_their_union_preserve_every_supported_answer() {
        use Edit::*;
        let alphabet = [
            Set(0, false),
            Set(0, true),
            Set(1, false),
            Set(1, true),
            ReverseBoth,
            Swap,
            Cancel,
            Keep,
            Other,
            Unknown,
        ];
        for mut code in 0..alphabet.len().pow(5) {
            let ops = [(); 5].map(|_| {
                let op = alphabet[code % alphabet.len()];
                code /= alphabet.len();
                op
            });
            let expected = replay_edits(ops);
            let mut selected = [false; 5];
            for (i, answer) in expected.iter().enumerate() {
                let path = slice(&ops, i);
                assert_eq!(path.is_some(), answer.is_some());
                if let Some(indices) = path {
                    let projected = indices.into_iter().rev().map(|j| {
                        selected[j] = true;
                        ops[j]
                    });
                    assert_eq!(replay_edits(projected)[i], *answer);
                }
            }
            let union = replay_edits(
                ops.into_iter()
                    .zip(selected)
                    .filter_map(|(op, keep)| keep.then_some(op)),
            );
            for i in 0..2 {
                if expected[i].is_some() {
                    assert_eq!(union[i], expected[i]);
                }
            }
        }
    }

    #[test]
    fn a_shared_blob_does_not_restore_an_ineligible_occurrence() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let mut k = start(&est);
        let mut manifest = Manifest::default();
        for i in 0..12 {
            let text = "Rook freeze allow";
            ingest(&mut k, &est, TurnRole::User, text);
            manifest.push(&k, text);
            if i == 5 {
                let offer = k.note_offer(B).unwrap();
                k.curate_inline(
                    B,
                    offer.source,
                    offer.revision,
                    vec![InlineNote {
                        key: "Rook/freeze".into(),
                        passages: vec![1],
                        cue: String::new(),
                        requires: vec![],
                    }],
                    &est,
                )
                .unwrap();
            }
        }
        let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
        let (page, _) = proposals(&k, &est);
        let h = fetch(&k, &page, &manifest, &est, Mode::Distinct);
        assert_eq!(h.slots.len(), 12);
        for (i, slot) in h.slots.iter().enumerate() {
            assert_eq!(slot.is_none(), i == 5);
        }
    }

    #[test]
    fn original_and_implicit_updates_survive_restart_and_budgeting() {
        use Family::*;
        let est = TiktokenEstimator::cl100k_base().unwrap();
        for family in [
            Buried, Joint, Swap, Partial, Repeat, Unique, Hidden, Receipts, Chain,
        ] {
            for undo in [false, true] {
                let (k, manifest, gold) = history(&est, family, 1, [true, false], undo);
                let trials = measure(&k, &manifest, &est);
                let best = trials.last().unwrap();
                assert!(best.reads <= 6 && best.tokens <= 704);
                let mut expected = gold.map(Some);
                if matches!(family, Hidden) {
                    expected[1] = None;
                }
                for (view, cap) in best.views.iter().zip(CAPS) {
                    assert!(view.cost <= cap);
                    assert_eq!(answers(view), expected, "{family:?}");
                    let data: Value = serde_json::from_str(&view.payload).unwrap();
                    assert_eq!(
                        view.turns.len() + data["omitted"].as_u64().unwrap_or(0) as usize,
                        manifest.ids.len()
                    );
                }
                if matches!(family, Buried) && undo {
                    assert_eq!(answers(&trials[0].views[0])[1], Some(true));
                }
            }
        }
    }
}
