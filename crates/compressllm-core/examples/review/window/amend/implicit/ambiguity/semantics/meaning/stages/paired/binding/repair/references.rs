//! Can a reader recover scope without a trusted target index? Every
//! component is verbatim. Missing sentences increase uncertainty.
use super::*;
mod audit;
pub(crate) use audit::run as audit;

const FOCUS: u8 = 1 << 4;
const DIRECTIVE: u8 = 1 << 5;
const STATUS: u8 = 1 << 6;
const PAIRS: [&str; 4] = ["RR", "RO", "OR", "OO"];

#[derive(Clone, Copy)]
enum Fact {
    Base(usize, u8),
    Focus(usize, usize),
    Example(usize),
    Directive(Reference, u8),
    Status(bool),
}

#[derive(Clone, Copy)]
enum Reference {
    Former,
    Latter,
    Ambiguous,
}

const APPLY: &str = "Use that exception.";
const WITHDRAW: &str = "I withdraw that exception.";
const ILLUSTRATE: &str = "That was only an example.";

fn focus(a: usize, b: usize) -> String {
    format!("Consider {} first and {} second.", scope(a), scope(b))
}

fn directive(lang: Language, referent: Reference, value: u8) -> String {
    let noun = match referent {
        Reference::Former => "the former case",
        Reference::Latter => "the latter case",
        Reference::Ambiguous => "that one",
    };
    format!("For {noun}, {}.", lang.phrases[value as usize])
}

fn example(i: usize) -> String {
    format!("The guide mentions {} as an example.", scope(i))
}

// The reader shares the controlled vocabulary, never the generating
// frame, the host's proposed scope, a case ID or the selection mask.
struct Grammar(BTreeMap<String, Fact>);

impl Grammar {
    fn new(lang: Language) -> Self {
        let mut words = BTreeMap::new();
        for i in 0..4 {
            for value in [0, 1] {
                words.insert(lang.clause(i, value), Fact::Base(i, value));
            }
            words.insert(example(i), Fact::Example(i));
            for j in 0..4 {
                if i != j {
                    words.insert(focus(i, j), Fact::Focus(i, j));
                }
            }
        }
        for r in [Reference::Former, Reference::Latter, Reference::Ambiguous] {
            for value in [0, 1] {
                words.insert(directive(lang, r, value), Fact::Directive(r, value));
            }
        }
        for status in [APPLY, WITHDRAW, ILLUSTRATE] {
            words.insert(status.to_owned(), Fact::Status(status == APPLY));
        }
        Self(words)
    }

    fn parse<'a>(&self, sources: &[Vec<&'a str>; 2]) -> Option<Document<'a>> {
        let mut doc = Document::default();
        for (turn, sentences) in sources.iter().enumerate() {
            let mut previous = None;
            for &text in sentences {
                let (role, rank, source) = match *self.0.get(text)? {
                    Fact::Base(i, b) => {
                        doc.original[i] = Some(b);
                        (i, i, 0)
                    }
                    Fact::Focus(a, b) => {
                        doc.focus = Some((a, b));
                        (4, 4, 0)
                    }
                    Fact::Example(i) => {
                        doc.example = Some(i);
                        (7, 5, 0)
                    }
                    Fact::Directive(r, b) => {
                        doc.change = Some((r, b));
                        (5, 0, 1)
                    }
                    Fact::Status(apply) => {
                        doc.apply = Some(apply);
                        (6, 1, 1)
                    }
                };
                if turn != source || previous.is_some_and(|p| p >= rank) {
                    return None;
                }
                previous = Some(rank);
                doc.text[role] = Some(text);
                doc.present |= 1 << role;
            }
        }
        Some(doc)
    }
}

#[derive(Default)]
struct Document<'a> {
    original: [Option<u8>; 4],
    focus: Option<(usize, usize)>,
    change: Option<(Reference, u8)>,
    apply: Option<bool>,
    example: Option<usize>,
    present: u8,
    text: [Option<&'a str>; 8],
}

// Two bits per project pair, one for each possible action. The earlier
// action remains possible unless a live change must replace that pair.
fn atom(i: usize, b: u8) -> u8 {
    1 << (2 * i + b as usize)
}
fn pair(i: usize) -> u8 {
    3 << (2 * i)
}

// A known project pair may be queried directly. Keep the actions
// for that pair across every follow-up as well as the global decisions.
fn for_pair(reusable: [u8; 4], exact: [u8; 4], i: usize) -> [u8; 4] {
    std::array::from_fn(|j| reusable[j] | (exact[j] & pair(i)))
}

impl Document<'_> {
    fn targets(&self, shown: u8, reference: Option<Reference>) -> u8 {
        let Some((a, b)) = self.focus.filter(|_| shown & FOCUS != 0) else {
            return 15;
        };
        match reference {
            Some(Reference::Former) => 1 << a,
            Some(Reference::Latter) => 1 << b,
            _ => (1 << a) | (1 << b),
        }
    }

    // The three possible later instructions change the interpretation
    // of this pair, before any future edits to the resulting state.
    fn readings(&self, shown: u8) -> [u8; 4] {
        let reference = self
            .change
            .filter(|_| shown & DIRECTIVE != 0)
            .map(|(r, _)| r);
        let active = self.apply.filter(|_| shown & STATUS != 0);
        [
            self.apply_to(shown, self.targets(shown, reference), active),
            self.apply_to(
                shown,
                self.targets(shown, Some(Reference::Former)),
                Some(true),
            ),
            self.apply_to(
                shown,
                self.targets(shown, Some(Reference::Latter)),
                Some(true),
            ),
            self.apply_to(shown, 0, Some(false)),
        ]
    }

    fn apply_to(&self, shown: u8, targets: u8, active: Option<bool>) -> u8 {
        let change = self.change.filter(|_| shown & DIRECTIVE != 0);
        let mut readings = 0;
        for (i, original) in self.original.into_iter().enumerate() {
            if active != Some(true) || targets != 1 << i {
                readings |= original
                    .filter(|_| shown & (1 << i) != 0)
                    .map_or(pair(i), |b| atom(i, b));
            }
            if active != Some(false) && targets & (1 << i) != 0 {
                readings |= change.map_or(pair(i), |(_, b)| atom(i, b));
            }
        }
        readings
    }

    fn sources(&self, shown: u8) -> [Vec<&str>; 2] {
        let mut result = [Vec::new(), Vec::new()];
        for i in [0, 1, 2, 3, 4, 7, 5, 6] {
            if shown & (1 << i) != 0 {
                result[usize::from(i == 5 || i == 6)].push(self.text[i].unwrap());
            }
        }
        result
    }

    // Enumerate only the three dependency sentences. Given their effect,
    // an original rule is mandatory exactly when hiding it could admit a
    // forbidden action. Base rules affect disjoint pairs, so the union
    // of mandatory rules is sufficient and minimal for that choice.
    // Compare complete packets. This pruning assumes adding a sentence
    // cannot lower cost, checked exhaustively for this grammar and codec.
    fn select(&self, forbidden: [u8; 4], mut cost: impl FnMut(u8) -> u64) -> u8 {
        let conflicts = |mask| {
            self.readings(mask)
                .into_iter()
                .zip(forbidden)
                .fold(0, |bits, (possible, banned)| bits | (possible & banned))
        };
        (0u8..8)
            .filter_map(|subset| {
                let control = subset << 4;
                if control & !self.present != 0 {
                    return None;
                }
                let missing = conflicts(control);
                let mut shown = control;
                for i in 0..4 {
                    if missing & pair(i) != 0 {
                        shown |= 1 << i;
                    }
                }
                (shown & !self.present == 0 && conflicts(shown) == 0).then_some(shown)
            })
            .min_by_key(|&m| (cost(m), m.count_ones(), m))
            .expect("complete evidence fits")
    }
}

// Collapse individual actions only after applying both source codes.
// A partial view can only add readings. Any decision lost by a union
// must be withdrawn by at least one of its individual additions.
struct Semantics([States; 8]);

impl Semantics {
    fn new(v: &Verifier, first: &str, lang: Language) -> Self {
        Self(std::array::from_fn(|i| {
            let r = labels(first, lang.actions[i % 2], &[PAIRS[i / 2]]);
            v.evaluate(&r)
        }))
    }

    fn states(&self, mask: u8) -> States {
        (0..8)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| self.0[i])
            .reduce(combined)
            .unwrap()
    }

    // The snapshot constrains only the original reading. The reusable
    // packet must also survive each later instruction independently.
    // The last policy forbids every additional action, even when it
    // cannot affect a decision in the verifier's vocabulary.
    fn policies(&self, d: &mut Decisions, doc: &Document) -> [[u8; 4]; 3] {
        let actual = doc.readings(doc.present);
        let reusable = actual.map(|m| self.forbidden(d, m));
        [[reusable[0], 0, 0, 0], reusable, actual.map(|m| !m)]
    }

    fn forbidden(&self, d: &mut Decisions, actual: u8) -> u8 {
        let full = self.states(actual);
        let mut rejected = 0;
        for (i, state) in self.0.iter().enumerate() {
            if actual & (1 << i) == 0 && !d.equivalent(full, combined(full, *state)) {
                rejected |= 1 << i;
            }
        }
        rejected
    }
}
