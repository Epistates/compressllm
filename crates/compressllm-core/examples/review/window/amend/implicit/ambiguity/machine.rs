//! Compile the exact joint reader once. Only a class ID changes per turn.
use super::*;
use std::sync::LazyLock;

pub(super) const VISIBLE: usize = ALPHABET.len();
pub(super) const EXTENDED: usize = VISIBLE + 1;

pub(super) static MACHINE: LazyLock<Machine<VISIBLE>> =
    LazyLock::new(|| compile(ALPHABET.map(Some)));
pub(super) static WITH_HOLES: LazyLock<Machine<EXTENDED>> =
    LazyLock::new(|| compile(std::array::from_fn(|i| ALPHABET.get(i).copied())));

pub(super) struct Machine<const N: usize> {
    pub(super) reachable: usize,
    pub(super) counts: Vec<usize>,
    pub(super) table: Vec<(Answers, [u8; N])>,
}

impl<const N: usize> Machine<N> {
    pub(super) fn read(&self, ops: impl Iterator<Item = Edit>) -> Answers {
        self.evaluate(ops.map(Some))
    }

    pub(super) fn step(&self, id: u8, op: Option<Edit>) -> u8 {
        let column = match op {
            Some(Edit::Other) => return id,
            Some(Edit::Unknown) => return 0,
            _ => column(op),
        };
        self.table[id as usize].1[column]
    }

    fn evaluate(&self, ops: impl Iterator<Item = Option<Edit>>) -> Answers {
        // First-encounter numbering makes GAP class zero at every refinement.
        let id = ops.fold(0u8, |id, op| self.step(id, op));
        self.table[id as usize].0
    }
}

impl Machine<EXTENDED> {
    pub(super) fn through_holes(&self, ops: &[Option<Edit>]) -> Answers {
        self.evaluate(ops.iter().copied())
    }
}

// Other and Unknown are identity and reset, outside the compiled columns.
pub(super) fn column(op: Option<Edit>) -> usize {
    op.map_or(VISIBLE, |op| {
        ALPHABET.iter().position(|&symbol| symbol == op).unwrap()
    })
}

pub(super) const ALPHABET: [Edit; 8] = [
    Edit::Set(0, false),
    Edit::Set(0, true),
    Edit::Set(1, false),
    Edit::Set(1, true),
    Edit::ReverseBoth,
    Edit::Swap,
    Edit::Keep,
    Edit::Cancel,
];

// A missing occurrence can be inert or any single grammar event. Merge
// the registers used by future transitions. A closed alternative has no
// candidate, so its unchanged pair must survive an immediate cancellation.
// A subsequent edit overwrites this fallback and reads only now/skip_last.
fn hole(state: State) -> State {
    ALPHABET
        .into_iter()
        .map(|op| state.step(op))
        .fold(state, State::join)
}

// Count distinct behaviors, not bit patterns. Start by grouping reachable
// states by today's answers. Refine until every transition out of a group
// leads to the same group for each edit. Other is identity and Unknown
// resets every state to GAP, so neither can distinguish two histories.
fn compile<const N: usize>(alphabet: [Option<Edit>; N]) -> Machine<N> {
    let mut states = vec![State::GAP];
    let mut ids = BTreeMap::from([(State::GAP, 0)]);
    let mut edges = Vec::new();
    while edges.len() < states.len() {
        let s = states[edges.len()];
        edges.push(alphabet.map(|op| {
            let next = op.map_or_else(|| hole(s), |op| s.step(op));
            *ids.entry(next).or_insert_with(|| {
                states.push(next);
                states.len() - 1
            })
        }));
    }
    let mut groups = vec![0; states.len()];
    let mut counts = Vec::new();
    loop {
        let mut labels = BTreeMap::new();
        let next = states
            .iter()
            .zip(&edges)
            .map(|(s, e)| {
                let signature = (unanimous(s.now), e.map(|i| groups[i]));
                let id = labels.len();
                *labels.entry(signature).or_insert(id)
            })
            .collect::<Vec<_>>();
        if next == groups {
            let mut table = Vec::with_capacity(labels.len());
            for ((state, edge), id) in states.iter().zip(edges).zip(groups) {
                let row = (
                    unanimous(state.now),
                    edge.map(|i| u8::try_from(next[i]).unwrap()),
                );
                if id == table.len() {
                    table.push(row);
                } else {
                    // Every representative of a class must agree on every edge.
                    assert_eq!(table[id], row);
                }
            }
            return Machine {
                reachable: states.len(),
                counts,
                table,
            };
        }
        counts.push(labels.len());
        groups = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_transitions_match_explicit_branching_for_every_continuation() {
        // Traverse the product with a separate interpreter that carries
        // every reachable class of the original fully observed reader.
        let mut seen = BTreeSet::new();
        let mut todo = vec![(0u8, [1u64, 0, 0])];
        while let Some((id, alternatives)) = todo.pop() {
            if !seen.insert((id, alternatives)) {
                continue;
            }
            let (answers, edges) = WITH_HOLES.table[id as usize];
            let mut agreed: Option<Answers> = None;
            let mut paths = [[0u64; 3]; EXTENDED];
            paths[VISIBLE] = alternatives; // the missing event could be inert
            for (word, mut bits) in alternatives.into_iter().enumerate() {
                while bits != 0 {
                    let index = word * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let (values, choices) = MACHINE.table[index];
                    let common = agreed.get_or_insert(values);
                    for (answer, value) in common.iter_mut().zip(values) {
                        if *answer != value {
                            *answer = None;
                        }
                    }
                    for (column, dest) in choices.into_iter().enumerate() {
                        let block = dest as usize / 64;
                        let bit = 1 << (dest % 64);
                        paths[column][block] |= bit;
                        paths[VISIBLE][block] |= bit;
                    }
                }
            }
            assert_eq!(agreed, Some(answers));
            todo.extend(
                edges
                    .into_iter()
                    .zip(paths)
                    .filter(|pair| !seen.contains(pair)),
            );
        }
        assert_eq!(seen.len(), 90_418);
    }

    #[test]
    fn two_consecutive_holes_erase_all_prior_decision_information() {
        assert_eq!(WITH_HOLES.reachable, 365);
        assert_eq!(WITH_HOLES.counts, [12, 93, 162]);
        for (_, edges) in &WITH_HOLES.table {
            let after_one = edges[VISIBLE] as usize;
            assert_eq!(WITH_HOLES.table[after_one].1[VISIBLE], 0);
        }
    }
}
