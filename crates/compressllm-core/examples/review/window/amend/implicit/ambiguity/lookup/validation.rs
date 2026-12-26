//! Independent coverage checks across arbitrary histories and a bounded sweep.
use super::*;

// Can maximizing the minimum ever cost mean coverage in this grammar?
// At a cut (prefix state, suffix vector), collect every lookup score that
// can occur to its right. All suffixes and all prefix states are reachable.
// Any prefix can be concatenated with any suffix.
pub(super) fn compare_pairs(plan: &Planner) -> (usize, usize) {
    let table = &WITH_HOLES.table;
    let scores: Vec<_> = (0..table.len())
        .map(|s| {
            (0..plan.values.len())
                .map(|t| Score::from_masks(plan.masks(s as u8, t)))
                .collect::<Vec<_>>()
        })
        .collect();
    let distinct: BTreeSet<_> = scores.iter().flatten().copied().collect();
    assert!(distinct.len() <= u128::BITS as usize);
    let labels: BTreeMap<_, _> = distinct
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, 1u128 << i))
        .collect();
    let mut right = vec![vec![0u128; plan.values.len()]; table.len()];
    for (s, row) in scores.iter().enumerate() {
        for (t, score) in row.iter().enumerate() {
            right[s][plan.prepend[t][VISIBLE]] |= labels[score];
        }
    }
    loop {
        let mut changed = false;
        for (s, (_, edges)) in table.iter().enumerate() {
            for (symbol, &next) in edges.iter().enumerate() {
                for (t, row) in plan.prepend.iter().enumerate() {
                    let extra = right[next as usize][t] & !right[s][row[symbol]];
                    if extra != 0 {
                        changed = true;
                        right[s][row[symbol]] |= extra;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Insert a first hole at the cut. The suffix can contain any later
    // hole whose score was reachable after taking the unknown transition.
    let mut neighbors = BTreeMap::new();
    for (s, row) in scores.iter().enumerate() {
        let next = table[s].1[VISIBLE] as usize;
        for (t, &first) in row.iter().enumerate() {
            *neighbors.entry(first).or_insert(0u128) |= right[next][t];
        }
    }
    let mut pairs = Vec::new();
    for (first, bits) in neighbors {
        for (&second, bit) in &labels {
            if bits & bit != 0 {
                pairs.push((first, second));
            }
        }
    }
    let conflicts = pairs
        .iter()
        .filter(|(a, b)| {
            (a.minimum < b.minimum && a.sum > b.sum) || (a.minimum > b.minimum && a.sum < b.sum)
        })
        .count();
    (pairs.len(), conflicts)
}

// Independent scoring. For each reply, take the union over all possible
// contents of the remaining hole using deletion and replay on full histories.
fn alternatives(ops: &[Option<Edit>], holes: [usize; 2]) -> [[Answers; REPLIES]; 2] {
    let mut concrete = ops
        .iter()
        .map(|op| op.unwrap_or(Edit::Other))
        .collect::<Vec<_>>();
    let mut worlds = [[0; REPLIES]; 2];
    let events = || ALPHABET.into_iter().chain([Edit::Other]).enumerate();
    for (i, left) in events() {
        concrete[holes[0]] = left;
        for (j, right) in events() {
            concrete[holes[1]] = right;
            let truth = oracle(&concrete);
            worlds[0][i] |= truth;
            worlds[1][j] |= truth;
        }
    }
    let answers = worlds.map(|row| row.map(unanimous));
    let mut visible = ops.to_vec();
    for (index, row) in holes.into_iter().zip(answers) {
        for (i, op) in events() {
            visible[index] = Some(op);
            assert_eq!(WITH_HOLES.through_holes(&visible), row[i]);
        }
        visible[index] = None;
    }
    answers
}

#[derive(Default)]
struct Sweep {
    contexts: usize,
    skipped: usize,
    older: usize,
    better_floor: usize,
    no_read: usize,
    newest: usize,
    planned: usize,
    guarded: usize,
    protected: usize,
    gained: usize,
    lost: usize,
}

impl Sweep {
    fn record(&mut self, plan: &Planner, ops: &[Option<Edit>; 8], holes: [usize; 2]) {
        let policy = plan.choose(ops, &ops.map(|op| op.is_none()));
        let choice = policy.planned;
        let baseline = WITH_HOLES.through_holes(ops);
        let [older, newer] = alternatives(ops, holes);
        let select = |choice| match choice {
            Some(i) if i == holes[0] => older,
            Some(i) if i == holes[1] => newer,
            None => [baseline; REPLIES],
            _ => unreachable!(),
        };
        let selected = select(choice);
        let safe = select(policy.guarded);
        assert_eq!(policy.guarded.is_none(), choice.is_none());
        let score = |row: [Answers; REPLIES]| Score::of(row.map(count));
        let best = score(older).max(score(newer));
        assert_eq!(score(selected), best);
        assert_eq!(best.sum, score(older).sum.max(score(newer).sum));
        self.contexts += 1;
        self.older += usize::from(choice == Some(holes[0]));
        self.better_floor += usize::from(best.minimum > score(newer).minimum);
        self.skipped += usize::from(choice.is_none());
        self.no_read += count(baseline) as usize * REPLIES * REPLIES;
        self.newest += score(newer).sum as usize * REPLIES;
        self.planned += best.sum as usize * REPLIES;
        self.guarded += score(safe).sum as usize * REPLIES;
        self.protected += usize::from(policy.guarded != choice);
        // For a two-source view, check the guard both ways against an
        // exhaustive cross product, independent of the compiled masks.
        if choice == Some(holes[0]) {
            let preserves = older.iter().all(|a| {
                newer
                    .iter()
                    .all(|b| a.iter().zip(b).all(|(x, y)| y.is_none() || x == y))
            });
            assert_eq!(policy.guarded == choice, preserves);
        }
        if policy.guarded != policy.newest {
            for a in safe {
                for b in newer {
                    for (x, y) in a.into_iter().zip(b) {
                        assert!(y.is_none() || x == y);
                    }
                }
            }
        }
        // A better average can still hurt a particular transcript.
        if choice == Some(holes[0]) {
            for a in older {
                for b in newer {
                    for (x, y) in a.into_iter().zip(b) {
                        self.gained += usize::from(x.is_some() && y.is_none());
                        self.lost += usize::from(x.is_none() && y.is_some());
                    }
                }
            }
        }
    }
}

// Cross four initial pairs with all placements of two holes among five
// events and all three visible symbols. No archive or token accounting here.
pub(super) fn sweep(plan: &Planner) {
    let mut stats = Sweep::default();
    for [n, f] in PAIRS {
        for i in 3..8 {
            for j in i + 1..8 {
                for mut code in 0..REPLIES.pow(3) {
                    let mut ops = [None; 8];
                    ops[..3].copy_from_slice(&[
                        Some(Edit::Set(0, n)),
                        Some(Edit::Set(1, f)),
                        Some(Edit::Keep),
                    ]);
                    for (k, slot) in ops.iter_mut().enumerate().skip(3) {
                        if k != i && k != j {
                            *slot =
                                Some(ALPHABET.get(code % REPLIES).copied().unwrap_or(Edit::Other));
                            code /= REPLIES;
                        }
                    }
                    stats.record(plan, &ops, [i, j]);
                }
            }
        }
    }
    assert_eq!(stats.planned + stats.lost, stats.newest + stats.gained);
    println!(
        "sweep contexts={} skipped={} older={} better_floor={} no_read={} newest={} planned={} gained={} lost={} guarded={} protected={}",
        stats.contexts,
        stats.skipped,
        stats.older,
        stats.better_floor,
        stats.no_read,
        stats.newest,
        stats.planned,
        stats.gained,
        stats.lost,
        stats.guarded,
        stats.protected
    );
}
