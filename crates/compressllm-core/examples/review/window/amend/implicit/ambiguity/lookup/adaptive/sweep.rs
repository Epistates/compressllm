//! Score every completion independently of the selectors. Group histories
//! by what the reader saw, including the exact identities of opened slots.
use super::*;

pub(super) fn reference(ops: &[Option<Edit>; 8], holes: [usize; 3]) -> Masks {
    let mut worlds = [0; RADIX.pow(3)];
    let mut concrete = ops.map(|op| op.unwrap_or(Edit::Other));
    for full in completions() {
        for (slot, reply) in holes.into_iter().zip(full) {
            concrete[slot] = event(reply);
        }
        let possible = oracle(&concrete);
        for keep in 0..PARTIAL_SETS {
            worlds[key(partial(full, keep))] |= possible;
        }
    }
    // Check every observable leaf, not just the ones the policies choose.
    let mut visible = *ops;
    std::array::from_fn(|k| {
        if worlds[k] == 0 {
            return 0;
        }
        let mut index = k;
        for pos in holes.into_iter().rev() {
            let reply = index % RADIX;
            visible[pos] = (reply != UNREAD).then(|| event(reply));
            index /= RADIX;
        }
        let expected = unanimous(worlds[k]);
        assert_eq!(WITH_HOLES.through_holes(&visible), expected);
        supported(expected)
    })
}

#[derive(Default)]
struct Stats {
    correct: usize,
    gained: usize,
    lost: usize,
    reads: usize,
    needs_both: usize,
    stalled: usize,
    switches: usize,
    differs: usize,
    vs_repeat_gain: usize,
    vs_repeat_loss: usize,
}

impl Stats {
    fn record(&mut self, observed: Seen, mask: u8, newest: u8, singles: u8, stalled: bool) {
        let n = |v: u8| v.count_ones() as usize;
        self.correct += n(mask);
        self.gained += n(mask & !newest);
        self.lost += n(newest & !mask);
        self.reads += observed.iter().filter(|&&v| v != UNREAD).count();
        self.needs_both += n(mask & !singles);
        if stalled {
            self.stalled += n(mask & !singles);
        }
    }
}

fn measure(
    plan: &Planner,
    ops: &[Option<Edit>; 8],
    holes: [usize; 3],
    stats: &mut [Stats; METHODS.len()],
) -> (usize, usize) {
    let trees = policies(plan, ops, [true; 3], 2);
    let support = reference(ops, holes);
    let stalled = stalled(ops, trees[1]);
    for (stat, tree) in stats.iter_mut().zip(trees) {
        stat.switches += usize::from(tree.second.iter().any(|v| *v != tree.second[0]));
    }
    let mut sums = [0; METHODS.len()];
    let mut floors = [4; METHODS.len()];
    for full in completions() {
        let singles = (0..3).fold(0, |mask, i| mask | support[key(partial(full, 1 << i))]);
        let observations = trees.map(|tree| tree.play(|i| full[i]));
        let baseline = support[key(observations[0])];
        stats[5].differs +=
            usize::from(support[key(observations[3])] != support[key(observations[5])]);
        for (i, seen) in observations.into_iter().enumerate() {
            let mask = support[key(seen)];
            stats[i].record(seen, mask, baseline, singles, stalled);
            let repeated = support[key(observations[1])];
            stats[i].vs_repeat_gain += (mask & !repeated).count_ones() as usize;
            stats[i].vs_repeat_loss += (repeated & !mask).count_ones() as usize;
            sums[i] += mask.count_ones();
            floors[i] = floors[i].min(mask.count_ones());
        }
    }
    assert!((0..METHODS.len()).all(|i| (floors[3], sums[3]) >= (floors[i], sums[i])));
    (
        usize::from(stalled),
        usize::from(stalled && trees[5].first.is_some()),
    )
}

pub(super) fn run(plan: &Planner) {
    let (mut searches, mut useful) = (0, 0);
    let mut stats = std::array::from_fn(|_| Stats::default());
    for [n, f] in PAIRS {
        for i in 3..8 {
            for j in i + 1..8 {
                for mut code in 0..REPLIES.pow(2) {
                    let mut ops = [None; 8];
                    ops[..3].copy_from_slice(&[
                        Some(Edit::Set(0, n)),
                        Some(Edit::Set(1, f)),
                        Some(Edit::Keep),
                    ]);
                    ops[i] = Some(event(code % REPLIES));
                    code /= REPLIES;
                    ops[j] = Some(event(code));
                    let holes = (3..8)
                        .filter(|&k| k != i && k != j)
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap();
                    let (looked_ahead, improved) = measure(plan, &ops, holes, &mut stats);
                    searches += looked_ahead;
                    useful += improved;
                }
            }
        }
    }
    println!(
        "fallback searches={searches} useful={useful} different_coverage={}",
        stats[5].differs
    );
    assert_eq!(stats[4].lost, 0);
    assert_eq!(stats[5].vs_repeat_loss, 0);
    for (method, s) in METHODS.into_iter().zip(stats) {
        println!(
            "sweep {method} correct={} gained={} lost={} reads={} needs_both={} stalled={} switches={} vs_repeat_gain={} vs_repeat_loss={}",
            s.correct,
            s.gained,
            s.lost,
            s.reads,
            s.needs_both,
            s.stalled,
            s.switches,
            s.vs_repeat_gain,
            s.vs_repeat_loss
        );
    }
}
