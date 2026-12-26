//! For a small disputed set, choose between single-source and joint
//! questions subject to a separate question budget in each possible world.
use super::*;

struct World {
    labels: Readings,
    states: [State; 2],
    limit: u32,
}

// The bits in a mask index nonempty sets of joint readings, not readings.
pub(super) struct Plan {
    worlds: Vec<World>,
    splits: Vec<(Query, u64)>,
    classes: Vec<u64>,
    choices: BTreeMap<(u64, u32), Option<Choice>>,
    live: u64,
    depth: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Choice {
    total: u32,
    joint: u32,
    root: Option<usize>,
}

impl Plan {
    pub(super) fn build(v: &Verifier, b: &Bounds) -> Option<Self> {
        // At most 64 worlds. Larger panels use direct joint checks.
        let optional: Vec<_> = b.possible.difference(&b.certain).collect();
        if !(2..=6).contains(&optional.len()) {
            return None;
        }
        let mut worlds = Vec::new();
        let mut classes = Vec::<u64>::new();
        for subset in 0..1 << optional.len() {
            let mut labels = b.certain.clone();
            for (i, &r) in optional.iter().enumerate() {
                if subset & (1 << i) != 0 {
                    labels.insert(r.clone());
                }
            }
            if labels.is_empty() || !b.confirmed.iter().all(|q| q.holds(&labels)) {
                continue;
            }
            let mut baseline = b.clone();
            let mut limit = 0;
            while let Some(check) = baseline.next(v, Policy::Future) {
                let yes = check.query.holds(&labels);
                baseline.resolve(check.query, yes);
                limit += 1;
            }
            let states = v.evaluate(&labels);
            let bit = 1u64 << worlds.len();
            let equivalent = classes.iter_mut().find(|mask| {
                let prior: &World = &worlds[mask.trailing_zeros() as usize];
                difference(v, prior.states, states, Policy::Future).is_none()
            });
            if let Some(mask) = equivalent {
                *mask |= bit;
            } else {
                classes.push(bit);
            }
            worlds.push(World {
                labels,
                states,
                limit,
            });
        }
        let live = u64::MAX >> (64 - worlds.len());
        let queries: BTreeSet<_> = optional
            .into_iter()
            .flat_map(|r| {
                [
                    Query::First(r.s1.clone()),
                    Query::Second(r.s2.clone()),
                    Query::Joint(r.clone()),
                ]
            })
            .collect();
        let mut splits = Vec::new();
        for q in queries {
            let yes = worlds.iter().enumerate().fold(0u64, |mask, (i, w)| {
                mask | (u64::from(q.holds(&w.labels)) << i)
            });
            if yes != live && yes != 0 && !splits.iter().any(|&(_, mask)| mask == yes) {
                splits.push((q, yes));
            }
        }
        let mut plan = Self {
            worlds,
            splits,
            classes,
            choices: BTreeMap::new(),
            live,
            depth: 0,
        };
        plan.solve(live, 0)
            .expect("joint checks are always feasible");
        Some(plan)
    }

    // Equal weight per possible set. Minimize total questions, breaking
    // ties by total joint questions. Both branches must meet every limit.
    fn solve(&mut self, live: u64, depth: u32) -> Option<Choice> {
        if let Some(&choice) = self.choices.get(&(live, depth)) {
            return choice;
        }
        let mut best = None;
        if self.classes.iter().any(|&class| live & !class == 0) {
            best = Some(Choice {
                total: 0,
                joint: 0,
                root: None,
            });
        } else if self
            .worlds
            .iter()
            .enumerate()
            .all(|(i, w)| live & (1 << i) == 0 || depth < w.limit)
        {
            for i in 0..self.splits.len() {
                let yes = live & self.splits[i].1;
                if yes == 0 || yes == live {
                    continue;
                }
                let Some(a) = self.solve(yes, depth + 1) else {
                    continue;
                };
                let Some(b) = self.solve(live ^ yes, depth + 1) else {
                    continue;
                };
                let count = live.count_ones();
                let joint = matches!(self.splits[i].0, Query::Joint(_));
                let choice = Choice {
                    total: count + a.total + b.total,
                    joint: u32::from(joint) * count + a.joint + b.joint,
                    root: Some(i),
                };
                best = Some(best.map_or(choice, |prev: Choice| prev.min(choice)));
            }
        }
        self.choices.insert((live, depth), best);
        best
    }

    pub(super) fn next<'a>(&self, v: &'a Verifier) -> Option<Check<'a>> {
        let root = self.choices[&(self.live, self.depth)]?.root?;
        let (query, yes) = &self.splits[root];
        let sides = [self.live & yes, self.live & !yes];
        // For each branch, compare its representative against all
        // states on the other side. A shortest disagreement must show
        // up in one of these comparisons, by transitivity of agreement.
        let witness = (0..2)
            .flat_map(|i| {
                let a = self.worlds[sides[i].trailing_zeros() as usize].states;
                self.worlds.iter().enumerate().filter_map(move |(j, w)| {
                    if sides[1 - i] & (1 << j) == 0 {
                        return None;
                    }
                    difference(v, a, w.states, Policy::Future)
                })
            })
            .min_by_key(Witness::key);
        assert!(witness.is_some());
        Some(Check {
            query: query.clone(),
            witness,
        })
    }

    pub(super) fn answer(&mut self, yes: bool) {
        let root = self.choices[&(self.live, self.depth)]
            .unwrap()
            .root
            .unwrap();
        let mask = self.splits[root].1;
        self.live &= if yes { mask } else { !mask };
        self.depth += 1;
    }
}
