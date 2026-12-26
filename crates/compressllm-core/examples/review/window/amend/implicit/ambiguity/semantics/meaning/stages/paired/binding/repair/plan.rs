//! Exact four-clause planner. No transcript or realized cost is available
//! here. Prices describe both possible values of every clause.
use super::*;

pub(super) type Prices = [[u64; 2]; 4];

pub(super) fn cost(prices: &Prices, selection: u8, world: u8) -> u64 {
    (0..4)
        .filter(|i| selection & (1 << i) != 0)
        .map(|i| prices[i][bit(world, i) as usize])
        .sum()
}

pub(super) struct Problem<'a> {
    pub classes: &'a [usize; 16],
    pub prices: &'a Prices,
}

enum Tree {
    Done,
    Read(usize, Box<[Tree; 2]>),
}

pub(super) struct Plan {
    worlds: Vec<u8>,
    pub batch: u8,
    tree: Tree,
}

impl Problem<'_> {
    fn sufficient(&self, worlds: &[u8], mask: u8) -> bool {
        let mut signatures = [None; 16];
        worlds.iter().all(|&t| {
            let class = self.classes[t as usize];
            *signatures[(t & mask) as usize].get_or_insert(class) == class
        })
    }

    // If the host knows the eligible values, select a literal witness.
    // Every alternative that could invalidate a decision must differ
    // from this world on at least one of the clauses shown.
    pub fn certificate(&self, world: u8, available: u8, conflicts: &[u8]) -> u8 {
        (0u8..16)
            .filter(|mask| mask & !available == 0)
            .filter(|mask| conflicts.iter().all(|&other| (world ^ other) & mask != 0))
            .min_by_key(|&mask| (cost(self.prices, mask, world), mask.count_ones()))
            .expect("showing all eligible clauses certifies the full view")
    }

    pub fn solve(&self, worlds: Vec<u8>) -> Plan {
        self.prioritize(worlds, &[])
    }

    // A hint affects only the objective. Every decision and each cost
    // limit still has to hold on the entire set of possible tables.
    pub fn prioritize(&self, worlds: Vec<u8>, preferred: &[u8]) -> Plan {
        assert!(!worlds.is_empty());
        let batch = (0u8..16)
            .filter(|&m| self.sufficient(&worlds, m))
            .min_by_key(|&m| {
                (
                    worlds.iter().map(|&w| cost(self.prices, m, w)).sum::<u64>(),
                    m.count_ones(),
                )
            })
            .unwrap();
        let (_, tree) = self
            .search(&worlds, batch, 0, preferred)
            .expect("the fixed set always fits");
        Plan {
            worlds,
            batch,
            tree,
        }
    }

    // Minimize total tokens on preferred tables first, then on all
    // tables. A rare branch still has to fit its own fixed-set budget.
    fn search(
        &self,
        worlds: &[u8],
        batch: u8,
        used: u8,
        preferred: &[u8],
    ) -> Option<([u64; 2], Tree)> {
        if self.sufficient(worlds, 0) {
            return Some(([0; 2], Tree::Done));
        }
        (0..4)
            .filter_map(|i| {
                let mut children = [Vec::new(), Vec::new()];
                let next = used | 1 << i;
                if used & (1 << i) != 0 {
                    return None;
                }
                let mut price = [0; 2];
                for &w in worlds {
                    if cost(self.prices, next, w) > cost(self.prices, batch, w) {
                        return None;
                    }
                    let b = bit(w, i) as usize;
                    price[1] += self.prices[i][b];
                    if preferred.contains(&w) {
                        price[0] += self.prices[i][b];
                    }
                    children[b].push(w);
                }
                if children.iter().any(Vec::is_empty) {
                    return None;
                }
                let (l, left) = self.search(&children[0], batch, next, preferred)?;
                let (r, right) = self.search(&children[1], batch, next, preferred)?;
                Some((
                    std::array::from_fn(|j| price[j] + l[j] + r[j]),
                    Tree::Read(i, Box::new([left, right])),
                ))
            })
            .min_by_key(|(cost, _)| *cost)
    }
}

impl Plan {
    // Return the evidence actually read and all compatible observable
    // tables. Missing evidence cannot steer the planner down either edge.
    pub fn run(&self, adaptive: bool, mut read: impl FnMut(usize) -> Option<u8>) -> (u8, Vec<u8>) {
        let mut used = 0;
        let mut bits = 0;
        let mut probe = |i| {
            let value = read(i).filter(|&b| b <= 1)?;
            used |= 1 << i;
            bits |= value << i;
            Some(value as usize)
        };
        if adaptive {
            let mut step = &self.tree;
            while let Tree::Read(i, children) = step {
                let Some(b) = probe(*i) else { break };
                step = &children[b];
            }
        } else {
            for i in 0..4 {
                if self.batch & (1 << i) != 0 {
                    probe(i);
                }
            }
        }
        let remaining = self
            .worlds
            .iter()
            .copied()
            .filter(|w| w & used == bits)
            .collect();
        (used, remaining)
    }
}
