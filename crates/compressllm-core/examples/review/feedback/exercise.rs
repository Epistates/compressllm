//! How much of a passing test survives a change of workload?
//! Compare disposable black-box replays with recorded assertions.
//! The latter study varies which operands the host receives.
use super::*;
mod audit;
mod evidence;
pub(crate) use audit::{assertions, run};
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
enum CheckKind {
    Each,
    ByMode,
    Total,
    Short,
}

struct Trace {
    rows: usize,
    fields: [u8; 4],
    counts: [usize; 4],
}

impl Trace {
    fn read(&self) -> u8 {
        self.fields.iter().fold(0, |mask, &fields| mask | fields)
    }
}

// The same test and file can exercise different fields. Record the
// actual lookup in the exporter, independently of the assertion output.
fn execute(kind: CheckKind, jobs: u8, file: Limits) -> Trace {
    let mut trace = Trace {
        rows: if matches!(kind, CheckKind::Short) {
            2
        } else {
            8
        },
        fields: [0; 4],
        counts: [0; 4],
    };
    let rows = [0, 1, 2, 3, 4, 5, 6, 7];
    for i in 0..4 {
        if jobs & (1 << i) == 0 {
            continue;
        }
        let mode = i % 2;
        let cap = file[i / 2][mode];
        let bucket = match kind {
            CheckKind::Each | CheckKind::Short => i,
            CheckKind::ByMode => mode,
            CheckKind::Total => 0,
        };
        trace.fields[bucket] |= 1 << i;
        trace.counts[bucket] += export(&rows[..trace.rows], cap).len();
    }
    trace
}

// One bit per possible complete configuration. An empty set means
// conflicting evidence and must never resolve a field by vacuous agreement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Candidates(u16);

impl Candidates {
    const ALL: Self = Self(u16::MAX);

    fn matching(mut predicate: impl FnMut(u8) -> bool) -> Self {
        let mut set = 0;
        for bits in 0..16 {
            if predicate(bits) {
                set |= 1 << bits;
            }
        }
        Self(set)
    }

    fn has(self, bits: u8) -> bool {
        self.0 & (1 << bits) != 0
    }

    fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    fn fixed(self) -> u8 {
        if self.0 == 0 {
            return 0;
        }
        let first = self.0.trailing_zeros() as u8;
        (0..16)
            .filter(|&i| self.has(i))
            .fold(15, |mask, i| mask & !(first ^ i))
    }

    fn only(self) -> Option<Limits> {
        (self.0.count_ones() == 1).then(|| limits(self.0.trailing_zeros() as u8))
    }

    // One source suffices exactly when no two remaining configurations
    // would give the same answer to that read. Decide before seeing it.
    fn request(self) -> Option<&'static str> {
        if self.only().is_some() {
            return None;
        }
        if self.0 != 0 {
            for (i, route) in ROUTES.iter().enumerate() {
                let mut used = 0u8;
                let unique = (0..16).filter(|&n| self.has(n)).all(|n| {
                    let key = 1 << ((n >> (2 * i)) & 3);
                    let fresh = used & key == 0;
                    used |= key;
                    fresh
                });
                if unique {
                    return Some(route);
                }
            }
        }
        Some("")
    }

    // A recorded replacement invalidates the whole source. Forget its old
    // values before applying a new quote, even if one value stayed the same.
    fn invalidate(self, changed: [bool; 2]) -> Self {
        let keep = (u8::from(!changed[0]) * 3) | (u8::from(!changed[1]) * 12);
        Self::matching(|n| (0..16).any(|old| self.has(old) && (old ^ n) & keep == 0))
    }

    fn resolve(self, query: &str, raw: &str) -> Option<Limits> {
        let rules = decode_quotes(query, raw);
        if query.is_empty() {
            // A complete reread supersedes any prior inference.
            return Some([rules[0]?, rules[1]?]);
        }
        let i = ROUTES.iter().position(|&r| query == r)?;
        let row = rules[i]?;
        Self::matching(|n| self.has(n) && limits(n)[i] == row).only()
    }
}

fn assume(file: u8, mask: u8) -> Candidates {
    Candidates::matching(|n| (n ^ file) & mask == 0)
}

#[derive(Clone, Copy)]
struct Probe {
    remaining: Candidates,
    replays: usize,
}

fn probe(
    prior: Candidates,
    file: u8,
    read: u8,
    early: bool,
    mut passes: impl FnMut(Limits) -> bool,
) -> Probe {
    // The branch depends on the fixture input alone. One execution covers
    // every assignment of the unread settings. The original already passed.
    assert!(prior.has(file));
    let mut passing = prior.intersect(assume(file, read));
    let mut possible = prior;
    let mut replays = 0;
    // Try single changes first to find collisions cheaply.
    for delta in [1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15] {
        if delta & !read != 0 {
            continue;
        }
        if early && passing.request() == Some("") {
            // Adding survivors cannot restore uniqueness for either source.
            // Preserve all untested states for future checks. Only proven
            // failures may be removed, even if today's request needs both.
            break;
        }
        let group = prior.intersect(assume(file ^ delta, read));
        if group.0 == 0 {
            continue;
        }
        replays += 1;
        if passes(limits(group.0.trailing_zeros() as u8)) {
            passing.0 |= group.0;
        } else {
            possible.0 &= !group.0;
        }
    }
    Probe {
        remaining: possible,
        replays,
    }
}

#[derive(Clone, Copy)]
struct Observation {
    read: u8,
    single: u8,
    exhaustive: Probe,
    early: Probe,
}

fn observe(file: u8, read: u8, passes: impl Fn(Limits) -> bool) -> Observation {
    let exhaustive = probe(Candidates::ALL, file, read, false, &passes);
    let early = probe(Candidates::ALL, file, read, true, passes);
    assert_eq!(early.remaining.request(), exhaustive.remaining.request());
    assert!(early.replays <= exhaustive.replays);
    let mut single = 0;
    for i in 0..4 {
        if !exhaustive.remaining.has(file ^ (1 << i)) {
            single |= 1 << i;
        }
    }
    Observation {
        read,
        single,
        exhaustive,
        early,
    }
}
