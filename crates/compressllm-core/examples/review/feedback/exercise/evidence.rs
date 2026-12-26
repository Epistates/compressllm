//! Invert the observed comparison, keeping the proposed run fixed.
//! The hidden variable is the specification that produced the right operand.
use super::{CAPS, Candidates};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(super) enum Origin {
    Fixture(u64),
    Proposal,
    Constant,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(super) enum Comparison {
    Equal,
    AtMost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(super) struct Record {
    pub fields: u8,
    pub rows: usize,
    pub actual: usize,
    pub origin: Origin,
    pub comparison: Comparison,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<usize>,
}

impl Record {
    fn predicted(self, candidate: u8) -> usize {
        // All jobs in a bucket have the same length. Each selected
        // setting contributes exactly one job to this bucket.
        let small = (self.fields & !candidate).count_ones() as usize;
        let large = (self.fields & candidate).count_ones() as usize;
        small * self.rows.div_ceil(usize::from(CAPS[0]))
            + large * self.rows.div_ceil(usize::from(CAPS[1]))
    }

    fn passes(self, predicted: usize) -> bool {
        match self.comparison {
            Comparison::Equal => self.actual == predicted,
            Comparison::AtMost => self.actual <= predicted,
        }
    }
}

pub(super) fn compile(records: &[Record], revision: u64) -> Candidates {
    Candidates::matching(|candidate| {
        records.iter().all(|record| {
            if record.origin != Origin::Fixture(revision) {
                return true;
            }
            let predicted = record.predicted(candidate);
            record.passes(predicted) == record.passed
                && record.expected.is_none_or(|value| value == predicted)
        })
    })
}

// One status for the entire run. A failure in an unrelated assertion
// can explain the whole failure, so do not localize it to a trusted one.
pub(super) fn whole_run(records: &[Record], revision: u64, passed: bool) -> Candidates {
    if records.is_empty()
        || (!passed
            && records
                .iter()
                .any(|r| r.origin != Origin::Fixture(revision)))
    {
        return Candidates::ALL;
    }
    Candidates::matching(|candidate| {
        records
            .iter()
            .filter(|r| r.origin == Origin::Fixture(revision))
            .all(|r| r.passes(r.predicted(candidate)))
            == passed
    })
}
