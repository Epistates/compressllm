//! Hand-labelled contrasts. Rows select the earlier message, columns the
//! later one. Each outcome lists the allowed (normal, freeze) pairs.
pub(super) struct Case {
    pub name: &'static str,
    pub initial: &'static str,
    pub earlier: [&'static str; 2],
    pub later: [&'static str; 2],
    pub tail: &'static [&'static str],
    // Outcomes after substituting the hold / allow witness into the
    // last missing slot. Rows: later missing, later visible as variant
    // zero, later visible as variant one.
    pub witnesses: [[&'static str; 2]; 3],
    pub outcomes: [[&'static str; 2]; 2],
}

pub(super) const REPLACEMENTS: [&str; 2] = [
    "For Rook, hold normal and hold freeze together. Keep that. Use Oak.",
    "For Rook, allow normal and allow freeze together. Keep that. Use Oak.",
];
// Neither the visible suffix nor the tail changes the replacement's rules.
const UNCHANGED: [[&str; 2]; 3] = [["HH", "AA"]; 3];

const UNDO: &str = "Cancel that.";
const KEEP: &str = "Keep that.";
const FLIP: &str = "Reverse both.";
const SWAP: &str = "Swap them.";
const EITHER: &str = "Pick either Rook or Oak.";
const SEPARATE: &str = "Allow normal then allow freeze.";
const TOGETHER: &str = "Allow normal and allow freeze together.";
const MIXED: [&str; 2] = [
    "For Rook, allow normal. For Oak, allow freeze.",
    "For Oak, allow normal. For Rook, allow freeze.",
];
const PARAPHRASE: [&str; 2] = [
    "Please green-light the usual run for Rook, but pause the freeze run.",
    "Block the usual Rook run. Its freeze run is fine.",
];

pub(super) const PROTOCOL: &[Case] = &[
    Case {
        name: "atomic",
        initial: "HH",
        earlier: [KEEP, FLIP],
        later: [TOGETHER, SEPARATE],
        tail: &[UNDO],
        witnesses: UNCHANGED,
        outcomes: [["HH", "AH HA"], ["AA", "AA"]],
    },
    Case {
        name: "uncertain grouping",
        initial: "AA",
        earlier: [KEEP, FLIP],
        later: [
            "Hold normal and hold freeze.",
            "Hold normal then hold freeze.",
        ],
        tail: &[UNDO],
        witnesses: UNCHANGED,
        outcomes: [["AA AH HA", "AH HA"], ["HH", "HH"]],
    },
    Case {
        name: "overwrite",
        initial: "HH",
        earlier: [KEEP, FLIP],
        later: [
            "Allow normal then hold normal.",
            "Allow normal and hold normal together.",
        ],
        tail: &[UNDO],
        witnesses: UNCHANGED,
        outcomes: [["AH HH", "HH"], ["AA HA", "AA HH"]],
    },
    Case {
        name: "embedded reply",
        initial: "HA",
        earlier: [
            "For Rook, allow normal. Keep that.",
            "For Rook, hold freeze. Keep that.",
        ],
        later: ["Reverse both. Cancel that.", "Swap them. Keep that."],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["AA", "AA"], ["HH", "HH"]],
    },
    Case {
        name: "topic change",
        initial: "HA",
        earlier: ["Rook normal allow", "Oak normal allow"],
        later: [FLIP, SWAP],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["HH", "AA"], ["HA", "HA"]],
    },
    Case {
        name: "other task undo",
        initial: "HH",
        earlier: ["Rook normal allow", "Rook freeze allow"],
        later: ["Oak normal hold", "Oak freeze hold"],
        tail: &[UNDO],
        witnesses: UNCHANGED,
        outcomes: [["AH", "AH"], ["HA", "HA"]],
    },
    Case {
        name: "mixed owners",
        initial: "HH",
        earlier: MIXED,
        later: [UNDO, FLIP],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["AH", "AH"], ["HH", "AH"]],
    },
    Case {
        name: "explicit owner",
        initial: "HH",
        earlier: MIXED,
        later: ["For Rook, cancel that.", "For Oak, cancel that."],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["HH", "AH"], ["HH", "HA"]],
    },
    Case {
        name: "shared focus",
        initial: "HH",
        earlier: [EITHER, "Use Rook."],
        later: [FLIP, "Allow normal."],
        tail: &[FLIP],
        witnesses: UNCHANGED,
        outcomes: [["HH", "HH HA"], ["HH", "HA"]],
    },
    Case {
        name: "shared cancellation",
        initial: "HA",
        earlier: [EITHER, "Use Oak."],
        later: [SWAP, "For that project, allow normal."],
        tail: &[UNDO],
        witnesses: UNCHANGED,
        outcomes: [["HA", "HA"], ["HA", "HA"]],
    },
    Case {
        name: "return to Rook",
        initial: "AH",
        earlier: [EITHER, "Use Rook."],
        later: [SWAP, FLIP],
        tail: &["For Rook, allow normal."],
        witnesses: [["AH", "AA"]; 3],
        outcomes: [["AA AH", "AA AH"], ["AA", "AA"]],
    },
    Case {
        name: "scope and grouping",
        initial: "HH",
        earlier: [EITHER, "Use Rook."],
        later: [TOGETHER, SEPARATE],
        tail: &[UNDO],
        witnesses: UNCHANGED,
        outcomes: [["HH", "HH AH HA"], ["HH", "AH HA"]],
    },
    Case {
        name: "delayed undo",
        initial: "HH",
        earlier: ["Allow normal and allow freeze.", SEPARATE],
        later: [KEEP, UNDO],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["AA", "HH AH HA"], ["AA", "AH HA"]],
    },
];

// Out-of-grammar examples stay separate. A later explicit instruction
// may establish just one field even if the earlier prose was unreadable.
pub(super) const CHALLENGE: &[Case] = &[
    Case {
        name: "paraphrase",
        initial: "HH",
        earlier: PARAPHRASE,
        later: [KEEP, FLIP],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["AH", "HA"], ["HA", "AH"]],
    },
    Case {
        name: "quoted instructions",
        initial: "HH",
        earlier: ["Rook normal allow", "Rook freeze allow"],
        later: [
            "The log says “Reverse both.” Ignore that line.",
            "Ignore the example “Cancel that.”",
        ],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["AH", "AH"], ["HA", "HA"]],
    },
    Case {
        name: "negation",
        initial: "AH",
        earlier: [KEEP, FLIP],
        later: [
            "Don’t change Rook.",
            "For Rook, allow normal. Actually, leave both as they were.",
        ],
        tail: &[],
        witnesses: UNCHANGED,
        outcomes: [["AH", "AH"], ["HA", "HA"]],
    },
    Case {
        name: "recovery after prose",
        initial: "HH",
        earlier: PARAPHRASE,
        later: [
            "For Rook, hold normal and allow freeze together.",
            "For Rook, hold normal.",
        ],
        tail: &[],
        witnesses: [["HH", "AA"], ["HA", "HA"], ["HH", "HA"]],
        outcomes: [["HA", "HH"], ["HA", "HA"]],
    },
];
