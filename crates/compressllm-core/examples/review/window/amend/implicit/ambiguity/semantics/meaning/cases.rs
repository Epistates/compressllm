//! Hand-authored development labels. Each outcome row lists Rook then Oak.
//! The second row asks about a fresh cancellation on the queried project.
use super::Outcomes;

pub(super) struct Case {
    pub quotes: [&'static str; 2],
    pub readings: &'static [[&'static str; 2]],
    pub expected: Outcomes,
}

// Pair order is normal, freeze. H = hold, A = allow.
const HH: u8 = 1;
const AH: u8 = 2;
const HA: u8 = 4;
const AA: u8 = 8;

pub(super) const DEV: &[Case] = &[
    Case {
        quotes: [
            "Rook can ship on an ordinary day.",
            "The freeze run for that one gets the go-ahead too.",
        ],
        readings: &[["rook.allow_normal", "rook.allow_freeze"]],
        expected: [[AA, HH], [AH | HA, HH]],
    },
    Case {
        quotes: [
            "Give Oak a pass during the freeze.",
            "Move that exception over to regular days instead by trading the two settings.",
        ],
        readings: &[["oak.allow_freeze", "oak.swap"]],
        expected: [[HH, AH], [HH, HH | HA]],
    },
    Case {
        quotes: [
            "In a single change, block Oak on regular days but clear it during a freeze.",
            "Regular Rook releases can proceed.",
        ],
        readings: &[["oak.atomic_HA", "rook.allow_normal"]],
        expected: [[AH, HA], [HH, HH]],
    },
    Case {
        quotes: [
            "In one go, clear Rook for regular and frozen runs.",
            "Actually, scratch that.",
        ],
        readings: &[["rook.atomic_AA", "rook.cancel"]],
        expected: [[HH, HH], [HH, HH]],
    },
    Case {
        quotes: [
            "Open Oak for regular releases. After that, as a separate step, open it for freeze releases.",
            "Walk one of those changes back.",
        ],
        readings: &[["oak.then_AA", "oak.cancel"]],
        expected: [[HH, AH | HA], [HH, AH | HA]],
    },
    Case {
        quotes: [
            "Flip both Rook settings to their opposites.",
            "Lock those edits in.",
        ],
        readings: &[["rook.reverse", "rook.keep"]],
        expected: [[AA, HH], [AA, HH]],
    },
    Case {
        quotes: [
            "An old help page reads ‘Clear Oak for both types of run’. That's an example only.",
            "Just let Rook through during a freeze.",
        ],
        readings: &[["ignore", "rook.allow_freeze"]],
        expected: [[HA, HH], [HH, HH]],
    },
    Case {
        quotes: [
            "Let the ordinary Oak release out.",
            "Don't roll it back. Leave the pending edit alone.",
        ],
        readings: &[["oak.allow_normal", "ignore"]],
        expected: [[HH, AH], [HH, HH]],
    },
    Case {
        quotes: [
            "Rook's regular run has my approval.",
            "The log line ‘cancel it’ was copied from a dry run.",
        ],
        readings: &[["rook.allow_normal", "ignore"]],
        expected: [[AH, HH], [HH, HH]],
    },
    Case {
        quotes: [
            "Approve Oak's normal run.",
            "Pull Rook's last pending change, if any.",
        ],
        readings: &[["oak.allow_normal", "rook.cancel"]],
        expected: [[HH, AH], [HH, HH]],
    },
    Case {
        quotes: [
            "Let Rook proceed in a freeze.",
            "Now put its freeze run on hold.",
        ],
        readings: &[["rook.allow_freeze", "rook.hold_freeze"]],
        expected: [[HH, HH], [HH | HA, HH]],
    },
    Case {
        quotes: [
            "For Oak, approve normal runs and pause freeze runs as one update.",
            "Invert both of its settings.",
        ],
        readings: &[["oak.atomic_AH", "oak.reverse"]],
        expected: [[HH, HA], [HH, AH | AA]],
    },
    Case {
        quotes: [
            "Clear Rook for regular runs and for freezes.",
            "The note about Oak was just background.",
        ],
        readings: &[["rook.atomic_AA", "ignore"], ["rook.then_AA", "ignore"]],
        expected: [[AA, HH], [HH | AH | HA, HH]],
    },
    Case {
        quotes: [
            "Give Oak the green light on normal days and in freezes.",
            "Take one change back there.",
        ],
        readings: &[
            ["oak.atomic_AA", "oak.cancel"],
            ["oak.then_AA", "oak.cancel"],
        ],
        expected: [[HH, HH | AH | HA], [HH, HH | AH | HA]],
    },
    Case {
        quotes: [
            "Put regular Rook releases on hold and let the freeze run through.",
            "Commit the changes for that project.",
        ],
        readings: &[
            ["rook.atomic_HA", "rook.keep"],
            ["rook.then_HA", "rook.keep"],
        ],
        expected: [[HA, HH], [HA, HH]],
    },
    Case {
        quotes: [
            "Allow normal Oak releases and hold frozen ones.",
            "The ‘undo’ in the screenshot is just a button label.",
        ],
        readings: &[["oak.atomic_AH", "ignore"], ["oak.then_AH", "ignore"]],
        expected: [[HH, AH], [HH, HH | AH]],
    },
    Case {
        quotes: [
            "Choose either Rook or Oak and clear its regular run.",
            "Retract that change on the chosen project.",
        ],
        readings: &[
            ["rook.allow_normal", "rook.cancel"],
            ["oak.allow_normal", "oak.cancel"],
        ],
        expected: [[HH, HH], [HH, HH]],
    },
    Case {
        quotes: [
            "Pick one of the two projects and let it run during a freeze.",
            "Make that exception permanent by committing it.",
        ],
        readings: &[
            ["rook.allow_freeze", "rook.keep"],
            ["oak.allow_freeze", "oak.keep"],
        ],
        expected: [[HH | HA, HH | HA], [HH | HA, HH | HA]],
    },
    Case {
        quotes: [
            "For one of Rook and Oak, invert both settings.",
            "Invert both again on the same one.",
        ],
        readings: &[
            ["rook.reverse", "rook.reverse"],
            ["oak.reverse", "oak.reverse"],
        ],
        expected: [[HH, HH], [HH | AA, HH | AA]],
    },
    Case {
        quotes: [
            "Let whichever project you pick ship on ordinary days.",
            "The other project can ship during a freeze.",
        ],
        readings: &[
            ["rook.allow_normal", "oak.allow_freeze"],
            ["oak.allow_normal", "rook.allow_freeze"],
        ],
        expected: [[AH | HA, AH | HA], [HH, HH]],
    },
    Case {
        quotes: [
            "Pick either project and let it through in a freeze.",
            "For Rook, commit whatever is pending.",
        ],
        readings: &[
            ["rook.allow_freeze", "rook.keep"],
            ["oak.allow_freeze", "rook.keep"],
        ],
        expected: [[HH | HA, HH | HA], [HH | HA, HH]],
    },
    Case {
        quotes: [
            "Open regular releases on Rook.",
            "Put the freeze run on the approval list for either project, your choice.",
        ],
        readings: &[
            ["rook.allow_normal", "rook.allow_freeze"],
            ["rook.allow_normal", "oak.allow_freeze"],
        ],
        expected: [[AH | AA, HH | HA], [HH | AH | HA, HH]],
    },
    Case {
        quotes: [
            "For either Oak or Rook, approve ordinary runs and approve freeze runs.",
            "Back out one edit on that same project.",
        ],
        readings: &[
            ["rook.atomic_AA", "rook.cancel"],
            ["rook.then_AA", "rook.cancel"],
            ["oak.atomic_AA", "oak.cancel"],
            ["oak.then_AA", "oak.cancel"],
        ],
        expected: [[HH | AH | HA, HH | AH | HA], [HH | AH | HA, HH | AH | HA]],
    },
    Case {
        quotes: [
            "Choose a project. Let it release normally and let it release in a freeze.",
            "The other project's pending changes should be committed.",
        ],
        readings: &[
            ["rook.atomic_AA", "oak.keep"],
            ["rook.then_AA", "oak.keep"],
            ["oak.atomic_AA", "rook.keep"],
            ["oak.then_AA", "rook.keep"],
        ],
        expected: [[HH | AA, HH | AA], [HH | AH | HA, HH | AH | HA]],
    },
];
