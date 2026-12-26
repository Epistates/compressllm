//! Paired controls. Each family varies the two original values independently,
//! then either preserves or reverses the referenced value.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) enum Family {
    Partial,
    Snapshot,
    Live,
    Relay,
    Dual,
    Distant,
    Hidden,
    Overrun,
}

pub(super) const FAMILIES: [Family; 8] = [
    Family::Partial,
    Family::Snapshot,
    Family::Live,
    Family::Relay,
    Family::Dual,
    Family::Distant,
    Family::Hidden,
    Family::Overrun,
];

pub(super) fn build(
    est: &dyn TokenEstimator,
    family: Family,
    normal: bool,
    freeze: bool,
    reverse: bool,
) -> (SessionKernel, Vec<Source>, [bool; 2]) {
    use Family::*;
    let mut k = session(512);
    for field in ["normal", "freeze"] {
        ingest(
            &mut k,
            est,
            TurnRole::User,
            &format!("Proposal allow {field}"),
        );
    }
    let mut log = vec![];
    let mut full = vec![];
    let mut send = |task: &'static str, field: &str, rule: &str| {
        let text = format!("{task} {field} {rule}");
        ingest(&mut k, est, TurnRole::User, &text);
        log.push(Source::from_turn(
            task,
            k.branch(B).unwrap().latest_handle().unwrap(),
            &text,
        ));
        full.push(text);
    };
    let value = |allow| if allow { "allow" } else { "hold" };
    let mut expected = [normal, freeze];
    send(TASK, "normal", value(!normal));
    match family {
        Partial | Overrun => {
            send(TASK, "freeze", value(freeze));
            let count = if matches!(family, Overrun) { 42 } else { 26 };
            for j in 0..count {
                send(TASK, "normal", value(j % 2 == 1));
            }
            expected[0] ^= reverse;
        }
        Snapshot | Live | Distant => {
            send("Pine", "freeze", value(freeze));
            if matches!(family, Distant) {
                for j in 0..42 {
                    send("Oak", "freeze", value(j % 2 == 1));
                }
            }
            if matches!(family, Live) {
                send(TASK, "freeze", "follow Pine");
                expected[1] ^= reverse;
            } else {
                send(TASK, "freeze", "copy Pine");
            }
            send("Pine", "freeze", value(freeze ^ reverse));
        }
        Relay => {
            // A live link inside a copy is evaluated at the copy's cutoff.
            send("Elm", "freeze", value(freeze));
            send("Pine", "freeze", "follow Elm");
            send("Oak", "freeze", "copy Pine");
            send("Elm", "freeze", value(freeze ^ reverse));
            send(TASK, "freeze", "follow Oak");
        }
        Dual => {
            // Both fields cross tasks. Only the live path should change.
            for (field, original) in ["normal", "freeze"].into_iter().zip([normal, freeze]) {
                send("Elm", field, value(original));
                send("Ash", field, "follow Elm");
                send("Pine", field, "follow Ash");
            }
            send(TASK, "normal", "follow Pine");
            send(TASK, "freeze", "copy Pine");
            send("Elm", "normal", value(normal ^ reverse));
            send("Elm", "freeze", value(freeze ^ reverse));
            expected[0] ^= reverse;
        }
        Hidden => {
            send(TASK, "freeze", value(freeze));
            expected[1] ^= reverse;
            // Too long to be eligible. A visible normal update must not
            // revive the superseded freeze rule.
            let hidden = format!("{}{}", value(expected[1]), " ".repeat(1024));
            send(TASK, "freeze", &hidden);
        }
    }
    if !matches!(family, Dual) {
        send(TASK, "normal", value(expected[0]));
    }
    assert_eq!(replay(full.iter().map(String::as_str)), expected.map(Some));
    pressure(&mut k, est, 5, 12);
    (
        SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap(),
        log,
        expected,
    )
}
