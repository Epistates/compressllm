//! Can a reviewer find the requested instruction after restart?
//! The first source in each fixture answers the question. Vary its position
//! independently of the query and never pass the answer key to the kernel.
use compressllm_core::*;
use std::collections::BTreeMap;

const CASES: &[(&str, [&str; 3])] = &[
    (
        "Who approves Atlas release freezes?",
        [
            "During Atlas release freezes, get approval from Lin.",
            "Update the Atlas release calendar before Friday.",
            "The Atlas release dashboard shows freezes in orange.",
        ],
    ),
    (
        "Where should Orion upload crash reports?",
        [
            "Upload Orion crash reports to the private incidents bucket.",
            "Orion crash reports must exclude access tokens.",
            "The upload retry test uses a mock Orion endpoint.",
        ],
    ),
    (
        "How long should the proxy cache redirects?",
        [
            "Cache redirects for 90 seconds at the proxy.",
            "Use the proxy cache only for signed requests.",
            "Run the cache tests for proxy redirects on Linux.",
        ],
    ),
    (
        "Which parser handles legacy imports?",
        [
            "For legacy imports, use the CSV parser.",
            "The parser benchmark covers legacy imports.",
            "Label legacy imports with the customer region.",
        ],
    ),
    (
        "When should the worker retry a failed upload?",
        [
            "Retry a failed upload after two minutes.",
            "A failed worker upload must leave the local file intact.",
            "Log each upload retry with the worker ID.",
        ],
    ),
    (
        "What is the mobile build signing key location?",
        [
            "Read the mobile signing key from the system keychain.",
            "The mobile build must never log a signing key.",
            "The build output location is out/mobile.",
        ],
    ),
    (
        "How do we roll back the billing migration?",
        [
            "Run `db revert billing` to roll back the migration.",
            "The billing migration needs a backup before rollout.",
            "Record how long it takes to roll back the billing migration.",
        ],
    ),
    (
        "Where does the CLI write Unicode test failures?",
        [
            "Write CLI Unicode test failures to logs/テスト.txt.",
            "Keep the CLI test failures in chronological order.",
            "Add a Unicode test for the CLI write command.",
        ],
    ),
    (
        "Who owns the nightly export?",
        [
            "The nightly export belongs to the data team. Page Morgan for failures.",
            "Document the nightly export.",
            "The nightly export runs at midnight.",
        ],
    ),
    (
        "Where should staging store screenshots?",
        [
            "Store staging screenshots under artifacts/browser and remove them after a week.",
            "Check staging screenshots.",
            "Store staging screenshots securely.",
        ],
    ),
    (
        "How should the editor display merge conflicts?",
        [
            "In the editor, display merge conflicts side by side with the incoming file on the left.",
            "Test how the editor will display merge conflicts.",
            "The editor can detect merge conflicts.",
        ],
    ),
    (
        "Which format should audit logs use?",
        [
            "Use the JSON Lines format for audit logs, including the request ID in each record.",
            "Check audit logs.",
            "Document which format the audit logs use.",
        ],
    ),
];

const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;
const MAIN: BranchId = BranchId::MAIN;

fn main() {
    let mut first = 0;
    let mut available = 0;
    let mut trials = 0;
    for &(query, sources) in CASES {
        let before = (first, available);
        for shift in 0..3 {
            for reversed in [false, true] {
                let mut turns = sources;
                turns.rotate_left(shift);
                if reversed {
                    turns.reverse();
                }
                let mut config = SessionConfig::new(TenantKey::from_bytes([27; 32]));
                config.index_history = true;
                let mut kernel = SessionKernel::new(config).unwrap();
                let mut expected = BTreeMap::new();
                for text in turns {
                    let turn = TurnInput::new(
                        MAIN,
                        TurnRole::User,
                        BlobKind::TurnText,
                        text.as_bytes().to_vec(),
                        1,
                    );
                    kernel.ingest_turn(turn, &EST).unwrap();
                    expected.insert(kernel.note_offer(MAIN).unwrap().source, text);
                }
                let kernel = SessionKernel::from_snapshot(kernel.to_snapshot(true)).unwrap();
                let page = kernel.recovery_offer(MAIN, query, 32, &EST).unwrap();
                assert!(!page.tickets.is_empty(), "empty page for {query}");
                let quotes: Vec<String> = serde_json::from_str(&page.text).unwrap();
                assert_eq!(page.matched, sources.len());
                assert_eq!(quotes.len(), page.tickets.len());
                assert_eq!(page.estimated_tokens, EST.estimate(&page.text).estimated);
                assert!(page.estimated_tokens <= 32);
                for (ticket, quote) in page.tickets.iter().zip(&quotes) {
                    assert_eq!(expected.remove(&ticket.source), Some(quote.as_str()));
                }
                first += usize::from(quotes.first().is_some_and(|q| q == sources[0]));
                available += usize::from(quotes.iter().any(|q| q == sources[0]));
                trials += 1;
            }
        }
        eprintln!(
            "first {}/6, available {}/6 — {query}",
            first - before.0,
            available - before.1
        );
    }
    let percent = |hits: usize| 100.0 * hits as f64 / trials as f64;
    println!(
        "{}",
        serde_json::json!({"metrics": {
            "first": percent(first), "available": percent(available)
        }})
    );
}
