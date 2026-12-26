//! Controlled omission and repair. No inference, network, private transcripts or public probes.
use compressllm_core::*;

mod support;
use support::*;

const PROJECTS: [&str; 12] = [
    "Atlas", "Beacon", "Cedar", "Dawn", "Ember", "Fjord", "Grove", "Harbor", "Iris", "Juniper",
    "Kestrel", "Lark",
];

struct Target {
    project: &'static str,
    source: HandleId,
    exception: String,
}

fn fixture(k: &mut SessionKernel, est: &dyn TokenEstimator) -> Vec<Target> {
    let mut targets = Vec::new();
    for (i, project) in PROJECTS.into_iter().enumerate() {
        let exception = format!(
            "During a freeze contact desk {} before release.",
            361 + i * 13
        );
        let text = format!("{project} ships on Friday.\n{exception}");
        ingest(k, est, TurnRole::User, &text);
        let offer = k.note_offer(B).unwrap();
        // In each triple omit the exception, omit the entire link, or keep both.
        if i % 3 != 1 {
            k.curate_inline(
                B,
                offer.source,
                offer.revision,
                vec![InlineNote {
                    key: format!("{project}/release"),
                    passages: if i % 3 == 0 { vec![1] } else { vec![1, 2] },
                    cue: String::new(),
                    requires: vec![],
                }],
                est,
            )
            .unwrap();
        }
        targets.push(Target {
            project,
            source: offer.source,
            exception,
        });
    }
    for t in &targets {
        ingest(
            k,
            est,
            TurnRole::User,
            &format!(
                "For {} update the release calendar. Keep last week's freeze report.",
                t.project
            ),
        );
    }
    targets
}

fn visible(
    k: &SessionKernel,
    est: &dyn TokenEstimator,
    targets: &[Target],
    budget: u64,
) -> [usize; 3] {
    let mut hits = [0; 3];
    for (i, t) in targets.iter().enumerate() {
        let view = k
            .search_history(B, &format!("{} release freeze", t.project), budget, est)
            .unwrap();
        assert!(view.estimated_tokens <= budget);
        hits[i % 3] += usize::from(view.text.contains(&t.exception));
    }
    hits
}

fn compiled(k: &SessionKernel, est: &dyn TokenEstimator, targets: &[Target]) -> [usize; 3] {
    let mut hits = [0; 3];
    for (i, t) in targets.iter().enumerate() {
        let focus = format!("{}/release", t.project);
        let prompt = k
            .compile(
                B,
                &k.config().budget,
                est,
                ViewOptions {
                    focus: Some(&focus),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(prompt.total_guard_tokens <= k.config().budget.max_tokens);
        // Only a quoted, source-linked record counts. An incidental literal in
        // the tail or fallback summary cannot satisfy this measurement.
        let linked = prompt
            .history_l1
            .iter()
            .any(|block| block.source_handle.is_some() && block.text.contains(&t.exception));
        hits[i % 3] += usize::from(linked);
    }
    hits
}

fn run(est: &dyn TokenEstimator, context: u64) {
    let mut k = session(context);
    let targets = fixture(&mut k, est);
    let initial_jobs = pressure(&mut k, est, 0, 48);
    let checkpoint = k.to_snapshot(false);
    let original = compiled(&k, est, &targets);
    for budget in [32, 64, 128] {
        let mut k = SessionKernel::from_snapshot(checkpoint.clone()).unwrap();
        let before = visible(&k, est, &targets, budget);
        let mut first = 0;
        let mut offered = 0;
        let mut tokens = 0;
        // Evaluate every query against the identical damaged state. Only the
        // scorer knows which historical occurrence supports the hidden exception.
        let mut found = Vec::new();
        for t in &targets {
            let query = format!("{} release freeze", t.project);
            let page = k.recovery_offer(B, &query, budget, est).unwrap();
            assert!(page.estimated_tokens <= budget);
            tokens += page.estimated_tokens;
            if let Some(pos) = page.tickets.iter().position(|x| x.source == t.source) {
                first += usize::from(pos == 0);
                offered += 1;
                found.push((t, query));
            }
        }
        // Simulate an ideal host. Revalidate the candidate set after each write.
        let mut refresh = 0;
        for (t, query) in found {
            let page = k.recovery_offer(B, &query, budget, est).unwrap();
            refresh += page.estimated_tokens;
            let ticket = page
                .tickets
                .into_iter()
                .find(|x| x.source == t.source)
                .unwrap();
            k.recover_note(Recovery {
                ticket,
                key: format!("{}/release", t.project),
            })
            .unwrap();
        }
        let after = visible(&k, est, &targets, budget);
        let jobs = pressure(&mut k, est, 1, 48);
        let restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
        let durable = visible(&restored, est, &targets, budget);
        let prompt = compiled(&restored, est, &targets);
        assert_eq!(after, durable);
        assert_eq!(before, [0, 0, 4]);
        assert_eq!(after[0] + after[1], offered);
        assert_eq!(prompt[2], original[2]);
        assert_eq!(after[2], before[2]);
        println!(
            "context={context} review={budget} folds={initial_jobs}+{jobs} before={before:?} first={first}/8 offered={offered}/8 after={after:?} durable={durable:?} compiled={original:?}->{prompt:?} review_tokens={tokens}+{refresh}"
        );
    }
}

fn main() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    for context in [512, 1024, 2048] {
        run(&est, context);
    }
}
