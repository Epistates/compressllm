# Compaction experiments

For the latest sequence, see [ordered quotes](quote-memory.md), [authority](quote-authority.md), [disputed choices](quote-chains.md) and [selective reopening](quote-reopening.md). These are development studies. Follow each page's data requirements before trying to reproduce a cached result.

Start with [which decisions survive the whole session](decision-reliability.md) for the strongest results across branches, the Qwen4 checkpoint and the next experiment. Run `python3 -B -m research.scripts.robustness` to replay the five-cycle comparisons without a model or dataset downloads. The [earlier synthesis](research.md) traces individual answer paths and missing evidence.

The [interpretation pilot](interpretation.md) compares all eight combinations of question visibility, original evidence and fallback. Its offline audit checks which decisions become impossible when record fields disappear together.

The [one-update screen](futures.md#first-experiment-with-one-update) checks decisions against full history, an opening memory plus a new event, and the rewritten memory alone. A [common reader](futures.md#reading-saved-handoffs-with-one-model) can compare saved handoffs across writers. The larger branching pilot follows four continuations through five updates.

The [evidence audit](gaps.md) traces 20 persistent gaps through cached drafts, fitted summaries and reader answers. Run `python3 -B -m research.scripts.gaps` for the dataset-free counts. The [scope study](scope.md) separates missing rules from errors that persist even when the summary lists the right components.

The [ticket study](obligations.md) tracks 26 obligations across two writers. Ten of twelve withdrawal events had a verified source link. Neither writer explicitly preserved an ending in its draft.

## Try the recovery experiment

```sh
cargo run --locked -p compressllm-core --features bpe --example recovery
cargo test --locked --workspace
```

The [experiment](recovery.md) removes four exceptions and four complete links from a synthetic session. It checks which sources fit the review budget and which reach a later prompt after compaction and restart. It uses a simulated reviewer with the correct source IDs. The exercise needs no model, credentials or external dataset.

The [blinded review pilot](recovery.md#blinded-review-pilot) tests whether a reviewer has enough information to distinguish a missing instruction from one superseded later. Run `cargo run --locked -p compressllm-core --features bpe --example review -- audit dev` for the offline comparison.

The [adaptive paging study](recovery.md#adaptive-paging-and-reference-retrieval) measures how often the reader sees every required source, how much extra context fits, and which cases regress. Reproduce it offline with `cargo run --offline --locked -p compressllm-core --features bpe --example review -- coverage dev`.

The [task scope experiment](recovery.md#task-scope-and-abstention) checks when a later update resolves a gap and when the reader must abstain. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- scope dev` for the paired synthetic comparison.

The [amendment experiment](recovery.md#partial-amendments-and-cross-task-references) traces the exact sources of copied rules, live references and independent exceptions. Reproduce the six strategies with `cargo run --offline --locked -p compressllm-core --features bpe --example review -- amend dev`.

The [routing fault study](recovery.md#recovery-with-unreliable-task-and-field-labels) measures false approvals when a correction is misclassified and the cost of checking the original sources independently. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- faults dev`.

The [implicit correction study](recovery.md#implicit-corrections-and-atomic-updates) tests how to preserve the edit behind “cancel that” when a message changes multiple rules. Reproduce it with `cargo run --offline --locked -p compressllm-core --features bpe --example review -- implicit dev`.

The [ambiguous correction study](recovery.md#ambiguous-corrections-and-future-decisions) checks which decisions survive every plausible interpretation of an undo and whether a shorter history still supports future edits. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- ambiguity dev`.

The [target audit](recovery.md#incorrect-links-and-missing-turns) tests incorrect links to real edits and what a reader can conclude when one turn is unavailable. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- targets dev`.

The [one-lookup study](recovery.md#choosing-one-source-to-reopen) ranks missing sources by which decisions they could resolve. It also tests a guard that preserves every answer newest-first could provide. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- lookup dev`.

The [two-lookup study](recovery.md#planning-two-source-reads) measures when sources become useful only together and whether the first reply should change the second lookup. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- adaptive dev`.

The [interpretation study](recovery.md#compound-messages-and-task-references) tests whether exact source quotes resolve ambiguous edits and project changes. With all sources available, a deterministic reader answered 177/177 determinate questions in a controlled language and 12/64 on a separate prose challenge. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- semantics dev`.

The [blinded annotation pilot](recovery.md#blinded-annotation-and-future-decisions) checks whether two interpretations that agree today can ever lead to different decisions. The offline audit found a future consequence in 8 of 16 omissions that passed every current question. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev`.

The [clarification study](recovery.md#which-interpretations-need-clarification) locates consequential disagreements between saved proposals without using answer labels. It also simulates shared omissions, imperfect replies and targeted rechecks. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev clarify`.

The [two-stage annotation pilot](recovery.md#two-stage-annotation-pilot) separates source labels from link verification. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev stages audit` to check the protocol and token costs using simulated responses.

The [paired study](recovery.md#correlated-errors-and-selective-link-review) tests correlated errors. Checking only consequential pairings recovered every decision in 72 simulations with different omissions. When both readers missed the same link, 38 of 48 trials still had an unsupported decision. A separate [coverage test](recovery.md#what-two-replies-can-establish) shows why some decisions need another look at the quotes. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired`.

The [follow-up comparison](recovery.md#reopening-a-clause-or-asking-a-multiple-choice-question) measures how repeated mistakes affect short clarification prompts. The [binding study](recovery.md#when-the-action-depends-on-the-project-pair) tests when an action depends on both project choices. In 30,720 controlled cases, checking one exact source row on 1,944 cases preserved all decisions under the study assumptions. Run the review example with `meaning dev paired resolve` or `meaning dev paired binding`.

The [minimum evidence study](recovery.md#minimum-evidence-for-a-decision) selects verbatim clauses that preserve supported decisions across future edits. On 8,192 synthetic cases the selected JSON packets matched full eligible review and used 58.8–65.0% fewer cl100k tokens. The host still reads eligible quotes and assumes a known grammar and correction scope. Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired repair`.

The [correction scope study](recovery.md#recovering-correction-scope-from-the-source) tests what a compacted decision leaves out. Across 98,304 synthetic histories, preserving decisions through three reinterpretations saved 63.9% of packet tokens but retained only 17.7% of answerable questions about individual rules. Selecting evidence for one requested project pair recovered every answerable rule for that pair and saved 42.2% per request. Run the review example with `meaning dev paired references`.

The [failure feedback study](feedback.md) runs disposable export patches through compaction and restart. Targeting the failing destination helped with one error and a sound test. With two errors, occasional full rereads did better at equal average cost. Run the review example with `feedback dev`.

The [passing test study](exercise.md) asks what a successful operation actually checked. Combining evidence from two tests preserved all 247,278 synthetic exports with 15.1% fewer lookup tokens than full rereading, at a cost of 1,265,056 local replays. Unreported changes to the rules made test evidence unsafe. Run the review example with `exercise dev`.

The [assertion study](exercise.md#can-recorded-assertions-replace-replays) matched that paired result without extra exporter runs by recording the inputs and outcomes of independent equality checks. Passing upper bounds gave much less information. Trusting expectations copied from the proposal caused 2,442 wrong exports in 15,360 cases. Run the review example with `assertions dev`.
