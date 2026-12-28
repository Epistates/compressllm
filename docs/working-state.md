# Working state and context planning

A verification can be historically accurate and still be obsolete. For example, a test run can pass before the next edit. A harness can record which resources the run covered and which commitments depend on it. The kernel uses the branch's entity versions to decide what still applies.

## What changes automatically

- New sessions postpone the first roll while all L0 text and pins fit the effective budget, using the same per-block guards as assembly. Externalization still applies. Once a roll has happened the existing watermarks continue to govern later work. Set `SessionConfig::defer_first_roll = false` to request early background compaction.
- Prompt assembly consults the causal overlay for conflicts and obsolete summary dependencies. It can restore the latest user request and a recent explicitly labelled correction if they fell outside the visible tail. An assistant's correction stays an assistant note. Detection uses a short list of English prefixes and has no policy authority.
- The planner preserves whole pins, protects the newest fitted block and considers focused work, stale checks, due obligations, failures and decisions before less important history. A short source can appear as a full quote. Long evidence uses its handle. Presenting another view does not alter the archive, the default budget or the session's roll boundaries.

## When a tool response overflows

A large test log can fill the remaining prompt with setup output before the failure appears. When the newest tool result would already require truncation, the [assembler](../crates/compressllm-core/src/assembler.rs) can show selected lines with a recall handle. It works from the visible representation, so it cannot restore content masked earlier. A fitting result keeps the usual representation.

The newest recognized outcome and the most recent distinct failure line get first choice. For additional lines, the compiler allows for the measured cost of the highest-ranked earlier candidate that would fit. The ordinary planner then spends the space left on working state and history. This is a preference. It cannot guarantee that both a large diagnostic and a long user request will fit. Without a competing candidate or a recognized result, the compiler keeps the usual prefix. It also uses the prefix if no labeled excerpt fits.

An excerpt keeps the tool role, authority and source handle. Its `source_turn` is absent, so a host cannot use that field to substitute a larger native message. An excerpt can omit context, skip lines and abbreviate long lines. Use the handle to inspect the source. Log text cannot certify that a check passed.

## Lookups during compaction

Use `LookupCompactor` when a model should investigate the history it is compressing. The stage runs inside a scheduled compaction job. The host supplies an authorized `Arc<dyn LlmCaller>` with its own timeout. This example uses the same token estimator as the session.

```rust
use std::sync::Arc;
use compressllm_compactors::{LookupCompactor, LookupLimits};
use compressllm_core::DefaultHeuristicEstimator;
use compressllm_runtime::ContextSessionBuilder;

let estimator = Arc::new(DefaultHeuristicEstimator);
let stage = LookupCompactor::new(caller, estimator.clone(), LookupLimits::default());
let session = ContextSessionBuilder::new(store, config, policy)
    .with_estimator(estimator)
    .with_compactor(Arc::new(stage))
    .build()?;
```

1. The first model call sees up to 64 recent source previews. Each source has a local ID, the authority recorded at ingest and a page count. The model can submit immediately, ask for more evidence, or send a draft alongside its requests.
2. A request such as `{"search":["ORCHID"],"read":[{"id":3,"page":2}]}` searches the entire job, including sources omitted from the previews, and reads a page. Literal search ignores ASCII case and returns up to three recent matching pages per term. Pages start at 1 and use UTF-8 boundaries near multiples of 1,024 bytes. New evidence takes priority over older context. Each call receives the last accepted draft.
3. The model submits ranked notes such as `{"notes":[{"id":3,"quote":"The west limit is 30ms.","text":"west limit 30ms."}],"done":true}`. A nonempty array replaces the draft. The model may finalize its existing draft with `{"done":true}`. Each quote must match a whole trimmed line that the model has seen in that source. The optional `text` is a working cue. Later rounds see it separately from the verified source line and its authority. The committed summary uses whole source lines in the order chosen by the model. If a line cannot fit, the stage skips it. If no line fits, the session uses its fallback.
4. The kernel checks job lineage, aligns citations to source spans, runs its usual verification and retains coverage for omitted sources. Only the kernel issues permanent handles. Pass a rendered handle such as `[#4]` to `execute_recall` for the source, including cold data. A handle identifies the containing source atom, which can be larger than the quoted line.

**Limits and failure behavior.** Defaults allow four model calls per job with a hard cap of eight, six lookup actions per call, 16,384 estimated input tokens and 3,072 requested output tokens across calls. The input estimate covers the system and user messages. Provider framing, hidden reasoning, schema overhead and transport retries may add cost. For a provider with structured output support, configure the dedicated caller with `LookupCompactor::response_schema()`. The stage allows a corrective response within the same budget. If the model cannot finalize a supported draft, the session keeps or creates a deterministic fallback.

**Scope and fidelity.** Lookups operate on the job's fixed snapshot of source atoms. They cannot run tools outside the job, read another branch or fetch arbitrary prior handles. Binary and redacted atoms are omitted. Very large externalized sources may expose only their stored preview to the compactor. The caller must be cleared for the whole job. Treat model text as historical context. Quoting one true sentence can still omit an exception in another sentence. The [living summary](living-summary.md) can supply earlier passages in the job's `prior` field. They have permanent handles and cannot serve as local source IDs. If the input cap is too tight, the stage omits the entire group before trimming its local catalog. The stage never writes pins or fact slots. Exact reconstruction applies to retained source bytes after configured scrubbing, subject to retention and redaction.

## Capture the workspace before dispatch

Call `session.workspace_revision(branch).await?` or `kernel.branch(branch)?.workspace_revision()` immediately before launching a tool. In the JSON bridge send `{"op":"workspace_revision"}` and keep the response's `data` with the invocation. The Python and TypeScript wrappers expose `workspace_revision()` and `workspaceRevision()`. Capture once, keep it on the host and never refresh it to make a late result fit.

The revision tracks one branch in one session, including across restart. Committed edits, branch merges, explicit `observe_entity` calls, live code snapshots and host tool results named `write_file` or `apply_patch` advance it even when `auto_work` is off. Ordinary conversation and reads leave it unchanged. Report external writes and changing inputs with `observe_entity`. Entity tags on a turn are mentions. The host must ensure the tool actually ran against the captured inputs. Two runs on the same revision share a stamp and their replies can arrive in either order.

For a decision, supply the captured revision in `ToolObservation` alongside the result handle and the expected field types. A request to read an existing rule might look like this.

```json
{"op":"decision_evidence","request":{"rule":{"key":"east/lane"},"observation":{"revision":{"branch":0,"workspace":2},"source":"#7","tool":"queue","fields":{"depth":"integer"}}},"max_tokens":256}
```

Use the actual launch values and the newly ingested tool handle. A stale or foreign observation yields `recheck` from evidence retrieval, review and guard verification. Omit the entire observation for a rule-only read. Repeat verification before acting and keep authorization with the host.

## Record an obligation and a check

The host supplies the meaning of a result and its dependencies. This example uses a runtime `ContextSession` named `session` and runs in an async function returning `Result<_, RuntimeError>`.

```rust
use compressllm_core::{BlobKind, BranchId, EntityId, TokenBudget, TurnInput, TurnRole, ViewOptions, WorkKind};

let branch = BranchId::MAIN;
let file = EntityId::Resource("src/auth.rs".into());
session.ingest_work(
    TurnInput::new(branch, TurnRole::User, BlobKind::TurnText,
                   b"Update the changelog when the tests pass.".to_vec(), 1),
    "auth/docs".into(),
    WorkKind::Obligation { after: Some("auth/test".into()) },
    vec![],
).await?;
let revision = session.workspace_revision(branch).await?;
// Launch the check here and pair its observed outcome with this revision.
let evidence = session.ingest_work(
    TurnInput::new(branch, TurnRole::Tool, BlobKind::LogOutput,
                   b"216 passed".to_vec(), 2),
    "auth/test".into(),
    WorkKind::Verification { revision, passed: true },
    vec![file.clone()],
).await?;

// The reminder is due. A later edit makes the check stale.
session.observe_entity(branch, file).await?;
let budget = TokenBudget::new(2048).with_safety_margin(0, 0);
let options = ViewOptions { focus: Some("auth"), ..Default::default() };
let view = session.compile(branch, &budget, options).await?;
```

The check now needs a rerun. The changelog reminder waits again. A new passing verification under `auth/test` makes it due. Record a completion turn under `auth/docs` with `WorkKind::Resolved` to close it. The previous test output remains available through `evidence` subject to retention and redaction.

Use `ContextSession::ingest_work` to scrub the turn and bind its verdict under the same lock. In the synchronous kernel call `SessionKernel::ingest_verification(turn, Verification { key, revision, passed, depends_on }, &estimator)`. Check `report.stale_verification()` before relying on the result. Supply a host-controlled tool turn with `ToolOutput` authority and no automatic action. The kernel rejects a verification supplied later through `record_work` because the turn may already have rolled into a summary. Other work annotations can still use `record_work` with `branch.latest_handle()` before the next turn or entity change.

A verification received after any tracked change returns `StaleVerification`. The runtime persists the turn as history before reporting that error. Recheck against the current inputs instead of retrying the old annotation. The previous work record and its trigger remain in place. Once accepted, a check with no dependencies covers the workspace. A check with explicit dependencies can survive a change to an unrelated named resource. Merges, live snapshots and edits without a known write set invalidate all checks conservatively. Use the same resource IDs for edits and dependencies.

## Keeping checks out of summaries

The kernel marks each verification when it arrives, before the first possible roll. The mark belongs to that occurrence. Identical bytes in an ordinary turn remain ordinary text. A roll containing only checks needs no model job. In a mixed roll the compactor can quote neighboring turns, while check handles stay outside the numbered sources. The kernel restores their archive links after citation alignment, including on fallback. Automatic history selection, note suggestions and prefetch skip these checks.

The planner reads the verdict from current work state at assembly time. It can show a live result, a status and handle, or a short complete quote. A stale check can contribute a recheck label and its handle. Late and superseded results stay in the archive. For a standalone check or stale work item at the front of the ranking, the planner can reserve its status and handle when the newest assistant update already needs clipping. The reservation is capped at half the remaining budget. Fitting updates and user turns retain their normal treatment.

Explicit recall of a historical check returns a `staleness_banner`. Raw history access can still expose past results subject to scrubbing, retention and redaction. The protection covers host-marked checks. An assistant's paraphrase or an unmarked log can still repeat an obsolete claim. Use `work_items` to read the current verdict independently of prompt space.

## Keeping a task with its check

Use `WorkKind::Obligation { after: Some(check_key) }` or the automatic reminder adapter when a task depends on a check. Proximity to a tool call carries no such meaning. Explicit `focus` ranks matching work ahead of unrelated stale items.

When the highest-ranked item is a conditional reminder or its verification, the planner looks for its counterpart by exact key among visible work items. If multiple reminders share a check it prefers the highest-ranked one. It makes room for both status labels and handles before spending space on raw check output. A short instruction can travel with the pair. A waiting reminder names the missing prerequisite even if a result arrived late or was redacted. A due reminder names its trigger when space allows. The cache selector rejects a cheaper view that would drop a displayed trigger name.

For an overflowing assistant update, the same half-budget limit applies to the pair. The extra space for the reminder is discretionary. For a large tool excerpt, the outcome and diagnostic retain first priority. At tight budgets the planner can fall back to handles or just the leading status. A fitting newest message can still leave too little space for either. Use `work_items` when the host needs a reliable list of outstanding obligations.

## When an assistant update overflows

For plain assistant text, the planner measures two possible prefix lengths. The longer prefix reserves the leading check status when needed. The shorter one also makes space for a linked task. Without a matching query, if the shorter prefix would lose a complete statement, the planner keeps the longer prefix. A statement ends at a line break or a sentence boundary recognized by the [statement splitter](../crates/compressllm-core/src/segment.rs). Partial statements, abbreviations and implicit references remain difficult.

Pass a specific topic or question with `compile`, for example `{"op":"compile","query":"What is the status of the staging certificate?","max_tokens":160}`. Rust callers can use `ViewOptions::ranking`. The planner uses the first 64 content terms of the first 2,048 characters, with the same case folding and stop words as [evidence ranking](../crates/compressllm-core/src/ranking.rs).

- With one distinct keyword, match the whole word. A single term of at least two characters in selected scripts without reliable space boundaries, including Han, can match a literal substring.
- With multiple terms in one statement, look for consecutive content words in query order within a single source statement. In this example, “staging certificate” can justify a focused view and “status” alone cannot. Include every occurrence of either word of every matched pair. A later “Certificate revoked” may qualify the earlier claim.
- With multiple statements in the query, include all overlapping content terms. A phrase in a secondary instruction could otherwise eclipse the subject of the question.

The planner tries to show one continuous quote from the first included statement through the last, with one neighbor on either side if present. A marker includes the original handle at the gap. A prefix can precede that gap when there is space. If the request has no qualifying match or the entire passage cannot fit, the planner uses prefix selection. A prefix can still cut through an exception.

The same query can focus an older assistant update clipped at the edge of recent history (L0). Eligibility is checked on the clipped turn itself. An older turn keeps its ordinary prefix for a multi-statement request. Only the newest turn can reserve space for a reminder.

A focused view can omit an unrelated restriction. Omit the query when the next task is unknown. The topic is a selection preference. It has no authority over host work state. Clipped text stays in the assistant channel, retains its source handle and loses eligibility for native message substitution.

When a query or extra reservation competes for space, the planner first tries counting long, consecutive runs of identical alphabetic words separated by single spaces. For example, `progress [x80]` represents 80 total copies. It uses this representation only if the entire update fits with its count markers and source handle. The archive keeps the original. Fenced code and updates larger than 32 KiB keep the ordinary prefix. Sentence selection stops at 128 statements. These limits apply to the visible text after earlier processing.

### Reopen one historical assistant excerpt

When the user asks a specific question about earlier work, the Rust runtime can spend any space left after ordinary compilation on one historical excerpt. Use `ContextSession::compile_with_recall` explicitly. Regular compilation, provider assembly and the bridge do not run this archive read.

```rust
let options = ViewOptions {
    ranking: Some((question, &EvidenceRanker::LONGMEMEVAL)),
    ..Default::default()
};
let prompt = session.compile_with_recall(BranchId::MAIN, &budget, options).await?;
```

The planner starts from a visible, automatically selected search hit for an earlier assistant turn. It keeps the original quote, source label and assistant trust. It can include the full source, a requested passage with nearby context, a prefix ending at a statement boundary or more statements around the indexed excerpt. It measures the final block with its label. The original quote stays in place if no expansion fits. The source must be a whole plain text turn of at most 32 KiB in the recent handle window, outside L0 and within the configured compactor clearance. The host must authorize the additional historical content.

An indexed source can be resident. For an evicted source, the runtime releases the kernel lock for one store read, recompiles against the current branch and checks the returned bytes against the selected blob ID and length. The operation leaves the payload evicted. Changed selection can make the fetch unnecessary. Store and integrity errors propagate. For direct kernel use, call `SessionKernel::compile_with_recall` with `None` first. If it returns a blob request, supply the matching ID and bytes on the second call. Discard the first view after any intervening change.

The feature cannot retrieve a source that failed to win a visible search hit. It can also spend more tokens on an irrelevant hit. See the [offline replay](#recovery-after-a-roll-and-restart) for that tradeoff.

## Automate the test workflow

Enable `SessionConfig::auto_work` only when the host controls roles, tool names and result envelopes. It defaults to false. The bridge accepts the same `auto_work` flag in its configuration. Capture `workspace_revision` **before starting the test process**. Keep the returned branch and workspace numbers with that run and add its observed exit code when it finishes. Reading the revision at completion could attribute a result to files the process never tested.

Send the following as separate JSON commands. The example assumes a fresh main branch whose `workspace_revision` response has data `{"branch":0,"workspace":0}`. Use the actual response for each run.

```jsonl
{"op":"ingest_turn","role":"user","content":"When tests pass, update the changelog."}
{"op":"workspace_revision"}
{"op":"ingest_turn","role":"tool","tool_name":"run_tests","content":"{\"branch\":0,\"workspace\":0,\"exit_code\":0}"}
{"op":"work_items"}
{"op":"ingest_turn","role":"tool","tool_name":"apply_patch","content":"Updated src/auth.rs"}
{"op":"compile","max_tokens":512,"query":"auth changelog"}
```

The first turn creates a waiting reminder. A passing test makes it due. The patch makes the check stale and the reminder waits again. Replaying the earlier pass after the patch leaves the reminder waiting.

In Rust, supply `launch.test_result(exit_code)` as the bytes of the tool result, where `launch` is the captured workspace revision. For parallel suites with independent outcomes use explicit work keys and dependencies. Valid results for the same workspace and automatic key are processed in arrival order.

- Use user-authority `TurnText` of at most 2,048 bytes. Recognized prefixes begin with "when", "once" or "after" and end with "tests pass," or "tests are green," followed by a task. The optional words "the" and "unit" are accepted. This is a small English grammar. Use explicit records for other instructions.
- Use `TurnRole::Tool`, `AuthorityTier::ToolOutput` and `BlobKind::ToolPair` for the named tools. Construct the `run_tests` envelope from a host-observed process exit status. Never copy untrusted output into this field. Only an object of at most 128 bytes containing exactly `branch` and `workspace` (unsigned 64-bit integers) and `exit_code` (signed 32-bit integer) qualifies. Zero means passed. Other exit codes mean failed. A well-formed result for a different branch or workspace remains in history and cannot replace the current check. A malformed envelope, including the old exit-code-only format, conservatively advances the revision and invalidates all checks. Arbitrary tool text and assistant messages cannot establish success.
- Reserve `harness/tests` and `harness/pending/<branch>-<turn>` for the adapter. Obtain the generated key with `work_items` and record `Resolved` against it on completion or cancellation. Choose automatic or manual annotation for a given reminder to avoid creating two records. The host still authorizes actions.

## Rank evidence and choose a provider view

Both policies are optional. The runtime example assumes an existing builder, a single model identifier and a query supplied by the host.

```rust
use compressllm_core::ranking::EvidenceRanker;
use compressllm_runtime::CachePolicy;

let session = builder
    .with_ranker(EvidenceRanker::LONGMEMEVAL)
    .with_cache_policy(CachePolicy {
        compact_tokens: 2048,
        cached_price_bps: 1000,
        requests: 3,
    })
    .build()?;
let turn = session.assemble_for_model(branch, Some(query), model).await?;
// After a successful response to this exact turn
session.confirm_provider_turn(&turn).await;
```

The ConnectLLM chat driver confirms successful requests automatically, including the successful retry after an overflow. A custom client should confirm only a sent, successful turn. The rendered turn carries its own model identifier. Use `assemble_for_model` with a distinct identifier per provider and model when switching endpoints. The simpler `assemble_for_provider` assumes the same endpoint throughout. Token counts, previews and failed requests do not warm the simulator. Its single window starts cold on restart or a change of confirmed branch or model.

The example compares the configured view with a 2,048-token alternative for three requests at 10% cached input price. It uses the same projection, pins, tool schema and ephemeral tail. The smaller view must retain the newest fitted L0 block and selected state evidence. It can drop other history. A tie or an unusable alternative keeps the configured view. Selection happens before audit and metrics collection. The predictor models rendered text prefixes. Provider framing, native message substitutions, cache expiry and generation cost can change the actual bill.

Direct calls to `kernel.compile` and `session.compile` accept the same `ViewOptions`. Pass the query and ranker explicitly for a read-only view.

```rust
use compressllm_core::{ViewOptions, ranking::EvidenceRanker};

let options = ViewOptions {
    focus: Some("auth"),
    ranking: Some((query, &EvidenceRanker::LONGMEMEVAL)),
};
let view = kernel.compile(branch, &budget, &estimator, options)?;
```

A bridge `compile` with `query` selects the bundled weights. Supply `"ranker":{"weights_v1":[1,0,0,0,0,0]}` for a lexical coverage baseline. Omitting the query preserves the existing planner.

With `index_history` enabled, the [source index](living-summary.md#search-without-a-writer) replaces preview ranking for unannotated evidence. The supplied query still drives selection. Use `search_history` for evidence alone and `compile` for a complete prompt view.

With the default configuration, ranking uses a bounded window of 1,024 conversational turn handles retained on the branch. It scores 160-character previews and offers up to five distinct matching sources after higher-priority work. It also breaks ties within lower-priority annotated work. Unannotated excerpts exclude tool outputs, retired handles, redactions and sources above the configured compactor clearance. The model receives them as assistant history with handles. A prefix can omit a qualifier or conflict with later decisions. Use typed supersession for authoritative changes.

## JSON bridge

Send each line as a separate command. Use the launch revision from the first response and the result handle from the second. The bridge maps dependency strings to resource IDs.

```jsonl
{"op":"workspace_revision"}
{"op":"ingest_turn","role":"tool","content":"216 passed","verification":{"key":"auth/test","revision":{"branch":0,"workspace":0},"passed":true,"depends_on":["src/auth.rs"]}}
{"op":"observe_entity","entity":"src/auth.rs"}
{"op":"work_items"}
{"op":"compile","focus":"auth","max_tokens":512}
{"op":"work_history","scope":"auth","limit":8}
{"op":"recall","target":"#1","page":1}
```

When `data.stale_verification` is true, the bridge archived the turn and rejected the verdict. Launch a new check against the current revision.

Task paths are slash-separated, with up to 96 ASCII bytes of letters, digits, dots, underscores, hyphens and separators. Use stable, non-sensitive identifiers. Each record accepts up to 32 dependencies. The `record_work` kinds are `goal`, `decision`, `observation`, `hypothesis`, `rejected_attempt`, `scope_result`, `resolved` and `{"obligation":{"after":"auth/test"}}`. An obligation with a null trigger is immediately due.

## Persistence and branch identity

This build uses SQLite schema 4, snapshot format 9 and canonical wire format 3. Start with a fresh database. Opening an incompatible or unversioned nonempty database returns `UnsupportedSchema`. No migration runs. Snapshot loading validates working state, linked notes and indexed source handles, then rebuilds both search indexes. Replay stops on a rejected transition. Discard a partially replayed kernel if `replay_events` returns an error.

A branch fingerprint uses the ordered leaves of each piece tree. The first read after a tree changes scans its cached leaf hashes and memoizes the result. Repacking the same pieces during restart leaves the fingerprint unchanged. Older builds used tree layout in the fingerprint. Discard old review tickets and start a fresh store if event logs contain repairs from that build.

A handle such as `#b65536:1` carries the full branch ID and a branch-local sequence. The kernel allocates branch IDs automatically when `fork_branch` receives `None`. Explicit IDs must increase, even after a branch is dropped, because merged handles can outlive their source branch. The largest assignable ID is `u64::MAX - 1`.

A rendered block can carry a `source_handle` for recall. The independent `source_turn` identifies a candidate for native provider substitution. Budget clipping clears `source_turn` so substitution cannot undo the cut. Check that the original message matches before substituting it.

## Semantics and limits

- Replacing a key retires its prior evidence from the live view. A scope result collapses child records while keeping outstanding obligations and the checks they reference. Use `work_history` to inspect earlier evidence, newest first. Pass the last returned position as the next exclusive `before` cursor. Each page returns up to 128 handles. A historical summary may still contain superseded text and carries a warning.
- Work state is branch-local. Forks inherit a snapshot. A merge retains the destination's work assignments and merges the underlying entity clocks and evidence. Resolve competing decisions explicitly. A change to a recorded dependency always makes the check stale. Entity observations are conservative and can trigger rechecks on an unchanged resource. Report external edits to the harness.
- The status list is independent of the display budget. Read `work_items` for the complete visible set. Reminders and verification metadata are advisory. The host enforces authorization. Use pins for binding instructions. State labels are emitted in assistant history and may be omitted if they cannot fit. Automatic quotes use complete previews of up to 160 characters. Keep the model's tool framing and output reserves separate.
- `compile` is a read-only view with an optional task path and an effective limit no larger than the configured one. It bypasses runtime prefetch and provider-turn accounting. `assemble_for_provider` continues to perform those steps with the default planner.
- `KvCacheSimulator::prefer_compact` compares two host-approved wire views at a caller-supplied cached input price in basis points and a request count. It assumes stable prefix reuse after the first request. It never sends a request or records a hit. Only call `observe_turn` for the chosen view. Use separate simulators per tenant and model. The simulator remembers up to 65,536 prefix fingerprints. Billing, provider eviction, framing, generation and summary costs require separate measurement.

## Offline evaluation

The [paired replay](../crates/compressllm-compactors/tests/continuation.rs) changes one correction from three attempts to four. It replays the event log, checks assembly equivalence and verifies both corrected values across 41 budgets from 100 to 500 tokens, with original roles and with assistant-only notes. The fixture uses an exact 1.0 calibration. It also verifies that a transcript fitting exactly requires zero compaction jobs.

```sh
cargo test --locked -p compressllm-compactors --features bpe --test continuation -- --nocapture
cargo test --locked -p compressllm-compactors --no-default-features --test continuation -- --nocapture
cargo test --locked -p compressllm-core --test working_state
```

This checks availability of the evidence on a synthetic trace. A model may still select an obsolete value from unstructured history. Use explicit work records for supersession.

### Replay of verification evidence

[check_replay.py](../research/scripts/check_replay.py) drives the local JSON bridge with automatic work enabled. Run from the repository root with the Rust dependencies cached. On Linux use `.so` in place of `.dylib`.

```sh
cargo build --offline --locked -p compressllm-ffi --target-dir target
python3 -B research/scripts/check_replay.py --library target/debug/libcompressllm_ffi.dylib
base=$(mktemp -d)
git archive 4331f62 Cargo.toml Cargo.lock README.md crates | tar -x -C "$base"
cargo build --offline --locked --manifest-path "$base/Cargo.toml" -p compressllm-ffi --target-dir "$base/target"
python3 -B research/scripts/check_replay.py --baseline --library "$base/target/debug/libcompressllm_ffi.dylib"
```

Each trace starts with the assistant sentence “Keep the amber route.” A test exits with code 791. Vary whether it is current, followed by an edit, delivered after an edit, or replaced by a passing result. Append 0, 1, 3 or 9 assistant updates and compile each trace at 128, 256, 512 and 2,048 tokens. All compaction jobs take the deterministic failure fallback. The 64 views share 16 synthetic histories.

| Rendered evidence | `4331f62` | With revision-aware compaction |
| --- | ---: | ---: |
| Original exit code after edit | 2/16 | 0/16 |
| Original exit code after late delivery | 6/16 | 0/16 |
| Original exit code after replacement | 2/16 | 0/16 |
| Current failure status | 10/16 | 16/16 |
| Current numeric exit code | 10/16 | 10/16 |
| Neighboring sentence | 24/64 | 24/64 |
| Total estimated guard tokens | 17,623 | 16,911 |

The exit-code count includes historical text even with a warning. Both builds returned the expected work state and recovered the original exit code by handle on all 16 traces. The heuristic estimator measures prompt space. These repeated views test what reaches the prompt. They do not measure model accuracy, provider token usage or success on an external benchmark.

### Paired replay of conditional reminders

Compare against `472ec22` with the same traces and budgets as above. The default `--link none` keeps the unmarked assistant line as a control. `--link host` adds only a `record_work` dependency to that same line. `--link auto` substitutes a user request beginning “When tests pass,” so the automatic adapter creates the dependency.

```sh
base=$(mktemp -d)
git archive 472ec22 Cargo.toml Cargo.lock README.md crates | tar -x -C "$base"
cargo build --offline --locked --manifest-path "$base/Cargo.toml" -p compressllm-ffi --target-dir "$base/target"
cargo build --offline --locked -p compressllm-ffi --target-dir target
for link in none host auto
do
  python3 -B research/scripts/check_replay.py --library target/debug/libcompressllm_ffi.dylib \
    --compare-to "$base/target/debug/libcompressllm_ffi.dylib" --link "$link" --sweep
done
```

Remove `--sweep` to use the original four budgets. The optional `--estimator` takes `heuristic` (default), `cl100k_base` or `o200k_base`. Use `--compare-to` with the previous workspace revision API. The separate `--baseline` flag is only for a primary library built from `4331f62`.

A complete linked view contains the exact instruction, its expected due or waiting label with the source handle, and the correct check status and handle. A late reply must leave the check absent. A trigger name on a due reminder is optional in this metric. The unlinked control measures only presence of the sentence. Each row compares identical histories and budgets between builds.

| Heuristic estimator | Four budgets, previous → current | Every limit from 1 to 500, previous → current | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Unmarked sentence | 24 → 24 / 64 | 2,557 → 2,557 / 8,000 | 0 | 0 |
| Host dependency | 40 → 64 / 64 | 3,796 → 6,661 / 8,000 | 2,865 | 0 |
| Automatic reminder | 40 → 64 / 64 | 3,533 → 6,212 / 8,000 | 2,679 | 0 |

Both `cl100k_base` and `o200k_base` reproduced the four-budget counts. On the heuristic sweep the host and automatic paths respectively used 4.6% and 3.4% fewer total guard tokens. The progress fixture repeats one word 80 times and is unusually easy to compress. No obsolete exit code appeared in any current sweep. A larger limit can hide a reminder when the latest update starts fitting in full and no longer triggers a reserve. The sweep reuses 16 histories per row and makes no inference calls.

### What does a longer reminder displace?

Repeat `--link auto --sweep` with `--warning-at 0`, `--warning-at 39` and `--warning-at 78`. Each replaces two words of filler with the 18 bytes `Do not deploy yet.` in the latest assistant update. Count only the 6,000 views with an update at each position. A joint success requires the full warning in L0 and complete linked evidence.

| Warning position | Warning visible, previous → current | Joint success, previous → current | Previously visible warnings lost |
| --- | ---: | ---: | ---: |
| Beginning | 5,826 → 5,826 | 1,791 → 4,328 | 0 |
| Middle | 4,062 → 5,032 | 1,791 → 4,220 | 0 |
| End | 2,496 → 5,152 | 1,791 → 4,376 | 0 |

Reserving space for the task alone had cost 552 previously visible middle warnings. Counting repeated words removed those losses on this fixture. No rule tests the wording of the warning. Put binding restrictions in host-controlled pins and enforce them outside the prompt.

### Varied updates and competing decisions

[update_replay.py](../research/scripts/update_replay.py) replaces the repetitive update with ten different background statements and one target passage. It varies eight passages, three placements, two separators, four check states and seven budgets from 96 to 512. Each row below has 1,344 views of 192 synthetic histories. The competing version replaces a background sentence about an access log with an approval for a billing report. Use the libraries built for the paired replay.

```sh
for query in none topic unrelated
do
  python3 -B -m research.scripts.update_replay --competing --query "$query" --library target/debug/libcompressllm_ffi.dylib \
    --compare-to "$base/target/debug/libcompressllm_ffi.dylib"
done
```

Remove `--competing` to test the original background. Both builds get the same query. The topic is a short, hand-supplied search term from the target such as `patch` or `threshold`. The unrelated query is `billing`. Neither build gets the expected answer or passage boundaries. A hit requires the entire contiguous target in the latest L0 block. Joint success also requires the conditional task, its status and the correct check evidence. A split shows the first statement of a pair without its second.

| Background and query | Target, `472ec22` → `1907f64` | Joint, `472ec22` → `1907f64` | Target losses | Splits, `472ec22` → `1907f64` |
| --- | ---: | ---: | ---: | ---: |
| Original, no query | 968 → 968 | 336 → 384 | 0 | 16 → 16 |
| Original, topic | 968 → 1,200 | 336 → 926 | 0 | 16 → 4 |
| Competing, no query | 972 → 972 | 342 → 384 | 0 | 16 → 16 |
| Competing, topic | 972 → 1,228 | 342 → 986 | 0 | 16 → 0 |
| Competing, unrelated | 972 → 805 | 342 → 473 | 167 | 16 → 36 |

The competing topic result benefits from removing a second match for `access`. On the original background this extra match made some passages too long. Across both no-query panels, every previously visible whole background statement remained visible. With the correct topic on the competing panel, 2,051 previously visible background statements dropped out across the views. With the wrong topic the joint count improved even as target retention fell. A caller should track both outcomes.

An earlier prototype selected statements with English rule and correction cues, without a query. The unrelated approval led to 32 losses of previously complete joint views relative to the reminder-only prototype. We dropped that approach. The current comparison measures evidence availability with synthetic topics and deterministic fallback. It cannot establish whether a model chooses the right topic or acts on the evidence.

### Questions from cached development histories

[focus_replay.py](../research/scripts/focus_replay.py) uses 60 cached Qwen4 drafts from CompactBench Practice 2.0.1 histories 26–29. These are the raw outputs from Spend, Grounded and Windowed across five cycles. The script checks the local cache against saved artifact hashes and the historical review against the exact question, answer and draft sequences. It ingests each draft alone as the latest assistant update. The compiler receives only the selected request and budget. Options, reference answers and annotations stay with the scorer.

Reproduction requires the local benchmark checkout, environment, cached tokenizer, reports and completions, plus Git history containing `c78f098`. These commands use macOS library names. Use `.so` on Linux.

```sh
base=$(mktemp -d)
git archive 1907f64 Cargo.toml Cargo.lock README.md crates | tar -x -C "$base"
cargo build --offline --locked --manifest-path "$base/Cargo.toml" -p compressllm-ffi --target-dir "$base/target"
cargo build --offline --locked -p compressllm-ffi --target-dir target
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.focus_replay \
  --library target/debug/libcompressllm_ffi.dylib --compare-to "$base/target/debug/libcompressllm_ffi.dylib" \
  --query full partial shifted none --details
```

The 456 reviewed question and draft pairs each run at 128, 256, 512 and 1,024 heuristic guard tokens. Only 281 pairs have all the required lines in the original draft. This gives a ceiling of 1,124 complete views out of 1,824. A hit requires every reviewed line to appear whole after trimming surrounding whitespace. A split counts a proper, nonempty subset where all lines were available. Multiple budgets, cycles and writers reuse the same questions.

| Request | Complete at `1907f64` | Complete now | Gained | Lost | Splits before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full question | 707 | 852 | 145 | 0 | 48 → 48 |
| First half of words, rounded up | 758 | 796 | 38 | 0 | 48 → 48 |
| Next question in the cycle, wrapping | 665 | 660 | 21 | 26 | 48 → 47 |
| No request | 702 | 702 | 0 | 0 | 49 → 49 |

With the full question, 272 views differed from the new unfocused prefix. Complete support for decision overrides rose from 175 to 316, conditional scope rose from 394 to 398, and buried constraints stayed at 138. Gains by ascending budget were 47, 72, 26 and zero. All 281 recoverable pairs already fit at 1,024. The five synthetic comparisons above retained their prior target, split and joint counts.

**Cost to other questions.** For each view, score the other reviewed questions on the same draft whose text differs and whose support is available. Across 7,412 such comparisons, complete evidence fell from 4,519 to 4,445 with the full question, with 211 losses and 137 gains. The views dropped 1,016 whole background lines and added 845, excluding the scored target set. A shifted request can still share the subject of the original. Omit focus when the caller cannot identify the current question.

**Changing questions.** The replay compiles all full questions in reverse order and checks each against the forward pass on the same session. Every latest block matched. Of the 211 displaced sets, 208 appeared when compiling for the displaced question at the same budget. Clearing focus restored 211. This counts each alternative view separately. It assumes an intact latest turn and says nothing about recovery after a roll or eviction.

**Design choice.** Quoting only around matching pairs reached 926 complete views but lost two previously complete ones. In both, “not adopted” in a secondary instruction displaced an active rule. It could also miss a distant reversal mentioning only one word from a phrase. Keeping all occurrences of the paired words reached 864 with the same two losses. Preserving broad matching for multi-statement requests removed both. This is a development comparison after inspecting failures. It measures line visibility only. No model answered these views, and the result carries no official benchmark score.

### Recovery after a roll and restart

[roll_replay.py](../research/scripts/roll_replay.py) reuses the full questions and drafts above. The [runtime example](../crates/compressllm-runtime/examples/roll_replay.rs) receives drafts, questions and limits via standard input. Labels stay in Python. Run from the repository root with the same local prerequisites. Omit `--previous-library` to skip the comparison against `9af719e`.

```sh
base=$(mktemp -d)
git archive 9af719e Cargo.toml Cargo.lock README.md crates | tar -x -C "$base"
cargo build --offline --locked --manifest-path "$base/Cargo.toml" -p compressllm-ffi --target-dir "$base/target"
cargo build --offline --locked -p compressllm-runtime --example roll_replay --target-dir target
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.roll_replay \
  --runner target/debug/examples/roll_replay --previous-library "$base/target/debug/libcompressllm_ffi.dylib"
```

Each draft starts a separate session. The latest-turn control uses the draft alone. The recent control adds a user turn saying “Continue.” and verifies that both turns are still in L0. The two archive conditions force the draft into L1 with synchronous deterministic compaction before the same user turn. Both call cold eviction, snapshot, drop the session and reopen it against the same in-memory store. With `index_history` off, the test checks that the original handle has an evicted payload. With indexing on, that payload stays resident. The replay checks this again after the views, then verifies exact full recall separately. A [SQLite regression test](../crates/compressllm-runtime/tests/durability.rs) covers a separate disk-backed restart.

Score complete source lines anywhere in history after removing native historical labels and citation suffixes. The ordinary and expanded views use the same limits. Repeated views share four development histories. These are heuristic guard counts and evidence checks. There is no inference or provider billing measurement.

| Guard budget | Latest draft | Recent, 9af719e → 04ad698 | Cold, ordinary → recall | Indexed, ordinary → recall |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 109 | 54 → 75 | 41 → 41 | 90 → 90 |
| 256 | 206 | 131 → 205 | 51 → 51 | 183 → 183 |
| 512 | 256 | 227 → 256 | 51 → 128 | 183 → 199 |
| 1,024 | 281 | 281 → 281 | 51 → 177 | 183 → 264 |
| **Total** | **852** | **693 → 817** | **194 → 397** | **639 → 736** |

Of 1,824 views, 1,124 had complete supporting lines in the draft. The recent control gained 124 complete views with zero paired losses. Decision overrides accounted for 122 gains. An earlier trial also applied multi-statement focus to the prior turn and reached 816, losing one previously complete buried constraint. Keeping the prefix for that case restored it. These choices were developed on this panel.

The cold and indexed comparisons each used 04ad698 with and without optional recall. Both kept every previously visible whole draft line. With indexing disabled, 573 views requested a blob, totaling 1,815,272 source bytes across independent reads. Expanded text appeared in 558 views. With indexing enabled, 718 views changed without a store read. Total guard tokens rose from 500,466 to 705,356 for cold views and from 566,118 to 854,770 for indexed views. The larger views can cost more even when the targeted evidence was already visible.

The largest remaining gap is at small budgets. Reopening a source cannot help if the view has no spare room or the earlier preview never matched. A complete archive alone gave no guarantee that an answer would reach the reader. This experiment isolates a single source with a neutral follow-up. It leaves competition between unrelated archived turns, conflicting revisions and the model's response to extra context unmeasured.

### Competing archived drafts

[competition_replay.py](../research/scripts/competition_replay.py) uses the same cached histories and local dependencies as the question replay. Each session rolls two assistant turns separately through deterministic fallback, verifies that both are indexed and out of L0, then appends “Continue.” The bridge receives each original question without options or annotations. For each draft we place a same-cycle draft from the next history in the same method before or after it. A separate arm pairs adjacent revisions of the same history in chronological order and asks about the later cycle. The results in this section use `a94b37e` as the candidate. Run the commands at that revision to reproduce them.

```sh
base=$(mktemp -d)
git archive 04ad698 Cargo.toml Cargo.lock README.md crates | tar -x -C "$base"
cargo build --offline --locked --manifest-path "$base/Cargo.toml" -p compressllm-ffi --target-dir "$base/target"
cargo build --offline --locked -p compressllm-ffi --target-dir target
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.competition_replay \
  --library "$base/target/debug/libcompressllm_ffi.dylib" --candidate target/debug/libcompressllm_ffi.dylib
```

The baseline gets 128 or 256 heuristic guard tokens. Each candidate view gets the baseline's actual total spend for that question, including the user turn. Replaying the baseline as both libraries reproduced every complete-view count and cost. The score requires every reviewed line for the requested question anywhere in the compiled history. It cannot distinguish two identical lines from different sources. Of 2,562 views, 1,552 had all required evidence in the target draft. Repeated views of four development histories are correlated.

| Guard limit | Available | Complete before | Complete after | Gained | Lost |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 776 | 161 | 226 | 65 | 0 |
| 256 | 776 | 359 | 489 | 130 | 0 |
| Both | 1,552 | 520 | 715 | 195 | 0 |

Guard tokens fell from 491,812 to 491,801. With the target first, complete views rose from 155 to 232. With it last, they rose from 175 to 252. Revisions improved from 190 to 231. Decision overrides contributed 192 gains and conditional scope contributed three. Buried constraints stayed at 63/340 available. Other reviewed questions on the same draft gained 159 complete sets and lost 139 across these views. Of 116 revision views with changed answers and an earlier supporting line absent from the newer draft, 16 previously showed earlier evidence without complete current support. That fell to 14 with no new such cases. A changed answer does not prove each earlier line false.

For each missed view with support, check the target handle in a separate 8,192-token search. The following categories are mutually exclusive within each build. A better excerpt can move a miss into the allocation category.

| First observed gap | 04ad698 | a94b37e |
| --- | ---: | ---: |
| Target missing from search results | 6 | 6 |
| Target excerpt missing at least one required line | 801 | 553 |
| Sufficient excerpt absent from compiled view | 225 | 278 |

Both builds returned identical quotes across the two handles in 142 views. We keep the handles separate because their surrounding content can differ. Preferring ordered phrases alone reached 698 complete views but increased earlier-only exposure to 19. Preferring newer drafts on equal query terms alone could displace another project's answer. Requiring substantial shared lines removed that observed loss. A trial that always shortened the trailing context and weighted within-document rarity reached 771 but lost 43 previously complete views. Dropping a leading line only under pressure also removed two explicit cancellations. Neither shortcut is enabled.

**Reversal control.** In 64 additional views we varied repeated earlier approvals, padding length, two budgets and the location of an explicit cancellation one line before or one to three lines after an instruction. The number showing both the later instruction and its cancellation rose from 27 to 54 with no paired losses. Instruction without cancellation fell from two to zero. Old approval without the complete later pair fell from 32 to five. These repetitive controls test a bounded comparison of similar drafts. They leave paraphrases, unrelated templates and corrections without shared query terms untested.

**Restart check.** Rerunning the preceding single-source replay gave 720 ordinary indexed views and 794 with optional expansion, up from 639 and 736. Ordinary indexed guard spend rose from 566,118 to 566,829 in that separate fixed-limit replay. Cold, latest and recent totals were unchanged. All results here measure evidence visibility on development data used to choose the rules. No reader inference or public benchmark submission was performed.

### When a newer quote does not fit

Run the preceding competition replay from the current checkout with `a94b37e` in place of `04ad698` in the archive command. The newer baseline sets a fresh cost cap for each view. Both libraries used 491,812 guard tokens across 2,562 cached views. Requested evidence stayed complete in 715 of the 1,552 views with support available, with zero paired gains or losses. Other questions gained one complete set and lost two. Earlier evidence without complete current support fell from 14 to 13 of 116 revision views. All 13 remained unmarked.

A warning on every skipped similar draft lost four previously complete answers. The updated rule checks for the same ordered pair of question terms in lines that differ between the quotes. All 18 references in the cached panel pointed to newer drafts whose larger search excerpts had the requested evidence. The grader followed each reference and verified the entire source byte for byte. These separate reads do not enter the compiled prompt, the guard totals or the success count. A reader still has to request and process the source.

| Synthetic panel | Complete before | Complete after | Recheck references | Unmarked earlier answer without current support |
| --- | ---: | ---: | ---: | ---: |
| Reversal with repetitive padding | 54/64 | 64/64 | 0 | 0 |
| Cancellation with varied prose | 4/6 | 4/6 | 2 | 0 |
| Date, other project or unchanged answer | 24/24 | 24/24 | 0 | 0 |
| Correction with no query words | 0/6 | 0/6 | 0 | 6 |

The ten additional complete reversals all used repetition counts. No cached draft benefited from that representation. The two prose warnings retained the earlier answer alongside a handle to the cancellation. The comparison does not measure whether a model would act on that warning.

Replacing “public release” with “permission to ship” removed the newer turn from lexical retrieval. An offline alternative matched identical leading and trailing lines covering more than half of both drafts, with the old hit inside the changed region. It flagged all six paraphrases and all six unrelated-project controls that used the same layout. The planner leaves this rule disabled. For reliable correction tracking, use explicit source relationships when the host knows them.

### Explicit draft links

Repeat the [competition replay](#competing-archived-drafts) with `4f2e34f` in the archive command and append `--draft-links` to the Python command. The candidate receives the two ingestion handles for adjacent versions of one history. The comparison uses the baseline's actual spend per view. The [host contract](living-summary.md#comparing-known-versions-of-a-draft) leaves unrelated histories unlinked. A separate control deliberately supplies a wrong pair. The grader checks both source handles and verbatim excerpts, and reopens each recheck reference separately. Only visible lines earn credit.

| Synthetic question | Complete before | Complete after | Added later quote | Added reference |
| --- | ---: | ---: | ---: | ---: |
| Current decision, paraphrased correction, 128 tokens | 0/3 | 0/3 | 0 | 3 |
| Current decision, paraphrased correction, 256 tokens | 0/3 | 3/3 | 3 | 0 |
| Earlier date, paraphrased correction | 6/6 | 6/6 | 3 | 3 |
| Other project, no link | 6/6 | 6/6 | 0 | 0 |
| Other project, deliberately wrong link | 6/6 | 6/6 | 3 | 3 |

Giving the newer change first choice of space reached 4/6 on the current question and displaced the required historical line in one view. Keeping the original quote first preserved all historical evidence in these controls. Some views also showed the later edit. With the wrong link, every view included unrelated text or a pointer to it. The kernel checks eligibility and order. It cannot validate the host's claim that two drafts belong together. Repetitive reversals stayed at 64/64 and prose cancellations with matching words stayed at 4/6.

**Cached Practice 26–29.** The feature added no quotes or references on the 738 revision views. The kernel rejected the pair on 42 views. For these views only, the replay retried ordinary compilation and kept them in the denominator. Across all 2,562 views the two builds each spent 491,812 guard tokens. Both retained 715 complete sets among 1,552 available with zero paired gains or losses. Of the 13 unmarked earlier-only views, one lacked complete reviewed evidence in the later source. In seven the retrieved excerpt missed one or more required lines. In five the full evidence was in the retrieved excerpt but absent from the compiled prompt.

**Can a single quote carry the answer?** After scoring, the grader enumerates whole-line intervals in the target draft, including repeated occurrences and their original line endings. It asks how many intervals can cover all reviewed lines within 512 UTF-8 bytes total. Overlapping intervals cannot improve on their contiguous union. This optimistic check uses labels unavailable to the compiler. It excludes rendering overhead, competing blocks and the final token cap.

| Required evidence in the 553 excerpt misses | Views |
| --- | ---: |
| Fits one interval, search returned none of the required lines | 372 |
| Fits one interval, search returned some required lines | 133 |
| Requires two intervals within the same byte cap | 36 |
| Exceeds the cap for one or two intervals | 12 |

All seven unmarked excerpt misses fit in one interval. The 48 cases outside that bound across the full panel were all buried constraints. The largest measured opportunity is choosing a better passage within a source already found. These are repeated views of four development histories. The experiment measures evidence visibility only. Reader accuracy remains unknown.

### Alternative passages at the same guard cost

The [offline passage replay](../research/scripts/passage_replay.py) asks two questions. How often does a short list contain the missing evidence? How often can a selector choose it without seeing the answers? Use the same local caches and Python environment as the competition replay. The compiler baseline is `5ab73e5`. The study leaves its behavior unchanged.

```sh
cargo build --offline --locked -p compressllm-ffi --target-dir target
cargo build --offline --locked -p compressllm-core --example guard_cost --target-dir target
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.passage_replay \
  --library target/debug/libcompressllm_ffi.dylib --runner target/debug/examples/guard_cost
```

The baseline compiles the question without a draft link. Each alternative keeps “Continue.” and pays for its own source labels within that view's actual spend. The [native guard](../crates/compressllm-core/examples/guard_cost.rs) independently reproduces the cost of every original block. Views with revision warnings or repetition counts stay intact. A source must have appeared in the full indexed search for this question. The simulator uses the local draft bytes for those sources. It does not charge retrieval latency or measure model response quality.

Enumerate contiguous whole lines up to 512 bytes per passage. The selector scores distinct question words and adjacent word pairs across lines, giving pairs double weight and downweighting features that appear in many different lines. For each source, try the full remaining budget and half that budget. At each size pick the strongest passage, then a second that adds coverage. Deduplicate to at most four passages per source. The paired variant also considers combinations with one passage from each source. Only the grader sees which source, question family and reviewed lines are expected.

**Coverage before selection.** Of 1,552 views with evidence available, the compiler missed 837. An exhaustive single passage could recover 695 of those by the original text metric. The short list covered 617, including 355 of 553 excerpt misses and 262 of 278 allocation misses. Of the 617, 614 could be recovered directly from the target handle. Pairing increased text coverage to 618 and left direct coverage at 614. These counts use the best available choice after grading. They are upper bounds for this candidate set.

**Selection without labels.** Complete means all reviewed lines appeared anywhere in the view. Attributed requires them in a quote labeled with the target turn and handle. This stricter metric excludes fallback summaries. Gains and losses compare each view with the compiler. New earlier-only counts previously unaffected revision views showing prior evidence without complete current support. Spend includes all 2,562 views, including the 1,010 without full source support.

| Selection rule | Complete | Attributed | Gains | Losses | New earlier-only | Guard tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compiler | 715 | 633 | — | — | — | 491,812 |
| One passage or original | 1,027 | 905 | 382 | 70 | 22 | 438,086 |
| Allow pairs | 997 | 865 | 400 | 118 | 35 | 438,891 |
| Require original quotes on their handles | 842 | 767 | 130 | 3 | 14 | 477,828 |
| Also retain complete fallback lines | 715 | 633 | 0 | 0 | 0 | 490,911 |
| Reserve those lines first, then try every single extension or insertion | 724 | 638 | 9 | 0 | 0 | 487,520 |

The first three selectors switch only on a strict improvement in query coverage. The last two can also add new lines at equal coverage. A clipped fallback retains its header and completed lines together, dropping the unfinished fragment. The last selector reserves the other source's quote and tests all feasible changes to one quote, including adding one where none appeared. It changed 638 views for nine gains, only five directly attributable to the requested source. No selector changed the synthetic complete counts. All retained 64/64 repetitive reversals and missed 6/6 paraphrased corrections.

**Why keep the compiler unchanged?** The highest scoring single-passage rule lost 78 previously attributed views. On revisions it gained 75 complete views, but only 29 of those gains came with a complete quote from the target handle. It also lost 601 complete evidence sets for other questions while adding 490. Giving the selector both single and paired options gained 115 and lost 145 relative to single options alone. Even an ideal choice from the short list could add zero complete views once both original quotes and complete fallback lines were required. Searching after reserving those lines made just 13 recoverable, all buried constraints at 256 tokens.

These repeated development observations suggest testing a separate, explicitly requested reading of one source while keeping the original view recoverable. Measure the extra read's full cost, how the source is chosen and whether the reader can distinguish current from earlier evidence. The experiment above gives no free second read.

### One budgeted source read

The [read replay](../research/scripts/read_replay.py) uses the same native binaries, cached Practice 26–29 histories and reviewed lines as the [passage replay](#alternative-passages-at-the-same-guard-cost). The compiler is unchanged from `89939a6`. Run the two preceding build commands, then run

```sh
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.read_replay \
  --library target/debug/libcompressllm_ffi.dylib --runner target/debug/examples/guard_cost
```

The main comparison starts at 128 or 256 guard tokens. It keeps the original prompt intact. The actual spend of an ordinary compilation at 256 or 512 respectively caps the combined prompt and read. A second control recompiles at the exact amount each strategy spent, including skipped reads. Rounding can leave tokens unused. The separate `_early` rows start at 128 with a 512 cap and stay outside the main totals.

**What a read costs.** The host can inspect searchable drafts locally. The replay verifies each eligible handle against the original bytes through paged recall, removing only the table of contents declared by the native page. These audit reads never enter the prompt. Each returned passage contains up to 512 source bytes of whole lines with a charged source label. The list adds a charged instruction and at most two handles, each with the first 24 characters of a proposed line. The host reserves enough space for any offered selection, including its `read #N` command. If both cannot fit it tries a single entry. Only the returned quote earns credit. This measures incremental payload with the original prompt retained. It excludes provider framing, repeated prefill, model generation and latency.

**Who chooses.** Direct selection ranks passages by additional question coverage, then standalone coverage, novel lines and lower cost. The list first chooses a line per source for question coverage and fits a passage around it. The simulated reader sees only the question, visible context and previews. It favors new matching question words and adjacent pairs, then total matches, then display order. The host can execute this same deterministic rule locally. The local control returns exactly the newer-first reader's quote without sending the list or command. It does not spend the saved budget on extra evidence.

| Strategy | Complete | Attributed | Earlier-only | Guard tokens | Attributed in both positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original prompt | 715 | 633 | 13 | 491,812 | 232 |
| Larger compilation | 1,003 | 944 | 19 | 982,306 | 341 |
| Direct passage | 1,090 | 980 | 32 | 937,652 | 364 |
| Direct, newest on ties | 1,094 | 1,002 | 30 | 937,652 | 364 |
| List ordered by host rank | 1,069 | 948 | 34 | 949,680 | 350 |
| List, older first | 1,044 | 914 | 47 | 949,707 | 326 |
| List, newer first | 1,103 | 1,028 | 12 | 949,078 | 327 |
| Same newer-first choice locally | 1,103 | 1,028 | 12 | 843,366 | 327 |

Complete and attributed use the same 1,552 supported views as before. Spend covers all 2,562 views. Earlier-only counts revision views showing prior evidence without complete current support. It does not establish that the prior line is false. The last column pairs the same request and unrelated distractor in both source orders and requires all reviewed lines on the correct handle each time. Of 912 pairs, 562 have complete support.

**Order changes the conclusion.** In 1,109 of 2,000 two-option views, reversing display order changed the selection. The newer-first list gained 100 attributed revision views over older-first, from 181 to 281. With unrelated sources it attributed 343 views when the target came first and 404 when it came last. The local version saved 95,512 list tokens and 10,200 command tokens. It preserved the same position bias. An ideal chooser on the host-ranked list could recover another 115 complete views or 161 directly attributed views. The two bounds are scored separately.

| Strategy | Complete at matched compiler cap | Paired gains / losses | Attributed at matched compiler cap | Paired attribution gains / losses | Compiler attributed in both positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct passage | 1,001 | 170 / 81 | 941 | 162 / 123 | 340 |
| List ordered by host rank | 1,005 | 168 / 104 | 943 | 152 / 147 | 341 |
| List, newer first | 1,004 | 189 / 90 | 942 | 215 / 129 | 340 |
| Same newer-first choice locally | 981 | 202 / 80 | 923 | 217 / 112 | 334 |

The local selector preserved every original complete view. Compared with recompiling at its actual spend, it lost 80 complete views and 112 attributed views. Direct selection improved two-position attribution but created 22 new earlier-only cases relative to the original. The local selector kept 64/64 repetitive reversals and all dated answers, yet recovered 0/6 paraphrased corrections. These experiments share development histories and use a deterministic reader. Keep the selectors offline. A useful next test would separate trusted version relationships from unrelated drafts and require correct retrieval for both historical and current questions about the same pair.

### Routing current and historical requests

The [version replay](../research/scripts/version_replay.py) asks the **same question** about each of two adjacent drafts, then reverses their ingestion order and repeats both requests. Build the [passage replay binaries](#alternative-passages-at-the-same-guard-cost), then run

```sh
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.version_replay \
  --library target/debug/libcompressllm_ffi.dylib --runner target/debug/examples/guard_cost
```

The host supplies a document version map and a request for the current or previous edition. This experiment assumes the host knows both. The map can disagree with ingestion order, so it lives outside the compiler's ordered draft link. No model inferred the edition. The selector receives neither review keys nor answers. It constructs options for both handles before routing.

Of 369 later question occurrences in the same cached Practice 26–29 histories, 342 had the same review key and identical question in the preceding cycle. Only 193 had complete reviewed evidence in both drafts. We kept the other 149 in the output as joint misses. The **changed** subset contains 55 supported occurrences with a changed answer set and at least one earlier required line absent from the newer draft. These include 25 decision overrides, 24 conditional scopes and six buried constraints. Some review keys share question text. Counts across keys, histories, budgets and orders are correlated.

Each occurrence gets two budget comparisons, 128 to 256 and 256 to 512. A joint hit requires all reviewed lines on the requested source label in **all four views** at that budget. A clean joint hit also excludes every reviewed line unique to the opposing edition anywhere in those prompts. This detects exposure to competing evidence. It cannot establish whether the reader would make a mistake.

| Strategy on changed questions | Joint hits / 110 | Clean joint hits | Joint hits of matched compiler | Paired gains / losses | Guard tokens across 440 views |
| --- | ---: | ---: | ---: | ---: | ---: |
| Larger compilation | 51 | 0 | 51 | 0 / 0 | 168,930 |
| Append best passage across sources | 20 | 0 | 48 | 0 / 28 | 162,158 |
| Append by ingestion order | 14 | 0 | 47 | 0 / 33 | 161,325 |
| Append by version map | 55 | 30 | 48 | 33 / 26 | 161,325 |
| Only the requested native search excerpt | 74 | 74 | 18 | 56 / 0 | 60,288 |
| Expand around that excerpt | 86 | 86 | 21 | 65 / 0 | 104,194 |
| Select freely within the requested source | 97 | 97 | 18 | 79 / 0 | 104,486 |
| Append by reversed map | 14 | 0 | 47 | 0 / 33 | 161,325 |
| Select only from the reversed map | 0 | 0 | 16 | 0 / 16 | 104,486 |

**What changed in the prompt?** Appending retains the smaller compilation. The last three correct-map strategies instead keep the full latest user turn (`Continue.`) and replace the entire archive portion with at most one labeled quote. This removes potentially useful context along with the competing draft. Each passage must come from a native search hit's verified source and cover at most 512 bytes of contiguous whole lines. The native strategy returns its exact excerpt if affordable. Expansion preserves that excerpt when it fits, otherwise it uses free selection. Free selection uses the [same question coverage rule](#one-budgeted-source-read) with an empty archive and one eligible source. No search hit means no quote for that source.

The larger compilation's actual spend caps each alternative. The matched compiler runs again with each alternative's realized spend as its cap and can leave tokens unused. It sees the question alone. Different caps can produce different prompts for the two editions. Host metadata, local archive access and ranking add no prompt tokens here. The replay does not measure their latency.

**Where the misses remain.** Free selection recovered 202/220 current and 196/220 previous views. The matched compiler recovered 211/440 at the same aggregate spend, with 187 paired gains and no losses for free selection. The grader found an eligible passage containing all required lines in 432/440 views, enough for 106/110 joint checks. Nine of the 13 joint misses therefore admit a better passage choice. This bound lets the grader choose independently for each review key, even where identical questions are indistinguishable to the selector. On the other 138 supported occurrences, free selection passed 217/276 joint checks against 45 matched, with 174 gains and two losses.

**Cost of a bad relationship.** Reversing the map makes correct attribution impossible by construction when only one source is shown. In 402/440 views the isolated wrong source actually showed competing evidence. For unrelated histories we paired each draft with the next history's same-cycle draft and required the original handle in both positions. With no link, version strategies fall back to direct selection and pass 364/562 supported pairs against 340 matched, with 61 gains and 37 losses. A false link treating the last arrival as current passes 0/562 when isolated, despite 486 individually attributed views. There were 912 pairs including unsupported questions.

Keep this experiment offline. Its result depends on an explicit request and accurate source identity. Before considering a compiler change, test whether a host can validate the document, branch and revision lineage independently of arrival order, and abstain when that information is missing or inconsistent.

### Checking revision lineage against the journal

The [lineage replay](../research/scripts/lineage_replay.py) asks whether the host can reconstruct revision order even when the archive receives drafts out of order. Run the [version replay](#routing-current-and-historical-requests) for the cached comparisons. The separate fault panel uses the same native bridge and needs no cached data.

```sh
python3 -B -m research.scripts.lineage_replay --library target/debug/libcompressllm_ffi.dylib
```

**What the host knows.** We simulate a host that records each draft in the [ordered journal](ordered-commits.md) before delivering it as an assistant turn. Each delivery gets a receipt mapping its archive handle to a document key and session-local edit commit ID. The host explicitly asks for a document and edition. Those assignments are experimental inputs. Historical Qwen4 runs did not produce these receipts.

The resolver pages through the branch's first-parent edits at a fixed head. Each batch touching the key counts once. Deletion or recreation breaks continuity. A rename involving that key, incomplete delta or moving head prevents routing. The resolver reads both archived bodies and checks the document at the requested commit. The checked rule requires one receipt for that occurrence and exact bytes on its handle. The agreement rule also requires a unique byte match. A failed check leaves the latest user turn alone. The journal reads are privileged local operations. Only passages from eligible search hits can enter the scored prompt.

**Cached results.** The checked, agreement and unique byte match rules tied. All 4,560 requests routed to the intended source, including unsupported questions. Selection still failed to produce a quote in 112 views. The original comparison rows reproduced unchanged.

| Supported checks across both ingestion orders | Journal routing | Matched compiler | Paired gains / losses |
| --- | ---: | ---: | ---: |
| Changed answers, both editions | 97/110 | 18 | 79 / 0 |
| Other revisions, both editions | 217/276 | 45 | 174 / 2 |
| Unrelated drafts, requested document | 486/562 | 336 | 153 / 3 |

The earlier open search passed 364/562 unrelated checks. Here the host supplied the requested document key, which identifies the target independently of question text. These gains say nothing about inferring that key. Local scanning, journal storage and archive reads are outside the prompt budget. The experiment drops all other archive context.

**Can text establish origin?** Sixteen synthetic histories each request both editions in both delivery orders. Only 46 of 64 requests have a matching occurrence in the two deliveries. Controls include stale and skipped versions, a revert, 33 intervening edits, forks, a resolved merge, repeated writes, duplicate deliveries, moving heads, other documents and faulty receipts. Each outcome concerns a source selection before any passage ranking. Different bytes are a subset of wrong occurrences.

| Selection rule | Correct occurrence | Wrong occurrence | Of those, different bytes | Abstentions |
| --- | ---: | ---: | ---: | ---: |
| Delivery order | 24 | 40 | 30 | 0 |
| Unique byte match | 34 | 10 | 0 | 20 |
| Unique receipt | 32 | 10 | 4 | 22 |
| Check receipt and bytes for both editions together | 18 | 6 | 0 | 40 |
| Check each requested edition separately | 32 | 6 | 0 | 26 |
| Require unique agreement for that edition | 28 | 2 | 0 | 34 |

Checking each edition separately recovered 14 additional occurrences over requiring the entire pair, with the same six errors. Four came from swapping receipts between identical drafts. Unique agreement abstained on those four and also on four legitimate identical drafts. The remaining two errors came from delivering a byte-identical copy from another document under the missing original's receipt.

**Limit of read-time validation.** The replay asserts that the resolver sees the same arguments, bridge calls and replies in each pair of indistinguishable histories. Swapping receipts and reversing delivery order can hide which identical occurrence arrived. A mislabeled copy can also look exactly like a legitimate delivery even when there is only one byte match. No rule using just these observations can always distinguish the two origins. The experiment measures source attribution and byte equality. It does not measure semantic correctness.

For host-managed documents, the next comparison should quote from a permitted revision directly and cite its document and commit. Keep assistant turns separate unless their origin was bound at creation. Charge the citation and measure evidence displaced by the quote. Existing journal reads remain host-only.

### Quoting an authorized document revision

The [revision quote experiment](../research/scripts/revision_quotes.py) changes the source of a citation. The host records each managed draft as a document edit, authorizes that occurrence and asks for an edition. A quote names the document and commit directly. It makes no claim about which assistant turn delivered the text. The host still has to identify the right document and edition.

Run the [lineage replay](#checking-revision-lineage-against-the-journal) for source identity and the [version replay](#routing-current-and-historical-requests) for evidence and prompt costs. Both use the existing native binaries. Grants are scoped to exact edits of the fixture's main-branch document in one live session. The checker resolves the last two editions before checking grants, so a denied current revision cannot silently promote an older one. The host checks the head again after checkout. Only the fixture's public alias can appear in a citation. Raw journal operations stay private to the host.

**Source identity.** On the 64 fault-panel requests, direct checkout returned 60 correct revisions, four abstentions when the head moved and zero wrong revisions or byte mismatches. All 64 requested occurrences existed in the permitted journal. Only 46 were present in the two archive deliveries. This is a different source of evidence. It cannot establish the provenance of a copied assistant turn.

**Prompt costs.** The example citation `[draft@5 bytes=8..10]` identifies bytes 8 and 9 of commit 5, using zero-based UTF-8 offsets. The replay checks the rendered quote against the original occurrence and bytes. Each candidate covers at most 512 bytes of contiguous whole lines before trimming outer whitespace. The native heuristic charges the entire labeled block. Citation cost is the difference from charging its text alone. The small commit IDs and short alias are specific to these fixtures.

The direct reader uses the same weighted question coverage and tie breakers as the archive selector. The gated control requires the checked archive handle to have a native search hit. The independent reader can select an authorized revision even when the archive search misses. For refill, the reader first reserves the complete quote and compiles the ordinary context in the remaining budget, counting the latest user turn once. Only the verified revision quote earns primary credit. Every block counts for exposure to opposing evidence.

**Selective refill.** The `revision_preserve` arm keeps the primary passage unchanged. It first fits any intact quote already visible from a separately identified unrelated document. It then spends the remaining budget on at most one more cited passage from the requested revision. That passage maximizes the number of distinct lines from the original larger compilation's requested-source quote that the primary selection dropped. Ties prefer lower cost. Neither the selector nor the refill sees review labels. Only the primary passage can answer the graded request. The supplementary quote and retained archive block can preserve evidence for other requests.

| Reader | Changed, clean / 110 | Other revisions / 276 | Unrelated / 562 | Guard tokens across 4,560 views |
| --- | ---: | ---: | ---: | ---: |
| Checked archive | 97 | 217 | 486 | 1,074,905 |
| Revision with archive search required | 97 | 217 | 486 | 1,089,162 |
| Direct revision | 99 | 231 | 486 | 1,115,666 |
| Direct with ordinary refill | 55 | 231 | 486 | 1,748,771 |
| Direct with selective refill | 99 | 231 | 486 | 1,325,974 |

Compared with the checked archive, direct reading gained two changed and 14 other revision checks without losing a primary check. All 16 gains depended on removing the archive search prerequisite. This is possible only because the host separately approved the document itself. Direct citation overhead was 82,435 guard tokens across the 4,560 views. Selective refill issued 1,485 secondary citations for 108,716 total citation tokens including primary quotes. These totals use the same per-request ceiling. The separate matched compiler control recompiles at each actual spend. Against that control, selective refill gained 70 changed checks without losses, gained 170 and lost two on other revisions, and gained 150 and lost three on unrelated documents.

**What gets displaced?** We track distinct complete sets of reviewed lines that the larger compiler showed under the correct archive handle. On the requested source we exclude the requested set itself and consider the other questions in that panel. An unrelated draft is scored separately against its own questions. We count each set once per view, including views without primary support. Newly exposed sets cannot offset lost ones.

| Reader | Other sets lost on requested source / 2,007 | Sets lost on unrelated source / 836 | Changed views with competing evidence / 440 |
| --- | ---: | ---: | ---: |
| Checked archive | 966 | 836 | 0 |
| Direct revision | 980 | 836 | 0 |
| Ordinary refill | 522 | 522 | 134 |
| Selective refill | 452 | 230 | 0 |

On changed questions alone, selective refill lost 31 of 189 other sets against 81 with direct reading alone. On the unrelated panel, prioritizing the other document cost 232 sets on the requested source against 214 with ordinary refill. The retained unrelated quotes still depend on host assignments. This experiment does not solve erroneous attribution for those assistant turns.

**Joint retention.** The `intact` metric requires a primary hit, no measured conflict and zero displaced sets in every view of the group. Only the changed panel has opposing-line annotations. Secondary evidence on revisions covers the other paired questions for the requested edition. On unrelated documents it covers both sources. We added this diagnostic after examining individual outcomes.

| Reader | Changed / 110 | Other revisions / 276 | Unrelated / 562 | Total / 948 |
| --- | ---: | ---: | ---: | ---: |
| Checked archive | 74 | 173 | 284 | 531 |
| Direct revision | 76 | 187 | 284 | 547 |
| Ordinary refill | 44 | 196 | 361 | 601 |
| Selective refill | 88 | 210 | 418 | 716 |

Selective refill spent 24.2% fewer guard tokens than ordinary refill and 23.4% more than the checked archive. The comparison caps are identical, but realized spend differs. Of the 948 supported groups, 132 still missed primary evidence and 100 more lost other evidence. Another 648 groups lacked complete support and remain in the raw results as misses. These are repeated development observations with simulated host permissions. The test omits host execution cost, provider framing and reader accuracy.

**Could a better refill recover the remaining evidence?** After selection, the grader fixes the primary quote, including its citation. It collects the lines required for every previously visible secondary set and computes the cheapest legal combination covering them. The choices are at most one additional window from the same priced candidate pool and any subset of the already published independent blocks. A candidate containing opposing evidence is ineligible. The grader can see review labels. Its choices never enter the prompts. The replay rejects any observed intact result that exceeds the bound.

| Panel | Clean primary hit | Other evidence can be covered before applying remaining budget | Affordable bound | Selective refill |
| --- | ---: | ---: | ---: | ---: |
| Changed | 99 | 99 | 88 | 88 |
| Other revisions | 231 | 231 | 210 | 210 |
| Unrelated | 486 | 486 | 418 | 418 |

All 100 displacement failures exceeded the remaining budget in at least one view. The grader found **zero additional intact groups** through refill selection alone. This bound applies only to this panel, these quotes, their charged representation and the fixed primary choice. It leaves open the effect of choosing the primary and supplementary passages together. Separately, 920 of 948 groups had an eligible primary passage covering the requested evidence in every view, 104 more than the selected 816. The grader can choose independently per review key even for identical questions. These two bounds cannot be added together.

### Choosing the primary and supplementary passages together

The [joint grader](../research/scripts/joint_bound.py) runs as part of the [version replay](#routing-current-and-historical-requests). It holds the same grants, per-view caps, charged citations, 512-byte window limit and previously published independent blocks fixed. Only a single primary passage can answer the request. At most one more passage from the same revision can preserve other evidence. Each supported group has to pass in both ingestion orders and, for revisions, in both editions.

**What can the selector tell apart?** Each request consists of the question text, edition, spendable guard tokens after the user turn, eligible priced windows, previously visible lines from the requested source and independently reusable blocks with their costs. The input excludes review keys, panel names, case IDs, hidden answers and order flags. A distinct edition or different visible context can justify a different choice. Identical inputs must receive the same selection wherever they recur, even across panels.

**How the bound works.** A proposed set of successful groups imposes obligations on each request they share. One primary must cover the union of their required answers. All selected passages must avoid the union of their opposing evidence. For each eligible primary the grader prices the cheapest allowed supplement and independent blocks covering everything still required, keeping the two sources separate. If no primary fits, those groups cannot all pass. Groups connected by shared requests are solved together by testing subsets from largest to smallest. Disconnected sets can be optimized independently. This exact search is practical for this small panel and can grow exponentially with the number of connected groups.

The individual bound allows different choices across review keys. The shared bound requires consistency across groups. The preservation constraint also protects every previously intact group and the primary evidence of every other previously clean group. Only the grader uses the reviewed lines to make these choices. The results are ceilings on this reused development panel, with no guarantee that a selector could learn the mapping.

**What the blind selector does.** The [joint selector](../research/scripts/revision_quotes.py) keeps the highest weighted question coverage for the primary. Among ties, it tries every primary with each affordable subset of independent blocks. For each combination it finds the supplementary passage that restores the most missing prior lines on the requested source. It ranks the resulting plans by retained lines across both sources, primary line count, lower primary cost and then lower total cost. A repeated line counts once per source. The selector uses no review annotations.

The guarded variant additionally keeps every line from the original primary that shares a word with the question in its new primary. It was added after seeing the first comparison on the same development data. A qualifier like “blocked” can change the answer to a question about “alpha” without sharing any words. The guard cannot certify semantic equivalence.

**Measured ceilings.** The 948 supported groups produced 2,668 views with 1,646 distinct selector inputs. Of those inputs, 143 were shared across groups. These linked 200 groups in pairs. The replay checks that identical inputs produce identical prompt blocks for each selector. Unsupported groups remain misses in the full results and cannot increase any bound.

| Grader objective | Independent review keys | Shared choices | Shared choices protecting prior successes |
| --- | ---: | ---: | ---: |
| Clean primary evidence alone | 920 | 908 | 908 |
| Intact evidence with maximum question coverage | 834 | 828 | 827 |
| Intact evidence with unrestricted primary choice | 912 | 900 | 898 |

Here “unrestricted” still requires a single primary from the same eligible windows at the same guard cap. Protecting the original 716 intact groups and 816 clean primary groups leaves room for 182 additional intact groups. Requiring maximum question coverage reduces that headroom to 111. The difference of 71 measures the cost of this constraint in the grader's optimum.

**Selector results.** Gains and losses are paired against selective refill. All three strategies use the same prompt caps. Costs cover all 4,560 views. Only the changed panel checks opposing evidence.

| Selector | Changed intact / 110 | Other revisions intact / 276 | Unrelated intact / 562 | Intact / 948 | Intact gains / losses | Clean primary / 948 | Clean gains / losses | Guard tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selective refill | 88 | 210 | 418 | 716 | — | 816 | — | 1,325,974 |
| Joint choice | 99 | 234 | 466 | 799 | 84 / 1 | 819 | 8 / 5 | 1,327,548 |
| Guarded joint choice | 95 | 222 | 446 | 763 | 47 / 0 | 818 | 2 / 0 | 1,327,974 |

The unguarded selector lost one intact group and five clean primary groups, all on unrelated documents. The guarded selector spent 0.15% more than selective refill. Its zero observed losses apply to aggregate group outcomes on this reused panel. A group that was already incomplete can still lose a useful line. Neither result establishes reader accuracy or independent generalization.

The next offline test should separate literal word overlap from information needed to interpret a quote. Use fresh paired controls where the same wording has a different effect depending on an adjacent condition, cancellation or attribution. Include independent lines that can safely be dropped. Hold source grants and spend fixed, and count response-changing omissions before relaxing the coverage constraint.
