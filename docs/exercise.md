# What did a passing test establish?

Two checks can each leave both source messages necessary, yet together settle every setting. For example, the first checks ordinary jobs at both destinations, and the next checks restricted jobs at both. Discarding the first check because it cannot save a read today loses that opportunity.

The [offline experiment](../crates/compressllm-core/examples/review/feedback/exercise.rs) found 21,152 ordered pairs where **neither check alone saved a source read** and their intersection did. Retaining all constraints from the first check reduced lookup tokens by 15.1% across the paired panel. This required over a million additional local test executions. The economics depend on what a replay costs and whether its assertion still reflects the user's intent.

```sh
cargo run --release --offline --locked -p compressllm-core --features bpe --example review -- exercise dev
cargo test --offline --locked -p compressllm-core --features bpe --example review feedback::exercise
```

## Evidence and controls

The [previous study](feedback.md) tested recovery from failure. This one conditions on success. A committed configuration specifies ordinary and restricted export limits for east and west. Each limit is three or five rows. We cross all 16 files, 16 reference configurations, 15 nonempty subsets of jobs and four checks. Each check compares batch counts to an independent arithmetic fixture. Only 7,546 of the 15,360 original tests pass.

- **Each** checks eight rows per selected job separately. With the same file and check, changing the workload can exercise the regular branch or the exception.
- **Short** checks only two rows per job. Both limits produce one batch. Every selected setting is read and none is distinguished.
- **ByMode** checks ordinary and restricted totals separately across destinations. Swapping the two destinations' limits can pass even if every single change fails.
- **Total** checks one aggregate across all selected jobs. Even two different branches can produce the same observation.

The host gets the tested file, the fields accessed and a deterministic pass/fail callback on disposable variants. It never receives the expected counts. The branch depends only on job input here, so one run covers all assignments of unread fields. This shortcut would need separate justification for data-dependent execution. Replays are confined to a pure local exporter.

One bit per complete configuration records which states remain possible. A failed replay removes the corresponding assignments. Early stopping keeps every untested possibility. If the user and test agree, the true state remains in this set. The two-byte set is held separately by the harness. It excludes the test, revision metadata and archive storage. This example does not persist a new kernel record.

For each file and current user configuration we freeze eligible replies from the real recovery API after compaction and snapshot restore. The file is checked out at its commit and verified unchanged across restart. An arm selects zero, one or both sources **in one round** before seeing a reply. A singleton settles the file. One quote suffices if its values distinguish every remaining state. If both projections contain collisions, both sources are needed for guaranteed identification. More passing states cannot remove a collision, so probing can stop as soon as both collisions have witnesses. The tests check minimality for all 65,536 subsets. This result assumes two exact sources, a known vocabulary and a single round.

Only complete, unique fixture sentences are accepted. An unresolved read withholds the export. A joint read supersedes earlier assumptions. The final check compares actual chunk boundaries for 13 new rows under all four settings. Each trial counts once, including repeated observations. Frequencies describe the enumeration and have no population interpretation.

## A single passing test

| Evidence used before reading | Exact | Wrong | Withheld | Lookup tokens | Additional replays |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full reread | 7,546 | 0 | 0 | 324,478 | 0 |
| Keep file | 960 | 6,586 | 0 | 0 | 0 |
| Trust accessed fields | 5,632 | 1,210 | 704 | 260,992 | 0 |
| Trust fields whose individual flip fails | 7,152 | 202 | 192 | 299,648 | 14,952 |
| Keep only fields fixed across all passes | 7,546 | 0 | 0 | 313,740 | 28,710 |
| Keep all passing states | 7,546 | 0 | 0 | 310,860 | 28,710 |
| Stop when both quotes are necessary | 7,546 | 0 | 0 | 310,860 | 9,554 |

Of 14,952 accessed field occurrences, exhaustive replay fixed only 4,248. Single flips appeared to fix 6,760. The extra 2,512 claims included 1,192 wrong values. The difference between retaining fixed fields and retaining relationships came entirely from ByMode. In 160 cases, one destination's quote plus the totals recovered the other destination too.

## A second check at the same revision

We cross all ordered pairs of passing tests on each file and reference, allowing repetitions. There are 247,278 paired cases. Each line below recovered every export correctly. The first test is unavailable for replay during the second check. Its candidate set can be kept.

| Method | No quote | One quote | Both | Lookup tokens | Additional replays |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full reread | 0 | 0 | 247,278 | 10,632,954 | 0 |
| Latest check only, early stop | 1,320 | 29,580 | 216,378 | 10,043,754 | 354,050 |
| Stop each independently, intersect | 5,606 | 50,128 | 191,544 | 9,489,592 | 708,100 |
| Online, probe within the previous set and stop early each time | 6,942 | 52,156 | 188,180 | 9,395,640 | 686,650 |
| Combined, exhaust the first and stop early within its set on the second | 8,730 | 68,120 | 170,428 | 9,031,404 | 1,265,056 |
| Exhaust both independently, intersect | 8,730 | 68,120 | 170,428 | 9,031,404 | 1,900,964 |

**Cost changes the winner.** The Combined arm saved 1,601,550 lookup tokens versus full reading. Online saved 1,237,314. If replay cost is expressed in token equivalents, Combined beats Online below 0.63 per additional run. Online beats full reading below 1.80. Full reading wins above that among these three arms. A separately billed model call per replay would consume these savings quickly.

Lookup cost includes the serialized request and returned evidence measured with cl100k, with a 64-token offer limit. We charge only the selected reply. We count extra exporter executions separately. Common history, test setup, final export, local computation, storage and chat wrappers are excluded. The output's `mixed_exact` interpolates between keeping the file and rereading both sources independently of the case. At the same expected lookup spend as Combined this yields 218,708.44 exact exports. This comparison prices replay at zero. We measured no end-to-end latency or model quality.

## When the test goes stale

Each original passing check is repeated as an observation against four alternate current user configurations, each differing in one field. The test and its replay behavior stay identical. These are separate current-source snapshots. The experiment does not infer corrections from natural language.

| Single-test method | Exact | Wrong | Withheld | Lookup tokens |
| --- | ---: | ---: | ---: | ---: |
| Reread both | 30,184 | 0 | 0 | 1,297,912 |
| Reuse old joint evidence | 28,272 | 1,672 | 240 | 1,243,440 |
| Early stop with trusted replacement scope | 30,184 | 0 | 0 | 1,276,744 |

Only the last arm receives an external indication of **which destination** was replaced. It forgets both settings for that source, preserving only possibilities for the unchanged source. This prevents using a new east value to infer an old west value via an obsolete relationship. It still needs both quotes in 29,008 cases. Undetected drift remains unsafe. If the test cannot be tied to the current rules, discard its authority and reopen eligible evidence.

The useful result is that checks which seem useless on their own can compose. A deployment would need an independent way to establish the alignment of each check, reliable invalidation and a cheaper way to obtain constraints. The experiment uses synthetic assertions and a controlled reader. It changes no production behavior and establishes no public benchmark standing.

## Can recorded assertions replace replays?

**Yes, for the passing equalities in this fixture.** On the same 247,278 ordered pairs, the [recorded assertion study](../crates/compressllm-core/examples/review/feedback/exercise/audit/assertions.rs) matched all of Combined's requests and its 9,031,404 lookup tokens without additional exporter executions. The original tests still run. Every selected source still has to be read. This result depends on knowing what the assertion measures and who supplied the reference.

```sh
cargo run --release --offline --locked -p compressllm-core --features bpe --example review -- assertions dev
```

### What the host can infer

Each nonempty group of jobs records the number of rows per job, which settings contributed, the actual number of batches, the comparison and the origin of the expected value. A revision number identifies the fixture. The host accepts only an independent fixture at the current revision. This attribution comes from the test harness. A model's description of an assertion cannot establish its origin.

[The decoder](../crates/compressllm-core/examples/review/feedback/exercise/evidence.rs) holds the observed export fixed. For each possible rule it predicts the expected number of batches by summing the rounded-up ratio of rows to batch size for each job. It keeps the rule if it would give the recorded outcome. This requires known aggregation, uniform job lengths and one job per selected setting. For example, on eight rows the possible counts are two and three. A report that two batches met an upper bound allows both rules. A report that three met it pins the bound to three. A failure also carries information.

We cross the original 15,360 cases with equality and upper-bound tests. An upper bound here is exactly the batch count under the independent rule. An unrelated performance limit belongs in the separate control below. The host sees either one status for the whole test, results through the first failure in bucket order, all group verdicts or both numeric operands. Only the last view contains the expected counts. We simulate stopping by truncating the log after all exports have run. The complete set of consistent rules for each view except the truncated prefix is checked against independent grouping of transcripts in the tests.

| Independent assertion | Cases | Full reread | Whole status | Through first failure | All verdicts | Both operands | Replay calls to recover both operands |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equality passed | 7,546 | 324,478 | 310,860 | 310,860 | 310,860 | 310,860 | 28,710 |
| Equality failed | 7,814 | 336,002 | 336,002 | 321,058 | 286,514 | 266,516 | 37,850 |
| Upper bound passed | 10,989 | 472,527 | 468,942 | 468,942 | 468,942 | 432,390 | 44,387 |
| Upper bound failed | 4,371 | 187,953 | 185,765 | 182,360 | 174,696 | 144,986 | 22,173 |

The five middle cost columns count lookup tokens. All five approaches recovered every export. Per-group verdicts saved 14.7% on failing equalities and 0.76% on passing bounds. Even after seeing every verdict, the host had more possible rules than with both operands on 3,030 equality failures and 8,642 upper-bound cases.

The replay control gets a pass bit on the trusted comparisons together and observes the export counts. It varies every checked setting. For these two comparisons every successful run is bounded above by the expected counts, and the reference itself passes with equality everywhere. Taking the maximum per group over successful runs recovers the hidden right operands. This argument would fail for a bound with slack that no input can attain. These replay counts describe exhaustive enumeration, with no attempt to minimize calls.

**Where the information came from.** A control with access to the independent test specification before execution used the job description and expected counts alone. It recovered the same candidate set as the full operand log and exhaustive replay on every independent case, including failures. It spent 577,376 lookup tokens per 15,360 cases against 660,480 for direct reading. A harness that already has this specification can use it directly. Execution adds no information about intent in that setting. When expected counts are private, the verdicts measure how much of that information a real execution reveals.

### When all the numbers are real but their origin is wrong

Each control uses all 15,360 cases. Blind reuse treats every recorded expectation as a current independent requirement. The guarded reader checks each origin separately. Both see the operands.

| Reference source | Blind wrong | Blind withheld | Guarded exact | Guarded lookup tokens |
| --- | ---: | ---: | ---: | ---: |
| No assertion | 0 | 0 | 15,360 | 660,480 |
| Copied from the proposal | 2,442 | 960 | 15,360 | 660,480 |
| Copy without attribution | 2,442 | 960 | 15,360 | 660,480 |
| Previous revision | 2,400 | 512 | 15,360 | 660,480 |
| Independent constant bound | 3,024 | 1,536 | 15,360 | 660,480 |
| First group copied, remaining groups current | 1,790 | 544 | 15,360 | 646,656 |

The old fixture differs in the ordinary east rule. The constant allows three batches per selected job regardless of the requested cap. Missing assertions generate no records. Trusting every accessed value made 4,032 wrong exports and withheld 2,048 on each complete panel. A copied value incorrectly attributed to a current fixture can give a byte-identical record to a genuine one with different user intent. The host cannot detect that error from the comparison. In the absence of reliable provenance, read the sources.

The full JSON logs for the independent equality checks totaled 2,770,330 bytes across 15,360 checks, including origin and revision. The decoder scans 16 possible configurations and keeps a two-byte set before revision metadata. Logging, storage, host computation and the original run are outside the lookup budget. Sending logs to the model would incur additional cost. This experiment does not show a latency gain, a scalable representation for arbitrary rules or a way to infer authority from natural language. The CompactBench protocol used in our local studies supplies no such trusted assertion channel.
