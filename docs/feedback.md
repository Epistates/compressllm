# What a failed test can tell a compactor

**A failed test helped locate a single error when the test was trustworthy. It did poorly as a general rule for deciding what to reread.** With two incorrect limits, an occasional full reread recovered more correct patches at the same average token cost. A broken test reversed the advantage of targeting over a random read. The [research plan](research.md#the-next-falsification-test) called for stopping in this case. No routing or repair policy was promoted.

## Reproduce offline

```sh
cargo run --release --offline --locked -p compressllm-core --features bpe --example review -- feedback dev
cargo test --offline --locked -p compressllm-core --features bpe --example review feedback
```

The [fixture](../crates/compressllm-core/examples/review/feedback.rs) runs an in-memory batch exporter against JSON configurations in the real edit journal. It never edits the checkout. The [audit](../crates/compressllm-core/examples/review/feedback/audit.rs) varies the source instructions, proposed configuration, revision tested, test reliability and next user request. No model, remote service or benchmark split is involved.

### A controlled failure

Two user messages set batch sizes for east and west exports. Each destination has an ordinary size and a restricted exception. An initial proposal sets each of these four fields to three or five rows. The test checks only the first batch of an eight-row ordinary export at one destination. It returns the revision, destination and result. It withholds the expected size and the cause of failure.

Suppose the proposal says three rows and the test fails. The user might have said five. Or the user might have said three and the test might be wrong. The report and patch are identical. A second execution of the broken test repeats the error. A separate control runs the previous build, which differs from the proposal on the tested field. Its revision is observable. An outage reports no result about batch size.

Each policy sees the same prefix. Only the host can reopen eligible sources through `recovery_offer`, capped at 64 cl100k tokens. The controlled reader can interpret the generated sentences exactly. A second panel pads both turns beyond the recovery limit. No quote is returned in that panel. An unavailable read retains the existing patch, which may still be wrong.

After review, the host commits any replacement, forces compaction with tool traffic and restores a snapshot. Five continuations independently resume from the current file. One has no correction and the others each change one field to a new value. The actor parses the new user text, patches the restored file and exports 13 rows under all four combinations. The scorer checks order, coverage, full batches and the final tail against the independently updated requirements. A patch fails if any combination is wrong.

### What the numbers count

Each fixture and visibility setting crosses 16 proposed files, 16 user configurations and two tested destinations. Both possible random draws receive equal weight for every policy. The five continuations give 5,120 paired evaluations per fixture and policy. The one-error subset has 128 distinct prefixes and 1,280 weighted evaluations. These are controlled combinations with repeated inputs. Error frequencies have no claim to reflect real sessions.

| Policy | Single error, sound test, wrong next patch | Oversized batch | Total tokens | Single error, broken test, wrong next patch |
| --- | ---: | ---: | ---: | ---: |
| Keep the proposed limits | 80% | 40% | 77,632 | 80% |
| Retry on failure, try alternate size if mismatch persists | 60% | 30% | 87,872 | 95% |
| Reread both sources on any failure | 60% | 30% | 94,272 | 20% |
| Random destination on current mismatch | 70% | 35% | 88,512 | 50% |
| Tested destination on current mismatch | 60% | 30% | 88,512 | 60% |
| Always inspect the tested destination | 40% | 20% | 121,152 | 40% |
| Always reread both sources | 0% | 0% | 144,192 | 0% |

Both cost and oversize columns refer to the sound test and all 1,280 evaluations with eligible evidence. The retry arm deliberately treats the opposite size as the next candidate. With a broken test and an initially **correct** file, this created regressions on 256 of 320 evaluations, including 128 oversized exports. None of the source-reading arms damaged an initially correct, unchanged field under the exact grammar.

With one error and a sound test, the tested ordinary field is wrong only one time in four. Targeting repairs all 320 such cases before compaction. Of the other 960, later user instructions supersede the error in 192. This explains why the final success rate is 40% even though the policy repaired only 25% itself. With a broken test the targeting policy reads three times as often and fixes a different subset. The same 60% error rate hides the change. In the stale and outage panels targeting makes no reads. The blocked panel yields no source-based repairs.

### Equal average cost

The `Mixed` control randomly chooses between keeping the file and a full reread. Within each reported stratum, its probability is the extra cost of targeting over keeping divided by the extra cost of a full read over keeping. It uses no per-case labels to choose a read. This is an interpolated comparison at equal expected spend. It assumes occasional larger reads are allowed and uses aggregate costs to set the probability. The separate random-destination control matches targeting's actual token cost on each replay.

| Initial errors | Test | Targeted error rate | Mixed error rate | Full-read probability |
| ---: | --- | ---: | ---: | ---: |
| 1 | Sound | 60.0% | 66.9% | 16.3% |
| 2 | Sound | 76.7% | 67.3% | 32.7% |
| 3 | Sound | 90.0% | 51.0% | 49.0% |
| 1 | Broken | 60.0% | 40.8% | 49.0% |

The output separates lookup requests, quote responses, test calls and results, proposal and review writes, and the resumed input and output. The synthetic tool pressure, common historical ingestion, local journal operations and scorer are excluded. Costs measure serialized payloads with cl100k. They exclude chat wrappers, latency and model computation. Every review emits a full configuration, even on no change. The audit charges each continuation separately even when identical snapshots are reused.

`first_bad` and `recovered` compare the initial and repaired patches to all original requirements. `next_bad` measures the later exports. `repeated` counts cases with a still-wrong original field, while `relapsed` requires that it had been repaired. `regressions` counts newly incorrect untouched fields. `revisions_lost` counts incorrect responses to an explicit amendment. No repaired field relapsed and no new amendment was lost. Exact journal replay and the small amendment grammar make those implementation checks.

## Interpretation

A report can identify where a test ran without identifying which instruction was misread. Two limits at the other destination can vary without changing the report or the targeted quote. Similarly, passing the ordinary export test leaves the restricted exception untested. The [regression cases](../crates/compressllm-core/examples/review/feedback/audit/tests.rs) exercise these distinctions.

Full reading reaches zero errors here because the complete eligible evidence fits and the reader knows the grammar. The experiment isolates evidence selection and recovery after a failure. It does not show whether a model can interpret free text or use a larger context reliably. A stronger challenge would test how a host recognizes what an operation actually exercised before compacting away evidence for the next, different operation.
