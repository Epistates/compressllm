# Can we find a name that the writer missed?

**A receipt for every user turn still leaves a blind spot.** An extractor can report no names, or find one name and miss a second. Even reading every turn without a receipt exposed only 63 of 189 required evidence sets here. An independent index of the words in user turns exposed 180 with an unmarked question and 189 with the intended phrase supplied. The latter used two bytes per word and at most two source requests.

This follows the [alias loss experiment](alias-sources.md). These are controlled omissions inserted into generated Practice histories 26–29. Results measure source availability. No reader was asked to distinguish a nickname from a rejected name, interpret a correction or act on the evidence. All methods were developed on these examples. The [subsequent live Qwen4 checkpoint](inventory-checkpoint.md) measures phrase selection and source reading separately.

## Independent coverage after restart

The [native replay](../crates/compressllm-core/examples/turn_inventory.rs) ingests each edited transcript, forces fallback compaction with tool traffic, restores the kernel and reconstructs the inventory without retaining an extractor's handle list.

- Page through the commit journal. Match user-role, user-authority occurrences to unambiguous original turn handles by creation turn and blob. Repeated content on different turns stays distinct. File edits have commit IDs but do not advance the turn counter. This fixture uses one branch.
- Open one synthetic marker preceding the transcript. Ask for later eligible sources in a specified set with a one-token budget, too small for a complete JSON quote. If the count is zero or equals the set size, the group is settled. Otherwise probe one half and infer the other half's count by subtraction. Repeat only on mixed groups.
- Send eligible occurrence positions to the planner. Fetch each requested quote separately under the original ticket. Reject out-of-scope positions and invalidate a batch if a requested occurrence loses eligibility. A quote exceeding 64 cl100k tokens remains unavailable. Native tests cover file edits, duplicate text, role and authority, clearance, redaction and oversized quotes.

Each placement contained **1,240 user turns, 1,165 eligible**. The other 75 are outside the recoverable inventory. A lack of matches cannot rule out a name in those turns. The marker must survive in the bounded history index. The four openings cost 20 cl100k tokens total per placement. Early placement needed 327 eligibility probes, late placement 321. Those probes returned no text but require kernel scans. The experiment amortizes this work across requests at an unchanged snapshot.

The [word index](../research/scripts/turn_inventory.py) is written from the original synthetic user messages independently of any extraction output. After restart it decodes only eligible rows and rebuilds frequency counts. It stores a two-byte word count followed by one or two fingerprint bytes per word. Across the four histories the two variants encoded 27,572 and 52,664 bytes before eligibility filtering. Eligible rows accounted for 26,519 and 50,708 bytes respectively, against 140,534 UTF-8 bytes of eligible sources. Figures exclude host occurrence metadata, temporary objects and the archive. The experiment assumes intact ordered records and trusted host scope. Fingerprints reveal equality and are unsuitable for privacy protection. Discard derived data when access changes.

## What the study asks

The [replay](../research/scripts/inventory_replay.py) rotates twelve phrases across four treatments. Each treatment has 63 requests, including every single-word substitution for phrases of at least three words.

- A name appeared on a turn with a missing receipt. Another ordinary turn without a name also lost its receipt.
- A turn was acknowledged but the writer missed the name entirely.
- The writer captured another name on the same turn. A subsequent correction repeated the missed phrase. Both occurrences are required.
- A user explicitly denied that the phrase was a nickname. This control has no required positive evidence.

These are simulated writer outcomes. We also inject an assistant echo, repeat the panel with a competing topic in a preceding sentence, and test 48 requests with two words changed so the requested name is absent. We place the same block before and after each original history. Counts across these repetitions are correlated.

Search stays inside each occurrence. One- and two-word phrases require exact word matches. Longer phrases allow one substitution in an equal-length window. At least one endpoint survives, so the search need only verify windows sharing the first or last word. Hash collisions can add candidates and displace a required quote under a cap. The full-word control retains plaintext tokens solely to check this property.

The unmarked control considers every contiguous question span. The weighted control uses a single question clause when punctuation isolates it, scoring matched words by inverse document frequency across eligible turns. The point control considers every span containing the supplied middle word. The boundary controls use supplied endpoints, or move the start one word too far left. Expanding both boundaries by one word restores the true span to the search space. All positional hints are fixture interventions. No model provided them.

## Two source requests per question

A positive request passes when all required occurrences actually arrive. “All inspected” counts requests for which every generated candidate fit, including empty sets. This matters because a grader can recognize a complete answer before a real reader knows it can stop. The token column charges all 252 base requests, including controls, before adding the one-time inventory cost. Figures in each pair are early / late.

| Method | Base complete / 189 | Competing topic / 189 | All inspected / 252 | Base quote tokens |
| --- | ---: | ---: | ---: | ---: |
| Missing receipts, newest first | 10 / 10 | 10 / 10 | 0 / 0 | 4,158 / 4,158 |
| Unmarked overlap, one byte | 157 / 173 | 108 / 116 | 0 / 0 | 7,381 / 7,707 |
| Weighted question clause, one byte | 180 / 180 | 180 / 180 | 0 / 0 | 8,111 / 8,122 |
| Supplied point, one byte | 184 / 188 | 184 / 188 | 8 / 8 | 7,391 / 7,844 |
| Supplied span, one byte | 188 / 189 | 188 / 189 | 244 / 244 | 5,423 / 5,476 |
| Supplied span, two bytes | 189 / 189 | 189 / 189 | 252 / 252 | 5,451 / 5,451 |
| Shifted span, one byte | 34 / 36 | 34 / 36 | 250 / 250 | 1,033 / 1,008 |
| Expanded shifted span, one byte | 183 / 188 | 183 / 188 | 215 / 215 | 5,660 / 5,716 |
| Expanded shifted span, two bytes and weighting | 188 / 188 | 188 / 188 | 236 / 236 | 5,717 / 5,717 |

**Checking every proposed candidate can still miss the evidence.** The shifted span yielded an empty list on 153 positive requests in each placement. Expansion removed these empty misses. With four requests, the expanded two-byte method reached 189 in both placements at 5,990 quote tokens. It still left some candidates unreviewed on 16 requests. Its changes to both precision and weighting prevent attributing the gain to one factor alone.

On the 48 absent controls the two-byte supplied and expanded methods required no reads. The one-byte supplied method requested two quotes for one control. The unmarked and point controls proposed reads on all 48. Every explicit denial also matched the intended phrase. Fetching a matching turn alone cannot establish a binding. The benchmark charges whole returned JSON quotes per logical request even when the native host batches identical reads. It does not measure semantic accuracy or production latency.

**Follow-up.** The [live checkpoint](inventory-checkpoint.md) tests reference selection without historical answers. Corrections that omit the original wording still need a separate test. Keep uninspected candidates and unavailable sources explicit. A broad search that ranks useful quotes highly still has no proof of absence.

## Reproduce offline

Use the existing [development suite](working-state.md#routing-current-and-historical-requests) for the replay. The unit tests require no dataset.

```sh
cargo build --locked --offline -p compressllm-core --features bpe --example turn_inventory --target-dir target
cargo test --locked --offline -p compressllm-core --features bpe --example turn_inventory --example alias_reads --test recovery
python3 -B -m unittest research.scripts.test_turn_inventory
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
datasets/compaction-evals/venv/bin/python -B -m research.scripts.inventory_replay --runner target/debug/examples/turn_inventory
datasets/compaction-evals/venv/bin/python -B -m research.scripts.inventory_replay --runner target/debug/examples/turn_inventory --early
```
