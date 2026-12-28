# When is reopening an alias worth the read?

**Reopen a source when it can rule out a false warning.** In the [previous experiment](alias-memory.md), a remembered nickname could have a different meaning today. Seeing the old name again cannot settle that ambiguity. A source can still establish that the remembered phrase was different enough to dismiss the warning.

On four synthetic panels a seven-byte index entry per occurrence reached the same direct coverage as checking every full name, without reading any quotes. In a separate length sweep, source reads helped with names longer than eight words. A missing entry at write time remained the most damaging fault.

## What the host keeps

The [offline index](../research/scripts/alias_lookup.py) assumes a host-owned, ordered list of eligible occurrences at one branch revision. Each entry contains a length byte and small fingerprints. It stores no target. The original semantic control proposes the project and rule. A warning reopens every rule on the proposed projects. We skip the entire check if that widening cannot change the set.

We use the same case-folded word tokens as the previous study. One or two words require an exact match. For three or more, any equal-length window differing by at most one word triggers a warning. This is a controlled fault model. It does not infer synonyms, word reordering or intent.

1. Divide the name into interleaved parts. For example, three parts group words 1 and 4, words 2 and 5, and words 3 and 6. A single substitution changes at most one fingerprint. Two differing parts therefore rule out that window. Fingerprint collisions may hide differences.
2. If all fingerprints agree, or only a single-word part differs, retain the warning. If the only differing part contains several words, mark that source for inspection. Any window requiring a warning takes precedence over possible dismissals.
3. Clear the warning only when every marked source fits the read limit and each complete quote rules out a match against the full question. Missing records, ineligible quotes and mismatched revisions leave the rule open. Unknown lengths, including names longer than 255 words, require inspection.

The four-byte control uses up to three one-byte parts. The seven-byte fixed control uses up to six. The packed variant divides 48 bits as evenly as possible among up to eight parts. A three-word name gets 16 bits per word, an eight-word name gets six. All variants scan the entries for each question. Space grows with the inventory. At 64–66 names the packed data costs 448–462 bytes, excluding host handles and revision metadata. At 74 names it already exceeds the fixed 513-byte filter.

## Results

The [replay](../research/scripts/alias_sources.py) uses the original, stress and single-word alteration panels unchanged. A fourth panel crosses the two stress projects and four rules with six- and seven-word descriptions. One changed word admits all four rules. Two changed words explicitly denote an unrelated name. Two-record controls include a second possible match in both source orders. There are 214 distinct inputs and 412 labeled views in this panel. The labels impose the matching contract by design.

Each cell counts mean correct direct decisions over eight sets of 64 unrelated names. Every row below had zero wrong singletons and zero excluded target views. Budgets count additional source quotes per question.

| Warning policy | Original / 420 | Stress / 232 | Altered / 364 | Neighbors / 412 |
| --- | ---: | ---: | ---: | ---: |
| Masked Bloom filter, 513 bytes | 155.25 | 95.25 | 23.25 | 131.75 |
| Four bytes, no reads | 153.25 | 94.75 | 23.625 | 104 |
| Four bytes, one read | 154 | 95.875 | 23.625 | 130 |
| Four bytes, two reads | 154 | 95.875 | 23.625 | 146 |
| Seven bytes fixed, no reads | 155 | 96 | 24 | 146 |
| Seven bytes fixed, two reads | 155 | 96 | 24 | 148 |
| Seven bytes packed, no reads | 160 | 96 | 24 | 148 |

The packed version needed 280, 136, 340 and 264 simulated field clarifications respectively. These assume truthful replies. It saved 23 extra checks in total against the prior filter across 1,428 views. This gain comes from fewer false warnings. All 40 original checks involving recorded, meaningful descriptions remain open. The wider packing was developed on these examples. These results provide no independent estimate of natural-language accuracy.

### Source cost

The [Rust reader](../crates/compressllm-core/examples/alias_reads.rs) ingests a marker and synthetic user turns of the form `Nickname: …`. It forces fallback compaction and restores a snapshot. The host obtains a recovery ticket for the marker, then calls `recovery_after_in` for individual requested handles at that revision. The experiment checks returned IDs and quote text. Native tests exercise duplicate occurrences, fork isolation, stale tickets, redaction and an insufficient budget.

Each opening and quote has its own 64 cl100k token limit, including JSON. We batch identical archives for execution and charge logical reads per labeled view, stopping at the first confirmed warning. Counts exclude host indexing, storage, kernel candidate scans and user time. The script simulates the identity of the index revision separately from the Rust ticket checks. No new index is persisted by the runtime.

- On the neighbor panel, two reads with the four-byte index saved 42 checks over the same index without reads. That cost 306 openings, 354 quote requests and 5,474 tokens, about 130 tokens per avoided check. The fixed seven-byte control saved two at 306 tokens total. Packing eliminated both needs here.
- On altered names, the four-byte variant spent 3,080 tokens on 200 openings and 200 source reads without saving a check. The old names were genuinely close enough to warrant caution.
- In a separate sweep we changed every one- and two-word position in a fixed name. At 24 words, the packed index dismissed 231 of 276 two-change cases. Reading sources dismissed the remaining 45. Across both one- and two-change cases this cost 68 openings and 68 quote attempts totaling 3,944 tokens. All 24 one-change warnings remained. At 36 words the source exceeded the cap. Only 566 of 630 two-change cases cleared. No one-change warning was dismissed at any tested length.

## What if an entry vanishes?

We removed the last record from each index, including a background name when no alias was in the request. With an intact slot list and a missing fingerprint, one native read recovered the intact results. On the original panel this required 240 openings and 240 source requests totaling 7,512 tokens. If the index is short and the lost position unknown, a trusted count detects the mismatch but leaves all affected rules open.

An alternative uses a trusted **11-byte checkpoint** taken before eviction. It holds a four-byte count and the bytewise XOR of all seven-byte records. If exactly one record disappears and all others remain intact, XOR with the surviving entries recovers the missing fingerprint. Its position is unknown. We use it only for order-independent warning membership, never to select a handle. This reproduced the intact packed results on all four panels with zero source reads. Tests remove each position, include duplicate entries, reverse survivors and reject branch or revision changes and multiple losses.

If the host silently omits the record before creating either inventory, the original panel misleadingly improves to 200 correct. The other three panels produce **48, 204 and 174 wrong decisions**. The checkpoint cannot detect that omission. It also assumes accidental single loss, intact survivors and a trusted revision. It offers no authentication. Invalidate derived metadata on changes to access or retention, including redaction.

The [independent turn inventory](turn-inventory.md) tests whether the journal and original user words can expose missed names, including edits and revoked sources.

## Reproduce offline

```sh
cargo build --locked --offline -p compressllm-core --features bpe --example alias_reads --target-dir target
cargo test --locked --offline -p compressllm-core --features bpe --example alias_reads --test recovery
python3 -B -m unittest research.scripts.test_alias_lookup research.scripts.test_project_resolve
python3 -B -m research.scripts.alias_sources --runner target/debug/examples/alias_reads
python3 -B -m research.scripts.alias_sources --runner target/debug/examples/alias_reads --lengths
```
