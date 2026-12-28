# How much source structure is worth preserving?

**Keep the grouping when the source already knows it.** In this controlled trial, storing the complete grouping of four records took 3–5 bits per document given known headers. Inferring the grouping later from damaged boundaries left 4,288 of 6,600 views ambiguous. One extra bit reduced that to 3,096. The hard semantic question remains which record the user means.

This follows the [single-rule study](subject-pilot.md). The [offline pilot](../research/scripts/record_pilot.py) measures exact cited evidence. No inference, benchmark data, training or production changes were involved. All ceilings below apply only to the enumerated alternatives.

## Can the request identify a record?

Five new handwritten sheets cover venues, bikes, labs, warehouses and clubs. Each contains two subjects with two fields each. We reverse the order of the four headers, keeping the intervening notes in place. Notes such as “Take a photo.” may apply to either neighboring rule. We deliberately vary the original grouping while keeping the text identical. The grader enumerates every partition with exactly one header per record. The scope trial uses the 50 groupings with two or three lines per record and requests each of the four records.

The host provides the two subject names and two field names. Each header contains one of each. The explicit selector matches the subject in the context and the field in the question, requires a unique matching header, and opens its decoded record. A current assignment can resolve an absent or nonunique subject unless it conflicts with the mentioned names. It cannot supply a missing field. The controls are the previous guarded shortlist and the previous catalog lookup with accurate source blocks and guarded fallback.

| Visible request | Catalog exact | Explicit selector exact | With correct subject | Best possible without assignment |
| --- | ---: | ---: | ---: | ---: |
| Subject and field | 190 | 200 | 200 | 200 |
| Subject paraphrased | 0 | 0 | 200 | 200 |
| Obsolete and current subject | 0 | 0 | 200 | 200 |
| Subject omitted | 0 | 0 | 200 | 100 |
| Field omitted | 100 | 0 | 0 | 100 |
| Both omitted | 0 | 0 | 0 | 50 |

Each row has 200 views. Zeros for the explicit selector and correct assignment are abstentions. The catalog always emits a quote. The unrestricted guarded shortlist had zero exact intervals throughout. On direct requests it covered the entire target in 127 views but always included foreign material in those successes. The cap permits four lines, so a longer passage can easily fail this stricter metric. These numbers cannot be compared directly with earlier support scores.

The right column groups byte-identical requests with the same source, catalogs and grouping. It credits the most frequent exact interval in each group. It measures distinguishability in this panel, including any opportunity to memorize a paraphrase. With both subject and field omitted from the request, four opposing targets share the same input. A selector that must always choose can get at most one of the four right. With an alias or obsolete name there is information a better resolver could use.

An expired assignment reproduced the explicit control on all views. A current wrong assignment caused abstention on all direct requests and selected the wrong rule on all 200 views each for paraphrases, obsolete names and missing subjects. A correct boundary does nothing to resolve a wrong assignment.

## Can the source identify the extent of a rule?

Here the requested header is supplied. The experiment adds 100 groupings containing a one- or four-line record. Each of the 150 groupings gets 11 observations consisting of the intact boundaries, all three erased, one of three erased, or one of three shifted by one line in either direction. These give 6,600 views across ten source texts. This deliberately weights shifts heavily. It estimates no real-world error frequency.

The [solver](../research/scripts/record_bounds.py) builds a layered graph with one layer per header. Edges are possible record intervals. It tracks the line position, total displacement of observed cuts and optionally the parity of the original sum of internal cut positions. A reverse pass discards edges that cannot finish a complete partition. It returns an interval only when every surviving path agrees on that record. No other record needs to be unique. The tests compare all returned sets with independent enumeration.

**The format assumption matters.** For regular records with one erased cut, using only the two neighboring boundaries recovered 336/600. Enforcing a valid full partition yielded 416/600 with 184 abstentions. One exact endpoint check for each abstention recovered the rest. On the 1,200 views with one erased cut and a length exception, the same strict assumption produced 164 incorrect quotes. On the 1,200 regular views with a shifted cut it produced 184 incorrect quotes.

The mixed selector admits one through four lines per record. When all cuts are present it allows at most one line of total displacement. With erasures it assumes the surviving cuts are accurate. Those assumptions match the generator. No selector sees a fault label. The parity variant additionally gets one trusted bit per document recorded before the damage.

| Strategy | Exact | Incorrect | Abstained | Endpoint checks |
| --- | ---: | ---: | ---: | ---: |
| Trust visible cuts, allow 1–4 lines | 2,552 | 1,048 | 3,000 | 0 |
| Mixed | 2,312 | 0 | 4,288 | 0 |
| Mixed plus parity | 3,504 | 0 | 3,096 | 0 |
| Mixed, up to one check | 5,340 | 0 | 1,260 | 4,288 |
| Mixed plus parity, up to one check | 5,636 | 0 | 964 | 3,096 |
| Mixed, up to two checks | 6,600 | 0 | 0 | 5,548 |
| Mixed plus parity, up to two checks | 6,600 | 0 | 0 | 4,060 |
| Original packed boundaries | 6,600 | 0 | 0 | 0 |

The independent grader groups identical observations **across faults and lengths**. With no checks, 2,312 views have a unanimous target, rising to 3,504 with parity. The selectors reach both zero-error ceilings. Forcing a guess on every view raises the respective maximum exact counts to 4,552 and 4,936 at the cost of errors. The additional per-stratum ceilings in the JSON condition on that stratum and can be more optimistic.

Parity helped on intact cuts (0 to 600 exact) and one erasure (904 to 1,496). It left shifted cuts at 1,408/3,600 and full erasure at 0/600. A flipped parity bit caused 1,792 incorrect selections. The check service is simulated and always reports the true start or end of the requested record. It asks for the endpoint that minimizes the largest remaining set of possible intervals. Two perfect endpoint answers directly specify the target, so full recovery with two checks is a cost reference.

## What should we store?

Between headers at lines a and b, the next record can start at any of b − a positions. The pilot packs the three offsets into one integer using those gap sizes as radices. Of the 150 original groupings, 16 used three bits, 24 used four and 110 used five. Each occupied one byte when rounded up. Decoding uses only the ordered header positions and the packed value. This excludes the cost of the text, catalogs, header identification, source identity, revision binding and storage framing.

Flipping each meaningful payload bit once gave 694 trials. Of those, 118 codes were invalid and 60 violated the four-line limit. **516 still decoded to plausible but wrong groupings**, changing 1,416 record intervals. Keep any such metadata together with the exact source revision. A plausible decoding alone cannot establish provenance. The codec is an experimental size baseline.

All intervals reference the original UTF-8 source. We verify the priced citations against it, using the native heuristic guard and a cap equal to the most expensive available one- through four-line quote in each document. Every target must fit. The metric counts exact extent, missing header, foreign material with the header present, incomplete subset or abstention. The separate covered count allows extra material. Endpoint checks and metadata are accounted separately from quote cost.

**Next experiment.** Measure how often a real input format supplies stable boundaries before flattening. Include repeated headings, unmarked prose and qualifications that cross message boundaries. Compare the source's own units against reviewed evidence before treating them as authoritative. For the model study, separate resolvable paraphrases and superseded references from inputs that require new information.

## Reproduce

```sh
cargo build --offline --locked -p compressllm-core --example guard_cost --target-dir target
python3 -B -m research.scripts.record_pilot --runner target/debug/examples/guard_cost
python3 -B -m unittest research.scripts.test_record_pilot
```
