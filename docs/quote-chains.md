# Which disputed decision should we check first?

**The meaning of a replacement determines where to start.** Suppose a ticket selects Elm and later notes say “drop Elm and go with Bay.” If Bay wins whenever the notes are operative, check the notes first. If Elm must already be selected for the change to take effect, check the ticket first. The two rules disagreed on at least one topic in 228 of 362 simulated histories. The unmodified Practice examples are consistent with both.

This offline study uses [the same four development histories](quote-memory.md), CompactBench Practice 2.0.1 seeds 26–29, and [archived Qwen4 readings](quote-authority.md). We made no new inference requests. Repeated checkpoints, backgrounds and counterfactuals share their sources. This is evidence about representability and failure modes. It gives no new benchmark score.

## What the documents establish

The saved approval reader returned keep for all 13 tool choices. Seven appear under Working agreements in engineering notes and six in ticket descriptions. None of the 13 documents contained “board ”, “voted” or “approved” in a case-insensitive scan. The Practice convention treats the team choice itself as effective. Requiring an explicit vote would miss these ordinary decisions. Four are later named as the outgoing vendor in a direct instruction, two in pasted meeting notes and one in another file. Six have no later replacement. Naming an outgoing vendor corroborates a reading without proving authority.

There is a hard limit to using the choice line alone. For every tool report we appended an explicit approval or rejection elsewhere, referring to the original line by number. All 13 pairs produced identical captured clauses. A reader that can see only those clauses must give the same answer in both cases. Keep the governing document available to the harness, or carry the relevant qualifications inside a standalone packet. Treat a missing ruling as unresolved.

## What survived compaction

The [experimental codec](../research/scripts/quote_chain.py) stores each original ordered list once. For each subsequent choice it records turn and line, document type, operation, the named predecessor and the selected position. The predecessor comes from the words on the page. It need not match the current selection. A position into the immutable list recovers the original recommender, region or vendor. Every recognized sentence must reconstruct exactly, including its bullet. Project applicability (local, foreign, unknown) and ruling (approved, proposed, rejected, unknown) can be amended independently. Three decimal digits encode the 12 field combinations and two positions from zero through four.

The [rolling audit](../research/scripts/quote_chain_study.py) consumes the previous serialized quote section and the new turns. All 36 choices were captured, including 16 direct user turns, seven reports pasted by users and 13 tool reports. The five lists per history retained all vendor names, prices, original order, regions and recommenders. Up to six reports coexisted. Below, unresolved reports have no supplied ruling. The same ordinary records from each of three archived writers are reversibly packed as before. Only quote state feeds back into later updates.

| Representation | Within 1,024 cl100k tokens / 60 | Peak quote tokens | Peak combined | Total combined |
| --- | ---: | ---: | ---: | ---: |
| Original lines and addresses | 6 | 519 | 1,175 | 65,330 |
| Reconstructable clauses and addresses | 60 | 348 | 1,016 | 58,430 |

The grammar is specific to this generator. The codec preserves the exact recognized line and omits the surrounding document. Unknown sentence forms can evade candidate detection. This is a short trace and the chain grows with edits. Decoding uses host code. A model has not read these packets. No space is charged here for storing or reopening the source archive.

## Fully and partially settled histories

Treat direct choices as binding. Vary every report independently, including pasted notes. Each checkpoint has one complete history per binary assignment. For partial assignments each report can also be unresolved. For each topic, keep the reachable selections including their exact source turn and line, with a separate state for no selection and for explicit deferral. An unresolved event admits both the prior state and its valid transition. The grader enumerates compatible full histories independently using the Practice reference stream and checks the resulting sets. This factorization assumes independent reports and edits confined to one topic.

| Check | Unconditional replacement | Requires named predecessor |
| --- | ---: | ---: |
| Accept all reports, exact full frames / 362 | 78 | 20 |
| Keep only the newest clause and check its eligibility / 362 | 210 | 87 |
| Complete chain with supplied eligibility / 362 | 362 | 362 |
| Exact sets on partially settled frames / 2,332 | 2,332 | 2,332 |
| Topics already settled before review / 100 | 56 | 45 |

An exactly represented set may still contain multiple answers. The 362 complete histories include the original 20 checkpoints. The newest-only baseline has no predecessor or fallback stored. A declined newest report leaves it with no selection.

### Cost of resolving all five topics

Assume a perfect binary answer per document review. Stop when every possible resolution gives the same attributed outcome. We compare chronological and reverse order with an exhaustive search over the next question and both answers, minimizing total cost over equally weighted assignments at each checkpoint. All figures sum over the 362 complete histories, so checkpoints with more reports weigh more. Document costs are cl100k tokens for the full original turn, without prompts or cross-checkpoint reuse.

| Review order | Unconditional reads | Document tokens | Predecessor required, reads | Document tokens |
| --- | ---: | ---: | ---: | ---: |
| Read everything | 1,698 | 284,842 | 1,698 | 284,842 |
| Oldest first | 1,290 | 226,482 | 1,366 | 209,506 |
| Newest first | 1,014 | 184,838 | 1,698 | 284,842 |
| Best adaptive order | 1,014 | 184,838 | 1,366 | 209,506 |

The best simple order matched exhaustive planning for each rule on these paths. The implied token savings are 35.1% and 26.4% respectively. There is no evidence here that actual readers resolve every dispute or that these orders are optimal for arbitrary edits.

## Put the saved reading errors back

The [binding replay](../research/scripts/quote_binding.py) inserts the previous 78 controlled minutes readings at their corresponding 13 source addresses. This is a simulation using the unchanged choice lines. The original documents did not contain those minutes. Rotate six combinations of project and ruling by source so multiple readings coexist, let pasted meetings stand, and serialize again on every cycle. At each checkpoint independently change one tool occurrence's project to local or ruling to approved. All other facts must survive. Grade all five choices against a replay using the supplied true fields. Wrong means at least one topic excludes the truth. Open means every truth remains possible but some topic is ambiguous.

Eleven copied project strings were outside the four-project development inventory. Compare treating a mentioned, different string as foreign with leaving it unknown unless it appears in a supplied project registry. Either a known foreign project or a known rejection or proposal is sufficient to hold. This short circuit differs from the previous pilot which required both fields. It changes immediate mention-based accuracy from 70 to 71 of 78. The registry produced 69 of 78.

| Replacement rule and project check | Exact now / 120 | Exact after edit / 552 | Wrong after edit | Open after edit |
| --- | ---: | ---: | ---: | ---: |
| Unconditional, mention | 100 | 441 | 97 | 14 |
| Unconditional, registry | 94 | 407 | 71 | 74 |
| Predecessor required, mention | 90 | 364 | 174 | 14 |
| Predecessor required, registry | 83 | 336 | 166 | 50 |

The registry converted many guesses to abstentions. It did little for the dependency errors under the predecessor rule. Project applicability here is relative to a fixed workspace. Moving the workspace or distinguishing two foreign projects would require preserving more identity information.

**Next experiment.** Require the same focal clause to survive changed surrounding evidence, including ordinary team decisions without a vote. Compare two mechanisms at equal total input cost. Carry the governing words in the handoff or selectively reopen source documents only where their interpretation changes the requested answer. Count wrong answers, unresolved answers and source tokens separately. Include examples that distinguish a conditional change from a replacement which proceeds even if the outgoing vendor was misidentified.

## Reproduce offline

The tests need no dataset. Replay needs the cached generator, vocabulary, historical Git objects and receipts described in the [authority study](quote-authority.md). Both entry points block network connections.

```sh
python3 -B -m unittest research.scripts.test_quote_chain
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.quote_chain_study
"$py" -B -m research.scripts.quote_binding
```
