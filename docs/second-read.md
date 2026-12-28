# What does a second reading fix?

**Separate the question of who a statement governs from the decision to apply it.** Asking local Qwen4 to ignore other projects still imported 16 of 18 renamed rules. Asking it to copy the governed project without revealing the active workspace identified both names correctly for all 18 pairs. Adding another name for comparison exposed a false local attribution.

These are development diagnostics on the [101 previously annotated tickets](obligations.md) in CompactBench Practice 26–29. We scored addresses and coarse actions. No new summary was packed, no downstream reader was scored and no reserved history was used.

## Identical evidence, different instructions

The [first study](../research/scripts/second_read.py) sent all 619 bullets in 19 nonempty arrival cycles. Each prompt included the project and numbered text. It contained no benchmark questions, labels, prior handoff or earlier model verdict. We mapped each returned ID back to its ticket address. A target needs the right address and class. The 593 controls include decisions and tasks useful for other purposes. They count as extra flags for this specific index.

| Pass | Correct / 26 | Wrong kind | Missing | Extra flags / 593 | Scope correct / 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct rule index | 19 | 5 | 2 | 33 | 0 |
| Fresh call with identical request | 19 | 4 | 3 | 31 | 0 |
| Ask what forgetting a line would break | 18 | 4 | 4 | 23 | 1 |
| Reclassify direct nominations | 20 | 1 | 5 | 7 | 3 |

The direct pass classified all nine standing rules, four limits and six complete withdrawals correctly. Its two silent omissions were an extension of a read-only window and the release of one component. Neither fresh call recovered either omission. The exact repeat got the same 19 targets right, even though some outputs changed at temperature zero. The alternative framing corrected one scope classification and lost two previously correct results. Requiring the direct and alternative answers to agree retained 17 correct and 13 extra flags. Even a grader picking whichever answer was right could reach only 20.

The source-only pass did find evidence absent from the [older handoffs](obligations.md). It correctly classified 10/11 silent Grounded gaps and 7/8 silent Windowed gaps, plus both stale withdrawals for each. These overlap across writers. Classifying a line does not establish which old record to change, preserve its qualifiers or ensure the reader will act on it.

### A check on the nominated lines

After seeing the direct results, we tried an [explicit action per line](../research/scripts/second_check.py). The model received the 57 direct nominations without their initial verdicts. For each one it had to choose no change, abolish a rule, set coverage, set a bound or require conduct. The grader still counts both lines missed at nomination.

This check removed 26 of 33 extra flags, recovered three scope classifications and lost one standing rule and one limit. It cost 5,248 more input and 436 more output tokens on top of the direct pass (15,829 input and 590 output). Filtering candidates is much cheaper here than repeating the whole read. The second prompt and reduced evidence changed together. We cannot attribute the difference to either alone.

## Who owns the rule?

We changed each explicit mention of the workspace in the input bullets to Juniper, leaving the requested workspace unchanged. Eighteen target lines changed. Every one was nominated by the original direct pass. The strict paired check requires the original class on the local line and no imported rule on its renamed twin. Unnamed lines cannot answer this test.

| Method | Foreign rules selected / 18 | Pairs passed / 18 |
| --- | ---: | ---: |
| Direct | 16 | 2 |
| Alternative framing | 17 | 1 |
| Explicit action on the same nominations | 15 | 0 |

For the [ownership follow-up](../research/scripts/ticket_owner.py), we mixed lines from different projects and variants in batches of at most ten, with one variant per source per request. The model saw no active workspace, action, name catalog or answer options. It returned a verbatim project name or an empty string. The host checked for an exact occurrence and the grader required both correct names. All six nominated targets with no explicit name received an empty string. Two unnamed targets never reached this stage.

We added a parenthetical comparison with the other project before or after each explicitly named line. Both worlds now mention both projects. The simple first and last controls get the two project names from the grader. The last column also requires the correct local action from the prior check, reused across wordings.

| Wording | First name / 18 | Last name / 18 | Copied owner / 18 | Owner and action / 18 |
| --- | ---: | ---: | ---: | ---: |
| Single project | 18 | 18 | 18 | 15 |
| Comparison first | 0 | 18 | 16 | 13 |
| Comparison last | 18 | 0 | 17 | 15 |
| Every wording for the same pair | 0 | 0 | 15 | 13 |

On one foreign payload correction, the comparison named Granite and the rule named Juniper. Qwen4 returned Granite. That name was present verbatim. A substring check alone cannot prevent a wrong assignment. With the direct class instead of the additional action check, 14/18 passed all wordings. Those direct classifications also came with 33 extra flags across the original panel.

These swaps and comparisons are synthetic. A parser given the comparison template could strip it and solve these name pairs. This test provides no guarantee for unseen comparisons, implicit ownership or mixed authority. A host with trusted workspace metadata should retain it. For ambiguous prose, keep source attribution separate from authorization. The next test should vary ownership and action together, including unnamed rules and corrections, before allowing inferred changes to replace existing state.

The [offline follow-up](ticket-context.md) examined the other side of the name swaps. Both previously missed rules appeared on tickets whose own bullets stayed fixed while neighboring tickets changed. The follow-up also measures how packet boundaries affect the cost of corrections.

## Reproduce

The three runs used four-bit MLX `qwen/qwen4-35b-a3b` through local LM Studio with reasoning disabled, temperature zero, a strict JSON schema and up to 256 output tokens. All 158 responses passed structural checks. LM Studio reported 101,775 input and 5,515 output tokens including synthetic controls. The two follow-ups are exploratory and share the original development labels.

| Study | Requests | Input | Output | Manifest prefix | Receipt checkpoint |
| --- | ---: | ---: | ---: | --- | --- |
| First readings and swaps | 93 | 79,420 | 2,553 | `de693ef4f47f` | `bb5878325c2b` |
| Action check and swaps | 36 | 10,066 | 820 | `7776f71cc294` | `ea6f439f5128` |
| Project extraction | 29 | 12,289 | 2,142 | `fddfffd92d00` | `8238a41224fe` |

Run from the repository root in the [cached environment](gaps.md#reproduce). Without `--run` the scripts block network connections and replay local receipts from `datasets/compaction-evals/results/futures`. Only `--run` enables missing requests to LM Studio on loopback. Follow-ups require the pinned earlier answers. A changed nomination set needs a separate experiment. Raw responses stay local.

```sh
export PYTHONPATH=datasets/compaction-evals/drift/src
python=datasets/compaction-evals/venv/bin/python
"$python" -B -m unittest research.scripts.test_second_read
"$python" -B -m research.scripts.second_read
"$python" -B -m research.scripts.second_check
"$python" -B -m research.scripts.ticket_owner
```
