# Do frozen retrieval models help choose revision quotes?

**Keep the deterministic selector.** On cached Practice 26–29, the best observed selector kept 799 of 948 supported groups intact. The learned selector using frozen model scores gained ten groups and lost eighteen. A useful candidate can still receive a low relevance score when the answer depends on a second line, an exception or a prior commitment.

This [local pilot](../research/scripts/semantic_pilot.py) reuses the [joint selection experiment](working-state.md#choosing-the-primary-and-supplementary-passages-together). The host already chose the authorized document and edition. The models see a question and source text. No model chooses permissions, invents evidence or generates an answer. The same 512-byte windows, citation prices, independent blocks and per-view guard caps apply. The scores measure **evidence retention**. Reader accuracy, the quality of the original drafts and end-to-end latency remain unmeasured.

## What was measured

Only 33 question strings occur across four development histories and three cached writers. The 948 groups contain 2,668 views and 1,646 distinct requests. These observations are strongly correlated. Another 648 groups lack complete source support and stay outside this conditional comparison. The reserved data was untouched.

A clean group needs every required line in its primary quote and no annotated conflict anywhere in each view. Only the changed panel has conflict labels. Intact groups must also keep every measured secondary set on its own source. Every ingestion order and applicable edition must pass. The grader checks that the two original controls produce the same blocks as the version replay.

| Choice | Clean / 948 | Intact / 948 | Intact gains / losses vs joint |
| --- | ---: | ---: | ---: |
| Joint lexical control | 819 | 799 | — |
| Guarded lexical control | 818 | 763 | 1 / 37 |
| Highest lexical line | 774 | 754 | 18 / 63 |
| EmbeddingGemma 2 line | 484 | 469 | 15 / 345 |
| Ettin line | 613 | 595 | 32 / 236 |
| Ettin on four EmbeddingGemma lines | 475 | 462 | 18 / 355 |
| Same with lexical guard | 818 | 763 | 1 / 37 |
| Ettin on passages proposed from embedding lines | 630 | 598 | 26 / 227 |
| Ettin on passages proposed from lexical lines | 669 | 643 | 25 / 181 |
| Linear selector with structural and lexical features | 818 | 798 | 9 / 10 |
| Same with frozen model scores | 811 | 791 | 10 / 18 |

For a line choice, require the primary to contain that line and apply the existing joint optimizer within the restricted primary pool. Supplementary passages retain the full eligible pool. The guarded variant falls back to its original choice if the line conflicts with protected rows. Passage reranking compares the original joint plan with up to four anchored plans using the complete primary text. Model scores were precomputed for all lines, so the four-line experiment measures selection quality only.

## Is there anything worth learning?

The [grader](../research/scripts/semantic_grade.py) can use review labels to choose among proposed plans, subject to making **one consistent choice per observable request**. These are upper bounds. Every shortlist includes the original joint plan.

| Extra line proposals | Maximum intact groups |
| --- | ---: |
| Four lexical | 837 |
| Four embedding | 845 |
| Eight lexical | 841 |
| Four lexical plus up to four uncovered lexical lines | 848 |
| Four lexical and four embedding | 859 |

For each row the ceiling stayed the same when the grader also had to preserve all 799 intact groups and all 819 clean primary groups achieved by joint selection. The diversity control starts with four lexical suggestions, then takes the next highest ranked line absent from every primary so far until it adds four or runs out. It was added after inspecting the initial results. These lists have equal maximum sizes and can produce different numbers of unique plans.

The mixed list leaves room for 60 additional intact groups over joint. Lexical diversity alone leaves room for 49. The difference of 11 between maxima does not establish which groups would improve in practice. The earlier unrestricted shared ceiling of 900 allowed all eligible primary and supplementary choices without the new preservation requirement.

Both linear probes use the same deduplicated union of the lexical and embedding shortlists. Each fits on three histories and predicts the fourth, rotating over all four. All writers, budgets and repeated questions for one history stay together. Training uses only paired revision requests to avoid training on the neighboring document from an excluded history. The target is the fraction of primary requirements fully covered by each passage. This deliberately simple target ignores displacement.

The seven features are joint-plan membership, lexical coverage, peak single-line lexical coverage, primary line count, primary cost, previously visible lines in the primary and total cost. The second probe adds the Ettin passage score and the maximum and mean of each model's line scores. Center features and targets within request, scale by training standard deviations and fit ridge regression with mean squared error plus 0.1 times squared weight norm. Ties favor the original plan. Intact counts by history were 312/149/185/153 for joint, 308/152/185/153 for the first probe and 300/153/185/153 for the second.

## What would justify training?

The first useful target is whether switching from the current plan to a proposed plan drops decisive evidence. Give a small cross-encoder the question, the two passages and the lines gained and lost, including neighboring context. Keep citations, grants and budget checks deterministic. Train separate predictions for losing primary support and displacing secondary support. Keep the original plan when uncertain.

Start with fresh paired examples where the same deletion removes an exception in one history and harmless repetition in another. Vary names, order, revisions, attribution and negation. Derive labels from known state transitions, audit a sample by hand and split by scenario family before making variants. Compare against lexical diversity under the same cap. Report gains, losses, conflict exposure and reader answers separately. Require reproducible gains without new primary failures on fresh families before promoting a model. Four reused histories give too little evidence to justify pretraining or to estimate production error rates.

## Reproduction on Apple silicon

Use the cached [version replay prerequisites](working-state.md#routing-current-and-historical-requests) and the same Python 3.13 interpreter. The separate model environment keeps dependencies out of the replay and Rust builds. This test used ONNX Runtime on ARM64 CPU, with four threads. Metal and MLX performance remain untested.

Download these public files under a local model directory, preserving subdirectories. The replay itself expects local files and needs no network.

| Directory | Pinned export | Files |
| --- | --- | --- |
| `gemma` | [EmbeddingGemma 2 Q4](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/daa72c51243991dfcaf9f9137d2c573d8f7790c0) | `tokenizer.json`, `onnx/model_q4.onnx`, `onnx/model_q4.onnx_data` |
| `ettin` | [Ettin 32M ARM64 int8](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1/tree/b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd) | `tokenizer.json`, `onnx/model_qint8_arm64.onnx`, `model.safetensors` in each of `2_Dense`, `3_LayerNorm`, `4_Dense` |

```sh
replay=datasets/compaction-evals/venv/bin/python
envdir=$(mktemp -d)
uv venv --python "$replay" "$envdir/pilot"
uv pip install --python "$envdir/pilot/bin/python" numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.22.2 safetensors==0.8.0
TOKENIZERS_PARALLELISM=false PYTHONPATH="datasets/compaction-evals/drift/src:$envdir/pilot/lib/python3.13/site-packages" \
  "$replay" -B -m research.scripts.semantic_pilot --models /path/to/models \
  --library target/debug/libcompressllm_ffi.dylib --runner target/debug/examples/guard_cost
```

The [scorer](../research/scripts/semantic_scores.py) uses normalized 768-dimensional question-answering embeddings and applies Ettin's CLS scoring head after its transformer export. The run scored 1,126 distinct embedding inputs, 7,954 question-line pairs across cached drafts and 2,400 distinct question-passage pairs. Quantization and the short, tagged drafts limit how far these results generalize.
