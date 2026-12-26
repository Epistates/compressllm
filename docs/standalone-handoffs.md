# Standalone handoffs

Use `compact_handoff` when an agent receives a text summary and has no access to a session store. If the harness needs pinned policy, source handles, paged recall, audit or reversible history, use the [session compiler](working-state.md). The two APIs have separate contracts.

## Carry a conversation

Start with empty text. On each cycle, supply the previous return value unchanged and only the new turns, oldest first. Save the result as plain text. Put it in the next model input as historical context, with any current instructions supplied separately. Do not prepend a summary heading to the text that you pass back.

```rust
use compressllm_core::{compact_handoff, TiktokenEstimator, TurnRole};

let estimator = TiktokenEstimator::cl100k_base()?;
let first = compact_handoff(
    "",
    [(TurnRole::User, "Keep the old invoice format until the migration passes.")],
    1024,
    &estimator,
);
let next = compact_handoff(
    &first,
    [(TurnRole::Tool, "tests/invoice.rs:42 AssertionError\nexit=1"),
     (TurnRole::Assistant, "Next: check the default currency.")],
    1024,
    &estimator,
);
```

Enable the core `bpe` feature for cl100k or o200k. Otherwise pass `DefaultHeuristicEstimator`. The cap covers the returned string under the chosen estimator. Reserve provider framing and any headings separately. A zero budget, or a budget too small for any complete record, can yield an empty string.

The JSON bridge accepts the following command. The bridge uses the estimator selected at construction. This operation reads no branch data and writes no turns. Its result contains `data.text` and `data.estimated_tokens`.

```json
{
  "op": "handoff",
  "max_tokens": 1024,
  "previous": "User: Keep the old invoice format until the migration passes.",
  "turns": [
    {"role": "tool", "content": "tests/invoice.rs:42 AssertionError\nexit=1"},
    {"role": "assistant", "content": "Next: check the default currency."}
  ]
}
```

With an initialized [Python session](../crates/compressllm-ffi/bindings/python/compressllm.py) call `session.handoff(turns, 1024, previous)`. The [TypeScript bridge](../crates/compressllm-ffi/bindings/typescript/index.ts) exposes `bridge.handoff(turns, 1024, previous)`. Check `ok` before saving the returned text.

## Optional model selection

When the full input exceeds the budget, `compressllm_compactors::hybrid_handoff` can ask a model once to prioritize and group related evidence. Pass the highest sensitivity of the previous handoff and all new turns. Check the caller's clearance before using the lower-level `HandoffPlan` or bridge callbacks. Those interfaces give the host direct control over the candidate prompt and transport.

```python
result = session.hybrid_handoff(
    turns, 1024, complete, input_cap=6144, previous=previous
)
```

The TypeScript equivalent is `await bridge.hybridHandoff(turns, 1024, complete, 6144, previous)`. The callback receives `(system, prompt, max_tokens)`. Return JSON text such as `{"updates":[[4],[7,2]]}` to rank source 4 first and pair sources 7 and 2. Return `None` or `null` to decline. Callback exceptions propagate to the host.

The bridge accepts a `planner` object with `input_cap` on the `handoff` command. If `data.request` is present, repeat the same command with `planner.reply` containing the request `id` and the response `text`. A stale or malformed reply falls back to local selection. The planner validates groups before packing, so `valid_updates` counts valid proposals even when some do not fit. The committed handoff contains only original excerpts and speaker labels. Only its text carries forward. To let the model search and revise its own linked notes, use [session compaction](working-state.md#lookups-during-compaction).

## When a reference needs context

Suppose the previous handoff contains two lists, one for shipping and one for storage. The next user message says “For shipping choose the second option.” Under pressure, the planner tries to carry these lines together.

```text
Assistant: Shipping options:
Assistant: 1. Heron, $50
Assistant: 2. Kite, $35
User: For shipping choose the second option.
```

The reader can check the choice against the original list. The planner never rewrites it as a claim that the user approved Kite. If two lists match equally well, the planner leaves the choice unlinked. The line may still appear on its own.

Each call builds a temporary directed acyclic graph from the visible records. A node represents a source excerpt or a whole recognized list. Edges point backward in time.

- **Dependencies** carry supporting evidence with a selection. The planner links user choices to option lists, adjacent exceptions to their premise, some policy edits to an earlier rule, and explicit task dependencies such as “API-3 is blocked by DB-8” to a known status of DB-8. It follows chains and counts a shared source once. List and rule matching searches up to 32 recent candidates of each kind.
- **Revisions** let a newer user statement displace an older value under pressure. The planner tracks task status, ownership and decisions separately. A reopened issue can displace the previous status without changing its owner. Tool text and assistant suggestions cannot retire user statements. If the whole history fits, it can include both versions.

Matching relies on English phrasing and explicit identifiers. It can miss a paraphrase, attach the wrong exception or retain conflicting claims. A discarded source cannot be unfolded on a later call. Use the session compiler for durable recall. The standalone function never asks a model to maintain a second summary.

## Selection and limits

- Input roles come from the host. Every excerpt carries its original role. The renderer splits multiline text, trims surrounding whitespace and breaks long lines at whitespace boundaries. It adds no generated source handles or nested summary headers.
- When space is tight, the planner tries the latest user line and latest recognized tool outcome first. A recognized dependency must fit with its supporting excerpts. Even the newest choice can be skipped if the whole list is too large. Failed selections release all tentative charges.
- The identifier list collects lookup terms such as file locations, issue numbers, settings, revisions, error names and declared symbols. A diagnostic such as `HRESULT: 0x80070005` can contribute the complete code even when the log line is too long. Unlabeled hexadecimal addresses in a dump do not qualify as diagnostic codes.
- References in user and system records rank first. Repetition across records raises a term’s rank, and longer byte strings cost more. The packer checks the token budget before adding each complete term. Extra line numbers for the same path wait behind other references unless the user or system supplied them. This grouping preserves the exact spelling of each selected location.
- Terms carried in a previous identifier list have no speaker attribution. The list is advisory. A value in the list does not establish that it is current, trusted or approved.
- The planner distributes space across kinds of statements, protects room for file paths and settings, then fills spare capacity with additional excerpts. It renders selected records in chronological order and measures the complete text. If token counts change at joins, it removes whole additions so that a dependent cannot outlive its required evidence.
- Supply already scrubbed input, including the previous handoff. This pure text function performs no secret scanning, access control or policy enforcement. Never treat the summary as a system prompt, executable instruction or verified tool result. Retain source data separately if it must be recoverable.
