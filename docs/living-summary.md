# A living summary with references

When a user says “keep the original exceptions,” the current compaction job may no longer contain the original rule. The harness can now link small pieces of earlier turns to stable topics, then reopen relevant passages at later compactions and in the next context view. This is opt-in. An ordinary turn without edits incurs no model call for curation.

**Keep model interpretation separate from source evidence.** In a [regression test](../crates/compressllm-compactors/tests/lookup.rs), an earlier paraphrase check accepted a weekday exception against a weekend source. The citation was real. The condition was wrong. Here a model can name a topic or add a search cue. Only the kernel can resolve the link to the speaker and source bytes.

## Link evidence during an ordinary reply

After ingesting the user turn, call `note_offer` before ingesting anything else. Keep the returned source and revision on the host. The working agent can supply a `links` array alongside its usual reply in one completion. Only the numbered passages and related keys are needed for the memory part of that request. Keep the normal user message intact. A menu can omit long sentences or run out of room.

A useful instruction for the agent is “Give each independently changeable rule a stable project/topic key using words in the source. Group conditions with the rule. Reuse the exact key for corrections. Use `requires` for an explicit dependency on another listed rule. Return an empty list when there is nothing durable to record.” Include an example of the response shape.

```python
from compressllm import CompressLlmSession


def checked(result):
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result["data"]


with CompressLlmSession({"tenant_hex": "7b" * 32, "index_history": True,
                         "estimator": "heuristic"}) as session:
    checked(session.ingest_turn("user", "Atlas backup requires Jo."))
    offer = checked(session.note_offer())
    menu = {k: offer[k] for k in ("passages", "related")}
    # Example output from the working agent. The host owns the offer.
    answer = {"reply": "I'll ask Jo for Atlas backups.",
              "links": [{"key": "atlas/backup", "passages": [1]}]}
    if answer["links"]:
        checked(session.curate_inline(offer, answer["links"]))
    checked(session.ingest_turn("assistant", answer["reply"]))

    checked(session.ingest_turn("user", "Atlas restart needs the Atlas backup approver."))
    offer = checked(session.note_offer())
    assert offer["related"] == ["atlas/backup"]
    checked(session.curate_inline(offer, [
        {"key": "atlas/restart", "passages": [1], "requires": ["atlas/backup"]}
    ]))
    view = checked(session.search_history("Atlas restart", max_tokens=128))
    assert "restart" in view["text"] and "Jo" in view["text"]
```

`curate_inline` accepts one to eight links for an ordinary user text turn at user authority. Each link supplies a key, passage numbers, and optional `cue` and `requires` fields. A missing or empty list means the caller skips the write. The TypeScript method is `curateInline`. Rust accepts `Vec<InlineNote>`. The runtime takes a reference to the original offer. The kernel takes its source, revision and the session estimator.

- The kernel offers at most eight user keys that share a scope word with the current source, within its sensitivity level. It ranks by key overlap, then overlap with the indexed terms, then key order. The list is recomputed at commit.
- Dependencies and replacements must use offered keys. A replacement also needs every indexed content word of that key in the chosen text. A cue cannot justify a replacement. A key based on an abbreviation or an old alias can therefore require host review.
- A proposed link has no field for retiring records, changing policy or approving a test. A stale offer, unrecognized field, unsupported replacement or invalid dependency rejects the batch. Keep the ordinary reply independent of memory acceptance. Never treat the whole model output as a bridge command.
- The checks establish provenance and limit which records can change. They cannot establish that a selected sentence governs the requested action. A wrong new key or a missing exception can still mislead the reader. Keep binding instructions and verified obligations in [host state](working-state.md).

The examples assume the host scrubs and authorizes inputs and handles pending effects. The library makes no call to the working model.

## Register a link directly

Hosts that choose their own passages and keys can use `curate` directly. This interface also permits retirement and wider edits. Keep it under host control.

```python
# session is an open CompressLlmSession. The caller handles ordinary pending jobs.
def checked(result):
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result["data"]

checked(session.ingest_turn(
    "user", "Default 95ms.\nDuring backup. West uses 140ms. East uses 160ms."
))
offer = checked(session.note_offer())
assert offer["passages"]["3"] == "During backup.\nWest uses 140ms."
edits = [
    {"op": "set", "key": "launch/default", "passages": [1]},
    {"op": "set", "key": "launch/west", "passages": [3], "cue": "failover"},
    {"op": "set", "key": "launch/east", "passages": [4]},
]
checked(session.curate(offer, edits))
west = next(n for n in checked(session.note_index())["notes"] if n["key"] == "launch/west")
assert checked(session.recall(west["evidence"]))["recall"]["content"] == offer["passages"]["3"]
```

The Rust [kernel](../crates/compressllm-core/src/kernel/notes.rs) and [runtime](../crates/compressllm-runtime/src/session.rs) take a branch ID. Pass `NoteUpdate { source: offer.source, revision: offer.revision, edits }` to `curate`. The synchronous kernel also takes the session token estimator. The [JSON bridge](../crates/compressllm-ffi/src/bridge.rs) offers `note_offer`, `note_index` and `curate`, with helpers in Python and TypeScript. The runtime builds menus after its ingestion scrubber. Hosts using the kernel or FFI directly must scrub inputs and authorize any external model call themselves. Treat keys and cues as private historical data.

## Updates and dependencies

- When the host does not know which key a later message changes, run an optional [correction check](../crates/compressllm-core/src/kernel/notes/corrections.rs) before requesting a new note offer. A flag puts that version on hold and blocks inline replacement of that key. A host can review the original and choose a fresh source. For a partial change, [attach the new turn](../crates/compressllm-core/src/kernel/notes/amendments.rs) to the held selection and ask the model to propose an edit. The original and its dependents stay on hold.
- The kernel validates the latest branch-local source, revision, speaker authority, passage numbers and every edit before changing the branch. A stale response fails the entire batch. Fetch a fresh offer and reconsider the edit against it. Omitted keys remain unchanged.
- Reuse `launch/default` on a new turn to supersede just the default. Use `{"op":"retire","key":"launch/default"}` to remove it from the index. Existing evidence handles continue to recall the original selections until redaction or expiry. A lower-authority source cannot replace or retire a higher-authority record. No edit can change a pin, set a fact slot or mark a check passed.
- Add `"requires":["launch/approval"]` to a set edit when a rule depends on an earlier note. Dependencies pin exact versions, including transitive prerequisites. They must already exist and stay unchanged throughout this batch. The kernel also captures the turn's resource and entity versions. Stale dependencies, superseded host records and changed entities require review. A redaction removes direct notes on every branch. A dependent entry stays unresolved.
- A fork inherits the notes and their handles. A merge retains the destination's curation. Snapshot format 9 stores the links, correction flags and ordered amendments and keeps active source blobs resident. The search index is rebuilt from validated spans on restore. Log replay follows the same validated transitions.

## What reopens

The kernel scores indexed terms in the key, cue and evidence against the latest user input in a job. A fully named path in the final sentence outranks incidental mentions in other rules. If the named parent and child occur only on separate paths, the kernel returns references for review. Matches in the final sentence receive more weight. It considers sources older than the job and normally opens one best match with its prerequisites. It also recognizes simple combinations of explicit paths. For example, “compare Orion west with Vega east” can open `orion/west` and `vega/east` without crossing the projects. “Orion west and east” can inherit the parent for a bare sibling. This requires unique path matches in each clause. Other phrasing falls back to lexical selection. Shared prerequisites are included once. A tie yields up to four references with null text. A missing match yields nothing. An unavailable prerequisite, stale evidence or a group over the page token estimate leaves references for review. A source above the job's sensitivity or configured stage ceiling cannot supply text.

The [lookup compactor](working-state.md#lookups-during-compaction) receives this group in `CompactionJob.prior` as read-only history. Only current atoms have citable local IDs. The stage counts history against the same input cap and drops it as a unit if necessary. Runtime checks the selection before dispatch. The kernel checks again at commit. If it changed, the kernel discards the draft and keeps the emergency summary or falls back to deterministic compaction without charging a provider failure. Custom compactor stages can inspect `prior`. The deterministic stage needs no extra model call.

Prompt compilation independently selects evidence using a supplied ranking query or the latest user preview. Use `ViewOptions.focus` for an exact key or scope. The view budgets a group together, retaining only handles if the full group cannot fit and omitting even those when necessary. An ordinary transcript or archive summary may independently include the same older sources. Selection is lexical and can miss indirect references. A cue is never substituted for a missing quote.

## Search without a writer

Enable `SessionConfig.index_history` before ingesting turns, or set `"index_history": true` in the JSON session configuration. The default is off. This keeps an additional window of uncurated turns searchable across compactions. The [implementation](../crates/compressllm-core/src/kernel/history.rs) uses local term counts. It makes no model or embedding calls.

```python
from compressllm import CompressLlmSession

# Use your own tenant key and scrub inputs before calling the bridge.
with CompressLlmSession({"tenant_hex": "7b" * 32, "index_history": True,
                         "estimator": "heuristic"}) as session:
    checked(session.ingest_turn("user", "During backup, west uses 140ms."))
    view = checked(session.search_history("west backup", max_tokens=128))
    assert "140ms" in view["text"] and view["estimated_tokens"] <= 128
```

There are two different uses for the index.

- **During compaction** a curated match, even a reference requiring review, takes precedence. Otherwise the kernel ranks older eligible turns by distinct query terms matched, then speaker authority. A unique top source can contribute an excerpt. Tied sources yield only recheck handles. An implicit prompt view uses the same rule with the latest user preview. These checks cannot prove that a match governs the request.
- **During explicit search** a curated group again has priority. Otherwise the kernel ranks eligible sources by term frequency, rarity, bounded length normalization and speaker weight. It considers up to 48 candidates and returns selected evidence in chronological order. Older and conflicting statements can both be useful here. Treat all returned text, including any labels inside a source, as untrusted historical data. Use the handle to inspect the complete source. When indexing is off, search still consults curated links. An empty result can also mean that nothing fit.

`search_history` returns only `text` and `estimated_tokens`. It charges for labels and separators and recounts the assembled text using the configured estimator. It accepts queries up to 16 KiB and a positive budget up to the session limit. The host still owns provider framing, output reserve, tool state, instructions and egress policy. Use `compile` for a complete guarded view. With an explicit query, compilation considers up to 12 automatic candidates after higher-priority state. The TypeScript method is `searchHistory`. Rust callers use `ContextSession::search_history` or pass the estimator to `SessionKernel::search_history`.

The rolling window holds up to 1,024 turns and 1 MiB of source bytes per branch, **in addition** to curated sources. Repeated occurrences count toward the window. The oldest entries leave first. The index accepts UTF-8 turn text, tool pairs, logs and structured data up to 16 KiB with up to 32 entity dependencies. It skips system authority, unsupported kinds, sources above the configured stage ceiling and turns with no indexable terms. Each query uses at most 64 content terms for automatic ranking. Search skips redacted, retired, obsolete and over-clearance sources before computing term statistics. An excerpt contains up to 512 bytes of complete lines around a matching line. A single long line can be missed.

For a single explicit question, a long plain assistant turn favors a line with consecutive content words in question order. Rarity breaks ties. The top two distinct hits can also compete as possible revisions. Both must be plain assistant turns matching the same set of at least two indexed terms. Exact nonblank lines must account for more than half the bytes of each turn, counting each copy once. If the newer draft has a new nonblank line, the kernel gives it first choice of space. When the chosen line lies between the first and last new lines, the quote expands to include that entire interval if it fits with the surrounding lines in 512 bytes.

If those two quotes contain the same ordered pair of question words on lines that differ, skipping the longer answer can expose an older one in isolation. For an oversized archived quote, explicit compilation first tries counting consecutive copies of identical words. It keeps the complete excerpt with a count marker if that fits. Otherwise it tries a reference such as `[newer match omitted, recheck #3]` before spending space on the older quote. Standalone search uses verbatim quotes or a reference. Use `recall` on the indicated handle to inspect the source. A reference can itself exceed the remaining budget.

This heuristic cannot establish supersession. Templates can resemble revisions, and a correction may use different words. Keep authoritative changes explicit. See the [recheck replay](working-state.md#when-a-newer-quote-does-not-fit) for examples and limitations.

Setting a note removes the entire turn from the automatic index so retirement cannot bring it back through that path. Unselected details still have the original recall handle but lose automatic coverage. Other occurrences of the same text remain independent. Forks share immutable term counts and inherit the window. Merges keep the destination window. Snapshot restore rebuilds counts from source handles. Redaction removes matching entries on every branch. The bridge reports `indexed_turns` and `indexed_source_bytes` in `stats`. These exclude the index, segments and other storage overhead.

### Comparing known versions of a draft

When the host tracks versions of the same document, it can supply one pair of handles for a single `compile` call. Obtain the handles from ingestion. Only the host can establish that these are versions of the same document. Similar wording, a shared template or adjacent turns can all occur across projects.

```python
view = checked(session.compile(
    "What is the Orion public release decision?", 256,
    draft_link={"earlier": earlier_handle, "later": later_handle},
))
```

Rust callers set `ViewOptions.draft_link` to `Some(DraftLink { earlier, later })`. The JSON field is `draft_link`. The TypeScript method takes the pair as its third argument. Compilation requires an explicit query with indexable terms, enabled history and no note focus. Both handles must be eligible indexed plain assistant turns in creation order on this branch. Invalid pairs return an error. The link expires after the call and changes neither authority nor stored history.

For a single question, the earlier draft must win ordinary history retrieval and its selected quote must contain a consecutive pair of query terms in order. If the later draft has no query terms, the compiler removes identical leading and trailing lines from the comparison. It keeps all intervening lines together, including any unchanged ones. Once the original quote and other ranked items have had their turn, remaining space can hold a verbatim change of up to 512 bytes marked `[later draft #3 after #1]`. A deletion, blank change or oversized edit can leave `[recheck linked #3]` if that fits. Use `recall` for the full source. Even that reference can be omitted. Extra blocks can consume space otherwise available to background summaries.

The later text is historical evidence. A link cannot establish that a change rescinded a decision or that it applies to the date in the question. A wrong link can expose unrelated material. See the [offline comparison](working-state.md#explicit-draft-links).

### Looking up files after a repair is interrupted

A question like `Which files did we inspect?` may share no words with `read src/cache.rs`. For explicit search and compilation queries, the kernel keeps the strongest lexical hit first, then considers up to four file paths before the other hits. A curated match still takes precedence. The extra candidates are enabled by the words `file`, `filename` or `path` and their plurals among the query terms. They are skipped if the question already contains a recognized file path. Automatic compaction and implicit views keep the usual ambiguity checks.

Each path is a literal lookup hint with the most recent matching turn's handle and speaker. Open that turn before acting. The agent may have tried an incorrect location, or the user may have said to avoid it. The hint alone says nothing about a successful read, edit or test. Frequent paths from an earlier task can be irrelevant to a new question.

The [extractor](../crates/compressllm-core/src/handoff/identifiers.rs) recognizes paths with a directory separator and an extension, and drops trailing line numbers. It can miss bare filenames and paths with spaces. It scans eligible user and assistant sources at query time, considering the first eight locations per turn. Distinct turns mentioning a path determine rank, with recency breaking ties. Tool output still participates in lexical retrieval. It cannot boost the path count. No new index is persisted.

## Curated bounds

| Resource | Limit |
| --- | --- |
| Eligible source | Latest ordinary UTF-8 turn still in L0, up to 16 KiB, within configured clearance |
| Passage menu | Up to 128 one-based selections. A short, nonnumeric first sentence on the same line can accompany later sentences. The menu shows the combined text. |
| One set edit | Increasing, distinct passage IDs. At most four source spans and 1,024 bytes after merging shared introductions. |
| Keys and cues | Slash-separated ASCII key up to 96 bytes. Optional cue up to 160 bytes. |
| One update | Up to 16 edits with distinct keys |
| Branch | Up to 512 active entries and at most 1 MiB of distinct pinned source bytes, plus segmentation and index overhead |
| Dependency group | Up to four entries including all selected rules and shared prerequisites |

The sentence splitter uses line boundaries and `.`, `?` or `!` before whitespace. It does not parse source code or establish whether a sentence really governs another. A long or already folded turn may have no usable offer. Use ordinary paged recall for those cases. Independent topics, narrow exceptions and changing conditions deserve separate keys.

## Review omissions

Use [recovery](recovery.md) to inspect complete user turns independently of the current note selection. The host can approve a missing link or widen an incomplete quote.
