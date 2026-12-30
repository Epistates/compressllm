# CompressLLM

**Fit an agent session into a token budget and give the agent a way back to the evidence.**

[Crates.io](https://crates.io/crates/compressllm-core) · [Rust API](https://docs.rs/compressllm-core) · [Examples](crates/compressllm-core/examples) · [Benchmarks](docs/public-benchmarks.md) · [Contribute](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

An agent changes a timeout from 30 to 60, runs a failing test, then reverts to 30. The final diff is empty. A useful handoff still tells the next agent what failed. With CompressLLM, a harness can record each edit, link the test to the version it checked and reopen the evidence after compaction.

The Rust core runs synchronously in memory without filesystem or network access. Both examples below run without a model or API key.

## Choose what to keep

| What the host retains | Start with | What you can recover |
| --- | --- | --- |
| Previous handoff and new turns | [`compact_handoff`](docs/standalone-handoffs.md) | Only text carried forward. Dropped details are lost. |
| Ordered observations, source links and notes | [`SessionKernel`](docs/working-state.md) | Retained sources, earlier file versions and the evidence behind a check. |
| A store and async workers | [`ContextSession`](crates/compressllm-runtime/src/session.rs) | Session state across restarts with durable checkpoints and a persistent store. |

## Make a bounded handoff in Rust

| Release | Compatibility |
| --- | --- |
| CompressLLM 0.4.0 | Rust 1.101, Tree-sitter 0.27 |

Rust 1.101 is the minimum supported version. The compactors use Tree-sitter. The core crate runs without it.

In a new binary project, run `cargo add compressllm-core@0.4`, put this in `src/main.rs` and run `cargo run`.

```rust
use compressllm_core::{DefaultHeuristicEstimator, TokenEstimator, TurnRole, compact_handoff};

fn main() {
    let estimator = DefaultHeuristicEstimator;
    let previous = compact_handoff(
        "",
        [(TurnRole::User, "Ship Atlas on Friday unless a freeze is active.")],
        128,
        &estimator,
    );
    let mut log = "Checking status...\n".repeat(100);
    log.push_str("Release freeze active through Monday.");
    let next = compact_handoff(&previous, [(TurnRole::Tool, log.as_str())], 128, &estimator);

    assert!(estimator.estimate(&log).estimated > 128);
    assert!(estimator.estimate(&next).estimated <= 128);
    assert!(next.contains("Friday") && next.contains("Monday"));
    println!("{next}");
}
```

The repeated status lines collapse to a single line in this example.

```text
User: Ship Atlas on Friday unless a freeze is active.
Tool: Checking status...
Tool: Release freeze active through Monday.
```

Pass the previous result back unchanged with only the new turns, oldest first. Under pressure the planner tries to keep related excerpts together, such as a choice and its list of options. Matching relies on explicit identifiers and English phrasing. A tight budget can drop a whole group or return empty text.

The cap covers the returned string under the chosen estimator. For exact counts in a supported encoding, enable the core `bpe` feature and use `TiktokenEstimator::cl100k_base()` or `o200k_base()`. Reserve space separately for message framing, current instructions, tools and the reply.

## Recover a missed rule in Python

A summary might say “Ship Atlas on Fridays” and omit the freeze exception. With history indexing enabled, the host can review the original user turn and link it to a topic. This example uses the [Python wrapper](crates/compressllm-ffi/bindings/python/compressllm.py) from a source checkout.

```sh
cargo build --locked -p compressllm-ffi
export PYTHONPATH="$PWD/crates/compressllm-ffi/bindings/python"
```

The wrapper searches `target/release` before `target/debug`. Set `CTX_FFI_LIB` to the full library path to select a specific build. Use matching versions of the native library and wrapper.

```python
import json
import secrets
from compressllm import CompressLlmSession


def checked(reply):
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply["data"]


config = {"tenant_hex": secrets.token_hex(32), "index_history": True}
with CompressLlmSession(config) as session:
    original = "Ship Atlas on Fridays. Hold during a freeze."
    checked(session.ingest_turn("user", original))
    offer = checked(session.recovery_offer("Atlas freeze", 128))
    quotes = json.loads(offer["text"] or "[]")

    # Simulate host review in this one-turn session.
    if quotes != [original]:
        raise RuntimeError("Expected the complete original rule")
    checked(session.recover_note(offer["tickets"][0], "atlas/release"))
    result = checked(session.search_history("atlas/release", 128))
    assert original in result["text"]
```

[Recovery](docs/recovery.md) offers complete eligible user turns up to 1,024 bytes. The rolling index holds up to 1,024 turns or 1 MiB. Review the quote in context, check later corrections and keep tickets on the host. A branch change can invalidate an offer. Refresh it before retrying.

## Integrate with an agent

- **At intake**, assign trusted roles, enforce access policy and scrub sensitive input. Keep a stable tenant key for persistent sessions. Treat retrieved text as historical data. Keep durable policy and authorization in the host.
- **During work**, [link notes to source passages](docs/living-summary.md). Record [ordered edits](docs/ordered-commits.md) as the host observes them. [Capture the workspace revision](docs/working-state.md#capture-the-workspace-before-dispatch) before dispatching a check so later edits can make its result stale.
- **At compaction**, use the deterministic path or [let a model request more evidence](docs/working-state.md#lookups-during-compaction). The host controls what the model may see and which changes to accept.

| Crate | Responsibility |
| --- | --- |
| [core](crates/compressllm-core) | Handoffs, session state, evidence, versions and budgets. No default features. |
| [store](crates/compressllm-store) | In-memory and SQLite storage, search, retention and redaction. |
| [compactors](crates/compressllm-compactors) | Segmentation, scrubbing, deterministic fallback and optional model adapters. |
| [runtime](crates/compressllm-runtime) | Async jobs, checkpoints and prompt rendering. |
| [ffi](crates/compressllm-ffi) | [C API](crates/compressllm-ffi/include/ctx_ffi.h) and JSON bridge with Python and [TypeScript](crates/compressllm-ffi/bindings/typescript/index.ts) clients. |

The runtime and FFI enable `bpe` by default. Provider integration through `connectllm` is optional on the runtime and compactors.

**Upgrading from 0.2** requires a fresh session and store. Back up the old store and keys together. Versions 0.3 and 0.4 use snapshot 9, SQLite schema 4 and wire format 3. See the [breaking changes](CHANGELOG.md#breaking-changes).

## What the evidence shows

[Compact-Bench E2](docs/public-benchmarks.md#coding-sessions) measures literal recall on 146 public coding sessions. The table shows the mean across sessions at two local cl100k token caps.

| Method | 1,024 tokens | 4,096 tokens |
| --- | ---: | ---: |
| Standalone handoff | 35.83% | 46.75% |
| Recent suffix | 6.04% | 14.28% |
| Identifier index using benchmark patterns | 39.77% | 44.58% |

These sessions are development data. A literal match gives limited evidence about an agent’s ability to finish a repair. CompressLLM has no verified leaderboard rank. The [benchmark report](docs/public-benchmarks.md) separates the library from older experimental writers. The [research catalog](docs/experiments.md) lists studies and their data requirements.

## Develop and verify

[Pick a task or give one to your coding agent](CONTRIBUTING.md). Start with `sh challenges/pins/check.sh` to measure how many complete user requests survive a checkpoint. It needs only the pinned Rust toolchain and a POSIX shell. With AptLLM installed, compare an edit using `aptllm --challenge pins compare --base HEAD`.

[Run Compact-Bench E2](challenges/README.md) with Rust and Python on all 146 public sessions. AptLLM can also compare your uncommitted identifier policy with a Git revision under the same evaluator.

[Prepare Compact-Bench E1](docs/task-preservation.md) to check a candidate on 35 frozen repair histories. You can generate and verify both handoff budgets offline. In a [two-case Qwen4 pilot](docs/task-preservation.md#local-qwen4-pilot), all three arms preserved one already working repair and left the other unresolved.

From a source checkout, run the workspace tests and the self-contained recovery experiment.

```sh
cargo test --locked --workspace
cargo run --locked -p compressllm-core --features bpe --example recovery
```

For changes to compaction, include a regression case, the budget and estimator, and any examples where retention gets worse. See [release verification](docs/releasing.md) for package and binding checks.

## License

Available under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
