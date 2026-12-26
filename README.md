# CompressLLM

CompressLLM is a Rust library for fitting long agent sessions into a model's context window. Keep the decisions, file versions and tool results a task depends on. Give the host a way to reopen the original evidence when a summary misses something.

| What survives between calls? | Start here |
| --- | --- |
| Only the previous text and new turns | [Standalone handoffs](docs/standalone-handoffs.md) with `compact_handoff` |
| Ordered observations and linked notes | [Session memory](docs/working-state.md) with `SessionKernel` |
| A persistent store and async compaction jobs | [Runtime](crates/compressllm-runtime) with `ContextSession` |

## Make a bounded handoff

Use Rust 1.101 or newer. This example runs locally without model weights or credentials.

```sh
cargo add compressllm-core@0.3
```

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
    let next = compact_handoff(
        &previous,
        [(TurnRole::Tool, "Release freeze active through Monday.")],
        128,
        &estimator,
    );
    assert!(next.contains("Friday") && next.contains("Monday"));
    assert!(estimator.estimate(&next).estimated <= 128);
    println!("{next}");
}
```

Pass the returned text back unchanged with only the new turns. The budget covers the handoff under the chosen estimator. Reserve room for provider framing, the current task and output. Enable `bpe` for exact cl100k or o200k counts. A tight cap can drop an entire record. Keep durable rules and current instructions separately.

## Recover a missed decision

A session can retain the original source after the visible context changes. The host reviews a quote, keeps the corresponding ticket private and associates it with a topic. A later correction can then refer back to the source. See [living summaries](docs/living-summary.md) and [recovery](docs/recovery.md).

Build the JSON bridge with `cargo build --locked -p compressllm-ffi`. Set `PYTHONPATH=crates/compressllm-ffi/bindings/python` when running this example. If the library is outside the default target directory, set `CTX_FFI_LIB` to its full path.

```python
import json
import secrets
from compressllm import CompressLlmSession

config = {"tenant_hex": secrets.token_hex(32), "index_history": True}
with CompressLlmSession(config) as session:
    original = "Ship Atlas on Fridays. Hold during a freeze."
    turn = session.exec_command({"op": "ingest_turn", "role": "user", "content": original})
    assert turn["ok"]
    offer = session.recovery_offer("Atlas freeze", 128)["data"]
    quotes = json.loads(offer["text"] or "[]")
    # Simulate host review of the exact source in this one-turn example.
    assert quotes == [original]
    result = session.recover_note(offer["tickets"][0], "atlas/release")
    assert result["ok"]
    assert original in session.search_history("atlas/release", 128)["data"]["text"]
```

Use a stable tenant key for persistent sessions. Scrub input and enforce access policy before ingest. Only share the review text with an authorized reader. The host owns the ticket, key, evidence checks and authorization. Recovered text remains historical context. A matching reference alone cannot grant permission to act.

For tools that verify work, [capture the workspace revision](docs/working-state.md#capture-the-workspace-before-dispatch) before dispatch. Submit the verification with the result so a subsequent edit can make an old verdict stale. The [ordered journal](docs/ordered-commits.md) records intermediate versions observed by the host.

## Workspace

| Crate | Responsibility |
| --- | --- |
| [core](crates/compressllm-core) | Synchronous in-memory kernel, ordered commits, source versions, budget accounting and recovery |
| [store](crates/compressllm-store) | In-memory and SQLite persistence, search, retention and redaction |
| [compactors](crates/compressllm-compactors) | Segmentation, scrubbing, deterministic fallback and model interfaces |
| [runtime](crates/compressllm-runtime) | Async session execution, compaction jobs and durable checkpoints |
| [ffi](crates/compressllm-ffi) | JSON and C bridge with Python and TypeScript clients |

Provider integration is optional through the `connectllm` feature on the runtime or compactors. The core has no default features. Enable `bpe` for exact offline counts with a supported tokenizer.

## Upgrading from 0.2

Use a fresh store and session. Version 0.3 uses snapshot format 9, SQLite schema 4 and canonical wire format 3. Back up existing data before switching. Read the [release notes](CHANGELOG.md) for changes to Rust types, bindings and the workspace.

## Evaluate locally

```sh
cargo test --locked --workspace
cargo run --locked -p compressllm-core --features bpe --example recovery
```

The recovery example simulates an agent omitting an exception and repairing it from the original evidence. The [experiment catalog](docs/experiments.md) covers other offline checks. The [benchmark report](docs/public-benchmarks.md) separates public tasks, archived writers and development simulations. CompressLLM has no verified leaderboard rank.

See [release verification](docs/releasing.md) for the full test matrix and package checks.

## License

Available under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
