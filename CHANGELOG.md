# Changelog

## 0.3.0 (2026-12-26)

CompressLLM 0.3 adds source-backed recovery for agent sessions and bounded handoffs for hosts that retain only text.

### Highlights

- Index observations by source. Review missing passages and repair a topic with a host-held ticket. See [living summaries](docs/living-summary.md).
- Track file versions and verify work against the workspace revision captured before dispatch. See [ordered commits](docs/ordered-commits.md).
- Build a text handoff from the previous handoff and new turns. Choose a deterministic path or supply a host planner. See [standalone handoffs](docs/standalone-handoffs.md).

### Breaking changes

- Use a new session and a separate store path. Back up the 0.2 store and keys together if you need to reopen it with the old software. This release provides no in-place migration. The target formats are snapshot 9, SQLite schema 4 and canonical wire 3.
- Build with Rust 1.101 or later. SmallVec 2 changes public types such as `SmallVec<[EntityId; 4]>` to `SmallVec<EntityId, 4>`. Construct them with `SmallVec::from([entity])`.
- Optional provider integrations now use ConnectLLM 0.4. Update the provider dependency alongside the runtime if your host passes its types directly.
- Rebuild the native library and use the matching C header and language wrappers. Check `ctx_version()` before loading a saved configuration.
- The coordinated release covers core, store, compactors, runtime and FFI. The earlier MCP server and benchmark driver are outside this workspace.

The experiments under `scripts/` are research tools. The conditional quote simulation does not run inside the library.
