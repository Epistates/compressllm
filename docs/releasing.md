# Preparing a release

Use a clean checkout with Rustup, Python 3.11 or newer and Cargo Audit. The workspace selects the release compiler in `rust-toolchain.toml`. The following checks use deterministic fixtures and local code. Cargo may contact the public registry and advisory database. No model or provider key is needed.

1. Compare local tags, remote tags and all five crate versions on crates.io. A missing Git tag does not make a published version reusable. Confirm that the release commit contains no private data or local evaluation caches.
2. Update the shared version and the three internal dependency requirements together in `Cargo.toml`. Refresh the lockfile, document compatibility changes and commit the candidate. Verify the README and license links in each package.
3. Run the checks below from the repository root.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --no-default-features
cargo test --locked --workspace
cargo test --locked --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
cargo audit
python3 -B -m unittest discover -s scripts
python3 -B -m scripts.check_release
cargo publish --dry-run --locked --workspace --all-features
```

The [package check](../scripts/check_release.py) builds all five archives and checks their Git revision, license files, README and binding sources. It compiles the Rust example against the unpacked core and runs the packaged Python wrapper against a freshly built native library. Cargo writes archives under the target directory in `package/`. The publish dry run verifies the coordinated workspace release without uploading it.

4. Review the release commit, tag name and changelog before any public action. Tag the verified commit only after approval. Keep the published source revision, crate versions and Git tag aligned. If the release commit changes, repeat the checks.

The exhaustive 11.8 million subset research test is ignored by the routine Rust suite. The optional cached studies in [the experiment catalog](experiments.md) are separate from the release checks.
