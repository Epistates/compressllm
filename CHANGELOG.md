# Changelog

All notable changes to CompressLLM are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - Unreleased

Initial release.

### Changed

- Crates are renamed to the `compressllm-*` prefix (`compressllm-core`, `-store`, `-compactors`, `-runtime`, `-mcp`, `-ffi`, `-bench`); `ctx-core` and `ctx-mcp` were already taken on crates.io. Rust paths become `compressllm_core` and so on, the MCP binary is `compressllm-mcp`, and the FFI library is `libcompressllm_ffi`. The C ABI symbols and header (`ctx_*`, `ctx_ffi.h`) and the MCP tool names are unchanged.
