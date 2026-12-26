#ifndef CTX_FFI_H
#define CTX_FFI_H

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a CompressLLM synchronous SessionBridge instance. */
typedef struct CtxSessionHandle CtxSessionHandle;

/**
 * Thread safety: calls on one handle from several threads are serialized by an internal
 * mutex. Do not free a handle while another call on it is running. If a call panics inside
 * the library, the handle is poisoned: later calls return {"ok":false,...} until it is freed.
 */

/** Returns the library version as a static string. Do not free it. */
const char *ctx_version(void);

/**
 * Creates a new session handle from a UTF-8 JSON configuration string.
 * The configuration must include "tenant_hex": 64 hex characters of secret key material.
 * Unknown keys and invalid values are rejected. Optional keys: session_tag, max_tokens,
 * safety_margin_tokens, safety_margin_bps, page_token_limit, cache_profile, estimator
 * ("auto", "heuristic", "o200k_base", "cl100k_base"), and the other policy fields listed in the Rust
 * BridgeConfig type.
 * There is no default key, so NULL or a configuration without one fails.
 * Returns NULL on failure. If error_out is not NULL, a failure also stores a message in
 * *error_out, which the caller frees with `ctx_string_free`.
 */
CtxSessionHandle *ctx_session_new(const char *config_json, char **error_out);

/**
 * Executes a JSON BridgeCommand on `handle` and returns a freshly allocated JSON string.
 * The caller MUST free non-NULL returned strings via `ctx_string_free`.
 */
char *ctx_session_exec(CtxSessionHandle *handle, const char *cmd_json);

/** Frees a string returned by `ctx_session_exec` or stored by `ctx_session_new`. Passing NULL is a safe no-op. */
void ctx_string_free(char *s);

/** Frees a session handle created by `ctx_session_new`. Passing NULL is a safe no-op. */
void ctx_session_free(CtxSessionHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* CTX_FFI_H */
