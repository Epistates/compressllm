use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;

use crate::bridge::{BridgeResponse, SessionBridge};

/// Opaque heap-allocated CompressLLM session handle exposed across the C ABI.
///
/// The bridge sits behind a mutex, so calls from several threads on one handle are safe and run
/// one at a time. A panic inside a call poisons the mutex: every later call on that handle
/// returns an error until the host frees it and creates a new one.
pub struct CtxSessionHandle {
    bridge: Mutex<SessionBridge>,
}

const POISONED_MESSAGE: &str =
    "session handle is unusable after an internal panic; free it and create a new one";

fn cstring_from_json(json: String) -> *mut c_char {
    let sanitized = json.replace('\0', "\\u0000");
    match CString::new(sanitized) {
        Ok(cs) => cs.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

fn json_error_ptr(msg: &str) -> *mut c_char {
    let resp = BridgeResponse::failure(msg);
    let json = serde_json::to_string(&resp)
        .unwrap_or_else(|_| r#"{"ok":false,"error":"internal error"}"#.to_owned());
    cstring_from_json(json)
}

/// Runs `f` against the locked bridge, converting a panic or a poisoned lock to an error string.
fn run_locked(
    handle: &CtxSessionHandle,
    f: impl FnOnce(&mut SessionBridge) -> String,
) -> *mut c_char {
    let res = panic::catch_unwind(AssertUnwindSafe(|| match handle.bridge.lock() {
        Ok(mut bridge) => cstring_from_json(f(&mut bridge)),
        Err(_) => json_error_ptr(POISONED_MESSAGE),
    }));
    match res {
        Ok(ptr) => ptr,
        // The guard was dropped during unwinding, which poisoned the mutex.
        Err(_) => json_error_ptr("internal panic; the session handle is now unusable"),
    }
}

/// Writes `msg` to `*error_out` when `error_out` is non-NULL.
fn set_error(error_out: *mut *mut c_char, msg: &str) {
    if !error_out.is_null() {
        let sanitized = msg.replace('\0', " ");
        if let Ok(cs) = CString::new(sanitized) {
            // SAFETY: caller guarantees a non-NULL `error_out` is a valid, writable pointer.
            unsafe { *error_out = cs.into_raw() };
        }
    }
}

/// Returns the library version as a static NUL-terminated string. Do not free it.
#[unsafe(no_mangle)]
pub extern "C" fn ctx_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Allocates a new `CtxSessionHandle` configured by `config_json` (UTF-8 JSON or NULL for defaults).
///
/// Returns NULL if `config_json` is invalid UTF-8, invalid JSON, or if initialization panics.
/// When `error_out` is non-NULL, a NULL return also stores a message in `*error_out`; free it
/// with [`ctx_string_free`]. On success `*error_out` is left untouched.
///
/// # Safety
/// If `config_json` is non-NULL, it must point to a valid NUL-terminated C string. If `error_out`
/// is non-NULL it must point to a writable `char *`.
/// The returned non-NULL pointer must later be freed with [`ctx_session_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ctx_session_new(
    config_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut CtxSessionHandle {
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let cfg_opt = if config_json.is_null() {
            None
        } else {
            // SAFETY: caller guarantees `config_json` is a valid NUL-terminated C string when non-NULL.
            let cstr = unsafe { CStr::from_ptr(config_json) };
            match cstr.to_str() {
                Ok(s) => Some(s),
                Err(_) => {
                    set_error(error_out, "config JSON is not valid UTF-8");
                    return std::ptr::null_mut();
                }
            }
        };

        match SessionBridge::from_config_json(cfg_opt) {
            Ok(bridge) => Box::into_raw(Box::new(CtxSessionHandle {
                bridge: Mutex::new(bridge),
            })),
            Err(msg) => {
                set_error(error_out, &msg);
                std::ptr::null_mut()
            }
        }
    }));

    res.unwrap_or_else(|_| {
        set_error(error_out, "internal panic while creating the session");
        std::ptr::null_mut()
    })
}

/// Executes a JSON `BridgeCommand` against `handle` and returns a freshly allocated JSON C string.
///
/// The caller owns the returned string and must free it with [`ctx_string_free`].
///
/// Thread safety: calls on one handle from several threads are serialized by an internal mutex.
/// Freeing the handle while another call on it is running is not allowed.
///
/// # Safety
/// `handle` must either be NULL or a valid pointer previously returned by [`ctx_session_new`] and not yet freed,
/// and must not be freed during this call. If `cmd_json` is non-NULL, it must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ctx_session_exec(
    handle: *mut CtxSessionHandle,
    cmd_json: *const c_char,
) -> *mut c_char {
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return json_error_ptr("null session handle");
        }
        if cmd_json.is_null() {
            return json_error_ptr("null command JSON pointer");
        }

        // SAFETY: checked non-NULL above; caller guarantees valid NUL-terminated C string.
        let cmd_cstr = unsafe { CStr::from_ptr(cmd_json) };
        let cmd_str = match cmd_cstr.to_str() {
            Ok(s) => s,
            Err(_) => return json_error_ptr("command JSON is not valid UTF-8"),
        };

        // SAFETY: caller guarantees `handle` stays valid for this call; the bridge is behind a mutex.
        let handle_ref = unsafe { &*handle };
        run_locked(handle_ref, |bridge| bridge.execute_json(cmd_str))
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => json_error_ptr("panic inside ctx_session_exec"),
    }
}

/// Frees a C string previously returned by [`ctx_session_exec`] or stored by [`ctx_session_new`].
/// Passing NULL is a safe no-op.
///
/// # Safety
/// `s` must be NULL or a pointer previously returned by this library and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ctx_string_free(s: *mut c_char) {
    if !s.is_null() {
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `s` was created by `CString::into_raw` and is non-NULL.
            unsafe {
                drop(CString::from_raw(s));
            }
        }));
    }
}

/// Frees a `CtxSessionHandle` previously returned by [`ctx_session_new`]. Passing NULL is a safe no-op.
///
/// # Safety
/// `handle` must be NULL or a pointer previously returned by [`ctx_session_new`] and not yet freed,
/// and no other call may be using it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ctx_session_free(handle: *mut CtxSessionHandle) {
    if !handle.is_null() {
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `handle` was created by `Box::into_raw` and is non-NULL.
            unsafe {
                drop(Box::from_raw(handle));
            }
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handle() -> CtxSessionHandle {
        CtxSessionHandle {
            bridge: Mutex::new(
                SessionBridge::from_config_json(Some(&format!(
                    r#"{{"tenant_hex":"{}"}}"#,
                    "7".repeat(64)
                )))
                .unwrap(),
            ),
        }
    }

    fn take(ptr: *mut c_char) -> serde_json::Value {
        assert!(!ptr.is_null());
        // SAFETY: `ptr` came from `CString::into_raw` in this module.
        let s = unsafe { CString::from_raw(ptr) };
        serde_json::from_str(s.to_str().unwrap()).unwrap()
    }

    #[test]
    fn a_panic_poisons_the_handle_and_later_calls_fail_cleanly() {
        let h = handle();
        let first = take(run_locked(&h, |_| panic!("boom")));
        assert_eq!(first["ok"], false);

        let later = take(run_locked(&h, |b| b.execute_json(r#"{"op":"stats"}"#)));
        assert_eq!(later["ok"], false);
        assert!(later["error"].as_str().unwrap().contains("unusable"));
    }

    #[test]
    fn version_is_the_crate_version() {
        // SAFETY: `ctx_version` returns a static NUL-terminated string.
        let v = unsafe { CStr::from_ptr(ctx_version()) };
        assert_eq!(v.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
    }
}
