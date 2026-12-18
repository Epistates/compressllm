//! The binary refuses bad policy flags before it starts serving.

use std::process::{Command, Stdio};

fn run(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_compressllm-mcp"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn compressllm-mcp");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn a_bad_flag_value_is_refused_with_the_flag_named() {
    let (ok, err) = run(&["--estimator", "gpt9"]);
    assert!(!ok);
    assert!(err.contains("--estimator") && err.contains("gpt9"), "{err}");

    let (ok, err) = run(&["--mode", "9"]);
    assert!(!ok);
    assert!(err.contains("--mode"), "{err}");

    let (ok, err) = run(&["--gc-grace-secs"]);
    assert!(!ok);
    assert!(err.contains("needs a value"), "{err}");
}

#[test]
fn a_bad_combination_is_refused_before_serving() {
    let (ok, err) = run(&[
        "--snapshot-floor-bytes",
        "9000",
        "--snapshot-ceiling-bytes",
        "100",
    ]);
    assert!(!ok);
    assert!(err.contains("snapshot_floor_bytes"), "{err}");
}

#[test]
fn good_flags_start_and_exit_cleanly_on_empty_stdin() {
    let (ok, err) = run(&[
        "--estimator",
        "heuristic",
        "--snapshot-log-fraction-bps",
        "2500",
        "--checkpoint-every-turns",
        "10",
    ]);
    assert!(ok, "{err}");
}
