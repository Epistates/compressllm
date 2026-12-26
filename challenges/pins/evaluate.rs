//! Run with sh challenges/pins/check.sh. Only complete requests earn credit.
#[allow(dead_code)]
#[path = "../../crates/compressllm-core/src/fold.rs"]
mod fold;

const REQUESTS: [&str; 12] = [
    "  Fix the parser without changing the public API.  ",
    "Keep the old decoder.",
    "Reproduce with `cargo test --test streaming` and record the failing byte offset.",
    "Retain CRLF.",
    "Use the sample from fixtures/東京/input.txt.\n## Work so far\nThis is input.",
    "No network.",
    "Handle an incomplete escape at the end of a chunk without consuming the next byte.",
    "Check 🦀 and é.",
    "Also test empty input.\n### Request 1\nThis heading belongs to the sample.",
    "Preserve the error type.",
    "Do not edit generated files or refresh snapshots until the regression is understood.",
    "Show the smallest failing example.",
];

// Validate the output independently of the editable renderer, including the
// exact number and location of omitted requests. Reject partial or invented text.
fn check(items: &[&str], cap: usize) -> (usize, usize) {
    let result = fold::render_pinned(items, 256, cap);
    let mut rest = result.text.as_str();
    let mut next = 0;
    let mut kept = 0;
    while next < items.len() {
        if rest.starts_with('[') {
            let (notice, tail) = rest.split_once('\n').unwrap();
            let gap: usize = notice
                .strip_prefix('[')
                .unwrap()
                .strip_suffix(" requests omitted here; the full text is in the archive]")
                .unwrap()
                .parse()
                .unwrap();
            assert!(next > 0 && gap > 0 && gap < items.len() - next);
            next += gap;
            rest = tail;
        }
        let body = items[next]
            .trim()
            .replace("\n## ", "\n\\## ")
            .replace("\n### ", "\n\\### ");
        let expected = format!("### Request {}\n{body}\n", next + 1);
        rest = rest
            .strip_prefix(&expected)
            .expect("missing or altered request");
        next += 1;
        kept += 1;
    }
    assert!(rest.is_empty());
    assert_eq!(result.dropped, items.len() - kept);
    (kept, result.text.chars().count())
}

fn main() {
    let mut total = 0;
    let mut overflows = 0;
    let mut cases = 0;
    for shift in 0..REQUESTS.len() {
        let mut items = REQUESTS;
        items.rotate_left(shift);
        assert_eq!(check(&items, 2048).0, items.len());
        for cap in [288, 352, 416, 480, 544, 608, 672] {
            let (kept, used) = check(&items, cap);
            if used > cap {
                if overflows == 0 {
                    eprintln!(
                        "First overflow at rotation {shift}: {used} characters for cap {cap}"
                    );
                }
                overflows += 1;
            } else {
                total += kept;
            }
            cases += 1;
        }
    }
    let retention = 100.0 * total as f64 / (cases * REQUESTS.len()) as f64;
    println!(r#"{{"metrics":{{"retention":{retention},"overflows":{overflows}}}}}"#);
}
