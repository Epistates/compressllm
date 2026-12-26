#![allow(dead_code)]
#[path = "../../crates/compressllm-core/src/diff.rs"]
mod candidate;
#[path = "../../crates/compressllm-core/src/fold.rs"]
mod fold;
use fold::clip_chars;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static HEAP: Counter = Counter;

// SAFETY: forward each allocation unchanged to System. Atomic increments
// neither allocate nor unwind. Count the full new size on reallocation.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, n: usize) -> *mut u8 {
        BYTES.fetch_add(n, Relaxed);
        unsafe { System.realloc(p, layout, n) }
    }
}
use candidate::UnifiedDiffResult::*;
fn main() {
    let mut score = 0;
    for (n, k) in [(128usize, 7usize), (2048, 1024), (16384, 16370)] {
        let old = (0..n)
            .map(|i| format!("let value_{i} = {i};\n"))
            .collect::<String>();
        let new = old.replace(&format!("let value_{k} = {k};"), "let updated = 42;");
        let before = BYTES.load(Relaxed);
        let result = candidate::unified_line_diff(&old, &new, 16);
        score += BYTES.load(Relaxed) - before;
        let mut expected = format!("@@ -{},7 +{},7 @@\n", k - 2, k - 2);
        for i in k - 3..=k + 3 {
            expected.push_str(&format!(
                "{}let value_{i} = {i};\n",
                if i == k { '-' } else { ' ' }
            ));
            if i == k {
                expected.push_str("+let updated = 42;\n");
            }
        }
        assert_eq!(
            result,
            Changed {
                added: 1,
                removed: 1,
                diff_text: expected.trim_end().to_owned()
            }
        );
        assert_eq!(candidate::unified_line_diff(&old, &old, 16), Unchanged);
    }
    println!("{{\"score\":{score}}}");
}

// These contracts live outside the editable module. Run them in the test
// binary so their allocations never contribute to the measurement.
#[cfg(test)]
mod guards {
    use super::candidate::{UnifiedDiffResult::Changed, unified_line_diff};

    fn check(old: &str, new: &str, limit: usize, added: usize, removed: usize, text: &str) {
        assert_eq!(
            unified_line_diff(old, new, limit),
            Changed {
                added,
                removed,
                diff_text: text.to_owned()
            }
        );
    }

    #[test]
    fn elision_splits_the_budget_and_counts_the_entire_span() {
        for limit in [0, 4] {
            check(
                "head\na\nb\nc\ntail\n",
                "head\n1\n2\n3\n4\ntail\n",
                limit,
                4,
                3,
                "@@ -1,5 +1,6 @@\n head\n-a\n-b\n+1\n+2\n[... 3 more changed lines elided ...]\n tail",
            );
        }
    }

    #[test]
    fn repeated_lines_cannot_be_both_prefix_and_suffix() {
        check(
            "a\na\n",
            "a\na\na\n",
            4,
            1,
            0,
            "@@ -1,2 +1,3 @@\n a\n a\n+a",
        );
        check("x\na\n", "a\n", 4, 0, 1, "@@ -1,2 +1,1 @@\n-x\n a");
        check("", "x", 4, 1, 0, "@@ -1,0 +1,1 @@\n+x");
        check("x", "", 4, 0, 1, "@@ -1,1 +1,0 @@\n-x");
    }

    #[test]
    fn separated_edits_keep_the_middle_and_clip_on_character_boundaries() {
        let long = "λ".repeat(240);
        check(
            "a\r\nmid\r\nb\r\n",
            &format!("x\nmid\n{long}🦀\n"),
            8,
            3,
            3,
            &format!("@@ -1,3 +1,3 @@\n-a\n-mid\n-b\n+x\n+mid\n+{long}[...]"),
        );
    }
}
