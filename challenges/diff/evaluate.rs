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
