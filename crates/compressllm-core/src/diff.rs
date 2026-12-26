use std::fmt::Write as _;
use std::str::Lines;

/// Unchanged lines shown on each side of a changed region.
const DIFF_CONTEXT_LINES: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnifiedDiffResult {
    Unchanged,
    Changed {
        added: usize,
        removed: usize,
        diff_text: String,
    },
}

/// Computes a compact bounded unified line diff for forward-only `CodeSnapshot` deduplication (`I4`).
/// Scans both snapshots in linear time with constant scratch space apart from the rendered hunk.
pub fn unified_line_diff(old: &str, new: &str, max_hunk_lines: usize) -> UnifiedDiffResult {
    if old == new {
        return UnifiedDiffResult::Unchanged;
    }

    let mut old_mid = old.lines();
    let mut new_mid = new.lines();
    let (prefix, leading) = trim_matching(&mut old_mid, &mut new_mid, Lines::next);
    let (suffix, trailing) = trim_matching(&mut old_mid, &mut new_mid, Lines::next_back);
    let removed = old_mid.clone().count();
    let added = new_mid.clone().count();

    if removed == 0 && added == 0 {
        // Only a trailing newline or the line endings differ: the line lists are equal.
        return UnifiedDiffResult::Changed {
            added: 0,
            removed: 0,
            diff_text: "[whitespace-only change: line endings or the trailing newline differ]"
                .to_owned(),
        };
    }

    let before = prefix.min(DIFF_CONTEXT_LINES);
    let after = suffix.min(DIFF_CONTEXT_LINES);
    let context_start = prefix - before;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "@@ -{},{} +{},{} @@",
        context_start + 1,
        before + removed + after,
        context_start + 1,
        before + added + after,
    );

    for line in &leading[DIFF_CONTEXT_LINES - before..] {
        let _ = writeln!(out, " {}", crate::clip_chars(line, 240));
    }

    // Preserve both sides of a replacement, even if the deleted side alone fills the hunk.
    let limit = max_hunk_lines.max(4);
    let deleted = removed.min(limit - added.min(limit / 2));
    for line in old_mid.take(deleted) {
        let _ = writeln!(out, "-{}", crate::clip_chars(line, 240));
    }
    for line in new_mid.take(limit - deleted) {
        let _ = writeln!(out, "+{}", crate::clip_chars(line, 240));
    }
    if removed + added > limit {
        let _ = writeln!(
            out,
            "[... {} more changed lines elided ...]",
            removed + added - limit
        );
    }

    for line in trailing.iter().rev().take(after) {
        let _ = writeln!(out, " {}", crate::clip_chars(line, 240));
    }

    UnifiedDiffResult::Changed {
        added,
        removed,
        diff_text: out.trim_end().to_owned(),
    }
}

// Advance both iterators only on a match. The first mismatch must remain
// available for the opposite scan and for rendering. Keep just the three
// context lines nearest the change, in scan order.
fn trim_matching<'a>(
    old: &mut Lines<'a>,
    new: &mut Lines<'a>,
    next: impl Fn(&mut Lines<'a>) -> Option<&'a str>,
) -> (usize, [&'a str; DIFF_CONTEXT_LINES]) {
    let mut context = [""; DIFF_CONTEXT_LINES];
    let mut count = 0;
    let (mut a, mut b) = (old.clone(), new.clone());
    while let (Some(left), Some(right)) = (next(&mut a), next(&mut b)) {
        if left != right {
            break;
        }
        context.rotate_left(1);
        context[DIFF_CONTEXT_LINES - 1] = left;
        count += 1;
        *old = a.clone();
        *new = b.clone();
    }
    (count, context)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn changed(old: &str, new: &str) -> (usize, usize, String) {
        match unified_line_diff(old, new, 16) {
            UnifiedDiffResult::Changed {
                added,
                removed,
                diff_text,
            } => (added, removed, diff_text),
            UnifiedDiffResult::Unchanged => panic!("expected a change"),
        }
    }

    #[test]
    fn identical_text_is_unchanged() {
        assert_eq!(
            unified_line_diff("a\nb\n", "a\nb\n", 16),
            UnifiedDiffResult::Unchanged
        );
    }

    #[test]
    fn trailing_newline_only_is_a_whitespace_note_not_an_empty_hunk() {
        let (added, removed, text) = changed("a\nb", "a\nb\n");
        assert_eq!((added, removed), (0, 0));
        assert!(text.contains("whitespace-only"), "{text}");
        assert!(!text.contains("@@"), "{text}");
    }

    #[test]
    fn crlf_only_is_a_whitespace_note() {
        let (_, _, text) = changed("a\nb\n", "a\r\nb\r\n");
        assert!(text.contains("whitespace-only"), "{text}");
    }

    #[test]
    fn shows_three_context_lines_each_side() {
        let old: String = (1..=20).map(|i| format!("line{i}\n")).collect();
        let new = old.replace("line10\n", "changed10\n");
        let (added, removed, text) = changed(&old, &new);
        assert_eq!((added, removed), (1, 1));
        assert_eq!(
            text,
            "@@ -7,7 +7,7 @@\n line7\n line8\n line9\n-line10\n+changed10\n line11\n line12\n line13"
        );
    }

    #[test]
    fn insertion_between_matching_runs_keeps_the_nearest_context_in_order() {
        let old = "skip\na\nb\nc\nd\ne\nf\nskip\n";
        let new = "skip\r\na\r\nb\r\nc\r\nc\r\nd\r\ne\r\nf\r\nskip";
        let (added, removed, text) = changed(old, new);
        assert_eq!((added, removed), (1, 0));
        assert_eq!(text, "@@ -2,6 +2,7 @@\n a\n b\n c\n+c\n d\n e\n f");
    }

    #[test]
    fn context_is_clipped_at_file_edges() {
        let (_, _, text) = changed("a\nb\nc\n", "a\nB\nc\n");
        assert_eq!(text, "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c");
    }

    #[test]
    fn long_changes_are_elided_but_keep_trailing_context() {
        let old: String = (1..=30).map(|i| format!("o{i}\n")).collect();
        let mut new = old.clone();
        for i in 10..=19 {
            new = new.replace(&format!("o{i}\n"), &format!("n{i}\n"));
        }
        let text = match unified_line_diff(&old, &new, 6) {
            UnifiedDiffResult::Changed { diff_text, .. } => diff_text,
            UnifiedDiffResult::Unchanged => panic!(),
        };
        assert!(
            text.contains("[... 14 more changed lines elided ...]"),
            "{text}"
        );
        assert!(text.contains("+n10"), "{text}");
        assert!(text.ends_with(" o20\n o21\n o22"), "{text}");
        assert!(text.contains(" o7\n o8\n o9\n-o10"), "{text}");
    }
}
