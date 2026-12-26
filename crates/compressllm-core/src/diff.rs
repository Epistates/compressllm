use std::fmt::Write as _;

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
pub fn unified_line_diff(old: &str, new: &str, max_hunk_lines: usize) -> UnifiedDiffResult {
    if old == new {
        return UnifiedDiffResult::Unchanged;
    }

    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();

    // Trim shared prefix and suffix in O(N) first so even multi-thousand-line files with local edits
    // yield exact compact hunks in microseconds.
    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while prefix + suffix < old_lines.len()
        && prefix + suffix < new_lines.len()
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_mid = &old_lines[prefix..old_lines.len() - suffix];
    let new_mid = &new_lines[prefix..new_lines.len() - suffix];

    if old_mid.is_empty() && new_mid.is_empty() {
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
        before + old_mid.len() + after,
        context_start + 1,
        before + new_mid.len() + after,
    );

    for line in &old_lines[context_start..prefix] {
        let _ = writeln!(out, " {}", crate::clip_chars(line, 240));
    }

    // Preserve both sides of a replacement, even if the deleted side alone fills the hunk.
    let limit = max_hunk_lines.max(4);
    let deleted = old_mid.len().min(limit - new_mid.len().min(limit / 2));
    for line in old_mid.iter().take(deleted) {
        let _ = writeln!(out, "-{}", crate::clip_chars(line, 240));
    }
    for line in new_mid.iter().take(limit - deleted) {
        let _ = writeln!(out, "+{}", crate::clip_chars(line, 240));
    }
    if old_mid.len() + new_mid.len() > limit {
        let _ = writeln!(
            out,
            "[... {} more changed lines elided ...]",
            old_mid.len() + new_mid.len() - limit
        );
    }

    for line in &new_lines[new_lines.len() - suffix..new_lines.len() - suffix + after] {
        let _ = writeln!(out, " {}", crate::clip_chars(line, 240));
    }

    UnifiedDiffResult::Changed {
        added: new_mid.len(),
        removed: old_mid.len(),
        diff_text: out.trim_end().to_owned(),
    }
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
