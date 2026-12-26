//! Project only the visible text of an oversized assistant update.
use super::fit_text_with;
use crate::{HandleId, ranking::EvidenceQuery, segment::statements};
use std::fmt::Write;

const MAX_STATEMENTS: usize = 128;

/// Preserve the original words outside exact runs, including punctuation
/// and spacing. Counts describe consecutive copies, including the first.
pub(crate) fn counted_runs(text: &str, handle: HandleId) -> Option<String> {
    if text.contains("[x")
        || text.contains("[repeats counted")
        || text.contains("```")
        || text.contains("~~~")
    {
        return None;
    }
    let mut out = String::new();
    let mut rest = text.split_inclusive(' ').peekable();
    let mut copied = 0;
    let mut offset = 0;
    while let Some(word) = rest.next() {
        let start = offset;
        offset += word.len();
        if word.len() <= 1
            || !word.ends_with(' ')
            || !word[..word.len() - 1].chars().all(char::is_alphabetic)
        {
            continue;
        }
        let mut count = 1;
        while rest.next_if_eq(&word).is_some() {
            count += 1;
            offset += word.len();
        }
        if count >= 3 && offset - start >= word.len() + 16 {
            out.push_str(&text[copied..start + word.len()]);
            write!(out, "[x{count}] ").unwrap();
            copied = offset;
        }
    }
    if copied == 0 {
        return None;
    }
    out.push_str(&text[copied..]);
    write!(out, "\n[repeats counted {handle}]").unwrap();
    Some(out)
}

/// Work only on ordinary prose. Preserve complete prefix statements when
/// an extra reservation competes with a message of unknown relevance.
pub(super) fn fit(
    text: &str,
    handle: HandleId,
    query: Option<&EvidenceQuery>,
    room: u64,
    maximum: u64,
    cost: impl Fn(&str) -> u64 + Copy,
) -> String {
    if (room == maximum && query.is_none())
        || text.len() > 32 * 1024
        || text.contains("```")
        || text.contains("~~~")
    {
        return fit_text_with(text, maximum, cost);
    }
    if let Some(short) = counted_runs(text, handle)
        && cost(&short) <= room
    {
        return short;
    }
    let prefix = fit_text_with(text, room, cost);
    let shown = prefix.strip_suffix("...").unwrap_or(&prefix).len();
    let spans: Vec<_> = statements(text).take(MAX_STATEMENTS + 1).collect();
    if spans.len() > MAX_STATEMENTS {
        return fit_text_with(text, maximum, cost);
    }
    if let Some(query) = query
        && let Some(view) =
            requested_passage(text, handle, query, &spans, shown, |s| cost(s) <= room)
    {
        return match view {
            Passage::InPrefix => prefix,
            Passage::Excerpt(quote) => quote,
        };
    }
    if room < maximum
        && let Some(&(_, end)) = spans.iter().find(|&&(_, end)| end > shown)
    {
        let longer = fit_text_with(text, maximum, cost);
        if longer.strip_suffix("...").unwrap_or(&longer).len() >= end {
            return longer;
        }
    }
    prefix
}

/// Grow a historical excerpt without trading away the original quote.
/// Prefer the requested passage. A prefix must end at a statement boundary.
pub(crate) fn expand(
    text: &str,
    handle: HandleId,
    query: &EvidenceQuery,
    quote: &str,
    room: u64,
    cost: impl Fn(&str) -> u64 + Copy,
) -> Option<String> {
    if quote.is_empty() || !text.contains(quote) {
        return None;
    }
    if cost(text) <= room {
        return Some(text.to_owned());
    }
    if text.contains("```") || text.contains("~~~") || text.matches(quote).nth(1).is_some() {
        return None;
    }
    let spans: Vec<_> = statements(text).take(MAX_STATEMENTS + 1).collect();
    if spans.len() > MAX_STATEMENTS {
        return None;
    }
    let fits = |s: &str| cost(s) <= room;
    let end =
        spans.partition_point(|&(_, end)| fits(&format!("{}\n[...]", text[..end].trim_end())));
    let shown = end.checked_sub(1).map_or(0, |i| spans[i].1);
    if let Some(Passage::Excerpt(candidate)) =
        requested_passage(text, handle, query, &spans, shown, fits)
        && candidate.contains(quote)
    {
        return Some(candidate);
    }
    let body = text[..shown].trim_end();
    if body.len() > quote.len() && body.contains(quote) {
        return Some(format!("{body}\n[...]"));
    }
    // An indexed excerpt can be far from the prefix. Keep the exact hit
    // and grow its context on both sides, using complete statements.
    let offset = text.find(quote)?;
    let start = spans.iter().position(|&(a, b)| a <= offset && offset < b)?;
    let end = spans.iter().rposition(|&(a, _)| a < offset + quote.len())?;
    let mut best = None;
    let mut lo = 0;
    let mut hi = (start.max(spans.len() - 1 - end)) + 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let a = spans[start.saturating_sub(mid)].0;
        let b = spans[(end + mid).min(spans.len() - 1)].1;
        let lead = if a == 0 { "" } else { "[...]\n" };
        let tail = if b == text.len() { "" } else { "\n[...]" };
        let candidate = format!("{lead}{}{tail}", text[a..b].trim_end());
        if fits(&candidate) && candidate.contains(quote) {
            best = Some(candidate);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

enum Passage {
    InPrefix,
    Excerpt(String),
}

fn requested_passage(
    text: &str,
    handle: HandleId,
    query: &EvidenceQuery,
    spans: &[(usize, usize)],
    shown: usize,
    fits: impl Fn(&str) -> bool,
) -> Option<Passage> {
    // A distant qualification may repeat just one word of a phrase.
    // Keep every mention of its terms, including those before the phrase.
    let mut matched = [0u64; MAX_STATEMENTS];
    let mut anchored = 0;
    for (&(a, b), hit) in spans.iter().zip(&mut matched) {
        let (terms, focus) = query.matching_terms(&text[a..b]);
        *hit = terms;
        anchored |= focus;
    }
    let hits = &matched[..spans.len()];
    let overlaps = |terms: &u64| terms & anchored != 0;
    let first = hits.iter().position(overlaps)?;
    // One unbroken quote around all matches. A reversal need not repeat
    // the terms it changes, so include a statement on either side too.
    let last = hits.iter().rposition(overlaps)?;
    let start = first.saturating_sub(1);
    let end = spans[(last + 1).min(spans.len() - 1)].1;
    if end <= shown {
        return Some(Passage::InPrefix);
    }
    if start == 0 {
        return None;
    }
    let passage = text[spans[start].0..end].trim_end();
    let tail = if end == text.len() { "" } else { "\n[...]" };
    let quote = format!("[... {handle}]\n{passage}{tail}");
    if !fits(&quote) {
        return None;
    }
    // Keep a measured prefix too if there is room. Leave at least one
    // actual gap before the excerpt marker.
    let mut best = None;
    let mut lo = 0;
    let mut hi = start;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let candidate = format!("{}\n{quote}", text[..spans[mid - 1].1].trim_end());
        if fits(&candidate) {
            best = Some(candidate);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(Passage::Excerpt(best.unwrap_or(quote)))
}

#[cfg(test)]
mod tests {
    use super::*;
    const SOURCE: HandleId = HandleId::main(7);

    #[test]
    fn an_expanded_quote_retains_its_evidence_and_ends_at_a_boundary() {
        let query = EvidenceQuery::new("gate");
        let hit = "Gate approved.";
        let body = format!("For testing.\n{hit}\nOnly for staff.");
        let text = format!(
            "{}{}\n{}",
            "Prior notes.\n".repeat(9),
            body,
            "More notes.\n".repeat(9)
        );
        let read = |text: &str, room| expand(text, SOURCE, &query, hit, room, |s| s.len() as u64);
        let quote = read(&text, 85).unwrap();
        assert!(quote.contains(&body));
        for n in 1..=text.len() as u64 {
            if let Some(quote) = read(&text, n) {
                assert!(quote.contains(hit) && quote.len() <= n as usize);
                assert!(
                    quote
                        .lines()
                        .all(|line| line.starts_with("[...") || text.lines().any(|s| s == line))
                );
            }
        }
        assert!(read(&format!("{hit}\n{text}"), 85).is_none());
        assert!(read(&format!("~~~\n{text}"), 85).is_none());
    }

    #[test]
    fn narrow_only_when_one_request_has_a_phrase_in_one_statement() {
        let body = "For mobile.\nPublic access approved.\nPending review.";
        let text = format!(
            "Status report.\n{}{body}\n{}",
            "Build logs attached.\n".repeat(12),
            "No change.\n".repeat(5)
        );
        let read = |request| {
            let q = EvidenceQuery::new(request);
            fit(&text, SOURCE, Some(&q), 90, 90, |s| s.len() as u64)
        };
        assert!(read("What is the status of public access?").contains(body));
        let prefix = fit_text_with(&text, 90, |s| s.len() as u64);
        for request in [
            "What is the status? Check public access.",
            "Status\npublic access",
            "private access",
            "mobile public",
            "access public",
        ] {
            assert_eq!(read(request), prefix, "{request}");
        }
    }

    #[test]
    fn a_phrase_cannot_hide_a_distant_qualification_using_one_of_its_terms() {
        let q = EvidenceQuery::new("What is the status of public access?");
        for (first, last) in [
            ("Public access approved.", "Access revoked."),
            ("Access limited to staff.", "Public access denied."),
            ("Public access denied.", "Public access restored."),
        ] {
            let body = format!("Scope.\n{first}\nPrinted.\nSigned.\nFiled.\n{last}\nDone.");
            let text = format!(
                "Status report.\n{}{body}",
                "Build logs attached.\n".repeat(12)
            );
            let view = |n| fit(&text, SOURCE, Some(&q), n, n, |s| s.len() as u64);
            assert!(view(125).contains(&body));
            assert_eq!(view(70), fit_text_with(&text, 70, |s| s.len() as u64));
        }
    }

    #[test]
    fn exact_runs_preserve_distinct_words_and_the_cut_is_charged() {
        let text = format!(
            "Start {}Stop here! {}End.",
            "log ".repeat(50),
            "à ".repeat(30)
        );
        let short = counted_runs(&text, SOURCE).unwrap();
        assert_eq!(
            short,
            "Start log [x50] Stop here! à [x30] End.\n[repeats counted #7]"
        );
        for n in 0..text.len() {
            let view = fit(&text, SOURCE, None, n as u64, n as u64 + 1, |s| {
                s.len() as u64
            });
            assert!(view.len() <= n + 1);
            if n >= short.len() {
                assert_eq!(view, short);
            } else {
                assert!(!view.contains("[x"));
            }
        }
        for text in [
            "a a a",
            "x1 x1 x1 x1 x1 x1 x1 x1 ",
            "repeat repeat repeat repeat [x4]",
            "```\nrepeat repeat repeat repeat now\n```",
            "~~~\nrepeat repeat repeat repeat now\n~~~",
        ] {
            assert_eq!(counted_runs(text, SOURCE), None);
        }
    }

    #[test]
    fn query_respects_statement_boundaries_and_fenced_input() {
        let query = EvidenceQuery::new("上线");
        let text = format!(
            "{}写好记录。暂缓上线，等李确认。别发邮件。{}",
            "还在处理中。".repeat(20),
            "没有其他事。".repeat(10)
        );
        let view = fit(&text, SOURCE, Some(&query), 115, 115, |s| s.len() as u64);
        assert!(view.contains("写好记录。暂缓上线，等李确认。别发邮件。"));
        assert!(view.len() <= 115);
        for text in [
            format!("~~~\n{text}\n~~~"),
            format!("{}{}", "line\n".repeat(129), text),
        ] {
            assert_eq!(
                fit(&text, SOURCE, Some(&query), 100, 115, |s| s.len() as u64),
                fit_text_with(&text, 115, |s| s.len() as u64)
            );
        }
    }
}
