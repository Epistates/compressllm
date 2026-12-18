//! Exact values in tool output that a rewrite must keep: exit codes, error codes, `KEY=VALUE`
//! settings, `file:line` locations, URLs, versions, hashes, ports, numbers with units, paths and
//! identifiers quoted in error lines. Matching is on token boundaries, so `=300` is not found in
//! `=3000`.

use std::sync::LazyLock;

use regex::Regex;

use super::outcome::line_is_failure;

/// Kinds of exact value, most important first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum LiteralKind {
    ExitCode,
    ErrorCode,
    KeyValue,
    Status,
    FileLine,
    Endpoint,
    Url,
    Money,
    Date,
    Version,
    Hash,
    Port,
    Quantity,
    Path,
    Quoted,
}

impl LiteralKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::ExitCode => "exit code",
            Self::ErrorCode => "error code",
            Self::KeyValue => "key=value",
            Self::Status => "status",
            Self::FileLine => "file:line",
            Self::Endpoint => "endpoint",
            Self::Url => "url",
            Self::Money => "amount",
            Self::Date => "date",
            Self::Version => "version",
            Self::Hash => "hash",
            Self::Port => "port",
            Self::Quantity => "quantity",
            Self::Path => "path",
            Self::Quoted => "quoted identifier",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Literal {
    pub text: String,
    pub kind: LiteralKind,
    /// The literal occurs on a line that reports a failure.
    pub in_failure_line: bool,
}

macro_rules! lazy_re {
    ($name:ident, $pattern:expr) => {
        static $name: LazyLock<Regex> =
            LazyLock::new(|| Regex::new($pattern).expect("static regex"));
    };
}

lazy_re!(
    EXIT,
    r"(?i)\bexit(?:ed)?\s*(?:[=:]|(?:with\s+)?(?:code|status)\s*[=:]?|with\s+)\s*(-?\d+)\b"
);
lazy_re!(
    ERROR_CODE,
    r"\b(?:E\d{4,5}|TS\d{4,5}|ERR_[A-Z0-9_]{3,}|ENOENT|EACCES|EPERM|EEXIST|EADDRINUSE|ECONNREFUSED|ECONNRESET|ETIMEDOUT|EPIPE|ELIFECYCLE|ENOTFOUND|EMFILE|ENOSPC|EISDIR|ENOTDIR|EINVAL)\b"
);
lazy_re!(
    DATE,
    r"^\d{4}[-/]\d{2}[-/]\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
);
lazy_re!(
    QUANTITY,
    r"(?i)^\d+(?:\.\d+)?(?:ms|s|us|ns|kb|mb|gb|tb|kib|mib|gib|%|mins?|rps|hz|khz|mhz|ghz)$"
);
lazy_re!(VERSION, r"\d+\.\d+\.\d+");
lazy_re!(IPV4, r"^\d{1,3}(?:\.\d{1,3}){3}$");
lazy_re!(
    PORT,
    r"^(?:localhost|\d{1,3}(?:\.\d{1,3}){3}|\[::1?\]):\d{2,5}$"
);
lazy_re!(
    QUOTED,
    r#"`([^`\s]{2,80})`|'([A-Za-z_][\w.:/\-]{2,60})'|"([A-Za-z_][\w.:/\-]{2,60})""#
);

const MAX_PER_ATOM: usize = 400;

fn is_hash(t: &str) -> bool {
    let body = t.strip_prefix("0x").unwrap_or(t);
    let hexy = body.chars().all(|c| c.is_ascii_hexdigit());
    let has_digit = body.chars().any(|c| c.is_ascii_digit());
    let has_letter = body.chars().any(|c| matches!(c, 'a'..='f' | 'A'..='F'));
    hexy && (7..=64).contains(&body.len())
        && ((has_digit && has_letter) || (t.starts_with("0x") && body.len() >= 4))
        && !body.chars().all(|c| c.is_ascii_digit())
}

fn is_iso_date(t: &str) -> bool {
    DATE.is_match(t)
}

fn is_money(t: &str) -> bool {
    t.strip_prefix('$').is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | ','))
            && rest.chars().any(|c| c.is_ascii_digit())
    })
}

fn classify(t: &str) -> Option<(LiteralKind, String)> {
    if t.len() < 2 {
        return None;
    }
    if is_money(t) {
        return Some((LiteralKind::Money, t.to_owned()));
    }
    if is_iso_date(t) {
        return Some((LiteralKind::Date, t.to_owned()));
    }
    if t.starts_with("http://") || t.starts_with("https://") {
        return (t.len() > 10 && t.len() <= 300).then(|| (LiteralKind::Url, t.to_owned()));
    }
    if t.len() > 200 {
        return None;
    }
    if let Some((k, v)) = t.split_once('=') {
        if !v.is_empty() {
            let numeric = v.chars().all(|c| c.is_ascii_digit());
            match k {
                "exit" if numeric => return Some((LiteralKind::ExitCode, t.to_owned())),
                "status" | "code" | "errno" | "signal" if numeric => {
                    return Some((LiteralKind::Status, t.to_owned()));
                }
                "port" if numeric => return Some((LiteralKind::Port, t.to_owned())),
                "endpoint" if v.starts_with('/') && v.len() > 1 => {
                    return Some((LiteralKind::Endpoint, t.to_owned()));
                }
                _ => {}
            }
            let upper = k.len() >= 3
                && k.chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
            if upper && k.chars().any(|c| c.is_ascii_uppercase()) {
                return Some((LiteralKind::KeyValue, t.to_owned()));
            }
        }
    }
    if PORT.is_match(t) {
        return Some((LiteralKind::Port, t.to_owned()));
    }
    if let Some((file, line)) = t.rsplit_once(':') {
        if !line.is_empty()
            && line.chars().all(|c| c.is_ascii_digit())
            && file.contains('.')
            && !file.contains("://")
            && !IPV4.is_match(file)
        {
            return Some((LiteralKind::FileLine, t.to_owned()));
        }
    }
    if t.len() >= 7 && is_hash(t) {
        return Some((LiteralKind::Hash, t.to_owned()));
    }
    if IPV4.is_match(t) {
        return Some((LiteralKind::Port, t.to_owned()));
    }
    if t.len() <= 64 && VERSION.is_match(t) && !t.contains('/') && !is_iso_date(t) {
        return Some((LiteralKind::Version, t.to_owned()));
    }
    if QUANTITY.is_match(t) {
        return Some((LiteralKind::Quantity, t.to_owned()));
    }
    if t.len() >= 4 && t.contains('/') && !t.contains("://") {
        let last = t.rsplit('/').next().unwrap_or("");
        let rooted = t.starts_with('/')
            || t.starts_with("./")
            || t.starts_with("../")
            || t.starts_with("~/");
        let has_ext = last.rsplit_once('.').is_some_and(|(stem, ext)| {
            !stem.is_empty()
                && (1..=8).contains(&ext.len())
                && ext.chars().all(|c| c.is_ascii_alphanumeric())
        });
        if has_ext || (rooted && t.matches('/').count() >= 2) {
            return Some((LiteralKind::Path, t.to_owned()));
        }
    }
    None
}

fn clean(token: &str) -> &str {
    token
        .trim_start_matches(|c: char| {
            matches!(
                c,
                ',' | ';'
                    | '('
                    | ')'
                    | '"'
                    | '\''
                    | '`'
                    | '['
                    | ']'
                    | '<'
                    | '>'
                    | '{'
                    | '}'
                    | '!'
                    | '?'
            )
        })
        .trim_end_matches(|c: char| {
            matches!(
                c,
                ',' | ';'
                    | '('
                    | ')'
                    | '"'
                    | '\''
                    | '`'
                    | '['
                    | ']'
                    | '<'
                    | '>'
                    | '{'
                    | '}'
                    | '!'
                    | '?'
                    | '.'
                    | ':'
            )
        })
}

/// The exact values in `text`, in source order, without repeats.
pub(crate) fn extract(text: &str) -> Vec<Literal> {
    let mut out: Vec<Literal> = Vec::new();
    let push = |text: &str, kind: LiteralKind, in_failure_line: bool, out: &mut Vec<Literal>| {
        if out.len() >= MAX_PER_ATOM {
            return;
        }
        if let Some(existing) = out.iter_mut().find(|l| l.text == text) {
            existing.in_failure_line |= in_failure_line;
            existing.kind = existing.kind.min(kind);
        } else {
            out.push(Literal {
                text: text.to_owned(),
                kind,
                in_failure_line,
            });
        }
    };
    for line in text.lines() {
        let failure = line_is_failure(line);
        for c in EXIT.captures_iter(line) {
            if c[1].parse::<i64>().is_ok_and(|n| n != 0) {
                push(c[0].trim(), LiteralKind::ExitCode, failure, &mut out);
            }
        }
        for m in ERROR_CODE.find_iter(line) {
            push(m.as_str(), LiteralKind::ErrorCode, failure, &mut out);
        }
        for token in line.split_whitespace() {
            let cleaned = clean(token);
            if let Some((kind, lit)) = classify(cleaned) {
                push(&lit, kind, failure, &mut out);
            }
        }
        if failure {
            for c in QUOTED.captures_iter(line) {
                if let Some(m) = c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3)) {
                    push(m.as_str(), LiteralKind::Quoted, true, &mut out);
                }
            }
        }
    }
    out
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Whether `lit` stands at byte range `start..end` of `hay` as a whole token.
fn bounded(hay: &str, start: usize, end: usize, kind: LiteralKind) -> bool {
    let lit = &hay[start..end];
    let before = hay[..start].chars().next_back();
    let mut after_chars = hay[end..].chars();
    let after = after_chars.next();
    let after2 = after_chars.next();
    if lit.chars().next().is_some_and(is_word) && before.is_some_and(is_word) {
        return false;
    }
    if lit.starts_with(|c: char| c.is_ascii_digit()) && before == Some('.') {
        let prev2 = hay[..start - 1].chars().next_back();
        if prev2.is_some_and(|c| c.is_ascii_digit()) {
            return false;
        }
    }
    if lit.chars().next_back().is_some_and(is_word) && after.is_some_and(is_word) {
        return false;
    }
    if lit.ends_with(|c: char| c.is_ascii_digit())
        && matches!(after, Some('.') | Some(','))
        && after2.is_some_and(|c| c.is_ascii_digit())
    {
        return false;
    }
    if kind == LiteralKind::Version
        && matches!(after, Some('-') | Some('+'))
        && after2.is_some_and(is_word)
    {
        return false;
    }
    true
}

/// Finds `needle` in `hay` on token boundaries.
fn find_bounded(hay: &str, needle: &str, kind: LiteralKind) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut from = 0;
    while let Some(pos) = hay[from..].find(needle) {
        let start = from + pos;
        if bounded(hay, start, start + needle.len(), kind) {
            return true;
        }
        from = start + hay[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// `KEY=VALUE` with optional spaces around `=` or `:` in `hay`.
fn key_value_present(hay: &str, key: &str, value: &str) -> bool {
    let mut from = 0;
    while let Some(pos) = hay[from..].find(key) {
        let start = from + pos;
        let end = start + key.len();
        let before_ok = hay[..start].chars().next_back().is_none_or(|c| !is_word(c));
        if before_ok {
            let rest = hay[end..].trim_start();
            if let Some(rest) = rest.strip_prefix(['=', ':']) {
                let rest = rest.trim_start().trim_start_matches(['"', '\'', '`']);
                if rest.starts_with(value) {
                    let tail_start = hay.len() - rest.len() + value.len();
                    if bounded_after(hay, tail_start, value) {
                        return true;
                    }
                }
            }
        }
        from = start + hay[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn bounded_after(hay: &str, end: usize, value: &str) -> bool {
    let mut it = hay[end..].chars();
    let after = it.next();
    let after2 = it.next();
    if value.chars().next_back().is_some_and(is_word) && after.is_some_and(is_word) {
        return false;
    }
    !(value.ends_with(|c: char| c.is_ascii_digit())
        && matches!(after, Some('.') | Some(','))
        && after2.is_some_and(|c| c.is_ascii_digit()))
}

/// Exit codes the text states.
fn exit_codes(text: &str) -> Vec<i64> {
    EXIT.captures_iter(text)
        .filter_map(|c| c[1].parse().ok())
        .collect()
}

/// Whether `candidate` keeps `lit`.
pub(crate) fn kept(candidate: &str, lit: &Literal) -> bool {
    match lit.kind {
        LiteralKind::ExitCode => {
            let want: Option<i64> = lit
                .text
                .rsplit(|c: char| !(c.is_ascii_digit() || c == '-'))
                .find(|s| !s.is_empty())
                .and_then(|s| s.parse().ok());
            let Some(want) = want else {
                return find_bounded(candidate, &lit.text, lit.kind);
            };
            if exit_codes(candidate).contains(&want) {
                return true;
            }
            let lower = candidate.to_lowercase();
            let digits = want.to_string();
            let mut from = 0;
            while let Some(pos) = lower[from..].find(&digits) {
                let start = from + pos;
                if bounded(&lower, start, start + digits.len(), LiteralKind::Status) {
                    let window_start = lower[..start]
                        .char_indices()
                        .rev()
                        .nth(14)
                        .map_or(0, |(i, _)| i);
                    let window = &lower[window_start..start];
                    if window.contains("exit")
                        || window.contains("status")
                        || window.contains("code")
                    {
                        return true;
                    }
                }
                from = start + 1;
            }
            false
        }
        LiteralKind::KeyValue | LiteralKind::Status | LiteralKind::Port => {
            if let Some((k, v)) = lit.text.split_once('=') {
                find_bounded(candidate, &lit.text, lit.kind) || key_value_present(candidate, k, v)
            } else {
                find_bounded(candidate, &lit.text, lit.kind)
            }
        }
        LiteralKind::Hash => {
            // A rewrite may abbreviate a hash, never below seven characters.
            let want = lit
                .text
                .strip_prefix("0x")
                .unwrap_or(&lit.text)
                .to_lowercase();
            candidate
                .split(|c: char| !c.is_ascii_alphanumeric())
                .map(|t| t.strip_prefix("0x").unwrap_or(t).to_lowercase())
                .any(|t| t.len() >= 7 && want.starts_with(&t))
        }
        _ => find_bounded(candidate, &lit.text, lit.kind),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(text: &str) -> Vec<(String, LiteralKind)> {
        extract(text)
            .into_iter()
            .map(|l| (l.text, l.kind))
            .collect()
    }

    fn lit(text: &str, kind: LiteralKind) -> Literal {
        Literal {
            text: text.into(),
            kind,
            in_failure_line: false,
        }
    }

    #[test]
    fn extracts_every_kind() {
        let found = texts(
            "exit code 3 at src/auth.rs:42 JWT_SKEW_MS=300 see https://ex.com/a/b?x=1. \
             v1.2.3 commit 3f2a9c1d8e port localhost:8080 took 250ms $5 on 2023-05-21 in ./src/lib/mod.rs E0308",
        );
        let has = |t: &str, k: LiteralKind| found.contains(&(t.to_owned(), k));
        assert!(has("exit code 3", LiteralKind::ExitCode), "{found:?}");
        assert!(has("src/auth.rs:42", LiteralKind::FileLine));
        assert!(has("JWT_SKEW_MS=300", LiteralKind::KeyValue));
        assert!(has("https://ex.com/a/b?x=1", LiteralKind::Url));
        assert!(has("v1.2.3", LiteralKind::Version));
        assert!(has("3f2a9c1d8e", LiteralKind::Hash));
        assert!(has("localhost:8080", LiteralKind::Port));
        assert!(has("250ms", LiteralKind::Quantity));
        assert!(has("$5", LiteralKind::Money));
        assert!(has("2023-05-21", LiteralKind::Date));
        assert!(has("./src/lib/mod.rs", LiteralKind::Path));
        assert!(has("E0308", LiteralKind::ErrorCode));
    }

    #[test]
    fn quoted_identifiers_count_only_on_failure_lines() {
        let found = texts("error: cannot find value `user_id` in this scope");
        assert!(
            found.contains(&("user_id".to_owned(), LiteralKind::Quoted)),
            "{found:?}"
        );
        assert!(
            !texts("let x = `user_id`")
                .iter()
                .any(|(_, k)| *k == LiteralKind::Quoted)
        );
    }

    #[test]
    fn matching_respects_token_boundaries() {
        let k = lit("JWT_SKEW_MS=300", LiteralKind::KeyValue);
        assert!(kept("set JWT_SKEW_MS=300 now", &k));
        assert!(kept("JWT_SKEW_MS = 300", &k));
        assert!(!kept("JWT_SKEW_MS=3000", &k));
        assert!(!kept("XJWT_SKEW_MS=300", &k));
        assert!(!kept("JWT_SKEW_MS=300.5", &k));
        let m = lit("$5", LiteralKind::Money);
        assert!(kept("paid $5 total", &m));
        assert!(!kept("paid $50", &m));
        assert!(!kept("paid $5.50", &m));
        let v = lit("1.2.3", LiteralKind::Version);
        assert!(kept("on 1.2.3.", &v));
        assert!(!kept("on 1.2.30", &v));
        assert!(!kept("on 21.2.3", &v));
        assert!(!kept("on 1.2.3-beta", &v));
    }

    #[test]
    fn exit_codes_match_in_other_wordings_and_not_other_numbers() {
        let e = lit("exit code 1", LiteralKind::ExitCode);
        assert!(kept("it exited with status 1", &e));
        assert!(kept("exit=1", &e));
        assert!(!kept("exit=10", &e));
        assert!(!kept("it failed", &e));
    }

    #[test]
    fn hashes_may_be_abbreviated_but_not_below_seven_characters() {
        let h = lit("3f2a9c1d8e5b7a60", LiteralKind::Hash);
        assert!(kept("at 3f2a9c1d8e5b", &h));
        assert!(!kept("at 3f2a9c", &h));
        assert!(!kept("at 3f2a9c1d8e5b7a61", &h));
    }
}
