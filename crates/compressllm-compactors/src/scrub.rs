use std::ops::Range;
use std::sync::{Arc, LazyLock};

use compressllm_core::SensitivityTier;
use regex::bytes::Regex;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ScrubMode {
    /// Replaces detected secret/PII literals with `[REDACTED_SECRET:KIND]` before storage/ingest.
    Redact,
    /// Preserves local bytes intact while escalating `SensitivityTier::Restricted` so DLP blocks external egress.
    EscalateToRestricted,
}

/// One detected secret. `byte_range` indexes into the scanned input.
///
/// Overlapping detections are merged into one finding that keeps the kind of the earliest match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecretFinding {
    pub kind: String,
    pub byte_range: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScrubOutcome {
    pub bytes: Vec<u8>,
    pub findings: Vec<SecretFinding>,
    pub effective_sensitivity: SensitivityTier,
}

/// One named detection rule.
///
/// The regex runs on raw bytes, so input that is not valid UTF-8 is still scanned. When
/// `group` is not zero only that capture group is reported and redacted, which keeps the
/// surrounding key name readable (`password=[REDACTED_SECRET:...]`).
#[derive(Clone, Debug)]
pub struct SecretPattern {
    kind: String,
    regex: Regex,
    group: usize,
    validator: Option<fn(&[u8]) -> bool>,
}

impl SecretPattern {
    pub fn new(kind: impl Into<String>, pattern: &str) -> Result<Self, regex::Error> {
        Ok(Self {
            kind: kind.into(),
            regex: Regex::new(pattern)?,
            group: 0,
            validator: None,
        })
    }

    /// Reports and redacts only capture group `group` of each match.
    pub fn redacting_group(mut self, group: usize) -> Self {
        self.group = group;
        self
    }

    /// Keeps a match only when `validator` accepts the reported bytes.
    pub fn with_validator(mut self, validator: fn(&[u8]) -> bool) -> Self {
        self.validator = Some(validator);
        self
    }

    pub fn kind(&self) -> &str {
        &self.kind
    }

    fn builtin(
        kind: &str,
        pattern: &str,
        group: usize,
        validator: Option<fn(&[u8]) -> bool>,
    ) -> Self {
        Self {
            kind: kind.to_owned(),
            regex: Regex::new(pattern).expect("valid built-in secret regex"),
            group,
            validator,
        }
    }

    fn scan(&self, input: &[u8], out: &mut Vec<SecretFinding>) {
        for caps in self.regex.captures_iter(input) {
            let Some(m) = caps.get(self.group) else {
                continue;
            };
            if m.is_empty() {
                continue;
            }
            if let Some(validate) = self.validator
                && !validate(m.as_bytes())
            {
                continue;
            }
            out.push(SecretFinding {
                kind: self.kind.clone(),
                byte_range: m.start()..m.end(),
            });
        }
    }
}

/// Settings of the entropy heuristic that flags long random-looking tokens on a line that
/// names a key, secret, token or password.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EntropyConfig {
    /// Shortest token that is considered.
    pub min_len: usize,
    /// Least Shannon entropy, in bits per character, for a token to be flagged.
    pub min_bits_per_char: f64,
}

impl Default for EntropyConfig {
    fn default() -> Self {
        Self {
            min_len: 24,
            min_bits_per_char: 3.5,
        }
    }
}

impl EntropyConfig {
    /// Sets the shortest token that is considered.
    #[must_use]
    pub fn with_min_len(mut self, min_len: usize) -> Self {
        self.min_len = min_len;
        self
    }

    /// Sets the least entropy, in bits per character, for a token to be flagged.
    #[must_use]
    pub fn with_min_bits_per_char(mut self, bits: f64) -> Self {
        self.min_bits_per_char = bits;
        self
    }
}

/// The rules a scrubber applies: regex patterns plus an optional entropy heuristic.
#[derive(Clone, Debug)]
pub struct PatternSet {
    patterns: Vec<SecretPattern>,
    entropy: Option<EntropyConfig>,
}

impl PatternSet {
    /// A set with no rules at all.
    pub fn empty() -> Self {
        Self {
            patterns: Vec::new(),
            entropy: None,
        }
    }

    /// The built-in rules and the default entropy heuristic.
    pub fn builtin() -> Self {
        Self {
            patterns: builtin_patterns(),
            entropy: Some(EntropyConfig::default()),
        }
    }

    pub fn with_pattern(mut self, pattern: SecretPattern) -> Self {
        self.patterns.push(pattern);
        self
    }

    /// Drops every rule with the given kind.
    pub fn without_kind(mut self, kind: &str) -> Self {
        self.patterns.retain(|p| p.kind != kind);
        self
    }

    /// Turns the entropy heuristic on with `config`, or off with `None`.
    pub fn with_entropy(mut self, config: Option<EntropyConfig>) -> Self {
        self.entropy = config;
        self
    }

    pub fn kinds(&self) -> impl Iterator<Item = &str> {
        self.patterns.iter().map(SecretPattern::kind)
    }

    fn scan(&self, input: &[u8]) -> Vec<SecretFinding> {
        let mut findings = Vec::new();
        for p in &self.patterns {
            p.scan(input, &mut findings);
        }
        if let Some(cfg) = self.entropy {
            scan_entropy(input, cfg, &mut findings);
        }
        merge_findings(findings)
    }
}

impl Default for PatternSet {
    fn default() -> Self {
        Self::builtin()
    }
}

/// Accepts a value that looks like a real secret rather than a placeholder or a number.
fn plausible_assigned_value(v: &[u8]) -> bool {
    if v.len() < 8 || v.iter().all(u8::is_ascii_digit) {
        return false;
    }
    let lower = v.to_ascii_lowercase();
    if matches!(
        lower.as_slice(),
        b"undefined" | b"redacted" | b"changeme" | b"password" | b"function" | b"required"
    ) {
        return false;
    }
    // Placeholders and references: ${VAR}, <value>, %VAR%, ***, $VAR, {{ x }}, [REDACTED...].
    if matches!(v[0], b'$' | b'<' | b'%' | b'{' | b'[' | b'*' | b'(') {
        return false;
    }
    !v.iter().all(|b| matches!(b, b'*' | b'x' | b'X' | b'.'))
}

fn luhn_card(v: &[u8]) -> bool {
    let digits: Vec<u8> = v
        .iter()
        .filter(|b| b.is_ascii_digit())
        .map(|b| b - b'0')
        .collect();
    if !(13..=19).contains(&digits.len()) || !(2..=6).contains(&digits[0]) {
        return false;
    }
    let mut sum = 0u32;
    for (i, d) in digits.iter().rev().enumerate() {
        let mut d = u32::from(*d);
        if i % 2 == 1 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    sum.is_multiple_of(10)
}

fn builtin_patterns() -> Vec<SecretPattern> {
    let p = SecretPattern::builtin;
    vec![
        p(
            "PEM_PRIVATE_KEY",
            r"(?-u)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            0,
            None,
        ),
        p("AWS_KEY", r"(?-u)\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", 0, None),
        p(
            "GITHUB_TOKEN",
            r"(?-u)\bgh[pousr]_[A-Za-z0-9]{20,}",
            0,
            None,
        ),
        p(
            "GITHUB_TOKEN",
            r"(?-u)\bgithub_pat_[A-Za-z0-9_]{22,}",
            0,
            None,
        ),
        p("API_KEY", r"(?-u)\bsk-[A-Za-z0-9_-]{20,}", 0, None),
        p(
            "SLACK_TOKEN",
            r"(?-u)\bxox[abeprs]-[A-Za-z0-9-]{10,}",
            0,
            None,
        ),
        p(
            "SLACK_TOKEN",
            r"(?-u)\bxapp-[0-9]-[A-Za-z0-9-]{10,}",
            0,
            None,
        ),
        p(
            "STRIPE_KEY",
            r"(?-u)\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}",
            0,
            None,
        ),
        p("GOOGLE_API_KEY", r"(?-u)\bAIza[0-9A-Za-z_-]{35}", 0, None),
        p("NPM_TOKEN", r"(?-u)\bnpm_[A-Za-z0-9]{36}", 0, None),
        p("PYPI_TOKEN", r"(?-u)\bpypi-[A-Za-z0-9_-]{50,}", 0, None),
        p(
            "AZURE_KEY",
            r"(?-u)(?i)\b(?:AccountKey|SharedAccessKey)=([A-Za-z0-9+/]{30,}={0,2})",
            1,
            None,
        ),
        p(
            "JWT",
            r"(?-u)\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
            0,
            None,
        ),
        p(
            "BEARER_TOKEN",
            r"(?-u)(?i)\bauthorization\s*[:=]\s*[\x22']?bearer\s+([A-Za-z0-9._~+/=-]{8,})",
            1,
            None,
        ),
        p(
            "URL_CREDENTIALS",
            r"(?-u)(?i)\b[a-z][a-z0-9+.-]{1,24}://[^\s:/@\x22']+:([^\s@/\x22']+)@",
            1,
            None,
        ),
        p(
            "ASSIGNED_SECRET",
            r#"(?-u)(?i)\b[A-Za-z0-9_.-]*(?:password|passwd|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key|credential)[A-Za-z0-9_.-]{0,12}[\x22']?\s*[:=]\s*[\x22']?([^\s\x22'`,;&)}\]]{6,})"#,
            1,
            Some(plausible_assigned_value),
        ),
        p(
            "CREDIT_CARD",
            r"(?-u)\b(?:\d[ -]?){12,18}\d\b",
            0,
            Some(luhn_card),
        ),
        p("SSN", r"(?-u)\b\d{3}-\d{2}-\d{4}\b", 0, None),
    ]
}

static BUILTIN: LazyLock<Arc<PatternSet>> = LazyLock::new(|| Arc::new(PatternSet::builtin()));

const KEY_WORDS: [&[u8]; 8] = [
    b"key",
    b"secret",
    b"token",
    b"password",
    b"passwd",
    b"credential",
    b"auth",
    b"bearer",
];

const BENIGN_WORDS: [&[u8]; 7] = [
    b"sha",
    b"hash",
    b"digest",
    b"checksum",
    b"commit",
    b"uuid",
    b"integrity",
];

fn contains_word(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn shannon_bits_per_char(token: &[u8]) -> f64 {
    let mut counts = [0u32; 256];
    for b in token {
        counts[usize::from(*b)] += 1;
    }
    let n = token.len() as f64;
    counts
        .iter()
        .filter(|c| **c > 0)
        .map(|c| {
            let p = f64::from(*c) / n;
            -p * p.log2()
        })
        .sum()
}

fn is_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'+')
}

/// Flags long, random-looking tokens on lines that name a key, secret, token or password.
fn scan_entropy(input: &[u8], cfg: EntropyConfig, out: &mut Vec<SecretFinding>) {
    let mut line_start = 0usize;
    while line_start < input.len() {
        let line_end = input[line_start..]
            .iter()
            .position(|b| *b == b'\n')
            .map_or(input.len(), |p| line_start + p);
        let line = &input[line_start..line_end];
        if line.len() >= cfg.min_len {
            let lower = line.to_ascii_lowercase();
            if KEY_WORDS.iter().any(|w| contains_word(&lower, w))
                && !BENIGN_WORDS.iter().any(|w| contains_word(&lower, w))
            {
                let mut i = 0usize;
                while i < line.len() {
                    if !is_token_byte(line[i]) {
                        i += 1;
                        continue;
                    }
                    let start = i;
                    while i < line.len() && is_token_byte(line[i]) {
                        i += 1;
                    }
                    let token = &line[start..i];
                    let has_alpha = token.iter().any(u8::is_ascii_alphabetic);
                    let has_digit = token.iter().any(u8::is_ascii_digit);
                    if token.len() >= cfg.min_len
                        && has_alpha
                        && has_digit
                        && shannon_bits_per_char(token) >= cfg.min_bits_per_char
                    {
                        out.push(SecretFinding {
                            kind: "HIGH_ENTROPY_SECRET".to_owned(),
                            byte_range: line_start + start..line_start + i,
                        });
                    }
                }
            }
        }
        line_start = line_end + 1;
    }
}

/// Sorts findings and merges overlapping or touching ranges into one finding each.
fn merge_findings(mut findings: Vec<SecretFinding>) -> Vec<SecretFinding> {
    findings.sort_by(|a, b| {
        (a.byte_range.start, std::cmp::Reverse(a.byte_range.end))
            .cmp(&(b.byte_range.start, std::cmp::Reverse(b.byte_range.end)))
    });
    let mut merged: Vec<SecretFinding> = Vec::with_capacity(findings.len());
    for f in findings {
        match merged.last_mut() {
            Some(last) if f.byte_range.start <= last.byte_range.end => {
                last.byte_range.end = last.byte_range.end.max(f.byte_range.end);
            }
            _ => merged.push(f),
        }
    }
    merged
}

/// Pre-ingest secret and PII scrubber supporting redact or DLP escalation modes.
///
/// Detection is regex plus an entropy heuristic over raw bytes. Input that is not valid UTF-8
/// is scanned and redacted like any other, so one stray byte cannot switch redaction off.
#[derive(Clone, Debug)]
pub struct SecretPiiScrubber {
    pub mode: ScrubMode,
    patterns: Arc<PatternSet>,
}

impl Default for SecretPiiScrubber {
    fn default() -> Self {
        Self::new(ScrubMode::Redact)
    }
}

impl SecretPiiScrubber {
    pub fn new(mode: ScrubMode) -> Self {
        Self {
            mode,
            patterns: Arc::clone(&BUILTIN),
        }
    }

    /// Replaces the rule set, for example to add a company-specific token format.
    pub fn with_patterns(mut self, patterns: PatternSet) -> Self {
        self.patterns = Arc::new(patterns);
        self
    }

    pub fn patterns(&self) -> &PatternSet {
        &self.patterns
    }

    pub fn scan_and_apply(&self, input: &[u8], base_sensitivity: SensitivityTier) -> ScrubOutcome {
        let findings = self.patterns.scan(input);

        if findings.is_empty() {
            return ScrubOutcome {
                bytes: input.to_vec(),
                findings,
                effective_sensitivity: base_sensitivity,
            };
        }

        match self.mode {
            ScrubMode::EscalateToRestricted => ScrubOutcome {
                bytes: input.to_vec(),
                findings,
                effective_sensitivity: base_sensitivity.join(SensitivityTier::Restricted),
            },
            ScrubMode::Redact => {
                let mut out = Vec::with_capacity(input.len());
                let mut cursor = 0usize;
                for f in &findings {
                    out.extend_from_slice(&input[cursor..f.byte_range.start]);
                    out.extend_from_slice(b"[REDACTED_SECRET:");
                    out.extend_from_slice(f.kind.as_bytes());
                    out.push(b']');
                    cursor = f.byte_range.end;
                }
                out.extend_from_slice(&input[cursor..]);
                ScrubOutcome {
                    bytes: out,
                    findings,
                    effective_sensitivity: base_sensitivity,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn redact(input: &[u8]) -> ScrubOutcome {
        SecretPiiScrubber::default().scan_and_apply(input, SensitivityTier::Internal)
    }

    fn redacted_text(input: &str) -> String {
        String::from_utf8(redact(input.as_bytes()).bytes).unwrap()
    }

    #[test]
    fn non_utf8_input_is_still_scrubbed() {
        let mut raw = b"\xff\xfe binary prefix AKIAIOSFODNN7EXAMPLE tail \x80".to_vec(); // gitleaks:allow (fake fixture)
        raw.push(0xC3);
        let out = redact(&raw);
        assert_eq!(out.findings.len(), 1);
        assert_eq!(out.findings[0].kind, "AWS_KEY");
        assert!(!out.bytes.windows(20).any(|w| w == b"AKIAIOSFODNN7EXAMPLE"));
        assert!(
            out.bytes
                .starts_with(b"\xff\xfe binary prefix [REDACTED_SECRET:AWS_KEY]")
        );
        assert!(out.bytes.ends_with(b"\x80\xC3"));
    }

    #[test]
    fn non_utf8_input_escalates_sensitivity() {
        let raw = b"\xff token ghp_abcdefghijklmnopqrstuvwxyz0123456789 \xfe"; // gitleaks:allow (fake fixture)
        let esc = SecretPiiScrubber::new(ScrubMode::EscalateToRestricted)
            .scan_and_apply(raw, SensitivityTier::Public);
        assert_eq!(esc.effective_sensitivity, SensitivityTier::Restricted);
        assert_eq!(esc.bytes, raw);
    }

    #[test]
    fn detects_vendor_tokens() {
        let cases = [
            ("SLACK_TOKEN", "xoxb-123456789012-abcdefghijkl"), // gitleaks:allow (fake fixture)
            ("STRIPE_KEY", "sk_live_abcdefghijklmnop1234"),    // gitleaks:allow (fake fixture)
            ("STRIPE_KEY", "rk_live_abcdefghijklmnop1234"),    // gitleaks:allow (fake fixture)
            ("GOOGLE_API_KEY", "AIzaSyA1234567890abcdefghijklmnopqrstuv"), // gitleaks:allow (fake fixture)
            ("NPM_TOKEN", "npm_abcdefghijklmnopqrstuvwxyz0123456789"), // gitleaks:allow (fake fixture)
            ("API_KEY", "sk-proj-abcdefghijklmnopqrstuvwx-"), // gitleaks:allow (fake fixture)
            (
                "GITHUB_TOKEN",
                "github_pat_11ABCDEFG0abcdefghijklmn_opqrstuv", // gitleaks:allow (fake fixture)
            ),
        ];
        for (kind, secret) in cases {
            let text = format!("value is {secret} end");
            let out = redacted_text(&text);
            assert_eq!(
                out,
                format!("value is [REDACTED_SECRET:{kind}] end"),
                "{secret}"
            );
        }
    }

    #[test]
    fn key_ending_in_dash_is_fully_redacted() {
        let out = redacted_text("k=sk-abcdefghijklmnopqrstuv-- next"); // gitleaks:allow (fake fixture)
        assert!(!out.contains("sk-abc"));
        assert!(!out.contains("--"));
    }

    #[test]
    fn pypi_and_azure_secrets() {
        let pypi = format!("pypi-AgEIcHlwaS5vcmc{}", "A".repeat(60)); // gitleaks:allow (fake fixture)
        assert_eq!(redacted_text(&pypi), "[REDACTED_SECRET:PYPI_TOKEN]");
        let azure = format!(
            "DefaultEndpointsProtocol=https;AccountName=x;AccountKey={}==;EndpointSuffix=core.windows.net", // gitleaks:allow (fake fixture)
            "Ab1/".repeat(16)
        );
        let out = redacted_text(&azure);
        assert!(
            out.contains("AccountKey=[REDACTED_SECRET:AZURE_KEY];EndpointSuffix"),
            "{out}"
        );
    }

    #[test]
    fn authorization_bearer_keeps_header_name() {
        let out = redacted_text("Authorization: Bearer abc123.def456-ghi789_jkl"); // gitleaks:allow (fake fixture)
        assert_eq!(out, "Authorization: Bearer [REDACTED_SECRET:BEARER_TOKEN]");
    }

    #[test]
    fn assignments_are_redacted_but_not_numbers() {
        assert_eq!(
            redacted_text("password=hunter2hunter2"), // gitleaks:allow (fake fixture)
            "password=[REDACTED_SECRET:ASSIGNED_SECRET]"
        );
        assert_eq!(
            redacted_text("export DB_SECRET: \"s3cr3t-value-123\""), // gitleaks:allow (fake fixture)
            "export DB_SECRET: \"[REDACTED_SECRET:ASSIGNED_SECRET]\""
        );
        assert_eq!(
            redacted_text("API_TOKEN=abcDEF123456"), // gitleaks:allow (fake fixture)
            "API_TOKEN=[REDACTED_SECRET:ASSIGNED_SECRET]"
        );
        for harmless in [
            "max_tokens = 4096",
            "token_budget: 120000",
            "password=${DB_PASSWORD}",
            "secret=<your-secret>",
            "token: None",
        ] {
            assert_eq!(redacted_text(harmless), harmless);
        }
    }

    #[test]
    fn url_credentials_keep_user_and_host() {
        let out = redacted_text("DATABASE_URL=postgres://app:p4ssw0rd@db.internal:5432/main"); // gitleaks:allow (fake fixture)
        assert!(
            out.contains("postgres://app:[REDACTED_SECRET:URL_CREDENTIALS]@db.internal"),
            "{out}"
        );
        assert_eq!(
            redacted_text("https://example.com:8080/path"),
            "https://example.com:8080/path"
        );
    }

    #[test]
    fn credit_cards_need_a_valid_luhn_sum() {
        let out = redacted_text("card 4111 1111 1111 1111 expires"); // gitleaks:allow (fake fixture)
        assert_eq!(out, "card [REDACTED_SECRET:CREDIT_CARD] expires");
        assert_eq!(
            redacted_text("order 4111111111111112 shipped"),
            "order 4111111111111112 shipped"
        );
        assert_eq!(redacted_text("id 1234567890123456"), "id 1234567890123456");
    }

    #[test]
    fn entropy_heuristic_flags_random_tokens_near_key_names() {
        let line = "the api key for staging is Zk93FqLw0xN2pQvR7sTuY4aB8cDe"; // gitleaks:allow (fake fixture)
        let out = redact(line.as_bytes());
        assert_eq!(out.findings.len(), 1);
        assert_eq!(out.findings[0].kind, "HIGH_ENTROPY_SECRET");
        assert!(!String::from_utf8_lossy(&out.bytes).contains("Zk93Fq"));

        // No key-like word on the line, or a hash line, or low entropy: left alone.
        for harmless in [
            "build artifact Zk93FqLw0xN2pQvR7sTuY4aB8cDe uploaded",
            "cache key sha256 Zk93FqLw0xN2pQvR7sTuY4aB8cDe",
            "token aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1",
            "token src/components/very_long_directory_name_here.rs",
        ] {
            assert_eq!(redacted_text(harmless), harmless);
        }
    }

    #[test]
    fn entropy_heuristic_can_be_turned_off() {
        let scrubber =
            SecretPiiScrubber::default().with_patterns(PatternSet::builtin().with_entropy(None));
        let line = b"api key: Zk93FqLw0xN2pQvR7sTuY4aB8cDe"; // gitleaks:allow (fake fixture)
        assert!(
            scrubber
                .scan_and_apply(line, SensitivityTier::Internal)
                .findings
                .is_empty()
        );
    }

    #[test]
    fn overlapping_findings_merge_and_redact_fully() {
        // The assignment value overlaps the Stripe key match and extends past it.
        let text = "secret=sk_live_abcdefghijklmnop1234_tailtailtail done"; // gitleaks:allow (fake fixture)
        let out = redact(text.as_bytes());
        assert_eq!(out.findings.len(), 1, "{:?}", out.findings);
        let s = String::from_utf8(out.bytes).unwrap();
        assert!(!s.contains("tailtail"), "{s}");
        assert!(!s.contains("abcdefgh"), "{s}");
        assert!(s.ends_with(" done"));
    }

    #[test]
    fn custom_pattern_sets_replace_the_defaults() {
        let set = PatternSet::empty()
            .with_pattern(SecretPattern::new("ACME_TOKEN", r"acme_[0-9a-f]{8}").unwrap());
        let scrubber = SecretPiiScrubber::default().with_patterns(set);
        let out = scrubber.scan_and_apply(
            b"acme_deadbeef and AKIAIOSFODNN7EXAMPLE", // gitleaks:allow (fake fixture)
            SensitivityTier::Internal,
        );
        assert_eq!(
            String::from_utf8(out.bytes).unwrap(),
            "[REDACTED_SECRET:ACME_TOKEN] and AKIAIOSFODNN7EXAMPLE" // gitleaks:allow (fake fixture)
        );
        let trimmed = PatternSet::builtin().without_kind("SSN");
        assert!(!trimmed.kinds().any(|k| k == "SSN"));
        assert!(trimmed.kinds().any(|k| k == "AWS_KEY"));
    }

    #[test]
    fn clean_input_is_returned_unchanged() {
        let out = redact(b"fn main() { println!(\"hello\"); }");
        assert!(out.findings.is_empty());
        assert_eq!(out.bytes, b"fn main() { println!(\"hello\"); }");
    }
}
