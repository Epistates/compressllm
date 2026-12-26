//! Conservative, read-only extraction of necessary conditions. The recognizer
//! sees neither the model proposal nor any observation until parsing is over.
use super::*;
use regex::Regex;
use std::sync::LazyLock;

/// The host chooses a specific version of a named rule, an action verb and
/// literal field names. No aliases, conversions or tool values are inferred.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionRequest {
    pub key: String,
    #[serde(with = "notes::rendered")]
    pub evidence: HandleId,
    pub action: String,
    pub fields: BTreeMap<String, ObservationField>,
}

/// A draft has no policy authority. Quotes in condition order come from the
/// kernel. The reader still needs the entire rule, including its prerequisites.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ConditionDraft {
    Candidate {
        #[serde(with = "notes::rendered")]
        evidence: HandleId,
        conditions: Vec<FieldCondition>,
        quotes: Vec<String>,
        corroborated: bool,
    },
    /// Unsupported, incomplete or conflicting instructions.
    Review,
    /// The proposal and source-derived constraints differ.
    Disagreement,
    /// The pinned rule or a prerequisite is unavailable.
    Recheck,
}

impl SessionKernel {
    /// Extract comparisons before an observation arrives. If given an independent
    /// proposal, require an exact, order-insensitive match with no extra entries.
    pub fn extract_conditions(
        &self,
        branch: BranchId,
        request: &ConditionRequest,
        proposal: Option<&[FieldCondition]>,
    ) -> Result<ConditionDraft, KernelError> {
        let b = self.branch(branch)?;
        if !work::valid_key(&request.key)
            || !decision::valid_fields(&request.fields)
            || request
                .fields
                .keys()
                .any(|f| f.bytes().any(|b| b.is_ascii_uppercase()))
            || !(1..=48).contains(&request.action.len())
            || !request.action.bytes().all(|c| c.is_ascii_lowercase())
        {
            return Err(KernelError::InvalidConfig(
                "invalid condition request".into(),
            ));
        }
        let Some(rules) = self.decision_rules(b, &RuleSelector::Key(request.key.clone()), None)
        else {
            return Ok(ConditionDraft::Recheck);
        };
        if rules[0].handle != request.evidence {
            return Ok(ConditionDraft::Recheck);
        }
        match self.partial_rules(b, &rules) {
            Some(false) => {}
            Some(true) => return Ok(ConditionDraft::Review),
            None => return Ok(ConditionDraft::Recheck),
        }
        let Some((conditions, quotes)) =
            recognize(request, rules[0].text.as_deref().unwrap_or_default())
        else {
            return Ok(ConditionDraft::Review);
        };
        if let Some(proposed) = proposal
            && (proposed.len() != conditions.len()
                || !conditions.iter().all(|c| proposed.contains(c)))
        {
            return Ok(ConditionDraft::Disagreement);
        }
        Ok(ConditionDraft::Candidate {
            evidence: request.evidence,
            conditions,
            quotes,
            corroborated: proposal.is_some(),
        })
    }
}

// The entire statement must match. In particular, a mention in a question,
// example, suggestion, negation, or alternative is not a necessary condition.
fn recognize(
    request: &ConditionRequest,
    source: &str,
) -> Option<(Vec<FieldCondition>, Vec<String>)> {
    static HEAD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"^([a-z]+)(?: via [a-z0-9_-]+)?(?: to the [a-z]+(?: [a-z]+)?)?",
            r" only (?:when|if|with) (.+)$"
        ))
        .unwrap()
    });
    static UNLESS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(?:do not|never) ([a-z]+) unless (.+)$").unwrap());
    static EXPIRES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^this rule expires on (?:a |the )?[a-z]+(?: [a-z]+){0,2} change$").unwrap()
    });
    let mut conditions = Vec::new();
    let mut quotes = Vec::new();
    let mut add = |c: FieldCondition, quote: &str| {
        if conditions.len() >= 16
            || !c.test.accepts(request.fields.get(&c.field))
            || conditions.contains(&c)
        {
            return None;
        }
        conditions.push(c);
        quotes.push(quote.to_owned());
        Some(())
    };
    for (i, quote) in source.lines().enumerate() {
        let line = quote
            .strip_suffix('.')
            .unwrap_or(quote)
            .to_ascii_lowercase();
        if i == 0 {
            let header = if let Some(rest) = line.strip_prefix("for ") {
                let scope = request.key.to_ascii_lowercase().replace('/', " ");
                let tail = rest.strip_prefix(&scope)?;
                tail.strip_prefix(", ").or_else(|| tail.strip_prefix(' '))?
            } else {
                &line
            };
            if let Some(test) = prohibition(header, &request.action) {
                add(test, quote)?;
                continue;
            }
            let captures = HEAD.captures(header).or_else(|| UNLESS.captures(header))?;
            if captures[1] != request.action {
                return None;
            }
            let body = captures[2].replace(" but ", " and ");
            let mut parts = body.split(" and ").peekable();
            while let Some(part) = parts.next() {
                let (field, test) = comparison(part)?;
                // Shared trailing noun in "at least 2 but fewer than 5 items".
                let field = match field {
                    Some(name) => name,
                    None => {
                        let (name, next) = comparison(parts.peek()?)?;
                        if matches!(next, FieldTest::Is(_)) {
                            return None;
                        }
                        name?
                    }
                };
                add(
                    FieldCondition {
                        field: field.into(),
                        test,
                    },
                    quote,
                )?;
            }
        } else if !EXPIRES.is_match(&line) {
            add(prohibition(&line, &request.action)?, quote)?;
        }
    }
    consistent(&conditions).then_some((conditions, quotes))
}

// Only invert a single predicate. The complement of a range or integer
// equality needs a disjunction, which a DecisionGuard cannot represent.
fn prohibition(line: &str, action: &str) -> Option<FieldCondition> {
    use FieldTest::*;
    static DIRECT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:never|do not) ([a-z]+) (?:while|if|when) (.+)$").unwrap()
    });
    static INVERSE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^if (.+), (?:do not|never|you must not) ([a-z]+)$").unwrap());
    static EXCLUSION: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^([a-z_][a-z0-9_]*) or during (?:a |the )?[a-z]+$").unwrap());
    let (verb, clause) = if let Some(c) = DIRECT.captures(line) {
        (c.get(1)?.as_str(), c.get(2)?.as_str())
    } else {
        let c = INVERSE.captures(line)?;
        (c.get(2)?.as_str(), c.get(1)?.as_str())
    };
    if verb != action {
        return None;
    }
    // "Never ... while A or during B" implies !A. The reader still checks B.
    let clause = EXCLUSION
        .captures(clause)
        .and_then(|c| c.get(1))
        .map_or(clause, |m| m.as_str());
    let (field, test) = comparison(clause)?;
    let test = match test {
        Is(b) => Is(!b),
        Gt(n) => Le(n),
        Ge(n) => Lt(n),
        Le(n) => Gt(n),
        Lt(n) => Ge(n),
        Eq(_) => return None,
    };
    Some(FieldCondition {
        field: field?.to_owned(),
        test,
    })
}

fn comparison(part: &str) -> Option<(Option<&str>, FieldTest)> {
    use FieldTest::*;
    fn operator(words: &str, n: i64) -> Option<FieldTest> {
        Some(match words {
            ">" | "more than" | "greater than" | "above" => Gt(n),
            ">=" | "at least" | "no fewer than" => Ge(n),
            "<" | "less than" | "fewer than" | "strictly fewer than" | "below" => Lt(n),
            "<=" | "at most" | "no more than" => Le(n),
            "=" | "==" | "exactly" => Eq(n),
            _ => return None,
        })
    }
    let (first, rest) = part.split_once(' ').unwrap_or((part, ""));
    match (first, rest) {
        ("not", name) if !name.is_empty() => return Some((Some(name), Is(false))),
        (name, "is false" | "= false") => return Some((Some(name), Is(false))),
        (name, "is true" | "= true" | "") => return Some((Some(name), Is(true))),
        _ => {}
    }
    // Require canonical signed integers. Never round a decimal or strip units.
    let number = |s: &str| s.parse::<i64>().ok().filter(|n| n.to_string() == s);
    let (left, last) = part.rsplit_once(' ')?;
    if let Some(n) = number(last) {
        if let Some(test) = operator(left, n) {
            return Some((None, test));
        }
        let (field, op) = left.split_once(' ')?;
        return Some((
            Some(field),
            operator(op.strip_prefix("is ").unwrap_or(op), n)?,
        ));
    }
    let (op, n) = left.rsplit_once(' ')?;
    Some((Some(last), operator(op, number(n)?)?))
}

// Check feasibility in the discrete domain, including strict bounds at i64 limits.
fn consistent(conditions: &[FieldCondition]) -> bool {
    use FieldTest::*;
    let mut ranges = BTreeMap::new();
    for c in conditions {
        let (lower, upper) = ranges
            .entry(&c.field)
            .or_insert((i64::MIN as i128, i64::MAX as i128));
        let (lo, hi) = match c.test {
            Is(b) => (b as i128, b as i128),
            Eq(n) => (n as i128, n as i128),
            Gt(n) => (n as i128 + 1, i128::MAX),
            Ge(n) => (n as i128, i128::MAX),
            Lt(n) => (i128::MIN, n as i128 - 1),
            Le(n) => (i128::MIN, n as i128),
        };
        *lower = (*lower).max(lo);
        *upper = (*upper).min(hi);
        if lower > upper {
            return false;
        }
    }
    !conditions.is_empty()
}
