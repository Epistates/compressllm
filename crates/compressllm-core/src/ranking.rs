//! Fixed-point inference on bounded source previews. No text or embeddings in the model.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Weights for the six features returned by [EvidenceQuery::features].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceRanker {
    pub weights_v1: [i16; 6],
}

impl EvidenceRanker {
    /// Pairwise fit on the training split in the fit_ranker example.
    pub const LONGMEMEVAL: Self = Self {
        weights_v1: [1622, -115, 1035, 1700, 2106, -3182],
    };

    pub fn score(&self, features: [u8; 6]) -> i32 {
        self.weights_v1
            .iter()
            .zip(features)
            .map(|(&w, x)| i32::from(w) * i32::from(x))
            .sum()
    }
}

/// An ephemeral query. Only the first 64 content terms participate.
pub struct EvidenceQuery {
    // One bit per content term position, including repeated occurrences.
    words: BTreeMap<String, u64>,
    single_statement: bool,
}

pub(crate) fn terms(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && w.len() <= 64)
        .map(str::to_lowercase)
        .filter(|w| {
            !matches!(
                w.as_str(),
                "the"
                    | "and"
                    | "for"
                    | "what"
                    | "which"
                    | "where"
                    | "when"
                    | "who"
                    | "why"
                    | "how"
                    | "this"
                    | "that"
                    | "you"
                    | "did"
                    | "was"
                    | "are"
                    | "with"
                    | "from"
                    | "have"
                    | "had"
                    | "has"
                    | "my"
                    | "me"
                    | "it"
                    | "in"
                    | "is"
                    | "do"
                    | "at"
                    | "of"
                    | "to"
                    | "a"
                    | "an"
                    | "i"
                    | "on"
                    | "or"
                    | "as"
                    | "be"
            )
        })
}

impl EvidenceQuery {
    pub fn new(text: &str) -> Self {
        let text = crate::clip_chars(text, 2048);
        let mut words = BTreeMap::new();
        for (i, term) in terms(&text).take(64).enumerate() {
            *words.entry(term).or_default() |= 1u64 << i;
        }
        // A phrase from a follow-up instruction must not eclipse the
        // subject of an earlier question. Keep all matches in that case.
        let single_statement = crate::segment::statements(&text).nth(1).is_none();
        Self {
            words,
            single_statement,
        }
    }

    pub(crate) fn is_single_statement(&self) -> bool {
        self.single_statement
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Query positions seen in one statement and those that justify focus.
    /// A repeated word occupies all its positions in the first mask.
    pub(crate) fn matching_terms(&self, text: &str) -> (u64, u64) {
        // A single term in an unsegmented script can occur inside a
        // longer run. Keep identifier and Latin word matches exact.
        static UNSEGMENTED: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(
                r"^[\p{Han}\p{Hiragana}\p{Katakana}\p{Thai}\p{Lao}\p{Khmer}\p{Myanmar}]{2,}$",
            )
            .unwrap()
        });
        if self.words.len() == 1
            && let Some((term, &positions)) = self.words.first_key_value()
        {
            let found = if !term.is_ascii() && UNSEGMENTED.is_match(term) {
                text.contains(term)
            } else {
                terms(text).any(|word| word == *term)
            };
            return if found {
                (positions, positions)
            } else {
                (0, 0)
            };
        }
        let (matched, pairs) = self.ordered_matches(text);
        let anchored = if self.single_statement {
            pairs | (pairs >> 1)
        } else {
            matched
        };
        (matched, anchored)
    }

    /// Matched positions and the ending position of each ordered pair.
    pub(crate) fn ordered_matches(&self, text: &str) -> (u64, u64) {
        // Shifting by one finds consecutive content terms in query order.
        // An intervening non-query term resets the chain.
        let (mut matched, mut pairs, mut previous) = (0, 0, 0u64);
        for word in terms(text) {
            let positions = self.words.get(&word).copied().unwrap_or_default();
            matched |= positions;
            pairs |= (previous << 1) & positions;
            previous = positions;
        }
        (matched, pairs)
    }

    /// Coverage, density, matches of six bytes or more, count, user source, and brevity.
    /// Each feature is bounded by 100. Training and inference use the same preview.
    pub fn features(&self, text: &str, user: bool) -> [u8; 6] {
        let end = text.char_indices().nth(160).map_or(text.len(), |(i, _)| i);
        let words: BTreeSet<_> = terms(&text[..end]).collect();
        let (hits, long) = self
            .words
            .keys()
            .filter(|word| words.contains(*word))
            .fold((0usize, 0usize), |(n, long), word| {
                (n + 1, long + usize::from(word.len() >= 6))
            });
        [
            (100 * hits / self.words.len().max(1)) as u8,
            (100 * hits / words.len().max(1)) as u8,
            (20 * long.min(5)) as u8,
            (10 * hits.min(10)) as u8,
            if user { 100 } else { 0 },
            (100 - end.min(160) * 100 / 160) as u8,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phrase_positions_are_ordered_bounded_and_independent_of_ranking() {
        let q = EvidenceQuery::new("Status of the blue route and blue gate?");
        assert_eq!(q.matching_terms("BLUE gate"), (0b11010, 0b11000));
        assert_eq!(q.matching_terms("gate blue"), (0b11010, 0));
        assert_eq!(q.matching_terms("blue east gate"), (0b11010, 0));
        assert_eq!(q.matching_terms("status of blue"), (0b01011, 0b00011));
        assert_eq!(
            q.features("gate route", true),
            EvidenceQuery::new("blue route gate status").features("gate route", true)
        );
        let q = EvidenceQuery::new(&format!("{}west gate ignored", "x ".repeat(62)));
        assert_eq!(q.matching_terms("west gate").1, 3u64 << 62);
        assert_eq!(q.matching_terms("gate x ignored").1, 0);
        assert_eq!(q.matching_terms("ignored"), (0, 0));
        assert_eq!(
            EvidenceQuery::new("上线 上线").matching_terms("暂缓上线"),
            (3, 3)
        );
    }

    #[test]
    fn rank_is_bounded_and_ignores_text_outside_preview() {
        let q = EvidenceQuery::new("what is ΔΟΚΙΜΉ status?");
        let rank = EvidenceRanker {
            weights_v1: [i16::MAX; 6],
        };
        assert!(
            rank.score(q.features("δοκιμή status", false))
                > rank.score(q.features("unrelated", false))
        );
        assert_eq!(
            q.features(&format!("{} status", "測".repeat(160)), false)[3],
            0
        );
        assert_eq!(EvidenceQuery::new("").features("", false)[0], 0);
    }
}
