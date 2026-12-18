use serde::{Deserialize, Serialize};

/// Pure synchronous token estimate with a worst-case byte-level upper bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenEstimate {
    pub estimated: u64,
    pub worst_case_upper_bound: u64,
}

impl TokenEstimate {
    pub const ZERO: Self = Self {
        estimated: 0,
        worst_case_upper_bound: 0,
    };
}

/// Pure synchronous tokenizer estimator (supports exact offline BPE wrappers or calibrated heuristics).
pub trait TokenEstimator: Send + Sync {
    fn id(&self) -> &str;
    fn estimate(&self, text: &str) -> TokenEstimate;
}

/// Conservative heuristic estimator defending against base64, minified code, CJK, and multi-byte UTF-8 spikes.
#[derive(Clone, Debug, Default)]
pub struct DefaultHeuristicEstimator;

impl TokenEstimator for DefaultHeuristicEstimator {
    fn id(&self) -> &str {
        "heuristic.v1"
    }

    fn estimate(&self, text: &str) -> TokenEstimate {
        if text.is_empty() {
            return TokenEstimate::ZERO;
        }

        let mut ascii_bytes = 0u64;
        let mut non_ascii_chars = 0u64;
        let mut max_no_ws_run = 0u64;
        let mut cur_no_ws_run = 0u64;

        for ch in text.chars() {
            if ch.is_ascii() {
                ascii_bytes += 1;
                if ch.is_ascii_whitespace() {
                    max_no_ws_run = max_no_ws_run.max(cur_no_ws_run);
                    cur_no_ws_run = 0;
                } else {
                    cur_no_ws_run += 1;
                }
            } else {
                non_ascii_chars += 1;
                cur_no_ws_run += ch.len_utf8() as u64;
            }
        }
        max_no_ws_run = max_no_ws_run.max(cur_no_ws_run);

        // Strictly monotone on prefixes so binary search in segmenter/assembler never oscillates.
        let dense_unbroken = max_no_ws_run > 64;
        let ascii_est = if dense_unbroken {
            ascii_bytes.div_ceil(2)
        } else {
            ascii_bytes.div_ceil(3)
        };
        let non_ascii_est = non_ascii_chars.saturating_mul(2);
        let estimated = ascii_est.saturating_add(non_ascii_est).max(1);

        let worst_case_upper_bound = content_upper_bound(text).max(estimated);

        TokenEstimate {
            estimated,
            worst_case_upper_bound,
        }
    }
}

/// A bound on the tokens any current tokenizer (including Claude's, which counts more than
/// `o200k_base`) needs for `text`, read from what the text is made of. It is far tighter than one
/// token per byte for prose and stays at about one token per byte where a tokenizer does badly.
///
/// - A single space and a word of up to 12 letters cost 0.4 token per character (2.5 characters
///   per token; English runs at 3.3 to 4).
/// - A run of digits, a run that mixes letters and digits (hex, base64, hashes) or letters beyond
///   12 in a row (base64 without digits), each ASCII symbol, and each other whitespace character
///   cost a token per character.
/// - A run of spaces costs half a token per space plus one.
/// - A non-ASCII character costs a token per UTF-8 byte (CJK and emoji at their worst).
pub fn content_upper_bound(text: &str) -> u64 {
    // Tenths of a token.
    let mut tenths = 0u64;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_alphanumeric() {
            let mut len = 1u64;
            let mut has_digit = c.is_ascii_digit();
            while let Some(n) = chars.next_if(char::is_ascii_alphanumeric) {
                len += 1;
                has_digit |= n.is_ascii_digit();
            }
            let dense = has_digit || len > 12;
            tenths += len * if dense { 10 } else { 4 };
        } else if c == ' ' {
            let mut n = 1u64;
            while chars.next_if_eq(&' ').is_some() {
                n += 1;
            }
            tenths += if n == 1 { 4 } else { 5 * n + 10 };
        } else if c.is_ascii() {
            tenths += 10;
        } else {
            tenths += 10 * c.len_utf8() as u64;
        }
    }
    tenths.div_ceil(10).max(u64::from(!text.is_empty()))
}

/// Which token estimator a host wants. Parse it from config with `str::parse`.
///
/// `Auto` picks the most accurate estimator this build has: the `o200k_base` tokenizer when the
/// `bpe` feature is on, the heuristic otherwise. The tokenizer is about 10x slower per byte than
/// the heuristic (roughly 7 to 12 MB/s against 900 MB/s), costs 60 ms once to load, and counts
/// within a few percent for current models; the heuristic can miss by 50% either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum EstimatorChoice {
    #[default]
    Auto,
    Heuristic,
    O200kBase,
    Cl100kBase,
}

impl EstimatorChoice {
    /// The accepted names, for error messages.
    pub const NAMES: &'static str = "auto, heuristic, o200k_base or cl100k_base";

    /// Builds the estimator. Fails when the choice needs the `bpe` feature and this build lacks it.
    pub fn build(self) -> Result<std::sync::Arc<dyn TokenEstimator>, crate::error::KernelError> {
        use std::sync::Arc;
        match self {
            Self::Heuristic => Ok(Arc::new(DefaultHeuristicEstimator)),
            #[cfg(feature = "bpe")]
            Self::Auto | Self::O200kBase => {
                Ok(Arc::new(crate::bpe::TiktokenEstimator::o200k_base()?))
            }
            #[cfg(feature = "bpe")]
            Self::Cl100kBase => Ok(Arc::new(crate::bpe::TiktokenEstimator::cl100k_base()?)),
            #[cfg(not(feature = "bpe"))]
            Self::Auto => Ok(Arc::new(DefaultHeuristicEstimator)),
            #[cfg(not(feature = "bpe"))]
            Self::O200kBase | Self::Cl100kBase => Err(crate::error::KernelError::InvalidConfig(
                "this build has no tokenizer: enable the `bpe` feature".to_owned(),
            )),
        }
    }
}

impl std::str::FromStr for EstimatorChoice {
    type Err = crate::error::KernelError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "heuristic" => Ok(Self::Heuristic),
            "o200k_base" | "o200k" => Ok(Self::O200kBase),
            "cl100k_base" | "cl100k" => Ok(Self::Cl100kBase),
            other => Err(crate::error::KernelError::InvalidConfig(format!(
                "unknown token estimator `{other}`: expected {}",
                Self::NAMES
            ))),
        }
    }
}

/// Configurable character-divisor estimator useful for testing mid-session model/tokenizer switches (`I7`).
#[derive(Clone, Debug)]
pub struct CharDivEstimator {
    pub estimator_id: String,
    pub chars_per_token: u64,
}

impl CharDivEstimator {
    pub fn new(estimator_id: impl Into<String>, chars_per_token: u64) -> Self {
        Self {
            estimator_id: estimator_id.into(),
            chars_per_token: chars_per_token.max(1),
        }
    }
}

impl TokenEstimator for CharDivEstimator {
    fn id(&self) -> &str {
        &self.estimator_id
    }

    fn estimate(&self, text: &str) -> TokenEstimate {
        if text.is_empty() {
            return TokenEstimate::ZERO;
        }
        let chars = text.chars().count() as u64;
        let estimated = chars.div_ceil(self.chars_per_token).max(1);
        let worst_case_upper_bound = (text.len() as u64).max(estimated);
        TokenEstimate {
            estimated,
            worst_case_upper_bound,
        }
    }
}

/// Smallest multiplier a calibrator holds (0.5x), in basis points.
pub const MIN_MULTIPLIER_BPS: u64 = 5_000;
/// Largest multiplier a calibrator holds (4x), in basis points.
pub const MAX_MULTIPLIER_BPS: u64 = 40_000;
/// Samples a calibrator needs before its multiplier moves.
pub const MIN_CALIBRATION_SAMPLES: usize = 3;
/// Most recent samples the median is taken over.
const CALIBRATION_WINDOW: usize = 16;
/// Fraction of the gap closed per sample when the target is above the multiplier: 1/2.
const RISE_DIVISOR: u64 = 2;
/// Fraction of the gap closed per sample when the target is below the multiplier: 1/8.
const FALL_DIVISOR: u64 = 8;

/// Token counts a provider reports for one request. Hosts fill in what the provider gave.
///
/// Providers disagree on what the input count includes. Anthropic reports `input_tokens`
/// without the cached parts, so the cache read and cache write counts must be added. OpenAI's
/// `prompt_tokens` already includes cached tokens: pass it as `input` and leave the cache counts
/// at zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProviderUsage {
    /// Input tokens that were neither read from nor written to the cache.
    pub input: u64,
    /// Input tokens served from the prompt cache.
    pub cache_read: u64,
    /// Input tokens written to the prompt cache.
    pub cache_write: u64,
}

impl ProviderUsage {
    #[must_use]
    pub const fn new(input: u64, cache_read: u64, cache_write: u64) -> Self {
        Self {
            input,
            cache_read,
            cache_write,
        }
    }

    /// Every input token of the request.
    #[must_use]
    pub const fn total_input(&self) -> u64 {
        self.input
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_write)
    }
}

/// Closed-loop token multiplier calibrated from real provider input-token counts.
///
/// The multiplier is in integer basis points (`10_000` = 1.0x) for cross-platform determinism and
/// stays within `[MIN_MULTIPLIER_BPS, MAX_MULTIPLIER_BPS]`, so an estimator that counts too many
/// tokens is corrected downward as well as upward.
///
/// It is built to resist noise. The multiplier follows the median of the last 16 ratios, so one
/// outlier does not move it, and it does not move until it has seen
/// [`MIN_CALIBRATION_SAMPLES`] samples. It rises fast (half the gap per sample) and falls slowly
/// (an eighth), because an underestimate risks a provider overflow while an overestimate only
/// folds early. A provider's overflow reply is hard evidence and moves it at once
/// ([`Self::observe_overflow`]).
///
/// Keep one calibrator per estimator and model (see [`TokenCalibrators`]): a model switch must not
/// inherit the previous ratio.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "CalibratorWire")]
pub struct TokenCalibrator {
    pub multiplier_bps: u64,
    pub observations: u64,
    recent: Vec<u64>,
}

#[derive(Deserialize)]
struct CalibratorWire {
    multiplier_bps: u64,
    observations: u64,
    #[serde(default)]
    recent: Vec<u64>,
}

impl From<CalibratorWire> for TokenCalibrator {
    fn from(wire: CalibratorWire) -> Self {
        let skip = wire.recent.len().saturating_sub(CALIBRATION_WINDOW);
        Self {
            multiplier_bps: wire
                .multiplier_bps
                .clamp(MIN_MULTIPLIER_BPS, MAX_MULTIPLIER_BPS),
            observations: wire.observations,
            recent: wire
                .recent
                .into_iter()
                .skip(skip)
                .map(|r| r.clamp(MIN_MULTIPLIER_BPS, MAX_MULTIPLIER_BPS))
                .collect(),
        }
    }
}

impl Default for TokenCalibrator {
    fn default() -> Self {
        Self {
            multiplier_bps: 10_000,
            observations: 0,
            recent: Vec::new(),
        }
    }
}

impl TokenCalibrator {
    pub fn new() -> Self {
        Self::default()
    }

    fn ratio_bps(estimated: u64, actual: u64) -> u64 {
        (u128::from(actual) * 10_000)
            .div_ceil(u128::from(estimated))
            .clamp(
                u128::from(MIN_MULTIPLIER_BPS),
                u128::from(MAX_MULTIPLIER_BPS),
            ) as u64
    }

    fn record(&mut self, ratio: u64) {
        if self.recent.len() >= CALIBRATION_WINDOW {
            self.recent.remove(0);
        }
        self.recent.push(ratio);
        self.observations = self.observations.saturating_add(1);
    }

    /// Records one provider reading: `estimated` is the raw estimate of the whole payload that
    /// was sent, and `actual` the provider's input-token count for that same payload.
    ///
    /// `estimated` must cover everything the provider counted: the messages, the system prompt
    /// and the tool definitions. If the host leaves out a large part of what it sent (a big
    /// system prompt, say), the ratio reads too high and the multiplier is inflated. Do not
    /// apply the multiplier to the estimate before passing it in. For providers with prompt
    /// caching, build `actual` with [`ProviderUsage::total_input`] or use [`Self::observe_usage`].
    ///
    /// Readings with a zero estimate or count are ignored.
    pub fn observe_provider_usage(&mut self, estimated: u64, actual: u64) {
        if estimated == 0 || actual == 0 {
            return;
        }
        self.record(Self::ratio_bps(estimated, actual));
        if self.recent.len() < MIN_CALIBRATION_SAMPLES {
            return;
        }
        let mut sorted = self.recent.clone();
        sorted.sort_unstable();
        let target = sorted[sorted.len() / 2];
        let current = self
            .multiplier_bps
            .clamp(MIN_MULTIPLIER_BPS, MAX_MULTIPLIER_BPS);
        self.multiplier_bps = if target > current {
            let gap = target - current;
            current + gap.div_ceil(RISE_DIVISOR)
        } else {
            let gap = current - target;
            current - (gap / FALL_DIVISOR).max(1).min(gap)
        };
    }

    /// The most recent readings, oldest first, as provider count over estimate in basis points
    /// (10,000 is 1.0x), clamped to the multiplier range. At most the last 16 are kept.
    pub fn recent_ratios_bps(&self) -> &[u64] {
        &self.recent
    }

    /// Records a provider reading given as its usage parts. See [`Self::observe_provider_usage`].
    pub fn observe_usage(&mut self, estimated: u64, usage: &ProviderUsage) {
        self.observe_provider_usage(estimated, usage.total_input());
    }

    /// Records a request the provider rejected as too large, where the provider's count
    /// `actual` (or a bound on it) is known for the payload estimated as `estimated`. The
    /// multiplier rises to at least that ratio at once.
    pub fn observe_overflow(&mut self, estimated: u64, actual: u64) {
        if estimated == 0 || actual == 0 {
            return;
        }
        let ratio = Self::ratio_bps(estimated, actual);
        self.record(ratio);
        self.multiplier_bps = self
            .multiplier_bps
            .clamp(MIN_MULTIPLIER_BPS, MAX_MULTIPLIER_BPS)
            .max(ratio);
    }

    /// Whether the multiplier rests on real provider readings: it has seen
    /// [`MIN_CALIBRATION_SAMPLES`] of them, or a provider rejected a prompt as too large. Until
    /// then the 1.0x multiplier is a guess, and a hard fit check should use
    /// [`TokenEstimate::worst_case_upper_bound`] instead.
    pub fn is_calibrated(&self) -> bool {
        self.recent.len() >= MIN_CALIBRATION_SAMPLES
            || self.observations >= MIN_CALIBRATION_SAMPLES as u64
            || self.multiplier_bps != 10_000
    }

    pub fn calibrate(&self, raw_estimate: u64) -> u64 {
        raw_estimate
            .saturating_mul(
                self.multiplier_bps
                    .clamp(MIN_MULTIPLIER_BPS, MAX_MULTIPLIER_BPS),
            )
            .div_ceil(10_000)
    }
}

/// Calibrators keyed by estimator and model, such as `"heuristic.v1/claude-sonnet"`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCalibrators {
    by_key: std::collections::BTreeMap<String, TokenCalibrator>,
}

impl TokenCalibrators {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The calibrator for `key`, created at 1.0x if it has not been seen.
    pub fn entry(&mut self, key: &str) -> &mut TokenCalibrator {
        self.by_key.entry(key.to_owned()).or_default()
    }

    /// A copy of the calibrator for `key`; 1.0x if it has not been seen.
    #[must_use]
    pub fn get(&self, key: &str) -> TokenCalibrator {
        self.by_key.get(key).cloned().unwrap_or_default()
    }

    pub fn observe(&mut self, key: &str, estimated: u64, actual: u64) {
        self.entry(key).observe_provider_usage(estimated, actual);
    }

    #[must_use]
    pub fn calibrate(&self, key: &str, raw_estimate: u64) -> u64 {
        self.by_key
            .get(key)
            .map_or(raw_estimate, |c| c.calibrate(raw_estimate))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenBudget {
    pub max_tokens: u64,
    pub safety_margin_tokens: u64,
    pub safety_margin_bps: u64,
    pub page_token_limit: u32,
}

impl Default for TokenBudget {
    fn default() -> Self {
        Self {
            max_tokens: 128_000,
            safety_margin_tokens: 2_048,
            safety_margin_bps: 500, // 5%
            page_token_limit: 1_200,
        }
    }
}

impl TokenBudget {
    /// A budget of `max_tokens` with the default margin and page size.
    #[must_use]
    pub fn new(max_tokens: u64) -> Self {
        Self {
            max_tokens,
            ..Self::default()
        }
    }

    /// Sets the safety margin: a fixed token count plus a share in basis points.
    #[must_use]
    pub fn with_safety_margin(mut self, tokens: u64, bps: u64) -> Self {
        self.safety_margin_tokens = tokens;
        self.safety_margin_bps = bps;
        self
    }

    /// Sets how many tokens one recall page may hold.
    #[must_use]
    pub fn with_page_token_limit(mut self, tokens: u32) -> Self {
        self.page_token_limit = tokens;
        self
    }

    pub fn effective_limit(&self, calibrator: &TokenCalibrator) -> u64 {
        let pct_reserve = self.max_tokens.saturating_mul(self.safety_margin_bps) / 10_000;
        let reserve = self
            .safety_margin_tokens
            .max(pct_reserve)
            .min(self.max_tokens / 2);
        let usable = self.max_tokens.saturating_sub(reserve);
        // A multiplier below 1.0x lowers the calibrated counts but never raises the limit.
        usable.saturating_mul(10_000) / calibrator.multiplier_bps.clamp(10_000, MAX_MULTIPLIER_BPS)
    }

    pub fn calibrated_count(&self, est: TokenEstimate, calibrator: &TokenCalibrator) -> u64 {
        calibrator.calibrate(est.estimated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fed(cal: &mut TokenCalibrator, n: usize, estimated: u64, actual: u64) {
        for _ in 0..n {
            cal.observe_provider_usage(estimated, actual);
        }
    }

    #[test]
    fn calibrator_does_not_move_before_the_minimum_sample_count() {
        let mut cal = TokenCalibrator::new();
        fed(&mut cal, MIN_CALIBRATION_SAMPLES - 1, 1000, 2000);
        assert_eq!(cal.multiplier_bps, 10_000);
        fed(&mut cal, 1, 1000, 2000);
        assert!(cal.multiplier_bps > 10_000);
    }

    #[test]
    fn calibrator_rises_fast_and_converges_up() {
        let mut cal = TokenCalibrator::new();
        fed(&mut cal, 8, 1000, 1400);
        assert!(cal.multiplier_bps >= 13_900, "{}", cal.multiplier_bps);
        assert!(cal.multiplier_bps <= 14_000);
    }

    #[test]
    fn calibrator_corrects_downward_but_slowly() {
        let mut cal = TokenCalibrator::new();
        fed(&mut cal, 20, 10_000, 8_000);
        assert!(cal.multiplier_bps < 8_500, "{}", cal.multiplier_bps);
        assert!(cal.multiplier_bps >= 8_000, "{}", cal.multiplier_bps);
        fed(&mut cal, 200, 10_000, 1_000);
        assert_eq!(cal.multiplier_bps, MIN_MULTIPLIER_BPS);
        // Slow: five samples after a rise do not undo it.
        let mut cal = TokenCalibrator::new();
        fed(&mut cal, 10, 1000, 1500);
        let high = cal.multiplier_bps;
        fed(&mut cal, 3, 1000, 1000);
        assert!(cal.multiplier_bps > high - 1_000, "{}", cal.multiplier_bps);
    }

    #[test]
    fn one_outlier_does_not_set_the_multiplier() {
        let mut cal = TokenCalibrator::new();
        fed(&mut cal, 6, 1000, 1000);
        cal.observe_provider_usage(1000, 40_000);
        assert_eq!(cal.multiplier_bps, 10_000);
        let mut fresh = TokenCalibrator::new();
        fresh.observe_provider_usage(1000, 40_000);
        assert_eq!(
            fresh.multiplier_bps, 10_000,
            "a first sample alone never moves it"
        );
    }

    #[test]
    fn overflow_evidence_moves_the_multiplier_at_once_and_is_bounded() {
        let mut cal = TokenCalibrator::new();
        cal.observe_overflow(1000, 1500);
        assert_eq!(cal.multiplier_bps, 15_000);
        cal.observe_overflow(1, u64::MAX);
        assert_eq!(cal.multiplier_bps, MAX_MULTIPLIER_BPS);
        cal.observe_overflow(1000, 1200);
        assert_eq!(
            cal.multiplier_bps, MAX_MULTIPLIER_BPS,
            "never lowered by an overflow"
        );
    }

    #[test]
    fn deserializing_clamps_a_hostile_multiplier() {
        let cal: TokenCalibrator = serde_json::from_str(
            r#"{"multiplier_bps":18446744073709551615,"observations":1,"recent":[0,99999999]}"#,
        )
        .unwrap();
        assert_eq!(cal.multiplier_bps, MAX_MULTIPLIER_BPS);
        assert_eq!(cal.calibrate(1000), 4000);
        assert_eq!(
            cal.calibrate(u64::MAX),
            u64::MAX.div_ceil(10_000),
            "saturates instead of wrapping"
        );
        let low: TokenCalibrator =
            serde_json::from_str(r#"{"multiplier_bps":0,"observations":0}"#).unwrap();
        assert_eq!(low.multiplier_bps, MIN_MULTIPLIER_BPS);
        assert_eq!(low.calibrate(1000), 500);
    }

    #[test]
    fn usage_parts_are_summed_with_saturation() {
        let usage = ProviderUsage::new(100, 9_000, 400);
        assert_eq!(usage.total_input(), 9_500);
        assert_eq!(ProviderUsage::new(u64::MAX, 5, 5).total_input(), u64::MAX);
        let mut cal = TokenCalibrator::new();
        for _ in 0..4 {
            cal.observe_usage(5_000, &usage);
        }
        assert!(
            cal.multiplier_bps > 10_000,
            "cache reads count toward the actual total"
        );
    }

    #[test]
    fn calibrators_are_kept_per_key() {
        let mut set = TokenCalibrators::new();
        for _ in 0..6 {
            set.observe("heuristic.v1/model-a", 1000, 2000);
        }
        assert!(set.get("heuristic.v1/model-a").multiplier_bps > 10_000);
        assert_eq!(set.get("heuristic.v1/model-b").multiplier_bps, 10_000);
        assert_eq!(set.calibrate("heuristic.v1/model-b", 1000), 1000);
        assert!(set.calibrate("heuristic.v1/model-a", 1000) > 1000);
    }

    #[test]
    fn heuristic_handles_empty_cjk_and_dense_base64() {
        let est = DefaultHeuristicEstimator;
        assert_eq!(est.estimate(""), TokenEstimate::ZERO);
        let cjk = est.estimate("你好世界你好世界");
        assert!(cjk.estimated >= 8);
        assert!(cjk.worst_case_upper_bound >= cjk.estimated);
        assert_eq!(cjk.worst_case_upper_bound, 24, "a token per byte for CJK");

        let b64 = "A".repeat(200);
        let dense = est.estimate(&b64);
        assert!(dense.estimated >= 100);
    }

    #[cfg(feature = "bpe")]
    #[test]
    fn calibration_fully_applies_to_the_tokenizer_estimate() {
        // The target model may count 1.3x o200k; the bound is meant to cover that.
        let est = EstimatorChoice::O200kBase.build().unwrap();
        let text =
            "The quick brown fox reviewed the Atlas budget and filed ticket 4711. ".repeat(50);
        let raw = est.estimate(&text);
        let mut cal = TokenCalibrator::new();
        fed(&mut cal, 40, raw.estimated, raw.estimated * 13 / 10);
        let calibrated = crate::assembler::calibrated_tokens(&text, est.as_ref(), &cal);
        assert!(
            calibrated >= raw.estimated * 125 / 100 && calibrated <= raw.estimated * 135 / 100,
            "raw {} calibrated {calibrated}",
            raw.estimated
        );
        assert!(
            raw.worst_case_upper_bound >= calibrated,
            "the upper bound covers the 1.3x the target model was found to count"
        );
    }

    #[test]
    fn estimator_choice_parses_and_rejects_unknown_names() {
        assert_eq!(
            "auto".parse::<EstimatorChoice>().unwrap(),
            EstimatorChoice::Auto
        );
        assert_eq!(
            "O200K_base".parse::<EstimatorChoice>().unwrap(),
            EstimatorChoice::O200kBase
        );
        let err = "gpt5".parse::<EstimatorChoice>().unwrap_err().to_string();
        assert!(err.contains("gpt5") && err.contains("o200k_base"), "{err}");
        assert_eq!(
            EstimatorChoice::Heuristic.build().unwrap().id(),
            "heuristic.v1"
        );
    }
}

#[cfg(test)]
mod upper_bound_tests {
    use super::*;

    fn prose() -> String {
        "The quick brown fox jumps over the lazy dog while the committee reviewed the budget. "
            .repeat(60)
    }

    #[test]
    fn prose_gets_a_modest_bound_and_dense_text_stays_near_a_token_per_byte() {
        let est = DefaultHeuristicEstimator;
        let p = prose();
        let e = est.estimate(&p);
        assert!(
            e.worst_case_upper_bound * 10 <= e.estimated * 14,
            "prose bound {} over estimate {}",
            e.worst_case_upper_bound,
            e.estimated
        );
        assert!(e.worst_case_upper_bound >= e.estimated);

        let b64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0MTIzNDU2Nzg5/+=".repeat(40);
        let hex = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08".repeat(30);
        let letters = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo".repeat(40);
        let json = r#"{"a":[1,2,3],"b":{"c":"d","e":null},"f":true}"#.repeat(40);
        let cjk = "高速コンテキスト圧縮と正確なトークン計算".repeat(40);
        for (name, text) in [
            ("base64", &b64),
            ("hex", &hex),
            ("letters", &letters),
            ("json", &json),
            ("cjk", &cjk),
        ] {
            let b = est.estimate(text).worst_case_upper_bound;
            let bytes = text.len() as u64;
            assert!(b * 100 >= bytes * 80, "{name}: bound {b} for {bytes} bytes");
        }
    }

    #[test]
    fn the_bound_never_falls_below_the_estimate_and_is_zero_only_for_nothing() {
        let est = DefaultHeuristicEstimator;
        for t in [
            "a",
            " ",
            "\n\n",
            "x".repeat(300).as_str(),
            "  \t  ",
            "é",
            "1",
        ] {
            let e = est.estimate(t);
            assert!(e.worst_case_upper_bound >= e.estimated.max(1), "{t:?}");
        }
        assert_eq!(content_upper_bound(""), 0);
    }

    #[cfg(feature = "bpe")]
    #[test]
    fn the_bound_covers_a_tokenizer_that_counts_more_than_o200k() {
        let heuristic = DefaultHeuristicEstimator;
        let bpe = EstimatorChoice::O200kBase.build().unwrap();
        let samples = [
            prose(),
            "pub fn validate_jwt(skew_ms: u64) -> bool { skew_ms <= 300 }\n".repeat(60),
            r#"{"status":429,"endpoint":"/v1/auth","retry":[1,2,3]}"#.repeat(60),
            "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0MTIzNDU2Nzg5".repeat(40),
            "高速コンテキスト圧縮と正確なトークン計算".repeat(40),
            "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822c".repeat(40),
        ];
        for t in &samples {
            let exact = bpe.estimate(t);
            // A target model that counts 1.5x o200k still fits under both bounds.
            let target = exact.estimated * 3 / 2;
            assert!(exact.worst_case_upper_bound >= target, "{t:.30}");
            assert!(
                heuristic.estimate(t).worst_case_upper_bound >= target,
                "heuristic {t:.30}"
            );
        }
    }
}
