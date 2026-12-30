//! Pure-Rust deterministic Gregorian calendar arithmetic and English temporal query-window
//! parsing for archive-backed retrieval (zero external dependencies).

/// Civil Gregorian date (`year`, `month` `1..=12`, `day` `1..=31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CalendarDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl CalendarDate {
    /// Constructs a validated Gregorian calendar date.
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Option<Self> {
        if !(1..=12).contains(&month) {
            return None;
        }
        let max_day = days_in_month(year, month);
        if day < 1 || day > max_day {
            return None;
        }
        Some(Self { year, month, day })
    }

    /// Parses a leading `YYYY/MM/DD` or `YYYY-MM-DD` date prefix (for example
    /// `"2023/05/30 (Tue) 23:40"` or `"2023-05-30T12:00:00Z"`).
    pub fn parse_prefix(text: &str) -> Option<Self> {
        let s = text.trim_start();
        let bytes = s.as_bytes();
        if bytes.len() < 10 {
            return None;
        }
        let sep1 = bytes[4];
        let sep2 = bytes[7];
        if !matches!(sep1, b'/' | b'-') || sep1 != sep2 {
            return None;
        }
        if bytes.len() > 10 && bytes[10].is_ascii_digit() {
            return None;
        }
        let year: i32 = s[0..4].parse().ok()?;
        let month: u8 = s[5..7].parse().ok()?;
        let day: u8 = s[8..10].parse().ok()?;
        Self::from_ymd(year, month, day)
    }

    /// Days since Unix epoch (`1970-01-01 == 0`) using Howard Hinnant's `days_from_civil`.
    pub fn to_days(self) -> i64 {
        let y = i64::from(self.year) - i64::from(self.month <= 2);
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400; // [0, 399]
        let m = i64::from(self.month);
        let d = i64::from(self.day);
        let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1; // [0, 365]
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
        era * 146_097 + doe - 719_468
    }

    /// Inverse of [`CalendarDate::to_days`] using Howard Hinnant's `civil_from_days`.
    pub fn from_days(days: i64) -> Self {
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097; // [0, 146096]
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
        let mp = (5 * doy + 2) / 153; // [0, 11]
        let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
        let m = mp + if mp < 10 { 3 } else { -9 }; // [1, 12]
        let year = y + i64::from(m <= 2);
        Self {
            year: year as i32,
            month: m as u8,
            day: d as u8,
        }
    }

    /// ISO weekday number (`0 = Monday .. 6 = Sunday`).
    pub fn weekday(self) -> u8 {
        // 1970-01-01 (day 0) was Thursday (3).
        (self.to_days() + 3).rem_euclid(7) as u8
    }

    /// Returns a date shifted by `delta` days (positive or negative).
    pub fn add_days(self, delta: i64) -> Self {
        Self::from_days(self.to_days() + delta)
    }

    /// Subtracts `months` calendar months, clamping the day to the target month's length.
    pub fn sub_months(self, months: u32) -> Self {
        let total = i64::from(self.year) * 12 + i64::from(self.month - 1) - i64::from(months);
        let year = total.div_euclid(12) as i32;
        let month = (total.rem_euclid(12) + 1) as u8;
        let day = self.day.min(days_in_month(year, month));
        Self { year, month, day }
    }
}

/// Inclusive calendar window extracted from a natural-language temporal query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalWindow {
    pub start: CalendarDate,
    pub end: CalendarDate,
    pub target: CalendarDate,
    /// True when the query points at a specific moment (e.g., `"two weeks ago"`, `"last Thursday"`),
    /// false when it spans a broad range (e.g., `"in the last month"`, `"in March"`).
    pub exact_anchor: bool,
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn tokenize_lower(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

fn parse_number_token(tok: &str) -> Option<u32> {
    if let Ok(n) = tok.parse::<u32>() {
        return (1..=365).contains(&n).then_some(n);
    }
    let val = match tok {
        "a" | "an" | "one" => 1,
        "two" => 2,
        "three" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "eight" => 8,
        "nine" => 9,
        "ten" => 10,
        "eleven" => 11,
        "twelve" => 12,
        "thirteen" => 13,
        "fourteen" => 14,
        "fifteen" => 15,
        "sixteen" => 16,
        "seventeen" => 17,
        "eighteen" => 18,
        "nineteen" => 19,
        "twenty" => 20,
        "thirty" => 30,
        _ => return None,
    };
    Some(val)
}

fn parse_weekday(tok: &str) -> Option<u8> {
    match tok {
        "monday" => Some(0),
        "tuesday" => Some(1),
        "wednesday" => Some(2),
        "thursday" => Some(3),
        "friday" => Some(4),
        "saturday" => Some(5),
        "sunday" => Some(6),
        _ => None,
    }
}

fn parse_month(tok: &str) -> Option<u8> {
    match tok {
        "january" => Some(1),
        "february" => Some(2),
        "march" => Some(3),
        "april" => Some(4),
        "may" => Some(5),
        "june" => Some(6),
        "july" => Some(7),
        "august" => Some(8),
        "september" => Some(9),
        "october" => Some(10),
        "november" => Some(11),
        "december" => Some(12),
        _ => None,
    }
}

fn parse_ordinal_day(tok: &str) -> Option<u8> {
    let digits = tok
        .strip_suffix("st")
        .or_else(|| tok.strip_suffix("nd"))
        .or_else(|| tok.strip_suffix("rd"))
        .or_else(|| tok.strip_suffix("th"))
        .unwrap_or(tok);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let d: u8 = digits.parse().ok()?;
    (1..=31).contains(&d).then_some(d)
}

fn find_inline_iso_date(query: &str) -> Option<CalendarDate> {
    let bytes = query.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    for i in 0..=bytes.len() - 10 {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let next_ok = i + 10 == bytes.len() || !bytes[i + 10].is_ascii_alphanumeric();
        if prev_ok
            && next_ok
            && let Some(date) = CalendarDate::parse_prefix(&query[i..i + 10])
        {
            return Some(date);
        }
    }
    None
}

fn parse_anchor_ago(tokens: &[String], reference: CalendarDate) -> Option<TemporalWindow> {
    for i in 0..tokens.len() {
        if tokens[i] != "ago" {
            continue;
        }
        if i >= 1 && matches!(tokens[i - 1].as_str(), "day" | "days") {
            // "a couple of days ago" / "couple days ago"
            if (i >= 4 && tokens[i - 3] == "couple" && tokens[i - 2] == "of")
                || (i >= 2 && tokens[i - 2] == "couple")
            {
                let target = reference.add_days(-2);
                return Some(TemporalWindow {
                    start: reference.add_days(-4),
                    end: reference.add_days(-1),
                    target,
                    exact_anchor: true,
                });
            }
            // "a few days ago" / "few days ago"
            if (i >= 4 && tokens[i - 3] == "few" && tokens[i - 2] == "of")
                || (i >= 2 && tokens[i - 2] == "few")
            {
                let target = reference.add_days(-3);
                return Some(TemporalWindow {
                    start: reference.add_days(-6),
                    end: reference.add_days(-2),
                    target,
                    exact_anchor: true,
                });
            }
            // "<N> day(s) ago" (explicitly rejects non-numeric qualifiers like "many")
            if i >= 2
                && let Some(n) = parse_number_token(&tokens[i - 2])
            {
                let target = reference.add_days(-i64::from(n));
                let slack = if n <= 7 {
                    1
                } else if n <= 21 {
                    2
                } else {
                    3
                };
                return Some(TemporalWindow {
                    start: target.add_days(-slack),
                    end: target.add_days(slack),
                    target,
                    exact_anchor: true,
                });
            }
        } else if i >= 1 && matches!(tokens[i - 1].as_str(), "week" | "weeks") {
            if (i >= 4 && tokens[i - 3] == "couple" && tokens[i - 2] == "of")
                || (i >= 2 && tokens[i - 2] == "couple")
            {
                let target = reference.add_days(-14);
                return Some(TemporalWindow {
                    start: target.add_days(-4),
                    end: target.add_days(4),
                    target,
                    exact_anchor: true,
                });
            }
            if (i >= 4 && tokens[i - 3] == "few" && tokens[i - 2] == "of")
                || (i >= 2 && tokens[i - 2] == "few")
            {
                let target = reference.add_days(-21);
                return Some(TemporalWindow {
                    start: target.add_days(-4),
                    end: target.add_days(4),
                    target,
                    exact_anchor: true,
                });
            }
            if i >= 2
                && let Some(n) = parse_number_token(&tokens[i - 2])
            {
                let target = reference.add_days(-i64::from(n) * 7);
                let slack = if n == 1 { 3 } else { 4 };
                return Some(TemporalWindow {
                    start: target.add_days(-slack),
                    end: target.add_days(slack),
                    target,
                    exact_anchor: true,
                });
            }
        } else if i >= 1 && matches!(tokens[i - 1].as_str(), "month" | "months") {
            if (i >= 4 && tokens[i - 3] == "couple" && tokens[i - 2] == "of")
                || (i >= 2 && tokens[i - 2] == "couple")
            {
                let target = reference.sub_months(2);
                return Some(TemporalWindow {
                    start: target.add_days(-7),
                    end: target.add_days(7),
                    target,
                    exact_anchor: true,
                });
            }
            if i >= 2
                && let Some(n) = parse_number_token(&tokens[i - 2])
            {
                let target = reference.sub_months(n);
                return Some(TemporalWindow {
                    start: target.add_days(-7),
                    end: target.add_days(7),
                    target,
                    exact_anchor: true,
                });
            }
        }
    }
    None
}

fn parse_range_window(tokens: &[String], reference: CalendarDate) -> Option<TemporalWindow> {
    // "since the start/beginning of the year" / "this year"
    for win in tokens.windows(5) {
        if win[0] == "since"
            && win[1] == "the"
            && matches!(win[2].as_str(), "start" | "beginning")
            && win[3] == "of"
            && matches!(win[4].as_str(), "the" | "this")
        {
            return Some(TemporalWindow {
                start: CalendarDate::from_ymd(reference.year, 1, 1)?,
                end: reference,
                target: reference,
                exact_anchor: false,
            });
        }
    }
    if tokens.windows(2).any(|w| w[0] == "this" && w[1] == "year") {
        return Some(TemporalWindow {
            start: CalendarDate::from_ymd(reference.year, 1, 1)?,
            end: reference,
            target: reference,
            exact_anchor: false,
        });
    }

    // "last/past [<N>] day(s)/week(s)/month(s)"
    for i in 0..tokens.len() {
        if !matches!(tokens[i].as_str(), "last" | "past") {
            continue;
        }
        let has_in_or_over = (i >= 2
            && matches!(tokens[i - 2].as_str(), "in" | "over" | "during")
            && tokens[i - 1] == "the")
            || (i >= 1 && matches!(tokens[i - 1].as_str(), "in" | "over" | "during" | "the"));
        if i + 2 < tokens.len()
            && let Some(n) = parse_number_token(&tokens[i + 1])
        {
            let unit = tokens[i + 2].as_str();
            let start = match unit {
                "day" | "days" => reference.add_days(-i64::from(n) - 2),
                "week" | "weeks" => reference.add_days(-i64::from(n) * 7 - 2),
                "month" | "months" => reference.sub_months(n).add_days(-2),
                _ => continue,
            };
            return Some(TemporalWindow {
                start,
                end: reference,
                target: reference,
                exact_anchor: false,
            });
        }
        if i + 1 < tokens.len() {
            match tokens[i + 1].as_str() {
                "month" if has_in_or_over => {
                    return Some(TemporalWindow {
                        start: reference.sub_months(1).add_days(-2),
                        end: reference,
                        target: reference,
                        exact_anchor: false,
                    });
                }
                "week" if has_in_or_over => {
                    let target = reference.add_days(-7);
                    return Some(TemporalWindow {
                        start: target.add_days(-3),
                        end: target.add_days(3),
                        target,
                        exact_anchor: true,
                    });
                }
                _ => {}
            }
        }
    }

    None
}

/// Parses relative and explicit Gregorian temporal expressions from `query` relative to `reference`.
///
/// Returns `None` for non-temporal questions and duration questions such as
/// `"How many days ago did I meet Emma?"`.
pub fn parse_temporal_window(query: &str, reference: CalendarDate) -> Option<TemporalWindow> {
    if let Some(date) = find_inline_iso_date(query) {
        return Some(TemporalWindow {
            start: date.add_days(-1),
            end: date.add_days(1),
            target: date,
            exact_anchor: true,
        });
    }

    let tokens = tokenize_lower(query);
    if tokens.is_empty() {
        return None;
    }

    if let Some(win) = parse_anchor_ago(&tokens, reference) {
        return Some(win);
    }

    // Explicit "<Month> <Day>" (e.g., "May 14", "March 3rd")
    for w in tokens.windows(2) {
        if let (Some(month), Some(day)) = (parse_month(&w[0]), parse_ordinal_day(&w[1])) {
            let mut year = reference.year;
            if month > reference.month || (month == reference.month && day > reference.day) {
                year -= 1;
            }
            if let Some(date) = CalendarDate::from_ymd(year, month, day) {
                return Some(TemporalWindow {
                    start: date.add_days(-1),
                    end: date.add_days(1),
                    target: date,
                    exact_anchor: true,
                });
            }
        }
    }

    // "yesterday"
    if tokens.iter().any(|t| t == "yesterday") {
        let target = reference.add_days(-1);
        return Some(TemporalWindow {
            start: reference.add_days(-2),
            end: target,
            target,
            exact_anchor: true,
        });
    }

    // "today" / "tonight" / "this morning"
    if tokens
        .iter()
        .any(|t| matches!(t.as_str(), "today" | "tonight"))
        || tokens
            .windows(2)
            .any(|w| w[0] == "this" && w[1] == "morning")
    {
        return Some(TemporalWindow {
            start: reference,
            end: reference,
            target: reference,
            exact_anchor: true,
        });
    }

    // "last <weekday>"
    for w in tokens.windows(2) {
        if w[0] == "last"
            && let Some(target_wd) = parse_weekday(&w[1])
        {
            let cur_wd = i64::from(reference.weekday());
            let mut back = (cur_wd - i64::from(target_wd)).rem_euclid(7);
            if back == 0 {
                back = 7;
            }
            let target = reference.add_days(-back);
            return Some(TemporalWindow {
                start: target.add_days(-1),
                end: target.add_days(1),
                target,
                exact_anchor: true,
            });
        }
    }

    if let Some(win) = parse_range_window(&tokens, reference) {
        return Some(win);
    }

    // Standalone "last week" (not preceded by "in the")
    if tokens.windows(2).any(|w| w[0] == "last" && w[1] == "week") {
        let target = reference.add_days(-7);
        return Some(TemporalWindow {
            start: target.add_days(-3),
            end: target.add_days(3),
            target,
            exact_anchor: true,
        });
    }

    // "in <Month>" / "during <Month>"
    for w in tokens.windows(2) {
        if matches!(w[0].as_str(), "in" | "during")
            && let Some(month) = parse_month(&w[1])
        {
            let year = if month > reference.month {
                reference.year - 1
            } else {
                reference.year
            };
            let start = CalendarDate::from_ymd(year, month, 1)?;
            let end = CalendarDate::from_ymd(year, month, days_in_month(year, month))?;
            return Some(TemporalWindow {
                start,
                end,
                target: end.min(reference),
                exact_anchor: false,
            });
        }
    }

    None
}

/// Scores how well `date` matches `window` on `[0, 10_000]`.
///
/// Dates outside `[window.start, window.end]` return `0`.
/// Exact-anchor windows peak at `10_000` on `window.target` and decay linearly to `3_000` at the
/// edges. Range windows rise linearly from `6_000` at `window.start` to `10_000` at `window.end`.
pub fn score_date_in_window(date: CalendarDate, window: &TemporalWindow) -> u32 {
    if date < window.start || date > window.end {
        return 0;
    }
    let d = date.to_days();
    if window.exact_anchor {
        let t = window.target.to_days();
        let max_dist = (t - window.start.to_days())
            .abs()
            .max((window.end.to_days() - t).abs());
        if max_dist == 0 {
            return 10_000;
        }
        let dist = (d - t).abs().min(max_dist);
        let penalty = (dist * 7_000) / max_dist;
        (10_000 - penalty) as u32
    } else {
        let span = window.end.to_days() - window.start.to_days();
        if span <= 0 {
            return 10_000;
        }
        let pos = (d - window.start.to_days()).clamp(0, span);
        (6_000 + (pos * 4_000) / span) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_arithmetic_handles_leap_years_month_clamps_and_weekdays() {
        assert_eq!(CalendarDate::from_ymd(2024, 2, 29).unwrap().month, 2);
        assert!(CalendarDate::from_ymd(2023, 2, 29).is_none());
        assert_eq!(
            CalendarDate::from_ymd(1970, 1, 1).unwrap().weekday(),
            3 // Thursday
        );
        assert_eq!(
            CalendarDate::parse_prefix("2023/05/30 (Tue) 23:40"),
            CalendarDate::from_ymd(2023, 5, 30)
        );
        assert_eq!(
            CalendarDate::parse_prefix("2024-03-01T09:15:00Z")
                .unwrap()
                .add_days(-1),
            CalendarDate::from_ymd(2024, 2, 29).unwrap()
        );
        assert_eq!(
            CalendarDate::from_ymd(2023, 3, 31).unwrap().sub_months(1),
            CalendarDate::from_ymd(2023, 2, 28).unwrap()
        );
        assert_eq!(
            CalendarDate::from_ymd(2024, 3, 31).unwrap().sub_months(1),
            CalendarDate::from_ymd(2024, 2, 29).unwrap()
        );
    }

    #[test]
    fn parses_relative_and_explicit_temporal_queries_accurately() {
        let ref_date = CalendarDate::from_ymd(2023, 5, 30).unwrap(); // Tuesday

        let couple = parse_temporal_window(
            "I mentioned cooking something for my friend a couple of days ago. What was it?",
            CalendarDate::from_ymd(2022, 4, 12).unwrap(),
        )
        .unwrap();
        assert!(couple.exact_anchor);
        assert_eq!(couple.target, CalendarDate::from_ymd(2022, 4, 10).unwrap());
        assert!(
            score_date_in_window(CalendarDate::from_ymd(2022, 4, 10).unwrap(), &couple)
                > score_date_in_window(CalendarDate::from_ymd(2022, 4, 9).unwrap(), &couple)
        );

        let four_weeks = parse_temporal_window(
            "What was the significant milestone I mentioned four weeks ago?",
            CalendarDate::from_ymd(2023, 3, 28).unwrap(),
        )
        .unwrap();
        assert_eq!(
            four_weeks.target,
            CalendarDate::from_ymd(2023, 2, 28).unwrap()
        );
        assert!(score_date_in_window(CalendarDate::from_ymd(2023, 3, 1).unwrap(), &four_weeks) > 0);

        let two_weeks = parse_temporal_window(
            "What gardening-related activity did I do two weeks ago?",
            CalendarDate::from_ymd(2023, 5, 5).unwrap(),
        )
        .unwrap();
        assert_eq!(
            two_weeks.target,
            CalendarDate::from_ymd(2023, 4, 21).unwrap()
        );

        let last_thu =
            parse_temporal_window("How much cashback did I earn last Thursday?", ref_date).unwrap();
        assert!(last_thu.exact_anchor);
        assert_eq!(
            last_thu.target,
            CalendarDate::from_ymd(2023, 5, 25).unwrap()
        );

        let in_march =
            parse_temporal_window("How many fun runs did I miss in March?", ref_date).unwrap();
        assert!(!in_march.exact_anchor);
        assert_eq!(in_march.start, CalendarDate::from_ymd(2023, 3, 1).unwrap());
        assert_eq!(in_march.end, CalendarDate::from_ymd(2023, 3, 31).unwrap());

        let last_4m = parse_temporal_window(
            "How much did I spend on workshops in the last four months?",
            ref_date,
        )
        .unwrap();
        assert!(!last_4m.exact_anchor);
        assert_eq!(last_4m.start, CalendarDate::from_ymd(2023, 1, 28).unwrap());
        assert_eq!(last_4m.end, ref_date);

        let ytd = parse_temporal_window(
            "How much total money have I spent since the start of the year?",
            ref_date,
        )
        .unwrap();
        assert_eq!(ytd.start, CalendarDate::from_ymd(2023, 1, 1).unwrap());
        assert_eq!(ytd.end, ref_date);

        let md = parse_temporal_window("What happened on May 14th?", ref_date).unwrap();
        assert_eq!(md.target, CalendarDate::from_ymd(2023, 5, 14).unwrap());

        let iso = parse_temporal_window("Compare with 2023-04-02 notes", ref_date).unwrap();
        assert_eq!(iso.target, CalendarDate::from_ymd(2023, 4, 2).unwrap());

        // Negative checks: duration questions and non-temporal queries return None.
        assert!(
            parse_temporal_window(
                "How many days ago did I meet Emma?",
                CalendarDate::from_ymd(2023, 4, 20).unwrap(),
            )
            .is_none()
        );
        assert!(parse_temporal_window("How long ago did we deploy?", ref_date).is_none());
        assert!(parse_temporal_window("What degree did I graduate with?", ref_date).is_none());
    }
}
