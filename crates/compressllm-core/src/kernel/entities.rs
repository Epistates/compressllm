use super::*;

pub fn extract_salient_proper_nouns(text: &str) -> Vec<String> {
    fn is_non_entity_cap(lower: &str) -> bool {
        matches!(
            lower,
            "the"
                | "this"
                | "that"
                | "these"
                | "those"
                | "what"
                | "when"
                | "where"
                | "which"
                | "who"
                | "whom"
                | "why"
                | "how"
                | "would"
                | "could"
                | "should"
                | "does"
                | "did"
                | "has"
                | "have"
                | "had"
                | "are"
                | "was"
                | "were"
                | "monday"
                | "tuesday"
                | "wednesday"
                | "thursday"
                | "friday"
                | "saturday"
                | "sunday"
                | "january"
                | "february"
                | "march"
                | "april"
                | "may"
                | "june"
                | "july"
                | "august"
                | "september"
                | "october"
                | "november"
                | "december"
                | "session"
                | "user"
                | "assistant"
                | "system"
                | "turn"
                | "turns"
                | "note"
                | "fact"
                | "entity"
                | "based"
                | "yes"
                | "no"
                | "hey"
                | "thanks"
                | "yeah"
                | "wow"
                | "really"
                | "also"
                | "still"
                | "just"
                | "very"
                | "great"
                | "good"
                | "actually"
                | "please"
                | "remember"
                | "checking"
                | "currently"
                | "earlier"
                | "mentioned"
                | "likely"
                | "from"
                | "with"
                | "for"
                | "and"
                | "but"
                | "not"
                | "none"
                | "speaker"
        )
    }

    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for raw_tok in text.split_whitespace() {
        let stripped = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        let base = stripped
            .strip_suffix("'s")
            .or_else(|| stripped.strip_suffix("’s"))
            .unwrap_or(stripped);
        if base.chars().count() < 3 {
            continue;
        }
        let first = base.chars().next();
        if !first.is_some_and(|c| c.is_uppercase()) {
            continue;
        }
        if !base.chars().any(|c| c.is_lowercase()) && base.chars().count() > 6 {
            continue;
        }
        let lower = base.to_ascii_lowercase();
        if is_non_entity_cap(&lower) {
            continue;
        }
        if seen.insert(lower) {
            out.push(base.to_owned());
        }
    }
    out
}

fn contains_whole_word_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return false;
    }
    let hb = haystack_lower.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = haystack_lower[from..].find(needle_lower) {
        let start = from + rel;
        let end = start + needle_lower.len();
        let left_ok = start == 0 || !hb[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

fn strip_leading_brackets_and_bullets(mut s: &str) -> &str {
    loop {
        s = s
            .trim_start()
            .trim_start_matches(['-', '*', ' '])
            .trim_start();
        if let Some(rest) = s.strip_prefix('[')
            && let Some(end) = rest.find(']')
        {
            s = &rest[end + 1..];
            continue;
        }
        return s;
    }
}

fn extract_speaker_prefix(line: &str) -> Option<String> {
    let rest = strip_leading_brackets_and_bullets(line);
    let colon_idx = rest
        .char_indices()
        .take(48)
        .find(|(_, c)| *c == ':')
        .map(|(idx, _)| idx)?;
    let prefix = rest[..colon_idx].trim();
    if prefix.is_empty() || prefix.contains("//") {
        return None;
    }
    let words: Vec<&str> = prefix.split_whitespace().collect();
    if words.is_empty() || words.len() > 3 {
        return None;
    }
    if extract_salient_proper_nouns(words[0]).is_empty() {
        return None;
    }
    Some(prefix.to_owned())
}

pub(super) fn collect_speakers_from_atoms(raw_atoms: &[LogicalAtom]) -> BTreeSet<String> {
    let mut speakers = BTreeSet::new();
    for atom in raw_atoms {
        for line in atom.text.lines() {
            if let Some(spk) = extract_speaker_prefix(line) {
                speakers.insert(spk.to_ascii_lowercase());
            }
        }
    }
    speakers
}

pub(super) fn extract_clause_subject_entity(clause: &str) -> Option<String> {
    if let Some(spk) = extract_speaker_prefix(clause) {
        return Some(spk);
    }
    let rest = strip_leading_brackets_and_bullets(clause);
    let head: String = rest.chars().take(48).collect();
    extract_salient_proper_nouns(&head).into_iter().next()
}

pub(super) fn is_entity_fact_grounded_in_atoms(
    subject: &str,
    value: &str,
    raw_atoms: &[LogicalAtom],
) -> bool {
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "from", "into", "that", "this", "her", "his", "their", "she",
        "him", "they", "was", "were", "are", "has", "had", "have", "will", "did", "can", "not",
        "about", "single",
    ];
    let subj_trimmed = subject.trim();
    if subj_trimmed.is_empty() || value.trim().is_empty() {
        return false;
    }
    let mut val_tokens: Vec<String> = value
        .split(|c: char| !c.is_alphanumeric())
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| {
            (t.chars().count() >= 3 || t.chars().any(|c| c.is_ascii_digit()))
                && !STOP.contains(&t.as_str())
        })
        .collect();
    if val_tokens.is_empty() {
        let fallback = value.trim().to_ascii_lowercase();
        if !fallback.is_empty() {
            val_tokens.push(fallback);
        }
    }
    if val_tokens.is_empty() {
        return false;
    }

    let line_matches_value = |line_lower: &str| -> bool {
        val_tokens.iter().any(|tok| {
            if line_lower.contains(tok.as_str()) {
                return true;
            }
            if tok.chars().count() >= 6 {
                let stem5: String = tok.chars().take(5).collect();
                return line_lower.contains(stem5.as_str());
            }
            false
        })
    };

    let subj_lower = subj_trimmed.to_ascii_lowercase();
    let generic_subj = matches!(subj_lower.as_str(), "user" | "assistant" | "speaker");

    for atom in raw_atoms {
        let atom_lower = atom.text.to_ascii_lowercase();
        if !generic_subj && !contains_whole_word_ci(&atom_lower, &subj_lower) {
            continue;
        }
        for line in atom.text.lines() {
            let line_lower = line.to_ascii_lowercase();
            if !line_matches_value(&line_lower) {
                continue;
            }
            if let Some(spk) = extract_speaker_prefix(line)
                && !spk.eq_ignore_ascii_case(subj_trimmed)
                && !generic_subj
            {
                let after_colon = line
                    .split_once(':')
                    .map(|(_, after)| after.to_ascii_lowercase())
                    .unwrap_or_default();
                if !contains_whole_word_ci(&after_colon, &subj_lower) {
                    continue;
                }
            }
            return true;
        }
    }
    false
}

fn push_unique_entity(
    out: &mut SmallVec<EntityId, 4>,
    first_resource: &mut Option<String>,
    ent: EntityId,
) {
    if first_resource.is_none()
        && let EntityId::Resource(ref r) = ent
    {
        *first_resource = Some(r.clone());
    }
    if out.len() < 4 && !out.contains(&ent) {
        out.push(ent);
    }
}

/// Pure zero-LLM deterministic extractor populating resource paths and symbol definitions for `entity_timeline_index`.
pub fn extract_deterministic_entities(text: &str, kind: &BlobKind) -> SmallVec<EntityId, 4> {
    const EXTENSIONS: [&str; 17] = [
        ".rs", ".ts", ".tsx", ".js", ".py", ".go", ".sql", ".toml", ".yaml", ".yml", ".json",
        ".md", ".sh", ".c", ".h", ".cpp", ".java",
    ];
    let mut out: SmallVec<EntityId, 4> = SmallVec::new();
    let mut first_resource: Option<String> = None;

    if let BlobKind::CodeSnapshot { uri, .. } = kind
        && !uri.trim().is_empty()
    {
        push_unique_entity(
            &mut out,
            &mut first_resource,
            EntityId::Resource(uri.clone()),
        );
    }

    for raw_tok in text.split_whitespace() {
        if out.len() >= 4 {
            break;
        }
        let clean = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | ':'
            )
        });
        if clean.contains('/') && EXTENSIONS.iter().any(|ext| clean.ends_with(ext)) {
            push_unique_entity(
                &mut out,
                &mut first_resource,
                EntityId::Resource(clean.to_owned()),
            );
        }
    }

    for line in text.lines() {
        if out.len() >= 4 {
            break;
        }
        let trimmed = line.trim();
        for kw in ["fn ", "struct ", "enum ", "trait ", "class ", "def "] {
            let Some(pos) = trimmed.find(kw) else {
                continue;
            };
            let rest = trimmed[pos + kw.len()..].trim_start();
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if ident.len() >= 3 {
                let resource = first_resource.clone().unwrap_or_default();
                push_unique_entity(
                    &mut out,
                    &mut first_resource,
                    EntityId::Symbol {
                        resource,
                        symbol: ident,
                    },
                );
            }
        }
    }

    out
}
