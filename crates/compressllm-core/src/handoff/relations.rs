//! Recover relationships from the visible text on each fold. Keys influence
//! selection only. No inferred fact or role is ever written to the artifact.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;
use smallvec::SmallVec;

use super::{Record, TurnRole, line_outcome};

macro_rules! pattern {
    ($name:ident, $($s:literal),+) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new(concat!($($s),+)).unwrap());
    };
}

pattern!(
    ITEM,
    r"(?i)^(?:\d{1,2}|[a-z]|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)[:.)]\s"
);
pattern!(
    LIST,
    r"(?i)\b(?:options?|shortlist|choices?|candidates?|alternatives?|quotes?|proposals?)\b"
);
pattern!(
    PICK,
    r"(?i)\b(?:go with|pick|choose|chose|prefer|select|cheapest|most expensive|",
    r"(?:first|second|third|fourth|last) (?:one|quote|option|choice)|shortlist|recommended)\b"
);
pattern!(
    QUALIFIER,
    r"(?i)^(?:except\b|exception\b|unless\b|only if\b|only when\b|provided that\b|but only\b|otherwise\b|excluding\b)"
);
pattern!(
    TENTATIVE,
    r"(?i)\b(?:proposed?|suggested|floated|tentative|preliminary|rough estimate|",
    r"not final|hypothetical|show me|what changed|not a real decision|for comparison|different project|not ours|no change|park that)\b"
);
pattern!(
    ASSIGN,
    r"(?i)\b(?:owns|owners?|ownership|assign(?:ed|ing)?|reassign\w*|responsible|",
    r"belongs to|tak(?:es|ing|en) over|hand(?:ed|ing) off|reports to|route questions|is our|in charge)\b"
);
pattern!(
    RULE,
    r"(?i)\b(?:must|never|do not|don't|doesn't|always|without|no longer|until|unless|",
    r"except\w*|only if|only when|exempt\w*|rule|policy|requirement|forbidden|cannot|prohibited|lifted)\b"
);
pattern!(
    CHANGE,
    r"(?i)\b(?:correct(?:ion|ed)|amendment|revision|instead|overr(?:ide|uled)|",
    r"revert\w*|replac\w*|reassigned|supersed\w*|changed?|switch\w*|moves? from|is now|no longer|lifted|retract\w*)\b"
);
pattern!(
    DECISION,
    r"(?i)\b(?:decid\w*|decision|agreed|approved|signed off|selected|adopted|",
    r"will use|going with|settled on|pinned to|mandatory|final|deadline|cap of|limited to|due on)\b"
);
pattern!(
    DEPENDS,
    r"(?i)\b(?:blocked by|waiting (?:for|on)|depends on|requires)\b"
);
pattern!(ISSUE, r"\b[A-Z][A-Z0-9_]*-[0-9]+\b|#[0-9]+\b");
pattern!(
    STATUS,
    r"(?i)\b(?:blocked|unblocked|pending|open|reopened|done|merged|closed|",
    r"in progress|in review|complete\w*|waiting|depends|requires|started|shipped|resolved)\b"
);
pattern!(
    CONDITIONAL,
    r"(?i)\b(?:if|unless|except|when|until|provided|only|assuming)\b"
);
pattern!(SCOPED, r"(?i)\b(?:for|in|on|at|during|under|within)\b");
pattern!(
    SUBJECT,
    r"(?i)^(.{1,100}?)\s+(?:is|are|was|changed|moved|moves|will be|has been|must be|should be)\s+"
);
pattern!(
    LEAD,
    r"(?i)^(?:correction|update|change|revision|decision)(?: on| for| to)?[:\s]+"
);

fn body(text: &str) -> &str {
    text.strip_prefix("- ").unwrap_or(text)
}

fn list_end(records: &[Record<'_>], i: usize) -> Option<usize> {
    let header = &records[i];
    if !matches!(header.role, TurnRole::User | TurnRole::Assistant) || !header.text.ends_with(':') {
        return None;
    }
    let bullets = LIST.is_match(header.text);
    let n = records[i + 1..]
        .iter()
        .take_while(|r| {
            r.role == header.role
                && (ITEM.is_match(r.text)
                    || bullets && (r.text.starts_with("- ") || r.text.starts_with("* ")))
        })
        .count();
    (n >= 2).then_some(i + 1 + n)
}

fn topic(text: &str) -> BTreeSet<String> {
    crate::ranking::terms(text)
        .filter(|t| {
            t.len() >= 2
                && !matches!(
                    t.as_str(),
                    "original"
                        | "option"
                        | "options"
                        | "one"
                        | "quote"
                        | "from"
                        | "we"
                        | "our"
                        | "here"
                        | "shortlist"
                        | "list"
                        | "first"
                        | "second"
                        | "third"
                        | "fourth"
                        | "choice"
                )
        })
        .take(32)
        .collect()
}

#[derive(Default)]
struct Topics(VecDeque<(usize, BTreeSet<String>)>);

impl Topics {
    fn add(&mut self, id: usize, words: BTreeSet<String>) {
        if self.0.len() == 32 {
            self.0.pop_front();
        }
        self.0.push_back((id, words));
    }

    // A tie cannot be resolved by proximity alone.
    fn unique(&self, query: &BTreeSet<String>, minimum: usize) -> Option<usize> {
        let mut best = None;
        let mut score = 0;
        for (id, words) in &self.0 {
            let hits = query.intersection(words).count();
            if hits > score {
                best = Some(*id);
                score = hits;
            } else if hits == score {
                best = None;
            }
        }
        best.filter(|_| score >= minimum)
    }

    fn choice(&self, text: &str) -> Option<usize> {
        let query = topic(text);
        if self.0.len() == 1
            && query.iter().all(|s| {
                matches!(
                    s.as_str(),
                    "go" | "let"
                        | "choose"
                        | "select"
                        | "use"
                        | "pick"
                        | "prefer"
                        | "last"
                        | "cheapest"
                )
            })
        {
            return Some(self.0[0].0);
        }
        self.unique(&query, 1)
    }
}

pattern!(
    TAKEOVER,
    r"(?i)\btak(?:en|es|ing) over (?:the )?(.{1,80}?) from\b"
);
pattern!(
    SCOPE_EDIT,
    r"(?i)\b(?:add|remove|exclude|include|extend|applies to|lifted|exception|exempt)\b"
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Field {
    Owner,
    Status,
    Value,
    Rule,
    Options,
    Other,
}

impl Field {
    fn as_str(self) -> &'static str {
        match self {
            Field::Owner => "owner",
            Field::Status => "status",
            Field::Value => "value",
            Field::Rule => "rule",
            Field::Options => "options",
            Field::Other => "other",
        }
    }
}

/// Each edge points to an earlier node. A required source travels with its
/// dependent. A revision retires superseded state under budget pressure.
struct Node {
    rows: Range<usize>,
    field: Field,
    subject_key: String,
    rank: u8,
    requires: SmallVec<usize, 1>,
    revises: Option<usize>,
}

impl Node {
    fn single(i: usize, rank: u8, subject_key: String) -> Self {
        Self {
            rows: i..i + 1,
            field: Field::Other,
            subject_key,
            rank,
            requires: SmallVec::new(),
            revises: None,
        }
    }
}

fn infer_subject_key(text: &str, field: Field) -> String {
    if let Some(s) = subject(text, field) {
        return s;
    }
    let structural = crate::packing::extract_structural_subjects(text);
    if let Some(first) = structural.into_iter().next() {
        return first.to_ascii_lowercase();
    }
    "general".to_owned()
}

fn subject(text: &str, field: Field) -> Option<String> {
    if CONDITIONAL.is_match(text) {
        return None;
    }
    let cleaned = LEAD.replace(text, "");
    if matches!(field, Field::Owner | Field::Status) {
        if let Some(id) = ISSUE.find(&cleaned) {
            // A mentioned dependency is not the subject. Bare issue numbers
            // can refer to different repositories in a single conversation.
            if id.start() != 0 || id.as_str().starts_with('#') {
                return None;
            }
            let predicate = &cleaned[id.end()..];
            let before_links = DEPENDS.split(predicate).next().unwrap_or_default();
            let scope = before_links
                .to_ascii_lowercase()
                .replace("in progress", "")
                .replace("in review", "");
            if ISSUE.is_match(before_links) || SCOPED.is_match(&scope) {
                return None;
            }
            return Some(id.as_str().to_owned());
        }
        if let Some(m) = TAKEOVER.captures(text) {
            return Some(m[1].trim().to_lowercase());
        }
    }
    let captures = SUBJECT.captures(&cleaned)?;
    if SCOPED.is_match(&cleaned[captures.get(0)?.end()..]) {
        return None;
    }
    let subject = captures[1].trim().to_lowercase();
    let subject = subject.strip_prefix("the ").unwrap_or(&subject);
    if subject.len() < 3 || matches!(subject, "that" | "this" | "there" | "they") {
        return None;
    }
    Some(subject.to_owned())
}

fn classify(text: &str) -> Option<(Field, u8)> {
    if text.len() > 512 || text.ends_with('?') || TENTATIVE.is_match(text) {
        return None;
    }
    if ISSUE.is_match(text) && STATUS.is_match(text) {
        Some((Field::Status, 16))
    } else if ASSIGN.is_match(text) {
        Some((Field::Owner, 16))
    } else if RULE.is_match(text) {
        Some((Field::Rule, if CHANGE.is_match(text) { 17 } else { 14 }))
    } else if CHANGE.is_match(text) {
        Some((Field::Value, 16))
    } else if DECISION.is_match(text) {
        Some((Field::Value, 14))
    } else {
        None
    }
}

/// Track only user assertions. Lookup by field prevents an assignment
/// from superseding a task status with the same issue ID.
#[derive(Default)]
struct Claims {
    rules: Topics,
    latest: BTreeMap<Field, BTreeMap<String, usize>>,
}

impl Claims {
    fn link(&mut self, id: usize, node: &mut Node, text: &str, next: Option<&Record<'_>>) {
        let Some((field, rank)) = classify(text) else {
            return;
        };
        node.rank = rank;
        node.field = field;
        if field == Field::Rule {
            // An edit verb or a generic word like "must" supplies no
            // evidence about which policy is being amended.
            let mut terms = topic(text);
            terms.retain(|word| !RULE.is_match(word) && !SCOPE_EDIT.is_match(word));
            if SCOPE_EDIT.is_match(text) {
                node.requires.extend(self.rules.unique(&terms, 2));
            }
            self.rules.add(id, terms);
            return;
        }
        // An attached qualification can make the plain subject ambiguous.
        if next.is_some_and(|r| r.role == TurnRole::User && QUALIFIER.is_match(body(r.text))) {
            return;
        }
        let Some(key) = subject(text, field) else {
            return;
        };
        let current = self.latest.entry(field).or_default();
        if field == Field::Status
            && let Some(dep) = DEPENDS.find(text)
        {
            for issue in ISSUE.find_iter(&text[dep.end()..]) {
                if issue.as_str() != key
                    && let Some(&source) = current.get(issue.as_str())
                {
                    node.requires.push(source);
                }
            }
        }
        let previous = current.insert(key, id);
        if field == Field::Status || CHANGE.is_match(text) || TAKEOVER.is_match(text) {
            node.revises = previous;
        }
    }
}

#[derive(Default)]
pub(super) struct Graph {
    nodes: Vec<Node>,
    roots: Vec<usize>,
    pub(super) updates: Vec<Vec<usize>>,
}

impl Graph {
    pub fn build(records: &[Record<'_>]) -> Self {
        let mut nodes: Vec<Node> = Vec::new();
        let mut lists = Topics::default();
        let mut claims = Claims::default();
        let mut latest_user: Option<usize> = None;
        let mut latest_result = None;
        let mut i = 0;
        while i < records.len() {
            let r = &records[i];
            let id = nodes.len();
            let outcome = r.role == TurnRole::Tool && line_outcome(r.text).is_some();
            let mut node = Node::single(
                i,
                r.priority(outcome),
                infer_subject_key(body(r.text), Field::Other),
            );
            let text = body(r.text);
            if let Some(end) = list_end(records, i) {
                lists.add(id, topic(text));
                node.rows.end = end;
                node.field = Field::Options;
                node.rank = if r.role == TurnRole::User { 13 } else { 6 };
            } else if r.role == TurnRole::User {
                if QUALIFIER.is_match(text) && i > 0 && records[i - 1].role == r.role {
                    node.requires.extend(latest_user);
                    node.rank = 17;
                    node.field = Field::Rule;
                    // A later reference must enter through the end of the
                    // qualifier chain, or it could resurrect a broader rule.
                    for topics in [&mut lists, &mut claims.rules] {
                        if let Some((source, _)) = topics.0.back_mut()
                            && *source + 1 == id
                        {
                            *source = id;
                        }
                    }
                } else if !lists.0.is_empty()
                    && !text.ends_with('?')
                    && PICK.is_match(text)
                    && let Some(parent) = lists.choice(text)
                {
                    node.requires.push(parent);
                    node.rank = 17;
                    node.field = Field::Options;
                } else {
                    claims.link(id, &mut node, text, records.get(i + 1));
                    node.subject_key = infer_subject_key(text, node.field);
                }
            }
            if r.role == TurnRole::User {
                latest_user = Some(id);
            }
            if outcome {
                latest_result = Some(id);
            }
            i = node.rows.end;
            nodes.push(node);
        }
        if let Some(user) = latest_user {
            nodes[user].rank = 22;
        }
        if let Some(result) = latest_result {
            nodes[result].rank = 21;
        }

        Self::prioritize(nodes, records)
    }

    fn prioritize(mut nodes: Vec<Node>, records: &[Record<'_>]) -> Self {
        // An attached clause may not be discarded while its premise survives.
        let mut replaced = vec![false; nodes.len()];
        for id in nodes.iter().filter_map(|n| n.revises) {
            replaced[id] = true;
        }
        let mut covered = replaced.clone();
        let mut seen = BTreeSet::new();
        let mut roots = Vec::new();
        for (id, node) in nodes.iter_mut().enumerate().rev() {
            // A later update may have retired a dependency after it was linked.
            node.requires.retain(|target| !replaced[*target]);
            debug_assert!(node.requires.iter().all(|&target| target < id));
            if node.field != Field::Status {
                for &source in &node.requires {
                    covered[source] = true;
                }
            }
            let first = &records[node.rows.start];
            if !covered[id]
                && (node.rows.len() > 1
                    || !node.requires.is_empty()
                    || seen.insert((first.role, first.text)))
            {
                roots.push(id);
            }
        }
        roots.sort_unstable_by_key(|&id| std::cmp::Reverse((nodes[id].rank, id)));
        Self {
            nodes,
            roots,
            updates: Vec::new(),
        }
    }
}

/// Every committed addition is an atomic batch, so budget repair can remove
/// a suffix of batches without leaving a dependent behind.
pub(super) struct Selection {
    pub rows: Vec<usize>,
    pub ends: Vec<usize>,
    selected: Vec<bool>,
    costs: Vec<Option<u64>>,
}

impl Selection {
    fn new(n: usize) -> Self {
        Self {
            rows: Vec::new(),
            ends: Vec::new(),
            selected: vec![false; n],
            costs: vec![None; n],
        }
    }

    pub fn truncate(&mut self, n: usize) {
        self.ends.truncate(n);
        self.rows.truncate(self.ends.last().copied().unwrap_or(0));
    }
}

impl Graph {
    /// Offer only active roots with their supporting rows. Bound each walk,
    /// including walks through chains that share a long prefix.
    pub(super) fn candidates(&self) -> impl Iterator<Item = (usize, Vec<usize>)> + '_ {
        let mut preview = Selection::new(self.nodes.len());
        self.roots.iter().filter_map(move |&id| {
            let (_, path) = self.walk(&[id], 32, &|_| 1, &mut preview)?;
            let mut rows = Vec::new();
            for i in path {
                preview.selected[i] = false;
                rows.extend(self.nodes[i].rows.clone());
            }
            Some((id, rows))
        })
    }

    pub fn select(
        &self,
        budget: u64,
        reserve: u64,
        cost: &impl Fn(usize) -> u64,
    ) -> (Selection, u64) {
        let mut output = Selection::new(self.nodes.len());
        let mut used = 0;
        let (anchors, rest) = self
            .roots
            .split_at(self.roots.partition_point(|&i| self.nodes[i].rank >= 20));
        let mut cat_counts = BTreeMap::<String, usize>::new();
        let mut subj_counts = BTreeMap::<(String, String), usize>::new();
        for &id in rest {
            let node = &self.nodes[id];
            if node.rank < 13 {
                continue;
            }
            let cat = node.field.as_str().to_owned();
            *cat_counts.entry(cat.clone()).or_default() += 1;
            *subj_counts
                .entry((cat, node.subject_key.clone()))
                .or_default() += 1;
        }
        let fair_limit = budget.saturating_sub(reserve.max(budget / 16));
        let mut laminar =
            crate::packing::LaminarBudget::calibrated(fair_limit, &cat_counts, &subj_counts);

        for &id in anchors {
            let charge = self.try_commit(&[id], budget - used, cost, &mut output);
            used += charge;
            let node = &self.nodes[id];
            laminar.record_spend(node.field.as_str(), &node.subject_key, charge);
        }
        // Model proposals compete for space only after the protected sources.
        // Keep room for exact locators and a deterministic pass.
        let limit = budget.saturating_sub(reserve.max(budget / 8));
        for group in &self.updates {
            let charge = self.try_commit(group, limit.saturating_sub(used), cost, &mut output);
            used += charge;
            if charge > 0
                && let Some(&first_id) = group.first()
            {
                let node = &self.nodes[first_id];
                laminar.record_spend(node.field.as_str(), &node.subject_key, charge);
            }
        }
        // Laminar-matroid fair pass: enforce nested global >= field >= subject caps
        // calibrated from the active record distribution so one noisy topic cannot starve others.
        for &id in rest {
            let node = &self.nodes[id];
            if node.rank < 13 {
                continue;
            }
            let room = laminar
                .available(node.field.as_str(), &node.subject_key)
                .min(fair_limit.saturating_sub(used));
            let charge = self.try_commit(&[id], room, cost, &mut output);
            if charge > 0 {
                used += charge;
                laminar.record_spend(node.field.as_str(), &node.subject_key, charge);
            }
        }
        // Work-conserving spillover pass: fill remaining headroom in priority order.
        for &id in rest {
            let node = &self.nodes[id];
            let tier_limit = match node.rank {
                13.. => fair_limit,
                8.. => budget.saturating_sub(reserve.max(budget / 3)),
                _ => budget / 4,
            };
            let room = tier_limit.saturating_sub(used);
            let charge = self.try_commit(&[id], room, cost, &mut output);
            used += charge;
        }
        (output, used)
    }

    pub fn fill(&self, output: &mut Selection, mut room: u64, cost: &impl Fn(usize) -> u64) {
        for &id in &self.roots {
            if room == 0 {
                break;
            }
            room -= self.try_commit(&[id], room, cost, output);
        }
    }

    fn try_commit(
        &self,
        ids: &[usize],
        room: u64,
        cost: &impl Fn(usize) -> u64,
        output: &mut Selection,
    ) -> u64 {
        let Some((charge, path)) = self.walk(ids, room, cost, output) else {
            return 0;
        };
        for i in path {
            output.rows.extend(self.nodes[i].rows.clone());
        }
        output.ends.push(output.rows.len());
        charge
    }

    fn walk(
        &self,
        ids: &[usize],
        room: u64,
        cost: &impl Fn(usize) -> u64,
        output: &mut Selection,
    ) -> Option<(u64, SmallVec<usize, 4>)> {
        if room == 0 || ids.iter().all(|&id| output.selected[id]) {
            return None;
        }
        // Mark as we walk so a shared ancestor is charged once. Roll back
        // every tentative mark if the *whole* supporting subgraph won't fit.
        let mut path: SmallVec<usize, 4> = SmallVec::new();
        let mut stack: SmallVec<usize, 4> = SmallVec::from(ids);
        let mut remaining = room;
        while let Some(i) = stack.pop() {
            if output.selected[i] {
                continue;
            }
            let node = &self.nodes[i];
            let charge = *output.costs[i].get_or_insert_with(|| {
                node.rows
                    .clone()
                    .fold(0u64, |total, j| total.saturating_add(cost(j)))
            });
            if charge > remaining {
                for j in path {
                    output.selected[j] = false;
                }
                return None;
            }
            remaining -= charge;
            output.selected[i] = true;
            path.push(i);
            stack.extend(node.requires.iter().copied());
        }
        Some((room - remaining, path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ambiguous_choice_cannot_guess_the_most_recent_list() {
        let mut lists = Topics::default();
        lists.add(0, topic("Local shipping options:"));
        assert_eq!(lists.choice("Choose the second option."), Some(0));
        assert_eq!(lists.choice("For storage choose the first one."), None);
        lists.add(1, topic("International shipping options:"));
        assert_eq!(lists.choice("Choose the first one."), None);
        assert_eq!(lists.choice("For shipping choose the second one."), None);
        assert_eq!(
            lists.choice("For local shipping choose the second one."),
            Some(0)
        );
    }

    #[test]
    fn a_policy_edit_needs_a_unique_match_with_two_terms() {
        let records = [
            "The east backup policy must cover servers.",
            "The west backup policy must cover tablets.",
            "The backup policy must include laptops.",
            "The east backup policy must include phones.",
        ]
        .map(|text| Record {
            role: TurnRole::User,
            text,
            repeat: None,
        });
        let graph = Graph::build(&records);
        assert!(graph.nodes[2].requires.is_empty());
        assert_eq!(graph.nodes[3].requires.as_slice(), &[0]);
    }

    #[test]
    fn an_edit_cannot_bypass_an_existing_exception() {
        let records = [
            "The east backup policy must cover servers.",
            "Except on weekends.",
            "Only when encrypted.",
            "The east backup policy must include phones.",
        ]
        .map(|text| Record {
            role: TurnRole::User,
            text,
            repeat: None,
        });
        let graph = Graph::build(&records);
        assert_eq!(graph.nodes[3].requires.as_slice(), &[2]);
        assert_eq!(graph.roots, [3]);
        for budget in 1..4 {
            let (selected, _) = graph.select(budget, 0, &|_| 1);
            assert!(selected.rows.is_empty());
        }
        let (selected, _) = graph.select(4, 0, &|_| 1);
        assert_eq!(selected.rows.len(), 4);
    }

    #[test]
    fn failed_walks_preserve_shared_evidence_and_release_tentative_marks() {
        let records = [
            "DB-8 is pending.",
            "API-3 depends on DB-8.",
            "UI-2 requires API-3 and DB-8.",
        ]
        .map(|text| Record {
            role: TurnRole::User,
            text,
            repeat: None,
        });
        let graph = Graph::build(&records);
        assert_eq!(graph.nodes[2].requires.as_slice(), &[1, 0]);
        let unit = |_: usize| 1;
        let (mut selection, _) = graph.select(1, 0, &unit);
        graph.fill(&mut selection, 1, &unit);
        assert_eq!(selection.rows, [0, 1]);
        graph.fill(&mut selection, 1, &unit);
        assert_eq!(selection.rows, [0, 1, 2]);
    }
}
