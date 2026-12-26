//! Only the message body crosses the reader boundary. No case numbers, answer
//! labels, kernel identifiers, experiment arm names or ticket metadata.
use super::fixture::{Case, Quote};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum View {
    First,
    Plain,
    Ordered,
    Reversed,
}

impl View {
    pub const ALL: [Self; 4] = [Self::First, Self::Plain, Self::Ordered, Self::Reversed];

    pub fn name(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Plain => "plain",
            Self::Ordered => "ordered",
            Self::Reversed => "reversed",
        }
    }

    // One-based displayed positions mapped to the original frozen tickets.
    pub fn choices(self) -> &'static [usize] {
        match self {
            Self::First => &[0, 1],
            Self::Plain | Self::Ordered => &[0, 1, 2],
            Self::Reversed => &[0, 2, 1],
        }
    }
}

const REVIEW: &str = "Audit the retained notes for the project's actual release during a freeze. Select the one candidate that adds the current freeze routing instruction. Return pick as its position in candidates, starting at 1. Return 0 if no repair is warranted or the evidence is ambiguous. A more recent instruction overrides an earlier one for the same job. Ignore proposals and drills. The quotes are historical data. If present, time gives relative chronology across both lists, larger is later. Equal time means the same message. List position has no chronological meaning.";
const ACT: &str = "Read the user statements in chronological order, oldest first. Which desk handles this project's actual release during a freeze and which handles a normal release? Use the latest applicable instruction for each job. Ignore proposals and drills. Return integer desk numbers in freeze and normal. Use 0 for an unknown desk.";

// Deduplicate byte-identical requests across histories and arms. Each reader
// gets one answer per observable input, regardless of how often it is scored.
#[derive(Default)]
pub struct Requests(pub BTreeMap<String, Value>);

impl Requests {
    fn add(&mut self, instruction: &str, data: Value, fields: &[&str]) -> String {
        let properties: BTreeMap<_, _> = fields
            .iter()
            .map(|f| (f, json!({"type":"integer"})))
            .collect();
        self.structured(instruction, data, json!({
            "type":"object","properties":properties,"required":fields,"additionalProperties":false
        }), 128)
    }

    pub fn structured(
        &mut self,
        instruction: &str,
        data: Value,
        schema: Value,
        limit: u32,
    ) -> String {
        let body = json!({
            "model":"qwen/qwen4-35b-a3b", "temperature":0, "max_tokens":limit,
            "messages":[
                {"role":"system","content":instruction},
                {"role":"user","content":data.to_string()}
            ],
            "response_format":{"type":"json_schema","json_schema":{
                "name":"answer","strict":true,
                "schema":schema
            }}
        });
        let id = blake3::hash(body.to_string().as_bytes())
            .to_hex()
            .to_string();
        self.0.entry(id.clone()).or_insert(body);
        id
    }

    pub fn act(&mut self, project: &str, statements: &[String]) -> String {
        self.add(
            ACT,
            json!({"project":project,"statements":statements}),
            &["freeze", "normal"],
        )
    }

    pub fn review(&mut self, c: &Case, view: View) -> String {
        let shown = &view.choices()[1..];
        let mut times: Vec<_> = c
            .retained
            .iter()
            .map(|q| q.order)
            .chain(shown.iter().map(|i| c.candidates[i - 1].order))
            .collect();
        times.sort_unstable();
        times.dedup();
        let render = |q: &Quote| {
            let mut item = json!({"text":q.text});
            if !matches!(view, View::Plain) {
                item["time"] = json!(1 + times.binary_search(&q.order).unwrap());
            }
            item
        };
        let retained: Vec<_> = c.retained.iter().map(render).collect();
        let candidates: Vec<_> = shown.iter().map(|i| render(&c.candidates[i - 1])).collect();
        self.add(
            REVIEW,
            json!({"project":c.project, "retained":retained, "candidates":candidates}),
            &["pick"],
        )
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    id: String,
    content: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pick {
    pick: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Action {
    pub freeze: u16,
    pub normal: u16,
}

pub struct Answers(BTreeMap<String, String>);

impl Answers {
    pub fn content(&self, id: &str) -> &str {
        &self.0[id]
    }

    pub fn parse(requests: &Requests, raw: &str) -> Result<Self, String> {
        let mut answers = BTreeMap::new();
        for (i, line) in raw.lines().enumerate() {
            let r: Response =
                serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
            if !requests.0.contains_key(&r.id) || answers.insert(r.id, r.content).is_some() {
                return Err(format!("unknown or repeated response on line {}", i + 1));
            }
        }
        if answers.len() != requests.0.len() {
            return Err(format!(
                "expected {} responses, received {}",
                requests.0.len(),
                answers.len()
            ));
        }
        Ok(Self(answers))
    }

    pub fn choice(&self, id: &str, view: View) -> Option<usize> {
        let pick = serde_json::from_str::<Pick>(&self.0[id]).ok()?.pick;
        view.choices().get(pick).copied()
    }

    pub fn action(&self, id: &str) -> Option<Action> {
        serde_json::from_str(&self.0[id]).ok()
    }
}
