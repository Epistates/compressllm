//! One reader, independent sources. Model an exact FIFO of prior checkpoints
//! by age, since each interval contains exactly one new checkpoint.
use super::*;

const N: usize = 64;
const GAPS: &[usize] = &[1, 2, 5, 1, 8, 3, 1, 4];

fn task(i: usize) -> String {
    format!("project-{i}/docs")
}

fn check(i: usize) -> String {
    format!("project-{i}/test")
}

fn capture(t: &mut Trace, through: &mut usize) -> Projection {
    let events = t.host.drain_event_log();
    assert!(!events.is_empty());
    *through += events.len();
    Projection::capture(&t.host, *through)
}

fn frame(request: &Request, reply: Vec<u8>) -> [String; 2] {
    [encode(request), reply].map(|v| String::from_utf8(v).unwrap())
}

// A keyed result must never be mistaken for a complete view, even on a miss.
fn item(current: &Projection, key: &str) -> [String; 2] {
    let point = &current.stamp.point;
    let value = current.rows.get(key);
    let hash = |k: &str, v: Option<&Row>| blake3::hash(&encode(&(k, v))).to_hex().to_string();
    let wire = encode(&(point, key, value, hash(key, value)));
    let (received, name, row, digest): (Point, String, Option<Row>, String) =
        serde_json::from_slice(&wire).unwrap();
    assert_eq!(received, *point);
    assert_eq!(name, key);
    assert_eq!(hash(&name, row.as_ref()), digest);
    assert_eq!(row.as_ref(), value);
    assert!(receive(None, point, &wire).is_none());
    frame(&Request::Item(point, key), wire)
}

// Per-reader server state between polls. For each live row, keep only the
// position of its unchanged ancestor in the acknowledged view, if any.
struct Survivors {
    base: Stamp,
    positions: Vec<Option<usize>>,
}

impl Survivors {
    fn new(ack: &Projection) -> Self {
        Self {
            base: ack.stamp.clone(),
            positions: (0..ack.rows.len()).map(Some).collect(),
        }
    }

    fn advance(&mut self, before: &Rows, after: &Rows) {
        assert_eq!(self.positions.len(), before.len());
        let mut prior = before.iter().zip(&self.positions).peekable();
        self.positions = after
            .iter()
            .map(|(key, value)| {
                while prior.peek().is_some_and(|((k, _), _)| *k < key) {
                    prior.next();
                }
                let ((k, row), position) = *prior.peek()?;
                if k == key && row == value {
                    *position
                } else {
                    None
                }
            })
            .collect();
    }

    fn reply(&self, current: &Projection) -> Vec<u8> {
        assert_eq!(self.positions.len(), current.rows.len());
        let mut keep: Vec<(usize, usize)> = vec![];
        let mut rows = Rows::new();
        for ((key, row), &position) in current.rows.iter().zip(&self.positions) {
            if let Some(i) = position {
                if let Some((_, end)) = keep.last_mut()
                    && *end == i
                {
                    *end += 1;
                } else {
                    keep.push((i, i + 1));
                }
            } else {
                rows.insert(key.clone(), row.clone());
            }
        }
        encode(&Reply {
            result: current.stamp.clone(),
            data: Data::Retain {
                base: self.base.clone(),
                keep,
                rows,
            },
        })
    }
}

fn poll(
    old: Option<&Projection>,
    current: &Projection,
    survivors: &Survivors,
) -> serde_json::Value {
    let point = &current.stamp.point;
    let whole = full(current);
    assert_eq!(receive(None, point, &whole).as_ref(), Some(current));
    let mut result = json!({"fresh":frame(&Request::Read(point), whole.clone())});
    if let Some(old) = old {
        let request = Request::Update(point, &old.stamp);
        let patch = changes(old, current, true);
        assert_eq!(receive(Some(old), point, &patch).as_ref(), Some(current));
        result["hit"] = json!(frame(&request, patch));
        let kept = survivors.reply(current);
        assert_eq!(receive(Some(old), point, &kept).as_ref(), Some(current));
        result["positions"] = json!(frame(&request, kept));
        // Evicted bases get a full response in the same round trip.
        result["miss"] = json!(frame(&request, whole));
    }
    result
}

fn simulate(gaps: &[usize], mut emit: impl FnMut(serde_json::Value)) {
    let mut config = SessionConfig::new(TenantKey::from_bytes([78; 32]));
    config.session_tag = "independent".into();
    config.budget = TokenBudget::new(1024).with_safety_margin(0, 0);
    let mut t = Trace {
        host: SessionKernel::new(config).unwrap(),
        cuts: vec![],
    };
    t.host.enable_event_log();
    let mut sources = Vec::new();
    for i in 0..N {
        let source = t.turn(
            format!("Update project {i} docs once its tests pass."),
            false,
        );
        t.annotate(
            &task(i),
            WorkKind::Obligation {
                after: Some(check(i)),
            },
        );
        let rev = t.host.branch(MAIN).unwrap().workspace_revision();
        let proof = t.verify(&check(i), rev, &format!("project {i} passed"), false);
        sources.push((source, proof));
    }
    let mut through = 0;
    let mut client = capture(&mut t, &mut through);
    assert_eq!(client.rows.len(), N * 2);
    let mut survivors = Survivors::new(&client);
    let mut updates = gaps.iter().cycle();
    let mut next = *updates.next().unwrap();
    emit(json!({"step":0,"poll":poll(None,&client,&survivors),"item":item(&client,&task(0))}));
    for step in 1..=N {
        let before = view(&t.host);
        let i = (step * 37) % N;
        let (source, proof) = sources[i];
        let key = task(i);
        assert_eq!(client.rows[&key].2, "due");
        let (change, expected) = match step % 5 {
            0 => {
                t.host
                    .redact_blob(source, RedactionReason::Compliance)
                    .unwrap();
                ("revoke_task", None)
            }
            1 | 4 => {
                t.host
                    .redact_blob(proof, RedactionReason::Compliance)
                    .unwrap();
                ("revoke_check", Some("waiting"))
            }
            2 => {
                t.turn(format!("Project {i} docs complete."), false);
                t.annotate(&key, WorkKind::Resolved);
                ("resolve", Some("resolved"))
            }
            _ => {
                t.turn(format!("Project {i} now needs signoff."), false);
                t.annotate(
                    &key,
                    WorkKind::Obligation {
                        after: Some(format!("project-{i}/approval")),
                    },
                );
                ("replace", Some("waiting"))
            }
        };
        let current = capture(&mut t, &mut through);
        assert_eq!(current.rows.get(&key).map(|row| row.2.as_str()), expected);
        survivors.advance(&before, &current.rows);
        drop(before);
        let mut record = json!({"step":step,"change":change,"item":item(&current,&key)});
        if step == next || step == N {
            record["poll"] = poll(Some(&client), &current, &survivors);
            record["stale"] = json!(0);
            client = current;
            survivors = Survivors::new(&client);
            next += updates.next().unwrap();
        } else {
            record["stale"] = json!(
                client
                    .rows
                    .iter()
                    .filter(|(key, row)| { row.2 == "due" && current.rows.get(*key) != Some(*row) })
                    .count()
            );
        }
        emit(record);
    }
}

pub(super) fn run() {
    for (name, gaps) in [("every", &[1][..]), ("irregular", GAPS)] {
        simulate(gaps, |mut record| {
            record["schedule"] = json!(name);
            println!("{record}");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_indices_survive_insertions_replacements_and_deletions() {
        let cuts = trace(8, true, true);
        for start in 0..cuts.len() - 1 {
            let ack = &cuts[start].current;
            let mut retained = Survivors::new(ack);
            for pair in cuts[start..].windows(2) {
                let target = &pair[1].current;
                retained.advance(&pair[0].current.rows, &target.rows);
                let wire = retained.reply(target);
                let point = &target.stamp.point;
                assert_eq!(receive(Some(ack), point, &wire).as_ref(), Some(target));
                assert!(receive(None, point, &wire).is_none());
                let mut reply: Reply = serde_json::from_slice(&wire).unwrap();
                let Data::Retain { keep, .. } = &mut reply.data else {
                    unreachable!()
                };
                keep.push((0, usize::MAX));
                assert!(receive(Some(ack), point, &encode(&reply)).is_none());
            }
        }
    }

    #[test]
    fn stale_due_rows_persist_only_until_the_next_poll() {
        for gaps in [&[1][..], GAPS] {
            let mut last = 0;
            simulate(gaps, |record| {
                let step = record["step"].as_u64().unwrap();
                if !record["poll"].is_null() {
                    last = step;
                }
                if step > 0 {
                    assert_eq!(record["stale"], step - last);
                }
            });
            assert_eq!(last, N as u64);
        }
    }
}
