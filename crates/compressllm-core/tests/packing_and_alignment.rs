use std::collections::BTreeMap;

use compressllm_core::algebra::{ProvenanceConfidence, SensitivityTier, VersionVector};
use compressllm_core::align::{SpanAligner, TaggedAtom};
use compressllm_core::overlay::{CausalEdge, CausalOverlay};
use compressllm_core::packing::{
    LaminarBudget, MAX_FOLD_PERIOD, OverlapPackConfig, SpanFragment, detect_structural_signals,
    fold_periodic_lines, fold_periodic_records, fold_periodic_text, pack_overlapping_spans,
    pack_overlapping_spans_budgeted, structural_signal_score, suffix_prefix_overlap,
};
use compressllm_core::segment::LogicalAtom;
use compressllm_core::types::{AtomId, BlobId, BlobKind, BranchId, HandleTable, SourceSpan};
use compressllm_core::{
    AuthorityTier, DefaultHeuristicEstimator, TokenEstimator, TurnRole, compact_handoff,
};
use smallvec::SmallVec;

fn make_atom(idx: u32, text: &str) -> TaggedAtom {
    let len = text.len() as u64;
    TaggedAtom {
        tag_index: idx,
        authority: AuthorityTier::ToolOutput,
        atom: LogicalAtom {
            atom_id: AtomId(u64::from(idx)),
            span: SourceSpan::new(
                BlobId([idx as u8; 32]),
                0..len,
                1..2,
                Some(AtomId(u64::from(idx))),
            )
            .unwrap(),
            text: text.to_owned(),
            label: None,
        },
        raw_tokens: 24,
        kind: BlobKind::TurnText,
        entities: SmallVec::new(),
        deps: VersionVector::new(),
    }
}

#[test]
fn periodic_cycle_folding_handles_all_periods_1_through_8_and_preserves_boundaries() {
    for period in 1..=MAX_FOLD_PERIOD {
        let mut lines = vec!["HEADER: start build session".to_owned()];
        let repeats = if period == 1 { 6 } else { 4 };
        for _ in 0..repeats {
            for offset in 0..period {
                lines.push(format!(
                    "step_{period}_{offset}: retrying connection to node-1"
                ));
            }
        }
        // Trailing partial cycle when period >= 2 must be preserved verbatim.
        if period >= 2 {
            lines.push(format!("step_{period}_0: retrying connection to node-1"));
        }
        lines.push("FOOTER: final error=ECONNRESET exit=1".to_owned());

        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let runs = fold_periodic_records(&refs, MAX_FOLD_PERIOD, |s| *s);
        let folded_run = runs
            .iter()
            .find(|r| r.is_folded())
            .unwrap_or_else(|| panic!("expected period-{period} cycle to fold"));
        assert_eq!(folded_run.period, period);
        assert_eq!(folded_run.repeats, repeats);

        let rendered = fold_periodic_lines(&refs, MAX_FOLD_PERIOD);
        assert_eq!(rendered.first().unwrap(), "HEADER: start build session");
        assert_eq!(
            rendered.last().unwrap(),
            "FOOTER: final error=ECONNRESET exit=1"
        );
        assert!(
            rendered
                .iter()
                .any(|l| l.contains(&format!("[repeated ×{repeats}]"))),
            "period {period} missing repetition marker: {rendered:?}"
        );
        assert!(
            rendered.len() < lines.len(),
            "period {period} did not shrink line count: {} vs {}",
            rendered.len(),
            lines.len()
        );
    }

    // Least-period check: A A A A A A must report period 1, not 2 or 3.
    let same = vec!["ping"; 6];
    let runs = fold_periodic_records(&same, MAX_FOLD_PERIOD, |s| *s);
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].period, 1);
    assert_eq!(runs[0].repeats, 6);

    // Convenience text wrapper preserves non-periodic text unchanged.
    let text = "alpha\nbeta\ngamma";
    assert_eq!(fold_periodic_text(text, MAX_FOLD_PERIOD), text);
}

#[test]
fn compact_handoff_folds_periodic_retry_loops_preserving_endpoints() {
    let est = DefaultHeuristicEstimator;
    let mut turns: Vec<(TurnRole, &str)> = vec![(TurnRole::User, "Run integration checks.")];
    for _ in 0..8 {
        turns.push((TurnRole::Tool, "attempting reconnect to staging-db:5432"));
        turns.push((TurnRole::Tool, "connection timed out after 500ms"));
    }
    turns.push((TurnRole::Tool, "test result: FAILED; exit=1"));

    // Force packing below raw size so periodic folding kicks in.
    let packed = compact_handoff("", turns, 120, &est);
    assert!(est.estimate(&packed).estimated <= 120);
    assert!(
        packed.contains("exit=1"),
        "missing final outcome:\n{packed}"
    );
    assert!(
        packed.contains("repeated ×8") || packed.contains("attempting reconnect"),
        "expected folded loop or preserved endpoint:\n{packed}"
    );
}

#[test]
fn overlap_graph_merges_losslessly_and_respects_order_and_budget() {
    let est = DefaultHeuristicEstimator;

    // 1. Ordered adjacent merging + containment dedup.
    let frags = vec![
        SpanFragment::new(0, "fn alpha() {\n    let x = 1;\n    let y = 2;").with_metadata("m0"),
        SpanFragment::new(1, "let y = 2;\n    let z = x + y;\n    z").with_metadata("m1"),
        SpanFragment::new(2, "let z = x + y;"), // fully contained duplicate
        SpanFragment::new(3, "    let z = x + y;\n    z\n}").with_metadata("m3"),
    ];
    let originals: Vec<String> = frags.iter().map(|f| f.text.clone()).collect();
    let cfg = OverlapPackConfig {
        min_overlap_bytes: 8,
        preserve_order: true,
        separator: "\n---\n".to_owned(),
    };
    let merged = pack_overlapping_spans(frags, &cfg);
    assert_eq!(merged.len(), 1);
    for orig in &originals {
        assert!(
            merged[0].text.contains(orig.as_str()),
            "missing literal substring {orig:?} in {:?}",
            merged[0].text
        );
    }
    assert_eq!(merged[0].metadata.as_deref(), Some("m0; m1; m3"));

    // 2. Global Factor-2 SCS greedy merging out-of-order.
    let unordered = vec![
        SpanFragment::new(0, "gamma_delta_epsilon"),
        SpanFragment::new(1, "alpha_beta_gamma_"),
        SpanFragment::new(2, "_beta_gamma_delta"),
    ];
    let scs_cfg = OverlapPackConfig {
        min_overlap_bytes: 4,
        preserve_order: false,
        separator: "\n".to_owned(),
    };
    let scs = pack_overlapping_spans(unordered.clone(), &scs_cfg);
    assert_eq!(scs.len(), 1);
    for u in &unordered {
        assert!(
            scs[0].text.contains(&u.text),
            "missing {} in {}",
            u.text,
            scs[0].text
        );
    }
    assert_eq!(scs[0].text, "alpha_beta_gamma_delta_epsilon");

    // 3. UTF-8 overlap boundary safety.
    assert_eq!(
        suffix_prefix_overlap("エラー: 接続失敗", "接続失敗 (exit=1)"),
        "接続失敗".len()
    );

    // 4. Budgeted packing strictly stays within token limit.
    let many = vec![
        SpanFragment::new(0, "first_unique_block_payload_alpha_12345"),
        SpanFragment::new(1, "second_unique_block_payload_beta_67890"),
        SpanFragment::new(2, "third_unique_block_payload_gamma_abcde"),
    ];
    for budget in [0, 5, 16, 32, 128] {
        let out = pack_overlapping_spans_budgeted(many.clone(), &cfg, budget, &est);
        assert!(
            est.estimate(&out).estimated <= budget,
            "exceeded budget {budget}: {}",
            est.estimate(&out).estimated
        );
    }
}

#[test]
fn laminar_matroid_quotas_prevent_single_topic_flood_from_starving_others() {
    let mut cat_counts = BTreeMap::new();
    cat_counts.insert("status".to_owned(), 50);
    cat_counts.insert("rule".to_owned(), 2);
    cat_counts.insert("owner".to_owned(), 2);

    let mut subj_counts = BTreeMap::new();
    subj_counts.insert(("status".to_owned(), "NOISY-1".to_owned()), 48);
    subj_counts.insert(("status".to_owned(), "QUIET-2".to_owned()), 2);
    subj_counts.insert(("rule".to_owned(), "security".to_owned()), 2);
    subj_counts.insert(("owner".to_owned(), "auth".to_owned()), 2);

    let mut budget = LaminarBudget::calibrated(300, &cat_counts, &subj_counts);
    // Each of 3 categories gets 100. Within status (2 subjects), NOISY-1 gets 50 and QUIET-2 gets 50.
    assert_eq!(budget.category_cap("status"), 100);
    assert_eq!(budget.subject_cap("status", "NOISY-1"), 50);
    assert_eq!(budget.subject_cap("status", "QUIET-2"), 50);
    assert!(budget.try_spend("status", "NOISY-1", 50));
    assert!(!budget.try_spend("status", "NOISY-1", 1));
    assert!(budget.try_spend("status", "QUIET-2", 50));
    assert!(budget.try_spend("rule", "security", 100));
    assert!(budget.try_spend("owner", "auth", 100));
    assert_eq!(budget.global_remaining(), 0);

    // End-to-end handoff: flood of 25 status updates on NOISY-1 must not displace a Rule or Owner.
    let est = DefaultHeuristicEstimator;
    let mut turns: Vec<(TurnRole, String)> = Vec::new();
    turns.push((
        TurnRole::User,
        "Rule: never deploy without signing off security review.".to_owned(),
    ));
    turns.push((
        TurnRole::User,
        "AUTH-9 owner is Elena for token rotation.".to_owned(),
    ));
    for i in 1..=25 {
        turns.push((
            TurnRole::User,
            format!("NOISY-1 is in progress step {i} awaiting mirror sync check."),
        ));
    }
    turns.push((
        TurnRole::User,
        "QUIET-2 is blocked on schema migration.".to_owned(),
    ));
    let refs: Vec<(TurnRole, &str)> = turns.iter().map(|(r, s)| (*r, s.as_str())).collect();
    let packed = compact_handoff("", refs, 160, &est);
    assert!(est.estimate(&packed).estimated <= 160);
    assert!(
        packed.contains("never deploy"),
        "rule was starved by flood:\n{packed}"
    );
    assert!(
        packed.contains("AUTH-9"),
        "owner was starved by flood:\n{packed}"
    );
}

#[test]
fn non_english_structural_records_retain_priority_over_chatter() {
    let cases = [
        ("日本語で修正 src/auth/jwt.rs:42 を確認", true),
        ("@@ -12,4 +12,6 @@\n+let retry = 3;", true),
        ("测试失败 exit=101 请检查", true),
        ("  --> src/kernel.rs:88:9", true),
        ("部署日期 2026-12-28T14:30:00", true),
        ("Fehler: TIMEOUT_MS=5000 überschritten", true),
        ("이슈 PROJ-404 처리 완료", true),
        ("validate_token() 呼び出し失敗", true),
        ("承知いたしました", false),
    ];
    for (text, expect_structural) in cases {
        let sig = detect_structural_signals(text);
        let score = structural_signal_score(text);
        if expect_structural {
            assert!(
                sig.any() && score > 0,
                "missed structural signal in: {text}"
            );
        } else {
            assert!(
                !sig.any() && score == 0,
                "false positive structural signal in: {text}"
            );
        }
    }

    // End-to-end handoff: non-English tool diagnostics beat plain filler lines under tight budget.
    let est = DefaultHeuristicEstimator;
    let mut turns = vec![(TurnRole::User, "障害の原因を確認してください。")];
    for i in 0..15 {
        turns.push((TurnRole::Tool, "確認中です少々お待ちください"));
        if i == 7 {
            turns.push((
                TurnRole::Tool,
                "失敗 src/gateway/retry.rs:118 RETRY_LIMIT=3 exit=2",
            ));
        }
    }
    let packed = compact_handoff("", turns, 80, &est);
    assert!(est.estimate(&packed).estimated <= 80);
    assert!(
        packed.contains("src/gateway/retry.rs:118") || packed.contains("RETRY_LIMIT=3"),
        "non-English structural line was dropped:\n{packed}"
    );
}

#[test]
fn multiscale_l1_aligner_catches_paraphrases_and_renames_without_false_narrow_spans() {
    let atoms = vec![
        make_atom(
            1,
            "pub fn validate_jwt_token(raw: &str, max_skew_secs: u64) -> Result<(), AuthError>",
        ),
        make_atom(
            2,
            "Adjusted retry backoff delay inside the HTTP network client for transient 503 errors",
        ),
        make_atom(3, "x *= 2; sleep_ms(x);"),
    ];
    let mut table = HandleTable::new();
    let aligner = SpanAligner::default();

    // 1. Code rename (camelCase/snake_case edit) should align to atom 1.
    let aligned_rename = aligner
        .align(
            "Renamed validateJwtToken helper accepting maxSkewSecs and returning AuthError",
            &atoms,
            BranchId::MAIN,
            &mut table,
            SensitivityTier::Internal,
            10,
            1200,
        )
        .unwrap();
    assert_eq!(
        aligned_rename.span_map.entries[0].confidence,
        ProvenanceConfidence::HighOverlapAligner
    );
    assert_eq!(
        aligned_rename.span_map.entries[0].sources[0].blob_id,
        BlobId([1u8; 32])
    );

    // 2. Paraphrased / slightly edited citation should align to atom 2.
    let aligned_para = aligner
        .align(
            "Updated retry backoff delay logic in network HTTP client for 503 responses",
            &atoms,
            BranchId::MAIN,
            &mut table,
            SensitivityTier::Internal,
            11,
            1200,
        )
        .unwrap();
    assert_eq!(
        aligned_para.span_map.entries[0].confidence,
        ProvenanceConfidence::HighOverlapAligner
    );
    assert_eq!(
        aligned_para.span_map.entries[0].sources[0].blob_id,
        BlobId([2u8; 32])
    );

    // 3. Unrelated abstract claim must still fall back honestly to EpochFallback.
    let aligned_unrelated = aligner
        .align(
            "Migrated legacy billing ledger schema to partitioned tables",
            &atoms,
            BranchId::MAIN,
            &mut table,
            SensitivityTier::Internal,
            12,
            1200,
        )
        .unwrap();
    assert_eq!(
        aligned_unrelated.span_map.entries[0].confidence,
        ProvenanceConfidence::EpochFallback
    );
    assert!(aligned_unrelated.has_epoch_fallback);

    // Direct score check: matching rename beats unrelated atom decisively.
    let s_match = aligner.similarity_bps(
        "Renamed validateJwtToken returning AuthError",
        &atoms[0].atom.text,
    );
    let s_miss = aligner.similarity_bps(
        "Renamed validateJwtToken returning AuthError",
        &atoms[2].atom.text,
    );
    assert!(s_match > aligner.overlap_threshold_bps);
    assert!(s_miss < aligner.overlap_threshold_bps);
}

#[test]
fn causal_overlay_multivalued_attrs_are_configurable_and_domain_general() {
    let mut overlay = CausalOverlay::new();
    let p1 = compressllm_core::PieceId([1u8; 32]);
    let p2 = compressllm_core::PieceId([2u8; 32]);

    // General engineering defaults accumulate instead of superseding.
    overlay.record_edge(CausalEdge::FactUpdated {
        slot: "entity:api|dependency".into(),
        value: "postgres".into(),
        piece: p1,
        turn_seq: 1,
    });
    overlay.record_edge(CausalEdge::FactUpdated {
        slot: "entity:api|dependency".into(),
        value: "redis".into(),
        piece: p2,
        turn_seq: 2,
    });
    let dossier = overlay.entity_dossier("api", 8).join("\n");
    assert!(dossier.contains("postgres") && dossier.contains("redis"));

    // Custom attribute starts single-valued, becomes multivalued after registration.
    overlay.record_edge(CausalEdge::FactUpdated {
        slot: "entity:svc|region".into(),
        value: "us-east-1".into(),
        piece: p1,
        turn_seq: 3,
    });
    overlay.record_edge(CausalEdge::FactUpdated {
        slot: "entity:svc|region".into(),
        value: "eu-west-1".into(),
        piece: p2,
        turn_seq: 4,
    });
    assert!(
        overlay
            .entity_dossier("svc", 8)
            .join("\n")
            .contains("[was: us-east-1]")
    );

    overlay.register_multivalued_attr("replica_zone");
    assert!(overlay.is_multivalued_attr("REPLICA_ZONE"));
    overlay.record_edge(CausalEdge::FactUpdated {
        slot: "entity:svc|replica_zone".into(),
        value: "zone-a".into(),
        piece: p1,
        turn_seq: 5,
    });
    overlay.record_edge(CausalEdge::FactUpdated {
        slot: "entity:svc|replica_zone".into(),
        value: "zone-b".into(),
        piece: p2,
        turn_seq: 6,
    });
    let svc = overlay.entity_dossier("svc", 8).join("\n");
    assert!(svc.contains("zone-a") && svc.contains("zone-b"));
}

#[test]
fn laminar_section_packer_preserves_all_sections_and_enforces_budget() {
    use compressllm_core::packing::{pack_markdown_sections, pack_markdown_sections_with_weights};

    let est = DefaultHeuristicEstimator;

    // 1. Within-budget passthrough is verbatim.
    let small = "## People\n- Alice | lead\n\n## Tasks\n- T-1: ship";
    assert_eq!(pack_markdown_sections(small, 200, &est), small);
    assert_eq!(pack_markdown_sections(small, 0, &est), "");

    // 2. Four ~500-token sections packed to 1,000 tokens preserve all 4 headings & body content.
    let make_section = |title: &str, prefix: &str, count: usize| -> String {
        let mut s = format!("## {title}\n");
        for i in 0..count {
            s.push_str(&format!(
                "- {prefix}-{i:02}: owner=Person{i} status=active detail=alpha_beta_gamma_delta_epsilon_zeta_eta\n"
            ));
        }
        s
    };
    let doc = [
        make_section("People & Entities", "PPL", 24),
        make_section("Rules & Scope", "RUL", 24),
        make_section("Decisions & Facts", "DEC", 24),
        make_section("Tasks & Frontier", "TSK", 24),
    ]
    .join("\n");
    assert!(est.estimate(&doc).estimated > 1500);

    let packed = pack_markdown_sections(&doc, 1000, &est);
    let used = est.estimate(&packed).estimated;
    assert!(used <= 1000, "exceeded 1000 tokens: {used}");
    for heading in [
        "## People & Entities",
        "## Rules & Scope",
        "## Decisions & Facts",
        "## Tasks & Frontier",
    ] {
        assert!(
            packed.contains(heading),
            "missing heading {heading} in:\n{packed}"
        );
    }
    for prefix in ["PPL-00", "RUL-00", "DEC-00", "TSK-00"] {
        assert!(
            packed.contains(prefix),
            "missing entry {prefix} in:\n{packed}"
        );
    }

    // 3. Water-filling redistributes surplus from a tiny section to larger sections.
    let unbalanced = format!("## Tiny\n- one\n\n{}", make_section("Big", "BIG", 30));
    let wb = pack_markdown_sections(&unbalanced, 400, &est);
    assert!(est.estimate(&wb).estimated <= 400);
    assert!(wb.contains("- one"));
    let big_lines = wb.lines().filter(|l| l.starts_with("- BIG-")).count();
    assert!(
        big_lines > 10,
        "expected surplus to fund >10 BIG lines, got {big_lines}"
    );

    // 4. Custom weights allocate proportionally more lines to higher-weighted sections.
    let weighted_doc = [
        make_section("Minor Notes", "MIN", 20),
        make_section("Critical Decisions", "CRT", 20),
    ]
    .join("\n");
    let weighted = pack_markdown_sections_with_weights(
        &weighted_doc,
        400,
        &est,
        &[("minor", 1), ("critical", 4)],
    );
    assert!(est.estimate(&weighted).estimated <= 400);
    let min_lines = weighted.lines().filter(|l| l.starts_with("- MIN-")).count();
    let crt_lines = weighted.lines().filter(|l| l.starts_with("- CRT-")).count();
    assert!(
        crt_lines > min_lines,
        "expected critical ({crt_lines}) > minor ({min_lines}) under 4:1 weights"
    );

    // 5. Workload-adaptive weighting (no explicit weights): dense structured section beats filler prose.
    let mut dense = String::from("## Section A\n");
    let mut prose = String::from("## Section B\n");
    for i in 0..20 {
        dense.push_str(&format!(
            "- ID-{i:02} | Alice | status=active | 2026-12-28 | src/auth.rs:42 exit=1\n"
        ));
        prose.push_str(&format!(
            "- ({i}) The team discussed general ideas and thoughts about things over coffee.\n"
        ));
    }
    let mixed = format!("{prose}\n{dense}");
    let adaptive = pack_markdown_sections(&mixed, 300, &est);
    assert!(est.estimate(&adaptive).estimated <= 300);
    let dense_kept = adaptive.lines().filter(|l| l.starts_with("- ID-")).count();
    let prose_kept = adaptive
        .lines()
        .filter(|l| l.contains("discussed general ideas"))
        .count();
    assert!(
        dense_kept > prose_kept,
        "expected adaptive packer to favor dense structured lines ({dense_kept}) over prose ({prose_kept})"
    );

    // 6. Two-tier selection preserves both compact non-numeric authority/entity and numeric facts
    //    over low-signal filler prose.
    let mut tail_facts = String::from("## Notes\n");
    for label in [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    ] {
        tail_facts.push_str(&format!(
            "- General background commentary on {label} about meeting tone and casual discussion points.\n"
        ));
    }
    tail_facts.push_str("- Legal: Alice approved EU-only rule\n");
    tail_facts.push_str("- Bob | staff engineer | Northwind\n");
    tail_facts.push_str("- Pentest date: 2027-04-12\n");
    tail_facts.push_str("- SMS vendor: TelcoB $4,200 (option #2)\n");
    let ranked = pack_markdown_sections(&tail_facts, 90, &est);
    assert!(est.estimate(&ranked).estimated <= 90);
    assert!(
        ranked.contains("2027-04-12")
            && ranked.contains("$4,200")
            && ranked.contains("EU-only rule")
            && ranked.contains("Northwind"),
        "expected both compact non-numeric authority/entity and numeric facts to survive:\n{ranked}"
    );

    // 7. Rich multi-attribute entity & scope lines survive without being dropped for short stubs,
    //    and a zero-digit People & Orgs section gets fair quota alongside a numeric section.
    let rich_doc = [
        "## People & Orgs",
        "- Sofia Castillo | security lead | Contoso Group | owns billing service, audit log",
        "- Grace Novotny | staff engineer | Northwind Labs | owns CSV importer, nightly export",
        "- Kenji Baker | site reliability engineer | Fabrikam Systems | owns warehouse sync",
        "- Hana Anders | product manager | Adatum Corp | owns onboarding flow, rate limiter",
        "## Rules & Numbers",
        "- note",
        "- Atlas canary-only rollout until 2027-04-10: billing service, auth gateway, search indexer",
        "- Pentest: 2027-04-12",
        "- Backup vendor: CloudVault $9,100",
        "- Rate limit: 2400 rpm",
    ]
    .join("\n");
    let rich_packed = pack_markdown_sections(&rich_doc, 160, &est);
    assert!(est.estimate(&rich_packed).estimated <= 160);
    assert!(
        rich_packed.contains(
            "Sofia Castillo | security lead | Contoso Group | owns billing service, audit log"
        ),
        "rich entity line dropped:\n{rich_packed}"
    );
    assert!(
        rich_packed.contains("Atlas canary-only rollout until 2027-04-10: billing service, auth gateway, search indexer"),
        "rich conditional-scope line dropped:\n{rich_packed}"
    );
    assert!(
        rich_packed.contains("## People & Orgs") && rich_packed.contains("## Rules & Numbers"),
        "missing section heading:\n{rich_packed}"
    );
    let people_lines = rich_packed
        .split("## Rules & Numbers")
        .next()
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("- "))
        .count();
    assert!(
        people_lines >= 2,
        "expected fair quota (>=2 lines) for People & Orgs, got {people_lines}:\n{rich_packed}"
    );

    // 8. Fallback to ### headings and exact dedup inside sections.
    let dup = "### Alpha\n- duplicate entry alpha beta gamma\n- duplicate entry alpha beta gamma\n- keep alpha\n### Beta\n- beta entry";
    let dup_budget = est.estimate(dup).estimated - 1;
    let dup_packed = pack_markdown_sections(dup, dup_budget, &est);
    assert!(est.estimate(&dup_packed).estimated <= dup_budget);
    assert_eq!(
        dup_packed
            .matches("- duplicate entry alpha beta gamma")
            .count(),
        1
    );
    assert!(dup_packed.contains("- keep alpha") && dup_packed.contains("- beta entry"));
    let dup_tight = pack_markdown_sections(dup, 10, &est);
    assert!(est.estimate(&dup_tight).estimated <= 10);
}

#[cfg(feature = "bpe")]
#[test]
fn laminar_section_packer_enforces_exact_cl100k_budget() {
    use compressllm_core::TiktokenEstimator;
    use compressllm_core::packing::pack_markdown_sections_with_weights;

    let est = TiktokenEstimator::cl100k_base().unwrap();
    let make_sec = |title: &str, pfx: &str| {
        let mut s = format!("## {title}\n");
        for i in 0..30 {
            s.push_str(&format!(
                "- {pfx}-{i}: Alice Chen | Principal SRE | Northwind Labs | deploy freeze until 2027-03-15\n"
            ));
        }
        s
    };
    let doc = [
        make_sec("People & Entities", "P"),
        make_sec("Rules & Scope", "R"),
        make_sec("Decisions & Facts", "D"),
        make_sec("Tasks & Frontier", "T"),
    ]
    .join("\n");
    let packed = pack_markdown_sections_with_weights(
        &doc,
        512,
        &est,
        &[
            ("People", 20),
            ("Rules", 25),
            ("Decisions", 30),
            ("Tasks", 25),
        ],
    );
    let tok = est.estimate(&packed).estimated;
    assert!(tok <= 512, "cl100k overshoot: {tok}");
    for heading in [
        "## People & Entities",
        "## Rules & Scope",
        "## Decisions & Facts",
        "## Tasks & Frontier",
    ] {
        assert!(packed.contains(heading), "missing {heading} under cl100k");
    }

    // High utilization check: packing a >1,500-token doc to 1,024 should waste very few tokens.
    let full_1024 = pack_markdown_sections_with_weights(&doc, 1024, &est, &[]);
    let tok_1024 = est.estimate(&full_1024).estimated;
    assert!(
        (980..=1024).contains(&tok_1024),
        "expected tight cl100k utilization in [980, 1024], got {tok_1024}"
    );
}

#[test]
fn budget_feedback_controller_converges_without_oscillation() {
    use compressllm_core::packing::BudgetFeedbackController;

    let mut ctrl = BudgetFeedbackController::new();
    assert_eq!(ctrl.target_bps(), 8_500);
    assert_eq!(ctrl.target_tokens(1024), 870);
    assert_eq!(ctrl.completion_headroom(1024), 3072);
    assert_eq!(ctrl.target_tokens(0), 0);
    assert_eq!(ctrl.target_words(0), 0);

    // Repeated 2× overshoot monotonically tightens target_bps and never drops below 3_500.
    let mut prev = ctrl.target_bps();
    for _ in 0..8 {
        ctrl.observe(1024, 2048);
        let cur = ctrl.target_bps();
        assert!(cur <= prev, "expected monotonic tightening: {cur} > {prev}");
        assert!(cur >= 3_500, "dropped below min_bps: {cur}");
        prev = cur;
    }
    assert_eq!(ctrl.target_bps(), 3_500);

    // Under-utilization (50% of budget) gently relaxes upward up to 9_500.
    let mut prev = ctrl.target_bps();
    for _ in 0..20 {
        ctrl.observe(1024, 512);
        let cur = ctrl.target_bps();
        assert!(cur >= prev, "expected monotonic relaxation: {cur} < {prev}");
        assert!(cur <= 9_500, "exceeded max_bps: {cur}");
        prev = cur;
    }
    assert_eq!(ctrl.target_bps(), 9_500);
}
