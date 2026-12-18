use compressllm_core::{
    AtomId, BlobId, BlobKind, SourceSpan, TokenEstimator, segment::DefaultLogicalSegmenter,
    segment::LogicalAtom, segment::Segmenter, segment::split_by_token_limit,
};
use tree_sitter::{Language, Node, Parser};

/// Tree-sitter backed structural code segmenter with mega-atom token cap enforcement
/// and clean fallback to `DefaultLogicalSegmenter`.
#[derive(Clone, Debug, Default)]
pub struct AstCodeSegmenter {
    fallback: DefaultLogicalSegmenter,
}

impl AstCodeSegmenter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn language_for_uri(uri: &str) -> Option<(&'static str, Language)> {
        let lower = uri.to_ascii_lowercase();
        if lower.ends_with(".rs") {
            Some(("rust", tree_sitter_rust::LANGUAGE.into()))
        } else if lower.ends_with(".py") {
            Some(("python", tree_sitter_python::LANGUAGE.into()))
        } else if lower.ends_with(".tsx") {
            Some(("tsx", tree_sitter_typescript::LANGUAGE_TSX.into()))
        } else if lower.ends_with(".ts") {
            Some((
                "typescript",
                tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            ))
        } else {
            None
        }
    }

    pub fn segment_code(
        &self,
        blob_id: BlobId,
        uri: &str,
        bytes: &[u8],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
    ) -> Vec<LogicalAtom> {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return self.fallback.segment(
                blob_id,
                &BlobKind::CodeSnapshot {
                    uri: uri.to_owned(),
                    live_resource: true,
                },
                bytes,
                page_token_limit,
                estimator,
            );
        };
        if text.is_empty() {
            return self.fallback.segment(
                blob_id,
                &BlobKind::CodeSnapshot {
                    uri: uri.to_owned(),
                    live_resource: true,
                },
                bytes,
                page_token_limit,
                estimator,
            );
        }

        let Some((lang_name, lang)) = Self::language_for_uri(uri) else {
            return self.fallback.segment(
                blob_id,
                &BlobKind::CodeSnapshot {
                    uri: uri.to_owned(),
                    live_resource: true,
                },
                bytes,
                page_token_limit,
                estimator,
            );
        };

        let mut parser = Parser::new();
        if parser.set_language(&lang).is_err() {
            return self.fallback.segment(
                blob_id,
                &BlobKind::CodeSnapshot {
                    uri: uri.to_owned(),
                    live_resource: true,
                },
                bytes,
                page_token_limit,
                estimator,
            );
        }

        let Some(tree) = parser.parse(text, None) else {
            return self.fallback.segment(
                blob_id,
                &BlobKind::CodeSnapshot {
                    uri: uri.to_owned(),
                    live_resource: true,
                },
                bytes,
                page_token_limit,
                estimator,
            );
        };

        let root = tree.root_node();
        let mut cursor = root.walk();
        let mut raw_chunks: Vec<(usize, usize, Option<String>)> = Vec::new();
        let mut chunk_start = 0usize;

        for child in root.children(&mut cursor) {
            if is_top_level_item(lang_name, child.kind()) {
                let item_end = child.end_byte();
                let label = extract_symbol_label(uri, lang_name, child, text);
                if item_end > chunk_start {
                    raw_chunks.push((chunk_start, item_end, Some(label)));
                    chunk_start = item_end;
                }
            }
        }

        if raw_chunks.is_empty() {
            return self.fallback.segment(
                blob_id,
                &BlobKind::CodeSnapshot {
                    uri: uri.to_owned(),
                    live_resource: true,
                },
                bytes,
                page_token_limit,
                estimator,
            );
        }

        if chunk_start < text.len() {
            if let Some(last) = raw_chunks.last_mut() {
                last.1 = text.len();
            } else {
                raw_chunks.push((chunk_start, text.len(), Some(uri.to_owned())));
            }
        }

        enforce_mega_atom_bounds(blob_id, text, raw_chunks, page_token_limit, estimator)
    }
}

fn is_top_level_item(lang: &str, kind: &str) -> bool {
    match lang {
        "rust" => matches!(
            kind,
            "function_item"
                | "struct_item"
                | "enum_item"
                | "impl_item"
                | "trait_item"
                | "mod_item"
                | "const_item"
                | "static_item"
                | "type_item"
                | "macro_definition"
        ),
        "python" => matches!(
            kind,
            "function_definition" | "class_definition" | "decorated_definition"
        ),
        "typescript" | "tsx" => matches!(
            kind,
            "function_declaration"
                | "class_declaration"
                | "interface_declaration"
                | "type_alias_declaration"
                | "enum_declaration"
                | "export_statement"
                | "lexical_declaration"
        ),
        _ => false,
    }
}

fn extract_symbol_label(uri: &str, lang: &str, node: Node<'_>, text: &str) -> String {
    let mut name_node = node.child_by_field_name("name");
    if name_node.is_none() && lang == "rust" && node.kind() == "impl_item" {
        name_node = node.child_by_field_name("type");
    }
    if name_node.is_none()
        && (node.kind() == "export_statement" || node.kind() == "decorated_definition")
    {
        let mut cursor = node.walk();
        for ch in node.children(&mut cursor) {
            if let Some(n) = ch.child_by_field_name("name") {
                name_node = Some(n);
                break;
            }
        }
    }
    let sym = name_node
        .and_then(|n| n.utf8_text(text.as_bytes()).ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| node.kind());
    format!("{uri}::{sym}")
}

/// Ensures every AST/structured chunk respects `page_token_limit` cleanly across UTF-8 boundaries.
pub(crate) fn enforce_mega_atom_bounds(
    blob_id: BlobId,
    full_text: &str,
    chunks: Vec<(usize, usize, Option<String>)>,
    page_token_limit: u32,
    estimator: &dyn TokenEstimator,
) -> Vec<LogicalAtom> {
    let limit = u64::from(page_token_limit.max(16));
    let mut next_id = 1u64;
    let mut out = Vec::new();
    // Newlines before `counted_to`, kept running so line numbers cost one pass over the text.
    let mut counted_to = 0usize;
    let mut newlines_before = 0u32;

    for (start, end, label) in chunks {
        if start >= end {
            continue;
        }
        if start < counted_to {
            counted_to = 0;
            newlines_before = 0;
        }
        newlines_before += full_text[counted_to..start]
            .bytes()
            .filter(|&b| b == b'\n')
            .count() as u32;
        counted_to = start;
        let line_start = newlines_before + 1;
        let slice = &full_text[start..end];

        if estimator.estimate(slice).estimated <= limit {
            let line_cnt = slice.bytes().filter(|&b| b == b'\n').count() as u32 + 1;
            let id = AtomId(next_id);
            next_id += 1;
            let span = SourceSpan::new(
                blob_id,
                (start as u64)..(end as u64),
                line_start..(line_start + line_cnt),
                Some(id),
            )
            .expect("valid AST span");
            out.push(LogicalAtom {
                atom_id: id,
                span,
                text: slice.to_owned(),
                label,
            });
            continue;
        }

        let mut cur_line = line_start;
        for (idx, range) in split_by_token_limit(full_text, start, end, limit, estimator)
            .into_iter()
            .enumerate()
        {
            let part = &full_text[range.clone()];
            let lines_in_part = part.bytes().filter(|&b| b == b'\n').count() as u32;
            let id = AtomId(next_id);
            next_id += 1;
            let part_label = label.as_ref().map(|l| format!("{l} (part {})", idx + 1));
            let span = SourceSpan::new(
                blob_id,
                (range.start as u64)..(range.end as u64),
                cur_line..(cur_line + lines_in_part.max(1)),
                Some(id),
            )
            .expect("valid mega-atom AST span");
            out.push(LogicalAtom {
                atom_id: id,
                span,
                text: part.to_owned(),
                label: part_label,
            });
            cur_line += lines_in_part;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Counting(AtomicU64);

    impl TokenEstimator for Counting {
        fn id(&self) -> &str {
            "counting"
        }
        fn estimate(&self, text: &str) -> compressllm_core::TokenEstimate {
            self.0.fetch_add(text.len() as u64, Ordering::Relaxed);
            compressllm_core::DefaultHeuristicEstimator.estimate(text)
        }
    }

    #[test]
    fn mega_chunk_bounds_scan_a_large_single_line_in_linear_work() {
        let n = 8 * 1024 * 1024;
        let text = "{\"k\":1,\"v\":\"é\"}".repeat(n / 16);
        let est = Counting(AtomicU64::new(0));
        let atoms = enforce_mega_atom_bounds(
            BlobId([5u8; 32]),
            &text,
            vec![(0, text.len(), Some("blob".into()))],
            256,
            &est,
        );
        let joined: String = atoms.iter().map(|a| a.text.as_str()).collect();
        assert_eq!(joined, text);
        let scanned = est.0.load(Ordering::Relaxed);
        assert!(
            scanned <= 12 * text.len() as u64,
            "scanned {scanned} bytes for {} byte blob",
            text.len()
        );
    }

    #[test]
    fn line_numbers_follow_chunks_that_arrive_out_of_order_or_in_order() {
        let text = "a\nb\nc\nd\n";
        let atoms = enforce_mega_atom_bounds(
            BlobId([6u8; 32]),
            text,
            vec![(4, 6, None), (0, 2, None), (6, 8, None)],
            64,
            &compressllm_core::DefaultHeuristicEstimator,
        );
        let lines: Vec<u32> = atoms.iter().map(|a| a.span.line_range.start).collect();
        assert_eq!(lines, vec![3, 1, 4]);
    }
}
