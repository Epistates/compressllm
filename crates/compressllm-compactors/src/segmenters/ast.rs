use compressllm_core::{
    BlobId, BlobKind, TokenEstimator, segment::DefaultLogicalSegmenter, segment::LogicalAtom,
    segment::Segmenter,
};
use tree_sitter::{Language, Node, Parser};

use crate::segmenters::bounds::enforce_mega_atom_bounds;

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
