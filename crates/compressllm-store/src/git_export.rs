use std::collections::BTreeMap;
use std::fmt::Write as _;

use compressllm_core::{BranchId, SessionKernel, piece::Piece};
use serde_json::json;

use crate::error::StoreError;

/// Lightweight deterministic Git audit exporter (zero `libgit2` dependency).
pub struct GitExporter;

impl GitExporter {
    /// Exports a branch into a deterministic map of audit bundle file paths -> file bytes.
    pub fn export_bundle(
        kernel: &SessionKernel,
        branch_id: BranchId,
    ) -> Result<BTreeMap<String, Vec<u8>>, StoreError> {
        let branch = kernel.branch(branch_id)?;
        let root_hash = branch.canonical_root_hash(&kernel.config().tenant);

        let mut files = BTreeMap::new();
        let manifest = json!({
            "version": 1,
            "branch_id": branch_id.0,
            "root_hash": root_hash.to_hex(),
            "turn_seq": branch.turn_seq(),
            "l_pin_count": branch.constraints().active_ids().len(),
            "l3_count": branch.l3().len(),
            "l2_count": branch.l2().len(),
            "l1_count": branch.l1().len(),
            "l0_count": branch.l0().len(),
        });
        files.insert(
            "manifest.json".into(),
            serde_json::to_vec_pretty(&manifest)
                .map_err(|e| StoreError::Serialization(e.to_string()))?,
        );

        let mut l_pin_md = String::from("# High-Integrity L-Pin Constraints\n\n");
        for c in branch.constraints().active_constraints() {
            let _ = writeln!(
                l_pin_md,
                "- [{:?} | {:?}] {}",
                c.constraint_id, c.authority, c.text
            );
        }
        files.insert("l_pin.md".into(), l_pin_md.into_bytes());

        for (name, tree) in [
            ("l3_archive.md", &branch.l3()),
            ("l2_episodes.md", &branch.l2()),
            ("l1_deltas.md", &branch.l1()),
            ("l0_tail.md", &branch.l0()),
        ] {
            let mut md = format!("# {name}\n\n");
            for (idx, piece) in tree.to_vec().iter().enumerate() {
                let text = match piece {
                    Piece::Verbatim(v) => v.prompt_text.to_string(),
                    Piece::Compacted(c) => c.render_summary_for_export(),
                    Piece::PinnedConstraint(p) => p.text.to_string(),
                };
                let _ = writeln!(md, "## Piece {idx} ({})\n{}\n", piece.id(), text);
            }
            files.insert(name.into(), md.into_bytes());
        }

        let handles_vec: Vec<_> = branch
            .handles()
            .iter()
            .map(|(h, entry)| {
                json!({
                    "handle": h.to_string(),
                    "raw_total_tokens": entry.raw_total_tokens,
                    "sensitivity": format!("{}", entry.sensitivity),
                    "created_turn": entry.created_turn,
                })
            })
            .collect();
        files.insert(
            "handles.json".into(),
            serde_json::to_vec_pretty(&handles_vec)
                .map_err(|e| StoreError::Serialization(e.to_string()))?,
        );

        for bid in branch.ingested_order() {
            let path = format!("blobs/{}.bin", bid.to_hex());
            if kernel.redacted_blobs().contains(bid) {
                files.insert(path, b"[REDACTED]".to_vec());
            } else if let Some(blob) = kernel.blobs().get(bid) {
                files.insert(path, blob.bytes.clone());
            }
        }

        Ok(files)
    }

    /// Exports the audit bundle as a deterministic `git fast-import` stream.
    pub fn export_fast_import(
        kernel: &SessionKernel,
        branch_id: BranchId,
        author_timestamp_secs: u64,
    ) -> Result<Vec<u8>, StoreError> {
        let bundle = Self::export_bundle(kernel, branch_id)?;
        let root_hex = kernel.canonical_root_hash(branch_id)?.short_hex();
        let mut out = Vec::new();
        let header = format!(
            "commit refs/heads/ctx-branch-{}\ncommitter CompressLLM <audit@compressllm.local> {} +0000\n",
            branch_id.0, author_timestamp_secs
        );
        out.extend_from_slice(header.as_bytes());
        let msg = format!("Snapshot root {root_hex}\n");
        out.extend_from_slice(format!("data {}\n", msg.len()).as_bytes());
        out.extend_from_slice(msg.as_bytes());

        for (path, content) in bundle {
            out.extend_from_slice(format!("M 100644 inline {path}\n").as_bytes());
            out.extend_from_slice(format!("data {}\n", content.len()).as_bytes());
            out.extend_from_slice(&content);
            out.push(b'\n');
        }
        Ok(out)
    }
}

trait ExportRenderExt {
    fn render_summary_for_export(&self) -> String;
}

impl ExportRenderExt for compressllm_core::piece::CompactedPiece {
    fn render_summary_for_export(&self) -> String {
        self.text.to_string()
    }
}
