//! Handle resolution, staleness warnings and exact UTF-8 page boundaries.
use super::*;

/// Derived offsets only. A reader paging sequentially through one immutable
/// text span should pay for tokenizing it once. Never cache the source bytes.
pub(super) struct PageIndex {
    span: SourceSpan,
    estimator_id: String,
    multiplier_bps: u64,
    limit: u64,
    ends: Vec<usize>,
}

impl SessionKernel {
    /// The complete text a handle refers to, without page decoration. Binary inputs
    /// use their display description. Callers must hydrate cold payloads first.
    pub fn handle_text(
        &self,
        branch: BranchId,
        handle: HandleId,
    ) -> Result<std::borrow::Cow<'_, str>, KernelError> {
        let entry = self
            .branch(branch)?
            .handles
            .get(&handle)
            .ok_or_else(|| KernelError::DanglingHandle(handle.to_string()))?;
        if entry
            .sources
            .iter()
            .any(|s| self.redacted_blobs.contains(&s.blob_id))
        {
            return Ok("[REDACTED]".into());
        }
        self.source_text(entry, None)
    }

    fn source_text<'a>(
        &'a self,
        entry: &HandleEntry,
        query: Option<&str>,
    ) -> Result<std::borrow::Cow<'a, str>, KernelError> {
        let needle = query.filter(|s| !s.is_empty()).map(str::to_ascii_lowercase);
        let mut text = std::borrow::Cow::Borrowed("");
        let mut last = None;
        for src in &entry.sources {
            let blob = self
                .blobs
                .get(&src.blob_id)
                .filter(|b| !b.payload_evicted)
                .ok_or_else(|| KernelError::UnknownBlob(src.blob_id.to_string()))?;
            let start = src.byte_range.start as usize;
            let end = src.byte_range.end as usize;
            let mut append = |part: &'a str, from: usize, to: usize| {
                if needle
                    .as_ref()
                    .is_some_and(|q| !part.to_ascii_lowercase().contains(q))
                {
                    return;
                }
                if text.is_empty() {
                    text = std::borrow::Cow::Borrowed(part);
                } else {
                    if last != Some((src.blob_id, from)) && !text.ends_with('\n') {
                        text.to_mut().push('\n');
                    }
                    text.to_mut().push_str(part);
                }
                last = Some((src.blob_id, to));
            };
            if matches!(
                blob.kind,
                BlobKind::Binary { .. } | BlobKind::Redacted { .. }
            ) {
                if let Some(a) = blob.atoms.first() {
                    append(&a.text, start, end);
                }
                continue;
            }
            let slice = blob
                .bytes
                .get(start..end)
                .and_then(|s| std::str::from_utf8(s).ok())
                .ok_or_else(|| KernelError::InvalidSpan("invalid text handle range".into()))?;
            if needle.is_none() || src.atom_id.is_some() {
                append(slice, start, end);
            } else {
                for atom in &blob.atoms {
                    let from = start.max(atom.span.byte_range.start as usize);
                    let to = end.min(atom.span.byte_range.end as usize);
                    if from < to {
                        append(&slice[from - start..to - start], from, to);
                    }
                }
            }
        }
        Ok(text)
    }

    pub(super) fn handle_recall(
        &self,
        branch_id: BranchId,
        target_handle: Option<HandleId>,
        query: Option<String>,
        page: u32,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let b = self.branch(branch_id)?;
        let page = page.max(1);
        let page_limit = u64::from(self.config.budget.page_token_limit);
        let mut out = KernelOutput::empty();

        if let Some(handle_id) = target_handle {
            let entry = b
                .handles
                .get(&handle_id)
                .ok_or_else(|| KernelError::DanglingHandle(format!("{handle_id}")))?;

            for src in &entry.sources {
                if self.redacted_blobs.contains(&src.blob_id) {
                    let banner = "[REDACTED]".to_owned();
                    let toks = self
                        .calibrator
                        .calibrate(estimator.estimate(&banner).estimated);
                    if toks > page_limit {
                        return Err(KernelError::BudgetExceeded {
                            required: toks,
                            limit: page_limit,
                        });
                    }
                    out.recall_result = Some(RecallPage {
                        target_handle: Some(handle_id),
                        page: 1,
                        total_pages: 1,
                        toc: None,
                        staleness_banner: Some(banner.clone()),
                        content: banner,
                        calibrated_tokens: toks,
                    });
                    return Ok(out);
                }
            }

            let mut staleness_banner = (entry.sources.iter().any(|s| s.verification)
                && !b.work.live_check(handle_id, &b.clock))
            .then(|| "[Historical check, recheck current state]".to_owned());
            if let BlobKind::CodeSnapshot {
                ref uri,
                live_resource: true,
            } = entry.kind
            {
                let ent = EntityId::Resource(uri.clone());
                let timeline = b.overlay.entity_timeline(&ent);
                if timeline.len() > 1 {
                    let last_turn = timeline.last().map(|(t, _)| *t).unwrap_or(0);
                    if last_turn > entry.created_turn {
                        staleness_banner = Some(format!(
                            "[HISTORICAL SNAPSHOT — STALE: {uri} modified after turn {}; read live file or diff]",
                            entry.created_turn
                        ));
                    }
                }
            }

            // The cache only applies to an unfiltered single span without a
            // staleness banner. Check revocation and hydration before using it.
            let cache_span = match entry.sources.as_slice() {
                [span]
                    if query.is_none()
                        && staleness_banner.is_none()
                        && self.blobs.get(&span.blob_id).is_some_and(|b| {
                            !b.payload_evicted
                                && !matches!(
                                    b.kind,
                                    BlobKind::Binary { .. } | BlobKind::Redacted { .. }
                                )
                        }) =>
                {
                    Some(span)
                }
                _ => None,
            };
            if page > 1
                && let Some(span) = cache_span
                && let Ok(cache) = self.last_pages.lock()
                && let Some(index) = cache.as_ref()
                && index.span == *span
                && index.limit == page_limit
                && index.estimator_id == estimator.id()
                && index.multiplier_bps == self.calibrator.multiplier_bps
            {
                let total_pages = index.ends.len() as u32;
                let page = page.min(total_pages);
                let base = span.byte_range.start as usize;
                let start = base + index.ends[page as usize - 2];
                let end = base + index.ends[page as usize - 1];
                drop(cache);
                let bytes = &self.blobs[&span.blob_id].bytes;
                if let Some(content) = bytes
                    .get(start..end)
                    .and_then(|b| std::str::from_utf8(b).ok())
                {
                    let calibrated_tokens = self
                        .calibrator
                        .calibrate(estimator.estimate(content).estimated);
                    if calibrated_tokens <= page_limit {
                        out.recall_result = Some(RecallPage {
                            target_handle: Some(handle_id),
                            page,
                            total_pages,
                            toc: None,
                            staleness_banner: None,
                            content: content.to_owned(),
                            calibrated_tokens,
                        });
                        return Ok(out);
                    }
                }
            }

            let text = self.source_text(entry, query.as_deref())?;
            let count = |s: &str| self.calibrator.calibrate(estimator.estimate(s).estimated);
            if staleness_banner
                .as_ref()
                .is_some_and(|b| count(b) > page_limit / 3)
            {
                staleness_banner = Some("[STALE]".into());
            }
            let prefix = staleness_banner
                .as_ref()
                .map_or(String::new(), |b| format!("{b}\n"));
            // Measure the actual page including its header. Never truncate a page after
            // partitioning it: the next page must start at exactly the last emitted byte.
            let decorated_cost = |s: &str| {
                if prefix.is_empty() {
                    count(s)
                } else {
                    count(&format!("{prefix}{s}"))
                }
            };
            let mut cursor = 0;
            let mut hint = (page_limit as usize).clamp(16, 1 << 20);
            let mut total_pages = 0u32;
            let mut selected = "";
            let mut ends = Vec::new();
            const MAX_CACHED_PAGES: usize = 65_536;
            loop {
                let mut end = if cursor == text.len() {
                    cursor
                } else {
                    crate::segment::next_chunk_end(
                        &text,
                        cursor,
                        text.len(),
                        page_limit,
                        hint,
                        decorated_cost,
                    )
                };
                if cursor == 0 && end < text.len() && page_limit >= 48 {
                    let reserve = count("[ToC: 4294967295 pages]\n").min(page_limit / 3);
                    end = crate::segment::next_chunk_end(
                        &text,
                        0,
                        end,
                        page_limit - reserve,
                        hint,
                        decorated_cost,
                    );
                }
                if cache_span.is_some() && ends.len() < MAX_CACHED_PAGES {
                    ends.push(end);
                }
                let chunk = &text[cursor..end];
                let required = decorated_cost(chunk);
                if required > page_limit {
                    return Err(KernelError::BudgetExceeded {
                        required,
                        limit: page_limit,
                    });
                }
                total_pages = total_pages.saturating_add(1);
                if total_pages <= page {
                    selected = chunk;
                }
                if end == text.len() {
                    break;
                }
                hint = (end - cursor).max(16);
                cursor = end;
            }
            if let Some(span) = cache_span
                && total_pages > 1
                && ends.len() == total_pages as usize
                && let Ok(mut cache) = self.last_pages.lock()
            {
                *cache = Some(PageIndex {
                    span: span.clone(),
                    estimator_id: estimator.id().to_owned(),
                    multiplier_bps: self.calibrator.multiplier_bps,
                    limit: page_limit,
                    ends,
                });
            }
            let page = page.min(total_pages);
            let mut content = format!("{prefix}{selected}");
            let mut toc = None;
            if page == 1 && total_pages > 1 {
                let label = format!("[ToC: {total_pages} pages]");
                let decorated = format!("{prefix}{label}\n{selected}");
                if count(&decorated) <= page_limit {
                    content = decorated;
                    toc = Some(label);
                }
            }
            out.recall_result = Some(RecallPage {
                target_handle: Some(handle_id),
                page,
                total_pages,
                toc,
                staleness_banner,
                calibrated_tokens: count(&content),
                content,
            });
            return Ok(out);
        }

        // Branch-wide deterministic global query (`ctx_query` semantics): exact counts + bounded excerpt.
        let needle = query.unwrap_or_default().to_ascii_lowercase();
        let mut match_count = 0usize;
        let mut excerpts = Vec::new();
        for blob_id in &b.ingested_order {
            if self.redacted_blobs.contains(blob_id) {
                continue;
            }
            if let Some(blob) = self.blobs.get(blob_id) {
                for atom in &blob.atoms {
                    if needle.is_empty() || atom.text.to_ascii_lowercase().contains(&needle) {
                        match_count += 1;
                        if excerpts.len() < 8 {
                            let snippet: String = atom.text.chars().take(120).collect();
                            excerpts.push(format!("[turn {}] {}", blob.ingested_turn, snippet));
                        }
                    }
                }
            }
        }
        let body = format!(
            "Exact matches for {:?}: {}\n{}",
            needle,
            match_count,
            excerpts.join("\n")
        );
        let fitted = fit_text_to_tokens(&body, page_limit, estimator, &self.calibrator);
        let toks = self
            .calibrator
            .calibrate(estimator.estimate(&fitted).estimated);
        out.recall_result = Some(RecallPage {
            target_handle: None,
            page: 1,
            total_pages: 1,
            toc: None,
            staleness_banner: None,
            content: fitted,
            calibrated_tokens: toks,
        });
        Ok(out)
    }
}
