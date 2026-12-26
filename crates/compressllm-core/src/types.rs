use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::SensitivityTier;
use crate::error::KernelError;
use crate::wire::{CanonicalDecode, CanonicalDecoder, CanonicalEncode, CanonicalEncoder};

macro_rules! define_hash_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub struct $name(pub [u8; 32]);

        impl $name {
            pub const ZERO: Self = Self([0u8; 32]);

            pub fn short_hex(&self) -> String {
                hex::encode(&self.0[..4])
            }

            pub fn to_hex(&self) -> String {
                hex::encode(self.0)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), hex::encode(&self.0[..4]))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", hex::encode(&self.0[..4]))
            }
        }

        impl CanonicalEncode for $name {
            fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
                enc.write_fixed(&self.0);
            }
        }

        impl CanonicalDecode for $name {
            fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
                Ok(Self(dec.read_fixed::<32>()?))
            }
        }
    };
}

define_hash_id!(
    BlobId,
    "Tenant-keyed domain-separated BLAKE3 digest of an immutable raw blob."
);
define_hash_id!(
    PieceId,
    "Content-addressed BLAKE3 identifier of a SumTree leaf piece."
);
define_hash_id!(
    RootHash,
    "Canonical tokenizer-independent Merkle root hash of a session branch."
);

macro_rules! define_u64_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        pub struct $name(pub u64);

        impl CanonicalEncode for $name {
            fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
                enc.write_u64(self.0);
            }
        }

        impl CanonicalDecode for $name {
            fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
                Ok(Self(dec.read_u64()?))
            }
        }
    };
}

define_u64_id!(AtomId, "Unique logical atom identifier within a session.");
define_u64_id!(BranchId, "Identifier for a persistent session branch.");
define_u64_id!(
    JobId,
    "Identifier for an asynchronous compaction/verification job."
);
define_u64_id!(
    ConstraintId,
    "Identifier for a pinned rule in the High-Integrity Track."
);

impl BranchId {
    pub const MAIN: Self = Self(0);
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DataFormat {
    Json,
    Yaml,
    Csv,
    MarkdownTable,
    Other(String),
}

impl CanonicalEncode for DataFormat {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Json => enc.write_u8(0),
            Self::Yaml => enc.write_u8(1),
            Self::Csv => enc.write_u8(2),
            Self::MarkdownTable => enc.write_u8(3),
            Self::Other(s) => {
                enc.write_u8(4);
                enc.write_str(s);
            }
        }
    }
}

impl CanonicalDecode for DataFormat {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::Json),
            1 => Ok(Self::Yaml),
            2 => Ok(Self::Csv),
            3 => Ok(Self::MarkdownTable),
            4 => Ok(Self::Other(dec.read_str()?)),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid DataFormat tag {other}"
            ))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RedactionReason {
    Pii,
    Secret,
    Compliance,
    UserRequest(String),
}

impl CanonicalEncode for RedactionReason {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Pii => enc.write_u8(0),
            Self::Secret => enc.write_u8(1),
            Self::Compliance => enc.write_u8(2),
            Self::UserRequest(s) => {
                enc.write_u8(3);
                enc.write_str(s);
            }
        }
    }
}

impl CanonicalDecode for RedactionReason {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::Pii),
            1 => Ok(Self::Secret),
            2 => Ok(Self::Compliance),
            3 => Ok(Self::UserRequest(dec.read_str()?)),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid RedactionReason tag {other}"
            ))),
        }
    }
}

/// Content classification for immutable raw blobs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BlobKind {
    TurnText,
    ToolPair {
        tool_name: String,
    },
    CodeSnapshot {
        uri: String,
        live_resource: bool,
    },
    LogOutput,
    StructuredData {
        format: DataFormat,
    },
    Multimodal {
        mime: String,
        caption_blob: Option<BlobId>,
    },
    Binary {
        mime: String,
        byte_len: u64,
        preview_hex: String,
    },
    Redacted {
        original_len: u64,
        reason: RedactionReason,
    },
}

impl BlobKind {
    pub fn short_glyph(&self) -> Option<&'static str> {
        match self {
            Self::LogOutput => Some("err"),
            Self::CodeSnapshot { .. } => Some("code"),
            Self::StructuredData { .. } => Some("data"),
            Self::Multimodal { .. } => Some("img"),
            Self::Binary { .. } => Some("bin"),
            Self::Redacted { .. } => Some("redacted"),
            Self::ToolPair { .. } | Self::TurnText => None,
        }
    }

    pub fn is_live_resource(&self) -> bool {
        matches!(
            self,
            Self::CodeSnapshot {
                live_resource: true,
                ..
            }
        )
    }

    pub fn resource_uri(&self) -> Option<&str> {
        match self {
            Self::CodeSnapshot { uri, .. } => Some(uri.as_str()),
            _ => None,
        }
    }
}

impl CanonicalEncode for BlobKind {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::TurnText => enc.write_u8(0),
            Self::ToolPair { tool_name } => {
                enc.write_u8(1);
                enc.write_str(tool_name);
            }
            Self::CodeSnapshot { uri, live_resource } => {
                enc.write_u8(2);
                enc.write_str(uri);
                enc.write_bool(*live_resource);
            }
            Self::LogOutput => enc.write_u8(3),
            Self::StructuredData { format } => {
                enc.write_u8(4);
                format.encode_canonical(enc);
            }
            Self::Multimodal { mime, caption_blob } => {
                enc.write_u8(5);
                enc.write_str(mime);
                enc.write_option(caption_blob);
            }
            Self::Binary {
                mime,
                byte_len,
                preview_hex,
            } => {
                enc.write_u8(6);
                enc.write_str(mime);
                enc.write_u64(*byte_len);
                enc.write_str(preview_hex);
            }
            Self::Redacted {
                original_len,
                reason,
            } => {
                enc.write_u8(7);
                enc.write_u64(*original_len);
                reason.encode_canonical(enc);
            }
        }
    }
}

impl CanonicalDecode for BlobKind {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::TurnText),
            1 => Ok(Self::ToolPair {
                tool_name: dec.read_str()?,
            }),
            2 => Ok(Self::CodeSnapshot {
                uri: dec.read_str()?,
                live_resource: dec.read_bool()?,
            }),
            3 => Ok(Self::LogOutput),
            4 => Ok(Self::StructuredData {
                format: DataFormat::decode_canonical(dec)?,
            }),
            5 => Ok(Self::Multimodal {
                mime: dec.read_str()?,
                caption_blob: dec.read_option()?,
            }),
            6 => Ok(Self::Binary {
                mime: dec.read_str()?,
                byte_len: dec.read_u64()?,
                preview_hex: dec.read_str()?,
            }),
            7 => Ok(Self::Redacted {
                original_len: dec.read_u64()?,
                reason: RedactionReason::decode_canonical(dec)?,
            }),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid BlobKind tag {other}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TurnRole {
    System,
    User,
    Assistant,
    Tool,
}

impl CanonicalEncode for TurnRole {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        let tag = match self {
            Self::System => 0,
            Self::User => 1,
            Self::Assistant => 2,
            Self::Tool => 3,
        };
        enc.write_u8(tag);
    }
}

impl CanonicalDecode for TurnRole {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::System),
            1 => Ok(Self::User),
            2 => Ok(Self::Assistant),
            3 => Ok(Self::Tool),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid TurnRole tag {other}"
            ))),
        }
    }
}

/// Ordered LSM levels from hottest (`L0`) to pinned invariants (`LPin`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LsmLevel {
    L0 = 0,
    L1 = 1,
    L2 = 2,
    L3 = 3,
    LPin = 4,
}

impl LsmLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::L0 => "L0",
            Self::L1 => "L1",
            Self::L2 => "L2",
            Self::L3 => "L3",
            Self::LPin => "L-Pin",
        }
    }
}

impl CanonicalEncode for LsmLevel {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u8(*self as u8);
    }
}

impl CanonicalDecode for LsmLevel {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::L0),
            1 => Ok(Self::L1),
            2 => Ok(Self::L2),
            3 => Ok(Self::L3),
            4 => Ok(Self::LPin),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid LsmLevel tag {other}"
            ))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RetentionPolicy {
    Ephemeral,
    TtlSecs(u64),
    LegalHold { hold_id: String, reason: String },
}

/// Exact byte and line span inside an immutable raw blob.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSpan {
    pub blob_id: BlobId,
    pub byte_range: Range<u64>,
    pub line_range: Range<u32>,
    pub atom_id: Option<AtomId>,
    /// This occurrence is a host check. Its verdict belongs to live work,
    /// even if an ordinary turn has exactly the same blob.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub verification: bool,
}

impl SourceSpan {
    pub fn new(
        blob_id: BlobId,
        byte_range: Range<u64>,
        line_range: Range<u32>,
        atom_id: Option<AtomId>,
    ) -> Result<Self, KernelError> {
        if byte_range.start > byte_range.end {
            return Err(KernelError::InvalidSpan(format!(
                "inverted byte range {}..{}",
                byte_range.start, byte_range.end
            )));
        }
        if line_range.start > line_range.end {
            return Err(KernelError::InvalidSpan(format!(
                "inverted line range {}..{}",
                line_range.start, line_range.end
            )));
        }
        Ok(Self {
            blob_id,
            byte_range,
            line_range,
            atom_id,
            verification: false,
        })
    }

    pub fn byte_len(&self) -> u64 {
        self.byte_range.end.saturating_sub(self.byte_range.start)
    }

    pub fn is_subspan_of(&self, parent: &SourceSpan) -> bool {
        self.verification == parent.verification
            && self.blob_id == parent.blob_id
            && self.byte_range.start >= parent.byte_range.start
            && self.byte_range.end <= parent.byte_range.end
    }
}

impl CanonicalEncode for SourceSpan {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        self.blob_id.encode_canonical(enc);
        enc.write_u64(self.byte_range.start);
        enc.write_u64(self.byte_range.end);
        enc.write_u32(self.line_range.start);
        enc.write_u32(self.line_range.end);
        enc.write_option(&self.atom_id);
        enc.write_bool(self.verification);
    }
}

impl CanonicalDecode for SourceSpan {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        let blob_id = BlobId::decode_canonical(dec)?;
        let byte_start = dec.read_u64()?;
        let byte_end = dec.read_u64()?;
        let line_start = dec.read_u32()?;
        let line_end = dec.read_u32()?;
        let atom_id = dec.read_option()?;
        let mut span = Self::new(blob_id, byte_start..byte_end, line_start..line_end, atom_id)?;
        span.verification = dec.read_bool()?;
        Ok(span)
    }
}

/// Branch-local monotonic rendered handle (e.g., `#42` or `#b2:42`).
/// Append-only and strictly immutable once minted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HandleId {
    pub branch: BranchId,
    pub seq: u32,
}

impl HandleId {
    pub const fn main(seq: u32) -> Self {
        Self {
            branch: BranchId::MAIN,
            seq,
        }
    }

    /// Parses `#42`, `#b2:42`, `#42·14k`, or `#42·err·14k`.
    pub fn parse_rendered(input: &str) -> Option<Self> {
        let trimmed = input.trim().trim_start_matches('[').trim_end_matches(']');
        let core = trimmed.split('·').next()?.trim();
        let without_hash = core.strip_prefix('#')?;
        if let Some(rest) = without_hash.strip_prefix('b') {
            let (b_str, seq_str) = rest.split_once(':')?;
            let branch = BranchId(b_str.parse().ok()?);
            let seq = seq_str.parse::<u32>().ok()?;
            (branch != BranchId::MAIN && seq > 0).then_some(Self { branch, seq })
        } else {
            let seq = without_hash.parse::<u32>().ok()?;
            (seq > 0).then_some(Self::main(seq))
        }
    }

    /// Renders compact 1-token `[#42]` inline, appending `·scale` only when backing size > 1 page.
    pub fn format_rendered(
        &self,
        raw_tokens: u32,
        page_token_limit: u32,
        kind_glyph: Option<&str>,
    ) -> String {
        if raw_tokens <= page_token_limit {
            format!("[{self}]")
        } else {
            let scale = if raw_tokens >= 10_000 {
                format!("{}k", (u64::from(raw_tokens) + 500) / 1000)
            } else if raw_tokens >= 1_000 {
                let tenths = (raw_tokens + 50) / 100;
                if tenths.is_multiple_of(10) {
                    format!("{}k", tenths / 10)
                } else {
                    format!("{}.{}k", tenths / 10, tenths % 10)
                }
            } else {
                format!("{raw_tokens}t")
            };
            match kind_glyph {
                Some(g) => format!("[{self}·{g}·{scale}]"),
                None => format!("[{self}·{scale}]"),
            }
        }
    }
}

impl fmt::Display for HandleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.branch == BranchId::MAIN {
            write!(f, "#{}", self.seq)
        } else {
            write!(f, "#b{}:{}", self.branch.0, self.seq)
        }
    }
}

impl CanonicalEncode for HandleId {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        self.branch.encode_canonical(enc);
        enc.write_u32(self.seq);
    }
}

impl CanonicalDecode for HandleId {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        let branch = BranchId::decode_canonical(dec)?;
        let seq = dec.read_u32()?;
        if seq == 0 {
            return Err(KernelError::WireDecodeError("invalid zero handle".into()));
        }
        Ok(Self { branch, seq })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandleEntry {
    pub handle: HandleId,
    pub sources: SmallVec<SourceSpan, 2>,
    pub kind: BlobKind,
    pub raw_total_tokens: u32,
    pub sensitivity: SensitivityTier,
    pub created_turn: u64,
}

/// Strictly append-only, immutable-entry mapping from rendered `HandleId`s to raw `SourceSpan`s.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandleTable {
    entries: BTreeMap<HandleId, HandleEntry>,
}

impl HandleTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn from_snapshot(entries: Vec<HandleEntry>) -> Result<Self, KernelError> {
        let mut table = Self::new();
        for entry in entries {
            if entry.handle.seq == 0
                || entry.sources.is_empty()
                || table.entries.insert(entry.handle, entry).is_some()
            {
                return Err(KernelError::WireDecodeError(
                    "invalid or duplicate snapshot handle".into(),
                ));
            }
        }
        Ok(table)
    }

    pub(crate) fn last_seq(&self, branch: BranchId) -> u32 {
        // The ordered table is the sequence authority, including after a merge or restore.
        let upper = HandleId {
            branch,
            seq: u32::MAX,
        };
        self.entries
            .range(..=upper)
            .next_back()
            .filter(|(id, _)| id.branch == branch)
            .map_or(0, |(id, _)| id.seq)
    }

    pub fn mint(
        &mut self,
        branch: BranchId,
        sources: SmallVec<SourceSpan, 2>,
        kind: BlobKind,
        raw_total_tokens: u32,
        sensitivity: SensitivityTier,
        created_turn: u64,
    ) -> Result<HandleId, KernelError> {
        if sources.is_empty() {
            return Err(KernelError::InvalidSpan(
                "cannot mint handle with empty SourceSpans".into(),
            ));
        }
        let last = self.last_seq(branch);
        let seq = last
            .checked_add(1)
            .ok_or_else(|| KernelError::InvariantViolation("handle sequence exhausted".into()))?;
        let handle = HandleId { branch, seq };
        self.entries.insert(
            handle,
            HandleEntry {
                handle,
                sources,
                kind,
                raw_total_tokens,
                sensitivity,
                created_turn,
            },
        );
        Ok(handle)
    }

    pub fn get(&self, handle: &HandleId) -> Option<&HandleEntry> {
        self.entries.get(handle)
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&HandleId, &HandleEntry)> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Merges another branch's handle table without mutating existing handles.
    pub fn merge_disjoint(&mut self, other: &HandleTable) {
        for (handle, entry) in &other.entries {
            self.entries.entry(*handle).or_insert_with(|| entry.clone());
        }
    }
}
