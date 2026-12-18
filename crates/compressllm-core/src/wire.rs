use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::KernelError;
use crate::types::{BlobId, PieceId, RootHash};

/// Canonical version identifier for persisted wire envelopes and Merkle hashes.
pub const WIRE_VERSION_V1: u16 = 1;

const DOMAIN_BLOB: &str = "ctx.v1 blob-id";
const DOMAIN_PIECE: &str = "ctx.v1 piece-id";
const DOMAIN_NODE: &str = "ctx.v1 node-hash";
const DOMAIN_ROOT: &str = "ctx.v1 root-hash";
const DOMAIN_PREFIX: &str = "ctx.v1 prefix-hash";

/// 32-byte tenant-scoped key used with keyed BLAKE3 to isolate content-addressed IDs across tenants.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TenantKey([u8; 32]);

impl TenantKey {
    /// Derives an independent 32-byte key for one purpose (hashing, namespacing, encryption).
    ///
    /// Uses BLAKE3 `derive_key`, so the purpose keys are unrelated to each other and to the tenant
    /// key itself. `context` must be a fixed, globally unique, hard-coded string.
    pub fn derive_key(&self, context: &str) -> [u8; 32] {
        blake3::derive_key(context, &self.0)
    }

    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::fmt::Debug for TenantKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key bytes, not even a prefix.
        f.write_str("TenantKey(..)")
    }
}

fn keyed_domain_hash(tenant: &TenantKey, domain: &str, parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_keyed(&tenant.derive_key(domain));
    hasher.update(&WIRE_VERSION_V1.to_le_bytes());
    for part in parts {
        let len = u64::try_from(part.len()).unwrap_or(u64::MAX);
        hasher.update(&len.to_le_bytes());
        hasher.update(part);
    }
    *hasher.finalize().as_bytes()
}

/// Computes a tenant-keyed, domain-separated `BlobId` over canonical kind header and payload.
pub fn hash_blob(tenant: &TenantKey, canonical_kind: &[u8], payload: &[u8]) -> BlobId {
    BlobId(keyed_domain_hash(
        tenant,
        DOMAIN_BLOB,
        &[canonical_kind, payload],
    ))
}

/// Computes a tenant-keyed, domain-separated `PieceId`.
pub fn hash_piece(tenant: &TenantKey, canonical: &[u8]) -> PieceId {
    PieceId(keyed_domain_hash(tenant, DOMAIN_PIECE, &[canonical]))
}

/// Computes a tenant-keyed, domain-separated `SumTree` internal/leaf `NodeSummary` hash.
pub fn hash_node(tenant: &TenantKey, canonical: &[u8]) -> [u8; 32] {
    keyed_domain_hash(tenant, DOMAIN_NODE, &[canonical])
}

/// Computes a tenant-keyed, domain-separated `RootHash`.
pub fn hash_root(tenant: &TenantKey, canonical: &[u8]) -> RootHash {
    RootHash(keyed_domain_hash(tenant, DOMAIN_ROOT, &[canonical]))
}

/// Computes a tenant-keyed prefix hash for KV-cache stability verification (`I4`).
pub fn hash_prefix(tenant: &TenantKey, canonical: &[u8]) -> [u8; 32] {
    keyed_domain_hash(tenant, DOMAIN_PREFIX, &[canonical])
}

/// Deterministic canonical binary encoder for versioned wire envelopes.
#[derive(Debug, Default, Clone)]
pub struct CanonicalEncoder {
    buf: Vec<u8>,
}

impl CanonicalEncoder {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_version_v1() -> Self {
        let mut enc = Self::new();
        enc.write_u16(WIRE_VERSION_V1);
        enc
    }

    pub fn finish(self) -> Vec<u8> {
        self.buf
    }

    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_fixed<const N: usize>(&mut self, bytes: &[u8; N]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        let len = u32::try_from(bytes.len()).expect("canonical byte slice exceeds u32::MAX");
        self.write_u32(len);
        self.buf.extend_from_slice(bytes);
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    pub fn write_option<T: CanonicalEncode>(&mut self, opt: &Option<T>) {
        match opt {
            None => self.write_u8(0),
            Some(v) => {
                self.write_u8(1);
                v.encode_canonical(self);
            }
        }
    }

    pub fn write_slice<T: CanonicalEncode>(&mut self, items: &[T]) {
        let len = u32::try_from(items.len()).expect("canonical slice exceeds u32::MAX");
        self.write_u32(len);
        for item in items {
            item.encode_canonical(self);
        }
    }

    pub fn write_btree_set<T: CanonicalEncode>(&mut self, set: &BTreeSet<T>) {
        let len = u32::try_from(set.len()).expect("canonical set exceeds u32::MAX");
        self.write_u32(len);
        for item in set {
            item.encode_canonical(self);
        }
    }

    pub fn write_btree_map<K: CanonicalEncode, V: CanonicalEncode>(
        &mut self,
        map: &BTreeMap<K, V>,
    ) {
        let len = u32::try_from(map.len()).expect("canonical map exceeds u32::MAX");
        self.write_u32(len);
        for (k, v) in map {
            k.encode_canonical(self);
            v.encode_canonical(self);
        }
    }
}

/// Deterministic canonical binary decoder with strict bounds and version checks.
#[derive(Debug, Clone)]
pub struct CanonicalDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CanonicalDecoder<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn read_version_v1(&mut self) -> Result<u16, KernelError> {
        let v = self.read_u16()?;
        if v != WIRE_VERSION_V1 {
            return Err(KernelError::WireDecodeError(format!(
                "unsupported wire version {v}, expected {WIRE_VERSION_V1}"
            )));
        }
        Ok(v)
    }

    pub fn ensure_eof(&self) -> Result<(), KernelError> {
        if self.pos != self.buf.len() {
            return Err(KernelError::WireDecodeError(format!(
                "trailing {} bytes in canonical frame",
                self.buf.len() - self.pos
            )));
        }
        Ok(())
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], KernelError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| KernelError::WireDecodeError("length overflow".into()))?;
        if end > self.buf.len() {
            return Err(KernelError::WireDecodeError(format!(
                "unexpected EOF at offset {}, needed {} bytes",
                self.pos, n
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> Result<u8, KernelError> {
        Ok(self.take(1)?[0])
    }

    pub fn read_bool(&mut self) -> Result<bool, KernelError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid boolean byte {other}"
            ))),
        }
    }

    pub fn read_u16(&mut self) -> Result<u16, KernelError> {
        let raw: [u8; 2] = self
            .take(2)?
            .try_into()
            .map_err(|_| KernelError::WireDecodeError("u16 slice error".into()))?;
        Ok(u16::from_le_bytes(raw))
    }

    pub fn read_u32(&mut self) -> Result<u32, KernelError> {
        let raw: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| KernelError::WireDecodeError("u32 slice error".into()))?;
        Ok(u32::from_le_bytes(raw))
    }

    pub fn read_u64(&mut self) -> Result<u64, KernelError> {
        let raw: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| KernelError::WireDecodeError("u64 slice error".into()))?;
        Ok(u64::from_le_bytes(raw))
    }

    pub fn read_fixed<const N: usize>(&mut self) -> Result<[u8; N], KernelError> {
        self.take(N)?
            .try_into()
            .map_err(|_| KernelError::WireDecodeError("fixed array slice error".into()))
    }

    pub fn read_bytes(&mut self) -> Result<Vec<u8>, KernelError> {
        let len = self.read_u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    pub fn read_str(&mut self) -> Result<String, KernelError> {
        let len = self.read_u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|e| KernelError::WireDecodeError(format!("invalid UTF-8: {e}")))
    }

    pub fn read_option<T: CanonicalDecode>(&mut self) -> Result<Option<T>, KernelError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(T::decode_canonical(self)?)),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid option tag {other}"
            ))),
        }
    }

    pub fn read_vec<T: CanonicalDecode>(&mut self) -> Result<Vec<T>, KernelError> {
        let len = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            out.push(T::decode_canonical(self)?);
        }
        Ok(out)
    }

    pub fn read_btree_set<T: CanonicalDecode + Ord>(&mut self) -> Result<BTreeSet<T>, KernelError> {
        let len = self.read_u32()? as usize;
        let mut set = BTreeSet::new();
        for _ in 0..len {
            set.insert(T::decode_canonical(self)?);
        }
        Ok(set)
    }

    pub fn read_btree_map<K: CanonicalDecode + Ord, V: CanonicalDecode>(
        &mut self,
    ) -> Result<BTreeMap<K, V>, KernelError> {
        let len = self.read_u32()? as usize;
        let mut map = BTreeMap::new();
        for _ in 0..len {
            let k = K::decode_canonical(self)?;
            let v = V::decode_canonical(self)?;
            map.insert(k, v);
        }
        Ok(map)
    }
}

/// Deterministic versioned wire encoding trait.
pub trait CanonicalEncode {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder);

    fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut enc = CanonicalEncoder::with_version_v1();
        self.encode_canonical(&mut enc);
        enc.finish()
    }
}

/// Deterministic versioned wire decoding trait.
pub trait CanonicalDecode: Sized {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError>;

    fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, KernelError> {
        let mut dec = CanonicalDecoder::new(bytes);
        dec.read_version_v1()?;
        let val = Self::decode_canonical(&mut dec)?;
        dec.ensure_eof()?;
        Ok(val)
    }
}

impl CanonicalEncode for u32 {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(*self);
    }
}

impl CanonicalDecode for u32 {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        dec.read_u32()
    }
}

impl CanonicalEncode for u64 {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(*self);
    }
}

impl CanonicalDecode for u64 {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        dec.read_u64()
    }
}

impl CanonicalEncode for String {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(self);
    }
}

impl CanonicalDecode for String {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        dec.read_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenant_keyed_blake3_prevents_cross_tenant_correlation() {
        let t1 = TenantKey::from_bytes([1u8; 32]);
        let t2 = TenantKey::from_bytes([2u8; 32]);
        let payload = b"confidential acquisition memo";
        let id1 = hash_blob(&t1, b"turn", payload);
        let id2 = hash_blob(&t2, b"turn", payload);
        assert_ne!(id1, id2);
        assert_eq!(id1, hash_blob(&t1, b"turn", payload));
    }

    #[test]
    fn purpose_keys_are_independent_of_each_other_and_of_the_tenant_key() {
        let t = TenantKey::from_bytes([9u8; 32]);
        let a = t.derive_key("ctx.test a");
        let b = t.derive_key("ctx.test b");
        assert_ne!(a, b);
        assert_ne!(&a, t.as_bytes());
        assert_eq!(a, t.derive_key("ctx.test a"));
        assert!(!format!("{t:?}").contains("0909"));
    }

    #[test]
    fn canonical_encoder_round_trip() {
        let mut map = BTreeMap::new();
        map.insert("alpha".to_string(), 10u64);
        map.insert("beta".to_string(), 20u64);
        let mut enc = CanonicalEncoder::with_version_v1();
        enc.write_btree_map(&map);
        let bytes = enc.finish();

        let mut dec = CanonicalDecoder::new(&bytes);
        dec.read_version_v1().unwrap();
        let decoded: BTreeMap<String, u64> = dec.read_btree_map().unwrap();
        dec.ensure_eof().unwrap();
        assert_eq!(map, decoded);
    }
}
