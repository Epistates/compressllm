/// Golden canonical v1 wire fixtures ensuring permanent `RootHash` and wire-codec compatibility across upgrades.
pub fn golden_wire_v1_blob_kind_hex() -> &'static str {
    "0100020b0000007372632f617574682e727301"
}

pub fn golden_wire_v1_entity_slot_hex() -> &'static str {
    "010002080000006461746162617365"
}

#[cfg(test)]
mod tests {
    use compressllm_core::{
        BlobId, BlobKind, DataFormat, EntityId, SourceSpan, TenantKey, wire::CanonicalDecode,
        wire::CanonicalEncode, wire::hash_blob,
    };

    use super::*;

    #[test]
    fn wire_v1_golden_fixtures_stay_bit_exact() {
        let kind = BlobKind::CodeSnapshot {
            uri: "src/auth.rs".into(),
            live_resource: true,
        };
        let encoded_kind = kind.to_canonical_bytes();
        assert_eq!(hex::encode(&encoded_kind), golden_wire_v1_blob_kind_hex());
        assert_eq!(BlobKind::from_canonical_bytes(&encoded_kind).unwrap(), kind);

        let ent = EntityId::FactSlot("database".into());
        let encoded_ent = ent.to_canonical_bytes();
        assert_eq!(hex::encode(&encoded_ent), golden_wire_v1_entity_slot_hex());
        assert_eq!(EntityId::from_canonical_bytes(&encoded_ent).unwrap(), ent);

        let df = DataFormat::MarkdownTable;
        assert_eq!(
            DataFormat::from_canonical_bytes(&df.to_canonical_bytes()).unwrap(),
            df
        );

        let tenant = TenantKey::from_bytes([7u8; 32]);
        let bid = hash_blob(&tenant, &encoded_kind, b"fn ok() {}");
        let span = SourceSpan::new(bid, 0..10, 1..2, None).unwrap();
        let dec_span = SourceSpan::from_canonical_bytes(&span.to_canonical_bytes()).unwrap();
        assert_eq!(span, dec_span);
        assert_ne!(bid, BlobId::ZERO);
    }
}
