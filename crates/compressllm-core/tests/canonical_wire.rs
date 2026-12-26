use compressllm_core::{
    BlobId, BlobKind, DataFormat, EntityId, SourceSpan, TenantKey, wire::CanonicalDecode,
    wire::CanonicalEncode, wire::hash_blob,
};

#[test]
fn canonical_fixtures_stay_bit_exact() {
    let kind = BlobKind::CodeSnapshot {
        uri: "src/auth.rs".into(),
        live_resource: true,
    };
    let encoded_kind = kind.to_canonical_bytes();
    assert_eq!(
        hex::encode(&encoded_kind),
        "0300020b0000007372632f617574682e727301"
    );
    assert_eq!(BlobKind::from_canonical_bytes(&encoded_kind).unwrap(), kind);

    let ent = EntityId::FactSlot("database".into());
    let encoded_ent = ent.to_canonical_bytes();
    assert_eq!(hex::encode(&encoded_ent), "030002080000006461746162617365");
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
    let mut check = span.clone();
    check.verification = true;
    let mut bytes = span.to_canonical_bytes();
    assert_eq!(bytes.pop(), Some(0));
    assert!(SourceSpan::from_canonical_bytes(&bytes).is_err());
    bytes.push(1);
    assert_eq!(check.to_canonical_bytes(), bytes);
    assert_eq!(SourceSpan::from_canonical_bytes(&bytes).unwrap(), check);
    assert_ne!(bid, BlobId::ZERO);
}

#[test]
fn handles_use_full_branch_ids_and_reject_incompatible_envelopes() {
    use compressllm_core::{BranchId, HandleId};
    let handle = HandleId {
        branch: BranchId(0x1020304050607080),
        seq: 8,
    };
    let mut bytes = handle.to_canonical_bytes();
    assert_eq!(hex::encode(&bytes), "0300807060504030201008000000");
    assert_eq!(HandleId::from_canonical_bytes(&bytes).unwrap(), handle);
    bytes[0] = 2;
    assert!(HandleId::from_canonical_bytes(&bytes).is_err());
}
