use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{Key, XChaCha20Poly1305, XNonce};
use compressllm_core::{BlobId, TenantKey};
use rand::Rng;

use crate::error::StoreError;

const NONCE_LEN: usize = 24;

/// Per-blob 256-bit Data Encryption Key enabling instant cryptographic erasure (`redact_blob`).
#[derive(Clone, PartialEq, Eq)]
pub struct BlobDek(pub [u8; 32]);

impl BlobDek {
    pub fn generate() -> Self {
        let mut bytes = [0u8; 32];
        rand::rng().fill_bytes(&mut bytes);
        Self(bytes)
    }
}

impl std::fmt::Debug for BlobDek {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BlobDek([REDACTED])")
    }
}

/// Derives an irreversible 32-byte storage namespace ID from `TenantKey` so raw key bytes never hit SQLite tables.
pub fn tenant_namespace(tenant: &TenantKey) -> [u8; 32] {
    tenant.derive_key("ctx.v1 tenant-namespace")
}

/// The stored form of a conversation key: a hash keyed by a secret derived from the tenant key, so
/// a client's session id cannot be read, or guessed from a list of likely ids, with the database
/// file alone.
pub(crate) fn conversation_key_hash(tenant: &TenantKey, key: &str) -> [u8; 32] {
    let mac_key = tenant.derive_key("ctx.v1 conversation-key");
    *blake3::keyed_hash(&mac_key, key.as_bytes()).as_bytes()
}

/// Derives the tenant Key-Encryption Key (KEK) from `TenantKey` with BLAKE3 `derive_key`.
pub fn derive_tenant_kek(tenant: &TenantKey) -> [u8; 32] {
    tenant.derive_key("ctx.v1 tenant-kek")
}

/// Reads the leading nonce of an envelope. Callers check `len >= NONCE_LEN` first.
fn nonce_from_prefix(envelope: &[u8]) -> XNonce {
    let mut nonce = [0u8; NONCE_LEN];
    nonce.copy_from_slice(&envelope[..NONCE_LEN]);
    XNonce::from(nonce)
}

fn build_aad(tenant_ns: &[u8; 32], blob_id: &BlobId) -> [u8; 64] {
    let mut aad = [0u8; 64];
    aad[..32].copy_from_slice(tenant_ns);
    aad[32..].copy_from_slice(&blob_id.0);
    aad
}

fn build_dek_aad(tenant_ns: &[u8; 32], blob_id: &BlobId) -> [u8; 67] {
    let mut aad = [0u8; 67];
    aad[..32].copy_from_slice(tenant_ns);
    aad[32..64].copy_from_slice(&blob_id.0);
    aad[64..].copy_from_slice(b"dek");
    aad
}

/// Envelope-wraps a per-blob `BlobDek` with `derive_tenant_kek(tenant)` bound to `(tenant_ns, blob_id)`.
pub fn wrap_dek(
    tenant: &TenantKey,
    tenant_ns: &[u8; 32],
    blob_id: &BlobId,
    dek: &BlobDek,
) -> Result<Vec<u8>, StoreError> {
    let kek = derive_tenant_kek(tenant);
    let cipher = XChaCha20Poly1305::new(&Key::from(kek));
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::rng().fill_bytes(&mut nonce_bytes);
    let nonce = &XNonce::from(nonce_bytes);
    let aad = build_dek_aad(tenant_ns, blob_id);

    let ciphertext = cipher
        .encrypt(
            nonce,
            Payload {
                msg: &dek.0,
                aad: &aad,
            },
        )
        .map_err(|e| StoreError::CryptoError(format!("DEK wrap failed: {e}")))?;

    let mut out = Vec::with_capacity(NONCE_LEN + ciphertext.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Unwraps a per-blob `BlobDek` wrapped with [`wrap_dek`], verifying tenant KEK and `(tenant_ns, blob_id)` AAD.
pub fn unwrap_dek(
    tenant: &TenantKey,
    tenant_ns: &[u8; 32],
    blob_id: &BlobId,
    wrapped: &[u8],
) -> Result<BlobDek, StoreError> {
    if wrapped.len() < NONCE_LEN {
        return Err(StoreError::CryptoError(
            "wrapped DEK shorter than 24-byte nonce".into(),
        ));
    }
    let kek = derive_tenant_kek(tenant);
    let cipher = XChaCha20Poly1305::new(&Key::from(kek));
    let nonce = &nonce_from_prefix(wrapped);
    let aad = build_dek_aad(tenant_ns, blob_id);

    let plain = cipher
        .decrypt(
            nonce,
            Payload {
                msg: &wrapped[NONCE_LEN..],
                aad: &aad,
            },
        )
        .map_err(|e| StoreError::CryptoError(format!("DEK unwrap failed: {e}")))?;

    let arr: [u8; 32] = plain
        .try_into()
        .map_err(|_| StoreError::CryptoError("unwrapped DEK has invalid length".into()))?;
    Ok(BlobDek(arr))
}

/// Encrypts arbitrary tenant state (e.g., checkpoints, scopes, audit logs) using the tenant KEK.
pub fn encrypt_tenant_bytes(
    tenant: &TenantKey,
    context: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, StoreError> {
    let kek = derive_tenant_kek(tenant);
    let ns = tenant_namespace(tenant);
    let cipher = XChaCha20Poly1305::new(&Key::from(kek));
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::rng().fill_bytes(&mut nonce_bytes);
    let nonce = &XNonce::from(nonce_bytes);

    let mut aad = Vec::with_capacity(32 + context.len());
    aad.extend_from_slice(&ns);
    aad.extend_from_slice(context);

    let ciphertext = cipher
        .encrypt(
            nonce,
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|e| StoreError::CryptoError(format!("tenant state encryption failed: {e}")))?;

    let mut out = Vec::with_capacity(NONCE_LEN + ciphertext.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Decrypts tenant state encrypted with [`encrypt_tenant_bytes`], verifying tenant KEK and context AAD.
pub fn decrypt_tenant_bytes(
    tenant: &TenantKey,
    context: &[u8],
    envelope: &[u8],
) -> Result<Vec<u8>, StoreError> {
    if envelope.len() < NONCE_LEN {
        return Err(StoreError::CryptoError(
            "tenant state envelope shorter than 24-byte nonce".into(),
        ));
    }
    let kek = derive_tenant_kek(tenant);
    let ns = tenant_namespace(tenant);
    let cipher = XChaCha20Poly1305::new(&Key::from(kek));
    let nonce = &nonce_from_prefix(envelope);

    let mut aad = Vec::with_capacity(32 + context.len());
    aad.extend_from_slice(&ns);
    aad.extend_from_slice(context);

    cipher
        .decrypt(
            nonce,
            Payload {
                msg: &envelope[NONCE_LEN..],
                aad: &aad,
            },
        )
        .map_err(|e| StoreError::CryptoError(format!("tenant state decryption failed: {e}")))
}

/// Encrypts raw blob payload with `XChaCha20Poly1305`, binding `(tenant_ns, blob_id)` via AEAD AAD.
pub fn encrypt_blob(
    dek: &BlobDek,
    tenant_ns: &[u8; 32],
    blob_id: &BlobId,
    plaintext: &[u8],
) -> Result<Vec<u8>, StoreError> {
    let cipher = XChaCha20Poly1305::new(&Key::from(dek.0));
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::rng().fill_bytes(&mut nonce_bytes);
    let nonce = &XNonce::from(nonce_bytes);
    let aad = build_aad(tenant_ns, blob_id);

    let ciphertext = cipher
        .encrypt(
            nonce,
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|e| StoreError::CryptoError(format!("encryption failed: {e}")))?;

    let mut out = Vec::with_capacity(NONCE_LEN + ciphertext.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Decrypts an encrypted blob envelope (`nonce || ciphertext`), verifying AAD integrity.
pub fn decrypt_blob(
    dek: &BlobDek,
    tenant_ns: &[u8; 32],
    blob_id: &BlobId,
    envelope: &[u8],
) -> Result<Vec<u8>, StoreError> {
    if envelope.len() < NONCE_LEN {
        return Err(StoreError::CryptoError(
            "encrypted envelope shorter than 24-byte nonce".into(),
        ));
    }
    let cipher = XChaCha20Poly1305::new(&Key::from(dek.0));
    let nonce = &nonce_from_prefix(envelope);
    let aad = build_aad(tenant_ns, blob_id);

    cipher
        .decrypt(
            nonce,
            Payload {
                msg: &envelope[NONCE_LEN..],
                aad: &aad,
            },
        )
        .map_err(|e| StoreError::CryptoError(format!("decryption failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_encrypt_decrypt_and_shred_isolation() {
        let tenant = TenantKey::from_bytes([11u8; 32]);
        let ns = tenant_namespace(&tenant);
        let blob_id = BlobId([22u8; 32]);
        let dek = BlobDek::generate();
        let secret = b"AWS_SECRET_ACCESS_KEY=super_secret_value";

        let env = encrypt_blob(&dek, &ns, &blob_id, secret).unwrap();
        assert!(!env.windows(secret.len()).any(|w| w == secret));
        let plain = decrypt_blob(&dek, &ns, &blob_id, &env).unwrap();
        assert_eq!(plain, secret);

        // Wrong blob ID (AAD mismatch) must fail decryption
        let wrong_id = BlobId([99u8; 32]);
        assert!(decrypt_blob(&dek, &ns, &wrong_id, &env).is_err());
    }

    #[test]
    fn kek_wrap_unwrap_and_tenant_state_encryption_enforces_aad_and_key() {
        let t1 = TenantKey::from_bytes([11u8; 32]);
        let t2 = TenantKey::from_bytes([22u8; 32]);
        let ns1 = tenant_namespace(&t1);
        let blob_id = BlobId([33u8; 32]);
        let other_blob = BlobId([44u8; 32]);
        let dek = BlobDek::generate();

        let wrapped = wrap_dek(&t1, &ns1, &blob_id, &dek).unwrap();
        assert_eq!(wrapped.len(), 72);
        assert_eq!(unwrap_dek(&t1, &ns1, &blob_id, &wrapped).unwrap(), dek);
        assert!(unwrap_dek(&t2, &ns1, &blob_id, &wrapped).is_err());
        assert!(unwrap_dek(&t1, &ns1, &other_blob, &wrapped).is_err());

        let state_env = encrypt_tenant_bytes(&t1, b"scopes:v1", b"promoted fact").unwrap();
        assert_eq!(
            decrypt_tenant_bytes(&t1, b"scopes:v1", &state_env).unwrap(),
            b"promoted fact"
        );
        assert!(decrypt_tenant_bytes(&t2, b"scopes:v1", &state_env).is_err());
        assert!(decrypt_tenant_bytes(&t1, b"wrong:ctx", &state_env).is_err());
    }
}
