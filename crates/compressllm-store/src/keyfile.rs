//! Tenant key generation and file persistence.
//!
//! The tenant key roots every hash and encryption key, so it must be secret and must not be a
//! constant in source. Hosts either supply a key from their own secret store or let
//! [`load_or_create_tenant_key`] keep a random one in a private file next to the database.

use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use compressllm_core::TenantKey;
use rand::Rng;

use crate::error::StoreError;

/// Generates a fresh random tenant key from the operating system's secure RNG.
pub fn generate_tenant_key() -> TenantKey {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    TenantKey::from_bytes(bytes)
}

/// The conventional key file for a database at `db_path` (`<db>.tenant-key`).
pub fn default_key_path(db_path: impl AsRef<Path>) -> PathBuf {
    let mut p = db_path.as_ref().as_os_str().to_owned();
    p.push(".tenant-key");
    PathBuf::from(p)
}

/// Loads the tenant key stored at `path`, creating a random one (mode 0600 on Unix) if the file
/// does not exist. Safe against two processes creating it at once: the loser reads the winner's key.
pub fn load_or_create_tenant_key(path: impl AsRef<Path>) -> Result<TenantKey, StoreError> {
    let path = path.as_ref();
    match std::fs::read_to_string(path) {
        Ok(text) => return parse_key(&text, path),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(io_err(path, e)),
    }

    let key = generate_tenant_key();
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(path) {
        Ok(mut f) => {
            f.write_all(hex::encode(key.as_bytes()).as_bytes())
                .and_then(|()| f.sync_all())
                .map_err(|e| io_err(path, e))?;
            Ok(key)
        }
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            let text = std::fs::read_to_string(path).map_err(|e| io_err(path, e))?;
            parse_key(&text, path)
        }
        Err(e) => Err(io_err(path, e)),
    }
}

fn parse_key(text: &str, path: &Path) -> Result<TenantKey, StoreError> {
    let bytes = hex::decode(text.trim())
        .map_err(|e| StoreError::CryptoError(format!("tenant key file {}: {e}", path.display())))?;
    let arr: [u8; 32] = bytes.try_into().map_err(|_| {
        StoreError::CryptoError(format!(
            "tenant key file {} must hold exactly 32 bytes of hex",
            path.display()
        ))
    })?;
    Ok(TenantKey::from_bytes(arr))
}

fn io_err(path: &Path, e: std::io::Error) -> StoreError {
    StoreError::CryptoError(format!("tenant key file {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_keys_differ() {
        assert_ne!(
            generate_tenant_key().as_bytes(),
            generate_tenant_key().as_bytes()
        );
    }

    #[test]
    fn key_file_is_created_once_and_reloaded() {
        let dir = tempfile::tempdir().unwrap();
        let path = default_key_path(dir.path().join("ctx.db"));
        let first = load_or_create_tenant_key(&path).unwrap();
        let second = load_or_create_tenant_key(&path).unwrap();
        assert_eq!(first.as_bytes(), second.as_bytes());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0, "key file must be private");
        }
    }

    #[test]
    fn corrupt_key_file_is_an_error_not_a_new_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("k");
        std::fs::write(&path, "not hex").unwrap();
        assert!(load_or_create_tenant_key(&path).is_err());
        std::fs::write(&path, "abcd").unwrap();
        assert!(load_or_create_tenant_key(&path).is_err());
    }
}
