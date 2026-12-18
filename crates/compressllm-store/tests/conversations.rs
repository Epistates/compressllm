//! The proxy's conversation table: same behavior in both stores, survives a reopen, prunes by age
//! and by least recent use, and does not expose client ids or state.

use compressllm_core::{BranchId, TenantKey};
use compressllm_store::traits::{ConversationRecord, ConversationStore};
use compressllm_store::{DurabilityMode, InMemoryStore, SqliteStore};
use tempfile::TempDir;

fn tenant(n: u8) -> TenantKey {
    TenantKey::from_bytes([n; 32])
}

fn record(branch: u64, last_used_ns: u64, state: &str) -> ConversationRecord {
    ConversationRecord {
        branch_id: BranchId(branch),
        last_used_ns,
        state: state.as_bytes().to_vec(),
    }
}

async fn exercise<S: ConversationStore>(store: &S) {
    let t = tenant(1);
    assert_eq!(store.get_conversation(&t, "a").await.unwrap(), None);

    store
        .put_conversation(&t, "a", &record(7, 100, "state-a"))
        .await
        .unwrap();
    assert_eq!(
        store.get_conversation(&t, "a").await.unwrap(),
        Some(record(7, 100, "state-a"))
    );

    // A second put replaces the first.
    store
        .put_conversation(&t, "a", &record(7, 200, "state-a2"))
        .await
        .unwrap();
    assert_eq!(store.count_conversations(&t).await.unwrap(), 1);
    assert_eq!(
        store.get_conversation(&t, "a").await.unwrap(),
        Some(record(7, 200, "state-a2"))
    );

    // Another tenant sees nothing and cannot disturb it.
    let other = tenant(2);
    assert_eq!(store.get_conversation(&other, "a").await.unwrap(), None);
    store
        .put_conversation(&other, "a", &record(1, 1, "theirs"))
        .await
        .unwrap();
    assert_eq!(
        store.get_conversation(&t, "a").await.unwrap(),
        Some(record(7, 200, "state-a2"))
    );

    store.delete_conversation(&t, "a").await.unwrap();
    store.delete_conversation(&t, "a").await.unwrap();
    assert_eq!(store.count_conversations(&t).await.unwrap(), 0);
    assert_eq!(store.count_conversations(&other).await.unwrap(), 1);
}

async fn prunes<S: ConversationStore>(store: &S) {
    let t = tenant(3);
    for (i, key) in ["c0", "c1", "c2", "c3", "c4"].iter().enumerate() {
        store
            .put_conversation(&t, key, &record(i as u64, 1_000 + i as u64 * 10, "s"))
            .await
            .unwrap();
    }
    // Rows last used before the cutoff go first.
    assert_eq!(
        store.conversation_branches(&t).await.unwrap(),
        (0..5).map(BranchId).collect::<Vec<_>>()
    );
    let mut gone = store.prune_conversations(&t, 100, 1_020).await.unwrap();
    gone.sort();
    assert_eq!(gone, vec![BranchId(0), BranchId(1)]);
    assert_eq!(store.get_conversation(&t, "c0").await.unwrap(), None);
    assert_eq!(store.get_conversation(&t, "c1").await.unwrap(), None);
    assert_eq!(store.count_conversations(&t).await.unwrap(), 3);

    // Then the least recently used past the cap.
    assert_eq!(
        store.prune_conversations(&t, 2, 0).await.unwrap(),
        vec![BranchId(2)]
    );
    assert_eq!(store.get_conversation(&t, "c2").await.unwrap(), None);
    assert!(store.get_conversation(&t, "c3").await.unwrap().is_some());
    assert!(store.get_conversation(&t, "c4").await.unwrap().is_some());

    // Pruning one tenant leaves another's rows alone.
    let other = tenant(4);
    store
        .put_conversation(&other, "x", &record(9, 1, "s"))
        .await
        .unwrap();
    let mut gone = store.prune_conversations(&t, 0, u64::MAX).await.unwrap();
    gone.sort();
    assert_eq!(gone, vec![BranchId(3), BranchId(4)]);
    assert_eq!(
        store.conversation_branches(&other).await.unwrap(),
        vec![BranchId(9)]
    );
    assert_eq!(store.count_conversations(&other).await.unwrap(), 1);
}

#[tokio::test]
async fn both_stores_keep_conversations_per_tenant() {
    exercise(&InMemoryStore::new()).await;
    exercise(&SqliteStore::open_in_memory().unwrap()).await;
}

#[tokio::test]
async fn both_stores_prune_by_age_then_least_recent_use() {
    prunes(&InMemoryStore::new()).await;
    prunes(&SqliteStore::open_in_memory().unwrap()).await;
}

#[tokio::test]
async fn conversations_survive_a_reopen_and_hide_the_client_id_and_state() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("ctx.sqlite");
    let t = tenant(5);
    {
        let store = SqliteStore::open(&db, DurabilityMode::Normal).unwrap();
        store
            .put_conversation(
                &t,
                "session-id-4f0c9b7e-visible?",
                &record(3, 55, "message-fingerprints-here"),
            )
            .await
            .unwrap();
    }
    let store = SqliteStore::open(&db, DurabilityMode::Normal).unwrap();
    assert_eq!(
        store
            .get_conversation(&t, "session-id-4f0c9b7e-visible?")
            .await
            .unwrap(),
        Some(record(3, 55, "message-fingerprints-here"))
    );
    drop(store);

    // Neither the id nor the state is readable in the file.
    let raw = std::fs::read(&db).unwrap();
    let contains = |needle: &[u8]| raw.windows(needle.len()).any(|w| w == needle);
    assert!(!contains(b"session-id-4f0c9b7e"));
    assert!(!contains(b"message-fingerprints-here"));
}
