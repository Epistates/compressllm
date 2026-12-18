use std::collections::{BTreeSet, HashMap};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use serde_json::{Value, json};
use smallvec::SmallVec;
use tokio::sync::{Mutex, OnceCell, mpsc};
use tracing::{info, warn};

use ctx_core::{
    AuthorityTier, BlobKind, BranchId, KernelError, ProviderCacheProfile, SensitivityTier, TurnRole,
};
use ctx_runtime::providers::{NativeHistory, render_for_profile_with};
use ctx_runtime::{ContextSession, RenderedTurn, RuntimeError, tool_definitions};
use ctx_store::traits::{ConversationRecord, ConversationStore};
use ctx_store::{BlobStore, FtsIndex, RefStore};

use crate::conversation::{
    ClientMessage, Dialect, IncomingTurn, ParsedRequest, SeenMessage, conversation_key,
    decode_seen, encode_seen, last_user_query, parse_request, prompt_tokens_from_usage,
    response_assistant_text, seen_is_prefix,
};
use crate::native::plan_native;
use crate::protocol::McpError;
use crate::sse::{SseAccumulator, synthesized_sse_frames};
use crate::thinking::{
    PrefixRecord, PreservedThinking, model_has_preserved_reasoning, model_has_preserved_thinking,
    reconcile, reconcile_responses,
};

#[derive(Clone, Debug)]
pub struct ProxyUpstreamResponse {
    pub status: u16,
    /// Response headers worth passing to the client (request id, rate-limit and retry hints).
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

impl ProxyUpstreamResponse {
    pub fn new(status: u16, body: Value) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body,
        }
    }
}

/// An upstream response whose body is a byte stream, passed on as it arrives.
pub struct ProxyUpstreamStream {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: BoxStream<'static, Result<Bytes, McpError>>,
}

#[async_trait]
pub trait UpstreamForwarder: Send + Sync {
    /// Sends `wire_payload` to the provider endpoint for `path`. `headers` are the client's
    /// request headers that are safe to repeat upstream (`anthropic-version`, `anthropic-beta`,
    /// `openai-beta`). Credentials are the forwarder's own.
    async fn forward(
        &self,
        path: &str,
        wire_payload: Value,
        headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError>;

    /// Whether `model` has preserved thinking, if this forwarder can tell from a model catalog.
    /// `None` leaves it to the proxy's rules for model ids.
    fn preserved_thinking(&self, _model: &str) -> Option<bool> {
        None
    }

    /// Sends a streaming request and returns the upstream's SSE bytes as they arrive.
    ///
    /// The default makes a non-streaming call and replays the result as one burst of frames. It
    /// exists for forwarders that cannot stream (test doubles, dry runs); a forwarder that can
    /// stream must override it.
    async fn forward_stream(
        &self,
        path: &str,
        mut wire_payload: Value,
        headers: &[(String, String)],
    ) -> Result<ProxyUpstreamStream, McpError> {
        if let Some(obj) = wire_payload.as_object_mut() {
            obj.remove("stream");
        }
        let resp = self.forward(path, wire_payload, headers).await?;
        let frames = Dialect::from_path(path)
            .map(|d| synthesized_sse_frames(d, &resp.body))
            .unwrap_or_default();
        Ok(ProxyUpstreamStream {
            status: resp.status,
            headers: resp.headers,
            body: Box::pin(stream::iter(frames.into_iter().map(|f| Ok(Bytes::from(f))))),
        })
    }
}

/// What the proxy sends back to its client.
pub enum ProxyReply {
    Json {
        status: u16,
        headers: Vec<(String, String)>,
        body: Value,
    },
    Stream {
        status: u16,
        headers: Vec<(String, String)>,
        body: BoxStream<'static, Result<Bytes, io::Error>>,
    },
}

/// Limits and access control for the proxy's HTTP side.
#[derive(Clone, Debug)]
pub struct ProxyConfig {
    /// If set, every request must present this token as `x-compressllm-token`, `x-api-key`, or
    /// `Authorization: Bearer`. Required to listen on a non-loopback address.
    pub auth_token: Option<String>,
    /// Largest accepted request body.
    pub max_body_bytes: usize,
    /// How long a client may take to send its request headers.
    pub header_read_timeout: Duration,
    /// How long a client may take to send the request body.
    pub body_read_timeout: Duration,
    /// Most connections served at once.
    pub max_connections: usize,
    /// Most conversations held in memory at once; the least recently used is dropped past this.
    /// A dropped conversation is read back from the store when its client returns.
    pub max_conversations: usize,
    /// Most conversations kept in the store; the least recently used go first.
    pub max_stored_conversations: usize,
    /// A conversation not used for this long starts over on a new branch, and its stored row is
    /// removed.
    pub conversation_max_age: Duration,
    /// Whether to keep the thinking of models with preserved thinking valid: those models bind each
    /// thinking block to the `system`, `tools` and earlier messages, so a fold that changes them
    /// invalidates the thinking after it. Under `Auto` and `On` the proxy holds the system prompt
    /// still between folds, leaves out the retrieval tail, and removes the thinking a fold has made
    /// invalid, naming the count in `x-compressllm-thinking-removed`. `Off` sends thinking as the
    /// kernel renders it. The same holds for the `reasoning` items of an OpenAI Responses request
    /// to GPT-6.2 or later, which the provider would drop without a word.
    pub preserved_thinking: PreservedThinking,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            auth_token: None,
            max_body_bytes: 16 * 1024 * 1024,
            header_read_timeout: Duration::from_secs(10),
            body_read_timeout: Duration::from_secs(60),
            max_connections: 256,
            max_conversations: 1024,
            max_stored_conversations: 10_000,
            conversation_max_age: Duration::from_secs(30 * 24 * 3600),
            preserved_thinking: PreservedThinking::Auto,
        }
    }
}

/// One conversation the proxy follows: the kernel branch that mirrors it and the client
/// messages already ingested into that branch.
struct Conversation {
    key: String,
    branch: Option<BranchId>,
    seen: Vec<SeenMessage>,
    /// What the last accepted request sent upstream, for the thinking check. It follows the
    /// conversation, not its kernel branch, so a rewind is compared with what the provider saw.
    prefix: Option<PrefixRecord>,
    /// Order of use inside this process, for the in-memory cache.
    last_used: u64,
    /// Wall-clock time of the last use, for the stored row and the age limit.
    last_used_ns: u64,
}

struct ProxyState {
    conversations: StdMutex<HashMap<String, Arc<Mutex<Conversation>>>>,
    tick: AtomicU64,
    /// Rows written, to prune the stored table now and then.
    writes: AtomicU64,
    /// The branch of each conversation held in memory, by key. Read without taking a
    /// conversation's lock, so a sweep never waits on a request.
    cached_branches: StdMutex<HashMap<String, BranchId>>,
    /// Serializes changes to the stored list of branches this proxy created.
    owned_lock: Mutex<()>,
    /// Set once the first request (or an explicit call) has swept orphaned branches.
    startup_swept: OnceCell<()>,
}

/// Store key (per session tag) of the branches this proxy forked for conversations. A branch is
/// listed from its creation until the proxy drops it, so a crash between removing a conversation
/// row and dropping its branch leaves a trace the next start can clean up.
fn owned_branches_key(session_tag: &str) -> String {
    format!("proxy-branches:{session_tag}")
}

/// Rows written between prunes of the stored conversation table.
const PRUNE_EVERY_WRITES: u64 = 32;

/// Facts about an assembled prompt that the response path needs.
struct PreparedMeta {
    branch: BranchId,
    turn_seq: u64,
    prefix_hash_hex: String,
    estimated_tokens: u64,
    /// Thinking blocks taken out of the prompt because the prefix they were made for changed.
    thinking_removed: usize,
}

struct Prepared {
    wire: Value,
    meta: PreparedMeta,
    /// What this prompt looks like, to remember once the provider accepts it. `None` when the
    /// thinking check does not apply to the request.
    prefix: Option<PrefixRecord>,
}

/// Local proxy for the Anthropic Messages, OpenAI Chat Completions and OpenAI Responses APIs.
///
/// A harness points its base URL here. For each request the proxy follows the conversation:
/// it ingests only the messages it has not seen, assembles a compressed prompt from the kernel,
/// forwards that upstream with every other request field untouched, and streams the answer back
/// as it arrives. A request it cannot follow is forwarded unmodified.
///
/// Conversations are tracked per client-supplied id (see `conversation_key`) or per hash of
/// the opening messages, each on its own kernel branch forked from `default_branch`, so
/// concurrent conversations never mix. The table is kept in the store, with a bounded cache in
/// front: a client that returns after a restart, or after its conversation left the cache,
/// lands on the same branch and nothing is ingested twice. Rows are removed least recently used
/// first past `max_stored_conversations`, and past `conversation_max_age`.
///
/// What the kernel keeps word for word goes upstream as the client's own messages, so tool
/// calls, tool results, images and thinking blocks arrive intact (see `native`). What it folds
/// is a text summary; an image in a folded message is a stub with its bytes in the blob store.
/// The Responses API works the same way: reasoning items (with their encrypted content), calls
/// and outputs arrive as items. A request that leans on history the server holds
/// (`previous_response_id`, `conversation`, an `item_reference`) is forwarded untouched, since
/// the proxy cannot see that history to count or fold it.
pub struct LocalApiProxy<S> {
    pub session: Arc<ContextSession<S>>,
    pub forwarder: Arc<dyn UpstreamForwarder>,
    /// The branch each conversation forks from. It holds anything the host pinned up front.
    pub default_branch: BranchId,
    pub config: ProxyConfig,
    state: Arc<ProxyState>,
}

impl<S> Clone for LocalApiProxy<S> {
    fn clone(&self) -> Self {
        Self {
            session: Arc::clone(&self.session),
            forwarder: Arc::clone(&self.forwarder),
            default_branch: self.default_branch,
            config: self.config.clone(),
            state: Arc::clone(&self.state),
        }
    }
}

impl<S: BlobStore + RefStore + FtsIndex + ConversationStore + 'static> LocalApiProxy<S> {
    pub fn new(session: Arc<ContextSession<S>>, forwarder: Arc<dyn UpstreamForwarder>) -> Self {
        Self {
            session,
            forwarder,
            default_branch: BranchId::MAIN,
            config: ProxyConfig::default(),
            state: Arc::new(ProxyState {
                conversations: StdMutex::new(HashMap::new()),
                tick: AtomicU64::new(0),
                writes: AtomicU64::new(0),
                cached_branches: StdMutex::new(HashMap::new()),
                owned_lock: Mutex::new(()),
                startup_swept: OnceCell::new(),
            }),
        }
    }

    pub fn with_branch(mut self, branch: BranchId) -> Self {
        self.default_branch = branch;
        self
    }

    pub fn with_config(mut self, config: ProxyConfig) -> Self {
        self.config = config;
        self
    }

    /// The kernel branches of the conversations currently held in memory.
    pub async fn conversation_branches(&self) -> Vec<BranchId> {
        let convs: Vec<_> = self
            .state
            .conversations
            .lock()
            .expect("conversation table lock")
            .values()
            .cloned()
            .collect();
        let mut out = Vec::new();
        for c in convs {
            if let Some(b) = c.lock().await.branch {
                out.push(b);
            }
        }
        out.sort();
        out
    }

    fn cached_conversation(&self, key: &str) -> Option<Arc<Mutex<Conversation>>> {
        self.state
            .conversations
            .lock()
            .expect("conversation table lock")
            .get(key)
            .cloned()
    }

    fn max_age_ns(&self) -> u64 {
        u64::try_from(self.config.conversation_max_age.as_nanos()).unwrap_or(u64::MAX)
    }

    async fn tenant(&self) -> ctx_core::TenantKey {
        self.session.kernel.lock().await.config().tenant.clone()
    }

    /// Reads a conversation back from the store. It is used only if its branch still exists in
    /// the kernel and it has not outlived `conversation_max_age`.
    async fn load_conversation(&self, key: &str, now_ns: u64) -> Option<Conversation> {
        let tenant = self.tenant().await;
        let record = match self.session.store.get_conversation(&tenant, key).await {
            Ok(Some(r)) => r,
            Ok(None) => return None,
            Err(e) => {
                warn!(error = %e, "could not read the stored conversation");
                return None;
            }
        };
        let stale = now_ns.saturating_sub(record.last_used_ns) > self.max_age_ns();
        let (seen, prefix) = match decode_seen(&record.state) {
            Some((s, p)) => (Some(s), p),
            None => (None, None),
        };
        let branch_turns = self
            .session
            .kernel
            .lock()
            .await
            .branch(record.branch_id)
            .ok()
            .map(|b| b.turn_seq());
        let usable = !stale
            && seen.as_ref().is_some_and(|s| {
                branch_turns.is_some_and(|max| {
                    s.iter()
                        .flat_map(|m| m.turns.iter().flatten())
                        .all(|&t| t <= max)
                })
            });
        if !usable {
            if let Err(e) = self.session.store.delete_conversation(&tenant, key).await {
                warn!(error = %e, "could not remove a stale stored conversation");
            }
            // Its branch is now unreferenced, so the sweep drops it.
            self.sweep_orphan_branches().await;
            return None;
        }
        Some(Conversation {
            key: key.to_owned(),
            branch: Some(record.branch_id),
            seen: seen.unwrap_or_default(),
            prefix,
            last_used: 0,
            last_used_ns: record.last_used_ns,
        })
    }

    /// The conversation for `key`: from memory, else from the store, else a new one.
    async fn conversation(&self, key: &str) -> Arc<Mutex<Conversation>> {
        if let Some(c) = self.cached_conversation(key) {
            return c;
        }
        let now_ns = self.session.now_ns();
        let loaded = self.load_conversation(key, now_ns).await;
        let tick = self.state.tick.fetch_add(1, Ordering::Relaxed);
        let mut table = self
            .state
            .conversations
            .lock()
            .expect("conversation table lock");
        if let Some(c) = table.get(key) {
            // Another request for this conversation loaded it first.
            return Arc::clone(c);
        }
        if table.len() >= self.config.max_conversations.max(1) {
            // Drop the least recently used conversation that nobody is working in.
            let victim = table
                .iter()
                .filter_map(|(k, c)| c.try_lock().ok().map(|g| (g.last_used, k.clone())))
                .min()
                .map(|(_, k)| k);
            if let Some(k) = victim {
                table.remove(&k);
                self.state
                    .cached_branches
                    .lock()
                    .expect("cached branches lock")
                    .remove(&k);
            }
        }
        let mut fresh = loaded.unwrap_or(Conversation {
            key: key.to_owned(),
            branch: None,
            seen: Vec::new(),
            prefix: None,
            last_used: 0,
            last_used_ns: now_ns,
        });
        fresh.last_used = tick;
        if let Some(b) = fresh.branch {
            self.state
                .cached_branches
                .lock()
                .expect("cached branches lock")
                .insert(key.to_owned(), b);
        }
        let conv = Arc::new(Mutex::new(fresh));
        table.insert(key.to_owned(), Arc::clone(&conv));
        conv
    }

    /// Writes a conversation to the store, and now and then removes the oldest rows.
    async fn persist(&self, conv: &Conversation) {
        let Some(branch_id) = conv.branch else {
            return;
        };
        let tenant = self.tenant().await;
        let record = ConversationRecord {
            branch_id,
            last_used_ns: conv.last_used_ns,
            state: encode_seen(&conv.seen, conv.prefix.as_ref()),
        };
        if let Err(e) = self
            .session
            .store
            .put_conversation(&tenant, &conv.key, &record)
            .await
        {
            warn!(error = %e, "could not store the conversation");
            return;
        }
        let writes = self.state.writes.fetch_add(1, Ordering::Relaxed) + 1;
        if writes % PRUNE_EVERY_WRITES == 0 {
            self.prune_conversations().await;
        }
    }

    /// Removes stored conversations past the age limit, then the least recently used past
    /// `max_stored_conversations`, and drops the kernel branch of each one that nothing else uses
    /// (see [`Self::sweep_orphan_branches`]). Returns how many rows went. Runs by itself every
    /// few writes; call it to prune at once.
    pub async fn prune_conversations(&self) -> usize {
        let tenant = self.tenant().await;
        let cutoff = self.session.now_ns().saturating_sub(self.max_age_ns());
        match self
            .session
            .store
            .prune_conversations(&tenant, self.config.max_stored_conversations, cutoff)
            .await
        {
            Ok(removed) => {
                if !removed.is_empty() {
                    self.sweep_orphan_branches().await;
                }
                removed.len()
            }
            Err(e) => {
                warn!(error = %e, "could not prune the stored conversations");
                0
            }
        }
    }

    async fn read_owned(&self, tenant: &ctx_core::TenantKey, tag: &str) -> BTreeSet<BranchId> {
        match self
            .session
            .store
            .get_state_kv(tenant, &owned_branches_key(tag))
            .await
        {
            Ok(Some(bytes)) => serde_json::from_slice::<Vec<u64>>(&bytes)
                .map(|ids| ids.into_iter().map(BranchId).collect())
                .unwrap_or_default(),
            Ok(None) => BTreeSet::new(),
            Err(e) => {
                warn!(error = %e, "could not read the proxy's branch list");
                BTreeSet::new()
            }
        }
    }

    async fn write_owned(
        &self,
        tenant: &ctx_core::TenantKey,
        tag: &str,
        owned: &BTreeSet<BranchId>,
    ) {
        let ids: Vec<u64> = owned.iter().map(|b| b.0).collect();
        let bytes = serde_json::to_vec(&ids).expect("branch ids serialize");
        if let Err(e) = self
            .session
            .store
            .put_state_kv(tenant, &owned_branches_key(tag), &bytes)
            .await
        {
            warn!(error = %e, "could not store the proxy's branch list");
        }
    }

    /// Notes that this proxy created `branch` for a conversation.
    async fn mark_owned(&self, branch: BranchId) {
        let (tenant, tag) = {
            let k = self.session.kernel.lock().await;
            (k.config().tenant.clone(), k.config().session_tag.clone())
        };
        let _guard = self.state.owned_lock.lock().await;
        let mut owned = self.read_owned(&tenant, &tag).await;
        if owned.insert(branch) {
            self.write_owned(&tenant, &tag, &owned).await;
        }
    }

    /// Drops every kernel branch this proxy created that no conversation uses any more: none in
    /// the store, none in memory. Returns how many were dropped.
    ///
    /// This is how a branch goes after its conversation row is removed as stale or pruned, after
    /// a client rewinds its history onto a new branch, and after a crash between those steps
    /// (the proxy keeps a stored list of the branches it created, and runs this once on its first
    /// request). A branch the kernel refuses to drop, for example one with a compaction in
    /// flight, stays on the list and is retried on the next sweep.
    ///
    /// Only branches on that list are touched, never the default branch or one the host made.
    /// A branch is listed only after the fork that made it is durable in the session's store, so
    /// every listed id exists in any state the session can resume to, and the kernel never hands
    /// that id to the host. A crash between fork and listing leaves an unlisted branch, which
    /// leaks but is safe.
    pub async fn sweep_orphan_branches(&self) -> usize {
        let (tenant, tag) = {
            let k = self.session.kernel.lock().await;
            (k.config().tenant.clone(), k.config().session_tag.clone())
        };
        let _guard = self.state.owned_lock.lock().await;
        let mut owned = self.read_owned(&tenant, &tag).await;
        if owned.is_empty() {
            return 0;
        }
        let stored: BTreeSet<BranchId> =
            match self.session.store.conversation_branches(&tenant).await {
                Ok(v) => v.into_iter().collect(),
                Err(e) => {
                    warn!(error = %e, "could not list the stored conversations' branches");
                    return 0;
                }
            };
        let cached: BTreeSet<BranchId> = self
            .state
            .cached_branches
            .lock()
            .expect("cached branches lock")
            .values()
            .copied()
            .collect();
        let mut dropped = 0;
        let mut changed = false;
        for branch in owned.clone() {
            if branch == BranchId::MAIN || branch == self.default_branch {
                owned.remove(&branch);
                changed = true;
                continue;
            }
            if stored.contains(&branch) || cached.contains(&branch) {
                continue;
            }
            match self.session.drop_branch(branch).await {
                Ok(_) => {
                    dropped += 1;
                    owned.remove(&branch);
                    changed = true;
                }
                Err(RuntimeError::Core(KernelError::UnknownBranch(_))) => {
                    owned.remove(&branch);
                    changed = true;
                }
                Err(e) => warn!(error = %e, branch = branch.0, "could not drop an unused branch"),
            }
        }
        if changed {
            self.write_owned(&tenant, &tag, &owned).await;
        }
        dropped
    }

    /// Forks a fresh branch for a conversation from the template branch and pins the client's
    /// system prompt on it.
    async fn new_branch(&self, key: &str, system: Option<&str>) -> Result<BranchId, McpError> {
        let id = {
            let mut k = self.session.kernel.lock().await;
            k.fork_branch(self.default_branch, None)?
        };
        // Make the fork durable before the branch is listed. A crash can then leave an unlisted
        // orphan (a leak, and safe) but never a listed id the restored kernel has not got and
        // might hand to the host's next fork. If the write fails the branch stays unlisted.
        let durable = match self.session.persist_checkpoint().await {
            Ok(_) => true,
            Err(e) => {
                warn!(error = %e, "could not persist a new branch; it will not be listed");
                false
            }
        };
        // Cache first, then the stored list: a sweep that sees the list entry also sees the cache.
        self.state
            .cached_branches
            .lock()
            .expect("cached branches lock")
            .insert(key.to_owned(), id);
        if durable {
            self.mark_owned(id).await;
        }
        if let Some(sys) = system {
            self.ingest_text(
                id,
                TurnRole::System,
                AuthorityTier::System,
                BlobKind::TurnText,
                sys,
            )
            .await?;
        }
        Ok(id)
    }

    async fn ingest_text(
        &self,
        branch: BranchId,
        role: TurnRole,
        authority: AuthorityTier,
        kind: BlobKind,
        text: &str,
    ) -> Result<Option<u64>, McpError> {
        if text.is_empty() {
            return Ok(None);
        }
        self.ingest_bytes(branch, role, authority, kind, text.as_bytes().to_vec())
            .await
            .map(Some)
    }

    /// Ingests one turn and returns the kernel turn it became.
    async fn ingest_bytes(
        &self,
        branch: BranchId,
        role: TurnRole,
        authority: AuthorityTier,
        kind: BlobKind,
        bytes: Vec<u8>,
    ) -> Result<u64, McpError> {
        self.session
            .ingest_turn(
                branch,
                role,
                authority,
                SensitivityTier::Internal,
                kind,
                bytes,
                SmallVec::new(),
                self.session.now_ns(),
            )
            .await?;
        // Nothing else ingests on this branch while the conversation is locked, so the branch's
        // turn counter is the turn just taken.
        Ok(self.session.kernel.lock().await.branch(branch)?.turn_seq())
    }

    /// Ingests a client turn: an image as a blob of its bytes, anything else as text.
    async fn ingest_incoming(
        &self,
        branch: BranchId,
        turn: &IncomingTurn,
    ) -> Result<Option<u64>, McpError> {
        match turn.image_payload() {
            Some((kind, bytes)) => self
                .ingest_bytes(branch, turn.role, turn.authority, kind, bytes)
                .await
                .map(Some),
            None => {
                self.ingest_text(
                    branch,
                    turn.role,
                    turn.authority,
                    turn.kind.clone(),
                    &turn.text,
                )
                .await
            }
        }
    }

    /// Brings the conversation up to date with the client's full message list and assembles the
    /// prompt to send upstream.
    async fn prepare(
        &self,
        conv: &mut Conversation,
        dialect: Dialect,
        body: &Value,
        parsed: &ParsedRequest,
    ) -> Result<Prepared, McpError> {
        conv.last_used = self.state.tick.fetch_add(1, Ordering::Relaxed);
        let had_branch = conv.branch.is_some();
        let now_ns = self.session.now_ns();
        if now_ns.saturating_sub(conv.last_used_ns) > self.max_age_ns() {
            // Idle past the age limit: start over rather than extend an old branch.
            conv.branch = None;
        }
        conv.last_used_ns = now_ns;
        if let Some(b) = conv.branch {
            // A branch the kernel no longer has (dropped by a prune that raced this request)
            // cannot be extended.
            if self.session.kernel.lock().await.branch(b).is_err() {
                conv.branch = None;
            }
        }
        let follows = conv.branch.is_some() && seen_is_prefix(&conv.seen, &parsed.messages);
        let mut replaced_branch = false;
        let branch = match conv.branch {
            Some(b) if follows => b,
            _ => {
                // First sight of this conversation, the conversation went idle past the age
                // limit, or the client edited or rewound its history: start a new branch and
                // ingest the whole history again. Any branch it had before is left unused.
                replaced_branch = had_branch;
                let b = self.new_branch(&conv.key, parsed.system.as_deref()).await?;
                conv.branch = Some(b);
                conv.seen.clear();
                b
            }
        };

        for (seen, msg) in conv.seen.iter_mut().zip(&parsed.messages) {
            if seen.provisional {
                seen.fingerprint = msg.fingerprint;
                seen.provisional = false;
            }
        }
        let start = conv.seen.len();
        for msg in &parsed.messages[start..] {
            let mut turns = Vec::with_capacity(msg.turns.len());
            for turn in &msg.turns {
                turns.push(self.ingest_incoming(branch, turn).await?);
            }
            conv.seen.push(SeenMessage {
                fingerprint: msg.fingerprint,
                provisional: false,
                turns,
            });
        }
        self.persist(conv).await;
        if replaced_branch {
            // The row now points at the new branch, so the old one is unused.
            self.sweep_orphan_branches().await;
        }

        // A model with preserved thinking binds each thinking block to everything before it. The
        // retrieval tail rides on the newest message for one request and is gone from the next,
        // which would change the prefix of the block that answer produced. So there is none.
        let guarded = self.thinking_guarded(dialect, body);
        let query = if guarded {
            None
        } else {
            last_user_query(&parsed.messages)
        };
        let mut rendered = self
            .session
            .assemble_for_provider(branch, query.as_deref())
            .await?;
        if guarded {
            rendered.assembled.ephemeral_post_turn_tail.clear();
        }
        let native = plan_native(
            dialect,
            &parsed.messages,
            &conv.seen,
            &rendered.assembled.history_l0,
        );
        let mut wire = self.build_wire(dialect, body, &rendered, &native, guarded)?;
        let (prefix, thinking_removed) = if guarded {
            let r = if dialect == Dialect::OpenAiResponses {
                reconcile_responses(conv.prefix.as_ref(), &mut wire)
            } else {
                reconcile(conv.prefix.as_ref(), &mut wire)
            };
            if r.newly_removed > 0 {
                info!(
                    removed = r.newly_removed,
                    key = %conv.key,
                    "removed thinking blocks whose prefix changed"
                );
            }
            if r.held_system {
                info!(key = %conv.key, "kept the previous system prompt until the next fold");
            }
            (Some(r.record), r.removed)
        } else {
            (None, 0)
        };
        Ok(Prepared {
            wire,
            meta: PreparedMeta {
                branch,
                turn_seq: rendered.turn_seq,
                prefix_hash_hex: hex::encode(rendered.assembled.prefix_hash),
                estimated_tokens: rendered.assembled.total_calibrated_tokens,
                thinking_removed,
            },
            prefix,
        })
    }

    /// Whether the thinking check applies to this request: an Anthropic Messages request to a
    /// model with preserved thinking, with thinking on, or a Responses request to a model whose
    /// reasoning is bound to the prompt, with reasoning on. Chat Completions has no reasoning
    /// items to check.
    fn thinking_guarded(&self, dialect: Dialect, body: &Value) -> bool {
        let model = body.get("model").and_then(Value::as_str).unwrap_or("");
        let (applies, on) = match dialect {
            Dialect::AnthropicMessages => (
                self.forwarder.preserved_thinking(model).unwrap_or(false)
                    || model_has_preserved_thinking(model),
                !matches!(
                    body.pointer("/thinking/type").and_then(Value::as_str),
                    Some("disabled" | "between_tools")
                ),
            ),
            Dialect::OpenAiResponses => (
                model_has_preserved_reasoning(model),
                body.pointer("/reasoning/effort").and_then(Value::as_str) != Some("none"),
            ),
            Dialect::OpenAiChat => return false,
        };
        match self.config.preserved_thinking {
            PreservedThinking::Off => false,
            PreservedThinking::On => on,
            PreservedThinking::Auto => applies && on,
        }
    }

    /// Remembers what an accepted request sent, for the thinking check of the next one.
    async fn remember_prefix(&self, conv: &Arc<Mutex<Conversation>>, prefix: Option<PrefixRecord>) {
        let mut c = conv.lock().await;
        if c.prefix != prefix {
            c.prefix = prefix;
            self.persist(&c).await;
        }
    }

    /// Builds the upstream request: the kernel's assembled prompt, plus every client field the
    /// proxy does not deliberately rewrite, plus the client's tools. `fresh` renders again
    /// instead of reusing the wire the session already rendered.
    fn build_wire(
        &self,
        dialect: Dialect,
        body: &Value,
        rendered: &RenderedTurn,
        native: &NativeHistory,
        fresh: bool,
    ) -> Result<Value, McpError> {
        let tools = tool_definitions(self.session.policy.surface_mode);
        let rendered_for = |profile: ProviderCacheProfile| -> Result<Value, McpError> {
            Ok(
                if rendered.wire.profile == profile && native.is_empty() && !fresh {
                    rendered.wire.payload.clone()
                } else {
                    render_for_profile_with(profile, &rendered.assembled, &tools, native)?.payload
                },
            )
        };
        let mut wire = match dialect {
            Dialect::AnthropicMessages => rendered_for(ProviderCacheProfile::Anthropic)?,
            Dialect::OpenAiChat => rendered_for(ProviderCacheProfile::OpenAi)?,
            Dialect::OpenAiResponses => {
                let openai_wire = rendered_for(ProviderCacheProfile::OpenAi)?;
                let instructions = rendered
                    .assembled
                    .system_l_pin
                    .iter()
                    .map(|b| b.text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                let input_items: Vec<Value> = openai_wire
                    .get("messages")
                    .and_then(Value::as_array)
                    .map(|msgs| {
                        // Only the leading system messages become `instructions`; a system item
                        // later in the conversation stays where the client put it.
                        msgs.iter()
                            .skip_while(|m| m.get("role").and_then(Value::as_str) == Some("system"))
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default();
                let mut wire = json!({
                    "model": openai_wire.get("model").cloned().unwrap_or(json!("gpt-4o")),
                    "input": input_items,
                    "prompt_cache_key": rendered.assembled.cache_key_material,
                });
                if !instructions.is_empty() {
                    wire["instructions"] = json!(instructions);
                }
                if !tools.is_empty() {
                    wire["tools"] = json!(tools);
                }
                wire
            }
        };
        // The proxy's own tools are defined in the Anthropic shape. The OpenAI APIs take
        // `{"type":"function",...}`, and reject a tool without a type.
        if dialect != Dialect::AnthropicMessages {
            if let Some(list) = wire.get_mut("tools").and_then(Value::as_array_mut) {
                for t in list.iter_mut() {
                    *t = openai_tool(dialect, t);
                }
            }
        }
        overlay_client_fields(dialect, body, &mut wire);
        Ok(wire)
    }

    /// Records a finished upstream answer: calibrates token estimates from the reported usage and
    /// ingests the assistant turn into the conversation.
    async fn finalize(
        &self,
        conv: &Arc<Mutex<Conversation>>,
        dialect: Dialect,
        meta: &PreparedMeta,
        assistant_text: Option<String>,
        usage: Option<&Value>,
    ) {
        if let Some(actual) = usage.and_then(|u| prompt_tokens_from_usage(dialect, u)) {
            if actual > 0 {
                if let Err(e) = self
                    .session
                    .observe_provider_usage(meta.estimated_tokens, actual)
                    .await
                {
                    warn!(error = %e, "could not record provider usage");
                }
            }
        }
        let Some(text) = assistant_text else {
            return;
        };
        let mut c = conv.lock().await;
        if c.branch != Some(meta.branch) {
            // The conversation was rebuilt while this answer was in flight; the answer belongs to
            // the old branch.
            return;
        }
        match self
            .ingest_text(
                meta.branch,
                TurnRole::Assistant,
                AuthorityTier::Assistant,
                BlobKind::TurnText,
                &text,
            )
            .await
        {
            Ok(turn) => {
                c.seen.push(SeenMessage {
                    fingerprint: ClientMessage::assistant(text).fingerprint,
                    provisional: true,
                    turns: vec![turn],
                });
                c.last_used_ns = self.session.now_ns();
                self.persist(&c).await;
            }
            Err(e) => warn!(error = %e, "could not ingest the assistant turn"),
        }
    }

    /// Handles one proxied API request.
    ///
    /// `headers` are the client's request headers. Errors are internal and are logged by the
    /// caller; they must not be shown to the client verbatim.
    pub async fn handle(
        &self,
        dialect: Dialect,
        headers: &[(String, String)],
        body: Value,
    ) -> Result<ProxyReply, McpError> {
        // Once per process: drop branches a crash left behind.
        self.state
            .startup_swept
            .get_or_init(|| async {
                self.sweep_orphan_branches().await;
            })
            .await;
        let path = dialect.path();
        let upstream_headers = request_headers_for_upstream(headers);
        let streaming = body.get("stream").and_then(Value::as_bool) == Some(true);

        let Some(parsed) = parse_request(dialect, &body) else {
            return self
                .passthrough(path, body, &upstream_headers, streaming)
                .await;
        };

        let key = conversation_key(headers, &body, &parsed);
        let conv = self.conversation(&key).await;
        let prepared = {
            let mut c = conv.lock().await;
            self.prepare(&mut c, dialect, &body, &parsed).await?
        };
        let Prepared { wire, meta, prefix } = prepared;
        let mut meta_headers = vec![
            (
                "x-compressllm-prefix-hash".to_owned(),
                meta.prefix_hash_hex.clone(),
            ),
            ("x-compressllm-turn".to_owned(), meta.turn_seq.to_string()),
        ];
        if meta.thinking_removed > 0 {
            // The client's history still holds these blocks. Say so, instead of leaving it to
            // find out from the next answer that its reasoning is gone.
            meta_headers.push((
                "x-compressllm-thinking-removed".to_owned(),
                meta.thinking_removed.to_string(),
            ));
        }

        if streaming {
            let up = self
                .forwarder
                .forward_stream(path, wire, &upstream_headers)
                .await?;
            let mut headers = up.headers;
            headers.extend(meta_headers);
            if !(200..300).contains(&up.status) {
                return Ok(ProxyReply::Stream {
                    status: up.status,
                    headers,
                    body: Box::pin(up.body.map(|r| r.map_err(stream_error))),
                });
            }
            self.remember_prefix(&conv, prefix).await;
            let body = self.tee_stream(up.body, dialect, conv, meta);
            return Ok(ProxyReply::Stream {
                status: up.status,
                headers,
                body,
            });
        }

        let mut up = self
            .forwarder
            .forward(path, wire, &upstream_headers)
            .await?;
        if (200..300).contains(&up.status) {
            self.remember_prefix(&conv, prefix).await;
            let text = response_assistant_text(dialect, &up.body);
            self.finalize(&conv, dialect, &meta, text, up.body.get("usage"))
                .await;
            if let Some(obj) = up.body.as_object_mut() {
                obj.insert(
                    "compressllm".to_owned(),
                    json!({
                        "turn_seq": meta.turn_seq,
                        "prefix_hash": meta.prefix_hash_hex,
                        "total_calibrated_tokens": meta.estimated_tokens,
                    }),
                );
            }
        }
        let mut headers = up.headers;
        headers.extend(meta_headers);
        Ok(ProxyReply::Json {
            status: up.status,
            headers,
            body: up.body,
        })
    }

    /// Forwards a request the proxy cannot follow, byte for byte as parsed.
    async fn passthrough(
        &self,
        path: &str,
        body: Value,
        headers: &[(String, String)],
        streaming: bool,
    ) -> Result<ProxyReply, McpError> {
        if streaming {
            let up = self.forwarder.forward_stream(path, body, headers).await?;
            return Ok(ProxyReply::Stream {
                status: up.status,
                headers: up.headers,
                body: Box::pin(up.body.map(|r| r.map_err(stream_error))),
            });
        }
        let up = self.forwarder.forward(path, body, headers).await?;
        Ok(ProxyReply::Json {
            status: up.status,
            headers: up.headers,
            body: up.body,
        })
    }

    /// Passes the upstream bytes to the client as they arrive while reading them for the
    /// assistant turn and usage; finishes the bookkeeping before the stream closes.
    fn tee_stream(
        &self,
        mut upstream: BoxStream<'static, Result<Bytes, McpError>>,
        dialect: Dialect,
        conv: Arc<Mutex<Conversation>>,
        meta: PreparedMeta,
    ) -> BoxStream<'static, Result<Bytes, io::Error>> {
        let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(32);
        let this = self.clone();
        tokio::spawn(async move {
            let mut acc = SseAccumulator::new(dialect);
            while let Some(item) = upstream.next().await {
                match item {
                    Ok(chunk) => {
                        acc.push(&chunk);
                        if tx.send(Ok(chunk)).await.is_err() {
                            // The client went away; dropping `upstream` cancels the request.
                            return;
                        }
                    }
                    Err(e) => {
                        warn!(error = %e, "upstream stream failed");
                        let _ = tx.send(Err(stream_error(e))).await;
                        return;
                    }
                }
            }
            let summary = acc.finish();
            this.finalize(
                &conv,
                dialect,
                &meta,
                summary.assistant_text,
                summary.usage.as_ref(),
            )
            .await;
        });
        Box::pin(stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }))
    }
}

fn stream_error(e: McpError) -> io::Error {
    warn!(error = %e, "upstream stream error");
    io::Error::other("upstream stream failed")
}

/// Copies every client field the proxy does not rewrite into `wire`, and merges the client's
/// tools after the kernel's own.
fn overlay_client_fields(dialect: Dialect, body: &Value, wire: &mut Value) {
    let (Some(src), Some(dst)) = (body.as_object(), wire.as_object_mut()) else {
        return;
    };
    let rewritten = dialect.rewritten_fields();
    for (k, v) in src {
        if !rewritten.contains(&k.as_str()) {
            dst.insert(k.clone(), v.clone());
        }
    }
    if let Some(client_tools) = src.get("tools").and_then(Value::as_array) {
        if !client_tools.is_empty() {
            let mut merged = dst
                .get("tools")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for tool in client_tools {
                let name = tool_def_name(tool);
                let already_present = name.is_some_and(|n| {
                    merged
                        .iter()
                        .any(|existing| tool_def_name(existing) == Some(n))
                });
                if !already_present {
                    merged.push(tool.clone());
                }
            }
            dst.insert("tools".to_owned(), Value::Array(merged));
        }
    }
}

/// A tool given as `{name, description, input_schema}` in the shape of an OpenAI dialect: nested
/// under `function` for Chat, flat for Responses. A tool that has a type already stays as it is.
fn openai_tool(dialect: Dialect, t: &Value) -> Value {
    if t.get("type").is_some() {
        return t.clone();
    }
    let def = json!({
        "name": t.get("name").cloned().unwrap_or(Value::Null),
        "description": t.get("description").cloned().unwrap_or(Value::Null),
        "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({ "type": "object" })),
    });
    if dialect == Dialect::OpenAiChat {
        json!({ "type": "function", "function": def })
    } else {
        let mut flat = def;
        flat["type"] = json!("function");
        flat
    }
}

fn tool_def_name(v: &Value) -> Option<&str> {
    v.get("name").and_then(Value::as_str).or_else(|| {
        v.get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
    })
}

/// Client request headers that are repeated on the upstream call.
fn request_headers_for_upstream(headers: &[(String, String)]) -> Vec<(String, String)> {
    headers
        .iter()
        .filter(|(k, _)| {
            matches!(
                k.to_ascii_lowercase().as_str(),
                "anthropic-version" | "anthropic-beta" | "openai-beta"
            )
        })
        .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
        .collect()
}

/// Upstream response headers that are passed to the client.
#[cfg(feature = "connectllm")]
fn response_header_is_forwarded(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    matches!(
        n.as_str(),
        "request-id" | "x-request-id" | "retry-after" | "retry-after-ms"
    ) || n.starts_with("anthropic-ratelimit-")
        || n.starts_with("x-ratelimit-")
        || n.starts_with("openai-")
}

#[cfg(feature = "connectllm")]
pub struct ConnectLlmProxyForwarder {
    client: connectllm::prelude::Client,
    anthropic_endpoint: String,
    openai_endpoint: String,
    responses_endpoint: String,
    smart_strategy: Option<connectllm::prelude::SmartStrategy>,
    translate: bool,
}

#[cfg(feature = "connectllm")]
impl ConnectLlmProxyForwarder {
    pub fn from_client(client: connectllm::prelude::Client) -> Self {
        use connectllm::core::WireProtocol;

        let endpoints = client.endpoints();
        let fallback_ep = endpoints.keys().next().cloned();
        let find_by = |pred: fn(WireProtocol) -> bool, default_id: &str| -> String {
            endpoints
                .iter()
                .find(|(_, entry)| pred(entry.protocol))
                .map(|(id, _)| id.clone())
                .or_else(|| fallback_ep.clone())
                .unwrap_or_else(|| default_id.to_owned())
        };

        let anthropic_endpoint = find_by(
            |p| matches!(p, WireProtocol::AnthropicMessages),
            "anthropic",
        );
        let openai_endpoint = find_by(
            |p| {
                matches!(
                    p,
                    WireProtocol::OpenAiChat
                        | WireProtocol::OllamaNative
                        | WireProtocol::LmStudioNative
                        | WireProtocol::LlamaCppNative
                        | WireProtocol::VllmNative
                )
            },
            "openai",
        );
        let responses_endpoint = find_by(
            |p| matches!(p, WireProtocol::OpenResponses),
            &openai_endpoint,
        );

        Self {
            client,
            anthropic_endpoint,
            openai_endpoint,
            responses_endpoint,
            smart_strategy: None,
            translate: false,
        }
    }

    /// Always sends requests through ConnectLLM's provider-neutral chat model instead of passing
    /// them on as sent. A request that depends on preserved thinking is kept faithful or refused
    /// there; see the `translate` module.
    pub fn with_translated_transport(mut self) -> Self {
        self.translate = true;
        self
    }

    pub fn with_anthropic_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.anthropic_endpoint = endpoint.into();
        self
    }

    pub fn with_openai_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.openai_endpoint = endpoint.into();
        self
    }

    pub fn with_responses_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.responses_endpoint = endpoint.into();
        self
    }

    pub fn with_smart_strategy(mut self, strategy: connectllm::prelude::SmartStrategy) -> Self {
        self.smart_strategy = Some(strategy);
        self
    }

    pub fn client(&self) -> &connectllm::prelude::Client {
        &self.client
    }

    pub fn from_env() -> Self {
        use connectllm::engine::interceptor::RetryInterceptor;
        use connectllm::prelude::{BearerAuthSigner, Client, Provider, TrustedHostPolicy};

        let mut builder = Client::builder().with_interceptor(Arc::new(RetryInterceptor::default()));

        if let Ok(key) = std::env::var("ANTHROPIC_API_KEY") {
            if !key.trim().is_empty() {
                let res = match std::env::var("ANTHROPIC_BASE_URL") {
                    Ok(url) if !url.trim().is_empty() => {
                        builder.with_provider("anthropic", Provider::ANTHROPIC.at(url), key)
                    }
                    _ => builder.with_provider("anthropic", Provider::ANTHROPIC, key),
                };
                if let Ok(b) = res {
                    builder = b;
                } else {
                    return Self::from_client(Client::builder().build());
                }
            }
        }

        if let Ok(key) = std::env::var("OPENAI_API_KEY") {
            if !key.trim().is_empty() {
                let custom_url = std::env::var("OPENAI_BASE_URL")
                    .ok()
                    .filter(|u| !u.trim().is_empty());
                // OpenAI itself takes `max_completion_tokens`; a custom base URL is an
                // OpenAI-compatible server, which reads `max_tokens`.
                let chat = match &custom_url {
                    Some(url) => builder.with_provider(
                        "openai",
                        Provider::openai_compatible(url.clone()),
                        key.clone(),
                    ),
                    None => {
                        let url = Provider::OPENAI.base_url().to_owned();
                        TrustedHostPolicy::for_base_url(&url).and_then(|policy| {
                            let signer = Arc::new(BearerAuthSigner::new(key.clone(), policy));
                            builder.with_openai_chat("openai", url, signer)
                        })
                    }
                };
                if let Ok(b) = chat {
                    builder = b;
                } else {
                    return Self::from_client(Client::builder().build());
                }
                let resp_res = match custom_url {
                    Some(url) => {
                        builder.with_provider("openai-responses", Provider::OPENAI.at(url), key)
                    }
                    None => builder.with_provider("openai-responses", Provider::OPENAI, key),
                };
                if let Ok(b) = resp_res {
                    builder = b;
                } else {
                    return Self::from_client(Client::builder().build());
                }
            }
        }

        if let Ok(key) = std::env::var("GEMINI_API_KEY") {
            if !key.trim().is_empty() {
                if let Ok(b) = builder.with_provider("gemini", Provider::GEMINI, key) {
                    builder = b;
                } else {
                    return Self::from_client(Client::builder().build());
                }
            }
        }

        if let Ok(url) = std::env::var("OLLAMA_URL") {
            if !url.trim().is_empty() {
                if let Ok(b) = builder.with_ollama("ollama", url) {
                    builder = b;
                } else {
                    return Self::from_client(Client::builder().build());
                }
            }
        }

        if let Ok(url) = std::env::var("LMSTUDIO_URL") {
            if !url.trim().is_empty() {
                if let Ok(b) = builder.with_lmstudio("lmstudio", url) {
                    builder = b;
                } else {
                    return Self::from_client(Client::builder().build());
                }
            }
        }

        Self::from_client(builder.build())
    }
}

#[cfg(feature = "connectllm")]
type ProviderRoute<'a> = (&'a str, Vec<(String, String)>);

#[cfg(feature = "connectllm")]
impl ConnectLlmProxyForwarder {
    /// The provider endpoint and request headers for `path`. Headers the client sent
    /// (`anthropic-version`, `anthropic-beta`, `openai-beta`) replace the defaults.
    fn route(
        &self,
        path: &str,
        client_headers: &[(String, String)],
    ) -> Result<ProviderRoute<'_>, McpError> {
        let (endpoint, mut headers): (&str, Vec<(String, String)>) = match path {
            "/v1/messages" => (
                &self.anthropic_endpoint,
                vec![
                    ("content-type".to_owned(), "application/json".to_owned()),
                    ("anthropic-version".to_owned(), "2023-06-01".to_owned()),
                ],
            ),
            "/v1/chat/completions" => (
                &self.openai_endpoint,
                vec![("content-type".to_owned(), "application/json".to_owned())],
            ),
            "/v1/responses" => (
                &self.responses_endpoint,
                vec![("content-type".to_owned(), "application/json".to_owned())],
            ),
            other => {
                return Err(McpError::Upstream(format!(
                    "unsupported proxy upstream endpoint: {other}"
                )));
            }
        };
        for (k, v) in client_headers {
            headers.retain(|(existing, _)| !existing.eq_ignore_ascii_case(k));
            headers.push((k.to_ascii_lowercase(), v.clone()));
        }
        Ok((endpoint, headers))
    }

    /// Whether `endpoint` can carry the request byte for byte (no translation through the
    /// provider-neutral chat model).
    fn raw_available(&self, endpoint: &str) -> bool {
        self.smart_strategy.is_none()
            && !self.translate
            && self
                .client
                .endpoints()
                .get(endpoint)
                .is_some_and(|e| e.raw.is_some())
    }
}

/// The answer to a request that the translated upstream path cannot carry without dropping part
/// of it. It is the proxy's own refusal, in the client's dialect, and says what was in the way.
#[cfg(feature = "connectllm")]
fn translated_refusal(dialect: Dialect, what: &str) -> ProxyUpstreamResponse {
    let message = format!(
        "compressllm: this upstream is reached through a translating transport, which cannot carry {what} without dropping it. \
         Use an upstream endpoint that takes the request as sent."
    );
    let body = match dialect {
        Dialect::AnthropicMessages => json!({
            "type": "error",
            "error": { "type": "invalid_request_error", "message": message },
        }),
        _ => json!({
            "error": { "message": message, "type": "invalid_request_error", "code": Value::Null },
        }),
    };
    ProxyUpstreamResponse::new(400, body)
}

/// The status a failed upstream call gets when the transport kept no HTTP status.
#[cfg(feature = "connectllm")]
fn llm_error_fallback_status(e: &connectllm::core::LlmError) -> (u16, &'static str) {
    use connectllm::core::LlmError;
    match e {
        LlmError::RateLimited { .. } | LlmError::QuotaExceeded { .. } => {
            (429, "the upstream provider rate limited the request")
        }
        LlmError::AuthExpired { .. } => (401, "the upstream provider rejected the credentials"),
        LlmError::ContextOverflow { .. } => (
            400,
            "the prompt does not fit the upstream model's context window",
        ),
        LlmError::ContentFiltered { .. } => (
            400,
            "the upstream provider's safety system refused the request",
        ),
        _ => (502, "the upstream request failed"),
    }
}

/// What the client should see for an upstream call that failed with `e` before any stream began.
///
/// The transport keeps the upstream status, the request id, the retry delay and a redacted
/// body snippet. The status is passed on as it came. The body is the provider's own JSON when
/// the snippet still parses (a short error body does), otherwise an error in the shape the
/// client's dialect expects. `retry-after` is always whole seconds.
#[cfg(feature = "connectllm")]
fn upstream_error_response(
    dialect: Option<Dialect>,
    e: &connectllm::core::LlmError,
) -> (u16, Vec<(String, String)>, Value) {
    use connectllm::core::LlmError;
    let (fallback_status, fallback_message) = llm_error_fallback_status(e);
    let provenance = e.provenance();
    let status = provenance
        .and_then(|p| p.http_status)
        .filter(|s| (400..600).contains(s))
        .unwrap_or(fallback_status);

    let mut headers = Vec::new();
    let retry = match e {
        LlmError::RateLimited {
            retry_after: Some(d),
            ..
        } => Some(*d),
        _ => provenance
            .and_then(|p| p.retry_after_ms)
            .map(std::time::Duration::from_millis),
    };
    if let Some(d) = retry {
        // Round up so a client never retries early.
        headers.push(("retry-after".to_owned(), d.as_secs_f64().ceil().to_string()));
    }
    if let Some(id) = provenance.and_then(|p| p.provider_request_id.as_deref()) {
        headers.push(("request-id".to_owned(), id.to_owned()));
    }

    let upstream_body = provenance
        .and_then(|p| p.redacted_body.as_deref())
        .and_then(|b| serde_json::from_str::<Value>(b).ok())
        .filter(Value::is_object);
    let body = upstream_body.unwrap_or_else(|| {
        let kind = provenance
            .and_then(|p| p.provider_code.clone())
            .unwrap_or_else(|| error_type_for_status(status).to_owned());
        match dialect {
            Some(Dialect::AnthropicMessages) => json!({
                "type": "error",
                "error": {"type": kind, "message": fallback_message},
            }),
            _ => json!({
                "error": {"message": fallback_message, "type": kind, "code": Value::Null},
            }),
        }
    });
    (status, headers, body)
}

/// The Anthropic error type name that goes with an HTTP status.
#[cfg(feature = "connectllm")]
fn error_type_for_status(status: u16) -> &'static str {
    match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        _ => "api_error",
    }
}

/// An error body for a non-JSON reply from the upstream: the text, cut short, in the
/// dialect's error shape.
#[cfg(feature = "connectllm")]
fn non_json_error_body(dialect: Option<Dialect>, status: u16, raw: &[u8]) -> Value {
    let text = String::from_utf8_lossy(raw);
    let text = text.trim();
    let message: String = if text.is_empty() {
        "the upstream sent an empty response".to_owned()
    } else {
        text.chars().take(512).collect()
    };
    let kind = error_type_for_status(status);
    match dialect {
        Some(Dialect::AnthropicMessages) => {
            json!({"type": "error", "error": {"type": kind, "message": message}})
        }
        _ => json!({"error": {"message": message, "type": kind, "code": Value::Null}}),
    }
}

#[cfg(feature = "connectllm")]
#[async_trait]
impl UpstreamForwarder for ConnectLlmProxyForwarder {
    fn preserved_thinking(&self, model: &str) -> Option<bool> {
        self.client
            .capabilities(&self.anthropic_endpoint, model)
            .map(|caps| caps.preserved_thinking)
    }

    async fn forward(
        &self,
        path: &str,
        wire_payload: Value,
        client_headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError> {
        use connectllm::core::RawHttpRequest;
        use connectllm::prelude::CallContext;

        let (endpoint, headers) = self.route(path, client_headers)?;

        let model_hint = wire_payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("default");

        if self.raw_available(endpoint) {
            let ctx = CallContext::pinned(endpoint, model_hint);
            let body_bytes = serde_json::to_vec(&wire_payload)?;
            let raw_req = RawHttpRequest {
                method: http::Method::POST,
                relative_path: path.to_owned(),
                headers,
                body: Some(bytes::Bytes::from(body_bytes)),
            };
            let raw_resp = self
                .client
                .send_raw(&ctx, endpoint, raw_req)
                .await
                .map_err(|e| McpError::Upstream(e.to_string()))?;
            let forwarded = raw_resp
                .headers
                .into_iter()
                .filter(|(k, _)| response_header_is_forwarded(k))
                .collect();
            return Ok(match serde_json::from_slice::<Value>(&raw_resp.body) {
                Ok(body) => ProxyUpstreamResponse {
                    status: raw_resp.status,
                    headers: forwarded,
                    body,
                },
                Err(_) => {
                    // A gateway or load balancer answered with something that is not JSON.
                    warn!(status = raw_resp.status, "upstream sent a non-JSON body");
                    let dialect = Dialect::from_path(path);
                    if (200..300).contains(&raw_resp.status) {
                        ProxyUpstreamResponse {
                            status: 502,
                            headers: forwarded,
                            body: non_json_error_body(
                                dialect,
                                502,
                                b"the upstream sent a response the proxy could not read",
                            ),
                        }
                    } else {
                        ProxyUpstreamResponse {
                            status: raw_resp.status,
                            headers: forwarded,
                            body: non_json_error_body(dialect, raw_resp.status, &raw_resp.body),
                        }
                    }
                }
            });
        }

        let ctx = match self.smart_strategy {
            Some(strategy) => CallContext::smart(strategy),
            None => CallContext::pinned(endpoint, model_hint),
        };
        let Some(dialect) = Dialect::from_path(path) else {
            return Err(McpError::Upstream(format!("no translation for {path}")));
        };
        let protocol = self.client.endpoints().get(endpoint).map(|e| e.protocol);
        let target = {
            use connectllm::core::WireProtocol as P;
            crate::translate::Target {
                replays_responses_items: protocol == Some(P::OpenResponses),
                takes_betas: matches!(
                    protocol,
                    Some(P::AnthropicMessages | P::BedrockConverse | P::BedrockInvoke)
                ),
                turns: crate::translate::TurnShape::of(protocol),
            }
        };
        let chat_req =
            match crate::translate::request(dialect, &wire_payload, client_headers, target) {
                Ok(r) => r,
                Err(what) => return Ok(translated_refusal(dialect, &what)),
            };
        Ok(match self.client.chat(&ctx, chat_req).await {
            Ok(resp) => {
                let rendered = crate::translate::response(dialect, &resp);
                let mut reply = ProxyUpstreamResponse::new(200, rendered.body);
                if !rendered.unrendered.is_empty() {
                    // The answer is paid for, so it goes out; the header says what it lost.
                    reply.headers.push((
                        "x-compressllm-unrendered".to_owned(),
                        rendered.unrendered.join(", "),
                    ));
                }
                reply
            }
            // Checked before anything was sent: the request asked for what the model lacks.
            Err(connectllm::core::LlmError::UnsupportedCapability {
                capability,
                endpoint,
                model,
            }) => translated_refusal(
                dialect,
                &format!(
                    "`{capability}`, which the model `{model}` at the `{endpoint}` endpoint does not support,"
                ),
            ),
            Err(e) => {
                let (status, headers, body) = upstream_error_response(Some(dialect), &e);
                ProxyUpstreamResponse {
                    status,
                    headers,
                    body,
                }
            }
        })
    }

    async fn forward_stream(
        &self,
        path: &str,
        mut wire_payload: Value,
        client_headers: &[(String, String)],
    ) -> Result<ProxyUpstreamStream, McpError> {
        use connectllm::core::RawHttpRequest;
        use connectllm::prelude::CallContext;

        let (endpoint, headers) = self.route(path, client_headers)?;
        if !self.raw_available(endpoint) {
            // No byte-faithful transport: make one call and replay it.
            if let Some(obj) = wire_payload.as_object_mut() {
                obj.remove("stream");
            }
            let resp = self.forward(path, wire_payload, client_headers).await?;
            let frames = if (200..300).contains(&resp.status) {
                Dialect::from_path(path)
                    .map(|d| synthesized_sse_frames(d, &resp.body))
                    .unwrap_or_default()
            } else {
                // An error is the provider's own body, not an answer to replay.
                vec![resp.body.to_string()]
            };
            return Ok(ProxyUpstreamStream {
                status: resp.status,
                headers: resp.headers,
                body: Box::pin(stream::iter(frames.into_iter().map(|f| Ok(Bytes::from(f))))),
            });
        }

        let model_hint = wire_payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_owned();
        let ctx = CallContext::pinned(endpoint, &model_hint);
        let raw_req = RawHttpRequest {
            method: http::Method::POST,
            relative_path: path.to_owned(),
            headers,
            body: Some(bytes::Bytes::from(serde_json::to_vec(&wire_payload)?)),
        };
        match self.client.send_raw_stream(&ctx, endpoint, raw_req).await {
            Ok(resp) => Ok(ProxyUpstreamStream {
                status: resp.status,
                // A non-2xx answer arrives here too, with its real status and one body chunk.
                // Its content type goes on, so a gateway's HTML error is not labelled JSON.
                headers: {
                    let ok = (200..300).contains(&resp.status);
                    resp.headers
                        .into_iter()
                        .filter(|(k, _)| {
                            response_header_is_forwarded(k)
                                || (!ok && k.eq_ignore_ascii_case("content-type"))
                        })
                        .collect()
                },
                body: Box::pin(
                    resp.stream
                        .map(|r| r.map_err(|e| McpError::Upstream(e.to_string()))),
                ),
            }),
            Err(e) => {
                // Only a failure before any HTTP answer (connect, timeout, auth signing) ends up
                // here. An upstream 4xx or 5xx is an `Ok` response above.
                warn!(error = %e, "streaming request failed before the upstream answered");
                let (status, headers, body) = upstream_error_response(Dialect::from_path(path), &e);
                let body = serde_json::to_vec(&body)?;
                Ok(ProxyUpstreamStream {
                    status,
                    headers,
                    body: Box::pin(stream::once(async move { Ok(Bytes::from(body)) })),
                })
            }
        }
    }
}

#[cfg(all(test, feature = "connectllm"))]
mod upstream_error_tests {
    use super::*;
    use connectllm::core::{ErrorProvenance, LlmError};
    use std::time::Duration;

    fn provenance(status: u16, body: Option<&str>) -> Box<ErrorProvenance> {
        let mut p = ErrorProvenance::default();
        p.http_status = Some(status);
        p.redacted_body = body.map(str::to_owned);
        p.provider_request_id = Some("req_123".to_owned());
        Box::new(p)
    }

    fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
        headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn a_context_overflow_keeps_its_status_and_the_providers_own_body() {
        let body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#;
        let e = LlmError::ContextOverflow {
            message: "too long".into(),
            limit: Some(200_000),
            requested: Some(210_000),
            provenance: provenance(400, Some(body)),
        };
        let (status, headers, out) = upstream_error_response(Some(Dialect::AnthropicMessages), &e);
        assert_eq!(status, 400);
        assert_eq!(
            out["error"]["message"],
            "prompt is too long: 210000 tokens > 200000 maximum"
        );
        assert_eq!(header(&headers, "request-id"), Some("req_123"));
    }

    #[test]
    fn a_rate_limit_carries_retry_after_in_whole_seconds_rounded_up() {
        let e = LlmError::RateLimited {
            message: "slow down".into(),
            retry_after: Some(Duration::from_millis(1_500)),
            provenance: provenance(429, None),
        };
        let (status, headers, out) = upstream_error_response(Some(Dialect::OpenAiChat), &e);
        assert_eq!(status, 429);
        assert_eq!(header(&headers, "retry-after"), Some("2"));
        assert_eq!(out["error"]["type"], "rate_limit_error");
    }

    #[test]
    fn a_server_error_uses_the_retry_delay_from_the_provenance_and_keeps_a_529() {
        let mut p = provenance(529, None);
        p.retry_after_ms = Some(7_000);
        let e = LlmError::Transient {
            message: "overloaded".into(),
            provenance: p,
        };
        let (status, headers, out) = upstream_error_response(Some(Dialect::AnthropicMessages), &e);
        assert_eq!(status, 529);
        assert_eq!(header(&headers, "retry-after"), Some("7"));
        assert_eq!(out["type"], "error");
        assert_eq!(out["error"]["type"], "overloaded_error");
    }

    #[test]
    fn without_a_status_the_error_class_decides_and_a_bad_snippet_is_not_forwarded() {
        let mut p = ErrorProvenance::default();
        p.redacted_body = Some("{\"error\": \"cut off".to_owned());
        let e = LlmError::ContextOverflow {
            message: "x".into(),
            limit: None,
            requested: None,
            provenance: Box::new(p),
        };
        let (status, headers, out) = upstream_error_response(Some(Dialect::OpenAiChat), &e);
        assert_eq!(status, 400);
        assert!(headers.is_empty());
        assert!(
            out["error"]["message"]
                .as_str()
                .unwrap()
                .contains("context window")
        );
    }

    #[test]
    fn a_non_json_error_body_is_wrapped_in_the_dialects_error_shape() {
        let out = non_json_error_body(
            Some(Dialect::AnthropicMessages),
            503,
            b"<html>Service Unavailable</html>",
        );
        assert_eq!(out["type"], "error");
        assert_eq!(out["error"]["message"], "<html>Service Unavailable</html>");
        let out = non_json_error_body(Some(Dialect::OpenAiChat), 502, b"");
        assert_eq!(
            out["error"]["message"],
            "the upstream sent an empty response"
        );
        let long = vec![b'x'; 5_000];
        let out = non_json_error_body(None, 500, &long);
        assert_eq!(out["error"]["message"].as_str().unwrap().len(), 512);
    }
}

#[cfg(all(test, feature = "connectllm"))]
mod forwarder_thinking_tests {
    use super::*;
    use connectllm::prelude::{Client, Provider};

    fn forwarder() -> ConnectLlmProxyForwarder {
        let client = Client::builder()
            .with_provider("anthropic", Provider::ANTHROPIC, "sk-test")
            .expect("provider")
            .build();
        ConnectLlmProxyForwarder::from_client(client)
    }

    #[test]
    fn the_clients_beta_header_and_version_replace_the_defaults_untouched() {
        let f = forwarder();
        let beta =
            "thinking-binding-controls-2026-08-01,mid-conversation-system-clear-at-2026-08-21";
        let sent = request_headers_for_upstream(&[
            ("Anthropic-Beta".to_owned(), beta.to_owned()),
            ("anthropic-version".to_owned(), "2026-10-21".to_owned()),
            ("x-api-key".to_owned(), "client-key".to_owned()),
        ]);
        let (endpoint, headers) = f.route("/v1/messages", &sent).unwrap();
        assert_eq!(endpoint, "anthropic");
        let get = |k: &str| {
            headers
                .iter()
                .filter(|(n, _)| n == k)
                .map(|(_, v)| v.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(get("anthropic-beta"), [beta]);
        assert_eq!(get("anthropic-version"), ["2026-10-21"]);
        assert!(
            get("x-api-key").is_empty(),
            "the client's credential stays here"
        );
    }

    #[test]
    fn the_model_catalog_decides_preserved_thinking() {
        let f = forwarder();
        assert_eq!(f.preserved_thinking("claude-opus-5-5"), Some(true));
        assert_eq!(f.preserved_thinking("claude-fable"), Some(true));
        assert_eq!(f.preserved_thinking("claude-sonnet-4-6"), Some(false));
    }
}
