/** Thin TypeScript wrapper over the compressllm-ffi JSON SessionBridge. */

export interface HandoffTurn {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

export interface HandoffResult {
  text: string;
  estimated_tokens: number;
  status?: "skipped" | "invalid" | "guided" | "unavailable";
  valid_updates?: number;
  rejected_updates?: number;
}

interface HandoffRequest {
  id: string;
  system: string;
  prompt: string;
  max_tokens: number;
}

export interface NoteOffer {
  source: string;
  revision: number;
  passages: Record<string, string>;
  related: string[];
}

export interface InlineNote {
  key: string;
  passages: number[];
  cue?: string;
  requires?: string[];
}

export type NoteEdit =
  | ({ op: "set" } & InlineNote)
  | { op: "amend"; key: string; evidence: string; previous: string }
  | { op: "retire"; key: string };

export interface NoteRef {
  key: string;
  cue: string;
  source: string;
  evidence: string;
  stale: boolean;
  flagged: boolean;
  amendment: string | null;
}

export interface AmendmentRequest {
  key: string;
  evidence: string;
  latest: string;
}

export type AmendmentView =
  | { status: "review"; text: string; estimated_tokens: number }
  | { status: "recheck" };

export interface RecoveryTicket {
  branch: number;
  root: number[];
  source: string;
  existing: string | null;
}

export interface RecoveryOffer {
  text: string;
  estimated_tokens: number;
  tickets: RecoveryTicket[];
  matched: number;
}

export interface CorrectionTicket {
  source: string;
  revision: number;
  targets: { key: string; evidence: string }[];
}

export interface CorrectionOffer {
  ticket: CorrectionTicket;
  latest: string;
  earlier: string[];
  initial: number;
  eligible: number;
}

/** Keep the revision with the tool invocation until its result is consumed. */
export interface WorkspaceRevision {
  readonly branch: number;
  readonly workspace: number;
}

export interface Verification {
  key: string;
  revision: WorkspaceRevision;
  passed: boolean;
  depends_on?: string[];
}

export type WorkKind =
  | "goal" | "decision" | "observation" | "hypothesis" | "rejected_attempt" | "resolved" | "scope_result"
  | { obligation: { after: string | null } };

export interface DecisionRequest {
  rule: { key: string; query?: never } | { query: string; key?: never };
  observation?: {
    revision: WorkspaceRevision;
    source: string;
    tool: string;
    fields: Record<string, "integer" | "boolean">;
  };
}

export type DecisionView =
  | { status: "ready"; text: string; estimated_tokens: number; evidence: string; partial: boolean }
  | { status: "recheck" };

export interface FieldCondition {
  field: string;
  test: { is: boolean } | { eq: number } | { lt: number } | { le: number } | { gt: number } | { ge: number };
}

export interface ConditionRequest {
  key: string;
  evidence: string;
  action: string;
  fields: Record<string, "integer" | "boolean">;
}

export type ConditionDraft =
  | { status: "candidate"; evidence: string; conditions: FieldCondition[]; quotes: string[]; corroborated: boolean }
  | { status: "review" | "disagreement" | "recheck" };

export interface DecisionGuard {
  evidence: string;
  tool: string;
  conditions: FieldCondition[];
}

export type DecisionVerdict =
  | { status: "satisfied" }
  | { status: "unmet"; index: number }
  | { status: "recheck" };

/** Ordered source handles for two versions of one assistant draft. */
export type DraftLink = { earlier: string; later: string };

export type BridgeCommand =
  | { op: "workspace_revision" | "work_items"; branch_id?: number }
  | { op: "record_work"; source: string; key: string; kind: WorkKind; depends_on?: string[]; branch_id?: number }
  | { op: "amendment_evidence"; request: AmendmentRequest; max_tokens: number; branch_id?: number }
  | { op: "extract_conditions"; request: ConditionRequest; proposal?: FieldCondition[]; branch_id?: number }
  | { op: "decision_evidence"; request: DecisionRequest; max_tokens: number; branch_id?: number }
  | { op: "review_decision"; request: DecisionRequest; evidence: string; max_tokens: number; branch_id?: number }
  | { op: "verify_decision"; request: DecisionRequest; guard: DecisionGuard; branch_id?: number }
  | { op: "recovery_offer"; query: string; max_tokens: number; branch_id?: number }
  | { op: "recover_note"; repair: { ticket: RecoveryTicket; key: string } }
  | { op: "compile"; query: string; max_tokens: number; draft_link?: DraftLink; branch_id?: number }
  | { op: "search_history"; query: string; max_tokens: number; branch_id?: number }
  | { op: "note_offer" | "note_index"; branch_id?: number }
  | { op: "correction_offer"; branch_id?: number }
  | { op: "flag_corrections"; ticket: CorrectionTicket; flagged: number[]; branch_id?: number }
  | { op: "curate_inline"; source: string; revision: number; links: InlineNote[]; branch_id?: number }
  | { op: "curate"; source: string; revision: number; edits: NoteEdit[]; branch_id?: number }
  | {
      op: "handoff";
      turns: HandoffTurn[];
      max_tokens: number;
      previous?: string;
      planner?: { input_cap: number; reply?: { id: string; text: string } };
    }
  | {
      op: "ingest_turn";
      branch_id?: number;
      role: "system" | "user" | "assistant" | "tool";
      content: string;
      tool_name?: string;
      verification?: Verification;
      authority?: "untrusted" | "tool" | "assistant" | "user" | "system";
      sensitivity?: "public" | "internal" | "confidential" | "restricted";
      entities?: string[];
      timestamp_ns?: number;
    }
  | {
      op: "pin_constraint";
      branch_id?: number;
      text: string;
      authority?: "user" | "system";
      sensitivity?: "public" | "internal" | "confidential" | "restricted";
      supersede_id?: number;
      timestamp_ns?: number;
    }
  | { op: "observe_entity"; branch_id?: number; entity: string }
  | { op: "attach_ephemeral_tail"; branch_id?: number; text: string }
  | {
      op: "recall";
      branch_id?: number;
      target: string;
      query?: string;
      page?: number;
    }
  | {
      op: "assemble";
      branch_id?: number;
      profile?: "Anthropic" | "OpenAi" | "Gemini" | "VllmRadix";
    }
  | { op: "stats"; branch_id?: number };

export interface BridgeResponse<T = Record<string, unknown>> {
  ok: boolean;
  data?: T;
  pending_effects?: Array<{
    kind: string;
    job_id: number;
    branch_id: number;
    budget_tokens: number;
    prior?: Array<{
      handle: string;
      authority: string;
      text: string | null;
    }>;
  }>;
  error?: string;
}

export type JsonExecFn = (commandJson: string) => string;

function hasUnsafeComparison(conditions?: FieldCondition[]): boolean {
  return conditions?.some(({ test }) =>
    Object.values(test).some(value => typeof value === "number" && !Number.isSafeInteger(value))
  ) ?? false;
}

function safeRevision(revision: WorkspaceRevision): boolean {
  return Number.isSafeInteger(revision.branch) && revision.branch >= 0 &&
    Number.isSafeInteger(revision.workspace) && revision.workspace >= 0;
}

export class CompressLlmBridge {
  constructor(private readonly execJson: JsonExecFn) {}

  execute<T = Record<string, unknown>>(cmd: BridgeCommand): BridgeResponse<T> {
    const revision = cmd.op === "verify_decision" || cmd.op === "review_decision" || cmd.op === "decision_evidence"
      ? cmd.request.observation?.revision
      : cmd.op === "ingest_turn" ? cmd.verification?.revision : undefined;
    if ((revision && !safeRevision(revision)) ||
        ("branch_id" in cmd && cmd.branch_id !== undefined && !Number.isSafeInteger(cmd.branch_id))) {
      return { ok: false, error: "Branch and workspace revisions require safe integers" };
    }
    const conditions = cmd.op === "verify_decision" ? cmd.guard.conditions
      : cmd.op === "extract_conditions" ? cmd.proposal : undefined;
    if (hasUnsafeComparison(conditions)) {
      return { ok: false, error: "Decision comparisons require safe integers" };
    }
    const response = JSON.parse(this.execJson(JSON.stringify(cmd)));
    if (cmd.op === "workspace_revision" && response.ok && !safeRevision(response.data)) {
      return { ok: false, error: "Workspace revision exceeds safe integer precision" };
    }
    if (cmd.op === "extract_conditions" && response.data?.status === "candidate" &&
        hasUnsafeComparison(response.data.conditions)) {
      return { ok: false, error: "Extracted comparison exceeds safe integer precision" };
    }
    return response as BridgeResponse<T>;
  }

  handoff(
    turns: HandoffTurn[],
    maxTokens: number,
    previous = ""
  ): BridgeResponse<HandoffResult> {
    return this.execute({ op: "handoff", turns, max_tokens: maxTokens, previous });
  }

  /** The host authorizes egress. Return null from complete for local fallback. */
  async hybridHandoff(
    turns: HandoffTurn[],
    maxTokens: number,
    complete: (system: string, prompt: string, maxTokens: number) => Promise<string | null>,
    inputCap: number,
    previous = ""
  ): Promise<BridgeResponse<HandoffResult>> {
    const cmd = {
      op: "handoff" as const,
      turns: turns.map(turn => ({ ...turn })),
      max_tokens: maxTokens,
      previous,
      planner: { input_cap: inputCap },
    };
    const first = this.execute<HandoffResult | { request: HandoffRequest }>(cmd);
    if (!first.ok || !first.data) return { ok: false, error: first.error ?? "Missing response" };
    if (!("request" in first.data)) return { ...first, data: first.data };
    const { id, system, prompt, max_tokens } = first.data.request;
    const text = await complete(system, prompt, max_tokens);
    if (text === null) return this.handoff(cmd.turns, maxTokens, previous);
    return this.execute({ ...cmd, planner: { ...cmd.planner, reply: { id, text } } });
  }

  recoveryOffer(query: string, maxTokens: number): BridgeResponse<RecoveryOffer> {
    return this.execute({ op: "recovery_offer", query, max_tokens: maxTokens });
  }

  recoverNote(ticket: RecoveryTicket, key: string): BridgeResponse {
    return this.execute({ op: "recover_note", repair: { ticket, key } });
  }

  compile(query: string, maxTokens: number, draftLink?: DraftLink): BridgeResponse<{ assembled: Record<string, unknown> }> {
    return this.execute({ op: "compile", query, max_tokens: maxTokens, draft_link: draftLink });
  }

  searchHistory(query: string, maxTokens: number): BridgeResponse<{ text: string; estimated_tokens: number }> {
    return this.execute({ op: "search_history", query, max_tokens: maxTokens });
  }

  workspaceRevision(branch_id?: number): BridgeResponse<WorkspaceRevision> {
    return this.execute({ op: "workspace_revision", branch_id });
  }

  decisionEvidence(request: DecisionRequest, maxTokens: number): BridgeResponse<DecisionView> {
    return this.execute({ op: "decision_evidence", request, max_tokens: maxTokens });
  }

  reviewDecision(request: DecisionRequest, evidence: string, maxTokens: number): BridgeResponse<DecisionView> {
    return this.execute({ op: "review_decision", request, evidence, max_tokens: maxTokens });
  }

  verifyDecision(request: DecisionRequest, guard: DecisionGuard): BridgeResponse<DecisionVerdict> {
    return this.execute({ op: "verify_decision", request, guard });
  }

  extractConditions(request: ConditionRequest, proposal?: FieldCondition[]): BridgeResponse<ConditionDraft> {
    return this.execute({ op: "extract_conditions", request, proposal });
  }

  noteOffer(): BridgeResponse<NoteOffer> {
    return this.execute({ op: "note_offer" });
  }

  correctionOffer(): BridgeResponse<CorrectionOffer> {
    return this.execute({ op: "correction_offer" });
  }

  amendmentEvidence(request: AmendmentRequest, maxTokens: number): BridgeResponse<AmendmentView> {
    return this.execute({ op: "amendment_evidence", request, max_tokens: maxTokens });
  }

  flagCorrections(ticket: CorrectionTicket, flagged: number[]): BridgeResponse<{ held: number }> {
    return this.execute({ op: "flag_corrections", ticket, flagged });
  }

  curateInline({ source, revision }: NoteOffer, links: InlineNote[]): BridgeResponse {
    return this.execute({ op: "curate_inline", source, revision, links });
  }

  curate({ source, revision }: NoteOffer, edits: NoteEdit[]): BridgeResponse {
    return this.execute({ op: "curate", source, revision, edits });
  }

  noteIndex(): BridgeResponse<{ notes: NoteRef[] }> {
    return this.execute({ op: "note_index" });
  }

  ingestTurn(
    role: "system" | "user" | "assistant" | "tool",
    content: string,
    opts?: {
      tool_name?: string;
      verification?: Verification;
      authority?: "untrusted" | "tool" | "assistant" | "user" | "system";
      sensitivity?: "public" | "internal" | "confidential" | "restricted";
      entities?: string[];
    }
  ): BridgeResponse {
    return this.execute({ op: "ingest_turn", role, content, ...opts });
  }

  pinConstraint(text: string, authority: "user" | "system" = "system"): BridgeResponse {
    return this.execute({ op: "pin_constraint", text, authority });
  }

  assemble(profile?: "Anthropic" | "OpenAi" | "Gemini" | "VllmRadix"): BridgeResponse {
    return this.execute({ op: "assemble", profile });
  }

  recall(target: string, query?: string, page = 1): BridgeResponse {
    return this.execute({ op: "recall", target, query, page });
  }

  stats(): BridgeResponse {
    return this.execute({ op: "stats" });
  }
}
