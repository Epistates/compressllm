/** Thin TypeScript wrapper over the compressllm-ffi JSON SessionBridge. */

export type BridgeCommand =
  | {
      op: "ingest_turn";
      branch_id?: number;
      role: "system" | "user" | "assistant" | "tool";
      content: string;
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
  }>;
  error?: string;
}

export type JsonExecFn = (commandJson: string) => string;

export class CompressLlmBridge {
  constructor(private readonly execJson: JsonExecFn) {}

  execute<T = Record<string, unknown>>(cmd: BridgeCommand): BridgeResponse<T> {
    return JSON.parse(this.execJson(JSON.stringify(cmd))) as BridgeResponse<T>;
  }

  ingestTurn(
    role: "system" | "user" | "assistant" | "tool",
    content: string,
    opts?: {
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
