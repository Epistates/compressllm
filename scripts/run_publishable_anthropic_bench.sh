#!/usr/bin/env bash
set -euo pipefail

# Reproducible, publishable Anthropic API benchmark runner for CompressLLM vNext.
# Uses your ANTHROPIC_API_KEY env var, persists VCR cassettes for resumable $0 replays,
# and auto-pairs Hybrid RRF embeddings (LM Studio local or OpenAI) when available.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      cat <<'EOF'
Usage: scripts/run_publishable_anthropic_bench.sh [--dry-run]

Environment Variables:
  ANTHROPIC_API_KEY   Required Anthropic API key (never logged or echoed)
  PROFILE             smoke | standard (default) | full
  SUITES              Comma-separated: deterministic,oracle,lmes,locomo (default: all)
  COMPACTOR_MODEL     Default: claude-haiku-4-5-20251001
  ANSWER_MODEL        Default: claude-sonnet-4-6
  JUDGE_MODEL         Default: claude-sonnet-4-6
  CONCURRENCY         Default: 3 (raise to 4-6 on higher Anthropic tiers)
  BUDGET_USD          Override per-profile dollar spend cap (5 / 45 / 250)
  ORACLE_SYSTEMS      Default: raw,sliding,rolling,anchored,rag,compressllm
  LMES_SYSTEMS        Default: raw,sliding,anchored,rag,compressllm
  LOCOMO_SYSTEMS      Default: raw,sliding,anchored,rag,compressllm
  EMBED_PROVIDER      auto (default) | lmstudio | ollama | openai-chat | none
  EMBED_MODEL         Override embedder model id (e.g. auto, text-embedding-3-small)
  EMBED_BASE_URL      Optional custom base URL for embed provider
  DATA_DIR            Shared datasets root (default: ./datasets)
  ORACLE_DATASET      Optional override path for longmemeval_oracle.json
  LMES_DATASET        Optional override path for longmemeval_s_cleaned.json
  LOCOMO_DATASET      Optional override path for locomo10.json
  OUT_DIR             Default: benchmarks/anthropic-<PROFILE>-<YYYYMMDD-HHMMSS>
  VCR_ROOT            Default: .bench-vcr/publishable-<PROFILE>

Examples:
  PROFILE=smoke ./scripts/run_publishable_anthropic_bench.sh --dry-run
  ANTHROPIC_API_KEY=sk-ant-... PROFILE=smoke ./scripts/run_publishable_anthropic_bench.sh
  ANTHROPIC_API_KEY=sk-ant-... PROFILE=standard ./scripts/run_publishable_anthropic_bench.sh
  ANTHROPIC_API_KEY=sk-ant-... PROFILE=full SUITES=oracle,lmes,locomo ./scripts/run_publishable_anthropic_bench.sh
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (try --help)" >&2
      exit 2
      ;;
  esac
done

PROFILE="${PROFILE:-standard}"
case "$PROFILE" in
  smoke)
    DEFAULT_MAX_CONVS_ORACLE=6
    DEFAULT_MAX_CONVS_LMES=7
    DEFAULT_MAX_CONVS_LOCOMO=1
    DEFAULT_MAX_QS_LOCOMO=25
    DEFAULT_BUDGET_USD=5
    ;;
  standard)
    DEFAULT_MAX_CONVS_ORACLE=30
    DEFAULT_MAX_CONVS_LMES=50
    DEFAULT_MAX_CONVS_LOCOMO=5
    DEFAULT_MAX_QS_LOCOMO=100
    DEFAULT_BUDGET_USD=45
    ;;
  full)
    DEFAULT_MAX_CONVS_ORACLE=500
    DEFAULT_MAX_CONVS_LMES=500
    DEFAULT_MAX_CONVS_LOCOMO=10
    DEFAULT_MAX_QS_LOCOMO=200
    DEFAULT_BUDGET_USD=250
    ;;
  *)
    echo "Unsupported PROFILE='$PROFILE' (expected smoke | standard | full)" >&2
    exit 2
    ;;
esac

if [[ "$DRY_RUN" -eq 0 && -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo "ERROR: ANTHROPIC_API_KEY is required (or pass --dry-run to preview)." >&2
  exit 1
fi

COMPACTOR_MODEL="${COMPACTOR_MODEL:-claude-haiku-4-5-20251001}"
ANSWER_MODEL="${ANSWER_MODEL:-claude-sonnet-4-6}"
JUDGE_MODEL="${JUDGE_MODEL:-claude-sonnet-4-6}"
CONCURRENCY="${CONCURRENCY:-3}"
SUITES="${SUITES:-deterministic,oracle,lmes,locomo}"

ORACLE_SYSTEMS="${ORACLE_SYSTEMS:-raw,sliding,rolling,anchored,rag,compressllm}"
LMES_SYSTEMS="${LMES_SYSTEMS:-raw,sliding,anchored,rag,compressllm}"
LOCOMO_SYSTEMS="${LOCOMO_SYSTEMS:-raw,sliding,anchored,rag,compressllm}"

MAX_CONVS_ORACLE="${MAX_CONVS_ORACLE:-$DEFAULT_MAX_CONVS_ORACLE}"
MAX_CONVS_LMES="${MAX_CONVS_LMES:-$DEFAULT_MAX_CONVS_LMES}"
MAX_CONVS_LOCOMO="${MAX_CONVS_LOCOMO:-$DEFAULT_MAX_CONVS_LOCOMO}"
MAX_QS_LOCOMO="${MAX_QS_LOCOMO:-$DEFAULT_MAX_QS_LOCOMO}"
BUDGET_USD="${BUDGET_USD:-$DEFAULT_BUDGET_USD}"

STAMP="$(date +%Y%m%d-%H%M%S)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/datasets}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/benchmarks/anthropic-${PROFILE}-${STAMP}}"
VCR_ROOT="${VCR_ROOT:-$ROOT_DIR/.bench-vcr/publishable-${PROFILE}}"

resolve_dataset() {
  local override="${1:-}"
  local subdir="$2"
  local filename="$3"
  local cand
  for cand in \
    "$override" \
    "$DATA_DIR/$subdir/$filename" \
    "$DATA_DIR/$filename" \
    "$ROOT_DIR/datasets/$filename"
  do
    if [[ -n "$cand" && -f "$cand" ]]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

ORACLE_DS="$(resolve_dataset "${ORACLE_DATASET:-}" "longmemeval" "longmemeval_oracle.json" || true)"
LMES_DS="$(resolve_dataset "${LMES_DATASET:-}" "longmemeval" "longmemeval_s_cleaned.json" || true)"
LOCOMO_DS="$(resolve_dataset "${LOCOMO_DATASET:-}" "locomo" "locomo10.json" || true)"

# Auto-detect embedding sidecar for Hybrid BM25+Vector RRF (Anthropic has no embeddings API).
EMBED_PROVIDER="${EMBED_PROVIDER:-auto}"
EMBED_MODEL="${EMBED_MODEL:-}"
EMBED_BASE_URL="${EMBED_BASE_URL:-}"
EMBED_ARGS=()

if [[ "$EMBED_PROVIDER" == "auto" ]]; then
  if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 2 http://127.0.0.1:1234/api/v1/models >/dev/null 2>&1; then
    EMBED_PROVIDER="lmstudio"
    EMBED_MODEL="${EMBED_MODEL:-auto}"
  elif [[ -n "${OPENAI_API_KEY:-}" ]]; then
    EMBED_PROVIDER="openai-chat"
    EMBED_MODEL="${EMBED_MODEL:-text-embedding-3-small}"
  else
    EMBED_PROVIDER="none"
  fi
fi

if [[ "$EMBED_PROVIDER" != "none" && -n "$EMBED_PROVIDER" ]]; then
  EMBED_MODEL="${EMBED_MODEL:-auto}"
  EMBED_ARGS=(--embed-provider "$EMBED_PROVIDER" --embed-model "$EMBED_MODEL")
  if [[ -n "$EMBED_BASE_URL" ]]; then
    EMBED_ARGS+=(--embed-base-url "$EMBED_BASE_URL")
  fi
fi

GIT_SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="$(git status --short 2>/dev/null || true)"
RUSTC_VER="$(rustc --version 2>/dev/null || echo unknown)"
BIN="$ROOT_DIR/target/release/compressllm-bench"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

has_suite() {
  [[ ",$SUITES," == *",$1,"* ]]
}

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$OUT_DIR" "$VCR_ROOT"
  cat > "$OUT_DIR/run-manifest.txt" <<EOF
timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
profile=$PROFILE
suites=$SUITES
git_sha=$GIT_SHA
rustc_version=$RUSTC_VER
compactor_model=$COMPACTOR_MODEL
answer_model=$ANSWER_MODEL
judge_model=$JUDGE_MODEL
embed_provider=$EMBED_PROVIDER
embed_model=${EMBED_MODEL:-none}
concurrency=$CONCURRENCY
budget_usd_per_suite=$BUDGET_USD
oracle_max_convs=$MAX_CONVS_ORACLE
lmes_max_convs=$MAX_CONVS_LMES
locomo_max_convs=$MAX_CONVS_LOCOMO
locomo_max_qs_per_conv=$MAX_QS_LOCOMO
vcr_root=$VCR_ROOT
data_dir=$DATA_DIR
oracle_dataset=${ORACLE_DS:-<missing>}
lmes_dataset=${LMES_DS:-<missing>}
locomo_dataset=${LOCOMO_DS:-<missing>}
dirty_files_start:
${GIT_DIRTY:-<clean>}
EOF
else
  echo "=== Dry-Run Configuration ==="
  echo "profile=$PROFILE | suites=$SUITES | git_sha=$GIT_SHA"
  echo "compactor=$COMPACTOR_MODEL | answer=$ANSWER_MODEL | judge=$JUDGE_MODEL"
  echo "embed_provider=$EMBED_PROVIDER | embed_model=${EMBED_MODEL:-none} | concurrency=$CONCURRENCY | budget_usd=$BUDGET_USD"
  echo "data_dir=$DATA_DIR"
  echo "  oracle_dataset=${ORACLE_DS:-<missing>}"
  echo "  lmes_dataset=${LMES_DS:-<missing>}"
  echo "  locomo_dataset=${LOCOMO_DS:-<missing>}"
  echo "out_dir=$OUT_DIR | vcr_root=$VCR_ROOT"
  echo ""
fi

echo "==> Building release binary (compressllm-bench with BPE + connectllm)..."
run_cmd cargo build --release -p compressllm-bench --features bpe

if has_suite "deterministic"; then
  echo "==> Running Suite 0: Deterministic 4-Axis & 8-Dimension Ablations..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    run_cmd "$BIN" --suite all --seed 42 --format markdown
    run_cmd "$BIN" --suite all --seed 42 --format json
  else
    "$BIN" --suite all --seed 42 --format markdown > "$OUT_DIR/00-deterministic-ablations.md"
    "$BIN" --suite all --seed 42 --format json > "$OUT_DIR/00-deterministic-ablations.json"
  fi
fi

if has_suite "oracle"; then
  if [[ -n "$ORACLE_DS" && -f "$ORACLE_DS" ]]; then
    echo "==> Running Suite 1: LongMemEval-Oracle (N=$MAX_CONVS_ORACLE, window=2400)..."
    CMD=(
      "$BIN"
      --suite live-longmemeval
      --provider anthropic
      --dataset "$ORACLE_DS"
      --compactor-model "$COMPACTOR_MODEL"
      --answer-model "$ANSWER_MODEL"
      --judge-model "$JUDGE_MODEL"
      --systems "$ORACLE_SYSTEMS"
      --max-conversations "$MAX_CONVS_ORACLE"
      --max-questions 1
      --window-tokens 2400
      --concurrency "$CONCURRENCY"
      --budget-usd "$BUDGET_USD"
      --vcr-dir "$VCR_ROOT/oracle"
      --trace-out "$OUT_DIR/01-longmemeval-oracle.jsonl"
    )
    if [[ ${#EMBED_ARGS[@]} -gt 0 ]]; then
      CMD+=("${EMBED_ARGS[@]}")
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
      run_cmd "${CMD[@]}"
    else
      "${CMD[@]}" | tee "$OUT_DIR/01-longmemeval-oracle.md"
    fi
  else
    echo "WARN: Skipping LongMemEval-Oracle; missing longmemeval_oracle.json in $DATA_DIR/longmemeval or $ROOT_DIR/datasets" >&2
  fi
fi

if has_suite "lmes"; then
  if [[ -n "$LMES_DS" && -f "$LMES_DS" ]]; then
    echo "==> Running Suite 2: LongMemEval-S 115k Haystack (N=$MAX_CONVS_LMES, window=8192)..."
    CMD=(
      "$BIN"
      --suite live-longmemeval
      --provider anthropic
      --dataset "$LMES_DS"
      --compactor-model "$COMPACTOR_MODEL"
      --answer-model "$ANSWER_MODEL"
      --judge-model "$JUDGE_MODEL"
      --systems "$LMES_SYSTEMS"
      --max-conversations "$MAX_CONVS_LMES"
      --max-questions 1
      --window-tokens 8192
      --concurrency "$CONCURRENCY"
      --budget-usd "$BUDGET_USD"
      --vcr-dir "$VCR_ROOT/lmes"
      --trace-out "$OUT_DIR/02-longmemeval-s.jsonl"
    )
    if [[ ${#EMBED_ARGS[@]} -gt 0 ]]; then
      CMD+=("${EMBED_ARGS[@]}")
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
      run_cmd "${CMD[@]}"
    else
      "${CMD[@]}" | tee "$OUT_DIR/02-longmemeval-s.md"
    fi
  else
    echo "WARN: Skipping LongMemEval-S; missing longmemeval_s_cleaned.json in $DATA_DIR/longmemeval or $ROOT_DIR/datasets" >&2
  fi
fi

if has_suite "locomo"; then
  if [[ -n "$LOCOMO_DS" && -f "$LOCOMO_DS" ]]; then
    echo "==> Running Suite 3: LoCoMo-10 Multi-Query KV-Cache Suite (convs=$MAX_CONVS_LOCOMO, qs/conv=$MAX_QS_LOCOMO, window=4096)..."
    CMD=(
      "$BIN"
      --suite live-locomo
      --provider anthropic
      --dataset "$LOCOMO_DS"
      --compactor-model "$COMPACTOR_MODEL"
      --answer-model "$ANSWER_MODEL"
      --judge-model "$JUDGE_MODEL"
      --systems "$LOCOMO_SYSTEMS"
      --max-conversations "$MAX_CONVS_LOCOMO"
      --max-questions "$MAX_QS_LOCOMO"
      --window-tokens 4096
      --concurrency "$CONCURRENCY"
      --budget-usd "$BUDGET_USD"
      --vcr-dir "$VCR_ROOT/locomo"
      --trace-out "$OUT_DIR/03-locomo10.jsonl"
    )
    if [[ ${#EMBED_ARGS[@]} -gt 0 ]]; then
      CMD+=("${EMBED_ARGS[@]}")
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
      run_cmd "${CMD[@]}"
    else
      "${CMD[@]}" | tee "$OUT_DIR/03-locomo10.md"
    fi
  else
    echo "INFO: locomo10.json not found in $DATA_DIR/locomo or $ROOT_DIR/datasets; skipping live-locomo."
    echo "      Fetch it into $DATA_DIR/locomo to measure multi-question KV-cache hit rate:"
    echo "      mkdir -p \"$DATA_DIR/locomo\" && curl -fL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o \"$DATA_DIR/locomo/locomo10.json\""
  fi
fi

echo "==> Done. Artifacts written under: $OUT_DIR"
