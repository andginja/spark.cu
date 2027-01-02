#!/usr/bin/env bash
# spark.cu — Bare-Metal C++17 / CUDA 13 Launcher for Mistral 5 Nano (95B-A7B) on 1x DGX Spark
#
# Usage:
#   ./scripts/launch.sh [profile] [port]          # reads .env / .env.example for all settings
#   MODEL_DIR=/other/model ./scripts/launch.sh    # shell env overrides .env
#
# Configuration:
#   cp .env.example .env                         # optional: local config (gitignored)
#   SPARK_ENV_FILE=/path/to/custom.env ./scripts/launch.sh
#   SPARK_PROFILE / SPARK_PORT / SPARK_EXTRA_FLAGS control profile, port, extra flags.
#   Precedence: shell env > SPARK_ENV_FILE > .env.local > .env > .env.example > built-ins.
#
# Flagship v12 Profiles (1x NVIDIA DGX Spark GB10 sm_121a):
#   v12-crown    (ZERO-EXTRA-FILE #1 FRONTIER): #1 Protocol 6 (SI2.3 99.6 / SI2.4 99.4) — Pure Stock Weights, 14.11s C4, 363-391 C8, 97.5-98.0% GSM8K-200, 85.35% GPQA-Diamond (0 extra quant files)
#   v12-turbo    (FITQ + OPT QTIP W1 STACK)   : Opt-in max speed / -5 GiB VRAM — 155.9-161.1 GM, 13.18s C4, 104.4 temp=1.0 GM, 12/12 Quality, 97.0% GSM8K, 81.31% GPQA-Diamond (requires FITQ_EORA_FILE; optional QTIP_W1_FILE)
#   v12-lossless (CERTIFIED EXACT k=10)       : SparkIndex 95.8 — Pure Native 4-bit MXFP4 Exact k=10 + 0-ULP Certified Bijective AffQ4 LM Head + 12/12 Quality + 98/100 GSM8K (0 extra quant files)
#
# Flagship v11 Profiles (preserved for A/B comparison):
#   v11-crown / v11-lossless / v11-turbo
#
# Flagship v10.7 Profiles (1x NVIDIA DGX Spark GB10 sm_121a):
#   v10-crown    (RECOMMENDED DEFAULT)      : #1 SparkModelBench Protocol 5 (SparkIndex 97.7) — Native MXFP4 + Bit-Plane W1 + Adaptive Routing + Hybrid DFlash2/EAGLE-3 + u8-Rank DSA + FP8 Vision (0 extra quant files)
#   v10-lossless (STRICT EXACT k=10)        : Pure Native 4-bit MXFP4 Exact k=10 + Bit-Plane W1 (c=0.45) + Hybrid DFlash2/EAGLE-3 + u8-Rank DSA + FP8 Vision (0.0089 KL, 0 extra quant files)
#   v10-turbo    (OPTIONAL QTIP-2b+EoRA)    : 3INST QTIP-2b + SVD-EoRA r=16 (22L W1, 6L MXFP4-protected) + 100% Native MXFP4 W2 (requires QTIP_W1_FILE, 10.31 GiB)
#   v10-exact                               : Bit-exact Bit-Plane W1 (c=1.0) + exact k=10 native 4-bit MXFP4
#
# Legacy Profiles:
#   v9-lossless / v9-lossless-turbo / v9-exact / v7-lossless / v7-turbo / v6-crown / v6-lossless / v6-turbo
#
# Optional env vars / .env keys (all runtime flags — no rebuild required to raise context >64K):
#   SPARK_HOST=0.0.0.0 SPARK_METRICS_NAMESPACE=spark_cu SPARK_MAX_SEQ=1048576 SPARK_KV_TOKENS=2097152 SPARK_MAX_BATCH=8 SPARK_BATCH_MTP=8
#   SPARK_API_KEY=<secret>  # Optional Bearer/x-api-key auth (inherited via env/.env — never passed on cmdline!)
#   DFLASH_DIR=./models/NemoChonk-Nano-95B-A7B-DFlash2 SPARK_DFLASH_BLOCK=16 SPARK_NO_GLOBAL_SAM=0 SPARK_NO_VISION=0 SPARK_NO_THINK_GUARD=0 SPARK_BITPLANE_INPLACE=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Load simple KEY=value / KEY?=value files without executing shell code.
# Files are passed highest-to-lowest precedence; first definition of a key wins,
# and exported shell env always wins over all files.
load_env_files() {
  local -A seen=()
  local file line key value
  for file in "$@"; do
    [ -f "$file" ] || continue
    while IFS= read -r line || [ -n "$line" ]; do
      line="${line%$'\r'}"
      line="${line#"${line%%[![:space:]]*}"}"
      [[ -z "$line" || "$line" == \#* ]] && continue
      line="${line#export }"
      line="${line%%[[:space:]]\#*}"
      [[ "$line" == *=* ]] || continue
      key="${line%%=*}"
      key="${key%\?}"
      key="${key#"${key%%[![:space:]]*}"}"
      key="${key%"${key##*[![:space:]]}"}"
      value="${line#*=}"
      value="${value#"${value%%[![:space:]]*}"}"
      value="${value%"${value##*[![:space:]]}"}"
      if [[ "$value" == \"*\" && "$value" == *\" ]]; then
        value="${value:1:${#value}-2}"
      elif [[ "$value" == \'*\' && "$value" == *\' ]]; then
        value="${value:1:${#value}-2}"
      fi
      [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
      [[ -n "${seen[$key]+x}" ]] && continue
      seen[$key]=1
      if [ -z "${!key+x}" ]; then
        export "$key=$value"
      fi
    done < "$file"
  done
}

# Precedence: exported shell env > SPARK_ENV_FILE > .env.local > .env > .env.example > built-in defaults.
load_env_files "${SPARK_ENV_FILE:-}" "$ROOT_DIR/.env.local" "$ROOT_DIR/.env" "$ROOT_DIR/.env.example"

# Resolve relative paths against the current dir, or repo root if launched elsewhere.
resolve_path() {
  local p="$1"
  case "$p" in
    ""|/*) printf '%s' "$p" ;;
    *) if [ -e "$p" ]; then
         printf '%s' "$p"
       elif [ -e "$ROOT_DIR/$p" ]; then
         printf '%s' "$ROOT_DIR/$p"
       else
         printf '%s' "$p"
       fi ;;
  esac
}

BIN="$(resolve_path "${SPARK_BIN:-$ROOT_DIR/build/spark-cu}")"
MODEL_DIR="$(resolve_path "${MODEL_DIR:-}")"
FITQ_EORA_FILE="$(resolve_path "${FITQ_EORA_FILE:-}")"
QTIP_W1_FILE="$(resolve_path "${QTIP_W1_FILE:-}")"
LDLQ_FILE="$(resolve_path "${LDLQ_FILE:-}")"
EAGLE3_FILE="$(resolve_path "${EAGLE3_FILE:-}")"
DFLASH_DIR="$(resolve_path "${DFLASH_DIR:-}")"
DFLASH_BLOCK="${SPARK_DFLASH_BLOCK:-16}"
SPECTRAL_HFILE="$(resolve_path "${SPECTRAL_HFILE:-}")"

if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR in .env (or shell env) to NemoChonk-Nano-95B-A7B-Preview (see .env.example)" >&2
  exit 1
fi

MODE="${1:-${SPARK_PROFILE:-v12-crown}}"
PORT="${2:-${SPARK_PORT:-8080}}"
HOST="${SPARK_HOST:-0.0.0.0}"
MAX_SEQ="${SPARK_MAX_SEQ:-1048576}"
KV_TOKENS="${SPARK_KV_TOKENS:-2097152}"
MAX_BATCH="${SPARK_MAX_BATCH:-8}"
BATCH_MTP="${SPARK_BATCH_MTP:-}"
SERVED_NAME="${SPARK_SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

require_fitq_eora() {
  if [ -z "$FITQ_EORA_FILE" ] || [ ! -f "$FITQ_EORA_FILE" ]; then
    echo "ERROR: Profile '$MODE' requires FITQ_EORA_FILE=/path/to/v11_fitq_nonmoe_hessian_patch.bin" >&2
    echo "       Download it from HuggingFace or run 'v12-crown' / 'v12-lossless' (0 extra quant files)." >&2
    exit 1
  fi
}

require_qtip_w1() {
  if [ -z "$QTIP_W1_FILE" ] || [ ! -f "$QTIP_W1_FILE" ]; then
    echo "ERROR: Profile '$MODE' requires QTIP_W1_FILE=/path/to/v10_turbo_qtip2b_eora16_6lprot.bin" >&2
    echo "       Download it from HuggingFace or run 'v10-crown' / 'v10-lossless' (0 extra quant files)." >&2
    exit 1
  fi
}

require_ldlq() {
  if [ -z "$LDLQ_FILE" ] || [ ! -f "$LDLQ_FILE" ]; then
    echo "ERROR: Profile '$MODE' requires LDLQ_FILE=/path/to/moe_wht64_ldlq_225.bin (or _325.bin for v6-crown)" >&2
    echo "       Download it from HuggingFace or run profile 'v10-crown' / 'v10-lossless' (native MXFP4)." >&2
    exit 1
  fi
}

E3_FLAGS=()
if [ -n "$EAGLE3_FILE" ]; then
  if [ ! -f "$EAGLE3_FILE" ]; then
    echo "ERROR: EAGLE3_FILE not found: $EAGLE3_FILE" >&2
    exit 1
  fi
  E3_FLAGS=(--eagle3-mtp "$EAGLE3_FILE")
fi

DF_FLAGS=()
if [ -n "$DFLASH_DIR" ]; then
  if [ -d "$DFLASH_DIR" ]; then
    DF_FLAGS=(--dflash "$DFLASH_DIR" --dflash-block "$DFLASH_BLOCK")
  else
    echo "[spark.cu] Note: DFLASH_DIR not found ($DFLASH_DIR); continuing without DFlash2." >&2
    echo "           For peak Stock NemoChonk-Nano speed, download andginja/NemoChonk-Nano-95B-A7B-DFlash2-v13 (or DFlash2-v12 / tlwu/NemoChonk-Nano-95B-A7B-DFlash2)." >&2
  fi
fi

SP_FLAGS=()
if [ -n "$SPECTRAL_HFILE" ]; then
  if [ ! -f "$SPECTRAL_HFILE" ]; then
    echo "ERROR: SPECTRAL_HFILE not found: $SPECTRAL_HFILE" >&2
    exit 1
  fi
  SP_FLAGS=(--w1-spectral-hfile "$SPECTRAL_HFILE")
fi

V10_BMTP="${BATCH_MTP:-8}"
LEGACY_BMTP="${BATCH_MTP:-2}"

case "$MODE" in
  v12-crown)
    FLAGS=(--preset v12-crown --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v12-lossless)
    FLAGS=(--preset v12-lossless --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v12-turbo)
    require_fitq_eora
    QTIP_OPT_FLAGS=()
    if [ -n "${QTIP_W1_FILE:-}" ] && [ -f "$QTIP_W1_FILE" ]; then
      QTIP_OPT_FLAGS=(--qtip-eora-w1 "$QTIP_W1_FILE" --qtip-eora-c 0.45)
    fi
    FLAGS=(--preset v12-turbo --fitq-eora "$FITQ_EORA_FILE" "${QTIP_OPT_FLAGS[@]}" --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v11-crown)
    FLAGS=(--preset v11-crown --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v11-lossless)
    FLAGS=(--preset v11-lossless --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v11-turbo)
    require_fitq_eora
    FLAGS=(--preset v11-turbo --fitq-eora "$FITQ_EORA_FILE" --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v10-crown|v10-lossless-turbo)
    FLAGS=(--preset v10-crown --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v10-lossless)
    FLAGS=(--preset v10-lossless --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v10-turbo)
    require_qtip_w1
    FLAGS=(--preset v10-turbo --qtip-eora-w1 "$QTIP_W1_FILE" --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v10-turbo-adaptive)
    require_qtip_w1
    FLAGS=(--preset v10-turbo --qtip-eora-w1 "$QTIP_W1_FILE" --v10-turbo-adaptive --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v10-exact)
    FLAGS=(--preset v10-exact --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}" "${DF_FLAGS[@]}") ;;
  v9-lossless)
    FLAGS=(--preset v9-lossless --mtp 4 --no-mtp-morph --batch-mtp "$LEGACY_BMTP" "${SP_FLAGS[@]}" "${E3_FLAGS[@]}") ;;
  v9-lossless-turbo)
    FLAGS=(--preset v9-lossless-turbo --mtp 4 --no-mtp-morph --batch-mtp "$LEGACY_BMTP" "${SP_FLAGS[@]}" "${E3_FLAGS[@]}") ;;
  v9-exact)
    FLAGS=(--preset v9-exact --mtp 4 --no-mtp-morph --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v7-lossless)
    FLAGS=(--preset v7-lossless --mtp 3 --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v7-lossless-k10)
    FLAGS=(--preset v7-lossless-k10 --mtp 3 --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v7-turbo)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mxfp4-s2 --dual-stream-moe --quant-router fp8 --quant-mtp int4 --mtp-moe-quant mxfp4 --mtp-moe-k 8 --mtp-fp8-kv --draft-vocab 65536 --mtp 3 --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v6-lossless|v6-lossless-k8)
    FLAGS=(--preset v6-lossless --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v6-lossless-k10)
    FLAGS=(--preset v6-lossless-k10 --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v6-crown|v6-crown-q3-ldlq)
    require_ldlq
    FLAGS=(--preset v6-crown --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v6-turbo|v6-turbo-max)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v4|v4-crown99|crown99)
    require_ldlq
    FLAGS=(--preset hyper --quant-mtp bf16 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$LEGACY_BMTP" --fast-lm-head --prompt-lookup) ;;
  lossless)
    FLAGS=(--preset hyper --mtp 3 --batch-mtp "$LEGACY_BMTP" --fast-lm-head --prompt-lookup) ;;
  *)
    echo "Unknown profile: $MODE (use v12-crown|v12-lossless|v12-turbo|v11-crown|v11-lossless|v11-turbo|v10-crown|v10-lossless|v10-turbo|v10-turbo-adaptive|v10-exact|v9-lossless|v9-lossless-turbo|v7-lossless|v7-turbo)" >&2
    exit 1 ;;
esac

EXTRA=()
if [ "${SPARK_NO_VISION:-0}" = "1" ]; then
  EXTRA+=(--no-vision)
fi
if [ "${SPARK_NO_THINK_GUARD:-0}" = "1" ]; then
  EXTRA+=(--no-think-guard)
fi
if [ "${SPARK_NO_GLOBAL_SAM:-0}" = "1" ]; then
  EXTRA+=(--no-global-sam)
fi
if [ "${SPARK_FREE_MXFP4_PREFILL:-0}" = "1" ]; then
  EXTRA+=(--free-mxfp4-prefill)
fi
if [ "${SPARK_BITPLANE_INPLACE:-0}" = "1" ]; then
  EXTRA+=(--w1-bitplane-inplace)
fi
if [ -n "${SPARK_METRICS_NAMESPACE:-}" ]; then
  EXTRA+=(--metrics-namespace "$SPARK_METRICS_NAMESPACE")
fi
if [ "${SPARK_ENABLE_STREAM_TELEMETRY:-0}" = "1" ]; then
  EXTRA+=(--enable-stream-telemetry)
fi
if [ "${SPARK_SLEEP_IDLE_SECONDS:-0}" != "0" ]; then
  EXTRA+=(--sleep-idle-seconds "$SPARK_SLEEP_IDLE_SECONDS")
fi
if [ -n "${SPARK_EXTRA_FLAGS:-}" ]; then
  read -r -a CUSTOM_FLAGS <<< "$SPARK_EXTRA_FLAGS"
  EXTRA+=("${CUSTOM_FLAGS[@]}")
fi

exec "$BIN" \
  --model "$MODEL_DIR" \
  --serve --host "$HOST" --port "$PORT" \
  --max-batch "$MAX_BATCH" \
  --max-seq "$MAX_SEQ" \
  --kv-tokens "$KV_TOKENS" \
  --served-model-name "$SERVED_NAME" \
  "${FLAGS[@]}" "${EXTRA[@]}"
