#!/usr/bin/env bash
# spark.cu — Bare-Metal C++17 / CUDA 13 Launcher for Mistral 5 Nano (95B-A7B) on 1x DGX Spark
#
# Usage:
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview ./scripts/launch.sh [profile] [port]
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview EAGLE3_FILE=/path/to/eagle3_v7_stock_wild_full3600.safetensors ./scripts/launch.sh v7-lossless 8080
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview LDLQ_FILE=/path/to/moe_wht64_ldlq_225.bin EAGLE3_FILE=/path/to/eagle3_v7_blackfrost_wild_full3600.safetensors ./scripts/launch.sh v7-turbo 8080
#
# Profiles:
#   v7-lossless (RECOMMENDED FLAGSHIP)      : Native MXFP4-S2 (0.000 KL scale pack) + Dual-Stream Fork-Join + INT4/FP8 Non-MoE + NVFP4 Prefill + Vision
#                                             With 209 MB 3-Tap EAGLE-3: 104.5 C1 Stock (peak 106.5) / 100.9 C1 Blackfrost Uncensored | 219.9 C16 | KL=0.030 | 82.8% GPQA | 81.0% MMLU-Pro
#                                             Zero extra files:          98.0 C1 | 206.4 C16 | 4,704 Cold 8K
#   v7-lossless-k10                         : Exact top-10 Native MXFP4-S2 + Dual-Stream + INT4/FP8 + Vision
#   v7-turbo    (MAX SPEED RECORD!)         : 2.25 bpw LDLQ MoE + Q3_NL TC + LExI-3 + MXFP4-S2 + Dual-Stream + 3-Tap EAGLE-3
#                                             -> 132.6 C1 (all 10 cats >=118!) | 207.7 C4 | 264.2 C8 | 328.7 C16 (4.6x stock vLLM!)
#   v6-lossless                             : v6 Native MXFP4 (k=8) + INT4/FP8 Non-MoE + NVFP4 Prefill + Vision (88.8 C1)
#   v6-crown                                : 3.25 bpw H1+D2 Hessian-LDLQ MoE (k=8) + INT4/FP8 Non-MoE + Vision (93.2 C1)
#   v6-turbo                                : v6 2.25 bpw LDLQ + Q3_NL TC + LExI-3 (122.7 C1 / 301.1 C16)
#   lossless                                : Exact MXFP4 top-10 + 1-Graph MTP-3 + Fast LM Head
#
# Optional env vars:
#   SPARK_HOST=0.0.0.0 SPARK_MAX_SEQ=65536 SPARK_KV_TOKENS=1048576 SPARK_MAX_BATCH=16 SPARK_BATCH_MTP=2 SPARK_NO_VISION=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${SPARK_BIN:-$ROOT_DIR/build/spark-cu}"
MODEL_DIR="${MODEL_DIR:-}"
LDLQ_FILE="${LDLQ_FILE:-}"
EAGLE3_FILE="${EAGLE3_FILE:-}"

if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview" >&2
  exit 1
fi

DEFAULT_MODE="v7-lossless"
MODE="${1:-$DEFAULT_MODE}"
PORT="${2:-8080}"
HOST="${SPARK_HOST:-0.0.0.0}"
MAX_SEQ="${SPARK_MAX_SEQ:-65536}"
KV_TOKENS="${SPARK_KV_TOKENS:-1048576}"
MAX_BATCH="${SPARK_MAX_BATCH:-16}"
BATCH_MTP="${SPARK_BATCH_MTP:-2}"
SERVED_NAME="${SPARK_SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

require_ldlq() {
  if [ -z "$LDLQ_FILE" ] || [ ! -f "$LDLQ_FILE" ]; then
    echo "ERROR: Profile '$MODE' requires LDLQ_FILE=/path/to/moe_wht64_ldlq_225.bin (or _325.bin for v6-crown)" >&2
    echo "       Download it from HuggingFace or run profile 'v7-lossless' (0 external files required)." >&2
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

case "$MODE" in
  v7-lossless)
    FLAGS=(--preset v7-lossless --mtp 3 --batch-mtp "$BATCH_MTP" "${E3_FLAGS[@]}") ;;
  v7-lossless-k10)
    FLAGS=(--preset v7-lossless-k10 --mtp 3 --batch-mtp "$BATCH_MTP" "${E3_FLAGS[@]}") ;;
  v7-turbo)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mxfp4-s2 --dual-stream-moe --quant-router fp8 --quant-mtp int4 --mtp-moe-quant mxfp4 --mtp-moe-k 8 --mtp-fp8-kv --draft-vocab 65536 --mtp 3 --batch-mtp "$BATCH_MTP" "${E3_FLAGS[@]}") ;;
  v6-lossless|v6-lossless-k8)
    FLAGS=(--preset v6-lossless --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-lossless-k10)
    FLAGS=(--preset v6-lossless-k10 --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-crown|v6-crown-q3-ldlq)
    require_ldlq
    FLAGS=(--preset v6-crown --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-turbo|v6-turbo-max)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v4|v4-crown99|crown99)
    require_ldlq
    FLAGS=(--preset hyper --quant-mtp bf16 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  lossless)
    FLAGS=(--preset hyper --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  *)
    echo "Unknown profile: $MODE (use v7-lossless|v7-lossless-k10|v7-turbo|v6-lossless|v6-crown|v6-turbo|lossless)" >&2
    exit 1 ;;
esac

EXTRA=()
if [ "${SPARK_NO_VISION:-0}" = "1" ]; then
  EXTRA+=(--no-vision)
fi
if [ "${SPARK_FREE_MXFP4_PREFILL:-0}" = "1" ]; then
  EXTRA+=(--free-mxfp4-prefill)
fi

exec "$BIN" \
  --model "$MODEL_DIR" \
  --serve --host "$HOST" --port "$PORT" \
  --max-batch "$MAX_BATCH" \
  --max-seq "$MAX_SEQ" \
  --kv-tokens "$KV_TOKENS" \
  --served-model-name "$SERVED_NAME" \
  "${FLAGS[@]}" "${EXTRA[@]}"
