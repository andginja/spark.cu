#!/usr/bin/env bash
# spark.cu — Bare-Metal C++17 / CUDA 13 Launcher for Mistral 5 Nano (95B-A7B) on 1x DGX Spark
#
# Usage:
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview ./scripts/launch.sh [profile] [port]
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview LDLQ_FILE=/path/to/moe_wht64_ldlq_225.bin ./scripts/launch.sh v4-crown99 8080
#
# Profiles:
#   v6-lossless (RECOMMENDED ZERO-FILE)     : Native MXFP4 MoE (k=8) + INT4/FP8 Non-MoE + NVFP4 Prefill + Vision
#                                             -> 88.8 C1 | 128.6 C4 | 163.2 C8 | 200.5 C16 | 5,316 T=4K / 4,720 Cold 8K | KL=0.0357 | 80.3% GPQA | 66.0% LCB
#   v6-lossless-k10                         : Exact top-10 Native MXFP4 + INT4/FP8 Non-MoE + NVFP4 Prefill + Vision
#                                             -> KL=0.0362 | 80.8% GPQA | 80.2% MMLU-Pro | 68.0% LCB (beats Native BF16+MXFP4!)
#   v6-crown    (FLAGSHIP QUALITY + SPEED)  : 3.25 bpw H1+D2 Hessian-LDLQ MoE (k=8) + INT4/FP8 Non-MoE + NVFP4 Prefill + Vision
#                                             -> 93.2 C1 (93.5 code / 90.4 prose) | 137.1 C4 | 173.6 C8 | 210.2 C16 | 4,642 Cold 8K | KL=0.0814 | 79.3% GPQA | 80.0% MMLU-Pro
#   v6-turbo    (MAX SPEED RECORD!)         : Q3_NL TC Non-MoE + 2.25 bpw LDLQ MoE + LExI-3 + NVFP4 Prefill
#                                             -> 122.7 C1 (10/10 cats >=103!) | 190.1 C4 | 244.3 C8 | 301.1 C16 (550.0 kern!) | 4,607 Cold 8K
#   v4-zerofile (DEFAULT if LDLQ_FILE unset): Zero external files — on-GPU Q3_NL 3.25 bpw MoE + Q3_NL TC Non-MoE + k=6 + Vision
#                                             -> 96.4-97.7 C1 | 147.1 C4 | 185.2 C8 | 240.2 C16 | 99/100 GSM8K
#   v4-crown99  (DEFAULT if LDLQ_FILE set)  : W3-g32 Non-MoE + 2.25 bpw Group-ActOrder LDLQ MoE + k=6 + BF16 MTP-3 + Vision
#                                             -> 103.7-107.6 C1 | 150.4 C4 | 201.0 C8 | 263.1 C16 | 99/100 GSM8K (FP8 parity!)
#   v4-lexi3                                : Same + LExI-3 Layer-Wise Adaptive k (avg k_min=4.50)
#                                             -> 106.2 C1 (9/10 cats >=105!) | 159.0 C4 | 207.5 C8 | 98/100 GSM8K
#   v4-turbo                                : Q3_NL Tensor-Core Non-MoE + 2.25 bpw LDLQ MoE + LExI-3 (MAX SPEED)
#                                             -> 109.9 C1 | 164.8 C4 | 218.9 C8 | 299.4 C16 (482.1 kernel!) | 97/100 GSM8K
#   v4-golden                               : Q3_NL TC Non-MoE + 2.25 bpw LDLQ MoE + k=6 + Vision
#                                             -> 101.0 C1 | 160.0 C4 | 206.5 C8 | 278.4 C16 | 3,472 Cold 8K | 121.9ms Warm 8K
#   v4-tree                                 : v4-golden + 1-Graph 5-Node Hybrid GDP+DSA Speculative Tree (best high-entropy C1)
#   lossless                                : Exact MXFP4 top-10 (0.0000 KL) + 1-Graph MTP-3 + Fast LM Head
#
# Optional env vars:
#   SPARK_HOST=0.0.0.0 SPARK_MAX_SEQ=65536 SPARK_KV_TOKENS=1048576 SPARK_MAX_BATCH=16 SPARK_BATCH_MTP=2 SPARK_NO_VISION=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${SPARK_BIN:-$ROOT_DIR/build/spark-cu}"
MODEL_DIR="${MODEL_DIR:-}"
LDLQ_FILE="${LDLQ_FILE:-}"

if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview" >&2
  exit 1
fi

DEFAULT_MODE="v6-lossless"
if [ -n "$LDLQ_FILE" ]; then
  DEFAULT_MODE="v6-crown"
fi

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
    echo "ERROR: Profile '$MODE' requires LDLQ_FILE=/path/to/moe_wht64_ldlq_325.bin (or _225.bin for turbo/v4)" >&2
    echo "       Download it from HuggingFace or run profile 'v6-lossless' (0 external files)." >&2
    exit 1
  fi
}

case "$MODE" in
  v6-lossless|v6-lossless-k8)
    FLAGS=(--preset v6-lossless --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-lossless-k10)
    FLAGS=(--preset v6-lossless-k10 --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-crown|v6-crown-q3-ldlq)
    require_ldlq
    FLAGS=(--preset v6-crown --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-crown-zerofile)
    FLAGS=(--preset v6-crown --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-turbo|v6-turbo-max)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v4|v4-crown99|crown99)
    require_ldlq
    FLAGS=(--preset hyper --quant-mtp bf16 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  v4-lexi3|lexi3)
    require_ldlq
    FLAGS=(--preset hyper --quant-mtp bf16 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-k-schedule 3 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  v4-turbo|turbo)
    require_ldlq
    FLAGS=(--preset v4 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-k-schedule 3 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  v4-golden)
    require_ldlq
    FLAGS=(--preset v4 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  v4-tree|tree)
    require_ldlq
    FLAGS=(--preset v4 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --spec-tree 5 --fast-lm-head --prompt-lookup) ;;
  v4-zerofile|zerofile)
    FLAGS=(--preset v4 --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  lossless)
    FLAGS=(--preset hyper --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  *)
    echo "Unknown profile: $MODE (use v6-lossless|v6-lossless-k10|v6-crown|v6-turbo|v4-crown99|v4-turbo|v4-zerofile|lossless)" >&2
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
