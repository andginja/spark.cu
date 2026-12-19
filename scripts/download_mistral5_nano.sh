#!/usr/bin/env bash
# Download Mistral 5 Nano (95B-A7B) + optional 2.25 bpw Hessian-LDLQ MoE weights for spark.cu
#
# Usage:
#   ./scripts/download_mistral5_nano.sh [target_dir] [--with-ldlq <hf_repo>]
# Example:
#   ./scripts/download_mistral5_nano.sh ./models --with-ldlq andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw
set -euo pipefail

DEST="${1:-./models}"
LDLQ_REPO=""
if [ "${2:-}" = "--with-ldlq" ] && [ -n "${3:-}" ]; then
  LDLQ_REPO="$3"
fi

if command -v hf >/dev/null 2>&1; then
  HF_BIN="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_BIN="huggingface-cli"
else
  echo "ERROR: Install huggingface_hub CLI first: pip install -U huggingface_hub" >&2
  exit 1
fi

mkdir -p "$DEST"
echo ">>> Downloading mistralai/NemoChonk-Nano-95B-A7B-Preview -> $DEST/NemoChonk-Nano-95B-A7B-Preview"
"$HF_BIN" download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir "$DEST/NemoChonk-Nano-95B-A7B-Preview"

if [ -n "$LDLQ_REPO" ]; then
  echo ">>> Downloading moe_wht64_ldlq_225.bin (23.63 GiB) from $LDLQ_REPO -> $DEST/"
  "$HF_BIN" download "$LDLQ_REPO" moe_wht64_ldlq_225.bin --local-dir "$DEST"
  echo ">>> Done! Launch Crown-99 (99/100 GSM8K, 107.6 tok/s C1):"
  echo "    MODEL_DIR=$DEST/NemoChonk-Nano-95B-A7B-Preview LDLQ_FILE=$DEST/moe_wht64_ldlq_225.bin ./scripts/launch.sh v4-crown99 8080"
else
  echo ">>> Done! Launch Zero-File Mode (97.7 tok/s C1, 240 C16, 0 extra files):"
  echo "    MODEL_DIR=$DEST/NemoChonk-Nano-95B-A7B-Preview ./scripts/launch.sh v4-zerofile 8080"
fi
