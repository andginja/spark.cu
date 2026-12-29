#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$TMP_DIR/scripts" "$TMP_DIR/model"
cp "$ROOT_DIR/scripts/launch.sh" "$TMP_DIR/scripts/launch.sh"
cp "$ROOT_DIR/.env.example" "$TMP_DIR/.env.example"

STUB_BIN="$TMP_DIR/stub.sh"
cat > "$STUB_BIN" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$@"
STUB
chmod +x "$STUB_BIN"

batch_mtp_value() {
  local profile="$1"
  shift
  local output
  output="$(env -u SPARK_BATCH_MTP EAGLE3_FILE= DFLASH_DIR= \
    MODEL_DIR="$TMP_DIR/model" SPARK_BIN="$STUB_BIN" "$@" \
    "$TMP_DIR/scripts/launch.sh" "$profile" 9123)"
  awk 'prev == "--batch-mtp" { print; exit } { prev = $0 }' <<<"$output"
}

[ "$(batch_mtp_value v12-crown)" = "8" ]
[ "$(batch_mtp_value v9-lossless)" = "2" ]
[ "$(batch_mtp_value v12-crown SPARK_BATCH_MTP=4)" = "4" ]
[ "$(batch_mtp_value v9-lossless SPARK_BATCH_MTP=4)" = "4" ]

echo "test_launch_env_defaults: ALL PASSED"
