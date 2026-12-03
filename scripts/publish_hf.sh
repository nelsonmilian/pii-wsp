#!/usr/bin/env bash
set -euo pipefail

# Publishes all three quantized packages + Model Card + Experiment Report
# to Hugging Face Hub under nmilian/tiny-pii-redactor-7m.
#
# Prerequisites:
#   hf auth login   (using a Hugging Face token with Write permissions)
#   # If HF_TOKEN env var is set to a read-only token, unset it first:
#   # unset HF_TOKEN && ./scripts/publish_hf.sh

REPO_ID="${1:-nmilian/tiny-pii-redactor-7m}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/lossless-9m" "$STAGE/ultra-5mb" "$STAGE/docs"

# Root: flagship 6.93M Q8 (6.69 MB)
cp "$ROOT_DIR"/dist/model/{config.json,model.safetensors,tokenizer.json} "$STAGE/"
# Subfolder: lossless 9.06M Q8 (8.72 MB)
cp "$ROOT_DIR"/dist/model-lossless-9m/{config.json,model.safetensors,tokenizer.json} "$STAGE/lossless-9m/"
# Subfolder: ultra 6.93M Q4/Q8 (5.44 MB)
cp "$ROOT_DIR"/dist/model-ultra-5mb/{config.json,model.safetensors,tokenizer.json} "$STAGE/ultra-5mb/"
# Model Card & full experiment report
cp "$ROOT_DIR/docs/HF_MODEL_CARD.md" "$STAGE/README.md"
cp "$ROOT_DIR/docs/EXPERIMENT_REPORT.md" "$STAGE/docs/EXPERIMENT_REPORT.md"

echo "Creating/verifying public model repo: $REPO_ID"
hf repos create "$REPO_ID" --type model --public --exist-ok

echo "Uploading model package to https://huggingface.co/$REPO_ID ..."
hf upload "$REPO_ID" "$STAGE" --type model \
  --commit-message "Upload tiny-pii-redactor-7m (6.93M Q8 flagship, 9.06M lossless Q8, 5.44MB Q4/Q8) + model card & experiment report"

echo "Done! Live at: https://huggingface.co/$REPO_ID"
