#!/usr/bin/env bash
# ============================================================================
# 04_merge_lora.sh - Merge a trained LoRA adapter into the base weights,
# producing a standalone model directory you can serve (vLLM/transformers).
#
# Usage:
#   bash scripts/04_merge_lora.sh subset1_toucan
# ============================================================================
set -euo pipefail

VENV="/home/ssampat/adpft"
RUN_NAME="${1:?usage: bash scripts/04_merge_lora.sh <run_name e.g. subset1_toucan>}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
export DISABLE_VERSION_CHECK=1

ADAPTER="/home/ssampat/adp_ft/output/${RUN_NAME}"
MERGED="/home/ssampat/adp_ft/output/${RUN_NAME}_merged"

# Use the same base the adapter was trained on (Qwen3.5-4B or the Qwen3-4B
# fallback). The resolver prints a LOUD banner to stderr on fallback.
RESOLVED=$(python /home/ssampat/adp_ft/scripts/_resolve_model.py)
MODEL=$(cut -f1 <<< "${RESOLVED}")
TEMPLATE=$(cut -f2 <<< "${RESOLVED}")
echo ">>> Merging with base=${MODEL} template=${TEMPLATE}"

cat > "/tmp/merge_${RUN_NAME}.yaml" <<YAML
model_name_or_path: ${MODEL}
adapter_name_or_path: ${ADAPTER}
template: ${TEMPLATE}
trust_remote_code: true
finetuning_type: lora
export_dir: ${MERGED}
export_size: 5
export_legacy_format: false
YAML

echo ">>> Merging ${ADAPTER} -> ${MERGED}"
llamafactory-cli export "/tmp/merge_${RUN_NAME}.yaml"
echo ">>> Merged model at ${MERGED}"
