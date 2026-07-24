#!/usr/bin/env bash
# ============================================================================
# 03_train.sh - Launch a LoRA SFT run for one subset config.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0     bash scripts/03_train.sh configs/subset1_toucan.yaml
#   CUDA_VISIBLE_DEVICES=0,1   bash scripts/03_train.sh configs/subset4_toucan_toolmind_dolci.yaml
#
# On a shared box, ALWAYS set CUDA_VISIBLE_DEVICES to the GPU(s) you own.
# ============================================================================
set -euo pipefail

VENV="/home/ssampat/adpft"
CONFIG="${1:?usage: bash scripts/03_train.sh <config.yaml>}"

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

# LLaMA-Factory 0.9.6 pins transformers<=5.8.0, but Qwen3.5 needs transformers
# 5.14. The APIs it uses are compatible; skip the version guard.
export DISABLE_VERSION_CHECK=1

# Qwen3.5 is a hybrid model whose GatedDeltaNet (linear-attention) layers need
# flash-linear-attention + tilelang, and tilelang JIT-compiles Hopper kernels
# with nvcc. Point at the CUDA 13 toolkit (matches torch cu13) or the fast path
# silently falls back to a ~150x slower torch implementation.
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="${CUDA_HOME}/bin:${PATH}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NGPU=$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")
echo ">>> GPUs: ${CUDA_VISIBLE_DEVICES} (${NGPU})   config: ${CONFIG}"

# Resolve base model: use Qwen3.5-4B if supported, else fall back to Qwen3-4B.
# The resolver prints a LOUD banner to stderr when the fallback triggers.
RESOLVED=$(python /home/ssampat/adp_ft/scripts/_resolve_model.py)
MODEL=$(cut -f1 <<< "${RESOLVED}")
TEMPLATE=$(cut -f2 <<< "${RESOLVED}")
echo ">>> Resolved model=${MODEL} template=${TEMPLATE}"

# Multi-GPU -> DDP via torchrun (LoRA does not need DeepSpeed on <=2 GPUs).
if [ "${NGPU}" -gt 1 ]; then
  export FORCE_TORCHRUN=1
fi

# Log to a timestamped file alongside stdout.
RUN_NAME=$(basename "${CONFIG}" .yaml)
mkdir -p /home/ssampat/adp_ft/output/logs
LOG="/home/ssampat/adp_ft/output/logs/${RUN_NAME}.log"

OUT_DIR="/home/ssampat/adp_ft/output/${RUN_NAME}"
echo ">>> Logging to ${LOG}"
echo ">>> Live plots will appear in ${OUT_DIR}/plots/ (loss.png, eval_accuracy.png, learning_rate.png)"

# Launch the live monitor in the background; it regenerates plots every 2 min.
python /home/ssampat/adp_ft/scripts/06_monitor.py --run "${RUN_NAME}" --interval 120 \
  > "/home/ssampat/adp_ft/output/logs/${RUN_NAME}_monitor.log" 2>&1 &
MON_PID=$!
# Ensure the monitor is stopped (and a final snapshot taken) when training ends.
cleanup() {
  kill "${MON_PID}" 2>/dev/null || true
  python /home/ssampat/adp_ft/scripts/06_monitor.py --run "${RUN_NAME}" --once 2>/dev/null || true
}
trap cleanup EXIT

# CLI overrides take precedence over the YAML, so a fallback propagates cleanly.
# Extra args after the config path (e.g. max_steps=500) are forwarded verbatim.
llamafactory-cli train "${CONFIG}" \
  model_name_or_path="${MODEL}" template="${TEMPLATE}" "${@:2}" 2>&1 | tee "${LOG}"
echo ">>> Done: ${RUN_NAME}. Final plots in ${OUT_DIR}/plots/"
