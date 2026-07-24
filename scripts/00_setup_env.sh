#!/usr/bin/env bash
# ============================================================================
# 00_setup_env.sh - Install the full training stack into the `adpft` venv.
# Run ONCE. Safe to re-run (pip will skip satisfied requirements).
# ============================================================================
set -euo pipefail

VENV="/home/ssampat/adpft"
PROJ="/home/ssampat/adp_ft"
LF_DIR="${PROJ}/third_party/LLaMA-Factory"

echo ">>> Activating venv at ${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

python --version
pip install --upgrade pip setuptools wheel

# ----------------------------------------------------------------------------
# 1) PyTorch (CUDA build). The H200 driver is CUDA 13.x which is backward
#    compatible with cu12x wheels. Pin a recent stable torch.
# ----------------------------------------------------------------------------
pip install "torch>=2.5,<2.9" --index-url https://download.pytorch.org/whl/cu124

# ----------------------------------------------------------------------------
# 2) LLaMA-Factory from source (newest model/template support - important
#    because Qwen3.5 is a very recent release).
# ----------------------------------------------------------------------------
if [ ! -d "${LF_DIR}" ]; then
  git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "${LF_DIR}"
fi
pip install -e "${LF_DIR}[torch,metrics,deepspeed,bitsandbytes]"

# ----------------------------------------------------------------------------
# 3) Upgrade the HF stack so the newest Qwen architecture loads.
# ----------------------------------------------------------------------------
pip install -U "transformers>=4.51" "accelerate>=1.0" "datasets>=3.0" \
               "huggingface_hub>=0.26" "peft>=0.13" sentencepiece tiktoken

# ----------------------------------------------------------------------------
# 4) FlashAttention-2 (optional but strongly recommended for 24k contexts).
#    If this fails/takes too long, skip it and drop `flash_attn: fa2` from the
#    training YAMLs (attention will fall back to sdpa).
# ----------------------------------------------------------------------------
pip install flash-attn --no-build-isolation || \
  echo "!! flash-attn install failed - remove 'flash_attn: fa2' from configs and continue."

echo
echo ">>> Sanity check:"
python - <<'PY'
import torch, transformers
print("torch       :", torch.__version__, "| cuda avail:", torch.cuda.is_available(),
      "| gpus:", torch.cuda.device_count())
print("transformers:", transformers.__version__)
try:
    import llamafactory; print("llamafactory:", llamafactory.__version__)
except Exception as e:
    print("llamafactory import issue:", e)
PY
echo ">>> Setup complete."
