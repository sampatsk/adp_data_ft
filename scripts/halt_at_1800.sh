#!/usr/bin/env bash
# Watches for checkpoint-1800 of the subset1 ep3 run; once it is fully written,
# stops the training and frees GPUs 2,3. Writes a marker file when done.
# Run DETACHED (setsid) so the halt happens even if the controlling session ends.
set -u
CKPT=/home/ssampat/adp_ft/output/subset1_toucan_ep3/checkpoint-1800
MARKER=/home/ssampat/adp_ft/output/subset1_toucan_ep3/HALTED_AT_1800
LOG=/home/ssampat/adp_ft/output/logs/halt_watcher.log

echo "[$(date)] watcher started; waiting for ${CKPT} to be fully written" >> "$LOG"
# Wait until the checkpoint's key files exist (dir appears before write completes).
while [ ! -f "${CKPT}/adapter_model.safetensors" ] || [ ! -f "${CKPT}/trainer_state.json" ]; do
  sleep 20
done
echo "[$(date)] checkpoint-1800 detected; waiting 25s for writes to settle" >> "$LOG"
sleep 25

echo "[$(date)] killing training on GPU 2,3" >> "$LOG"
# 1) Kill whatever compute processes are on physical GPU 2 and 3 (frees the GPUs).
for g in 2 3; do
  for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$pgid" ] && kill -9 "-${pgid}" 2>/dev/null
    kill -9 "$pid" 2>/dev/null
  done
done
# 2) Kill the launcher/monitor/torchrun tree by config match.
pkill -9 -f subset1_toucan_ep3 2>/dev/null
pkill -9 -f "06_monitor.py --run subset1_toucan_ep3" 2>/dev/null
sleep 5

FREE2=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader)
FREE3=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader)
echo "[$(date)] halted. GPU2=${FREE2} GPU3=${FREE3}" >> "$LOG"
echo "halted at checkpoint-1800 on $(date); GPU2=${FREE2} GPU3=${FREE3}" > "$MARKER"
