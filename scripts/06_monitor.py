#!/usr/bin/env python
"""
06_monitor.py - Live training monitor: tail LLaMA-Factory's trainer_log.jsonl,
print the latest metrics, and regenerate plots on an interval so you can confirm
training is healthy while it runs.

LLaMA-Factory appends one JSON object per logging step to
  <output_dir>/trainer_log.jsonl
Train steps carry "loss" (+ "lr"/"learning_rate", "epoch"); eval steps carry
"eval_loss" and, for SFT, usually "eval_accuracy" (token accuracy).

Outputs (regenerated each tick) -> <output_dir>/plots/:
  loss.png           train loss + eval loss vs step
  eval_accuracy.png  eval token accuracy vs step (if present)
  learning_rate.png  LR schedule vs step

Usage:
  python scripts/06_monitor.py --run subset1_toucan               # loop
  python scripts/06_monitor.py --run subset1_toucan --interval 120
  python scripts/06_monitor.py --run subset1_toucan --once        # one snapshot
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "output"))


def read_log(path):
    train, evals = [], []
    if not os.path.exists(path):
        return train, evals
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = rec.get("current_steps") or rec.get("step")
            if step is None:
                continue
            if "eval_loss" in rec:
                evals.append(rec)
            elif "loss" in rec:
                train.append(rec)
    return train, evals


def _xy(records, ykey, xkey="current_steps"):
    xs, ys = [], []
    for r in records:
        x = r.get(xkey) or r.get("step")
        y = r.get(ykey)
        if x is not None and y is not None:
            xs.append(x)
            ys.append(y)
    return xs, ys


def make_plots(train, evals, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)

    # 1) loss (train + eval)
    tx, ty = _xy(train, "loss")
    ex, ey = _xy(evals, "eval_loss")
    if tx or ex:
        plt.figure(figsize=(8, 5))
        if tx:
            plt.plot(tx, ty, label="train loss", linewidth=1)
        if ex:
            plt.plot(ex, ey, label="eval loss", marker="o", linewidth=1.5)
        plt.xlabel("step"); plt.ylabel("loss"); plt.title("Training / Eval loss")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "loss.png"), dpi=120); plt.close()

    # 2) eval accuracy (if present)
    ax, ay = _xy(evals, "eval_accuracy")
    if ax:
        plt.figure(figsize=(8, 5))
        plt.plot(ax, ay, label="eval token accuracy", marker="o", color="green")
        plt.xlabel("step"); plt.ylabel("accuracy"); plt.title("Eval token accuracy")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "eval_accuracy.png"), dpi=120); plt.close()

    # 3) learning rate
    lx, ly = _xy(train, "learning_rate")
    if not lx:
        lx, ly = _xy(train, "lr")
    if lx:
        plt.figure(figsize=(8, 5))
        plt.plot(lx, ly, color="orange")
        plt.xlabel("step"); plt.ylabel("lr"); plt.title("Learning rate schedule")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "learning_rate.png"), dpi=120); plt.close()


def summarize(train, evals):
    last_t = train[-1] if train else {}
    last_e = evals[-1] if evals else {}
    parts = []
    if last_t:
        parts.append(f"step={last_t.get('current_steps')}")
        parts.append(f"epoch={last_t.get('epoch')}")
        parts.append(f"train_loss={last_t.get('loss')}")
    if last_e:
        parts.append(f"eval_loss={last_e.get('eval_loss')}")
        if "eval_accuracy" in last_e:
            parts.append(f"eval_acc={last_e.get('eval_accuracy')}")
    return " | ".join(str(p) for p in parts) if parts else "no metrics logged yet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run name under output/ (e.g. subset1_toucan)")
    ap.add_argument("--output-dir", help="explicit output dir (overrides --run)")
    ap.add_argument("--interval", type=int, default=120, help="seconds between refreshes")
    ap.add_argument("--once", action="store_true", help="render a single snapshot and exit")
    args = ap.parse_args()

    out_dir = args.output_dir or os.path.join(OUT_ROOT, args.run or "")
    if not out_dir or (args.run is None and args.output_dir is None):
        ap.error("provide --run or --output-dir")
    log_path = os.path.join(out_dir, "trainer_log.jsonl")
    plot_dir = os.path.join(out_dir, "plots")
    print(f">>> Monitoring {log_path}")
    print(f">>> Plots -> {plot_dir}")

    while True:
        train, evals = read_log(log_path)
        make_plots(train, evals, plot_dir)
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {summarize(train, evals)}  (points: {len(train)} train / {len(evals)} eval)")
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
