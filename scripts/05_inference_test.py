#!/usr/bin/env python
"""
05_inference_test.py - Quick smoke test of a trained adapter (no merge needed).

Usage:
  python scripts/05_inference_test.py --run subset1_toucan
  python scripts/05_inference_test.py --model output/subset1_toucan_merged
"""
import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _resolve_model import resolve, announce  # noqa: E402

# Resolve the base the same way training did (Qwen3.5-4B or Qwen3-4B fallback);
# announce() prints a LOUD banner if the fallback is in effect.
_BASE, _TEMPLATE, _FELL_BACK, _REASON = resolve()
announce(_BASE, _TEMPLATE, _FELL_BACK, _REASON)
BASE = _BASE

PROMPT = (
    "You have access to a SQL database tool. "
    "Find the total revenue per region for Q1 2026 from the `sales` table "
    "and return the top 3 regions."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run name under output/ (loads base + adapter)")
    ap.add_argument("--model", help="path to a merged model dir (overrides --run)")
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model or args.base, trust_remote_code=True)
    if args.model:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True)
        model = PeftModel.from_pretrained(model, f"output/{args.run}")

    msgs = [{"role": "user", "content": PROMPT}]
    inputs = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    out = model.generate(inputs, max_new_tokens=512, do_sample=False)
    print(tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
