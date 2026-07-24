#!/usr/bin/env python
"""
01_prepare_data.py - Build training-ready ShareGPT JSONL files from ADP-v2.

ADP-v2 stores each config's splits as JSONL shards under
  <config>/24k/full_sft/*.jsonl
in OpenAI chat-completions format: records have `messages` (role/content, with
assistant `tool_calls` and role="tool" responses) and a `tools` column.
`datasets.load_dataset` cannot auto-unify the config's heterogeneous schemas, so
we read those shards directly via huggingface_hub.

We render each trajectory to LLaMA-Factory ShareGPT form (paper's OpenHands
plain-text style): tool schemas are appended to the system prompt, tool calls are
rendered as <tool_call>{json}</tool_call> in gpt turns, tool results as
<tool_response>...</tool_response> human turns. Consecutive same-side turns are
merged, which makes the output robust to multi-turn / interrupted trajectories.

Produces (in --out-dir, default ./data):
  * toucan_enterprise.jsonl  - toucan_1_5m, enterprise-filtered, capped at N rows
  * toolmind.jsonl           - full toolmind subset
  * dolci.jsonl              - full dolci_instruct_sft_tool_use subset

Each record: {"id", "system", "conversations":[{"from","value"},...]}

Usage:
  python scripts/01_prepare_data.py --datasets toucan toolmind dolci --target-toucan 150000
"""
import argparse
import heapq
import json
import os
import re
import sys

from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from filters.enterprise_keywords import score_text, scoring_text_from_record  # noqa: E402

HF_REPO = "neulab/adp-v2"
CONFIG_NAMES = {
    "toucan": "toucan_1_5m",
    "toolmind": "toolmind",
    "dolci": "dolci_instruct_sft_tool_use",
}


# ----------------------------- rendering ------------------------------------
def render_tools(tools):
    if not tools:
        return ""
    lines = [
        "\n\n# Available tools",
        'You can call the following tools. To call a tool, emit a <tool_call> '
        'block containing a JSON object {"name": ..., "arguments": {...}}.',
    ]
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        lines.append(f"\n## {fn.get('name')}\n{fn.get('description', '')}")
        params = fn.get("parameters")
        if params:
            lines.append("Parameters (JSON schema): " + json.dumps(params, ensure_ascii=False))
    return "\n".join(lines)


def render_call(tc):
    fn = tc.get("function", tc)
    args = fn.get("arguments", "{}")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return "<tool_call>\n" + json.dumps(
        {"name": fn.get("name"), "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


_MM_TOKEN = re.compile(r"<(image|video|audio)>")


def _sanitize(text):
    # Qwen3.5 is a vision-language model; its chat template treats literal
    # <image>/<video>/<audio> substrings as multimodal placeholders and crashes
    # when no real media is attached. Defang them (they're incidental text here).
    return _MM_TOKEN.sub(r"[\1]", text) if text else text


def to_sharegpt(rec, idx):
    """Render a raw ADP record to {id, system, conversations}. None if unusable."""
    system = ""
    turns = []
    for m in rec.get("messages", []):
        role = m.get("role")
        content = _sanitize(m.get("content") or "")
        if role == "system":
            system = content
        elif role == "user":
            turns.append(["human", content])
        elif role == "assistant":
            parts = [content.strip()] if content.strip() else []
            for tc in (m.get("tool_calls") or []):
                parts.append(render_call(tc))
            if parts:
                turns.append(["gpt", "\n".join(parts)])
        elif role == "tool":
            turns.append(["human", "<tool_response>\n" + content + "\n</tool_response>"])

    # merge consecutive same-side turns
    merged = []
    for r, v in turns:
        if merged and merged[-1][0] == r:
            merged[-1][1] += "\n" + v
        else:
            merged.append([r, v])
    # trim so it starts on human and ends on gpt
    while merged and merged[0][0] != "human":
        merged.pop(0)
    while merged and merged[-1][0] != "gpt":
        merged.pop()

    if len(merged) < 2 or not any(v.strip() for _, v in merged):
        return None
    if system:
        system = _sanitize(system + render_tools(rec.get("tools")))
    for turn in merged:
        turn[1] = _sanitize(turn[1])
    return {
        "id": str(rec.get("id", idx)),
        "system": system,
        "conversations": [{"from": r, "value": v} for r, v in merged],
    }


# ----------------------------- io helpers -----------------------------------
def list_24k_files(config):
    api = HfApi()
    files = api.list_repo_files(HF_REPO, repo_type="dataset")
    return sorted(f for f in files
                  if f.startswith(config + "/") and "/24k/" in f and f.endswith(".jsonl"))


def iter_records(config):
    """Yield raw records from all 24k shards of a config (downloads shard-by-shard)."""
    for shard in list_24k_files(config):
        path = hf_hub_download(HF_REPO, shard, repo_type="dataset")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------- pipelines ------------------------------------
def prepare_toucan(out_path, target, min_score):
    print(f"[toucan] reading {CONFIG_NAMES['toucan']} 24k shards + enterprise filter")
    heap = []                          # min-heap of (score, i, record) keeping top `target`
    seen = rendered = 0
    for i, ex in enumerate(iter_records(CONFIG_NAMES["toucan"])):
        seen += 1
        score, cats = score_text(scoring_text_from_record(ex))
        if score < min_score:
            continue
        rec = to_sharegpt(ex, i)
        if rec is None:
            continue
        rendered += 1
        if len(heap) < target:
            heapq.heappush(heap, (score, i, rec))
        elif score > heap[0][0]:
            heapq.heapreplace(heap, (score, i, rec))
        if seen % 100000 == 0:
            lo = heap[0][0] if heap else None
            print(f"[toucan]   scanned={seen:,} pool={len(heap):,} cutoff_score={lo}")

    records = [r for _, _, r in sorted(heap, key=lambda t: -t[0])]
    write_jsonl(out_path, records)
    print(f"[toucan] scanned={seen:,} passed_filter={rendered:,} kept={len(records):,} -> {out_path}")
    if len(records) < target:
        print(f"[toucan] NOTE: only {len(records):,} passed min_score={min_score} "
              f"(< target {target:,}); lower --min-score to keep more.")


def prepare_full(name, out_path):
    cfg = CONFIG_NAMES[name]
    print(f"[{name}] reading {cfg} 24k shards (full)")
    records = []
    seen = skipped = 0
    for i, ex in enumerate(iter_records(cfg)):
        seen += 1
        rec = to_sharegpt(ex, i)
        if rec is None:
            skipped += 1
            continue
        records.append(rec)
    write_jsonl(out_path, records)
    print(f"[{name}] rows={seen:,} kept={len(records):,} skipped_unusable={skipped:,} -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["toucan", "toolmind", "dolci"],
                    choices=list(CONFIG_NAMES))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--target-toucan", type=int, default=150000)
    ap.add_argument("--min-score", type=int, default=1,
                    help="minimum enterprise score to keep a toucan example")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    targets = {
        "toucan": os.path.join(out_dir, "toucan_enterprise.jsonl"),
        "toolmind": os.path.join(out_dir, "toolmind.jsonl"),
        "dolci": os.path.join(out_dir, "dolci.jsonl"),
    }

    for name in args.datasets:
        out_path = targets[name]
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[{name}] {out_path} exists - skipping (use --overwrite).")
            continue
        if name == "toucan":
            prepare_toucan(out_path, args.target_toucan, args.min_score)
        else:
            prepare_full(name, out_path)

    print("\nDone. Next: python scripts/02_make_dataset_info.py")


if __name__ == "__main__":
    main()
