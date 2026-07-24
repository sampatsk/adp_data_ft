#!/usr/bin/env python
"""
02_make_dataset_info.py - Write data/dataset_info.json for LLaMA-Factory.

Registers the three prepared JSONL files as ShareGPT-format datasets so the
training configs can reference them by name (and combine them per subset).
"""
import json
import os

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))

# ShareGPT tag mapping for the ADP / OpenHands SFT layout:
#   role field = "from", content field = "value", user="human", assistant="gpt"
SHAREGPT = {
    "formatting": "sharegpt",
    "columns": {"messages": "conversations", "system": "system"},
    "tags": {
        "role_tag": "from",
        "content_tag": "value",
        "user_tag": "human",
        "assistant_tag": "gpt",
    },
}

DATASETS = {
    # Balanced 25k-per-source mixture. toucan = top-25k by enterprise score;
    # toolmind/dolci = random 25k (unscored). Full files kept alongside.
    "adp_toucan_enterprise": "toucan_enterprise_25k.jsonl",
    "adp_toolmind": "toolmind_25k.jsonl",
    "adp_dolci": "dolci_25k.jsonl",
}


def main():
    info = {}
    for name, fname in DATASETS.items():
        path = os.path.join(DATA_DIR, fname)
        entry = {"file_name": fname, **SHAREGPT}
        info[name] = entry
        status = "OK" if os.path.exists(path) else "MISSING (run 01_prepare_data.py)"
        print(f"  {name:24s} -> {fname:28s} [{status}]")

    out = os.path.join(DATA_DIR, "dataset_info.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
