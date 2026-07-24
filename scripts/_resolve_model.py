#!/usr/bin/env python
"""
_resolve_model.py - Single source of truth for which base model to use.

Tries the PRIMARY model (Qwen3.5-4B). If the current toolchain cannot load it
(transformers doesn't know the architecture, or LLaMA-Factory has no matching
chat template), it FALLS BACK to Qwen3-4B and prints a LOUD banner so the
fallback is impossible to miss in logs.

Shell usage (banner -> stderr, machine-readable result -> stdout):
    RESOLVED=$(python scripts/_resolve_model.py)   # "<model>\t<template>"
Python usage:
    from _resolve_model import resolve
    model_id, template, fell_back, reason = resolve()
"""
import sys

# ADP OpenHands SFT data is non-thinking (direct <function=...> actions, no
# <think> blocks), so we use the *_nothink templates.
PRIMARY = ("Qwen/Qwen3.5-4B", "qwen3_5_nothink")
FALLBACK = ("Qwen/Qwen3-4B-Instruct-2507", "qwen3_nothink")   # the Qwen3-4B fallback

BANNER = "!" * 76


def _available_templates():
    try:
        from llamafactory.data.template import TEMPLATES
        return set(TEMPLATES.keys())
    except Exception:
        return set()  # can't introspect -> don't block on template check


def _loadable(model_id):
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        return True, ""
    except Exception as e:
        return False, str(e).splitlines()[0] if str(e) else repr(e)


def resolve():
    """Return (model_id, template, fell_back, reason)."""
    templates = _available_templates()
    ok, err = _loadable(PRIMARY[0])
    template_ok = (not templates) or (PRIMARY[1] in templates)

    if ok and template_ok:
        return PRIMARY[0], PRIMARY[1], False, ""

    reasons = []
    if not ok:
        reasons.append(f"transformers cannot load {PRIMARY[0]} ({err})")
    if not template_ok:
        reasons.append(f"LLaMA-Factory has no '{PRIMARY[1]}' template for Qwen3.5")
    return FALLBACK[0], FALLBACK[1], True, "; ".join(reasons)


def announce(model_id, template, fell_back, reason):
    """Print a status line (OK) or a loud banner (fallback) to stderr."""
    if fell_back:
        print("\n".join([
            "", BANNER,
            "!!!  MODEL FALLBACK ACTIVATED",
            "!!!  Qwen3.5-4B could NOT be used on this toolchain.",
            f"!!!  Reason : {reason}",
            f"!!!  Now using FALLBACK base model : {model_id}",
            f"!!!  Template                      : {template}",
            "!!!  >>> This run's training / merge / inference all use Qwen3-4B, NOT Qwen3.5. <<<",
            BANNER, "",
        ]), file=sys.stderr)
    else:
        print(f">>> Model check OK: using PRIMARY {model_id} (template: {template})",
              file=sys.stderr)


if __name__ == "__main__":
    m, t, fb, r = resolve()
    announce(m, t, fb, r)
    print(f"{m}\t{t}")   # stdout: machine-readable for shell capture
