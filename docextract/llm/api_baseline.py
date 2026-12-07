"""Prompted frontier-LLM baseline (no fine-tuning) through the Anthropic API, scored by the same evaluator.

This is the baseline a company would try first. A LoRA-tuned 0.5B/1.5B model only earns its place if it beats or
matches this at lower cost/latency, so the report prints ms/doc next to accuracy and the predictions file stores token
counts for a cost estimate. Needs ANTHROPIC_API_KEY. Same prompt, same JSON parser, same output format as infer.py:

    python -m docextract.llm.api_baseline --model claude-haiku-5-5 --name haiku-zeroshot \
        --testset test_id_n02 test_ood_layout_n02 --limit 200
    python -m docextract.llm.api_baseline --model claude-haiku-5-5 --name haiku-fewshot2 --shots 2 --testset ... --limit 200
    python -m docextract.llm.api_baseline --name haiku-sroie --fields vendor,date,total --testset sroie_test \
        --out results/preds_real
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..schema import coerce
from ..synth import load
from .prompt import build_messages, extract_json


def anthropic_call(model: str, max_tokens: int = 700):
    """Return call(messages) -> (text, tokens_in, tokens_out). Imported lazily so tests/CI need no SDK."""
    import anthropic

    client = anthropic.Anthropic()

    def call(messages):
        system = messages[0]["content"]
        r = client.messages.create(model=model, max_tokens=max_tokens, temperature=0, system=system, messages=messages[1:])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens

    return call


def run(docs, call, shots=None, fields=None, retries=3):
    recs = []
    for d in docs:
        msgs = build_messages(d["text"], shots, fields)
        t0, raw, tin, tout = time.perf_counter(), "", 0, 0
        for k in range(retries):
            try:
                raw, tin, tout = call(msgs)
                break
            except Exception as e:  # rate limits / transient errors: back off, never fabricate a prediction
                raw = f"ERROR: {e}"
                time.sleep(2 ** k)
        recs.append({"id": d["id"], "pred": coerce(extract_json(raw)), "confidence": None,
                     "latency_s": time.perf_counter() - t0, "raw": raw, "tokens_in": tin, "tokens_out": tout})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--testset", nargs="+", required=True)
    ap.add_argument("--out", default="results/preds")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--fields", default=None)
    a = ap.parse_args()
    fields = a.fields.split(",") if a.fields else None
    shots = load(Path(a.data) / ("train.jsonl" if not fields else "sroie_train.jsonl"))[: a.shots] if a.shots else None
    call = anthropic_call(a.model)
    for ts in a.testset:
        recs = run(load(Path(a.data) / f"{ts}.jsonl")[: a.limit], call, shots, fields)
        path = Path(a.out) / f"{a.name}__{ts}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        tin, tout = sum(r["tokens_in"] for r in recs), sum(r["tokens_out"] for r in recs)
        print(f"wrote {path}  ({len(recs)} docs, {tin} in-tokens, {tout} out-tokens)")


if __name__ == "__main__":
    main()
