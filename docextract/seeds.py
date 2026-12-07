"""Seed-variance study for the CPU systems: regenerate data, retrain the CRF and re-score for each seed.

Bootstrap CIs in the main report capture test-set sampling noise only; this adds data-generation + training-seed
variance (mean +- std over seeds). The CRF hyper-parameters are fixed to the val-selected ones (the grid was flat).
For LoRA, run `python -m docextract.llm.train_lora --seed K` for K in 0 1 2 (see the notebook) and report the same.

    python -m docextract.seeds --seeds 1234 1 2 3 4 --out results/seeds.md
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from .baselines import rules
from .baselines.crf import CRFExtractor
from .evaluate import score
from .metrics import aggregate
from .schema import coerce
from .synth import build_all, load

SETS = ["test_id_n02", "test_id_n05", "test_ood_layout_n02", "test_ood_lang_n02", "test_ood_rate_n02",
        "test_ood_rounding_n02", "test_struct_n02"]


def run_seed(seed: int, n_train=3000, n_test=300, n_ood=200):
    out = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        build_all(d, n_train=n_train, n_val=100, n_test=n_test, n_ood=n_ood, seed=seed)
        crf = CRFExtractor(0.01, 0.01, 100).fit(load(d / "train.jsonl"))
        systems = {"crf": lambda t: coerce(crf.predict(t)[0]), "rules": lambda t: coerce(rules.predict(t)),
                   "rules-ext": lambda t: coerce(rules.predict(t, extended=True))}
        for ts in SETS:
            docs = load(d / f"{ts}.jsonl")
            for name, fn in systems.items():
                preds = {x["id"]: {"pred": fn(x["text"])} for x in docs}
                for tag, rep in (("raw", False), ("repair", True)):
                    a = aggregate(score(preds, docs, use_repair=rep))
                    out[(name, ts, tag)] = (a["doc_em"], a["field_em_macro"], a["item_f1_strict"])
    return out


def cached_seed(seed, cache_dir):
    f = Path(cache_dir) / f"seed_{seed}.json"
    if f.exists():
        return {tuple(k.split("|")): tuple(v) for k, v in json.loads(f.read_text()).items()}
    res = run_seed(seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"|".join(k): list(v) for k, v in res.items()}))
    return res


def main(seeds, out_path, cache_dir="results/_seeds"):
    runs = []
    for s in seeds:
        print("seed", s, flush=True)
        runs.append(cached_seed(s, cache_dir))
    md = [f"# Seed variance (CPU systems), {len(seeds)} seeds: {seeds}\n",
          "Each seed regenerates all data, retrains the CRF and re-scores. mean +- std over seeds, in %. "
          "n_train=3000, n_test=300, n_ood=200 per seed (smaller than the main run, so means differ slightly).\n",
          "| test set | system | post-proc | doc EM | field EM (macro) | item F1 (strict) |", "|---|---|---|---|---|---|"]
    summary = {}
    for ts in SETS:
        for name in ("crf", "rules", "rules-ext"):
            for tag in ("raw", "repair"):
                v = np.array([r[(name, ts, tag)] for r in runs]) * 100
                m, sd = v.mean(0), v.std(0, ddof=1) if len(runs) > 1 else np.zeros(3)
                summary[f"{ts}|{name}|{tag}"] = {"mean": m.tolist(), "std": sd.tolist()}
                md.append(f"| {ts} | {name} | {tag} | " + " | ".join(f"{m[i]:.1f} +- {sd[i]:.1f}" for i in range(3)) + " |")
    Path(out_path).write_text("\n".join(md) + "\n")
    Path(out_path).with_suffix(".json").write_text(json.dumps({"seeds": seeds, "summary": summary}, indent=2))
    print("\n".join(md[:12]))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/seeds.md")
    a = ap.parse_args()
    main(a.seeds, a.out)
