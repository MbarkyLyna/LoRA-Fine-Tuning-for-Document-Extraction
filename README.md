# docextract: benchmark-first LoRA fine-tuning for structured document extraction

Turns noisy OCR text of invoices and receipts into validated JSON, with every design choice measured against the same evaluator.

<sub><i>LoRA results are being recorded and will be added shortly.</i></sub>

## Highlights

| finding | evidence |
|---|---|
| **Synthetic results do not predict real-data performance.** A CRF trained only on synthetic invoices reaches 30.4% macro field-EM on real SROIE receipts, versus 78.6% for the same CRF trained on real receipts (total-EM 15.1% vs 76.2%). | real-data table below |
| **Marginal-fallback decoding for the CRF.** Fields with no Viterbi-tagged token fall back to the highest-marginal token: SROIE total-EM 52.4% to 76.2%, unseen-layout field-EM 53.3% to 78.3%, 0.0% hallucination. | `docextract/baselines/crf.py` |
| **Arithmetic repair improves money fields without a hand-set prior.** CRF doc-EM at 2% noise: 33.2 to 55.4 with no VAT-rate prior (55.6 with a train-fitted one). | repair ablation table |
| **Repair is tolerance-aware.** On cash-rounded totals (49% of the 126 SROIE test receipts carry a rounding line), strict repair drops CRF total-EM from 92.0 to 56.0; a 0.03 tolerance restores 91.0 while keeping most of the in-distribution gain. | repair ablation table |
| **Abstention is most useful on arithmetic-checkable fields.** Model x validator confidence gives 95.2% coverage on the money fields at 2% noise (error rate 7.4% without abstention). | selective-prediction table |
| **Parsing fixes matter as much as model choice.** The extended regex baseline `rules-ext` reaches 99.2% doc-EM at 0% noise (v1: 62.8%) after fixing space-grouped thousands and header/date lines parsed as items. | `docs/LIMITATIONS.md` |
| **Seed variance is small relative to system gaps** except where metrics sit near 0 or 100. | `results/seeds.md` |

## Systems compared

| system | what it is | runs where |
|---|---|---|
| `rules` | hand-written regex baseline (EN/FR/DE), v1 | CPU, 0.3 ms/doc |
| `rules-ext` | v2.1: next-line values, arithmetic-checked item parsing | CPU, 0.3 ms/doc |
| `crf` | token-level CRF tagger, calibrated marginals, marginal-fallback decoding | CPU, ~3 ms/doc |
| `<model>-fewshot` / `<model>-lora-*` | Qwen2.5-Instruct base (few-shot) vs. the same model + LoRA adapter (0.5B default, 1.5B supported) | free Colab/Kaggle T4 |
| `<api-model>-zeroshot` | prompted frontier LLM through the API, same prompt/parser/evaluator | API |
| `+repair` | arithmetic verifier + deterministic repair on any system's output (optional learned rate prior, optional rounding tolerance) | CPU |

## Evidence status

* **Measured (CPU, reproducible with `make all`, ~5 min):** synthetic benchmark (ID at 0/1/2/5% noise; unseen layout; unseen language; unseen VAT rates; cash-rounded totals; structural noise), rules v1 + v2.1, CRF, repair ablation, selective prediction, 5-seed variance study.
* **Measured on real data:** public SROIE receipts (vendor, date, total; held-out n=126; human-transcribed OCR lines) via `make real`.
* **LLM arm (LoRA fine-tuning, few-shot base, API baseline):** training, inference and evaluation code with a 60-second smoke test (`scripts/smoke_test_llm.py`) and a one-click Colab notebook. Results are produced on GPU and are reported in a separate results table once run.
* **Scope extensions:** real line items and subtotal/tax (e.g. CORD), real OCR noise, layout/bounding boxes, layout-aware models (LayoutLMv3 / Donut).

## Pipeline

```mermaid
flowchart LR
  G[synth.py<br/>3 layouts x EN/FR/DE<br/>char + structural OCR noise] --> T[train / val]
  G --> TI[test: in-distribution<br/>disjoint vocabulary]
  G --> TO[test: unseen layout E, unseen language ES,<br/>unseen VAT rates, cash-rounded totals,<br/>structural noise]
  S[SROIE real receipts] --> RT[real test n=126]
  T --> R[rules] & C[CRF] & L[LoRA fine-tune<br/>Qwen2.5-Instruct] & A[API LLM prompted]
  R & C & L & A --> P[predictions.jsonl]
  P --> V[verifier + repair<br/>arithmetic invariants]
  V --> E[one evaluator<br/>field EM, item F1, ANLS, CIs,<br/>risk-coverage]
```

Scope: training uses 3 layouts (invoice, receipt, compact) in EN/FR/DE (8 layout-language combinations). Held out: 1 layout (E), 1 language (ES), unseen VAT rates, cash-rounded totals, structural noise.

## Quick start

```bash
pip install -e ".[dev]"
make all            # tests, data generation, CPU benchmark, report (~5 min on 1 CPU)
make real           # downloads SROIE text/labels (a few MB) and runs the real-data evaluation
make seeds          # 5-seed variance study (~4 min)
```

## LLM arm (free Colab T4)

```bash
pip install -e ".[llm]"
python scripts/smoke_test_llm.py          # ~1 min, no downloads: validates the training/inference stack
bash scripts/run_llm_benchmark.sh         # few-shot base -> LoRA -> evaluate -> report   (MODEL=Qwen/Qwen2.5-1.5B-Instruct NAME=qwen15b ...)
bash scripts/sweep_lora.sh                # optional rank x target-module sweep

# Fine-tune on real receipts (optionally mixed with synthetic) and evaluate on the SROIE test split
python -m docextract.llm.train_lora --train-file sroie_lora_train.jsonl --val-file sroie_lora_val.jsonl \
    --fields vendor,date,total --out runs/sroie-lora      # val is carved from train; sroie_test stays untouched
python -m docextract.llm.infer --adapter runs/sroie-lora --fields vendor,date,total --name qwen05b-sroie-lora \
    --testset sroie_test --out results/preds_real && python -m docextract.real_sroie --evaluate

# Prompted frontier-LLM baseline
ANTHROPIC_API_KEY=... python -m docextract.llm.api_baseline --name haiku-zeroshot --testset test_id_n02 --limit 200
```

`notebooks/colab_lora_benchmark.ipynb` runs the full flow. Multi-seed LoRA runs use `--seed 0`, `--seed 1`, `--seed 2` and report mean +- std.

## Design decisions

1. **Splits stress generalisation.** Test vendors/products are vocabulary-disjoint from train; extra test sets use an unseen layout, an unseen language, unseen VAT rates, cash-rounded totals and structural noise.
2. **One evaluator for every system**: normalised field exact-match, ANLS, Hungarian-matched line-item F1, hallucination rate on legitimately-null fields, JSON validity, bootstrap 95% CIs, plus multi-seed mean +- std.
3. **Hyper-parameters chosen on validation only** (CRF regularisation grid and confidence variant: `results/baseline_selection.json`).
4. **Verifier/repair is an ablation**: raw vs +repair vs +learned-prior vs +rounding-tolerance, including a set of correct-but-unusual documents.
5. **Selective prediction** (risk-coverage) reported for critical fields and for arithmetic-checkable money fields.
6. **LoRA choices are sweepable and logged**: rank, target modules, QLoRA flag, trainable-parameter count, wall time, peak GPU memory.

## Real-data evaluation: SROIE receipts

Real receipts print labels and values in separate OCR boxes, so same-line rules collapse; `crf-synth` shows the transfer gap of a model trained only on synthetic data. Weak token labels for `crf-sroie` are derived by matching gold strings back into the text (coverage on train: vendor 68%, date 98%, total 100%). 62 of the 126 test receipts carry a cash-rounding line.

<!-- REAL:START -->
Fields available in SROIE: vendor (company), date, total. Exact match after the same normalisation as the synthetic benchmark; 95% bootstrap CI in brackets. `all3` = all three fields right.

| system | vendor EM | date EM | total EM | all3 | field EM (macro) |
|---|---|---|---|---|---|
| crf-sroie | 64.3 [56-72] | 95.2 [91-98] | 76.2 [68-83] | 49.2 [40-59] | 78.6 |
| crf-synth | 6.3 [2-11] | 69.8 [62-78] | 15.1 [9-21] | 0.8 [0-2] | 30.4 |
| rules-ext | 72.2 [64-79] | 97.6 [94-100] | 61.1 [52-70] | 40.5 [32-49] | 77.0 |
| rules | 50.0 [40-59] | 59.5 [51-68] | 4.8 [2-9] | 4.8 [2-9] | 38.1 |
<!-- REAL:END -->

Note: `rules-ext` was developed with sight of the unseen-layout and unseen-language sets, so its scores on those sets are not held-out; the in-distribution and SROIE results are.

## Synthetic benchmark

<!-- RESULTS:START -->


Every system is scored by the same code on the same files. 'repair' = arithmetic verifier/repair layer applied to that system's raw output. Doc EM = all 7 scalar fields and all line items exactly right (very strict; also see field EM). 95% bootstrap CI in brackets for doc EM.


## ID, 0% noise (n=500)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 100.0 [100.0-100.0] | 100.0 | 100.0 | 0.0 | 100.0 | 2.3 |
| crf | +repair | 100.0 [100.0-100.0] | 100.0 | 100.0 | 0.0 | 100.0 | - |
| rules | raw | 62.8 [58.8-66.8] | 100.0 | 91.6 | 0.0 | 100.0 | 0.3 |
| rules | +repair | 62.8 [58.8-66.8] | 100.0 | 91.6 | 0.0 | 100.0 | - |
| rules-ext | raw | 99.2 [98.2-100.0] | 100.0 | 99.9 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 99.2 [98.2-100.0] | 100.0 | 99.9 | 0.0 | 100.0 | - |

## ID, 1% noise (n=500)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 54.0 [49.8-58.8] | 94.7 | 94.1 | 0.0 | 100.0 | 2.4 |
| crf | +repair | 69.2 [65.6-73.4] | 95.1 | 98.8 | 0.0 | 100.0 | - |
| rules | raw | 25.4 [21.8-29.2] | 91.1 | 83.4 | 0.0 | 100.0 | 0.3 |
| rules | +repair | 31.2 [27.2-35.0] | 92.0 | 84.8 | 0.0 | 100.0 | - |
| rules-ext | raw | 38.4 [34.0-42.8] | 91.1 | 91.8 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 47.6 [43.2-52.0] | 92.2 | 94.3 | 0.0 | 100.0 | - |

## ID, 2% noise (n=500)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 33.2 [29.2-37.4] | 91.3 | 88.3 | 0.0 | 100.0 | 2.6 |
| crf | +repair | 55.4 [51.0-59.6] | 92.5 | 96.6 | 0.0 | 100.0 | - |
| rules | raw | 9.6 [7.0-12.2] | 85.1 | 76.5 | 0.0 | 100.0 | 0.4 |
| rules | +repair | 16.8 [13.6-20.2] | 86.7 | 78.9 | 0.0 | 100.0 | - |
| rules-ext | raw | 13.8 [10.6-17.0] | 85.1 | 83.5 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 23.4 [19.4-27.2] | 86.9 | 87.2 | 0.0 | 100.0 | - |

## ID, 5% noise (n=500)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 4.6 [2.8-6.4] | 78.9 | 73.2 | 0.0 | 100.0 | 2.3 |
| crf | +repair | 18.4 [15.2-21.8] | 80.7 | 85.9 | 0.0 | 100.0 | - |
| rules | raw | 0.4 [0.0-1.0] | 62.7 | 57.2 | 0.0 | 100.0 | 0.3 |
| rules | +repair | 1.4 [0.6-2.6] | 64.4 | 59.4 | 0.0 | 100.0 | - |
| rules-ext | raw | 1.0 [0.2-2.0] | 62.7 | 63.4 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 2.6 [1.4-4.0] | 64.7 | 66.6 | 0.0 | 100.0 | - |

## OOD layout, 2% (n=300)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 0.0 [0.0-0.0] | 78.3 | 1.6 | 0.0 | 100.0 | 4.0 |
| crf | +repair | 4.3 [2.3-7.0] | 85.4 | 18.9 | 0.0 | 100.0 | - |
| rules | raw | 0.0 [0.0-0.0] | 60.5 | 0.0 | 0.0 | 100.0 | 0.3 |
| rules | +repair | 0.0 [0.0-0.0] | 60.5 | 0.0 | 0.0 | 100.0 | - |
| rules-ext | raw | 15.3 [11.3-19.3] | 83.7 | 81.5 | 0.0 | 100.0 | 0.3 |
| rules-ext | +repair | 24.7 [20.0-29.7] | 85.4 | 84.7 | 0.0 | 100.0 | - |

## OOD language (ES), 2% (n=300)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 10.3 [7.0-14.0] | 82.2 | 88.9 | 0.0 | 100.0 | 2.4 |
| crf | +repair | 19.0 [14.7-23.3] | 83.3 | 96.5 | 0.0 | 100.0 | - |
| rules | raw | 0.0 [0.0-0.0] | 53.7 | 70.8 | 0.0 | 100.0 | 0.3 |
| rules | +repair | 0.0 [0.0-0.0] | 58.1 | 71.8 | 0.0 | 100.0 | - |
| rules-ext | raw | 11.0 [7.7-14.7] | 82.0 | 83.8 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 21.0 [16.7-25.3] | 83.8 | 86.9 | 0.0 | 100.0 | - |

## OOD VAT rates (unseen), 2% (n=300)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 27.7 [22.7-32.3] | 90.0 | 87.5 | 0.0 | 100.0 | 2.3 |
| crf | +repair | 42.7 [36.7-48.0] | 91.0 | 94.4 | 0.0 | 100.0 | - |
| rules | raw | 6.3 [3.7-9.0] | 82.5 | 74.3 | 0.0 | 100.0 | 0.3 |
| rules | +repair | 13.0 [9.3-17.0] | 83.9 | 76.5 | 0.0 | 100.0 | - |
| rules-ext | raw | 9.7 [6.3-13.0] | 82.5 | 82.1 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 18.7 [14.7-23.3] | 83.9 | 85.3 | 0.0 | 100.0 | - |

## Cash-rounded totals, 2% (n=300)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 32.0 [27.0-37.7] | 90.0 | 87.8 | 0.0 | 100.0 | 2.8 |
| crf | +repair | 27.7 [23.0-32.7] | 85.3 | 95.6 | 0.0 | 100.0 | - |
| rules | raw | 7.7 [4.7-10.7] | 82.7 | 73.2 | 0.0 | 100.0 | 0.4 |
| rules | +repair | 6.0 [3.7-8.7] | 81.9 | 75.6 | 0.0 | 100.0 | - |
| rules-ext | raw | 11.3 [8.0-15.0] | 82.7 | 82.5 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 11.0 [8.0-14.3] | 81.5 | 86.0 | 0.0 | 100.0 | - |

## Structural noise (merged/dropped/swapped lines) + 2% char (n=300)

| system | post-proc | doc EM [95% CI] | field EM (macro) | item F1 (strict) | hallucination | JSON valid | ms/doc |
|---|---|---|---|---|---|---|---|
| crf | raw | 10.3 [7.0-14.0] | 82.3 | 75.6 | 0.0 | 100.0 | 3.2 |
| crf | +repair | 18.0 [14.0-22.7] | 83.0 | 80.2 | 0.0 | 100.0 | - |
| rules | raw | 2.3 [1.0-4.3] | 72.3 | 65.3 | 0.0 | 100.0 | 0.3 |
| rules | +repair | 5.0 [2.7-7.7] | 73.8 | 66.9 | 0.0 | 100.0 | - |
| rules-ext | raw | 4.3 [2.3-7.0] | 72.2 | 72.2 | 0.0 | 100.0 | 0.4 |
| rules-ext | +repair | 9.3 [6.3-12.7] | 73.8 | 74.3 | 0.0 | 100.0 | - |

## Per-field exact match, ID 2% noise (raw -> +repair)

| system | vendor | invoice_no | date | currency | subtotal | tax | total |
|---|---|---|---|---|---|---|---|
| crf | 81.4 -> 81.4 | 90.0 -> 90.0 | 90.8 -> 90.8 | 97.6 -> 97.6 | 93.4 -> 97.8 | 95.4 -> 95.4 | 90.2 -> 94.8 |
| rules | 80.8 -> 80.8 | 83.8 -> 83.8 | 86.8 -> 86.8 | 90.4 -> 90.4 | 82.8 -> 85.2 | 90.4 -> 92.4 | 80.8 -> 87.6 |
| rules-ext | 80.8 -> 80.8 | 83.8 -> 83.8 | 86.8 -> 86.8 | 90.4 -> 90.4 | 82.8 -> 86.2 | 90.4 -> 92.4 | 80.8 -> 88.0 |

## Repair-layer ablation: effect of the verifier across rate priors and unusual documents

`unseen VAT rates` tests whether gains hold when the rate prior is wrong; `cash-rounded totals` are correct documents whose total is not exactly subtotal+tax, which probes over-correction. money-OK = subtotal, tax and total all exact.

| test set | system | variant | doc EM | field EM (macro) | total EM | money-OK |
|---|---|---|---|---|---|---|
| ID, 2% noise | crf | raw | 33.2 | 91.3 | 90.2 | 80.6 |
| ID, 2% noise | crf | +repair (no prior) | 55.4 | 92.5 | 94.8 | 92.6 |
| ID, 2% noise | crf | +repair (prior fit on train: 7 rates) | 55.6 | 93.0 | 96.4 | 94.2 |
| ID, 2% noise | crf | +repair (rounding tol 0.03) | 55.0 | 92.5 | 94.8 | 91.2 |
| ID, 2% noise | rules | raw | 9.6 | 85.1 | 80.8 | 60.2 |
| ID, 2% noise | rules | +repair (no prior) | 16.8 | 86.7 | 87.6 | 73.0 |
| ID, 2% noise | rules | +repair (prior fit on train: 7 rates) | 17.0 | 86.9 | 88.4 | 73.8 |
| ID, 2% noise | rules | +repair (rounding tol 0.03) | 16.8 | 86.7 | 87.6 | 72.8 |
| ID, 2% noise | rules-ext | raw | 13.8 | 85.1 | 80.8 | 60.2 |
| ID, 2% noise | rules-ext | +repair (no prior) | 23.4 | 86.9 | 88.0 | 75.2 |
| ID, 2% noise | rules-ext | +repair (prior fit on train: 7 rates) | 23.8 | 87.3 | 89.4 | 76.6 |
| ID, 2% noise | rules-ext | +repair (rounding tol 0.03) | 23.4 | 86.9 | 88.0 | 74.6 |
| OOD VAT rates (unseen), 2% | crf | raw | 27.7 | 90.0 | 92.0 | 77.7 |
| OOD VAT rates (unseen), 2% | crf | +repair (no prior) | 42.7 | 91.0 | 93.0 | 88.3 |
| OOD VAT rates (unseen), 2% | crf | +repair (prior fit on train: 7 rates) | 42.7 | 91.0 | 93.0 | 88.3 |
| OOD VAT rates (unseen), 2% | crf | +repair (rounding tol 0.03) | 42.7 | 91.0 | 93.7 | 88.3 |
| OOD VAT rates (unseen), 2% | rules | raw | 6.3 | 82.5 | 81.0 | 53.0 |
| OOD VAT rates (unseen), 2% | rules | +repair (no prior) | 13.0 | 83.9 | 84.3 | 64.7 |
| OOD VAT rates (unseen), 2% | rules | +repair (prior fit on train: 7 rates) | 13.0 | 83.9 | 84.3 | 64.7 |
| OOD VAT rates (unseen), 2% | rules | +repair (rounding tol 0.03) | 13.0 | 83.9 | 84.3 | 64.7 |
| OOD VAT rates (unseen), 2% | rules-ext | raw | 9.7 | 82.5 | 81.0 | 53.0 |
| OOD VAT rates (unseen), 2% | rules-ext | +repair (no prior) | 18.7 | 83.9 | 84.0 | 66.0 |
| OOD VAT rates (unseen), 2% | rules-ext | +repair (prior fit on train: 7 rates) | 18.7 | 83.9 | 84.0 | 66.0 |
| OOD VAT rates (unseen), 2% | rules-ext | +repair (rounding tol 0.03) | 18.7 | 83.9 | 84.0 | 66.0 |
| Cash-rounded totals, 2% | crf | raw | 32.0 | 90.0 | 92.0 | 79.3 |
| Cash-rounded totals, 2% | crf | +repair (no prior) | 27.7 | 85.3 | 56.0 | 49.7 |
| Cash-rounded totals, 2% | crf | +repair (prior fit on train: 7 rates) | 28.0 | 85.9 | 58.3 | 51.0 |
| Cash-rounded totals, 2% | crf | +repair (rounding tol 0.03) | 47.0 | 90.2 | 91.0 | 83.3 |
| Cash-rounded totals, 2% | rules | raw | 7.7 | 82.7 | 76.7 | 52.0 |
| Cash-rounded totals, 2% | rules | +repair (no prior) | 6.0 | 81.9 | 68.0 | 48.0 |
| Cash-rounded totals, 2% | rules | +repair (prior fit on train: 7 rates) | 6.0 | 82.0 | 68.7 | 48.0 |
| Cash-rounded totals, 2% | rules | +repair (rounding tol 0.03) | 12.7 | 83.5 | 79.3 | 59.3 |
| Cash-rounded totals, 2% | rules-ext | raw | 11.3 | 82.7 | 76.7 | 52.0 |
| Cash-rounded totals, 2% | rules-ext | +repair (no prior) | 11.0 | 81.5 | 64.3 | 46.3 |
| Cash-rounded totals, 2% | rules-ext | +repair (prior fit on train: 7 rates) | 11.0 | 81.7 | 65.3 | 46.7 |
| Cash-rounded totals, 2% | rules-ext | +repair (rounding tol 0.03) | 18.7 | 83.7 | 79.3 | 61.0 |
| Structural noise (merged/dropped/swapped lines) + 2% char | crf | raw | 10.3 | 82.3 | 84.7 | 59.0 |
| Structural noise (merged/dropped/swapped lines) + 2% char | crf | +repair (no prior) | 18.0 | 83.0 | 86.7 | 68.0 |
| Structural noise (merged/dropped/swapped lines) + 2% char | crf | +repair (prior fit on train: 7 rates) | 19.0 | 83.9 | 89.7 | 71.0 |
| Structural noise (merged/dropped/swapped lines) + 2% char | crf | +repair (rounding tol 0.03) | 18.0 | 83.1 | 87.0 | 68.0 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules | raw | 2.3 | 72.3 | 65.7 | 40.7 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules | +repair (no prior) | 5.0 | 73.8 | 71.7 | 52.3 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules | +repair (prior fit on train: 7 rates) | 5.0 | 73.9 | 72.0 | 52.7 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules | +repair (rounding tol 0.03) | 5.0 | 73.8 | 71.7 | 52.0 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules-ext | raw | 4.3 | 72.2 | 65.7 | 40.7 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules-ext | +repair (no prior) | 9.3 | 73.8 | 71.7 | 53.7 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules-ext | +repair (prior fit on train: 7 rates) | 9.3 | 73.9 | 72.0 | 54.0 |
| Structural noise (merged/dropped/swapped lines) + 2% char | rules-ext | +repair (rounding tol 0.03) | 9.3 | 73.8 | 72.0 | 53.3 |

## Selective prediction: can the system know when it is wrong?

Two correctness definitions: *critical* = vendor, date, currency and total all exact; *money* = subtotal, tax and total all exact (the part arithmetic can verify). Predictions are repaired first. AURC = area under risk-coverage curve (lower is better); 'cov@5%' = share of documents that can be auto-processed while keeping error <= 5%. Random ordering has AURC = overall error rate.

| test set | correct = | system | confidence signal | AURC | cov@5% risk | cov@1% risk | error rate (no abstain) |
|---|---|---|---|---|---|---|---|
| ID, 2% noise | critical | crf | model only | 0.3184 | 0.6% | 0.6% | 31.4% |
| ID, 2% noise | critical | crf | validator only | 0.2256 | 0.0% | 0.0% | 31.4% |
| ID, 2% noise | critical | crf | model x validator | 0.2328 | 0.6% | 0.6% | 31.4% |
| ID, 2% noise | money | crf | model only | 0.0879 | 0.6% | 0.6% | 7.4% |
| ID, 2% noise | money | crf | validator only | 0.0472 | 93.2% | 0.0% | 7.4% |
| ID, 2% noise | money | crf | model x validator | 0.0663 | 95.2% | 0.6% | 7.4% |
| ID, 2% noise | critical | rules | validator only | 0.3237 | 0.0% | 0.0% | 44.6% |
| ID, 2% noise | critical | rules | model x validator | 0.3237 | 0.0% | 0.0% | 44.6% |
| ID, 2% noise | money | rules | validator only | 0.1632 | 0.0% | 0.0% | 27.0% |
| ID, 2% noise | money | rules | model x validator | 0.1632 | 0.0% | 0.0% | 27.0% |
| ID, 2% noise | critical | rules-ext | validator only | 0.3151 | 0.0% | 0.0% | 43.6% |
| ID, 2% noise | critical | rules-ext | model x validator | 0.3151 | 0.0% | 0.0% | 43.6% |
| ID, 2% noise | money | rules-ext | validator only | 0.1447 | 0.0% | 0.0% | 24.8% |
| ID, 2% noise | money | rules-ext | model x validator | 0.1447 | 0.0% | 0.0% | 24.8% |
| ID, 5% noise | critical | crf | model only | 0.5816 | 0.0% | 0.0% | 65.0% |
| ID, 5% noise | critical | crf | validator only | 0.5219 | 0.0% | 0.0% | 65.0% |
| ID, 5% noise | critical | crf | model x validator | 0.4858 | 0.0% | 0.0% | 65.0% |
| ID, 5% noise | money | crf | model only | 0.1802 | 0.6% | 0.6% | 21.4% |
| ID, 5% noise | money | crf | validator only | 0.0990 | 0.0% | 0.0% | 21.4% |
| ID, 5% noise | money | crf | model x validator | 0.0765 | 38.2% | 4.8% | 21.4% |
| ID, 5% noise | critical | rules | validator only | 0.6865 | 0.0% | 0.0% | 79.6% |
| ID, 5% noise | critical | rules | model x validator | 0.6865 | 0.0% | 0.0% | 79.6% |
| ID, 5% noise | money | rules | validator only | 0.4659 | 0.0% | 0.0% | 63.2% |
| ID, 5% noise | money | rules | model x validator | 0.4659 | 0.0% | 0.0% | 63.2% |
| ID, 5% noise | critical | rules-ext | validator only | 0.6913 | 0.0% | 0.0% | 79.4% |
| ID, 5% noise | critical | rules-ext | model x validator | 0.6913 | 0.0% | 0.0% | 79.4% |
| ID, 5% noise | money | rules-ext | validator only | 0.4151 | 0.0% | 0.0% | 60.8% |
| ID, 5% noise | money | rules-ext | model x validator | 0.4151 | 0.0% | 0.0% | 60.8% |
<!-- RESULTS:END -->

![noise](results/figures/noise_robustness.png)
![ood](results/figures/ood_generalisation.png)
![risk](results/figures/risk_coverage.png)

Seed variance (5 seeds, regenerated data + retrained CRF each time): [results/seeds.md](results/seeds.md).

## Repository layout

```
docextract/
  synth.py, noise.py        synthetic OCR documents with exact token + JSON gold labels; char + structural noise
  normalize.py, schema.py   shared parsing / typing used identically by all systems
  baselines/rules.py, crf.py
  llm/prompt.py             prompt (full schema or field subset) + robust JSON extraction (unit-tested, no torch needed)
  llm/train_lora.py         LoRA / QLoRA training loop (answer-only loss, fp16/bf16, logs cost, mixes datasets)
  llm/infer.py              greedy decoding, adapter merge, sequence confidence
  llm/api_baseline.py       prompted frontier-LLM baseline through the Anthropic API
  validate.py               arithmetic checks + repair (optional learned rate prior / rounding tolerance)
  real_sroie.py             real-receipt loader (weak labels) + evaluation
  seeds.py                  multi-seed variance study
  metrics.py, evaluate.py, report.py, bench.py
scripts/                    run_llm_benchmark.sh, sweep_lora.sh, smoke_test_llm.py, prepare_sroie.sh
notebooks/                  Colab T4 notebook
results/                    committed predictions, results.md, seeds.md, figures
tests/                      unit tests (data-quality gate, leakage / rounding / structural-noise / rules regression tests)
```

## Custom documents

`real_sroie.py` shows the pattern for new data: produce `{id, text, gold}` JSONL (OCR text from Tesseract/PaddleOCR plus annotations), with token labels optional for the CRF. The LLM scripts only need `id` and `text` at inference.

## License

MIT
