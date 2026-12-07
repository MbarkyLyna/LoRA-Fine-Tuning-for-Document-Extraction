# Scope and known limitations

## Scope

* **LLM arm.** LoRA/QLoRA training, inference and the API baseline are implemented in `docextract/llm/`; results are produced on a
  GPU (free Colab T4) with `notebooks/colab_lora_benchmark.ipynb` and will be added to `results/`. Prompt construction, JSON parsing,
  field-subset mode and API wiring are unit-tested without torch; `scripts/smoke_test_llm.py` exercises the torch path end to end
  on a tiny random model.
* **Text-only systems.** Every system sees OCR text lines only; layout-aware / vision models (LayoutLMv3, Donut) and bounding
  boxes are out of scope for this benchmark.
* **Real-data coverage.** SROIE annotates vendor, date and total only, so the arithmetic verifier and line-item metrics are
  evaluated on synthetic data. CORD (line items, subtotal/tax/total) is the natural next real-data benchmark.
* **OCR noise.** SROIE text is human-transcribed; synthetic noise is character-level plus line merge/drop/swap. Running
  Tesseract/PaddleOCR on rendered synthetic images would give a closer approximation of real OCR errors.

## Data

* **Synthetic vs real.** A CRF trained on synthetic data scores 30.4% macro field-EM on real SROIE receipts (15.1% total-EM)
  against 78.6% (76.2%) when trained on real receipts. In-distribution synthetic numbers (e.g. 100% at 0% noise) show the
  synthetic task is easy. The SROIE check is 126 Malaysian receipts, 3 fields, one language family: a sanity check rather than a
  real-world accuracy estimate.
* **Templates.** 3 training layouts (invoice, receipt, compact) x EN/FR/DE, one held-out layout (E), one held-out language (ES).
  Unseen VAT rates, cash-rounded totals and structural noise probe specific failure modes.
* **5% character noise** is a stress setting: a single corrupted digit breaks doc-level exact match, so field EM / item F1 are the
  more informative metrics there.
* **Dates.** Numeric dates are interpreted as DD/MM/YYYY throughout.

## Baselines

* `rules` (v1) covers EN/FR/DE layouts A-C. Its 62.8% doc-EM at 0% noise (despite 100% field-EM) comes from two generic parsing
  issues: space-grouped thousands ("8 188,23 1 505,84") are ambiguous in a regex, and date/invoice header lines with three or more
  numbers were parsed as line items.
* `rules-ext` (v2.1) resolves both (arithmetic-checked grouping: choose the reading where qty x unit == amount; skip header lines)
  and reaches 99.2% doc-EM at 0% noise. It was developed with sight of the held-out layout/language and tuned on the SROIE *train*
  split, so its out-of-distribution scores are not held-out; they show what manual rule maintenance buys.
* `crf` decoding falls back to the highest-marginal token when Viterbi tags none (threshold 0.2 for legitimately-nullable fields),
  which improved real-data total-EM from 52.4% to 76.2% and unseen-layout field-EM from 53.3% to 78.3% with 0.0% hallucination.
  The threshold was set a priori, not tuned on test. The SROIE CRF regularisation (c1=c2=0.05) is fixed rather than selected on a
  validation split.

## Verifier / repair layer

* **Rate prior.** `repair()` uses no VAT-rate prior by default; `fit_rate_prior(train)` learns an optional one. The prior adds about
  0.2 doc-EM points and 1.6 total-EM points for the CRF at 2% noise; the main gain (33.2 to 55.4 doc-EM) does not depend on it. The
  unseen-rate test set (`test_ood_rate_n02`) checks this continuously.
* **Unusual-but-correct documents.** Strict repair adjusts totals that are correct but not exactly subtotal+tax: on cash-rounded
  totals it lowers CRF total-EM from 92.0% to 56.0%. A rounding tolerance of 0.03 recovers 91.0% at a cost of 0.4 doc-EM points
  in-distribution. The tolerance matches the generator's rounding rule (nearest 0.05), so it should be validated on real
  subtotal/tax data. Discounts, per-line rounding and multi-rate VAT are not yet covered.
* Repair acts on money fields; vendor/date/invoice-number errors are outside its reach.

## Selective prediction

* For vendor + date + currency + total together, coverage at 5% risk is about 0% for every system: the confidence signals separate
  right from wrong well only for the money fields, which arithmetic can verify, and that relies on documents obeying exact
  arithmetic.
* Coverage-at-risk is sensitive near its threshold (a base-error shift from 5.8% to 7.4% moved CRF model-only coverage at 5% risk
  from 65% to 0.6%), so AURC is reported alongside cov@5%.

## Statistics

* Bootstrap CIs capture test-set sampling noise. `results/seeds.md` adds data-generation and CRF-training variance over 5 seeds
  (n_test=300, n_ood=200 per seed, so means differ slightly from the main run). LoRA seed variance comes from the notebook's 3 seeds
  per configuration.
* Several unseen-layout metrics sit near 0%, where variance across seeds is large relative to the mean (e.g. CRF item F1: 25 +- 19).
