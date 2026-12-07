"""Regression tests: verifier rate prior, rules item parsing, structural noise, API baseline."""
import inspect
import json
import random

from docextract import validate
from docextract.baselines import rules
from docextract.llm.api_baseline import run as api_run
from docextract.llm.prompt import build_messages, target_json
from docextract.noise import apply_structural
from docextract.synth import OOD_RATES, TRAIN_RATES, build_split
from docextract.validate import fit_rate_prior, repair


def test_verifier_has_no_hardcoded_generator_prior():
    assert not hasattr(validate, "STD_RATES")  # no hard-coded generator prior
    assert inspect.signature(repair).parameters["rates"].default is None


def test_ood_rates_are_unseen_by_training_and_prior():
    assert all(min(abs(o - t) for t in TRAIN_RATES) >= 1.0 for o in OOD_RATES)
    docs = build_split("t", 40, 7, "test", [("invoice", "en")], [0.0], rates=OOD_RATES)
    assert {d["meta"]["rate"] for d in docs} <= set(OOD_RATES)
    prior = fit_rate_prior(build_split("tr", 300, 8, "train", [("invoice", "en")], [0.0]))
    assert set(prior) <= set(TRAIN_RATES) and len(prior) >= 5  # learned from data, never the unseen ones


def test_cash_rounding_is_damaged_by_strict_repair_but_not_with_tolerance():
    docs = build_split("t", 60, 9, "test", [("invoice", "en")], [0.0], cash_rounding=True)
    broke = fixed = 0
    for d in docs:
        g = d["gold"]
        if g["currency"] == "TND" or abs(round(g["subtotal"] + g["tax"], 2) - g["total"]) < 0.001:
            continue  # TND has 3 decimals (not rounded); or total happened to be exact already
        strict, _ = repair(g)
        tol, _ = repair(g, rounding_tol=0.03)
        broke += strict["total"] != g["total"]
        fixed += tol["total"] == g["total"]
    assert broke > 0 and fixed >= broke  # strict repair corrupts correct docs; the tolerant variant does not


def test_structural_noise_keeps_tokens_and_labels_when_not_dropping():
    lines = [[(f"w{i}", "O")] + [(f"v{i}", "total")] for i in range(40)]
    out = apply_structural(lines, random.Random(0), p_merge=0.3, p_drop=0.0, p_swap=0.3)
    assert sorted(t for ln in out for t in ln) == sorted(t for ln in lines for t in ln)
    assert len(out) < len(lines)  # merges happened
    dropped = apply_structural(lines, random.Random(1), p_merge=0.0, p_drop=0.5, p_swap=0.0)
    assert len(dropped) < len(lines)


def test_rules_ext_resolves_space_grouped_thousands_with_arithmetic():
    it = rules._item_arith("UPS 1500VA 8 188,23 1 505,84")
    assert (it["qty"], it["unit_price"], it["amount"]) == (8.0, 188.23, 1505.84)
    it = rules._item_arith("Badge Holder | 2 | 1.387,423 | 2.774,846")
    assert (it["qty"], it["amount"]) == (2.0, 2774.846)
    assert rules._item_arith("Total 12 345") is None


def test_rules_ext_does_not_turn_header_lines_into_items():
    text = "Acme Ltd\nInvoice No: 9122433\nDate d'émission 2026-04-25 18:15\nFacture N° 2023/8288 | Date 23/04/2024\n" \
           "Mouse 2 10.00 20.00\nSubtotal: 20.00\nTax (0%): 0.00\nTotal: 20.00 EUR"
    items = rules.predict(text, extended=True)["items"]
    assert [i["description"] for i in items] == ["Mouse"]


def test_prompt_field_subset_mode_for_partial_labels():
    gold = {"vendor": "ACME", "date": "2020-01-02", "total": 5.0}  # SROIE-style: no items key
    assert json.loads(target_json(gold, ["vendor", "date", "total"])) == gold
    sys_msg = build_messages("x", fields=["vendor", "date", "total"])[0]["content"]
    assert "invoice_number" not in sys_msg and '"total": number' in sys_msg


def test_api_baseline_runs_with_stub_client_and_records_tokens():
    docs = build_split("t", 5, 3, "test", [("receipt", "en")], [0.0])
    by_text = {d["text"]: d for d in docs}

    def call(msgs):
        d = by_text[msgs[-1]["content"].split("OCR text:\n", 1)[1]]
        return "```json\n" + json.dumps(d["gold"]) + "\n```", 123, 45

    recs = api_run(docs, call)
    assert all(r["pred"]["total"] == d["gold"]["total"] for r, d in zip(recs, docs))
    assert recs[0]["tokens_in"] == 123 and recs[0]["tokens_out"] == 45

    def failing(msgs):
        raise RuntimeError("boom")

    bad = api_run(docs[:1], failing, retries=1)
    assert bad[0]["pred"] is None  # failures are scored as failures, never invented
