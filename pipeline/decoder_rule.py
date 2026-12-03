"""Choose the two numbers of the hand-written decoding rule and check that they generalise.

The rule (`glued_transition_scores` in `pipeline/eval_pii.py`) labels a whitespace-free run of words
together: staying in one entity type across a boundary with no character in between earns a
bonus, switching entity type there costs a penalty. Nothing is trained; the two numbers are
picked from a small grid.

1. Selection: the grid is scored on the 5,000-row train probe with the flagship package.
2. Confirmation: the chosen pair is compared with plain per-word argmax on the unseen dev
   slice, for every package and for the uncompressed reference. Besides the scores, it counts
   the gold characters the rule newly covers and the ones it newly exposes, because the rule
   can also talk the decoder out of a weak detection.

3. Control: the same selection procedure applied to a direct edit of the network's own
   weights, a shift of the classifier's `O` bias (the precision/recall knob). It does not
   help, which is why the rule lives in the decoder and not in the network.

The sealed test rows are not read. `DECODER_RULE` in `pipeline/eval_pii.py` must equal the pair
selected here; `pipeline/export_models.py` writes it into each package's `config.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from pipeline.eval_pii import (
    DECODER_RULE,
    decode_word_logits_to_spans,
    evaluate_model,
    glued_transition_scores,
    iter_token_logits,
    load_nemotron_rows,
    predict_spans,
    score_spans,
)
from pipeline.modernbert import ModernBertPiiModel
from pipeline.schema import CORE_PII_SET
from pipeline.verify_quantized_final import load_quantized_in_python

BONUSES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
PENALTIES = (0.0, 1.0, 2.0, 4.0, 8.0)
O_BIAS_SHIFTS = (-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5)
REPORT_KEYS = (
    "micro_f1",
    "micro_precision",
    "micro_recall",
    "char_redaction_recall",
    "char_redaction_precision",
    "tp",
    "fp",
    "fn",
)


def char_mask(text: str, spans) -> bytearray:
    mask = bytearray(len(text))
    for start, end in spans:
        mask[start:end] = b"\x01" * (end - start)
    return mask


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    train_pq = root / "data/nemotron-pii/data/train-00000-of-00001.parquet"
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=== 1. SELECTION ON THE TRAIN PROBE (flagship package, 5,000 docs) ===")
    texts, golds = load_nemotron_rows(train_pq, [(45000, 47500), (95000, 97500)], allowed_entities=CORE_PII_SET)
    model, tok = load_quantized_in_python(root / "dist/model")
    id2label = model.cfg.id2label
    grid = [None] + [
        {"glued_same_type_bonus": b, "glued_type_switch_penalty": p} for b in BONUSES for p in PENALTIES
    ]
    tables = [glued_transition_scores(id2label, g) for g in grid]
    preds = [[[] for _ in texts] for _ in grid]
    for idx, matches, wids, logits in iter_token_logits(model, tok, texts, device=device, dtype=torch.float32):
        for gi, table in enumerate(tables):
            preds[gi][idx] = decode_word_logits_to_spans(
                texts[idx], matches, wids, logits, id2label, allowed_entities=CORE_PII_SET, glued_transitions=table
            )
    probe = []
    for g, p in zip(grid, preds):
        s = score_spans(texts, p, golds)
        probe.append({"decoder": g, **{k: s[k] for k in REPORT_KEYS}})

    def line(r):
        d = r["decoder"]
        name = "per-word argmax" if d is None else f"bonus={d['glued_same_type_bonus']:g} penalty={d['glued_type_switch_penalty']:g}"
        return (
            f"  {name:24s} F1={100*r['micro_f1']:.2f}% (P={100*r['micro_precision']:.2f}%, R={100*r['micro_recall']:.2f}%) "
            f"tp/fp/fn={r['tp']}/{r['fp']}/{r['fn']} | char recall={100*r['char_redaction_recall']:.3f}% "
            f"char precision={100*r['char_redaction_precision']:.3f}%"
        )

    # Highest exact-span F1; ties go to the higher char-level recall, then to the smaller numbers.
    ranked = sorted(
        probe[1:],
        key=lambda r: (
            -r["micro_f1"],
            -r["char_redaction_recall"],
            r["decoder"]["glued_same_type_bonus"],
            r["decoder"]["glued_type_switch_penalty"],
        ),
    )
    print(line(probe[0]))
    for r in ranked[:8]:
        print(line(r))
    chosen = ranked[0]["decoder"]
    print(f"\n  selected: {chosen}")
    assert chosen == DECODER_RULE, f"DECODER_RULE in pipeline/eval_pii.py is {DECODER_RULE}, the probe selects {chosen}"

    print("\n=== 2. CONFIRMATION ON THE UNSEEN DEV SLICE (5,000 docs, float32) ===")
    dev_texts, dev_gold = load_nemotron_rows(test_pq, [(0, 2500), (50000, 52500)], allowed_entities=CORE_PII_SET)
    ref = ModernBertPiiModel.from_hf_safetensors(root / "models/ettin-17m", dtype=torch.float32)
    ref_tok = Tokenizer.from_file(str(root / "models/ettin-17m/tokenizer.json"))
    dev = {}
    for name, (m, t) in [
        ("reference_16.89M", (ref, ref_tok)),
        ("lossless_9.06M_q8", load_quantized_in_python(root / "dist/model-lossless-9m")),
        ("flagship_6.93M_q8", load_quantized_in_python(root / "dist/model")),
        ("ultra_6.93M_q4emb_q8body", load_quantized_in_python(root / "dist/model-ultra-5mb")),
    ]:
        plain = predict_spans(m, t, dev_texts, device=device, dtype=torch.float32, decoder={})
        ruled = predict_spans(m, t, dev_texts, device=device, dtype=torch.float32, decoder=chosen)
        a, b = score_spans(dev_texts, plain, dev_gold), score_spans(dev_texts, ruled, dev_gold)
        newly_covered = newly_exposed = 0
        for text, gold, p, r in zip(dev_texts, dev_gold, plain, ruled):
            g = char_mask(text, [(s, e) for s, e, _ in gold])
            before = char_mask(text, [(sp.start, sp.end) for sp in p])
            after = char_mask(text, [(sp.start, sp.end) for sp in r])
            newly_covered += sum(1 for x, y, z in zip(g, before, after) if x and z and not y)
            newly_exposed += sum(1 for x, y, z in zip(g, before, after) if x and y and not z)
        dev[name] = {
            "per_word_argmax": {k: a[k] for k in REPORT_KEYS},
            "decoding_rule": {k: b[k] for k in REPORT_KEYS},
            "gold_chars_newly_covered": newly_covered,
            "gold_chars_newly_exposed": newly_exposed,
        }
        print(
            f"  {name:26s} F1 {100*a['micro_f1']:.2f}% -> {100*b['micro_f1']:.2f}% ({100*(b['micro_f1']-a['micro_f1']):+.2f}) | "
            f"char recall {100*a['char_redaction_recall']:.3f}% -> {100*b['char_redaction_recall']:.3f}% | "
            f"char precision {100*a['char_redaction_precision']:.3f}% -> {100*b['char_redaction_precision']:.3f}% | "
            f"gold chars newly covered {newly_covered}, newly exposed {newly_exposed}"
        )

    print("\n=== 3. CONTROL: SHIFTING THE CLASSIFIER'S `O` BIAS (flagship package, per-word argmax) ===")
    o_id = next(k for k, v in id2label.items() if v == "O")
    bias = model.classifier.bias.data
    original = bias[o_id].item()

    def with_shift(shift, t, g):
        bias[o_id] = original + shift
        r = evaluate_model(model, tok, t, g, device=device, dtype=torch.float32, decoder={})
        bias[o_id] = original
        return {"o_bias_shift": shift, **{k: r[k] for k in REPORT_KEYS}}

    def bias_line(where, r):
        return (
            f"  {where:5s} shift={r['o_bias_shift']:+.2f}  F1={100*r['micro_f1']:.2f}% "
            f"(P={100*r['micro_precision']:.2f}%, R={100*r['micro_recall']:.2f}%) | "
            f"char recall={100*r['char_redaction_recall']:.3f}%"
        )

    bias_probe = [with_shift(sh, texts, golds) for sh in (0.0, *O_BIAS_SHIFTS)]
    for r in bias_probe:
        print(bias_line("probe", r))
    best_shift = max(bias_probe[1:], key=lambda r: r["micro_f1"])["o_bias_shift"]
    bias_dev = [with_shift(sh, dev_texts, dev_gold) for sh in (0.0, best_shift)]
    for r in bias_dev:
        print(bias_line("dev", r))
    rule_gain = dev["flagship_6.93M_q8"]["decoding_rule"]["micro_f1"] - dev["flagship_6.93M_q8"]["per_word_argmax"]["micro_f1"]
    print(
        f"  best bias shift on dev: {100*(bias_dev[1]['micro_f1']-bias_dev[0]['micro_f1']):+.2f} F1 | "
        f"decoding rule on dev: {100*rule_gain:+.2f} F1"
    )

    with open(root / "artifacts/decoder_rule.json", "w") as f:
        json.dump(
            {
                "selected": chosen,
                "train_probe_grid": probe,
                "dev_unseen": dev,
                "control_o_bias_shift": {"train_probe": bias_probe, "dev_unseen": bias_dev},
            },
            f,
            indent=2,
        )
    print("\nSaved artifacts/decoder_rule.json")
