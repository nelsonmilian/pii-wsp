"""Head-to-head comparison across ALL 55 Nemotron-PII entities on the full 20,000 sealed test docs."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from pipeline.eval_pii import DECODER_RULE, evaluate_model, load_nemotron_rows, print_summary
from pipeline.modernbert import ModernBertPiiModel
from pipeline.schema import CORE_PII_SET, NON_CORE_ENTITIES
from pipeline.verify_quantized_final import load_quantized_in_python


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"

    print("Loading 20,000 sealed test docs with ALL 55 Nemotron-PII entities...")
    texts, golds = load_nemotron_rows(
        test_pq, [(10000, 20000), (60000, 70000)], allowed_entities=None
    )
    total_spans = sum(len(g) for g in golds)
    print(f"Loaded {len(texts):,d} docs, {total_spans:,d} total gold spans across all 55 entities.")

    results = {}

    # 1. Reference ettin-17m (16.89M): as published (per-word argmax), and under the
    #    hand-written decoding rule the packages ship with.
    ref_m = ModernBertPiiModel.from_hf_safetensors(root / "models/ettin-17m", dtype=torch.float32)
    ref_tok = Tokenizer.from_file(str(root / "models/ettin-17m/tokenizer.json"))
    r_ref_plain = evaluate_model(ref_m, ref_tok, texts, golds, allowed_entities=None, dtype=torch.float32)
    print_summary("ALL 55 (20k) — ettin-17m Reference (16.89M), per-word argmax", r_ref_plain, show_worst=10)
    results["ettin_17m_ref"] = r_ref_plain
    r_ref = evaluate_model(
        ref_m, ref_tok, texts, golds, allowed_entities=None, dtype=torch.float32, decoder=DECODER_RULE
    )
    print_summary("ALL 55 (20k) — ettin-17m Reference (16.89M), decoding rule", r_ref, show_worst=10)
    results["ettin_17m_ref_decoding_rule"] = r_ref

    # 2-4. Quantized packages, as shipped (decoding rule) and with the rule switched off
    sizes = {"ettin_17m_ref": "33.0 MB"}
    for name, mdir in [
        ("lossless_9.06M_q8", root / "dist/model-lossless-9m"),
        ("flagship_6.93M_q8", root / "dist/model"),
        ("ultra_6.93M_q4emb_q8body", root / "dist/model-ultra-5mb"),
    ]:
        m, tok = load_quantized_in_python(mdir)
        res = evaluate_model(m, tok, texts, golds, allowed_entities=None, dtype=torch.float32)
        sizes[name] = f"{(mdir / 'model.safetensors').stat().st_size / (1024 * 1024):.2f} MB"
        print_summary(f"ALL 55 (20k) — {name} ({sizes[name]})", res, show_worst=10)
        results[name] = res
        results[f"{name}_per_word_argmax"] = evaluate_model(
            m, tok, texts, golds, allowed_entities=None, dtype=torch.float32, decoder={}
        )

    # Compact comparison + Core-35 vs Non-Core-20 split. Each row is compared with the
    # reference under the same decoder.
    for title, suffix_ref, suffix_pkg, base in [
        ("DECODING RULE", "_decoding_rule", "", r_ref),
        ("PER-WORD ARGMAX", "", "_per_word_argmax", r_ref_plain),
    ]:
        print(f"\n=== SUMMARY TABLE: ALL 55 ENTITIES ON FULL 20,000 SEALED TEST DOCS ({title}) ===")
        for k, label in [
            ("ettin_17m_ref", "ettin-17m (16.89M)"),
            ("lossless_9.06M_q8", "Lossless (9.06M Q8)"),
            ("flagship_6.93M_q8", "Flagship (6.93M Q8)"),
            ("ultra_6.93M_q4emb_q8body", "Ultra (6.93M Q4/Q8)"),
        ]:
            d = results[k + (suffix_ref if k == "ettin_17m_ref" else suffix_pkg)]
            df1 = 100 * (d["micro_f1"] - base["micro_f1"])
            pe = d["per_entity"]
            core_macro = sum(pe[e]["f1"] for e in CORE_PII_SET if e in pe) / len(CORE_PII_SET)
            noncore_macro = sum(pe[e]["f1"] for e in NON_CORE_ENTITIES if e in pe) / len(NON_CORE_ENTITIES)
            print(
                f"  {label:25s} | {sizes[k]:7s} | Micro F1={100*d['micro_f1']:6.2f}% ({df1:+.2f}%) | "
                f"P={100*d['micro_precision']:6.2f}% | R={100*d['micro_recall']:6.2f}% | "
                f"Macro55={100*d['macro_f1']:6.2f}% (Core35={100*core_macro:6.2f}%, NonCore20={100*noncore_macro:6.2f}%) | "
                f"Char={100*d['char_redaction_f1']:6.2f}%"
            )

    # Biggest per-entity deltas on Non-Core 20 for Flagship 6.93M Q8 vs ettin-17m
    print("\n=== NON-CORE 20 ENTITIES: Flagship 6.93M Q8 vs ettin-17m (20k) ===")
    nc_rows = []
    for ent in sorted(NON_CORE_ENTITIES):
        rf = r_ref["per_entity"][ent]["f1"]
        qf = results["flagship_6.93M_q8"]["per_entity"][ent]["f1"]
        l9f = results["lossless_9.06M_q8"]["per_entity"][ent]["f1"]
        sup = r_ref["per_entity"][ent]["support"]
        nc_rows.append((100 * (qf - rf), ent, 100 * rf, 100 * l9f, 100 * qf, sup))
    nc_rows.sort()
    for delta, ent, rf, l9f, qf, sup in nc_rows:
        print(f"  {ent:24s} ref={rf:6.2f}%  9.06M_q8={l9f:6.2f}%  6.93M_q8={qf:6.2f}%  delta(6.93M)={delta:+6.2f}%  (sup={sup:5d})")

    out = root / "artifacts/final_all55_20k_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")
