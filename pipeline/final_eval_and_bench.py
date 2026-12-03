"""Sealed final evaluation on 20,000 untouched Nemotron-PII test rows (10k US + 10k intl)
plus end-to-end Rust `pii-redact` CPU binary evaluation & latency profiling on 1,000 docs.

Evaluates on `test[10000:20000] + test[60000:70000]` (NEVER read prior to this script).
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Sequence, Tuple

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from pipeline.eval_pii import DECODER_RULE, evaluate_model, load_nemotron_rows, print_summary
from pipeline.modernbert import ModernBertPiiConfig, ModernBertPiiModel
from pipeline.schema import CORE_PII_SET


def load_package_for_eval(mdir: Path) -> Tuple[ModernBertPiiModel, Tokenizer]:
    cfg = ModernBertPiiConfig.from_hf_config(mdir / "config.json")
    model = ModernBertPiiModel(cfg)
    sd = load_file(str(mdir / "model.safetensors"))
    mapped = {k: v.to(torch.float32) if v.is_floating_point() else v for k, v in sd.items()}
    if cfg.exact_vocab_size > 0 and "embeddings.tok_remap" not in mapped:
        mapped["embeddings.tok_remap"] = torch.arange(cfg.vocab_size, dtype=torch.long)
    model.load_state_dict(mapped, strict=True)
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    return model, tok


def eval_rust_binary_on_subset(
    bin_path: Path,
    model_dir: Path,
    texts: list[str],
    golds: list[list[tuple[int, int, str]]],
    tmp_jsonl: Path,
    extra_args: Sequence[str] = (),
) -> dict:
    """Stream texts directly through the compiled Rust `pii-redact --batch-jsonl` CPU binary
    and score exact-span Micro/Macro/Char F1 + measure real-world CPU latency percentiles!
    """
    with open(tmp_jsonl, "w") as f:
        for txt in texts:
            f.write(json.dumps({"text": txt}) + "\n")

    t0 = time.time()
    proc = subprocess.run(
        [str(bin_path), "--model-dir", str(model_dir), "--batch-jsonl", str(tmp_jsonl), *extra_args],
        capture_output=True,
        text=True,
        check=True,
    )
    wall = time.time() - t0
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(texts), f"Expected {len(texts)} lines, got {len(lines)}"

    tp_e, fp_e, fn_e = Counter(), Counter(), Counter()
    gold_c = gold_cov = pred_c = 0
    latencies = []

    for txt, gold, ln in zip(texts, golds, lines):
        obj = json.loads(ln)
        latencies.append(float(obj["elapsed_ms"]))
        pset = {(sp["char_start"], sp["char_end"], sp["label"]) for sp in obj["spans"]}
        gset = set(gold)
        for item in pset & gset:
            tp_e[item[2]] += 1
        for item in pset - gset:
            fp_e[item[2]] += 1
        for item in gset - pset:
            fn_e[item[2]] += 1

        if gset or pset:
            gm = bytearray(len(txt))
            pm = bytearray(len(txt))
            for s, e, _ in gset:
                for c in range(s, min(e, len(txt))):
                    gm[c] = 1
            for s, e, _ in pset:
                for c in range(s, min(e, len(txt))):
                    pm[c] = 1
            gold_c += sum(gm)
            pred_c += sum(pm)
            gold_cov += sum(1 for a, b in zip(gm, pm) if a and b)

    tp, fp, fn = sum(tp_e.values()), sum(fp_e.values()), sum(fn_e.values())
    mp = tp / max(1, tp + fp)
    mr = tp / max(1, tp + fn)
    mf1 = 2 * mp * mr / max(1e-12, mp + mr)
    ents = sorted(set(tp_e) | set(fp_e) | set(fn_e))
    macro = sum(
        (2 * tp_e[e] / max(1, 2 * tp_e[e] + fp_e[e] + fn_e[e])) for e in ents
    ) / max(1, len(ents))
    cp = gold_cov / max(1, pred_c)
    cr = gold_cov / max(1, gold_c)
    cf1 = 2 * cp * cr / max(1e-12, cp + cr)

    latencies.sort()
    n = len(latencies)
    return {
        "num_docs": n,
        "wall_sec": wall,
        "docs_per_sec": n / wall,
        "mean_ms": sum(latencies) / n,
        "p50_ms": latencies[n // 2],
        "p90_ms": latencies[int(n * 0.90)],
        "p95_ms": latencies[int(n * 0.95)],
        "p99_ms": latencies[int(n * 0.99)],
        "micro_f1": mf1,
        "micro_precision": mp,
        "micro_recall": mr,
        "macro_f1": macro,
        "char_redaction_f1": cf1,
        "char_redaction_precision": cp,
        "char_redaction_recall": cr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"

    print("Loading SEALED final_test: 20,000 docs (test[10000:20000] US + test[60000:70000] intl)...")
    final_texts, final_gold = load_nemotron_rows(
        test_pq, [(10000, 20000), (60000, 70000)], allowed_entities=CORE_PII_SET
    )

    results = {}

    # 1. Reference uncompressed 16.89M ettin-17m: as published (per-word argmax), and under the
    #    hand-written decoding rule the packages ship with, so the packages are compared like for like.
    orig_model = ModernBertPiiModel.from_hf_safetensors(root / "models/ettin-17m", dtype=torch.bfloat16)
    orig_tok = Tokenizer.from_file(str(root / "models/ettin-17m/tokenizer.json"))
    r_orig = evaluate_model(orig_model, orig_tok, final_texts, final_gold, allowed_entities=CORE_PII_SET)
    print_summary("SEALED FINAL TEST — Reference ettin-17m (16.89M), per-word argmax", r_orig, show_worst=10)
    results["reference_16.89M"] = r_orig
    r_orig_rule = evaluate_model(
        orig_model, orig_tok, final_texts, final_gold, allowed_entities=CORE_PII_SET, decoder=DECODER_RULE
    )
    print_summary("SEALED FINAL TEST — Reference ettin-17m (16.89M), decoding rule", r_orig_rule, show_worst=10)
    results["reference_16.89M_decoding_rule"] = r_orig_rule

    # 2-3. The BF16 packages (before quantization), as shipped (decoding rule in their config)
    #      and with the rule switched off.
    for key, title, mdir in [
        ("lossless_9.06M_bf16", "Lossless BF16 (9.06M)", root / "dist/model-lossless-9m-bf16"),
        ("flagship_6.93M_bf16", "Flagship Hybrid BF16 (6.93M)", root / "dist/model-bf16"),
    ]:
        m, tok = load_package_for_eval(mdir)
        r = evaluate_model(m, tok, final_texts, final_gold, allowed_entities=CORE_PII_SET)
        print_summary(f"SEALED FINAL TEST — {title}, decoding rule", r, show_worst=10)
        results[key] = r
        r_plain = evaluate_model(m, tok, final_texts, final_gold, allowed_entities=CORE_PII_SET, decoder={})
        print_summary(f"SEALED FINAL TEST — {title}, per-word argmax", r_plain, show_worst=0)
        results[f"{key}_per_word_argmax"] = r_plain

    # 4. End-to-end Rust CPU binary verification on 1,000 balanced sealed test docs (500 US + 500 intl)
    sub_texts = final_texts[:500] + final_texts[10000:10500]
    sub_golds = final_gold[:500] + final_gold[10000:10500]
    print("\nRunning end-to-end compiled Rust `pii-redact` CPU binary on 1,000 sealed test docs...")
    rust_res_7m = eval_rust_binary_on_subset(
        root / "dist/pii-redact",
        root / "dist/model-bf16",
        sub_texts,
        sub_golds,
        root / "artifacts/sealed_1k.jsonl",
    )
    print(
        f"  [RUST CPU 6.93M | 1000 docs] Micro F1={100*rust_res_7m['micro_f1']:.2f}% "
        f"(P={100*rust_res_7m['micro_precision']:.2f}%, R={100*rust_res_7m['micro_recall']:.2f}%) | "
        f"Macro={100*rust_res_7m['macro_f1']:.2f}% | Char={100*rust_res_7m['char_redaction_f1']:.2f}%"
    )
    print(
        f"  [RUST CPU 6.93M LATENCY] mean={rust_res_7m['mean_ms']:.2f}ms | "
        f"p50={rust_res_7m['p50_ms']:.2f}ms | p90={rust_res_7m['p90_ms']:.2f}ms | "
        f"p95={rust_res_7m['p95_ms']:.2f}ms | throughput={rust_res_7m['docs_per_sec']:.1f} docs/s"
    )
    results["rust_cpu_6.93M_1k"] = rust_res_7m

    rust_res_9m = eval_rust_binary_on_subset(
        root / "dist/pii-redact",
        root / "dist/model-lossless-9m-bf16",
        sub_texts,
        sub_golds,
        root / "artifacts/sealed_1k.jsonl",
    )
    print(
        f"  [RUST CPU 9.06M | 1000 docs] Micro F1={100*rust_res_9m['micro_f1']:.2f}% "
        f"(P={100*rust_res_9m['micro_precision']:.2f}%, R={100*rust_res_9m['micro_recall']:.2f}%) | "
        f"Macro={100*rust_res_9m['macro_f1']:.2f}% | Char={100*rust_res_9m['char_redaction_f1']:.2f}%"
    )
    print(
        f"  [RUST CPU 9.06M LATENCY] mean={rust_res_9m['mean_ms']:.2f}ms | "
        f"p50={rust_res_9m['p50_ms']:.2f}ms | p90={rust_res_9m['p90_ms']:.2f}ms | "
        f"p95={rust_res_9m['p95_ms']:.2f}ms | throughput={rust_res_9m['docs_per_sec']:.1f} docs/s"
    )
    results["rust_cpu_9.06M_1k"] = rust_res_9m

    with open(root / "artifacts/final_sealed_test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved full sealed test results to artifacts/final_sealed_test_results.json")
