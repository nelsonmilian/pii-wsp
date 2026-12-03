"""Verify Python-vs-Rust logit parity and sealed 20k final_test accuracy for the shipped packages."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from pipeline.eval_pii import evaluate_model, load_nemotron_rows, pretokenize_word_punct, print_summary
from pipeline.final_eval_and_bench import eval_rust_binary_on_subset
from pipeline.modernbert import ModernBertPiiConfig, ModernBertPiiModel
from pipeline.quantize import dequantize_group_int4, dequantize_row_int8
from pipeline.schema import CORE_PII_SET


SEALED_KEYS = (
    "micro_f1",
    "micro_precision",
    "micro_recall",
    "macro_f1",
    "untyped_span_f1",
    "char_redaction_f1",
    "char_redaction_precision",
    "char_redaction_recall",
    "tp",
    "fp",
    "fn",
)


def load_quantized_in_python(mdir: Path) -> Tuple[ModernBertPiiModel, Tokenizer]:
    with open(mdir / "config.json") as f:
        raw_cfg = json.load(f)
    qcfg = raw_cfg.get("quantization")
    gs = qcfg.get("group_size", 32) if qcfg else 32
    sd = load_file(str(mdir / "model.safetensors"))

    deq = {}
    seen = set()
    for k in list(sd.keys()):
        if k.endswith(".q8"):
            base = k[:-3]
            deq[base] = dequantize_row_int8(sd[k], sd[f"{base}.scale"])
            seen.add(base)
        elif k.endswith(".q4"):
            base = k[:-3]
            deq[base] = dequantize_group_int4(sd[k], sd[f"{base}.scale"], group_size=gs)
            seen.add(base)
        elif k.endswith(".scale"):
            continue
        else:
            deq[k] = sd[k].to(torch.float32) if sd[k].is_floating_point() else sd[k]

    cfg = ModernBertPiiConfig.from_hf_config(mdir / "config.json")
    model = ModernBertPiiModel(cfg)
    if cfg.exact_vocab_size > 0 and "embeddings.tok_remap" not in deq:
        deq["embeddings.tok_remap"] = torch.arange(cfg.vocab_size, dtype=torch.long)
    model.load_state_dict(deq, strict=True)
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    return model, tok


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    bin_path = root / "dist/pii-redact"
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"

    sample = (
        "Customer Alex Murphy (SSN: 987-65-4321, DOB: 1987-05-22) lives at 87 Avenida De La Estrella. "
        "Contact Alex Murphy at alex.murphy@corp.org or +1-415-892-3310 (IP: 192.168.1.42, card 4901 2378 4567 1238)."
    )
    long_sample = " ".join([sample] * 5)

    models_to_verify = [
        ("flagship_6.93M_q8", root / "dist/model"),
        ("lossless_9.06M_q8", root / "dist/model-lossless-9m"),
        ("ultra_6.93M_q4emb_q8body", root / "dist/model-ultra-5mb"),
        ("flagship_6.93M_bf16_compat", root / "dist/model-bf16"),
    ]

    print("=== 1. PYTHON-VS-RUST QUANTIZED NUMERICAL PARITY ===")
    loaded = {}
    for name, mdir in models_to_verify:
        m, tok = load_quantized_in_python(mdir)
        m.eval()
        loaded[name] = (m, tok, mdir)
        for idx, txt in enumerate([sample, long_sample]):
            raw = subprocess.check_output(
                [str(bin_path), "--model-dir", str(mdir), "--dump-logits", txt],
                text=True,
            )
            robj = json.loads(raw)
            words = [w[2] for w in pretokenize_word_punct(txt)]
            py_ids = tok.encode(words, is_pretokenized=True).ids
            assert py_ids == robj["ids"]
            with torch.no_grad():
                py_l = m(torch.tensor([py_ids], dtype=torch.long))[0]
            ru_l = torch.tensor(robj["logits"], dtype=torch.float32).view(robj["seq_len"], robj["num_labels"])
            diff = (py_l - ru_l).abs().max().item()
            agree = (py_l.argmax(-1) == ru_l.argmax(-1)).float().mean().item()
            print(f"  [{name:26s}] seq{idx} ({len(py_ids):3d} toks): max_diff={diff:.2e} | argmax_agree={100*agree:.2f}%")
            assert diff < 1e-3 and agree == 1.0

    print("\n=== 2. SEALED 20,000-DOC FINAL TEST EVALUATION (QUANTIZED MODELS) ===")
    final_texts, final_gold = load_nemotron_rows(
        test_pq, [(10000, 20000), (60000, 70000)], allowed_entities=CORE_PII_SET
    )
    sub_texts = final_texts[:500] + final_texts[10000:10500]
    sub_golds = final_gold[:500] + final_gold[10000:10500]

    q_results = {}
    for name in ["flagship_6.93M_q8", "lossless_9.06M_q8", "ultra_6.93M_q4emb_q8body"]:
        m, tok, mdir = loaded[name]
        fbytes = (mdir / "model.safetensors").stat().st_size
        res20k = evaluate_model(m, tok, final_texts, final_gold, allowed_entities=CORE_PII_SET, dtype=torch.float32)
        print_summary(f"SEALED 20K — {name} ({fbytes/1024/1024:.2f} MB)", res20k, show_worst=0)
        # The same weights with the decoding rule in the package config switched off
        res20k_plain = evaluate_model(
            m, tok, final_texts, final_gold, allowed_entities=CORE_PII_SET, dtype=torch.float32, decoder={}
        )
        print_summary(f"SEALED 20K — {name}, per-word argmax", res20k_plain, show_worst=0)

        rust_1k = eval_rust_binary_on_subset(
            bin_path, mdir, sub_texts, sub_golds, root / "artifacts/sealed_1k.jsonl"
        )
        print(
            f"  [RUST CPU 1K | {name}] Micro F1={100*rust_1k['micro_f1']:.2f}% | Char={100*rust_1k['char_redaction_f1']:.2f}% | "
            f"p50={rust_1k['p50_ms']:.2f}ms, mean={rust_1k['mean_ms']:.2f}ms ({rust_1k['docs_per_sec']:.1f} docs/s)"
        )

        # Also measure cold load time
        bench_out = subprocess.run(
            [str(bin_path), "--model-dir", str(mdir), "--benchmark", "20", sample],
            capture_output=True,
            text=True,
            check=True,
        ).stderr.strip()
        print(f"  [RUST BENCH] {bench_out}")

        q_results[name] = {
            "size_bytes": fbytes,
            "size_mb": round(fbytes / (1024 * 1024), 3),
            "params": m.param_count(),
            "sealed_20k": {k: res20k[k] for k in SEALED_KEYS},
            "sealed_20k_per_word_argmax": {k: res20k_plain[k] for k in SEALED_KEYS},
            "rust_cpu_1k": rust_1k,
            "bench_line": bench_out,
        }

    with open(root / "artifacts/final_quantized_sealed_results.json", "w") as f:
        json.dump(q_results, f, indent=2)
    print("\nSaved quantized sealed results to artifacts/final_quantized_sealed_results.json")
