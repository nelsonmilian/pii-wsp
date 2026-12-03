"""Accuracy of the Rust binary on inputs longer than one model window (1,024 tokens).

The accuracy tables come from the Python harness, which truncates at 1,024 tokens. The binary
splits a long input into overlapping chunks instead. This measures what that costs, on two
sets of long inputs:

A. natural:  every document in the slice that is longer than 1,024 tokens;
B. stitched: 1,000 documents that each fit in one window, joined ten at a time into 100
   long inputs (about 2,500 tokens each).

Each set is scored chunked (the default) and in a single window large enough for the whole
input, which has no chunk boundaries. The natural set is also scored through the truncating
harness, which is what the accuracy tables measure for those documents; its missed gold
spans are compared between the two modes and counted per document, to show whether chunking
or the model is what misses them; and the binary's single-window spans are compared with the
harness's, which extends the Python-vs-Rust parity check to long documents. The stitched set is
also scored one document at a time, which has no long input at all, and one document at a
time through a 256-token window, which cuts each coherent document into several chunks and
so isolates what chunk boundaries cost.

Runs on the sealed test rows by default; pass `--dev` for the unseen development slice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter
from typing import List, Tuple

import torch

from pipeline.eval_pii import evaluate_model, load_nemotron_rows, predict_spans, pretokenize_word_punct
from pipeline.final_eval_and_bench import eval_rust_binary_on_subset
from pipeline.schema import CORE_PII_SET
from pipeline.verify_quantized_final import load_quantized_in_python
from pipeline.verify_rust_parity import rust_spans

WINDOW = 1024
SINGLE_WINDOW = 8192  # longer than every input scored here
JOIN = "\n\n"
KEYS = ("micro_f1", "micro_precision", "micro_recall", "char_redaction_recall", "char_redaction_precision", "tp", "fp", "fn")


def stitch(texts: List[str], golds: List[list], group: int) -> Tuple[List[str], List[list]]:
    out_t, out_g = [], []
    for i in range(0, len(texts), group):
        parts, spans, offset = texts[i : i + group], [], 0
        for t, g in zip(parts, golds[i : i + group]):
            spans.extend((s + offset, e + offset, lab) for s, e, lab in g)
            offset += len(t) + len(JOIN)
        out_t.append(JOIN.join(parts))
        out_g.append(spans)
    return out_t, out_g


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    dev = "--dev" in sys.argv[1:]
    ranges = [(0, 2500), (50000, 52500)] if dev else [(10000, 20000), (60000, 70000)]
    bin_path, mdir = root / "dist/pii-redact", root / "dist/model"
    tmp = root / "artifacts/long_docs_tmp.jsonl"

    texts, golds = load_nemotron_rows(
        root / "data/nemotron-pii/data/test-00000-of-00001.parquet", ranges, allowed_entities=CORE_PII_SET
    )
    model, tok = load_quantized_in_python(mdir)

    def n_tokens(text: str) -> int:
        words = [m[2] for m in pretokenize_word_punct(text)]
        return len(tok.encode(words, is_pretokenized=True).ids) if words else 2

    lengths = [n_tokens(t) for t in texts]
    half = len(texts) // 2

    def rust(t, g, *extra):
        r = eval_rust_binary_on_subset(bin_path, mdir, t, g, tmp, extra_args=extra)
        return {k: r[k] for k in KEYS}

    def show(name, r):
        print(
            f"  {name:38s} F1={100*r['micro_f1']:.2f}% (P={100*r['micro_precision']:.2f}%, R={100*r['micro_recall']:.2f}%) "
            f"tp/fp/fn={r['tp']}/{r['fp']}/{r['fn']} | char recall={100*r['char_redaction_recall']:.3f}% "
            f"char precision={100*r['char_redaction_precision']:.3f}%"
        )
        return r

    results = {"slice": "dev_unseen" if dev else "sealed", "num_docs": len(texts)}

    long_idx = [i for i, n in enumerate(lengths) if n > WINDOW]
    nat_t, nat_g = [texts[i] for i in long_idx], [golds[i] for i in long_idx]
    nat_len = [lengths[i] for i in long_idx]
    assert max(nat_len) <= SINGLE_WINDOW
    print(
        f"=== A. NATURAL: {len(nat_t)} of {len(texts):,d} documents exceed {WINDOW:,d} tokens "
        f"(median {sorted(nat_len)[len(nat_len) // 2]:,d}, max {max(nat_len):,d}; {sum(map(len, nat_g)):,d} gold spans) ==="
    )
    harness = evaluate_model(model, tok, nat_t, nat_g, allowed_entities=CORE_PII_SET, dtype=torch.float32)
    results["natural"] = {
        "num_docs": len(nat_t),
        "max_tokens": max(nat_len),
        "gold_spans": sum(map(len, nat_g)),
        "rust_chunked": show("Rust, chunked (default)", rust(nat_t, nat_g)),
        "rust_single_window": show("Rust, single window", rust(nat_t, nat_g, "--max-length", str(SINGLE_WINDOW))),
        "python_harness_truncated": show("Python harness (truncates)", {k: harness[k] for k in KEYS}),
    }

    # Which gold spans are missed, and does the answer depend on chunking?
    missed_chunked = [set(g) - p for g, p in zip(nat_g, rust_spans(bin_path, mdir, nat_t, tmp))]
    single = rust_spans(bin_path, mdir, nat_t, tmp, "--max-length", str(SINGLE_WINDOW))
    missed_single = [set(g) - p for g, p in zip(nat_g, single)]
    # The parity check covers one-window documents only; in single-window mode the harness can
    # read these whole, so compare the two runtimes on long documents here.
    harness_single = predict_spans(
        model, tok, nat_t, allowed_entities=CORE_PII_SET, batch_size=4, max_length=SINGLE_WINDOW, dtype=torch.float32
    )
    same = sum({(sp.start, sp.end, sp.label) for sp in h} == r for h, r in zip(harness_single, single))
    worst = max(range(len(nat_t)), key=lambda i: len(missed_chunked[i]))
    text, count = Counter(nat_t[worst][s:e] for s, e, _ in missed_chunked[worst]).most_common(1)[0]
    results["natural"]["misses"] = {
        "chunked": sum(map(len, missed_chunked)),
        "single_window": sum(map(len, missed_single)),
        "in_both": sum(len(a & b) for a, b in zip(missed_chunked, missed_single)),
        "documents_with_a_miss": sum(1 for m in missed_chunked if m),
        "single_window_documents_identical_in_python_and_rust": same,
        "most_in_one_document": {
            "misses": len(missed_chunked[worst]),
            "gold_spans": len(nat_g[worst]),
            "tokens": nat_len[worst],
            "most_missed_text": text,
            "most_missed_count": count,
        },
    }
    m = results["natural"]["misses"]
    print(
        f"  missed gold spans: {m['chunked']} chunked, {m['single_window']} single window, {m['in_both']} in both; "
        f"{m['documents_with_a_miss']} documents have a miss; one document ({nat_len[worst]:,d} tokens) holds "
        f"{len(missed_chunked[worst])} of them, {count} being {text!r}"
    )
    print(f"  single window, Python harness vs Rust binary: {same}/{len(nat_t)} documents with identical spans")

    # 500 documents from each half of the slice that fit in one window, joined ten at a time
    short = [i for i in range(half) if lengths[i] <= WINDOW][:500] + [
        i for i in range(half, len(texts)) if lengths[i] <= WINDOW
    ][:500]
    one_t, one_g = [texts[i] for i in short], [golds[i] for i in short]
    st_t, st_g = stitch(one_t, one_g, group=10)
    st_len = [n_tokens(t) for t in st_t]
    assert max(st_len) <= SINGLE_WINDOW
    print(
        f"\n=== B. STITCHED: {len(one_t):,d} one-window documents joined into {len(st_t)} inputs "
        f"(median {sorted(st_len)[len(st_len) // 2]:,d} tokens, max {max(st_len):,d}; {sum(map(len, st_g)):,d} gold spans) ==="
    )
    results["stitched"] = {
        "num_docs": len(one_t),
        "num_inputs": len(st_t),
        "max_tokens": max(st_len),
        "gold_spans": sum(map(len, st_g)),
        "rust_one_document_at_a_time": show("Rust, one document at a time", rust(one_t, one_g)),
        "rust_one_document_at_a_time_window_256": show(
            "Rust, one at a time, 256-token window", rust(one_t, one_g, "--max-length", "256")
        ),
        "rust_chunked": show("Rust, stitched, chunked (default)", rust(st_t, st_g)),
        "rust_single_window": show("Rust, stitched, single window", rust(st_t, st_g, "--max-length", str(SINGLE_WINDOW))),
    }
    tmp.unlink(missing_ok=True)

    out = root / ("artifacts/long_doc_eval_dev.json" if dev else "artifacts/long_doc_eval.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out.relative_to(root)}")
