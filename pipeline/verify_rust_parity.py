"""Check that the Rust binary and the Python harness agree beyond the model math.

1. Pretokenizer: every Unicode scalar value is run through both implementations in two
   contexts that together reveal its class (word character, combining mark, whitespace, other).
2. Spans: both sides should return the same spans on held-out documents that fit in one
   model window (the two compute the same float32 math in a different order, so a near-tie
   can fall either way), and must return the same spans on a few inputs chosen to hit the
   places the two languages used to differ (decomposed accents, C0 separators, superscripts).

`pipeline/verify_quantized_final.py` covers the remaining piece, logit parity.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import List, Tuple

import torch

from pipeline.eval_pii import WORD_PUNCT_RE, load_nemotron_rows, predict_spans, pretokenize_word_punct
from pipeline.schema import CORE_PII_SET
from pipeline.verify_quantized_final import load_quantized_in_python

RECORD = "a{c}a .{c}a\n"  # 8 characters per code point
RECORD_LEN = 8

TRICKY = [
    unicodedata.normalize("NFD", "Paciente José Núñez, teléfono 612 345 678, correo jose.nunez@correo.es"),
    "Signed by Alex Murphy and Dana Whitfield on behalf of the client.",
    "Name: John Smith\x1fSSN: 987-65-4321\x1eDOB: 1987-05-22",
    "Area 25m² for John Smith, dose ½ tablet, ticket A1²B, contact j.smith@corp.org",
    "मरीज़ का नाम राजेश कुमार है, ईमेल rajesh.kumar@example.in",
]


def rust_pretokens(bin_path: Path, model_dir: Path, text: str) -> List[Tuple[int, int]]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        out = subprocess.check_output(
            [str(bin_path), "--model-dir", str(model_dir), "--dump-pretokens", "--file", f.name],
            text=True,
        )
    return [tuple(map(int, ln.split())) for ln in out.splitlines()]


def check_pretokenizer(bin_path: Path, model_dir: Path) -> int:
    cps = [cp for cp in range(sys.maxunicode + 1) if not 0xD800 <= cp <= 0xDFFF]
    text = "".join(RECORD.format(c=chr(cp)) for cp in cps)
    py = {(m.start(), m.end()) for m in WORD_PUNCT_RE.finditer(text)}
    ru = set(rust_pretokens(bin_path, model_dir, text))
    bad = sorted({cps[s // RECORD_LEN] for s, _ in py ^ ru})
    assigned = [cp for cp in bad if unicodedata.category(chr(cp)) != "Cn"]
    print(
        f"  {len(cps):,d} scalar values, {len(py):,d} Python units, {len(ru):,d} Rust units; "
        f"code points segmented differently: {len(bad):,d} "
        f"({len(assigned):,d} assigned in this Python's Unicode {unicodedata.unidata_version})"
    )
    for cp in assigned[:20]:
        print(f"    U+{cp:04X} {unicodedata.category(chr(cp))} {unicodedata.name(chr(cp), '?')}")
    return len(assigned)


def rust_spans(bin_path: Path, model_dir: Path, texts: List[str], tmp: Path, *extra_args: str) -> List[set]:
    with open(tmp, "w") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")
    out = subprocess.check_output(
        [str(bin_path), "--model-dir", str(model_dir), "--batch-jsonl", str(tmp), *extra_args], text=True
    )
    return [
        {(s["char_start"], s["char_end"], s["label"]) for s in json.loads(ln)["spans"]}
        for ln in out.splitlines()
        if ln.strip()
    ]


def check_spans(bin_path: Path, model_dir: Path, texts: List[str], tmp: Path) -> Tuple[int, int]:
    model, tok = load_quantized_in_python(model_dir)
    # The harness truncates at 1,024 tokens and the binary chunks, so compare only documents
    # that fit in one window.
    fits = [
        t
        for t in texts
        if len(tok.encode([w[2] for w in pretokenize_word_punct(t)] or [""], is_pretokenized=True).ids) <= 1024
    ]
    py = [
        {(s.start, s.end, s.label) for s in spans}
        for spans in predict_spans(
            model,
            tok,
            fits,
            allowed_entities=CORE_PII_SET,
            device="cuda" if torch.cuda.is_available() else "cpu",
            dtype=torch.float32,
        )
    ]
    ru = rust_spans(bin_path, model_dir, fits, tmp)
    assert len(py) == len(ru)
    differ = [i for i, (a, b) in enumerate(zip(py, ru)) if a != b]
    for i in differ[:5]:
        print(f"    differs: python-only={sorted(py[i] - ru[i])} rust-only={sorted(ru[i] - py[i])}")
    return len(fits), len(differ)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    bin_path = root / "dist/pii-redact"
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"
    tmp = root / "artifacts/parity_tmp.jsonl"
    tmp.parent.mkdir(parents=True, exist_ok=True)

    print("=== 1. PRETOKENIZER PARITY ON EVERY UNICODE SCALAR VALUE ===")
    n_bad = check_pretokenizer(bin_path, root / "dist/model")

    print("\n=== 2. SPAN PARITY (PYTHON HARNESS vs RUST BINARY) ===")
    # The unseen development slice: a parity check has no reason to touch the sealed rows.
    texts, _ = load_nemotron_rows(test_pq, [(0, 500), (50000, 50500)], allowed_entities=CORE_PII_SET)
    results = {}
    for name, mdir in [
        ("flagship_6.93M_q8", root / "dist/model"),
        ("lossless_9.06M_q8", root / "dist/model-lossless-9m"),
        ("ultra_6.93M_q4emb_q8body", root / "dist/model-ultra-5mb"),
    ]:
        n, d = check_spans(bin_path, mdir, texts, tmp)
        nt, dt = check_spans(bin_path, mdir, TRICKY, tmp)
        print(f"  [{name:26s}] dev docs: {n - d}/{n} identical | Unicode edge cases: {nt - dt}/{nt} identical")
        results[name] = {"dev_docs": n, "dev_identical": n - d, "edge_cases": nt, "edge_identical": nt - dt}
    tmp.unlink(missing_ok=True)

    with open(root / "artifacts/rust_parity.json", "w") as f:
        json.dump({"pretokenizer_mismatched_assigned_code_points": n_bad, "spans": results}, f, indent=2)
    assert n_bad == 0, "pretokenizers disagree on assigned code points"
    assert all(v["edge_identical"] == v["edge_cases"] for v in results.values()), "edge-case spans differ"
    print("\nSaved artifacts/rust_parity.json")
