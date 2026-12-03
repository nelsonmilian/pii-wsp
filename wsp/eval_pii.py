"""Rigorous span-level NER evaluation & decoding harness for Core High-Risk PII.

Data hygiene:
- `train-00000-of-00001.parquet` (50k US [0:50000] + 50k intl [50000:100000]):
  - WSP probe / stats / weight-space analysis: train[0:45000] + train[50000:95000] (90k rows)
  - In-distribution sanity slice (`train_val`): train[45000:50000] + train[95000:100000] (10k rows)
- `test-00000-of-00001.parquet` (50k US [0:50000] + 50k intl [50000:100000]):
  - Unseen development slice (`dev_unseen`): test[0:2500] + test[50000:52500] (5k rows)
  - Sealed final evaluation (`final_test`): test[10000:20000] + test[60000:70000] (20k rows)
    NEVER inspected or tuned on during compression or WSP editing.
"""

from __future__ import annotations

import ast
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from wsp.modernbert import ModernBertPiiModel
from wsp.schema import CORE_PII_SET

WORD_PUNCT_RE = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    score: float = 1.0


def pretokenize_word_punct(text: str) -> List[Tuple[int, int, str]]:
    """Split text into word/punctuation spans matching ettin-17m training pretokenization."""
    return [(m.start(), m.end(), m.group()) for m in WORD_PUNCT_RE.finditer(text)]


def decode_word_logits_to_spans(
    text: str,
    word_matches: Sequence[Tuple[int, int, str]],
    word_ids: Sequence[Optional[int]],
    logits: torch.Tensor,
    id2label: Dict[int, str],
    allowed_entities: Optional[Set[str]] = None,
    merge_adjacent_gap: int = 1,
    o_id: Optional[int] = None,
    confidence_threshold: Optional[float] = None,
) -> List[Span]:
    """Pool subword logits per word (mean), decode BIO spans, and merge adjacent same-label spans.

    Matches `ettin-pii`'s official aggregation rule (`next.start <= cur.end + 1`) and
    is mirrored 1-to-1 in our Rust `candle` executable.
    """
    if not word_matches:
        return []

    if o_id is None:
        o_id = next(k for k, v in id2label.items() if v == "O")

    # Group token indices by word index
    by_word: Dict[int, List[int]] = {}
    for ti, wid in enumerate(word_ids):
        if wid is not None:
            by_word.setdefault(wid, []).append(ti)

    # Compute pooled word-level predictions and scores
    word_spans: List[Tuple[int, int, str, float]] = []
    for wid in sorted(by_word.keys()):
        tidxs = by_word[wid]
        if len(tidxs) == 1:
            w_logits = logits[tidxs[0]]
        else:
            w_logits = logits[tidxs].mean(dim=0)
        probs = torch.softmax(w_logits, dim=-1)
        score_t, pred_t = probs.max(dim=-1)
        pid = int(pred_t.item())
        sc = float(score_t.item())
        if confidence_threshold is not None and pid != o_id and sc < confidence_threshold:
            pid = o_id
        lbl = id2label[pid]
        ws, we, _ = word_matches[wid]
        word_spans.append((ws, we, lbl, sc))

    # Decode BIO sequence over words
    raw_spans: List[Span] = []
    cur_s: Optional[int] = None
    cur_e: Optional[int] = None
    cur_ent: Optional[str] = None
    cur_scores: List[float] = []

    def flush():
        nonlocal cur_s, cur_e, cur_ent, cur_scores
        if cur_ent is not None and cur_s is not None and cur_e is not None:
            s, e = cur_s, cur_e
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if s < e:
                raw_spans.append(Span(s, e, cur_ent, sum(cur_scores) / len(cur_scores)))
        cur_s = cur_e = cur_ent = None
        cur_scores = []

    for ws, we, lbl, sc in word_spans:
        if lbl == "O" or "-" not in lbl:
            flush()
            continue
        prefix, ent = lbl.split("-", 1)
        if allowed_entities is not None and ent not in allowed_entities:
            flush()
            continue
        if cur_ent == ent and cur_e is not None:
            if prefix == "I" or ws <= cur_e:
                cur_e = max(cur_e, we)
                cur_scores.append(sc)
                continue
        flush()
        cur_s, cur_e, cur_ent = ws, we, ent
        cur_scores = [sc]
    flush()

    if merge_adjacent_gap <= 0 or len(raw_spans) <= 1:
        return raw_spans

    # Merge adjacent same-label spans separated by <= merge_adjacent_gap chars (e.g. 1 space)
    merged: List[Span] = [raw_spans[0]]
    for sp in raw_spans[1:]:
        prev = merged[-1]
        if sp.label == prev.label and sp.start <= prev.end + merge_adjacent_gap:
            gap_text = text[prev.end : sp.start]
            if not gap_text or gap_text.isspace():
                merged[-1] = Span(
                    prev.start,
                    max(prev.end, sp.end),
                    prev.label,
                    max(prev.score, sp.score),
                )
                continue
        merged.append(sp)
    return merged


def load_nemotron_rows(
    parquet_path: str | Path,
    ranges: Sequence[Tuple[int, int]],
    allowed_entities: Optional[Set[str]] = CORE_PII_SET,
) -> Tuple[List[str], List[List[Tuple[int, int, str]]]]:
    tbl = pq.read_table(parquet_path, columns=["text", "spans"])
    texts: List[str] = []
    raw_spans: List = []
    for s_row, e_row in ranges:
        texts.extend(tbl["text"].slice(s_row, e_row - s_row).to_pylist())
        raw_spans.extend(tbl["spans"].slice(s_row, e_row - s_row).to_pylist())

    gold_all: List[List[Tuple[int, int, str]]] = []
    for txt, rs in zip(texts, raw_spans):
        sp_list = ast.literal_eval(rs) if isinstance(rs, str) else rs
        cleaned = []
        for sp in sp_list:
            lbl = sp["label"]
            if allowed_entities is not None and lbl not in allowed_entities:
                continue
            s, e = int(sp["start"]), int(sp["end"])
            while s < e and txt[s].isspace():
                s += 1
            while e > s and txt[e - 1].isspace():
                e -= 1
            if s < e:
                cleaned.append((s, e, lbl))
        gold_all.append(cleaned)
    return texts, gold_all


@torch.no_grad()
def evaluate_model(
    model: ModernBertPiiModel,
    tokenizer: Tokenizer,
    texts: Sequence[str],
    gold_spans_list: Sequence[Sequence[Tuple[int, int, str]]],
    allowed_entities: Optional[Set[str]] = CORE_PII_SET,
    batch_size: int = 64,
    max_length: int = 1024,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    merge_adjacent_gap: int = 1,
    confidence_threshold: Optional[float] = None,
) -> Dict:
    """Run strictly gradient-free batched forward passes and compute exact & redaction metrics."""
    model = model.to(device=device, dtype=dtype).eval()
    id2label = model.cfg.id2label
    pad_id = model.cfg.pad_token_id
    sep_id = model.cfg.sep_token_id
    o_id = next(k for k, v in id2label.items() if v == "O")

    t0 = time.time()
    indexed = []
    for idx, txt in enumerate(texts):
        matches = pretokenize_word_punct(txt)
        words = [m[2] for m in matches]
        if words:
            enc = tokenizer.encode(words, is_pretokenized=True)
            ids = enc.ids
            wids = enc.word_ids
        else:
            enc = tokenizer.encode("")
            ids = enc.ids
            wids = enc.word_ids
        if len(ids) > max_length:
            ids = ids[: max_length - 1] + [sep_id]
            wids = wids[: max_length - 1] + [None]
        indexed.append((len(ids), idx, ids, wids, matches))
    indexed.sort(key=lambda x: x[0])

    tp_by_ent = Counter()
    fp_by_ent = Counter()
    fn_by_ent = Counter()
    gold_chars_total = 0
    gold_chars_covered = 0
    pred_chars_total = 0
    pred_chars_correct = 0
    untyped_tp = 0
    untyped_fp = 0
    untyped_fn = 0

    for b_start in range(0, len(indexed), batch_size):
        batch = indexed[b_start : b_start + batch_size]
        max_len = batch[-1][0]
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for bi, (slen, _, ids, _, _) in enumerate(batch):
            input_ids[bi, :slen] = torch.tensor(ids, dtype=torch.long)
            attn_mask[bi, :slen] = 1

        logits_batch = (
            model(
                input_ids.to(device, non_blocking=True),
                attn_mask.to(device, non_blocking=True),
            )
            .float()
            .cpu()
        )

        for bi, (slen, orig_idx, _, wids, matches) in enumerate(batch):
            txt = texts[orig_idx]
            pred_spans = decode_word_logits_to_spans(
                txt,
                matches,
                wids,
                logits_batch[bi, :slen],
                id2label,
                allowed_entities=allowed_entities,
                merge_adjacent_gap=merge_adjacent_gap,
                o_id=o_id,
                confidence_threshold=confidence_threshold,
            )
            pred_set = {(sp.start, sp.end, sp.label) for sp in pred_spans}
            gold_set = set(gold_spans_list[orig_idx])

            for item in pred_set & gold_set:
                tp_by_ent[item[2]] += 1
            for item in pred_set - gold_set:
                fp_by_ent[item[2]] += 1
            for item in gold_set - pred_set:
                fn_by_ent[item[2]] += 1

            p_un = {(s, e) for s, e, _ in pred_set}
            g_un = {(s, e) for s, e, _ in gold_set}
            untyped_tp += len(p_un & g_un)
            untyped_fp += len(p_un - g_un)
            untyped_fn += len(g_un - p_un)

            if gold_set or pred_set:
                g_mask = bytearray(len(txt))
                p_mask = bytearray(len(txt))
                for s, e, _ in gold_set:
                    for c in range(s, min(e, len(txt))):
                        g_mask[c] = 1
                for s, e, _ in pred_set:
                    for c in range(s, min(e, len(txt))):
                        p_mask[c] = 1
                g_cnt = sum(g_mask)
                p_cnt = sum(p_mask)
                ov_cnt = sum(1 for a, b in zip(g_mask, p_mask) if a and b)
                gold_chars_total += g_cnt
                gold_chars_covered += ov_cnt
                pred_chars_total += p_cnt
                pred_chars_correct += ov_cnt

    elapsed = time.time() - t0
    total_tp = sum(tp_by_ent.values())
    total_fp = sum(fp_by_ent.values())
    total_fn = sum(fn_by_ent.values())
    micro_p = total_tp / max(1, total_tp + total_fp)
    micro_r = total_tp / max(1, total_tp + total_fn)
    micro_f1 = 2 * micro_p * micro_r / max(1e-12, micro_p + micro_r)

    per_entity = {}
    all_ents = sorted(set(tp_by_ent) | set(fp_by_ent) | set(fn_by_ent))
    for ent in all_ents:
        tp, fp, fn = tp_by_ent[ent], fp_by_ent[ent], fn_by_ent[ent]
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-12, p + r)
        per_entity[ent] = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
        }

    macro_f1 = sum(v["f1"] for v in per_entity.values()) / max(1, len(per_entity))
    u_p = untyped_tp / max(1, untyped_tp + untyped_fp)
    u_r = untyped_tp / max(1, untyped_tp + untyped_fn)
    u_f1 = 2 * u_p * u_r / max(1e-12, u_p + u_r)
    c_p = pred_chars_correct / max(1, pred_chars_total)
    c_r = gold_chars_covered / max(1, gold_chars_total)
    c_f1 = 2 * c_p * c_r / max(1e-12, c_p + c_r)

    return {
        "num_docs": len(texts),
        "elapsed_sec": elapsed,
        "param_count": model.param_count(),
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "untyped_span_f1": u_f1,
        "char_redaction_precision": c_p,
        "char_redaction_recall": c_r,
        "char_redaction_f1": c_f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "per_entity": per_entity,
    }


def print_summary(name: str, res: Dict, show_worst: int = 12) -> None:
    print(f"\n=== {name} ({res['param_count']:,d} params | {res['num_docs']} docs in {res['elapsed_sec']:.1f}s) ===")
    print(
        f"  Exact-Span Micro: F1={100*res['micro_f1']:.2f}%  "
        f"P={100*res['micro_precision']:.2f}%  R={100*res['micro_recall']:.2f}%  "
        f"(TP={res['tp']:,d}, FP={res['fp']:,d}, FN={res['fn']:,d})"
    )
    print(
        f"  Macro F1: {100*res['macro_f1']:.2f}%  |  "
        f"Untyped Span F1: {100*res['untyped_span_f1']:.2f}%  |  "
        f"Char Redaction F1: {100*res['char_redaction_f1']:.2f}% "
        f"(P={100*res['char_redaction_precision']:.2f}%, R={100*res['char_redaction_recall']:.2f}%)"
    )
    if show_worst > 0:
        ranked = sorted(res["per_entity"].items(), key=lambda kv: kv[1]["f1"])
        print(f"  Lowest {show_worst} entities by F1:")
        for ent, st in ranked[:show_worst]:
            print(
                f"    {ent:34s} F1={100*st['f1']:6.2f}%  "
                f"P={100*st['precision']:6.2f}%  R={100*st['recall']:6.2f}%  "
                f"(sup={st['support']:4d}, fp={st['fp']:4d}, fn={st['fn']:4d})"
            )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models/ettin-17m"
    train_pq = root / "data/nemotron-pii/data/train-00000-of-00001.parquet"
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    model = ModernBertPiiModel.from_hf_safetensors(model_dir, dtype=torch.bfloat16)

    # 1. Balanced unseen dev split (5,000 docs: 2.5k US + 2.5k intl from test[0:2500] + test[50000:52500])
    #    Note: test[10000:20000] + test[60000:70000] (20k) remains strictly sealed for final eval!
    dev_texts, dev_gold = load_nemotron_rows(
        test_pq, [(0, 2500), (50000, 52500)], allowed_entities=CORE_PII_SET
    )
    res_dev = evaluate_model(model, tok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET)
    print_summary("Baseline ettin-17m (Core 35 PII, dev_unseen 5k)", res_dev, show_worst=15)

    # Also check ALL 55 entities on dev_unseen to verify against README's 94.21 F1
    _, dev_gold_all = load_nemotron_rows(
        test_pq, [(0, 2500), (50000, 52500)], allowed_entities=None
    )
    res_all = evaluate_model(model, tok, dev_texts, dev_gold_all, allowed_entities=None)
    print_summary("Baseline ettin-17m (ALL 55 PII, dev_unseen 5k)", res_all, show_worst=10)

    out = root / "artifacts/baseline_dev_unseen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"core35": res_dev, "all55": res_all}, f, indent=2)
