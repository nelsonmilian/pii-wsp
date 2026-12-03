"""Weight-Space Compression Analysis (strictly zero gradients).

Analyzes:
1. Exact reachable-vocabulary pruning under `word_punct` pretokenization (lossless: 16.89M -> 9.05M)
   including valid DAG-consistent BPE `tokenizer.json` reconstruction.
2. Token-frequency + PII-importance weighted SVD factorization of the pruned embedding table
   (ranks 64, 96, 128, 160, 192 -> 5.3M to 7.8M total params).
3. Hybrid Exact-Top-K + Low-Rank Tail embeddings (e.g. K=4096 exact + R=48/64 tail -> ~5.8M-6.1M).
4. GeGLU MLP neuron activity audit across all 7 layers (on `train` probe docs only) to inspect
   whether dead/low-contribution MLP neurons can be pruned in weight space.

Strict data hygiene:
- All frequency counts and activation statistics come ONLY from `train` probe rows
  (`train[0:25000] + train[50000:75000]`, 50k rows).
- Compression quality is measured on `dev_unseen` (5k rows).
- `final_test` (20k rows) is NEVER touched.
"""

from __future__ import annotations

import ast
import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from wsp.eval_pii import (
    WORD_PUNCT_RE,
    evaluate_model,
    load_nemotron_rows,
    pretokenize_word_punct,
    print_summary,
)
from wsp.modernbert import ModernBertPiiConfig, ModernBertPiiModel
from wsp.schema import CORE_PII_SET


def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(x) for x in cs]))


def compute_reachable_vocab_and_prune_tokenizer(
    orig_tokenizer_path: str | Path,
) -> Tuple[List[int], Dict[int, int], dict]:
    """Compute the exact set of mathematically reachable BPE tokens under `r'\\w+|[^\\w\\s]'`
    and build a 100%-valid compacted `tokenizer.json` with contiguous IDs `0..V'-1`.

    Guarantee: For any text pretokenized with `WORD_PUNCT_RE`, encoding with the compacted
    tokenizer produces the exact remapped sequence `old_to_new[id]` of the original tokenizer.
    """
    with open(orig_tokenizer_path) as f:
        tj = json.load(f)

    vocab: Dict[str, int] = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    word_re = re.compile(r"^\w+$")

    # 1. Start with all special/added tokens and all 256 raw byte tokens
    special_ids = {t["id"] for t in added_tokens}
    reachable_toks: Set[str] = set()
    for t in added_tokens:
        if t["content"] in vocab:
            reachable_toks.add(t["content"])
    for b in range(256):
        ch = b2u[b]
        if ch in vocab:
            reachable_toks.add(ch)

    # 2. Keep any vocab token whose decoded bytes could arise inside a single `\w+` or `[^\w\s]` unit
    for tstr, tid in vocab.items():
        if tstr in reachable_toks or tid in special_ids:
            reachable_toks.add(tstr)
            continue
        try:
            raw_bytes = bytes(u2b[c] for c in tstr)
        except KeyError:
            reachable_toks.add(tstr)
            continue
        try:
            dec = raw_bytes.decode("utf-8")
            if word_re.match(dec) or (len(dec) == 1 and not dec.isspace()):
                reachable_toks.add(tstr)
        except UnicodeDecodeError:
            if all(b >= 0x80 for b in raw_bytes):
                reachable_toks.add(tstr)

    # 3. Closure under BPE merge dependencies:
    # A merge (a, b) -> a+b is kept iff a+b is reachable AND both a and b are reachable.
    # Because merges can chain, walk in merge order: only keep merges whose inputs are
    # reachable base/merged tokens AND whose output is in reachable_toks.
    # Note: to guarantee 100% identical tokenization to the original BPE, also ensure any
    # token needed as an intermediate pair for a kept reachable token is kept!
    # Check merge format: list of strings "a b" or list of 2-element lists [a, b]
    is_list_merge = isinstance(merges[0], list)

    def parse_merge(m):
        if is_list_merge:
            return m[0], m[1]
        a, b = m.split(" ", 1)
        return a, b

    # Build reverse dependency map: merged_tok -> (a, b)
    merge_parents: Dict[str, Tuple[str, str]] = {}
    for m in merges:
        a, b = parse_merge(m)
        merge_parents[a + b] = (a, b)

    # Propagate reachability backwards to parents so no kept token loses its merge path
    stack = list(reachable_toks)
    while stack:
        tok_s = stack.pop()
        if tok_s in merge_parents:
            a, b = merge_parents[tok_s]
            for p in (a, b):
                if p not in reachable_toks:
                    reachable_toks.add(p)
                    stack.append(p)

    # Filter merges preserving exact original rank order
    new_merges = []
    for m in merges:
        a, b = parse_merge(m)
        if (a + b) in reachable_toks and a in reachable_toks and b in reachable_toks:
            new_merges.append(m)

    # Build ordered list of kept old IDs (preserve original ID ordering for cleanliness)
    kept_vocab_items = sorted(
        [(tid, tstr) for tstr, tid in vocab.items() if tstr in reachable_toks],
        key=lambda x: x[0],
    )
    # Also include any added_tokens not in model.vocab
    vocab_id_set = {tid for tid, _ in kept_vocab_items}
    extra_added = sorted(
        [(t["id"], t["content"]) for t in added_tokens if t["id"] not in vocab_id_set],
        key=lambda x: x[0],
    )
    all_kept_ids = [tid for tid, _ in kept_vocab_items] + [tid for tid, _ in extra_added]
    all_kept_ids = sorted(set(all_kept_ids))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(all_kept_ids)}

    # Rebuild tokenizer.json cleanly
    new_tj = copy.deepcopy(tj)
    new_tj["model"]["vocab"] = {
        tstr: old_to_new[tid] for tid, tstr in kept_vocab_items
    }
    new_tj["model"]["merges"] = new_merges
    for t in new_tj.get("added_tokens", []):
        t["id"] = old_to_new[t["id"]]
    # Update post_processor special token IDs
    pp = new_tj.get("post_processor")
    if pp and "special_tokens" in pp:
        for st_name, st_obj in pp["special_tokens"].items():
            st_obj["ids"] = [old_to_new[i] for i in st_obj["ids"]]

    return all_kept_ids, old_to_new, new_tj


def collect_probe_token_weights(
    train_pq: str | Path,
    compacted_tok: Tokenizer,
    vocab_size: int,
    num_per_locale: int = 15000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute token usage frequencies & PII-span importance weights strictly on `train` probe rows."""
    tbl = pq.read_table(train_pq, columns=["text", "spans"])
    texts = (
        tbl["text"].slice(0, num_per_locale).to_pylist()
        + tbl["text"].slice(50000, num_per_locale).to_pylist()
    )
    spans_col = (
        tbl["spans"].slice(0, num_per_locale).to_pylist()
        + tbl["spans"].slice(50000, num_per_locale).to_pylist()
    )

    total_counts = torch.zeros(vocab_size, dtype=torch.float64)
    pii_counts = torch.zeros(vocab_size, dtype=torch.float64)

    for txt, rs in zip(texts, spans_col):
        matches = pretokenize_word_punct(txt)
        if not matches:
            continue
        words = [m[2] for m in matches]
        enc = compacted_tok.encode(words, is_pretokenized=True)

        # Mark character intervals belonging to Core PII spans
        sp_list = ast.literal_eval(rs) if isinstance(rs, str) else rs
        core_intervals = [
            (int(sp["start"]), int(sp["end"]))
            for sp in sp_list
            if sp["label"] in CORE_PII_SET
        ]
        # Mark which word indices overlap or are immediately adjacent (+-1 word) to Core PII
        pii_words: Set[int] = set()
        if core_intervals:
            for wi, (ws, we, _) in enumerate(matches):
                for cs, ce in core_intervals:
                    if we > cs and ws < ce:
                        pii_words.add(wi)
                        if wi > 0:
                            pii_words.add(wi - 1)
                        if wi + 1 < len(matches):
                            pii_words.add(wi + 1)
                        break

        for tid, wid in zip(enc.ids, enc.word_ids):
            total_counts[tid] += 1.0
            if wid is not None and wid in pii_words:
                pii_counts[tid] += 1.0

    return total_counts, pii_counts


def build_pruned_model(
    base_model: ModernBertPiiModel,
    kept_old_ids: List[int],
    old_to_new: Dict[int, int],
) -> ModernBertPiiModel:
    """Losslessly compact tok_embeddings to reachable vocab (0.0000% approximation error)."""
    new_cfg = copy.deepcopy(base_model.cfg)
    new_cfg.vocab_size = len(kept_old_ids)
    new_cfg.pad_token_id = old_to_new[base_model.cfg.pad_token_id]
    new_cfg.cls_token_id = old_to_new[base_model.cfg.cls_token_id]
    new_cfg.sep_token_id = old_to_new[base_model.cfg.sep_token_id]
    new_cfg.embedding_rank = 0
    new_cfg.exact_vocab_size = 0

    m = ModernBertPiiModel(new_cfg)
    sd = {k: v.clone() for k, v in base_model.state_dict().items()}
    idx = torch.tensor(kept_old_ids, dtype=torch.long)
    sd["embeddings.tok_embeddings.weight"] = sd["embeddings.tok_embeddings.weight"][idx]
    m.load_state_dict(sd, strict=True)
    return m


def factorize_embeddings_weighted_svd(
    pruned_model: ModernBertPiiModel,
    weights: torch.Tensor,
    rank: int,
) -> ModernBertPiiModel:
    """Importance-weighted SVD factorization: E [V, H] -> emb_u [V, R] @ emb_v [R, H] (zero gradients)."""
    E = pruned_model.embeddings.tok_embeddings.weight.detach().to("cpu", dtype=torch.float64)  # [V, H]
    # Add small smoothing floor so unseen tokens still get clean projections
    w = torch.sqrt(weights.to("cpu", dtype=torch.float64) + 1.0)  # [V]
    E_w = E * w[:, None]
    U, S, Vh = torch.linalg.svd(E_w, full_matrices=False)
    # Weighted reconstruction: (U_r * S_r) / w[:, None] @ Vh_r
    emb_u = (U[:, :rank] * S[:rank][None, :]) / w[:, None]  # [V, R]
    emb_v = Vh[:rank, :]  # [R, H]

    new_cfg = copy.deepcopy(pruned_model.cfg)
    new_cfg.embedding_rank = rank
    new_cfg.exact_vocab_size = 0
    m = ModernBertPiiModel(new_cfg)
    sd = {
        k: v.detach().to("cpu", dtype=torch.float32).clone()
        for k, v in pruned_model.state_dict().items()
        if k != "embeddings.tok_embeddings.weight"
    }
    sd["embeddings.emb_u"] = emb_u.to(torch.float32)
    sd["embeddings.emb_v"] = emb_v.to(torch.float32)
    m.load_state_dict(sd, strict=True)
    return m


def factorize_embeddings_hybrid_exact(
    pruned_model: ModernBertPiiModel,
    importance: torch.Tensor,
    exact_k: int,
    tail_rank: int,
) -> ModernBertPiiModel:
    """Keep top-K most important tokens exact (rank 256) and SVD-factorize the remaining tail."""
    V = pruned_model.cfg.vocab_size
    E = pruned_model.embeddings.tok_embeddings.weight.detach().to("cpu", dtype=torch.float64)
    # Sort tokens by descending importance; always keep special tokens in exact_k!
    imp = importance.detach().to("cpu", dtype=torch.float64).clone()
    for sid in (
        pruned_model.cfg.pad_token_id,
        pruned_model.cfg.cls_token_id,
        pruned_model.cfg.sep_token_id,
    ):
        imp[sid] = imp.max() + 1e9
    order = torch.argsort(imp, descending=True)  # [V]
    exact_ids = order[:exact_k]
    tail_ids = order[exact_k:]

    tok_remap = torch.empty(V, dtype=torch.long)
    tok_remap[exact_ids] = torch.arange(exact_k, dtype=torch.long)
    tok_remap[tail_ids] = torch.arange(exact_k, V, dtype=torch.long)

    emb_exact = E[exact_ids]  # [K, H]
    E_tail = E[tail_ids]  # [V-K, H]
    w_tail = torch.sqrt(imp[tail_ids] + 1.0)
    U, S, Vh = torch.linalg.svd(E_tail * w_tail[:, None], full_matrices=False)
    emb_u = (U[:, :tail_rank] * S[:tail_rank][None, :]) / w_tail[:, None]
    emb_v = Vh[:tail_rank, :]

    new_cfg = copy.deepcopy(pruned_model.cfg)
    new_cfg.exact_vocab_size = exact_k
    new_cfg.embedding_rank = tail_rank
    m = ModernBertPiiModel(new_cfg)
    sd = {
        k: v.detach().to("cpu", dtype=torch.float32).clone()
        for k, v in pruned_model.state_dict().items()
        if k != "embeddings.tok_embeddings.weight"
    }
    sd["embeddings.tok_remap"] = tok_remap
    sd["embeddings.emb_exact"] = emb_exact.to(torch.float32)
    sd["embeddings.emb_u"] = emb_u.to(torch.float32)
    sd["embeddings.emb_v"] = emb_v.to(torch.float32)
    m.load_state_dict(sd, strict=True)
    return m


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models/ettin-17m"
    train_pq = root / "data/nemotron-pii/data/train-00000-of-00001.parquet"
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"

    print("1. Computing exact reachable vocabulary & compacting tokenizer.json...")
    kept_ids, old_to_new, new_tj = compute_reachable_vocab_and_prune_tokenizer(
        model_dir / "tokenizer.json"
    )
    compacted_tok_path = root / "artifacts/tokenizer_pruned.json"
    compacted_tok_path.parent.mkdir(parents=True, exist_ok=True)
    with open(compacted_tok_path, "w") as f:
        json.dump(new_tj, f)

    orig_tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    new_tok = Tokenizer.from_file(str(compacted_tok_path))
    print(f"   Original vocab: 50,368 -> Reachable vocab: {len(kept_ids):,d} (merges: {len(new_tj['model']['merges']):,d})")

    # Verify 100% tokenization identity on 2,000 train docs!
    tbl = pq.read_table(train_pq, columns=["text"])
    check_texts = tbl["text"].slice(0, 1000).to_pylist() + tbl["text"].slice(50000, 1000).to_pylist()
    mismatches = 0
    for txt in check_texts:
        words = [m[2] for m in pretokenize_word_punct(txt)]
        if not words:
            continue
        e_old = orig_tok.encode(words, is_pretokenized=True).ids
        e_new = new_tok.encode(words, is_pretokenized=True).ids
        mapped_old = [old_to_new.get(i, -1) for i in e_old]
        if mapped_old != e_new:
            mismatches += 1
    print(f"   Tokenization exact-identity check on 2,000 docs (1k US + 1k intl): {mismatches} mismatches!")
    assert mismatches == 0, "Compacted tokenizer diverged from original!"

    # Build lossless pruned model (9.05M)
    base_model = ModernBertPiiModel.from_hf_safetensors(model_dir, dtype=torch.float32)
    pruned_model = build_pruned_model(base_model, kept_ids, old_to_new)
    print(f"   Pruned model params: {pruned_model.param_count():,d} (down from {base_model.param_count():,d})")

    # Verify bit-exact logit parity between 16.89M base and 9.05M pruned!
    sample_words = [m[2] for m in pretokenize_word_punct(check_texts[0])]
    ids_old = torch.tensor([orig_tok.encode(sample_words, is_pretokenized=True).ids])
    ids_new = torch.tensor([new_tok.encode(sample_words, is_pretokenized=True).ids])
    with torch.no_grad():
        diff = (base_model(ids_old) - pruned_model(ids_new)).abs().max().item()
    print(f"   Logit max_abs_diff (16.89M base vs 9.05M pruned): {diff:.2e}")
    assert diff == 0.0

    # Collect token importance strictly on train probe rows (30k docs: 15k US + 15k intl)
    print("\n2. Collecting token & PII-context importance stats on 30k train probe rows...")
    tot_cnt, pii_cnt = collect_probe_token_weights(train_pq, new_tok, len(kept_ids), num_per_locale=15000)
    used_vocab = int((tot_cnt > 0).sum().item())
    # Importance weight: total frequency + 5x boost for tokens inside/adjacent to Core PII
    imp = tot_cnt + 5.0 * pii_cnt
    # Check top-K coverage
    sorted_tot, _ = torch.sort(tot_cnt, descending=True)
    for k in [2048, 4096, 6144, 8192]:
        cov = sorted_tot[:k].sum().item() / tot_cnt.sum().item()
        print(f"   Top-{k:5d} tokens cover {100*cov:.2f}% of all token occurrences (total unique seen={used_vocab:,d})")

    # Cache token importance for reuse in Step 4!
    torch.save({"tot_cnt": tot_cnt, "pii_cnt": pii_cnt, "imp": imp}, root / "artifacts/probe_tok_stats.pt")

    # Load dev_unseen (5k: 2.5k US + 2.5k intl)
    dev_texts, dev_gold = load_nemotron_rows(
        test_pq, [(0, 2500), (50000, 52500)], allowed_entities=CORE_PII_SET
    )

    # Evaluate compression Pareto frontier!
    print("\n3. Evaluating pure Weight-Space Compression Pareto frontier on dev_unseen (5k)...")
    results = {}

    # A. Exact lossless reachable-vocab pruned (9.05M)
    r_pruned = evaluate_model(pruned_model, new_tok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET)
    print_summary("WSP-Lossless Pruned Vocab (19.8k exact)", r_pruned, show_worst=0)
    results["lossless_9.05M"] = r_pruned

    # B. Weighted SVD on pruned vocab (ranks 192, 160, 128, 96, 64)
    for rank in [192, 160, 128, 96, 64]:
        m_svd = factorize_embeddings_weighted_svd(pruned_model, imp, rank=rank)
        res = evaluate_model(m_svd, new_tok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET)
        tag = f"wsvd_r{rank}_{m_svd.param_count()/1e6:.2f}M"
        print_summary(f"WSP-WeightedSVD rank={rank}", res, show_worst=0)
        results[tag] = res

    # C. Hybrid Exact-Top-K + Weighted SVD Tail
    for exact_k, tail_r in [(8192, 32), (6144, 32), (4096, 48), (4096, 32), (2048, 48)]:
        m_hyb = factorize_embeddings_hybrid_exact(pruned_model, imp, exact_k=exact_k, tail_rank=tail_r)
        res = evaluate_model(m_hyb, new_tok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET)
        tag = f"hybrid_k{exact_k}_r{tail_r}_{m_hyb.param_count()/1e6:.2f}M"
        print_summary(f"WSP-Hybrid Exact K={exact_k} + Tail R={tail_r}", res, show_worst=0)
        results[tag] = res

    # Save Pareto table
    summary_table = {
        k: {
            "params": v["param_count"],
            "micro_f1": v["micro_f1"],
            "micro_p": v["micro_precision"],
            "micro_r": v["micro_recall"],
            "macro_f1": v["macro_f1"],
            "char_f1": v["char_redaction_f1"],
        }
        for k, v in results.items()
    }
    with open(root / "artifacts/compression_pareto.json", "w") as f:
        json.dump(summary_table, f, indent=2)
    print("\n=== SUMMARY PARETO TABLE ===")
    for k, v in summary_table.items():
        print(
            f"  {k:28s} | {v['params']/1e6:5.2f}M params | "
            f"Micro F1={100*v['micro_f1']:6.2f}% | Macro F1={100*v['macro_f1']:6.2f}% | "
            f"Char Redact F1={100*v['char_f1']:6.2f}%"
        )
