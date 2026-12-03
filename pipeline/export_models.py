"""Build the two BF16 packages that `pipeline/quantize.py` turns into the shipped models.

1. Compares raw-space and LayerNorm-space weighted tail SVD for the hybrid embedding
   (exact rows for the top-K tokens, rank-R factors for the rest) at 6.47M, 6.93M, 7.09M
   and 7.39M parameters, on the unseen dev slice.
2. Reorders tokenizer IDs (`0..K-1` exact, `K..V-1` tail) so the runtime needs no remap tensor.
3. Writes `dist/model-bf16` (flagship, 6.93M) and `dist/model-lossless-9m-bf16` (9.06M):
   BF16 safetensors, `config.json` carrying the hand-written decoding rule, and a
   `tokenizer.json` without truncation.

No gradient steps. Needs `artifacts/probe_tok_stats.pt` from `pipeline/compress_analyze.py`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tokenizers import Tokenizer

from pipeline.compress_analyze import (
    build_pruned_model,
    compute_reachable_vocab_and_prune_tokenizer,
)
from pipeline.eval_pii import (
    DECODER_RULE,
    evaluate_model,
    load_nemotron_rows,
    pretokenize_word_punct,
    print_summary,
)
from pipeline.modernbert import ModernBertPiiModel
from pipeline.schema import CORE_PII_SET


def build_zero_remap_hybrid(
    pruned_model: ModernBertPiiModel,
    pruned_tok_json: dict,
    tot_cnt: torch.Tensor,
    pii_cnt: torch.Tensor,
    exact_k: int,
    tail_rank: int,
    ln_space_svd: bool = True,
    pii_boost: float = 5.0,
) -> Tuple[ModernBertPiiModel, dict]:
    """Construct a zero-remap Hybrid Exact-K + Tail-SVD model + reordered tokenizer.json.

    Token IDs in the exported tokenizer.json are ordered so:
      - IDs `0 .. exact_k - 1` -> exact 256-dim embeddings `emb_exact [K, 256]`
      - IDs `exact_k .. V - 1` -> weighted SVD factors `emb_u [V-K, R] @ emb_v [R, 256]`
    Therefore no `tok_remap` lookup buffer is needed in Python or Rust!
    """
    V, H = pruned_model.cfg.vocab_size, pruned_model.cfg.hidden_size
    E = pruned_model.embeddings.tok_embeddings.weight.detach().to("cpu", dtype=torch.float64)
    gamma = pruned_model.embeddings.norm.weight.detach().to("cpu", dtype=torch.float64)

    imp = tot_cnt.to("cpu", dtype=torch.float64) + pii_boost * pii_cnt.to("cpu", dtype=torch.float64)
    # Pin special tokens and all 256 raw byte tokens in exact_k
    pinned = {
        pruned_model.cfg.pad_token_id,
        pruned_model.cfg.cls_token_id,
        pruned_model.cfg.sep_token_id,
    }
    for t in pruned_tok_json.get("added_tokens", []):
        pinned.add(int(t["id"]))
    for i in range(min(256, V)):
        pinned.add(i)

    imp_rank = imp.clone()
    for pid in pinned:
        if pid < V:
            imp_rank[pid] = imp_rank.max() + 1e12

    order = torch.argsort(imp_rank, descending=True)  # new_id -> old_pruned_id
    exact_old = order[:exact_k]
    tail_old = order[exact_k:]

    # Map old_pruned_id -> new_reordered_id
    old_to_new = {int(old_i.item()): new_i for new_i, old_i in enumerate(order)}

    # Factorize tail rows:
    # Since `embeddings.norm` immediately applies mean-zero unit-var LayerNorm * gamma,
    # running weighted SVD on centered, unit-variance-normalized tail rows scaled by |gamma|
    # aligns the rank-R subspace directly with LayerNorm's post-norm geometry!
    E_tail = E[tail_old]  # [V-K, H]
    w_t = torch.sqrt(imp[tail_old] + 1.0)
    if ln_space_svd:
        # Center & normalize each tail row exactly as NoBiasLayerNorm does
        mu = E_tail.mean(dim=-1, keepdim=True)
        sd_row = torch.sqrt(((E_tail - mu) ** 2).mean(dim=-1, keepdim=True) + pruned_model.cfg.norm_eps)
        E_tail_ln = (E_tail - mu) / sd_row
        # Weight dimensions by |gamma|
        g_abs = gamma.abs().clamp(min=1e-4)
        U, S, Vh = torch.linalg.svd((E_tail_ln * g_abs[None, :]) * w_t[:, None], full_matrices=False)
        emb_u = (U[:, :tail_rank] * S[:tail_rank][None, :]) / w_t[:, None]
        emb_v = Vh[:tail_rank, :] / g_abs[None, :]
        # Because LayerNorm is shift & positive-scale invariant on every row,
        # LayerNorm(emb_u @ emb_v) approximates LayerNorm(E_tail) optimally in |gamma|-weighted L2!
    else:
        U, S, Vh = torch.linalg.svd(E_tail * w_t[:, None], full_matrices=False)
        emb_u = (U[:, :tail_rank] * S[:tail_rank][None, :]) / w_t[:, None]
        emb_v = Vh[:tail_rank, :]

    # Reorder tokenizer.json IDs cleanly (merges use token strings, so merges are untouched!)
    reordered_tj = copy.deepcopy(pruned_tok_json)
    reordered_tj["model"]["vocab"] = {
        tstr: old_to_new[tid] for tstr, tid in pruned_tok_json["model"]["vocab"].items()
    }
    for t in reordered_tj.get("added_tokens", []):
        t["id"] = old_to_new[int(t["id"])]
    pp = reordered_tj.get("post_processor")
    if pp and "special_tokens" in pp:
        for st_obj in pp["special_tokens"].values():
            st_obj["ids"] = [old_to_new[int(i)] for i in st_obj["ids"]]

    new_cfg = copy.deepcopy(pruned_model.cfg)
    new_cfg.exact_vocab_size = exact_k
    new_cfg.embedding_rank = tail_rank
    new_cfg.pad_token_id = old_to_new[pruned_model.cfg.pad_token_id]
    new_cfg.cls_token_id = old_to_new[pruned_model.cfg.cls_token_id]
    new_cfg.sep_token_id = old_to_new[pruned_model.cfg.sep_token_id]

    m = ModernBertPiiModel(new_cfg)
    sd = {
        k: v.detach().to("cpu", dtype=torch.float32).clone()
        for k, v in pruned_model.state_dict().items()
        if k != "embeddings.tok_embeddings.weight"
    }
    # Identity tok_remap in PyTorch (will be omitted from saved safetensors; Rust detects absence!)
    sd["embeddings.tok_remap"] = torch.arange(V, dtype=torch.long)
    sd["embeddings.emb_exact"] = E[exact_old].to(torch.float32)
    sd["embeddings.emb_u"] = emb_u.to(torch.float32)
    sd["embeddings.emb_v"] = emb_v.to(torch.float32)
    m.load_state_dict(sd, strict=True)
    return m, reordered_tj


def save_clean_package(
    model: ModernBertPiiModel,
    tok_json: dict,
    out_dir: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Save clean zero-remap safetensors + config.json + tokenizer.json for Rust `candle`."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    # The decoding rule is added to the package here and not to `model.cfg`: compression
    # candidates are compared under plain per-word argmax, so the rule cannot influence
    # which one is exported.
    with open(out_dir / "config.json", "w") as f:
        json.dump({**model.cfg.to_dict(), "decoder": dict(DECODER_RULE)}, f, indent=2)
    # Ship the tokenizer without upstream's baked-in truncation (max_length=1024) or padding:
    # the runtime owns length handling (Rust chunks long inputs, `evaluate_model` truncates
    # explicitly). With truncation left in, text past 1,024 tokens is silently never scored.
    with open(out_dir / "tokenizer.json", "w") as f:
        json.dump({**tok_json, "truncation": None, "padding": None}, f)

    tensors = {}
    total_params = 0
    for k, v in model.state_dict().items():
        if k == "embeddings.tok_remap":
            # Omit identity remap buffer: Rust uses direct slot = token_id!
            continue
        t = v.detach().to("cpu", dtype=dtype if v.is_floating_point() else v.dtype).contiguous()
        tensors[k] = t
        total_params += t.numel()
    save_file(tensors, str(out_dir / "model.safetensors"))
    return total_params


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models/ettin-17m"
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"

    kept_ids, old_to_new, pruned_tj = compute_reachable_vocab_and_prune_tokenizer(
        model_dir / "tokenizer.json"
    )
    base_model = ModernBertPiiModel.from_hf_safetensors(model_dir, dtype=torch.float32)
    pruned = build_pruned_model(base_model, kept_ids, old_to_new)

    tok_stats = torch.load(root / "artifacts/probe_tok_stats.pt", weights_only=True)
    tot_cnt, pii_cnt = tok_stats["tot_cnt"], tok_stats["pii_cnt"]

    dev_texts, dev_gold = load_nemotron_rows(
        test_pq, [(0, 2500), (50000, 52500)], allowed_entities=CORE_PII_SET
    )

    print("=== COMPARING RAW-SPACE vs LAYERNORM-SPACE WEIGHTED TAIL SVD (ZERO-REMAP) ===")
    candidates = [
        (8192, 32),   # 6.47M
        (10240, 32),  # 6.93M
        (10240, 48),  # 7.09M
        (12288, 32),  # 7.39M
    ]
    best_7m = None
    for k, r in candidates:
        for ln_sp in [False, True]:
            m, rtj = build_zero_remap_hybrid(
                pruned, pruned_tj, tot_cnt, pii_cnt, exact_k=k, tail_rank=r, ln_space_svd=ln_sp
            )
            rtok = Tokenizer.from_str(json.dumps(rtj))
            res = evaluate_model(m, rtok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET)
            mode = "LN-SVD" if ln_sp else "RawSVD"
            print(
                f"  K={k:5d} R={r:2d} [{mode:6s}] | {m.param_count()/1e6:5.2f}M | "
                f"Micro F1={100*res['micro_f1']:6.2f}% (P={100*res['micro_precision']:.2f}%, R={100*res['micro_recall']:.2f}%) | "
                f"Macro={100*res['macro_f1']:6.2f}% | Char={100*res['char_redaction_f1']:6.2f}%"
            )
            if k == 10240 and r == 32:
                if best_7m is None or res["micro_f1"] > best_7m[0]:
                    best_7m = (res["micro_f1"], mode, m, rtj, res)

    # Flagship 6.93M (~13.2 MB as BF16)
    f1_7m, mode_7m, m_7m, tj_7m, res_7m = best_7m
    p_7m = save_clean_package(m_7m, tj_7m, root / "dist/model-bf16", dtype=torch.bfloat16)
    print(f"\nExported flagship 6.93M model ({mode_7m}, {p_7m:,d} saved params, dev_unseen F1={100*f1_7m:.2f}%) -> dist/model-bf16")

    # Lossless 9.06M (~17.3 MB as BF16)
    p_9m = save_clean_package(pruned, pruned_tj, root / "dist/model-lossless-9m-bf16", dtype=torch.bfloat16)
    print(f"Exported lossless 9.06M model ({p_9m:,d} saved params) -> dist/model-lossless-9m-bf16")
