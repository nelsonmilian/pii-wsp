"""Weight-editing experiments (no gradient steps).

This is the project's attempt at weight-space programming: reading the weights and writing
new ones by hand. Techniques 1 and 2 trailed the simpler frequency-weighted selection that
shipped, and technique 3 lowered dev F1, so none of these edits is in the shipped packages
(see docs/EXPERIMENT_REPORT.md, sections 3 and 4). The three techniques:
1. Layer-0 Metric-Aware SVD (`M_d = |gamma_d| * sqrt(||Wqkv_0[:,d]||^2 + ||Wi_0[:,d]||^2)`):
   Reads `embeddings.norm.weight` and Layer-0's projection matrices so the low-rank tail
   subspace preserves the exact directions Layer 0 reads.
2. Iterative Residual-Error-Optimal Exact-Top-K Selection:
   Solves `min sum_{i not in K} w_i * ||(E_i - E_hat_i) * M||_2^2` via alternating exact-subset
   selection and metric-weighted tail SVD (3 iterations, closed-form linear algebra),
   always protecting all 256 byte tokens + special tokens.
   Also builds clean zero-remap compacted `tokenizer.json` where IDs `0..K-1` are exact
   and `K..V-1` are tail-factorized.
3. Surgical classifier weight & bias edits (Experiment 8 style, zero gradients):
   Computes mean-difference failure directions `v_c = norm(mean(h_FN_c) - mean(h_FP_c))`
   and logit-margin shifts from forward passes on `train` probe docs, applying sparse,
   bounded edits to `classifier.weight` / `classifier.bias` and verifying out-of-sample
   generalization on `dev_unseen`.
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from pipeline.compress_analyze import (
    build_pruned_model,
    compute_reachable_vocab_and_prune_tokenizer,
)
from pipeline.eval_pii import (
    decode_word_logits_to_spans,
    evaluate_model,
    load_nemotron_rows,
    pretokenize_word_punct,
    print_summary,
)
from pipeline.modernbert import ModernBertPiiModel
from pipeline.schema import CORE_PII_SET


def compute_layer0_input_metric(model: ModernBertPiiModel) -> torch.Tensor:
    """Read Layer-0 weight matrices to compute exact per-dimension sensitivity metric M [H]."""
    gamma = model.embeddings.norm.weight.detach().to("cpu", dtype=torch.float64).abs()  # [H]
    wqkv = model.layers[0].attn.Wqkv.weight.detach().to("cpu", dtype=torch.float64)  # [3H, H]
    wi = model.layers[0].mlp.Wi.weight.detach().to("cpu", dtype=torch.float64)  # [2I, H]
    col_energy = torch.sqrt((wqkv * wqkv).sum(dim=0) + (wi * wi).sum(dim=0))  # [H]
    M = gamma * col_energy
    M = M / M.mean().clamp(min=1e-8)
    return M


def build_optimal_hybrid_model(
    pruned_model: ModernBertPiiModel,
    tot_cnt: torch.Tensor,
    pii_cnt: torch.Tensor,
    exact_k: int,
    tail_rank: int,
    n_iters: int = 3,
    use_layer0_metric: bool = True,
    pii_boost: float = 10.0,
) -> Tuple[ModernBertPiiModel, torch.Tensor, torch.Tensor]:
    """Iterative residual-error-optimal Hybrid Exact-K + Layer-0 Metric-Weighted Tail SVD.

    Returns (compressed_model, exact_ids, tail_ids) — all zero gradients!
    """
    V, H = pruned_model.cfg.vocab_size, pruned_model.cfg.hidden_size
    E = pruned_model.embeddings.tok_embeddings.weight.detach().to("cpu", dtype=torch.float64)
    # Normalize rows first (embeddings immediately pass through NoBiasLayerNorm!)
    E_centered = E - E.mean(dim=-1, keepdim=True)
    E_std = torch.sqrt((E_centered * E_centered).mean(dim=-1, keepdim=True) + pruned_model.cfg.norm_eps)
    E_ln = E_centered / E_std

    M = compute_layer0_input_metric(pruned_model) if use_layer0_metric else torch.ones(H, dtype=torch.float64)
    w_tok = (tot_cnt.to("cpu", dtype=torch.float64) + pii_boost * pii_cnt.to("cpu", dtype=torch.float64))

    # Always pin special tokens and first 256 byte-level tokens (single ASCII/bytes) in exact_k!
    pinned = set()
    for sid in (
        pruned_model.cfg.pad_token_id,
        pruned_model.cfg.cls_token_id,
        pruned_model.cfg.sep_token_id,
    ):
        pinned.add(sid)
    # Pin all single-character / very short common tokens (id < 260 in OLMo BPE are raw bytes!)
    for i in range(min(260, V)):
        pinned.add(i)

    # Initial selection by importance w_tok
    imp = w_tok.clone()
    for pid in pinned:
        imp[pid] = imp.max() + 1e12
    order = torch.argsort(imp, descending=True)
    exact_ids = order[:exact_k]
    tail_ids = order[exact_k:]

    # Alternating optimization in weight space (closed-form SVD + residual selection)
    for it in range(n_iters):
        # Fit metric-weighted SVD on current tail in LayerNorm+Layer0 metric space
        E_tail = E[tail_ids]  # [V-K, H]
        w_t = torch.sqrt(w_tok[tail_ids] + 1.0)
        E_tail_wm = (E_tail * M[None, :]) * w_t[:, None]
        U, S, Vh = torch.linalg.svd(E_tail_wm, full_matrices=False)
        V_r = Vh[:tail_rank, :]  # [R, H] in M-metric space

        if it == n_iters - 1:
            break

        # Compute exact weighted reconstruction error of EVERY token if placed in the tail subspace!
        # Project E * M onto V_r
        EM = E * M[None, :]  # [V, H]
        EM_hat = (EM @ V_r.t()) @ V_r  # [V, H]
        # Scale by inverse row norm of E so LayerNorm amplification is accounted for!
        rel_err_sq = ((EM - EM_hat) ** 2).sum(dim=-1) / (E_std.squeeze(-1) ** 2 + 1e-8)
        cost = (w_tok + 0.05) * rel_err_sq
        for pid in pinned:
            cost[pid] = cost.max() + 1e12
        order = torch.argsort(cost, descending=True)
        exact_ids = order[:exact_k]
        tail_ids = order[exact_k:]

    # Final tail factorization in original E space (unweighting both w_t and M!)
    E_tail = E[tail_ids]
    w_t = torch.sqrt(w_tok[tail_ids] + 1.0)
    U, S, Vh = torch.linalg.svd((E_tail * M[None, :]) * w_t[:, None], full_matrices=False)
    emb_u = (U[:, :tail_rank] * S[:tail_rank][None, :]) / w_t[:, None]  # [V-K, R]
    emb_v = Vh[:tail_rank, :] / M[None, :]  # [R, H]

    # Build model with tok_remap (and later we can fold tok_remap directly into tokenizer.json IDs!)
    tok_remap = torch.empty(V, dtype=torch.long)
    tok_remap[exact_ids] = torch.arange(exact_k, dtype=torch.long)
    tok_remap[tail_ids] = torch.arange(exact_k, V, dtype=torch.long)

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
    sd["embeddings.emb_exact"] = E[exact_ids].to(torch.float32)
    sd["embeddings.emb_u"] = emb_u.to(torch.float32)
    sd["embeddings.emb_v"] = emb_v.to(torch.float32)
    m.load_state_dict(sd, strict=True)
    return m, exact_ids, tail_ids


@torch.no_grad()
def collect_classifier_failure_stats(
    model: ModernBertPiiModel,
    tok: Tokenizer,
    texts: List[str],
    golds: List[List[Tuple[int, int, str]]],
    device: str = "cuda",
) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
    """Run strictly gradient-free forward passes on train probe docs to collect pre-classifier
    feature vectors `feat [256]` on FN, FP, and TP words for each Core PII class.
    """
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    id2label = model.cfg.id2label
    label2id = {v: k for k, v in id2label.items()}
    o_id = label2id["O"]
    pad_id = model.cfg.pad_token_id
    sep_id = model.cfg.sep_token_id

    fn_feats: Dict[int, List[torch.Tensor]] = defaultdict(list)
    fp_feats: Dict[int, List[torch.Tensor]] = defaultdict(list)
    tp_feats: Dict[int, List[torch.Tensor]] = defaultdict(list)

    # Also track per-class FN/FP counts & logit gaps for bias calibration
    fn_gaps: Dict[int, List[float]] = defaultdict(list)
    fp_gaps: Dict[int, List[float]] = defaultdict(list)

    batch_size = 64
    indexed = []
    for idx, txt in enumerate(texts):
        matches = pretokenize_word_punct(txt)
        words = [m[2] for m in matches]
        enc = tok.encode(words, is_pretokenized=True) if words else tok.encode("")
        ids, wids = enc.ids, enc.word_ids
        if len(ids) > 1024:
            ids = ids[:1023] + [sep_id]
            wids = wids[:1023] + [None]
        indexed.append((len(ids), idx, ids, wids, matches))
    indexed.sort(key=lambda x: x[0])

    for bs in range(0, len(indexed), batch_size):
        batch = indexed[bs : bs + batch_size]
        ml = batch[-1][0]
        ids_t = torch.full((len(batch), ml), pad_id, dtype=torch.long)
        mask_t = torch.zeros((len(batch), ml), dtype=torch.long)
        for bi, (sl, _, ids, _, _) in enumerate(batch):
            ids_t[bi, :sl] = torch.tensor(ids, dtype=torch.long)
            mask_t[bi, :sl] = 1
        feats_b = model.forward_features(ids_t.to(device), mask_t.to(device)).float()
        logits_b = model.classifier(feats_b.to(model.classifier.weight.dtype)).float().cpu()
        feats_cpu = feats_b.cpu()

        for bi, (sl, orig_idx, _, wids, matches) in enumerate(batch):
            gold_spans = golds[orig_idx]
            # Build word-level gold BIO labels for Core PII
            by_w: Dict[int, List[int]] = {}
            for ti, w in enumerate(wids[:sl]):
                if w is not None:
                    by_w.setdefault(w, []).append(ti)

            for wid, tidxs in by_w.items():
                ws, we, _ = matches[wid]
                # Find gold entity covering this word
                gold_ent = None
                is_begin = False
                for gs, ge, gl in gold_spans:
                    if we > gs and ws < ge:
                        gold_ent = gl
                        is_begin = ws <= gs
                        break

                w_feat = feats_cpu[bi, tidxs].mean(dim=0)
                w_logit = logits_b[bi, tidxs].mean(dim=0)
                pred_id = int(w_logit.argmax().item())
                pred_lbl = id2label[pred_id]
                pred_ent = pred_lbl.split("-", 1)[1] if "-" in pred_lbl else None

                if gold_ent is not None:
                    g_lbl = f"{'B' if is_begin else 'I'}-{gold_ent}"
                    if g_lbl not in label2id:
                        g_lbl = f"B-{gold_ent}"
                    gid = label2id[g_lbl]
                    if pred_ent == gold_ent:
                        if len(tp_feats[gid]) < 500:
                            tp_feats[gid].append(w_feat)
                    else:
                        fn_feats[gid].append(w_feat)
                        fn_gaps[gid].append(float(w_logit[pred_id] - w_logit[gid]))
                        if pred_ent in CORE_PII_SET:
                            fp_feats[pred_id].append(w_feat)
                            fp_gaps[pred_id].append(float(w_logit[pred_id] - w_logit[gid]))
                else:
                    if pred_ent in CORE_PII_SET:
                        fp_feats[pred_id].append(w_feat)
                        fp_gaps[pred_id].append(float(w_logit[pred_id] - w_logit[o_id]))

    return fn_feats, fp_feats, tp_feats


def apply_surgical_classifier_edit(
    model: ModernBertPiiModel,
    fn_feats: Dict[int, List[torch.Tensor]],
    fp_feats: Dict[int, List[torch.Tensor]],
    alpha_w: float = 0.08,
    alpha_b: float = 0.3,
    min_errors: int = 8,
) -> Tuple[ModernBertPiiModel, Dict]:
    """Surgical hand-written edit to `classifier.weight` & `classifier.bias` (zero gradients).

    For each Core PII class row `c` with sufficient systematic errors:
    - Computes contrastive failure direction `d_c = normalize(mean(h_FN_c) - mean(h_FP_c))`
    - Nudges `W[c] += alpha_w * d_c` (projected to preserve row norm!)
    - Adjusts `b[c]` proportionally to `log((1 + #FN_c) / (1 + #FP_c))`
    """
    edited = copy.deepcopy(model).to("cpu", dtype=torch.float32)
    W = edited.classifier.weight.data
    b = edited.classifier.bias.data
    id2label = edited.cfg.id2label

    stats = {"edited_rows": 0, "edited_weights": 0, "details": []}
    for cid, lbl in id2label.items():
        if "-" not in lbl:
            continue
        ent = lbl.split("-", 1)[1]
        if ent not in CORE_PII_SET:
            continue
        fns = fn_feats.get(cid, [])
        fps = fp_feats.get(cid, [])
        if len(fns) + len(fps) < min_errors:
            continue

        # Direction edit if both FN and FP exist (or only one)
        d = torch.zeros_like(W[cid])
        if len(fns) >= 4:
            d = d + F.normalize(torch.stack(fns).mean(dim=0), dim=0)
        if len(fps) >= 4:
            d = d - F.normalize(torch.stack(fps).mean(dim=0), dim=0)
        if d.norm() > 1e-6 and alpha_w != 0.0:
            d = F.normalize(d, dim=0)
            orig_norm = W[cid].norm()
            W[cid] = W[cid] + alpha_w * orig_norm * d
            # Preserve original row norm to keep softmax temperature stable
            W[cid] = W[cid] * (orig_norm / W[cid].norm())
            stats["edited_weights"] += W[cid].numel()

        if alpha_b != 0.0:
            import math
            ratio = math.log((len(fns) + 10.0) / (len(fps) + 10.0))
            delta_b = max(-1.5, min(1.5, alpha_b * ratio))
            b[cid] = b[cid] + delta_b
            stats["edited_weights"] += 1

        stats["edited_rows"] += 1
        stats["details"].append((lbl, len(fns), len(fps), float(b[cid].item())))

    return edited, stats


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models/ettin-17m"
    train_pq = root / "data/nemotron-pii/data/train-00000-of-00001.parquet"
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"

    kept_ids, old_to_new, _ = compute_reachable_vocab_and_prune_tokenizer(model_dir / "tokenizer.json")
    new_tok = Tokenizer.from_file(str(root / "artifacts/tokenizer_pruned.json"))
    base_model = ModernBertPiiModel.from_hf_safetensors(model_dir, dtype=torch.float32)
    pruned = build_pruned_model(base_model, kept_ids, old_to_new)

    tok_stats = torch.load(root / "artifacts/probe_tok_stats.pt", weights_only=True)
    tot_cnt, pii_cnt = tok_stats["tot_cnt"], tok_stats["pii_cnt"]

    # Load dev_unseen (5k: 2.5k US + 2.5k intl)
    dev_texts, dev_gold = load_nemotron_rows(
        test_pq, [(0, 2500), (50000, 52500)], allowed_entities=CORE_PII_SET
    )

    print("=== PART A: LAYER-0 METRIC + ITERATIVE RESIDUAL-OPTIMAL HYBRID COMPRESSION ===")
    configs = [
        (4096, 48),   # 5.81M
        (6144, 32),   # 6.01M
        (8192, 32),   # 6.47M
        (8192, 48),   # 6.66M
        (10240, 32),  # 6.93M
        (10240, 48),  # 7.09M
        (12288, 24),  # 7.31M
    ]
    best_models = {}
    for k, r in configs:
        m_opt, _, _ = build_optimal_hybrid_model(
            pruned, tot_cnt, pii_cnt, exact_k=k, tail_rank=r, n_iters=3, use_layer0_metric=True
        )
        res = evaluate_model(m_opt, new_tok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET)
        tag = f"opt_k{k}_r{r}"
        print(
            f"  {tag:16s} | {m_opt.param_count()/1e6:5.2f}M params | "
            f"Micro F1={100*res['micro_f1']:6.2f}% (P={100*res['micro_precision']:.2f}%, R={100*res['micro_recall']:.2f}%) | "
            f"Macro={100*res['macro_f1']:6.2f}% | Char={100*res['char_redaction_f1']:6.2f}%"
        )
        best_models[tag] = (m_opt, res)

    print("\n=== PART B: SURGICAL CLASSIFIER WEIGHT-SPACE EDITING (ZERO GRADIENTS) ===")
    # Diagnose strictly on train probe slice (5,000 docs: 2.5k US + 2.5k intl from train)
    probe_texts, probe_gold = load_nemotron_rows(
        train_pq, [(45000, 47500), (95000, 97500)], allowed_entities=CORE_PII_SET
    )

    # Test surgical edits on BOTH our ultra-compact 6.47M model AND our lossless 9.06M model!
    for label, target_m in [
        ("lossless_9.06M", pruned),
        ("opt_k8192_r32_6.47M", best_models["opt_k8192_r32"][0]),
        ("opt_k10240_r32_6.93M", best_models["opt_k10240_r32"][0]),
    ]:
        print(f"\n--- Surgical classifier editing on {label} ({target_m.param_count():,d} params) ---")
        fn_f, fp_f, tp_f = collect_classifier_failure_stats(target_m, new_tok, probe_texts, probe_gold)
        for aw, ab in [(0.04, 0.0), (0.08, 0.0), (0.12, 0.0), (0.04, 0.4), (0.08, 0.4), (0.0, 0.5)]:
            ed_m, estats = apply_surgical_classifier_edit(target_m, fn_f, fp_f, alpha_w=aw, alpha_b=ab)
            res = evaluate_model(ed_m, new_tok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET)
            pct = 100.0 * estats["edited_weights"] / target_m.param_count()
            print(
                f"  alpha_w={aw:.2f} alpha_b={ab:.2f} (edited {estats['edited_weights']:,d} wts = {pct:.3f}%) | "
                f"Micro F1={100*res['micro_f1']:6.2f}% (P={100*res['micro_precision']:.2f}%, R={100*res['micro_recall']:.2f}%) | "
                f"Macro={100*res['macro_f1']:6.2f}% | Char={100*res['char_redaction_f1']:6.2f}%"
            )
