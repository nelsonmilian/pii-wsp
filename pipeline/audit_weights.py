"""Mechanistic weight audit of ettin-17m / pruned model (no gradient steps).

Inspects:
1. Classifier weight geometry (class-vector cosine similarities, B-/I- alignment, biases).
2. Confusion matrix & failure-mode breakdown on `train` probe docs (NEVER touches final_test).
3. MLP GeGLU neuron activation profile across all 7 layers (2,688 neurons) to identify
   prunable/dead neurons for further compression & CPU speedup.
4. Tail-token error attribution on Hybrid Exact-K + Tail-SVD to optimize exact-slot selection
   purely via weight-space sensitivity (logit perturbation norm, zero gradients).
"""

from __future__ import annotations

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
    factorize_embeddings_hybrid_exact,
)
from pipeline.eval_pii import (
    decode_word_logits_to_spans,
    load_nemotron_rows,
    pretokenize_word_punct,
)
from pipeline.modernbert import ModernBertPiiModel
from pipeline.schema import CORE_PII_SET


@torch.no_grad()
def audit_classifier_geometry(model: ModernBertPiiModel) -> None:
    W = model.classifier.weight.detach().float().cpu()  # [107, 256]
    b = model.classifier.bias.detach().float().cpu()  # [107]
    id2label = model.cfg.id2label

    Wn = F.normalize(W, dim=-1)
    cos = Wn @ Wn.t()
    norms = W.norm(dim=-1)

    print("=== 1. CLASSIFIER WEIGHT GEOMETRY (107 x 256) ===")
    print(f"  Weight row norm: min={norms.min():.3f}, median={norms.median():.3f}, max={norms.max():.3f}")
    print(f"  Bias: min={b.min():.3f}, median={b.median():.3f}, max={b.max():.3f}")

    # Find most similar distinct entity pairs (high cosine similarity = confusion risk!)
    pairs = []
    for i in range(len(id2label)):
        li = id2label[i]
        if li == "O":
            continue
        ei = li.split("-", 1)[1]
        for j in range(i + 1, len(id2label)):
            lj = id2label[j]
            if lj == "O":
                continue
            ej = lj.split("-", 1)[1]
            if ei == ej:
                continue
            if ei in CORE_PII_SET or ej in CORE_PII_SET:
                pairs.append((cos[i, j].item(), li, lj))
    pairs.sort(reverse=True)
    print("  Top 20 most cosine-similar distinct-entity classifier rows (confusion subspaces):")
    for c, li, lj in pairs[:20]:
        print(f"    cos={c:+.4f}  {li:34s} <-> {lj}")

    # Also inspect bias of Core PII vs O
    o_id = next(k for k, v in id2label.items() if v == "O")
    print(f"  Bias of O: {b[o_id].item():+.4f}")


@torch.no_grad()
def audit_mlp_neurons(
    model: ModernBertPiiModel,
    tok: Tokenizer,
    texts: List[str],
    batch_size: int = 64,
    device: str = "cuda",
) -> List[torch.Tensor]:
    """Measure per-neuron RMS activation * Wo column norm across all 7 GeGLU MLPs."""
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    pad_id = model.cfg.pad_token_id
    sep_id = model.cfg.sep_token_id

    n_layers = model.cfg.num_hidden_layers
    inter = model.cfg.intermediate_size
    act_sq_sum = [torch.zeros(inter, dtype=torch.float64, device=device) for _ in range(n_layers)]
    act_abs_max = [torch.zeros(inter, dtype=torch.float32, device=device) for _ in range(n_layers)]
    tok_total = 0

    # Register forward pre-hooks on mlp.Wo to capture exact post-GeGLU neuron activations!
    handles = []
    cur_mask = [None]

    def make_hook(li: int):
        def hook(mod, inp):
            h = inp[0].float()  # [B, S, inter]
            m = cur_mask[0].unsqueeze(-1).float()  # [B, S, 1]
            hm = h * m
            act_sq_sum[li] += (hm * hm).sum(dim=(0, 1)).double()
            act_abs_max[li] = torch.maximum(act_abs_max[li], hm.abs().amax(dim=(0, 1)))
        return hook

    for li, layer in enumerate(model.layers):
        handles.append(layer.mlp.Wo.register_forward_pre_hook(make_hook(li)))

    encoded = []
    for txt in texts:
        words = [m[2] for m in pretokenize_word_punct(txt)]
        ids = tok.encode(words, is_pretokenized=True).ids if words else tok.encode("").ids
        if len(ids) > 1024:
            ids = ids[:1023] + [sep_id]
        encoded.append(ids)
    encoded.sort(key=len)

    for bs in range(0, len(encoded), batch_size):
        batch = encoded[bs : bs + batch_size]
        ml = len(batch[-1])
        ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), ml), dtype=torch.long)
        for i, seq in enumerate(batch):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        cur_mask[0] = mask.to(device)
        tok_total += int(mask.sum().item())
        _ = model(ids.to(device), cur_mask[0])

    for h in handles:
        h.remove()

    print(f"\n=== 2. MLP NEURON ACTIVITY AUDIT ({tok_total:,d} tokens across {len(texts)} probe docs) ===")
    scores_all = []
    for li, layer in enumerate(model.layers):
        rms = torch.sqrt(act_sq_sum[li] / max(1, tok_total)).float().cpu()
        wo_norm = layer.mlp.Wo.weight.detach().float().cpu().norm(dim=0)  # [inter]
        contrib = rms * wo_norm  # RMS contribution to residual stream!
        scores_all.append(contrib)
        q = torch.quantile(contrib, torch.tensor([0.05, 0.10, 0.25, 0.50, 0.90]))
        n_small = int((contrib < 0.05 * contrib.median()).sum().item())
        print(
            f"  Layer {li}: contrib quantiles [5%,10%,25%,50%,90%] = "
            f"[{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f}, {q[4]:.3f}]  "
            f"(<5% median: {n_small}/{inter})"
        )
    return scores_all


@torch.no_grad()
def audit_errors_and_confusions(
    model: ModernBertPiiModel,
    tok: Tokenizer,
    texts: List[str],
    golds: List[List[Tuple[int, int, str]]],
    device: str = "cuda",
) -> None:
    """Analyze exact failure modes (confusion pairs, boundary errors, missed spans) on probe docs."""
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    id2label = model.cfg.id2label
    pad_id = model.cfg.pad_token_id
    sep_id = model.cfg.sep_token_id

    confusions = Counter()  # (gold_lbl, pred_lbl) for overlapping spans
    pure_fp = Counter()  # pred_lbl where no gold span overlaps
    pure_fn = Counter()  # gold_lbl where no pred span overlaps
    boundary_err = Counter()  # same label, overlapping but wrong boundary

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
        logits = model(ids_t.to(device), mask_t.to(device)).float().cpu()

        for bi, (sl, orig_idx, _, wids, matches) in enumerate(batch):
            txt = texts[orig_idx]
            # Decode ALL 55 labels so we can see non-core <-> core confusions too!
            pred_all = decode_word_logits_to_spans(
                txt, matches, wids, logits[bi, :sl], id2label, allowed_entities=None
            )
            pred_core = [sp for sp in pred_all if sp.label in CORE_PII_SET]
            pset = {(sp.start, sp.end, sp.label) for sp in pred_core}
            gset = set(golds[orig_idx])

            for gs, ge, gl in gset - pset:
                # Check if any predicted span (core or non-core!) overlaps this gold span
                ov = [sp for sp in pred_all if sp.end > gs and sp.start < ge]
                if not ov:
                    pure_fn[gl] += 1
                else:
                    best = max(ov, key=lambda sp: min(sp.end, ge) - max(sp.start, gs))
                    if best.label == gl:
                        boundary_err[gl] += 1
                    else:
                        confusions[(gl, best.label)] += 1

            for ps, pe, pl in pset - gset:
                ov_g = [(gs, ge, gl) for gs, ge, gl in gset if ge > ps and gs < pe]
                if not ov_g:
                    pure_fp[pl] += 1

    print(f"\n=== 3. ERROR ANATOMY ON {len(texts)} PROBE DOCS ===")
    print(f"  Total confusions (wrong label on overlapping span): {sum(confusions.values())}")
    print(f"  Total boundary errors (right label, off boundary) : {sum(boundary_err.values())}")
    print(f"  Total pure FNs (missed completely -> predicted O) : {sum(pure_fn.values())}")
    print(f"  Total pure FPs (spurious core span on non-core/O) : {sum(pure_fp.values())}")
    print("  Top 20 label confusions (GOLD -> PRED):")
    for (gl, pl), cnt in confusions.most_common(20):
        print(f"    {gl:32s} -> {pl:32s} : {cnt:4d}")
    print("  Top 12 boundary errors:")
    for gl, cnt in boundary_err.most_common(12):
        print(f"    {gl:32s} : {cnt:4d}")
    print("  Top 12 pure FNs (predicted O):")
    for gl, cnt in pure_fn.most_common(12):
        print(f"    {gl:32s} : {cnt:4d}")
    print("  Top 12 pure FPs (predicted on non-Core/O):")
    for pl, cnt in pure_fp.most_common(12):
        print(f"    {pl:32s} : {cnt:4d}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models/ettin-17m"
    train_pq = root / "data/nemotron-pii/data/train-00000-of-00001.parquet"

    kept_ids, old_to_new, _ = compute_reachable_vocab_and_prune_tokenizer(model_dir / "tokenizer.json")
    new_tok = Tokenizer.from_file(str(root / "artifacts/tokenizer_pruned.json"))
    base_model = ModernBertPiiModel.from_hf_safetensors(model_dir, dtype=torch.float32)
    pruned = build_pruned_model(base_model, kept_ids, old_to_new)

    audit_classifier_geometry(pruned)

    # Use strictly train probe slice (5,000 balanced docs: 2.5k US + 2.5k intl from train)
    probe_texts, probe_gold = load_nemotron_rows(
        train_pq, [(45000, 47500), (95000, 97500)], allowed_entities=CORE_PII_SET
    )
    mlp_scores = audit_mlp_neurons(pruned, new_tok, probe_texts)
    torch.save(mlp_scores, root / "artifacts/mlp_neuron_contrib.pt")

    audit_errors_and_confusions(pruned, new_tok, probe_texts, probe_gold)
