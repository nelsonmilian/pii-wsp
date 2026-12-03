"""Post-training quantization sweep (no gradient steps): BF16 -> INT8 -> Mixed Q4/Q8 -> Full Q4.

Implements clean, candle-friendly symmetric quantization stored directly inside `model.safetensors`:
- `q8`: Per-row symmetric INT8 (`q: int8 [-127..127]`, `scale: float16 [rows, 1]`).
  1D LayerNorm weights & biases remain F16/F32.
- `q4_g32`: Per-group-32 symmetric INT4 packed 2-per-byte (`q: uint8 [rows, cols//2]` storing
  `(q_hi + 8) << 4 | (q_lo + 8)` for `q in [-7..7]`, `scale: float16 [rows, cols//32]`).
- `q4_emb_q8_body`: Embeddings (`emb_exact`/`tok_embeddings`, `emb_u`) in `q4_g32`,
  4.00M transformer backbone & head in `q8`.

Reads the BF16 packages written by `pipeline/export_models.py`, sweeps every scheme on
`dev_unseen` (5k unseen docs) into `artifacts/quant_*`, then writes the three shipped
packages into `dist/`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from pipeline.eval_pii import evaluate_model, load_nemotron_rows, print_summary
from pipeline.modernbert import ModernBertPiiConfig, ModernBertPiiModel
from pipeline.schema import CORE_PII_SET


def quantize_row_int8(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 stored as U8 (+128 offset) for universal Candle compatibility."""
    wf = w.detach().to("cpu", dtype=torch.float32)
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float16)
    q_signed = torch.round(wf / scale.float()).clamp(-127, 127).to(torch.int16)
    q_u8 = (q_signed + 128).to(torch.uint8)
    return q_u8.contiguous(), scale.contiguous()


def dequantize_row_int8(q_u8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q_u8.to(torch.int16) - 128).float() * scale.float()


def quantize_group_int4(w: torch.Tensor, group_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric groupwise INT4 packed 2 values per uint8 byte (little-endian nibbles, offset +8)."""
    wf = w.detach().to("cpu", dtype=torch.float32)
    rows, cols = wf.shape
    assert cols % group_size == 0 and group_size % 2 == 0, f"Shape {wf.shape} not divisible by {group_size}"
    wg = wf.view(rows, cols // group_size, group_size)
    max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 7.0).to(torch.float16)  # [rows, num_groups, 1]
    q = torch.round(wg / scale.float()).clamp(-7, 7).to(torch.int16)  # [-7..7]
    q_flat = (q.view(rows, cols) + 8).to(torch.uint8)  # [1..15]
    lo = q_flat[:, 0::2]
    hi = q_flat[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()  # [rows, cols // 2]
    return packed, scale.squeeze(-1).contiguous()  # scale: [rows, cols // group_size]


def dequantize_group_int4(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    rows, half_cols = packed.shape
    cols = half_cols * 2
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.empty((rows, cols), dtype=torch.int16)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    return (q.float().view(rows, cols // group_size, group_size) * scale.float().unsqueeze(-1)).view(rows, cols)


def quantize_model_and_package(
    src_dir: Path,
    out_dir: Path,
    scheme: str,
    group_size: int = 32,
) -> Tuple[ModernBertPiiModel, int, int]:
    """Quantize a model package into `out_dir` and return (dequantized_eval_model, file_bytes, param_count)."""
    with open(src_dir / "config.json") as f:
        cfg_dict = json.load(f)
    sd = load_file(str(src_dir / "model.safetensors"))

    out_tensors: Dict[str, torch.Tensor] = {}
    deq_sd: Dict[str, torch.Tensor] = {}
    q_meta: Dict[str, str] = {}  # tensor_name -> "q8" | "q4_g32" | "raw"

    for k, v in sd.items():
        if v.ndim != 2 or not v.is_floating_point():
            # Keep 1D norms & biases in F32 (negligible bytes, high precision!)
            t_f32 = v.detach().to("cpu", dtype=torch.float32).contiguous()
            out_tensors[k] = t_f32
            deq_sd[k] = t_f32
            continue

        is_emb = k.startswith("embeddings.")
        # Never q4-quantize tiny [R, H] emb_v or classifier.weight unless full_q4
        if scheme == "q8":
            mode = "q8"
        elif scheme == "q4_emb_q8_body":
            if is_emb and k != "embeddings.emb_v" and (v.shape[1] % group_size == 0):
                mode = "q4"
            else:
                mode = "q8"
        elif scheme == "q4_all":
            if v.shape[1] % group_size == 0 and k != "embeddings.emb_v":
                mode = "q4"
            else:
                mode = "q8"
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

        if mode == "q8":
            q, s = quantize_row_int8(v)
            out_tensors[f"{k}.q8"] = q
            out_tensors[f"{k}.scale"] = s
            deq_sd[k] = dequantize_row_int8(q, s)
            q_meta[k] = "q8"
        else:
            p, s = quantize_group_int4(v, group_size=group_size)
            out_tensors[f"{k}.q4"] = p
            out_tensors[f"{k}.scale"] = s
            deq_sd[k] = dequantize_group_int4(p, s, group_size=group_size)
            q_meta[k] = f"q4_g{group_size}"

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_out = copy.deepcopy(cfg_dict)
    cfg_out["quantization"] = {
        "scheme": scheme,
        "group_size": group_size,
        "tensors": q_meta,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg_out, f, indent=2)
    # Copy tokenizer.json
    (out_dir / "tokenizer.json").write_bytes((src_dir / "tokenizer.json").read_bytes())

    st_path = out_dir / "model.safetensors"
    save_file(out_tensors, str(st_path))
    file_bytes = st_path.stat().st_size

    # Build dequantized PyTorch model for exact evaluation
    cfg = ModernBertPiiConfig.from_hf_config(out_dir / "config.json")
    model = ModernBertPiiModel(cfg)
    if cfg.exact_vocab_size > 0 and "embeddings.tok_remap" not in deq_sd:
        deq_sd["embeddings.tok_remap"] = torch.arange(cfg.vocab_size, dtype=torch.long)
    model.load_state_dict(deq_sd, strict=True)
    return model, file_bytes, model.param_count()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    test_pq = root / "data/nemotron-pii/data/test-00000-of-00001.parquet"

    # Evaluate on dev_unseen (5k docs) to choose best quantized builds cleanly
    dev_texts, dev_gold = load_nemotron_rows(
        test_pq, [(0, 2500), (50000, 52500)], allowed_entities=CORE_PII_SET
    )

    summary = {}
    for base_name, src_dir in [
        ("flagship_6.93M", root / "dist/model-bf16"),
        ("lossless_9.06M", root / "dist/model-lossless-9m-bf16"),
    ]:
        orig_mb = (src_dir / "model.safetensors").stat().st_size / (1024 * 1024)
        print(f"\n=== QUANTIZING {base_name} (BF16 = {orig_mb:.2f} MB) ===")
        tok = Tokenizer.from_file(str(src_dir / "tokenizer.json"))
        for scheme in ["q8", "q4_emb_q8_body", "q4_all"]:
            out_dir = root / "artifacts" / f"quant_{base_name}_{scheme}"
            m_q, fbytes, pcnt = quantize_model_and_package(src_dir, out_dir, scheme=scheme, group_size=32)
            # Schemes are compared under plain per-word argmax (`decoder={}`), so the sweep
            # measures quantization alone and not the decoding rule in the package config.
            res = evaluate_model(
                m_q, tok, dev_texts, dev_gold, allowed_entities=CORE_PII_SET, dtype=torch.float32, decoder={}
            )
            mb = fbytes / (1024 * 1024)
            print(
                f"  {scheme:15s} | {mb:5.2f} MB ({orig_mb/mb:.2f}x smaller) | "
                f"Micro F1={100*res['micro_f1']:6.2f}% (P={100*res['micro_precision']:.2f}%, R={100*res['micro_recall']:.2f}%) | "
                f"Macro={100*res['macro_f1']:6.2f}% | Char={100*res['char_redaction_f1']:6.2f}%"
            )
            summary[f"{base_name}_{scheme}"] = {
                "params": pcnt,
                "size_bytes": fbytes,
                "size_mb": round(mb, 3),
                "micro_f1": res["micro_f1"],
                "micro_precision": res["micro_precision"],
                "micro_recall": res["micro_recall"],
                "macro_f1": res["macro_f1"],
                "char_redaction_f1": res["char_redaction_f1"],
            }

    with open(root / "artifacts/quantization_dev_sweep.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved quantization sweep to artifacts/quantization_dev_sweep.json")

    # The shipped packages. Q8 costs under 0.1 F1 on dev for both sizes; Q4 embeddings with a
    # Q8 body is the smallest build that stays usable; Q4 everywhere is not (see the sweep).
    print("\n=== PACKAGING THE SHIPPED MODELS ===")
    for src, scheme, dst in [
        ("dist/model-bf16", "q8", "dist/model"),
        ("dist/model-lossless-9m-bf16", "q8", "dist/model-lossless-9m"),
        ("dist/model-bf16", "q4_emb_q8_body", "dist/model-ultra-5mb"),
    ]:
        _, fbytes, pcnt = quantize_model_and_package(root / src, root / dst, scheme=scheme, group_size=32)
        print(f"  {src} --{scheme}--> {dst} | {pcnt:,d} params | {fbytes/1024/1024:.2f} MB")
