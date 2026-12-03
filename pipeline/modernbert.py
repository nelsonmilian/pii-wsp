"""Pure-PyTorch ModernBERT Token Classifier supporting standard and factorized/pruned embeddings.

Mirrors the Rust `candle` implementation 1-to-1 for exact parity and transparent
weight inspection and editing (no `transformers` runtime dependency required).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class ModernBertPiiConfig:
    vocab_size: int = 50368
    hidden_size: int = 256
    num_hidden_layers: int = 7
    num_attention_heads: int = 4
    intermediate_size: int = 384
    local_attention: int = 128
    global_attn_every_n_layers: int = 3
    global_rope_theta: float = 160000.0
    local_rope_theta: float = 160000.0
    norm_eps: float = 1e-5
    pad_token_id: int = 50283
    cls_token_id: int = 50281
    sep_token_id: int = 50282
    id2label: Dict[int, str] = None
    # Factorized embedding option: if > 0, tok_embeddings is stored as
    # `emb_u [vocab_size, embedding_rank]` and `emb_v [embedding_rank, hidden_size]`
    embedding_rank: int = 0
    # Split exact + low-rank embedding option:
    # If exact_vocab_size > 0, tokens with id < exact_vocab_size use `emb_exact [exact_vocab_size, hidden_size]`
    # and remaining tokens use `emb_u [vocab_size - exact_vocab_size, embedding_rank] @ emb_v [embedding_rank, hidden_size]`
    # (or remapped via `token_to_exact_idx` / direct ordering in pruned vocab).
    # Keep architecture super clean & Candle-friendly:
    # Mode 1: standard (`embedding_rank == 0`): single `tok_embeddings [V, H]`
    # Mode 2: factorized (`embedding_rank > 0` and `exact_vocab_size == 0`): `emb_u [V, R]` + `emb_v [R, H]`
    # Mode 3: hybrid_exact (`exact_vocab_size > 0`): `tok_remap` maps orig_id -> slot;
    #   slots [0..exact_vocab_size) use `emb_exact [exact_vocab_size, H]`
    #   slots [exact_vocab_size..V) use `emb_u [V - exact_vocab_size, R] @ emb_v [R, H]`
    exact_vocab_size: int = 0
    # Optional per-layer MLP intermediate sizes (for structured neuron pruning)
    layer_intermediate_sizes: Optional[List[int]] = None
    # Optional decoding rule applied to the logits (`glued_transition_scores` in eval_pii.py);
    # not part of the network. None = plain per-word argmax.
    decoder: Optional[Dict[str, float]] = None

    @property
    def num_labels(self) -> int:
        return len(self.id2label)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf_config(cls, path: str | Path) -> "ModernBertPiiConfig":
        with open(path) as f:
            raw = json.load(f)
        rope = raw.get("rope_parameters", {})
        g_theta = rope.get("full_attention", {}).get(
            "rope_theta", raw.get("global_rope_theta", 160000.0)
        )
        l_theta = rope.get("sliding_attention", {}).get(
            "rope_theta", raw.get("local_rope_theta", 160000.0)
        )
        id2label = {int(k): v for k, v in raw["id2label"].items()}
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            intermediate_size=raw["intermediate_size"],
            local_attention=raw.get("local_attention", 128),
            global_attn_every_n_layers=raw.get("global_attn_every_n_layers", 3),
            global_rope_theta=float(g_theta),
            local_rope_theta=float(l_theta),
            norm_eps=float(raw.get("norm_eps", raw.get("layer_norm_eps", 1e-5))),
            pad_token_id=int(raw.get("pad_token_id", 50283)),
            cls_token_id=int(raw.get("cls_token_id", 50281)),
            sep_token_id=int(raw.get("sep_token_id", 50282)),
            id2label=id2label,
            embedding_rank=int(raw.get("embedding_rank", 0)),
            exact_vocab_size=int(raw.get("exact_vocab_size", 0)),
            layer_intermediate_sizes=raw.get("layer_intermediate_sizes"),
            decoder=raw.get("decoder"),
        )

    def to_dict(self) -> dict:
        return {
            "model_type": "modernbert_pii",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "intermediate_size": self.intermediate_size,
            "local_attention": self.local_attention,
            "global_attn_every_n_layers": self.global_attn_every_n_layers,
            "global_rope_theta": self.global_rope_theta,
            "local_rope_theta": self.local_rope_theta,
            "norm_eps": self.norm_eps,
            "pad_token_id": self.pad_token_id,
            "cls_token_id": self.cls_token_id,
            "sep_token_id": self.sep_token_id,
            "embedding_rank": self.embedding_rank,
            "exact_vocab_size": self.exact_vocab_size,
            "layer_intermediate_sizes": self.layer_intermediate_sizes,
            "id2label": {str(k): v for k, v in sorted(self.id2label.items())},
            "label2id": {v: k for k, v in sorted(self.id2label.items())},
            **({"decoder": self.decoder} if self.decoder else {}),
        }


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, S, D], cos, sin: [1, 1, S, D]
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [S, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [S, D]
    cos = emb.cos().to(dtype)[None, None, :, :]
    sin = emb.sin().to(dtype)[None, None, :, :]
    return cos, sin


class NoBiasLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.weight, None, self.eps)


class ModernBertEmbeddings(nn.Module):
    def __init__(self, cfg: ModernBertPiiConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.exact_vocab_size > 0:
            # Hybrid exact (frequent/PII tokens) + low-rank (tail tokens)
            self.register_buffer("tok_remap", torch.zeros(cfg.vocab_size, dtype=torch.long))
            self.emb_exact = nn.Parameter(torch.empty(cfg.exact_vocab_size, cfg.hidden_size))
            tail_n = cfg.vocab_size - cfg.exact_vocab_size
            self.emb_u = nn.Parameter(torch.empty(tail_n, cfg.embedding_rank))
            self.emb_v = nn.Parameter(torch.empty(cfg.embedding_rank, cfg.hidden_size))
        elif cfg.embedding_rank > 0:
            self.emb_u = nn.Parameter(torch.empty(cfg.vocab_size, cfg.embedding_rank))
            self.emb_v = nn.Parameter(torch.empty(cfg.embedding_rank, cfg.hidden_size))
        else:
            self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.norm = NoBiasLayerNorm(cfg.hidden_size, eps=cfg.norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.cfg.exact_vocab_size > 0:
            slots = self.tok_remap[input_ids]  # [B, S]
            k = self.cfg.exact_vocab_size
            is_exact = slots < k
            out = torch.empty(
                (*input_ids.shape, self.cfg.hidden_size),
                device=input_ids.device,
                dtype=self.emb_exact.dtype,
            )
            if is_exact.any():
                out[is_exact] = self.emb_exact[slots[is_exact]]
            if (~is_exact).any():
                tail_slots = slots[~is_exact] - k
                out[~is_exact] = F.linear(self.emb_u[tail_slots], self.emb_v.t())
            return self.norm(out)
        elif self.cfg.embedding_rank > 0:
            x = F.embedding(input_ids, self.emb_u)
            x = torch.matmul(x, self.emb_v)
            return self.norm(x)
        else:
            return self.norm(self.tok_embeddings(input_ids))


class ModernBertAttention(nn.Module):
    def __init__(self, cfg: ModernBertPiiConfig, layer_idx: int):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.hidden_size = cfg.hidden_size
        self.is_global = (layer_idx % cfg.global_attn_every_n_layers) == 0
        self.Wqkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.Wo = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, S, D = x.shape
        qkv = self.Wqkv(x).view(B, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, S, H, Dh]
        q = q.transpose(1, 2)  # [B, H, S, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)

        if return_attn:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale + attn_bias
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            ctx = torch.matmul(probs, v)
        else:
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            probs = None

        ctx = ctx.transpose(1, 2).contiguous().view(B, S, D)
        return self.Wo(ctx), probs


class ModernBertMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.Wi = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.Wo = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(F.gelu(inp) * gate)


class ModernBertLayer(nn.Module):
    def __init__(self, cfg: ModernBertPiiConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = None if layer_idx == 0 else NoBiasLayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.attn = ModernBertAttention(cfg, layer_idx)
        self.mlp_norm = NoBiasLayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        inter = (
            cfg.layer_intermediate_sizes[layer_idx]
            if cfg.layer_intermediate_sizes is not None
            else cfg.intermediate_size
        )
        self.mlp = ModernBertMLP(cfg.hidden_size, inter)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = x if self.attn_norm is None else self.attn_norm(x)
        attn_out, probs = self.attn(h, cos, sin, attn_bias, return_attn=return_attn)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, probs


class ModernBertPiiModel(nn.Module):
    def __init__(self, cfg: ModernBertPiiConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = ModernBertEmbeddings(cfg)
        self.layers = nn.ModuleList(
            [ModernBertLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        )
        self.final_norm = NoBiasLayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.head_dense = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.head_norm = NoBiasLayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.classifier = nn.Linear(cfg.hidden_size, cfg.num_labels, bias=True)

    def _build_masks(
        self, attention_mask: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # attention_mask: [B, S] with 1 for real tokens, 0 for padding
        B, S = attention_mask.shape
        device = attention_mask.device
        neg_inf = torch.finfo(dtype).min

        # Global mask: [B, 1, S, S]
        # Prevent all-(-inf) rows for padded query positions (which cause NaN in CUDA SDPA
        # and then leak via 0.0 * NaN into real tokens in subsequent layers).
        # Real queries never attend to padded keys; padded queries may safely attend to pos 0 ([CLS]).
        pad_key = (attention_mask == 0)[:, None, None, :]  # [B, 1, 1, S]
        pad_query = (attention_mask == 0)[:, None, :, None]  # [B, 1, S, 1]
        global_bias = torch.zeros((B, 1, S, S), device=device, dtype=dtype)
        global_bias = global_bias.masked_fill(pad_key, neg_inf)

        # Sliding window mask: |i - j| <= local_attention // 2 (ModernBERT: local_attention=128 -> radius 64)
        half_w = self.cfg.local_attention // 2
        idx = torch.arange(S, device=device)
        dist = (idx[:, None] - idx[None, :]).abs()  # [S, S]
        outside_window = (dist > half_w)[None, None, :, :]
        local_bias = global_bias.masked_fill(outside_window, neg_inf)
        # Ensure padded query rows have at least one unmasked entry (self-position) to avoid NaN softmax
        self_diag = torch.eye(S, device=device, dtype=torch.bool)[None, None, :, :]
        local_bias = local_bias.masked_fill(pad_query & self_diag, 0.0)
        global_bias = global_bias.masked_fill(pad_query & self_diag, 0.0)
        return global_bias, local_bias

    def forward_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_internals: bool = False,
    ):
        B, S = input_ids.shape
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones((B, S), device=device, dtype=torch.long)

        x = self.embeddings(input_ids)
        dtype = x.dtype
        global_bias, local_bias = self._build_masks(attention_mask, dtype)

        cos_g, sin_g = _build_rope_cache(
            S, self.cfg.head_dim, self.cfg.global_rope_theta, device, dtype
        )
        if self.cfg.local_rope_theta == self.cfg.global_rope_theta:
            cos_l, sin_l = cos_g, sin_g
        else:
            cos_l, sin_l = _build_rope_cache(
                S, self.cfg.head_dim, self.cfg.local_rope_theta, device, dtype
            )

        hiddens = [x] if return_internals else None
        attns = [] if return_internals else None
        for layer in self.layers:
            if layer.attn.is_global:
                x, probs = layer(x, cos_g, sin_g, global_bias, return_attn=return_internals)
            else:
                x, probs = layer(x, cos_l, sin_l, local_bias, return_attn=return_internals)
            if return_internals:
                hiddens.append(x)
                attns.append(probs)

        x = self.final_norm(x)
        feat = self.head_norm(F.gelu(self.head_dense(x)))
        if return_internals:
            return feat, hiddens, attns
        return feat

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_internals: bool = False,
    ):
        if return_internals:
            feat, hiddens, attns = self.forward_features(
                input_ids, attention_mask, return_internals=True
            )
            return self.classifier(feat), feat, hiddens, attns
        feat = self.forward_features(input_ids, attention_mask, return_internals=False)
        return self.classifier(feat)

    def param_count(self) -> int:
        # Count all parameters (and any integer remap lookup buffers separately if requested)
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_hf_safetensors(
        cls, model_dir: str | Path, dtype: torch.dtype = torch.float32
    ) -> "ModernBertPiiModel":
        model_dir = Path(model_dir)
        cfg = ModernBertPiiConfig.from_hf_config(model_dir / "config.json")
        model = cls(cfg)
        sd = load_file(str(model_dir / "model.safetensors"))

        mapped = {}
        for k, v in sd.items():
            v_cast = v.to(dtype) if v.is_floating_point() else v
            if k.startswith("model."):
                nk = k[len("model.") :]
            elif k.startswith("head.dense."):
                nk = "head_dense." + k[len("head.dense.") :]
            elif k.startswith("head.norm."):
                nk = "head_norm." + k[len("head.norm.") :]
            else:
                nk = k
            mapped[nk] = v_cast

        missing, unexpected = model.load_state_dict(mapped, strict=True)
        assert not missing and not unexpected, f"Mismatch: missing={missing}, unexpected={unexpected}"
        return model

    def save_package(self, out_dir: str | Path, dtype: torch.dtype = torch.float32) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.json", "w") as f:
            json.dump(self.cfg.to_dict(), f, indent=2)
        tensors = {}
        for k, v in self.state_dict().items():
            if v.is_floating_point():
                tensors[k] = v.detach().to("cpu", dtype=dtype).contiguous()
            else:
                tensors[k] = v.detach().to("cpu").contiguous()
        save_file(tensors, str(out_dir / "model.safetensors"))

    @classmethod
    def load_package(
        cls, model_dir: str | Path, dtype: torch.dtype = torch.float32
    ) -> "ModernBertPiiModel":
        model_dir = Path(model_dir)
        cfg = ModernBertPiiConfig.from_hf_config(model_dir / "config.json")
        model = cls(cfg)
        sd = load_file(str(model_dir / "model.safetensors"))
        mapped = {
            k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()
        }
        model.load_state_dict(mapped, strict=True)
        return model
