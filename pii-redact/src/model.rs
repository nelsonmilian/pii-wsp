use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct QuantConfig {
    #[allow(dead_code)]
    pub scheme: String,
    #[serde(default = "default_group_size")]
    pub group_size: usize,
}

fn default_group_size() -> usize {
    32
}

/// Hand-written decoding rule applied to the logits; see `glued_transitions` in `decode.rs`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct DecoderConfig {
    #[serde(default)]
    pub glued_same_type_bonus: f32,
    #[serde(default)]
    pub glued_type_switch_penalty: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_local_attention")]
    pub local_attention: usize,
    #[serde(default = "default_global_every")]
    pub global_attn_every_n_layers: usize,
    #[serde(default = "default_rope_theta")]
    pub global_rope_theta: f64,
    #[serde(default = "default_rope_theta")]
    pub local_rope_theta: f64,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    #[allow(dead_code)]
    pub pad_token_id: u32,
    #[allow(dead_code)]
    pub cls_token_id: u32,
    pub sep_token_id: u32,
    #[serde(default)]
    pub embedding_rank: usize,
    #[serde(default)]
    pub exact_vocab_size: usize,
    pub id2label: HashMap<String, String>,
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    #[serde(default)]
    pub decoder: Option<DecoderConfig>,
}

fn default_local_attention() -> usize {
    128
}
fn default_global_every() -> usize {
    3
}
fn default_rope_theta() -> f64 {
    160000.0
}
fn default_norm_eps() -> f64 {
    1e-5
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn num_labels(&self) -> usize {
        self.id2label.len()
    }

    pub fn ordered_labels(&self) -> Vec<String> {
        let mut out = vec![String::new(); self.num_labels()];
        for (k, v) in &self.id2label {
            if let Ok(idx) = k.parse::<usize>() {
                if idx < out.len() {
                    out[idx] = v.clone();
                }
            }
        }
        out
    }

    pub fn o_label_id(&self) -> usize {
        self.ordered_labels()
            .iter()
            .position(|l| l == "O")
            .unwrap_or(self.num_labels().saturating_sub(1))
    }
}

/// Transparent tensor store supporting unquantized (F32/BF16/F16), per-row U8-offset Q8,
/// and groupwise packed 4-bit Q4 tensors inside a single `model.safetensors`.
struct WeightStore {
    tensors: HashMap<String, Tensor>,
    group_size: usize,
    device: Device,
}

impl WeightStore {
    fn load(path: &Path, group_size: usize, device: Device) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, &device)
            .with_context(|| format!("Failed to load {}", path.display()))?;
        Ok(Self {
            tensors,
            group_size,
            device,
        })
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
            || self.tensors.contains_key(&format!("{name}.q8"))
            || self.tensors.contains_key(&format!("{name}.q4"))
    }

    fn get_1d_f32(&self, name: &str, expected_len: usize) -> Result<Tensor> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("Missing tensor `{name}`"))?
            .to_dtype(DType::F32)?;
        if t.dims() != [expected_len] {
            bail!("Tensor `{name}` shape {:?} != [{expected_len}]", t.dims());
        }
        Ok(t)
    }

    /// Load a 2D weight matrix as a contiguous flat `Vec<f32>` of length `rows * cols`,
    /// automatically dequantizing `.q8` (U8 +128 offset) or `.q4` (packed 4-bit +8 offset).
    fn get_2d_vec_f32(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
        if let Some(raw) = self.tensors.get(name) {
            let t = raw.to_dtype(DType::F32)?;
            if t.dims() != [rows, cols] {
                bail!("Tensor `{name}` shape {:?} != [{rows}, {cols}]", t.dims());
            }
            return Ok(t.flatten_all()?.to_vec1::<f32>()?);
        }
        let q8_key = format!("{name}.q8");
        if let Some(qt) = self.tensors.get(&q8_key) {
            let st = self
                .tensors
                .get(&format!("{name}.scale"))
                .with_context(|| format!("Missing scale for `{name}`"))?
                .to_dtype(DType::F32)?;
            if qt.dims() != [rows, cols] {
                bail!("Q8 tensor `{q8_key}` shape {:?} != [{rows}, {cols}]", qt.dims());
            }
            let q_bytes = qt.flatten_all()?.to_vec1::<u8>()?;
            let scales = st.flatten_all()?.to_vec1::<f32>()?;
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let sc = scales[r];
                let row_q = &q_bytes[r * cols..(r + 1) * cols];
                let row_o = &mut out[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    row_o[c] = (row_q[c] as i32 - 128) as f32 * sc;
                }
            }
            return Ok(out);
        }
        let q4_key = format!("{name}.q4");
        if let Some(qt) = self.tensors.get(&q4_key) {
            let st = self
                .tensors
                .get(&format!("{name}.scale"))
                .with_context(|| format!("Missing scale for `{name}`"))?
                .to_dtype(DType::F32)?;
            let gs = self.group_size;
            let n_groups = cols / gs;
            if qt.dims() != [rows, cols / 2] {
                bail!(
                    "Q4 tensor `{q4_key}` shape {:?} != [{rows}, {}]",
                    qt.dims(),
                    cols / 2
                );
            }
            let packed = qt.flatten_all()?.to_vec1::<u8>()?;
            let scales = st.flatten_all()?.to_vec1::<f32>()?;
            let mut out = vec![0.0f32; rows * cols];
            let half_cols = cols / 2;
            let half_gs = gs / 2;
            for r in 0..rows {
                let row_p = &packed[r * half_cols..(r + 1) * half_cols];
                let row_s = &scales[r * n_groups..(r + 1) * n_groups];
                let row_o = &mut out[r * cols..(r + 1) * cols];
                for (g, &sc) in row_s.iter().enumerate() {
                    let p_base = g * half_gs;
                    let o_base = g * gs;
                    for b in 0..half_gs {
                        let byte = row_p[p_base + b];
                        let lo = (byte & 0x0F) as i32 - 8;
                        let hi = ((byte >> 4) & 0x0F) as i32 - 8;
                        row_o[o_base + 2 * b] = lo as f32 * sc;
                        row_o[o_base + 2 * b + 1] = hi as f32 * sc;
                    }
                }
            }
            return Ok(out);
        }
        bail!("Missing weight tensor `{name}` (checked raw, .q8, .q4)")
    }

    fn get_2d_f32(&self, name: &str, rows: usize, cols: usize) -> Result<Tensor> {
        let vec = self.get_2d_vec_f32(name, rows, cols)?;
        Ok(Tensor::from_vec(vec, (rows, cols), &self.device)?)
    }

    fn linear_no_bias(&self, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
        let w = self.get_2d_f32(&format!("{prefix}.weight"), out_dim, in_dim)?;
        Ok(Linear::new(w, None))
    }

    fn linear(&self, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
        let w = self.get_2d_f32(&format!("{prefix}.weight"), out_dim, in_dim)?;
        let b = self.get_1d_f32(&format!("{prefix}.bias"), out_dim)?;
        Ok(Linear::new(w, Some(b)))
    }
}

struct NoBiasLayerNorm {
    weight: Tensor,
    eps: f64,
}

impl NoBiasLayerNorm {
    fn load(ws: &WeightStore, prefix: &str, dim: usize, eps: f64) -> Result<Self> {
        let weight = ws.get_1d_f32(&format!("{prefix}.weight"), dim)?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last_dim = x.rank() - 1;
        let mean = x.mean_keepdim(last_dim)?;
        let centered = x.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(last_dim)?;
        let inv_std = (var + self.eps)?.sqrt()?;
        let normed = centered.broadcast_div(&inv_std)?;
        Ok(normed.broadcast_mul(&self.weight)?)
    }
}

enum EmbeddingTable {
    Standard {
        weight: Tensor, // [V, H]
    },
    Factorized {
        emb_u: Tensor, // [V, R]
        emb_v: Tensor, // [R, H]
    },
    HybridExact {
        exact_k: usize,
        hidden_size: usize,
        rank: usize,
        emb_exact_data: Vec<f32>, // flattened [K * H]
        emb_u_data: Vec<f32>,     // flattened [(V-K) * R]
        emb_v_data: Vec<f32>,     // flattened [R * H]
        tok_remap: Option<Vec<usize>>,
    },
}

struct ModernBertEmbeddings {
    table: EmbeddingTable,
    norm: NoBiasLayerNorm,
}

impl ModernBertEmbeddings {
    fn load(cfg: &ModelConfig, ws: &WeightStore) -> Result<Self> {
        let table = if cfg.exact_vocab_size > 0 {
            let k = cfg.exact_vocab_size;
            let tail_n = cfg.vocab_size - k;
            let r = cfg.embedding_rank;
            let emb_exact_data = ws.get_2d_vec_f32("embeddings.emb_exact", k, cfg.hidden_size)?;
            let emb_u_data = ws.get_2d_vec_f32("embeddings.emb_u", tail_n, r)?;
            let emb_v_data = ws.get_2d_vec_f32("embeddings.emb_v", r, cfg.hidden_size)?;
            let tok_remap = if ws.contains("embeddings.tok_remap") {
                let t = ws
                    .tensors
                    .get("embeddings.tok_remap")
                    .unwrap()
                    .to_dtype(DType::U32)?;
                Some(t.to_vec1::<u32>()?.into_iter().map(|x| x as usize).collect())
            } else {
                None
            };
            EmbeddingTable::HybridExact {
                exact_k: k,
                hidden_size: cfg.hidden_size,
                rank: r,
                emb_exact_data,
                emb_u_data,
                emb_v_data,
                tok_remap,
            }
        } else if cfg.embedding_rank > 0 {
            let emb_u = ws.get_2d_f32("embeddings.emb_u", cfg.vocab_size, cfg.embedding_rank)?;
            let emb_v = ws.get_2d_f32("embeddings.emb_v", cfg.embedding_rank, cfg.hidden_size)?;
            EmbeddingTable::Factorized { emb_u, emb_v }
        } else {
            let weight = ws.get_2d_f32(
                "embeddings.tok_embeddings.weight",
                cfg.vocab_size,
                cfg.hidden_size,
            )?;
            EmbeddingTable::Standard { weight }
        };
        let norm = NoBiasLayerNorm::load(ws, "embeddings.norm", cfg.hidden_size, cfg.norm_eps)?;
        Ok(Self { table, norm })
    }

    fn forward_1d(&self, token_ids: &[u32], device: &Device) -> Result<Tensor> {
        let s = token_ids.len();
        let x = match &self.table {
            EmbeddingTable::Standard { weight } => {
                let ids = Tensor::from_slice(token_ids, (s,), device)?;
                weight.index_select(&ids, 0)?.unsqueeze(0)?
            }
            EmbeddingTable::Factorized { emb_u, emb_v } => {
                let ids = Tensor::from_slice(token_ids, (s,), device)?;
                let u = emb_u.index_select(&ids, 0)?;
                u.matmul(emb_v)?.unsqueeze(0)?
            }
            EmbeddingTable::HybridExact {
                exact_k,
                hidden_size,
                rank,
                emb_exact_data,
                emb_u_data,
                emb_v_data,
                tok_remap,
            } => {
                let h = *hidden_size;
                let r = *rank;
                let mut out = vec![0.0f32; s * h];
                for (pos, &raw_id) in token_ids.iter().enumerate() {
                    let slot = match tok_remap {
                        Some(map) => map[raw_id as usize],
                        None => raw_id as usize,
                    };
                    let dst = &mut out[pos * h..(pos + 1) * h];
                    if slot < *exact_k {
                        let src = &emb_exact_data[slot * h..(slot + 1) * h];
                        dst.copy_from_slice(src);
                    } else {
                        let tail_idx = slot - *exact_k;
                        let u_row = &emb_u_data[tail_idx * r..(tail_idx + 1) * r];
                        for k_i in 0..r {
                            let u_val = u_row[k_i];
                            let v_row = &emb_v_data[k_i * h..(k_i + 1) * h];
                            for j in 0..h {
                                dst[j] += u_val * v_row[j];
                            }
                        }
                    }
                }
                Tensor::from_vec(out, (1, s, h), device)?
            }
        };
        self.norm.forward(&x)
    }
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let d = x.dim(candle_core::D::Minus1)?;
    let half = d / 2;
    let x1 = x.narrow(candle_core::D::Minus1, 0, half)?;
    let x2 = x.narrow(candle_core::D::Minus1, half, half)?;
    Ok(Tensor::cat(&[&x2.neg()?, &x1], candle_core::D::Minus1)?)
}

fn build_rope_cache(seq_len: usize, head_dim: usize, theta: f64, device: &Device) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / (theta.powf((2 * i) as f64 / head_dim as f64) as f32))
        .collect();
    let mut cos_v = Vec::with_capacity(seq_len * head_dim);
    let mut sin_v = Vec::with_capacity(seq_len * head_dim);
    for p in 0..seq_len {
        let pf = p as f32;
        for &f in &inv_freq {
            cos_v.push((pf * f).cos());
            sin_v.push((pf * f).sin());
        }
        for &f in &inv_freq {
            cos_v.push((pf * f).cos());
            sin_v.push((pf * f).sin());
        }
    }
    let cos = Tensor::from_vec(cos_v, (1, 1, seq_len, head_dim), device)?;
    let sin = Tensor::from_vec(sin_v, (1, 1, seq_len, head_dim), device)?;
    Ok((cos, sin))
}

fn build_local_bias(seq_len: usize, half_window: usize, device: &Device) -> Result<Tensor> {
    let mut bias = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..seq_len {
            if i.abs_diff(j) > half_window {
                bias[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::from_vec(bias, (1, 1, seq_len, seq_len), device)?)
}

struct ModernBertAttention {
    wqkv: Linear,
    wo: Linear,
    num_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    is_global: bool,
    scale: f64,
}

impl ModernBertAttention {
    fn load(cfg: &ModelConfig, layer_idx: usize, ws: &WeightStore) -> Result<Self> {
        let p = format!("layers.{layer_idx}.attn");
        let wqkv = ws.linear_no_bias(&format!("{p}.Wqkv"), cfg.hidden_size, 3 * cfg.hidden_size)?;
        let wo = ws.linear_no_bias(&format!("{p}.Wo"), cfg.hidden_size, cfg.hidden_size)?;
        let head_dim = cfg.head_dim();
        Ok(Self {
            wqkv,
            wo,
            num_heads: cfg.num_attention_heads,
            head_dim,
            hidden_size: cfg.hidden_size,
            is_global: layer_idx.is_multiple_of(cfg.global_attn_every_n_layers),
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        local_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let qkv = self
            .wqkv
            .forward(x)?
            .reshape((b, s, 3, self.num_heads, self.head_dim))?;
        let q = qkv.i((.., .., 0, .., ..))?.transpose(1, 2)?.contiguous()?;
        let k = qkv.i((.., .., 1, .., ..))?.transpose(1, 2)?.contiguous()?;
        let v = qkv.i((.., .., 2, .., ..))?.transpose(1, 2)?.contiguous()?;

        let q = (q.broadcast_mul(cos)? + rotate_half(&q)?.broadcast_mul(sin)?)?;
        let k = (k.broadcast_mul(cos)? + rotate_half(&k)?.broadcast_mul(sin)?)?;

        let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        if let Some(bias) = local_bias {
            scores = scores.broadcast_add(bias)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.hidden_size))?;
        Ok(self.wo.forward(&ctx)?)
    }
}

struct ModernBertMLP {
    wi: Linear,
    wo: Linear,
    intermediate_size: usize,
}

impl ModernBertMLP {
    fn load(cfg: &ModelConfig, layer_idx: usize, ws: &WeightStore) -> Result<Self> {
        let p = format!("layers.{layer_idx}.mlp");
        let wi = ws.linear_no_bias(&format!("{p}.Wi"), cfg.hidden_size, 2 * cfg.intermediate_size)?;
        let wo = ws.linear_no_bias(&format!("{p}.Wo"), cfg.intermediate_size, cfg.hidden_size)?;
        Ok(Self {
            wi,
            wo,
            intermediate_size: cfg.intermediate_size,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.wi.forward(x)?;
        let inp = h.narrow(candle_core::D::Minus1, 0, self.intermediate_size)?;
        let gate = h.narrow(candle_core::D::Minus1, self.intermediate_size, self.intermediate_size)?;
        let act = (inp.gelu_erf()? * gate)?;
        Ok(self.wo.forward(&act)?)
    }
}

struct ModernBertLayer {
    attn_norm: Option<NoBiasLayerNorm>,
    attn: ModernBertAttention,
    mlp_norm: NoBiasLayerNorm,
    mlp: ModernBertMLP,
}

impl ModernBertLayer {
    fn load(cfg: &ModelConfig, layer_idx: usize, ws: &WeightStore) -> Result<Self> {
        let attn_norm = if layer_idx == 0 {
            None
        } else {
            Some(NoBiasLayerNorm::load(
                ws,
                &format!("layers.{layer_idx}.attn_norm"),
                cfg.hidden_size,
                cfg.norm_eps,
            )?)
        };
        let attn = ModernBertAttention::load(cfg, layer_idx, ws)?;
        let mlp_norm = NoBiasLayerNorm::load(
            ws,
            &format!("layers.{layer_idx}.mlp_norm"),
            cfg.hidden_size,
            cfg.norm_eps,
        )?;
        let mlp = ModernBertMLP::load(cfg, layer_idx, ws)?;
        Ok(Self {
            attn_norm,
            attn,
            mlp_norm,
            mlp,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        local_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = match &self.attn_norm {
            Some(norm) => norm.forward(x)?,
            None => x.clone(),
        };
        let attn_out = self.attn.forward(&h, cos, sin, local_bias)?;
        let x = (x + attn_out)?;
        let mlp_out = self.mlp.forward(&self.mlp_norm.forward(&x)?)?;
        Ok((x + mlp_out)?)
    }
}

pub struct ModernBertPiiModel {
    pub cfg: ModelConfig,
    pub labels: Vec<String>,
    pub o_label_id: usize,
    device: Device,
    embeddings: ModernBertEmbeddings,
    layers: Vec<ModernBertLayer>,
    final_norm: NoBiasLayerNorm,
    head_dense: Linear,
    head_norm: NoBiasLayerNorm,
    classifier: Linear,
    cos_global: Tensor,
    sin_global: Tensor,
    cos_local: Tensor,
    sin_local: Tensor,
    max_cached_seq: usize,
}

impl ModernBertPiiModel {
    pub fn load(model_dir: &Path, max_cached_seq: usize) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let cfg_str = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("Failed to read {}", cfg_path.display()))?;
        let cfg: ModelConfig = serde_json::from_str(&cfg_str)
            .with_context(|| format!("Failed to parse {}", cfg_path.display()))?;

        let group_size = cfg
            .quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(32);

        let weights_path = model_dir.join("model.safetensors");
        let device = Device::Cpu;
        let ws = WeightStore::load(&weights_path, group_size, device.clone())?;

        let embeddings = ModernBertEmbeddings::load(&cfg, &ws)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ModernBertLayer::load(&cfg, i, &ws)?);
        }
        let final_norm = NoBiasLayerNorm::load(&ws, "final_norm", cfg.hidden_size, cfg.norm_eps)?;
        let head_dense = ws.linear_no_bias("head_dense", cfg.hidden_size, cfg.hidden_size)?;
        let head_norm = NoBiasLayerNorm::load(&ws, "head_norm", cfg.hidden_size, cfg.norm_eps)?;
        let classifier = ws.linear("classifier", cfg.hidden_size, cfg.num_labels())?;

        let (cos_global, sin_global) =
            build_rope_cache(max_cached_seq, cfg.head_dim(), cfg.global_rope_theta, &device)?;
        let (cos_local, sin_local) = if (cfg.local_rope_theta - cfg.global_rope_theta).abs() < 1e-6 {
            (cos_global.clone(), sin_global.clone())
        } else {
            build_rope_cache(max_cached_seq, cfg.head_dim(), cfg.local_rope_theta, &device)?
        };

        let labels = cfg.ordered_labels();
        let o_label_id = cfg.o_label_id();
        Ok(Self {
            cfg,
            labels,
            o_label_id,
            device,
            embeddings,
            layers,
            final_norm,
            head_dense,
            head_norm,
            classifier,
            cos_global,
            sin_global,
            cos_local,
            sin_local,
            max_cached_seq,
        })
    }

    /// Run forward pass for a single sequence of token IDs, returning flat logits `[seq_len, num_labels]`.
    pub fn forward_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let s = token_ids.len();
        let mut x = self.embeddings.forward_1d(token_ids, &self.device)?;

        let (cos_g, sin_g, cos_l, sin_l) = if s <= self.max_cached_seq {
            (
                self.cos_global.narrow(2, 0, s)?,
                self.sin_global.narrow(2, 0, s)?,
                self.cos_local.narrow(2, 0, s)?,
                self.sin_local.narrow(2, 0, s)?,
            )
        } else {
            let (cg, sg) = build_rope_cache(s, self.cfg.head_dim(), self.cfg.global_rope_theta, &self.device)?;
            let (cl, sl) = if (self.cfg.local_rope_theta - self.cfg.global_rope_theta).abs() < 1e-6 {
                (cg.clone(), sg.clone())
            } else {
                build_rope_cache(s, self.cfg.head_dim(), self.cfg.local_rope_theta, &self.device)?
            };
            (cg, sg, cl, sl)
        };

        let half_w = self.cfg.local_attention / 2;
        let local_bias = if s > half_w + 1 {
            Some(build_local_bias(s, half_w, &self.device)?)
        } else {
            None
        };

        for layer in &self.layers {
            if layer.attn.is_global {
                x = layer.forward(&x, &cos_g, &sin_g, None)?;
            } else {
                x = layer.forward(&x, &cos_l, &sin_l, local_bias.as_ref())?;
            }
        }

        let x = self.final_norm.forward(&x)?;
        let feat = self.head_norm.forward(&self.head_dense.forward(&x)?.gelu_erf()?)?;
        let logits = self.classifier.forward(&feat)?.squeeze(0)?; // [S, num_labels]
        Ok(logits.flatten_all()?.to_vec1::<f32>()?)
    }
}
