use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use serde::Deserialize;

#[cfg(target_os = "macos")]
mod accel {
    use std::ffi::{c_float, c_int, c_long, c_ulong};

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    extern "C" {
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: c_float,
            a: *const c_float,
            lda: c_int,
            b: *const c_float,
            ldb: c_int,
            beta: c_float,
            c: *mut c_float,
            ldc: c_int,
        );

        fn vvexpf(dst: *mut c_float, src: *const c_float, len: *const c_int);

        fn vDSP_maxv(a: *const c_float, ia: c_long, c: *mut c_float, n: c_ulong);
        fn vDSP_vsadd(
            a: *const c_float,
            ia: c_long,
            b: *const c_float,
            c: *mut c_float,
            ic: c_long,
            n: c_ulong,
        );
        fn vDSP_sve(a: *const c_float, ia: c_long, c: *mut c_float, n: c_ulong);
        fn vDSP_vsmul(
            a: *const c_float,
            ia: c_long,
            b: *const c_float,
            c: *mut c_float,
            ic: c_long,
            n: c_ulong,
        );
    }

    /// Row-major `C[m, n] = alpha * A[m, k] @ B[n, k]^T`.
    #[inline]
    pub fn sgemm_nt(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        debug_assert!(a.len() >= m * k);
        debug_assert!(b.len() >= n * k);
        debug_assert!(c.len() >= m * n);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as c_int,
                n as c_int,
                k as c_int,
                alpha,
                a.as_ptr(),
                k as c_int,
                b.as_ptr(),
                k as c_int,
                0.0,
                c.as_mut_ptr(),
                n as c_int,
            );
        }
    }

    /// Row-major `C[m, n] = alpha * A[m, k] @ B[k, n]`.
    #[inline]
    pub fn sgemm_nn(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        debug_assert!(a.len() >= m * k);
        debug_assert!(b.len() >= k * n);
        debug_assert!(c.len() >= m * n);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m as c_int,
                n as c_int,
                k as c_int,
                alpha,
                a.as_ptr(),
                k as c_int,
                b.as_ptr(),
                n as c_int,
                0.0,
                c.as_mut_ptr(),
                n as c_int,
            );
        }
    }

    #[inline]
    pub fn exp_inplace(v: &mut [f32]) {
        if v.is_empty() {
            return;
        }
        let len = v.len() as c_int;
        unsafe {
            vvexpf(v.as_mut_ptr(), v.as_ptr(), &len);
        }
    }

    #[inline]
    pub fn max_f32(v: &[f32]) -> f32 {
        if v.is_empty() {
            return f32::NEG_INFINITY;
        }
        let mut out = f32::NEG_INFINITY;
        unsafe {
            vDSP_maxv(v.as_ptr(), 1, &mut out, v.len() as c_ulong);
        }
        out
    }

    #[inline]
    pub fn add_scalar_inplace(v: &mut [f32], s: f32) {
        if v.is_empty() {
            return;
        }
        unsafe {
            vDSP_vsadd(v.as_ptr(), 1, &s, v.as_mut_ptr(), 1, v.len() as c_ulong);
        }
    }

    #[inline]
    pub fn sum_f32(v: &[f32]) -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        let mut out = 0.0f32;
        unsafe {
            vDSP_sve(v.as_ptr(), 1, &mut out, v.len() as c_ulong);
        }
        out
    }

    #[inline]
    pub fn mul_scalar_inplace(v: &mut [f32], s: f32) {
        if v.is_empty() {
            return;
        }
        unsafe {
            vDSP_vsmul(v.as_ptr(), 1, &s, v.as_mut_ptr(), 1, v.len() as c_ulong);
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod accel {
    use candle_core::{Device, Tensor};

    #[inline]
    pub fn sgemm_nt(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let ta = Tensor::from_slice(&a[..m * k], (m, k), &Device::Cpu).expect("tensor a");
        let tb = Tensor::from_slice(&b[..n * k], (n, k), &Device::Cpu).expect("tensor b");
        let mut out = ta.matmul(&tb.t().expect("transpose")).expect("matmul");
        if (alpha - 1.0).abs() > 0.0 {
            out = (out * (alpha as f64)).expect("scale");
        }
        let vec = out.flatten_all().expect("flat").to_vec1::<f32>().expect("vec");
        c[..m * n].copy_from_slice(&vec);
    }

    #[inline]
    pub fn sgemm_nn(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let ta = Tensor::from_slice(&a[..m * k], (m, k), &Device::Cpu).expect("tensor a");
        let tb = Tensor::from_slice(&b[..k * n], (k, n), &Device::Cpu).expect("tensor b");
        let mut out = ta.matmul(&tb).expect("matmul");
        if (alpha - 1.0).abs() > 0.0 {
            out = (out * (alpha as f64)).expect("scale");
        }
        let vec = out.flatten_all().expect("flat").to_vec1::<f32>().expect("vec");
        c[..m * n].copy_from_slice(&vec);
    }

    #[inline]
    pub fn exp_inplace(v: &mut [f32]) {
        for x in v.iter_mut() {
            *x = x.exp();
        }
    }

    #[inline]
    pub fn max_f32(v: &[f32]) -> f32 {
        let mut acc = [f32::NEG_INFINITY; 8];
        let chunks = v.chunks_exact(8);
        let rem = chunks.remainder();
        for c in chunks {
            for i in 0..8 {
                acc[i] = acc[i].max(c[i]);
            }
        }
        let mut out = acc[0]
            .max(acc[1])
            .max(acc[2].max(acc[3]))
            .max(acc[4].max(acc[5]).max(acc[6].max(acc[7])));
        for &x in rem {
            out = out.max(x);
        }
        out
    }

    #[inline]
    pub fn add_scalar_inplace(v: &mut [f32], s: f32) {
        for x in v.iter_mut() {
            *x += s;
        }
    }

    #[inline]
    pub fn sum_f32(v: &[f32]) -> f32 {
        let mut acc = [0.0f32; 8];
        let chunks = v.chunks_exact(8);
        let rem = chunks.remainder();
        for c in chunks {
            for i in 0..8 {
                acc[i] += c[i];
            }
        }
        let mut out = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
            + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for &x in rem {
            out += x;
        }
        out
    }

    #[inline]
    pub fn mul_scalar_inplace(v: &mut [f32], s: f32) {
        for x in v.iter_mut() {
            *x *= s;
        }
    }
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], weight: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += weight * s;
    }
}

/// L1-tiled row-wise softmax over a contiguous `[rows, cols]` matrix using vectorized
/// `vDSP` reductions and tile-batched `vvexpf` (keeps working set inside L1d cache).
fn softmax_matrix_inplace(mat: &mut [f32], cols: usize) {
    if mat.is_empty() || cols == 0 {
        return;
    }
    let tile_rows = (16_384 / cols).clamp(1, 64);
    let tile_elems = tile_rows * cols;
    for tile in mat.chunks_mut(tile_elems) {
        for row in tile.chunks_exact_mut(cols) {
            let max_v = accel::max_f32(row);
            accel::add_scalar_inplace(row, -max_v);
        }
        accel::exp_inplace(tile);
        for row in tile.chunks_exact_mut(cols) {
            let sum = accel::sum_f32(row);
            accel::mul_scalar_inplace(row, 1.0f32 / sum);
        }
    }
}

/// Exact-to-FP32 (`<= 1.5e-7` max error) vectorized `gelu_erf(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`
/// using Abramowitz & Stegun 7.1.26 with batch `exp`.
fn gelu_erf_slice(inp: &[f32], out: &mut [f32]) {
    const P: f32 = 0.3275911;
    const A1: f32 = 0.254829592;
    const A2: f32 = -0.284496736;
    const A3: f32 = 1.421413741;
    const A4: f32 = -1.453152027;
    const A5: f32 = 1.061405429;
    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

    debug_assert_eq!(inp.len(), out.len());
    for (o, &x) in out.iter_mut().zip(inp.iter()) {
        *o = -0.5 * x * x;
    }
    accel::exp_inplace(out);
    for (o, &x) in out.iter_mut().zip(inp.iter()) {
        let t = x.abs() * FRAC_1_SQRT_2;
        let u = 1.0 / (1.0 + P * t);
        let poly = ((((A5 * u + A4) * u + A3) * u + A2) * u + A1) * u;
        let erf_abs = 1.0 - poly * *o;
        let erf = erf_abs.copysign(x);
        *o = 0.5 * x * (1.0 + erf);
    }
}

/// Fused GeGLU: `h` has shape `[s, 2 * inter]`; writes `gelu_erf(inp) * gate` into `act [s, inter]`.
fn geglu_fused(h: &[f32], act: &mut [f32], s: usize, inter: usize) {
    const P: f32 = 0.3275911;
    const A1: f32 = 0.254829592;
    const A2: f32 = -0.284496736;
    const A3: f32 = 1.421413741;
    const A4: f32 = -1.453152027;
    const A5: f32 = 1.061405429;
    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

    let run_chunk = |(h_chunk, act_chunk): (&[f32], &mut [f32])| {
        let stride = 2 * inter;
        let rows = act_chunk.len() / inter;
        for t in 0..rows {
            let inp = &h_chunk[t * stride..t * stride + inter];
            let dst = &mut act_chunk[t * inter..(t + 1) * inter];
            for (o, &x) in dst.iter_mut().zip(inp.iter()) {
                *o = -0.5 * x * x;
            }
        }
        accel::exp_inplace(act_chunk);
        for t in 0..rows {
            let row = &h_chunk[t * stride..(t + 1) * stride];
            let inp = &row[..inter];
            let gate = &row[inter..];
            let dst = &mut act_chunk[t * inter..(t + 1) * inter];
            for ((o, &x), &g) in dst.iter_mut().zip(inp.iter()).zip(gate.iter()) {
                let t_val = x.abs() * FRAC_1_SQRT_2;
                let u = 1.0 / (1.0 + P * t_val);
                let poly = ((((A5 * u + A4) * u + A3) * u + A2) * u + A1) * u;
                let erf_abs = 1.0 - poly * *o;
                let erf = erf_abs.copysign(x);
                *o = 0.5 * x * (1.0 + erf) * g;
            }
        }
    };

    if s >= 128 {
        let chunk_rows = (s / 4).max(32);
        h[..s * 2 * inter]
            .par_chunks(chunk_rows * 2 * inter)
            .zip(act[..s * inter].par_chunks_mut(chunk_rows * inter))
            .for_each(run_chunk);
    } else {
        run_chunk((&h[..s * 2 * inter], &mut act[..s * inter]));
    }
}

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
}

impl WeightStore {
    fn load(path: &Path, group_size: usize) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("Failed to load {}", path.display()))?;
        Ok(Self {
            tensors,
            group_size,
        })
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
            || self.tensors.contains_key(&format!("{name}.q8"))
            || self.tensors.contains_key(&format!("{name}.q4"))
    }

    fn get_1d_vec_f32(&self, name: &str, expected_len: usize) -> Result<Vec<f32>> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("Missing tensor `{name}`"))?
            .to_dtype(DType::F32)?;
        if t.dims() != [expected_len] {
            bail!("Tensor `{name}` shape {:?} != [{expected_len}]", t.dims());
        }
        Ok(t.to_vec1::<f32>()?)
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

    fn linear_no_bias(&self, prefix: &str, in_dim: usize, out_dim: usize) -> Result<LinearLayer> {
        let weight = self.get_2d_vec_f32(&format!("{prefix}.weight"), out_dim, in_dim)?;
        Ok(LinearLayer {
            weight,
            bias: None,
            in_dim,
            out_dim,
        })
    }

    fn linear(&self, prefix: &str, in_dim: usize, out_dim: usize) -> Result<LinearLayer> {
        let weight = self.get_2d_vec_f32(&format!("{prefix}.weight"), out_dim, in_dim)?;
        let bias = self.get_1d_vec_f32(&format!("{prefix}.bias"), out_dim)?;
        Ok(LinearLayer {
            weight,
            bias: Some(bias),
            in_dim,
            out_dim,
        })
    }
}

struct LinearLayer {
    weight: Vec<f32>, // [out_dim, in_dim]
    bias: Option<Vec<f32>>,
    in_dim: usize,
    out_dim: usize,
}

impl LinearLayer {
    #[inline]
    fn forward_into(&self, x: &[f32], s: usize, out: &mut [f32]) {
        accel::sgemm_nt(s, self.out_dim, self.in_dim, 1.0, x, &self.weight, out);
        if let Some(ref b) = self.bias {
            for row in out[..s * self.out_dim].chunks_exact_mut(self.out_dim) {
                for (o, &bv) in row.iter_mut().zip(b.iter()) {
                    *o += bv;
                }
            }
        }
    }
}

struct NoBiasLayerNorm {
    weight: Vec<f32>,
    eps: f32,
}

impl NoBiasLayerNorm {
    fn load(ws: &WeightStore, prefix: &str, dim: usize, eps: f64) -> Result<Self> {
        let weight = ws.get_1d_vec_f32(&format!("{prefix}.weight"), dim)?;
        Ok(Self {
            weight,
            eps: eps as f32,
        })
    }

    #[inline]
    fn norm_row(row_in: &[f32], row_out: &mut [f32], weight: &[f32], inv_d: f32, eps: f32) {
        let mean = accel::sum_f32(row_in) * inv_d;
        let mut acc = [0.0f32; 8];
        let chunks = row_in.chunks_exact(8);
        let rem = chunks.remainder();
        for c in chunks {
            for i in 0..8 {
                let diff = c[i] - mean;
                acc[i] += diff * diff;
            }
        }
        let mut var = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
            + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for &v in rem {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv_std = 1.0f32 / (var * inv_d + eps).sqrt();
        for ((&v, &w), o) in row_in.iter().zip(weight.iter()).zip(row_out.iter_mut()) {
            *o = (v - mean) * inv_std * w;
        }
    }

    #[inline]
    fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let d = self.weight.len();
        let inv_d = 1.0f32 / (d as f32);
        let eps = self.eps;
        let weight = &self.weight;
        if x.len() >= 256 * d {
            x.par_chunks_exact(d)
                .zip(out.par_chunks_exact_mut(d))
                .for_each(|(ri, ro)| Self::norm_row(ri, ro, weight, inv_d, eps));
        } else {
            for (ri, ro) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
                Self::norm_row(ri, ro, weight, inv_d, eps);
            }
        }
    }

    #[inline]
    fn forward_inplace(&self, x: &mut [f32]) {
        let d = self.weight.len();
        let inv_d = 1.0f32 / (d as f32);
        let eps = self.eps;
        for row in x.chunks_exact_mut(d) {
            let mean = accel::sum_f32(row) * inv_d;
            let mut acc = [0.0f32; 8];
            let chunks = row.chunks_exact(8);
            let rem = chunks.remainder();
            for c in chunks {
                for i in 0..8 {
                    let diff = c[i] - mean;
                    acc[i] += diff * diff;
                }
            }
            let mut var = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            for &v in rem {
                let diff = v - mean;
                var += diff * diff;
            }
            let inv_std = 1.0f32 / (var * inv_d + eps).sqrt();
            for (v, &w) in row.iter_mut().zip(self.weight.iter()) {
                *v = (*v - mean) * inv_std * w;
            }
        }
    }
}

enum EmbeddingTable {
    Standard {
        weight: Vec<f32>, // flattened [V * H]
        hidden_size: usize,
    },
    Factorized {
        emb_u: Vec<f32>, // flattened [V * R]
        emb_v: Vec<f32>, // flattened [R * H]
        hidden_size: usize,
        rank: usize,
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
            let emb_u = ws.get_2d_vec_f32("embeddings.emb_u", cfg.vocab_size, cfg.embedding_rank)?;
            let emb_v = ws.get_2d_vec_f32("embeddings.emb_v", cfg.embedding_rank, cfg.hidden_size)?;
            EmbeddingTable::Factorized {
                emb_u,
                emb_v,
                hidden_size: cfg.hidden_size,
                rank: cfg.embedding_rank,
            }
        } else {
            let weight = ws.get_2d_vec_f32(
                "embeddings.tok_embeddings.weight",
                cfg.vocab_size,
                cfg.hidden_size,
            )?;
            EmbeddingTable::Standard {
                weight,
                hidden_size: cfg.hidden_size,
            }
        };
        let norm = NoBiasLayerNorm::load(ws, "embeddings.norm", cfg.hidden_size, cfg.norm_eps)?;
        Ok(Self { table, norm })
    }

    fn forward_1d(&self, token_ids: &[u32]) -> Vec<f32> {
        let s = token_ids.len();
        let mut out = match &self.table {
            EmbeddingTable::Standard {
                weight,
                hidden_size,
            } => {
                let h = *hidden_size;
                let mut buf = vec![0.0f32; s * h];
                for (pos, &raw_id) in token_ids.iter().enumerate() {
                    let id = raw_id as usize;
                    buf[pos * h..(pos + 1) * h].copy_from_slice(&weight[id * h..(id + 1) * h]);
                }
                buf
            }
            EmbeddingTable::Factorized {
                emb_u,
                emb_v,
                hidden_size,
                rank,
            } => {
                let h = *hidden_size;
                let r = *rank;
                let mut buf = vec![0.0f32; s * h];
                for (pos, &raw_id) in token_ids.iter().enumerate() {
                    let id = raw_id as usize;
                    let u_row = &emb_u[id * r..(id + 1) * r];
                    let dst = &mut buf[pos * h..(pos + 1) * h];
                    for k_i in 0..r {
                        let u_val = u_row[k_i];
                        let v_row = &emb_v[k_i * h..(k_i + 1) * h];
                        axpy_f32(dst, v_row, u_val);
                    }
                }
                buf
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
                let mut buf = vec![0.0f32; s * h];
                for (pos, &raw_id) in token_ids.iter().enumerate() {
                    let slot = match tok_remap {
                        Some(map) => map[raw_id as usize],
                        None => raw_id as usize,
                    };
                    let dst = &mut buf[pos * h..(pos + 1) * h];
                    if slot < *exact_k {
                        dst.copy_from_slice(&emb_exact_data[slot * h..(slot + 1) * h]);
                    } else {
                        let tail_idx = slot - *exact_k;
                        let u_row = &emb_u_data[tail_idx * r..(tail_idx + 1) * r];
                        for k_i in 0..r {
                            let u_val = u_row[k_i];
                            let v_row = &emb_v_data[k_i * h..(k_i + 1) * h];
                            axpy_f32(dst, v_row, u_val);
                        }
                    }
                }
                buf
            }
        };
        self.norm.forward_inplace(&mut out);
        out
    }
}

/// Precompute half-dim RoPE tables `[seq_len, head_dim / 2]` since ModernBERT duplicates
/// `[cos, cos]` and `[sin, sin]` across the two halves of each head.
fn build_rope_half_cache(seq_len: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / (theta.powf((2 * i) as f64 / head_dim as f64) as f32))
        .collect();
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    for p in 0..seq_len {
        let pf = p as f32;
        for &f in &inv_freq {
            cos_v.push((pf * f).cos());
            sin_v.push((pf * f).sin());
        }
    }
    (cos_v, sin_v)
}

/// Reusable scratch buffers for a single `forward_logits` call so all layers run with zero
/// per-layer heap allocations.
struct ForwardScratch {
    norm_buf: Vec<f32>,    // [s * hidden_size]
    qkv_buf: Vec<f32>,     // [s * 3 * hidden_size]
    q_heads: Vec<f32>,     // [num_heads * s * head_dim]
    k_heads: Vec<f32>,     // [num_heads * s * head_dim]
    v_heads: Vec<f32>,     // [num_heads * s * head_dim]
    ctx_buf: Vec<f32>,     // [s * hidden_size]
    out_buf: Vec<f32>,     // [s * hidden_size]
    mlp_h_buf: Vec<f32>,   // [s * 2 * intermediate_size]
    mlp_act_buf: Vec<f32>, // [s * intermediate_size]
    global_scores: Vec<f32>, // [num_heads * s * s] (only allocated if any global layer)
    head_out: Vec<f32>,      // [num_heads * s * head_dim]
}

impl ForwardScratch {
    fn new(cfg: &ModelConfig, s: usize, has_global: bool) -> Self {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let d = cfg.head_dim();
        let inter = cfg.intermediate_size;
        Self {
            norm_buf: vec![0.0f32; s * h],
            qkv_buf: vec![0.0f32; s * 3 * h],
            q_heads: vec![0.0f32; nh * s * d],
            k_heads: vec![0.0f32; nh * s * d],
            v_heads: vec![0.0f32; nh * s * d],
            ctx_buf: vec![0.0f32; s * h],
            out_buf: vec![0.0f32; s * h],
            mlp_h_buf: vec![0.0f32; s * 2 * inter],
            mlp_act_buf: vec![0.0f32; s * inter],
            global_scores: if has_global {
                vec![0.0f32; nh * s * s]
            } else {
                Vec::new()
            },
            head_out: vec![0.0f32; nh * s * d],
        }
    }
}

struct ModernBertAttention {
    wqkv: LinearLayer,
    wo: LinearLayer,
    num_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    half_window: usize,
    is_global: bool,
    scale: f32,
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
            half_window: cfg.local_attention / 2,
            is_global: layer_idx.is_multiple_of(cfg.global_attn_every_n_layers),
            scale: 1.0f32 / (head_dim as f32).sqrt(),
        })
    }

    /// Fused QKV projection, RoPE, and local/global SDPA.
    fn forward(
        &self,
        x: &[f32],
        s: usize,
        cos_half: &[f32],
        sin_half: &[f32],
        scratch: &mut ForwardScratch,
    ) {
        self.wqkv.forward_into(x, s, &mut scratch.qkv_buf);
        self.forward_from_qkv(s, cos_half, sin_half, scratch);
    }
}

struct ModernBertMLP {
    wi: LinearLayer,
    wo: LinearLayer,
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
        x: &mut [f32],
        s: usize,
        cos_half: &[f32],
        sin_half: &[f32],
        scratch: &mut ForwardScratch,
    ) {
        if let Some(ref norm) = self.attn_norm {
            norm.forward_into(x, &mut scratch.norm_buf);
            // Borrow split: pass `norm_buf` via temporary swap or pass slice after copying?
            // Even simpler: compute attention from `norm_buf` by swapping `x`? No — `x` is needed for residual!
            // Pass `norm_buf` cleanly via `attn_forward_from_norm`:
            self.attn_from_norm(s, cos_half, sin_half, scratch);
        } else {
            self.attn.forward(x, s, cos_half, sin_half, scratch);
        }
        for (xi, &ao) in x.iter_mut().zip(scratch.out_buf.iter()) {
            *xi += ao;
        }
        self.mlp_norm.forward_into(x, &mut scratch.norm_buf);
        self.mlp_from_norm(s, scratch);
        for (xi, &mo) in x.iter_mut().zip(scratch.out_buf.iter()) {
            *xi += mo;
        }
    }

    #[inline]
    fn attn_from_norm(
        &self,
        s: usize,
        cos_half: &[f32],
        sin_half: &[f32],
        scratch: &mut ForwardScratch,
    ) {
        // Project QKV directly from `scratch.norm_buf` into `scratch.qkv_buf`, then run attention.
        self.attn
            .wqkv
            .forward_into(&scratch.norm_buf, s, &mut scratch.qkv_buf);
        self.attn
            .forward_from_qkv(s, cos_half, sin_half, scratch);
    }

    #[inline]
    fn mlp_from_norm(&self, s: usize, scratch: &mut ForwardScratch) {
        self.mlp
            .wi
            .forward_into(&scratch.norm_buf, s, &mut scratch.mlp_h_buf);
        geglu_fused(
            &scratch.mlp_h_buf,
            &mut scratch.mlp_act_buf,
            s,
            self.mlp.intermediate_size,
        );
        self.mlp
            .wo
            .forward_into(&scratch.mlp_act_buf, s, &mut scratch.out_buf);
    }
}

impl ModernBertAttention {
    /// Remainder of attention after `wqkv` has already written into `scratch.qkv_buf`.
    fn forward_from_qkv(
        &self,
        s: usize,
        cos_half: &[f32],
        sin_half: &[f32],
        scratch: &mut ForwardScratch,
    ) {
        let h = self.hidden_size;
        let nh = self.num_heads;
        let d = self.head_dim;
        let half = d / 2;
        let head_stride = s * d;

        for pos in 0..s {
            let qkv_row = &scratch.qkv_buf[pos * 3 * h..(pos + 1) * 3 * h];
            let q_in_all = &qkv_row[0..h];
            let k_in_all = &qkv_row[h..2 * h];
            let v_in_all = &qkv_row[2 * h..3 * h];
            let c_row = &cos_half[pos * half..(pos + 1) * half];
            let s_row = &sin_half[pos * half..(pos + 1) * half];

            for head in 0..nh {
                let src_off = head * d;
                let dst_off = head * head_stride + pos * d;

                let q_src = &q_in_all[src_off..src_off + d];
                let q_dst = &mut scratch.q_heads[dst_off..dst_off + d];
                for i in 0..half {
                    let c = c_row[i];
                    let sn = s_row[i];
                    let a = q_src[i];
                    let b = q_src[i + half];
                    q_dst[i] = a * c - b * sn;
                    q_dst[i + half] = b * c + a * sn;
                }

                let k_src = &k_in_all[src_off..src_off + d];
                let k_dst = &mut scratch.k_heads[dst_off..dst_off + d];
                for i in 0..half {
                    let c = c_row[i];
                    let sn = s_row[i];
                    let a = k_src[i];
                    let b = k_src[i + half];
                    k_dst[i] = a * c - b * sn;
                    k_dst[i + half] = b * c + a * sn;
                }

                scratch.v_heads[dst_off..dst_off + d]
                    .copy_from_slice(&v_in_all[src_off..src_off + d]);
            }
        }

        let scale = self.scale;
        let q_heads = &scratch.q_heads;
        let k_heads = &scratch.k_heads;
        let v_heads = &scratch.v_heads;

        if self.is_global {
            let scores_all = &mut scratch.global_scores[..nh * s * s];
            let head_out_all = &mut scratch.head_out[..nh * s * d];

            // Run BLAS GEMMs on the main thread so Accelerate uses all P-cores without
            // oversubscribing against Rayon, and parallelize softmax across heads in Rayon.
            for head in 0..nh {
                let q_h = &q_heads[head * head_stride..(head + 1) * head_stride];
                let k_h = &k_heads[head * head_stride..(head + 1) * head_stride];
                let scores = &mut scores_all[head * s * s..(head + 1) * s * s];
                accel::sgemm_nt(s, s, d, scale, q_h, k_h, scores);
            }

            if s >= 96 {
                scores_all
                    .par_chunks_exact_mut(s * s)
                    .for_each(|scores| softmax_matrix_inplace(scores, s));
            } else {
                scores_all
                    .chunks_exact_mut(s * s)
                    .for_each(|scores| softmax_matrix_inplace(scores, s));
            }

            for head in 0..nh {
                let scores = &scores_all[head * s * s..(head + 1) * s * s];
                let v_h = &v_heads[head * head_stride..(head + 1) * head_stride];
                let head_out = &mut head_out_all[head * head_stride..(head + 1) * head_stride];
                accel::sgemm_nn(s, d, s, 1.0, scores, v_h, head_out);
            }

            for pos in 0..s {
                let dst_row = &mut scratch.ctx_buf[pos * h..(pos + 1) * h];
                for head in 0..nh {
                    let src_off = head * head_stride + pos * d;
                    dst_row[head * d..(head + 1) * d]
                        .copy_from_slice(&head_out_all[src_off..src_off + d]);
                }
            }
        } else {
            // Blocked sliding-window local attention: uses BLAS sgemm on [BLOCK, K] tiles
            // (<= 64 x 192, stays in L1/L2 and executes on AMX) with block-batched exp_inplace.
            const BLOCK: usize = 64;
            let half_w = self.half_window;
            let max_bk = (BLOCK + 2 * half_w).min(s);
            let head_out_all = &mut scratch.head_out[..nh * s * d];

            let run_local_head = |(head, head_out): (usize, &mut [f32])| {
                let q_h = &q_heads[head * head_stride..(head + 1) * head_stride];
                let k_h = &k_heads[head * head_stride..(head + 1) * head_stride];
                let v_h = &v_heads[head * head_stride..(head + 1) * head_stride];
                let mut block_scores = vec![0.0f32; BLOCK * max_bk];

                let mut qb_start = 0usize;
                while qb_start < s {
                    let qb_end = (qb_start + BLOCK).min(s);
                    let bq = qb_end - qb_start;
                    let kb_start = qb_start.saturating_sub(half_w);
                    let kb_end = (qb_end + half_w).min(s);
                    let bk = kb_end - kb_start;

                    let sc = &mut block_scores[..bq * bk];
                    accel::sgemm_nt(
                        bq,
                        bk,
                        d,
                        scale,
                        &q_h[qb_start * d..qb_end * d],
                        &k_h[kb_start * d..kb_end * d],
                        sc,
                    );

                    for r in 0..bq {
                        let i = qb_start + r;
                        let c_start = i.saturating_sub(half_w) - kb_start;
                        let c_end = (i + half_w + 1).min(s) - kb_start;
                        let row = &mut sc[r * bk..(r + 1) * bk];
                        let max_v = accel::max_f32(&row[c_start..c_end]);
                        row[..c_start].fill(0.0);
                        accel::add_scalar_inplace(&mut row[c_start..c_end], -max_v);
                        row[c_end..bk].fill(0.0);
                    }

                    accel::exp_inplace(sc);

                    for r in 0..bq {
                        let i = qb_start + r;
                        let c_start = i.saturating_sub(half_w) - kb_start;
                        let c_end = (i + half_w + 1).min(s) - kb_start;
                        let row = &mut sc[r * bk..(r + 1) * bk];
                        row[..c_start].fill(0.0);
                        row[c_end..bk].fill(0.0);
                        let sum = accel::sum_f32(&row[c_start..c_end]);
                        accel::mul_scalar_inplace(&mut row[c_start..c_end], 1.0f32 / sum);
                    }

                    accel::sgemm_nn(
                        bq,
                        d,
                        bk,
                        1.0,
                        sc,
                        &v_h[kb_start * d..kb_end * d],
                        &mut head_out[qb_start * d..qb_end * d],
                    );

                    qb_start = qb_end;
                }
            };

            if s >= 96 {
                head_out_all
                    .par_chunks_exact_mut(s * d)
                    .enumerate()
                    .for_each(run_local_head);
            } else {
                head_out_all
                    .chunks_exact_mut(s * d)
                    .enumerate()
                    .for_each(run_local_head);
            }

            for pos in 0..s {
                let dst_row = &mut scratch.ctx_buf[pos * h..(pos + 1) * h];
                for head in 0..nh {
                    let src_off = head * head_stride + pos * d;
                    dst_row[head * d..(head + 1) * d]
                        .copy_from_slice(&head_out_all[src_off..src_off + d]);
                }
            }
        }

        self.wo.forward_into(&scratch.ctx_buf, s, &mut scratch.out_buf);
    }
}

pub struct ModernBertPiiModel {
    pub cfg: ModelConfig,
    pub labels: Vec<String>,
    pub o_label_id: usize,
    embeddings: ModernBertEmbeddings,
    layers: Vec<ModernBertLayer>,
    final_norm: NoBiasLayerNorm,
    head_dense: LinearLayer,
    head_norm: NoBiasLayerNorm,
    classifier: LinearLayer,
    cos_global: Vec<f32>,
    sin_global: Vec<f32>,
    cos_local: Vec<f32>,
    sin_local: Vec<f32>,
    max_cached_seq: usize,
    has_global: bool,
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
        let ws = WeightStore::load(&weights_path, group_size)?;

        let embeddings = ModernBertEmbeddings::load(&cfg, &ws)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ModernBertLayer::load(&cfg, i, &ws)?);
        }
        let has_global = layers.iter().any(|l| l.attn.is_global);
        let final_norm = NoBiasLayerNorm::load(&ws, "final_norm", cfg.hidden_size, cfg.norm_eps)?;
        let head_dense = ws.linear_no_bias("head_dense", cfg.hidden_size, cfg.hidden_size)?;
        let head_norm = NoBiasLayerNorm::load(&ws, "head_norm", cfg.hidden_size, cfg.norm_eps)?;
        let classifier = ws.linear("classifier", cfg.hidden_size, cfg.num_labels())?;

        let (cos_global, sin_global) =
            build_rope_half_cache(max_cached_seq, cfg.head_dim(), cfg.global_rope_theta);
        let (cos_local, sin_local) = if (cfg.local_rope_theta - cfg.global_rope_theta).abs() < 1e-6
        {
            (cos_global.clone(), sin_global.clone())
        } else {
            build_rope_half_cache(max_cached_seq, cfg.head_dim(), cfg.local_rope_theta)
        };

        let labels = cfg.ordered_labels();
        let o_label_id = cfg.o_label_id();
        Ok(Self {
            cfg,
            labels,
            o_label_id,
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
            has_global,
        })
    }

    /// Run forward pass for a single sequence of token IDs, returning flat logits `[seq_len, num_labels]`.
    pub fn forward_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let s = token_ids.len();
        if s == 0 {
            return Ok(Vec::new());
        }
        let mut x = self.embeddings.forward_1d(token_ids);
        let mut scratch = ForwardScratch::new(&self.cfg, s, self.has_global);

        let half = self.cfg.head_dim() / 2;
        let dyn_rope = if s > self.max_cached_seq {
            let (cg, sg) = build_rope_half_cache(s, self.cfg.head_dim(), self.cfg.global_rope_theta);
            let (cl, sl) = if (self.cfg.local_rope_theta - self.cfg.global_rope_theta).abs() < 1e-6
            {
                (cg.clone(), sg.clone())
            } else {
                build_rope_half_cache(s, self.cfg.head_dim(), self.cfg.local_rope_theta)
            };
            Some((cg, sg, cl, sl))
        } else {
            None
        };

        let (cos_g, sin_g, cos_l, sin_l): (&[f32], &[f32], &[f32], &[f32]) =
            if let Some((ref cg, ref sg, ref cl, ref sl)) = dyn_rope {
                (cg, sg, cl, sl)
            } else {
                let n = s * half;
                (
                    &self.cos_global[..n],
                    &self.sin_global[..n],
                    &self.cos_local[..n],
                    &self.sin_local[..n],
                )
            };

        for layer in &self.layers {
            if layer.attn.is_global {
                layer.forward(&mut x, s, cos_g, sin_g, &mut scratch);
            } else {
                layer.forward(&mut x, s, cos_l, sin_l, &mut scratch);
            }
        }

        self.final_norm.forward_into(&x, &mut scratch.norm_buf);
        self.head_dense
            .forward_into(&scratch.norm_buf, s, &mut scratch.out_buf);
        gelu_erf_slice(&scratch.out_buf, &mut x);
        self.head_norm.forward_into(&x, &mut scratch.norm_buf);

        let mut logits = vec![0.0f32; s * self.cfg.num_labels()];
        self.classifier.forward_into(&scratch.norm_buf, s, &mut logits);
        Ok(logits)
    }
}
