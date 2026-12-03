# Weight-Space Programming Experiment Report: Sub-10M CPU PII Detection

## 1. Objective & Constraints

- **Goal:** Build a **≤10M-parameter** neural PII detector & redactor achieving **≥95% exact-span F1** on the **35 Core High-Risk PII/PHI/PCI entity types** of [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII), deployed as a standalone native Rust CPU executable via [`huggingface/candle`](https://github.com/huggingface/candle).
- **Constraint:** Strictly **pure Weight-Space Programming** (zero gradient descent, zero backpropagation, zero fine-tuning loops — all analysis, pruning, factorization, quantization, and surgical weight tests operate directly on weight tensors and gradient-free forward passes).
- **Data Hygiene:**
  - `nvidia/Nemotron-PII` has 100,000 `train` rows (`[0:50000]` US, `[50000:100000]` international) and 100,000 `test` rows (`[0:50000]` US, `[50000:100000]` international).
  - **WSP probe & frequency statistics:** strictly `train` (`train[0:15000] + train[50000:65000]` for token counts; `train[45000:47500] + train[95000:97500]` for activation/error audits).
  - **Unseen development validation (`dev_unseen`):** `test[0:2500] + test[50000:52500]` (5,000 balanced docs) — used to compare compression and quantization candidates.
  - **Sealed final test (`final_test`):** `test[10000:20000] + test[60000:70000]` (20,000 balanced docs) — **never inspected or used for selection**, evaluated once at the end.

---

## 2. Architecture Audit & Early Bug Discoveries

### Why `ettin-17m` Instead of `deberta-v3-small`
Inspecting parameter counts directly in `.safetensors`:
- `OpenMed-PII-SuperClinical-Small-44M-v1` (`deberta-v3-small`) actually contains **141,385,834 total parameters** (`44M` backbone + `~98M` for its 128k-vocab embedding table) — over the 100M ceiling.
- `kalyan-ks/ettin-17m-nemotron-pii` (7-layer ModernBERT, `H=256`, `4` heads, `intermediate=384`) contains **16,890,731 total parameters**, with a striking imbalance:
  - `embeddings.tok_embeddings.weight [50368, 256]`: **12,894,208 params (76.34%)**
  - All 7 transformer layers + head + classifier: **3,996,267 params (23.66%)**

### Three Critical Engineering Findings Caught via Direct Weight & Forward-Pass Inspection
1. **`local_rope_theta` mismatch (`transformers 5.0` vs `4.57`):** `config.json` specifies `rope_parameters.sliding_attention.rope_theta = 160000.0`, whereas `transformers 4.57` defaults `local_rope_theta = 10000.0` (causing a **4.0-logit** silent error). Implementing a standalone ModernBERT module in Python ([wsp/modernbert.py](../wsp/modernbert.py)) and Rust ([pii-redact/src/model.rs](../pii-redact/src/model.rs)) eliminated framework version drift and achieved **`0.00e+00`** parity with HF ModernBERT.
2. **CUDA SDPA padding-row NaN leak in sliding-window attention:** For padded queries >64 tokens past the last real token, every key inside the ±64 sliding window is padded (`-inf`), causing `softmax([-inf,...]) = NaN` in CUDA SDPA, which then leaked through global attention (`0.0 * NaN`) and turned predictions into class `0` (`B-account_number`). Allowing padded queries to self-attend on the diagonal (while real queries remain strictly masked from padded keys) fixed it completely.
3. **Pre-tokenization regime (`raw` 69.8% → `word_punct` + word logit pooling 96.8%):** Inspecting missed tokens (`'Ġ+'`, `'Ġ0'`, `'Ġ407'`, `'Ġ49'`) revealed `ettin-17m` was trained with word-level pre-tokenization (`is_split_into_words=True`, without leading BPE `Ġ` space prefixes):

| Pretokenization & Decoding (1k balanced sample) | Exact-Span Micro F1 | Precision | Recall |
|---|---:|---:|---:|
| Raw string BPE (`Ġ`-prefixed) | 69.77% | 63.38% | 77.61% |
| Whitespace pre-split (`\S+`), subword decode | 92.49% | 90.08% | 95.03% |
| Word/punct pre-split (`\w+\|[^\w\s]`), subword decode | 94.05% | 92.29% | 95.87% |
| Word/punct + word mean-logit pooling | 96.09% | 95.32% | 96.87% |
| Word/punct + word mean-logit pooling + adjacent same-label merge (gap ≤ 1) | **96.89%** | **96.48%** | **97.31%** |

---

## 3. Pure Weight-Space Compression (Zero Gradients)

### Stage 1: Exact Mathematically Reachable Vocabulary Pruning (`16.89M → 9.06M`)
Under `\w+|[^\w\s]` pre-tokenization, every BPE input unit is either purely `\w+` or a single non-whitespace punctuation character. Therefore:
- All **28,831** `Ġ`-prefixed tokens, whitespace/newline tokens, multi-punctuation merges, and unused padding slots are **mathematically unreachable**.
- Computing the exact reachable token closure and filtering the BPE merge DAG ([wsp/compress_analyze.py](../wsp/compress_analyze.py)) compacts the vocabulary from **50,368 → 19,764** tokens (`50,009 → 19,405` merges) and `tokenizer.json` from **3.5 MB → 639 KB**.
- Verification across 20,000 US + international docs: **0 unreachable tokens seen, 0 tokenization mismatches, `0.00e+00` max logit diff**.
- Total parameters drop from **16,890,731 → 9,056,107 (-46.4%)** with **literally zero accuracy loss**.

### Stage 2: Global Weighted SVD vs. Hybrid Exact-Top-K + Tail SVD (`9.06M → 5.38M–7.39M`)
Token frequency analysis on 30,000 `train` probe docs revealed extreme skew:
- Top-2,048 tokens cover **89.27%** of occurrences; Top-4,096 cover **95.74%**; Top-6,144 cover **98.13%**; Top-8,192 cover **99.23%**.

Comparing global importance-weighted SVD (`E ≈ U_r @ V_r`) against **Hybrid Exact-Top-K + Importance-Weighted Tail SVD** (keeping top-`K` tokens by `tot_cnt + 5 * pii_cnt`, plus all 256 byte tokens and specials, at full 256-dim rank, and SVD-factorizing only the rare tail) on `dev_unseen` (5,000 unseen docs):

| Method (Zero Gradients) | Total Params | Exact-Span Micro F1 | Macro F1 | Char Redact F1 |
|---|---:|---:|---:|---:|
| Lossless Pruned Vocab (`19,764` exact) | 9.06M | 96.78% | 95.60% | 99.10% |
| Global Weighted SVD `rank=192` | 7.84M | 92.90% | 90.61% | 98.28% |
| Global Weighted SVD `rank=160` | 7.20M | 86.41% | 83.26% | 96.97% |
| Global Weighted SVD `rank=128` | 6.56M | 67.67% | 54.89% | 91.21% |
| Global Weighted SVD `rank=96` | 5.92M | 30.74% | 22.32% | 59.98% |
| Global Weighted SVD `rank=64` | 5.28M | 4.69% | 4.80% | 17.54% |
| **Hybrid Exact `K=12288` + Tail `R=32`** | **7.39M** | **96.61%** | **95.51%** | **99.03%** |
| **Hybrid Exact `K=10240` + Tail `R=48`** | **7.09M** | **96.59%** | **95.48%** | **99.02%** |
| **Hybrid Exact `K=10240` + Tail `R=32`** *(Flagship)* | **6.93M** | **96.47%** | **95.38%** | **98.99%** |
| **Hybrid Exact `K=8192` + Tail `R=32`** | **6.47M** | **96.03%** | **95.27%** | **98.83%** |
| **Hybrid Exact `K=6144` + Tail `R=32`** | **6.01M** | **95.39%** | **95.01%** | **98.62%** |
| **Hybrid Exact `K=4096` + Tail `R=48`** | **5.81M** | **95.06%** | **94.51%** | **98.50%** |

**Key takeaway:** At ~6.5M params, Hybrid Exact-Top-K + Tail-SVD beats global weighted SVD by **+28.36 F1 points** (`96.03%` vs `67.67%`), because the frequent-token embedding manifold has high intrinsic rank, whereas rare tail tokens tolerate rank-32 compression cleanly. Reordering `tokenizer.json` IDs directly so `0..K-1` are exact and `K..V-1` are tail eliminates any runtime lookup-remap table.

*(We also tested Layer-0 input-metric iterative Frobenius selection and LayerNorm-space tail SVD in [wsp/wsp_optimize.py](../wsp/wsp_optimize.py) and [wsp/export_wsp_models.py](../wsp/export_wsp_models.py); both trailed simple frequency+PII-weighted RawSVD by ~0.10–0.15% F1 because Frobenius-residual sorting promoted rare high-norm junk tokens into exact slots.)*

---

## 4. Mechanistic Weight Audit & Honest Negative Results

In [wsp/audit_weights.py](../wsp/audit_weights.py) and [wsp/wsp_optimize.py](../wsp/wsp_optimize.py) we audited the internal weights on 5,000 `train` probe docs:
1. **Backbone MLP Neuron Activity (`7 × 384 = 2,688` GeGLU neurons):** Measuring `RMS(post_geglu_act) * ||Wo[:, j]||_2` showed **`0 / 2,688` dead neurons** (all neurons had >5% of layer-median residual contribution). Because the 7-layer backbone is already tiny (`4.00M` params total), it is densely packed with no free structured-pruning slack.
2. **Classifier Geometry & Surgical Direction Editing (Negative Result):**
   - `classifier.weight [107, 256]` rows have uniform norms (`0.81–0.95`), near-zero biases (`-0.015..+0.015`), and low cross-class cosine similarity (`max = +0.22`).
   - Keeping the 40 non-core label rows (`date`, `company_name`, `city`, `url`, etc.) as negative competitor classes (mapped to `O` at decode time, costing only 10k params) prevents non-core entities from leaking into Core PII predictions.
   - Applying zero-gradient contrastive direction nudges `W[c] += α * norm(mean(h_FN_c) - mean(h_FP_c))` and bias shifts across Core PII rows (`0.14%–0.22%` of weights) **slightly reduced** `dev_unseen` F1 (`96.78% → 96.55%` at `α=0.04`). Inspecting concrete `train` "false positives" explained why: many flagged `ssn` and `last_name` FPs were actually **valid unlabeled PII entities** in the synthetic dataset (e.g., `"with the ssn 533-71-8932"`), so pushing away from them harmed recall on true PII. This closely parallels the Gemma 3 270M negative result in Takehi et al. (2026) — when no single broken circuit exists, blanket weight nudges do not beat a well-converged classifier.

---

## 5. Weight-Space Quantization Study (`BF16 → Q8 → Q4/Q8 → Q4`)

To minimize disk footprint for distribution and edge deployment, we tested three single-file `.safetensors` symmetric quantization formats ([wsp/quantize_wsp.py](../wsp/quantize_wsp.py)) natively decoded by our Rust `candle` binary:
- **`q8`:** Per-row symmetric INT8 stored as `U8` (`+128` offset, universal across `candle-core` DTypes) + `F16` per-row scale (`1D` norms/biases kept in `F32`).
- **`q4_emb_q8_body`:** Group-32 packed 4-bit (`U8` two nibbles `+8` offset + `F16` scale) on embedding matrices (`emb_exact`/`tok_embeddings`, `emb_u`), `q8` on the 4.00M backbone & head.
- **`q4_all`:** Group-32 packed 4-bit across all 2D matrices.

### `dev_unseen` (5,000 unseen docs) Sweep

| Base Model | Quantization | File Size | Compression vs 33 MB | Micro F1 | Macro F1 | Char Redact F1 |
|---|---|---:|---:|---:|---:|---:|
| `6.93M` Flagship | `BF16` | 13.22 MB | 2.5× | 96.47% | 95.38% | 98.99% |
| `6.93M` Flagship | **`q8`** | **6.69 MB** | **4.9×** | **96.46%** | **95.48%** | **98.96%** |
| `6.93M` Flagship | **`q4_emb_q8_body`** | **5.44 MB** | **6.1×** | **95.25%** | **93.79%** | **98.76%** |
| `6.93M` Flagship | `q4_all` | 3.74 MB | 8.8× | 43.74% | 41.85% | 80.99% |
| `9.06M` Lossless | `BF16` | 17.28 MB | 1.9× | 96.78% | 95.60% | 99.10% |
| `9.06M` Lossless | **`q8`** | **8.72 MB** | **3.8×** | **96.77%** | **95.66%** | **99.08%** |
| `9.06M` Lossless | `q4_emb_q8_body` | 6.57 MB | 5.0× | 95.67% | 94.10% | 98.88% |
| `9.06M` Lossless | `q4_all` | 4.88 MB | 6.8× | 43.83% | 41.95% | 81.12% |

Consistent with the MLP audit, the densely-packed 4.00M transformer backbone collapses at 4-bit (`43.7%`), while per-row `q8` is virtually lossless (`-0.01%`) and 4-bit embeddings + 8-bit backbone still exceed 95% F1 at `5.44 MB`.

---

## 6. Sealed Final Test Results (20,000 Untouched Docs) & Rust CPU Benchmarks

Evaluated once on `test[10000:20000] + test[60000:70000]` (20,000 docs, 93,834 Core PII spans), plus end-to-end streaming verification of the compiled Rust `pii-redact` binary (`candle 0.11.1`, `rustc 1.100.1`, `-C target-cpu=native` AVX2/FMA on AMD Ryzen 5 5600X) over 1,000 sealed test docs:

| Package | Params | Weights | Sealed 20k Micro F1 | Precision | Recall | Macro F1 | Char Redact F1 | Rust 1k F1 | Rust Load | Rust p50 / Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16.89M | 33.0 MB | 96.50% | 96.16% | 96.84% | 95.51% | 99.10% | — | — | — |
| `dist/model-lossless-9m` (`q8`) | 9.06M | 8.72 MB | **96.44%** | 96.09% | 96.79% | 95.45% | **99.09%** | 96.65% | 70 ms | 37.1 ms / 45.0 ms (22.2 docs/s) |
| `dist/model` (`6.93M q8`) | 6.93M | 6.69 MB | **96.13%** | 95.96% | 96.31% | 95.28% | **98.97%** | 96.28% | 55 ms | 36.7 ms / 44.7 ms (22.3 docs/s) |
| `dist/model-ultra-5mb` (`q4/q8`) | 6.93M | 5.44 MB | **94.96%** | 94.71% | 95.21% | 93.57% | **98.74%** | 94.88% | 58 ms | 36.6 ms / 44.4 ms (22.5 docs/s) |

### Thread-Scaling Finding on Ryzen 5 5600X (6C / 12T)
Because `H=256` GEMMs are small, spawning 12 hyperthreads caused synchronization overhead (`123.1 ms` on 807-char text vs **`43.0 ms` at 4 threads — 2.86× faster**, and **`14.6 ms` single-core** on 201-char text). `pii-redact` automatically caps its Rayon thread pool to `(logical_cores / 2).clamp(1, 4)` unless overridden via `--threads` or `RAYON_NUM_THREADS`.

---

## 7. Full 55-Entity Head-to-Head on 20,000 Sealed Test Docs

Evaluating all **55 Nemotron-PII entity types** (`170,703` total gold spans, [wsp/eval_all55_20k.py](../wsp/eval_all55_20k.py), [artifacts/final_all55_20k_results.json](../artifacts/final_all55_20k_results.json)):

| Model | Params | Weights | All-55 Micro F1 | Delta vs `ettin-17m` | Precision | Recall | Macro (All 55) | Macro (Core 35) | Macro (Non-Core 20) | Char Redact F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16.89M | 33.0 MB | 92.63% | — | 93.47% | 91.81% | 92.60% | 95.54% | 87.44% | 97.01% |
| **WSP Lossless (`9.06M Q8`)** | **9.06M** | **8.72 MB** | **92.50%** | **-0.13%** | 93.10% | 91.91% | **92.45%** | 95.45% | **87.21%** | **97.03%** |
| **WSP Flagship (`6.93M Q8`)** | **6.93M** | **6.69 MB** | **92.00%** | **-0.64%** | 92.84% | 91.17% | **92.00%** | 95.28% | 86.27% | **96.82%** |
| **WSP Ultra (`6.93M Q4/Q8`)** | **6.93M** | **5.44 MB** | **90.60%** | **-2.03%** | 91.73% | 89.51% | **90.12%** | 93.57% | 84.08% | **96.46%** |

- **`9.06M Q8` (`8.72 MB`)** retains full non-core performance (`-0.13%` Micro F1 across all 55 entities, `+0.02%` Char Redact F1) because all 19,764 reachable tokens stay exact prior to per-row INT8 quantization.
- **`6.93M Q8` (`6.69 MB`)** shows the expected specialization from weighting Top-10,240 exact slots toward Core High-Risk PII (`tot_cnt + 5 * pii_cnt`): Core-35 Macro drops only `-0.26%`, while Non-Core 20 Macro drops `-1.17%` (led by rarer demographic/geographic tokens: `sexuality` `-3.60%`, `race_ethnicity` `-3.50%`, `city` `-2.85%`, `political_view` `-2.70%`, `company_name` `-1.88%`).

---

## 8. Summary: What WSP Added vs. What It Did Not Add

| Dimension | Outcome | Details |
|---|---|---|
| **Weight & tokenization diagnosis** | **Major win** | Uncovered `local_rope_theta=160000` bug, word-punct pre-tokenization regime (`69.8% → 96.5%`), and 30,604 mathematically dead embedding rows |
| **Lossless structural pruning** | **Major win** | `16.89M → 9.06M` (`-46.4%` params), `tokenizer.json` `3.5 MB → 639 KB` (`-82%`), **`0.00e+00`** logit diff |
| **Zero-remap Hybrid Exact + Tail SVD** | **Major win** | `9.06M → 6.93M` (`-59.0%` total params), beating global SVD by `+28.4` F1 points at ~6.5M |
| **Weight-space Q8 / Q4+Q8 quantization** | **Major win** | `33.0 MB → 6.69 MB` (`4.9×`, `-0.08%` F1) and `5.44 MB` (`6.1×`, `94.96%` F1), native Rust `candle` support |
| **Backbone MLP pruning / 4-bit backbone** | **Negative result (rejected)** | `0 / 2,688` dead GeGLU neurons; 4-bit backbone collapsed to `43.7%` F1 |
| **Surgical classifier-direction edits** | **Negative result (rejected)** | Slightly hurt unseen F1 (`96.78% → 96.55%`) due to well-converged head + unlabeled synthetic PII in `train` |
| **Net accuracy above `ettin-17m`** | **Not claimed** | Base semantic PII detection comes from `ettin-17m`'s pretrained + fine-tuned `4.00M` backbone; WSP provided zero-gradient diagnosis, structural compression, and quantization |

Published on Hugging Face Hub at [`nmilian/pii-wsp-ettin-7m`](https://huggingface.co/nmilian/pii-wsp-ettin-7m).
