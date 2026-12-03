---
license: mit
language:
- en
base_model:
- kalyan-ks/ettin-17m-nemotron-pii
base_model_relation: quantized
datasets:
- nvidia/Nemotron-PII
pipeline_tag: token-classification
tags:
- pii
- pii-detection
- ner
- privacy
- redaction
- modernbert
- candle
- rust
- cpu
- quantized
- weight-space-programming
model-index:
- name: pii-wsp-ettin-7m
  results:
  - task:
      type: token-classification
      name: PII Detection (35 Core High-Risk Entities)
    dataset:
      name: nvidia/Nemotron-PII (Sealed 20k Balanced Test)
      type: nvidia/Nemotron-PII
      split: test
    metrics:
    - type: f1
      value: 96.13
      name: Exact-Span Micro F1 (6.93M Q8)
    - type: precision
      value: 95.96
      name: Precision (6.93M Q8)
    - type: recall
      value: 96.31
      name: Recall (6.93M Q8)
  - task:
      type: token-classification
      name: PII Detection (All 55 Entities)
    dataset:
      name: nvidia/Nemotron-PII (Sealed 20k Balanced Test)
      type: nvidia/Nemotron-PII
      split: test
    metrics:
    - type: f1
      value: 92.00
      name: Exact-Span Micro F1 (6.93M Q8)
---

# pii-wsp-ettin-7m

A **6.93M-parameter (`6.69 MB`)** CPU-ready PII/PHI/PCI detection model compressed from [`kalyan-ks/ettin-17m-nemotron-pii`](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (`16.89M`, `33 MB`) purely via **zero-gradient Weight-Space Programming** (inspired by [Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)) — achieving **96.13% exact-span Micro F1** and **98.97% char-level redaction F1** across **35 Core High-Risk PII entity types** on 20,000 sealed test documents from [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII).

Designed to run natively on CPU in a standalone Rust [`candle`](https://github.com/huggingface/candle) executable (`~37 ms` median per document on a 6-core x86-64 CPU, `~55 ms` cold start, zero Python runtime required). Full Rust CLI source code, Python Weight-Space Programming scripts, and evaluation harness are available at [`github.com/nelsonmilian/pii-wsp`](https://github.com/nelsonmilian/pii-wsp).

## Included Model Variants

This repository bundles three zero-gradient Weight-Space compressed & quantized packages (all using the exact same `639 KB` compacted tokenizer):

| Path in Repo | Variant | Total Params | Weights Size | Size vs `ettin-17m` (`33 MB`) | Core-35 Micro F1 (20k) | Core-35 Char F1 | All-55 Micro F1 (20k) | Best For |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `./` *(root)* | **Flagship Hybrid Q8** (`K=10240` exact + `R=32` tail SVD, per-row INT8) | **6,930,923** | **6.69 MB** | **4.9× smaller** | **96.13%** | **98.97%** | 92.00% | Default Core High-Risk PII redaction |
| `lossless-9m/` | **Lossless Pruned Q8** (`19,764` reachable exact, per-row INT8) | **9,056,107** | **8.72 MB** | **3.8× smaller** | **96.44%** | **99.09%** | **92.50%** | Max accuracy & full 55-entity coverage |
| `ultra-5mb/` | **Ultra Q4/Q8** (`6.93M`, group-32 INT4 embeddings + INT8 backbone) | **6,930,923** | **5.44 MB** | **6.1× smaller** | **94.96%** | **98.74%** | 90.60% | Tightest edge / container / binary footprint |
| *(reference)* | `kalyan-ks/ettin-17m-nemotron-pii` (BF16) | 16,890,731 | 33.0 MB (+3.5 MB tok) | 1.0× | 96.50% | 99.10% | 92.63% | Uncompressed upstream baseline |

*(Evaluated on 20,000 completely sealed test documents: `test[10000:20000]` US + `test[60000:70000]` international — 93,834 Core-35 spans / 170,703 All-55 spans.)*

---

## What Weight-Space Programming Changed (and Didn't Change)

All compression and quantization steps used **zero gradient descent, zero fine-tuning, and zero dataset leakage** (`train` split only for token statistics & audits):

### What Changed
1. **Reachable-Vocab Geometry & BPE DAG Pruning (`16.89M → 9.06M`, `0.00%` loss):**
   - `ettin-17m` places **76.3%** (`12.89M`) of its weights in `tok_embeddings [50368, 256]` and only **`4.00M`** in all 7 ModernBERT layers + NER head.
   - Weight & logit inspection revealed the model expects word/punctuation pre-tokenized inputs (`\w+|[^\w\s]`, `local_rope_theta = 160000`), leaving **30,604 of 50,368** vocabulary entries (all `Ġ` space-prefixed tokens, whitespace, multi-punctuation tokens, and padding slots) mathematically unreachable.
   - Pruning those rows and compacting the BPE merge DAG (`50,009 → 19,405` merges) cuts total parameters by **46.4%** and `tokenizer.json` by **82%** (`3.5 MB → 639 KB`) with **`0.00e+00`** max logit difference.
2. **Zero-Remap Hybrid Exact-Top-K + Importance-Weighted Tail SVD (`9.06M → 6.93M`):**
   - Global low-rank SVD collapses on the embedding matrix (`67.7%` F1 at `6.56M`).
   - Instead, `tokenizer.json` IDs are reordered by `train` frequency + 5× Core-PII context boost so IDs `0..10239` keep exact 256-dim embeddings (`emb_exact`, covering >99.5% of runtime tokens + all 256 raw bytes & specials) and IDs `10240..19763` factorize as rank-32 weighted SVD (`emb_u @ emb_v`), requiring **zero runtime lookup-remap table**.
3. **Single-File `.safetensors` Weight-Space Quantization (`13.2 MB → 6.69 MB` / `5.44 MB`):**
   - Per-row symmetric INT8 stored as `U8` (`+128` offset) + `F16` per-row scales (`q8`) halves disk size with only `-0.06%` to `-0.08%` F1 delta while preserving universal `candle-core` `DType::U8` compatibility.
   - Mixed group-32 packed 4-bit embeddings (`U8` two nibbles `+8` offset + `F16` scales) + 8-bit backbone (`q4_emb_q8_body`) reaches `5.44 MB` at `94.96%` Core-35 F1 (`98.74%` char redaction F1).
4. **Negative-Competitor Head Preservation:**
   - All 107 BIO classifier rows (55 entities, only 27k params) are retained so non-core entities (`date`, `company_name`, `city`, `url`) compete cleanly against Core PII instead of leaking as false positives.

### What Didn't Change (Honest Negative Results)
- **No new accuracy added over `ettin-17m`:** All base semantic PII recognition comes from `ettin-17m`'s already-trained `4.00M` transformer backbone.
- **No backbone pruning:** Auditing all `2,688` GeGLU MLP neurons across layers 0–6 found **`0` dead neurons**, and 4-bit quantization of the `4.00M` backbone collapsed to `43.7%` F1.
- **Blanket surgical classifier edits hurt unseen F1 (`96.78% → 96.55%`):** Unlike models with an isolated broken circuit, `ettin-17m` has no single failing direction to subtract, and many flagged `train` "false positives" were valid unlabeled PII spans in Nemotron-PII — so those edits were discarded.

See [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md) for the full Pareto curves, audits, and per-entity breakdowns.

---

## Weight & Tensor Format

Because this model uses a custom zero-remap hybrid embedding layout (`emb_exact` + `emb_u @ emb_v`) and custom `U8`-offset `Q8` / packed `Q4` tensors inside `model.safetensors`, it is loaded via a custom ModernBERT loader (not stock `AutoModelForTokenClassification` directly):

- **Unquantized 1D tensors (`norm.weight`, `classifier.bias`):** `F32`
- **Q8 2D weights (`<name>.q8`, `<name>.scale`):** `q8` is `U8` storing `round(w / scale) + 128` (`[-127..127]`); `scale` is `F16` `[rows, 1]`. Dequantize: `(q8.to(int16) - 128).float() * scale.float()`.
- **Q4 2D weights (`<name>.q4`, `<name>.scale`, group size 32):** `q4` is `U8 [rows, cols/2]` packing two nibbles `(q_lo + 8) | ((q_hi + 8) << 4)` for `q in [-7..7]`; `scale` is `F16 [rows, cols/32]`.
- **Embeddings:**
  - Root (`6.93M`) & `ultra-5mb/`: `exact_vocab_size = 10240`, `embedding_rank = 32`. Token IDs `< 10240` index `embeddings.emb_exact [10240, 256]`; token IDs `>= 10240` compute `embeddings.emb_u[id - 10240] @ embeddings.emb_v`.
  - `lossless-9m/`: standard `embeddings.tok_embeddings.weight [19764, 256]`.
- **Pretokenization & RoPE:** Pre-split input text with `\w+|[^\w\s]` and call `tokenizer.encode(words, is_pretokenized=True)`. Both global (`layer % 3 == 0`) and sliding-window (`local_attention = 128`) layers use `rope_theta = 160000.0` and exact erf GELU (`gelu_erf`).

### Quick Download via `hf` CLI

```bash
# Download the default 6.93M Q8 flagship (6.69 MB weights + 639 KB tokenizer)
hf download nmilian/pii-wsp-ettin-7m --include "config.json" "model.safetensors" "tokenizer.json" --local-dir ./pii-model

# Or download the lossless 9.06M Q8 variant (8.72 MB, best for all 55 entities)
hf download nmilian/pii-wsp-ettin-7m --include "lossless-9m/*" --local-dir ./pii-model-9m

# Or download the ultra-compact 5.44 MB Q4/Q8 variant
hf download nmilian/pii-wsp-ettin-7m --include "ultra-5mb/*" --local-dir ./pii-model-5mb
```

---

## Supported Entity Types

### 35 Core High-Risk PII Entities (Default Target)
- **Names:** `first_name`, `last_name`
- **Emails:** `email`
- **Phones:** `phone_number`, `fax_number`
- **Addresses & DOB:** `street_address`, `postcode`, `coordinate`, `date_of_birth`
- **IDs / SSNs / PHI / Device:** `ssn`, `national_id`, `tax_id`, `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `employee_id`, `customer_id`, `license_plate`, `vehicle_identifier`, `device_identifier`, `biometric_identifier`, `unique_id`
- **Financial:** `credit_debit_card`, `cvv`, `account_number`, `bank_routing_number`, `swift_bic`
- **Credentials & IPs:** `password`, `pin`, `api_key`, `http_cookie`, `user_name`, `ipv4`, `ipv6`, `mac_address`

*(All 20 remaining Nemotron-PII categories — `age`, `blood_type`, `city`, `company_name`, `country`, `county`, `date`, `date_time`, `education_level`, `employment_status`, `gender`, `language`, `occupation`, `political_view`, `race_ethnicity`, `religious_belief`, `sexuality`, `state`, `time`, `url` — are also supported; use the `lossless-9m/` weights for best all-55 F1.)*

---

## Limitations & Attribution

- **Language:** English (US and international formats matching `nvidia/Nemotron-PII`).
- **Synthetic Training Data:** Upstream `ettin-17m` was trained on synthetic Nemotron-PII documents; validate on domain-specific real text before relying on it for regulatory compliance (HIPAA/GDPR/PCI-DSS).
- **Upstream Credits:**
  - Base model: [`kalyan-ks/ettin-17m-nemotron-pii`](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (MIT License)
  - Dataset: [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY-4.0)
  - Weight-Space Programming inspiration: [Takehi, Teoh, Zhang, & Khattab (MIT CSAIL, 2026)](https://rikiyat.github.io/blog/weight-space-programming/)
