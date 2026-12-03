# pii-wsp: Sub-10M Pure Weight-Space Programmed PII Redactor (Rust / Candle CPU)

A standalone, zero-Python Rust CPU executable (`pii-redact`, ~7.3 MB) built on Hugging Face's [Candle](https://github.com/huggingface/candle) (`0.11.1`) that detects and removes/replaces **35 Core High-Risk PII/PHI/PCI entity types** at **>96% exact-span F1 (~99% char-level redaction F1)** using **6.93M parameters (`6.69 MB` quantized)** — compressed from `kalyan-ks/ettin-17m-nemotron-pii` (`16.89M`, `33 MB`) purely via **zero-gradient Weight-Space Programming** (inspired by [Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)).

- **Hugging Face Model Hub:** [`nmilian/pii-wsp-ettin-7m`](https://huggingface.co/nmilian/pii-wsp-ettin-7m) (`6.93M Q8` flagship + `lossless-9m/` + `ultra-5mb/`)
- **Full Experiment Report:** [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) (methodology, mechanistic audits, Pareto curves, quantization study, and honest negative results)

---

## Sealed Test Results (`nvidia/Nemotron-PII`, 20,000 Untouched Docs)

Evaluated strictly on `test[10000:20000]` (10k US) + `test[60000:70000]` (10k international) across the 35 Core High-Risk PII categories. **Zero gradient steps, zero fine-tuning, zero dataset leakage.**

| Model Package | Total Params | Weights on Disk | Size vs Orig | Exact-Span Micro F1 | Precision | Recall | Macro F1 | Char Redact F1 | Rust CPU p50 (1k docs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16,890,731 | 33.0 MB (+3.5 MB tok) | 1.0× | 96.50% | 96.16% | 96.84% | 95.51% | 99.10% | — |
| WSP Lossless BF16 | 9,056,107 | 17.3 MB (+639 KB tok) | 1.9× | 96.50% | 96.16% | 96.84% | 95.51% | 99.10% | 37.5 ms |
| **WSP Lossless Q8 (`dist/model-lossless-9m`)** | **9,056,107** | **8.72 MB (+639 KB tok)** | **3.8×** | **96.44%** | **96.09%** | **96.79%** | **95.45%** | **99.09%** | **37.1 ms (22.2 docs/s)** |
| **WSP Flagship Q8 (`dist/model`)** *(default)* | **6,930,923** | **6.69 MB (+639 KB tok)** | **4.9×** | **96.13%** | **95.96%** | **96.31%** | **95.28%** | **98.97%** | **36.7 ms (22.3 docs/s)** |
| **WSP Ultra Q4/Q8 (`dist/model-ultra-5mb`)** | **6,930,923** | **5.44 MB (+639 KB tok)** | **6.1×** | **94.96%** | **94.71%** | **95.21%** | **93.57%** | **98.74%** | **36.6 ms (22.5 docs/s)** |

- **Python-vs-Rust numerical parity:** `max_abs_logit_diff ≤ 5.44e-05` and **`100.00%` argmax agreement** across short (83-token) and sliding-window (407-token) sequences for every quantized and BF16 format.
- **CPU latency (AMD Ryzen 5 5600X, AVX2/FMA):** ~55 ms cold start (mmap + dequantize), ~10–24 ms on short (~200-char) strings, **36.7 ms median** (~22.3 docs/s) on full Nemotron-PII documents (~865 chars avg).

### All 55 Nemotron-PII Entities (`--all-entities`, 20,000 Sealed Docs, 170,703 Spans)

| Model Package | Params | Weights | All-55 Micro F1 | Delta vs `ettin-17m` | Macro (All 55) | Macro (Core 35) | Macro (Non-Core 20) | Char Redact F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16.89M | 33.0 MB | 92.63% | — | 92.60% | 95.54% | 87.44% | 97.01% |
| **WSP Lossless Q8 (`dist/model-lossless-9m`)** | **9.06M** | **8.72 MB** | **92.50%** | **-0.13%** | **92.45%** | 95.45% | **87.21%** | **97.03%** |
| **WSP Flagship Q8 (`dist/model`)** | **6.93M** | **6.69 MB** | **92.00%** | **-0.64%** | **92.00%** | 95.28% | 86.27% | **96.82%** |
| **WSP Ultra Q4/Q8 (`dist/model-ultra-5mb`)** | **6.93M** | **5.44 MB** | **90.60%** | **-2.03%** | **90.12%** | 93.57% | 84.08% | **96.46%** |

*(Tip: use `dist/model-lossless-9m` when running `--all-entities`, since `dist/model`'s Top-10,240 exact embedding slots were prioritized for the 35 Core High-Risk PII types.)*

---

## What WSP Changed (and Didn't Change)

### What WSP Added (Zero Gradients)
1. **Structural Weight & Tokenization Audit (`16.89M → 9.06M`, `0.00%` loss):**
   - `ettin-17m` has **76.3%** of its parameters in `tok_embeddings [50368, 256]` (`12.89M`) and only **`4.00M`** across all 7 ModernBERT layers + NER head.
   - Diagnosing raw-string BPE failures revealed `ettin-17m` expects word/punctuation pre-tokenization (`\w+|[^\w\s]`) and `local_rope_theta = 160000`, leaving **30,604 of 50,368** vocab entries (all `Ġ` space-prefixed tokens, whitespace tokens, multi-punct tokens, padding slots) mathematically unreachable.
   - DAG-safe BPE merge + embedding pruning removes 46.4% of weights and 82% of `tokenizer.json` with **`0.00e+00`** logit difference.
2. **Zero-Remap Hybrid Exact-Top-K + Weighted Tail SVD (`9.06M → 6.93M`):**
   - Global weighted SVD collapses at low rank (`67.7% F1` at `6.56M`).
   - Reordering `tokenizer.json` IDs by `train`-split token & 5× Core-PII context frequency so slots `0..10239` keep exact 256-dim embeddings (>99.5% of runtime occurrences) and slots `10240..19763` factorize as rank-32 weighted SVD retains **96.21% F1** (`BF16`) with zero remap overhead.
3. **Weight-Space Quantization (`13.2 MB → 6.69 MB` Q8 / `5.44 MB` Q4+Q8):**
   - Per-row symmetric INT8 (`U8` +128 offset + `F16` scale) cuts disk size **2×** with `-0.08%` F1 (`96.21% → 96.13%`).
   - Mixed 4-bit group-32 embeddings + 8-bit transformer backbone shrinks weights to **`5.44 MB`** (**6.1× smaller** than 33 MB) at `94.96%` F1 (`98.74%` char redaction F1).
   - All quantization formats live inside standard single-file `model.safetensors` and load natively in Rust `candle`.
4. **Negative-Competitor Head Preservation:**
   - Kept all 107 BIO classifier rows (only 27k params) so non-core classes (`date`, `company_name`, `city`, `url`) compete cleanly against Core PII rather than leaking as false positives.

### What WSP Did *Not* Add (Honest Negative Results)
- **No new NER accuracy beyond `ettin-17m`:** Core semantic PII capability comes from `ettin-17m`'s pretrained + fine-tuned `4.00M` 7-layer ModernBERT backbone.
- **No backbone pruning:** Auditing all `2,688` GeGLU MLP neurons found **`0` dead neurons**, and 4-bit backbone quantization collapsed to `43.7%` F1.
- **Surgical classifier-direction edits were rejected:** Contrastive nudges `W[c] += α * norm(mean(h_FN_c) - mean(h_FP_c))` slightly hurt unseen F1 (`96.78% → 96.55%`) because no isolated broken circuit existed and many flagged `train` "FPs" were valid unlabeled synthetic PII spans. Only generalization-verified changes were shipped.

---

## Build & Run

Requires Rust (`rustc >= 1.94`, tested on `1.100.1`). All three quantized models are included in `dist/` so it works immediately after cloning.

```bash
# 1. Build native AVX2/FMA release binary
cd pii-redact
RUSTFLAGS="-C target-cpu=native" cargo build --release
cp target/release/pii-redact ../dist/pii-redact
cd ..

# 2. Default tag redaction (auto-loads ./dist/model = 6.93M Q8, 6.69 MB)
./dist/pii-redact \
  "Customer Alex Murphy (SSN: 987-65-4321, DOB: 1987-05-22) emailed alex.murphy@corp.org from 192.168.1.42."
# -> Customer [FIRST_NAME] [LAST_NAME] (SSN: [SSN], DOB: [DATE_OF_BIRTH]) emailed [EMAIL] from [IPV4].

# 3. Reversible consistent placeholders + JSON map on stderr
./dist/pii-redact --mode indexed --emit-map \
  "Alex Murphy emailed alex.murphy@corp.org. Follow up with Alex Murphy."

# 4. Length-preserving mask, removal, stdin pipe, or entity subset
echo "Call +1-415-892-3310 or SSN 987-65-4321" | ./dist/pii-redact --mode mask-len
echo "Call +1-415-892-3310 or SSN 987-65-4321" | ./dist/pii-redact --mode remove --entities ssn

# 5. Structured JSON output (byte & char offsets, scores, redacted_text, placeholder_map)
./dist/pii-redact --mode json "Contact Alex Murphy at alex.murphy@corp.org"

# 6. Switch model packages (lossless 9.06M Q8 or ultra-compact 5.44 MB Q4/Q8)
./dist/pii-redact --model-dir ./dist/model-lossless-9m "..."
./dist/pii-redact --model-dir ./dist/model-ultra-5mb "..."

# 7. Detect all 55 Nemotron-PII entity types instead of the 35 core high-risk subset
./dist/pii-redact --all-entities "..."

# 8. CPU benchmark (defaults to physical cores capped at 4 via --threads to avoid HT contention)
./dist/pii-redact --benchmark 30 "Customer Alex Murphy (SSN: 987-65-4321) emailed alex.murphy@corp.org."
```

---

## Core 35 High-Risk PII Entity Types

| Group | Labels |
|---|---|
| **Names (2)** | `first_name`, `last_name` |
| **Emails (1)** | `email` |
| **Phones (2)** | `phone_number`, `fax_number` |
| **Addresses & DOB (4)** | `street_address`, `postcode`, `coordinate`, `date_of_birth` |
| **IDs / SSNs / PHI / Device (13)** | `ssn`, `national_id`, `tax_id`, `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `employee_id`, `customer_id`, `license_plate`, `vehicle_identifier`, `device_identifier`, `biometric_identifier`, `unique_id` |
| **Financial (5)** | `credit_debit_card`, `cvv`, `account_number`, `bank_routing_number`, `swift_bic` |
| **Credentials & IPs (8)** | `password`, `pin`, `api_key`, `http_cookie`, `user_name`, `ipv4`, `ipv6`, `mac_address` |

---

## Repository Layout

```text
.
├── README.md
├── docs/
│   ├── EXPERIMENT_REPORT.md        # Full WSP study, Pareto tables, audits, and negative results
│   └── HF_MODEL_CARD.md            # Hugging Face Hub model card for nmilian/pii-wsp-ettin-7m
├── dist/
│   ├── model/                      # Flagship 6.93M Q8 (6.69 MB weights + 639 KB tokenizer)
│   ├── model-lossless-9m/          # Lossless 9.06M Q8 (8.72 MB weights + 639 KB tokenizer)
│   └── model-ultra-5mb/            # Ultra-compact 6.93M Q4-emb/Q8-body (5.44 MB + 639 KB tokenizer)
├── pii-redact/                     # Standalone Rust Candle 0.11.1 CPU executable crate
│   ├── Cargo.toml
│   ├── Cargo.lock
│   └── src/
│       ├── main.rs                 # CLI, threading, stdin/file/batch-jsonl/benchmark
│       ├── model.rs                # ModernBERT + Hybrid Exact/SVD + native Q8/Q4 WeightStore
│       ├── decode.rs               # Word-punct pretokenization, logit pooling, BIO & chunking
│       └── redact.rs               # Tag, indexed reversible, mask, mask-len, remove engine
├── wsp/                            # Pure zero-gradient Weight-Space Programming Python pipeline
│   ├── schema.py                   # 35 Core High-Risk vs 20 Non-Core entity split
│   ├── modernbert.py               # Standalone PyTorch ModernBERT (bit-exact to HF & Rust)
│   ├── eval_pii.py                 # Strict span-level + char-level NER evaluation harness
│   ├── compress_analyze.py         # Reachable-vocab DAG pruning + global vs hybrid SVD Pareto sweep
│   ├── audit_weights.py            # Classifier geometry, GeGLU neuron activity & confusion audit
│   ├── wsp_optimize.py             # Layer-0 metric SVD + surgical classifier edit experiments
│   ├── export_wsp_models.py        # Zero-remap tokenizer reordering & BF16 export
│   ├── quantize_wsp.py             # Per-row U8-offset Q8 & group-32 packed Q4 quantization
│   ├── final_eval_and_bench.py     # Sealed 20k test evaluation & Rust 1k CPU benchmark
│   ├── verify_quantized_final.py   # End-to-end quantized parity & sealed 20k test verification
│   └── eval_all55_20k.py           # Full 55-entity head-to-head comparison on 20k sealed docs
└── artifacts/                      # Saved JSON benchmark outputs (Pareto, quantization, sealed 20k)
```

---

## Reproducing the Weight-Space Pipeline

```bash
hf download nvidia/Nemotron-PII --type dataset --local-dir data/nemotron-pii
hf download kalyan-ks/ettin-17m-nemotron-pii --local-dir models/ettin-17m

PYTHONPATH=. python3 wsp/compress_analyze.py
PYTHONPATH=. python3 wsp/audit_weights.py
PYTHONPATH=. python3 wsp/export_wsp_models.py
PYTHONPATH=. python3 wsp/quantize_wsp.py
PYTHONPATH=. python3 wsp/verify_quantized_final.py
```

## Acknowledgments & Licenses

- Dataset: [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY-4.0)
- Base weights: [kalyan-ks/ettin-17m-nemotron-pii](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (MIT)
- Inspiration: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang, Khattab — MIT CSAIL, 2026)
- Rust ML runtime: [huggingface/candle](https://github.com/huggingface/candle)
