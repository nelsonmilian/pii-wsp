<div align="center">
  <h1>tiny-pii-redactor</h1>
  <p>A 6.93M-parameter, CPU-ready English PII detector and redactor in Rust (Candle).</p>
</div>

<p align="center">
  <a href="https://huggingface.co/nmilian/tiny-pii-redactor-7m" target="_blank">Hugging Face</a> |
  <a href="docs/EXPERIMENT_REPORT.md">Experiment Report</a> |
  <a href="docs/HF_MODEL_CARD.md">Model Card</a> |
  <a href="https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii" target="_blank">Base Model</a> |
  <a href="https://huggingface.co/datasets/nvidia/Nemotron-PII" target="_blank">Dataset</a>
  <br>
  <b>License</b>: <a href="LICENSE">MIT</a> |
  <b>Author</b>: <a href="https://github.com/nelsonmilian" target="_blank">Nelson Milian</a> (with Gemini Neon &amp; Fable 5.2)
</p>

## Description

`tiny-pii-redactor` packages a lightweight English token-classification model and a standalone Rust CPU executable (`pii-redact`, ~7.3 MB) powered by [Candle](https://github.com/huggingface/candle) (`0.11.1`), with no Python runtime required. The model is compressed from [kalyan-ks/ettin-17m-nemotron-pii](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (16.89M parameters, 33.0 MB) down to 6.93M parameters (6.69 MB on disk) without fine-tuning or gradient steps.

Three quantized variants are checked into `dist/` so the CLI works right after cloning, and are mirrored on Hugging Face at [nmilian/tiny-pii-redactor-7m](https://huggingface.co/nmilian/tiny-pii-redactor-7m). Because the weights use a custom quantized `.safetensors` layout and hybrid embedding table, they do not load directly with `transformers.AutoModelForTokenClassification`.

### Inputs and Outputs

- **Input:** Plain UTF-8 English text, via CLI argument, stdin, `--file`, or `--batch-jsonl`. Inputs longer than `--max-length` tokens (default 1,024) are split into overlapping, word-aligned chunks so documents of any length are scanned end to end.
- **Output:** Typed PII spans (label, byte and character offsets, confidence score) or redacted text. Modes include typed tags (`[EMAIL]`), reversible indexed placeholders (`<EMAIL_1>`), fixed or length-preserving masks, removal, and JSON.

```text
Input:  Customer Alex Murphy (SSN: 987-65-4321, DOB: 1987-05-22) emailed alex.murphy@corp.org from 192.168.1.42.
Output: Customer [FIRST_NAME] [LAST_NAME] (SSN: [SSN], DOB: [DATE_OF_BIRTH]) emailed [EMAIL] from [IPV4].
```

## Model Overview

In the upstream `ettin-17m-nemotron-pii` model, 76.3% of all parameters (12.89M of 16.89M) sit in the token embedding table, while the 7-layer ModernBERT backbone and classifier head take only 4.00M. `tiny-pii-redactor` keeps the transformer backbone and all 107 BIO classifier rows intact, compressing only the embedding table and quantizing weights for storage (see [How It Works](#how-it-works)).

| Property | Value |
| --- | :---: |
| Base Architecture | ModernBERT (encoder-only) |
| Base Model | `kalyan-ks/ettin-17m-nemotron-pii` |
| Parameters (default) | 6.93M (4.00M backbone + 2.93M embeddings) |
| Weights Size (default) | 6.69 MB (`+ 639 KB` tokenizer) |
| Layers | 7 (global attention every 3rd layer) |
| Attention Heads | 4 |
| Hidden Size | 256 |
| Intermediate Size | 384 (GeGLU) |
| Sliding Window | 128 tokens |
| Default Chunk Window | 1,024 tokens |
| Vocabulary Size | 19,764 (pruned from 50,368) |
| Labels | 107 BIO tags (55 entity types, 35 core default) |
| Runtime Memory (RSS) | ~53 MB (6.93M) / ~61 MB (`lossless-9m`) |
| Median CPU Latency | ~37 ms / doc (Ryzen 5 5600X, 4 threads) |

### Included Variants

Each directory includes its own `config.json`, `model.safetensors`, and compacted `tokenizer.json` (`~639 KB`).

| Local Path | Quantization | Parameters | Weights | Best For |
| --- | :---: | :---: | :---: | --- |
| `dist/model` (default) | INT8 (per-row) | 6.93M | 6.69 MB | Default 35-entity redaction (4.9× smaller) |
| `dist/model-lossless-9m` | INT8 (per-row) | 9.06M | 8.72 MB | Highest accuracy and `--all-entities` (3.8× smaller) |
| `dist/model-ultra-5mb` | INT4 emb / INT8 body | 6.93M | 5.44 MB | Smallest download footprint (6.1× smaller) |
| `ettin-17m` (ref) | BF16 | 16.89M | 33.0 MB | Uncompressed upstream baseline (`+ 3.5 MB` tokenizer) |

Quantization reduces disk size only. The loader expands tensors to `f32` at startup, so runtime memory and CPU latency are effectively identical across variants (~55–70 ms cold start, ~10–25 ms on ~200-char strings, ~37 ms median / ~22 docs/s on 1,000 Nemotron-PII documents averaging ~865 chars; the decoding rule adds ~0.8 ms per document).

## Benchmark Results

All numbers below come from 20,000 held-out synthetic English documents in [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (`test[10000:20000]` US formats + `test[60000:70000]` international formats). Token statistics and audits came from `train`, compression and decoding settings were chosen on a separate 5,000-document dev slice (`test[0:2500]` + `test[50000:52500]`), and this 20,000-document split was used only for final reporting.

Each table reports two decoders: plain per-word argmax (`Per-Word F1`) and the two-parameter decoding rule stored in `config.json` (`Rule F1`), which keeps contiguous whitespace-free identifiers such as `987-65-4321` under one label. Because the rule also lifts the uncompressed base model, compare rows within the same column. Precision, recall, macro F1, and character F1 use the decoding rule.

### Core 35 PII Entities (93,834 spans)

| Model | Per-Word F1 | Rule F1 | Precision | Recall | Macro F1 | Char F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dist/model` (6.93M Q8) | 96.13% | 96.76% | 96.92% | 96.60% | 96.41% | 98.99% |
| `dist/model-lossless-9m` (9.06M Q8) | 96.44% | 97.03% | 97.00% | 97.06% | 96.50% | 99.11% |
| `dist/model-ultra-5mb` (6.93M Q4/Q8) | 94.96% | 95.98% | 96.17% | 95.79% | 95.55% | 98.83% |
| `ettin-17m-nemotron-pii` (BF16 ref) | 96.50% | 97.08% | 97.04% | 97.11% | 96.55% | 99.11% |

The intermediate unquantized 9.06M BF16 model (`17.3 MB`, not shipped) matches the reference exactly across every metric. On AMD Ryzen 5 5600X (1,000 sealed docs), Rust CPU median latency is `37.1 ms` (`21.9 docs/s`) for `dist/model`, `37.1 ms` (`22.0 docs/s`) for `dist/model-lossless-9m`, and `36.8 ms` (`22.0 docs/s`) for `dist/model-ultra-5mb`.

### All 55 Nemotron-PII Entities (170,703 spans)

| Model | Per-Word F1 | Rule F1 | Precision | Recall | Macro F1 | Char F1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dist/model` (6.93M Q8) | 92.00% | 92.56% | 93.71% | 91.43% | 92.91% | 96.84% |
| `dist/model-lossless-9m` (9.06M Q8) | 92.50% | 93.03% | 93.93% | 92.16% | 93.31% | 97.05% |
| `dist/model-ultra-5mb` (6.93M Q4/Q8) | 90.60% | 91.56% | 93.11% | 90.07% | 91.69% | 96.55% |
| `ettin-17m-nemotron-pii` (BF16 ref) | 92.63% | 93.15% | 94.26% | 92.07% | 93.42% | 97.03% |

**Python-vs-Rust parity:** Both runtimes return identical spans on 1,000 of 1,000 dev documents for all three variants and match on every code point assigned in Unicode 13 (`pipeline/verify_rust_parity.py`). Logits match to `max_abs_logit_diff <= 6.77e-05` with 100% argmax agreement (`pipeline/verify_quantized_final.py`).

### Long Inputs

The tables above come from the Python evaluation harness (`pipeline/eval_pii.py`), which truncates at 1,024 tokens (64 of the 20,000 sealed documents are longer; spans past the cutoff count as misses for every row). The Rust binary chunks long inputs into word-aligned windows with 16 words of overlap on each side so every word is labeled by exactly one chunk (`pipeline/eval_long_docs.py`, default `dist/model`):

| Input Set | Mode | Exact-Span F1 | Recall | Char Recall | TP / FP / FN |
| --- | --- | :---: | :---: | :---: | :---: |
| Natural: 64 docs > 1,024 tokens (416 spans) | Chunked (default) | 89.92% | 83.65% | 93.28% | 348 / 10 / 68 |
| Natural: 64 docs > 1,024 tokens (416 spans) | Single 8,192-token window | 89.41% | 83.17% | 92.61% | 346 / 12 / 70 |
| Natural: 64 docs > 1,024 tokens (416 spans) | Truncated at 1,024 tokens | 76.95% | 64.18% | 68.66% | 267 / 11 / 149 |
| Stitched: 1,000 docs (4,535 spans) | One doc at a time | 96.98% | 97.16% | 99.24% | 4,406 / 145 / 129 |
| Stitched: 1,000 docs (4,535 spans) | One doc at a time (256-tok window) | 97.12% | 97.24% | 99.22% | 4,410 / 137 / 125 |
| Stitched: 1,000 docs (4,535 spans) | 10 joined, chunked (default) | 96.72% | 96.60% | 99.04% | 4,381 / 143 / 154 |
| Stitched: 1,000 docs (4,535 spans) | 10 joined, single 8,192 window | 96.18% | 95.70% | 98.51% | 4,340 / 150 / 195 |

Chunk boundaries add no measurable error (`97.12%` at 256 tokens vs. `96.98%` full window). Joining 10 unrelated documents lowers F1 by 0.26 when chunked and 0.80 in one window, so send separate documents separately. On the 64 natural long documents, one 2,392-token document accounts for 53 of the 68 misses (52 occurrences of `octocat` labeled `first_name`), missed in single-window mode as well; without it, recall is 95.8%.

All results above are in-distribution on synthetic data. See [Usage and Limitations](#usage-and-limitations) before using this model in production.

## Getting Started

Requires Rust `>= 1.94` (tested on `1.100.1`). All three quantized packages are already included in `dist/`.

### 1. Build and Run

```bash
cd pii-redact
RUSTFLAGS="-C target-cpu=native" cargo build --release
cp target/release/pii-redact ../dist/pii-redact
cd ..

# Default tag redaction (loads ./dist/model)
./dist/pii-redact \
  "Customer Alex Murphy (SSN: 987-65-4321, DOB: 1987-05-22) emailed alex.murphy@corp.org from 192.168.1.42."
```

Output:

```text
Customer [FIRST_NAME] [LAST_NAME] (SSN: [SSN], DOB: [DATE_OF_BIRTH]) emailed [EMAIL] from [IPV4].
```

### 2. Common Modes and Options

```bash
# Reversible placeholders (writes the JSON map to stderr)
./dist/pii-redact --mode indexed --emit-map \
  "Alex Murphy emailed alex.murphy@corp.org. Follow up with Alex Murphy."

# Structured JSON output (spans, byte/char offsets, confidence scores)
./dist/pii-redact --mode json \
  "Contact Alex Murphy at alex.murphy@corp.org"

# Stdin piping, length-preserving masks, or filtering to specific labels
echo "Call +1-415-892-3310 or SSN 987-65-4321" | ./dist/pii-redact --mode mask-len
echo "Call +1-415-892-3310 or SSN 987-65-4321" | ./dist/pii-redact --mode remove --entities ssn

# Switch variants or enable all 55 entity types
./dist/pii-redact --model-dir ./dist/model-lossless-9m --all-entities "Your text here."
./dist/pii-redact --model-dir ./dist/model-ultra-5mb "Your text here."

# CPU latency benchmark (defaults to 4 threads via --threads to avoid HT contention)
./dist/pii-redact --benchmark 30 \
  "Customer Alex Murphy (SSN: 987-65-4321) emailed alex.murphy@corp.org."

# Run integration tests (needs dist/model)
cd pii-redact && RUSTFLAGS="-C target-cpu=native" cargo test --release
```

You can set `PII_REDACT_MODEL_DIR` instead of passing `--model-dir`.

## Supported Entity Types

The CLI detects 35 core high-risk PII types by default:

| Category | Labels |
| --- | --- |
| Names (2) | `first_name`, `last_name` |
| Emails (1) | `email` |
| Phones (2) | `phone_number`, `fax_number` |
| Addresses & DOB (4) | `street_address`, `postcode`, `coordinate`, `date_of_birth` |
| IDs & Records (13) | `ssn`, `national_id`, `tax_id`, `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `employee_id`, `customer_id`, `license_plate`, `vehicle_identifier`, `device_identifier`, `biometric_identifier`, `unique_id` |
| Financial (5) | `credit_debit_card`, `cvv`, `account_number`, `bank_routing_number`, `swift_bic` |
| Credentials & IPs (8) | `password`, `pin`, `api_key`, `http_cookie`, `user_name`, `ipv4`, `ipv6`, `mac_address` |

**Additional 20 entities (`--all-entities`):** `age`, `blood_type`, `city`, `company_name`, `country`, `county`, `date`, `date_time`, `education_level`, `employment_status`, `gender`, `language`, `occupation`, `political_view`, `race_ethnicity`, `religious_belief`, `sexuality`, `state`, `time`, `url`.

The default 35 labels do not redact those 20 categories. Several of them qualify as identifiers under HIPAA Safe Harbor (dates, city, county, URLs) or special-category data under GDPR (ethnicity, religion, political views, sexuality). Pass `--all-entities` when broader coverage is needed, and prefer `dist/model-lossless-9m` in that mode.

## How It Works

Every compression step operates directly on the upstream weights without gradient descent:

1. **Vocabulary pruning (16.89M to 9.06M):** Pre-splitting text into words and single punctuation characters makes 30,604 of 50,368 tokens unreachable. Removing those rows and compacting the BPE merge table (50,009 to 19,405 merges) cuts `tokenizer.json` from 3.5 MB to 639 KB with `0.00e+00` max logit difference.
2. **Hybrid embedding factorization (9.06M to 6.93M):** Global SVD degraded sharply on the embedding table (67.67% F1 at 6.56M). Instead, token IDs are ordered by `train` frequency with a 5× weight on core PII contexts. IDs `0..10239` keep exact 256-dim embeddings (covering 99.65% of train-probe occurrences and 99.3% on held-out test documents, plus all raw bytes and special tokens), while IDs `10240..19763` use rank-32 weighted SVD (`emb_u @ emb_v`) with no runtime remap table.
3. **Post-training quantization:** Per-row symmetric INT8 shrinks the default weights from 13.22 MB to 6.69 MB (`-0.08%` per-word F1 on sealed test). Group-32 INT4 embeddings with an INT8 backbone shrink `dist/model-ultra-5mb` to 5.44 MB. All 107 BIO classifier rows (27k parameters) are kept so non-core labels continue competing cleanly against core PII.
4. **Glued-token decoding rule:** Plain per-word argmax can split whitespace-free identifiers (for example tagging `987-65-` as `ssn` and leaving `4321` unredacted). A Viterbi decoder scores each contiguous run of non-whitespace words jointly, adding `+1.5` to keep the same entity type and subtracting `4.0` to switch types across zero-character boundaries (chosen from a 35-point grid on 5,000 `train` docs and verified on dev in `pipeline/decoder_rule.py`). Both numbers live in `config.json` (`decoder`); model weights are unchanged.

**What did not work:** All semantic NER capability comes from the upstream `ettin-17m` backbone. Zero of the 2,688 GeGLU MLP neurons were dead, 4-bit quantization of the transformer backbone collapsed to 43.7% F1, and direct edits to the classifier directions (`96.78%` to `96.55%` on dev) or `O`-class bias (`96.46%` to `96.41%` on dev) reduced accuracy. A transition table fitted to `train` label counts was also skipped (+0.1 F1 on dev, but suppressed weak detections on out-of-distribution card numbers). See [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) for the full Pareto curves, audits, and negative results.

## Reproducing the Pipeline

```bash
hf download nvidia/Nemotron-PII --type dataset --local-dir data/nemotron-pii
hf download kalyan-ks/ettin-17m-nemotron-pii --local-dir models/ettin-17m

./scripts/reproduce.sh        # set PYTHON=/path/to/python3 to pick an interpreter
```

`scripts/reproduce.sh` builds the Rust binary and runs every step in order: dev baseline, vocabulary pruning and embedding sweep, weight audit, BF16 export (`dist/model-bf16`, `dist/model-lossless-9m-bf16`), quantization sweep and shipped packages, decoding-rule check, Python-vs-Rust parity checks, sealed 20k evaluations, long-input benchmark, and Rust tests.

Requires a CUDA GPU for the Python steps (`torch`, `tokenizers`, `pyarrow`, `safetensors`). A full run takes about 75 minutes on one RTX 3090 and a Ryzen 5 5600X and reproduces the three `model.safetensors` files byte for byte. Exploratory numbers without scripts in this repo are marked in [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md).

## Repository Layout

```text
.
├── README.md
├── docs/
│   ├── EXPERIMENT_REPORT.md        # Full study: Pareto tables, audits, decoding rule, negative results
│   └── HF_MODEL_CARD.md            # Hugging Face Hub model card for nmilian/tiny-pii-redactor-7m
├── dist/
│   ├── model/                      # Default 6.93M Q8 (6.69 MB weights + 639 KB tokenizer)
│   ├── model-lossless-9m/          # Lossless 9.06M Q8 (8.72 MB weights + 639 KB tokenizer)
│   └── model-ultra-5mb/            # Ultra-compact 6.93M Q4/Q8 (5.44 MB weights + 639 KB tokenizer)
├── pii-redact/                     # Standalone Rust Candle 0.11.1 CPU executable crate
│   ├── src/
│   │   ├── main.rs                 # CLI, threading, stdin/file/batch-jsonl/benchmark
│   │   ├── model.rs                # ModernBERT + hybrid exact/SVD + native Q8/Q4 loader
│   │   ├── decode.rs               # Pretokenization, chunking, logit pooling, decoding rule, BIO spans
│   │   └── redact.rs               # Tag, indexed reversible, mask, mask-len, remove engine
│   └── tests/
│       ├── long_document.rs        # Regression: PII past window boundary and oversized words
│       └── decoding_rule.rs        # Decoding rule on and off, end to end
├── scripts/
│   ├── reproduce.sh                # Rebuilds every package and published benchmark in order
│   └── publish_hf.sh               # Uploads the three packages and docs to Hugging Face Hub
├── pipeline/                       # Training-free compression and evaluation scripts (Python)
│   ├── schema.py                   # 35 core vs. 20 non-core entity split
│   ├── modernbert.py               # Standalone PyTorch ModernBERT (bit-exact to HF and Rust)
│   ├── eval_pii.py                 # Pretokenizer, decoder, strict span and char eval harness
│   ├── compress_analyze.py         # Reachable-vocab DAG pruning and SVD Pareto sweep
│   ├── audit_weights.py            # Classifier geometry, GeGLU neuron activity, confusion audit
│   ├── weight_edit_experiments.py  # Layer-0 metric SVD and classifier edit negative results
│   ├── export_models.py            # Zero-remap tokenizer reordering and BF16 export
│   ├── quantize.py                 # Q8/Q4 quantization sweep and package export
│   ├── decoder_rule.py             # Decoding rule grid selection and validation
│   ├── verify_rust_parity.py       # Unicode pretokenizer and dev span parity check
│   ├── verify_quantized_final.py   # Logit parity, sealed 20k eval, Rust 1k CPU benchmark
│   ├── final_eval_and_bench.py     # Sealed 20k eval for reference and BF16 packages
│   ├── eval_all55_20k.py           # Full 55-entity comparison on 20k sealed docs
│   └── eval_long_docs.py           # Long-input benchmark (chunked vs. single window vs. truncated)
└── artifacts/                      # Saved JSON benchmark outputs
```

## Usage and Limitations

### Best Practices

- **Keep variant files paired:** Always load a variant's `model.safetensors` alongside its own `config.json` and `tokenizer.json`. Token IDs in `dist/model` and `dist/model-ultra-5mb` are reordered relative to `dist/model-lossless-9m`.
- **Send separate documents separately:** Joining unrelated documents into a single input drops F1 by roughly 0.3 points.
- **Use `dist/model-lossless-9m` with `--all-entities`:** The default 6.93M package allocates its exact embedding slots toward the 35 core entity types.
- **Toggle the decoding rule via config:** Remove the `decoder` key from `config.json` to fall back to plain per-word argmax.
- **Rebuild if upgrading from the initial release (`7026bc4`):** Earlier tokenizer files kept upstream's 1,024-token truncation and the chunk planner skipped 16 words after an oversized token; both are fixed in current files.

### Limitations

- **Synthetic, in-distribution benchmark:** All reported scores are measured on the synthetic `nvidia/Nemotron-PII` test split, from the same distribution used to train `ettin-17m`. Even on this split, the default variant misses an exact match on 3.4% of gold spans (3,187 of 93,834). Validate on real domain text before relying on this model for HIPAA, GDPR, or PCI-DSS compliance.
- **English only:** Both the US and international halves of the evaluation set contain English text. In informal spot checks on Spanish and Hindi inputs, names and partial phone numbers were missed and ordinary words were mislabeled.
- **Informal text and novel secrets:** In ad-hoc spot checks, casual messages (such as unformatted wire-transfer notes) and shell commands containing `ghp_...` or `sk-proj-...` tokens had missed or partially redacted spans. The uncompressed 17M base model exhibits similar errors, reflecting upstream training coverage rather than compression alone.
- **Decoding rule trade-off:** Enforcing consistency across glued tokens fixes most partial spans, but can occasionally suppress a weak true detection (on the dev slice, `dist/model` newly covered 231 gold characters and newly missed 29).
- **Not a legal definition of personal data:** The default 35-entity set is a practical high-risk subset rather than a regulatory checklist.
- **Unicode versions:** Python and Rust agree on every code point assigned in Unicode 13; code points added in newer Unicode versions follow each language's own tables.

## Attribution

- **Development:** Most of the engineering, compression pipeline, evaluation, and documentation work was done by Gemini Neon and Fable 5.2.
- **Base model:** [kalyan-ks/ettin-17m-nemotron-pii](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (MIT License)
- **Dataset:** [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY-4.0)
- **Runtime:** [huggingface/candle](https://github.com/huggingface/candle)
- **Prior name:** Formerly `pii-wsp` (`pii-wsp-ettin-7m` on Hugging Face; old URLs redirect, `wsp/` became `pipeline/`, and `PII_WSP_MODEL_DIR` became `PII_REDACT_MODEL_DIR`), starting from an exploration of Weight-Space Programming ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)). Because manual weight edits did not improve accuracy, the released model relies strictly on training-free compression and the decoding rule above.
