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
model-index:
- name: tiny-pii-redactor-7m
  results:
  - task:
      type: token-classification
      name: PII Detection (35 Core Entities)
    dataset:
      name: nvidia/Nemotron-PII (Sealed 20k Test)
      type: nvidia/Nemotron-PII
      split: test
    metrics:
    - type: f1
      value: 96.76
      name: Exact-Span Micro F1 (Core-35)
    - type: precision
      value: 96.92
      name: Precision (Core-35)
    - type: recall
      value: 96.60
      name: Recall (Core-35)
  - task:
      type: token-classification
      name: PII Detection (All 55 Entities)
    dataset:
      name: nvidia/Nemotron-PII (Sealed 20k Test)
      type: nvidia/Nemotron-PII
      split: test
    metrics:
    - type: f1
      value: 92.56
      name: Exact-Span Micro F1 (All-55)
---

<div align="center">
  <h1>tiny-pii-redactor-7m</h1>
  <p>A 6.93M-parameter, CPU-ready English PII detection and redaction model based on ModernBERT.</p>
</div>

<p align="center">
  <a href="https://github.com/nelsonmilian/tiny-pii-redactor" target="_blank">GitHub</a> |
  <a href="https://huggingface.co/nmilian/tiny-pii-redactor-7m/blob/main/docs/EXPERIMENT_REPORT.md" target="_blank">Experiment Report</a> |
  <a href="https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii" target="_blank">Base Model</a> |
  <a href="https://huggingface.co/datasets/nvidia/Nemotron-PII" target="_blank">Dataset</a>
  <br>
  <b>License</b>: <a href="https://github.com/nelsonmilian/tiny-pii-redactor/blob/main/LICENSE" target="_blank">MIT</a> |
  <b>Author</b>: <a href="https://huggingface.co/nmilian" target="_blank">Nelson Milian</a> (with Gemini Neon &amp; Fable 5.2)
</p>

## Description

`tiny-pii-redactor-7m` is a lightweight English token-classification model for detecting and redacting personally identifiable information (PII) on CPU. It is compressed from [kalyan-ks/ettin-17m-nemotron-pii](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (16.89M parameters, 33.0 MB) to 6.93M parameters (6.69 MB on disk) without fine-tuning or gradient steps.

The model runs locally on CPU via a standalone Rust CLI built on [Candle](https://github.com/huggingface/candle), with no Python runtime required. Because it uses a custom quantized `.safetensors` format and hybrid embedding layout, it cannot be loaded directly with `transformers.AutoModelForTokenClassification`.

Three quantized variants are bundled in this repository (`./`, `lossless-9m/`, and `ultra-5mb/`), each paired with its own compacted tokenizer (`~639 KB`). See [Included Variants](#included-variants) for size and quantization details.

### Inputs and Outputs

- **Input:** Plain UTF-8 English text, pre-split into words and single punctuation characters. The Rust CLI chunks inputs longer than 1,024 tokens with overlapping context so documents of any length are scanned end to end.
- **Output:** Typed PII spans (label, byte and character offsets, confidence score) or redacted text. Supported CLI modes include typed tags (`[EMAIL]`), reversible indexed placeholders (`<EMAIL_1>`), fixed or length-preserving masks, removal, and JSON.

```text
Input:  Customer Alex Murphy (SSN: 987-65-4321, DOB: 1987-05-22) emailed alex.murphy@corp.org from 192.168.1.42.
Output: Customer [FIRST_NAME] [LAST_NAME] (SSN: [SSN], DOB: [DATE_OF_BIRTH]) emailed [EMAIL] from [IPV4].
```

## Model Overview

In the upstream `ettin-17m-nemotron-pii` model, 76.3% of all parameters (12.89M of 16.89M) sit in the token embedding table, while the 7-layer ModernBERT backbone and classifier head take only 4.00M. `tiny-pii-redactor-7m` keeps the transformer backbone and all 107 BIO classifier rows intact, compressing only the embedding table and quantizing weights for storage (see [How It Works](#how-it-works)).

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
| Runtime Memory (RSS) | ~53 MB (6.93M) / ~61 MB (`lossless-9m/`) |
| Median CPU Latency | ~37 ms / doc (Ryzen 5 5600X, 4 threads) |

### Included Variants

| Path | Quantization | Parameters | Weights | Best For |
| --- | :---: | :---: | :---: | --- |
| `./` (default) | INT8 (per-row) | 6.93M | 6.69 MB | Default 35-entity redaction (4.9× smaller) |
| `lossless-9m/` | INT8 (per-row) | 9.06M | 8.72 MB | Highest accuracy and `--all-entities` (3.8× smaller) |
| `ultra-5mb/` | INT4 emb / INT8 body | 6.93M | 5.44 MB | Smallest download footprint (6.1× smaller) |
| `ettin-17m` (ref) | BF16 | 16.89M | 33.0 MB | Uncompressed upstream baseline |

Quantization reduces download size only. The reference loader expands all tensors to `f32` at startup, so runtime memory and CPU latency (~37 ms median per document, ~60–70 ms cold start) are effectively the same across quantized variants.

## Benchmark Results

All numbers below come from 20,000 held-out synthetic English documents in [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (`test[10000:20000]` US formats + `test[60000:70000]` international formats). Token statistics and audits came from `train`, compression and decoding choices were validated on a separate 5,000-document dev slice, and this 20,000-document split was used only for final reporting.

Each table reports two decoders: plain per-word argmax (`Per-Word F1`) and the two-parameter decoding rule stored in `config.json` (`Rule F1`), which keeps contiguous whitespace-free identifiers such as `987-65-4321` under a single label. Because the rule also lifts the uncompressed base model, compare rows within the same column. Precision, recall, and character F1 use the decoding rule.

### Core 35 PII Entities (93,834 spans)

| Model | Per-Word F1 | Rule F1 | Precision | Recall | Char F1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| `tiny-pii-redactor-7m` (`./`) | 96.13% | 96.76% | 96.92% | 96.60% | 98.99% |
| `lossless-9m/` | 96.44% | 97.03% | 97.00% | 97.06% | 99.11% |
| `ultra-5mb/` | 94.96% | 95.98% | 96.17% | 95.79% | 98.83% |
| `ettin-17m-nemotron-pii` (ref) | 96.50% | 97.08% | 97.04% | 97.11% | 99.11% |

### All 55 Nemotron-PII Entities (170,703 spans)

| Model | Per-Word F1 | Rule F1 | Precision | Recall | Char F1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| `tiny-pii-redactor-7m` (`./`) | 92.00% | 92.56% | 93.71% | 91.43% | 96.84% |
| `lossless-9m/` | 92.50% | 93.03% | 93.93% | 92.16% | 97.05% |
| `ultra-5mb/` | 90.60% | 91.56% | 93.11% | 90.07% | 96.55% |
| `ettin-17m-nemotron-pii` (ref) | 92.63% | 93.15% | 94.26% | 92.07% | 97.03% |

These tables come from the Python evaluation harness, which truncates at 1,024 tokens (64 of the 20,000 test documents exceed that limit, and spans past the cutoff count as misses for every row). On those 64 long documents, the chunked Rust CLI using the default `./` weights reaches 89.92% exact-span F1 (93.28% character recall), compared with 76.95% F1 (68.66% character recall) when truncated. Across 1,000 dev documents per variant, the Python harness and Rust CLI produce identical spans.

All results above are in-distribution on synthetic data. See [Usage and Limitations](#usage-and-limitations) before using this model in production.

## Getting Started

Load the weights with the Rust CLI in [nelsonmilian/tiny-pii-redactor](https://github.com/nelsonmilian/tiny-pii-redactor) (requires Rust `>= 1.94`). All three quantized packages are already checked into `dist/` in that repository.

### 1. Build and Run with the Rust CLI

```bash
git clone https://github.com/nelsonmilian/tiny-pii-redactor.git
cd tiny-pii-redactor/pii-redact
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
```

You can also set `PII_REDACT_MODEL_DIR` instead of passing `--model-dir`.

### 3. Download Standalone Weights

If you already have the binary or are writing your own loader, download a single variant with the `hf` CLI:

```bash
# Default 6.93M INT8 (6.69 MB weights + 639 KB tokenizer)
hf download nmilian/tiny-pii-redactor-7m \
  --include "config.json" "model.safetensors" "tokenizer.json" \
  --local-dir ./pii-model

# Lossless 9.06M INT8 (8.72 MB, downloaded to ./pii-model-9m/lossless-9m/)
hf download nmilian/tiny-pii-redactor-7m \
  --include "lossless-9m/*" \
  --local-dir ./pii-model-9m

# Ultra-compact 6.93M INT4/INT8 (5.44 MB, downloaded to ./pii-model-5mb/ultra-5mb/)
hf download nmilian/tiny-pii-redactor-7m \
  --include "ultra-5mb/*" \
  --local-dir ./pii-model-5mb
```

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

The default 35 labels do not redact those 20 categories. Several of them count as identifiers under HIPAA Safe Harbor (dates, city, county, URLs) or special-category data under GDPR (ethnicity, religion, political views, sexuality). Pass `--all-entities` when broader coverage is required, and prefer `lossless-9m/` in that mode.

## How It Works

Every compression step operated directly on the upstream weights without gradient descent:

1. **Vocabulary pruning (16.89M to 9.06M):** Pre-splitting text into words and single punctuation characters makes 30,604 of 50,368 tokens unreachable. Removing those rows and compacting the BPE merge table (50,009 to 19,405 merges) cuts `tokenizer.json` from 3.5 MB to 639 KB with `0.00e+00` max logit difference.
2. **Hybrid embedding factorization (9.06M to 6.93M):** Global SVD degraded sharply on the embedding table (67.67% F1 at 6.56M). Instead, token IDs are ordered by `train` frequency with a 5× weight on core PII contexts. IDs `0..10239` keep exact 256-dim embeddings (covering 99.65% of train-probe occurrences and 99.3% on held-out test documents, plus all raw bytes and special tokens), while IDs `10240..19763` use rank-32 weighted SVD (`emb_u @ emb_v`) with no runtime remap table.
3. **Post-training quantization:** Per-row symmetric INT8 shrinks the default weights from 13.22 MB to 6.69 MB (`-0.08%` per-word F1 on sealed test). Group-32 INT4 embeddings with an INT8 backbone shrink `ultra-5mb/` to 5.44 MB. All 107 BIO classifier rows (27k parameters) are kept so non-core labels continue competing cleanly against core PII.
4. **Glued-token decoding rule:** Plain per-word argmax can split whitespace-free identifiers (for example tagging `987-65-` as `ssn` and leaving `4321` unredacted). The decoder labels each contiguous run of non-whitespace words by the highest-scoring path, adding `+1.5` to keep the same entity type and subtracting `4.0` to switch types across zero-character boundaries. Both parameters live in `config.json` (`decoder`); model weights are unchanged.

**What did not work:** All semantic NER capability comes from the upstream `ettin-17m` backbone. Zero of the 2,688 GeGLU MLP neurons were dead, 4-bit quantization of the transformer backbone collapsed to 43.7% F1, and direct edits to the classifier directions (`96.78%` to `96.55%` on dev) or `O`-class bias (`96.46%` to `96.41%` on dev) reduced accuracy. Full Pareto tables, neuron audits, and negative results are documented in [docs/EXPERIMENT_REPORT.md](https://huggingface.co/nmilian/tiny-pii-redactor-7m/blob/main/docs/EXPERIMENT_REPORT.md).

## Usage and Limitations

### Best Practices

- **Keep variant files paired:** Always load a variant's `model.safetensors` alongside its own `config.json` and `tokenizer.json`. Token IDs in `./` and `ultra-5mb/` are reordered relative to `lossless-9m/`.
- **Send separate documents separately:** Concatenating unrelated documents into one input reduces F1 by roughly 0.3 points.
- **Use `lossless-9m/` with `--all-entities`:** The default 6.93M package allocates its exact embedding slots toward the 35 core entity types.
- **Toggle the decoding rule via config:** Remove the `decoder` key from `config.json` to fall back to plain per-word argmax.
- **Handle length limits in custom loaders:** The bundled `tokenizer.json` leaves truncation disabled so text past 1,024 tokens is never silently skipped.

### Limitations

- **Synthetic, in-distribution benchmark:** All reported scores are measured on the synthetic `nvidia/Nemotron-PII` test split, from the same distribution used to train `ettin-17m`. Validate on representative real-world text before relying on the model for HIPAA, GDPR, or PCI-DSS compliance.
- **English only:** Both the US and international halves of the evaluation set contain English text. In informal spot checks on Spanish and Hindi inputs, names and partial phone numbers were missed and ordinary words were mislabeled.
- **Informal text and novel secrets:** In ad-hoc spot checks, casual messages (such as unformatted wire-transfer notes) and shell commands containing `ghp_...` or `sk-proj-...` keys had missed or partially redacted spans. The uncompressed 17M base model shows similar misses, indicating an upstream training-data limit rather than compression alone.
- **Decoding rule trade-off:** Enforcing consistency across glued tokens fixes most partial spans, but can occasionally suppress a weak true detection (on the dev slice, the default variant newly covered 231 gold characters and newly missed 29).
- **Not a legal definition of personal data:** The default 35-entity set is a practical high-risk subset rather than a regulatory checklist.
- **Unicode versions:** Python and Rust share the same pre-tokenization rule, though code points added after Unicode 13 follow each language's own Unicode tables.

## Custom Loader Reference

<details>
<summary>Tensor format, pre-tokenization, and decoding specification</summary>

- **Unquantized 1D tensors (`norm.weight`, `classifier.bias`):** `F32`.
- **Q8 2D weights (`<name>.q8`, `<name>.scale`):** `q8` is `U8` storing `round(w / scale) + 128` for `q in [-127..127]`; `scale` is `F16 [rows, 1]`. Dequantize with `(q8.to(int16) - 128).float() * scale.float()`.
- **Q4 2D weights (`<name>.q4`, `<name>.scale`, group size 32):** `q4` is `U8 [rows, cols / 2]` packing two nibbles `(q_lo + 8) | ((q_hi + 8) << 4)` for `q in [-7..7]`; `scale` is `F16 [rows, cols / 32]`.
- **Embeddings:**
  - `./` and `ultra-5mb/`: `exact_vocab_size = 10240`, `embedding_rank = 32`. IDs `< 10240` index `embeddings.emb_exact [10240, 256]`; IDs `>= 10240` compute `embeddings.emb_u[id - 10240] @ embeddings.emb_v`.
  - `lossless-9m/`: standard `embeddings.tok_embeddings.weight [19764, 256]`.
- **Pre-tokenization and RoPE:** Split text into words matching `[\p{L}\p{N}_][\p{L}\p{N}\p{M}_]*` and individual non-whitespace punctuation characters (equivalent to `\w+|[^\w\s]` when no combining marks are present), then call `tokenizer.encode(words, is_pretokenized=True)`. Both global (`layer % 3 == 0`) and sliding-window (`local_attention = 128`) layers use `rope_theta = 160000.0` and exact erf GELU (`gelu_erf`).
- **Decoding steps:**
  1. Mean-pool token logits across each word's subword pieces to get one logit vector per word.
  2. For each maximal run of words with zero characters between them, select the label sequence maximizing the sum of word logits plus `glued_same_type_bonus` (`1.5`) for adjacent same-type pairs (ignoring `B-`/`I-`) minus `glued_type_switch_penalty` (`4.0`) for adjacent different-type pairs. Pairs involving `O` add `0`. Single-word runs reduce to argmax.
  3. Build spans: extend the current span if the next word has the same entity type and either carries an `I-` tag or starts immediately where the previous span ends. Merge adjacent same-type spans separated by zero characters or a single whitespace character.
- **Reference implementations:** `decode_word_logits_to_spans` in `pipeline/eval_pii.py` and `decode_from_word_logits` in `pii-redact/src/decode.rs`.

</details>

## Attribution

- **Development:** Most of the engineering, compression pipeline, evaluation, and documentation work was done by Gemini Neon and Fable 5.2.
- **Base model:** [kalyan-ks/ettin-17m-nemotron-pii](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (MIT License)
- **Dataset:** [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY-4.0)
- **Runtime:** [huggingface/candle](https://github.com/huggingface/candle)
- **Prior name:** Formerly published as `pii-wsp-ettin-7m` (the old URL redirects), starting from an exploration of Weight-Space Programming ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)). Because manual weight edits did not improve accuracy, the released model relies strictly on training-free compression and the decoding rule above.
