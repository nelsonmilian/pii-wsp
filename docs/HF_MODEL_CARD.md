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
      name: PII Detection (35 Core High-Risk Entities)
    dataset:
      name: nvidia/Nemotron-PII (Sealed 20k Balanced Test)
      type: nvidia/Nemotron-PII
      split: test
    metrics:
    - type: f1
      value: 96.76
      name: Exact-Span Micro F1 (6.93M Q8)
    - type: precision
      value: 96.92
      name: Precision (6.93M Q8)
    - type: recall
      value: 96.60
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
      value: 92.56
      name: Exact-Span Micro F1 (6.93M Q8)
---

# tiny-pii-redactor-7m

A **6.93M-parameter (`6.69 MB` on disk)** CPU-ready PII detection model compressed from [`kalyan-ks/ettin-17m-nemotron-pii`](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (`16.89M`, `33 MB`) with **no gradient steps**: vocabulary pruning, low-rank embedding factorization and post-training quantization, plus a two-number hand-written decoding rule. It reaches **96.76% exact-span Micro F1** and **98.99% char-level redaction F1** across **35 core high-risk PII entity types** on 20,000 sealed synthetic test documents from [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII). The uncompressed reference scores 97.08% with the same decoding rule. That benchmark is in-distribution; see [Limitations](#limitations--attribution).

Designed to run natively on CPU in a standalone Rust [`candle`](https://github.com/huggingface/candle) executable (`~37 ms` median per document on a 6-core x86-64 CPU, `~60 ms` cold start, zero Python runtime required). Full Rust CLI source code, the Python compression scripts, and the evaluation harness are available at [`github.com/nelsonmilian/tiny-pii-redactor`](https://github.com/nelsonmilian/tiny-pii-redactor).

## Included Model Variants

This repository bundles three packages, compressed and quantized without gradient steps (all using the same `639 KB` compacted tokenizer):

| Path in Repo | Variant | Total Params | Weights Size | Size vs `ettin-17m` (`33 MB`) | Core-35 F1, Per-Word | Core-35 F1, Decoding Rule | Core-35 Char F1 | All-55 F1, Decoding Rule | Best For |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `./` *(root)* | **Flagship Hybrid Q8** (`K=10240` exact + `R=32` tail SVD, per-row INT8) | **6,930,923** | **6.69 MB** | **4.9× smaller** | 96.13% | **96.76%** | **98.99%** | 92.56% | Default Core High-Risk PII redaction |
| `lossless-9m/` | **Lossless Pruned Q8** (`19,764` reachable exact, per-row INT8) | **9,056,107** | **8.72 MB** | **3.8× smaller** | 96.44% | **97.03%** | **99.11%** | **93.03%** | Max accuracy & full 55-entity coverage |
| `ultra-5mb/` | **Ultra Q4/Q8** (`6.93M`, group-32 INT4 embeddings + INT8 backbone) | **6,930,923** | **5.44 MB** | **6.1× smaller** | 94.96% | **95.98%** | **98.83%** | 91.56% | Tightest edge / container / binary footprint |
| *(reference)* | `kalyan-ks/ettin-17m-nemotron-pii` (BF16) | 16,890,731 | 33.0 MB (+3.5 MB tok) | 1.0× | 96.50% | 97.08% | 99.11% | 93.15% | Uncompressed upstream baseline |

"Per-word" labels each word by its own argmax (what the first release shipped). "Decoding rule" adds the two-number rule stored in `config.json` and described [below](#decoding); char F1 and All-55 columns use it. The rule lifts the reference as much as the compressed variants, so compare within a column: under the same decoder the flagship is 0.3–0.4 F1 below the reference.

*(Evaluated on 20,000 sealed test documents: `test[10000:20000]` US + `test[60000:70000]` international-format, both English — 93,834 Core-35 spans / 170,703 All-55 spans. The evaluation harness truncates at 1,024 tokens; 64 of the 20,000 documents are longer, and spans past the cutoff count as misses for every row.)*

All three variants are expanded to f32 at load by the reference loader. Quantization shrinks the download, not runtime memory (~53 MB peak RSS for the 6.93M variants, ~61 MB for `lossless-9m/`) or latency.

---

## What Was Done Without Training (and What Didn't Work)

All compression and quantization steps used **no gradient descent and no fine-tuning**. Token statistics and audits came from the `train` split, candidates were chosen on a separate 5,000-doc dev slice of `test`, and the sealed 20k slice was used only for reporting.

**On the name.** The project began as an attempt at Weight-Space Programming ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)): writing weights by hand to change what a model does. That part did not work here (see the negative results below). What shipped is training-free compression plus a two-number hand-written decoding rule that sits on top of the network, so the model was renamed from `pii-wsp-ettin-7m` to `tiny-pii-redactor-7m` (the old URL redirects).

### What Changed
1. **Reachable-Vocab Geometry & BPE DAG Pruning (`16.89M → 9.06M`, `0.00%` loss):**
   - `ettin-17m` places **76.3%** (`12.89M`) of its weights in `tok_embeddings [50368, 256]` and only **`4.00M`** in all 7 ModernBERT layers + NER head.
   - Weight & logit inspection showed the model scores far higher with word/punctuation pre-tokenized inputs (`\w+|[^\w\s]`, `local_rope_theta = 160000`). Under that pre-tokenization **30,604 of 50,368** vocabulary entries (all `Ġ` space-prefixed tokens, whitespace, multi-punctuation tokens, and padding slots) are unreachable.
   - Pruning those rows and compacting the BPE merge DAG (`50,009 → 19,405` merges) cuts total parameters by **46.4%** and `tokenizer.json` by **82%** (`3.5 MB → 639 KB`) with **`0.00e+00`** max logit difference.
2. **Zero-Remap Hybrid Exact-Top-K + Importance-Weighted Tail SVD (`9.06M → 6.93M`):**
   - Global low-rank SVD collapses on the embedding matrix (`67.7%` F1 at `6.56M`).
   - Instead, `tokenizer.json` IDs are reordered by `train` frequency + 5× Core-PII context boost so IDs `0..10239` keep exact 256-dim embeddings (`emb_exact`, covering 99.65% of token occurrences on the `train` probe and 99.3% on held-out test documents, plus all 256 raw bytes & specials) and IDs `10240..19763` factorize as rank-32 weighted SVD (`emb_u @ emb_v`), requiring **zero runtime lookup-remap table**.
3. **Single-File `.safetensors` Quantization (`13.2 MB → 6.69 MB` / `5.44 MB`):**
   - Per-row symmetric INT8 stored as `U8` (`+128` offset) + `F16` per-row scales (`q8`) halves disk size with only `-0.06%` to `-0.08%` F1 delta (per-word decoding) while preserving universal `candle-core` `DType::U8` compatibility.
   - Mixed group-32 packed 4-bit embeddings (`U8` two nibbles `+8` offset + `F16` scales) + 8-bit backbone (`q4_emb_q8_body`) reaches `5.44 MB`.
4. **Negative-Competitor Head Preservation:**
   - All 107 BIO classifier rows (55 entities, only 27k params) are retained so non-core entities (`date`, `company_name`, `city`, `url`) compete cleanly against Core PII instead of leaking as false positives.
5. **A Hand-Written Decoding Rule (`96.13% → 96.76%` sealed F1 on the flagship):**
   - The network labels each word on its own, and inside a string with no spaces it sometimes disagrees with itself: in `SSN 987-65-4321` it tags `987-65-` as an SSN and narrowly prefers "not PII" for `4321`.
   - The rule labels a whitespace-free run of words together, by the best path through the run. Staying in one entity type across a boundary with no character in between adds `1.5`; switching entity type there subtracts `4.0`. The two numbers are hand-written, live in `config.json` (`decoder`), and were chosen on `train` and confirmed on dev. The network's weights are untouched. See [Decoding](#decoding) to implement it.
   - It lifts the uncompressed reference by about as much, so it is a decoder improvement, not something the compression earned. The table above reports both decoders.

### What Didn't Work (Honest Negative Results)
- **No new NER capability over `ettin-17m`:** All base semantic PII recognition comes from `ettin-17m`'s already-trained `4.00M` transformer backbone.
- **No backbone pruning:** Auditing all `2,688` GeGLU MLP neurons across layers 0–6 found **`0` dead neurons**, and 4-bit quantization of the `4.00M` backbone collapsed to `43.7%` F1.
- **Blanket surgical classifier edits hurt unseen F1 (`96.78% → 96.55%`):** Unlike models with an isolated broken circuit, `ettin-17m` has no single failing direction to subtract, and many flagged `train` "false positives" were valid unlabeled PII spans in Nemotron-PII — so those edits were discarded.
- **Classifier bias edits do nothing useful:** Shifting the classifier's `O` bias anywhere from −1.0 to +0.5 moved F1 on the `train` probe by −0.15 to +0.03. The best shift (+0.5) then lost F1 on dev (`96.46% → 96.41%`) and lowered character recall (`98.81% → 98.69%`), so it leaks more. The decoding rule gains +0.47 on the same dev documents (`pipeline/decoder_rule.py`, part 3).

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
- **Pretokenization & RoPE:** Pre-split input text into words and single punctuation characters and call `tokenizer.encode(words, is_pretokenized=True)`. A word is a letter, number or underscore followed by any run of letters, numbers, underscores or combining marks (regex `[\p{L}\p{N}_][\p{L}\p{N}\p{M}_]*`); any other non-whitespace character is a unit on its own. On text without combining marks this equals `\w+|[^\w\s]`. Both global (`layer % 3 == 0`) and sliding-window (`local_attention = 128`) layers use `rope_theta = 160000.0` and exact erf GELU (`gelu_erf`).
- **Input length:** The bundled `tokenizer.json` sets no truncation, so a custom loader must handle length itself. The model was evaluated at up to 1,024 tokens per window; the Rust CLI splits longer inputs into overlapping word-aligned chunks. If you load a `tokenizer.json` that still has truncation enabled, turn it off or everything past the limit goes unscanned.

### Decoding

1. Average the token logits of each word's pieces to get one logit vector per word.
2. Label each word. Plain decoding takes the argmax per word. The shipped decoding rule (`config.json` → `decoder`) instead treats every maximal run of words that touch with no character in between as a chain and takes the label sequence with the highest total score: the sum of each word's logit for its label, plus `glued_same_type_bonus` (`1.5`) for each neighbouring pair that carries the same entity type (`B-`/`I-` prefixes ignored), minus `glued_type_switch_penalty` (`4.0`) for each neighbouring pair that carries two different entity types. Pairs involving `O` add nothing. A run of one word is a plain argmax.
3. Build spans: a word continues the current span if it has the same entity type and either carries an `I-` label or starts exactly where the span ends. Then merge neighbouring spans of the same type that are separated by nothing or by one whitespace character.

The headline numbers on this card use the rule. A loader that takes the plain argmax in step 2 gets the "per-word" column instead. Reference implementations: `decode_word_logits_to_spans` in `pipeline/eval_pii.py` and `decode_from_word_logits` in `pii-redact/src/decode.rs`.

### Quick Download via `hf` CLI

```bash
# Download the default 6.93M Q8 flagship (6.69 MB weights + 639 KB tokenizer)
hf download nmilian/tiny-pii-redactor-7m --include "config.json" "model.safetensors" "tokenizer.json" --local-dir ./pii-model

# Or download the lossless 9.06M Q8 variant (8.72 MB, best for all 55 entities)
hf download nmilian/tiny-pii-redactor-7m --include "lossless-9m/*" --local-dir ./pii-model-9m

# Or download the ultra-compact 5.44 MB Q4/Q8 variant
hf download nmilian/tiny-pii-redactor-7m --include "ultra-5mb/*" --local-dir ./pii-model-5mb
```

---

## Supported Entity Types

### 35 Core High-Risk PII Entities (Default Target)
- **Names:** `first_name`, `last_name`
- **Emails:** `email`
- **Phones:** `phone_number`, `fax_number`
- **Addresses & DOB:** `street_address`, `postcode`, `coordinate`, `date_of_birth`
- **IDs / SSNs / Medical & Device IDs:** `ssn`, `national_id`, `tax_id`, `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `employee_id`, `customer_id`, `license_plate`, `vehicle_identifier`, `device_identifier`, `biometric_identifier`, `unique_id`
- **Financial:** `credit_debit_card`, `cvv`, `account_number`, `bank_routing_number`, `swift_bic`
- **Credentials & IPs:** `password`, `pin`, `api_key`, `http_cookie`, `user_name`, `ipv4`, `ipv6`, `mac_address`

*(All 20 remaining Nemotron-PII categories — `age`, `blood_type`, `city`, `company_name`, `country`, `county`, `date`, `date_time`, `education_level`, `employment_status`, `gender`, `language`, `occupation`, `political_view`, `race_ethnicity`, `religious_belief`, `sexuality`, `state`, `time`, `url` — are also supported; use the `lossless-9m/` weights for best all-55 F1.)*

The Rust CLI does **not** redact those 20 categories unless `--all-entities` is passed. Several of them are identifiers under HIPAA Safe Harbor (dates, city, county, URLs) or special-category data under GDPR (ethnicity, religion, political views, sexuality), so the default set is not a legal definition of personal data.

---

## Limitations & Attribution

- **Language:** English only (US and international formats matching `nvidia/Nemotron-PII`; the "international" test half is English text). On one Spanish and one Hindi spot check, the Hindi name was missed, the last group of the Spanish phone number was left in clear and ordinary words were mislabeled.
- **In-distribution benchmark on synthetic data:** Upstream `ettin-17m` was trained on synthetic Nemotron-PII documents and every number on this card is measured on that dataset's test split. Validate on domain-specific real text before relying on it for regulatory compliance (HIPAA/GDPR/PCI-DSS).
- **Out-of-template text is missed:** In ad-hoc spot checks (hand-written inputs, not a benchmark), `hey its mike, can u wire the deposit? acct 004417829133 routing 021000021, cvv is 482 if u need the card` came back with the routing number and the name in clear and `u` tagged as a user name; and in a shell command a `ghp_…` GitHub token was left in clear while an `sk-proj-…` key was only partly covered. The uncompressed 17M reference makes different mistakes on the same inputs (it leaves the account number in clear, for instance), so this comes from the base model more than from the compression.
- **Long inputs:** The first GitHub release (commit `7026bc4`) had two silent leaks on long inputs. Its `tokenizer.json` files still carried upstream's 1,024-token truncation, so its Rust CLI left everything past that point unredacted; and its chunk planner skipped the 16 words that follow a single word longer than the whole window (a long hex or base64 string). The current files set no truncation, the current CLI ignores the setting, and the chunk planner assigns every word to exactly one chunk. On the 64 sealed documents longer than one window the CLI scores `89.9%` exact-span F1 (`93.3%` of PII characters covered), against `77.0%` (`68.7%`) for a loader that truncates at 1,024 tokens. Joining unrelated documents into one input costs about 0.3 F1, so send separate documents separately. The repository README has the full long-input benchmark.
- **Python vs Rust:** Both use the same pretokenizer definition and return the same spans (1,000 of 1,000 dev documents for each package, plus five hand-written Unicode edge cases). Code points added after Unicode 13 are classified by each language's own Unicode tables.
- **Upstream Credits:**
  - Base model: [`kalyan-ks/ettin-17m-nemotron-pii`](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (MIT License)
  - Dataset: [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY-4.0)
  - Starting point for the (unsuccessful) weight-editing experiments: [Takehi, Teoh, Zhang, & Khattab (MIT CSAIL, 2026)](https://rikiyat.github.io/blog/weight-space-programming/)
