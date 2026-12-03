# tiny-pii-redactor: Sub-10M PII Redactor, Compressed Without Training (Rust / Candle CPU)

A standalone, zero-Python Rust CPU executable (`pii-redact`, ~7.3 MB) built on Hugging Face's [Candle](https://github.com/huggingface/candle) (`0.11.1`) that detects and removes/replaces **35 core high-risk PII entity types** at **96.8% exact-span F1 (99.0% char-level redaction F1) on held-out synthetic [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII) test documents**, using **6.93M parameters (`6.69 MB` on disk)**. It is compressed from `kalyan-ks/ettin-17m-nemotron-pii` (`16.89M`, `33 MB`) with **no gradient steps**: vocabulary pruning, low-rank embedding factorization and post-training quantization, plus a two-number hand-written decoding rule. The project started as an attempt at Weight-Space Programming ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)); the weight edits did not improve the model, so it no longer uses that label ([details](#what-was-done-without-training-and-what-didnt-work)).

> The benchmark is in-distribution, the model is English-only, and the default entity set is narrower than HIPAA or GDPR definitions of personal data. Read [Limitations](#limitations) before relying on this for compliance.

- **Hugging Face Model Hub:** [`nmilian/tiny-pii-redactor-7m`](https://huggingface.co/nmilian/tiny-pii-redactor-7m) (`6.93M Q8` flagship + `lossless-9m/` + `ultra-5mb/`)
- **Full Experiment Report:** [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) (methodology, mechanistic audits, Pareto curves, quantization study, and honest negative results)

---

## Sealed Test Results (`nvidia/Nemotron-PII`, 20,000 Untouched Docs)

Evaluated on `test[10000:20000]` (10k US) + `test[60000:70000]` (10k international-format, English text) across the 35 core categories. No gradient steps or fine-tuning were used. Token statistics and audits came from the `train` split, candidates were chosen on a separate 5,000-doc dev slice (`test[0:2500]` + `test[50000:52500]`), and this sealed slice was used only for reporting.

| Model Package | Total Params | Weights on Disk | Size vs Orig | F1, Per-Word Decoding | F1, Decoding Rule | Precision | Recall | Macro F1 | Char Redact F1 | Rust CPU p50 (1k docs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16,890,731 | 33.0 MB (+3.5 MB tok) | 1.0× | 96.50% | 97.08% | 97.04% | 97.11% | 96.55% | 99.11% | — |
| Lossless BF16 (intermediate, not shipped) | 9,056,107 | 17.3 MB (+639 KB tok) | 1.9× | 96.50% | 97.08% | 97.04% | 97.11% | 96.55% | 99.11% | 38.0 ms |
| **Lossless Q8 (`dist/model-lossless-9m`)** | **9,056,107** | **8.72 MB (+639 KB tok)** | **3.8×** | 96.44% | **97.03%** | **97.00%** | **97.06%** | **96.50%** | **99.11%** | **37.1 ms (22.0 docs/s)** |
| **Flagship Q8 (`dist/model`)** *(default)* | **6,930,923** | **6.69 MB (+639 KB tok)** | **4.9×** | 96.13% | **96.76%** | **96.92%** | **96.60%** | **96.41%** | **98.99%** | **37.1 ms (21.9 docs/s)** |
| **Ultra Q4/Q8 (`dist/model-ultra-5mb`)** | **6,930,923** | **5.44 MB (+639 KB tok)** | **6.1×** | 94.96% | **95.98%** | **96.17%** | **95.79%** | **95.55%** | **98.83%** | **36.8 ms (22.0 docs/s)** |

- **Two decoders.** "Per-word decoding" labels each word by its own argmax; it is what the first release shipped, and that column equals the first release's published numbers. "Decoding rule" adds the two-number hand-written rule described [below](#what-was-done-without-training-and-what-didnt-work), which every package now ships with. Precision, recall, macro F1 and char F1 are with the rule.
- **Compare like with like.** The rule lifts the uncompressed reference as much as the compressed packages (`96.50% → 97.08%`). Under the same decoder the flagship is 0.3–0.4 F1 below the reference (`96.76%` vs `97.08%` with the rule, `96.13%` vs `96.50%` without). That gap is what compression costs.
- **Accuracy columns come from the Python harness** (`pipeline/eval_pii.py`), which truncates at 1,024 tokens. 64 of the 20,000 sealed documents are longer; gold spans past the cutoff count as misses for every row, including the reference. The Rust binary chunks long inputs instead of truncating (see [Long Inputs](#long-inputs)).
- **Python-vs-Rust parity:** the harness and the binary return identical spans on 1,000 of 1,000 dev documents for each of the three packages, and the two pretokenizers agree on every assigned Unicode code point (`pipeline/verify_rust_parity.py`). Logits agree to `max_abs_logit_diff ≤ 6.77e-05` with `100.00%` argmax agreement on the two test strings in `pipeline/verify_quantized_final.py` (83 and 407 tokens).
- **CPU latency (AMD Ryzen 5 5600X, AVX2/FMA):** ~55–70 ms cold start (file read + dequantize to f32), ~10–25 ms on short (~200-char) strings, **37.1 ms median** (~22 docs/s) on full Nemotron-PII documents (~865 chars avg). The decoding rule accounts for about 0.8 ms of that per document (under 2%; same binary and package with the rule on and off).
- **Quantization is a storage format.** Q8/Q4 tensors are expanded to f32 at load, so they shrink the download, not the runtime: peak RSS is ~53 MB for the flagship whether it is stored as Q8, Q4/Q8 or BF16 (~61 MB for the 9.06M package), and latency is the same across packages.

### All 55 Nemotron-PII Entities (`--all-entities`, 20,000 Sealed Docs, 170,703 Spans)

| Model Package | Params | Weights | All-55 F1, Per-Word | All-55 F1, Decoding Rule | Delta vs `ettin-17m` (Rule) | Macro (All 55) | Macro (Core 35) | Macro (Non-Core 20) | Char Redact F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16.89M | 33.0 MB | 92.63% | 93.15% | — | 93.42% | 96.55% | 87.96% | 97.03% |
| **Lossless Q8 (`dist/model-lossless-9m`)** | **9.06M** | **8.72 MB** | 92.50% | **93.03%** | **-0.12%** | **93.31%** | 96.50% | **87.72%** | **97.05%** |
| **Flagship Q8 (`dist/model`)** | **6.93M** | **6.69 MB** | 92.00% | **92.56%** | **-0.59%** | **92.91%** | 96.41% | 86.80% | **96.84%** |
| **Ultra Q4/Q8 (`dist/model-ultra-5mb`)** | **6.93M** | **5.44 MB** | 90.60% | **91.56%** | **-1.59%** | **91.69%** | 95.55% | 84.94% | **96.55%** |

Macro and char columns are with the decoding rule. Per-word deltas against the per-word reference are `-0.13%` / `-0.64%` / `-2.03%`.

*(Tip: use `dist/model-lossless-9m` when running `--all-entities`, since `dist/model`'s Top-10,240 exact embedding slots were prioritized for the 35 Core High-Risk PII types.)*

---

## What Was Done Without Training (and What Didn't Work)

> **On the name.** This project began as an attempt at Weight-Space Programming ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)): reading a model's weights and writing new ones by hand to change what it does. That part did not work here. Direct edits to the network's classifier weights and bias either did nothing or cost accuracy (see the negative results below). What shipped is training-free compression, plus a two-number hand-written decoding rule that sits on top of the network and does not touch its weights. Neither is weight-space programming, so the project was renamed from `pii-wsp` to `tiny-pii-redactor` (GitHub and the Hub redirect the old URLs). Two names changed with it: the Python folder `wsp/` is now `pipeline/`, and the CLI's `PII_WSP_MODEL_DIR` environment variable is now `PII_REDACT_MODEL_DIR`.

### What Was Added (No Gradient Steps)
1. **Structural Weight & Tokenization Audit (`16.89M → 9.06M`, `0.00%` loss):**
   - `ettin-17m` has **76.3%** of its parameters in `tok_embeddings [50368, 256]` (`12.89M`) and only **`4.00M`** across all 7 ModernBERT layers + NER head.
   - Diagnosing raw-string BPE failures showed `ettin-17m` scores far higher with word/punctuation pre-tokenization (`\w+|[^\w\s]`) and `local_rope_theta = 160000`. Under that pre-tokenization **30,604 of 50,368** vocab entries (all `Ġ` space-prefixed tokens, whitespace tokens, multi-punct tokens, padding slots) are unreachable.
   - DAG-safe BPE merge + embedding pruning removes 46.4% of weights and 82% of `tokenizer.json` with **`0.00e+00`** logit difference.
2. **Zero-Remap Hybrid Exact-Top-K + Weighted Tail SVD (`9.06M → 6.93M`):**
   - Global weighted SVD collapses at low rank (`67.7% F1` at `6.56M`).
   - Reordering `tokenizer.json` IDs by `train`-split token & 5× Core-PII context frequency so slots `0..10239` keep exact 256-dim embeddings (99.65% of token occurrences on the `train` probe, 99.3% on held-out test documents) and slots `10240..19763` factorize as rank-32 weighted SVD retains **96.21% F1** (`BF16`, per-word decoding) with zero remap overhead.
3. **Quantization (`13.2 MB → 6.69 MB` Q8 / `5.44 MB` Q4+Q8):**
   - Per-row symmetric INT8 (`U8` +128 offset + `F16` scale) cuts disk size **2×** with `-0.08%` F1 (`96.21% → 96.13%`, per-word decoding).
   - Mixed 4-bit group-32 embeddings + 8-bit transformer backbone shrinks weights to **`5.44 MB`** (**6.1× smaller** than 33 MB).
   - All quantization formats live inside standard single-file `model.safetensors` and load natively in Rust `candle`.
4. **Negative-Competitor Head Preservation:**
   - Kept all 107 BIO classifier rows (only 27k params) so non-core classes (`date`, `company_name`, `city`, `url`) compete cleanly against Core PII rather than leaking as false positives.
5. **A Hand-Written Decoding Rule (`96.13% → 96.76%` sealed F1 on the flagship):**
   - The network labels each word on its own, and inside a string with no spaces it sometimes disagrees with itself. In `SSN 987-65-4321` it tags `987-65-` as an SSN and narrowly prefers "not PII" for `4321` (0.54 to 0.45), so the first release printed `[SSN]4321`.
   - The rule labels a whitespace-free run of words together, by the best path through the run (Viterbi). Staying in one entity type across a boundary with no character in between adds `1.5` to the path's score, and switching entity type there subtracts `4.0`. Everything else scores 0, so words separated by whitespace are still labelled independently.
   - The two numbers are written by hand and stored in each package's `config.json` (`decoder`). They were picked from a 35-point grid on 5,000 `train` documents and confirmed on the dev slice (`pipeline/decoder_rule.py`). The network's weights are untouched; a package without the `decoder` key decodes word by word as before.
   - The same rule lifts the uncompressed reference by about as much, so it is a decoder improvement and not something the compression earned. The tables report the reference both ways.

### What Did *Not* Work (Honest Negative Results)
- **No new NER capability beyond `ettin-17m`:** Core semantic PII detection comes from `ettin-17m`'s pretrained + fine-tuned `4.00M` 7-layer ModernBERT backbone.
- **No backbone pruning:** Auditing all `2,688` GeGLU MLP neurons found **`0` dead neurons**, and 4-bit backbone quantization collapsed to `43.7%` F1.
- **Surgical classifier-direction edits were rejected:** Contrastive nudges `W[c] += α * norm(mean(h_FN_c) - mean(h_FP_c))` slightly hurt unseen F1 (`96.78% → 96.55%`) because no isolated broken circuit existed and many flagged `train` "FPs" were valid unlabeled synthetic PII spans.
- **Classifier bias edits do nothing useful:** Shifting the classifier's `O` bias anywhere from −1.0 to +0.5 moved F1 on the `train` probe by −0.15 to +0.03. The best shift (+0.5) then lost F1 on dev (`96.46% → 96.41%`) and lowered character recall (`98.81% → 98.69%`), so it leaks more. The decoding rule gains +0.47 on the same dev documents (`pipeline/decoder_rule.py`, part 3).
- **A transition table fitted to label statistics was not shipped:** Estimating the same kind of transition scores from `train` label counts scored about 0.1 F1 higher than the hand-written rule on dev, but it encodes Nemotron-specific label sequences, and on a hand-written card number it suppressed weak detections that the rule kept. (Measured during exploration; that script is not in this repository.)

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

# 9. Tests (chunk planner, decoding rule, long-document redaction; needs dist/model)
cd pii-redact && RUSTFLAGS="-C target-cpu=native" cargo test --release
```

Inputs longer than `--max-length` tokens (default 1,024) are split into overlapping word-aligned chunks, so a document of any length is scanned end to end. If an input is really several separate documents, send them one at a time: unrelated text in the same window costs some accuracy (see [Long Inputs](#long-inputs)).

---

## Core 35 High-Risk PII Entity Types

| Group | Labels |
|---|---|
| **Names (2)** | `first_name`, `last_name` |
| **Emails (1)** | `email` |
| **Phones (2)** | `phone_number`, `fax_number` |
| **Addresses & DOB (4)** | `street_address`, `postcode`, `coordinate`, `date_of_birth` |
| **IDs / SSNs / Medical & Device IDs (13)** | `ssn`, `national_id`, `tax_id`, `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `employee_id`, `customer_id`, `license_plate`, `vehicle_identifier`, `device_identifier`, `biometric_identifier`, `unique_id` |
| **Financial (5)** | `credit_debit_card`, `cvv`, `account_number`, `bank_routing_number`, `swift_bic` |
| **Credentials & IPs (8)** | `password`, `pin`, `api_key`, `http_cookie`, `user_name`, `ipv4`, `ipv6`, `mac_address` |

**Not redacted by default:** `date`, `date_time`, `time`, `age`, `city`, `county`, `state`, `country`, `company_name`, `url`, `occupation`, `education_level`, `employment_status`, `language`, `blood_type`, `gender`, `race_ethnicity`, `religious_belief`, `political_view`, `sexuality`. Several of these are identifiers under HIPAA Safe Harbor (dates, city, county, URLs) or special-category data under GDPR (ethnicity, religion, political views, sexuality). Pass `--all-entities` to include them, at the lower accuracy shown in the All-55 table.

---

## Repository Layout

```text
.
├── README.md
├── docs/
│   ├── EXPERIMENT_REPORT.md        # Full study: Pareto tables, audits, decoding rule, negative results
│   └── HF_MODEL_CARD.md            # Hugging Face Hub model card for nmilian/tiny-pii-redactor-7m
├── dist/
│   ├── model/                      # Flagship 6.93M Q8 (6.69 MB weights + 639 KB tokenizer)
│   ├── model-lossless-9m/          # Lossless 9.06M Q8 (8.72 MB weights + 639 KB tokenizer)
│   └── model-ultra-5mb/            # Ultra-compact 6.93M Q4-emb/Q8-body (5.44 MB + 639 KB tokenizer)
├── pii-redact/                     # Standalone Rust Candle 0.11.1 CPU executable crate
│   ├── Cargo.toml
│   ├── Cargo.lock
│   ├── src/
│   │   ├── main.rs                 # CLI, threading, stdin/file/batch-jsonl/benchmark
│   │   ├── model.rs                # ModernBERT + Hybrid Exact/SVD + native Q8/Q4 WeightStore
│   │   ├── decode.rs               # Pretokenization, chunk planning, logit pooling, decoding rule, BIO spans
│   │   └── redact.rs               # Tag, indexed reversible, mask, mask-len, remove engine
│   └── tests/
│       ├── long_document.rs        # Regression: PII past the first window, and next to an oversized word
│       └── decoding_rule.rs        # The decoding rule on and off, end to end
├── scripts/
│   ├── reproduce.sh                # Rebuilds every package and every published number, in order
│   └── publish_hf.sh               # Uploads the three packages and the docs to the Hub
├── pipeline/                       # Training-free compression and evaluation pipeline (Python)
│   ├── schema.py                   # 35 Core High-Risk vs 20 Non-Core entity split
│   ├── modernbert.py               # Standalone PyTorch ModernBERT (bit-exact to HF & Rust)
│   ├── eval_pii.py                 # Pretokenizer, decoder, strict span-level + char-level evaluation harness
│   ├── compress_analyze.py         # Reachable-vocab DAG pruning + global vs hybrid SVD Pareto sweep
│   ├── audit_weights.py            # Classifier geometry, GeGLU neuron activity & confusion audit
│   ├── weight_edit_experiments.py  # Layer-0 metric SVD + surgical classifier edit experiments (negative results)
│   ├── export_models.py            # Zero-remap tokenizer reordering & BF16 export
│   ├── quantize.py                 # Q8 / Q4 quantization sweep, then the three shipped packages
│   ├── decoder_rule.py             # How the decoding rule's two numbers were chosen and checked
│   ├── verify_rust_parity.py       # Python vs Rust: pretokenizer on every Unicode scalar, spans on dev
│   ├── verify_quantized_final.py   # Logit parity, sealed 20k for the shipped packages, Rust 1k benchmark
│   ├── final_eval_and_bench.py     # Sealed 20k for the reference and the BF16 packages
│   ├── eval_all55_20k.py           # Full 55-entity head-to-head comparison on 20k sealed docs
│   └── eval_long_docs.py           # Long inputs: chunked vs single window vs one document at a time
└── artifacts/                      # Saved JSON benchmark outputs
```

---

## Reproducing the Pipeline

```bash
hf download nvidia/Nemotron-PII --type dataset --local-dir data/nemotron-pii
hf download kalyan-ks/ettin-17m-nemotron-pii --local-dir models/ettin-17m

./scripts/reproduce.sh        # PYTHON=/path/to/python3 to pick an interpreter
```

`scripts/reproduce.sh` builds the binary and then runs every step in dependency order: the dev baseline, vocabulary pruning and the embedding sweep, the weight audit, the BF16 export (`dist/model-bf16`, `dist/model-lossless-9m-bf16`), the quantization sweep and the three shipped packages, the decoding-rule selection, the Python-vs-Rust parity checks, the three sealed evaluations, the long-input benchmark, and the Rust tests. It needs a CUDA GPU for the Python steps (PyTorch, `tokenizers`, `pyarrow`, `safetensors`).

A full run takes about 75 minutes on one RTX 3090 and a Ryzen 5 5600X. It rebuilds the three shipped `model.safetensors` files byte for byte (`git status` shows them unchanged afterwards, and the script prints their SHA-256), and the per-word columns come out equal to the first release's published numbers. Latency figures depend on the machine. A few numbers in the experiment report came from exploration scripts that are not in this repository; the report marks each one.

## Long Inputs

The accuracy tables come from the Python harness, which truncates at 1,024 tokens. The binary does not truncate: it splits a long input into word-aligned chunks that fill the window, re-reads 16 words before each chunk as context, and leaves each chunk's last 16 words to the next one. Every word is labelled by exactly one chunk. `pipeline/eval_long_docs.py` measures what that costs with the flagship package on the sealed rows:

| Input Set | How It Was Run | Exact-Span F1 | Recall | Char Recall | TP / FP / FN |
|---|---|---:|---:|---:|---:|
| **Natural:** the 64 sealed documents longer than 1,024 tokens (416 gold spans) | chunked (default) | 89.92% | 83.65% | 93.28% | 348 / 10 / 68 |
| | one 8,192-token window | 89.41% | 83.17% | 92.61% | 346 / 12 / 70 |
| | truncated at 1,024 tokens (the Python harness) | 76.95% | 64.18% | 68.66% | 267 / 11 / 149 |
| **Stitched:** 1,000 one-window documents joined ten at a time into 100 inputs (4,535 gold spans) | each document on its own | 96.98% | 97.16% | 99.24% | 4,406 / 145 / 129 |
| | each document on its own, 256-token window | 97.12% | 97.24% | 99.22% | 4,410 / 137 / 125 |
| | joined, chunked (default) | 96.72% | 96.60% | 99.04% | 4,381 / 143 / 154 |
| | joined, one 8,192-token window | 96.18% | 95.70% | 98.51% | 4,340 / 150 / 195 |

- **Chunk boundaries cost nothing measurable.** Cutting each coherent document into 256-token chunks scores the same as giving it a whole window (`97.12%` vs `96.98%`), and on the natural long documents chunking scores the same as one window that holds the whole input (`89.92%` vs `89.41%`).
- **Truncation was the real loss.** On the natural long documents the truncating harness finds 64% of the spans and covers 69% of the PII characters. The binary finds 84% and covers 93%.
- **Unrelated text in one input costs a little.** Joining ten unrelated documents lowers F1 by 0.26 when chunked and by 0.80 in one large window. Send separate documents separately.
- **Why the natural set scores below the benchmark average.** One 2,392-token document holds 53 of the 68 misses, and 52 of those are a single word, `octocat`, labelled `first_name` each time. 67 of the 68 are missed in single-window mode too, so chunking is not the cause. Without that document, recall on the natural set is 95.8%. In single-window mode the binary and the Python harness return identical spans on all 64 documents, which extends the parity check to long inputs.

---

## Limitations

- **The benchmark is in-distribution.** Every accuracy number here is measured on synthetic Nemotron-PII test documents, from the same dataset the upstream model was fine-tuned on. It does not measure accuracy on real-world text. Even on this benchmark the flagship fails to exactly match 3.4% of gold spans (3,187 of 93,834).
- **Out-of-template text is missed.** In ad-hoc spot checks (hand-written inputs, not a benchmark), `hey its mike, can u wire the deposit? acct 004417829133 routing 021000021, cvv is 482 if u need the card` came back with the routing number and the name in clear and `u` tagged as a user name; and in a shell command a `ghp_…` GitHub token was left in clear while an `sk-proj-…` key was only partly covered. The uncompressed 17M reference makes different mistakes on the same inputs (it leaves the account number in clear, for instance), so this comes from the base model and its training data more than from the compression.
- **English only.** The upstream model is tagged `en`, and the "international" half of the benchmark is international-format PII inside English text. On one Spanish and one Hindi spot check, the Hindi name was missed, the last group of the Spanish phone number was left in clear and ordinary words were mislabeled.
- **The default 35 types are not a legal definition of personal data.** See the list of types that are not redacted by default above.
- **The decoding rule can also remove a detection.** It makes a whitespace-free string agree on one label, which usually extends a partial detection to the whole string but occasionally talks the decoder out of a weak one. On the dev slice it newly covered 231 gold characters and newly exposed 29 (flagship). Remove the `decoder` key from a package's `config.json` to switch it off.
- **Long inputs made of unrelated parts score lower.** See [Long Inputs](#long-inputs). The first release (commit `7026bc4`) had two silent leaks on long inputs, both fixed: its `tokenizer.json` files still carried upstream's 1,024-token truncation, so that binary returned everything past the first 1,024 tokens unredacted; and its chunk planner skipped the 16 words that follow a single word longer than the whole window (a long hex or base64 string). If you built or downloaded before the fix, rebuild the binary.
- **Unicode versions.** Python and Rust share one pretokenizer definition and agree on every code point assigned in Unicode 13. Code points added in later Unicode versions are classified by each language's own tables, so the harness and the binary can split them differently until both know them.
- **Not a compliance guarantee.** Validate on your own data before relying on this for HIPAA, GDPR or PCI-DSS obligations.

## Acknowledgments & Licenses

- Dataset: [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (CC-BY-4.0)
- Base weights: [kalyan-ks/ettin-17m-nemotron-pii](https://huggingface.co/kalyan-ks/ettin-17m-nemotron-pii) (MIT)
- Starting point for the weight-editing experiments: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang, Khattab — MIT CSAIL, 2026)
- Rust ML runtime: [huggingface/candle](https://github.com/huggingface/candle)
