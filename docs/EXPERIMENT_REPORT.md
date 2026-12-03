# Experiment Report: Sub-10M CPU PII Detection Without Training

## 1. Objective & Constraints

- **Goal:** Build a **≤10M-parameter** neural PII detector & redactor achieving **≥95% exact-span F1** on **35 core high-risk PII entity types** (direct identifiers, credentials, financial and medical record numbers) of [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII), deployed as a standalone native Rust CPU executable via [`huggingface/candle`](https://github.com/huggingface/candle).
- **Constraint:** **No training**: zero gradient descent, zero backpropagation, zero fine-tuning loops. All analysis, pruning, factorization and quantization operate directly on weight tensors and gradient-free forward passes.
- **On the name:** The project set out to do Weight-Space Programming ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)): to read the weights and write new ones by hand that change what the model does. Those experiments are the negative results in §4. What shipped is post-training compression (§3, §5) and a hand-written decoding rule that sits outside the network (§6). Neither is weight-space programming, so the project was renamed from `pii-wsp` to `tiny-pii-redactor`.
- **Data Hygiene:**
  - `nvidia/Nemotron-PII` has 100,000 `train` rows (`[0:50000]` US, `[50000:100000]` international) and 100,000 `test` rows (`[0:50000]` US, `[50000:100000]` international).
  - **Probe & frequency statistics:** strictly `train` (`train[0:15000] + train[50000:65000]` for token counts; `train[45000:47500] + train[95000:97500]` for activation/error audits and for choosing the decoding rule's two numbers).
  - **Unseen development validation (`dev_unseen`):** `test[0:2500] + test[50000:52500]` (5,000 balanced docs) — used to compare compression and quantization candidates, to confirm the decoding rule, and to develop the long-input handling.
  - **Sealed final test (`final_test`):** `test[10000:20000] + test[60000:70000]` (20,000 balanced docs) — **never used for selection**. For the first release it was scored in three reporting runs (BF16 packages, quantized packages, all-55 comparison), each after the corresponding candidates had been chosen on `dev_unseen`. The same three scripts scored it again, together with the long-input benchmark (§8), after the decoding rule and the chunk planner had been fixed on `train` and `dev_unseen`. Those are the numbers below. The long-input benchmark ran on it twice: the first run showed low recall on the natural long documents, and the second added the per-document miss comparison that explains it. Nothing was changed in the model, the decoder or the planner in between.
  - Both `test` halves are English text; "international" refers to the format of the PII, not the language.

---

## 2. Architecture Audit & Early Bug Discoveries

### Why `ettin-17m` Instead of `deberta-v3-small`
Inspecting parameter counts directly in `.safetensors`:
- `OpenMed-PII-SuperClinical-Small-44M-v1` (`deberta-v3-small`) actually contains **141,385,834 total parameters** (`44M` backbone + `~98M` for its 128k-vocab embedding table) — over the 100M ceiling.
- `kalyan-ks/ettin-17m-nemotron-pii` (7-layer ModernBERT, `H=256`, `4` heads, `intermediate=384`) contains **16,890,731 total parameters**, with a striking imbalance:
  - `embeddings.tok_embeddings.weight [50368, 256]`: **12,894,208 params (76.34%)**
  - All 7 transformer layers + head + classifier: **3,996,267 params (23.66%)**

### Three Critical Engineering Findings Caught via Direct Weight & Forward-Pass Inspection
1. **`local_rope_theta` mismatch (`transformers 5.0` vs `4.57`):** `config.json` specifies `rope_parameters.sliding_attention.rope_theta = 160000.0`, whereas `transformers 4.57` defaults `local_rope_theta = 10000.0` (causing a **4.0-logit** silent error). Implementing a standalone ModernBERT module in Python ([pipeline/modernbert.py](../pipeline/modernbert.py)) and Rust ([pii-redact/src/model.rs](../pii-redact/src/model.rs)) eliminated framework version drift and achieved **`0.00e+00`** parity with HF ModernBERT.
2. **CUDA SDPA padding-row NaN leak in sliding-window attention:** For padded queries >64 tokens past the last real token, every key inside the ±64 sliding window is padded (`-inf`), causing `softmax([-inf,...]) = NaN` in CUDA SDPA, which then leaked through global attention (`0.0 * NaN`) and turned predictions into class `0` (`B-account_number`). Allowing padded queries to self-attend on the diagonal (while real queries remain strictly masked from padded keys) fixed it completely.
3. **Pre-tokenization regime (`raw` 69.8% → `word_punct` + word logit pooling 96.8%):** Inspecting missed tokens (`'Ġ+'`, `'Ġ0'`, `'Ġ407'`, `'Ġ49'`) suggested `ettin-17m` was trained with word-level pre-tokenization (`is_split_into_words=True`, without leading BPE `Ġ` space prefixes). This is an inference from the scores below; the upstream model card documents raw-text `pipeline()` usage. The table was measured during exploration and the script that produced it is not in this repository:

| Pretokenization & Decoding (1k balanced sample) | Exact-Span Micro F1 | Precision | Recall |
|---|---:|---:|---:|
| Raw string BPE (`Ġ`-prefixed) | 69.77% | 63.38% | 77.61% |
| Whitespace pre-split (`\S+`), subword decode | 92.49% | 90.08% | 95.03% |
| Word/punct pre-split (`\w+\|[^\w\s]`), subword decode | 94.05% | 92.29% | 95.87% |
| Word/punct + word mean-logit pooling | 96.09% | 95.32% | 96.87% |
| Word/punct + word mean-logit pooling + adjacent same-label merge (gap ≤ 1) | **96.89%** | **96.48%** | **97.31%** |

**One pretokenizer for both runtimes.** The first release used each language's own `\w`, and those differ: Python's `re` excludes combining marks and Rust's `regex` includes them, so a decomposed accent (`e` + U+0301) was split off its word by the harness and kept inside it by the binary. Both now use one definition spelled out in Unicode categories: a word is a letter, number or underscore followed by any run of letters, numbers, underscores or combining marks, and any other non-whitespace character is a unit on its own. On text without combining marks this is exactly `\w+|[^\w\s]`, so the benchmark tokenization is unchanged (the harness reproduces the first release's sealed scores to the last digit). [pipeline/verify_rust_parity.py](../pipeline/verify_rust_parity.py) runs every Unicode scalar value through both implementations: all 1,112,064 are segmented identically except 10,123 code points that Python 3.10's Unicode 13 tables do not know yet and Rust's newer tables do. The same script compares spans: the harness and the binary return identical spans on 1,000 of 1,000 `dev_unseen` documents for each of the three packages, and on five hand-written edge cases (decomposed accents, ASCII separator characters, superscripts and fractions, Devanagari) ([artifacts/rust_parity.json](../artifacts/rust_parity.json)).

---

## 3. Training-Free Compression (No Gradient Steps)

### Stage 1: Exact Mathematically Reachable Vocabulary Pruning (`16.89M → 9.06M`)
Under `\w+|[^\w\s]` pre-tokenization, every BPE input unit is either purely `\w+` or a single non-whitespace punctuation character. Therefore:
- All **28,831** `Ġ`-prefixed tokens, whitespace/newline tokens, multi-punctuation merges, and unused padding slots are **mathematically unreachable**.
- Computing the exact reachable token closure and filtering the BPE merge DAG ([pipeline/compress_analyze.py](../pipeline/compress_analyze.py)) compacts the vocabulary from **50,368 → 19,764** tokens (`50,009 → 19,405` merges) and `tokenizer.json` from **3.5 MB → 639 KB**.
- Verification: `compress_analyze.py` asserts identical tokenization on 2,000 `train` docs and a `0.00e+00` logit difference on a sample document. On the 20,000 sealed docs the pruned BF16 model reproduces the reference's counts exactly (TP 90,865 / FP 3,625 / FN 2,969).
- Total parameters drop from **16,890,731 → 9,056,107 (-46.4%)** with **no measured accuracy loss**.

### Stage 2: Global Weighted SVD vs. Hybrid Exact-Top-K + Tail SVD (`9.06M → 5.38M–7.39M`)
Token frequency analysis on 30,000 `train` probe docs revealed extreme skew:
- Top-2,048 tokens cover **89.27%** of occurrences; Top-4,096 cover **95.74%**; Top-6,144 cover **98.13%**; Top-8,192 cover **99.23%**.

Comparing global importance-weighted SVD (`E ≈ U_r @ V_r`) against **Hybrid Exact-Top-K + Importance-Weighted Tail SVD** (keeping top-`K` tokens by `tot_cnt + 5 * pii_cnt`, plus all 256 byte tokens and specials, at full 256-dim rank, and SVD-factorizing only the rare tail) on `dev_unseen` (5,000 unseen docs):

| Method (No Gradient Steps) | Total Params | Exact-Span Micro F1 | Macro F1 | Char Redact F1 |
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

The `K=10240` and `K=12288` rows come from the console output of [pipeline/export_models.py](../pipeline/export_models.py); only the other rows are saved in [artifacts/compression_pareto.json](../artifacts/compression_pareto.json).

*(We also tested Layer-0 input-metric iterative Frobenius selection and LayerNorm-space tail SVD in [pipeline/weight_edit_experiments.py](../pipeline/weight_edit_experiments.py) and [pipeline/export_models.py](../pipeline/export_models.py); both trailed simple frequency+PII-weighted RawSVD by ~0.10–0.15% F1 because Frobenius-residual sorting promoted rare high-norm junk tokens into exact slots.)*

---

## 4. Mechanistic Weight Audit & Honest Negative Results

In [pipeline/audit_weights.py](../pipeline/audit_weights.py) and [pipeline/weight_edit_experiments.py](../pipeline/weight_edit_experiments.py) we audited the internal weights on 5,000 `train` probe docs:
1. **Backbone MLP Neuron Activity (`7 × 384 = 2,688` GeGLU neurons):** Measuring `RMS(post_geglu_act) * ||Wo[:, j]||_2` showed **`0 / 2,688` dead neurons** (all neurons had >5% of layer-median residual contribution). Because the 7-layer backbone is already tiny (`4.00M` params total), it is densely packed with no free structured-pruning slack.
2. **Classifier Geometry & Surgical Direction Editing (Negative Result):**
   - `classifier.weight [107, 256]` rows have uniform norms (`0.81–0.95`), near-zero biases (`-0.015..+0.015`), and low cross-class cosine similarity (`max = +0.22`).
   - Keeping the 40 non-core label rows (`date`, `company_name`, `city`, `url`, etc.) as negative competitor classes (mapped to `O` at decode time, costing only 10k params) prevents non-core entities from leaking into Core PII predictions.
   - Applying zero-gradient contrastive direction nudges `W[c] += α * norm(mean(h_FN_c) - mean(h_FP_c))` and bias shifts across Core PII rows (`0.14%–0.22%` of weights) **slightly reduced** `dev_unseen` F1 (`96.78% → 96.55%` at `α=0.04`). Inspecting concrete `train` "false positives" explained why: many flagged `ssn` and `last_name` FPs were actually **valid unlabeled PII entities** in the synthetic dataset (e.g., `"with the ssn 533-71-8932"`), so pushing away from them harmed recall on true PII. This closely parallels the Gemma 3 270M negative result in Takehi et al. (2026) — when no single broken circuit exists, blanket weight nudges do not beat a well-converged classifier.
3. **Classifier Bias Edit as a Control (Negative Result):** The smallest possible weight edit is one number: the `O` entry of `classifier.bias`, which moves every word toward or away from "not PII" at once. [pipeline/decoder_rule.py](../pipeline/decoder_rule.py) shifts it by −1.0 to +0.5 on the flagship package under per-word decoding. On the `train` probe F1 stays between `96.24%` and `96.42%` (unshifted `96.39%`). The best shift, +0.5, is then scored on `dev_unseen`: `96.46% → 96.41%`, with character recall falling from `98.81%` to `98.69%`. A bias shift only trades precision against recall, and the classifier is already close to the best trade. It cannot repair a word that disagrees with the words it is glued to, which is what the decoding rule in §6 does from outside the network.

---

## 5. Quantization Study (`BF16 → Q8 → Q4/Q8 → Q4`)

To minimize disk footprint for distribution and edge deployment, we tested three single-file `.safetensors` symmetric quantization formats ([pipeline/quantize.py](../pipeline/quantize.py)) natively decoded by our Rust `candle` binary:
- **`q8`:** Per-row symmetric INT8 stored as `U8` (`+128` offset, universal across `candle-core` DTypes) + `F16` per-row scale (`1D` norms/biases kept in `F32`).
- **`q4_emb_q8_body`:** Group-32 packed 4-bit (`U8` two nibbles `+8` offset + `F16` scale) on embedding matrices (`emb_exact`/`tok_embeddings`, `emb_u`), `q8` on the 4.00M backbone & head.
- **`q4_all`:** Group-32 packed 4-bit across all 2D matrices.

### `dev_unseen` (5,000 unseen docs) Sweep

Schemes are compared under plain per-word decoding, so this table measures quantization alone and not the decoding rule of §6.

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

These are storage formats only. The Rust loader expands every quantized tensor to f32 at load, so quantization shrinks the file, not the runtime: peak RSS on a short input is ~53 MB for the flagship as Q8, Q4/Q8 or BF16 and ~61 MB for the 9.06M package, and latency is the same across packages (§7).

---

## 6. A Hand-Written Decoding Rule

**The failure it fixes.** The network scores every word on its own, and the first release labelled each word by its own argmax. Inside a string with no spaces the words sometimes disagree. In `SSN 987-65-4321` the pieces `987`, `-`, `65`, `-` are labelled SSN and `4321` narrowly prefers `O` (0.54 to 0.45), so the first release printed `[SSN]4321`. Under exact-span scoring one such split is both a false positive (the partial span) and a false negative (the missed whole one).

**The rule.** A run of words is "glued" when each word starts exactly where the previous one ends. For each maximal glued run the decoder picks the label sequence with the highest total score, where the total is the sum of each word's logit for its label plus, for each neighbouring pair:

| Neighbouring pair inside a glued run | Score |
|---|---:|
| both carry the same entity type (`B-`/`I-` ignored) | `+1.5` |
| both carry an entity type, and the types differ | `−4.0` |
| either one is `O` | `0` |

The best sequence is found exactly with the Viterbi recursion over the run. A word with whitespace on both sides is a run of one and keeps its argmax, so nothing changes outside glued strings. The two numbers live in each package's `config.json` under `decoder`; a package without that key decodes word by word as before. Implementations: `decode_word_logits_to_spans` in [pipeline/eval_pii.py](../pipeline/eval_pii.py) and `decode_from_word_logits` in [pii-redact/src/decode.rs](../pii-redact/src/decode.rs).

**This is not a weight edit.** The rule sits outside the network and reads its logits. It could have been stored as a `107 × 107` tensor inside `model.safetensors` and counted as "written weights", but it is two numbers and a rule about whitespace, and it is described as that.

**Choosing the two numbers (`train` probe).** [pipeline/decoder_rule.py](../pipeline/decoder_rule.py) scores a 7 × 5 grid on the 5,000-document `train` probe with the flagship package. Exact-span micro F1, against `96.39%` for per-word decoding:

| Same-type bonus ↓ / type-switch penalty → | 0 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| 0.5 | 96.83% | 96.94% | 96.96% | 96.96% | 96.97% |
| 1.0 | 96.90% | 96.97% | 96.97% | 96.98% | 96.98% |
| **1.5** | 96.94% | 96.97% | 96.97% | **96.98%** | 96.98% |
| 2.0 | 96.93% | 96.94% | 96.94% | 96.94% | 96.94% |
| 3.0 | 96.84% | 96.85% | 96.85% | 96.85% | 96.85% |
| 4.0 | 96.66% | 96.66% | 96.67% | 96.67% | 96.67% |
| 6.0 | 95.94% | 95.94% | 95.94% | 95.94% | 95.94% |

The surface is flat around the best cell: every bonus from 0.5 to 2.0 with any non-zero penalty is within 0.05 F1 of it. A bonus that is too large overrules confident `O` words and falls below per-word decoding (`95.94%` at 6.0). Ties in F1 are broken by higher character recall and then by the smaller numbers, which selects bonus `1.5`, penalty `4.0` (TP/FP/FN `20,440 / 809 / 722 → 20,485 / 600 / 677`). The script asserts that this selection equals the shipped constants.

**Confirmation (`dev_unseen`, float32).** The chosen pair was then scored once on the 5,000 unseen dev documents, for every package and for the uncompressed reference:

| Model | F1 per-word → rule | Precision | Recall | Char recall | Char precision |
|---|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (16.89M) | 96.79% → **97.32%** (+0.54) | 96.49% → 97.34% | 97.08% → 97.31% | 99.101% → 99.171% | 99.110% → 99.077% |
| `dist/model-lossless-9m` (`q8`) | 96.77% → **97.25%** (+0.48) | 96.51% → 97.27% | 97.02% → 97.22% | 99.073% → 99.140% | 99.086% → 99.057% |
| `dist/model` (`6.93M q8`) | 96.46% → **96.93%** (+0.47) | 96.45% → 97.19% | 96.47% → 96.68% | 98.813% → 98.880% | 99.112% → 99.074% |
| `dist/model-ultra-5mb` (`q4/q8`) | 95.25% → **96.29%** (+1.04) | 95.03% → 96.53% | 95.47% → 96.05% | 98.540% → 98.727% | 98.976% → 98.961% |

Three things to read from this:
- **It is a decoder improvement, not a compression result.** The uncompressed reference gains as much as the compressed packages. The 4-bit package gains about twice as much; a likely reason is that quantization noise produces more of the within-string disagreements the rule repairs, but that was not measured directly.
- **Most of the gain is precision.** One whole span replaces two or three fragments, so false positives fall more than false negatives.
- **It has a cost.** Character precision falls by about 0.03 points, because a detection is sometimes extended over a glued piece that is not PII. And the rule can also overrule a weak detection: on dev, for the flagship, it newly covers 231 gold characters and newly exposes 29 (reference: 231 and 19; lossless: 227 and 21; 4-bit package: 616 and 47).

**Latency.** In the Rust binary the rule adds about 0.8 ms per document, under 2%: mean `45.3 ms` against `44.5 ms` and median `35.8 ms` against `35.2 ms` over 1,000 dev documents, with the same binary and the flagship package with its `decoder` key present and removed (three alternating repetitions, measured by hand). In the Python harness the rule roughly doubles decoding time (a 20,000-document pass takes ~110 s instead of ~50 s), because the recursion there is a plain Python loop.

**Rejected alternative: a fitted transition table.** Estimating the transition scores from `train` label counts scored about 0.1 F1 above the hand-written rule on dev. It was not shipped: it encodes Nemotron-specific label sequences, and on a hand-written card number it suppressed weak detections that the two-number rule kept. (Measured during exploration; that script is not in this repository.)

---

## 7. Sealed Final Test Results (20,000 Untouched Docs) & Rust CPU Benchmarks

Evaluated on `test[10000:20000] + test[60000:70000]` (20,000 docs, 93,834 Core PII spans) with the Python harness, under both decoders, plus the compiled Rust `pii-redact` binary (`candle 0.11.1`, `rustc 1.100.1`, `-C target-cpu=native` AVX2/FMA on AMD Ryzen 5 5600X) over 1,000 of the sealed docs. Precision, recall, macro F1 and char F1 are with the decoding rule.

| Package | Params | Weights | F1, Per-Word | F1, Decoding Rule | Precision | Recall | Macro F1 | Char Redact F1 | Rust 1k F1 | Rust Load | Rust p50 / Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16.89M | 33.0 MB | 96.50% | 97.08% | 97.04% | 97.11% | 96.55% | 99.11% | — | — | — |
| `dist/model-lossless-9m-bf16` (intermediate) | 9.06M | 17.28 MB | 96.50% | 97.08% | 97.04% | 97.11% | 96.55% | 99.11% | 97.46% | — | 38.0 ms / 45.4 ms (22.0 docs/s) |
| `dist/model-bf16` (intermediate) | 6.93M | 13.22 MB | 96.21% | 96.80% | 96.96% | 96.65% | 96.44% | 99.00% | 97.17% | — | 37.5 ms / 45.6 ms (21.9 docs/s) |
| `dist/model-lossless-9m` (`q8`) | 9.06M | 8.72 MB | 96.44% | **97.03%** | 97.00% | 97.06% | 96.50% | **99.11%** | 97.36% | 72 ms | 37.1 ms / 45.3 ms (22.0 docs/s) |
| `dist/model` (`6.93M q8`) | 6.93M | 6.69 MB | 96.13% | **96.76%** | 96.92% | 96.60% | 96.41% | **98.99%** | 97.01% | 72 ms | 37.1 ms / 45.5 ms (21.9 docs/s) |
| `dist/model-ultra-5mb` (`q4/q8`) | 6.93M | 5.44 MB | 94.96% | **95.98%** | 96.17% | 95.79% | 95.55% | **98.83%** | 95.81% | 62 ms | 36.8 ms / 45.4 ms (22.0 docs/s) |

How to read this table:
- **The per-word column is the first release.** It reproduces that release's published numbers exactly (flagship TP/FP/FN `90,374 / 3,807 / 3,460`), so the pretokenizer change of §2 and the harness refactoring moved nothing. The pruned BF16 model also reproduces the reference's counts exactly under both decoders (`90,865 / 3,625 / 2,969` per-word, `91,122 / 2,777 / 2,712` with the rule).
- **Compression costs 0.3–0.4 F1 under either decoder.** Flagship against reference: `96.13%` vs `96.50%` per-word, `96.76%` vs `97.08%` with the rule. The flagship with the rule scores above the reference without it, but that compares two decoders, not two models.
- **What the rule changes on the flagship:** false positives `3,807 → 2,883`, false negatives `3,460 → 3,187`. By entity type (BF16 flagship), 29 of 35 improve, 3 are unchanged and 3 get slightly worse. The largest gains are on identifiers written with internal punctuation: `fax_number` `+5.1`, `ssn` `+4.4`, `tax_id` `+3.6`, `unique_id` `+3.3`, `device_identifier` `+2.9`, `http_cookie` `+2.8`, `phone_number` `+2.1`. The losses are `street_address` `−0.38`, `bank_routing_number` `−0.06` and `credit_debit_card` `−0.06`.
- **The harness truncates at 1,024 tokens.** 64 of the 20,000 sealed documents are longer (the longest is 5,211 tokens); gold spans past the cutoff count as misses for every row, including the reference. §8 measures the binary on long inputs.
- **Load times** were logged while the pipeline's Python process was also running. On an idle machine the three quantized packages load in about 60 / 59 / 54 ms (median of five runs), and peak RSS on a short input is 61.6 / 53.2 / 52.8 MB.
- **`Rust 1k F1` is the shipped binary**, with the decoding rule and chunking, on `final_test[0:500] + final_test[10000:10500]`. It is a different document set from the 20k columns and is not comparable with them. The first release's binary, which decoded per word and stopped at 1,024 tokens, scored `96.65%` (lossless), `96.28%` (flagship) and `94.88%` (ultra) on the same 1,000 documents.

### Thread-Scaling Finding on Ryzen 5 5600X (6C / 12T)
Because `H=256` GEMMs are small, spawning 12 hyperthreads caused synchronization overhead (`123.1 ms` on 807-char text vs **`43.0 ms` at 4 threads — 2.86× faster**, and **`14.6 ms` single-core** on 201-char text). `pii-redact` automatically caps its Rayon thread pool to `(logical_cores / 2).clamp(1, 4)` unless overridden via `--threads` or `RAYON_NUM_THREADS`. (Measured with the first release's binary.)

---

## 8. Long Inputs

The model reads at most 1,024 tokens at a time. The harness truncates there; the binary splits a longer input into chunks instead.

**Chunk planning.** With word/punctuation pretokenization every word is tokenized on its own, so one encoding of the whole input gives the token count of every word, and chunks can be planned on those counts without re-encoding. Each chunk fills the window. It re-reads up to 16 words before the first word it is responsible for, as context, and leaves its last 16 words to the next chunk, so no word is labelled at the very edge of a window when it can be avoided. The ranges of words that each chunk is responsible for tile the input by construction: every word is labelled by exactly one chunk. A single word longer than the whole window (a long base64 or hex string) gets a chunk of its own and is truncated; nothing else ever is.

**Two leaks in the first release, both fixed.**
1. The shipped `tokenizer.json` files still carried upstream's 1,024-token truncation, so the binary's chunking code never ran: everything past the first 1,024 tokens was returned unredacted, silently. The files now set no truncation and the binary disables it on load whatever the file says.
2. The first chunk planner stepped by a fixed stride and skipped the 16 words that follow a word longer than the window. The planner above replaces it. [pii-redact/tests/long_document.rs](../pii-redact/tests/long_document.rs) holds a regression test for each leak, and the planner's unit tests check the tiling property on arbitrary token counts.

**What chunking costs.** [pipeline/eval_long_docs.py](../pipeline/eval_long_docs.py) runs the binary with the flagship package on two sets of long inputs from the sealed rows ([artifacts/long_doc_eval.json](../artifacts/long_doc_eval.json)). The 16-word margin and the planner were developed on `dev_unseen`, where margins of 16 to 200 words scored within 0.14 F1 of each other (measured with a throwaway build that took the margin from an environment variable; not scripted in this repository).

| Input Set | How It Was Run | Exact-Span F1 | Precision | Recall | Char Recall | TP / FP / FN |
|---|---|---:|---:|---:|---:|---:|
| **Natural:** the 64 sealed documents longer than 1,024 tokens (median 1,139, longest 5,211; 416 gold spans) | chunked (default) | 89.92% | 97.21% | 83.65% | 93.28% | 348 / 10 / 68 |
| | one 8,192-token window | 89.41% | 96.65% | 83.17% | 92.61% | 346 / 12 / 70 |
| | truncated at 1,024 tokens (the Python harness) | 76.95% | 96.04% | 64.18% | 68.66% | 267 / 11 / 149 |
| **Stitched:** 1,000 one-window documents joined ten at a time into 100 inputs (median 2,028 tokens, longest 6,338; 4,535 gold spans) | each document on its own | 96.98% | 96.81% | 97.16% | 99.24% | 4,406 / 145 / 129 |
| | each document on its own, 256-token window | 97.12% | 96.99% | 97.24% | 99.22% | 4,410 / 137 / 125 |
| | joined, chunked (default) | 96.72% | 96.84% | 96.60% | 99.04% | 4,381 / 143 / 154 |
| | joined, one 8,192-token window | 96.18% | 96.66% | 95.70% | 98.51% | 4,340 / 150 / 195 |

- **Chunk boundaries cost nothing measurable.** The 256-token row cuts each coherent document into several chunks and scores the same as a whole window (`97.12%` vs `96.98%`). On the natural set, chunking scores the same as one window that holds the whole input (`89.92%` vs `89.41%`).
- **Truncation was the real loss.** On the natural set the truncating harness finds 64% of the gold spans and covers 69% of the PII characters; the binary finds 84% and covers 93%. This is the part of the 20k tables that the harness understates for every row, on 64 documents out of 20,000.
- **Unrelated text in one input costs a little.** Joining ten unrelated documents lowers F1 by 0.26 when chunked and by 0.80 in one large window. The practical advice is to send separate documents separately.
- **Why the natural set scores below the benchmark average.** One 2,392-token document holds 53 of the 68 misses, and 52 of those are a single word, `octocat`, labelled `first_name` each time. 67 of the 68 are missed in single-window mode too, so chunking is not the cause. Without that document, recall on the natural set is 95.8%. In single-window mode the binary and the Python harness return identical spans on all 64 documents, which extends the parity check to long inputs.

---

## 9. Full 55-Entity Head-to-Head on 20,000 Sealed Test Docs

Evaluating all **55 Nemotron-PII entity types** (`170,703` total gold spans, [pipeline/eval_all55_20k.py](../pipeline/eval_all55_20k.py), [artifacts/final_all55_20k_results.json](../artifacts/final_all55_20k_results.json)). Each package is compared with the reference under the same decoder.

| Model | Params | Weights | F1, Per-Word | Delta (Per-Word) | F1, Decoding Rule | Delta (Rule) | Precision | Recall | Macro (All 55) | Macro (Core 35) | Macro (Non-Core 20) | Char Redact F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `ettin-17m` (BF16) | 16.89M | 33.0 MB | 92.63% | — | 93.15% | — | 94.26% | 92.07% | 93.42% | 96.55% | 87.96% | 97.03% |
| **Lossless (`9.06M Q8`)** | **9.06M** | **8.72 MB** | 92.50% | -0.13% | **93.03%** | **-0.12%** | 93.93% | 92.16% | **93.31%** | 96.50% | **87.72%** | **97.05%** |
| **Flagship (`6.93M Q8`)** | **6.93M** | **6.69 MB** | 92.00% | -0.64% | **92.56%** | **-0.59%** | 93.71% | 91.43% | **92.91%** | 96.41% | 86.80% | **96.84%** |
| **Ultra (`6.93M Q4/Q8`)** | **6.93M** | **5.44 MB** | 90.60% | -2.03% | **91.56%** | **-1.59%** | 93.11% | 90.07% | **91.69%** | 95.55% | 84.94% | **96.55%** |

Precision, recall, macro and char columns are with the decoding rule. The per-word columns equal the first release's published numbers.

- **`9.06M Q8` (`8.72 MB`)** keeps non-core performance (`-0.12%` Micro F1 across all 55 entities, `+0.02%` Char Redact F1) because all 19,764 reachable tokens stay exact before per-row INT8 quantization.
- **`6.93M Q8` (`6.69 MB`)** shows the expected specialization from weighting the Top-10,240 exact slots toward Core High-Risk PII (`tot_cnt + 5 * pii_cnt`): Core-35 Macro drops `-0.14%`, while Non-Core 20 Macro drops `-1.16%` (led by rarer demographic and geographic tokens: `sexuality` `-3.66%`, `race_ethnicity` `-3.64%`, `city` `-2.71%`, `political_view` `-2.34%`, `company_name` `-1.89%`).
- **The rule helps core types more than non-core ones.** On the reference it adds `+1.0` to Core-35 Macro and `+0.5` to Non-Core 20 Macro: the non-core types are mostly ordinary words separated by spaces (`city`, `occupation`, `company_name`), where the rule does nothing.

---

## 10. Summary: What Worked and What Did Not

| Dimension | Outcome | Details |
|---|---|---|
| **Weight & tokenization diagnosis** | **Major win** | Uncovered `local_rope_theta=160000` bug, word-punct pre-tokenization regime (`69.8% → 96.5%`), and 30,604 unreachable embedding rows |
| **Lossless structural pruning** | **Major win** | `16.89M → 9.06M` (`-46.4%` params), `tokenizer.json` `3.5 MB → 639 KB` (`-82%`), **`0.00e+00`** logit diff |
| **Zero-remap Hybrid Exact + Tail SVD** | **Major win** | `9.06M → 6.93M` (`-59.0%` total params), beating global SVD by `+28.4` F1 points at ~6.5M |
| **Q8 / Q4+Q8 quantization** | **Major win** | `33.0 MB → 6.69 MB` (`4.9×`, `-0.08%` F1 per-word) and `5.44 MB` (`6.1×`), native Rust `candle` support |
| **Hand-written decoding rule** | **Win, outside the network** | Two numbers; `+0.6` sealed F1 on the reference and on the Q8 packages, `+1.0` on the 4-bit package; not a weight edit |
| **Backbone MLP pruning / 4-bit backbone** | **Negative result (rejected)** | `0 / 2,688` dead GeGLU neurons; 4-bit backbone collapsed to `43.7%` F1 |
| **Surgical classifier-direction edits** | **Negative result (rejected)** | Slightly hurt unseen F1 (`96.78% → 96.55%`) due to well-converged head + unlabeled synthetic PII in `train` |
| **Classifier bias edit** | **Negative result (rejected)** | Best shift on the `train` probe lost F1 and character recall on dev |
| **Weight-space programming** | **Not achieved** | No hand-written change to the network's weights improved it; the name was dropped |
| **Net accuracy above `ettin-17m`** | **Not claimed** | Under the same decoder every compressed package is at or below the reference; detection ability comes from `ettin-17m`'s pretrained + fine-tuned `4.00M` backbone |

Published on Hugging Face Hub at [`nmilian/tiny-pii-redactor-7m`](https://huggingface.co/nmilian/tiny-pii-redactor-7m).
