#!/usr/bin/env bash
set -euo pipefail

# Rebuilds every shipped package and every published number from the upstream model and
# dataset, in dependency order.
#
# Prerequisites (see README):
#   hf download nvidia/Nemotron-PII --type dataset --local-dir data/nemotron-pii
#   hf download kalyan-ks/ettin-17m-nemotron-pii --local-dir models/ettin-17m
#   a Rust toolchain, and a CUDA GPU for the Python steps (PyTorch, tokenizers, pyarrow)
#
# PYTHON=/path/to/python3 ./scripts/reproduce.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PY="${PYTHON:-python3}"
export PYTHONPATH="$ROOT_DIR"
mkdir -p dist artifacts

step() { printf '\n########## %s ##########\n' "$*"; }

# The verification steps run the binary, so build it first.
step "Build pii-redact"
(cd pii-redact && RUSTFLAGS="-C target-cpu=native" cargo build --release)
cp pii-redact/target/release/pii-redact dist/pii-redact

step "Reference baseline on the dev slice -> artifacts/baseline_dev_unseen.json"
"$PY" wsp/eval_pii.py

step "Vocabulary pruning, token statistics, embedding Pareto sweep -> artifacts/"
"$PY" wsp/compress_analyze.py

step "Classifier and MLP audit (analysis only)"
"$PY" wsp/audit_weights.py

step "BF16 packages -> dist/model-bf16, dist/model-lossless-9m-bf16"
"$PY" wsp/export_wsp_models.py

step "Quantization sweep, then the shipped packages -> dist/model, dist/model-lossless-9m, dist/model-ultra-5mb"
"$PY" wsp/quantize_wsp.py

step "Decoding rule: selection on the train probe, confirmation on dev -> artifacts/decoder_rule.json"
"$PY" wsp/decoder_rule.py

step "Python vs Rust: pretokenizer and spans -> artifacts/rust_parity.json"
"$PY" wsp/verify_rust_parity.py

step "Sealed 20k, shipped packages, plus Rust 1k benchmark -> artifacts/final_quantized_sealed_results.json"
"$PY" wsp/verify_quantized_final.py

step "Sealed 20k, reference and BF16 packages -> artifacts/final_sealed_test_results.json"
"$PY" wsp/final_eval_and_bench.py

step "Sealed 20k, all 55 entity types -> artifacts/final_all55_20k_results.json"
"$PY" wsp/eval_all55_20k.py

step "Long inputs: chunked vs single window -> artifacts/long_doc_eval.json"
"$PY" wsp/eval_long_docs.py

step "Rust tests"
(cd pii-redact && RUSTFLAGS="-C target-cpu=native" cargo test --release)

step "Done"
sha256sum dist/model/model.safetensors dist/model-lossless-9m/model.safetensors dist/model-ultra-5mb/model.safetensors
