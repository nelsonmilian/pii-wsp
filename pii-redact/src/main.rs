mod decode;
mod model;
mod redact;

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::decode::{default_core_pii_set, pretokenize, DetectedSpan, PiiDetector};
use crate::model::ModernBertPiiModel;
use crate::redact::{redact_text, RedactMode};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMode {
    /// Replace spans with typed tags like [EMAIL], [SSN]
    Tag,
    /// Replace with consistent reversible placeholders like <FIRST_NAME_1>
    Indexed,
    /// Replace spans with ***
    Mask,
    /// Replace spans with length-preserving *****
    MaskLen,
    /// Remove PII spans completely
    Remove,
    /// Output full JSON (redacted_text, spans, placeholder_map)
    Json,
}

#[derive(Parser, Debug)]
#[command(
    name = "pii-redact",
    version,
    about = "Sub-10M ModernBERT PII detector & redactor, compressed without training (Candle CPU)"
)]
struct Args {
    /// Input text to redact (if omitted and --file/--batch-jsonl not set, reads stdin)
    #[arg(value_name = "TEXT")]
    text: Option<String>,

    /// Path to model directory containing config.json, model.safetensors, tokenizer.json
    #[arg(short, long, env = "PII_REDACT_MODEL_DIR")]
    model_dir: Option<PathBuf>,

    /// Redaction / output mode
    #[arg(long, value_enum, default_value_t = CliMode::Tag)]
    mode: CliMode,

    /// Read input text from file
    #[arg(short, long)]
    file: Option<PathBuf>,

    /// Write output to file (defaults to stdout)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Detect all 55 Nemotron-PII entity types instead of the 35 Core High-Risk PII types
    #[arg(long)]
    all_entities: bool,

    /// Comma-separated subset of entity labels to redact (e.g. email,ssn,first_name,last_name)
    #[arg(long)]
    entities: Option<String>,

    /// Minimum softmax confidence threshold (0.0-1.0)
    #[arg(long)]
    threshold: Option<f32>,

    /// Maximum token sequence length per chunk
    #[arg(long, default_value_t = 1024)]
    max_length: usize,

    /// Emit reversible placeholder mapping JSON to stderr (useful with --mode indexed)
    #[arg(long)]
    emit_map: bool,

    /// Process JSONL file with {"text": "..."} lines and emit {"spans": [...]} lines (for batch eval/benchmarking)
    #[arg(long)]
    batch_jsonl: Option<PathBuf>,

    /// Print raw logits for input text as JSON (for exact Python-vs-Rust numerical parity verification)
    #[arg(long)]
    dump_logits: bool,

    /// Print the pretokenizer's character spans, one per line (for Python-vs-Rust parity verification)
    #[arg(long)]
    dump_pretokens: bool,

    /// Run CPU latency benchmark (N iterations on input text)
    #[arg(long)]
    benchmark: Option<usize>,

    /// Number of CPU worker threads (defaults to 4 to avoid hyperthread contention on small matmuls; 0 = all logical cores)
    #[arg(short = 'j', long)]
    threads: Option<usize>,
}

#[derive(Deserialize)]
struct BatchIn {
    text: String,
}

#[derive(Serialize)]
struct BatchOut {
    spans: Vec<DetectedSpan>,
    elapsed_ms: f64,
}

fn resolve_model_dir(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p);
    }
    // Check next to executable first, then ./dist/model, then workspace default
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let cand = parent.join("model");
            if cand.join("model.safetensors").exists() {
                return Ok(cand);
            }
        }
    }
    for rel in ["dist/model", "../dist/model", "model"] {
        let p = PathBuf::from(rel);
        if p.join("model.safetensors").exists() {
            return Ok(p);
        }
    }
    anyhow::bail!(
        "Could not locate model directory. Pass --model-dir <PATH> or set PII_REDACT_MODEL_DIR."
    )
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Avoid hyperthread contention on small (H=256) GEMMs unless user or RAYON_NUM_THREADS overrides
    let desired_threads = match args.threads {
        Some(0) => None,
        Some(n) => Some(n),
        None => {
            if std::env::var_os("RAYON_NUM_THREADS").is_some() {
                None
            } else {
                let avail = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4);
                Some((avail / 2).clamp(1, 4))
            }
        }
    };
    if let Some(n) = desired_threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    }

    let model_dir = resolve_model_dir(args.model_dir)?;

    let t_load = Instant::now();
    let model = ModernBertPiiModel::load(&model_dir, args.max_length)?;
    let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.json: {e}"))?;
    // A tokenizer.json can carry its own truncation (upstream ettin-17m ships max_length=1024).
    // Left on, encode() silently drops everything past the limit, the chunking in `detect`
    // never runs, and the tail of a long input comes back unredacted. Length is ours to handle.
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow::anyhow!("Failed to disable tokenizer truncation: {e}"))?;
    tokenizer.with_padding(None);
    let detector = PiiDetector::new(model, tokenizer, args.max_length);
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let allowed: Option<HashSet<String>> = if let Some(ref csv) = args.entities {
        Some(
            csv.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
        )
    } else if args.all_entities {
        None
    } else {
        Some(default_core_pii_set())
    };

    // Batch JSONL mode (streaming evaluation & latency profiling)
    if let Some(ref jsonl_path) = args.batch_jsonl {
        let f = File::open(jsonl_path)
            .with_context(|| format!("Failed to open {}", jsonl_path.display()))?;
        let reader = BufReader::new(f);
        let stdout = io::stdout();
        let mut out = io::BufWriter::new(stdout.lock());
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let item: BatchIn = serde_json::from_str(&line)?;
            let t0 = Instant::now();
            let spans = detector.detect(&item.text, allowed.as_ref(), args.threshold)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            serde_json::to_writer(&mut out, &BatchOut { spans, elapsed_ms: ms })?;
            writeln!(out)?;
        }
        out.flush()?;
        return Ok(());
    }

    // Load single input text
    let input_text = if let Some(ref fpath) = args.file {
        std::fs::read_to_string(fpath)
            .with_context(|| format!("Failed to read {}", fpath.display()))?
    } else if let Some(ref txt) = args.text {
        txt.clone()
    } else {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        buf
    };

    if args.dump_pretokens {
        // One `char_start char_end` pair per line (Python str indices).
        let stdout = io::stdout();
        let mut out = io::BufWriter::new(stdout.lock());
        let mut byte_pos = 0usize;
        let mut char_pos = 0usize;
        for (s, e, _) in pretokenize(&input_text) {
            char_pos += input_text[byte_pos..s].chars().count();
            let len = input_text[s..e].chars().count();
            writeln!(out, "{} {}", char_pos, char_pos + len)?;
            char_pos += len;
            byte_pos = e;
        }
        out.flush()?;
        return Ok(());
    }

    if args.dump_logits {
        let words: Vec<&str> = pretokenize(&input_text).into_iter().map(|m| m.2).collect();
        let enc = detector
            .tokenizer
            .encode(words.as_slice(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;
        let logits = detector.model.forward_logits(enc.get_ids())?;
        let dump = serde_json::json!({
            "ids": enc.get_ids(),
            "seq_len": enc.len(),
            "num_labels": detector.model.cfg.num_labels(),
            "logits": logits,
        });
        println!("{}", serde_json::to_string(&dump)?);
        return Ok(());
    }

    if let Some(iters) = args.benchmark {
        // Warmup
        let _ = detector.detect(&input_text, allowed.as_ref(), args.threshold)?;
        let mut times = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            last_spans = detector.detect(&input_text, allowed.as_ref(), args.threshold)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = times.iter().sum::<f64>() / (times.len().max(1) as f64);
        let p50 = times[times.len() / 2];
        let p95 = times[(times.len() * 95 / 100).min(times.len().saturating_sub(1))];
        eprintln!(
            "Model load: {load_ms:.1} ms | Bench ({iters} runs, {} chars, {} spans): mean={mean:.2} ms, p50={p50:.2} ms, p95={p95:.2} ms ({:.1} docs/s)",
            input_text.len(),
            last_spans.len(),
            1000.0 / mean
        );
        return Ok(());
    }

    let spans = detector.detect(&input_text, allowed.as_ref(), args.threshold)?;
    let output_str = match args.mode {
        CliMode::Json => {
            let res = redact_text(&input_text, &spans, RedactMode::Indexed);
            serde_json::to_string_pretty(&res)?
        }
        _ => {
            let rmode = match args.mode {
                CliMode::Tag => RedactMode::Tag,
                CliMode::Indexed => RedactMode::Indexed,
                CliMode::Mask => RedactMode::Mask,
                CliMode::MaskLen => RedactMode::MaskLen,
                CliMode::Remove => RedactMode::Remove,
                CliMode::Json => unreachable!(),
            };
            let res = redact_text(&input_text, &spans, rmode);
            if args.emit_map && !res.placeholder_map.is_empty() {
                eprintln!("{}", serde_json::to_string_pretty(&res.placeholder_map)?);
            }
            res.redacted_text
        }
    };

    if let Some(ref out_path) = args.output {
        std::fs::write(out_path, output_str)
            .with_context(|| format!("Failed to write {}", out_path.display()))?;
    } else {
        print!("{output_str}");
        if !output_str.ends_with('\n') {
            println!();
        }
    }
    Ok(())
}
