use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use anyhow::Result;
use regex::Regex;
use serde::Serialize;
use tokenizers::Tokenizer;

use crate::model::ModernBertPiiModel;

pub const CORE_PII_ENTITIES: &[&str] = &[
    // Names
    "first_name",
    "last_name",
    // Emails
    "email",
    // Phones
    "phone_number",
    "fax_number",
    // Addresses & DOB
    "street_address",
    "postcode",
    "coordinate",
    "date_of_birth",
    // IDs, SSNs & PHI/Device IDs
    "ssn",
    "national_id",
    "tax_id",
    "medical_record_number",
    "health_plan_beneficiary_number",
    "certificate_license_number",
    "employee_id",
    "customer_id",
    "license_plate",
    "vehicle_identifier",
    "device_identifier",
    "biometric_identifier",
    "unique_id",
    // Financial
    "credit_debit_card",
    "cvv",
    "account_number",
    "bank_routing_number",
    "swift_bic",
    // Credentials & IPs
    "password",
    "pin",
    "api_key",
    "http_cookie",
    "user_name",
    "ipv4",
    "ipv6",
    "mac_address",
];

pub fn default_core_pii_set() -> HashSet<String> {
    CORE_PII_ENTITIES.iter().map(|s| s.to_string()).collect()
}

fn word_punct_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\w+|[^\w\s]").expect("valid regex"))
}

#[derive(Debug, Clone, Serialize)]
pub struct DetectedSpan {
    /// Byte start offset in UTF-8 input string
    pub start: usize,
    /// Byte end offset in UTF-8 input string
    pub end: usize,
    /// Character (Unicode scalar) start offset (matches Python str indices)
    pub char_start: usize,
    /// Character (Unicode scalar) end offset (matches Python str indices)
    pub char_end: usize,
    pub label: String,
    pub text: String,
    pub score: f32,
}

fn byte_to_char_map(text: &str) -> Vec<usize> {
    let mut map = vec![0usize; text.len() + 1];
    let mut c_idx = 0usize;
    for (b_idx, ch) in text.char_indices() {
        let end = b_idx + ch.len_utf8();
        for b in b_idx..end {
            map[b] = c_idx;
        }
        c_idx += 1;
    }
    map[text.len()] = c_idx;
    map
}

fn softmax_argmax(logits: &[f32]) -> (usize, f32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut max_i = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            max_i = i;
        }
    }
    let mut sum_exp = 0.0f32;
    for &v in logits {
        sum_exp += (v - max_v).exp();
    }
    (max_i, 1.0 / sum_exp)
}

pub struct PiiDetector {
    pub model: ModernBertPiiModel,
    pub tokenizer: Tokenizer,
    pub max_length: usize,
}

impl PiiDetector {
    pub fn new(model: ModernBertPiiModel, tokenizer: Tokenizer, max_length: usize) -> Self {
        Self {
            model,
            tokenizer,
            max_length,
        }
    }

    pub fn detect(
        &self,
        text: &str,
        allowed_entities: Option<&HashSet<String>>,
        confidence_threshold: Option<f32>,
    ) -> Result<Vec<DetectedSpan>> {
        let re = word_punct_regex();
        let matches: Vec<(usize, usize, &str)> = re
            .find_iter(text)
            .map(|m| (m.start(), m.end(), m.as_str()))
            .collect();
        if matches.is_empty() {
            return Ok(Vec::new());
        }

        let num_labels = self.model.cfg.num_labels();
        let max_words_budget = self.max_length.saturating_sub(2);

        // Encode entire word list; if token length <= max_length, run single fast pass.
        // For very long documents (> max_length tokens), chunk cleanly on word boundaries with overlap.
        let words: Vec<&str> = matches.iter().map(|m| m.2).collect();
        let full_enc = self
            .tokenizer
            .encode(words.as_slice(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;

        let mut word_logits: Vec<Option<Vec<f32>>> = vec![None; matches.len()];

        if full_enc.len() <= self.max_length {
            let logits = self.model.forward_logits(full_enc.get_ids())?;
            Self::accumulate_word_logits(
                full_enc.get_word_ids(),
                &logits,
                num_labels,
                0,
                0,
                matches.len(),
                &mut word_logits,
            );
        } else {
            // Sliding word-window chunking with overlap (64 words) for arbitrarily long texts
            let stride_words = (max_words_budget / 2).max(64);
            let mut w_start = 0usize;
            while w_start < matches.len() {
                // Grow chunk end until tokenized length approaches max_length
                let mut w_end = (w_start + stride_words * 2).min(matches.len());
                let enc = loop {
                    let e = self
                        .tokenizer
                        .encode(&words[w_start..w_end], true)
                        .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;
                    if e.len() <= self.max_length || w_end <= w_start + 1 {
                        break e;
                    }
                    // Shrink proportionally
                    let excess_ratio = self.max_length as f64 / e.len() as f64;
                    let next_len = (((w_end - w_start) as f64 * excess_ratio * 0.92) as usize).max(1);
                    w_end = (w_start + next_len).min(w_end - 1);
                };

                let ids = if enc.len() > self.max_length {
                    let mut truncated = enc.get_ids()[..self.max_length - 1].to_vec();
                    truncated.push(self.model.cfg.sep_token_id);
                    truncated
                } else {
                    enc.get_ids().to_vec()
                };
                let wids = &enc.get_word_ids()[..ids.len().min(enc.len())];
                let logits = self.model.forward_logits(&ids)?;

                // Keep central non-overlapping region for highest context quality
                let keep_from = if w_start == 0 { 0 } else { (w_end - w_start).min(32) / 2 };
                let keep_to = if w_end == matches.len() {
                    w_end - w_start
                } else {
                    (w_end - w_start).saturating_sub((w_end - w_start).min(32) / 2)
                };
                Self::accumulate_word_logits(
                    wids,
                    &logits,
                    num_labels,
                    w_start,
                    keep_from,
                    keep_to.max(keep_from + 1),
                    &mut word_logits,
                );
                if w_end >= matches.len() {
                    break;
                }
                let advance = ((w_end - w_start).saturating_sub(32)).max(1);
                w_start += advance;
            }
        }

        self.decode_from_word_logits(text, &matches, &word_logits, allowed_entities, confidence_threshold)
    }

    fn accumulate_word_logits(
        word_ids: &[Option<u32>],
        logits: &[f32],
        num_labels: usize,
        word_offset: usize,
        keep_from: usize,
        keep_to: usize,
        dest: &mut [Option<Vec<f32>>],
    ) {
        let mut by_word: HashMap<usize, Vec<usize>> = HashMap::new();
        for (ti, wid_opt) in word_ids.iter().enumerate() {
            if let Some(w) = wid_opt {
                let wu = *w as usize;
                if wu >= keep_from && wu < keep_to {
                    by_word.entry(wu).or_default().push(ti);
                }
            }
        }
        for (wu, tidxs) in by_word {
            let mut mean = vec![0.0f32; num_labels];
            let inv = 1.0 / (tidxs.len() as f32);
            for ti in tidxs {
                let row = &logits[ti * num_labels..(ti + 1) * num_labels];
                for c in 0..num_labels {
                    mean[c] += row[c] * inv;
                }
            }
            dest[word_offset + wu] = Some(mean);
        }
    }

    fn decode_from_word_logits(
        &self,
        text: &str,
        matches: &[(usize, usize, &str)],
        word_logits: &[Option<Vec<f32>>],
        allowed_entities: Option<&HashSet<String>>,
        confidence_threshold: Option<f32>,
    ) -> Result<Vec<DetectedSpan>> {
        let labels = &self.model.labels;
        let o_id = self.model.o_label_id;
        let b2c = byte_to_char_map(text);

        // Step 1: word-level BIO decode
        let mut raw_spans: Vec<(usize, usize, String, f32)> = Vec::new();
        let mut cur_s: Option<usize> = None;
        let mut cur_e: Option<usize> = None;
        let mut cur_ent: Option<String> = None;
        let mut cur_scores: Vec<f32> = Vec::new();

        let flush = |raw_spans: &mut Vec<(usize, usize, String, f32)>,
                     cur_s: &mut Option<usize>,
                     cur_e: &mut Option<usize>,
                     cur_ent: &mut Option<String>,
                     cur_scores: &mut Vec<f32>| {
            if let (Some(s0), Some(e0), Some(ent)) = (*cur_s, *cur_e, cur_ent.take()) {
                let slice = &text[s0..e0];
                let trimmed = slice.trim();
                if !trimmed.is_empty() {
                    let lead = slice.len() - slice.trim_start().len();
                    let s = s0 + lead;
                    let e = s + trimmed.len();
                    let avg = cur_scores.iter().sum::<f32>() / (cur_scores.len().max(1) as f32);
                    raw_spans.push((s, e, ent, avg));
                }
            }
            *cur_s = None;
            *cur_e = None;
            *cur_ent = None;
            cur_scores.clear();
        };

        for (wi, &(ws, we, _)) in matches.iter().enumerate() {
            let Some(ref logits) = word_logits[wi] else {
                flush(&mut raw_spans, &mut cur_s, &mut cur_e, &mut cur_ent, &mut cur_scores);
                continue;
            };
            let (mut pid, sc) = softmax_argmax(logits);
            if let Some(th) = confidence_threshold {
                if pid != o_id && sc < th {
                    pid = o_id;
                }
            }
            let lbl = &labels[pid];
            if lbl == "O" {
                flush(&mut raw_spans, &mut cur_s, &mut cur_e, &mut cur_ent, &mut cur_scores);
                continue;
            }
            let Some((prefix, ent)) = lbl.split_once('-') else {
                flush(&mut raw_spans, &mut cur_s, &mut cur_e, &mut cur_ent, &mut cur_scores);
                continue;
            };
            if let Some(allow) = allowed_entities {
                if !allow.contains(ent) {
                    flush(&mut raw_spans, &mut cur_s, &mut cur_e, &mut cur_ent, &mut cur_scores);
                    continue;
                }
            }

            if cur_ent.as_deref() == Some(ent) {
                if let Some(ce) = cur_e {
                    if prefix == "I" || ws <= ce {
                        cur_e = Some(ce.max(we));
                        cur_scores.push(sc);
                        continue;
                    }
                }
            }
            flush(&mut raw_spans, &mut cur_s, &mut cur_e, &mut cur_ent, &mut cur_scores);
            cur_s = Some(ws);
            cur_e = Some(we);
            cur_ent = Some(ent.to_string());
            cur_scores.push(sc);
        }
        flush(&mut raw_spans, &mut cur_s, &mut cur_e, &mut cur_ent, &mut cur_scores);

        // Step 2: Merge adjacent same-label spans separated by <= 1 whitespace char
        let mut merged: Vec<(usize, usize, String, f32)> = Vec::with_capacity(raw_spans.len());
        for sp in raw_spans {
            if let Some(prev) = merged.last_mut() {
                if sp.2 == prev.2 && sp.0 <= prev.1 + 1 {
                    let gap = &text[prev.1..sp.0];
                    if gap.is_empty() || gap.chars().all(|c| c.is_whitespace()) {
                        prev.1 = prev.1.max(sp.1);
                        prev.3 = prev.3.max(sp.3);
                        continue;
                    }
                }
            }
            merged.push(sp);
        }

        Ok(merged
            .into_iter()
            .map(|(s, e, label, score)| DetectedSpan {
                start: s,
                end: e,
                char_start: b2c[s],
                char_end: b2c[e],
                label,
                text: text[s..e].to_string(),
                score,
            })
            .collect())
    }
}
