use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use anyhow::Result;
use regex::Regex;
use serde::Serialize;
use tokenizers::Tokenizer;

use crate::model::{DecoderConfig, ModernBertPiiModel};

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

/// Pretokenizer shared with `pipeline/eval_pii.py` (`WORD_PUNCT_RE`).
///
/// It is spelled out in Unicode general categories instead of `\w` / `\s`, because those
/// shorthands mean different things in Rust's `regex` and Python's `re`:
/// - a word is a letter, number or underscore, followed by any run of letters, numbers,
///   underscores or combining marks (so a decomposed accent stays inside its word);
/// - any other non-whitespace character is a unit on its own;
/// - whitespace is Unicode White_Space plus U+001C..U+001F, as in Python's `str.isspace`.
fn word_punct_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[\p{L}\p{N}_][\p{L}\p{N}\p{M}_]*|[^\p{L}\p{N}_\s\x{1c}-\x{1f}]")
            .expect("valid regex")
    })
}

/// Split `text` into `(byte_start, byte_end, unit)` pretokens.
pub fn pretokenize(text: &str) -> Vec<(usize, usize, &str)> {
    word_punct_regex()
        .find_iter(text)
        .map(|m| (m.start(), m.end(), m.as_str()))
        .collect()
}

/// Whitespace as Python's `str.isspace` defines it (the harness uses it to merge spans).
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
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
        map[b_idx..end].fill(c_idx);
        c_idx += 1;
    }
    map[text.len()] = c_idx;
    map
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Softmax probability of label `idx`.
fn softmax_prob(logits: &[f32], idx: usize) -> f32 {
    let max_v = logits[argmax(logits)];
    let sum_exp: f32 = logits.iter().map(|&v| (v - max_v).exp()).sum();
    (logits[idx] - max_v).exp() / sum_exp
}

/// Score added when label `cur` follows label `prev` on the next word with no character in
/// between, as a flat `[prev * n + cur]` table; `None` when the rule is off.
///
/// The table is written by hand, not trained. Pieces of one whitespace-free string
/// (`987-65-4321`, `john.smith@example.com`) rarely belong to two entity types, and an entity
/// rarely stops part-way through one, so staying in an entity type earns
/// `glued_same_type_bonus` and switching type costs `glued_type_switch_penalty`. Moving to or
/// from `O` scores 0, and so does every transition across whitespace.
/// Mirrors `glued_transition_scores` in `pipeline/eval_pii.py`.
fn glued_transitions(labels: &[String], cfg: &DecoderConfig) -> Option<Vec<f32>> {
    if cfg.glued_same_type_bonus == 0.0 && cfg.glued_type_switch_penalty == 0.0 {
        return None;
    }
    let types: Vec<Option<&str>> = labels
        .iter()
        .map(|l| l.split_once('-').map(|(_, ent)| ent))
        .collect();
    let n = labels.len();
    let mut trans = vec![0.0f32; n * n];
    for (prev, t_prev) in types.iter().enumerate() {
        for (cur, t_cur) in types.iter().enumerate() {
            if let (Some(a), Some(b)) = (t_prev, t_cur) {
                trans[prev * n + cur] = if a == b {
                    cfg.glued_same_type_bonus
                } else {
                    -cfg.glued_type_switch_penalty
                };
            }
        }
    }
    Some(trans)
}

/// Viterbi: the label sequence maximising the words' logits plus `trans` between neighbours.
fn best_path(emissions: &[&[f32]], trans: &[f32]) -> Vec<usize> {
    let n = emissions[0].len();
    let mut score = emissions[0].to_vec();
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(emissions.len() - 1);
    for e in &emissions[1..] {
        let mut next = vec![f32::NEG_INFINITY; n];
        let mut arg = vec![0usize; n];
        for (prev, row) in trans.chunks_exact(n).enumerate() {
            for cur in 0..n {
                let s = score[prev] + row[cur];
                if s > next[cur] {
                    next[cur] = s;
                    arg[cur] = prev;
                }
            }
        }
        for cur in 0..n {
            next[cur] += e[cur];
        }
        score = next;
        back.push(arg);
    }
    let mut last = argmax(&score);
    let mut path = vec![last];
    for arg in back.iter().rev() {
        last = arg[last];
        path.push(last);
    }
    path.reverse();
    path
}

/// Words of context a chunk keeps on each side of the words it labels.
const CHUNK_MARGIN_WORDS: usize = 16;

/// One window of a long input: run `words[start..end]`, keep the logits of `words[keep_from..keep_to]`.
#[derive(Debug, PartialEq)]
struct Chunk {
    start: usize,
    end: usize,
    keep_from: usize,
    keep_to: usize,
}

/// Split a long input into windows of at most `budget` tokens, given each word's token count.
///
/// The kept ranges tile the input: every word is labelled by exactly one chunk, whatever
/// lengths the chunks end up with, so no word can fall between two chunks. Each chunk
/// re-reads up to `margin` already-labelled words as left context, then takes as many new
/// words as fit and leaves its last `margin` words to the next chunk, which sees them with
/// context on both sides. A word that is longer than the window on its own gets a chunk to
/// itself (the caller truncates it).
fn plan_chunks(tok_count: &[usize], budget: usize, margin: usize) -> Vec<Chunk> {
    let n = tok_count.len();
    let mut chunks = Vec::new();
    let mut covered = 0usize; // words [0, covered) are labelled
    while covered < n {
        let mut used = tok_count[covered];
        let mut start = covered;
        while start > covered.saturating_sub(margin) && used + tok_count[start - 1] <= budget {
            start -= 1;
            used += tok_count[start];
        }
        let mut end = covered + 1;
        while end < n && used + tok_count[end] <= budget {
            used += tok_count[end];
            end += 1;
        }
        // Hold back the last `margin` words only if the next chunk, which starts `margin`
        // words before them, can reach past `end` and so give them more right context.
        let next_start = end.saturating_sub(2 * margin).max(covered + 1);
        let next_reaches_further =
            end < n && tok_count[next_start.min(end)..=end].iter().sum::<usize>() <= budget;
        let keep_to = if next_reaches_further {
            end.saturating_sub(margin).max(covered + 1)
        } else {
            end
        };
        chunks.push(Chunk { start, end, keep_from: covered, keep_to });
        covered = keep_to;
    }
    chunks
}

pub struct PiiDetector {
    pub model: ModernBertPiiModel,
    pub tokenizer: Tokenizer,
    pub max_length: usize,
    glued_transitions: Option<Vec<f32>>,
}

impl PiiDetector {
    pub fn new(model: ModernBertPiiModel, tokenizer: Tokenizer, max_length: usize) -> Self {
        let glued_transitions = model
            .cfg
            .decoder
            .as_ref()
            .and_then(|d| glued_transitions(&model.labels, d));
        Self {
            model,
            tokenizer,
            max_length,
            glued_transitions,
        }
    }

    pub fn detect(
        &self,
        text: &str,
        allowed_entities: Option<&HashSet<String>>,
        confidence_threshold: Option<f32>,
    ) -> Result<Vec<DetectedSpan>> {
        let matches = pretokenize(text);
        if matches.is_empty() {
            return Ok(Vec::new());
        }

        let num_labels = self.model.cfg.num_labels();

        // Encode the whole word list. If it fits in one window, run a single pass; otherwise
        // split it into overlapping word-aligned chunks.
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
            // Words are tokenized independently of their neighbours, so the full encoding
            // gives each word's token count and the chunks can be planned without trial runs.
            let mut tok_count = vec![0usize; matches.len()];
            for w in full_enc.get_word_ids().iter().flatten() {
                tok_count[*w as usize] += 1;
            }
            let budget = self.max_length.saturating_sub(2).max(1); // room for [CLS] and [SEP]
            for chunk in plan_chunks(&tok_count, budget, CHUNK_MARGIN_WORDS) {
                let enc = self
                    .tokenizer
                    .encode(&words[chunk.start..chunk.end], true)
                    .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;
                let ids = if enc.len() <= self.max_length {
                    enc.get_ids().to_vec()
                } else if chunk.end - chunk.start == 1 {
                    // A single word longer than the window: score it on its first pieces.
                    let mut truncated = enc.get_ids()[..self.max_length - 1].to_vec();
                    truncated.push(self.model.cfg.sep_token_id);
                    truncated
                } else {
                    // Truncating here would leave words unscored and return them unredacted.
                    anyhow::bail!(
                        "chunk of {} words encoded to {} tokens, over the {}-token window",
                        chunk.end - chunk.start,
                        enc.len(),
                        self.max_length
                    );
                };
                let logits = self.model.forward_logits(&ids)?;
                Self::accumulate_word_logits(
                    &enc.get_word_ids()[..ids.len()],
                    &logits,
                    num_labels,
                    chunk.start,
                    chunk.keep_from - chunk.start,
                    chunk.keep_to - chunk.start,
                    &mut word_logits,
                );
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

        // Step 0: one label per word. Each word takes its highest-scoring label; words that
        // touch with no character in between are labelled together, by the best path through
        // the run, when the package carries a decoding rule.
        let mut pids: Vec<Option<usize>> = word_logits
            .iter()
            .map(|l| l.as_deref().map(argmax))
            .collect();
        if let Some(trans) = &self.glued_transitions {
            let mut i = 0usize;
            while i < matches.len() {
                let mut j = i;
                if word_logits[i].is_some() {
                    while j + 1 < matches.len()
                        && word_logits[j + 1].is_some()
                        && matches[j + 1].0 == matches[j].1
                    {
                        j += 1;
                    }
                }
                if j > i {
                    let run: Vec<&[f32]> = word_logits[i..=j].iter().flatten().map(Vec::as_slice).collect();
                    for (slot, pid) in pids[i..=j].iter_mut().zip(best_path(&run, trans)) {
                        *slot = Some(pid);
                    }
                }
                i = j + 1;
            }
        }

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
            let (Some(logits), Some(mut pid)) = (word_logits[wi].as_deref(), pids[wi]) else {
                flush(&mut raw_spans, &mut cur_s, &mut cur_e, &mut cur_ent, &mut cur_scores);
                continue;
            };
            let sc = softmax_prob(logits, pid);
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
                if sp.2 == prev.2 && sp.0 >= prev.1 {
                    // Counted in characters, not bytes, to match the Python harness: a
                    // no-break space between two name parts is one character, two bytes.
                    let mut gap = text[prev.1..sp.0].chars();
                    let mergeable = match (gap.next(), gap.next()) {
                        (None, _) => true,
                        (Some(c), None) => is_space(c),
                        _ => false,
                    };
                    if mergeable {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn labels() -> Vec<String> {
        ["O", "B-ssn", "I-ssn", "B-phone_number"].iter().map(|s| s.to_string()).collect()
    }

    fn rule() -> Vec<f32> {
        let cfg = DecoderConfig { glued_same_type_bonus: 1.5, glued_type_switch_penalty: 4.0 };
        glued_transitions(&labels(), &cfg).unwrap()
    }

    /// Every word is kept by exactly one chunk, chunks fit the window, and a kept word has
    /// its left neighbours in the same chunk whenever they fit.
    fn check_plan(tok_count: &[usize], budget: usize, margin: usize) -> Vec<Chunk> {
        let chunks = plan_chunks(tok_count, budget, margin);
        let mut covered = 0usize;
        for c in &chunks {
            assert_eq!(c.keep_from, covered, "kept ranges must tile the input: {c:?}");
            assert!(c.start <= c.keep_from && c.keep_from < c.keep_to && c.keep_to <= c.end, "{c:?}");
            let tokens: usize = tok_count[c.start..c.end].iter().sum();
            assert!(tokens <= budget || c.end - c.start == 1, "chunk over budget: {c:?}");
            covered = c.keep_to;
        }
        assert_eq!(covered, tok_count.len(), "every word must be kept by some chunk");
        chunks
    }

    #[test]
    fn chunks_tile_an_ordinary_long_input() {
        let chunks = check_plan(&[1; 100], 40, 4);
        assert_eq!(chunks[0], Chunk { start: 0, end: 40, keep_from: 0, keep_to: 36 });
        assert_eq!(chunks[1], Chunk { start: 32, end: 72, keep_from: 36, keep_to: 68 });
        assert_eq!(chunks[2], Chunk { start: 64, end: 100, keep_from: 68, keep_to: 100 });
    }

    #[test]
    fn chunks_tile_around_a_word_longer_than_the_window() {
        // The first release's planner skipped the 16 words after such a word.
        let mut tok_count = vec![1usize; 60];
        tok_count[30] = 500;
        let chunks = check_plan(&tok_count, 40, 4);
        assert!(chunks.contains(&Chunk { start: 30, end: 31, keep_from: 30, keep_to: 31 }));
        // Nothing is held back before the oversized word: no later chunk could add context.
        assert!(chunks.iter().any(|c| c.end == 30 && c.keep_to == 30));
    }

    #[test]
    fn chunks_tile_for_arbitrary_token_counts() {
        // Deterministic pseudo-random counts, with empty and oversized words mixed in.
        let mut x = 0x2545_f491u32;
        for case in 0..200 {
            let n = 1 + (case * 7) % 300;
            let tok_count: Vec<usize> = (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    match x % 20 {
                        0 => 0,
                        1 => 30 + (x as usize >> 8) % 200,
                        _ => 1 + (x as usize >> 8) % 6,
                    }
                })
                .collect();
            for (budget, margin) in [(8, 2), (40, 4), (64, 16), (126, 16)] {
                check_plan(&tok_count, budget, margin);
            }
        }
    }

    #[test]
    fn rule_is_off_when_both_numbers_are_zero() {
        assert!(glued_transitions(&labels(), &DecoderConfig::default()).is_none());
    }

    #[test]
    fn table_rewards_same_type_and_penalises_a_type_switch() {
        let t = rule();
        let at = |prev: usize, cur: usize| t[prev * 4 + cur];
        assert_eq!(at(1, 1), 1.5); // B-ssn -> B-ssn
        assert_eq!(at(1, 2), 1.5); // B-ssn -> I-ssn
        assert_eq!(at(1, 3), -4.0); // ssn -> phone_number
        assert_eq!(at(1, 0), 0.0); // leaving an entity
        assert_eq!(at(0, 1), 0.0); // entering an entity
        assert_eq!(at(0, 0), 0.0);
    }

    #[test]
    fn a_narrow_o_is_pulled_into_the_entity_it_is_glued_to() {
        // "65-" is ssn; "4321" prefers O by 0.2, less than the 1.5 bonus for staying in ssn.
        let run: [&[f32]; 2] = [&[0.0, 3.0, 0.0, 0.0], &[1.0, 0.8, 0.0, 0.0]];
        assert_eq!(best_path(&run, &rule()), vec![1, 1]);
    }

    #[test]
    fn a_confident_o_stays_o() {
        let run: [&[f32]; 2] = [&[0.0, 3.0, 0.0, 0.0], &[5.0, 0.8, 0.0, 0.0]];
        assert_eq!(best_path(&run, &rule()), vec![1, 0]);
    }

    #[test]
    fn a_weak_type_switch_inside_a_run_is_overruled() {
        // The middle piece narrowly prefers phone_number between two confident ssn pieces.
        let run: [&[f32]; 3] = [&[0.0, 4.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 1.3], &[0.0, 4.0, 0.0, 0.0]];
        assert_eq!(best_path(&run, &rule()), vec![1, 1, 1]);
    }
}
