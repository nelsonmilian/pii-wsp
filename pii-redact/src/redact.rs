use std::collections::HashMap;

use serde::Serialize;

use crate::decode::DetectedSpan;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RedactMode {
    /// Replace with typed tag e.g. `[EMAIL]`, `[SSN]`
    Tag,
    /// Replace with consistent reversible placeholder e.g. `<FIRST_NAME_1>`
    Indexed,
    /// Replace with fixed mask `***`
    Mask,
    /// Replace with length-matched mask `*****`
    MaskLen,
    /// Delete PII spans completely
    Remove,
}

#[derive(Debug, Clone, Serialize)]
pub struct RedactionResult {
    pub redacted_text: String,
    pub spans: Vec<DetectedSpan>,
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    pub placeholder_map: HashMap<String, String>,
}

pub fn redact_text(text: &str, spans: &[DetectedSpan], mode: RedactMode) -> RedactionResult {
    if spans.is_empty() {
        return RedactionResult {
            redacted_text: text.to_string(),
            spans: Vec::new(),
            placeholder_map: HashMap::new(),
        };
    }

    // Sort spans by start ascending and guard against any overlap
    let mut sorted = spans.to_vec();
    sorted.sort_by_key(|s| (s.start, std::cmp::Reverse(s.end)));
    let mut clean: Vec<DetectedSpan> = Vec::with_capacity(sorted.len());
    for sp in sorted {
        if let Some(prev) = clean.last() {
            if sp.start < prev.end {
                continue;
            }
        }
        clean.push(sp);
    }

    let mut label_counters: HashMap<String, usize> = HashMap::new();
    let mut value_to_placeholder: HashMap<(String, String), String> = HashMap::new();
    let mut placeholder_map: HashMap<String, String> = HashMap::new();

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;

    for sp in &clean {
        if sp.start > cursor {
            out.push_str(&text[cursor..sp.start]);
        }
        let upper = sp.label.to_uppercase();
        let replacement = match mode {
            RedactMode::Tag => format!("[{upper}]"),
            RedactMode::Indexed => {
                let key = (upper.clone(), sp.text.clone());
                if let Some(existing) = value_to_placeholder.get(&key) {
                    existing.clone()
                } else {
                    let cnt = label_counters.entry(upper.clone()).or_insert(0);
                    *cnt += 1;
                    let ph = format!("<{upper}_{cnt}>");
                    value_to_placeholder.insert(key, ph.clone());
                    placeholder_map.insert(ph.clone(), sp.text.clone());
                    ph
                }
            }
            RedactMode::Mask => "***".to_string(),
            RedactMode::MaskLen => "*".repeat(sp.text.chars().count().max(1)),
            RedactMode::Remove => String::new(),
        };
        out.push_str(&replacement);
        cursor = sp.end;
    }
    if cursor < text.len() {
        out.push_str(&text[cursor..]);
    }

    RedactionResult {
        redacted_text: out,
        spans: clean,
        placeholder_map,
    }
}
