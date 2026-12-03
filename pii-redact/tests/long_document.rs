//! Regression tests for inputs longer than one model window (1,024 tokens).
//!
//! The first release shipped `tokenizer.json` files that still carried upstream's
//! `truncation: max_length=1024`. `encode()` silently dropped everything past that point,
//! the chunking path in `decode.rs` was never reached, and the tail of a long document was
//! returned unredacted with exit code 0.
//!
//! Its chunk planner also had a hole: after a single word longer than the whole window (a
//! long hex or base64 string), the next 16 words were assigned to no chunk and came back
//! unredacted.

use std::path::{Path, PathBuf};
use std::process::Command;

const EMAIL: &str = "alex.murphy@corp.org";
const PHONE: &str = "+1-415-892-3310";
const SSN: &str = "987-65-4321";
const CARD: &str = "4901 2378 4567 1238";
const IPV4: &str = "192.168.1.42";
const USER: &str = "jsmith42";

fn flagship_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../dist/model")
}

/// ~22k characters (~4.5k tokens): PII sentences spread evenly through neutral filler,
/// so most of them sit well past the first 1,024 tokens.
fn long_document() -> (String, [usize; 3]) {
    let filler = "The quarterly review covered logistics, staffing levels, vendor contracts \
                  and the maintenance schedule for the regional depots in considerable detail. ";
    let pii = [
        format!("Contact Alex Murphy at {EMAIL} or {PHONE}. "),
        format!("Her SSN is {SSN} and card {CARD}. "),
        format!("Server IP {IPV4} belongs to user {USER}. "),
    ];
    let mut text = String::new();
    let mut counts = [0usize; 3];
    let mut next = 0usize;
    for i in 0..140 {
        text.push_str(filler);
        if i % 7 == 3 {
            text.push_str(&pii[next % 3]);
            counts[next % 3] += 1;
            next += 1;
        }
    }
    (text, counts)
}

fn redact(model_dir: &Path, text: &str) -> String {
    let input = std::env::temp_dir().join(format!(
        "pii-redact-long-{}-{:?}.txt",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&input, text).expect("write input");
    let out = Command::new(env!("CARGO_BIN_EXE_pii-redact"))
        .arg("--model-dir")
        .arg(model_dir)
        .arg("--file")
        .arg(&input)
        .output()
        .expect("run pii-redact");
    let _ = std::fs::remove_file(&input);
    assert!(
        out.status.success(),
        "pii-redact failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 output")
}

fn assert_fully_redacted(redacted: &str, counts: [usize; 3]) {
    for secret in [EMAIL, PHONE, SSN, CARD, IPV4, USER] {
        assert_eq!(
            redacted.matches(secret).count(),
            0,
            "`{secret}` survived redaction somewhere in the document"
        );
    }
    assert_eq!(redacted.matches("[EMAIL]").count(), counts[0]);
    assert_eq!(redacted.matches("[PHONE_NUMBER]").count(), counts[0]);
    assert_eq!(redacted.matches("[SSN]").count(), counts[1]);
    assert_eq!(redacted.matches("[CREDIT_DEBIT_CARD]").count(), counts[1]);
    assert_eq!(redacted.matches("[IPV4]").count(), counts[2]);
    assert_eq!(redacted.matches("[USER_NAME]").count(), counts[2]);
}

#[test]
fn redacts_pii_past_the_first_window() {
    let (text, counts) = long_document();
    assert!(counts.iter().all(|&c| c >= 6), "fixture too small: {counts:?}");
    assert_fully_redacted(&redact(&flagship_dir(), &text), counts);
}

/// The binary must not depend on the package being clean: a tokenizer.json that still
/// asks for truncation (as upstream's does) has to be overridden at load time.
#[test]
fn ignores_truncation_baked_into_tokenizer_json() {
    let src = flagship_dir();
    let dir = std::env::temp_dir().join(format!("pii-redact-trunc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp model dir");
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(f), dir.join(f)).expect("copy model file");
    }
    let raw = std::fs::read_to_string(src.join("tokenizer.json")).expect("read tokenizer.json");
    let mut tok: serde_json::Value = serde_json::from_str(&raw).expect("parse tokenizer.json");
    tok["truncation"] = serde_json::json!({
        "direction": "Right",
        "max_length": 1024,
        "strategy": "LongestFirst",
        "stride": 0
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).expect("write tokenizer.json");

    let (text, counts) = long_document();
    let redacted = redact(&dir, &text);
    let _ = std::fs::remove_dir_all(&dir);
    assert_fully_redacted(&redacted, counts);
}

/// A 9,000-character hex string is one pretoken of several thousand tokens, more than a
/// whole window. The words on both sides of it must still be scored.
#[test]
fn redacts_pii_next_to_a_word_longer_than_the_window() {
    let filler = "The quarterly review covered logistics, staffing levels and vendor contracts in detail. ";
    let blob: String = (0..9000u32)
        .map(|i| char::from_digit(i.wrapping_mul(2_654_435_761) >> 28, 16).unwrap())
        .collect();
    let text = format!(
        "{}Reach Dana Whitfield at {EMAIL} before the review. Attachment digest {blob} \
         Contact Alex Murphy at {EMAIL} or {PHONE}. Her SSN is {SSN}. {}",
        filler.repeat(4),
        filler.repeat(3)
    );
    let out = redact(&flagship_dir(), &text);
    for literal in [EMAIL, PHONE, SSN, "Murphy", "Whitfield"] {
        assert!(!out.contains(literal), "`{literal}` survived next to an oversized word");
    }
    assert_eq!(out.matches("[EMAIL]").count(), 2);
    assert_eq!(out.matches("[PHONE_NUMBER]").count(), 1);
    assert_eq!(out.matches("[SSN]").count(), 1);
}
