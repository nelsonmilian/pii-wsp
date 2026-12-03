//! The hand-written decoding rule in a package's `config.json` (`decoder`).
//!
//! In `SSN 987-65-4321` the network labels `987-65-` as an SSN and narrowly prefers "not PII"
//! for `4321` (0.54 to 0.45). Labelled word by word, the last four digits come back in clear.
//! The rule labels a whitespace-free run of words together, which closes that gap.

use std::path::{Path, PathBuf};
use std::process::Command;

const INPUT: &str = "Call +1-415-892-3310 or SSN 987-65-4321";

fn flagship_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../dist/model")
}

fn redact(model_dir: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_pii-redact"))
        .arg("--model-dir")
        .arg(model_dir)
        .arg(INPUT)
        .output()
        .expect("run pii-redact");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("utf-8 output").trim_end().to_string()
}

#[test]
fn a_number_split_by_hyphens_is_redacted_whole() {
    assert_eq!(redact(&flagship_dir()), "Call [PHONE_NUMBER] or SSN [SSN]");
}

/// A package without the `decoder` key decodes word by word, as the first release did.
#[test]
fn a_package_without_the_rule_decodes_word_by_word() {
    let dir = std::env::temp_dir().join(format!("pii-redact-norule-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp model dir");
    for name in ["model.safetensors", "tokenizer.json"] {
        std::fs::copy(flagship_dir().join(name), dir.join(name)).expect("copy model file");
    }
    let cfg = std::fs::read_to_string(flagship_dir().join("config.json")).expect("read config");
    let mut cfg: serde_json::Value = serde_json::from_str(&cfg).expect("parse config");
    assert!(cfg.as_object_mut().expect("config object").remove("decoder").is_some());
    std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");

    let out = redact(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(out, "Call [PHONE_NUMBER] or SSN [SSN]4321");
}
