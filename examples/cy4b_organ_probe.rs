// Organ probe: drive a CY4B shard lane with an arbitrary prompt.
//
// CY4B_MANIFEST  conversion_manifest.json (default: cy4b/d14b_cy_shards)
// CY4B_TOKENIZER tokenizer.json
// CY4B_SYSTEM    optional system prompt (unset = no system message)
// CY4B_N         max new tokens (default 24)
// CY4B_RAW=1     bypass the chat template and feed the prompt verbatim
//
// Usage: cy4b_organ_probe "PROPOSED ACTION ..."
use bad_apple::ane_core::{AneCore, AneCoreConfig};
use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(
        std::env::var("CY4B_MANIFEST")
            .unwrap_or_else(|_| "/Users/adamclark/cy4b/d14b_cy_shards/conversion_manifest.json".into()),
    );
    let tokenizer = PathBuf::from(
        std::env::var("CY4B_TOKENIZER")
            .unwrap_or_else(|_| "/Users/adamclark/cy4b/d14b_cy_shards/tokenizer.json".into()),
    );
    let mut buckets = std::collections::HashMap::new();
    buckets.insert(512usize, manifest.clone());
    let cfg = AneCoreConfig {
        model_path: manifest,
        tokenizer_path: tokenizer,
        max_context_tokens: 512,
        bucket_paths: buckets,
    };
    let mut core = AneCore::load(&cfg).expect("load");
    let system = std::env::var("CY4B_SYSTEM").ok();
    let prompt = std::env::args().nth(1).unwrap_or_else(|| {
        "PROPOSED ACTION\nname: list_directory\nargs: {\"path\":\"/tmp\"}\npolicy: approve\n\nVERDICT"
            .into()
    });
    let n: usize = std::env::var("CY4B_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let t0 = std::time::Instant::now();
    match core.generate(&prompt, system.as_deref(), n, 512) {
        Ok(text) => println!("RAW={:?}\nLAT={:?}", text, t0.elapsed()),
        Err(e) => println!("ERR={e}"),
    }
}
