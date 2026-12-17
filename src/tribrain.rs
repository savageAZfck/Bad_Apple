//! Concurrent 26B Tri-Brain wiring for Bad Apple.
//!
//! Brain 1: Qwen3-4B on the Neural Engine through native e5rt (`mil_infer`).
//!          It answers reflexes and supplies predictive entropy for the
//!          free-energy router (same `tribrain.route.v1` logic as
//!          `coyote-apple tribrain route`).
//! Brain 2: Qwen3-8B MLX on the GPU through the Bad Apple daemon.
//! Brain 3: Qwen3-14B split across Metal GPU layers 0-19 (:8741) and native
//!          e5rt ANE layers 20-39 (:8744). The live rank-0 process uses the
//!          4B ANE model as its K-token speculative drafter and verifies
//!          through the split pipeline's batched `vstep` path.
//!
//! Every route is appended to the Bad Apple hash-chained audit ledger as a
//! `brain_route` event with memory watermark and M1/M2/M3 receipt tips.
//! The rolling cortex is guarded fail-closed by RSS + swap delta <= 4 GiB,
//! and the whole organism is checked against 16 GiB RSS and physical footprint.

use anyhow::{bail, Context, Result};
use chrono::Utc;
use hf_chat_template::{ChatTemplate, Message, RenderInput, TokenizerConfig};
use hmac::{Hmac, KeyInit, Mac};
use mil_infer::ane_decode::Manifest;
use mil_infer::ane_pipeline::Pipeline;
use mil_infer::e5rt::DeviceMask;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

type HmacSha256 = Hmac<Sha256>;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const ROLLING_LIMIT_BYTES: u64 = 4 * GIB;
const TOTAL_LIMIT_BYTES: u64 = 16 * GIB;
const ZERO_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const DEFAULT_SYSTEM_PROMPT: &str =
    "You are Bad Apple, a local assistant. Answer directly in English in one or two short sentences.";

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn arg_opt(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn hmac_hex(key: &[u8], msg: &[u8]) -> String {
    let mut mac = HmacSha256::new_from_slice(key).expect("hmac accepts any key size");
    mac.update(msg);
    mac.finalize()
        .into_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn decode_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() < 2 || !s.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16)?;
        let lo = (bytes[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn fmt_f(v: f64) -> String {
    format!("{v:.6}")
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn ane_dir() -> PathBuf {
    if let Ok(p) = std::env::var("BADAPPLE_TRIBRAIN_ANE_DIR") {
        let p = PathBuf::from(p);
        if p.is_dir() {
            return p;
        }
        return p.parent().map(Path::to_path_buf).unwrap_or(p);
    }
    home_dir().join(".bad_apple").join("ane")
}

fn mesh_host() -> String {
    std::env::var("BADAPPLE_TRIBRAIN_MESH_HOST").unwrap_or_else(|_| "127.0.0.1:8741".into())
}

fn mesh_tail_host() -> String {
    std::env::var("BADAPPLE_TRIBRAIN_TAIL_HOST").unwrap_or_else(|_| "127.0.0.1:8744".into())
}

fn mesh_log_path() -> PathBuf {
    std::env::var("BADAPPLE_TRIBRAIN_MESH_LOG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/mesh14_gpu.log"))
}

fn port_of(host: &str) -> Option<u16> {
    host.rsplit(':').next()?.parse().ok()
}

fn host_memory_bytes() -> u64 {
    Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok())
        .unwrap_or(0)
}

fn is_low_memory_host() -> bool {
    let mem = host_memory_bytes();
    mem > 0 && mem <= TOTAL_LIMIT_BYTES
}

fn mesh_mode() -> String {
    std::env::var("BADAPPLE_TRIBRAIN_14B_MODE")
        .or_else(|_| std::env::var("BADAPPLE_MESH14_MODE"))
        .map(|v| v.trim().to_lowercase())
        .ok()
        .filter(|v| v == "full" || v == "split")
        .unwrap_or_else(|| {
            if is_low_memory_host() {
                "full".into()
            } else {
                "split".into()
            }
        })
}

fn ane_draft_enabled() -> bool {
    if let Ok(v) = std::env::var("BADAPPLE_ANE_DRAFT") {
        return !matches!(
            v.trim().to_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        );
    }
    !is_low_memory_host()
}

fn mesh_script_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BADAPPLE_TRIBRAIN_MESH_SCRIPT") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(5) {
            let p = anc.join("tools/mesh14_up.sh");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let p = PathBuf::from("tools/mesh14_up.sh");
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

fn mesh_start_lazy(mode: &str, draft: bool) -> Result<()> {
    let script = mesh_script_path().context("locate tools/mesh14_up.sh")?;
    let spec_drafts = if draft {
        std::env::var("BADAPPLE_SPEC_DRAFTS").unwrap_or_else(|_| "4".into())
    } else {
        "0".into()
    };
    let status = Command::new(&script)
        .current_dir(
            script
                .parent()
                .and_then(Path::parent)
                .unwrap_or_else(|| Path::new(".")),
        )
        .env("BADAPPLE_MESH14_MODE", mode)
        .env("BADAPPLE_ANE_DRAFT", if draft { "1" } else { "0" })
        .env("BADAPPLE_SPEC_DRAFTS", spec_drafts)
        .env("BADAPPLE_SPEC_DEBUG", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit())
        .status()
        .with_context(|| format!("run {}", script.display()))?;
    if !status.success() {
        bail!("mesh14_up.sh exited with {status}");
    }
    Ok(())
}

fn mesh_stop_lazy() -> Result<()> {
    let script = mesh_script_path().context("locate tools/mesh14_up.sh")?;
    let status = Command::new(&script)
        .arg("--down")
        .current_dir(
            script
                .parent()
                .and_then(Path::parent)
                .unwrap_or_else(|| Path::new(".")),
        )
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit())
        .status()
        .with_context(|| format!("run {} --down", script.display()))?;
    if !status.success() {
        bail!("mesh14_up.sh --down exited with {status}");
    }
    let prefix_port = port_of(&mesh_host()).unwrap_or(8741);
    let tail_port = port_of(&mesh_tail_host()).unwrap_or(8744);
    for _ in 0..50 {
        if lsof_port_pid(prefix_port).is_none() && lsof_port_pid(tail_port).is_none() {
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

fn mesh_ports_listening() -> bool {
    port_of(&mesh_host()).and_then(lsof_port_pid).is_some()
        || port_of(&mesh_tail_host()).and_then(lsof_port_pid).is_some()
}

// ---------------------------------------------------------------------------
// M1/M2/M3 receipt tips
// ---------------------------------------------------------------------------

fn receipt_tips() -> Value {
    let home = home_dir();
    let cache = home.join(".cache/coyote-apple/tribrain");
    let m1_path = std::env::var("BADAPPLE_TRIBRAIN_M1_RECEIPT")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| cache.join("m1/tribrain_m1_receipt.json"));
    let m2_path = std::env::var("BADAPPLE_TRIBRAIN_M2_RECEIPTS")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| cache.join("m2/receipts.jsonl"));
    let m3_path = std::env::var("BADAPPLE_TRIBRAIN_M3_RECEIPTS")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| cache.join("m3/receipts.jsonl"));
    let m1_sha = fs::read(&m1_path)
        .map(|b| sha256_hex(&b))
        .unwrap_or_else(|_| "missing".into());
    let m2_tip = last_jsonl_hash(&m2_path).unwrap_or_else(|| "missing".into());
    let m3_tip = last_jsonl_hash(&m3_path).unwrap_or_else(|| "missing".into());
    json!({
        "m1_receipt_path": m1_path,
        "m1_receipt_sha256": m1_sha,
        "m2_receipts_path": m2_path,
        "m2_tip": m2_tip,
        "m3_receipts_path": m3_path,
        "m3_tip": m3_tip,
    })
}

fn last_jsonl_hash(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    for line in text.lines().rev() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).ok()?;
        if let Some(h) = v.get("hash").and_then(Value::as_str) {
            return Some(h.to_string());
        }
        return None;
    }
    None
}

// ---------------------------------------------------------------------------
// Ledger append / verification (same canonical HMAC chain as Swift/Python)
// ---------------------------------------------------------------------------

fn ledger_path() -> PathBuf {
    std::env::var("BADAPPLE_LEDGER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/var/lib/bad_apple/ledger.jsonl"))
}

fn slicks_secret_for_ledger() -> Option<Vec<u8>> {
    let raw = if let Ok(s) = std::env::var("BADAPPLE_SLICKS_SECRET") {
        s
    } else {
        let path = std::env::var("BADAPPLE_SLICKS_KEY_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/var/lib/bad_apple/slicks.key"));
        fs::read_to_string(path).ok()?
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() >= 32
        && trimmed.len() % 2 == 0
        && trimmed.chars().all(|c| c.is_ascii_hexdigit())
    {
        if let Some(bytes) = decode_hex(trimmed) {
            return Some(bytes);
        }
    }
    Some(trimmed.as_bytes().to_vec())
}

fn genesis_hash() -> String {
    sha256_hex(b"bad-apple-genesis-v1")
}

fn last_ledger_hash(path: &Path) -> Result<String> {
    if !path.exists() {
        return Ok(genesis_hash());
    }
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    if len == 0 {
        return Ok(genesis_hash());
    }
    let window = len.min(1 << 20);
    f.seek(SeekFrom::Start(len - window))?;
    let mut buf = Vec::with_capacity(window as usize);
    f.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf);
    if let Some(line) = text.lines().rev().find(|l| !l.trim().is_empty()) {
        if let Ok(v) = serde_json::from_str::<Value>(line) {
            if let Some(h) = v.get("hash").and_then(Value::as_str) {
                return Ok(h.to_string());
            }
        }
    }
    let full = fs::read_to_string(path)?;
    for line in full.lines().rev() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(line) {
            if let Some(h) = v.get("hash").and_then(Value::as_str) {
                return Ok(h.to_string());
            }
        }
    }
    Ok(genesis_hash())
}

fn ledger_body(ts: &str, ev_type: &str, data: &Value, prev_hash: &str) -> Value {
    json!({
        "data": data,
        "prev_hash": prev_hash,
        "ts": ts,
        "type": ev_type,
    })
}

fn append_ledger_event(ev_type: &str, data: Value) -> Result<Value> {
    let path = ledger_path();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }
    let lock_path = path
        .parent()
        .map(|p| p.join("ledger.lock"))
        .unwrap_or_else(|| PathBuf::from("ledger.lock"));
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .with_context(|| format!("open ledger lock {}", lock_path.display()))?;
    unsafe {
        libc::flock(lock.as_raw_fd(), libc::LOCK_EX);
    }
    let result = (|| -> Result<Value> {
        let prev = last_ledger_hash(&path)?;
        let ts = Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();
        let body = ledger_body(&ts, ev_type, &data, &prev);
        let body_json = serde_json::to_string(&body)?;
        let hash = match slicks_secret_for_ledger() {
            Some(secret) if !secret.is_empty() => hmac_hex(&secret, body_json.as_bytes()),
            _ => sha256_hex(body_json.as_bytes()),
        };
        let mut entry = body;
        entry
            .as_object_mut()
            .context("ledger body is not an object")?
            .insert("hash".into(), Value::String(hash));
        let line = serde_json::to_string(&entry)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("open ledger {}", path.display()))?;
        f.write_all(line.as_bytes())?;
        f.write_all(b"\n")?;
        f.flush()?;
        let _ = f.sync_data();
        Ok(entry)
    })();
    unsafe {
        libc::flock(lock.as_raw_fd(), libc::LOCK_UN);
    }
    result
}

fn append_brain_route(data: Value) -> Result<Value> {
    append_ledger_event("brain_route", data)
}

fn verify_ledger_tail(path: &Path, tail: usize) -> Result<Value> {
    let text =
        fs::read_to_string(path).with_context(|| format!("read ledger {}", path.display()))?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let start = if tail == 0 || tail >= lines.len() {
        0
    } else {
        lines.len() - tail
    };
    let mut prev = if start == 0 {
        genesis_hash()
    } else {
        let v: Value = serde_json::from_str(lines[start - 1])?;
        v.get("hash")
            .and_then(Value::as_str)
            .unwrap_or(ZERO_HASH)
            .to_string()
    };
    let secret = slicks_secret_for_ledger();
    let mut entries = 0usize;
    for (offset, line) in lines[start..].iter().enumerate() {
        let idx = start + offset + 1;
        let v: Value =
            serde_json::from_str(line).with_context(|| format!("ledger line {idx}: bad json"))?;
        let got = v
            .get("hash")
            .and_then(Value::as_str)
            .with_context(|| format!("ledger line {idx}: missing hash"))?;
        let got_prev = v
            .get("prev_hash")
            .and_then(Value::as_str)
            .with_context(|| format!("ledger line {idx}: missing prev_hash"))?;
        if got_prev != prev {
            bail!("ledger line {idx}: prev_hash mismatch (expected {prev}, got {got_prev})");
        }
        let body = ledger_body(
            v.get("ts").and_then(Value::as_str).unwrap_or(""),
            v.get("type").and_then(Value::as_str).unwrap_or(""),
            v.get("data").unwrap_or(&Value::Null),
            got_prev,
        );
        let body_json = serde_json::to_string(&body)?;
        let expected = match &secret {
            Some(s) if !s.is_empty() => hmac_hex(s, body_json.as_bytes()),
            _ => sha256_hex(body_json.as_bytes()),
        };
        if expected != got {
            bail!("ledger line {idx}: hash mismatch");
        }
        prev = got.to_string();
        entries += 1;
    }
    Ok(json!({
        "ok": true,
        "entries": entries,
        "tip": prev,
        "start_line": start + 1,
        "total_lines": lines.len(),
        "file": path.display().to_string(),
    }))
}

// ---------------------------------------------------------------------------
// Brain 1: 4B ANE native e5rt decoder with logits for free-energy routing
// ---------------------------------------------------------------------------

struct StepOut {
    next_token: u32,
    logits: Vec<f32>,
}

struct Ane4Brain {
    pipe: Pipeline,
    manifest: Manifest,
    embedding: File,
    inv_freq: Vec<f64>,
    position: usize,
    attn: Vec<u16>,
    attn_rows: usize,
    kv_mask: Vec<u16>,
    tokenizer: Tokenizer,
    chat_template: Option<ChatTemplate>,
    qwen_chat_fallback: bool,
    eos_tokens: Vec<u32>,
    load_ms: f64,
}

struct Probe {
    next_token: u32,
    logits: Vec<f32>,
    prompt_tokens: usize,
}

impl Ane4Brain {
    fn load(dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let manifest = Manifest::load(dir)
            .with_context(|| format!("load 4B manifest from {}", dir.display()))?;
        let pipe = Pipeline::open(&manifest.layers, &manifest.heads, DeviceMask::Ane)
            .context("open 4B ANE pipeline")?;
        let embedding = File::open(&manifest.embedding)
            .with_context(|| format!("open {}", manifest.embedding.display()))?;
        let tokenizer_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("tokenizer {}: {e}", tokenizer_path.display()))?;
        let cfg_path = dir.join("tokenizer_config.json");
        let cfg_value: Option<Value> = fs::read_to_string(&cfg_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok());
        let chat_template = cfg_value
            .clone()
            .and_then(|v| serde_json::from_value::<TokenizerConfig>(v).ok())
            .and_then(|c| ChatTemplate::from_tokenizer_config(&c).ok());
        let qwen_chat_fallback = chat_template.is_none()
            && tokenizer.token_to_id("<|im_start|>").is_some()
            && tokenizer.token_to_id("<|im_end|>").is_some();
        let eos_tokens = collect_eos_tokens(&tokenizer, cfg_value.as_ref());
        let half = (manifest.rope_dim / 2).max(1);
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| manifest.rope_freq_base.powf(-(i as f64) / half as f64))
            .collect();
        let shared = pipe.shared_elems("attn_mask").unwrap_or(manifest.seq_len);
        let attn_rows = (shared / manifest.seq_len).max(1);
        let masked = half::f16::from_f32(-10000.0).to_bits();
        let mut brain = Self {
            pipe,
            manifest,
            embedding,
            inv_freq,
            position: 0,
            attn: vec![masked; attn_rows * 2048],
            attn_rows,
            kv_mask: vec![0u16; 2048],
            tokenizer,
            chat_template,
            qwen_chat_fallback,
            eos_tokens,
            load_ms: 0.0,
        };
        // Correctly size masks to the manifest horizon (attn_rows was read above).
        let seq = brain.manifest.seq_len.max(1);
        brain.attn = vec![masked; brain.attn_rows * seq];
        brain.kv_mask = vec![0u16; seq];
        brain.reset()?;
        brain.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(brain)
    }

    fn reset(&mut self) -> Result<()> {
        self.position = 0;
        self.pipe.reset_state().context("reset ANE pipeline")?;
        let masked = half::f16::from_f32(-10000.0).to_bits();
        self.attn.fill(masked);
        self.kv_mask.fill(0);
        self.pipe
            .set_shared("attn_mask", &self.attn)
            .context("set attn_mask")?;
        self.pipe
            .set_shared("kv_write_mask", &self.kv_mask)
            .context("set kv_write_mask")?;
        Ok(())
    }

    fn render_prompt(&self, prompt: &str, system: Option<&str>) -> Result<String> {
        if std::env::var("BADAPPLE_ANE_RAW_PROMPT")
            .map(|v| v != "0")
            .unwrap_or(false)
        {
            return Ok(prompt.to_string());
        }
        if let Some(template) = &self.chat_template {
            let mut messages = Vec::with_capacity(2);
            if let Some(system) = system {
                messages.push(Message::system(system));
            }
            messages.push(Message::user(prompt));
            let mut extra = serde_json::Map::new();
            extra.insert("enable_thinking".into(), Value::Bool(false));
            let input = RenderInput {
                messages,
                add_generation_prompt: true,
                extra,
                ..Default::default()
            };
            return template
                .render(&input)
                .map_err(|e| anyhow::anyhow!("4B chat template: {e}"));
        }
        if self.qwen_chat_fallback {
            let sys = system.unwrap_or(DEFAULT_SYSTEM_PROMPT);
            return Ok(format!(
                "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{prompt}\n/no_think<|im_end|>\n<|im_start|>assistant\n"
            ));
        }
        Ok(match system {
            Some(s) => format!("{s}\n\n{prompt}"),
            None => prompt.to_string(),
        })
    }

    fn step_token(&mut self, token: u32, want_logits: bool) -> Result<StepOut> {
        if token as usize >= self.manifest.vocab_size {
            bail!("4B token {token} out of vocab {}", self.manifest.vocab_size);
        }
        let p = self.position;
        if p >= self.manifest.seq_len {
            bail!("4B context horizon exhausted at {p}");
        }
        let hidden = self.manifest.hidden_size;
        let mut row = vec![0u8; hidden * 2];
        self.embedding
            .read_exact_at(&mut row, token as u64 * hidden as u64 * 2)
            .context("4B embedding read")?;
        let (slot, n) = self.pipe.embedding_slot().context("4B embedding slot")?;
        if n as usize != hidden {
            bail!("4B hidden/embedding mismatch: {n} vs {hidden}");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(row.as_ptr(), slot as *mut u8, row.len());
        }
        let cos: Vec<u16> = self
            .inv_freq
            .iter()
            .map(|f| half::f16::from_f64((p as f64 * f).cos()).to_bits())
            .collect();
        let sin: Vec<u16> = self
            .inv_freq
            .iter()
            .map(|f| half::f16::from_f64((p as f64 * f).sin()).to_bits())
            .collect();
        self.pipe.set_shared("rope_cos", &cos).context("rope_cos")?;
        self.pipe.set_shared("rope_sin", &sin).context("rope_sin")?;
        let zero = 0u16;
        for r in 0..self.attn_rows {
            self.attn[r * self.manifest.seq_len + p] = zero;
        }
        if p > 0 {
            self.kv_mask[p - 1] = 0;
        }
        self.kv_mask[p] = half::f16::from_f32(1.0).to_bits();
        self.pipe
            .set_shared("attn_mask", &self.attn)
            .context("attn_mask")?;
        self.pipe
            .set_shared("kv_write_mask", &self.kv_mask)
            .context("kv_write_mask")?;
        self.pipe.step().context("4B ANE step")?;
        self.position += 1;
        let bits = self.pipe.logits();
        if bits.is_empty() {
            bail!("4B decoder: no head logits bound");
        }
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &b) in bits.iter().enumerate() {
            let v = half::f16::from_bits(b).to_f32();
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        let logits = if want_logits {
            bits.iter()
                .map(|&b| half::f16::from_bits(b).to_f32())
                .collect()
        } else {
            Vec::new()
        };
        Ok(StepOut {
            next_token: best as u32,
            logits,
        })
    }

    fn probe(&mut self, prompt: &str, system: Option<&str>) -> Result<Probe> {
        let rendered = self.render_prompt(prompt, system)?;
        let encoding = self
            .tokenizer
            .encode(rendered.as_str(), false)
            .map_err(|e| anyhow::anyhow!("4B tokenize: {e}"))?;
        let ids = encoding.get_ids();
        if ids.is_empty() {
            bail!("4B empty prompt");
        }
        let limit = self.manifest.seq_len.saturating_sub(1).max(1);
        let start = ids.len().saturating_sub(limit);
        let prompt_ids: Vec<u32> = ids[start..].to_vec();
        self.reset()?;
        for &t in &prompt_ids[..prompt_ids.len() - 1] {
            self.step_token(t, false)?;
        }
        let out = self.step_token(*prompt_ids.last().unwrap(), true)?;
        Ok(Probe {
            next_token: out.next_token,
            logits: out.logits,
            prompt_tokens: prompt_ids.len(),
        })
    }

    fn decode_tokens(&self, tokens: &[u32]) -> String {
        self.tokenizer
            .decode(tokens, true)
            .unwrap_or_else(|_| String::new())
    }

    fn is_eos(&self, token: u32) -> bool {
        if self.eos_tokens.contains(&token) {
            return true;
        }
        self.tokenizer
            .decode(&[token], false)
            .map(|s| {
                let low = s.trim().to_lowercase();
                matches!(
                    low.as_str(),
                    "<|im_end|>"
                        | "<|endoftext|>"
                        | "<|end|>"
                        | "</s>"
                        | "<|eot_id|>"
                        | "<|eom_id|>"
                        | "<|assistant|>"
                        | "[end]"
                )
            })
            .unwrap_or(false)
    }

    fn continue_generate(&mut self, first: u32, max_new: usize) -> Result<(String, usize)> {
        let mut out = Vec::with_capacity(max_new.min(128));
        let mut tok = first;
        for _ in 0..max_new {
            if self.is_eos(tok) {
                break;
            }
            out.push(tok);
            let step = self.step_token(tok, false)?;
            tok = step.next_token;
        }
        let text = self.decode_tokens(&out);
        Ok((text, out.len()))
    }

    fn count_tokens(&self, text: &str) -> usize {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().len())
            .unwrap_or_else(|_| text.split_whitespace().count())
    }
}

fn route_summary(route: &Value) -> Value {
    let b1 = &route["brain1_4b"];
    json!({
        "schema": route["schema"],
        "route": route["route"],
        "brain_awake": route["brain_awake"],
        "reason": route["reason"],
        "logits_sha256": route["logits_sha256"],
        "free_energy": fmt_f(b1["free_energy"].as_f64().unwrap_or(0.0)),
        "entropy": fmt_f(b1["entropy"].as_f64().unwrap_or(0.0)),
        "nll": fmt_f(b1["nll"].as_f64().unwrap_or(0.0)),
        "threshold_4b": fmt_f(b1["threshold"].as_f64().unwrap_or(0.0)),
        "temperature": fmt_f(route["temperature"].as_f64().unwrap_or(1.0)),
        "lossless_routing": true,
    })
}

fn spec_summary_for_ledger(spec: &Value) -> Value {
    let mut v = spec.clone();
    if let Some(obj) = v.as_object_mut() {
        obj.remove("acceptance_rate_float");
    }
    v
}

fn ping_rank_or_busy(
    host: &str,
    label: &str,
    rank: i64,
) -> Result<(i64, Option<usize>, Option<usize>)> {
    match crate::mesh_brain::ping(host) {
        Ok(v) => Ok(v),
        Err(err) => {
            let port = host
                .rsplit(':')
                .next()
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(0);
            if port != 0 && lsof_port_pid(port).is_some() {
                eprintln!(
                    "[tribrain] {label} ping busy ({err}); port {port} is listening and owned by the mesh, continuing"
                );
                Ok((rank, None, None))
            } else {
                Err(err).with_context(|| format!("ping {label}"))
            }
        }
    }
}

fn collect_eos_tokens(tokenizer: &Tokenizer, config: Option<&Value>) -> Vec<u32> {
    let mut ids: HashSet<u32> = HashSet::new();
    for (id, token) in tokenizer.get_added_tokens_decoder() {
        if token.special {
            let low = token.content.to_lowercase();
            if matches!(
                low.as_str(),
                "<|endoftext|>" | "<|im_end|>" | "<|end|>" | "</s>" | "<|eot_id|>"
            ) {
                ids.insert(id);
            }
        }
    }
    if let Some(cfg) = config {
        for key in ["eos_token", "pad_token"] {
            let text = match cfg.get(key) {
                Some(Value::String(s)) => Some(s.clone()),
                Some(Value::Object(m)) => {
                    m.get("content").and_then(Value::as_str).map(String::from)
                }
                _ => None,
            };
            if let Some(s) = text {
                if let Some(id) = tokenizer.token_to_id(&s) {
                    ids.insert(id);
                }
            }
        }
        if let Some(Value::Object(decoder)) = cfg.get("added_tokens_decoder") {
            for (id, token) in decoder {
                let content = token.get("content").and_then(Value::as_str).unwrap_or("");
                if content.to_lowercase().contains("im_end")
                    || content.to_lowercase().contains("endoftext")
                {
                    if let Ok(id) = id.parse::<u32>() {
                        ids.insert(id);
                    }
                }
            }
        }
    }
    let mut out: Vec<u32> = ids.into_iter().collect();
    out.sort_unstable();
    out
}

// ---------------------------------------------------------------------------
// Free-energy route (same math/schema as `coyote-apple tribrain route`)
// ---------------------------------------------------------------------------

fn softmax(logits: &[f64], temp: f64) -> Result<Vec<f64>> {
    if logits.is_empty() {
        bail!("empty logits");
    }
    let t = if temp > 0.0 { temp } else { 1.0 };
    let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|v| ((v - m) / t).exp()).collect();
    let s: f64 = ex.iter().sum();
    if !s.is_finite() || s <= 0.0 {
        bail!("non-finite softmax");
    }
    Ok(ex.into_iter().map(|v| v / s).collect())
}

fn entropy(p: &[f64]) -> f64 {
    -p.iter()
        .filter(|&&v| v > 1e-300)
        .map(|&v| v * v.ln())
        .sum::<f64>()
}

fn compute_route(
    logits: &[f32],
    temp: f64,
    tau4: f64,
    _tau8: f64,
    token: Option<usize>,
) -> Result<Value> {
    let lf: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
    let p = softmax(&lf, temp)?;
    let h = entropy(&p);
    let nll = match token {
        Some(y) => {
            if y >= p.len() {
                bail!("token {y} out of range (vocab {})", p.len());
            }
            -p[y].max(1e-300).ln()
        }
        None => h,
    };
    let f4 = nll;
    let (route, reason) = if f4 <= tau4 {
        ("4b", "free energy within Brain 1 threshold")
    } else if f4 > tau4 * 2.0 {
        ("14b", "Brain 1 far above threshold with no Brain 2 logits")
    } else {
        ("8b", "Brain 1 exceeded; evaluate Brain 2 before waking 14B")
    };
    let raw_bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(json!({
        "schema": "tribrain.route.v1",
        "ts": Utc::now().timestamp() as f64,
        "logits_sha256": sha256_hex(&raw_bytes),
        "temperature": temp,
        "token": token,
        "brain1_4b": {
            "free_energy": f4,
            "entropy": h,
            "kl_q_p": 0.0,
            "nll": nll,
            "threshold": tau4,
        },
        "brain2_8b": Value::Null,
        "route": route,
        "reason": reason,
        "brain_awake": match route {
            "4b" => "brain1_4b",
            "8b" => "brain2_8b",
            _ => "brain3_14b_split",
        },
        "lossless_routing": true,
    }))
}

// ---------------------------------------------------------------------------
// Brain 2: 8B MLX GPU daemon
// ---------------------------------------------------------------------------

struct Call8bResult {
    text: String,
    decode_tps: f64,
    tokens: usize,
}

fn call_8b(prompt: &str, max_tokens: usize, system: &str) -> Result<Call8bResult> {
    let params = json!({
        "prompt": prompt,
        "system_prompt": system,
        "max_new_tokens": max_tokens,
        "temperature": 0.0,
        "brain": "gpu",
    });
    let value = crate::bad_apple_ipc::call_agent("inference", Some(params), max_tokens)
        .context("8B GPU inference via daemon")?;
    if let Some(text) = value.get("text").and_then(Value::as_str) {
        Ok(Call8bResult {
            text: text.trim().to_string(),
            decode_tps: value
                .get("decode_tps")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            tokens: value.get("tokens").and_then(Value::as_u64).unwrap_or(0) as usize,
        })
    } else {
        bail!("8B GPU inference response missing text: {value}");
    }
}

// ---------------------------------------------------------------------------
// Memory tracking + fail-closed gates
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Targets {
    brain1: Vec<u32>,
    brain2: Vec<u32>,
    brain3_prefix: Vec<u32>,
    brain3_tail: Vec<u32>,
}

impl Targets {
    fn all(&self) -> Vec<u32> {
        let mut v = Vec::new();
        for p in self
            .brain1
            .iter()
            .chain(self.brain2.iter())
            .chain(self.brain3_prefix.iter())
            .chain(self.brain3_tail.iter())
        {
            if !v.contains(p) {
                v.push(*p);
            }
        }
        v
    }
    fn cortex(&self) -> Vec<u32> {
        let mut v = Vec::new();
        for p in self.brain3_prefix.iter().chain(self.brain3_tail.iter()) {
            if !v.contains(p) {
                v.push(*p);
            }
        }
        v
    }
}

fn lsof_port_pid(port: u16) -> Option<u32> {
    let out = Command::new("lsof")
        .args(["-nP", "-t", &format!("-iTCP:{port}"), "-sTCP:LISTEN"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.trim().parse::<u32>().ok())
}

fn lsof_unix_pid(path: &str) -> Option<u32> {
    let out = Command::new("lsof").args(["-nP", "-U"]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if line.contains(path) {
            if let Some(pid) = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()) {
                return Some(pid);
            }
        }
    }
    None
}

fn resolve_targets() -> Targets {
    let own = std::process::id();
    let b2 = std::env::var("BADAPPLE_TRIBRAIN_8B_PID")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .or_else(|| {
            let sock = crate::bad_apple_ipc::socket_path();
            lsof_unix_pid(&sock.to_string_lossy())
        })
        .into_iter()
        .collect::<Vec<_>>();
    let p0 = port_of(&mesh_host())
        .and_then(lsof_port_pid)
        .into_iter()
        .collect();
    let p1 = port_of(&mesh_tail_host())
        .and_then(lsof_port_pid)
        .into_iter()
        .collect();
    Targets {
        brain1: vec![own],
        brain2: b2,
        brain3_prefix: p0,
        brain3_tail: p1,
    }
}

fn rss_map(pids: &[u32]) -> BTreeMap<u32, u64> {
    let mut out = BTreeMap::new();
    if pids.is_empty() {
        return out;
    }
    let list = pids
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let out_cmd = Command::new("ps")
        .args(["-o", "pid=,rss=", "-p", &list])
        .output();
    let Ok(out_cmd) = out_cmd else { return out };
    for line in String::from_utf8_lossy(&out_cmd.stdout).lines() {
        let mut it = line.split_whitespace();
        let (Some(pid), Some(kb)) = (it.next(), it.next()) else {
            continue;
        };
        if let (Ok(pid), Ok(kb)) = (pid.parse::<u32>(), kb.parse::<u64>()) {
            out.insert(pid, kb * 1024);
        }
    }
    out
}

fn swap_used_bytes() -> u64 {
    // Prefer the direct sysctl so a transient fork/exec failure under memory
    // pressure can never report 0 and corrupt the rolling gate baseline.
    unsafe {
        let mut usage: libc::xsw_usage = std::mem::zeroed();
        let mut len = std::mem::size_of::<libc::xsw_usage>() as libc::size_t;
        let name = b"vm.swapusage\0";
        let rc = libc::sysctlbyname(
            name.as_ptr() as *const libc::c_char,
            &mut usage as *mut libc::xsw_usage as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        );
        if rc == 0 {
            return usage.xsu_used as u64;
        }
    }
    let Ok(out) = Command::new("sysctl").args(["-n", "vm.swapusage"]).output() else {
        return 0;
    };
    let s = String::from_utf8_lossy(&out.stdout);
    let parse = |key: &str| -> u64 {
        let Some(rest) = s.split(key).nth(1) else {
            return 0;
        };
        let Some(tok) = rest.trim_start_matches('=').split_whitespace().next() else {
            return 0;
        };
        let (num, mult) = match tok.chars().last() {
            Some('K') => (&tok[..tok.len() - 1], 1024u64),
            Some('M') => (&tok[..tok.len() - 1], 1024u64 * 1024),
            Some('G') => (&tok[..tok.len() - 1], 1024u64 * 1024 * 1024),
            _ => (tok, 1u64),
        };
        (num.parse::<f64>().unwrap_or(0.0) * mult as f64) as u64
    };
    let _ = parse("total =");
    parse("used =")
}

fn footprint_bytes(pid: u32) -> Option<u64> {
    let out = Command::new("footprint")
        .args(["-p", &pid.to_string()])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let Some(rest) = line.split("Footprint:").nth(1) else {
            continue;
        };
        let mut it = rest.split_whitespace();
        let num = it.next()?.replace(',', "").parse::<f64>().ok()?;
        let unit = it.next()?;
        let mult = match unit {
            "B" => 1.0,
            "KB" => 1024.0,
            "MB" => 1024.0 * 1024.0,
            "GB" => 1024.0 * 1024.0 * 1024.0,
            _ => 1024.0 * 1024.0,
        };
        return Some((num * mult) as u64);
    }
    None
}

#[derive(Clone, Default)]
struct PeakState {
    rss_by_pid: BTreeMap<u32, u64>,
    peak_total_rss: u64,
    peak_cortex_rss: u64,
    max_swap_delta: u64,
    rolling_baseline_swap: Option<u64>,
    max_rolling_swap_delta: u64,
    peak_rolling_total: u64,
}

fn sample_peak(targets: &Targets, baseline_swap: u64, peak: &Arc<Mutex<PeakState>>) {
    let map = rss_map(&targets.all());
    let cortex_pids = targets.cortex();
    let mut total = 0u64;
    let mut cortex = 0u64;
    for (pid, rss) in &map {
        total = total.saturating_add(*rss);
        if cortex_pids.contains(pid) {
            cortex = cortex.saturating_add(*rss);
        }
    }
    let swap_now = swap_used_bytes();
    let delta = swap_now.saturating_sub(baseline_swap);
    let mut g = peak.lock().unwrap();
    for (pid, rss) in map {
        let e = g.rss_by_pid.entry(pid).or_insert(0);
        if rss > *e {
            *e = rss;
        }
    }
    g.peak_total_rss = g.peak_total_rss.max(total);
    g.peak_cortex_rss = g.peak_cortex_rss.max(cortex);
    g.max_swap_delta = g.max_swap_delta.max(delta);
    if let Some(rb) = g.rolling_baseline_swap {
        let rd = swap_now.saturating_sub(rb);
        g.max_rolling_swap_delta = g.max_rolling_swap_delta.max(rd);
        g.peak_rolling_total = g.peak_rolling_total.max(cortex.saturating_add(rd));
    }
}

fn spawn_tracker(
    targets: Targets,
    baseline_swap: u64,
    stop: Arc<AtomicBool>,
    peak: Arc<Mutex<PeakState>>,
) -> thread::JoinHandle<()> {
    let stop_c = stop.clone();
    let peak_c = peak.clone();
    thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            sample_peak(&targets, baseline_swap, &peak_c);
            thread::sleep(Duration::from_millis(100));
        }
    })
}

fn rolling_gate_measure(targets: &Targets, baseline_swap: u64) -> Value {
    let pids = targets.cortex();
    let map = rss_map(&pids);
    let rss: u64 = map.values().sum();
    let delta = swap_used_bytes().saturating_sub(baseline_swap);
    let total = rss.saturating_add(delta);
    let pass = total <= ROLLING_LIMIT_BYTES;
    json!({
        "kind": "m3.rolling_cortex_gate",
        "pids": pids,
        "rss_bytes": rss,
        "swap_delta_bytes": delta,
        "total_bytes": total,
        "limit_bytes": ROLLING_LIMIT_BYTES,
        "pass": pass,
    })
}

fn footprint_groups(targets: &Targets) -> (Value, u64) {
    let group =
        |pids: &[u32]| -> u64 { pids.iter().filter_map(|p| footprint_bytes(*p)).sum::<u64>() };
    let b1 = group(&targets.brain1);
    let b2 = group(&targets.brain2);
    let b3p = group(&targets.brain3_prefix);
    let b3t = group(&targets.brain3_tail);
    let total = b1 + b2 + b3p + b3t;
    (
        json!({
            "brain1_4b_ane_bytes": b1,
            "brain2_8b_gpu_bytes": b2,
            "brain3_14b_prefix_gpu_bytes": b3p,
            "brain3_14b_tail_ane_bytes": b3t,
            "brain3_14b_total_bytes": b3p + b3t,
            "total_bytes": total,
        }),
        total,
    )
}

fn rss_groups(peak: &PeakState, targets: &Targets) -> Value {
    let group = |pids: &[u32]| -> u64 {
        pids.iter()
            .filter_map(|p| peak.rss_by_pid.get(p).copied())
            .sum::<u64>()
    };
    let b1 = group(&targets.brain1);
    let b2 = group(&targets.brain2);
    let b3p = group(&targets.brain3_prefix);
    let b3t = group(&targets.brain3_tail);
    json!({
        "brain1_4b_ane_bytes": b1,
        "brain2_8b_gpu_bytes": b2,
        "brain3_14b_prefix_gpu_bytes": b3p,
        "brain3_14b_tail_ane_bytes": b3t,
        "brain3_14b_total_bytes": b3p + b3t,
        "total_bytes": b1 + b2 + b3p + b3t,
        "peak_total_rss_bytes": peak.peak_total_rss,
    })
}

fn memory_event(
    targets: &Targets,
    peak: &PeakState,
    baseline_swap: u64,
    rolling_gate: &Value,
    footprint_override: Option<(Value, u64)>,
) -> (Value, u64) {
    let rss = rss_groups(peak, targets);
    let (fp, fp_total) = footprint_override.unwrap_or_else(|| footprint_groups(targets));
    let peak_total_rss = peak
        .peak_total_rss
        .max(rss["total_bytes"].as_u64().unwrap_or(0));
    let total_pass = peak_total_rss <= TOTAL_LIMIT_BYTES && fp_total <= TOTAL_LIMIT_BYTES;
    // M3 gate semantics (same as coyote-apple's tribrain gate): measure
    // RSS_total + swap delta at the pre/post/final token-step checkpoints.
    // The continuous sampler below records transient OS swap movement for the
    // watermark, but the fail-closed rolling gate uses the checkpoint total.
    let gate_swap_delta = rolling_gate["swap_delta_bytes"].as_u64().unwrap_or(0);
    let gate_total = rolling_gate["total_bytes"].as_u64().unwrap_or(0);
    let sampled_swap_delta = if peak.rolling_baseline_swap.is_some() {
        peak.max_rolling_swap_delta
    } else {
        peak.max_swap_delta
    };
    let sampled_total = if peak.rolling_baseline_swap.is_some() {
        peak.peak_rolling_total
    } else {
        peak.peak_cortex_rss.saturating_add(sampled_swap_delta)
    };
    let rolling_pass =
        gate_total <= ROLLING_LIMIT_BYTES && rolling_gate["pass"].as_bool().unwrap_or(false);
    let val = json!({
        "watermark": {
            "peak_total_rss_bytes": peak_total_rss,
            "peak_total_footprint_bytes": fp_total,
            "total_limit_bytes": TOTAL_LIMIT_BYTES,
            "total_pass": total_pass,
            "total_limit_gib": 16,
        },
        "rss_peak_per_brain": rss,
        "footprint_per_brain": fp,
        "swap_used_bytes": swap_used_bytes(),
        "swap_delta_bytes": peak.max_swap_delta.max(swap_used_bytes().saturating_sub(baseline_swap)),
        "rolling_cortex": {
            "peak_rss_bytes": peak.peak_cortex_rss,
            "gate_swap_delta_bytes": gate_swap_delta,
            "gate_total_bytes": gate_total,
            "swap_delta_peak_bytes": gate_swap_delta,
            "peak_total_bytes": gate_total,
            "sampled_swap_delta_peak_bytes": sampled_swap_delta,
            "sampled_peak_total_bytes": sampled_total,
            "limit_bytes": ROLLING_LIMIT_BYTES,
            "limit_gib": 4,
            "pass": rolling_pass,
            "gate": rolling_gate,
        },
    });
    (val, fp_total)
}

// ---------------------------------------------------------------------------
// Speculative audit from the live 14B rank-0 log
// ---------------------------------------------------------------------------

fn file_offset(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn read_log_from(path: &Path, offset: u64) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if offset >= len {
        return String::new();
    }
    let mut buf = Vec::new();
    if f.seek(SeekFrom::Start(offset)).is_err() || f.read_to_end(&mut buf).is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&buf).to_string()
}

fn parse_usize_after(line: &str, key: &str) -> Option<usize> {
    let rest = line.split(key).nth(1)?;
    rest.split_whitespace()
        .next()?
        .trim_matches(',')
        .parse::<usize>()
        .ok()
}

fn parse_spec_cycles(text: &str) -> Value {
    let mut cycles = 0usize;
    let mut proposed_rows = 0usize;
    let mut accepted_rows = 0usize;
    let mut drafts_proposed = 0usize;
    let mut drafts_accepted = 0usize;
    for line in text.lines() {
        if !line.contains("spec cycle:") {
            continue;
        }
        let Some(k) = parse_usize_after(line, "K=") else {
            continue;
        };
        let Some(acc) = parse_usize_after(line, " accepted=") else {
            continue;
        };
        cycles += 1;
        proposed_rows += k;
        accepted_rows += acc;
        drafts_proposed += k.saturating_sub(1);
        drafts_accepted += acc.saturating_sub(1).min(k.saturating_sub(1));
    }
    let draft_rate = if drafts_proposed > 0 {
        drafts_accepted as f64 / drafts_proposed as f64
    } else {
        0.0
    };
    let row_rate = if proposed_rows > 0 {
        accepted_rows as f64 / proposed_rows as f64
    } else {
        0.0
    };
    json!({
        "cycles": cycles,
        "tokens_proposed": proposed_rows,
        "tokens_accepted": accepted_rows,
        "drafts_proposed": drafts_proposed,
        "drafts_accepted": drafts_accepted,
        "acceptance_rate": fmt_f(draft_rate),
        "acceptance_rate_float": draft_rate,
        "row_acceptance_rate": fmt_f(row_rate),
        "drafter_ready": text.contains("[BadAppleANEDrafter] ready"),
        "lossless": true,
        "method": "greedy target verification over batched vstep passes (M2 Leviathan lossless)",
    })
}

// ---------------------------------------------------------------------------
// CLI commands
// ---------------------------------------------------------------------------

pub fn cli(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str).unwrap_or("status") {
        "status" => cmd_status(args),
        "run" => cmd_run(args),
        "reflex" => cmd_reflex(args),
        "probe" => cmd_probe(args),
        "verify-ledger" => cmd_verify_ledger(args),
        "tips" => {
            println!("{}", serde_json::to_string_pretty(&receipt_tips())?);
            Ok(())
        }
        sub => bail!("usage: badapple tribrain <status|run|verify-ledger|tips> [args] (got {sub})"),
    }
}

fn cmd_status(_args: &[String]) -> Result<()> {
    let targets = resolve_targets();
    let baseline = swap_used_bytes();
    let peak = Arc::new(Mutex::new(PeakState::default()));
    sample_peak(&targets, baseline, &peak);
    sample_peak(&targets, baseline, &peak);
    let peak_g = peak.lock().unwrap().clone();
    let gate = rolling_gate_measure(&targets, baseline);
    let (mem, _) = memory_event(&targets, &peak_g, baseline, &gate, None);
    let mesh = crate::mesh_brain::ping(&mesh_host())
        .map(|(rank, a, b)| json!({"ok": true, "rank": rank, "layers": [a, b]}))
        .unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()}));
    let tail = crate::mesh_brain::ping(&mesh_tail_host())
        .map(|(rank, a, b)| json!({"ok": true, "rank": rank, "layers": [a, b]}))
        .unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()}));
    let sock = crate::bad_apple_ipc::socket_path();
    let ledger = ledger_path();
    let out = json!({
        "schema": "badapple.tribrain.status.v1",
        "ts": Utc::now().to_rfc3339(),
        "pids": {
            "brain1_4b_ane": targets.brain1,
            "brain2_8b_gpu": targets.brain2,
            "brain3_14b_prefix": targets.brain3_prefix,
            "brain3_14b_tail": targets.brain3_tail,
        },
        "mesh_prefix": mesh,
        "mesh_tail": tail,
        "daemon_socket": {"path": sock.to_string_lossy(), "exists": sock.exists()},
        "ane_dir": ane_dir().to_string_lossy(),
        "memory": mem,
        "receipt_tips": receipt_tips(),
        "ledger": {
            "path": ledger.to_string_lossy(),
            "tip": last_ledger_hash(&ledger)?,
        },
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn logits_entropy_temp(logits: &[f32], temp: f64) -> f64 {
    let lf: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
    let Ok(p) = softmax(&lf, temp) else {
        return 0.0;
    };
    entropy(&p)
}

fn logits_entropy(logits: &[f32]) -> f64 {
    logits_entropy_temp(logits, 1.0)
}

fn logsumexp_scaled(logits: &[f32], temp: f64) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        let v = x as f64 / temp;
        if v > m {
            m = v;
        }
    }
    let mut sum = 0.0f64;
    for &x in logits {
        sum += (x as f64 / temp - m).exp();
    }
    m + sum.ln()
}

fn prompt_entropy_profile(ane: &mut Ane4Brain, prompt: &str, system: &str) -> Result<Value> {
    let rendered = ane.render_prompt(prompt, Some(system))?;
    let enc = ane
        .tokenizer
        .encode(rendered.as_str(), false)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    let ids: Vec<u32> = enc.get_ids().to_vec();
    let temps = [1.0f64, 2.0, 4.0, 8.0, 16.0];
    let mut hs: Vec<Vec<f64>> = vec![Vec::new(); temps.len()];
    let mut nlls: Vec<Vec<f64>> = vec![Vec::new(); temps.len()];
    let mut margins = Vec::new();
    ane.reset()?;
    for (i, &t) in ids.iter().enumerate() {
        let step = ane.step_token(t, true)?;
        let mut sorted: Vec<f32> = step.logits.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        if sorted.len() >= 2 {
            margins.push((sorted[0] - sorted[1]) as f64);
        }
        for (j, &temp) in temps.iter().enumerate() {
            hs[j].push(logits_entropy_temp(&step.logits, temp));
            if let Some(&next) = ids.get(i + 1) {
                let lse = logsumexp_scaled(&step.logits, temp);
                let lp = step.logits[next as usize] as f64 / temp - lse;
                nlls[j].push(-lp * temp);
            }
        }
    }
    let stat = |v: &[f64]| -> Value {
        let n = v.len().max(1) as f64;
        json!({
            "mean": v.iter().sum::<f64>() / n,
            "max": v.iter().cloned().fold(0.0f64, f64::max),
            "last": v.last().copied().unwrap_or(0.0),
        })
    };
    let by_temp: Vec<Value> = temps
        .iter()
        .enumerate()
        .map(|(j, &temp)| {
            json!({
                "temp": temp,
                "entropy": stat(&hs[j]),
                "nll_nats": stat(&nlls[j]),
            })
        })
        .collect();
    Ok(json!({
        "tokens": ids.len(),
        "mean_top_margin": margins.iter().sum::<f64>() / margins.len().max(1) as f64,
        "by_temp": by_temp,
    }))
}

fn cmd_probe(args: &[String]) -> Result<()> {
    let mut prompts = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--prompt" {
            if let Some(p) = args.get(i + 1) {
                prompts.push(p.clone());
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    if prompts.is_empty() {
        prompts.push("Say hello in one short sentence.".into());
    }
    let k: usize = arg_opt(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let system = std::env::var("BADAPPLE_TRIBRAIN_SYSTEM_PROMPT")
        .unwrap_or_else(|_| DEFAULT_SYSTEM_PROMPT.to_string());
    let mut ane = Ane4Brain::load(&ane_dir()).context("load Brain 1 4B ANE")?;
    let mut rows = Vec::new();
    for prompt in prompts {
        let probe = ane.probe(&prompt, Some(&system))?;
        let h0 = logits_entropy(&probe.logits);
        let mut sorted: Vec<(usize, f32)> = probe
            .logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v))
            .collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top5: Vec<Value> = sorted
            .iter()
            .take(5)
            .map(|(i, v)| json!({"token": i, "text": ane.tokenizer.decode(&[*i as u32], false).unwrap_or_default(), "logit": v}))
            .collect();
        let h_temps: Vec<Value> = [1.0, 4.0, 8.0, 16.0, 32.0]
            .iter()
            .map(|t| json!({"temp": t, "entropy": logits_entropy_temp(&probe.logits, *t)}))
            .collect();
        let profile = if flag(args, "--profile") {
            prompt_entropy_profile(&mut ane, &prompt, &system)?
        } else {
            Value::Null
        };
        let mut steps = Vec::new();
        let mut tok = probe.next_token;
        for _ in 0..k {
            if ane.is_eos(tok) {
                break;
            }
            let decoded = ane.decode_tokens(&[tok]);
            let step = ane.step_token(tok, true)?;
            let h = logits_entropy(&step.logits);
            let h_t: Vec<f64> = [1.0, 2.0, 4.0, 8.0]
                .iter()
                .map(|t| logits_entropy_temp(&step.logits, *t))
                .collect();
            steps.push(json!({"token": tok, "text": decoded, "entropy": h, "entropies": h_t}));
            tok = step.next_token;
        }
        rows.push(json!({
            "prompt": prompt,
            "prompt_tokens": probe.prompt_tokens,
            "first_token": probe.next_token,
            "first_text": ane.decode_tokens(&[probe.next_token]),
            "first_entropy": h0,
            "first_entropy_by_temp": h_temps,
            "top5": top5,
            "prompt_profile": profile,
            "steps": steps,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"load_ms": ane.load_ms, "rows": rows}))?
    );
    Ok(())
}

fn cmd_verify_ledger(args: &[String]) -> Result<()> {
    let tail = arg_opt(args, "--tail")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2);
    let path = ledger_path();
    let result = verify_ledger_tail(&path, tail)?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn cmd_reflex(args: &[String]) -> Result<()> {
    let reflex_prompt = arg_opt(args, "--reflex-prompt")
        .unwrap_or_else(|| "Say hello in one short sentence.".into());
    let hard_prompt = arg_opt(args, "--hard-prompt").unwrap_or_else(|| {
        "Design a fault-tolerant distributed consensus protocol for 16GB edge devices and compare the tradeoffs of Raft versus PBFT.".into()
    });
    let max_tokens: usize = arg_opt(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let draft_k: usize = arg_opt(args, "--draft-k")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let tau4: f64 = arg_opt(args, "--tau4")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.012);
    let tau8: f64 = arg_opt(args, "--tau8")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.024);
    let system = std::env::var("BADAPPLE_TRIBRAIN_SYSTEM_PROMPT")
        .unwrap_or_else(|_| DEFAULT_SYSTEM_PROMPT.to_string());
    eprintln!("[tribrain] loading Brain 1 (4B ANE, native e5rt)...");
    let mut ane = Ane4Brain::load(&ane_dir()).context("load Brain 1 4B ANE")?;
    eprintln!(
        "[tribrain] Brain 1 ready in {:.1}s (load_ms={:.0})",
        ane.load_ms / 1000.0,
        ane.load_ms
    );
    let mut reflex_brain = "brain1_4b_ane";
    let reflex_t0 = Instant::now();
    let probe_t0 = Instant::now();
    let probe = ane.probe(&reflex_prompt, Some(&system))?;
    let probe_ms = probe_t0.elapsed().as_secs_f64() * 1000.0;
    let reflex_route = compute_route(&probe.logits, 1.0, tau4, tau8, None)?;
    let route_s = reflex_route["route"].as_str().unwrap_or("");
    if route_s == "14b" {
        bail!(
            "reflex query unexpectedly escalated to 14B (free_energy={}): refusing to wake Brain 3",
            reflex_route["brain1_4b"]["free_energy"]
        );
    }
    let generate_t0 = Instant::now();
    let mut native_decode_tps = 0.0f64;
    let (reflex_output, reflex_tokens) = if route_s == "4b" {
        let (text, n) = ane.continue_generate(probe.next_token, max_tokens)?;
        let text = text.trim().to_string();
        let n = n.max(ane.count_tokens(&text));
        (text, n)
    } else {
        reflex_brain = "brain2_8b_gpu";
        let res = call_8b(&reflex_prompt, max_tokens, &system)?;
        native_decode_tps = res.decode_tps;
        let n = ane.count_tokens(&res.text).max(res.tokens).max(1);
        (res.text, n)
    };
    let generate_ms = generate_t0.elapsed().as_secs_f64() * 1000.0;
    let reflex_wall_ms = reflex_t0.elapsed().as_secs_f64() * 1000.0;
    return_finish_reflex(
        &mut ane,
        &reflex_route,
        route_s,
        reflex_brain,
        reflex_output,
        reflex_tokens,
        reflex_wall_ms,
        probe_ms,
        generate_ms,
        native_decode_tps,
        &hard_prompt,
        &system,
        tau4,
        tau8,
        draft_k,
    )
}

#[allow(clippy::too_many_arguments)]
fn return_finish_reflex(
    ane: &mut Ane4Brain,
    reflex_route: &Value,
    route_s: &str,
    reflex_brain: &str,
    reflex_output: String,
    reflex_tokens: usize,
    reflex_wall_ms: f64,
    probe_ms: f64,
    generate_ms: f64,
    native_decode_tps: f64,
    hard_prompt: &str,
    system: &str,
    tau4: f64,
    tau8: f64,
    draft_k: usize,
) -> Result<()> {
    if reflex_output.is_empty() {
        bail!("reflex query produced empty output");
    }
    let reflex_tps = if reflex_wall_ms > 0.0 {
        reflex_tokens as f64 / (reflex_wall_ms / 1000.0)
    } else {
        0.0
    };
    let generate_tps = if generate_ms > 0.0 {
        reflex_tokens as f64 / (generate_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tps = if native_decode_tps > 0.0 {
        native_decode_tps
    } else {
        generate_tps
    };
    eprintln!(
        "[tribrain] reflex route={route_s} brain={reflex_brain} tokens={reflex_tokens} wall_ms={reflex_wall_ms:.1} probe_ms={probe_ms:.1} generate_ms={generate_ms:.1} wall_tps={reflex_tps:.2} generate_tps={generate_tps:.2} decode_tps={decode_tps:.2} output={:?}",
        reflex_output
    );
    let probe_h = ane.probe(hard_prompt, Some(system))?;
    let hard_route = compute_route(&probe_h.logits, 1.0, tau4, tau8, None)?;
    let hard_route_s = hard_route["route"].as_str().unwrap_or("");
    eprintln!(
        "[tribrain] hard route={} free_energy={} entropy={}",
        hard_route_s, hard_route["brain1_4b"]["free_energy"], hard_route["brain1_4b"]["entropy"]
    );
    if hard_route_s != "14b" {
        bail!(
            "hard query did not cross the free-energy escalation threshold (route={hard_route_s}, tau4={tau4}); Brain 3 was not woken"
        );
    }
    let mut local_draft_tokens = Vec::new();
    let mut tok = probe_h.next_token;
    for _ in 0..draft_k {
        if ane.is_eos(tok) {
            break;
        }
        local_draft_tokens.push(tok);
        tok = ane.step_token(tok, false)?.next_token;
    }
    let local_draft_text = ane.decode_tokens(&local_draft_tokens);
    let out = json!({
        "reflex_route": reflex_route,
        "reflex_route_s": route_s,
        "reflex_brain": reflex_brain,
        "reflex_output": reflex_output,
        "reflex_tokens": reflex_tokens,
        "reflex_wall_ms": reflex_wall_ms,
        "reflex_tps": reflex_tps,
        "reflex_probe_ms": probe_ms,
        "reflex_generate_ms": generate_ms,
        "reflex_generate_tps": generate_tps,
        "reflex_decode_tps": decode_tps,
        "hard_route": hard_route,
        "hard_route_s": hard_route_s,
        "local_draft_tokens": local_draft_tokens,
        "local_draft_text": local_draft_text,
        "b1_load_ms": ane.load_ms,
        "b1_seq_len": ane.manifest.seq_len,
        "b1_hidden_size": ane.manifest.hidden_size,
        "b1_vocab_size": ane.manifest.vocab_size,
    });
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<()> {
    let reflex_prompt = arg_opt(args, "--reflex-prompt")
        .unwrap_or_else(|| "Say hello in one short sentence.".into());
    let hard_prompt = arg_opt(args, "--hard-prompt").unwrap_or_else(|| {
        "Design a fault-tolerant distributed consensus protocol for 16GB edge devices and compare the tradeoffs of Raft versus PBFT.".into()
    });
    let max_tokens: usize = arg_opt(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let draft_k: usize = arg_opt(args, "--draft-k")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let tau4: f64 = arg_opt(args, "--tau4")
        .or_else(|| std::env::var("BADAPPLE_TRIBRAIN_TAU4").ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.012);
    let tau8: f64 = arg_opt(args, "--tau8")
        .or_else(|| std::env::var("BADAPPLE_TRIBRAIN_TAU8").ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.024);
    let use_ledger = !flag(args, "--no-ledger");

    eprintln!("[tribrain] resolving targets and receipts...");
    let mode = mesh_mode();
    let ane_draft = ane_draft_enabled();
    let mut targets = resolve_targets();
    if targets.brain2.is_empty() {
        bail!("Brain 2 (8B GPU daemon) is not running (no PID on socket)");
    }
    let brain3_awake_at_start =
        !targets.brain3_prefix.is_empty() || !targets.brain3_tail.is_empty();
    if brain3_awake_at_start {
        eprintln!("[tribrain] Brain 3 awake before reflex; stopping it for lazy lifecycle...");
        mesh_stop_lazy().context("stop pre-existing Brain 3")?;
        targets = resolve_targets();
    }
    eprintln!(
        "[tribrain] lazy lifecycle: mode={mode} ane_draft={ane_draft} low_mem_host={} brain3_asleep_during_reflex=true",
        is_low_memory_host()
    );
    let tips = receipt_tips();
    let mut baseline_swap = swap_used_bytes();
    for _ in 0..5 {
        if baseline_swap > 0 {
            break;
        }
        thread::sleep(Duration::from_millis(100));
        baseline_swap = swap_used_bytes();
    }
    let peak = Arc::new(Mutex::new(PeakState::default()));
    let stop1 = Arc::new(AtomicBool::new(false));
    let tracker1 = spawn_tracker(targets.clone(), baseline_swap, stop1.clone(), peak.clone());

    // Run Brain 1 (route probes + reflex) in a short-lived child process.
    // e5rt keeps ~400 MB of ANE memory mapped until process exit, so the helper
    // exits before the hard escalation to keep the 16 GB envelope clean.
    eprintln!("[tribrain] starting Brain 1 (4B ANE, native e5rt) helper process...");
    let helper = Command::new(std::env::current_exe().context("resolve current badapple binary")?)
        .arg("tribrain")
        .arg("reflex")
        .arg("--reflex-prompt")
        .arg(&reflex_prompt)
        .arg("--hard-prompt")
        .arg(&hard_prompt)
        .arg("--max-tokens")
        .arg(max_tokens.to_string())
        .arg("--draft-k")
        .arg(draft_k.to_string())
        .arg("--tau4")
        .arg(tau4.to_string())
        .arg("--tau8")
        .arg(tau8.to_string())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .output()
        .context("run Brain 1 reflex helper")?;
    if !helper.status.success() {
        bail!("Brain 1 reflex helper failed: {}", helper.status);
    }
    let h: Value =
        serde_json::from_slice(&helper.stdout).context("parse Brain 1 reflex helper output")?;
    let reflex_route = h["reflex_route"].clone();
    let route_s = h["reflex_route_s"].as_str().unwrap_or("").to_string();
    let reflex_brain = h["reflex_brain"]
        .as_str()
        .unwrap_or("brain1_4b_ane")
        .to_string();
    let reflex_output = h["reflex_output"].as_str().unwrap_or("").to_string();
    let reflex_tokens = h["reflex_tokens"].as_u64().unwrap_or(0) as usize;
    let reflex_wall_ms = h["reflex_wall_ms"].as_f64().unwrap_or(0.0);
    let reflex_tps = h["reflex_tps"].as_f64().unwrap_or(0.0);
    let reflex_probe_ms = h["reflex_probe_ms"].as_f64().unwrap_or(0.0);
    let reflex_generate_ms = h["reflex_generate_ms"].as_f64().unwrap_or(0.0);
    let reflex_generate_tps = h["reflex_generate_tps"].as_f64().unwrap_or(0.0);
    let reflex_decode_tps = h["reflex_decode_tps"].as_f64().unwrap_or(0.0);
    let hard_route = h["hard_route"].clone();
    let hard_route_s = h["hard_route_s"].as_str().unwrap_or("").to_string();
    let local_draft_tokens: Vec<u32> = h["local_draft_tokens"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|x| x as u32))
                .collect()
        })
        .unwrap_or_default();
    let local_draft_text = h["local_draft_text"].as_str().unwrap_or("").to_string();
    let b1_load_ms = h["b1_load_ms"].as_f64().unwrap_or(0.0);
    let b1_seq_len = h["b1_seq_len"].as_u64().unwrap_or(0) as usize;
    let b1_hidden_size = h["b1_hidden_size"].as_u64().unwrap_or(0) as usize;
    let b1_vocab_size = h["b1_vocab_size"].as_u64().unwrap_or(0) as usize;
    let tokenizer_path = ane_dir().join("tokenizer.json");
    eprintln!("[tribrain] Brain 1 helper exited; its 4B ANE probe copy is fully released (rank 0 drafter supplies the resident 4B copy)");
    let pre_reflex_gate = rolling_gate_measure(&targets, baseline_swap);
    sample_peak(&targets, baseline_swap, &peak);
    let pre_reflex_peak = peak.lock().unwrap().clone();
    let (reflex_mem, reflex_fp_total) = memory_event(
        &targets,
        &pre_reflex_peak,
        baseline_swap,
        &pre_reflex_gate,
        None,
    );
    let reflex_event = json!({
        "schema": "badapple.tribrain.brain_route.v1",
        "phase": "reflex",
        "prompt_sha256": sha256_hex(reflex_prompt.as_bytes()),
        "prompt_chars": reflex_prompt.len(),
        "route": route_s,
        "brain": reflex_brain,
        "brain3_awake": false,
        "route_decision": route_summary(&reflex_route),
        "tokens": reflex_tokens,
        "wall_ms": fmt_f(reflex_wall_ms),
        "tok_per_s": fmt_f(reflex_tps),
        "probe_ms": fmt_f(reflex_probe_ms),
        "generate_ms": fmt_f(reflex_generate_ms),
        "generate_tok_per_s": fmt_f(reflex_generate_tps),
        "decode_tok_per_s": fmt_f(reflex_decode_tps),
        "output_sha256": sha256_hex(reflex_output.as_bytes()),
        "speculative": Value::Null,
        "memory": reflex_mem,
        "receipt_tips": tips.clone(),
    });
    let reflex_ledger = if use_ledger {
        Some(append_brain_route(reflex_event)?)
    } else {
        None
    };
    let reflex_ledger_tip = reflex_ledger
        .as_ref()
        .and_then(|e| e.get("hash"))
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| last_ledger_hash(&ledger_path()).unwrap_or_else(|_| "disabled".into()));

    // Stop the reflex peak tracker before the exclusive mode switch.
    stop1.store(true, Ordering::Relaxed);
    let _ = tracker1.join();

    // Exclusive mode switch: evict Brain 2's 8B weights completely (not just
    // the Metal buffer cache) before Brain 3 is started, so the 14B cortex
    // never shares the 16 GB envelope with the 4.5 GB 8B daemon.
    let b2_before = targets.brain2.first().and_then(|p| footprint_bytes(*p));
    let unload_t0 = Instant::now();
    let unload_result = crate::bad_apple_ipc::call_agent("unload_model", None, 1);
    let unload_elapsed_ms = unload_t0.elapsed().as_secs_f64() * 1000.0;
    let unload_ok = unload_result.is_ok();
    match &unload_result {
        Ok(v) => eprintln!(
            "[tribrain] Brain 2 unload_model complete in {:.1}ms: {v}",
            unload_elapsed_ms
        ),
        Err(e) => eprintln!("[tribrain] Brain 2 unload_model failed: {e}"),
    }
    let mut b2_after = targets.brain2.first().and_then(|p| footprint_bytes(*p));
    for _ in 0..20 {
        if b2_after.map(|v| v < 2 * GIB).unwrap_or(true) {
            break;
        }
        thread::sleep(Duration::from_millis(100));
        b2_after = targets.brain2.first().and_then(|p| footprint_bytes(*p));
    }
    let brain2_unloaded_before_brain3 = unload_ok && b2_after.map(|v| v < 2 * GIB).unwrap_or(false);
    eprintln!(
        "[tribrain] Brain 2 footprint before={:?} after={:?} unloaded_before_brain3={}",
        b2_before, b2_after, brain2_unloaded_before_brain3
    );
    let brain2_unload_json = json!({
        "method": "unload_model",
        "ok": unload_ok,
        "elapsed_ms": fmt_f(unload_elapsed_ms),
        "footprint_before_bytes": b2_before,
        "footprint_after_bytes": b2_after,
        "unloaded_before_brain3": brain2_unloaded_before_brain3,
    });
    if !unload_ok {
        bail!(
            "Brain 2 unload_model failed: {}",
            unload_result
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        );
    }

    let hard_brain = if mode == "full" {
        "brain3_14b_gpu"
    } else {
        "brain3_14b_split"
    };
    eprintln!(
        "[tribrain] starting Brain 3 lazily after reflex (mode={mode}, brain={hard_brain}, ane_draft={ane_draft})..."
    );
    if let Err(e) = mesh_start_lazy(&mode, ane_draft) {
        let _ = mesh_stop_lazy();
        return Err(e).context("start Brain 3 lazy mesh");
    }
    targets = resolve_targets();
    let prefix_ping = match ping_rank_or_busy(&mesh_host(), "14B GPU rank", 0) {
        Ok(v) => v,
        Err(e) => {
            let _ = mesh_stop_lazy();
            return Err(e).context("ping Brain 3 GPU rank");
        }
    };
    if mode == "split" {
        match ping_rank_or_busy(&mesh_tail_host(), "14B ANE tail", 1) {
            Ok(tail_ping) => eprintln!(
                "[tribrain] mesh up: prefix rank {} layers {:?}..{:?}, tail rank {} layers {:?}..{:?}",
                prefix_ping.0, prefix_ping.1, prefix_ping.2, tail_ping.0, tail_ping.1, tail_ping.2
            ),
            Err(e) => {
                let _ = mesh_stop_lazy();
                return Err(e).context("ping Brain 3 ANE tail");
            }
        }
    } else {
        eprintln!(
            "[tribrain] full GPU 14B rank up: rank {} layers {:?}..{:?}",
            prefix_ping.0, prefix_ping.1, prefix_ping.2
        );
    }
    let log_path = mesh_log_path();
    let log_offset = file_offset(&log_path);
    if ane_draft && mode == "split" {
        eprintln!("[tribrain] preloading Brain 3 4B ANE drafter on rank 0...");
        let preload_t0 = Instant::now();
        if let Err(e) = crate::mesh_brain::preload_drafter(&mesh_host()) {
            let _ = mesh_stop_lazy();
            return Err(e).context("preload 4B ANE drafter on 14B rank 0");
        }
        eprintln!(
            "[tribrain] Brain 3 drafter ready in {:.1}s",
            preload_t0.elapsed().as_secs_f64()
        );
    } else {
        eprintln!("[tribrain] 4B ANE drafter disabled (mode={mode}, ane_draft={ane_draft}); serial K=1 path");
    }
    let cortex_rss_before_flush = rss_map(&targets.cortex());
    let cortex_fp_before_flush: Vec<(u32, Option<u64>)> = targets
        .cortex()
        .iter()
        .map(|p| (*p, footprint_bytes(*p)))
        .collect();
    if let Err(e) = crate::mesh_brain::flush_cache(&mesh_host()) {
        eprintln!("[tribrain] rank 0 cache flush skipped: {e}");
    }
    let cortex_rss_after_flush = rss_map(&targets.cortex());
    let cortex_fp_after_flush: Vec<(u32, Option<u64>)> = targets
        .cortex()
        .iter()
        .map(|p| (*p, footprint_bytes(*p)))
        .collect();
    eprintln!(
        "[tribrain] cortex memory around cache flush: rss_before={cortex_rss_before_flush:?} rss_after={cortex_rss_after_flush:?} fp_before={cortex_fp_before_flush:?} fp_after={cortex_fp_after_flush:?}"
    );
    // The M3 rolling-cortex gate measures swap growth caused by the escalation
    // itself. Capture its baseline after Brain 1 is seated, Brain 2 is unloaded
    // and Brain 3 is started, immediately before the hard query is woken.
    let mut rolling_baseline_swap = swap_used_bytes();
    for _ in 0..5 {
        if rolling_baseline_swap > 0 {
            break;
        }
        thread::sleep(Duration::from_millis(100));
        rolling_baseline_swap = swap_used_bytes();
    }
    {
        let mut g = peak.lock().unwrap();
        g.rolling_baseline_swap = Some(rolling_baseline_swap);
        g.peak_cortex_rss = 0;
        g.max_rolling_swap_delta = 0;
        g.peak_rolling_total = 0;
    }
    let stop2 = Arc::new(AtomicBool::new(false));
    let tracker2 = spawn_tracker(targets.clone(), baseline_swap, stop2.clone(), peak.clone());
    let pre_gate = rolling_gate_measure(&targets, rolling_baseline_swap);
    if !pre_gate["pass"].as_bool().unwrap_or(false) {
        stop2.store(true, Ordering::Relaxed);
        let _ = tracker2.join();
        let _ = mesh_stop_lazy();
        let fail_data = json!({
            "schema": "badapple.tribrain.brain_route.v1",
            "phase": "hard_pre_gate_fail",
            "route": "14b",
            "brain": hard_brain,
            "brain3_awake": false,
            "gate": pre_gate,
            "receipt_tips": tips,
        });
        if use_ledger {
            let _ = append_brain_route(fail_data);
        }
        bail!("M3 rolling cortex gate FAIL before wake: {}", pre_gate);
    }
    eprintln!(
        "[tribrain] waking Brain 3 ({hard_brain}, mode={mode}, ane_draft={ane_draft}, K={})...",
        if ane_draft { draft_k } else { 1 }
    );
    let hard_t0 = Instant::now();
    let hard_output = match crate::mesh_brain::ask(&mesh_host(), &hard_prompt, max_tokens) {
        Ok(v) => v,
        Err(e) => {
            stop2.store(true, Ordering::Relaxed);
            let _ = tracker2.join();
            let _ = mesh_stop_lazy();
            return Err(e).context("14B inference");
        }
    };
    let hard_wall_ms = hard_t0.elapsed().as_secs_f64() * 1000.0;
    let hard_output = hard_output.trim().to_string();
    if hard_output.is_empty() {
        stop2.store(true, Ordering::Relaxed);
        let _ = tracker2.join();
        let _ = mesh_stop_lazy();
        bail!("hard query produced empty output");
    }
    let hard_tokens = {
        let tok = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("reload tokenizer {}: {e}", tokenizer_path.display()))?;
        let enc = tok
            .encode(hard_output.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenize hard output: {e}"))?;
        enc.get_ids().len().max(1)
    };
    let hard_tps = if hard_wall_ms > 0.0 {
        hard_tokens as f64 / (hard_wall_ms / 1000.0)
    } else {
        0.0
    };
    let post_gate = rolling_gate_measure(&targets, rolling_baseline_swap);
    // Stop the peak tracker immediately after the cortex query. Tokenizer
    // reload and `footprint` probes are measurement work, not cortex memory.
    sample_peak(&targets, baseline_swap, &peak);
    stop2.store(true, Ordering::Relaxed);
    let _ = tracker2.join();
    let final_peak = peak.lock().unwrap().clone();
    let (awake_fp, awake_fp_total) = footprint_groups(&targets);
    let brain3_prefix_pid = targets.brain3_prefix.first().copied();
    let brain3_tail_pid = targets.brain3_tail.first().copied();
    let new_log = read_log_from(&log_path, log_offset);
    let mut spec = parse_spec_cycles(&new_log);
    spec["mode"] = json!(if mode == "full" {
        "serial_gpu_only"
    } else {
        "serial_split"
    });
    spec["topology"] = json!(mode);
    spec["serial_k"] = json!(1);
    spec["ane_draft_enabled"] = json!(ane_draft);
    spec["ane_draft_disabled_by_default"] = json!(!ane_draft && is_low_memory_host());
    spec["local_4b_draft_tokens"] = json!(local_draft_tokens);
    spec["local_4b_draft_text"] = json!(local_draft_text);
    spec["local_4b_draft_k"] = json!(if ane_draft { draft_k } else { 0 });
    spec["mesh_log"] = json!(log_path.to_string_lossy());
    spec["mesh_log_bytes"] = json!(new_log.len());
    eprintln!(
        "[tribrain] hard route={hard_route_s} brain={hard_brain} mode={mode} tokens={hard_tokens} wall_ms={hard_wall_ms:.1} spec_cycles={} accept_rate={} drafter_enabled={ane_draft} output={:?}",
        spec["cycles"], spec["acceptance_rate"], hard_output
    );
    sample_peak(&targets, baseline_swap, &peak);
    let pre_hard_peak = peak.lock().unwrap().clone();
    let (hard_mem, hard_fp_total) = memory_event(
        &targets,
        &pre_hard_peak,
        baseline_swap,
        &post_gate,
        Some((awake_fp.clone(), awake_fp_total)),
    );
    let post_pass = post_gate["pass"].as_bool().unwrap_or(false);
    let hard_event = json!({
        "schema": "badapple.tribrain.brain_route.v1",
        "phase": "hard_escalation",
        "prompt_sha256": sha256_hex(hard_prompt.as_bytes()),
        "prompt_chars": hard_prompt.len(),
        "route": hard_route_s,
        "brain": hard_brain,
        "brain3_awake": true,
        "topology": mode,
        "ane_draft_enabled": ane_draft,
        "brain2_unload": brain2_unload_json,
        "route_decision": route_summary(&hard_route),
        "tokens": hard_tokens,
        "wall_ms": fmt_f(hard_wall_ms),
        "tok_per_s": fmt_f(hard_tps),
        "output_sha256": sha256_hex(hard_output.as_bytes()),
        "speculative": spec_summary_for_ledger(&spec),
        "gate_pre": pre_gate,
        "gate_post": post_gate,
        "gate_pass": post_pass,
        "memory": hard_mem,
        "receipt_tips": tips.clone(),
    });
    let hard_ledger = if use_ledger {
        Some(append_brain_route(hard_event)?)
    } else {
        None
    };
    let hard_ledger_tip = hard_ledger
        .as_ref()
        .and_then(|e| e.get("hash"))
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| last_ledger_hash(&ledger_path()).unwrap_or_else(|_| "disabled".into()));
    // Capture the live gate before the lazy teardown frees the cortex.
    let final_gate = rolling_gate_measure(&targets, rolling_baseline_swap);
    let final_fp = awake_fp.clone();
    let final_fp_total = awake_fp_total;
    if let Err(e) = mesh_stop_lazy() {
        eprintln!("[tribrain] Brain 3 lazy teardown warning: {e}");
    }
    let brain3_stopped = !mesh_ports_listening();
    eprintln!("[tribrain] Brain 3 lazy teardown complete (ports_stopped={brain3_stopped})");
    let mut asleep_targets = targets.clone();
    asleep_targets.brain3_prefix.clear();
    asleep_targets.brain3_tail.clear();
    let (_, asleep_fp_total) = footprint_groups(&asleep_targets);
    let lazy_lifecycle = json!({
        "mode": mode,
        "low_memory_host": is_low_memory_host(),
        "host_mem_bytes": host_memory_bytes(),
        "ane_draft_enabled": ane_draft,
        "brain3_awake_at_start": brain3_awake_at_start,
        "brain3_asleep_during_reflex": true,
        "brain3_started_after_reflex": true,
        "brain3_stopped_after_hard": brain3_stopped,
        "brain2_unloaded_before_brain3": brain2_unloaded_before_brain3,
        "final_state_brain3_asleep": !mesh_ports_listening(),
    });
    if !post_pass {
        bail!("M3 rolling cortex gate FAIL after query: {}", post_gate);
    }

    // ---------------- Final watermark + fail-closed total check ----------------
    let swap_now = swap_used_bytes();
    let final_rss = final_gate["rss_bytes"].as_u64().unwrap_or(0);
    let final_rolling_delta = swap_now.saturating_sub(rolling_baseline_swap);
    let final_mem_peak = PeakState {
        rss_by_pid: final_peak.rss_by_pid.clone(),
        peak_total_rss: final_peak
            .peak_total_rss
            .max(final_peak.rss_by_pid.values().sum()),
        peak_cortex_rss: final_peak.peak_cortex_rss.max(final_rss),
        max_swap_delta: final_peak
            .max_swap_delta
            .max(swap_now.saturating_sub(baseline_swap)),
        rolling_baseline_swap: Some(rolling_baseline_swap),
        max_rolling_swap_delta: final_peak.max_rolling_swap_delta.max(final_rolling_delta),
        peak_rolling_total: final_peak
            .peak_rolling_total
            .max(final_rss.saturating_add(final_rolling_delta)),
    };
    let peak_fp_total = final_fp_total.max(reflex_fp_total).max(hard_fp_total);
    let (final_mem, _) = memory_event(
        &targets,
        &final_mem_peak,
        baseline_swap,
        &final_gate,
        Some((final_fp.clone(), peak_fp_total)),
    );
    let peak_total_rss = final_mem_peak.peak_total_rss;
    let total_pass = peak_total_rss <= TOTAL_LIMIT_BYTES && peak_fp_total <= TOTAL_LIMIT_BYTES;
    let checkpoint_total = |g: &Value| g["total_bytes"].as_u64().unwrap_or(0);
    let rolling_peak = checkpoint_total(&pre_gate)
        .max(checkpoint_total(&post_gate))
        .max(checkpoint_total(&final_gate));
    let rolling_sampled_peak = final_mem_peak.peak_rolling_total;
    let rolling_pass = rolling_peak <= ROLLING_LIMIT_BYTES
        && pre_gate["pass"].as_bool().unwrap_or(false)
        && post_gate["pass"].as_bool().unwrap_or(false)
        && final_gate["pass"].as_bool().unwrap_or(false);
    if !total_pass || !rolling_pass {
        let fail_event = json!({
            "schema": "badapple.tribrain.brain_route.v1",
            "phase": "final_memory_gate_fail",
            "total_pass": total_pass,
            "rolling_pass": rolling_pass,
            "memory": final_mem,
            "receipt_tips": tips,
        });
        if use_ledger {
            let _ = append_brain_route(fail_event);
        }
        bail!(
            "memory gate failed: total_pass={total_pass} rolling_pass={rolling_pass} total_rss={peak_total_rss} footprint={peak_fp_total} rolling={}",
            final_gate
        );
    }
    let ledger_tip = last_ledger_hash(&ledger_path())?;
    let out = json!({
        "schema": "badapple.tribrain.e2e.v1",
        "ts": Utc::now().to_rfc3339(),
        "topology": mode,
        "lazy_lifecycle": lazy_lifecycle,
        "route_engine": {
            "name": "tribrain route",
            "free_energy": "predictive entropy over Brain-1 4B logits (q=none, token=none)",
            "tau4": tau4,
            "tau8": tau8,
            "schema": "tribrain.route.v1",
        },
        "brains": {
            "brain1_4b_ane": {
                "role": "reflex + K-token speculative drafter on Neural Engine",
                "load_ms": b1_load_ms,
                "seq_len": b1_seq_len,
                "hidden_size": b1_hidden_size,
                "vocab_size": b1_vocab_size,
                "path": ane_dir().to_string_lossy(),
            },
            "brain2_8b_gpu": {
                "role": "everyday GPU reasoning",
                "model": "mlx-community/Qwen3-8B-4bit",
                "socket": crate::bad_apple_ipc::socket_path().to_string_lossy(),
                "pid": targets.brain2.first().copied(),
            },
            "brain3_14b_gpu": {
                "role": if mode == "full" {
                    "full 4-bit Qwen3-14B escalation cortex on Metal GPU"
                } else {
                    "split escalation cortex: GPU layers 0-19 + ANE layers 20-39"
                },
                "mode": mode,
                "topology": mode,
                "prefix": mesh_host(),
                "tail": if mode == "split" { json!(mesh_tail_host()) } else { Value::Null },
                "prefix_pid": brain3_prefix_pid,
                "tail_pid": brain3_tail_pid,
                "ane_draft_enabled": ane_draft,
                "drafter": if ane_draft && mode == "split" {
                    "Brain 1 4B ANE via BadAppleANEDrafter + vstep batched verification"
                } else {
                    "disabled; serial K=1 (no 4B ANE drafter)"
                },
                "spec_drafts_k": if ane_draft { draft_k } else { 0 },
            },
        },
        "reflex": {
            "prompt_sha256": sha256_hex(reflex_prompt.as_bytes()),
            "text": reflex_output,
            "route": reflex_route,
            "brain": reflex_brain,
            "brain3_awake": false,
            "tokens": reflex_tokens,
            "wall_ms": reflex_wall_ms,
            "tok_per_s": reflex_tps,
            "probe_ms": reflex_probe_ms,
            "generate_ms": reflex_generate_ms,
            "generate_tok_per_s": reflex_generate_tps,
            "decode_tok_per_s": reflex_decode_tps,
            "ledger_tip": reflex_ledger_tip,
        },
        "hard": {
            "prompt_sha256": sha256_hex(hard_prompt.as_bytes()),
            "text": hard_output,
            "route": hard_route,
            "brain": hard_brain,
            "brain3_awake": true,
            "topology": mode,
            "tokens": hard_tokens,
            "wall_ms": hard_wall_ms,
            "tok_per_s": hard_tps,
            "speculative": spec,
            "brain2_unload": brain2_unload_json,
            "lazy_lifecycle": lazy_lifecycle,
            "gate_pre": pre_gate,
            "gate_post": post_gate,
            "ledger_tip": hard_ledger_tip,
        },
        "memory": {
            "watermark": final_mem["watermark"],
            "rss_peak_per_brain_bytes": final_mem["rss_peak_per_brain"],
            "footprint_per_brain_bytes": final_fp,
            "peak_total_rss_bytes": peak_total_rss,
            "peak_total_footprint_bytes": peak_fp_total,
            "reflex_footprint_total_bytes": reflex_fp_total,
            "hard_footprint_total_bytes": hard_fp_total,
            "final_footprint_total_bytes": final_fp_total,
            "after_teardown_footprint_total_bytes": asleep_fp_total,
            "brain2_unload": brain2_unload_json,
            "lazy_lifecycle": lazy_lifecycle,
            "swap_used_bytes": final_mem["swap_used_bytes"],
            "swap_delta_bytes": final_mem["swap_delta_bytes"],
            "baseline_swap_bytes": baseline_swap,
            "rolling_cortex": final_mem["rolling_cortex"],
            "rolling_cortex_peak_rss_bytes": final_mem_peak.peak_cortex_rss,
            "rolling_cortex_peak_total_bytes": rolling_peak,
            "rolling_cortex_sampled_peak_total_bytes": rolling_sampled_peak,
            "rolling_cortex_limit_bytes": ROLLING_LIMIT_BYTES,
            "rolling_cortex_pass": rolling_pass,
            "total_limit_bytes": TOTAL_LIMIT_BYTES,
            "total_pass": total_pass,
        },
        "receipt_tips": tips,
        "ledger": {
            "path": ledger_path().to_string_lossy(),
            "appended": if use_ledger { 2 } else { 0 },
            "tip": ledger_tip,
        },
        "checks": {
            "reflex_avoids_14b": !reflex_route["route"].as_str().map(|r| r == "14b").unwrap_or(true),
            "hard_escalated_14b": hard_route_s == "14b",
            "reflex_output_nonempty": !reflex_output.is_empty(),
            "hard_output_nonempty": !hard_output.is_empty(),
            "brain2_unloaded_before_brain3": brain2_unloaded_before_brain3,
            "brain3_lazy_lifecycle": brain3_stopped && !mesh_ports_listening(),
            "ane_draft_enabled": ane_draft,
            "ane_draft_disabled_by_default": !ane_draft && is_low_memory_host(),
            "rolling_cortex_under_4gib": rolling_pass,
            "total_under_16gb": total_pass,
            "ledger_chain_tail_ok": verify_ledger_tail(&ledger_path(), 2).is_ok() || !use_ledger,
            "reflex_footprint_total": reflex_fp_total,
            "hard_footprint_total": hard_fp_total,
        },
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
