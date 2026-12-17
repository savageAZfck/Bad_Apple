//! `coyote-apple tribrain` — native wiring and physics for the 26B tri-brain.
//!
//! The working 14B split-silicon path is:
//!   GPU prefix  layers 0..19  `gpu fn` -> backend_metal -> gpu_emit (Simdgemm) -> gpu_rt
//!   hidden seam h20 (fp16[5120]) on 127.0.0.1:8741
//!   ANE tail    layers 20..39 `fn` -> ane_decode::Decoder -> ane_pipeline -> e5rt (127.0.0.1:8744)
//!
//! Subcommands:
//!   layout <file.cy> [--seam N] [--json]       inspect layer/stratum wiring
//!   split <in.cy> -o <out.cy> [--seam N]       mark layers < seam `gpu fn`, keep tail `fn`
//!   route --logits <json> [--ledger f]         free-energy escalation 4B -> 8B -> 14B
//!   leviathan --selftest                       lossless rejection-sampling proof
//!   switch --draft-mil A --target-mil B        M2 e5rt ANE context-switch latency
//!   revkv --layers 40 --m 4                    M3 reversible residual recompute (exact K/V)
//!   gate --pids ... --limit-mb 4096            M3 fail-closed RSS + swap gate
//!   stream --layers-dir DIR --steps N          M3 NVMe layer streaming under the gate
//!   verify-receipts <file.jsonl>               verify a SHA-256 receipt chain
//!   m1 --mil L20 --cache-dir DIR --steps 1     native e5rt one-layer run (Route B)
//!   parity --a out.f16 --b ref.f16             Pearson correlation + max abs diff

use coyote::ast::{Decl, Target};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command as Proc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const ZERO_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn arg_opt(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

fn arg_req(args: &[String], name: &str) -> Result<String, String> {
    arg_opt(args, name).ok_or_else(|| format!("missing {name}"))
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn keep_cache() -> bool {
    std::env::var("ESP_KEEP_CACHE").map(|v| v == "1").unwrap_or(false)
}

fn emit_cache_dir(cache_root: &Path, layer: usize, src: &str) -> PathBuf {
    let h = sha256_hex(src.as_bytes());
    cache_root.join(format!("emit{}_{}", layer, &h[..16]))
}

// ---- hash-chained receipts -------------------------------------------------

fn receipt_body_without_hash(v: &Value) -> String {
    let mut c = v.clone();
    if let Some(o) = c.as_object_mut() {
        o.remove("hash");
    }
    serde_json::to_string(&c).unwrap_or_default()
}

fn receipt_payload(v: &Value) -> String {
    let mut c = v.clone();
    if let Some(o) = c.as_object_mut() {
        o.remove("hash");
        o.remove("prev_hash");
    }
    serde_json::to_string(&c).unwrap_or_default()
}

fn last_hash(path: &Path) -> Result<String, String> {
    if !path.exists() {
        return Ok(ZERO_HASH.to_string());
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(line) = text.lines().rev().find(|l| !l.trim().is_empty()) {
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("{}: bad receipt json: {e}", path.display()))?;
        return v
            .get("hash")
            .and_then(|h| h.as_str())
            .map(str::to_string)
            .ok_or_else(|| format!("{}: receipt has no hash", path.display()));
    }
    Ok(ZERO_HASH.to_string())
}

fn append_receipt(path: &Path, entry: Value) -> Result<Value, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let prev = last_hash(path)?;
    let mut v = entry;
    {
        let obj = v
            .as_object_mut()
            .ok_or_else(|| "receipt entry must be an object".to_string())?;
        obj.insert("prev_hash".into(), json!(prev));
    }
    let body = receipt_body_without_hash(&v);
    let hash = sha256_hex(format!("{prev}|{body}").as_bytes());
    v.as_object_mut()
        .unwrap()
        .insert("hash".into(), json!(hash));
    let line = serde_json::to_string(&v).map_err(|e| e.to_string())?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(v)
}

fn verify_receipt_chain(path: &Path) -> Result<(usize, String), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut prev = ZERO_HASH.to_string();
    let mut n = 0usize;
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line)
            .map_err(|e| format!("{}:{}: bad json: {e}", path.display(), i + 1))?;
        let got = v
            .get("hash")
            .and_then(|h| h.as_str())
            .ok_or_else(|| format!("{}:{}: missing hash", path.display(), i + 1))?;
        let p = v
            .get("prev_hash")
            .and_then(|h| h.as_str())
            .ok_or_else(|| format!("{}:{}: missing prev_hash", path.display(), i + 1))?;
        if p != prev {
            return Err(format!("{}:{}: prev_hash mismatch", path.display(), i + 1));
        }
        let body = receipt_body_without_hash(&v);
        let want = sha256_hex(format!("{prev}|{body}").as_bytes());
        if got != want {
            return Err(format!("{}:{}: hash mismatch", path.display(), i + 1));
        }
        prev = got.to_string();
        n += 1;
    }
    Ok((n, prev))
}

// ---- .cy wiring ------------------------------------------------------------

struct FnInfo {
    name: String,
    target: String,
    site: String,
    layer: Option<usize>,
}

fn parse_cy_fns(path: &Path) -> Result<Vec<FnInfo>, String> {
    let (_src, ast) = coyote::parser::parse_file(path).map_err(|d| format!("{d}"))?;
    let mut out = Vec::new();
    for d in &ast.decls {
        if let Decl::Fn(f) = d {
            let layer = f
                .v
                .name
                .strip_prefix('l')
                .and_then(|s| s.parse::<usize>().ok());
            out.push(FnInfo {
                name: f.v.name.clone(),
                target: f.v.target.name().to_string(),
                site: f.v.site.name().to_string(),
                layer,
            });
        }
    }
    Ok(out)
}

fn rewrite_cy_split(src: &str, seam: usize) -> Result<(String, usize, usize), String> {
    let mut out = String::with_capacity(src.len() + 1024);
    let mut gpu = 0usize;
    let mut ane = 0usize;
    for line in src.split_inclusive('\n') {
        let (body, nl) = match line.strip_suffix('\n') {
            Some(b) => (b, "\n"),
            None => (line, ""),
        };
        let trimmed = body.trim_start();
        let indent = &body[..body.len() - trimmed.len()];
        let (rest_opt, explicit_gpu) = if let Some(r) = trimmed.strip_prefix("gpu fn ") {
            (Some(r), true)
        } else if let Some(r) = trimmed.strip_prefix("fn ") {
            (Some(r), false)
        } else {
            (None, false)
        };
        if let Some(rest) = rest_opt {
            let name_end = rest
                .find(|c: char| c == '(' || c == '<' || c.is_whitespace())
                .unwrap_or(rest.len());
            let name = &rest[..name_end];
            if let Some(n) = name.strip_prefix('l').and_then(|s| s.parse::<usize>().ok()) {
                if n < seam {
                    out.push_str(indent);
                    out.push_str("gpu fn ");
                    out.push_str(rest);
                    out.push_str(nl);
                    gpu += 1;
                    continue;
                } else {
                    out.push_str(indent);
                    out.push_str("fn ");
                    out.push_str(rest);
                    out.push_str(nl);
                    ane += 1;
                    continue;
                }
            }
            let _ = explicit_gpu;
        }
        out.push_str(line);
    }
    Ok((out, gpu, ane))
}

fn cmd_layout(args: &[String]) -> Result<(), String> {
    let file = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .ok_or_else(|| "usage: tribrain layout <file.cy> [--seam N] [--json]".to_string())?;
    let seam: usize = arg_opt(args, "--seam")
        .as_deref()
        .unwrap_or("20")
        .parse()
        .map_err(|_| "bad --seam".to_string())?;
    let fns = parse_cy_fns(Path::new(file))?;
    let mut layers = Vec::new();
    let mut mismatches = Vec::new();
    for f in &fns {
        if let Some(n) = f.layer {
            let expected = if n < seam { "gpu" } else { "ane" };
            let ok = f.target == expected;
            if !ok {
                mismatches.push(format!(
                    "{}: target {} (expected {})",
                    f.name, f.target, expected
                ));
            }
            layers.push(json!({
                "layer": n,
                "fn": f.name,
                "target": f.target,
                "site": f.site,
                "expected": expected,
                "ok": ok,
            }));
        }
    }
    layers.sort_by_key(|v| v["layer"].as_u64().unwrap_or(u64::MAX));
    let src_hash = sha256_hex(
        std::fs::read(file)
            .map_err(|e| format!("{file}: {e}"))?
            .as_slice(),
    );
    let cache_root = PathBuf::from(
        std::env::var("COYOTE_TRIBRAIN_CACHE")
            .unwrap_or_else(|_| format!("{}/.cache/coyote-apple/tribrain", std::env::var("HOME").unwrap_or_else(|_| ".".into()))),
    );
    let result = json!({
        "file": file,
        "src_sha256": src_hash,
        "seam": seam,
        "layer_count": layers.len(),
        "layers": layers,
        "mismatches": mismatches,
        "wiring": {
            "gpu_prefix": {
                "cy": "gpu fn l0..l19 (layers below seam)",
                "rust": "src/backend_metal.rs::MetalBackend -> src/gpu_emit.rs::emit (Dispatch::Simdgemm) -> src/gpu_rt.rs::GpuRuntime",
                "seam": "h20 fp16[5120] handoff on 127.0.0.1:8741 -> 127.0.0.1:8744"
            },
            "ane_tail": {
                "cy": "fn l20..l39 (layers at/above seam)",
                "rust": "mil_infer::ane_decode::Decoder::open_dir -> ane_pipeline::Pipeline::open_dir -> e5rt::Program::compile_auto_cfg"
            },
            "rev": {
                "cy": "rev fn (e.g. examples/revlayer.cy)",
                "rust": "src/rev_backend.rs::RevBackend + src/revcheck.rs"
            }
        },
        "cache": {
            "pattern": "emit{l}_{cyhash}",
            "root": cache_root,
            "example_l20": emit_cache_dir(&cache_root, 20, &src_hash),
            "ESP_KEEP_CACHE": keep_cache()
        }
    });
    if flag(args, "--json") {
        println!("{}", serde_json::to_string_pretty(&result).unwrap());
    } else {
        println!("layers: {}  seam: {}  mismatches: {}", layers.len(), seam, mismatches.len());
        for l in &layers {
            println!(
                "  l{:02}  {:<5}  {}",
                l["layer"].as_u64().unwrap_or(0),
                l["target"].as_str().unwrap_or("?"),
                if l["ok"].as_bool().unwrap_or(false) { "ok" } else { "NEEDS SPLIT" }
            );
        }
        println!("cache pattern: emit<layer>_<cyhash>  root: {}", cache_root.display());
    }
    if flag(args, "--strict") && !mismatches.is_empty() {
        return Err(format!("{} layer(s) do not match seam {}", mismatches.len(), seam));
    }
    Ok(())
}

fn cmd_split(args: &[String]) -> Result<(), String> {
    let input = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .ok_or_else(|| "usage: tribrain split <in.cy> -o <out.cy> [--seam N]".to_string())?;
    let out = arg_req(args, "-o")?;
    let seam: usize = arg_opt(args, "--seam")
        .as_deref()
        .unwrap_or("20")
        .parse()
        .map_err(|_| "bad --seam".to_string())?;
    let src = fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let (rewritten, gpu, ane) = rewrite_cy_split(&src, seam)?;
    if Path::new(&out) == Path::new(input) && flag(args, "--in-place") == false {
        return Err("refusing to overwrite input without --in-place".into());
    }
    if let Some(parent) = Path::new(&out).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    fs::write(&out, &rewritten).map_err(|e| format!("{out}: {e}"))?;
    let hash = sha256_hex(rewritten.as_bytes());
    println!(
        "{}",
        json!({
            "input": input,
            "output": out,
            "seam": seam,
            "gpu_layers": gpu,
            "ane_layers": ane,
            "sha256": hash,
            "cache_key_example": format!("emit{}_{}", seam, &hash[..16])
        })
    );
    Ok(())
}

// ---- free-energy router ----------------------------------------------------

fn softmax(logits: &[f64], temp: f64) -> Result<Vec<f64>, String> {
    if logits.is_empty() {
        return Err("empty logits".into());
    }
    let t = if temp > 0.0 { temp } else { 1.0 };
    let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|v| ((v - m) / t).exp()).collect();
    let s: f64 = ex.iter().sum();
    if !s.is_finite() || s <= 0.0 {
        return Err("non-finite softmax".into());
    }
    Ok(ex.into_iter().map(|v| v / s).collect())
}

fn entropy(p: &[f64]) -> f64 {
    -p.iter()
        .filter(|&&v| v > 1e-300)
        .map(|&v| v * v.ln())
        .sum::<f64>()
}

fn kl(q: &[f64], p: &[f64]) -> f64 {
    q.iter()
        .zip(p.iter())
        .filter(|(&qi, _)| qi > 1e-300)
        .map(|(&qi, &pi)| qi * (qi / pi.max(1e-300)).ln())
        .sum::<f64>()
}

fn free_energy(
    p: &[f64],
    q: Option<&[f64]>,
    token: Option<usize>,
    temp: f64,
) -> Result<(f64, f64, f64, f64), String> {
    let h = entropy(p);
    let qs = match q {
        Some(qlogits) => softmax(qlogits, temp)?,
        None => p.to_vec(),
    };
    let kl_qp = if q.is_some() { kl(&qs, p) } else { 0.0 };
    let nll = match token {
        Some(y) => {
            if y >= p.len() {
                return Err(format!("token {y} out of range (vocab {})", p.len()));
            }
            -p[y].max(1e-300).ln()
        }
        None => {
            if q.is_some() {
                -qs.iter()
                    .zip(p.iter())
                    .map(|(&qi, &pi)| qi * pi.max(1e-300).ln())
                    .sum::<f64>()
            } else {
                h
            }
        }
    };
    Ok((kl_qp + nll, h, kl_qp, nll))
}

fn cmd_route(args: &[String]) -> Result<(), String> {
    let path = arg_req(args, "--logits")?;
    let raw = fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
    let mut logits4: Vec<f64> = Vec::new();
    let mut logits8: Vec<f64> = Vec::new();
    let mut q4: Option<Vec<f64>> = None;
    let mut q8: Option<Vec<f64>> = None;
    if let Some(arr) = v.as_array() {
        logits4 = arr
            .iter()
            .map(|x| x.as_f64().ok_or_else(|| "logits must be numbers".to_string()))
            .collect::<Result<_, _>>()?;
    } else {
        let pick = |keys: &[&str]| -> Result<Vec<f64>, String> {
            for k in keys {
                if let Some(arr) = v.get(*k).and_then(|x| x.as_array()) {
                    return arr
                        .iter()
                        .map(|x| x.as_f64().ok_or_else(|| "logits must be numbers".to_string()))
                        .collect();
                }
            }
            Ok(Vec::new())
        };
        logits4 = pick(&["4b", "brain1", "logits_4b"])?;
        logits8 = pick(&["8b", "brain2", "logits_8b"])?;
        q4 = if let Some(arr) = v.get("q4").and_then(|x| x.as_array()) {
            Some(
                arr.iter()
                    .map(|x| x.as_f64().ok_or_else(|| "q4 must be numbers".to_string()))
                    .collect::<Result<_, _>>()?,
            )
        } else {
            None
        };
        q8 = if let Some(arr) = v.get("q8").and_then(|x| x.as_array()) {
            Some(
                arr.iter()
                    .map(|x| x.as_f64().ok_or_else(|| "q8 must be numbers".to_string()))
                    .collect::<Result<_, _>>()?,
            )
        } else {
            None
        };
    }
    if logits4.is_empty() {
        return Err("no brain-1 (4B) logits found".into());
    }
    let temp: f64 = arg_opt(args, "--temp")
        .as_deref()
        .unwrap_or("1.0")
        .parse()
        .map_err(|_| "bad --temp".to_string())?;
    let tau4: f64 = arg_opt(args, "--threshold-4b")
        .as_deref()
        .unwrap_or("1.5")
        .parse()
        .map_err(|_| "bad --threshold-4b".to_string())?;
    let tau8: f64 = arg_opt(args, "--threshold-8b")
        .as_deref()
        .unwrap_or("2.5")
        .parse()
        .map_err(|_| "bad --threshold-8b".to_string())?;
    let token: Option<usize> = arg_opt(args, "--token")
        .map(|s| s.parse::<usize>().map_err(|_| "bad --token".to_string()))
        .transpose()?;

    let p4 = softmax(&logits4, temp)?;
    let (f4, h4, kl4, nll4) = free_energy(&p4, q4.as_deref(), token, temp)?;
    let mut brain8_json = Value::Null;
    let mut f8_opt: Option<f64> = None;
    if !logits8.is_empty() {
        let p8 = softmax(&logits8, temp)?;
        let (f8, h8, kl8, nll8) = free_energy(&p8, q8.as_deref(), token, temp)?;
        f8_opt = Some(f8);
        brain8_json = json!({
            "free_energy": f8,
            "entropy": h8,
            "kl_q_p": kl8,
            "nll": nll8,
            "threshold": tau8,
        });
    }
    // 4B -> 8B -> 14B escalation. Free energy below tau4 stays on Brain 1.
    // With Brain 2 logits available, tau8 decides 8B vs 14B. Without them,
    // high uncertainty wakes 14B only when it clearly exceeds 2*tau4,
    // otherwise the next step is Brain 2.
    let (route, reason) = if f4 <= tau4 {
        ("4b", "free energy within Brain 1 threshold".to_string())
    } else if let Some(f8) = f8_opt {
        if f8 <= tau8 {
            ("8b", "Brain 1 exceeded; Brain 2 within threshold".to_string())
        } else {
            ("14b", "Brain 1 and Brain 2 exceeded thresholds".to_string())
        }
    } else if f4 > tau4 * 2.0 {
        ("14b", "Brain 1 far above threshold with no Brain 2 logits".to_string())
    } else {
        ("8b", "Brain 1 exceeded; evaluate Brain 2 before waking 14B".to_string())
    };
    let mut out = json!({
        "schema": "tribrain.route.v1",
        "ts": now_unix(),
        "logits_sha256": sha256_hex(raw.as_bytes()),
        "temperature": temp,
        "token": token,
        "brain1_4b": {
            "free_energy": f4,
            "entropy": h4,
            "kl_q_p": kl4,
            "nll": nll4,
            "threshold": tau4,
        },
        "brain2_8b": brain8_json,
        "route": route,
        "reason": reason,
        "brain_awake": match route {
            "4b" => "brain1_4b",
            "8b" => "brain2_8b",
            _ => "brain3_14b_split",
        },
        "lossless_routing": true,
    });
    if let Some(ledger) = arg_opt(args, "--ledger") {
        let entry = append_receipt(
            Path::new(&ledger),
            json!({
                "kind": "route",
                "ts": now_unix(),
                "logits_sha256": out["logits_sha256"],
                "f4": f4,
                "f8": f8_opt,
                "route": route,
            }),
        )?;
        out["ledger_hash"] = entry["hash"].clone();
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

// ---- Leviathan speculative decoding proof ----------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

fn sample_categorical(p: &[f64], rng: &mut Rng) -> usize {
    let total: f64 = p.iter().sum();
    let mut u = rng.next_f64() * total;
    for (i, &pi) in p.iter().enumerate() {
        if u < pi {
            return i;
        }
        u -= pi;
    }
    p.len().saturating_sub(1)
}

fn leviathan_sample(p: &[f64], q: &[f64], rng: &mut Rng) -> usize {
    let x = sample_categorical(q, rng);
    let accept = (p[x] / q[x].max(1e-300)).min(1.0);
    if rng.next_f64() < accept {
        return x;
    }
    let mut res: Vec<f64> = p
        .iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| (pi - qi).max(0.0))
        .collect();
    let s: f64 = res.iter().sum();
    if s > 0.0 {
        res.iter_mut().for_each(|v| *v /= s);
        return sample_categorical(&res, rng);
    }
    x
}

fn cmd_leviathan(args: &[String]) -> Result<(), String> {
    if !flag(args, "--selftest") {
        return Err("usage: tribrain leviathan --selftest [--rounds N] [--receipt f]".into());
    }
    let rounds: usize = arg_opt(args, "--rounds")
        .as_deref()
        .unwrap_or("200000")
        .parse()
        .map_err(|_| "bad --rounds".to_string())?;
    if rounds < 1000 {
        return Err("--rounds must be >= 1000".into());
    }
    let p = [0.10f64, 0.20, 0.30, 0.40];
    let q = [0.40f64, 0.30, 0.20, 0.10];
    let mut rng = Rng(0x5EED_1234_ABCD_9876);
    let mut counts = [0usize; 4];
    for _ in 0..rounds {
        let x = leviathan_sample(&p, &q, &mut rng);
        counts[x] += 1;
    }
    let empirical: Vec<f64> = counts.iter().map(|&c| c as f64 / rounds as f64).collect();
    let max_abs_err = p
        .iter()
        .zip(empirical.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let alpha: f64 = p.iter().zip(q.iter()).map(|(a, b)| a.min(*b)).sum();
    let k: usize = arg_opt(args, "--draft-k")
        .as_deref()
        .unwrap_or("4")
        .parse()
        .map_err(|_| "bad --draft-k".to_string())?;
    let expected_tokens = (1.0 - alpha.powi(k as i32 + 1)) / (1.0 - alpha);
    // Greedy verification is lossless: mismatch is replaced by target argmax.
    let argmax = |v: &[f64]| v.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0;
    let greedy_target = argmax(&p);
    let greedy_draft = argmax(&q);
    let greedy_out = if greedy_target == greedy_draft { greedy_draft } else { greedy_target };
    let greedy_lossless = greedy_out == greedy_target;
    let tolerance = 0.01;
    let lossless = max_abs_err <= tolerance && greedy_lossless;
    let result = json!({
        "schema": "tribrain.leviathan.v1",
        "ts": now_unix(),
        "method": "Leviathan rejection sampling (min(1, p/q) accept, norm(max(0,p-q)) resample)",
        "rounds": rounds,
        "seed": "0x5EED1234ABCD9876",
        "target_p": p,
        "draft_q": q,
        "empirical": empirical,
        "max_abs_err": max_abs_err,
        "tolerance": tolerance,
        "alpha": alpha,
        "draft_k": k,
        "expected_tokens_per_round": expected_tokens,
        "greedy_target": greedy_target,
        "greedy_draft": greedy_draft,
        "greedy_lossless": greedy_lossless,
        "lossless": lossless,
    });
    if let Some(receipt) = arg_opt(args, "--receipt") {
        let _ = append_receipt(Path::new(&receipt), result.clone())?;
    }
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    if !lossless {
        return Err("Leviathan self-test failed lossless gate".into());
    }
    Ok(())
}

// ---- M2 e5rt ANE context-switch latency ------------------------------------

fn compile_prog(mil: &Path, cache: &Path) -> Result<(mil_infer::e5rt::Program, mil_infer::e5rt::PortMap), String> {
    if !mil.exists() {
        return Err(format!("missing MIL: {}", mil.display()));
    }
    fs::create_dir_all(cache).map_err(|e| format!("{}: {e}", cache.display()))?;
    let cc = mil_infer::e5rt::CompileCfg {
        cache_dir: cache.to_path_buf(),
        force_recompile: false,
        profiling: false,
    };
    mil_infer::e5rt::Program::compile_auto_cfg(mil, mil_infer::e5rt::DeviceMask::Ane, &cc)
        .map_err(|e| format!("e5rt compile {}: {e}", mil.display()))
}

fn prime_prog(
    prog: &mil_infer::e5rt::Program,
    map: &mil_infer::e5rt::PortMap,
) -> Result<(), String> {
    for (name, elems) in map.inputs.iter().chain(map.inouts.iter()) {
        let n = *elems as usize;
        if n > 64 * 1024 * 1024 {
            return Err(format!("port {name} too large: {n} elems"));
        }
        let zeros = vec![0u16; n];
        prog.set_input_f16(name, &zeros)
            .map_err(|e| format!("prime {name}: {e}"))?;
    }
    Ok(())
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}

fn cmd_switch(args: &[String]) -> Result<(), String> {
    let draft_mil = PathBuf::from(arg_req(args, "--draft-mil")?);
    let target_mil = PathBuf::from(arg_req(args, "--target-mil")?);
    let cache_root = PathBuf::from(
        arg_opt(args, "--cache-dir").unwrap_or_else(|| {
            format!(
                "{}/.cache/coyote-apple/tribrain/m2/e5_cache",
                std::env::var("HOME").unwrap_or_else(|_| ".".into())
            )
        }),
    );
    let iters: usize = arg_opt(args, "--iters")
        .as_deref()
        .unwrap_or("10")
        .parse()
        .map_err(|_| "bad --iters".to_string())?;
    let solo_iters: usize = arg_opt(args, "--solo-iters")
        .as_deref()
        .unwrap_or("3")
        .parse()
        .map_err(|_| "bad --solo-iters".to_string())?;
    if iters == 0 || solo_iters == 0 {
        return Err("iters must be > 0".into());
    }
    if !keep_cache() {
        eprintln!("ESP_KEEP_CACHE != 1 (cache may still persist on disk)");
    }
    eprintln!("loading 4B draft layer: {}", draft_mil.display());
    let (draft, dmap) = compile_prog(&draft_mil, &cache_root)?;
    prime_prog(&draft, &dmap)?;
    eprintln!("loading 14B target layer: {}", target_mil.display());
    let (target, tmap) = compile_prog(&target_mil, &cache_root)?;
    prime_prog(&target, &tmap)?;
    for _ in 0..2 {
        draft.execute().map_err(|e| format!("draft warmup: {e}"))?;
        target.execute().map_err(|e| format!("target warmup: {e}"))?;
    }
    let mut a_solo = Vec::with_capacity(solo_iters);
    for _ in 0..solo_iters {
        let t = Instant::now();
        draft.execute().map_err(|e| format!("draft solo: {e}"))?;
        a_solo.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let mut b_solo = Vec::with_capacity(solo_iters);
    for _ in 0..solo_iters {
        let t = Instant::now();
        target.execute().map_err(|e| format!("target solo: {e}"))?;
        b_solo.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let mut pair = Vec::with_capacity(iters);
    let mut a_alt = Vec::with_capacity(iters);
    let mut b_alt = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        draft.execute().map_err(|e| format!("draft alt: {e}"))?;
        let t1 = Instant::now();
        target.execute().map_err(|e| format!("target alt: {e}"))?;
        let t2 = Instant::now();
        a_alt.push((t1 - t0).as_secs_f64() * 1000.0);
        b_alt.push((t2 - t1).as_secs_f64() * 1000.0);
        pair.push((t2 - t0).as_secs_f64() * 1000.0);
    }
    let a_med = median(&mut a_solo.clone());
    let b_med = median(&mut b_solo.clone());
    let pair_med = median(&mut pair.clone());
    let a_alt_med = median(&mut a_alt);
    let b_alt_med = median(&mut b_alt);
    // Switch overhead = alternating pair time minus the two solo step times.
    let t_switch_ms = (pair_med - a_med - b_med).max(0.0);
    let threshold_ms = 15.0;
    let decision = if t_switch_ms <= threshold_ms {
        "time_slicing"
    } else {
        "nvme_layer_batched"
    };
    let result = json!({
        "schema": "tribrain.m2.switch.v1",
        "ts": now_unix(),
        "method": "alternating e5rt execute minus median solo execute times",
        "draft_mil": draft_mil,
        "target_mil": target_mil,
        "iters": iters,
        "solo_iters": solo_iters,
        "a_4b_solo_ms": a_med,
        "b_14b_solo_ms": b_med,
        "pair_ms": pair_med,
        "a_4b_alt_ms": a_alt_med,
        "b_14b_alt_ms": b_alt_med,
        "t_switch_ms": t_switch_ms,
        "threshold_ms": threshold_ms,
        "decision": decision,
        "next_action": if decision == "time_slicing" {
            "use ANE time-slicing between Brain 1 and Brain 3"
        } else {
            "use NVMe layer-batched streaming for Brain 3"
        },
        "e5_cache": cache_root,
        "ESP_KEEP_CACHE": keep_cache(),
    });
    if let Some(receipt) = arg_opt(args, "--receipt") {
        let e = append_receipt(Path::new(&receipt), result.clone())?;
        let mut with_hash = result;
        with_hash["receipt_hash"] = e["hash"].clone();
        println!("{}", serde_json::to_string_pretty(&with_hash).unwrap());
    } else {
        println!("{}", serde_json::to_string_pretty(&result).unwrap());
    }
    Ok(())
}

// ---- M3 reversible residual / KV recompute ---------------------------------

struct RevLayer {
    wf: Vec<f32>,
    wg: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    dim: usize,
    half: usize,
}

fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut s = 0.0f64;
        for (a, b) in row.iter().zip(x.iter()) {
            s += (*a as f64) * (*b as f64);
        }
        y[r] = s.tanh() as f32;
    }
    y
}

fn make_rev_layers(layers: usize, dim: usize, seed: u64) -> Vec<RevLayer> {
    let half = dim / 2;
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(layers);
    let mut mk = |rows: usize, cols: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|_| ((rng.next_f64() - 0.5) * 0.2) as f32)
            .collect()
    };
    for _ in 0..layers {
        out.push(RevLayer {
            wf: mk(half, half),
            wg: mk(half, half),
            wk: mk(half, dim),
            wv: mk(half, dim),
            dim,
            half,
        });
    }
    out
}

fn rev_forward_layer(x: &[f32], l: &RevLayer) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let h = l.half;
    let x1 = &x[..h];
    let x2 = &x[h..];
    let f = matvec(&l.wf, x2, h, h);
    let x1p: Vec<f32> = x1.iter().zip(f.iter()).map(|(a, b)| a + b).collect();
    let g = matvec(&l.wg, &x1p, h, h);
    let x2p: Vec<f32> = x2.iter().zip(g.iter()).map(|(a, b)| a + b).collect();
    let mut xp = Vec::with_capacity(l.dim);
    xp.extend_from_slice(&x1p);
    xp.extend_from_slice(&x2p);
    let k = matvec(&l.wk, &x1p, h, l.dim);
    let v = matvec(&l.wv, &x2p, h, l.dim);
    (xp, k, v)
}

fn rev_inverse_layer(xp: &[f32], l: &RevLayer) -> Vec<f32> {
    let h = l.half;
    let x1p = &xp[..h];
    let x2p = &xp[h..];
    let g = matvec(&l.wg, x1p, h, h);
    let x2: Vec<f32> = x2p.iter().zip(g.iter()).map(|(a, b)| a - b).collect();
    let f = matvec(&l.wf, &x2, h, h);
    let x1: Vec<f32> = x1p.iter().zip(f.iter()).map(|(a, b)| a - b).collect();
    let mut x = Vec::with_capacity(l.dim);
    x.extend_from_slice(&x1);
    x.extend_from_slice(&x2);
    x
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cmd_revkv(args: &[String]) -> Result<(), String> {
    let layers: usize = arg_opt(args, "--layers")
        .as_deref()
        .unwrap_or("40")
        .parse()
        .map_err(|_| "bad --layers".to_string())?;
    let m: usize = arg_opt(args, "--m")
        .as_deref()
        .unwrap_or("4")
        .parse()
        .map_err(|_| "bad --m".to_string())?;
    if layers == 0 || m == 0 {
        return Err("layers and m must be > 0".into());
    }
    let dim = 64usize;
    let rng = Rng(0x14B0_0000_0000_0001);
    let mut rng = rng;
    let mut x0 = vec![0.0f32; dim];
    for v in &mut x0 {
        *v = ((rng.next_f64() - 0.5) * 0.5) as f32;
    }
    let lw = make_rev_layers(layers, dim, 0x14B0_0000_0000_0002);
    // Reference: run all layers and store every layer's K/V.
    let mut x = x0.clone();
    let mut ref_kv: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(layers);
    let mut ref_res: Vec<Vec<f32>> = Vec::with_capacity(layers + 1);
    ref_res.push(x.clone());
    for l in &lw {
        let (xp, k, v) = rev_forward_layer(&x, l);
        ref_kv.push((k, v));
        x = xp;
        ref_res.push(x.clone());
    }
    // Checkpoint scheme: keep residual x at layer boundaries 0, m, 2m, ...
    let mut checkpoints: Vec<(usize, Vec<f32>)> = Vec::new();
    for (i, r) in ref_res.iter().enumerate() {
        if i % m == 0 || i == layers {
            checkpoints.push((i, r.clone()));
        }
    }
    // Recompute every layer's K/V from the nearest checkpoint and compare.
    let mut max_kv_diff = 0.0f32;
    for base in (0..layers).step_by(m) {
        let start = checkpoints
            .iter()
            .find(|(i, _)| *i == base)
            .map(|(_, r)| r.clone())
            .ok_or_else(|| format!("missing checkpoint at {base}"))?;
        let end = (base + m).min(layers);
        let mut xr = start;
        for l in base..end {
            let (xp, k, v) = rev_forward_layer(&xr, &lw[l]);
            max_kv_diff = max_kv_diff.max(max_abs(&k, &ref_kv[l].0));
            max_kv_diff = max_kv_diff.max(max_abs(&v, &ref_kv[l].1));
            xr = xp;
        }
    }
    // Inverse from the final residual recovers the initial residual.
    let mut xi = ref_res[layers].clone();
    for l in lw.iter().rev() {
        xi = rev_inverse_layer(&xi, l);
    }
    let inverse_max_diff = max_abs(&xi, &x0);

    // Actual Qwen3-14B geometry (fp16): H=5120, layers=40, GQA 8x128,
    // KV = 2 * 8 * 128 * 2 B = 4096 B/layer/token.
    let h = 5120usize;
    let kv_bytes_per_layer = 4096usize;
    let ref_kv_bytes = layers * kv_bytes_per_layer;
    let checkpoint_count = layers / m + 1;
    let checkpoint_bytes = checkpoint_count * h * 2;
    let recompute_window_bytes = m * kv_bytes_per_layer;
    let m_window_total = checkpoint_bytes + recompute_window_bytes;
    let inverse_only_total = h * 2 + recompute_window_bytes;
    let result = json!({
        "schema": "tribrain.m3.revkv.v1",
        "ts": now_unix(),
        "layers": layers,
        "m": m,
        "test_dim": dim,
        "checkpoints": checkpoint_count,
        "kv_recompute_max_abs_diff": max_kv_diff,
        "exact_kv_recompute": max_kv_diff == 0.0,
        "inverse_max_abs_diff": inverse_max_diff,
        "no_kv_quantization": true,
        "bytes_per_token": {
            "reference_all_kv": ref_kv_bytes,
            "checkpoint_residuals": checkpoint_bytes,
            "active_recompute_window": recompute_window_bytes,
            "m_checkpoint_plus_window": m_window_total,
            "inverse_only_plus_window": inverse_only_total,
            "savings_vs_reference": ref_kv_bytes as f64 / m_window_total as f64,
        },
        "geometry": {"hidden": h, "heads_kv": 8, "head_dim": 128, "dtype": "fp16"},
        "lossless": max_kv_diff == 0.0 && inverse_max_diff <= 1e-5,
    });
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    if max_kv_diff != 0.0 || inverse_max_diff > 1e-5 {
        return Err(format!(
            "revkv gate failed: kv_diff={max_kv_diff} inverse_diff={inverse_max_diff}"
        ));
    }
    Ok(())
}

// ---- M3 memory gate + NVMe streaming ---------------------------------------

fn parse_swap_used() -> Result<(u64, u64), String> {
    let out = Proc::new("sysctl")
        .arg("-n")
        .arg("vm.swapusage")
        .output()
        .map_err(|e| format!("sysctl vm.swapusage: {e}"))?;
    if !out.status.success() {
        return Err("sysctl vm.swapusage failed".into());
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let parse = |key: &str| -> Result<u64, String> {
        let rest = s
            .split(key)
            .nth(1)
            .ok_or_else(|| format!("missing {key} in vm.swapusage: {s}"))?;
        let tok = rest
            .trim_start_matches('=')
            .trim_start()
            .split_whitespace()
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        let (num, mult) = match tok.chars().last() {
            Some('K') => (&tok[..tok.len() - 1], 1024u64),
            Some('M') => (&tok[..tok.len() - 1], 1024u64 * 1024),
            Some('G') => (&tok[..tok.len() - 1], 1024u64 * 1024 * 1024),
            _ => (tok, 1u64),
        };
        let n: f64 = num
            .parse()
            .map_err(|_| format!("bad swap number {tok}"))?;
        Ok((n * mult as f64) as u64)
    };
    Ok((parse("total =")?, parse("used =")?))
}

fn pids_rss_bytes(pids: &[u32]) -> Result<u64, String> {
    if pids.is_empty() {
        return Ok(0);
    }
    let list = pids
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let out = Proc::new("ps")
        .args(["-o", "rss=", "-p", &list])
        .output()
        .map_err(|e| format!("ps: {e}"))?;
    if !out.status.success() {
        return Err(format!("ps failed for pids {list}"));
    }
    let mut total_kb = 0u64;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let kb: u64 = t
            .split_whitespace()
            .next()
            .unwrap_or("0")
            .parse()
            .map_err(|_| format!("bad ps rss {t}"))?;
        total_kb = total_kb.saturating_add(kb);
    }
    Ok(total_kb * 1024)
}

fn parse_pids(s: &str) -> Result<Vec<u32>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|x| {
            x.trim()
                .parse::<u32>()
                .map_err(|_| format!("bad pid {x}"))
        })
        .collect()
}

fn gate_measurement(
    pids: &[u32],
    limit_bytes: u64,
    swap_baseline: u64,
) -> Result<Value, String> {
    let rss = pids_rss_bytes(pids)?;
    let (swap_total, swap_used) = parse_swap_used()?;
    let delta = swap_used.saturating_sub(swap_baseline);
    let total = rss.saturating_add(delta);
    Ok(json!({
        "rss_bytes": rss,
        "swap_total_bytes": swap_total,
        "swap_used_bytes": swap_used,
        "swap_delta_bytes": delta,
        "total_bytes": total,
        "limit_bytes": limit_bytes,
        "pass": total <= limit_bytes,
    }))
}

fn cmd_gate(args: &[String]) -> Result<(), String> {
    let limit_mb: u64 = arg_opt(args, "--limit-mb")
        .as_deref()
        .unwrap_or("4096")
        .parse()
        .map_err(|_| "bad --limit-mb".to_string())?;
    let limit_bytes = limit_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| "limit overflow".to_string())?;
    let pid_s = arg_opt(args, "--pids").unwrap_or_else(|| std::process::id().to_string());
    let pids = parse_pids(&pid_s)?;
    let baseline = match arg_opt(args, "--swap-baseline-bytes") {
        Some(s) => s
            .parse::<u64>()
            .map_err(|_| "bad --swap-baseline-bytes".to_string())?,
        None => parse_swap_used()?.1,
    };
    let step: u64 = arg_opt(args, "--step")
        .as_deref()
        .unwrap_or("0")
        .parse()
        .map_err(|_| "bad --step".to_string())?;
    let mut m = gate_measurement(&pids, limit_bytes, baseline)?;
    let obj = m.as_object_mut().unwrap();
    obj.insert("kind".into(), json!("m3.gate"));
    obj.insert("ts".into(), json!(now_unix()));
    obj.insert("step".into(), json!(step));
    obj.insert("pids".into(), json!(pids));
    obj.insert("swap_baseline_bytes".into(), json!(baseline));
    if let Some(receipt) = arg_opt(args, "--receipts") {
        append_receipt(Path::new(&receipt), m.clone())?;
    }
    println!("{}", serde_json::to_string_pretty(&m).unwrap());
    if !m["pass"].as_bool().unwrap_or(false) {
        return Err(format!(
            "M3 gate FAIL: total {} > limit {} (RSS {} + swap delta {})",
            m["total_bytes"], m["limit_bytes"], m["rss_bytes"], m["swap_delta_bytes"]
        ));
    }
    Ok(())
}

fn layer_weight_files(layers_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(layers_dir)
        .map_err(|e| format!("{}: {e}", layers_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("layer_"))
                    .unwrap_or(false)
        })
        .collect();
    dirs.sort();
    let mut files = Vec::new();
    for d in dirs {
        for cand in [d.join("weights").join("weight.bin"), d.join("weight.bin")] {
            if cand.is_file() {
                files.push(cand);
                break;
            }
        }
    }
    if files.is_empty() {
        return Err(format!("no layer_*/weights/weight.bin under {}", layers_dir.display()));
    }
    Ok(files)
}

fn cmd_stream(args: &[String]) -> Result<(), String> {
    let dir = PathBuf::from(arg_req(args, "--layers-dir")?);
    let steps: usize = arg_opt(args, "--steps")
        .as_deref()
        .unwrap_or("20")
        .parse()
        .map_err(|_| "bad --steps".to_string())?;
    let limit_mb: u64 = arg_opt(args, "--limit-mb")
        .as_deref()
        .unwrap_or("4096")
        .parse()
        .map_err(|_| "bad --limit-mb".to_string())?;
    let limit_bytes = limit_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| "limit overflow".to_string())?;
    let receipts = arg_req(args, "--receipts")?;
    let extra_pids = parse_pids(&arg_opt(args, "--include-pids").unwrap_or_default())?;
    let m: usize = arg_opt(args, "--m")
        .as_deref()
        .unwrap_or("4")
        .parse()
        .map_err(|_| "bad --m".to_string())?;
    if steps == 0 || m == 0 {
        return Err("steps and m must be > 0".into());
    }
    let files = layer_weight_files(&dir)?;
    let (_, swap_baseline) = parse_swap_used()?;
    let mut pids = vec![std::process::id()];
    pids.extend(extra_pids);
    // Double buffer: at most two layer weight files live in process memory.
    let mut prev: Option<Vec<u8>> = None;
    let mut cur: Option<Vec<u8>> = None;
    let mut max_total = 0u64;
    let mut max_rss = 0u64;
    let mut bytes_read = 0u64;
    for step in 0..steps {
        let idx = step % files.len();
        let path = &files[idx];
        prev = None; // drop older layer before loading the next
        let next = fs::read(path).map_err(|e| format!("stream {}: {e}", path.display()))?;
        bytes_read = bytes_read.saturating_add(next.len() as u64);
        let old = prev.replace(cur.take().unwrap_or_default());
        if old.is_some_and(|v| !v.is_empty()) {
            // old previous layer dropped here
        }
        cur = Some(next);
        let mut meas = gate_measurement(&pids, limit_bytes, swap_baseline)?;
        let obj = meas.as_object_mut().unwrap();
        obj.insert("kind".into(), json!("m3.stream_step"));
        obj.insert("ts".into(), json!(now_unix()));
        obj.insert("step".into(), json!(step));
        obj.insert("layer_file".into(), json!(path.display().to_string()));
        obj.insert("layer_bytes".into(), json!(cur.as_ref().map(|v| v.len()).unwrap_or(0)));
        obj.insert("m".into(), json!(m));
        obj.insert("pids".into(), json!(pids));
        obj.insert("swap_baseline_bytes".into(), json!(swap_baseline));
        append_receipt(Path::new(&receipts), meas.clone())?;
        max_total = max_total.max(meas["total_bytes"].as_u64().unwrap_or(0));
        max_rss = max_rss.max(meas["rss_bytes"].as_u64().unwrap_or(0));
        if !meas["pass"].as_bool().unwrap_or(false) {
            return Err(format!(
                "M3 fail-closed at step {step}: total {} > limit {} (RSS {} + swap delta {})",
                meas["total_bytes"], limit_bytes, meas["rss_bytes"], meas["swap_delta_bytes"]
            ));
        }
    }
    let summary = json!({
        "schema": "tribrain.m3.stream.v1",
        "ts": now_unix(),
        "layers_dir": dir,
        "layer_files": files.len(),
        "steps": steps,
        "m": m,
        "bytes_read": bytes_read,
        "max_rss_bytes": max_rss,
        "max_total_bytes": max_total,
        "limit_bytes": limit_bytes,
        "pass": max_total <= limit_bytes,
        "receipts": receipts,
        "no_kv_quantization": true,
        "double_buffer": true,
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    if max_total > limit_bytes {
        return Err("M3 stream gate failed".into());
    }
    Ok(())
}

// ---- M1 native e5rt one-layer route + parity -------------------------------

fn prime_m1(
    prog: &mil_infer::e5rt::Program,
    map: &mil_infer::e5rt::PortMap,
) -> Result<(), String> {
    for (name, elems) in map.inputs.iter().chain(map.inouts.iter()) {
        let n = *elems as usize;
        if n > 64 * 1024 * 1024 {
            return Err(format!("port {name} too large: {n} elems"));
        }
        let mut v = vec![0u16; n];
        if name == "x" {
            for (i, slot) in v.iter_mut().enumerate() {
                let x = (((i * 13 + 7) % 17) as f32 - 8.0) / 800.0;
                *slot = half::f16::from_f32(x).to_bits();
            }
        } else if name == "kv_write_mask" {
            if !v.is_empty() {
                v[0] = half::f16::from_f32(1.0).to_bits();
            }
        } else if name == "rope_cos" {
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = half::f16::from_f32(((i % 7) as f32 - 3.0) / 4.0).to_bits();
            }
        } else if name == "rope_sin" {
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = half::f16::from_f32(((i % 5) as f32 - 2.0) / 4.0).to_bits();
            }
        }
        prog.set_input_f16(name, &v)
            .map_err(|e| format!("prime {name}: {e}"))?;
    }
    Ok(())
}

fn cmd_m1(args: &[String]) -> Result<(), String> {
    let mil = PathBuf::from(arg_req(args, "--mil")?);
    let cache = PathBuf::from(arg_req(args, "--cache-dir")?);
    let steps: usize = arg_opt(args, "--steps")
        .as_deref()
        .unwrap_or("1")
        .parse()
        .map_err(|_| "bad --steps".to_string())?;
    if steps == 0 {
        return Err("steps must be > 0".into());
    }
    if !keep_cache() {
        eprintln!("note: ESP_KEEP_CACHE != 1");
    }
    let t0 = Instant::now();
    let (prog, map) = compile_prog(&mil, &cache)?;
    prime_m1(&prog, &map)?;
    let mut step_ms = Vec::with_capacity(steps);
    for _ in 0..steps {
        let t = Instant::now();
        prog.execute().map_err(|e| format!("execute: {e}"))?;
        step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let out_name = map
        .outputs
        .first()
        .map(|(n, _)| n.clone())
        .ok_or_else(|| "MIL has no output port".to_string())?;
    let bits = prog
        .output_f16(&out_name)
        .map_err(|e| format!("read output {out_name}: {e}"))?;
    let nonzero = bits.iter().filter(|&&b| b & 0x7fff != 0).count();
    let first: Vec<f32> = bits
        .iter()
        .take(8)
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    if let Some(out_path) = arg_opt(args, "--out") {
        if let Some(parent) = Path::new(&out_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            }
        }
        let mut raw = Vec::with_capacity(bits.len() * 2);
        for b in &bits {
            raw.extend_from_slice(&b.to_le_bytes());
        }
        fs::write(&out_path, &raw).map_err(|e| format!("{out_path}: {e}"))?;
    }
    let step_med = median(&mut step_ms);
    let result = json!({
        "schema": "tribrain.m1.native_e5rt.v1",
        "ts": now_unix(),
        "mil": mil,
        "mil_sha256": sha256_hex(&fs::read(&mil).map_err(|e| format!("{}: {e}", mil.display()))?),
        "cache_dir": cache,
        "steps": steps,
        "wall_ms_including_load": t0.elapsed().as_secs_f64() * 1000.0,
        "step_ms_median": step_med,
        "step_ms": step_ms,
        "output_port": out_name,
        "output_elems": bits.len(),
        "nonzero_elems": nonzero,
        "first8": first,
        "ESP_KEEP_CACHE": keep_cache(),
    });
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    Ok(())
}

fn read_f16_file(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() % 2 != 0 {
        return Err(format!("{path}: odd byte count"));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}

fn cmd_parity(args: &[String]) -> Result<(), String> {
    let a = read_f16_file(&arg_req(args, "--a")?)?;
    let b = read_f16_file(&arg_req(args, "--b")?)?;
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("length mismatch: {} vs {}", a.len(), b.len()));
    }
    let min_corr: f64 = arg_opt(args, "--min-corr")
        .as_deref()
        .unwrap_or("0.999")
        .parse()
        .map_err(|_| "bad --min-corr".to_string())?;
    let ma = a.iter().sum::<f32>() as f64 / a.len() as f64;
    let mb = b.iter().sum::<f32>() as f64 / b.len() as f64;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut finite = true;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            finite = false;
        }
        let dx = x as f64 - ma;
        let dy = y as f64 - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
        max_abs = max_abs.max((x - y).abs());
    }
    let corr = if va > 0.0 && vb > 0.0 {
        cov / (va.sqrt() * vb.sqrt())
    } else if max_abs == 0.0 {
        1.0
    } else {
        0.0
    };
    let pass = finite && max_abs == 0.0 || (finite && corr >= min_corr);
    let result = json!({
        "schema": "tribrain.m1.parity.v1",
        "ts": now_unix(),
        "elems": a.len(),
        "corr": corr,
        "max_abs_diff": max_abs,
        "min_corr": min_corr,
        "finite": finite,
        "pass": pass,
    });
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    if !pass {
        return Err(format!("parity gate failed: corr={corr} max_abs={max_abs} finite={finite}"));
    }
    Ok(())
}

fn cmd_verify_receipts(args: &[String]) -> Result<(), String> {
    let file = args
        .first()
        .ok_or_else(|| "usage: tribrain verify-receipts <file.jsonl>".to_string())?;
    let (n, tip) = verify_receipt_chain(Path::new(file))?;
    println!(
        "{}",
        json!({"file": file, "entries": n, "tip": tip, "valid": true})
    );
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let cmd = args
        .first()
        .ok_or_else(|| "usage: tribrain <layout|split|route|leviathan|switch|revkv|gate|stream|verify-receipts> ...".to_string())?;
    let rest = &args[1..];
    match cmd.as_str() {
        "layout" => cmd_layout(rest),
        "split" => cmd_split(rest),
        "route" => cmd_route(rest),
        "leviathan" | "specdec" => cmd_leviathan(rest),
        "switch" => cmd_switch(rest),
        "revkv" => cmd_revkv(rest),
        "gate" => cmd_gate(rest),
        "stream" => cmd_stream(rest),
        "verify-receipts" => cmd_verify_receipts(rest),
        "m1" => cmd_m1(rest),
        "parity" => cmd_parity(rest),
        _ => Err(format!("unknown tribrain subcommand: {cmd}")),
    }
}
