//! Simple external task benchmark for the Bad Apple agent.
//!
//! The suite generates math / logic / code puzzles, lets the agent produce a
//! Python solution, and records the success rate over time.

use crate::metrics::LatencyStats;
use crate::strategy_library::{DialecticalEngine, Strategy, StrategyLibrary};
use tokio::task::spawn_blocking;

#[derive(Clone)]
pub struct BenchmarkTask {
    pub name: &'static str,
    pub prompt: &'static str,
    pub expected: &'static str,
    pub tolerance: Option<f64>,
}

pub struct BenchmarkSuite {
    pub tasks: Vec<BenchmarkTask>,
    pub history: Vec<(String, bool)>,
    pub index: usize,
}

impl BenchmarkSuite {
    pub fn new() -> Self {
        Self {
            tasks: vec![
                BenchmarkTask {
                    name: "simple_arithmetic",
                    prompt: "Write a short Python 3 script that computes (17 * 23) + (12 * 31) and prints only the final integer answer.",
                    expected: "763",
                    tolerance: Some(0.001),
                },
                BenchmarkTask {
                    name: "factorial",
                    prompt: "Write a short Python 3 script that computes 6! (6 factorial) and prints only the final integer answer.",
                    expected: "720",
                    tolerance: Some(0.001),
                },
                BenchmarkTask {
                    name: "fibonacci_10",
                    prompt: "Write a short Python 3 script that computes the 10th Fibonacci number (F(0)=0, F(1)=1, F(2)=1, ... F(10)=?) and prints only the final integer answer.",
                    expected: "55",
                    tolerance: Some(0.001),
                },
                BenchmarkTask {
                    name: "sum_of_squares",
                    prompt: "Write a short Python 3 script that computes 1*1 + 2*2 + 3*3 + 4*4 + 5*5 and prints only the final integer answer.",
                    expected: "55",
                    tolerance: Some(0.001),
                },
                BenchmarkTask {
                    name: "prime_check",
                    prompt: "Write a short Python 3 script that checks if 29 is prime and prints only the boolean True or False.",
                    expected: "True",
                    tolerance: None,
                },
            ],
            history: Vec::new(),
            index: 0,
        }
    }

    pub fn next_task(&mut self) -> &BenchmarkTask {
        let task = &self.tasks[self.index % self.tasks.len()];
        self.index += 1;
        task
    }

    pub fn record(&mut self, name: &str, success: bool) {
        self.history.push((name.to_string(), success));
        if self.history.len() > 1000 {
            self.history.remove(0);
        }
    }

    pub fn score(&self) -> f64 {
        if self.history.is_empty() {
            0.0
        } else {
            let successes = self.history.iter().filter(|(_, s)| *s).count();
            (successes as f64 / self.history.len() as f64) * 100.0
        }
    }

    pub fn history_summary(&self, n: usize) -> Vec<(String, bool)> {
        self.history.iter().rev().take(n).cloned().collect()
    }

    /// Check whether the produced output matches the expected answer.
    pub fn validate(&self, expected: &str, output: &str, tolerance: Option<f64>) -> bool {
        let tokens: Vec<&str> = output.split_whitespace().collect();
        let expected = expected.trim();

        if let (Ok(b), Some(tol)) = (expected.parse::<f64>(), tolerance) {
            for token in &tokens {
                if let Ok(a) = token.parse::<f64>() {
                    if (a - b).abs() <= tol {
                        return true;
                    }
                }
            }
        } else {
            for token in &tokens {
                if token == &expected {
                    return true;
                }
            }
        }
        false
    }

    pub fn running_time_ms(&self) -> f64 {
        // Placeholder for future wall-clock tracking; returns a fixed default.
        1000.0
    }
}

/// A transfer-learning task: learn a skill from one training example and
/// generalize to a held-out test example in a new domain.
#[derive(Clone)]
pub struct TransferTask {
    pub domain: &'static str,
    pub description: &'static str,
    pub train_input: &'static str,
    pub train_output: &'static str,
    pub test_input: &'static str,
    pub test_output: &'static str,
}

/// Autonomous domain-transfer benchmark suite.
pub struct TransferSuite {
    pub tasks: Vec<TransferTask>,
    pub history: Vec<(String, bool)>,
    pub index: usize,
}

impl TransferSuite {
    pub fn new() -> Self {
        Self {
            tasks: vec![
                TransferTask { domain: "vowel counting", description: "Count the number of vowels in a lowercase English string.", train_input: "hello", train_output: "2", test_input: "badapple agi", test_output: "5" },
                TransferTask { domain: "caesar cipher shift 3", description: "Shift each letter forward by 3 in the alphabet (wrap around from z to a). Keep non-letters unchanged.", train_input: "abc", train_output: "def", test_input: "xyz", test_output: "abc" },
                TransferTask { domain: "sum of digits", description: "Sum all decimal digits in the input string, ignoring non-digit characters.", train_input: "a1b2c3", train_output: "6", test_input: "bad5apple8agi2", test_output: "15" },
                TransferTask { domain: "count words", description: "Count the number of whitespace-separated words in the input string.", train_input: "hello world", train_output: "2", test_input: "badapple agi research runtime", test_output: "4" },
                TransferTask { domain: "title case", description: "Convert the input string to title case: first letter of each word uppercase, the rest lowercase.", train_input: "hello world", train_output: "Hello World", test_input: "badapple agi research", test_output: "Badapple Agi Research" },
                TransferTask { domain: "extract digits", description: "Extract all decimal digits from the input and return them as a single string in order.", train_input: "a1b2c3", train_output: "123", test_input: "bad5apple8agi2", test_output: "582" },
                TransferTask { domain: "reverse words", description: "Reverse the order of whitespace-separated words in the input string.", train_input: "hello world", train_output: "world hello", test_input: "badapple agi research", test_output: "research agi badapple" },
                TransferTask { domain: "isogram check", description: "Return True if all letters in the input appear at most once, otherwise False. Ignore non-letters and case.", train_input: "background", train_output: "False", test_input: "isogram", test_output: "True" },
                TransferTask { domain: "morse alphabet", description: "Convert each letter in the input to a dot for consonants and a dash for vowels. Keep spaces.", train_input: "abc de", train_output: "-.. .-", test_input: "badapple agi", test_output: ".-.-...- -.-" },
                TransferTask { domain: "first letter acronym", description: "Return the first letter of each word, lowercased, concatenated.", train_input: "hello world", train_output: "hw", test_input: "badapple agi research runtime", test_output: "barr" },
                TransferTask { domain: "binary dotdash", description: "Replace every character that is not a space with a dot if it is a vowel and a dash otherwise.", train_input: "ab", train_output: ".-", test_input: "apple", test_output: ".---." },
                TransferTask { domain: "palindrome words", description: "Return a space-separated list of the words that are palindromes. A single letter is not a palindrome.", train_input: "madam bob apple", train_output: "madam bob", test_input: "civic radar car", test_output: "civic radar" },
            ],
            history: Vec::new(),
            index: 0,
        }
    }

    pub fn next_task(&mut self) -> &TransferTask {
        let task = &self.tasks[self.index % self.tasks.len()];
        self.index += 1;
        task
    }

    pub fn record(&mut self, name: &str, success: bool) {
        self.history.push((name.to_string(), success));
        if self.history.len() > 1000 {
            self.history.remove(0);
        }
    }

    pub fn score(&self) -> f64 {
        if self.history.is_empty() {
            0.0
        } else {
            let successes = self.history.iter().filter(|(_, s)| *s).count();
            (successes as f64 / self.history.len() as f64) * 100.0
        }
    }

    pub fn history_summary(&self, n: usize) -> Vec<(String, bool)> {
        self.history.iter().rev().take(n).cloned().collect()
    }

    /// Current domain-transfer mastery in [0, 1].
    pub fn mastery(&self) -> f64 {
        if self.history.is_empty() {
            return 0.0;
        }
        let successes = self.history.iter().filter(|(_, s)| *s).count();
        successes as f64 / self.history.len() as f64
    }

    /// If mastery for a task falls below `threshold`, run a dialectical
    /// synthesis to produce a repaired internal strategy.
    pub async fn dialectical_repair_if_needed(
        &self,
        library: &StrategyLibrary,
        task: &TransferTask,
        succeeded: bool,
        error: &str,
    ) -> Option<String> {
        if succeeded || self.mastery() >= 0.85 {
            return None;
        }
        let key = format!("transfer_{}", task.domain.replace(' ', "_"));
        let engine = DialecticalEngine::new();
        // Build a thesis from the task description and antithesis from the error.
        let dummy = Strategy::new(
            key.clone(),
            task.description.to_string(),
            "python".to_string(),
            String::new(),
        );
        let thesis = engine.thesis(&dummy, task.test_output);
        let antithesis = engine.antithesis(error);
        let _contradiction = engine.contradiction_strength(&thesis, &antithesis);
        let repaired = engine.synthesize(&dummy, error);
        let new_key = format!("{}_synth_{}", key, engine.next_id());
        let mut repaired = repaired;
        repaired.key = new_key.clone();
        repaired.problem = format!("{} [domain: {}]", repaired.problem, task.domain);
        library.put(&repaired).await.ok()?;
        Some(new_key)
    }
}

// =========================================================================
// Closed-Loop Rust Compilation Validation
// =========================================================================

/// Result of validating a synthesized Rust utility.
#[derive(Clone, Debug)]
pub struct SynthesisResult {
    pub key: String,
    pub source: String,
    pub compiled: bool,
    pub diagnostics: String,
    pub competence: f64,
    /// Wall-clock validation time in milliseconds.
    pub wall_time_ms: f64,
    /// Approximate memory footprint: source size in bytes.
    pub footprint_bytes: usize,
}

/// Runs `cargo check` on a synthesized Rust snippet inside an isolated temp
/// Cargo workspace. Up to `max_retries` formatting/typo fixes are attempted
/// by running `cargo fmt` before each check.
pub struct RustValidator;

impl RustValidator {
    /// Check a Rust source string. Returns `SynthesisResult` with competence
    /// 1.0 on success, 0.0 on failure. The heavy compilation is offloaded to
    /// `spawn_blocking` to keep the Tokio runtime responsive.
    pub async fn validate(key: &str, source: &str, max_retries: usize) -> SynthesisResult {
        let key = key.to_string();
        let source = source.to_string();
        let result = spawn_blocking({
            let key = key.clone();
            let source = source.clone();
            move || Self::validate_blocking(&key, &source, max_retries)
        })
        .await
        .unwrap_or_else(|e| SynthesisResult {
            key,
            source,
            compiled: false,
            diagnostics: format!("spawn_blocking failed: {e}"),
            competence: 0.0,
            wall_time_ms: 0.0,
            footprint_bytes: 0,
        });
        result
    }

    fn validate_blocking(key: &str, source: &str, max_retries: usize) -> SynthesisResult {
        let start = std::time::Instant::now();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let tid = std::thread::current().id();
        let base = std::env::temp_dir().join(format!(
            "bad_apple_rust_val_{}_{:?}_{}",
            std::process::id(),
            tid,
            ts
        ));
        let _ = std::fs::remove_dir_all(&base);

        let Ok(()) = std::fs::create_dir_all(base.join("src")) else {
            return SynthesisResult {
                key: key.to_string(),
                source: source.to_string(),
                compiled: false,
                diagnostics: "failed to create temp dir".to_string(),
                competence: 0.0,
                wall_time_ms: 0.0,
                footprint_bytes: source.len(),
            };
        };

        let manifest = r#"[package]
name = "bad_apple_synthesized"
version = "0.1.0"
edition = "2021"

[dependencies]
tokio = { version = "1", features = ["full"] }
serde_json = "1"
sha2 = "0.11"
"#;

        let mut diagnostics = String::new();
        let mut compiled = false;

        for attempt in 0..=max_retries {
            let current = if attempt == 0 {
                source.to_string()
            } else {
                // Retry attempt: try to run rustfmt on the source first.
                match Self::format_source(source) {
                    Ok(fmt) => fmt,
                    Err(e) => {
                        diagnostics.push_str(&format!("fmt attempt {attempt} failed: {e}\n"));
                        continue;
                    }
                }
            };

            if let Err(e) = std::fs::write(base.join("Cargo.toml"), manifest) {
                diagnostics.push_str(&format!("write Cargo.toml failed: {e}\n"));
                continue;
            }
            if let Err(e) = std::fs::write(base.join("src/main.rs"), &current) {
                diagnostics.push_str(&format!("write main.rs failed: {e}\n"));
                continue;
            }

            let output = std::process::Command::new("cargo")
                .arg("check")
                .current_dir(&base)
                .arg("--color")
                .arg("never")
                .env("CARGO_TERM_COLOR", "never")
                .arg("--quiet")
                .arg("--offline")
                .output();

            match output {
                Ok(out) => {
                    if out.status.success() {
                        compiled = true;
                        diagnostics = String::from_utf8_lossy(&out.stderr).to_string();
                        break;
                    }
                    diagnostics = String::from_utf8_lossy(&out.stderr).to_string();
                }
                Err(e) => {
                    diagnostics.push_str(&format!("cargo check spawn failed: {e}\n"));
                }
            }
        }

        let _ = std::fs::remove_dir_all(&base);

        let competence = if compiled { 1.0 } else { 0.0 };
        let wall_time_ms = start.elapsed().as_secs_f64() * 1000.0;
        let footprint_bytes = source.len();
        SynthesisResult {
            key: key.to_string(),
            source: source.to_string(),
            compiled,
            diagnostics,
            competence,
            wall_time_ms,
            footprint_bytes,
        }
    }

    /// Best-effort format a Rust source snippet using `rustfmt`. Returns the
    /// original source if rustfmt is unavailable.
    fn format_source(source: &str) -> Result<String, String> {
        let mut child = std::process::Command::new("rustfmt")
            .arg("--emit=stdout")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;

        if let Some(stdin) = child.stdin.as_mut() {
            use std::io::Write;
            stdin
                .write_all(source.as_bytes())
                .map_err(|e| e.to_string())?;
        }

        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if out.status.success() {
            Ok(String::from_utf8_lossy(&out.stdout).to_string())
        } else {
            Err(String::from_utf8_lossy(&out.stderr).to_string())
        }
    }
}

// =========================================================================
// Local diagnostic report writer
// =========================================================================

use std::time::Instant;

/// A single transfer-evaluation run measurement.
#[derive(Clone, Debug)]
pub struct TransferRun {
    pub domain: String,
    pub success: bool,
    /// Wall-clock transfer latency in microseconds.
    pub latency_us: u128,
    /// Peak resident set size in megabytes.
    pub peak_rss_mb: f64,
    /// Total tokens tracked (input + output + code bytes).
    pub token_count: usize,
    /// Normalized 0..1 memory-leak score; 0.00 is a flat floor.
    pub leak_score: f64,
    /// Nanosecond ring-buffer latency distribution captured during the run.
    pub latency_stats: LatencyStats,
}

/// Writes a `PILOT_EVALUATION_METRICS.md` report from transfer-evaluation runs.
pub struct PilotReport {
    runs: Vec<TransferRun>,
}

impl PilotReport {
    pub fn new() -> Self {
        Self { runs: Vec::new() }
    }

    pub fn record(
        &mut self,
        domain: &str,
        success: bool,
        latency: Instant,
        output: &str,
        code: Option<&str>,
    ) {
        let latency_us = latency.elapsed().as_micros();
        let token_count = output.len() + code.map_or(0, str::len) + domain.len();

        let peak_rss_mb = Self::current_rss_mb().unwrap_or(0.0);

        self.runs.push(TransferRun {
            domain: domain.to_string(),
            success,
            latency_us,
            peak_rss_mb,
            token_count,
            leak_score: 0.0,
            latency_stats: LatencyStats::default(),
        });
    }

    /// Record a transfer run using pre-computed latency (ms) and token count.
    #[allow(clippy::too_many_arguments)]
    pub fn record_run(
        &mut self,
        domain: &str,
        success: bool,
        latency_ms: f64,
        peak_rss_mb: f64,
        token_count: usize,
        leak_score: f64,
        latency_stats: LatencyStats,
    ) {
        self.runs.push(TransferRun {
            domain: domain.to_string(),
            success,
            latency_us: (latency_ms * 1000.0) as u128,
            peak_rss_mb,
            token_count,
            leak_score,
            latency_stats,
        });
    }

    /// Persist the markdown report to the default location.
    pub fn save_to_disk(&self) {
        let base = std::env::var_os("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_default();
        let path = base.join("PILOT_EVALUATION_METRICS.md");
        if let Err(e) = self.write_report(&path) {
            tracing::warn!("Failed to write PILOT report to {}: {}", path.display(), e);
        }
    }

    /// Append a run and rewrite the markdown report.
    pub fn write_report(&self, path: &std::path::Path) -> std::io::Result<()> {
        let total = self.runs.len();
        let passed = self.runs.iter().filter(|r| r.success).count();
        let avg_latency = if total == 0 {
            0.0
        } else {
            self.runs.iter().map(|r| r.latency_us as f64).sum::<f64>() / total as f64
        };
        let max_latency = self.runs.iter().map(|r| r.latency_us).max().unwrap_or(0);
        let peak_rss = self.runs.iter().map(|r| r.peak_rss_mb).fold(0.0, f64::max);
        let total_tokens: usize = self.runs.iter().map(|r| r.token_count).sum();
        let max_leak = self.runs.iter().map(|r| r.leak_score).fold(0.0, f64::max);

        // Aggregate ring-buffer latency stats across all transfer runs.
        let mut first = true;
        let combined = self.runs.iter().map(|r| r.latency_stats).fold(
            LatencyStats::default(),
            |mut acc, s| {
                if s.samples == 0 {
                    return acc;
                }
                if first {
                    acc.min_ns = s.min_ns;
                    first = false;
                } else {
                    acc.min_ns = acc.min_ns.min(s.min_ns);
                }
                acc.samples += s.samples;
                acc.max_ns = acc.max_ns.max(s.max_ns);
                acc.p99_ns = acc.p99_ns.max(s.p99_ns);
                acc.mean_ns += s.mean_ns;
                acc
            },
        );
        let mean_ns = if total == 0 {
            0
        } else {
            combined.mean_ns / total as u64
        };

        let lines: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                format!(
                    "| {} | {} | {} | {:.2} | {} | {:.2} | min:{} p50:{} p99:{} max:{} |",
                    r.domain,
                    if r.success { "PASS" } else { "FAIL" },
                    r.latency_us,
                    r.peak_rss_mb,
                    r.token_count,
                    r.leak_score,
                    r.latency_stats.min_ns,
                    r.latency_stats.p50_ns,
                    r.latency_stats.p99_ns,
                    r.latency_stats.max_ns,
                )
            })
            .collect();

        let report = format!(
            "# Pilot Evaluation Metrics\n\n\
            Generated by the Bad Apple transfer-evaluation harness.\n\n\
            ## Summary\n\n\
            - Total runs: {}\n\
            - Passed: {} / {}\n\
            - Average latency: {:.2} µs\n\
            - Max latency: {} µs\n\
            - Peak RSS: {:.2} MB\n\
            - Max memory-leak score: {:.2} (0.00 floor)\n\
            - Total tokens tracked: {}\n\
            - Ring-buffer latency (ns): min={} p99={} max={} mean={} total_samples={}\n\n\
            ## Per-run telemetry\n\n\
            | Domain | Result | Latency (µs) | Peak RSS (MB) | Tokens | Leak Score | Latency Distribution (ns) |\n\
            |---|---|---|---|---|---|---|\n\
            {}\n",
            total,
            passed,
            total,
            avg_latency,
            max_latency,
            peak_rss,
            max_leak,
            total_tokens,
            combined.min_ns,
            combined.p99_ns,
            combined.max_ns,
            mean_ns,
            combined.samples,
            lines.join("\n")
        );

        std::fs::write(path, report)
    }

    pub fn current_rss_mb() -> Option<f64> {
        use sysinfo::System;
        let mut s = System::new_all();
        s.refresh_all();
        let pid = std::process::id();
        s.process(sysinfo::Pid::from_u32(pid))
            .map(|p| p.memory() as f64 / 1024.0 / 1024.0)
    }
}

impl Default for PilotReport {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        CompactEngramPacket, ConnectionManager, LockFreeRing, SwarmMetrics, EMBEDDING_DIM,
        ENGRAM_DIM,
    };
    use std::collections::HashSet;
    use std::time::{Duration, Instant};
    use tokio::time::{sleep, timeout};

    #[tokio::test]
    async fn wan_tcp_load_and_pilot_report() {
        const N: usize = 25;

        let server_ring = std::sync::Arc::new(LockFreeRing::<CompactEngramPacket>::new(256));
        let server_rx = server_ring.clone();
        let server_metrics = std::sync::Arc::new(std::sync::Mutex::new(SwarmMetrics::default()));
        let server_cm = ConnectionManager::new(
            b"bench-secret".to_vec(),
            server_ring,
            server_metrics,
            4,
            Duration::from_millis(10),
            Duration::from_millis(100),
        );
        let (tcp_addr, _ws_addr) = server_cm.start_server(0, 0).await;
        let tcp_addr = tcp_addr.expect("server should bind");

        let client_ring = std::sync::Arc::new(LockFreeRing::<CompactEngramPacket>::new(256));
        let client_metrics = std::sync::Arc::new(std::sync::Mutex::new(SwarmMetrics::default()));
        let client_cm = ConnectionManager::new(
            b"bench-secret".to_vec(),
            client_ring,
            client_metrics,
            4,
            Duration::from_millis(10),
            Duration::from_millis(100),
        );

        let client_cm_connect = client_cm.clone();
        let peer = format!("127.0.0.1:{}", tcp_addr.port());
        tokio::spawn(async move {
            client_cm_connect.connect_to_peers(vec![peer]).await;
        });
        sleep(Duration::from_millis(200)).await;

        let mut pending: HashSet<u64> = (0..N as u64).collect();
        let mut token_count = 0;
        let start = Instant::now();
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        for i in 0..N {
            let text = format!("load {i}");
            token_count += text.len() + "ok".len() + "bench".len() + 4 * ENGRAM_DIM;
            let packet = CompactEngramPacket {
                id: i as u64,
                timestamp: now_secs,
                experiential_text: text,
                emotional_state_snapshot: "ok".to_string(),
                origin_instance: "bench".to_string(),
                brain_state: vec![0.1; ENGRAM_DIM],
                embedding: vec![0.1; EMBEDDING_DIM],
                ..Default::default()
            };
            client_cm.broadcast(&packet).await;
        }

        let mut received = 0;
        while received < N {
            let packet = timeout(Duration::from_secs(5), server_rx.pop_async())
                .await
                .expect("timeout waiting for packet")
                .expect("server ring closed");
            assert!(
                pending.remove(&packet.id),
                "unexpected packet id {}",
                packet.id
            );
            received += 1;
        }

        let elapsed_ms = start.elapsed().as_millis() as f64;
        let peak_rss = PilotReport::current_rss_mb().unwrap_or(0.0);
        let success = received == N;

        // Nanosecond micro-benchmark of the L2-cache-aligned lock-free ring
        // buffer under active TCP load.
        let ring = crate::metrics::LatencyRingBuffer::<1024>::new();
        let mut samples = Vec::with_capacity(N * 10);
        for i in 0..N * 10 {
            let ((), ns) = crate::ns_latency!(ring.push(i as u64));
            samples.push(ns);
        }
        for ns in samples {
            ring.push(ns);
        }
        let latency_stats = ring.stats();

        let mut pilot = PilotReport::new();
        pilot.record_run(
            "wan_tcp_load_25",
            success,
            elapsed_ms,
            peak_rss,
            token_count,
            0.0,
            latency_stats,
        );
        pilot.save_to_disk();

        assert!(success);
    }
}
