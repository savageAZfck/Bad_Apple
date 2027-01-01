// ORBIT-REV HQ demo renderer (pure Rust, std only).
// Renders a 40 s 3840x2160 60 fps proof film straight to H.264 + AAC:
// real fonts (CoreText-built atlas), antialiased primitives, HQ Earth shader,
// cinematic scenes and a procedural 48 kHz stereo soundtrack.
//
// Usage:
//   render_hq [out.mp4]        render the full film (default demo/orbit_rev_showcase_4k60.mp4)
//   render_hq stills <dir>     write PPM stills at key times for inspection
#[path = "hq/gfx.rs"]
mod gfx;
#[path = "hq/scenes.rs"]
mod scenes;
#[path = "hq/audio.rs"]
mod audio;

use gfx::*;
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

fn find_ffmpeg() -> String {
    if let Ok(p) = std::env::var("FFMPEG") {
        if !p.is_empty() {
            return p;
        }
    }
    for p in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"] {
        if std::path::Path::new(p).exists() {
            return p.to_string();
        }
    }
    "ffmpeg".to_string()
}

fn envelope(t: f32) -> f32 {
    let bounds = [
        (0.0f32, T_S1),
        (T_S1, T_S2),
        (T_S2, T_S3),
        (T_S3, T_OUTRO),
        (T_OUTRO, SECONDS),
    ];
    for (i, &(a, b)) in bounds.iter().enumerate() {
        if t >= a && t < b {
            let fin = if i == 0 {
                smoothstep(0.0, 0.9, t)
            } else {
                smoothstep(0.0, 0.45, t - a)
            };
            let fout = if i == bounds.len() - 1 {
                smoothstep(0.0, 1.1, b - t)
            } else {
                smoothstep(0.0, 0.35, b - t)
            };
            return fin * fout;
        }
    }
    0.0
}

fn build_dither() -> Vec<f32> {
    let mut d = vec![0.0f32; 64 * 64];
    let mut seed: u32 = 0xC0FF_EE11;
    for v in d.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let r = (seed & 0xFFFF) as f32 / 65535.0;
        *v = (r - 0.5) / 255.0;
    }
    d
}

fn frame_to_rgb(c: &Canvas, fade: f32, dither: &[f32], out: &mut [u8]) {
    let n = W * H;
    for i in 0..n {
        let x = i % W;
        let y = i / W;
        let dv = dither[(y & 63) * 64 + (x & 63)];
        let o = i * 3;
        for ch in 0..3 {
            let v = (c.px[o + ch] * fade + dv).max(0.0).min(1.0);
            out[o + ch] = (v * 255.0 + 0.5) as u8;
        }
    }
}

fn render_rgb(pre: &Pre, t: f32, fade: f32, dither: &[f32], out: &mut [u8]) {
    let mut c = Canvas::new(&pre.backdrop);
    scenes::render_frame(&mut c, pre, t);
    frame_to_rgb(&c, fade, dither, out);
}

fn stills(pre: &Pre, dir: &str) {
    std::fs::create_dir_all(dir).expect("create stills dir");
    let times = [
        1.6f32, 5.0, 8.0, 10.5, 14.5, 17.5, 20.0, 23.5, 26.5, 29.0, 32.5, 36.0, 38.8,
    ];
    let dither = build_dither();
    let mut buf = vec![0u8; W * H * 3];
    for &t in &times {
        let t0 = Instant::now();
        render_rgb(pre, t, envelope(t), &dither, &mut buf);
        let path = format!("{}/still_{:05.1}.ppm", dir, t);
        let mut f = std::fs::File::create(&path).expect("create ppm");
        let hdr = format!("P6\n{} {}\n255\n", W, H);
        f.write_all(hdr.as_bytes()).expect("ppm header");
        f.write_all(&buf).expect("ppm body");
        eprintln!("still t={:.1}s -> {} ({:.2}s)", t, path, t0.elapsed().as_secs_f32());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t_start = Instant::now();
    let pre = Pre::build();
    eprintln!("precompute done in {:.2}s ({} objects, {} stars)", t_start.elapsed().as_secs_f32(), pre.objects.len(), pre.stars.len());

    if args.len() >= 2 && args[1] == "stills" {
        let dir = if args.len() >= 3 { args[2].clone() } else { "build/hq_stills".to_string() };
        stills(&pre, &dir);
        return;
    }

    let out = if args.len() >= 2 {
        args[1].clone()
    } else {
        "demo/badapple_showcase_4k60.mp4".to_string()
    };
    std::fs::create_dir_all("build").expect("build dir");
    let wav_path = "build/hq_audio.wav";
    audio::write_wav(wav_path);
    let ffmpeg = find_ffmpeg();
    let mut child = Command::new(&ffmpeg)
        .args([
            "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "3840x2160", "-r", "60", "-i", "-",
            "-i", wav_path,
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", &out,
        ])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn ffmpeg ({}): {}", ffmpeg, e));
    let mut stdin = child.stdin.take().unwrap();

    let pre_arc = Arc::new(pre);
    let dither_arc = Arc::new(build_dither());
    let next = Arc::new(AtomicUsize::new(0));
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let workers = cpus.saturating_sub(1).max(1).min(9);
    let (tx, rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(workers * 2);
    let t_render = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..workers {
        let pre = pre_arc.clone();
        let dither = dither_arc.clone();
        let next = next.clone();
        let tx = tx.clone();
        handles.push(std::thread::spawn(move || {
            let mut buf = vec![0u8; W * H * 3];
            loop {
                let f = next.fetch_add(1, Ordering::Relaxed);
                if f >= TOTAL {
                    break;
                }
                let t = f as f32 / FPS as f32;
                let fade = envelope(t);
                render_rgb(&pre, t, fade, &dither, &mut buf);
                if tx.send((f, buf.clone())).is_err() {
                    break;
                }
            }
        }));
    }
    drop(tx);

    let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut next_write = 0usize;
    let mut last_log = Instant::now();
    for (f, data) in rx {
        pending.insert(f, data);
        while let Some(frame) = pending.remove(&next_write) {
            stdin.write_all(&frame).expect("write frame to ffmpeg");
            next_write += 1;
            if next_write % 120 == 0 || next_write == TOTAL {
                let el = t_render.elapsed().as_secs_f32();
                let fps = next_write as f32 / el.max(0.001);
                eprintln!(
                    "frame {}/{} ({:.1}%)  {:.1} fps  eta {:.0}s",
                    next_write,
                    TOTAL,
                    100.0 * next_write as f32 / TOTAL as f32,
                    fps,
                    (TOTAL - next_write) as f32 / fps.max(0.01)
                );
                let _ = last_log;
                last_log = Instant::now();
            }
        }
    }
    for h in handles {
        let _ = h.join();
    }
    drop(stdin);
    let status = child.wait().expect("wait ffmpeg");
    if !status.success() {
        eprintln!("ffmpeg failed: {}", status);
        std::process::exit(1);
    }
    println!(
        "wrote {} ({} frames, {} fps, 3840x2160, {}) in {:.1}s",
        out,
        TOTAL,
        FPS,
        if cpus > 1 { format!("{} worker threads", workers) } else { "single thread".to_string() },
        t_start.elapsed().as_secs_f32()
    );
}
