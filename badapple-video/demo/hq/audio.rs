// ORBIT-REV HQ demo: procedural soundtrack (pure Rust, std only).
// Writes a 48 kHz stereo 16-bit WAV with ambient pads, sub bass, arpeggio,
// soft pulse, scene risers/impacts, burn rumble and rewind shimmer.
use std::f32::consts::TAU;
use std::fs::File;
use std::io::Write;

const SR: usize = 48000;
const DUR: f32 = 40.0;

const T_S1: f32 = 3.0;
const T_S2: f32 = 12.0;
const T_S3: f32 = 21.0;
const T_S4: f32 = 30.0;
const T_OUTRO: f32 = 30.0;
const BURN_T: f32 = 23.23;
const REWIND_T: f32 = 32.1;
const RECOVER_T: f32 = 35.7;

fn midi(m: f32) -> f32 {
    440.0 * 2.0f32.powf((m - 69.0) / 12.0)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).max(0.0).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

struct Buf {
    l: Vec<f32>,
    r: Vec<f32>,
    seed: u32,
}

impl Buf {
    fn new() -> Buf {
        Buf {
            l: vec![0.0; SR * DUR as usize],
            r: vec![0.0; SR * DUR as usize],
            seed: 0x1234_5678,
        }
    }
    fn noise(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        ((self.seed & 0xFFFFFF) as f32 / 0xFFFFFF as f32) * 2.0 - 1.0
    }
    #[inline]
    fn pan(&mut self, i: usize, v: f32, pan: f32) {
        if i >= self.l.len() {
            return;
        }
        let p = pan.max(-1.0).min(1.0);
        let gl = (0.5 - 0.5 * p).sqrt() * 1.15;
        let gr = (0.5 + 0.5 * p).sqrt() * 1.15;
        self.l[i] += v * gl;
        self.r[i] += v * gr;
    }
}

// Envelope with smooth attack/release over [t0, t0+dur].
fn env_at(t: f32, t0: f32, dur: f32, atk: f32, rel: f32) -> f32 {
    if t < t0 || t > t0 + dur {
        return 0.0;
    }
    let a = smoothstep(t0, t0 + atk, t);
    let r = 1.0 - smoothstep(t0 + dur - rel, t0 + dur, t);
    a * r
}

fn add_pad(buf: &mut Buf, notes: &[f32], t0: f32, dur: f32, amp: f32) {
    let i0 = ((t0.max(0.0)) * SR as f32) as usize;
    let i1 = (((t0 + dur).min(DUR)) * SR as f32) as usize;
    for (ni, &m) in notes.iter().enumerate() {
        let f = midi(m);
        let pan = if ni % 2 == 0 { -0.45 } else { 0.45 };
        for det in 0..2 {
            let df = 1.0 + if det == 0 { -0.0016 } else { 0.0016 };
            let pn = if det == 0 { pan } else { -pan };
            for i in i0..i1 {
                let t = i as f32 / SR as f32;
                let e = env_at(t, t0, dur, 1.1, 1.7) * amp;
                if e <= 0.0 {
                    continue;
                }
                let vibr = 1.0 + 0.0030 * (t * 0.23 + ni as f32).sin();
                let ph = TAU * f * df * vibr * t;
                let v = (ph.sin() + 0.34 * (2.0 * ph).sin() + 0.11 * (3.0 * ph).sin()) * e;
                buf.pan(i, v, pn);
            }
        }
    }
}

fn add_sub(buf: &mut Buf, m: f32, t0: f32, dur: f32, amp: f32) {
    let f = midi(m);
    let i0 = (t0.max(0.0) * SR as f32) as usize;
    let i1 = ((t0 + dur).min(DUR) * SR as f32) as usize;
    for i in i0..i1 {
        let t = i as f32 / SR as f32;
        let e = env_at(t, t0, dur, 0.16, 0.35) * amp;
        let ph = TAU * f * t;
        let v = (ph.sin() + 0.18 * (2.0 * ph).sin()) * e;
        buf.l[i] += v * 0.72;
        buf.r[i] += v * 0.72;
    }
}

fn add_pluck(buf: &mut Buf, m: f32, t0: f32, amp: f32, pan: f32, decay: f32) {
    let f = midi(m);
    let i0 = (t0 * SR as f32) as usize;
    if i0 >= buf.l.len() {
        return;
    }
    let dur = 0.9f32;
    let i1 = (((t0 + dur) * SR as f32) as usize).min(buf.l.len());
    for i in i0..i1 {
        let dt = i as f32 / SR as f32 - t0;
        let e = (-dt / decay).exp() * smoothstep(0.0, 0.006, dt);
        let ph = TAU * f * (dt - 0.0006 * dt * dt * 8.0) ;
        let v = (ph.sin() + 0.28 * (2.0 * ph).sin() + 0.10 * (3.0 * ph).sin()) * e * amp;
        buf.pan(i, v, pan);
    }
}

fn add_bell(buf: &mut Buf, m: f32, t0: f32, amp: f32, pan: f32) {
    let f = midi(m);
    let i0 = (t0 * SR as f32) as usize;
    let i1 = (((t0 + 2.6) * SR as f32) as usize).min(buf.l.len());
    for i in i0..i1 {
        let dt = i as f32 / SR as f32 - t0;
        let e = (-dt / 0.75).exp() * smoothstep(0.0, 0.004, dt) * amp;
        let ph = TAU * f * dt;
        let ph2 = TAU * f * 2.76 * dt;
        let ph3 = TAU * f * 5.40 * dt;
        let v = (ph.sin() + 0.42 * (ph2).sin() * (-dt / 0.22).exp() + 0.16 * (ph3).sin() * (-dt / 0.09).exp()) * e;
        buf.pan(i, v, pan);
    }
}

fn add_pulse(buf: &mut Buf, t0: f32, amp: f32) {
    let i0 = (t0 * SR as f32) as usize;
    let i1 = (((t0 + 0.42) * SR as f32) as usize).min(buf.l.len());
    for i in i0..i1 {
        let dt = i as f32 / SR as f32 - t0;
        let f = 42.0 + 26.0 * (-dt / 0.045).exp();
        let e = (-dt / 0.13).exp() * smoothstep(0.0, 0.004, dt) * amp;
        let ph = TAU * f * dt;
        let v = ph.sin() * e;
        buf.l[i] += v * 0.75;
        buf.r[i] += v * 0.75;
    }
}

fn add_tick(buf: &mut Buf, t0: f32, freq: f32, amp: f32, pan: f32) {
    let i0 = (t0 * SR as f32) as usize;
    let i1 = (((t0 + 0.12) * SR as f32) as usize).min(buf.l.len());
    for i in i0..i1 {
        let dt = i as f32 / SR as f32 - t0;
        let e = (-dt / 0.018).exp() * smoothstep(0.0, 0.002, dt) * amp;
        let v = (TAU * freq * dt).sin() * e;
        buf.pan(i, v, pan);
    }
}

fn add_riser(buf: &mut Buf, tb: f32) {
    let dur = 1.0f32;
    let i0 = (((tb - dur).max(0.0)) * SR as f32) as usize;
    let i1 = (tb * SR as f32) as usize;
    let mut lp = 0.0f32;
    let mut lp2 = 0.0f32;
    for i in i0..i1 {
        let t = i as f32 / SR as f32;
        let u = ((t - (tb - dur)) / dur).max(0.0).min(1.0);
        let e = u * u * 0.050;
        let n1 = buf.noise();
        let n2 = buf.noise();
        lp += (0.04 + 0.22 * u) * (n1 - lp);
        lp2 += (0.04 + 0.22 * u) * (n2 - lp2);
        let sw = (TAU * (200.0 + 1500.0 * u * u) * t).sin() * 0.20;
        buf.pan(i, (lp + sw) * e, -0.4);
        buf.pan(i, (lp2 + sw) * e, 0.4);
    }
}

fn add_impact(buf: &mut Buf, tb: f32, amp: f32) {
    let i0 = (tb.max(0.0) * SR as f32) as usize;
    let i1 = (((tb + 1.3).min(DUR)) * SR as f32) as usize;
    let mut lp = 0.0f32;
    let mut lp2 = 0.0f32;
    for i in i0..i1 {
        let dt = i as f32 / SR as f32 - tb;
        let f = 44.0 + 60.0 * (-dt / 0.09).exp();
        let e = (-dt / 0.38).exp() * smoothstep(0.0, 0.005, dt) * amp;
        let v = (TAU * f * dt).sin() * e;
        let n1 = buf.noise();
        let n2 = buf.noise();
        lp += 0.05 * (n1 - lp);
        lp2 += 0.05 * (n2 - lp2);
        let ne = (-dt / 0.10).exp() * amp * 0.28;
        buf.pan(i, v * 0.72 + lp * ne, -0.35);
        buf.pan(i, v * 0.72 + lp2 * ne, 0.35);
    }
}

fn add_burn(buf: &mut Buf) {
    let t0 = BURN_T;
    let i0 = (t0 * SR as f32) as usize;
    let i1 = (((t0 + 2.2).min(DUR)) * SR as f32) as usize;
    let mut lp = 0.0f32;
    let mut lp2 = 0.0f32;
    for i in i0..i1 {
        let dt = i as f32 / SR as f32 - t0;
        let e = smoothstep(0.0, 0.06, dt) * (-dt / 0.62).exp();
        let f = 46.0 + 80.0 * (-dt / 0.22).exp();
        let sub = (TAU * f * dt).sin() * e * 0.20;
        let n1 = buf.noise();
        let n2 = buf.noise();
        let cut = 0.03 + 0.20 * (-dt / 0.45).exp();
        lp += cut * (n1 - lp);
        lp2 += cut * (n2 - lp2);
        let ne = e * 0.62;
        buf.pan(i, sub * 0.7 + lp * ne, -0.5);
        buf.pan(i, sub * 0.7 + lp2 * ne, 0.5);
    }
    // Bright confirmation chord after the burn.
    for (k, &m) in [74.0f32, 81.0, 86.0].iter().enumerate() {
        let pan = -0.5 + k as f32 * 0.5;
        add_bell(buf, m, t0 + 0.08 + k as f32 * 0.05, 0.040, pan);
    }
}

fn add_rewind(buf: &mut Buf) {
    let t0 = REWIND_T;
    let t1 = RECOVER_T;
    let i0 = (t0 * SR as f32) as usize;
    let i1 = (t1 * SR as f32) as usize;
    for i in i0..i1 {
        let t = i as f32 / SR as f32;
        let u = (t - t0) / (t1 - t0);
        let e = smoothstep(0.0, 0.5, u) * 0.040 * (1.0 - 0.55 * smoothstep(0.85, 1.0, u));
        let m = 62.0 + 24.0 * u * u;
        let f = midi(m);
        let trem = 0.65 + 0.35 * (TAU * 9.0 * (t - t0)).sin();
        let v = (TAU * f * (t - t0)).sin() * e * trem;
        let v2 = (TAU * f * 1.5 * (t - t0)).sin() * e * 0.35 * trem;
        buf.pan(i, v + v2, -0.55);
        buf.pan(i, v - v2, 0.55);
    }
    // Soft reversed noise swell.
    let mut lp = 0.0f32;
    let mut lp2 = 0.0f32;
    for i in i0..i1 {
        let t = i as f32 / SR as f32;
        let u = ((t - t0) / (t1 - t0)).max(0.0).min(1.0);
        let e = u * u * 0.032;
        let n1 = buf.noise();
        let n2 = buf.noise();
        lp += (0.02 + 0.10 * u) * (n1 - lp);
        lp2 += (0.02 + 0.10 * u) * (n2 - lp2);
        buf.pan(i, lp * e, -0.4);
        buf.pan(i, lp2 * e, 0.4);
    }
    // Recovery bells.
    for (k, &m) in [74.0f32, 81.0, 86.0, 88.0].iter().enumerate() {
        add_bell(buf, m, t1 + k as f32 * 0.055, 0.045, -0.55 + k as f32 * 0.36);
    }
}

pub fn write_wav(path: &str) {
    let mut buf = Buf::new();
    // Chord progression: Dm9 -> Bbmaj7 -> Fmaj7 -> Cadd9, 4 bars of 2.5 s.
    let chords: [&[f32]; 4] = [
        &[50.0, 57.0, 60.0, 64.0],
        &[46.0, 53.0, 57.0, 62.0],
        &[45.0, 52.0, 57.0, 60.0],
        &[48.0, 55.0, 62.0, 64.0],
    ];
    let roots = [38.0f32, 34.0, 29.0, 36.0];
    let bar = 2.5f32;
    let n_bars = 16;
    for b in 0..n_bars {
        let t0 = b as f32 * bar;
        let ci = b % 4;
        // Pads with slight overlap.
        add_pad(&mut buf, chords[ci], t0 - 0.25, bar + 1.45, 0.027);
        if t0 + bar > T_OUTRO - 0.1 && b < 15 {
            add_sub(&mut buf, roots[ci], t0, bar, 0.085);
        } else {
            add_sub(&mut buf, roots[ci], t0, bar, 0.10);
        }
    }
    // Arpeggio + pulse + ticks across the four scenes.
    let arp_pattern: [usize; 16] = [0, 2, 1, 3, 2, 0, 3, 1, 0, 2, 3, 1, 2, 0, 1, 3];
    let step = 0.15625f32;
    let arp_start = 3.0f32;
    let arp_end = T_OUTRO;
    let mut n_step = 0usize;
    let mut t = arp_start;
    let mut arp_l = vec![0.0f32; buf.l.len()];
    let mut arp_r = vec![0.0f32; buf.l.len()];
    while t < arp_end {
        // Pick chord from absolute time.
        let b = (t / bar) as usize;
        let ci = b % 4;
        let notes = chords[ci];
        let idx = arp_pattern[n_step % 16];
        let m = notes[idx] + 24.0 + if n_step % 8 == 7 { 12.0 } else { 0.0 };
        let fade = if t > arp_end - 1.2 { ((arp_end - t) / 1.2).max(0.0) } else { 1.0 };
        let accent = if n_step % 4 == 0 { 1.0 } else { 0.72 };
        let amp = 0.050 * accent * fade;
        let pan: f32 = if n_step % 2 == 0 { -0.38 } else { 0.38 };
        let f = midi(m);
        let i0 = (t * SR as f32) as usize;
        let i1 = (((t + 0.9) * SR as f32) as usize).min(buf.l.len());
        for i in i0..i1 {
            let dt = i as f32 / SR as f32 - t;
            let e = (-dt / 0.16).exp() * smoothstep(0.0, 0.005, dt);
            let ph = TAU * f * dt;
            let v = (ph.sin() + 0.25 * (2.0 * ph).sin()) * e * amp;
            let gl = (0.5 - 0.5 * pan).sqrt() * 1.15;
            let gr = (0.5 + 0.5 * pan).sqrt() * 1.15;
            arp_l[i] += v * gl;
            arp_r[i] += v * gr;
        }
        n_step += 1;
        t += step;
    }
    // Ping-pong delay on the arp.
    let d = (0.469 * SR as f32) as usize;
    let n = buf.l.len();
    for i in 0..n {
        let mut l = arp_l[i];
        let mut r = arp_r[i];
        if i >= d {
            l += 0.38 * arp_r[i - d];
            r += 0.38 * arp_l[i - d];
        }
        if i >= 2 * d {
            l += 0.16 * arp_l[i - 2 * d];
            r += 0.16 * arp_r[i - 2 * d];
        }
        buf.l[i] += l;
        buf.r[i] += r;
    }
    // Soft pulse on the beat from scene 1 through the outro start.
    let beat = 0.625f32;
    let mut bt = 3.0f32;
    let mut bi = 0usize;
    while bt < T_OUTRO - 0.2 {
        let fade = if bt < 5.0 { (bt - 3.0) / 2.0 } else if bt > T_OUTRO - 1.5 { ((T_OUTRO - 0.2 - bt) / 1.3).max(0.0) } else { 1.0 };
        let amp = if bi % 4 == 0 { 0.105 } else { 0.075 } * fade;
        add_pulse(&mut buf, bt, amp);
        bt += beat;
        bi += 1;
    }
    // Scene transitions: riser + impact.
    for &tb in &[T_S1, T_S2, T_S3, T_OUTRO] {
        add_riser(&mut buf, tb);
        add_impact(&mut buf, tb, 0.16);
    }
    // Receipt ticks on reveals.
    let scene_starts = [T_S1, T_S2, T_S3];
    for &st in scene_starts.iter() {
        for i in 0..8 {
            let tt = st + 0.40 + i as f32 * 0.26;
            if tt < st + 8.6 {
                let freq = 1500.0 + (i as f32 % 3.0) * 210.0;
                add_tick(&mut buf, tt, freq, 0.020, if i % 2 == 0 { -0.3 } else { 0.3 });
            }
        }
    }
    // Outro resolve: D major add9 swell + final bell.
    add_pad(&mut buf, &[50.0, 57.0, 62.0, 66.0, 64.0], T_OUTRO - 0.1, 3.0, 0.036);
    add_sub(&mut buf, 38.0, T_OUTRO, 2.6, 0.091);
    add_bell(&mut buf, 86.0, T_OUTRO + 0.55, 0.050, -0.25);
    add_bell(&mut buf, 93.0, T_OUTRO + 0.85, 0.036, 0.25);
    // Master: gentle saturation, fade, normalize.
    let n = buf.l.len();
    let mut peak = 0.0f32;
    for i in 0..n {
        let t = i as f32 / SR as f32;
        let fade = smoothstep(0.0, 0.5, t) * (1.0 - smoothstep(DUR - 1.5, DUR, t));
        let l = (buf.l[i] * 1.25).tanh() * fade;
        let r = (buf.r[i] * 1.25).tanh() * fade;
        buf.l[i] = l;
        buf.r[i] = r;
        peak = peak.max(l.abs()).max(r.abs());
    }
    let gain = if peak > 0.0 { 0.86 / peak } else { 1.0 };
    // Write 16-bit PCM stereo WAV.
    let data_bytes = n * 4;
    let mut f = File::create(path).expect("create wav");
    let mut hdr = Vec::with_capacity(44);
    hdr.extend_from_slice(b"RIFF");
    hdr.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
    hdr.extend_from_slice(b"WAVEfmt ");
    hdr.extend_from_slice(&16u32.to_le_bytes());
    hdr.extend_from_slice(&1u16.to_le_bytes());
    hdr.extend_from_slice(&2u16.to_le_bytes());
    hdr.extend_from_slice(&(SR as u32).to_le_bytes());
    hdr.extend_from_slice(&((SR * 4) as u32).to_le_bytes());
    hdr.extend_from_slice(&4u16.to_le_bytes());
    hdr.extend_from_slice(&16u16.to_le_bytes());
    hdr.extend_from_slice(b"data");
    hdr.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    f.write_all(&hdr).expect("write header");
    let mut pcm = vec![0u8; data_bytes];
    for i in 0..n {
        let l = ((buf.l[i] * gain).max(-1.0).min(1.0) * 32767.0) as i16;
        let r = ((buf.r[i] * gain).max(-1.0).min(1.0) * 32767.0) as i16;
        let o = i * 4;
        pcm[o] = l as u8;
        pcm[o + 1] = (l >> 8) as u8;
        pcm[o + 2] = r as u8;
        pcm[o + 3] = (r >> 8) as u8;
    }
    f.write_all(&pcm).expect("write pcm");
    println!("wrote {} ({} Hz stereo 16-bit, {:.1} s, peak {:.3})", path, SR, DUR, 0.86);
}
