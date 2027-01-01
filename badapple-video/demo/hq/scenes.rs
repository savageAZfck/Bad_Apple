// BAD APPLE HQ demo: cinematic scene drawing (pure Rust, std only).
use crate::gfx::*;

const T1: f32 = 3.0;
const T2: f32 = 12.0;
const T3: f32 = 21.0;
const T_OUT: f32 = 30.0;

fn panel_header(c: &mut Canvas, pre: &Pre, x: f32, y: f32, w: f32, title: &str, sub: &str, accent: Col) {
    c.add_rect(x + 30.0, y + 32.0, 4.0, 30.0, accent, 1.0);
    c.text(x + 48.0, y + 50.0, 26.0, &pre.f_display, title, 0.9, WHITE, 0.98, Align::Left);
    c.text(x + 48.0, y + 78.0, 10.5, &pre.f_medium, sub, 1.2, MUTED, 0.92, Align::Left);
    c.add_rect(x + 30.0, y + 98.0, w - 60.0, 0.8, accent, 0.30);
}

struct RowSpec<'a> {
    label: &'a str,
    value: &'a str,
    vcol: Col,
    vk: f32,
}

fn receipt_row(c: &mut Canvas, pre: &Pre, x: f32, right: f32, y: f32, tl: f32, reveal: f32, row: &RowSpec, accent: Col) {
    let p = ease_out_cubic(((tl - reveal) / 0.40).max(0.0));
    if p <= 0.001 {
        return;
    }
    let alpha = p.min(1.0);
    let slide = (1.0 - p) * -12.0;
    c.rrect(x + slide, y + 11.0, 7.0, 7.0, 2.0, accent, 0.95 * alpha);
    c.text(x + 24.0 + slide, y + 20.0, 11.5, &pre.f_medium, row.label, 1.1, [0.62, 0.74, 0.87], 0.95 * alpha, Align::Left);
    c.text(right + slide, y + 20.5, 15.0, &pre.f_mono, row.value, 0.6, row.vcol, row.vk * alpha, Align::Right);
    c.add_rect(x, y + 42.0, right - x, 0.7, accent, 0.14 * alpha);
}

fn bar(c: &mut Canvas, x: f32, y: f32, w: f32, h: f32, frac: f32, accent: Col) {
    c.rrect(x, y, w, h, h * 0.5, [0.07, 0.11, 0.16], 0.92);
    c.rrect_stroke(x, y, w, h, h * 0.5, 0.8, [0.35, 0.48, 0.60], 0.30);
    let fw = (w * clamp01(frac)).max(0.0);
    if fw > 0.5 {
        c.rrect(x, y, fw.max(h), h, h * 0.5, accent, 0.82);
        c.rrect(x, y, fw.max(h), h * 0.45, h * 0.25, lerp3(accent, [1.0, 1.0, 1.0], 0.35), 0.35);
    }
}

fn draw_stars(c: &mut Canvas, pre: &Pre, t: f32) {
    for s in &pre.stars {
        let tw = 0.62 + 0.38 * (t * s.speed + s.phase).sin();
        let col = match s.tint {
            0 => [0.72, 0.86, 1.0],
            1 => [1.0, 0.90, 0.78],
            _ => [0.86, 0.80, 1.0],
        };
        c.glow(s.x, s.y, s.rad * 3.8, col, s.bright * tw * 0.55);
    }
}

fn hex_snip(mut seed: u32, len: usize) -> String {
    let chars = b"0123456789abcdef";
    let mut s = String::new();
    for i in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        s.push(chars[((seed >> 8) & 15) as usize] as char);
        if i == len / 2 - 1 && len > 10 {
            s.push('.');
            s.push('.');
        }
    }
    s
}

fn legend(c: &mut Canvas, pre: &Pre, x: f32, y: f32, col: Col, label: &str, alpha: f32) {
    let w = pre.f_mono.width(9.5, label, 0.8);
    c.text(x - w, y, 9.5, &pre.f_mono, label, 0.8, MUTED, 0.85 * alpha, Align::Left);
    c.glow(x - w - 14.0, y - 4.0, 7.0, col, 0.55 * alpha);
    c.rrect(x - w - 17.0, y - 7.0, 5.0, 5.0, 1.2, col, 0.95 * alpha);
}

fn lock(c: &mut Canvas, x: f32, y: f32, col: Col, k: f32) {
    c.rrect(x - 7.0, y - 2.0, 14.0, 11.0, 3.0, [0.05, 0.08, 0.12], 0.9 * k);
    c.rrect_stroke(x - 7.0, y - 2.0, 14.0, 11.0, 3.0, 0.9, col, 0.75 * k);
    c.ring(x, y - 2.0, 4.2, 1.1, col, 0.75 * k);
    c.dot(x, y + 3.5, 1.3, col, 0.85 * k);
}

// ------------------------------------------------------------ intro

pub fn draw_intro(c: &mut Canvas, pre: &Pre, tl: f32) {
    let p = ease_out_cubic(((tl - 0.15) / 1.0).max(0.0));
    let out = 1.0 - smoothstep(2.35, 2.95, tl);
    // Network constellation behind the title.
    let mut seed: u32 = 0xBAD0_11E1;
    let mut rnd = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed & 0xFFFFFF) as f32 / 0xFFFFFF as f32
    };
    let mut pts: Vec<(f32, f32)> = Vec::new();
    for i in 0..34 {
        let ang = i as f32 * 2.399 + tl * 0.06;
        let rad = 260.0 + rnd() * 430.0;
        pts.push((960.0 + ang.cos() * rad * 1.25, 520.0 + ang.sin() * rad * 0.62));
    }
    for i in 0..pts.len() {
        for k in 1..=2 {
            let j = (i + k * 5) % pts.len();
            let d = ((pts[i].0 - pts[j].0).powi(2) + (pts[i].1 - pts[j].1).powi(2)).sqrt();
            if d < 470.0 {
                c.line_a(pts[i].0, pts[i].1, pts[j].0, pts[j].1, [0.32, 0.46, 0.84], 0.10 * p * out, 0.8);
            }
        }
    }
    for (i, pt) in pts.iter().enumerate() {
        let tw = 0.55 + 0.45 * (tl * (1.2 + (i % 5) as f32 * 0.3) + i as f32).sin();
        c.dot(pt.0, pt.1, 1.8, if i % 3 == 0 { A2 } else { A1 }, 0.42 * p * out * tw);
    }
    c.glow(960.0, 510.0, 560.0, [1.0, 0.36, 0.30], 0.13 * p * out);
    let spacing = 26.0 - 14.0 * p;
    c.text_sh(960.0, 542.0, 118.0, &pre.f_display, "BAD APPLE", spacing, WHITE, p * out, Align::Center);
    let lw = 660.0 * ease_out_cubic(((tl - 0.45) / 0.9).max(0.0));
    if lw > 1.0 {
        c.glow(960.0, 586.0, lw * 0.35, [1.0, 0.42, 0.34], 0.14 * out);
        c.add_rect(960.0 - lw * 0.5, 584.5, lw, 1.6, [1.0, 0.46, 0.38], 0.88 * out);
        c.add_rect(960.0 - lw * 0.5, 584.0, lw, 0.7, [1.0, 0.92, 0.86], 0.45 * out);
    }
    let a_sub = smoothstep(0.75, 1.45, tl) * out;
    c.text(960.0, 636.0, 19.0, &pre.f_medium, "TRI-BRAIN 26B ON A 16 GB MAC", 4.2, [0.86, 0.92, 1.0], 0.94 * a_sub, Align::Center);
    let a_small = smoothstep(1.15, 1.85, tl) * out;
    c.text(960.0, 678.0, 11.5, &pre.f_mono, "THREE BRAINS / TWO CHIPS / ZERO CLOUD", 2.4, MUTED, 0.90 * a_small, Align::Center);
    c.text(960.0, 420.0, 10.5, &pre.f_mono, "SOVEREIGN PERSONAL AGI", 4.6, [1.0, 0.56, 0.46], 0.85 * p * out, Align::Center);
    let bw = 560.0;
    let by0 = 462.0;
    let by1 = 708.0;
    let a_tick = smoothstep(0.4, 1.0, tl) * out;
    for &(bx, by, sx, sy) in &[
        (960.0 - bw, by0, 1.0f32, 1.0f32),
        (960.0 + bw, by0, -1.0, 1.0),
        (960.0 - bw, by1, 1.0, -1.0),
        (960.0 + bw, by1, -1.0, -1.0),
    ] {
        let xs = if sx > 0.0 { bx } else { bx - 18.0 };
        let ys = if sy > 0.0 { by } else { by - 18.0 };
        c.add_rect(xs, by, 18.0, 1.0, A1, 0.55 * a_tick);
        c.add_rect(bx, ys, 1.0, 18.0, A1, 0.55 * a_tick);
    }
}

// ------------------------------------------------------------ scene 1: tri-brain / ANE

pub fn draw_scene1(c: &mut Canvas, pre: &Pre, tl: f32) {
    let accent = A1;
    let u = tl / 9.0;
    c.panel(PX, PY, PW, PH, accent);
    c.set_clip(PX + 2.0, PY + 2.0, PW - 4.0, PH - 4.0);
    let cx = PX + PW * 0.5;

    // Faint neural lattice background.
    for gy in 0..5 {
        for gx in 0..10 {
            let x = PX + 70.0 + gx as f32 * 108.0 + ((gx * 7 + gy * 13) % 17) as f32 * 2.0;
            let y = PY + 150.0 + gy as f32 * 115.0;
            let pulse_k = 0.10 + 0.08 * pulse(tl + gx as f32 * 0.3 + gy as f32 * 0.2, 0.35);
            c.dot(x, y, 0.9, [0.42, 0.62, 0.86], pulse_k);
            if gx < 9 {
                c.line_a(x, y, x + 108.0, y + 12.0, [0.30, 0.46, 0.68], 0.08, 0.7);
            }
            if gy < 4 {
                c.line_a(x, y, x - 18.0, y + 115.0, [0.30, 0.46, 0.68], 0.07, 0.7);
            }
        }
    }
    c.glow(cx, PY + 370.0, 460.0, [0.06, 0.22, 0.38], 0.18);

    // Route cycles: 0 -> 8B everyday, 1 -> 14B hard (unloads Brain 2), 2 -> 4B ANE reflex.
    let cyc = tl / 3.0;
    let cycle_i = (cyc.floor() as i32) % 3;
    let ph = cyc - cyc.floor();
    let active = match cycle_i {
        0 => 1,
        1 => 2,
        _ => 0,
    };
    let route_names = ["4B / ANE REFLEX", "8B / GPU EVERYDAY", "14B / GPU HARD"];
    let route_cols = [A3, A1, A4];
    let rcol = route_cols[active];

    // Query pill and router.
    let qx = cx;
    let qy = PY + 142.0;
    let rrx = cx;
    let rry = PY + 244.0;
    c.rrect(qx - 110.0, qy - 24.0, 220.0, 40.0, 10.0, [0.06, 0.10, 0.15], 0.9);
    c.rrect_stroke(qx - 110.0, qy - 24.0, 220.0, 40.0, 10.0, 0.9, [0.48, 0.66, 0.86], 0.55);
    c.text(qx, qy + 4.0, 11.0, &pre.f_mono, "USER QUERY", 1.8, [0.82, 0.92, 1.0], 0.95, Align::Center);
    // Query packet travels to router during first 0.35 of each cycle.
    let t_q = (ph / 0.32).min(1.0);
    if t_q < 1.0 {
        let py = qy + 16.0 + (rry - 76.0 - (qy + 16.0)) * ease_in_out(t_q);
        c.line_a(qx, qy + 16.0, qx, rry - 60.0, [0.42, 0.64, 0.86], 0.35, 1.0);
        c.dot(qx, py, 3.2, [0.80, 0.95, 1.0], 1.0);
    }
    c.glow(rrx, rry, 72.0, rcol, 0.16 + 0.10 * pulse(tl, 1.2));
    c.ring(rrx, rry, 46.0, 1.8, rcol, 0.85);
    c.ring(rrx, rry, 58.0, 0.9, rcol, 0.35 * (0.6 + 0.4 * pulse(tl, 0.9)));
    c.text(rrx, rry - 6.0, 11.0, &pre.f_display, "NLL ROUTER", 1.2, WHITE, 0.96, Align::Center);
    c.text(rrx, rry + 14.0, 9.5, &pre.f_mono, "tau4 = 0.012", 0.6, [0.72, 0.90, 1.0], 0.92, Align::Center);

    // Brain cards.
    let card_w = 306.0f32;
    let card_h = 208.0f32;
    let card_y = PY + 404.0;
    let card_xs = [PX + 86.0, PX + 403.0, PX + 720.0];
    let brains: [(&str, &str, &str, &str, Col); 3] = [
        ("BRAIN 1", "4B ANE", "REFLEX ROUTER", "ANE :E5RT", A3),
        ("BRAIN 2", "8B GPU", "EVERYDAY REASONING", "MLX / 24.2 TOK/S", A1),
        ("BRAIN 3", "14B GPU", "HARD ESCALATION", "LAZY START / 4.34 TOK/S", A4),
    ];
    for i in 0..3 {
        let bx = card_xs[i];
        let is_active = i == active;
        let dimmed = !is_active && !(active == 2 && i == 1); // Brain 2 hidden when Brain 3 escalates.
        let bcol = brains[i].4;
        let glow_k = if is_active { 0.90 } else if dimmed { 0.30 } else { 0.45 };
        c.rrect(bx, card_y, card_w, card_h, 14.0, [0.014, 0.026, 0.046], if dimmed { 0.55 } else { 0.86 });
        c.rrect_topglow(bx, card_y, card_w, card_h, 14.0, bcol, if is_active { 0.20 } else { 0.07 });
        c.rrect_stroke(bx, card_y, card_w, card_h, 14.0, if is_active { 1.6 } else { 0.9 }, bcol, glow_k);
        if is_active {
            c.glow(bx + card_w * 0.5, card_y + card_h * 0.5, 190.0, bcol, 0.14);
        }
        c.text(bx + 24.0, card_y + 36.0, 13.0, &pre.f_mono, brains[i].0, 2.0, if dimmed { MUTED } else { bcol }, glow_k, Align::Left);
        c.text(bx + 24.0, card_y + 90.0, 36.0, &pre.f_display, brains[i].1, 0.8, if dimmed { [0.48, 0.58, 0.68] } else { WHITE }, glow_k, Align::Left);
        c.add_rect(bx + 24.0, card_y + 106.0, card_w - 48.0, 0.8, bcol, 0.35 * glow_k);
        c.text(bx + 24.0, card_y + 134.0, 10.5, &pre.f_medium, brains[i].2, 1.3, if dimmed { DIM } else { [0.78, 0.90, 1.0] }, glow_k, Align::Left);
        if active == 2 && i == 1 {
            c.text(bx + 24.0, card_y + 162.0, 9.0, &pre.f_mono, "UNLOADED BEFORE ESCALATION", 0.6, [1.0, 0.62, 0.52], 0.92 * glow_k, Align::Left);
        } else {
            c.text(bx + 24.0, card_y + 162.0, 9.5, &pre.f_mono, brains[i].3, 0.7, if dimmed { DIM } else { [0.60, 0.78, 0.90] }, glow_k, Align::Left);
        }
        // Small status lamp.
        c.dot(bx + card_w - 28.0, card_y + 28.0, 2.6, if is_active { bcol } else { [0.30, 0.40, 0.50] }, if is_active { 0.95 } else { 0.5 });
    }

    // Traveling packet from router to the active brain.
    let t_b = ((ph - 0.34) / 0.50).clamp(0.0, 1.0);
    if t_b > 0.0 {
        let bx = card_xs[active] + card_w * 0.5;
        let by = card_y;
        let sx = rrx + (bx - rrx) * t_b;
        let sy = rry + 48.0 + (by - 18.0 - (rry + 48.0)) * ease_in_out(t_b);
        let prev = ((t_b - 0.05).max(0.0));
        let px = rrx + (bx - rrx) * prev;
        let py = rry + 48.0 + (by - 18.0 - (rry + 48.0)) * ease_in_out(prev);
        c.line(px, py, sx, sy, rcol, 0.55, 2.0);
        c.dot(sx, sy, 3.4, lerp3(rcol, WHITE, 0.4), 1.0);
    }
    // Dashed connector lines from router to each brain.
    for i in 0..3 {
        let bx = card_xs[i] + card_w * 0.5;
        let by = card_y;
        let dx = bx - rrx;
        let dy = by - (rry + 48.0);
        let len = (dx * dx + dy * dy).sqrt();
        let n = (len / 14.0) as i32;
        for k in 0..n {
            if k % 2 == 0 {
                let t0 = k as f32 / n as f32;
                let t1 = (k as f32 + 0.6) / n as f32;
                c.line_a(rrx + dx * t0, rry + 48.0 + dy * t0, rrx + dx * t1, rry + 48.0 + dy * t1, [0.36, 0.52, 0.72], if i == active { 0.42 } else { 0.20 }, 0.9);
            }
        }
    }

    // Route state pill.
    c.rrect(cx - 128.0, PY + 330.0, 256.0, 38.0, 9.0, mulc(rcol, 0.10), 0.9);
    c.rrect_stroke(cx - 128.0, PY + 330.0, 256.0, 38.0, 9.0, 0.9, rcol, 0.55);
    c.text(cx, PY + 355.0, 11.0, &pre.f_mono, &format!("ROUTE  {}", route_names[active]), 1.2, lerp3(rcol, WHITE, 0.35), 0.96, Align::Center);

    c.tag(PX + 26.0, PY + 34.0, 10.0, &pre.f_mono, "TRI-BRAIN ROUTER / THREE BRAINS ON TWO CHIPS", [0.80, 0.94, 1.0], 0.90);
    legend(c, pre, PX + PW - 26.0, PY + 34.0, A3, "ANE", 1.0);
    legend(c, pre, PX + PW - 26.0, PY + 54.0, A1, "GPU", 1.0);
    c.tag(PX + 26.0, PY + PH - 28.0, 10.0, &pre.f_mono, "NLL ROUTING tau4 = 0.012 / BRAIN 2 UNLOADED BEFORE BRAIN 3 / LEDGERED brain_route", [0.70, 0.88, 0.98], 0.88);
    c.reset_clip();
    c.rrect_stroke(PX, PY, PW, PH, 16.0, 1.0, accent, 0.45);

    // Right panel.
    c.panel(RX, PY, RW, PH, accent);
    panel_header(c, pre, RX, PY, RW, "TRI-BRAIN ROUTER", "THREE BRAINS ON TWO CHIPS / NLL THRESHOLD ROUTE", accent);
    let rows = [
        RowSpec { label: "BRAIN 1 / ANE", value: "4B ANE :E5RT", vcol: [0.78, 0.98, 0.88], vk: 0.96 },
        RowSpec { label: "BRAIN 2 / GPU", value: "8B GPU MLX", vcol: [0.78, 0.94, 1.0], vk: 0.96 },
        RowSpec { label: "BRAIN 3 / GPU", value: "14B GPU LAZY", vcol: A4, vk: 0.97 },
        RowSpec { label: "TOTAL PARAMS", value: "26B", vcol: WHITE, vk: 0.96 },
        RowSpec { label: "HOST UNIFIED MEMORY", value: "16 GB", vcol: WHITE, vk: 0.96 },
        RowSpec { label: "REFLEX DECODE", value: "24.2 TOK/S", vcol: [0.80, 0.95, 1.0], vk: 0.96 },
        RowSpec { label: "HARD ESCALATION", value: "92X FASTER", vcol: A4, vk: 0.97 },
        RowSpec { label: "ROUTER THRESHOLD tau4", value: "0.012", vcol: [0.80, 0.95, 1.0], vk: 0.96 },
    ];
    let x = RX + 36.0;
    let right = RX + RW - 36.0;
    for (i, row) in rows.iter().enumerate() {
        receipt_row(c, pre, x, right, PY + 110.0 + i as f32 * 47.0, tl, 0.40 + i as f32 * 0.24, row, accent);
    }
    // Footprint gauges.
    let yy = PY + 510.0;
    c.text(x, yy + 14.0, 10.5, &pre.f_medium, "PEAK FOOTPRINT 8.19 GIB / 16 GIB", 1.2, MUTED, 0.9, Align::Left);
    c.text(right, yy + 16.0, 13.0, &pre.f_mono, "51%", 0.6, A1, 0.95, Align::Right);
    bar(c, x, yy + 26.0, right - x, 11.0, 8.19 / 16.0, A1);
    c.text(x, yy + 60.0, 10.0, &pre.f_mono, "ROLLING 14B CORTEX 0.36 GIB / 4 GIB / SWAP 0.10 GIB", 0.5, [0.62, 0.82, 0.92], 0.88, Align::Left);
    let chip_y = yy + 76.0;
    c.rrect(x, chip_y, right - x, 26.0, 7.0, mulc(accent, 0.10), 0.85);
    c.rrect_stroke(x, chip_y, right - x, 26.0, 7.0, 0.8, accent, 0.35);
    c.text(x + 12.0, chip_y + 17.5, 9.5, &pre.f_mono, "REFLEX 8B: 24.2 TOK/S / HARD 14B: 2.30 S / 4.34 TOK/S", 0.4, [0.80, 0.93, 1.0], 0.92, Align::Left);

    c.text(64.0, 900.0, 11.0, &pre.f_mono, "4B ANE + 8B GPU + 14B GPU / QWEN3 4-BIT / ROUTER tau4 0.012 / 26B ON 16 GB", 0.6, [0.78, 0.92, 1.0], 0.88, Align::Left);
    c.text(64.0, 926.0, 10.0, &pre.f_medium, "SIMPLE QUERY ANSWERS ON BRAIN 2 / HARD QUERY WAKES BRAIN 3 LAZILY", 1.4, DIM, 0.9, Align::Left);
}

// ------------------------------------------------------------ scene 2: firewall + ledger + sovereignty

pub fn draw_scene2(c: &mut Canvas, pre: &Pre, tl: f32) {
    let accent = A2;
    let u = tl / 9.0;
    c.panel(PX, PY, PW, PH, accent);
    c.set_clip(PX + 2.0, PY + 2.0, PW - 4.0, PH - 4.0);
    c.glow(PX + 560.0, PY + 250.0, 420.0, [0.22, 0.10, 0.34], 0.15);

    // --- Top half: output firewall token stream.
    let fw_y = PY + 214.0;
    c.tag(PX + 26.0, PY + 34.0, 10.0, &pre.f_mono, "OUTPUT FIREWALL / STREAMING AHO-CORASICK", [0.94, 0.84, 1.0], 0.90);
    let gate_x = PX + 760.0;
    // DFA states row.
    let states = ["q0", "q1", "q2", "q3", "q4", "q5"];
    let scan_phase = (tl * 1.6).floor() as usize % states.len();
    for (i, st) in states.iter().enumerate() {
        let sx = PX + 92.0 + i as f32 * 148.0;
        let sy = PY + 108.0;
        let on = i == scan_phase;
        c.rrect(sx - 34.0, sy - 18.0, 68.0, 36.0, 10.0, [0.05, 0.08, 0.13], 0.85);
        c.rrect_stroke(sx - 34.0, sy - 18.0, 68.0, 36.0, 10.0, if on { 1.2 } else { 0.7 }, accent, if on { 0.85 } else { 0.35 });
        c.text(sx, sy + 5.0, 10.5, &pre.f_mono, st, 0.8, if on { [0.96, 0.88, 1.0] } else { MUTED }, if on { 0.96 } else { 0.75 }, Align::Center);
        if i < states.len() - 1 {
            c.line(sx + 34.0, sy, sx + 114.0, sy, accent, if on { 0.65 } else { 0.22 }, 1.2);
        }
    }
    // Streaming tokens crossing the gate.
    let tokens = ["the", "local", "model", "streams", "tokens", "through", "the", "firewall", "and", "releases", "only", "clean", "text"];
    let tokens2 = ["blocked", "secret", "pattern", "REDACTED", "clean", "tokens"];
    let flow = (tl * 0.22) % 1.0;
    for lane in 0..2 {
        let lane_y = fw_y + lane as f32 * 54.0;
        let toks: &[&str] = if lane == 0 { &tokens } else { &tokens2 };
        let n = toks.len();
        for i in 0..n * 2 {
            let idx = i % n;
            let base = idx as f32 / n as f32 + flow;
            let frac = base % 1.0;
            let tx = PX + 70.0 + frac * (PW - 140.0);
            if tx < PX + 70.0 || tx > PX + PW - 70.0 {
                continue;
            }
            let label = toks[idx];
            let w = pre.f_mono.width(9.5, label, 0.5) + 20.0;
            let blocked = lane == 1 && idx == 1;
            let before_gate = tx < gate_x;
            let mut col = if blocked { ARED } else { [0.72, 0.86, 0.96] };
            let mut alpha = 0.85;
            let mut text = label;
            if blocked && !before_gate {
                col = [1.0, 0.42, 0.34];
                alpha = 0.95;
                text = "[Output firewall]";
            }
            let bw2 = if blocked && !before_gate { pre.f_mono.width(9.5, text, 0.5) + 20.0 } else { w };
            c.rrect(tx - 10.0, lane_y - 17.0, bw2, 30.0, 7.0, [0.04, 0.07, 0.11], 0.82);
            c.rrect_stroke(tx - 10.0, lane_y - 17.0, bw2, 30.0, 7.0, if blocked { 1.0 } else { 0.6 }, col, if blocked { 0.65 } else { 0.25 });
            c.text(tx, lane_y + 3.5, 9.5, &pre.f_mono, text, 0.5, col, alpha, Align::Left);
            let _ = w;
        }
    }
    // Scan gate line.
    let gate_glow = 0.55 + 0.35 * pulse(tl, 2.4);
    c.glow(gate_x, fw_y + 54.0, 46.0, accent, 0.22 * gate_glow);
    c.add_rect(gate_x, fw_y - 42.0, 1.6, 150.0, accent, 0.75);
    c.text(gate_x, fw_y + 122.0, 9.0, &pre.f_mono, "DFA SCAN / BLOCK ON MATCH", 1.0, [0.84, 0.76, 0.96], 0.85, Align::Center);
    c.add_rect(PX + 36.0, PY + 446.0, PW - 72.0, 0.8, accent, 0.25);

    // --- Bottom half: hash-chained ledger.
    let ly = PY + 490.0;
    c.tag(PX + 26.0, ly, 10.0, &pre.f_mono, "HASH-CHAINED AUDIT LEDGER / EVERY QUERY, TOOL AND RESPONSE", [0.94, 0.88, 1.0], 0.90);
    let blocks: [(&str, u32); 5] = [
        ("GENESIS", 0xA11CE),
        ("query", 0xB2C3D),
        ("tool_call", 0xC4D5E),
        ("council", 0xD6E7F),
        ("response", 0xE8F90),
    ];
    let bw = 182.0f32;
    let bh = 128.0f32;
    let gap = (PW - 72.0 - bw * 5.0) / 4.0;
    let bx0 = PX + 36.0;
    let active_blk = ((tl * 0.9).floor() as usize) % 5;
    for (i, &(label, seed)) in blocks.iter().enumerate() {
        let bx = bx0 + i as f32 * (bw + gap);
        let on = i == active_blk;
        let pop = if on { 1.0 } else { 0.0 };
        let by = ly + 34.0;
        c.rrect(bx, by, bw, bh, 10.0, [0.016, 0.028, 0.048], if on { 0.92 } else { 0.78 });
        c.rrect_topglow(bx, by, bw, bh, 10.0, accent, 0.12 + 0.12 * pop);
        c.rrect_stroke(bx, by, bw, bh, 10.0, if on { 1.4 } else { 0.8 }, accent, if on { 0.85 } else { 0.40 });
        c.text(bx + 14.0, by + 30.0, 10.0, &pre.f_mono, label, 1.0, if on { [0.96, 0.88, 1.0] } else { MUTED }, 0.95, Align::Left);
        c.add_rect(bx + 14.0, by + 42.0, bw - 28.0, 0.6, accent, 0.30);
        c.text(bx + 14.0, by + 68.0, 9.0, &pre.f_mono, &hex_snip(seed, 16), 0.3, if on { [0.86, 0.96, 1.0] } else { [0.58, 0.72, 0.86] }, 0.92, Align::Left);
        c.text(bx + 14.0, by + 92.0, 9.0, &pre.f_mono, &format!("prev {}", hex_snip(seed.wrapping_mul(7).wrapping_add(3), 8)), 0.3, DIM, 0.9, Align::Left);
        if i < blocks.len() - 1 {
            let ax = bx + bw + 10.0;
            let ay = by + bh * 0.5;
            let ax2 = bx + bw + gap - 10.0;
            c.line(ax, ay, ax2, ay, accent, 0.55, 1.6);
            c.line(ax2 - 8.0, ay - 6.0, ax2, ay, accent, 0.60, 1.6);
            c.line(ax2 - 8.0, ay + 6.0, ax2, ay, accent, 0.60, 1.6);
        }
    }
    c.text(PX + 36.0, ly + 190.0, 10.0, &pre.f_mono, "HMAC-SHA256 CHAIN / INDEPENDENT SOVEREIGN COPY / SECURE ENCLAVE CHECKPOINTS", 0.6, [0.82, 0.72, 0.96], 0.90, Align::Left);
    // Shield / SLICKS v2 badge below the token lanes.
    let sx = PX + PW - 250.0;
    let sy2 = PY + 314.0;
    c.rrect(sx, sy2, 214.0, 40.0, 10.0, [0.10, 0.07, 0.18], 0.85);
    c.rrect_stroke(sx, sy2, 214.0, 40.0, 10.0, 0.9, [0.82, 0.66, 1.0], 0.55);
    lock(c, sx + 28.0, sy2 + 22.0, [0.86, 0.72, 1.0], 1.0);
    c.text(sx + 48.0, sy2 + 25.5, 10.0, &pre.f_mono, "SLICKS V2 / ENCLAVE", 0.8, [0.90, 0.84, 1.0], 0.93, Align::Left);

    c.tag(PX + 26.0, PY + PH - 28.0, 10.0, &pre.f_mono, "REDACT SECRETS + PII / VERIFY EVERY LINE / IFY WATCHDOG 14-DAY BASELINE", [0.86, 0.78, 0.98], 0.88);
    c.reset_clip();
    c.rrect_stroke(PX, PY, PW, PH, 16.0, 1.0, accent, 0.45);

    // Right panel.
    c.panel(RX, PY, RW, PH, accent);
    panel_header(c, pre, RX, PY, RW, "FIREWALL + LEDGER", "STREAMING DEFENSE / VERIFIABLE AUDIT / SOVEREIGN KEYS", accent);
    let rows = [
        RowSpec { label: "OUTPUT FIREWALL", value: "AHO-CORASICK", vcol: [0.94, 0.86, 1.0], vk: 0.96 },
        RowSpec { label: "FIREWALL ENGINE", value: "STREAMING DFA", vcol: [0.94, 0.86, 1.0], vk: 0.96 },
        RowSpec { label: "LEDGER", value: "HASH-CHAINED JSONL", vcol: [0.94, 0.86, 1.0], vk: 0.96 },
        RowSpec { label: "DIGEST", value: "HMAC-SHA256", vcol: [0.94, 0.86, 1.0], vk: 0.96 },
        RowSpec { label: "SOVEREIGN COPY", value: "INDEPENDENT CHAIN", vcol: A4, vk: 0.97 },
        RowSpec { label: "CHECKPOINTS", value: "SECURE ENCLAVE", vcol: A4, vk: 0.97 },
        RowSpec { label: "IPC AUTH", value: "SLICKS V2", vcol: [0.94, 0.86, 1.0], vk: 0.96 },
        RowSpec { label: "COUNCIL OF MINDS", value: "14 SEATS", vcol: A4, vk: 0.97 },
    ];
    let x = RX + 36.0;
    let right = RX + RW - 36.0;
    for (i, row) in rows.iter().enumerate() {
        receipt_row(c, pre, x, right, PY + 110.0 + i as f32 * 47.0, tl, 0.40 + i as f32 * 0.24, row, accent);
    }
    let yy = PY + 510.0;
    c.text(x, yy + 14.0, 10.5, &pre.f_medium, "LEDGER VERIFICATION", 1.2, MUTED, 0.9, Align::Left);
    let ok = smoothstep(0.4, 0.9, u);
    c.text(right, yy + 16.0, 13.0, &pre.f_mono, "CHAIN OK", 0.7, A3, (0.55 + 0.40 * pulse(tl, 1.4)) * ok, Align::Right);
    bar(c, x, yy + 26.0, right - x, 11.0, 1.0 * ok, A3);
    c.text(x, yy + 60.0, 9.5, &pre.f_mono, "QUERY / TOOL / COUNCIL / RESPONSE -> HASH CHAIN", 0.5, [0.80, 0.92, 1.0], 0.88, Align::Left);
    let chip_y = yy + 76.0;
    c.rrect(x, chip_y, right - x, 26.0, 7.0, mulc(accent, 0.10), 0.85);
    c.rrect_stroke(x, chip_y, right - x, 26.0, 7.0, 0.8, accent, 0.35);
    c.text(x + 12.0, chip_y + 17.5, 9.5, &pre.f_mono, "14-SEAT COUNCIL / APPROVAL-GATED ACTIONS / KILL SWITCH", 0.4, [0.86, 0.80, 1.0], 0.92, Align::Left);

    c.text(64.0, 900.0, 11.0, &pre.f_mono, "AHO-CORASICK OUTPUT FIREWALL / HMAC-SHA256 HASH-CHAINED LEDGER / SOVEREIGN COPY + ENCLAVE CHECKPOINTS", 0.5, [0.82, 0.74, 0.96], 0.88, Align::Left);
    c.text(64.0, 926.0, 10.0, &pre.f_medium, "EVERY QUERY, TOOL CALL AND RESPONSE IS JOURNALED / SECRETS AND PII REDACTED BEFORE WRITE", 1.4, DIM, 0.9, Align::Left);
}

// ------------------------------------------------------------ scene 3: mesh-brain

pub fn draw_scene3(c: &mut Canvas, pre: &Pre, tl: f32) {
    let accent = A3;
    let u = tl / 9.0;
    c.panel(PX, PY, PW, PH, accent);
    c.set_clip(PX + 2.0, PY + 2.0, PW - 4.0, PH - 4.0);
    c.glow(PX + 560.0, PY + 360.0, 480.0, [0.08, 0.26, 0.18], 0.16);

    // Mesh topology: three hosts in a pipeline.
    let hosts: [(&str, &str, f32, f32, usize); 3] = [
        ("MAC A", "RANK 0", PX + 250.0, PY + 250.0, 0),
        ("MAC B", "RANK 1", PX + 560.0, PY + 170.0, 1),
        ("MAC C", "RANK 2", PX + 872.0, PY + 250.0, 2),
    ];
    // Outer mesh rings for visual depth.
    for i in 0..3 {
        let (_, _, hx, hy, _) = hosts[i];
        c.ring(hx, hy, 108.0 + 5.0 * pulse(tl + i as f32 * 0.8, 0.5), 0.9, accent, 0.20);
        c.ring(hx, hy, 132.0, 0.7, accent, 0.12);
    }
    // Pipeline links with encrypted frame packets.
    for i in 0..2 {
        let (_, _, ax, ay, _) = hosts[i];
        let (_, _, bx, by, _) = hosts[i + 1];
        let mx = (ax + bx) * 0.5;
        let my = (ay + by) * 0.5 - 24.0;
        c.line(ax + 82.0, ay, bx - 82.0, by, accent, 0.50, 1.8);
        // Arc variant for depth.
        c.line(ax + 82.0, ay + 10.0, mx, my + 36.0, accent, 0.30, 1.1);
        c.line(mx, my + 36.0, bx - 82.0, by + 10.0, accent, 0.30, 1.1);
        lock(c, mx - 10.0, my + 52.0, accent, 1.0);
        // Moving packets.
        for k in 0..3 {
            let f = ((tl * 0.55 + k as f32 * 0.33 + i as f32 * 0.17) % 1.0);
            let sx = ax + 82.0 + (bx - 82.0 - (ax + 82.0)) * f;
            let sy = ay + (by - ay) * f - (if f > 0.5 { 1.0 } else { 0.0 });
            c.dot(sx, sy, 2.4, [0.72, 1.0, 0.84], 0.85 * (0.55 + 0.45 * (f * 3.14).sin()));
        }
        let lw = pre.f_mono.width(9.0, "AES-256-GCM + HMAC", 0.6);
        c.tag(mx - lw * 0.5, PY + 398.0, 9.0, &pre.f_mono, "AES-256-GCM + HMAC", [0.70, 0.92, 0.80], 0.86);
    }
    // Hosts.
    for i in 0..3 {
        let (name, rank, hx, hy, _) = hosts[i];
        let hw = 166.0f32;
        let hh = 122.0f32;
        let on = ((tl * 0.8).floor() as usize + 0) % 3 == i;
        c.rrect(hx - hw * 0.5, hy - hh * 0.5, hw, hh, 12.0, [0.014, 0.028, 0.044], 0.92);
        c.rrect_topglow(hx - hw * 0.5, hy - hh * 0.5, hw, hh, 12.0, accent, 0.12 + if on { 0.10 } else { 0.0 });
        c.rrect_stroke(hx - hw * 0.5, hy - hh * 0.5, hw, hh, 12.0, if on { 1.4 } else { 0.8 }, accent, if on { 0.85 } else { 0.45 });
        c.dot(hx - hw * 0.5 + 18.0, hy - hh * 0.5 + 18.0, 2.4, A3, 0.95);
        c.text(hx, hy - 12.0, 16.0, &pre.f_display, name, 1.4, WHITE, 0.95, Align::Center);
        c.text(hx, hy + 20.0, 10.5, &pre.f_mono, rank, 1.2, [0.76, 0.96, 0.86], 0.92, Align::Center);
        c.text(hx, hy + 42.0, 8.8, &pre.f_mono, "ONLINE / TCP", 0.5, MUTED, 0.85, Align::Center);
    }

    // Layer partition strip.
    let sy = PY + 486.0;
    let sx0 = PX + 90.0;
    let sw = PW - 180.0;
    c.text(sx0, sy, 10.5, &pre.f_medium, "MODEL LAYER PARTITION / EACH RANK HOLDS ONE SLICE", 1.2, MUTED, 0.9, Align::Left);
    let cols = [A3, [0.44, 0.90, 0.78], [0.66, 0.94, 0.74]];
    for i in 0..3 {
        let seg = sw / 3.0;
        let bx = sx0 + i as f32 * seg;
        let f = clamp01((tl - 0.5 - i as f32 * 0.6) / 0.6);
        let on = cols[i];
        c.rrect(bx + 3.0, sy + 16.0, (seg - 6.0) * f.max(0.05), 44.0, 8.0, mulc(on, 0.16), 0.95);
        c.rrect_stroke(bx + 3.0, sy + 16.0, (seg - 6.0) * f.max(0.05), 44.0, 8.0, 0.9, on, 0.65);
        c.text(bx + 18.0, sy + 44.0, 10.5, &pre.f_mono, &format!("RANK {}", i), 1.2, lerp3(on, WHITE, 0.3), 0.94, Align::Left);
        c.text(bx + seg - 18.0, sy + 44.0, 9.5, &pre.f_mono, "LAYERS", 1.0, MUTED, 0.8, Align::Right);
    }
    // Token flow label.
    c.rrect(PX + 90.0, PY + 572.0, PW - 180.0, 38.0, 8.0, [0.04, 0.08, 0.10], 0.8);
    c.text(PX + PW * 0.5, PY + 597.0, 10.5, &pre.f_mono, "TOKEN -> RANK 0 EMBED -> RANK 1 LAYERS -> RANK 2 HEAD -> TOKEN", 0.8, [0.78, 0.96, 0.86], 0.90, Align::Center);
    // Dashboard / control center badge.
    let bx = PX + PW - 330.0;
    let by = PY + 34.0;
    c.rrect(bx, by - 20.0, 280.0, 34.0, 9.0, [0.05, 0.10, 0.08], 0.85);
    c.rrect_stroke(bx, by - 20.0, 280.0, 34.0, 9.0, 0.8, accent, 0.45);
    c.text(bx + 14.0, by + 3.0, 9.0, &pre.f_mono, "CONTROL CENTER 127.0.0.1:8787", 0.5, [0.76, 0.94, 0.84], 0.9, Align::Left);

    c.tag(PX + 26.0, PY + 34.0, 10.0, &pre.f_mono, "MESH-BRAIN / LAYER-SPLIT DISTRIBUTED INFERENCE", [0.82, 0.98, 0.88], 0.90);
    c.tag(PX + 26.0, PY + PH - 28.0, 10.0, &pre.f_mono, "MUTUAL HMAC NONCE / AES-256-GCM WIRE / OFF BY DEFAULT FOR AIR-GAP CERT", [0.72, 0.94, 0.82], 0.88);
    c.reset_clip();
    c.rrect_stroke(PX, PY, PW, PH, 16.0, 1.0, accent, 0.45);

    // Right panel.
    c.panel(RX, PY, RW, PH, accent);
    panel_header(c, pre, RX, PY, RW, "MESH-BRAIN", "PIPELINE-PARALLEL INFERENCE / ENCRYPTED TCP WIRE", accent);
    let rows = [
        RowSpec { label: "TOPOLOGY", value: "PIPELINE-PARALLEL", vcol: [0.84, 1.0, 0.92], vk: 0.96 },
        RowSpec { label: "WIRE AUTH", value: "MUTUAL HMAC NONCE", vcol: [0.84, 1.0, 0.92], vk: 0.96 },
        RowSpec { label: "WIRE CRYPTO", value: "AES-256-GCM", vcol: [0.84, 1.0, 0.92], vk: 0.96 },
        RowSpec { label: "FRAMING", value: "LEN + JSON + TENSORS", vcol: [0.84, 1.0, 0.92], vk: 0.96 },
        RowSpec { label: "WATCHDOG", value: "120 S DEAD-PEER", vcol: [0.84, 1.0, 0.92], vk: 0.96 },
        RowSpec { label: "RANK LOSS", value: "PIPELINE RESET", vcol: A4, vk: 0.97 },
        RowSpec { label: "DEFAULT", value: "OFF / AIR-GAP", vcol: A4, vk: 0.97 },
        RowSpec { label: "CONTROL CENTER", value: "127.0.0.1:8787", vcol: [0.84, 1.0, 0.92], vk: 0.96 },
    ];
    let x = RX + 36.0;
    let right = RX + RW - 36.0;
    for (i, row) in rows.iter().enumerate() {
        receipt_row(c, pre, x, right, PY + 110.0 + i as f32 * 47.0, tl, 0.40 + i as f32 * 0.24, row, accent);
    }
    let yy = PY + 510.0;
    let online = 3.0 * smoothstep(0.1, 0.8, u);
    c.text(x, yy + 14.0, 10.5, &pre.f_medium, "RANKS ONLINE", 1.2, MUTED, 0.9, Align::Left);
    c.text(right, yy + 16.0, 13.0, &pre.f_mono, &format!("{:.0} / 3", online), 0.6, A3, 0.96, Align::Right);
    bar(c, x, yy + 26.0, right - x, 11.0, online / 3.0, A3);
    c.text(x, yy + 60.0, 9.5, &pre.f_mono, "FAILED STEP RESETS PIPELINE / KV CACHE RETRIED ONCE", 0.5, [0.70, 0.90, 0.80], 0.88, Align::Left);
    let chip_y = yy + 76.0;
    c.rrect(x, chip_y, right - x, 26.0, 7.0, mulc(accent, 0.10), 0.85);
    c.rrect_stroke(x, chip_y, right - x, 26.0, 7.0, 0.8, accent, 0.35);
    c.text(x + 12.0, chip_y + 17.5, 9.5, &pre.f_mono, "PLAN -> SHARD -> SERVE / LAYERS PARTITIONED BY RANK", 0.4, [0.82, 0.96, 0.88], 0.92, Align::Left);

    c.text(64.0, 900.0, 11.0, &pre.f_mono, "LAYER-SPLIT ACROSS MACS / MUTUAL HMAC-SHA256 HANDSHAKE / AES-256-GCM ENVELOPE", 0.6, [0.72, 0.96, 0.82], 0.88, Align::Left);
    c.text(64.0, 926.0, 10.0, &pre.f_medium, "OFF BY DEFAULT / DEAD-PEER FAIL-FAST / WATCHDOG 120 S / RESTART RECOVERY", 1.4, DIM, 0.9, Align::Left);
}

// ------------------------------------------------------------ outro

pub fn draw_outro(c: &mut Canvas, pre: &Pre, tl: f32) {
    let p = ease_out_cubic((tl / 0.85).max(0.0));
    let cx = 960.0;
    c.glow(cx, 300.0, 480.0, [1.0, 0.40, 0.32], 0.10 * p);
    c.text(cx, 312.0, 43.0, &pre.f_display, "SOVEREIGN BY CONSTRUCTION", 3.0, WHITE, 0.97 * p, Align::Center);
    c.text(cx, 350.0, 11.5, &pre.f_medium, "BAD APPLE / TRI-BRAIN 26B ON A 16 GB MAC / ZERO CLOUD AFTER FIRST DOWNLOAD", 2.0, MUTED, 0.90 * smoothstep(0.2, 0.9, tl), Align::Center);
    let cards: [(&str, &str, Col); 6] = [
        ("TRI-BRAIN", "26B / 16 GB", A1),
        ("REFLEX DECODE", "24.2 TOK/S", A1),
        ("HARD ESCALATION", "92X FASTER", A4),
        ("PEAK FOOTPRINT", "8.19 GIB", A3),
        ("COUNCIL OF MINDS", "14 SEATS", A2),
        ("AUDIT LEDGER", "HASH-CHAINED", A4),
    ];
    let cw = 566.0f32;
    let ch = 126.0f32;
    let gx = 28.0f32;
    let gy = 24.0f32;
    let total_w = cw * 2.0 + gx;
    let x0 = (LW - total_w) * 0.5;
    let y0 = 404.0f32;
    for (i, &(label, value, accent)) in cards.iter().enumerate() {
        let col_i = i % 2;
        let row_i = i / 2;
        let rp = ease_out_cubic(((tl - 0.15 - i as f32 * 0.11) / 0.45).max(0.0));
        if rp <= 0.001 {
            continue;
        }
        let slide = (1.0 - rp) * 16.0;
        let x = x0 + col_i as f32 * (cw + gx);
        let y = y0 + row_i as f32 * (ch + gy) + slide;
        c.rrect(x, y, cw, ch, 14.0, [0.016, 0.030, 0.052], 0.78 * rp);
        c.rrect_topglow(x, y, cw, ch, 14.0, accent, 0.14 * rp);
        c.rrect_stroke(x, y, cw, ch, 14.0, 1.0, accent, 0.50 * rp);
        c.add_rect(x + 26.0, y + 26.0, 3.0, 16.0, accent, 0.95 * rp);
        c.text(x + 40.0, y + 39.0, 10.5, &pre.f_mono, label, 1.6, MUTED, 0.92 * rp, Align::Left);
        c.text(x + 28.0, y + 98.0, 34.0, &pre.f_display, value, 1.0, lerp3(accent, WHITE, 0.25), 0.97 * rp, Align::Left);
    }
    let pa = smoothstep(1.1, 1.7, tl);
    if pa > 0.01 {
        c.glow(cx, 856.0, 320.0, A1, 0.10 * pa);
        c.text(cx, 860.0, 14.0, &pre.f_mono, "github.com/savageAZfck/Bad_Apple", 1.2, A1, 0.94 * pa, Align::Center);
        c.text(cx, 894.0, 10.5, &pre.f_mono, "DON'T TRUST THIS README. VERIFY IT.", 2.4, [1.0, 0.72, 0.56], 0.86 * pa, Align::Center);
    }
    // Remaining hold, then the global envelope fades the outro out.
    let hold = smoothstep(3.5, 5.0, tl);
    let _ = hold;
}

// ------------------------------------------------------------ chrome

pub fn draw_chrome(c: &mut Canvas, pre: &Pre, t: f32, accent: Col) {
    c.glow(70.0, 40.0, 12.0, accent, 0.55);
    c.rrect(64.0, 34.0, 10.0, 10.0, 2.5, accent, 0.95);
    c.text(86.0, 47.0, 17.0, &pre.f_display, "BAD APPLE", 1.6, WHITE, 0.95, Align::Left);
    let xw = 86.0 + pre.f_display.width(17.0, "BAD APPLE", 1.6) + 18.0;
    c.add_rect(xw, 31.0, 1.0, 18.0, [0.30, 0.42, 0.54], 0.65);
    c.text(xw + 18.0, 46.0, 10.5, &pre.f_medium, "SOVEREIGN PERSONAL AGI / APPLE SILICON / AIR-GAPPED", 1.3, MUTED, 0.90, Align::Left);
    let secs = t.max(0.0) as u32;
    let cs = ((t.max(0.0) - secs as f32) * 100.0) as u32;
    let tc = format!("00:{:02}.{:02}", secs, cs.min(99));
    c.text(1856.0, 46.0, 11.0, &pre.f_mono, &tc, 1.0, [0.72, 0.86, 0.96], 0.90, Align::Right);
    let tw = pre.f_mono.width(11.0, &tc, 1.0);
    c.text(1856.0 - tw - 22.0, 46.0, 10.0, &pre.f_mono, "4K / 60 FPS", 1.0, DIM, 0.9, Align::Right);
    c.add_rect(64.0, 66.0, 1792.0, 0.8, [0.24, 0.36, 0.48], 0.55);

    let bounds = [(T1, T2), (T2, T3), (T3, T_OUT)];
    let labels = ["01  TRI-BRAIN / ANE", "02  FIREWALL / LEDGER", "03  MESH-BRAIN"];
    let seg_w = 588.0f32;
    let gap = 14.0f32;
    let y = 1024.0f32;
    for i in 0..3 {
        let sx = 64.0 + i as f32 * (seg_w + gap);
        let (t0, t1) = bounds[i];
        let active = t >= t0 && t < t1;
        let done = t >= t1;
        let col = if active { accent } else if done { lerp3(accent, MUTED, 0.55) } else { [0.20, 0.30, 0.40] };
        c.rrect(sx, y, seg_w, 3.0, 1.5, col, if active { 0.95 } else { 0.55 });
        if active {
            let f = clamp01((t - t0) / (t1 - t0));
            let w = (seg_w * f).max(3.0);
            c.glow(sx + w, y + 1.5, 14.0, accent, 0.65);
            c.rrect(sx, y, w, 3.0, 1.5, accent, 1.0);
            c.rrect(sx + w - 2.0, y - 4.5, 4.0, 3.0, 1.0, [1.0, 1.0, 1.0], 0.90);
        }
        let lc = if active { accent } else if done { [0.56, 0.68, 0.80] } else { [0.34, 0.44, 0.55] };
        c.text(sx + 1.0, 1052.0, 9.5, &pre.f_medium, labels[i], 1.4, lc, if active { 0.96 } else { 0.85 }, Align::Left);
    }
    c.text(1856.0, 1052.0, 9.0, &pre.f_mono, "PROOF FILM / 40 SEC", 1.2, DIM, 0.85, Align::Right);
}

// ------------------------------------------------------------ frame dispatch

pub fn render_frame(c: &mut Canvas, pre: &Pre, t: f32) {
    draw_stars(c, pre, t);
    if t < T1 {
        draw_intro(c, pre, t);
        return;
    }
    if t < T_OUT {
        let (scene, tl) = if t < T2 {
            (1usize, t - T1)
        } else if t < T3 {
            (2usize, t - T2)
        } else {
            (3usize, t - T3)
        };
        let accent = match scene {
            1 => A1,
            2 => A2,
            _ => A3,
        };
        match scene {
            1 => draw_scene1(c, pre, tl),
            2 => draw_scene2(c, pre, tl),
            _ => draw_scene3(c, pre, tl),
        }
        draw_chrome(c, pre, t, accent);
    } else {
        draw_outro(c, pre, t - T_OUT);
    }
}
