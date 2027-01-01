// ORBIT-REV HQ demo: graphics core (pure Rust, std only).
// Logical design space is 1920x1080; frames render natively at 3840x2160.
// All primitives are analytically antialiased in device pixels.
#![allow(dead_code)]

pub const LW: f32 = 1920.0;
pub const LH: f32 = 1080.0;
pub const W: usize = 3840;
pub const H: usize = 2160;
pub const S: f32 = 2.0;
pub const FPS: usize = 60;
pub const SECONDS: f32 = 40.0;
pub const TOTAL: usize = 2400;

pub const T_S1: f32 = 3.0;
pub const T_S2: f32 = 12.0;
pub const T_S3: f32 = 21.0;
pub const T_S4: f32 = 30.0;
pub const T_OUTRO: f32 = 30.0;
pub const SCENE_LEN: f32 = 9.0;

// Panel geometry (logical).
pub const PX: f32 = 64.0;
pub const PY: f32 = 140.0;
pub const PW: f32 = 1112.0;
pub const PH: f32 = 690.0;
pub const RX: f32 = 1208.0;
pub const RW: f32 = 648.0;

pub type Col = [f32; 3];

pub const A1: Col = [0.30, 0.82, 1.00];
pub const A2: Col = [0.84, 0.46, 0.98];
pub const A3: Col = [0.35, 0.95, 0.62];
pub const A4: Col = [1.00, 0.76, 0.32];
pub const ARED: Col = [1.00, 0.34, 0.30];
pub const WHITE: Col = [0.93, 0.96, 1.00];
pub const MUTED: Col = [0.52, 0.64, 0.78];
pub const DIM: Col = [0.30, 0.40, 0.52];

#[inline]
pub fn clamp01(x: f32) -> f32 {
    x.max(0.0).min(1.0)
}

#[inline]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp01((x - a) / (b - a));
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn lerp3(a: Col, b: Col, t: f32) -> Col {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
pub fn mulc(a: Col, k: f32) -> Col {
    [a[0] * k, a[1] * k, a[2] * k]
}

#[inline]
pub fn ease_out_cubic(t: f32) -> f32 {
    let u = 1.0 - clamp01(t);
    1.0 - u * u * u
}

#[inline]
pub fn ease_in_out(t: f32) -> f32 {
    let u = clamp01(t);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
pub fn pulse(t: f32, hz: f32) -> f32 {
    0.5 + 0.5 * (t * hz * std::f32::consts::TAU).sin()
}

// ------------------------------------------------------------------ fonts

pub struct FontLevel {
    pub em: f32,
    pub cell: usize,
    pub bmp: Vec<u8>,
}

pub struct Font {
    pub levels: Vec<FontLevel>,
    pub adv: Vec<f32>, // em units
    pub pad_x_em: f32,
    pub baseline_top_em: f32,
    pub ascent_em: f32,
    pub descent_em: f32,
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rd_f32(b: &[u8], o: usize) -> f32 {
    f32::from_bits(rd_u32(b, o))
}

impl Font {
    pub fn load(path: &str) -> Font {
        let data = std::fs::read(path).unwrap_or_else(|e| panic!("read font {}: {}", path, e));
        assert!(&data[0..4] == b"ORF1", "bad font atlas magic: {}", path);
        let cell = rd_u32(&data, 4) as usize;
        let em = rd_u32(&data, 8) as f32;
        let _first = rd_u32(&data, 12);
        let count = rd_u32(&data, 16) as usize;
        let pad_x = rd_f32(&data, 20);
        let baseline_top = rd_f32(&data, 24);
        let ascent = rd_f32(&data, 28);
        let descent = rd_f32(&data, 32);
        let adv_off = 36;
        let mut adv = Vec::with_capacity(count);
        for i in 0..count {
            adv.push(rd_f32(&data, adv_off + i * 4) / em);
        }
        let bmp_off = adv_off + count * 4;
        let mut levels = Vec::new();
        let mut cur_cell = cell;
        let mut cur_em = em;
        let mut cur: Vec<u8> = data[bmp_off..bmp_off + count * cell * cell].to_vec();
        levels.push(FontLevel { em: cur_em, cell: cur_cell, bmp: cur.clone() });
        // Build 2x box-filtered mip levels for clean small-size text.
        while cur_cell > 48 {
            let ncell = cur_cell / 2;
            let mut next = vec![0u8; count * ncell * ncell];
            for g in 0..count {
                let so = g * cur_cell * cur_cell;
                let doff = g * ncell * ncell;
                for y in 0..ncell {
                    for x in 0..ncell {
                        let a = cur[so + (y * 2) * cur_cell + x * 2] as u32;
                        let b = cur[so + (y * 2) * cur_cell + x * 2 + 1] as u32;
                        let c = cur[so + (y * 2 + 1) * cur_cell + x * 2] as u32;
                        let d = cur[so + (y * 2 + 1) * cur_cell + x * 2 + 1] as u32;
                        next[doff + y * ncell + x] = ((a + b + c + d + 2) / 4) as u8;
                    }
                }
            }
            cur_cell = ncell;
            cur_em *= 0.5;
            cur = next;
            levels.push(FontLevel { em: cur_em, cell: cur_cell, bmp: cur.clone() });
        }
        Font {
            levels,
            adv,
            pad_x_em: pad_x / em,
            baseline_top_em: baseline_top / em,
            ascent_em: ascent / em,
            descent_em: descent / em,
        }
    }

    pub fn adv_em(&self, ch: char) -> f32 {
        let c = ch as u32;
        if ch == ' ' {
            return 0.30;
        }
        if c < 32 || c > 126 {
            return self.adv[('?' as u32 - 32) as usize];
        }
        self.adv[(c - 32) as usize]
    }

    pub fn width(&self, size: f32, s: &str, spacing: f32) -> f32 {
        let mut w = 0.0;
        let mut n = 0usize;
        for ch in s.chars() {
            w += self.adv_em(ch) * size;
            n += 1;
        }
        if n > 1 {
            w += spacing * (n as f32 - 1.0);
        }
        w
    }
}

#[inline]
fn bilinear(level: &FontLevel, g: usize, sx: f32, sy: f32) -> f32 {
    let cell = level.cell;
    let data = &level.bmp;
    let off = g * cell * cell;
    let maxc = (cell - 1) as f32;
    let x = (sx - 0.5).max(0.0).min(maxc);
    let y = (sy - 0.5).max(0.0).min(maxc);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(cell - 1);
    let y1 = (y0 + 1).min(cell - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = data[off + y0 * cell + x0] as f32;
    let p10 = data[off + y0 * cell + x1] as f32;
    let p01 = data[off + y1 * cell + x0] as f32;
    let p11 = data[off + y1 * cell + x1] as f32;
    let a = p00 + (p10 - p00) * fx;
    let b = p01 + (p11 - p01) * fx;
    (a + (b - a) * fy) / 255.0
}

#[derive(Clone, Copy)]
pub enum Align {
    Left,
    Center,
    Right,
}

// ------------------------------------------------------------------ canvas

pub struct Canvas {
    pub px: Vec<f32>,
    pub clip: [i32; 4], // device pixels
}

impl Canvas {
    pub fn new(backdrop: &[f32]) -> Canvas {
        Canvas {
            px: backdrop.to_vec(),
            clip: [0, 0, W as i32, H as i32],
        }
    }

    pub fn set_clip(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.clip = [
            (x * S).round().max(0.0) as i32,
            (y * S).round().max(0.0) as i32,
            ((x + w) * S).round().min(W as f32) as i32,
            ((y + h) * S).round().min(H as f32) as i32,
        ];
    }

    pub fn reset_clip(&mut self) {
        self.clip = [0, 0, W as i32, H as i32];
    }

    #[inline]
    pub fn add_px(&mut self, x: i32, y: i32, col: Col, k: f32) {
        if x < self.clip[0] || y < self.clip[1] || x >= self.clip[2] || y >= self.clip[3] {
            return;
        }
        let o = (y as usize * W + x as usize) * 3;
        self.px[o] += col[0] * k;
        self.px[o + 1] += col[1] * k;
        self.px[o + 2] += col[2] * k;
    }

    #[inline]
    pub fn blend_px(&mut self, x: i32, y: i32, col: Col, a: f32) {
        if x < self.clip[0] || y < self.clip[1] || x >= self.clip[2] || y >= self.clip[3] {
            return;
        }
        let o = (y as usize * W + x as usize) * 3;
        let ia = 1.0 - a;
        self.px[o] = self.px[o] * ia + col[0] * a;
        self.px[o + 1] = self.px[o + 1] * ia + col[1] * a;
        self.px[o + 2] = self.px[o + 2] * ia + col[2] * a;
    }

    pub fn fill_rect(&mut self, x: f32, y: f32, w: f32, h: f32, col: Col, alpha: f32) {
        if alpha <= 0.0 || w <= 0.0 || h <= 0.0 {
            return;
        }
        let fx0 = x * S;
        let fy0 = y * S;
        let fx1 = (x + w) * S;
        let fy1 = (y + h) * S;
        let x0 = fx0.floor() as i32;
        let y0 = fy0.floor() as i32;
        let x1 = fx1.ceil() as i32;
        let y1 = fy1.ceil() as i32;
        let c = [
            col[0] * alpha,
            col[1] * alpha,
            col[2] * alpha,
        ];
        for yy in y0..y1 {
            if yy < self.clip[1] || yy >= self.clip[3] {
                continue;
            }
            let covy = ((yy as f32 + 1.0).min(fy1) - (yy as f32).max(fy0)).max(0.0).min(1.0);
            if covy <= 0.0 {
                continue;
            }
            for xx in x0..x1 {
                if xx < self.clip[0] || xx >= self.clip[2] {
                    continue;
                }
                let covx = ((xx as f32 + 1.0).min(fx1) - (xx as f32).max(fx0)).max(0.0).min(1.0);
                let a = covx * covy;
                if a <= 0.0 {
                    continue;
                }
                let ia = 1.0 - a;
                let o = (yy as usize * W + xx as usize) * 3;
                self.px[o] = self.px[o] * ia + c[0] * a;
                self.px[o + 1] = self.px[o + 1] * ia + c[1] * a;
                self.px[o + 2] = self.px[o + 2] * ia + c[2] * a;
            }
        }
    }

    pub fn add_rect(&mut self, x: f32, y: f32, w: f32, h: f32, col: Col, k: f32) {
        if k <= 0.0 || w <= 0.0 || h <= 0.0 {
            return;
        }
        let fx0 = x * S;
        let fy0 = y * S;
        let fx1 = (x + w) * S;
        let fy1 = (y + h) * S;
        let x0 = fx0.floor() as i32;
        let y0 = fy0.floor() as i32;
        let x1 = fx1.ceil() as i32;
        let y1 = fy1.ceil() as i32;
        for yy in y0..y1 {
            if yy < self.clip[1] || yy >= self.clip[3] {
                continue;
            }
            let covy = ((yy as f32 + 1.0).min(fy1) - (yy as f32).max(fy0)).max(0.0).min(1.0);
            if covy <= 0.0 {
                continue;
            }
            for xx in x0..x1 {
                if xx < self.clip[0] || xx >= self.clip[2] {
                    continue;
                }
                let covx = ((xx as f32 + 1.0).min(fx1) - (xx as f32).max(fx0)).max(0.0).min(1.0);
                let a = covx * covy * k;
                if a <= 0.0 {
                    continue;
                }
                let o = (yy as usize * W + xx as usize) * 3;
                self.px[o] += col[0] * a;
                self.px[o + 1] += col[1] * a;
                self.px[o + 2] += col[2] * a;
            }
        }
    }

    fn rrect_loop(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        col: Col,
        mode: u8, // 0 alpha fill, 1 additive stroke, 2 hatch highlight
        param: f32,
        th: f32,
    ) {
        let fx = x * S;
        let fy = y * S;
        let fw = w * S;
        let fh = h * S;
        let fr = (r * S).min(fw * 0.5).min(fh * 0.5);
        let cx = fx + fw * 0.5;
        let cy = fy + fh * 0.5;
        let hx = fw * 0.5;
        let hy = fh * 0.5;
        let pad = if mode == 1 { th * S * 0.5 + 2.0 } else { 2.0 };
        let x0 = ((fx - pad).floor() as i32).max(self.clip[0]);
        let y0 = ((fy - pad).floor() as i32).max(self.clip[1]);
        let x1 = ((fx + fw + pad).ceil() as i32).min(self.clip[2]);
        let y1 = ((fy + fh + pad).ceil() as i32).min(self.clip[3]);
        let r_in = fr;
        let qx_off = (hx - r_in).max(0.0);
        let qy_off = (hy - r_in).max(0.0);
        for yy in y0..y1 {
            let py = yy as f32 + 0.5 - cy;
            let qy = py.abs() - qy_off;
            for xx in x0..x1 {
                let px = xx as f32 + 0.5 - cx;
                let qx = px.abs() - qx_off;
                let ax = qx.max(0.0);
                let ay = qy.max(0.0);
                let d = (ax * ax + ay * ay).sqrt() + qx.max(qy).min(0.0) - r_in;
                let o = (yy as usize * W + xx as usize) * 3;
                if mode == 0 {
                    let cov = clamp01(0.5 - d);
                    let a = cov * param;
                    if a > 0.0 {
                        let ia = 1.0 - a;
                        self.px[o] = self.px[o] * ia + col[0] * a;
                        self.px[o + 1] = self.px[o + 1] * ia + col[1] * a;
                        self.px[o + 2] = self.px[o + 2] * ia + col[2] * a;
                    }
                } else if mode == 1 {
                    let dd = d.abs() - th * S * 0.5;
                    let cov = clamp01(0.5 - dd);
                    let glow = clamp01(1.0 - dd / 9.0);
                    let a = param * (cov + 0.16 * glow * glow);
                    if a > 0.0 {
                        self.px[o] += col[0] * a;
                        self.px[o + 1] += col[1] * a;
                        self.px[o + 2] += col[2] * a;
                    }
                } else {
                    // Inner top highlight: stronger near the top edge.
                    let cov = clamp01(0.5 - d);
                    let grad = clamp01(1.0 - (py + hy) / (fh * 0.35));
                    let a = cov * param * grad * grad;
                    if a > 0.0 {
                        self.px[o] += col[0] * a;
                        self.px[o + 1] += col[1] * a;
                        self.px[o + 2] += col[2] * a;
                    }
                }
            }
        }
    }

    pub fn rrect(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, col: Col, alpha: f32) {
        if alpha <= 0.0 {
            return;
        }
        self.rrect_loop(x, y, w, h, r, col, 0, alpha, 0.0);
    }

    pub fn rrect_stroke(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, th: f32, col: Col, k: f32) {
        if k <= 0.0 {
            return;
        }
        self.rrect_loop(x, y, w, h, r, col, 1, k, th);
    }

    pub fn rrect_topglow(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, col: Col, k: f32) {
        if k <= 0.0 {
            return;
        }
        self.rrect_loop(x, y, w, h, r, col, 2, k, 0.0);
    }

    pub fn glow(&mut self, gx: f32, gy: f32, rad: f32, col: Col, k: f32) {
        if k <= 0.0 || rad <= 0.0 {
            return;
        }
        let cx = gx * S;
        let cy = gy * S;
        let rr = rad * S;
        let x0 = ((cx - rr).floor() as i32).max(self.clip[0]);
        let y0 = ((cy - rr).floor() as i32).max(self.clip[1]);
        let x1 = ((cx + rr).ceil() as i32).min(self.clip[2]);
        let y1 = ((cy + rr).ceil() as i32).min(self.clip[3]);
        let inv = 1.0 / (rr * rr);
        for yy in y0..y1 {
            let dy = yy as f32 + 0.5 - cy;
            for xx in x0..x1 {
                let dx = xx as f32 + 0.5 - cx;
                let t = 1.0 - (dx * dx + dy * dy) * inv;
                if t > 0.0 {
                    let a = k * t * t;
                    let o = (yy as usize * W + xx as usize) * 3;
                    self.px[o] += col[0] * a;
                    self.px[o + 1] += col[1] * a;
                    self.px[o + 2] += col[2] * a;
                }
            }
        }
    }

    pub fn dot(&mut self, x: f32, y: f32, rad: f32, col: Col, k: f32) {
        if k <= 0.0 {
            return;
        }
        self.glow(x, y, rad * 3.4, col, k * 0.30);
        let cx = x * S;
        let cy = y * S;
        let rr = rad * S;
        let x0 = ((cx - rr - 2.0).floor() as i32).max(self.clip[0]);
        let y0 = ((cy - rr - 2.0).floor() as i32).max(self.clip[1]);
        let x1 = ((cx + rr + 2.0).ceil() as i32).min(self.clip[2]);
        let y1 = ((cy + rr + 2.0).ceil() as i32).min(self.clip[3]);
        let core = lerp3(col, [1.0, 1.0, 1.0], 0.45);
        for yy in y0..y1 {
            let dy = yy as f32 + 0.5 - cy;
            for xx in x0..x1 {
                let dx = xx as f32 + 0.5 - cx;
                let d = (dx * dx + dy * dy).sqrt();
                let cov = clamp01(rr + 0.7 - d);
                if cov > 0.0 {
                    let a = cov * k;
                    let o = (yy as usize * W + xx as usize) * 3;
                    self.px[o] += core[0] * a;
                    self.px[o + 1] += core[1] * a;
                    self.px[o + 2] += core[2] * a;
                }
            }
        }
    }

    pub fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, col: Col, k: f32, width: f32) {
        if k <= 0.0 {
            return;
        }
        let ax = x0 * S;
        let ay = y0 * S;
        let bx = x1 * S;
        let by = y1 * S;
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        if len2 < 0.0001 {
            return;
        }
        let rad = (width * S * 0.5).max(0.55);
        let halo = rad + 5.0;
        let minx = ((ax.min(bx) - halo).floor() as i32).max(self.clip[0]);
        let maxx = ((ax.max(bx) + halo).ceil() as i32).min(self.clip[2]);
        let miny = ((ay.min(by) - halo).floor() as i32).max(self.clip[1]);
        let maxy = ((ay.max(by) + halo).ceil() as i32).min(self.clip[3]);
        let inv = 1.0 / len2;
        let inv_h = 1.0 / halo;
        for yy in miny..maxy {
            let py = yy as f32 + 0.5;
            for xx in minx..maxx {
                let px = xx as f32 + 0.5;
                let t = (((px - ax) * dx + (py - ay) * dy) * inv).max(0.0).min(1.0);
                let qx = px - (ax + dx * t);
                let qy = py - (ay + dy * t);
                let d = (qx * qx + qy * qy).sqrt();
                let core = clamp01(rad + 0.75 - d);
                let gl = (1.0 - d * inv_h).max(0.0);
                let a = (core + 0.18 * gl * gl) * k;
                if a > 0.0 {
                    let o = (yy as usize * W + xx as usize) * 3;
                    self.px[o] += col[0] * a;
                    self.px[o + 1] += col[1] * a;
                    self.px[o + 2] += col[2] * a;
                }
            }
        }
    }

    pub fn line_a(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, col: Col, alpha: f32, width: f32) {
        if alpha <= 0.0 {
            return;
        }
        let ax = x0 * S;
        let ay = y0 * S;
        let bx = x1 * S;
        let by = y1 * S;
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        if len2 < 0.0001 {
            return;
        }
        let rad = (width * S * 0.5).max(0.55);
        let minx = ((ax.min(bx) - rad - 2.0).floor() as i32).max(self.clip[0]);
        let maxx = ((ax.max(bx) + rad + 2.0).ceil() as i32).min(self.clip[2]);
        let miny = ((ay.min(by) - rad - 2.0).floor() as i32).max(self.clip[1]);
        let maxy = ((ay.max(by) + rad + 2.0).ceil() as i32).min(self.clip[3]);
        let inv = 1.0 / len2;
        for yy in miny..maxy {
            let py = yy as f32 + 0.5;
            for xx in minx..maxx {
                let px = xx as f32 + 0.5;
                let t = (((px - ax) * dx + (py - ay) * dy) * inv).max(0.0).min(1.0);
                let qx = px - (ax + dx * t);
                let qy = py - (ay + dy * t);
                let d = (qx * qx + qy * qy).sqrt();
                let cov = clamp01(rad + 0.75 - d);
                if cov > 0.0 {
                    let a = cov * alpha;
                    let o = (yy as usize * W + xx as usize) * 3;
                    let ia = 1.0 - a;
                    self.px[o] = self.px[o] * ia + col[0] * a;
                    self.px[o + 1] = self.px[o + 1] * ia + col[1] * a;
                    self.px[o + 2] = self.px[o + 2] * ia + col[2] * a;
                }
            }
        }
    }

    pub fn ring(&mut self, x: f32, y: f32, rad: f32, width: f32, col: Col, k: f32) {
        if k <= 0.0 || rad <= 0.0 {
            return;
        }
        let cx = x * S;
        let cy = y * S;
        let rr = rad * S;
        let wd = (width * S * 0.5).max(0.5);
        let halo = wd + 8.0;
        let ext = rr + halo;
        let x0 = ((cx - ext).floor() as i32).max(self.clip[0]);
        let y0 = ((cy - ext).floor() as i32).max(self.clip[1]);
        let x1 = ((cx + ext).ceil() as i32).min(self.clip[2]);
        let y1 = ((cy + ext).ceil() as i32).min(self.clip[3]);
        let inv_h = 1.0 / halo;
        for yy in y0..y1 {
            let dy = yy as f32 + 0.5 - cy;
            for xx in x0..x1 {
                let dx = xx as f32 + 0.5 - cx;
                let d0 = (dx * dx + dy * dy).sqrt();
                let d = (d0 - rr).abs();
                let core = clamp01(wd + 0.75 - d);
                let gl = (1.0 - d * inv_h).max(0.0);
                let a = (core + 0.20 * gl * gl) * k;
                if a > 0.0 {
                    let o = (yy as usize * W + xx as usize) * 3;
                    self.px[o] += col[0] * a;
                    self.px[o + 1] += col[1] * a;
                    self.px[o + 2] += col[2] * a;
                }
            }
        }
    }

    pub fn brackets(&mut self, x: f32, y: f32, r: f32, col: Col, k: f32, l: f32, th: f32) {
        let corners = [(x - r, y - r, 1.0f32, 1.0f32), (x + r, y - r, -1.0, 1.0), (x - r, y + r, 1.0, -1.0), (x + r, y + r, -1.0, -1.0)];
        for &(bx, by, sx, sy) in &corners {
            let xs = if sx > 0.0 { bx } else { bx - l };
            let ys = if sy > 0.0 { by } else { by - l };
            self.add_rect(xs, by - th * 0.5, l, th, col, k);
            self.add_rect(bx - th * 0.5, ys, th, l, col, k);
        }
    }

    pub fn text(
        &mut self,
        x: f32,
        y: f32,
        size: f32,
        font: &Font,
        s: &str,
        spacing: f32,
        col: Col,
        alpha: f32,
        align: Align,
    ) {
        if alpha <= 0.0 || s.is_empty() {
            return;
        }
        let width = font.width(size, s, spacing);
        let start = match align {
            Align::Left => x,
            Align::Center => x - width * 0.5,
            Align::Right => x - width,
        };
        // Pick the mip level whose em is closest to the device pixel size.
        let target = size * S;
        let mut li = 0usize;
        let mut best = f32::MAX;
        for (i, lv) in font.levels.iter().enumerate() {
            let d = (lv.em * 1.20 - target).abs();
            if d < best {
                best = d;
                li = i;
            }
        }
        let level = &font.levels[li];
        let em = level.em;
        let cell = level.cell;
        let scale = target / em; // dest device px per atlas px
        let foot = 1.0 / scale;
        let cell_dev = cell as f32 * scale;
        let baseline_dev = y * S;
        let cell_top_dev = baseline_dev - font.baseline_top_em * size * S;
        let pad_dev = font.pad_x_em * size * S;
        let mut pen_dev = start * S - pad_dev;
        let maxc = (cell - 1) as f32;
        let data = &level.bmp;
        for ch in s.chars() {
            let adv = if ch == ' ' {
                0.30 * size * S + spacing * S
            } else {
                font.adv_em(ch) * size * S + spacing * S
            };
            if ch != ' ' {
                let code = ch as u32;
                let g = if code < 32 || code > 126 {
                    ('?' as u32 - 32) as usize
                } else {
                    (code - 32) as usize
                };
                let off = g * cell * cell;
                let gx0 = pen_dev;
                let gy0 = cell_top_dev;
                let dx0 = (gx0.floor() as i32).max(self.clip[0]);
                let dy0 = (gy0.floor() as i32).max(self.clip[1]);
                let dx1 = ((gx0 + cell_dev).ceil() as i32).min(self.clip[2]);
                let dy1 = ((gy0 + cell_dev).ceil() as i32).min(self.clip[3]);
                for yy in dy0..dy1 {
                    let sy = (yy as f32 + 0.5 - gy0) / scale;
                    if sy < 0.0 || sy > cell as f32 {
                        continue;
                    }
                    let row = yy as usize * W;
                    for xx in dx0..dx1 {
                        let sx = (xx as f32 + 0.5 - gx0) / scale;
                        if sx < 0.0 || sx > cell as f32 {
                            continue;
                        }
                        let a = if foot <= 1.30 {
                            let c = bilinear_at(data, off, cell, sx, sy, maxc);
                            c
                        } else {
                            let o = 0.25 * foot;
                            let c1 = bilinear_at(data, off, cell, sx - o, sy - o, maxc);
                            let c2 = bilinear_at(data, off, cell, sx + o, sy - o, maxc);
                            let c3 = bilinear_at(data, off, cell, sx - o, sy + o, maxc);
                            let c4 = bilinear_at(data, off, cell, sx + o, sy + o, maxc);
                            (c1 + c2 + c3 + c4) * 0.25
                        };
                        let cov = a * alpha;
                        if cov > 0.003 {
                            let ia = 1.0 - cov;
                            let o = (row + xx as usize) * 3;
                            self.px[o] = self.px[o] * ia + col[0] * cov;
                            self.px[o + 1] = self.px[o + 1] * ia + col[1] * cov;
                            self.px[o + 2] = self.px[o + 2] * ia + col[2] * cov;
                        }
                    }
                }
            }
            pen_dev += adv;
        }
    }

    pub fn text_w(&self, size: f32, font: &Font, s: &str, spacing: f32) -> f32 {
        font.width(size, s, spacing)
    }

    pub fn text_sh(
        &mut self,
        x: f32,
        y: f32,
        size: f32,
        font: &Font,
        s: &str,
        spacing: f32,
        col: Col,
        alpha: f32,
        align: Align,
    ) {
        self.text(x + 1.2, y + 1.6, size, font, s, spacing, [0.0, 0.0, 0.0], alpha * 0.65, align);
        self.text(x, y, size, font, s, spacing, col, alpha, align);
    }

    pub fn panel(&mut self, x: f32, y: f32, w: f32, h: f32, accent: Col) {
        // Glass body.
        self.rrect(x, y, w, h, 16.0, [0.016, 0.028, 0.050], 0.72);
        self.rrect(x + 1.0, y + 1.0, w - 2.0, h - 2.0, 15.0, [0.030, 0.055, 0.090], 0.35);
        // Accent top glow + edge.
        self.rrect_topglow(x, y, w, h, 16.0, accent, 0.16);
        self.rrect_stroke(x, y, w, h, 16.0, 1.0, accent, 0.55);
        // Corner accent ticks.
        let l = 26.0;
        let th = 1.6;
        let x1 = x + w;
        let y1 = y + h;
        self.add_rect(x - 2.0, y - 2.0, l, th, accent, 0.95);
        self.add_rect(x - 2.0, y - 2.0, th, l, accent, 0.95);
        self.add_rect(x1 + 2.0 - l, y - 2.0, l, th, accent, 0.95);
        self.add_rect(x1 + 2.0 - th, y - 2.0, th, l, accent, 0.95);
        self.add_rect(x - 2.0, y1 + 2.0 - th, l, th, accent, 0.95);
        self.add_rect(x - 2.0, y1 + 2.0 - l, th, l, accent, 0.95);
        self.add_rect(x1 + 2.0 - l, y1 + 2.0 - th, l, th, accent, 0.95);
        self.add_rect(x1 + 2.0 - th, y1 + 2.0 - l, th, l, accent, 0.95);
    }

    pub fn tag(&mut self, x: f32, y: f32, size: f32, font: &Font, s: &str, col: Col, alpha: f32) {
        let w = self.text_w(size, font, s, 0.0);
        self.rrect(x - 12.0, y - size * 0.95, w + 24.0, size * 1.5, 7.0, [0.01, 0.02, 0.035], 0.66 * alpha);
        self.text(x, y, size, font, s, 0.0, col, alpha, Align::Left);
    }
}

#[inline]
fn bilinear_at(data: &[u8], off: usize, cell: usize, sx: f32, sy: f32, maxc: f32) -> f32 {
    let x = (sx - 0.5).max(0.0).min(maxc);
    let y = (sy - 0.5).max(0.0).min(maxc);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(cell - 1);
    let y1 = (y0 + 1).min(cell - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = data[off + y0 * cell + x0] as f32;
    let p10 = data[off + y0 * cell + x1] as f32;
    let p01 = data[off + y1 * cell + x0] as f32;
    let p11 = data[off + y1 * cell + x1] as f32;
    let a = p00 + (p10 - p00) * fx;
    let b = p01 + (p11 - p01) * fx;
    (a + (b - a) * fy) * (1.0 / 255.0)
}

// ------------------------------------------------------------------ 3D math

pub fn rot_y(p: [f32; 3], a: f32) -> [f32; 3] {
    let (s, c) = a.sin_cos();
    [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c]
}

pub fn rot_x(p: [f32; 3], a: f32) -> [f32; 3] {
    let (s, c) = a.sin_cos();
    [p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c]
}

pub fn orbit_pos(r: f32, inc: f32, raan: f32, phase: f32) -> [f32; 3] {
    let p0 = [r * phase.cos(), 0.0, r * phase.sin()];
    let p1 = rot_x(p0, inc);
    rot_y(p1, raan)
}

pub fn project_view(
    p: [f32; 3],
    view_rot: f32,
    view_tilt: f32,
    cx: f32,
    cy: f32,
    scale: f32,
) -> (f32, f32, f32) {
    let q = rot_y(rot_x(p, view_tilt), view_rot);
    let persp = 4.2 / (4.2 - q[2] * 0.55);
    (cx + q[0] * scale * persp, cy - q[1] * scale * persp, q[2])
}

// ------------------------------------------------------------------ HQ Earth

impl Canvas {
    pub fn draw_earth(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        rot: f32,
        sun: [f32; 3],
        k: f32,
        tilt: f32,
    ) {
        let rdev = r * S;
        let cxdev = cx * S;
        let cydev = cy * S;
        let lim = rdev * 1.32;
        let x0 = ((cxdev - lim).floor() as i32).max(self.clip[0]);
        let x1 = ((cxdev + lim).ceil() as i32).min(self.clip[2]);
        let y0 = ((cydev - lim).floor() as i32).max(self.clip[1]);
        let y1 = ((cydev + lim).ceil() as i32).min(self.clip[3]);
        let sn = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt().max(0.001);
        let sx = sun[0] / sn;
        let sy = sun[1] / sn;
        let sz = sun[2] / sn;
        // Half vector for ocean specular (view = +z).
        let hx0 = sx;
        let hy0 = sy;
        let hz0 = sz + 1.0;
        let hn = (hx0 * hx0 + hy0 * hy0 + hz0 * hz0).sqrt().max(0.001);
        let hx = hx0 / hn;
        let hy = hy0 / hn;
        let hz = hz0 / hn;
        let (sr, cr) = rot.sin_cos();
        let (st, ct) = tilt.sin_cos();
        let dr = rot * 0.22;
        let (cdr, sdr) = dr.sin_cos();
        for yy in y0..y1 {
            let ny = -(yy as f32 + 0.5 - cydev) / rdev;
            for xx in x0..x1 {
                let nx = (xx as f32 + 0.5 - cxdev) / rdev;
                let rr2 = nx * nx + ny * ny;
                let o = (yy as usize * W + xx as usize) * 3;
                if rr2 > 1.0 {
                    if rr2 < 1.32 * 1.32 {
                        let d = rr2.sqrt();
                        let t = ((1.32 - d) / 0.32).max(0.0);
                        let side = clamp01(0.35 + 0.65 * (nx * sx + ny * sy));
                        let halo = t * t * t * (0.35 + 0.65 * side);
                        self.px[o] += 0.10 * halo * k;
                        self.px[o + 1] += 0.30 * halo * k;
                        self.px[o + 2] += 0.72 * halo * k;
                    }
                    continue;
                }
                let d = rr2.sqrt();
                let cov = clamp01((1.0 - d) * rdev + 0.5);
                let nz = (1.0 - rr2).max(0.0).sqrt();
                // Axial tilt then rotation around y.
                let ty = ny * ct - nz * st;
                let tz = ny * st + nz * ct;
                let wx = nx * cr + tz * sr;
                let wy = ty;
                let wz = -nx * sr + tz * cr;
                // Continents: layered trig noise.
                let n1 = (wx * 2.15 + 0.40).sin() * (wy * 1.85 + 1.10).sin() * 0.62
                    + (wz * 2.55 - 0.70).sin() * (wx * 1.45 + 2.00).sin() * 0.42;
                let det = (wx * 5.6).sin() * (wy * 5.1).sin() * 0.34
                    + (wz * 7.3 + wx * 2.1).sin() * (wy * 6.2).sin() * 0.24
                    + (wx * 12.7 - wz * 10.9).sin() * (wy * 11.9).sin() * 0.14;
                let landn = n1 + det;
                let land = smoothstep(0.12, 0.23, landn);
                let ice = smoothstep(0.76, 0.88, wy.abs() + det * 0.07);
                let desert = smoothstep(0.10, 0.55, (wy * 3.0 + wx * 2.2).sin() * 0.5 + 0.5)
                    * (1.0 - smoothstep(0.52, 0.80, wy.abs()));
                let ocean_deep = [0.008, 0.038, 0.118];
                let ocean_shallow = [0.022, 0.105, 0.190];
                let coast = smoothstep(0.05, 0.19, landn) * (1.0 - land);
                let ocean = lerp3(ocean_deep, ocean_shallow, coast * 0.85);
                let lgreen = [0.045, 0.165, 0.085];
                let ldesert = [0.300, 0.235, 0.115];
                let landcol = lerp3(lgreen, ldesert, desert);
                let mut base = lerp3(ocean, landcol, land);
                base = lerp3(base, [0.80, 0.85, 0.91], ice * 0.88);
                // Clouds drifting with rotation.
                let cxr = wx * cdr - wz * sdr;
                let czr = wx * sdr + wz * cdr;
                let cl1 = (cxr * 2.9 + 0.6).sin() * (wy * 2.4 + 0.2).sin() * 0.55
                    + (czr * 3.7 - 1.0).sin() * (wy * 3.1 + 1.4).sin() * 0.35
                    + (cxr * 6.7 + czr * 2.1).sin() * (wy * 6.1).sin() * 0.18;
                let cloud = smoothstep(0.26, 0.58, cl1) * 0.72 * (1.0 - ice * 0.4);
                base = lerp3(base, [0.82, 0.88, 0.95], cloud);
                // Lighting.
                let diff = nx * sx + ny * sy + nz * sz;
                let day = smoothstep(-0.14, 0.34, diff);
                let direct = diff.max(0.0);
                let term = smoothstep(-0.12, 0.25, diff) * (1.0 - smoothstep(0.15, 0.65, diff));
                let spec_d = (nx * hx + ny * hy + nz * hz).max(0.0);
                let spec = spec_d.powi(38) * (1.0 - land) * (1.0 - cloud) * (1.0 - ice) * 0.55 * smoothstep(0.0, 0.25, diff);
                let cities = land * (1.0 - ice) * (1.0 - day)
                    * smoothstep(0.35, 0.85, (wx * 18.0).sin() * (wy * 15.0 + 1.0).sin() * 0.5 + 0.5 + det * 0.5);
                let shade = 0.035 + 1.12 * direct.max(0.0).powf(0.85) * day;
                let rim = (1.0 - nz).powi(3) * (0.30 + 0.70 * day);
                let mut r_c = base[0] * shade + spec * 0.75 + rim * 0.10 + term * 0.03 + cities * 0.50 + cloud * direct * 0.10;
                let mut g_c = base[1] * shade + spec * 0.85 + rim * 0.26 + term * 0.16 + cities * 0.36 + cloud * direct * 0.11;
                let mut b_c = base[2] * shade + spec * 0.95 + rim * 0.52 + term * 0.34 + cities * 0.14 + cloud * direct * 0.12;
                // Limb darkening + slight haze.
                let limb = 0.72 + 0.28 * nz;
                r_c *= limb;
                g_c *= limb;
                b_c *= limb;
                let rr = r_c * k;
                let gg = g_c * k;
                let bb = b_c * k;
                let ia = 1.0 - cov;
                self.px[o] = self.px[o] * ia + rr * cov;
                self.px[o + 1] = self.px[o + 1] * ia + gg * cov;
                self.px[o + 2] = self.px[o + 2] * ia + bb * cov;
            }
        }
    }
}

// ------------------------------------------------------------------ orbit rings

pub fn draw_orbit_ring(
    c: &mut Canvas,
    r: f32,
    inc: f32,
    raan: f32,
    view_rot: f32,
    view_tilt: f32,
    cx: f32,
    cy: f32,
    scale: f32,
    col: Col,
    k: f32,
    segs: usize,
    front_pass: bool,
) {
    let mut prev: Option<(f32, f32, f32)> = None;
    for i in 0..=segs {
        let ph = i as f32 / segs as f32 * std::f32::consts::TAU;
        let p = orbit_pos(r, inc, raan, ph);
        let q = project_view(p, view_rot, view_tilt, cx, cy, scale);
        if let Some(pp) = prev {
            let mx = (pp.0 + q.0) * 0.5;
            let my = (pp.1 + q.1) * 0.5;
            let mz = (pp.2 + q.2) * 0.5;
            let dx = mx - cx;
            let dy = my - cy;
            let inside = dx * dx + dy * dy < scale * scale * 0.985;
            let hidden = inside && mz < 0.0;
            if front_pass {
                if inside && mz > 0.0 {
                    let depth = 0.65 + 0.35 * clamp01((mz + 1.0) * 0.5);
                    c.line(pp.0, pp.1, q.0, q.1, col, k * depth, 1.05);
                }
            } else if !hidden {
                let depth = 0.45 + 0.55 * clamp01((mz + 1.0) * 0.5);
                c.line(pp.0, pp.1, q.0, q.1, col, k * depth * 0.85, 1.05);
            }
        }
        prev = Some(q);
    }
}

// ------------------------------------------------------------------ precomputed scene

pub struct OrbitEl {
    pub r: f32,
    pub inc: f32,
    pub raan: f32,
    pub phase0: f32,
    pub speed: f32,
    pub kind: u8, // 0 sat, 1 debris
    pub bright: f32,
}

impl OrbitEl {
    pub fn pos(&self, t: f32) -> [f32; 3] {
        orbit_pos(self.r, self.inc, self.raan, self.phase0 + self.speed * t)
    }
}

pub struct Star {
    pub x: f32,
    pub y: f32,
    pub rad: f32,
    pub bright: f32,
    pub phase: f32,
    pub speed: f32,
    pub tint: usize,
}

pub struct Pre {
    pub backdrop: Vec<f32>,
    pub stars: Vec<Star>,
    pub objects: Vec<OrbitEl>,
    pub traj: Vec<[f32; 9]>,
    pub f_display: Font,
    pub f_medium: Font,
    pub f_mono: Font,
}

// The exact same integer kick-drift map as src/debris_rewind.cy, used to draw
// the scene-4 rewind trajectory.
fn cy_kick(st: &mut [i64; 24]) {
    for k in 0..3 {
        let d1 = st[k] - st[6 + k];
        st[3 + k] -= d1;
        st[9 + k] += d1;
        let d2 = st[k] - st[12 + k];
        st[3 + k] -= d2;
        st[15 + k] += d2;
    }
}
fn cy_drift(st: &mut [i64; 24]) {
    for k in 0..3 {
        st[k] += st[3 + k];
        st[6 + k] += st[9 + k];
        st[12 + k] += st[15 + k];
    }
}
fn cy_step(st: &mut [i64; 24]) {
    cy_kick(st);
    cy_drift(st);
}
fn cy_burn(st: &mut [i64; 24]) {
    for k in 0..3 {
        st[3 + k] += st[18 + k];
    }
    st[21] += st[23];
}

fn build_backdrop() -> Vec<f32> {
    let lw = 480usize;
    let lh = 270usize;
    let mut low = vec![0.0f32; lw * lh * 3];
    for y in 0..lh {
        let fy = y as f32 / (lh - 1) as f32;
        for x in 0..lw {
            let fx = x as f32 / (lw - 1) as f32;
            let dx = fx - 0.5;
            let dy = fy - 0.46;
            let rr = (dx * dx + dy * dy).sqrt();
            let glow = (1.0 - (rr / 0.82).min(1.0)).powi(2);
            let vig = 1.0 - 0.70 * smoothstep(0.30, 0.92, rr);
            // Soft nebula bands.
            let neb = ((fx * 5.2 + 0.7).sin() * (fy * 4.1 - 0.4).sin()
                + (fx * 2.7 - fy * 3.3 + 1.9).sin() * 0.6
                + (fx * 11.0 + fy * 9.0).sin() * 0.25)
                * 0.5
                + 0.5;
            let neb2 = ((fx * 3.1 - fy * 5.2 + 0.3).sin() * 0.5 + 0.5).powf(2.0);
            let base_r = 0.005 + 0.008 * fy + 0.006 * glow + neb * 0.010 + neb2 * 0.012;
            let base_g = 0.009 + 0.014 * fy + 0.010 * glow + neb * 0.012 + neb2 * 0.008;
            let base_b = 0.024 + 0.044 * fy + 0.026 * glow + neb * 0.030 + neb2 * 0.045;
            let o = (y * lw + x) * 3;
            low[o] = base_r * vig;
            low[o + 1] = base_g * vig;
            low[o + 2] = base_b * vig;
        }
    }
    let mut b = vec![0.0f32; W * H * 3];
    let sx = (lw - 1) as f32 / (W - 1) as f32;
    let sy = (lh - 1) as f32 / (H - 1) as f32;
    for y in 0..H {
        let ly = y as f32 * sy;
        let y0 = ly.floor() as usize;
        let y1 = (y0 + 1).min(lh - 1);
        let fy = ly - y0 as f32;
        for x in 0..W {
            let lx = x as f32 * sx;
            let x0 = lx.floor() as usize;
            let x1 = (x0 + 1).min(lw - 1);
            let fx = lx - x0 as f32;
            let o = (y * W + x) * 3;
            for ch in 0..3 {
                let p00 = low[(y0 * lw + x0) * 3 + ch];
                let p10 = low[(y0 * lw + x1) * 3 + ch];
                let p01 = low[(y1 * lw + x0) * 3 + ch];
                let p11 = low[(y1 * lw + x1) * 3 + ch];
                let a = p00 + (p10 - p00) * fx;
                let c = p01 + (p11 - p01) * fx;
                b[o + ch] = a + (c - a) * fy;
            }
        }
    }
    // Bake faint distant stars into the backdrop.
    let mut seed: u32 = 0x9E37_79B9;
    let mut rnd = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed & 0xFFFFFF) as f32 / 0xFFFFFF as f32
    };
    for _ in 0..5200 {
        let x = (rnd() * (W - 2) as f32) as usize + 1;
        let y = (rnd() * (H - 2) as f32) as usize + 1;
        let bri = 0.05 + rnd().powf(2.6) * 0.75;
        let tint = rnd();
        let cr = if tint < 0.35 { 0.72 } else { 0.90 };
        let cg = 0.86;
        let cb = if tint > 0.65 { 0.72 } else { 1.0 };
        let o = (y * W + x) * 3;
        b[o] += cr * bri;
        b[o + 1] += cg * bri;
        b[o + 2] += cb * bri;
        if bri > 0.42 {
            let o2 = ((y + 1) * W + x) * 3;
            b[o2] += cr * bri * 0.45;
            b[o2 + 1] += cg * bri * 0.45;
            b[o2 + 2] += cb * bri * 0.45;
        }
    }
    b
}

impl Pre {
    pub fn build() -> Pre {
        let backdrop = build_backdrop();
        let mut stars = Vec::new();
        let mut seed: u32 = 0x51A7_3C2B;
        let mut rnd = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed & 0xFFFFFF) as f32 / 0xFFFFFF as f32
        };
        for _ in 0..170 {
            stars.push(Star {
                x: rnd() * 1920.0,
                y: rnd() * 1080.0,
                rad: 0.7 + rnd() * 1.1,
                bright: 0.25 + rnd() * 0.55,
                phase: rnd() * 6.28,
                speed: 0.5 + rnd() * 1.6,
                tint: (rnd() * 3.0) as usize,
            });
        }
        let mut objects = Vec::new();
        // 48 constellation satellites on three LEO shells.
        for i in 0..48 {
            let shell = i % 3;
            let r = [1.36f32, 1.52, 1.68][shell];
            let inc = [0.52f32, 0.90, 0.58][shell] + (rnd() - 0.5) * 0.16;
            let raan = (i / 3) as f32 / 16.0 * std::f32::consts::TAU + rnd() * 0.3;
            objects.push(OrbitEl {
                r,
                inc,
                raan,
                phase0: rnd() * std::f32::consts::TAU,
                speed: 0.62 + rnd() * 0.20,
                kind: 0,
                bright: 0.8 + rnd() * 0.2,
            });
        }
        // 200 Kessler debris fragments on crossing orbits.
        for _ in 0..200 {
            let r = 1.40 + rnd() * 0.90;
            objects.push(OrbitEl {
                r,
                inc: (rnd() - 0.5) * 2.7,
                raan: rnd() * std::f32::consts::TAU,
                phase0: rnd() * std::f32::consts::TAU,
                speed: 0.48 + rnd() * 0.55,
                kind: 1,
                bright: 0.35 + rnd() * 0.55,
            });
        }
        // Scene-4 exact map trajectory (burn at tick 13).
        let mut st: [i64; 24] = [
            5, -7, 4, -1, -2, -1,
            7, -5, 3, 2, 3, -2,
            7, -5, 3, -2, -3, 2,
            5, 5, -2,
            0, 0, 1,
        ];
        let mut traj = Vec::with_capacity(25);
        let snap = |s: &[i64; 24]| -> [f32; 9] {
            let ox = 7.0f32;
            let oy = -5.0f32;
            let oz = 3.0f32;
            [
                s[0] as f32 - ox, s[1] as f32 - oy, s[2] as f32 - oz,
                s[6] as f32 - ox, s[7] as f32 - oy, s[8] as f32 - oz,
                s[12] as f32 - ox, s[13] as f32 - oy, s[14] as f32 - oz,
            ]
        };
        traj.push(snap(&st));
        for t in 0..24 {
            if t == 13 {
                cy_burn(&mut st);
            }
            cy_step(&mut st);
            traj.push(snap(&st));
        }
        let font_dir = std::env::var("ORBIT_FONTS").unwrap_or_else(|_| "demo/fonts".to_string());
        let f_display = Font::load(&format!("{}/display.bin", font_dir));
        let f_medium = Font::load(&format!("{}/medium.bin", font_dir));
        let f_mono = Font::load(&format!("{}/mono.bin", font_dir));
        Pre {
            backdrop,
            stars,
            objects,
            traj,
            f_display,
            f_medium,
            f_mono,
        }
    }
}
