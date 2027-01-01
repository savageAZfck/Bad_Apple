use std::time::Instant;

fn main() {
    const N: usize = 512;
    const REPS: usize = 3;
    let count = N * N;
    let mut a = vec![0f32; count];
    let mut b = vec![0f32; count];
    let mut c = vec![0f32; count];

    let mut s: u64 = 123456789;
    for i in 0..count {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        a[i] = (s % 1000) as f32 / 1000.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        b[i] = (s % 1000) as f32 / 1000.0;
    }

    let mut times = Vec::with_capacity(REPS);
    for r in 0..=REPS {
        let t0 = Instant::now();
        for i in 0..N {
            for j in 0..N {
                let mut acc = 0f32;
                for k in 0..N {
                    acc += a[i * N + k] * b[j * N + k];
                }
                c[i * N + j] = acc;
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r > 0 {
            times.push(dt);
        }
    }
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let checksum: f64 = c.iter().map(|&x| x as f64).sum();
    println!(
        "median_ms={:.3} min_ms={:.3} checksum={:.3}",
        times[REPS / 2],
        times[0],
        checksum
    );
}
