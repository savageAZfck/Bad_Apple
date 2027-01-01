use std::fs::File;
use std::io::{BufRead, BufReader};

fn main() {
    let file = File::open("input.txt").expect("open input.txt");
    let reader = BufReader::new(file);
    let mut sums = [0i64; 1024];
    let mut lines = 0i64;
    for line in reader.lines() {
        let line = line.expect("read line");
        let mut it = line.split_ascii_whitespace();
        let k: usize = match it.next().and_then(|s| s.parse().ok()) {
            Some(k) => k,
            None => continue,
        };
        let v: i64 = match it.next().and_then(|s| s.parse().ok()) {
            Some(v) => v,
            None => continue,
        };
        if k < 1024 {
            sums[k] += v;
            lines += 1;
        }
    }

    let m: i64 = 1_000_000_007;
    let mut total: i64 = 0;
    let mut checksum: i64 = 0;
    for k in 0..1024usize {
        let s = sums[k];
        total += s;
        checksum = (checksum * 131 + ((k as i64) * 1_000_003 + s) % m) % m;
    }
    println!(
        "checksum={} total={} keys=1024 lines={}",
        checksum, total, lines
    );
}
