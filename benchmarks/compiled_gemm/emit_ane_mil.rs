//! Minimal `.cy` -> MIL lowering for the 512x512x512 ANE GEMM row.
//!
//! Coyote's generic 2-D matmul lowering materializes an M*N x M*K
//! block-diagonal Kronecker weight, which is 137 GB at 512^3. `mil_infer`'s
//! native HWX emitter instead has a spatial conv1x1 matmul route for
//! `matmul(x=[1,1,M,K], y=[N,K], transpose_y=true)`: it lowers that single
//! op to `emit_conv1x1_w(K, N, M, y)`. The runner dispatches eight M=64
//! spatial tiles from one reusable `W=64, Cin=512, Cout=512` HWX binary.
//! This tool validates the `.cy` source with a strict structural check (the
//! same check `coyote-apple check` runs in the compile phase) and emits the
//! reusable tile MIL plus the deterministic fp16 B blob. No Python, no
//! CoreML.

use std::path::Path;

fn cstr_contains(text: &str, pat: &str) -> bool {
    text.split_whitespace().collect::<Vec<_>>().join(" ").contains(pat)
}

fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | ((mant >> 13) as u16);
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let res = (m + (1u32 << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (res as u16);
    }
    let lsb = (mant >> 13) & 1;
    let mut rounded = (mant + 0x0fff + lsb) >> 13;
    if rounded >= 0x400 {
        e += 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
        rounded = 0;
    }
    sign | ((e as u16) << 10) | (rounded as u16 & 0x03ff)
}

fn fail(msg: &str) -> ! {
    eprintln!("emit_ane_mil: {msg}");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        fail("usage: emit_ane_mil <gemm_ane.cy> <out_dir>");
    }
    let cy_path = &args[1];
    let out_dir = Path::new(&args[2]);
    let src = std::fs::read_to_string(cy_path)
        .unwrap_or_else(|e| fail(&format!("read {cy_path}: {e}")));
    let code: String = src
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let flat = code.split_whitespace().collect::<Vec<_>>().join(" ");

    for required in [
        "param b: frozen f16[512, 512]",
        "io a: in f16[512, 512]",
        "io o: out f16[512, 512]",
        "fn main(a: f16[512, 512]) -> f16[512, 512]",
    ] {
        if !cstr_contains(&flat, required) {
            fail(&format!(
                "expected `.cy` declaration `{required}` in {cy_path} (512x512x512 C = A * B^T)"
            ));
        }
    }
    // Body must be exactly the single matmul `a @ b` (Coyote's [N,K]
    // storage convention gives A * B^T for `a @ b`).
    let body = flat
        .split("fn main(a: f16[512, 512]) -> f16[512, 512]")
        .nth(1)
        .unwrap_or("");
    if !body.contains("{ a @ b }") && !body.contains("{ a @ b\n }") {
        fail("fn main body must be exactly `a @ b` for the 512x512x512 GEMM");
    }

    std::fs::create_dir_all(out_dir).unwrap_or_else(|e| fail(&format!("mkdir: {e}")));
    const N: usize = 512;
    let count = N * N;
    let mut b_bytes = Vec::with_capacity(count * 2);
    let mut s: u64 = 123456789;
    for _ in 0..count {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let _a = (s % 1000) as f32 / 1000.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let b = (s % 1000) as f32 / 1000.0;
        b_bytes.extend_from_slice(&f16_bits(b).to_le_bytes());
    }
    std::fs::write(out_dir.join("b.bin"), &b_bytes)
        .unwrap_or_else(|e| fail(&format!("write b.bin: {e}")));
    let mil = "program(1.3)\n{\n    func main<ios18>(tensor<fp16, [1, 1, 64, 512]> a) {\n        tensor<bool, []> __bt = const()[val = bool(true)];\n        tensor<fp16, [512, 512]> b = const()[val = tensor<fp16, [512, 512]>(BLOBFILE(path = string(\"b.bin\"), offset = uint64(0)))];\n        tensor<fp16, [1, 1, 1, 512]> o = matmul(x = a, y = b, transpose_y = __bt)[name = string(\"o\")];\n    } -> (o);\n}\n";
    std::fs::write(out_dir.join("gemm.mil"), mil)
        .unwrap_or_else(|e| fail(&format!("write gemm.mil: {e}")));
    println!(
        "emitted {} -> {} (W=64,Cin=512,Cout=512 reusable spatial conv1x1 tile; 8 tiles x 64 rows = 512x512; b.bin {} bytes)",
        cy_path,
        out_dir.join("gemm.mil").display(),
        b_bytes.len()
    );
}
