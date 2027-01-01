//! Pure-Rust Metal compute runner for the 512x512x512 C = A * B^T GEMM.
//!
//! Uses only C-ABI Objective-C runtime FFI (`objc_msgSend`) and Metal.framework
//! (`MTLCreateSystemDefaultDevice`) plus Foundation classes. No Swift, no
//! Xcode. Build with `rustc -O` and link `-framework Metal
//! -framework Foundation -lobjc`.
//!
//! Usage:
//!   metal_runner <net.msl> [runs] [--compile-only]
//!
//! Prints separate `compile_ms` (newLibraryWithSource +
//! newComputePipelineStateWithFunction) and execution metrics over `runs`
//! dispatches after 10 warmup dispatches.

use std::ffi::{c_char, c_void, CString};
use std::time::Instant;

type Id = *mut c_void;
type Sel = *mut c_void;

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

macro_rules! msg {
    (($($t:ty),*) -> $r:ty) => {
        std::mem::transmute::<usize, unsafe extern "C" fn(Id, Sel $(, $t)*) -> $r>(
            objc_msgSend as *const () as usize,
        )
    };
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("CString")
}
fn selp(name: &str) -> Sel {
    unsafe { sel_registerName(cstr(name).as_ptr()) }
}
fn cls(name: &str) -> Id {
    let c = unsafe { objc_getClass(cstr(name).as_ptr()) };
    if c.is_null() {
        eprintln!("missing ObjC class {name}");
        std::process::exit(2);
    }
    c
}
fn ns_string(s: &str) -> Id {
    let ns = cls("NSString");
    unsafe { msg!((*const c_char) -> Id)(ns, selp("stringWithUTF8String:"), cstr(s).as_ptr()) }
}
fn err_string(err: Id) -> String {
    if err.is_null() {
        return "unknown".into();
    }
    unsafe {
        let d = msg!(() -> Id)(err, selp("localizedDescription"));
        if d.is_null() {
            return "unknown".into();
        }
        let p = msg!(() -> *const c_char)(d, selp("UTF8String"));
        if p.is_null() {
            "unknown".into()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MTLSize {
    width: u64,
    height: u64,
    depth: u64,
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: metal_runner <net.msl> [runs] [--compile-only]");
        std::process::exit(2);
    }
    let msl_path = args[1].clone();
    let compile_only = args.iter().any(|a| a == "--compile-only");
    let runs: usize = args
        .iter()
        .skip(2)
        .find(|a| !a.starts_with("--"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);

    let src = std::fs::read_to_string(&msl_path).unwrap_or_else(|e| {
        eprintln!("read {msl_path}: {e}");
        std::process::exit(2);
    });
    let src_ns = ns_string(&src);
    let opts_cls = cls("MTLCompileOptions");
    let opts0 = unsafe { msg!(() -> Id)(opts_cls, selp("alloc")) };
    let opts = unsafe { msg!(() -> Id)(opts0, selp("init")) };
    let fname = ns_string("coyote_main_main");

    let pool = unsafe { objc_autoreleasePoolPush() };
    let dev = unsafe { MTLCreateSystemDefaultDevice() };
    if dev.is_null() {
        eprintln!("MTLCreateSystemDefaultDevice returned nil");
        std::process::exit(3);
    }

    let mut err: Id = std::ptr::null_mut();
    let t0 = Instant::now();
    let lib = unsafe {
        msg!((Id, Id, *mut Id) -> Id)(
            dev,
            selp("newLibraryWithSource:options:error:"),
            src_ns,
            opts,
            &mut err,
        )
    };
    if lib.is_null() {
        eprintln!("newLibraryWithSource failed: {}", err_string(err));
        std::process::exit(3);
    }
    let func = unsafe { msg!((Id) -> Id)(lib, selp("newFunctionWithName:"), fname) };
    if func.is_null() {
        eprintln!("newFunctionWithName: returned nil");
        std::process::exit(3);
    }
    let mut err2: Id = std::ptr::null_mut();
    let pipe = unsafe {
        msg!((Id, *mut Id) -> Id)(
            dev,
            selp("newComputePipelineStateWithFunction:error:"),
            func,
            &mut err2,
        )
    };
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if pipe.is_null() {
        eprintln!(
            "newComputePipelineStateWithFunction failed: {}",
            err_string(err2)
        );
        std::process::exit(3);
    }
    println!("compile_ms={compile_ms:.3}");
    if compile_only {
        unsafe { objc_autoreleasePoolPop(pool) };
        return;
    }

    const N: usize = 512;
    let count = N * N;
    let bytes = count * 4;
    let queue = unsafe { msg!(() -> Id)(dev, selp("newCommandQueue")) };
    if queue.is_null() {
        eprintln!("newCommandQueue returned nil");
        std::process::exit(3);
    }
    let mk_buf = |len: usize| -> Id {
        let b = unsafe {
            msg!((usize, u64) -> Id)(
                dev,
                selp("newBufferWithLength:options:"),
                len,
                0u64,
            )
        };
        if b.is_null() {
            eprintln!("newBufferWithLength returned nil");
            std::process::exit(3);
        }
        b
    };
    let a_buf = mk_buf(bytes);
    let b_buf = mk_buf(bytes);
    let out_buf = mk_buf(bytes);
    let a_ptr = unsafe { msg!(() -> *mut f32)(a_buf, selp("contents")) };
    let b_ptr = unsafe { msg!(() -> *mut f32)(b_buf, selp("contents")) };
    if a_ptr.is_null() || b_ptr.is_null() {
        eprintln!("Metal buffer contents returned nil");
        std::process::exit(3);
    }
    let a = unsafe { std::slice::from_raw_parts_mut(a_ptr, count) };
    let b = unsafe { std::slice::from_raw_parts_mut(b_ptr, count) };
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
    let _ = f16_bits(0.0);

    // coyote_main_main uses lf = lid.y*8 + lid.x (8x8 = 64 threads)
    // to load 32x16 As/Bs tiles, and each thread computes a 4x4 output
    // micro-tile. Each threadgroup covers 32x32 outputs, so 16x16
    // threadgroups cover the 512x512 output.
    let grid = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };
    let tg = MTLSize {
        width: 8,
        height: 8,
        depth: 1,
    };
    let dispatch = |wait: bool| -> f64 {
        let cb = unsafe { msg!(() -> Id)(queue, selp("commandBuffer")) };
        if cb.is_null() {
            eprintln!("commandBuffer returned nil");
            std::process::exit(3);
        }
        let enc = unsafe { msg!(() -> Id)(cb, selp("computeCommandEncoder")) };
        if enc.is_null() {
            eprintln!("computeCommandEncoder returned nil");
            std::process::exit(3);
        }
        unsafe {
            msg!((Id) -> ())(enc, selp("setComputePipelineState:"), pipe);
            msg!((Id, usize, usize) -> ())(
                enc,
                selp("setBuffer:offset:atIndex:"),
                out_buf,
                0usize,
                0usize,
            );
            msg!((Id, usize, usize) -> ())(
                enc,
                selp("setBuffer:offset:atIndex:"),
                a_buf,
                0usize,
                1usize,
            );
            msg!((Id, usize, usize) -> ())(
                enc,
                selp("setBuffer:offset:atIndex:"),
                b_buf,
                0usize,
                2usize,
            );
            msg!((MTLSize, MTLSize) -> ())(
                enc,
                selp("dispatchThreadgroups:threadsPerThreadgroup:"),
                grid,
                tg,
            );
            msg!(() -> ())(enc, selp("endEncoding"));
            msg!(() -> ())(cb, selp("commit"));
        }
        if !wait {
            return 0.0;
        }
        unsafe { msg!(() -> ())(cb, selp("waitUntilCompleted")) };
        let status = unsafe { msg!(() -> i64)(cb, selp("status")) };
        if status != 4 {
            eprintln!("command buffer status={status} (expected completed=4)");
            std::process::exit(3);
        }
        let start = unsafe { msg!(() -> f64)(cb, selp("GPUStartTime")) };
        let end = unsafe { msg!(() -> f64)(cb, selp("GPUEndTime")) };
        if !start.is_finite() || !end.is_finite() || end < start {
            eprintln!("invalid GPU timestamps start={start} end={end}");
            std::process::exit(3);
        }
        (end - start) * 1000.0
    };

    // One warmup dispatch beyond compile, then 10 timed warmups + timed runs.
    dispatch(true);
    for _ in 0..10 {
        dispatch(true);
    }
    let mut wall = Vec::with_capacity(runs);
    let mut dev_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        let d = dispatch(true);
        let w = t.elapsed().as_secs_f64() * 1000.0;
        wall.push(w);
        dev_ms.push(d);
    }
    let c_ptr = unsafe { msg!(() -> *const f32)(out_buf, selp("contents")) };
    if c_ptr.is_null() {
        eprintln!("output buffer contents returned nil");
        std::process::exit(3);
    }
    let c = unsafe { std::slice::from_raw_parts(c_ptr, count) };
    let mut checksum = 0.0f64;
    for &v in c {
        checksum += v as f64;
    }
    let median = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let min = |v: &[f64]| -> f64 { v.iter().fold(f64::INFINITY, |a, &b| a.min(b)) };
    println!("median_device_ms={:.3}", median(&mut dev_ms));
    println!("min_device_ms={:.3}", min(&dev_ms));
    println!("median_wall_ms={:.3}", median(&mut wall));
    println!("min_wall_ms={:.3}", min(&wall));
    println!("runs={runs}");
    println!("checksum={:.3}", checksum);
    unsafe { objc_autoreleasePoolPop(pool) };
}
