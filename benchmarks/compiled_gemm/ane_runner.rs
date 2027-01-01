//! Bare-metal ANE (HWX / mil_infer) runner for the 512x512x512 C = A * B^T
//! GEMM, tiled into eight W=64 spatial slices.
//!
//! Loads one reusable precompiled HWX Mach-O (`W=64, Cin=512, Cout=512`)
//! directly through AppleNeuralEngine's private `_ANEModel` / `_ANEClient` /
//! `_ANERequest` classes. Preallocates eight input and eight output wired
//! `_ANEIOSurfaceObject` buffers and eight requests. The hot loop dispatches
//! all eight 64-row slices to compute the full 512x512 output. Zero CoreML,
//! zero Python, zero Swift/Xcode.
//!
//! Usage: ane_runner <model.macho> [runs]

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

extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

const RTLD_NOW: i32 = 2;
const ANE_FW: &str =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
const IOSURFACE_FW: &str =
    "/System/Library/Frameworks/IOSurface.framework/IOSurface";
const FOUNDATION_FW: &str =
    "/System/Library/Frameworks/Foundation.framework/Foundation";
const COREFOUNDATION_FW: &str =
    "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";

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
fn open_fw(path: &str) -> *mut c_void {
    let h = unsafe { dlopen(cstr(path).as_ptr(), RTLD_NOW) };
    if h.is_null() {
        eprintln!("ane_runner: dlopen failed: {path}");
        std::process::exit(2);
    }
    h
}
fn sym(h: *mut c_void, name: &str) -> *mut c_void {
    let p = unsafe { dlsym(h, cstr(name).as_ptr()) };
    if p.is_null() {
        eprintln!("ane_runner: missing symbol {name}");
        std::process::exit(2);
    }
    p
}
fn get_class(name: &str) -> Id {
    let c = unsafe { objc_getClass(cstr(name).as_ptr()) };
    if c.is_null() {
        eprintln!("ane_runner: missing ObjC class {name}");
        std::process::exit(2);
    }
    c
}
fn fail(msg: &str) -> ! {
    eprintln!("ane_runner: {msg}");
    std::process::exit(3);
}

struct Objc {
    ane_model: Id,
    ane_client: Id,
    ane_request: Id,
    ane_surf: Id,
    ns_string: Id,
    ns_url: Id,
    ns_array: Id,
    ns_number: Id,
    ns_dict: Id,
    sel_shared: Sel,
    sel_model_at: Sel,
    sel_url: Sel,
    sel_string: Sel,
    sel_num: Sel,
    sel_array: Sel,
    sel_dict: Sel,
    sel_empty_dict: Sel,
    sel_value: Sel,
    sel_obj_at: Sel,
    sel_count: Sel,
    sel_u64: Sel,
    sel_retain: Sel,
    sel_release: Sel,
    sel_surf: Sel,
    sel_wrap_surf: Sel,
    sel_load_model: Sel,
    sel_request: Sel,
    sel_validate: Sel,
}

impl Objc {
    fn open() -> Self {
        for fw in [FOUNDATION_FW, IOSURFACE_FW, ANE_FW] {
            open_fw(fw);
        }
        Self {
            ane_model: get_class("_ANEModel"),
            ane_client: get_class("_ANEClient"),
            ane_request: get_class("_ANERequest"),
            ane_surf: get_class("_ANEIOSurfaceObject"),
            ns_string: get_class("NSString"),
            ns_url: get_class("NSURL"),
            ns_array: get_class("NSArray"),
            ns_number: get_class("NSNumber"),
            ns_dict: get_class("NSDictionary"),
            sel_shared: selp("sharedConnection"),
            sel_model_at: selp("modelAtURL:key:"),
            sel_url: selp("fileURLWithPath:"),
            sel_string: selp("stringWithUTF8String:"),
            sel_num: selp("numberWithUnsignedLongLong:"),
            sel_array: selp("arrayWithObjects:count:"),
            sel_dict: selp("dictionaryWithObjects:forKeys:count:"),
            sel_empty_dict: selp("dictionary"),
            sel_value: selp("valueForKey:"),
            sel_obj_at: selp("objectAtIndex:"),
            sel_count: selp("count"),
            sel_u64: selp("unsignedLongLongValue"),
            sel_retain: selp("retain"),
            sel_release: selp("release"),
            sel_surf: selp("createIOSurfaceWithWidth:pixel_size:height:"),
            sel_wrap_surf: selp("objectWithIOSurface:"),
            sel_load_model: selp("loadModel:options:qos:error:"),
            sel_request: selp(
                "requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:",
            ),
            sel_validate: selp("validate"),
        }
    }
    fn ns_string(&self, s: &str) -> Id {
        unsafe {
            msg!((*const c_char) -> Id)(
                self.ns_string,
                self.sel_string,
                cstr(s).as_ptr(),
            )
        }
    }
    fn ns_url(&self, path: &str) -> Id {
        unsafe {
            msg!((Id) -> Id)(
                self.ns_url,
                self.sel_url,
                self.ns_string(path),
            )
        }
    }
    fn ns_int(&self, v: u64) -> Id {
        unsafe { msg!((u64) -> Id)(self.ns_number, self.sel_num, v) }
    }
    fn ns_arr(&self, objs: &[Id]) -> Id {
        unsafe {
            msg!((*const Id, usize) -> Id)(
                self.ns_array,
                self.sel_array,
                objs.as_ptr(),
                objs.len(),
            )
        }
    }
    fn empty_dict(&self) -> Id {
        unsafe { msg!(() -> Id)(self.ns_dict, self.sel_empty_dict) }
    }
    fn dict_get(&self, dict: Id, key: &str) -> Id {
        if dict.is_null() {
            return std::ptr::null_mut();
        }
        unsafe { msg!((Id) -> Id)(dict, self.sel_value, self.ns_string(key)) }
    }
    fn arr_at(&self, arr: Id, i: usize) -> Id {
        if arr.is_null() {
            return std::ptr::null_mut();
        }
        unsafe { msg!((usize) -> Id)(arr, self.sel_obj_at, i) }
    }
    fn arr_count(&self, arr: Id) -> usize {
        if arr.is_null() {
            0
        } else {
            unsafe { msg!(() -> usize)(arr, self.sel_count) }
        }
    }
    fn num(&self, n: Id) -> u64 {
        if n.is_null() {
            0
        } else {
            unsafe { msg!(() -> u64)(n, self.sel_u64) }
        }
    }
    fn retain(&self, o: Id) {
        if !o.is_null() {
            unsafe {
                msg!(() -> Id)(o, self.sel_retain);
            }
        }
    }
    fn ns_str_of(&self, o: Id) -> String {
        if o.is_null() {
            return String::new();
        }
        unsafe {
            let p = msg!(() -> *const c_char)(o, selp("UTF8String"));
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }
    fn err_desc(&self, err: Id) -> String {
        if err.is_null() {
            return "unknown".into();
        }
        unsafe {
            let d = msg!(() -> Id)(err, selp("localizedDescription"));
            self.ns_str_of(d)
        }
    }
}

struct IoApi {
    get_base: unsafe extern "C" fn(Id) -> *mut c_void,
    alloc_size: unsafe extern "C" fn(Id) -> usize,
    cf_release: unsafe extern "C" fn(Id),
}

impl IoApi {
    fn open() -> Self {
        let hi = open_fw(IOSURFACE_FW);
        let hc = open_fw(COREFOUNDATION_FW);
        unsafe {
            Self {
                get_base: std::mem::transmute(sym(hi, "IOSurfaceGetBaseAddress")),
                alloc_size: std::mem::transmute(sym(hi, "IOSurfaceGetAllocSize")),
                cf_release: std::mem::transmute(sym(hc, "CFRelease")),
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TensorDesc {
    n: u64,
    k: u64,
    h: u64,
    w: u64,
    plane_stride: u64,
    row_stride: u64,
    batch_stride: u64,
    depth_stride: u64,
    elem: u64,
}

impl TensorDesc {
    fn offset(&self, b: u64, d: u64, c: u64, h: u64, w: u64) -> usize {
        (b * self.batch_stride
            + d * self.depth_stride
            + c * self.plane_stride
            + h * self.row_stride
            + w * self.elem) as usize
    }
    fn bytes(&self) -> usize {
        let span = self
            .batch_stride
            .max(self.depth_stride * self.n.max(1))
            .max(self.plane_stride * self.k.max(1))
            .max(self.row_stride * self.h.max(1))
            .max(self.elem * self.w.max(1));
        span.max(16384) as usize
    }
}

fn parse_attrs(objc: &Objc, model: Id) -> (Vec<TensorDesc>, Vec<TensorDesc>) {
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    unsafe {
        let attrs = msg!((Id) -> Id)(
            model,
            objc.sel_value,
            objc.ns_string("modelAttributes"),
        );
        if attrs.is_null() {
            return (ins, outs);
        }
        let nsl = objc.dict_get(attrs, "NetworkStatusList");
        let first = objc.arr_at(nsl, 0);
        let parse = |key: &str| -> Vec<TensorDesc> {
            let list = objc.dict_get(first, key);
            let n = objc.arr_count(list);
            (0..n)
                .map(|i| {
                    let d = objc.arr_at(list, i);
                    let g = |k: &str| objc.num(objc.dict_get(d, k));
                    TensorDesc {
                        n: g("Batches"),
                        k: g("Channels"),
                        h: g("Height"),
                        w: g("Width"),
                        plane_stride: g("PlaneStride"),
                        row_stride: g("RowStride"),
                        batch_stride: g("BatchStride"),
                        depth_stride: g("DepthStride"),
                        elem: 2,
                    }
                })
                .collect()
        };
        ins = parse("LiveInputList");
        outs = parse("LiveOutputList");
    }
    (ins, outs)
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

fn f16_to_f32(h: u16) -> f32 {
    let s = (h & 0x8000) != 0;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x03ff) as f32;
    let v = if e == 0 {
        m / 1024.0 * 2f32.powi(-14)
    } else if e == 31 {
        if m == 0.0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    };
    if s { -v } else { v }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn min_of(v: &[f64]) -> f64 {
    v.iter().fold(f64::INFINITY, |a, &b| a.min(b))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        fail("usage: ane_runner <model.macho> [runs]");
    }
    let macho = args[1].clone();
    let runs: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);

    const TILES: usize = 8;
    const TILE_M: usize = 64;
    const N: usize = 512;

    let objc = Objc::open();
    let io = IoApi::open();
    let pool = unsafe { objc_autoreleasePoolPush() };

    let url = objc.ns_url(&macho);
    let key = objc.ns_string("probe");
    let model = unsafe {
        msg!((Id, Id) -> Id)(
            objc.ane_model,
            objc.sel_model_at,
            url,
            key,
        )
    };
    if model.is_null() {
        fail("_ANEModel modelAtURL:key: returned nil");
    }
    objc.retain(model);
    let client = unsafe { msg!(() -> Id)(objc.ane_client, objc.sel_shared) };
    if client.is_null() {
        fail("_ANEClient sharedConnection returned nil");
    }
    objc.retain(client);

    let keys = [
        objc.ns_string("kANEFModelType"),
        objc.ns_string("kANEFPerformanceStatsMask"),
        objc.ns_string("kANEFModelLoadPerformanceStats"),
    ];
    let vals = [
        objc.ns_string("kANEFModelPreCompiled"),
        objc.ns_int(0x7f),
        objc.ns_int(1),
    ];
    let load_opts = unsafe {
        msg!((*const Id, *const Id, usize) -> Id)(
            objc.ns_dict,
            objc.sel_dict,
            vals.as_ptr(),
            keys.as_ptr(),
            keys.len(),
        )
    };
    let mut err: Id = std::ptr::null_mut();
    let ok = unsafe {
        msg!((Id, Id, u64, *mut Id) -> bool)(
            client,
            objc.sel_load_model,
            model,
            load_opts,
            0u64,
            &mut err,
        )
    };
    if !ok {
        fail(&format!("loadModel failed: {}", objc.err_desc(err)));
    }

    let num_inputs = |name: &str| -> u64 {
        unsafe {
            let v = msg!((Id) -> Id)(
                model,
                objc.sel_value,
                objc.ns_string(name),
            );
            objc.num(v)
        }
    };
    let ni = num_inputs("numInputs");
    let no = num_inputs("numOutputs");
    let ph = num_inputs("programHandle");
    if ni != 1 || no != 1 {
        fail(&format!(
            "expected 1 input and 1 output, aned reports {ni}/{no}"
        ));
    }
    if ph == 0 {
        fail("aned programHandle is zero (model not loaded)");
    }
    let (in_descs, out_descs) = parse_attrs(&objc, model);
    let in_desc = *in_descs
        .first()
        .unwrap_or_else(|| fail("no input descriptor from aned"));
    let out_desc = *out_descs
        .first()
        .unwrap_or_else(|| fail("no output descriptor from aned"));
    // Fail closed: only accept the W=64, Cin=512, Cout=512 tile geometry.
    for (label, d) in [("input", in_desc), ("output", out_desc)] {
        if d.n != 1 || d.k != 512 || d.h != 1 || d.w != 64 {
            fail(&format!(
                "{label} descriptor is not tile [1,512,1,64]: {d:?}"
            ));
        }
        if d.plane_stride != 128 || d.row_stride != 128 || d.elem != 2 {
            fail(&format!(
                "{label} descriptor has unexpected stride/elem: {d:?}"
            ));
        }
    }
    let in_bytes = in_desc.bytes();
    let out_bytes = out_desc.bytes();
    if in_bytes != 65536 || out_bytes != 65536 {
        fail(&format!(
            "tile surface bytes must be 65536 each, got in={in_bytes} out={out_bytes}"
        ));
    }
    eprintln!(
        "ane_runner: loaded tiled HWX ph={} inputs={} outputs={} in={:?} out={:?} tiles={} tile_w={}",
        ph, ni, no, in_desc, out_desc, TILES, TILE_M
    );

    let mk_surface = |bytes: usize, width: u64, height: u64| -> (Id, Id, *mut u8, usize) {
        let surf = unsafe {
            msg!((usize, usize, usize) -> Id)(
                objc.ane_surf,
                objc.sel_surf,
                width as usize,
                2usize,
                height as usize,
            )
        };
        if surf.is_null() {
            fail(&format!(
                "createIOSurfaceWithWidth({width}):pixel_size(2):height({height}) returned nil for {bytes} bytes"
            ));
        }
        let wrap = unsafe {
            msg!((Id) -> Id)(
                objc.ane_surf,
                objc.sel_wrap_surf,
                surf,
            )
        };
        if wrap.is_null() {
            fail("objectWithIOSurface: returned nil");
        }
        objc.retain(wrap);
        let base = unsafe { (io.get_base)(surf) } as *mut u8;
        let len = unsafe { (io.alloc_size)(surf) };
        if base.is_null() || len == 0 {
            fail("IOSurface base address unavailable");
        }
        if len < bytes {
            fail(&format!(
                "IOSurface alloc {len} bytes < required {bytes} bytes"
            ));
        }
        (surf, wrap, base, len)
    };

    let mut input_surfs = Vec::with_capacity(TILES);
    let mut output_surfs = Vec::with_capacity(TILES);
    for _ in 0..TILES {
        input_surfs.push(mk_surface(in_bytes, in_desc.w, in_desc.k));
        output_surfs.push(mk_surface(out_bytes, out_desc.w, out_desc.k));
    }

    let in_idx = objc.ns_int(0);
    let out_idx = objc.ns_int(0);
    let proc_idx = objc.ns_int(0);
    let eval_opts = objc.empty_dict();
    objc.retain(eval_opts);

    let mut reqs = Vec::with_capacity(TILES);
    for t in 0..TILES {
        let ins = objc.ns_arr(&[input_surfs[t].1]);
        let ins_i = objc.ns_arr(&[in_idx]);
        let outs = objc.ns_arr(&[output_surfs[t].1]);
        let outs_i = objc.ns_arr(&[out_idx]);
        let req = unsafe {
            msg!((Id, Id, Id, Id, Id) -> Id)(
                objc.ane_request,
                objc.sel_request,
                ins,
                ins_i,
                outs,
                outs_i,
                proc_idx,
            )
        };
        if req.is_null() {
            fail(&format!("_ANERequest for tile {t} returned nil"));
        }
        objc.retain(req);
        if !unsafe { msg!(() -> bool)(req, objc.sel_validate) } {
            fail(&format!("_ANERequest validate failed for tile {t}"));
        }
        reqs.push(req);
    }

    // Deterministic A (same xorshift64 stream as every CPU baseline): A[m,k],
    // row-major. Each tile t holds rows m = t*64 + w in channel-major form
    // (channel k, width w), so the reused conv1x1 tile computes rows t*64..+63.
    let count = N * N;
    let mut a_bits = vec![0u16; count];
    let mut s: u64 = 123456789;
    for i in 0..count {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let a = (s % 1000) as f32 / 1000.0;
        a_bits[i] = f16_bits(a);
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let _b = (s % 1000) as f32 / 1000.0;
    }
    for t in 0..TILES {
        let (_surf, _wrap, base, len) = input_surfs[t];
        for w in 0..TILE_M {
            let m = t * TILE_M + w;
            for k in 0..N {
                let off = in_desc.offset(0, 0, k as u64, 0, w as u64);
                if off + 2 > len {
                    fail(&format!(
                        "tile {t} input offset {off} outside surface {len}"
                    ));
                }
                let bits = a_bits[m * N + k].to_le_bytes();
                unsafe {
                    std::ptr::copy_nonoverlapping(bits.as_ptr(), base.add(off), 2);
                }
            }
        }
        let _ = unsafe { *output_surfs[t].2 };
    }

    let eval_req = |req: Id| -> Result<(), String> {
        let mut err: Id = std::ptr::null_mut();
        let ok = unsafe {
            msg!((Id, Id, Id, *mut Id) -> bool)(
                client,
                selp("evaluateRealTimeWithModel:options:request:error:"),
                model,
                eval_opts,
                req,
                &mut err,
            )
        };
        if ok {
            Ok(())
        } else {
            Err(objc.err_desc(err))
        }
    };

    for _ in 0..10 {
        for t in 0..TILES {
            if let Err(e) = eval_req(reqs[t]) {
                fail(&format!("warmup eval failed for tile {t}: {e}"));
            }
        }
    }
    let mut wall_times = Vec::with_capacity(runs);
    let mut ane_times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let total_t = Instant::now();
        let mut ane_ms = 0.0f64;
        for t in 0..TILES {
            let tile_t = Instant::now();
            if let Err(e) = eval_req(reqs[t]) {
                fail(&format!("eval failed for tile {t}: {e}"));
            }
            ane_ms += tile_t.elapsed().as_secs_f64() * 1000.0;
        }
        wall_times.push(total_t.elapsed().as_secs_f64() * 1000.0);
        ane_times.push(ane_ms);
    }

    // Reconstruct the full 512x512 output from the eight tile outputs:
    // tile t channel n, width w = C[t*64 + w, n].
    let mut checksum = 0.0f64;
    let mut nonfinite = 0usize;
    for t in 0..TILES {
        let (_surf, _wrap, base, len) = output_surfs[t];
        for w in 0..TILE_M {
            for n in 0..N {
                let off = out_desc.offset(0, 0, n as u64, 0, w as u64);
                if off + 2 > len {
                    fail(&format!(
                        "tile {t} output offset {off} outside surface {len}"
                    ));
                }
                let mut bytes = [0u8; 2];
                unsafe {
                    std::ptr::copy_nonoverlapping(base.add(off), bytes.as_mut_ptr(), 2);
                }
                let v = f16_to_f32(u16::from_le_bytes(bytes));
                if !v.is_finite() {
                    nonfinite += 1;
                }
                checksum += v as f64;
            }
        }
    }
    if nonfinite > 0 {
        fail(&format!("output has {nonfinite} non-finite values"));
    }

    let wall_med = median(wall_times.clone());
    let ane_med = median(ane_times.clone());
    let wall_avg = wall_times.iter().sum::<f64>() / wall_times.len() as f64;
    println!("median_ms={wall_med:.6}");
    println!("median_wall_ms={wall_med:.6}");
    println!("median_ane_ms={ane_med:.6}");
    println!("min_ms={:.6}", min_of(&wall_times));
    println!("min_wall_ms={:.6}", min_of(&wall_times));
    println!("min_ane_ms={:.6}", min_of(&ane_times));
    println!("avg_ms={wall_avg:.6}");
    println!("warmups=10");
    println!("runs={runs}");
    println!("tiles={TILES}");
    println!("tile_w={TILE_M}");
    println!("surface_bytes_in={in_bytes}");
    println!("surface_bytes_out={out_bytes}");
    println!("surface_count={}", 2 * TILES);
    println!("checksum={checksum:.3}");
    println!("target=ANE (HWX)");

    for t in 0..TILES {
        unsafe {
            (io.cf_release)(input_surfs[t].0);
            (io.cf_release)(output_surfs[t].0);
        }
    }
    unsafe { objc_autoreleasePoolPop(pool) };
    let _ = (objc.sel_release, objc.ane_model);
}
