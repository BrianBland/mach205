//! Zero-dependency AMD ROCm/HIP GPU + CPU Hybrid Engines for NIST FIPS 205
//! (`SLH-DSA-SHA2-128{s,f}` and `SLH-DSA-SHAKE-128{s,f}`).
//!
//! Dynamically loads `libamdhip64.so` and `libhiprtc.so` at runtime via `dlopen` (zero
//! build-time `hipcc` or Rust crate dependencies), compiles the Wave32 HIP shaders for the
//! active `gfx*` architecture (e.g. Strix Halo `gfx1151` Radeon 8060S), and overlaps GPU
//! execution with multi-core CPU work over zero-copy unified host memory (`hipHostMalloc`)
//! and GPU-L2-cached private scratch buffers (`hipMalloc`).

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fs;
use std::ptr;

use crate::keccak::{KECCAK_RC, ShakeNode, bytes_to_shake_node, shake_adrs_lanes, shake_node_to_bytes};
use crate::params::*;
use crate::pool::FastPool;
use crate::sha2::{SHA256_K, Sha256Midstate, bytes_to_node, h_msg, node_to_bytes, prf_msg};
use crate::slh::{
    CachedHypertree, CachedTopTree, SlhSigningKey, base_2b, wots_lengths, wots_sign_node,
};
use crate::slh_shake::{
    CachedHypertreeShake, ShakeSigningKey, h_msg_shake, prf_msg_shake, wots_lengths_shake,
};

const SHA2_HIP_SRC: &str = include_str!("../shaders/slh_sha2.hip");
const SHAKE_HIP_SRC: &str = include_str!("../shaders/slh_shake.hip");
const VERIFY_HIP_SRC: &str = include_str!("../shaders/slh_verify.hip");

const MAX_BATCH_CHUNK: usize = 16;
const MAX_VERIFY_CHUNK: usize = 4096;
const MAX_STAGING_NODES: usize = 4096 * 490;
const MAX_BUCKET_STRIDE: usize = MAX_VERIFY_CHUNK * LEN;

// NonCoherent | Mapped: zero-copy unified memory on Strix Halo APU WITH full GPU L1/L2/MALL caching!
const HIP_HOST_MALLOC_CACHED_MAPPED: c_uint = 0x8000_0002;
const HIP_STREAM_NON_BLOCKING: c_uint = 1;
const RTLD_NOW_GLOBAL: c_int = 0x0102; // RTLD_NOW (2) | RTLD_GLOBAL (0x100) on Linux

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HipStream = *mut c_void;
type HiprtcProgram = *mut c_void;

struct HipApi {
    hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    hip_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    hip_host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    hip_host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    hip_memcpy_htod: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    hip_memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int,
    hip_stream_create: unsafe extern "C" fn(*mut HipStream, c_uint) -> c_int,
    hip_stream_destroy: unsafe extern "C" fn(HipStream) -> c_int,
    hip_stream_sync: unsafe extern "C" fn(HipStream) -> c_int,
    hip_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int,
    hip_module_unload: unsafe extern "C" fn(HipModule) -> c_int,
    hip_module_get_fn: unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int,
    hip_launch: unsafe extern "C" fn(
        HipFunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    hiprtc_create: unsafe extern "C" fn(
        *mut HiprtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    hiprtc_compile: unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> c_int,
    hiprtc_code_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int,
    hiprtc_code: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int,
    hiprtc_log_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> c_int,
    hiprtc_log: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> c_int,
    hiprtc_destroy: unsafe extern "C" fn(*mut HiprtcProgram) -> c_int,
    device_name: String,
    arch: String,
}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    const {
        assert!(core::mem::size_of::<T>() == core::mem::size_of::<*mut c_void>());
    }
    let cname = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("ROCm symbol not found: {name}"));
    }
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

fn open_any(candidates: &[&str]) -> Result<*mut c_void, String> {
    for &path in candidates {
        let cpath = CString::new(path).unwrap();
        let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW_GLOBAL) };
        if !h.is_null() {
            return Ok(h);
        }
    }
    Err(format!("Failed to dlopen any of {candidates:?}"))
}

fn detect_kfd_gfx_arch() -> Result<String, String> {
    if let Ok(env_arch) = std::env::var("MACH205_ROCM_ARCH")
        && !env_arch.is_empty()
    {
        return Ok(env_arch);
    }
    let dir = fs::read_dir("/sys/class/kfd/kfd/topology/nodes")
        .map_err(|e| format!("Cannot read KFD topology: {e}"))?;
    for entry in dir.flatten() {
        let props = entry.path().join("properties");
        if let Ok(text) = fs::read_to_string(props) {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("gfx_target_version ")
                    && let Ok(v) = rest.trim().parse::<u32>()
                    && v > 0
                {
                    let major = v / 10_000;
                    let minor = (v / 100) % 100;
                    let step = v % 100;
                    return Ok(format!("gfx{major}{minor:x}{step:x}"));
                }
            }
        }
    }
    Err("No AMD KFD GPU node with gfx_target_version > 0 found".into())
}

impl HipApi {
    fn load() -> Result<Self, String> {
        let hhip = open_any(&[
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "/opt/rocm/lib/libamdhip64.so",
        ])?;
        let hrtc = open_any(&[
            "libhiprtc.so",
            "libhiprtc.so.7",
            "libhiprtc.so.6",
            "/opt/rocm/lib/libhiprtc.so",
        ])?;

        let hip_init: unsafe extern "C" fn(c_uint) -> c_int = load_sym(hhip, "hipInit")?;
        let hip_set_device: unsafe extern "C" fn(c_int) -> c_int = load_sym(hhip, "hipSetDevice")?;
        let hip_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int =
            load_sym(hhip, "hipDeviceGetName")?;

        let rc = unsafe { hip_init(0) };
        if rc != 0 {
            return Err(format!("hipInit failed: {rc}"));
        }
        let rc = unsafe { hip_set_device(0) };
        if rc != 0 {
            return Err(format!("hipSetDevice(0) failed: {rc}"));
        }

        let mut name_buf = [0u8; 256];
        let _ = unsafe { hip_device_get_name(name_buf.as_mut_ptr() as *mut c_char, 256, 0) };
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();
        let arch = detect_kfd_gfx_arch()?;

        Ok(Self {
            hip_malloc: load_sym(hhip, "hipMalloc")?,
            hip_free: load_sym(hhip, "hipFree")?,
            hip_host_malloc: load_sym(hhip, "hipHostMalloc")?,
            hip_host_free: load_sym(hhip, "hipHostFree")?,
            hip_memcpy_htod: load_sym(hhip, "hipMemcpy")?,
            hip_memset_async: load_sym(hhip, "hipMemsetAsync")?,
            hip_stream_create: load_sym(hhip, "hipStreamCreateWithFlags")?,
            hip_stream_destroy: load_sym(hhip, "hipStreamDestroy")?,
            hip_stream_sync: load_sym(hhip, "hipStreamSynchronize")?,
            hip_module_load_data: load_sym(hhip, "hipModuleLoadData")?,
            hip_module_unload: load_sym(hhip, "hipModuleUnload")?,
            hip_module_get_fn: load_sym(hhip, "hipModuleGetFunction")?,
            hip_launch: load_sym(hhip, "hipModuleLaunchKernel")?,
            hiprtc_create: load_sym(hrtc, "hiprtcCreateProgram")?,
            hiprtc_compile: load_sym(hrtc, "hiprtcCompileProgram")?,
            hiprtc_code_size: load_sym(hrtc, "hiprtcGetCodeSize")?,
            hiprtc_code: load_sym(hrtc, "hiprtcGetCode")?,
            hiprtc_log_size: load_sym(hrtc, "hiprtcGetProgramLogSize")?,
            hiprtc_log: load_sym(hrtc, "hiprtcGetProgramLog")?,
            hiprtc_destroy: load_sym(hrtc, "hiprtcDestroyProgram")?,
            device_name,
            arch,
        })
    }

    fn compile_module(&self, src: &str, name: &str) -> Result<HipModule, String> {
        let csrc = CString::new(src).map_err(|_| "NUL in HIP shader source")?;
        let cname = CString::new(name).unwrap();
        let mut prog: HiprtcProgram = ptr::null_mut();
        let rc = unsafe {
            (self.hiprtc_create)(&mut prog, csrc.as_ptr(), cname.as_ptr(), 0, ptr::null(), ptr::null())
        };
        if rc != 0 {
            return Err(format!("hiprtcCreateProgram({name}) failed: {rc}"));
        }
        let opt0 = CString::new("-O3").unwrap();
        let opt1 = CString::new(format!("--offload-arch={}", self.arch)).unwrap();
        let opts = [opt0.as_ptr(), opt1.as_ptr()];
        let rc = unsafe { (self.hiprtc_compile)(prog, 2, opts.as_ptr()) };
        if rc != 0 {
            let mut lsz = 0usize;
            unsafe { (self.hiprtc_log_size)(prog, &mut lsz) };
            let mut log = vec![0u8; lsz + 1];
            unsafe { (self.hiprtc_log)(prog, log.as_mut_ptr() as *mut c_char) };
            unsafe { (self.hiprtc_destroy)(&mut prog) };
            let msg = String::from_utf8_lossy(&log);
            return Err(format!("hiprtcCompileProgram({name}, {}) failed ({rc}):\n{msg}", self.arch));
        }
        let mut csz = 0usize;
        let rc_sz = unsafe { (self.hiprtc_code_size)(prog, &mut csz) };
        if rc_sz != 0 || csz == 0 {
            unsafe { (self.hiprtc_destroy)(&mut prog) };
            return Err(format!("hiprtcGetCodeSize({name}) failed: rc={rc_sz}, size={csz}"));
        }
        let mut code = vec![0u8; csz];
        let rc_code = unsafe { (self.hiprtc_code)(prog, code.as_mut_ptr() as *mut c_char) };
        unsafe { (self.hiprtc_destroy)(&mut prog) };
        if rc_code != 0 {
            return Err(format!("hiprtcGetCode({name}) failed: {rc_code}"));
        }

        let mut module: HipModule = ptr::null_mut();
        let rc = unsafe { (self.hip_module_load_data)(&mut module, code.as_ptr() as *const c_void) };
        if rc != 0 {
            return Err(format!("hipModuleLoadData({name}) failed: {rc}"));
        }
        Ok(module)
    }

    fn get_fn(&self, module: HipModule, name: &str) -> Result<HipFunction, String> {
        let cname = CString::new(name).unwrap();
        let mut func: HipFunction = ptr::null_mut();
        let rc = unsafe { (self.hip_module_get_fn)(&mut func, module, cname.as_ptr()) };
        if rc != 0 {
            return Err(format!("hipModuleGetFunction({name}) failed: {rc}"));
        }
        Ok(func)
    }

    fn create_stream(&self) -> Result<HipStream, String> {
        let mut st: HipStream = ptr::null_mut();
        let rc = unsafe { (self.hip_stream_create)(&mut st, HIP_STREAM_NON_BLOCKING) };
        if rc != 0 {
            return Err(format!("hipStreamCreateWithFlags failed: {rc}"));
        }
        Ok(st)
    }

    fn alloc_host(&self, bytes: usize) -> Result<*mut c_void, String> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.hip_host_malloc)(&mut p, bytes.max(64), HIP_HOST_MALLOC_CACHED_MAPPED) };
        if rc != 0 || p.is_null() {
            return Err(format!("hipHostMalloc({bytes}) failed: {rc}"));
        }
        Ok(p)
    }

    fn alloc_device(&self, bytes: usize) -> Result<*mut c_void, String> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.hip_malloc)(&mut p, bytes.max(64)) };
        if rc != 0 || p.is_null() {
            return Err(format!("hipMalloc({bytes}) failed: {rc}"));
        }
        Ok(p)
    }

    fn alloc_device_with_data<T>(&self, data: &[T]) -> Result<*mut c_void, String> {
        let bytes = core::mem::size_of_val(data);
        let p = self.alloc_device(bytes)?;
        // hipMemcpyHostToDevice = 1
        let rc = unsafe { (self.hip_memcpy_htod)(p, data.as_ptr() as *const c_void, bytes, 1) };
        if rc != 0 {
            unsafe { (self.hip_free)(p) };
            return Err(format!("hipMemcpy H2D ({bytes}) failed: {rc}"));
        }
        Ok(p)
    }

    #[inline(always)]
    unsafe fn launch_1d(
        &self,
        func: HipFunction,
        grid_x: u32,
        block_x: u32,
        stream: HipStream,
        ptrs: &mut [*mut c_void],
    ) {
        let mut arg_ptrs = [ptr::null_mut::<c_void>(); 12];
        for (i, p) in ptrs.iter_mut().enumerate() {
            arg_ptrs[i] = (p as *mut *mut c_void) as *mut c_void;
        }
        let rc = unsafe {
            (self.hip_launch)(
                func,
                grid_x, 1, 1,
                block_x, 1, 1,
                0,
                stream,
                arg_ptrs.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0, "hipModuleLaunchKernel failed: {rc}");
    }

    #[inline(always)]
    fn sync(&self, stream: HipStream) {
        let rc = unsafe { (self.hip_stream_sync)(stream) };
        assert_eq!(rc, 0, "hipStreamSynchronize failed: {rc}");
    }
}

// ============================================================================
// Shared Parameter Structs & Helpers
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct SlhGpuParams {
    mid_abcd: [u32; 4],
    mid_efgh: [u32; 4],
    sk_seed: [u32; 4],
    xmss_leaves: u32,
    active_layers: u32,
    hp: u32,
    batch_size: u32,
    layer_trees: [u64; 24],
    layer_leaves: [u32; 24],
    hash_st3: [[u32; 8]; 24],
    c16: [u32; 24],
    c17: [u32; 24],
    c19_s1: [u32; 24],
    w2_hash: [u32; 24],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ShakeGpuParams {
    pk_seed: [u64; 2],
    sk_seed: [u64; 2],
    xmss_leaves: u32,
    active_layers: u32,
    hp: u32,
    batch_size: u32,
    layer_trees: [u64; 24],
    layer_leaves: [u32; 24],
    rc_bi: [[u32; 2]; 24],
    pk_seed_bi: [[u32; 2]; 2],
    sk_seed_bi: [[u32; 2]; 2],
    gpu_total_leaves: u32,
    split_half_merkle: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VerifyDispatch {
    batch_size: u32,
    layer: u32,
    k_trees: u32,
    a_height: u32,
    d_layers: u32,
    hp: u32,
    sig_nodes: u32,
    fors_nodes: u32,
    bucket_stride: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VerifySha2Meta {
    mid_abcd: [u32; 4],
    mid_efgh: [u32; 4],
    pk_root: [u32; 4],
    idx_tree: u64,
    idx_leaf: u32,
    _pad: u32,
    fors_indices: [u32; 36],
    layer_trees: [u64; 24],
    layer_leaves: [u32; 24],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VerifyShakeMeta {
    pk_seed_bi: [[u32; 2]; 2],
    pk_root: [u64; 2],
    idx_tree: u64,
    idx_leaf: u32,
    _pad: u32,
    fors_indices: [u32; 36],
    layer_trees: [u64; 24],
    layer_leaves: [u32; 24],
}

#[inline(always)]
fn sigma0_u32(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

#[inline(always)]
fn sigma1_u32(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn sha256_round_cpu(
    a: u32, b: u32, c: u32, d: &mut u32,
    e: u32, f: u32, g: u32, h: &mut u32,
    wi: u32, ki: u32,
) {
    let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
    let ch = ((f ^ g) & e) ^ g;
    let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(ki).wrapping_add(wi);
    let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
    let maj = (a & b) | (c & (a | b));
    *d = d.wrapping_add(t1);
    *h = t1.wrapping_add(s0).wrapping_add(maj);
}

fn build_sha2_gpu_params<P: Sha2Cat1Params>(
    sk: &SlhSigningKey<P>,
    active_layers: usize,
    batch_size: usize,
    layer_trees: [u64; 24],
    layer_leaves: [u32; 24],
) -> SlhGpuParams {
    let mut hash_st3 = [[0u32; 8]; 24];
    let mut c16 = [0u32; 24];
    let mut c17 = [0u32; 24];
    let mut c19_s1 = [0u32; 24];
    let mut w2_hash = [0u32; 24];
    let s1_816 = sigma1_u32(816u32);

    for layer in 0..active_layers {
        let tree = layer_trees[layer];
        let w0 = ((layer as u32) << 24) | ((tree >> 40) as u32);
        let w1 = (tree >> 8) as u32;
        let w2 = ((tree & 0xFF) as u32) << 24;

        let a = sk.midstate.abcd[0];
        let mut b = sk.midstate.abcd[1];
        let mut c = sk.midstate.abcd[2];
        let mut d = sk.midstate.abcd[3];
        let e = sk.midstate.efgh[0];
        let mut f = sk.midstate.efgh[1];
        let mut g = sk.midstate.efgh[2];
        let mut h = sk.midstate.efgh[3];

        sha256_round_cpu(a, b, c, &mut d, e, f, g, &mut h, w0, SHA256_K[0]);
        sha256_round_cpu(h, a, b, &mut c, d, e, f, &mut g, w1, SHA256_K[1]);
        sha256_round_cpu(g, h, a, &mut b, c, d, e, &mut f, w2, SHA256_K[2]);

        hash_st3[layer] = [f, g, h, a, b, c, d, e];
        c16[layer] = w0.wrapping_add(sigma0_u32(w1));
        let v17 = w1.wrapping_add(sigma0_u32(w2)).wrapping_add(s1_816);
        c17[layer] = v17;
        c19_s1[layer] = sigma1_u32(v17);
        w2_hash[layer] = w2;
    }

    SlhGpuParams {
        mid_abcd: sk.midstate.abcd,
        mid_efgh: sk.midstate.efgh,
        sk_seed: sk.sk_seed,
        xmss_leaves: P::XMSS_LEAVES as u32,
        active_layers: active_layers as u32,
        hp: P::HP as u32,
        batch_size: batch_size as u32,
        layer_trees,
        layer_leaves,
        hash_st3,
        c16,
        c17,
        c19_s1,
        w2_hash,
    }
}

#[inline]
const fn unshuffle32_const(mut x: u32) -> u32 {
    let mut t = (x ^ (x >> 1)) & 0x2222_2222;
    x = x ^ t ^ (t << 1);
    t = (x ^ (x >> 2)) & 0x0C0C_0C0C;
    x = x ^ t ^ (t << 2);
    t = (x ^ (x >> 4)) & 0x00F0_00F0;
    x = x ^ t ^ (t << 4);
    t = (x ^ (x >> 8)) & 0x0000_FF00;
    x = x ^ t ^ (t << 8);
    x
}

#[inline]
const fn to_bi_u64(v: u64) -> [u32; 2] {
    let l = unshuffle32_const(v as u32);
    let h = unshuffle32_const((v >> 32) as u32);
    [(l & 0xFFFF) | (h << 16), (l >> 16) | (h & 0xFFFF_0000)]
}

const fn compute_keccak_rc_bi() -> [[u32; 2]; 24] {
    let mut out = [[0u32; 2]; 24];
    let mut i = 0;
    while i < 24 {
        out[i] = to_bi_u64(KECCAK_RC[i]);
        i += 1;
    }
    out
}

const KECCAK_RC_BI: [[u32; 2]; 24] = compute_keccak_rc_bi();

#[inline]
fn parse_digest_arrays<P: Sha2Cat1Params>(
    digest: &[u8],
) -> (u64, u32, [u32; 36], [u64; 24], [u32; 24]) {
    let ka_bytes = (P::K * P::A).div_ceil(8);
    let tree_bits = P::H - P::HP;
    let tree_bytes = tree_bits.div_ceil(8);
    let leaf_bytes = P::HP.div_ceil(8);

    let mut fors_indices = [0u32; 36];
    base_2b(&digest[..ka_bytes], P::A, &mut fors_indices[..P::K]);

    let mut idx_tree = 0u64;
    for &b in &digest[ka_bytes..ka_bytes + tree_bytes] {
        idx_tree = (idx_tree << 8) | (b as u64);
    }
    let tree_mask: u64 = if tree_bits >= 64 { u64::MAX } else { (1u64 << tree_bits) - 1 };
    idx_tree &= tree_mask;

    let leaf_mask: u64 = (1u64 << P::HP) - 1;
    let mut idx_leaf_u64 = 0u64;
    for &b in &digest[ka_bytes + tree_bytes..ka_bytes + tree_bytes + leaf_bytes] {
        idx_leaf_u64 = (idx_leaf_u64 << 8) | (b as u64);
    }
    let idx_leaf = (idx_leaf_u64 & leaf_mask) as u32;

    let mut layer_trees = [0u64; 24];
    let mut layer_leaves = [0u32; 24];
    let mut cur_tree = idx_tree;
    let mut cur_leaf = idx_leaf;
    for j in 0..P::D {
        layer_trees[j] = cur_tree;
        layer_leaves[j] = cur_leaf;
        if j + 1 < P::D {
            cur_leaf = (cur_tree & leaf_mask) as u32;
            cur_tree >>= P::HP;
        }
    }
    (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves)
}

struct SyncSlice<T>(*mut T);
impl<T> SyncSlice<T> {
    #[inline(always)]
    fn ptr(&self) -> *mut T { self.0 }
}
unsafe impl<T: Send> Sync for SyncSlice<T> {}
unsafe impl<T: Send> Send for SyncSlice<T> {}

// ============================================================================
// 1. RocmSlhEngine (SLH-DSA-SHA2-128{s,f} Hybrid GPU + CPU Signer)
// ============================================================================

pub struct RocmSlhEngine {
    lock: std::sync::Mutex<()>,
    api: HipApi,
    module: HipModule,
    stream: HipStream,
    fn_chains: HipFunction,
    fn_tl: HipFunction,
    fn_merkle: HipFunction,
    buf_k: *mut c_void,
    buf_params: *mut c_void,
    buf_wots_ends: *mut c_void,
    buf_xmss_leaves: *mut c_void,
    buf_xmss_roots: *mut c_void,
    buf_xmss_auths: *mut c_void,
    buf_batch_params: *mut c_void,
    buf_batch_wots_ends: *mut c_void,
    buf_batch_leaves: *mut c_void,
    buf_batch_roots: *mut c_void,
    buf_batch_auths: *mut c_void,
}

unsafe impl Send for RocmSlhEngine {}
unsafe impl Sync for RocmSlhEngine {}

impl Drop for RocmSlhEngine {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.hip_stream_sync)(self.stream);
            let _ = (self.api.hip_free)(self.buf_k);
            let _ = (self.api.hip_host_free)(self.buf_params);
            let _ = (self.api.hip_free)(self.buf_wots_ends);
            let _ = (self.api.hip_free)(self.buf_xmss_leaves);
            let _ = (self.api.hip_host_free)(self.buf_xmss_roots);
            let _ = (self.api.hip_host_free)(self.buf_xmss_auths);
            let _ = (self.api.hip_host_free)(self.buf_batch_params);
            let _ = (self.api.hip_free)(self.buf_batch_wots_ends);
            let _ = (self.api.hip_free)(self.buf_batch_leaves);
            let _ = (self.api.hip_host_free)(self.buf_batch_roots);
            let _ = (self.api.hip_host_free)(self.buf_batch_auths);
            let _ = (self.api.hip_stream_destroy)(self.stream);
            let _ = (self.api.hip_module_unload)(self.module);
        }
    }
}

impl RocmSlhEngine {
    pub fn new() -> Result<Self, String> {
        let api = HipApi::load()?;
        let module = api.compile_module(SHA2_HIP_SRC, "slh_sha2.hip")?;
        let fn_chains = api.get_fn(module, "wots_chains_1d_soa")?;
        let fn_tl = api.get_fn(module, "wots_tl_1d_soa")?;
        let fn_merkle = api.get_fn(module, "xmss_merkle_tg")?;
        let stream = api.create_stream()?;

        let max_leaves = 7 * 512usize;
        let buf_k = api.alloc_device_with_data(&SHA256_K)?;
        let buf_params = api.alloc_host(core::mem::size_of::<SlhGpuParams>())?;
        let buf_wots_ends = api.alloc_device(max_leaves * 35 * 16)?;
        let buf_xmss_leaves = api.alloc_device(max_leaves * 16)?;
        let buf_xmss_roots = api.alloc_host(24 * 16)?;
        let buf_xmss_auths = api.alloc_host(24 * 9 * 16)?;

        let buf_batch_params = api.alloc_host(MAX_BATCH_CHUNK * core::mem::size_of::<SlhGpuParams>())?;
        let buf_batch_wots_ends = api.alloc_device(MAX_BATCH_CHUNK * max_leaves * 35 * 16)?;
        let buf_batch_leaves = api.alloc_device(MAX_BATCH_CHUNK * max_leaves * 16)?;
        let buf_batch_roots = api.alloc_host(MAX_BATCH_CHUNK * 24 * 16)?;
        let buf_batch_auths = api.alloc_host(MAX_BATCH_CHUNK * 24 * 9 * 16)?;

        Ok(Self {
            lock: std::sync::Mutex::new(()),
            api,
            module,
            stream,
            fn_chains,
            fn_tl,
            fn_merkle,
            buf_k,
            buf_params,
            buf_wots_ends,
            buf_xmss_leaves,
            buf_xmss_roots,
            buf_xmss_auths,
            buf_batch_params,
            buf_batch_wots_ends,
            buf_batch_leaves,
            buf_batch_roots,
            buf_batch_auths,
        })
    }

    pub fn device_name(&self) -> String {
        format!("{} ({})", self.api.device_name, self.api.arch)
    }

    pub fn sign<P: Sha2Cat1Params>(
        &self,
        sk: &SlhSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cached_top: Option<&CachedTopTree<P>>,
    ) -> Vec<u8> {
        let _guard = self.lock.lock().unwrap();
        let opt = opt_rand.unwrap_or(sk.pk_seed);
        let r = prf_msg(&sk.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg::<34>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        }
        let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
            parse_digest_arrays::<P>(&digest_buf[..P::M]);

        let active_layers = if cached_top.is_some() { P::D - 1 } else { P::D };
        // On Strix Halo (40-CU GPU + 16-core Zen 5 CPU), split heavy 128s layers across BOTH!
        let default_cl = if active_layers >= 7 { 2 } else { 1 };
        let cpu_offload_layers = if P::XMSS_LEAVES == 512 && active_layers >= 4 && pool.num_threads() >= 16 {
            std::env::var("MACH205_ROCM_CPU_LAYERS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(default_cl)
                .min(active_layers.saturating_sub(1))
        } else {
            0
        };
        let gpu_layers = active_layers - cpu_offload_layers;

        if gpu_layers > 0 {
            let gpu_params = build_sha2_gpu_params::<P>(sk, gpu_layers, 1, layer_trees, layer_leaves);
            unsafe {
                ptr::write(self.buf_params as *mut SlhGpuParams, gpu_params);
            }
            let total_leaves = (gpu_layers * P::XMSS_LEAVES) as u32;
            let total_chains = total_leaves * 35;
            let mut a1 = [self.buf_params, self.buf_k, self.buf_wots_ends];
            let mut a2 = [self.buf_params, self.buf_k, self.buf_wots_ends, self.buf_xmss_leaves];
            let mut a3 = [
                self.buf_params,
                self.buf_k,
                self.buf_xmss_leaves,
                self.buf_xmss_roots,
                self.buf_xmss_auths,
            ];
            let tg_merkle = (P::XMSS_LEAVES / 2).clamp(32, 256) as u32;
            unsafe {
                self.api.launch_1d(self.fn_chains, total_chains.div_ceil(64), 64, self.stream, &mut a1);
                self.api.launch_1d(self.fn_tl, total_leaves.div_ceil(64), 64, self.stream, &mut a2);
                self.api.launch_1d(self.fn_merkle, gpu_layers as u32, tg_merkle, self.stream, &mut a3);
            }
        }

        // Concurrently on Zen 5 CPU: FORS trees + WOTS+ signing tables + offloaded XMSS layers!
        let mut fors_sks = [[0u32; 4]; 33];
        let mut fors_auths = [[0u32; 4]; 33 * 12];
        let mut fors_roots = [[0u32; 4]; 33];
        let mut wots_tables = [[[[0u32; 4]; 16]; LEN]; 24];
        let mut cpu_layer_leaves = [[0u32; 4]; 7 * 512];

        let m0_prf = adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf);
        let m0_tree = adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf);

        let fors_sks_p = SyncSlice(fors_sks.as_mut_ptr());
        let fors_auths_p = SyncSlice(fors_auths.as_mut_ptr());
        let fors_roots_p = SyncSlice(fors_roots.as_mut_ptr());
        let wots_tables_p = SyncSlice(wots_tables.as_mut_ptr());
        let cpu_leaves_p = SyncSlice(cpu_layer_leaves.as_mut_ptr());

        let offload_leaf_groups = cpu_offload_layers * (P::XMSS_LEAVES / 16);
        let gpu_wots_tasks = gpu_layers.saturating_sub(1) + usize::from(cached_top.is_some());
        let total_cpu_tasks = P::K + gpu_wots_tasks + offload_leaf_groups;

        pool.run_tasks(total_cpu_tasks, &|tid| {
            if tid < P::K {
                let t = tid;
                let (sk_val, auth, root) = sk.midstate.fors_tree_stack(
                    sk.sk_seed,
                    m0_prf,
                    m0_tree,
                    P::A,
                    (t as u32) << P::A,
                    fors_indices[t],
                );
                unsafe {
                    *fors_sks_p.ptr().add(t) = sk_val;
                    *fors_roots_p.ptr().add(t) = root;
                    let dst = fors_auths_p.ptr().add(t * P::A);
                    ptr::copy_nonoverlapping(auth.as_ptr(), dst, P::A);
                }
            } else if tid < P::K + offload_leaf_groups {
                let g = tid - P::K;
                let groups_per_layer = P::XMSS_LEAVES / 16;
                let off_i = g / groups_per_layer;
                let j = gpu_layers + off_i;
                let base_leaf = (g % groups_per_layer) * 16;
                let leaf_j = layer_leaves[j] as usize;
                let tree_j = layer_trees[j];
                let res = if leaf_j >= base_leaf && leaf_j < base_leaf + 16 {
                    let tbl = unsafe { &mut *wots_tables_p.ptr().add(j) };
                    sk.midstate.wots_pkgen_16leaves(
                        sk.sk_seed,
                        j as u8,
                        tree_j,
                        base_leaf as u32,
                        Some((leaf_j - base_leaf, tbl)),
                    )
                } else {
                    sk.midstate.wots_pkgen_16leaves(
                        sk.sk_seed,
                        j as u8,
                        tree_j,
                        base_leaf as u32,
                        None,
                    )
                };
                unsafe {
                    let dst = cpu_leaves_p.ptr().add(off_i * P::XMSS_LEAVES + base_leaf);
                    ptr::copy_nonoverlapping(res.as_ptr(), dst, 16);
                }
            } else {
                let wi = tid - P::K - offload_leaf_groups;
                let j = if wi < gpu_layers.saturating_sub(1) {
                    wi + 1
                } else {
                    P::D - 1
                };
                let tbl = sk.midstate.wots_chain_table(sk.sk_seed, j as u8, layer_trees[j], layer_leaves[j]);
                unsafe {
                    *wots_tables_p.ptr().add(j) = tbl;
                }
            }
        });

        let pk_fors = sk.midstate.hash_tl_nodes(
            adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots[..P::K],
        );
        let wots0 = if gpu_layers > 0 {
            Some(wots_sign_node(
                &sk.midstate,
                sk.sk_seed,
                pk_fors,
                0,
                layer_trees[0],
                layer_leaves[0],
            ))
        } else {
            None
        };

        // Reduce CPU-offloaded XMSS layers while GPU finishes its layers
        let mut cpu_roots = [[0u32; 4]; 24];
        let mut cpu_auths = [[0u32; 4]; 24 * 9];
        for off_i in 0..cpu_offload_layers {
            let j = gpu_layers + off_i;
            let m0_t = adrs_m0(j as u8, layer_trees[j], ADRS_TREE, 0);
            let lvl = &mut cpu_layer_leaves[off_i * P::XMSS_LEAVES..(off_i + 1) * P::XMSS_LEAVES];
            let mut width = P::XMSS_LEAVES;
            let mut idx = layer_leaves[j] as usize;
            for h in 1..=P::HP {
                cpu_auths[off_i * P::HP + (h - 1)] = lvl[idx ^ 1];
                let next_len = width >> 1;
                for p in 0..next_len {
                    lvl[p] = sk.midstate.hash_h(m0_t, h as u32, p as u32, lvl[2 * p], lvl[2 * p + 1]);
                }
                width = next_len;
                idx >>= 1;
            }
            cpu_roots[off_i] = lvl[0];
        }

        if gpu_layers > 0 {
            self.api.sync(self.stream);
        }

        let gpu_roots = unsafe { core::slice::from_raw_parts(self.buf_xmss_roots as *const [u32; 4], gpu_layers) };
        let gpu_auths = unsafe { core::slice::from_raw_parts(self.buf_xmss_auths as *const [u32; 4], gpu_layers * P::HP) };

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);
        for t in 0..P::K {
            sig.extend_from_slice(&node_to_bytes(fors_sks[t]));
            for k in 0..P::A {
                sig.extend_from_slice(&node_to_bytes(fors_auths[t * P::A + k]));
            }
        }

        let mut cur_msg = pk_fors;
        for j in 0..P::D {
            if j == 0 && gpu_layers > 0 {
                for n in wots0.unwrap() {
                    sig.extend_from_slice(&node_to_bytes(n));
                }
            } else {
                let lens = wots_lengths(cur_msg);
                for c in 0..LEN {
                    sig.extend_from_slice(&node_to_bytes(wots_tables[j][c][lens[c] as usize]));
                }
            }

            if j < gpu_layers {
                for k in 0..P::HP {
                    sig.extend_from_slice(&node_to_bytes(gpu_auths[j * P::HP + k]));
                }
                cur_msg = gpu_roots[j];
            } else if j < active_layers {
                let off_i = j - gpu_layers;
                for k in 0..P::HP {
                    sig.extend_from_slice(&node_to_bytes(cpu_auths[off_i * P::HP + k]));
                }
                cur_msg = cpu_roots[off_i];
            } else {
                let top = cached_top.unwrap();
                let auth = top.auth_path(layer_leaves[j]);
                for &a in &auth[..P::HP] {
                    sig.extend_from_slice(&node_to_bytes(a));
                }
                cur_msg = bytes_to_node(&sk.pk_root);
            }
        }
        debug_assert_eq!(sig.len(), P::SIG_LEN);
        sig
    }

    pub fn sign_cached<P: Sha2Cat1Params>(
        &self,
        sk: &SlhSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cache: &CachedHypertree<P>,
    ) -> Vec<u8> {
        let _guard = self.lock.lock().unwrap();
        let opt = opt_rand.unwrap_or(sk.pk_seed);
        let r = prf_msg(&sk.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg::<34>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        }
        let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
            parse_digest_arrays::<P>(&digest_buf[..P::M]);

        let cache_depth = cache.depth();
        let active_layers = P::D - cache_depth;
        if active_layers == 0 {
            return sk.sign_fast_pool_cached(pool, ctx, msg, Some(opt), cache);
        }
        let default_cl = if active_layers >= 7 { 2 } else { 1 };
        let cpu_offload_layers = if P::XMSS_LEAVES == 512 && active_layers >= 4 && pool.num_threads() >= 16 {
            std::env::var("MACH205_ROCM_CPU_LAYERS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(default_cl)
                .min(active_layers.saturating_sub(1))
        } else {
            0
        };
        let gpu_layers = active_layers - cpu_offload_layers;

        if gpu_layers > 0 {
            let gpu_params = build_sha2_gpu_params::<P>(sk, gpu_layers, 1, layer_trees, layer_leaves);
            unsafe { ptr::write(self.buf_params as *mut SlhGpuParams, gpu_params); }
            let total_leaves = (gpu_layers * P::XMSS_LEAVES) as u32;
            let total_chains = total_leaves * 35;
            let mut a1 = [self.buf_params, self.buf_k, self.buf_wots_ends];
            let mut a2 = [self.buf_params, self.buf_k, self.buf_wots_ends, self.buf_xmss_leaves];
            let mut a3 = [
                self.buf_params, self.buf_k, self.buf_xmss_leaves, self.buf_xmss_roots, self.buf_xmss_auths,
            ];
            let tg_merkle = (P::XMSS_LEAVES / 2).clamp(32, 256) as u32;
            unsafe {
                self.api.launch_1d(self.fn_chains, total_chains.div_ceil(64), 64, self.stream, &mut a1);
                self.api.launch_1d(self.fn_tl, total_leaves.div_ceil(64), 64, self.stream, &mut a2);
                self.api.launch_1d(self.fn_merkle, gpu_layers as u32, tg_merkle, self.stream, &mut a3);
            }
        }

        let mut fors_sks = [[0u32; 4]; 33];
        let mut fors_auths = [[0u32; 4]; 33 * 12];
        let mut fors_roots = [[0u32; 4]; 33];
        let mut wots_tables = [[[[0u32; 4]; 16]; LEN]; 24];
        let mut cached_wots_sigs = [[[0u32; 4]; LEN]; 24];
        let mut cpu_layer_leaves = [[0u32; 4]; 7 * 512];

        let m0_prf = adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf);
        let m0_tree = adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf);

        let fors_sks_p = SyncSlice(fors_sks.as_mut_ptr());
        let fors_auths_p = SyncSlice(fors_auths.as_mut_ptr());
        let fors_roots_p = SyncSlice(fors_roots.as_mut_ptr());
        let wots_tables_p = SyncSlice(wots_tables.as_mut_ptr());
        let cached_sigs_p = SyncSlice(cached_wots_sigs.as_mut_ptr());
        let cpu_leaves_p = SyncSlice(cpu_layer_leaves.as_mut_ptr());

        let offload_leaf_groups = cpu_offload_layers * (P::XMSS_LEAVES / 16);
        let gpu_wots_tasks = gpu_layers.saturating_sub(1);
        let total_cpu_tasks = P::K + offload_leaf_groups + gpu_wots_tasks + cache_depth;

        pool.run_tasks(total_cpu_tasks, &|tid| {
            if tid < P::K {
                let t = tid;
                let (sk_val, auth, root) = sk.midstate.fors_tree_stack(
                    sk.sk_seed, m0_prf, m0_tree, P::A, (t as u32) << P::A, fors_indices[t],
                );
                unsafe {
                    *fors_sks_p.ptr().add(t) = sk_val;
                    *fors_roots_p.ptr().add(t) = root;
                    let dst = fors_auths_p.ptr().add(t * P::A);
                    ptr::copy_nonoverlapping(auth.as_ptr(), dst, P::A);
                }
            } else if tid < P::K + offload_leaf_groups {
                let g = tid - P::K;
                let groups_per_layer = P::XMSS_LEAVES / 16;
                let off_i = g / groups_per_layer;
                let j = gpu_layers + off_i;
                let base_leaf = (g % groups_per_layer) * 16;
                let leaf_j = layer_leaves[j] as usize;
                let tree_j = layer_trees[j];
                let res = if leaf_j >= base_leaf && leaf_j < base_leaf + 16 {
                    let tbl = unsafe { &mut *wots_tables_p.ptr().add(j) };
                    sk.midstate.wots_pkgen_16leaves(sk.sk_seed, j as u8, tree_j, base_leaf as u32, Some((leaf_j - base_leaf, tbl)))
                } else {
                    sk.midstate.wots_pkgen_16leaves(sk.sk_seed, j as u8, tree_j, base_leaf as u32, None)
                };
                unsafe {
                    let dst = cpu_leaves_p.ptr().add(off_i * P::XMSS_LEAVES + base_leaf);
                    ptr::copy_nonoverlapping(res.as_ptr(), dst, 16);
                }
            } else if tid < P::K + offload_leaf_groups + gpu_wots_tasks {
                let j = (tid - P::K - offload_leaf_groups) + 1;
                let tbl = sk.midstate.wots_chain_table(sk.sk_seed, j as u8, layer_trees[j], layer_leaves[j]);
                unsafe { *wots_tables_p.ptr().add(j) = tbl; }
            } else {
                let ci = tid - P::K - offload_leaf_groups - gpu_wots_tasks;
                let j = active_layers + ci;
                if ci == 0 {
                    let tbl = sk.midstate.wots_chain_table(sk.sk_seed, j as u8, layer_trees[j], layer_leaves[j]);
                    unsafe { *wots_tables_p.ptr().add(j) = tbl; }
                } else {
                    let prev_root = cache.root(j - 1, layer_trees[j - 1]);
                    let w = wots_sign_node(&sk.midstate, sk.sk_seed, prev_root, j as u8, layer_trees[j], layer_leaves[j]);
                    unsafe { *cached_sigs_p.ptr().add(ci) = w; }
                }
            }
        });

        let pk_fors = sk.midstate.hash_tl_nodes(
            adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots[..P::K],
        );
        let wots0 = if gpu_layers > 0 {
            Some(wots_sign_node(&sk.midstate, sk.sk_seed, pk_fors, 0, layer_trees[0], layer_leaves[0]))
        } else {
            None
        };

        let mut cpu_roots = [[0u32; 4]; 24];
        let mut cpu_auths = [[0u32; 4]; 24 * 9];
        for off_i in 0..cpu_offload_layers {
            let j = gpu_layers + off_i;
            let m0_t = adrs_m0(j as u8, layer_trees[j], ADRS_TREE, 0);
            let lvl = &mut cpu_layer_leaves[off_i * P::XMSS_LEAVES..(off_i + 1) * P::XMSS_LEAVES];
            let mut width = P::XMSS_LEAVES;
            let mut idx = layer_leaves[j] as usize;
            for h in 1..=P::HP {
                cpu_auths[off_i * P::HP + (h - 1)] = lvl[idx ^ 1];
                let next_len = width >> 1;
                for p in 0..next_len {
                    lvl[p] = sk.midstate.hash_h(m0_t, h as u32, p as u32, lvl[2 * p], lvl[2 * p + 1]);
                }
                width = next_len;
                idx >>= 1;
            }
            cpu_roots[off_i] = lvl[0];
        }

        if gpu_layers > 0 {
            self.api.sync(self.stream);
        }

        let gpu_roots = unsafe { core::slice::from_raw_parts(self.buf_xmss_roots as *const [u32; 4], gpu_layers) };
        let gpu_auths = unsafe { core::slice::from_raw_parts(self.buf_xmss_auths as *const [u32; 4], gpu_layers * P::HP) };

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);
        for t in 0..P::K {
            sig.extend_from_slice(&node_to_bytes(fors_sks[t]));
            for k in 0..P::A {
                sig.extend_from_slice(&node_to_bytes(fors_auths[t * P::A + k]));
            }
        }
        let mut cur_msg = pk_fors;
        for j in 0..P::D {
            if j == 0 && gpu_layers > 0 {
                for n in wots0.unwrap() {
                    sig.extend_from_slice(&node_to_bytes(n));
                }
            } else if j <= active_layers {
                let lens = wots_lengths(cur_msg);
                for c in 0..LEN {
                    sig.extend_from_slice(&node_to_bytes(wots_tables[j][c][lens[c] as usize]));
                }
            } else {
                let ci = j - active_layers;
                for n in cached_wots_sigs[ci] {
                    sig.extend_from_slice(&node_to_bytes(n));
                }
            }

            if j < gpu_layers {
                for k in 0..P::HP {
                    sig.extend_from_slice(&node_to_bytes(gpu_auths[j * P::HP + k]));
                }
                cur_msg = gpu_roots[j];
            } else if j < active_layers {
                let off_i = j - gpu_layers;
                for k in 0..P::HP {
                    sig.extend_from_slice(&node_to_bytes(cpu_auths[off_i * P::HP + k]));
                }
                cur_msg = cpu_roots[off_i];
            } else {
                cache.write_auth_path(j, layer_trees[j], layer_leaves[j], &mut sig);
                cur_msg = cache.root(j, layer_trees[j]);
            }
        }
        debug_assert_eq!(sig.len(), P::SIG_LEN);
        sig
    }

    pub fn sign_batch<P: Sha2Cat1Params>(
        &self,
        sk: &SlhSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msgs: &[&[u8]],
        cached_top: Option<&CachedTopTree<P>>,
    ) -> Vec<Vec<u8>> {
        let _guard = self.lock.lock().unwrap();
        let mut all_sigs = Vec::with_capacity(msgs.len());
        let base_active = if cached_top.is_some() { P::D - 1 } else { P::D };

        for chunk in msgs.chunks(MAX_BATCH_CHUNK) {
            let b = chunk.len();
            // Stateless top-tree deduplication: all `b` signatures under the same `sk` share
            // the exact same top XMSS tree (`layer = D - 1, tree = 0`). Building it once inside
            // this timed call eliminates `b - 1` duplicate 512-leaf tree builds with zero persistent state!
            let dedup_top = cached_top.is_none() && b >= 2 && P::XMSS_LEAVES == 512;
            let effective_active = if dedup_top { P::D - 1 } else { base_active };
            let cpu_offload_layers = if P::XMSS_LEAVES == 512 && effective_active >= 4 && pool.num_threads() >= 12 {
                let default_cl = if effective_active >= 6 { 2 } else { 1 };
                std::env::var("MACH205_ROCM_BATCH_CPU_LAYERS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(default_cl)
                    .min(effective_active.saturating_sub(1))
            } else {
                0
            };
            let gpu_layers = effective_active - cpu_offload_layers;

            let mut rs = Vec::with_capacity(b);
            let mut parsed = Vec::with_capacity(b);
            let params_dst = self.buf_batch_params as *mut SlhGpuParams;

            for (bi, &msg) in chunk.iter().enumerate() {
                let r = prf_msg(&sk.sk_prf, &sk.pk_seed, ctx, msg);
                let mut digest_buf = [0u8; 34];
                if P::M == 30 {
                    digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
                } else {
                    digest_buf.copy_from_slice(&h_msg::<34>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
                }
                let p_arr = parse_digest_arrays::<P>(&digest_buf[..P::M]);
                if gpu_layers > 0 {
                    let gp = build_sha2_gpu_params::<P>(sk, gpu_layers, b, p_arr.3, p_arr.4);
                    unsafe { ptr::write(params_dst.add(bi), gp); }
                }
                rs.push(r);
                parsed.push(p_arr);
            }

            if gpu_layers > 0 {
                let per_sig_leaves = (gpu_layers * P::XMSS_LEAVES) as u32;
                let total_leaves = (b as u32) * per_sig_leaves;
                let total_chains = total_leaves * 35;
                let mut a1 = [self.buf_batch_params, self.buf_k, self.buf_batch_wots_ends];
                let mut a2 = [self.buf_batch_params, self.buf_k, self.buf_batch_wots_ends, self.buf_batch_leaves];
                let mut a3 = [
                    self.buf_batch_params, self.buf_k, self.buf_batch_leaves, self.buf_batch_roots, self.buf_batch_auths,
                ];
                let tg_merkle = (P::XMSS_LEAVES / 2).clamp(32, 256) as u32;
                unsafe {
                    self.api.launch_1d(self.fn_chains, total_chains.div_ceil(64), 64, self.stream, &mut a1);
                    self.api.launch_1d(self.fn_tl, total_leaves.div_ceil(64), 64, self.stream, &mut a2);
                    self.api.launch_1d(self.fn_merkle, (b * gpu_layers) as u32, tg_merkle, self.stream, &mut a3);
                }
            }

            let mut fors_sks = vec![[0u32; 4]; b * P::K];
            let mut fors_auths = vec![[0u32; 4]; b * P::K * P::A];
            let mut fors_roots = vec![[0u32; 4]; b * P::K];
            let mut wots_tables = vec![[[[0u32; 4]; 16]; LEN]; b * P::D];
            let mut cpu_leaves = vec![[0u32; 4]; b * cpu_offload_layers * P::XMSS_LEAVES];
            let mut shared_top_leaves = if dedup_top { vec![[0u32; 4]; P::XMSS_LEAVES] } else { Vec::new() };

            let fors_sks_p = SyncSlice(fors_sks.as_mut_ptr());
            let fors_auths_p = SyncSlice(fors_auths.as_mut_ptr());
            let fors_roots_p = SyncSlice(fors_roots.as_mut_ptr());
            let wots_tables_p = SyncSlice(wots_tables.as_mut_ptr());
            let cpu_leaves_p = SyncSlice(cpu_leaves.as_mut_ptr());
            let top_leaves_p = SyncSlice(shared_top_leaves.as_mut_ptr());

            let groups_per_layer = P::XMSS_LEAVES / 16;
            let total_fors = b * P::K;
            let total_offload_groups = b * cpu_offload_layers * groups_per_layer;
            let top_groups = if dedup_top { groups_per_layer } else { 0 };
            // WOTS chain tables needed for GPU layers 1..gpu_layers plus layer D-1 (when cached/deduped)
            let wots_layers_per_sig = gpu_layers.saturating_sub(1) + usize::from(effective_active < P::D);
            let total_wots = b * wots_layers_per_sig;

            pool.run_tasks(total_fors + total_offload_groups + top_groups + total_wots, &|tid| {
                if tid < total_fors {
                    let bi = tid / P::K;
                    let t = tid % P::K;
                    let (idx_tree, idx_leaf, ref fors_indices, _, _) = parsed[bi];
                    let m0_prf = adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf);
                    let m0_tree = adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf);
                    let (sk_val, auth, root) = sk.midstate.fors_tree_stack(
                        sk.sk_seed, m0_prf, m0_tree, P::A, (t as u32) << P::A, fors_indices[t],
                    );
                    unsafe {
                        *fors_sks_p.ptr().add(bi * P::K + t) = sk_val;
                        *fors_roots_p.ptr().add(bi * P::K + t) = root;
                        let dst = fors_auths_p.ptr().add((bi * P::K + t) * P::A);
                        ptr::copy_nonoverlapping(auth.as_ptr(), dst, P::A);
                    }
                } else if tid < total_fors + total_offload_groups {
                    let og = tid - total_fors;
                    let tree_idx = og / groups_per_layer;
                    let base_leaf = (og % groups_per_layer) * 16;
                    let bi = tree_idx / cpu_offload_layers;
                    let off_i = tree_idx % cpu_offload_layers;
                    let j = gpu_layers + off_i;
                    let (_, _, _, ref lt, ref ll) = parsed[bi];
                    let leaf_j = ll[j] as usize;
                    let res = if leaf_j >= base_leaf && leaf_j < base_leaf + 16 {
                        let tbl = unsafe { &mut *wots_tables_p.ptr().add(bi * P::D + j) };
                        sk.midstate.wots_pkgen_16leaves(sk.sk_seed, j as u8, lt[j], base_leaf as u32, Some((leaf_j - base_leaf, tbl)))
                    } else {
                        sk.midstate.wots_pkgen_16leaves(sk.sk_seed, j as u8, lt[j], base_leaf as u32, None)
                    };
                    unsafe {
                        let dst = cpu_leaves_p.ptr().add((bi * cpu_offload_layers + off_i) * P::XMSS_LEAVES + base_leaf);
                        ptr::copy_nonoverlapping(res.as_ptr(), dst, 16);
                    }
                } else if tid < total_fors + total_offload_groups + top_groups {
                    let g = tid - total_fors - total_offload_groups;
                    let base_leaf = g * 16;
                    let res = sk.midstate.wots_pkgen_16leaves(sk.sk_seed, (P::D - 1) as u8, 0, base_leaf as u32, None);
                    unsafe {
                        let dst = top_leaves_p.ptr().add(base_leaf);
                        ptr::copy_nonoverlapping(res.as_ptr(), dst, 16);
                    }
                } else {
                    let wi = tid - total_fors - total_offload_groups - top_groups;
                    let bi = wi / wots_layers_per_sig;
                    let wl = wi % wots_layers_per_sig;
                    let j = if wl < gpu_layers.saturating_sub(1) { wl + 1 } else { P::D - 1 };
                    let (_, _, _, ref lt, ref ll) = parsed[bi];
                    let tbl = sk.midstate.wots_chain_table(sk.sk_seed, j as u8, lt[j], ll[j]);
                    unsafe { *wots_tables_p.ptr().add(bi * P::D + j) = tbl; }
                }
            });

            // Reduce CPU-offloaded XMSS trees + shared top tree + FORS roots / WOTS0 in parallel!
            let mut cpu_roots = vec![[0u32; 4]; b * cpu_offload_layers];
            let mut cpu_auths = vec![[0u32; 4]; b * cpu_offload_layers * P::HP];
            let mut pk_fors_arr = vec![[0u32; 4]; b];
            let mut wots0_arr = vec![[[0u32; 4]; LEN]; b];
            let mut shared_top_levels: Vec<Vec<[u32; 4]>> = Vec::new();
            if dedup_top {
                let m0_top = adrs_m0((P::D - 1) as u8, 0, ADRS_TREE, 0);
                let mut cur = shared_top_leaves;
                for h in 1..=P::HP {
                    let next_len = cur.len() / 2;
                    let mut next = vec![[0u32; 4]; next_len];
                    for p in 0..next_len {
                        next[p] = sk.midstate.hash_h(m0_top, h as u32, p as u32, cur[2 * p], cur[2 * p + 1]);
                    }
                    shared_top_levels.push(cur);
                    cur = next;
                }
            }

            let cpu_roots_p = SyncSlice(cpu_roots.as_mut_ptr());
            let cpu_auths_p = SyncSlice(cpu_auths.as_mut_ptr());
            let pk_fors_p = SyncSlice(pk_fors_arr.as_mut_ptr());
            let wots0_p = SyncSlice(wots0_arr.as_mut_ptr());
            let total_cpu_trees = b * cpu_offload_layers;
            pool.run_tasks(b + total_cpu_trees, &|tid| {
                if tid < b {
                    let bi = tid;
                    let (idx_tree, idx_leaf, _, ref lt, ref ll) = parsed[bi];
                    let pk_f = sk.midstate.hash_tl_nodes(
                        adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
                        &fors_roots[bi * P::K..(bi + 1) * P::K],
                    );
                    let w0 = wots_sign_node(&sk.midstate, sk.sk_seed, pk_f, 0, lt[0], ll[0]);
                    unsafe {
                        *pk_fors_p.ptr().add(bi) = pk_f;
                        *wots0_p.ptr().add(bi) = w0;
                    }
                } else {
                    let t = tid - b;
                    let bi = t / cpu_offload_layers;
                    let off_i = t % cpu_offload_layers;
                    let j = gpu_layers + off_i;
                    let (_, _, _, ref lt, ref ll) = parsed[bi];
                    let m0_t = adrs_m0(j as u8, lt[j], ADRS_TREE, 0);
                    let start = t * P::XMSS_LEAVES;
                    let mut lvl = cpu_leaves[start..start + P::XMSS_LEAVES].to_vec();
                    let mut idx = ll[j] as usize;
                    for h in 1..=P::HP {
                        unsafe { *cpu_auths_p.ptr().add(t * P::HP + (h - 1)) = lvl[idx ^ 1]; }
                        let next_len = lvl.len() / 2;
                        let mut next = vec![[0u32; 4]; next_len];
                        for p in 0..next_len {
                            next[p] = sk.midstate.hash_h(m0_t, h as u32, p as u32, lvl[2 * p], lvl[2 * p + 1]);
                        }
                        lvl = next;
                        idx >>= 1;
                    }
                    unsafe { *cpu_roots_p.ptr().add(t) = lvl[0]; }
                }
            });

            if gpu_layers > 0 {
                self.api.sync(self.stream);
            }

            let gpu_roots = unsafe { core::slice::from_raw_parts(self.buf_batch_roots as *const [u32; 4], b * gpu_layers) };
            let gpu_auths = unsafe { core::slice::from_raw_parts(self.buf_batch_auths as *const [u32; 4], b * gpu_layers * P::HP) };

            for bi in 0..b {
                let (_, _, _, _, ref ll) = parsed[bi];
                let mut sig = Vec::with_capacity(P::SIG_LEN);
                sig.extend_from_slice(&rs[bi]);
                for t in 0..P::K {
                    sig.extend_from_slice(&node_to_bytes(fors_sks[bi * P::K + t]));
                    for k in 0..P::A {
                        sig.extend_from_slice(&node_to_bytes(fors_auths[(bi * P::K + t) * P::A + k]));
                    }
                }
                let mut cur_msg = pk_fors_arr[bi];
                for j in 0..P::D {
                    if j == 0 && gpu_layers > 0 {
                        for n in wots0_arr[bi] {
                            sig.extend_from_slice(&node_to_bytes(n));
                        }
                    } else {
                        let lens = wots_lengths(cur_msg);
                        let tbl = &wots_tables[bi * P::D + j];
                        for c in 0..LEN {
                            sig.extend_from_slice(&node_to_bytes(tbl[c][lens[c] as usize]));
                        }
                    }
                    if j < gpu_layers {
                        let abase = (bi * gpu_layers + j) * P::HP;
                        for k in 0..P::HP {
                            sig.extend_from_slice(&node_to_bytes(gpu_auths[abase + k]));
                        }
                        cur_msg = gpu_roots[bi * gpu_layers + j];
                    } else if j < effective_active {
                        let t = bi * cpu_offload_layers + (j - gpu_layers);
                        for k in 0..P::HP {
                            sig.extend_from_slice(&node_to_bytes(cpu_auths[t * P::HP + k]));
                        }
                        cur_msg = cpu_roots[t];
                    } else if let Some(top) = cached_top {
                        let auth = top.auth_path(ll[j]);
                        for &a in &auth[..P::HP] {
                            sig.extend_from_slice(&node_to_bytes(a));
                        }
                        cur_msg = bytes_to_node(&sk.pk_root);
                    } else {
                        let mut idx = ll[j] as usize;
                        for lvl in &shared_top_levels[..P::HP] {
                            sig.extend_from_slice(&node_to_bytes(lvl[idx ^ 1]));
                            idx >>= 1;
                        }
                        cur_msg = bytes_to_node(&sk.pk_root);
                    }
                }
                debug_assert_eq!(sig.len(), P::SIG_LEN);
                all_sigs.push(sig);
            }
        }
        all_sigs
    }
}

// ============================================================================
// 2. RocmShakeEngine (SLH-DSA-SHAKE-128{s,f} Hybrid GPU + CPU Signer)
// ============================================================================

pub struct RocmShakeEngine {
    lock: std::sync::Mutex<()>,
    api: HipApi,
    module: HipModule,
    stream: HipStream,
    fn_chains: HipFunction,
    fn_tl: HipFunction,
    fn_merkle: HipFunction,
    buf_rc: *mut c_void,
    buf_params: *mut c_void,
    buf_wots_ends: *mut c_void,
    buf_xmss_leaves: *mut c_void,
    buf_xmss_roots: *mut c_void,
    buf_xmss_auths: *mut c_void,
    buf_batch_params: *mut c_void,
    buf_batch_wots_ends: *mut c_void,
    buf_batch_leaves: *mut c_void,
    buf_batch_roots: *mut c_void,
    buf_batch_auths: *mut c_void,
}

unsafe impl Send for RocmShakeEngine {}
unsafe impl Sync for RocmShakeEngine {}

impl Drop for RocmShakeEngine {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.hip_stream_sync)(self.stream);
            let _ = (self.api.hip_free)(self.buf_rc);
            let _ = (self.api.hip_host_free)(self.buf_params);
            let _ = (self.api.hip_free)(self.buf_wots_ends);
            let _ = (self.api.hip_host_free)(self.buf_xmss_leaves);
            let _ = (self.api.hip_host_free)(self.buf_xmss_roots);
            let _ = (self.api.hip_host_free)(self.buf_xmss_auths);
            let _ = (self.api.hip_host_free)(self.buf_batch_params);
            let _ = (self.api.hip_free)(self.buf_batch_wots_ends);
            let _ = (self.api.hip_free)(self.buf_batch_leaves);
            let _ = (self.api.hip_host_free)(self.buf_batch_roots);
            let _ = (self.api.hip_host_free)(self.buf_batch_auths);
            let _ = (self.api.hip_stream_destroy)(self.stream);
            let _ = (self.api.hip_module_unload)(self.module);
        }
    }
}

impl RocmShakeEngine {
    pub fn new() -> Result<Self, String> {
        let api = HipApi::load()?;
        let module = api.compile_module(SHAKE_HIP_SRC, "slh_shake.hip")?;
        let fn_chains = api.get_fn(module, "shake_wots_chains_1d_soa")?;
        let fn_tl = api.get_fn(module, "shake_wots_tl_1d_soa")?;
        let fn_merkle = api.get_fn(module, "shake_xmss_merkle_tg")?;
        let stream = api.create_stream()?;

        let max_leaves = 7 * 512usize;
        let buf_rc = api.alloc_device_with_data(&KECCAK_RC)?;
        let buf_params = api.alloc_host(core::mem::size_of::<ShakeGpuParams>())?;
        let buf_wots_ends = api.alloc_device(max_leaves * 35 * 16)?;
        let buf_xmss_leaves = api.alloc_host(max_leaves * 16)?;
        let buf_xmss_roots = api.alloc_host(24 * 16)?;
        let buf_xmss_auths = api.alloc_host(24 * 9 * 16)?;

        let buf_batch_params = api.alloc_host(MAX_BATCH_CHUNK * core::mem::size_of::<ShakeGpuParams>())?;
        let buf_batch_wots_ends = api.alloc_device(MAX_BATCH_CHUNK * max_leaves * 35 * 16)?;
        let buf_batch_leaves = api.alloc_device(MAX_BATCH_CHUNK * max_leaves * 16)?;
        let buf_batch_roots = api.alloc_host(MAX_BATCH_CHUNK * 24 * 16)?;
        let buf_batch_auths = api.alloc_host(MAX_BATCH_CHUNK * 24 * 9 * 16)?;

        Ok(Self {
            lock: std::sync::Mutex::new(()),
            api,
            module,
            stream,
            fn_chains,
            fn_tl,
            fn_merkle,
            buf_rc,
            buf_params,
            buf_wots_ends,
            buf_xmss_leaves,
            buf_xmss_roots,
            buf_xmss_auths,
            buf_batch_params,
            buf_batch_wots_ends,
            buf_batch_leaves,
            buf_batch_roots,
            buf_batch_auths,
        })
    }

    pub fn device_name(&self) -> String {
        format!("{} ({})", self.api.device_name, self.api.arch)
    }

    pub fn sign<P: Sha2Cat1Params>(
        &self,
        sk: &ShakeSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cache: Option<&CachedHypertreeShake<P>>,
    ) -> Vec<u8> {
        let mut sig = vec![0u8; P::SIG_LEN];
        let written = self.sign_into(sk, pool, ctx, msg, opt_rand, cache, &mut sig);
        debug_assert_eq!(written, P::SIG_LEN);
        sig
    }

    /// Zero-allocation FIPS 205 `SLH-DSA-SHAKE-128{s,f}` signer writing directly into `out[..P::SIG_LEN]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sign_into<P: Sha2Cat1Params>(
        &self,
        sk: &ShakeSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cache: Option<&CachedHypertreeShake<P>>,
        out: &mut [u8],
    ) -> usize {
        assert!(out.len() >= P::SIG_LEN, "output slice too small for signature");
        let _guard = self.lock.lock().unwrap();
        let opt = opt_rand.unwrap_or(sk.pk_seed);
        let r = prf_msg_shake(&sk.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg_shake::<30>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        }
        let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
            parse_digest_arrays::<P>(&digest_buf[..P::M]);

        let cache_depth = cache.map(|c| c.depth()).unwrap_or(0);
        let active_layers = P::D - cache_depth;
        if active_layers == 0 {
            let sig = sk.sign_fast_pool(pool, ctx, msg, Some(opt), cache);
            out[..P::SIG_LEN].copy_from_slice(&sig);
            return P::SIG_LEN;
        }

        // Fractional sub-layer GPU + Zen 5 CPU leaf split for 128s (multiples of 8 leaves).
        let total_active_leaves = active_layers * P::XMSS_LEAVES;
        let gpu_total_leaves = if P::XMSS_LEAVES == 512 && active_layers >= 4 && pool.num_threads() >= 12 {
            let default_gpu_leaves = if let Ok(v) = std::env::var("MACH205_ROCM_SHAKE_GPU_LEAVES")
                && let Ok(n) = v.parse::<usize>()
            {
                (n / 8) * 8
            } else if let Ok(v) = std::env::var("MACH205_ROCM_SHAKE_CPU_LAYERS")
                && let Ok(cl) = v.parse::<usize>()
            {
                active_layers.saturating_sub(cl.min(active_layers.saturating_sub(1))) * P::XMSS_LEAVES
            } else if active_layers >= 7 {
                // Stateless (7L = 3584 leaves): 4.5 GPU layers (2304), 2.5 CPU layers (1280) + FORS
                4 * 512 + 256
            } else if active_layers == 6 {
                // +top (6L = 3072 leaves): 4.0 GPU layers (2048), 2.0 CPU layers (1024) + FORS
                4 * 512
            } else if active_layers == 5 {
                // +d2 (5L = 2560 leaves): 3.5 GPU layers (1792), 1.5 CPU layers (768) + FORS
                3 * 512 + 256
            } else {
                // +d3 (4L = 2048 leaves): 2.5-3.0 GPU layers (1536), 1.0 CPU layer (512) + FORS
                3 * 512
            };
            default_gpu_leaves.min(total_active_leaves)
        } else {
            total_active_leaves
        };
        let gpu_full_layers = gpu_total_leaves / P::XMSS_LEAVES;
        let split_leaves = gpu_total_leaves % P::XMSS_LEAVES;
        let has_split = split_leaves > 0;
        let cpu_total_leaves = total_active_leaves - gpu_total_leaves;
        let cpu_leaf_groups = cpu_total_leaves / 8;
        let cpu_layer_count = active_layers - gpu_full_layers;
        let split_half_merkle = has_split && split_leaves == P::XMSS_LEAVES / 2 && P::XMSS_LEAVES == 512;

        if gpu_total_leaves > 0 {
            let gp = ShakeGpuParams {
                pk_seed: sk.ctx.pk_seed,
                sk_seed: sk.sk_seed,
                xmss_leaves: P::XMSS_LEAVES as u32,
                active_layers: gpu_full_layers as u32,
                hp: P::HP as u32,
                batch_size: 1,
                layer_trees,
                layer_leaves,
                rc_bi: KECCAK_RC_BI,
                pk_seed_bi: [to_bi_u64(sk.ctx.pk_seed[0]), to_bi_u64(sk.ctx.pk_seed[1])],
                sk_seed_bi: [to_bi_u64(sk.sk_seed[0]), to_bi_u64(sk.sk_seed[1])],
                gpu_total_leaves: gpu_total_leaves as u32,
                split_half_merkle: u32::from(split_half_merkle),
            };
            unsafe { ptr::write(self.buf_params as *mut ShakeGpuParams, gp); }
            let total_leaves = gpu_total_leaves as u32;
            let total_chains = total_leaves * 35;
            let mut a1 = [self.buf_params, self.buf_rc, self.buf_wots_ends];
            let mut a2 = [self.buf_params, self.buf_rc, self.buf_wots_ends, self.buf_xmss_leaves];
            let mut a3 = [
                self.buf_params, self.buf_rc, self.buf_xmss_leaves, self.buf_xmss_roots, self.buf_xmss_auths,
            ];
            let tg_merkle = (P::XMSS_LEAVES / 2).clamp(32, 256) as u32;
            let merkle_blocks = gpu_full_layers + usize::from(split_half_merkle);
            unsafe {
                self.api.launch_1d(self.fn_chains, total_chains.div_ceil(64), 64, self.stream, &mut a1);
                self.api.launch_1d(self.fn_tl, total_leaves.div_ceil(64), 64, self.stream, &mut a2);
                if merkle_blocks > 0 {
                    self.api.launch_1d(self.fn_merkle, merkle_blocks as u32, tg_merkle, self.stream, &mut a3);
                }
            }
        }

        // Stack-allocated zero-malloc scratch buffers!
        let mut fors_sks = [[0u64; 2]; 33];
        let mut fors_auths = [[0u64; 2]; 33 * 12];
        let mut fors_roots = [[0u64; 2]; 33];
        let mut fors_subroots = [[0u64; 2]; 14 * 8];
        let mut wots_tables = [[[[0u64; 2]; 16]; LEN]; 24];
        let mut cached_wots_sigs = [[[0u64; 2]; LEN]; 24];
        let mut cpu_layer_leaves = [[0u64; 2]; 7 * 512];

        let ap = shake_adrs_lanes(0, idx_tree, ADRS_FORS_PRF, idx_leaf, 0, 0);
        let at = shake_adrs_lanes(0, idx_tree, ADRS_FORS_TREE, idx_leaf, 0, 0);

        let fors_sks_p = SyncSlice(fors_sks.as_mut_ptr());
        let fors_auths_p = SyncSlice(fors_auths.as_mut_ptr());
        let fors_roots_p = SyncSlice(fors_roots.as_mut_ptr());
        let fors_subroots_p = SyncSlice(fors_subroots.as_mut_ptr());
        let wots_tables_p = SyncSlice(wots_tables.as_mut_ptr());
        let cached_sigs_p = SyncSlice(cached_wots_sigs.as_mut_ptr());
        let cpu_leaves_p = SyncSlice(cpu_layer_leaves.as_mut_ptr());

        // Split 128s FORS (height 12, 14 trees) into 112 height-9 subtrees for balanced multi-core execution!
        let fine_fors = P::A == 12 && P::K == 14;
        let fors_tasks = if fine_fors { P::K * 8 } else { P::K };

        // Layers whose signing leaf was computed on GPU (excluding layer 0, which uses wots_sign_fast)
        // need a CPU WOTS+ table.
        let split_target_on_gpu = has_split
            && gpu_full_layers > 0
            && (layer_leaves[gpu_full_layers] as usize) < split_leaves;
        let gpu_wots_tasks = gpu_full_layers.saturating_sub(1) + usize::from(split_target_on_gpu);
        let total_cpu_tasks = fors_tasks + cpu_leaf_groups + gpu_wots_tasks + cache_depth;

        // LPT scheduling: longest tasks (93 us WOTS+ 8-leaf groups) FIRST, then 35 us FORS subtrees,
        // then 13 us WOTS+ chain tables LAST to eliminate tail stragglers!
        pool.run_tasks(total_cpu_tasks, &|tid| {
            if tid < cpu_leaf_groups {
                let g = tid;
                let global_leaf = gpu_total_leaves + g * 8;
                let j = global_leaf / P::XMSS_LEAVES;
                let base_leaf = global_leaf % P::XMSS_LEAVES;
                let off_i = j - gpu_full_layers;
                let leaf_j = layer_leaves[j] as usize;
                let tree_j = layer_trees[j];
                let res = if leaf_j >= base_leaf && leaf_j < base_leaf + 8 {
                    let tbl = unsafe { &mut *wots_tables_p.ptr().add(j) };
                    sk.ctx.wots_pkgen_8leaves(
                        sk.sk_seed,
                        j as u8,
                        tree_j,
                        base_leaf as u32,
                        Some((leaf_j - base_leaf, tbl)),
                    )
                } else {
                    sk.ctx.wots_pkgen_8leaves(sk.sk_seed, j as u8, tree_j, base_leaf as u32, None)
                };
                unsafe {
                    let dst = cpu_leaves_p.ptr().add(off_i * P::XMSS_LEAVES + base_leaf);
                    ptr::copy_nonoverlapping(res.as_ptr(), dst, 8);
                }
            } else if tid < cpu_leaf_groups + fors_tasks {
                let ftid = tid - cpu_leaf_groups;
                if fine_fors {
                    let t = ftid / 8;
                    let s = ftid % 8;
                    let fi = fors_indices[t];
                    let target_sub = (fi >> 9) as usize;
                    let sub_base = ((t as u32) << 12) + ((s as u32) << 9);
                    let local_t = if s == target_sub { fi & 511 } else { 0 };
                    let (sk_val, sub_auth, root) = sk.ctx.fors_tree_stack(
                        sk.sk_seed,
                        [ap[0], ap[1], ap[2]],
                        [at[0], at[1], at[2]],
                        9,
                        sub_base,
                        local_t,
                    );
                    unsafe {
                        *fors_subroots_p.ptr().add(t * 8 + s) = root;
                        if s == target_sub {
                            *fors_sks_p.ptr().add(t) = sk_val;
                            let dst = fors_auths_p.ptr().add(t * 12);
                            ptr::copy_nonoverlapping(sub_auth.as_ptr(), dst, 9);
                        }
                    }
                } else {
                    let t = ftid;
                    let (sk_val, auth, root) = sk.ctx.fors_tree_stack(
                        sk.sk_seed,
                        [ap[0], ap[1], ap[2]],
                        [at[0], at[1], at[2]],
                        P::A,
                        (t as u32) << P::A,
                        fors_indices[t],
                    );
                    unsafe {
                        *fors_sks_p.ptr().add(t) = sk_val;
                        *fors_roots_p.ptr().add(t) = root;
                        let dst = fors_auths_p.ptr().add(t * P::A);
                        ptr::copy_nonoverlapping(auth.as_ptr(), dst, P::A);
                    }
                }
            } else if tid < cpu_leaf_groups + fors_tasks + gpu_wots_tasks {
                let j = (tid - cpu_leaf_groups - fors_tasks) + 1;
                let tbl = sk.ctx.wots_chain_table(sk.sk_seed, j as u8, layer_trees[j], layer_leaves[j]);
                unsafe { *wots_tables_p.ptr().add(j) = tbl; }
            } else {
                let ci = tid - cpu_leaf_groups - fors_tasks - gpu_wots_tasks;
                let j = active_layers + ci;
                if ci == 0 {
                    let tbl = sk.ctx.wots_chain_table(sk.sk_seed, j as u8, layer_trees[j], layer_leaves[j]);
                    unsafe { *wots_tables_p.ptr().add(j) = tbl; }
                } else {
                    let c_ref = cache.unwrap();
                    let prev_root = c_ref.root(j - 1, layer_trees[j - 1]);
                    let lens = wots_lengths_shake(prev_root);
                    let w = sk.ctx.wots_sign_fast(sk.sk_seed, &lens, j as u8, layer_trees[j], layer_leaves[j]);
                    unsafe { *cached_sigs_p.ptr().add(ci) = w; }
                }
            }
        });

        // 8-way AVX-512 merge of top 3 FORS levels (~2.2 us vs ~22 us scalar).
        if fine_fors {
            let at02 = [at[0], at[1], at[2]];
            sk.ctx.fors_merge_top3_14(
                at02,
                &fors_indices[..14],
                &fors_subroots,
                &mut fors_auths[..14 * 12],
                &mut fors_roots[..14],
            );
        }

        let pk_fors = sk.ctx.hash_tl_nodes(
            shake_adrs_lanes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots[..P::K],
        );
        let use_wots0_fast = (layer_leaves[0] as usize) < gpu_total_leaves;
        let wots0 = if use_wots0_fast {
            let lens0 = wots_lengths_shake(pk_fors);
            Some(sk.ctx.wots_sign_fast(sk.sk_seed, &lens0, 0, layer_trees[0], layer_leaves[0]))
        } else {
            None
        };

        // Reduce FULL CPU layers (and upper half of half-split layer!) BEFORE GPU sync!
        let mut cpu_roots = [[0u64; 2]; 24];
        let mut cpu_auths = [[0u64; 2]; 24 * 9];
        let mut upper_half_root = [0u64; 2];
        if split_half_merkle {
            let j = gpu_full_layers;
            let at_l = shake_adrs_lanes(j as u8, layer_trees[j], ADRS_TREE, 0, 0, 0);
            let adrs02 = [at_l[0], at_l[1], at_l[2]];
            let half = P::XMSS_LEAVES / 2;
            let target_j = layer_leaves[j] as usize;
            let target_upper = if target_j >= half { Some(target_j - half) } else { None };
            upper_half_root = sk.ctx.xmss_merkle_subtree_inplace(
                adrs02,
                P::HP - 1,
                half as u32,
                target_upper,
                &mut cpu_layer_leaves[half..P::XMSS_LEAVES],
                &mut cpu_auths[..P::HP - 1],
            );
        }
        let first_full_cpu = usize::from(has_split);
        for off_i in first_full_cpu..cpu_layer_count {
            let j = gpu_full_layers + off_i;
            let at_l = shake_adrs_lanes(j as u8, layer_trees[j], ADRS_TREE, 0, 0, 0);
            let adrs02 = [at_l[0], at_l[1], at_l[2]];
            let leaf_slice = &mut cpu_layer_leaves[off_i * P::XMSS_LEAVES..(off_i + 1) * P::XMSS_LEAVES];
            let auth_slice = &mut cpu_auths[off_i * P::HP..(off_i + 1) * P::HP];
            cpu_roots[off_i] = sk.ctx.xmss_merkle_inplace(
                adrs02,
                P::HP,
                layer_leaves[j] as usize,
                leaf_slice,
                auth_slice,
            );
        }

        if gpu_total_leaves > 0 {
            self.api.sync(self.stream);
        }

        let gpu_roots = unsafe {
            core::slice::from_raw_parts(
                self.buf_xmss_roots as *const ShakeNode,
                gpu_full_layers + usize::from(split_half_merkle),
            )
        };
        let gpu_auths = unsafe {
            core::slice::from_raw_parts(
                self.buf_xmss_auths as *const ShakeNode,
                (gpu_full_layers + usize::from(split_half_merkle)) * P::HP,
            )
        };

        // Complete the fractional split layer (0.3 us single hash_h when split_half_merkle!).
        if split_half_merkle {
            let j = gpu_full_layers;
            let half = P::XMSS_LEAVES / 2;
            let target_j = layer_leaves[j] as usize;
            let lower_root = gpu_roots[gpu_full_layers];
            if target_j < half {
                let gbase = gpu_full_layers * P::HP;
                cpu_auths[..P::HP - 1].copy_from_slice(&gpu_auths[gbase..gbase + P::HP - 1]);
                cpu_auths[P::HP - 1] = upper_half_root;
            } else {
                cpu_auths[P::HP - 1] = lower_root;
            }
            let at_l = shake_adrs_lanes(j as u8, layer_trees[j], ADRS_TREE, 0, 0, 0);
            cpu_roots[0] = sk.ctx.hash_h([at_l[0], at_l[1], at_l[2]], P::HP as u32, 0, lower_root, upper_half_root);
        } else if has_split {
            let j = gpu_full_layers;
            let gpu_split_src = unsafe {
                core::slice::from_raw_parts(
                    (self.buf_xmss_leaves as *const ShakeNode).add(gpu_full_layers * P::XMSS_LEAVES),
                    split_leaves,
                )
            };
            cpu_layer_leaves[..split_leaves].copy_from_slice(gpu_split_src);
            let at_l = shake_adrs_lanes(j as u8, layer_trees[j], ADRS_TREE, 0, 0, 0);
            let adrs02 = [at_l[0], at_l[1], at_l[2]];
            cpu_roots[0] = sk.ctx.xmss_merkle_inplace(
                adrs02,
                P::HP,
                layer_leaves[j] as usize,
                &mut cpu_layer_leaves[..P::XMSS_LEAVES],
                &mut cpu_auths[..P::HP],
            );
        }

        let mut pos = 0usize;
        out[pos..pos + N].copy_from_slice(&r);
        pos += N;
        for t in 0..P::K {
            out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(fors_sks[t]));
            pos += N;
            for k in 0..P::A {
                out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(fors_auths[t * P::A + k]));
                pos += N;
            }
        }
        let mut cur_msg = pk_fors;
        for j in 0..P::D {
            if j == 0 && use_wots0_fast {
                for n in wots0.unwrap() {
                    out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(n));
                    pos += N;
                }
            } else if j <= active_layers {
                let lens = wots_lengths_shake(cur_msg);
                for c in 0..LEN {
                    out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(wots_tables[j][c][lens[c] as usize]));
                    pos += N;
                }
            } else {
                let ci = j - active_layers;
                for n in cached_wots_sigs[ci] {
                    out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(n));
                    pos += N;
                }
            }

            if j < gpu_full_layers {
                for k in 0..P::HP {
                    out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(gpu_auths[j * P::HP + k]));
                    pos += N;
                }
                cur_msg = gpu_roots[j];
            } else if j < active_layers {
                let off_i = j - gpu_full_layers;
                for k in 0..P::HP {
                    out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(cpu_auths[off_i * P::HP + k]));
                    pos += N;
                }
                cur_msg = cpu_roots[off_i];
            } else {
                let c_ref = cache.unwrap();
                pos += c_ref.write_auth_path_slice(j, layer_trees[j], layer_leaves[j], &mut out[pos..]);
                cur_msg = c_ref.root(j, layer_trees[j]);
            }
        }
        debug_assert_eq!(pos, P::SIG_LEN);
        pos
    }

    pub fn sign_batch<P: Sha2Cat1Params>(
        &self,
        sk: &ShakeSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msgs: &[&[u8]],
        cache: Option<&CachedHypertreeShake<P>>,
    ) -> Vec<Vec<u8>> {
        let _guard = self.lock.lock().unwrap();
        let mut all_sigs = Vec::with_capacity(msgs.len());
        let cache_depth = cache.map(|c| c.depth()).unwrap_or(0);
        let base_active = P::D - cache_depth;
        let pk_bi = [to_bi_u64(sk.ctx.pk_seed[0]), to_bi_u64(sk.ctx.pk_seed[1])];
        let sk_bi = [to_bi_u64(sk.sk_seed[0]), to_bi_u64(sk.sk_seed[1])];

        for chunk in msgs.chunks(MAX_BATCH_CHUNK) {
            let b = chunk.len();
            let dedup_top = cache.is_none() && b >= 2 && P::XMSS_LEAVES == 512;
            let effective_active = if dedup_top { P::D - 1 } else { base_active };
            let cpu_offload_layers = if P::XMSS_LEAVES == 512 && effective_active >= 4 && pool.num_threads() >= 12 {
                let default_cl = if effective_active >= 6 { 2 } else { 1 };
                std::env::var("MACH205_ROCM_SHAKE_BATCH_CPU_LAYERS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(default_cl)
                    .min(effective_active.saturating_sub(1))
            } else {
                0
            };
            let gpu_layers = effective_active - cpu_offload_layers;

            let mut rs = Vec::with_capacity(b);
            let mut parsed = Vec::with_capacity(b);
            let params_dst = self.buf_batch_params as *mut ShakeGpuParams;

            for (bi, &msg) in chunk.iter().enumerate() {
                let r = prf_msg_shake(&sk.sk_prf, &sk.pk_seed, ctx, msg);
                let mut digest_buf = [0u8; 34];
                if P::M == 30 {
                    digest_buf[..30].copy_from_slice(&h_msg_shake::<30>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
                } else {
                    digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
                }
                let p_arr = parse_digest_arrays::<P>(&digest_buf[..P::M]);
                if gpu_layers > 0 {
                    let gp = ShakeGpuParams {
                        pk_seed: sk.ctx.pk_seed,
                        sk_seed: sk.sk_seed,
                        xmss_leaves: P::XMSS_LEAVES as u32,
                        active_layers: gpu_layers as u32,
                        hp: P::HP as u32,
                        batch_size: b as u32,
                        layer_trees: p_arr.3,
                        layer_leaves: p_arr.4,
                        rc_bi: KECCAK_RC_BI,
                        pk_seed_bi: pk_bi,
                        sk_seed_bi: sk_bi,
                        gpu_total_leaves: (gpu_layers * P::XMSS_LEAVES) as u32,
                        split_half_merkle: 0,
                    };
                    unsafe { ptr::write(params_dst.add(bi), gp); }
                }
                rs.push(r);
                parsed.push(p_arr);
            }

            if gpu_layers > 0 {
                let per_sig_leaves = (gpu_layers * P::XMSS_LEAVES) as u32;
                let total_leaves = (b as u32) * per_sig_leaves;
                let total_chains = total_leaves * 35;
                let mut a1 = [self.buf_batch_params, self.buf_rc, self.buf_batch_wots_ends];
                let mut a2 = [self.buf_batch_params, self.buf_rc, self.buf_batch_wots_ends, self.buf_batch_leaves];
                let mut a3 = [
                    self.buf_batch_params, self.buf_rc, self.buf_batch_leaves, self.buf_batch_roots, self.buf_batch_auths,
                ];
                let tg_merkle = (P::XMSS_LEAVES / 2).clamp(32, 256) as u32;
                unsafe {
                    self.api.launch_1d(self.fn_chains, total_chains.div_ceil(64), 64, self.stream, &mut a1);
                    self.api.launch_1d(self.fn_tl, total_leaves.div_ceil(64), 64, self.stream, &mut a2);
                    self.api.launch_1d(self.fn_merkle, (b * gpu_layers) as u32, tg_merkle, self.stream, &mut a3);
                }
            }

            let mut fors_sks = vec![[0u64; 2]; b * P::K];
            let mut fors_auths = vec![[0u64; 2]; b * P::K * P::A];
            let mut fors_roots = vec![[0u64; 2]; b * P::K];
            let mut wots_tables = vec![[[[0u64; 2]; 16]; LEN]; b * P::D];
            let mut cpu_leaves = vec![[0u64; 2]; b * cpu_offload_layers * P::XMSS_LEAVES];
            let mut shared_top_leaves = if dedup_top { vec![[0u64; 2]; P::XMSS_LEAVES] } else { Vec::new() };

            let fors_sks_p = SyncSlice(fors_sks.as_mut_ptr());
            let fors_auths_p = SyncSlice(fors_auths.as_mut_ptr());
            let fors_roots_p = SyncSlice(fors_roots.as_mut_ptr());
            let wots_tables_p = SyncSlice(wots_tables.as_mut_ptr());
            let cpu_leaves_p = SyncSlice(cpu_leaves.as_mut_ptr());
            let top_leaves_p = SyncSlice(shared_top_leaves.as_mut_ptr());

            let groups_per_layer = P::XMSS_LEAVES / 8;
            let total_fors = b * P::K;
            let total_offload_groups = b * cpu_offload_layers * groups_per_layer;
            let top_groups = if dedup_top { groups_per_layer } else { 0 };
            let wots_layers_per_sig = gpu_layers.saturating_sub(1) + (P::D - effective_active);
            let total_wots = b * wots_layers_per_sig;

            pool.run_tasks(total_fors + total_offload_groups + top_groups + total_wots, &|tid| {
                if tid < total_fors {
                    let bi = tid / P::K;
                    let t = tid % P::K;
                    let (idx_tree, idx_leaf, ref fors_indices, _, _) = parsed[bi];
                    let ap = shake_adrs_lanes(0, idx_tree, ADRS_FORS_PRF, idx_leaf, 0, 0);
                    let at = shake_adrs_lanes(0, idx_tree, ADRS_FORS_TREE, idx_leaf, 0, 0);
                    let (sk_val, auth, root) = sk.ctx.fors_tree_stack(
                        sk.sk_seed, [ap[0], ap[1], ap[2]], [at[0], at[1], at[2]], P::A, (t as u32) << P::A, fors_indices[t],
                    );
                    unsafe {
                        *fors_sks_p.ptr().add(bi * P::K + t) = sk_val;
                        *fors_roots_p.ptr().add(bi * P::K + t) = root;
                        let dst = fors_auths_p.ptr().add((bi * P::K + t) * P::A);
                        ptr::copy_nonoverlapping(auth.as_ptr(), dst, P::A);
                    }
                } else if tid < total_fors + total_offload_groups {
                    let og = tid - total_fors;
                    let tree_idx = og / groups_per_layer;
                    let base_leaf = (og % groups_per_layer) * 8;
                    let bi = tree_idx / cpu_offload_layers;
                    let off_i = tree_idx % cpu_offload_layers;
                    let j = gpu_layers + off_i;
                    let (_, _, _, ref lt, ref ll) = parsed[bi];
                    let leaf_j = ll[j] as usize;
                    let res = if leaf_j >= base_leaf && leaf_j < base_leaf + 8 {
                        let tbl = unsafe { &mut *wots_tables_p.ptr().add(bi * P::D + j) };
                        sk.ctx.wots_pkgen_8leaves(sk.sk_seed, j as u8, lt[j], base_leaf as u32, Some((leaf_j - base_leaf, tbl)))
                    } else {
                        sk.ctx.wots_pkgen_8leaves(sk.sk_seed, j as u8, lt[j], base_leaf as u32, None)
                    };
                    unsafe {
                        let dst = cpu_leaves_p.ptr().add((bi * cpu_offload_layers + off_i) * P::XMSS_LEAVES + base_leaf);
                        ptr::copy_nonoverlapping(res.as_ptr(), dst, 8);
                    }
                } else if tid < total_fors + total_offload_groups + top_groups {
                    let g = tid - total_fors - total_offload_groups;
                    let base_leaf = g * 8;
                    let res = sk.ctx.wots_pkgen_8leaves(sk.sk_seed, (P::D - 1) as u8, 0, base_leaf as u32, None);
                    unsafe {
                        let dst = top_leaves_p.ptr().add(base_leaf);
                        ptr::copy_nonoverlapping(res.as_ptr(), dst, 8);
                    }
                } else {
                    let wi = tid - total_fors - total_offload_groups - top_groups;
                    let bi = wi / wots_layers_per_sig;
                    let wl = wi % wots_layers_per_sig;
                    let j = if wl < gpu_layers.saturating_sub(1) {
                        wl + 1
                    } else {
                        effective_active + (wl - gpu_layers.saturating_sub(1))
                    };
                    let (_, _, _, ref lt, ref ll) = parsed[bi];
                    let tbl = sk.ctx.wots_chain_table(sk.sk_seed, j as u8, lt[j], ll[j]);
                    unsafe { *wots_tables_p.ptr().add(bi * P::D + j) = tbl; }
                }
            });

            let mut cpu_roots = vec![[0u64; 2]; b * cpu_offload_layers];
            let mut cpu_auths = vec![[0u64; 2]; b * cpu_offload_layers * P::HP];
            let mut pk_fors_arr = vec![[0u64; 2]; b];
            let mut wots0_arr = vec![[[0u64; 2]; LEN]; b];
            let mut shared_top_levels: Vec<Vec<[u64; 2]>> = Vec::new();
            if dedup_top {
                let at = shake_adrs_lanes((P::D - 1) as u8, 0, ADRS_TREE, 0, 0, 0);
                let adrs02 = [at[0], at[1], at[2]];
                let mut cur = shared_top_leaves;
                for h in 1..=P::HP {
                    let next_len = cur.len() / 2;
                    let mut next = vec![[0u64; 2]; next_len];
                    for p in 0..next_len {
                        next[p] = sk.ctx.hash_h(adrs02, h as u32, p as u32, cur[2 * p], cur[2 * p + 1]);
                    }
                    shared_top_levels.push(cur);
                    cur = next;
                }
            }

            let cpu_roots_p = SyncSlice(cpu_roots.as_mut_ptr());
            let cpu_auths_p = SyncSlice(cpu_auths.as_mut_ptr());
            let pk_fors_p = SyncSlice(pk_fors_arr.as_mut_ptr());
            let wots0_p = SyncSlice(wots0_arr.as_mut_ptr());
            let total_cpu_trees = b * cpu_offload_layers;
            pool.run_tasks(b + total_cpu_trees, &|tid| {
                if tid < b {
                    let bi = tid;
                    let (idx_tree, idx_leaf, _, ref lt, ref ll) = parsed[bi];
                    let pk_f = sk.ctx.hash_tl_nodes(
                        shake_adrs_lanes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
                        &fors_roots[bi * P::K..(bi + 1) * P::K],
                    );
                    let lens0 = wots_lengths_shake(pk_f);
                    let w0 = sk.ctx.wots_sign_fast(sk.sk_seed, &lens0, 0, lt[0], ll[0]);
                    unsafe {
                        *pk_fors_p.ptr().add(bi) = pk_f;
                        *wots0_p.ptr().add(bi) = w0;
                    }
                } else {
                    let t = tid - b;
                    let bi = t / cpu_offload_layers;
                    let off_i = t % cpu_offload_layers;
                    let j = gpu_layers + off_i;
                    let (_, _, _, ref lt, ref ll) = parsed[bi];
                    let at = shake_adrs_lanes(j as u8, lt[j], ADRS_TREE, 0, 0, 0);
                    let adrs02 = [at[0], at[1], at[2]];
                    let start = t * P::XMSS_LEAVES;
                    let mut lvl = [[0u64; 2]; 512];
                    lvl[..P::XMSS_LEAVES].copy_from_slice(&cpu_leaves[start..start + P::XMSS_LEAVES]);
                    let mut auth_buf = [[0u64; 2]; 9];
                    let root = sk.ctx.xmss_merkle_inplace(
                        adrs02,
                        P::HP,
                        ll[j] as usize,
                        &mut lvl[..P::XMSS_LEAVES],
                        &mut auth_buf[..P::HP],
                    );
                    unsafe {
                        ptr::copy_nonoverlapping(auth_buf.as_ptr(), cpu_auths_p.ptr().add(t * P::HP), P::HP);
                        *cpu_roots_p.ptr().add(t) = root;
                    }
                }
            });

            if gpu_layers > 0 {
                self.api.sync(self.stream);
            }

            let gpu_roots = unsafe { core::slice::from_raw_parts(self.buf_batch_roots as *const ShakeNode, b * gpu_layers) };
            let gpu_auths = unsafe { core::slice::from_raw_parts(self.buf_batch_auths as *const ShakeNode, b * gpu_layers * P::HP) };

            for bi in 0..b {
                let (_, _, _, ref lt, ref ll) = parsed[bi];
                let mut sig = Vec::with_capacity(P::SIG_LEN);
                sig.extend_from_slice(&rs[bi]);
                for t in 0..P::K {
                    sig.extend_from_slice(&shake_node_to_bytes(fors_sks[bi * P::K + t]));
                    for k in 0..P::A {
                        sig.extend_from_slice(&shake_node_to_bytes(fors_auths[(bi * P::K + t) * P::A + k]));
                    }
                }
                let mut cur_msg = pk_fors_arr[bi];
                for j in 0..P::D {
                    if j == 0 && gpu_layers > 0 {
                        for n in wots0_arr[bi] {
                            sig.extend_from_slice(&shake_node_to_bytes(n));
                        }
                    } else {
                        let lens = wots_lengths_shake(cur_msg);
                        let tbl = &wots_tables[bi * P::D + j];
                        for c in 0..LEN {
                            sig.extend_from_slice(&shake_node_to_bytes(tbl[c][lens[c] as usize]));
                        }
                    }
                    if j < gpu_layers {
                        let abase = (bi * gpu_layers + j) * P::HP;
                        for k in 0..P::HP {
                            sig.extend_from_slice(&shake_node_to_bytes(gpu_auths[abase + k]));
                        }
                        cur_msg = gpu_roots[bi * gpu_layers + j];
                    } else if j < effective_active {
                        let t = bi * cpu_offload_layers + (j - gpu_layers);
                        for k in 0..P::HP {
                            sig.extend_from_slice(&shake_node_to_bytes(cpu_auths[t * P::HP + k]));
                        }
                        cur_msg = cpu_roots[t];
                    } else if let Some(c_ref) = cache {
                        c_ref.write_auth_path(j, lt[j], ll[j], &mut sig);
                        cur_msg = c_ref.root(j, lt[j]);
                    } else {
                        let mut idx = ll[j] as usize;
                        for lvl in &shared_top_levels[..P::HP] {
                            sig.extend_from_slice(&shake_node_to_bytes(lvl[idx ^ 1]));
                            idx >>= 1;
                        }
                        cur_msg = bytes_to_shake_node(&sk.pk_root);
                    }
                }
                debug_assert_eq!(sig.len(), P::SIG_LEN);
                all_sigs.push(sig);
            }
        }
        all_sigs
    }
}

// ============================================================================
// 3. RocmVerifyEngine (15-Bucket Warp-Coalesced HIP GPU + AVX-512 CPU Verifier)
// ============================================================================

pub struct RocmVerifyEngine {
    lock: std::sync::Mutex<()>,
    api: HipApi,
    module: HipModule,
    stream: HipStream,
    fn_sha2_fors: HipFunction,
    fn_sha2_tk: HipFunction,
    fn_sha2_wots: HipFunction,
    fn_sha2_t35: HipFunction,
    fn_shake_fors: HipFunction,
    fn_shake_tk: HipFunction,
    fn_shake_wots: HipFunction,
    fn_shake_t35: HipFunction,
    buf_k: *mut c_void,
    buf_rc_bi: *mut c_void,
    buf_dispatch: *mut c_void,
    buf_sha2_meta: *mut c_void,
    buf_shake_meta: *mut c_void,
    buf_sig_nodes: *mut c_void,
    buf_fors_roots: *mut c_void,
    buf_wots_ends: *mut c_void,
    buf_bucket_counts: *mut c_void,
    buf_bucket_items: *mut c_void,
    buf_verdicts: *mut c_void,
}

unsafe impl Send for RocmVerifyEngine {}
unsafe impl Sync for RocmVerifyEngine {}

impl Drop for RocmVerifyEngine {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.hip_stream_sync)(self.stream);
            let _ = (self.api.hip_free)(self.buf_k);
            let _ = (self.api.hip_free)(self.buf_rc_bi);
            let _ = (self.api.hip_host_free)(self.buf_dispatch);
            let _ = (self.api.hip_host_free)(self.buf_sha2_meta);
            let _ = (self.api.hip_host_free)(self.buf_shake_meta);
            let _ = (self.api.hip_host_free)(self.buf_sig_nodes);
            let _ = (self.api.hip_free)(self.buf_fors_roots);
            let _ = (self.api.hip_free)(self.buf_wots_ends);
            let _ = (self.api.hip_free)(self.buf_bucket_counts);
            let _ = (self.api.hip_free)(self.buf_bucket_items);
            let _ = (self.api.hip_host_free)(self.buf_verdicts);
            let _ = (self.api.hip_stream_destroy)(self.stream);
            let _ = (self.api.hip_module_unload)(self.module);
        }
    }
}

impl RocmVerifyEngine {
    pub fn new() -> Result<Self, String> {
        let api = HipApi::load()?;
        let module = api.compile_module(VERIFY_HIP_SRC, "slh_verify.hip")?;
        let stream = api.create_stream()?;

        let fn_sha2_fors = api.get_fn(module, "verify_sha2_fors_paths")?;
        let fn_sha2_tk = api.get_fn(module, "verify_sha2_fors_tk")?;
        let fn_sha2_wots = api.get_fn(module, "verify_sha2_wots_ends")?;
        let fn_sha2_t35 = api.get_fn(module, "verify_sha2_t35_auth")?;
        let fn_shake_fors = api.get_fn(module, "verify_shake_fors_paths")?;
        let fn_shake_tk = api.get_fn(module, "verify_shake_fors_tk")?;
        let fn_shake_wots = api.get_fn(module, "verify_shake_wots_ends")?;
        let fn_shake_t35 = api.get_fn(module, "verify_shake_t35_auth")?;

        let buf_k = api.alloc_device_with_data(&SHA256_K)?;
        let buf_rc_bi = api.alloc_device_with_data(&KECCAK_RC_BI)?;
        let buf_dispatch = api.alloc_host(48 * core::mem::size_of::<VerifyDispatch>())?;
        let buf_sha2_meta = api.alloc_host(MAX_VERIFY_CHUNK * core::mem::size_of::<VerifySha2Meta>())?;
        let buf_shake_meta = api.alloc_host(MAX_VERIFY_CHUNK * core::mem::size_of::<VerifyShakeMeta>())?;
        let buf_sig_nodes = api.alloc_host(MAX_STAGING_NODES * 16)?;
        let buf_fors_roots = api.alloc_device(MAX_VERIFY_CHUNK * 33 * 16)?;
        let buf_wots_ends = api.alloc_device(MAX_VERIFY_CHUNK * LEN * 16)?;
        let buf_bucket_counts = api.alloc_device(48 * 16 * 4)?;
        let buf_bucket_items = api.alloc_device(15 * MAX_BUCKET_STRIDE * 4)?;
        let buf_verdicts = api.alloc_host(MAX_VERIFY_CHUNK)?;

        Ok(Self {
            lock: std::sync::Mutex::new(()),
            api,
            module,
            stream,
            fn_sha2_fors,
            fn_sha2_tk,
            fn_sha2_wots,
            fn_sha2_t35,
            fn_shake_fors,
            fn_shake_tk,
            fn_shake_wots,
            fn_shake_t35,
            buf_k,
            buf_rc_bi,
            buf_dispatch,
            buf_sha2_meta,
            buf_shake_meta,
            buf_sig_nodes,
            buf_fors_roots,
            buf_wots_ends,
            buf_bucket_counts,
            buf_bucket_items,
            buf_verdicts,
        })
    }

    pub fn device_name(&self) -> String {
        format!("{} ({})", self.api.device_name, self.api.arch)
    }

    fn enqueue_sha2_subchunk<P: Sha2Cat1Params>(
        &self,
        sub_b: usize,
        slot: usize,
        item_offset: usize,
        sig_nodes_per_item: usize,
        fors_nodes: usize,
    ) {
        let disp_base = slot * 24;
        let bcnt_base = slot * 24 * 16;
        let disp_ptr = self.buf_dispatch as *mut VerifyDispatch;
        let bcnt_ptr = self.buf_bucket_counts as *mut u32;
        let bucket_stride = sub_b * LEN;

        unsafe {
            let rc = (self.api.hip_memset_async)(
                bcnt_ptr.add(bcnt_base) as *mut c_void,
                0,
                (P::D + 1) * 16 * 4,
                self.stream,
            );
            assert_eq!(rc, 0, "hipMemsetAsync(bucket_counts) failed: {rc}");
            for j in 0..P::D {
                ptr::write(
                    disp_ptr.add(disp_base + j),
                    VerifyDispatch {
                        batch_size: sub_b as u32,
                        layer: j as u32,
                        k_trees: P::K as u32,
                        a_height: P::A as u32,
                        d_layers: P::D as u32,
                        hp: P::HP as u32,
                        sig_nodes: sig_nodes_per_item as u32,
                        fors_nodes: fors_nodes as u32,
                        bucket_stride: bucket_stride as u32,
                        _pad0: 0,
                    },
                );
            }
        }

        let meta_ptr = unsafe { (self.buf_sha2_meta as *mut VerifySha2Meta).add(item_offset) as *mut c_void };
        let sig_ptr = unsafe { (self.buf_sig_nodes as *mut u8).add(item_offset * sig_nodes_per_item * 16) as *mut c_void };
        let verd_ptr = unsafe { (self.buf_verdicts as *mut u8).add(item_offset) as *mut c_void };
        let bcnt_arg = unsafe { bcnt_ptr.add(bcnt_base) as *mut c_void };
        let d0_ptr = unsafe { disp_ptr.add(disp_base) as *mut c_void };

        let fors_threads = (sub_b * P::K) as u32;
        let wots_grid_threads = ((sub_b * LEN + 15 * 31 + 63) & !63) as u32;
        let item_blocks = (sub_b as u32).div_ceil(64);

        unsafe {
            let mut a_fors = [d0_ptr, self.buf_k, meta_ptr, sig_ptr, self.buf_fors_roots];
            self.api.launch_1d(self.fn_sha2_fors, fors_threads.div_ceil(64), 64, self.stream, &mut a_fors);

            let mut a_tk = [
                d0_ptr, self.buf_k, meta_ptr, sig_ptr, self.buf_fors_roots,
                self.buf_wots_ends, bcnt_arg, self.buf_bucket_items,
            ];
            self.api.launch_1d(self.fn_sha2_tk, item_blocks, 64, self.stream, &mut a_tk);

            for j in 0..P::D {
                let dj_ptr = disp_ptr.add(disp_base + j) as *mut c_void;
                let mut a_w = [
                    dj_ptr, self.buf_k, meta_ptr, sig_ptr, bcnt_arg, self.buf_bucket_items, self.buf_wots_ends,
                ];
                self.api.launch_1d(self.fn_sha2_wots, wots_grid_threads / 64, 64, self.stream, &mut a_w);

                let mut a_t35 = [
                    dj_ptr, self.buf_k, meta_ptr, sig_ptr, self.buf_wots_ends,
                    bcnt_arg, self.buf_bucket_items, verd_ptr,
                ];
                self.api.launch_1d(self.fn_sha2_t35, item_blocks, 64, self.stream, &mut a_t35);
            }
        }
    }

    fn enqueue_shake_subchunk<P: Sha2Cat1Params>(
        &self,
        sub_b: usize,
        slot: usize,
        item_offset: usize,
        sig_nodes_per_item: usize,
        fors_nodes: usize,
    ) {
        let disp_base = slot * 24;
        let bcnt_base = slot * 24 * 16;
        let disp_ptr = self.buf_dispatch as *mut VerifyDispatch;
        let bcnt_ptr = self.buf_bucket_counts as *mut u32;
        let bucket_stride = sub_b * LEN;

        unsafe {
            let rc = (self.api.hip_memset_async)(
                bcnt_ptr.add(bcnt_base) as *mut c_void,
                0,
                (P::D + 1) * 16 * 4,
                self.stream,
            );
            assert_eq!(rc, 0, "hipMemsetAsync(bucket_counts) failed: {rc}");
            for j in 0..P::D {
                ptr::write(
                    disp_ptr.add(disp_base + j),
                    VerifyDispatch {
                        batch_size: sub_b as u32,
                        layer: j as u32,
                        k_trees: P::K as u32,
                        a_height: P::A as u32,
                        d_layers: P::D as u32,
                        hp: P::HP as u32,
                        sig_nodes: sig_nodes_per_item as u32,
                        fors_nodes: fors_nodes as u32,
                        bucket_stride: bucket_stride as u32,
                        _pad0: 0,
                    },
                );
            }
        }

        let meta_ptr = unsafe { (self.buf_shake_meta as *mut VerifyShakeMeta).add(item_offset) as *mut c_void };
        let sig_ptr = unsafe { (self.buf_sig_nodes as *mut u8).add(item_offset * sig_nodes_per_item * 16) as *mut c_void };
        let verd_ptr = unsafe { (self.buf_verdicts as *mut u8).add(item_offset) as *mut c_void };
        let bcnt_arg = unsafe { bcnt_ptr.add(bcnt_base) as *mut c_void };
        let d0_ptr = unsafe { disp_ptr.add(disp_base) as *mut c_void };

        let fors_threads = (sub_b * P::K) as u32;
        let wots_grid_threads = ((sub_b * LEN + 15 * 31 + 63) & !63) as u32;
        let item_blocks = (sub_b as u32).div_ceil(64);

        unsafe {
            let mut a_fors = [d0_ptr, self.buf_rc_bi, meta_ptr, sig_ptr, self.buf_fors_roots];
            self.api.launch_1d(self.fn_shake_fors, fors_threads.div_ceil(64), 64, self.stream, &mut a_fors);

            let mut a_tk = [
                d0_ptr, self.buf_rc_bi, meta_ptr, sig_ptr, self.buf_fors_roots,
                self.buf_wots_ends, bcnt_arg, self.buf_bucket_items,
            ];
            self.api.launch_1d(self.fn_shake_tk, item_blocks, 64, self.stream, &mut a_tk);

            for j in 0..P::D {
                let dj_ptr = disp_ptr.add(disp_base + j) as *mut c_void;
                let mut a_w = [
                    dj_ptr, self.buf_rc_bi, meta_ptr, sig_ptr, bcnt_arg, self.buf_bucket_items, self.buf_wots_ends,
                ];
                self.api.launch_1d(self.fn_shake_wots, wots_grid_threads / 64, 64, self.stream, &mut a_w);

                let mut a_t35 = [
                    dj_ptr, self.buf_rc_bi, meta_ptr, sig_ptr, self.buf_wots_ends,
                    bcnt_arg, self.buf_bucket_items, verd_ptr,
                ];
                self.api.launch_1d(self.fn_shake_t35, item_blocks, 64, self.stream, &mut a_t35);
            }
        }
    }

    pub fn verify_batch_sha2<P: Sha2Cat1Params>(
        &self,
        pool: &FastPool,
        items: &[VerifyItem<'_>],
    ) -> Vec<bool> {
        let _guard = self.lock.lock().unwrap();
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }
        let mut results = vec![false; n];
        let mut valid_indices = Vec::with_capacity(n);
        for (i, &(_, ctx, _, sig)) in items.iter().enumerate() {
            if sig.len() == P::SIG_LEN && ctx.len() <= 255 {
                valid_indices.push(i);
            }
        }
        if valid_indices.is_empty() {
            return results;
        }
        let sig_nodes_per_item = (P::SIG_LEN - N) / N;
        let fors_nodes = P::K * (1 + P::A);

        // Empirically optimal hybrid split on Strix Halo (40-CU GPU + 32T Zen 5 AVX-512 CPU):
        // Auto-route small batches where 32T AVX-512 CPU outpaces GPU dispatch + staging.
        let min_gpu_batch = if P::D <= 8 { 1536 } else { 512 };
        if valid_indices.len() < min_gpu_batch && pool.num_threads() >= 16 {
            return crate::slh::verify_batch::<P>(pool, items);
        }
        let default_pct = if P::D <= 8 { 45 } else { 55 };
        let gpu_pct = std::env::var("MACH205_ROCM_VERIFY_SHA2_PCT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_pct)
            .min(100);
        let (gpu_indices, cpu_indices) = if valid_indices.len() >= 256 && pool.num_threads() >= 4 {
            let gpu_n = (valid_indices.len() * gpu_pct) / 100;
            (&valid_indices[..gpu_n], &valid_indices[gpu_n..])
        } else {
            (&valid_indices[..], &[][..])
        };

        let chunk_cap = (MAX_STAGING_NODES / sig_nodes_per_item).min(MAX_VERIFY_CHUNK);
        let mut cpu_offset = 0usize;

        for chunk in gpu_indices.chunks(chunk_cap) {
            let b = chunk.len();
            unsafe { ptr::write_bytes(self.buf_verdicts as *mut u8, 0, b); }
            let meta_base = self.buf_sha2_meta as usize;
            let sig_base = self.buf_sig_nodes as usize;
            let raw_sig_bytes = sig_nodes_per_item * N;

            let stage_slice = |slice: &[usize], dest_off: usize| {
                pool.run_tasks(slice.len(), &|local| {
                    let orig = slice[local];
                    let (pk, ctx, msg, sig) = items[orig];
                    let mut pk_seed = [0u8; N];
                    let mut pk_root = [0u8; N];
                    pk_seed.copy_from_slice(&pk[..16]);
                    pk_root.copy_from_slice(&pk[16..32]);
                    let mid = Sha256Midstate::from_pk_seed(&pk_seed);
                    let mut r = [0u8; N];
                    r.copy_from_slice(&sig[..16]);
                    let mut digest_buf = [0u8; 34];
                    if P::M == 30 {
                        digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &pk_seed, &pk_root, ctx, msg));
                    } else {
                        digest_buf.copy_from_slice(&h_msg::<34>(&r, &pk_seed, &pk_root, ctx, msg));
                    }
                    let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
                        parse_digest_arrays::<P>(&digest_buf[..P::M]);
                    let meta = VerifySha2Meta {
                        mid_abcd: mid.abcd,
                        mid_efgh: mid.efgh,
                        pk_root: bytes_to_node(&pk_root),
                        idx_tree,
                        idx_leaf,
                        _pad: 0,
                        fors_indices,
                        layer_trees,
                        layer_leaves,
                    };
                    let idx_out = dest_off + local;
                    unsafe {
                        ptr::write((meta_base as *mut VerifySha2Meta).add(idx_out), meta);
                        ptr::copy_nonoverlapping(
                            sig.as_ptr().add(N),
                            (sig_base as *mut u8).add(idx_out * raw_sig_bytes),
                            raw_sig_bytes,
                        );
                    }
                });
            };

            if b >= 1536 {
                let b0 = 768usize.min(b / 2);
                stage_slice(&chunk[..b0], 0);
                self.enqueue_sha2_subchunk::<P>(b0, 0, 0, sig_nodes_per_item, fors_nodes);
                stage_slice(&chunk[b0..], b0);
                self.enqueue_sha2_subchunk::<P>(b - b0, 1, b0, sig_nodes_per_item, fors_nodes);
            } else {
                stage_slice(chunk, 0);
                self.enqueue_sha2_subchunk::<P>(b, 0, 0, sig_nodes_per_item, fors_nodes);
            }

            // Concurrently verify CPU share using 32T AVX-512 lockstep verify_batch!
            if cpu_offset < cpu_indices.len() {
                let cpu_share = ((cpu_indices.len() * b) / gpu_indices.len().max(1)).max(1);
                let end = (cpu_offset + cpu_share).min(cpu_indices.len());
                let slice_idx = &cpu_indices[cpu_offset..end];
                let sub_items: Vec<_> = slice_idx.iter().map(|&orig| items[orig]).collect();
                let sub_res = crate::slh::verify_batch::<P>(pool, &sub_items);
                for (k, &orig) in slice_idx.iter().enumerate() {
                    results[orig] = sub_res[k];
                }
                cpu_offset = end;
            }

            self.api.sync(self.stream);
            let v_ptr = self.buf_verdicts as *const u8;
            for (local, &orig) in chunk.iter().enumerate() {
                results[orig] = unsafe { *v_ptr.add(local) != 0 };
            }
        }

        if cpu_offset < cpu_indices.len() {
            let slice_idx = &cpu_indices[cpu_offset..];
            let sub_items: Vec<_> = slice_idx.iter().map(|&orig| items[orig]).collect();
            let sub_res = crate::slh::verify_batch::<P>(pool, &sub_items);
            for (k, &orig) in slice_idx.iter().enumerate() {
                results[orig] = sub_res[k];
            }
        }
        results
    }

    pub fn verify_batch_shake<P: Sha2Cat1Params>(
        &self,
        pool: &FastPool,
        items: &[VerifyItem<'_>],
    ) -> Vec<bool> {
        let _guard = self.lock.lock().unwrap();
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }
        let mut results = vec![false; n];
        let mut valid_indices = Vec::with_capacity(n);
        for (i, &(_, ctx, _, sig)) in items.iter().enumerate() {
            if sig.len() == P::SIG_LEN && ctx.len() <= 255 {
                valid_indices.push(i);
            }
        }
        if valid_indices.is_empty() {
            return results;
        }
        let sig_nodes_per_item = (P::SIG_LEN - N) / N;
        let fors_nodes = P::K * (1 + P::A);

        let default_pct = 55usize;
        if valid_indices.len() < 512 && pool.num_threads() >= 16 {
            return crate::slh_shake::verify_batch_shake::<P>(pool, items);
        }
        let gpu_pct = std::env::var("MACH205_ROCM_VERIFY_SHAKE_PCT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_pct)
            .min(100);
        let (gpu_indices, cpu_indices) = if valid_indices.len() >= 256 && pool.num_threads() >= 4 {
            let gpu_n = (valid_indices.len() * gpu_pct) / 100;
            (&valid_indices[..gpu_n], &valid_indices[gpu_n..])
        } else {
            (&valid_indices[..], &[][..])
        };

        let chunk_cap = (MAX_STAGING_NODES / sig_nodes_per_item).min(MAX_VERIFY_CHUNK);
        let mut cpu_offset = 0usize;

        for chunk in gpu_indices.chunks(chunk_cap) {
            let b = chunk.len();
            unsafe { ptr::write_bytes(self.buf_verdicts as *mut u8, 0, b); }
            let meta_base = self.buf_shake_meta as usize;
            let sig_base = self.buf_sig_nodes as usize;
            let raw_sig_bytes = sig_nodes_per_item * N;

            let stage_slice = |slice: &[usize], dest_off: usize| {
                pool.run_tasks(slice.len(), &|local| {
                    let orig = slice[local];
                    let (pk, ctx, msg, sig) = items[orig];
                    let mut pk_seed_b = [0u8; N];
                    let mut pk_root_b = [0u8; N];
                    pk_seed_b.copy_from_slice(&pk[..16]);
                    pk_root_b.copy_from_slice(&pk[16..32]);
                    let pk_seed_n = bytes_to_shake_node(&pk_seed_b);
                    let pk_root_n = bytes_to_shake_node(&pk_root_b);
                    let mut r = [0u8; N];
                    r.copy_from_slice(&sig[..16]);
                    let mut digest_buf = [0u8; 34];
                    if P::M == 30 {
                        digest_buf[..30].copy_from_slice(&h_msg_shake::<30>(&r, &pk_seed_b, &pk_root_b, ctx, msg));
                    } else {
                        digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &pk_seed_b, &pk_root_b, ctx, msg));
                    }
                    let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
                        parse_digest_arrays::<P>(&digest_buf[..P::M]);
                    let meta = VerifyShakeMeta {
                        pk_seed_bi: [to_bi_u64(pk_seed_n[0]), to_bi_u64(pk_seed_n[1])],
                        pk_root: pk_root_n,
                        idx_tree,
                        idx_leaf,
                        _pad: 0,
                        fors_indices,
                        layer_trees,
                        layer_leaves,
                    };
                    let idx_out = dest_off + local;
                    unsafe {
                        ptr::write((meta_base as *mut VerifyShakeMeta).add(idx_out), meta);
                        ptr::copy_nonoverlapping(
                            sig.as_ptr().add(N),
                            (sig_base as *mut u8).add(idx_out * raw_sig_bytes),
                            raw_sig_bytes,
                        );
                    }
                });
            };

            if b >= 1536 {
                let b0 = 768usize.min(b / 2);
                stage_slice(&chunk[..b0], 0);
                self.enqueue_shake_subchunk::<P>(b0, 0, 0, sig_nodes_per_item, fors_nodes);
                stage_slice(&chunk[b0..], b0);
                self.enqueue_shake_subchunk::<P>(b - b0, 1, b0, sig_nodes_per_item, fors_nodes);
            } else {
                stage_slice(chunk, 0);
                self.enqueue_shake_subchunk::<P>(b, 0, 0, sig_nodes_per_item, fors_nodes);
            }

            if cpu_offset < cpu_indices.len() {
                let cpu_share = ((cpu_indices.len() * b) / gpu_indices.len().max(1)).max(1);
                let end = (cpu_offset + cpu_share).min(cpu_indices.len());
                let slice_idx = &cpu_indices[cpu_offset..end];
                let sub_items: Vec<_> = slice_idx.iter().map(|&orig| items[orig]).collect();
                let sub_res = crate::slh_shake::verify_batch_shake::<P>(pool, &sub_items);
                for (k, &orig) in slice_idx.iter().enumerate() {
                    results[orig] = sub_res[k];
                }
                cpu_offset = end;
            }

            self.api.sync(self.stream);
            let v_ptr = self.buf_verdicts as *const u8;
            for (local, &orig) in chunk.iter().enumerate() {
                results[orig] = unsafe { *v_ptr.add(local) != 0 };
            }
        }

        if cpu_offset < cpu_indices.len() {
            let slice_idx = &cpu_indices[cpu_offset..];
            let sub_items: Vec<_> = slice_idx.iter().map(|&orig| items[orig]).collect();
            let sub_res = crate::slh_shake::verify_batch_shake::<P>(pool, &sub_items);
            for (k, &orig) in slice_idx.iter().enumerate() {
                results[orig] = sub_res[k];
            }
        }
        results
    }
}
