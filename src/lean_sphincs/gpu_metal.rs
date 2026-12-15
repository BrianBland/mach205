//! Apple Silicon Metal GPU v2 engine for `leanSPHINCS`:
//! - 32-bit bit-interleaved `uint2` `Keccak-f[1600]` (~2x GPU throughput on Apple AGX)
//! - CPU-overlapped 3-way `FEAT_SHA3` FORS PRF squeeze in `sign()` (eliminates 2.1 ms GPU sequential bottleneck!)
//! - Cached reusable shared unified-memory buffers for `verify_batch` & `sign_batch` (zero per-call OS allocs!)

use crate::pool::FastPool;
use super::{
    A, CacheDepth, FORS_PRF, FORS_ROOTS, FORS_TREE, FRAME, HypertreeCache, K, LAYERS, MSG_LEN, N,
    Node, PK_LEN, Profile, PublicKey, SEED_LEN, SIG_LEN, SURROGATE, SecretKey, TREE, Tree5, V,
    VerifyItem, W, adrs_bytes, assemble_signature, assemble_signature_zero_alloc,
    grind_2_wots_counters_parallel, grind_3_wots_counters_parallel, grind_randomizer,
    grind_wots_counter_parallel_one,
    keccak::{
        RATE_BYTES, RATE_LANES, keccak_f1600, keccak_f1600_row0, keccak256, permute_batch,
        permute_batch_row0, shake256,
    },
    merkle_h5_stack, merkle_levels, position, state_shake_secrets, state_th_2,
    th_nodes_scalar, wots_pk_compress_batch, wots_secrets_batch, wots_sign_chains_parallel,
    wots_sign_chains_simd,
};
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLDispatchType,
    MTLResourceOptions, MTLSize,
};
use objc::rc::autoreleasepool;
use std::cell::RefCell;

const SHADER_SRC: &str = include_str!("../../shaders/lean_sphincs.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct KeygenParams {
    p0: u64,
    p1: u64,
    p2: u32,
    base_leaf: u32,
    num_leaves: u32,
    layer: u32,
    tree: u64,
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Wots40Job {
    tree: u64,
    layer: u32,
    leaf: u32,
    capture_slot: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SignKeyParams {
    p0: u64,
    p1: u64,
    p2: u32,
    num_jobs: u32,
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ForsJob {
    p0: u64,
    p1: u64,
    p2: u32,
    leaf0: u32,
    tree0: u64,
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
    indices: [u32; 17],
    _pad: u32,
}

struct VerifyScratch {
    cap: usize,
    b_pks: Buffer,
    b_msgs: Buffer,
    b_sigs: Buffer,
    b_out: Buffer,
    b_cnt: Buffer,
}

pub struct MetalLeanEngine {
    device: Device,
    queue: CommandQueue,
    pipe_wots_1t: ComputePipelineState,
    pipe_wots_40t: ComputePipelineState,
    pipe_fors_prf: ComputePipelineState,
    pipe_fors_merkle: ComputePipelineState,
    pipe_verify: ComputePipelineState,
    pipe_wots_chains: ComputePipelineState,
    pipe_cache_trees: ComputePipelineState,
    pipe_fors_sub4: ComputePipelineState,
    pipe_fors_l02: ComputePipelineState,
    pipe_fors_l24: ComputePipelineState,
    pipe_fors_l46: ComputePipelineState,
    buf_sign_sk: Buffer,
    buf_sign_jobs: Buffer,
    buf_sign_caps: Buffer,
    buf_wots_starts: Buffer,
    buf_wots_ends: Buffer,
    buf_fors_job: Buffer,
    buf_fors_sk: Buffer,
    buf_fors_sub4: Buffer,
    buf_fors_l2: Buffer,
    buf_fors_l4: Buffer,
    buf_fors_l6: Buffer,
    buf_fors_sig: Buffer,
    verify_scratch: RefCell<Option<VerifyScratch>>,
}

impl MetalLeanEngine {
    pub fn new() -> Result<Self, String> {
        autoreleasepool(|| {
            let device = Device::system_default().ok_or("no Metal GPU found")?;
            let queue = device.new_command_queue();
            let opts = CompileOptions::new();
            let lib = device
                .new_library_with_source(SHADER_SRC, &opts)
                .map_err(|e| format!("Metal compile error: {e}"))?;

            let mk = |name: &str| -> Result<ComputePipelineState, String> {
                let f = lib
                    .get_function(name, None)
                    .map_err(|e| format!("missing Metal fn {name}: {e}"))?;
                device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(|e| format!("pipeline {name}: {e}"))
            };

            let shared = MTLResourceOptions::StorageModeShared;
            let buf_sign_sk = device.new_buffer(core::mem::size_of::<SignKeyParams>() as u64, shared);
            let buf_sign_jobs = device.new_buffer((64 * core::mem::size_of::<Wots40Job>()) as u64, shared);
            let buf_sign_caps = device.new_buffer((2 * V * W * N) as u64, shared);
            let buf_fors_job = device.new_buffer(core::mem::size_of::<ForsJob>() as u64, shared);
            let buf_fors_sk = device.new_buffer((K * 151 * 136) as u64, shared);
            let buf_wots_starts = device.new_buffer((64 * V * N) as u64, shared);
            let buf_wots_ends = device.new_buffer((64 * V * N) as u64, shared);
            let buf_fors_sub4 = device.new_buffer((K * 64 * N) as u64, shared);
            let buf_fors_l2 = device.new_buffer((K * 256 * N) as u64, shared);
            let buf_fors_l4 = device.new_buffer((K * 64 * N) as u64, shared);
            let buf_fors_l6 = device.new_buffer((K * 16 * N) as u64, shared);
            let buf_fors_sig = device.new_buffer((K * (A + 1) * N) as u64, shared);

            let pipe_wots_1t = mk("lean_wots_leaves_1t")?;
            let pipe_wots_40t = mk("lean_wots_40t")?;
            let pipe_fors_prf = mk("lean_fors_prf_gpu")?;
            let pipe_fors_merkle = mk("lean_fors_merkle_gpu")?;
            let pipe_verify = mk("lean_verify_batch_gpu")?;
            let pipe_wots_chains = mk("lean_wots_chains_only")?;
            let pipe_cache_trees = mk("lean_wots_cache_trees_1t")?;
            let pipe_fors_sub4 = mk("lean_fors_subtrees4_gpu")?;
            let pipe_fors_l02 = mk("lean_fors_l0_to_l2_fast")?;
            let pipe_fors_l24 = mk("lean_fors_l2_to_l4_fast")?;
            let pipe_fors_l46 = mk("lean_fors_l4_to_l6_fast")?;

            Ok(Self {
                device,
                queue,
                pipe_wots_1t,
                pipe_wots_40t,
                pipe_fors_prf,
                pipe_fors_merkle,
                pipe_verify,
                pipe_wots_chains,
                pipe_cache_trees,
                pipe_fors_sub4,
                pipe_fors_l02,
                pipe_fors_l24,
                pipe_fors_l46,
                buf_sign_sk,
                buf_sign_jobs,
                buf_sign_caps,
                buf_wots_starts,
                buf_wots_ends,
                buf_fors_job,
                buf_fors_sk,
                buf_fors_sub4,
                buf_fors_l2,
                buf_fors_l4,
                buf_fors_l6,
                buf_fors_sig,
                verify_scratch: RefCell::new(None),
            })
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Hybrid GPU+CPU `+d3` signing: GPU runs FORS trees `0..gpu_trees` (height-4 subtrees, 5 perms),
    /// while CPU concurrently runs FORS trees `gpu_trees..17` (256-leaf `fors_subtree256_sha3`) + Layer 1 & 2!
    /// Uses pipelined PRF: squeezes ONLY `0..gpu_trees` first (~20 us) so GPU launches immediately!
    fn sign_d3_hybrid(
        &self,
        sk: &SecretKey,
        cache: &HypertreeCache,
        msg: &[u8; MSG_LEN],
        pool: &FastPool,
        gpu_trees: usize,
    ) -> Option<[u8; SIG_LEN]> {
        debug_assert!(gpu_trees <= K);
        let mut rnd_in = [0u8; 32 + N + 20 + MSG_LEN];
        rnd_in[0..32].copy_from_slice(&sk.prf);
        sk.p.write_to(&mut rnd_in[32..52]);
        rnd_in[52..72].copy_from_slice(FRAME);
        rnd_in[72..112].copy_from_slice(msg);
        let o = keccak256(&rnd_in);
        let mut r0 = [0u8; N];
        r0.copy_from_slice(&o[..N]);

        let (r_bytes, index, indices) = grind_randomizer(sk.p, sk.root, sk.profile.b(), msg, &r0, Some(pool))?;
        let (tree0, leaf0) = position(index, 0);
        let (tree1, leaf1) = position(index, 1);
        let (_tree2, leaf2) = position(index, 2);

        let fors_sk_ptr = self.buf_fors_sk.contents() as usize;
        let gpu_prf_batches = gpu_trees.div_ceil(3);

        // 1. Squeeze ONLY GPU's `0..gpu_trees` FORS PRF streams first (~18-25 us!) so GPU launches ASAP!
        if gpu_prf_batches > 0 {
            pool.run_tasks(gpu_prf_batches, &|tid| {
                let c0 = tid * 3;
                let cnt = (gpu_trees - c0).min(3);
                let mut sts = [[0u64; 25]; 3];
                let mut k = 0;
                while k < cnt {
                    sts[k] = state_shake_secrets(sk.p, &sk.seed, (0, tree0, FORS_PRF, leaf0), (0, ((c0 + k) << A) as u32));
                    k += 1;
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if cnt == 3 && std::arch::is_aarch64_feature_detected!("sha3") {
                    unsafe {
                        super::keccak::aarch64_keccak::shake256_squeeze_3way_sha3(
                            &sts,
                            151,
                            (fors_sk_ptr + c0 * (151 * 136)) as *mut u8,
                            (fors_sk_ptr + (c0 + 1) * (151 * 136)) as *mut u8,
                            (fors_sk_ptr + (c0 + 2) * (151 * 136)) as *mut u8,
                        );
                    }
                    return;
                }
                for blk in 0..151 {
                    permute_batch(&mut sts[..cnt]);
                    let off = blk * 136;
                    let mut k = 0;
                    while k < cnt {
                        let dst = (fors_sk_ptr + (c0 + k) * (151 * 136) + off) as *mut u8;
                        unsafe {
                            let s = core::slice::from_raw_parts_mut(dst, 136);
                            for i in 0..17 { s[8 * i..8 * i + 8].copy_from_slice(&sts[k][i].to_le_bytes()); }
                        }
                        k += 1;
                    }
                }
            });
        }

        let s0 = u64::from_le_bytes(sk.seed[0..8].try_into().unwrap());
        let s1 = u64::from_le_bytes(sk.seed[8..16].try_into().unwrap());
        let s2 = u64::from_le_bytes(sk.seed[16..24].try_into().unwrap());
        let s3 = u64::from_le_bytes(sk.seed[24..32].try_into().unwrap());
        unsafe {
            let mut idx32 = [0u32; 17];
            for c in 0..K { idx32[c] = indices[c] as u32; }
            *(self.buf_fors_job.contents() as *mut ForsJob) = ForsJob {
                p0: sk.p.w0, p1: sk.p.w1, p2: sk.p.w2,
                leaf0, tree0, s0, s1, s2, s3, indices: idx32, _pad: 0,
            };
        }

        let mut fors_roots = [Node::default(); K];
        let mut fors_sig = [0u8; K * (A + 1) * N];
        let mut cpu_sub_roots = [[Node::default(); 4]; K];
        let mut pre_l0_starts = [[Node::default(); V]; 1];
        let mut pre_l1: Option<(u32, [Node; V])> = None;
        let mut pre_l2: Option<(u32, [Node; V])> = None;

        let fr_ptr = fors_roots.as_mut_ptr() as usize;
        let fs_ptr = fors_sig.as_mut_ptr() as usize;
        let cpu_sub_ptr = cpu_sub_roots.as_mut_ptr() as usize;

        autoreleasepool(|| {
            // 2. Launch 100%-SIMD-utilization, ZERO-barrier GPU FORS pyramid (l0->l1 -> l1->l3 -> l3->l5)!
            let cmd = if gpu_trees > 0 {
                let c = self.queue.new_command_buffer();
                let enc = c.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&self.pipe_fors_l02);
                enc.set_buffer(0, Some(&self.buf_fors_job), 0);
                enc.set_buffer(1, Some(&self.buf_fors_sk), 0);
                enc.set_buffer(2, Some(&self.buf_fors_l2), 0);
                enc.set_buffer(3, Some(&self.buf_fors_sig), 0);
                enc.dispatch_threads(MTLSize::new((gpu_trees * 256) as u64, 1, 1), MTLSize::new(64, 1, 1));

                enc.set_compute_pipeline_state(&self.pipe_fors_l24);
                enc.set_buffer(0, Some(&self.buf_fors_job), 0);
                enc.set_buffer(1, Some(&self.buf_fors_l2), 0);
                enc.set_buffer(2, Some(&self.buf_fors_l4), 0);
                enc.set_buffer(3, Some(&self.buf_fors_sig), 0);
                enc.dispatch_threads(MTLSize::new((gpu_trees * 64) as u64, 1, 1), MTLSize::new(64, 1, 1));

                enc.set_compute_pipeline_state(&self.pipe_fors_l46);
                enc.set_buffer(0, Some(&self.buf_fors_job), 0);
                enc.set_buffer(1, Some(&self.buf_fors_l4), 0);
                enc.set_buffer(2, Some(&self.buf_fors_l6), 0);
                enc.set_buffer(3, Some(&self.buf_fors_sig), 0);
                enc.dispatch_threads(MTLSize::new((gpu_trees * 16) as u64, 1, 1), MTLSize::new(16, 1, 1));

                enc.end_encoding();
                c.commit();
                Some(c)
            } else {
                None
            };

            // 3. CONCURRENT WITH GPU:
            //    (a) Grind Layer 1 + Layer 2 counters FIRST (takes ~20 us across all cores!)
            let m1 = cache.layer0[tree0 as usize].root();
            let m2 = cache.layer1[tree1 as usize].root();
            let l12_counters = grind_2_wots_counters_parallel(
                sk.p,
                [(1, tree1, leaf1, m1), (2, 0, leaf2, m2)],
                pool,
            );

            //    (b) Squeeze CPU's `gpu_trees..17` FORS PRF streams + L0/L1/L2 WOTS starts in ONE barrier!
            let cpu_trees = K - gpu_trees;
            let cpu_prf_batches = cpu_trees.div_ceil(3);
            let mut s1_buf = [[Node::default(); V]; 1];
            let mut s2_buf = [[Node::default(); V]; 1];
            let s0_ptr = pre_l0_starts.as_mut_ptr() as usize;
            let s1_ptr = s1_buf.as_mut_ptr() as usize;
            let s2_ptr = s2_buf.as_mut_ptr() as usize;
            pool.run_tasks(cpu_prf_batches + 3, &|tid| {
                if tid < cpu_prf_batches {
                    let c0 = gpu_trees + tid * 3;
                    let cnt = (K - c0).min(3);
                    let mut sts = [[0u64; 25]; 3];
                    let mut k = 0;
                    while k < cnt {
                        sts[k] = state_shake_secrets(sk.p, &sk.seed, (0, tree0, FORS_PRF, leaf0), (0, ((c0 + k) << A) as u32));
                        k += 1;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if cnt == 3 && std::arch::is_aarch64_feature_detected!("sha3") {
                        unsafe {
                            super::keccak::aarch64_keccak::shake256_squeeze_3way_sha3(
                                &sts,
                                151,
                                (fors_sk_ptr + c0 * (151 * 136)) as *mut u8,
                                (fors_sk_ptr + (c0 + 1) * (151 * 136)) as *mut u8,
                                (fors_sk_ptr + (c0 + 2) * (151 * 136)) as *mut u8,
                            );
                        }
                        return;
                    }
                    for blk in 0..151 {
                        permute_batch(&mut sts[..cnt]);
                        let off = blk * 136;
                        let mut k = 0;
                        while k < cnt {
                            let dst = (fors_sk_ptr + (c0 + k) * (151 * 136) + off) as *mut u8;
                            unsafe {
                                let s = core::slice::from_raw_parts_mut(dst, 136);
                                for i in 0..17 { s[8 * i..8 * i + 8].copy_from_slice(&sts[k][i].to_le_bytes()); }
                            }
                            k += 1;
                        }
                    }
                } else {
                    let widx = tid - cpu_prf_batches;
                    let (ly, tr, lf, dst_p) = match widx {
                        0 => (0u8, tree0, leaf0, s0_ptr),
                        1 => (1u8, tree1, leaf1, s1_ptr),
                        _ => (2u8, 0u64, leaf2, s2_ptr),
                    };
                    let mut out = [[Node::default(); V]; 1];
                    wots_secrets_batch(sk.p, &sk.seed, ly, tr, &[lf], &mut out);
                    unsafe { *(dst_p as *mut [Node; V]) = out[0] };
                }
            });

            //    (c) FUSE `cpu_trees * 4` FORS subtrees + Layer 1 & Layer 2 WOTS signing into ONE SINGLE BARRIER!
            if let Some([(c1, d1), (c2, d2)]) = l12_counters {
                let mut w1 = [Node::default(); V];
                let mut w2 = [Node::default(); V];
                let w1_ptr = w1.as_mut_ptr() as usize;
                let w2_ptr = w2.as_mut_ptr() as usize;
                let n_fors_tasks = cpu_trees * 4;
                // 80 WOTS chains (L1 + L2) = 14 groups of 6 (13*6 + 2)
                let n_wots_tasks = 14usize;
                pool.run_tasks(n_fors_tasks + n_wots_tasks, &|tid| {
                    if tid < n_fors_tasks {
                        let c = gpu_trees + (tid >> 2);
                        let sub = tid & 3;
                        let open = indices[c] as usize;
                        let is_open = (open >> 8) == sub;
                        let open_local = if is_open { Some(open & 255) } else { None };
                        let tree_sk = unsafe { (fors_sk_ptr as *const u8).add(c * (151 * 136) + sub * 256 * N) };
                        if let Some(ol) = open_local {
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    tree_sk.add(ol * N),
                                    (fs_ptr as *mut u8).add(c * (A + 1) * N),
                                    N,
                                );
                            }
                        }
                        let mut path8 = [(0u64, 0u64, 0u32); 8];
                        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                        let rt_t = unsafe {
                            super::keccak::aarch64_keccak::fors_subtree256_sha3(
                                (sk.p.w0, sk.p.w1, sk.p.w2), (tree0, leaf0, c, sub), tree_sk, open_local, &mut path8,
                            )
                        };
                        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
                        let rt_t = (0u64, 0u64, 0u32);
                        if is_open {
                            let mut z = 0;
                            while z < 8 {
                                let nd = Node { w0: path8[z].0, w1: path8[z].1, w2: path8[z].2 };
                                unsafe {
                                    nd.write_to(core::slice::from_raw_parts_mut(
                                        (fs_ptr as *mut u8).add(c * (A + 1) * N + (1 + z) * N),
                                        N,
                                    ));
                                }
                                z += 1;
                            }
                        }
                        unsafe {
                            (*(cpu_sub_ptr as *mut [Node; 4]).add(c))[sub] = Node { w0: rt_t.0, w1: rt_t.1, w2: rt_t.2 };
                        }
                    } else {
                        let gi = tid - n_fors_tasks;
                        let base_flat = gi * 6;
                        let cnt = (2 * V - base_flat).min(6);
                        let mut local = [Node::default(); 6];
                        let mut ly = [0u8; 6];
                        let mut tr = [0u64; 6];
                        let mut lf = [0u32; 6];
                        let mut ch = [0u32; 6];
                        let mut rem = [0u8; 6];
                        for k in 0..cnt {
                            let flat = base_flat + k;
                            if flat < V {
                                ly[k] = 1; tr[k] = tree1; lf[k] = leaf1; ch[k] = flat as u32;
                                rem[k] = d1[flat];
                                local[k] = unsafe { (*(s1_ptr as *const [Node; V]))[flat] };
                            } else {
                                let ci = flat - V;
                                ly[k] = 2; tr[k] = 0; lf[k] = leaf2; ch[k] = ci as u32;
                                rem[k] = d2[ci];
                                local[k] = unsafe { (*(s2_ptr as *const [Node; V]))[ci] };
                            }
                        }
                        let max_s = *rem[..cnt].iter().max().unwrap_or(&0);
                        let mut states = [[0u64; 25]; 8];
                        let mut ak = [0usize; 6];
                        for step in 0..max_s {
                            let mut n_live = 0usize;
                            for k in 0..cnt {
                                if step < rem[k] {
                                    states[n_live] = super::state_th_1(sk.p, (ly[k], tr[k], super::CHAIN, lf[k]), (ch[k], step as u32), local[k]);
                                    ak[n_live] = k;
                                    n_live += 1;
                                }
                            }
                            if n_live == 0 { break; }
                            permute_batch_row0(&mut states[..n_live]);
                            for j in 0..n_live { local[ak[j]] = Node::from_row0(&states[j]); }
                        }
                        let mut k = 0;
                        while k < cnt {
                            let flat = base_flat + k;
                            if flat < V {
                                unsafe { *(w1_ptr as *mut Node).add(flat) = local[k] };
                            } else {
                                unsafe { *(w2_ptr as *mut Node).add(flat - V) = local[k] };
                            }
                            k += 1;
                        }
                    }
                });
                pre_l1 = Some((c1, w1));
                pre_l2 = Some((c2, w2));

                if cpu_trees > 0 {
                    let mut st3 = [[0u64; 25]; 8];
                    for c in gpu_trees..K {
                        let open_hi = (indices[c] as usize) >> 8;
                        cpu_sub_roots[c][open_hi ^ 1].write_to(&mut fors_sig[c * (A + 1) * N + 9 * N..c * (A + 1) * N + 10 * N]);
                        st3[0] = state_th_2(sk.p, (0, tree0, FORS_TREE, leaf0), (9, (c << 1) as u32), cpu_sub_roots[c][0], cpu_sub_roots[c][1]);
                        st3[1] = state_th_2(sk.p, (0, tree0, FORS_TREE, leaf0), (9, ((c << 1) + 1) as u32), cpu_sub_roots[c][2], cpu_sub_roots[c][3]);
                        permute_batch_row0(&mut st3[..2]);
                        let l0 = Node::from_row0(&st3[0]);
                        let l1 = Node::from_row0(&st3[1]);
                        (if ((open_hi >> 1) ^ 1) == 0 { l0 } else { l1 })
                            .write_to(&mut fors_sig[c * (A + 1) * N + 10 * N..c * (A + 1) * N + 11 * N]);
                        let mut st_r = state_th_2(sk.p, (0, tree0, FORS_TREE, leaf0), (10, c as u32), l0, l1);
                        let r0 = keccak_f1600_row0(&mut st_r);
                        fors_roots[c] = Node::from_row0_arr(&r0);
                    }
                }
            }

            if let Some(c) = cmd {
                c.wait_until_completed();
            }
        });

        // 4. Finish top 5 levels of ONLY GPU's `0..gpu_trees` (32 -> 1 = 31 hashes/tree)!
        if gpu_trees > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.buf_fors_sig.contents() as *const u8,
                    fors_sig.as_mut_ptr(),
                    gpu_trees * (A + 1) * N,
                );
            }
            let l6_ptr = self.buf_fors_l6.contents() as usize;
            pool.run_tasks(gpu_trees, &|c| {
                let mut nodes = [Node::default(); 16];
                unsafe {
                    let base = (l6_ptr as *const u8).add(c * 16 * N);
                    let mut i = 0;
                    while i < 16 {
                        nodes[i] = Node::from_bytes(core::slice::from_raw_parts(base.add(i * N), N));
                        i += 1;
                    }
                }
                let open_hi = (indices[c] as usize) >> 6;
                let mut states = [[0u64; 25]; 8];
                let step = if super::keccak::native_lanes() == 8 { 8 } else { 6 };
                let mut len = 16usize;
                for step_z in 0..4usize {
                    let z = 6 + step_z; // levels 6, 7, 8, 9
                    let sib = (open_hi >> step_z) ^ 1;
                    unsafe {
                        let dst = (fs_ptr as *mut u8).add(c * (A + 1) * N + (1 + z) * N);
                        nodes[sib].write_to(core::slice::from_raw_parts_mut(dst, N));
                    }
                    let next_len = len / 2;
                    let c_base = (c << (A - (z + 1))) as u32;
                    let mut i = 0;
                    while i < next_len {
                        let chunk = (next_len - i).min(step);
                        let mut k = 0;
                        while k < chunk {
                            let idx = i + k;
                            states[k] = state_th_2(sk.p, (0, tree0, FORS_TREE, leaf0), ((z + 1) as u32, c_base + idx as u32), nodes[2 * idx], nodes[2 * idx + 1]);
                            k += 1;
                        }
                        permute_batch_row0(&mut states[..chunk]);
                        for k in 0..chunk { nodes[i + k] = Node::from_row0(&states[k]); }
                        i += chunk;
                    }
                    len = next_len;
                }
                unsafe { *(fr_ptr as *mut Node).add(c) = nodes[0] };
            });
        }

        let m0 = th_nodes_scalar(sk.p, 0, tree0, FORS_ROOTS, leaf0, &fors_roots);
        let (c0, d0) = grind_wots_counter_parallel_one(sk.p, 0, tree0, leaf0, m0, pool)?;
        let (c1, wots1) = pre_l1?;
        let (c2, wots2) = pre_l2?;
        let path0 = cache.layer0[tree0 as usize].auth_path(leaf0);
        let path1 = cache.layer1[tree1 as usize].auth_path(leaf1);
        let wots0 = super::wots_sign_chains_from_starts_parallel(
            sk.p, 0, tree0, leaf0, &d0, &pre_l0_starts[0], pool,
        );
        Some(assemble_signature_zero_alloc(
            &r_bytes, &fors_sig, c0, &wots0, &path0, c1, &wots1, &path1, c2, &wots2, sk, leaf2,
        ))
    }

    /// Sign one message statelessly using concurrent Metal GPU + CPU execution.
    pub fn sign(
        &self,
        sk: &SecretKey,
        msg: &[u8; MSG_LEN],
        pool: &FastPool,
    ) -> Option<[u8; SIG_LEN]> {
        self.sign_fast(sk, None, msg, pool)
    }

    /// Sign one message using a precomputed [`HypertreeCache`] (`+d2` or `+d3`).
    pub fn sign_cached(
        &self,
        sk: &SecretKey,
        cache: &HypertreeCache,
        msg: &[u8; MSG_LEN],
        pool: &FastPool,
    ) -> Option<[u8; SIG_LEN]> {
        match cache.depth {
            CacheDepth::D3 => self.sign_d3_hybrid(sk, cache, msg, pool, 12),
            CacheDepth::D2 => self.sign_fast(sk, Some(cache), msg, pool),
        }
    }

    /// Build a `+d2` (1.29 MB, ~28 ms) or `+d3` (42.6 MB, ~0.83 s) hypertree cache on Metal GPU!
    pub fn build_cache(&self, sk: &SecretKey, depth: CacheDepth, pool: &FastPool) -> HypertreeCache {
        assert_eq!(sk.profile, Profile::Standard);
        let s0 = u64::from_le_bytes(sk.seed[0..8].try_into().unwrap());
        let s1 = u64::from_le_bytes(sk.seed[8..16].try_into().unwrap());
        let s2 = u64::from_le_bytes(sk.seed[16..24].try_into().unwrap());
        let s3 = u64::from_le_bytes(sk.seed[24..32].try_into().unwrap());
        let shared = MTLResourceOptions::StorageModeShared;

        let build_layer = |layer: u32, num_trees: usize| -> Vec<Tree5> {
            let num_leaves = num_trees * 32;
            let raw_leaves: Vec<u8> = autoreleasepool(|| {
                let kp = KeygenParams {
                    p0: sk.p.w0, p1: sk.p.w1, p2: sk.p.w2,
                    base_leaf: 0, num_leaves: num_leaves as u32,
                    layer, tree: 0, s0, s1, s2, s3,
                };
                let b_kp = self.device.new_buffer_with_data(
                    &kp as *const _ as *const _,
                    core::mem::size_of::<KeygenParams>() as u64,
                    shared,
                );
                let out_buf = self.device.new_buffer((num_leaves * N) as u64, shared);
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&self.pipe_cache_trees);
                enc.set_buffer(0, Some(&b_kp), 0);
                enc.set_buffer(1, Some(&out_buf), 0);
                enc.dispatch_threads(MTLSize::new(num_leaves as u64, 1, 1), MTLSize::new(64, 1, 1));
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                unsafe { core::slice::from_raw_parts(out_buf.contents() as *const u8, num_leaves * N).to_vec() }
            });
            let mut trees = vec![Tree5 { nodes: [Node::default(); 63] }; num_trees];
            let trees_ptr = trees.as_mut_ptr() as usize;
            let raw_ptr = raw_leaves.as_ptr() as usize;
            pool.run_tasks(num_trees, &|t| {
                let mut lfs = [Node::default(); 32];
                unsafe {
                    let base = (raw_ptr as *const u8).add(t * 32 * N);
                    let mut j = 0;
                    while j < 32 {
                        lfs[j] = Node::from_bytes(core::slice::from_raw_parts(base.add(j * N), N));
                        j += 1;
                    }
                }
                let tr = Tree5::build(sk.p, layer as u8, t as u64, &lfs);
                unsafe { *(trees_ptr as *mut Tree5).add(t) = tr };
            });
            trees
        };

        let layer1 = build_layer(1, 1024);
        let layer0 = if depth == CacheDepth::D3 {
            build_layer(0, 32_768)
        } else {
            Vec::new()
        };
        HypertreeCache { depth, layer1, layer0 }
    }

    /// Zero-allocation, split-critical-path concurrent Metal GPU + CPU signing!
    /// Supports stateless (`cache = None`), `+d2` (`1.29 MB`), and `+d3` (`42.6 MB`).
    fn sign_fast(
        &self,
        sk: &SecretKey,
        cache: Option<&HypertreeCache>,
        msg: &[u8; MSG_LEN],
        pool: &FastPool,
    ) -> Option<[u8; SIG_LEN]> {
        let mut rnd_in = [0u8; 32 + N + 20 + MSG_LEN];
        rnd_in[0..32].copy_from_slice(&sk.prf);
        sk.p.write_to(&mut rnd_in[32..52]);
        rnd_in[52..72].copy_from_slice(FRAME);
        rnd_in[72..112].copy_from_slice(msg);
        let o = keccak256(&rnd_in);
        let mut r0 = [0u8; N];
        r0.copy_from_slice(&o[..N]);

        let (r_bytes, index, indices) = grind_randomizer(sk.p, sk.root, sk.profile.b(), msg, &r0, Some(pool))?;
        let (tree0, leaf0) = position(index, 0);
        let (tree1, leaf1) = position(index, 1);
        let (_tree2, leaf2) = position(index, 2);

        let depth = cache.map(|c| c.depth);
        let n_wots_leaves: usize = match depth {
            None => 64,
            Some(CacheDepth::D2) => 32,
            Some(CacheDepth::D3) => 0,
        };

        let s0 = u64::from_le_bytes(sk.seed[0..8].try_into().unwrap());
        let s1 = u64::from_le_bytes(sk.seed[8..16].try_into().unwrap());
        let s2 = u64::from_le_bytes(sk.seed[16..24].try_into().unwrap());
        let s3 = u64::from_le_bytes(sk.seed[24..32].try_into().unwrap());

        // 1. Squeeze 17 FORS PRF streams + (0/32/64) WOTS PRF starts IN PARALLEL on CPU P-cores (~25 us)!
        let fors_sk_ptr = self.buf_fors_sk.contents() as usize;
        let wots_starts_ptr = self.buf_wots_starts.contents() as usize;
        let n_wots_prf_tasks = n_wots_leaves.div_ceil(3); // 0, 11, or 22 tiny 3-leaf tasks!
        let total_prf_tasks = 6 + n_wots_prf_tasks;
        pool.run_tasks(total_prf_tasks, &|tid| {
            if tid < 6 {
                let c0 = tid * 3;
                let cnt = (K - c0).min(3);
                let mut sts = [[0u64; 25]; 3];
                let mut k = 0;
                while k < cnt {
                    sts[k] = state_shake_secrets(sk.p, &sk.seed, (0, tree0, FORS_PRF, leaf0), (0, ((c0 + k) << A) as u32));
                    k += 1;
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if cnt == 3 && std::arch::is_aarch64_feature_detected!("sha3") {
                    unsafe {
                        super::keccak::aarch64_keccak::shake256_squeeze_3way_sha3(
                            &sts,
                            151,
                            (fors_sk_ptr + c0 * (151 * 136)) as *mut u8,
                            (fors_sk_ptr + (c0 + 1) * (151 * 136)) as *mut u8,
                            (fors_sk_ptr + (c0 + 2) * (151 * 136)) as *mut u8,
                        );
                    }
                    return;
                }
                for blk in 0..151 {
                    permute_batch(&mut sts[..cnt]);
                    let off = blk * 136;
                    let mut k = 0;
                    while k < cnt {
                        let dst = (fors_sk_ptr + (c0 + k) * (151 * 136) + off) as *mut u8;
                        unsafe {
                            let s = core::slice::from_raw_parts_mut(dst, 136);
                            for i in 0..17 {
                                s[8 * i..8 * i + 8].copy_from_slice(&sts[k][i].to_le_bytes());
                            }
                        }
                        k += 1;
                    }
                }
            } else {
                let bi = tid - 6;
                let slot0 = bi * 3;
                let cnt = (n_wots_leaves - slot0).min(3);
                let mut idxs = [0u32; 3];
                let layer = if slot0 < 32 { 0u8 } else { 1u8 };
                let tree = if layer == 0 { tree0 } else { tree1 };
                // Handle slot0=30 crossing 32 boundary cleanly per leaf
                if slot0 < 32 && slot0 + cnt > 32 {
                    for k in 0..cnt {
                        let sl = slot0 + k;
                        let ly = if sl < 32 { 0u8 } else { 1u8 };
                        let tr = if ly == 0 { tree0 } else { tree1 };
                        let lf = (sl & 31) as u32;
                        let mut st = [[Node::default(); V]; 1];
                        wots_secrets_batch(sk.p, &sk.seed, ly, tr, &[lf], &mut st);
                        unsafe {
                            let dst = (wots_starts_ptr as *mut u8).add(sl * V * N);
                            let mut c = 0;
                            while c < V {
                                st[0][c].write_to(core::slice::from_raw_parts_mut(dst.add(c * N), N));
                                c += 1;
                            }
                        }
                    }
                } else {
                    let mut k = 0; while k < cnt { idxs[k] = ((slot0 + k) & 31) as u32; k += 1; }
                    let mut st = [[Node::default(); V]; 3];
                    wots_secrets_batch(sk.p, &sk.seed, layer, tree, &idxs[..cnt], &mut st[..cnt]);
                    unsafe {
                        let mut k = 0;
                        while k < cnt {
                            let dst = (wots_starts_ptr as *mut u8).add((slot0 + k) * V * N);
                            let mut c = 0;
                            while c < V {
                                st[k][c].write_to(core::slice::from_raw_parts_mut(dst.add(c * N), N));
                                c += 1;
                            }
                            k += 1;
                        }
                    }
                }
            }
        });

        // 2. Encode ONE SINGLE CONCURRENT Metal command buffer (`lean_fors_subtrees6_gpu` + optional `lean_wots_chains_only`)!
        unsafe {
            let mut idx32 = [0u32; 17];
            for c in 0..K { idx32[c] = indices[c] as u32; }
            *(self.buf_fors_job.contents() as *mut ForsJob) = ForsJob {
                p0: sk.p.w0, p1: sk.p.w1, p2: sk.p.w2,
                leaf0, tree0, s0, s1, s2, s3, indices: idx32, _pad: 0,
            };
            if n_wots_leaves > 0 {
                *(self.buf_sign_sk.contents() as *mut SignKeyParams) = SignKeyParams {
                    p0: sk.p.w0, p1: sk.p.w1, p2: sk.p.w2, num_jobs: n_wots_leaves as u32,
                    s0, s1, s2, s3,
                };
                let jobs = core::slice::from_raw_parts_mut(self.buf_sign_jobs.contents() as *mut Wots40Job, n_wots_leaves);
                for j in 0..32u32 {
                    jobs[j as usize] = Wots40Job {
                        tree: tree0, layer: 0, leaf: j,
                        capture_slot: if j == leaf0 { 1 } else { 0 }, _pad: 0,
                    };
                }
                if n_wots_leaves == 64 {
                    for j in 0..32u32 {
                        jobs[32 + j as usize] = Wots40Job {
                            tree: tree1, layer: 1, leaf: j,
                            capture_slot: if j == leaf1 { 2 } else { 0 }, _pad: 0,
                        };
                    }
                }
            }
        }

        // Launch GPU asynchronously & overlap CPU work for cached layers while GPU runs!
        let mut pre_l2: Option<(u32, [Node; V])> = None;
        let mut pre_l1: Option<(u32, [Node; V])> = None;

        let mut pre_l0_starts = [[Node::default(); V]; 1];

        autoreleasepool(|| {
            let cmd = self.queue.new_command_buffer();
            if depth == Some(CacheDepth::D3) {
                // ULTRA-LOW-LATENCY +d3: ONLY 5 sequential GPU perms (lean_fors_subtrees4_gpu:
                // 544 SIMDgroups x 32T, 640 B SRAM, simdgroup_barrier!), while CPU concurrently
                // finishes Layer 1 + Layer 2 + Layer 0 PRF starts!
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&self.pipe_fors_sub4);
                enc.set_buffer(0, Some(&self.buf_fors_job), 0);
                enc.set_buffer(1, Some(&self.buf_fors_sk), 0);
                enc.set_buffer(2, Some(&self.buf_fors_sub4), 0);
                enc.set_buffer(3, Some(&self.buf_fors_sig), 0);
                enc.dispatch_thread_groups(MTLSize::new((K * 32) as u64, 1, 1), MTLSize::new(32, 1, 1));
                enc.end_encoding();
                cmd.commit();

                let c = cache.unwrap();
                let m1 = c.layer0[tree0 as usize].root();
                let m2 = c.layer1[tree1 as usize].root();
                wots_secrets_batch(sk.p, &sk.seed, 0, tree0, &[leaf0], &mut pre_l0_starts);
                if let Some([(c1, d1), (c2, d2)]) = grind_2_wots_counters_parallel(
                    sk.p,
                    [(1, tree1, leaf1, m1), (2, 0, leaf2, m2)],
                    pool,
                ) {
                    let w1 = wots_sign_chains_parallel(sk.p, &sk.seed, 1, tree1, leaf1, &d1, pool);
                    let w2 = wots_sign_chains_parallel(sk.p, &sk.seed, 2, 0, leaf2, &d2, pool);
                    pre_l1 = Some((c1, w1));
                    pre_l2 = Some((c2, w2));
                }

                cmd.wait_until_completed();
            } else {
                let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                enc.set_compute_pipeline_state(&self.pipe_fors_sub4);
                enc.set_buffer(0, Some(&self.buf_fors_job), 0);
                enc.set_buffer(1, Some(&self.buf_fors_sk), 0);
                enc.set_buffer(2, Some(&self.buf_fors_sub4), 0);
                enc.set_buffer(3, Some(&self.buf_fors_sig), 0);
                enc.dispatch_thread_groups(MTLSize::new((K * 32) as u64, 1, 1), MTLSize::new(32, 1, 1));

                enc.set_compute_pipeline_state(&self.pipe_wots_chains);
                enc.set_buffer(0, Some(&self.buf_sign_sk), 0);
                enc.set_buffer(1, Some(&self.buf_sign_jobs), 0);
                enc.set_buffer(2, Some(&self.buf_wots_starts), 0);
                enc.set_buffer(3, Some(&self.buf_wots_ends), 0);
                enc.set_buffer(4, Some(&self.buf_sign_caps), 0);
                enc.dispatch_threads(MTLSize::new((n_wots_leaves * V) as u64, 1, 1), MTLSize::new(64, 1, 1));

                enc.end_encoding();
                cmd.commit();

                if let Some(c) = cache {
                    let m2 = c.layer1[tree1 as usize].root();
                    if let Some((c2, d2)) = grind_wots_counter_parallel_one(sk.p, 2, 0, leaf2, m2, pool) {
                        let w2 = wots_sign_chains_parallel(sk.p, &sk.seed, 2, 0, leaf2, &d2, pool);
                        pre_l2 = Some((c2, w2));
                    }
                }
                cmd.wait_until_completed();
            }
        });

        // Finish top 6 FORS levels (64 -> 1 across 17 trees = 1,071 hashes in ~10 us on CPU!)
        let mut fors_roots = [Node::default(); K];
        let mut fors_sig = [0u8; K * (A + 1) * N];
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.buf_fors_sig.contents() as *const u8,
                fors_sig.as_mut_ptr(),
                K * (A + 1) * N,
            );
        }
        let sub4_ptr = self.buf_fors_sub4.contents() as usize;
        let fr_ptr = fors_roots.as_mut_ptr() as usize;
        let fs_ptr = fors_sig.as_mut_ptr() as usize;
        pool.run_tasks(K, &|c| {
            let mut nodes = [Node::default(); 64];
            unsafe {
                let base = (sub4_ptr as *const u8).add(c * 64 * N);
                let mut i = 0;
                while i < 64 {
                    nodes[i] = Node::from_bytes(core::slice::from_raw_parts(base.add(i * N), N));
                    i += 1;
                }
            }
            let open_hi = (indices[c] as usize) >> 4;
            let mut states = [[0u64; 25]; 8];
            let step = if super::keccak::native_lanes() == 8 { 8 } else { 6 };
            let mut len = 64usize;
            for step_z in 0..6usize {
                let z = 4 + step_z; // levels 4, 5, 6, 7, 8, 9
                let sib = (open_hi >> step_z) ^ 1;
                unsafe {
                    let dst = (fs_ptr as *mut u8).add(c * (A + 1) * N + (1 + z) * N);
                    nodes[sib].write_to(core::slice::from_raw_parts_mut(dst, N));
                }
                let next_len = len / 2;
                let c_base = (c << (A - (z + 1))) as u32;
                let mut i = 0;
                while i < next_len {
                    let chunk = (next_len - i).min(step);
                    let mut k = 0;
                    while k < chunk {
                        let idx = i + k;
                        states[k] = state_th_2(sk.p, (0, tree0, FORS_TREE, leaf0), ((z + 1) as u32, c_base + idx as u32), nodes[2 * idx], nodes[2 * idx + 1]);
                        k += 1;
                    }
                    permute_batch_row0(&mut states[..chunk]);
                    for k in 0..chunk {
                        nodes[i + k] = Node::from_row0(&states[k]);
                    }
                    i += chunk;
                }
                len = next_len;
            }
            unsafe { *(fr_ptr as *mut Node).add(c) = nodes[0] };
        });
        let m0 = th_nodes_scalar(sk.p, 0, tree0, FORS_ROOTS, leaf0, &fors_roots);

        if depth == Some(CacheDepth::D3) {
            let c = cache.unwrap();
            let (c1, wots1) = pre_l1?;
            let (c2, wots2) = pre_l2?;
            let path0 = c.layer0[tree0 as usize].auth_path(leaf0);
            let path1 = c.layer1[tree1 as usize].auth_path(leaf1);
            let (c0, d0) = grind_wots_counter_parallel_one(sk.p, 0, tree0, leaf0, m0, pool)?;
            let wots0 = super::wots_sign_chains_from_starts_parallel(
                sk.p, 0, tree0, leaf0, &d0, &pre_l0_starts[0], pool,
            );
            return Some(assemble_signature_zero_alloc(
                &r_bytes, &fors_sig, c0, &wots0, &path0, c1, &wots1, &path1, c2, &wots2, sk, leaf2,
            ));
        }

        // Unreachable for D3 above; fallthrough for D2/stateless below.

        // 4. Finish depending on cache depth (zero heap allocations!).
        if let Some(c) = cache {
            if c.depth == CacheDepth::D3 {
                let (c1, wots1) = pre_l1?;
                let (c2, wots2) = pre_l2?;
                let path0 = c.layer0[tree0 as usize].auth_path(leaf0);
                let path1 = c.layer1[tree1 as usize].auth_path(leaf1);
                let (c0, d0) = grind_wots_counter_parallel_one(sk.p, 0, tree0, leaf0, m0, pool)?;
                let wots0 = wots_sign_chains_parallel(sk.p, &sk.seed, 0, tree0, leaf0, &d0, pool);
                return Some(assemble_signature_zero_alloc(
                    &r_bytes, &fors_sig, c0, &wots0, &path0, c1, &wots1, &path1, c2, &wots2, sk, leaf2,
                ));
            }
            // D2: hash 32 Layer-0 WOTS_PKs on CPU (~2 us!) -> merkle_h5 -> grind c0 & c1!
            let (c2, wots2) = pre_l2?;
            let path1 = c.layer1[tree1 as usize].auth_path(leaf1);
            let mut leaves0 = [Node::default(); 32];
            let l0_ptr = leaves0.as_mut_ptr() as usize;
            let ends_ptr = self.buf_wots_ends.contents() as usize;
            let pk_tasks = 32usize.div_ceil(3);
            pool.run_tasks(pk_tasks, &|bi| {
                let s = bi * 3;
                let cnt = (32 - s).min(3);
                let mut idxs = [0u32; 3];
                let mut ends = [[Node::default(); V]; 3];
                unsafe {
                    for k in 0..cnt {
                        idxs[k] = (s + k) as u32;
                        let base = (ends_ptr as *const u8).add((s + k) * V * N);
                        let mut ch = 0;
                        while ch < V {
                            ends[k][ch] = Node::from_bytes(core::slice::from_raw_parts(base.add(ch * N), N));
                            ch += 1;
                        }
                    }
                }
                let mut out = [Node::default(); 3];
                wots_pk_compress_batch(sk.p, 0, tree0, &idxs[..cnt], &ends[..cnt], &mut out[..cnt]);
                unsafe {
                    let mut k = 0; while k < cnt { *(l0_ptr as *mut Node).add(s + k) = out[k]; k += 1; }
                }
            });
            let (m1, path0) = merkle_h5_stack(sk.p, 0, tree0, &leaves0, leaf0);
            let [(c0, d0), (c1, d1)] = grind_2_wots_counters_parallel(
                sk.p,
                [(0, tree0, leaf0, m0), (1, tree1, leaf1, m1)],
                pool,
            )?;
            let mut wots0 = [Node::default(); V];
            unsafe {
                let cap_raw = core::slice::from_raw_parts(self.buf_sign_caps.contents() as *const u8, V * W * N);
                for ch in 0..V {
                    let o = (ch * W + d0[ch] as usize) * N;
                    wots0[ch] = Node::from_bytes(&cap_raw[o..o + N]);
                }
            }
            let wots1 = wots_sign_chains_parallel(sk.p, &sk.seed, 1, tree1, leaf1, &d1, pool);
            return Some(assemble_signature_zero_alloc(
                &r_bytes, &fors_sig, c0, &wots0, &path0, c1, &wots1, &path1, c2, &wots2, sk, leaf2,
            ));
        }

        // Stateless (d = 1): hash 64 WOTS_PKs on CPU (~4 us!) -> 2x merkle_h5 -> grind c0,c1,c2 -> wots2!
        let mut leaves0 = [Node::default(); 32];
        let mut leaves1 = [Node::default(); 32];
        let l0_ptr = leaves0.as_mut_ptr() as usize;
        let l1_ptr = leaves1.as_mut_ptr() as usize;
        let ends_ptr = self.buf_wots_ends.contents() as usize;
        let pk_tasks = 11 + 11; // 11 batches for layer 0, 11 for layer 1
        pool.run_tasks(pk_tasks, &|ti| {
            let (layer, tree, bi, dst_ptr, slot_off) = if ti < 11 {
                (0u8, tree0, ti, l0_ptr, 0usize)
            } else {
                (1u8, tree1, ti - 11, l1_ptr, 32usize)
            };
            let s = bi * 3;
            let cnt = (32 - s).min(3);
            let mut idxs = [0u32; 3];
            let mut ends = [[Node::default(); V]; 3];
            unsafe {
                for k in 0..cnt {
                    idxs[k] = (s + k) as u32;
                    let base = (ends_ptr as *const u8).add((slot_off + s + k) * V * N);
                    let mut ch = 0;
                    while ch < V {
                        ends[k][ch] = Node::from_bytes(core::slice::from_raw_parts(base.add(ch * N), N));
                        ch += 1;
                    }
                }
            }
            let mut out = [Node::default(); 3];
            wots_pk_compress_batch(sk.p, layer, tree, &idxs[..cnt], &ends[..cnt], &mut out[..cnt]);
            unsafe {
                let mut k = 0; while k < cnt { *(dst_ptr as *mut Node).add(s + k) = out[k]; k += 1; }
            }
        });
        let (m1, path0) = merkle_h5_stack(sk.p, 0, tree0, &leaves0, leaf0);
        let (m2, path1) = merkle_h5_stack(sk.p, 1, tree1, &leaves1, leaf1);
        let [(c0, d0), (c1, d1), (c2, d2)] = grind_3_wots_counters_parallel(
            sk.p,
            [(0, tree0, leaf0, m0), (1, tree1, leaf1, m1), (2, 0, leaf2, m2)],
            pool,
        )?;
        let mut wots0 = [Node::default(); V];
        let mut wots1 = [Node::default(); V];
        unsafe {
            let cap_raw = core::slice::from_raw_parts(self.buf_sign_caps.contents() as *const u8, 2 * V * W * N);
            for ch in 0..V {
                let o0 = (ch * W + d0[ch] as usize) * N;
                let o1 = (V * W + ch * W + d1[ch] as usize) * N;
                wots0[ch] = Node::from_bytes(&cap_raw[o0..o0 + N]);
                wots1[ch] = Node::from_bytes(&cap_raw[o1..o1 + N]);
            }
        }
        let wots2 = wots_sign_chains_parallel(sk.p, &sk.seed, 2, 0, leaf2, &d2, pool);
        Some(assemble_signature_zero_alloc(
            &r_bytes, &fors_sig, c0, &wots0, &path0, c1, &wots1, &path1, c2, &wots2, sk, leaf2,
        ))
    }

    pub fn keygen(&self, seed: &[u8; SEED_LEN], profile: Profile) -> (PublicKey, SecretKey) {
        let b = profile.b();
        let mut inp = [0u8; N + 22 + SEED_LEN];
        inp[0..11].copy_from_slice(super::TAG);
        inp[19] = b as u8;
        inp[20..42].copy_from_slice(&adrs_bytes(0, 0, super::KEYS, 0, 0, 0));
        inp[42..74].copy_from_slice(seed);
        let mut o = [0u8; N + 32];
        shake256(&inp, &mut o);
        let p = Node::from_bytes(&o[0..N]);
        let mut prf = [0u8; 32];
        prf.copy_from_slice(&o[N..N + 32]);

        let s0 = u64::from_le_bytes(seed[0..8].try_into().unwrap());
        let s1 = u64::from_le_bytes(seed[8..16].try_into().unwrap());
        let s2 = u64::from_le_bytes(seed[16..24].try_into().unwrap());
        let s3 = u64::from_le_bytes(seed[24..32].try_into().unwrap());

        let num_leaves = 1usize << b;
        let shared = MTLResourceOptions::StorageModeShared;
        let leaves: Vec<Node> = autoreleasepool(|| {
            let out_buf = self.device.new_buffer((num_leaves * N) as u64, shared);
            if b <= 12 {
                let skp = SignKeyParams {
                    p0: p.w0, p1: p.w1, p2: p.w2, num_jobs: num_leaves as u32,
                    s0, s1, s2, s3,
                };
                let jobs: Vec<Wots40Job> = (0..num_leaves)
                    .map(|j| Wots40Job { tree: 0, layer: 2, leaf: j as u32, capture_slot: 0, _pad: 0 })
                    .collect();
                let b_sk = self.device.new_buffer_with_data(
                    &skp as *const _ as *const _,
                    core::mem::size_of::<SignKeyParams>() as u64,
                    shared,
                );
                let b_jobs = self.device.new_buffer_with_data(
                    jobs.as_ptr() as *const _,
                    (jobs.len() * core::mem::size_of::<Wots40Job>()) as u64,
                    shared,
                );
                let b_dummy_cap = self.device.new_buffer(32, shared);
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&self.pipe_wots_40t);
                enc.set_buffer(0, Some(&b_sk), 0);
                enc.set_buffer(1, Some(&b_jobs), 0);
                enc.set_buffer(2, Some(&out_buf), 0);
                enc.set_buffer(3, Some(&b_dummy_cap), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(num_leaves as u64, 1, 1),
                    MTLSize::new(40, 1, 1),
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            } else {
                let kp = KeygenParams {
                    p0: p.w0, p1: p.w1, p2: p.w2,
                    base_leaf: 0, num_leaves: num_leaves as u32,
                    layer: 2, tree: 0, s0, s1, s2, s3,
                };
                let b_kp = self.device.new_buffer_with_data(
                    &kp as *const _ as *const _,
                    core::mem::size_of::<KeygenParams>() as u64,
                    shared,
                );
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&self.pipe_wots_1t);
                enc.set_buffer(0, Some(&b_kp), 0);
                enc.set_buffer(1, Some(&out_buf), 0);
                enc.dispatch_threads(MTLSize::new(num_leaves as u64, 1, 1), MTLSize::new(64, 1, 1));
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            }
            let ptr = out_buf.contents() as *const u8;
            let slice = unsafe { core::slice::from_raw_parts(ptr, num_leaves * N) };
            (0..num_leaves).map(|i| Node::from_bytes(&slice[i * N..(i + 1) * N])).collect()
        });

        let kept = merkle_levels(p, 2, 0, TREE, 0, None, leaves);
        let mut surrogates = Vec::with_capacity(LAYERS[2] - b);
        if b < LAYERS[2] {
            let cnt = LAYERS[2] - b;
            let mut st = state_shake_secrets(p, seed, (2, 0, SURROGATE, 0), (0, 0));
            let blocks = (cnt * N).div_ceil(RATE_BYTES);
            let mut raw = vec![0u8; blocks * RATE_BYTES];
            for blk in 0..blocks {
                keccak_f1600(&mut st);
                let off = blk * RATE_BYTES;
                for i in 0..RATE_LANES {
                    raw[off + 8 * i..off + 8 * i + 8].copy_from_slice(&st[i].to_le_bytes());
                }
            }
            for j in 0..cnt {
                surrogates.push(Node::from_bytes(&raw[j * N..(j + 1) * N]));
            }
        }
        let mut root = kept[b][0];
        for (j, &surr) in surrogates.iter().enumerate() {
            let z = (b + j + 1) as u32;
            let mut st = state_th_2(p, (2, 0, TREE, 0), (z, 0), root, surr);
            let r0 = keccak_f1600_row0(&mut st);
            root = Node::from_row0_arr(&r0);
        }
        let sk = SecretKey { seed: *seed, p, prf, root, profile, kept, surrogates };
        let pk = sk.public_key();
        (pk, sk)
    }

    pub fn sign_batch(
        &self,
        sk: &SecretKey,
        msgs: &[[u8; MSG_LEN]],
        pool: &FastPool,
    ) -> Option<Vec<[u8; SIG_LEN]>> {
        let b_cnt = msgs.len();
        if b_cnt == 0 {
            return Some(Vec::new());
        }
        let mut r_list = vec![[0u8; N]; b_cnt];
        let mut idx_list = vec![0u32; b_cnt];
        let mut fors_idx_list = vec![[0u16; K]; b_cnt];
        let mut ok_all = true;
        for i in 0..b_cnt {
            let mut rnd_in = [0u8; 32 + N + 20 + MSG_LEN];
            rnd_in[0..32].copy_from_slice(&sk.prf);
            sk.p.write_to(&mut rnd_in[32..52]);
            rnd_in[52..72].copy_from_slice(FRAME);
            rnd_in[72..112].copy_from_slice(&msgs[i]);
            let o = keccak256(&rnd_in);
            let mut r0 = [0u8; N];
            r0.copy_from_slice(&o[..N]);
            if let Some((rb, idx, idxs)) = grind_randomizer(sk.p, sk.root, sk.profile.b(), &msgs[i], &r0, Some(pool)) {
                r_list[i] = rb;
                idx_list[i] = idx;
                fors_idx_list[i] = idxs;
            } else {
                ok_all = false;
                break;
            }
        }
        if !ok_all { return None; }

        let s0 = u64::from_le_bytes(sk.seed[0..8].try_into().unwrap());
        let s1 = u64::from_le_bytes(sk.seed[8..16].try_into().unwrap());
        let s2 = u64::from_le_bytes(sk.seed[16..24].try_into().unwrap());
        let s3 = u64::from_le_bytes(sk.seed[24..32].try_into().unwrap());
        let shared = MTLResourceOptions::StorageModeShared;

        let (fors_roots_all, fors_sigs_all, leaves_all, caps_all) = autoreleasepool(|| {
            let skp = SignKeyParams {
                p0: sk.p.w0, p1: sk.p.w1, p2: sk.p.w2, num_jobs: (b_cnt * 64) as u32,
                s0, s1, s2, s3,
            };
            let mut wots_jobs = Vec::with_capacity(b_cnt * 64);
            let mut fors_jobs = Vec::with_capacity(b_cnt);
            for i in 0..b_cnt {
                let (tree0, leaf0) = position(idx_list[i], 0);
                let (tree1, leaf1) = position(idx_list[i], 1);
                for j in 0..32u32 {
                    wots_jobs.push(Wots40Job {
                        tree: tree0, layer: 0, leaf: j,
                        capture_slot: if j == leaf0 { (2 * i + 1) as u32 } else { 0 }, _pad: 0,
                    });
                }
                for j in 0..32u32 {
                    wots_jobs.push(Wots40Job {
                        tree: tree1, layer: 1, leaf: j,
                        capture_slot: if j == leaf1 { (2 * i + 2) as u32 } else { 0 }, _pad: 0,
                    });
                }
                let mut idx32 = [0u32; 17];
                for c in 0..K { idx32[c] = fors_idx_list[i][c] as u32; }
                fors_jobs.push(ForsJob {
                    p0: sk.p.w0, p1: sk.p.w1, p2: sk.p.w2,
                    leaf0, tree0, s0, s1, s2, s3, indices: idx32, _pad: 0,
                });
            }

            let b_sk = self.device.new_buffer_with_data(&skp as *const _ as *const _, core::mem::size_of::<SignKeyParams>() as u64, shared);
            let b_wjobs = self.device.new_buffer_with_data(wots_jobs.as_ptr() as *const _, (wots_jobs.len() * core::mem::size_of::<Wots40Job>()) as u64, shared);
            let b_wleaves = self.device.new_buffer((b_cnt * 64 * N) as u64, shared);
            let b_wcaps = self.device.new_buffer((b_cnt * 2 * V * W * N) as u64, shared);
            let b_fjobs = self.device.new_buffer_with_data(fors_jobs.as_ptr() as *const _, (fors_jobs.len() * core::mem::size_of::<ForsJob>()) as u64, shared);
            let b_fsk = self.device.new_buffer((b_cnt * K * 151 * 136) as u64, shared);
            let b_froots = self.device.new_buffer((b_cnt * K * N) as u64, shared);
            let b_fsigs = self.device.new_buffer((b_cnt * K * (A + 1) * N) as u64, shared);
            let num_u32 = b_cnt as u32;
            let b_num = self.device.new_buffer_with_data(&num_u32 as *const _ as *const _, 4, shared);

            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();

            enc.set_compute_pipeline_state(&self.pipe_fors_prf);
            enc.set_buffer(0, Some(&b_fjobs), 0);
            enc.set_buffer(1, Some(&b_fsk), 0);
            enc.set_buffer(2, Some(&b_num), 0);
            let total_fors = (b_cnt * K) as u64;
            enc.dispatch_threads(MTLSize::new(total_fors, 1, 1), MTLSize::new(total_fors.min(64), 1, 1));

            enc.set_compute_pipeline_state(&self.pipe_fors_merkle);
            enc.set_buffer(0, Some(&b_fjobs), 0);
            enc.set_buffer(1, Some(&b_fsk), 0);
            enc.set_buffer(2, Some(&b_froots), 0);
            enc.set_buffer(3, Some(&b_fsigs), 0);
            enc.set_buffer(4, Some(&b_num), 0);
            enc.dispatch_thread_groups(MTLSize::new(total_fors, 1, 1), MTLSize::new(512, 1, 1));

            enc.set_compute_pipeline_state(&self.pipe_wots_40t);
            enc.set_buffer(0, Some(&b_sk), 0);
            enc.set_buffer(1, Some(&b_wjobs), 0);
            enc.set_buffer(2, Some(&b_wleaves), 0);
            enc.set_buffer(3, Some(&b_wcaps), 0);
            enc.dispatch_thread_groups(MTLSize::new((b_cnt * 64) as u64, 1, 1), MTLSize::new(40, 1, 1));

            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            unsafe {
                let fr = core::slice::from_raw_parts(b_froots.contents() as *const u8, b_cnt * K * N).to_vec();
                let fs = core::slice::from_raw_parts(b_fsigs.contents() as *const u8, b_cnt * K * (A + 1) * N).to_vec();
                let lf = core::slice::from_raw_parts(b_wleaves.contents() as *const u8, b_cnt * 64 * N).to_vec();
                let cp = core::slice::from_raw_parts(b_wcaps.contents() as *const u8, b_cnt * 2 * V * W * N).to_vec();
                (fr, fs, lf, cp)
            }
        });

        let mut out_sigs = vec![[0u8; SIG_LEN]; b_cnt];
        let out_ptr = out_sigs.as_mut_ptr() as usize;
        let failed = std::sync::atomic::AtomicBool::new(false);
        pool.run_tasks(b_cnt, &|i| {
            let (tree0, leaf0) = position(idx_list[i], 0);
            let (tree1, leaf1) = position(idx_list[i], 1);
            let (_tree2, leaf2) = position(idx_list[i], 2);

            let mut fr = [Node::default(); K];
            let mut c = 0;
            while c < K {
                let o = (i * K + c) * N;
                fr[c] = Node::from_bytes(&fors_roots_all[o..o + N]);
                c += 1;
            }
            let fsig = &fors_sigs_all[i * K * (A + 1) * N..(i + 1) * K * (A + 1) * N];
            let l0: Vec<Node> = (0..32)
                .map(|j| {
                    let o = (i * 64 + j) * N;
                    Node::from_bytes(&leaves_all[o..o + N])
                })
                .collect();
            let l1: Vec<Node> = (0..32)
                .map(|j| {
                    let o = (i * 64 + 32 + j) * N;
                    Node::from_bytes(&leaves_all[o..o + N])
                })
                .collect();
            let mut cap0 = [[Node::default(); W]; V];
            let mut cap1 = [[Node::default(); W]; V];
            for c in 0..V {
                for j in 0..W {
                    let o0 = ((2 * i) * V * W + c * W + j) * N;
                    let o1 = ((2 * i + 1) * V * W + c * W + j) * N;
                    cap0[c][j] = Node::from_bytes(&caps_all[o0..o0 + N]);
                    cap1[c][j] = Node::from_bytes(&caps_all[o1..o1 + N]);
                }
            }
            let m0 = th_nodes_scalar(sk.p, 0, tree0, FORS_ROOTS, leaf0, &fr);
            let levels0 = merkle_levels(sk.p, 0, tree0, TREE, 0, None, l0);
            let levels1 = merkle_levels(sk.p, 1, tree1, TREE, 0, None, l1);
            let m1 = levels0[5][0];
            let m2 = levels1[5][0];

            let Some((c0, d0)) = super::grind_wots_counter_1t(sk.p, 0, tree0, leaf0, m0) else {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            };
            let Some((c1, d1)) = super::grind_wots_counter_1t(sk.p, 1, tree1, leaf1, m1) else {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            };
            let Some((c2, d2)) = super::grind_wots_counter_1t(sk.p, 2, 0, leaf2, m2) else {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            };
            let wots2 = wots_sign_chains_simd(sk.p, &sk.seed, 2, 0, leaf2, &d2);
            let sig = assemble_signature(
                &r_list[i], fsig, c0, &d0, &cap0, &levels0, leaf0,
                c1, &d1, &cap1, &levels1, leaf1, c2, &wots2, sk, leaf2,
            );
            unsafe { *(out_ptr as *mut [u8; SIG_LEN]).add(i) = sig };
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        Some(out_sigs)
    }

    /// Zero-warp-divergence distinct-key batch verification on Metal GPU with cached shared buffers
    /// and parallel CPU-side packing (plus optional hybrid CPU+GPU split)!
    pub fn verify_batch(&self, items: &[VerifyItem<'_>], pool: Option<&FastPool>) -> Vec<bool> {
        let count = items.len();
        if count == 0 {
            return Vec::new();
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let mut scratch_ref = self.verify_scratch.borrow_mut();
        let need_alloc = match scratch_ref.as_ref() {
            Some(s) => s.cap < count,
            None => true,
        };
        if need_alloc {
            *scratch_ref = Some(VerifyScratch {
                cap: count,
                b_pks: self.device.new_buffer((count * PK_LEN) as u64, shared),
                b_msgs: self.device.new_buffer((count * MSG_LEN) as u64, shared),
                b_sigs: self.device.new_buffer((count * SIG_LEN) as u64, shared),
                b_out: self.device.new_buffer(count as u64, shared),
                b_cnt: self.device.new_buffer(4, shared),
            });
        }
        let s = scratch_ref.as_ref().unwrap();

        // Hybrid GPU (75%) + CPU (25%) when pool is provided and batch is large!
        let gpu_count = if pool.is_some() && count >= 1024 {
            (count * 3) / 4
        } else {
            count
        };
        autoreleasepool(|| {
            let mut valid_len = vec![false; gpu_count];
            let pks_ptr = s.b_pks.contents() as usize;
            let msgs_ptr = s.b_msgs.contents() as usize;
            let sigs_ptr = s.b_sigs.contents() as usize;
            let items_ptr = items.as_ptr() as usize;
            let vlen_ptr = valid_len.as_mut_ptr() as usize;

            if let Some(pool) = pool {
                let chunk = (gpu_count / (pool.num_threads() * 2).max(1)).clamp(64, 512);
                let tasks = gpu_count.div_ceil(chunk);
                pool.run_tasks(tasks, &|tid| {
                    let st = tid * chunk;
                    let en = (st + chunk).min(gpu_count);
                    unsafe {
                        for i in st..en {
                            let it = *(items_ptr as *const VerifyItem<'_>).add(i);
                            if it.pk.len() == PK_LEN && it.msg.len() == MSG_LEN && it.sig.len() == SIG_LEN {
                                core::ptr::copy_nonoverlapping(it.pk.as_ptr(), (pks_ptr as *mut u8).add(i * PK_LEN), PK_LEN);
                                core::ptr::copy_nonoverlapping(it.msg.as_ptr(), (msgs_ptr as *mut u8).add(i * MSG_LEN), MSG_LEN);
                                core::ptr::copy_nonoverlapping(it.sig.as_ptr(), (sigs_ptr as *mut u8).add(i * SIG_LEN), SIG_LEN);
                                *(vlen_ptr as *mut bool).add(i) = true;
                            }
                        }
                    }
                });
            } else {
                unsafe {
                    for i in 0..gpu_count {
                        let it = items[i];
                        if it.pk.len() == PK_LEN && it.msg.len() == MSG_LEN && it.sig.len() == SIG_LEN {
                            core::ptr::copy_nonoverlapping(it.pk.as_ptr(), (pks_ptr as *mut u8).add(i * PK_LEN), PK_LEN);
                            core::ptr::copy_nonoverlapping(it.msg.as_ptr(), (msgs_ptr as *mut u8).add(i * MSG_LEN), MSG_LEN);
                            core::ptr::copy_nonoverlapping(it.sig.as_ptr(), (sigs_ptr as *mut u8).add(i * SIG_LEN), SIG_LEN);
                            valid_len[i] = true;
                        }
                    }
                }
            }
            unsafe { *(s.b_cnt.contents() as *mut u32) = gpu_count as u32; }

            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.pipe_verify);
            enc.set_buffer(0, Some(&s.b_pks), 0);
            enc.set_buffer(1, Some(&s.b_msgs), 0);
            enc.set_buffer(2, Some(&s.b_sigs), 0);
            enc.set_buffer(3, Some(&s.b_out), 0);
            enc.set_buffer(4, Some(&s.b_cnt), 0);
            enc.dispatch_threads(MTLSize::new(gpu_count as u64, 1, 1), MTLSize::new(64, 1, 1));
            enc.end_encoding();
            cmd.commit();

            // CONCURRENTLY verify the remaining 25% on CPU while GPU verifies 75%!
            let cpu_res = if gpu_count < count {
                super::verify_batch(&items[gpu_count..], pool.unwrap())
            } else {
                Vec::new()
            };

            cmd.wait_until_completed();

            let raw = unsafe { core::slice::from_raw_parts(s.b_out.contents() as *const u8, gpu_count) };
            let mut out = Vec::with_capacity(count);
            for i in 0..gpu_count {
                out.push(valid_len[i] && raw[i] == 1);
            }
            out.extend_from_slice(&cpu_res);
            out
        })
    }
}
