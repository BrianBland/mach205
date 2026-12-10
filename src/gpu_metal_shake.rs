//! Apple M4 Max Metal GPU + ARMv8.2 `sha3` CPU Hybrid Engine for FIPS 205 SLH-DSA-SHAKE-128{s,f}.
//!
//! - GPU runs 3 kernels in ONE Metal compute encoder (`shake_wots_chains_1d_soa` -> `shake_wots_tl_1d_soa`
//!   -> `shake_xmss_merkle_tg`), outputting only ~1.1 KB of XMSS roots + auth paths.
//! - Concurrently, 6 P-cores running 3-way hybrid (`2 NEON sha3 + 1 GPR`) Keccak-f[1600] compute all
//!   FORS trees, sign layer `j = 0`, and precompute WOTS+ chain tables for layers `j = 1..D`.
//! - Synchronizes via user-space `MTLSharedEvent` spin-poll for microsecond post-GPU assembly.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::keccak_fast::*;
use crate::params::*;
use crate::pool::FastPool;
use crate::slh::base_2b;
use crate::slh_shake::{
    CachedHypertreeShake, ShakeSigningKey, h_msg_shake, prf_msg_shake, wots_lengths_shake,
};

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions,
    MTLSize, SharedEvent,
};

const SHADER_SRC: &str = include_str!("../shaders/slh_shake.metal");
const MAX_BATCH_CHUNK: usize = 16;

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

const fn compute_keccak_rc_bi() -> [[u32; 2]; 24] {
    let mut out = [[0u32; 2]; 24];
    let mut i = 0;
    while i < 24 {
        let v = KECCAK_RC[i];
        let l = unshuffle32_const(v as u32);
        let h = unshuffle32_const((v >> 32) as u32);
        out[i] = [(l & 0xFFFF) | (h << 16), (l >> 16) | (h & 0xFFFF_0000)];
        i += 1;
    }
    out
}

const KECCAK_RC_BI: [[u32; 2]; 24] = compute_keccak_rc_bi();

pub struct MetalShakeEngine {
    device: Device,
    queue: CommandQueue,
    pipe_chains: ComputePipelineState,
    pipe_tl: ComputePipelineState,
    pipe_merkle: ComputePipelineState,
    shared_event: SharedEvent,
    event_counter: AtomicU64,
    buf_rc: Buffer,
    buf_params: Buffer,
    buf_wots_ends: Buffer,
    buf_xmss_leaves: Buffer,
    buf_xmss_roots: Buffer,
    buf_xmss_auths: Buffer,
    buf_batch_params: Buffer,
    buf_batch_wots_ends: Buffer,
    buf_batch_leaves: Buffer,
    buf_batch_roots: Buffer,
    buf_batch_auths: Buffer,
}

impl MetalShakeEngine {
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("No Metal GPU device found")?;
        let queue = device.new_command_queue();
        let lib = device
            .new_library_with_source(SHADER_SRC, &CompileOptions::new())
            .map_err(|e| format!("Metal SHAKE shader compile error: {e}"))?;

        let make_pipe = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("Missing kernel {name}: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("Pipeline {name} error: {e}"))
        };

        let pipe_chains = make_pipe("shake_wots_chains_1d_soa")?;
        let pipe_tl = make_pipe("shake_wots_tl_1d_soa")?;
        let pipe_merkle = make_pipe("shake_xmss_merkle_tg")?;
        let shared_event = device.new_shared_event();

        let shared = MTLResourceOptions::StorageModeShared;
        let private = MTLResourceOptions::StorageModePrivate;

        let buf_rc = device.new_buffer_with_data(
            KECCAK_RC.as_ptr() as *const _,
            (KECCAK_RC.len() * 8) as u64,
            shared,
        );
        let buf_params = device.new_buffer(core::mem::size_of::<ShakeGpuParams>() as u64, shared);
        let buf_wots_ends = device.new_buffer((125_440 * 16) as u64, private);
        let buf_xmss_leaves = device.new_buffer((3_584 * 16) as u64, private);
        let buf_xmss_roots = device.new_buffer((24 * 16) as u64, shared);
        let buf_xmss_auths = device.new_buffer((24 * 16 * 16) as u64, shared);

        let buf_batch_params = device.new_buffer(
            (MAX_BATCH_CHUNK * core::mem::size_of::<ShakeGpuParams>()) as u64,
            shared,
        );
        let buf_batch_wots_ends =
            device.new_buffer((MAX_BATCH_CHUNK * 125_440 * 16) as u64, private);
        let buf_batch_leaves = device.new_buffer((MAX_BATCH_CHUNK * 3_584 * 16) as u64, private);
        let buf_batch_roots = device.new_buffer((MAX_BATCH_CHUNK * 24 * 16) as u64, shared);
        let buf_batch_auths = device.new_buffer((MAX_BATCH_CHUNK * 24 * 16 * 16) as u64, shared);

        Ok(Self {
            device,
            queue,
            pipe_chains,
            pipe_tl,
            pipe_merkle,
            shared_event,
            event_counter: AtomicU64::new(0),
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
        self.device.name().to_string()
    }

    /// Hybrid Metal GPU + CPU signer for `SLH-DSA-SHAKE-128{s,f}` with optional `CachedHypertreeShake<P>`.
    pub fn sign<P: Sha2Cat1Params>(
        &self,
        sk: &ShakeSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cache: Option<&CachedHypertreeShake<P>>,
    ) -> Vec<u8> {
        let cache_depth = cache.map(|c| c.depth()).unwrap_or(0);
        let active_layers = P::D - cache_depth;
        if active_layers == 0 {
            return sk.sign_fast_pool(pool, ctx, msg, opt_rand, cache);
        }

        let opt = opt_rand.unwrap_or(sk.pk_seed);
        let r = prf_msg_shake(&sk.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30]
                .copy_from_slice(&h_msg_shake::<30>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
        }

        let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
            parse_digest_shake_arrays::<P>(&digest_buf[..P::M]);

        let total_leaves = active_layers * P::XMSS_LEAVES;
        unsafe {
            *(self.buf_params.contents() as *mut ShakeGpuParams) = ShakeGpuParams {
                pk_seed: sk.ctx.pk_seed,
                sk_seed: sk.sk_seed,
                xmss_leaves: P::XMSS_LEAVES as u32,
                active_layers: active_layers as u32,
                hp: P::HP as u32,
                batch_size: 1,
                layer_trees,
                layer_leaves,
                rc_bi: KECCAK_RC_BI,
            };
        }

        let next_event_val = self.event_counter.fetch_add(1, Ordering::Relaxed) + 1;
        objc::rc::autoreleasepool(|| {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_buffer(0, Some(&self.buf_params), 0);
        enc.set_buffer(1, Some(&self.buf_rc), 0);
        enc.set_buffer(2, Some(&self.buf_wots_ends), 0);
        enc.set_compute_pipeline_state(&self.pipe_chains);
        enc.dispatch_threads(
            MTLSize::new((total_leaves * LEN) as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.set_compute_pipeline_state(&self.pipe_tl);
        enc.set_buffer(3, Some(&self.buf_xmss_leaves), 0);
        enc.dispatch_threads(
            MTLSize::new(total_leaves as u64, 1, 1),
            MTLSize::new(64, 1, 1),
        );
        enc.set_compute_pipeline_state(&self.pipe_merkle);
        enc.set_buffer(2, Some(&self.buf_xmss_leaves), 0);
        enc.set_buffer(3, Some(&self.buf_xmss_roots), 0);
        enc.set_buffer(4, Some(&self.buf_xmss_auths), 0);
        let merkle_tg = (P::XMSS_LEAVES / 2).clamp(1, 256) as u64;
        enc.dispatch_thread_groups(
            MTLSize::new(active_layers as u64, 1, 1),
            MTLSize::new(merkle_tg, 1, 1),
        );
        enc.end_encoding();
        cmd.encode_signal_event(&self.shared_event, next_event_val);
        cmd.commit();
        });

        // Concurrently compute ALL FORS trees + WOTS tables / known cached WOTS sigs on CPU!
        let mut fors_sks = [[0u64; 2]; 36];
        let mut fors_auths = [[0u64; 2]; 36 * 12];
        let mut fors_roots = [[0u64; 2]; 36];
        let fors_sks_ptr = fors_sks.as_mut_ptr() as usize;
        let fors_auths_ptr = fors_auths.as_mut_ptr() as usize;
        let fors_roots_ptr = fors_roots.as_mut_ptr() as usize;
        let ap = shake_adrs_lanes(0, idx_tree, ADRS_FORS_PRF, idx_leaf, 0, 0);
        let at = shake_adrs_lanes(0, idx_tree, ADRS_FORS_TREE, idx_leaf, 0, 0);

        let mut wots_tables = vec![[[[0u64; 2]; 16]; LEN]; active_layers + 1];
        let wots_tables_ptr = wots_tables.as_mut_ptr() as usize;
        let mut known_wots_sigs = vec![[[0u64; 2]; LEN]; P::D];
        let known_wots_ptr = known_wots_sigs.as_mut_ptr() as usize;
        let wots_tasks = P::D - 1;

        pool.run_tasks(P::K + wots_tasks, &|task_id: usize| {
            if task_id < P::K {
                let t = task_id;
                let (sk_val, auth, root) = sk.ctx.fors_tree_stack(
                    sk.sk_seed,
                    [ap[0], ap[1], ap[2]],
                    [at[0], at[1], at[2]],
                    P::A,
                    (t as u32) << P::A,
                    fors_indices[t],
                );
                unsafe {
                    *(fors_sks_ptr as *mut ShakeNode).add(t) = sk_val;
                    *(fors_roots_ptr as *mut ShakeNode).add(t) = root;
                    let dst = (fors_auths_ptr as *mut ShakeNode).add(t * P::A);
                    for k in 0..P::A {
                        *dst.add(k) = auth[k];
                    }
                }
            } else {
                let j = task_id - P::K + 1;
                if j <= active_layers {
                    let tbl = sk.ctx.wots_chain_table(
                        sk.sk_seed,
                        j as u8,
                        layer_trees[j],
                        layer_leaves[j],
                    );
                    unsafe {
                        *(wots_tables_ptr as *mut [[ShakeNode; 16]; LEN]).add(j) = tbl;
                    }
                } else {
                    let c_ref = cache.unwrap();
                    let prev_msg = c_ref.root(j - 1, layer_trees[j - 1]);
                    let lens = wots_lengths_shake(prev_msg);
                    let w = sk.ctx.wots_sign_fast(
                        sk.sk_seed,
                        &lens,
                        j as u8,
                        layer_trees[j],
                        layer_leaves[j],
                    );
                    unsafe {
                        *(known_wots_ptr as *mut [ShakeNode; LEN]).add(j) = w;
                    }
                }
            }
        });

        let pk_fors = sk.ctx.hash_tl_nodes(
            shake_adrs_lanes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots[..P::K],
        );
        let lens_0 = wots_lengths_shake(pk_fors);
        let wots_sig_0 =
            sk.ctx
                .wots_sign_fast(sk.sk_seed, &lens_0, 0, layer_trees[0], layer_leaves[0]);

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);
        for t in 0..P::K {
            sig.extend_from_slice(&shake_node_to_bytes(fors_sks[t]));
            for k in 0..P::A {
                sig.extend_from_slice(&shake_node_to_bytes(fors_auths[t * P::A + k]));
            }
        }
        for n in wots_sig_0 {
            sig.extend_from_slice(&shake_node_to_bytes(n));
        }

        while self.shared_event.signaled_value() < next_event_val {
            core::hint::spin_loop();
        }

        let gpu_roots = unsafe {
            core::slice::from_raw_parts(
                self.buf_xmss_roots.contents() as *const ShakeNode,
                active_layers,
            )
        };
        let gpu_auths = unsafe {
            core::slice::from_raw_parts(
                self.buf_xmss_auths.contents() as *const ShakeNode,
                active_layers * P::HP,
            )
        };

        for k in 0..P::HP {
            sig.extend_from_slice(&shake_node_to_bytes(gpu_auths[k]));
        }

        for j in 1..P::D {
            if j <= active_layers {
                let lens = wots_lengths_shake(gpu_roots[j - 1]);
                let tbl = &wots_tables[j];
                for c in 0..LEN {
                    sig.extend_from_slice(&shake_node_to_bytes(tbl[c][lens[c] as usize]));
                }
            } else {
                for n in known_wots_sigs[j] {
                    sig.extend_from_slice(&shake_node_to_bytes(n));
                }
            }
            if j < active_layers {
                for k in 0..P::HP {
                    sig.extend_from_slice(&shake_node_to_bytes(gpu_auths[j * P::HP + k]));
                }
            } else {
                cache
                    .unwrap()
                    .write_auth_path(j, layer_trees[j], layer_leaves[j], &mut sig);
            }
        }
        sig
    }

    /// Pipelined batch SHAKE signer (up to 16 signatures in 3 flattened GPU dispatches per chunk).
    pub fn sign_batch<P: Sha2Cat1Params>(
        &self,
        sk: &ShakeSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msgs: &[&[u8]],
        cache: Option<&CachedHypertreeShake<P>>,
    ) -> Vec<Vec<u8>> {
        let mut all_out = Vec::with_capacity(msgs.len());
        for chunk in msgs.chunks(MAX_BATCH_CHUNK) {
            all_out.extend(self.sign_batch_chunk(sk, pool, ctx, chunk, cache));
        }
        all_out
    }

    fn sign_batch_chunk<P: Sha2Cat1Params>(
        &self,
        sk: &ShakeSigningKey<P>,
        pool: &FastPool,
        ctx: &[u8],
        msgs: &[&[u8]],
        cache: Option<&CachedHypertreeShake<P>>,
    ) -> Vec<Vec<u8>> {
        let batch = msgs.len();
        if batch == 0 {
            return Vec::new();
        }
        let cache_depth = cache.map(|c| c.depth()).unwrap_or(0);
        let active_layers = P::D - cache_depth;
        let total_leaves = active_layers * P::XMSS_LEAVES;

        struct Prep {
            r: [u8; N],
            idx_tree: u64,
            idx_leaf: u32,
            fors_indices: [u32; 36],
            layer_trees: [u64; 24],
            layer_leaves: [u32; 24],
        }
        let mut preps = Vec::with_capacity(batch);

        for (bi, &msg) in msgs.iter().enumerate() {
            let r = prf_msg_shake(&sk.sk_prf, &sk.pk_seed, ctx, msg);
            let mut digest_buf = [0u8; 34];
            if P::M == 30 {
                digest_buf[..30]
                    .copy_from_slice(&h_msg_shake::<30>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
            } else {
                digest_buf
                    .copy_from_slice(&h_msg_shake::<34>(&r, &sk.pk_seed, &sk.pk_root, ctx, msg));
            }
            let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
                parse_digest_shake_arrays::<P>(&digest_buf[..P::M]);
            unsafe {
                let ptr = (self.buf_batch_params.contents() as *mut ShakeGpuParams).add(bi);
                *ptr = ShakeGpuParams {
                    pk_seed: sk.ctx.pk_seed,
                    sk_seed: sk.sk_seed,
                    xmss_leaves: P::XMSS_LEAVES as u32,
                    active_layers: active_layers as u32,
                    hp: P::HP as u32,
                    batch_size: batch as u32,
                    layer_trees,
                    layer_leaves,
                    rc_bi: KECCAK_RC_BI,
                };
            }
            preps.push(Prep {
                r,
                idx_tree,
                idx_leaf,
                fors_indices,
                layer_trees,
                layer_leaves,
            });
        }

        let next_event_val = self.event_counter.fetch_add(1, Ordering::Relaxed) + 1;
        objc::rc::autoreleasepool(|| {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_buffer(0, Some(&self.buf_batch_params), 0);
        enc.set_buffer(1, Some(&self.buf_rc), 0);
        enc.set_buffer(2, Some(&self.buf_batch_wots_ends), 0);
        enc.set_compute_pipeline_state(&self.pipe_chains);
        enc.dispatch_threads(
            MTLSize::new((batch * total_leaves * LEN) as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.set_compute_pipeline_state(&self.pipe_tl);
        enc.set_buffer(3, Some(&self.buf_batch_leaves), 0);
        enc.dispatch_threads(
            MTLSize::new((batch * total_leaves) as u64, 1, 1),
            MTLSize::new(64, 1, 1),
        );
        enc.set_compute_pipeline_state(&self.pipe_merkle);
        enc.set_buffer(2, Some(&self.buf_batch_leaves), 0);
        enc.set_buffer(3, Some(&self.buf_batch_roots), 0);
        enc.set_buffer(4, Some(&self.buf_batch_auths), 0);
        let merkle_tg = (P::XMSS_LEAVES / 2).clamp(1, 256) as u64;
        enc.dispatch_thread_groups(
            MTLSize::new((batch * active_layers) as u64, 1, 1),
            MTLSize::new(merkle_tg, 1, 1),
        );
        enc.end_encoding();
        cmd.encode_signal_event(&self.shared_event, next_event_val);
        cmd.commit();
        });

        let mut all_fors_sks = vec![[0u64; 2]; batch * P::K];
        let mut all_fors_auths = vec![[0u64; 2]; batch * P::K * P::A];
        let mut all_fors_roots = vec![[0u64; 2]; batch * P::K];
        let sks_ptr = all_fors_sks.as_mut_ptr() as usize;
        let auths_ptr = all_fors_auths.as_mut_ptr() as usize;
        let roots_ptr = all_fors_roots.as_mut_ptr() as usize;

        pool.run_tasks(batch * P::K, &|tid: usize| {
            let bi = tid / P::K;
            let t = tid % P::K;
            let pr = &preps[bi];
            let ap = shake_adrs_lanes(0, pr.idx_tree, ADRS_FORS_PRF, pr.idx_leaf, 0, 0);
            let at = shake_adrs_lanes(0, pr.idx_tree, ADRS_FORS_TREE, pr.idx_leaf, 0, 0);
            let (sk_val, auth, root) = sk.ctx.fors_tree_stack(
                sk.sk_seed,
                [ap[0], ap[1], ap[2]],
                [at[0], at[1], at[2]],
                P::A,
                (t as u32) << P::A,
                pr.fors_indices[t],
            );
            unsafe {
                *(sks_ptr as *mut ShakeNode).add(bi * P::K + t) = sk_val;
                *(roots_ptr as *mut ShakeNode).add(bi * P::K + t) = root;
                let dst = (auths_ptr as *mut ShakeNode).add((bi * P::K + t) * P::A);
                for k in 0..P::A {
                    *dst.add(k) = auth[k];
                }
            }
        });

        while self.shared_event.signaled_value() < next_event_val {
            core::hint::spin_loop();
        }

        let gpu_roots = unsafe {
            core::slice::from_raw_parts(
                self.buf_batch_roots.contents() as *const ShakeNode,
                batch * active_layers,
            )
        };
        let gpu_auths = unsafe {
            core::slice::from_raw_parts(
                self.buf_batch_auths.contents() as *const ShakeNode,
                batch * active_layers * P::HP,
            )
        };

        let mut out_sigs: Vec<Vec<u8>> = (0..batch).map(|_| Vec::new()).collect();
        let out_ptr = out_sigs.as_mut_ptr() as usize;

        pool.run_tasks(batch, &|bi: usize| {
            let pr = &preps[bi];
            let fors_roots = &all_fors_roots[bi * P::K..(bi + 1) * P::K];
            let pk_fors = sk.ctx.hash_tl_nodes(
                shake_adrs_lanes(0, pr.idx_tree, ADRS_FORS_ROOTS, pr.idx_leaf, 0, 0),
                fors_roots,
            );
            let mut sig = Vec::with_capacity(P::SIG_LEN);
            sig.extend_from_slice(&pr.r);
            for t in 0..P::K {
                sig.extend_from_slice(&shake_node_to_bytes(all_fors_sks[bi * P::K + t]));
                let ab = (bi * P::K + t) * P::A;
                for k in 0..P::A {
                    sig.extend_from_slice(&shake_node_to_bytes(all_fors_auths[ab + k]));
                }
            }
            let mut cur_msg = pk_fors;
            let roots_base = bi * active_layers;
            let auths_base = bi * active_layers * P::HP;
            for j in 0..P::D {
                let lens = wots_lengths_shake(cur_msg);
                let w = sk.ctx.wots_sign_fast(
                    sk.sk_seed,
                    &lens,
                    j as u8,
                    pr.layer_trees[j],
                    pr.layer_leaves[j],
                );
                for n in w {
                    sig.extend_from_slice(&shake_node_to_bytes(n));
                }
                if j < active_layers {
                    for k in 0..P::HP {
                        sig.extend_from_slice(&shake_node_to_bytes(
                            gpu_auths[auths_base + j * P::HP + k],
                        ));
                    }
                    cur_msg = gpu_roots[roots_base + j];
                } else {
                    let c_ref = cache.unwrap();
                    c_ref.write_auth_path(j, pr.layer_trees[j], pr.layer_leaves[j], &mut sig);
                    cur_msg = c_ref.root(j, pr.layer_trees[j]);
                }
            }
            unsafe {
                *(out_ptr as *mut Vec<u8>).add(bi) = sig;
            }
        });

        out_sigs
    }
}

fn parse_digest_shake_arrays<P: Sha2Cat1Params>(
    digest: &[u8],
) -> (u64, u32, [u32; 36], [u64; 24], [u32; 24]) {
    let md = &digest[0..P::MD_BYTES];
    let tmp_tree = &digest[P::MD_BYTES..P::MD_BYTES + P::TREE_BYTES];
    let tmp_leaf =
        &digest[P::MD_BYTES + P::TREE_BYTES..P::MD_BYTES + P::TREE_BYTES + P::LEAF_BYTES];
    let tree_mask = if P::TREE_BITS == 64 {
        u64::MAX
    } else {
        (1u64 << P::TREE_BITS) - 1
    };
    let leaf_mask = (1u64 << P::HP) - 1;
    let mut idx_tree = 0u64;
    for &b in tmp_tree {
        idx_tree = (idx_tree << 8) | (b as u64);
    }
    idx_tree &= tree_mask;
    let mut idx_leaf_u64 = 0u64;
    for &b in tmp_leaf {
        idx_leaf_u64 = (idx_leaf_u64 << 8) | (b as u64);
    }
    let idx_leaf = (idx_leaf_u64 & leaf_mask) as u32;

    let mut fors_indices = [0u32; 36];
    base_2b(md, P::A, &mut fors_indices[..P::K]);

    let mut layer_trees = [0u64; 24];
    let mut layer_leaves = [0u32; 24];
    let mut ct = idx_tree;
    let mut cl = idx_leaf;
    for j in 0..P::D {
        layer_trees[j] = ct;
        layer_leaves[j] = cl;
        if j + 1 < P::D {
            cl = (ct & leaf_mask) as u32;
            ct >>= P::HP;
        }
    }
    (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves)
}
