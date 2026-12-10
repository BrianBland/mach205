//! Dense Staged Apple Metal GPU Batch Verification Engine for FIPS 205
//! (`SLH-DSA-SHA2-128{s,f}` and `SLH-DSA-SHAKE-128{s,f}`).
//!
//! Uses single-dispatch 15-bucket WOTS+ warp compaction (`0%` SIMT divergence),
//! coalesced SoA scratch buffers, compile-time unrolled `T_14`/`T_33`/`T_35`,
//! zero-copy signature staging, and 2-subchunk pipelined GPU+CPU execution!

use core::sync::atomic::{AtomicU64, Ordering};

use crate::keccak::{KECCAK_RC, ShakeNode, bytes_to_shake_node};
use crate::params::*;
use crate::pool::FastPool;
use crate::sha2::{SHA256_K, Sha256Midstate, bytes_to_node, h_msg};
use crate::slh::base_2b;
use crate::slh_shake::h_msg_shake;

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions,
    MTLSize, SharedEvent,
};

const SHADER_SRC: &str = include_str!("../shaders/slh_verify.metal");
/// Maximum number of valid signatures processed per GPU chunk (`4096` for 128s, `1880` for 128f).
const MAX_VERIFY_CHUNK: usize = 4096;
/// Maximum staging nodes capacity (`4096 * 490 = 2,007,040` nodes = 32.1 MB).
const MAX_STAGING_NODES: usize = 4096 * 490;
/// Worst-case per-bucket capacity across a single GPU dispatch (`MAX_VERIFY_CHUNK * 35`).
const MAX_BUCKET_STRIDE: usize = MAX_VERIFY_CHUNK * LEN;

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
fn parse_digest_verify<P: Sha2Cat1Params>(
    digest: &[u8],
) -> (u64, u32, [u32; 36], [u64; 24], [u32; 24]) {
    let md_len = (P::K * P::A).div_ceil(8);
    let tree_bits = P::H - P::HP;
    let tree_len = tree_bits.div_ceil(8);
    let leaf_len = P::HP.div_ceil(8);

    let mut fors_indices = [0u32; 36];
    base_2b(&digest[..md_len], P::A, &mut fors_indices[..P::K]);

    let mut idx_tree = 0u64;
    for &b in &digest[md_len..md_len + tree_len] {
        idx_tree = (idx_tree << 8) | (b as u64);
    }
    idx_tree &= (1u64 << tree_bits) - 1;

    let mut idx_leaf = 0u32;
    for &b in &digest[md_len + tree_len..md_len + tree_len + leaf_len] {
        idx_leaf = (idx_leaf << 8) | (b as u32);
    }
    idx_leaf &= (1u32 << P::HP) - 1;

    let mut layer_trees = [0u64; 24];
    let mut layer_leaves = [0u32; 24];
    let mut cur_tree = idx_tree;
    let mut cur_leaf = idx_leaf;
    for j in 0..P::D {
        layer_trees[j] = cur_tree;
        layer_leaves[j] = cur_leaf;
        cur_leaf = (cur_tree & ((1u64 << P::HP) - 1)) as u32;
        cur_tree >>= P::HP;
    }
    (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves)
}

/// Verify-only Apple Metal GPU engine for high-throughput batch verification.
/// Handles arbitrary batch sizes of distinct `(pk, ctx, msg, sig)` tuples across all four
/// FIPS 205 Category-1 parameter sets.
pub struct MetalVerifyEngine {
    device: Device,
    queue: CommandQueue,
    pipe_sha2_fors: ComputePipelineState,
    pipe_sha2_tk: ComputePipelineState,
    pipe_sha2_wots: ComputePipelineState,
    pipe_sha2_t35: ComputePipelineState,
    pipe_shake_fors: ComputePipelineState,
    pipe_shake_tk: ComputePipelineState,
    pipe_shake_wots: ComputePipelineState,
    pipe_shake_t35: ComputePipelineState,
    shared_event: SharedEvent,
    event_counter: AtomicU64,
    buf_k: Buffer,
    buf_rc_bi: Buffer,
    buf_dispatch: Buffer,      // 2 * 24 VerifyDispatch slots (double-buffered for 2-subchunk pipeline)
    buf_bucket_counts: Buffer, // 2 * 24 * 16 u32s (shared, zeroed per subchunk on CPU)
    buf_bucket_items: Buffer,  // 15 * MAX_BUCKET_STRIDE u32s (private)
    buf_sha2_meta: Buffer,
    buf_shake_meta: Buffer,
    buf_sig_nodes: Buffer,
    buf_fors_roots: Buffer,
    buf_wots_ends: Buffer,
    buf_verdicts: Buffer,
}

impl MetalVerifyEngine {
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("No Metal GPU device found")?;
        let queue = device.new_command_queue();
        let lib = device
            .new_library_with_source(SHADER_SRC, &CompileOptions::new())
            .map_err(|e| format!("Metal verify shader compile error: {e}"))?;

        let make_pipe = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("Missing verify kernel {name}: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("Verify pipeline {name} error: {e}"))
        };

        let pipe_sha2_fors = make_pipe("verify_sha2_fors_paths")?;
        let pipe_sha2_tk = make_pipe("verify_sha2_fors_tk")?;
        let pipe_sha2_wots = make_pipe("verify_sha2_wots_ends")?;
        let pipe_sha2_t35 = make_pipe("verify_sha2_t35_auth")?;
        let pipe_shake_fors = make_pipe("verify_shake_fors_paths")?;
        let pipe_shake_tk = make_pipe("verify_shake_fors_tk")?;
        let pipe_shake_wots = make_pipe("verify_shake_wots_ends")?;
        let pipe_shake_t35 = make_pipe("verify_shake_t35_auth")?;
        let shared_event = device.new_shared_event();

        let shared = MTLResourceOptions::StorageModeShared;
        let private = MTLResourceOptions::StorageModePrivate;

        let buf_k = device.new_buffer_with_data(
            SHA256_K.as_ptr() as *const _,
            (SHA256_K.len() * 4) as u64,
            shared,
        );
        let buf_rc_bi = device.new_buffer_with_data(
            KECCAK_RC_BI.as_ptr() as *const _,
            (KECCAK_RC_BI.len() * 8) as u64,
            shared,
        );
        let buf_dispatch = device.new_buffer(
            (2 * 24 * core::mem::size_of::<VerifyDispatch>()) as u64,
            shared,
        );
        let buf_bucket_counts = device.new_buffer((2 * 24 * 16 * 4) as u64, shared);
        let buf_bucket_items = device.new_buffer((15 * MAX_BUCKET_STRIDE * 4) as u64, private);
        let buf_sha2_meta = device.new_buffer(
            (MAX_VERIFY_CHUNK * core::mem::size_of::<VerifySha2Meta>()) as u64,
            shared,
        );
        let buf_shake_meta = device.new_buffer(
            (MAX_VERIFY_CHUNK * core::mem::size_of::<VerifyShakeMeta>()) as u64,
            shared,
        );
        let buf_sig_nodes = device.new_buffer((MAX_STAGING_NODES * 16) as u64, shared);
        let buf_fors_roots = device.new_buffer((MAX_VERIFY_CHUNK * 36 * 16) as u64, private);
        let buf_wots_ends = device.new_buffer((MAX_VERIFY_CHUNK * 35 * 16) as u64, private);
        let buf_verdicts = device.new_buffer(MAX_VERIFY_CHUNK as u64, shared);

        Ok(Self {
            device,
            queue,
            pipe_sha2_fors,
            pipe_sha2_tk,
            pipe_sha2_wots,
            pipe_sha2_t35,
            pipe_shake_fors,
            pipe_shake_tk,
            pipe_shake_wots,
            pipe_shake_t35,
            shared_event,
            event_counter: AtomicU64::new(0),
            buf_k,
            buf_rc_bi,
            buf_dispatch,
            buf_bucket_counts,
            buf_bucket_items,
            buf_sha2_meta,
            buf_shake_meta,
            buf_sig_nodes,
            buf_fors_roots,
            buf_wots_ends,
            buf_verdicts,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Encodes and commits one SHA-2 verification subchunk `[item_off .. item_off + b]` using
    /// slot `slot_idx` (`0` or `1`) of `buf_dispatch` and `buf_bucket_counts`.
    fn submit_sha2_subchunk<P: Sha2Cat1Params>(
        &self,
        pool: &FastPool,
        items: &[VerifyItem<'_>],
        sub: &[usize],
        item_off: usize,
        slot_idx: usize,
    ) -> u64 {
        let b = sub.len();
        let sig_nodes_per_item = (P::SIG_LEN - N) / N;
        let fors_nodes = P::K * (1 + P::A);
        let bucket_stride = b * LEN;

        let meta_base = self.buf_sha2_meta.contents() as usize
            + item_off * core::mem::size_of::<VerifySha2Meta>();
        let sig_base = self.buf_sig_nodes.contents() as usize
            + item_off * sig_nodes_per_item * N;

        // Parallel CPU H_msg + midstate + ZERO-COPY memcpy signature staging (GPU bswap32 on load!)
        pool.run_tasks(b, &|ci| {
            let orig = sub[ci];
            let (pk, ctx, msg, sig) = items[orig];
            let pk_seed: [u8; N] = pk[0..N].try_into().unwrap();
            let pk_root: [u8; N] = pk[N..2 * N].try_into().unwrap();
            let r: [u8; N] = sig[0..N].try_into().unwrap();

            let mid = Sha256Midstate::from_pk_seed(&pk_seed);
            let mut digest_buf = [0u8; 34];
            if P::M == 30 {
                digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &pk_seed, &pk_root, ctx, msg));
            } else {
                digest_buf.copy_from_slice(&h_msg::<34>(&r, &pk_seed, &pk_root, ctx, msg));
            }
            let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
                parse_digest_verify::<P>(&digest_buf[..P::M]);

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
            unsafe {
                *(meta_base as *mut VerifySha2Meta).add(ci) = meta;
                let dst = (sig_base as *mut u8).add(ci * sig_nodes_per_item * N);
                core::ptr::copy_nonoverlapping(sig.as_ptr().add(N), dst, sig_nodes_per_item * N);
            }
        });

        let disp_stride = core::mem::size_of::<VerifyDispatch>() as u64;
        let disp_slot_off = (slot_idx * 24) as u64 * disp_stride;
        let bcnt_slot_off = (slot_idx * 24 * 16 * 4) as u64;
        let meta_buf_off = (item_off * core::mem::size_of::<VerifySha2Meta>()) as u64;
        let sig_buf_off = (item_off * sig_nodes_per_item * N) as u64;
        let verdict_buf_off = item_off as u64;

        unsafe {
            let dp = (self.buf_dispatch.contents() as *mut VerifyDispatch).add(slot_idx * 24);
            for j in 0..P::D {
                *dp.add(j) = VerifyDispatch {
                    batch_size: b as u32,
                    layer: j as u32,
                    k_trees: P::K as u32,
                    a_height: P::A as u32,
                    d_layers: P::D as u32,
                    hp: P::HP as u32,
                    sig_nodes: sig_nodes_per_item as u32,
                    fors_nodes: fors_nodes as u32,
                    bucket_stride: bucket_stride as u32,
                    _pad0: 0,
                };
            }
            let bp = (self.buf_bucket_counts.contents() as *mut u8).add(bcnt_slot_off as usize);
            core::ptr::write_bytes(bp, 0, P::D * 16 * 4);
        }

        // Fixed worst-case grid covering up to 15 SIMDgroup-padded buckets with 0% divergence!
        let wots_grid = (((b * LEN + 15 * 31) + 63) & !63) as u64;
        let next_ev = self.event_counter.fetch_add(1, Ordering::Relaxed) + 1;
        objc::rc::autoreleasepool(|| {
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();

            // Pass 1: FORS paths [K * B] (SoA)
            enc.set_compute_pipeline_state(&self.pipe_sha2_fors);
            enc.set_buffer(0, Some(&self.buf_dispatch), disp_slot_off);
            enc.set_buffer(1, Some(&self.buf_k), 0);
            enc.set_buffer(2, Some(&self.buf_sha2_meta), meta_buf_off);
            enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
            enc.set_buffer(4, Some(&self.buf_fors_roots), 0);
            enc.dispatch_threads(MTLSize::new((b * P::K) as u64, 1, 1), MTLSize::new(64, 1, 1));

            // Pass 2: Unrolled SoA T_K -> emit layer-0 15-bucket queue [B]
            enc.set_compute_pipeline_state(&self.pipe_sha2_tk);
            enc.set_buffer(0, Some(&self.buf_dispatch), disp_slot_off);
            enc.set_buffer(1, Some(&self.buf_k), 0);
            enc.set_buffer(2, Some(&self.buf_sha2_meta), meta_buf_off);
            enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
            enc.set_buffer(4, Some(&self.buf_fors_roots), 0);
            enc.set_buffer(5, Some(&self.buf_wots_ends), 0);
            enc.set_buffer(6, Some(&self.buf_bucket_counts), bcnt_slot_off);
            enc.set_buffer(7, Some(&self.buf_bucket_items), 0);
            enc.dispatch_threads(MTLSize::new(b as u64, 1, 1), MTLSize::new(32, 1, 1));

            // Layers 0..D: Single-dispatch 15-bucket WOTS+ -> unrolled SoA T_35 + XMSS auth
            for j in 0..P::D {
                let doff = disp_slot_off + (j as u64) * disp_stride;
                enc.set_compute_pipeline_state(&self.pipe_sha2_wots);
                enc.set_buffer(0, Some(&self.buf_dispatch), doff);
                enc.set_buffer(1, Some(&self.buf_k), 0);
                enc.set_buffer(2, Some(&self.buf_sha2_meta), meta_buf_off);
                enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
                enc.set_buffer(4, Some(&self.buf_bucket_counts), bcnt_slot_off);
                enc.set_buffer(5, Some(&self.buf_bucket_items), 0);
                enc.set_buffer(6, Some(&self.buf_wots_ends), 0);
                enc.dispatch_threads(MTLSize::new(wots_grid, 1, 1), MTLSize::new(64, 1, 1));

                enc.set_compute_pipeline_state(&self.pipe_sha2_t35);
                enc.set_buffer(0, Some(&self.buf_dispatch), doff);
                enc.set_buffer(1, Some(&self.buf_k), 0);
                enc.set_buffer(2, Some(&self.buf_sha2_meta), meta_buf_off);
                enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
                enc.set_buffer(4, Some(&self.buf_wots_ends), 0);
                enc.set_buffer(5, Some(&self.buf_bucket_counts), bcnt_slot_off);
                enc.set_buffer(6, Some(&self.buf_bucket_items), 0);
                enc.set_buffer(7, Some(&self.buf_verdicts), verdict_buf_off);
                enc.dispatch_threads(MTLSize::new(b as u64, 1, 1), MTLSize::new(32, 1, 1));
            }

            enc.end_encoding();
            cmd.encode_signal_event(&self.shared_event, next_ev);
            cmd.commit();
        });
        next_ev
    }

    fn submit_shake_subchunk<P: Sha2Cat1Params>(
        &self,
        pool: &FastPool,
        items: &[VerifyItem<'_>],
        sub: &[usize],
        item_off: usize,
        slot_idx: usize,
    ) -> u64 {
        let b = sub.len();
        let sig_nodes_per_item = (P::SIG_LEN - N) / N;
        let fors_nodes = P::K * (1 + P::A);
        let bucket_stride = b * LEN;

        let meta_base = self.buf_shake_meta.contents() as usize
            + item_off * core::mem::size_of::<VerifyShakeMeta>();
        let sig_base = self.buf_sig_nodes.contents() as usize
            + item_off * sig_nodes_per_item * N;

        pool.run_tasks(b, &|ci| {
            let orig = sub[ci];
            let (pk, ctx, msg, sig) = items[orig];
            let pk_seed: [u8; N] = pk[0..N].try_into().unwrap();
            let pk_root: [u8; N] = pk[N..2 * N].try_into().unwrap();
            let r: [u8; N] = sig[0..N].try_into().unwrap();

            let mut digest_buf = [0u8; 34];
            if P::M == 30 {
                digest_buf[..30]
                    .copy_from_slice(&h_msg_shake::<30>(&r, &pk_seed, &pk_root, ctx, msg));
            } else {
                digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &pk_seed, &pk_root, ctx, msg));
            }
            let (idx_tree, idx_leaf, fors_indices, layer_trees, layer_leaves) =
                parse_digest_verify::<P>(&digest_buf[..P::M]);

            let pk_u64 = bytes_to_shake_node(&pk_seed);
            let meta = VerifyShakeMeta {
                pk_seed_bi: [to_bi_u64(pk_u64[0]), to_bi_u64(pk_u64[1])],
                pk_root: bytes_to_shake_node(&pk_root),
                idx_tree,
                idx_leaf,
                _pad: 0,
                fors_indices,
                layer_trees,
                layer_leaves,
            };
            unsafe {
                *(meta_base as *mut VerifyShakeMeta).add(ci) = meta;
                let dst = (sig_base as *mut ShakeNode).add(ci * sig_nodes_per_item);
                core::ptr::copy_nonoverlapping(
                    sig.as_ptr().add(N),
                    dst as *mut u8,
                    sig_nodes_per_item * N,
                );
            }
        });

        let disp_stride = core::mem::size_of::<VerifyDispatch>() as u64;
        let disp_slot_off = (slot_idx * 24) as u64 * disp_stride;
        let bcnt_slot_off = (slot_idx * 24 * 16 * 4) as u64;
        let meta_buf_off = (item_off * core::mem::size_of::<VerifyShakeMeta>()) as u64;
        let sig_buf_off = (item_off * sig_nodes_per_item * N) as u64;
        let verdict_buf_off = item_off as u64;

        unsafe {
            let dp = (self.buf_dispatch.contents() as *mut VerifyDispatch).add(slot_idx * 24);
            for j in 0..P::D {
                *dp.add(j) = VerifyDispatch {
                    batch_size: b as u32,
                    layer: j as u32,
                    k_trees: P::K as u32,
                    a_height: P::A as u32,
                    d_layers: P::D as u32,
                    hp: P::HP as u32,
                    sig_nodes: sig_nodes_per_item as u32,
                    fors_nodes: fors_nodes as u32,
                    bucket_stride: bucket_stride as u32,
                    _pad0: 0,
                };
            }
            let bp = (self.buf_bucket_counts.contents() as *mut u8).add(bcnt_slot_off as usize);
            core::ptr::write_bytes(bp, 0, P::D * 16 * 4);
        }

        let wots_grid = (((b * LEN + 15 * 31) + 31) & !31) as u64;
        let next_ev = self.event_counter.fetch_add(1, Ordering::Relaxed) + 1;
        objc::rc::autoreleasepool(|| {
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();

            enc.set_compute_pipeline_state(&self.pipe_shake_fors);
            enc.set_buffer(0, Some(&self.buf_dispatch), disp_slot_off);
            enc.set_buffer(1, Some(&self.buf_rc_bi), 0);
            enc.set_buffer(2, Some(&self.buf_shake_meta), meta_buf_off);
            enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
            enc.set_buffer(4, Some(&self.buf_fors_roots), 0);
            enc.dispatch_threads(MTLSize::new((b * P::K) as u64, 1, 1), MTLSize::new(32, 1, 1));

            enc.set_compute_pipeline_state(&self.pipe_shake_tk);
            enc.set_buffer(0, Some(&self.buf_dispatch), disp_slot_off);
            enc.set_buffer(1, Some(&self.buf_rc_bi), 0);
            enc.set_buffer(2, Some(&self.buf_shake_meta), meta_buf_off);
            enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
            enc.set_buffer(4, Some(&self.buf_fors_roots), 0);
            enc.set_buffer(5, Some(&self.buf_wots_ends), 0);
            enc.set_buffer(6, Some(&self.buf_bucket_counts), bcnt_slot_off);
            enc.set_buffer(7, Some(&self.buf_bucket_items), 0);
            enc.dispatch_threads(MTLSize::new(b as u64, 1, 1), MTLSize::new(32, 1, 1));

            for j in 0..P::D {
                let doff = disp_slot_off + (j as u64) * disp_stride;
                enc.set_compute_pipeline_state(&self.pipe_shake_wots);
                enc.set_buffer(0, Some(&self.buf_dispatch), doff);
                enc.set_buffer(1, Some(&self.buf_rc_bi), 0);
                enc.set_buffer(2, Some(&self.buf_shake_meta), meta_buf_off);
                enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
                enc.set_buffer(4, Some(&self.buf_bucket_counts), bcnt_slot_off);
                enc.set_buffer(5, Some(&self.buf_bucket_items), 0);
                enc.set_buffer(6, Some(&self.buf_wots_ends), 0);
                enc.dispatch_threads(MTLSize::new(wots_grid, 1, 1), MTLSize::new(32, 1, 1));

                enc.set_compute_pipeline_state(&self.pipe_shake_t35);
                enc.set_buffer(0, Some(&self.buf_dispatch), doff);
                enc.set_buffer(1, Some(&self.buf_rc_bi), 0);
                enc.set_buffer(2, Some(&self.buf_shake_meta), meta_buf_off);
                enc.set_buffer(3, Some(&self.buf_sig_nodes), sig_buf_off);
                enc.set_buffer(4, Some(&self.buf_wots_ends), 0);
                enc.set_buffer(5, Some(&self.buf_bucket_counts), bcnt_slot_off);
                enc.set_buffer(6, Some(&self.buf_bucket_items), 0);
                enc.set_buffer(7, Some(&self.buf_verdicts), verdict_buf_off);
                enc.dispatch_threads(MTLSize::new(b as u64, 1, 1), MTLSize::new(32, 1, 1));
            }

            enc.end_encoding();
            cmd.encode_signal_event(&self.shared_event, next_ev);
            cmd.commit();
        });
        next_ev
    }

    /// Batch-verify arbitrary distinct `SLH-DSA-SHA2-128{s,f}` signatures on Metal GPU + CPU.
    pub fn verify_batch_sha2<P: Sha2Cat1Params>(
        &self,
        pool: &FastPool,
        items: &[VerifyItem<'_>],
    ) -> Vec<bool> {
        let total = items.len();
        if total == 0 {
            return Vec::new();
        }
        let mut results = vec![false; total];
        let sig_nodes_per_item = (P::SIG_LEN - N) / N;

        let mut valid_indices = Vec::with_capacity(total);
        for (i, &(_, ctx, _, sig)) in items.iter().enumerate() {
            if ctx.len() <= 255 && sig.len() == P::SIG_LEN {
                valid_indices.push(i);
            }
        }
        if valid_indices.is_empty() {
            return results;
        }

        // Below B=512, CPU 14T avoids Metal dispatch overhead for SHA2.
        if valid_indices.len() < 512 && pool.num_threads() >= 4 {
            return crate::slh::verify_batch::<P>(pool, items);
        }

        // Empirically optimal hybrid GPU+CPU split (`77%` GPU for 128s, `72%` GPU for 128f).
        let gpu_pct = if P::D <= 8 { 77 } else { 72 };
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
            unsafe { core::ptr::write_bytes(self.buf_verdicts.contents() as *mut u8, 0, b); }
            // Two-subchunk lead-in pipeline hides CPU staging behind GPU on large batches!
            let final_ev = if b >= 1536 {
                let lead = if P::D <= 8 { 768 } else { 384 }.min(b / 2);
                let _ev0 = self.submit_sha2_subchunk::<P>(pool, items, &chunk[..lead], 0, 0);
                self.submit_sha2_subchunk::<P>(pool, items, &chunk[lead..], lead, 1)
            } else {
                self.submit_sha2_subchunk::<P>(pool, items, chunk, 0, 0)
            };

            if cpu_offset < cpu_indices.len() {
                let cpu_take = ((cpu_indices.len() * b) / gpu_indices.len().max(1))
                    .max(1)
                    .min(cpu_indices.len() - cpu_offset);
                let cpu_slice = &cpu_indices[cpu_offset..cpu_offset + cpu_take];
                cpu_offset += cpu_take;
                let res_ptr = results.as_mut_ptr() as usize;
                pool.run_tasks(cpu_slice.len(), &|k| {
                    let orig = cpu_slice[k];
                    let (pk, ctx, msg, sig) = items[orig];
                    let ok = crate::slh::verify::<P>(pk, ctx, msg, sig);
                    unsafe {
                        *(res_ptr as *mut bool).add(orig) = ok;
                    }
                });
            }

            while self.shared_event.signaled_value() < final_ev {
                core::hint::spin_loop();
            }

            let verdicts = unsafe {
                core::slice::from_raw_parts(self.buf_verdicts.contents() as *const u8, b)
            };
            for (ci, &orig) in chunk.iter().enumerate() {
                results[orig] = verdicts[ci] != 0;
            }
        }
        if cpu_offset < cpu_indices.len() {
            let rem = &cpu_indices[cpu_offset..];
            let res_ptr = results.as_mut_ptr() as usize;
            pool.run_tasks(rem.len(), &|k| {
                let orig = rem[k];
                let (pk, ctx, msg, sig) = items[orig];
                let ok = crate::slh::verify::<P>(pk, ctx, msg, sig);
                unsafe {
                    *(res_ptr as *mut bool).add(orig) = ok;
                }
            });
        }

        results
    }

    /// Batch-verify arbitrary distinct `SLH-DSA-SHAKE-128{s,f}` signatures on Metal GPU + CPU.
    pub fn verify_batch_shake<P: Sha2Cat1Params>(
        &self,
        pool: &FastPool,
        items: &[VerifyItem<'_>],
    ) -> Vec<bool> {
        let total = items.len();
        if total == 0 {
            return Vec::new();
        }
        let mut results = vec![false; total];
        let sig_nodes_per_item = (P::SIG_LEN - N) / N;

        let mut valid_indices = Vec::with_capacity(total);
        for (i, &(_, ctx, _, sig)) in items.iter().enumerate() {
            if ctx.len() <= 255 && sig.len() == P::SIG_LEN {
                valid_indices.push(i);
            }
        }
        if valid_indices.is_empty() {
            return results;
        }

        let gpu_pct = if P::D <= 8 { 86 } else { 85 };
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
            unsafe { core::ptr::write_bytes(self.buf_verdicts.contents() as *mut u8, 0, b); }
            let final_ev = if b >= 1536 {
                let lead = if P::D <= 8 { 768 } else { 384 }.min(b / 2);
                let _ev0 = self.submit_shake_subchunk::<P>(pool, items, &chunk[..lead], 0, 0);
                self.submit_shake_subchunk::<P>(pool, items, &chunk[lead..], lead, 1)
            } else {
                self.submit_shake_subchunk::<P>(pool, items, chunk, 0, 0)
            };

            if cpu_offset < cpu_indices.len() {
                let cpu_take = ((cpu_indices.len() * b) / gpu_indices.len().max(1))
                    .max(1)
                    .min(cpu_indices.len() - cpu_offset);
                let cpu_slice = &cpu_indices[cpu_offset..cpu_offset + cpu_take];
                cpu_offset += cpu_take;
                let res_ptr = results.as_mut_ptr() as usize;
                pool.run_tasks(cpu_slice.len(), &|k| {
                    let orig = cpu_slice[k];
                    let (pk, ctx, msg, sig) = items[orig];
                    let ok = crate::slh_shake::verify_shake::<P>(pk, ctx, msg, sig);
                    unsafe {
                        *(res_ptr as *mut bool).add(orig) = ok;
                    }
                });
            }

            while self.shared_event.signaled_value() < final_ev {
                core::hint::spin_loop();
            }

            let verdicts = unsafe {
                core::slice::from_raw_parts(self.buf_verdicts.contents() as *const u8, b)
            };
            for (ci, &orig) in chunk.iter().enumerate() {
                results[orig] = verdicts[ci] != 0;
            }
        }
        if cpu_offset < cpu_indices.len() {
            let rem = &cpu_indices[cpu_offset..];
            let res_ptr = results.as_mut_ptr() as usize;
            pool.run_tasks(rem.len(), &|k| {
                let orig = rem[k];
                let (pk, ctx, msg, sig) = items[orig];
                let ok = crate::slh_shake::verify_shake::<P>(pk, ctx, msg, sig);
                unsafe {
                    *(res_ptr as *mut bool).add(orig) = ok;
                }
            });
        }

        results
    }
}
