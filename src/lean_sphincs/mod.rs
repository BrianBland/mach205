//! High-performance Rust + SIMD + Metal GPU implementation of Ethereum's `leanSPHINCS`
//! (`leanSPHINCS:160-v1`), conforming bit-for-bit to
//! <https://github.com/ethereum/lean-sphincs> (`formal/Scheme/Spec.lean`).
//!
//! Note: `leanSPHINCS:160-v1` is an Ethereum Lean Consensus candidate specification
//! currently undergoing audit alongside the standardized NIST FIPS 205 SLH-DSA modules
//! ([`crate::slh`] and [`crate::slh_shake`]).

pub(crate) mod keccak;
/// Apple Metal GPU backend for `leanSPHINCS:160-v1` (macOS with `metal-gpu`).
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod gpu_metal;

use crate::pool::FastPool;
use keccak::{
    KECCAK256_DS, RATE_BYTES, RATE_LANES, SHAKE256_DS, keccak_f1600, keccak_f1600_row0, keccak256,
    permute_batch, permute_batch_row0, shake256,
};
use std::sync::atomic::{AtomicU64, Ordering};

/// Hash output length in bytes (160 bits).
pub const N: usize = 20;
/// Hypertree layer heights, bottom layer first: 5 + 5 + 20 = 30.
pub const LAYERS: [usize; 3] = [5, 5, 20];
/// FORS trees and height.
pub const K: usize = 17;
pub const A: usize = 10;
pub const FORS_LEAVES: usize = 1 << A; // 1024
/// WOTS+C parameters.
pub const V: usize = 40;
pub const W: usize = 16;
pub const T: u32 = 375;
/// Input sizes.
pub const MSG_LEN: usize = 40;
pub const SEED_LEN: usize = 32;
pub const PK_LEN: usize = 2 * N; // 40
pub const SIG_LEN: usize = N + K * (A + 1) * N + (4 + V * N + 5 * N) + (4 + V * N + 5 * N) + (4 + V * N + 20 * N); // 6772
pub const ATTEMPTS: u64 = 1u64 << 32;

pub const TAG: &[u8; 11] = b"leanSPHINCS";
pub const FRAME: &[u8; 20] = b"\x00\x12leanSPHINCS:160-v1";

// Address types (0..=6 match FIPS 205; 7..=9 are leanSPHINCS extensions).
pub const CHAIN: u8 = 0;
pub const WOTS_PK: u8 = 1;
pub const TREE: u8 = 2;
pub const FORS_TREE: u8 = 3;
pub const FORS_ROOTS: u8 = 4;
pub const WOTS_PRF: u8 = 5;
pub const FORS_PRF: u8 = 6;
pub const ENCODING: u8 = 7;
pub const SURROGATE: u8 = 8;
pub const KEYS: u8 = 9;

/// Pruning profile: height `b` of the kept subtree at the top layer (`2^b` leaves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// `b = 10` (1,024 kept top leaves; 41,140 B state; 130,687 signing requests).
    Standard = 10,
    /// `b = 20` (1,048,576 kept top leaves; 41,943,020 B state; 33,981,680 signing requests).
    Automated = 20,
}

impl Profile {
    #[inline(always)]
    pub const fn b(self) -> usize {
        self as usize
    }
}

/// 20-byte hash node packed as `(u64, u64, u32)` little-endian words for zero-copy lane packing.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Node {
    pub w0: u64,
    pub w1: u64,
    pub w2: u32,
}

impl Node {
    #[inline(always)]
    pub fn from_bytes(b: &[u8]) -> Self {
        Self {
            w0: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            w1: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            w2: u32::from_le_bytes(b[16..20].try_into().unwrap()),
        }
    }

    #[inline(always)]
    pub fn from_row0(r0: &[u64; 25]) -> Self {
        Self {
            w0: r0[0],
            w1: r0[1],
            w2: r0[2] as u32,
        }
    }

    #[inline(always)]
    pub fn from_row0_arr(r0: &[u64; 5]) -> Self {
        Self {
            w0: r0[0],
            w1: r0[1],
            w2: r0[2] as u32,
        }
    }

    #[inline(always)]
    pub fn to_bytes(self) -> [u8; N] {
        let mut out = [0u8; N];
        out[0..8].copy_from_slice(&self.w0.to_le_bytes());
        out[8..16].copy_from_slice(&self.w1.to_le_bytes());
        out[16..20].copy_from_slice(&self.w2.to_le_bytes());
        out
    }

    #[inline(always)]
    pub fn write_to(self, dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&self.w0.to_le_bytes());
        dst[8..16].copy_from_slice(&self.w1.to_le_bytes());
        dst[16..20].copy_from_slice(&self.w2.to_le_bytes());
    }
}

/// Public key `P || root` (40 bytes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PublicKey {
    pub bytes: [u8; PK_LEN],
}

/// Secret key holding the kept top-tree nodes and surrogates (matches `Spec.SecretKey`).
#[derive(Clone)]
pub struct SecretKey {
    pub seed: [u8; SEED_LEN],
    pub p: Node,
    pub prf: [u8; 32],
    pub root: Node,
    pub profile: Profile,
    /// Complete binary tree levels of the kept subtree: `kept[z]` has `2^(b - z)` nodes for `z in 0..=b`.
    pub kept: Vec<Vec<Node>>,
    /// `20 - b` surrogate siblings above the kept subtree.
    pub surrogates: Vec<Node>,
}

impl SecretKey {
    pub fn public_key(&self) -> PublicKey {
        let mut bytes = [0u8; PK_LEN];
        self.p.write_to(&mut bytes[0..N]);
        self.root.write_to(&mut bytes[N..2 * N]);
        PublicKey { bytes }
    }
}

/// Build the 22-byte FIPS 205 compressed address `ADRSc`.
#[inline(always)]
pub fn adrs_bytes(layer: u8, tree: u64, typ: u8, keypair: u32, word2: u32, word3: u32) -> [u8; 22] {
    let mut a = [0u8; 22];
    a[0] = layer;
    a[1..9].copy_from_slice(&tree.to_be_bytes());
    a[9] = typ;
    a[10..14].copy_from_slice(&keypair.to_be_bytes());
    a[14..18].copy_from_slice(&word2.to_be_bytes());
    a[18..22].copy_from_slice(&word3.to_be_bytes());
    a
}

/// Pack `P[20] || ADRSc[22]` into the first 5 full u64 lanes + low 16 bits of lane 5.
#[inline(always)]
fn pack_p_adrs(
    p: Node,
    layer: u8,
    tree: u64,
    typ: u8,
    keypair: u32,
    word2: u32,
    word3: u32,
) -> (u64, u64, u64, u64, u64, u64) {
    let tb = tree.to_be_bytes();
    let kp = keypair.to_be_bytes();
    let w2 = word2.to_be_bytes();
    let w3 = word3.to_be_bytes();

    let l0 = p.w0;
    let l1 = p.w1;
    let l2 = (p.w2 as u64)
        | ((layer as u64) << 32)
        | ((tb[0] as u64) << 40)
        | ((tb[1] as u64) << 48)
        | ((tb[2] as u64) << 56);
    let l3 = (tb[3] as u64)
        | ((tb[4] as u64) << 8)
        | ((tb[5] as u64) << 16)
        | ((tb[6] as u64) << 24)
        | ((tb[7] as u64) << 32)
        | ((typ as u64) << 40)
        | ((kp[0] as u64) << 48)
        | ((kp[1] as u64) << 56);
    let l4 = (kp[2] as u64)
        | ((kp[3] as u64) << 8)
        | ((w2[0] as u64) << 16)
        | ((w2[1] as u64) << 24)
        | ((w2[2] as u64) << 32)
        | ((w2[3] as u64) << 40)
        | ((w3[0] as u64) << 48)
        | ((w3[1] as u64) << 56);
    let l5_lo = (w3[2] as u64) | ((w3[3] as u64) << 8);
    (l0, l1, l2, l3, l4, l5_lo)
}

/// Build a single-block Keccak-256 state for `th(P, adrs, x[20])` (62 bytes total).
#[inline(always)]
pub(crate) fn state_th_1(
    p: Node,
    ctx: (u8, u64, u8, u32),
    words: (u32, u32),
    x: Node,
) -> [u64; 25] {
    let (l0, l1, l2, l3, l4, l5_lo) = pack_p_adrs(p, ctx.0, ctx.1, ctx.2, ctx.3, words.0, words.1);
    let mut st = [0u64; 25];
    st[0] = l0;
    st[1] = l1;
    st[2] = l2;
    st[3] = l3;
    st[4] = l4;
    st[5] = l5_lo | (x.w0 << 16);
    st[6] = (x.w0 >> 48) | (x.w1 << 16);
    st[7] = (x.w1 >> 48) | ((x.w2 as u64) << 16) | ((KECCAK256_DS as u64) << 48);
    st[16] = 1u64 << 63;
    st
}

/// Build a single-block Keccak-256 state for `th(P, adrs, left[20] || right[20])` (82 bytes total).
#[inline(always)]
pub(crate) fn state_th_2(
    p: Node,
    ctx: (u8, u64, u8, u32),
    words: (u32, u32),
    left: Node,
    right: Node,
) -> [u64; 25] {
    let (l0, l1, l2, l3, l4, l5_lo) = pack_p_adrs(p, ctx.0, ctx.1, ctx.2, ctx.3, words.0, words.1);
    let mut st = [0u64; 25];
    st[0] = l0;
    st[1] = l1;
    st[2] = l2;
    st[3] = l3;
    st[4] = l4;
    st[5] = l5_lo | (left.w0 << 16);
    st[6] = (left.w0 >> 48) | (left.w1 << 16);
    st[7] = (left.w1 >> 48) | ((left.w2 as u64) << 16) | (right.w0 << 48);
    st[8] = (right.w0 >> 16) | (right.w1 << 48);
    st[9] = (right.w1 >> 16) | ((right.w2 as u64) << 48);
    st[10] = ((right.w2 as u64) >> 16) | ((KECCAK256_DS as u64) << 16);
    st[16] = 1u64 << 63;
    st
}

/// Build a single-block Keccak-256 state for `encoding(P, layer, tree, leaf, M[20], counter_u32)` (66 bytes).
#[inline(always)]
pub(crate) fn state_encoding(p: Node, layer: u8, tree: u64, leaf: u32, m: Node, counter: u32) -> [u64; 25] {
    let (l0, l1, l2, l3, l4, _l5_lo) = pack_p_adrs(p, layer, tree, ENCODING, leaf, 0, 0);
    let c_be = counter.swap_bytes() as u64; // bytes of counter.to_be_bytes() packed little-endian
    let mut st = [0u64; 25];
    st[0] = l0;
    st[1] = l1;
    st[2] = l2;
    st[3] = l3;
    st[4] = l4;
    st[5] = m.w0 << 16;
    st[6] = (m.w0 >> 48) | (m.w1 << 16);
    st[7] = (m.w1 >> 48) | ((m.w2 as u64) << 16) | ((c_be & 0xFFFF) << 48);
    st[8] = (c_be >> 16) | ((KECCAK256_DS as u64) << 16);
    st[16] = 1u64 << 63;
    st
}

/// Build a SHAKE256 absorb state for `secrets(P, S[32], adrs)` (74 bytes total).
#[inline(always)]
pub(crate) fn state_shake_secrets(
    p: Node,
    s: &[u8; SEED_LEN],
    ctx: (u8, u64, u8, u32),
    words: (u32, u32),
) -> [u64; 25] {
    let (l0, l1, l2, l3, l4, l5_lo) = pack_p_adrs(p, ctx.0, ctx.1, ctx.2, ctx.3, words.0, words.1);
    let s0 = u64::from_le_bytes(s[0..8].try_into().unwrap());
    let s1 = u64::from_le_bytes(s[8..16].try_into().unwrap());
    let s2 = u64::from_le_bytes(s[16..24].try_into().unwrap());
    let s3 = u64::from_le_bytes(s[24..32].try_into().unwrap());
    let mut st = [0u64; 25];
    st[0] = l0;
    st[1] = l1;
    st[2] = l2;
    st[3] = l3;
    st[4] = l4;
    st[5] = l5_lo | (s0 << 16);
    st[6] = (s0 >> 48) | (s1 << 16);
    st[7] = (s1 >> 48) | (s2 << 16);
    st[8] = (s2 >> 48) | (s3 << 16);
    st[9] = (s3 >> 48) | ((SHAKE256_DS as u64) << 16);
    st[16] = 1u64 << 63;
    st
}

/// SWAR sum of the first 40 nibbles (20 bytes) stored in `(l0, l1, l2 & 0xFFFF_FFFF)`.
#[inline(always)]
pub fn sum_40_nibbles(l0: u64, l1: u64, l2: u64) -> u32 {
    const LO: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    let s0 = (l0 & LO) + ((l0 >> 4) & LO);
    let s1 = (l1 & LO) + ((l1 >> 4) & LO);
    let l2_lo = l2 & 0xFFFF_FFFF;
    let s2 = (l2_lo & 0x0F0F_0F0F) + ((l2_lo >> 4) & 0x0F0F_0F0F);
    // Max per byte lane is 30 + 30 + 30 = 90 < 255; accumulate in 16-bit lanes (max 600 << 65535).
    let bytes = s0 + s1 + s2;
    const MASK16: u64 = 0x00FF_00FF_00FF_00FF;
    let u16s = (bytes & MASK16) + ((bytes >> 8) & MASK16);
    (u16s.wrapping_mul(0x0001_0001_0001_0001) >> 48) as u32
}

/// Extract 40 WOTS+C 4-bit digits (MSN first) from the first 20 bytes of `row0`.
#[inline(always)]
pub fn extract_40_digits(l0: u64, l1: u64, l2: u64) -> [u8; V] {
    let mut b = [0u8; 20];
    b[0..8].copy_from_slice(&l0.to_le_bytes());
    b[8..16].copy_from_slice(&l1.to_le_bytes());
    b[16..20].copy_from_slice(&(l2 as u32).to_le_bytes());
    let mut d = [0u8; V];
    for i in 0..20 {
        d[2 * i] = b[i] >> 4;
        d[2 * i + 1] = b[i] & 0x0F;
    }
    d
}

/// Multi-block Keccak-256 for `th(P, adrs, payload)` where `payload` is a slice of `Node`s.
pub(crate) fn th_nodes_scalar(
    p: Node,
    layer: u8,
    tree: u64,
    typ: u8,
    keypair: u32,
    nodes: &[Node],
) -> Node {
    let total = 42 + nodes.len() * N;
    let mut buf = [0u8; 42 + V * N]; // max 842 bytes (WOTS_PK)
    p.write_to(&mut buf[0..N]);
    buf[N..42].copy_from_slice(&adrs_bytes(layer, tree, typ, keypair, 0, 0));
    for (i, &nd) in nodes.iter().enumerate() {
        nd.write_to(&mut buf[42 + i * N..42 + (i + 1) * N]);
    }
    let h = keccak256(&buf[..total]);
    Node::from_bytes(&h[..N])
}

/// Batch multi-block Keccak-256 for `WOTS_PK` (`B` leaves, each 842 bytes = 7 blocks).
pub(crate) fn wots_pk_compress_batch(
    p: Node,
    layer: u8,
    tree: u64,
    leaf_indices: &[u32],
    ends: &[[Node; V]],
    out: &mut [Node],
) {
    let count = leaf_indices.len();
    debug_assert!(count <= 8);
    let mut bufs = [[0u8; 7 * RATE_BYTES]; 8];
    for k in 0..count {
        let buf = &mut bufs[k];
        p.write_to(&mut buf[0..N]);
        buf[N..42].copy_from_slice(&adrs_bytes(layer, tree, WOTS_PK, leaf_indices[k], 0, 0));
        for c in 0..V {
            ends[k][c].write_to(&mut buf[42 + c * N..42 + (c + 1) * N]);
        }
        buf[842] = KECCAK256_DS;
        buf[7 * RATE_BYTES - 1] |= 0x80;
    }
    let mut states = [[0u64; 25]; 8];
    for blk in 0..7 {
        let off = blk * RATE_BYTES;
        for k in 0..count {
            for i in 0..RATE_LANES {
                states[k][i] ^= u64::from_le_bytes(
                    bufs[k][off + 8 * i..off + 8 * i + 8].try_into().unwrap(),
                );
            }
        }
        if blk < 6 {
            permute_batch(&mut states[..count]);
        } else {
            permute_batch_row0(&mut states[..count]);
        }
    }
    for k in 0..count {
        out[k] = Node::from_row0(&states[k]);
    }
}

/// Derive `V = 40` WOTS+C secret starts (800 bytes = 6 squeeze blocks) for `count <= 8` leaves in parallel.
pub(crate) fn wots_secrets_batch(
    p: Node,
    s: &[u8; SEED_LEN],
    layer: u8,
    tree: u64,
    leaf_indices: &[u32],
    starts_out: &mut [[Node; V]],
) {
    let count = leaf_indices.len();
    debug_assert!(count <= 8);
    let mut states = [[0u64; 25]; 8];
    for k in 0..count {
        states[k] = state_shake_secrets(p, s, (layer, tree, WOTS_PRF, leaf_indices[k]), (0, 0));
    }
    let mut raw = [[0u8; 6 * RATE_BYTES]; 8];
    for blk in 0..6 {
        permute_batch(&mut states[..count]);
        let off = blk * RATE_BYTES;
        for k in 0..count {
            for i in 0..RATE_LANES {
                raw[k][off + 8 * i..off + 8 * i + 8]
                    .copy_from_slice(&states[k][i].to_le_bytes());
            }
        }
    }
    for k in 0..count {
        for c in 0..V {
            starts_out[k][c] = Node::from_bytes(&raw[k][c * N..(c + 1) * N]);
        }
    }
}

/// Compute `count <= 8` WOTS+C public keys in parallel using SIMD multi-way Keccak.
/// If `capture_leaf == Some(idx)` matches one of `leaf_indices`, stores all `V * W` chain nodes
/// (`chains_out[c][j]` = node after `j` steps, `j in 0..W`) so signing that leaf requires 0 extra hashes!
fn wots_pk_batch(
    p: Node,
    s: &[u8; SEED_LEN],
    layer: u8,
    tree: u64,
    leaf_indices: &[u32],
    pks_out: &mut [Node],
    capture: Option<(u32, &mut [[Node; W]; V])>,
) {
    let (capture_leaf, mut capture_chains) = match capture {
        Some((lf, ch)) => (Some(lf), Some(ch)),
        None => (None, None),
    };
    let count = leaf_indices.len();
    debug_assert!(count <= 8);
    let mut vals = [[Node::default(); V]; 8];
    wots_secrets_batch(p, s, layer, tree, leaf_indices, &mut vals[..count]);

    // Check if any leaf in this batch should capture intermediate chain values.
    let cap_pos = capture_leaf.and_then(|target| leaf_indices.iter().position(|&idx| idx == target));
    if let (Some(pos), Some(ref mut cap)) = (cap_pos, capture_chains.as_deref_mut()) {
        for c in 0..V {
            cap[c][0] = vals[pos][c];
        }
    }

    // Specialized AVX-512 register-resident 8-leaf chain loop on x86_64!
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if count == 8 && std::arch::is_x86_feature_detected!("avx512f") {
        unsafe {
            wots_chains_8leaves_avx512(
                p,
                layer,
                tree,
                leaf_indices.try_into().unwrap(),
                &mut vals,
                cap_pos,
                capture_chains,
            );
        }
        wots_pk_compress_batch(p, layer, tree, leaf_indices, &vals[..count], pks_out);
        return;
    }

    // Specialized Apple Silicon register-resident 3-leaf FEAT_SHA3 + scalar chain loop!
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if count == 3 && std::arch::is_aarch64_feature_detected!("sha3") {
        let mut raw_vals = [[(0u64, 0u64, 0u32); V]; 3];
        for k in 0..3 {
            for c in 0..V {
                raw_vals[k][c] = (vals[k][c].w0, vals[k][c].w1, vals[k][c].w2);
            }
        }
        let mut raw_cap = [[(0u64, 0u64, 0u32); W]; V];
        let has_cap = cap_pos.is_some() && capture_chains.is_some();
        if let Some(pos) = cap_pos {
            for c in 0..V {
                raw_cap[c][0] = raw_vals[pos][c];
            }
        }
        unsafe {
            keccak::aarch64_keccak::wots_chains_3leaves_sha3((p.w0, p.w1, p.w2), layer, tree, [leaf_indices[0], leaf_indices[1], leaf_indices[2]], &mut raw_vals, cap_pos.zip(if has_cap { Some(&mut raw_cap) } else { None }));
        }
        for k in 0..3 {
            for c in 0..V {
                let (w0, w1, w2) = raw_vals[k][c];
                vals[k][c] = Node { w0, w1, w2 };
            }
        }
        if let Some(cap) = capture_chains {
            for c in 0..V {
                for j in 0..W {
                    let (w0, w1, w2) = raw_cap[c][j];
                    cap[c][j] = Node { w0, w1, w2 };
                }
            }
        }
        wots_pk_compress_batch(p, layer, tree, leaf_indices, &vals[..3], pks_out);
        return;
    }

    // General SIMD path (uses 3-way hybrid FEAT_SHA3+scalar on Apple Silicon, 8-way on x86_64).
    let mut states = [[0u64; 25]; 8];
    for c in 0..V {
        for step in 0..(W - 1) {
            for k in 0..count {
                states[k] = state_th_1(p, (layer, tree, CHAIN, leaf_indices[k]), (c as u32, step as u32), vals[k][c]);
            }
            permute_batch_row0(&mut states[..count]);
            for k in 0..count {
                vals[k][c] = Node::from_row0(&states[k]);
            }
            if let (Some(pos), Some(ref mut cap)) = (cap_pos, capture_chains.as_deref_mut()) {
                cap[c][step + 1] = vals[pos][c];
            }
        }
    }

    wots_pk_compress_batch(p, layer, tree, leaf_indices, &vals[..count], pks_out);
}

/// Register-resident AVX-512 8-leaf WOTS+C chain loop (eliminates all per-step transpose overhead).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn wots_chains_8leaves_avx512(
    p: Node,
    layer: u8,
    tree: u64,
    leaf_indices: &[u32; 8],
    vals: &mut [[Node; V]; 8],
    cap_pos: Option<usize>,
    mut capture_chains: Option<&mut [[Node; W]; V]>,
) {
    use core::arch::x86_64::*;
    unsafe {
        let tb = tree.to_be_bytes();
        let l0_v = _mm512_set1_epi64(p.w0 as i64);
        let l1_v = _mm512_set1_epi64(p.w1 as i64);
        let l2_s = (p.w2 as u64)
            | ((layer as u64) << 32)
            | ((tb[0] as u64) << 40)
            | ((tb[1] as u64) << 48)
            | ((tb[2] as u64) << 56);
        let l2_v = _mm512_set1_epi64(l2_s as i64);

        let mut l3_arr = [0u64; 8];
        let mut kp_lo_arr = [0u64; 8];
        let tb_tail = (tb[3] as u64)
            | ((tb[4] as u64) << 8)
            | ((tb[5] as u64) << 16)
            | ((tb[6] as u64) << 24)
            | ((tb[7] as u64) << 32)
            | ((CHAIN as u64) << 40);
        for k in 0..8 {
            let kp = leaf_indices[k].to_be_bytes();
            l3_arr[k] = tb_tail | ((kp[0] as u64) << 48) | ((kp[1] as u64) << 56);
            kp_lo_arr[k] = (kp[2] as u64) | ((kp[3] as u64) << 8);
        }
        let l3_v = _mm512_loadu_si512(l3_arr.as_ptr() as *const _);
        let kp_lo_v = _mm512_loadu_si512(kp_lo_arr.as_ptr() as *const _);
        let zero = _mm512_setzero_si512();
        let pad_hi = _mm512_set1_epi64((1u64 << 63) as i64);
        let ds_shift = _mm512_set1_epi64(((KECCAK256_DS as u64) << 48) as i64);
        let mask32 = _mm512_set1_epi64(0xFFFF_FFFFi64);

        for c in 0..V {
            let w2 = (c as u32).to_be_bytes();
            let w2_s = ((w2[0] as u64) << 16)
                | ((w2[1] as u64) << 24)
                | ((w2[2] as u64) << 32)
                | ((w2[3] as u64) << 40);
            // word3 < 15 so word3[0..2] == 0 always!
            let l4_v = _mm512_or_si512(kp_lo_v, _mm512_set1_epi64(w2_s as i64));

            let mut x0_a = [0u64; 8];
            let mut x1_a = [0u64; 8];
            let mut x2_a = [0u64; 8];
            for k in 0..8 {
                x0_a[k] = vals[k][c].w0;
                x1_a[k] = vals[k][c].w1;
                x2_a[k] = vals[k][c].w2 as u64;
            }
            let mut x0 = _mm512_loadu_si512(x0_a.as_ptr() as *const _);
            let mut x1 = _mm512_loadu_si512(x1_a.as_ptr() as *const _);
            let mut x2 = _mm512_loadu_si512(x2_a.as_ptr() as *const _);

            for step in 0..(W - 1) {
                let w3_lo = ((step as u64) & 0xFF) << 8; // word3[2]=0, word3[3]=step
                let l5_v = _mm512_or_si512(_mm512_set1_epi64(w3_lo as i64), _mm512_slli_epi64(x0, 16));
                let l6_v = _mm512_or_si512(_mm512_srli_epi64(x0, 48), _mm512_slli_epi64(x1, 16));
                let l7_v = _mm512_or_si512(
                    _mm512_or_si512(_mm512_srli_epi64(x1, 48), _mm512_slli_epi64(x2, 16)),
                    ds_shift,
                );

                let mut st = [zero; 25];
                st[0] = l0_v;
                st[1] = l1_v;
                st[2] = l2_v;
                st[3] = l3_v;
                st[4] = l4_v;
                st[5] = l5_v;
                st[6] = l6_v;
                st[7] = l7_v;
                st[16] = pad_hi;

                let r0 = keccak::x86_keccak::permute_8way_row0_transposed(&mut st);
                x0 = r0[0];
                x1 = r0[1];
                x2 = _mm512_and_si512(r0[2], mask32);

                if let (Some(pos), Some(ref mut cap)) = (cap_pos, capture_chains.as_deref_mut()) {
                    _mm512_storeu_si512(x0_a.as_mut_ptr() as *mut _, x0);
                    _mm512_storeu_si512(x1_a.as_mut_ptr() as *mut _, x1);
                    _mm512_storeu_si512(x2_a.as_mut_ptr() as *mut _, x2);
                    cap[c][step + 1] = Node {
                        w0: x0_a[pos],
                        w1: x1_a[pos],
                        w2: x2_a[pos] as u32,
                    };
                }
            }

            _mm512_storeu_si512(x0_a.as_mut_ptr() as *mut _, x0);
            _mm512_storeu_si512(x1_a.as_mut_ptr() as *mut _, x1);
            _mm512_storeu_si512(x2_a.as_mut_ptr() as *mut _, x2);
            for k in 0..8 {
                vals[k][c] = Node {
                    w0: x0_a[k],
                    w1: x1_a[k],
                    w2: x2_a[k] as u32,
                };
            }
        }
    }
}

/// Build all Merkle levels from leaves using SIMD multi-way Keccak.
pub(crate) fn merkle_levels(
    p: Node,
    layer: u8,
    tree: u64,
    typ: u8,
    keypair: u32,
    base_shift_for_c: Option<usize>, // Some(c) for FORS: word3 = (c << (A - z)) + i
    leaves: Vec<Node>,
) -> Vec<Vec<Node>> {
    let mut levels = vec![leaves];
    let mut states = [[0u64; 25]; 8];
    while levels.last().unwrap().len() > 1 {
        let z = levels.len();
        let low = levels.last().unwrap();
        let next_len = low.len() / 2;
        let mut high = vec![Node::default(); next_len];
        let c_base = match base_shift_for_c {
            Some(c) => (c << (A - z)) as u32,
            None => 0,
        };
        let mut i = 0;
        while i < next_len {
            let chunk = (next_len - i).min(8);
            let mut k = 0;
            while k < chunk {
                let idx = i + k;
                states[k] = state_th_2(p, (layer, tree, typ, keypair), (z as u32, c_base + idx as u32), low[2 * idx], low[2 * idx + 1]);
                k += 1;
            }
            permute_batch_row0(&mut states[..chunk]);
            for k in 0..chunk {
                high[i + k] = Node::from_row0(&states[k]);
            }
            i += chunk;
        }
        levels.push(high);
    }
    levels
}

/// Compute `digest(R, P, root, m) -> (index, [u16; K])`.
#[inline(always)]
pub fn digest(r: &[u8; N], p: Node, root: Node, m: &[u8; MSG_LEN]) -> (u32, [u16; K]) {
    let mut buf = [0u8; 120];
    buf[0..20].copy_from_slice(r);
    p.write_to(&mut buf[20..40]);
    root.write_to(&mut buf[40..60]);
    buf[60..80].copy_from_slice(FRAME);
    buf[80..120].copy_from_slice(m);
    let d = keccak256(&buf);
    parse_digest(&d)
}

#[inline(always)]
fn parse_digest(d: &[u8; 32]) -> (u32, [u16; K]) {
    // 22 bytes = 176 bits; extract K=17 10-bit indices MSB-first.
    let mut indices = [0u16; K];
    let mut c = 0;
    while c < K {
        let bit_pos = c * A;
        let byte_idx = bit_pos / 8;
        let bit_off = bit_pos % 8;
        let word = ((d[byte_idx] as u32) << 16)
            | ((d[byte_idx + 1] as u32) << 8)
            | (if byte_idx + 2 < 22 { d[byte_idx + 2] as u32 } else { 0 });
        indices[c] = ((word >> (24 - bit_off - A)) & 0x3FF) as u16;
        c += 1;
    }
    let w = u32::from_be_bytes(d[22..26].try_into().unwrap());
    let index = ((w & 0x01FF_FFFF) << 5) | ((d[26] as u32) & 0x1F);
    (index, indices)
}

/// Add `delta: u64` to big-endian 20-byte `r0` modulo `2^160`.
#[inline(always)]
pub(crate) fn add_be160(r0: &[u8; N], delta: u64) -> [u8; N] {
    let mut out = *r0;
    let lo = u64::from_be_bytes(out[12..20].try_into().unwrap());
    let (new_lo, c1) = lo.overflowing_add(delta);
    out[12..20].copy_from_slice(&new_lo.to_be_bytes());
    if c1 {
        let mid = u64::from_be_bytes(out[4..12].try_into().unwrap());
        let (new_mid, c2) = mid.overflowing_add(1);
        out[4..12].copy_from_slice(&new_mid.to_be_bytes());
        if c2 {
            let hi = u32::from_be_bytes(out[0..4].try_into().unwrap());
            out[0..4].copy_from_slice(&hi.wrapping_add(1).to_be_bytes());
        }
    }
    out
}

/// `(tree, leaf)` at `layer` (`0`, `1`, or `2`).
#[inline(always)]
pub const fn position(index: u32, layer: usize) -> (u64, u32) {
    match layer {
        0 => ((index >> 5) as u64, index & 0x1F),
        1 => ((index >> 10) as u64, (index >> 5) & 0x1F),
        _ => (0, index >> 10),
    }
}

/// Precompute lanes `3..15` of `digest(R || P || root || FRAME || m)` (120 bytes) once.
fn digest_base_state(p: Node, root: Node, m: &[u8; MSG_LEN]) -> [u64; 25] {
    let mut buf = [0u8; RATE_BYTES];
    p.write_to(&mut buf[20..40]);
    root.write_to(&mut buf[40..60]);
    buf[60..80].copy_from_slice(FRAME);
    buf[80..120].copy_from_slice(m);
    buf[120] = KECCAK256_DS;
    buf[RATE_BYTES - 1] = 0x80;
    let mut st = [0u64; 25];
    for i in 0..RATE_LANES {
        st[i] = u64::from_le_bytes(buf[8 * i..8 * i + 8].try_into().unwrap());
    }
    st
}

#[inline(always)]
fn stamp_r_into_digest_state(base: &[u64; 25], r: &[u8; N]) -> [u64; 25] {
    let mut st = *base;
    st[0] = u64::from_le_bytes(r[0..8].try_into().unwrap());
    st[1] = u64::from_le_bytes(r[8..16].try_into().unwrap());
    let r2 = u32::from_le_bytes(r[16..20].try_into().unwrap()) as u64;
    st[2] = (base[2] & 0xFFFF_FFFF_0000_0000) | r2;
    st
}

#[inline(always)]
fn top_leaf_from_digest_row0(st: &[u64; 25]) -> u32 {
    let b22 = (st[2] >> 48) as u8;
    let b23 = (st[2] >> 56) as u8;
    let b24 = st[3] as u8;
    let b25 = (st[3] >> 8) as u8;
    let w = u32::from_be_bytes([b22, b23, b24, b25]);
    (w & 0x01FF_FFFF) >> 5
}

/// Grind for the LEAST `i >= 0` such that `top_leaf(digest(R0 + i)) < 2^b`.
pub(crate) fn grind_randomizer(
    p: Node,
    root: Node,
    b: usize,
    m: &[u8; MSG_LEN],
    r0: &[u8; N],
    pool: Option<&FastPool>,
) -> Option<([u8; N], u32, [u16; K])> {
    if b >= 20 {
        let (index, indices) = digest(r0, p, root, m);
        return Some((*r0, index, indices));
    }
    let limit = 1u32 << b;
    let base = digest_base_state(p, root, m);

    if let Some(pool) = pool {
        let workers = pool.num_threads();
        if workers > 1 {
            // Search in waves of `workers * 256` so expected 1,024 tries finish in 1 wave!
            let chunk: u64 = 256;
            let wave: u64 = (workers as u64) * chunk;
            let mut wave_start: u64 = 0;
            while wave_start < ATTEMPTS {
                let best = AtomicU64::new(u64::MAX);
                pool.run_tasks(workers, &|tid| {
                    let start = wave_start + (tid as u64) * chunk;
                    if start >= ATTEMPTS {
                        return;
                    }
                    let mut states = [[0u64; 25]; 8];
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    if std::arch::is_aarch64_feature_detected!("sha3") {
                        let end = (start + chunk).min(ATTEMPTS);
                        unsafe {
                            keccak::aarch64_keccak::grind_digest_3way_sha3(
                                &base, r0, start, end, limit, &best,
                            );
                        }
                        return;
                    }
                    let mut i = start;
                    let end = (start + chunk).min(ATTEMPTS);
                    while i < end {
                        if best.load(Ordering::Relaxed) <= i {
                            return;
                        }
                        let batch = ((end - i) as usize).min(8);
                        let mut k = 0;
                        while k < batch {
                            let r = add_be160(r0, i + k as u64);
                            states[k] = stamp_r_into_digest_state(&base, &r);
                            k += 1;
                        }
                        permute_batch_row0(&mut states[..batch]);
                        let mut k = 0;
                        while k < batch {
                            if top_leaf_from_digest_row0(&states[k]) < limit {
                                best.fetch_min(i + k as u64, Ordering::Relaxed);
                                return;
                            }
                            k += 1;
                        }
                        i += batch as u64;
                    }
                });
                let win = best.load(Ordering::Relaxed);
                if win != u64::MAX {
                    let r = add_be160(r0, win);
                    let (index, indices) = digest(&r, p, root, m);
                    return Some((r, index, indices));
                }
                wave_start += wave;
            }
            return None;
        }
    }

    let mut states = [[0u64; 25]; 8];
    let mut i: u64 = 0;
    while i < ATTEMPTS {
        let batch = ((ATTEMPTS - i) as usize).min(8);
        let mut k = 0;
        while k < batch {
            let r = add_be160(r0, i + k as u64);
            states[k] = stamp_r_into_digest_state(&base, &r);
            k += 1;
        }
        permute_batch_row0(&mut states[..batch]);
        let mut k = 0;
        while k < batch {
            if top_leaf_from_digest_row0(&states[k]) < limit {
                let r = add_be160(r0, i + k as u64);
                let (index, indices) = digest(&r, p, root, m);
                return Some((r, index, indices));
            }
            k += 1;
        }
        i += batch as u64;
    }
    None
}

/// Grind for the LEAST `c in 0..2^32` such that `sum(digits(c)) == T (375)`.
pub(crate) fn grind_wots_counter_1t(
    p: Node,
    layer: u8,
    tree: u64,
    leaf: u32,
    m: Node,
) -> Option<(u32, [u8; V])> {
    let mut states = [[0u64; 25]; 8];
    let base = state_encoding(p, layer, tree, leaf, m, 0);
    let mut c: u64 = 0;
    while c < ATTEMPTS {
        let batch = ((ATTEMPTS - c) as usize).min(8);
        let mut k = 0;
        while k < batch {
            let ck = (c + k as u64) as u32;
            let c_be = ck.swap_bytes() as u64;
            let mut st = base;
            st[7] = (base[7] & 0x0000_FFFF_FFFF_FFFF) | ((c_be & 0xFFFF) << 48);
            st[8] = (c_be >> 16) | ((KECCAK256_DS as u64) << 16);
            states[k] = st;
            k += 1;
        }
        permute_batch_row0(&mut states[..batch]);
        let mut k = 0;
        while k < batch {
            if sum_40_nibbles(states[k][0], states[k][1], states[k][2]) == T {
                let ck = (c + k as u64) as u32;
                let digs = extract_40_digits(states[k][0], states[k][1], states[k][2]);
                return Some((ck, digs));
            }
            k += 1;
        }
        c += batch as u64;
    }
    None
}

/// Grind ALL THREE layers' WOTS+C counters concurrently across the thread pool!
pub(crate) fn grind_3_wots_counters_parallel(
    p: Node,
    targets: [(u8, u64, u32, Node); 3],
    pool: &FastPool,
) -> Option<[(u32, [u8; V]); 3]> {
    let workers = pool.num_threads();
    if workers < 3 {
        return Some([
            grind_wots_counter_1t(p, targets[0].0, targets[0].1, targets[0].2, targets[0].3)?,
            grind_wots_counter_1t(p, targets[1].0, targets[1].1, targets[1].2, targets[1].3)?,
            grind_wots_counter_1t(p, targets[2].0, targets[2].1, targets[2].2, targets[2].3)?,
        ]);
    }
    let bases = [
        state_encoding(p, targets[0].0, targets[0].1, targets[0].2, targets[0].3, 0),
        state_encoding(p, targets[1].0, targets[1].1, targets[1].2, targets[1].3, 0),
        state_encoding(p, targets[2].0, targets[2].1, targets[2].2, targets[2].3, 0),
    ];
    let best = [
        AtomicU64::new(u64::MAX),
        AtomicU64::new(u64::MAX),
        AtomicU64::new(u64::MAX),
    ];
    let chunk: u64 = 512;
    // Assign workers round-robin to the 3 layers; once a layer finishes, remaining threads help unsolved ones!
    let mut wave_starts = [0u64; 3];
    loop {
        let mut active_layers = [0usize; 3];
        let mut active_count = 0usize;
        for l in 0..3 {
            if best[l].load(Ordering::Relaxed) == u64::MAX {
                if wave_starts[l] >= ATTEMPTS {
                    return None;
                }
                active_layers[active_count] = l;
                active_count += 1;
            }
        }
        if active_count == 0 {
            break;
        }
        let workers_per = (workers / active_count).max(1);
        let total_tasks = active_count * workers_per;
        pool.run_tasks(total_tasks, &|tid| {
            let slot = tid / workers_per;
            let local_tid = tid % workers_per;
            let l = active_layers[slot];
            let start = wave_starts[l] + (local_tid as u64) * chunk;
            if start >= ATTEMPTS {
                return;
            }
            let end = (start + chunk).min(ATTEMPTS);
            let base = &bases[l];
            let mut states = [[0u64; 25]; 8];
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            if std::arch::is_aarch64_feature_detected!("sha3") {
                unsafe {
                    keccak::aarch64_keccak::grind_encoding_3way_sha3(
                        base, start, end, &best[l], T,
                    );
                }
                return;
            }
            let mut c = start;
            while c < end {
                if best[l].load(Ordering::Relaxed) <= c {
                    return;
                }
                let batch = ((end - c) as usize).min(8);
                let mut k = 0;
                while k < batch {
                    let ck = (c + k as u64) as u32;
                    let c_be = ck.swap_bytes() as u64;
                    let mut st = *base;
                    st[7] = (base[7] & 0x0000_FFFF_FFFF_FFFF) | ((c_be & 0xFFFF) << 48);
                    st[8] = (c_be >> 16) | ((KECCAK256_DS as u64) << 16);
                    states[k] = st;
                    k += 1;
                }
                permute_batch_row0(&mut states[..batch]);
                let mut k = 0;
                while k < batch {
                    if sum_40_nibbles(states[k][0], states[k][1], states[k][2]) == T {
                        best[l].fetch_min(c + k as u64, Ordering::Relaxed);
                        return;
                    }
                    k += 1;
                }
                c += batch as u64;
            }
        });
        let mut idx = 0;
        while idx < active_count {
            let l = active_layers[idx];
            wave_starts[l] += (workers_per as u64) * chunk;
            idx += 1;
        }
    }

    let mut out = [(0u32, [0u8; V]); 3];
    for l in 0..3 {
        let win = best[l].load(Ordering::Relaxed) as u32;
        let mut st = state_encoding(p, targets[l].0, targets[l].1, targets[l].2, targets[l].3, win);
        let r0 = keccak_f1600_row0(&mut st);
        out[l] = (win, extract_40_digits(r0[0], r0[1], r0[2]));
    }
    Some(out)
}

/// Compute ONE WOTS+C signature for `(layer, tree, leaf)` using SIMD longest-first dynamic refill.
pub(crate) fn wots_sign_chains_simd(
    p: Node,
    s: &[u8; SEED_LEN],
    layer: u8,
    tree: u64,
    leaf: u32,
    digits: &[u8; V],
) -> [Node; V] {
    let mut starts = [[Node::default(); V]; 1];
    wots_secrets_batch(p, s, layer, tree, &[leaf], &mut starts);
    let mut vals = starts[0];

    // Sort chain indices descending by remaining steps so SIMD lanes stay full.
    let mut order: [usize; V] = core::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| digits[b].cmp(&digits[a]));

    let width = keccak::native_lanes().clamp(1, 8);
    let mut active_chain = [usize::MAX; 8];
    let mut active_step = [0u8; 8];
    let mut active_end = [0u8; 8];
    let mut next_idx = 0usize;
    let mut states = [[0u64; 25]; 8];

    loop {
        let mut live = 0usize;
        for slot in 0..width {
            if active_chain[slot] == usize::MAX || active_step[slot] >= active_end[slot] {
                active_chain[slot] = usize::MAX;
                while next_idx < V {
                    let c = order[next_idx];
                    next_idx += 1;
                    if digits[c] > 0 {
                        active_chain[slot] = c;
                        active_step[slot] = 0;
                        active_end[slot] = digits[c];
                        break;
                    }
                }
            }
            if active_chain[slot] != usize::MAX {
                live += 1;
            }
        }
        if live == 0 {
            break;
        }
        let mut compact_slots = [0usize; 8];
        let mut n_live = 0usize;
        for slot in 0..width {
            let c = active_chain[slot];
            if c != usize::MAX {
                states[n_live] = state_th_1(p, (layer, tree, CHAIN, leaf), (c as u32, active_step[slot] as u32), vals[c]);
                compact_slots[n_live] = slot;
                n_live += 1;
            }
        }
        permute_batch_row0(&mut states[..n_live]);
        for k in 0..n_live {
            let slot = compact_slots[k];
            let c = active_chain[slot];
            vals[c] = Node::from_row0(&states[k]);
            active_step[slot] += 1;
        }
    }
    vals
}

/// Compute ONE FORS tree `c in 0..K`: returns `(root, secret_leaf, auth_path[A])`.
fn fors_tree_single(
    p: Node,
    s: &[u8; SEED_LEN],
    tree: u64,
    leaf: u32,
    c: usize,
    open_idx: u16,
) -> (Node, Node, [Node; A]) {
    // 1. Squeeze 1024 * 20 = 20,480 bytes (151 SHAKE256 blocks) on the stack (zero heap alloc!).
    let mut st = state_shake_secrets(p, s, (0, tree, FORS_PRF, leaf), (0, (c << A) as u32));
    let mut raw = [0u8; 151 * RATE_BYTES];
    for blk in 0..151 {
        keccak_f1600(&mut st);
        let off = blk * RATE_BYTES;
        for i in 0..RATE_LANES {
            raw[off + 8 * i..off + 8 * i + 8].copy_from_slice(&st[i].to_le_bytes());
        }
    }

    let open = open_idx as usize;
    let secret = Node::from_bytes(&raw[open * N..(open + 1) * N]);

    // 2. Hash all 1024 leaves into a stack buffer via SIMD multi-way Keccak (chunk = native_lanes).
    let mut nodes = [Node::default(); FORS_LEAVES];
    let mut states = [[0u64; 25]; 8];
    let step = if keccak::native_lanes() == 8 { 8 } else { 6 };
    let base_idx = (c << A) as u32;
    let mut j = 0;
    while j < FORS_LEAVES {
        let chunk = (FORS_LEAVES - j).min(step);
        for k in 0..chunk {
            let sk_j = Node::from_bytes(&raw[(j + k) * N..(j + k + 1) * N]);
            states[k] = state_th_1(p, (0, tree, FORS_TREE, leaf), (0, base_idx + (j + k) as u32), sk_j);
        }
        permute_batch_row0(&mut states[..chunk]);
        for k in 0..chunk {
            nodes[j + k] = Node::from_row0(&states[k]);
        }
        j += chunk;
    }

    // 3. Build Merkle tree in-place on the stack (zero allocations!), capturing the auth path.
    let mut path = [Node::default(); A];
    let mut level_len = FORS_LEAVES;
    for z in 0..A {
        path[z] = nodes[(open >> z) ^ 1];
        let next_len = level_len / 2;
        let c_base = (c << (A - (z + 1))) as u32;
        let mut i = 0;
        while i < next_len {
            let chunk = (next_len - i).min(step);
            let mut k = 0;
            while k < chunk {
                let idx = i + k;
                states[k] = state_th_2(p, (0, tree, FORS_TREE, leaf), ((z + 1) as u32, c_base + idx as u32), nodes[2 * idx], nodes[2 * idx + 1]);
                k += 1;
            }
            permute_batch_row0(&mut states[..chunk]);
            for k in 0..chunk {
                nodes[i + k] = Node::from_row0(&states[k]);
            }
            i += chunk;
        }
        level_len = next_len;
    }
    (nodes[0], secret, path)
}

/// Squeeze `17` FORS trees' secret arrays in batches of 8 (or 3 on Apple Silicon) for single-thread speed!
fn fors_sign_1t(
    p: Node,
    s: &[u8; SEED_LEN],
    tree: u64,
    leaf: u32,
    indices: &[u16; K],
) -> (Node, Vec<u8>) {
    let mut roots = [Node::default(); K];
    let mut sig = vec![0u8; K * (A + 1) * N];

    // Squeeze in batches of 8 (AVX-512) / 3 (M4) so even 1T SHAKE256 squeeze runs at full SIMD width!
    let width = keccak::native_lanes().clamp(1, 8);
    let mut raw_batch = vec![vec![0u8; 151 * RATE_BYTES]; width];
    let mut c_base = 0usize;
    while c_base < K {
        let count = (K - c_base).min(width);
        let mut states = [[0u64; 25]; 8];
        let mut k = 0;
        while k < count {
            let c = c_base + k;
            states[k] = state_shake_secrets(p, s, (0, tree, FORS_PRF, leaf), (0, (c << A) as u32));
            k += 1;
        }
        for blk in 0..151 {
            permute_batch(&mut states[..count]);
            let off = blk * RATE_BYTES;
            for k in 0..count {
                for i in 0..RATE_LANES {
                    raw_batch[k][off + 8 * i..off + 8 * i + 8]
                        .copy_from_slice(&states[k][i].to_le_bytes());
                }
            }
        }
        let mut k = 0;
        while k < count {
            let c = c_base + k;
            let raw = &raw_batch[k];
            let open = indices[c] as usize;
            let secret = Node::from_bytes(&raw[open * N..(open + 1) * N]);
            let mut leaves = vec![Node::default(); FORS_LEAVES];
            let mut leaf_states = [[0u64; 25]; 8];
            let idx0 = (c << A) as u32;
            let mut j = 0;
            while j < FORS_LEAVES {
                let chunk = (FORS_LEAVES - j).min(8);
                for u in 0..chunk {
                    let sk_j = Node::from_bytes(&raw[(j + u) * N..(j + u + 1) * N]);
                    leaf_states[u] =
                        state_th_1(p, (0, tree, FORS_TREE, leaf), (0, idx0 + (j + u) as u32), sk_j);
                }
                permute_batch_row0(&mut leaf_states[..chunk]);
                for u in 0..chunk {
                    leaves[j + u] = Node::from_row0(&leaf_states[u]);
                }
                j += chunk;
            }
            let levels = merkle_levels(p, 0, tree, FORS_TREE, leaf, Some(c), leaves);
            roots[c] = levels[A][0];
            let out_off = c * (A + 1) * N;
            secret.write_to(&mut sig[out_off..out_off + N]);
            for z in 0..A {
                levels[z][(open >> z) ^ 1]
                    .write_to(&mut sig[out_off + (1 + z) * N..out_off + (2 + z) * N]);
            }
            k += 1;
        }
        c_base += count;
    }

    let fors_pk = th_nodes_scalar(p, 0, tree, FORS_ROOTS, leaf, &roots);
    (fors_pk, sig)
}

/// Key generation (`Standard` `b=10` or `Automated` `b=20`), single-threaded or parallel via `FastPool`.
pub fn keygen(seed: &[u8; SEED_LEN], profile: Profile, pool: Option<&FastPool>) -> (PublicKey, SecretKey) {
    let b = profile.b();
    // o = shake256(TAG || 0^8 || [b] || adrs(0, 0, KEYS) || S, 52)
    let mut inp = [0u8; N + 22 + SEED_LEN];
    inp[0..11].copy_from_slice(TAG);
    // inp[11..19] == 0
    inp[19] = b as u8;
    inp[20..42].copy_from_slice(&adrs_bytes(0, 0, KEYS, 0, 0, 0));
    inp[42..74].copy_from_slice(seed);
    let mut o = [0u8; N + 32];
    shake256(&inp, &mut o);

    let p = Node::from_bytes(&o[0..N]);
    let mut prf = [0u8; 32];
    prf.copy_from_slice(&o[N..N + 32]);

    let num_leaves = 1usize << b;
    let mut leaves = vec![Node::default(); num_leaves];
    let batch_size = if keccak::native_lanes() == 8 { 8 } else { 3 };
    let num_batches = num_leaves.div_ceil(batch_size);

    if let Some(pool) = pool {
        let leaves_ptr = leaves.as_mut_ptr() as usize;
        pool.run_tasks(num_batches, &|bi| {
            let start = bi * batch_size;
            let count = (num_leaves - start).min(batch_size);
            let mut idxs = [0u32; 8];
            let mut k = 0;
            while k < count {
                idxs[k] = (start + k) as u32;
                k += 1;
            }
            let mut out = [Node::default(); 8];
            wots_pk_batch(p, seed, 2, 0, &idxs[..count], &mut out[..count], None);
            unsafe {
                let dst = (leaves_ptr as *mut Node).add(start);
                let mut k = 0;
                while k < count {
                    *dst.add(k) = out[k];
                    k += 1;
                }
            }
        });
    } else {
        for bi in 0..num_batches {
            let start = bi * batch_size;
            let count = (num_leaves - start).min(batch_size);
            let mut idxs = [0u32; 8];
            let mut k = 0;
            while k < count {
                idxs[k] = (start + k) as u32;
                k += 1;
            }
            wots_pk_batch(p, seed, 2, 0, &idxs[..count], &mut leaves[start..start + count], None);
        }
    }

    let kept = merkle_levels(p, 2, 0, TREE, 0, None, leaves);
    let mut surrogates = Vec::with_capacity(LAYERS[2] - b);
    if b < LAYERS[2] {
        let cnt = LAYERS[2] - b;
        let mut st = state_shake_secrets(p, seed, (2, 0, SURROGATE, 0), (0, 0));
        let need = cnt * N;
        let blocks = need.div_ceil(RATE_BYTES);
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

    let sk = SecretKey {
        seed: *seed,
        p,
        prf,
        root,
        profile,
        kept,
        surrogates,
    };
    let pk = sk.public_key();
    (pk, sk)
}

/// Sign a 40-byte message conforming bit-for-bit to `formal/Scheme/Spec.lean`.
pub fn sign(sk: &SecretKey, msg: &[u8; MSG_LEN], pool: Option<&FastPool>) -> Option<[u8; SIG_LEN]> {
    // 1. Deterministic initial randomizer R0 = keccak256(prf || P || FRAME || m)[..20]
    let mut rnd_in = [0u8; 32 + N + 20 + MSG_LEN];
    rnd_in[0..32].copy_from_slice(&sk.prf);
    sk.p.write_to(&mut rnd_in[32..52]);
    rnd_in[52..72].copy_from_slice(FRAME);
    rnd_in[72..112].copy_from_slice(msg);
    let o = keccak256(&rnd_in);
    let mut r0 = [0u8; N];
    r0.copy_from_slice(&o[..N]);

    // 2. Grind randomizer until top_leaf < 2^b.
    let (r_bytes, index, indices) = grind_randomizer(sk.p, sk.root, sk.profile.b(), msg, &r0, pool)?;

    let (tree0, leaf0) = position(index, 0);
    let (tree1, leaf1) = position(index, 1);
    let (_tree2, leaf2) = position(index, 2);

    // 3. Wave 1 (90.3% of total work): FORS (17 trees) + Layer 0 (32 leaves) + Layer 1 (32 leaves)
    //    ALL IN PARALLEL, capturing chains of leaf0 and leaf1 to eliminate WOTS signing hashes!
    let mut fors_roots = [Node::default(); K];
    let mut fors_sig = vec![0u8; K * (A + 1) * N];
    let mut leaves0 = vec![Node::default(); 32];
    let mut leaves1 = vec![Node::default(); 32];
    let mut cap0 = [[Node::default(); W]; V];
    let mut cap1 = [[Node::default(); W]; V];

    if let Some(pool) = pool {
        // 17 FORS trees + 8 batches of 4 leaves (or 4 batches of 8 on AVX-512) per lower tree.
        // Wait: 8-leaf batches = 4 batches per tree; 4-leaf batches = 8 batches per tree.
        // On 28T Zen 5: 17 + 4 + 4 = 25 tasks (1 task/thread!!); on 14T M4: 17 + 6 + 6 = 29 tasks!
        let wots_batch = if keccak::native_lanes() == 8 { 8 } else { 3 };
        let l0_batches = 32usize.div_ceil(wots_batch);
        let l1_batches = 32usize.div_ceil(wots_batch);
        let total_tasks = K + l0_batches + l1_batches;

        let fors_roots_ptr = fors_roots.as_mut_ptr() as usize;
        let fors_sig_ptr = fors_sig.as_mut_ptr() as usize;
        let l0_ptr = leaves0.as_mut_ptr() as usize;
        let l1_ptr = leaves1.as_mut_ptr() as usize;
        let cap0_ptr = (&mut cap0 as *mut [[Node; W]; V]) as usize;
        let cap1_ptr = (&mut cap1 as *mut [[Node; W]; V]) as usize;

        // Schedule heaviest tasks first: 17 FORS trees + WOTS batches interleaved.
        pool.run_tasks(total_tasks, &|tid| {
            if tid < K {
                let c = tid;
                let (rt, secret, path) = fors_tree_single(sk.p, &sk.seed, tree0, leaf0, c, indices[c]);
                unsafe {
                    *(fors_roots_ptr as *mut Node).add(c) = rt;
                    let dst = (fors_sig_ptr as *mut u8).add(c * (A + 1) * N);
                    secret.write_to(core::slice::from_raw_parts_mut(dst, N));
                    let mut z = 0;
                    while z < A {
                        path[z].write_to(core::slice::from_raw_parts_mut(dst.add((1 + z) * N), N));
                        z += 1;
                    }
                }
            } else if tid < K + l0_batches {
                let bi = tid - K;
                let start = bi * wots_batch;
                let count = (32 - start).min(wots_batch);
                let mut idxs = [0u32; 8];
                let mut has_cap = false;
                let mut k = 0;
                while k < count {
                    let li = (start + k) as u32;
                    idxs[k] = li;
                    if li == leaf0 {
                        has_cap = true;
                    }
                    k += 1;
                }
                let mut out = [Node::default(); 8];
                let cap_opt = if has_cap {
                    Some(unsafe { &mut *(cap0_ptr as *mut [[Node; W]; V]) })
                } else {
                    None
                };
                wots_pk_batch(sk.p, &sk.seed, 0, tree0, &idxs[..count], &mut out[..count], if has_cap { Some(leaf0) } else { None }.zip(cap_opt));
                unsafe {
                    let dst = (l0_ptr as *mut Node).add(start);
                    let mut k = 0;
                    while k < count {
                        *dst.add(k) = out[k];
                        k += 1;
                    }
                }
            } else {
                let bi = tid - K - l0_batches;
                let start = bi * wots_batch;
                let count = (32 - start).min(wots_batch);
                let mut idxs = [0u32; 8];
                let mut has_cap = false;
                let mut k = 0;
                while k < count {
                    let li = (start + k) as u32;
                    idxs[k] = li;
                    if li == leaf1 {
                        has_cap = true;
                    }
                    k += 1;
                }
                let mut out = [Node::default(); 8];
                let cap_opt = if has_cap {
                    Some(unsafe { &mut *(cap1_ptr as *mut [[Node; W]; V]) })
                } else {
                    None
                };
                wots_pk_batch(sk.p, &sk.seed, 1, tree1, &idxs[..count], &mut out[..count], if has_cap { Some(leaf1) } else { None }.zip(cap_opt));
                unsafe {
                    let dst = (l1_ptr as *mut Node).add(start);
                    let mut k = 0;
                    while k < count {
                        *dst.add(k) = out[k];
                        k += 1;
                    }
                }
            }
        });
    } else {
        let (fpk, fsig) = fors_sign_1t(sk.p, &sk.seed, tree0, leaf0, &indices);
        fors_sig = fsig;
        // Store fpk via dummy slot; handle 1T below cleanly.
        let _ = fpk;
        // Build layer 0 & layer 1 trees 1T.
        let wots_batch = if keccak::native_lanes() == 8 { 8 } else { 6 };
        let mut s0 = 0;
        while s0 < 32 {
            let cnt = (32 - s0).min(wots_batch);
            let mut idxs = [0u32; 8];
            let mut has_cap = false;
            let mut k = 0;
            while k < cnt {
                idxs[k] = (s0 + k) as u32;
                if idxs[k] == leaf0 {
                    has_cap = true;
                }
                k += 1;
            }
            wots_pk_batch(sk.p, &sk.seed, 0, tree0, &idxs[..cnt], &mut leaves0[s0..s0 + cnt], if has_cap { Some(leaf0) } else { None }.zip(if has_cap { Some(&mut cap0) } else { None }));
            s0 += cnt;
        }
        let mut s1 = 0;
        while s1 < 32 {
            let cnt = (32 - s1).min(wots_batch);
            let mut idxs = [0u32; 8];
            let mut has_cap = false;
            let mut k = 0;
            while k < cnt {
                idxs[k] = (s1 + k) as u32;
                if idxs[k] == leaf1 {
                    has_cap = true;
                }
                k += 1;
            }
            wots_pk_batch(sk.p, &sk.seed, 1, tree1, &idxs[..cnt], &mut leaves1[s1..s1 + cnt], if has_cap { Some(leaf1) } else { None }.zip(if has_cap { Some(&mut cap1) } else { None }));
            s1 += cnt;
        }
        // Compute fors_pk already computed above!
        let levels0 = merkle_levels(sk.p, 0, tree0, TREE, 0, None, leaves0);
        let levels1 = merkle_levels(sk.p, 1, tree1, TREE, 0, None, leaves1);
        let m0 = fpk;
        let m1 = levels0[5][0];
        let m2 = levels1[5][0];

        let (c0, d0) = grind_wots_counter_1t(sk.p, 0, tree0, leaf0, m0)?;
        let (c1, d1) = grind_wots_counter_1t(sk.p, 1, tree1, leaf1, m1)?;
        let (c2, d2) = grind_wots_counter_1t(sk.p, 2, 0, leaf2, m2)?;

        let wots2 = wots_sign_chains_simd(sk.p, &sk.seed, 2, 0, leaf2, &d2);
        return Some(assemble_signature(
            &r_bytes,
            &fors_sig,
            c0,
            &d0,
            &cap0,
            &levels0,
            leaf0,
            c1,
            &d1,
            &cap1,
            &levels1,
            leaf1,
            c2,
            &wots2,
            sk,
            leaf2,
        ));
    }

    // Parallel path post-Wave 1: compress FORS roots + build 2 small 32-leaf Merkle trees (62 nodes total!).
    let m0 = th_nodes_scalar(sk.p, 0, tree0, FORS_ROOTS, leaf0, &fors_roots);
    let levels0 = merkle_levels(sk.p, 0, tree0, TREE, 0, None, leaves0);
    let levels1 = merkle_levels(sk.p, 1, tree1, TREE, 0, None, leaves1);
    let m1 = levels0[5][0];
    let m2 = levels1[5][0];

    // 4. Grind ALL THREE WOTS+C counters concurrently!
    let pool = pool.unwrap();
    let [(c0, d0), (c1, d1), (c2, d2)] = grind_3_wots_counters_parallel(
        sk.p,
        [(0, tree0, leaf0, m0), (1, tree1, leaf1, m1), (2, 0, leaf2, m2)],
        pool,
    )?;

    // 5. Only Layer 2 needs WOTS+C chain hashes (Layers 0 & 1 were captured in Wave 1!).
    let wots2 = wots_sign_chains_simd(sk.p, &sk.seed, 2, 0, leaf2, &d2);

    Some(assemble_signature(
        &r_bytes,
        &fors_sig,
        c0,
        &d0,
        &cap0,
        &levels0,
        leaf0,
        c1,
        &d1,
        &cap1,
        &levels1,
        leaf1,
        c2,
        &wots2,
        sk,
        leaf2,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_signature(
    r_bytes: &[u8; N],
    fors_sig: &[u8],
    c0: u32,
    d0: &[u8; V],
    cap0: &[[Node; W]; V],
    levels0: &[Vec<Node>],
    leaf0: u32,
    c1: u32,
    d1: &[u8; V],
    cap1: &[[Node; W]; V],
    levels1: &[Vec<Node>],
    leaf1: u32,
    c2: u32,
    wots2: &[Node; V],
    sk: &SecretKey,
    leaf2: u32,
) -> [u8; SIG_LEN] {
    let mut sig = [0u8; SIG_LEN];
    let mut at = 0;
    sig[at..at + N].copy_from_slice(r_bytes);
    at += N;
    sig[at..at + fors_sig.len()].copy_from_slice(fors_sig);
    at += fors_sig.len();

    // Layer 0
    sig[at..at + 4].copy_from_slice(&c0.to_be_bytes());
    at += 4;
    for i in 0..V {
        cap0[i][d0[i] as usize].write_to(&mut sig[at..at + N]);
        at += N;
    }
    for z in 0..5 {
        levels0[z][((leaf0 as usize) >> z) ^ 1].write_to(&mut sig[at..at + N]);
        at += N;
    }

    // Layer 1
    sig[at..at + 4].copy_from_slice(&c1.to_be_bytes());
    at += 4;
    for i in 0..V {
        cap1[i][d1[i] as usize].write_to(&mut sig[at..at + N]);
        at += N;
    }
    for z in 0..5 {
        levels1[z][((leaf1 as usize) >> z) ^ 1].write_to(&mut sig[at..at + N]);
        at += N;
    }

    // Layer 2
    sig[at..at + 4].copy_from_slice(&c2.to_be_bytes());
    at += 4;
    let mut i = 0;
    while i < V {
        wots2[i].write_to(&mut sig[at..at + N]);
        at += N;
        i += 1;
    }
    let b = sk.profile.b();
    for z in 0..b {
        sk.kept[z][((leaf2 as usize) >> z) ^ 1].write_to(&mut sig[at..at + N]);
        at += N;
    }
    for &surr in &sk.surrogates {
        surr.write_to(&mut sig[at..at + N]);
        at += N;
    }
    debug_assert_eq!(at, SIG_LEN);
    sig
}

/// Verify a single leanSPHINCS signature using SIMD multi-way Keccak (batched FORS + dynamic-refill WOTS+C).
pub fn verify(pk: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    if pk.len() != PK_LEN || msg.len() != MSG_LEN || sig.len() != SIG_LEN {
        return false;
    }
    let p = Node::from_bytes(&pk[0..N]);
    let root = Node::from_bytes(&pk[N..2 * N]);
    let r_bytes: &[u8; N] = sig[0..N].try_into().unwrap();
    let msg_arr: &[u8; MSG_LEN] = msg.try_into().unwrap();
    let (index, indices) = digest(r_bytes, p, root, msg_arr);

    let (tree0, leaf0) = position(index, 0);

    // 1. Batch all K=17 FORS openings across SIMD lanes!
    let mut fors_roots = [Node::default(); K];
    let fors_sig = &sig[N..N + K * (A + 1) * N];
    let mut states = [[0u64; 25]; 8];
    let mut cur = [Node::default(); 8];
    let mut c_base = 0usize;
    while c_base < K {
        let count = (K - c_base).min(8);
        // Leaf hash (z = 0)
        let mut k = 0;
        while k < count {
            let c = c_base + k;
            let s = indices[c] as u32;
            let off = c * (A + 1) * N;
            let leaf_secret = Node::from_bytes(&fors_sig[off..off + N]);
            states[k] = state_th_1(p, (0, tree0, FORS_TREE, leaf0), (0, ((c as u32) << A) + s), leaf_secret);
            k += 1;
        }
        permute_batch_row0(&mut states[..count]);
        for k in 0..count {
            cur[k] = Node::from_row0(&states[k]);
        }
        // Climb A = 10 levels in lockstep
        for z in 1..=A {
            for k in 0..count {
                let c = c_base + k;
                let s = indices[c] as u32;
                let off = c * (A + 1) * N + z * N;
                let sibling = Node::from_bytes(&fors_sig[off..off + N]);
                let (left, right) = if ((s >> (z - 1)) & 1) == 0 {
                    (cur[k], sibling)
                } else {
                    (sibling, cur[k])
                };
                states[k] = state_th_2(p, (0, tree0, FORS_TREE, leaf0), (z as u32, ((c as u32) << (A - z)) + (s >> z)), left, right);
            }
            permute_batch_row0(&mut states[..count]);
            for k in 0..count {
                cur[k] = Node::from_row0(&states[k]);
            }
        }
        fors_roots[c_base..c_base + count].copy_from_slice(&cur[..count]);
        c_base += count;
    }

    let mut m = th_nodes_scalar(p, 0, tree0, FORS_ROOTS, leaf0, &fors_roots);
    let mut at = N + K * (A + 1) * N;

    // 2. Verify all 3 hypertree layers (WOTS+C dynamic-refill SIMD + Merkle climb).
    let width = keccak::native_lanes().clamp(1, 8);
    for (layer, &height) in LAYERS.iter().enumerate() {
        let (tree, leaf) = position(index, layer);
        let counter = u32::from_be_bytes(sig[at..at + 4].try_into().unwrap());
        let mut enc_st = state_encoding(p, layer as u8, tree, leaf, m, counter);
        let enc_r0 = keccak_f1600_row0(&mut enc_st);
        if sum_40_nibbles(enc_r0[0], enc_r0[1], enc_r0[2]) != T {
            return false;
        }
        let digits = extract_40_digits(enc_r0[0], enc_r0[1], enc_r0[2]);
        at += 4;

        let mut vals = [Node::default(); V];
        for i in 0..V {
            vals[i] = Node::from_bytes(&sig[at + i * N..at + (i + 1) * N]);
        }
        at += V * N;

        // Longest-first dynamic refill across `width` SIMD lanes (225 total steps per layer).
        let mut order: [usize; V] = core::array::from_fn(|i| i);
        order.sort_unstable_by(|&a, &b| digits[a].cmp(&digits[b])); // smallest digit = most remaining steps

        let mut active_chain = [usize::MAX; 8];
        let mut active_step = [0u8; 8];
        let mut next_idx = 0usize;

        loop {
            let mut live = 0usize;
            for slot in 0..width {
                if active_chain[slot] == usize::MAX || active_step[slot] >= (W - 1) as u8 {
                    active_chain[slot] = usize::MAX;
                    while next_idx < V {
                        let c = order[next_idx];
                        next_idx += 1;
                        if digits[c] < (W - 1) as u8 {
                            active_chain[slot] = c;
                            active_step[slot] = digits[c];
                            break;
                        }
                    }
                }
                if active_chain[slot] != usize::MAX {
                    live += 1;
                }
            }
            if live == 0 {
                break;
            }
            let mut compact_slots = [0usize; 8];
            let mut n_live = 0usize;
            for slot in 0..width {
                let c = active_chain[slot];
                if c != usize::MAX {
                    states[n_live] = state_th_1(p, (layer as u8, tree, CHAIN, leaf), (c as u32, active_step[slot] as u32), vals[c]);
                    compact_slots[n_live] = slot;
                    n_live += 1;
                }
            }
            permute_batch_row0(&mut states[..n_live]);
            for k in 0..n_live {
                let slot = compact_slots[k];
                let c = active_chain[slot];
                vals[c] = Node::from_row0(&states[k]);
                active_step[slot] += 1;
            }
        }

        // Compress WOTS+C public key & climb Merkle auth path.
        let mut node = th_nodes_scalar(p, layer as u8, tree, WOTS_PK, leaf, &vals);
        for z in 1..=height {
            let sibling = Node::from_bytes(&sig[at..at + N]);
            at += N;
            let (left, right) = if ((leaf >> (z - 1)) & 1) == 0 {
                (node, sibling)
            } else {
                (sibling, node)
            };
            let mut st = state_th_2(p, (layer as u8, tree, TREE, 0), (z as u32, leaf >> z), left, right);
            let r0 = keccak_f1600_row0(&mut st);
            node = Node::from_row0_arr(&r0);
        }
        m = node;
    }

    m == root
}

/// Distinct-key batch verify item.
#[derive(Clone, Copy)]
pub struct VerifyItem<'a> {
    pub pk: &'a [u8],
    pub msg: &'a [u8],
    pub sig: &'a [u8],
}

/// Verify `M <= 8` independent `(pk, msg, sig)` tuples in lockstep so every single Keccak call
/// (digest, FORS, FORS_ROOTS, ENCODING, WOTS+C, WOTS_PK, and 30 Merkle climbs) runs at full SIMD width!
fn verify_lockstep(items: &[VerifyItem<'_>], out: &mut [bool]) {
    let m_cnt = items.len();
    debug_assert!((1..=8).contains(&m_cnt));
    let mut valid = [true; 8];
    let mut ps = [Node::default(); 8];
    let mut roots = [Node::default(); 8];
    let mut states = [[0u64; 25]; 8];

    // 1. Validate lengths & batch `digest` across all M signatures.
    for k in 0..m_cnt {
        let it = items[k];
        if it.pk.len() != PK_LEN || it.msg.len() != MSG_LEN || it.sig.len() != SIG_LEN {
            valid[k] = false;
            out[k] = false;
            continue;
        }
        ps[k] = Node::from_bytes(&it.pk[0..N]);
        roots[k] = Node::from_bytes(&it.pk[N..2 * N]);
        let r_bytes: &[u8; N] = it.sig[0..N].try_into().unwrap();
        let msg_arr: &[u8; MSG_LEN] = it.msg.try_into().unwrap();
        let base = digest_base_state(ps[k], roots[k], msg_arr);
        states[k] = stamp_r_into_digest_state(&base, r_bytes);
    }
    permute_batch_row0(&mut states[..m_cnt]);

    let mut indices_all = [[0u16; K]; 8];
    let mut index_all = [0u32; 8];
    let mut tree0_all = [0u64; 8];
    let mut leaf0_all = [0u32; 8];
    for k in 0..m_cnt {
        if !valid[k] {
            continue;
        }
        let mut d = [0u8; 32];
        d[0..8].copy_from_slice(&states[k][0].to_le_bytes());
        d[8..16].copy_from_slice(&states[k][1].to_le_bytes());
        d[16..24].copy_from_slice(&states[k][2].to_le_bytes());
        d[24..32].copy_from_slice(&states[k][3].to_le_bytes());
        let (idx, idxs) = parse_digest(&d);
        index_all[k] = idx;
        indices_all[k] = idxs;
        let (t0, l0) = position(idx, 0);
        tree0_all[k] = t0;
        leaf0_all[k] = l0;
    }

    // 2. FORS: K=17 trees × (leaf + 10 climbs) in lockstep across all M signatures!
    let mut fors_roots = [[Node::default(); K]; 8];
    let mut cur = [Node::default(); 8];
    for c in 0..K {
        for k in 0..m_cnt {
            if !valid[k] {
                continue;
            }
            let s = indices_all[k][c] as u32;
            let off = N + c * (A + 1) * N;
            let leaf_secret = Node::from_bytes(&items[k].sig[off..off + N]);
            states[k] = state_th_1(ps[k], (0, tree0_all[k], FORS_TREE, leaf0_all[k]), (0, ((c as u32) << A) + s), leaf_secret);
        }
        permute_batch_row0(&mut states[..m_cnt]);
        for k in 0..m_cnt {
            cur[k] = Node::from_row0(&states[k]);
        }
        for z in 1..=A {
            for k in 0..m_cnt {
                if !valid[k] {
                    continue;
                }
                let s = indices_all[k][c] as u32;
                let off = N + c * (A + 1) * N + z * N;
                let sibling = Node::from_bytes(&items[k].sig[off..off + N]);
                let (left, right) = if ((s >> (z - 1)) & 1) == 0 {
                    (cur[k], sibling)
                } else {
                    (sibling, cur[k])
                };
                states[k] = state_th_2(ps[k], (0, tree0_all[k], FORS_TREE, leaf0_all[k]), (z as u32, ((c as u32) << (A - z)) + (s >> z)), left, right);
            }
            permute_batch_row0(&mut states[..m_cnt]);
            for k in 0..m_cnt {
                cur[k] = Node::from_row0(&states[k]);
            }
        }
        for k in 0..m_cnt {
            fors_roots[k][c] = cur[k];
        }
    }

    // 3. Batch `FORS_ROOTS` (382 bytes = 3 blocks) across all M signatures!
    let mut fr_bufs = [[0u8; 3 * RATE_BYTES]; 8];
    for k in 0..m_cnt {
        if !valid[k] {
            continue;
        }
        let buf = &mut fr_bufs[k];
        ps[k].write_to(&mut buf[0..N]);
        buf[N..42].copy_from_slice(&adrs_bytes(0, tree0_all[k], FORS_ROOTS, leaf0_all[k], 0, 0));
        for c in 0..K {
            fors_roots[k][c].write_to(&mut buf[42 + c * N..42 + (c + 1) * N]);
        }
        buf[382] = KECCAK256_DS;
        buf[3 * RATE_BYTES - 1] |= 0x80;
    }
    states = [[0u64; 25]; 8];
    for blk in 0..3 {
        let off = blk * RATE_BYTES;
        for k in 0..m_cnt {
            for i in 0..RATE_LANES {
                states[k][i] ^= u64::from_le_bytes(
                    fr_bufs[k][off + 8 * i..off + 8 * i + 8].try_into().unwrap(),
                );
            }
        }
        if blk < 2 {
            permute_batch(&mut states[..m_cnt]);
        } else {
            permute_batch_row0(&mut states[..m_cnt]);
        }
    }
    let mut m_nodes = [Node::default(); 8];
    for k in 0..m_cnt {
        m_nodes[k] = Node::from_row0(&states[k]);
    }

    // 4. Three hypertree layers in lockstep!
    let mut at = N + K * (A + 1) * N;
    for (layer, &height) in LAYERS.iter().enumerate() {
        let mut trees = [0u64; 8];
        let mut leaves = [0u32; 8];
        for k in 0..m_cnt {
            if !valid[k] {
                continue;
            }
            let (t, l) = position(index_all[k], layer);
            trees[k] = t;
            leaves[k] = l;
            let counter = u32::from_be_bytes(items[k].sig[at..at + 4].try_into().unwrap());
            states[k] = state_encoding(ps[k], layer as u8, t, l, m_nodes[k], counter);
        }
        permute_batch_row0(&mut states[..m_cnt]);

        let mut digits = [[0u8; V]; 8];
        let mut vals = [[Node::default(); V]; 8];
        for k in 0..m_cnt {
            if !valid[k] {
                continue;
            }
            if sum_40_nibbles(states[k][0], states[k][1], states[k][2]) != T {
                valid[k] = false;
                out[k] = false;
                continue;
            }
            digits[k] = extract_40_digits(states[k][0], states[k][1], states[k][2]);
            let mut i = 0;
            while i < V {
                vals[k][i] = Node::from_bytes(&items[k].sig[at + 4 + i * N..at + 4 + (i + 1) * N]);
                i += 1;
            }
        }
        at += 4 + V * N;

        // Every valid signature has sum(W - 1 - digits[c]) == 600 - 375 == 225 steps EXACTLY!
        // Stream each signature's 225 chain steps in lockstep across all M signatures (100% SIMD utilization, zero idle lanes)!
        let mut cur_c = [0usize; 8];
        let mut cur_step = [0u8; 8];
        for k in 0..m_cnt {
            if valid[k] {
                while cur_c[k] < V && digits[k][cur_c[k]] >= (W - 1) as u8 {
                    cur_c[k] += 1;
                }
                if cur_c[k] < V {
                    cur_step[k] = digits[k][cur_c[k]];
                }
            }
        }
        for _ in 0..225 {
            for k in 0..m_cnt {
                if !valid[k] {
                    continue;
                }
                let c = cur_c[k];
                states[k] = state_th_1(ps[k], (layer as u8, trees[k], CHAIN, leaves[k]), (c as u32, cur_step[k] as u32), vals[k][c]);
            }
            permute_batch_row0(&mut states[..m_cnt]);
            for k in 0..m_cnt {
                if !valid[k] {
                    continue;
                }
                let c = cur_c[k];
                vals[k][c] = Node::from_row0(&states[k]);
                cur_step[k] += 1;
                if cur_step[k] >= (W - 1) as u8 {
                    cur_c[k] += 1;
                    while cur_c[k] < V && digits[k][cur_c[k]] >= (W - 1) as u8 {
                        cur_c[k] += 1;
                    }
                    if cur_c[k] < V {
                        cur_step[k] = digits[k][cur_c[k]];
                    }
                }
            }
        }

        // Batch `WOTS_PK` (842 bytes = 7 blocks) across all M signatures!
        let mut pk_bufs = [[0u8; 7 * RATE_BYTES]; 8];
        for k in 0..m_cnt {
            if !valid[k] {
                continue;
            }
            let buf = &mut pk_bufs[k];
            ps[k].write_to(&mut buf[0..N]);
            buf[N..42].copy_from_slice(&adrs_bytes(layer as u8, trees[k], WOTS_PK, leaves[k], 0, 0));
            for c in 0..V {
                vals[k][c].write_to(&mut buf[42 + c * N..42 + (c + 1) * N]);
            }
            buf[842] = KECCAK256_DS;
            buf[7 * RATE_BYTES - 1] |= 0x80;
        }
        states = [[0u64; 25]; 8];
        for blk in 0..7 {
            let off = blk * RATE_BYTES;
            for k in 0..m_cnt {
                for i in 0..RATE_LANES {
                    states[k][i] ^= u64::from_le_bytes(
                        pk_bufs[k][off + 8 * i..off + 8 * i + 8].try_into().unwrap(),
                    );
                }
            }
            if blk < 6 {
                permute_batch(&mut states[..m_cnt]);
            } else {
                permute_batch_row0(&mut states[..m_cnt]);
            }
        }
        for k in 0..m_cnt {
            m_nodes[k] = Node::from_row0(&states[k]);
        }

        // Batch Merkle auth path climb across all M signatures!
        for z in 1..=height {
            for k in 0..m_cnt {
                if !valid[k] {
                    continue;
                }
                let sibling = Node::from_bytes(&items[k].sig[at..at + N]);
                let (left, right) = if ((leaves[k] >> (z - 1)) & 1) == 0 {
                    (m_nodes[k], sibling)
                } else {
                    (sibling, m_nodes[k])
                };
                states[k] = state_th_2(ps[k], (layer as u8, trees[k], TREE, 0), (z as u32, leaves[k] >> z), left, right);
            }
            permute_batch_row0(&mut states[..m_cnt]);
            for k in 0..m_cnt {
                m_nodes[k] = Node::from_row0(&states[k]);
            }
            at += N;
        }
    }

    for k in 0..m_cnt {
        out[k] = valid[k] && m_nodes[k] == roots[k];
    }
}

/// Verify a batch of independent `(pk, msg, sig)` tuples in parallel using lockstep SIMD batches!
pub fn verify_batch(items: &[VerifyItem<'_>], pool: &FastPool) -> Vec<bool> {
    let n = items.len();
    let mut results = vec![false; n];
    if n == 0 {
        return results;
    }
    let width = keccak::native_lanes().clamp(1, 8);
    let group = width * 4; // 12 on M4 Max, 32 on Zen 5
    let num_tasks = n.div_ceil(group);
    let res_ptr = results.as_mut_ptr() as usize;
    let items_ptr = items.as_ptr() as usize;
    pool.run_tasks(num_tasks, &|tid| {
        let start = tid * group;
        let end = (start + group).min(n);
        let mut i = start;
        while i < end {
            let cnt = (end - i).min(width);
            let slice = unsafe { core::slice::from_raw_parts((items_ptr as *const VerifyItem<'_>).add(i), cnt) };
            let out = unsafe { core::slice::from_raw_parts_mut((res_ptr as *mut bool).add(i), cnt) };
            verify_lockstep(slice, out);
            i += cnt;
        }
    });
    results
}

// ============================================================================
// Zero-allocation helpers + Hypertree Caching (+d2: 1.29 MB, +d3: 42.6 MB)
// ============================================================================

pub const TREE5_OFF: [usize; 6] = [0, 32, 48, 56, 60, 62];

/// Flat 63-node height-5 Merkle tree (zero-alloc O(1) root + auth path lookup).
#[derive(Clone, Copy)]
pub struct Tree5 {
    pub nodes: [Node; 63],
}

impl Tree5 {
    pub fn build(p: Node, layer: u8, tree: u64, leaves: &[Node; 32]) -> Self {
        let mut nodes = [Node::default(); 63];
        nodes[0..32].copy_from_slice(leaves);
        let mut states = [[0u64; 25]; 8];
        let step = if keccak::native_lanes() == 8 { 8 } else { 6 };
        let mut cur_len = 32usize;
        for z in 0..5usize {
            let src_off = TREE5_OFF[z];
            let dst_off = TREE5_OFF[z + 1];
            let next_len = cur_len / 2;
            let mut i = 0;
            while i < next_len {
                let chunk = (next_len - i).min(step);
                let mut k = 0;
                while k < chunk {
                    let idx = i + k;
                    states[k] = state_th_2(p, (layer, tree, TREE, 0), ((z + 1) as u32, idx as u32), nodes[src_off + 2 * idx], nodes[src_off + 2 * idx + 1]);
                    k += 1;
                }
                permute_batch_row0(&mut states[..chunk]);
                for k in 0..chunk {
                    nodes[dst_off + i + k] = Node::from_row0(&states[k]);
                }
                i += chunk;
            }
            cur_len = next_len;
        }
        Self { nodes }
    }

    #[inline(always)]
    pub fn root(&self) -> Node {
        self.nodes[62]
    }

    #[inline(always)]
    pub fn auth_path(&self, leaf: u32) -> [Node; 5] {
        let l = leaf as usize;
        [
            self.nodes[l ^ 1],
            self.nodes[TREE5_OFF[1] + ((l >> 1) ^ 1)],
            self.nodes[TREE5_OFF[2] + ((l >> 2) ^ 1)],
            self.nodes[TREE5_OFF[3] + ((l >> 3) ^ 1)],
            self.nodes[TREE5_OFF[4] + ((l >> 4) ^ 1)],
        ]
    }
}

/// Zero-alloc height-5 Merkle root + auth path directly on stack (used for uncached lower trees).
pub(crate) fn merkle_h5_stack(
    p: Node,
    layer: u8,
    tree: u64,
    leaves: &[Node; 32],
    leaf: u32,
) -> (Node, [Node; 5]) {
    let t = Tree5::build(p, layer, tree, leaves);
    (t.root(), t.auth_path(leaf))
}

/// Parallel multi-core WOTS+C counter grind for a SINGLE layer (uses ALL pool threads!).
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) fn grind_wots_counter_parallel_one(
    p: Node,
    layer: u8,
    tree: u64,
    leaf: u32,
    m: Node,
    pool: &FastPool,
) -> Option<(u32, [u8; V])> {
    let workers = pool.num_threads();
    if workers <= 1 {
        return grind_wots_counter_1t(p, layer, tree, leaf, m);
    }
    let base = state_encoding(p, layer, tree, leaf, m, 0);
    let chunk: u64 = 512;
    let wave: u64 = (workers as u64) * chunk;
    let mut wave_start: u64 = 0;
    while wave_start < ATTEMPTS {
        let best = AtomicU64::new(u64::MAX);
        pool.run_tasks(workers, &|tid| {
            let start = wave_start + (tid as u64) * chunk;
            if start >= ATTEMPTS {
                return;
            }
            let mut states = [[0u64; 25]; 8];
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            if std::arch::is_aarch64_feature_detected!("sha3") {
                let end = (start + chunk).min(ATTEMPTS);
                unsafe {
                    keccak::aarch64_keccak::grind_encoding_3way_sha3(
                        &base, start, end, &best, T,
                    );
                }
                return;
            }
            let mut c = start;
            let end = (start + chunk).min(ATTEMPTS);
            while c < end {
                if best.load(Ordering::Relaxed) <= c {
                    return;
                }
                let batch = ((end - c) as usize).min(8);
                let mut k = 0;
                while k < batch {
                    let ck = (c + k as u64) as u32;
                    let c_be = ck.swap_bytes() as u64;
                    let mut st = base;
                    st[7] = (base[7] & 0x0000_FFFF_FFFF_FFFF) | ((c_be & 0xFFFF) << 48);
                    st[8] = (c_be >> 16) | ((KECCAK256_DS as u64) << 16);
                    states[k] = st;
                    k += 1;
                }
                permute_batch_row0(&mut states[..batch]);
                let mut k = 0;
                while k < batch {
                    if sum_40_nibbles(states[k][0], states[k][1], states[k][2]) == T {
                        best.fetch_min(c + k as u64, Ordering::Relaxed);
                        return;
                    }
                    k += 1;
                }
                c += batch as u64;
            }
        });
        let win = best.load(Ordering::Relaxed);
        if win != u64::MAX {
            let mut st = state_encoding(p, layer, tree, leaf, m, win as u32);
            let r0 = keccak_f1600_row0(&mut st);
            return Some((win as u32, extract_40_digits(r0[0], r0[1], r0[2])));
        }
        wave_start += wave;
    }
    None
}

/// Grind TWO layers' WOTS+C counters concurrently across the pool.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) fn grind_2_wots_counters_parallel(
    p: Node,
    targets: [(u8, u64, u32, Node); 2],
    pool: &FastPool,
) -> Option<[(u32, [u8; V]); 2]> {
    let workers = pool.num_threads();
    if workers < 2 {
        return Some([
            grind_wots_counter_1t(p, targets[0].0, targets[0].1, targets[0].2, targets[0].3)?,
            grind_wots_counter_1t(p, targets[1].0, targets[1].1, targets[1].2, targets[1].3)?,
        ]);
    }
    let bases = [
        state_encoding(p, targets[0].0, targets[0].1, targets[0].2, targets[0].3, 0),
        state_encoding(p, targets[1].0, targets[1].1, targets[1].2, targets[1].3, 0),
    ];
    let best = [AtomicU64::new(u64::MAX), AtomicU64::new(u64::MAX)];
    let chunk: u64 = 512;
    let mut wave_starts = [0u64; 2];
    loop {
        let mut active = [0usize; 2];
        let mut active_cnt = 0usize;
        for l in 0..2 {
            if best[l].load(Ordering::Relaxed) == u64::MAX {
                if wave_starts[l] >= ATTEMPTS {
                    return None;
                }
                active[active_cnt] = l;
                active_cnt += 1;
            }
        }
        if active_cnt == 0 {
            break;
        }
        let wp = (workers / active_cnt).max(1);
        pool.run_tasks(active_cnt * wp, &|tid| {
            let slot = tid / wp;
            let local_tid = tid % wp;
            let l = active[slot];
            let start = wave_starts[l] + (local_tid as u64) * chunk;
            if start >= ATTEMPTS {
                return;
            }
            let end = (start + chunk).min(ATTEMPTS);
            let base = &bases[l];
            let mut states = [[0u64; 25]; 8];
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            if std::arch::is_aarch64_feature_detected!("sha3") {
                unsafe {
                    keccak::aarch64_keccak::grind_encoding_3way_sha3(
                        base, start, end, &best[l], T,
                    );
                }
                return;
            }
            let mut c = start;
            while c < end {
                if best[l].load(Ordering::Relaxed) <= c {
                    return;
                }
                let batch = ((end - c) as usize).min(8);
                let mut k = 0;
                while k < batch {
                    let ck = (c + k as u64) as u32;
                    let c_be = ck.swap_bytes() as u64;
                    let mut st = *base;
                    st[7] = (base[7] & 0x0000_FFFF_FFFF_FFFF) | ((c_be & 0xFFFF) << 48);
                    st[8] = (c_be >> 16) | ((KECCAK256_DS as u64) << 16);
                    states[k] = st;
                    k += 1;
                }
                permute_batch_row0(&mut states[..batch]);
                let mut k = 0;
                while k < batch {
                    if sum_40_nibbles(states[k][0], states[k][1], states[k][2]) == T {
                        best[l].fetch_min(c + k as u64, Ordering::Relaxed);
                        return;
                    }
                    k += 1;
                }
                c += batch as u64;
            }
        });
        for idx in 0..active_cnt {
            wave_starts[active[idx]] += (wp as u64) * chunk;
        }
    }
    let mut out = [(0u32, [0u8; V]); 2];
    for l in 0..2 {
        let win = best[l].load(Ordering::Relaxed) as u32;
        let mut st = state_encoding(p, targets[l].0, targets[l].1, targets[l].2, targets[l].3, win);
        let r0 = keccak_f1600_row0(&mut st);
        out[l] = (win, extract_40_digits(r0[0], r0[1], r0[2]));
    }
    Some(out)
}

/// Parallel WOTS+C signing across pool threads (~3-5 us on 10 P-cores instead of ~22 us 1T!).
pub(crate) fn wots_sign_chains_parallel(
    p: Node,
    s: &[u8; SEED_LEN],
    layer: u8,
    tree: u64,
    leaf: u32,
    digits: &[u8; V],
    pool: &FastPool,
) -> [Node; V] {
    let mut starts = [[Node::default(); V]; 1];
    wots_secrets_batch(p, s, layer, tree, &[leaf], &mut starts);
    let vals = starts[0];
    wots_sign_chains_from_starts_parallel(p, layer, tree, leaf, digits, &vals, pool)
}

pub(crate) fn wots_sign_chains_from_starts_parallel(
    p: Node,
    layer: u8,
    tree: u64,
    leaf: u32,
    digits: &[u8; V],
    starts: &[Node; V],
    pool: &FastPool,
) -> [Node; V] {
    let mut vals = *starts;
    let vals_ptr = vals.as_mut_ptr() as usize;
    let width = keccak::native_lanes().clamp(1, 8);
    // Split 40 chains into ~7-10 SIMD groups (~60 steps each -> ~3.5 us wall on 10 P-cores).
    let group_sz = if width == 8 { 8 } else { 6 };
    let num_groups = V.div_ceil(group_sz);
    pool.run_tasks(num_groups, &|gi| {
        let c0 = gi * group_sz;
        let cnt = (V - c0).min(group_sz);
        let mut local = [Node::default(); 8];
        let mut rem = [0u8; 8];
        for k in 0..cnt {
            local[k] = unsafe { *(vals_ptr as *const Node).add(c0 + k) };
            rem[k] = digits[c0 + k];
        }
        let max_s = *rem[..cnt].iter().max().unwrap_or(&0);
        let mut states = [[0u64; 25]; 8];
        let mut active_k = [0usize; 8];
        for step in 0..max_s {
            let mut n_live = 0usize;
            for k in 0..cnt {
                if step < rem[k] {
                    states[n_live] = state_th_1(p, (layer, tree, CHAIN, leaf), ((c0 + k) as u32, step as u32), local[k]);
                    active_k[n_live] = k;
                    n_live += 1;
                }
            }
            if n_live == 0 {
                break;
            }
            permute_batch_row0(&mut states[..n_live]);
            for j in 0..n_live {
                local[active_k[j]] = Node::from_row0(&states[j]);
            }
        }
        let mut k = 0;
        while k < cnt {
            unsafe { *(vals_ptr as *mut Node).add(c0 + k) = local[k] };
            k += 1;
        }
    });
    vals
}

/// Hypertree cache depth beyond the spec's top layer (`b=10` standard profile):
/// - `D2`: caches all 2^10 = 1,024 Layer-1 trees (1.29 MB RAM; ~25 ms GPU build)
/// - `D3`: caches all Layer-1 + all 2^15 = 32,768 Layer-0 trees (42.6 MB RAM; ~0.83 s GPU build)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheDepth {
    D2,
    D3,
}

pub struct HypertreeCache {
    pub depth: CacheDepth,
    /// All `2^b` Layer-1 trees (`index = tree1 = top_leaf`).
    pub layer1: Vec<Tree5>,
    /// All `2^(b+5)` Layer-0 trees (`index = tree0 = (top_leaf << 5) | leaf1`), populated for `D3`.
    pub layer0: Vec<Tree5>,
}

impl HypertreeCache {
    pub fn memory_bytes(&self) -> usize {
        (self.layer1.len() + self.layer0.len()) * core::mem::size_of::<Tree5>()
    }

    /// Build cache on CPU via `FastPool` (for GPU build, use `MetalLeanEngine::build_cache`).
    pub fn build_cpu(sk: &SecretKey, depth: CacheDepth, pool: &FastPool) -> Self {
        assert_eq!(sk.profile, Profile::Standard, "D2/D3 full cache targets Standard (b=10)");
        let n_l1 = 1usize << sk.profile.b(); // 1024
        let mut layer1 = vec![Tree5 { nodes: [Node::default(); 63] }; n_l1];
        let l1_ptr = layer1.as_mut_ptr() as usize;
        let wots_batch = if keccak::native_lanes() == 8 { 8 } else { 3 };
        pool.run_tasks(n_l1, &|t1| {
            let mut leaves = [Node::default(); 32];
            let mut s = 0;
            while s < 32 {
                let cnt = (32 - s).min(wots_batch);
                let mut idxs = [0u32; 8];
                let mut k = 0; while k < cnt { idxs[k] = (s + k) as u32; k += 1; }
                wots_pk_batch(sk.p, &sk.seed, 1, t1 as u64, &idxs[..cnt], &mut leaves[s..s + cnt], None);
                s += cnt;
            }
            let tree = Tree5::build(sk.p, 1, t1 as u64, &leaves);
            unsafe { *(l1_ptr as *mut Tree5).add(t1) = tree };
        });

        let layer0 = if depth == CacheDepth::D3 {
            let n_l0 = n_l1 * 32; // 32,768
            let mut l0 = vec![Tree5 { nodes: [Node::default(); 63] }; n_l0];
            let l0_ptr = l0.as_mut_ptr() as usize;
            pool.run_tasks(n_l0, &|t0| {
                let mut leaves = [Node::default(); 32];
                let mut s = 0;
                while s < 32 {
                    let cnt = (32 - s).min(wots_batch);
                    let mut idxs = [0u32; 8];
                    let mut k = 0; while k < cnt { idxs[k] = (s + k) as u32; k += 1; }
                    wots_pk_batch(sk.p, &sk.seed, 0, t0 as u64, &idxs[..cnt], &mut leaves[s..s + cnt], None);
                    s += cnt;
                }
                let tree = Tree5::build(sk.p, 0, t0 as u64, &leaves);
                unsafe { *(l0_ptr as *mut Tree5).add(t0) = tree };
            });
            l0
        } else {
            Vec::new()
        };

        Self { depth, layer1, layer0 }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_signature_zero_alloc(
    r_bytes: &[u8; N],
    fors_sig: &[u8; K * (A + 1) * N],
    c0: u32,
    wots0: &[Node; V],
    path0: &[Node; 5],
    c1: u32,
    wots1: &[Node; V],
    path1: &[Node; 5],
    c2: u32,
    wots2: &[Node; V],
    sk: &SecretKey,
    leaf2: u32,
) -> [u8; SIG_LEN] {
    let mut sig = [0u8; SIG_LEN];
    let mut at = 0;
    sig[at..at + N].copy_from_slice(r_bytes);
    at += N;
    sig[at..at + fors_sig.len()].copy_from_slice(fors_sig);
    at += fors_sig.len();

    sig[at..at + 4].copy_from_slice(&c0.to_be_bytes());
    at += 4;
    let mut i = 0; while i < V { wots0[i].write_to(&mut sig[at..at + N]); at += N; i += 1; }
    let mut z = 0; while z < 5 { path0[z].write_to(&mut sig[at..at + N]); at += N; z += 1; }

    sig[at..at + 4].copy_from_slice(&c1.to_be_bytes());
    at += 4;
    let mut i = 0; while i < V { wots1[i].write_to(&mut sig[at..at + N]); at += N; i += 1; }
    let mut z = 0; while z < 5 { path1[z].write_to(&mut sig[at..at + N]); at += N; z += 1; }

    sig[at..at + 4].copy_from_slice(&c2.to_be_bytes());
    at += 4;
    let mut i = 0; while i < V { wots2[i].write_to(&mut sig[at..at + N]); at += N; i += 1; }
    let b = sk.profile.b();
    for z in 0..b {
        sk.kept[z][((leaf2 as usize) >> z) ^ 1].write_to(&mut sig[at..at + N]);
        at += N;
    }
    for &surr in &sk.surrogates {
        surr.write_to(&mut sig[at..at + N]);
        at += N;
    }
    debug_assert_eq!(at, SIG_LEN);
    sig
}

/// Zero-allocation pure-CPU cached signing (`+d2` or `+d3`) — bit-exact with `sign()`.
pub fn sign_cached(
    sk: &SecretKey,
    cache: &HypertreeCache,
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

    let mut fors_roots = [Node::default(); K];
    let mut fors_sig = [0u8; K * (A + 1) * N];
    let fr_ptr = fors_roots.as_mut_ptr() as usize;
    let fs_ptr = fors_sig.as_mut_ptr() as usize;

    let t1_cached = &cache.layer1[tree1 as usize];
    let m2 = t1_cached.root();
    let path1 = t1_cached.auth_path(leaf1);

    if cache.depth == CacheDepth::D3 {
        let t0_cached = &cache.layer0[tree0 as usize];
        let m1 = t0_cached.root();
        let path0 = t0_cached.auth_path(leaf0);

        std::thread_local! {
            static D3_RAWS: core::cell::UnsafeCell<Vec<[u8; 151 * RATE_BYTES]>> =
                core::cell::UnsafeCell::new(vec![[0u8; 151 * RATE_BYTES]; K]);
        }
        let raws_ptr = D3_RAWS.with(|cell| unsafe { (*cell.get()).as_mut_ptr() as usize });

        // Wave 1 (17 tasks): squeeze all 17 FORS trees in parallel (~26 us) into L2/L3-hot buffer!
        pool.run_tasks(K, &|c| {
            let mut st = state_shake_secrets(sk.p, &sk.seed, (0, tree0, FORS_PRF, leaf0), (0, (c << A) as u32));
            let dst = unsafe { &mut *(raws_ptr as *mut [u8; 151 * RATE_BYTES]).add(c) };
            for blk in 0..151 {
                keccak_f1600(&mut st);
                let off = blk * RATE_BYTES;
                for i in 0..RATE_LANES {
                    dst[off + 8 * i..off + 8 * i + 8].copy_from_slice(&st[i].to_le_bytes());
                }
            }
        });

        // Wave 2 (68 tasks): 4 quarter-subtrees (256 leaves each) per FORS tree across all cores!
        let mut sub_roots = [[Node::default(); 4]; K];
        let sr_ptr = sub_roots.as_mut_ptr() as usize;
        let step = if keccak::native_lanes() == 8 { 8 } else { 6 };
        pool.run_tasks(K * 4, &|tid| {
            let c = tid >> 2;
            let q = tid & 3;
            let raw = unsafe { &*(raws_ptr as *const [u8; 151 * RATE_BYTES]).add(c) };
            let open = indices[c] as usize;
            let base_j = q * 256;
            let base_idx = ((c << A) + base_j) as u32;

            let mut nodes = [Node::default(); 256];
            let mut states = [[0u64; 25]; 8];
            let mut j = 0usize;
            while j < 256 {
                let chunk = (256 - j).min(step);
                let mut k = 0;
                while k < chunk {
                    let g = base_j + j + k;
                    let sk_j = Node::from_bytes(&raw[g * N..(g + 1) * N]);
                    states[k] = state_th_1(sk.p, (0, tree0, FORS_TREE, leaf0), (0, base_idx + (j + k) as u32), sk_j);
                    k += 1;
                }
                permute_batch_row0(&mut states[..chunk]);
                for k in 0..chunk {
                    nodes[j + k] = Node::from_row0(&states[k]);
                }
                j += chunk;
            }

            let is_open_q = (open >> 8) == q;
            let local_open = open & 255;
            let mut path_q = [Node::default(); 8];
            let mut level_len = 256usize;
            for z in 0..8usize {
                if is_open_q {
                    path_q[z] = nodes[(local_open >> z) ^ 1];
                }
                let next_len = level_len >> 1;
                let c_base = ((c << (A - (z + 1))) + (q << (7 - z))) as u32;
                let mut i = 0usize;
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
                level_len = next_len;
            }
            unsafe {
                (*(sr_ptr as *mut [Node; 4]).add(c))[q] = nodes[0];
                if is_open_q {
                    let dst = (fs_ptr as *mut u8).add(c * (A + 1) * N);
                    let secret = Node::from_bytes(&raw[open * N..(open + 1) * N]);
                    secret.write_to(core::slice::from_raw_parts_mut(dst, N));
                    let mut z = 0;
                    while z < 8 {
                        path_q[z].write_to(core::slice::from_raw_parts_mut(dst.add((1 + z) * N), N));
                        z += 1;
                    }
                }
            }
        });

        // Merge top 2 FORS levels (z=8: 34 hashes, z=9: 17 hashes) in 8-way AVX-512 (~2.7 us total!)
        let mut l9 = [[Node::default(); 2]; K];
        let mut states = [[0u64; 25]; 8];
        let mut idx_pair = 0usize;
        while idx_pair < K * 2 {
            let chunk = (K * 2 - idx_pair).min(step);
            let mut k = 0;
            while k < chunk {
                let p_i = idx_pair + k;
                let c = p_i >> 1;
                let h = p_i & 1;
                states[k] = state_th_2(sk.p, (0, tree0, FORS_TREE, leaf0), (9, ((c << 1) | h) as u32), sub_roots[c][2 * h], sub_roots[c][2 * h + 1]);
                k += 1;
            }
            permute_batch_row0(&mut states[..chunk]);
            let mut k = 0;
            while k < chunk {
                let p_i = idx_pair + k;
                l9[p_i >> 1][p_i & 1] = Node::from_row0(&states[k]);
                k += 1;
            }
            idx_pair += chunk;
        }
        let mut c_i = 0usize;
        while c_i < K {
            let chunk = (K - c_i).min(step);
            let mut k = 0;
            while k < chunk {
                let c = c_i + k;
                states[k] = state_th_2(sk.p, (0, tree0, FORS_TREE, leaf0), (10, c as u32), l9[c][0], l9[c][1]);
                k += 1;
            }
            permute_batch_row0(&mut states[..chunk]);
            let mut k = 0;
            while k < chunk {
                let c = c_i + k;
                fors_roots[c] = Node::from_row0(&states[k]);
                let open = indices[c] as usize;
                let dst = &mut fors_sig[c * (A + 1) * N..(c + 1) * (A + 1) * N];
                sub_roots[c][(open >> 8) ^ 1].write_to(&mut dst[9 * N..10 * N]);
                l9[c][(open >> 9) ^ 1].write_to(&mut dst[10 * N..11 * N]);
                k += 1;
            }
            c_i += chunk;
        }

        let m0 = th_nodes_scalar(sk.p, 0, tree0, FORS_ROOTS, leaf0, &fors_roots);
        let [(c0, d0), (c1, d1), (c2, d2)] = grind_3_wots_counters_parallel(
            sk.p,
            [(0, tree0, leaf0, m0), (1, tree1, leaf1, m1), (2, 0, leaf2, m2)],
            pool,
        )?;
        // Compute all 3 WOTS+C signatures in ONE fused parallel wave (3 * 48 = 144 chains)!
        let mut wots_all = [[Node::default(); V]; 3];
        let wa_ptr = wots_all.as_mut_ptr() as usize;
        let wots_meta = [
            (0u8, tree0, leaf0, d0),
            (1u8, tree1, leaf1, d1),
            (2u8, 0u64, leaf2, d2),
        ];
        // Pre-squeeze 3 WOTS starts in 1 3-way batch (~2 us)
        let mut starts3 = [[Node::default(); V]; 3];
        for (li, &(layer, tr, lf, _)) in wots_meta.iter().enumerate() {
            let mut one = [[Node::default(); V]; 1];
            wots_secrets_batch(sk.p, &sk.seed, layer, tr, &[lf], &mut one);
            starts3[li] = one[0];
        }
        let s3_ptr = starts3.as_ptr() as usize;
        let w_batch = if keccak::native_lanes() == 8 { 8usize } else { 6usize };
        let chunks_per_layer = V.div_ceil(w_batch);
        pool.run_tasks(3 * chunks_per_layer, &|tid| {
            let li = tid / chunks_per_layer;
            let ci = tid % chunks_per_layer;
            let (layer, tr, lf, ref dg) = wots_meta[li];
            let c0_i = ci * w_batch;
            let cnt = (V - c0_i).min(w_batch);
            let st_arr = unsafe { &*(s3_ptr as *const [Node; V]).add(li) };
            let mut cur = [Node::default(); 8];
            let mut rem = [0u8; 8];
            let mut step_arr = [0u8; 8];
            let mut max_rem = 0u8;
            for k in 0..cnt {
                cur[k] = st_arr[c0_i + k];
                rem[k] = dg[c0_i + k];
                if rem[k] > max_rem { max_rem = rem[k]; }
            }
            let mut states = [[0u64; 25]; 8];
            let mut active_k = [0usize; 8];
            for _ in 0..max_rem {
                let mut n_live = 0usize;
                for k in 0..cnt {
                    if rem[k] > 0 {
                        let ch = c0_i + k;
                        states[n_live] = state_th_1(sk.p, (layer, tr, CHAIN, lf), (ch as u32, step_arr[k] as u32), cur[k]);
                        active_k[n_live] = k;
                        n_live += 1;
                    }
                }
                permute_batch_row0(&mut states[..n_live]);
                for j in 0..n_live {
                    let k = active_k[j];
                    cur[k] = Node::from_row0(&states[j]);
                    step_arr[k] += 1;
                    rem[k] -= 1;
                }
            }
            unsafe {
                let dst = (*(wa_ptr as *mut [Node; V]).add(li)).as_mut_ptr();
                let mut k = 0;
                while k < cnt {
                    *dst.add(c0_i + k) = cur[k];
                    k += 1;
                }
            }
        });
        let [wots0, wots1, wots2] = wots_all;
        return Some(assemble_signature_zero_alloc(
            &r_bytes, &fors_sig, c0, &wots0, &path0, c1, &wots1, &path1, c2, &wots2, sk, leaf2,
        ));
    }

    // D2: Wave 1 = 17 FORS trees + Layer 0 (32 leaves, capturing leaf0 chains)!
    let mut leaves0 = [Node::default(); 32];
    let mut cap0 = [[Node::default(); W]; V];
    let wots_batch = if keccak::native_lanes() == 8 { 8 } else { 3 };
    let l0_batches = 32usize.div_ceil(wots_batch);
    let l0_ptr = leaves0.as_mut_ptr() as usize;
    let cap0_ptr = (&mut cap0 as *mut [[Node; W]; V]) as usize;

    pool.run_tasks(K + l0_batches, &|tid| {
        if tid < K {
            let c = tid;
            let (rt, secret, path) = fors_tree_single(sk.p, &sk.seed, tree0, leaf0, c, indices[c]);
            unsafe {
                *(fr_ptr as *mut Node).add(c) = rt;
                let dst = (fs_ptr as *mut u8).add(c * (A + 1) * N);
                secret.write_to(core::slice::from_raw_parts_mut(dst, N));
                let mut z = 0;
                while z < A {
                    path[z].write_to(core::slice::from_raw_parts_mut(dst.add((1 + z) * N), N));
                    z += 1;
                }
            }
        } else {
            let bi = tid - K;
            let start = bi * wots_batch;
            let count = (32 - start).min(wots_batch);
            let mut idxs = [0u32; 8];
            let mut has_cap = false;
            let mut k = 0;
            while k < count {
                let li = (start + k) as u32;
                idxs[k] = li;
                if li == leaf0 { has_cap = true; }
                k += 1;
            }
            let mut out = [Node::default(); 8];
            let cap_opt = if has_cap {
                Some(unsafe { &mut *(cap0_ptr as *mut [[Node; W]; V]) })
            } else {
                None
            };
            wots_pk_batch(sk.p, &sk.seed, 0, tree0, &idxs[..count], &mut out[..count], if has_cap { Some(leaf0) } else { None }.zip(cap_opt));
            unsafe {
                let dst = (l0_ptr as *mut Node).add(start);
                let mut k = 0; while k < count { *dst.add(k) = out[k]; k += 1; }
            }
        }
    });

    let m0 = th_nodes_scalar(sk.p, 0, tree0, FORS_ROOTS, leaf0, &fors_roots);
    let (m1, path0) = merkle_h5_stack(sk.p, 0, tree0, &leaves0, leaf0);
    let [(c0, d0), (c1, d1), (c2, d2)] = grind_3_wots_counters_parallel(
        sk.p,
        [(0, tree0, leaf0, m0), (1, tree1, leaf1, m1), (2, 0, leaf2, m2)],
        pool,
    )?;
    let mut wots0 = [Node::default(); V];
    for i in 0..V { wots0[i] = cap0[i][d0[i] as usize]; }
    let wots1 = wots_sign_chains_parallel(sk.p, &sk.seed, 1, tree1, leaf1, &d1, pool);
    let wots2 = wots_sign_chains_parallel(sk.p, &sk.seed, 2, 0, leaf2, &d2, pool);
    Some(assemble_signature_zero_alloc(
        &r_bytes, &fors_sig, c0, &wots0, &path0, c1, &wots1, &path1, c2, &wots2, sk, leaf2,
    ))
}
