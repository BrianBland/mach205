#![allow(unsafe_op_in_unsafe_fn)]
//! Fast ARMv8 hardware SHA-256 primitives specialized for FIPS 205 Category 1 (`n = 16`).
//!
//! All intermediate 16-byte hash nodes are kept as native big-endian-word `[u32; 4]`
//! (`uint32x4_t`) so WOTS+ chains, FORS leaves, and Merkle reductions stay 100% in
//! NEON registers with zero byte-swapping or stack buffer copies.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
use sha2::{Digest, Sha256};

/// Compute the 64 SHA-256 round constants at compile time from cube roots of the first 64 primes.
const fn compute_k() -> [u32; 64] {
    let mut primes = [0u32; 64];
    let mut count = 0usize;
    let mut cand = 2u32;
    while count < 64 {
        let mut is_p = true;
        let mut d = 2u32;
        while d * d <= cand {
            if cand % d == 0 {
                is_p = false;
                break;
            }
            d += 1;
        }
        if is_p {
            primes[count] = cand;
            count += 1;
        }
        cand += 1;
    }

    let mut out = [0u32; 64];
    let mut i = 0;
    while i < 64 {
        // Compute floor(cbrt(p) * 2^32) mod 2^32 using 128-bit integer binary search.
        // We want largest x such that x^3 <= p * 2^96.
        let target: u128 = (primes[i] as u128) << 96;
        let mut lo: u128 = 1u128 << 32;
        let mut hi: u128 = 8u128 << 32; // cbrt(311) < 7 < 8
        while lo < hi {
            let mid = lo + ((hi - lo + 1) >> 1);
            if mid * mid * mid <= target {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        out[i] = (lo & 0xFFFF_FFFF) as u32;
        i += 1;
    }
    out
}

/// Compute the 8 SHA-256 IV words at compile time from square roots of the first 8 primes.
const fn compute_iv() -> [u32; 8] {
    const P: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
    let mut out = [0u32; 8];
    let mut i = 0;
    while i < 8 {
        let target: u128 = (P[i] as u128) << 64;
        let mut lo: u128 = 1u128 << 32;
        let mut hi: u128 = 5u128 << 32;
        while lo < hi {
            let mid = lo + ((hi - lo + 1) >> 1);
            if mid * mid <= target {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        out[i] = (lo & 0xFFFF_FFFF) as u32;
        i += 1;
    }
    out
}

pub const SHA256_K: [u32; 64] = compute_k();
pub const SHA256_IV: [u32; 8] = compute_iv();

/// Precomputed SHA-256 midstate after compressing `PK.seed || 0x00 * 48` (1 block = 64 bytes).
#[derive(Copy, Clone, Debug)]
pub struct Sha256Midstate {
    pub abcd: [u32; 4],
    pub efgh: [u32; 4],
}

/// A 16-byte FIPS 205 node represented as 4 big-endian `u32` words.
pub type Node = [u32; 4];

#[inline(always)]
pub fn bytes_to_node(b: &[u8; 16]) -> Node {
    [
        u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_be_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_be_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_be_bytes([b[12], b[13], b[14], b[15]]),
    ]
}

#[inline(always)]
pub fn node_to_bytes(n: Node) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&n[0].to_be_bytes());
    out[4..8].copy_from_slice(&n[1].to_be_bytes());
    out[8..12].copy_from_slice(&n[2].to_be_bytes());
    out[12..16].copy_from_slice(&n[3].to_be_bytes());
    out
}

#[cfg(target_arch = "aarch64")]
mod aarch64_backend {
use super::*;
#[inline]
#[target_feature(enable = "sha2")]
pub unsafe fn sha256_compress_1way(
    init_abcd: uint32x4_t,
    init_efgh: uint32x4_t,
    mut m0: uint32x4_t,
    mut m1: uint32x4_t,
    mut m2: uint32x4_t,
    mut m3: uint32x4_t,
) -> (uint32x4_t, uint32x4_t) {
    let mut abcd = init_abcd;
    let mut efgh = init_efgh;
    let k = SHA256_K.as_ptr();

    macro_rules! round4_sched {
        ($i:expr, $a:ident, $b:ident, $c:ident, $d:ident) => {{
            let tmp = vaddq_u32($a, vld1q_u32(k.add($i)));
            let old_abcd = abcd;
            abcd = vsha256hq_u32(abcd, efgh, tmp);
            efgh = vsha256h2q_u32(efgh, old_abcd, tmp);
            $a = vsha256su0q_u32($a, $b);
            $a = vsha256su1q_u32($a, $c, $d);
        }};
    }

    macro_rules! round4_nosched {
        ($i:expr, $a:ident) => {{
            let tmp = vaddq_u32($a, vld1q_u32(k.add($i)));
            let old_abcd = abcd;
            abcd = vsha256hq_u32(abcd, efgh, tmp);
            efgh = vsha256h2q_u32(efgh, old_abcd, tmp);
        }};
    }

    round4_sched!(0, m0, m1, m2, m3);
    round4_sched!(4, m1, m2, m3, m0);
    round4_sched!(8, m2, m3, m0, m1);
    round4_sched!(12, m3, m0, m1, m2);

    round4_sched!(16, m0, m1, m2, m3);
    round4_sched!(20, m1, m2, m3, m0);
    round4_sched!(24, m2, m3, m0, m1);
    round4_sched!(28, m3, m0, m1, m2);

    round4_sched!(32, m0, m1, m2, m3);
    round4_sched!(36, m1, m2, m3, m0);
    round4_sched!(40, m2, m3, m0, m1);
    round4_sched!(44, m3, m0, m1, m2);

    round4_nosched!(48, m0);
    round4_nosched!(52, m1);
    round4_nosched!(56, m2);
    round4_nosched!(60, m3);

    (vaddq_u32(abcd, init_abcd), vaddq_u32(efgh, init_efgh))
}

/// 4-way interleaved ARMv8 SHA-256 compression returning only the truncated 16-byte (`abcd`)
/// outputs of all 4 independent hashes.
#[inline]
#[target_feature(enable = "sha2")]
pub unsafe fn sha256_compress_4way_trunc16(
    init_abcd: uint32x4_t,
    init_efgh: uint32x4_t,
    mut m0: [uint32x4_t; 4],
    mut m1: [uint32x4_t; 4],
    mut m2: [uint32x4_t; 4],
    mut m3: [uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let mut abcd = [init_abcd; 4];
    let mut efgh = [init_efgh; 4];
    let k = SHA256_K.as_ptr();

    macro_rules! step4_sched {
        ($i:expr, $a:ident, $b:ident, $c:ident, $d:ident) => {{
            let kv = vld1q_u32(k.add($i));
            let t0 = vaddq_u32($a[0], kv);
            let t1 = vaddq_u32($a[1], kv);
            let t2 = vaddq_u32($a[2], kv);
            let t3 = vaddq_u32($a[3], kv);

            let o0 = abcd[0];
            let o1 = abcd[1];
            let o2 = abcd[2];
            let o3 = abcd[3];

            abcd[0] = vsha256hq_u32(abcd[0], efgh[0], t0);
            abcd[1] = vsha256hq_u32(abcd[1], efgh[1], t1);
            abcd[2] = vsha256hq_u32(abcd[2], efgh[2], t2);
            abcd[3] = vsha256hq_u32(abcd[3], efgh[3], t3);

            efgh[0] = vsha256h2q_u32(efgh[0], o0, t0);
            efgh[1] = vsha256h2q_u32(efgh[1], o1, t1);
            efgh[2] = vsha256h2q_u32(efgh[2], o2, t2);
            efgh[3] = vsha256h2q_u32(efgh[3], o3, t3);

            $a[0] = vsha256su0q_u32($a[0], $b[0]);
            $a[1] = vsha256su0q_u32($a[1], $b[1]);
            $a[2] = vsha256su0q_u32($a[2], $b[2]);
            $a[3] = vsha256su0q_u32($a[3], $b[3]);

            $a[0] = vsha256su1q_u32($a[0], $c[0], $d[0]);
            $a[1] = vsha256su1q_u32($a[1], $c[1], $d[1]);
            $a[2] = vsha256su1q_u32($a[2], $c[2], $d[2]);
            $a[3] = vsha256su1q_u32($a[3], $c[3], $d[3]);
        }};
    }

    macro_rules! step4_nosched {
        ($i:expr, $a:ident) => {{
            let kv = vld1q_u32(k.add($i));
            let t0 = vaddq_u32($a[0], kv);
            let t1 = vaddq_u32($a[1], kv);
            let t2 = vaddq_u32($a[2], kv);
            let t3 = vaddq_u32($a[3], kv);

            let o0 = abcd[0];
            let o1 = abcd[1];
            let o2 = abcd[2];
            let o3 = abcd[3];

            abcd[0] = vsha256hq_u32(abcd[0], efgh[0], t0);
            abcd[1] = vsha256hq_u32(abcd[1], efgh[1], t1);
            abcd[2] = vsha256hq_u32(abcd[2], efgh[2], t2);
            abcd[3] = vsha256hq_u32(abcd[3], efgh[3], t3);

            efgh[0] = vsha256h2q_u32(efgh[0], o0, t0);
            efgh[1] = vsha256h2q_u32(efgh[1], o1, t1);
            efgh[2] = vsha256h2q_u32(efgh[2], o2, t2);
            efgh[3] = vsha256h2q_u32(efgh[3], o3, t3);
        }};
    }

    step4_sched!(0, m0, m1, m2, m3);
    step4_sched!(4, m1, m2, m3, m0);
    step4_sched!(8, m2, m3, m0, m1);
    step4_sched!(12, m3, m0, m1, m2);

    step4_sched!(16, m0, m1, m2, m3);
    step4_sched!(20, m1, m2, m3, m0);
    step4_sched!(24, m2, m3, m0, m1);
    step4_sched!(28, m3, m0, m1, m2);

    step4_sched!(32, m0, m1, m2, m3);
    step4_sched!(36, m1, m2, m3, m0);
    step4_sched!(40, m2, m3, m0, m1);
    step4_sched!(44, m3, m0, m1, m2);

    step4_nosched!(48, m0);
    step4_nosched!(52, m1);
    step4_nosched!(56, m2);
    {
        let kv = vld1q_u32(k.add(60));
        abcd[0] = vsha256hq_u32(abcd[0], efgh[0], vaddq_u32(m3[0], kv));
        abcd[1] = vsha256hq_u32(abcd[1], efgh[1], vaddq_u32(m3[1], kv));
        abcd[2] = vsha256hq_u32(abcd[2], efgh[2], vaddq_u32(m3[2], kv));
        abcd[3] = vsha256hq_u32(abcd[3], efgh[3], vaddq_u32(m3[3], kv));
    }

    [
        vaddq_u32(abcd[0], init_abcd),
        vaddq_u32(abcd[1], init_abcd),
        vaddq_u32(abcd[2], init_abcd),
        vaddq_u32(abcd[3], init_abcd),
    ]
}

/// Pack `(word6, word7, node)` into SHA-256 block words `(m1, m2)` for `F` / `PRF` (`len = 816 bits`).
/// Requires `word6 < 65536` and `word7 < 65536` (holds for all 128s/128f WOTS and FORS indices).
#[inline]
#[target_feature(enable = "sha2")]
pub unsafe fn pack_f_m1_m2(
    ch: uint32x4_t, // [0, 0, word6, word7]
    node: uint32x4_t,
    zero: uint32x4_t,
    pad_f: uint32x4_t, // [0x8000_0000, 0, 0, 0]
) -> (uint32x4_t, uint32x4_t) {
    let lo1 = vextq_u32::<2>(ch, node);
    let hi1 = vextq_u32::<3>(zero, node);
    let m1 = vsliq_n_u32::<16>(vshrq_n_u32::<16>(hi1), lo1);

    let lo2 = vextq_u32::<2>(node, zero);
    let hi2 = vextq_u32::<3>(node, pad_f);
    let m2 = vsliq_n_u32::<16>(vshrq_n_u32::<16>(hi2), lo2);
    (m1, m2)
}

/// Pack `(height, tree_index, left, right)` into SHA-256 block words `(m1, m2, m3)` for `H` (`len = 944 bits`).
#[inline]
#[target_feature(enable = "sha2")]
pub unsafe fn pack_h_m1_m2_m3(
    ch: uint32x4_t, // [0, 0, height, tree_index]
    left: uint32x4_t,
    right: uint32x4_t,
    zero: uint32x4_t,
    pad_h: uint32x4_t, // [0x8000_0000, 0, 944 << 16, 0]
) -> (uint32x4_t, uint32x4_t, uint32x4_t) {
    let lo1 = vextq_u32::<2>(ch, left);
    let hi1 = vextq_u32::<3>(zero, left);
    let m1 = vsliq_n_u32::<16>(vshrq_n_u32::<16>(hi1), lo1);

    let lo2 = vextq_u32::<2>(left, right);
    let hi2 = vextq_u32::<3>(left, right);
    let m2 = vsliq_n_u32::<16>(vshrq_n_u32::<16>(hi2), lo2);

    let lo3 = vextq_u32::<2>(right, zero);
    let hi3 = vextq_u32::<3>(right, pad_h);
    let m3 = vsliq_n_u32::<16>(vshrq_n_u32::<16>(hi3), lo3);
    (m1, m2, m3)
}

impl Sha256Midstate {
    /// Precomputes SHA-256 midstate of `pk_seed || 0x00 * 48`.
    pub fn from_pk_seed(pk_seed: &[u8; 16]) -> Self {
        let w = bytes_to_node(pk_seed);
        unsafe { Self::from_pk_seed_neon(w) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn from_pk_seed_neon(w: [u32; 4]) -> Self {
        let iv_abcd = vld1q_u32(SHA256_IV.as_ptr());
        let iv_efgh = vld1q_u32(SHA256_IV.as_ptr().add(4));
        let m0 = vld1q_u32(w.as_ptr());
        let zero = vdupq_n_u32(0);
        let (abcd_v, efgh_v) = sha256_compress_1way(iv_abcd, iv_efgh, m0, zero, zero, zero);
        let mut abcd = [0u32; 4];
        let mut efgh = [0u32; 4];
        vst1q_u32(abcd.as_mut_ptr(), abcd_v);
        vst1q_u32(efgh.as_mut_ptr(), efgh_v);
        Self { abcd, efgh }
    }

    /// Single `F` or `PRF` call (returns 16-byte node as `[u32; 4]`).
    #[inline(always)]
    pub fn hash_f(&self, m0: [u32; 4], word6: u32, word7: u32, input: Node) -> Node {
        unsafe { self.hash_f_neon(m0, word6, word7, input) }
    }

    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn hash_f_neon(&self, m0: [u32; 4], word6: u32, word7: u32, input: Node) -> Node {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3 = vld1q_u32([0u32, 0, 0, 816].as_ptr());
        let ch = vld1q_u32([0u32, 0, word6, word7].as_ptr());
        let m0_v = vld1q_u32(m0.as_ptr());
        let inp_v = vld1q_u32(input.as_ptr());
        let (m1, m2) = pack_f_m1_m2(ch, inp_v, zero, pad_f);
        let (out_v, _) = sha256_compress_1way(init_abcd, init_efgh, m0_v, m1, m2, m3);
        let mut out = [0u32; 4];
        vst1q_u32(out.as_mut_ptr(), out_v);
        out
    }

    /// Single `H` call (Merkle parent of `left` and `right`).
    #[inline(always)]
    pub fn hash_h(&self, m0: [u32; 4], height: u32, tree_idx: u32, left: Node, right: Node) -> Node {
        unsafe { self.hash_h_neon(m0, height, tree_idx, left, right) }
    }

    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn hash_h_neon(
        &self,
        m0: [u32; 4],
        height: u32,
        tree_idx: u32,
        left: Node,
        right: Node,
    ) -> Node {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_h = vld1q_u32([0x8000_0000u32, 0, 944 << 16, 0].as_ptr());
        let ch = vld1q_u32([0u32, 0, height, tree_idx].as_ptr());
        let m0_v = vld1q_u32(m0.as_ptr());
        let l_v = vld1q_u32(left.as_ptr());
        let r_v = vld1q_u32(right.as_ptr());
        let (m1, m2, m3) = pack_h_m1_m2_m3(ch, l_v, r_v, zero, pad_h);
        let (out_v, _) = sha256_compress_1way(init_abcd, init_efgh, m0_v, m1, m2, m3);
        let mut out = [0u32; 4];
        vst1q_u32(out.as_mut_ptr(), out_v);
        out
    }

    /// 4-way interleaved `H` call for Merkle tree reduction (`4` parent nodes at once).
    #[inline(always)]
    pub fn hash_h_4way(
        &self,
        m0: [u32; 4],
        height: u32,
        base_idx: u32,
        children: &[Node], // length >= 8
    ) -> [Node; 4] {
        unsafe { self.hash_h_4way_neon(m0, height, base_idx, children) }
    }

    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn hash_h_4way_neon(
        &self,
        m0: [u32; 4],
        height: u32,
        base_idx: u32,
        children: &[Node],
    ) -> [Node; 4] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_h = vld1q_u32([0x8000_0000u32, 0, 944 << 16, 0].as_ptr());
        let m0_v = vld1q_u32(m0.as_ptr());
        let m0_arr = [m0_v; 4];

        let mut m1 = [zero; 4];
        let mut m2 = [zero; 4];
        let mut m3 = [zero; 4];
        for lane in 0..4 {
            let ch = vld1q_u32([0u32, 0, height, base_idx + lane as u32].as_ptr());
            let l_v = vld1q_u32(children[2 * lane].as_ptr());
            let r_v = vld1q_u32(children[2 * lane + 1].as_ptr());
            let (a, b, c) = pack_h_m1_m2_m3(ch, l_v, r_v, zero, pad_h);
            m1[lane] = a;
            m2[lane] = b;
            m3[lane] = c;
        }

        let res = sha256_compress_4way_trunc16(init_abcd, init_efgh, m0_arr, m1, m2, m3);
        let mut out = [[0u32; 4]; 4];
        for lane in 0..4 {
            vst1q_u32(out[lane].as_mut_ptr(), res[lane]);
        }
        out
    }

    /// Computes a full WOTS+ public key (all 35 chains of length 15 + `T_35` compression)
    /// using 4-way register-resident interleaved ARMv8 SHA-256.
    #[inline(always)]
    pub fn wots_pkgen(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        keypair: u32,
    ) -> Node {
        unsafe { self.wots_pkgen_neon(sk_seed, layer, tree, keypair) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn wots_pkgen_neon(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        keypair: u32,
    ) -> Node {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let sk_v = vld1q_u32(sk_seed.as_ptr());
        let one_hash = vld1q_u32([0u32, 0, 0, 1].as_ptr());

        let m0_prf = vld1q_u32(
            crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_PRF, keypair).as_ptr(),
        );
        let m0_hash = vld1q_u32(
            crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, keypair).as_ptr(),
        );

        let mut ends = [[0u32; 4]; 36]; // 35 used, 36th dummy for 9*4 = 36

        // 9 batches of 4 chains = 36 (chain 35 is dummy, discarded)
        for batch in 0..9u32 {
            let c0 = batch * 4;
            let c1 = c0 + 1;
            let c2 = c0 + 2;
            let c3 = if c0 + 3 < 35 { c0 + 3 } else { 34 };

            let mut ch = [
                vld1q_u32([0u32, 0, c0, 0].as_ptr()),
                vld1q_u32([0u32, 0, c1, 0].as_ptr()),
                vld1q_u32([0u32, 0, c2, 0].as_ptr()),
                vld1q_u32([0u32, 0, c3, 0].as_ptr()),
            ];

            // Step 0: PRF for all 4 chains
            let (m1_0, m2_0) = pack_f_m1_m2(ch[0], sk_v, zero, pad_f);
            let (m1_1, m2_1) = pack_f_m1_m2(ch[1], sk_v, zero, pad_f);
            let (m1_2, m2_2) = pack_f_m1_m2(ch[2], sk_v, zero, pad_f);
            let (m1_3, m2_3) = pack_f_m1_m2(ch[3], sk_v, zero, pad_f);

            let mut state = sha256_compress_4way_trunc16(
                init_abcd,
                init_efgh,
                [m0_prf; 4],
                [m1_0, m1_1, m1_2, m1_3],
                [m2_0, m2_1, m2_2, m2_3],
                m3_f,
            );

            // Steps 0..15: 15 iterations of F, completely register-resident!
            for _step in 0..15u32 {
                let (m1_0, m2_0) = pack_f_m1_m2(ch[0], state[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch[1], state[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch[2], state[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch[3], state[3], zero, pad_f);

                state = sha256_compress_4way_trunc16(
                    init_abcd,
                    init_efgh,
                    [m0_hash; 4],
                    [m1_0, m1_1, m1_2, m1_3],
                    [m2_0, m2_1, m2_2, m2_3],
                    m3_f,
                );

                ch[0] = vaddq_u32(ch[0], one_hash);
                ch[1] = vaddq_u32(ch[1], one_hash);
                ch[2] = vaddq_u32(ch[2], one_hash);
                ch[3] = vaddq_u32(ch[3], one_hash);
            }

            vst1q_u32(ends[c0 as usize].as_mut_ptr(), state[0]);
            vst1q_u32(ends[c1 as usize].as_mut_ptr(), state[1]);
            vst1q_u32(ends[c2 as usize].as_mut_ptr(), state[2]);
            if c0 + 3 < 35 {
                vst1q_u32(ends[(c0 + 3) as usize].as_mut_ptr(), state[3]);
            }
        }

        // Compress the 35 chain ends with T_35
        self.hash_tl_nodes_neon(
            crate::params::adrs_c_bytes(layer, tree, crate::params::ADRS_WOTS_PK, keypair, 0, 0),
            &ends[..35],
        )
    }

    /// Computes 4 consecutive FORS leaves (`base_idx .. base_idx + 4`) in parallel registers.
    /// Also optionally returns the secret preimage if `target_idx` is among these 4!
    #[inline(always)]
    pub fn fors_4leaves(
        &self,
        sk_seed: Node,
        m0_prf: [u32; 4],
        m0_tree: [u32; 4],
        base_idx: u32,
        target_idx: u32,
        out_sk: &mut Option<Node>,
    ) -> [Node; 4] {
        unsafe {
            self.fors_4leaves_neon(sk_seed, m0_prf, m0_tree, base_idx, target_idx, out_sk)
        }
    }

    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn fors_4leaves_neon(
        &self,
        sk_seed: Node,
        m0_prf: [u32; 4],
        m0_tree: [u32; 4],
        base_idx: u32,
        target_idx: u32,
        out_sk: &mut Option<Node>,
    ) -> [Node; 4] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let sk_v = vld1q_u32(sk_seed.as_ptr());

        let ch = [
            vld1q_u32([0u32, 0, 0, base_idx].as_ptr()),
            vld1q_u32([0u32, 0, 0, base_idx + 1].as_ptr()),
            vld1q_u32([0u32, 0, 0, base_idx + 2].as_ptr()),
            vld1q_u32([0u32, 0, 0, base_idx + 3].as_ptr()),
        ];

        let (m1_0, m2_0) = pack_f_m1_m2(ch[0], sk_v, zero, pad_f);
        let (m1_1, m2_1) = pack_f_m1_m2(ch[1], sk_v, zero, pad_f);
        let (m1_2, m2_2) = pack_f_m1_m2(ch[2], sk_v, zero, pad_f);
        let (m1_3, m2_3) = pack_f_m1_m2(ch[3], sk_v, zero, pad_f);

        let m0_p = [vld1q_u32(m0_prf.as_ptr()); 4];
        let sks = sha256_compress_4way_trunc16(
            init_abcd,
            init_efgh,
            m0_p,
            [m1_0, m1_1, m1_2, m1_3],
            [m2_0, m2_1, m2_2, m2_3],
            m3_f,
        );

        if target_idx >= base_idx && target_idx < base_idx + 4 {
            let mut s = [0u32; 4];
            vst1q_u32(s.as_mut_ptr(), sks[(target_idx - base_idx) as usize]);
            *out_sk = Some(s);
        }

        let (m1_0, m2_0) = pack_f_m1_m2(ch[0], sks[0], zero, pad_f);
        let (m1_1, m2_1) = pack_f_m1_m2(ch[1], sks[1], zero, pad_f);
        let (m1_2, m2_2) = pack_f_m1_m2(ch[2], sks[2], zero, pad_f);
        let (m1_3, m2_3) = pack_f_m1_m2(ch[3], sks[3], zero, pad_f);

        let m0_t = [vld1q_u32(m0_tree.as_ptr()); 4];
        let leaves = sha256_compress_4way_trunc16(
            init_abcd,
            init_efgh,
            m0_t,
            [m1_0, m1_1, m1_2, m1_3],
            [m2_0, m2_1, m2_2, m2_3],
            m3_f,
        );

        let mut out = [[0u32; 4]; 4];
        for lane in 0..4 {
            vst1q_u32(out[lane].as_mut_ptr(), leaves[lane]);
        }
        out
    }

    /// Computes `T_l(PK.seed, ADRS, nodes)` starting from the precomputed midstate using ARMv8 SHA-256.
    pub fn hash_tl_nodes(&self, adrs_c: [u8; 22], nodes: &[Node]) -> Node {
        unsafe { self.hash_tl_nodes_neon(adrs_c, nodes) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn hash_tl_nodes_neon(&self, adrs_c: [u8; 22], nodes: &[Node]) -> Node {
        // Max size: 22 + 35*16 = 582 bytes -> 640 bytes (10 blocks)
        let mut buf = [0u8; 640];
        buf[..22].copy_from_slice(&adrs_c);
        let mut pos = 22usize;
        for node in nodes {
            buf[pos..pos + 16].copy_from_slice(&node_to_bytes(*node));
            pos += 16;
        }
        let total_bits: u64 = ((64 + pos) as u64) * 8;
        buf[pos] = 0x80;
        let blocks = (pos + 1 + 8).div_ceil(64);
        let end = blocks * 64;
        buf[end - 8..end].copy_from_slice(&total_bits.to_be_bytes());

        let mut abcd = vld1q_u32(self.abcd.as_ptr());
        let mut efgh = vld1q_u32(self.efgh.as_ptr());
        for b in 0..blocks {
            let p = buf.as_ptr().add(b * 64);
            let m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p)));
            let m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(16))));
            let m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(32))));
            let m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(48))));
            (abcd, efgh) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);
        }

        let mut out = [0u32; 4];
        vst1q_u32(out.as_mut_ptr(), abcd);
        out
    }
}


/// 4-way interleaved ARMv8 SHA-256 full compression (returns both `abcd` and `efgh` for multi-block `T_l`).
#[inline]
#[target_feature(enable = "sha2")]
pub unsafe fn sha256_compress_4way_full(
    init_abcd: [uint32x4_t; 4],
    init_efgh: [uint32x4_t; 4],
    mut m0: [uint32x4_t; 4],
    mut m1: [uint32x4_t; 4],
    mut m2: [uint32x4_t; 4],
    mut m3: [uint32x4_t; 4],
) -> ([uint32x4_t; 4], [uint32x4_t; 4]) {
    let mut abcd = init_abcd;
    let mut efgh = init_efgh;
    let k = SHA256_K.as_ptr();

    macro_rules! s4_sched {
        ($i:expr, $a:ident, $b:ident, $c:ident, $d:ident) => {{
            let kv = vld1q_u32(k.add($i));
            let t0 = vaddq_u32($a[0], kv);
            let t1 = vaddq_u32($a[1], kv);
            let t2 = vaddq_u32($a[2], kv);
            let t3 = vaddq_u32($a[3], kv);
            let o0 = abcd[0]; let o1 = abcd[1]; let o2 = abcd[2]; let o3 = abcd[3];
            abcd[0] = vsha256hq_u32(abcd[0], efgh[0], t0);
            abcd[1] = vsha256hq_u32(abcd[1], efgh[1], t1);
            abcd[2] = vsha256hq_u32(abcd[2], efgh[2], t2);
            abcd[3] = vsha256hq_u32(abcd[3], efgh[3], t3);
            efgh[0] = vsha256h2q_u32(efgh[0], o0, t0);
            efgh[1] = vsha256h2q_u32(efgh[1], o1, t1);
            efgh[2] = vsha256h2q_u32(efgh[2], o2, t2);
            efgh[3] = vsha256h2q_u32(efgh[3], o3, t3);
            $a[0] = vsha256su0q_u32($a[0], $b[0]);
            $a[1] = vsha256su0q_u32($a[1], $b[1]);
            $a[2] = vsha256su0q_u32($a[2], $b[2]);
            $a[3] = vsha256su0q_u32($a[3], $b[3]);
            $a[0] = vsha256su1q_u32($a[0], $c[0], $d[0]);
            $a[1] = vsha256su1q_u32($a[1], $c[1], $d[1]);
            $a[2] = vsha256su1q_u32($a[2], $c[2], $d[2]);
            $a[3] = vsha256su1q_u32($a[3], $c[3], $d[3]);
        }};
    }
    macro_rules! s4_nosched {
        ($i:expr, $a:ident) => {{
            let kv = vld1q_u32(k.add($i));
            let t0 = vaddq_u32($a[0], kv);
            let t1 = vaddq_u32($a[1], kv);
            let t2 = vaddq_u32($a[2], kv);
            let t3 = vaddq_u32($a[3], kv);
            let o0 = abcd[0]; let o1 = abcd[1]; let o2 = abcd[2]; let o3 = abcd[3];
            abcd[0] = vsha256hq_u32(abcd[0], efgh[0], t0);
            abcd[1] = vsha256hq_u32(abcd[1], efgh[1], t1);
            abcd[2] = vsha256hq_u32(abcd[2], efgh[2], t2);
            abcd[3] = vsha256hq_u32(abcd[3], efgh[3], t3);
            efgh[0] = vsha256h2q_u32(efgh[0], o0, t0);
            efgh[1] = vsha256h2q_u32(efgh[1], o1, t1);
            efgh[2] = vsha256h2q_u32(efgh[2], o2, t2);
            efgh[3] = vsha256h2q_u32(efgh[3], o3, t3);
        }};
    }

    s4_sched!(0, m0, m1, m2, m3);
    s4_sched!(4, m1, m2, m3, m0);
    s4_sched!(8, m2, m3, m0, m1);
    s4_sched!(12, m3, m0, m1, m2);
    s4_sched!(16, m0, m1, m2, m3);
    s4_sched!(20, m1, m2, m3, m0);
    s4_sched!(24, m2, m3, m0, m1);
    s4_sched!(28, m3, m0, m1, m2);
    s4_sched!(32, m0, m1, m2, m3);
    s4_sched!(36, m1, m2, m3, m0);
    s4_sched!(40, m2, m3, m0, m1);
    s4_sched!(44, m3, m0, m1, m2);
    s4_nosched!(48, m0);
    s4_nosched!(52, m1);
    s4_nosched!(56, m2);
    s4_nosched!(60, m3);

    (
        [
            vaddq_u32(abcd[0], init_abcd[0]),
            vaddq_u32(abcd[1], init_abcd[1]),
            vaddq_u32(abcd[2], init_abcd[2]),
            vaddq_u32(abcd[3], init_abcd[3]),
        ],
        [
            vaddq_u32(efgh[0], init_efgh[0]),
            vaddq_u32(efgh[1], init_efgh[1]),
            vaddq_u32(efgh[2], init_efgh[2]),
            vaddq_u32(efgh[3], init_efgh[3]),
        ],
    )
}

impl Sha256Midstate {
    /// Computes 4 consecutive WOTS+ public keys (`base_leaf .. base_leaf + 4`) simultaneously!
    /// Zero wasted lanes (35/35 chains) AND 4-way interleaved `T_35` compression!
    #[inline(always)]
    pub fn wots_pkgen_4leaves(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
    ) -> [Node; 4] {
        unsafe { self.wots_pkgen_4leaves_neon(sk_seed, layer, tree, base_leaf) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn wots_pkgen_4leaves_neon(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
    ) -> [Node; 4] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let sk_v = vld1q_u32(sk_seed.as_ptr());
        let one_hash = vld1q_u32([0u32, 0, 0, 1].as_ptr());

        let m0_prf = [
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_PRF, base_leaf).as_ptr()),
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_PRF, base_leaf + 1).as_ptr()),
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_PRF, base_leaf + 2).as_ptr()),
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_PRF, base_leaf + 3).as_ptr()),
        ];
        let m0_hash = [
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, base_leaf).as_ptr()),
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, base_leaf + 1).as_ptr()),
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, base_leaf + 2).as_ptr()),
            vld1q_u32(crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, base_leaf + 3).as_ptr()),
        ];

        // 4 buffers of 640 bytes (10 SHA-256 blocks each) for T_35
        let mut bufs = [[0u8; 640]; 4];
        for lane in 0..4 {
            let adrs = crate::params::adrs_c_bytes(
                layer,
                tree,
                crate::params::ADRS_WOTS_PK,
                base_leaf + lane as u32,
                0,
                0,
            );
            bufs[lane][..22].copy_from_slice(&adrs);
            bufs[lane][582] = 0x80;
            // total_bits = (64 + 22 + 35*16)*8 = 5168 = 0x1430
            bufs[lane][632..640].copy_from_slice(&5168u64.to_be_bytes());
        }

        // Exact 35 chains across all 4 leaves simultaneously -> ZERO wasted lanes!
        for c in 0..35u32 {
            let mut ch = vld1q_u32([0u32, 0, c, 0].as_ptr());
            let (m1_p, m2_p) = pack_f_m1_m2(ch, sk_v, zero, pad_f);
            let mut state = sha256_compress_4way_trunc16(
                init_abcd,
                init_efgh,
                m0_prf,
                [m1_p; 4],
                [m2_p; 4],
                m3_f,
            );

            for _step in 0..15u32 {
                let (m1_0, m2_0) = pack_f_m1_m2(ch, state[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch, state[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch, state[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch, state[3], zero, pad_f);

                state = sha256_compress_4way_trunc16(
                    init_abcd,
                    init_efgh,
                    m0_hash,
                    [m1_0, m1_1, m1_2, m1_3],
                    [m2_0, m2_1, m2_2, m2_3],
                    m3_f,
                );
                ch = vaddq_u32(ch, one_hash);
            }

            let off = 22 + (c as usize) * 16;
            for lane in 0..4 {
                let be = vrev32q_u8(vreinterpretq_u8_u32(state[lane]));
                vst1q_u8(bufs[lane].as_mut_ptr().add(off), be);
            }
        }

        // 4-way interleaved T_35 across all 10 blocks!
        let mut abcd = [init_abcd; 4];
        let mut efgh = [init_efgh; 4];
        for b in 0..10usize {
            let off = b * 64;
            let mut m0 = [zero; 4];
            let mut m1 = [zero; 4];
            let mut m2 = [zero; 4];
            let mut m3 = [zero; 4];
            for lane in 0..4 {
                let p = bufs[lane].as_ptr().add(off);
                m0[lane] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p)));
                m1[lane] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(16))));
                m2[lane] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(32))));
                m3[lane] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(48))));
            }
            (abcd, efgh) = sha256_compress_4way_full(abcd, efgh, m0, m1, m2, m3);
        }

        let mut out = [[0u32; 4]; 4];
        for lane in 0..4 {
            vst1q_u32(out[lane].as_mut_ptr(), abcd[lane]);
        }
        out
    }
}

}
#[cfg(target_arch = "aarch64")]
pub use aarch64_backend::*;

#[cfg(not(target_arch = "aarch64"))]
mod portable {
    use super::{Node, SHA256_IV, Sha256Midstate, node_to_bytes};

    #[inline(always)]
    fn compress_block(state: &mut [u32; 8], words: [u32; 16]) {
        let mut block = [0u8; 64];
        for i in 0..16 {
            block[i * 4..i * 4 + 4].copy_from_slice(&words[i].to_be_bytes());
        }
        sha2::compress256(state, &[block.into()]);
    }

    #[inline(always)]
    fn adrs_m0_portable(layer: u8, tree: u64, adrs_type: u8, keypair: u32) -> [u32; 4] {
        let w0 = ((layer as u32) << 24) | ((tree >> 40) as u32);
        let w1 = (tree >> 8) as u32;
        let w2 = (((tree & 0xFF) as u32) << 24) | ((adrs_type as u32) << 16) | (keypair >> 16);
        let w3 = (keypair & 0xFFFF) << 16;
        [w0, w1, w2, w3]
    }

    impl Sha256Midstate {
        pub fn from_pk_seed(pk_seed: &[u8; 16]) -> Self {
            let mut st = SHA256_IV;
            let mut block = [0u8; 64];
            block[..16].copy_from_slice(pk_seed);
            sha2::compress256(&mut st, &[block.into()]);
            Self {
                abcd: [st[0], st[1], st[2], st[3]],
                efgh: [st[4], st[5], st[6], st[7]],
            }
        }

        #[inline(always)]
        fn state(&self) -> [u32; 8] {
            [
                self.abcd[0], self.abcd[1], self.abcd[2], self.abcd[3],
                self.efgh[0], self.efgh[1], self.efgh[2], self.efgh[3],
            ]
        }

        pub fn hash_f(&self, m0: [u32; 4], word6: u32, word7: u32, input: Node) -> Node {
            let mut st = self.state();
            let w = [
                m0[0], m0[1], m0[2], m0[3] | (word6 >> 16),
                (word6 << 16) | (word7 >> 16),
                (word7 << 16) | (input[0] >> 16),
                (input[0] << 16) | (input[1] >> 16),
                (input[1] << 16) | (input[2] >> 16),
                (input[2] << 16) | (input[3] >> 16),
                (input[3] << 16) | 0x8000,
                0, 0, 0, 0, 0, 816,
            ];
            compress_block(&mut st, w);
            [st[0], st[1], st[2], st[3]]
        }

        pub fn hash_h(&self, m0: [u32; 4], height: u32, tree_idx: u32, left: Node, right: Node) -> Node {
            let mut st = self.state();
            let w = [
                m0[0], m0[1], m0[2], m0[3] | (height >> 16),
                (height << 16) | (tree_idx >> 16),
                (tree_idx << 16) | (left[0] >> 16),
                (left[0] << 16) | (left[1] >> 16),
                (left[1] << 16) | (left[2] >> 16),
                (left[2] << 16) | (left[3] >> 16),
                (left[3] << 16) | (right[0] >> 16),
                (right[0] << 16) | (right[1] >> 16),
                (right[1] << 16) | (right[2] >> 16),
                (right[2] << 16) | (right[3] >> 16),
                (right[3] << 16) | 0x8000,
                0, 944,
            ];
            compress_block(&mut st, w);
            [st[0], st[1], st[2], st[3]]
        }

        pub fn hash_h_4way(&self, m0: [u32; 4], height: u32, base_idx: u32, pairs: &[Node]) -> [Node; 4] {
            [
                self.hash_h(m0, height, base_idx, pairs[0], pairs[1]),
                self.hash_h(m0, height, base_idx + 1, pairs[2], pairs[3]),
                self.hash_h(m0, height, base_idx + 2, pairs[4], pairs[5]),
                self.hash_h(m0, height, base_idx + 3, pairs[6], pairs[7]),
            ]
        }

        pub fn wots_pkgen(&self, sk_seed: Node, layer: u8, tree: u64, keypair: u32) -> Node {
            let m0_prf = adrs_m0_portable(layer, tree, 5, keypair);
            let m0_hash = adrs_m0_portable(layer, tree, 0, keypair);
            let mut ends = [[0u32; 4]; 35];
            for c in 0..35u32 {
                let mut v = self.hash_f(m0_prf, c, 0, sk_seed);
                for s in 0..15u32 {
                    v = self.hash_f(m0_hash, c, s, v);
                }
                ends[c as usize] = v;
            }
            let mut adrs_c = [0u8; 22];
            adrs_c[0] = layer;
            adrs_c[1..9].copy_from_slice(&tree.to_be_bytes());
            adrs_c[9] = 1;
            adrs_c[10..14].copy_from_slice(&keypair.to_be_bytes());
            self.hash_tl_nodes(adrs_c, &ends)
        }

        pub fn wots_pkgen_4leaves(&self, sk_seed: Node, layer: u8, tree: u64, base_kp: u32) -> [Node; 4] {
            [
                self.wots_pkgen(sk_seed, layer, tree, base_kp),
                self.wots_pkgen(sk_seed, layer, tree, base_kp + 1),
                self.wots_pkgen(sk_seed, layer, tree, base_kp + 2),
                self.wots_pkgen(sk_seed, layer, tree, base_kp + 3),
            ]
        }

        pub fn fors_4leaves(
            &self,
            sk_seed: Node,
            m0_prf: [u32; 4],
            m0_tree: [u32; 4],
            base_idx: u32,
            target_idx: u32,
            out_target_sk: &mut Option<Node>,
        ) -> [Node; 4] {
            let mut out = [[0u32; 4]; 4];
            for i in 0..4u32 {
                let idx = base_idx + i;
                let sk = self.hash_f(m0_prf, 0, idx, sk_seed);
                if idx == target_idx {
                    *out_target_sk = Some(sk);
                }
                out[i as usize] = self.hash_f(m0_tree, 0, idx, sk);
            }
            out
        }

        pub fn hash_tl_nodes(&self, adrs_c: [u8; 22], nodes: &[Node]) -> Node {
            let mut buf = [0u8; 640];
            buf[..22].copy_from_slice(&adrs_c);
            let mut pos = 22usize;
            for node in nodes {
                buf[pos..pos + 16].copy_from_slice(&node_to_bytes(*node));
                pos += 16;
            }
            let total_bits: u64 = ((64 + pos) as u64) * 8;
            buf[pos] = 0x80;
            let blocks = (pos + 1 + 8).div_ceil(64);
            let end = blocks * 64;
            buf[end - 8..end].copy_from_slice(&total_bits.to_be_bytes());
            let mut st = self.state();
            for b in 0..blocks {
                let mut blk = [0u8; 64];
                blk.copy_from_slice(&buf[b * 64..(b + 1) * 64]);
                sha2::compress256(&mut st, &[blk.into()]);
            }
            [st[0], st[1], st[2], st[3]]
        }
    }
}

/// FIPS 205 `PRF_msg(SK.prf, opt_rand, M') = Trunc_16(HMAC-SHA-256(SK.prf, opt_rand || M'))`.
pub fn prf_msg(sk_prf: &[u8; 16], opt_rand: &[u8; 16], ctx: &[u8], msg: &[u8]) -> [u8; 16] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..16 {
        ipad[i] ^= sk_prf[i];
        opad[i] ^= sk_prf[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(opt_rand);
    inner.update([0u8, ctx.len() as u8]);
    inner.update(ctx);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let full = outer.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

/// FIPS 205 `H_msg(R, PK.seed, PK.root, M') = MGF1-SHA-256(R || PK.seed || SHA-256(R || PK.seed || PK.root || M'), M)`.
pub fn h_msg<const M: usize>(
    r: &[u8; 16],
    pk_seed: &[u8; 16],
    pk_root: &[u8; 16],
    ctx: &[u8],
    msg: &[u8],
) -> [u8; M] {
    let mut h = Sha256::new();
    h.update(r);
    h.update(pk_seed);
    h.update(pk_root);
    h.update([0u8, ctx.len() as u8]);
    h.update(ctx);
    h.update(msg);
    let d1 = h.finalize();

    let mut out = [0u8; M];
    let mut off = 0usize;
    let mut ctr = 0u32;
    while off < M {
        let mut mgf = Sha256::new();
        mgf.update(r);
        mgf.update(pk_seed);
        mgf.update(d1);
        mgf.update(ctr.to_be_bytes());
        let block = mgf.finalize();
        let take = (M - off).min(32);
        out[off..off + take].copy_from_slice(&block[..take]);
        off += take;
        ctr += 1;
    }
    out
}

