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
    let k = core::hint::black_box(SHA256_K.as_ptr());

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

/// Precomputed quad-round-0 state stored in L1-hot scalars so `sha256_compress_4way_r4_trunc16`
/// keeps <= 29 live NEON registers with zero inner-loop stack spills.
#[repr(align(16))]
pub struct Sha256R4State {
    pub abcd: [[u32; 4]; 4],
    pub efgh: [[u32; 4]; 4],
    pub m0: [[u32; 4]; 4],
}

/// Precomputes the SHA-256 state after quad-round 0 (rounds 0..4) for 4 constant `m0` vectors.
#[inline]
#[target_feature(enable = "sha2")]
pub unsafe fn sha256_precompute_r4(
    init_abcd: uint32x4_t,
    init_efgh: uint32x4_t,
    m0: [uint32x4_t; 4],
) -> Sha256R4State {
    let k0 = vld1q_u32(SHA256_K.as_ptr());
    let mut out = Sha256R4State {
        abcd: [[0; 4]; 4],
        efgh: [[0; 4]; 4],
        m0: [[0; 4]; 4],
    };
    for l in 0..4 {
        let t = vaddq_u32(m0[l], k0);
        let a = vsha256hq_u32(init_abcd, init_efgh, t);
        let e = vsha256h2q_u32(init_efgh, init_abcd, t);
        vst1q_u32(out.abcd[l].as_mut_ptr(), a);
        vst1q_u32(out.efgh[l].as_mut_ptr(), e);
        vst1q_u32(out.m0[l].as_mut_ptr(), m0[l]);
    }
    out
}

/// Guaranteed-inline 60-round 4-way interleaved ARMv8 SHA-256 compression macro starting from
/// L1-resident `Sha256R4State`. Eliminates all function-call ABI spills on stable Rust!
macro_rules! sha256_4way_r4_inline {
    ($init_abcd_ptr:expr, $r4:expr, $m1_in:expr, $m2_in:expr, $m3_in:expr) => {{
        let r4_ref: &Sha256R4State = $r4;
        let k = core::hint::black_box(SHA256_K.as_ptr());

        let mut abcd = [
            vld1q_u32(r4_ref.abcd[0].as_ptr()),
            vld1q_u32(r4_ref.abcd[1].as_ptr()),
            vld1q_u32(r4_ref.abcd[2].as_ptr()),
            vld1q_u32(r4_ref.abcd[3].as_ptr()),
        ];
        let mut efgh = [
            vld1q_u32(r4_ref.efgh[0].as_ptr()),
            vld1q_u32(r4_ref.efgh[1].as_ptr()),
            vld1q_u32(r4_ref.efgh[2].as_ptr()),
            vld1q_u32(r4_ref.efgh[3].as_ptr()),
        ];
        let mut m0 = [
            vld1q_u32(r4_ref.m0[0].as_ptr()),
            vld1q_u32(r4_ref.m0[1].as_ptr()),
            vld1q_u32(r4_ref.m0[2].as_ptr()),
            vld1q_u32(r4_ref.m0[3].as_ptr()),
        ];
        let mut m1 = $m1_in;
        let mut m2 = $m2_in;
        let mut m3 = $m3_in;

        m0[0] = vsha256su0q_u32(m0[0], m1[0]);
        m0[1] = vsha256su0q_u32(m0[1], m1[1]);
        m0[2] = vsha256su0q_u32(m0[2], m1[2]);
        m0[3] = vsha256su0q_u32(m0[3], m1[3]);
        m0[0] = vsha256su1q_u32(m0[0], m2[0], m3[0]);
        m0[1] = vsha256su1q_u32(m0[1], m2[1], m3[1]);
        m0[2] = vsha256su1q_u32(m0[2], m2[2], m3[2]);
        m0[3] = vsha256su1q_u32(m0[3], m2[3], m3[3]);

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

        let init_abcd = vld1q_u32($init_abcd_ptr);
        [
            vaddq_u32(abcd[0], init_abcd),
            vaddq_u32(abcd[1], init_abcd),
            vaddq_u32(abcd[2], init_abcd),
            vaddq_u32(abcd[3], init_abcd),
        ]
    }};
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

    /// 4-way interleaved `F` / `PRF` with independent `(word6, word7, input)` per lane.
    #[inline(always)]
    pub fn hash_f_4way_var(
        &self,
        m0: [u32; 4],
        word6: [u32; 4],
        word7: [u32; 4],
        inputs: [Node; 4],
    ) -> [Node; 4] {
        unsafe { self.hash_f_4way_var_neon(m0, word6, word7, inputs) }
    }

    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn hash_f_4way_var_neon(
        &self,
        m0: [u32; 4],
        word6: [u32; 4],
        word7: [u32; 4],
        inputs: [Node; 4],
    ) -> [Node; 4] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let m0_v = vld1q_u32(m0.as_ptr());

        let mut m1 = [zero; 4];
        let mut m2 = [zero; 4];
        for lane in 0..4 {
            let ch = vld1q_u32([0u32, 0, word6[lane], word7[lane]].as_ptr());
            let inp = vld1q_u32(inputs[lane].as_ptr());
            let (a, b) = pack_f_m1_m2(ch, inp, zero, pad_f);
            m1[lane] = a;
            m2[lane] = b;
        }

        let res = sha256_compress_4way_trunc16(init_abcd, init_efgh, [m0_v; 4], m1, m2, m3_f);
        let mut out = [[0u32; 4]; 4];
        for lane in 0..4 {
            vst1q_u32(out[lane].as_mut_ptr(), res[lane]);
        }
        out
    }

    /// 4-way interleaved `H` with arbitrary `(tree_idx, left, right)` per lane (for FORS verify).
    #[inline(always)]
    pub fn hash_h_4way_var(
        &self,
        m0: [u32; 4],
        height: u32,
        tree_idx: [u32; 4],
        lefts: [Node; 4],
        rights: [Node; 4],
    ) -> [Node; 4] {
        unsafe { self.hash_h_4way_var_neon(m0, height, tree_idx, lefts, rights) }
    }

    #[inline]
    #[target_feature(enable = "sha2")]
    unsafe fn hash_h_4way_var_neon(
        &self,
        m0: [u32; 4],
        height: u32,
        tree_idx: [u32; 4],
        lefts: [Node; 4],
        rights: [Node; 4],
    ) -> [Node; 4] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_h = vld1q_u32([0x8000_0000u32, 0, 944 << 16, 0].as_ptr());
        let m0_v = vld1q_u32(m0.as_ptr());

        let mut m1 = [zero; 4];
        let mut m2 = [zero; 4];
        let mut m3 = [zero; 4];
        for lane in 0..4 {
            let ch = vld1q_u32([0u32, 0, height, tree_idx[lane]].as_ptr());
            let l_v = vld1q_u32(lefts[lane].as_ptr());
            let r_v = vld1q_u32(rights[lane].as_ptr());
            let (a, b, c) = pack_h_m1_m2_m3(ch, l_v, r_v, zero, pad_h);
            m1[lane] = a;
            m2[lane] = b;
            m3[lane] = c;
        }

        let res = sha256_compress_4way_trunc16(init_abcd, init_efgh, [m0_v; 4], m1, m2, m3);
        let mut out = [[0u32; 4]; 4];
        for lane in 0..4 {
            vst1q_u32(out[lane].as_mut_ptr(), res[lane]);
        }
        out
    }

    /// Register-resident LPT 4-way WOTS+ verification (`wots_pkFromSig`).
    #[inline(always)]
    pub fn wots_pk_from_sig_fast(
        &self,
        sig: &[Node; 35],
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> Node {
        unsafe { self.wots_pk_from_sig_neon(sig, lens, layer, tree, leaf) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn wots_pk_from_sig_neon(
        &self,
        sig: &[Node; 35],
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> Node {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let one_hash = vld1q_u32([0u32, 0, 0, 1].as_ptr());
        let m0_hash = [vld1q_u32(
            crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, leaf).as_ptr(),
        ); 4];
        let hash_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_hash);
        let init_abcd_ptr = self.abcd.as_ptr();

        let mut ends = *sig;
        let mut order = [0u8; 35];
        let mut total = 0usize;
        for rem in (1u8..=15).rev() {
            let target_len = 15 - rem;
            for c in 0..35usize {
                if lens[c] == target_len {
                    order[total] = c as u8;
                    total += 1;
                }
            }
        }

        let mut state = [zero; 4];
        let mut ch = [zero; 4];
        let mut lane_c = [0usize; 4];
        let mut lane_rem = [0u8; 4];
        let mut next = 0usize;

        for l in 0..4 {
            if next < total {
                let c = order[next] as usize;
                next += 1;
                lane_c[l] = c;
                lane_rem[l] = 15 - lens[c];
                state[l] = vld1q_u32(sig[c].as_ptr());
                ch[l] = vld1q_u32([0u32, 0, c as u32, lens[c] as u32].as_ptr());
            }
        }

        loop {
            let mut active = 0usize;
            let mut min_rem = 255u8;
            let mut last_active = 0usize;
            for l in 0..4 {
                if lane_rem[l] > 0 {
                    active += 1;
                    last_active = l;
                    if lane_rem[l] < min_rem {
                        min_rem = lane_rem[l];
                    }
                }
            }
            if active == 0 {
                break;
            }
            if active == 1 {
                let l = last_active;
                let mut st = state[l];
                let mut c_v = ch[l];
                for _ in 0..lane_rem[l] {
                    let (m1, m2) = pack_f_m1_m2(c_v, st, zero, pad_f);
                    let (out_v, _) =
                        sha256_compress_1way(init_abcd, init_efgh, m0_hash[0], m1, m2, m3_f[0]);
                    st = out_v;
                    c_v = vaddq_u32(c_v, one_hash);
                }
                vst1q_u32(ends[lane_c[l]].as_mut_ptr(), st);
                break;
            }

            for _ in 0..min_rem {
                let (m1_0, m2_0) = pack_f_m1_m2(ch[0], state[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch[1], state[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch[2], state[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch[3], state[3], zero, pad_f);
                state = sha256_4way_r4_inline!(
                    init_abcd_ptr,
                    &hash_r4,
                    [m1_0, m1_1, m1_2, m1_3],
                    [m2_0, m2_1, m2_2, m2_3],
                    m3_f
                );
                ch[0] = vaddq_u32(ch[0], one_hash);
                ch[1] = vaddq_u32(ch[1], one_hash);
                ch[2] = vaddq_u32(ch[2], one_hash);
                ch[3] = vaddq_u32(ch[3], one_hash);
            }

            for l in 0..4 {
                if lane_rem[l] > 0 {
                    lane_rem[l] -= min_rem;
                    if lane_rem[l] == 0 {
                        vst1q_u32(ends[lane_c[l]].as_mut_ptr(), state[l]);
                        if next < total {
                            let c = order[next] as usize;
                            next += 1;
                            lane_c[l] = c;
                            lane_rem[l] = 15 - lens[c];
                            state[l] = vld1q_u32(sig[c].as_ptr());
                            ch[l] = vld1q_u32([0u32, 0, c as u32, lens[c] as u32].as_ptr());
                        }
                    }
                }
            }
        }

        self.hash_tl_nodes_neon(
            crate::params::adrs_c_bytes(layer, tree, crate::params::ADRS_WOTS_PK, leaf, 0, 0),
            &ends,
        )
    }

    /// Register-resident LPT 4-way WOTS+ signing (`wots_sign`).
    #[inline(always)]
    pub fn wots_sign_fast(
        &self,
        sk_seed: Node,
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> [Node; 35] {
        unsafe { self.wots_sign_neon(sk_seed, lens, layer, tree, leaf) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn wots_sign_neon(
        &self,
        sk_seed: Node,
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> [Node; 35] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let one_hash = vld1q_u32([0u32, 0, 0, 1].as_ptr());
        let sk_v = vld1q_u32(sk_seed.as_ptr());
        let m0_prf = [vld1q_u32(
            crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_PRF, leaf).as_ptr(),
        ); 4];
        let m0_hash = [vld1q_u32(
            crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, leaf).as_ptr(),
        ); 4];

        let mut sig = [[0u32; 4]; 35];
        for batch in 0..9u32 {
            let c0 = batch * 4;
            let c1 = c0 + 1;
            let c2 = c0 + 2;
            let c3 = if c0 + 3 < 35 { c0 + 3 } else { 34 };
            let (m1_0, m2_0) = pack_f_m1_m2(vld1q_u32([0, 0, c0, 0].as_ptr()), sk_v, zero, pad_f);
            let (m1_1, m2_1) = pack_f_m1_m2(vld1q_u32([0, 0, c1, 0].as_ptr()), sk_v, zero, pad_f);
            let (m1_2, m2_2) = pack_f_m1_m2(vld1q_u32([0, 0, c2, 0].as_ptr()), sk_v, zero, pad_f);
            let (m1_3, m2_3) = pack_f_m1_m2(vld1q_u32([0, 0, c3, 0].as_ptr()), sk_v, zero, pad_f);
            let prf_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_prf);
            let init_abcd_ptr = self.abcd.as_ptr();
            let out = sha256_4way_r4_inline!(
                init_abcd_ptr,
                &prf_r4,
                [m1_0, m1_1, m1_2, m1_3],
                [m2_0, m2_1, m2_2, m2_3],
                m3_f
            );
            vst1q_u32(sig[c0 as usize].as_mut_ptr(), out[0]);
            vst1q_u32(sig[c1 as usize].as_mut_ptr(), out[1]);
            vst1q_u32(sig[c2 as usize].as_mut_ptr(), out[2]);
            if c0 + 3 < 35 {
                vst1q_u32(sig[(c0 + 3) as usize].as_mut_ptr(), out[3]);
            }
        }
        let hash_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_hash);
        let init_abcd_ptr = self.abcd.as_ptr();

        let mut order = [0u8; 35];
        let mut total = 0usize;
        for rem in (1u8..=15).rev() {
            for c in 0..35usize {
                if lens[c] == rem {
                    order[total] = c as u8;
                    total += 1;
                }
            }
        }

        let mut state = [zero; 4];
        let mut ch = [zero; 4];
        let mut lane_c = [0usize; 4];
        let mut lane_rem = [0u8; 4];
        let mut next = 0usize;

        for l in 0..4 {
            if next < total {
                let c = order[next] as usize;
                next += 1;
                lane_c[l] = c;
                lane_rem[l] = lens[c];
                state[l] = vld1q_u32(sig[c].as_ptr());
                ch[l] = vld1q_u32([0u32, 0, c as u32, 0].as_ptr());
            }
        }

        loop {
            let mut active = 0usize;
            let mut min_rem = 255u8;
            let mut last_active = 0usize;
            for l in 0..4 {
                if lane_rem[l] > 0 {
                    active += 1;
                    last_active = l;
                    if lane_rem[l] < min_rem {
                        min_rem = lane_rem[l];
                    }
                }
            }
            if active == 0 {
                break;
            }
            if active == 1 {
                let l = last_active;
                let mut st = state[l];
                let mut c_v = ch[l];
                for _ in 0..lane_rem[l] {
                    let (m1, m2) = pack_f_m1_m2(c_v, st, zero, pad_f);
                    let (out_v, _) =
                        sha256_compress_1way(init_abcd, init_efgh, m0_hash[0], m1, m2, m3_f[0]);
                    st = out_v;
                    c_v = vaddq_u32(c_v, one_hash);
                }
                vst1q_u32(sig[lane_c[l]].as_mut_ptr(), st);
                break;
            }

            for _ in 0..min_rem {
                let (m1_0, m2_0) = pack_f_m1_m2(ch[0], state[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch[1], state[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch[2], state[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch[3], state[3], zero, pad_f);
                state = sha256_4way_r4_inline!(
                    init_abcd_ptr,
                    &hash_r4,
                    [m1_0, m1_1, m1_2, m1_3],
                    [m2_0, m2_1, m2_2, m2_3],
                    m3_f
                );
                ch[0] = vaddq_u32(ch[0], one_hash);
                ch[1] = vaddq_u32(ch[1], one_hash);
                ch[2] = vaddq_u32(ch[2], one_hash);
                ch[3] = vaddq_u32(ch[3], one_hash);
            }

            for l in 0..4 {
                if lane_rem[l] > 0 {
                    lane_rem[l] -= min_rem;
                    if lane_rem[l] == 0 {
                        vst1q_u32(sig[lane_c[l]].as_mut_ptr(), state[l]);
                        if next < total {
                            let c = order[next] as usize;
                            next += 1;
                            lane_c[l] = c;
                            lane_rem[l] = lens[c];
                            state[l] = vld1q_u32(sig[c].as_ptr());
                            ch[l] = vld1q_u32([0u32, 0, c as u32, 0].as_ptr());
                        }
                    }
                }
            }
        }

        sig
    }

    /// Register-resident 4-way FORS auth-path verification across 4 trees simultaneously.
    #[inline(always)]
    pub fn fors_verify_4trees_fast(
        &self,
        m0_fors: [u32; 4],
        height: usize,
        mut idxs: [u32; 4],
        sks: [Node; 4],
        sig: &[u8],
        base_pos: [usize; 4],
    ) -> [Node; 4] {
        unsafe { self.fors_verify_4trees_neon(m0_fors, height, &mut idxs, sks, sig, base_pos) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn fors_verify_4trees_neon(
        &self,
        m0_fors: [u32; 4],
        height: usize,
        idxs: &mut [u32; 4],
        sks: [Node; 4],
        sig: &[u8],
        base_pos: [usize; 4],
    ) -> [Node; 4] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let pad_h = vld1q_u32([0x8000_0000u32, 0, 944 << 16, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let m0 = [vld1q_u32(m0_fors.as_ptr()); 4];

        let mut m1 = [zero; 4];
        let mut m2 = [zero; 4];
        for l in 0..4 {
            let ch = vld1q_u32([0, 0, 0, idxs[l]].as_ptr());
            let sk = vld1q_u32(sks[l].as_ptr());
            let (a, b) = pack_f_m1_m2(ch, sk, zero, pad_f);
            m1[l] = a;
            m2[l] = b;
        }
        let mut nodes = sha256_compress_4way_trunc16(init_abcd, init_efgh, m0, m1, m2, m3_f);

        let mut m3 = [zero; 4];
        for h in 1..=height {
            for l in 0..4 {
                let a_off = base_pos[l] + h * 16;
                let auth_arr = bytes_to_node(sig[a_off..a_off + 16].try_into().unwrap());
                let auth = vld1q_u32(auth_arr.as_ptr());
                let is_right = (idxs[l] & 1) == 1;
                idxs[l] >>= 1;
                let ch = vld1q_u32([0, 0, h as u32, idxs[l]].as_ptr());
                let (lv, rv) = if is_right { (auth, nodes[l]) } else { (nodes[l], auth) };
                let (a, b, c) = pack_h_m1_m2_m3(ch, lv, rv, zero, pad_h);
                m1[l] = a;
                m2[l] = b;
                m3[l] = c;
            }
            nodes = sha256_compress_4way_trunc16(init_abcd, init_efgh, m0, m1, m2, m3);
        }

        let mut out = [[0u32; 4]; 4];
        for l in 0..4 {
            vst1q_u32(out[l].as_mut_ptr(), nodes[l]);
        }
        out
    }

    /// Precomputes all 16 WOTS+ chain step values (`table[c][step]` for `c in 0..35, step in 0..16`)
    /// for one signing leaf `(layer, tree, leaf)` using 4-way register-resident HW SHA-256.
    #[inline(always)]
    pub fn wots_chain_table(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> [[Node; 16]; 35] {
        unsafe { self.wots_chain_table_neon(sk_seed, layer, tree, leaf) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn wots_chain_table_neon(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> [[Node; 16]; 35] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let sk_v = vld1q_u32(sk_seed.as_ptr());
        let one_hash = vld1q_u32([0u32, 0, 0, 1].as_ptr());

        let m0_prf = [vld1q_u32(
            crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_PRF, leaf).as_ptr(),
        ); 4];
        let m0_hash = [vld1q_u32(
            crate::params::adrs_m0(layer, tree, crate::params::ADRS_WOTS_HASH, leaf).as_ptr(),
        ); 4];
        let hash_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_hash);
        let init_abcd_ptr = self.abcd.as_ptr();

        let mut table = [[[0u32; 4]; 16]; 35];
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

            let (m1_0, m2_0) = pack_f_m1_m2(ch[0], sk_v, zero, pad_f);
            let (m1_1, m2_1) = pack_f_m1_m2(ch[1], sk_v, zero, pad_f);
            let (m1_2, m2_2) = pack_f_m1_m2(ch[2], sk_v, zero, pad_f);
            let (m1_3, m2_3) = pack_f_m1_m2(ch[3], sk_v, zero, pad_f);

            let mut state = sha256_compress_4way_trunc16(
                init_abcd,
                init_efgh,
                m0_prf,
                [m1_0, m1_1, m1_2, m1_3],
                [m2_0, m2_1, m2_2, m2_3],
                m3_f,
            );

            vst1q_u32(table[c0 as usize][0].as_mut_ptr(), state[0]);
            vst1q_u32(table[c1 as usize][0].as_mut_ptr(), state[1]);
            vst1q_u32(table[c2 as usize][0].as_mut_ptr(), state[2]);
            if c0 + 3 < 35 {
                vst1q_u32(table[(c0 + 3) as usize][0].as_mut_ptr(), state[3]);
            }

            for step in 0..15usize {
                let (m1_0, m2_0) = pack_f_m1_m2(ch[0], state[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch[1], state[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch[2], state[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch[3], state[3], zero, pad_f);

                state = sha256_4way_r4_inline!(
                    init_abcd_ptr,
                    &hash_r4,
                    [m1_0, m1_1, m1_2, m1_3],
                    [m2_0, m2_1, m2_2, m2_3],
                    m3_f
                );
                ch[0] = vaddq_u32(ch[0], one_hash);
                ch[1] = vaddq_u32(ch[1], one_hash);
                ch[2] = vaddq_u32(ch[2], one_hash);
                ch[3] = vaddq_u32(ch[3], one_hash);

                vst1q_u32(table[c0 as usize][step + 1].as_mut_ptr(), state[0]);
                vst1q_u32(table[c1 as usize][step + 1].as_mut_ptr(), state[1]);
                vst1q_u32(table[c2 as usize][step + 1].as_mut_ptr(), state[2]);
                if c0 + 3 < 35 {
                    vst1q_u32(table[(c0 + 3) as usize][step + 1].as_mut_ptr(), state[3]);
                }
            }
        }
        table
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
        unsafe { self.wots_pkgen_4leaves_neon::<false>(sk_seed, layer, tree, base_leaf, 0, core::ptr::null_mut()) }
    }

    /// Computes 4 consecutive WOTS+ public keys AND captures all 16 chain step values
    /// (`out_table[c][step]`) for `capture_lane` (`0..4`) in flight — eliminating Phase-3 re-signing!
    #[inline(always)]
    pub fn wots_pkgen_4leaves_capture(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        capture_lane: usize,
        out_table: &mut [[Node; 16]; 35],
    ) -> [Node; 4] {
        unsafe {
            self.wots_pkgen_4leaves_neon::<true>(
                sk_seed,
                layer,
                tree,
                base_leaf,
                capture_lane,
                out_table.as_mut_ptr(),
            )
        }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn wots_pkgen_4leaves_neon<const CAPTURE: bool>(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        capture_lane: usize,
        out_table: *mut [Node; 16],
    ) -> [Node; 4] {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let m3_const = vld1q_u32([0u32, 0, 0, 816].as_ptr());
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

        // Precompute quad-round 0 ONCE in L1-hot Sha256R4State (-6.45% crypto uops, 0 inner spills!)
        let prf_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_prf);
        let hash_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_hash);
        let init_abcd_ptr = self.abcd.as_ptr();

        // Uninitialized 4x640 B buffers (avoids 2,560-byte bzero; we write every byte we hash!)
        let mut bufs_uninit = core::mem::MaybeUninit::<[[u8; 640]; 4]>::uninit();
        let bufs_ptr = bufs_uninit.as_mut_ptr() as *mut [u8; 640];
        for lane in 0..4 {
            let bp = (*bufs_ptr.add(lane)).as_mut_ptr();
            let adrs = crate::params::adrs_c_bytes(
                layer,
                tree,
                crate::params::ADRS_WOTS_PK,
                base_leaf + lane as u32,
                0,
                0,
            );
            core::ptr::copy_nonoverlapping(adrs.as_ptr(), bp, 22);
            *bp.add(582) = 0x80;
            core::ptr::write_bytes(bp.add(583), 0, 49);
            let bits = 5168u64.to_be_bytes();
            core::ptr::copy_nonoverlapping(bits.as_ptr(), bp.add(632), 8);
        }

        // Exact 35 chains across all 4 leaves simultaneously -> ZERO wasted lanes!
        for c in 0..35u32 {
            let mut ch = vld1q_u32([0u32, 0, c, 0].as_ptr());
            let (m1_p, m2_p) = pack_f_m1_m2(ch, sk_v, zero, pad_f);
            let mut state = sha256_4way_r4_inline!(
                init_abcd_ptr,
                &prf_r4,
                [m1_p; 4],
                [m2_p; 4],
                [m3_const; 4]
            );
            if CAPTURE {
                vst1q_u32((*out_table.add(c as usize))[0].as_mut_ptr(), state[capture_lane]);
            }

            for step in 0..15usize {
                let (m1_0, m2_0) = pack_f_m1_m2(ch, state[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch, state[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch, state[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch, state[3], zero, pad_f);

                state = sha256_4way_r4_inline!(
                    init_abcd_ptr,
                    &hash_r4,
                    [m1_0, m1_1, m1_2, m1_3],
                    [m2_0, m2_1, m2_2, m2_3],
                    [m3_const; 4]
                );
                ch = vaddq_u32(ch, one_hash);
                if CAPTURE {
                    vst1q_u32(
                        (*out_table.add(c as usize))[step + 1].as_mut_ptr(),
                        state[capture_lane],
                    );
                }
            }

            let off = 22 + (c as usize) * 16;
            for lane in 0..4 {
                let be = vrev32q_u8(vreinterpretq_u8_u32(state[lane]));
                vst1q_u8((*bufs_ptr.add(lane)).as_mut_ptr().add(off), be);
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
                let p = (*bufs_ptr.add(lane)).as_ptr().add(off);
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

    /// Zero-allocation stack-streaming FORS tree computation using 60-round `m0`-precomputed
    /// 4-way NEON SHA-256 (`height <= 12`, supports both 128s A=12 and 128f A=6).
    #[inline(always)]
    pub fn fors_tree_stack(
        &self,
        sk_seed: Node,
        m0_prf: [u32; 4],
        m0_tree: [u32; 4],
        height: usize,
        base_idx: u32,
        target_local: u32,
    ) -> (Node, [Node; 12], Node) {
        unsafe { self.fors_tree_stack_neon(sk_seed, m0_prf, m0_tree, height, base_idx, target_local) }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn fors_tree_stack_neon(
        &self,
        sk_seed: Node,
        m0_prf: [u32; 4],
        m0_tree: [u32; 4],
        height: usize,
        base_idx: u32,
        target_local: u32,
    ) -> (Node, [Node; 12], Node) {
        let init_abcd = vld1q_u32(self.abcd.as_ptr());
        let init_efgh = vld1q_u32(self.efgh.as_ptr());
        let zero = vdupq_n_u32(0);
        let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
        let pad_h = vld1q_u32([0x8000_0000u32, 0, 944 << 16, 0].as_ptr());
        let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
        let sk_v = vld1q_u32(sk_seed.as_ptr());
        let m0_p = [vld1q_u32(m0_prf.as_ptr()); 4];
        let m0_t = [vld1q_u32(m0_tree.as_ptr()); 4];

        // Precompute quad-round 0 ONCE in L1-hot Sha256R4State across all leaves AND internal H nodes!
        let prf_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_p);
        let tree_r4 = sha256_precompute_r4(init_abcd, init_efgh, m0_t);
        let init_abcd_ptr = self.abcd.as_ptr();

        let num_leaves = 1usize << height;
        let target_global = base_idx + target_local;
        let mut target_sk = [0u32; 4];
        let mut auth = [[0u32; 4]; 12];

        // Stack treehat accumulator for levels >= 3 (max height 12 -> <= 13 entries = 208 B!)
        let mut stack_node = [[0u32; 4]; 13];
        let mut stack_h = [0usize; 13];
        let mut sp = 0usize;

        // Process 16 leaves per chunk:
        //   - 4x 4-way leaves (60-round r4!)
        //   - 2x 4-way height-1 H (60-round r4!)
        //   - 1x 4-way height-2 H (60-round r4!)
        //   - 1x height-3 H + stack merge (height <= 12)
        // Zero heap allocations!
        let mut l0 = [[0u32; 4]; 16];
        let mut l1 = [[0u32; 4]; 8];
        let mut l2 = [[0u32; 4]; 4];
        let target_u = target_local as usize;

        let mut base = 0usize;
        while base < num_leaves {
            for g in 0..4usize {
                let idx0 = base_idx + (base + g * 4) as u32;
                let ch = [
                    vld1q_u32([0u32, 0, 0, idx0].as_ptr()),
                    vld1q_u32([0u32, 0, 0, idx0 + 1].as_ptr()),
                    vld1q_u32([0u32, 0, 0, idx0 + 2].as_ptr()),
                    vld1q_u32([0u32, 0, 0, idx0 + 3].as_ptr()),
                ];
                let (m1_0, m2_0) = pack_f_m1_m2(ch[0], sk_v, zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch[1], sk_v, zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch[2], sk_v, zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch[3], sk_v, zero, pad_f);
                let sks = sha256_4way_r4_inline!(
                    init_abcd_ptr, &prf_r4, [m1_0, m1_1, m1_2, m1_3], [m2_0, m2_1, m2_2, m2_3], m3_f
                );
                if target_global >= idx0 && target_global < idx0 + 4 {
                    vst1q_u32(target_sk.as_mut_ptr(), sks[(target_global - idx0) as usize]);
                }
                let (m1_0, m2_0) = pack_f_m1_m2(ch[0], sks[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(ch[1], sks[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(ch[2], sks[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(ch[3], sks[3], zero, pad_f);
                let lv = sha256_4way_r4_inline!(
                    init_abcd_ptr, &tree_r4, [m1_0, m1_1, m1_2, m1_3], [m2_0, m2_1, m2_2, m2_3], m3_f
                );
                for lane in 0..4 {
                    vst1q_u32(l0[g * 4 + lane].as_mut_ptr(), lv[lane]);
                }
            }
            // Auth at height 0 (sibling leaf)
            if (target_u ^ 1) >= base && (target_u ^ 1) < base + 16 {
                auth[0] = l0[(target_u ^ 1) - base];
            }

            // Height 1: 16 -> 8 via 2x 4-way r4 H
            let h1_base = (base_idx + base as u32) >> 1;
            for g in 0..2usize {
                let mut m1 = [zero; 4];
                let mut m2 = [zero; 4];
                let mut m3 = [zero; 4];
                for lane in 0..4 {
                    let ch = vld1q_u32([0, 0, 1, h1_base + (g * 4 + lane) as u32].as_ptr());
                    let lv = vld1q_u32(l0[(g * 4 + lane) * 2].as_ptr());
                    let rv = vld1q_u32(l0[(g * 4 + lane) * 2 + 1].as_ptr());
                    let (a, b, c) = pack_h_m1_m2_m3(ch, lv, rv, zero, pad_h);
                    m1[lane] = a;
                    m2[lane] = b;
                    m3[lane] = c;
                }
                let res = sha256_4way_r4_inline!(init_abcd_ptr, &tree_r4, m1, m2, m3);
                for lane in 0..4 {
                    vst1q_u32(l1[g * 4 + lane].as_mut_ptr(), res[lane]);
                }
            }
            let t1_sib = (target_u >> 1) ^ 1;
            if t1_sib >= (base >> 1) && t1_sib < (base >> 1) + 8 {
                auth[1] = l1[t1_sib - (base >> 1)];
            }

            // Height 2: 8 -> 4 via 1x 4-way r4 H
            let h2_base = (base_idx + base as u32) >> 2;
            {
                let mut m1 = [zero; 4];
                let mut m2 = [zero; 4];
                let mut m3 = [zero; 4];
                for lane in 0..4 {
                    let ch = vld1q_u32([0, 0, 2, h2_base + lane as u32].as_ptr());
                    let lv = vld1q_u32(l1[lane * 2].as_ptr());
                    let rv = vld1q_u32(l1[lane * 2 + 1].as_ptr());
                    let (a, b, c) = pack_h_m1_m2_m3(ch, lv, rv, zero, pad_h);
                    m1[lane] = a;
                    m2[lane] = b;
                    m3[lane] = c;
                }
                let res = sha256_4way_r4_inline!(init_abcd_ptr, &tree_r4, m1, m2, m3);
                for lane in 0..4 {
                    vst1q_u32(l2[lane].as_mut_ptr(), res[lane]);
                }
            }
            let t2_sib = (target_u >> 2) ^ 1;
            if t2_sib >= (base >> 2) && t2_sib < (base >> 2) + 4 {
                auth[2] = l2[t2_sib - (base >> 2)];
            }

            // Height 3: 4 -> 2, Height 4: 2 -> 1 (since height >= 6 for both 128f and 128s!)
            let h3_base = (base_idx + base as u32) >> 3;
            let n3_0 = self.hash_h_neon(m0_tree, 3, h3_base, l2[0], l2[1]);
            let n3_1 = self.hash_h_neon(m0_tree, 3, h3_base + 1, l2[2], l2[3]);
            let t3_sib = (target_u >> 3) ^ 1;
            if t3_sib == (base >> 3) {
                auth[3] = n3_0;
            } else if t3_sib == (base >> 3) + 1 {
                auth[3] = n3_1;
            }

            let h4_idx = (base_idx + base as u32) >> 4;
            let mut cur = self.hash_h_neon(m0_tree, 4, h4_idx, n3_0, n3_1);
            let mut cur_h = 4usize;
            let mut cur_local = base >> 4;
            if cur_local == ((target_u >> 4) ^ 1) {
                auth[4] = cur;
            }

            // Stack merge for heights 5..=height
            while sp > 0 && stack_h[sp - 1] == cur_h {
                sp -= 1;
                let left = stack_node[sp];
                cur_h += 1;
                cur_local >>= 1;
                let global_idx = (base_idx >> cur_h) + cur_local as u32;
                cur = self.hash_h_neon(m0_tree, cur_h as u32, global_idx, left, cur);
                if cur_h < height && cur_local == ((target_u >> cur_h) ^ 1) {
                    auth[cur_h] = cur;
                }
            }
            stack_node[sp] = cur;
            stack_h[sp] = cur_h;
            sp += 1;

            base += 16;
        }

        (target_sk, auth, stack_node[0])
    }
}

}
#[cfg(target_arch = "aarch64")]
pub use aarch64_backend::*;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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

        pub fn hash_f_4way_var(
            &self,
            m0: [u32; 4],
            word6: [u32; 4],
            word7: [u32; 4],
            inputs: [Node; 4],
        ) -> [Node; 4] {
            [
                self.hash_f(m0, word6[0], word7[0], inputs[0]),
                self.hash_f(m0, word6[1], word7[1], inputs[1]),
                self.hash_f(m0, word6[2], word7[2], inputs[2]),
                self.hash_f(m0, word6[3], word7[3], inputs[3]),
            ]
        }

        pub fn hash_h_4way_var(
            &self,
            m0: [u32; 4],
            height: u32,
            tree_idx: [u32; 4],
            lefts: [Node; 4],
            rights: [Node; 4],
        ) -> [Node; 4] {
            [
                self.hash_h(m0, height, tree_idx[0], lefts[0], rights[0]),
                self.hash_h(m0, height, tree_idx[1], lefts[1], rights[1]),
                self.hash_h(m0, height, tree_idx[2], lefts[2], rights[2]),
                self.hash_h(m0, height, tree_idx[3], lefts[3], rights[3]),
            ]
        }

        pub fn wots_pk_from_sig_fast(
            &self,
            sig: &[Node; 35],
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> Node {
            let m0_hash = adrs_m0_portable(layer, tree, 0, leaf);
            let mut ends = *sig;
            for c in 0..35usize {
                let mut x = sig[c];
                for s in lens[c]..15 {
                    x = self.hash_f(m0_hash, c as u32, s as u32, x);
                }
                ends[c] = x;
            }
            let mut adrs_c = [0u8; 22];
            adrs_c[0] = layer;
            adrs_c[1..9].copy_from_slice(&tree.to_be_bytes());
            adrs_c[9] = 1;
            adrs_c[10..14].copy_from_slice(&leaf.to_be_bytes());
            self.hash_tl_nodes(adrs_c, &ends)
        }

        pub fn wots_sign_fast(
            &self,
            sk_seed: Node,
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [Node; 35] {
            let m0_prf = adrs_m0_portable(layer, tree, 5, leaf);
            let m0_hash = adrs_m0_portable(layer, tree, 0, leaf);
            let mut sig = [[0u32; 4]; 35];
            for c in 0..35usize {
                let mut x = self.hash_f(m0_prf, c as u32, 0, sk_seed);
                for s in 0..lens[c] {
                    x = self.hash_f(m0_hash, c as u32, s as u32, x);
                }
                sig[c] = x;
            }
            sig
        }

        pub fn fors_verify_4trees_fast(
            &self,
            m0_fors: [u32; 4],
            height: usize,
            mut idxs: [u32; 4],
            sks: [Node; 4],
            sig: &[u8],
            base_pos: [usize; 4],
        ) -> [Node; 4] {
            let mut nodes = self.hash_f_4way_var(m0_fors, [0; 4], idxs, sks);
            for h in 1..=height {
                let mut lefts = [[0u32; 4]; 4];
                let mut rights = [[0u32; 4]; 4];
                for l in 0..4 {
                    let a_off = base_pos[l] + h * 16;
                    let auth = super::bytes_to_node(sig[a_off..a_off + 16].try_into().unwrap());
                    let is_right = (idxs[l] & 1) == 1;
                    idxs[l] >>= 1;
                    if is_right {
                        lefts[l] = auth;
                        rights[l] = nodes[l];
                    } else {
                        lefts[l] = nodes[l];
                        rights[l] = auth;
                    }
                }
                nodes = self.hash_h_4way_var(m0_fors, h as u32, idxs, lefts, rights);
            }
            nodes
        }

        pub fn wots_chain_table(
            &self,
            sk_seed: Node,
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [[Node; 16]; 35] {
            let m0_prf = adrs_m0_portable(layer, tree, 5, leaf);
            let m0_hash = adrs_m0_portable(layer, tree, 0, leaf);
            let mut table = [[[0u32; 4]; 16]; 35];
            for c in 0..35usize {
                let mut v = self.hash_f(m0_prf, c as u32, 0, sk_seed);
                table[c][0] = v;
                for s in 0..15usize {
                    v = self.hash_f(m0_hash, c as u32, s as u32, v);
                    table[c][s + 1] = v;
                }
            }
            table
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

        pub fn wots_pkgen_4leaves_capture(
            &self,
            sk_seed: Node,
            layer: u8,
            tree: u64,
            base_kp: u32,
            capture_lane: usize,
            out_table: &mut [[Node; 16]; 35],
        ) -> [Node; 4] {
            *out_table = self.wots_chain_table(sk_seed, layer, tree, base_kp + capture_lane as u32);
            self.wots_pkgen_4leaves(sk_seed, layer, tree, base_kp)
        }

        pub fn fors_tree_stack(
            &self,
            sk_seed: Node,
            m0_prf: [u32; 4],
            m0_tree: [u32; 4],
            height: usize,
            base_idx: u32,
            target_local: u32,
        ) -> (Node, [Node; 12], Node) {
            let num_leaves = 1usize << height;
            let target_global = base_idx + target_local;
            let mut leaves = vec![[0u32; 4]; num_leaves];
            let mut sk_val = None;
            let mut i = 0usize;
            while i + 4 <= num_leaves {
                let res = self.fors_4leaves(sk_seed, m0_prf, m0_tree, base_idx + i as u32, target_global, &mut sk_val);
                leaves[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            let mut auth = [[0u32; 4]; 12];
            let mut idx = target_local as usize;
            let mut level_base = base_idx;
            let mut level = leaves;
            for h in 1..=height {
                auth[h - 1] = level[idx ^ 1];
                let next_len = level.len() / 2;
                level_base >>= 1;
                let mut next = vec![[0u32; 4]; next_len];
                for p in 0..next_len {
                    next[p] = self.hash_h(m0_tree, h as u32, level_base + p as u32, level[2 * p], level[2 * p + 1]);
                }
                level = next;
                idx >>= 1;
            }
            (sk_val.expect("target inside FORS tree"), auth, level[0])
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

