//! ARMv8 `sha2` hardware-accelerated 60-round 4-way NEON SHA-256 backend for Apple Silicon / AArch64.

use super::*;
use core::arch::aarch64::*;
#[inline]
#[target_feature(enable = "sha2")]
/// # Safety
/// Caller must run on an `aarch64` CPU supporting the `sha2` target feature.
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
/// # Safety
/// Caller must run on an `aarch64` CPU supporting the `sha2` target feature.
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
/// # Safety
/// Caller must run on an `aarch64` CPU supporting the `sha2` target feature.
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
    for (l, &m) in m0.iter().enumerate() {
        let t = vaddq_u32(m, k0);
        let a = vsha256hq_u32(init_abcd, init_efgh, t);
        let e = vsha256h2q_u32(init_efgh, init_abcd, t);
        vst1q_u32(out.abcd[l].as_mut_ptr(), a);
        vst1q_u32(out.efgh[l].as_mut_ptr(), e);
        vst1q_u32(out.m0[l].as_mut_ptr(), m);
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
/// # Safety
/// Caller must run on an `aarch64` CPU supporting NEON (`aarch64`).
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
/// # Safety
/// Caller must run on an `aarch64` CPU supporting NEON (`aarch64`).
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

    /// Zero-allocation in-place XMSS Merkle reduction (4-way NEON SHA-256 + scalar tail).
    pub fn xmss_merkle_inplace(
        &self,
        m0: [u32; 4],
        hp: usize,
        base_leaf_idx: u32,
        target_local_idx: usize,
        leaves: &mut [Node],
        auth_out: &mut [Node],
    ) -> Node {
        let mut width = leaves.len();
        let mut idx = target_local_idx;
        let mut level_base = base_leaf_idx;
        for (h_idx, slot) in auth_out.iter_mut().enumerate().take(hp) {
            *slot = leaves[idx ^ 1];
            let next_len = width >> 1;
            level_base >>= 1;
            let h = (h_idx + 1) as u32;
            let mut p = 0usize;
            while p + 4 <= next_len {
                let out = self.hash_h_4way(m0, h, level_base + p as u32, &leaves[2 * p..2 * p + 8]);
                leaves[p..p + 4].copy_from_slice(&out);
                p += 4;
            }
            while p < next_len {
                leaves[p] = self.hash_h(m0, h, level_base + p as u32, leaves[2 * p], leaves[2 * p + 1]);
                p += 1;
            }
            width = next_len;
            idx >>= 1;
        }
        leaves[0]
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
            for (c, &len) in lens.iter().enumerate() {
                if len == target_len {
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
            for (l, &rem) in lane_rem.iter().enumerate() {
                if rem > 0 {
                    active += 1;
                    last_active = l;
                    if rem < min_rem {
                        min_rem = rem;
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
            for (c, &len) in lens.iter().enumerate() {
                if len == rem {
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
            for (l, &rem) in lane_rem.iter().enumerate() {
                if rem > 0 {
                    active += 1;
                    last_active = l;
                    if rem < min_rem {
                        min_rem = rem;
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

        let r4 = sha256_precompute_r4(init_abcd, init_efgh, m0);
        let mut m1 = [zero; 4];
        let mut m2 = [zero; 4];
        for l in 0..4 {
            let ch = vld1q_u32([0, 0, 0, idxs[l]].as_ptr());
            let sk = vld1q_u32(sks[l].as_ptr());
            let (a, b) = pack_f_m1_m2(ch, sk, zero, pad_f);
            m1[l] = a;
            m2[l] = b;
        }
        let mut nodes = sha256_4way_r4_inline!(self.abcd.as_ptr(), &r4, m1, m2, m3_f);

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
            nodes = sha256_4way_r4_inline!(self.abcd.as_ptr(), &r4, m1, m2, m3);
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
        let mut abcd = vld1q_u32(self.abcd.as_ptr());
        let mut efgh = vld1q_u32(self.efgh.as_ptr());
        let mut w = [0u32; 16];
        w[0] = u32::from_be_bytes([adrs_c[0], adrs_c[1], adrs_c[2], adrs_c[3]]);
        w[1] = u32::from_be_bytes([adrs_c[4], adrs_c[5], adrs_c[6], adrs_c[7]]);
        w[2] = u32::from_be_bytes([adrs_c[8], adrs_c[9], adrs_c[10], adrs_c[11]]);
        w[3] = u32::from_be_bytes([adrs_c[12], adrs_c[13], adrs_c[14], adrs_c[15]]);
        w[4] = u32::from_be_bytes([adrs_c[16], adrs_c[17], adrs_c[18], adrs_c[19]]);
        let mut carry = ((adrs_c[20] as u32) << 24) | ((adrs_c[21] as u32) << 16);
        let mut wi = 5usize;

        macro_rules! push_word {
            ($val:expr) => {{
                w[wi] = $val;
                wi += 1;
                if wi == 16 {
                    let m0 = vld1q_u32(w.as_ptr());
                    let m1 = vld1q_u32(w.as_ptr().add(4));
                    let m2 = vld1q_u32(w.as_ptr().add(8));
                    let m3 = vld1q_u32(w.as_ptr().add(12));
                    (abcd, efgh) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);
                    wi = 0;
                }
            }};
        }

        for node in nodes {
            let n0 = node[0];
            let n1 = node[1];
            let n2 = node[2];
            let n3 = node[3];
            push_word!(carry | (n0 >> 16));
            push_word!((n0 << 16) | (n1 >> 16));
            push_word!((n1 << 16) | (n2 >> 16));
            push_word!((n2 << 16) | (n3 >> 16));
            carry = n3 << 16;
        }

        let total_bits: u64 = ((64 + 22 + nodes.len() * 16) as u64) * 8;
        push_word!(carry | 0x8000);
        if wi > 14 {
            while wi < 16 {
                w[wi] = 0;
                wi += 1;
            }
            let m0 = vld1q_u32(w.as_ptr());
            let m1 = vld1q_u32(w.as_ptr().add(4));
            let m2 = vld1q_u32(w.as_ptr().add(8));
            let m3 = vld1q_u32(w.as_ptr().add(12));
            (abcd, efgh) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);
            wi = 0;
        }
        while wi < 14 {
            w[wi] = 0;
            wi += 1;
        }
        w[14] = (total_bits >> 32) as u32;
        w[15] = total_bits as u32;
        let m0 = vld1q_u32(w.as_ptr());
        let m1 = vld1q_u32(w.as_ptr().add(4));
        let m2 = vld1q_u32(w.as_ptr().add(8));
        let m3 = vld1q_u32(w.as_ptr().add(12));
        (abcd, _) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);

        let mut out = [0u32; 4];
        vst1q_u32(out.as_mut_ptr(), abcd);
        out
    }

    /// One-shot hardware ARMv8 SHA-256 over arbitrary byte slices (accelerates `prf_msg` & `h_msg`
    /// even when `sha2-asm` feature is not enabled!).
    #[inline]
    pub fn sha256_slices_hw(slices: &[&[u8]]) -> [u8; 32] {
        unsafe { sha256_slices_neon(slices) }
    }
}

/// 4-way interleaved ARMv8 SHA-256 compression with distinct per-lane initial states (full 256-bit output).
#[inline]
#[target_feature(enable = "sha2")]
unsafe fn sha256_compress_4way_perlane_full(
    init_abcd: [uint32x4_t; 4],
    init_efgh: [uint32x4_t; 4],
    mut m0: [uint32x4_t; 4],
    mut m1: [uint32x4_t; 4],
    mut m2: [uint32x4_t; 4],
    mut m3: [uint32x4_t; 4],
) -> ([uint32x4_t; 4], [uint32x4_t; 4]) {
    let mut abcd = init_abcd;
    let mut efgh = init_efgh;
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
    step4_nosched!(60, m3);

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

/// 4-way interleaved ARMv8 SHA-256 with distinct per-lane initial states (60-round `abcd`-only output!).
#[inline]
#[target_feature(enable = "sha2")]
unsafe fn sha256_compress_4way_perlane_trunc16(
    init_abcd: [uint32x4_t; 4],
    init_efgh: [uint32x4_t; 4],
    mut m0: [uint32x4_t; 4],
    mut m1: [uint32x4_t; 4],
    mut m2: [uint32x4_t; 4],
    mut m3: [uint32x4_t; 4],
) -> [uint32x4_t; 4] {
    let mut abcd = init_abcd;
    let mut efgh = init_efgh;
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
    // Final quad (rounds 60..63): skip dead `vsha256h2q_u32` (`efgh`)!
    let kv = vld1q_u32(k.add(60));
    abcd[0] = vsha256hq_u32(abcd[0], efgh[0], vaddq_u32(m3[0], kv));
    abcd[1] = vsha256hq_u32(abcd[1], efgh[1], vaddq_u32(m3[1], kv));
    abcd[2] = vsha256hq_u32(abcd[2], efgh[2], vaddq_u32(m3[2], kv));
    abcd[3] = vsha256hq_u32(abcd[3], efgh[3], vaddq_u32(m3[3], kv));

    [
        vaddq_u32(abcd[0], init_abcd[0]),
        vaddq_u32(abcd[1], init_abcd[1]),
        vaddq_u32(abcd[2], init_abcd[2]),
        vaddq_u32(abcd[3], init_abcd[3]),
    ]
}

/// Lockstep 4-stream `T_l` compression across 4 distinct keys (eliminates all scalar `T_k` and `T_35`!).
#[inline]
#[target_feature(enable = "sha2")]
unsafe fn hash_tl_nodes_4way_perlane(
    init_abcd: [uint32x4_t; 4],
    init_efgh: [uint32x4_t; 4],
    adrs_c: [[u8; 22]; 4],
    nodes: [&[Node]; 4],
) -> [uint32x4_t; 4] {
    let mut abcd = init_abcd;
    let mut efgh = init_efgh;
    let mut w = [[0u32; 16]; 4];
    let mut carry = [0u32; 4];
    for l in 0..4usize {
        let a = &adrs_c[l];
        w[l][0] = u32::from_be_bytes([a[0], a[1], a[2], a[3]]);
        w[l][1] = u32::from_be_bytes([a[4], a[5], a[6], a[7]]);
        w[l][2] = u32::from_be_bytes([a[8], a[9], a[10], a[11]]);
        w[l][3] = u32::from_be_bytes([a[12], a[13], a[14], a[15]]);
        w[l][4] = u32::from_be_bytes([a[16], a[17], a[18], a[19]]);
        carry[l] = ((a[20] as u32) << 24) | ((a[21] as u32) << 16);
    }
    let mut wi = 5usize;
    let count = nodes[0].len();

    macro_rules! flush4_full {
        () => {{
            let m0 = [
                vld1q_u32(w[0].as_ptr()),
                vld1q_u32(w[1].as_ptr()),
                vld1q_u32(w[2].as_ptr()),
                vld1q_u32(w[3].as_ptr()),
            ];
            let m1 = [
                vld1q_u32(w[0].as_ptr().add(4)),
                vld1q_u32(w[1].as_ptr().add(4)),
                vld1q_u32(w[2].as_ptr().add(4)),
                vld1q_u32(w[3].as_ptr().add(4)),
            ];
            let m2 = [
                vld1q_u32(w[0].as_ptr().add(8)),
                vld1q_u32(w[1].as_ptr().add(8)),
                vld1q_u32(w[2].as_ptr().add(8)),
                vld1q_u32(w[3].as_ptr().add(8)),
            ];
            let m3 = [
                vld1q_u32(w[0].as_ptr().add(12)),
                vld1q_u32(w[1].as_ptr().add(12)),
                vld1q_u32(w[2].as_ptr().add(12)),
                vld1q_u32(w[3].as_ptr().add(12)),
            ];
            (abcd, efgh) = sha256_compress_4way_perlane_full(abcd, efgh, m0, m1, m2, m3);
            wi = 0;
        }};
    }

    let mut i = 0usize;
    while i < count {
        for l in 0..4usize {
            let nd = nodes[l][i];
            w[l][wi] = carry[l] | (nd[0] >> 16);
        }
        wi += 1;
        if wi == 16 { flush4_full!(); }
        for l in 0..4usize {
            let nd = nodes[l][i];
            w[l][wi] = (nd[0] << 16) | (nd[1] >> 16);
        }
        wi += 1;
        if wi == 16 { flush4_full!(); }
        for l in 0..4usize {
            let nd = nodes[l][i];
            w[l][wi] = (nd[1] << 16) | (nd[2] >> 16);
        }
        wi += 1;
        if wi == 16 { flush4_full!(); }
        for l in 0..4usize {
            let nd = nodes[l][i];
            w[l][wi] = (nd[2] << 16) | (nd[3] >> 16);
            carry[l] = nd[3] << 16;
        }
        wi += 1;
        if wi == 16 { flush4_full!(); }
        i += 1;
    }

    let total_bits: u64 = ((64 + 22 + count * 16) as u64) * 8;
    for l in 0..4usize {
        w[l][wi] = carry[l] | 0x8000;
    }
    wi += 1;
    if wi == 16 { flush4_full!(); }
    if wi > 14 {
        while wi < 16 {
            for wl in &mut w { wl[wi] = 0; }
            wi += 1;
        }
        flush4_full!();
    }
    while wi < 14 {
        for wl in &mut w { wl[wi] = 0; }
        wi += 1;
    }
    for wl in &mut w {
        wl[14] = (total_bits >> 32) as u32;
        wl[15] = total_bits as u32;
    }
    let m0 = [
        vld1q_u32(w[0].as_ptr()),
        vld1q_u32(w[1].as_ptr()),
        vld1q_u32(w[2].as_ptr()),
        vld1q_u32(w[3].as_ptr()),
    ];
    let m1 = [
        vld1q_u32(w[0].as_ptr().add(4)),
        vld1q_u32(w[1].as_ptr().add(4)),
        vld1q_u32(w[2].as_ptr().add(4)),
        vld1q_u32(w[3].as_ptr().add(4)),
    ];
    let m2 = [
        vld1q_u32(w[0].as_ptr().add(8)),
        vld1q_u32(w[1].as_ptr().add(8)),
        vld1q_u32(w[2].as_ptr().add(8)),
        vld1q_u32(w[3].as_ptr().add(8)),
    ];
    let m3 = [
        vld1q_u32(w[0].as_ptr().add(12)),
        vld1q_u32(w[1].as_ptr().add(12)),
        vld1q_u32(w[2].as_ptr().add(12)),
        vld1q_u32(w[3].as_ptr().add(12)),
    ];
    sha256_compress_4way_perlane_trunc16(abcd, efgh, m0, m1, m2, m3)
}

/// Cross-signature 4-stream ARMv8 `sha2` distinct-key FIPS 205 `SLH-DSA-SHA2` batch verifier:
/// lockstep FORS / `T_k` / `T_35` / XMSS + pooled 140-chain LPT WOTS+ (zero scalar SHA-256 tails!).
#[target_feature(enable = "sha2")]
pub(crate) unsafe fn verify_4sigs_aarch64<P: crate::params::Sha2Cat1Params>(
    items: &[crate::params::VerifyItem<'_>; 4],
) -> [bool; 4] {
    use crate::params::{
        ADRS_FORS_ROOTS, ADRS_FORS_TREE, ADRS_TREE, ADRS_WOTS_HASH, ADRS_WOTS_PK, N, adrs_c_bytes,
        adrs_m0,
    };
    use crate::sha2::{h_msg, node_to_bytes};
    use crate::slh::{parse_digest_stack, wots_lengths};

    let zero = vdupq_n_u32(0);
    let pad_f = vld1q_u32([0x8000_0000u32, 0, 0, 0].as_ptr());
    let pad_h = vld1q_u32([0x8000_0000u32, 0, 944 << 16, 0].as_ptr());
    let m3_f = [vld1q_u32([0u32, 0, 0, 816].as_ptr()); 4];
    let one_hash = vld1q_u32([0u32, 0, 0, 1].as_ptr());

    let mut mids_abcd = [zero; 4];
    let mut mids_efgh = [zero; 4];
    let mut pk_roots = [[0u8; 16]; 4];
    let mut idx_trees = [0u64; 4];
    let mut idx_leaves = [0u32; 4];
    let mut fors_indices = [[0u32; 33]; 4];
    let mut layers = [[(0u64, 0u32); 22]; 4];

    for l in 0..4usize {
        let (pk, ctx_bytes, msg, sig) = items[l];
        let mut pk_seed = [0u8; N];
        pk_seed.copy_from_slice(&pk[..16]);
        pk_roots[l].copy_from_slice(&pk[16..32]);
        let mid = Sha256Midstate::from_pk_seed(&pk_seed);
        mids_abcd[l] = vld1q_u32(mid.abcd.as_ptr());
        mids_efgh[l] = vld1q_u32(mid.efgh.as_ptr());

        let mut r = [0u8; N];
        r.copy_from_slice(&sig[..16]);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &pk_seed, &pk_roots[l], ctx_bytes, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg::<34>(&r, &pk_seed, &pk_roots[l], ctx_bytes, msg));
        }
        let (it, il, fi, ly) = parse_digest_stack::<P>(&digest_buf[..P::M]);
        idx_trees[l] = it;
        idx_leaves[l] = il;
        fors_indices[l] = fi;
        layers[l] = ly;
    }

    // 1. Lockstep 4-signature FORS walk across K trees
    let mut m0_fors = [zero; 4];
    let mut adrs_fors_pk = [[0u8; 22]; 4];
    for l in 0..4usize {
        m0_fors[l] = vld1q_u32(adrs_m0(0, idx_trees[l], ADRS_FORS_TREE, idx_leaves[l]).as_ptr());
        adrs_fors_pk[l] = adrs_c_bytes(0, idx_trees[l], ADRS_FORS_ROOTS, idx_leaves[l], 0, 0);
    }

    let mut fors_roots = [[[0u32; 4]; 33]; 4];
    let tree_stride = (1 + P::A) * N;
    for t in 0..P::K {
        let base_off = N + t * tree_stride;
        let mut m1 = [zero; 4];
        let mut m2 = [zero; 4];
        let mut tidx = [0u32; 4];
        for l in 0..4usize {
            let sig = items[l].3;
            let sk = bytes_to_node(sig[base_off..base_off + N].try_into().unwrap());
            tidx[l] = ((t as u32) << P::A) + fors_indices[l][t];
            let ch = vld1q_u32([0, 0, 0, tidx[l]].as_ptr());
            let (a, b) = pack_f_m1_m2(ch, vld1q_u32(sk.as_ptr()), zero, pad_f);
            m1[l] = a;
            m2[l] = b;
        }
        let mut nodes = sha256_compress_4way_perlane_trunc16(mids_abcd, mids_efgh, m0_fors, m1, m2, m3_f);
        let mut m3 = [zero; 4];
        for h in 1..=P::A {
            let off = base_off + h * N;
            for l in 0..4usize {
                let sig = items[l].3;
                let auth_arr = bytes_to_node(sig[off..off + N].try_into().unwrap());
                let auth = vld1q_u32(auth_arr.as_ptr());
                let is_right = (tidx[l] & 1) == 1;
                tidx[l] >>= 1;
                let ch = vld1q_u32([0, 0, h as u32, tidx[l]].as_ptr());
                let (lv, rv) = if is_right { (auth, nodes[l]) } else { (nodes[l], auth) };
                let (a, b, c) = pack_h_m1_m2_m3(ch, lv, rv, zero, pad_h);
                m1[l] = a;
                m2[l] = b;
                m3[l] = c;
            }
            nodes = sha256_compress_4way_perlane_trunc16(mids_abcd, mids_efgh, m0_fors, m1, m2, m3);
        }
        for l in 0..4usize {
            vst1q_u32(fors_roots[l][t].as_mut_ptr(), nodes[l]);
        }
    }

    // 2. Lockstep 4-signature T_k (FORS roots compression)
    let mut cur_v = hash_tl_nodes_4way_perlane(
        mids_abcd,
        mids_efgh,
        adrs_fors_pk,
        [
            &fors_roots[0][..P::K],
            &fors_roots[1][..P::K],
            &fors_roots[2][..P::K],
            &fors_roots[3][..P::K],
        ],
    );

    // 3. Layer-by-layer hypertree walk: pooled 140-chain LPT WOTS+ -> lockstep T_35 -> lockstep XMSS!
    let fors_bytes = N + P::K * tree_stride;
    let layer_stride = (35 + P::HP) * N;
    let mut cur_nodes = [[0u32; 4]; 4];
    let mut ends_arr = [[[0u32; 4]; 35]; 4];
    let mut c_owner = [0u8; 140];
    let mut c_chain = [0u8; 140];
    let mut c_step = [0u8; 140];
    let mut c_rem = [0u8; 140];

    let mut j = 0usize;
    while j < P::D {
        let layer = j as u8;
        let layer_off = fors_bytes + j * layer_stride;
        let mut m0_hash = [zero; 4];
        let mut m0_tree = [zero; 4];
        let mut adrs_pk = [[0u8; 22]; 4];
        let mut all_lens = [[0u8; 35]; 4];

        for l in 0..4usize {
            vst1q_u32(cur_nodes[l].as_mut_ptr(), cur_v[l]);
            let (tree_j, leaf_j) = layers[l][j];
            m0_hash[l] = vld1q_u32(adrs_m0(layer, tree_j, ADRS_WOTS_HASH, leaf_j).as_ptr());
            m0_tree[l] = vld1q_u32(adrs_m0(layer, tree_j, ADRS_TREE, 0).as_ptr());
            adrs_pk[l] = adrs_c_bytes(layer, tree_j, ADRS_WOTS_PK, leaf_j, 0, 0);
            all_lens[l] = wots_lengths(cur_nodes[l]);
            let sig = items[l].3;
            for (c, dst) in ends_arr[l].iter_mut().enumerate() {
                let off = layer_off + c * N;
                *dst = bytes_to_node(sig[off..off + N].try_into().unwrap());
            }
        }

        let mut total = 0usize;
        for rem in (1u8..=15).rev() {
            let target_len = 15 - rem;
            for (l, lens_l) in all_lens.iter().enumerate() {
                for (c, &len_c) in lens_l.iter().enumerate() {
                    if len_c == target_len {
                        c_owner[total] = l as u8;
                        c_chain[total] = c as u8;
                        c_step[total] = target_len;
                        c_rem[total] = rem;
                        total += 1;
                    }
                }
            }
        }

        let mut lane_o = [0usize; 4];
        let mut lane_c = [0usize; 4];
        let mut lane_r = [0u8; 4];
        let mut lane_v = [zero; 4];
        let mut lane_ch = [zero; 4];
        let mut next = 0usize;
        for slot in 0..4usize {
            if next < total {
                let o = c_owner[next] as usize;
                let c = c_chain[next] as usize;
                lane_o[slot] = o;
                lane_c[slot] = c;
                lane_r[slot] = c_rem[next];
                lane_v[slot] = vld1q_u32(ends_arr[o][c].as_ptr());
                lane_ch[slot] = vld1q_u32([0u32, 0, c as u32, c_step[next] as u32].as_ptr());
                next += 1;
            }
        }

        while lane_r[0] > 0 || lane_r[1] > 0 || lane_r[2] > 0 || lane_r[3] > 0 {
            let mut min_r = 255u8;
            for &r in &lane_r {
                if r > 0 && r < min_r {
                    min_r = r;
                }
            }
            let p_abcd = [mids_abcd[lane_o[0]], mids_abcd[lane_o[1]], mids_abcd[lane_o[2]], mids_abcd[lane_o[3]]];
            let p_efgh = [mids_efgh[lane_o[0]], mids_efgh[lane_o[1]], mids_efgh[lane_o[2]], mids_efgh[lane_o[3]]];
            let p_m0 = [m0_hash[lane_o[0]], m0_hash[lane_o[1]], m0_hash[lane_o[2]], m0_hash[lane_o[3]]];
            for _ in 0..min_r {
                let (m1_0, m2_0) = pack_f_m1_m2(lane_ch[0], lane_v[0], zero, pad_f);
                let (m1_1, m2_1) = pack_f_m1_m2(lane_ch[1], lane_v[1], zero, pad_f);
                let (m1_2, m2_2) = pack_f_m1_m2(lane_ch[2], lane_v[2], zero, pad_f);
                let (m1_3, m2_3) = pack_f_m1_m2(lane_ch[3], lane_v[3], zero, pad_f);
                lane_v = sha256_compress_4way_perlane_trunc16(
                    p_abcd,
                    p_efgh,
                    p_m0,
                    [m1_0, m1_1, m1_2, m1_3],
                    [m2_0, m2_1, m2_2, m2_3],
                    m3_f,
                );
                lane_ch[0] = vaddq_u32(lane_ch[0], one_hash);
                lane_ch[1] = vaddq_u32(lane_ch[1], one_hash);
                lane_ch[2] = vaddq_u32(lane_ch[2], one_hash);
                lane_ch[3] = vaddq_u32(lane_ch[3], one_hash);
            }
            for slot in 0..4usize {
                if lane_r[slot] > 0 {
                    lane_r[slot] -= min_r;
                    if lane_r[slot] == 0 {
                        vst1q_u32(ends_arr[lane_o[slot]][lane_c[slot]].as_mut_ptr(), lane_v[slot]);
                        if next < total {
                            let o = c_owner[next] as usize;
                            let c = c_chain[next] as usize;
                            lane_o[slot] = o;
                            lane_c[slot] = c;
                            lane_r[slot] = c_rem[next];
                            lane_v[slot] = vld1q_u32(ends_arr[o][c].as_ptr());
                            lane_ch[slot] = vld1q_u32([0u32, 0, c as u32, c_step[next] as u32].as_ptr());
                            next += 1;
                        }
                    }
                }
            }
        }

        // Lockstep 4-signature T_35 (WOTS_PK, 10 blocks!)
        let mut x_nodes = hash_tl_nodes_4way_perlane(
            mids_abcd,
            mids_efgh,
            adrs_pk,
            [&ends_arr[0], &ends_arr[1], &ends_arr[2], &ends_arr[3]],
        );

        // Lockstep 4-signature XMSS auth path climb (HP levels!)
        let mut tree_idx = [layers[0][j].1, layers[1][j].1, layers[2][j].1, layers[3][j].1];
        let auth_base = layer_off + 35 * N;
        let mut m1 = [zero; 4];
        let mut m2 = [zero; 4];
        let mut m3 = [zero; 4];
        for h in 1..=P::HP {
            let off = auth_base + (h - 1) * N;
            for l in 0..4usize {
                let sig = items[l].3;
                let auth_arr = bytes_to_node(sig[off..off + N].try_into().unwrap());
                let auth = vld1q_u32(auth_arr.as_ptr());
                let is_right = (tree_idx[l] & 1) == 1;
                tree_idx[l] >>= 1;
                let ch = vld1q_u32([0, 0, h as u32, tree_idx[l]].as_ptr());
                let (lv, rv) = if is_right { (auth, x_nodes[l]) } else { (x_nodes[l], auth) };
                let (a, b, c) = pack_h_m1_m2_m3(ch, lv, rv, zero, pad_h);
                m1[l] = a;
                m2[l] = b;
                m3[l] = c;
            }
            x_nodes = sha256_compress_4way_perlane_trunc16(mids_abcd, mids_efgh, m0_tree, m1, m2, m3);
        }
        cur_v = x_nodes;
        j += 1;
    }

    let mut verdicts = [false; 4];
    for l in 0..4usize {
        let mut final_node = [0u32; 4];
        vst1q_u32(final_node.as_mut_ptr(), cur_v[l]);
        verdicts[l] = node_to_bytes(final_node) == pk_roots[l];
    }
    verdicts
}

#[target_feature(enable = "sha2")]
unsafe fn sha256_slices_neon(slices: &[&[u8]]) -> [u8; 32] {
    let mut abcd = vld1q_u32(SHA256_IV.as_ptr());
    let mut efgh = vld1q_u32(SHA256_IV.as_ptr().add(4));
    let mut blk = [0u8; 64];
    let mut pos = 0usize;
    let mut total_bytes = 0u64;

    for &s in slices {
        total_bytes += s.len() as u64;
        let mut off = 0usize;
        if pos > 0 {
            let take = (64 - pos).min(s.len());
            blk[pos..pos + take].copy_from_slice(&s[..take]);
            pos += take;
            off += take;
            if pos == 64 {
                let m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr())));
                let m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(16))));
                let m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(32))));
                let m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(48))));
                (abcd, efgh) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);
                pos = 0;
            }
        }
        while off + 64 <= s.len() {
            let p = s.as_ptr().add(off);
            let m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p)));
            let m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(16))));
            let m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(32))));
            let m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(48))));
            (abcd, efgh) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);
            off += 64;
        }
        let rem = s.len() - off;
        if rem > 0 {
            blk[..rem].copy_from_slice(&s[off..]);
            pos = rem;
        }
    }

    blk[pos] = 0x80;
    pos += 1;
    if pos > 56 {
        blk[pos..64].fill(0);
        let m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr())));
        let m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(16))));
        let m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(32))));
        let m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(48))));
        (abcd, efgh) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);
        pos = 0;
    }
    blk[pos..56].fill(0);
    blk[56..64].copy_from_slice(&(total_bytes * 8).to_be_bytes());
    let m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr())));
    let m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(16))));
    let m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(32))));
    let m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk.as_ptr().add(48))));
    (abcd, efgh) = sha256_compress_1way(abcd, efgh, m0, m1, m2, m3);

    let mut out = [0u8; 32];
    vst1q_u8(out.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(abcd)));
    vst1q_u8(out.as_mut_ptr().add(16), vrev32q_u8(vreinterpretq_u8_u32(efgh)));
    out
}


/// 4-way interleaved ARMv8 SHA-256 full compression (returns both `abcd` and `efgh` for multi-block `T_l`).
#[inline]
#[target_feature(enable = "sha2")]
/// # Safety
/// Caller must run on an `aarch64` CPU supporting the `sha2` target feature.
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
            for (lane, &st_lane) in state.iter().enumerate() {
                let be = vrev32q_u8(vreinterpretq_u8_u32(st_lane));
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

