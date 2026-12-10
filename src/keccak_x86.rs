//! Native `x86_64` AVX-512 8-way vertical Keccak-f[1600] backend for FIPS 205
//! `SLH-DSA-SHAKE-128{s,f}` (runtime-dispatched via `is_x86_feature_detected!("avx512f")`).
//!
//! Keeps all 25 lanes across 8 independent Keccak-f[1600] states in 25 of 32 `zmm` registers
//! (zero stack spills!), using 1-cycle `vpternlogq(0x96)` for Theta 3-way XOR, in-place
//! 24-cycle `_mm512_rol_epi64` for Rho+Pi, and 1-cycle `vpternlogq(0xD2)` for Chi!

use crate::keccak_fast::{
    KECCAK_RC, ShakeContext, ShakeNode, bytes_to_shake_node, shake_adrs_lanes,
};
use crate::params::{ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF};

use core::arch::x86_64::*;

/// Zero-spill 8-way vertical AVX-512 Keccak-f[1600] (`25` `zmm` state regs <= `32` `zmm` regs!).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn keccak_f1600_8way_avx512(st: &mut [__m512i; 25]) {
        let mut a0 = st[0]; let mut a1 = st[1]; let mut a2 = st[2]; let mut a3 = st[3]; let mut a4 = st[4];
        let mut a5 = st[5]; let mut a6 = st[6]; let mut a7 = st[7]; let mut a8 = st[8]; let mut a9 = st[9];
        let mut a10 = st[10]; let mut a11 = st[11]; let mut a12 = st[12]; let mut a13 = st[13]; let mut a14 = st[14];
        let mut a15 = st[15]; let mut a16 = st[16]; let mut a17 = st[17]; let mut a18 = st[18]; let mut a19 = st[19];
        let mut a20 = st[20]; let mut a21 = st[21]; let mut a22 = st[22]; let mut a23 = st[23]; let mut a24 = st[24];

        for &rc in &KECCAK_RC {
            let c0 = _mm512_ternarylogic_epi64(a0, a5, _mm512_ternarylogic_epi64(a10, a15, a20, 0x96), 0x96);
            let c1 = _mm512_ternarylogic_epi64(a1, a6, _mm512_ternarylogic_epi64(a11, a16, a21, 0x96), 0x96);
            let c2 = _mm512_ternarylogic_epi64(a2, a7, _mm512_ternarylogic_epi64(a12, a17, a22, 0x96), 0x96);
            let c3 = _mm512_ternarylogic_epi64(a3, a8, _mm512_ternarylogic_epi64(a13, a18, a23, 0x96), 0x96);
            let c4 = _mm512_ternarylogic_epi64(a4, a9, _mm512_ternarylogic_epi64(a14, a19, a24, 0x96), 0x96);

            let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64(c1, 1));
            let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64(c2, 1));
            let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64(c3, 1));
            let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64(c4, 1));
            let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64(c0, 1));

            a0 = _mm512_xor_si512(a0, d0);
            let t = a1;
            a1  = _mm512_rol_epi64(_mm512_xor_si512(a6,  d1), 44);
            a6  = _mm512_rol_epi64(_mm512_xor_si512(a9,  d4), 20);
            a9  = _mm512_rol_epi64(_mm512_xor_si512(a22, d2), 61);
            a22 = _mm512_rol_epi64(_mm512_xor_si512(a14, d4), 39);
            a14 = _mm512_rol_epi64(_mm512_xor_si512(a20, d0), 18);
            a20 = _mm512_rol_epi64(_mm512_xor_si512(a2,  d2), 62);
            a2  = _mm512_rol_epi64(_mm512_xor_si512(a12, d2), 43);
            a12 = _mm512_rol_epi64(_mm512_xor_si512(a13, d3), 25);
            a13 = _mm512_rol_epi64(_mm512_xor_si512(a19, d4), 8);
            a19 = _mm512_rol_epi64(_mm512_xor_si512(a23, d3), 56);
            a23 = _mm512_rol_epi64(_mm512_xor_si512(a15, d0), 41);
            a15 = _mm512_rol_epi64(_mm512_xor_si512(a4,  d4), 27);
            a4  = _mm512_rol_epi64(_mm512_xor_si512(a24, d4), 14);
            a24 = _mm512_rol_epi64(_mm512_xor_si512(a21, d1), 2);
            a21 = _mm512_rol_epi64(_mm512_xor_si512(a8,  d3), 55);
            a8  = _mm512_rol_epi64(_mm512_xor_si512(a16, d1), 45);
            a16 = _mm512_rol_epi64(_mm512_xor_si512(a5,  d0), 36);
            a5  = _mm512_rol_epi64(_mm512_xor_si512(a3,  d3), 28);
            a3  = _mm512_rol_epi64(_mm512_xor_si512(a18, d3), 21);
            a18 = _mm512_rol_epi64(_mm512_xor_si512(a17, d2), 15);
            a17 = _mm512_rol_epi64(_mm512_xor_si512(a11, d1), 10);
            a11 = _mm512_rol_epi64(_mm512_xor_si512(a7,  d2), 6);
            a7  = _mm512_rol_epi64(_mm512_xor_si512(a10, d0), 3);
            a10 = _mm512_rol_epi64(_mm512_xor_si512(t,   d1), 1);

            // 1-cycle Chi via vpternlogq(0xD2): r0 ^ (~r1 & r2) across 8x 64-bit lanes!
            macro_rules! chi_avx512 {
                ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                    let t0 = _mm512_ternarylogic_epi64($r0, $r1, $r2, 0xD2);
                    let t1 = _mm512_ternarylogic_epi64($r1, $r2, $r3, 0xD2);
                    $r2 = _mm512_ternarylogic_epi64($r2, $r3, $r4, 0xD2);
                    $r3 = _mm512_ternarylogic_epi64($r3, $r4, $r0, 0xD2);
                    $r4 = _mm512_ternarylogic_epi64($r4, $r0, $r1, 0xD2);
                    $r0 = t0;
                    $r1 = t1;
                }};
            }
            chi_avx512!(a0, a1, a2, a3, a4);
            a0 = _mm512_xor_si512(a0, _mm512_set1_epi64(rc as i64));
            chi_avx512!(a5, a6, a7, a8, a9);
            chi_avx512!(a10, a11, a12, a13, a14);
            chi_avx512!(a15, a16, a17, a18, a19);
            chi_avx512!(a20, a21, a22, a23, a24);
        }

        st[0] = a0; st[1] = a1; st[2] = a2; st[3] = a3; st[4] = a4;
        st[5] = a5; st[6] = a6; st[7] = a7; st[8] = a8; st[9] = a9;
        st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
        st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
        st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_8way_avx512(
    pk_seed: ShakeNode,
    adrs0: u64,
    adrs1: u64,
    adrs2: __m512i,
    adrs3: __m512i,
    inp0: __m512i,
    inp1: __m512i,
) -> (__m512i, __m512i) {
    unsafe {
        let z = _mm512_setzero_si512();
        let mut st = [z; 25];
        st[0] = _mm512_set1_epi64(pk_seed[0] as i64);
        st[1] = _mm512_set1_epi64(pk_seed[1] as i64);
        st[2] = _mm512_set1_epi64(adrs0 as i64);
        st[3] = _mm512_set1_epi64(adrs1 as i64);
        st[4] = adrs2;
        st[5] = adrs3;
        st[6] = inp0;
        st[7] = inp1;
        st[8] = _mm512_set1_epi64(0x1F);
        st[16] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);
        keccak_f1600_8way_avx512(&mut st);
        (st[0], st[1])
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_h_8way_avx512(
    pk_seed: ShakeNode,
    adrs02: [u64; 3],
    adrs3: __m512i,
    l0: __m512i,
    l1: __m512i,
    r0: __m512i,
    r1: __m512i,
) -> (__m512i, __m512i) {
    unsafe {
        let z = _mm512_setzero_si512();
        let mut st = [z; 25];
        st[0] = _mm512_set1_epi64(pk_seed[0] as i64);
        st[1] = _mm512_set1_epi64(pk_seed[1] as i64);
        st[2] = _mm512_set1_epi64(adrs02[0] as i64);
        st[3] = _mm512_set1_epi64(adrs02[1] as i64);
        st[4] = _mm512_set1_epi64(adrs02[2] as i64);
        st[5] = adrs3;
        st[6] = l0;
        st[7] = l1;
        st[8] = r0;
        st[9] = r1;
        st[10] = _mm512_set1_epi64(0x1F);
        st[16] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);
        keccak_f1600_8way_avx512(&mut st);
        (st[0], st[1])
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_8_shake(v0: __m512i, v1: __m512i, out: &mut [ShakeNode; 8]) {
    unsafe {
        let mut a = [0u64; 8];
        let mut b = [0u64; 8];
        _mm512_storeu_si512(a.as_mut_ptr() as *mut __m512i, v0);
        _mm512_storeu_si512(b.as_mut_ptr() as *mut __m512i, v1);
        for i in 0..8 {
            out[i] = [a[i], b[i]];
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_8_shake(inp: &[ShakeNode; 8]) -> (__m512i, __m512i) {
    unsafe {
        let mut a = [0u64; 8];
        let mut b = [0u64; 8];
        for i in 0..8 {
            a[i] = inp[i][0];
            b[i] = inp[i][1];
        }
        (
            _mm512_loadu_si512(a.as_ptr() as *const __m512i),
            _mm512_loadu_si512(b.as_ptr() as *const __m512i),
        )
    }
}

impl ShakeContext {
    pub fn hash_h_3way(
        &self,
        adrs02: [u64; 3],
        height: u32,
        tree_idx: [u32; 3],
        lefts: [ShakeNode; 3],
        rights: [ShakeNode; 3],
    ) -> [ShakeNode; 3] {
        [
            self.hash_h(adrs02, height, tree_idx[0], lefts[0], rights[0]),
            self.hash_h(adrs02, height, tree_idx[1], lefts[1], rights[1]),
            self.hash_h(adrs02, height, tree_idx[2], lefts[2], rights[2]),
        ]
    }

    pub fn hash_h_2way(
        &self,
        adrs02: [u64; 3],
        height: u32,
        tree_idx: [u32; 2],
        lefts: [ShakeNode; 2],
        rights: [ShakeNode; 2],
    ) -> [ShakeNode; 2] {
        [
            self.hash_h(adrs02, height, tree_idx[0], lefts[0], rights[0]),
            self.hash_h(adrs02, height, tree_idx[1], lefts[1], rights[1]),
        ]
    }

    /// 8-way AVX-512 `wots_pkgen_8leaves` (8 leaves x 35 chains + 8-way T_35 = 100.0% ZERO WASTED LANES!).
    pub fn wots_pkgen_8leaves(
        &self,
        sk_seed: ShakeNode,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
    ) -> [ShakeNode; 8] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.wots_pkgen_8leaves_avx512(sk_seed, layer, tree, base_leaf, capture) }
        } else {
            if let Some((cap_lane, tbl)) = capture {
                *tbl = self.wots_chain_table(sk_seed, layer, tree, base_leaf + cap_lane as u32);
            }
            let mut out = [[0u64; 2]; 8];
            for i in 0..8 {
                out[i] = self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + i as u32);
            }
            out
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn wots_pkgen_8leaves_avx512(
        &self,
        sk_seed: ShakeNode,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        mut capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
    ) -> [ShakeNode; 8] {
        unsafe {
            let adrs0 = (layer as u64) << 24;
            let adrs1 = tree.swap_bytes();
            let mut prf_a2 = [0u64; 8];
            let mut hash_a2 = [0u64; 8];
            let mut pk_a2 = [0u64; 8];
            for l in 0..8usize {
                let lf_sw = ((base_leaf + l as u32).swap_bytes() as u64) << 32;
                prf_a2[l] = ((ADRS_WOTS_PRF as u64) << 24) | lf_sw;
                hash_a2[l] = ((ADRS_WOTS_HASH as u64) << 24) | lf_sw;
                pk_a2[l] = ((ADRS_WOTS_PK as u64) << 24) | lf_sw;
            }
            let v_prf_a2 = _mm512_loadu_si512(prf_a2.as_ptr() as *const __m512i);
            let v_hash_a2 = _mm512_loadu_si512(hash_a2.as_ptr() as *const __m512i);
            let v_sk0 = _mm512_set1_epi64(sk_seed[0] as i64);
            let v_sk1 = _mm512_set1_epi64(sk_seed[1] as i64);

            let mut ends = [[[0u64; 2]; 35]; 8];
            let mut tmp8 = [[0u64; 2]; 8];

            for c in 0..35u32 {
                let c_lo = c.swap_bytes() as u64;
                let (mut v0, mut v1) = hash_f_8way_avx512(
                    self.pk_seed,
                    adrs0,
                    adrs1,
                    v_prf_a2,
                    _mm512_set1_epi64(c_lo as i64),
                    v_sk0,
                    v_sk1,
                );
                if let Some((cap_lf, ref mut tbl)) = capture {
                    store_8_shake(v0, v1, &mut tmp8);
                    tbl[c as usize][0] = tmp8[cap_lf];
                }
                for step in 0..15u32 {
                    let a3 = c_lo | ((step.swap_bytes() as u64) << 32);
                    (v0, v1) = hash_f_8way_avx512(
                        self.pk_seed,
                        adrs0,
                        adrs1,
                        v_hash_a2,
                        _mm512_set1_epi64(a3 as i64),
                        v0,
                        v1,
                    );
                    if let Some((cap_lf, ref mut tbl)) = capture {
                        store_8_shake(v0, v1, &mut tmp8);
                        tbl[c as usize][step as usize + 1] = tmp8[cap_lf];
                    }
                }
                store_8_shake(v0, v1, &mut tmp8);
                for l in 0..8 {
                    ends[l][c as usize] = tmp8[l];
                }
            }

            // 8-way AVX-512 T_35 (5 Keccak-f[1600] blocks for all 8 leaves simultaneously!)
            let z = _mm512_setzero_si512();
            let mut st = [z; 25];
            st[0] = _mm512_set1_epi64(self.pk_seed[0] as i64);
            st[1] = _mm512_set1_epi64(self.pk_seed[1] as i64);
            st[2] = _mm512_set1_epi64(adrs0 as i64);
            st[3] = _mm512_set1_epi64(adrs1 as i64);
            st[4] = _mm512_loadu_si512(pk_a2.as_ptr() as *const __m512i);
            st[5] = z;

            let mut lane = 6usize;
            for c in 0..35usize {
                for w in 0..2usize {
                    let mut col = [0u64; 8];
                    for l in 0..8 {
                        col[l] = ends[l][c][w];
                    }
                    st[lane] = _mm512_xor_si512(st[lane], _mm512_loadu_si512(col.as_ptr() as *const __m512i));
                    lane += 1;
                    if lane == 17 {
                        keccak_f1600_8way_avx512(&mut st);
                        lane = 0;
                    }
                }
            }
            st[lane] = _mm512_xor_si512(st[lane], _mm512_set1_epi64(0x1F));
            st[16] = _mm512_xor_si512(st[16], _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64));
            keccak_f1600_8way_avx512(&mut st);

            let mut out = [[0u64; 2]; 8];
            store_8_shake(st[0], st[1], &mut out);
            out
        }
    }

    pub fn wots_pkgen_1leaf(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> ShakeNode {
        if std::is_x86_feature_detected!("avx512f") {
            let tbl = unsafe { self.wots_chain_table_avx512(sk_seed, layer, tree, leaf) };
            let mut ends = [[0u64; 2]; 35];
            for c in 0..35 {
                ends[c] = tbl[c][15];
            }
            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        } else {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut ends = [[0u64; 2]; 35];
            for c in 0..35u32 {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c, 0, sk_seed);
                for s in 0..15u32 {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c, s, v);
                }
                ends[c as usize] = v;
            }
            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }
    }

    pub fn wots_chain_table(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> [[ShakeNode; 16]; 35] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.wots_chain_table_avx512(sk_seed, layer, tree, leaf) }
        } else {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut tbl = [[[0u64; 2]; 16]; 35];
            for c in 0..35usize {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c as u32, 0, sk_seed);
                tbl[c][0] = v;
                for s in 0..15usize {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c as u32, s as u32, v);
                    tbl[c][s + 1] = v;
                }
            }
            tbl
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn wots_chain_table_avx512(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> [[ShakeNode; 16]; 35] {
        unsafe {
            let adrs0 = (layer as u64) << 24;
            let adrs1 = tree.swap_bytes();
            let prf_a2 = _mm512_set1_epi64((((ADRS_WOTS_PRF as u64) << 24) | ((leaf.swap_bytes() as u64) << 32)) as i64);
            let hash_a2 = _mm512_set1_epi64((((ADRS_WOTS_HASH as u64) << 24) | ((leaf.swap_bytes() as u64) << 32)) as i64);
            let v_sk0 = _mm512_set1_epi64(sk_seed[0] as i64);
            let v_sk1 = _mm512_set1_epi64(sk_seed[1] as i64);
            let mut tbl = [[[0u64; 2]; 16]; 35];
            let mut tmp8 = [[0u64; 2]; 8];

            for b in 0..5usize {
                let mut a3_0 = [0u64; 8];
                for l in 0..8usize {
                    let c = (b * 8 + l).min(34) as u32;
                    a3_0[l] = c.swap_bytes() as u64;
                }
                let v_c = _mm512_loadu_si512(a3_0.as_ptr() as *const __m512i);
                let (mut v0, mut v1) = hash_f_8way_avx512(self.pk_seed, adrs0, adrs1, prf_a2, v_c, v_sk0, v_sk1);
                store_8_shake(v0, v1, &mut tmp8);
                for l in 0..8usize {
                    if b * 8 + l < 35 {
                        tbl[b * 8 + l][0] = tmp8[l];
                    }
                }
                for step in 0..15u32 {
                    let v_s = _mm512_set1_epi64(((step.swap_bytes() as u64) << 32) as i64);
                    let a3 = _mm512_or_si512(v_c, v_s);
                    (v0, v1) = hash_f_8way_avx512(self.pk_seed, adrs0, adrs1, hash_a2, a3, v0, v1);
                    store_8_shake(v0, v1, &mut tmp8);
                    for l in 0..8usize {
                        if b * 8 + l < 35 {
                            tbl[b * 8 + l][step as usize + 1] = tmp8[l];
                        }
                    }
                }
            }
            tbl
        }
    }

    pub fn wots_pkgen_3leaves(&self, sk_seed: ShakeNode, layer: u8, tree: u64, base_leaf: u32) -> [ShakeNode; 3] {
        [
            self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf),
            self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 1),
            self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 2),
        ]
    }

    pub fn wots_pkgen_3leaves_capture(
        &self,
        sk_seed: ShakeNode,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        capture_lane: usize,
        out_table: &mut [[ShakeNode; 16]; 35],
    ) -> [ShakeNode; 3] {
        *out_table = self.wots_chain_table(sk_seed, layer, tree, base_leaf + capture_lane as u32);
        self.wots_pkgen_3leaves(sk_seed, layer, tree, base_leaf)
    }

    pub fn wots_pkgen_2leaves(
        &self,
        sk_seed: ShakeNode,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
    ) -> [ShakeNode; 2] {
        if let Some((cap_lane, tbl)) = capture {
            *tbl = self.wots_chain_table(sk_seed, layer, tree, base_leaf + cap_lane as u32);
        }
        [
            self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf),
            self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 1),
        ]
    }

    /// 8-lane AVX-512 LPT dynamic-refill `wots_pkFromSig`!
    pub fn wots_pk_from_sig_fast(
        &self,
        sig: &[ShakeNode; 35],
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> ShakeNode {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.wots_pk_from_sig_avx512(sig, lens, layer, tree, leaf) }
        } else {
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut ends = *sig;
            for c in 0..35usize {
                let mut v = sig[c];
                for s in lens[c]..15 {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c as u32, s as u32, v);
                }
                ends[c] = v;
            }
            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn wots_pk_from_sig_avx512(
        &self,
        sig: &[ShakeNode; 35],
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> ShakeNode {
        unsafe {
            let adrs0 = (layer as u64) << 24;
            let adrs1 = tree.swap_bytes();
            let hash_a2 = ((ADRS_WOTS_HASH as u64) << 24) | ((leaf.swap_bytes() as u64) << 32);
            let v_hash_a2 = _mm512_set1_epi64(hash_a2 as i64);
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

            let mut lane_c = [0u32; 8];
            let mut lane_s = [0u8; 8];
            let mut lane_rem = [0u8; 8];
            let mut lane_v = [[0u64; 2]; 8];
            let mut next = 0usize;

            for l in 0..8usize {
                if next < total {
                    let c = order[next] as usize;
                    next += 1;
                    lane_c[l] = c as u32;
                    lane_s[l] = lens[c];
                    lane_rem[l] = 15 - lens[c];
                    lane_v[l] = sig[c];
                }
            }

            loop {
                let mut active = 0usize;
                let mut min_rem = 255u8;
                for l in 0..8usize {
                    if lane_rem[l] > 0 {
                        active += 1;
                        if lane_rem[l] < min_rem {
                            min_rem = lane_rem[l];
                        }
                    }
                }
                if active == 0 {
                    break;
                }
                if active == 1 {
                    for l in 0..8usize {
                        if lane_rem[l] > 0 {
                            let mut v = lane_v[l];
                            for s in lane_s[l]..15 {
                                v = self.hash_f([adrs0, adrs1, hash_a2], lane_c[l], s as u32, v);
                            }
                            ends[lane_c[l] as usize] = v;
                        }
                    }
                    break;
                }

                let (mut v0, mut v1) = load_8_shake(&lane_v);
                for step_off in 0..min_rem {
                    let mut a3_arr = [0u64; 8];
                    for l in 0..8usize {
                        let s = (lane_s[l] + step_off) as u32;
                        a3_arr[l] = (lane_c[l].swap_bytes() as u64) | ((s.swap_bytes() as u64) << 32);
                    }
                    let a3 = _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i);
                    (v0, v1) = hash_f_8way_avx512(self.pk_seed, adrs0, adrs1, v_hash_a2, a3, v0, v1);
                }
                store_8_shake(v0, v1, &mut lane_v);

                for l in 0..8usize {
                    if lane_rem[l] > 0 {
                        lane_s[l] += min_rem;
                        lane_rem[l] -= min_rem;
                        if lane_rem[l] == 0 {
                            ends[lane_c[l] as usize] = lane_v[l];
                            if next < total {
                                let c = order[next] as usize;
                                next += 1;
                                lane_c[l] = c as u32;
                                lane_s[l] = lens[c];
                                lane_rem[l] = 15 - lens[c];
                                lane_v[l] = sig[c];
                            }
                        }
                    }
                }
            }
            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }
    }

    pub fn wots_sign_fast(
        &self,
        sk_seed: ShakeNode,
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> [ShakeNode; 35] {
        if std::is_x86_feature_detected!("avx512f") {
            let tbl = unsafe { self.wots_chain_table_avx512(sk_seed, layer, tree, leaf) };
            let mut sig = [[0u64; 2]; 35];
            for c in 0..35 {
                sig[c] = tbl[c][lens[c] as usize];
            }
            sig
        } else {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut sig = [[0u64; 2]; 35];
            for c in 0..35usize {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c as u32, 0, sk_seed);
                for s in 0..lens[c] {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c as u32, s as u32, v);
                }
                sig[c] = v;
            }
            sig
        }
    }

    /// 8-way AVX-512 zero-allocation stack-streaming FORS tree!
    pub fn fors_tree_stack(
        &self,
        sk_seed: ShakeNode,
        adrs_prf: [u64; 3],
        adrs_tree: [u64; 3],
        height: usize,
        base_idx: u32,
        target_local: u32,
    ) -> (ShakeNode, [ShakeNode; 12], ShakeNode) {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                self.fors_tree_stack_avx512(sk_seed, adrs_prf, adrs_tree, height, base_idx, target_local)
            }
        } else {
            let num_leaves = 1usize << height;
            let mut level = vec![[0u64; 2]; num_leaves];
            let mut target_sk = [0u64; 2];
            for i in 0..num_leaves {
                let idx = base_idx + i as u32;
                let sk = self.hash_f(adrs_prf, 0, idx, sk_seed);
                if i == target_local as usize {
                    target_sk = sk;
                }
                level[i] = self.hash_f(adrs_tree, 0, idx, sk);
            }
            let mut auth = [[0u64; 2]; 12];
            let mut idx = target_local as usize;
            let mut level_base = base_idx;
            for h in 1..=height {
                auth[h - 1] = level[idx ^ 1];
                let next_len = level.len() / 2;
                level_base >>= 1;
                let mut next = vec![[0u64; 2]; next_len];
                for p in 0..next_len {
                    next[p] = self.hash_h(adrs_tree, h as u32, level_base + p as u32, level[2 * p], level[2 * p + 1]);
                }
                level = next;
                idx >>= 1;
            }
            (target_sk, auth, level[0])
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn fors_tree_stack_avx512(
        &self,
        sk_seed: ShakeNode,
        adrs_prf: [u64; 3],
        adrs_tree: [u64; 3],
        height: usize,
        base_idx: u32,
        target_local: u32,
    ) -> (ShakeNode, [ShakeNode; 12], ShakeNode) {
        unsafe {
            let num_leaves = 1usize << height;
            let target_global = base_idx + target_local;
            let target_u = target_local as usize;
            let mut target_sk = [0u64; 2];
            let mut auth = [[0u64; 2]; 12];

            let v_prf_a2 = _mm512_set1_epi64(adrs_prf[2] as i64);
            let v_tree_a2 = _mm512_set1_epi64(adrs_tree[2] as i64);
            let v_sk0 = _mm512_set1_epi64(sk_seed[0] as i64);
            let v_sk1 = _mm512_set1_epi64(sk_seed[1] as i64);

            let mut stack_node = [[0u64; 2]; 13];
            let mut stack_h = [0usize; 13];
            let mut sp = 0usize;

            let mut l0 = [[0u64; 2]; 16];
            let mut l1 = [[0u64; 2]; 8];
            let mut l2 = [[0u64; 2]; 8];
            let mut tmp8 = [[0u64; 2]; 8];

            let mut base = 0usize;
            while base < num_leaves {
                for half in 0..2usize {
                    let idx0 = base_idx + (base + half * 8) as u32;
                    let mut a3_arr = [0u64; 8];
                    for l in 0..8 {
                        a3_arr[l] = ((idx0 + l as u32).swap_bytes() as u64) << 32;
                    }
                    let a3 = _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i);
                    let (sk0, sk1) = hash_f_8way_avx512(
                        self.pk_seed,
                        adrs_prf[0],
                        adrs_prf[1],
                        v_prf_a2,
                        a3,
                        v_sk0,
                        v_sk1,
                    );
                    if target_global >= idx0 && target_global < idx0 + 8 {
                        store_8_shake(sk0, sk1, &mut tmp8);
                        target_sk = tmp8[(target_global - idx0) as usize];
                    }
                    let (lv0, lv1) = hash_f_8way_avx512(
                        self.pk_seed,
                        adrs_tree[0],
                        adrs_tree[1],
                        v_tree_a2,
                        a3,
                        sk0,
                        sk1,
                    );
                    store_8_shake(lv0, lv1, &mut tmp8);
                    l0[half * 8..half * 8 + 8].copy_from_slice(&tmp8);
                }
                if (target_u ^ 1) >= base && (target_u ^ 1) < base + 16 {
                    auth[0] = l0[(target_u ^ 1) - base];
                }

                // Height 1: 16 -> 8 in ONE 8-way AVX-512 H call!
                let h1_base = (base_idx + base as u32) >> 1;
                let h1_sw = 1u32.swap_bytes() as u64;
                let mut a3_arr = [0u64; 8];
                let mut lefts = [[0u64; 2]; 8];
                let mut rights = [[0u64; 2]; 8];
                for p in 0..8 {
                    a3_arr[p] = h1_sw | (((h1_base + p as u32).swap_bytes() as u64) << 32);
                    lefts[p] = l0[2 * p];
                    rights[p] = l0[2 * p + 1];
                }
                let (lv0, lv1) = load_8_shake(&lefts);
                let (rv0, rv1) = load_8_shake(&rights);
                let (o0, o1) = hash_h_8way_avx512(
                    self.pk_seed,
                    adrs_tree,
                    _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i),
                    lv0,
                    lv1,
                    rv0,
                    rv1,
                );
                store_8_shake(o0, o1, &mut l1);
                let t1_sib = (target_u >> 1) ^ 1;
                if t1_sib >= (base >> 1) && t1_sib < (base >> 1) + 8 {
                    auth[1] = l1[t1_sib - (base >> 1)];
                }

                // Height 2: 8 -> 4 in ONE AVX-512 H call (4 lanes)
                let h2_base = (base_idx + base as u32) >> 2;
                let h2_sw = 2u32.swap_bytes() as u64;
                for p in 0..4 {
                    a3_arr[p] = h2_sw | (((h2_base + p as u32).swap_bytes() as u64) << 32);
                    lefts[p] = l1[2 * p];
                    rights[p] = l1[2 * p + 1];
                }
                let (lv0, lv1) = load_8_shake(&lefts);
                let (rv0, rv1) = load_8_shake(&rights);
                let (o0, o1) = hash_h_8way_avx512(
                    self.pk_seed,
                    adrs_tree,
                    _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i),
                    lv0,
                    lv1,
                    rv0,
                    rv1,
                );
                store_8_shake(o0, o1, &mut l2);
                let t2_sib = (target_u >> 2) ^ 1;
                if t2_sib >= (base >> 2) && t2_sib < (base >> 2) + 4 {
                    auth[2] = l2[t2_sib - (base >> 2)];
                }

                // Height 3: 4 -> 2, Height 4: 2 -> 1
                let h3_base = (base_idx + base as u32) >> 3;
                let n3_0 = self.hash_h(adrs_tree, 3, h3_base, l2[0], l2[1]);
                let n3_1 = self.hash_h(adrs_tree, 3, h3_base + 1, l2[2], l2[3]);
                let t3_sib = (target_u >> 3) ^ 1;
                if t3_sib == (base >> 3) {
                    auth[3] = n3_0;
                } else if t3_sib == (base >> 3) + 1 {
                    auth[3] = n3_1;
                }

                let h4_idx = (base_idx + base as u32) >> 4;
                let mut cur = self.hash_h(adrs_tree, 4, h4_idx, n3_0, n3_1);
                let mut cur_h = 4usize;
                let mut cur_local = base >> 4;
                if cur_local == ((target_u >> 4) ^ 1) {
                    auth[4] = cur;
                }

                while sp > 0 && stack_h[sp - 1] == cur_h {
                    sp -= 1;
                    let left = stack_node[sp];
                    cur_h += 1;
                    cur_local >>= 1;
                    let global_idx = (base_idx >> cur_h) + cur_local as u32;
                    cur = self.hash_h(adrs_tree, cur_h as u32, global_idx, left, cur);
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

    pub fn fors_verify_3trees_fast(
        &self,
        adrs_tree: [u64; 3],
        height: usize,
        mut idxs: [u32; 3],
        sks: [ShakeNode; 3],
        sig: &[u8],
        base_pos: [usize; 3],
    ) -> [ShakeNode; 3] {
        let mut nodes = [
            self.hash_f(adrs_tree, 0, idxs[0], sks[0]),
            self.hash_f(adrs_tree, 0, idxs[1], sks[1]),
            self.hash_f(adrs_tree, 0, idxs[2], sks[2]),
        ];
        for h in 1..=height {
            for l in 0..3 {
                let a_off = base_pos[l] + h * 16;
                let auth = bytes_to_shake_node(sig[a_off..a_off + 16].try_into().unwrap());
                let is_right = (idxs[l] & 1) == 1;
                idxs[l] >>= 1;
                nodes[l] = if is_right {
                    self.hash_h(adrs_tree, h as u32, idxs[l], auth, nodes[l])
                } else {
                    self.hash_h(adrs_tree, h as u32, idxs[l], nodes[l], auth)
                };
            }
        }
        nodes
    }
}
