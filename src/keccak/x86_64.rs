#![allow(unsafe_op_in_unsafe_fn)]
//! Native `x86_64` AVX-512 8-way vertical `Keccak-f[1600]` backend for FIPS 205
//! `SLH-DSA-SHAKE-128{s,f}` (runtime-dispatched via `is_x86_feature_detected!("avx512f")`).
//!
//! Keeps all 25 lanes across 8 independent `Keccak-f[1600]` states in 25 of 32 `zmm` registers
//! (zero stack spills!), using 1-cycle `vpternlogq(0x96)` for Theta 3-way XOR, in-place
//! 24-cycle `_mm512_rol_epi64` for Rho+Pi, and 1-cycle `vpternlogq(0xD2)` for Chi!

use super::{
    KECCAK_RC, ShakeContext, ShakeNode, bytes_to_shake_node, shake_adrs_lanes,
};
use crate::params::{ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF};

use core::arch::x86_64::*;

macro_rules! keccak_8way_round_tm {
    ($a0:ident,$a1:ident,$a2:ident,$a3:ident,$a4:ident,
     $a5:ident,$a6:ident,$a7:ident,$a8:ident,$a9:ident,
     $a10:ident,$a11:ident,$a12:ident,$a13:ident,$a14:ident,
     $a15:ident,$a16:ident,$a17:ident,$a18:ident,$a19:ident,
     $a20:ident,$a21:ident,$a22:ident,$a23:ident,$a24:ident,
     $rc:expr) => {{
        let c0 = _mm512_ternarylogic_epi64($a0, $a5, _mm512_ternarylogic_epi64($a10, $a15, $a20, 0x96), 0x96);
        let c1 = _mm512_ternarylogic_epi64($a1, $a6, _mm512_ternarylogic_epi64($a11, $a16, $a21, 0x96), 0x96);
        let c2 = _mm512_ternarylogic_epi64($a2, $a7, _mm512_ternarylogic_epi64($a12, $a17, $a22, 0x96), 0x96);
        let c3 = _mm512_ternarylogic_epi64($a3, $a8, _mm512_ternarylogic_epi64($a13, $a18, $a23, 0x96), 0x96);
        let c4 = _mm512_ternarylogic_epi64($a4, $a9, _mm512_ternarylogic_epi64($a14, $a19, $a24, 0x96), 0x96);

        let r0 = _mm512_rol_epi64(c1, 1);
        let r1 = _mm512_rol_epi64(c2, 1);
        let r2 = _mm512_rol_epi64(c3, 1);
        let r3 = _mm512_rol_epi64(c4, 1);
        let r4 = _mm512_rol_epi64(c0, 1);

        // Theta-merged Rho+Pi: fold d_x = c_{x-1} ^ r_x directly into vpternlogq(0x96) (90 uops/round!).
        $a0 = _mm512_ternarylogic_epi64($a0, c4, r0, 0x96);
        let t = $a1;
        $a1  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a6,  c0, r1, 0x96), 44);
        $a6  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a9,  c3, r4, 0x96), 20);
        $a9  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a22, c1, r2, 0x96), 61);
        $a22 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a14, c3, r4, 0x96), 39);
        $a14 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a20, c4, r0, 0x96), 18);
        $a20 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a2,  c1, r2, 0x96), 62);
        $a2  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a12, c1, r2, 0x96), 43);
        $a12 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a13, c2, r3, 0x96), 25);
        $a13 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a19, c3, r4, 0x96), 8);
        $a19 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a23, c2, r3, 0x96), 56);
        $a23 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a15, c4, r0, 0x96), 41);
        $a15 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a4,  c3, r4, 0x96), 27);
        $a4  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a24, c3, r4, 0x96), 14);
        $a24 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a21, c0, r1, 0x96), 2);
        $a21 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a8,  c2, r3, 0x96), 55);
        $a8  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a16, c0, r1, 0x96), 45);
        $a16 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a5,  c4, r0, 0x96), 36);
        $a5  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a3,  c2, r3, 0x96), 28);
        $a3  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a18, c2, r3, 0x96), 21);
        $a18 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a17, c1, r2, 0x96), 15);
        $a17 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a11, c0, r1, 0x96), 10);
        $a11 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a7,  c1, r2, 0x96), 6);
        $a7  = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a10, c4, r0, 0x96), 3);
        $a10 = _mm512_rol_epi64(_mm512_ternarylogic_epi64(t,    c0, r1, 0x96), 1);

        macro_rules! chi_row {
            ($x0:ident, $x1:ident, $x2:ident, $x3:ident, $x4:ident) => {{
                let t0 = _mm512_ternarylogic_epi64($x0, $x1, $x2, 0xD2);
                let t1 = _mm512_ternarylogic_epi64($x1, $x2, $x3, 0xD2);
                $x2 = _mm512_ternarylogic_epi64($x2, $x3, $x4, 0xD2);
                $x3 = _mm512_ternarylogic_epi64($x3, $x4, $x0, 0xD2);
                $x4 = _mm512_ternarylogic_epi64($x4, $x0, $x1, 0xD2);
                $x0 = t0;
                $x1 = t1;
            }};
        }
        chi_row!($a0, $a1, $a2, $a3, $a4);
        $a0 = _mm512_xor_si512($a0, _mm512_set1_epi64($rc as i64));
        chi_row!($a5, $a6, $a7, $a8, $a9);
        chi_row!($a10, $a11, $a12, $a13, $a14);
        chi_row!($a15, $a16, $a17, $a18, $a19);
        chi_row!($a20, $a21, $a22, $a23, $a24);
    }};
}

macro_rules! keccak_8way_r23_trunc {
    ($a0:ident,$a1:ident,$a2:ident,$a3:ident,$a4:ident,
     $a5:ident,$a6:ident,$a7:ident,$a8:ident,$a9:ident,
     $a10:ident,$a11:ident,$a12:ident,$a13:ident,$a14:ident,
     $a15:ident,$a16:ident,$a17:ident,$a18:ident,$a19:ident,
     $a20:ident,$a21:ident,$a22:ident,$a23:ident,$a24:ident) => {{
        let c0 = _mm512_ternarylogic_epi64($a0, $a5, _mm512_ternarylogic_epi64($a10, $a15, $a20, 0x96), 0x96);
        let c1 = _mm512_ternarylogic_epi64($a1, $a6, _mm512_ternarylogic_epi64($a11, $a16, $a21, 0x96), 0x96);
        let c2 = _mm512_ternarylogic_epi64($a2, $a7, _mm512_ternarylogic_epi64($a12, $a17, $a22, 0x96), 0x96);
        let c3 = _mm512_ternarylogic_epi64($a3, $a8, _mm512_ternarylogic_epi64($a13, $a18, $a23, 0x96), 0x96);
        let c4 = _mm512_ternarylogic_epi64($a4, $a9, _mm512_ternarylogic_epi64($a14, $a19, $a24, 0x96), 0x96);

        let r0 = _mm512_rol_epi64(c1, 1);
        let r1 = _mm512_rol_epi64(c2, 1);
        let r2 = _mm512_rol_epi64(c3, 1);
        let r3 = _mm512_rol_epi64(c4, 1);

        let b0 = _mm512_ternarylogic_epi64($a0, c4, r0, 0x96);
        let b1 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a6,  c0, r1, 0x96), 44);
        let b2 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a12, c1, r2, 0x96), 43);
        let b3 = _mm512_rol_epi64(_mm512_ternarylogic_epi64($a18, c2, r3, 0x96), 21);

        let out0 = _mm512_xor_si512(
            _mm512_ternarylogic_epi64(b0, b1, b2, 0xD2),
            _mm512_set1_epi64(KECCAK_RC[23] as i64),
        );
        let out1 = _mm512_ternarylogic_epi64(b1, b2, b3, 0xD2);
        (out0, out1)
    }};
}

/// Zero-spill Theta-merged 8-way vertical AVX-512 `Keccak-f[1600]` (90 ZMM uops/round).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn keccak_f1600_8way_avx512(st: &mut [__m512i; 25]) {
    let mut a0 = st[0]; let mut a1 = st[1]; let mut a2 = st[2]; let mut a3 = st[3]; let mut a4 = st[4];
    let mut a5 = st[5]; let mut a6 = st[6]; let mut a7 = st[7]; let mut a8 = st[8]; let mut a9 = st[9];
    let mut a10 = st[10]; let mut a11 = st[11]; let mut a12 = st[12]; let mut a13 = st[13]; let mut a14 = st[14];
    let mut a15 = st[15]; let mut a16 = st[16]; let mut a17 = st[17]; let mut a18 = st[18]; let mut a19 = st[19];
    let mut a20 = st[20]; let mut a21 = st[21]; let mut a22 = st[22]; let mut a23 = st[23]; let mut a24 = st[24];

    for &rc in &KECCAK_RC {
        keccak_8way_round_tm!(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14,
            a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, rc
        );
    }

    st[0] = a0; st[1] = a1; st[2] = a2; st[3] = a3; st[4] = a4;
    st[5] = a5; st[6] = a6; st[7] = a7; st[8] = a8; st[9] = a9;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

/// 2-round ping-pong row-by-row `bmi1 + bmi2` single-state `Keccak-f[1600]`.
///
/// Uses `andnq` (BMI1) and non-destructive 3-operand `rorxq` (BMI2) while computing one 5-lane
/// output row at a time so only ~10 GPRs are live during Rho/Pi/Chi (zero 25-GPR register
/// thrashing, zero AVX-512 cross-lane shuffle bottlenecks). Benchmarks at 170 ns/perm on Zen 5
/// (1.24x faster than portable scalar and faster than OpenSSL's hand-written AVX-512 ASM).
#[target_feature(enable = "bmi1", enable = "bmi2")]
pub(crate) unsafe fn keccak_f1600_1way_bmi(st: &mut [u64; 25]) {
    macro_rules! round {
        ($src:ident, $dst:ident, $rc:expr) => {{
            let c0 = $src[0] ^ $src[5] ^ $src[10] ^ $src[15] ^ $src[20];
            let c1 = $src[1] ^ $src[6] ^ $src[11] ^ $src[16] ^ $src[21];
            let c2 = $src[2] ^ $src[7] ^ $src[12] ^ $src[17] ^ $src[22];
            let c3 = $src[3] ^ $src[8] ^ $src[13] ^ $src[18] ^ $src[23];
            let c4 = $src[4] ^ $src[9] ^ $src[14] ^ $src[19] ^ $src[24];
            let d0 = c4 ^ c1.rotate_left(1);
            let d1 = c0 ^ c2.rotate_left(1);
            let d2 = c1 ^ c3.rotate_left(1);
            let d3 = c2 ^ c4.rotate_left(1);
            let d4 = c3 ^ c0.rotate_left(1);

            let b0 = $src[0] ^ d0;
            let b1 = ($src[6] ^ d1).rotate_left(44);
            let b2 = ($src[12] ^ d2).rotate_left(43);
            let b3 = ($src[18] ^ d3).rotate_left(21);
            let b4 = ($src[24] ^ d4).rotate_left(14);
            $dst[0] = b0 ^ ((!b1) & b2) ^ $rc;
            $dst[1] = b1 ^ ((!b2) & b3);
            $dst[2] = b2 ^ ((!b3) & b4);
            $dst[3] = b3 ^ ((!b4) & b0);
            $dst[4] = b4 ^ ((!b0) & b1);

            let b0 = ($src[3] ^ d3).rotate_left(28);
            let b1 = ($src[9] ^ d4).rotate_left(20);
            let b2 = ($src[10] ^ d0).rotate_left(3);
            let b3 = ($src[16] ^ d1).rotate_left(45);
            let b4 = ($src[22] ^ d2).rotate_left(61);
            $dst[5] = b0 ^ ((!b1) & b2);
            $dst[6] = b1 ^ ((!b2) & b3);
            $dst[7] = b2 ^ ((!b3) & b4);
            $dst[8] = b3 ^ ((!b4) & b0);
            $dst[9] = b4 ^ ((!b0) & b1);

            let b0 = ($src[1] ^ d1).rotate_left(1);
            let b1 = ($src[7] ^ d2).rotate_left(6);
            let b2 = ($src[13] ^ d3).rotate_left(25);
            let b3 = ($src[19] ^ d4).rotate_left(8);
            let b4 = ($src[20] ^ d0).rotate_left(18);
            $dst[10] = b0 ^ ((!b1) & b2);
            $dst[11] = b1 ^ ((!b2) & b3);
            $dst[12] = b2 ^ ((!b3) & b4);
            $dst[13] = b3 ^ ((!b4) & b0);
            $dst[14] = b4 ^ ((!b0) & b1);

            let b0 = ($src[4] ^ d4).rotate_left(27);
            let b1 = ($src[5] ^ d0).rotate_left(36);
            let b2 = ($src[11] ^ d1).rotate_left(10);
            let b3 = ($src[17] ^ d2).rotate_left(15);
            let b4 = ($src[23] ^ d3).rotate_left(56);
            $dst[15] = b0 ^ ((!b1) & b2);
            $dst[16] = b1 ^ ((!b2) & b3);
            $dst[17] = b2 ^ ((!b3) & b4);
            $dst[18] = b3 ^ ((!b4) & b0);
            $dst[19] = b4 ^ ((!b0) & b1);

            let b0 = ($src[2] ^ d2).rotate_left(62);
            let b1 = ($src[8] ^ d3).rotate_left(55);
            let b2 = ($src[14] ^ d4).rotate_left(39);
            let b3 = ($src[15] ^ d0).rotate_left(41);
            let b4 = ($src[21] ^ d1).rotate_left(2);
            $dst[20] = b0 ^ ((!b1) & b2);
            $dst[21] = b1 ^ ((!b2) & b3);
            $dst[22] = b2 ^ ((!b3) & b4);
            $dst[23] = b3 ^ ((!b4) & b0);
            $dst[24] = b4 ^ ((!b0) & b1);
        }};
    }
    let mut a = *st;
    let mut b = [0u64; 25];
    let mut i = 0;
    while i < 24 {
        round!(a, b, KECCAK_RC[i]);
        round!(b, a, KECCAK_RC[i + 1]);
        i += 2;
    }
    *st = a;
}

/// Per-lane 8-way AVX-512 Keccak `F`/`PRF` (peeled sparse R0, 22 Theta-merged rounds, truncated R23).
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_8way_perlane_avx512(
    s0: __m512i,
    s1: __m512i,
    s2: __m512i,
    s3: __m512i,
    s4: __m512i,
    s5: __m512i,
    s6: __m512i,
    s7: __m512i,
) -> (__m512i, __m512i) {
    let s8 = _mm512_set1_epi64(0x1F);
    let s16 = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);

    let c0 = _mm512_xor_si512(s0, s5);
    let c1 = _mm512_ternarylogic_epi64(s1, s6, s16, 0x96);
    let c2 = _mm512_xor_si512(s2, s7);
    let c3 = _mm512_xor_si512(s3, s8);
    let c4 = s4;

    let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64(c1, 1));
    let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64(c2, 1));
    let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64(c3, 1));
    let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64(c4, 1));
    let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64(c0, 1));

    let mut a0  = _mm512_xor_si512(s0, d0);
    let mut a1  = _mm512_rol_epi64(_mm512_xor_si512(s6, d1), 44);
    let mut a6  = _mm512_rol_epi64(d4, 20);
    let mut a9  = _mm512_rol_epi64(d2, 61);
    let mut a22 = _mm512_rol_epi64(d4, 39);
    let mut a14 = _mm512_rol_epi64(d0, 18);
    let mut a20 = _mm512_rol_epi64(_mm512_xor_si512(s2, d2), 62);
    let mut a2  = _mm512_rol_epi64(d2, 43);
    let mut a12 = _mm512_rol_epi64(d3, 25);
    let mut a13 = _mm512_rol_epi64(d4, 8);
    let mut a19 = _mm512_rol_epi64(d3, 56);
    let mut a23 = _mm512_rol_epi64(d0, 41);
    let mut a15 = _mm512_rol_epi64(_mm512_xor_si512(s4, d4), 27);
    let mut a4  = _mm512_rol_epi64(d4, 14);
    let mut a24 = _mm512_rol_epi64(d1, 2);
    let mut a21 = _mm512_rol_epi64(_mm512_xor_si512(s8, d3), 55);
    let mut a8  = _mm512_rol_epi64(_mm512_xor_si512(s16, d1), 45);
    let mut a16 = _mm512_rol_epi64(_mm512_xor_si512(s5, d0), 36);
    let mut a5  = _mm512_rol_epi64(_mm512_xor_si512(s3, d3), 28);
    let mut a3  = _mm512_rol_epi64(d3, 21);
    let mut a18 = _mm512_rol_epi64(d2, 15);
    let mut a17 = _mm512_rol_epi64(d1, 10);
    let mut a11 = _mm512_rol_epi64(_mm512_xor_si512(s7, d2), 6);
    let mut a7  = _mm512_rol_epi64(d0, 3);
    let mut a10 = _mm512_rol_epi64(_mm512_xor_si512(s1, d1), 1);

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
    a0 = _mm512_xor_si512(a0, _mm512_set1_epi64(KECCAK_RC[0] as i64));
    chi_avx512!(a5, a6, a7, a8, a9);
    chi_avx512!(a10, a11, a12, a13, a14);
    chi_avx512!(a15, a16, a17, a18, a19);
    chi_avx512!(a20, a21, a22, a23, a24);

    for &rc in &KECCAK_RC[1..23] {
        keccak_8way_round_tm!(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14,
            a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, rc
        );
    }

    keccak_8way_r23_trunc!(
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14,
        a15, a16, a17, a18, a19, a20, a21, a22, a23, a24
    )
}

/// Per-lane 8-way AVX-512 Keccak `H` (peeled sparse R0, 22 Theta-merged rounds, truncated R23).
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_h_8way_perlane_avx512(
    s0: __m512i,
    s1: __m512i,
    s2: __m512i,
    s3: __m512i,
    s4: __m512i,
    s5: __m512i,
    s6: __m512i,
    s7: __m512i,
    s8: __m512i,
    s9: __m512i,
) -> (__m512i, __m512i) {
    let s10 = _mm512_set1_epi64(0x1F);
    let s16 = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);

    let c0 = _mm512_ternarylogic_epi64(s0, s5, s10, 0x96);
    let c1 = _mm512_ternarylogic_epi64(s1, s6, s16, 0x96);
    let c2 = _mm512_xor_si512(s2, s7);
    let c3 = _mm512_xor_si512(s3, s8);
    let c4 = _mm512_xor_si512(s4, s9);

    let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64(c1, 1));
    let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64(c2, 1));
    let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64(c3, 1));
    let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64(c4, 1));
    let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64(c0, 1));

    let mut a0  = _mm512_xor_si512(s0, d0);
    let mut a1  = _mm512_rol_epi64(_mm512_xor_si512(s6, d1), 44);
    let mut a6  = _mm512_rol_epi64(_mm512_xor_si512(s9, d4), 20);
    let mut a9  = _mm512_rol_epi64(d2, 61);
    let mut a22 = _mm512_rol_epi64(d4, 39);
    let mut a14 = _mm512_rol_epi64(d0, 18);
    let mut a20 = _mm512_rol_epi64(_mm512_xor_si512(s2, d2), 62);
    let mut a2  = _mm512_rol_epi64(d2, 43);
    let mut a12 = _mm512_rol_epi64(d3, 25);
    let mut a13 = _mm512_rol_epi64(d4, 8);
    let mut a19 = _mm512_rol_epi64(d3, 56);
    let mut a23 = _mm512_rol_epi64(d0, 41);
    let mut a15 = _mm512_rol_epi64(_mm512_xor_si512(s4, d4), 27);
    let mut a4  = _mm512_rol_epi64(d4, 14);
    let mut a24 = _mm512_rol_epi64(d1, 2);
    let mut a21 = _mm512_rol_epi64(_mm512_xor_si512(s8, d3), 55);
    let mut a8  = _mm512_rol_epi64(_mm512_xor_si512(s16, d1), 45);
    let mut a16 = _mm512_rol_epi64(_mm512_xor_si512(s5, d0), 36);
    let mut a5  = _mm512_rol_epi64(_mm512_xor_si512(s3, d3), 28);
    let mut a3  = _mm512_rol_epi64(d3, 21);
    let mut a18 = _mm512_rol_epi64(d2, 15);
    let mut a17 = _mm512_rol_epi64(d1, 10);
    let mut a11 = _mm512_rol_epi64(_mm512_xor_si512(s7, d2), 6);
    let mut a7  = _mm512_rol_epi64(_mm512_xor_si512(s10, d0), 3);
    let mut a10 = _mm512_rol_epi64(_mm512_xor_si512(s1, d1), 1);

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
    a0 = _mm512_xor_si512(a0, _mm512_set1_epi64(KECCAK_RC[0] as i64));
    chi_avx512!(a5, a6, a7, a8, a9);
    chi_avx512!(a10, a11, a12, a13, a14);
    chi_avx512!(a15, a16, a17, a18, a19);
    chi_avx512!(a20, a21, a22, a23, a24);

    for &rc in &KECCAK_RC[1..23] {
        keccak_8way_round_tm!(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14,
            a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, rc
        );
    }

    keccak_8way_r23_trunc!(
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14,
        a15, a16, a17, a18, a19, a20, a21, a22, a23, a24
    )
}

/// Specialized 8-way AVX-512 `Keccak-f[1600]` for single-block `F`/`PRF` (broadcast `pk_seed`/`adrs0..1`).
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
        hash_f_8way_perlane_avx512(
            _mm512_set1_epi64(pk_seed[0] as i64),
            _mm512_set1_epi64(pk_seed[1] as i64),
            _mm512_set1_epi64(adrs0 as i64),
            _mm512_set1_epi64(adrs1 as i64),
            adrs2,
            adrs3,
            inp0,
            inp1,
        )
    }
}

/// Specialized 8-way AVX-512 `Keccak-f[1600]` for single-block `H` (broadcast `pk_seed`/`adrs0..2`).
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
        hash_h_8way_perlane_avx512(
            _mm512_set1_epi64(pk_seed[0] as i64),
            _mm512_set1_epi64(pk_seed[1] as i64),
            _mm512_set1_epi64(adrs02[0] as i64),
            _mm512_set1_epi64(adrs02[1] as i64),
            _mm512_set1_epi64(adrs02[2] as i64),
            adrs3,
            l0,
            l1,
            r0,
            r1,
        )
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
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + i as u32);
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

            let z = _mm512_setzero_si512();
            // Keep chain ends directly in ZMM vector columns (eliminates all 35x8 scatter/gather transposes!).
            let mut ends0 = [z; 35];
            let mut ends1 = [z; 35];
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
                ends0[c as usize] = v0;
                ends1[c as usize] = v1;
            }

            // 8-way AVX-512 T_35 (5 Keccak-f[1600] blocks for all 8 leaves directly from ZMM columns!)
            let mut st = [z; 25];
            st[0] = _mm512_set1_epi64(self.pk_seed[0] as i64);
            st[1] = _mm512_set1_epi64(self.pk_seed[1] as i64);
            st[2] = _mm512_set1_epi64(adrs0 as i64);
            st[3] = _mm512_set1_epi64(adrs1 as i64);
            st[4] = _mm512_loadu_si512(pk_a2.as_ptr() as *const __m512i);
            st[5] = z;

            let mut lane = 6usize;
            for c in 0..35usize {
                st[lane] = _mm512_xor_si512(st[lane], ends0[c]);
                lane += 1;
                if lane == 17 {
                    keccak_f1600_8way_avx512(&mut st);
                    lane = 0;
                }
                st[lane] = _mm512_xor_si512(st[lane], ends1[c]);
                lane += 1;
                if lane == 17 {
                    keccak_f1600_8way_avx512(&mut st);
                    lane = 0;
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
            for (c, row) in tbl.iter_mut().enumerate() {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c as u32, 0, sk_seed);
                row[0] = v;
                for s in 0..15usize {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c as u32, s as u32, v);
                    row[s + 1] = v;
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
                for (l, slot) in a3_0.iter_mut().enumerate() {
                    let c = (b * 8 + l).min(34) as u32;
                    *slot = c.swap_bytes() as u64;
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
                for (c, &len) in lens.iter().enumerate() {
                    if len == target_len {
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
                for &rem in &lane_rem {
                    if rem > 0 {
                        active += 1;
                        if rem < min_rem {
                            min_rem = rem;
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
            for (i, slot) in level.iter_mut().enumerate() {
                let idx = base_idx + i as u32;
                let sk = self.hash_f(adrs_prf, 0, idx, sk_seed);
                if i == target_local as usize {
                    target_sk = sk;
                }
                *slot = self.hash_f(adrs_tree, 0, idx, sk);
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
    unsafe fn fors_subtree_le9_avx512(
        &self,
        sk_seed: ShakeNode,
        adrs_prf: [u64; 3],
        adrs_tree: [u64; 3],
        height: usize,
        base_idx: u32,
        target_local: Option<u32>,
    ) -> (ShakeNode, [ShakeNode; 12], ShakeNode) {
        unsafe {
            let num_leaves = 1usize << height;
            debug_assert!(num_leaves <= 512);
            let mut target_sk = [0u64; 2];
            let mut auth = [[0u64; 2]; 12];

            let v_prf_a2 = _mm512_set1_epi64(adrs_prf[2] as i64);
            let v_tree_a2 = _mm512_set1_epi64(adrs_tree[2] as i64);
            let v_sk0 = _mm512_set1_epi64(sk_seed[0] as i64);
            let v_sk1 = _mm512_set1_epi64(sk_seed[1] as i64);

            let mut level = [[0u64; 2]; 512];
            let mut tmp8 = [[0u64; 2]; 8];
            let target_global = target_local.map(|t| base_idx + t);

            // Height 0: 100% 8-way AVX-512 leaf PRF + F into L1d-resident 8 KB stack buffer.
            let mut base = 0usize;
            while base < num_leaves {
                let idx0 = base_idx + base as u32;
                let mut a3_arr = [0u64; 8];
                for (l, slot) in a3_arr.iter_mut().enumerate() {
                    *slot = ((idx0 + l as u32).swap_bytes() as u64) << 32;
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
                if let Some(tg) = target_global
                    && tg >= idx0
                    && tg < idx0 + 8
                {
                    store_8_shake(sk0, sk1, &mut tmp8);
                    target_sk = tmp8[(tg - idx0) as usize];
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
                level[base..base + 8].copy_from_slice(&tmp8);
                base += 8;
            }

            // Bottom-up 8-way AVX-512 Merkle reduction in-place (99.5% full 8-way lanes!).
            let mut width = num_leaves;
            let mut level_base = base_idx;
            let mut idx_opt = target_local.map(|t| t as usize);
            let mut lefts = [[0u64; 2]; 8];
            let mut rights = [[0u64; 2]; 8];
            let mut a3_arr = [0u64; 8];
            for h in 1..=height {
                if let Some(ref mut idx) = idx_opt {
                    auth[h - 1] = level[*idx ^ 1];
                    *idx >>= 1;
                }
                let next_len = width >> 1;
                level_base >>= 1;
                let h_sw = (h as u32).swap_bytes() as u64;
                if next_len >= 8 {
                    let mut p = 0usize;
                    while p < next_len {
                        for l in 0..8 {
                            a3_arr[l] = h_sw | (((level_base + (p + l) as u32).swap_bytes() as u64) << 32);
                            lefts[l] = level[2 * (p + l)];
                            rights[l] = level[2 * (p + l) + 1];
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
                        store_8_shake(o0, o1, &mut tmp8);
                        level[p..p + 8].copy_from_slice(&tmp8);
                        p += 8;
                    }
                } else {
                    for p in 0..next_len {
                        level[p] = self.hash_h(
                            adrs_tree,
                            h as u32,
                            level_base + p as u32,
                            level[2 * p],
                            level[2 * p + 1],
                        );
                    }
                }
                width = next_len;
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
            if height <= 9 {
                return self.fors_subtree_le9_avx512(
                    sk_seed,
                    adrs_prf,
                    adrs_tree,
                    height,
                    base_idx,
                    Some(target_local),
                );
            }
            // Decompose height > 9 (e.g., 12 -> 8 subtrees of height 9) so every subtree stays in 8 KB L1d
            // and runs 99.5% pure 8-way AVX-512!
            let top_h = height - 9;
            let num_subs = 1usize << top_h;
            let target_sub = (target_local >> 9) as usize;
            let target_in_sub = target_local & 511;
            let mut target_sk = [0u64; 2];
            let mut auth = [[0u64; 2]; 12];
            let mut sub_roots = [[0u64; 2]; 8];
            for (s, slot) in sub_roots.iter_mut().enumerate().take(num_subs) {
                let tgt = if s == target_sub { Some(target_in_sub) } else { None };
                let (sk, sub_auth, root) = self.fors_subtree_le9_avx512(
                    sk_seed,
                    adrs_prf,
                    adrs_tree,
                    9,
                    base_idx + ((s as u32) << 9),
                    tgt,
                );
                if s == target_sub {
                    target_sk = sk;
                    auth[..9].copy_from_slice(&sub_auth[..9]);
                }
                *slot = root;
            }
            let mut width = num_subs;
            let mut idx = target_sub;
            let mut level_base = base_idx >> 9;
            for h in 10..=height {
                auth[h - 1] = sub_roots[idx ^ 1];
                let next_len = width >> 1;
                level_base >>= 1;
                for p in 0..next_len {
                    sub_roots[p] = self.hash_h(
                        adrs_tree,
                        h as u32,
                        level_base + p as u32,
                        sub_roots[2 * p],
                        sub_roots[2 * p + 1],
                    );
                }
                width = next_len;
                idx >>= 1;
            }
            (target_sk, auth, sub_roots[0])
        }
    }

    /// Zero-allocation in-place 8-way AVX-512 XMSS Merkle reduction.
    pub fn xmss_merkle_inplace(
        &self,
        adrs02: [u64; 3],
        hp: usize,
        target_leaf: usize,
        leaves: &mut [ShakeNode],
        auth_out: &mut [ShakeNode],
    ) -> ShakeNode {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.xmss_merkle_inplace_avx512(adrs02, hp, target_leaf, leaves, auth_out) }
        } else {
            let mut width = leaves.len();
            let mut idx = target_leaf;
            for (h_idx, slot) in auth_out.iter_mut().enumerate().take(hp) {
                *slot = leaves[idx ^ 1];
                let next_len = width >> 1;
                let h = (h_idx + 1) as u32;
                for p in 0..next_len {
                    leaves[p] = self.hash_h(adrs02, h, p as u32, leaves[2 * p], leaves[2 * p + 1]);
                }
                width = next_len;
                idx >>= 1;
            }
            leaves[0]
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn xmss_merkle_inplace_avx512(
        &self,
        adrs02: [u64; 3],
        hp: usize,
        target_leaf: usize,
        leaves: &mut [ShakeNode],
        auth_out: &mut [ShakeNode],
    ) -> ShakeNode {
        unsafe {
            let mut width = leaves.len();
            let mut idx = target_leaf;
            let mut lefts = [[0u64; 2]; 8];
            let mut rights = [[0u64; 2]; 8];
            let mut a3_arr = [0u64; 8];
            let mut tmp8 = [[0u64; 2]; 8];
            for (h_idx, slot) in auth_out.iter_mut().enumerate().take(hp) {
                *slot = leaves[idx ^ 1];
                let next_len = width >> 1;
                let h = (h_idx + 1) as u32;
                let h_sw = h.swap_bytes() as u64;
                if next_len >= 8 {
                    let mut p = 0usize;
                    while p < next_len {
                        for l in 0..8 {
                            a3_arr[l] = h_sw | ((((p + l) as u32).swap_bytes() as u64) << 32);
                            lefts[l] = leaves[2 * (p + l)];
                            rights[l] = leaves[2 * (p + l) + 1];
                        }
                        let (lv0, lv1) = load_8_shake(&lefts);
                        let (rv0, rv1) = load_8_shake(&rights);
                        let (o0, o1) = hash_h_8way_avx512(
                            self.pk_seed,
                            adrs02,
                            _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i),
                            lv0,
                            lv1,
                            rv0,
                            rv1,
                        );
                        store_8_shake(o0, o1, &mut tmp8);
                        leaves[p..p + 8].copy_from_slice(&tmp8);
                        p += 8;
                    }
                } else {
                    for p in 0..next_len {
                        leaves[p] = self.hash_h(adrs02, h, p as u32, leaves[2 * p], leaves[2 * p + 1]);
                    }
                }
                width = next_len;
                idx >>= 1;
            }
            leaves[0]
        }
    }

    /// Zero-allocation in-place 8-way AVX-512 Merkle reduction for a subtree starting at `base_idx`.
    pub fn xmss_merkle_subtree_inplace(
        &self,
        adrs02: [u64; 3],
        height: usize,
        base_idx: u32,
        target_local: Option<usize>,
        leaves: &mut [ShakeNode],
        auth_out: &mut [ShakeNode],
    ) -> ShakeNode {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                self.xmss_merkle_subtree_inplace_avx512(adrs02, height, base_idx, target_local, leaves, auth_out)
            }
        } else {
            let mut width = leaves.len();
            let mut idx_opt = target_local;
            let mut level_base = base_idx;
            for (h_idx, auth_slot) in auth_out.iter_mut().enumerate().take(height) {
                if let Some(ref mut idx) = idx_opt {
                    *auth_slot = leaves[*idx ^ 1];
                    *idx >>= 1;
                }
                let next_len = width >> 1;
                level_base >>= 1;
                let h = (h_idx + 1) as u32;
                for p in 0..next_len {
                    leaves[p] = self.hash_h(adrs02, h, level_base + p as u32, leaves[2 * p], leaves[2 * p + 1]);
                }
                width = next_len;
            }
            leaves[0]
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn xmss_merkle_subtree_inplace_avx512(
        &self,
        adrs02: [u64; 3],
        height: usize,
        base_idx: u32,
        target_local: Option<usize>,
        leaves: &mut [ShakeNode],
        auth_out: &mut [ShakeNode],
    ) -> ShakeNode {
        unsafe {
            let mut width = leaves.len();
            let mut idx_opt = target_local;
            let mut level_base = base_idx;
            let mut lefts = [[0u64; 2]; 8];
            let mut rights = [[0u64; 2]; 8];
            let mut a3_arr = [0u64; 8];
            let mut tmp8 = [[0u64; 2]; 8];
            for (h_idx, auth_slot) in auth_out.iter_mut().enumerate().take(height) {
                if let Some(ref mut idx) = idx_opt {
                    *auth_slot = leaves[*idx ^ 1];
                    *idx >>= 1;
                }
                let next_len = width >> 1;
                level_base >>= 1;
                let h = (h_idx + 1) as u32;
                let h_sw = h.swap_bytes() as u64;
                if next_len >= 8 {
                    let mut p = 0usize;
                    while p < next_len {
                        for l in 0..8 {
                            a3_arr[l] = h_sw | (((level_base + (p + l) as u32).swap_bytes() as u64) << 32);
                            lefts[l] = leaves[2 * (p + l)];
                            rights[l] = leaves[2 * (p + l) + 1];
                        }
                        let (lv0, lv1) = load_8_shake(&lefts);
                        let (rv0, rv1) = load_8_shake(&rights);
                        let (o0, o1) = hash_h_8way_avx512(
                            self.pk_seed,
                            adrs02,
                            _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i),
                            lv0,
                            lv1,
                            rv0,
                            rv1,
                        );
                        store_8_shake(o0, o1, &mut tmp8);
                        leaves[p..p + 8].copy_from_slice(&tmp8);
                        p += 8;
                    }
                } else {
                    for p in 0..next_len {
                        leaves[p] = self.hash_h(adrs02, h, level_base + p as u32, leaves[2 * p], leaves[2 * p + 1]);
                    }
                }
                width = next_len;
            }
            leaves[0]
        }
    }

    /// 8-way AVX-512 merge of top 3 FORS levels (14 trees x 8 height-9 subroots -> 14 roots + auths[9..12]).
    pub fn fors_merge_top3_14(
        &self,
        adrs_tree: [u64; 3],
        fors_indices: &[u32],
        subroots: &[ShakeNode; 14 * 8],
        auths_out: &mut [ShakeNode],
        roots_out: &mut [ShakeNode],
    ) {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.fors_merge_top3_14_avx512(adrs_tree, fors_indices, subroots, auths_out, roots_out) };
            return;
        }
        for t in 0..14usize {
            let mut nodes = [[0u64; 2]; 8];
            nodes.copy_from_slice(&subroots[t * 8..t * 8 + 8]);
            let mut idx = (fors_indices[t] >> 9) as usize;
            let mut level_base = (t as u32) << 3;
            let mut width = 8usize;
            for h in 10..=12usize {
                auths_out[t * 12 + (h - 1)] = nodes[idx ^ 1];
                let next_len = width >> 1;
                level_base >>= 1;
                for p in 0..next_len {
                    nodes[p] = self.hash_h(adrs_tree, h as u32, level_base + p as u32, nodes[2 * p], nodes[2 * p + 1]);
                }
                width = next_len;
                idx >>= 1;
            }
            roots_out[t] = nodes[0];
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn fors_merge_top3_14_avx512(
        &self,
        adrs_tree: [u64; 3],
        fors_indices: &[u32],
        subroots: &[ShakeNode; 14 * 8],
        auths_out: &mut [ShakeNode],
        roots_out: &mut [ShakeNode],
    ) {
        unsafe {
            let mut l10 = [[0u64; 2]; 14 * 4];
            let mut l11 = [[0u64; 2]; 14 * 2];
            let mut lefts = [[0u64; 2]; 8];
            let mut rights = [[0u64; 2]; 8];
            let mut a3 = [0u64; 8];
            let mut tmp8 = [[0u64; 2]; 8];

            for t in 0..14usize {
                let idx = (fors_indices[t] >> 9) as usize;
                auths_out[t * 12 + 9] = subroots[t * 8 + (idx ^ 1)];
            }
            // Height 10: 56 nodes = 7 full 8-way AVX-512 calls!
            let h10_sw = 10u32.swap_bytes() as u64;
            for blk in 0..7usize {
                for l in 0..8usize {
                    let g = blk * 8 + l;
                    a3[l] = h10_sw | (((g as u32).swap_bytes() as u64) << 32);
                    lefts[l] = subroots[2 * g];
                    rights[l] = subroots[2 * g + 1];
                }
                let (lv0, lv1) = load_8_shake(&lefts);
                let (rv0, rv1) = load_8_shake(&rights);
                let (o0, o1) = hash_h_8way_avx512(
                    self.pk_seed,
                    adrs_tree,
                    _mm512_loadu_si512(a3.as_ptr() as *const __m512i),
                    lv0,
                    lv1,
                    rv0,
                    rv1,
                );
                store_8_shake(o0, o1, &mut tmp8);
                l10[blk * 8..blk * 8 + 8].copy_from_slice(&tmp8);
            }
            for t in 0..14usize {
                let idx = (fors_indices[t] >> 10) as usize;
                auths_out[t * 12 + 10] = l10[t * 4 + (idx ^ 1)];
            }
            // Height 11: 28 nodes = 4 AVX-512 calls!
            let h11_sw = 11u32.swap_bytes() as u64;
            for blk in 0..4usize {
                for l in 0..8usize {
                    let g = (blk * 8 + l).min(27);
                    a3[l] = h11_sw | (((g as u32).swap_bytes() as u64) << 32);
                    lefts[l] = l10[2 * g];
                    rights[l] = l10[2 * g + 1];
                }
                let (lv0, lv1) = load_8_shake(&lefts);
                let (rv0, rv1) = load_8_shake(&rights);
                let (o0, o1) = hash_h_8way_avx512(
                    self.pk_seed,
                    adrs_tree,
                    _mm512_loadu_si512(a3.as_ptr() as *const __m512i),
                    lv0,
                    lv1,
                    rv0,
                    rv1,
                );
                store_8_shake(o0, o1, &mut tmp8);
                let take = (28 - blk * 8).min(8);
                l11[blk * 8..blk * 8 + take].copy_from_slice(&tmp8[..take]);
            }
            for t in 0..14usize {
                let idx = (fors_indices[t] >> 11) as usize;
                auths_out[t * 12 + 11] = l11[t * 2 + (idx ^ 1)];
            }
            // Height 12: 14 roots = 2 AVX-512 calls!
            let h12_sw = 12u32.swap_bytes() as u64;
            for blk in 0..2usize {
                for l in 0..8usize {
                    let g = (blk * 8 + l).min(13);
                    a3[l] = h12_sw | (((g as u32).swap_bytes() as u64) << 32);
                    lefts[l] = l11[2 * g];
                    rights[l] = l11[2 * g + 1];
                }
                let (lv0, lv1) = load_8_shake(&lefts);
                let (rv0, rv1) = load_8_shake(&rights);
                let (o0, o1) = hash_h_8way_avx512(
                    self.pk_seed,
                    adrs_tree,
                    _mm512_loadu_si512(a3.as_ptr() as *const __m512i),
                    lv0,
                    lv1,
                    rv0,
                    rv1,
                );
                store_8_shake(o0, o1, &mut tmp8);
                let take = (14 - blk * 8).min(8);
                roots_out[blk * 8..blk * 8 + take].copy_from_slice(&tmp8[..take]);
            }
        }
    }

    /// 8-way AVX-512 FORS path verifier walking up to 8 independent FORS trees simultaneously.
    #[allow(clippy::too_many_arguments)]
    pub fn fors_verify_8trees_fast(
        &self,
        adrs_tree: [u64; 3],
        height: usize,
        idxs: [u32; 8],
        sks: [ShakeNode; 8],
        sig: &[u8],
        base_pos: [usize; 8],
        count: usize,
    ) -> [ShakeNode; 8] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.fors_verify_8trees_avx512(adrs_tree, height, idxs, sks, sig, base_pos) }
        } else {
            let mut out = [[0u64; 2]; 8];
            for l in 0..count {
                let mut tree_idx = idxs[l];
                let mut node = self.hash_f(adrs_tree, 0, tree_idx, sks[l]);
                for h in 1..=height {
                    let a_off = base_pos[l] + h * 16;
                    let auth = bytes_to_shake_node(sig[a_off..a_off + 16].try_into().unwrap());
                    let is_right = (tree_idx & 1) == 1;
                    tree_idx >>= 1;
                    node = if is_right {
                        self.hash_h(adrs_tree, h as u32, tree_idx, auth, node)
                    } else {
                        self.hash_h(adrs_tree, h as u32, tree_idx, node, auth)
                    };
                }
                out[l] = node;
            }
            out
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn fors_verify_8trees_avx512(
        &self,
        adrs_tree: [u64; 3],
        height: usize,
        mut idxs: [u32; 8],
        sks: [ShakeNode; 8],
        sig: &[u8],
        base_pos: [usize; 8],
    ) -> [ShakeNode; 8] {
        unsafe {
            let v_a2 = _mm512_set1_epi64(adrs_tree[2] as i64);
            let mut a3_arr = [0u64; 8];
            for l in 0..8usize {
                a3_arr[l] = (idxs[l].swap_bytes() as u64) << 32;
            }
            let a3_0 = _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i);
            let (sk0, sk1) = load_8_shake(&sks);
            let (mut n0, mut n1) = hash_f_8way_avx512(
                self.pk_seed,
                adrs_tree[0],
                adrs_tree[1],
                v_a2,
                a3_0,
                sk0,
                sk1,
            );
            let mut auths = [[0u64; 2]; 8];
            for h in 1..=height {
                let h_sw = (h as u32).swap_bytes() as u64;
                let mut mask: u8 = 0;
                for l in 0..8usize {
                    let a_off = base_pos[l] + h * 16;
                    auths[l] = bytes_to_shake_node(sig[a_off..a_off + 16].try_into().unwrap());
                    if (idxs[l] & 1) == 1 {
                        mask |= 1u8 << l;
                    }
                    idxs[l] >>= 1;
                    a3_arr[l] = h_sw | ((idxs[l].swap_bytes() as u64) << 32);
                }
                let (au0, au1) = load_8_shake(&auths);
                let l0 = _mm512_mask_blend_epi64(mask, n0, au0);
                let l1 = _mm512_mask_blend_epi64(mask, n1, au1);
                let r0 = _mm512_mask_blend_epi64(mask, au0, n0);
                let r1 = _mm512_mask_blend_epi64(mask, au1, n1);
                let a3 = _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i);
                (n0, n1) = hash_h_8way_avx512(self.pk_seed, adrs_tree, a3, l0, l1, r0, r1);
            }
            let mut out = [[0u64; 2]; 8];
            store_8_shake(n0, n1, &mut out);
            out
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

/// Cross-signature 8-way lockstep AVX-512 FIPS 205 `SLH-DSA-SHAKE` batch verifier with
/// 15-bucket prefix-sweep WOTS+ compaction (0% step divergence, 100% vectorized FORS / T_k / T_35 / XMSS).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn verify_8sigs_avx512<P: crate::params::Sha2Cat1Params>(
    items: &[crate::params::VerifyItem<'_>; 8],
) -> [bool; 8] {
    use crate::keccak::shake_node_to_bytes;
    use crate::params::{ADRS_FORS_ROOTS, ADRS_FORS_TREE, ADRS_TREE, N};
    use crate::slh_shake::{h_msg_shake, parse_digest_shake_stack, wots_lengths_shake};

    let mut pk_seeds = [[0u64; 2]; 8];
    let mut pk_roots = [[0u8; 16]; 8];
    let mut idx_trees = [0u64; 8];
    let mut idx_leaves = [0u32; 8];
    let mut fors_indices = [[0u32; 33]; 8];
    let mut layers = [[(0u64, 0u32); 22]; 8];

    for l in 0..8usize {
        let (pk, ctx_bytes, msg, sig) = items[l];
        let mut pk_seed_b = [0u8; N];
        pk_seed_b.copy_from_slice(&pk[..16]);
        pk_roots[l].copy_from_slice(&pk[16..32]);
        pk_seeds[l] = bytes_to_shake_node(&pk_seed_b);

        let mut r = [0u8; N];
        r.copy_from_slice(&sig[..16]);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg_shake::<30>(&r, &pk_seed_b, &pk_roots[l], ctx_bytes, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &pk_seed_b, &pk_roots[l], ctx_bytes, msg));
        }
        let (it, il, fi, ly) = parse_digest_shake_stack::<P>(&digest_buf[..P::M]);
        idx_trees[l] = it;
        idx_leaves[l] = il;
        fors_indices[l] = fi;
        layers[l] = ly;
    }

    let (v_pk0, v_pk1) = load_8_shake(&pk_seeds);
    let z = _mm512_setzero_si512();

    // 1. Lockstep 8-signature FORS walk across K trees
    let mut f_a1 = [0u64; 8];
    let mut f_a2 = [0u64; 8];
    let mut fpk_a2 = [0u64; 8];
    for l in 0..8usize {
        f_a1[l] = idx_trees[l].swap_bytes();
        let il_sw = (idx_leaves[l].swap_bytes() as u64) << 32;
        f_a2[l] = ((ADRS_FORS_TREE as u64) << 24) | il_sw;
        fpk_a2[l] = ((ADRS_FORS_ROOTS as u64) << 24) | il_sw;
    }
    let v_f_a1 = _mm512_loadu_si512(f_a1.as_ptr() as *const __m512i);
    let v_f_a2 = _mm512_loadu_si512(f_a2.as_ptr() as *const __m512i);
    let v_fpk_a2 = _mm512_loadu_si512(fpk_a2.as_ptr() as *const __m512i);

    let mut fors_r0 = [z; 33];
    let mut fors_r1 = [z; 33];
    let tree_stride = (1 + P::A) * N;
    let mut sk_arr = [[0u64; 2]; 8];
    let mut auth_arr = [[0u64; 2]; 8];
    let mut tidx = [0u32; 8];
    let mut a3_arr = [0u64; 8];

    for t in 0..P::K {
        let base_off = N + t * tree_stride;
        for l in 0..8usize {
            let sig = items[l].3;
            sk_arr[l] = bytes_to_shake_node(sig[base_off..base_off + N].try_into().unwrap());
            tidx[l] = ((t as u32) << P::A) + fors_indices[l][t];
            a3_arr[l] = (tidx[l].swap_bytes() as u64) << 32;
        }
        let (sk0, sk1) = load_8_shake(&sk_arr);
        let a3_0 = _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i);
        let (mut n0, mut n1) = hash_f_8way_perlane_avx512(v_pk0, v_pk1, z, v_f_a1, v_f_a2, a3_0, sk0, sk1);
        for h in 1..=P::A {
            let h_sw = (h as u32).swap_bytes() as u64;
            let off = base_off + h * N;
            let mut mask: u8 = 0;
            for l in 0..8usize {
                let sig = items[l].3;
                auth_arr[l] = bytes_to_shake_node(sig[off..off + N].try_into().unwrap());
                if (tidx[l] & 1) == 1 {
                    mask |= 1u8 << l;
                }
                tidx[l] >>= 1;
                a3_arr[l] = h_sw | ((tidx[l].swap_bytes() as u64) << 32);
            }
            let (au0, au1) = load_8_shake(&auth_arr);
            let l0 = _mm512_mask_blend_epi64(mask, n0, au0);
            let l1 = _mm512_mask_blend_epi64(mask, n1, au1);
            let r0 = _mm512_mask_blend_epi64(mask, au0, n0);
            let r1 = _mm512_mask_blend_epi64(mask, au1, n1);
            let a3 = _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i);
            (n0, n1) = hash_h_8way_perlane_avx512(v_pk0, v_pk1, z, v_f_a1, v_f_a2, a3, l0, l1, r0, r1);
        }
        fors_r0[t] = n0;
        fors_r1[t] = n1;
    }

    // 2. Lockstep 8-signature T_k (FORS roots compression)
    let mut st = [z; 25];
    st[0] = v_pk0;
    st[1] = v_pk1;
    st[2] = z;
    st[3] = v_f_a1;
    st[4] = v_fpk_a2;
    st[5] = z;
    let mut lane = 6usize;
    for t in 0..P::K {
        st[lane] = _mm512_xor_si512(st[lane], fors_r0[t]);
        lane += 1;
        if lane == 17 {
            keccak_f1600_8way_avx512(&mut st);
            lane = 0;
        }
        st[lane] = _mm512_xor_si512(st[lane], fors_r1[t]);
        lane += 1;
        if lane == 17 {
            keccak_f1600_8way_avx512(&mut st);
            lane = 0;
        }
    }
    st[lane] = _mm512_xor_si512(st[lane], _mm512_set1_epi64(0x1F));
    st[16] = _mm512_xor_si512(st[16], _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64));
    keccak_f1600_8way_avx512(&mut st);
    let mut cur0 = st[0];
    let mut cur1 = st[1];

    // 3. Layer-by-layer hypertree walk: 15-bucket prefix-sweep WOTS+ -> lockstep T_35 -> lockstep XMSS auth
    let fors_bytes = N + P::K * tree_stride;
    let layer_stride = (35 + P::HP) * N;

    let mut cur_nodes = [[0u64; 2]; 8];
    let mut ends_arr = [[[0u64; 2]; 35]; 8];
    let mut b_off = [0usize; 15];
    let mut b_end = [0usize; 15];
    // Up to 280 active chains -> padded to 288 (36 x 8)
    let mut c_owner = [0u8; 288];
    let mut c_chain = [0u8; 288];
    let mut c_pk0 = [0u64; 288];
    let mut c_pk1 = [0u64; 288];
    let mut c_a1 = [0u64; 288];
    let mut c_a2 = [0u64; 288];
    let mut c_clo = [0u64; 288];
    let mut c_v0 = [0u64; 288];
    let mut c_v1 = [0u64; 288];

    #[allow(clippy::needless_range_loop)]
    for j in 0..P::D {
        let layer = j as u8;
        let a0_val = (layer as u64) << 24;
        let v_a0 = _mm512_set1_epi64(a0_val as i64);
        let layer_off = fors_bytes + j * layer_stride;

        store_8_shake(cur0, cur1, &mut cur_nodes);
        let mut all_lens = [[0u8; 35]; 8];
        let mut b_cnt = [0usize; 15];
        for l in 0..8usize {
            all_lens[l] = wots_lengths_shake(cur_nodes[l]);
            for &len_u8 in &all_lens[l] {
                let len = len_u8 as usize;
                if len < 15 {
                    b_cnt[len] += 1;
                }
            }
        }
        let mut acc = 0usize;
        for s in 0..15usize {
            b_off[s] = acc;
            acc += b_cnt[s];
            b_end[s] = acc;
        }
        let total_active = acc;

        let mut l_a1 = [0u64; 8];
        let mut l_hash_a2 = [0u64; 8];
        let mut l_pk_a2 = [0u64; 8];
        let mut l_tree_a2 = [0u64; 8];
        for l in 0..8usize {
            let (tree_j, leaf_j) = layers[l][j];
            l_a1[l] = tree_j.swap_bytes();
            let lf_sw = (leaf_j.swap_bytes() as u64) << 32;
            l_hash_a2[l] = ((ADRS_WOTS_HASH as u64) << 24) | lf_sw;
            l_pk_a2[l] = ((ADRS_WOTS_PK as u64) << 24) | lf_sw;
            l_tree_a2[l] = (ADRS_TREE as u64) << 24;
            let sig = items[l].3;
            for c in 0..35usize {
                let off = layer_off + c * N;
                let node = bytes_to_shake_node(sig[off..off + N].try_into().unwrap());
                let len = all_lens[l][c] as usize;
                if len == 15 {
                    ends_arr[l][c] = node;
                } else {
                    let slot = b_off[len];
                    b_off[len] = slot + 1;
                    c_owner[slot] = l as u8;
                    c_chain[slot] = c as u8;
                    c_pk0[slot] = pk_seeds[l][0];
                    c_pk1[slot] = pk_seeds[l][1];
                    c_a1[slot] = l_a1[l];
                    c_a2[slot] = l_hash_a2[l];
                    c_clo[slot] = (c as u32).swap_bytes() as u64;
                    c_v0[slot] = node[0];
                    c_v1[slot] = node[1];
                }
            }
        }

        // Prefix-sweep WOTS+: at step s, chains 0..b_end[s] ALL execute step s in lockstep!
        for step in 0..15u32 {
            let active = b_end[step as usize];
            if active == 0 {
                continue;
            }
            let step_hi = _mm512_set1_epi64(((step.swap_bytes() as u64) << 32) as i64);
            let n_groups = active.div_ceil(8);
            for g in 0..n_groups {
                let off = g * 8;
                let pk0 = _mm512_loadu_si512(c_pk0.as_ptr().add(off) as *const __m512i);
                let pk1 = _mm512_loadu_si512(c_pk1.as_ptr().add(off) as *const __m512i);
                let a1 = _mm512_loadu_si512(c_a1.as_ptr().add(off) as *const __m512i);
                let a2 = _mm512_loadu_si512(c_a2.as_ptr().add(off) as *const __m512i);
                let clo = _mm512_loadu_si512(c_clo.as_ptr().add(off) as *const __m512i);
                let a3 = _mm512_or_si512(clo, step_hi);
                let v0 = _mm512_loadu_si512(c_v0.as_ptr().add(off) as *const __m512i);
                let v1 = _mm512_loadu_si512(c_v1.as_ptr().add(off) as *const __m512i);
                let (o0, o1) = hash_f_8way_perlane_avx512(pk0, pk1, v_a0, a1, a2, a3, v0, v1);
                let rem = (active - off).min(8);
                if rem == 8 {
                    _mm512_storeu_si512(c_v0.as_mut_ptr().add(off) as *mut __m512i, o0);
                    _mm512_storeu_si512(c_v1.as_mut_ptr().add(off) as *mut __m512i, o1);
                } else {
                    let mask = ((1u16 << rem) - 1) as u8;
                    _mm512_mask_storeu_epi64(c_v0.as_mut_ptr().add(off) as *mut i64, mask, o0);
                    _mm512_mask_storeu_epi64(c_v1.as_mut_ptr().add(off) as *mut i64, mask, o1);
                }
            }
        }
        for slot in 0..total_active {
            ends_arr[c_owner[slot] as usize][c_chain[slot] as usize] = [c_v0[slot], c_v1[slot]];
        }

        // Lockstep 8-signature T_35
        let v_la1 = _mm512_loadu_si512(l_a1.as_ptr() as *const __m512i);
        let v_lpk_a2 = _mm512_loadu_si512(l_pk_a2.as_ptr() as *const __m512i);
        let mut st = [z; 25];
        st[0] = v_pk0;
        st[1] = v_pk1;
        st[2] = v_a0;
        st[3] = v_la1;
        st[4] = v_lpk_a2;
        st[5] = z;
        let mut lane = 6usize;
        let mut col0 = [0u64; 8];
        let mut col1 = [0u64; 8];
        #[allow(clippy::needless_range_loop)]
        for c in 0..35usize {
            for l in 0..8usize {
                col0[l] = ends_arr[l][c][0];
                col1[l] = ends_arr[l][c][1];
            }
            st[lane] = _mm512_xor_si512(st[lane], _mm512_loadu_si512(col0.as_ptr() as *const __m512i));
            lane += 1;
            if lane == 17 {
                keccak_f1600_8way_avx512(&mut st);
                lane = 0;
            }
            st[lane] = _mm512_xor_si512(st[lane], _mm512_loadu_si512(col1.as_ptr() as *const __m512i));
            lane += 1;
            if lane == 17 {
                keccak_f1600_8way_avx512(&mut st);
                lane = 0;
            }
        }
        st[lane] = _mm512_xor_si512(st[lane], _mm512_set1_epi64(0x1F));
        st[16] = _mm512_xor_si512(st[16], _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64));
        keccak_f1600_8way_avx512(&mut st);
        let mut n0 = st[0];
        let mut n1 = st[1];

        // Lockstep 8-signature XMSS auth path walk (HP steps)
        let v_ltree_a2 = _mm512_loadu_si512(l_tree_a2.as_ptr() as *const __m512i);
        let mut xidx = [0u32; 8];
        for l in 0..8usize {
            xidx[l] = layers[l][j].1;
        }
        let auth_base = layer_off + 35 * N;
        for h in 1..=P::HP {
            let h_sw = (h as u32).swap_bytes() as u64;
            let off = auth_base + (h - 1) * N;
            let mut mask: u8 = 0;
            for l in 0..8usize {
                let sig = items[l].3;
                auth_arr[l] = bytes_to_shake_node(sig[off..off + N].try_into().unwrap());
                if (xidx[l] & 1) == 1 {
                    mask |= 1u8 << l;
                }
                xidx[l] >>= 1;
                a3_arr[l] = h_sw | ((xidx[l].swap_bytes() as u64) << 32);
            }
            let (au0, au1) = load_8_shake(&auth_arr);
            let l0 = _mm512_mask_blend_epi64(mask, n0, au0);
            let l1 = _mm512_mask_blend_epi64(mask, n1, au1);
            let r0 = _mm512_mask_blend_epi64(mask, au0, n0);
            let r1 = _mm512_mask_blend_epi64(mask, au1, n1);
            let a3 = _mm512_loadu_si512(a3_arr.as_ptr() as *const __m512i);
            (n0, n1) = hash_h_8way_perlane_avx512(v_pk0, v_pk1, v_a0, v_la1, v_ltree_a2, a3, l0, l1, r0, r1);
        }
        cur0 = n0;
        cur1 = n1;
    }

    store_8_shake(cur0, cur1, &mut cur_nodes);
    let mut verdicts = [false; 8];
    for l in 0..8usize {
        verdicts[l] = shake_node_to_bytes(cur_nodes[l]) == pk_roots[l];
    }
    verdicts
}
