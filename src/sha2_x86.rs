//! Native `x86_64` AVX-512 (16-way vertical SHA-256) + SHA-NI hardware backend for FIPS 205
//! `SLH-DSA-SHA2-128{s,f}` (runtime-dispatched via `is_x86_feature_detected!`, with portable fallback).

use crate::params::{
    ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF, adrs_c_bytes, adrs_m0,
};
use crate::sha2_fast::{Node, SHA256_IV, SHA256_K, Sha256Midstate, bytes_to_node, node_to_bytes};

use core::arch::x86_64::*;

/// Single-block SHA-256 compression using x86_64 SHA-NI (`sha256rnds2`, `sha256msg1`, `sha256msg2`).
#[inline]
#[target_feature(enable = "sha", enable = "sse4.1", enable = "ssse3")]
unsafe fn sha256_compress_shani(state: &mut [u32; 8], w: &[u32; 16]) {
    unsafe {
        // SHA-NI state layout:
        //   state0 = [a, b, e, f] in [3, 2, 1, 0] -> _mm_set_epi32(a, b, e, f)
        //   state1 = [c, d, g, h] in [3, 2, 1, 0] -> _mm_set_epi32(c, d, g, h)
        let abef_save = _mm_set_epi32(
            state[0] as i32,
            state[1] as i32,
            state[4] as i32,
            state[5] as i32,
        );
        let cdgh_save = _mm_set_epi32(
            state[2] as i32,
            state[3] as i32,
            state[6] as i32,
            state[7] as i32,
        );
        let mut s0 = abef_save;
        let mut s1 = cdgh_save;

        let mut msg0 = _mm_loadu_si128(w.as_ptr() as *const __m128i);
        let mut msg1 = _mm_loadu_si128(w.as_ptr().add(4) as *const __m128i);
        let mut msg2 = _mm_loadu_si128(w.as_ptr().add(8) as *const __m128i);
        let mut msg3 = _mm_loadu_si128(w.as_ptr().add(12) as *const __m128i);
        let k_ptr = SHA256_K.as_ptr();

        macro_rules! rnd4_sched {
            ($i:expr, $m0:ident, $m1:ident, $m2:ident, $m3:ident) => {{
                let kv = _mm_loadu_si128(k_ptr.add($i) as *const __m128i);
                let msg = _mm_add_epi32($m0, kv);
                s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
                let msg_hi = _mm_shuffle_epi32(msg, 0x0E);
                s0 = _mm_sha256rnds2_epu32(s0, s1, msg_hi);

                $m0 = _mm_sha256msg1_epu32($m0, $m1);
                let tmp = _mm_alignr_epi8($m3, $m2, 4);
                $m0 = _mm_add_epi32($m0, tmp);
                $m0 = _mm_sha256msg2_epu32($m0, $m3);
            }};
        }

        macro_rules! rnd4_nosched {
            ($i:expr, $m0:ident) => {{
                let kv = _mm_loadu_si128(k_ptr.add($i) as *const __m128i);
                let msg = _mm_add_epi32($m0, kv);
                s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
                let msg_hi = _mm_shuffle_epi32(msg, 0x0E);
                s0 = _mm_sha256rnds2_epu32(s0, s1, msg_hi);
            }};
        }

        rnd4_sched!(0, msg0, msg1, msg2, msg3);
        rnd4_sched!(4, msg1, msg2, msg3, msg0);
        rnd4_sched!(8, msg2, msg3, msg0, msg1);
        rnd4_sched!(12, msg3, msg0, msg1, msg2);

        rnd4_sched!(16, msg0, msg1, msg2, msg3);
        rnd4_sched!(20, msg1, msg2, msg3, msg0);
        rnd4_sched!(24, msg2, msg3, msg0, msg1);
        rnd4_sched!(28, msg3, msg0, msg1, msg2);

        rnd4_sched!(32, msg0, msg1, msg2, msg3);
        rnd4_sched!(36, msg1, msg2, msg3, msg0);
        rnd4_sched!(40, msg2, msg3, msg0, msg1);
        rnd4_sched!(44, msg3, msg0, msg1, msg2);

        rnd4_nosched!(48, msg0);
        rnd4_nosched!(52, msg1);
        rnd4_nosched!(56, msg2);
        rnd4_nosched!(60, msg3);

        s0 = _mm_add_epi32(s0, abef_save);
        s1 = _mm_add_epi32(s1, cdgh_save);

        let mut o0 = [0u32; 4];
        let mut o1 = [0u32; 4];
        _mm_storeu_si128(o0.as_mut_ptr() as *mut __m128i, s0);
        _mm_storeu_si128(o1.as_mut_ptr() as *mut __m128i, s1);
        // o0 = [f, e, b, a], o1 = [h, g, d, c]
        state[0] = o0[3];
        state[1] = o0[2];
        state[2] = o1[3];
        state[3] = o1[2];
        state[4] = o0[1];
        state[5] = o0[0];
        state[6] = o1[1];
        state[7] = o1[0];
    }
}

/// 16-way vertical AVX-512 SHA-256 compression (`__m512i` = 16 independent 32-bit lanes).
/// Uses `vpternlogd` (`0xCA` = Ch, `0xE8` = Maj, `0x96` = XOR3) and 1-cycle `vprord`!
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn sha256_16way_avx512(init: &[u32; 8], w_in: &[__m512i; 16]) -> [__m512i; 4] {
    unsafe {
        let mut a = _mm512_set1_epi32(init[0] as i32);
        let mut b = _mm512_set1_epi32(init[1] as i32);
        let mut c = _mm512_set1_epi32(init[2] as i32);
        let mut d = _mm512_set1_epi32(init[3] as i32);
        let mut e = _mm512_set1_epi32(init[4] as i32);
        let mut f = _mm512_set1_epi32(init[5] as i32);
        let mut g = _mm512_set1_epi32(init[6] as i32);
        let mut h = _mm512_set1_epi32(init[7] as i32);

        let mut w = *w_in;
        let k_ptr = SHA256_K.as_ptr();

        macro_rules! rnd16 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wi:expr, $ki:expr) => {{
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let t1 = _mm512_add_epi32(
                    _mm512_add_epi32($h, s1),
                    _mm512_add_epi32(ch, _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32))),
                );
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                $d = _mm512_add_epi32($d, t1);
                $h = _mm512_add_epi32(t1, _mm512_add_epi32(s0, maj));
            }};
        }

        macro_rules! sch16 {
            ($i0:expr, $i1:expr, $i9:expr, $i14:expr) => {{
                let x1 = w[$i1];
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32(x1, 7),
                    _mm512_ror_epi32(x1, 18),
                    _mm512_srli_epi32(x1, 3),
                    0x96,
                );
                let x14 = w[$i14];
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32(x14, 17),
                    _mm512_ror_epi32(x14, 19),
                    _mm512_srli_epi32(x14, 10),
                    0x96,
                );
                w[$i0] = _mm512_add_epi32(_mm512_add_epi32(w[$i0], s0), _mm512_add_epi32(w[$i9], s1));
                w[$i0]
            }};
        }

        rnd16!(a, b, c, d, e, f, g, h, w[0], 0);
        rnd16!(h, a, b, c, d, e, f, g, w[1], 1);
        rnd16!(g, h, a, b, c, d, e, f, w[2], 2);
        rnd16!(f, g, h, a, b, c, d, e, w[3], 3);
        rnd16!(e, f, g, h, a, b, c, d, w[4], 4);
        rnd16!(d, e, f, g, h, a, b, c, w[5], 5);
        rnd16!(c, d, e, f, g, h, a, b, w[6], 6);
        rnd16!(b, c, d, e, f, g, h, a, w[7], 7);
        rnd16!(a, b, c, d, e, f, g, h, w[8], 8);
        rnd16!(h, a, b, c, d, e, f, g, w[9], 9);
        rnd16!(g, h, a, b, c, d, e, f, w[10], 10);
        rnd16!(f, g, h, a, b, c, d, e, w[11], 11);
        rnd16!(e, f, g, h, a, b, c, d, w[12], 12);
        rnd16!(d, e, f, g, h, a, b, c, w[13], 13);
        rnd16!(c, d, e, f, g, h, a, b, w[14], 14);
        rnd16!(b, c, d, e, f, g, h, a, w[15], 15);

        macro_rules! block16_avx512 {
            ($base:expr) => {
                rnd16!(a, b, c, d, e, f, g, h, sch16!(0, 1, 9, 14), $base + 0);
                rnd16!(h, a, b, c, d, e, f, g, sch16!(1, 2, 10, 15), $base + 1);
                rnd16!(g, h, a, b, c, d, e, f, sch16!(2, 3, 11, 0), $base + 2);
                rnd16!(f, g, h, a, b, c, d, e, sch16!(3, 4, 12, 1), $base + 3);
                rnd16!(e, f, g, h, a, b, c, d, sch16!(4, 5, 13, 2), $base + 4);
                rnd16!(d, e, f, g, h, a, b, c, sch16!(5, 6, 14, 3), $base + 5);
                rnd16!(c, d, e, f, g, h, a, b, sch16!(6, 7, 15, 4), $base + 6);
                rnd16!(b, c, d, e, f, g, h, a, sch16!(7, 8, 0, 5), $base + 7);
                rnd16!(a, b, c, d, e, f, g, h, sch16!(8, 9, 1, 6), $base + 8);
                rnd16!(h, a, b, c, d, e, f, g, sch16!(9, 10, 2, 7), $base + 9);
                rnd16!(g, h, a, b, c, d, e, f, sch16!(10, 11, 3, 8), $base + 10);
                rnd16!(f, g, h, a, b, c, d, e, sch16!(11, 12, 4, 9), $base + 11);
                rnd16!(e, f, g, h, a, b, c, d, sch16!(12, 13, 5, 10), $base + 12);
                rnd16!(d, e, f, g, h, a, b, c, sch16!(13, 14, 6, 11), $base + 13);
                rnd16!(c, d, e, f, g, h, a, b, sch16!(14, 15, 7, 12), $base + 14);
                rnd16!(b, c, d, e, f, g, h, a, sch16!(15, 0, 8, 13), $base + 15);
            };
        }

        block16_avx512!(16);
        block16_avx512!(32);
        block16_avx512!(48);
        let _ = (e, f, g, h);

        [
            _mm512_add_epi32(a, _mm512_set1_epi32(init[0] as i32)),
            _mm512_add_epi32(b, _mm512_set1_epi32(init[1] as i32)),
            _mm512_add_epi32(c, _mm512_set1_epi32(init[2] as i32)),
            _mm512_add_epi32(d, _mm512_set1_epi32(init[3] as i32)),
        ]
    }
}

/// 16-way full-state AVX-512 SHA-256 block compression (for multi-block 16-way `T_35`!).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn sha256_16way_full_avx512(st: &mut [__m512i; 8], w_in: &[__m512i; 16]) {
    unsafe {
        let mut a = st[0];
        let mut b = st[1];
        let mut c = st[2];
        let mut d = st[3];
        let mut e = st[4];
        let mut f = st[5];
        let mut g = st[6];
        let mut h = st[7];
        let mut w = *w_in;
        let k_ptr = SHA256_K.as_ptr();

        macro_rules! rnd16 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wi:expr, $ki:expr) => {{
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let t1 = _mm512_add_epi32(
                    _mm512_add_epi32($h, s1),
                    _mm512_add_epi32(ch, _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32))),
                );
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                $d = _mm512_add_epi32($d, t1);
                $h = _mm512_add_epi32(t1, _mm512_add_epi32(s0, maj));
            }};
        }
        macro_rules! sch16 {
            ($i0:expr, $i1:expr, $i9:expr, $i14:expr) => {{
                let x1 = w[$i1];
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32(x1, 7),
                    _mm512_ror_epi32(x1, 18),
                    _mm512_srli_epi32(x1, 3),
                    0x96,
                );
                let x14 = w[$i14];
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32(x14, 17),
                    _mm512_ror_epi32(x14, 19),
                    _mm512_srli_epi32(x14, 10),
                    0x96,
                );
                w[$i0] = _mm512_add_epi32(_mm512_add_epi32(w[$i0], s0), _mm512_add_epi32(w[$i9], s1));
                w[$i0]
            }};
        }
        macro_rules! block16_avx512 {
            ($base:expr) => {
                rnd16!(a, b, c, d, e, f, g, h, sch16!(0, 1, 9, 14), $base + 0);
                rnd16!(h, a, b, c, d, e, f, g, sch16!(1, 2, 10, 15), $base + 1);
                rnd16!(g, h, a, b, c, d, e, f, sch16!(2, 3, 11, 0), $base + 2);
                rnd16!(f, g, h, a, b, c, d, e, sch16!(3, 4, 12, 1), $base + 3);
                rnd16!(e, f, g, h, a, b, c, d, sch16!(4, 5, 13, 2), $base + 4);
                rnd16!(d, e, f, g, h, a, b, c, sch16!(5, 6, 14, 3), $base + 5);
                rnd16!(c, d, e, f, g, h, a, b, sch16!(6, 7, 15, 4), $base + 6);
                rnd16!(b, c, d, e, f, g, h, a, sch16!(7, 8, 0, 5), $base + 7);
                rnd16!(a, b, c, d, e, f, g, h, sch16!(8, 9, 1, 6), $base + 8);
                rnd16!(h, a, b, c, d, e, f, g, sch16!(9, 10, 2, 7), $base + 9);
                rnd16!(g, h, a, b, c, d, e, f, sch16!(10, 11, 3, 8), $base + 10);
                rnd16!(f, g, h, a, b, c, d, e, sch16!(11, 12, 4, 9), $base + 11);
                rnd16!(e, f, g, h, a, b, c, d, sch16!(12, 13, 5, 10), $base + 12);
                rnd16!(d, e, f, g, h, a, b, c, sch16!(13, 14, 6, 11), $base + 13);
                rnd16!(c, d, e, f, g, h, a, b, sch16!(14, 15, 7, 12), $base + 14);
                rnd16!(b, c, d, e, f, g, h, a, sch16!(15, 0, 8, 13), $base + 15);
            };
        }

        rnd16!(a, b, c, d, e, f, g, h, w[0], 0);
        rnd16!(h, a, b, c, d, e, f, g, w[1], 1);
        rnd16!(g, h, a, b, c, d, e, f, w[2], 2);
        rnd16!(f, g, h, a, b, c, d, e, w[3], 3);
        rnd16!(e, f, g, h, a, b, c, d, w[4], 4);
        rnd16!(d, e, f, g, h, a, b, c, w[5], 5);
        rnd16!(c, d, e, f, g, h, a, b, w[6], 6);
        rnd16!(b, c, d, e, f, g, h, a, w[7], 7);
        rnd16!(a, b, c, d, e, f, g, h, w[8], 8);
        rnd16!(h, a, b, c, d, e, f, g, w[9], 9);
        rnd16!(g, h, a, b, c, d, e, f, w[10], 10);
        rnd16!(f, g, h, a, b, c, d, e, w[11], 11);
        rnd16!(e, f, g, h, a, b, c, d, w[12], 12);
        rnd16!(d, e, f, g, h, a, b, c, w[13], 13);
        rnd16!(c, d, e, f, g, h, a, b, w[14], 14);
        rnd16!(b, c, d, e, f, g, h, a, w[15], 15);
        block16_avx512!(16);
        block16_avx512!(32);
        block16_avx512!(48);

        st[0] = _mm512_add_epi32(st[0], a);
        st[1] = _mm512_add_epi32(st[1], b);
        st[2] = _mm512_add_epi32(st[2], c);
        st[3] = _mm512_add_epi32(st[3], d);
        st[4] = _mm512_add_epi32(st[4], e);
        st[5] = _mm512_add_epi32(st[5], f);
        st[6] = _mm512_add_epi32(st[6], g);
        st[7] = _mm512_add_epi32(st[7], h);
    }
}

/// Specialized 16-way AVX-512 `F`/`PRF` (exploits `w10..w14 = 0, w15 = 816` to eliminate
/// 5 round-additions and 6 `sigma0(0)` computations per compression!).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_16way_avx512(
    init: &[u32; 8],
    m0: &[__m512i; 4],
    word6: __m512i,
    word7: __m512i,
    inp: &[__m512i; 4],
) -> [__m512i; 4] {
    unsafe {
        let mut a = _mm512_set1_epi32(init[0] as i32);
        let mut b = _mm512_set1_epi32(init[1] as i32);
        let mut c = _mm512_set1_epi32(init[2] as i32);
        let mut d = _mm512_set1_epi32(init[3] as i32);
        let mut e = _mm512_set1_epi32(init[4] as i32);
        let mut f = _mm512_set1_epi32(init[5] as i32);
        let mut g = _mm512_set1_epi32(init[6] as i32);
        let mut h = _mm512_set1_epi32(init[7] as i32);
        let k_ptr = SHA256_K.as_ptr();

        let mut w0 = m0[0];
        let mut w1 = m0[1];
        let mut w2 = m0[2];
        let mut w3 = _mm512_or_si512(m0[3], _mm512_srli_epi32(word6, 16));
        let mut w4 = _mm512_or_si512(_mm512_slli_epi32(word6, 16), _mm512_srli_epi32(word7, 16));
        let mut w5 = _mm512_or_si512(_mm512_slli_epi32(word7, 16), _mm512_srli_epi32(inp[0], 16));
        let mut w6 = _mm512_or_si512(_mm512_slli_epi32(inp[0], 16), _mm512_srli_epi32(inp[1], 16));
        let mut w7 = _mm512_or_si512(_mm512_slli_epi32(inp[1], 16), _mm512_srli_epi32(inp[2], 16));
        let mut w8 = _mm512_or_si512(_mm512_slli_epi32(inp[2], 16), _mm512_srli_epi32(inp[3], 16));
        let mut w9 = _mm512_or_si512(_mm512_slli_epi32(inp[3], 16), _mm512_set1_epi32(0x8000u32 as i32));

        macro_rules! sig0 {
            ($x:expr) => {
                _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($x, 7),
                    _mm512_ror_epi32($x, 18),
                    _mm512_srli_epi32($x, 3),
                    0x96,
                )
            };
        }
        macro_rules! sig1 {
            ($x:expr) => {
                _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($x, 17),
                    _mm512_ror_epi32($x, 19),
                    _mm512_srli_epi32($x, 10),
                    0x96,
                )
            };
        }
        macro_rules! rnd16 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wi:expr, $ki:expr) => {{
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let t1 = _mm512_add_epi32(
                    _mm512_add_epi32($h, s1),
                    _mm512_add_epi32(ch, _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32))),
                );
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                $d = _mm512_add_epi32($d, t1);
                $h = _mm512_add_epi32(t1, _mm512_add_epi32(s0, maj));
            }};
        }
        macro_rules! rnd16_z {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $ki:expr) => {{
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let t1 = _mm512_add_epi32(
                    _mm512_add_epi32($h, s1),
                    _mm512_add_epi32(ch, _mm512_set1_epi32(*k_ptr.add($ki) as i32)),
                );
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                $d = _mm512_add_epi32($d, t1);
                $h = _mm512_add_epi32(t1, _mm512_add_epi32(s0, maj));
            }};
        }

        let v816 = _mm512_set1_epi32(816);
        let s1_816 = _mm512_set1_epi32((816u32.rotate_right(17) ^ 816u32.rotate_right(19) ^ (816u32 >> 10)) as i32);
        let s0_816 = _mm512_set1_epi32((816u32.rotate_right(7) ^ 816u32.rotate_right(18) ^ (816u32 >> 3)) as i32);

        rnd16!(a, b, c, d, e, f, g, h, w0, 0);
        rnd16!(h, a, b, c, d, e, f, g, w1, 1);
        rnd16!(g, h, a, b, c, d, e, f, w2, 2);
        rnd16!(f, g, h, a, b, c, d, e, w3, 3);
        rnd16!(e, f, g, h, a, b, c, d, w4, 4);
        rnd16!(d, e, f, g, h, a, b, c, w5, 5);
        rnd16!(c, d, e, f, g, h, a, b, w6, 6);
        rnd16!(b, c, d, e, f, g, h, a, w7, 7);
        rnd16!(a, b, c, d, e, f, g, h, w8, 8);
        rnd16!(h, a, b, c, d, e, f, g, w9, 9);
        rnd16_z!(g, h, a, b, c, d, e, f, 10);
        rnd16_z!(f, g, h, a, b, c, d, e, 11);
        rnd16_z!(e, f, g, h, a, b, c, d, 12);
        rnd16_z!(d, e, f, g, h, a, b, c, 13);
        rnd16_z!(c, d, e, f, g, h, a, b, 14);
        rnd16!(b, c, d, e, f, g, h, a, v816, 15);

        // Folded W[16..31] exploiting w10..w14 == 0 and w15 == 816!
        w0 = _mm512_add_epi32(_mm512_add_epi32(w0, sig0!(w1)), w9);
        rnd16!(a, b, c, d, e, f, g, h, w0, 16);
        w1 = _mm512_add_epi32(_mm512_add_epi32(w1, sig0!(w2)), s1_816);
        rnd16!(h, a, b, c, d, e, f, g, w1, 17);
        w2 = _mm512_add_epi32(_mm512_add_epi32(w2, sig0!(w3)), sig1!(w0));
        rnd16!(g, h, a, b, c, d, e, f, w2, 18);
        w3 = _mm512_add_epi32(_mm512_add_epi32(w3, sig0!(w4)), sig1!(w1));
        rnd16!(f, g, h, a, b, c, d, e, w3, 19);
        w4 = _mm512_add_epi32(_mm512_add_epi32(w4, sig0!(w5)), sig1!(w2));
        rnd16!(e, f, g, h, a, b, c, d, w4, 20);
        w5 = _mm512_add_epi32(_mm512_add_epi32(w5, sig0!(w6)), sig1!(w3));
        rnd16!(d, e, f, g, h, a, b, c, w5, 21);
        w6 = _mm512_add_epi32(_mm512_add_epi32(w6, sig0!(w7)), _mm512_add_epi32(v816, sig1!(w4)));
        rnd16!(c, d, e, f, g, h, a, b, w6, 22);
        w7 = _mm512_add_epi32(_mm512_add_epi32(w7, sig0!(w8)), _mm512_add_epi32(w0, sig1!(w5)));
        rnd16!(b, c, d, e, f, g, h, a, w7, 23);
        w8 = _mm512_add_epi32(_mm512_add_epi32(w8, sig0!(w9)), _mm512_add_epi32(w1, sig1!(w6)));
        rnd16!(a, b, c, d, e, f, g, h, w8, 24);
        w9 = _mm512_add_epi32(_mm512_add_epi32(w9, w2), sig1!(w7));
        rnd16!(h, a, b, c, d, e, f, g, w9, 25);
        let mut w10 = _mm512_add_epi32(w3, sig1!(w8));
        rnd16!(g, h, a, b, c, d, e, f, w10, 26);
        let mut w11 = _mm512_add_epi32(w4, sig1!(w9));
        rnd16!(f, g, h, a, b, c, d, e, w11, 27);
        let mut w12 = _mm512_add_epi32(w5, sig1!(w10));
        rnd16!(e, f, g, h, a, b, c, d, w12, 28);
        let mut w13 = _mm512_add_epi32(w6, sig1!(w11));
        rnd16!(d, e, f, g, h, a, b, c, w13, 29);
        let mut w14 = _mm512_add_epi32(_mm512_add_epi32(s0_816, w7), sig1!(w12));
        rnd16!(c, d, e, f, g, h, a, b, w14, 30);
        let mut w15 = _mm512_add_epi32(_mm512_add_epi32(v816, sig0!(w0)), _mm512_add_epi32(w8, sig1!(w13)));
        rnd16!(b, c, d, e, f, g, h, a, w15, 31);

        macro_rules! sch_v {
            ($x0:ident, $x1:ident, $x9:ident, $x14:ident) => {{
                $x0 = _mm512_add_epi32(_mm512_add_epi32($x0, sig0!($x1)), _mm512_add_epi32($x9, sig1!($x14)));
                $x0
            }};
        }
        macro_rules! blk16 {
            ($base:expr) => {
                rnd16!(a, b, c, d, e, f, g, h, sch_v!(w0,  w1,  w9,  w14), $base + 0);
                rnd16!(h, a, b, c, d, e, f, g, sch_v!(w1,  w2,  w10, w15), $base + 1);
                rnd16!(g, h, a, b, c, d, e, f, sch_v!(w2,  w3,  w11, w0),  $base + 2);
                rnd16!(f, g, h, a, b, c, d, e, sch_v!(w3,  w4,  w12, w1),  $base + 3);
                rnd16!(e, f, g, h, a, b, c, d, sch_v!(w4,  w5,  w13, w2),  $base + 4);
                rnd16!(d, e, f, g, h, a, b, c, sch_v!(w5,  w6,  w14, w3),  $base + 5);
                rnd16!(c, d, e, f, g, h, a, b, sch_v!(w6,  w7,  w15, w4),  $base + 6);
                rnd16!(b, c, d, e, f, g, h, a, sch_v!(w7,  w8,  w0,  w5),  $base + 7);
                rnd16!(a, b, c, d, e, f, g, h, sch_v!(w8,  w9,  w1,  w6),  $base + 8);
                rnd16!(h, a, b, c, d, e, f, g, sch_v!(w9,  w10, w2,  w7),  $base + 9);
                rnd16!(g, h, a, b, c, d, e, f, sch_v!(w10, w11, w3,  w8),  $base + 10);
                rnd16!(f, g, h, a, b, c, d, e, sch_v!(w11, w12, w4,  w9),  $base + 11);
                rnd16!(e, f, g, h, a, b, c, d, sch_v!(w12, w13, w5,  w10), $base + 12);
                rnd16!(d, e, f, g, h, a, b, c, sch_v!(w13, w14, w6,  w11), $base + 13);
                rnd16!(c, d, e, f, g, h, a, b, sch_v!(w14, w15, w7,  w12), $base + 14);
                rnd16!(b, c, d, e, f, g, h, a, sch_v!(w15, w0,  w8,  w13), $base + 15);
            };
        }
        blk16!(32);
        blk16!(48);
        let _ = (e, f, g, h);

        [
            _mm512_add_epi32(a, _mm512_set1_epi32(init[0] as i32)),
            _mm512_add_epi32(b, _mm512_set1_epi32(init[1] as i32)),
            _mm512_add_epi32(c, _mm512_set1_epi32(init[2] as i32)),
            _mm512_add_epi32(d, _mm512_set1_epi32(init[3] as i32)),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_h_16way_avx512(
    init: &[u32; 8],
    m0: [u32; 4],
    height: u32,
    tree_idx: __m512i,
    left: &[__m512i; 4],
    right: &[__m512i; 4],
) -> [__m512i; 4] {
    unsafe {
        let h_hi = _mm512_set1_epi32((height << 16) as i32);
        let w = [
            _mm512_set1_epi32(m0[0] as i32),
            _mm512_set1_epi32(m0[1] as i32),
            _mm512_set1_epi32(m0[2] as i32),
            _mm512_set1_epi32((m0[3] | (height >> 16)) as i32),
            _mm512_or_si512(h_hi, _mm512_srli_epi32(tree_idx, 16)),
            _mm512_or_si512(_mm512_slli_epi32(tree_idx, 16), _mm512_srli_epi32(left[0], 16)),
            _mm512_or_si512(_mm512_slli_epi32(left[0], 16), _mm512_srli_epi32(left[1], 16)),
            _mm512_or_si512(_mm512_slli_epi32(left[1], 16), _mm512_srli_epi32(left[2], 16)),
            _mm512_or_si512(_mm512_slli_epi32(left[2], 16), _mm512_srli_epi32(left[3], 16)),
            _mm512_or_si512(_mm512_slli_epi32(left[3], 16), _mm512_srli_epi32(right[0], 16)),
            _mm512_or_si512(_mm512_slli_epi32(right[0], 16), _mm512_srli_epi32(right[1], 16)),
            _mm512_or_si512(_mm512_slli_epi32(right[1], 16), _mm512_srli_epi32(right[2], 16)),
            _mm512_or_si512(_mm512_slli_epi32(right[2], 16), _mm512_srli_epi32(right[3], 16)),
            _mm512_or_si512(_mm512_slli_epi32(right[3], 16), _mm512_set1_epi32(0x8000u32 as i32)),
            _mm512_setzero_si512(),
            _mm512_set1_epi32(944),
        ];
        sha256_16way_avx512(init, &w)
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_16_nodes(v: &[__m512i; 4], out: &mut [Node; 16]) {
    unsafe {
        let mut r0 = [0u32; 16];
        let mut r1 = [0u32; 16];
        let mut r2 = [0u32; 16];
        let mut r3 = [0u32; 16];
        _mm512_storeu_si512(r0.as_mut_ptr() as *mut __m512i, v[0]);
        _mm512_storeu_si512(r1.as_mut_ptr() as *mut __m512i, v[1]);
        _mm512_storeu_si512(r2.as_mut_ptr() as *mut __m512i, v[2]);
        _mm512_storeu_si512(r3.as_mut_ptr() as *mut __m512i, v[3]);
        for i in 0..16 {
            out[i] = [r0[i], r1[i], r2[i], r3[i]];
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_16_nodes(inp: &[Node; 16]) -> [__m512i; 4] {
    unsafe {
        let mut r0 = [0u32; 16];
        let mut r1 = [0u32; 16];
        let mut r2 = [0u32; 16];
        let mut r3 = [0u32; 16];
        for i in 0..16 {
            r0[i] = inp[i][0];
            r1[i] = inp[i][1];
            r2[i] = inp[i][2];
            r3[i] = inp[i][3];
        }
        [
            _mm512_loadu_si512(r0.as_ptr() as *const __m512i),
            _mm512_loadu_si512(r1.as_ptr() as *const __m512i),
            _mm512_loadu_si512(r2.as_ptr() as *const __m512i),
            _mm512_loadu_si512(r3.as_ptr() as *const __m512i),
        ]
    }
}

#[inline(always)]
fn compress_block_scalar(state: &mut [u32; 8], words: &[u32; 16]) {
    if std::is_x86_feature_detected!("sha")
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
    {
        unsafe { sha256_compress_shani(state, words) };
    } else {
        let mut block = [0u8; 64];
        for i in 0..16 {
            block[i * 4..i * 4 + 4].copy_from_slice(&words[i].to_be_bytes());
        }
        sha2::compress256(state, &[block.into()]);
    }
}

impl Sha256Midstate {
    pub fn from_pk_seed(pk_seed: &[u8; 16]) -> Self {
        let mut st = SHA256_IV;
        let mut w = [0u32; 16];
        w[0] = u32::from_be_bytes(pk_seed[0..4].try_into().unwrap());
        w[1] = u32::from_be_bytes(pk_seed[4..8].try_into().unwrap());
        w[2] = u32::from_be_bytes(pk_seed[8..12].try_into().unwrap());
        w[3] = u32::from_be_bytes(pk_seed[12..16].try_into().unwrap());
        compress_block_scalar(&mut st, &w);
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

    #[inline(always)]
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
        compress_block_scalar(&mut st, &w);
        [st[0], st[1], st[2], st[3]]
    }

    #[inline(always)]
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
        compress_block_scalar(&mut st, &w);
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

    pub fn hash_f_4way_var(&self, m0: [u32; 4], word6: [u32; 4], word7: [u32; 4], inputs: [Node; 4]) -> [Node; 4] {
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
            let mut w = [0u32; 16];
            for i in 0..16 {
                let off = b * 64 + i * 4;
                w[i] = u32::from_be_bytes(buf[off..off + 4].try_into().unwrap());
            }
            compress_block_scalar(&mut st, &w);
        }
        [st[0], st[1], st[2], st[3]]
    }

    /// 16-way AVX-512 `wots_pkgen_4leaves` (4 leaves x 35 chains = 140 chains in 9x 16-way calls!).
    /// 16-way AVX-512 `wots_pkgen_16leaves`: computes 16 consecutive WOTS+ public keys simultaneously
    /// with 100.0% lane utilization (35/35 chains + 16-way AVX-512 `T_35` across all 10 blocks!).
    pub fn wots_pkgen_16leaves(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        capture: Option<(usize, &mut [[Node; 16]; 35])>,
    ) -> [Node; 16] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.wots_pkgen_16leaves_avx512(sk_seed, layer, tree, base_leaf, capture) }
        } else {
            let mut out = [[0u32; 4]; 16];
            if let Some((cap_lf, tbl)) = capture {
                *tbl = self.wots_chain_table(sk_seed, layer, tree, base_leaf + cap_lf as u32);
            }
            for i in 0..16 {
                out[i] = self.wots_pkgen(sk_seed, layer, tree, base_leaf + i as u32);
            }
            out
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn wots_pkgen_16leaves_avx512(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        mut capture: Option<(usize, &mut [[Node; 16]; 35])>,
    ) -> [Node; 16] {
        unsafe {
            let init = self.state();
            let sk_v = [
                _mm512_set1_epi32(sk_seed[0] as i32),
                _mm512_set1_epi32(sk_seed[1] as i32),
                _mm512_set1_epi32(sk_seed[2] as i32),
                _mm512_set1_epi32(sk_seed[3] as i32),
            ];
            let mut pm = [[0u32; 16]; 4];
            let mut hm = [[0u32; 16]; 4];
            let mut km = [[0u32; 16]; 4];
            for l in 0..16usize {
                let mp = adrs_m0(layer, tree, ADRS_WOTS_PRF, base_leaf + l as u32);
                let mh = adrs_m0(layer, tree, ADRS_WOTS_HASH, base_leaf + l as u32);
                let mk = adrs_m0(layer, tree, ADRS_WOTS_PK, base_leaf + l as u32);
                for w in 0..4 {
                    pm[w][l] = mp[w];
                    hm[w][l] = mh[w];
                    km[w][l] = mk[w];
                }
            }
            let m0_p = [
                _mm512_loadu_si512(pm[0].as_ptr() as *const __m512i),
                _mm512_loadu_si512(pm[1].as_ptr() as *const __m512i),
                _mm512_loadu_si512(pm[2].as_ptr() as *const __m512i),
                _mm512_loadu_si512(pm[3].as_ptr() as *const __m512i),
            ];
            let m0_h = [
                _mm512_loadu_si512(hm[0].as_ptr() as *const __m512i),
                _mm512_loadu_si512(hm[1].as_ptr() as *const __m512i),
                _mm512_loadu_si512(hm[2].as_ptr() as *const __m512i),
                _mm512_loadu_si512(hm[3].as_ptr() as *const __m512i),
            ];
            let m0_pk = [
                _mm512_loadu_si512(km[0].as_ptr() as *const __m512i),
                _mm512_loadu_si512(km[1].as_ptr() as *const __m512i),
                _mm512_loadu_si512(km[2].as_ptr() as *const __m512i),
                _mm512_loadu_si512(km[3].as_ptr() as *const __m512i),
            ];

            let zero = _mm512_setzero_si512();
            let mut ends = [[zero; 4]; 35];
            let mut tmp16 = [[0u32; 4]; 16];

            for c in 0..35usize {
                let w6 = _mm512_set1_epi32(c as i32);
                let mut st = hash_f_16way_avx512(&init, &m0_p, w6, zero, &sk_v);
                if let Some((cap_lf, ref mut tbl)) = capture {
                    store_16_nodes(&st, &mut tmp16);
                    tbl[c][0] = tmp16[cap_lf];
                }
                for step in 0..15usize {
                    let w7 = _mm512_set1_epi32(step as i32);
                    st = hash_f_16way_avx512(&init, &m0_h, w6, w7, &st);
                    if let Some((cap_lf, ref mut tbl)) = capture {
                        store_16_nodes(&st, &mut tmp16);
                        tbl[c][step + 1] = tmp16[cap_lf];
                    }
                }
                ends[c] = st;
            }

            // 16-way AVX-512 streaming T_35 (10 blocks for ALL 16 leaves simultaneously, ZERO byte swaps!)
            let mut st8 = [
                _mm512_set1_epi32(init[0] as i32),
                _mm512_set1_epi32(init[1] as i32),
                _mm512_set1_epi32(init[2] as i32),
                _mm512_set1_epi32(init[3] as i32),
                _mm512_set1_epi32(init[4] as i32),
                _mm512_set1_epi32(init[5] as i32),
                _mm512_set1_epi32(init[6] as i32),
                _mm512_set1_epi32(init[7] as i32),
            ];
            let join = |hi: __m512i, lo: __m512i| -> __m512i {
                _mm512_or_si512(_mm512_slli_epi32(hi, 16), _mm512_srli_epi32(lo, 16))
            };
            // Block 0: m0_pk[0..4], 0, ends[0], ends[1], ends[2][0..3]
            let b0 = [
                m0_pk[0], m0_pk[1], m0_pk[2], m0_pk[3], zero,
                _mm512_srli_epi32(ends[0][0], 16),
                join(ends[0][0], ends[0][1]), join(ends[0][1], ends[0][2]),
                join(ends[0][2], ends[0][3]), join(ends[0][3], ends[1][0]),
                join(ends[1][0], ends[1][1]), join(ends[1][1], ends[1][2]),
                join(ends[1][2], ends[1][3]), join(ends[1][3], ends[2][0]),
                join(ends[2][0], ends[2][1]), join(ends[2][1], ends[2][2]),
            ];
            sha256_16way_full_avx512(&mut st8, &b0);

            let mut prev_z = ends[2][2];
            let mut prev_w = ends[2][3];
            for blk in 0..8usize {
                let c0 = 3 + blk * 4;
                let a0 = ends[c0];
                let a1 = ends[c0 + 1];
                let a2 = ends[c0 + 2];
                let a3 = ends[c0 + 3];
                let bk = [
                    join(prev_z, prev_w), join(prev_w, a0[0]),
                    join(a0[0], a0[1]), join(a0[1], a0[2]), join(a0[2], a0[3]), join(a0[3], a1[0]),
                    join(a1[0], a1[1]), join(a1[1], a1[2]), join(a1[2], a1[3]), join(a1[3], a2[0]),
                    join(a2[0], a2[1]), join(a2[1], a2[2]), join(a2[2], a2[3]), join(a2[3], a3[0]),
                    join(a3[0], a3[1]), join(a3[1], a3[2]),
                ];
                sha256_16way_full_avx512(&mut st8, &bk);
                prev_z = a3[2];
                prev_w = a3[3];
            }
            let b9 = [
                join(prev_z, prev_w),
                _mm512_or_si512(_mm512_slli_epi32(prev_w, 16), _mm512_set1_epi32(0x8000u32 as i32)),
                zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero,
                _mm512_set1_epi32(5168),
            ];
            sha256_16way_full_avx512(&mut st8, &b9);

            let mut out = [[0u32; 4]; 16];
            store_16_nodes(&[st8[0], st8[1], st8[2], st8[3]], &mut out);
            out
        }
    }

    pub fn wots_pkgen_4leaves(&self, sk_seed: Node, layer: u8, tree: u64, base_leaf: u32) -> [Node; 4] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.wots_pkgen_4leaves_avx512(sk_seed, layer, tree, base_leaf, None) }
        } else {
            [
                self.wots_pkgen(sk_seed, layer, tree, base_leaf),
                self.wots_pkgen(sk_seed, layer, tree, base_leaf + 1),
                self.wots_pkgen(sk_seed, layer, tree, base_leaf + 2),
                self.wots_pkgen(sk_seed, layer, tree, base_leaf + 3),
            ]
        }
    }

    pub fn wots_pkgen_4leaves_capture(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        capture_lane: usize,
        out_table: &mut [[Node; 16]; 35],
    ) -> [Node; 4] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                self.wots_pkgen_4leaves_avx512(
                    sk_seed,
                    layer,
                    tree,
                    base_leaf,
                    Some((capture_lane, out_table)),
                )
            }
        } else {
            *out_table = self.wots_chain_table(sk_seed, layer, tree, base_leaf + capture_lane as u32);
            self.wots_pkgen_4leaves(sk_seed, layer, tree, base_leaf)
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn wots_pkgen_4leaves_avx512(
        &self,
        sk_seed: Node,
        layer: u8,
        tree: u64,
        base_leaf: u32,
        mut capture: Option<(usize, &mut [[Node; 16]; 35])>,
    ) -> [Node; 4] {
        unsafe {
            let init = self.state();
            let sk_v = [
                _mm512_set1_epi32(sk_seed[0] as i32),
                _mm512_set1_epi32(sk_seed[1] as i32),
                _mm512_set1_epi32(sk_seed[2] as i32),
                _mm512_set1_epi32(sk_seed[3] as i32),
            ];
            let m0_prf_leaf = [
                adrs_m0(layer, tree, ADRS_WOTS_PRF, base_leaf),
                adrs_m0(layer, tree, ADRS_WOTS_PRF, base_leaf + 1),
                adrs_m0(layer, tree, ADRS_WOTS_PRF, base_leaf + 2),
                adrs_m0(layer, tree, ADRS_WOTS_PRF, base_leaf + 3),
            ];
            let m0_hash_leaf = [
                adrs_m0(layer, tree, ADRS_WOTS_HASH, base_leaf),
                adrs_m0(layer, tree, ADRS_WOTS_HASH, base_leaf + 1),
                adrs_m0(layer, tree, ADRS_WOTS_HASH, base_leaf + 2),
                adrs_m0(layer, tree, ADRS_WOTS_HASH, base_leaf + 3),
            ];

            let mut ends = [[[0u32; 4]; 35]; 4];
            let zero = _mm512_setzero_si512();

            // 140 chains = 4 leaves * 35 chains, processed 16 at a time (9 batches = 97.2% util!)
            for batch in 0..9usize {
                let mut pm = [[0u32; 16]; 4];
                let mut hm = [[0u32; 16]; 4];
                let mut chains = [0u32; 16];
                let mut lane_leaf = [0usize; 16];
                let mut lane_chain = [0usize; 16];
                for lane in 0..16usize {
                    let gid = (batch * 16 + lane).min(139);
                    let lf = gid / 35;
                    let ch = gid % 35;
                    lane_leaf[lane] = lf;
                    lane_chain[lane] = ch;
                    chains[lane] = ch as u32;
                    for w in 0..4 {
                        pm[w][lane] = m0_prf_leaf[lf][w];
                        hm[w][lane] = m0_hash_leaf[lf][w];
                    }
                }
                let m0_p = [
                    _mm512_loadu_si512(pm[0].as_ptr() as *const __m512i),
                    _mm512_loadu_si512(pm[1].as_ptr() as *const __m512i),
                    _mm512_loadu_si512(pm[2].as_ptr() as *const __m512i),
                    _mm512_loadu_si512(pm[3].as_ptr() as *const __m512i),
                ];
                let m0_h = [
                    _mm512_loadu_si512(hm[0].as_ptr() as *const __m512i),
                    _mm512_loadu_si512(hm[1].as_ptr() as *const __m512i),
                    _mm512_loadu_si512(hm[2].as_ptr() as *const __m512i),
                    _mm512_loadu_si512(hm[3].as_ptr() as *const __m512i),
                ];
                let w6 = _mm512_loadu_si512(chains.as_ptr() as *const __m512i);

                let mut st = hash_f_16way_avx512(&init, &m0_p, w6, zero, &sk_v);
                if let Some((cap_lf, ref mut tbl)) = capture {
                    let mut tmp = [[0u32; 4]; 16];
                    store_16_nodes(&st, &mut tmp);
                    for lane in 0..16usize {
                        if batch * 16 + lane < 140 && lane_leaf[lane] == cap_lf {
                            tbl[lane_chain[lane]][0] = tmp[lane];
                        }
                    }
                }

                for step in 0..15u32 {
                    let w7 = _mm512_set1_epi32(step as i32);
                    st = hash_f_16way_avx512(&init, &m0_h, w6, w7, &st);
                    if let Some((cap_lf, ref mut tbl)) = capture {
                        let mut tmp = [[0u32; 4]; 16];
                        store_16_nodes(&st, &mut tmp);
                        for lane in 0..16usize {
                            if batch * 16 + lane < 140 && lane_leaf[lane] == cap_lf {
                                tbl[lane_chain[lane]][step as usize + 1] = tmp[lane];
                            }
                        }
                    }
                }

                let mut out16 = [[0u32; 4]; 16];
                store_16_nodes(&st, &mut out16);
                for lane in 0..16usize {
                    if batch * 16 + lane < 140 {
                        ends[lane_leaf[lane]][lane_chain[lane]] = out16[lane];
                    }
                }
            }

            let mut out = [[0u32; 4]; 4];
            for lf in 0..4usize {
                out[lf] = self.hash_tl_nodes(
                    adrs_c_bytes(layer, tree, ADRS_WOTS_PK, base_leaf + lf as u32, 0, 0),
                    &ends[lf],
                );
            }
            out
        }
    }

    pub fn wots_pkgen(&self, sk_seed: Node, layer: u8, tree: u64, keypair: u32) -> Node {
        if std::is_x86_feature_detected!("avx512f") {
            let tbl = unsafe { self.wots_chain_table_avx512(sk_seed, layer, tree, keypair) };
            let mut ends = [[0u32; 4]; 35];
            for c in 0..35 {
                ends[c] = tbl[c][15];
            }
            self.hash_tl_nodes(adrs_c_bytes(layer, tree, ADRS_WOTS_PK, keypair, 0, 0), &ends)
        } else {
            let m0_prf = adrs_m0(layer, tree, ADRS_WOTS_PRF, keypair);
            let m0_hash = adrs_m0(layer, tree, ADRS_WOTS_HASH, keypair);
            let mut ends = [[0u32; 4]; 35];
            for c in 0..35u32 {
                let mut v = self.hash_f(m0_prf, c, 0, sk_seed);
                for s in 0..15u32 {
                    v = self.hash_f(m0_hash, c, s, v);
                }
                ends[c as usize] = v;
            }
            self.hash_tl_nodes(adrs_c_bytes(layer, tree, ADRS_WOTS_PK, keypair, 0, 0), &ends)
        }
    }

    pub fn wots_chain_table(&self, sk_seed: Node, layer: u8, tree: u64, leaf: u32) -> [[Node; 16]; 35] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.wots_chain_table_avx512(sk_seed, layer, tree, leaf) }
        } else {
            let m0_prf = adrs_m0(layer, tree, ADRS_WOTS_PRF, leaf);
            let m0_hash = adrs_m0(layer, tree, ADRS_WOTS_HASH, leaf);
            let mut tbl = [[[0u32; 4]; 16]; 35];
            for c in 0..35usize {
                let mut v = self.hash_f(m0_prf, c as u32, 0, sk_seed);
                tbl[c][0] = v;
                for s in 0..15usize {
                    v = self.hash_f(m0_hash, c as u32, s as u32, v);
                    tbl[c][s + 1] = v;
                }
            }
            tbl
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn wots_chain_table_avx512(&self, sk_seed: Node, layer: u8, tree: u64, leaf: u32) -> [[Node; 16]; 35] {
        unsafe {
            let init = self.state();
            let sk_v = [
                _mm512_set1_epi32(sk_seed[0] as i32),
                _mm512_set1_epi32(sk_seed[1] as i32),
                _mm512_set1_epi32(sk_seed[2] as i32),
                _mm512_set1_epi32(sk_seed[3] as i32),
            ];
            let m0p = adrs_m0(layer, tree, ADRS_WOTS_PRF, leaf);
            let m0h = adrs_m0(layer, tree, ADRS_WOTS_HASH, leaf);
            let m0_p = [
                _mm512_set1_epi32(m0p[0] as i32),
                _mm512_set1_epi32(m0p[1] as i32),
                _mm512_set1_epi32(m0p[2] as i32),
                _mm512_set1_epi32(m0p[3] as i32),
            ];
            let m0_h = [
                _mm512_set1_epi32(m0h[0] as i32),
                _mm512_set1_epi32(m0h[1] as i32),
                _mm512_set1_epi32(m0h[2] as i32),
                _mm512_set1_epi32(m0h[3] as i32),
            ];
            let zero = _mm512_setzero_si512();
            let mut tbl = [[[0u32; 4]; 16]; 35];

            for b in 0..3usize {
                let mut cs = [0u32; 16];
                for l in 0..16usize {
                    cs[l] = (b * 16 + l).min(34) as u32;
                }
                let w6 = _mm512_loadu_si512(cs.as_ptr() as *const __m512i);
                let mut st = hash_f_16way_avx512(&init, &m0_p, w6, zero, &sk_v);
                let mut tmp = [[0u32; 4]; 16];
                store_16_nodes(&st, &mut tmp);
                for l in 0..16usize {
                    if b * 16 + l < 35 {
                        tbl[b * 16 + l][0] = tmp[l];
                    }
                }
                for step in 0..15usize {
                    st = hash_f_16way_avx512(&init, &m0_h, w6, _mm512_set1_epi32(step as i32), &st);
                    store_16_nodes(&st, &mut tmp);
                    for l in 0..16usize {
                        if b * 16 + l < 35 {
                            tbl[b * 16 + l][step + 1] = tmp[l];
                        }
                    }
                }
            }
            tbl
        }
    }

    /// 16-lane AVX-512 LPT dynamic-refill `wots_pkFromSig`!
    pub fn wots_pk_from_sig_fast(
        &self,
        sig: &[Node; 35],
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> Node {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { self.wots_pk_from_sig_avx512(sig, lens, layer, tree, leaf) }
        } else {
            let m0_hash = adrs_m0(layer, tree, ADRS_WOTS_HASH, leaf);
            let mut ends = *sig;
            for c in 0..35usize {
                let mut x = sig[c];
                for s in lens[c]..15 {
                    x = self.hash_f(m0_hash, c as u32, s as u32, x);
                }
                ends[c] = x;
            }
            self.hash_tl_nodes(adrs_c_bytes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn wots_pk_from_sig_avx512(
        &self,
        sig: &[Node; 35],
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> Node {
        unsafe {
            let init = self.state();
            let m0h = adrs_m0(layer, tree, ADRS_WOTS_HASH, leaf);
            let m0_h = [
                _mm512_set1_epi32(m0h[0] as i32),
                _mm512_set1_epi32(m0h[1] as i32),
                _mm512_set1_epi32(m0h[2] as i32),
                _mm512_set1_epi32(m0h[3] as i32),
            ];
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

            let mut lane_c = [0u32; 16];
            let mut lane_s = [0u32; 16];
            let mut lane_rem = [0u8; 16];
            let mut lane_v = [[0u32; 4]; 16];
            let mut next = 0usize;

            for l in 0..16usize {
                if next < total {
                    let c = order[next] as usize;
                    next += 1;
                    lane_c[l] = c as u32;
                    lane_s[l] = lens[c] as u32;
                    lane_rem[l] = 15 - lens[c];
                    lane_v[l] = sig[c];
                }
            }

            loop {
                let mut active = 0usize;
                let mut min_rem = 255u8;
                for l in 0..16usize {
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
                if active <= 2 {
                    for l in 0..16usize {
                        if lane_rem[l] > 0 {
                            let mut v = lane_v[l];
                            for s in lane_s[l]..15 {
                                v = self.hash_f(m0h, lane_c[l], s, v);
                            }
                            ends[lane_c[l] as usize] = v;
                        }
                    }
                    break;
                }

                let mut v_reg = load_16_nodes(&lane_v);
                let w6 = _mm512_loadu_si512(lane_c.as_ptr() as *const __m512i);
                let mut w7 = _mm512_loadu_si512(lane_s.as_ptr() as *const __m512i);
                let one = _mm512_set1_epi32(1);
                for _ in 0..min_rem {
                    v_reg = hash_f_16way_avx512(&init, &m0_h, w6, w7, &v_reg);
                    w7 = _mm512_add_epi32(w7, one);
                }
                store_16_nodes(&v_reg, &mut lane_v);

                for l in 0..16usize {
                    if lane_rem[l] > 0 {
                        lane_s[l] += min_rem as u32;
                        lane_rem[l] -= min_rem;
                        if lane_rem[l] == 0 {
                            ends[lane_c[l] as usize] = lane_v[l];
                            if next < total {
                                let c = order[next] as usize;
                                next += 1;
                                lane_c[l] = c as u32;
                                lane_s[l] = lens[c] as u32;
                                lane_rem[l] = 15 - lens[c];
                                lane_v[l] = sig[c];
                            }
                        }
                    }
                }
            }
            self.hash_tl_nodes(adrs_c_bytes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }
    }

    pub fn wots_sign_fast(
        &self,
        sk_seed: Node,
        lens: &[u8; 35],
        layer: u8,
        tree: u64,
        leaf: u32,
    ) -> [Node; 35] {
        if std::is_x86_feature_detected!("avx512f") {
            let tbl = unsafe { self.wots_chain_table_avx512(sk_seed, layer, tree, leaf) };
            let mut sig = [[0u32; 4]; 35];
            for c in 0..35 {
                sig[c] = tbl[c][lens[c] as usize];
            }
            sig
        } else {
            let m0_prf = adrs_m0(layer, tree, ADRS_WOTS_PRF, leaf);
            let m0_hash = adrs_m0(layer, tree, ADRS_WOTS_HASH, leaf);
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
    }

    pub fn fors_4leaves(
        &self,
        sk_seed: Node,
        m0_prf: [u32; 4],
        m0_tree: [u32; 4],
        base_idx: u32,
        target_idx: u32,
        out_sk: &mut Option<Node>,
    ) -> [Node; 4] {
        let mut out = [[0u32; 4]; 4];
        for i in 0..4u32 {
            let idx = base_idx + i;
            let sk = self.hash_f(m0_prf, 0, idx, sk_seed);
            if idx == target_idx {
                *out_sk = Some(sk);
            }
            out[i as usize] = self.hash_f(m0_tree, 0, idx, sk);
        }
        out
    }

    /// 16-way AVX-512 zero-allocation stack-streaming FORS tree!
    /// Computes 16 FORS leaves in ONE SINGLE 16-way AVX-512 PRF + ONE SINGLE 16-way F!
    pub fn fors_tree_stack(
        &self,
        sk_seed: Node,
        m0_prf: [u32; 4],
        m0_tree: [u32; 4],
        height: usize,
        base_idx: u32,
        target_local: u32,
    ) -> (Node, [Node; 12], Node) {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                self.fors_tree_stack_avx512(sk_seed, m0_prf, m0_tree, height, base_idx, target_local)
            }
        } else {
            let num_leaves = 1usize << height;
            let target_global = base_idx + target_local;
            let mut level = vec![[0u32; 4]; num_leaves];
            let mut sk_val = None;
            let mut i = 0usize;
            while i + 4 <= num_leaves {
                let res = self.fors_4leaves(sk_seed, m0_prf, m0_tree, base_idx + i as u32, target_global, &mut sk_val);
                level[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            let mut auth = [[0u32; 4]; 12];
            let mut idx = target_local as usize;
            let mut level_base = base_idx;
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
            (sk_val.unwrap(), auth, level[0])
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn fors_tree_stack_avx512(
        &self,
        sk_seed: Node,
        m0_prf: [u32; 4],
        m0_tree: [u32; 4],
        height: usize,
        base_idx: u32,
        target_local: u32,
    ) -> (Node, [Node; 12], Node) {
        unsafe {
            let init = self.state();
            let zero = _mm512_setzero_si512();
            let sk_v = [
                _mm512_set1_epi32(sk_seed[0] as i32),
                _mm512_set1_epi32(sk_seed[1] as i32),
                _mm512_set1_epi32(sk_seed[2] as i32),
                _mm512_set1_epi32(sk_seed[3] as i32),
            ];
            let m0_p = [
                _mm512_set1_epi32(m0_prf[0] as i32),
                _mm512_set1_epi32(m0_prf[1] as i32),
                _mm512_set1_epi32(m0_prf[2] as i32),
                _mm512_set1_epi32(m0_prf[3] as i32),
            ];
            let m0_t = [
                _mm512_set1_epi32(m0_tree[0] as i32),
                _mm512_set1_epi32(m0_tree[1] as i32),
                _mm512_set1_epi32(m0_tree[2] as i32),
                _mm512_set1_epi32(m0_tree[3] as i32),
            ];

            let num_leaves = 1usize << height;
            let target_global = base_idx + target_local;
            let target_u = target_local as usize;
            let mut target_sk = [0u32; 4];
            let mut auth = [[0u32; 4]; 12];

            let mut stack_node = [[0u32; 4]; 13];
            let mut stack_h = [0usize; 13];
            let mut sp = 0usize;

            // Process 32 leaves per chunk: 2x 16-way PRF + 2x 16-way F -> 1x 16-way h=1 -> 1x 8-way h=2!
            let mut l0 = [[0u32; 4]; 32];
            let mut l1 = [[0u32; 4]; 16];
            let mut l2 = [[0u32; 4]; 16];

            let mut base = 0usize;
            while base < num_leaves {
                for half in 0..2usize {
                    let idx0 = base_idx + (base + half * 16) as u32;
                    let mut idxs = [0u32; 16];
                    for l in 0..16 {
                        idxs[l] = idx0 + l as u32;
                    }
                    let w7 = _mm512_loadu_si512(idxs.as_ptr() as *const __m512i);
                    let sks = hash_f_16way_avx512(&init, &m0_p, zero, w7, &sk_v);
                    if target_global >= idx0 && target_global < idx0 + 16 {
                        let mut tmp = [[0u32; 4]; 16];
                        store_16_nodes(&sks, &mut tmp);
                        target_sk = tmp[(target_global - idx0) as usize];
                    }
                    let lv = hash_f_16way_avx512(&init, &m0_t, zero, w7, &sks);
                    let mut tmp = [[0u32; 4]; 16];
                    store_16_nodes(&lv, &mut tmp);
                    l0[half * 16..half * 16 + 16].copy_from_slice(&tmp);
                }
                if (target_u ^ 1) >= base && (target_u ^ 1) < base + 32 {
                    auth[0] = l0[(target_u ^ 1) - base];
                }

                // Height 1: 32 -> 16 in ONE 16-way AVX-512 H call!
                let h1_base = (base_idx + base as u32) >> 1;
                let mut lefts = [[0u32; 4]; 16];
                let mut rights = [[0u32; 4]; 16];
                let mut idxs = [0u32; 16];
                for p in 0..16 {
                    lefts[p] = l0[2 * p];
                    rights[p] = l0[2 * p + 1];
                    idxs[p] = h1_base + p as u32;
                }
                let lv = load_16_nodes(&lefts);
                let rv = load_16_nodes(&rights);
                let h1 = hash_h_16way_avx512(&init, m0_tree, 1, _mm512_loadu_si512(idxs.as_ptr() as *const __m512i), &lv, &rv);
                store_16_nodes(&h1, &mut l1);
                let t1_sib = (target_u >> 1) ^ 1;
                if t1_sib >= (base >> 1) && t1_sib < (base >> 1) + 16 {
                    auth[1] = l1[t1_sib - (base >> 1)];
                }

                // Height 2: 16 -> 8 in ONE AVX-512 H call (8 active lanes)!
                let h2_base = (base_idx + base as u32) >> 2;
                for p in 0..8 {
                    lefts[p] = l1[2 * p];
                    rights[p] = l1[2 * p + 1];
                    idxs[p] = h2_base + p as u32;
                }
                let lv = load_16_nodes(&lefts);
                let rv = load_16_nodes(&rights);
                let h2 = hash_h_16way_avx512(&init, m0_tree, 2, _mm512_loadu_si512(idxs.as_ptr() as *const __m512i), &lv, &rv);
                store_16_nodes(&h2, &mut l2);
                let t2_sib = (target_u >> 2) ^ 1;
                if t2_sib >= (base >> 2) && t2_sib < (base >> 2) + 8 {
                    auth[2] = l2[t2_sib - (base >> 2)];
                }

                // Heights 3 (8->4), 4 (4->2), 5 (2->1) via SHA-NI (~0.2 us)
                let h3_base = (base_idx + base as u32) >> 3;
                let mut l3 = [[0u32; 4]; 4];
                for p in 0..4 {
                    l3[p] = self.hash_h(m0_tree, 3, h3_base + p as u32, l2[2 * p], l2[2 * p + 1]);
                }
                let t3_sib = (target_u >> 3) ^ 1;
                if t3_sib >= (base >> 3) && t3_sib < (base >> 3) + 4 {
                    auth[3] = l3[t3_sib - (base >> 3)];
                }

                let h4_base = (base_idx + base as u32) >> 4;
                let l4_0 = self.hash_h(m0_tree, 4, h4_base, l3[0], l3[1]);
                let l4_1 = self.hash_h(m0_tree, 4, h4_base + 1, l3[2], l3[3]);
                let t4_sib = (target_u >> 4) ^ 1;
                if t4_sib == (base >> 4) {
                    auth[4] = l4_0;
                } else if t4_sib == (base >> 4) + 1 {
                    auth[4] = l4_1;
                }

                let h5_idx = (base_idx + base as u32) >> 5;
                let mut cur = self.hash_h(m0_tree, 5, h5_idx, l4_0, l4_1);
                let mut cur_h = 5usize;
                let mut cur_local = base >> 5;
                if cur_h < height && cur_local == ((target_u >> 5) ^ 1) {
                    auth[5] = cur;
                }

                while sp > 0 && stack_h[sp - 1] == cur_h {
                    sp -= 1;
                    let left = stack_node[sp];
                    cur_h += 1;
                    cur_local >>= 1;
                    let global_idx = (base_idx >> cur_h) + cur_local as u32;
                    cur = self.hash_h(m0_tree, cur_h as u32, global_idx, left, cur);
                    if cur_h < height && cur_local == ((target_u >> cur_h) ^ 1) {
                        auth[cur_h] = cur;
                    }
                }
                stack_node[sp] = cur;
                stack_h[sp] = cur_h;
                sp += 1;

                base += 32;
            }
            (target_sk, auth, stack_node[0])
        }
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
                let auth = bytes_to_node(sig[a_off..a_off + 16].try_into().unwrap());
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
}
