//! Native `x86_64` AVX-512 (16-way vertical SHA-256) + SHA-NI hardware backend for FIPS 205
//! `SLH-DSA-SHA2-128{s,f}` (runtime-dispatched via `is_x86_feature_detected!`, with portable fallback).

use crate::params::{
    ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF, adrs_c_bytes, adrs_m0,
};
use super::{Node, SHA256_IV, SHA256_K, Sha256Midstate, bytes_to_node};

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

/// 4-stream interleaved SHA-NI compression using AVX-512VL's 32 EVEX XMM registers (`xmm0..xmm31`)
/// to saturate Zen 5's dual SHA-NI pipes without stack spills.
#[inline]
#[target_feature(enable = "sha", enable = "avx512vl", enable = "avx512f", enable = "sse4.1", enable = "ssse3")]
unsafe fn sha256_compress_4way_shani(init: &[u32; 8], w: &[[u32; 16]; 4]) -> [Node; 4] {
    unsafe {
        let abef_save = _mm_set_epi32(
            init[0] as i32,
            init[1] as i32,
            init[4] as i32,
            init[5] as i32,
        );
        let cdgh_save = _mm_set_epi32(
            init[2] as i32,
            init[3] as i32,
            init[6] as i32,
            init[7] as i32,
        );

        let mut s0_0 = abef_save;
        let mut s1_0 = cdgh_save;
        let mut s0_1 = abef_save;
        let mut s1_1 = cdgh_save;
        let mut s0_2 = abef_save;
        let mut s1_2 = cdgh_save;
        let mut s0_3 = abef_save;
        let mut s1_3 = cdgh_save;

        let mut m0_0 = _mm_loadu_si128(w[0].as_ptr() as *const __m128i);
        let mut m1_0 = _mm_loadu_si128(w[0].as_ptr().add(4) as *const __m128i);
        let mut m2_0 = _mm_loadu_si128(w[0].as_ptr().add(8) as *const __m128i);
        let mut m3_0 = _mm_loadu_si128(w[0].as_ptr().add(12) as *const __m128i);

        let mut m0_1 = _mm_loadu_si128(w[1].as_ptr() as *const __m128i);
        let mut m1_1 = _mm_loadu_si128(w[1].as_ptr().add(4) as *const __m128i);
        let mut m2_1 = _mm_loadu_si128(w[1].as_ptr().add(8) as *const __m128i);
        let mut m3_1 = _mm_loadu_si128(w[1].as_ptr().add(12) as *const __m128i);

        let mut m0_2 = _mm_loadu_si128(w[2].as_ptr() as *const __m128i);
        let mut m1_2 = _mm_loadu_si128(w[2].as_ptr().add(4) as *const __m128i);
        let mut m2_2 = _mm_loadu_si128(w[2].as_ptr().add(8) as *const __m128i);
        let mut m3_2 = _mm_loadu_si128(w[2].as_ptr().add(12) as *const __m128i);

        let mut m0_3 = _mm_loadu_si128(w[3].as_ptr() as *const __m128i);
        let mut m1_3 = _mm_loadu_si128(w[3].as_ptr().add(4) as *const __m128i);
        let mut m2_3 = _mm_loadu_si128(w[3].as_ptr().add(8) as *const __m128i);
        let mut m3_3 = _mm_loadu_si128(w[3].as_ptr().add(12) as *const __m128i);

        let k_ptr = SHA256_K.as_ptr();

        macro_rules! rnd4_sched_x4 {
            ($i:expr,
             $a0:ident,$a1:ident,$a2:ident,$a3:ident,
             $b0:ident,$b1:ident,$b2:ident,$b3:ident,
             $c0:ident,$c1:ident,$c2:ident,$c3:ident,
             $d0:ident,$d1:ident,$d2:ident,$d3:ident) => {{
                let kv = _mm_loadu_si128(k_ptr.add($i) as *const __m128i);

                let ma = _mm_add_epi32($a0, kv);
                let mb = _mm_add_epi32($b0, kv);
                let mc = _mm_add_epi32($c0, kv);
                let md = _mm_add_epi32($d0, kv);

                s1_0 = _mm_sha256rnds2_epu32(s1_0, s0_0, ma);
                s1_1 = _mm_sha256rnds2_epu32(s1_1, s0_1, mb);
                s1_2 = _mm_sha256rnds2_epu32(s1_2, s0_2, mc);
                s1_3 = _mm_sha256rnds2_epu32(s1_3, s0_3, md);

                let ma_hi = _mm_shuffle_epi32(ma, 0x0E);
                let mb_hi = _mm_shuffle_epi32(mb, 0x0E);
                let mc_hi = _mm_shuffle_epi32(mc, 0x0E);
                let md_hi = _mm_shuffle_epi32(md, 0x0E);

                s0_0 = _mm_sha256rnds2_epu32(s0_0, s1_0, ma_hi);
                s0_1 = _mm_sha256rnds2_epu32(s0_1, s1_1, mb_hi);
                s0_2 = _mm_sha256rnds2_epu32(s0_2, s1_2, mc_hi);
                s0_3 = _mm_sha256rnds2_epu32(s0_3, s1_3, md_hi);

                $a0 = _mm_sha256msg1_epu32($a0, $a1);
                $b0 = _mm_sha256msg1_epu32($b0, $b1);
                $c0 = _mm_sha256msg1_epu32($c0, $c1);
                $d0 = _mm_sha256msg1_epu32($d0, $d1);

                $a0 = _mm_add_epi32($a0, _mm_alignr_epi8($a3, $a2, 4));
                $b0 = _mm_add_epi32($b0, _mm_alignr_epi8($b3, $b2, 4));
                $c0 = _mm_add_epi32($c0, _mm_alignr_epi8($c3, $c2, 4));
                $d0 = _mm_add_epi32($d0, _mm_alignr_epi8($d3, $d2, 4));

                $a0 = _mm_sha256msg2_epu32($a0, $a3);
                $b0 = _mm_sha256msg2_epu32($b0, $b3);
                $c0 = _mm_sha256msg2_epu32($c0, $c3);
                $d0 = _mm_sha256msg2_epu32($d0, $d3);
            }};
        }

        macro_rules! rnd4_nosched_x4 {
            ($i:expr, $a0:ident, $b0:ident, $c0:ident, $d0:ident) => {{
                let kv = _mm_loadu_si128(k_ptr.add($i) as *const __m128i);
                let ma = _mm_add_epi32($a0, kv);
                let mb = _mm_add_epi32($b0, kv);
                let mc = _mm_add_epi32($c0, kv);
                let md = _mm_add_epi32($d0, kv);

                s1_0 = _mm_sha256rnds2_epu32(s1_0, s0_0, ma);
                s1_1 = _mm_sha256rnds2_epu32(s1_1, s0_1, mb);
                s1_2 = _mm_sha256rnds2_epu32(s1_2, s0_2, mc);
                s1_3 = _mm_sha256rnds2_epu32(s1_3, s0_3, md);

                let ma_hi = _mm_shuffle_epi32(ma, 0x0E);
                let mb_hi = _mm_shuffle_epi32(mb, 0x0E);
                let mc_hi = _mm_shuffle_epi32(mc, 0x0E);
                let md_hi = _mm_shuffle_epi32(md, 0x0E);

                s0_0 = _mm_sha256rnds2_epu32(s0_0, s1_0, ma_hi);
                s0_1 = _mm_sha256rnds2_epu32(s0_1, s1_1, mb_hi);
                s0_2 = _mm_sha256rnds2_epu32(s0_2, s1_2, mc_hi);
                s0_3 = _mm_sha256rnds2_epu32(s0_3, s1_3, md_hi);
            }};
        }

        rnd4_sched_x4!(0,  m0_0,m1_0,m2_0,m3_0, m0_1,m1_1,m2_1,m3_1, m0_2,m1_2,m2_2,m3_2, m0_3,m1_3,m2_3,m3_3);
        rnd4_sched_x4!(4,  m1_0,m2_0,m3_0,m0_0, m1_1,m2_1,m3_1,m0_1, m1_2,m2_2,m3_2,m0_2, m1_3,m2_3,m3_3,m0_3);
        rnd4_sched_x4!(8,  m2_0,m3_0,m0_0,m1_0, m2_1,m3_1,m0_1,m1_1, m2_2,m3_2,m0_2,m1_2, m2_3,m3_3,m0_3,m1_3);
        rnd4_sched_x4!(12, m3_0,m0_0,m1_0,m2_0, m3_1,m0_1,m1_1,m2_1, m3_2,m0_2,m1_2,m2_2, m3_3,m0_3,m1_3,m2_3);

        rnd4_sched_x4!(16, m0_0,m1_0,m2_0,m3_0, m0_1,m1_1,m2_1,m3_1, m0_2,m1_2,m2_2,m3_2, m0_3,m1_3,m2_3,m3_3);
        rnd4_sched_x4!(20, m1_0,m2_0,m3_0,m0_0, m1_1,m2_1,m3_1,m0_1, m1_2,m2_2,m3_2,m0_2, m1_3,m2_3,m3_3,m0_3);
        rnd4_sched_x4!(24, m2_0,m3_0,m0_0,m1_0, m2_1,m3_1,m0_1,m1_1, m2_2,m3_2,m0_2,m1_2, m2_3,m3_3,m0_3,m1_3);
        rnd4_sched_x4!(28, m3_0,m0_0,m1_0,m2_0, m3_1,m0_1,m1_1,m2_1, m3_2,m0_2,m1_2,m2_2, m3_3,m0_3,m1_3,m2_3);

        rnd4_sched_x4!(32, m0_0,m1_0,m2_0,m3_0, m0_1,m1_1,m2_1,m3_1, m0_2,m1_2,m2_2,m3_2, m0_3,m1_3,m2_3,m3_3);
        rnd4_sched_x4!(36, m1_0,m2_0,m3_0,m0_0, m1_1,m2_1,m3_1,m0_1, m1_2,m2_2,m3_2,m0_2, m1_3,m2_3,m3_3,m0_3);
        rnd4_sched_x4!(40, m2_0,m3_0,m0_0,m1_0, m2_1,m3_1,m0_1,m1_1, m2_2,m3_2,m0_2,m1_2, m2_3,m3_3,m0_3,m1_3);
        rnd4_sched_x4!(44, m3_0,m0_0,m1_0,m2_0, m3_1,m0_1,m1_1,m2_1, m3_2,m0_2,m1_2,m2_2, m3_3,m0_3,m1_3,m2_3);

        rnd4_nosched_x4!(48, m0_0, m0_1, m0_2, m0_3);
        rnd4_nosched_x4!(52, m1_0, m1_1, m1_2, m1_3);
        rnd4_nosched_x4!(56, m2_0, m2_1, m2_2, m2_3);
        rnd4_nosched_x4!(60, m3_0, m3_1, m3_2, m3_3);

        #[inline(always)]
        unsafe fn extract_abcd(s0: __m128i, s1: __m128i, abef: __m128i, cdgh: __m128i) -> Node {
            let a = _mm_add_epi32(s0, abef);
            let c = _mm_add_epi32(s1, cdgh);
            let mut o0 = [0u32; 4];
            let mut o1 = [0u32; 4];
            _mm_storeu_si128(o0.as_mut_ptr() as *mut __m128i, a);
            _mm_storeu_si128(o1.as_mut_ptr() as *mut __m128i, c);
            [o0[3], o0[2], o1[3], o1[2]]
        }

        [
            extract_abcd(s0_0, s1_0, abef_save, cdgh_save),
            extract_abcd(s0_1, s1_1, abef_save, cdgh_save),
            extract_abcd(s0_2, s1_2, abef_save, cdgh_save),
            extract_abcd(s0_3, s1_3, abef_save, cdgh_save),
        ]
    }
}

/// Scalar `RoundsPrefix` helper: advances SHA-256 rounds `0..4` once in scalar over uniform
/// ADRS words `w0..w3` and returns `[a, b, c, d, e, f, g, h]` ready to broadcast at Round 4.
#[inline(always)]
fn sha256_rounds_prefix_r4(init: &[u32; 8], w0: u32, w1: u32, w2: u32, w3: u32) -> [u32; 8] {
    #[inline(always)]
    fn step(s: &mut [u32; 8], w: u32, k: u32) {
        let s1 = s[4].rotate_right(6) ^ s[4].rotate_right(11) ^ s[4].rotate_right(25);
        let ch = (s[4] & s[5]) ^ ((!s[4]) & s[6]);
        let t1 = s[7]
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(w);
        let s0 = s[0].rotate_right(2) ^ s[0].rotate_right(13) ^ s[0].rotate_right(22);
        let maj = (s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]);
        let t2 = s0.wrapping_add(maj);
        s[7] = s[6];
        s[6] = s[5];
        s[5] = s[4];
        s[4] = s[3].wrapping_add(t1);
        s[3] = s[2];
        s[2] = s[1];
        s[1] = s[0];
        s[0] = t1.wrapping_add(t2);
    }
    let mut s = *init;
    step(&mut s, w0, SHA256_K[0]);
    step(&mut s, w1, SHA256_K[1]);
    step(&mut s, w2, SHA256_K[2]);
    step(&mut s, w3, SHA256_K[3]);
    s
}

/// Scalar `RoundsPrefix` helper for `Avx512HoistR5` when `m0[0..4]` and `word6` are uniform across
/// all 16 lanes (e.g., FORS leaf generation where `word6 == 0` and `word7 < 65536`).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn precompute_r5_scalar_avx512(
    init: &[u32; 8],
    m0: [u32; 4],
    word6: u32,
) -> Avx512HoistR5 {
    #[inline(always)]
    fn sig0_u32(x: u32) -> u32 {
        x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
    }
    let w0 = m0[0];
    let w1 = m0[1];
    let w2 = m0[2];
    let w3 = m0[3] | (word6 >> 16);
    let w4 = word6 << 16;

    let mut s = sha256_rounds_prefix_r4(init, w0, w1, w2, w3);
    // Round 4 in scalar over w4
    let s1 = s[4].rotate_right(6) ^ s[4].rotate_right(11) ^ s[4].rotate_right(25);
    let ch = (s[4] & s[5]) ^ ((!s[4]) & s[6]);
    let t1 = s[7]
        .wrapping_add(s1)
        .wrapping_add(ch)
        .wrapping_add(SHA256_K[4])
        .wrapping_add(w4);
    let s0 = s[0].rotate_right(2) ^ s[0].rotate_right(13) ^ s[0].rotate_right(22);
    let maj = (s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]);
    let t2 = s0.wrapping_add(maj);
    s[7] = s[6];
    s[6] = s[5];
    s[5] = s[4];
    s[4] = s[3].wrapping_add(t1);
    s[3] = s[2];
    s[2] = s[1];
    s[1] = s[0];
    s[0] = t1.wrapping_add(t2);

    let s1_816 = 816u32.rotate_right(17) ^ 816u32.rotate_right(19);
    Avx512HoistR5 {
        a: _mm512_set1_epi32(s[0] as i32),
        b: _mm512_set1_epi32(s[1] as i32),
        c: _mm512_set1_epi32(s[2] as i32),
        d: _mm512_set1_epi32(s[3] as i32),
        e: _mm512_set1_epi32(s[4] as i32),
        f: _mm512_set1_epi32(s[5] as i32),
        g: _mm512_set1_epi32(s[6] as i32),
        h: _mm512_set1_epi32(s[7] as i32),
        w0_16: _mm512_set1_epi32(w0.wrapping_add(sig0_u32(w1)) as i32),
        w1_17: _mm512_set1_epi32(w1.wrapping_add(sig0_u32(w2)).wrapping_add(s1_816) as i32),
        w2_18: _mm512_set1_epi32(w2.wrapping_add(sig0_u32(w3)) as i32),
        w3_19: _mm512_set1_epi32(w3.wrapping_add(sig0_u32(w4)) as i32),
        w4: _mm512_set1_epi32(w4 as i32),
    }
}

/// Identity asm barrier preserving critical-path addition order on latency-bound 16-way SHA-256.
macro_rules! pin_zmm {
    ($v:expr) => {{
        let mut x: __m512i = $v;
        core::arch::asm!("/* {0} */", inout(zmm_reg) x, options(pure, nomem, nostack));
        x
    }};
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
                let wk = _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32));
                let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                let a_next = _mm512_add_epi32(
                    pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)),
                    s0,
                );
                $d = e_next;
                $h = a_next;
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
                let wk = _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32));
                let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                let a_next = _mm512_add_epi32(
                    pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)),
                    s0,
                );
                $d = e_next;
                $h = a_next;
            }};
        }
        macro_rules! rnd16_z {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $ki:expr) => {{
                let wk = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
                let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                let a_next = _mm512_add_epi32(
                    pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)),
                    s0,
                );
                $d = e_next;
                $h = a_next;
            }};
        }

        let v816 = _mm512_set1_epi32(816);
        let s1_816 = _mm512_set1_epi32((816u32.rotate_right(17) ^ 816u32.rotate_right(19)) as i32);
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

/// Precomputed SHA-256 state after Rounds 0..4 (for `W[0..4]` invariant across WOTS+ steps)
/// plus pre-folded `W[16..19]` invariant terms.
struct Avx512HoistR5 {
    a: __m512i, b: __m512i, c: __m512i, d: __m512i,
    e: __m512i, f: __m512i, g: __m512i, h: __m512i,
    w0_16: __m512i,
    w1_17: __m512i,
    w2_18: __m512i,
    w3_19: __m512i,
    w4: __m512i,
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn precompute_r5_16way_avx512(
    init: &[u32; 8],
    m0: &[__m512i; 4],
    word6: __m512i,
) -> Avx512HoistR5 {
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

        let w0 = m0[0];
        let w1 = m0[1];
        let w2 = m0[2];
        let w3 = _mm512_or_si512(m0[3], _mm512_srli_epi32(word6, 16));
        let w4 = _mm512_slli_epi32(word6, 16);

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

        rnd16!(a, b, c, d, e, f, g, h, w0, 0);
        rnd16!(h, a, b, c, d, e, f, g, w1, 1);
        rnd16!(g, h, a, b, c, d, e, f, w2, 2);
        rnd16!(f, g, h, a, b, c, d, e, w3, 3);
        rnd16!(e, f, g, h, a, b, c, d, w4, 4);

        let s1_816 = _mm512_set1_epi32((816u32.rotate_right(17) ^ 816u32.rotate_right(19)) as i32);
        Avx512HoistR5 {
            a: d, b: e, c: f, d: g, e: h, f: a, g: b, h: c,
            w0_16: _mm512_add_epi32(w0, sig0!(w1)),
            w1_17: _mm512_add_epi32(_mm512_add_epi32(w1, sig0!(w2)), s1_816),
            w2_18: _mm512_add_epi32(w2, sig0!(w3)),
            w3_19: _mm512_add_epi32(w3, sig0!(w4)),
            w4,
        }
    }
}

/// 16-way AVX-512 `F` starting at Round 5 from a hoisted [`Avx512HoistR5`] (`word7 < 65536`).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_16way_avx512_from_r5(
    init: &[u32; 8],
    r5: &Avx512HoistR5,
    word7: __m512i,
    inp: &[__m512i; 4],
) -> [__m512i; 4] {
    unsafe {
        let mut d = r5.a;
        let mut e = r5.b;
        let mut f = r5.c;
        let mut g = r5.d;
        let mut h = r5.e;
        let mut a = r5.f;
        let mut b = r5.g;
        let mut c = r5.h;
        let k_ptr = SHA256_K.as_ptr();

        let mut w4 = r5.w4;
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
                let wk = _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32));
                let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                let a_next = _mm512_add_epi32(
                    pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)),
                    s0,
                );
                $d = e_next;
                $h = a_next;
            }};
        }
        macro_rules! rnd16_z {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $ki:expr) => {{
                let wk = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
                let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                let a_next = _mm512_add_epi32(
                    pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)),
                    s0,
                );
                $d = e_next;
                $h = a_next;
            }};
        }

        let v816 = _mm512_set1_epi32(816);
        let s0_816 = _mm512_set1_epi32((816u32.rotate_right(7) ^ 816u32.rotate_right(18) ^ (816u32 >> 3)) as i32);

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

        let mut w0 = _mm512_add_epi32(r5.w0_16, w9);
        rnd16!(a, b, c, d, e, f, g, h, w0, 16);
        let mut w1 = r5.w1_17;
        rnd16!(h, a, b, c, d, e, f, g, w1, 17);
        let mut w2 = _mm512_add_epi32(r5.w2_18, sig1!(w0));
        rnd16!(g, h, a, b, c, d, e, f, w2, 18);
        let mut w3 = _mm512_add_epi32(r5.w3_19, sig1!(w1));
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

/// 2x16 interleaved AVX-512 `F` from hoisted Round 5: pairs chains `c` and `c+1` to hide
/// Zen 5's 5-cycle `e`-recurrence latency across 4-wide 512-bit VALU ports!
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_2x16way_avx512_from_r5(
    init: &[u32; 8],
    r5_a: &Avx512HoistR5,
    r5_b: &Avx512HoistR5,
    word7: __m512i,
    inp_a: &[__m512i; 4],
    inp_b: &[__m512i; 4],
) -> ([__m512i; 4], [__m512i; 4]) {
    let mut da = r5_a.a; let mut ea = r5_a.b; let mut fa = r5_a.c; let mut ga = r5_a.d;
    let mut ha = r5_a.e; let mut aa = r5_a.f; let mut ba = r5_a.g; let mut ca = r5_a.h;

    let mut db = r5_b.a; let mut eb = r5_b.b; let mut fb = r5_b.c; let mut gb = r5_b.d;
    let mut hb = r5_b.e; let mut ab = r5_b.f; let mut bb = r5_b.g; let mut cb = r5_b.h;

    let k_ptr = SHA256_K.as_ptr();
    let v816 = _mm512_set1_epi32(816);
    let s0_816 = _mm512_set1_epi32((816u32.rotate_right(7) ^ 816u32.rotate_right(18) ^ (816u32 >> 3)) as i32);
    let w7_hi = _mm512_slli_epi32(word7, 16);
    let pad = _mm512_set1_epi32(0x8000u32 as i32);

    let mut wa = [_mm512_setzero_si512(); 16];
    wa[4] = r5_a.w4;
    wa[5] = _mm512_or_si512(w7_hi, _mm512_srli_epi32(inp_a[0], 16));
    wa[6] = _mm512_or_si512(_mm512_slli_epi32(inp_a[0], 16), _mm512_srli_epi32(inp_a[1], 16));
    wa[7] = _mm512_or_si512(_mm512_slli_epi32(inp_a[1], 16), _mm512_srli_epi32(inp_a[2], 16));
    wa[8] = _mm512_or_si512(_mm512_slli_epi32(inp_a[2], 16), _mm512_srli_epi32(inp_a[3], 16));
    wa[9] = _mm512_or_si512(_mm512_slli_epi32(inp_a[3], 16), pad);

    let mut wb = [_mm512_setzero_si512(); 16];
    wb[4] = r5_b.w4;
    wb[5] = _mm512_or_si512(w7_hi, _mm512_srli_epi32(inp_b[0], 16));
    wb[6] = _mm512_or_si512(_mm512_slli_epi32(inp_b[0], 16), _mm512_srli_epi32(inp_b[1], 16));
    wb[7] = _mm512_or_si512(_mm512_slli_epi32(inp_b[1], 16), _mm512_srli_epi32(inp_b[2], 16));
    wb[8] = _mm512_or_si512(_mm512_slli_epi32(inp_b[2], 16), _mm512_srli_epi32(inp_b[3], 16));
    wb[9] = _mm512_or_si512(_mm512_slli_epi32(inp_b[3], 16), pad);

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
    macro_rules! rnd2 {
        ($aa:ident,$ba:ident,$ca:ident,$da:ident,$ea:ident,$fa:ident,$ga:ident,$ha:ident,
         $ab:ident,$bb:ident,$cb:ident,$db:ident,$eb:ident,$fb:ident,$gb:ident,$hb:ident,
         $wia:expr, $wib:expr, $ki:expr) => {{
            let kv = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
            let s1a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ea, 6), _mm512_ror_epi32($ea, 11), _mm512_ror_epi32($ea, 25), 0x96);
            let s1b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($eb, 6), _mm512_ror_epi32($eb, 11), _mm512_ror_epi32($eb, 25), 0x96);
            let cha = _mm512_ternarylogic_epi32($ea, $fa, $ga, 0xCA);
            let chb = _mm512_ternarylogic_epi32($eb, $fb, $gb, 0xCA);
            let t1a = _mm512_add_epi32(_mm512_add_epi32($ha, s1a), _mm512_add_epi32(cha, _mm512_add_epi32($wia, kv)));
            let t1b = _mm512_add_epi32(_mm512_add_epi32($hb, s1b), _mm512_add_epi32(chb, _mm512_add_epi32($wib, kv)));
            let s0a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($aa, 2), _mm512_ror_epi32($aa, 13), _mm512_ror_epi32($aa, 22), 0x96);
            let s0b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ab, 2), _mm512_ror_epi32($ab, 13), _mm512_ror_epi32($ab, 22), 0x96);
            let maja = _mm512_ternarylogic_epi32($aa, $ba, $ca, 0xE8);
            let majb = _mm512_ternarylogic_epi32($ab, $bb, $cb, 0xE8);
            $da = _mm512_add_epi32($da, t1a);
            $db = _mm512_add_epi32($db, t1b);
            $ha = _mm512_add_epi32(t1a, _mm512_add_epi32(s0a, maja));
            $hb = _mm512_add_epi32(t1b, _mm512_add_epi32(s0b, majb));
        }};
    }
    macro_rules! rnd2_z {
        ($aa:ident,$ba:ident,$ca:ident,$da:ident,$ea:ident,$fa:ident,$ga:ident,$ha:ident,
         $ab:ident,$bb:ident,$cb:ident,$db:ident,$eb:ident,$fb:ident,$gb:ident,$hb:ident,
         $ki:expr) => {{
            let kv = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
            let s1a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ea, 6), _mm512_ror_epi32($ea, 11), _mm512_ror_epi32($ea, 25), 0x96);
            let s1b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($eb, 6), _mm512_ror_epi32($eb, 11), _mm512_ror_epi32($eb, 25), 0x96);
            let cha = _mm512_ternarylogic_epi32($ea, $fa, $ga, 0xCA);
            let chb = _mm512_ternarylogic_epi32($eb, $fb, $gb, 0xCA);
            let t1a = _mm512_add_epi32(_mm512_add_epi32($ha, s1a), _mm512_add_epi32(cha, kv));
            let t1b = _mm512_add_epi32(_mm512_add_epi32($hb, s1b), _mm512_add_epi32(chb, kv));
            let s0a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($aa, 2), _mm512_ror_epi32($aa, 13), _mm512_ror_epi32($aa, 22), 0x96);
            let s0b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ab, 2), _mm512_ror_epi32($ab, 13), _mm512_ror_epi32($ab, 22), 0x96);
            let maja = _mm512_ternarylogic_epi32($aa, $ba, $ca, 0xE8);
            let majb = _mm512_ternarylogic_epi32($ab, $bb, $cb, 0xE8);
            $da = _mm512_add_epi32($da, t1a);
            $db = _mm512_add_epi32($db, t1b);
            $ha = _mm512_add_epi32(t1a, _mm512_add_epi32(s0a, maja));
            $hb = _mm512_add_epi32(t1b, _mm512_add_epi32(s0b, majb));
        }};
    }

    rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, wa[5], wb[5], 5);
    rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, wa[6], wb[6], 6);
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, wa[7], wb[7], 7);
    rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, wa[8], wb[8], 8);
    rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, wa[9], wb[9], 9);
    rnd2_z!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, 10);
    rnd2_z!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, 11);
    rnd2_z!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, 12);
    rnd2_z!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, 13);
    rnd2_z!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, 14);
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, v816, v816, 15);

    wa[0] = _mm512_add_epi32(r5_a.w0_16, wa[9]);
    wb[0] = _mm512_add_epi32(r5_b.w0_16, wb[9]);
    rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, wa[0], wb[0], 16);
    wa[1] = r5_a.w1_17;
    wb[1] = r5_b.w1_17;
    rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, wa[1], wb[1], 17);
    wa[2] = _mm512_add_epi32(r5_a.w2_18, sig1!(wa[0]));
    wb[2] = _mm512_add_epi32(r5_b.w2_18, sig1!(wb[0]));
    rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, wa[2], wb[2], 18);
    wa[3] = _mm512_add_epi32(r5_a.w3_19, sig1!(wa[1]));
    wb[3] = _mm512_add_epi32(r5_b.w3_19, sig1!(wb[1]));
    rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, wa[3], wb[3], 19);
    wa[4] = _mm512_add_epi32(_mm512_add_epi32(wa[4], sig0!(wa[5])), sig1!(wa[2]));
    wb[4] = _mm512_add_epi32(_mm512_add_epi32(wb[4], sig0!(wb[5])), sig1!(wb[2]));
    rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, wa[4], wb[4], 20);
    wa[5] = _mm512_add_epi32(_mm512_add_epi32(wa[5], sig0!(wa[6])), sig1!(wa[3]));
    wb[5] = _mm512_add_epi32(_mm512_add_epi32(wb[5], sig0!(wb[6])), sig1!(wb[3]));
    rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, wa[5], wb[5], 21);
    wa[6] = _mm512_add_epi32(_mm512_add_epi32(wa[6], sig0!(wa[7])), _mm512_add_epi32(v816, sig1!(wa[4])));
    wb[6] = _mm512_add_epi32(_mm512_add_epi32(wb[6], sig0!(wb[7])), _mm512_add_epi32(v816, sig1!(wb[4])));
    rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, wa[6], wb[6], 22);
    wa[7] = _mm512_add_epi32(_mm512_add_epi32(wa[7], sig0!(wa[8])), _mm512_add_epi32(wa[0], sig1!(wa[5])));
    wb[7] = _mm512_add_epi32(_mm512_add_epi32(wb[7], sig0!(wb[8])), _mm512_add_epi32(wb[0], sig1!(wb[5])));
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, wa[7], wb[7], 23);
    wa[8] = _mm512_add_epi32(_mm512_add_epi32(wa[8], sig0!(wa[9])), _mm512_add_epi32(wa[1], sig1!(wa[6])));
    wb[8] = _mm512_add_epi32(_mm512_add_epi32(wb[8], sig0!(wb[9])), _mm512_add_epi32(wb[1], sig1!(wb[6])));
    rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, wa[8], wb[8], 24);
    wa[9] = _mm512_add_epi32(_mm512_add_epi32(wa[9], wa[2]), sig1!(wa[7]));
    wb[9] = _mm512_add_epi32(_mm512_add_epi32(wb[9], wb[2]), sig1!(wb[7]));
    rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, wa[9], wb[9], 25);
    wa[10] = _mm512_add_epi32(wa[3], sig1!(wa[8]));
    wb[10] = _mm512_add_epi32(wb[3], sig1!(wb[8]));
    rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, wa[10], wb[10], 26);
    wa[11] = _mm512_add_epi32(wa[4], sig1!(wa[9]));
    wb[11] = _mm512_add_epi32(wb[4], sig1!(wb[9]));
    rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, wa[11], wb[11], 27);
    wa[12] = _mm512_add_epi32(wa[5], sig1!(wa[10]));
    wb[12] = _mm512_add_epi32(wb[5], sig1!(wb[10]));
    rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, wa[12], wb[12], 28);
    wa[13] = _mm512_add_epi32(wa[6], sig1!(wa[11]));
    wb[13] = _mm512_add_epi32(wb[6], sig1!(wb[11]));
    rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, wa[13], wb[13], 29);
    wa[14] = _mm512_add_epi32(_mm512_add_epi32(s0_816, wa[7]), sig1!(wa[12]));
    wb[14] = _mm512_add_epi32(_mm512_add_epi32(s0_816, wb[7]), sig1!(wb[12]));
    rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, wa[14], wb[14], 30);
    wa[15] = _mm512_add_epi32(_mm512_add_epi32(v816, sig0!(wa[0])), _mm512_add_epi32(wa[8], sig1!(wa[13])));
    wb[15] = _mm512_add_epi32(_mm512_add_epi32(v816, sig0!(wb[0])), _mm512_add_epi32(wb[8], sig1!(wb[13])));
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, wa[15], wb[15], 31);

    macro_rules! sch_arr {
        ($w:ident, $i0:expr, $i1:expr, $i9:expr, $i14:expr) => {{
            $w[$i0] = _mm512_add_epi32(_mm512_add_epi32($w[$i0], sig0!($w[$i1])), _mm512_add_epi32($w[$i9], sig1!($w[$i14])));
            $w[$i0]
        }};
    }
    macro_rules! blk16_2x {
        ($base:expr) => {
            rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, sch_arr!(wa,0,1,9,14), sch_arr!(wb,0,1,9,14), $base+0);
            rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, sch_arr!(wa,1,2,10,15), sch_arr!(wb,1,2,10,15), $base+1);
            rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, sch_arr!(wa,2,3,11,0), sch_arr!(wb,2,3,11,0), $base+2);
            rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, sch_arr!(wa,3,4,12,1), sch_arr!(wb,3,4,12,1), $base+3);
            rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, sch_arr!(wa,4,5,13,2), sch_arr!(wb,4,5,13,2), $base+4);
            rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, sch_arr!(wa,5,6,14,3), sch_arr!(wb,5,6,14,3), $base+5);
            rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, sch_arr!(wa,6,7,15,4), sch_arr!(wb,6,7,15,4), $base+6);
            rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, sch_arr!(wa,7,8,0,5), sch_arr!(wb,7,8,0,5), $base+7);
            rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, sch_arr!(wa,8,9,1,6), sch_arr!(wb,8,9,1,6), $base+8);
            rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, sch_arr!(wa,9,10,2,7), sch_arr!(wb,9,10,2,7), $base+9);
            rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, sch_arr!(wa,10,11,3,8), sch_arr!(wb,10,11,3,8), $base+10);
            rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, sch_arr!(wa,11,12,4,9), sch_arr!(wb,11,12,4,9), $base+11);
            rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, sch_arr!(wa,12,13,5,10), sch_arr!(wb,12,13,5,10), $base+12);
            rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, sch_arr!(wa,13,14,6,11), sch_arr!(wb,13,14,6,11), $base+13);
            rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, sch_arr!(wa,14,15,7,12), sch_arr!(wb,14,15,7,12), $base+14);
            rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, sch_arr!(wa,15,0,8,13), sch_arr!(wb,15,0,8,13), $base+15);
        };
    }
    blk16_2x!(32);
    blk16_2x!(48);
    let _ = (ea, fa, ga, ha, eb, fb, gb, hb);

    let i0 = _mm512_set1_epi32(init[0] as i32);
    let i1 = _mm512_set1_epi32(init[1] as i32);
    let i2 = _mm512_set1_epi32(init[2] as i32);
    let i3 = _mm512_set1_epi32(init[3] as i32);
    (
        [_mm512_add_epi32(aa, i0), _mm512_add_epi32(ba, i1), _mm512_add_epi32(ca, i2), _mm512_add_epi32(da, i3)],
        [_mm512_add_epi32(ab, i0), _mm512_add_epi32(bb, i1), _mm512_add_epi32(cb, i2), _mm512_add_epi32(db, i3)],
    )
}

/// Per-lane 16-way AVX-512 `F` (independent midstate `init_v[0..8]` per lane, folded W[16..31]).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_16way_perlane_avx512(
    init_v: &[__m512i; 8],
    m0: &[__m512i; 4],
    word6: __m512i,
    word7: __m512i,
    inp: &[__m512i; 4],
) -> [__m512i; 4] {
    let mut a = init_v[0]; let mut b = init_v[1]; let mut c = init_v[2]; let mut d = init_v[3];
    let mut e = init_v[4]; let mut f = init_v[5]; let mut g = init_v[6]; let mut h = init_v[7];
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
        ($x:expr) => { _mm512_ternarylogic_epi32(_mm512_ror_epi32($x, 7), _mm512_ror_epi32($x, 18), _mm512_srli_epi32($x, 3), 0x96) };
    }
    macro_rules! sig1 {
        ($x:expr) => { _mm512_ternarylogic_epi32(_mm512_ror_epi32($x, 17), _mm512_ror_epi32($x, 19), _mm512_srli_epi32($x, 10), 0x96) };
    }
    macro_rules! rnd16 {
        ($a:ident,$b:ident,$c:ident,$d:ident,$e:ident,$f:ident,$g:ident,$h:ident,$wi:expr,$ki:expr) => {{
            let wk = _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32));
            let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
            let s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($e, 6), _mm512_ror_epi32($e, 11), _mm512_ror_epi32($e, 25), 0x96);
            let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
            let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
            let s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($a, 2), _mm512_ror_epi32($a, 13), _mm512_ror_epi32($a, 22), 0x96);
            let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
            let a_next = _mm512_add_epi32(pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)), s0);
            $d = e_next;
            $h = a_next;
        }};
    }
    macro_rules! rnd16_z {
        ($a:ident,$b:ident,$c:ident,$d:ident,$e:ident,$f:ident,$g:ident,$h:ident,$ki:expr) => {{
            let wk = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
            let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
            let s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($e, 6), _mm512_ror_epi32($e, 11), _mm512_ror_epi32($e, 25), 0x96);
            let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
            let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
            let s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($a, 2), _mm512_ror_epi32($a, 13), _mm512_ror_epi32($a, 22), 0x96);
            let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
            let a_next = _mm512_add_epi32(pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)), s0);
            $d = e_next;
            $h = a_next;
        }};
    }

    let v816 = _mm512_set1_epi32(816);
    let s1_816 = _mm512_set1_epi32((816u32.rotate_right(17) ^ 816u32.rotate_right(19)) as i32);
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
        ($x0:ident,$x1:ident,$x9:ident,$x14:ident) => {{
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
        _mm512_add_epi32(a, init_v[0]),
        _mm512_add_epi32(b, init_v[1]),
        _mm512_add_epi32(c, init_v[2]),
        _mm512_add_epi32(d, init_v[3]),
    ]
}

/// Per-lane 16-way AVX-512 `H` (independent midstate `init_v[0..8]` and `m0_v[0..4]` per lane).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_h_16way_perlane_avx512(
    init_v: &[__m512i; 8],
    m0_v: &[__m512i; 4],
    height: u32,
    tree_idx: __m512i,
    left: &[__m512i; 4],
    right: &[__m512i; 4],
) -> [__m512i; 4] {
    let h_lo = _mm512_set1_epi32((height >> 16) as i32);
    let h_hi = _mm512_set1_epi32((height << 16) as i32);
    let w = [
        m0_v[0],
        m0_v[1],
        m0_v[2],
        _mm512_or_si512(m0_v[3], h_lo),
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
    let mut st = *init_v;
    sha256_16way_full_avx512(&mut st, &w);
    [st[0], st[1], st[2], st[3]]
}

/// Per-lane R0..R4 precompute for cross-signature batch WOTS+ verification.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn precompute_r5_16way_perlane_avx512(
    init_v: &[__m512i; 8],
    m0: &[__m512i; 4],
    word6: __m512i,
) -> Avx512HoistR5 {
    let mut a = init_v[0]; let mut b = init_v[1]; let mut c = init_v[2]; let mut d = init_v[3];
    let mut e = init_v[4]; let mut f = init_v[5]; let mut g = init_v[6]; let mut h = init_v[7];
    let k_ptr = SHA256_K.as_ptr();

    let w0 = m0[0];
    let w1 = m0[1];
    let w2 = m0[2];
    let w3 = _mm512_or_si512(m0[3], _mm512_srli_epi32(word6, 16));
    let w4 = _mm512_slli_epi32(word6, 16);

    macro_rules! sig0 {
        ($x:expr) => { _mm512_ternarylogic_epi32(_mm512_ror_epi32($x, 7), _mm512_ror_epi32($x, 18), _mm512_srli_epi32($x, 3), 0x96) };
    }
    macro_rules! rnd16 {
        ($a:ident,$b:ident,$c:ident,$d:ident,$e:ident,$f:ident,$g:ident,$h:ident,$wi:expr,$ki:expr) => {{
            let s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($e, 6), _mm512_ror_epi32($e, 11), _mm512_ror_epi32($e, 25), 0x96);
            let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
            let t1 = _mm512_add_epi32(_mm512_add_epi32($h, s1), _mm512_add_epi32(ch, _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32))));
            let s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($a, 2), _mm512_ror_epi32($a, 13), _mm512_ror_epi32($a, 22), 0x96);
            let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
            $d = _mm512_add_epi32($d, t1);
            $h = _mm512_add_epi32(t1, _mm512_add_epi32(s0, maj));
        }};
    }
    rnd16!(a, b, c, d, e, f, g, h, w0, 0);
    rnd16!(h, a, b, c, d, e, f, g, w1, 1);
    rnd16!(g, h, a, b, c, d, e, f, w2, 2);
    rnd16!(f, g, h, a, b, c, d, e, w3, 3);
    rnd16!(e, f, g, h, a, b, c, d, w4, 4);

    let s1_816 = _mm512_set1_epi32((816u32.rotate_right(17) ^ 816u32.rotate_right(19)) as i32);
    Avx512HoistR5 {
        a: d, b: e, c: f, d: g, e: h, f: a, g: b, h: c,
        w0_16: _mm512_add_epi32(w0, sig0!(w1)),
        w1_17: _mm512_add_epi32(_mm512_add_epi32(w1, sig0!(w2)), s1_816),
        w2_18: _mm512_add_epi32(w2, sig0!(w3)),
        w3_19: _mm512_add_epi32(w3, sig0!(w4)),
        w4,
    }
}

/// 2x16 interleaved per-lane AVX-512 `F` from hoisted Round 5 (for prefix-sweep batch verify).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_2x16way_perlane_from_r5(
    init_a: &[__m512i; 4],
    init_b: &[__m512i; 4],
    r5_a: &Avx512HoistR5,
    r5_b: &Avx512HoistR5,
    word7: __m512i,
    inp_a: &[__m512i; 4],
    inp_b: &[__m512i; 4],
) -> ([__m512i; 4], [__m512i; 4]) {
    let mut da = r5_a.a; let mut ea = r5_a.b; let mut fa = r5_a.c; let mut ga = r5_a.d;
    let mut ha = r5_a.e; let mut aa = r5_a.f; let mut ba = r5_a.g; let mut ca = r5_a.h;
    let mut db = r5_b.a; let mut eb = r5_b.b; let mut fb = r5_b.c; let mut gb = r5_b.d;
    let mut hb = r5_b.e; let mut ab = r5_b.f; let mut bb = r5_b.g; let mut cb = r5_b.h;

    let k_ptr = SHA256_K.as_ptr();
    let v816 = _mm512_set1_epi32(816);
    let s0_816 = _mm512_set1_epi32((816u32.rotate_right(7) ^ 816u32.rotate_right(18) ^ (816u32 >> 3)) as i32);
    let w7_hi = _mm512_slli_epi32(word7, 16);
    let pad = _mm512_set1_epi32(0x8000u32 as i32);

    let mut wa = [_mm512_setzero_si512(); 16];
    wa[4] = r5_a.w4;
    wa[5] = _mm512_or_si512(w7_hi, _mm512_srli_epi32(inp_a[0], 16));
    wa[6] = _mm512_or_si512(_mm512_slli_epi32(inp_a[0], 16), _mm512_srli_epi32(inp_a[1], 16));
    wa[7] = _mm512_or_si512(_mm512_slli_epi32(inp_a[1], 16), _mm512_srli_epi32(inp_a[2], 16));
    wa[8] = _mm512_or_si512(_mm512_slli_epi32(inp_a[2], 16), _mm512_srli_epi32(inp_a[3], 16));
    wa[9] = _mm512_or_si512(_mm512_slli_epi32(inp_a[3], 16), pad);

    let mut wb = [_mm512_setzero_si512(); 16];
    wb[4] = r5_b.w4;
    wb[5] = _mm512_or_si512(w7_hi, _mm512_srli_epi32(inp_b[0], 16));
    wb[6] = _mm512_or_si512(_mm512_slli_epi32(inp_b[0], 16), _mm512_srli_epi32(inp_b[1], 16));
    wb[7] = _mm512_or_si512(_mm512_slli_epi32(inp_b[1], 16), _mm512_srli_epi32(inp_b[2], 16));
    wb[8] = _mm512_or_si512(_mm512_slli_epi32(inp_b[2], 16), _mm512_srli_epi32(inp_b[3], 16));
    wb[9] = _mm512_or_si512(_mm512_slli_epi32(inp_b[3], 16), pad);

    macro_rules! sig0 {
        ($x:expr) => { _mm512_ternarylogic_epi32(_mm512_ror_epi32($x, 7), _mm512_ror_epi32($x, 18), _mm512_srli_epi32($x, 3), 0x96) };
    }
    macro_rules! sig1 {
        ($x:expr) => { _mm512_ternarylogic_epi32(_mm512_ror_epi32($x, 17), _mm512_ror_epi32($x, 19), _mm512_srli_epi32($x, 10), 0x96) };
    }
    macro_rules! rnd2 {
        ($aa:ident,$ba:ident,$ca:ident,$da:ident,$ea:ident,$fa:ident,$ga:ident,$ha:ident,
         $ab:ident,$bb:ident,$cb:ident,$db:ident,$eb:ident,$fb:ident,$gb:ident,$hb:ident,
         $wia:expr, $wib:expr, $ki:expr) => {{
            let kv = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
            let s1a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ea, 6), _mm512_ror_epi32($ea, 11), _mm512_ror_epi32($ea, 25), 0x96);
            let s1b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($eb, 6), _mm512_ror_epi32($eb, 11), _mm512_ror_epi32($eb, 25), 0x96);
            let cha = _mm512_ternarylogic_epi32($ea, $fa, $ga, 0xCA);
            let chb = _mm512_ternarylogic_epi32($eb, $fb, $gb, 0xCA);
            let t1a = _mm512_add_epi32(_mm512_add_epi32($ha, s1a), _mm512_add_epi32(cha, _mm512_add_epi32($wia, kv)));
            let t1b = _mm512_add_epi32(_mm512_add_epi32($hb, s1b), _mm512_add_epi32(chb, _mm512_add_epi32($wib, kv)));
            let s0a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($aa, 2), _mm512_ror_epi32($aa, 13), _mm512_ror_epi32($aa, 22), 0x96);
            let s0b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ab, 2), _mm512_ror_epi32($ab, 13), _mm512_ror_epi32($ab, 22), 0x96);
            let maja = _mm512_ternarylogic_epi32($aa, $ba, $ca, 0xE8);
            let majb = _mm512_ternarylogic_epi32($ab, $bb, $cb, 0xE8);
            $da = _mm512_add_epi32($da, t1a);
            $db = _mm512_add_epi32($db, t1b);
            $ha = _mm512_add_epi32(t1a, _mm512_add_epi32(s0a, maja));
            $hb = _mm512_add_epi32(t1b, _mm512_add_epi32(s0b, majb));
        }};
    }
    macro_rules! rnd2_z {
        ($aa:ident,$ba:ident,$ca:ident,$da:ident,$ea:ident,$fa:ident,$ga:ident,$ha:ident,
         $ab:ident,$bb:ident,$cb:ident,$db:ident,$eb:ident,$fb:ident,$gb:ident,$hb:ident,
         $ki:expr) => {{
            let kv = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
            let s1a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ea, 6), _mm512_ror_epi32($ea, 11), _mm512_ror_epi32($ea, 25), 0x96);
            let s1b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($eb, 6), _mm512_ror_epi32($eb, 11), _mm512_ror_epi32($eb, 25), 0x96);
            let cha = _mm512_ternarylogic_epi32($ea, $fa, $ga, 0xCA);
            let chb = _mm512_ternarylogic_epi32($eb, $fb, $gb, 0xCA);
            let t1a = _mm512_add_epi32(_mm512_add_epi32($ha, s1a), _mm512_add_epi32(cha, kv));
            let t1b = _mm512_add_epi32(_mm512_add_epi32($hb, s1b), _mm512_add_epi32(chb, kv));
            let s0a = _mm512_ternarylogic_epi32(_mm512_ror_epi32($aa, 2), _mm512_ror_epi32($aa, 13), _mm512_ror_epi32($aa, 22), 0x96);
            let s0b = _mm512_ternarylogic_epi32(_mm512_ror_epi32($ab, 2), _mm512_ror_epi32($ab, 13), _mm512_ror_epi32($ab, 22), 0x96);
            let maja = _mm512_ternarylogic_epi32($aa, $ba, $ca, 0xE8);
            let majb = _mm512_ternarylogic_epi32($ab, $bb, $cb, 0xE8);
            $da = _mm512_add_epi32($da, t1a);
            $db = _mm512_add_epi32($db, t1b);
            $ha = _mm512_add_epi32(t1a, _mm512_add_epi32(s0a, maja));
            $hb = _mm512_add_epi32(t1b, _mm512_add_epi32(s0b, majb));
        }};
    }

    rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, wa[5], wb[5], 5);
    rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, wa[6], wb[6], 6);
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, wa[7], wb[7], 7);
    rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, wa[8], wb[8], 8);
    rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, wa[9], wb[9], 9);
    rnd2_z!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, 10);
    rnd2_z!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, 11);
    rnd2_z!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, 12);
    rnd2_z!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, 13);
    rnd2_z!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, 14);
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, v816, v816, 15);

    wa[0] = _mm512_add_epi32(r5_a.w0_16, wa[9]);
    wb[0] = _mm512_add_epi32(r5_b.w0_16, wb[9]);
    rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, wa[0], wb[0], 16);
    wa[1] = r5_a.w1_17;
    wb[1] = r5_b.w1_17;
    rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, wa[1], wb[1], 17);
    wa[2] = _mm512_add_epi32(r5_a.w2_18, sig1!(wa[0]));
    wb[2] = _mm512_add_epi32(r5_b.w2_18, sig1!(wb[0]));
    rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, wa[2], wb[2], 18);
    wa[3] = _mm512_add_epi32(r5_a.w3_19, sig1!(wa[1]));
    wb[3] = _mm512_add_epi32(r5_b.w3_19, sig1!(wb[1]));
    rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, wa[3], wb[3], 19);
    wa[4] = _mm512_add_epi32(_mm512_add_epi32(wa[4], sig0!(wa[5])), sig1!(wa[2]));
    wb[4] = _mm512_add_epi32(_mm512_add_epi32(wb[4], sig0!(wb[5])), sig1!(wb[2]));
    rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, wa[4], wb[4], 20);
    wa[5] = _mm512_add_epi32(_mm512_add_epi32(wa[5], sig0!(wa[6])), sig1!(wa[3]));
    wb[5] = _mm512_add_epi32(_mm512_add_epi32(wb[5], sig0!(wb[6])), sig1!(wb[3]));
    rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, wa[5], wb[5], 21);
    wa[6] = _mm512_add_epi32(_mm512_add_epi32(wa[6], sig0!(wa[7])), _mm512_add_epi32(v816, sig1!(wa[4])));
    wb[6] = _mm512_add_epi32(_mm512_add_epi32(wb[6], sig0!(wb[7])), _mm512_add_epi32(v816, sig1!(wb[4])));
    rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, wa[6], wb[6], 22);
    wa[7] = _mm512_add_epi32(_mm512_add_epi32(wa[7], sig0!(wa[8])), _mm512_add_epi32(wa[0], sig1!(wa[5])));
    wb[7] = _mm512_add_epi32(_mm512_add_epi32(wb[7], sig0!(wb[8])), _mm512_add_epi32(wb[0], sig1!(wb[5])));
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, wa[7], wb[7], 23);
    wa[8] = _mm512_add_epi32(_mm512_add_epi32(wa[8], sig0!(wa[9])), _mm512_add_epi32(wa[1], sig1!(wa[6])));
    wb[8] = _mm512_add_epi32(_mm512_add_epi32(wb[8], sig0!(wb[9])), _mm512_add_epi32(wb[1], sig1!(wb[6])));
    rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, wa[8], wb[8], 24);
    wa[9] = _mm512_add_epi32(_mm512_add_epi32(wa[9], wa[2]), sig1!(wa[7]));
    wb[9] = _mm512_add_epi32(_mm512_add_epi32(wb[9], wb[2]), sig1!(wb[7]));
    rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, wa[9], wb[9], 25);
    wa[10] = _mm512_add_epi32(wa[3], sig1!(wa[8]));
    wb[10] = _mm512_add_epi32(wb[3], sig1!(wb[8]));
    rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, wa[10], wb[10], 26);
    wa[11] = _mm512_add_epi32(wa[4], sig1!(wa[9]));
    wb[11] = _mm512_add_epi32(wb[4], sig1!(wb[9]));
    rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, wa[11], wb[11], 27);
    wa[12] = _mm512_add_epi32(wa[5], sig1!(wa[10]));
    wb[12] = _mm512_add_epi32(wb[5], sig1!(wb[10]));
    rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, wa[12], wb[12], 28);
    wa[13] = _mm512_add_epi32(wa[6], sig1!(wa[11]));
    wb[13] = _mm512_add_epi32(wb[6], sig1!(wb[11]));
    rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, wa[13], wb[13], 29);
    wa[14] = _mm512_add_epi32(_mm512_add_epi32(s0_816, wa[7]), sig1!(wa[12]));
    wb[14] = _mm512_add_epi32(_mm512_add_epi32(s0_816, wb[7]), sig1!(wb[12]));
    rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, wa[14], wb[14], 30);
    wa[15] = _mm512_add_epi32(_mm512_add_epi32(v816, sig0!(wa[0])), _mm512_add_epi32(wa[8], sig1!(wa[13])));
    wb[15] = _mm512_add_epi32(_mm512_add_epi32(v816, sig0!(wb[0])), _mm512_add_epi32(wb[8], sig1!(wb[13])));
    rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, wa[15], wb[15], 31);

    macro_rules! sch_arr {
        ($w:ident, $i0:expr, $i1:expr, $i9:expr, $i14:expr) => {{
            $w[$i0] = _mm512_add_epi32(_mm512_add_epi32($w[$i0], sig0!($w[$i1])), _mm512_add_epi32($w[$i9], sig1!($w[$i14])));
            $w[$i0]
        }};
    }
    macro_rules! blk16_2x {
        ($base:expr) => {
            rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, sch_arr!(wa,0,1,9,14), sch_arr!(wb,0,1,9,14), $base+0);
            rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, sch_arr!(wa,1,2,10,15), sch_arr!(wb,1,2,10,15), $base+1);
            rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, sch_arr!(wa,2,3,11,0), sch_arr!(wb,2,3,11,0), $base+2);
            rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, sch_arr!(wa,3,4,12,1), sch_arr!(wb,3,4,12,1), $base+3);
            rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, sch_arr!(wa,4,5,13,2), sch_arr!(wb,4,5,13,2), $base+4);
            rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, sch_arr!(wa,5,6,14,3), sch_arr!(wb,5,6,14,3), $base+5);
            rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, sch_arr!(wa,6,7,15,4), sch_arr!(wb,6,7,15,4), $base+6);
            rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, sch_arr!(wa,7,8,0,5), sch_arr!(wb,7,8,0,5), $base+7);
            rnd2!(aa,ba,ca,da,ea,fa,ga,ha, ab,bb,cb,db,eb,fb,gb,hb, sch_arr!(wa,8,9,1,6), sch_arr!(wb,8,9,1,6), $base+8);
            rnd2!(ha,aa,ba,ca,da,ea,fa,ga, hb,ab,bb,cb,db,eb,fb,gb, sch_arr!(wa,9,10,2,7), sch_arr!(wb,9,10,2,7), $base+9);
            rnd2!(ga,ha,aa,ba,ca,da,ea,fa, gb,hb,ab,bb,cb,db,eb,fb, sch_arr!(wa,10,11,3,8), sch_arr!(wb,10,11,3,8), $base+10);
            rnd2!(fa,ga,ha,aa,ba,ca,da,ea, fb,gb,hb,ab,bb,cb,db,eb, sch_arr!(wa,11,12,4,9), sch_arr!(wb,11,12,4,9), $base+11);
            rnd2!(ea,fa,ga,ha,aa,ba,ca,da, eb,fb,gb,hb,ab,bb,cb,db, sch_arr!(wa,12,13,5,10), sch_arr!(wb,12,13,5,10), $base+12);
            rnd2!(da,ea,fa,ga,ha,aa,ba,ca, db,eb,fb,gb,hb,ab,bb,cb, sch_arr!(wa,13,14,6,11), sch_arr!(wb,13,14,6,11), $base+13);
            rnd2!(ca,da,ea,fa,ga,ha,aa,ba, cb,db,eb,fb,gb,hb,ab,bb, sch_arr!(wa,14,15,7,12), sch_arr!(wb,14,15,7,12), $base+14);
            rnd2!(ba,ca,da,ea,fa,ga,ha,aa, bb,cb,db,eb,fb,gb,hb,ab, sch_arr!(wa,15,0,8,13), sch_arr!(wb,15,0,8,13), $base+15);
        };
    }
    blk16_2x!(32);
    blk16_2x!(48);
    let _ = (ea, fa, ga, ha, eb, fb, gb, hb);

    (
        [_mm512_add_epi32(aa, init_a[0]), _mm512_add_epi32(ba, init_a[1]), _mm512_add_epi32(ca, init_a[2]), _mm512_add_epi32(da, init_a[3])],
        [_mm512_add_epi32(ab, init_b[0]), _mm512_add_epi32(bb, init_b[1]), _mm512_add_epi32(cb, init_b[2]), _mm512_add_epi32(db, init_b[3])],
    )
}

/// Single-stream per-lane AVX-512 `F` from hoisted Round 5.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_f_16way_perlane_from_r5(
    init_abcd: &[__m512i; 4],
    r5: &Avx512HoistR5,
    word7: __m512i,
    inp: &[__m512i; 4],
) -> [__m512i; 4] {
    let mut d = r5.a; let mut e = r5.b; let mut f = r5.c; let mut g = r5.d;
    let mut h = r5.e; let mut a = r5.f; let mut b = r5.g; let mut c = r5.h;
    let k_ptr = SHA256_K.as_ptr();

    let mut w4 = r5.w4;
    let mut w5 = _mm512_or_si512(_mm512_slli_epi32(word7, 16), _mm512_srli_epi32(inp[0], 16));
    let mut w6 = _mm512_or_si512(_mm512_slli_epi32(inp[0], 16), _mm512_srli_epi32(inp[1], 16));
    let mut w7 = _mm512_or_si512(_mm512_slli_epi32(inp[1], 16), _mm512_srli_epi32(inp[2], 16));
    let mut w8 = _mm512_or_si512(_mm512_slli_epi32(inp[2], 16), _mm512_srli_epi32(inp[3], 16));
    let mut w9 = _mm512_or_si512(_mm512_slli_epi32(inp[3], 16), _mm512_set1_epi32(0x8000u32 as i32));

    macro_rules! sig0 { ($x:expr) => { _mm512_ternarylogic_epi32(_mm512_ror_epi32($x, 7), _mm512_ror_epi32($x, 18), _mm512_srli_epi32($x, 3), 0x96) }; }
    macro_rules! sig1 { ($x:expr) => { _mm512_ternarylogic_epi32(_mm512_ror_epi32($x, 17), _mm512_ror_epi32($x, 19), _mm512_srli_epi32($x, 10), 0x96) }; }
    macro_rules! rnd16 {
        ($a:ident,$b:ident,$c:ident,$d:ident,$e:ident,$f:ident,$g:ident,$h:ident,$wi:expr,$ki:expr) => {{
            let wk = _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32));
            let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
            let s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($e, 6), _mm512_ror_epi32($e, 11), _mm512_ror_epi32($e, 25), 0x96);
            let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
            let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
            let s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($a, 2), _mm512_ror_epi32($a, 13), _mm512_ror_epi32($a, 22), 0x96);
            let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
            let a_next = _mm512_add_epi32(pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)), s0);
            $d = e_next;
            $h = a_next;
        }};
    }
    macro_rules! rnd16_z {
        ($a:ident,$b:ident,$c:ident,$d:ident,$e:ident,$f:ident,$g:ident,$h:ident,$ki:expr) => {{
            let wk = _mm512_set1_epi32(*k_ptr.add($ki) as i32);
            let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
            let s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($e, 6), _mm512_ror_epi32($e, 11), _mm512_ror_epi32($e, 25), 0x96);
            let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
            let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
            let s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32($a, 2), _mm512_ror_epi32($a, 13), _mm512_ror_epi32($a, 22), 0x96);
            let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
            let a_next = _mm512_add_epi32(pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)), s0);
            $d = e_next;
            $h = a_next;
        }};
    }
    let v816 = _mm512_set1_epi32(816);
    let s0_816 = _mm512_set1_epi32((816u32.rotate_right(7) ^ 816u32.rotate_right(18) ^ (816u32 >> 3)) as i32);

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

    let mut w0 = _mm512_add_epi32(r5.w0_16, w9);
    rnd16!(a, b, c, d, e, f, g, h, w0, 16);
    let mut w1 = r5.w1_17;
    rnd16!(h, a, b, c, d, e, f, g, w1, 17);
    let mut w2 = _mm512_add_epi32(r5.w2_18, sig1!(w0));
    rnd16!(g, h, a, b, c, d, e, f, w2, 18);
    let mut w3 = _mm512_add_epi32(r5.w3_19, sig1!(w1));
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

    macro_rules! sch_v { ($x0:ident,$x1:ident,$x9:ident,$x14:ident) => {{ $x0 = _mm512_add_epi32(_mm512_add_epi32($x0, sig0!($x1)), _mm512_add_epi32($x9, sig1!($x14))); $x0 }}; }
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
        _mm512_add_epi32(a, init_abcd[0]),
        _mm512_add_epi32(b, init_abcd[1]),
        _mm512_add_epi32(c, init_abcd[2]),
        _mm512_add_epi32(d, init_abcd[3]),
    ]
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
        #[inline(always)]
        fn sig0_u32(x: u32) -> u32 {
            x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
        }
        // RoundsPrefix: compute Rounds 0..4 ONCE in scalar over uniform (m0[0..3], m0[3]|(height>>16))
        // and fold scalar w0_16, w1_17 (with sig1(944)), w2_18 before broadcasting into AVX-512!
        let w0_s = m0[0];
        let w1_s = m0[1];
        let w2_s = m0[2];
        let w3_s = m0[3] | (height >> 16);
        let r4 = sha256_rounds_prefix_r4(init, w0_s, w1_s, w2_s, w3_s);

        let mut e = _mm512_set1_epi32(r4[0] as i32);
        let mut f = _mm512_set1_epi32(r4[1] as i32);
        let mut g = _mm512_set1_epi32(r4[2] as i32);
        let mut h = _mm512_set1_epi32(r4[3] as i32);
        let mut a = _mm512_set1_epi32(r4[4] as i32);
        let mut b = _mm512_set1_epi32(r4[5] as i32);
        let mut c = _mm512_set1_epi32(r4[6] as i32);
        let mut d = _mm512_set1_epi32(r4[7] as i32);

        let h_hi = _mm512_set1_epi32((height << 16) as i32);
        let mut w = [
            _mm512_set1_epi32(w0_s.wrapping_add(sig0_u32(w1_s)) as i32),
            _mm512_set1_epi32(
                w1_s.wrapping_add(sig0_u32(w2_s))
                    .wrapping_add(944u32.rotate_right(17) ^ 944u32.rotate_right(19)) as i32,
            ),
            _mm512_set1_epi32(w2_s.wrapping_add(sig0_u32(w3_s)) as i32),
            _mm512_set1_epi32(w3_s as i32),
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
        let k_ptr = SHA256_K.as_ptr();

        macro_rules! rnd16 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wi:expr, $ki:expr) => {{
                let wk = _mm512_add_epi32($wi, _mm512_set1_epi32(*k_ptr.add($ki) as i32));
                let early = pin_zmm!(_mm512_add_epi32(_mm512_add_epi32(wk, $h), $d));
                let s1 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($e, 6),
                    _mm512_ror_epi32($e, 11),
                    _mm512_ror_epi32($e, 25),
                    0x96,
                );
                let ch = _mm512_ternarylogic_epi32($e, $f, $g, 0xCA);
                let e_next = pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_add_epi32(early, ch)), s1));
                let s0 = _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($a, 2),
                    _mm512_ror_epi32($a, 13),
                    _mm512_ror_epi32($a, 22),
                    0x96,
                );
                let maj = _mm512_ternarylogic_epi32($a, $b, $c, 0xE8);
                let a_next = _mm512_add_epi32(
                    pin_zmm!(_mm512_add_epi32(pin_zmm!(_mm512_sub_epi32(e_next, $d)), maj)),
                    s0,
                );
                $d = e_next;
                $h = a_next;
            }};
        }
        macro_rules! sig0_v {
            ($x:expr) => {
                _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($x, 7),
                    _mm512_ror_epi32($x, 18),
                    _mm512_srli_epi32($x, 3),
                    0x96,
                )
            };
        }
        macro_rules! sig1_v {
            ($x:expr) => {
                _mm512_ternarylogic_epi32(
                    _mm512_ror_epi32($x, 17),
                    _mm512_ror_epi32($x, 19),
                    _mm512_srli_epi32($x, 10),
                    0x96,
                )
            };
        }
        macro_rules! sch16 {
            ($i0:expr, $i1:expr, $i9:expr, $i14:expr) => {{
                w[$i0] = _mm512_add_epi32(
                    _mm512_add_epi32(w[$i0], sig0_v!(w[$i1])),
                    _mm512_add_epi32(w[$i9], sig1_v!(w[$i14])),
                );
                w[$i0]
            }};
        }

        // Rounds 4..16 (w14 = 0, w15 = 944 folded into K)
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
        // Round 14 (w[14] == 0)
        {
            let s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(g, 6), _mm512_ror_epi32(g, 11), _mm512_ror_epi32(g, 25), 0x96);
            let ch = _mm512_ternarylogic_epi32(g, h, a, 0xCA);
            let t1 = _mm512_add_epi32(_mm512_add_epi32(b, s1), _mm512_add_epi32(ch, _mm512_set1_epi32(*k_ptr.add(14) as i32)));
            let s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(c, 2), _mm512_ror_epi32(c, 13), _mm512_ror_epi32(c, 22), 0x96);
            let maj = _mm512_ternarylogic_epi32(c, d, e, 0xE8);
            f = _mm512_add_epi32(f, t1);
            b = _mm512_add_epi32(t1, _mm512_add_epi32(s0, maj));
        }
        // Round 15 (w[15] == 944)
        {
            let s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(f, 6), _mm512_ror_epi32(f, 11), _mm512_ror_epi32(f, 25), 0x96);
            let ch = _mm512_ternarylogic_epi32(f, g, h, 0xCA);
            let t1 = _mm512_add_epi32(_mm512_add_epi32(a, s1), _mm512_add_epi32(ch, _mm512_set1_epi32((*k_ptr.add(15)).wrapping_add(944) as i32)));
            let s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(b, 2), _mm512_ror_epi32(b, 13), _mm512_ror_epi32(b, 22), 0x96);
            let maj = _mm512_ternarylogic_epi32(b, c, d, 0xE8);
            e = _mm512_add_epi32(e, t1);
            a = _mm512_add_epi32(t1, _mm512_add_epi32(s0, maj));
        }

        // Rounds 16..19 exploit pre-folded w[0..3] and w[14] == 0:
        w[0] = _mm512_add_epi32(w[0], w[9]); // w0 + sig0(w1) + w9 + sig1(0)
        rnd16!(a, b, c, d, e, f, g, h, w[0], 16);
        w[1] = _mm512_add_epi32(w[1], w[10]); // w1 + sig0(w2) + w10 + sig1(944)
        rnd16!(h, a, b, c, d, e, f, g, w[1], 17);
        w[2] = _mm512_add_epi32(w[2], _mm512_add_epi32(w[11], sig1_v!(w[0])));
        rnd16!(g, h, a, b, c, d, e, f, w[2], 18);
        rnd16!(f, g, h, a, b, c, d, e, sch16!(3, 4, 12, 1), 19);
        rnd16!(e, f, g, h, a, b, c, d, sch16!(4, 5, 13, 2), 20);
        // w[14] == 0 at round 21:
        w[5] = _mm512_add_epi32(_mm512_add_epi32(w[5], sig0_v!(w[6])), sig1_v!(w[3]));
        rnd16!(d, e, f, g, h, a, b, c, w[5], 21);
        rnd16!(c, d, e, f, g, h, a, b, sch16!(6, 7, 15, 4), 22);
        rnd16!(b, c, d, e, f, g, h, a, sch16!(7, 8, 0, 5), 23);
        rnd16!(a, b, c, d, e, f, g, h, sch16!(8, 9, 1, 6), 24);
        rnd16!(h, a, b, c, d, e, f, g, sch16!(9, 10, 2, 7), 25);
        rnd16!(g, h, a, b, c, d, e, f, sch16!(10, 11, 3, 8), 26);
        rnd16!(f, g, h, a, b, c, d, e, sch16!(11, 12, 4, 9), 27);
        rnd16!(e, f, g, h, a, b, c, d, sch16!(12, 13, 5, 10), 28);
        // w[14] == 0 at round 29 (sig0(0) == 0):
        w[13] = _mm512_add_epi32(w[13], _mm512_add_epi32(w[6], sig1_v!(w[11])));
        rnd16!(d, e, f, g, h, a, b, c, w[13], 29);
        // w[14] == 0 at round 30:
        w[14] = _mm512_add_epi32(
            _mm512_set1_epi32(sig0_u32(944) as i32),
            _mm512_add_epi32(w[7], sig1_v!(w[12])),
        );
        rnd16!(c, d, e, f, g, h, a, b, w[14], 30);
        rnd16!(b, c, d, e, f, g, h, a, sch16!(15, 0, 8, 13), 31);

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
    super::portable::compress_block_portable(state, words);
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
        self.hash_h_4way_var(
            m0,
            height,
            [base_idx, base_idx + 1, base_idx + 2, base_idx + 3],
            [pairs[0], pairs[2], pairs[4], pairs[6]],
            [pairs[1], pairs[3], pairs[5], pairs[7]],
        )
    }

    /// Zero-allocation in-place XMSS Merkle reduction (16-way AVX-512 + 4-stream SHA-NI + scalar tail).
    pub fn xmss_merkle_inplace(
        &self,
        m0: [u32; 4],
        hp: usize,
        base_leaf_idx: u32,
        target_local_idx: usize,
        leaves: &mut [Node],
        auth_out: &mut [Node],
    ) -> Node {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                self.xmss_merkle_inplace_avx512(m0, hp, base_leaf_idx, target_local_idx, leaves, auth_out)
            }
        } else {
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
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn xmss_merkle_inplace_avx512(
        &self,
        m0: [u32; 4],
        hp: usize,
        base_leaf_idx: u32,
        target_local_idx: usize,
        leaves: &mut [Node],
        auth_out: &mut [Node],
    ) -> Node {
        unsafe {
            let init = self.state();
            let mut width = leaves.len();
            let mut idx = target_local_idx;
            let mut level_base = base_leaf_idx;
            let mut lefts = [[0u32; 4]; 16];
            let mut rights = [[0u32; 4]; 16];
            let mut idxs = [0u32; 16];
            let mut tmp16 = [[0u32; 4]; 16];
            for (h_idx, slot) in auth_out.iter_mut().enumerate().take(hp) {
                *slot = leaves[idx ^ 1];
                let next_len = width >> 1;
                level_base >>= 1;
                let h = (h_idx + 1) as u32;
                let mut p = 0usize;
                while p + 16 <= next_len {
                    for l in 0..16 {
                        idxs[l] = level_base + (p + l) as u32;
                        lefts[l] = leaves[2 * (p + l)];
                        rights[l] = leaves[2 * (p + l) + 1];
                    }
                    let lv = load_16_nodes(&lefts);
                    let rv = load_16_nodes(&rights);
                    let tv = _mm512_loadu_si512(idxs.as_ptr() as *const __m512i);
                    let out = hash_h_16way_avx512(&init, m0, h, tv, &lv, &rv);
                    store_16_nodes(&out, &mut tmp16);
                    leaves[p..p + 16].copy_from_slice(&tmp16);
                    p += 16;
                }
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
    }

    pub fn hash_f_4way_var(&self, m0: [u32; 4], word6: [u32; 4], word7: [u32; 4], inputs: [Node; 4]) -> [Node; 4] {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            let init = self.state();
            let mut w = [[0u32; 16]; 4];
            for i in 0..4 {
                let inp = inputs[i];
                w[i] = [
                    m0[0], m0[1], m0[2], m0[3] | (word6[i] >> 16),
                    (word6[i] << 16) | (word7[i] >> 16),
                    (word7[i] << 16) | (inp[0] >> 16),
                    (inp[0] << 16) | (inp[1] >> 16),
                    (inp[1] << 16) | (inp[2] >> 16),
                    (inp[2] << 16) | (inp[3] >> 16),
                    (inp[3] << 16) | 0x8000,
                    0, 0, 0, 0, 0, 816,
                ];
            }
            return unsafe { sha256_compress_4way_shani(&init, &w) };
        }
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
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            let init = self.state();
            let mut w = [[0u32; 16]; 4];
            for i in 0..4 {
                let l = lefts[i];
                let r = rights[i];
                w[i] = [
                    m0[0], m0[1], m0[2], m0[3] | (height >> 16),
                    (height << 16) | (tree_idx[i] >> 16),
                    (tree_idx[i] << 16) | (l[0] >> 16),
                    (l[0] << 16) | (l[1] >> 16),
                    (l[1] << 16) | (l[2] >> 16),
                    (l[2] << 16) | (l[3] >> 16),
                    (l[3] << 16) | (r[0] >> 16),
                    (r[0] << 16) | (r[1] >> 16),
                    (r[1] << 16) | (r[2] >> 16),
                    (r[2] << 16) | (r[3] >> 16),
                    (r[3] << 16) | 0x8000,
                    0, 944,
                ];
            }
            return unsafe { sha256_compress_4way_shani(&init, &w) };
        }
        [
            self.hash_h(m0, height, tree_idx[0], lefts[0], rights[0]),
            self.hash_h(m0, height, tree_idx[1], lefts[1], rights[1]),
            self.hash_h(m0, height, tree_idx[2], lefts[2], rights[2]),
            self.hash_h(m0, height, tree_idx[3], lefts[3], rights[3]),
        ]
    }

    /// Hardware SHA-NI (with portable fallback) multi-slice SHA-256 for `H_msg` and `PRF_msg`.
    pub fn sha256_slices_hw(slices: &[&[u8]]) -> [u8; 32] {
        let mut st = SHA256_IV;
        let mut block = [0u8; 64];
        let mut blen = 0usize;
        let mut total_len: u64 = 0;

        for &s in slices {
            total_len += s.len() as u64;
            let mut off = 0usize;
            if blen > 0 {
                let take = (64 - blen).min(s.len());
                block[blen..blen + take].copy_from_slice(&s[..take]);
                blen += take;
                off += take;
                if blen == 64 {
                    let mut w = [0u32; 16];
                    for i in 0..16 {
                        w[i] = u32::from_be_bytes([
                            block[i * 4],
                            block[i * 4 + 1],
                            block[i * 4 + 2],
                            block[i * 4 + 3],
                        ]);
                    }
                    compress_block_scalar(&mut st, &w);
                    blen = 0;
                }
            }
            while off + 64 <= s.len() {
                let mut w = [0u32; 16];
                for (i, slot) in w.iter_mut().enumerate() {
                    let p = off + i * 4;
                    *slot = u32::from_be_bytes([s[p], s[p + 1], s[p + 2], s[p + 3]]);
                }
                compress_block_scalar(&mut st, &w);
                off += 64;
            }
            if off < s.len() {
                let rem = s.len() - off;
                block[..rem].copy_from_slice(&s[off..]);
                blen = rem;
            }
        }

        block[blen] = 0x80;
        blen += 1;
        if blen > 56 {
            for b in &mut block[blen..64] {
                *b = 0;
            }
            let mut w = [0u32; 16];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    block[i * 4],
                    block[i * 4 + 1],
                    block[i * 4 + 2],
                    block[i * 4 + 3],
                ]);
            }
            compress_block_scalar(&mut st, &w);
            blen = 0;
        }
        for b in &mut block[blen..56] {
            *b = 0;
        }
        block[56..64].copy_from_slice(&(total_len * 8).to_be_bytes());
        let mut w = [0u32; 16];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        compress_block_scalar(&mut st, &w);

        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&st[i].to_be_bytes());
        }
        out
    }

    /// Word-streaming SHA-NI `T_l` directly over `[u32; 4]` nodes (zero byte-swapping or 640 B stack zeroing).
    pub fn hash_tl_nodes(&self, adrs_c: [u8; 22], nodes: &[Node]) -> Node {
        let mut st = self.state();
        let mut w = [0u32; 16];
        w[0] = u32::from_be_bytes([adrs_c[0], adrs_c[1], adrs_c[2], adrs_c[3]]);
        w[1] = u32::from_be_bytes([adrs_c[4], adrs_c[5], adrs_c[6], adrs_c[7]]);
        w[2] = u32::from_be_bytes([adrs_c[8], adrs_c[9], adrs_c[10], adrs_c[11]]);
        w[3] = u32::from_be_bytes([adrs_c[12], adrs_c[13], adrs_c[14], adrs_c[15]]);
        w[4] = u32::from_be_bytes([adrs_c[16], adrs_c[17], adrs_c[18], adrs_c[19]]);
        let mut carry = ((adrs_c[20] as u32) << 24) | ((adrs_c[21] as u32) << 16);
        let mut wi = 5usize;

        for node in nodes {
            for &word in node {
                w[wi] = carry | (word >> 16);
                carry = word << 16;
                wi += 1;
                if wi == 16 {
                    compress_block_scalar(&mut st, &w);
                    wi = 0;
                }
            }
        }
        w[wi] = carry | 0x8000;
        wi += 1;
        if wi > 14 {
            while wi < 16 {
                w[wi] = 0;
                wi += 1;
            }
            compress_block_scalar(&mut st, &w);
            wi = 0;
        }
        while wi < 14 {
            w[wi] = 0;
            wi += 1;
        }
        let total_bits = ((64 + 22 + nodes.len() * 16) as u64) * 8;
        w[14] = (total_bits >> 32) as u32;
        w[15] = total_bits as u32;
        compress_block_scalar(&mut st, &w);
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
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = self.wots_pkgen(sk_seed, layer, tree, base_leaf + i as u32);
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

            // Pair chains (2*p, 2*p+1) via 2x16 interleaved SHA-256 to saturate Zen 5's 4-wide VALU pipes!
            for p in 0..17usize {
                let c0 = 2 * p;
                let c1 = c0 + 1;
                let w6_0 = _mm512_set1_epi32(c0 as i32);
                let w6_1 = _mm512_set1_epi32(c1 as i32);
                let mut st0 = hash_f_16way_avx512(&init, &m0_p, w6_0, zero, &sk_v);
                let mut st1 = hash_f_16way_avx512(&init, &m0_p, w6_1, zero, &sk_v);
                if let Some((cap_lf, ref mut tbl)) = capture {
                    store_16_nodes(&st0, &mut tmp16);
                    tbl[c0][0] = tmp16[cap_lf];
                    store_16_nodes(&st1, &mut tmp16);
                    tbl[c1][0] = tmp16[cap_lf];
                }
                let r5_0 = precompute_r5_16way_avx512(&init, &m0_h, w6_0);
                let r5_1 = precompute_r5_16way_avx512(&init, &m0_h, w6_1);
                for step in 0..15usize {
                    let w7 = _mm512_set1_epi32(step as i32);
                    (st0, st1) = hash_f_2x16way_avx512_from_r5(&init, &r5_0, &r5_1, w7, &st0, &st1);
                    if let Some((cap_lf, ref mut tbl)) = capture {
                        store_16_nodes(&st0, &mut tmp16);
                        tbl[c0][step + 1] = tmp16[cap_lf];
                        store_16_nodes(&st1, &mut tmp16);
                        tbl[c1][step + 1] = tmp16[cap_lf];
                    }
                }
                ends[c0] = st0;
                ends[c1] = st1;
            }
            // Final chain c = 34
            {
                let c = 34usize;
                let w6 = _mm512_set1_epi32(c as i32);
                let mut st = hash_f_16way_avx512(&init, &m0_p, w6, zero, &sk_v);
                if let Some((cap_lf, ref mut tbl)) = capture {
                    store_16_nodes(&st, &mut tmp16);
                    tbl[c][0] = tmp16[cap_lf];
                }
                let r5 = precompute_r5_16way_avx512(&init, &m0_h, w6);
                for step in 0..15usize {
                    let w7 = _mm512_set1_epi32(step as i32);
                    st = hash_f_16way_avx512_from_r5(&init, &r5, w7, &st);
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

            // 140 chains = 4 leaves * 35 chains = 9 batches of 16 (4 interleaved 2x16 pairs + 1 tail)
            let cap_target = capture.as_ref().map(|c| c.0);
            let build_batch = |batch: usize| -> ([__m512i; 4], [__m512i; 4], __m512i, [usize; 16], [usize; 16], bool) {
                let mut pm = [[0u32; 16]; 4];
                let mut hm = [[0u32; 16]; 4];
                let mut chains = [0u32; 16];
                let mut lane_leaf = [0usize; 16];
                let mut lane_chain = [0usize; 16];
                let mut has_cap = false;
                for lane in 0..16usize {
                    let gid = (batch * 16 + lane).min(139);
                    let lf = gid / 35;
                    let ch = gid % 35;
                    lane_leaf[lane] = lf;
                    lane_chain[lane] = ch;
                    chains[lane] = ch as u32;
                    if cap_target == Some(lf) && batch * 16 + lane < 140 {
                        has_cap = true;
                    }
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
                (m0_p, m0_h, w6, lane_leaf, lane_chain, has_cap)
            };

            let mut tmp = [[0u32; 4]; 16];
            for pair in 0..4usize {
                let b0 = pair * 2;
                let b1 = b0 + 1;
                let (m0_p0, m0_h0, w6_0, ll0, lc0, hc0) = build_batch(b0);
                let (m0_p1, m0_h1, w6_1, ll1, lc1, hc1) = build_batch(b1);

                let mut st0 = hash_f_16way_avx512(&init, &m0_p0, w6_0, zero, &sk_v);
                let mut st1 = hash_f_16way_avx512(&init, &m0_p1, w6_1, zero, &sk_v);
                if let Some((cap_lf, ref mut tbl)) = capture {
                    if hc0 {
                        store_16_nodes(&st0, &mut tmp);
                        for lane in 0..16usize {
                            if b0 * 16 + lane < 140 && ll0[lane] == cap_lf {
                                tbl[lc0[lane]][0] = tmp[lane];
                            }
                        }
                    }
                    if hc1 {
                        store_16_nodes(&st1, &mut tmp);
                        for lane in 0..16usize {
                            if b1 * 16 + lane < 140 && ll1[lane] == cap_lf {
                                tbl[lc1[lane]][0] = tmp[lane];
                            }
                        }
                    }
                }

                let r5_0 = precompute_r5_16way_avx512(&init, &m0_h0, w6_0);
                let r5_1 = precompute_r5_16way_avx512(&init, &m0_h1, w6_1);
                for step in 0..15u32 {
                    let w7 = _mm512_set1_epi32(step as i32);
                    (st0, st1) = hash_f_2x16way_avx512_from_r5(&init, &r5_0, &r5_1, w7, &st0, &st1);
                    if let Some((cap_lf, ref mut tbl)) = capture {
                        if hc0 {
                            store_16_nodes(&st0, &mut tmp);
                            for lane in 0..16usize {
                                if b0 * 16 + lane < 140 && ll0[lane] == cap_lf {
                                    tbl[lc0[lane]][step as usize + 1] = tmp[lane];
                                }
                            }
                        }
                        if hc1 {
                            store_16_nodes(&st1, &mut tmp);
                            for lane in 0..16usize {
                                if b1 * 16 + lane < 140 && ll1[lane] == cap_lf {
                                    tbl[lc1[lane]][step as usize + 1] = tmp[lane];
                                }
                            }
                        }
                    }
                }

                store_16_nodes(&st0, &mut tmp);
                for lane in 0..16usize {
                    if b0 * 16 + lane < 140 {
                        ends[ll0[lane]][lc0[lane]] = tmp[lane];
                    }
                }
                store_16_nodes(&st1, &mut tmp);
                for lane in 0..16usize {
                    if b1 * 16 + lane < 140 {
                        ends[ll1[lane]][lc1[lane]] = tmp[lane];
                    }
                }
            }
            // Final tail batch 8 (12 chains: 128..140)
            {
                let batch = 8usize;
                let (m0_p, m0_h, w6, lane_leaf, lane_chain, has_cap) = build_batch(batch);
                let mut st = hash_f_16way_avx512(&init, &m0_p, w6, zero, &sk_v);
                if has_cap
                    && let Some((cap_lf, ref mut tbl)) = capture
                {
                    store_16_nodes(&st, &mut tmp);
                    for lane in 0..16usize {
                        if batch * 16 + lane < 140 && lane_leaf[lane] == cap_lf {
                            tbl[lane_chain[lane]][0] = tmp[lane];
                        }
                    }
                }
                let r5 = precompute_r5_16way_avx512(&init, &m0_h, w6);
                for step in 0..15u32 {
                    let w7 = _mm512_set1_epi32(step as i32);
                    st = hash_f_16way_avx512_from_r5(&init, &r5, w7, &st);
                    if has_cap
                        && let Some((cap_lf, ref mut tbl)) = capture
                    {
                        store_16_nodes(&st, &mut tmp);
                        for lane in 0..16usize {
                            if batch * 16 + lane < 140 && lane_leaf[lane] == cap_lf {
                                tbl[lane_chain[lane]][step as usize + 1] = tmp[lane];
                            }
                        }
                    }
                }
                store_16_nodes(&st, &mut tmp);
                for lane in 0..16usize {
                    if batch * 16 + lane < 140 {
                        ends[lane_leaf[lane]][lane_chain[lane]] = tmp[lane];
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
            for (c, row) in tbl.iter_mut().enumerate() {
                let mut v = self.hash_f(m0_prf, c as u32, 0, sk_seed);
                row[0] = v;
                for s in 0..15usize {
                    v = self.hash_f(m0_hash, c as u32, s as u32, v);
                    row[s + 1] = v;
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
                for (l, slot) in cs.iter_mut().enumerate() {
                    *slot = (b * 16 + l).min(34) as u32;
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
                for (c, &len) in lens.iter().enumerate() {
                    if len == target_len {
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
                if active <= 4 {
                    // Use 4-stream interleaved SHA-NI (64 ns vs 105 ns 16-way AVX-512) when <= 4 chains remain!
                    let mut idx_map = [0usize; 4];
                    let mut n_act = 0usize;
                    for (l, &rem) in lane_rem.iter().enumerate() {
                        if rem > 0 {
                            idx_map[n_act] = l;
                            n_act += 1;
                        }
                    }
                    if n_act >= 2
                        && std::is_x86_feature_detected!("sha")
                        && std::is_x86_feature_detected!("avx512vl")
                    {
                        let mut c4 = [0u32; 4];
                        let mut s4 = [0u32; 4];
                        let mut v4 = [[0u32; 4]; 4];
                        let mut rem4 = [0u8; 4];
                        for i in 0..n_act {
                            let l = idx_map[i];
                            c4[i] = lane_c[l];
                            s4[i] = lane_s[l];
                            v4[i] = lane_v[l];
                            rem4[i] = lane_rem[l];
                        }
                        let max_rem = rem4.iter().copied().max().unwrap_or(0);
                        for _ in 0..max_rem {
                            let next_v = self.hash_f_4way_var(m0h, c4, s4, v4);
                            for i in 0..n_act {
                                if rem4[i] > 0 {
                                    v4[i] = next_v[i];
                                    s4[i] += 1;
                                    rem4[i] -= 1;
                                }
                            }
                        }
                        for i in 0..n_act {
                            ends[c4[i] as usize] = v4[i];
                        }
                    } else {
                        for &l in &idx_map[..n_act] {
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
        let idxs = [base_idx, base_idx + 1, base_idx + 2, base_idx + 3];
        let sks = self.hash_f_4way_var(m0_prf, [0; 4], idxs, [sk_seed; 4]);
        for i in 0..4usize {
            if idxs[i] == target_idx {
                *out_sk = Some(sks[i]);
            }
        }
        self.hash_f_4way_var(m0_tree, [0; 4], idxs, sks)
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
            let num_leaves = 1usize << height;
            let use_r5 = base_idx as usize + num_leaves <= 65536;
            let r5_p = precompute_r5_scalar_avx512(&init, m0_prf, 0);
            let r5_t = precompute_r5_scalar_avx512(&init, m0_tree, 0);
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
                    for (l, slot) in idxs.iter_mut().enumerate() {
                        *slot = idx0 + l as u32;
                    }
                    let w7 = _mm512_loadu_si512(idxs.as_ptr() as *const __m512i);
                    let sks = if use_r5 {
                        hash_f_16way_avx512_from_r5(&init, &r5_p, w7, &sk_v)
                    } else {
                        hash_f_16way_avx512(&init, &m0_p, zero, w7, &sk_v)
                    };
                    if target_global >= idx0 && target_global < idx0 + 16 {
                        let mut tmp = [[0u32; 4]; 16];
                        store_16_nodes(&sks, &mut tmp);
                        target_sk = tmp[(target_global - idx0) as usize];
                    }
                    let lv = if use_r5 {
                        hash_f_16way_avx512_from_r5(&init, &r5_t, w7, &sks)
                    } else {
                        hash_f_16way_avx512(&init, &m0_t, zero, w7, &sks)
                    };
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

                // Height 2: 16 -> 8 in ONE AVX-512 H call (105 ns vs 128 ns for 2x 4-stream SHA-NI)!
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
                let l3 = self.hash_h_4way(m0_tree, 3, h3_base, &l2[..8]);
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

    /// 16-way AVX-512 FORS path verifier walking up to 16 independent FORS trees simultaneously.
    #[allow(clippy::too_many_arguments)]
    pub fn fors_verify_16trees_fast(
        &self,
        m0_fors: [u32; 4],
        height: usize,
        idxs: [u32; 16],
        sks: [Node; 16],
        sig: &[u8],
        base_pos: [usize; 16],
        count: usize,
    ) -> [Node; 16] {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                self.fors_verify_16trees_avx512(m0_fors, height, idxs, sks, sig, base_pos)
            }
        } else {
            let mut out = [[0u32; 4]; 16];
            for l in 0..count {
                let mut tree_idx = idxs[l];
                let mut node = self.hash_f(m0_fors, 0, tree_idx, sks[l]);
                for h in 1..=height {
                    let off = base_pos[l] + h * 16;
                    let auth = bytes_to_node(sig[off..off + 16].try_into().unwrap());
                    let is_right = (tree_idx & 1) == 1;
                    tree_idx >>= 1;
                    node = if is_right {
                        self.hash_h(m0_fors, h as u32, tree_idx, auth, node)
                    } else {
                        self.hash_h(m0_fors, h as u32, tree_idx, node, auth)
                    };
                }
                out[l] = node;
            }
            out
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn fors_verify_16trees_avx512(
        &self,
        m0_fors: [u32; 4],
        height: usize,
        mut idxs: [u32; 16],
        sks: [Node; 16],
        sig: &[u8],
        base_pos: [usize; 16],
    ) -> [Node; 16] {
        unsafe {
            let init = self.state();
            let zero = _mm512_setzero_si512();
            let m0_v = [
                _mm512_set1_epi32(m0_fors[0] as i32),
                _mm512_set1_epi32(m0_fors[1] as i32),
                _mm512_set1_epi32(m0_fors[2] as i32),
                _mm512_set1_epi32(m0_fors[3] as i32),
            ];
            let sk_v = load_16_nodes(&sks);
            let w7 = _mm512_loadu_si512(idxs.as_ptr() as *const __m512i);
            let mut node_v = hash_f_16way_avx512(&init, &m0_v, zero, w7, &sk_v);
            let mut auths = [[0u32; 4]; 16];
            for h in 1..=height {
                let mut mask: u16 = 0;
                for l in 0..16usize {
                    let off = base_pos[l] + h * 16;
                    auths[l] = bytes_to_node(sig[off..off + 16].try_into().unwrap());
                    if (idxs[l] & 1) == 1 {
                        mask |= 1u16 << l;
                    }
                    idxs[l] >>= 1;
                }
                let auth_v = load_16_nodes(&auths);
                let left_v = [
                    _mm512_mask_blend_epi32(mask, node_v[0], auth_v[0]),
                    _mm512_mask_blend_epi32(mask, node_v[1], auth_v[1]),
                    _mm512_mask_blend_epi32(mask, node_v[2], auth_v[2]),
                    _mm512_mask_blend_epi32(mask, node_v[3], auth_v[3]),
                ];
                let right_v = [
                    _mm512_mask_blend_epi32(mask, auth_v[0], node_v[0]),
                    _mm512_mask_blend_epi32(mask, auth_v[1], node_v[1]),
                    _mm512_mask_blend_epi32(mask, auth_v[2], node_v[2]),
                    _mm512_mask_blend_epi32(mask, auth_v[3], node_v[3]),
                ];
                let tidx_v = _mm512_loadu_si512(idxs.as_ptr() as *const __m512i);
                node_v = hash_h_16way_avx512(&init, m0_fors, h as u32, tidx_v, &left_v, &right_v);
            }
            let mut out = [[0u32; 4]; 16];
            store_16_nodes(&node_v, &mut out);
            out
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

/// Streaming 16-way AVX-512 `T_l` across 16 signatures directly from ZMM columns (`nodes[0..len]`).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hash_tl_16way_perlane_avx512(
    init_v: &[__m512i; 8],
    m0_v: &[__m512i; 4],
    nodes: &[[__m512i; 4]],
) -> [__m512i; 4] {
    let z = _mm512_setzero_si512();
    let mut st = *init_v;
    let mut w = [z; 16];
    w[0] = m0_v[0];
    w[1] = m0_v[1];
    w[2] = m0_v[2];
    w[3] = m0_v[3];
    w[4] = z;
    let mut carry = z;
    let mut wi = 5usize;

    for node in nodes {
        for &word in node {
            w[wi] = _mm512_or_si512(carry, _mm512_srli_epi32(word, 16));
            carry = _mm512_slli_epi32(word, 16);
            wi += 1;
            if wi == 16 {
                sha256_16way_full_avx512(&mut st, &w);
                wi = 0;
            }
        }
    }
    w[wi] = _mm512_or_si512(carry, _mm512_set1_epi32(0x8000u32 as i32));
    wi += 1;
    if wi > 14 {
        while wi < 16 {
            w[wi] = z;
            wi += 1;
        }
        sha256_16way_full_avx512(&mut st, &w);
        wi = 0;
    }
    while wi < 14 {
        w[wi] = z;
        wi += 1;
    }
    let total_bits = ((64 + 22 + nodes.len() * 16) as u64) * 8;
    w[14] = _mm512_set1_epi32((total_bits >> 32) as i32);
    w[15] = _mm512_set1_epi32(total_bits as i32);
    sha256_16way_full_avx512(&mut st, &w);
    [st[0], st[1], st[2], st[3]]
}

/// Cross-signature 16-way lockstep AVX-512 FIPS 205 `SLH-DSA-SHA2` batch verifier with
/// 15-bucket prefix-sweep 2x16 interleaved WOTS+ compaction and lockstep FORS / T_k / T_35 / XMSS!
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn verify_16sigs_avx512<P: crate::params::Sha2Cat1Params>(
    items: &[crate::params::VerifyItem<'_>; 16],
) -> [bool; 16] {
    use crate::params::{ADRS_FORS_ROOTS, ADRS_FORS_TREE, ADRS_TREE, N};
    use crate::sha2::{h_msg, node_to_bytes};
    use crate::slh::{parse_digest_stack, wots_lengths};

    let mut mids = [[0u32; 8]; 16];
    let mut pk_roots = [[0u8; 16]; 16];
    let mut idx_trees = [0u64; 16];
    let mut idx_leaves = [0u32; 16];
    let mut fors_indices = [[0u32; 33]; 16];
    let mut layers = [[(0u64, 0u32); 22]; 16];

    for l in 0..16usize {
        let (pk, ctx, msg, sig) = items[l];
        let mut pk_seed = [0u8; N];
        pk_seed.copy_from_slice(&pk[..16]);
        pk_roots[l].copy_from_slice(&pk[16..32]);
        let mid = Sha256Midstate::from_pk_seed(&pk_seed);
        mids[l] = mid.state();

        let mut r = [0u8; N];
        r.copy_from_slice(&sig[..16]);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &pk_seed, &pk_roots[l], ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg::<34>(&r, &pk_seed, &pk_roots[l], ctx, msg));
        }
        let (it, il, fi, ly) = parse_digest_stack::<P>(&digest_buf[..P::M]);
        idx_trees[l] = it;
        idx_leaves[l] = il;
        fors_indices[l] = fi;
        layers[l] = ly;
    }

    let z = _mm512_setzero_si512();
    let mut init_v = [z; 8];
    for w in 0..8usize {
        let mut col = [0u32; 16];
        for l in 0..16usize {
            col[l] = mids[l][w];
        }
        init_v[w] = _mm512_loadu_si512(col.as_ptr() as *const __m512i);
    }

    // 1. Lockstep 16-signature FORS walk across K trees
    let mut fm0 = [[0u32; 16]; 4];
    let mut fpk_m0 = [[0u32; 16]; 4];
    for l in 0..16usize {
        let mf = adrs_m0(0, idx_trees[l], ADRS_FORS_TREE, idx_leaves[l]);
        let mfp = adrs_m0(0, idx_trees[l], ADRS_FORS_ROOTS, idx_leaves[l]);
        for w in 0..4usize {
            fm0[w][l] = mf[w];
            fpk_m0[w][l] = mfp[w];
        }
    }
    let v_fm0 = [
        _mm512_loadu_si512(fm0[0].as_ptr() as *const __m512i),
        _mm512_loadu_si512(fm0[1].as_ptr() as *const __m512i),
        _mm512_loadu_si512(fm0[2].as_ptr() as *const __m512i),
        _mm512_loadu_si512(fm0[3].as_ptr() as *const __m512i),
    ];
    let v_fpk_m0 = [
        _mm512_loadu_si512(fpk_m0[0].as_ptr() as *const __m512i),
        _mm512_loadu_si512(fpk_m0[1].as_ptr() as *const __m512i),
        _mm512_loadu_si512(fpk_m0[2].as_ptr() as *const __m512i),
        _mm512_loadu_si512(fpk_m0[3].as_ptr() as *const __m512i),
    ];

    let mut fors_roots = [[z; 4]; 33];
    let tree_stride = (1 + P::A) * N;
    let mut sk_arr = [[0u32; 4]; 16];
    let mut auth_arr = [[0u32; 4]; 16];
    let mut tidx = [0u32; 16];

    for t in 0..P::K {
        let base_off = N + t * tree_stride;
        for l in 0..16usize {
            let sig = items[l].3;
            sk_arr[l] = bytes_to_node(sig[base_off..base_off + N].try_into().unwrap());
            tidx[l] = ((t as u32) << P::A) + fors_indices[l][t];
        }
        let sk_v = load_16_nodes(&sk_arr);
        let tidx_v = _mm512_loadu_si512(tidx.as_ptr() as *const __m512i);
        let mut node_v = hash_f_16way_perlane_avx512(&init_v, &v_fm0, z, tidx_v, &sk_v);
        for h in 1..=P::A {
            let off = base_off + h * N;
            let mut mask: u16 = 0;
            for l in 0..16usize {
                let sig = items[l].3;
                auth_arr[l] = bytes_to_node(sig[off..off + N].try_into().unwrap());
                if (tidx[l] & 1) == 1 {
                    mask |= 1u16 << l;
                }
                tidx[l] >>= 1;
            }
            let auth_v = load_16_nodes(&auth_arr);
            let left_v = [
                _mm512_mask_blend_epi32(mask, node_v[0], auth_v[0]),
                _mm512_mask_blend_epi32(mask, node_v[1], auth_v[1]),
                _mm512_mask_blend_epi32(mask, node_v[2], auth_v[2]),
                _mm512_mask_blend_epi32(mask, node_v[3], auth_v[3]),
            ];
            let right_v = [
                _mm512_mask_blend_epi32(mask, auth_v[0], node_v[0]),
                _mm512_mask_blend_epi32(mask, auth_v[1], node_v[1]),
                _mm512_mask_blend_epi32(mask, auth_v[2], node_v[2]),
                _mm512_mask_blend_epi32(mask, auth_v[3], node_v[3]),
            ];
            let tidx_v = _mm512_loadu_si512(tidx.as_ptr() as *const __m512i);
            node_v = hash_h_16way_perlane_avx512(&init_v, &v_fm0, h as u32, tidx_v, &left_v, &right_v);
        }
        fors_roots[t] = node_v;
    }

    // 2. Lockstep 16-signature T_k
    let mut cur_node_v = hash_tl_16way_perlane_avx512(&init_v, &v_fpk_m0, &fors_roots[..P::K]);

    // 3. Layer-by-layer hypertree walk: 15-bucket prefix-sweep 2x16 WOTS+ -> lockstep T_35 -> lockstep XMSS auth
    let fors_bytes = N + P::K * tree_stride;
    let layer_stride = (35 + P::HP) * N;
    let mut cur_nodes = [[0u32; 4]; 16];
    let mut ends_arr = [[[0u32; 4]; 35]; 16];
    let mut wots_ends_v = [[z; 4]; 35];

    // Up to 560 active chains -> padded to 576 (36 x 16)
    let mut c_owner = [0u8; 576];
    let mut c_chain = [0u8; 576];
    let mut c_init = [[0u32; 576]; 8];
    let mut c_m0 = [[0u32; 576]; 4];
    let mut c_w6 = [0u32; 576];
    let mut c_v = [[0u32; 576]; 4];
    let mut g_r5: [core::mem::MaybeUninit<Avx512HoistR5>; 36] =
        [const { core::mem::MaybeUninit::uninit() }; 36];
    let mut g_init4 = [[z; 4]; 36];

    #[allow(clippy::needless_range_loop)]
    for j in 0..P::D {
        let layer = j as u8;
        let layer_off = fors_bytes + j * layer_stride;
        store_16_nodes(&cur_node_v, &mut cur_nodes);

        let mut all_lens = [[0u8; 35]; 16];
        let mut b_cnt = [0usize; 15];
        for l in 0..16usize {
            all_lens[l] = wots_lengths(cur_nodes[l]);
            for &len_u8 in &all_lens[l] {
                let len = len_u8 as usize;
                if len < 15 {
                    b_cnt[len] += 1;
                }
            }
        }
        let mut b_off = [0usize; 15];
        let mut b_end = [0usize; 15];
        let mut acc = 0usize;
        for s in 0..15usize {
            b_off[s] = acc;
            acc += b_cnt[s];
            b_end[s] = acc;
        }
        let total_active = acc;

        let mut l_pk_m0 = [[0u32; 16]; 4];
        let mut l_tree_m0 = [[0u32; 16]; 4];
        for l in 0..16usize {
            let (tree_j, leaf_j) = layers[l][j];
            let mh = adrs_m0(layer, tree_j, ADRS_WOTS_HASH, leaf_j);
            let mpk = adrs_m0(layer, tree_j, ADRS_WOTS_PK, leaf_j);
            let mt = adrs_m0(layer, tree_j, ADRS_TREE, 0);
            for w in 0..4usize {
                l_pk_m0[w][l] = mpk[w];
                l_tree_m0[w][l] = mt[w];
            }
            let sig = items[l].3;
            for c in 0..35usize {
                let off = layer_off + c * N;
                let node = bytes_to_node(sig[off..off + N].try_into().unwrap());
                let len = all_lens[l][c] as usize;
                if len == 15 {
                    ends_arr[l][c] = node;
                } else {
                    let slot = b_off[len];
                    b_off[len] = slot + 1;
                    c_owner[slot] = l as u8;
                    c_chain[slot] = c as u8;
                    for w in 0..8usize {
                        c_init[w][slot] = mids[l][w];
                    }
                    for w in 0..4usize {
                        c_m0[w][slot] = mh[w];
                        c_v[w][slot] = node[w];
                    }
                    c_w6[slot] = c as u32;
                }
            }
        }

        // Precompute hoisted R0..R4 once per 16-chain group!
        let total_groups = total_active.div_ceil(16);
        for g in 0..total_groups {
            let off = g * 16;
            let iv = [
                _mm512_loadu_si512(c_init[0].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_init[1].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_init[2].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_init[3].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_init[4].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_init[5].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_init[6].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_init[7].as_ptr().add(off) as *const __m512i),
            ];
            let mv = [
                _mm512_loadu_si512(c_m0[0].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_m0[1].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_m0[2].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(c_m0[3].as_ptr().add(off) as *const __m512i),
            ];
            let w6 = _mm512_loadu_si512(c_w6.as_ptr().add(off) as *const __m512i);
            g_init4[g] = [iv[0], iv[1], iv[2], iv[3]];
            g_r5[g].write(precompute_r5_16way_perlane_avx512(&iv, &mv, w6));
        }

        // Prefix-sweep WOTS+: at step s, groups 0..n_groups execute step s via 2x16 interleaved SHA-256!
        for step in 0..15u32 {
            let active = b_end[step as usize];
            if active == 0 {
                continue;
            }
            let w7 = _mm512_set1_epi32(step as i32);
            let n_groups = active.div_ceil(16);
            let mut g = 0usize;
            while g + 2 <= n_groups {
                let off0 = g * 16;
                let off1 = (g + 1) * 16;
                let va = [
                    _mm512_loadu_si512(c_v[0].as_ptr().add(off0) as *const __m512i),
                    _mm512_loadu_si512(c_v[1].as_ptr().add(off0) as *const __m512i),
                    _mm512_loadu_si512(c_v[2].as_ptr().add(off0) as *const __m512i),
                    _mm512_loadu_si512(c_v[3].as_ptr().add(off0) as *const __m512i),
                ];
                let vb = [
                    _mm512_loadu_si512(c_v[0].as_ptr().add(off1) as *const __m512i),
                    _mm512_loadu_si512(c_v[1].as_ptr().add(off1) as *const __m512i),
                    _mm512_loadu_si512(c_v[2].as_ptr().add(off1) as *const __m512i),
                    _mm512_loadu_si512(c_v[3].as_ptr().add(off1) as *const __m512i),
                ];
                let (oa, ob) = hash_f_2x16way_perlane_from_r5(
                    &g_init4[g],
                    &g_init4[g + 1],
                    g_r5[g].assume_init_ref(),
                    g_r5[g + 1].assume_init_ref(),
                    w7,
                    &va,
                    &vb,
                );
                let rem1 = (active - off1).min(16);
                let mask1: u16 = if rem1 == 16 { u16::MAX } else { ((1u32 << rem1) - 1) as u16 };
                for w in 0..4usize {
                    _mm512_storeu_si512(c_v[w].as_mut_ptr().add(off0) as *mut __m512i, oa[w]);
                    if mask1 == u16::MAX {
                        _mm512_storeu_si512(c_v[w].as_mut_ptr().add(off1) as *mut __m512i, ob[w]);
                    } else {
                        _mm512_mask_storeu_epi32(c_v[w].as_mut_ptr().add(off1) as *mut i32, mask1, ob[w]);
                    }
                }
                g += 2;
            }
            if g < n_groups {
                let off = g * 16;
                let va = [
                    _mm512_loadu_si512(c_v[0].as_ptr().add(off) as *const __m512i),
                    _mm512_loadu_si512(c_v[1].as_ptr().add(off) as *const __m512i),
                    _mm512_loadu_si512(c_v[2].as_ptr().add(off) as *const __m512i),
                    _mm512_loadu_si512(c_v[3].as_ptr().add(off) as *const __m512i),
                ];
                let oa = hash_f_16way_perlane_from_r5(&g_init4[g], g_r5[g].assume_init_ref(), w7, &va);
                let rem = (active - off).min(16);
                let mask: u16 = if rem == 16 { u16::MAX } else { ((1u32 << rem) - 1) as u16 };
                for w in 0..4usize {
                    if mask == u16::MAX {
                        _mm512_storeu_si512(c_v[w].as_mut_ptr().add(off) as *mut __m512i, oa[w]);
                    } else {
                        _mm512_mask_storeu_epi32(c_v[w].as_mut_ptr().add(off) as *mut i32, mask, oa[w]);
                    }
                }
            }
        }
        for slot in 0..total_active {
            ends_arr[c_owner[slot] as usize][c_chain[slot] as usize] = [
                c_v[0][slot], c_v[1][slot], c_v[2][slot], c_v[3][slot],
            ];
        }

        // Pack 35 chain ends into SoA ZMM columns and run lockstep 16-signature T_35
        let mut col = [[0u32; 16]; 4];
        for c in 0..35usize {
            for l in 0..16usize {
                col[0][l] = ends_arr[l][c][0];
                col[1][l] = ends_arr[l][c][1];
                col[2][l] = ends_arr[l][c][2];
                col[3][l] = ends_arr[l][c][3];
            }
            wots_ends_v[c] = [
                _mm512_loadu_si512(col[0].as_ptr() as *const __m512i),
                _mm512_loadu_si512(col[1].as_ptr() as *const __m512i),
                _mm512_loadu_si512(col[2].as_ptr() as *const __m512i),
                _mm512_loadu_si512(col[3].as_ptr() as *const __m512i),
            ];
        }
        let v_lpk_m0 = [
            _mm512_loadu_si512(l_pk_m0[0].as_ptr() as *const __m512i),
            _mm512_loadu_si512(l_pk_m0[1].as_ptr() as *const __m512i),
            _mm512_loadu_si512(l_pk_m0[2].as_ptr() as *const __m512i),
            _mm512_loadu_si512(l_pk_m0[3].as_ptr() as *const __m512i),
        ];
        let mut node_v = hash_tl_16way_perlane_avx512(&init_v, &v_lpk_m0, &wots_ends_v);

        // Lockstep 16-signature XMSS auth walk (HP steps)
        let v_ltree_m0 = [
            _mm512_loadu_si512(l_tree_m0[0].as_ptr() as *const __m512i),
            _mm512_loadu_si512(l_tree_m0[1].as_ptr() as *const __m512i),
            _mm512_loadu_si512(l_tree_m0[2].as_ptr() as *const __m512i),
            _mm512_loadu_si512(l_tree_m0[3].as_ptr() as *const __m512i),
        ];
        let mut xidx = [0u32; 16];
        for l in 0..16usize {
            xidx[l] = layers[l][j].1;
        }
        let auth_base = layer_off + 35 * N;
        for h in 1..=P::HP {
            let off = auth_base + (h - 1) * N;
            let mut mask: u16 = 0;
            for l in 0..16usize {
                let sig = items[l].3;
                auth_arr[l] = bytes_to_node(sig[off..off + N].try_into().unwrap());
                if (xidx[l] & 1) == 1 {
                    mask |= 1u16 << l;
                }
                xidx[l] >>= 1;
            }
            let auth_v = load_16_nodes(&auth_arr);
            let left_v = [
                _mm512_mask_blend_epi32(mask, node_v[0], auth_v[0]),
                _mm512_mask_blend_epi32(mask, node_v[1], auth_v[1]),
                _mm512_mask_blend_epi32(mask, node_v[2], auth_v[2]),
                _mm512_mask_blend_epi32(mask, node_v[3], auth_v[3]),
            ];
            let right_v = [
                _mm512_mask_blend_epi32(mask, auth_v[0], node_v[0]),
                _mm512_mask_blend_epi32(mask, auth_v[1], node_v[1]),
                _mm512_mask_blend_epi32(mask, auth_v[2], node_v[2]),
                _mm512_mask_blend_epi32(mask, auth_v[3], node_v[3]),
            ];
            let xidx_v = _mm512_loadu_si512(xidx.as_ptr() as *const __m512i);
            node_v = hash_h_16way_perlane_avx512(&init_v, &v_ltree_m0, h as u32, xidx_v, &left_v, &right_v);
        }
        cur_node_v = node_v;
    }

    store_16_nodes(&cur_node_v, &mut cur_nodes);
    let mut verdicts = [false; 16];
    for l in 0..16usize {
        verdicts[l] = node_to_bytes(cur_nodes[l]) == pk_roots[l];
    }
    verdicts
}
