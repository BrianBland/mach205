//! ARMv8.2-A `sha3` 3-way hybrid (`2 NEON sha3 + 1 scalar GPR`) `Keccak-f[1600]` backend.

    use super::{KECCAK_RC, ShakeContext, ShakeNode, bytes_to_shake_node, shake_adrs_lanes};
    use crate::params::{ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF};
    use core::arch::aarch64::*;
    use core::arch::asm;

    #[inline(always)]
    unsafe fn eor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
        unsafe {
            asm!(
                "eor3 {out:v}.16b, {a:v}.16b, {b:v}.16b, {c:v}.16b",
                out = lateout(vreg) out,
                a = in(vreg) a,
                b = in(vreg) b,
                c = in(vreg) c,
                options(pure, nomem, nostack)
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn rax1(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
        unsafe {
            asm!(
                "rax1 {out:v}.2d, {a:v}.2d, {b:v}.2d",
                out = lateout(vreg) out,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack)
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn xar<const ROR: u32>(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
        unsafe {
            asm!(
                "xar {out:v}.2d, {a:v}.2d, {b:v}.2d, #{imm}",
                out = lateout(vreg) out,
                a = in(vreg) a,
                b = in(vreg) b,
                imm = const ROR,
                options(pure, nomem, nostack)
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn bcax(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
        unsafe {
            asm!(
                "bcax {out:v}.16b, {a:v}.16b, {b:v}.16b, {c:v}.16b",
                out = lateout(vreg) out,
                a = in(vreg) a,
                b = in(vreg) b,
                c = in(vreg) c,
                options(pure, nomem, nostack)
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn pack2(a: u64, b: u64) -> uint64x2_t {
        let arr = [a, b];
        unsafe { vld1q_u64(arr.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn unpack2(v: uint64x2_t) -> (u64, u64) {
        let mut arr = [0u64; 2];
        unsafe { vst1q_u64(arr.as_mut_ptr(), v) };
        (arr[0], arr[1])
    }

    /// 31-register zero-spill 2-way ARMv8.2-A `sha3` NEON `Keccak-f[1600]`.
    #[inline]
    #[target_feature(enable = "sha3")]
    pub unsafe fn keccak_f1600_2way(st: &mut [uint64x2_t; 25]) {
        let mut a0 = st[0]; let mut a1 = st[1]; let mut a2 = st[2]; let mut a3 = st[3]; let mut a4 = st[4];
        let mut a5 = st[5]; let mut a6 = st[6]; let mut a7 = st[7]; let mut a8 = st[8]; let mut a9 = st[9];
        let mut a10 = st[10]; let mut a11 = st[11]; let mut a12 = st[12]; let mut a13 = st[13]; let mut a14 = st[14];
        let mut a15 = st[15]; let mut a16 = st[16]; let mut a17 = st[17]; let mut a18 = st[18]; let mut a19 = st[19];
        let mut a20 = st[20]; let mut a21 = st[21]; let mut a22 = st[22]; let mut a23 = st[23]; let mut a24 = st[24];

        let rc_ptr = core::hint::black_box(KECCAK_RC.as_ptr());
        for round in 0..24usize {
            unsafe {
                let c0 = eor3(a0, a5, eor3(a10, a15, a20));
                let c1 = eor3(a1, a6, eor3(a11, a16, a21));
                let c2 = eor3(a2, a7, eor3(a12, a17, a22));
                let c3 = eor3(a3, a8, eor3(a13, a18, a23));
                let c4 = eor3(a4, a9, eor3(a14, a19, a24));

                let d0 = rax1(c4, c1);
                let d1 = rax1(c0, c2);
                let d2 = rax1(c1, c3);
                let d3 = rax1(c2, c4);
                let d4 = rax1(c3, c0);

                a0 = veorq_u64(a0, d0);
                let t = a1;
                a1  = xar::<20>(a6,  d1);
                a6  = xar::<44>(a9,  d4);
                a9  = xar::<3>(a22,  d2);
                a22 = xar::<25>(a14, d4);
                a14 = xar::<46>(a20, d0);
                a20 = xar::<2>(a2,   d2);
                a2  = xar::<21>(a12, d2);
                a12 = xar::<39>(a13, d3);
                a13 = xar::<56>(a19, d4);
                a19 = xar::<8>(a23,  d3);
                a23 = xar::<23>(a15, d0);
                a15 = xar::<37>(a4,  d4);
                a4  = xar::<50>(a24, d4);
                a24 = xar::<62>(a21, d1);
                a21 = xar::<9>(a8,   d3);
                a8  = xar::<19>(a16, d1);
                a16 = xar::<28>(a5,  d0);
                a5  = xar::<36>(a3,  d3);
                a3  = xar::<43>(a18, d3);
                a18 = xar::<49>(a17, d2);
                a17 = xar::<54>(a11, d1);
                a11 = xar::<58>(a7,  d2);
                a7  = xar::<61>(a10, d0);
                a10 = xar::<63>(t,   d1);

                macro_rules! chi_neon {
                    ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                        let t0 = bcax($r0, $r2, $r1);
                        let t1 = bcax($r1, $r3, $r2);
                        $r2 = bcax($r2, $r4, $r3);
                        $r3 = bcax($r3, $r0, $r4);
                        $r4 = bcax($r4, $r1, $r0);
                        $r0 = t0;
                        $r1 = t1;
                    }};
                }
                chi_neon!(a0, a1, a2, a3, a4);
                a0 = veorq_u64(a0, vld1q_dup_u64(rc_ptr.add(round)));
                chi_neon!(a5, a6, a7, a8, a9);
                chi_neon!(a10, a11, a12, a13, a14);
                chi_neon!(a15, a16, a17, a18, a19);
                chi_neon!(a20, a21, a22, a23, a24);
            }
        }

        st[0] = a0; st[1] = a1; st[2] = a2; st[3] = a3; st[4] = a4;
        st[5] = a5; st[6] = a6; st[7] = a7; st[8] = a8; st[9] = a9;
        st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
        st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
        st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
    }

    /// 3-way HYBRID `Keccak-f[1600]`: 2-way ARMv8.2 `sha3` NEON (v0..v31) + 1-way scalar GPR (x0..x28)
    /// executing simultaneously across Apple Silicon's separate NEON & integer ALU pipes!
    #[inline]
    #[target_feature(enable = "sha3")]
    pub unsafe fn keccak_f1600_3way_hybrid(st: &mut [uint64x2_t; 25], sc: &mut [u64; 25]) {
        let mut a0 = st[0]; let mut a1 = st[1]; let mut a2 = st[2]; let mut a3 = st[3]; let mut a4 = st[4];
        let mut a5 = st[5]; let mut a6 = st[6]; let mut a7 = st[7]; let mut a8 = st[8]; let mut a9 = st[9];
        let mut a10 = st[10]; let mut a11 = st[11]; let mut a12 = st[12]; let mut a13 = st[13]; let mut a14 = st[14];
        let mut a15 = st[15]; let mut a16 = st[16]; let mut a17 = st[17]; let mut a18 = st[18]; let mut a19 = st[19];
        let mut a20 = st[20]; let mut a21 = st[21]; let mut a22 = st[22]; let mut a23 = st[23]; let mut a24 = st[24];

        let mut s0 = sc[0]; let mut s1 = sc[1]; let mut s2 = sc[2]; let mut s3 = sc[3]; let mut s4 = sc[4];
        let mut s5 = sc[5]; let mut s6 = sc[6]; let mut s7 = sc[7]; let mut s8 = sc[8]; let mut s9 = sc[9];
        let mut s10 = sc[10]; let mut s11 = sc[11]; let mut s12 = sc[12]; let mut s13 = sc[13]; let mut s14 = sc[14];
        let mut s15 = sc[15]; let mut s16 = sc[16]; let mut s17 = sc[17]; let mut s18 = sc[18]; let mut s19 = sc[19];
        let mut s20 = sc[20]; let mut s21 = sc[21]; let mut s22 = sc[22]; let mut s23 = sc[23]; let mut s24 = sc[24];

        let rc_ptr = core::hint::black_box(KECCAK_RC.as_ptr());
        for round in 0..24usize {
            unsafe {
                let c0 = eor3(a0, a5, eor3(a10, a15, a20));
                let c1 = eor3(a1, a6, eor3(a11, a16, a21));
                let c2 = eor3(a2, a7, eor3(a12, a17, a22));
                let c3 = eor3(a3, a8, eor3(a13, a18, a23));
                let c4 = eor3(a4, a9, eor3(a14, a19, a24));

                let sc0 = s0 ^ s5 ^ s10 ^ s15 ^ s20;
                let sc1 = s1 ^ s6 ^ s11 ^ s16 ^ s21;
                let sc2 = s2 ^ s7 ^ s12 ^ s17 ^ s22;
                let sc3 = s3 ^ s8 ^ s13 ^ s18 ^ s23;
                let sc4 = s4 ^ s9 ^ s14 ^ s19 ^ s24;
                let sd0 = sc4 ^ sc1.rotate_left(1);
                let sd1 = sc0 ^ sc2.rotate_left(1);
                let sd2 = sc1 ^ sc3.rotate_left(1);
                let sd3 = sc2 ^ sc4.rotate_left(1);
                let sd4 = sc3 ^ sc0.rotate_left(1);

                let d0 = rax1(c4, c1);
                let d1 = rax1(c0, c2);
                let d2 = rax1(c1, c3);
                let d3 = rax1(c2, c4);
                let d4 = rax1(c3, c0);

                a0 = veorq_u64(a0, d0);
                let t = a1;
                a1  = xar::<20>(a6,  d1);
                a6  = xar::<44>(a9,  d4);
                a9  = xar::<3>(a22,  d2);
                a22 = xar::<25>(a14, d4);
                a14 = xar::<46>(a20, d0);
                a20 = xar::<2>(a2,   d2);
                a2  = xar::<21>(a12, d2);
                a12 = xar::<39>(a13, d3);
                a13 = xar::<56>(a19, d4);
                a19 = xar::<8>(a23,  d3);
                a23 = xar::<23>(a15, d0);
                a15 = xar::<37>(a4,  d4);
                a4  = xar::<50>(a24, d4);
                a24 = xar::<62>(a21, d1);
                a21 = xar::<9>(a8,   d3);
                a8  = xar::<19>(a16, d1);
                a16 = xar::<28>(a5,  d0);
                a5  = xar::<36>(a3,  d3);
                a3  = xar::<43>(a18, d3);
                a18 = xar::<49>(a17, d2);
                a17 = xar::<54>(a11, d1);
                a11 = xar::<58>(a7,  d2);
                a7  = xar::<61>(a10, d0);
                a10 = xar::<63>(t,   d1);

                s0 ^= sd0;
                let stmp = s1;
                s1  = (s6  ^ sd1).rotate_left(44);
                s6  = (s9  ^ sd4).rotate_left(20);
                s9  = (s22 ^ sd2).rotate_left(61);
                s22 = (s14 ^ sd4).rotate_left(39);
                s14 = (s20 ^ sd0).rotate_left(18);
                s20 = (s2  ^ sd2).rotate_left(62);
                s2  = (s12 ^ sd2).rotate_left(43);
                s12 = (s13 ^ sd3).rotate_left(25);
                s13 = (s19 ^ sd4).rotate_left(8);
                s19 = (s23 ^ sd3).rotate_left(56);
                s23 = (s15 ^ sd0).rotate_left(41);
                s15 = (s4  ^ sd4).rotate_left(27);
                s4  = (s24 ^ sd4).rotate_left(14);
                s24 = (s21 ^ sd1).rotate_left(2);
                s21 = (s8  ^ sd3).rotate_left(55);
                s8  = (s16 ^ sd1).rotate_left(45);
                s16 = (s5  ^ sd0).rotate_left(36);
                s5  = (s3  ^ sd3).rotate_left(28);
                s3  = (s18 ^ sd3).rotate_left(21);
                s18 = (s17 ^ sd2).rotate_left(15);
                s17 = (s11 ^ sd1).rotate_left(10);
                s11 = (s7  ^ sd2).rotate_left(6);
                s7  = (s10 ^ sd0).rotate_left(3);
                s10 = (stmp ^ sd1).rotate_left(1);

                macro_rules! chi_neon {
                    ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                        let t0 = bcax($r0, $r2, $r1);
                        let t1 = bcax($r1, $r3, $r2);
                        $r2 = bcax($r2, $r4, $r3);
                        $r3 = bcax($r3, $r0, $r4);
                        $r4 = bcax($r4, $r1, $r0);
                        $r0 = t0;
                        $r1 = t1;
                    }};
                }
                macro_rules! chi_sc {
                    ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                        let t0 = $r0 ^ ((!$r1) & $r2);
                        let t1 = $r1 ^ ((!$r2) & $r3);
                        $r2 ^= (!$r3) & $r4;
                        $r3 ^= (!$r4) & $r0;
                        $r4 ^= (!$r0) & $r1;
                        $r0 = t0;
                        $r1 = t1;
                    }};
                }
                let rc = *rc_ptr.add(round);
                let rc_v = vld1q_dup_u64(rc_ptr.add(round));
                chi_neon!(a0, a1, a2, a3, a4);
                a0 = veorq_u64(a0, rc_v);
                chi_neon!(a5, a6, a7, a8, a9);
                chi_neon!(a10, a11, a12, a13, a14);
                chi_neon!(a15, a16, a17, a18, a19);
                chi_neon!(a20, a21, a22, a23, a24);

                chi_sc!(s0, s1, s2, s3, s4);
                s0 ^= rc;
                chi_sc!(s5, s6, s7, s8, s9);
                chi_sc!(s10, s11, s12, s13, s14);
                chi_sc!(s15, s16, s17, s18, s19);
                chi_sc!(s20, s21, s22, s23, s24);
            }
        }

        st[0] = a0; st[1] = a1; st[2] = a2; st[3] = a3; st[4] = a4;
        st[5] = a5; st[6] = a6; st[7] = a7; st[8] = a8; st[9] = a9;
        st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
        st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
        st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;

        sc[0] = s0; sc[1] = s1; sc[2] = s2; sc[3] = s3; sc[4] = s4;
        sc[5] = s5; sc[6] = s6; sc[7] = s7; sc[8] = s8; sc[9] = s9;
        sc[10] = s10; sc[11] = s11; sc[12] = s12; sc[13] = s13; sc[14] = s14;
        sc[15] = s15; sc[16] = s16; sc[17] = s17; sc[18] = s18; sc[19] = s19;
        sc[20] = s20; sc[21] = s21; sc[22] = s22; sc[23] = s23; sc[24] = s24;
    }

    impl ShakeContext {
        /// 3-way hybrid `F` / `PRF` with independent `(adrs_lane2, word6, word7, input)` per lane.
        #[inline(always)]
        pub fn hash_f_3way(
            &self,
            adrs0: u64,
            adrs1: u64,
            adrs2: [u64; 3],
            word6: [u32; 3],
            word7: [u32; 3],
            inputs: [ShakeNode; 3],
        ) -> [ShakeNode; 3] {
            unsafe { self.hash_f_3way_sha3(adrs0, adrs1, adrs2, word6, word7, inputs) }
        }

        #[inline]
        #[target_feature(enable = "sha3")]
        unsafe fn hash_f_3way_sha3(
            &self,
            adrs0: u64,
            adrs1: u64,
            adrs2: [u64; 3],
            word6: [u32; 3],
            word7: [u32; 3],
            inputs: [ShakeNode; 3],
        ) -> [ShakeNode; 3] {
            unsafe {
                let rc_ptr = core::hint::black_box(KECCAK_RC.as_ptr());
                let pk0_v = vdupq_n_u64(self.pk_seed[0]);
                let pk1_v = vdupq_n_u64(self.pk_seed[1]);
                let ad0_v = vdupq_n_u64(adrs0);
                let ad1_v = vdupq_n_u64(adrs1);
                let ad2_v = pack2(adrs2[0], adrs2[1]);
                let ad3_v = pack2(
                    (word6[0].swap_bytes() as u64) | ((word7[0].swap_bytes() as u64) << 32),
                    (word6[1].swap_bytes() as u64) | ((word7[1].swap_bytes() as u64) << 32),
                );
                let in0_v = pack2(inputs[0][0], inputs[1][0]);
                let in1_v = pack2(inputs[0][1], inputs[1][1]);
                let k1f_v = vdupq_n_u64(0x1F);
                let k80_v = vdupq_n_u64(0x8000_0000_0000_0000);
                let z = vdupq_n_u64(0);

                let sc_ad2 = adrs2[2];
                let sc_ad3 = (word6[2].swap_bytes() as u64) | ((word7[2].swap_bytes() as u64) << 32);
                let sc_in0 = inputs[2][0];
                let sc_in1 = inputs[2][1];

                macro_rules! chi_neon {
                    ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                        let t0 = bcax($r0, $r2, $r1);
                        let t1 = bcax($r1, $r3, $r2);
                        $r2 = bcax($r2, $r4, $r3);
                        $r3 = bcax($r3, $r0, $r4);
                        $r4 = bcax($r4, $r1, $r0);
                        $r0 = t0;
                        $r1 = t1;
                    }};
                }
                macro_rules! chi_sc {
                    ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                        let t0 = $r0 ^ ((!$r1) & $r2);
                        let t1 = $r1 ^ ((!$r2) & $r3);
                        $r2 ^= (!$r3) & $r4;
                        $r3 ^= (!$r4) & $r0;
                        $r4 ^= (!$r0) & $r1;
                        $r0 = t0;
                        $r1 = t1;
                    }};
                }

                // --- Peeled Round 0 (exploiting 16 zero lanes: a9..15 = 0, a17..24 = 0) ---
                let c0 = veorq_u64(pk0_v, ad3_v);
                let c1 = eor3(pk1_v, in0_v, k80_v);
                let c2 = veorq_u64(ad0_v, in1_v);
                let c3 = veorq_u64(ad1_v, k1f_v);
                let c4 = ad2_v;
                let d0 = rax1(c4, c1);
                let d1 = rax1(c0, c2);
                let d2 = rax1(c1, c3);
                let d3 = rax1(c2, c4);
                let d4 = rax1(c3, c0);

                let sc0 = self.pk_seed[0] ^ sc_ad3;
                let sc1 = self.pk_seed[1] ^ sc_in0 ^ 0x8000_0000_0000_0000;
                let sc2 = adrs0 ^ sc_in1;
                let sc3 = adrs1 ^ 0x1F;
                let sc4 = sc_ad2;
                let sd0 = sc4 ^ sc1.rotate_left(1);
                let sd1 = sc0 ^ sc2.rotate_left(1);
                let sd2 = sc1 ^ sc3.rotate_left(1);
                let sd3 = sc2 ^ sc4.rotate_left(1);
                let sd4 = sc3 ^ sc0.rotate_left(1);

                let mut a0  = veorq_u64(pk0_v, d0);
                let mut a1  = xar::<20>(in0_v, d1);
                let mut a2  = xar::<21>(z, d2);
                let mut a3  = xar::<43>(z, d3);
                let mut a4  = xar::<50>(z, d4);
                let mut a5  = xar::<36>(ad1_v, d3);
                let mut a6  = xar::<44>(z, d4);
                let mut a7  = xar::<61>(z, d0);
                let mut a8  = xar::<19>(k80_v, d1);
                let mut a9  = xar::<3>(z, d2);
                let mut a10 = xar::<63>(pk1_v, d1);
                let mut a11 = xar::<58>(in1_v, d2);
                let mut a12 = xar::<39>(z, d3);
                let mut a13 = xar::<56>(z, d4);
                let mut a14 = xar::<46>(z, d0);
                let mut a15 = xar::<37>(ad2_v, d4);
                let mut a16 = xar::<28>(ad3_v, d0);
                let mut a17 = xar::<54>(z, d1);
                let mut a18 = xar::<49>(z, d2);
                let mut a19 = xar::<8>(z, d3);
                let mut a20 = xar::<2>(ad0_v, d2);
                let mut a21 = xar::<9>(k1f_v, d3);
                let mut a22 = xar::<25>(z, d4);
                let mut a23 = xar::<23>(z, d0);
                let mut a24 = xar::<62>(z, d1);

                let mut s0  = self.pk_seed[0] ^ sd0;
                let mut s1  = (sc_in0 ^ sd1).rotate_left(44);
                let mut s2  = sd2.rotate_left(43);
                let mut s3  = sd3.rotate_left(21);
                let mut s4  = sd4.rotate_left(14);
                let mut s5  = (adrs1 ^ sd3).rotate_left(28);
                let mut s6  = sd4.rotate_left(20);
                let mut s7  = sd0.rotate_left(3);
                let mut s8  = (0x8000_0000_0000_0000u64 ^ sd1).rotate_left(45);
                let mut s9  = sd2.rotate_left(61);
                let mut s10 = (self.pk_seed[1] ^ sd1).rotate_left(1);
                let mut s11 = (sc_in1 ^ sd2).rotate_left(6);
                let mut s12 = sd3.rotate_left(25);
                let mut s13 = sd4.rotate_left(8);
                let mut s14 = sd0.rotate_left(18);
                let mut s15 = (sc_ad2 ^ sd4).rotate_left(27);
                let mut s16 = (sc_ad3 ^ sd0).rotate_left(36);
                let mut s17 = sd1.rotate_left(10);
                let mut s18 = sd2.rotate_left(15);
                let mut s19 = sd3.rotate_left(56);
                let mut s20 = (adrs0 ^ sd2).rotate_left(62);
                let mut s21 = (0x1Fu64 ^ sd3).rotate_left(55);
                let mut s22 = sd4.rotate_left(39);
                let mut s23 = sd0.rotate_left(41);
                let mut s24 = sd1.rotate_left(2);

                chi_neon!(a0, a1, a2, a3, a4);
                a0 = veorq_u64(a0, vld1q_dup_u64(rc_ptr));
                chi_neon!(a5, a6, a7, a8, a9);
                chi_neon!(a10, a11, a12, a13, a14);
                chi_neon!(a15, a16, a17, a18, a19);
                chi_neon!(a20, a21, a22, a23, a24);

                chi_sc!(s0, s1, s2, s3, s4);
                s0 ^= *rc_ptr;
                chi_sc!(s5, s6, s7, s8, s9);
                chi_sc!(s10, s11, s12, s13, s14);
                chi_sc!(s15, s16, s17, s18, s19);
                chi_sc!(s20, s21, s22, s23, s24);

                // --- Rounds 1..22 ---
                for round in 1..23usize {
                    let c0 = eor3(a0, a5, eor3(a10, a15, a20));
                    let c1 = eor3(a1, a6, eor3(a11, a16, a21));
                    let c2 = eor3(a2, a7, eor3(a12, a17, a22));
                    let c3 = eor3(a3, a8, eor3(a13, a18, a23));
                    let c4 = eor3(a4, a9, eor3(a14, a19, a24));

                    let sc0 = s0 ^ s5 ^ s10 ^ s15 ^ s20;
                    let sc1 = s1 ^ s6 ^ s11 ^ s16 ^ s21;
                    let sc2 = s2 ^ s7 ^ s12 ^ s17 ^ s22;
                    let sc3 = s3 ^ s8 ^ s13 ^ s18 ^ s23;
                    let sc4 = s4 ^ s9 ^ s14 ^ s19 ^ s24;
                    let sd0 = sc4 ^ sc1.rotate_left(1);
                    let sd1 = sc0 ^ sc2.rotate_left(1);
                    let sd2 = sc1 ^ sc3.rotate_left(1);
                    let sd3 = sc2 ^ sc4.rotate_left(1);
                    let sd4 = sc3 ^ sc0.rotate_left(1);

                    let d0 = rax1(c4, c1);
                    let d1 = rax1(c0, c2);
                    let d2 = rax1(c1, c3);
                    let d3 = rax1(c2, c4);
                    let d4 = rax1(c3, c0);

                    a0 = veorq_u64(a0, d0);
                    let t = a1;
                    a1  = xar::<20>(a6,  d1);
                    a6  = xar::<44>(a9,  d4);
                    a9  = xar::<3>(a22,  d2);
                    a22 = xar::<25>(a14, d4);
                    a14 = xar::<46>(a20, d0);
                    a20 = xar::<2>(a2,   d2);
                    a2  = xar::<21>(a12, d2);
                    a12 = xar::<39>(a13, d3);
                    a13 = xar::<56>(a19, d4);
                    a19 = xar::<8>(a23,  d3);
                    a23 = xar::<23>(a15, d0);
                    a15 = xar::<37>(a4,  d4);
                    a4  = xar::<50>(a24, d4);
                    a24 = xar::<62>(a21, d1);
                    a21 = xar::<9>(a8,   d3);
                    a8  = xar::<19>(a16, d1);
                    a16 = xar::<28>(a5,  d0);
                    a5  = xar::<36>(a3,  d3);
                    a3  = xar::<43>(a18, d3);
                    a18 = xar::<49>(a17, d2);
                    a17 = xar::<54>(a11, d1);
                    a11 = xar::<58>(a7,  d2);
                    a7  = xar::<61>(a10, d0);
                    a10 = xar::<63>(t,   d1);

                    s0 ^= sd0;
                    let stmp = s1;
                    s1  = (s6  ^ sd1).rotate_left(44);
                    s6  = (s9  ^ sd4).rotate_left(20);
                    s9  = (s22 ^ sd2).rotate_left(61);
                    s22 = (s14 ^ sd4).rotate_left(39);
                    s14 = (s20 ^ sd0).rotate_left(18);
                    s20 = (s2  ^ sd2).rotate_left(62);
                    s2  = (s12 ^ sd2).rotate_left(43);
                    s12 = (s13 ^ sd3).rotate_left(25);
                    s13 = (s19 ^ sd4).rotate_left(8);
                    s19 = (s23 ^ sd3).rotate_left(56);
                    s23 = (s15 ^ sd0).rotate_left(41);
                    s15 = (s4  ^ sd4).rotate_left(27);
                    s4  = (s24 ^ sd4).rotate_left(14);
                    s24 = (s21 ^ sd1).rotate_left(2);
                    s21 = (s8  ^ sd3).rotate_left(55);
                    s8  = (s16 ^ sd1).rotate_left(45);
                    s16 = (s5  ^ sd0).rotate_left(36);
                    s5  = (s3  ^ sd3).rotate_left(28);
                    s3  = (s18 ^ sd3).rotate_left(21);
                    s18 = (s17 ^ sd2).rotate_left(15);
                    s17 = (s11 ^ sd1).rotate_left(10);
                    s11 = (s7  ^ sd2).rotate_left(6);
                    s7  = (s10 ^ sd0).rotate_left(3);
                    s10 = (stmp ^ sd1).rotate_left(1);

                    let rc = *rc_ptr.add(round);
                    let rc_v = vld1q_dup_u64(rc_ptr.add(round));
                    chi_neon!(a0, a1, a2, a3, a4);
                    a0 = veorq_u64(a0, rc_v);
                    chi_neon!(a5, a6, a7, a8, a9);
                    chi_neon!(a10, a11, a12, a13, a14);
                    chi_neon!(a15, a16, a17, a18, a19);
                    chi_neon!(a20, a21, a22, a23, a24);

                    chi_sc!(s0, s1, s2, s3, s4);
                    s0 ^= rc;
                    chi_sc!(s5, s6, s7, s8, s9);
                    chi_sc!(s10, s11, s12, s13, s14);
                    chi_sc!(s15, s16, s17, s18, s19);
                    chi_sc!(s20, s21, s22, s23, s24);
                }

                // --- Truncated Round 23: compute ONLY lanes 0 and 1! ---
                let c0 = eor3(a0, a5, eor3(a10, a15, a20));
                let c1 = eor3(a1, a6, eor3(a11, a16, a21));
                let c2 = eor3(a2, a7, eor3(a12, a17, a22));
                let c3 = eor3(a3, a8, eor3(a13, a18, a23));
                let c4 = eor3(a4, a9, eor3(a14, a19, a24));
                let d0 = rax1(c4, c1);
                let d1 = rax1(c0, c2);
                let d2 = rax1(c1, c3);
                let d3 = rax1(c2, c4);
                let b0 = veorq_u64(a0, d0);
                let b1 = xar::<20>(a6, d1);
                let b2 = xar::<21>(a12, d2);
                let b3 = xar::<43>(a18, d3);
                let out0_v = veorq_u64(bcax(b0, b2, b1), vld1q_dup_u64(rc_ptr.add(23)));
                let out1_v = bcax(b1, b3, b2);

                let sc0 = s0 ^ s5 ^ s10 ^ s15 ^ s20;
                let sc1 = s1 ^ s6 ^ s11 ^ s16 ^ s21;
                let sc2 = s2 ^ s7 ^ s12 ^ s17 ^ s22;
                let sc3 = s3 ^ s8 ^ s13 ^ s18 ^ s23;
                let sc4 = s4 ^ s9 ^ s14 ^ s19 ^ s24;
                let sd0 = sc4 ^ sc1.rotate_left(1);
                let sd1 = sc0 ^ sc2.rotate_left(1);
                let sd2 = sc1 ^ sc3.rotate_left(1);
                let sd3 = sc2 ^ sc4.rotate_left(1);
                let sb0 = s0 ^ sd0;
                let sb1 = (s6 ^ sd1).rotate_left(44);
                let sb2 = (s12 ^ sd2).rotate_left(43);
                let sb3 = (s18 ^ sd3).rotate_left(21);
                let out0_s = (sb0 ^ ((!sb1) & sb2)) ^ *rc_ptr.add(23);
                let out1_s = sb1 ^ ((!sb2) & sb3);

                let (o00, o10) = unpack2(out0_v);
                let (o01, o11) = unpack2(out1_v);
                [[o00, o01], [o10, o11], [out0_s, out1_s]]
            }
        }

        /// 2-way ARMv8.2 `sha3` NEON `F` / `PRF`.
        #[inline(always)]
        pub fn hash_f_2way(
            &self,
            adrs0: u64,
            adrs1: u64,
            adrs2: [u64; 2],
            word6: [u32; 2],
            word7: [u32; 2],
            inputs: [ShakeNode; 2],
        ) -> [ShakeNode; 2] {
            unsafe { self.hash_f_2way_sha3(adrs0, adrs1, adrs2, word6, word7, inputs) }
        }

        #[inline]
        #[target_feature(enable = "sha3")]
        unsafe fn hash_f_2way_sha3(
            &self,
            adrs0: u64,
            adrs1: u64,
            adrs2: [u64; 2],
            word6: [u32; 2],
            word7: [u32; 2],
            inputs: [ShakeNode; 2],
        ) -> [ShakeNode; 2] {
            unsafe {
                let z = vdupq_n_u64(0);
                let mut st = [z; 25];
                st[0] = vdupq_n_u64(self.pk_seed[0]);
                st[1] = vdupq_n_u64(self.pk_seed[1]);
                st[2] = vdupq_n_u64(adrs0);
                st[3] = vdupq_n_u64(adrs1);
                st[4] = pack2(adrs2[0], adrs2[1]);
                st[5] = pack2(
                    (word6[0].swap_bytes() as u64) | ((word7[0].swap_bytes() as u64) << 32),
                    (word6[1].swap_bytes() as u64) | ((word7[1].swap_bytes() as u64) << 32),
                );
                st[6] = pack2(inputs[0][0], inputs[1][0]);
                st[7] = pack2(inputs[0][1], inputs[1][1]);
                st[8] = vdupq_n_u64(0x1F);
                st[16] = vdupq_n_u64(0x8000_0000_0000_0000);

                keccak_f1600_2way(&mut st);
                let (o00, o10) = unpack2(st[0]);
                let (o01, o11) = unpack2(st[1]);
                [[o00, o01], [o10, o11]]
            }
        }

        /// 3-way hybrid `H` (Merkle parent) for 3 independent pairs.
        #[inline(always)]
        pub fn hash_h_3way(
            &self,
            adrs02: [u64; 3],
            height: u32,
            tree_idx: [u32; 3],
            lefts: [ShakeNode; 3],
            rights: [ShakeNode; 3],
        ) -> [ShakeNode; 3] {
            unsafe { self.hash_h_3way_sha3(adrs02, height, tree_idx, lefts, rights) }
        }

        #[inline]
        #[target_feature(enable = "sha3")]
        unsafe fn hash_h_3way_sha3(
            &self,
            adrs02: [u64; 3],
            height: u32,
            tree_idx: [u32; 3],
            lefts: [ShakeNode; 3],
            rights: [ShakeNode; 3],
        ) -> [ShakeNode; 3] {
            unsafe {
                let h_sw = height.swap_bytes() as u64;
                let z = vdupq_n_u64(0);
                let mut st = [z; 25];
                st[0] = vdupq_n_u64(self.pk_seed[0]);
                st[1] = vdupq_n_u64(self.pk_seed[1]);
                st[2] = vdupq_n_u64(adrs02[0]);
                st[3] = vdupq_n_u64(adrs02[1]);
                st[4] = vdupq_n_u64(adrs02[2]);
                st[5] = pack2(
                    h_sw | ((tree_idx[0].swap_bytes() as u64) << 32),
                    h_sw | ((tree_idx[1].swap_bytes() as u64) << 32),
                );
                st[6] = pack2(lefts[0][0], lefts[1][0]);
                st[7] = pack2(lefts[0][1], lefts[1][1]);
                st[8] = pack2(rights[0][0], rights[1][0]);
                st[9] = pack2(rights[0][1], rights[1][1]);
                st[10] = vdupq_n_u64(0x1F);
                st[16] = vdupq_n_u64(0x8000_0000_0000_0000);

                let mut sc = [0u64; 25];
                sc[0] = self.pk_seed[0];
                sc[1] = self.pk_seed[1];
                sc[2] = adrs02[0];
                sc[3] = adrs02[1];
                sc[4] = adrs02[2];
                sc[5] = h_sw | ((tree_idx[2].swap_bytes() as u64) << 32);
                sc[6] = lefts[2][0];
                sc[7] = lefts[2][1];
                sc[8] = rights[2][0];
                sc[9] = rights[2][1];
                sc[10] = 0x1F;
                sc[16] = 0x8000_0000_0000_0000;

                keccak_f1600_3way_hybrid(&mut st, &mut sc);
                let (o00, o10) = unpack2(st[0]);
                let (o01, o11) = unpack2(st[1]);
                [[o00, o01], [o10, o11], [sc[0], sc[1]]]
            }
        }

        /// 2-way `H` (Merkle parent) using ARMv8.2 `sha3` NEON.
        #[inline(always)]
        pub fn hash_h_2way(
            &self,
            adrs02: [u64; 3],
            height: u32,
            tree_idx: [u32; 2],
            lefts: [ShakeNode; 2],
            rights: [ShakeNode; 2],
        ) -> [ShakeNode; 2] {
            unsafe { self.hash_h_2way_sha3(adrs02, height, tree_idx, lefts, rights) }
        }

        #[inline]
        #[target_feature(enable = "sha3")]
        unsafe fn hash_h_2way_sha3(
            &self,
            adrs02: [u64; 3],
            height: u32,
            tree_idx: [u32; 2],
            lefts: [ShakeNode; 2],
            rights: [ShakeNode; 2],
        ) -> [ShakeNode; 2] {
            unsafe {
                let h_sw = height.swap_bytes() as u64;
                let z = vdupq_n_u64(0);
                let mut st = [z; 25];
                st[0] = vdupq_n_u64(self.pk_seed[0]);
                st[1] = vdupq_n_u64(self.pk_seed[1]);
                st[2] = vdupq_n_u64(adrs02[0]);
                st[3] = vdupq_n_u64(adrs02[1]);
                st[4] = vdupq_n_u64(adrs02[2]);
                st[5] = pack2(
                    h_sw | ((tree_idx[0].swap_bytes() as u64) << 32),
                    h_sw | ((tree_idx[1].swap_bytes() as u64) << 32),
                );
                st[6] = pack2(lefts[0][0], lefts[1][0]);
                st[7] = pack2(lefts[0][1], lefts[1][1]);
                st[8] = pack2(rights[0][0], rights[1][0]);
                st[9] = pack2(rights[0][1], rights[1][1]);
                st[10] = vdupq_n_u64(0x1F);
                st[16] = vdupq_n_u64(0x8000_0000_0000_0000);

                keccak_f1600_2way(&mut st);
                let (o00, o10) = unpack2(st[0]);
                let (o01, o11) = unpack2(st[1]);
                [[o00, o01], [o10, o11]]
            }
        }

        /// Computes 3 consecutive WOTS+ public keys (`base_leaf .. base_leaf + 3`) simultaneously
        /// using 3-way hybrid (`2 NEON sha3 + 1 GPR`) across all 35 chains + all 5 `T_35` blocks!
        /// ZERO wasted lanes! Optionally captures all 16 chain steps for `capture_lane` (`0..3`).
        #[inline(always)]
        pub fn wots_pkgen_3leaves(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
        ) -> [ShakeNode; 3] {
            unsafe {
                self.wots_pkgen_3leaves_sha3::<false>(
                    sk_seed,
                    layer,
                    tree,
                    base_leaf,
                    0,
                    core::ptr::null_mut(),
                )
            }
        }

        #[inline(always)]
        pub fn wots_pkgen_3leaves_capture(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            capture_lane: usize,
            out_table: &mut [[ShakeNode; 16]; 35],
        ) -> [ShakeNode; 3] {
            unsafe {
                self.wots_pkgen_3leaves_sha3::<true>(
                    sk_seed,
                    layer,
                    tree,
                    base_leaf,
                    capture_lane,
                    out_table.as_mut_ptr(),
                )
            }
        }

        #[target_feature(enable = "sha3")]
        unsafe fn wots_pkgen_3leaves_sha3<const CAPTURE: bool>(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            capture_lane: usize,
            out_table: *mut [ShakeNode; 16],
        ) -> [ShakeNode; 3] {
            unsafe {
                let adrs0 = (layer as u64) << 24;
                let adrs1 = tree.swap_bytes();
                let prf_a2 = [
                    ((ADRS_WOTS_PRF as u64) << 24) | ((base_leaf.swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_PRF as u64) << 24) | (((base_leaf + 1).swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_PRF as u64) << 24) | (((base_leaf + 2).swap_bytes() as u64) << 32),
                ];
                let hash_a2 = [
                    ((ADRS_WOTS_HASH as u64) << 24) | ((base_leaf.swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_HASH as u64) << 24) | (((base_leaf + 1).swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_HASH as u64) << 24) | (((base_leaf + 2).swap_bytes() as u64) << 32),
                ];

                let mut ends = [[[0u64; 2]; 35]; 3];
                for c in 0..35u32 {
                    let mut vals = self.hash_f_3way_sha3(
                        adrs0,
                        adrs1,
                        prf_a2,
                        [c, c, c],
                        [0, 0, 0],
                        [sk_seed; 3],
                    );
                    if CAPTURE {
                        (*out_table.add(c as usize))[0] = vals[capture_lane];
                    }
                    for step in 0..15u32 {
                        vals = self.hash_f_3way_sha3(
                            adrs0,
                            adrs1,
                            hash_a2,
                            [c, c, c],
                            [step, step, step],
                            vals,
                        );
                        if CAPTURE {
                            (*out_table.add(c as usize))[step as usize + 1] = vals[capture_lane];
                        }
                    }
                    ends[0][c as usize] = vals[0];
                    ends[1][c as usize] = vals[1];
                    ends[2][c as usize] = vals[2];
                }

                // 3-way hybrid T_35 across all 5 Keccak-f[1600] blocks!
                // Total input = 608 bytes = 76 u64 lanes (4 full 17-lane blocks + 8-lane tail).
                let z = vdupq_n_u64(0);
                let mut st = [z; 25];
                let mut sc = [0u64; 25];
                let pk_a2 = [
                    ((ADRS_WOTS_PK as u64) << 24) | ((base_leaf.swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_PK as u64) << 24) | (((base_leaf + 1).swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_PK as u64) << 24) | (((base_leaf + 2).swap_bytes() as u64) << 32),
                ];

                st[0] = vdupq_n_u64(self.pk_seed[0]);
                st[1] = vdupq_n_u64(self.pk_seed[1]);
                st[2] = vdupq_n_u64(adrs0);
                st[3] = vdupq_n_u64(adrs1);
                st[4] = pack2(pk_a2[0], pk_a2[1]);
                st[5] = z;

                sc[0] = self.pk_seed[0];
                sc[1] = self.pk_seed[1];
                sc[2] = adrs0;
                sc[3] = adrs1;
                sc[4] = pk_a2[2];
                sc[5] = 0;

                let mut lane = 6usize;
                for ((e0, e1), e2) in ends[0].iter().zip(&ends[1]).zip(&ends[2]) {
                    for ((&w0, &w1), &w2) in e0.iter().zip(e1).zip(e2) {
                        st[lane] = veorq_u64(st[lane], pack2(w0, w1));
                        sc[lane] ^= w2;
                        lane += 1;
                        if lane == 17 {
                            keccak_f1600_3way_hybrid(&mut st, &mut sc);
                            lane = 0;
                        }
                    }
                }
                // lane == 8 here (76 % 17 == 8)
                st[lane] = veorq_u64(st[lane], vdupq_n_u64(0x1F));
                st[16] = veorq_u64(st[16], vdupq_n_u64(0x8000_0000_0000_0000));
                sc[lane] ^= 0x1F;
                sc[16] ^= 0x8000_0000_0000_0000;
                keccak_f1600_3way_hybrid(&mut st, &mut sc);

                let (o00, o10) = unpack2(st[0]);
                let (o01, o11) = unpack2(st[1]);
                [[o00, o01], [o10, o11], [sc[0], sc[1]]]
            }
        }

        /// Computes 1 WOTS+ public key (`11 * 3-way + 1 * 2-way = 35` chains -> ZERO wasted lanes!).
        /// Computes 2 consecutive WOTS+ public keys (`base_leaf, base_leaf + 1`) simultaneously
        /// using 2-way ARMv8.2 `sha3` NEON across all 35 chains + all 5 `T_35` blocks!
        /// Fits exact `512 % 3 == 2` (`128s`) and `8 % 3 == 2` (`128f`) tails with zero wasted lanes.
        #[inline(always)]
        pub fn wots_pkgen_2leaves(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
        ) -> [ShakeNode; 2] {
            unsafe { self.wots_pkgen_2leaves_sha3(sk_seed, layer, tree, base_leaf, capture) }
        }

        #[target_feature(enable = "sha3")]
        unsafe fn wots_pkgen_2leaves_sha3(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            mut capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
        ) -> [ShakeNode; 2] {
            unsafe {
                let adrs0 = (layer as u64) << 24;
                let adrs1 = tree.swap_bytes();
                let prf_a2 = [
                    ((ADRS_WOTS_PRF as u64) << 24) | ((base_leaf.swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_PRF as u64) << 24) | (((base_leaf + 1).swap_bytes() as u64) << 32),
                ];
                let hash_a2 = [
                    ((ADRS_WOTS_HASH as u64) << 24) | ((base_leaf.swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_HASH as u64) << 24) | (((base_leaf + 1).swap_bytes() as u64) << 32),
                ];

                let mut ends = [[[0u64; 2]; 35]; 2];
                for c in 0..35u32 {
                    let mut vals =
                        self.hash_f_2way_sha3(adrs0, adrs1, prf_a2, [c, c], [0, 0], [sk_seed; 2]);
                    if let Some((cap_lane, ref mut tbl)) = capture {
                        tbl[c as usize][0] = vals[cap_lane];
                    }
                    for step in 0..15u32 {
                        vals = self.hash_f_2way_sha3(
                            adrs0,
                            adrs1,
                            hash_a2,
                            [c, c],
                            [step, step],
                            vals,
                        );
                        if let Some((cap_lane, ref mut tbl)) = capture {
                            tbl[c as usize][step as usize + 1] = vals[cap_lane];
                        }
                    }
                    ends[0][c as usize] = vals[0];
                    ends[1][c as usize] = vals[1];
                }

                let z = vdupq_n_u64(0);
                let mut st = [z; 25];
                let pk_a2 = [
                    ((ADRS_WOTS_PK as u64) << 24) | ((base_leaf.swap_bytes() as u64) << 32),
                    ((ADRS_WOTS_PK as u64) << 24) | (((base_leaf + 1).swap_bytes() as u64) << 32),
                ];
                st[0] = vdupq_n_u64(self.pk_seed[0]);
                st[1] = vdupq_n_u64(self.pk_seed[1]);
                st[2] = vdupq_n_u64(adrs0);
                st[3] = vdupq_n_u64(adrs1);
                st[4] = pack2(pk_a2[0], pk_a2[1]);
                st[5] = z;

                let mut lane = 6usize;
                for (e0, e1) in ends[0].iter().zip(&ends[1]) {
                    for (&w0, &w1) in e0.iter().zip(e1) {
                        st[lane] = veorq_u64(st[lane], pack2(w0, w1));
                        lane += 1;
                        if lane == 17 {
                            keccak_f1600_2way(&mut st);
                            lane = 0;
                        }
                    }
                }
                st[lane] = veorq_u64(st[lane], vdupq_n_u64(0x1F));
                st[16] = veorq_u64(st[16], vdupq_n_u64(0x8000_0000_0000_0000));
                keccak_f1600_2way(&mut st);

                let (o00, o10) = unpack2(st[0]);
                let (o01, o11) = unpack2(st[1]);
                [[o00, o01], [o10, o11]]
            }
        }

        #[inline(always)]
        pub fn wots_pkgen_1leaf(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> ShakeNode {
            unsafe { self.wots_pkgen_1leaf_sha3(sk_seed, layer, tree, leaf, None) }
        }

        /// Precomputes all 16 WOTS+ chain steps for 1 leaf (`11 * 3-way + 1 * 2-way = 35` chains).
        #[inline(always)]
        pub fn wots_chain_table(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [[ShakeNode; 16]; 35] {
            let mut tbl = [[[0u64; 2]; 16]; 35];
            unsafe {
                self.wots_pkgen_1leaf_sha3(sk_seed, layer, tree, leaf, Some(&mut tbl));
            }
            tbl
        }

        #[target_feature(enable = "sha3")]
        unsafe fn wots_pkgen_1leaf_sha3(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            leaf: u32,
            mut out_table: Option<&mut [[ShakeNode; 16]; 35]>,
        ) -> ShakeNode {
            unsafe {
                let adrs0 = (layer as u64) << 24;
                let adrs1 = tree.swap_bytes();
                let prf_a2 = ((ADRS_WOTS_PRF as u64) << 24) | ((leaf.swap_bytes() as u64) << 32);
                let hash_a2 = ((ADRS_WOTS_HASH as u64) << 24) | ((leaf.swap_bytes() as u64) << 32);
                let mut ends = [[0u64; 2]; 35];

                // 11 batches of 3 = 33 chains (3-way hybrid!)
                for b in 0..11u32 {
                    let c0 = b * 3;
                    let cs = [c0, c0 + 1, c0 + 2];
                    let mut vals = self.hash_f_3way_sha3(
                        adrs0,
                        adrs1,
                        [prf_a2; 3],
                        cs,
                        [0; 3],
                        [sk_seed; 3],
                    );
                    if let Some(ref mut tbl) = out_table {
                        tbl[cs[0] as usize][0] = vals[0];
                        tbl[cs[1] as usize][0] = vals[1];
                        tbl[cs[2] as usize][0] = vals[2];
                    }
                    for step in 0..15u32 {
                        vals = self.hash_f_3way_sha3(
                            adrs0,
                            adrs1,
                            [hash_a2; 3],
                            cs,
                            [step; 3],
                            vals,
                        );
                        if let Some(ref mut tbl) = out_table {
                            tbl[cs[0] as usize][step as usize + 1] = vals[0];
                            tbl[cs[1] as usize][step as usize + 1] = vals[1];
                            tbl[cs[2] as usize][step as usize + 1] = vals[2];
                        }
                    }
                    ends[cs[0] as usize] = vals[0];
                    ends[cs[1] as usize] = vals[1];
                    ends[cs[2] as usize] = vals[2];
                }

                // Final 2 chains (33, 34) via 2-way ARMv8.2 sha3 NEON -> ZERO wasted lanes!
                let cs2 = [33u32, 34u32];
                let mut vals2 = self.hash_f_2way_sha3(
                    adrs0,
                    adrs1,
                    [prf_a2; 2],
                    cs2,
                    [0; 2],
                    [sk_seed; 2],
                );
                if let Some(ref mut tbl) = out_table {
                    tbl[33][0] = vals2[0];
                    tbl[34][0] = vals2[1];
                }
                for step in 0..15u32 {
                    vals2 = self.hash_f_2way_sha3(
                        adrs0,
                        adrs1,
                        [hash_a2; 2],
                        cs2,
                        [step; 2],
                        vals2,
                    );
                    if let Some(ref mut tbl) = out_table {
                        tbl[33][step as usize + 1] = vals2[0];
                        tbl[34][step as usize + 1] = vals2[1];
                    }
                }
                ends[33] = vals2[0];
                ends[34] = vals2[1];

                if out_table.is_some() {
                    return [0, 0];
                }
                self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
            }
        }

        /// LPT 3-way hybrid WOTS+ verification (`wots_pkFromSig`) for SLH-DSA-SHAKE-128{s,f}.
        #[inline(always)]
        pub fn wots_pk_from_sig_fast(
            &self,
            sig: &[ShakeNode; 35],
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> ShakeNode {
            unsafe { self.wots_pk_from_sig_sha3(sig, lens, layer, tree, leaf) }
        }

        #[target_feature(enable = "sha3")]
        unsafe fn wots_pk_from_sig_sha3(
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

                let mut lane_c = [0usize; 3];
                let mut lane_s = [0u8; 3];
                let mut lane_rem = [0u8; 3];
                let mut lane_v = [[0u64; 2]; 3];
                let mut next = 0usize;

                for l in 0..3 {
                    if next < total {
                        let c = order[next] as usize;
                        next += 1;
                        lane_c[l] = c;
                        lane_s[l] = lens[c];
                        lane_rem[l] = 15 - lens[c];
                        lane_v[l] = sig[c];
                    }
                }

                loop {
                    let mut active = 0usize;
                    let mut min_rem = 255u8;
                    let mut active_idx = [0usize; 3];
                    for (l, &rem) in lane_rem.iter().enumerate() {
                        if rem > 0 {
                            active_idx[active] = l;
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
                        let l = active_idx[0];
                        let mut v = lane_v[l];
                        for s in lane_s[l]..lane_s[l] + lane_rem[l] {
                            v = self.hash_f([adrs0, adrs1, hash_a2], lane_c[l] as u32, s as u32, v);
                        }
                        ends[lane_c[l]] = v;
                        break;
                    }
                    if active == 2 {
                        let l0 = active_idx[0];
                        let l1 = active_idx[1];
                        for _ in 0..min_rem {
                            let out = self.hash_f_2way_sha3(
                                adrs0,
                                adrs1,
                                [hash_a2; 2],
                                [lane_c[l0] as u32, lane_c[l1] as u32],
                                [lane_s[l0] as u32, lane_s[l1] as u32],
                                [lane_v[l0], lane_v[l1]],
                            );
                            lane_v[l0] = out[0];
                            lane_v[l1] = out[1];
                            lane_s[l0] += 1;
                            lane_s[l1] += 1;
                        }
                    } else {
                        for _ in 0..min_rem {
                            let out = self.hash_f_3way_sha3(
                                adrs0,
                                adrs1,
                                [hash_a2; 3],
                                [lane_c[0] as u32, lane_c[1] as u32, lane_c[2] as u32],
                                [lane_s[0] as u32, lane_s[1] as u32, lane_s[2] as u32],
                                lane_v,
                            );
                            lane_v = out;
                            lane_s[0] += 1;
                            lane_s[1] += 1;
                            lane_s[2] += 1;
                        }
                    }

                    for l in 0..3 {
                        if lane_rem[l] > 0 {
                            lane_rem[l] -= min_rem;
                            if lane_rem[l] == 0 {
                                ends[lane_c[l]] = lane_v[l];
                                if next < total {
                                    let c = order[next] as usize;
                                    next += 1;
                                    lane_c[l] = c;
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

        /// LPT 3-way hybrid WOTS+ signing (`wots_sign`) for SLH-DSA-SHAKE-128{s,f}.
        #[inline(always)]
        pub fn wots_sign_fast(
            &self,
            sk_seed: ShakeNode,
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [ShakeNode; 35] {
            unsafe { self.wots_sign_sha3(sk_seed, lens, layer, tree, leaf) }
        }

        #[target_feature(enable = "sha3")]
        unsafe fn wots_sign_sha3(
            &self,
            sk_seed: ShakeNode,
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [ShakeNode; 35] {
            unsafe {
                let adrs0 = (layer as u64) << 24;
                let adrs1 = tree.swap_bytes();
                let prf_a2 = ((ADRS_WOTS_PRF as u64) << 24) | ((leaf.swap_bytes() as u64) << 32);
                let hash_a2 = ((ADRS_WOTS_HASH as u64) << 24) | ((leaf.swap_bytes() as u64) << 32);
                let mut sig = [[0u64; 2]; 35];

                for b in 0..11u32 {
                    let c0 = b * 3;
                    let out = self.hash_f_3way_sha3(
                        adrs0,
                        adrs1,
                        [prf_a2; 3],
                        [c0, c0 + 1, c0 + 2],
                        [0; 3],
                        [sk_seed; 3],
                    );
                    sig[c0 as usize] = out[0];
                    sig[c0 as usize + 1] = out[1];
                    sig[c0 as usize + 2] = out[2];
                }
                let out2 = self.hash_f_2way_sha3(adrs0, adrs1, [prf_a2; 2], [33, 34], [0; 2], [sk_seed; 2]);
                sig[33] = out2[0];
                sig[34] = out2[1];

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

                let mut lane_c = [0usize; 3];
                let mut lane_s = [0u8; 3];
                let mut lane_rem = [0u8; 3];
                let mut lane_v = [[0u64; 2]; 3];
                let mut next = 0usize;

                for l in 0..3 {
                    if next < total {
                        let c = order[next] as usize;
                        next += 1;
                        lane_c[l] = c;
                        lane_s[l] = 0;
                        lane_rem[l] = lens[c];
                        lane_v[l] = sig[c];
                    }
                }

                loop {
                    let mut active = 0usize;
                    let mut min_rem = 255u8;
                    let mut active_idx = [0usize; 3];
                    for (l, &rem) in lane_rem.iter().enumerate() {
                        if rem > 0 {
                            active_idx[active] = l;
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
                        let l = active_idx[0];
                        let mut v = lane_v[l];
                        for s in lane_s[l]..lane_s[l] + lane_rem[l] {
                            v = self.hash_f([adrs0, adrs1, hash_a2], lane_c[l] as u32, s as u32, v);
                        }
                        sig[lane_c[l]] = v;
                        break;
                    }
                    if active == 2 {
                        let l0 = active_idx[0];
                        let l1 = active_idx[1];
                        for _ in 0..min_rem {
                            let out = self.hash_f_2way_sha3(
                                adrs0,
                                adrs1,
                                [hash_a2; 2],
                                [lane_c[l0] as u32, lane_c[l1] as u32],
                                [lane_s[l0] as u32, lane_s[l1] as u32],
                                [lane_v[l0], lane_v[l1]],
                            );
                            lane_v[l0] = out[0];
                            lane_v[l1] = out[1];
                            lane_s[l0] += 1;
                            lane_s[l1] += 1;
                        }
                    } else {
                        for _ in 0..min_rem {
                            let out = self.hash_f_3way_sha3(
                                adrs0,
                                adrs1,
                                [hash_a2; 3],
                                [lane_c[0] as u32, lane_c[1] as u32, lane_c[2] as u32],
                                [lane_s[0] as u32, lane_s[1] as u32, lane_s[2] as u32],
                                lane_v,
                            );
                            lane_v = out;
                            lane_s[0] += 1;
                            lane_s[1] += 1;
                            lane_s[2] += 1;
                        }
                    }

                    for l in 0..3 {
                        if lane_rem[l] > 0 {
                            lane_rem[l] -= min_rem;
                            if lane_rem[l] == 0 {
                                sig[lane_c[l]] = lane_v[l];
                                if next < total {
                                    let c = order[next] as usize;
                                    next += 1;
                                    lane_c[l] = c;
                                    lane_s[l] = 0;
                                    lane_rem[l] = lens[c];
                                    lane_v[l] = sig[c];
                                }
                            }
                        }
                    }
                }
                sig
            }
        }

        /// Zero-allocation stack-streaming FORS tree using 3-way hybrid `Keccak-f[1600]`!
        #[inline(always)]
        pub fn fors_tree_stack(
            &self,
            sk_seed: ShakeNode,
            adrs_prf: [u64; 3],
            adrs_tree: [u64; 3],
            height: usize,
            base_idx: u32,
            target_local: u32,
        ) -> (ShakeNode, [ShakeNode; 12], ShakeNode) {
            unsafe {
                self.fors_tree_stack_sha3(sk_seed, adrs_prf, adrs_tree, height, base_idx, target_local)
            }
        }

        /// Zero-allocation in-place XMSS Merkle reduction.
        pub fn xmss_merkle_inplace(
            &self,
            adrs02: [u64; 3],
            hp: usize,
            target_leaf: usize,
            leaves: &mut [ShakeNode],
            auth_out: &mut [ShakeNode],
        ) -> ShakeNode {
            let mut width = leaves.len();
            let mut idx = target_leaf;
            for (h_idx, slot) in auth_out.iter_mut().enumerate().take(hp) {
                *slot = leaves[idx ^ 1];
                let next_len = width >> 1;
                let h = (h_idx + 1) as u32;
                let mut p = 0usize;
                while p + 3 <= next_len {
                    let res = self.hash_h_3way(
                        adrs02,
                        h,
                        [p as u32, (p + 1) as u32, (p + 2) as u32],
                        [leaves[2 * p], leaves[2 * p + 2], leaves[2 * p + 4]],
                        [leaves[2 * p + 1], leaves[2 * p + 3], leaves[2 * p + 5]],
                    );
                    leaves[p..p + 3].copy_from_slice(&res);
                    p += 3;
                }
                while p < next_len {
                    leaves[p] = self.hash_h(adrs02, h, p as u32, leaves[2 * p], leaves[2 * p + 1]);
                    p += 1;
                }
                width = next_len;
                idx >>= 1;
            }
            leaves[0]
        }

        /// Zero-allocation in-place Merkle reduction for a subtree starting at `base_idx`.
        pub fn xmss_merkle_subtree_inplace(
            &self,
            adrs02: [u64; 3],
            height: usize,
            base_idx: u32,
            target_local: Option<usize>,
            leaves: &mut [ShakeNode],
            auth_out: &mut [ShakeNode],
        ) -> ShakeNode {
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

        /// Merge top 3 FORS levels (14 trees x 8 height-9 subroots).
        pub fn fors_merge_top3_14(
            &self,
            adrs_tree: [u64; 3],
            fors_indices: &[u32],
            subroots: &[ShakeNode; 14 * 8],
            auths_out: &mut [ShakeNode],
            roots_out: &mut [ShakeNode],
        ) {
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

        #[target_feature(enable = "sha3")]
        unsafe fn fors_tree_stack_sha3(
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

                let mut stack_node = [[0u64; 2]; 13];
                let mut stack_h = [0usize; 13];
                let mut sp = 0usize;

                // Process 16 leaves per chunk: 5x 3-way + 1x 1-way leaves -> 2x 3-way + 1x 2-way h=1 -> 1x 3-way + 1x 1-way h=2
                let mut l0 = [[0u64; 2]; 16];
                let mut l1 = [[0u64; 2]; 8];
                let mut l2 = [[0u64; 2]; 4];

                let mut base = 0usize;
                while base < num_leaves {
                    for g in 0..5usize {
                        let i0 = base + g * 3;
                        let idx0 = base_idx + i0 as u32;
                        let idxs = [idx0, idx0 + 1, idx0 + 2];
                        let sks = self.hash_f_3way_sha3(
                            adrs_prf[0],
                            adrs_prf[1],
                            [adrs_prf[2]; 3],
                            [0; 3],
                            idxs,
                            [sk_seed; 3],
                        );
                        if target_global >= idx0 && target_global < idx0 + 3 {
                            target_sk = sks[(target_global - idx0) as usize];
                        }
                        let lv = self.hash_f_3way_sha3(
                            adrs_tree[0],
                            adrs_tree[1],
                            [adrs_tree[2]; 3],
                            [0; 3],
                            idxs,
                            sks,
                        );
                        l0[g * 3] = lv[0];
                        l0[g * 3 + 1] = lv[1];
                        l0[g * 3 + 2] = lv[2];
                    }
                    // 16th leaf (index 15 in chunk)
                    {
                        let idx15 = base_idx + (base + 15) as u32;
                        let sk15 = self.hash_f(adrs_prf, 0, idx15, sk_seed);
                        if target_global == idx15 {
                            target_sk = sk15;
                        }
                        l0[15] = self.hash_f(adrs_tree, 0, idx15, sk15);
                    }
                    if (target_u ^ 1) >= base && (target_u ^ 1) < base + 16 {
                        auth[0] = l0[(target_u ^ 1) - base];
                    }

                    // Height 1: 16 -> 8 via 2x 3-way + 1x 2-way!
                    let h1_base = (base_idx + base as u32) >> 1;
                    let r1_a = self.hash_h_3way_sha3(
                        adrs_tree,
                        1,
                        [h1_base, h1_base + 1, h1_base + 2],
                        [l0[0], l0[2], l0[4]],
                        [l0[1], l0[3], l0[5]],
                    );
                    let r1_b = self.hash_h_3way_sha3(
                        adrs_tree,
                        1,
                        [h1_base + 3, h1_base + 4, h1_base + 5],
                        [l0[6], l0[8], l0[10]],
                        [l0[7], l0[9], l0[11]],
                    );
                    let r1_c = self.hash_h_2way_sha3(
                        adrs_tree,
                        1,
                        [h1_base + 6, h1_base + 7],
                        [l0[12], l0[14]],
                        [l0[13], l0[15]],
                    );
                    l1[0] = r1_a[0]; l1[1] = r1_a[1]; l1[2] = r1_a[2];
                    l1[3] = r1_b[0]; l1[4] = r1_b[1]; l1[5] = r1_b[2];
                    l1[6] = r1_c[0]; l1[7] = r1_c[1];

                    let t1_sib = (target_u >> 1) ^ 1;
                    if t1_sib >= (base >> 1) && t1_sib < (base >> 1) + 8 {
                        auth[1] = l1[t1_sib - (base >> 1)];
                    }

                    // Height 2: 8 -> 4 via 2x 2-way
                    let h2_base = (base_idx + base as u32) >> 2;
                    let r2_a = self.hash_h_2way_sha3(
                        adrs_tree,
                        2,
                        [h2_base, h2_base + 1],
                        [l1[0], l1[2]],
                        [l1[1], l1[3]],
                    );
                    let r2_b = self.hash_h_2way_sha3(
                        adrs_tree,
                        2,
                        [h2_base + 2, h2_base + 3],
                        [l1[4], l1[6]],
                        [l1[5], l1[7]],
                    );
                    l2[0] = r2_a[0]; l2[1] = r2_a[1]; l2[2] = r2_b[0]; l2[3] = r2_b[1];
                    let t2_sib = (target_u >> 2) ^ 1;
                    if t2_sib >= (base >> 2) && t2_sib < (base >> 2) + 4 {
                        auth[2] = l2[t2_sib - (base >> 2)];
                    }

                    // Height 3: 4 -> 2 via 1x 2-way!
                    let h3_base = (base_idx + base as u32) >> 3;
                    let r3 = self.hash_h_2way_sha3(
                        adrs_tree,
                        3,
                        [h3_base, h3_base + 1],
                        [l2[0], l2[2]],
                        [l2[1], l2[3]],
                    );
                    let t3_sib = (target_u >> 3) ^ 1;
                    if t3_sib == (base >> 3) {
                        auth[3] = r3[0];
                    } else if t3_sib == (base >> 3) + 1 {
                        auth[3] = r3[1];
                    }

                    // Height 4 + stack merge
                    let h4_idx = (base_idx + base as u32) >> 4;
                    let mut cur = self.hash_h(adrs_tree, 4, h4_idx, r3[0], r3[1]);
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

        /// 3-tree simultaneous FORS verification (`verify_shake`).
        #[inline(always)]
        pub fn fors_verify_3trees_fast(
            &self,
            adrs_tree: [u64; 3],
            height: usize,
            mut idxs: [u32; 3],
            sks: [ShakeNode; 3],
            sig: &[u8],
            base_pos: [usize; 3],
        ) -> [ShakeNode; 3] {
            unsafe {
                let mut nodes = self.hash_f_3way_sha3(
                    adrs_tree[0],
                    adrs_tree[1],
                    [adrs_tree[2]; 3],
                    [0; 3],
                    idxs,
                    sks,
                );
                for h in 1..=height {
                    let mut lefts = [[0u64; 2]; 3];
                    let mut rights = [[0u64; 2]; 3];
                    for l in 0..3 {
                        let a_off = base_pos[l] + h * 16;
                        let auth = bytes_to_shake_node(sig[a_off..a_off + 16].try_into().unwrap());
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
                    nodes = self.hash_h_3way_sha3(adrs_tree, h as u32, idxs, lefts, rights);
                }
                nodes
            }
        }
    }

/// 3-way hybrid (`2x NEON FEAT_SHA3 + 1x scalar GPR`) per-lane `F(PK.seed, ADRS, in)` for distinct keys:
/// peeled sparse Round 0 (16 zero lanes) + truncated Round 23 (computes only lanes 0..2).
#[target_feature(enable = "sha3")]
#[inline]
unsafe fn hash_f_3way_perlane_sha3(
    pk0: [u64; 3],
    pk1: [u64; 3],
    ad0: u64,
    ad1: [u64; 3],
    ad2: [u64; 3],
    ad3: [u64; 3],
    inp: [ShakeNode; 3],
) -> [ShakeNode; 3] {
    unsafe {
        let rc_ptr = KECCAK_RC.as_ptr();
        let z = vdupq_n_u64(0);
        let pk0_v = pack2(pk0[0], pk0[1]);
        let pk1_v = pack2(pk1[0], pk1[1]);
        let ad0_v = vdupq_n_u64(ad0);
        let ad1_v = pack2(ad1[0], ad1[1]);
        let ad2_v = pack2(ad2[0], ad2[1]);
        let ad3_v = pack2(ad3[0], ad3[1]);
        let in0_v = pack2(inp[0][0], inp[1][0]);
        let in1_v = pack2(inp[0][1], inp[1][1]);
        let k1f_v = vdupq_n_u64(0x1F);
        let k80_v = vdupq_n_u64(0x8000_0000_0000_0000);

        macro_rules! chi_neon {
            ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                let t0 = bcax($r0, $r2, $r1);
                let t1 = bcax($r1, $r3, $r2);
                $r2 = bcax($r2, $r4, $r3);
                $r3 = bcax($r3, $r0, $r4);
                $r4 = bcax($r4, $r1, $r0);
                $r0 = t0;
                $r1 = t1;
            }};
        }
        macro_rules! chi_sc {
            ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $r4:ident) => {{
                let t0 = $r0 ^ ((!$r1) & $r2);
                let t1 = $r1 ^ ((!$r2) & $r3);
                $r2 ^= (!$r3) & $r4;
                $r3 ^= (!$r4) & $r0;
                $r4 ^= (!$r0) & $r1;
                $r0 = t0;
                $r1 = t1;
            }};
        }

        // Peeled Round 0 (16 zero lanes: a9..15 = 0, a17..24 = 0)
        let c0 = veorq_u64(pk0_v, ad3_v);
        let c1 = eor3(pk1_v, in0_v, k80_v);
        let c2 = veorq_u64(ad0_v, in1_v);
        let c3 = veorq_u64(ad1_v, k1f_v);
        let c4 = ad2_v;
        let d0 = rax1(c4, c1);
        let d1 = rax1(c0, c2);
        let d2 = rax1(c1, c3);
        let d3 = rax1(c2, c4);
        let d4 = rax1(c3, c0);

        let sc0 = pk0[2] ^ ad3[2];
        let sc1 = pk1[2] ^ inp[2][0] ^ 0x8000_0000_0000_0000;
        let sc2 = ad0 ^ inp[2][1];
        let sc3 = ad1[2] ^ 0x1F;
        let sc4 = ad2[2];
        let sd0 = sc4 ^ sc1.rotate_left(1);
        let sd1 = sc0 ^ sc2.rotate_left(1);
        let sd2 = sc1 ^ sc3.rotate_left(1);
        let sd3 = sc2 ^ sc4.rotate_left(1);
        let sd4 = sc3 ^ sc0.rotate_left(1);

        let mut a0  = veorq_u64(pk0_v, d0);
        let mut a1  = xar::<20>(in0_v, d1);
        let mut a2  = xar::<21>(z, d2);
        let mut a3  = xar::<43>(z, d3);
        let mut a4  = xar::<50>(z, d4);
        let mut a5  = xar::<36>(ad1_v, d3);
        let mut a6  = xar::<44>(z, d4);
        let mut a7  = xar::<61>(z, d0);
        let mut a8  = xar::<19>(k80_v, d1);
        let mut a9  = xar::<3>(z, d2);
        let mut a10 = xar::<63>(pk1_v, d1);
        let mut a11 = xar::<58>(in1_v, d2);
        let mut a12 = xar::<39>(z, d3);
        let mut a13 = xar::<56>(z, d4);
        let mut a14 = xar::<46>(z, d0);
        let mut a15 = xar::<37>(ad2_v, d4);
        let mut a16 = xar::<28>(ad3_v, d0);
        let mut a17 = xar::<54>(z, d1);
        let mut a18 = xar::<49>(z, d2);
        let mut a19 = xar::<8>(z, d3);
        let mut a20 = xar::<2>(ad0_v, d2);
        let mut a21 = xar::<9>(k1f_v, d3);
        let mut a22 = xar::<25>(z, d4);
        let mut a23 = xar::<23>(z, d0);
        let mut a24 = xar::<62>(z, d1);

        let mut s0  = pk0[2] ^ sd0;
        let mut s1  = (inp[2][0] ^ sd1).rotate_left(44);
        let mut s2  = sd2.rotate_left(43);
        let mut s3  = sd3.rotate_left(21);
        let mut s4  = sd4.rotate_left(14);
        let mut s5  = (ad1[2] ^ sd3).rotate_left(28);
        let mut s6  = sd4.rotate_left(20);
        let mut s7  = sd0.rotate_left(3);
        let mut s8  = (0x8000_0000_0000_0000u64 ^ sd1).rotate_left(45);
        let mut s9  = sd2.rotate_left(61);
        let mut s10 = (pk1[2] ^ sd1).rotate_left(1);
        let mut s11 = (inp[2][1] ^ sd2).rotate_left(6);
        let mut s12 = sd3.rotate_left(25);
        let mut s13 = sd4.rotate_left(8);
        let mut s14 = sd0.rotate_left(18);
        let mut s15 = (ad2[2] ^ sd4).rotate_left(27);
        let mut s16 = (ad3[2] ^ sd0).rotate_left(36);
        let mut s17 = sd1.rotate_left(10);
        let mut s18 = sd2.rotate_left(15);
        let mut s19 = sd3.rotate_left(56);
        let mut s20 = (ad0 ^ sd2).rotate_left(62);
        let mut s21 = (0x1Fu64 ^ sd3).rotate_left(55);
        let mut s22 = sd4.rotate_left(39);
        let mut s23 = sd0.rotate_left(41);
        let mut s24 = sd1.rotate_left(2);

        chi_neon!(a0, a1, a2, a3, a4);
        a0 = veorq_u64(a0, vld1q_dup_u64(rc_ptr));
        chi_neon!(a5, a6, a7, a8, a9);
        chi_neon!(a10, a11, a12, a13, a14);
        chi_neon!(a15, a16, a17, a18, a19);
        chi_neon!(a20, a21, a22, a23, a24);

        chi_sc!(s0, s1, s2, s3, s4);
        s0 ^= *rc_ptr;
        chi_sc!(s5, s6, s7, s8, s9);
        chi_sc!(s10, s11, s12, s13, s14);
        chi_sc!(s15, s16, s17, s18, s19);
        chi_sc!(s20, s21, s22, s23, s24);

        // Rounds 1..22
        for round in 1..23usize {
            let c0 = eor3(a0, a5, eor3(a10, a15, a20));
            let c1 = eor3(a1, a6, eor3(a11, a16, a21));
            let c2 = eor3(a2, a7, eor3(a12, a17, a22));
            let c3 = eor3(a3, a8, eor3(a13, a18, a23));
            let c4 = eor3(a4, a9, eor3(a14, a19, a24));

            let sc0 = s0 ^ s5 ^ s10 ^ s15 ^ s20;
            let sc1 = s1 ^ s6 ^ s11 ^ s16 ^ s21;
            let sc2 = s2 ^ s7 ^ s12 ^ s17 ^ s22;
            let sc3 = s3 ^ s8 ^ s13 ^ s18 ^ s23;
            let sc4 = s4 ^ s9 ^ s14 ^ s19 ^ s24;
            let sd0 = sc4 ^ sc1.rotate_left(1);
            let sd1 = sc0 ^ sc2.rotate_left(1);
            let sd2 = sc1 ^ sc3.rotate_left(1);
            let sd3 = sc2 ^ sc4.rotate_left(1);
            let sd4 = sc3 ^ sc0.rotate_left(1);

            let d0 = rax1(c4, c1);
            let d1 = rax1(c0, c2);
            let d2 = rax1(c1, c3);
            let d3 = rax1(c2, c4);
            let d4 = rax1(c3, c0);

            a0 = veorq_u64(a0, d0);
            let t = a1;
            a1  = xar::<20>(a6, d1);
            a6  = xar::<44>(a9, d4);
            a9  = xar::<3>(a22, d2);
            a22 = xar::<25>(a14, d4);
            a14 = xar::<46>(a20, d0);
            a20 = xar::<2>(a2, d2);
            a2  = xar::<21>(a12, d2);
            a12 = xar::<39>(a13, d3);
            a13 = xar::<56>(a19, d4);
            a19 = xar::<8>(a23, d3);
            a23 = xar::<23>(a15, d0);
            a15 = xar::<37>(a4, d4);
            a4  = xar::<50>(a24, d4);
            a24 = xar::<62>(a21, d1);
            a21 = xar::<9>(a8, d3);
            a8  = xar::<19>(a16, d1);
            a16 = xar::<28>(a5, d0);
            a5  = xar::<36>(a3, d3);
            a3  = xar::<43>(a18, d3);
            a18 = xar::<49>(a17, d2);
            a17 = xar::<54>(a11, d1);
            a11 = xar::<58>(a7, d2);
            a7  = xar::<61>(a10, d0);
            a10 = xar::<63>(t, d1);

            s0 ^= sd0;
            let st_t = s1;
            s1  = (s6  ^ sd1).rotate_left(44);
            s6  = (s9  ^ sd4).rotate_left(20);
            s9  = (s22 ^ sd2).rotate_left(61);
            s22 = (s14 ^ sd4).rotate_left(39);
            s14 = (s20 ^ sd0).rotate_left(18);
            s20 = (s2  ^ sd2).rotate_left(62);
            s2  = (s12 ^ sd2).rotate_left(43);
            s12 = (s13 ^ sd3).rotate_left(25);
            s13 = (s19 ^ sd4).rotate_left(8);
            s19 = (s23 ^ sd3).rotate_left(56);
            s23 = (s15 ^ sd0).rotate_left(41);
            s15 = (s4  ^ sd4).rotate_left(27);
            s4  = (s24 ^ sd4).rotate_left(14);
            s24 = (s21 ^ sd1).rotate_left(2);
            s21 = (s8  ^ sd3).rotate_left(55);
            s8  = (s16 ^ sd1).rotate_left(45);
            s16 = (s5  ^ sd0).rotate_left(36);
            s5  = (s3  ^ sd3).rotate_left(28);
            s3  = (s18 ^ sd3).rotate_left(21);
            s18 = (s17 ^ sd2).rotate_left(15);
            s17 = (s11 ^ sd1).rotate_left(10);
            s11 = (s7  ^ sd2).rotate_left(6);
            s7  = (s10 ^ sd0).rotate_left(3);
            s10 = (st_t ^ sd1).rotate_left(1);

            chi_neon!(a0, a1, a2, a3, a4);
            a0 = veorq_u64(a0, vld1q_dup_u64(rc_ptr.add(round)));
            chi_neon!(a5, a6, a7, a8, a9);
            chi_neon!(a10, a11, a12, a13, a14);
            chi_neon!(a15, a16, a17, a18, a19);
            chi_neon!(a20, a21, a22, a23, a24);

            chi_sc!(s0, s1, s2, s3, s4);
            s0 ^= *rc_ptr.add(round);
            chi_sc!(s5, s6, s7, s8, s9);
            chi_sc!(s10, s11, s12, s13, s14);
            chi_sc!(s15, s16, s17, s18, s19);
            chi_sc!(s20, s21, s22, s23, s24);
        }

        // Truncated Round 23: ONLY lanes 0 and 1!
        let c0 = eor3(a0, a5, eor3(a10, a15, a20));
        let c1 = eor3(a1, a6, eor3(a11, a16, a21));
        let c2 = eor3(a2, a7, eor3(a12, a17, a22));
        let c3 = eor3(a3, a8, eor3(a13, a18, a23));
        let c4 = eor3(a4, a9, eor3(a14, a19, a24));
        let d0 = rax1(c4, c1);
        let d1 = rax1(c0, c2);
        let d2 = rax1(c1, c3);
        let d3 = rax1(c2, c4);
        let b0 = veorq_u64(a0, d0);
        let b1 = xar::<20>(a6, d1);
        let b2 = xar::<21>(a12, d2);
        let b3 = xar::<43>(a18, d3);
        let out0 = veorq_u64(bcax(b0, b2, b1), vld1q_dup_u64(rc_ptr.add(23)));
        let out1 = bcax(b1, b3, b2);

        let sc0 = s0 ^ s5 ^ s10 ^ s15 ^ s20;
        let sc1 = s1 ^ s6 ^ s11 ^ s16 ^ s21;
        let sc2 = s2 ^ s7 ^ s12 ^ s17 ^ s22;
        let sc3 = s3 ^ s8 ^ s13 ^ s18 ^ s23;
        let sc4 = s4 ^ s9 ^ s14 ^ s19 ^ s24;
        let sd0 = sc4 ^ sc1.rotate_left(1);
        let sd1 = sc0 ^ sc2.rotate_left(1);
        let sd2 = sc1 ^ sc3.rotate_left(1);
        let sd3 = sc2 ^ sc4.rotate_left(1);
        let sb0 = s0 ^ sd0;
        let sb1 = (s6 ^ sd1).rotate_left(44);
        let sb2 = (s12 ^ sd2).rotate_left(43);
        let sb3 = (s18 ^ sd3).rotate_left(21);
        let sout0 = (sb0 ^ ((!sb1) & sb2)) ^ *rc_ptr.add(23);
        let sout1 = sb1 ^ ((!sb2) & sb3);

        let (o00, o10) = unpack2(out0);
        let (o01, o11) = unpack2(out1);
        [[o00, o01], [o10, o11], [sout0, sout1]]
    }
}

/// 3-way hybrid (`2x NEON FEAT_SHA3 + 1x scalar GPR`) per-lane `H(PK.seed, ADRS, L, R)` for distinct keys.
#[target_feature(enable = "sha3")]
#[inline]
unsafe fn hash_h_3way_perlane_sha3(
    pk: [[u64; 3]; 2],
    ad0: u64,
    ad1: [u64; 3],
    ad2: [u64; 3],
    ad3: [u64; 3],
    left: [ShakeNode; 3],
    right: [ShakeNode; 3],
) -> [ShakeNode; 3] {
    let pk0 = pk[0];
    let pk1 = pk[1];
    unsafe {
        let z = vdupq_n_u64(0);
        let mut st = [z; 25];
        st[0] = pack2(pk0[0], pk0[1]);
        st[1] = pack2(pk1[0], pk1[1]);
        st[2] = vdupq_n_u64(ad0);
        st[3] = pack2(ad1[0], ad1[1]);
        st[4] = pack2(ad2[0], ad2[1]);
        st[5] = pack2(ad3[0], ad3[1]);
        st[6] = pack2(left[0][0], left[1][0]);
        st[7] = pack2(left[0][1], left[1][1]);
        st[8] = pack2(right[0][0], right[1][0]);
        st[9] = pack2(right[0][1], right[1][1]);
        st[10] = vdupq_n_u64(0x1F);
        st[16] = vdupq_n_u64(0x8000_0000_0000_0000);

        let mut sc = [0u64; 25];
        sc[0] = pk0[2];
        sc[1] = pk1[2];
        sc[2] = ad0;
        sc[3] = ad1[2];
        sc[4] = ad2[2];
        sc[5] = ad3[2];
        sc[6] = left[2][0];
        sc[7] = left[2][1];
        sc[8] = right[2][0];
        sc[9] = right[2][1];
        sc[10] = 0x1F;
        sc[16] = 0x8000_0000_0000_0000;

        keccak_f1600_3way_hybrid(&mut st, &mut sc);
        let (o00, o10) = unpack2(st[0]);
        let (o01, o11) = unpack2(st[1]);
        [[o00, o01], [o10, o11], [sc[0], sc[1]]]
    }
}

/// Cross-signature 3-way hybrid (`2x NEON FEAT_SHA3 + 1x scalar GPR`) distinct-key FIPS 205
/// `SLH-DSA-SHAKE` verifier: lockstep FORS / `T_k` / `T_35` / XMSS + pooled 105-chain LPT WOTS+.
#[target_feature(enable = "sha3")]
pub(crate) unsafe fn verify_3sigs_sha3<P: crate::params::Sha2Cat1Params>(
    items: &[crate::params::VerifyItem<'_>; 3],
) -> [bool; 3] {
    use crate::keccak::shake_node_to_bytes;
    use crate::params::{ADRS_FORS_ROOTS, ADRS_FORS_TREE, ADRS_TREE, N};
    use crate::slh_shake::{h_msg_shake, parse_digest_shake_stack, wots_lengths_shake};

    unsafe {
        let mut pk0 = [0u64; 3];
        let mut pk1 = [0u64; 3];
        let mut pk_roots = [[0u8; 16]; 3];
        let mut idx_trees = [0u64; 3];
        let mut idx_leaves = [0u32; 3];
        let mut fors_indices = [[0u32; 33]; 3];
        let mut layers = [[(0u64, 0u32); 22]; 3];

        for l in 0..3usize {
            let (pk, ctx_bytes, msg, sig) = items[l];
            let mut pk_seed_b = [0u8; N];
            pk_seed_b.copy_from_slice(&pk[..16]);
            pk_roots[l].copy_from_slice(&pk[16..32]);
            let pkn = bytes_to_shake_node(&pk_seed_b);
            pk0[l] = pkn[0];
            pk1[l] = pkn[1];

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

        // 1. Lockstep 3-signature FORS walk across all K trees
        let mut f_a1 = [0u64; 3];
        let mut f_a2 = [0u64; 3];
        let mut fpk_a2 = [0u64; 3];
        for l in 0..3usize {
            f_a1[l] = idx_trees[l].swap_bytes();
            let il_sw = (idx_leaves[l].swap_bytes() as u64) << 32;
            f_a2[l] = ((ADRS_FORS_TREE as u64) << 24) | il_sw;
            fpk_a2[l] = ((ADRS_FORS_ROOTS as u64) << 24) | il_sw;
        }

        let mut fors_roots = [[[0u64; 2]; 33]; 3];
        let tree_stride = (1 + P::A) * N;
        for t in 0..P::K {
            let base_off = N + t * tree_stride;
            let mut sk_arr = [[0u64; 2]; 3];
            let mut tidx = [0u32; 3];
            let mut a3_arr = [0u64; 3];
            for l in 0..3usize {
                let sig = items[l].3;
                sk_arr[l] = bytes_to_shake_node(sig[base_off..base_off + N].try_into().unwrap());
                tidx[l] = ((t as u32) << P::A) + fors_indices[l][t];
                a3_arr[l] = (tidx[l].swap_bytes() as u64) << 32;
            }
            let mut nodes = hash_f_3way_perlane_sha3(pk0, pk1, 0, f_a1, f_a2, a3_arr, sk_arr);
            for h in 1..=P::A {
                let h_sw = (h as u32).swap_bytes() as u64;
                let off = base_off + h * N;
                let mut lefts = [[0u64; 2]; 3];
                let mut rights = [[0u64; 2]; 3];
                for l in 0..3usize {
                    let sig = items[l].3;
                    let auth = bytes_to_shake_node(sig[off..off + N].try_into().unwrap());
                    let is_right = (tidx[l] & 1) == 1;
                    tidx[l] >>= 1;
                    a3_arr[l] = h_sw | ((tidx[l].swap_bytes() as u64) << 32);
                    if is_right {
                        lefts[l] = auth;
                        rights[l] = nodes[l];
                    } else {
                        lefts[l] = nodes[l];
                        rights[l] = auth;
                    }
                }
                nodes = hash_h_3way_perlane_sha3([pk0, pk1], 0, f_a1, f_a2, a3_arr, lefts, rights);
            }
            for l in 0..3usize {
                fors_roots[l][t] = nodes[l];
            }
        }

        // 2. Lockstep 3-signature T_k (FORS roots compression)
        let z = vdupq_n_u64(0);
        let mut st = [z; 25];
        let mut sc = [0u64; 25];
        st[0] = pack2(pk0[0], pk0[1]);
        st[1] = pack2(pk1[0], pk1[1]);
        st[3] = pack2(f_a1[0], f_a1[1]);
        st[4] = pack2(fpk_a2[0], fpk_a2[1]);
        sc[0] = pk0[2];
        sc[1] = pk1[2];
        sc[3] = f_a1[2];
        sc[4] = fpk_a2[2];

        let mut lane = 6usize;
        let mut t = 0usize;
        while t < P::K {
            for w in [0usize, 1] {
                st[lane] = veorq_u64(st[lane], pack2(fors_roots[0][t][w], fors_roots[1][t][w]));
                sc[lane] ^= fors_roots[2][t][w];
                lane += 1;
                if lane == 17 {
                    keccak_f1600_3way_hybrid(&mut st, &mut sc);
                    lane = 0;
                }
            }
            t += 1;
        }
        st[lane] = veorq_u64(st[lane], vdupq_n_u64(0x1F));
        st[16] = veorq_u64(st[16], vdupq_n_u64(0x8000_0000_0000_0000));
        sc[lane] ^= 0x1F;
        sc[16] ^= 0x8000_0000_0000_0000;
        keccak_f1600_3way_hybrid(&mut st, &mut sc);
        let (c00, c10) = unpack2(st[0]);
        let (c01, c11) = unpack2(st[1]);
        let mut cur_nodes: [ShakeNode; 3] = [[c00, c01], [c10, c11], [sc[0], sc[1]]];

        // 3. Layer-by-layer hypertree walk: pooled 105-chain LPT WOTS+ -> lockstep T_35 -> lockstep XMSS!
        let fors_bytes = N + P::K * tree_stride;
        let layer_stride = (35 + P::HP) * N;
        let mut ends_arr = [[[0u64; 2]; 35]; 3];
        let mut c_owner = [0u8; 105];
        let mut c_chain = [0u8; 105];
        let mut c_step = [0u8; 105];
        let mut c_rem = [0u8; 105];

        let mut j = 0usize;
        while j < P::D {
            let layer = j as u8;
            let a0_val = (layer as u64) << 24;
            let layer_off = fors_bytes + j * layer_stride;

            let mut l_a1 = [0u64; 3];
            let mut l_hash_a2 = [0u64; 3];
            let mut l_pk_a2 = [0u64; 3];
            let mut l_tree_a2 = [0u64; 3];
            let mut all_lens = [[0u8; 35]; 3];

            for l in 0..3usize {
                let (tree_j, leaf_j) = layers[l][j];
                l_a1[l] = tree_j.swap_bytes();
                let lf_sw = (leaf_j.swap_bytes() as u64) << 32;
                l_hash_a2[l] = ((ADRS_WOTS_HASH as u64) << 24) | lf_sw;
                l_pk_a2[l] = ((ADRS_WOTS_PK as u64) << 24) | lf_sw;
                l_tree_a2[l] = (ADRS_TREE as u64) << 24;
                all_lens[l] = wots_lengths_shake(cur_nodes[l]);
                let sig = items[l].3;
                for (c, dst) in ends_arr[l].iter_mut().enumerate() {
                    let off = layer_off + c * N;
                    *dst = bytes_to_shake_node(sig[off..off + N].try_into().unwrap());
                }
            }

            // Sort all active chains (up to 105) descending by remaining steps (LPT) for 3-way refill!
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

            let mut lane_o = [0usize; 3];
            let mut lane_c = [0usize; 3];
            let mut lane_s = [0u8; 3];
            let mut lane_r = [0u8; 3];
            let mut lane_v = [[0u64; 2]; 3];
            let mut next = 0usize;
            for slot in 0..3usize {
                if next < total {
                    let o = c_owner[next] as usize;
                    let c = c_chain[next] as usize;
                    lane_o[slot] = o;
                    lane_c[slot] = c;
                    lane_s[slot] = c_step[next];
                    lane_r[slot] = c_rem[next];
                    lane_v[slot] = ends_arr[o][c];
                    next += 1;
                }
            }

            while lane_r[0] > 0 || lane_r[1] > 0 || lane_r[2] > 0 {
                let mut min_r = 255u8;
                for &r in &lane_r {
                    if r > 0 && r < min_r {
                        min_r = r;
                    }
                }
                let p0 = [pk0[lane_o[0]], pk0[lane_o[1]], pk0[lane_o[2]]];
                let p1 = [pk1[lane_o[0]], pk1[lane_o[1]], pk1[lane_o[2]]];
                let a1 = [l_a1[lane_o[0]], l_a1[lane_o[1]], l_a1[lane_o[2]]];
                let a2 = [l_hash_a2[lane_o[0]], l_hash_a2[lane_o[1]], l_hash_a2[lane_o[2]]];
                let c_lo = [
                    (lane_c[0] as u32).swap_bytes() as u64,
                    (lane_c[1] as u32).swap_bytes() as u64,
                    (lane_c[2] as u32).swap_bytes() as u64,
                ];
                for _ in 0..min_r {
                    let a3 = [
                        c_lo[0] | (((lane_s[0] as u32).swap_bytes() as u64) << 32),
                        c_lo[1] | (((lane_s[1] as u32).swap_bytes() as u64) << 32),
                        c_lo[2] | (((lane_s[2] as u32).swap_bytes() as u64) << 32),
                    ];
                    lane_v = hash_f_3way_perlane_sha3(p0, p1, a0_val, a1, a2, a3, lane_v);
                    lane_s[0] += 1;
                    lane_s[1] += 1;
                    lane_s[2] += 1;
                }
                for slot in 0..3usize {
                    if lane_r[slot] > 0 {
                        lane_r[slot] -= min_r;
                        if lane_r[slot] == 0 {
                            ends_arr[lane_o[slot]][lane_c[slot]] = lane_v[slot];
                            if next < total {
                                let o = c_owner[next] as usize;
                                let c = c_chain[next] as usize;
                                lane_o[slot] = o;
                                lane_c[slot] = c;
                                lane_s[slot] = c_step[next];
                                lane_r[slot] = c_rem[next];
                                lane_v[slot] = ends_arr[o][c];
                                next += 1;
                            }
                        }
                    }
                }
            }

            // Lockstep 3-signature T_35 (WOTS_PK, 5 blocks!)
            st = [z; 25];
            sc = [0u64; 25];
            st[0] = pack2(pk0[0], pk0[1]);
            st[1] = pack2(pk1[0], pk1[1]);
            st[2] = vdupq_n_u64(a0_val);
            st[3] = pack2(l_a1[0], l_a1[1]);
            st[4] = pack2(l_pk_a2[0], l_pk_a2[1]);
            sc[0] = pk0[2];
            sc[1] = pk1[2];
            sc[2] = a0_val;
            sc[3] = l_a1[2];
            sc[4] = l_pk_a2[2];
            let mut lane = 6usize;
            let mut c = 0usize;
            while c < 35usize {
                for w in [0usize, 1] {
                    st[lane] = veorq_u64(st[lane], pack2(ends_arr[0][c][w], ends_arr[1][c][w]));
                    sc[lane] ^= ends_arr[2][c][w];
                    lane += 1;
                    if lane == 17 {
                        keccak_f1600_3way_hybrid(&mut st, &mut sc);
                        lane = 0;
                    }
                }
                c += 1;
            }
            st[lane] = veorq_u64(st[lane], vdupq_n_u64(0x1F));
            st[16] = veorq_u64(st[16], vdupq_n_u64(0x8000_0000_0000_0000));
            sc[lane] ^= 0x1F;
            sc[16] ^= 0x8000_0000_0000_0000;
            keccak_f1600_3way_hybrid(&mut st, &mut sc);
            let (n00, n10) = unpack2(st[0]);
            let (n01, n11) = unpack2(st[1]);
            let mut x_nodes: [ShakeNode; 3] = [[n00, n01], [n10, n11], [sc[0], sc[1]]];

            // Lockstep 3-signature XMSS auth path climb (HP levels!)
            let mut tree_idx = [layers[0][j].1, layers[1][j].1, layers[2][j].1];
            let auth_base = layer_off + 35 * N;
            for h in 1..=P::HP {
                let h_sw = (h as u32).swap_bytes() as u64;
                let off = auth_base + (h - 1) * N;
                let mut lefts = [[0u64; 2]; 3];
                let mut rights = [[0u64; 2]; 3];
                let mut a3_arr = [0u64; 3];
                for l in 0..3usize {
                    let sig = items[l].3;
                    let auth = bytes_to_shake_node(sig[off..off + N].try_into().unwrap());
                    let is_right = (tree_idx[l] & 1) == 1;
                    tree_idx[l] >>= 1;
                    a3_arr[l] = h_sw | ((tree_idx[l].swap_bytes() as u64) << 32);
                    if is_right {
                        lefts[l] = auth;
                        rights[l] = x_nodes[l];
                    } else {
                        lefts[l] = x_nodes[l];
                        rights[l] = auth;
                    }
                }
                x_nodes = hash_h_3way_perlane_sha3([pk0, pk1], a0_val, l_a1, l_tree_a2, a3_arr, lefts, rights);
            }
            cur_nodes = x_nodes;
            j += 1;
        }

        [
            shake_node_to_bytes(cur_nodes[0]) == pk_roots[0],
            shake_node_to_bytes(cur_nodes[1]) == pk_roots[1],
            shake_node_to_bytes(cur_nodes[2]) == pk_roots[2],
        ]
    }
}
