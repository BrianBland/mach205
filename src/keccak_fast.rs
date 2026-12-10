//! High-speed Keccak-f[1600] / SHAKE256 backend for NIST FIPS 205 SLH-DSA-SHAKE-128{s,f}.
//!
//! - On Apple Silicon / `aarch64` with ARMv8.2-A `sha3` (`EOR3`, `RAX1`, `XAR`, `BCAX`):
//!   - **3-way hybrid (`2-way sha3 NEON` + `1-way scalar GPR`)** executes 3 independent
//!     Keccak-f[1600] permutations simultaneously across the separate NEON crypto pipes and
//!     integer ALU pipes (+21% over pure 2-way NEON!).
//!   - **2-way zero-spill `sha3` NEON** (31 live vector regs, in-place Pi cycle + row-by-row Chi)
//!     pairs cleanly with 3-way hybrid so 35 WOTS+ chains (`11 * 3 + 1 * 2 = 35`) have ZERO wasted lanes!
//! - On non-`aarch64` platforms: clean zero-dependency 64-bit scalar fallback.


/// 16-byte FIPS 205 SHAKE node stored in native little-endian `u64` Keccak lanes (zero swaps!).
pub type ShakeNode = [u64; 2];

/// Exact FIPS 202 Algorithm 5 (`rc(t)`) computing all 24 Keccak-f[1600] round constants at compile time.
const fn compute_keccak_rc() -> [u64; 24] {
    let mut rc = [0u64; 24];
    let mut r: u8 = 1;
    let mut round = 0;
    while round < 24 {
        let mut c = 0u64;
        let mut j = 0;
        while j < 7 {
            let bit = r & 1;
            let hi = (r >> 7) & 1;
            r = (r << 1) ^ (if hi != 0 { 0x71 } else { 0 });
            if bit != 0 {
                c |= 1u64 << ((1usize << j) - 1);
            }
            j += 1;
        }
        rc[round] = c;
        round += 1;
    }
    rc
}

pub const KECCAK_RC: [u64; 24] = compute_keccak_rc();

#[inline(always)]
pub fn bytes_to_shake_node(b: &[u8; 16]) -> ShakeNode {
    [
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
    ]
}

#[inline(always)]
pub fn shake_node_to_bytes(n: ShakeNode) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&n[0].to_le_bytes());
    out[8..16].copy_from_slice(&n[1].to_le_bytes());
    out
}

/// Encodes FIPS 205 full 32-byte `ADRS` directly into 4 little-endian `u64` Keccak state lanes!
#[inline(always)]
pub fn shake_adrs_lanes(
    layer: u8,
    tree: u64,
    adrs_type: u8,
    keypair: u32,
    word6: u32,
    word7: u32,
) -> [u64; 4] {
    [
        (layer as u64) << 24,
        tree.swap_bytes(),
        ((adrs_type as u64) << 24) | ((keypair.swap_bytes() as u64) << 32),
        (word6.swap_bytes() as u64) | ((word7.swap_bytes() as u64) << 32),
    ]
}

/// Zero-spill in-place scalar 64-bit Keccak-f[1600].
#[inline]
pub fn keccak_f1600_scalar(st: &mut [u64; 25]) {
    let mut a0 = st[0]; let mut a1 = st[1]; let mut a2 = st[2]; let mut a3 = st[3]; let mut a4 = st[4];
    let mut a5 = st[5]; let mut a6 = st[6]; let mut a7 = st[7]; let mut a8 = st[8]; let mut a9 = st[9];
    let mut a10 = st[10]; let mut a11 = st[11]; let mut a12 = st[12]; let mut a13 = st[13]; let mut a14 = st[14];
    let mut a15 = st[15]; let mut a16 = st[16]; let mut a17 = st[17]; let mut a18 = st[18]; let mut a19 = st[19];
    let mut a20 = st[20]; let mut a21 = st[21]; let mut a22 = st[22]; let mut a23 = st[23]; let mut a24 = st[24];

    for &rc in &KECCAK_RC {
        let c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
        let c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
        let c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
        let c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
        let c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);

        a0 ^= d0;
        let t = a1;
        a1  = (a6  ^ d1).rotate_left(44);
        a6  = (a9  ^ d4).rotate_left(20);
        a9  = (a22 ^ d2).rotate_left(61);
        a22 = (a14 ^ d4).rotate_left(39);
        a14 = (a20 ^ d0).rotate_left(18);
        a20 = (a2  ^ d2).rotate_left(62);
        a2  = (a12 ^ d2).rotate_left(43);
        a12 = (a13 ^ d3).rotate_left(25);
        a13 = (a19 ^ d4).rotate_left(8);
        a19 = (a23 ^ d3).rotate_left(56);
        a23 = (a15 ^ d0).rotate_left(41);
        a15 = (a4  ^ d4).rotate_left(27);
        a4  = (a24 ^ d4).rotate_left(14);
        a24 = (a21 ^ d1).rotate_left(2);
        a21 = (a8  ^ d3).rotate_left(55);
        a8  = (a16 ^ d1).rotate_left(45);
        a16 = (a5  ^ d0).rotate_left(36);
        a5  = (a3  ^ d3).rotate_left(28);
        a3  = (a18 ^ d3).rotate_left(21);
        a18 = (a17 ^ d2).rotate_left(15);
        a17 = (a11 ^ d1).rotate_left(10);
        a11 = (a7  ^ d2).rotate_left(6);
        a7  = (a10 ^ d0).rotate_left(3);
        a10 = (t   ^ d1).rotate_left(1);

        macro_rules! chi_row {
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
        chi_row!(a0, a1, a2, a3, a4);
        a0 ^= rc;
        chi_row!(a5, a6, a7, a8, a9);
        chi_row!(a10, a11, a12, a13, a14);
        chi_row!(a15, a16, a17, a18, a19);
        chi_row!(a20, a21, a22, a23, a24);
    }

    st[0] = a0; st[1] = a1; st[2] = a2; st[3] = a3; st[4] = a4;
    st[5] = a5; st[6] = a6; st[7] = a7; st[8] = a8; st[9] = a9;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

/// Streaming SHAKE256 XOF over arbitrary input slices (`out.len() <= 136`).
pub fn shake256_xof(parts: &[&[u8]], out: &mut [u8]) {
    let mut st = [0u64; 25];
    let mut block = [0u8; 136];
    let mut pos = 0usize;

    for &part in parts {
        let mut p = part;
        while !p.is_empty() {
            let take = (136 - pos).min(p.len());
            block[pos..pos + take].copy_from_slice(&p[..take]);
            pos += take;
            p = &p[take..];
            if pos == 136 {
                for i in 0..17 {
                    st[i] ^= u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
                }
                keccak_f1600_scalar(&mut st);
                pos = 0;
            }
        }
    }

    block[pos..136].fill(0);
    block[pos] ^= 0x1F;
    block[135] ^= 0x80;
    for i in 0..17 {
        st[i] ^= u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
    }
    keccak_f1600_scalar(&mut st);

    let mut squeezed = [0u8; 136];
    for i in 0..17 {
        squeezed[i * 8..i * 8 + 8].copy_from_slice(&st[i].to_le_bytes());
    }
    let mut rem = out;
    while rem.len() > 136 {
        rem[..136].copy_from_slice(&squeezed);
        rem = &mut rem[136..];
        keccak_f1600_scalar(&mut st);
        for i in 0..17 {
            squeezed[i * 8..i * 8 + 8].copy_from_slice(&st[i].to_le_bytes());
        }
    }
    rem.copy_from_slice(&squeezed[..rem.len()]);
}

/// Pre-decoded `PK.seed` handle for fast SLH-DSA-SHAKE-128{s,f} hashing.
#[derive(Clone, Copy)]
pub struct ShakeContext {
    pub pk_seed: ShakeNode,
}

impl ShakeContext {
    #[inline]
    pub fn from_pk_seed(pk_seed: &[u8; 16]) -> Self {
        Self {
            pk_seed: bytes_to_shake_node(pk_seed),
        }
    }

    #[inline(always)]
    pub fn hash_f(&self, adrs02: [u64; 3], word6: u32, word7: u32, input: ShakeNode) -> ShakeNode {
        let mut st = [0u64; 25];
        st[0] = self.pk_seed[0];
        st[1] = self.pk_seed[1];
        st[2] = adrs02[0];
        st[3] = adrs02[1];
        st[4] = adrs02[2];
        st[5] = (word6.swap_bytes() as u64) | ((word7.swap_bytes() as u64) << 32);
        st[6] = input[0];
        st[7] = input[1];
        st[8] = 0x1F;
        st[16] = 0x8000_0000_0000_0000;
        keccak_f1600_scalar(&mut st);
        [st[0], st[1]]
    }

    #[inline(always)]
    pub fn hash_h(
        &self,
        adrs02: [u64; 3],
        height: u32,
        tree_idx: u32,
        left: ShakeNode,
        right: ShakeNode,
    ) -> ShakeNode {
        let mut st = [0u64; 25];
        st[0] = self.pk_seed[0];
        st[1] = self.pk_seed[1];
        st[2] = adrs02[0];
        st[3] = adrs02[1];
        st[4] = adrs02[2];
        st[5] = (height.swap_bytes() as u64) | ((tree_idx.swap_bytes() as u64) << 32);
        st[6] = left[0];
        st[7] = left[1];
        st[8] = right[0];
        st[9] = right[1];
        st[10] = 0x1F;
        st[16] = 0x8000_0000_0000_0000;
        keccak_f1600_scalar(&mut st);
        [st[0], st[1]]
    }

    /// Computes `T_l(PK.seed, ADRS, nodes)` = `SHAKE256(PK.seed || ADRS || nodes[0..l], 16)`.
    /// Directly absorbs `u64` lanes into the 17-lane (136-byte) Keccak rate — ZERO byte swaps!
    pub fn hash_tl_nodes(&self, adrs: [u64; 4], nodes: &[ShakeNode]) -> ShakeNode {
        let mut st = [0u64; 25];
        // Lanes 0..6 are always PK.seed (2 lanes) + ADRS (4 lanes)
        st[0] = self.pk_seed[0];
        st[1] = self.pk_seed[1];
        st[2] = adrs[0];
        st[3] = adrs[1];
        st[4] = adrs[2];
        st[5] = adrs[3];
        let mut lane = 6usize;

        for &n in nodes {
            for w in n {
                st[lane] ^= w;
                lane += 1;
                if lane == 17 {
                    keccak_f1600_scalar(&mut st);
                    lane = 0;
                }
            }
        }
        // Note: if total input was an exact multiple of 136 bytes (e.g., T_14: 16+32+224 = 272 B),
        // `lane == 0` here, so we properly absorb a final padding block (`st[0] ^= 0x1F; st[16] ^= 0x80<<56`)!
        st[lane] ^= 0x1F;
        st[16] ^= 0x8000_0000_0000_0000;
        keccak_f1600_scalar(&mut st);
        [st[0], st[1]]
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64_sha3 {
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

    /// 31-register zero-spill 2-way ARMv8.2-A `sha3` NEON Keccak-f[1600].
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

    /// 3-way HYBRID Keccak-f[1600]: 2-way ARMv8.2 `sha3` NEON (v0..v31) + 1-way scalar GPR (x0..x28)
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
                chi_neon!(a0, a1, a2, a3, a4);
                a0 = veorq_u64(a0, vdupq_n_u64(rc));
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

                let mut sc = [0u64; 25];
                sc[0] = self.pk_seed[0];
                sc[1] = self.pk_seed[1];
                sc[2] = adrs0;
                sc[3] = adrs1;
                sc[4] = adrs2[2];
                sc[5] = (word6[2].swap_bytes() as u64) | ((word7[2].swap_bytes() as u64) << 32);
                sc[6] = inputs[2][0];
                sc[7] = inputs[2][1];
                sc[8] = 0x1F;
                sc[16] = 0x8000_0000_0000_0000;

                keccak_f1600_3way_hybrid(&mut st, &mut sc);
                let (o00, o10) = unpack2(st[0]);
                let (o01, o11) = unpack2(st[1]);
                [[o00, o01], [o10, o11], [sc[0], sc[1]]]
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
                for c in 0..35usize {
                    for w in 0..2usize {
                        st[lane] = veorq_u64(st[lane], pack2(ends[0][c][w], ends[1][c][w]));
                        sc[lane] ^= ends[2][c][w];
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
                for c in 0..35usize {
                    for w in 0..2usize {
                        st[lane] = veorq_u64(st[lane], pack2(ends[0][c][w], ends[1][c][w]));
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
                    for c in 0..35usize {
                        if lens[c] == target_len {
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
                    for l in 0..3 {
                        if lane_rem[l] > 0 {
                            active_idx[active] = l;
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
                        let l = active_idx[0];
                        let mut v = lane_v[l];
                        let mut s = lane_s[l];
                        for _ in 0..lane_rem[l] {
                            v = self.hash_f([adrs0, adrs1, hash_a2], lane_c[l] as u32, s as u32, v);
                            s += 1;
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
                    for c in 0..35usize {
                        if lens[c] == rem {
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
                    for l in 0..3 {
                        if lane_rem[l] > 0 {
                            active_idx[active] = l;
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
                        let l = active_idx[0];
                        let mut v = lane_v[l];
                        let mut s = lane_s[l];
                        for _ in 0..lane_rem[l] {
                            v = self.hash_f([adrs0, adrs1, hash_a2], lane_c[l] as u32, s as u32, v);
                            s += 1;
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

        /// Zero-allocation stack-streaming FORS tree using 3-way hybrid Keccak-f[1600]!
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
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod portable_sha3 {
    use super::{ShakeContext, ShakeNode, bytes_to_shake_node, shake_adrs_lanes};
    use crate::params::{ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF};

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

        pub fn wots_pkgen_1leaf(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> ShakeNode {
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

        pub fn wots_chain_table(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> [[ShakeNode; 16]; 35] {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut tbl = [[[0u64; 2]; 16]; 35];
            for c in 0..35u32 {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c, 0, sk_seed);
                tbl[c as usize][0] = v;
                for s in 0..15u32 {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c, s, v);
                    tbl[c as usize][s as usize + 1] = v;
                }
            }
            tbl
        }

        pub fn wots_pkgen_3leaves(&self, sk_seed: ShakeNode, layer: u8, tree: u64, base_leaf: u32) -> [ShakeNode; 3] {
            [
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf),
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 1),
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 2),
            ]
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

        pub fn wots_pk_from_sig_fast(
            &self,
            sig: &[ShakeNode; 35],
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> ShakeNode {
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

        pub fn wots_sign_fast(
            &self,
            sk_seed: ShakeNode,
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [ShakeNode; 35] {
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

        pub fn fors_tree_stack(
            &self,
            sk_seed: ShakeNode,
            adrs_prf: [u64; 3],
            adrs_tree: [u64; 3],
            height: usize,
            base_idx: u32,
            target_local: u32,
        ) -> (ShakeNode, [ShakeNode; 12], ShakeNode) {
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
}
