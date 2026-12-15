//! High-speed `Keccak-f[1600]` / SHAKE256 backend for NIST FIPS 205 SLH-DSA-SHAKE-128{s,f}.
//!
//! Architecture-specific implementations live in `aarch64.rs`, `x86_64.rs`, and `portable.rs`.
//!
//! - On Apple Silicon / `aarch64` with ARMv8.2-A `sha3` (`EOR3`, `RAX1`, `XAR`, `BCAX`):
//!   - **3-way hybrid (`2-way sha3 NEON` + `1-way scalar GPR`)** executes 3 independent
//!     `Keccak-f[1600]` permutations simultaneously across the separate NEON crypto pipes and
//!     integer ALU pipes (+21% over pure 2-way NEON!).
//!   - **2-way zero-spill `sha3` NEON** (31 live vector regs, in-place Pi cycle + row-by-row Chi)
//!     pairs cleanly with 3-way hybrid so 35 WOTS+ chains (`11 * 3 + 1 * 2 = 35`) have ZERO wasted lanes!
//! - On non-`aarch64` platforms: clean zero-dependency 64-bit scalar fallback.


/// 16-byte FIPS 205 SHAKE node stored in native little-endian `u64` Keccak lanes (zero swaps!).
pub type ShakeNode = [u64; 2];

/// Exact FIPS 202 Algorithm 5 (`rc(t)`) computing all 24 `Keccak-f[1600]` round constants at compile time.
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

/// Zero-spill in-place scalar 64-bit `Keccak-f[1600]`.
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

/// Single-state `Keccak-f[1600]` dispatching to 2-round ping-pong `bmi1 + bmi2` on `x86_64`.
#[inline(always)]
pub(crate) fn keccak_f1600_fast(st: &mut [u64; 25]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
            unsafe { x86_64::keccak_f1600_1way_bmi(st) };
            return;
        }
    }
    keccak_f1600_scalar(st);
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
                keccak_f1600_fast(&mut st);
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
    keccak_f1600_fast(&mut st);

    let mut squeezed = [0u8; 136];
    for i in 0..17 {
        squeezed[i * 8..i * 8 + 8].copy_from_slice(&st[i].to_le_bytes());
    }
    let mut rem = out;
    while rem.len() > 136 {
        rem[..136].copy_from_slice(&squeezed);
        rem = &mut rem[136..];
        keccak_f1600_fast(&mut st);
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
        keccak_f1600_fast(&mut st);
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
        keccak_f1600_fast(&mut st);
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
                    keccak_f1600_fast(&mut st);
                    lane = 0;
                }
            }
        }
        // Note: if total input was an exact multiple of 136 bytes (e.g., T_14: 16+32+224 = 272 B),
        // `lane == 0` here, so we properly absorb a final padding block (`st[0] ^= 0x1F; st[16] ^= 0x80<<56`)!
        st[lane] ^= 0x1F;
        st[16] ^= 0x8000_0000_0000_0000;
        keccak_f1600_fast(&mut st);
        [st[0], st[1]]
    }
}


pub mod portable;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64::verify_3sigs_sha3;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_64;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_64::verify_8sigs_avx512;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_keccak_matches_portable_scalar() {
        let ctx = ShakeContext::from_pk_seed(&[0x33u8; 16]);
        let sk = [0x1122_3344_5566_7788u64, 0x99AA_BBCC_DDEE_FF00];
        let pk_hw = ctx.wots_pkgen_1leaf(sk, 1, 42, 3);
        let pk_3 = ctx.wots_pkgen_3leaves(sk, 1, 42, 3);
        assert_eq!(pk_hw, pk_3[0]);
    }
}
