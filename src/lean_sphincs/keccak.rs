//! Multi-architecture Keccak-f[1600] + Keccak-256 (0x01) + SHAKE256 (0x1F) kernels.
//! - Apple Silicon (aarch64 + FEAT_SHA3): 3-way hybrid (2x NEON SHA3 + 1x scalar GPR) and 2-way NEON SHA3.
//! - AMD Zen 5 / x86_64 (AVX-512F + BMI1/BMI2): 8-way ZMM Keccak-f[1600] and 2-round ping-pong BMI scalar.

/// Keccak-f[1600] rate in bytes (136) and u64 lanes (17) for Keccak-256 and SHAKE256.
pub const RATE_BYTES: usize = 136;
pub const RATE_LANES: usize = 17;
pub const KECCAK256_DS: u8 = 0x01;
pub const SHAKE256_DS: u8 = 0x1F;

/// Generate the 24 Keccak-f[1600] Iota round constants via LFSR at compile time.
pub const fn gen_keccak_rc() -> [u64; 24] {
    let mut rc = [0u64; 24];
    let mut lfsr: u8 = 1;
    let mut round = 0;
    while round < 24 {
        let mut c = 0u64;
        let mut j = 0;
        while j < 7 {
            let bit = lfsr & 1;
            lfsr = (lfsr << 1) ^ if (lfsr & 0x80) != 0 { 0x71 } else { 0 };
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

pub const KECCAK_RC: [u64; 24] = gen_keccak_rc();

/// Native SIMD lane batch width for the current CPU.
#[inline(always)]
pub fn native_lanes() -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return 8;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            return 3;
        }
    }
    1
}

/// Scalar 2-round ping-pong Keccak-f[1600] (uses BMI1 `andn` + BMI2 `rorx` when available on x86_64).
#[inline(always)]
fn keccak_round_scalar(a: &[u64; 25], b: &mut [u64; 25], rc: u64) {
    let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

    let d0 = c4 ^ c1.rotate_left(1);
    let d1 = c0 ^ c2.rotate_left(1);
    let d2 = c1 ^ c3.rotate_left(1);
    let d3 = c2 ^ c4.rotate_left(1);
    let d4 = c3 ^ c0.rotate_left(1);

    // Row 0
    let b0 = a[0] ^ d0;
    let b1 = (a[6] ^ d1).rotate_left(44);
    let b2 = (a[12] ^ d2).rotate_left(43);
    let b3 = (a[18] ^ d3).rotate_left(21);
    let b4 = (a[24] ^ d4).rotate_left(14);
    b[0] = b0 ^ ((!b1) & b2) ^ rc;
    b[1] = b1 ^ ((!b2) & b3);
    b[2] = b2 ^ ((!b3) & b4);
    b[3] = b3 ^ ((!b4) & b0);
    b[4] = b4 ^ ((!b0) & b1);

    // Row 1
    let b0 = (a[3] ^ d3).rotate_left(28);
    let b1 = (a[9] ^ d4).rotate_left(20);
    let b2 = (a[10] ^ d0).rotate_left(3);
    let b3 = (a[16] ^ d1).rotate_left(45);
    let b4 = (a[22] ^ d2).rotate_left(61);
    b[5] = b0 ^ ((!b1) & b2);
    b[6] = b1 ^ ((!b2) & b3);
    b[7] = b2 ^ ((!b3) & b4);
    b[8] = b3 ^ ((!b4) & b0);
    b[9] = b4 ^ ((!b0) & b1);

    // Row 2
    let b0 = (a[1] ^ d1).rotate_left(1);
    let b1 = (a[7] ^ d2).rotate_left(6);
    let b2 = (a[13] ^ d3).rotate_left(25);
    let b3 = (a[19] ^ d4).rotate_left(8);
    let b4 = (a[20] ^ d0).rotate_left(18);
    b[10] = b0 ^ ((!b1) & b2);
    b[11] = b1 ^ ((!b2) & b3);
    b[12] = b2 ^ ((!b3) & b4);
    b[13] = b3 ^ ((!b4) & b0);
    b[14] = b4 ^ ((!b0) & b1);

    // Row 3
    let b0 = (a[4] ^ d4).rotate_left(27);
    let b1 = (a[5] ^ d0).rotate_left(36);
    let b2 = (a[11] ^ d1).rotate_left(10);
    let b3 = (a[17] ^ d2).rotate_left(15);
    let b4 = (a[23] ^ d3).rotate_left(56);
    b[15] = b0 ^ ((!b1) & b2);
    b[16] = b1 ^ ((!b2) & b3);
    b[17] = b2 ^ ((!b3) & b4);
    b[18] = b3 ^ ((!b4) & b0);
    b[19] = b4 ^ ((!b0) & b1);

    // Row 4
    let b0 = (a[2] ^ d2).rotate_left(62);
    let b1 = (a[8] ^ d3).rotate_left(55);
    let b2 = (a[14] ^ d4).rotate_left(39);
    let b3 = (a[15] ^ d0).rotate_left(41);
    let b4 = (a[21] ^ d1).rotate_left(2);
    b[20] = b0 ^ ((!b1) & b2);
    b[21] = b1 ^ ((!b2) & b3);
    b[22] = b2 ^ ((!b3) & b4);
    b[23] = b3 ^ ((!b4) & b0);
    b[24] = b4 ^ ((!b0) & b1);
}

#[inline(always)]
fn keccak_round_scalar_row0(a: &[u64; 25], rc: u64) -> [u64; 5] {
    let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

    let d0 = c4 ^ c1.rotate_left(1);
    let d1 = c0 ^ c2.rotate_left(1);
    let d2 = c1 ^ c3.rotate_left(1);
    let d3 = c2 ^ c4.rotate_left(1);
    let d4 = c3 ^ c0.rotate_left(1);

    let b0 = a[0] ^ d0;
    let b1 = (a[6] ^ d1).rotate_left(44);
    let b2 = (a[12] ^ d2).rotate_left(43);
    let b3 = (a[18] ^ d3).rotate_left(21);
    let b4 = (a[24] ^ d4).rotate_left(14);
    [
        b0 ^ ((!b1) & b2) ^ rc,
        b1 ^ ((!b2) & b3),
        b2 ^ ((!b3) & b4),
        b3 ^ ((!b4) & b0),
        b4 ^ ((!b0) & b1),
    ]
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn keccak_f1600_bmi(st: &mut [u64; 25]) {
    let mut tmp = [0u64; 25];
    let mut r = 0;
    while r < 24 {
        keccak_round_scalar(st, &mut tmp, KECCAK_RC[r]);
        keccak_round_scalar(&tmp, st, KECCAK_RC[r + 1]);
        r += 2;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn keccak_f1600_row0_bmi(st: &mut [u64; 25]) -> [u64; 5] {
    let mut tmp = [0u64; 25];
    let mut r = 0;
    while r < 22 {
        keccak_round_scalar(st, &mut tmp, KECCAK_RC[r]);
        keccak_round_scalar(&tmp, st, KECCAK_RC[r + 1]);
        r += 2;
    }
    keccak_round_scalar(st, &mut tmp, KECCAK_RC[22]);
    keccak_round_scalar_row0(&tmp, KECCAK_RC[23])
}

#[inline(always)]
pub fn keccak_f1600(st: &mut [u64; 25]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            unsafe { keccak_f1600_bmi(st) };
            return;
        }
    }
    let mut tmp = [0u64; 25];
    let mut r = 0;
    while r < 24 {
        keccak_round_scalar(st, &mut tmp, KECCAK_RC[r]);
        keccak_round_scalar(&tmp, st, KECCAK_RC[r + 1]);
        r += 2;
    }
}

/// Keccak-f[1600] returning only row 0 (`st[0..5]`, 40 bytes — sufficient for Keccak-256).
#[inline(always)]
pub fn keccak_f1600_row0(st: &mut [u64; 25]) -> [u64; 5] {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            return unsafe { keccak_f1600_row0_bmi(st) };
        }
    }
    let mut tmp = [0u64; 25];
    let mut r = 0;
    while r < 22 {
        keccak_round_scalar(st, &mut tmp, KECCAK_RC[r]);
        keccak_round_scalar(&tmp, st, KECCAK_RC[r + 1]);
        r += 2;
    }
    keccak_round_scalar(st, &mut tmp, KECCAK_RC[22]);
    keccak_round_scalar_row0(&tmp, KECCAK_RC[23])
}

/// Standard Keccak-256 (0x01) returning full 32 bytes.
pub fn keccak256(data: &[u8]) -> [u8; 32] {
    let mut st = [0u64; 25];
    let mut off = 0;
    while off + RATE_BYTES <= data.len() {
        for i in 0..RATE_LANES {
            st[i] ^= u64::from_le_bytes(data[off + 8 * i..off + 8 * i + 8].try_into().unwrap());
        }
        keccak_f1600(&mut st);
        off += RATE_BYTES;
    }
    let rem = &data[off..];
    let mut block = [0u8; RATE_BYTES];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] ^= KECCAK256_DS;
    block[RATE_BYTES - 1] ^= 0x80;
    for i in 0..RATE_LANES {
        st[i] ^= u64::from_le_bytes(block[8 * i..8 * i + 8].try_into().unwrap());
    }
    let row0 = keccak_f1600_row0(&mut st);
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&row0[0].to_le_bytes());
    out[8..16].copy_from_slice(&row0[1].to_le_bytes());
    out[16..24].copy_from_slice(&row0[2].to_le_bytes());
    out[24..32].copy_from_slice(&row0[3].to_le_bytes());
    out
}

/// Standard SHAKE256 (0x1F) squeezing arbitrary output bytes.
pub fn shake256(data: &[u8], out: &mut [u8]) {
    let mut st = [0u64; 25];
    let mut off = 0;
    while off + RATE_BYTES <= data.len() {
        for i in 0..RATE_LANES {
            st[i] ^= u64::from_le_bytes(data[off + 8 * i..off + 8 * i + 8].try_into().unwrap());
        }
        keccak_f1600(&mut st);
        off += RATE_BYTES;
    }
    let rem = &data[off..];
    let mut block = [0u8; RATE_BYTES];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] ^= SHAKE256_DS;
    block[RATE_BYTES - 1] ^= 0x80;
    for i in 0..RATE_LANES {
        st[i] ^= u64::from_le_bytes(block[8 * i..8 * i + 8].try_into().unwrap());
    }
    let mut written = 0;
    while written < out.len() {
        keccak_f1600(&mut st);
        let take = (out.len() - written).min(RATE_BYTES);
        let full_lanes = take / 8;
        for i in 0..full_lanes {
            out[written + 8 * i..written + 8 * i + 8].copy_from_slice(&st[i].to_le_bytes());
        }
        let tail = take % 8;
        if tail > 0 {
            let bytes = st[full_lanes].to_le_bytes();
            out[written + 8 * full_lanes..written + take].copy_from_slice(&bytes[..tail]);
        }
        written += take;
    }
}

// ============================================================================
// Apple Silicon (aarch64 + FEAT_SHA3): 2-way NEON SHA3 & 3-way hybrid (2+1)
// ============================================================================
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) mod aarch64_keccak {
    use super::KECCAK_RC;
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn sha3_round_pair(a: &mut [uint64x2_t; 25], rc: u64) {
        unsafe {
            let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
            let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
            let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
            let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
            let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);

            let d0 = vrax1q_u64(c4, c1);
            let d1 = vrax1q_u64(c0, c2);
            let d2 = vrax1q_u64(c1, c3);
            let d3 = vrax1q_u64(c2, c4);
            let d4 = vrax1q_u64(c3, c0);

            let b00 = veorq_u64(a[0], d0);
            let b01 = vxarq_u64::<20>(a[6], d1);
            let b02 = vxarq_u64::<21>(a[12], d2);
            let b03 = vxarq_u64::<43>(a[18], d3);
            let b04 = vxarq_u64::<50>(a[24], d4);

            let b10 = vxarq_u64::<36>(a[3], d3);
            let b11 = vxarq_u64::<44>(a[9], d4);
            let b12 = vxarq_u64::<61>(a[10], d0);
            let b13 = vxarq_u64::<19>(a[16], d1);
            let b14 = vxarq_u64::<3>(a[22], d2);

            let b20 = vxarq_u64::<63>(a[1], d1);
            let b21 = vxarq_u64::<58>(a[7], d2);
            let b22 = vxarq_u64::<39>(a[13], d3);
            let b23 = vxarq_u64::<56>(a[19], d4);
            let b24 = vxarq_u64::<46>(a[20], d0);

            let b30 = vxarq_u64::<37>(a[4], d4);
            let b31 = vxarq_u64::<28>(a[5], d0);
            let b32 = vxarq_u64::<54>(a[11], d1);
            let b33 = vxarq_u64::<49>(a[17], d2);
            let b34 = vxarq_u64::<8>(a[23], d3);

            let b40 = vxarq_u64::<2>(a[2], d2);
            let b41 = vxarq_u64::<9>(a[8], d3);
            let b42 = vxarq_u64::<25>(a[14], d4);
            let b43 = vxarq_u64::<23>(a[15], d0);
            let b44 = vxarq_u64::<62>(a[21], d1);

            a[0] = veorq_u64(vbcaxq_u64(b00, b02, b01), vdupq_n_u64(rc));
            a[1] = vbcaxq_u64(b01, b03, b02);
            a[2] = vbcaxq_u64(b02, b04, b03);
            a[3] = vbcaxq_u64(b03, b00, b04);
            a[4] = vbcaxq_u64(b04, b01, b00);

            a[5] = vbcaxq_u64(b10, b12, b11);
            a[6] = vbcaxq_u64(b11, b13, b12);
            a[7] = vbcaxq_u64(b12, b14, b13);
            a[8] = vbcaxq_u64(b13, b10, b14);
            a[9] = vbcaxq_u64(b14, b11, b10);

            a[10] = vbcaxq_u64(b20, b22, b21);
            a[11] = vbcaxq_u64(b21, b23, b22);
            a[12] = vbcaxq_u64(b22, b24, b23);
            a[13] = vbcaxq_u64(b23, b20, b24);
            a[14] = vbcaxq_u64(b24, b21, b20);

            a[15] = vbcaxq_u64(b30, b32, b31);
            a[16] = vbcaxq_u64(b31, b33, b32);
            a[17] = vbcaxq_u64(b32, b34, b33);
            a[18] = vbcaxq_u64(b33, b30, b34);
            a[19] = vbcaxq_u64(b34, b31, b30);

            a[20] = vbcaxq_u64(b40, b42, b41);
            a[21] = vbcaxq_u64(b41, b43, b42);
            a[22] = vbcaxq_u64(b42, b44, b43);
            a[23] = vbcaxq_u64(b43, b40, b44);
            a[24] = vbcaxq_u64(b44, b41, b40);
        }
    }

    #[inline(always)]
    unsafe fn sha3_round_pair_row0(a: &[uint64x2_t; 25], rc: u64) -> [uint64x2_t; 4] {
        unsafe {
            let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
            let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
            let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
            let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
            let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);

            let d0 = vrax1q_u64(c4, c1);
            let d1 = vrax1q_u64(c0, c2);
            let d2 = vrax1q_u64(c1, c3);
            let d3 = vrax1q_u64(c2, c4);
            let d4 = vrax1q_u64(c3, c0);

            let b00 = veorq_u64(a[0], d0);
            let b01 = vxarq_u64::<20>(a[6], d1);
            let b02 = vxarq_u64::<21>(a[12], d2);
            let b03 = vxarq_u64::<43>(a[18], d3);
            let b04 = vxarq_u64::<50>(a[24], d4);

            [
                veorq_u64(vbcaxq_u64(b00, b02, b01), vdupq_n_u64(rc)),
                vbcaxq_u64(b01, b03, b02),
                vbcaxq_u64(b02, b04, b03),
                vbcaxq_u64(b03, b00, b04),
            ]
        }
    }

    #[inline(always)]
    fn scalar_round_inplace(s: &mut [u64; 25], rc: u64) {
        let c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
        let c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
        let c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
        let c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
        let c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];

        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);

        let mut i = 0;
        while i < 25 {
            s[i] ^= d0;
            s[i + 1] ^= d1;
            s[i + 2] ^= d2;
            s[i + 3] ^= d3;
            s[i + 4] ^= d4;
            i += 5;
        }

        const PI: [(usize, u32); 24] = [
            (10, 1), (7, 3), (11, 6), (17, 10), (18, 15), (3, 21),
            (5, 28), (16, 36), (8, 45), (21, 55), (24, 2), (4, 14),
            (15, 27), (23, 41), (19, 56), (13, 8), (12, 25), (2, 43),
            (20, 62), (14, 18), (22, 39), (9, 61), (6, 20), (1, 44),
        ];
        let mut cur = s[1];
        for &(dst, rot) in &PI {
            let next = s[dst];
            s[dst] = cur.rotate_left(rot);
            cur = next;
        }

        let mut y = 0;
        while y < 25 {
            let t0 = s[y];
            let t1 = s[y + 1];
            let t2 = s[y + 2];
            let t3 = s[y + 3];
            let t4 = s[y + 4];
            s[y] = t0 ^ ((!t1) & t2);
            s[y + 1] = t1 ^ ((!t2) & t3);
            s[y + 2] = t2 ^ ((!t3) & t4);
            s[y + 3] = t3 ^ ((!t4) & t0);
            s[y + 4] = t4 ^ ((!t0) & t1);
            y += 5;
        }
        s[0] ^= rc;
    }

    #[target_feature(enable = "sha3")]
    pub unsafe fn permute_2way(s0: &mut [u64; 25], s1: &mut [u64; 25]) {
        unsafe {
            let mut a = [vdupq_n_u64(0); 25];
            for i in 0..25 {
                a[i] = vcombine_u64(vcreate_u64(s0[i]), vcreate_u64(s1[i]));
            }
            for &rc in &KECCAK_RC {
                sha3_round_pair(&mut a, rc);
            }
            for i in 0..25 {
                s0[i] = vgetq_lane_u64::<0>(a[i]);
                s1[i] = vgetq_lane_u64::<1>(a[i]);
            }
        }
    }

    #[target_feature(enable = "sha3")]
    pub unsafe fn permute_2way_row0(s0: &mut [u64; 25], s1: &mut [u64; 25]) {
        unsafe {
            let mut a = [vdupq_n_u64(0); 25];
            for i in 0..25 {
                a[i] = vcombine_u64(vcreate_u64(s0[i]), vcreate_u64(s1[i]));
            }
            for &rc in &KECCAK_RC[..23] {
                sha3_round_pair(&mut a, rc);
            }
            let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
            for i in 0..4 {
                s0[i] = vgetq_lane_u64::<0>(r0[i]);
                s1[i] = vgetq_lane_u64::<1>(r0[i]);
            }
        }
    }

    /// 3-way hybrid Keccak-f[1600]: 2 NEON FEAT_SHA3 lanes + 1 scalar GPR lane in lockstep.
    #[target_feature(enable = "sha3")]
    pub unsafe fn permute_3way(st: &mut [[u64; 25]; 3]) {
        unsafe {
            let mut a = [vdupq_n_u64(0); 25];
            for i in 0..25 {
                a[i] = vcombine_u64(vcreate_u64(st[0][i]), vcreate_u64(st[1][i]));
            }
            let mut sc = st[2];
            for &rc in &KECCAK_RC {
                sha3_round_pair(&mut a, rc);
                scalar_round_inplace(&mut sc, rc);
            }
            for i in 0..25 {
                st[0][i] = vgetq_lane_u64::<0>(a[i]);
                st[1][i] = vgetq_lane_u64::<1>(a[i]);
            }
            st[2] = sc;
        }
    }

    /// 3-way hybrid Keccak-f[1600] writing only lanes 0..4 (for Keccak-256).
    #[target_feature(enable = "sha3")]
    pub unsafe fn permute_3way_row0(st: &mut [[u64; 25]; 3]) {
        unsafe {
            let mut a = [vdupq_n_u64(0); 25];
            for i in 0..25 {
                a[i] = vcombine_u64(vcreate_u64(st[0][i]), vcreate_u64(st[1][i]));
            }
            let mut sc = st[2];
            for &rc in &KECCAK_RC[..23] {
                sha3_round_pair(&mut a, rc);
                scalar_round_inplace(&mut sc, rc);
            }
            let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
            let sr0 = super::keccak_round_scalar_row0(&sc, KECCAK_RC[23]);
            for i in 0..4 {
                st[0][i] = vgetq_lane_u64::<0>(r0[i]);
                st[1][i] = vgetq_lane_u64::<1>(r0[i]);
                st[2][i] = sr0[i];
            }
        }
    }

    /// Register-resident 3-leaf WOTS+C chain loop on Apple Silicon (`FEAT_SHA3` + scalar GPR):
    /// keeps lanes 0..4 and chain values `(x0, x1, x2)` live across all 15 steps with zero stack packing.
    pub(crate) type Wots3Vals = [[(u64, u64, u32); 40]; 3];
    pub(crate) type WotsCap = [[(u64, u64, u32); 16]; 40];

    #[target_feature(enable = "sha3")]
    pub unsafe fn wots_chains_3leaves_sha3(
        p: (u64, u64, u32),
        layer: u8,
        tree: u64,
        leaf_indices: [u32; 3],
        vals: &mut Wots3Vals,
        cap: Option<(usize, &mut WotsCap)>,
    ) {
        let (p0, p1, p2) = p;
        let (cap_pos, mut cap_out) = match cap {
            Some((pos, out)) => (Some(pos), Some(out)),
            None => (None, None),
        };
        unsafe {
            let tb = tree.to_be_bytes();
            let l0_v = vdupq_n_u64(p0);
            let l1_v = vdupq_n_u64(p1);
            let l2_s = (p2 as u64)
                | ((layer as u64) << 32)
                | ((tb[0] as u64) << 40)
                | ((tb[1] as u64) << 48)
                | ((tb[2] as u64) << 56);
            let l2_v = vdupq_n_u64(l2_s);
            let tb_tail = (tb[3] as u64)
                | ((tb[4] as u64) << 8)
                | ((tb[5] as u64) << 16)
                | ((tb[6] as u64) << 24)
                | ((tb[7] as u64) << 32); // CHAIN == 0

            let mut l3_a = [0u64; 3];
            let mut kp_lo = [0u64; 3];
            for k in 0..3 {
                let kp = leaf_indices[k].to_be_bytes();
                l3_a[k] = tb_tail | ((kp[0] as u64) << 48) | ((kp[1] as u64) << 56);
                kp_lo[k] = (kp[2] as u64) | ((kp[3] as u64) << 8);
            }
            let l3_v = vcombine_u64(vcreate_u64(l3_a[0]), vcreate_u64(l3_a[1]));
            let kp_lo_v = vcombine_u64(vcreate_u64(kp_lo[0]), vcreate_u64(kp_lo[1]));
            let zero_v = vdupq_n_u64(0);
            let pad_hi_v = vdupq_n_u64(1u64 << 63);
            let ds_v = vdupq_n_u64(0x01u64 << 48);
            let mask32_v = vdupq_n_u64(0xFFFF_FFFF);

            for c in 0..40usize {
                let w2 = (c as u32).to_be_bytes();
                let w2_s = ((w2[0] as u64) << 16)
                    | ((w2[1] as u64) << 24)
                    | ((w2[2] as u64) << 32)
                    | ((w2[3] as u64) << 40);
                let l4_v = vorrq_u64(kp_lo_v, vdupq_n_u64(w2_s));
                let l4_s = kp_lo[2] | w2_s;

                let mut x0_v = vcombine_u64(vcreate_u64(vals[0][c].0), vcreate_u64(vals[1][c].0));
                let mut x1_v = vcombine_u64(vcreate_u64(vals[0][c].1), vcreate_u64(vals[1][c].1));
                let mut x2_v = vcombine_u64(
                    vcreate_u64(vals[0][c].2 as u64),
                    vcreate_u64(vals[1][c].2 as u64),
                );
                let (mut sx0, mut sx1, mut sx2) = (vals[2][c].0, vals[2][c].1, vals[2][c].2 as u64);

                for step in 0..15u64 {
                    let w3_lo = step << 8;
                    let mut a = [zero_v; 25];
                    a[0] = l0_v;
                    a[1] = l1_v;
                    a[2] = l2_v;
                    a[3] = l3_v;
                    a[4] = l4_v;
                    a[5] = vorrq_u64(vdupq_n_u64(w3_lo), vshlq_n_u64::<16>(x0_v));
                    a[6] = vorrq_u64(vshrq_n_u64::<48>(x0_v), vshlq_n_u64::<16>(x1_v));
                    a[7] = vorrq_u64(
                        vorrq_u64(vshrq_n_u64::<48>(x1_v), vshlq_n_u64::<16>(x2_v)),
                        ds_v,
                    );
                    a[16] = pad_hi_v;

                    let mut sc = [0u64; 25];
                    sc[0] = p0;
                    sc[1] = p1;
                    sc[2] = l2_s;
                    sc[3] = l3_a[2];
                    sc[4] = l4_s;
                    sc[5] = w3_lo | (sx0 << 16);
                    sc[6] = (sx0 >> 48) | (sx1 << 16);
                    sc[7] = (sx1 >> 48) | (sx2 << 16) | (0x01u64 << 48);
                    sc[16] = 1u64 << 63;

                    for &rc in &KECCAK_RC[..23] {
                        sha3_round_pair(&mut a, rc);
                        scalar_round_inplace(&mut sc, rc);
                    }
                    let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
                    let sr0 = super::keccak_round_scalar_row0(&sc, KECCAK_RC[23]);

                    x0_v = r0[0];
                    x1_v = r0[1];
                    x2_v = vandq_u64(r0[2], mask32_v);
                    sx0 = sr0[0];
                    sx1 = sr0[1];
                    sx2 = sr0[2] & 0xFFFF_FFFF;

                    if let (Some(pos), Some(ref mut cap)) = (cap_pos, cap_out.as_deref_mut()) {
                        let s_idx = (step + 1) as usize;
                        cap[c][s_idx] = match pos {
                            0 => (
                                vgetq_lane_u64::<0>(x0_v),
                                vgetq_lane_u64::<0>(x1_v),
                                vgetq_lane_u64::<0>(x2_v) as u32,
                            ),
                            1 => (
                                vgetq_lane_u64::<1>(x0_v),
                                vgetq_lane_u64::<1>(x1_v),
                                vgetq_lane_u64::<1>(x2_v) as u32,
                            ),
                            _ => (sx0, sx1, sx2 as u32),
                        };
                    }
                }

                vals[0][c] = (
                    vgetq_lane_u64::<0>(x0_v),
                    vgetq_lane_u64::<0>(x1_v),
                    vgetq_lane_u64::<0>(x2_v) as u32,
                );
                vals[1][c] = (
                    vgetq_lane_u64::<1>(x0_v),
                    vgetq_lane_u64::<1>(x1_v),
                    vgetq_lane_u64::<1>(x2_v) as u32,
                );
                vals[2][c] = (sx0, sx1, sx2 as u32);
            }
        }
    }

    /// Register-resident 3-stream SHAKE256 squeeze (`blocks` * 136 bytes each):
    /// keeps NEON `a[0..25]` + scalar `sc[0..25]` live in registers across all 151 FORS PRF blocks!
    #[target_feature(enable = "sha3")]
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub unsafe fn shake256_squeeze_3way_sha3(
        init_states: &[[u64; 25]; 3],
        blocks: usize,
        dst0: *mut u8,
        dst1: *mut u8,
        dst2: *mut u8,
    ) {
        unsafe {
            let mut a = [vdupq_n_u64(0); 25];
            for i in 0..25 {
                a[i] = vcombine_u64(
                    vcreate_u64(init_states[0][i]),
                    vcreate_u64(init_states[1][i]),
                );
            }
            let mut sc = init_states[2];
            for blk in 0..blocks {
                for &rc in &KECCAK_RC {
                    sha3_round_pair(&mut a, rc);
                    scalar_round_inplace(&mut sc, rc);
                }
                let off = blk * 136;
                let p0 = dst0.add(off) as *mut u64;
                let p1 = dst1.add(off) as *mut u64;
                let p2 = dst2.add(off) as *mut u64;
                for i in 0..17 {
                    core::ptr::write_unaligned(p0.add(i), vgetq_lane_u64::<0>(a[i]));
                    core::ptr::write_unaligned(p1.add(i), vgetq_lane_u64::<1>(a[i]));
                    core::ptr::write_unaligned(p2.add(i), sc[i]);
                }
            }
        }
    }

    /// Register-resident 3-way WOTS+C counter grind on Apple Silicon (`FEAT_SHA3` + scalar):
    /// keeps base lanes `0..6` live in registers and tests `c, c+1, c+2` in lockstep with zero stack copies!
    #[target_feature(enable = "sha3")]
    pub unsafe fn grind_encoding_3way_sha3(
        base: &[u64; 25],
        start: u64,
        end: u64,
        best: &std::sync::atomic::AtomicU64,
        target_sum: u32,
    ) {
        use std::sync::atomic::Ordering;
        unsafe {
            let l0_v = vdupq_n_u64(base[0]);
            let l1_v = vdupq_n_u64(base[1]);
            let l2_v = vdupq_n_u64(base[2]);
            let l3_v = vdupq_n_u64(base[3]);
            let l4_v = vdupq_n_u64(base[4]);
            let l5_v = vdupq_n_u64(base[5]);
            let l6_v = vdupq_n_u64(base[6]);
            let b7_lo = base[7] & 0x0000_FFFF_FFFF_FFFF;
            let b7_lo_v = vdupq_n_u64(b7_lo);
            let zero_v = vdupq_n_u64(0);
            let pad_hi_v = vdupq_n_u64(1u64 << 63);
            let ds16_v = vdupq_n_u64(0x01u64 << 16);

            let mut c = start;
            while c + 3 <= end {
                if best.load(Ordering::Relaxed) <= c {
                    return;
                }
                let c0 = (c as u32).swap_bytes() as u64;
                let c1 = ((c + 1) as u32).swap_bytes() as u64;
                let c2 = ((c + 2) as u32).swap_bytes() as u64;

                let mut a = [zero_v; 25];
                a[0] = l0_v;
                a[1] = l1_v;
                a[2] = l2_v;
                a[3] = l3_v;
                a[4] = l4_v;
                a[5] = l5_v;
                a[6] = l6_v;
                a[7] = vorrq_u64(
                    b7_lo_v,
                    vcombine_u64(
                        vcreate_u64((c0 & 0xFFFF) << 48),
                        vcreate_u64((c1 & 0xFFFF) << 48),
                    ),
                );
                a[8] = vorrq_u64(
                    vcombine_u64(vcreate_u64(c0 >> 16), vcreate_u64(c1 >> 16)),
                    ds16_v,
                );
                a[16] = pad_hi_v;

                let mut sc = [0u64; 25];
                sc[0] = base[0];
                sc[1] = base[1];
                sc[2] = base[2];
                sc[3] = base[3];
                sc[4] = base[4];
                sc[5] = base[5];
                sc[6] = base[6];
                sc[7] = b7_lo | ((c2 & 0xFFFF) << 48);
                sc[8] = (c2 >> 16) | (0x01u64 << 16);
                sc[16] = 1u64 << 63;

                for &rc in &KECCAK_RC[..23] {
                    sha3_round_pair(&mut a, rc);
                    scalar_round_inplace(&mut sc, rc);
                }
                let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
                let sr0 = super::keccak_round_scalar_row0(&sc, KECCAK_RC[23]);

                let s0 = crate::lean_sphincs::sum_40_nibbles(
                    vgetq_lane_u64::<0>(r0[0]),
                    vgetq_lane_u64::<0>(r0[1]),
                    vgetq_lane_u64::<0>(r0[2]),
                );
                if s0 == target_sum {
                    best.fetch_min(c, Ordering::Relaxed);
                    return;
                }
                let s1 = crate::lean_sphincs::sum_40_nibbles(
                    vgetq_lane_u64::<1>(r0[0]),
                    vgetq_lane_u64::<1>(r0[1]),
                    vgetq_lane_u64::<1>(r0[2]),
                );
                if s1 == target_sum {
                    best.fetch_min(c + 1, Ordering::Relaxed);
                    return;
                }
                let s2 = crate::lean_sphincs::sum_40_nibbles(sr0[0], sr0[1], sr0[2]);
                if s2 == target_sum {
                    best.fetch_min(c + 2, Ordering::Relaxed);
                    return;
                }
                c += 3;
            }
            while c < end {
                if best.load(Ordering::Relaxed) <= c {
                    return;
                }
                let ck = (c as u32).swap_bytes() as u64;
                let mut sc = *base;
                sc[7] = b7_lo | ((ck & 0xFFFF) << 48);
                sc[8] = (ck >> 16) | (0x01u64 << 16);
                let sr0 = super::keccak_f1600_row0(&mut sc);
                if crate::lean_sphincs::sum_40_nibbles(sr0[0], sr0[1], sr0[2]) == target_sum {
                    best.fetch_min(c, Ordering::Relaxed);
                    return;
                }
                c += 1;
            }
        }
    }

    /// Register-resident 3-way randomizer grind on Apple Silicon (`FEAT_SHA3` + scalar):
    /// keeps constant digest lanes `3..16` live in NEON registers across all attempts!
    #[target_feature(enable = "sha3")]
    pub unsafe fn grind_digest_3way_sha3(
        base: &[u64; 25],
        r0_bytes: &[u8; 20],
        start: u64,
        end: u64,
        limit: u32,
        best: &std::sync::atomic::AtomicU64,
    ) {
        use std::sync::atomic::Ordering;
        unsafe {
            let b2_hi = base[2] & 0xFFFF_FFFF_0000_0000;
            let b2_hi_v = vdupq_n_u64(b2_hi);
            let mut const_v = [vdupq_n_u64(0); 25];
            for i in 3..17 {
                const_v[i] = vdupq_n_u64(base[i]);
            }

            #[inline(always)]
            fn top_leaf_from_lanes(l2: u64, l3: u64) -> u32 {
                let b22 = (l2 >> 48) as u8;
                let b23 = (l2 >> 56) as u8;
                let b24 = l3 as u8;
                let b25 = (l3 >> 8) as u8;
                let w = u32::from_be_bytes([b22, b23, b24, b25]);
                (w & 0x01FF_FFFF) >> 5
            }

            let mut i = start;
            while i + 3 <= end {
                if best.load(Ordering::Relaxed) <= i {
                    return;
                }
                let r_a = crate::lean_sphincs::add_be160(r0_bytes, i);
                let r_b = crate::lean_sphincs::add_be160(r0_bytes, i + 1);
                let r_c = crate::lean_sphincs::add_be160(r0_bytes, i + 2);

                let mut a = const_v;
                a[0] = vcombine_u64(
                    vcreate_u64(u64::from_le_bytes(r_a[0..8].try_into().unwrap())),
                    vcreate_u64(u64::from_le_bytes(r_b[0..8].try_into().unwrap())),
                );
                a[1] = vcombine_u64(
                    vcreate_u64(u64::from_le_bytes(r_a[8..16].try_into().unwrap())),
                    vcreate_u64(u64::from_le_bytes(r_b[8..16].try_into().unwrap())),
                );
                a[2] = vorrq_u64(
                    b2_hi_v,
                    vcombine_u64(
                        vcreate_u64(u32::from_le_bytes(r_a[16..20].try_into().unwrap()) as u64),
                        vcreate_u64(u32::from_le_bytes(r_b[16..20].try_into().unwrap()) as u64),
                    ),
                );

                let mut sc = *base;
                sc[0] = u64::from_le_bytes(r_c[0..8].try_into().unwrap());
                sc[1] = u64::from_le_bytes(r_c[8..16].try_into().unwrap());
                sc[2] = b2_hi | (u32::from_le_bytes(r_c[16..20].try_into().unwrap()) as u64);

                for &rc in &KECCAK_RC[..23] {
                    sha3_round_pair(&mut a, rc);
                    scalar_round_inplace(&mut sc, rc);
                }
                let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
                let sr0 = super::keccak_round_scalar_row0(&sc, KECCAK_RC[23]);

                if top_leaf_from_lanes(vgetq_lane_u64::<0>(r0[2]), vgetq_lane_u64::<0>(r0[3])) < limit {
                    best.fetch_min(i, Ordering::Relaxed);
                    return;
                }
                if top_leaf_from_lanes(vgetq_lane_u64::<1>(r0[2]), vgetq_lane_u64::<1>(r0[3])) < limit {
                    best.fetch_min(i + 1, Ordering::Relaxed);
                    return;
                }
                if top_leaf_from_lanes(sr0[2], sr0[3]) < limit {
                    best.fetch_min(i + 2, Ordering::Relaxed);
                    return;
                }
                i += 3;
            }
            while i < end {
                if best.load(Ordering::Relaxed) <= i {
                    return;
                }
                let r_c = crate::lean_sphincs::add_be160(r0_bytes, i);
                let mut sc = *base;
                sc[0] = u64::from_le_bytes(r_c[0..8].try_into().unwrap());
                sc[1] = u64::from_le_bytes(r_c[8..16].try_into().unwrap());
                sc[2] = b2_hi | (u32::from_le_bytes(r_c[16..20].try_into().unwrap()) as u64);
                let sr0 = super::keccak_f1600_row0(&mut sc);
                if top_leaf_from_lanes(sr0[2], sr0[3]) < limit {
                    best.fetch_min(i, Ordering::Relaxed);
                    return;
                }
                i += 1;
            }
        }
    }

    /// Register-resident 256-leaf FORS subtree (leaves + 8 Merkle levels) on Apple Silicon:
    /// runs 3-way hybrid `FEAT_SHA3` + scalar with `P || ADRS` lanes 0..3 pinned in NEON + GPR registers!
    /// Writes `path_out[0..8]` if `open_local < 256` and returns the height-8 subtree root `(w0, w1, w2)`.
    #[target_feature(enable = "sha3")]
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub unsafe fn fors_subtree256_sha3(
        p: (u64, u64, u32),
        pos: (u64, u32, usize, usize),
        sk_raw: *const u8,
        open_local: Option<usize>,
        path_out: &mut [(u64, u64, u32); 8],
    ) -> (u64, u64, u32) {
        let (p0, p1, p2) = p;
        let (tree0, leaf0, c, sub) = pos;
        unsafe {
            let tb = tree0.to_be_bytes();
            let kp = leaf0.to_be_bytes();
            let l0_v = vdupq_n_u64(p0);
            let l1_v = vdupq_n_u64(p1);
            // layer = 0, typ = FORS_TREE (3)
            let l2_s = (p2 as u64)
                | ((tb[0] as u64) << 40)
                | ((tb[1] as u64) << 48)
                | ((tb[2] as u64) << 56);
            let l3_s = (tb[3] as u64)
                | ((tb[4] as u64) << 8)
                | ((tb[5] as u64) << 16)
                | ((tb[6] as u64) << 24)
                | ((tb[7] as u64) << 32)
                | (3u64 << 40) // FORS_TREE == 3
                | ((kp[0] as u64) << 48)
                | ((kp[1] as u64) << 56);
            let l2_v = vdupq_n_u64(l2_s);
            let l3_v = vdupq_n_u64(l3_s);
            let kp_lo = (kp[2] as u64) | ((kp[3] as u64) << 8);
            let zero_v = vdupq_n_u64(0);
            let pad_hi_v = vdupq_n_u64(1u64 << 63);
            let ds48_v = vdupq_n_u64(0x01u64 << 48);
            let ds16_v = vdupq_n_u64(0x01u64 << 16);

            let mut nodes = [(0u64, 0u64, 0u32); 256];
            let base_w3 = ((c << 10) + (sub << 8)) as u32;

            // 1. Hash 256 leaves: 85 x 3-way hybrid + 1 scalar!
            let mut j = 0usize;
            while j + 3 <= 256 {
                let mut x = [(0u64, 0u64, 0u32); 3];
                let mut l4_a = [0u64; 3];
                let mut l5_a = [0u64; 3];
                for k in 0..3 {
                    let ptr = sk_raw.add((j + k) * 20);
                    let x0 = core::ptr::read_unaligned(ptr as *const u64);
                    let x1 = core::ptr::read_unaligned(ptr.add(8) as *const u64);
                    let x2 = core::ptr::read_unaligned(ptr.add(16) as *const u32);
                    x[k] = (x0, x1, x2);
                    let w3 = (base_w3 + (j + k) as u32).to_be_bytes();
                    // word2 = 0
                    l4_a[k] = kp_lo | ((w3[0] as u64) << 48) | ((w3[1] as u64) << 56);
                    l5_a[k] = (w3[2] as u64) | ((w3[3] as u64) << 8);
                }

                let mut a = [zero_v; 25];
                a[0] = l0_v;
                a[1] = l1_v;
                a[2] = l2_v;
                a[3] = l3_v;
                a[4] = vcombine_u64(vcreate_u64(l4_a[0]), vcreate_u64(l4_a[1]));
                a[5] = vcombine_u64(
                    vcreate_u64(l5_a[0] | (x[0].0 << 16)),
                    vcreate_u64(l5_a[1] | (x[1].0 << 16)),
                );
                a[6] = vcombine_u64(
                    vcreate_u64((x[0].0 >> 48) | (x[0].1 << 16)),
                    vcreate_u64((x[1].0 >> 48) | (x[1].1 << 16)),
                );
                a[7] = vorrq_u64(
                    vcombine_u64(
                        vcreate_u64((x[0].1 >> 48) | ((x[0].2 as u64) << 16)),
                        vcreate_u64((x[1].1 >> 48) | ((x[1].2 as u64) << 16)),
                    ),
                    ds48_v,
                );
                a[16] = pad_hi_v;

                let mut sc = [0u64; 25];
                sc[0] = p0;
                sc[1] = p1;
                sc[2] = l2_s;
                sc[3] = l3_s;
                sc[4] = l4_a[2];
                sc[5] = l5_a[2] | (x[2].0 << 16);
                sc[6] = (x[2].0 >> 48) | (x[2].1 << 16);
                sc[7] = (x[2].1 >> 48) | ((x[2].2 as u64) << 16) | (0x01u64 << 48);
                sc[16] = 1u64 << 63;

                for &rc in &KECCAK_RC[..23] {
                    sha3_round_pair(&mut a, rc);
                    scalar_round_inplace(&mut sc, rc);
                }
                let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
                let sr0 = super::keccak_round_scalar_row0(&sc, KECCAK_RC[23]);

                nodes[j] = (
                    vgetq_lane_u64::<0>(r0[0]),
                    vgetq_lane_u64::<0>(r0[1]),
                    vgetq_lane_u64::<0>(r0[2]) as u32,
                );
                nodes[j + 1] = (
                    vgetq_lane_u64::<1>(r0[0]),
                    vgetq_lane_u64::<1>(r0[1]),
                    vgetq_lane_u64::<1>(r0[2]) as u32,
                );
                nodes[j + 2] = (sr0[0], sr0[1], sr0[2] as u32);
                j += 3;
            }
            // Final leaf j = 255
            {
                let ptr = sk_raw.add(255 * 20);
                let x0 = core::ptr::read_unaligned(ptr as *const u64);
                let x1 = core::ptr::read_unaligned(ptr.add(8) as *const u64);
                let x2 = core::ptr::read_unaligned(ptr.add(16) as *const u32);
                let w3 = (base_w3 + 255).to_be_bytes();
                let mut sc = [0u64; 25];
                sc[0] = p0;
                sc[1] = p1;
                sc[2] = l2_s;
                sc[3] = l3_s;
                sc[4] = kp_lo | ((w3[0] as u64) << 48) | ((w3[1] as u64) << 56);
                sc[5] = (w3[2] as u64) | ((w3[3] as u64) << 8) | (x0 << 16);
                sc[6] = (x0 >> 48) | (x1 << 16);
                sc[7] = (x1 >> 48) | ((x2 as u64) << 16) | (0x01u64 << 48);
                sc[16] = 1u64 << 63;
                let sr0 = super::keccak_f1600_row0(&mut sc);
                nodes[255] = (sr0[0], sr0[1], sr0[2] as u32);
            }

            // 2. Reduce 8 Merkle levels in-place (256 -> 128 -> ... -> 1) via 3-way hybrid!
            let mut len = 256usize;
            for z in 0..8usize {
                if let Some(ol) = open_local {
                    path_out[z] = nodes[(ol >> z) ^ 1];
                }
                let next_len = len >> 1;
                let z1 = (z + 1) as u32;
                let w2_s = (z1 as u64) << 40; // z1 <= 8 so bytes 0..2 == 0, byte 3 == z1!
                let base_idx = ((c << (10 - (z + 1))) + (sub << (8 - (z + 1)))) as u32;
                let mut i = 0usize;
                while i + 3 <= next_len {
                    let mut l4_a = [0u64; 3];
                    let mut l5_a = [0u64; 3];
                    let mut ll = [(0u64, 0u64, 0u32); 3];
                    let mut rr = [(0u64, 0u64, 0u32); 3];
                    for k in 0..3 {
                        let idx = i + k;
                        ll[k] = nodes[2 * idx];
                        rr[k] = nodes[2 * idx + 1];
                        let w3 = (base_idx + idx as u32).to_be_bytes();
                        l4_a[k] = kp_lo | w2_s | ((w3[0] as u64) << 48) | ((w3[1] as u64) << 56);
                        l5_a[k] = (w3[2] as u64) | ((w3[3] as u64) << 8);
                    }
                    let mut a = [zero_v; 25];
                    a[0] = l0_v;
                    a[1] = l1_v;
                    a[2] = l2_v;
                    a[3] = l3_v;
                    a[4] = vcombine_u64(vcreate_u64(l4_a[0]), vcreate_u64(l4_a[1]));
                    a[5] = vcombine_u64(
                        vcreate_u64(l5_a[0] | (ll[0].0 << 16)),
                        vcreate_u64(l5_a[1] | (ll[1].0 << 16)),
                    );
                    a[6] = vcombine_u64(
                        vcreate_u64((ll[0].0 >> 48) | (ll[0].1 << 16)),
                        vcreate_u64((ll[1].0 >> 48) | (ll[1].1 << 16)),
                    );
                    a[7] = vcombine_u64(
                        vcreate_u64((ll[0].1 >> 48) | ((ll[0].2 as u64) << 16) | (rr[0].0 << 48)),
                        vcreate_u64((ll[1].1 >> 48) | ((ll[1].2 as u64) << 16) | (rr[1].0 << 48)),
                    );
                    a[8] = vcombine_u64(
                        vcreate_u64((rr[0].0 >> 16) | (rr[0].1 << 48)),
                        vcreate_u64((rr[1].0 >> 16) | (rr[1].1 << 48)),
                    );
                    a[9] = vcombine_u64(
                        vcreate_u64((rr[0].1 >> 16) | ((rr[0].2 as u64) << 48)),
                        vcreate_u64((rr[1].1 >> 16) | ((rr[1].2 as u64) << 48)),
                    );
                    a[10] = vorrq_u64(
                        vcombine_u64(
                            vcreate_u64((rr[0].2 as u64) >> 16),
                            vcreate_u64((rr[1].2 as u64) >> 16),
                        ),
                        ds16_v,
                    );
                    a[16] = pad_hi_v;

                    let mut sc = [0u64; 25];
                    sc[0] = p0;
                    sc[1] = p1;
                    sc[2] = l2_s;
                    sc[3] = l3_s;
                    sc[4] = l4_a[2];
                    sc[5] = l5_a[2] | (ll[2].0 << 16);
                    sc[6] = (ll[2].0 >> 48) | (ll[2].1 << 16);
                    sc[7] = (ll[2].1 >> 48) | ((ll[2].2 as u64) << 16) | (rr[2].0 << 48);
                    sc[8] = (rr[2].0 >> 16) | (rr[2].1 << 48);
                    sc[9] = (rr[2].1 >> 16) | ((rr[2].2 as u64) << 48);
                    sc[10] = ((rr[2].2 as u64) >> 16) | (0x01u64 << 16);
                    sc[16] = 1u64 << 63;

                    for &rc in &KECCAK_RC[..23] {
                        sha3_round_pair(&mut a, rc);
                        scalar_round_inplace(&mut sc, rc);
                    }
                    let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
                    let sr0 = super::keccak_round_scalar_row0(&sc, KECCAK_RC[23]);

                    nodes[i] = (
                        vgetq_lane_u64::<0>(r0[0]),
                        vgetq_lane_u64::<0>(r0[1]),
                        vgetq_lane_u64::<0>(r0[2]) as u32,
                    );
                    nodes[i + 1] = (
                        vgetq_lane_u64::<1>(r0[0]),
                        vgetq_lane_u64::<1>(r0[1]),
                        vgetq_lane_u64::<1>(r0[2]) as u32,
                    );
                    nodes[i + 2] = (sr0[0], sr0[1], sr0[2] as u32);
                    i += 3;
                }
                if i + 2 == next_len {
                    let mut l4_a = [0u64; 2];
                    let mut l5_a = [0u64; 2];
                    let mut ll = [(0u64, 0u64, 0u32); 2];
                    let mut rr = [(0u64, 0u64, 0u32); 2];
                    for k in 0..2 {
                        let idx = i + k;
                        ll[k] = nodes[2 * idx];
                        rr[k] = nodes[2 * idx + 1];
                        let w3 = (base_idx + idx as u32).to_be_bytes();
                        l4_a[k] = kp_lo | w2_s | ((w3[0] as u64) << 48) | ((w3[1] as u64) << 56);
                        l5_a[k] = (w3[2] as u64) | ((w3[3] as u64) << 8);
                    }
                    let mut a = [zero_v; 25];
                    a[0] = l0_v;
                    a[1] = l1_v;
                    a[2] = l2_v;
                    a[3] = l3_v;
                    a[4] = vcombine_u64(vcreate_u64(l4_a[0]), vcreate_u64(l4_a[1]));
                    a[5] = vcombine_u64(
                        vcreate_u64(l5_a[0] | (ll[0].0 << 16)),
                        vcreate_u64(l5_a[1] | (ll[1].0 << 16)),
                    );
                    a[6] = vcombine_u64(
                        vcreate_u64((ll[0].0 >> 48) | (ll[0].1 << 16)),
                        vcreate_u64((ll[1].0 >> 48) | (ll[1].1 << 16)),
                    );
                    a[7] = vcombine_u64(
                        vcreate_u64((ll[0].1 >> 48) | ((ll[0].2 as u64) << 16) | (rr[0].0 << 48)),
                        vcreate_u64((ll[1].1 >> 48) | ((ll[1].2 as u64) << 16) | (rr[1].0 << 48)),
                    );
                    a[8] = vcombine_u64(
                        vcreate_u64((rr[0].0 >> 16) | (rr[0].1 << 48)),
                        vcreate_u64((rr[1].0 >> 16) | (rr[1].1 << 48)),
                    );
                    a[9] = vcombine_u64(
                        vcreate_u64((rr[0].1 >> 16) | ((rr[0].2 as u64) << 48)),
                        vcreate_u64((rr[1].1 >> 16) | ((rr[1].2 as u64) << 48)),
                    );
                    a[10] = vorrq_u64(
                        vcombine_u64(
                            vcreate_u64((rr[0].2 as u64) >> 16),
                            vcreate_u64((rr[1].2 as u64) >> 16),
                        ),
                        ds16_v,
                    );
                    a[16] = pad_hi_v;
                    for &rc in &KECCAK_RC[..23] {
                        sha3_round_pair(&mut a, rc);
                    }
                    let r0 = sha3_round_pair_row0(&a, KECCAK_RC[23]);
                    nodes[i] = (
                        vgetq_lane_u64::<0>(r0[0]),
                        vgetq_lane_u64::<0>(r0[1]),
                        vgetq_lane_u64::<0>(r0[2]) as u32,
                    );
                    nodes[i + 1] = (
                        vgetq_lane_u64::<1>(r0[0]),
                        vgetq_lane_u64::<1>(r0[1]),
                        vgetq_lane_u64::<1>(r0[2]) as u32,
                    );
                } else if i < next_len {
                    let ll = nodes[2 * i];
                    let rr = nodes[2 * i + 1];
                    let w3 = (base_idx + i as u32).to_be_bytes();
                    let mut sc = [0u64; 25];
                    sc[0] = p0;
                    sc[1] = p1;
                    sc[2] = l2_s;
                    sc[3] = l3_s;
                    sc[4] = kp_lo | w2_s | ((w3[0] as u64) << 48) | ((w3[1] as u64) << 56);
                    sc[5] = (w3[2] as u64) | ((w3[3] as u64) << 8) | (ll.0 << 16);
                    sc[6] = (ll.0 >> 48) | (ll.1 << 16);
                    sc[7] = (ll.1 >> 48) | ((ll.2 as u64) << 16) | (rr.0 << 48);
                    sc[8] = (rr.0 >> 16) | (rr.1 << 48);
                    sc[9] = (rr.1 >> 16) | ((rr.2 as u64) << 48);
                    sc[10] = ((rr.2 as u64) >> 16) | (0x01u64 << 16);
                    sc[16] = 1u64 << 63;
                    let sr0 = super::keccak_f1600_row0(&mut sc);
                    nodes[i] = (sr0[0], sr0[1], sr0[2] as u32);
                }
                len = next_len;
            }
            nodes[0]
        }
    }
}

// ============================================================================
// x86_64 AVX-512F: 8-way ZMM Keccak-f[1600]
// ============================================================================
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86_keccak {
    use super::KECCAK_RC;
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn round_8way(a: &mut [__m512i; 25], rc: u64) {
        unsafe {
            let c0 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[0], a[5], a[10], 0x96),
                a[15],
                a[20],
                0x96,
            );
            let c1 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[1], a[6], a[11], 0x96),
                a[16],
                a[21],
                0x96,
            );
            let c2 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[2], a[7], a[12], 0x96),
                a[17],
                a[22],
                0x96,
            );
            let c3 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[3], a[8], a[13], 0x96),
                a[18],
                a[23],
                0x96,
            );
            let c4 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[4], a[9], a[14], 0x96),
                a[19],
                a[24],
                0x96,
            );

            let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64(c1, 1));
            let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64(c2, 1));
            let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64(c3, 1));
            let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64(c4, 1));
            let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64(c0, 1));

            let b00 = _mm512_xor_si512(a[0], d0);
            let b01 = _mm512_rol_epi64(_mm512_xor_si512(a[6], d1), 44);
            let b02 = _mm512_rol_epi64(_mm512_xor_si512(a[12], d2), 43);
            let b03 = _mm512_rol_epi64(_mm512_xor_si512(a[18], d3), 21);
            let b04 = _mm512_rol_epi64(_mm512_xor_si512(a[24], d4), 14);

            let b10 = _mm512_rol_epi64(_mm512_xor_si512(a[3], d3), 28);
            let b11 = _mm512_rol_epi64(_mm512_xor_si512(a[9], d4), 20);
            let b12 = _mm512_rol_epi64(_mm512_xor_si512(a[10], d0), 3);
            let b13 = _mm512_rol_epi64(_mm512_xor_si512(a[16], d1), 45);
            let b14 = _mm512_rol_epi64(_mm512_xor_si512(a[22], d2), 61);

            let b20 = _mm512_rol_epi64(_mm512_xor_si512(a[1], d1), 1);
            let b21 = _mm512_rol_epi64(_mm512_xor_si512(a[7], d2), 6);
            let b22 = _mm512_rol_epi64(_mm512_xor_si512(a[13], d3), 25);
            let b23 = _mm512_rol_epi64(_mm512_xor_si512(a[19], d4), 8);
            let b24 = _mm512_rol_epi64(_mm512_xor_si512(a[20], d0), 18);

            let b30 = _mm512_rol_epi64(_mm512_xor_si512(a[4], d4), 27);
            let b31 = _mm512_rol_epi64(_mm512_xor_si512(a[5], d0), 36);
            let b32 = _mm512_rol_epi64(_mm512_xor_si512(a[11], d1), 10);
            let b33 = _mm512_rol_epi64(_mm512_xor_si512(a[17], d2), 15);
            let b34 = _mm512_rol_epi64(_mm512_xor_si512(a[23], d3), 56);

            let b40 = _mm512_rol_epi64(_mm512_xor_si512(a[2], d2), 62);
            let b41 = _mm512_rol_epi64(_mm512_xor_si512(a[8], d3), 55);
            let b42 = _mm512_rol_epi64(_mm512_xor_si512(a[14], d4), 39);
            let b43 = _mm512_rol_epi64(_mm512_xor_si512(a[15], d0), 41);
            let b44 = _mm512_rol_epi64(_mm512_xor_si512(a[21], d1), 2);

            a[0] = _mm512_xor_si512(
                _mm512_ternarylogic_epi64(b00, b01, b02, 0xD2),
                _mm512_set1_epi64(rc as i64),
            );
            a[1] = _mm512_ternarylogic_epi64(b01, b02, b03, 0xD2);
            a[2] = _mm512_ternarylogic_epi64(b02, b03, b04, 0xD2);
            a[3] = _mm512_ternarylogic_epi64(b03, b04, b00, 0xD2);
            a[4] = _mm512_ternarylogic_epi64(b04, b00, b01, 0xD2);

            a[5] = _mm512_ternarylogic_epi64(b10, b11, b12, 0xD2);
            a[6] = _mm512_ternarylogic_epi64(b11, b12, b13, 0xD2);
            a[7] = _mm512_ternarylogic_epi64(b12, b13, b14, 0xD2);
            a[8] = _mm512_ternarylogic_epi64(b13, b14, b10, 0xD2);
            a[9] = _mm512_ternarylogic_epi64(b14, b10, b11, 0xD2);

            a[10] = _mm512_ternarylogic_epi64(b20, b21, b22, 0xD2);
            a[11] = _mm512_ternarylogic_epi64(b21, b22, b23, 0xD2);
            a[12] = _mm512_ternarylogic_epi64(b22, b23, b24, 0xD2);
            a[13] = _mm512_ternarylogic_epi64(b23, b24, b20, 0xD2);
            a[14] = _mm512_ternarylogic_epi64(b24, b20, b21, 0xD2);

            a[15] = _mm512_ternarylogic_epi64(b30, b31, b32, 0xD2);
            a[16] = _mm512_ternarylogic_epi64(b31, b32, b33, 0xD2);
            a[17] = _mm512_ternarylogic_epi64(b32, b33, b34, 0xD2);
            a[18] = _mm512_ternarylogic_epi64(b33, b34, b30, 0xD2);
            a[19] = _mm512_ternarylogic_epi64(b34, b30, b31, 0xD2);

            a[20] = _mm512_ternarylogic_epi64(b40, b41, b42, 0xD2);
            a[21] = _mm512_ternarylogic_epi64(b41, b42, b43, 0xD2);
            a[22] = _mm512_ternarylogic_epi64(b42, b43, b44, 0xD2);
            a[23] = _mm512_ternarylogic_epi64(b43, b44, b40, 0xD2);
            a[24] = _mm512_ternarylogic_epi64(b44, b40, b41, 0xD2);
        }
    }

    #[inline(always)]
    unsafe fn round_8way_row0(a: &[__m512i; 25], rc: u64) -> [__m512i; 4] {
        unsafe {
            let c0 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[0], a[5], a[10], 0x96),
                a[15],
                a[20],
                0x96,
            );
            let c1 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[1], a[6], a[11], 0x96),
                a[16],
                a[21],
                0x96,
            );
            let c2 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[2], a[7], a[12], 0x96),
                a[17],
                a[22],
                0x96,
            );
            let c3 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[3], a[8], a[13], 0x96),
                a[18],
                a[23],
                0x96,
            );
            let c4 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[4], a[9], a[14], 0x96),
                a[19],
                a[24],
                0x96,
            );

            let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64(c1, 1));
            let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64(c2, 1));
            let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64(c3, 1));
            let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64(c4, 1));
            let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64(c0, 1));

            let b00 = _mm512_xor_si512(a[0], d0);
            let b01 = _mm512_rol_epi64(_mm512_xor_si512(a[6], d1), 44);
            let b02 = _mm512_rol_epi64(_mm512_xor_si512(a[12], d2), 43);
            let b03 = _mm512_rol_epi64(_mm512_xor_si512(a[18], d3), 21);
            let b04 = _mm512_rol_epi64(_mm512_xor_si512(a[24], d4), 14);

            [
                _mm512_xor_si512(
                    _mm512_ternarylogic_epi64(b00, b01, b02, 0xD2),
                    _mm512_set1_epi64(rc as i64),
                ),
                _mm512_ternarylogic_epi64(b01, b02, b03, 0xD2),
                _mm512_ternarylogic_epi64(b02, b03, b04, 0xD2),
                _mm512_ternarylogic_epi64(b03, b04, b00, 0xD2),
            ]
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn permute_8way_row0_transposed(a: &mut [__m512i; 25]) -> [__m512i; 4] {
        unsafe {
            for &rc in &KECCAK_RC[..23] {
                round_8way(a, rc);
            }
            round_8way_row0(a, KECCAK_RC[23])
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn permute_8way(st: &mut [[u64; 25]; 8]) {
        unsafe {
            let mut a = [_mm512_setzero_si512(); 25];
            for i in 0..25 {
                let lanes = [
                    st[0][i], st[1][i], st[2][i], st[3][i],
                    st[4][i], st[5][i], st[6][i], st[7][i],
                ];
                a[i] = _mm512_loadu_si512(lanes.as_ptr() as *const _);
            }
            for &rc in &KECCAK_RC {
                round_8way(&mut a, rc);
            }
            let mut lanes = [0u64; 8];
            for i in 0..25 {
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, a[i]);
                for k in 0..8 {
                    st[k][i] = lanes[k];
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn permute_8way_row0(st: &mut [[u64; 25]; 8]) {
        unsafe {
            let mut a = [_mm512_setzero_si512(); 25];
            for i in 0..25 {
                let lanes = [
                    st[0][i], st[1][i], st[2][i], st[3][i],
                    st[4][i], st[5][i], st[6][i], st[7][i],
                ];
                a[i] = _mm512_loadu_si512(lanes.as_ptr() as *const _);
            }
            for &rc in &KECCAK_RC[..23] {
                round_8way(&mut a, rc);
            }
            let r0 = round_8way_row0(&a, KECCAK_RC[23]);
            let mut lanes = [0u64; 8];
            for i in 0..4 {
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, r0[i]);
                for k in 0..8 {
                    st[k][i] = lanes[k];
                }
            }
        }
    }
}

/// Permute `states[0..n]` in full (all 25 lanes) using the fastest arch-specific multi-way kernel.
pub fn permute_batch(states: &mut [[u64; 25]]) {
    let n = states.len();
    let mut off = 0;

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            while off + 8 <= n {
                let chunk: &mut [[u64; 25]; 8] = (&mut states[off..off + 8]).try_into().unwrap();
                unsafe { x86_keccak::permute_8way(chunk) };
                off += 8;
            }
            if off < n && n - off >= 4 {
                let mut padded = [[0u64; 25]; 8];
                let rem = n - off;
                padded[..rem].copy_from_slice(&states[off..n]);
                unsafe { x86_keccak::permute_8way(&mut padded) };
                states[off..n].copy_from_slice(&padded[..rem]);
                return;
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            while off < n {
                let rem = n - off;
                if rem == 3 || rem >= 5 {
                    let chunk: &mut [[u64; 25]; 3] =
                        (&mut states[off..off + 3]).try_into().unwrap();
                    unsafe { aarch64_keccak::permute_3way(chunk) };
                    off += 3;
                } else if rem >= 2 {
                    let (left, right) = states[off..off + 2].split_at_mut(1);
                    unsafe { aarch64_keccak::permute_2way(&mut left[0], &mut right[0]) };
                    off += 2;
                } else {
                    keccak_f1600(&mut states[off]);
                    off += 1;
                }
            }
            return;
        }
    }

    while off < n {
        keccak_f1600(&mut states[off]);
        off += 1;
    }
}

/// Permute `states[0..n]` writing only lanes 0..4 (for single-block Keccak-256).
pub fn permute_batch_row0(states: &mut [[u64; 25]]) {
    let n = states.len();
    let mut off = 0;

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            while off + 8 <= n {
                let chunk: &mut [[u64; 25]; 8] = (&mut states[off..off + 8]).try_into().unwrap();
                unsafe { x86_keccak::permute_8way_row0(chunk) };
                off += 8;
            }
            if off < n && n - off >= 3 {
                let mut padded = [[0u64; 25]; 8];
                let rem = n - off;
                padded[..rem].copy_from_slice(&states[off..n]);
                unsafe { x86_keccak::permute_8way_row0(&mut padded) };
                for k in 0..rem {
                    states[off + k][0..4].copy_from_slice(&padded[k][0..4]);
                }
                return;
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            while off < n {
                let rem = n - off;
                if rem == 3 || rem >= 5 {
                    let chunk: &mut [[u64; 25]; 3] =
                        (&mut states[off..off + 3]).try_into().unwrap();
                    unsafe { aarch64_keccak::permute_3way_row0(chunk) };
                    off += 3;
                } else if rem >= 2 {
                    let (left, right) = states[off..off + 2].split_at_mut(1);
                    unsafe { aarch64_keccak::permute_2way_row0(&mut left[0], &mut right[0]) };
                    off += 2;
                } else {
                    let r0 = keccak_f1600_row0(&mut states[off]);
                    states[off][0..4].copy_from_slice(&r0[0..4]);
                    off += 1;
                }
            }
            return;
        }
    }

    while off < n {
        let r0 = keccak_f1600_row0(&mut states[off]);
        states[off][0..4].copy_from_slice(&r0[0..4]);
        off += 1;
    }
}
