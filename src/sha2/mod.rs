#![allow(unsafe_op_in_unsafe_fn)]
//! Fast ARMv8 hardware SHA-256 primitives specialized for FIPS 205 Category 1 (`n = 16`).
//!
//! All intermediate 16-byte hash nodes are kept as native big-endian-word `[u32; 4]`
//! (`uint32x4_t`) so WOTS+ chains, FORS leaves, and Merkle reductions stay 100% in
//! NEON registers with zero byte-swapping or stack buffer copies.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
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


pub mod portable;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
pub use aarch64::*;

#[cfg(target_arch = "x86_64")]
mod x86_64;

/// FIPS 205 `PRF_msg(SK.prf, opt_rand, M') = Trunc_16(HMAC-SHA-256(SK.prf, opt_rand || M'))`.
pub fn prf_msg(sk_prf: &[u8; 16], opt_rand: &[u8; 16], ctx: &[u8], msg: &[u8]) -> [u8; 16] {
    assert!(ctx.len() <= 255, "FIPS 205 context length must be <= 255 bytes");
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..16 {
        ipad[i] ^= sk_prf[i];
        opad[i] ^= sk_prf[i];
    }
    let prefix = [0u8, ctx.len() as u8];
    #[cfg(target_arch = "aarch64")]
    let full = {
        let inner_hash = Sha256Midstate::sha256_slices_hw(&[&ipad, opt_rand, &prefix, ctx, msg]);
        Sha256Midstate::sha256_slices_hw(&[&opad, &inner_hash])
    };
    #[cfg(not(target_arch = "aarch64"))]
    let full = {
        let mut inner = Sha256::new();
        inner.update(ipad);
        inner.update(opt_rand);
        inner.update(prefix);
        inner.update(ctx);
        inner.update(msg);
        let inner_hash = inner.finalize();

        let mut outer = Sha256::new();
        outer.update(opad);
        outer.update(inner_hash);
        outer.finalize()
    };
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
    assert!(ctx.len() <= 255, "FIPS 205 context length must be <= 255 bytes");
    let prefix = [0u8, ctx.len() as u8];
    #[cfg(target_arch = "aarch64")]
    let d1 = Sha256Midstate::sha256_slices_hw(&[r, pk_seed, pk_root, &prefix, ctx, msg]);
    #[cfg(not(target_arch = "aarch64"))]
    let d1 = {
        let mut h = Sha256::new();
        h.update(r);
        h.update(pk_seed);
        h.update(pk_root);
        h.update(prefix);
        h.update(ctx);
        h.update(msg);
        h.finalize()
    };

    let mut out = [0u8; M];
    let mut off = 0usize;
    let mut ctr = 0u32;
    while off < M {
        let ctr_be = ctr.to_be_bytes();
        #[cfg(target_arch = "aarch64")]
        let block = Sha256Midstate::sha256_slices_hw(&[r, pk_seed, &d1, &ctr_be]);
        #[cfg(not(target_arch = "aarch64"))]
        let block = {
            let mut mgf = Sha256::new();
            mgf.update(r);
            mgf.update(pk_seed);
            mgf.update(d1);
            mgf.update(ctr_be);
            mgf.finalize()
        };
        let take = (M - off).min(32);
        out[off..off + take].copy_from_slice(&block[..take]);
        off += take;
        ctr += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_backend_matches_portable_compress() {
        let pk_seed = [0x42u8; 16];
        let mid = Sha256Midstate::from_pk_seed(&pk_seed);
        let m0 = crate::params::adrs_m0(2, 0x1234_5678, crate::params::ADRS_WOTS_HASH, 7);
        let inp = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        let hw = mid.hash_f(m0, 5, 9, inp);

        let mut st = [
            mid.abcd[0], mid.abcd[1], mid.abcd[2], mid.abcd[3],
            mid.efgh[0], mid.efgh[1], mid.efgh[2], mid.efgh[3],
        ];
        let w = [
            m0[0], m0[1], m0[2], m0[3],
            5u32 << 16,
            (9u32 << 16) | (inp[0] >> 16),
            (inp[0] << 16) | (inp[1] >> 16),
            (inp[1] << 16) | (inp[2] >> 16),
            (inp[2] << 16) | (inp[3] >> 16),
            (inp[3] << 16) | 0x8000,
            0, 0, 0, 0, 0, 816,
        ];
        portable::compress_block_portable(&mut st, &w);
        assert_eq!(hw, [st[0], st[1], st[2], st[3]]);
    }
}
