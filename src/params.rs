//! FIPS 205 SLH-DSA-SHA2-128s and SLH-DSA-SHA2-128f parameter definitions.

pub const N: usize = 16;
pub const W: usize = 16;
pub const LG_W: usize = 4;
pub const LEN1: usize = 2 * N; // 32
pub const LEN2: usize = 3;
pub const LEN: usize = LEN1 + LEN2; // 35

pub const PK_LEN: usize = 2 * N; // 32
pub const SK_LEN: usize = 4 * N; // 64

/// Single verification input `(pk, ctx, msg, sig)` for batch verification APIs.
pub type VerifyItem<'a> = (&'a [u8; 32], &'a [u8], &'a [u8], &'a [u8]);

pub const ADRS_WOTS_HASH: u8 = 0;
pub const ADRS_WOTS_PK: u8 = 1;
pub const ADRS_TREE: u8 = 2;
pub const ADRS_FORS_TREE: u8 = 3;
pub const ADRS_FORS_ROOTS: u8 = 4;
pub const ADRS_WOTS_PRF: u8 = 5;
pub const ADRS_FORS_PRF: u8 = 6;

pub trait Sha2Cat1Params: Copy + Clone + Send + Sync + 'static {
    const NAME: &'static str;
    const H: usize;
    const D: usize;
    const HP: usize; // H / D
    const A: usize;
    const K: usize;
    const M: usize; // H_msg output bytes
    const SIG_LEN: usize;

    const XMSS_LEAVES: usize = 1 << Self::HP;
    const FORS_LEAVES: usize = 1 << Self::A;
    const MD_BYTES: usize = (Self::K * Self::A).div_ceil(8);
    const TREE_BITS: usize = Self::H - Self::HP;
    const TREE_BYTES: usize = Self::TREE_BITS.div_ceil(8);
    const LEAF_BYTES: usize = Self::HP.div_ceil(8);
}

#[derive(Copy, Clone, Debug)]
pub struct Sha2_128s;

impl Sha2Cat1Params for Sha2_128s {
    const NAME: &'static str = "SLH-DSA-SHA2-128s";
    const H: usize = 63;
    const D: usize = 7;
    const HP: usize = 9;
    const A: usize = 12;
    const K: usize = 14;
    const M: usize = 30;
    const SIG_LEN: usize = 7856;
}

#[derive(Copy, Clone, Debug)]
pub struct Sha2_128f;

impl Sha2Cat1Params for Sha2_128f {
    const NAME: &'static str = "SLH-DSA-SHA2-128f";
    const H: usize = 66;
    const D: usize = 22;
    const HP: usize = 3;
    const A: usize = 6;
    const K: usize = 33;
    const M: usize = 34;
    const SIG_LEN: usize = 17088;
}

/// Builds the first 4 big-endian u32 words (`W[0..4]`) of the 22-byte compressed ADRS (`ADRS_c`).
///
/// Layout of `ADRS_c`:
/// - byte 0: layer (u8)
/// - bytes 1..9: tree (u64 BE)
/// - byte 9: type (u8)
/// - bytes 10..14: keypair (u32 BE, 0 for TREE)
/// - bytes 14..18: word6 (chain / tree_height, u32 BE; top 16 bits are 0)
/// - bytes 18..22: word7 (hash / tree_index, u32 BE)
#[inline(always)]
pub fn adrs_m0(layer: u8, tree: u64, adrs_type: u8, keypair: u32) -> [u32; 4] {
    let w0 = ((layer as u32) << 24) | ((tree >> 40) as u32);
    let w1 = (tree >> 8) as u32;
    let w2 = (((tree & 0xFF) as u32) << 24) | ((adrs_type as u32) << 16) | (keypair >> 16);
    let w3 = (keypair & 0xFFFF) << 16;
    [w0, w1, w2, w3]
}

/// Builds the 22-byte compressed ADRS as bytes (for `T_l` calls).
#[inline(always)]
pub fn adrs_c_bytes(layer: u8, tree: u64, adrs_type: u8, keypair: u32, w6: u32, w7: u32) -> [u8; 22] {
    let mut out = [0u8; 22];
    out[0] = layer;
    out[1..9].copy_from_slice(&tree.to_be_bytes());
    out[9] = adrs_type;
    out[10..14].copy_from_slice(&keypair.to_be_bytes());
    out[14..18].copy_from_slice(&w6.to_be_bytes());
    out[18..22].copy_from_slice(&w7.to_be_bytes());
    out
}
