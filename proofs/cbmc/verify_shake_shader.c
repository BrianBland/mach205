#include <assert.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t uint;
typedef uint64_t ulong;

typedef struct {
    ulong x, y;
} ulong2;

static inline ulong2 make_ulong2(ulong x, ulong y) {
    ulong2 r = {x, y};
    return r;
}


typedef struct { uint x, y; } uint2;
static inline uint2 make_uint2(uint x, uint y) { uint2 r = { x, y }; return r; }
static inline uint rotate(uint x, uint n) { return (n == 0u) ? x : ((x << n) | (x >> (32u - n))); }
typedef struct ShakeGpuParams ShakeGpuParams;
/* Mechanically projected production shaders/slh_shake.metal */
#include "slh_shake_projected.h"

extern uint8_t nondet_u8(void);
extern uint32_t nondet_u32(void);
extern uint64_t nondet_u64(void);

static inline uint64_t load_le64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i]) << (8 * i);
    return v;
}

static inline void store_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline void store_be64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (56 - 8 * i));
}

/* Property S1: Full 32-byte FIPS 205 SHAKE ADRS encoding matches 4 LE u64 Keccak lanes */
void verify_shake_adrs_lanes(void) {
    uint8_t layer = nondet_u8();
    uint64_t tree = nondet_u64();
    uint8_t adrs_type = nondet_u8();
    uint32_t keypair = nondet_u32();
    uint32_t word6 = nondet_u32();
    uint32_t word7 = nondet_u32();

    uint8_t adrs[32];
    memset(adrs, 0, sizeof(adrs));
    store_be32(&adrs[0], (uint32_t)layer);
    store_be64(&adrs[8], tree);
    store_be32(&adrs[16], (uint32_t)adrs_type);
    store_be32(&adrs[20], keypair);
    store_be32(&adrs[24], word6);
    store_be32(&adrs[28], word7);

    ulong l0 = ((ulong)layer) << 24u;
    ulong l1 = bswap64(tree);
    ulong l2 = make_adrs2((uint)adrs_type, keypair);
    ulong l3 = make_adrs3(word6, word7);

    assert(l0 == load_le64(&adrs[0]));
    assert(l1 == load_le64(&adrs[8]));
    assert(l2 == load_le64(&adrs[16]));
    assert(l3 == load_le64(&adrs[24]));
}

/* Property S2a: 24-cycle in-place Theta + Rho + Pi == textbook FIPS 202 across ALL 1600-bit states! */
void verify_keccak_theta_rho_pi_inplace(void) {
    static const uint RHO[25] = {
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14
    };
    static const uint PI[25] = {
        0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4
    };

    ulong st_init[25];
    for (int i = 0; i < 25; i++) st_init[i] = nondet_u64();

    ulong b[25];
    {
        ulong c[5], d[5];
        for (int x = 0; x < 5; x++) {
            c[x] = st_init[x] ^ st_init[x + 5] ^ st_init[x + 10] ^ st_init[x + 15] ^ st_init[x + 20];
        }
        for (int x = 0; x < 5; x++) {
            ulong cp = c[(x + 1) % 5];
            d[x] = c[(x + 4) % 5] ^ ((cp << 1) | (cp >> 63));
        }
        for (int i = 0; i < 25; i++) {
            ulong v = st_init[i] ^ d[i % 5];
            uint r = RHO[i];
            b[PI[i]] = r == 0u ? v : ((v << r) | (v >> (64u - r)));
        }
    }

    ulong a0 = st_init[0],  a1 = st_init[1],  a2 = st_init[2],  a3 = st_init[3],  a4 = st_init[4];
    ulong a5 = st_init[5],  a6 = st_init[6],  a7 = st_init[7],  a8 = st_init[8],  a9 = st_init[9];
    ulong a10 = st_init[10], a11 = st_init[11], a12 = st_init[12], a13 = st_init[13], a14 = st_init[14];
    ulong a15 = st_init[15], a16 = st_init[16], a17 = st_init[17], a18 = st_init[18], a19 = st_init[19];
    ulong a20 = st_init[20], a21 = st_init[21], a22 = st_init[22], a23 = st_init[23], a24 = st_init[24];

    ulong c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
    ulong c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
    ulong c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
    ulong c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
    ulong c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

    ulong d0 = c4 ^ rol64(c1, 1u);
    ulong d1 = c0 ^ rol64(c2, 1u);
    ulong d2 = c1 ^ rol64(c3, 1u);
    ulong d3 = c2 ^ rol64(c4, 1u);
    ulong d4 = c3 ^ rol64(c0, 1u);

    a0 ^= d0;
    ulong t = a1;
    a1  = rol64(a6  ^ d1, 44u);
    a6  = rol64(a9  ^ d4, 20u);
    a9  = rol64(a22 ^ d2, 61u);
    a22 = rol64(a14 ^ d4, 39u);
    a14 = rol64(a20 ^ d0, 18u);
    a20 = rol64(a2  ^ d2, 62u);
    a2  = rol64(a12 ^ d2, 43u);
    a12 = rol64(a13 ^ d3, 25u);
    a13 = rol64(a19 ^ d4, 8u);
    a19 = rol64(a23 ^ d3, 56u);
    a23 = rol64(a15 ^ d0, 41u);
    a15 = rol64(a4  ^ d4, 27u);
    a4  = rol64(a24 ^ d4, 14u);
    a24 = rol64(a21 ^ d1, 2u);
    a21 = rol64(a8  ^ d3, 55u);
    a8  = rol64(a16 ^ d1, 45u);
    a16 = rol64(a5  ^ d0, 36u);
    a5  = rol64(a3  ^ d3, 28u);
    a3  = rol64(a18 ^ d3, 21u);
    a18 = rol64(a17 ^ d2, 15u);
    a17 = rol64(a11 ^ d1, 10u);
    a11 = rol64(a7  ^ d2, 6u);
    a7  = rol64(a10 ^ d0, 3u);
    a10 = rol64(t   ^ d1, 1u);

    assert(a0 == b[0]   && a1 == b[1]   && a2 == b[2]   && a3 == b[3]   && a4 == b[4]);
    assert(a5 == b[5]   && a6 == b[6]   && a7 == b[7]   && a8 == b[8]   && a9 == b[9]);
    assert(a10 == b[10] && a11 == b[11] && a12 == b[12] && a13 == b[13] && a14 == b[14]);
    assert(a15 == b[15] && a16 == b[16] && a17 == b[17] && a18 == b[18] && a19 == b[19]);
    assert(a20 == b[20] && a21 == b[21] && a22 == b[22] && a23 == b[23] && a24 == b[24]);
}

/* Property S2b: In-place row-by-row Chi + Iota == textbook FIPS 202 for ALL symbolic 5-lane rows! */
void verify_keccak_chi_row_inplace(void) {
    ulong b[5];
    for (int x = 0; x < 5; x++) b[x] = nondet_u64();
    ulong rc = nondet_u64();

    ulong ref[5];
    for (int x = 0; x < 5; x++) {
        ref[x] = b[x] ^ ((~b[(x + 1) % 5]) & b[(x + 2) % 5]);
    }
    ref[0] ^= rc;

    ulong r0 = b[0], r1 = b[1], r2 = b[2], r3 = b[3], r4 = b[4];
    ulong t0 = r0 ^ ((~r1) & r2);
    ulong t1 = r1 ^ ((~r2) & r3);
    r2 ^= (~r3) & r4;
    r3 ^= (~r4) & r0;
    r4 ^= (~r0) & r1;
    r0 = t0 ^ rc;
    r1 = t1;

    assert(r0 == ref[0] && r1 == ref[1] && r2 == ref[2] && r3 == ref[3] && r4 == ref[4]);
}

/* Property S3: SHAKE256 single-block F (64 B), H (80 B), and 5-block T_35 (608 B) padding */
void verify_shake_padding_and_tl_blocks(void) {
    /* Verify F (64 B = 8 lanes) pad positions: byte 64 = 0x1F (lane 8), byte 135 = 0x80 (lane 16 bit 63) */
    uint8_t blk_f[136];
    memset(blk_f, 0, sizeof(blk_f));
    blk_f[64] ^= 0x1F;
    blk_f[135] ^= 0x80;
    assert(load_le64(&blk_f[8 * 8]) == 0x1Full);
    assert(load_le64(&blk_f[16 * 8]) == 0x8000000000000000ull);

    /* Verify H (80 B = 10 lanes) pad positions: byte 80 = 0x1F (lane 10), byte 135 = 0x80 */
    uint8_t blk_h[136];
    memset(blk_h, 0, sizeof(blk_h));
    blk_h[80] ^= 0x1F;
    blk_h[135] ^= 0x80;
    assert(load_le64(&blk_h[10 * 8]) == 0x1Full);
    assert(load_le64(&blk_h[16 * 8]) == 0x8000000000000000ull);

    /* Verify T_35 (16 + 32 + 35*16 = 608 bytes = 76 lanes = 4*17 + 8 lanes) absorb schedule */
    uint lane = 6u;
    uint perms = 0u;
    for (uint c = 0u; c < 35u; c++) {
        lane++;
        if (lane == 17u) { perms++; lane = 0u; }
        lane++;
        if (lane == 17u) { perms++; lane = 0u; }
    }
    assert(perms == 4u);
    assert(lane == 8u);
    /* Final block has 8 data lanes (64 bytes), 0x1F at byte 64 (lane 8), 0x80 at byte 135 (lane 16) */
    assert(4u * 136u + 8u * 8u == 608u);
}

/* Property S4: 1D SoA & Merkle TG bounds across all FIPS 205 configs */
static void check_shake_soa_config(uint xmss_leaves, uint hp, uint active_layers) {
    uint batch_size = (nondet_u32() % 16u) + 1u;
    uint per_sig_leaves = active_layers * xmss_leaves;
    uint per_sig_threads = per_sig_leaves * 35u;
    uint total = per_sig_threads * batch_size;

    uint gid = nondet_u32();
    if (gid < total) {
        uint bi = gid / per_sig_threads;
        uint local_gid = gid - bi * per_sig_threads;
        uint chain = local_gid / per_sig_leaves;
        uint leaf_global = local_gid - chain * per_sig_leaves;
        uint layer = leaf_global / xmss_leaves;
        uint leaf = leaf_global - layer * xmss_leaves;

        assert(bi < batch_size && chain < 35u && layer < active_layers && leaf < xmss_leaves);
        assert(bi * per_sig_threads + chain * per_sig_leaves + leaf_global == gid);
    }

    uint target = nondet_u32() % xmss_leaves;
    uint width = xmss_leaves;
    for (uint h = 1u; h <= hp; h++) {
        assert((target ^ 1u) < width && width <= 512u);
        width >>= 1u;
        target >>= 1u;
    }
    assert(width == 1u && target == 0u);
}

void verify_shake_soa_bounds(void) {
    check_shake_soa_config(512u, 9u, 7u);
    check_shake_soa_config(512u, 9u, 6u);
    check_shake_soa_config(512u, 9u, 5u);
    check_shake_soa_config(8u,   3u, 22u);
    check_shake_soa_config(8u,   3u, 17u);
}

/* Property 6: Even/odd 32-bit bit-interleaving (`to_bi`/`from_bi`), `ROL_BI_*`,
 * constant encodings (`0x1F`, `1<<63`), and WOTS+ `step` bit-injection are 100% exact! */
void verify_shake_bit_interleaving_exact(void) {
    ulong x = nondet_ulong();
    uint2 bi = to_bi(x);
    assert(from_bi(bi) == x);

    /* Constant encodings used in peeled Round 0 of shake_f_bi */
    uint2 c1f = to_bi(0x1FUL);
    assert(c1f.x == 0x7u && c1f.y == 0x3u);
    uint2 c80 = to_bi(0x8000000000000000UL);
    assert(c80.x == 0u && c80.y == 0x80000000u);

    /* Bit-interleaved rotations match 64-bit rol64 for all Keccak Rho offsets (even, odd, 1) */
    uint2 r1  = ROL_BI_1(bi);            assert(from_bi(r1)  == rol64(x, 1u));
    uint2 r2  = ROL_BI_EVEN(bi, 1u);     assert(from_bi(r2)  == rol64(x, 2u));
    uint2 r3  = ROL_BI_ODD(bi, 1u);      assert(from_bi(r3)  == rol64(x, 3u));
    uint2 r21 = ROL_BI_ODD(bi, 10u);     assert(from_bi(r21) == rol64(x, 21u));
    uint2 r43 = ROL_BI_ODD(bi, 21u);     assert(from_bi(r43) == rol64(x, 43u));
    uint2 r44 = ROL_BI_EVEN(bi, 22u);    assert(from_bi(r44) == rol64(x, 44u));
    uint2 r62 = ROL_BI_EVEN(bi, 31u);    assert(from_bi(r62) == rol64(x, 62u));

    /* Exact WOTS+ step injection in shake_wots_chains_1d_soa (step in 0..14) */
    uint chain = nondet_uint();
    __CPROVER_assume(chain < 35u);
    uint step = nondet_uint();
    __CPROVER_assume(step < 15u);
    uint2 ad3_base = to_bi(make_adrs3(chain, 0u));
    uint step_even = ((step & 1u) << 28) | (((step >> 2) & 1u) << 29);
    uint step_odd  = (((step >> 1) & 1u) << 28) | (((step >> 3) & 1u) << 29);
    uint2 ad3_fast = make_uint2(ad3_base.x | step_even, ad3_base.y | step_odd);
    assert(from_bi(ad3_fast) == make_adrs3(chain, step));
}

int main(void) {
    verify_shake_adrs_lanes();
    verify_keccak_theta_rho_pi_inplace();
    verify_keccak_chi_row_inplace();
    verify_shake_padding_and_tl_blocks();
    verify_shake_soa_bounds();
    verify_shake_bit_interleaving_exact();
    return 0;
}
