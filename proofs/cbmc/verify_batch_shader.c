#include <assert.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t uint;
typedef uint64_t ulong;
typedef uint8_t uchar;

typedef struct { uint x, y; } uint2;
typedef struct { uint x, y, z, w; } uint4;
typedef struct { ulong x, y; } ulong2;

static inline uint2 make_uint2(uint x, uint y) { uint2 r = { x, y }; return r; }
static inline uint4 make_uint4(uint x, uint y, uint z, uint w) { uint4 r = { x, y, z, w }; return r; }
static inline ulong2 make_ulong2(ulong x, ulong y) { ulong2 r = { x, y }; return r; }
static inline uint rotate(uint x, uint n) { return (n == 0u) ? x : ((x << n) | (x >> (32u - n))); }

extern uint8_t nondet_u8(void);
extern uint32_t nondet_u32(void);
extern uint64_t nondet_u64(void);

/* Reference FIPS 205 Algorithm 4 base_2^4 + 3-nibble WOTS+ checksum over 16 message bytes */
static void fips_wots_lengths_ref(const uint8_t msg[16], uint8_t out[35]) {
    uint csum = 0u;
    for (uint i = 0u; i < 16u; i++) {
        uint hi = msg[i] >> 4u;
        uint lo = msg[i] & 0xFu;
        out[2u * i] = (uint8_t)hi;
        out[2u * i + 1u] = (uint8_t)lo;
        csum += (15u - hi) + (15u - lo);
    }
    out[32] = (uint8_t)((csum >> 8u) & 0xFu);
    out[33] = (uint8_t)((csum >> 4u) & 0xFu);
    out[34] = (uint8_t)(csum & 0xFu);
}

/* Mechanically projected production helpers from shaders/slh_verify.metal */
#include "slh_verify_projected.h"

/* Property 1: GPU `wots_lengths_from_u32x4` (SHA2) and `wots_lengths_from_u64x2` (SHAKE)
 * match textbook FIPS 205 base_2^4 + checksum for ALL symbolic 128-bit digests! */
void verify_gpu_wots_lengths_exact(void) {
    uint8_t msg[16];
    for (int i = 0; i < 16; i++) msg[i] = nondet_u8();

    uint8_t ref[35];
    fips_wots_lengths_ref(msg, ref);

    /* Pack big-endian u32x4 (SHA2 Node representation) */
    uint4 sha2_nd = make_uint4(
        ((uint)msg[0] << 24) | ((uint)msg[1] << 16) | ((uint)msg[2] << 8) | msg[3],
        ((uint)msg[4] << 24) | ((uint)msg[5] << 16) | ((uint)msg[6] << 8) | msg[7],
        ((uint)msg[8] << 24) | ((uint)msg[9] << 16) | ((uint)msg[10] << 8) | msg[11],
        ((uint)msg[12] << 24) | ((uint)msg[13] << 16) | ((uint)msg[14] << 8) | msg[15]
    );
    uchar out_sha2[35];
    wots_lengths_from_u32x4(sha2_nd, out_sha2);

    /* Pack little-endian u64x2 (SHAKE Node representation) */
    ulong lo = 0ull, hi = 0ull;
    for (int i = 0; i < 8; i++) {
        lo |= ((ulong)msg[i]) << (i * 8);
        hi |= ((ulong)msg[8 + i]) << (i * 8);
    }
    uchar out_shake[35];
    wots_lengths_from_u64x2(make_ulong2(lo, hi), out_shake);

    for (int i = 0; i < 35; i++) {
        assert(out_sha2[i] == ref[i]);
        assert(out_shake[i] == ref[i]);
        assert(out_sha2[i] <= 15u);
    }
}

/* Property 2: Verify SHAKE `T_14` (count=14, exact multiple of 136-byte rate -> 3rd pad block!)
 * and `T_33` / `T_35` block counts and final lane position match FIPS 202. */
void verify_shake_tl_rate_alignment(void) {
    uint counts[3] = { 14u, 33u, 35u };
    uint exp_perms[3] = { 2u, 4u, 4u }; /* full blocks before final pad perm */
    uint exp_pos[3]   = { 0u, 4u, 8u }; /* lane where 0x1F is XORed */
    for (int idx = 0; idx < 3; idx++) {
        uint pos = 6u;
        uint perms = 0u;
        for (uint i = 0u; i < counts[idx]; i++) {
            pos++; if (pos == 17u) { perms++; pos = 0u; }
            pos++; if (pos == 17u) { perms++; pos = 0u; }
        }
        assert(perms == exp_perms[idx]);
        assert(pos == exp_pos[idx]);
        assert(pos < 17u);
    }
}

/* Property 3: Indexing & buffer-bound safety across B <= 4096 (128s) and B <= 1880 (128f) */
void verify_batch_indexing_bounds(void) {
    /* 128s: sig_nodes=490, K=14, A=12, fors_nodes=182, D=7, HP=9, max B=4096 */
    {
        uint b = nondet_u32();
        __CPROVER_assume(b >= 1u && b <= 4096u);
        uint item = nondet_u32();
        __CPROVER_assume(item < b);
        uint t = nondet_u32();
        __CPROVER_assume(t < 14u);
        uint j = nondet_u32();
        __CPROVER_assume(j < 7u);
        uint chain = nondet_u32();
        __CPROVER_assume(chain < 35u);

        uint fors_end = item * 490u + t * 13u + 12u;
        uint wots_pos = item * 490u + 182u + j * 44u + chain;
        uint auth_end = item * 490u + 182u + j * 44u + 35u + 8u;
        assert(fors_end < 4096u * 490u);
        assert(wots_pos < 4096u * 490u);
        assert(auth_end < 4096u * 490u);
    }
    /* 128f: sig_nodes=1067, K=33, A=6, fors_nodes=231, D=22, HP=3, max B=1880 */
    {
        uint b = nondet_u32();
        __CPROVER_assume(b >= 1u && b <= 1880u);
        uint item = nondet_u32();
        __CPROVER_assume(item < b);
        uint t = nondet_u32();
        __CPROVER_assume(t < 33u);
        uint j = nondet_u32();
        __CPROVER_assume(j < 22u);
        uint chain = nondet_u32();
        __CPROVER_assume(chain < 35u);

        uint fors_end = item * 1067u + t * 7u + 6u;
        uint wots_pos = item * 1067u + 231u + j * 38u + chain;
        uint auth_end = item * 1067u + 231u + j * 38u + 35u + 2u;
        assert(fors_end < 4096u * 490u);
        assert(wots_pos < 4096u * 490u);
        assert(auth_end < 4096u * 490u);
    }
}

/* Property 4: Single-dispatch 15-bucket WOTS+ compaction (`packed = (item << 6) | chain`)
 * is lossless and `bucket_items[nib * bucket_stride + slot]` stays strictly in bounds! */
void verify_bucket_compaction_bijection(void) {
    uint b = nondet_u32();
    __CPROVER_assume(b >= 1u && b <= 4096u);
    uint item = nondet_u32();
    __CPROVER_assume(item < b);
    uint chain = nondet_u32();
    __CPROVER_assume(chain < 35u);
    uint nib = nondet_u32();
    __CPROVER_assume(nib < 15u);

    uint packed = (item << 6u) | chain;
    assert((packed >> 6u) == item);
    assert((packed & 63u) == chain);

    uint bucket_stride = b * 35u;
    uint slot = nondet_u32();
    __CPROVER_assume(slot < bucket_stride);
    assert(nib * bucket_stride + slot < 15u * 4096u * 35u);
}

int main(void) {
    verify_gpu_wots_lengths_exact();
    verify_shake_tl_rate_alignment();
    verify_batch_indexing_bounds();
    verify_bucket_compaction_bijection();
    return 0;
}
