#include <metal_stdlib>
using namespace metal;

// NIST FIPS 205 SLH-DSA-SHAKE-128{s,f} Metal GPU Kernels.
// Pass 1 (`shake_wots_chains_1d_soa`): even/odd bit-interleaved 32-bit `uint2` Keccak-f[1600]
// with peeled Round-0 64-byte sparsity and truncated Round-23 output, kept bit-interleaved
// across all 15 WOTS+ chain steps (zero per-step conversions!).
// Passes 2-3 (`shake_wots_tl_1d_soa`, `shake_xmss_merkle_tg`): 31-register in-place 64-bit Keccak.

struct ShakeGpuParams {
    ulong pk_seed[2];       // LE u64 lanes of PK.seed (16 B)
    ulong sk_seed[2];       // LE u64 lanes of SK.seed (16 B)
    uint xmss_leaves;       // 512 (128s) or 8 (128f)
    uint active_layers;     // <= 7 (128s) or <= 22 (128f)
    uint hp;                // 9 (128s) or 3 (128f)
    uint batch_size;        // 1 for single, 1..=16 for batch
    ulong layer_trees[24];
    uint layer_leaves[24];
    uint2 rc_bi[24];        // Pre-interleaved Keccak round constants (even bits in .x, odd in .y)
};

inline uint bswap32(uint v) {
    return ((v & 0x000000FFu) << 24)
         | ((v & 0x0000FF00u) << 8)
         | ((v & 0x00FF0000u) >> 8)
         | ((v & 0xFF000000u) >> 24);
}

inline ulong bswap64(ulong v) {
    uint lo = bswap32(uint(v));
    uint hi = bswap32(uint(v >> 32));
    return (ulong(lo) << 32) | ulong(hi);
}

inline ulong rol64(ulong x, uint n) {
    return (x << n) | (x >> (64u - n));
}

inline ulong make_adrs2(uint adrs_type, uint keypair) {
    return (ulong(adrs_type) << 24) | (ulong(bswap32(keypair)) << 32);
}

inline ulong make_adrs3(uint word6, uint word7) {
    return ulong(bswap32(word6)) | (ulong(bswap32(word7)) << 32);
}

// Hacker's Delight 32-bit unshuffle / shuffle for even/odd bit-interleaving of 64-bit lanes.
inline uint unshuffle32(uint x) {
    uint t;
    t = (x ^ (x >> 1)) & 0x22222222u; x = x ^ t ^ (t << 1);
    t = (x ^ (x >> 2)) & 0x0C0C0C0Cu; x = x ^ t ^ (t << 2);
    t = (x ^ (x >> 4)) & 0x00F000F0u; x = x ^ t ^ (t << 4);
    t = (x ^ (x >> 8)) & 0x0000FF00u; x = x ^ t ^ (t << 8);
    return x;
}

inline uint shuffle32(uint x) {
    uint t;
    t = (x ^ (x >> 8)) & 0x0000FF00u; x = x ^ t ^ (t << 8);
    t = (x ^ (x >> 4)) & 0x00F000F0u; x = x ^ t ^ (t << 4);
    t = (x ^ (x >> 2)) & 0x0C0C0C0Cu; x = x ^ t ^ (t << 2);
    t = (x ^ (x >> 1)) & 0x22222222u; x = x ^ t ^ (t << 1);
    return x;
}

inline uint2 to_bi(ulong v) {
    uint l = unshuffle32(uint(v));
    uint h = unshuffle32(uint(v >> 32));
    return uint2((l & 0xFFFFu) | (h << 16), (l >> 16) | (h & 0xFFFF0000u));
}

inline ulong from_bi(uint2 b) {
    uint l = shuffle32((b.x & 0xFFFFu) | (b.y << 16));
    uint h = shuffle32((b.x >> 16) | (b.y & 0xFFFF0000u));
    return ulong(l) | (ulong(h) << 32);
}

// Even/odd bit-interleaved 64-bit rotate left by compile-time constant `r` (0 < r < 64):
//   r = 2k     -> (rotate(x, k), rotate(y, k))
//   r = 2k + 1 -> (rotate(y, k + 1), rotate(x, k))
#define ROL_BI_EVEN(v, k) uint2(rotate((v).x, (k)), rotate((v).y, (k)))
#define ROL_BI_ODD(v, k)  uint2(rotate((v).y, (k) + 1u), rotate((v).x, (k)))
#define ROL_BI_1(v)       uint2(rotate((v).y, 1u), (v).x)

#define BI_CHI_ROW(r0, r1, r2, r3, r4) do { \
    uint2 _t0 = (r0) ^ ((~(r1)) & (r2)); \
    uint2 _t1 = (r1) ^ ((~(r2)) & (r3)); \
    (r2) = (r2) ^ ((~(r3)) & (r4)); \
    (r3) = (r3) ^ ((~(r4)) & (r0)); \
    (r4) = (r4) ^ ((~(r0)) & (r1)); \
    (r0) = _t0; (r1) = _t1; \
} while (0)

// Bit-interleaved 32-bit SHAKE256 64-byte F/PRF:
//   - Peeled Round 0 exploits 16 zero lanes (a9..a15 = 0, a17..a24 = 0)
//   - Rounds 1..22 use 32-bit native `rotate` + 3-input bitwise ops
//   - Truncated Round 23 computes ONLY lanes a0 and a1 (skips 21 Rho+Pi & 23 Chi ops!)
//   - Keeps input and output bit-interleaved so 15 WOTS+ chain steps need ZERO conversions!
inline void shake_f_bi(
    uint2 pk0, uint2 pk1,
    uint2 ad0, uint2 ad1, uint2 ad2, uint2 ad3,
    uint2 in0, uint2 in1,
    constant uint2* rc_bi,
    thread uint2& out0,
    thread uint2& out1
) {
    // --- Peeled Round 0 (a8 = to_bi(0x1F) = (7, 3), a16 = to_bi(1<<63) = (0, 0x80000000), others 0) ---
    uint2 c0 = pk0 ^ ad3;
    uint2 c1 = pk1 ^ in0 ^ uint2(0u, 0x80000000u);
    uint2 c2 = ad0 ^ in1;
    uint2 c3 = ad1 ^ uint2(0x7u, 0x3u);
    uint2 c4 = ad2;

    uint2 d0 = c4 ^ ROL_BI_1(c1);
    uint2 d1 = c0 ^ ROL_BI_1(c2);
    uint2 d2 = c1 ^ ROL_BI_1(c3);
    uint2 d3 = c2 ^ ROL_BI_1(c4);
    uint2 d4 = c3 ^ ROL_BI_1(c0);

    // Rho + Pi directly from sparse Round-0 state (a0..a7, a8=(7,3), a16=(0,0x80000000), rest 0):
    uint2 a0  = pk0 ^ d0;
    uint2 a1  = ROL_BI_EVEN(in0 ^ d1, 22u);                        // src 6, r=44
    uint2 a2  = ROL_BI_ODD(d2, 21u);                               // src 12 (0), r=43
    uint2 a3  = ROL_BI_ODD(d3, 10u);                               // src 18 (0), r=21
    uint2 a4  = ROL_BI_EVEN(d4, 7u);                               // src 24 (0), r=14
    uint2 a5  = ROL_BI_EVEN(ad1 ^ d3, 14u);                        // src 3, r=28
    uint2 a6  = ROL_BI_EVEN(d4, 10u);                              // src 9 (0), r=20
    uint2 a7  = ROL_BI_ODD(d0, 1u);                                // src 10 (0), r=3
    uint2 a8  = ROL_BI_ODD((uint2(0u, 0x80000000u) ^ d1), 22u);    // src 16, r=45
    uint2 a9  = ROL_BI_ODD(d2, 30u);                               // src 22 (0), r=61
    uint2 a10 = ROL_BI_1(pk1 ^ d1);                                // src 1, r=1
    uint2 a11 = ROL_BI_EVEN(in1 ^ d2, 3u);                         // src 7, r=6
    uint2 a12 = ROL_BI_ODD(d3, 12u);                               // src 13 (0), r=25
    uint2 a13 = ROL_BI_EVEN(d4, 4u);                               // src 19 (0), r=8
    uint2 a14 = ROL_BI_EVEN(d0, 9u);                               // src 20 (0), r=18
    uint2 a15 = ROL_BI_ODD(ad2 ^ d4, 13u);                         // src 4, r=27
    uint2 a16 = ROL_BI_EVEN(ad3 ^ d0, 18u);                        // src 5, r=36
    uint2 a17 = ROL_BI_EVEN(d1, 5u);                               // src 11 (0), r=10
    uint2 a18 = ROL_BI_ODD(d2, 7u);                                // src 17 (0), r=15
    uint2 a19 = ROL_BI_EVEN(d3, 28u);                              // src 23 (0), r=56
    uint2 a20 = ROL_BI_EVEN(ad0 ^ d2, 31u);                        // src 2, r=62
    uint2 a21 = ROL_BI_ODD((uint2(0x7u, 0x3u) ^ d3), 27u);         // src 8, r=55
    uint2 a22 = ROL_BI_ODD(d4, 19u);                               // src 14 (0), r=39
    uint2 a23 = ROL_BI_ODD(d0, 20u);                               // src 15 (0), r=41
    uint2 a24 = ROL_BI_EVEN(d1, 1u);                               // src 21 (0), r=2

    BI_CHI_ROW(a0, a1, a2, a3, a4);
    BI_CHI_ROW(a5, a6, a7, a8, a9);
    BI_CHI_ROW(a10, a11, a12, a13, a14);
    BI_CHI_ROW(a15, a16, a17, a18, a19);
    BI_CHI_ROW(a20, a21, a22, a23, a24);
    a0 ^= rc_bi[0];

    // --- Rounds 1..22 ---
    for (uint r = 1u; r < 23u; r++) {
        c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
        c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
        c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
        c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
        c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

        d0 = c4 ^ ROL_BI_1(c1);
        d1 = c0 ^ ROL_BI_1(c2);
        d2 = c1 ^ ROL_BI_1(c3);
        d3 = c2 ^ ROL_BI_1(c4);
        d4 = c3 ^ ROL_BI_1(c0);

        a0 ^= d0;
        uint2 t = a1;
        a1  = ROL_BI_EVEN(a6  ^ d1, 22u);
        a6  = ROL_BI_EVEN(a9  ^ d4, 10u);
        a9  = ROL_BI_ODD(a22 ^ d2, 30u);
        a22 = ROL_BI_ODD(a14 ^ d4, 19u);
        a14 = ROL_BI_EVEN(a20 ^ d0, 9u);
        a20 = ROL_BI_EVEN(a2  ^ d2, 31u);
        a2  = ROL_BI_ODD(a12 ^ d2, 21u);
        a12 = ROL_BI_ODD(a13 ^ d3, 12u);
        a13 = ROL_BI_EVEN(a19 ^ d4, 4u);
        a19 = ROL_BI_EVEN(a23 ^ d3, 28u);
        a23 = ROL_BI_ODD(a15 ^ d0, 20u);
        a15 = ROL_BI_ODD(a4  ^ d4, 13u);
        a4  = ROL_BI_EVEN(a24 ^ d4, 7u);
        a24 = ROL_BI_EVEN(a21 ^ d1, 1u);
        a21 = ROL_BI_ODD(a8  ^ d3, 27u);
        a8  = ROL_BI_ODD(a16 ^ d1, 22u);
        a16 = ROL_BI_EVEN(a5  ^ d0, 18u);
        a5  = ROL_BI_EVEN(a3  ^ d3, 14u);
        a3  = ROL_BI_ODD(a18 ^ d3, 10u);
        a18 = ROL_BI_ODD(a17 ^ d2, 7u);
        a17 = ROL_BI_EVEN(a11 ^ d1, 5u);
        a11 = ROL_BI_EVEN(a7  ^ d2, 3u);
        a7  = ROL_BI_ODD(a10 ^ d0, 1u);
        a10 = ROL_BI_1(t ^ d1);

        BI_CHI_ROW(a0, a1, a2, a3, a4);
        BI_CHI_ROW(a5, a6, a7, a8, a9);
        BI_CHI_ROW(a10, a11, a12, a13, a14);
        BI_CHI_ROW(a15, a16, a17, a18, a19);
        BI_CHI_ROW(a20, a21, a22, a23, a24);
        a0 ^= rc_bi[r];
    }

    // --- Truncated Round 23: compute ONLY final output lanes a0 and a1! ---
    c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
    c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
    c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
    c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
    c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

    d0 = c4 ^ ROL_BI_1(c1);
    d1 = c0 ^ ROL_BI_1(c2);
    d2 = c1 ^ ROL_BI_1(c3);
    d3 = c2 ^ ROL_BI_1(c4);

    uint2 b0 = a0 ^ d0;
    uint2 b1 = ROL_BI_EVEN(a6  ^ d1, 22u);
    uint2 b2 = ROL_BI_ODD(a12 ^ d2, 21u);
    uint2 b3 = ROL_BI_ODD(a18 ^ d3, 10u);

    out0 = (b0 ^ ((~b1) & b2)) ^ rc_bi[23];
    out1 = b1 ^ ((~b2) & b3);
}

// 31-register in-place Keccak-f[1600] permutation for 64-bit T_35 and Merkle passes.
inline void keccak_f1600_reg(thread ulong* st, constant ulong* rc) {
    ulong a0  = st[0],  a1  = st[1],  a2  = st[2],  a3  = st[3],  a4  = st[4];
    ulong a5  = st[5],  a6  = st[6],  a7  = st[7],  a8  = st[8],  a9  = st[9];
    ulong a10 = st[10], a11 = st[11], a12 = st[12], a13 = st[13], a14 = st[14];
    ulong a15 = st[15], a16 = st[16], a17 = st[17], a18 = st[18], a19 = st[19];
    ulong a20 = st[20], a21 = st[21], a22 = st[22], a23 = st[23], a24 = st[24];

    for (uint r = 0u; r < 24u; r++) {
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

        ulong t0, t1;
        t0 = a0 ^ ((~a1) & a2); t1 = a1 ^ ((~a2) & a3);
        a2 = a2 ^ ((~a3) & a4); a3 = a3 ^ ((~a4) & a0); a4 = a4 ^ ((~a0) & a1);
        a0 = t0; a1 = t1;

        t0 = a5 ^ ((~a6) & a7); t1 = a6 ^ ((~a7) & a8);
        a7 = a7 ^ ((~a8) & a9); a8 = a8 ^ ((~a9) & a5); a9 = a9 ^ ((~a5) & a6);
        a5 = t0; a6 = t1;

        t0 = a10 ^ ((~a11) & a12); t1 = a11 ^ ((~a12) & a13);
        a12 = a12 ^ ((~a13) & a14); a13 = a13 ^ ((~a14) & a10); a14 = a14 ^ ((~a10) & a11);
        a10 = t0; a11 = t1;

        t0 = a15 ^ ((~a16) & a17); t1 = a16 ^ ((~a17) & a18);
        a17 = a17 ^ ((~a18) & a19); a18 = a18 ^ ((~a19) & a15); a19 = a19 ^ ((~a15) & a16);
        a15 = t0; a16 = t1;

        t0 = a20 ^ ((~a21) & a22); t1 = a21 ^ ((~a22) & a23);
        a22 = a22 ^ ((~a23) & a24); a23 = a23 ^ ((~a24) & a20); a24 = a24 ^ ((~a20) & a21);
        a20 = t0; a21 = t1;

        a0 ^= rc[r];
    }

    st[0]  = a0;  st[1]  = a1;  st[2]  = a2;  st[3]  = a3;  st[4]  = a4;
    st[5]  = a5;  st[6]  = a6;  st[7]  = a7;  st[8]  = a8;  st[9]  = a9;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

// 32-bit even/odd bit-interleaved full 24-round Keccak-f[1600] (noinline -> zero spill, ~1.8x faster than 64-bit on AGX!)
__attribute__((noinline)) static void keccak_f1600_bi(thread uint2 s[25], constant uint2* rc_bi) {
    for (uint r = 0u; r < 24u; r++) {
        uint2 c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
        uint2 c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
        uint2 c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
        uint2 c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
        uint2 c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];

        uint2 d0 = c4 ^ ROL_BI_1(c1);
        uint2 d1 = c0 ^ ROL_BI_1(c2);
        uint2 d2 = c1 ^ ROL_BI_1(c3);
        uint2 d3 = c2 ^ ROL_BI_1(c4);
        uint2 d4 = c3 ^ ROL_BI_1(c0);

        s[0] ^= d0;
        uint2 t = s[1];
        s[1]  = ROL_BI_EVEN(s[6]  ^ d1, 22u);
        s[6]  = ROL_BI_EVEN(s[9]  ^ d4, 10u);
        s[9]  = ROL_BI_ODD(s[22] ^ d2, 30u);
        s[22] = ROL_BI_ODD(s[14] ^ d4, 19u);
        s[14] = ROL_BI_EVEN(s[20] ^ d0, 9u);
        s[20] = ROL_BI_EVEN(s[2]  ^ d2, 31u);
        s[2]  = ROL_BI_ODD(s[12] ^ d2, 21u);
        s[12] = ROL_BI_ODD(s[13] ^ d3, 12u);
        s[13] = ROL_BI_EVEN(s[19] ^ d4, 4u);
        s[19] = ROL_BI_EVEN(s[23] ^ d3, 28u);
        s[23] = ROL_BI_ODD(s[15] ^ d0, 20u);
        s[15] = ROL_BI_ODD(s[4]  ^ d4, 13u);
        s[4]  = ROL_BI_EVEN(s[24] ^ d4, 7u);
        s[24] = ROL_BI_EVEN(s[21] ^ d1, 1u);
        s[21] = ROL_BI_ODD(s[8]  ^ d3, 27u);
        s[8]  = ROL_BI_ODD(s[16] ^ d1, 22u);
        s[16] = ROL_BI_EVEN(s[5]  ^ d0, 18u);
        s[5]  = ROL_BI_EVEN(s[3]  ^ d3, 14u);
        s[3]  = ROL_BI_ODD(s[18] ^ d3, 10u);
        s[18] = ROL_BI_ODD(s[17] ^ d2, 7u);
        s[17] = ROL_BI_EVEN(s[11] ^ d1, 5u);
        s[11] = ROL_BI_EVEN(s[7]  ^ d2, 3u);
        s[7]  = ROL_BI_ODD(s[10] ^ d0, 1u);
        s[10] = ROL_BI_1(t ^ d1);

        BI_CHI_ROW(s[0],  s[1],  s[2],  s[3],  s[4]);
        BI_CHI_ROW(s[5],  s[6],  s[7],  s[8],  s[9]);
        BI_CHI_ROW(s[10], s[11], s[12], s[13], s[14]);
        BI_CHI_ROW(s[15], s[16], s[17], s[18], s[19]);
        BI_CHI_ROW(s[20], s[21], s[22], s[23], s[24]);
        s[0] ^= rc_bi[r];
    }
}

static inline void shake_h_bi(
    uint2 pk0, uint2 pk1, uint2 ad0, uint2 ad1, uint2 ad2,
    uint2 ad3, uint2 l0, uint2 l1, uint2 r0, uint2 r1,
    constant uint2* rc_bi,
    thread uint2& out0,
    thread uint2& out1
) {
    uint2 s[25];
    s[0] = pk0; s[1] = pk1;
    s[2] = ad0; s[3] = ad1; s[4] = ad2; s[5] = ad3;
    s[6] = l0;  s[7] = l1;
    s[8] = r0;  s[9] = r1;
    s[10] = uint2(0x7u, 0x3u); // to_bi(0x1FUL)
    for (uint i = 11u; i < 25u; i++) s[i] = uint2(0u, 0u);
    s[16] = uint2(0u, 0x80000000u); // to_bi(1UL << 63)
    keccak_f1600_bi(s, rc_bi);
    out0 = s[0];
    out1 = s[1];
}

inline ulong2 shake_f_reg(
    constant ShakeGpuParams& p,
    ulong ad0, ulong ad1, ulong ad2, ulong ad3,
    ulong2 inp,
    constant ulong* rc
) {
    ulong st[25];
    st[0] = p.pk_seed[0]; st[1] = p.pk_seed[1];
    st[2] = ad0; st[3] = ad1; st[4] = ad2; st[5] = ad3;
    st[6] = inp.x; st[7] = inp.y;
    st[8] = 0x1FUL;
    for (uint i = 9u; i < 25u; i++) st[i] = 0UL;
    st[16] = 0x8000000000000000UL;
    keccak_f1600_reg(st, rc);
    return ulong2(st[0], st[1]);
}

inline ulong2 shake_h_reg(
    constant ShakeGpuParams& p,
    ulong ad0, ulong ad1, ulong ad2, ulong ad3,
    ulong2 left, ulong2 right,
    constant ulong* rc
) {
    ulong st[25];
    st[0] = p.pk_seed[0]; st[1] = p.pk_seed[1];
    st[2] = ad0; st[3] = ad1; st[4] = ad2; st[5] = ad3;
    st[6] = left.x; st[7] = left.y;
    st[8] = right.x; st[9] = right.y;
    st[10] = 0x1FUL;
    for (uint i = 11u; i < 25u; i++) st[i] = 0UL;
    st[16] = 0x8000000000000000UL;
    keccak_f1600_reg(st, rc);
    return ulong2(st[0], st[1]);
}

// Pass 1: 1D SoA coalesced WOTS+ chains (bit-interleaved 32-bit Keccak-f[1600]!)
kernel void shake_wots_chains_1d_soa(
    constant ShakeGpuParams* params_arr [[buffer(0)]],
    constant ulong* rc [[buffer(1)]],
    device ulong2* wots_ends [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)rc;
    uint per_sig_leaves = params_arr[0].active_layers * params_arr[0].xmss_leaves;
    uint per_sig_threads = per_sig_leaves * 35u;
    uint total_threads = params_arr[0].batch_size * per_sig_threads;
    if (gid >= total_threads) return;

    uint bi = gid / per_sig_threads;
    uint rem = gid - bi * per_sig_threads;
    uint chain = rem / per_sig_leaves;
    uint leaf_idx = rem - chain * per_sig_leaves;

    constant ShakeGpuParams& p = params_arr[bi];
    uint layer = leaf_idx / p.xmss_leaves;
    uint leaf = leaf_idx - layer * p.xmss_leaves;
    ulong tree = p.layer_trees[layer];

    uint2 pk0 = to_bi(p.pk_seed[0]);
    uint2 pk1 = to_bi(p.pk_seed[1]);
    uint2 ad0 = to_bi(ulong(layer) << 24);
    uint2 ad1 = to_bi(bswap64(tree));
    uint2 ad2_prf  = to_bi(make_adrs2(5u, leaf));
    uint2 ad2_hash = to_bi(make_adrs2(0u, leaf));
    uint2 ad3_base = to_bi(make_adrs3(chain, 0u));

    uint2 v0, v1;
    // WOTS_PRF (adrs_type = 5, word7 = 0)
    shake_f_bi(pk0, pk1, ad0, ad1, ad2_prf, ad3_base,
               to_bi(p.sk_seed[0]), to_bi(p.sk_seed[1]), p.rc_bi, v0, v1);

    // 15 WOTS_HASH steps (adrs_type = 0, word7 = step = 0..14), kept bit-interleaved!
    // Note: step in 0..14 occupies byte 31 of ADRS = bits 56..63 of ad3 (only 4 bits 56..59!):
    //   bit 56 (even bit 28) -> (step & 1) << 28
    //   bit 57 (odd  bit 28) -> ((step >> 1) & 1) << 28
    //   bit 58 (even bit 29) -> ((step >> 2) & 1) << 29
    //   bit 59 (odd  bit 29) -> ((step >> 3) & 1) << 29
    for (uint step = 0u; step < 15u; step++) {
        uint step_even = ((step & 1u) << 28) | (((step >> 2) & 1u) << 29);
        uint step_odd  = (((step >> 1) & 1u) << 28) | (((step >> 3) & 1u) << 29);
        uint2 ad3 = uint2(ad3_base.x | step_even, ad3_base.y | step_odd);
        shake_f_bi(pk0, pk1, ad0, ad1, ad2_hash, ad3, v0, v1, p.rc_bi, v0, v1);
    }

    // Store bit-interleaved directly (StorageModePrivate) -> zero from_bi/to_bi between Pass 1 & Pass 2!
    wots_ends[gid] = ulong2(
        ulong(v0.x) | (ulong(v0.y) << 32),
        ulong(v1.x) | (ulong(v1.y) << 32)
    );
}

// Pass 2: 1D SoA coalesced T_35 (5 Keccak-f[1600] permutations per leaf!)
kernel void shake_wots_tl_1d_soa(
    constant ShakeGpuParams* params_arr [[buffer(0)]],
    constant ulong* rc [[buffer(1)]],
    device const ulong2* wots_ends [[buffer(2)]],
    device ulong2* xmss_leaves_out [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint per_sig_leaves = params_arr[0].active_layers * params_arr[0].xmss_leaves;
    uint total_leaves = params_arr[0].batch_size * per_sig_leaves;
    if (gid >= total_leaves) return;

    uint bi = gid / per_sig_leaves;
    uint leaf_idx = gid - bi * per_sig_leaves;
    constant ShakeGpuParams& p = params_arr[bi];
    uint layer = leaf_idx / p.xmss_leaves;
    uint leaf = leaf_idx - layer * p.xmss_leaves;
    ulong tree = p.layer_trees[layer];

    uint base_off = bi * (per_sig_leaves * 35u) + leaf_idx;

    uint2 st[25];
    for (uint i = 0u; i < 25u; i++) st[i] = uint2(0u, 0u);

    st[0] = to_bi(p.pk_seed[0]);
    st[1] = to_bi(p.pk_seed[1]);
    st[2] = to_bi(ulong(layer) << 24);
    st[3] = to_bi(bswap64(tree));
    st[4] = to_bi(make_adrs2(1u, leaf));
    st[5] = uint2(0u, 0u);

    #define LD_END_BI(idx, out0, out1) do { \
        ulong2 _raw = wots_ends[base_off + (idx) * per_sig_leaves]; \
        (out0) = uint2(uint(_raw.x), uint(_raw.x >> 32)); \
        (out1) = uint2(uint(_raw.y), uint(_raw.y >> 32)); \
    } while (0)

    uint2 e0, e1, n5_0, n5_1, n22_0, n22_1;
    // Block 0: header(6) + nodes 0..4 (10) + node 5.x (1) = 17 lanes
    LD_END_BI(0u, e0, e1);  st[6]  ^= e0; st[7]  ^= e1;
    LD_END_BI(1u, e0, e1);  st[8]  ^= e0; st[9]  ^= e1;
    LD_END_BI(2u, e0, e1);  st[10] ^= e0; st[11] ^= e1;
    LD_END_BI(3u, e0, e1);  st[12] ^= e0; st[13] ^= e1;
    LD_END_BI(4u, e0, e1);  st[14] ^= e0; st[15] ^= e1;
    LD_END_BI(5u, n5_0, n5_1); st[16] ^= n5_0;
    keccak_f1600_bi(st, p.rc_bi);

    // Block 1: node 5.y (1) + nodes 6..13 (16) = 17 lanes
    st[0] ^= n5_1;
    LD_END_BI(6u, e0, e1);  st[1]  ^= e0; st[2]  ^= e1;
    LD_END_BI(7u, e0, e1);  st[3]  ^= e0; st[4]  ^= e1;
    LD_END_BI(8u, e0, e1);  st[5]  ^= e0; st[6]  ^= e1;
    LD_END_BI(9u, e0, e1);  st[7]  ^= e0; st[8]  ^= e1;
    LD_END_BI(10u, e0, e1); st[9]  ^= e0; st[10] ^= e1;
    LD_END_BI(11u, e0, e1); st[11] ^= e0; st[12] ^= e1;
    LD_END_BI(12u, e0, e1); st[13] ^= e0; st[14] ^= e1;
    LD_END_BI(13u, e0, e1); st[15] ^= e0; st[16] ^= e1;
    keccak_f1600_bi(st, p.rc_bi);

    // Block 2: nodes 14..21 (16) + node 22.x (1) = 17 lanes
    LD_END_BI(14u, e0, e1); st[0]  ^= e0; st[1]  ^= e1;
    LD_END_BI(15u, e0, e1); st[2]  ^= e0; st[3]  ^= e1;
    LD_END_BI(16u, e0, e1); st[4]  ^= e0; st[5]  ^= e1;
    LD_END_BI(17u, e0, e1); st[6]  ^= e0; st[7]  ^= e1;
    LD_END_BI(18u, e0, e1); st[8]  ^= e0; st[9]  ^= e1;
    LD_END_BI(19u, e0, e1); st[10] ^= e0; st[11] ^= e1;
    LD_END_BI(20u, e0, e1); st[12] ^= e0; st[13] ^= e1;
    LD_END_BI(21u, e0, e1); st[14] ^= e0; st[15] ^= e1;
    LD_END_BI(22u, n22_0, n22_1); st[16] ^= n22_0;
    keccak_f1600_bi(st, p.rc_bi);

    // Block 3: node 22.y (1) + nodes 23..30 (16) = 17 lanes
    st[0] ^= n22_1;
    LD_END_BI(23u, e0, e1); st[1]  ^= e0; st[2]  ^= e1;
    LD_END_BI(24u, e0, e1); st[3]  ^= e0; st[4]  ^= e1;
    LD_END_BI(25u, e0, e1); st[5]  ^= e0; st[6]  ^= e1;
    LD_END_BI(26u, e0, e1); st[7]  ^= e0; st[8]  ^= e1;
    LD_END_BI(27u, e0, e1); st[9]  ^= e0; st[10] ^= e1;
    LD_END_BI(28u, e0, e1); st[11] ^= e0; st[12] ^= e1;
    LD_END_BI(29u, e0, e1); st[13] ^= e0; st[14] ^= e1;
    LD_END_BI(30u, e0, e1); st[15] ^= e0; st[16] ^= e1;
    keccak_f1600_bi(st, p.rc_bi);

    // Block 4: nodes 31..34 (8) + SHAKE256 pad at lane 8 and 16
    LD_END_BI(31u, e0, e1); st[0] ^= e0; st[1] ^= e1;
    LD_END_BI(32u, e0, e1); st[2] ^= e0; st[3] ^= e1;
    LD_END_BI(33u, e0, e1); st[4] ^= e0; st[5] ^= e1;
    LD_END_BI(34u, e0, e1); st[6] ^= e0; st[7] ^= e1;
    #undef LD_END_BI
    st[8]  ^= uint2(0x7u, 0x3u);
    st[16] ^= uint2(0u, 0x80000000u);
    keccak_f1600_bi(st, p.rc_bi);

    // Keep bit-interleaved in StorageModePrivate buf_xmss_leaves -> zero from_bi/to_bi before Pass 3!
    xmss_leaves_out[gid] = ulong2(
        ulong(st[0].x) | (ulong(st[0].y) << 32),
        ulong(st[1].x) | (ulong(st[1].y) << 32)
    );
}

// Pass 3: In-encoder XMSS Merkle reduction in 8 KB threadgroup memory.
kernel void shake_xmss_merkle_tg(
    constant ShakeGpuParams* params_arr [[buffer(0)]],
    constant ulong* rc [[buffer(1)]],
    device const ulong2* xmss_leaves_in [[buffer(2)]],
    device ulong2* xmss_roots_out [[buffer(3)]],
    device ulong2* xmss_auths_out [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint active_layers = params_arr[0].active_layers;
    uint bi = tgid / active_layers;
    uint layer = tgid - bi * active_layers;
    constant ShakeGpuParams& p = params_arr[bi];

    uint n_leaves = p.xmss_leaves;
    uint hp = p.hp;
    uint leaf_base = (bi * active_layers + layer) * n_leaves;

    threadgroup uint2 nodes0[512];
    threadgroup uint2 nodes1[512];
    for (uint i = tid; i < n_leaves; i += tg_size) {
        ulong2 raw = xmss_leaves_in[leaf_base + i];
        nodes0[i] = uint2(uint(raw.x), uint(raw.x >> 32));
        nodes1[i] = uint2(uint(raw.y), uint(raw.y >> 32));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 pk0 = to_bi(p.pk_seed[0]);
    uint2 pk1 = to_bi(p.pk_seed[1]);
    uint2 ad0 = to_bi(ulong(layer) << 24);
    uint2 ad1 = to_bi(bswap64(p.layer_trees[layer]));
    uint2 ad2 = to_bi(make_adrs2(2u, 0u));
    uint target = p.layer_leaves[layer];
    uint width = n_leaves;
    uint auth_base = (bi * active_layers + layer) * hp;

    for (uint h = 1u; width > 1u; h++) {
        if (tid == 0u) {
            uint sib = target ^ 1u;
            xmss_auths_out[auth_base + (h - 1u)] = ulong2(from_bi(nodes0[sib]), from_bi(nodes1[sib]));
        }
        uint next_w = width >> 1u;
        uint2 p0 = uint2(0u, 0u);
        uint2 p1 = uint2(0u, 0u);
        if (tid < next_w) {
            shake_h_bi(
                pk0, pk1, ad0, ad1, ad2, to_bi(make_adrs3(h, tid)),
                nodes0[2u * tid], nodes1[2u * tid],
                nodes0[2u * tid + 1u], nodes1[2u * tid + 1u],
                p.rc_bi, p0, p1
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < next_w) {
            nodes0[tid] = p0;
            nodes1[tid] = p1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        width = next_w;
        target >>= 1u;
    }

    if (tid == 0u) {
        xmss_roots_out[bi * active_layers + layer] = ulong2(from_bi(nodes0[0]), from_bi(nodes1[0]));
    }
}
