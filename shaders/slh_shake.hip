// Wave32 AMD ROCm/HIP shader (zero external headers; compiles via hiprtc).
struct __align__(8) u32x2 {
    uint x, y;
    __device__ __forceinline__ u32x2() = default;
    __device__ __forceinline__ u32x2(uint a, uint b) : x(a), y(b) {}
};
struct __align__(16) u32x4 {
    uint x, y, z, w;
    __device__ __forceinline__ u32x4() = default;
    __device__ __forceinline__ explicit u32x4(uint v) : x(v), y(v), z(v), w(v) {}
    __device__ __forceinline__ u32x4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
};
struct __align__(16) u64x2 {
    ulong x, y;
    __device__ __forceinline__ u64x2() = default;
    __device__ __forceinline__ explicit u64x2(ulong v) : x(v), y(v) {}
    __device__ __forceinline__ u64x2(ulong a, ulong b) : x(a), y(b) {}
};

__device__ __forceinline__ u32x2 operator^(u32x2 a, u32x2 b) { return u32x2(a.x ^ b.x, a.y ^ b.y); }
__device__ __forceinline__ u32x2 operator&(u32x2 a, u32x2 b) { return u32x2(a.x & b.x, a.y & b.y); }
__device__ __forceinline__ u32x2 operator~(u32x2 a) { return u32x2(~a.x, ~a.y); }
__device__ __forceinline__ u32x2& operator^=(u32x2& a, u32x2 b) { a.x ^= b.x; a.y ^= b.y; return a; }

__device__ __forceinline__ uint hip_rotl32(uint x, uint n) {
    return (x << n) | (x >> (32u - n));
}


// NIST FIPS 205 SLH-DSA-SHAKE-128{s,f} Metal GPU Kernels.
// Pass 1 (`shake_wots_chains_1d_soa`): even/odd bit-interleaved 32-bit `u32x2` Keccak-f[1600]
// with peeled Round-0 64-byte sparsity and truncated Round-23 output, kept bit-interleaved
// across all 15 WOTS+ chain steps (zero per-step conversions!).
// Pass 2 (`shake_wots_tl_1d_soa`): 32-bit `u32x2` bit-interleaved T_35 (reads Pass 1 bit-interleaved output directly).
// Pass 3 (`shake_xmss_merkle_tg`): 32-bit `u32x2` bit-interleaved H (peeled R0 + truncated R23) in LDS.

struct ShakeGpuParams {
    ulong pk_seed[2];       // LE u64 lanes of PK.seed (16 B)
    ulong sk_seed[2];       // LE u64 lanes of SK.seed (16 B)
    uint xmss_leaves;       // 512 (128s) or 8 (128f)
    uint active_layers;     // <= 7 (128s) or <= 22 (128f)
    uint hp;                // 9 (128s) or 3 (128f)
    uint batch_size;        // 1 for single, 1..=16 for batch
    ulong layer_trees[24];
    uint layer_leaves[24];
    u32x2 rc_bi[24];        // Pre-interleaved Keccak round constants (even bits in .x, odd in .y)
    u32x2 pk_seed_bi[2];    // Pre-interleaved wave-uniform PK.seed
    u32x2 sk_seed_bi[2];    // Pre-interleaved wave-uniform SK.seed
    uint gpu_total_leaves;  // Total WOTS+ leaves per sig on GPU (supports fractional layer split!)
    uint split_half_merkle; // 1 => extra block `active_layers` reduces lower half (xmss_leaves/2) of split layer
};

__device__ __forceinline__ uint bswap32(uint v) {
    return ((v & 0x000000FFu) << 24)
         | ((v & 0x0000FF00u) << 8)
         | ((v & 0x00FF0000u) >> 8)
         | ((v & 0xFF000000u) >> 24);
}

__device__ __forceinline__ ulong bswap64(ulong v) {
    uint lo = bswap32(uint(v));
    uint hi = bswap32(uint(v >> 32));
    return (ulong(lo) << 32) | ulong(hi);
}

__device__ __forceinline__ ulong rol64(ulong x, uint n) {
    return (x << n) | (x >> (64u - n));
}

__device__ __forceinline__ ulong make_adrs2(uint adrs_type, uint keypair) {
    return (ulong(adrs_type) << 24) | (ulong(bswap32(keypair)) << 32);
}

__device__ __forceinline__ ulong make_adrs3(uint word6, uint word7) {
    return ulong(bswap32(word6)) | (ulong(bswap32(word7)) << 32);
}

// Hacker's Delight 32-bit unshuffle / shuffle for even/odd bit-interleaving of 64-bit lanes.
__device__ __forceinline__ uint unshuffle32(uint x) {
    uint t;
    t = (x ^ (x >> 1)) & 0x22222222u; x = x ^ t ^ (t << 1);
    t = (x ^ (x >> 2)) & 0x0C0C0C0Cu; x = x ^ t ^ (t << 2);
    t = (x ^ (x >> 4)) & 0x00F000F0u; x = x ^ t ^ (t << 4);
    t = (x ^ (x >> 8)) & 0x0000FF00u; x = x ^ t ^ (t << 8);
    return x;
}

__device__ __forceinline__ uint shuffle32(uint x) {
    uint t;
    t = (x ^ (x >> 8)) & 0x0000FF00u; x = x ^ t ^ (t << 8);
    t = (x ^ (x >> 4)) & 0x00F000F0u; x = x ^ t ^ (t << 4);
    t = (x ^ (x >> 2)) & 0x0C0C0C0Cu; x = x ^ t ^ (t << 2);
    t = (x ^ (x >> 1)) & 0x22222222u; x = x ^ t ^ (t << 1);
    return x;
}

__device__ __forceinline__ u32x2 to_bi(ulong v) {
    uint l = unshuffle32(uint(v));
    uint h = unshuffle32(uint(v >> 32));
    return u32x2((l & 0xFFFFu) | (h << 16), (l >> 16) | (h & 0xFFFF0000u));
}

__device__ __forceinline__ ulong from_bi(u32x2 b) {
    uint l = shuffle32((b.x & 0xFFFFu) | (b.y << 16));
    uint h = shuffle32((b.x >> 16) | (b.y & 0xFFFF0000u));
    return ulong(l) | (ulong(h) << 32);
}

// Even/odd bit-interleaved 64-bit rotate left by compile-time const `r` (0 < r < 64):
//   r = 2k     -> (hip_rotl32(x, k), hip_rotl32(y, k))
//   r = 2k + 1 -> (hip_rotl32(y, k + 1), hip_rotl32(x, k))
#define ROL_BI_EVEN(v, k) u32x2(hip_rotl32((v).x, (k)), hip_rotl32((v).y, (k)))
#define ROL_BI_ODD(v, k)  u32x2(hip_rotl32((v).y, (k) + 1u), hip_rotl32((v).x, (k)))
#define ROL_BI_1(v)       u32x2(hip_rotl32((v).y, 1u), (v).x)

#define BI_CHI_ROW(r0, r1, r2, r3, r4) do { \
    u32x2 _t0 = (r0) ^ ((~(r1)) & (r2)); \
    u32x2 _t1 = (r1) ^ ((~(r2)) & (r3)); \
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
__device__ __forceinline__ void shake_f_bi(
    u32x2 pk0, u32x2 pk1,
    u32x2 ad0, u32x2 ad1, u32x2 ad2, u32x2 ad3,
    u32x2 in0, u32x2 in1,
    const u32x2* rc_bi,
    u32x2& out0,
    u32x2& out1
) {
    // --- Peeled Round 0 (a8 = to_bi(0x1F) = (7, 3), a16 = to_bi(1<<63) = (0, 0x80000000), others 0) ---
    u32x2 c0 = pk0 ^ ad3;
    u32x2 c1 = pk1 ^ in0 ^ u32x2(0u, 0x80000000u);
    u32x2 c2 = ad0 ^ in1;
    u32x2 c3 = ad1 ^ u32x2(0x7u, 0x3u);
    u32x2 c4 = ad2;

    u32x2 d0 = c4 ^ ROL_BI_1(c1);
    u32x2 d1 = c0 ^ ROL_BI_1(c2);
    u32x2 d2 = c1 ^ ROL_BI_1(c3);
    u32x2 d3 = c2 ^ ROL_BI_1(c4);
    u32x2 d4 = c3 ^ ROL_BI_1(c0);

    // Rho + Pi directly from sparse Round-0 state (a0..a7, a8=(7,3), a16=(0,0x80000000), rest 0):
    u32x2 a0  = pk0 ^ d0;
    u32x2 a1  = ROL_BI_EVEN(in0 ^ d1, 22u);                        // src 6, r=44
    u32x2 a2  = ROL_BI_ODD(d2, 21u);                               // src 12 (0), r=43
    u32x2 a3  = ROL_BI_ODD(d3, 10u);                               // src 18 (0), r=21
    u32x2 a4  = ROL_BI_EVEN(d4, 7u);                               // src 24 (0), r=14
    u32x2 a5  = ROL_BI_EVEN(ad1 ^ d3, 14u);                        // src 3, r=28
    u32x2 a6  = ROL_BI_EVEN(d4, 10u);                              // src 9 (0), r=20
    u32x2 a7  = ROL_BI_ODD(d0, 1u);                                // src 10 (0), r=3
    u32x2 a8  = ROL_BI_ODD((u32x2(0u, 0x80000000u) ^ d1), 22u);    // src 16, r=45
    u32x2 a9  = ROL_BI_ODD(d2, 30u);                               // src 22 (0), r=61
    u32x2 a10 = ROL_BI_1(pk1 ^ d1);                                // src 1, r=1
    u32x2 a11 = ROL_BI_EVEN(in1 ^ d2, 3u);                         // src 7, r=6
    u32x2 a12 = ROL_BI_ODD(d3, 12u);                               // src 13 (0), r=25
    u32x2 a13 = ROL_BI_EVEN(d4, 4u);                               // src 19 (0), r=8
    u32x2 a14 = ROL_BI_EVEN(d0, 9u);                               // src 20 (0), r=18
    u32x2 a15 = ROL_BI_ODD(ad2 ^ d4, 13u);                         // src 4, r=27
    u32x2 a16 = ROL_BI_EVEN(ad3 ^ d0, 18u);                        // src 5, r=36
    u32x2 a17 = ROL_BI_EVEN(d1, 5u);                               // src 11 (0), r=10
    u32x2 a18 = ROL_BI_ODD(d2, 7u);                                // src 17 (0), r=15
    u32x2 a19 = ROL_BI_EVEN(d3, 28u);                              // src 23 (0), r=56
    u32x2 a20 = ROL_BI_EVEN(ad0 ^ d2, 31u);                        // src 2, r=62
    u32x2 a21 = ROL_BI_ODD((u32x2(0x7u, 0x3u) ^ d3), 27u);         // src 8, r=55
    u32x2 a22 = ROL_BI_ODD(d4, 19u);                               // src 14 (0), r=39
    u32x2 a23 = ROL_BI_ODD(d0, 20u);                               // src 15 (0), r=41
    u32x2 a24 = ROL_BI_EVEN(d1, 1u);                               // src 21 (0), r=2

    BI_CHI_ROW(a0, a1, a2, a3, a4);
    BI_CHI_ROW(a5, a6, a7, a8, a9);
    BI_CHI_ROW(a10, a11, a12, a13, a14);
    BI_CHI_ROW(a15, a16, a17, a18, a19);
    BI_CHI_ROW(a20, a21, a22, a23, a24);
    a0 ^= rc_bi[0];

    // --- Rounds 1..22 ---
    for (uint r = 1u; r < 23u; r++) {
        c0 = (a0 ^ a5 ^ a10) ^ (a15 ^ a20);
        c1 = (a1 ^ a6 ^ a11) ^ (a16 ^ a21);
        c2 = (a2 ^ a7 ^ a12) ^ (a17 ^ a22);
        c3 = (a3 ^ a8 ^ a13) ^ (a18 ^ a23);
        c4 = (a4 ^ a9 ^ a14) ^ (a19 ^ a24);

        // Theta-merge: keep r_x = ROL_BI_1(c_{x+1}) and fold (a ^ c_{x-1} ^ r_x) into 1-cycle v_xor3_b32!
        u32x2 r0 = ROL_BI_1(c1);
        u32x2 r1 = ROL_BI_1(c2);
        u32x2 r2 = ROL_BI_1(c3);
        u32x2 r3 = ROL_BI_1(c4);
        u32x2 r4 = ROL_BI_1(c0);

        a0 = a0 ^ c4 ^ r0;
        u32x2 t = a1;
        a1  = ROL_BI_EVEN(a6  ^ c0 ^ r1, 22u);
        a6  = ROL_BI_EVEN(a9  ^ c3 ^ r4, 10u);
        a9  = ROL_BI_ODD(a22 ^ c1 ^ r2, 30u);
        a22 = ROL_BI_ODD(a14 ^ c3 ^ r4, 19u);
        a14 = ROL_BI_EVEN(a20 ^ c4 ^ r0, 9u);
        a20 = ROL_BI_EVEN(a2  ^ c1 ^ r2, 31u);
        a2  = ROL_BI_ODD(a12 ^ c1 ^ r2, 21u);
        a12 = ROL_BI_ODD(a13 ^ c2 ^ r3, 12u);
        a13 = ROL_BI_EVEN(a19 ^ c3 ^ r4, 4u);
        a19 = ROL_BI_EVEN(a23 ^ c2 ^ r3, 28u);
        a23 = ROL_BI_ODD(a15 ^ c4 ^ r0, 20u);
        a15 = ROL_BI_ODD(a4  ^ c3 ^ r4, 13u);
        a4  = ROL_BI_EVEN(a24 ^ c3 ^ r4, 7u);
        a24 = ROL_BI_EVEN(a21 ^ c0 ^ r1, 1u);
        a21 = ROL_BI_ODD(a8  ^ c2 ^ r3, 27u);
        a8  = ROL_BI_ODD(a16 ^ c0 ^ r1, 22u);
        a16 = ROL_BI_EVEN(a5  ^ c4 ^ r0, 18u);
        a5  = ROL_BI_EVEN(a3  ^ c2 ^ r3, 14u);
        a3  = ROL_BI_ODD(a18 ^ c2 ^ r3, 10u);
        a18 = ROL_BI_ODD(a17 ^ c1 ^ r2, 7u);
        a17 = ROL_BI_EVEN(a11 ^ c0 ^ r1, 5u);
        a11 = ROL_BI_EVEN(a7  ^ c1 ^ r2, 3u);
        a7  = ROL_BI_ODD(a10 ^ c4 ^ r0, 1u);
        a10 = ROL_BI_1(t ^ c0 ^ r1);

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

    u32x2 b0 = a0 ^ d0;
    u32x2 b1 = ROL_BI_EVEN(a6  ^ d1, 22u);
    u32x2 b2 = ROL_BI_ODD(a12 ^ d2, 21u);
    u32x2 b3 = ROL_BI_ODD(a18 ^ d3, 10u);

    out0 = (b0 ^ ((~b1) & b2)) ^ rc_bi[23];
    out1 = b1 ^ ((~b2) & b3);
}

// Full 24-round 32-bit bit-interleaved Keccak-f[1600] (Theta-merged for 1-cycle RDNA3.5 v_xor3_b32).
__device__ __forceinline__ void keccak_f1600_bi(u32x2* st, const u32x2* rc_bi) {
    u32x2 a0  = st[0],  a1  = st[1],  a2  = st[2],  a3  = st[3],  a4  = st[4];
    u32x2 a5  = st[5],  a6  = st[6],  a7  = st[7],  a8  = st[8],  a9  = st[9];
    u32x2 a10 = st[10], a11 = st[11], a12 = st[12], a13 = st[13], a14 = st[14];
    u32x2 a15 = st[15], a16 = st[16], a17 = st[17], a18 = st[18], a19 = st[19];
    u32x2 a20 = st[20], a21 = st[21], a22 = st[22], a23 = st[23], a24 = st[24];

    for (uint r = 0u; r < 24u; r++) {
        u32x2 c0 = (a0 ^ a5 ^ a10) ^ (a15 ^ a20);
        u32x2 c1 = (a1 ^ a6 ^ a11) ^ (a16 ^ a21);
        u32x2 c2 = (a2 ^ a7 ^ a12) ^ (a17 ^ a22);
        u32x2 c3 = (a3 ^ a8 ^ a13) ^ (a18 ^ a23);
        u32x2 c4 = (a4 ^ a9 ^ a14) ^ (a19 ^ a24);

        u32x2 r0 = ROL_BI_1(c1);
        u32x2 r1 = ROL_BI_1(c2);
        u32x2 r2 = ROL_BI_1(c3);
        u32x2 r3 = ROL_BI_1(c4);
        u32x2 r4 = ROL_BI_1(c0);

        a0 = a0 ^ c4 ^ r0;
        u32x2 t = a1;
        a1  = ROL_BI_EVEN(a6  ^ c0 ^ r1, 22u);
        a6  = ROL_BI_EVEN(a9  ^ c3 ^ r4, 10u);
        a9  = ROL_BI_ODD(a22 ^ c1 ^ r2, 30u);
        a22 = ROL_BI_ODD(a14 ^ c3 ^ r4, 19u);
        a14 = ROL_BI_EVEN(a20 ^ c4 ^ r0, 9u);
        a20 = ROL_BI_EVEN(a2  ^ c1 ^ r2, 31u);
        a2  = ROL_BI_ODD(a12 ^ c1 ^ r2, 21u);
        a12 = ROL_BI_ODD(a13 ^ c2 ^ r3, 12u);
        a13 = ROL_BI_EVEN(a19 ^ c3 ^ r4, 4u);
        a19 = ROL_BI_EVEN(a23 ^ c2 ^ r3, 28u);
        a23 = ROL_BI_ODD(a15 ^ c4 ^ r0, 20u);
        a15 = ROL_BI_ODD(a4  ^ c3 ^ r4, 13u);
        a4  = ROL_BI_EVEN(a24 ^ c3 ^ r4, 7u);
        a24 = ROL_BI_EVEN(a21 ^ c0 ^ r1, 1u);
        a21 = ROL_BI_ODD(a8  ^ c2 ^ r3, 27u);
        a8  = ROL_BI_ODD(a16 ^ c0 ^ r1, 22u);
        a16 = ROL_BI_EVEN(a5  ^ c4 ^ r0, 18u);
        a5  = ROL_BI_EVEN(a3  ^ c2 ^ r3, 14u);
        a3  = ROL_BI_ODD(a18 ^ c2 ^ r3, 10u);
        a18 = ROL_BI_ODD(a17 ^ c1 ^ r2, 7u);
        a17 = ROL_BI_EVEN(a11 ^ c0 ^ r1, 5u);
        a11 = ROL_BI_EVEN(a7  ^ c1 ^ r2, 3u);
        a7  = ROL_BI_ODD(a10 ^ c4 ^ r0, 1u);
        a10 = ROL_BI_1(t ^ c0 ^ r1);

        BI_CHI_ROW(a0, a1, a2, a3, a4);
        BI_CHI_ROW(a5, a6, a7, a8, a9);
        BI_CHI_ROW(a10, a11, a12, a13, a14);
        BI_CHI_ROW(a15, a16, a17, a18, a19);
        BI_CHI_ROW(a20, a21, a22, a23, a24);
        a0 ^= rc_bi[r];
    }

    st[0]  = a0;  st[1]  = a1;  st[2]  = a2;  st[3]  = a3;  st[4]  = a4;
    st[5]  = a5;  st[6]  = a6;  st[7]  = a7;  st[8]  = a8;  st[9]  = a9;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

// Bit-interleaved 32-bit SHAKE256 80-byte H (peeled sparse R0, Theta-merged R1..22, truncated R23).
__device__ __forceinline__ void shake_h_bi(
    u32x2 pk0, u32x2 pk1,
    u32x2 ad0, u32x2 ad1, u32x2 ad2, u32x2 ad3,
    u32x2 l0, u32x2 l1,
    u32x2 r_in0, u32x2 r_in1,
    const u32x2* rc_bi,
    u32x2& out0,
    u32x2& out1
) {
    u32x2 c0 = pk0 ^ ad3 ^ u32x2(0x7u, 0x3u);
    u32x2 c1 = pk1 ^ l0 ^ u32x2(0u, 0x80000000u);
    u32x2 c2 = ad0 ^ l1;
    u32x2 c3 = ad1 ^ r_in0;
    u32x2 c4 = ad2 ^ r_in1;

    u32x2 d0 = c4 ^ ROL_BI_1(c1);
    u32x2 d1 = c0 ^ ROL_BI_1(c2);
    u32x2 d2 = c1 ^ ROL_BI_1(c3);
    u32x2 d3 = c2 ^ ROL_BI_1(c4);
    u32x2 d4 = c3 ^ ROL_BI_1(c0);

    u32x2 a0  = pk0 ^ d0;
    u32x2 a1  = ROL_BI_EVEN(l0 ^ d1, 22u);
    u32x2 a2  = ROL_BI_ODD(d2, 21u);
    u32x2 a3  = ROL_BI_ODD(d3, 10u);
    u32x2 a4  = ROL_BI_EVEN(d4, 7u);
    u32x2 a5  = ROL_BI_EVEN(ad1 ^ d3, 14u);
    u32x2 a6  = ROL_BI_EVEN(r_in1 ^ d4, 10u);
    u32x2 a7  = ROL_BI_ODD((u32x2(0x7u, 0x3u) ^ d0), 1u);
    u32x2 a8  = ROL_BI_ODD((u32x2(0u, 0x80000000u) ^ d1), 22u);
    u32x2 a9  = ROL_BI_ODD(d2, 30u);
    u32x2 a10 = ROL_BI_1(pk1 ^ d1);
    u32x2 a11 = ROL_BI_EVEN(l1 ^ d2, 3u);
    u32x2 a12 = ROL_BI_ODD(d3, 12u);
    u32x2 a13 = ROL_BI_EVEN(d4, 4u);
    u32x2 a14 = ROL_BI_EVEN(d0, 9u);
    u32x2 a15 = ROL_BI_ODD(ad2 ^ d4, 13u);
    u32x2 a16 = ROL_BI_EVEN(ad3 ^ d0, 18u);
    u32x2 a17 = ROL_BI_EVEN(d1, 5u);
    u32x2 a18 = ROL_BI_ODD(d2, 7u);
    u32x2 a19 = ROL_BI_EVEN(d3, 28u);
    u32x2 a20 = ROL_BI_EVEN(ad0 ^ d2, 31u);
    u32x2 a21 = ROL_BI_ODD(r_in0 ^ d3, 27u);
    u32x2 a22 = ROL_BI_ODD(d4, 19u);
    u32x2 a23 = ROL_BI_ODD(d0, 20u);
    u32x2 a24 = ROL_BI_EVEN(d1, 1u);

    BI_CHI_ROW(a0, a1, a2, a3, a4);
    BI_CHI_ROW(a5, a6, a7, a8, a9);
    BI_CHI_ROW(a10, a11, a12, a13, a14);
    BI_CHI_ROW(a15, a16, a17, a18, a19);
    BI_CHI_ROW(a20, a21, a22, a23, a24);
    a0 ^= rc_bi[0];

    for (uint r = 1u; r < 23u; r++) {
        c0 = (a0 ^ a5 ^ a10) ^ (a15 ^ a20);
        c1 = (a1 ^ a6 ^ a11) ^ (a16 ^ a21);
        c2 = (a2 ^ a7 ^ a12) ^ (a17 ^ a22);
        c3 = (a3 ^ a8 ^ a13) ^ (a18 ^ a23);
        c4 = (a4 ^ a9 ^ a14) ^ (a19 ^ a24);

        u32x2 r0 = ROL_BI_1(c1);
        u32x2 r1 = ROL_BI_1(c2);
        u32x2 r2 = ROL_BI_1(c3);
        u32x2 r3 = ROL_BI_1(c4);
        u32x2 r4 = ROL_BI_1(c0);

        a0 = a0 ^ c4 ^ r0;
        u32x2 t = a1;
        a1  = ROL_BI_EVEN(a6  ^ c0 ^ r1, 22u);
        a6  = ROL_BI_EVEN(a9  ^ c3 ^ r4, 10u);
        a9  = ROL_BI_ODD(a22 ^ c1 ^ r2, 30u);
        a22 = ROL_BI_ODD(a14 ^ c3 ^ r4, 19u);
        a14 = ROL_BI_EVEN(a20 ^ c4 ^ r0, 9u);
        a20 = ROL_BI_EVEN(a2  ^ c1 ^ r2, 31u);
        a2  = ROL_BI_ODD(a12 ^ c1 ^ r2, 21u);
        a12 = ROL_BI_ODD(a13 ^ c2 ^ r3, 12u);
        a13 = ROL_BI_EVEN(a19 ^ c3 ^ r4, 4u);
        a19 = ROL_BI_EVEN(a23 ^ c2 ^ r3, 28u);
        a23 = ROL_BI_ODD(a15 ^ c4 ^ r0, 20u);
        a15 = ROL_BI_ODD(a4  ^ c3 ^ r4, 13u);
        a4  = ROL_BI_EVEN(a24 ^ c3 ^ r4, 7u);
        a24 = ROL_BI_EVEN(a21 ^ c0 ^ r1, 1u);
        a21 = ROL_BI_ODD(a8  ^ c2 ^ r3, 27u);
        a8  = ROL_BI_ODD(a16 ^ c0 ^ r1, 22u);
        a16 = ROL_BI_EVEN(a5  ^ c4 ^ r0, 18u);
        a5  = ROL_BI_EVEN(a3  ^ c2 ^ r3, 14u);
        a3  = ROL_BI_ODD(a18 ^ c2 ^ r3, 10u);
        a18 = ROL_BI_ODD(a17 ^ c1 ^ r2, 7u);
        a17 = ROL_BI_EVEN(a11 ^ c0 ^ r1, 5u);
        a11 = ROL_BI_EVEN(a7  ^ c1 ^ r2, 3u);
        a7  = ROL_BI_ODD(a10 ^ c4 ^ r0, 1u);
        a10 = ROL_BI_1(t ^ c0 ^ r1);

        BI_CHI_ROW(a0, a1, a2, a3, a4);
        BI_CHI_ROW(a5, a6, a7, a8, a9);
        BI_CHI_ROW(a10, a11, a12, a13, a14);
        BI_CHI_ROW(a15, a16, a17, a18, a19);
        BI_CHI_ROW(a20, a21, a22, a23, a24);
        a0 ^= rc_bi[r];
    }

    c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
    c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
    c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
    c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
    c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

    d0 = c4 ^ ROL_BI_1(c1);
    d1 = c0 ^ ROL_BI_1(c2);
    d2 = c1 ^ ROL_BI_1(c3);
    d3 = c2 ^ ROL_BI_1(c4);

    u32x2 b0 = a0 ^ d0;
    u32x2 b1 = ROL_BI_EVEN(a6  ^ d1, 22u);
    u32x2 b2 = ROL_BI_ODD(a12 ^ d2, 21u);
    u32x2 b3 = ROL_BI_ODD(a18 ^ d3, 10u);

    out0 = (b0 ^ ((~b1) & b2)) ^ rc_bi[23];
    out1 = b1 ^ ((~b2) & b3);
}

// Pass 1: 1D SoA coalesced WOTS+ chains (bit-interleaved 32-bit Keccak-f[1600]!)
extern "C" __global__ void shake_wots_chains_1d_soa(
    const ShakeGpuParams* params_arr,
    const ulong* rc,
    u64x2* wots_ends
) {
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;

    (void)rc;
    uint per_sig_leaves = params_arr[0].gpu_total_leaves;
    uint per_sig_threads = per_sig_leaves * 35u;
    uint total_threads = params_arr[0].batch_size * per_sig_threads;
    if (gid >= total_threads) return;

    uint bi = gid / per_sig_threads;
    uint rem = gid - bi * per_sig_threads;
    uint chain = rem / per_sig_leaves;
    uint leaf_idx = rem - chain * per_sig_leaves;

    const ShakeGpuParams& p = params_arr[bi];
    uint layer = leaf_idx / p.xmss_leaves;
    uint leaf = leaf_idx - layer * p.xmss_leaves;
    ulong tree = p.layer_trees[layer];

    // Read wave-uniform pre-interleaved seeds and rc_bi from params_arr[0] (SGPR scalar loads!)
    u32x2 pk0 = params_arr[0].pk_seed_bi[0];
    u32x2 pk1 = params_arr[0].pk_seed_bi[1];
    u32x2 sk0 = params_arr[0].sk_seed_bi[0];
    u32x2 sk1 = params_arr[0].sk_seed_bi[1];
    const u32x2* rc_bi = params_arr[0].rc_bi;
    u32x2 ad0 = to_bi(ulong(layer) << 24);
    u32x2 ad1 = to_bi(bswap64(tree));
    u32x2 ad2_prf  = to_bi(make_adrs2(5u, leaf));
    u32x2 ad2_hash = to_bi(make_adrs2(0u, leaf));
    u32x2 ad3_base = to_bi(make_adrs3(chain, 0u));

    u32x2 v0, v1;
    // WOTS_PRF (adrs_type = 5, word7 = 0)
    shake_f_bi(pk0, pk1, ad0, ad1, ad2_prf, ad3_base, sk0, sk1, rc_bi, v0, v1);

    // 15 WOTS_HASH steps (adrs_type = 0, word7 = step = 0..14), kept bit-interleaved!
    for (uint step = 0u; step < 15u; step++) {
        uint step_even = ((step & 1u) << 28) | (((step >> 2) & 1u) << 29);
        uint step_odd  = (((step >> 1) & 1u) << 28) | (((step >> 3) & 1u) << 29);
        u32x2 ad3 = u32x2(ad3_base.x | step_even, ad3_base.y | step_odd);
        shake_f_bi(pk0, pk1, ad0, ad1, ad2_hash, ad3, v0, v1, rc_bi, v0, v1);
    }

    // Store bit-interleaved directly (GPU-private buf_wots_ends) -> zero from_bi/to_bi between Pass 1 & Pass 2!
    wots_ends[gid] = u64x2(
        ulong(v0.x) | (ulong(v0.y) << 32),
        ulong(v1.x) | (ulong(v1.y) << 32)
    );
}

// Pass 2: 1D SoA coalesced T_35 using 32-bit bit-interleaved `keccak_f1600_bi`!
extern "C" __global__ void shake_wots_tl_1d_soa(
    const ShakeGpuParams* params_arr,
    const ulong* rc,
    const u64x2* wots_ends,
    u64x2* xmss_leaves_out
) {
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    (void)rc;

    uint per_sig_leaves = params_arr[0].gpu_total_leaves;
    uint total_leaves = params_arr[0].batch_size * per_sig_leaves;
    if (gid >= total_leaves) return;

    uint bi = gid / per_sig_leaves;
    uint leaf_idx = gid - bi * per_sig_leaves;
    const ShakeGpuParams& p = params_arr[bi];
    uint layer = leaf_idx / p.xmss_leaves;
    uint leaf = leaf_idx - layer * p.xmss_leaves;
    ulong tree = p.layer_trees[layer];
    const u32x2* rc_bi = params_arr[0].rc_bi;

    uint base_off = bi * (per_sig_leaves * 35u) + leaf_idx;

    u32x2 st[25];
    #pragma unroll
    for (uint i = 0u; i < 25u; i++) st[i] = u32x2(0u, 0u);

    st[0] = params_arr[0].pk_seed_bi[0];
    st[1] = params_arr[0].pk_seed_bi[1];
    st[2] = to_bi(ulong(layer) << 24);
    st[3] = to_bi(bswap64(tree));
    st[4] = to_bi(make_adrs2(1u, leaf));
    st[5] = u32x2(0u, 0u);

    #define LD_END_BI(idx, out0, out1) do { \
        u64x2 _raw = wots_ends[base_off + (idx) * per_sig_leaves]; \
        (out0) = u32x2(uint(_raw.x), uint(_raw.x >> 32)); \
        (out1) = u32x2(uint(_raw.y), uint(_raw.y >> 32)); \
    } while (0)

    u32x2 e0, e1, n5_0, n5_1, n22_0, n22_1;
    // Block 0: header(6) + nodes 0..4 (10) + node 5.x (1) = 17 lanes
    LD_END_BI(0u, e0, e1);  st[6]  ^= e0; st[7]  ^= e1;
    LD_END_BI(1u, e0, e1);  st[8]  ^= e0; st[9]  ^= e1;
    LD_END_BI(2u, e0, e1);  st[10] ^= e0; st[11] ^= e1;
    LD_END_BI(3u, e0, e1);  st[12] ^= e0; st[13] ^= e1;
    LD_END_BI(4u, e0, e1);  st[14] ^= e0; st[15] ^= e1;
    LD_END_BI(5u, n5_0, n5_1); st[16] ^= n5_0;
    keccak_f1600_bi(st, rc_bi);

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
    keccak_f1600_bi(st, rc_bi);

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
    keccak_f1600_bi(st, rc_bi);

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
    keccak_f1600_bi(st, rc_bi);

    // Block 4: nodes 31..34 (8) + SHAKE256 pad at lane 8 and 16
    LD_END_BI(31u, e0, e1); st[0] ^= e0; st[1] ^= e1;
    LD_END_BI(32u, e0, e1); st[2] ^= e0; st[3] ^= e1;
    LD_END_BI(33u, e0, e1); st[4] ^= e0; st[5] ^= e1;
    LD_END_BI(34u, e0, e1); st[6] ^= e0; st[7] ^= e1;
    #undef LD_END_BI
    st[8]  ^= u32x2(0x7u, 0x3u);
    st[16] ^= u32x2(0u, 0x80000000u);
    keccak_f1600_bi(st, rc_bi);

    xmss_leaves_out[gid] = u64x2(from_bi(st[0]), from_bi(st[1]));
}

// Pass 3: In-encoder XMSS Merkle reduction in 8 KB __shared__ memory using 32-bit `shake_h_bi`!
extern "C" __global__ void shake_xmss_merkle_tg(
    const ShakeGpuParams* params_arr,
    const ulong* rc,
    const u64x2* xmss_leaves_in,
    u64x2* xmss_roots_out,
    u64x2* xmss_auths_out
) {
    uint tgid = blockIdx.x;
    uint tid = threadIdx.x;
    uint tg_size = blockDim.x;
    (void)rc;

    uint active_layers = params_arr[0].active_layers;
    uint split_half = params_arr[0].split_half_merkle;
    uint bi = split_half ? 0u : (tgid / active_layers);
    uint layer = split_half ? tgid : (tgid - bi * active_layers);
    const ShakeGpuParams& p = params_arr[bi];

    bool is_half_block = (split_half != 0u) && (layer == active_layers);
    uint n_leaves = is_half_block ? (p.xmss_leaves >> 1u) : p.xmss_leaves;
    uint hp = p.hp;
    uint per_sig_leaves = params_arr[0].gpu_total_leaves;
    uint leaf_base = bi * per_sig_leaves + layer * p.xmss_leaves;

    __shared__ u32x2 nodes0[512];
    __shared__ u32x2 nodes1[512];
    for (uint i = tid; i < n_leaves; i += tg_size) {
        u64x2 v = xmss_leaves_in[leaf_base + i];
        nodes0[i] = to_bi(v.x);
        nodes1[i] = to_bi(v.y);
    }
    __syncthreads();

    u32x2 pk0 = params_arr[0].pk_seed_bi[0];
    u32x2 pk1 = params_arr[0].pk_seed_bi[1];
    const u32x2* rc_bi = params_arr[0].rc_bi;
    u32x2 ad0 = to_bi(ulong(layer) << 24);
    u32x2 ad1 = to_bi(bswap64(p.layer_trees[layer]));
    u32x2 ad2 = to_bi(make_adrs2(2u, 0u));
    uint target = is_half_block ? (p.layer_leaves[layer] & (n_leaves - 1u)) : p.layer_leaves[layer];
    uint width = n_leaves;
    uint auth_base = (bi * active_layers + layer) * hp;

    for (uint h = 1u; width > 1u; h++) {
        if (tid == 0u) {
            uint sib = target ^ 1u;
            xmss_auths_out[auth_base + (h - 1u)] = u64x2(from_bi(nodes0[sib]), from_bi(nodes1[sib]));
        }
        uint next_w = width >> 1u;
        u32x2 p0 = u32x2(0u, 0u);
        u32x2 p1 = u32x2(0u, 0u);
        if (tid < next_w) {
            u32x2 ad3 = to_bi(make_adrs3(h, tid));
            shake_h_bi(
                pk0, pk1, ad0, ad1, ad2, ad3,
                nodes0[2u * tid], nodes1[2u * tid],
                nodes0[2u * tid + 1u], nodes1[2u * tid + 1u],
                rc_bi, p0, p1
            );
        }
        __syncthreads();
        if (tid < next_w) {
            nodes0[tid] = p0;
            nodes1[tid] = p1;
        }
        __syncthreads();
        width = next_w;
        target >>= 1u;
    }

    if (tid == 0u) {
        xmss_roots_out[bi * active_layers + layer] = u64x2(from_bi(nodes0[0]), from_bi(nodes1[0]));
    }
}
