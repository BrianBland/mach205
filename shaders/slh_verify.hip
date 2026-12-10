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


// ============================================================================
// High-Throughput Dense Staged Metal GPU Batch Verification Shaders (FIPS 205)
// Supports SLH-DSA-SHA2-128{s,f} and SLH-DSA-SHAKE-128{s,f} for distinct keys,
// distinct messages, and distinct signatures in ONE compute command encoder!
//
// Key optimizations (Carbon 4 Round 5):
// - Zero-copy raw signature staging (`bswap32` on GPU read for SHA-2)
// - Coalesced SoA layout for `fors_roots[t * B + item]` and `wots_ends[c * B + item]`
// - Compile-time `template<uint COUNT>` unrolled register-resident `T_14`/`T_33`/`T_35`
// - Single-dispatch 15-bucket WOTS+ warp compaction (`0%` SIMT warp divergence!)
// - Folded `W[16..31]` + hoisted Rounds 0..5 in SHA-2 WOTS+ verify
// - Bit-interleaved 32-bit Keccak with peeled Round 0 & truncated Round 23 for F and H
// ============================================================================

struct VerifyDispatch {
    uint batch_size;
    uint layer;        // 0..D for WOTS/T35 passes
    uint k_trees;      // 14 (128s) or 33 (128f)
    uint a_height;     // 12 (128s) or 6 (128f)
    uint d_layers;     // 7 (128s) or 22 (128f)
    uint hp;           // 9 (128s) or 3 (128f)
    uint sig_nodes;    // (SIG_LEN - 16) / 16 = 490 (128s) or 1067 (128f)
    uint fors_nodes;   // K * (1 + A) = 182 (128s) or 231 (128f)
    uint bucket_stride;// >= batch_size * 35 (worst-case per-bucket capacity)
    uint _pad0;
};

struct VerifySha2Meta {
    uint mid_abcd[4];
    uint mid_efgh[4];
    uint pk_root[4];
    ulong idx_tree;
    uint idx_leaf;
    uint _pad;
    uint fors_indices[36];
    ulong layer_trees[24];
    uint layer_leaves[24];
};

struct VerifyShakeMeta {
    u32x2 pk_seed_bi[2];    // Pre-interleaved PK.seed
    ulong pk_root[2];       // Expected PK.root (LE u64)
    ulong idx_tree;
    uint idx_leaf;
    uint _pad;
    uint fors_indices[36];
    ulong layer_trees[24];
    uint layer_leaves[24];
};

// --- Shared helpers ---

__device__ __forceinline__ uint rotr32(uint x, uint n) { return hip_rotl32(x, 32u - n); }
__device__ __forceinline__ uint sigma0(uint x) { return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u); }
__device__ __forceinline__ uint sigma1(uint x) { return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u); }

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

__device__ __forceinline__ u32x4 load_be_node(const u32x4* p, uint idx) {
    u32x4 raw = p[idx];
    return u32x4(bswap32(raw.x), bswap32(raw.y), bswap32(raw.z), bswap32(raw.w));
}

__device__ __forceinline__ u32x4 make_adrs_m0(uint layer, ulong tree, uint adrs_type, uint keypair) {
    uint w0 = (layer << 24u) | uint(tree >> 40u);
    uint w1 = uint(tree >> 8u);
    uint w2 = (uint(tree & 0xFFul) << 24u) | (adrs_type << 16u) | (keypair >> 16u);
    uint w3 = (keypair & 0xFFFFu) << 16u;
    return u32x4(w0, w1, w2, w3);
}

// Compute 35 WOTS+ nibbles from 4 BE u32 words (SHA-2 Node) into a array.
__device__ __forceinline__ void wots_lengths_from_u32x4(u32x4 msg, uchar out[35]) {
    uint csum = 0u;
    uint words[4] = { msg.x, msg.y, msg.z, msg.w };
    for (uint wi = 0u; wi < 4u; wi++) {
        uint w = words[wi];
        for (uint ni = 0u; ni < 8u; ni++) {
            uint nib = (w >> (28u - ni * 4u)) & 0xFu;
            out[wi * 8u + ni] = uchar(nib);
            csum += (15u - nib);
        }
    }
    out[32] = uchar((csum >> 8u) & 0xFu);
    out[33] = uchar((csum >> 4u) & 0xFu);
    out[34] = uchar(csum & 0xFu);
}

// Compute 35 WOTS+ nibbles from 2 LE u64 lanes (SHAKE Node) into a array.
__device__ __forceinline__ void wots_lengths_from_u64x2(u64x2 msg, uchar out[35]) {
    uint csum = 0u;
    ulong lanes[2] = { msg.x, msg.y };
    for (uint li = 0u; li < 2u; li++) {
        ulong v = lanes[li];
        for (uint bi = 0u; bi < 8u; bi++) {
            uint byte_v = uint((v >> (bi * 8u)) & 0xFFul);
            uint hi = byte_v >> 4u;
            uint lo = byte_v & 0xFu;
            out[li * 16u + bi * 2u] = uchar(hi);
            out[li * 16u + bi * 2u + 1u] = uchar(lo);
            csum += (15u - hi) + (15u - lo);
        }
    }
    out[32] = uchar((csum >> 8u) & 0xFu);
    out[33] = uchar((csum >> 4u) & 0xFu);
    out[34] = uchar(csum & 0xFu);
}

// ============================================================================
// PART A: SLH-DSA-SHA2-128{s,f} GPU VERIFY KERNELS
// ============================================================================

#define RND(a, b, c, d, e, f, g, h, wi, ki) do { \
    uint s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u); \
    uint ch = ((f ^ g) & e) ^ g; \
    uint t1 = h + s1 + ch + (ki) + (wi); \
    uint s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u); \
    uint maj = (a & b) | (c & (a | b)); \
    d += t1; \
    h = t1 + s0 + maj; \
} while (0)

#define RND_Z(a, b, c, d, e, f, g, h, ki) do { \
    uint s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u); \
    uint ch = ((f ^ g) & e) ^ g; \
    uint t1 = h + s1 + ch + (ki); \
    uint s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u); \
    uint maj = (a & b) | (c & (a | b)); \
    d += t1; \
    h = t1 + s0 + maj; \
} while (0)

#define SCH(x0, x1, x9, x14) ((x0) += sigma0(x1) + (x9) + sigma1(x14))

#define BLOCK16(base) \
    RND(a,b,c,d,e,f,g,h, SCH(w0,  w1,  w9,  w14), k[base + 0]); \
    RND(h,a,b,c,d,e,f,g, SCH(w1,  w2,  w10, w15), k[base + 1]); \
    RND(g,h,a,b,c,d,e,f, SCH(w2,  w3,  w11, w0),  k[base + 2]); \
    RND(f,g,h,a,b,c,d,e, SCH(w3,  w4,  w12, w1),  k[base + 3]); \
    RND(e,f,g,h,a,b,c,d, SCH(w4,  w5,  w13, w2),  k[base + 4]); \
    RND(d,e,f,g,h,a,b,c, SCH(w5,  w6,  w14, w3),  k[base + 5]); \
    RND(c,d,e,f,g,h,a,b, SCH(w6,  w7,  w15, w4),  k[base + 6]); \
    RND(b,c,d,e,f,g,h,a, SCH(w7,  w8,  w0,  w5),  k[base + 7]); \
    RND(a,b,c,d,e,f,g,h, SCH(w8,  w9,  w1,  w6),  k[base + 8]); \
    RND(h,a,b,c,d,e,f,g, SCH(w9,  w10, w2,  w7),  k[base + 9]); \
    RND(g,h,a,b,c,d,e,f, SCH(w10, w11, w3,  w8),  k[base + 10]); \
    RND(f,g,h,a,b,c,d,e, SCH(w11, w12, w4,  w9),  k[base + 11]); \
    RND(e,f,g,h,a,b,c,d, SCH(w12, w13, w5,  w10), k[base + 12]); \
    RND(d,e,f,g,h,a,b,c, SCH(w13, w14, w6,  w11), k[base + 13]); \
    RND(c,d,e,f,g,h,a,b, SCH(w14, w15, w7,  w12), k[base + 14]); \
    RND(b,c,d,e,f,g,h,a, SCH(w15, w0,  w8,  w13), k[base + 15]);

__device__ __forceinline__ void v_sha256_block(
    uint st[8],
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    uint w8, uint w9, uint w10, uint w11,
    uint w12, uint w13, uint w14, uint w15,
    const uint* k
) {
    uint a = st[0], b = st[1], c = st[2], d = st[3];
    uint e = st[4], f = st[5], g = st[6], h = st[7];
    RND(a,b,c,d,e,f,g,h, w0,  k[0]);  RND(h,a,b,c,d,e,f,g, w1,  k[1]);
    RND(g,h,a,b,c,d,e,f, w2,  k[2]);  RND(f,g,h,a,b,c,d,e, w3,  k[3]);
    RND(e,f,g,h,a,b,c,d, w4,  k[4]);  RND(d,e,f,g,h,a,b,c, w5,  k[5]);
    RND(c,d,e,f,g,h,a,b, w6,  k[6]);  RND(b,c,d,e,f,g,h,a, w7,  k[7]);
    RND(a,b,c,d,e,f,g,h, w8,  k[8]);  RND(h,a,b,c,d,e,f,g, w9,  k[9]);
    RND(g,h,a,b,c,d,e,f, w10, k[10]); RND(f,g,h,a,b,c,d,e, w11, k[11]);
    RND(e,f,g,h,a,b,c,d, w12, k[12]); RND(d,e,f,g,h,a,b,c, w13, k[13]);
    RND(c,d,e,f,g,h,a,b, w14, k[14]); RND(b,c,d,e,f,g,h,a, w15, k[15]);
    BLOCK16(16); BLOCK16(32); BLOCK16(48);
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// Folded W[16..31] F(PK.seed, ADRS, inp) exploiting w10..w14 == 0, w15 == 816!
__device__ __forceinline__ u32x4 v_sha256_f_folded(
    uint mid_a, uint mid_b, uint mid_c, uint mid_d,
    uint mid_e, uint mid_f, uint mid_g, uint mid_h,
    uint w0_i, uint w1_i, uint w2_i, uint w3_i, uint w4_i,
    uint w5, uint w6, uint w7, uint w8, uint w9,
    const uint* k
) {
    uint a = mid_a, b = mid_b, c = mid_c, d = mid_d;
    uint e = mid_e, f = mid_f, g = mid_g, h = mid_h;
    RND(a,b,c,d,e,f,g,h, w0_i, k[0]);  RND(h,a,b,c,d,e,f,g, w1_i, k[1]);
    RND(g,h,a,b,c,d,e,f, w2_i, k[2]);  RND(f,g,h,a,b,c,d,e, w3_i, k[3]);
    RND(e,f,g,h,a,b,c,d, w4_i, k[4]);  RND(d,e,f,g,h,a,b,c, w5,   k[5]);
    RND(c,d,e,f,g,h,a,b, w6,   k[6]);  RND(b,c,d,e,f,g,h,a, w7,   k[7]);
    RND(a,b,c,d,e,f,g,h, w8,   k[8]);  RND(h,a,b,c,d,e,f,g, w9,   k[9]);
    RND_Z(g,h,a,b,c,d,e,f, k[10]);     RND_Z(f,g,h,a,b,c,d,e, k[11]);
    RND_Z(e,f,g,h,a,b,c,d, k[12]);     RND_Z(d,e,f,g,h,a,b,c, k[13]);
    RND_Z(c,d,e,f,g,h,a,b, k[14]);     RND(b,c,d,e,f,g,h,a, 816u, k[15]);

    uint w0  = w0_i + sigma0(w1_i) + w9;                  RND(a,b,c,d,e,f,g,h, w0,  k[16]);
    uint w1  = w1_i + sigma0(w2_i) + sigma1(816u);        RND(h,a,b,c,d,e,f,g, w1,  k[17]);
    uint w2  = w2_i + sigma0(w3_i) + sigma1(w0);          RND(g,h,a,b,c,d,e,f, w2,  k[18]);
    uint w3  = w3_i + sigma0(w4_i) + sigma1(w1);          RND(f,g,h,a,b,c,d,e, w3,  k[19]);
    uint w4  = w4_i + sigma0(w5)   + sigma1(w2);          RND(e,f,g,h,a,b,c,d, w4,  k[20]);
    w5       = w5   + sigma0(w6)   + sigma1(w3);          RND(d,e,f,g,h,a,b,c, w5,  k[21]);
    w6       = w6   + sigma0(w7)   + 816u + sigma1(w4);   RND(c,d,e,f,g,h,a,b, w6,  k[22]);
    w7       = w7   + sigma0(w8)   + w0 + sigma1(w5);     RND(b,c,d,e,f,g,h,a, w7,  k[23]);
    w8       = w8   + sigma0(w9)   + w1 + sigma1(w6);     RND(a,b,c,d,e,f,g,h, w8,  k[24]);
    w9       = w9   + w2 + sigma1(w7);                    RND(h,a,b,c,d,e,f,g, w9,  k[25]);
    uint w10 = w3   + sigma1(w8);                         RND(g,h,a,b,c,d,e,f, w10, k[26]);
    uint w11 = w4   + sigma1(w9);                         RND(f,g,h,a,b,c,d,e, w11, k[27]);
    uint w12 = w5   + sigma1(w10);                        RND(e,f,g,h,a,b,c,d, w12, k[28]);
    uint w13 = w6   + sigma1(w11);                        RND(d,e,f,g,h,a,b,c, w13, k[29]);
    uint w14 = sigma0(816u) + w7 + sigma1(w12);           RND(c,d,e,f,g,h,a,b, w14, k[30]);
    uint w15 = 816u + sigma0(w0) + w8 + sigma1(w13);      RND(b,c,d,e,f,g,h,a, w15, k[31]);

    BLOCK16(32); BLOCK16(48);
    return u32x4(mid_a + a, mid_b + b, mid_c + c, mid_d + d);
}

// Hoisted Rounds 0..4 + 87.5% of Round 5 + folded W[16..31] for multi-step WOTS+ verify chains!
__device__ __forceinline__ u32x4 v_sha256_f_hoisted5(
    uint mid_a, uint mid_b, uint mid_c, uint mid_d,
    uint a5, uint b5, uint d5, uint e5, uint f5, uint g5, uint h5,
    uint r5_t1_base, uint r5_s0_maj,
    uint c16, uint c17, uint w18_base, uint w19_const, uint s1_w19, uint w4_i,
    uint step, u32x4 inp,
    const uint* k
) {
    uint w5 = (step << 16u) | (inp.x >> 16u);
    uint w6 = (inp.x << 16u) | (inp.y >> 16u);
    uint w7 = (inp.y << 16u) | (inp.z >> 16u);
    uint w8 = (inp.z << 16u) | (inp.w >> 16u);
    uint w9 = (inp.w << 16u) | 0x8000u;

    uint a = a5, b = b5, d = d5, e = e5, f = f5, g = g5, h = h5;
    uint t1_r5 = r5_t1_base + w5;
    g += t1_r5;
    uint c = t1_r5 + r5_s0_maj;

    RND(c,d,e,f,g,h,a,b, w6, k[6]);
    RND(b,c,d,e,f,g,h,a, w7, k[7]);
    RND(a,b,c,d,e,f,g,h, w8, k[8]);
    RND(h,a,b,c,d,e,f,g, w9, k[9]);
    RND_Z(g,h,a,b,c,d,e,f, k[10]);
    RND_Z(f,g,h,a,b,c,d,e, k[11]);
    RND_Z(e,f,g,h,a,b,c,d, k[12]);
    RND_Z(d,e,f,g,h,a,b,c, k[13]);
    RND_Z(c,d,e,f,g,h,a,b, k[14]);
    RND(b,c,d,e,f,g,h,a, 816u, k[15]);

    uint w0  = c16 + w9;                                  RND(a,b,c,d,e,f,g,h, w0,  k[16]);
    uint w1  = c17;                                       RND(h,a,b,c,d,e,f,g, w1,  k[17]);
    uint w2  = w18_base + sigma1(w0);                     RND(g,h,a,b,c,d,e,f, w2,  k[18]);
    uint w3  = w19_const;                                 RND(f,g,h,a,b,c,d,e, w3,  k[19]);
    uint w4  = w4_i + sigma0(w5) + sigma1(w2);            RND(e,f,g,h,a,b,c,d, w4,  k[20]);
    w5       = w5   + sigma0(w6) + s1_w19;                RND(d,e,f,g,h,a,b,c, w5,  k[21]);
    w6       = w6   + sigma0(w7) + 816u + sigma1(w4);     RND(c,d,e,f,g,h,a,b, w6,  k[22]);
    w7       = w7   + sigma0(w8) + w0 + sigma1(w5);       RND(b,c,d,e,f,g,h,a, w7,  k[23]);
    w8       = w8   + sigma0(w9) + w1 + sigma1(w6);       RND(a,b,c,d,e,f,g,h, w8,  k[24]);
    w9       = w9   + w2 + sigma1(w7);                    RND(h,a,b,c,d,e,f,g, w9,  k[25]);
    uint w10 = w3   + sigma1(w8);                         RND(g,h,a,b,c,d,e,f, w10, k[26]);
    uint w11 = w4   + sigma1(w9);                         RND(f,g,h,a,b,c,d,e, w11, k[27]);
    uint w12 = w5   + sigma1(w10);                        RND(e,f,g,h,a,b,c,d, w12, k[28]);
    uint w13 = w6   + sigma1(w11);                        RND(d,e,f,g,h,a,b,c, w13, k[29]);
    uint w14 = sigma0(816u) + w7 + sigma1(w12);           RND(c,d,e,f,g,h,a,b, w14, k[30]);
    uint w15 = 816u + sigma0(w0) + w8 + sigma1(w13);      RND(b,c,d,e,f,g,h,a, w15, k[31]);

    BLOCK16(32); BLOCK16(48);
    return u32x4(mid_a + a, mid_b + b, mid_c + c, mid_d + d);
}

__device__ __forceinline__ u32x4 v_sha256_h(
    const VerifySha2Meta& m,
    u32x4 m0, uint height, uint tree_idx, u32x4 left, u32x4 right,
    const uint* k
) {
    uint w0 = m0.x, w1 = m0.y, w2 = m0.z, w3 = m0.w | (height >> 16u);
    uint w4 = (height << 16u) | (tree_idx >> 16u);
    uint w5 = (tree_idx << 16u) | (left.x >> 16u);
    uint w6 = (left.x << 16u) | (left.y >> 16u);
    uint w7 = (left.y << 16u) | (left.z >> 16u);
    uint w8 = (left.z << 16u) | (left.w >> 16u);
    uint w9 = (left.w << 16u) | (right.x >> 16u);
    uint w10 = (right.x << 16u) | (right.y >> 16u);
    uint w11 = (right.y << 16u) | (right.z >> 16u);
    uint w12 = (right.z << 16u) | (right.w >> 16u);
    uint w13 = (right.w << 16u) | 0x8000u;
    uint w14 = 0u, w15 = 944u;
    uint a = m.mid_abcd[0], b = m.mid_abcd[1], c = m.mid_abcd[2], d = m.mid_abcd[3];
    uint e = m.mid_efgh[0], f = m.mid_efgh[1], g = m.mid_efgh[2], h = m.mid_efgh[3];
    RND(a,b,c,d,e,f,g,h, w0, k[0]);  RND(h,a,b,c,d,e,f,g, w1, k[1]);
    RND(g,h,a,b,c,d,e,f, w2, k[2]);  RND(f,g,h,a,b,c,d,e, w3, k[3]);
    RND(e,f,g,h,a,b,c,d, w4, k[4]);  RND(d,e,f,g,h,a,b,c, w5, k[5]);
    RND(c,d,e,f,g,h,a,b, w6, k[6]);  RND(b,c,d,e,f,g,h,a, w7, k[7]);
    RND(a,b,c,d,e,f,g,h, w8, k[8]);  RND(h,a,b,c,d,e,f,g, w9, k[9]);
    RND(g,h,a,b,c,d,e,f, w10, k[10]); RND(f,g,h,a,b,c,d,e, w11, k[11]);
    RND(e,f,g,h,a,b,c,d, w12, k[12]); RND(d,e,f,g,h,a,b,c, w13, k[13]);
    RND_Z(c,d,e,f,g,h,a,b, k[14]);    RND(b,c,d,e,f,g,h,a, 944u, k[15]);
    BLOCK16(16); BLOCK16(32); BLOCK16(48);
    return u32x4(m.mid_abcd[0] + a, m.mid_abcd[1] + b, m.mid_abcd[2] + c, m.mid_abcd[3] + d);
}

// Fixed-block register-only SoA SHA-256 T_l (COUNT = 14, 33, or 35): zero dynamic arrays, zero warnings!
template <uint COUNT>
__device__ __forceinline__ u32x4 v_sha256_tl_soa(
    const VerifySha2Meta& m,
    u32x4 m0,
    const u32x4* nodes_soa,
    uint item,
    uint stride,
    const uint* k
) {
    uint st[8] = {
        m.mid_abcd[0], m.mid_abcd[1], m.mid_abcd[2], m.mid_abcd[3],
        m.mid_efgh[0], m.mid_efgh[1], m.mid_efgh[2], m.mid_efgh[3]
    };

    // Block 0: m0[0..3], 0, n0, n1, n2[0..2]
    u32x4 n0 = nodes_soa[0u * stride + item];
    u32x4 n1 = nodes_soa[1u * stride + item];
    u32x4 n2 = nodes_soa[2u * stride + item];
    v_sha256_block(st,
        m0.x, m0.y, m0.z, m0.w, 0u,
        (n0.x >> 16u), (n0.x << 16u) | (n0.y >> 16u), (n0.y << 16u) | (n0.z >> 16u),
        (n0.z << 16u) | (n0.w >> 16u), (n0.w << 16u) | (n1.x >> 16u),
        (n1.x << 16u) | (n1.y >> 16u), (n1.y << 16u) | (n1.z >> 16u),
        (n1.z << 16u) | (n1.w >> 16u), (n1.w << 16u) | (n2.x >> 16u),
        (n2.x << 16u) | (n2.y >> 16u), (n2.y << 16u) | (n2.z >> 16u),
        k);

    uint prev_z = n2.z;
    uint prev_w = n2.w;
    const uint full_blks = (COUNT - 3u) / 4u;
    for (uint b = 0u; b < full_blks; b++) {
        uint c0 = 3u + b * 4u;
        u32x4 a0 = nodes_soa[(c0 + 0u) * stride + item];
        u32x4 a1 = nodes_soa[(c0 + 1u) * stride + item];
        u32x4 a2 = nodes_soa[(c0 + 2u) * stride + item];
        u32x4 a3 = nodes_soa[(c0 + 3u) * stride + item];
        v_sha256_block(st,
            (prev_z << 16u) | (prev_w >> 16u), (prev_w << 16u) | (a0.x >> 16u),
            (a0.x << 16u) | (a0.y >> 16u), (a0.y << 16u) | (a0.z >> 16u),
            (a0.z << 16u) | (a0.w >> 16u), (a0.w << 16u) | (a1.x >> 16u),
            (a1.x << 16u) | (a1.y >> 16u), (a1.y << 16u) | (a1.z >> 16u),
            (a1.z << 16u) | (a1.w >> 16u), (a1.w << 16u) | (a2.x >> 16u),
            (a2.x << 16u) | (a2.y >> 16u), (a2.y << 16u) | (a2.z >> 16u),
            (a2.z << 16u) | (a2.w >> 16u), (a2.w << 16u) | (a3.x >> 16u),
            (a3.x << 16u) | (a3.y >> 16u), (a3.y << 16u) | (a3.z >> 16u),
            k);
        prev_z = a3.z;
        prev_w = a3.w;
    }

    const uint total_bits = (64u + 22u + COUNT * 16u) * 8u;
    if constexpr (COUNT == 35u) {
        v_sha256_block(st,
            (prev_z << 16u) | (prev_w >> 16u), (prev_w << 16u) | 0x8000u,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, total_bits, k);
    } else if constexpr (COUNT == 33u) {
        // Remaining 2 nodes: 31, 32 (8 words + 2 carry words = 10 words <= 14)
        u32x4 a0 = nodes_soa[31u * stride + item];
        u32x4 a1 = nodes_soa[32u * stride + item];
        v_sha256_block(st,
            (prev_z << 16u) | (prev_w >> 16u), (prev_w << 16u) | (a0.x >> 16u),
            (a0.x << 16u) | (a0.y >> 16u), (a0.y << 16u) | (a0.z >> 16u),
            (a0.z << 16u) | (a0.w >> 16u), (a0.w << 16u) | (a1.x >> 16u),
            (a1.x << 16u) | (a1.y >> 16u), (a1.y << 16u) | (a1.z >> 16u),
            (a1.z << 16u) | (a1.w >> 16u), (a1.w << 16u) | 0x8000u,
            0u, 0u, 0u, 0u, 0u, total_bits, k);
    } else {
        // COUNT == 14: remaining 3 nodes: 11, 12, 13 (12 words + 2 carry words = 14 words!)
        u32x4 a0 = nodes_soa[11u * stride + item];
        u32x4 a1 = nodes_soa[12u * stride + item];
        u32x4 a2 = nodes_soa[13u * stride + item];
        v_sha256_block(st,
            (prev_z << 16u) | (prev_w >> 16u), (prev_w << 16u) | (a0.x >> 16u),
            (a0.x << 16u) | (a0.y >> 16u), (a0.y << 16u) | (a0.z >> 16u),
            (a0.z << 16u) | (a0.w >> 16u), (a0.w << 16u) | (a1.x >> 16u),
            (a1.x << 16u) | (a1.y >> 16u), (a1.y << 16u) | (a1.z >> 16u),
            (a1.z << 16u) | (a1.w >> 16u), (a1.w << 16u) | (a2.x >> 16u),
            (a2.x << 16u) | (a2.y >> 16u), (a2.y << 16u) | (a2.z >> 16u),
            (a2.z << 16u) | (a2.w >> 16u), (a2.w << 16u) | 0x8000u,
            0u, total_bits, k);
    }
    return u32x4(st[0], st[1], st[2], st[3]);
}

__device__ __forceinline__ void emit_sha2_buckets(
    const VerifyDispatch& d,
    uint item,
    uint target_layer,
    u32x4 root_msg,
    const u32x4* sig_nodes,
    u32x4* wots_ends_soa,
    uint* bucket_counts,
    uint* bucket_items
) {
    uchar lens[35];
    wots_lengths_from_u32x4(root_msg, lens);
    uint layer_off = item * d.sig_nodes + d.fors_nodes + target_layer * (35u + d.hp);
    for (uint c = 0u; c < 35u; c++) {
        uint nib = uint(lens[c]);
        if (nib == 15u) {
            wots_ends_soa[c * d.batch_size + item] = load_be_node(sig_nodes, layer_off + c);
        } else {
            uint slot = atomicAdd(&bucket_counts[target_layer * 16u + nib], 1u);
            bucket_items[nib * d.bucket_stride + slot] = (item << 6u) | c;
        }
    }
}

/// SHA2 Verify Pass 1 (SoA): K * B threads, coalesced across items!
extern "C" __global__ void verify_sha2_fors_paths(
    const VerifyDispatch* __d_ptr,
    const uint* k_table,
    const VerifySha2Meta* metas,
    const u32x4* sig_nodes,
    u32x4* fors_roots_soa
) {
    const VerifyDispatch& d = *__d_ptr;
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;

    uint total = d.batch_size * d.k_trees;
    if (gid >= total) return;
    uint t = gid / d.batch_size;
    uint item = gid - t * d.batch_size;

    const VerifySha2Meta& m = metas[item];
    u32x4 m0 = make_adrs_m0(0u, m.idx_tree, 3u, m.idx_leaf);
    uint stride = 1u + d.a_height;
    uint base = item * d.sig_nodes + t * stride;

    uint tree_idx = (t << d.a_height) + m.fors_indices[t];
    u32x4 sk_nd = load_be_node(sig_nodes, base);
    u32x4 node = v_sha256_f_folded(
        m.mid_abcd[0], m.mid_abcd[1], m.mid_abcd[2], m.mid_abcd[3],
        m.mid_efgh[0], m.mid_efgh[1], m.mid_efgh[2], m.mid_efgh[3],
        m0.x, m0.y, m0.z, m0.w,
        tree_idx >> 16u,
        (tree_idx << 16u) | (sk_nd.x >> 16u),
        (sk_nd.x << 16u) | (sk_nd.y >> 16u),
        (sk_nd.y << 16u) | (sk_nd.z >> 16u),
        (sk_nd.z << 16u) | (sk_nd.w >> 16u),
        (sk_nd.w << 16u) | 0x8000u,
        k_table
    );
    for (uint h = 1u; h <= d.a_height; h++) {
        u32x4 auth = load_be_node(sig_nodes, base + h);
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        u32x4 left = is_right ? auth : node;
        u32x4 right = is_right ? node : auth;
        node = v_sha256_h(m, m0, h, tree_idx, left, right, k_table);
    }
    fors_roots_soa[t * d.batch_size + item] = node;
}

/// SHA2 Verify Pass 2: B threads compute unrolled SoA T_K -> emit layer-0 15-bucket queue!
extern "C" __global__ void verify_sha2_fors_tk(
    const VerifyDispatch* __d_ptr,
    const uint* k_table,
    const VerifySha2Meta* metas,
    const u32x4* sig_nodes,
    const u32x4* fors_roots_soa,
    u32x4* wots_ends_soa,
    uint* bucket_counts,
    uint* bucket_items
) {
    const VerifyDispatch& d = *__d_ptr;
    uint item = blockIdx.x * blockDim.x + threadIdx.x;

    if (item >= d.batch_size) return;
    const VerifySha2Meta& m = metas[item];
    u32x4 m0 = make_adrs_m0(0u, m.idx_tree, 4u, m.idx_leaf);
    u32x4 pk_fors = (d.k_trees == 14u)
        ? v_sha256_tl_soa<14u>(m, m0, fors_roots_soa, item, d.batch_size, k_table)
        : v_sha256_tl_soa<33u>(m, m0, fors_roots_soa, item, d.batch_size, k_table);
    emit_sha2_buckets(d, item, 0u, pk_fors, sig_nodes, wots_ends_soa, bucket_counts, bucket_items);
}

/// SHA2 Verify Layer Pass A: Single-dispatch 15-bucket warp-uniform WOTS+ chains (0% warp divergence!).
extern "C" __global__ void verify_sha2_wots_ends(
    const VerifyDispatch* __d_ptr,
    const uint* k_table,
    const VerifySha2Meta* metas,
    const u32x4* sig_nodes,
    const uint* bucket_counts,
    const uint* bucket_items,
    u32x4* wots_ends_soa
) {
    const VerifyDispatch& d = *__d_ptr;
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;

    uint j = d.layer;
    uint sg_id = gid >> 5u;
    uint lane = gid & 31u;

    uint bucket = 15u;
    uint idx_in_bucket = 0u;
    uint sg_cursor = 0u;
    for (uint bkt = 0u; bkt < 15u; bkt++) {
        uint cnt = bucket_counts[j * 16u + bkt];
        uint n_sgs = (cnt + 31u) >> 5u;
        if (sg_id < sg_cursor + n_sgs) {
            bucket = bkt;
            idx_in_bucket = ((sg_id - sg_cursor) << 5u) + lane;
            if (idx_in_bucket >= cnt) return;
            break;
        }
        sg_cursor += n_sgs;
    }
    if (bucket == 15u) return;

    uint packed = bucket_items[bucket * d.bucket_stride + idx_in_bucket];
    uint item = packed >> 6u;
    uint chain = packed & 63u;

    const VerifySha2Meta& m = metas[item];
    uint layer_off = d.fors_nodes + j * (35u + d.hp);
    u32x4 val = load_be_node(sig_nodes, item * d.sig_nodes + layer_off + chain);
    u32x4 m0 = make_adrs_m0(j, m.layer_trees[j], 0u, m.layer_leaves[j]);
    uint w4_i = chain << 16u;

    uint mid_a = m.mid_abcd[0], mid_b = m.mid_abcd[1], mid_c = m.mid_abcd[2], mid_d = m.mid_abcd[3];
    uint mid_e = m.mid_efgh[0], mid_f = m.mid_efgh[1], mid_g = m.mid_efgh[2], mid_h = m.mid_efgh[3];

    if (bucket == 14u) {
        val = v_sha256_f_folded(
            mid_a, mid_b, mid_c, mid_d, mid_e, mid_f, mid_g, mid_h,
            m0.x, m0.y, m0.z, m0.w, w4_i,
            (14u << 16u) | (val.x >> 16u),
            (val.x << 16u) | (val.y >> 16u),
            (val.y << 16u) | (val.z >> 16u),
            (val.z << 16u) | (val.w >> 16u),
            (val.w << 16u) | 0x8000u,
            k_table
        );
    } else {
        // Hoist Rounds 0..4 + 87.5% of Round 5 + W[16..21] invariants across the uniform (15 - bucket) loop!
        uint a5 = mid_a, b5 = mid_b, c5 = mid_c, d5 = mid_d;
        uint e5 = mid_e, f5 = mid_f, g5 = mid_g, h5 = mid_h;
        RND(a5,b5,c5,d5,e5,f5,g5,h5, m0.x, k_table[0]);
        RND(h5,a5,b5,c5,d5,e5,f5,g5, m0.y, k_table[1]);
        RND(g5,h5,a5,b5,c5,d5,e5,f5, m0.z, k_table[2]);
        RND(f5,g5,h5,a5,b5,c5,d5,e5, m0.w, k_table[3]);
        RND(e5,f5,g5,h5,a5,b5,c5,d5, w4_i, k_table[4]);
        uint r5_t1_base = c5 + (rotr32(h5, 6u) ^ rotr32(h5, 11u) ^ rotr32(h5, 25u)) + (((a5 ^ b5) & h5) ^ b5) + k_table[5];
        uint r5_s0_maj  = (rotr32(d5, 2u) ^ rotr32(d5, 13u) ^ rotr32(d5, 22u)) + ((d5 & e5) | (f5 & (d5 | e5)));
        uint c16 = m0.x + sigma0(m0.y);
        uint c17 = m0.y + sigma0(m0.z) + sigma1(816u);
        uint w18_base = m0.z + sigma0(m0.w);
        uint w19_const = m0.w + sigma0(w4_i) + sigma1(c17);
        uint s1_w19 = sigma1(w19_const);

        for (uint step = bucket; step < 15u; step++) {
            val = v_sha256_f_hoisted5(
                mid_a, mid_b, mid_c, mid_d,
                a5, b5, d5, e5, f5, g5, h5, r5_t1_base, r5_s0_maj,
                c16, c17, w18_base, w19_const, s1_w19, w4_i,
                step, val, k_table
            );
        }
    }
    wots_ends_soa[chain * d.batch_size + item] = val;
}

/// SHA2 Verify Layer Pass B: B threads compute unrolled SoA T_35 + HP XMSS auth -> next buckets or verdict.
extern "C" __global__ void verify_sha2_t35_auth(
    const VerifyDispatch* __d_ptr,
    const uint* k_table,
    const VerifySha2Meta* metas,
    const u32x4* sig_nodes,
    u32x4* wots_ends_soa,
    uint* bucket_counts,
    uint* bucket_items,
    uchar* verdicts
) {
    const VerifyDispatch& d = *__d_ptr;
    uint item = blockIdx.x * blockDim.x + threadIdx.x;

    if (item >= d.batch_size) return;
    const VerifySha2Meta& m = metas[item];
    uint j = d.layer;
    ulong tree = m.layer_trees[j];
    uint leaf = m.layer_leaves[j];

    u32x4 m0_pk = make_adrs_m0(j, tree, 1u, leaf);
    u32x4 node = v_sha256_tl_soa<35u>(m, m0_pk, wots_ends_soa, item, d.batch_size, k_table);

    u32x4 m0_tree = make_adrs_m0(j, tree, 2u, 0u);
    uint auth_base = item * d.sig_nodes + d.fors_nodes + j * (35u + d.hp) + 35u;
    uint tree_idx = leaf;
    for (uint h = 1u; h <= d.hp; h++) {
        u32x4 auth = load_be_node(sig_nodes, auth_base + (h - 1u));
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        u32x4 left = is_right ? auth : node;
        u32x4 right = is_right ? node : auth;
        node = v_sha256_h(m, m0_tree, h, tree_idx, left, right, k_table);
    }

    if (j + 1u < d.d_layers) {
        emit_sha2_buckets(d, item, j + 1u, node, sig_nodes, wots_ends_soa, bucket_counts, bucket_items);
    } else {
        bool ok = (node.x == m.pk_root[0]) && (node.y == m.pk_root[1])
               && (node.z == m.pk_root[2]) && (node.w == m.pk_root[3]);
        verdicts[item] = ok ? uchar(1) : uchar(0);
    }
}

// ============================================================================
// PART B: SLH-DSA-SHAKE-128{s,f} GPU VERIFY KERNELS (Bit-interleaved 32-bit!)
// ============================================================================

__device__ __forceinline__ ulong make_adrs2(uint adrs_type, uint keypair) {
    return (ulong(adrs_type) << 24) | (ulong(bswap32(keypair)) << 32);
}

__device__ __forceinline__ ulong make_adrs3(uint word6, uint word7) {
    return ulong(bswap32(word6)) | (ulong(bswap32(word7)) << 32);
}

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

#define BI_KECCAK_MID_ROUNDS() \
    for (uint r = 1u; r < 23u; r++) { \
        c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20; \
        c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21; \
        c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22; \
        c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23; \
        c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24; \
        d0 = c4 ^ ROL_BI_1(c1); \
        d1 = c0 ^ ROL_BI_1(c2); \
        d2 = c1 ^ ROL_BI_1(c3); \
        d3 = c2 ^ ROL_BI_1(c4); \
        d4 = c3 ^ ROL_BI_1(c0); \
        a0 ^= d0; \
        u32x2 t = a1; \
        a1  = ROL_BI_EVEN(a6  ^ d1, 22u); \
        a6  = ROL_BI_EVEN(a9  ^ d4, 10u); \
        a9  = ROL_BI_ODD(a22 ^ d2, 30u); \
        a22 = ROL_BI_ODD(a14 ^ d4, 19u); \
        a14 = ROL_BI_EVEN(a20 ^ d0, 9u); \
        a20 = ROL_BI_EVEN(a2  ^ d2, 31u); \
        a2  = ROL_BI_ODD(a12 ^ d2, 21u); \
        a12 = ROL_BI_ODD(a13 ^ d3, 12u); \
        a13 = ROL_BI_EVEN(a19 ^ d4, 4u); \
        a19 = ROL_BI_EVEN(a23 ^ d3, 28u); \
        a23 = ROL_BI_ODD(a15 ^ d0, 20u); \
        a15 = ROL_BI_ODD(a4  ^ d4, 13u); \
        a4  = ROL_BI_EVEN(a24 ^ d4, 7u); \
        a24 = ROL_BI_EVEN(a21 ^ d1, 1u); \
        a21 = ROL_BI_ODD(a8  ^ d3, 27u); \
        a8  = ROL_BI_ODD(a16 ^ d1, 22u); \
        a16 = ROL_BI_EVEN(a5  ^ d0, 18u); \
        a5  = ROL_BI_EVEN(a3  ^ d3, 14u); \
        a3  = ROL_BI_ODD(a18 ^ d3, 10u); \
        a18 = ROL_BI_ODD(a17 ^ d2, 7u); \
        a17 = ROL_BI_EVEN(a11 ^ d1, 5u); \
        a11 = ROL_BI_EVEN(a7  ^ d2, 3u); \
        a7  = ROL_BI_ODD(a10 ^ d0, 1u); \
        a10 = ROL_BI_1(t ^ d1); \
        BI_CHI_ROW(a0, a1, a2, a3, a4); \
        BI_CHI_ROW(a5, a6, a7, a8, a9); \
        BI_CHI_ROW(a10, a11, a12, a13, a14); \
        BI_CHI_ROW(a15, a16, a17, a18, a19); \
        BI_CHI_ROW(a20, a21, a22, a23, a24); \
        a0 ^= rc_bi[r]; \
    }

#define BI_KECCAK_LAST_ROUND(out0, out1) do { \
    c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20; \
    c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21; \
    c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22; \
    c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23; \
    c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24; \
    d0 = c4 ^ ROL_BI_1(c1); \
    d1 = c0 ^ ROL_BI_1(c2); \
    d2 = c1 ^ ROL_BI_1(c3); \
    d3 = c2 ^ ROL_BI_1(c4); \
    u32x2 b0 = a0 ^ d0; \
    u32x2 b1 = ROL_BI_EVEN(a6  ^ d1, 22u); \
    u32x2 b2 = ROL_BI_ODD(a12 ^ d2, 21u); \
    u32x2 b3 = ROL_BI_ODD(a18 ^ d3, 10u); \
    out0 = (b0 ^ ((~b1) & b2)) ^ rc_bi[23]; \
    out1 = b1 ^ ((~b2) & b3); \
} while (0)

__device__ __forceinline__ void v_shake_f_bi(
    u32x2 pk0, u32x2 pk1,
    u32x2 ad0, u32x2 ad1, u32x2 ad2, u32x2 ad3,
    u32x2 in0, u32x2 in1,
    const u32x2* rc_bi,
    u32x2& out0,
    u32x2& out1
) {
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

    u32x2 a0  = pk0 ^ d0;
    u32x2 a1  = ROL_BI_EVEN(in0 ^ d1, 22u);
    u32x2 a2  = ROL_BI_ODD(d2, 21u);
    u32x2 a3  = ROL_BI_ODD(d3, 10u);
    u32x2 a4  = ROL_BI_EVEN(d4, 7u);
    u32x2 a5  = ROL_BI_EVEN(ad1 ^ d3, 14u);
    u32x2 a6  = ROL_BI_EVEN(d4, 10u);
    u32x2 a7  = ROL_BI_ODD(d0, 1u);
    u32x2 a8  = ROL_BI_ODD((u32x2(0u, 0x80000000u) ^ d1), 22u);
    u32x2 a9  = ROL_BI_ODD(d2, 30u);
    u32x2 a10 = ROL_BI_1(pk1 ^ d1);
    u32x2 a11 = ROL_BI_EVEN(in1 ^ d2, 3u);
    u32x2 a12 = ROL_BI_ODD(d3, 12u);
    u32x2 a13 = ROL_BI_EVEN(d4, 4u);
    u32x2 a14 = ROL_BI_EVEN(d0, 9u);
    u32x2 a15 = ROL_BI_ODD(ad2 ^ d4, 13u);
    u32x2 a16 = ROL_BI_EVEN(ad3 ^ d0, 18u);
    u32x2 a17 = ROL_BI_EVEN(d1, 5u);
    u32x2 a18 = ROL_BI_ODD(d2, 7u);
    u32x2 a19 = ROL_BI_EVEN(d3, 28u);
    u32x2 a20 = ROL_BI_EVEN(ad0 ^ d2, 31u);
    u32x2 a21 = ROL_BI_ODD((u32x2(0x7u, 0x3u) ^ d3), 27u);
    u32x2 a22 = ROL_BI_ODD(d4, 19u);
    u32x2 a23 = ROL_BI_ODD(d0, 20u);
    u32x2 a24 = ROL_BI_EVEN(d1, 1u);

    BI_CHI_ROW(a0, a1, a2, a3, a4);
    BI_CHI_ROW(a5, a6, a7, a8, a9);
    BI_CHI_ROW(a10, a11, a12, a13, a14);
    BI_CHI_ROW(a15, a16, a17, a18, a19);
    BI_CHI_ROW(a20, a21, a22, a23, a24);
    a0 ^= rc_bi[0];

    BI_KECCAK_MID_ROUNDS();
    BI_KECCAK_LAST_ROUND(out0, out1);
}

// Peeled Round 0 (13 zero lanes) + truncated Round 23 for 80-byte H(PK.seed, ADRS, L, R)!
__device__ __forceinline__ void v_shake_h_bi(
    u32x2 pk0, u32x2 pk1,
    u32x2 ad0, u32x2 ad1, u32x2 ad2, u32x2 ad3,
    u32x2 l0, u32x2 l1, u32x2 r0, u32x2 r1,
    const u32x2* rc_bi,
    u32x2& out0,
    u32x2& out1
) {
    // Non-zero lanes: 0=pk0, 1=pk1, 2=ad0, 3=ad1, 4=ad2, 5=ad3, 6=l0, 7=l1, 8=r0, 9=r1, 10=(7,3), 16=(0,0x80000000)
    u32x2 c0 = pk0 ^ ad3 ^ u32x2(0x7u, 0x3u);
    u32x2 c1 = pk1 ^ l0 ^ u32x2(0u, 0x80000000u);
    u32x2 c2 = ad0 ^ l1;
    u32x2 c3 = ad1 ^ r0;
    u32x2 c4 = ad2 ^ r1;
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
    u32x2 a6  = ROL_BI_EVEN(r1 ^ d4, 10u);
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
    u32x2 a21 = ROL_BI_ODD(r0 ^ d3, 27u);
    u32x2 a22 = ROL_BI_ODD(d4, 19u);
    u32x2 a23 = ROL_BI_ODD(d0, 20u);
    u32x2 a24 = ROL_BI_EVEN(d1, 1u);

    BI_CHI_ROW(a0, a1, a2, a3, a4);
    BI_CHI_ROW(a5, a6, a7, a8, a9);
    BI_CHI_ROW(a10, a11, a12, a13, a14);
    BI_CHI_ROW(a15, a16, a17, a18, a19);
    BI_CHI_ROW(a20, a21, a22, a23, a24);
    a0 ^= rc_bi[0];

    BI_KECCAK_MID_ROUNDS();
    BI_KECCAK_LAST_ROUND(out0, out1);
}

__device__ __forceinline__ void v_keccak_f1600_bi(u32x2* st, const u32x2* rc_bi) {
    u32x2 a0  = st[0],  a1  = st[1],  a2  = st[2],  a3  = st[3],  a4  = st[4];
    u32x2 a5  = st[5],  a6  = st[6],  a7  = st[7],  a8  = st[8],  a9  = st[9];
    u32x2 a10 = st[10], a11 = st[11], a12 = st[12], a13 = st[13], a14 = st[14];
    u32x2 a15 = st[15], a16 = st[16], a17 = st[17], a18 = st[18], a19 = st[19];
    u32x2 a20 = st[20], a21 = st[21], a22 = st[22], a23 = st[23], a24 = st[24];

    for (uint r = 0u; r < 24u; r++) {
        u32x2 c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
        u32x2 c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
        u32x2 c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
        u32x2 c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
        u32x2 c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

        u32x2 d0 = c4 ^ ROL_BI_1(c1);
        u32x2 d1 = c0 ^ ROL_BI_1(c2);
        u32x2 d2 = c1 ^ ROL_BI_1(c3);
        u32x2 d3 = c2 ^ ROL_BI_1(c4);
        u32x2 d4 = c3 ^ ROL_BI_1(c0);

        a0 ^= d0;
        u32x2 t = a1;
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

    st[0]  = a0;  st[1]  = a1;  st[2]  = a2;  st[3]  = a3;  st[4]  = a4;
    st[5]  = a5;  st[6]  = a6;  st[7]  = a7;  st[8]  = a8;  st[9]  = a9;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

// Zero-spill statically-indexed SoA bit-interleaved SHAKE T_l (COUNT = 14, 33, or 35):
// Every `st[i]` index is a compile-time constant -> 0 bytes of scratch spills on RDNA 3.5!
template <uint COUNT>
__device__ __forceinline__ u64x2 v_shake_tl_soa_bi(
    const VerifyShakeMeta& m,
    ulong ad0, ulong ad1, ulong ad2,
    const u64x2* nodes_soa,
    uint item,
    uint stride,
    const u32x2* rc_bi
) {
    u32x2 st[25];
    #pragma unroll
    for (uint i = 0u; i < 25u; i++) st[i] = u32x2(0u, 0u);
    st[0] = m.pk_seed_bi[0];
    st[1] = m.pk_seed_bi[1];
    st[2] = to_bi(ad0);
    st[3] = to_bi(ad1);
    st[4] = to_bi(ad2);

    #define LD_V(idx) nodes_soa[(idx) * stride + item]
    // Block 0: header(6) + nodes 0..4 (10) + node 5.x (1) = 17 lanes
    u64x2 n;
    n = LD_V(0u);  st[6]  ^= to_bi(n.x); st[7]  ^= to_bi(n.y);
    n = LD_V(1u);  st[8]  ^= to_bi(n.x); st[9]  ^= to_bi(n.y);
    n = LD_V(2u);  st[10] ^= to_bi(n.x); st[11] ^= to_bi(n.y);
    n = LD_V(3u);  st[12] ^= to_bi(n.x); st[13] ^= to_bi(n.y);
    n = LD_V(4u);  st[14] ^= to_bi(n.x); st[15] ^= to_bi(n.y);
    u64x2 n5 = LD_V(5u); st[16] ^= to_bi(n5.x);
    v_keccak_f1600_bi(st, rc_bi);

    // Block 1: node 5.y (1) + nodes 6..13 (16) = 17 lanes
    st[0] ^= to_bi(n5.y);
    n = LD_V(6u);  st[1]  ^= to_bi(n.x); st[2]  ^= to_bi(n.y);
    n = LD_V(7u);  st[3]  ^= to_bi(n.x); st[4]  ^= to_bi(n.y);
    n = LD_V(8u);  st[5]  ^= to_bi(n.x); st[6]  ^= to_bi(n.y);
    n = LD_V(9u);  st[7]  ^= to_bi(n.x); st[8]  ^= to_bi(n.y);
    n = LD_V(10u); st[9]  ^= to_bi(n.x); st[10] ^= to_bi(n.y);
    n = LD_V(11u); st[11] ^= to_bi(n.x); st[12] ^= to_bi(n.y);
    n = LD_V(12u); st[13] ^= to_bi(n.x); st[14] ^= to_bi(n.y);
    n = LD_V(13u); st[15] ^= to_bi(n.x); st[16] ^= to_bi(n.y);
    v_keccak_f1600_bi(st, rc_bi);

    if constexpr (COUNT == 14u) {
        // Exact rate boundary: 34 lanes absorbed -> dedicated padding-only block
        st[0]  ^= u32x2(0x7u, 0x3u);
        st[16] ^= u32x2(0u, 0x80000000u);
        v_keccak_f1600_bi(st, rc_bi);
    } else {
        // Block 2: nodes 14..21 (16) + node 22.x (1) = 17 lanes
        n = LD_V(14u); st[0]  ^= to_bi(n.x); st[1]  ^= to_bi(n.y);
        n = LD_V(15u); st[2]  ^= to_bi(n.x); st[3]  ^= to_bi(n.y);
        n = LD_V(16u); st[4]  ^= to_bi(n.x); st[5]  ^= to_bi(n.y);
        n = LD_V(17u); st[6]  ^= to_bi(n.x); st[7]  ^= to_bi(n.y);
        n = LD_V(18u); st[8]  ^= to_bi(n.x); st[9]  ^= to_bi(n.y);
        n = LD_V(19u); st[10] ^= to_bi(n.x); st[11] ^= to_bi(n.y);
        n = LD_V(20u); st[12] ^= to_bi(n.x); st[13] ^= to_bi(n.y);
        n = LD_V(21u); st[14] ^= to_bi(n.x); st[15] ^= to_bi(n.y);
        u64x2 n22 = LD_V(22u); st[16] ^= to_bi(n22.x);
        v_keccak_f1600_bi(st, rc_bi);

        // Block 3: node 22.y (1) + nodes 23..30 (16) = 17 lanes
        st[0] ^= to_bi(n22.y);
        n = LD_V(23u); st[1]  ^= to_bi(n.x); st[2]  ^= to_bi(n.y);
        n = LD_V(24u); st[3]  ^= to_bi(n.x); st[4]  ^= to_bi(n.y);
        n = LD_V(25u); st[5]  ^= to_bi(n.x); st[6]  ^= to_bi(n.y);
        n = LD_V(26u); st[7]  ^= to_bi(n.x); st[8]  ^= to_bi(n.y);
        n = LD_V(27u); st[9]  ^= to_bi(n.x); st[10] ^= to_bi(n.y);
        n = LD_V(28u); st[11] ^= to_bi(n.x); st[12] ^= to_bi(n.y);
        n = LD_V(29u); st[13] ^= to_bi(n.x); st[14] ^= to_bi(n.y);
        n = LD_V(30u); st[15] ^= to_bi(n.x); st[16] ^= to_bi(n.y);
        v_keccak_f1600_bi(st, rc_bi);

        if constexpr (COUNT == 33u) {
            n = LD_V(31u); st[0] ^= to_bi(n.x); st[1] ^= to_bi(n.y);
            n = LD_V(32u); st[2] ^= to_bi(n.x); st[3] ^= to_bi(n.y);
            st[4]  ^= u32x2(0x7u, 0x3u);
            st[16] ^= u32x2(0u, 0x80000000u);
            v_keccak_f1600_bi(st, rc_bi);
        } else {
            // COUNT == 35
            n = LD_V(31u); st[0] ^= to_bi(n.x); st[1] ^= to_bi(n.y);
            n = LD_V(32u); st[2] ^= to_bi(n.x); st[3] ^= to_bi(n.y);
            n = LD_V(33u); st[4] ^= to_bi(n.x); st[5] ^= to_bi(n.y);
            n = LD_V(34u); st[6] ^= to_bi(n.x); st[7] ^= to_bi(n.y);
            st[8]  ^= u32x2(0x7u, 0x3u);
            st[16] ^= u32x2(0u, 0x80000000u);
            v_keccak_f1600_bi(st, rc_bi);
        }
    }
    #undef LD_V
    return u64x2(from_bi(st[0]), from_bi(st[1]));
}

__device__ __forceinline__ void emit_shake_buckets(
    const VerifyDispatch& d,
    uint item,
    uint target_layer,
    u64x2 root_msg,
    const u64x2* sig_nodes,
    u64x2* wots_ends_soa,
    uint* bucket_counts,
    uint* bucket_items
) {
    uchar lens[35];
    wots_lengths_from_u64x2(root_msg, lens);
    uint layer_off = item * d.sig_nodes + d.fors_nodes + target_layer * (35u + d.hp);
    for (uint c = 0u; c < 35u; c++) {
        uint nib = uint(lens[c]);
        if (nib == 15u) {
            wots_ends_soa[c * d.batch_size + item] = sig_nodes[layer_off + c];
        } else {
            uint slot = atomicAdd(&bucket_counts[target_layer * 16u + nib], 1u);
            bucket_items[nib * d.bucket_stride + slot] = (item << 6u) | c;
        }
    }
}

/// SHAKE Verify Pass 1 (SoA): K * B threads, coalesced across items!
extern "C" __global__ void verify_shake_fors_paths(
    const VerifyDispatch* __d_ptr,
    const u32x2* rc_bi,
    const VerifyShakeMeta* metas,
    const u64x2* sig_nodes,
    u64x2* fors_roots_soa
) {
    const VerifyDispatch& d = *__d_ptr;
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;

    uint total = d.batch_size * d.k_trees;
    if (gid >= total) return;
    uint t = gid / d.batch_size;
    uint item = gid - t * d.batch_size;

    const VerifyShakeMeta& m = metas[item];
    u32x2 pk0 = m.pk_seed_bi[0];
    u32x2 pk1 = m.pk_seed_bi[1];
    u32x2 ad0 = u32x2(0u, 0u);
    u32x2 ad1 = to_bi(bswap64(m.idx_tree));
    u32x2 ad2 = to_bi(make_adrs2(3u, m.idx_leaf));

    uint stride = 1u + d.a_height;
    uint base = item * d.sig_nodes + t * stride;
    uint tree_idx = (t << d.a_height) + m.fors_indices[t];

    u64x2 sk_nd = sig_nodes[base];
    u32x2 v0, v1;
    v_shake_f_bi(pk0, pk1, ad0, ad1, ad2, to_bi(make_adrs3(0u, tree_idx)),
                 to_bi(sk_nd.x), to_bi(sk_nd.y), rc_bi, v0, v1);

    for (uint h = 1u; h <= d.a_height; h++) {
        u64x2 auth = sig_nodes[base + h];
        u32x2 a0 = to_bi(auth.x), a1 = to_bi(auth.y);
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        u32x2 l0 = is_right ? a0 : v0;
        u32x2 l1 = is_right ? a1 : v1;
        u32x2 r0 = is_right ? v0 : a0;
        u32x2 r1 = is_right ? v1 : a1;
        v_shake_h_bi(pk0, pk1, ad0, ad1, ad2, to_bi(make_adrs3(h, tree_idx)),
                     l0, l1, r0, r1, rc_bi, v0, v1);
    }
    fors_roots_soa[t * d.batch_size + item] = u64x2(from_bi(v0), from_bi(v1));
}

/// SHAKE Verify Pass 2: B threads compute unrolled SoA T_K -> emit layer-0 15-bucket queue!
extern "C" __global__ void verify_shake_fors_tk(
    const VerifyDispatch* __d_ptr,
    const u32x2* rc_bi,
    const VerifyShakeMeta* metas,
    const u64x2* sig_nodes,
    const u64x2* fors_roots_soa,
    u64x2* wots_ends_soa,
    uint* bucket_counts,
    uint* bucket_items
) {
    const VerifyDispatch& d = *__d_ptr;
    uint item = blockIdx.x * blockDim.x + threadIdx.x;

    if (item >= d.batch_size) return;
    const VerifyShakeMeta& m = metas[item];
    ulong ad1 = bswap64(m.idx_tree);
    ulong ad2 = make_adrs2(4u, m.idx_leaf);
    u64x2 pk_fors = (d.k_trees == 14u)
        ? v_shake_tl_soa_bi<14u>(m, 0UL, ad1, ad2, fors_roots_soa, item, d.batch_size, rc_bi)
        : v_shake_tl_soa_bi<33u>(m, 0UL, ad1, ad2, fors_roots_soa, item, d.batch_size, rc_bi);
    emit_shake_buckets(d, item, 0u, pk_fors, sig_nodes, wots_ends_soa, bucket_counts, bucket_items);
}

/// SHAKE Verify Layer Pass A: Single-dispatch 15-bucket warp-uniform WOTS+ chains (0% divergence!).
extern "C" __global__ void verify_shake_wots_ends(
    const VerifyDispatch* __d_ptr,
    const u32x2* rc_bi,
    const VerifyShakeMeta* metas,
    const u64x2* sig_nodes,
    const uint* bucket_counts,
    const uint* bucket_items,
    u64x2* wots_ends_soa
) {
    const VerifyDispatch& d = *__d_ptr;
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;

    uint j = d.layer;
    uint sg_id = gid >> 5u;
    uint lane = gid & 31u;

    uint bucket = 15u;
    uint idx_in_bucket = 0u;
    uint sg_cursor = 0u;
    for (uint bkt = 0u; bkt < 15u; bkt++) {
        uint cnt = bucket_counts[j * 16u + bkt];
        uint n_sgs = (cnt + 31u) >> 5u;
        if (sg_id < sg_cursor + n_sgs) {
            bucket = bkt;
            idx_in_bucket = ((sg_id - sg_cursor) << 5u) + lane;
            if (idx_in_bucket >= cnt) return;
            break;
        }
        sg_cursor += n_sgs;
    }
    if (bucket == 15u) return;

    uint packed = bucket_items[bucket * d.bucket_stride + idx_in_bucket];
    uint item = packed >> 6u;
    uint chain = packed & 63u;

    const VerifyShakeMeta& m = metas[item];
    uint layer_off = d.fors_nodes + j * (35u + d.hp);
    u64x2 nd = sig_nodes[item * d.sig_nodes + layer_off + chain];

    u32x2 pk0 = m.pk_seed_bi[0];
    u32x2 pk1 = m.pk_seed_bi[1];
    u32x2 ad0 = to_bi(ulong(j) << 24);
    u32x2 ad1 = to_bi(bswap64(m.layer_trees[j]));
    u32x2 ad2 = to_bi(make_adrs2(0u, m.layer_leaves[j]));
    u32x2 ad3_base = to_bi(make_adrs3(chain, 0u));
    u32x2 v0 = to_bi(nd.x);
    u32x2 v1 = to_bi(nd.y);

    for (uint step = bucket; step < 15u; step++) {
        uint step_even = ((step & 1u) << 28) | (((step >> 2) & 1u) << 29);
        uint step_odd  = (((step >> 1) & 1u) << 28) | (((step >> 3) & 1u) << 29);
        u32x2 ad3 = u32x2(ad3_base.x | step_even, ad3_base.y | step_odd);
        v_shake_f_bi(pk0, pk1, ad0, ad1, ad2, ad3, v0, v1, rc_bi, v0, v1);
    }
    wots_ends_soa[chain * d.batch_size + item] = u64x2(from_bi(v0), from_bi(v1));
}

/// SHAKE Verify Layer Pass B: B threads compute unrolled SoA T_35 + HP XMSS auth -> next buckets or verdict.
extern "C" __global__ void verify_shake_t35_auth(
    const VerifyDispatch* __d_ptr,
    const u32x2* rc_bi,
    const VerifyShakeMeta* metas,
    const u64x2* sig_nodes,
    u64x2* wots_ends_soa,
    uint* bucket_counts,
    uint* bucket_items,
    uchar* verdicts
) {
    const VerifyDispatch& d = *__d_ptr;
    uint item = blockIdx.x * blockDim.x + threadIdx.x;

    if (item >= d.batch_size) return;
    const VerifyShakeMeta& m = metas[item];
    uint j = d.layer;
    ulong ad0_u = ulong(j) << 24;
    ulong ad1_u = bswap64(m.layer_trees[j]);
    uint leaf = m.layer_leaves[j];

    u64x2 pk_wots = v_shake_tl_soa_bi<35u>(
        m, ad0_u, ad1_u, make_adrs2(1u, leaf),
        wots_ends_soa, item, d.batch_size, rc_bi
    );

    u32x2 pk0 = m.pk_seed_bi[0];
    u32x2 pk1 = m.pk_seed_bi[1];
    u32x2 ad0 = to_bi(ad0_u);
    u32x2 ad1 = to_bi(ad1_u);
    u32x2 ad2 = to_bi(make_adrs2(2u, 0u));
    u32x2 v0 = to_bi(pk_wots.x);
    u32x2 v1 = to_bi(pk_wots.y);

    uint auth_base = item * d.sig_nodes + d.fors_nodes + j * (35u + d.hp) + 35u;
    uint tree_idx = leaf;
    for (uint h = 1u; h <= d.hp; h++) {
        u64x2 auth = sig_nodes[auth_base + (h - 1u)];
        u32x2 a0 = to_bi(auth.x), a1 = to_bi(auth.y);
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        u32x2 l0 = is_right ? a0 : v0;
        u32x2 l1 = is_right ? a1 : v1;
        u32x2 r0 = is_right ? v0 : a0;
        u32x2 r1 = is_right ? v1 : a1;
        v_shake_h_bi(pk0, pk1, ad0, ad1, ad2, to_bi(make_adrs3(h, tree_idx)),
                     l0, l1, r0, r1, rc_bi, v0, v1);
    }

    u64x2 root = u64x2(from_bi(v0), from_bi(v1));
    if (j + 1u < d.d_layers) {
        emit_shake_buckets(d, item, j + 1u, root, sig_nodes, wots_ends_soa, bucket_counts, bucket_items);
    } else {
        bool ok = (root.x == m.pk_root[0]) && (root.y == m.pk_root[1]);
        verdicts[item] = ok ? uchar(1) : uchar(0);
    }
}
