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


struct SlhGpuParams {
    uint mid_abcd[4];
    uint mid_efgh[4];
    uint sk_seed[4];
    uint xmss_leaves;     // 512 for 128s, 8 for 128f
    uint active_layers;   // 7 (or 6 cached) for 128s
    uint hp;              // 9 for 128s, 3 for 128f
    uint batch_size;      // 1 for single-sig, <=16 for sign_batch
    ulong layer_trees[24];
    uint layer_leaves[24];
    // Precomputed 3-round layer-uniform WOTS_HASH state & schedule invariants (leaf < 65536):
    // hash_st3[layer] = { f, g, h, a, b, c, d, e } right after RND 0..2 on (w0, w1, w2).
    uint hash_st3[24][8];
    uint c16[24];         // w0 + sigma0(w1)
    uint c17[24];         // w1 + sigma0(w2) + sigma1(816)
    uint c19_s1[24];      // sigma1(c17)
    uint w2_hash[24];     // (uint(tree & 0xFF) << 24)
};

__device__ __forceinline__ uint rotr32(uint x, uint n) {
    return hip_rotl32(x, 32u - n);
}

__device__ __forceinline__ uint sigma0(uint x) {
    return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u);
}

__device__ __forceinline__ uint sigma1(uint x) {
    return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u);
}

// Empirically fastest AGX (Apple M4 Max GPU) SHA-256 round (2.22+ Ghash/s, maxTG=1024)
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

#define SCH(x0, x1, x9, x14) ( \
    (x0) += sigma0(x1) + (x9) + sigma1(x14) \
)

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

__device__ __forceinline__ u32x4 sha256_f_reg(
    const SlhGpuParams& p,
    u32x4 m0,
    uint chain,
    uint step,
    u32x4 inp,
    const uint* k
) {
    uint w0 = m0.x, w1 = m0.y, w2 = m0.z, w3 = m0.w;
    uint w4 = chain << 16u;
    uint w5 = (step << 16u) | (inp.x >> 16u);
    uint w6 = (inp.x << 16u) | (inp.y >> 16u);
    uint w7 = (inp.y << 16u) | (inp.z >> 16u);
    uint w8 = (inp.z << 16u) | (inp.w >> 16u);
    uint w9 = (inp.w << 16u) | 0x8000u;
    uint w10 = 0u, w11 = 0u, w12 = 0u, w13 = 0u, w14 = 0u, w15 = 816u;

    uint a = p.mid_abcd[0], b = p.mid_abcd[1], c = p.mid_abcd[2], d = p.mid_abcd[3];
    uint e = p.mid_efgh[0], f = p.mid_efgh[1], g = p.mid_efgh[2], h = p.mid_efgh[3];

    RND(a,b,c,d,e,f,g,h, w0, k[0]);
    RND(h,a,b,c,d,e,f,g, w1, k[1]);
    RND(g,h,a,b,c,d,e,f, w2, k[2]);
    RND(f,g,h,a,b,c,d,e, w3, k[3]);
    RND(e,f,g,h,a,b,c,d, w4, k[4]);
    RND(d,e,f,g,h,a,b,c, w5, k[5]);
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

    BLOCK16(16);
    BLOCK16(32);
    BLOCK16(48);

    return u32x4(p.mid_abcd[0] + a, p.mid_abcd[1] + b, p.mid_abcd[2] + c, p.mid_abcd[3] + d);
}

// Specialized WOTS_HASH F(PK.seed, ADRS, inp) starting at Round 5 (Rounds 0..4 + 87.5% of Round 5
// hoisted outside the 15-step loop!) with folded W[16..31] schedule invariants (~16% fewer ALU ops/hash).
__device__ __forceinline__ u32x4 sha256_f_hash_fast(
    const SlhGpuParams& p,
    uint layer,
    uint a5, uint b5, uint d5, uint e5, uint f5, uint g5, uint h5,
    uint r5_t1_base,
    uint r5_s0_maj,
    uint w4_init,
    uint w18_base,
    uint w19_const,
    uint s1_w19,
    uint step,
    u32x4 inp,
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

    // Folded BLOCK16(16) exploiting w10..w14 == 0 and layer/invariants:
    uint w0  = p.c16[layer] + w9;                      RND(a,b,c,d,e,f,g,h, w0,  k[16]);
    uint w1  = p.c17[layer];                           RND(h,a,b,c,d,e,f,g, w1,  k[17]);
    uint w2  = w18_base + sigma1(w0);                  RND(g,h,a,b,c,d,e,f, w2,  k[18]);
    uint w3  = w19_const;                              RND(f,g,h,a,b,c,d,e, w3,  k[19]);
    uint w4  = w4_init + sigma0(w5) + sigma1(w2);      RND(e,f,g,h,a,b,c,d, w4,  k[20]);
    w5       = w5 + sigma0(w6) + s1_w19;               RND(d,e,f,g,h,a,b,c, w5,  k[21]);
    w6       = w6 + sigma0(w7) + 816u + sigma1(w4);    RND(c,d,e,f,g,h,a,b, w6,  k[22]);
    w7       = w7 + sigma0(w8) + w0 + sigma1(w5);      RND(b,c,d,e,f,g,h,a, w7,  k[23]);
    w8       = w8 + sigma0(w9) + w1 + sigma1(w6);      RND(a,b,c,d,e,f,g,h, w8,  k[24]);
    w9       = w9 + w2 + sigma1(w7);                   RND(h,a,b,c,d,e,f,g, w9,  k[25]);
    uint w10 = w3 + sigma1(w8);                        RND(g,h,a,b,c,d,e,f, w10, k[26]);
    uint w11 = w4 + sigma1(w9);                        RND(f,g,h,a,b,c,d,e, w11, k[27]);
    uint w12 = w5 + sigma1(w10);                       RND(e,f,g,h,a,b,c,d, w12, k[28]);
    uint w13 = w6 + sigma1(w11);                       RND(d,e,f,g,h,a,b,c, w13, k[29]);
    uint w14 = sigma0(816u) + w7 + sigma1(w12);        RND(c,d,e,f,g,h,a,b, w14, k[30]);
    uint w15 = 816u + sigma0(w0) + w8 + sigma1(w13);   RND(b,c,d,e,f,g,h,a, w15, k[31]);

    BLOCK16(32);
    BLOCK16(48);

    return u32x4(p.mid_abcd[0] + a, p.mid_abcd[1] + b, p.mid_abcd[2] + c, p.mid_abcd[3] + d);
}

__device__ __forceinline__ void sha256_block_reg(
    uint st[8],
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    uint w8, uint w9, uint w10, uint w11,
    uint w12, uint w13, uint w14, uint w15,
    const uint* k
) {
    uint a = st[0], b = st[1], c = st[2], d = st[3];
    uint e = st[4], f = st[5], g = st[6], h = st[7];

    RND(a,b,c,d,e,f,g,h, w0,  k[0]);
    RND(h,a,b,c,d,e,f,g, w1,  k[1]);
    RND(g,h,a,b,c,d,e,f, w2,  k[2]);
    RND(f,g,h,a,b,c,d,e, w3,  k[3]);
    RND(e,f,g,h,a,b,c,d, w4,  k[4]);
    RND(d,e,f,g,h,a,b,c, w5,  k[5]);
    RND(c,d,e,f,g,h,a,b, w6,  k[6]);
    RND(b,c,d,e,f,g,h,a, w7,  k[7]);
    RND(a,b,c,d,e,f,g,h, w8,  k[8]);
    RND(h,a,b,c,d,e,f,g, w9,  k[9]);
    RND(g,h,a,b,c,d,e,f, w10, k[10]);
    RND(f,g,h,a,b,c,d,e, w11, k[11]);
    RND(e,f,g,h,a,b,c,d, w12, k[12]);
    RND(d,e,f,g,h,a,b,c, w13, k[13]);
    RND(c,d,e,f,g,h,a,b, w14, k[14]);
    RND(b,c,d,e,f,g,h,a, w15, k[15]);

    BLOCK16(16);
    BLOCK16(32);
    BLOCK16(48);

    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

__device__ __forceinline__ u32x4 sha256_h_reg(
    const SlhGpuParams& p,
    u32x4 m0,
    uint height,
    uint tree_idx,
    u32x4 left,
    u32x4 right,
    const uint* k
) {
    uint st[8] = {
        p.mid_abcd[0], p.mid_abcd[1], p.mid_abcd[2], p.mid_abcd[3],
        p.mid_efgh[0], p.mid_efgh[1], p.mid_efgh[2], p.mid_efgh[3]
    };
    sha256_block_reg(st,
        m0.x, m0.y, m0.z, m0.w | (height >> 16u),
        (height << 16u) | (tree_idx >> 16u),
        (tree_idx << 16u) | (left.x >> 16u),
        (left.x << 16u) | (left.y >> 16u),
        (left.y << 16u) | (left.z >> 16u),
        (left.z << 16u) | (left.w >> 16u),
        (left.w << 16u) | (right.x >> 16u),
        (right.x << 16u) | (right.y >> 16u),
        (right.y << 16u) | (right.z >> 16u),
        (right.z << 16u) | (right.w >> 16u),
        (right.w << 16u) | 0x8000u,
        0u, 944u,
        k);
    return u32x4(st[0], st[1], st[2], st[3]);
}

__device__ __forceinline__ u32x4 make_adrs_m0(uint layer, ulong tree, uint adrs_type, uint keypair) {
    return u32x4(
        (layer << 24u) | uint(tree >> 40u),
        uint(tree >> 8u),
        (uint(tree & 0xFFul) << 24u) | (adrs_type << 16u) | (keypair >> 16u),
        (keypair & 0xFFFFu) << 16u
    );
}

/// Pass 1: 1D SoA coalesced WOTS+ chains (single or batched, 3-round uniform midstate + W[16..31] folding).
extern "C" __global__ void wots_chains_1d_soa(
    const SlhGpuParams* params_arr,
    const uint* k_table,
    u32x4* wots_ends
) {
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;

    uint active_layers = params_arr[0].active_layers;
    uint xmss_leaves = params_arr[0].xmss_leaves;
    uint batch_size = params_arr[0].batch_size;
    uint per_sig_leaves = active_layers * xmss_leaves;
    uint per_sig_threads = per_sig_leaves * 35u;
    uint total = per_sig_threads * batch_size;
    if (gid >= total) return;

    uint bi = gid / per_sig_threads;
    uint local_gid = gid - bi * per_sig_threads;
    const SlhGpuParams& p = params_arr[bi];

    uint chain = local_gid / per_sig_leaves;
    uint leaf_global = local_gid - chain * per_sig_leaves;
    uint layer = leaf_global / xmss_leaves;
    uint leaf = leaf_global - layer * xmss_leaves;
    ulong tree = p.layer_trees[layer];

    u32x4 sk = u32x4(p.sk_seed[0], p.sk_seed[1], p.sk_seed[2], p.sk_seed[3]);
    u32x4 m0_prf = make_adrs_m0(layer, tree, 5u, leaf);
    u32x4 val = sha256_f_reg(p, m0_prf, chain, 0u, sk, k_table);

    // Precompute per-invariants + Rounds 3, 4, and 87.5% of Round 5 ONCE outside the 15-step loop:
    uint w3_init = (leaf & 0xFFFFu) << 16u;
    uint w4_init = chain << 16u;
    uint w18_base = p.w2_hash[layer] + sigma0(w3_init);
    uint w19_const = w3_init + sigma0(w4_init) + p.c19_s1[layer];
    uint s1_w19 = sigma1(w19_const);

    uint f5 = p.hash_st3[layer][0], g5 = p.hash_st3[layer][1], h5 = p.hash_st3[layer][2], a5 = p.hash_st3[layer][3];
    uint b5 = p.hash_st3[layer][4], c5 = p.hash_st3[layer][5], d5 = p.hash_st3[layer][6], e5 = p.hash_st3[layer][7];
    RND(f5,g5,h5,a5,b5,c5,d5,e5, w3_init, k_table[3]);
    RND(e5,f5,g5,h5,a5,b5,c5,d5, w4_init, k_table[4]);
    uint r5_t1_base = c5 + (rotr32(h5, 6u) ^ rotr32(h5, 11u) ^ rotr32(h5, 25u)) + (((a5 ^ b5) & h5) ^ b5) + k_table[5];
    uint r5_s0_maj  = (rotr32(d5, 2u) ^ rotr32(d5, 13u) ^ rotr32(d5, 22u)) + ((d5 & e5) | (f5 & (d5 | e5)));

    for (uint step = 0u; step < 15u; step++) {
        val = sha256_f_hash_fast(
            p, layer, a5, b5, d5, e5, f5, g5, h5, r5_t1_base, r5_s0_maj,
            w4_init, w18_base, w19_const, s1_w19, step, val, k_table
        );
    }

    wots_ends[gid] = val;
}

/// Pass 2: 1D SoA coalesced T_35 compression (10 blocks, single or batched).
extern "C" __global__ void wots_tl_1d_soa(
    const SlhGpuParams* params_arr,
    const uint* k_table,
    const u32x4* wots_ends,
    u32x4* xmss_leaves_out
) {
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;

    uint active_layers = params_arr[0].active_layers;
    uint xmss_leaves = params_arr[0].xmss_leaves;
    uint batch_size = params_arr[0].batch_size;
    uint per_sig_leaves = active_layers * xmss_leaves;
    uint total = per_sig_leaves * batch_size;
    if (gid >= total) return;

    uint bi = gid / per_sig_leaves;
    uint local_gid = gid - bi * per_sig_leaves;
    const SlhGpuParams& p = params_arr[bi];

    uint layer = local_gid / xmss_leaves;
    uint leaf = local_gid - layer * xmss_leaves;
    ulong tree = p.layer_trees[layer];
    u32x4 m0 = make_adrs_m0(layer, tree, 1u, leaf);

    uint st[8] = {
        p.mid_abcd[0], p.mid_abcd[1], p.mid_abcd[2], p.mid_abcd[3],
        p.mid_efgh[0], p.mid_efgh[1], p.mid_efgh[2], p.mid_efgh[3]
    };

    uint ends_base = bi * (per_sig_leaves * 35u) + local_gid;
    u32x4 v0 = wots_ends[ends_base + 0u * per_sig_leaves];
    u32x4 v1 = wots_ends[ends_base + 1u * per_sig_leaves];
    u32x4 v2 = wots_ends[ends_base + 2u * per_sig_leaves];
    sha256_block_reg(st,
        m0.x, m0.y, m0.z, m0.w, 0u,
        (v0.x >> 16u), (v0.x << 16u) | (v0.y >> 16u), (v0.y << 16u) | (v0.z >> 16u),
        (v0.z << 16u) | (v0.w >> 16u), (v0.w << 16u) | (v1.x >> 16u),
        (v1.x << 16u) | (v1.y >> 16u), (v1.y << 16u) | (v1.z >> 16u),
        (v1.z << 16u) | (v1.w >> 16u), (v1.w << 16u) | (v2.x >> 16u),
        (v2.x << 16u) | (v2.y >> 16u), (v2.y << 16u) | (v2.z >> 16u),
        k_table);

    uint prev_z = v2.z;
    uint prev_w = v2.w;
    for (uint b = 0u; b < 8u; b++) {
        uint c0 = 3u + b * 4u;
        u32x4 a0 = wots_ends[ends_base + (c0 + 0u) * per_sig_leaves];
        u32x4 a1 = wots_ends[ends_base + (c0 + 1u) * per_sig_leaves];
        u32x4 a2 = wots_ends[ends_base + (c0 + 2u) * per_sig_leaves];
        u32x4 a3 = wots_ends[ends_base + (c0 + 3u) * per_sig_leaves];
        sha256_block_reg(st,
            (prev_z << 16u) | (prev_w >> 16u),
            (prev_w << 16u) | (a0.x >> 16u),
            (a0.x << 16u) | (a0.y >> 16u),
            (a0.y << 16u) | (a0.z >> 16u),
            (a0.z << 16u) | (a0.w >> 16u),
            (a0.w << 16u) | (a1.x >> 16u),
            (a1.x << 16u) | (a1.y >> 16u),
            (a1.y << 16u) | (a1.z >> 16u),
            (a1.z << 16u) | (a1.w >> 16u),
            (a1.w << 16u) | (a2.x >> 16u),
            (a2.x << 16u) | (a2.y >> 16u),
            (a2.y << 16u) | (a2.z >> 16u),
            (a2.z << 16u) | (a2.w >> 16u),
            (a2.w << 16u) | (a3.x >> 16u),
            (a3.x << 16u) | (a3.y >> 16u),
            (a3.y << 16u) | (a3.z >> 16u),
            k_table);
        prev_z = a3.z;
        prev_w = a3.w;
    }

    sha256_block_reg(st,
        (prev_z << 16u) | (prev_w >> 16u),
        (prev_w << 16u) | 0x8000u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 5168u,
        k_table);

    xmss_leaves_out[gid] = u32x4(st[0], st[1], st[2], st[3]);
}

/// Pass 3: In-encoder __shared__ XMSS Merkle reduction (1 TG per (batch_item, layer), 8 KB TG mem).
/// Outputs only `xmss_roots` and `xmss_auths` (~1.1 KB/sig) — eliminates all post-GPU CPU Merkle work!
extern "C" __global__ void xmss_merkle_tg(
    const SlhGpuParams* params_arr,
    const uint* k_table,
    const u32x4* xmss_leaves,
    u32x4* xmss_roots,
    u32x4* xmss_auths
) {
    uint tgid = blockIdx.x;
    uint tid = threadIdx.x;
    uint tg_size = blockDim.x;

    uint active_layers = params_arr[0].active_layers;
    uint xmss_leaves_n = params_arr[0].xmss_leaves;
    uint hp = params_arr[0].hp;
    uint bi = tgid / active_layers;
    uint layer = tgid - bi * active_layers;
    const SlhGpuParams& p = params_arr[bi];

    __shared__ u32x4 nodes[512];
    uint leaf_base = (bi * active_layers + layer) * xmss_leaves_n;
    for (uint i = tid; i < xmss_leaves_n; i += tg_size) {
        nodes[i] = xmss_leaves[leaf_base + i];
    }
    __syncthreads();

    u32x4 m0_tree = make_adrs_m0(layer, p.layer_trees[layer], 2u, 0u);
    uint target = p.layer_leaves[layer];
    uint auth_base = (bi * active_layers + layer) * hp;
    uint width = xmss_leaves_n;

    for (uint h = 1u; h <= hp; h++) {
        if (tid == 0u) {
            xmss_auths[auth_base + (h - 1u)] = nodes[target ^ 1u];
        }
        uint next_w = width >> 1u;
        u32x4 parent = u32x4(0u);
        if (tid < next_w) {
            parent = sha256_h_reg(p, m0_tree, h, tid, nodes[2u * tid], nodes[2u * tid + 1u], k_table);
        }
        __syncthreads();
        if (tid < next_w) {
            nodes[tid] = parent;
        }
        __syncthreads();
        width = next_w;
        target >>= 1u;
    }

    if (tid == 0u) {
        xmss_roots[bi * active_layers + layer] = nodes[0];
    }
}
