#include <metal_stdlib>
using namespace metal;

struct SlhGpuParams {
    uint mid_abcd[4];
    uint mid_efgh[4];
    uint sk_seed[4];
    uint xmss_leaves;     // 512 for 128s, 8 for 128f
    uint active_layers;   // 7 (or 6 cached) for 128s
    ulong layer_trees[24];
};

inline uint rotr32(uint x, uint n) {
    return rotate(x, 32u - n);
}

// Empirically fastest AGX (Apple M4 Max GPU) SHA-256 round (2.22 Ghash/s, maxTG=1024)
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
    (x0) += (rotr32((x1), 7u) ^ rotr32((x1), 18u) ^ ((x1) >> 3u)) \
          + (x9) \
          + (rotr32((x14), 17u) ^ rotr32((x14), 19u) ^ ((x14) >> 10u)) \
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

inline uint4 sha256_f_reg(
    constant SlhGpuParams& p,
    uint4 m0,
    uint chain,
    uint step,
    uint4 inp,
    constant uint* k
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

    return uint4(p.mid_abcd[0] + a, p.mid_abcd[1] + b, p.mid_abcd[2] + c, p.mid_abcd[3] + d);
}

inline void sha256_block_reg(
    thread uint st[8],
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    uint w8, uint w9, uint w10, uint w11,
    uint w12, uint w13, uint w14, uint w15,
    constant uint* k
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

inline uint4 make_adrs_m0(uint layer, ulong tree, uint adrs_type, uint keypair) {
    return uint4(
        (layer << 24u) | uint(tree >> 40u),
        uint(tree >> 8u),
        (uint(tree & 0xFFul) << 24u) | (adrs_type << 16u) | (keypair >> 16u),
        (keypair & 0xFFFFu) << 16u
    );
}

/// Pass 1: 1D SoA coalesced WOTS+ chains (2.22 Ghash/s, maxTG=1024).
kernel void wots_chains_1d_soa(
    constant SlhGpuParams& p [[buffer(0)]],
    constant uint* k_table [[buffer(1)]],
    device uint4* wots_ends [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total_leaves = p.active_layers * p.xmss_leaves;
    uint total = total_leaves * 35u;
    if (gid >= total) return;

    uint chain = gid / total_leaves;
    uint leaf_global = gid - chain * total_leaves;
    uint layer = leaf_global / p.xmss_leaves;
    uint leaf = leaf_global - layer * p.xmss_leaves;
    ulong tree = p.layer_trees[layer];

    uint4 sk = uint4(p.sk_seed[0], p.sk_seed[1], p.sk_seed[2], p.sk_seed[3]);
    uint4 m0 = make_adrs_m0(layer, tree, 5u, leaf);
    uint4 val = sha256_f_reg(p, m0, chain, 0u, sk, k_table);

    m0.z &= 0xFF00FFFFu;
    for (uint step = 0u; step < 15u; step++) {
        val = sha256_f_reg(p, m0, chain, step, val, k_table);
    }

    wots_ends[gid] = val;
}

/// Pass 2: 1D SoA coalesced T_35 compression (10 blocks, zero dynamic arrays).
kernel void wots_tl_1d_soa(
    constant SlhGpuParams& p [[buffer(0)]],
    constant uint* k_table [[buffer(1)]],
    device const uint4* wots_ends [[buffer(2)]],
    device uint4* xmss_leaves [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total_leaves = p.active_layers * p.xmss_leaves;
    if (gid >= total_leaves) return;

    uint layer = gid / p.xmss_leaves;
    uint leaf = gid - layer * p.xmss_leaves;
    ulong tree = p.layer_trees[layer];
    uint4 m0 = make_adrs_m0(layer, tree, 1u, leaf);

    uint st[8] = {
        p.mid_abcd[0], p.mid_abcd[1], p.mid_abcd[2], p.mid_abcd[3],
        p.mid_efgh[0], p.mid_efgh[1], p.mid_efgh[2], p.mid_efgh[3]
    };

    uint4 v0 = wots_ends[0u * total_leaves + gid];
    uint4 v1 = wots_ends[1u * total_leaves + gid];
    uint4 v2 = wots_ends[2u * total_leaves + gid];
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
        uint4 a0 = wots_ends[(c0 + 0u) * total_leaves + gid];
        uint4 a1 = wots_ends[(c0 + 1u) * total_leaves + gid];
        uint4 a2 = wots_ends[(c0 + 2u) * total_leaves + gid];
        uint4 a3 = wots_ends[(c0 + 3u) * total_leaves + gid];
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

    xmss_leaves[gid] = uint4(st[0], st[1], st[2], st[3]);
}
