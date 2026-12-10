#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Dense Staged Metal GPU Batch Verification Shaders (FIPS 205)
// Supports SLH-DSA-SHA2-128{s,f} and SLH-DSA-SHAKE-128{s,f} for distinct keys,
// distinct messages, and distinct signatures in ONE compute command encoder!
//
// Pipeline per chunk of B valid-length signatures:
//   Pass 1: verify_*_fors_paths [B * K]     -> fors_roots[B * K]
//   Pass 2: verify_*_fors_tk    [B]         -> wots_lens[B * 35] (layer 0)
//   For layer j = 0..D:
//     Pass 2j+3: verify_*_wots_ends [B * 35] -> wots_ends[B * 35]
//     Pass 2j+4: verify_*_t35_auth  [B]      -> next wots_lens or verdicts[B]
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
};

// Public-only per-signature metadata (zero secret material!)
struct VerifySha2Meta {
    uint mid_abcd[4];       // PK.seed SHA-256 midstate
    uint mid_efgh[4];
    uint pk_root[4];        // Expected PK.root (4 BE u32)
    ulong idx_tree;
    uint idx_leaf;
    uint _pad;
    uint fors_indices[36];
    ulong layer_trees[24];
    uint layer_leaves[24];
};

struct VerifyShakeMeta {
    ulong pk_seed[2];       // LE u64 lanes of PK.seed
    ulong pk_root[2];       // Expected PK.root (LE u64)
    ulong idx_tree;
    uint idx_leaf;
    uint _pad;
    uint fors_indices[36];
    ulong layer_trees[24];
    uint layer_leaves[24];
};

// --- Shared helpers ---

inline uint rotr32(uint x, uint n) { return rotate(x, 32u - n); }
inline uint sigma0(uint x) { return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u); }
inline uint sigma1(uint x) { return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u); }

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

inline ulong rol64(ulong x, uint n) { return (x << n) | (x >> (64u - n)); }

inline uint4 make_adrs_m0(uint layer, ulong tree, uint adrs_type, uint keypair) {
    uint w0 = (layer << 24u) | uint(tree >> 40u);
    uint w1 = uint(tree >> 8u);
    uint w2 = (uint(tree & 0xFFul) << 24u) | (adrs_type << 16u) | (keypair >> 16u);
    uint w3 = (keypair & 0xFFFFu) << 16u;
    return uint4(w0, w1, w2, w3);
}

// Compute 35 WOTS+ lengths from 4 BE u32 words (SHA2 Node) directly into `out[0..35]`.
inline void wots_lengths_from_u32x4(uint4 msg, device uchar* out) {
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

// Compute 35 WOTS+ lengths from 2 LE u64 lanes (SHAKE Node) directly into `out[0..35]`.
inline void wots_lengths_from_u64x2(ulong2 msg, device uchar* out) {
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

inline void v_sha256_block(
    thread uint st[8],
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    uint w8, uint w9, uint w10, uint w11,
    uint w12, uint w13, uint w14, uint w15,
    constant uint* k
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

inline uint4 v_sha256_f(
    device const VerifySha2Meta& m,
    uint4 m0, uint word6, uint word7, uint4 inp,
    constant uint* k
) {
    uint w0 = m0.x, w1 = m0.y, w2 = m0.z, w3 = m0.w | (word6 >> 16u);
    uint w4 = (word6 << 16u) | (word7 >> 16u);
    uint w5 = (word7 << 16u) | (inp.x >> 16u);
    uint w6 = (inp.x << 16u) | (inp.y >> 16u);
    uint w7 = (inp.y << 16u) | (inp.z >> 16u);
    uint w8 = (inp.z << 16u) | (inp.w >> 16u);
    uint w9 = (inp.w << 16u) | 0x8000u;
    uint w10 = 0u, w11 = 0u, w12 = 0u, w13 = 0u, w14 = 0u, w15 = 816u;
    uint a = m.mid_abcd[0], b = m.mid_abcd[1], c = m.mid_abcd[2], d = m.mid_abcd[3];
    uint e = m.mid_efgh[0], f = m.mid_efgh[1], g = m.mid_efgh[2], h = m.mid_efgh[3];
    RND(a,b,c,d,e,f,g,h, w0, k[0]);  RND(h,a,b,c,d,e,f,g, w1, k[1]);
    RND(g,h,a,b,c,d,e,f, w2, k[2]);  RND(f,g,h,a,b,c,d,e, w3, k[3]);
    RND(e,f,g,h,a,b,c,d, w4, k[4]);  RND(d,e,f,g,h,a,b,c, w5, k[5]);
    RND(c,d,e,f,g,h,a,b, w6, k[6]);  RND(b,c,d,e,f,g,h,a, w7, k[7]);
    RND(a,b,c,d,e,f,g,h, w8, k[8]);  RND(h,a,b,c,d,e,f,g, w9, k[9]);
    RND_Z(g,h,a,b,c,d,e,f, k[10]);   RND_Z(f,g,h,a,b,c,d,e, k[11]);
    RND_Z(e,f,g,h,a,b,c,d, k[12]);   RND_Z(d,e,f,g,h,a,b,c, k[13]);
    RND_Z(c,d,e,f,g,h,a,b, k[14]);   RND(b,c,d,e,f,g,h,a, 816u, k[15]);
    BLOCK16(16); BLOCK16(32); BLOCK16(48);
    return uint4(m.mid_abcd[0] + a, m.mid_abcd[1] + b, m.mid_abcd[2] + c, m.mid_abcd[3] + d);
}

inline uint4 v_sha256_h(
    device const VerifySha2Meta& m,
    uint4 m0, uint height, uint tree_idx, uint4 left, uint4 right,
    constant uint* k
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
    return uint4(m.mid_abcd[0] + a, m.mid_abcd[1] + b, m.mid_abcd[2] + c, m.mid_abcd[3] + d);
}

// Stream `T_l(PK.seed, ADRS, nodes[0..count])` in 64-byte blocks with zero stack byte buffer!
inline uint4 v_sha256_tl(
    device const VerifySha2Meta& m,
    uint4 m0,
    device const uint4* nodes,
    uint count,
    constant uint* k
) {
    uint st[8] = {
        m.mid_abcd[0], m.mid_abcd[1], m.mid_abcd[2], m.mid_abcd[3],
        m.mid_efgh[0], m.mid_efgh[1], m.mid_efgh[2], m.mid_efgh[3]
    };
    uint w[16];
    w[0] = m0.x; w[1] = m0.y; w[2] = m0.z; w[3] = m0.w; w[4] = 0u;
    uint carry = 0u;
    uint wi = 5u;

    for (uint i = 0u; i < count; i++) {
        uint4 n = nodes[i];
        uint vals[4] = {
            carry | (n.x >> 16u),
            (n.x << 16u) | (n.y >> 16u),
            (n.y << 16u) | (n.z >> 16u),
            (n.z << 16u) | (n.w >> 16u)
        };
        carry = n.w << 16u;
        for (uint j = 0u; j < 4u; j++) {
            w[wi++] = vals[j];
            if (wi == 16u) {
                v_sha256_block(st, w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],
                               w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15], k);
                wi = 0u;
            }
        }
    }
    uint total_bits = (64u + 22u + count * 16u) * 8u;
    w[wi++] = carry | 0x8000u;
    if (wi > 14u) {
        while (wi < 16u) w[wi++] = 0u;
        v_sha256_block(st, w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],
                       w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15], k);
        wi = 0u;
    }
    while (wi < 14u) w[wi++] = 0u;
    w[14] = 0u;
    w[15] = total_bits;
    v_sha256_block(st, w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],
                   w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15], k);
    return uint4(st[0], st[1], st[2], st[3]);
}

/// SHA2 Verify Pass 1: B * K independent FORS leaf + auth-path walks.
kernel void verify_sha2_fors_paths(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint* k_table [[buffer(1)]],
    device const VerifySha2Meta* metas [[buffer(2)]],
    device const uint4* sig_nodes [[buffer(3)]],
    device uint4* fors_roots [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = d.batch_size * d.k_trees;
    if (gid >= total) return;
    uint item = gid / d.k_trees;
    uint t = gid - item * d.k_trees;

    device const VerifySha2Meta& m = metas[item];
    uint4 m0 = make_adrs_m0(0u, m.idx_tree, 3u, m.idx_leaf); // ADRS_FORS_TREE = 3
    uint stride = 1u + d.a_height;
    uint base = item * d.sig_nodes + t * stride;

    uint tree_idx = (t << d.a_height) + m.fors_indices[t];
    uint4 node = v_sha256_f(m, m0, 0u, tree_idx, sig_nodes[base], k_table);
    for (uint h = 1u; h <= d.a_height; h++) {
        uint4 auth = sig_nodes[base + h];
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        uint4 left = is_right ? auth : node;
        uint4 right = is_right ? node : auth;
        node = v_sha256_h(m, m0, h, tree_idx, left, right, k_table);
    }
    fors_roots[gid] = node;
}

/// SHA2 Verify Pass 2: B threads compute pk_fors = T_K(fors_roots) -> layer-0 WOTS lengths.
kernel void verify_sha2_fors_tk(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint* k_table [[buffer(1)]],
    device const VerifySha2Meta* metas [[buffer(2)]],
    device const uint4* fors_roots [[buffer(3)]],
    device uchar* wots_lens [[buffer(4)]],
    uint item [[thread_position_in_grid]]
) {
    if (item >= d.batch_size) return;
    device const VerifySha2Meta& m = metas[item];
    uint4 m0 = make_adrs_m0(0u, m.idx_tree, 4u, m.idx_leaf); // ADRS_FORS_ROOTS = 4
    uint4 pk_fors = v_sha256_tl(m, m0, fors_roots + item * d.k_trees, d.k_trees, k_table);
    wots_lengths_from_u32x4(pk_fors, wots_lens + item * 35u);
}

/// SHA2 Verify Layer Pass A: B * 35 threads finish WOTS+ chains for layer `d.layer`.
kernel void verify_sha2_wots_ends(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint* k_table [[buffer(1)]],
    device const VerifySha2Meta* metas [[buffer(2)]],
    device const uint4* sig_nodes [[buffer(3)]],
    device const uchar* wots_lens [[buffer(4)]],
    device uint4* wots_ends [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = d.batch_size * 35u;
    if (gid >= total) return;
    uint item = gid / 35u;
    uint chain = gid - item * 35u;

    device const VerifySha2Meta& m = metas[item];
    uint j = d.layer;
    uint layer_off = d.fors_nodes + j * (35u + d.hp);
    uint4 val = sig_nodes[item * d.sig_nodes + layer_off + chain];
    uint start = uint(wots_lens[gid]);
    if (start < 15u) {
        uint4 m0 = make_adrs_m0(j, m.layer_trees[j], 0u, m.layer_leaves[j]); // ADRS_WOTS_HASH = 0
        for (uint step = start; step < 15u; step++) {
            val = v_sha256_f(m, m0, chain, step, val, k_table);
        }
    }
    wots_ends[gid] = val;
}

/// SHA2 Verify Layer Pass B: B threads compute T_35 + HP XMSS auth path -> next lengths or verdict.
kernel void verify_sha2_t35_auth(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint* k_table [[buffer(1)]],
    device const VerifySha2Meta* metas [[buffer(2)]],
    device const uint4* sig_nodes [[buffer(3)]],
    device const uint4* wots_ends [[buffer(4)]],
    device uchar* wots_lens [[buffer(5)]],
    device uchar* verdicts [[buffer(6)]],
    uint item [[thread_position_in_grid]]
) {
    if (item >= d.batch_size) return;
    device const VerifySha2Meta& m = metas[item];
    uint j = d.layer;
    ulong tree = m.layer_trees[j];
    uint leaf = m.layer_leaves[j];

    uint4 m0_pk = make_adrs_m0(j, tree, 1u, leaf); // ADRS_WOTS_PK = 1
    uint4 node = v_sha256_tl(m, m0_pk, wots_ends + item * 35u, 35u, k_table);

    uint4 m0_tree = make_adrs_m0(j, tree, 2u, 0u); // ADRS_TREE = 2
    uint auth_base = item * d.sig_nodes + d.fors_nodes + j * (35u + d.hp) + 35u;
    uint tree_idx = leaf;
    for (uint h = 1u; h <= d.hp; h++) {
        uint4 auth = sig_nodes[auth_base + (h - 1u)];
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        uint4 left = is_right ? auth : node;
        uint4 right = is_right ? node : auth;
        node = v_sha256_h(m, m0_tree, h, tree_idx, left, right, k_table);
    }

    if (j + 1u < d.d_layers) {
        wots_lengths_from_u32x4(node, wots_lens + item * 35u);
    } else {
        bool ok = (node.x == m.pk_root[0]) && (node.y == m.pk_root[1])
               && (node.z == m.pk_root[2]) && (node.w == m.pk_root[3]);
        verdicts[item] = ok ? uchar(1) : uchar(0);
    }
}

// ============================================================================
// PART B: SLH-DSA-SHAKE-128{s,f} GPU VERIFY KERNELS (Bit-interleaved 32-bit F!)
// ============================================================================

inline ulong make_adrs2(uint adrs_type, uint keypair) {
    return (ulong(adrs_type) << 24) | (ulong(bswap32(keypair)) << 32);
}

inline ulong make_adrs3(uint word6, uint word7) {
    return ulong(bswap32(word6)) | (ulong(bswap32(word7)) << 32);
}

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

inline void v_shake_f_bi(
    uint2 pk0, uint2 pk1,
    uint2 ad0, uint2 ad1, uint2 ad2, uint2 ad3,
    uint2 in0, uint2 in1,
    constant uint2* rc_bi,
    thread uint2& out0,
    thread uint2& out1
) {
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

    uint2 a0  = pk0 ^ d0;
    uint2 a1  = ROL_BI_EVEN(in0 ^ d1, 22u);
    uint2 a2  = ROL_BI_ODD(d2, 21u);
    uint2 a3  = ROL_BI_ODD(d3, 10u);
    uint2 a4  = ROL_BI_EVEN(d4, 7u);
    uint2 a5  = ROL_BI_EVEN(ad1 ^ d3, 14u);
    uint2 a6  = ROL_BI_EVEN(d4, 10u);
    uint2 a7  = ROL_BI_ODD(d0, 1u);
    uint2 a8  = ROL_BI_ODD((uint2(0u, 0x80000000u) ^ d1), 22u);
    uint2 a9  = ROL_BI_ODD(d2, 30u);
    uint2 a10 = ROL_BI_1(pk1 ^ d1);
    uint2 a11 = ROL_BI_EVEN(in1 ^ d2, 3u);
    uint2 a12 = ROL_BI_ODD(d3, 12u);
    uint2 a13 = ROL_BI_EVEN(d4, 4u);
    uint2 a14 = ROL_BI_EVEN(d0, 9u);
    uint2 a15 = ROL_BI_ODD(ad2 ^ d4, 13u);
    uint2 a16 = ROL_BI_EVEN(ad3 ^ d0, 18u);
    uint2 a17 = ROL_BI_EVEN(d1, 5u);
    uint2 a18 = ROL_BI_ODD(d2, 7u);
    uint2 a19 = ROL_BI_EVEN(d3, 28u);
    uint2 a20 = ROL_BI_EVEN(ad0 ^ d2, 31u);
    uint2 a21 = ROL_BI_ODD((uint2(0x7u, 0x3u) ^ d3), 27u);
    uint2 a22 = ROL_BI_ODD(d4, 19u);
    uint2 a23 = ROL_BI_ODD(d0, 20u);
    uint2 a24 = ROL_BI_EVEN(d1, 1u);

    BI_CHI_ROW(a0, a1, a2, a3, a4);
    BI_CHI_ROW(a5, a6, a7, a8, a9);
    BI_CHI_ROW(a10, a11, a12, a13, a14);
    BI_CHI_ROW(a15, a16, a17, a18, a19);
    BI_CHI_ROW(a20, a21, a22, a23, a24);
    a0 ^= rc_bi[0];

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

inline void v_keccak_f1600_bi(thread uint2* st, constant uint2* rc_bi) {
    uint2 a0  = st[0],  a1  = st[1],  a2  = st[2],  a3  = st[3],  a4  = st[4];
    uint2 a5  = st[5],  a6  = st[6],  a7  = st[7],  a8  = st[8],  a9  = st[9];
    uint2 a10 = st[10], a11 = st[11], a12 = st[12], a13 = st[13], a14 = st[14];
    uint2 a15 = st[15], a16 = st[16], a17 = st[17], a18 = st[18], a19 = st[19];
    uint2 a20 = st[20], a21 = st[21], a22 = st[22], a23 = st[23], a24 = st[24];

    for (uint r = 0u; r < 24u; r++) {
        uint2 c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
        uint2 c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
        uint2 c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
        uint2 c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
        uint2 c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

        uint2 d0 = c4 ^ ROL_BI_1(c1);
        uint2 d1 = c0 ^ ROL_BI_1(c2);
        uint2 d2 = c1 ^ ROL_BI_1(c3);
        uint2 d3 = c2 ^ ROL_BI_1(c4);
        uint2 d4 = c3 ^ ROL_BI_1(c0);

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

    st[0]  = a0;  st[1]  = a1;  st[2]  = a2;  st[3]  = a3;  st[4]  = a4;
    st[5]  = a5;  st[6]  = a6;  st[7]  = a7;  st[8]  = a8;  st[9]  = a9;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

inline void v_shake_h_bi(
    uint2 pk0, uint2 pk1,
    uint2 ad0, uint2 ad1, uint2 ad2, uint2 ad3,
    uint2 l0, uint2 l1, uint2 r0, uint2 r1,
    constant uint2* rc_bi,
    thread uint2& out0,
    thread uint2& out1
) {
    uint2 st[25];
    st[0] = pk0; st[1] = pk1;
    st[2] = ad0; st[3] = ad1; st[4] = ad2; st[5] = ad3;
    st[6] = l0;  st[7] = l1;  st[8] = r0;  st[9] = r1;
    st[10] = uint2(0x7u, 0x3u);
    for (uint i = 11u; i < 25u; i++) st[i] = uint2(0u, 0u);
    st[16] = uint2(0u, 0x80000000u);
    v_keccak_f1600_bi(st, rc_bi);
    out0 = st[0];
    out1 = st[1];
}

inline ulong2 v_shake_tl_bi(
    device const VerifyShakeMeta& m,
    ulong ad0, ulong ad1, ulong ad2,
    device const ulong2* nodes,
    uint count,
    constant uint2* rc_bi
) {
    uint2 st[25];
    for (uint i = 0u; i < 25u; i++) st[i] = uint2(0u, 0u);
    st[0] = to_bi(m.pk_seed[0]);
    st[1] = to_bi(m.pk_seed[1]);
    st[2] = to_bi(ad0);
    st[3] = to_bi(ad1);
    st[4] = to_bi(ad2);
    st[5] = uint2(0u, 0u);
    uint pos = 6u;
    for (uint i = 0u; i < count; i++) {
        ulong2 nd = nodes[i];
        st[pos++] ^= to_bi(nd.x);
        if (pos == 17u) { v_keccak_f1600_bi(st, rc_bi); pos = 0u; }
        st[pos++] ^= to_bi(nd.y);
        if (pos == 17u) { v_keccak_f1600_bi(st, rc_bi); pos = 0u; }
    }
    // Note: for T_14 (count=14), total lanes = 6 + 28 = 34 = 2 * 17, so pos == 0 here!
    // XORing 0x1F at st[0] and 0x80<<56 at st[16] produces the exact 3rd padding-only block!
    st[pos] ^= uint2(0x7u, 0x3u);
    st[16]  ^= uint2(0u, 0x80000000u);
    v_keccak_f1600_bi(st, rc_bi);
    return ulong2(from_bi(st[0]), from_bi(st[1]));
}

/// SHAKE Verify Pass 1: B * K independent FORS leaf + auth-path walks (bit-interleaved 32-bit!).
kernel void verify_shake_fors_paths(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint2* rc_bi [[buffer(1)]],
    device const VerifyShakeMeta* metas [[buffer(2)]],
    device const ulong2* sig_nodes [[buffer(3)]],
    device ulong2* fors_roots [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = d.batch_size * d.k_trees;
    if (gid >= total) return;
    uint item = gid / d.k_trees;
    uint t = gid - item * d.k_trees;

    device const VerifyShakeMeta& m = metas[item];
    uint2 pk0 = to_bi(m.pk_seed[0]);
    uint2 pk1 = to_bi(m.pk_seed[1]);
    uint2 ad0 = uint2(0u, 0u); // layer = 0
    uint2 ad1 = to_bi(bswap64(m.idx_tree));
    uint2 ad2 = to_bi(make_adrs2(3u, m.idx_leaf)); // ADRS_FORS_TREE = 3

    uint stride = 1u + d.a_height;
    uint base = item * d.sig_nodes + t * stride;
    uint tree_idx = (t << d.a_height) + m.fors_indices[t];

    ulong2 sk_nd = sig_nodes[base];
    uint2 v0, v1;
    v_shake_f_bi(pk0, pk1, ad0, ad1, ad2, to_bi(make_adrs3(0u, tree_idx)),
                 to_bi(sk_nd.x), to_bi(sk_nd.y), rc_bi, v0, v1);

    for (uint h = 1u; h <= d.a_height; h++) {
        ulong2 auth = sig_nodes[base + h];
        uint2 a0 = to_bi(auth.x), a1 = to_bi(auth.y);
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        uint2 l0 = is_right ? a0 : v0;
        uint2 l1 = is_right ? a1 : v1;
        uint2 r0 = is_right ? v0 : a0;
        uint2 r1 = is_right ? v1 : a1;
        v_shake_h_bi(pk0, pk1, ad0, ad1, ad2, to_bi(make_adrs3(h, tree_idx)),
                     l0, l1, r0, r1, rc_bi, v0, v1);
    }
    fors_roots[gid] = ulong2(from_bi(v0), from_bi(v1));
}

/// SHAKE Verify Pass 2: B threads compute pk_fors = T_K(fors_roots) -> layer-0 WOTS lengths.
kernel void verify_shake_fors_tk(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint2* rc_bi [[buffer(1)]],
    device const VerifyShakeMeta* metas [[buffer(2)]],
    device const ulong2* fors_roots [[buffer(3)]],
    device uchar* wots_lens [[buffer(4)]],
    uint item [[thread_position_in_grid]]
) {
    if (item >= d.batch_size) return;
    device const VerifyShakeMeta& m = metas[item];
    ulong2 pk_fors = v_shake_tl_bi(
        m, 0UL, bswap64(m.idx_tree), make_adrs2(4u, m.idx_leaf),
        fors_roots + item * d.k_trees, d.k_trees, rc_bi
    );
    wots_lengths_from_u64x2(pk_fors, wots_lens + item * 35u);
}

/// SHAKE Verify Layer Pass A: B * 35 threads finish WOTS+ chains (bit-interleaved 32-bit!).
kernel void verify_shake_wots_ends(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint2* rc_bi [[buffer(1)]],
    device const VerifyShakeMeta* metas [[buffer(2)]],
    device const ulong2* sig_nodes [[buffer(3)]],
    device const uchar* wots_lens [[buffer(4)]],
    device ulong2* wots_ends [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = d.batch_size * 35u;
    if (gid >= total) return;
    uint item = gid / 35u;
    uint chain = gid - item * 35u;

    device const VerifyShakeMeta& m = metas[item];
    uint j = d.layer;
    uint layer_off = d.fors_nodes + j * (35u + d.hp);
    ulong2 nd = sig_nodes[item * d.sig_nodes + layer_off + chain];
    uint start = uint(wots_lens[gid]);
    if (start < 15u) {
        uint2 pk0 = to_bi(m.pk_seed[0]);
        uint2 pk1 = to_bi(m.pk_seed[1]);
        uint2 ad0 = to_bi(ulong(j) << 24);
        uint2 ad1 = to_bi(bswap64(m.layer_trees[j]));
        uint2 ad2 = to_bi(make_adrs2(0u, m.layer_leaves[j]));
        uint2 ad3_base = to_bi(make_adrs3(chain, 0u));
        uint2 v0 = to_bi(nd.x);
        uint2 v1 = to_bi(nd.y);
        for (uint step = start; step < 15u; step++) {
            uint step_even = ((step & 1u) << 28) | (((step >> 2) & 1u) << 29);
            uint step_odd  = (((step >> 1) & 1u) << 28) | (((step >> 3) & 1u) << 29);
            uint2 ad3 = uint2(ad3_base.x | step_even, ad3_base.y | step_odd);
            v_shake_f_bi(pk0, pk1, ad0, ad1, ad2, ad3, v0, v1, rc_bi, v0, v1);
        }
        nd = ulong2(from_bi(v0), from_bi(v1));
    }
    wots_ends[gid] = nd;
}

/// SHAKE Verify Layer Pass B: B threads compute T_35 + HP XMSS auth path -> next lengths or verdict.
kernel void verify_shake_t35_auth(
    constant VerifyDispatch& d [[buffer(0)]],
    constant uint2* rc_bi [[buffer(1)]],
    device const VerifyShakeMeta* metas [[buffer(2)]],
    device const ulong2* sig_nodes [[buffer(3)]],
    device const ulong2* wots_ends [[buffer(4)]],
    device uchar* wots_lens [[buffer(5)]],
    device uchar* verdicts [[buffer(6)]],
    uint item [[thread_position_in_grid]]
) {
    if (item >= d.batch_size) return;
    device const VerifyShakeMeta& m = metas[item];
    uint j = d.layer;
    ulong ad0_u = ulong(j) << 24;
    ulong ad1_u = bswap64(m.layer_trees[j]);
    uint leaf = m.layer_leaves[j];

    ulong2 pk_wots = v_shake_tl_bi(
        m, ad0_u, ad1_u, make_adrs2(1u, leaf),
        wots_ends + item * 35u, 35u, rc_bi
    );

    uint2 pk0 = to_bi(m.pk_seed[0]);
    uint2 pk1 = to_bi(m.pk_seed[1]);
    uint2 ad0 = to_bi(ad0_u);
    uint2 ad1 = to_bi(ad1_u);
    uint2 ad2 = to_bi(make_adrs2(2u, 0u)); // ADRS_TREE = 2
    uint2 v0 = to_bi(pk_wots.x);
    uint2 v1 = to_bi(pk_wots.y);

    uint auth_base = item * d.sig_nodes + d.fors_nodes + j * (35u + d.hp) + 35u;
    uint tree_idx = leaf;
    for (uint h = 1u; h <= d.hp; h++) {
        ulong2 auth = sig_nodes[auth_base + (h - 1u)];
        uint2 a0 = to_bi(auth.x), a1 = to_bi(auth.y);
        uint is_right = tree_idx & 1u;
        tree_idx >>= 1u;
        uint2 l0 = is_right ? a0 : v0;
        uint2 l1 = is_right ? a1 : v1;
        uint2 r0 = is_right ? v0 : a0;
        uint2 r1 = is_right ? v1 : a1;
        v_shake_h_bi(pk0, pk1, ad0, ad1, ad2, to_bi(make_adrs3(h, tree_idx)),
                     l0, l1, r0, r1, rc_bi, v0, v1);
    }

    ulong2 root = ulong2(from_bi(v0), from_bi(v1));
    if (j + 1u < d.d_layers) {
        wots_lengths_from_u64x2(root, wots_lens + item * 35u);
    } else {
        bool ok = (root.x == m.pk_root[0]) && (root.y == m.pk_root[1]);
        verdicts[item] = ok ? uchar(1) : uchar(0);
    }
}
