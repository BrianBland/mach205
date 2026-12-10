#include <metal_stdlib>
using namespace metal;

struct ShakeGpuParams {
    ulong pk_seed[2];
    ulong sk_seed[2];
    uint xmss_leaves;     // 512 for 128s, 8 for 128f
    uint active_layers;   // 7 (or 6 / 5 cached) for 128s
    uint hp;              // 9 for 128s, 3 for 128f
    uint batch_size;      // 1 for single-sig, <=16 for sign_batch
    ulong layer_trees[24];
    uint layer_leaves[24];
};

inline ulong rol64(ulong x, uint n) {
    return rotate(x, ulong(n));
}

inline uint bswap32(uint x) {
    return ((x & 0x000000FFu) << 24u)
         | ((x & 0x0000FF00u) << 8u)
         | ((x & 0x00FF0000u) >> 8u)
         | ((x & 0xFF000000u) >> 24u);
}

inline ulong bswap64(ulong x) {
    uint lo = uint(x);
    uint hi = uint(x >> 32u);
    return (ulong(bswap32(lo)) << 32u) | ulong(bswap32(hi));
}

inline ulong make_adrs2(uint adrs_type, uint keypair) {
    return (ulong(adrs_type) << 24u) | (ulong(bswap32(keypair)) << 32u);
}

inline ulong make_adrs3(uint word6, uint word7) {
    return ulong(bswap32(word6)) | (ulong(bswap32(word7)) << 32u);
}

/// Zero-spill in-place 31-register Keccak-f[1600] on Apple AGX GPU.
/// Uses 24-cycle in-place Pi + row-by-row Chi so state stays in registers with zero spills.
inline void keccak_f1600_reg(thread ulong st[25], constant ulong* rc) {
    ulong a0 = st[0],  a1 = st[1],  a2 = st[2],  a3 = st[3],  a4 = st[4];
    ulong a5 = st[5],  a6 = st[6],  a7 = st[7],  a8 = st[8],  a9 = st[9];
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
        t0 = a0 ^ ((~a1) & a2);  t1 = a1 ^ ((~a2) & a3);
        a2 ^= (~a3) & a4;        a3 ^= (~a4) & a0;        a4 ^= (~a0) & a1;
        a0 = t0 ^ rc[r];         a1 = t1;

        t0 = a5 ^ ((~a6) & a7);  t1 = a6 ^ ((~a7) & a8);
        a7 ^= (~a8) & a9;        a8 ^= (~a9) & a5;        a9 ^= (~a5) & a6;
        a5 = t0;                 a6 = t1;

        t0 = a10 ^ ((~a11) & a12); t1 = a11 ^ ((~a12) & a13);
        a12 ^= (~a13) & a14;       a13 ^= (~a14) & a10;   a14 ^= (~a10) & a11;
        a10 = t0;                  a11 = t1;

        t0 = a15 ^ ((~a16) & a17); t1 = a16 ^ ((~a17) & a18);
        a17 ^= (~a18) & a19;       a18 ^= (~a19) & a15;   a19 ^= (~a15) & a16;
        a15 = t0;                  a16 = t1;

        t0 = a20 ^ ((~a21) & a22); t1 = a21 ^ ((~a22) & a23);
        a22 ^= (~a23) & a24;       a23 ^= (~a24) & a20;   a24 ^= (~a20) & a21;
        a20 = t0;                  a21 = t1;
    }

    st[0] = a0;  st[1] = a1;  st[2] = a2;  st[3] = a3;  st[4] = a4;
    st[5] = a5;  st[6] = a6;  st[7] = a7;  st[8] = a8;  st[9] = a9;
    st[10] = a10; st[11] = a11; st[12] = a12; st[13] = a13; st[14] = a14;
    st[15] = a15; st[16] = a16; st[17] = a17; st[18] = a18; st[19] = a19;
    st[20] = a20; st[21] = a21; st[22] = a22; st[23] = a23; st[24] = a24;
}

inline ulong2 shake_f_reg(
    ulong pk0, ulong pk1,
    ulong a0, ulong a1, ulong a2, ulong a3,
    ulong2 inp,
    constant ulong* rc
) {
    ulong st[25];
    st[0] = pk0;  st[1] = pk1;
    st[2] = a0;   st[3] = a1;   st[4] = a2;   st[5] = a3;
    st[6] = inp.x; st[7] = inp.y;
    st[8] = 0x1Ful;
    for (uint i = 9u; i < 16u; i++) st[i] = 0ul;
    st[16] = 0x8000000000000000ul;
    for (uint i = 17u; i < 25u; i++) st[i] = 0ul;
    keccak_f1600_reg(st, rc);
    return ulong2(st[0], st[1]);
}

inline ulong2 shake_h_reg(
    ulong pk0, ulong pk1,
    ulong a0, ulong a1, ulong a2, ulong a3,
    ulong2 left, ulong2 right,
    constant ulong* rc
) {
    ulong st[25];
    st[0] = pk0;    st[1] = pk1;
    st[2] = a0;     st[3] = a1;     st[4] = a2;     st[5] = a3;
    st[6] = left.x; st[7] = left.y; st[8] = right.x; st[9] = right.y;
    st[10] = 0x1Ful;
    for (uint i = 11u; i < 16u; i++) st[i] = 0ul;
    st[16] = 0x8000000000000000ul;
    for (uint i = 17u; i < 25u; i++) st[i] = 0ul;
    keccak_f1600_reg(st, rc);
    return ulong2(st[0], st[1]);
}

/// Pass 1: 1D SoA coalesced SHAKE WOTS+ chains (single or batched).
kernel void shake_wots_chains_1d_soa(
    constant ShakeGpuParams* params_arr [[buffer(0)]],
    constant ulong* rc_table [[buffer(1)]],
    device ulong2* wots_ends [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint active_layers = params_arr[0].active_layers;
    uint xmss_leaves = params_arr[0].xmss_leaves;
    uint batch_size = params_arr[0].batch_size;
    uint per_sig_leaves = active_layers * xmss_leaves;
    uint per_sig_threads = per_sig_leaves * 35u;
    uint total = per_sig_threads * batch_size;
    if (gid >= total) return;

    uint bi = gid / per_sig_threads;
    uint local_gid = gid - bi * per_sig_threads;
    constant ShakeGpuParams& p = params_arr[bi];

    uint chain = local_gid / per_sig_leaves;
    uint leaf_global = local_gid - chain * per_sig_leaves;
    uint layer = leaf_global / xmss_leaves;
    uint leaf = leaf_global - layer * xmss_leaves;

    ulong pk0 = p.pk_seed[0], pk1 = p.pk_seed[1];
    ulong a0 = ulong(layer) << 24u;
    ulong a1 = bswap64(p.layer_trees[layer]);
    ulong a2_prf = make_adrs2(5u, leaf);
    ulong a2_hash = make_adrs2(0u, leaf);
    ulong c_lo = ulong(bswap32(chain));

    ulong2 val = shake_f_reg(pk0, pk1, a0, a1, a2_prf, c_lo, ulong2(p.sk_seed[0], p.sk_seed[1]), rc_table);

    for (uint step = 0u; step < 15u; step++) {
        ulong a3 = c_lo | (ulong(bswap32(step)) << 32u);
        val = shake_f_reg(pk0, pk1, a0, a1, a2_hash, a3, val, rc_table);
    }

    wots_ends[gid] = val;
}

/// Pass 2: 1D SoA coalesced SHAKE T_35 compression (only 5 Keccak-f[1600] blocks per leaf!).
kernel void shake_wots_tl_1d_soa(
    constant ShakeGpuParams* params_arr [[buffer(0)]],
    constant ulong* rc_table [[buffer(1)]],
    device const ulong2* wots_ends [[buffer(2)]],
    device ulong2* xmss_leaves_out [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint active_layers = params_arr[0].active_layers;
    uint xmss_leaves = params_arr[0].xmss_leaves;
    uint batch_size = params_arr[0].batch_size;
    uint per_sig_leaves = active_layers * xmss_leaves;
    uint total = per_sig_leaves * batch_size;
    if (gid >= total) return;

    uint bi = gid / per_sig_leaves;
    uint local_gid = gid - bi * per_sig_leaves;
    constant ShakeGpuParams& p = params_arr[bi];

    uint layer = local_gid / xmss_leaves;
    uint leaf = local_gid - layer * xmss_leaves;

    ulong st[25];
    for (uint i = 0u; i < 25u; i++) st[i] = 0ul;
    st[0] = p.pk_seed[0];
    st[1] = p.pk_seed[1];
    st[2] = ulong(layer) << 24u;
    st[3] = bswap64(p.layer_trees[layer]);
    st[4] = make_adrs2(1u, leaf);
    st[5] = 0ul;

    uint ends_base = bi * (per_sig_leaves * 35u) + local_gid;
    uint lane = 6u;
    for (uint c = 0u; c < 35u; c++) {
        ulong2 v = wots_ends[ends_base + c * per_sig_leaves];
        st[lane++] ^= v.x;
        if (lane == 17u) { keccak_f1600_reg(st, rc_table); lane = 0u; }
        st[lane++] ^= v.y;
        if (lane == 17u) { keccak_f1600_reg(st, rc_table); lane = 0u; }
    }
    st[lane] ^= 0x1Ful;
    st[16] ^= 0x8000000000000000ul;
    keccak_f1600_reg(st, rc_table);

    xmss_leaves_out[gid] = ulong2(st[0], st[1]);
}

/// Pass 3: In-encoder threadgroup SHAKE XMSS Merkle reduction (8 KB TG mem, outputs only roots + auths).
kernel void shake_xmss_merkle_tg(
    constant ShakeGpuParams* params_arr [[buffer(0)]],
    constant ulong* rc_table [[buffer(1)]],
    device const ulong2* xmss_leaves [[buffer(2)]],
    device ulong2* xmss_roots [[buffer(3)]],
    device ulong2* xmss_auths [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint active_layers = params_arr[0].active_layers;
    uint xmss_leaves_n = params_arr[0].xmss_leaves;
    uint hp = params_arr[0].hp;
    uint bi = tgid / active_layers;
    uint layer = tgid - bi * active_layers;
    constant ShakeGpuParams& p = params_arr[bi];

    threadgroup ulong2 nodes[512];
    uint leaf_base = (bi * active_layers + layer) * xmss_leaves_n;
    for (uint i = tid; i < xmss_leaves_n; i += tg_size) {
        nodes[i] = xmss_leaves[leaf_base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong pk0 = p.pk_seed[0], pk1 = p.pk_seed[1];
    ulong a0 = ulong(layer) << 24u;
    ulong a1 = bswap64(p.layer_trees[layer]);
    ulong a2 = make_adrs2(2u, 0u);
    uint target = p.layer_leaves[layer];
    uint auth_base = (bi * active_layers + layer) * hp;
    uint width = xmss_leaves_n;

    for (uint h = 1u; h <= hp; h++) {
        if (tid == 0u) {
            xmss_auths[auth_base + (h - 1u)] = nodes[target ^ 1u];
        }
        uint next_w = width >> 1u;
        ulong2 parent = ulong2(0ul);
        if (tid < next_w) {
            ulong a3 = make_adrs3(h, tid);
            parent = shake_h_reg(pk0, pk1, a0, a1, a2, a3, nodes[2u * tid], nodes[2u * tid + 1u], rc_table);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < next_w) {
            nodes[tid] = parent;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        width = next_w;
        target >>= 1u;
    }

    if (tid == 0u) {
        xmss_roots[bi * active_layers + layer] = nodes[0];
    }
}
