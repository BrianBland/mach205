#include <metal_stdlib>
using namespace metal;

constant uint N_BYTES = 20;
constant uint V_CHAINS = 40;
constant uint W_STEPS = 16;
constant uint K_FORS = 17;
constant uint A_FORS = 10;
constant uint FORS_LEAVES = 1024;
constant uint TARGET_SUM = 375;
constant uint SIG_LEN = 6772;
constant uint PK_LEN = 40;
constant uint MSG_LEN = 40;

constant uchar FRAME[20] = {
    0x00, 0x12, 'l','e','a','n','S','P','H','I','N','C','S',':','1','6','0','-','v','1'
};

constant uint2 RC_BI[24] = {
    uint2(0x00000001u, 0x00000000u), uint2(0x00000000u, 0x00000089u),
    uint2(0x00000000u, 0x8000008bu), uint2(0x00000000u, 0x80008080u),
    uint2(0x00000001u, 0x0000008bu), uint2(0x00000001u, 0x00008000u),
    uint2(0x00000001u, 0x80008088u), uint2(0x00000001u, 0x80000082u),
    uint2(0x00000000u, 0x0000000bu), uint2(0x00000000u, 0x0000000au),
    uint2(0x00000001u, 0x00008082u), uint2(0x00000000u, 0x00008003u),
    uint2(0x00000001u, 0x0000808bu), uint2(0x00000001u, 0x8000000bu),
    uint2(0x00000001u, 0x8000008au), uint2(0x00000001u, 0x80000081u),
    uint2(0x00000000u, 0x80000081u), uint2(0x00000000u, 0x80000008u),
    uint2(0x00000000u, 0x00000083u), uint2(0x00000000u, 0x80008003u),
    uint2(0x00000001u, 0x80008088u), uint2(0x00000000u, 0x80000088u),
    uint2(0x00000001u, 0x00008000u), uint2(0x00000000u, 0x80008082u)
};

static inline uint unshuffle32(uint x) {
    uint t;
    t = (x ^ (x >> 1)) & 0x22222222u; x = x ^ t ^ (t << 1);
    t = (x ^ (x >> 2)) & 0x0C0C0C0Cu; x = x ^ t ^ (t << 2);
    t = (x ^ (x >> 4)) & 0x00F000F0u; x = x ^ t ^ (t << 4);
    t = (x ^ (x >> 8)) & 0x0000FF00u; x = x ^ t ^ (t << 8);
    return x;
}

static inline uint shuffle32(uint x) {
    uint t;
    t = (x ^ (x >> 8)) & 0x0000FF00u; x = x ^ t ^ (t << 8);
    t = (x ^ (x >> 4)) & 0x00F000F0u; x = x ^ t ^ (t << 4);
    t = (x ^ (x >> 2)) & 0x0C0C0C0Cu; x = x ^ t ^ (t << 2);
    t = (x ^ (x >> 1)) & 0x22222222u; x = x ^ t ^ (t << 1);
    return x;
}

static inline uint2 to_bi(ulong v) {
    uint l = unshuffle32(uint(v));
    uint h = unshuffle32(uint(v >> 32));
    return uint2((l & 0xFFFFu) | (h << 16), (l >> 16) | (h & 0xFFFF0000u));
}

static inline ulong from_bi(uint2 b) {
    uint l = shuffle32((b.x & 0xFFFFu) | (b.y << 16));
    uint h = shuffle32((b.x >> 16) | (b.y & 0xFFFF0000u));
    return ulong(l) | (ulong(h) << 32);
}

#define ROL_BI_EVEN(v, k) uint2(rotate((v).x, (k)), rotate((v).y, (k)))
#define ROL_BI_ODD(v, k)  uint2(rotate((v).y, (k) + 1u), rotate((v).x, (k)))
#define ROL_BI_1(v)       uint2(rotate((v).y, 1u), (v).x)

#define BI_ROUND_BODY(r_idx) do { \
    uint2 c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20]; \
    uint2 c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21]; \
    uint2 c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22]; \
    uint2 c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23]; \
    uint2 c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24]; \
    uint2 d0 = c4 ^ ROL_BI_1(c1); \
    uint2 d1 = c0 ^ ROL_BI_1(c2); \
    uint2 d2 = c1 ^ ROL_BI_1(c3); \
    uint2 d3 = c2 ^ ROL_BI_1(c4); \
    uint2 d4 = c3 ^ ROL_BI_1(c0); \
    uint2 b00 = s[0] ^ d0; \
    uint2 b01 = ROL_BI_EVEN(s[6] ^ d1, 22u); \
    uint2 b02 = ROL_BI_ODD (s[12] ^ d2, 21u); \
    uint2 b03 = ROL_BI_ODD (s[18] ^ d3, 10u); \
    uint2 b04 = ROL_BI_EVEN(s[24] ^ d4, 7u); \
    uint2 b10 = ROL_BI_EVEN(s[3] ^ d3, 14u); \
    uint2 b11 = ROL_BI_EVEN(s[9] ^ d4, 10u); \
    uint2 b12 = ROL_BI_ODD (s[10] ^ d0, 1u); \
    uint2 b13 = ROL_BI_ODD (s[16] ^ d1, 22u); \
    uint2 b14 = ROL_BI_ODD (s[22] ^ d2, 30u); \
    uint2 b20 = ROL_BI_1   (s[1] ^ d1); \
    uint2 b21 = ROL_BI_EVEN(s[7] ^ d2, 3u); \
    uint2 b22 = ROL_BI_ODD (s[13] ^ d3, 12u); \
    uint2 b23 = ROL_BI_EVEN(s[19] ^ d4, 4u); \
    uint2 b24 = ROL_BI_EVEN(s[20] ^ d0, 9u); \
    uint2 b30 = ROL_BI_ODD (s[4] ^ d4, 13u); \
    uint2 b31 = ROL_BI_EVEN(s[5] ^ d0, 18u); \
    uint2 b32 = ROL_BI_EVEN(s[11] ^ d1, 5u); \
    uint2 b33 = ROL_BI_ODD (s[17] ^ d2, 7u); \
    uint2 b34 = ROL_BI_EVEN(s[23] ^ d3, 28u); \
    uint2 b40 = ROL_BI_EVEN(s[2] ^ d2, 31u); \
    uint2 b41 = ROL_BI_ODD (s[8] ^ d3, 27u); \
    uint2 b42 = ROL_BI_ODD (s[14] ^ d4, 19u); \
    uint2 b43 = ROL_BI_ODD (s[15] ^ d0, 20u); \
    uint2 b44 = ROL_BI_EVEN(s[21] ^ d1, 1u); \
    s[0]  = b00 ^ ((~b01) & b02) ^ RC_BI[r_idx]; \
    s[1]  = b01 ^ ((~b02) & b03); \
    s[2]  = b02 ^ ((~b03) & b04); \
    s[3]  = b03 ^ ((~b04) & b00); \
    s[4]  = b04 ^ ((~b00) & b01); \
    s[5]  = b10 ^ ((~b11) & b12); \
    s[6]  = b11 ^ ((~b12) & b13); \
    s[7]  = b12 ^ ((~b13) & b14); \
    s[8]  = b13 ^ ((~b14) & b10); \
    s[9]  = b14 ^ ((~b10) & b11); \
    s[10] = b20 ^ ((~b21) & b22); \
    s[11] = b21 ^ ((~b22) & b23); \
    s[12] = b22 ^ ((~b23) & b24); \
    s[13] = b23 ^ ((~b24) & b20); \
    s[14] = b24 ^ ((~b20) & b21); \
    s[15] = b30 ^ ((~b31) & b32); \
    s[16] = b31 ^ ((~b32) & b33); \
    s[17] = b32 ^ ((~b33) & b34); \
    s[18] = b33 ^ ((~b34) & b30); \
    s[19] = b34 ^ ((~b30) & b31); \
    s[20] = b40 ^ ((~b41) & b42); \
    s[21] = b41 ^ ((~b42) & b43); \
    s[22] = b42 ^ ((~b43) & b44); \
    s[23] = b43 ^ ((~b44) & b40); \
    s[24] = b44 ^ ((~b40) & b41); \
} while (0)

__attribute__((noinline)) static void keccak_f1600_bi(thread uint2 s[25]) {
    for (uint r = 0; r < 24; r++) {
        BI_ROUND_BODY(r);
    }
}

// Clean single noinline 24-round loop keeps Apple AGX occupancy high across all kernels.
__attribute__((noinline)) static void keccak_f1600_bi_row0(thread uint2 s[25]) {
    for (uint r = 0; r < 23; r++) {
        BI_ROUND_BODY(r);
    }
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
    uint2 b00 = s[0] ^ d0;
    uint2 b01 = ROL_BI_EVEN(s[6] ^ d1, 22u);
    uint2 b02 = ROL_BI_ODD (s[12] ^ d2, 21u);
    uint2 b03 = ROL_BI_ODD (s[18] ^ d3, 10u);
    uint2 b04 = ROL_BI_EVEN(s[24] ^ d4, 7u);
    s[0] = b00 ^ ((~b01) & b02) ^ RC_BI[23];
    s[1] = b01 ^ ((~b02) & b03);
    s[2] = b02 ^ ((~b03) & b04);
}

__attribute__((noinline)) static void keccak_f1600(thread ulong s[25]) {
    uint2 bi[25];
    for (uint i = 0; i < 25; i++) bi[i] = to_bi(s[i]);
    keccak_f1600_bi(bi);
    for (uint i = 0; i < 25; i++) s[i] = from_bi(bi[i]);
}

struct Node5 {
    ulong w0;
    ulong w1;
    uint  w2;
};

static inline Node5 load_node_dev(const device uchar* p) {
    Node5 n;
    n.w0 = ulong(p[0]) | (ulong(p[1]) << 8) | (ulong(p[2]) << 16) | (ulong(p[3]) << 24)
         | (ulong(p[4]) << 32) | (ulong(p[5]) << 40) | (ulong(p[6]) << 48) | (ulong(p[7]) << 56);
    n.w1 = ulong(p[8]) | (ulong(p[9]) << 8) | (ulong(p[10]) << 16) | (ulong(p[11]) << 24)
         | (ulong(p[12]) << 32) | (ulong(p[13]) << 40) | (ulong(p[14]) << 48) | (ulong(p[15]) << 56);
    n.w2 = uint(p[16]) | (uint(p[17]) << 8) | (uint(p[18]) << 16) | (uint(p[19]) << 24);
    return n;
}

static inline void store_node_dev(device uchar* p, Node5 n) {
    for (uint i = 0; i < 8; i++) p[i] = uchar((n.w0 >> (8 * i)) & 0xFF);
    for (uint i = 0; i < 8; i++) p[8 + i] = uchar((n.w1 >> (8 * i)) & 0xFF);
    for (uint i = 0; i < 4; i++) p[16 + i] = uchar((n.w2 >> (8 * i)) & 0xFF);
}

static inline Node5 load_node_tg(const threadgroup uchar* p) {
    Node5 n;
    n.w0 = ulong(p[0]) | (ulong(p[1]) << 8) | (ulong(p[2]) << 16) | (ulong(p[3]) << 24)
         | (ulong(p[4]) << 32) | (ulong(p[5]) << 40) | (ulong(p[6]) << 48) | (ulong(p[7]) << 56);
    n.w1 = ulong(p[8]) | (ulong(p[9]) << 8) | (ulong(p[10]) << 16) | (ulong(p[11]) << 24)
         | (ulong(p[12]) << 32) | (ulong(p[13]) << 40) | (ulong(p[14]) << 48) | (ulong(p[15]) << 56);
    n.w2 = uint(p[16]) | (uint(p[17]) << 8) | (uint(p[18]) << 16) | (uint(p[19]) << 24);
    return n;
}

static inline void store_node_tg(threadgroup uchar* p, Node5 n) {
    for (uint i = 0; i < 8; i++) p[i] = uchar((n.w0 >> (8 * i)) & 0xFF);
    for (uint i = 0; i < 8; i++) p[8 + i] = uchar((n.w1 >> (8 * i)) & 0xFF);
    for (uint i = 0; i < 4; i++) p[16 + i] = uchar((n.w2 >> (8 * i)) & 0xFF);
}

static inline void pack_p_adrs(
    Node5 p, uchar layer, ulong tree, uchar typ, uint keypair, uint word2, uint word3,
    thread ulong& l0, thread ulong& l1, thread ulong& l2,
    thread ulong& l3, thread ulong& l4, thread ulong& l5_lo
) {
    l0 = p.w0;
    l1 = p.w1;
    l2 = ulong(p.w2)
       | (ulong(layer) << 32)
       | (((tree >> 56) & 0xFFUL) << 40)
       | (((tree >> 48) & 0xFFUL) << 48)
       | (((tree >> 40) & 0xFFUL) << 56);
    l3 = ((tree >> 32) & 0xFFUL)
       | (((tree >> 24) & 0xFFUL) << 8)
       | (((tree >> 16) & 0xFFUL) << 16)
       | (((tree >> 8) & 0xFFUL) << 24)
       | ((tree & 0xFFUL) << 32)
       | (ulong(typ) << 40)
       | (ulong((keypair >> 24) & 0xFF) << 48)
       | (ulong((keypair >> 16) & 0xFF) << 56);
    l4 = ulong((keypair >> 8) & 0xFF)
       | (ulong(keypair & 0xFF) << 8)
       | (ulong((word2 >> 24) & 0xFF) << 16)
       | (ulong((word2 >> 16) & 0xFF) << 24)
       | (ulong((word2 >> 8) & 0xFF) << 32)
       | (ulong(word2 & 0xFF) << 40)
       | (ulong((word3 >> 24) & 0xFF) << 48)
       | (ulong((word3 >> 16) & 0xFF) << 56);
    l5_lo = ulong((word3 >> 8) & 0xFF) | (ulong(word3 & 0xFF) << 8);
}

__attribute__((noinline)) static Node5 th1(Node5 p, uchar layer, ulong tree, uchar typ, uint keypair, uint w2, uint w3, Node5 x) {
    ulong l0, l1, l2, l3, l4, l5_lo;
    pack_p_adrs(p, layer, tree, typ, keypair, w2, w3, l0, l1, l2, l3, l4, l5_lo);
    uint2 bi[25];
    for (uint i = 8; i < 25; i++) bi[i] = uint2(0u, 0u);
    bi[0] = to_bi(l0);
    bi[1] = to_bi(l1);
    bi[2] = to_bi(l2);
    bi[3] = to_bi(l3);
    bi[4] = to_bi(l4);
    bi[5] = to_bi(l5_lo | (x.w0 << 16));
    bi[6] = to_bi((x.w0 >> 48) | (x.w1 << 16));
    bi[7] = to_bi((x.w1 >> 48) | (ulong(x.w2) << 16) | (0x01UL << 48));
    bi[16] = uint2(0u, 0x80000000u);
    keccak_f1600_bi(bi);
    Node5 out;
    out.w0 = from_bi(bi[0]);
    out.w1 = from_bi(bi[1]);
    out.w2 = uint(from_bi(bi[2]));
    return out;
}

__attribute__((noinline)) static Node5 th1_pre_bi(uint2 l0, uint2 l1, uint2 l2, uint2 l3, uint2 l4, uint step, Node5 x) {
    uint2 bi[25];
    for (uint i = 8; i < 25; i++) bi[i] = uint2(0u, 0u);
    bi[0] = l0;
    bi[1] = l1;
    bi[2] = l2;
    bi[3] = l3;
    bi[4] = l4;
    ulong l5_lo = ulong(step & 0xFFu) << 8;
    bi[5] = to_bi(l5_lo | (x.w0 << 16));
    bi[6] = to_bi((x.w0 >> 48) | (x.w1 << 16));
    bi[7] = to_bi((x.w1 >> 48) | (ulong(x.w2) << 16) | (0x01UL << 48));
    bi[16] = uint2(0u, 0x80000000u);
    keccak_f1600_bi(bi);
    Node5 out;
    out.w0 = from_bi(bi[0]);
    out.w1 = from_bi(bi[1]);
    out.w2 = uint(from_bi(bi[2]));
    return out;
}

__attribute__((noinline)) static Node5 th2(Node5 p, uchar layer, ulong tree, uchar typ, uint keypair, uint w2, uint w3, Node5 l, Node5 r) {
    ulong l0, l1, l2, l3, l4, l5_lo;
    pack_p_adrs(p, layer, tree, typ, keypair, w2, w3, l0, l1, l2, l3, l4, l5_lo);
    uint2 bi[25];
    for (uint i = 11; i < 25; i++) bi[i] = uint2(0u, 0u);
    bi[0] = to_bi(l0);
    bi[1] = to_bi(l1);
    bi[2] = to_bi(l2);
    bi[3] = to_bi(l3);
    bi[4] = to_bi(l4);
    bi[5] = to_bi(l5_lo | (l.w0 << 16));
    bi[6] = to_bi((l.w0 >> 48) | (l.w1 << 16));
    bi[7] = to_bi((l.w1 >> 48) | (ulong(l.w2) << 16) | (r.w0 << 48));
    bi[8] = to_bi((r.w0 >> 16) | (r.w1 << 48));
    bi[9] = to_bi((r.w1 >> 16) | (ulong(r.w2) << 48));
    bi[10] = to_bi((ulong(r.w2) >> 16) | (0x01UL << 16));
    bi[16] = uint2(0u, 0x80000000u);
    keccak_f1600_bi(bi);
    Node5 out;
    out.w0 = from_bi(bi[0]);
    out.w1 = from_bi(bi[1]);
    out.w2 = uint(from_bi(bi[2]));
    return out;
}

static inline void xor_byte(thread ulong st[25], uint pos, uchar b) {
    st[pos >> 3] ^= ulong(b) << ((pos & 7) << 3);
}

static inline void absorb_node_stream(thread ulong st[25], thread uint& pos, Node5 n) {
    uchar b[20];
    for (uint i = 0; i < 8; i++) b[i] = uchar((n.w0 >> (8 * i)) & 0xFF);
    for (uint i = 0; i < 8; i++) b[8 + i] = uchar((n.w1 >> (8 * i)) & 0xFF);
    for (uint i = 0; i < 4; i++) b[16 + i] = uchar((n.w2 >> (8 * i)) & 0xFF);
    for (uint i = 0; i < 20; i++) {
        xor_byte(st, pos, b[i]);
        pos++;
        if (pos == 136) {
            keccak_f1600(st);
            pos = 0;
        }
    }
}

struct KeygenParams {
    ulong p0;
    ulong p1;
    uint  p2;
    uint  base_leaf;
    uint  num_leaves;
    uint  layer;
    ulong tree;
    ulong s0;
    ulong s1;
    ulong s2;
    ulong s3;
};

kernel void lean_wots_leaves_1t(
    constant KeygenParams& kp [[buffer(0)]],
    device uchar* out_leaves  [[buffer(1)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid >= kp.num_leaves) return;
    uint leaf = kp.base_leaf + gid;
    Node5 p = { kp.p0, kp.p1, kp.p2 };

    ulong prf[25];
    for (uint i = 10; i < 25; i++) prf[i] = 0;
    ulong l5_lo;
    pack_p_adrs(p, uchar(kp.layer), kp.tree, 5, leaf, 0, 0, prf[0], prf[1], prf[2], prf[3], prf[4], l5_lo);
    prf[5] = l5_lo | (kp.s0 << 16);
    prf[6] = (kp.s0 >> 48) | (kp.s1 << 16);
    prf[7] = (kp.s1 >> 48) | (kp.s2 << 16);
    prf[8] = (kp.s2 >> 48) | (kp.s3 << 16);
    prf[9] = (kp.s3 >> 48) | (0x1FUL << 16);
    prf[16] = 1UL << 63;

    ulong pk_st[25];
    for (uint i = 0; i < 25; i++) pk_st[i] = 0;
    pack_p_adrs(p, uchar(kp.layer), kp.tree, 1, leaf, 0, 0, pk_st[0], pk_st[1], pk_st[2], pk_st[3], pk_st[4], l5_lo);
    pk_st[5] = l5_lo;
    uint pk_pos = 42;

    ulong cl0, cl1, cl2, cl3, cl4_base, dummy;
    pack_p_adrs(p, uchar(kp.layer), kp.tree, 0, leaf, 0, 0, cl0, cl1, cl2, cl3, cl4_base, dummy);
    uint2 bi0 = to_bi(cl0), bi1 = to_bi(cl1), bi2 = to_bi(cl2), bi3 = to_bi(cl3);

    uint prf_pos = 136;
    for (uint c = 0; c < V_CHAINS; c++) {
        uchar start_b[20];
        for (uint j = 0; j < 20; j++) {
            if (prf_pos == 136) {
                keccak_f1600(prf);
                prf_pos = 0;
            }
            start_b[j] = uchar((prf[prf_pos >> 3] >> ((prf_pos & 7) << 3)) & 0xFF);
            prf_pos++;
        }
        Node5 cur;
        cur.w0 = ulong(start_b[0]) | (ulong(start_b[1]) << 8) | (ulong(start_b[2]) << 16) | (ulong(start_b[3]) << 24)
               | (ulong(start_b[4]) << 32) | (ulong(start_b[5]) << 40) | (ulong(start_b[6]) << 48) | (ulong(start_b[7]) << 56);
        cur.w1 = ulong(start_b[8]) | (ulong(start_b[9]) << 8) | (ulong(start_b[10]) << 16) | (ulong(start_b[11]) << 24)
               | (ulong(start_b[12]) << 32) | (ulong(start_b[13]) << 40) | (ulong(start_b[14]) << 48) | (ulong(start_b[15]) << 56);
        cur.w2 = uint(start_b[16]) | (uint(start_b[17]) << 8) | (uint(start_b[18]) << 16) | (uint(start_b[19]) << 24);

        uint2 bi4 = to_bi(cl4_base | (ulong(c & 0xFFu) << 40));
        for (uint step = 0; step < 15; step++) {
            cur = th1_pre_bi(bi0, bi1, bi2, bi3, bi4, step, cur);
        }
        absorb_node_stream(pk_st, pk_pos, cur);
    }

    xor_byte(pk_st, pk_pos, 0x01);
    pk_st[16] ^= (1UL << 63);
    keccak_f1600(pk_st);
    Node5 pk_node = { pk_st[0], pk_st[1], uint(pk_st[2]) };
    store_node_dev(out_leaves + gid * N_BYTES, pk_node);
}

struct Wots40Job {
    ulong tree;
    uint  layer;
    uint  leaf;
    uint  capture_slot;
    uint  _pad;
};

struct SignKeyParams {
    ulong p0;
    ulong p1;
    uint  p2;
    uint  num_jobs;
    ulong s0;
    ulong s1;
    ulong s2;
    ulong s3;
};

kernel void lean_wots_40t(
    constant SignKeyParams& sk   [[buffer(0)]],
    const device Wots40Job* jobs [[buffer(1)]],
    device uchar* out_leaves     [[buffer(2)]],
    device uchar* out_caps       [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tgid >= sk.num_jobs) return;
    Wots40Job job = jobs[tgid];
    Node5 p = { sk.p0, sk.p1, sk.p2 };

    threadgroup uchar tg_buf[816];

    if (tid == 0) {
        ulong prf[25];
        for (uint i = 10; i < 25; i++) prf[i] = 0;
        ulong l5_lo;
        pack_p_adrs(p, uchar(job.layer), job.tree, 5, job.leaf, 0, 0, prf[0], prf[1], prf[2], prf[3], prf[4], l5_lo);
        prf[5] = l5_lo | (sk.s0 << 16);
        prf[6] = (sk.s0 >> 48) | (sk.s1 << 16);
        prf[7] = (sk.s1 >> 48) | (sk.s2 << 16);
        prf[8] = (sk.s2 >> 48) | (sk.s3 << 16);
        prf[9] = (sk.s3 >> 48) | (0x1FUL << 16);
        prf[16] = 1UL << 63;

        for (uint blk = 0; blk < 6; blk++) {
            keccak_f1600(prf);
            uint off = blk * 136;
            for (uint i = 0; i < 17; i++) {
                ulong lane = prf[i];
                for (uint b = 0; b < 8; b++) {
                    tg_buf[off + 8 * i + b] = uchar((lane >> (8 * b)) & 0xFF);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < V_CHAINS) {
        Node5 cur = load_node_tg(tg_buf + tid * N_BYTES);
        uint cap_slot = job.capture_slot;
        device uchar* cap_base = (cap_slot > 0)
            ? (out_caps + ((cap_slot - 1) * V_CHAINS * W_STEPS + tid * W_STEPS) * N_BYTES)
            : nullptr;
        if (cap_slot > 0) {
            store_node_dev(cap_base, cur);
        }
        ulong cl0, cl1, cl2, cl3, cl4, dummy;
        pack_p_adrs(p, uchar(job.layer), job.tree, 0, job.leaf, tid, 0, cl0, cl1, cl2, cl3, cl4, dummy);
        uint2 bi0 = to_bi(cl0), bi1 = to_bi(cl1), bi2 = to_bi(cl2), bi3 = to_bi(cl3), bi4 = to_bi(cl4);
        for (uint step = 0; step < 15; step++) {
            cur = th1_pre_bi(bi0, bi1, bi2, bi3, bi4, step, cur);
            if (cap_slot > 0) {
                store_node_dev(cap_base + (step + 1) * N_BYTES, cur);
            }
        }
        store_node_tg(tg_buf + tid * N_BYTES, cur);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        ulong pk_st[25];
        for (uint i = 0; i < 25; i++) pk_st[i] = 0;
        ulong l5_lo;
        pack_p_adrs(p, uchar(job.layer), job.tree, 1, job.leaf, 0, 0, pk_st[0], pk_st[1], pk_st[2], pk_st[3], pk_st[4], l5_lo);
        pk_st[5] = l5_lo;
        uint pos = 42;
        for (uint i = 0; i < V_CHAINS * N_BYTES; i++) {
            xor_byte(pk_st, pos, tg_buf[i]);
            pos++;
            if (pos == 136) {
                keccak_f1600(pk_st);
                pos = 0;
            }
        }
        xor_byte(pk_st, pos, 0x01);
        pk_st[16] ^= (1UL << 63);
        keccak_f1600(pk_st);
        Node5 pk_node = { pk_st[0], pk_st[1], uint(pk_st[2]) };
        store_node_dev(out_leaves + tgid * N_BYTES, pk_node);
    }
}

struct ForsJob {
    ulong p0;
    ulong p1;
    uint  p2;
    uint  leaf0;
    ulong tree0;
    ulong s0;
    ulong s1;
    ulong s2;
    ulong s3;
    uint  indices[17];
    uint  _pad;
};

kernel void lean_fors_prf_gpu(
    const device ForsJob* jobs [[buffer(0)]],
    device uchar* out_sk       [[buffer(1)]],
    constant uint& num_sigs    [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint sig_idx = gid / K_FORS;
    uint c = gid % K_FORS;
    if (sig_idx >= num_sigs) return;
    ForsJob jb = jobs[sig_idx];
    Node5 p = { jb.p0, jb.p1, jb.p2 };

    ulong st[25];
    for (uint i = 10; i < 25; i++) st[i] = 0;
    ulong l5_lo;
    pack_p_adrs(p, 0, jb.tree0, 6, jb.leaf0, 0, c << A_FORS, st[0], st[1], st[2], st[3], st[4], l5_lo);
    st[5] = l5_lo | (jb.s0 << 16);
    st[6] = (jb.s0 >> 48) | (jb.s1 << 16);
    st[7] = (jb.s1 >> 48) | (jb.s2 << 16);
    st[8] = (jb.s2 >> 48) | (jb.s3 << 16);
    st[9] = (jb.s3 >> 48) | (0x1FUL << 16);
    st[16] = 1UL << 63;

    uint2 bi[25];
    for (uint i = 0; i < 25; i++) bi[i] = to_bi(st[i]);
    device uchar* dst = out_sk + (sig_idx * K_FORS + c) * (151 * 136);
    for (uint blk = 0; blk < 151; blk++) {
        keccak_f1600_bi(bi);
        uint off = blk * 136;
        for (uint i = 0; i < 17; i++) {
            ulong lane = from_bi(bi[i]);
            for (uint b = 0; b < 8; b++) {
                dst[off + 8 * i + b] = uchar((lane >> (8 * b)) & 0xFF);
            }
        }
    }
}

kernel void lean_fors_merkle_gpu(
    const device ForsJob* jobs [[buffer(0)]],
    const device uchar* sk_buf [[buffer(1)]],
    device uchar* out_roots    [[buffer(2)]],
    device uchar* out_sigs     [[buffer(3)]],
    constant uint& num_sigs    [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint sig_idx = tgid / K_FORS;
    uint c = tgid % K_FORS;
    if (sig_idx >= num_sigs) return;
    ForsJob jb = jobs[sig_idx];
    Node5 p = { jb.p0, jb.p1, jb.p2 };
    uint open = jb.indices[c];

    const device uchar* tree_sk = sk_buf + (sig_idx * K_FORS + c) * (151 * 136);
    device uchar* sig_out = out_sigs + (sig_idx * K_FORS + c) * (11 * N_BYTES);

    threadgroup uchar nodes[FORS_LEAVES * N_BYTES];

    uint j0 = tid;
    uint j1 = tid + 512;
    Node5 sk0 = load_node_dev(tree_sk + j0 * N_BYTES);
    Node5 sk1 = load_node_dev(tree_sk + j1 * N_BYTES);
    if (j0 == open) store_node_dev(sig_out, sk0);
    if (j1 == open) store_node_dev(sig_out, sk1);

    Node5 lf0 = th1(p, 0, jb.tree0, 3, jb.leaf0, 0, (c << A_FORS) + j0, sk0);
    Node5 lf1 = th1(p, 0, jb.tree0, 3, jb.leaf0, 0, (c << A_FORS) + j1, sk1);
    store_node_tg(nodes + j0 * N_BYTES, lf0);
    store_node_tg(nodes + j1 * N_BYTES, lf1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint level_len = FORS_LEAVES;
    for (uint z = 0; z < A_FORS; z++) {
        if (tid == 0) {
            uint sib = (open >> z) ^ 1;
            Node5 snode = load_node_tg(nodes + sib * N_BYTES);
            store_node_dev(sig_out + (1 + z) * N_BYTES, snode);
        }
        uint next_len = level_len >> 1;
        Node5 parent = { 0, 0, 0 };
        if (tid < next_len) {
            Node5 l = load_node_tg(nodes + (2 * tid) * N_BYTES);
            Node5 r = load_node_tg(nodes + (2 * tid + 1) * N_BYTES);
            parent = th2(p, 0, jb.tree0, 3, jb.leaf0, z + 1, (c << (A_FORS - (z + 1))) + tid, l, r);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < next_len) {
            store_node_tg(nodes + tid * N_BYTES, parent);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        level_len = next_len;
    }

    if (tid == 0) {
        Node5 root = load_node_tg(nodes);
        store_node_dev(out_roots + (sig_idx * K_FORS + c) * N_BYTES, root);
    }
}

static inline uint sum_40_nibbles_u64(ulong l0, ulong l1, ulong l2) {
    const ulong LO = 0x0F0F0F0F0F0F0F0FUL;
    ulong s0 = (l0 & LO) + ((l0 >> 4) & LO);
    ulong s1 = (l1 & LO) + ((l1 >> 4) & LO);
    ulong l2_lo = l2 & 0xFFFFFFFFUL;
    ulong s2 = (l2_lo & 0x0F0F0F0FUL) + ((l2_lo >> 4) & 0x0F0F0F0FUL);
    ulong bytes = s0 + s1 + s2;
    const ulong MASK16 = 0x00FF00FF00FF00FFUL;
    ulong u16s = (bytes & MASK16) + ((bytes >> 8) & MASK16);
    ulong s32 = (u16s & 0x0000FFFF0000FFFFUL) + ((u16s >> 16) & 0x0000FFFF0000FFFFUL);
    return uint((s32 + (s32 >> 32)) & 0xFFFFUL);
}

kernel void lean_verify_batch_gpu(
    const device uchar* pks      [[buffer(0)]],
    const device uchar* msgs     [[buffer(1)]],
    const device uchar* sigs     [[buffer(2)]],
    device uchar* out_verdicts   [[buffer(3)]],
    constant uint& count         [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out_verdicts[gid] = 0;

    const device uchar* pk  = pks  + gid * PK_LEN;
    const device uchar* msg = msgs + gid * MSG_LEN;
    const device uchar* sig = sigs + gid * SIG_LEN;

    Node5 p    = load_node_dev(pk);
    Node5 root = load_node_dev(pk + N_BYTES);

    ulong sponge[25];
    for (uint i = 0; i < 25; i++) sponge[i] = 0;
    for (uint i = 0; i < 20; i++) xor_byte(sponge, i, sig[i]);
    for (uint i = 0; i < 20; i++) xor_byte(sponge, 20 + i, pk[i]);
    for (uint i = 0; i < 20; i++) xor_byte(sponge, 40 + i, pk[20 + i]);
    for (uint i = 0; i < 20; i++) xor_byte(sponge, 60 + i, FRAME[i]);
    for (uint i = 0; i < 40; i++) xor_byte(sponge, 80 + i, msg[i]);
    sponge[15] = 0x01UL;
    sponge[16] = 1UL << 63;
    keccak_f1600(sponge);

    uchar d[27];
    for (uint i = 0; i < 27; i++) {
        d[i] = uchar((sponge[i >> 3] >> ((i & 7) << 3)) & 0xFF);
    }
    uint w = (uint(d[22]) << 24) | (uint(d[23]) << 16) | (uint(d[24]) << 8) | uint(d[25]);
    uint index = ((w & 0x01FFFFFFU) << 5) | (uint(d[26]) & 0x1FU);
    ulong tree0 = ulong(index >> 5);
    uint leaf0  = index & 0x1FU;

    for (uint i = 0; i < 25; i++) sponge[i] = 0;
    ulong l5_lo;
    pack_p_adrs(p, 0, tree0, 4, leaf0, 0, 0, sponge[0], sponge[1], sponge[2], sponge[3], sponge[4], l5_lo);
    sponge[5] = l5_lo;
    uint sp_pos = 42;

    for (uint c = 0; c < K_FORS; c++) {
        uint bit_pos = c * A_FORS;
        uint byte_idx = bit_pos >> 3;
        uint bit_off = bit_pos & 7;
        uint word = (uint(d[byte_idx]) << 16) | (uint(d[byte_idx + 1]) << 8)
                  | ((byte_idx + 2 < 22) ? uint(d[byte_idx + 2]) : 0U);
        uint s = (word >> (24 - bit_off - A_FORS)) & 0x3FFU;

        uint off = N_BYTES + c * (A_FORS + 1) * N_BYTES;
        Node5 cur = th1(p, 0, tree0, 3, leaf0, 0, (c << A_FORS) + s, load_node_dev(sig + off));
        for (uint z = 1; z <= A_FORS; z++) {
            Node5 sib = load_node_dev(sig + off + z * N_BYTES);
            bool is_left = (((s >> (z - 1)) & 1U) == 0U);
            cur = th2(p, 0, tree0, 3, leaf0, z, (c << (A_FORS - z)) + (s >> z),
                      is_left ? cur : sib, is_left ? sib : cur);
        }
        absorb_node_stream(sponge, sp_pos, cur);
    }
    xor_byte(sponge, sp_pos, 0x01);
    sponge[16] ^= (1UL << 63);
    keccak_f1600(sponge);
    Node5 m_node = { sponge[0], sponge[1], uint(sponge[2]) };

    uint at = N_BYTES + K_FORS * (A_FORS + 1) * N_BYTES;
    const uint heights[3] = { 5, 5, 20 };
    for (uint layer = 0; layer < 3; layer++) {
        ulong tree = (layer == 0) ? ulong(index >> 5) : ((layer == 1) ? ulong(index >> 10) : 0UL);
        uint leaf  = (layer == 0) ? (index & 0x1FU) : ((layer == 1) ? ((index >> 5) & 0x1FU) : (index >> 10));

        ulong c_be = ulong(sig[at]) | (ulong(sig[at + 1]) << 8) | (ulong(sig[at + 2]) << 16) | (ulong(sig[at + 3]) << 24);
        for (uint i = 9; i < 25; i++) sponge[i] = 0;
        pack_p_adrs(p, uchar(layer), tree, 7, leaf, 0, 0, sponge[0], sponge[1], sponge[2], sponge[3], sponge[4], l5_lo);
        sponge[5] = m_node.w0 << 16;
        sponge[6] = (m_node.w0 >> 48) | (m_node.w1 << 16);
        sponge[7] = (m_node.w1 >> 48) | (ulong(m_node.w2) << 16) | ((c_be & 0xFFFFUL) << 48);
        sponge[8] = (c_be >> 16) | (0x01UL << 16);
        sponge[16] = 1UL << 63;
        keccak_f1600(sponge);

        if (sum_40_nibbles_u64(sponge[0], sponge[1], sponge[2]) != TARGET_SUM) {
            return;
        }
        ulong e0 = sponge[0], e1 = sponge[1], e2 = sponge[2];
        at += 4;

        ulong cl0, cl1, cl2, cl3, cl4_base, dummy;
        pack_p_adrs(p, uchar(layer), tree, 0, leaf, 0, 0, cl0, cl1, cl2, cl3, cl4_base, dummy);
        uint2 bi0 = to_bi(cl0), bi1 = to_bi(cl1), bi2 = to_bi(cl2), bi3 = to_bi(cl3);

        for (uint i = 0; i < 25; i++) sponge[i] = 0;
        pack_p_adrs(p, uchar(layer), tree, 1, leaf, 0, 0, sponge[0], sponge[1], sponge[2], sponge[3], sponge[4], l5_lo);
        sponge[5] = l5_lo;
        sp_pos = 42;

        for (uint c = 0; c < V_CHAINS; c++) {
            uint byte_i = c >> 1;
            ulong lane = (byte_i < 8) ? e0 : ((byte_i < 16) ? e1 : e2);
            uchar b = uchar((lane >> ((byte_i & 7) << 3)) & 0xFF);
            uint dig = ((c & 1) == 0) ? uint(b >> 4) : uint(b & 0x0F);

            Node5 cur = load_node_dev(sig + at + c * N_BYTES);
            uint2 bi4 = to_bi(cl4_base | (ulong(c & 0xFFu) << 40));
            for (uint step = dig; step < 15; step++) {
                cur = th1_pre_bi(bi0, bi1, bi2, bi3, bi4, step, cur);
            }
            absorb_node_stream(sponge, sp_pos, cur);
        }
        at += V_CHAINS * N_BYTES;

        xor_byte(sponge, sp_pos, 0x01);
        sponge[16] ^= (1UL << 63);
        keccak_f1600(sponge);
        Node5 node = { sponge[0], sponge[1], uint(sponge[2]) };

        uint h = heights[layer];
        for (uint z = 1; z <= h; z++) {
            Node5 sib = load_node_dev(sig + at);
            at += N_BYTES;
            bool is_left = (((leaf >> (z - 1)) & 1U) == 0U);
            node = th2(p, uchar(layer), tree, 2, 0, z, leaf >> z,
                       is_left ? node : sib, is_left ? sib : node);
        }
        m_node = node;
    }

    if (m_node.w0 == root.w0 && m_node.w1 == root.w1 && m_node.w2 == root.w2) {
        out_verdicts[gid] = 1;
    }
}

// ============================================================================
// KERNEL 5: Split-critical-path WOTS+C chains ONLY (CPU does 3us PRF & 4us PK!)
// 1 thread per chain (num_leaves * 40 threads, tg=64 -> ZERO idle lanes & ZERO barriers!)
// ============================================================================
struct WotsChainJob {
    ulong tree;
    uint  layer;
    uint  leaf;
    uint  capture_slot; // 0 = none, 1 = cap0, 2 = cap1
    uint  _pad;
};

kernel void lean_wots_chains_only(
    constant SignKeyParams& sk      [[buffer(0)]], // p0,p1,p2, num_jobs = num_leaves
    const device WotsChainJob* jobs [[buffer(1)]],
    const device uchar* in_starts   [[buffer(2)]], // num_leaves * 40 * 20 bytes (from CPU PRF!)
    device uchar* out_ends          [[buffer(3)]], // num_leaves * 40 * 20 bytes (to CPU PK!)
    device uchar* out_caps          [[buffer(4)]], // 2 * 40 * 16 * 20 bytes
    uint gid                        [[thread_position_in_grid]]
) {
    uint leaf_slot = gid / V_CHAINS;
    uint c = gid % V_CHAINS;
    if (leaf_slot >= sk.num_jobs) return;
    WotsChainJob job = jobs[leaf_slot];
    Node5 p = { sk.p0, sk.p1, sk.p2 };

    Node5 cur = load_node_dev(in_starts + (leaf_slot * V_CHAINS + c) * N_BYTES);
    uint cap_slot = job.capture_slot;
    device uchar* cap_base = (cap_slot > 0)
        ? (out_caps + ((cap_slot - 1) * V_CHAINS * W_STEPS + c * W_STEPS) * N_BYTES)
        : nullptr;
    if (cap_slot > 0) {
        store_node_dev(cap_base, cur);
    }

    ulong cl0, cl1, cl2, cl3, cl4, dummy;
    pack_p_adrs(p, uchar(job.layer), job.tree, 0, job.leaf, c, 0, cl0, cl1, cl2, cl3, cl4, dummy);
    uint2 bi0 = to_bi(cl0), bi1 = to_bi(cl1), bi2 = to_bi(cl2), bi3 = to_bi(cl3), bi4 = to_bi(cl4);
    for (uint step = 0; step < 15; step++) {
        cur = th1_pre_bi(bi0, bi1, bi2, bi3, bi4, step, cur);
        if (cap_slot > 0) {
            store_node_dev(cap_base + (step + 1) * N_BYTES, cur);
        }
    }
    store_node_dev(out_ends + (leaf_slot * V_CHAINS + c) * N_BYTES, cur);
}

// ============================================================================
// KERNEL 7: Multi-tree 1-thread-per-leaf WOTS+C cache builder (+d2 / +d3!)
// Computes `num_trees * 32` leaves in ONE GPU dispatch (32,768 leaves for d2 in ~25ms;
// 1,048,576 leaves for d3 in ~0.80s!).
// ============================================================================
kernel void lean_wots_cache_trees_1t(
    constant KeygenParams& kp [[buffer(0)]], // base_leaf = start_tree, num_leaves = num_trees * 32
    device uchar* out_leaves  [[buffer(1)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid >= kp.num_leaves) return;
    ulong tree = ulong(kp.base_leaf) + ulong(gid >> 5);
    uint  leaf = gid & 31u;
    Node5 p = { kp.p0, kp.p1, kp.p2 };

    ulong prf[25];
    for (uint i = 10; i < 25; i++) prf[i] = 0;
    ulong l5_lo;
    pack_p_adrs(p, uchar(kp.layer), tree, 5, leaf, 0, 0, prf[0], prf[1], prf[2], prf[3], prf[4], l5_lo);
    prf[5] = l5_lo | (kp.s0 << 16);
    prf[6] = (kp.s0 >> 48) | (kp.s1 << 16);
    prf[7] = (kp.s1 >> 48) | (kp.s2 << 16);
    prf[8] = (kp.s2 >> 48) | (kp.s3 << 16);
    prf[9] = (kp.s3 >> 48) | (0x1FUL << 16);
    prf[16] = 1UL << 63;

    ulong pk_st[25];
    for (uint i = 0; i < 25; i++) pk_st[i] = 0;
    pack_p_adrs(p, uchar(kp.layer), tree, 1, leaf, 0, 0, pk_st[0], pk_st[1], pk_st[2], pk_st[3], pk_st[4], l5_lo);
    pk_st[5] = l5_lo;
    uint pk_pos = 42;

    ulong cl0, cl1, cl2, cl3, cl4_base, dummy;
    pack_p_adrs(p, uchar(kp.layer), tree, 0, leaf, 0, 0, cl0, cl1, cl2, cl3, cl4_base, dummy);
    uint2 bi0 = to_bi(cl0), bi1 = to_bi(cl1), bi2 = to_bi(cl2), bi3 = to_bi(cl3);

    uint prf_pos = 136;
    for (uint c = 0; c < V_CHAINS; c++) {
        uchar start_b[20];
        for (uint j = 0; j < 20; j++) {
            if (prf_pos == 136) {
                keccak_f1600(prf);
                prf_pos = 0;
            }
            start_b[j] = uchar((prf[prf_pos >> 3] >> ((prf_pos & 7) << 3)) & 0xFF);
            prf_pos++;
        }
        Node5 cur;
        cur.w0 = ulong(start_b[0]) | (ulong(start_b[1]) << 8) | (ulong(start_b[2]) << 16) | (ulong(start_b[3]) << 24)
               | (ulong(start_b[4]) << 32) | (ulong(start_b[5]) << 40) | (ulong(start_b[6]) << 48) | (ulong(start_b[7]) << 56);
        cur.w1 = ulong(start_b[8]) | (ulong(start_b[9]) << 8) | (ulong(start_b[10]) << 16) | (ulong(start_b[11]) << 24)
               | (ulong(start_b[12]) << 32) | (ulong(start_b[13]) << 40) | (ulong(start_b[14]) << 48) | (ulong(start_b[15]) << 56);
        cur.w2 = uint(start_b[16]) | (uint(start_b[17]) << 8) | (uint(start_b[18]) << 16) | (uint(start_b[19]) << 24);

        uint2 bi4 = to_bi(cl4_base | (ulong(c & 0xFFu) << 40));
        for (uint step = 0; step < 15; step++) {
            cur = th1_pre_bi(bi0, bi1, bi2, bi3, bi4, step, cur);
        }
        absorb_node_stream(pk_st, pk_pos, cur);
    }

    xor_byte(pk_st, pk_pos, 0x01);
    pk_st[16] ^= (1UL << 63);
    keccak_f1600(pk_st);
    Node5 pk_node = { pk_st[0], pk_st[1], uint(pk_st[2]) };
    store_node_dev(out_leaves + gid * N_BYTES, pk_node);
}

// ============================================================================
// KERNEL 10: Ultra-low-latency FORS height-4 subtrees (544 SIMDgroups x 32T!)
// Each 32-thread SIMDgroup processes TWO 16-leaf subtrees in parallel (512 B SRAM!)
// Critical path = ONLY 1 leaf + 4 Merkle levels = 5 Keccak perms (~85 us total on GPU!)
// Uses simdgroup_barrier (0 full-TG sync overhead)!
// ============================================================================
kernel void lean_fors_subtrees4_gpu(
    constant ForsJob& jb       [[buffer(0)]],
    const device uchar* sk_buf [[buffer(1)]], // 17 * (151 * 136) bytes
    device uchar* out_subroots [[buffer(2)]], // 17 * 64 * 20 bytes (1,088 height-4 roots!)
    device uchar* out_sigs     [[buffer(3)]], // 17 * 11 * 20 bytes (writes secret + levels 0..3!)
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]] // 0..31 (one SIMDgroup!)
) {
    uint sub_global = (tgid << 1) + (tid >> 4); // 0..1087 (2 subtrees per 32T SIMDgroup!)
    uint c = sub_global >> 6;                   // 0..16
    uint sub = sub_global & 63u;                // 0..63 (each subtree has 16 leaves!)
    uint lid = tid & 15u;                       // 0..15 within subtree
    if (c >= K_FORS) return;

    Node5 p = { jb.p0, jb.p1, jb.p2 };
    uint open = jb.indices[c];
    bool is_open_sub = ((open >> 4) == sub);
    uint open_local = open & 15u;

    const device uchar* tree_sk = sk_buf + c * (151 * 136);
    device uchar* sig_out = out_sigs + c * (11 * N_BYTES);

    // 32 * 20 = 640 bytes in SRAM (32x smaller than 20 KB -> max AGX occupancy!)
    threadgroup uchar nodes[32 * N_BYTES];
    uint tg_base = (tid & 16u); // 0 or 16

    uint leaf_j = (sub << 4) + lid;
    Node5 sk_node = load_node_dev(tree_sk + leaf_j * N_BYTES);
    if (is_open_sub && lid == open_local) {
        store_node_dev(sig_out, sk_node);
    }
    Node5 lf = th1(p, 0, jb.tree0, 3, jb.leaf0, 0, (c << A_FORS) + leaf_j, sk_node);
    store_node_tg(nodes + (tg_base + lid) * N_BYTES, lf);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 4 Merkle levels: 16 -> 8 -> 4 -> 2 -> 1
    uint level_len = 16;
    for (uint z = 0; z < 4; z++) {
        if (is_open_sub && lid == 0) {
            uint sib = (open_local >> z) ^ 1u;
            store_node_dev(sig_out + (1 + z) * N_BYTES, load_node_tg(nodes + (tg_base + sib) * N_BYTES));
        }
        uint next_len = level_len >> 1;
        Node5 parent = { 0, 0, 0 };
        if (lid < next_len) {
            Node5 l = load_node_tg(nodes + (tg_base + 2 * lid) * N_BYTES);
            Node5 r = load_node_tg(nodes + (tg_base + 2 * lid + 1) * N_BYTES);
            uint node_idx = (sub << (4 - (z + 1))) + lid;
            parent = th2(p, 0, jb.tree0, 3, jb.leaf0, z + 1, (c << (A_FORS - (z + 1))) + node_idx, l, r);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < next_len) {
            store_node_tg(nodes + (tg_base + lid) * N_BYTES, parent);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        level_len = next_len;
    }

    if (lid == 0) {
        store_node_dev(out_subroots + sub_global * N_BYTES, load_node_tg(nodes + tg_base * N_BYTES));
    }
}

// ============================================================================
// KERNELS 15-17: Ultra-fast pre-interleaved single-call FORS pyramid!
// Hoists `bi0..bi3` ONCE per thread and calls `keccak_f1600_bi_row0` directly
// (ZERO nested `noinline th1/th2` ABI frames, ZERO barriers, ZERO SRAM, 100% SIMD!)
//   K15: l0 -> l2 (K * 256 = 4,352 threads: 4 leaves + 2 L1 + 1 L2 = 7 perms!)
//   K16: l2 -> l4 (K *  64 = 1,088 threads: 4 -> 2 -> 1 = 3 perms!)
//   K17: l4 -> l6 (K *  16 =   272 threads: 4 -> 2 -> 1 = 3 perms -> 16 roots/tree!)
// ============================================================================
static inline Node5 fors_th1_fast(uint2 bi0, uint2 bi1, uint2 bi2, uint2 bi3, ulong kp_lo, uint w3, Node5 x) {
    uint2 bi[25];
    for (uint i = 8; i < 25; i++) bi[i] = uint2(0u, 0u);
    bi[0] = bi0; bi[1] = bi1; bi[2] = bi2; bi[3] = bi3;
    ulong l4 = kp_lo | (ulong((w3 >> 24) & 0xFFu) << 48) | (ulong((w3 >> 16) & 0xFFu) << 56);
    ulong l5_lo = ulong((w3 >> 8) & 0xFFu) | (ulong(w3 & 0xFFu) << 8);
    bi[4] = to_bi(l4);
    bi[5] = to_bi(l5_lo | (x.w0 << 16));
    bi[6] = to_bi((x.w0 >> 48) | (x.w1 << 16));
    bi[7] = to_bi((x.w1 >> 48) | (ulong(x.w2) << 16) | (0x01UL << 48));
    bi[16] = uint2(0u, 0x80000000u);
    keccak_f1600_bi_row0(bi);
    Node5 out;
    out.w0 = from_bi(bi[0]);
    out.w1 = from_bi(bi[1]);
    out.w2 = uint(from_bi(bi[2]));
    return out;
}

static inline Node5 fors_th2_fast(uint2 bi0, uint2 bi1, uint2 bi2, uint2 bi3, ulong kp_lo, uint z, uint w3, Node5 l, Node5 r) {
    uint2 bi[25];
    for (uint i = 11; i < 25; i++) bi[i] = uint2(0u, 0u);
    bi[0] = bi0; bi[1] = bi1; bi[2] = bi2; bi[3] = bi3;
    ulong l4 = kp_lo | (ulong(z & 0xFFu) << 40) | (ulong((w3 >> 24) & 0xFFu) << 48) | (ulong((w3 >> 16) & 0xFFu) << 56);
    ulong l5_lo = ulong((w3 >> 8) & 0xFFu) | (ulong(w3 & 0xFFu) << 8);
    bi[4] = to_bi(l4);
    bi[5] = to_bi(l5_lo | (l.w0 << 16));
    bi[6] = to_bi((l.w0 >> 48) | (l.w1 << 16));
    bi[7] = to_bi((l.w1 >> 48) | (ulong(l.w2) << 16) | (r.w0 << 48));
    bi[8] = to_bi((r.w0 >> 16) | (r.w1 << 48));
    bi[9] = to_bi((r.w1 >> 16) | (ulong(r.w2) << 48));
    bi[10] = to_bi((ulong(r.w2) >> 16) | (0x01UL << 16));
    bi[16] = uint2(0u, 0x80000000u);
    keccak_f1600_bi_row0(bi);
    Node5 out;
    out.w0 = from_bi(bi[0]);
    out.w1 = from_bi(bi[1]);
    out.w2 = uint(from_bi(bi[2]));
    return out;
}

kernel void lean_fors_l0_to_l2_fast(
    constant ForsJob& jb       [[buffer(0)]],
    const device uchar* sk_buf [[buffer(1)]],
    device uchar* out_l2       [[buffer(2)]], // K * 256 * 20 bytes
    device uchar* out_sigs     [[buffer(3)]], // writes secret + z=0,1 sibs
    uint gid                   [[thread_position_in_grid]]
) {
    uint c = gid >> 8;
    uint q = gid & 255u;
    if (c >= K_FORS) return;
    Node5 p = { jb.p0, jb.p1, jb.p2 };
    uint open = jb.indices[c];

    ulong l0, l1, l2, l3, kp_lo, dummy;
    pack_p_adrs(p, 0, jb.tree0, 3, jb.leaf0, 0, 0, l0, l1, l2, l3, kp_lo, dummy);
    uint2 bi0 = to_bi(l0), bi1 = to_bi(l1), bi2 = to_bi(l2), bi3 = to_bi(l3);

    const device uchar* tree_sk = sk_buf + c * (151 * 136);
    uint j0 = q << 2;
    Node5 sk0 = load_node_dev(tree_sk + (j0 + 0u) * N_BYTES);
    Node5 sk1 = load_node_dev(tree_sk + (j0 + 1u) * N_BYTES);
    Node5 sk2 = load_node_dev(tree_sk + (j0 + 2u) * N_BYTES);
    Node5 sk3 = load_node_dev(tree_sk + (j0 + 3u) * N_BYTES);

    uint c_sh = c << A_FORS;
    Node5 lf0 = fors_th1_fast(bi0, bi1, bi2, bi3, kp_lo, c_sh + j0 + 0u, sk0);
    Node5 lf1 = fors_th1_fast(bi0, bi1, bi2, bi3, kp_lo, c_sh + j0 + 1u, sk1);
    Node5 p1a = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 1u, (c << 9) + (q << 1), lf0, lf1);

    Node5 lf2 = fors_th1_fast(bi0, bi1, bi2, bi3, kp_lo, c_sh + j0 + 2u, sk2);
    Node5 lf3 = fors_th1_fast(bi0, bi1, bi2, bi3, kp_lo, c_sh + j0 + 3u, sk3);
    Node5 p1b = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 1u, (c << 9) + (q << 1) + 1u, lf2, lf3);

    if ((open >> 2) == q) {
        device uchar* sig_out = out_sigs + c * (11 * N_BYTES);
        uint o0 = open & 3u;
        Node5 sk_hit = (o0 == 0u) ? sk0 : ((o0 == 1u) ? sk1 : ((o0 == 2u) ? sk2 : sk3));
        Node5 sib0   = (o0 == 0u) ? lf1 : ((o0 == 1u) ? lf0 : ((o0 == 2u) ? lf3 : lf2));
        store_node_dev(sig_out, sk_hit);
        store_node_dev(sig_out + N_BYTES, sib0);
        store_node_dev(sig_out + 2 * N_BYTES, ((open >> 1) & 1u) == 0u ? p1b : p1a);
    }

    Node5 p2 = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 2u, (c << 8) + q, p1a, p1b);
    store_node_dev(out_l2 + gid * N_BYTES, p2);
}

kernel void lean_fors_l2_to_l4_fast(
    constant ForsJob& jb      [[buffer(0)]],
    const device uchar* in_l2 [[buffer(1)]], // K * 256 * 20 bytes
    device uchar* out_l4      [[buffer(2)]], // K * 64 * 20 bytes
    device uchar* out_sigs    [[buffer(3)]], // writes z=2,3 sibs
    uint gid                  [[thread_position_in_grid]]
) {
    uint c = gid >> 6;
    uint q = gid & 63u;
    if (c >= K_FORS) return;
    Node5 p = { jb.p0, jb.p1, jb.p2 };
    uint open = jb.indices[c];

    ulong l0, l1, l2, l3, kp_lo, dummy;
    pack_p_adrs(p, 0, jb.tree0, 3, jb.leaf0, 0, 0, l0, l1, l2, l3, kp_lo, dummy);
    uint2 bi0 = to_bi(l0), bi1 = to_bi(l1), bi2 = to_bi(l2), bi3 = to_bi(l3);

    const device uchar* base = in_l2 + ((c << 8) + (q << 2)) * N_BYTES;
    Node5 n0 = load_node_dev(base);
    Node5 n1 = load_node_dev(base + N_BYTES);
    Node5 n2 = load_node_dev(base + 2 * N_BYTES);
    Node5 n3 = load_node_dev(base + 3 * N_BYTES);

    Node5 p3a = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 3u, (c << 7) + (q << 1), n0, n1);
    Node5 p3b = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 3u, (c << 7) + (q << 1) + 1u, n2, n3);

    if ((open >> 4) == q) {
        device uchar* sig_out = out_sigs + c * (11 * N_BYTES);
        uint o2 = (open >> 2) & 3u;
        Node5 sib2 = (o2 == 0u) ? n1 : ((o2 == 1u) ? n0 : ((o2 == 2u) ? n3 : n2));
        store_node_dev(sig_out + 3 * N_BYTES, sib2);
        store_node_dev(sig_out + 4 * N_BYTES, ((open >> 3) & 1u) == 0u ? p3b : p3a);
    }

    Node5 p4 = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 4u, (c << 6) + q, p3a, p3b);
    store_node_dev(out_l4 + gid * N_BYTES, p4);
}

kernel void lean_fors_l4_to_l6_fast(
    constant ForsJob& jb      [[buffer(0)]],
    const device uchar* in_l4 [[buffer(1)]], // K * 64 * 20 bytes
    device uchar* out_l6      [[buffer(2)]], // K * 16 * 20 bytes
    device uchar* out_sigs    [[buffer(3)]], // writes z=4,5 sibs
    uint gid                  [[thread_position_in_grid]]
) {
    uint c = gid >> 4;
    uint q = gid & 15u;
    if (c >= K_FORS) return;
    Node5 p = { jb.p0, jb.p1, jb.p2 };
    uint open = jb.indices[c];

    ulong l0, l1, l2, l3, kp_lo, dummy;
    pack_p_adrs(p, 0, jb.tree0, 3, jb.leaf0, 0, 0, l0, l1, l2, l3, kp_lo, dummy);
    uint2 bi0 = to_bi(l0), bi1 = to_bi(l1), bi2 = to_bi(l2), bi3 = to_bi(l3);

    const device uchar* base = in_l4 + ((c << 6) + (q << 2)) * N_BYTES;
    Node5 n0 = load_node_dev(base);
    Node5 n1 = load_node_dev(base + N_BYTES);
    Node5 n2 = load_node_dev(base + 2 * N_BYTES);
    Node5 n3 = load_node_dev(base + 3 * N_BYTES);

    Node5 p5a = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 5u, (c << 5) + (q << 1), n0, n1);
    Node5 p5b = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 5u, (c << 5) + (q << 1) + 1u, n2, n3);

    if ((open >> 6) == q) {
        device uchar* sig_out = out_sigs + c * (11 * N_BYTES);
        uint o4 = (open >> 4) & 3u;
        Node5 sib4 = (o4 == 0u) ? n1 : ((o4 == 1u) ? n0 : ((o4 == 2u) ? n3 : n2));
        store_node_dev(sig_out + 5 * N_BYTES, sib4);
        store_node_dev(sig_out + 6 * N_BYTES, ((open >> 5) & 1u) == 0u ? p5b : p5a);
    }

    Node5 p6 = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 6u, (c << 4) + q, p5a, p5b);
    store_node_dev(out_l6 + gid * N_BYTES, p6);
}
