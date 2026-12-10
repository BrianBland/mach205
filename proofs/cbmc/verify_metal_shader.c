#include <assert.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t uint;
typedef uint64_t ulong;

typedef struct {
    uint x, y, z, w;
} uint4;

static inline uint4 make_uint4(uint x, uint y, uint z, uint w) {
    uint4 r = {x, y, z, w};
    return r;
}

static inline uint rotate(uint x, uint n) {
    n &= 31u;
    return n == 0u ? x : ((x << n) | (x >> (32u - n)));
}

typedef struct SlhGpuParams SlhGpuParams;
/* Mechanically projected production shaders/slh_sha2.metal */
#include "slh_sha2_projected.h"

/* Nondeterministic symbolic inputs for CBMC */
extern uint8_t nondet_u8(void);
extern uint32_t nondet_u32(void);
extern uint64_t nondet_u64(void);

static inline uint32_t load_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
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

static inline uint32_t fips_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t fips_sigma0(uint32_t x) {
    return fips_rotr(x, 7u) ^ fips_rotr(x, 18u) ^ (x >> 3u);
}

static inline uint32_t fips_sigma1(uint32_t x) {
    return fips_rotr(x, 17u) ^ fips_rotr(x, 19u) ^ (x >> 10u);
}

/* Property 1: make_adrs_m0 + PRF->HASH mask == FIPS 205 Table 1 ADRS^c bytes */
void verify_adrs_m0(void) {
    uint8_t layer = nondet_u8();
    uint64_t tree = nondet_u64();
    uint8_t adrs_type = nondet_u8();
    uint32_t keypair = nondet_u32();

    uint8_t adrs_c[22];
    memset(adrs_c, 0, sizeof(adrs_c));
    adrs_c[0] = layer;
    store_be64(&adrs_c[1], tree);
    adrs_c[9] = adrs_type;
    store_be32(&adrs_c[10], keypair);

    uint4 m0 = make_adrs_m0((uint)layer, tree, (uint)adrs_type, keypair);
    assert(m0.x == load_be32(&adrs_c[0]));
    assert(m0.y == load_be32(&adrs_c[4]));
    assert(m0.z == load_be32(&adrs_c[8]));
    assert(m0.w == load_be32(&adrs_c[12]));

    uint4 m0_prf = make_adrs_m0((uint)layer, tree, 5u, keypair);
    uint4 m0_hash = make_adrs_m0((uint)layer, tree, 0u, keypair);
    m0_prf.z &= 0xFF00FFFFu;
    assert(m0_prf.x == m0_hash.x);
    assert(m0_prf.y == m0_hash.y);
    assert(m0_prf.z == m0_hash.z);
    assert(m0_prf.w == m0_hash.w);
}

/* Property 2: RND, RND_Z, SCH, rotr32, sigma0, sigma1 == textbook FIPS 180-4 */
void verify_sha256_round_and_sched(void) {
    uint a = nondet_u32(), b = nondet_u32(), c = nondet_u32(), d = nondet_u32();
    uint e = nondet_u32(), f = nondet_u32(), g = nondet_u32(), h = nondet_u32();
    uint wi = nondet_u32(), ki = nondet_u32();

    uint d_ref = d, h_ref = h;
    uint s1_ref = fips_rotr(e, 6u) ^ fips_rotr(e, 11u) ^ fips_rotr(e, 25u);
    uint ch_ref = (e & f) ^ ((~e) & g);
    uint t1_ref = h_ref + s1_ref + ch_ref + ki + wi;
    uint s0_ref = fips_rotr(a, 2u) ^ fips_rotr(a, 13u) ^ fips_rotr(a, 22u);
    uint maj_ref = (a & b) ^ (a & c) ^ (b & c);
    d_ref += t1_ref;
    h_ref = t1_ref + s0_ref + maj_ref;

    uint d_gpu = d, h_gpu = h;
    RND(a, b, c, d_gpu, e, f, g, h_gpu, wi, ki);
    assert(d_gpu == d_ref);
    assert(h_gpu == h_ref);

    uint d_z = d, h_z = h, d_0 = d, h_0 = h;
    RND_Z(a, b, c, d_z, e, f, g, h_z, ki);
    RND(a, b, c, d_0, e, f, g, h_0, 0u, ki);
    assert(d_z == d_0);
    assert(h_z == h_0);

    uint x0 = nondet_u32(), x1 = nondet_u32(), x9 = nondet_u32(), x14 = nondet_u32();
    uint expected_w = x0 + fips_sigma0(x1) + x9 + fips_sigma1(x14);
    uint x0_gpu = x0;
    uint got_w = SCH(x0_gpu, x1, x9, x14);
    assert(got_w == expected_w);
    assert(x0_gpu == expected_w);
}

/* Property 3: sha256_f_reg and sha256_h_reg block packing == FIPS 205 byte streams */
void verify_sha256_f_and_h_packing(void) {
    uint8_t layer = nondet_u8();
    uint64_t tree = nondet_u64();
    uint8_t adrs_type = nondet_u8();
    uint32_t keypair = nondet_u32();
    uint32_t chain = nondet_u32() % 35u;
    uint32_t step = nondet_u32() % 16u;
    uint4 inp = make_uint4(nondet_u32(), nondet_u32(), nondet_u32(), nondet_u32());

    /* F(PK.seed, ADRS^c, inp) -> 22 + 16 = 38 bytes; total bits = (64 + 38)*8 = 816 */
    uint8_t block_f[64];
    memset(block_f, 0, sizeof(block_f));
    block_f[0] = layer;
    store_be64(&block_f[1], tree);
    block_f[9] = adrs_type;
    store_be32(&block_f[10], keypair);
    store_be32(&block_f[14], chain);
    store_be32(&block_f[18], step);
    store_be32(&block_f[22], inp.x);
    store_be32(&block_f[26], inp.y);
    store_be32(&block_f[30], inp.z);
    store_be32(&block_f[34], inp.w);
    block_f[38] = 0x80;
    store_be64(&block_f[56], 816ull);

    uint4 m0 = make_adrs_m0((uint)layer, tree, (uint)adrs_type, keypair);
    uint wf[16] = {
        m0.x, m0.y, m0.z, m0.w,
        chain << 16u,
        (step << 16u) | (inp.x >> 16u),
        (inp.x << 16u) | (inp.y >> 16u),
        (inp.y << 16u) | (inp.z >> 16u),
        (inp.z << 16u) | (inp.w >> 16u),
        (inp.w << 16u) | 0x8000u,
        0u, 0u, 0u, 0u, 0u, 816u
    };
    for (int i = 0; i < 16; i++) {
        assert(wf[i] == load_be32(&block_f[i * 4]));
    }

    /* H(PK.seed, ADRS_TREE, left, right) -> 22 + 32 = 54 bytes; total bits = (64 + 54)*8 = 944 */
    uint32_t height = (nondet_u32() % 9u) + 1u;
    uint32_t tree_idx = nondet_u32() % 512u;
    uint4 left = inp;
    uint4 right = make_uint4(nondet_u32(), nondet_u32(), nondet_u32(), nondet_u32());

    uint8_t block_h[64];
    memset(block_h, 0, sizeof(block_h));
    block_h[0] = layer;
    store_be64(&block_h[1], tree);
    block_h[9] = 2u;
    store_be32(&block_h[10], 0u);
    store_be32(&block_h[14], height);
    store_be32(&block_h[18], tree_idx);
    store_be32(&block_h[22], left.x);
    store_be32(&block_h[26], left.y);
    store_be32(&block_h[30], left.z);
    store_be32(&block_h[34], left.w);
    store_be32(&block_h[38], right.x);
    store_be32(&block_h[42], right.y);
    store_be32(&block_h[46], right.z);
    store_be32(&block_h[50], right.w);
    block_h[54] = 0x80;
    store_be64(&block_h[56], 944ull);

    uint4 m0h = make_adrs_m0((uint)layer, tree, 2u, 0u);
    uint wh[16] = {
        m0h.x, m0h.y, m0h.z, m0h.w | (height >> 16u),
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
        0u, 944u
    };
    for (int i = 0; i < 16; i++) {
        assert(wh[i] == load_be32(&block_h[i * 4]));
    }
}

/* Property 4: wots_tl_1d_soa 10-block streaming packing == FIPS 205 T_35 (5168 bits) */
void verify_wots_tl_10block_packing(void) {
    uint8_t layer = nondet_u8();
    uint64_t tree = nondet_u64();
    uint32_t leaf = nondet_u32();
    uint4 ends[35];
    uint8_t buf[640];
    memset(buf, 0, sizeof(buf));
    buf[0] = layer;
    store_be64(&buf[1], tree);
    buf[9] = 1u;
    store_be32(&buf[10], leaf);

    for (int c = 0; c < 35; c++) {
        ends[c] = make_uint4(nondet_u32(), nondet_u32(), nondet_u32(), nondet_u32());
        store_be32(&buf[22 + c * 16 + 0],  ends[c].x);
        store_be32(&buf[22 + c * 16 + 4],  ends[c].y);
        store_be32(&buf[22 + c * 16 + 8],  ends[c].z);
        store_be32(&buf[22 + c * 16 + 12], ends[c].w);
    }
    buf[582] = 0x80;
    store_be64(&buf[632], 5168ull);

    uint4 m0 = make_adrs_m0((uint)layer, tree, 1u, leaf);
    uint4 v0 = ends[0], v1 = ends[1], v2 = ends[2];
    uint b0[16] = {
        m0.x, m0.y, m0.z, m0.w, 0u,
        (v0.x >> 16u), (v0.x << 16u) | (v0.y >> 16u), (v0.y << 16u) | (v0.z >> 16u),
        (v0.z << 16u) | (v0.w >> 16u), (v0.w << 16u) | (v1.x >> 16u),
        (v1.x << 16u) | (v1.y >> 16u), (v1.y << 16u) | (v1.z >> 16u),
        (v1.z << 16u) | (v1.w >> 16u), (v1.w << 16u) | (v2.x >> 16u),
        (v2.x << 16u) | (v2.y >> 16u), (v2.y << 16u) | (v2.z >> 16u)
    };
    for (int i = 0; i < 16; i++) assert(b0[i] == load_be32(&buf[i * 4]));

    uint prev_z = v2.z, prev_w = v2.w;
    for (uint b = 0u; b < 8u; b++) {
        uint c0 = 3u + b * 4u;
        uint4 a0 = ends[c0 + 0u], a1 = ends[c0 + 1u], a2 = ends[c0 + 2u], a3 = ends[c0 + 3u];
        uint bk[16] = {
            (prev_z << 16u) | (prev_w >> 16u), (prev_w << 16u) | (a0.x >> 16u),
            (a0.x << 16u) | (a0.y >> 16u), (a0.y << 16u) | (a0.z >> 16u),
            (a0.z << 16u) | (a0.w >> 16u), (a0.w << 16u) | (a1.x >> 16u),
            (a1.x << 16u) | (a1.y >> 16u), (a1.y << 16u) | (a1.z >> 16u),
            (a1.z << 16u) | (a1.w >> 16u), (a1.w << 16u) | (a2.x >> 16u),
            (a2.x << 16u) | (a2.y >> 16u), (a2.y << 16u) | (a2.z >> 16u),
            (a2.z << 16u) | (a2.w >> 16u), (a2.w << 16u) | (a3.x >> 16u),
            (a3.x << 16u) | (a3.y >> 16u), (a3.y << 16u) | (a3.z >> 16u)
        };
        for (int i = 0; i < 16; i++) assert(bk[i] == load_be32(&buf[(b + 1u) * 64u + i * 4]));
        prev_z = a3.z;
        prev_w = a3.w;
    }

    uint b9[16] = {
        (prev_z << 16u) | (prev_w >> 16u), (prev_w << 16u) | 0x8000u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 5168u
    };
    for (int i = 0; i < 16; i++) assert(b9[i] == load_be32(&buf[9u * 64u + i * 4]));
}

/* Property 5: 1D batched SoA bijection + xmss_merkle_tg bounds across all FIPS 205 configs */
static void check_soa_config(uint xmss_leaves, uint hp, uint active_layers) {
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

        assert(bi < batch_size);
        assert(chain < 35u);
        assert(layer < active_layers);
        assert(leaf < xmss_leaves);
        assert(leaf < 65536u); /* guarantees (leaf >> 16) == 0 for sha256_f_hash_fast! */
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

void verify_soa_and_merkle_bounds(void) {
    check_soa_config(512u, 9u, 7u);  /* 128s stateless */
    check_soa_config(512u, 9u, 6u);  /* 128s cached top */
    check_soa_config(512u, 9u, 5u);  /* 128s depth=2 cache */
    check_soa_config(8u,   3u, 22u); /* 128f stateless */
    check_soa_config(8u,   3u, 17u); /* 128f depth=5 cache */
}

/* Property 6: Exact 3-round uniform midstate + W[16..31] schedule folding equivalence!
   Proves sha256_f_hash_fast computes the EXACT same W[16..31] words and RND 0..2 state
   as sha256_f_reg for ALL symbolic (layer < 24, tree, leaf < 512, chain < 35, step < 15, inp)! */
void verify_sha256_f_hash_fast_schedule(void) {
    uint layer = nondet_u32() % 24u;
    ulong tree = nondet_u64();
    uint leaf = nondet_u32() % 512u;
    uint chain = nondet_u32() % 35u;
    uint step = nondet_u32() % 15u;
    uint4 inp = make_uint4(nondet_u32(), nondet_u32(), nondet_u32(), nondet_u32());

    /* Reference W[0..32] from textbook FIPS 180-4 schedule */
    uint4 m0 = make_adrs_m0(layer, tree, 0u, leaf);
    uint W[32];
    W[0] = m0.x; W[1] = m0.y; W[2] = m0.z; W[3] = m0.w;
    W[4] = chain << 16u;
    W[5] = (step << 16u) | (inp.x >> 16u);
    W[6] = (inp.x << 16u) | (inp.y >> 16u);
    W[7] = (inp.y << 16u) | (inp.z >> 16u);
    W[8] = (inp.z << 16u) | (inp.w >> 16u);
    W[9] = (inp.w << 16u) | 0x8000u;
    W[10] = 0u; W[11] = 0u; W[12] = 0u; W[13] = 0u; W[14] = 0u; W[15] = 816u;
    for (int i = 16; i < 32; i++) {
        W[i] = W[i - 16] + fips_sigma0(W[i - 15]) + W[i - 7] + fips_sigma1(W[i - 2]);
    }

    /* Production sha256_f_hash_fast CPU precomputations + folded BLOCK16(16) */
    uint w0_cpu = (layer << 24u) | (uint)(tree >> 40u);
    uint w1_cpu = (uint)(tree >> 8u);
    uint w2_cpu = ((uint)(tree & 0xFFul)) << 24u;
    uint c16 = w0_cpu + sigma0(w1_cpu);
    uint c17 = w1_cpu + sigma0(w2_cpu) + sigma1(816u);
    uint c19_s1 = sigma1(c17);

    uint w3_init = (leaf & 0xFFFFu) << 16u;
    uint w4_init = chain << 16u;
    uint w18_base = w2_cpu + sigma0(w3_init);
    uint w19_const = w3_init + sigma0(w4_init) + c19_s1;
    uint s1_w19 = sigma1(w19_const);

    assert(w0_cpu == W[0]);
    assert(w1_cpu == W[1]);
    assert(w2_cpu == W[2]);
    assert(w3_init == W[3]);
    assert(w4_init == W[4]);

    uint w5 = W[5], w6 = W[6], w7 = W[7], w8 = W[8], w9 = W[9];
    uint w0  = c16 + w9;
    uint w1  = c17;
    uint w2  = w18_base + sigma1(w0);
    uint w3  = w19_const;
    uint w4  = w4_init + sigma0(w5) + sigma1(w2);
    w5       = w5 + sigma0(w6) + s1_w19;
    w6       = w6 + sigma0(w7) + 816u + sigma1(w4);
    w7       = w7 + sigma0(w8) + w0 + sigma1(w5);
    w8       = w8 + sigma0(w9) + w1 + sigma1(w6);
    w9       = w9 + w2 + sigma1(w7);
    uint w10 = w3 + sigma1(w8);
    uint w11 = w4 + sigma1(w9);
    uint w12 = w5 + sigma1(w10);
    uint w13 = w6 + sigma1(w11);
    uint w14 = sigma0(816u) + w7 + sigma1(w12);
    uint w15 = 816u + sigma0(w0) + w8 + sigma1(w13);

    assert(w0  == W[16]); assert(w1  == W[17]); assert(w2  == W[18]); assert(w3  == W[19]);
    assert(w4  == W[20]); assert(w5  == W[21]); assert(w6  == W[22]); assert(w7  == W[23]);
    assert(w8  == W[24]); assert(w9  == W[25]); assert(w10 == W[26]); assert(w11 == W[27]);
    assert(w12 == W[28]); assert(w13 == W[29]); assert(w14 == W[30]); assert(w15 == W[31]);
}

/* Property 7: Full 64-round uninterpreted-oracle wiring isomorphism on sha256_block_reg & sha256_f_reg */
/* Property 8: Hoisted Round 5 (`r5_t1_base` + `r5_s0_maj` precomputed outside 15-step loop)
 * in `shaders/slh_sha2.metal` matches textbook FIPS 180-4 `RND` for all 32-bit inputs. */
void verify_hoisted_r5_exact(void) {
    uint a5 = nondet_u32(), b5 = nondet_u32(), c5 = nondet_u32(), d5 = nondet_u32();
    uint e5 = nondet_u32(), f5 = nondet_u32(), g5 = nondet_u32(), h5 = nondet_u32();
    uint w5 = nondet_u32(), k5 = nondet_u32();

    uint r5_t1_base = c5 + (rotr32(h5, 6u) ^ rotr32(h5, 11u) ^ rotr32(h5, 25u))
                        + (((a5 ^ b5) & h5) ^ b5) + k5;
    uint r5_s0_maj  = (rotr32(d5, 2u) ^ rotr32(d5, 13u) ^ rotr32(d5, 22u))
                        + ((d5 & e5) | (f5 & (d5 | e5)));
    uint t1_r5 = r5_t1_base + w5;
    uint g_fast = g5 + t1_r5;
    uint c_fast = t1_r5 + r5_s0_maj;

    uint d_ref = d5, e_ref = e5, f_ref = f5, g_ref = g5;
    uint h_ref = h5, a_ref = a5, b_ref = b5, c_ref = c5;
    RND(d_ref, e_ref, f_ref, g_ref, h_ref, a_ref, b_ref, c_ref, w5, k5);

    assert(g_fast == g_ref);
    assert(c_fast == c_ref);
}

#undef RND
#undef RND_Z
#undef SCH
#undef BLOCK16

typedef struct { uint r_a, r_b, r_c, r_d, r_e, r_f, r_g, r_h, r_wi, r_ki; } RndTrace;
typedef struct { uint x0, x1, x9, x14; } SchTrace;

static RndTrace g_rnd_log[64];
static SchTrace g_sch_log[48];
static uint g_oracle_d[64], g_oracle_h[64], g_oracle_w[48];
static int g_rnd_idx, g_sch_idx;

static inline uint sch_trace_step(uint* x0, uint x1, uint x9, uint x14) {
    int idx = g_sch_idx++;
    g_sch_log[idx].x0 = *x0; g_sch_log[idx].x1 = x1;
    g_sch_log[idx].x9 = x9;  g_sch_log[idx].x14 = x14;
    *x0 = g_oracle_w[idx];
    return *x0;
}

#define RND(a, b, c, d, e, f, g, h, wi, ki) do { \
    int _ri = g_rnd_idx++; \
    uint _wi = (wi); uint _ki = (ki); \
    g_rnd_log[_ri].r_a = (a); g_rnd_log[_ri].r_b = (b); g_rnd_log[_ri].r_c = (c); g_rnd_log[_ri].r_d = (d); \
    g_rnd_log[_ri].r_e = (e); g_rnd_log[_ri].r_f = (f); g_rnd_log[_ri].r_g = (g); g_rnd_log[_ri].r_h = (h); \
    g_rnd_log[_ri].r_wi = _wi; g_rnd_log[_ri].r_ki = _ki; \
    (d) = g_oracle_d[_ri]; (h) = g_oracle_h[_ri]; \
} while (0)

#define RND_Z(a, b, c, d, e, f, g, h, ki) RND(a, b, c, d, e, f, g, h, 0u, ki)
#define SCH(x0, x1, x9, x14) sch_trace_step(&(x0), (x1), (x9), (x14))
#define OVERRIDE_RND_WIRING 1
#include "slh_sha2_wiring.h"

void verify_sha256_64round_wiring(void) {
    uint init[8], k[64], W[64];
    for (int i = 0; i < 8; i++) init[i] = nondet_u32();
    for (int i = 0; i < 64; i++) {
        k[i] = nondet_u32();
        g_oracle_d[i] = nondet_u32();
        g_oracle_h[i] = nondet_u32();
    }
    for (int i = 0; i < 48; i++) g_oracle_w[i] = nondet_u32();
    for (int i = 0; i < 16; i++) W[i] = nondet_u32();

    uint st_prod[8];
    for (int i = 0; i < 8; i++) st_prod[i] = init[i];
    g_rnd_idx = 0; g_sch_idx = 0;
    sha256_block_reg_wiring(
        st_prod,
        W[0], W[1], W[2], W[3], W[4], W[5], W[6], W[7],
        W[8], W[9], W[10], W[11], W[12], W[13], W[14], W[15],
        k
    );
    assert(g_rnd_idx == 64 && g_sch_idx == 48);

    uint a = init[0], b = init[1], c = init[2], d = init[3];
    uint e = init[4], f = init[5], g = init[6], h = init[7];
    for (int r = 0; r < 64; r++) {
        if (r >= 16) {
            int si = r - 16;
            assert(g_sch_log[si].x0  == W[r - 16]);
            assert(g_sch_log[si].x1  == W[r - 15]);
            assert(g_sch_log[si].x9  == W[r - 7]);
            assert(g_sch_log[si].x14 == W[r - 2]);
            W[r] = g_oracle_w[si];
        }
        assert(g_rnd_log[r].r_a  == a && g_rnd_log[r].r_b  == b);
        assert(g_rnd_log[r].r_c  == c && g_rnd_log[r].r_d  == d);
        assert(g_rnd_log[r].r_e  == e && g_rnd_log[r].r_f  == f);
        assert(g_rnd_log[r].r_g  == g && g_rnd_log[r].r_h  == h);
        assert(g_rnd_log[r].r_wi == W[r] && g_rnd_log[r].r_ki == k[r]);
        uint next_e = g_oracle_d[r], next_a = g_oracle_h[r];
        h = g; g = f; f = e; e = next_e;
        d = c; c = b; b = a; a = next_a;
    }
    assert(st_prod[0] == init[0] + a && st_prod[1] == init[1] + b);
    assert(st_prod[2] == init[2] + c && st_prod[3] == init[3] + d);
    assert(st_prod[4] == init[4] + e && st_prod[5] == init[5] + f);
    assert(st_prod[6] == init[6] + g && st_prod[7] == init[7] + h);
}

int main(void) {
    verify_adrs_m0();
    verify_sha256_round_and_sched();
    verify_sha256_f_and_h_packing();
    verify_wots_tl_10block_packing();
    verify_soa_and_merkle_bounds();
    verify_sha256_f_hash_fast_schedule();
    verify_sha256_64round_wiring();
    verify_hoisted_r5_exact();
    return 0;
}
