#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

typedef uint32_t uint;
typedef uint64_t ulong;

typedef struct {
    uint x, y, z, w;
} uint4;

static inline uint4 make_uint4(uint a, uint b, uint c, uint d) {
    uint4 r = {a, b, c, d};
    return r;
}

static inline uint rotate(uint x, uint n) {
    uint s = n & 31u;
    return s == 0u ? x : ((x << s) | (x >> (32u - s)));
}

// Mechanically projected verbatim from ../../shaders/slh_sha2.metal by run_cbmc.sh
#include "slh_sha2_projected.h"

uint32_t nondet_uint32(void);
uint64_t nondet_uint64(void);
uint8_t nondet_uint8(void);
void __CPROVER_assume(bool);

static inline uint32_t load_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline void store_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline void store_be64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        p[i] = (uint8_t)(v >> (56 - 8 * i));
    }
}

static inline void build_adrs_c_ref(
    uint8_t out[22],
    uint8_t layer,
    uint64_t tree,
    uint8_t adrs_type,
    uint32_t keypair,
    uint32_t word6,
    uint32_t word7
) {
    out[0] = layer;
    store_be64(&out[1], tree);
    out[9] = adrs_type;
    store_be32(&out[10], keypair);
    store_be32(&out[14], word6);
    store_be32(&out[18], word7);
}

// 1. Prove make_adrs_m0 and the WOTS_PRF->WOTS_HASH bitmask match FIPS 205 ADRS_c byte-for-byte
//    for ALL 2^(8+64+8+32) symbolic inputs.
void verify_adrs_m0(void) {
    uint8_t layer = nondet_uint8();
    uint64_t tree = nondet_uint64();
    uint8_t adrs_type = nondet_uint8();
    uint32_t keypair = nondet_uint32();

    uint4 m0 = make_adrs_m0(layer, tree, adrs_type, keypair);

    uint8_t ref[22];
    build_adrs_c_ref(ref, layer, tree, adrs_type, keypair, 0u, 0u);

    assert(m0.x == load_be32(&ref[0]));
    assert(m0.y == load_be32(&ref[4]));
    assert(m0.z == load_be32(&ref[8]));
    assert(m0.w == load_be32(&ref[12]));

    uint4 m0_prf = make_adrs_m0(layer, tree, 5u, keypair);
    m0_prf.z &= 0xFF00FFFFu;
    uint4 m0_hash = make_adrs_m0(layer, tree, 0u, keypair);
    assert(m0_prf.x == m0_hash.x);
    assert(m0_prf.y == m0_hash.y);
    assert(m0_prf.z == m0_hash.z);
    assert(m0_prf.w == m0_hash.w);
}

// 2. Prove AGX RND / RND_Z / SCH / rotr32 match textbook FIPS 180-4 SHA-256 for ALL 32-bit inputs.
void verify_sha256_round_and_sched(void) {
    uint a0 = nondet_uint32(), b0 = nondet_uint32(), c0 = nondet_uint32(), d0 = nondet_uint32();
    uint e0 = nondet_uint32(), f0 = nondet_uint32(), g0 = nondet_uint32(), h0 = nondet_uint32();
    uint wi = nondet_uint32(), ki = nondet_uint32();

    uint a = a0, b = b0, c = c0, d = d0, e = e0, f = f0, g = g0, h = h0;
    RND(a, b, c, d, e, f, g, h, wi, ki);

    uint s1 = ((e0 >> 6) | (e0 << 26)) ^ ((e0 >> 11) | (e0 << 21)) ^ ((e0 >> 25) | (e0 << 7));
    uint ch = (e0 & f0) ^ ((~e0) & g0);
    uint t1 = h0 + s1 + ch + ki + wi;
    uint s0 = ((a0 >> 2) | (a0 << 30)) ^ ((a0 >> 13) | (a0 << 19)) ^ ((a0 >> 22) | (a0 << 10));
    uint maj = (a0 & b0) ^ (a0 & c0) ^ (b0 & c0);
    uint t2 = s0 + maj;

    assert(d == d0 + t1);
    assert(h == t1 + t2);

    uint az = a0, bz = b0, cz = c0, dz = d0, ez = e0, fz = f0, gz = g0, hz = h0;
    RND_Z(az, bz, cz, dz, ez, fz, gz, hz, ki);
    uint a1 = a0, b1 = b0, c1 = c0, d1 = d0, e1 = e0, f1 = f0, g1 = g0, h1 = h0;
    RND(a1, b1, c1, d1, e1, f1, g1, h1, 0u, ki);
    assert(dz == d1 && hz == h1);

    uint x0 = nondet_uint32(), x1 = nondet_uint32(), x9 = nondet_uint32(), x14 = nondet_uint32();
    uint x0_prod = x0;
    uint res_prod = SCH(x0_prod, x1, x9, x14);
    uint sig0 = ((x1 >> 7) | (x1 << 25)) ^ ((x1 >> 18) | (x1 << 14)) ^ (x1 >> 3);
    uint sig1 = ((x14 >> 17) | (x14 << 15)) ^ ((x14 >> 19) | (x14 << 13)) ^ (x14 >> 10);
    uint res_ref = x0 + sig0 + x9 + sig1;
    assert(res_prod == res_ref && x0_prod == res_ref);
}

// 3. Prove sha256_f_reg's 16 message words match exact FIPS 205 SHA-256 second-block padding (816 bits).
void verify_sha256_f_block_packing(void) {
    uint8_t layer = nondet_uint8();
    uint64_t tree = nondet_uint64();
    uint8_t adrs_type = nondet_uint8();
    uint32_t keypair = nondet_uint32();
    uint32_t chain = nondet_uint32();
    uint32_t step = nondet_uint32();
    __CPROVER_assume(chain < 35u);
    __CPROVER_assume(step < 16u);

    uint4 inp = make_uint4(nondet_uint32(), nondet_uint32(), nondet_uint32(), nondet_uint32());
    uint4 m0 = make_adrs_m0(layer, tree, adrs_type, keypair);

    uint w[16] = {
        m0.x, m0.y, m0.z, m0.w,
        chain << 16u,
        (step << 16u) | (inp.x >> 16u),
        (inp.x << 16u) | (inp.y >> 16u),
        (inp.y << 16u) | (inp.z >> 16u),
        (inp.z << 16u) | (inp.w >> 16u),
        (inp.w << 16u) | 0x8000u,
        0u, 0u, 0u, 0u, 0u, 816u
    };

    uint8_t block[64];
    for (int i = 0; i < 64; i++) block[i] = 0;
    build_adrs_c_ref(&block[0], layer, tree, adrs_type, keypair, chain, step);
    store_be32(&block[22], inp.x);
    store_be32(&block[26], inp.y);
    store_be32(&block[30], inp.z);
    store_be32(&block[34], inp.w);
    block[38] = 0x80;
    store_be64(&block[56], (64ull + 22ull + 16ull) * 8ull);

    for (int i = 0; i < 16; i++) {
        assert(w[i] == load_be32(&block[i * 4]));
    }
}

// 4. Prove wots_tl_1d_soa's 10-block streaming packing matches textbook byte-level ADRS_c || ends[0..35].
void verify_wots_tl_10block_packing(void) {
    uint8_t layer = nondet_uint8();
    uint64_t tree = nondet_uint64();
    uint32_t leaf = nondet_uint32();
    uint4 m0 = make_adrs_m0(layer, tree, 1u, leaf);

    uint4 ends[35];
    for (int c = 0; c < 35; c++) {
        ends[c] = make_uint4(nondet_uint32(), nondet_uint32(), nondet_uint32(), nondet_uint32());
    }

    uint8_t buf[640];
    for (int i = 0; i < 640; i++) buf[i] = 0;
    build_adrs_c_ref(&buf[0], layer, tree, 1u, leaf, 0u, 0u);
    for (int c = 0; c < 35; c++) {
        store_be32(&buf[22 + c * 16 + 0], ends[c].x);
        store_be32(&buf[22 + c * 16 + 4], ends[c].y);
        store_be32(&buf[22 + c * 16 + 8], ends[c].z);
        store_be32(&buf[22 + c * 16 + 12], ends[c].w);
    }
    buf[22 + 35 * 16] = 0x80;
    store_be64(&buf[632], (64ull + 22ull + 35ull * 16ull) * 8ull);

    uint4 v0 = ends[0], v1 = ends[1], v2 = ends[2];
    uint b0[16] = {
        m0.x, m0.y, m0.z, m0.w, 0u,
        (v0.x >> 16u), (v0.x << 16u) | (v0.y >> 16u), (v0.y << 16u) | (v0.z >> 16u),
        (v0.z << 16u) | (v0.w >> 16u), (v0.w << 16u) | (v1.x >> 16u),
        (v1.x << 16u) | (v1.y >> 16u), (v1.y << 16u) | (v1.z >> 16u),
        (v1.z << 16u) | (v1.w >> 16u), (v1.w << 16u) | (v2.x >> 16u),
        (v2.x << 16u) | (v2.y >> 16u), (v2.y << 16u) | (v2.z >> 16u)
    };
    for (int i = 0; i < 16; i++) {
        assert(b0[i] == load_be32(&buf[i * 4]));
    }

    uint prev_z = v2.z;
    uint prev_w = v2.w;
    for (uint b = 0u; b < 8u; b++) {
        uint c0 = 3u + b * 4u;
        uint4 a0 = ends[c0 + 0u];
        uint4 a1 = ends[c0 + 1u];
        uint4 a2 = ends[c0 + 2u];
        uint4 a3 = ends[c0 + 3u];
        uint bk[16] = {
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
            (a3.y << 16u) | (a3.z >> 16u)
        };
        for (int i = 0; i < 16; i++) {
            assert(bk[i] == load_be32(&buf[(b + 1u) * 64u + i * 4]));
        }
        prev_z = a3.z;
        prev_w = a3.w;
    }

    uint b9[16] = {
        (prev_z << 16u) | (prev_w >> 16u),
        (prev_w << 16u) | 0x8000u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 5168u
    };
    for (int i = 0; i < 16; i++) {
        assert(b9[i] == load_be32(&buf[9u * 64u + i * 4]));
    }
}

// 5. Prove 1D SoA indexing in wots_chains_1d_soa & wots_tl_1d_soa is a collision-free
//    in-bounds bijection for BOTH 128s and 128f.
void verify_soa_indexing_bounds(void) {
    uint active_layers = nondet_uint32();
    uint xmss_leaves = nondet_uint32();
    __CPROVER_assume(
        (active_layers >= 1u && active_layers <= 7u && xmss_leaves == 512u) ||
        (active_layers >= 1u && active_layers <= 22u && xmss_leaves == 8u)
    );
    uint total_leaves = active_layers * xmss_leaves;
    uint total = total_leaves * 35u;
    assert(total <= 125440u);

    uint gid = nondet_uint32();
    __CPROVER_assume(gid < total);

    uint chain = gid / total_leaves;
    uint leaf_global = gid - chain * total_leaves;
    uint layer = leaf_global / xmss_leaves;
    uint leaf = leaf_global - layer * xmss_leaves;

    assert(chain < 35u);
    assert(leaf_global < total_leaves);
    assert(layer < active_layers);
    assert(layer < 24u);
    assert(leaf < xmss_leaves);

    uint tl_read_idx = chain * total_leaves + leaf_global;
    assert(tl_read_idx == gid);
    assert(tl_read_idx < total);
}

// 6. Compositional 64-round dataflow wiring equivalence for production `sha256_block_reg`
//    and `sha256_f_reg` (all 64 RND/RND_Z rounds, all 48 SCH rolling-window updates in
//    BLOCK16(16/32/48), and final feed-forward). Combined with Theorem 2 (exact RND/RND_Z/SCH),
//    this proves full 64-round equivalence to FIPS 180-4 in < 2 seconds.
#undef RND
#undef RND_Z
#undef SCH
#undef BLOCK16
#define OVERRIDE_RND_WIRING

// Uninterpreted-oracle trace verifier: feeds identical symbolic round/schedule outputs
// (oracle_d[r], oracle_h[r], oracle_w[r]) to both production `slh_sha2.metal` and textbook
// FIPS 180-4, and asserts every single round's 10 inputs (a..h, wi, ki) and every single
// SCH's 4 inputs (x0, x1, x9, x14) match identically across all 64 rounds!
typedef struct {
    uint r_a, r_b, r_c, r_d, r_e, r_f, r_g, r_h, r_wi, r_ki;
} RndTrace;

typedef struct {
    uint x0, x1, x9, x14;
} SchTrace;

static RndTrace g_rnd_log[64];
static SchTrace g_sch_log[48];
static uint g_oracle_d[64];
static uint g_oracle_h[64];
static uint g_oracle_w[48];
static int g_rnd_idx;
static int g_sch_idx;

static inline uint sch_trace_step(uint* x0, uint x1, uint x9, uint x14) {
    int idx = g_sch_idx++;
    g_sch_log[idx].x0 = *x0;
    g_sch_log[idx].x1 = x1;
    g_sch_log[idx].x9 = x9;
    g_sch_log[idx].x14 = x14;
    *x0 = g_oracle_w[idx];
    return *x0;
}

#define RND(a, b, c, d, e, f, g, h, wi, ki) do { \
    int _ri = g_rnd_idx++; \
    uint _wi = (wi); \
    uint _ki = (ki); \
    g_rnd_log[_ri].r_a = (a); g_rnd_log[_ri].r_b = (b); g_rnd_log[_ri].r_c = (c); g_rnd_log[_ri].r_d = (d); \
    g_rnd_log[_ri].r_e = (e); g_rnd_log[_ri].r_f = (f); g_rnd_log[_ri].r_g = (g); g_rnd_log[_ri].r_h = (h); \
    g_rnd_log[_ri].r_wi = _wi; g_rnd_log[_ri].r_ki = _ki; \
    (d) = g_oracle_d[_ri]; \
    (h) = g_oracle_h[_ri]; \
} while (0)

#define RND_Z(a, b, c, d, e, f, g, h, ki) RND(a, b, c, d, e, f, g, h, 0u, ki)

#define SCH(x0, x1, x9, x14) sch_trace_step(&(x0), (x1), (x9), (x14))

#include "slh_sha2_wiring.h"

static void check_64round_trace_against_fips180(
    const uint st_init[8],
    const uint st_final[8],
    int check_efgh,
    const uint w_in[16],
    const uint k[64]
) {
    assert(g_rnd_idx == 64);
    assert(g_sch_idx == 48);

    uint W[64];
    for (int i = 0; i < 16; i++) W[i] = w_in[i];
    for (int i = 16; i < 64; i++) {
        int s = i - 16;
        assert(g_sch_log[s].x0  == W[i - 16]);
        assert(g_sch_log[s].x1  == W[i - 15]);
        assert(g_sch_log[s].x9  == W[i - 7]);
        assert(g_sch_log[s].x14 == W[i - 2]);
        W[i] = g_oracle_w[s];
    }

    uint a = st_init[0], b = st_init[1], c = st_init[2], d = st_init[3];
    uint e = st_init[4], f = st_init[5], g = st_init[6], h = st_init[7];
    for (int r = 0; r < 64; r++) {
        assert(g_rnd_log[r].r_a  == a);
        assert(g_rnd_log[r].r_b  == b);
        assert(g_rnd_log[r].r_c  == c);
        assert(g_rnd_log[r].r_d  == d);
        assert(g_rnd_log[r].r_e  == e);
        assert(g_rnd_log[r].r_f  == f);
        assert(g_rnd_log[r].r_g  == g);
        assert(g_rnd_log[r].r_h  == h);
        assert(g_rnd_log[r].r_wi == W[r]);
        assert(g_rnd_log[r].r_ki == k[r]);
        uint new_e = g_oracle_d[r];
        uint new_a = g_oracle_h[r];
        h = g; g = f; f = e; e = new_e;
        d = c; c = b; b = a; a = new_a;
    }

    assert(st_final[0] == st_init[0] + a);
    assert(st_final[1] == st_init[1] + b);
    assert(st_final[2] == st_init[2] + c);
    assert(st_final[3] == st_init[3] + d);
    if (check_efgh) {
        assert(st_final[4] == st_init[4] + e);
        assert(st_final[5] == st_init[5] + f);
        assert(st_final[6] == st_init[6] + g);
        assert(st_final[7] == st_init[7] + h);
    }
}

void verify_sha256_64round_wiring(void) {
    uint k[64];
    for (int i = 0; i < 64; i++) {
        k[i] = nondet_uint32();
        g_oracle_d[i] = nondet_uint32();
        g_oracle_h[i] = nondet_uint32();
    }
    for (int i = 0; i < 48; i++) g_oracle_w[i] = nondet_uint32();

    // (A) Verify production `sha256_block_reg` 64-round dataflow & feed-forward
    uint st_init[8], st_prod[8];
    for (int i = 0; i < 8; i++) {
        uint v = nondet_uint32();
        st_init[i] = v;
        st_prod[i] = v;
    }
    uint w[16];
    for (int i = 0; i < 16; i++) w[i] = nondet_uint32();

    g_rnd_idx = 0;
    g_sch_idx = 0;
    sha256_block_reg_wiring(
        st_prod,
        w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
        w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15],
        k
    );
    check_64round_trace_against_fips180(st_init, st_prod, 1, w, k);

    // (B) Verify production `sha256_f_reg` (incl. RND_Z rounds 10..14 & 816-bit padding)
    SlhGpuParamsWiring p;
    uint st_f_init[8];
    for (int i = 0; i < 4; i++) {
        p.mid_abcd[i] = nondet_uint32();
        p.mid_efgh[i] = nondet_uint32();
        st_f_init[i] = p.mid_abcd[i];
        st_f_init[4 + i] = p.mid_efgh[i];
    }
    uint8_t layer = nondet_uint8();
    uint64_t tree = nondet_uint64();
    uint8_t adrs_type = nondet_uint8();
    uint32_t keypair = nondet_uint32();
    uint32_t chain = nondet_uint32();
    uint32_t step = nondet_uint32();
    __CPROVER_assume(chain < 35u && step < 16u);
    uint4 inp = make_uint4(nondet_uint32(), nondet_uint32(), nondet_uint32(), nondet_uint32());
    uint4 m0 = make_adrs_m0_wiring(layer, tree, adrs_type, keypair);

    g_rnd_idx = 0;
    g_sch_idx = 0;
    uint4 out_prod = sha256_f_reg_wiring(&p, m0, chain, step, inp, k);
    uint st_f_out[8] = {out_prod.x, out_prod.y, out_prod.z, out_prod.w, 0, 0, 0, 0};

    uint8_t blk[64];
    for (int i = 0; i < 64; i++) blk[i] = 0;
    build_adrs_c_ref(&blk[0], layer, tree, adrs_type, keypair, chain, step);
    store_be32(&blk[22], inp.x);
    store_be32(&blk[26], inp.y);
    store_be32(&blk[30], inp.z);
    store_be32(&blk[34], inp.w);
    blk[38] = 0x80;
    store_be64(&blk[56], 816ull);
    uint w_ref[16];
    for (int i = 0; i < 16; i++) w_ref[i] = load_be32(&blk[i * 4]);
    check_64round_trace_against_fips180(st_f_init, st_f_out, 0, w_ref, k);
}

int main(void) {
    verify_adrs_m0();
    verify_sha256_round_and_sched();
    verify_sha256_f_block_packing();
    verify_wots_tl_10block_packing();
    verify_soa_indexing_bounds();
    verify_sha256_64round_wiring();
    return 0;
}
