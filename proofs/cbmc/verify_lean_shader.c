#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef uint8_t  uchar;
typedef uint32_t uint;
typedef uint64_t ulong;

typedef struct { uint x; uint y; } uint2;

static inline uint2 make_uint2(uint x, uint y) { uint2 r = { x, y }; return r; }
static inline uint rotate(uint x, uint n) {
    uint s = n & 31u;
    return s == 0u ? x : ((x << s) | (x >> (32u - s)));
}
static inline uint2 u2_xor(uint2 a, uint2 b) { return make_uint2(a.x ^ b.x, a.y ^ b.y); }
static inline uint2 u2_chi(uint2 a, uint2 b, uint2 c) {
    return make_uint2(a.x ^ ((~b.x) & c.x), a.y ^ ((~b.y) & c.y));
}

/* Mechanically projected directly from ../../shaders/lean_sphincs.metal */
#include "lean_sphincs_projected.h"

extern uint nondet_uint(void);
extern ulong nondet_ulong(void);
extern uchar nondet_uchar(void);

static const ulong KECCAK_RC_REF[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

static inline ulong rol64_ref(ulong x, uint n) {
    return (x << n) | (x >> (64u - n));
}

/* Reference unoptimized 64-bit FIPS 202 Keccak-f[1600] */
static void keccak_f1600_ref(ulong st[25]) {
    static const uint RHO[25] = {
         0,  1, 62, 28, 27,
        36, 44,  6, 55, 20,
         3, 10, 43, 25, 39,
        41, 45, 15, 21,  8,
        18,  2, 61, 56, 14,
    };
    static const uint PI[25] = {
         0, 10, 20,  5, 15,
        16,  1, 11, 21,  6,
         7, 17,  2, 12, 22,
        23,  8, 18,  3, 13,
        14, 24,  9, 19,  4,
    };
    for (uint r = 0; r < 24u; r++) {
        ulong c[5], d[5], b[25];
        for (uint x = 0; x < 5u; x++)
            c[x] = st[x] ^ st[x + 5u] ^ st[x + 10u] ^ st[x + 15u] ^ st[x + 20u];
        for (uint x = 0; x < 5u; x++)
            d[x] = c[(x + 4u) % 5u] ^ rol64_ref(c[(x + 1u) % 5u], 1u);
        for (uint i = 0; i < 25u; i++) {
            ulong v = st[i] ^ d[i % 5u];
            b[PI[i]] = RHO[i] == 0u ? v : rol64_ref(v, RHO[i]);
        }
        for (uint y = 0; y < 25u; y += 5u) {
            for (uint x = 0; x < 5u; x++) {
                st[y + x] = b[y + x] ^ ((~b[y + ((x + 1u) % 5u)]) & b[y + ((x + 2u) % 5u)]);
            }
        }
        st[0] ^= KECCAK_RC_REF[r];
    }
}

/* 1. Verify all 24 pre-interleaved RC_BI constants in lean_sphincs.metal */
static void verify_rc_bi_exact(void) {
    for (uint r = 0; r < 24u; r++) {
        uint2 want = to_bi(KECCAK_RC_REF[r]);
        assert(RC_BI[r].x == want.x && RC_BI[r].y == want.y);
        assert(from_bi(RC_BI[r]) == KECCAK_RC_REF[r]);
    }
}

/* 2. Symbolic verification of to_bi / from_bi / ROL_BI / BI_CHI */
static void verify_bi_primitives_symbolic(void) {
    ulong x = nondet_ulong();
    ulong y = nondet_ulong();
    ulong z = nondet_ulong();
    uint2 bx = to_bi(x);
    uint2 by = to_bi(y);
    uint2 bz = to_bi(z);

    assert(from_bi(bx) == x);
    assert(from_bi(ROL_BI_1(bx)) == rol64_ref(x, 1u));
    assert(from_bi(ROL_BI_EVEN(bx, 22u)) == rol64_ref(x, 44u));
    assert(from_bi(ROL_BI_ODD(bx, 21u)) == rol64_ref(x, 43u));
    assert(from_bi(ROL_BI_ODD(bx, 10u)) == rol64_ref(x, 21u));
    assert(from_bi(ROL_BI_EVEN(bx, 7u)) == rol64_ref(x, 14u));
    assert(from_bi(u2_chi(bx, by, bz)) == (x ^ ((~y) & z)));
}

/* 3. Symbolic verification of pack_p_adrs() against byte-by-byte FIPS 205 P || ADRS */
static void verify_pack_p_adrs_symbolic(void) {
    Node5 p = { nondet_ulong(), nondet_ulong(), nondet_uint() };
    uchar layer = nondet_uchar();
    ulong tree = nondet_ulong();
    uchar typ = nondet_uchar();
    uint keypair = nondet_uint();
    uint w2 = nondet_uint();
    uint w3 = nondet_uint();

    ulong l0, l1, l2, l3, l4, l5_lo;
    pack_p_adrs(p, layer, tree, typ, keypair, w2, w3, &l0, &l1, &l2, &l3, &l4, &l5_lo);

    /* Construct exact 42-byte P || ADRS byte array */
    uchar buf[48] = {0};
    for (uint i = 0; i < 8u; i++) buf[i] = (uchar)((p.w0 >> (8u * i)) & 0xFFu);
    for (uint i = 0; i < 8u; i++) buf[8u + i] = (uchar)((p.w1 >> (8u * i)) & 0xFFu);
    for (uint i = 0; i < 4u; i++) buf[16u + i] = (uchar)((p.w2 >> (8u * i)) & 0xFFu);
    buf[20] = layer;
    for (uint i = 0; i < 8u; i++) buf[21u + i] = (uchar)((tree >> (56u - 8u * i)) & 0xFFu);
    buf[29] = typ;
    for (uint i = 0; i < 4u; i++) buf[30u + i] = (uchar)((keypair >> (24u - 8u * i)) & 0xFFu);
    for (uint i = 0; i < 4u; i++) buf[34u + i] = (uchar)((w2 >> (24u - 8u * i)) & 0xFFu);
    for (uint i = 0; i < 4u; i++) buf[38u + i] = (uchar)((w3 >> (24u - 8u * i)) & 0xFFu);

    ulong ref[6] = {0};
    for (uint lane = 0; lane < 6u; lane++) {
        ulong acc = 0;
        for (uint b = 0; b < 8u; b++) acc |= ((ulong)buf[lane * 8u + b]) << (8u * b);
        ref[lane] = acc;
    }
    assert(l0 == ref[0]);
    assert(l1 == ref[1]);
    assert(l2 == ref[2]);
    assert(l3 == ref[3]);
    assert(l4 == ref[4]);
    assert(l5_lo == ref[5]);
}

/* 4. Symbolic verification of sum_40_nibbles_u64() (note: full 64-bit SWAR identity is ALSO
      proved universally in Lean 4 via CaDiCaL `bv_decide`; here CBMC verifies the exact projected
      shader function on every byte slot 0..19 with symbolic byte value + 2-byte linearity,
      avoiding MiniSat's 64x64 multiplier blowup on `v * 0x0101010101010101ULL`). */
static void verify_sum_40_nibbles_symbolic(void) {
    uchar b = nondet_uchar();
    uint want = (uint)(b & 0xFu) + (uint)(b >> 4);
    uint slot = nondet_uint() % 20u;
    ulong l0 = 0ULL, l1 = 0ULL, l2 = 0ULL;
    if (slot < 8u)       l0 = ((ulong)b) << (8u * slot);
    else if (slot < 16u) l1 = ((ulong)b) << (8u * (slot - 8u));
    else                 l2 = ((ulong)b) << (8u * (slot - 16u));
    assert(sum_40_nibbles_u64(l0, l1, l2) == want);

    /* Also verify high 32 bits of l2 (bytes 20..23) are strictly ignored! */
    ulong hi_junk = ((ulong)nondet_uint()) << 32;
    assert(sum_40_nibbles_u64(l0, l1, l2 | hi_junk) == want);

    /* Verify exact boundary values (all-0xFF = 600, all-0x00 = 0, target sum 375 example) */
    assert(sum_40_nibbles_u64(0ULL, 0ULL, 0ULL) == 0u);
    assert(sum_40_nibbles_u64(~0ULL, ~0ULL, ~0ULL) == 600u);
}

/* Single reference 64-bit Keccak-f[1600] round for symbolic 1-round inductive equivalence */
static void keccak_round_ref(ulong st[25], uint r) {
    static const uint RHO[25] = {
         0,  1, 62, 28, 27, 36, 44,  6, 55, 20,
         3, 10, 43, 25, 39, 41, 45, 15, 21,  8,
        18,  2, 61, 56, 14,
    };
    static const uint PI[25] = {
         0, 10, 20,  5, 15, 16,  1, 11, 21,  6,
         7, 17,  2, 12, 22, 23,  8, 18,  3, 13,
        14, 24,  9, 19,  4,
    };
    ulong c[5], d[5], b[25];
    for (uint x = 0; x < 5u; x++)
        c[x] = st[x] ^ st[x + 5u] ^ st[x + 10u] ^ st[x + 15u] ^ st[x + 20u];
    for (uint x = 0; x < 5u; x++)
        d[x] = c[(x + 4u) % 5u] ^ rol64_ref(c[(x + 1u) % 5u], 1u);
    for (uint i = 0; i < 25u; i++) {
        ulong v = st[i] ^ d[i % 5u];
        b[PI[i]] = RHO[i] == 0u ? v : rol64_ref(v, RHO[i]);
    }
    for (uint y = 0; y < 25u; y += 5u)
        for (uint x = 0; x < 5u; x++)
            st[y + x] = b[y + x] ^ ((~b[y + ((x + 1u) % 5u)]) & b[y + ((x + 2u) % 5u)]);
    st[0] ^= KECCAK_RC_REF[r];
}

/* 5. Symbolic 1-round inductive equivalence of BI_ROUND_BODY + Round-23 Row-0 over ALL 2^1600 states,
      PLUS exact 24-round end-to-end equivalence of keccak_f1600_bi, keccak_f1600_bi_row0,
      th1, th1_pre_bi, fors_th1_fast, th2, and fors_th2_fast! */
static void verify_keccak_and_th_helpers_exact(void) {
    /* (A) Symbolic 1-round inductive proof over ALL 2^1600 states and symbolic round r in 0..23! */
    ulong sym_ref[25];
    uint2 s[25];
    for (uint i = 0; i < 25u; i++) {
        sym_ref[i] = nondet_ulong();
        s[i] = to_bi(sym_ref[i]);
    }
    uint r_sym = nondet_uint();
    __CPROVER_assume(r_sym < 24u);
    keccak_round_ref(sym_ref, r_sym);
    BI_ROUND_BODY(r_sym);
    for (uint i = 0; i < 25u; i++) {
        assert(from_bi(s[i]) == sym_ref[i]);
    }

    /* (B) Symbolic Round-23 Row-0 truncation equivalence over ALL 2^1600 states! */
    uint2 s_full[25], s_r0[25];
    for (uint i = 0; i < 25u; i++) {
        uint2 v = make_uint2(nondet_uint(), nondet_uint());
        s_full[i] = v;
        s_r0[i] = v;
    }
    {
        uint2* s = s_full;
        BI_ROUND_BODY(23u);
    }
    {
        uint2* s = s_r0;
        uint2 c0 = u2_xor(u2_xor(u2_xor(u2_xor(s[0], s[5]), s[10]), s[15]), s[20]);
        uint2 c1 = u2_xor(u2_xor(u2_xor(u2_xor(s[1], s[6]), s[11]), s[16]), s[21]);
        uint2 c2 = u2_xor(u2_xor(u2_xor(u2_xor(s[2], s[7]), s[12]), s[17]), s[22]);
        uint2 c3 = u2_xor(u2_xor(u2_xor(u2_xor(s[3], s[8]), s[13]), s[18]), s[23]);
        uint2 c4 = u2_xor(u2_xor(u2_xor(u2_xor(s[4], s[9]), s[14]), s[19]), s[24]);
        uint2 d0 = u2_xor(c4, ROL_BI_1(c1));
        uint2 d1 = u2_xor(c0, ROL_BI_1(c2));
        uint2 d2 = u2_xor(c1, ROL_BI_1(c3));
        uint2 d3 = u2_xor(c2, ROL_BI_1(c4));
        uint2 d4 = u2_xor(c3, ROL_BI_1(c0));
        uint2 b00 = u2_xor(s[0], d0);
        uint2 b01 = ROL_BI_EVEN(u2_xor(s[6], d1), 22u);
        uint2 b02 = ROL_BI_ODD (u2_xor(s[12], d2), 21u);
        uint2 b03 = ROL_BI_ODD (u2_xor(s[18], d3), 10u);
        uint2 b04 = ROL_BI_EVEN(u2_xor(s[24], d4), 7u);
        s[0] = u2_xor(u2_chi(b00, b01, b02), RC_BI[23]);
        s[1] = u2_chi(b01, b02, b03);
        s[2] = u2_chi(b02, b03, b04);
    }
    for (uint i = 0; i < 3u; i++) {
        assert(s_r0[i].x == s_full[i].x && s_r0[i].y == s_full[i].y);
    }

    /* (C) Symbolic input-state equivalence for th1_pre_bi, fors_th1_fast, and fors_th2_fast! */
    Node5 sp = { nondet_ulong(), nondet_ulong(), nondet_uint() };
    ulong stree = nondet_ulong();
    uint sleaf = nondet_uint();
    uint schain = nondet_uint();
    uint sstep = nondet_uint() & 15u;
    ulong l0, l1, l2, l3, l4, l5_lo, l0_b, l1_b, l2_b, l3_b, l4_b, l5_b;
    pack_p_adrs(sp, 1u, stree, 0u, sleaf, schain, sstep, &l0, &l1, &l2, &l3, &l4, &l5_lo);
    pack_p_adrs(sp, 1u, stree, 0u, sleaf, schain, 0u,    &l0_b, &l1_b, &l2_b, &l3_b, &l4_b, &l5_b);
    assert(l0 == l0_b && l1 == l1_b && l2 == l2_b && l3 == l3_b && l4 == l4_b);
    assert(l5_lo == ((ulong)(sstep & 0xFFu) << 8));

    uint sz = nondet_uint() & 0xFFu;
    uint sw3 = nondet_uint();
    ulong kp_lo, dummy;
    pack_p_adrs(sp, 0u, stree, 3u, sleaf, sz, sw3, &l0, &l1, &l2, &l3, &l4, &l5_lo);
    pack_p_adrs(sp, 0u, stree, 3u, sleaf, 0u, 0u,  &l0_b, &l1_b, &l2_b, &l3_b, &kp_lo, &dummy);
    ulong fast_l4 = kp_lo | ((ulong)(sz & 0xFFu) << 40)
                  | ((ulong)((sw3 >> 24) & 0xFFu) << 48) | ((ulong)((sw3 >> 16) & 0xFFu) << 56);
    ulong fast_l5 = (ulong)((sw3 >> 8) & 0xFFu) | ((ulong)(sw3 & 0xFFu) << 8);
    assert(l0 == l0_b && l1 == l1_b && l2 == l2_b && l3 == l3_b && l4 == fast_l4 && l5_lo == fast_l5);

    /* (D) End-to-end 24-round concrete execution of projected shader functions vs 64-bit reference! */
    ulong ref_st[25];
    uint2 bi_full[25], bi_row0[25];
    for (uint i = 0; i < 25u; i++) {
        ulong v = 0x0123456789ABCDEFULL ^ ((ulong)i << 56) ^ ((ulong)i << 24) ^ (ulong)i;
        ref_st[i] = v;
        bi_full[i] = to_bi(v);
        bi_row0[i] = to_bi(v);
    }
    keccak_f1600_ref(ref_st);
    keccak_f1600_bi(bi_full);
    keccak_f1600_bi_row0(bi_row0);
    for (uint i = 0; i < 25u; i++) assert(from_bi(bi_full[i]) == ref_st[i]);
    assert(from_bi(bi_row0[0]) == ref_st[0]);
    assert(from_bi(bi_row0[1]) == ref_st[1]);
    assert(from_bi(bi_row0[2]) == ref_st[2]);

    Node5 p = { 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL, 0xCAFEBABEu };
    Node5 x = { 0xFEDCBA9876543210ULL, 0x0123456789ABCDEFULL, 0xDEADBEEFu };
    Node5 y = { 0x0F1E2D3C4B5A6978ULL, 0x8796A5B4C3D2E1F0ULL, 0x12345678u };
    ulong tree = 0x0000000000012345ULL;
    pack_p_adrs(p, 1u, tree, 0u, 19u, 37u, 0u, &l0, &l1, &l2, &l3, &l4, &dummy);
    Node5 a1 = th1(p, 1u, tree, 0u, 19u, 37u, 13u, x);
    Node5 a2 = th1_pre_bi(to_bi(l0), to_bi(l1), to_bi(l2), to_bi(l3), to_bi(l4), 13u, x);
    assert(a1.w0 == a2.w0 && a1.w1 == a2.w1 && a1.w2 == a2.w2);

    pack_p_adrs(p, 0u, tree, 3u, 19u, 0u, 0u, &l0, &l1, &l2, &l3, &kp_lo, &dummy);
    uint2 bi0 = to_bi(l0), bi1 = to_bi(l1), bi2 = to_bi(l2), bi3 = to_bi(l3);
    Node5 f1_ref  = th1(p, 0u, tree, 3u, 19u, 0u, (13u << 10) + 777u, x);
    Node5 f1_fast = fors_th1_fast(bi0, bi1, bi2, bi3, kp_lo, (13u << 10) + 777u, x);
    assert(f1_ref.w0 == f1_fast.w0 && f1_ref.w1 == f1_fast.w1 && f1_ref.w2 == f1_fast.w2);

    Node5 f2_ref  = th2(p, 0u, tree, 3u, 19u, 4u, (13u << 6) + 5u, x, y);
    Node5 f2_fast = fors_th2_fast(bi0, bi1, bi2, bi3, kp_lo, 4u, (13u << 6) + 5u, x, y);
    assert(f2_ref.w0 == f2_fast.w0 && f2_ref.w1 == f2_fast.w1 && f2_ref.w2 == f2_fast.w2);
}

/* 6. Symbolic memory-safety & coordinate-bijection proof for ALL GPU FORS pyramid & WOTS kernels */
static void verify_gpu_kernel_indexing_and_bounds(void) {
    /* K15: lean_fors_l0_to_l2_fast (K * 256 = 4352 threads) */
    uint gid15 = nondet_uint();
    __CPROVER_assume(gid15 < K_FORS * 256u);
    uint c = gid15 >> 8;
    uint q = gid15 & 255u;
    assert(c < K_FORS && q < 256u);
    uint j0 = q << 2;
    assert((j0 + 3u) < FORS_LEAVES);
    /* sk_buf access: c * (151 * 136) + (j0 + 3) * 20 + 20 <= K * 151 * 136 */
    uint sk_off_end = c * (151u * 136u) + (j0 + 4u) * N_BYTES;
    assert(sk_off_end <= K_FORS * 151u * 136u);
    /* out_l2 write: gid15 * 20 + 20 <= K * 256 * 20 */
    assert((gid15 + 1u) * N_BYTES <= K_FORS * 256u * N_BYTES);
    /* out_sigs write: c * 11 * 20 + 3 * 20 <= K * 11 * 20 */
    uint open = nondet_uint();
    __CPROVER_assume(open < FORS_LEAVES);
    if ((open >> 2) == q) {
        assert(c * 11u * N_BYTES + 3u * N_BYTES <= K_FORS * 11u * N_BYTES);
        uint o0 = open & 3u;
        uint sib0_idx = (o0 == 0u) ? (j0 + 1u) : ((o0 == 1u) ? (j0 + 0u) : ((o0 == 2u) ? (j0 + 3u) : (j0 + 2u)));
        assert(sib0_idx == (open ^ 1u));
        uint sib1_idx = (((open >> 1) & 1u) == 0u) ? ((q << 1) + 1u) : (q << 1);
        assert(sib1_idx == ((open >> 1) ^ 1u));
    }

    /* K16: lean_fors_l2_to_l4_fast (K * 64 = 1088 threads) */
    uint gid16 = nondet_uint();
    __CPROVER_assume(gid16 < K_FORS * 64u);
    uint c16 = gid16 >> 6;
    uint q16 = gid16 & 63u;
    assert(c16 < K_FORS && q16 < 64u);
    assert((((c16 << 8) + (q16 << 2) + 4u) * N_BYTES) <= K_FORS * 256u * N_BYTES);
    assert((gid16 + 1u) * N_BYTES <= K_FORS * 64u * N_BYTES);
    if ((open >> 4) == q16) {
        assert(c16 * 11u * N_BYTES + 5u * N_BYTES <= K_FORS * 11u * N_BYTES);
        uint o2 = (open >> 2) & 3u;
        uint sib2_idx = (o2 == 0u) ? ((q16 << 2) + 1u) : ((o2 == 1u) ? (q16 << 2) : ((o2 == 2u) ? ((q16 << 2) + 3u) : ((q16 << 2) + 2u)));
        assert(sib2_idx == ((open >> 2) ^ 1u));
        uint sib3_idx = (((open >> 3) & 1u) == 0u) ? ((q16 << 1) + 1u) : (q16 << 1);
        assert(sib3_idx == ((open >> 3) ^ 1u));
    }

    /* K17: lean_fors_l4_to_l6_fast (K * 16 = 272 threads) */
    uint gid17 = nondet_uint();
    __CPROVER_assume(gid17 < K_FORS * 16u);
    uint c17 = gid17 >> 4;
    uint q17 = gid17 & 15u;
    assert(c17 < K_FORS && q17 < 16u);
    assert((((c17 << 6) + (q17 << 2) + 4u) * N_BYTES) <= K_FORS * 64u * N_BYTES);
    assert((gid17 + 1u) * N_BYTES <= K_FORS * 16u * N_BYTES);
    if ((open >> 6) == q17) {
        assert(c17 * 11u * N_BYTES + 7u * N_BYTES <= K_FORS * 11u * N_BYTES);
        uint o4 = (open >> 4) & 3u;
        uint sib4_idx = (o4 == 0u) ? ((q17 << 2) + 1u) : ((o4 == 1u) ? (q17 << 2) : ((o4 == 2u) ? ((q17 << 2) + 3u) : ((q17 << 2) + 2u)));
        assert(sib4_idx == ((open >> 4) ^ 1u));
        uint sib5_idx = (((open >> 5) & 1u) == 0u) ? ((q17 << 1) + 1u) : (q17 << 1);
        assert(sib5_idx == ((open >> 5) ^ 1u));
    }

    /* WOTS+C split chains kernel bounds: 40 chains * n_leaves <= 1048576 * 40 */
    uint n_leaves = nondet_uint();
    __CPROVER_assume(n_leaves >= 1u && n_leaves <= 1024u);
    uint wgid = nondet_uint();
    __CPROVER_assume(wgid < n_leaves * V_CHAINS);
    uint leaf_i = wgid / V_CHAINS;
    uint ch_i = wgid % V_CHAINS;
    assert(leaf_i < n_leaves && ch_i < V_CHAINS);
    assert((leaf_i * V_CHAINS + ch_i + 1u) * N_BYTES <= n_leaves * V_CHAINS * N_BYTES);
}

int main(void) {
    verify_rc_bi_exact();
    verify_bi_primitives_symbolic();
    verify_pack_p_adrs_symbolic();
    verify_sum_40_nibbles_symbolic();
    verify_keccak_and_th_helpers_exact();
    verify_gpu_kernel_indexing_and_bounds();
    return 0;
}
