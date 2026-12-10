//! Portable 100% safe, auto-vectorizable 8-way SoA `Keccak-f[1600]` backend.
//!
//! Used automatically on targets without `aarch64`/`x86_64` hardware intrinsics,
//! or on any platform when the crate is built with `--no-default-features`
//! (disabling the default `simd` feature).
//!
//! Uses fixed `[u64; 8]` lanes with 2-round ping-pong buffers, Round-23 output
//! truncation, longest-first dynamic-refill WOTS verification, and zero-allocation
//! bottom-up FORS/XMSS reduction so LLVM lowers directly to ARMv8.2 `sha3` NEON,
//! AVX2/AVX-512, RVV, or WASM SIMD128 with zero `unsafe`.

#[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
mod impl_portable {
    use super::super::{KECCAK_RC, ShakeContext, ShakeNode, bytes_to_shake_node, shake_adrs_lanes};
    use crate::params::{ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF};

    type V8 = [u64; 8];

    #[inline(always)]
    fn xor2(a: V8, b: V8) -> V8 {
        let mut out = [0u64; 8];
        for l in 0..8 {
            out[l] = a[l] ^ b[l];
        }
        out
    }

    /// One 8-way `Keccak-f[1600]` round from `src` into `dst` (distinct buffers guarantee
    /// non-aliasing so LLVM emits native SIMD without per-round copies).
    #[inline(always)]
    fn keccak_round_8way(src: &[V8; 25], dst: &mut [V8; 25], rc: u64) {
        for l in 0..8 {
            let a0 = src[0][l];
            let a1 = src[1][l];
            let a2 = src[2][l];
            let a3 = src[3][l];
            let a4 = src[4][l];
            let a5 = src[5][l];
            let a6 = src[6][l];
            let a7 = src[7][l];
            let a8 = src[8][l];
            let a9 = src[9][l];
            let a10 = src[10][l];
            let a11 = src[11][l];
            let a12 = src[12][l];
            let a13 = src[13][l];
            let a14 = src[14][l];
            let a15 = src[15][l];
            let a16 = src[16][l];
            let a17 = src[17][l];
            let a18 = src[18][l];
            let a19 = src[19][l];
            let a20 = src[20][l];
            let a21 = src[21][l];
            let a22 = src[22][l];
            let a23 = src[23][l];
            let a24 = src[24][l];

            let c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
            let c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
            let c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
            let c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
            let c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;

            let d0 = c4 ^ c1.rotate_left(1);
            let d1 = c0 ^ c2.rotate_left(1);
            let d2 = c1 ^ c3.rotate_left(1);
            let d3 = c2 ^ c4.rotate_left(1);
            let d4 = c3 ^ c0.rotate_left(1);

            let b0 = a0 ^ d0;
            let b10 = (a1 ^ d1).rotate_left(1);
            let b20 = (a2 ^ d2).rotate_left(62);
            let b5 = (a3 ^ d3).rotate_left(28);
            let b15 = (a4 ^ d4).rotate_left(27);
            let b16 = (a5 ^ d0).rotate_left(36);
            let b1 = (a6 ^ d1).rotate_left(44);
            let b11 = (a7 ^ d2).rotate_left(6);
            let b21 = (a8 ^ d3).rotate_left(55);
            let b6 = (a9 ^ d4).rotate_left(20);
            let b7 = (a10 ^ d0).rotate_left(3);
            let b17 = (a11 ^ d1).rotate_left(10);
            let b2 = (a12 ^ d2).rotate_left(43);
            let b12 = (a13 ^ d3).rotate_left(25);
            let b22 = (a14 ^ d4).rotate_left(39);
            let b23 = (a15 ^ d0).rotate_left(41);
            let b8 = (a16 ^ d1).rotate_left(45);
            let b18 = (a17 ^ d2).rotate_left(15);
            let b3 = (a18 ^ d3).rotate_left(21);
            let b13 = (a19 ^ d4).rotate_left(8);
            let b14 = (a20 ^ d0).rotate_left(18);
            let b24 = (a21 ^ d1).rotate_left(2);
            let b9 = (a22 ^ d2).rotate_left(61);
            let b19 = (a23 ^ d3).rotate_left(56);
            let b4 = (a24 ^ d4).rotate_left(14);

            dst[0][l] = (b0 ^ ((!b1) & b2)) ^ rc;
            dst[1][l] = b1 ^ ((!b2) & b3);
            dst[2][l] = b2 ^ ((!b3) & b4);
            dst[3][l] = b3 ^ ((!b4) & b0);
            dst[4][l] = b4 ^ ((!b0) & b1);
            dst[5][l] = b5 ^ ((!b6) & b7);
            dst[6][l] = b6 ^ ((!b7) & b8);
            dst[7][l] = b7 ^ ((!b8) & b9);
            dst[8][l] = b8 ^ ((!b9) & b5);
            dst[9][l] = b9 ^ ((!b5) & b6);
            dst[10][l] = b10 ^ ((!b11) & b12);
            dst[11][l] = b11 ^ ((!b12) & b13);
            dst[12][l] = b12 ^ ((!b13) & b14);
            dst[13][l] = b13 ^ ((!b14) & b10);
            dst[14][l] = b14 ^ ((!b10) & b11);
            dst[15][l] = b15 ^ ((!b16) & b17);
            dst[16][l] = b16 ^ ((!b17) & b18);
            dst[17][l] = b17 ^ ((!b18) & b19);
            dst[18][l] = b18 ^ ((!b19) & b15);
            dst[19][l] = b19 ^ ((!b15) & b16);
            dst[20][l] = b20 ^ ((!b21) & b22);
            dst[21][l] = b21 ^ ((!b22) & b23);
            dst[22][l] = b22 ^ ((!b23) & b24);
            dst[23][l] = b23 ^ ((!b24) & b20);
            dst[24][l] = b24 ^ ((!b20) & b21);
        }
    }

    /// 8-way SoA `Keccak-f[1600]` using 2-round ping-pong buffers (zero per-round copies).
    /// When `TRUNC_R23` is true, Round 23 computes only the 4 lanes needed for the 16-byte
    /// FIPS 205 output (`st[0..2]`).
    #[inline]
    fn keccak_f1600_8way<const TRUNC_R23: bool>(st: &mut [V8; 25]) {
        let mut buf = [[0u64; 8]; 25];
        for pair in 0..11 {
            keccak_round_8way(st, &mut buf, KECCAK_RC[pair * 2]);
            keccak_round_8way(&buf, st, KECCAK_RC[pair * 2 + 1]);
        }
        keccak_round_8way(st, &mut buf, KECCAK_RC[22]);

        if TRUNC_R23 {
            let rc23 = KECCAK_RC[23];
            for l in 0..8 {
                let c0 = buf[0][l] ^ buf[5][l] ^ buf[10][l] ^ buf[15][l] ^ buf[20][l];
                let c1 = buf[1][l] ^ buf[6][l] ^ buf[11][l] ^ buf[16][l] ^ buf[21][l];
                let c2 = buf[2][l] ^ buf[7][l] ^ buf[12][l] ^ buf[17][l] ^ buf[22][l];
                let c3 = buf[3][l] ^ buf[8][l] ^ buf[13][l] ^ buf[18][l] ^ buf[23][l];
                let c4 = buf[4][l] ^ buf[9][l] ^ buf[14][l] ^ buf[19][l] ^ buf[24][l];

                let d0 = c4 ^ c1.rotate_left(1);
                let d1 = c0 ^ c2.rotate_left(1);
                let d2 = c1 ^ c3.rotate_left(1);
                let d3 = c2 ^ c4.rotate_left(1);

                let b0 = buf[0][l] ^ d0;
                let b1 = (buf[6][l] ^ d1).rotate_left(44);
                let b2 = (buf[12][l] ^ d2).rotate_left(43);
                let b3 = (buf[18][l] ^ d3).rotate_left(21);

                st[0][l] = (b0 ^ ((!b1) & b2)) ^ rc23;
                st[1][l] = b1 ^ ((!b2) & b3);
            }
        } else {
            keccak_round_8way(&buf, st, KECCAK_RC[23]);
        }
    }

    #[inline(always)]
    fn pack_w5(word6: [u32; 8], word7: [u32; 8]) -> V8 {
        let mut out = [0u64; 8];
        for l in 0..8 {
            out[l] = (word6[l].swap_bytes() as u64) | ((word7[l].swap_bytes() as u64) << 32);
        }
        out
    }

    #[inline(always)]
    fn unpack_nodes(l0: V8, l1: V8) -> [ShakeNode; 8] {
        let mut out = [[0u64; 2]; 8];
        for l in 0..8 {
            out[l] = [l0[l], l1[l]];
        }
        out
    }

    #[inline(always)]
    fn adrs2_consecutive(adrs_type: u8, base_leaf: u32) -> V8 {
        let mut out = [0u64; 8];
        let ty = (adrs_type as u64) << 24;
        for (l, slot) in out.iter_mut().enumerate() {
            *slot = ty | (((base_leaf + l as u32).swap_bytes() as u64) << 32);
        }
        out
    }

    impl ShakeContext {
        #[inline(always)]
        fn hash_f_8way_adrs8(
            &self,
            adrs0: u64,
            adrs1: u64,
            adrs2: V8,
            w5: V8,
            inp0: V8,
            inp1: V8,
        ) -> (V8, V8) {
            let mut st = [[0u64; 8]; 25];
            st[0] = [self.pk_seed[0]; 8];
            st[1] = [self.pk_seed[1]; 8];
            st[2] = [adrs0; 8];
            st[3] = [adrs1; 8];
            st[4] = adrs2;
            st[5] = w5;
            st[6] = inp0;
            st[7] = inp1;
            st[8] = [0x1F; 8];
            st[16] = [0x8000_0000_0000_0000; 8];
            keccak_f1600_8way::<true>(&mut st);
            (st[0], st[1])
        }

        #[inline(always)]
        fn hash_h_8way(
            &self,
            adrs02: [u64; 3],
            height: u32,
            tree_idx: [u32; 8],
            lefts: [ShakeNode; 8],
            rights: [ShakeNode; 8],
        ) -> [ShakeNode; 8] {
            let mut st = [[0u64; 8]; 25];
            st[0] = [self.pk_seed[0]; 8];
            st[1] = [self.pk_seed[1]; 8];
            st[2] = [adrs02[0]; 8];
            st[3] = [adrs02[1]; 8];
            st[4] = [adrs02[2]; 8];
            st[5] = pack_w5([height; 8], tree_idx);
            for l in 0..8 {
                st[6][l] = lefts[l][0];
                st[7][l] = lefts[l][1];
                st[8][l] = rights[l][0];
                st[9][l] = rights[l][1];
            }
            st[10] = [0x1F; 8];
            st[16] = [0x8000_0000_0000_0000; 8];
            keccak_f1600_8way::<true>(&mut st);
            unpack_nodes(st[0], st[1])
        }

        pub fn hash_h_3way(
            &self,
            adrs02: [u64; 3],
            height: u32,
            tree_idx: [u32; 3],
            lefts: [ShakeNode; 3],
            rights: [ShakeNode; 3],
        ) -> [ShakeNode; 3] {
            [
                self.hash_h(adrs02, height, tree_idx[0], lefts[0], rights[0]),
                self.hash_h(adrs02, height, tree_idx[1], lefts[1], rights[1]),
                self.hash_h(adrs02, height, tree_idx[2], lefts[2], rights[2]),
            ]
        }

        pub fn hash_h_2way(
            &self,
            adrs02: [u64; 3],
            height: u32,
            tree_idx: [u32; 2],
            lefts: [ShakeNode; 2],
            rights: [ShakeNode; 2],
        ) -> [ShakeNode; 2] {
            [
                self.hash_h(adrs02, height, tree_idx[0], lefts[0], rights[0]),
                self.hash_h(adrs02, height, tree_idx[1], lefts[1], rights[1]),
            ]
        }

        /// 8-way SoA `T_35` over 8 consecutive WOTS+ leaves (`base_leaf..base_leaf+8`).
        fn hash_tl35_8leaves(
            &self,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            ends0: &[V8; 35],
            ends1: &[V8; 35],
        ) -> [ShakeNode; 8] {
            let a0 = (layer as u64) << 24;
            let a1 = tree.swap_bytes();
            let a2 = adrs2_consecutive(ADRS_WOTS_PK, base_leaf);
            let mut st = [[0u64; 8]; 25];
            st[0] = [self.pk_seed[0]; 8];
            st[1] = [self.pk_seed[1]; 8];
            st[2] = [a0; 8];
            st[3] = [a1; 8];
            st[4] = a2;
            let mut lane = 6usize;
            for c in 0..35usize {
                st[lane] = xor2(st[lane], ends0[c]);
                lane += 1;
                if lane == 17 {
                    keccak_f1600_8way::<false>(&mut st);
                    lane = 0;
                }
                st[lane] = xor2(st[lane], ends1[c]);
                lane += 1;
                if lane == 17 {
                    keccak_f1600_8way::<false>(&mut st);
                    lane = 0;
                }
            }
            st[lane] = xor2(st[lane], [0x1F; 8]);
            st[16] = xor2(st[16], [0x8000_0000_0000_0000; 8]);
            keccak_f1600_8way::<true>(&mut st);
            unpack_nodes(st[0], st[1])
        }

        /// Native 8-way SoA `wots_pkgen_8leaves`: 8 leaves x 35 chains x 16 steps + 8-way `T_35`.
        pub fn wots_pkgen_8leaves(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            mut capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
        ) -> [ShakeNode; 8] {
            let a0 = (layer as u64) << 24;
            let a1 = tree.swap_bytes();
            let prf2 = adrs2_consecutive(ADRS_WOTS_PRF, base_leaf);
            let hash2 = adrs2_consecutive(ADRS_WOTS_HASH, base_leaf);
            let sk0 = [sk_seed[0]; 8];
            let sk1 = [sk_seed[1]; 8];
            let mut ends0 = [[0u64; 8]; 35];
            let mut ends1 = [[0u64; 8]; 35];

            for c in 0..35usize {
                let c_be = (c as u32).swap_bytes() as u64;
                let (mut v0, mut v1) =
                    self.hash_f_8way_adrs8(a0, a1, prf2, [c_be; 8], sk0, sk1);
                if let Some((cap_lane, ref mut tbl)) = capture {
                    tbl[c][0] = [v0[cap_lane], v1[cap_lane]];
                }
                for s in 0..15usize {
                    let w5 = c_be | (((s as u32).swap_bytes() as u64) << 32);
                    (v0, v1) = self.hash_f_8way_adrs8(a0, a1, hash2, [w5; 8], v0, v1);
                    if let Some((cap_lane, ref mut tbl)) = capture {
                        tbl[c][s + 1] = [v0[cap_lane], v1[cap_lane]];
                    }
                }
                ends0[c] = v0;
                ends1[c] = v1;
            }
            self.hash_tl35_8leaves(layer, tree, base_leaf, &ends0, &ends1)
        }

        pub fn wots_pkgen_1leaf(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> ShakeNode {
            let tbl = self.wots_chain_table(sk_seed, layer, tree, leaf);
            let mut ends = [[0u64; 2]; 35];
            for c in 0..35usize {
                ends[c] = tbl[c][15];
            }
            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }

        pub fn wots_chain_table(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> [[ShakeNode; 16]; 35] {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut tbl = [[[0u64; 2]; 16]; 35];
            let sk0 = [sk_seed[0]; 8];
            let sk1 = [sk_seed[1]; 8];

            let mut c = 0usize;
            while c < 35 {
                let batch = (35 - c).min(8);
                let mut cs = [0u32; 8];
                for (k, slot) in cs.iter_mut().enumerate() {
                    *slot = (c + k.min(batch - 1)) as u32;
                }
                let (mut v0, mut v1) = self.hash_f_8way_adrs8(
                    prf[0],
                    prf[1],
                    [prf[2]; 8],
                    pack_w5(cs, [0; 8]),
                    sk0,
                    sk1,
                );
                for k in 0..batch {
                    tbl[c + k][0] = [v0[k], v1[k]];
                }
                for s in 0..15u32 {
                    (v0, v1) = self.hash_f_8way_adrs8(
                        hash[0],
                        hash[1],
                        [hash[2]; 8],
                        pack_w5(cs, [s; 8]),
                        v0,
                        v1,
                    );
                    for k in 0..batch {
                        tbl[c + k][s as usize + 1] = [v0[k], v1[k]];
                    }
                }
                c += batch;
            }
            tbl
        }

        pub fn wots_pkgen_3leaves(&self, sk_seed: ShakeNode, layer: u8, tree: u64, base_leaf: u32) -> [ShakeNode; 3] {
            let res = self.wots_pkgen_8leaves(sk_seed, layer, tree, base_leaf, None);
            [res[0], res[1], res[2]]
        }

        pub fn wots_pkgen_2leaves(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
        ) -> [ShakeNode; 2] {
            let res = self.wots_pkgen_8leaves(sk_seed, layer, tree, base_leaf, capture);
            [res[0], res[1]]
        }

        pub fn wots_pkgen_3leaves_capture(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            capture_lane: usize,
            out_table: &mut [[ShakeNode; 16]; 35],
        ) -> [ShakeNode; 3] {
            let res = self.wots_pkgen_8leaves(sk_seed, layer, tree, base_leaf, Some((capture_lane, out_table)));
            [res[0], res[1], res[2]]
        }

        /// Longest-remaining-first dynamic-refill 8-way WOTS+ signature verification.
        pub fn wots_pk_from_sig_fast(
            &self,
            sig: &[ShakeNode; 35],
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> ShakeNode {
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut ends = *sig;

            let mut order = [0u8; 35];
            let mut total = 0usize;
            for rem in (1u8..=15).rev() {
                let target_len = 15 - rem;
                for (c, &len) in lens.iter().enumerate() {
                    if len == target_len {
                        order[total] = c as u8;
                        total += 1;
                    }
                }
            }

            let mut lane_c = [0usize; 8];
            let mut lane_s = [0u32; 8];
            let mut lane_rem = [0u8; 8];
            let mut v0 = [0u64; 8];
            let mut v1 = [0u64; 8];
            let mut next_idx = 0usize;

            for k in 0..8 {
                if next_idx < total {
                    let c = order[next_idx] as usize;
                    next_idx += 1;
                    lane_c[k] = c;
                    lane_s[k] = lens[c] as u32;
                    lane_rem[k] = 15 - lens[c];
                    v0[k] = sig[c][0];
                    v1[k] = sig[c][1];
                }
            }

            loop {
                let mut active = 0usize;
                let mut cs = [0u32; 8];
                for k in 0..8 {
                    if lane_rem[k] > 0 {
                        active += 1;
                        cs[k] = lane_c[k] as u32;
                    }
                }
                if active == 0 {
                    break;
                }
                if active == 1 {
                    for k in 0..8 {
                        if lane_rem[k] > 0 {
                            let c = lane_c[k];
                            let mut cur = [v0[k], v1[k]];
                            for s in lane_s[k]..15 {
                                cur = self.hash_f([hash[0], hash[1], hash[2]], c as u32, s, cur);
                            }
                            ends[c] = cur;
                            lane_rem[k] = 0;
                        }
                    }
                    break;
                }

                let (n0, n1) = self.hash_f_8way_adrs8(
                    hash[0],
                    hash[1],
                    [hash[2]; 8],
                    pack_w5(cs, lane_s),
                    v0,
                    v1,
                );
                for k in 0..8 {
                    if lane_rem[k] > 0 {
                        v0[k] = n0[k];
                        v1[k] = n1[k];
                        lane_s[k] += 1;
                        lane_rem[k] -= 1;
                        if lane_rem[k] == 0 {
                            ends[lane_c[k]] = [v0[k], v1[k]];
                            if next_idx < total {
                                let c = order[next_idx] as usize;
                                next_idx += 1;
                                lane_c[k] = c;
                                lane_s[k] = lens[c] as u32;
                                lane_rem[k] = 15 - lens[c];
                                v0[k] = sig[c][0];
                                v1[k] = sig[c][1];
                            }
                        }
                    }
                }
            }

            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }

        /// Longest-first dynamic-refill 8-way WOTS+ signing.
        pub fn wots_sign_fast(
            &self,
            sk_seed: ShakeNode,
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [ShakeNode; 35] {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut sig = [[0u64; 2]; 35];
            let sk0 = [sk_seed[0]; 8];
            let sk1 = [sk_seed[1]; 8];

            let mut c = 0usize;
            while c < 35 {
                let batch = (35 - c).min(8);
                let mut cs = [0u32; 8];
                for (k, slot) in cs.iter_mut().enumerate() {
                    *slot = (c + k.min(batch - 1)) as u32;
                }
                let (v0, v1) = self.hash_f_8way_adrs8(
                    prf[0],
                    prf[1],
                    [prf[2]; 8],
                    pack_w5(cs, [0; 8]),
                    sk0,
                    sk1,
                );
                for k in 0..batch {
                    sig[c + k] = [v0[k], v1[k]];
                }
                c += batch;
            }

            let mut order = [0u8; 35];
            let mut total = 0usize;
            for target_len in (1u8..=15).rev() {
                for (ci, &len) in lens.iter().enumerate() {
                    if len == target_len {
                        order[total] = ci as u8;
                        total += 1;
                    }
                }
            }

            let mut lane_c = [0usize; 8];
            let mut lane_s = [0u32; 8];
            let mut lane_rem = [0u8; 8];
            let mut v0 = [0u64; 8];
            let mut v1 = [0u64; 8];
            let mut next_idx = 0usize;

            for k in 0..8 {
                if next_idx < total {
                    let ci = order[next_idx] as usize;
                    next_idx += 1;
                    lane_c[k] = ci;
                    lane_s[k] = 0;
                    lane_rem[k] = lens[ci];
                    v0[k] = sig[ci][0];
                    v1[k] = sig[ci][1];
                }
            }

            loop {
                let mut active = 0usize;
                let mut cs = [0u32; 8];
                for k in 0..8 {
                    if lane_rem[k] > 0 {
                        active += 1;
                        cs[k] = lane_c[k] as u32;
                    }
                }
                if active == 0 {
                    break;
                }
                let (n0, n1) = self.hash_f_8way_adrs8(
                    hash[0],
                    hash[1],
                    [hash[2]; 8],
                    pack_w5(cs, lane_s),
                    v0,
                    v1,
                );
                for k in 0..8 {
                    if lane_rem[k] > 0 {
                        v0[k] = n0[k];
                        v1[k] = n1[k];
                        lane_s[k] += 1;
                        lane_rem[k] -= 1;
                        if lane_rem[k] == 0 {
                            sig[lane_c[k]] = [v0[k], v1[k]];
                            if next_idx < total {
                                let ci = order[next_idx] as usize;
                                next_idx += 1;
                                lane_c[k] = ci;
                                lane_s[k] = 0;
                                lane_rem[k] = lens[ci];
                                v0[k] = sig[ci][0];
                                v1[k] = sig[ci][1];
                            }
                        }
                    }
                }
            }
            sig
        }

        /// Zero-allocation 8-way SoA bottom-up FORS subtree reduction (`height <= 9`).
        fn fors_subtree_le9(
            &self,
            sk_seed: ShakeNode,
            adrs: ([u64; 3], [u64; 3]),
            height: usize,
            base_idx: u32,
            target_local: Option<usize>,
            out: (&mut [ShakeNode], &mut ShakeNode),
        ) -> ShakeNode {
            let (adrs_prf, adrs_tree) = adrs;
            let (auth_out, target_sk_out) = out;
            let num_leaves = 1usize << height;
            let mut level = [[0u64; 2]; 512];
            let sk0 = [sk_seed[0]; 8];
            let sk1 = [sk_seed[1]; 8];
            let mut i = 0usize;
            while i < num_leaves {
                let batch = (num_leaves - i).min(8);
                let mut idxs = [0u32; 8];
                for (k, slot) in idxs.iter_mut().enumerate() {
                    *slot = base_idx + (i + k.min(batch - 1)) as u32;
                }
                let w5 = pack_w5([0; 8], idxs);
                let (s0, s1) = self.hash_f_8way_adrs8(adrs_prf[0], adrs_prf[1], [adrs_prf[2]; 8], w5, sk0, sk1);
                if let Some(t) = target_local && t >= i && t < i + batch {
                    let lane = t - i;
                    *target_sk_out = [s0[lane], s1[lane]];
                }
                let (l0, l1) = self.hash_f_8way_adrs8(adrs_tree[0], adrs_tree[1], [adrs_tree[2]; 8], w5, s0, s1);
                let nodes = unpack_nodes(l0, l1);
                level[i..i + batch].copy_from_slice(&nodes[..batch]);
                i += batch;
            }
            self.xmss_merkle_subtree_inplace(
                adrs_tree,
                height,
                base_idx,
                target_local,
                &mut level[..num_leaves],
                auth_out,
            )
        }

        pub fn fors_tree_stack(
            &self,
            sk_seed: ShakeNode,
            adrs_prf: [u64; 3],
            adrs_tree: [u64; 3],
            height: usize,
            base_idx: u32,
            target_local: u32,
        ) -> (ShakeNode, [ShakeNode; 12], ShakeNode) {
            let mut auth = [[0u64; 2]; 12];
            let mut target_sk = [0u64; 2];
            if height <= 9 {
                let root = self.fors_subtree_le9(
                    sk_seed,
                    (adrs_prf, adrs_tree),
                    height,
                    base_idx,
                    Some(target_local as usize),
                    (&mut auth[..height], &mut target_sk),
                );
                return (target_sk, auth, root);
            }
            let top_h = height - 9;
            let num_sub = 1usize << top_h;
            let target_sub = (target_local as usize) >> 9;
            let mut subroots = [[0u64; 2]; 8];
            for (s, slot) in subroots.iter_mut().enumerate().take(num_sub) {
                let tgt = if s == target_sub {
                    Some((target_local as usize) & 511)
                } else {
                    None
                };
                *slot = self.fors_subtree_le9(
                    sk_seed,
                    (adrs_prf, adrs_tree),
                    9,
                    base_idx + ((s as u32) << 9),
                    tgt,
                    (&mut auth[..9], &mut target_sk),
                );
            }
            let mut width = num_sub;
            let mut idx = target_sub;
            let mut level_base = base_idx >> 9;
            for h in 10..=height {
                auth[h - 1] = subroots[idx ^ 1];
                let next_len = width >> 1;
                level_base >>= 1;
                for p in 0..next_len {
                    subroots[p] = self.hash_h(
                        adrs_tree,
                        h as u32,
                        level_base + p as u32,
                        subroots[2 * p],
                        subroots[2 * p + 1],
                    );
                }
                width = next_len;
                idx >>= 1;
            }
            (target_sk, auth, subroots[0])
        }

        /// Zero-allocation in-place 8-way SoA XMSS Merkle reduction.
        pub fn xmss_merkle_inplace(
            &self,
            adrs02: [u64; 3],
            hp: usize,
            target_leaf: usize,
            leaves: &mut [ShakeNode],
            auth_out: &mut [ShakeNode],
        ) -> ShakeNode {
            self.xmss_merkle_subtree_inplace(adrs02, hp, 0, Some(target_leaf), leaves, auth_out)
        }

        /// Zero-allocation in-place 8-way SoA Merkle reduction for a subtree starting at `base_idx`.
        pub fn xmss_merkle_subtree_inplace(
            &self,
            adrs02: [u64; 3],
            height: usize,
            base_idx: u32,
            target_local: Option<usize>,
            leaves: &mut [ShakeNode],
            auth_out: &mut [ShakeNode],
        ) -> ShakeNode {
            let mut width = leaves.len();
            let mut idx_opt = target_local;
            let mut level_base = base_idx;
            for (h_idx, auth_slot) in auth_out.iter_mut().enumerate().take(height) {
                if let Some(ref mut idx) = idx_opt {
                    *auth_slot = leaves[*idx ^ 1];
                    *idx >>= 1;
                }
                let next_len = width >> 1;
                level_base >>= 1;
                let h = (h_idx + 1) as u32;
                let mut p = 0usize;
                while p + 8 <= next_len {
                    let mut idxs = [0u32; 8];
                    let mut ls = [[0u64; 2]; 8];
                    let mut rs = [[0u64; 2]; 8];
                    for k in 0..8 {
                        idxs[k] = level_base + (p + k) as u32;
                        ls[k] = leaves[2 * (p + k)];
                        rs[k] = leaves[2 * (p + k) + 1];
                    }
                    let out = self.hash_h_8way(adrs02, h, idxs, ls, rs);
                    leaves[p..p + 8].copy_from_slice(&out);
                    p += 8;
                }
                while p < next_len {
                    leaves[p] = self.hash_h(
                        adrs02,
                        h,
                        level_base + p as u32,
                        leaves[2 * p],
                        leaves[2 * p + 1],
                    );
                    p += 1;
                }
                width = next_len;
            }
            leaves[0]
        }

        /// Merge top 3 FORS levels (14 trees x 8 height-9 subroots) using 8-way SoA.
        pub fn fors_merge_top3_14(
            &self,
            adrs_tree: [u64; 3],
            fors_indices: &[u32],
            subroots: &[ShakeNode; 14 * 8],
            auths_out: &mut [ShakeNode],
            roots_out: &mut [ShakeNode],
        ) {
            let mut lvl10 = [[0u64; 2]; 56];
            for t in 0..14usize {
                let idx = (fors_indices[t] >> 9) as usize;
                auths_out[t * 12 + 9] = subroots[t * 8 + (idx ^ 1)];
            }
            let mut g = 0usize;
            while g < 56 {
                let mut idxs = [0u32; 8];
                let mut ls = [[0u64; 2]; 8];
                let mut rs = [[0u64; 2]; 8];
                for k in 0..8 {
                    idxs[k] = (g + k) as u32;
                    ls[k] = subroots[2 * (g + k)];
                    rs[k] = subroots[2 * (g + k) + 1];
                }
                let out = self.hash_h_8way(adrs_tree, 10, idxs, ls, rs);
                lvl10[g..g + 8].copy_from_slice(&out);
                g += 8;
            }
            let mut lvl11 = [[0u64; 2]; 28];
            for t in 0..14usize {
                let idx = (fors_indices[t] >> 10) as usize;
                auths_out[t * 12 + 10] = lvl10[t * 4 + (idx ^ 1)];
            }
            let mut g = 0usize;
            while g < 28 {
                let batch = (28 - g).min(8);
                let mut idxs = [0u32; 8];
                let mut ls = [[0u64; 2]; 8];
                let mut rs = [[0u64; 2]; 8];
                for k in 0..8 {
                    let gi = g + k.min(batch - 1);
                    idxs[k] = gi as u32;
                    ls[k] = lvl10[2 * gi];
                    rs[k] = lvl10[2 * gi + 1];
                }
                let out = self.hash_h_8way(adrs_tree, 11, idxs, ls, rs);
                lvl11[g..g + batch].copy_from_slice(&out[..batch]);
                g += batch;
            }
            for t in 0..14usize {
                let idx = (fors_indices[t] >> 11) as usize;
                auths_out[t * 12 + 11] = lvl11[t * 2 + (idx ^ 1)];
            }
            for base in [0usize, 8] {
                let batch = (14 - base).min(8);
                let mut idxs = [0u32; 8];
                let mut ls = [[0u64; 2]; 8];
                let mut rs = [[0u64; 2]; 8];
                for k in 0..8 {
                    let gi = base + k.min(batch - 1);
                    idxs[k] = gi as u32;
                    ls[k] = lvl11[2 * gi];
                    rs[k] = lvl11[2 * gi + 1];
                }
                let out = self.hash_h_8way(adrs_tree, 12, idxs, ls, rs);
                roots_out[base..base + batch].copy_from_slice(&out[..batch]);
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn fors_verify_8trees_fast(
            &self,
            adrs_tree: [u64; 3],
            height: usize,
            mut idxs: [u32; 8],
            sks: [ShakeNode; 8],
            sig: &[u8],
            base_pos: [usize; 8],
            _active: usize,
        ) -> [ShakeNode; 8] {
            let mut sk0 = [0u64; 8];
            let mut sk1 = [0u64; 8];
            for l in 0..8 {
                sk0[l] = sks[l][0];
                sk1[l] = sks[l][1];
            }
            let (n0, n1) = self.hash_f_8way_adrs8(
                adrs_tree[0],
                adrs_tree[1],
                [adrs_tree[2]; 8],
                pack_w5([0; 8], idxs),
                sk0,
                sk1,
            );
            let mut nodes = unpack_nodes(n0, n1);
            for h in 1..=height {
                let mut lefts = [[0u64; 2]; 8];
                let mut rights = [[0u64; 2]; 8];
                for l in 0..8 {
                    let a_off = base_pos[l] + h * 16;
                    let auth = bytes_to_shake_node(sig[a_off..a_off + 16].try_into().unwrap());
                    let is_right = (idxs[l] & 1) == 1;
                    idxs[l] >>= 1;
                    if is_right {
                        lefts[l] = auth;
                        rights[l] = nodes[l];
                    } else {
                        lefts[l] = nodes[l];
                        rights[l] = auth;
                    }
                }
                nodes = self.hash_h_8way(adrs_tree, h as u32, idxs, lefts, rights);
            }
            nodes
        }

        pub fn fors_verify_3trees_fast(
            &self,
            adrs_tree: [u64; 3],
            height: usize,
            idxs: [u32; 3],
            sks: [ShakeNode; 3],
            sig: &[u8],
            base_pos: [usize; 3],
        ) -> [ShakeNode; 3] {
            let out = self.fors_verify_8trees_fast(
                adrs_tree,
                height,
                [idxs[0], idxs[1], idxs[2], idxs[2], idxs[2], idxs[2], idxs[2], idxs[2]],
                [sks[0], sks[1], sks[2], sks[2], sks[2], sks[2], sks[2], sks[2]],
                sig,
                [
                    base_pos[0], base_pos[1], base_pos[2], base_pos[2],
                    base_pos[2], base_pos[2], base_pos[2], base_pos[2],
                ],
                3,
            );
            [out[0], out[1], out[2]]
        }
    }
}
