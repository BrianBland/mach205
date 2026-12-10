//! Portable 100% safe, auto-vectorizable 4-way SoA SHA-256 backend.
//!
//! Provides scalar block/slice helpers for all platforms, plus a full 4-way SoA
//! `[u32; 4]` `Sha256Midstate` implementation used on non-`aarch64`/non-`x86_64`
//! targets or whenever the crate is built with `--no-default-features`
//! (disabling the default `simd` feature).

/// Pure-Rust FIPS 180-4 SHA-256 block compression (zero external dependencies).
#[inline]
pub fn compress_block_portable(state: &mut [u32; 8], block_words: &[u32; 16]) {
    let mut w = [0u32; 64];
    w[..16].copy_from_slice(block_words);
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (&ki, &wi) in super::SHA256_K.iter().zip(&w) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(ki)
            .wrapping_add(wi);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Pure-Rust one-shot SHA-256 over arbitrary byte slices.
pub fn sha256_slices_portable(slices: &[&[u8]]) -> [u8; 32] {
    let mut st = super::SHA256_IV;
    let mut blk = [0u8; 64];
    let mut pos = 0usize;
    let mut total_bytes = 0u64;

    let compress_bytes = |st: &mut [u32; 8], b: &[u8]| {
        let mut w = [0u32; 16];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
        }
        compress_block_portable(st, &w);
    };

    for &s in slices {
        total_bytes += s.len() as u64;
        let mut off = 0usize;
        if pos > 0 {
            let take = (64 - pos).min(s.len());
            blk[pos..pos + take].copy_from_slice(&s[..take]);
            pos += take;
            off += take;
            if pos == 64 {
                compress_bytes(&mut st, &blk);
                pos = 0;
            }
        }
        while off + 64 <= s.len() {
            compress_bytes(&mut st, &s[off..off + 64]);
            off += 64;
        }
        let rem = s.len() - off;
        if rem > 0 {
            blk[..rem].copy_from_slice(&s[off..]);
            pos = rem;
        }
    }

    blk[pos] = 0x80;
    pos += 1;
    if pos > 56 {
        blk[pos..64].fill(0);
        compress_bytes(&mut st, &blk);
        pos = 0;
    }
    blk[pos..56].fill(0);
    blk[56..64].copy_from_slice(&(total_bytes * 8).to_be_bytes());
    compress_bytes(&mut st, &blk);

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..(i + 1) * 4].copy_from_slice(&st[i].to_be_bytes());
    }
    out
}

#[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
mod impl_portable {
    use super::super::{Node, SHA256_IV, SHA256_K, Sha256Midstate, bytes_to_node, node_to_bytes};

    type V4 = [u32; 4];

    #[inline(always)]
    fn shl16_or_shr16(hi: V4, lo: V4) -> V4 {
        [
            (hi[0] << 16) | (lo[0] >> 16),
            (hi[1] << 16) | (lo[1] >> 16),
            (hi[2] << 16) | (lo[2] >> 16),
            (hi[3] << 16) | (lo[3] >> 16),
        ]
    }

    #[inline(always)]
    fn shl16_or_k(hi: V4, k: u32) -> V4 {
        [(hi[0] << 16) | k, (hi[1] << 16) | k, (hi[2] << 16) | k, (hi[3] << 16) | k]
    }

    #[inline(always)]
    fn or4(a: V4, b: V4) -> V4 {
        [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
    }

    #[inline(always)]
    fn shr16(a: V4) -> V4 {
        [a[0] >> 16, a[1] >> 16, a[2] >> 16, a[3] >> 16]
    }

    macro_rules! sha256_round_4way {
        ($a:expr, $b:expr, $c:expr, $d:expr, $e:expr, $f:expr, $g:expr, $h:expr, $wr:expr, $kr:expr) => {{
            let wr = $wr;
            let kr = $kr;
            for l in 0..4 {
                let s1 = $e[l].rotate_right(6) ^ $e[l].rotate_right(11) ^ $e[l].rotate_right(25);
                let ch = ($e[l] & $f[l]) ^ ((!$e[l]) & $g[l]);
                let t1 = $h[l]
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(kr)
                    .wrapping_add(wr[l]);
                let s0 = $a[l].rotate_right(2) ^ $a[l].rotate_right(13) ^ $a[l].rotate_right(22);
                let maj = ($a[l] & $b[l]) ^ ($a[l] & $c[l]) ^ ($b[l] & $c[l]);
                let t2 = s0.wrapping_add(maj);
                $d[l] = $d[l].wrapping_add(t1);
                $h[l] = t1.wrapping_add(t2);
            }
        }};
    }

    #[inline(always)]
    fn sha256_sched_4way(w: &mut [V4; 16], i: usize) -> V4 {
        let i0 = i & 15;
        let w16 = w[i0];
        let w15 = w[(i + 1) & 15];
        let w7 = w[(i + 9) & 15];
        let w2 = w[(i + 14) & 15];
        let mut out = [0u32; 4];
        for l in 0..4 {
            let x15 = w15[l];
            let s0 = x15.rotate_right(7) ^ x15.rotate_right(18) ^ (x15 >> 3);
            let x2 = w2[l];
            let s1 = x2.rotate_right(17) ^ x2.rotate_right(19) ^ (x2 >> 10);
            out[l] = w16[l].wrapping_add(s0).wrapping_add(w7[l]).wrapping_add(s1);
        }
        w[i0] = out;
        out
    }

    /// 4-way SoA SHA-256 block compression with rolling 16-word schedule and 8-round
    /// register rotation so LLVM emits 128-bit/256-bit SIMD with minimal stack traffic.
    #[inline]
    fn compress_block_4way(state: &mut [V4; 8], w_in: &[V4; 16]) {
        let mut w = *w_in;
        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        for base in [0usize, 8] {
            sha256_round_4way!(a, b, c, d, e, f, g, h, w[base], SHA256_K[base]);
            sha256_round_4way!(h, a, b, c, d, e, f, g, w[base + 1], SHA256_K[base + 1]);
            sha256_round_4way!(g, h, a, b, c, d, e, f, w[base + 2], SHA256_K[base + 2]);
            sha256_round_4way!(f, g, h, a, b, c, d, e, w[base + 3], SHA256_K[base + 3]);
            sha256_round_4way!(e, f, g, h, a, b, c, d, w[base + 4], SHA256_K[base + 4]);
            sha256_round_4way!(d, e, f, g, h, a, b, c, w[base + 5], SHA256_K[base + 5]);
            sha256_round_4way!(c, d, e, f, g, h, a, b, w[base + 6], SHA256_K[base + 6]);
            sha256_round_4way!(b, c, d, e, f, g, h, a, w[base + 7], SHA256_K[base + 7]);
        }

        for base in [16usize, 24, 32, 40, 48, 56] {
            let w0 = sha256_sched_4way(&mut w, base);
            sha256_round_4way!(a, b, c, d, e, f, g, h, w0, SHA256_K[base]);
            let w1 = sha256_sched_4way(&mut w, base + 1);
            sha256_round_4way!(h, a, b, c, d, e, f, g, w1, SHA256_K[base + 1]);
            let w2 = sha256_sched_4way(&mut w, base + 2);
            sha256_round_4way!(g, h, a, b, c, d, e, f, w2, SHA256_K[base + 2]);
            let w3 = sha256_sched_4way(&mut w, base + 3);
            sha256_round_4way!(f, g, h, a, b, c, d, e, w3, SHA256_K[base + 3]);
            let w4 = sha256_sched_4way(&mut w, base + 4);
            sha256_round_4way!(e, f, g, h, a, b, c, d, w4, SHA256_K[base + 4]);
            let w5 = sha256_sched_4way(&mut w, base + 5);
            sha256_round_4way!(d, e, f, g, h, a, b, c, w5, SHA256_K[base + 5]);
            let w6 = sha256_sched_4way(&mut w, base + 6);
            sha256_round_4way!(c, d, e, f, g, h, a, b, w6, SHA256_K[base + 6]);
            let w7 = sha256_sched_4way(&mut w, base + 7);
            sha256_round_4way!(b, c, d, e, f, g, h, a, w7, SHA256_K[base + 7]);
        }

        for l in 0..4 {
            state[0][l] = state[0][l].wrapping_add(a[l]);
            state[1][l] = state[1][l].wrapping_add(b[l]);
            state[2][l] = state[2][l].wrapping_add(c[l]);
            state[3][l] = state[3][l].wrapping_add(d[l]);
            state[4][l] = state[4][l].wrapping_add(e[l]);
            state[5][l] = state[5][l].wrapping_add(f[l]);
            state[6][l] = state[6][l].wrapping_add(g[l]);
            state[7][l] = state[7][l].wrapping_add(h[l]);
        }
    }

    #[inline(always)]
    fn adrs_m0_portable(layer: u8, tree: u64, adrs_type: u8, keypair: u32) -> [u32; 4] {
        let w0 = ((layer as u32) << 24) | ((tree >> 40) as u32);
        let w1 = (tree >> 8) as u32;
        let w2 = (((tree & 0xFF) as u32) << 24) | ((adrs_type as u32) << 16) | (keypair >> 16);
        let w3 = (keypair & 0xFFFF) << 16;
        [w0, w1, w2, w3]
    }

    #[inline(always)]
    fn unpack_nodes4(s0: V4, s1: V4, s2: V4, s3: V4) -> [Node; 4] {
        [
            [s0[0], s1[0], s2[0], s3[0]],
            [s0[1], s1[1], s2[1], s3[1]],
            [s0[2], s1[2], s2[2], s3[2]],
            [s0[3], s1[3], s2[3], s3[3]],
        ]
    }

    #[inline(always)]
    fn pack_nodes4(nodes: [Node; 4]) -> [V4; 4] {
        [
            [nodes[0][0], nodes[1][0], nodes[2][0], nodes[3][0]],
            [nodes[0][1], nodes[1][1], nodes[2][1], nodes[3][1]],
            [nodes[0][2], nodes[1][2], nodes[2][2], nodes[3][2]],
            [nodes[0][3], nodes[1][3], nodes[2][3], nodes[3][3]],
        ]
    }

    impl Sha256Midstate {
        pub fn from_pk_seed(pk_seed: &[u8; 16]) -> Self {
            let mut st = SHA256_IV;
            let mut words = [0u32; 16];
            for i in 0..4 {
                words[i] = u32::from_be_bytes(pk_seed[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            super::compress_block_portable(&mut st, &words);
            Self {
                abcd: [st[0], st[1], st[2], st[3]],
                efgh: [st[4], st[5], st[6], st[7]],
            }
        }

        #[inline(always)]
        fn state(&self) -> [u32; 8] {
            [
                self.abcd[0], self.abcd[1], self.abcd[2], self.abcd[3],
                self.efgh[0], self.efgh[1], self.efgh[2], self.efgh[3],
            ]
        }

        #[inline(always)]
        fn state4(&self) -> [V4; 8] {
            [
                [self.abcd[0]; 4],
                [self.abcd[1]; 4],
                [self.abcd[2]; 4],
                [self.abcd[3]; 4],
                [self.efgh[0]; 4],
                [self.efgh[1]; 4],
                [self.efgh[2]; 4],
                [self.efgh[3]; 4],
            ]
        }

        #[inline(always)]
        fn hash_f_4way_raw(&self, m0: [V4; 4], w6: V4, w7: V4, inp: [V4; 4]) -> [V4; 4] {
            let mut st = self.state4();
            let w = [
                m0[0],
                m0[1],
                m0[2],
                or4(m0[3], shr16(w6)),
                shl16_or_shr16(w6, w7),
                shl16_or_shr16(w7, inp[0]),
                shl16_or_shr16(inp[0], inp[1]),
                shl16_or_shr16(inp[1], inp[2]),
                shl16_or_shr16(inp[2], inp[3]),
                shl16_or_k(inp[3], 0x8000),
                [0; 4],
                [0; 4],
                [0; 4],
                [0; 4],
                [0; 4],
                [816; 4],
            ];
            compress_block_4way(&mut st, &w);
            [st[0], st[1], st[2], st[3]]
        }

        pub fn hash_f(&self, m0: [u32; 4], word6: u32, word7: u32, input: Node) -> Node {
            let mut st = self.state();
            let w = [
                m0[0], m0[1], m0[2], m0[3] | (word6 >> 16),
                (word6 << 16) | (word7 >> 16),
                (word7 << 16) | (input[0] >> 16),
                (input[0] << 16) | (input[1] >> 16),
                (input[1] << 16) | (input[2] >> 16),
                (input[2] << 16) | (input[3] >> 16),
                (input[3] << 16) | 0x8000,
                0, 0, 0, 0, 0, 816,
            ];
            super::compress_block_portable(&mut st, &w);
            [st[0], st[1], st[2], st[3]]
        }

        pub fn hash_h(&self, m0: [u32; 4], height: u32, tree_idx: u32, left: Node, right: Node) -> Node {
            let mut st = self.state();
            let w = [
                m0[0], m0[1], m0[2], m0[3] | (height >> 16),
                (height << 16) | (tree_idx >> 16),
                (tree_idx << 16) | (left[0] >> 16),
                (left[0] << 16) | (left[1] >> 16),
                (left[1] << 16) | (left[2] >> 16),
                (left[2] << 16) | (left[3] >> 16),
                (left[3] << 16) | (right[0] >> 16),
                (right[0] << 16) | (right[1] >> 16),
                (right[1] << 16) | (right[2] >> 16),
                (right[2] << 16) | (right[3] >> 16),
                (right[3] << 16) | 0x8000,
                0, 944,
            ];
            super::compress_block_portable(&mut st, &w);
            [st[0], st[1], st[2], st[3]]
        }

        pub fn hash_h_4way(&self, m0: [u32; 4], height: u32, base_idx: u32, pairs: &[Node]) -> [Node; 4] {
            self.hash_h_4way_var(
                m0,
                height,
                [base_idx, base_idx + 1, base_idx + 2, base_idx + 3],
                [pairs[0], pairs[2], pairs[4], pairs[6]],
                [pairs[1], pairs[3], pairs[5], pairs[7]],
            )
        }

        pub fn hash_f_4way_var(
            &self,
            m0: [u32; 4],
            word6: [u32; 4],
            word7: [u32; 4],
            inputs: [Node; 4],
        ) -> [Node; 4] {
            let out = self.hash_f_4way_raw(
                [[m0[0]; 4], [m0[1]; 4], [m0[2]; 4], [m0[3]; 4]],
                word6,
                word7,
                pack_nodes4(inputs),
            );
            unpack_nodes4(out[0], out[1], out[2], out[3])
        }

        pub fn hash_h_4way_var(
            &self,
            m0: [u32; 4],
            height: u32,
            tree_idx: [u32; 4],
            lefts: [Node; 4],
            rights: [Node; 4],
        ) -> [Node; 4] {
            let l = pack_nodes4(lefts);
            let r = pack_nodes4(rights);
            let h = [height; 4];
            let mut st = self.state4();
            let w = [
                [m0[0]; 4],
                [m0[1]; 4],
                [m0[2]; 4],
                [m0[3] | (height >> 16); 4],
                shl16_or_shr16(h, tree_idx),
                shl16_or_shr16(tree_idx, l[0]),
                shl16_or_shr16(l[0], l[1]),
                shl16_or_shr16(l[1], l[2]),
                shl16_or_shr16(l[2], l[3]),
                shl16_or_shr16(l[3], r[0]),
                shl16_or_shr16(r[0], r[1]),
                shl16_or_shr16(r[1], r[2]),
                shl16_or_shr16(r[2], r[3]),
                shl16_or_k(r[3], 0x8000),
                [0; 4],
                [944; 4],
            ];
            compress_block_4way(&mut st, &w);
            unpack_nodes4(st[0], st[1], st[2], st[3])
        }

        pub fn wots_pk_from_sig_fast(
            &self,
            sig: &[Node; 35],
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> Node {
            let m0_hash = adrs_m0_portable(layer, tree, 0, leaf);
            let mut ends = *sig;
            let mut c = 0usize;
            while c < 35 {
                let batch = (35 - c).min(4);
                let mut cs = [0u32; 4];
                let mut ls = [15u8; 4];
                let mut v = [[0u32; 4]; 4];
                let mut min_l = 15u8;
                for k in 0..4 {
                    let ci = c + k.min(batch - 1);
                    cs[k] = ci as u32;
                    ls[k] = lens[ci];
                    if ls[k] < min_l {
                        min_l = ls[k];
                    }
                    v[0][k] = sig[ci][0];
                    v[1][k] = sig[ci][1];
                    v[2][k] = sig[ci][2];
                    v[3][k] = sig[ci][3];
                }
                for s in min_l..15 {
                    let out = self.hash_f_4way_raw(
                        [[m0_hash[0]; 4], [m0_hash[1]; 4], [m0_hash[2]; 4], [m0_hash[3]; 4]],
                        cs,
                        [s as u32; 4],
                        v,
                    );
                    for k in 0..4 {
                        if s >= ls[k] {
                            v[0][k] = out[0][k];
                            v[1][k] = out[1][k];
                            v[2][k] = out[2][k];
                            v[3][k] = out[3][k];
                        }
                    }
                }
                for k in 0..batch {
                    ends[c + k] = [v[0][k], v[1][k], v[2][k], v[3][k]];
                }
                c += batch;
            }
            let mut adrs_c = [0u8; 22];
            adrs_c[0] = layer;
            adrs_c[1..9].copy_from_slice(&tree.to_be_bytes());
            adrs_c[9] = 1;
            adrs_c[10..14].copy_from_slice(&leaf.to_be_bytes());
            self.hash_tl_nodes(adrs_c, &ends)
        }

        pub fn wots_sign_fast(
            &self,
            sk_seed: Node,
            lens: &[u8; 35],
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [Node; 35] {
            let m0_prf = adrs_m0_portable(layer, tree, 5, leaf);
            let m0_hash = adrs_m0_portable(layer, tree, 0, leaf);
            let mut sig = [[0u32; 4]; 35];
            let sk = [[sk_seed[0]; 4], [sk_seed[1]; 4], [sk_seed[2]; 4], [sk_seed[3]; 4]];

            let mut c = 0usize;
            while c < 35 {
                let batch = (35 - c).min(4);
                let mut cs = [0u32; 4];
                let mut ls = [0u8; 4];
                let mut max_l = 0u8;
                for k in 0..4 {
                    let ci = c + k.min(batch - 1);
                    cs[k] = ci as u32;
                    ls[k] = lens[ci];
                    if ls[k] > max_l {
                        max_l = ls[k];
                    }
                }
                let mut v = self.hash_f_4way_raw(
                    [[m0_prf[0]; 4], [m0_prf[1]; 4], [m0_prf[2]; 4], [m0_prf[3]; 4]],
                    cs,
                    [0; 4],
                    sk,
                );
                for k in 0..batch {
                    if ls[k] == 0 {
                        sig[c + k] = [v[0][k], v[1][k], v[2][k], v[3][k]];
                    }
                }
                for s in 0..max_l {
                    v = self.hash_f_4way_raw(
                        [[m0_hash[0]; 4], [m0_hash[1]; 4], [m0_hash[2]; 4], [m0_hash[3]; 4]],
                        cs,
                        [s as u32; 4],
                        v,
                    );
                    for k in 0..batch {
                        if ls[k] == s + 1 {
                            sig[c + k] = [v[0][k], v[1][k], v[2][k], v[3][k]];
                        }
                    }
                }
                c += batch;
            }
            sig
        }

        pub fn fors_verify_4trees_fast(
            &self,
            m0_fors: [u32; 4],
            height: usize,
            mut idxs: [u32; 4],
            sks: [Node; 4],
            sig: &[u8],
            base_pos: [usize; 4],
        ) -> [Node; 4] {
            let mut nodes = self.hash_f_4way_var(m0_fors, [0; 4], idxs, sks);
            for h in 1..=height {
                let mut lefts = [[0u32; 4]; 4];
                let mut rights = [[0u32; 4]; 4];
                for l in 0..4 {
                    let a_off = base_pos[l] + h * 16;
                    let auth = bytes_to_node(sig[a_off..a_off + 16].try_into().unwrap());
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
                nodes = self.hash_h_4way_var(m0_fors, h as u32, idxs, lefts, rights);
            }
            nodes
        }

        pub fn wots_chain_table(
            &self,
            sk_seed: Node,
            layer: u8,
            tree: u64,
            leaf: u32,
        ) -> [[Node; 16]; 35] {
            let m0_prf = adrs_m0_portable(layer, tree, 5, leaf);
            let m0_hash = adrs_m0_portable(layer, tree, 0, leaf);
            let mut table = [[[0u32; 4]; 16]; 35];
            let sk = [[sk_seed[0]; 4], [sk_seed[1]; 4], [sk_seed[2]; 4], [sk_seed[3]; 4]];

            let mut c = 0usize;
            while c < 35 {
                let batch = (35 - c).min(4);
                let cs = [
                    c as u32,
                    (c + 1.min(batch - 1)) as u32,
                    (c + 2.min(batch - 1)) as u32,
                    (c + 3.min(batch - 1)) as u32,
                ];
                let mut v = self.hash_f_4way_raw(
                    [[m0_prf[0]; 4], [m0_prf[1]; 4], [m0_prf[2]; 4], [m0_prf[3]; 4]],
                    cs,
                    [0; 4],
                    sk,
                );
                for k in 0..batch {
                    table[c + k][0] = [v[0][k], v[1][k], v[2][k], v[3][k]];
                }
                for s in 0..15usize {
                    v = self.hash_f_4way_raw(
                        [[m0_hash[0]; 4], [m0_hash[1]; 4], [m0_hash[2]; 4], [m0_hash[3]; 4]],
                        cs,
                        [s as u32; 4],
                        v,
                    );
                    for k in 0..batch {
                        table[c + k][s + 1] = [v[0][k], v[1][k], v[2][k], v[3][k]];
                    }
                }
                c += batch;
            }
            table
        }

        pub fn wots_pkgen(&self, sk_seed: Node, layer: u8, tree: u64, keypair: u32) -> Node {
            let table = self.wots_chain_table(sk_seed, layer, tree, keypair);
            let mut ends = [[0u32; 4]; 35];
            for c in 0..35usize {
                ends[c] = table[c][15];
            }
            let mut adrs_c = [0u8; 22];
            adrs_c[0] = layer;
            adrs_c[1..9].copy_from_slice(&tree.to_be_bytes());
            adrs_c[9] = 1;
            adrs_c[10..14].copy_from_slice(&keypair.to_be_bytes());
            self.hash_tl_nodes(adrs_c, &ends)
        }

        /// 4-way SoA `T_35` over 4 consecutive WOTS+ leaves (`base_kp..base_kp+4`).
        fn hash_tl35_4leaves(&self, layer: u8, tree: u64, base_kp: u32, ends: &[[V4; 4]; 35]) -> [Node; 4] {
            let mut st = self.state4();
            let w0 = [((layer as u32) << 24) | ((tree >> 40) as u32); 4];
            let w1 = [(tree >> 8) as u32; 4];
            let kps = [base_kp, base_kp + 1, base_kp + 2, base_kp + 3];
            let w2 = [
                (((tree & 0xFF) as u32) << 24) | (1u32 << 16) | (kps[0] >> 16),
                (((tree & 0xFF) as u32) << 24) | (1u32 << 16) | (kps[1] >> 16),
                (((tree & 0xFF) as u32) << 24) | (1u32 << 16) | (kps[2] >> 16),
                (((tree & 0xFF) as u32) << 24) | (1u32 << 16) | (kps[3] >> 16),
            ];
            let w3 = [
                (kps[0] & 0xFFFF) << 16,
                (kps[1] & 0xFFFF) << 16,
                (kps[2] & 0xFFFF) << 16,
                (kps[3] & 0xFFFF) << 16,
            ];

            // Stream 140 u32 words (35 * 4) shifted by +22 bytes (5 words + 16 bits):
            // total payload = 22 + 560 = 582 bytes (+64 midstate = 646 bytes = 5168 bits) -> 10 blocks.
            let mut blk = [[0u32; 4]; 16];
            blk[0] = w0;
            blk[1] = w1;
            blk[2] = w2;
            blk[3] = w3;
            blk[4] = [0; 4];
            let mut carry = [0u32; 4]; // upper 16 bits at byte 20..22 are 0
            let mut wi = 5usize;

            for node in ends {
                for &word in node {
                    blk[wi] = shl16_or_shr16(carry, word);
                    carry = word;
                    wi += 1;
                    if wi == 16 {
                        compress_block_4way(&mut st, &blk);
                        wi = 0;
                    }
                }
            }
            // Final partial word: remaining 16 bits of last word + 0x8000 padding, then zeros + bitlen 5168.
            blk[wi] = shl16_or_k(carry, 0x8000);
            wi += 1;
            while wi < 15 {
                blk[wi] = [0; 4];
                wi += 1;
            }
            blk[15] = [5168; 4];
            compress_block_4way(&mut st, &blk);
            unpack_nodes4(st[0], st[1], st[2], st[3])
        }

        fn wots_pkgen_4leaves_inner(
            &self,
            sk_seed: Node,
            layer: u8,
            tree: u64,
            base_kp: u32,
            mut capture: Option<(usize, &mut [[Node; 16]; 35])>,
        ) -> [Node; 4] {
            let m0_0 = [((layer as u32) << 24) | ((tree >> 40) as u32); 4];
            let m0_1 = [(tree >> 8) as u32; 4];
            let kps = [base_kp, base_kp + 1, base_kp + 2, base_kp + 3];
            let m0_2_prf = [
                (((tree & 0xFF) as u32) << 24) | (5u32 << 16) | (kps[0] >> 16),
                (((tree & 0xFF) as u32) << 24) | (5u32 << 16) | (kps[1] >> 16),
                (((tree & 0xFF) as u32) << 24) | (5u32 << 16) | (kps[2] >> 16),
                (((tree & 0xFF) as u32) << 24) | (5u32 << 16) | (kps[3] >> 16),
            ];
            let m0_2_hash = [
                (((tree & 0xFF) as u32) << 24) | (kps[0] >> 16),
                (((tree & 0xFF) as u32) << 24) | (kps[1] >> 16),
                (((tree & 0xFF) as u32) << 24) | (kps[2] >> 16),
                (((tree & 0xFF) as u32) << 24) | (kps[3] >> 16),
            ];
            let m0_3 = [
                (kps[0] & 0xFFFF) << 16,
                (kps[1] & 0xFFFF) << 16,
                (kps[2] & 0xFFFF) << 16,
                (kps[3] & 0xFFFF) << 16,
            ];
            let sk = [[sk_seed[0]; 4], [sk_seed[1]; 4], [sk_seed[2]; 4], [sk_seed[3]; 4]];
            let mut ends = [[[0u32; 4]; 4]; 35];

            for c in 0..35usize {
                let cv = [c as u32; 4];
                let mut v = self.hash_f_4way_raw([m0_0, m0_1, m0_2_prf, m0_3], cv, [0; 4], sk);
                if let Some((lane, ref mut tbl)) = capture {
                    tbl[c][0] = [v[0][lane], v[1][lane], v[2][lane], v[3][lane]];
                }
                for s in 0..15usize {
                    v = self.hash_f_4way_raw([m0_0, m0_1, m0_2_hash, m0_3], cv, [s as u32; 4], v);
                    if let Some((lane, ref mut tbl)) = capture {
                        tbl[c][s + 1] = [v[0][lane], v[1][lane], v[2][lane], v[3][lane]];
                    }
                }
                ends[c] = v;
            }
            self.hash_tl35_4leaves(layer, tree, base_kp, &ends)
        }

        pub fn wots_pkgen_4leaves(&self, sk_seed: Node, layer: u8, tree: u64, base_kp: u32) -> [Node; 4] {
            self.wots_pkgen_4leaves_inner(sk_seed, layer, tree, base_kp, None)
        }

        pub fn wots_pkgen_4leaves_capture(
            &self,
            sk_seed: Node,
            layer: u8,
            tree: u64,
            base_kp: u32,
            capture_lane: usize,
            out_table: &mut [[Node; 16]; 35],
        ) -> [Node; 4] {
            self.wots_pkgen_4leaves_inner(sk_seed, layer, tree, base_kp, Some((capture_lane, out_table)))
        }

        pub fn wots_pkgen_16leaves(
            &self,
            sk_seed: Node,
            layer: u8,
            tree: u64,
            base_kp: u32,
            mut capture: Option<(usize, &mut [[Node; 16]; 35])>,
        ) -> [Node; 16] {
            let mut out = [[0u32; 4]; 16];
            for chunk in 0..4usize {
                let cap = match capture {
                    Some((lane, ref mut tbl)) if lane / 4 == chunk => Some((lane % 4, &mut **tbl)),
                    _ => None,
                };
                let res = self.wots_pkgen_4leaves_inner(sk_seed, layer, tree, base_kp + (chunk * 4) as u32, cap);
                out[chunk * 4..chunk * 4 + 4].copy_from_slice(&res);
            }
            out
        }

        fn fors_subtree_le9(
            &self,
            sk_seed: Node,
            m0: ([u32; 4], [u32; 4]),
            height: usize,
            base_idx: u32,
            target_local: Option<usize>,
            out: (&mut [Node], &mut Node),
        ) -> Node {
            let (m0_prf, m0_tree) = m0;
            let (auth_out, target_sk_out) = out;
            let num_leaves = 1usize << height;
            let mut level = [[0u32; 4]; 512];
            let sk = [[sk_seed[0]; 4], [sk_seed[1]; 4], [sk_seed[2]; 4], [sk_seed[3]; 4]];
            let mut i = 0usize;
            while i < num_leaves {
                let idxs = [
                    base_idx + i as u32,
                    base_idx + (i + 1) as u32,
                    base_idx + (i + 2) as u32,
                    base_idx + (i + 3) as u32,
                ];
                let sk4 = self.hash_f_4way_raw(
                    [[m0_prf[0]; 4], [m0_prf[1]; 4], [m0_prf[2]; 4], [m0_prf[3]; 4]],
                    [0; 4],
                    idxs,
                    sk,
                );
                if let Some(t) = target_local && t >= i && t < i + 4 {
                    let lane = t - i;
                    *target_sk_out = [sk4[0][lane], sk4[1][lane], sk4[2][lane], sk4[3][lane]];
                }
                let lf4 = self.hash_f_4way_raw(
                    [[m0_tree[0]; 4], [m0_tree[1]; 4], [m0_tree[2]; 4], [m0_tree[3]; 4]],
                    [0; 4],
                    idxs,
                    sk4,
                );
                let nodes = unpack_nodes4(lf4[0], lf4[1], lf4[2], lf4[3]);
                level[i..i + 4].copy_from_slice(&nodes);
                i += 4;
            }
            let mut width = num_leaves;
            let mut idx_opt = target_local;
            let mut level_base = base_idx;
            for (h_idx, auth_slot) in auth_out.iter_mut().enumerate().take(height) {
                if let Some(ref mut idx) = idx_opt {
                    *auth_slot = level[*idx ^ 1];
                    *idx >>= 1;
                }
                let next_len = width >> 1;
                level_base >>= 1;
                let h = (h_idx + 1) as u32;
                let mut p = 0usize;
                while p + 4 <= next_len {
                    let out = self.hash_h_4way(m0_tree, h, level_base + p as u32, &level[2 * p..2 * p + 8]);
                    level[p..p + 4].copy_from_slice(&out);
                    p += 4;
                }
                while p < next_len {
                    level[p] = self.hash_h(m0_tree, h, level_base + p as u32, level[2 * p], level[2 * p + 1]);
                    p += 1;
                }
                width = next_len;
            }
            level[0]
        }

        pub fn fors_tree_stack(
            &self,
            sk_seed: Node,
            m0_prf: [u32; 4],
            m0_tree: [u32; 4],
            height: usize,
            base_idx: u32,
            target_local: u32,
        ) -> (Node, [Node; 12], Node) {
            let mut auth = [[0u32; 4]; 12];
            let mut target_sk = [0u32; 4];
            if height <= 9 {
                let root = self.fors_subtree_le9(
                    sk_seed,
                    (m0_prf, m0_tree),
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
            let mut subroots = [[0u32; 4]; 8];
            for (s, slot) in subroots.iter_mut().enumerate().take(num_sub) {
                let tgt = if s == target_sub {
                    Some((target_local as usize) & 511)
                } else {
                    None
                };
                *slot = self.fors_subtree_le9(
                    sk_seed,
                    (m0_prf, m0_tree),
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
                if next_len >= 4 {
                    let mut p = 0usize;
                    while p + 4 <= next_len {
                        let out = self.hash_h_4way(m0_tree, h as u32, level_base + p as u32, &subroots[2 * p..2 * p + 8]);
                        subroots[p..p + 4].copy_from_slice(&out);
                        p += 4;
                    }
                } else {
                    for p in 0..next_len {
                        subroots[p] = self.hash_h(
                            m0_tree,
                            h as u32,
                            level_base + p as u32,
                            subroots[2 * p],
                            subroots[2 * p + 1],
                        );
                    }
                }
                width = next_len;
                idx >>= 1;
            }
            (target_sk, auth, subroots[0])
        }

        pub fn fors_4leaves(
            &self,
            sk_seed: Node,
            m0_prf: [u32; 4],
            m0_tree: [u32; 4],
            base_idx: u32,
            target_idx: u32,
            out_target_sk: &mut Option<Node>,
        ) -> [Node; 4] {
            let idxs = [base_idx, base_idx + 1, base_idx + 2, base_idx + 3];
            let sk = [[sk_seed[0]; 4], [sk_seed[1]; 4], [sk_seed[2]; 4], [sk_seed[3]; 4]];
            let sk4 = self.hash_f_4way_raw(
                [[m0_prf[0]; 4], [m0_prf[1]; 4], [m0_prf[2]; 4], [m0_prf[3]; 4]],
                [0; 4],
                idxs,
                sk,
            );
            if target_idx >= base_idx && target_idx < base_idx + 4 {
                let lane = (target_idx - base_idx) as usize;
                *out_target_sk = Some([sk4[0][lane], sk4[1][lane], sk4[2][lane], sk4[3][lane]]);
            }
            let lf4 = self.hash_f_4way_raw(
                [[m0_tree[0]; 4], [m0_tree[1]; 4], [m0_tree[2]; 4], [m0_tree[3]; 4]],
                [0; 4],
                idxs,
                sk4,
            );
            unpack_nodes4(lf4[0], lf4[1], lf4[2], lf4[3])
        }

        pub fn hash_tl_nodes(&self, adrs_c: [u8; 22], nodes: &[Node]) -> Node {
            let mut buf = [0u8; 640];
            buf[..22].copy_from_slice(&adrs_c);
            let mut pos = 22usize;
            for node in nodes {
                buf[pos..pos + 16].copy_from_slice(&node_to_bytes(*node));
                pos += 16;
            }
            let total_bits: u64 = ((64 + pos) as u64) * 8;
            buf[pos] = 0x80;
            let blocks = (pos + 1 + 8).div_ceil(64);
            let end = blocks * 64;
            buf[end - 8..end].copy_from_slice(&total_bits.to_be_bytes());
            let mut st = self.state();
            for b in 0..blocks {
                let mut words = [0u32; 16];
                for (i, word) in words.iter_mut().enumerate() {
                    let o = b * 64 + i * 4;
                    *word = u32::from_be_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
                }
                super::compress_block_portable(&mut st, &words);
            }
            [st[0], st[1], st[2], st[3]]
        }
    }
}
