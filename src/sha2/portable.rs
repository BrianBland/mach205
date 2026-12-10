//! Portable pure-Rust SHA-256 backend (fallback for non-aarch64/non-x86_64 and runtime CPU fallback).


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

/// Pure-Rust one-shot SHA-256 over arbitrary byte slices (used on non-aarch64 targets).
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

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod impl_portable {
    use super::{Node, SHA256_IV, Sha256Midstate, node_to_bytes};

    #[inline(always)]
    fn compress_block(state: &mut [u32; 8], words: [u32; 16]) {
        super::compress_block_portable(state, &words);
    }

    #[inline(always)]
    fn adrs_m0_portable(layer: u8, tree: u64, adrs_type: u8, keypair: u32) -> [u32; 4] {
        let w0 = ((layer as u32) << 24) | ((tree >> 40) as u32);
        let w1 = (tree >> 8) as u32;
        let w2 = (((tree & 0xFF) as u32) << 24) | ((adrs_type as u32) << 16) | (keypair >> 16);
        let w3 = (keypair & 0xFFFF) << 16;
        [w0, w1, w2, w3]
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
            compress_block(&mut st, w);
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
            compress_block(&mut st, w);
            [st[0], st[1], st[2], st[3]]
        }

        pub fn hash_h_4way(&self, m0: [u32; 4], height: u32, base_idx: u32, pairs: &[Node]) -> [Node; 4] {
            [
                self.hash_h(m0, height, base_idx, pairs[0], pairs[1]),
                self.hash_h(m0, height, base_idx + 1, pairs[2], pairs[3]),
                self.hash_h(m0, height, base_idx + 2, pairs[4], pairs[5]),
                self.hash_h(m0, height, base_idx + 3, pairs[6], pairs[7]),
            ]
        }

        pub fn hash_f_4way_var(
            &self,
            m0: [u32; 4],
            word6: [u32; 4],
            word7: [u32; 4],
            inputs: [Node; 4],
        ) -> [Node; 4] {
            [
                self.hash_f(m0, word6[0], word7[0], inputs[0]),
                self.hash_f(m0, word6[1], word7[1], inputs[1]),
                self.hash_f(m0, word6[2], word7[2], inputs[2]),
                self.hash_f(m0, word6[3], word7[3], inputs[3]),
            ]
        }

        pub fn hash_h_4way_var(
            &self,
            m0: [u32; 4],
            height: u32,
            tree_idx: [u32; 4],
            lefts: [Node; 4],
            rights: [Node; 4],
        ) -> [Node; 4] {
            [
                self.hash_h(m0, height, tree_idx[0], lefts[0], rights[0]),
                self.hash_h(m0, height, tree_idx[1], lefts[1], rights[1]),
                self.hash_h(m0, height, tree_idx[2], lefts[2], rights[2]),
                self.hash_h(m0, height, tree_idx[3], lefts[3], rights[3]),
            ]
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
            for c in 0..35usize {
                let mut x = sig[c];
                for s in lens[c]..15 {
                    x = self.hash_f(m0_hash, c as u32, s as u32, x);
                }
                ends[c] = x;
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
            for c in 0..35usize {
                let mut x = self.hash_f(m0_prf, c as u32, 0, sk_seed);
                for s in 0..lens[c] {
                    x = self.hash_f(m0_hash, c as u32, s as u32, x);
                }
                sig[c] = x;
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
                    let auth = super::bytes_to_node(sig[a_off..a_off + 16].try_into().unwrap());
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
            for c in 0..35usize {
                let mut v = self.hash_f(m0_prf, c as u32, 0, sk_seed);
                table[c][0] = v;
                for s in 0..15usize {
                    v = self.hash_f(m0_hash, c as u32, s as u32, v);
                    table[c][s + 1] = v;
                }
            }
            table
        }

        pub fn wots_pkgen(&self, sk_seed: Node, layer: u8, tree: u64, keypair: u32) -> Node {
            let m0_prf = adrs_m0_portable(layer, tree, 5, keypair);
            let m0_hash = adrs_m0_portable(layer, tree, 0, keypair);
            let mut ends = [[0u32; 4]; 35];
            for c in 0..35u32 {
                let mut v = self.hash_f(m0_prf, c, 0, sk_seed);
                for s in 0..15u32 {
                    v = self.hash_f(m0_hash, c, s, v);
                }
                ends[c as usize] = v;
            }
            let mut adrs_c = [0u8; 22];
            adrs_c[0] = layer;
            adrs_c[1..9].copy_from_slice(&tree.to_be_bytes());
            adrs_c[9] = 1;
            adrs_c[10..14].copy_from_slice(&keypair.to_be_bytes());
            self.hash_tl_nodes(adrs_c, &ends)
        }

        pub fn wots_pkgen_4leaves(&self, sk_seed: Node, layer: u8, tree: u64, base_kp: u32) -> [Node; 4] {
            [
                self.wots_pkgen(sk_seed, layer, tree, base_kp),
                self.wots_pkgen(sk_seed, layer, tree, base_kp + 1),
                self.wots_pkgen(sk_seed, layer, tree, base_kp + 2),
                self.wots_pkgen(sk_seed, layer, tree, base_kp + 3),
            ]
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
            *out_table = self.wots_chain_table(sk_seed, layer, tree, base_kp + capture_lane as u32);
            self.wots_pkgen_4leaves(sk_seed, layer, tree, base_kp)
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
            let num_leaves = 1usize << height;
            let target_global = base_idx + target_local;
            let mut leaves = vec![[0u32; 4]; num_leaves];
            let mut sk_val = None;
            let mut i = 0usize;
            while i + 4 <= num_leaves {
                let res = self.fors_4leaves(sk_seed, m0_prf, m0_tree, base_idx + i as u32, target_global, &mut sk_val);
                leaves[i..i + 4].copy_from_slice(&res);
                i += 4;
            }
            let mut auth = [[0u32; 4]; 12];
            let mut idx = target_local as usize;
            let mut level_base = base_idx;
            let mut level = leaves;
            for h in 1..=height {
                auth[h - 1] = level[idx ^ 1];
                let next_len = level.len() / 2;
                level_base >>= 1;
                let mut next = vec![[0u32; 4]; next_len];
                for p in 0..next_len {
                    next[p] = self.hash_h(m0_tree, h as u32, level_base + p as u32, level[2 * p], level[2 * p + 1]);
                }
                level = next;
                idx >>= 1;
            }
            (sk_val.expect("target inside FORS tree"), auth, level[0])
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
            let mut out = [[0u32; 4]; 4];
            for i in 0..4u32 {
                let idx = base_idx + i;
                let sk = self.hash_f(m0_prf, 0, idx, sk_seed);
                if idx == target_idx {
                    *out_target_sk = Some(sk);
                }
                out[i as usize] = self.hash_f(m0_tree, 0, idx, sk);
            }
            out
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
                for i in 0..16 {
                    let o = b * 64 + i * 4;
                    words[i] = u32::from_be_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
                }
                super::compress_block_portable(&mut st, &words);
            }
            [st[0], st[1], st[2], st[3]]
        }
    }
}
