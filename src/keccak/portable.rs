//! Portable pure-Rust Keccak-f[1600] backend (fallback for non-aarch64/non-x86_64).

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod impl_portable {
    use super::{ShakeContext, ShakeNode, bytes_to_shake_node, shake_adrs_lanes};
    use crate::params::{ADRS_WOTS_HASH, ADRS_WOTS_PK, ADRS_WOTS_PRF};

    impl ShakeContext {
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

        pub fn wots_pkgen_1leaf(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> ShakeNode {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut ends = [[0u64; 2]; 35];
            for c in 0..35u32 {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c, 0, sk_seed);
                for s in 0..15u32 {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c, s, v);
                }
                ends[c as usize] = v;
            }
            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }

        pub fn wots_chain_table(&self, sk_seed: ShakeNode, layer: u8, tree: u64, leaf: u32) -> [[ShakeNode; 16]; 35] {
            let prf = shake_adrs_lanes(layer, tree, ADRS_WOTS_PRF, leaf, 0, 0);
            let hash = shake_adrs_lanes(layer, tree, ADRS_WOTS_HASH, leaf, 0, 0);
            let mut tbl = [[[0u64; 2]; 16]; 35];
            for c in 0..35u32 {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c, 0, sk_seed);
                tbl[c as usize][0] = v;
                for s in 0..15u32 {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c, s, v);
                    tbl[c as usize][s as usize + 1] = v;
                }
            }
            tbl
        }

        pub fn wots_pkgen_3leaves(&self, sk_seed: ShakeNode, layer: u8, tree: u64, base_leaf: u32) -> [ShakeNode; 3] {
            [
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf),
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 1),
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 2),
            ]
        }

        pub fn wots_pkgen_2leaves(
            &self,
            sk_seed: ShakeNode,
            layer: u8,
            tree: u64,
            base_leaf: u32,
            capture: Option<(usize, &mut [[ShakeNode; 16]; 35])>,
        ) -> [ShakeNode; 2] {
            if let Some((cap_lane, tbl)) = capture {
                *tbl = self.wots_chain_table(sk_seed, layer, tree, base_leaf + cap_lane as u32);
            }
            [
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf),
                self.wots_pkgen_1leaf(sk_seed, layer, tree, base_leaf + 1),
            ]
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
            *out_table = self.wots_chain_table(sk_seed, layer, tree, base_leaf + capture_lane as u32);
            self.wots_pkgen_3leaves(sk_seed, layer, tree, base_leaf)
        }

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
            for c in 0..35usize {
                let mut v = sig[c];
                for s in lens[c]..15 {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c as u32, s as u32, v);
                }
                ends[c] = v;
            }
            self.hash_tl_nodes(shake_adrs_lanes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
        }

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
            for c in 0..35usize {
                let mut v = self.hash_f([prf[0], prf[1], prf[2]], c as u32, 0, sk_seed);
                for s in 0..lens[c] {
                    v = self.hash_f([hash[0], hash[1], hash[2]], c as u32, s as u32, v);
                }
                sig[c] = v;
            }
            sig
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
            let num_leaves = 1usize << height;
            let mut level = vec![[0u64; 2]; num_leaves];
            let mut target_sk = [0u64; 2];
            for i in 0..num_leaves {
                let idx = base_idx + i as u32;
                let sk = self.hash_f(adrs_prf, 0, idx, sk_seed);
                if i == target_local as usize {
                    target_sk = sk;
                }
                level[i] = self.hash_f(adrs_tree, 0, idx, sk);
            }
            let mut auth = [[0u64; 2]; 12];
            let mut idx = target_local as usize;
            let mut level_base = base_idx;
            for h in 1..=height {
                auth[h - 1] = level[idx ^ 1];
                let next_len = level.len() / 2;
                level_base >>= 1;
                let mut next = vec![[0u64; 2]; next_len];
                for p in 0..next_len {
                    next[p] = self.hash_h(adrs_tree, h as u32, level_base + p as u32, level[2 * p], level[2 * p + 1]);
                }
                level = next;
                idx >>= 1;
            }
            (target_sk, auth, level[0])
        }

        /// Zero-allocation in-place XMSS Merkle reduction.
        pub fn xmss_merkle_inplace(
            &self,
            adrs02: [u64; 3],
            hp: usize,
            target_leaf: usize,
            leaves: &mut [ShakeNode],
            auth_out: &mut [ShakeNode],
        ) -> ShakeNode {
            let mut width = leaves.len();
            let mut idx = target_leaf;
            for (h_idx, slot) in auth_out.iter_mut().enumerate().take(hp) {
                *slot = leaves[idx ^ 1];
                let next_len = width >> 1;
                let h = (h_idx + 1) as u32;
                for p in 0..next_len {
                    leaves[p] = self.hash_h(adrs02, h, p as u32, leaves[2 * p], leaves[2 * p + 1]);
                }
                width = next_len;
                idx >>= 1;
            }
            leaves[0]
        }

        /// Zero-allocation in-place Merkle reduction for a subtree starting at `base_idx`.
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
                for p in 0..next_len {
                    leaves[p] = self.hash_h(adrs02, h, level_base + p as u32, leaves[2 * p], leaves[2 * p + 1]);
                }
                width = next_len;
            }
            leaves[0]
        }

        /// Merge top 3 FORS levels (14 trees x 8 height-9 subroots).
        pub fn fors_merge_top3_14(
            &self,
            adrs_tree: [u64; 3],
            fors_indices: &[u32],
            subroots: &[ShakeNode; 14 * 8],
            auths_out: &mut [ShakeNode],
            roots_out: &mut [ShakeNode],
        ) {
            for t in 0..14usize {
                let mut nodes = [[0u64; 2]; 8];
                nodes.copy_from_slice(&subroots[t * 8..t * 8 + 8]);
                let mut idx = (fors_indices[t] >> 9) as usize;
                let mut level_base = (t as u32) << 3;
                let mut width = 8usize;
                for h in 10..=12usize {
                    auths_out[t * 12 + (h - 1)] = nodes[idx ^ 1];
                    let next_len = width >> 1;
                    level_base >>= 1;
                    for p in 0..next_len {
                        nodes[p] = self.hash_h(adrs_tree, h as u32, level_base + p as u32, nodes[2 * p], nodes[2 * p + 1]);
                    }
                    width = next_len;
                    idx >>= 1;
                }
                roots_out[t] = nodes[0];
            }
        }

        pub fn fors_verify_3trees_fast(
            &self,
            adrs_tree: [u64; 3],
            height: usize,
            mut idxs: [u32; 3],
            sks: [ShakeNode; 3],
            sig: &[u8],
            base_pos: [usize; 3],
        ) -> [ShakeNode; 3] {
            let mut nodes = [
                self.hash_f(adrs_tree, 0, idxs[0], sks[0]),
                self.hash_f(adrs_tree, 0, idxs[1], sks[1]),
                self.hash_f(adrs_tree, 0, idxs[2], sks[2]),
            ];
            for h in 1..=height {
                for l in 0..3 {
                    let a_off = base_pos[l] + h * 16;
                    let auth = bytes_to_shake_node(sig[a_off..a_off + 16].try_into().unwrap());
                    let is_right = (idxs[l] & 1) == 1;
                    idxs[l] >>= 1;
                    nodes[l] = if is_right {
                        self.hash_h(adrs_tree, h as u32, idxs[l], auth, nodes[l])
                    } else {
                        self.hash_h(adrs_tree, h as u32, idxs[l], nodes[l], auth)
                    };
                }
            }
            nodes
        }
    }

}
