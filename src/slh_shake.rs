//! 100% NIST FIPS 205 conforming SLH-DSA-SHAKE-128s & SLH-DSA-SHAKE-128f implementation.
//!
//! Uses 3-way hybrid (`2-way ARMv8.2 sha3 NEON` + `1-way scalar GPR`) `Keccak-f[1600]`,
//! in-flight WOTS+ chain capture, zero-allocation stack FORS trees, and optional
//! multi-layer `CachedHypertreeShake<P>` precomputation.

use core::cell::UnsafeCell;
use core::marker::PhantomData;

use crate::keccak_fast::*;
use crate::params::*;
use crate::pool::FastPool;
use crate::slh::base_2b;

struct SyncUnsafeSlice<T>(UnsafeCell<Vec<T>>);
unsafe impl<T: Send> Sync for SyncUnsafeSlice<T> {}
impl<T> SyncUnsafeSlice<T> {
    fn new(v: Vec<T>) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline(always)]
    fn ptr(&self) -> *mut T {
        unsafe { (*self.0.get()).as_mut_ptr() }
    }
    fn into_inner(self) -> Vec<T> {
        self.0.into_inner()
    }
}

/// FIPS 205 SHAKE Category-1 `PRF_msg(SK.prf, opt_rand, M') = SHAKE256(SK.prf || opt_rand || M', 16)`.
pub fn prf_msg_shake(sk_prf: &[u8; N], opt_rand: &[u8; N], ctx: &[u8], msg: &[u8]) -> [u8; N] {
    assert!(ctx.len() <= 255);
    let prefix = [0u8, ctx.len() as u8];
    let mut out = [0u8; N];
    shake256_xof(&[sk_prf, opt_rand, &prefix, ctx, msg], &mut out);
    out
}

/// FIPS 205 SHAKE Category-1 `H_msg(R, PK.seed, PK.root, M') = SHAKE256(R || PK.seed || PK.root || M', M)`.
pub fn h_msg_shake<const M: usize>(
    r: &[u8; N],
    pk_seed: &[u8; N],
    pk_root: &[u8; N],
    ctx: &[u8],
    msg: &[u8],
) -> [u8; M] {
    assert!(ctx.len() <= 255);
    let prefix = [0u8, ctx.len() as u8];
    let mut out = [0u8; M];
    shake256_xof(&[r, pk_seed, pk_root, &prefix, ctx, msg], &mut out);
    out
}

#[inline]
pub fn wots_lengths_shake(msg: ShakeNode) -> [u8; LEN] {
    let bytes = shake_node_to_bytes(msg);
    let mut lens = [0u8; LEN];
    let mut csum = 0u32;
    for i in 0..16 {
        let hi = bytes[i] >> 4;
        let lo = bytes[i] & 0x0f;
        lens[2 * i] = hi;
        lens[2 * i + 1] = lo;
        csum += (15 - hi as u32) + (15 - lo as u32);
    }
    lens[32] = ((csum >> 8) & 0x0f) as u8;
    lens[33] = ((csum >> 4) & 0x0f) as u8;
    lens[34] = (csum & 0x0f) as u8;
    lens
}

/// Reduces `2^height` SHAKE nodes to `(root, auth_path)` using 3-way hybrid `Keccak-f[1600]`.
pub fn merkle_reduce_shake_with_auth(
    ctx: &ShakeContext,
    adrs02: [u64; 3],
    mut level: Vec<ShakeNode>,
    height: usize,
    base_leaf_idx: u32,
    target_local_idx: usize,
) -> (ShakeNode, Vec<ShakeNode>) {
    let mut auth = Vec::with_capacity(height);
    let mut idx = target_local_idx;
    let mut level_base = base_leaf_idx;

    for h in 1..=height {
        auth.push(level[idx ^ 1]);
        let next_len = level.len() / 2;
        level_base >>= 1;
        let mut next = vec![[0u64; 2]; next_len];
        let mut p = 0usize;
        while p + 3 <= next_len {
            let out = ctx.hash_h_3way(
                adrs02,
                h as u32,
                [
                    level_base + p as u32,
                    level_base + p as u32 + 1,
                    level_base + p as u32 + 2,
                ],
                [level[2 * p], level[2 * p + 2], level[2 * p + 4]],
                [level[2 * p + 1], level[2 * p + 3], level[2 * p + 5]],
            );
            next[p] = out[0];
            next[p + 1] = out[1];
            next[p + 2] = out[2];
            p += 3;
        }
        if p + 2 <= next_len {
            let out = ctx.hash_h_2way(
                adrs02,
                h as u32,
                [level_base + p as u32, level_base + p as u32 + 1],
                [level[2 * p], level[2 * p + 2]],
                [level[2 * p + 1], level[2 * p + 3]],
            );
            next[p] = out[0];
            next[p + 1] = out[1];
            p += 2;
        }
        while p < next_len {
            next[p] = ctx.hash_h(
                adrs02,
                h as u32,
                level_base + p as u32,
                level[2 * p],
                level[2 * p + 1],
            );
            p += 1;
        }
        level = next;
        idx >>= 1;
    }
    (level[0], auth)
}

#[inline]
pub(crate) fn parse_digest_shake_stack<P: Sha2Cat1Params>(
    digest: &[u8],
) -> (u64, u32, [u32; 33], [(u64, u32); 22]) {
    let ka_bytes = (P::K * P::A).div_ceil(8);
    let tree_bits = P::H - P::HP;
    let tree_bytes = tree_bits.div_ceil(8);
    let leaf_bytes = P::HP.div_ceil(8);

    let md = &digest[..ka_bytes];
    let tmp_idx_tree = &digest[ka_bytes..ka_bytes + tree_bytes];
    let tmp_idx_leaf = &digest[ka_bytes + tree_bytes..ka_bytes + tree_bytes + leaf_bytes];

    let tree_mask: u64 = if tree_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << tree_bits) - 1
    };
    let mut idx_tree = 0u64;
    for &b in tmp_idx_tree {
        idx_tree = (idx_tree << 8) | (b as u64);
    }
    idx_tree &= tree_mask;

    let leaf_mask: u64 = (1u64 << P::HP) - 1;
    let mut idx_leaf_u64 = 0u64;
    for &b in tmp_idx_leaf {
        idx_leaf_u64 = (idx_leaf_u64 << 8) | (b as u64);
    }
    let idx_leaf = (idx_leaf_u64 & leaf_mask) as u32;

    let mut fors_indices = [0u32; 33];
    base_2b(md, P::A, &mut fors_indices[..P::K]);

    let mut layers = [(0u64, 0u32); 22];
    let mut cur_tree = idx_tree;
    let mut cur_leaf = idx_leaf;
    for (j, slot) in layers.iter_mut().enumerate().take(P::D) {
        *slot = (cur_tree, cur_leaf);
        if j + 1 < P::D {
            cur_leaf = (cur_tree & leaf_mask) as u32;
            cur_tree >>= P::HP;
        }
    }
    (idx_tree, idx_leaf, fors_indices, layers)
}

/// Multi-layer precomputed top hypertree for `SLH-DSA-SHAKE-128{s,f}` (100% FIPS 205 bit-exact!).
#[derive(Clone)]
pub struct CachedHypertreeShake<P: Sha2Cat1Params> {
    depth: usize,
    layers: Vec<Vec<ShakeNode>>,
    _marker: PhantomData<P>,
}

impl<P: Sha2Cat1Params> CachedHypertreeShake<P> {
    pub fn build(sk: &ShakeSigningKey<P>, depth: usize) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(10))
            .unwrap_or(4);
        let pool = FastPool::new(threads);
        Self::build_with_pool(sk, depth, &pool)
    }

    pub fn build_with_pool(sk: &ShakeSigningKey<P>, depth: usize, pool: &FastPool) -> Self {
        assert!((1..=P::D).contains(&depth), "depth must be in 1..=D");
        let l = P::XMSS_LEAVES;
        let stride = 2 * l;
        let mut layers = Vec::with_capacity(depth);
        let mut num_trees = 1usize;

        for offset in 0..depth {
            let layer_u8 = (P::D - 1 - offset) as u8;
            let flat = SyncUnsafeSlice::new(vec![[0u64; 2]; num_trees * stride]);

            if num_trees == 1 {
                #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
                {
                    let groups = l / 8;
                    pool.run_tasks(groups, &|g: usize| {
                        let base_leaf = g * 8;
                        let res = sk.ctx.wots_pkgen_8leaves(sk.sk_seed, layer_u8, 0, base_leaf as u32, None);
                        unsafe {
                            let dst = flat.ptr().add(l + base_leaf);
                            core::ptr::copy_nonoverlapping(res.as_ptr(), dst, 8);
                        }
                    });
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
                    let groups = l.div_ceil(3);
                    pool.run_tasks(groups, &|g: usize| {
                        let base_leaf = g * 3;
                        if base_leaf + 3 <= l {
                            let res = sk.ctx.wots_pkgen_3leaves(sk.sk_seed, layer_u8, 0, base_leaf as u32);
                            unsafe {
                                let dst = flat.ptr().add(l + base_leaf);
                                *dst = res[0];
                                *dst.add(1) = res[1];
                                *dst.add(2) = res[2];
                            }
                        } else {
                            for leaf in base_leaf..l {
                                let pk = sk.ctx.wots_pkgen_1leaf(sk.sk_seed, layer_u8, 0, leaf as u32);
                                unsafe {
                                    *flat.ptr().add(l + leaf) = pk;
                                }
                            }
                        }
                    });
                }
                let mut vec = flat.into_inner();
                Self::fill_heap_internal(&sk.ctx, layer_u8, 0, &mut vec[..stride]);
                layers.push(vec);
            } else {
                pool.run_tasks(num_trees, &|tree_idx: usize| {
                    let base = tree_idx * stride;
                    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
                    {
                        let mut leaf = 0usize;
                        while leaf + 8 <= l {
                            let res = sk.ctx.wots_pkgen_8leaves(
                                sk.sk_seed,
                                layer_u8,
                                tree_idx as u64,
                                leaf as u32,
                                None,
                            );
                            unsafe {
                                let dst = flat.ptr().add(base + l + leaf);
                                core::ptr::copy_nonoverlapping(res.as_ptr(), dst, 8);
                            }
                            leaf += 8;
                        }
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        let mut leaf = 0usize;
                        while leaf + 3 <= l {
                            let res = sk.ctx.wots_pkgen_3leaves(
                                sk.sk_seed,
                                layer_u8,
                                tree_idx as u64,
                                leaf as u32,
                            );
                            unsafe {
                                let dst = flat.ptr().add(base + l + leaf);
                                *dst = res[0];
                                *dst.add(1) = res[1];
                                *dst.add(2) = res[2];
                            }
                            leaf += 3;
                        }
                        while leaf < l {
                            let pk = sk.ctx.wots_pkgen_1leaf(
                                sk.sk_seed,
                                layer_u8,
                                tree_idx as u64,
                                leaf as u32,
                            );
                            unsafe {
                                *flat.ptr().add(base + l + leaf) = pk;
                            }
                            leaf += 1;
                        }
                    }
                    unsafe {
                        let slice = core::slice::from_raw_parts_mut(flat.ptr().add(base), stride);
                        Self::fill_heap_internal(&sk.ctx, layer_u8, tree_idx as u64, slice);
                    }
                });
                layers.push(flat.into_inner());
            }

            if offset + 1 < depth {
                num_trees = num_trees
                    .checked_mul(l)
                    .expect("CachedHypertreeShake size overflow");
            }
        }

        Self {
            depth,
            layers,
            _marker: PhantomData,
        }
    }

    fn fill_heap_internal(ctx: &ShakeContext, layer: u8, tree: u64, heap: &mut [ShakeNode]) {
        let a = shake_adrs_lanes(layer, tree, ADRS_TREE, 0, 0, 0);
        let adrs02 = [a[0], a[1], a[2]];
        let mut width = P::XMSS_LEAVES;
        for h in 1..=P::HP {
            let next_w = width / 2;
            let src = width;
            let dst = next_w;
            let mut p = 0usize;
            while p + 3 <= next_w {
                let out = ctx.hash_h_3way(
                    adrs02,
                    h as u32,
                    [p as u32, p as u32 + 1, p as u32 + 2],
                    [heap[src + 2 * p], heap[src + 2 * p + 2], heap[src + 2 * p + 4]],
                    [heap[src + 2 * p + 1], heap[src + 2 * p + 3], heap[src + 2 * p + 5]],
                );
                heap[dst + p] = out[0];
                heap[dst + p + 1] = out[1];
                heap[dst + p + 2] = out[2];
                p += 3;
            }
            if p + 2 <= next_w {
                let out = ctx.hash_h_2way(
                    adrs02,
                    h as u32,
                    [p as u32, p as u32 + 1],
                    [heap[src + 2 * p], heap[src + 2 * p + 2]],
                    [heap[src + 2 * p + 1], heap[src + 2 * p + 3]],
                );
                heap[dst + p] = out[0];
                heap[dst + p + 1] = out[1];
                p += 2;
            }
            while p < next_w {
                heap[dst + p] = ctx.hash_h(adrs02, h as u32, p as u32, heap[src + 2 * p], heap[src + 2 * p + 1]);
                p += 1;
            }
            width = next_w;
        }
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn memory_bytes(&self) -> usize {
        self.layers.iter().map(|v| v.len() * 16).sum()
    }

    #[inline]
    pub fn root(&self, j: usize, tree_idx: u64) -> ShakeNode {
        let offset = P::D - 1 - j;
        let stride = 2 * P::XMSS_LEAVES;
        self.layers[offset][(tree_idx as usize) * stride + 1]
    }

    #[inline]
    pub fn write_auth_path(&self, j: usize, tree_idx: u64, leaf_idx: u32, out: &mut Vec<u8>) {
        let offset = P::D - 1 - j;
        let l = P::XMSS_LEAVES;
        let base = (tree_idx as usize) * (2 * l);
        let heap = &self.layers[offset][base..base + 2 * l];
        let mut node_idx = l + (leaf_idx as usize);
        for _ in 0..P::HP {
            out.extend_from_slice(&shake_node_to_bytes(heap[node_idx ^ 1]));
            node_idx >>= 1;
        }
    }

    #[inline]
    pub fn write_auth_path_slice(&self, j: usize, tree_idx: u64, leaf_idx: u32, out: &mut [u8]) -> usize {
        let offset = P::D - 1 - j;
        let l = P::XMSS_LEAVES;
        let base = (tree_idx as usize) * (2 * l);
        let heap = &self.layers[offset][base..base + 2 * l];
        let mut node_idx = l + (leaf_idx as usize);
        let mut pos = 0usize;
        for _ in 0..P::HP {
            out[pos..pos + N].copy_from_slice(&shake_node_to_bytes(heap[node_idx ^ 1]));
            pos += N;
            node_idx >>= 1;
        }
        pos
    }
}

/// FIPS 205 `SLH-DSA-SHAKE-128{s,f}` signing key.
/// Uses the same parameter geometry types (`Sha2_128s` / `Sha2_128f` = `Shake128s` / `Shake128f`).
#[derive(Clone)]
pub struct ShakeSigningKey<P: Sha2Cat1Params> {
    pub sk_seed: ShakeNode,
    pub sk_prf: [u8; N],
    pub pk_seed: [u8; N],
    pub pk_root: [u8; N],
    pub ctx: ShakeContext,
    _marker: PhantomData<P>,
}

/// Type alias for `SLH-DSA-SHAKE-128s` parameter geometry (`n=16, h=63, d=7, h'=9, a=12, k=14`).
pub type Shake128s = Sha2_128s;
/// Type alias for `SLH-DSA-SHAKE-128f` parameter geometry (`n=16, h=66, d=22, h'=3, a=6, k=33`).
pub type Shake128f = Sha2_128f;

impl<P: Sha2Cat1Params> ShakeSigningKey<P> {
    pub fn keygen_parallel(sk_seed_b: [u8; N], sk_prf: [u8; N], pk_seed: [u8; N]) -> Self {
        let ctx = ShakeContext::from_pk_seed(&pk_seed);
        let sk_seed = bytes_to_shake_node(&sk_seed_b);
        let top_layer = (P::D - 1) as u8;
        let l = P::XMSS_LEAVES;
        let groups = l.div_ceil(3);
        let pool = FastPool::new(
            std::thread::available_parallelism()
                .map(|n| n.get().min(10))
                .unwrap_or(4),
        );
        let leaves_cell = SyncUnsafeSlice::new(vec![[0u64; 2]; l]);
        pool.run_tasks(groups, &|g| {
            let base = g * 3;
            if base + 3 <= l {
                let res = ctx.wots_pkgen_3leaves(sk_seed, top_layer, 0, base as u32);
                unsafe {
                    let dst = leaves_cell.ptr().add(base);
                    *dst = res[0];
                    *dst.add(1) = res[1];
                    *dst.add(2) = res[2];
                }
            } else {
                for leaf in base..l {
                    let pk = ctx.wots_pkgen_1leaf(sk_seed, top_layer, 0, leaf as u32);
                    unsafe {
                        *leaves_cell.ptr().add(leaf) = pk;
                    }
                }
            }
        });
        let leaves = leaves_cell.into_inner();
        let a = shake_adrs_lanes(top_layer, 0, ADRS_TREE, 0, 0, 0);
        let (root, _) = merkle_reduce_shake_with_auth(&ctx, [a[0], a[1], a[2]], leaves, P::HP, 0, 0);
        Self {
            sk_seed,
            sk_prf,
            pk_seed,
            pk_root: shake_node_to_bytes(root),
            ctx,
            _marker: PhantomData,
        }
    }

    pub fn pk_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[..16].copy_from_slice(&self.pk_seed);
        out[16..32].copy_from_slice(&self.pk_root);
        out
    }

    pub fn sk_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[..16].copy_from_slice(&shake_node_to_bytes(self.sk_seed));
        out[16..32].copy_from_slice(&self.sk_prf);
        out[32..48].copy_from_slice(&self.pk_seed);
        out[48..64].copy_from_slice(&self.pk_root);
        out
    }

    /// Single-threaded FIPS 205 SHAKE signing with 3-way hybrid `Keccak-f[1600]` + in-flight WOTS capture.
    pub fn sign_single_thread(&self, ctx: &[u8], msg: &[u8], opt_rand: Option<[u8; N]>) -> Vec<u8> {
        let opt = opt_rand.unwrap_or(self.pk_seed);
        let r = prf_msg_shake(&self.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg_shake::<30>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        }

        let (idx_tree, idx_leaf, fors_indices, layers_arr) =
            parse_digest_shake_stack::<P>(&digest_buf[..P::M]);
        let layers = &layers_arr[..P::D];

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);

        let ap = shake_adrs_lanes(0, idx_tree, ADRS_FORS_PRF, idx_leaf, 0, 0);
        let at = shake_adrs_lanes(0, idx_tree, ADRS_FORS_TREE, idx_leaf, 0, 0);
        let mut fors_roots = [[0u64; 2]; 33];
        for t in 0..P::K {
            let (sk_val, auth, root) = self.ctx.fors_tree_stack(
                self.sk_seed,
                [ap[0], ap[1], ap[2]],
                [at[0], at[1], at[2]],
                P::A,
                (t as u32) << P::A,
                fors_indices[t],
            );
            sig.extend_from_slice(&shake_node_to_bytes(sk_val));
            for &a in &auth[..P::A] {
                sig.extend_from_slice(&shake_node_to_bytes(a));
            }
            fors_roots[t] = root;
        }
        let pk_fors = self.ctx.hash_tl_nodes(
            shake_adrs_lanes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots[..P::K],
        );

        let mut cur_msg = pk_fors;
        for (j, &(tree_j, leaf_j)) in layers.iter().enumerate() {
            let layer = j as u8;
            let mut leaves = vec![[0u64; 2]; P::XMSS_LEAVES];
            let mut tbl = [[[0u64; 2]; 16]; LEN];
            let mut leaf = 0usize;
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            while leaf + 8 <= P::XMSS_LEAVES {
                let cap = if (leaf_j as usize) >= leaf && (leaf_j as usize) < leaf + 8 {
                    Some(((leaf_j as usize) - leaf, &mut tbl))
                } else {
                    None
                };
                let res = self.ctx.wots_pkgen_8leaves(
                    self.sk_seed,
                    layer,
                    tree_j,
                    leaf as u32,
                    cap,
                );
                leaves[leaf..leaf + 8].copy_from_slice(&res);
                leaf += 8;
            }
            while leaf + 3 <= P::XMSS_LEAVES {
                let res = if (leaf_j as usize) >= leaf && (leaf_j as usize) < leaf + 3 {
                    self.ctx.wots_pkgen_3leaves_capture(
                        self.sk_seed,
                        layer,
                        tree_j,
                        leaf as u32,
                        (leaf_j as usize) - leaf,
                        &mut tbl,
                    )
                } else {
                    self.ctx.wots_pkgen_3leaves(self.sk_seed, layer, tree_j, leaf as u32)
                };
                leaves[leaf] = res[0];
                leaves[leaf + 1] = res[1];
                leaves[leaf + 2] = res[2];
                leaf += 3;
            }
            while leaf < P::XMSS_LEAVES {
                if leaf == leaf_j as usize {
                    tbl = self.ctx.wots_chain_table(self.sk_seed, layer, tree_j, leaf as u32);
                    let mut ends = [[0u64; 2]; LEN];
                    for c in 0..LEN {
                        ends[c] = tbl[c][15];
                    }
                    leaves[leaf] = self.ctx.hash_tl_nodes(
                        shake_adrs_lanes(layer, tree_j, ADRS_WOTS_PK, leaf as u32, 0, 0),
                        &ends,
                    );
                } else {
                    leaves[leaf] = self.ctx.wots_pkgen_1leaf(self.sk_seed, layer, tree_j, leaf as u32);
                }
                leaf += 1;
            }

            let lens = wots_lengths_shake(cur_msg);
            for c in 0..LEN {
                sig.extend_from_slice(&shake_node_to_bytes(tbl[c][lens[c] as usize]));
            }
            let a_tree = shake_adrs_lanes(layer, tree_j, ADRS_TREE, 0, 0, 0);
            let (root, auth) = merkle_reduce_shake_with_auth(
                &self.ctx,
                [a_tree[0], a_tree[1], a_tree[2]],
                leaves,
                P::HP,
                0,
                leaf_j as usize,
            );
            for a in auth {
                sig.extend_from_slice(&shake_node_to_bytes(a));
            }
            cur_msg = root;
        }
        sig
    }

    /// Parallel FIPS 205 SHAKE signing on `FastPool` with optional `CachedHypertreeShake<P>`.
    pub fn sign_fast_pool(
        &self,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cache: Option<&CachedHypertreeShake<P>>,
    ) -> Vec<u8> {
        let opt = opt_rand.unwrap_or(self.pk_seed);
        let r = prf_msg_shake(&self.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg_shake::<30>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        }

        let (idx_tree, idx_leaf, fors_indices, layers_arr) =
            parse_digest_shake_stack::<P>(&digest_buf[..P::M]);
        let layers = &layers_arr[..P::D];
        let cache_depth = cache.map(|c| c.depth()).unwrap_or(0);
        let active_layers = P::D - cache_depth;
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        let group_size = 8usize;
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        let group_size = 3usize;
        let groups_per_layer = P::XMSS_LEAVES.div_ceil(group_size);
        let total_leaf_groups = active_layers * groups_per_layer;

        let fors_sks = SyncUnsafeSlice::new(vec![[0u64; 2]; P::K]);
        let fors_auths = SyncUnsafeSlice::new(vec![[0u64; 2]; P::K * P::A]);
        let fors_roots = SyncUnsafeSlice::new(vec![[0u64; 2]; P::K]);
        let all_xmss_leaves = SyncUnsafeSlice::new(vec![[0u64; 2]; active_layers * P::XMSS_LEAVES]);
        let wots_tables = SyncUnsafeSlice::new(vec![[[[0u64; 2]; 16]; LEN]; active_layers]);
        let cached_wots_sigs = SyncUnsafeSlice::new(vec![[[0u64; 2]; LEN]; cache_depth.max(1)]);
        let boundary_table = SyncUnsafeSlice::new(vec![[[[0u64; 2]; 16]; LEN]; 1]);
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        let fused_xmss_roots = SyncUnsafeSlice::new(vec![[0u64; 2]; 22]);
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        let fused_xmss_auths = SyncUnsafeSlice::new(vec![[0u64; 2]; 22 * 9]);

        let ap = shake_adrs_lanes(0, idx_tree, ADRS_FORS_PRF, idx_leaf, 0, 0);
        let at = shake_adrs_lanes(0, idx_tree, ADRS_FORS_TREE, idx_leaf, 0, 0);

        let fors_first = P::A >= 10;
        let total_tasks = cache_depth + P::K + total_leaf_groups;

        pool.run_tasks(total_tasks, &|task_id: usize| {
            if task_id < cache_depth {
                let ci = task_id;
                let j = active_layers + ci;
                let (tree_j, leaf_j) = layers[j];
                if ci == 0 && active_layers > 0 {
                    let tbl = self.ctx.wots_chain_table(self.sk_seed, j as u8, tree_j, leaf_j);
                    unsafe {
                        *boundary_table.ptr() = tbl;
                    }
                } else if ci > 0 {
                    let c_ref = cache.unwrap();
                    let prev_msg = c_ref.root(j - 1, layers[j - 1].0);
                    let lens = wots_lengths_shake(prev_msg);
                    let w = self.ctx.wots_sign_fast(self.sk_seed, &lens, j as u8, tree_j, leaf_j);
                    unsafe {
                        *cached_wots_sigs.ptr().add(ci) = w;
                    }
                }
                return;
            }
            let tid = task_id - cache_depth;
            let (is_fors, idx) = if fors_first {
                if tid < P::K { (true, tid) } else { (false, tid - P::K) }
            } else if tid < total_leaf_groups {
                (false, tid)
            } else {
                (true, tid - total_leaf_groups)
            };

            if is_fors {
                let t = idx;
                let (sk_val, auth, root) = self.ctx.fors_tree_stack(
                    self.sk_seed,
                    [ap[0], ap[1], ap[2]],
                    [at[0], at[1], at[2]],
                    P::A,
                    (t as u32) << P::A,
                    fors_indices[t],
                );
                unsafe {
                    *fors_sks.ptr().add(t) = sk_val;
                    *fors_roots.ptr().add(t) = root;
                    let dst = fors_auths.ptr().add(t * P::A);
                    core::ptr::copy_nonoverlapping(auth.as_ptr(), dst, P::A);
                }
            } else {
                let j = idx / groups_per_layer;
                let g = idx % groups_per_layer;
                let base_leaf = g * group_size;
                let (tree_j, leaf_j) = layers[j];
                #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
                if base_leaf + 8 <= P::XMSS_LEAVES {
                    let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 8 {
                        unsafe {
                            let tbl = &mut *wots_tables.ptr().add(j);
                            self.ctx.wots_pkgen_8leaves(
                                self.sk_seed,
                                j as u8,
                                tree_j,
                                base_leaf as u32,
                                Some(((leaf_j as usize) - base_leaf, tbl)),
                            )
                        }
                    } else {
                        self.ctx.wots_pkgen_8leaves(
                            self.sk_seed,
                            j as u8,
                            tree_j,
                            base_leaf as u32,
                            None,
                        )
                    };
                    if P::XMSS_LEAVES == 8 && P::HP == 3 {
                        // Fused in-task 8-leaf XMSS reduction for SHAKE-128f: removes 154 serial
                        // scalar Keccak permutations from the main thread after the barrier!
                        let a_tree = shake_adrs_lanes(j as u8, tree_j, ADRS_TREE, 0, 0, 0);
                        let adrs02 = [a_tree[0], a_tree[1], a_tree[2]];
                        let mut buf = res;
                        let mut idx = leaf_j as usize;
                        let mut auth_local = [[0u64; 2]; 3];
                        auth_local[0] = buf[idx ^ 1];
                        let h1_0 = self.ctx.hash_h(adrs02, 1, 0, buf[0], buf[1]);
                        let h1_1 = self.ctx.hash_h(adrs02, 1, 1, buf[2], buf[3]);
                        let h1_2 = self.ctx.hash_h(adrs02, 1, 2, buf[4], buf[5]);
                        let h1_3 = self.ctx.hash_h(adrs02, 1, 3, buf[6], buf[7]);
                        buf[0] = h1_0;
                        buf[1] = h1_1;
                        buf[2] = h1_2;
                        buf[3] = h1_3;
                        idx >>= 1;
                        auth_local[1] = buf[idx ^ 1];
                        let h2_0 = self.ctx.hash_h(adrs02, 2, 0, buf[0], buf[1]);
                        let h2_1 = self.ctx.hash_h(adrs02, 2, 1, buf[2], buf[3]);
                        idx >>= 1;
                        auth_local[2] = if idx == 0 { h2_1 } else { h2_0 };
                        let root = self.ctx.hash_h(adrs02, 3, 0, h2_0, h2_1);
                        unsafe {
                            *fused_xmss_roots.ptr().add(j) = root;
                            let ap = fused_xmss_auths.ptr().add(j * 3);
                            *ap = auth_local[0];
                            *ap.add(1) = auth_local[1];
                            *ap.add(2) = auth_local[2];
                        }
                    } else {
                        unsafe {
                            let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                            core::ptr::copy_nonoverlapping(res.as_ptr(), dst, 8);
                        }
                    }
                    return;
                }
                if base_leaf + 3 <= P::XMSS_LEAVES {
                    let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 3 {
                        unsafe {
                            let tbl = &mut *wots_tables.ptr().add(j);
                            self.ctx.wots_pkgen_3leaves_capture(
                                self.sk_seed,
                                j as u8,
                                tree_j,
                                base_leaf as u32,
                                (leaf_j as usize) - base_leaf,
                                tbl,
                            )
                        }
                    } else {
                        self.ctx.wots_pkgen_3leaves(self.sk_seed, j as u8, tree_j, base_leaf as u32)
                    };
                    unsafe {
                        let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                        *dst = res[0];
                        *dst.add(1) = res[1];
                        *dst.add(2) = res[2];
                    }
                } else if base_leaf + 2 == P::XMSS_LEAVES {
                    let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 2 {
                        unsafe {
                            let tbl = &mut *wots_tables.ptr().add(j);
                            self.ctx.wots_pkgen_2leaves(
                                self.sk_seed,
                                j as u8,
                                tree_j,
                                base_leaf as u32,
                                Some(((leaf_j as usize) - base_leaf, tbl)),
                            )
                        }
                    } else {
                        self.ctx.wots_pkgen_2leaves(
                            self.sk_seed,
                            j as u8,
                            tree_j,
                            base_leaf as u32,
                            None,
                        )
                    };
                    unsafe {
                        let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                        *dst = res[0];
                        *dst.add(1) = res[1];
                    }
                } else {
                    for leaf in base_leaf..P::XMSS_LEAVES {
                        let pk = if leaf == leaf_j as usize {
                            let tbl = self.ctx.wots_chain_table(self.sk_seed, j as u8, tree_j, leaf as u32);
                            let mut ends = [[0u64; 2]; LEN];
                            for c in 0..LEN {
                                ends[c] = tbl[c][15];
                            }
                            unsafe {
                                *wots_tables.ptr().add(j) = tbl;
                            }
                            self.ctx.hash_tl_nodes(
                                shake_adrs_lanes(j as u8, tree_j, ADRS_WOTS_PK, leaf as u32, 0, 0),
                                &ends,
                            )
                        } else {
                            self.ctx.wots_pkgen_1leaf(self.sk_seed, j as u8, tree_j, leaf as u32)
                        };
                        unsafe {
                            *all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + leaf) = pk;
                        }
                    }
                }
            }
        });

        let fors_sks = fors_sks.into_inner();
        let fors_auths = fors_auths.into_inner();
        let fors_roots = fors_roots.into_inner();
        let all_xmss_leaves = all_xmss_leaves.into_inner();
        let wots_tables = wots_tables.into_inner();
        let cached_wots_sigs = cached_wots_sigs.into_inner();
        let boundary_table = boundary_table.into_inner();

        let pk_fors = self.ctx.hash_tl_nodes(
            shake_adrs_lanes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots,
        );

        let mut xmss_roots = [[0u64; 2]; 22];
        let mut xmss_auths = [[0u64; 2]; 22 * 9];

        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        let fused_done = P::XMSS_LEAVES == 8 && P::HP == 3;
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        let fused_done = false;

        if fused_done {
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            {
                let fr = fused_xmss_roots.into_inner();
                let fa = fused_xmss_auths.into_inner();
                xmss_roots[..active_layers].copy_from_slice(&fr[..active_layers]);
                xmss_auths[..active_layers * 3].copy_from_slice(&fa[..active_layers * 3]);
            }
        } else if active_layers > 0 {
            if P::HP <= 4 {
                for j in 0..active_layers {
                    let (tree_j, leaf_j) = layers[j];
                    let a_tree = shake_adrs_lanes(j as u8, tree_j, ADRS_TREE, 0, 0, 0);
                    let adrs02 = [a_tree[0], a_tree[1], a_tree[2]];
                    let mut buf = [[0u64; 2]; 16];
                    let mut len = P::XMSS_LEAVES;
                    buf[..len].copy_from_slice(&all_xmss_leaves[j * len..(j + 1) * len]);
                    let mut idx = leaf_j as usize;
                    for h in 1..=P::HP {
                        xmss_auths[j * P::HP + (h - 1)] = buf[idx ^ 1];
                        let next_len = len / 2;
                        if next_len == 4 {
                            let r0 = self.ctx.hash_h_2way(adrs02, h as u32, [0, 1], [buf[0], buf[2]], [buf[1], buf[3]]);
                            let r1 = self.ctx.hash_h_2way(adrs02, h as u32, [2, 3], [buf[4], buf[6]], [buf[5], buf[7]]);
                            buf[0] = r0[0]; buf[1] = r0[1]; buf[2] = r1[0]; buf[3] = r1[1];
                        } else if next_len == 2 {
                            let r0 = self.ctx.hash_h_2way(adrs02, h as u32, [0, 1], [buf[0], buf[2]], [buf[1], buf[3]]);
                            buf[0] = r0[0]; buf[1] = r0[1];
                        } else {
                            buf[0] = self.ctx.hash_h(adrs02, h as u32, 0, buf[0], buf[1]);
                        }
                        len = next_len;
                        idx >>= 1;
                    }
                    xmss_roots[j] = buf[0];
                }
            } else {
                let roots_ptr = xmss_roots.as_mut_ptr() as usize;
                let auths_ptr = xmss_auths.as_mut_ptr() as usize;
                pool.run_tasks(active_layers, &|j: usize| {
                    let (tree_j, leaf_j) = layers[j];
                    let start = j * P::XMSS_LEAVES;
                    let leaves = all_xmss_leaves[start..start + P::XMSS_LEAVES].to_vec();
                    let a_tree = shake_adrs_lanes(j as u8, tree_j, ADRS_TREE, 0, 0, 0);
                    let (root, auth) = merkle_reduce_shake_with_auth(
                        &self.ctx,
                        [a_tree[0], a_tree[1], a_tree[2]],
                        leaves,
                        P::HP,
                        0,
                        leaf_j as usize,
                    );
                    unsafe {
                        *(roots_ptr as *mut ShakeNode).add(j) = root;
                        let ap = (auths_ptr as *mut ShakeNode).add(j * P::HP);
                        for (k, &a) in auth.iter().enumerate() {
                            *ap.add(k) = a;
                        }
                    }
                });
            }
        }

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);
        for t in 0..P::K {
            sig.extend_from_slice(&shake_node_to_bytes(fors_sks[t]));
            for k in 0..P::A {
                sig.extend_from_slice(&shake_node_to_bytes(fors_auths[t * P::A + k]));
            }
        }

        let mut cur_msg = pk_fors;
        for j in 0..P::D {
            if j < active_layers {
                let lens = wots_lengths_shake(cur_msg);
                let tbl = &wots_tables[j];
                for c in 0..LEN {
                    sig.extend_from_slice(&shake_node_to_bytes(tbl[c][lens[c] as usize]));
                }
                for k in 0..P::HP {
                    sig.extend_from_slice(&shake_node_to_bytes(xmss_auths[j * P::HP + k]));
                }
                cur_msg = xmss_roots[j];
            } else {
                let c_ref = cache.unwrap();
                let ci = j - active_layers;
                let (tree_j, leaf_j) = layers[j];
                if ci == 0 && active_layers > 0 {
                    let lens = wots_lengths_shake(cur_msg);
                    let tbl = &boundary_table[0];
                    for c in 0..LEN {
                        sig.extend_from_slice(&shake_node_to_bytes(tbl[c][lens[c] as usize]));
                    }
                } else if ci == 0 {
                    let lens = wots_lengths_shake(cur_msg);
                    let w = self.ctx.wots_sign_fast(self.sk_seed, &lens, j as u8, tree_j, leaf_j);
                    for n in w {
                        sig.extend_from_slice(&shake_node_to_bytes(n));
                    }
                } else {
                    for n in cached_wots_sigs[ci] {
                        sig.extend_from_slice(&shake_node_to_bytes(n));
                    }
                }
                c_ref.write_auth_path(j, tree_j, leaf_j, &mut sig);
                cur_msg = c_ref.root(j, tree_j);
            }
        }
        debug_assert_eq!(sig.len(), P::SIG_LEN);
        sig
    }
}

/// Fast zero-allocation FIPS 205 `SLH-DSA-SHAKE-128{s,f}` verifier using 3-way hybrid `Keccak-f[1600]`.
pub fn verify_shake<P: Sha2Cat1Params>(
    pk: &[u8; 32],
    ctx_bytes: &[u8],
    msg: &[u8],
    sig: &[u8],
) -> bool {
    if sig.len() != P::SIG_LEN || ctx_bytes.len() > 255 {
        return false;
    }
    let mut pk_seed = [0u8; N];
    let mut pk_root = [0u8; N];
    pk_seed.copy_from_slice(&pk[..16]);
    pk_root.copy_from_slice(&pk[16..32]);
    let ctx = ShakeContext::from_pk_seed(&pk_seed);

    let mut r = [0u8; N];
    r.copy_from_slice(&sig[..16]);
    let mut digest_buf = [0u8; 34];
    if P::M == 30 {
        digest_buf[..30].copy_from_slice(&h_msg_shake::<30>(&r, &pk_seed, &pk_root, ctx_bytes, msg));
    } else {
        digest_buf.copy_from_slice(&h_msg_shake::<34>(&r, &pk_seed, &pk_root, ctx_bytes, msg));
    }
    let (idx_tree, idx_leaf, fors_indices, layers) =
        parse_digest_shake_stack::<P>(&digest_buf[..P::M]);

    let mut pos = N;
    let a_fors = shake_adrs_lanes(0, idx_tree, ADRS_FORS_TREE, idx_leaf, 0, 0);
    let adrs_fors = [a_fors[0], a_fors[1], a_fors[2]];
    let mut fors_roots = [[0u64; 2]; 33];
    let tree_stride = (1 + P::A) * N;
    let mut t = 0usize;
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    while t + 2 <= P::K {
        let batch = (P::K - t).min(8);
        let mut idxs = [0u32; 8];
        let mut sks = [[0u64; 2]; 8];
        let mut base_pos = [0usize; 8];
        for l in 0..8 {
            let ti = t + l.min(batch - 1);
            let p_off = pos + (ti - t) * tree_stride;
            base_pos[l] = p_off;
            sks[l] = bytes_to_shake_node(sig[p_off..p_off + N].try_into().unwrap());
            idxs[l] = ((ti as u32) << P::A) + fors_indices[ti];
        }
        let nodes = ctx.fors_verify_8trees_fast(adrs_fors, P::A, idxs, sks, sig, base_pos, batch);
        fors_roots[t..t + batch].copy_from_slice(&nodes[..batch]);
        pos += batch * tree_stride;
        t += batch;
    }
    while t < P::K {
        let batch = (P::K - t).min(3);
        if batch >= 2 {
            let mut idxs = [0u32; 3];
            let mut sks = [[0u64; 2]; 3];
            let mut base_pos = [0usize; 3];
            for l in 0..3 {
                let ti = t + l.min(batch - 1);
                let p_off = pos + (ti - t) * tree_stride;
                base_pos[l] = p_off;
                sks[l] = bytes_to_shake_node(sig[p_off..p_off + N].try_into().unwrap());
                idxs[l] = ((ti as u32) << P::A) + fors_indices[ti];
            }
            let nodes = ctx.fors_verify_3trees_fast(adrs_fors, P::A, idxs, sks, sig, base_pos);
            fors_roots[t..t + batch].copy_from_slice(&nodes[..batch]);
            pos += batch * tree_stride;
            t += batch;
        } else {
            let sk_node = bytes_to_shake_node(sig[pos..pos + N].try_into().unwrap());
            pos += N;
            let mut tree_idx = ((t as u32) << P::A) + fors_indices[t];
            let mut node = ctx.hash_f(adrs_fors, 0, tree_idx, sk_node);
            for h in 1..=P::A {
                let auth = bytes_to_shake_node(sig[pos..pos + N].try_into().unwrap());
                pos += N;
                let is_right = (tree_idx & 1) == 1;
                tree_idx >>= 1;
                node = if is_right {
                    ctx.hash_h(adrs_fors, h as u32, tree_idx, auth, node)
                } else {
                    ctx.hash_h(adrs_fors, h as u32, tree_idx, node, auth)
                };
            }
            fors_roots[t] = node;
            t += 1;
        }
    }

    let mut current_node = ctx.hash_tl_nodes(
        shake_adrs_lanes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
        &fors_roots[..P::K],
    );

    for (j, &(tree_j, leaf_j)) in layers[..P::D].iter().enumerate() {
        let layer = j as u8;
        let mut wots_sig = [[0u64; 2]; LEN];
        for slot in &mut wots_sig {
            *slot = bytes_to_shake_node(sig[pos..pos + N].try_into().unwrap());
            pos += N;
        }
        let lens = wots_lengths_shake(current_node);
        let mut node = ctx.wots_pk_from_sig_fast(&wots_sig, &lens, layer, tree_j, leaf_j);
        let a_tree = shake_adrs_lanes(layer, tree_j, ADRS_TREE, 0, 0, 0);
        let adrs_tree = [a_tree[0], a_tree[1], a_tree[2]];
        let mut tree_idx = leaf_j;
        for h in 1..=P::HP {
            let auth = bytes_to_shake_node(sig[pos..pos + N].try_into().unwrap());
            pos += N;
            let is_right = (tree_idx & 1) == 1;
            tree_idx >>= 1;
            node = if is_right {
                ctx.hash_h(adrs_tree, h as u32, tree_idx, auth, node)
            } else {
                ctx.hash_h(adrs_tree, h as u32, tree_idx, node, auth)
            };
        }
        current_node = node;
    }

    shake_node_to_bytes(current_node) == pk_root
}

/// Parallel batch verification of independent FIPS 205 `SLH-DSA-SHAKE` signatures using `FastPool`.
/// Each item is `(pk, ctx, msg, sig)`; returns one verdict per item in input order.
pub fn verify_batch_shake<P: Sha2Cat1Params>(
    pool: &FastPool,
    items: &[VerifyItem<'_>],
) -> Vec<bool> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let mut results = vec![false; n];
    let res_ptr = results.as_mut_ptr() as usize;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if n >= ((pool.num_threads() / 2).max(1) * 8) && std::is_x86_feature_detected!("avx512f") {
        let tiles = n / 8;
        let tail_start = tiles * 8;
        let tail_n = n - tail_start;
        pool.run_tasks(tiles + tail_n, &|tid| {
            if tid < tiles {
                let base = tid * 8;
                let slice = &items[base..base + 8];
                let all_valid_shape = slice
                    .iter()
                    .all(|&(_, ctx, _, sig)| sig.len() == P::SIG_LEN && ctx.len() <= 255);
                if all_valid_shape {
                    let tile: &[VerifyItem<'_>; 8] = slice.try_into().unwrap();
                    let verdicts = unsafe { crate::keccak::verify_8sigs_avx512::<P>(tile) };
                    unsafe {
                        let dst = (res_ptr as *mut bool).add(base);
                        core::ptr::copy_nonoverlapping(verdicts.as_ptr(), dst, 8);
                    }
                } else {
                    for (l, &(pk, ctx, msg, sig)) in slice.iter().enumerate() {
                        let ok = verify_shake::<P>(pk, ctx, msg, sig);
                        unsafe {
                            *(res_ptr as *mut bool).add(base + l) = ok;
                        }
                    }
                }
            } else {
                let i = tail_start + (tid - tiles);
                let (pk, ctx, msg, sig) = items[i];
                let ok = verify_shake::<P>(pk, ctx, msg, sig);
                unsafe {
                    *(res_ptr as *mut bool).add(i) = ok;
                }
            }
        });
        return results;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if n >= ((pool.num_threads() / 2).max(1) * 3) && std::arch::is_aarch64_feature_detected!("sha3")
    {
        let tiles = n / 3;
        let tail_start = tiles * 3;
        let tail_n = n - tail_start;
        pool.run_tasks(tiles + tail_n, &|tid| {
            if tid < tiles {
                let base = tid * 3;
                let slice = &items[base..base + 3];
                let all_valid_shape = slice
                    .iter()
                    .all(|&(_, ctx, _, sig)| sig.len() == P::SIG_LEN && ctx.len() <= 255);
                if all_valid_shape {
                    let tile: &[VerifyItem<'_>; 3] = slice.try_into().unwrap();
                    let verdicts = unsafe { crate::keccak::verify_3sigs_sha3::<P>(tile) };
                    unsafe {
                        let dst = (res_ptr as *mut bool).add(base);
                        core::ptr::copy_nonoverlapping(verdicts.as_ptr(), dst, 3);
                    }
                } else {
                    for (l, &(pk, ctx, msg, sig)) in slice.iter().enumerate() {
                        let ok = verify_shake::<P>(pk, ctx, msg, sig);
                        unsafe {
                            *(res_ptr as *mut bool).add(base + l) = ok;
                        }
                    }
                }
            } else {
                let i = tail_start + (tid - tiles);
                let (pk, ctx, msg, sig) = items[i];
                let ok = verify_shake::<P>(pk, ctx, msg, sig);
                unsafe {
                    *(res_ptr as *mut bool).add(i) = ok;
                }
            }
        });
        return results;
    }
    pool.run_tasks(n, &|i| {
        let (pk, ctx, msg, sig) = items[i];
        let ok = verify_shake::<P>(pk, ctx, msg, sig);
        unsafe {
            *(res_ptr as *mut bool).add(i) = ok;
        }
    });
    results
}
