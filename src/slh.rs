//! High-performance FIPS 205 SLH-DSA-SHA2-128{s,f} implementation.
//!
//! 100% NIST FIPS 205 conforming (pure ML/SLH-DSA `M' = 0x00 || len(ctx) || ctx || M`).
//! Uses register-resident big-endian `[u32; 4]` nodes, PK.seed midstate caching,
//! 4-way interleaved ARMv8 SHA-256 hardware instructions, and LPT work-stealing on `FastPool`.

use core::cell::UnsafeCell;
use core::marker::PhantomData;

use crate::params::*;
use crate::pool::FastPool;
use crate::sha2_fast::*;

struct SyncUnsafeSlice<T>(UnsafeCell<Vec<T>>);
unsafe impl<T: Send> Sync for SyncUnsafeSlice<T> {}

impl<T> SyncUnsafeSlice<T> {
    fn new(v: Vec<T>) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline(always)]
    unsafe fn ptr(&self) -> *mut T {
        unsafe { (*self.0.get()).as_mut_ptr() }
    }
    fn into_inner(self) -> Vec<T> {
        self.0.into_inner()
    }
}

pub use crate::sha2::{h_msg, prf_msg};

/// FIPS 205 Algorithm 4: `base_2^b(X, b, out_len)`.
pub fn base_2b(bytes: &[u8], b: usize, out: &mut [u32]) {
    let mask = (1u64 << b) - 1;
    let mut in_idx = 0usize;
    let mut bits = 0usize;
    let mut total = 0u64;
    for slot in out.iter_mut() {
        while bits < b {
            total = (total << 8) | (bytes[in_idx] as u64);
            in_idx += 1;
            bits += 8;
        }
        bits -= b;
        *slot = ((total >> bits) & mask) as u32;
    }
}

/// Computes WOTS+ chain lengths (`LEN = 35`) for a 16-byte message node (FIPS 205 Algorithm 7).
#[inline]
pub fn wots_lengths(msg: Node) -> [u8; LEN] {
    let bytes = node_to_bytes(msg);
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

/// Computes a WOTS+ signature on `msg_node` at `(layer, tree, leaf)`.
pub fn wots_sign_node(
    mid: &Sha256Midstate,
    sk_seed: Node,
    msg_node: Node,
    layer: u8,
    tree: u64,
    leaf: u32,
) -> [Node; LEN] {
    let lens = wots_lengths(msg_node);
    mid.wots_sign_fast(sk_seed, &lens, layer, tree, leaf)
}

/// Computes a WOTS+ public key from a WOTS+ signature using register-resident LPT 4-way HW SHA-256.
pub fn wots_pk_from_sig(
    mid: &Sha256Midstate,
    sig: &[Node; LEN],
    msg_node: Node,
    layer: u8,
    tree: u64,
    leaf: u32,
) -> Node {
    let lens = wots_lengths(msg_node);
    mid.wots_pk_from_sig_fast(sig, &lens, layer, tree, leaf)
}

/// Reduces `2^height` leaves to `(root, auth_path)` using 4-way NEON `H` batching.
pub fn merkle_reduce_with_auth(
    mid: &Sha256Midstate,
    m0: [u32; 4],
    mut level: Vec<Node>,
    height: usize,
    base_leaf_idx: u32,
    target_local_idx: usize,
) -> (Node, Vec<Node>) {
    let mut auth = Vec::with_capacity(height);
    let mut idx = target_local_idx;
    let mut level_base = base_leaf_idx;

    for h in 1..=height {
        auth.push(level[idx ^ 1]);
        let next_len = level.len() / 2;
        level_base >>= 1;
        let mut next = vec![[0u32; 4]; next_len];
        let mut p = 0usize;
        while p + 4 <= next_len {
            let out = mid.hash_h_4way(m0, h as u32, level_base + p as u32, &level[2 * p..2 * p + 8]);
            next[p..p + 4].copy_from_slice(&out);
            p += 4;
        }
        while p < next_len {
            next[p] = mid.hash_h(m0, h as u32, level_base + p as u32, level[2 * p], level[2 * p + 1]);
            p += 1;
        }
        level = next;
        idx >>= 1;
    }
    (level[0], auth)
}

/// Precomputed top-layer XMSS tree (`d - 1`). 100% FIPS 205 compliant (bit-identical signatures!).
#[derive(Clone)]
pub struct CachedTopTree<P: Sha2Cat1Params> {
    levels: Vec<Vec<Node>>,
    _marker: PhantomData<P>,
}

impl<P: Sha2Cat1Params> CachedTopTree<P> {
    pub fn build(sk: &SlhSigningKey<P>) -> Self {
        let top_layer = (P::D - 1) as u8;
        let batches = P::XMSS_LEAVES / 4;
        let pool = FastPool::new(std::thread::available_parallelism().map(|n| n.get().min(10)).unwrap_or(4));
        let leaves_cell = SyncUnsafeSlice::new(vec![[0u32; 4]; P::XMSS_LEAVES]);
        pool.run_tasks(batches, &|b| {
            let res = sk.midstate.wots_pkgen_4leaves(sk.sk_seed, top_layer, 0, (b * 4) as u32);
            unsafe {
                let dst = leaves_cell.ptr().add(b * 4);
                *dst = res[0];
                *dst.add(1) = res[1];
                *dst.add(2) = res[2];
                *dst.add(3) = res[3];
            }
        });
        let leaves = leaves_cell.into_inner();

        let mut levels = Vec::with_capacity(P::HP + 1);
        levels.push(leaves);
        let m0 = adrs_m0(top_layer, 0, ADRS_TREE, 0);
        for h in 1..=P::HP {
            let prev = &levels[h - 1];
            let next_len = prev.len() / 2;
            let mut next = vec![[0u32; 4]; next_len];
            let mut p = 0usize;
            while p + 4 <= next_len {
                let out = sk.midstate.hash_h_4way(m0, h as u32, p as u32, &prev[2 * p..2 * p + 8]);
                next[p..p + 4].copy_from_slice(&out);
                p += 4;
            }
            while p < next_len {
                next[p] = sk.midstate.hash_h(m0, h as u32, p as u32, prev[2 * p], prev[2 * p + 1]);
                p += 1;
            }
            levels.push(next);
        }
        Self { levels, _marker: PhantomData }
    }

    pub fn auth_path(&self, leaf_idx: u32) -> Vec<Node> {
        let mut auth = Vec::with_capacity(P::HP);
        let mut idx = leaf_idx as usize;
        for h in 0..P::HP {
            auth.push(self.levels[h][idx ^ 1]);
            idx >>= 1;
        }
        auth
    }
}

/// Multi-layer precomputed top hypertree (`depth` top XMSS layers: `D - depth .. D`).
///
/// 100% NIST FIPS 205 conforming (bit-identical signatures!). Ideal for high-frequency signing
/// (P0 = sign, P3 = keygen):
/// - `128s`: `depth = 1` (16 KB, skips 1/7 layers), `depth = 2` (8.4 MB, skips 2/7 layers = -28.6%)
/// - `128f`: `depth = 4` (150 KB, skips 4/22 layers), `depth = 5` (1.2 MB, skips 5/22 layers = -23%),
///   `depth = 6` (9.6 MB, skips 6/22 layers = -27%)
#[derive(Clone)]
pub struct CachedHypertree<P: Sha2Cat1Params> {
    depth: usize,
    /// `layers[offset]` stores all trees for FIPS 205 layer `D - 1 - offset`.
    /// Each tree is a 1-indexed binary heap of length `2 * XMSS_LEAVES` (`heap[1]` = root,
    /// `heap[XMSS_LEAVES + leaf]` = leaf).
    layers: Vec<Vec<Node>>,
    _marker: PhantomData<P>,
}

impl<P: Sha2Cat1Params> CachedHypertree<P> {
    /// Precomputes the top `depth` hypertree layers (`1 <= depth <= P::D`) in parallel.
    pub fn build(sk: &SlhSigningKey<P>, depth: usize) -> Self {
        assert!((1..=P::D).contains(&depth), "depth must be in 1..=D");
        let threads = std::thread::available_parallelism().map(|n| n.get().min(10)).unwrap_or(4);
        let pool = FastPool::new(threads);
        Self::build_with_pool(sk, depth, &pool)
    }

    /// Precomputes the top `depth` hypertree layers using an existing `FastPool`.
    pub fn build_with_pool(sk: &SlhSigningKey<P>, depth: usize, pool: &FastPool) -> Self {
        assert!((1..=P::D).contains(&depth), "depth must be in 1..=D");
        let l = P::XMSS_LEAVES;
        let stride = 2 * l;
        let batches_per_tree = l / 4;
        let mut layers = Vec::with_capacity(depth);

        let mut num_trees = 1usize;
        for offset in 0..depth {
            let layer_u8 = (P::D - 1 - offset) as u8;
            let flat = SyncUnsafeSlice::new(vec![[0u32; 4]; num_trees * stride]);

            if num_trees == 1 {
                // Parallelize across leaf batches for single top tree
                pool.run_tasks(batches_per_tree, &|b: usize| {
                    let res = sk.midstate.wots_pkgen_4leaves(sk.sk_seed, layer_u8, 0, (b * 4) as u32);
                    unsafe {
                        let dst = flat.ptr().add(l + b * 4);
                        *dst = res[0];
                        *dst.add(1) = res[1];
                        *dst.add(2) = res[2];
                        *dst.add(3) = res[3];
                    }
                });
                let mut vec = flat.into_inner();
                Self::fill_heap_internal(&sk.midstate, layer_u8, 0, &mut vec[..stride]);
                layers.push(vec);
            } else {
                // Parallelize across trees (each tree builds its leaves + heap)
                pool.run_tasks(num_trees, &|tree_idx: usize| {
                    let base = tree_idx * stride;
                    for b in 0..batches_per_tree {
                        let res = sk.midstate.wots_pkgen_4leaves(
                            sk.sk_seed,
                            layer_u8,
                            tree_idx as u64,
                            (b * 4) as u32,
                        );
                        unsafe {
                            let dst = flat.ptr().add(base + l + b * 4);
                            *dst = res[0];
                            *dst.add(1) = res[1];
                            *dst.add(2) = res[2];
                            *dst.add(3) = res[3];
                        }
                    }
                    unsafe {
                        let slice = core::slice::from_raw_parts_mut(flat.ptr().add(base), stride);
                        Self::fill_heap_internal(&sk.midstate, layer_u8, tree_idx as u64, slice);
                    }
                });
                layers.push(flat.into_inner());
            }

            if offset + 1 < depth {
                num_trees = num_trees.checked_mul(l).expect("CachedHypertree size overflow");
            }
        }

        Self {
            depth,
            layers,
            _marker: PhantomData,
        }
    }

    fn fill_heap_internal(mid: &Sha256Midstate, layer: u8, tree: u64, heap: &mut [Node]) {
        let m0 = adrs_m0(layer, tree, ADRS_TREE, 0);
        let mut width = P::XMSS_LEAVES;
        for h in 1..=P::HP {
            let next_w = width / 2;
            let src_off = width;
            let dst_off = next_w;
            let mut p = 0usize;
            while p + 4 <= next_w {
                let out = mid.hash_h_4way(
                    m0,
                    h as u32,
                    p as u32,
                    &heap[src_off + 2 * p..src_off + 2 * p + 8],
                );
                heap[dst_off + p..dst_off + p + 4].copy_from_slice(&out);
                p += 4;
            }
            while p < next_w {
                heap[dst_off + p] = mid.hash_h(
                    m0,
                    h as u32,
                    p as u32,
                    heap[src_off + 2 * p],
                    heap[src_off + 2 * p + 1],
                );
                p += 1;
            }
            width = next_w;
        }
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Total heap memory used by the cache in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.layers.iter().map(|v| v.len() * 16).sum()
    }

    /// Returns the precomputed root for cached layer `j` (`j >= D - depth`) and tree `tree_idx`.
    #[inline]
    pub fn root(&self, j: usize, tree_idx: u64) -> Node {
        let offset = P::D - 1 - j;
        let stride = 2 * P::XMSS_LEAVES;
        self.layers[offset][(tree_idx as usize) * stride + 1]
    }

    /// Writes the `P::HP` authentication path nodes for cached layer `j` (`j >= D - depth`).
    #[inline]
    pub fn write_auth_path(&self, j: usize, tree_idx: u64, leaf_idx: u32, out: &mut Vec<u8>) {
        let offset = P::D - 1 - j;
        let l = P::XMSS_LEAVES;
        let base = (tree_idx as usize) * (2 * l);
        let heap = &self.layers[offset][base..base + 2 * l];
        let mut node_idx = l + (leaf_idx as usize);
        for _ in 0..P::HP {
            out.extend_from_slice(&node_to_bytes(heap[node_idx ^ 1]));
            node_idx >>= 1;
        }
    }
}

/// FIPS 205 signing key with precomputed `PK.seed` SHA-256 midstate.
#[derive(Clone)]
pub struct SlhSigningKey<P: Sha2Cat1Params> {
    pub sk_seed: Node,
    pub sk_prf: [u8; N],
    pub pk_seed: [u8; N],
    pub pk_root: [u8; N],
    pub midstate: Sha256Midstate,
    _marker: PhantomData<P>,
}

impl<P: Sha2Cat1Params> SlhSigningKey<P> {
    pub fn keygen_parallel(sk_seed_b: [u8; N], sk_prf: [u8; N], pk_seed: [u8; N]) -> Self {
        let midstate = Sha256Midstate::from_pk_seed(&pk_seed);
        let sk_seed = bytes_to_node(&sk_seed_b);
        let top_layer = (P::D - 1) as u8;
        let batches = P::XMSS_LEAVES / 4;
        let pool = FastPool::new(std::thread::available_parallelism().map(|n| n.get().min(10)).unwrap_or(4));
        let leaves_cell = SyncUnsafeSlice::new(vec![[0u32; 4]; P::XMSS_LEAVES]);
        pool.run_tasks(batches, &|b| {
            let res = midstate.wots_pkgen_4leaves(sk_seed, top_layer, 0, (b * 4) as u32);
            unsafe {
                let dst = leaves_cell.ptr().add(b * 4);
                *dst = res[0];
                *dst.add(1) = res[1];
                *dst.add(2) = res[2];
                *dst.add(3) = res[3];
            }
        });
        let leaves = leaves_cell.into_inner();
        let (root, _) =
            merkle_reduce_with_auth(&midstate, adrs_m0(top_layer, 0, ADRS_TREE, 0), leaves, P::HP, 0, 0);
        Self {
            sk_seed,
            sk_prf,
            pk_seed,
            pk_root: node_to_bytes(root),
            midstate,
            _marker: PhantomData,
        }
    }

    pub fn pk_bytes(&self) -> [u8; 32] {
        let mut pk = [0u8; 32];
        pk[..16].copy_from_slice(&self.pk_seed);
        pk[16..32].copy_from_slice(&self.pk_root);
        pk
    }

    pub fn sk_bytes(&self) -> [u8; 64] {
        let mut sk = [0u8; 64];
        sk[..16].copy_from_slice(&node_to_bytes(self.sk_seed));
        sk[16..32].copy_from_slice(&self.sk_prf);
        sk[32..48].copy_from_slice(&self.pk_seed);
        sk[48..64].copy_from_slice(&self.pk_root);
        sk
    }

    pub fn sign_single_thread(&self, ctx: &[u8], msg: &[u8], opt_rand: Option<[u8; N]>) -> Vec<u8> {
        let opt = opt_rand.unwrap_or(self.pk_seed);
        let r = prf_msg(&self.sk_prf, &opt, ctx, msg);
        let digest = if P::M == 30 {
            h_msg::<30>(&r, &self.pk_seed, &self.pk_root, ctx, msg).to_vec()
        } else {
            h_msg::<34>(&r, &self.pk_seed, &self.pk_root, ctx, msg).to_vec()
        };
        let (idx_tree, idx_leaf, fors_indices, layers) = parse_digest::<P>(&digest);

        let mut fors_sks = Vec::with_capacity(P::K);
        let mut fors_auths = Vec::with_capacity(P::K);
        let mut fors_roots = Vec::with_capacity(P::K);
        for (t, &fi) in fors_indices.iter().enumerate().take(P::K) {
            let (sk_val, auth, root) = compute_fors_tree::<P>(
                &self.midstate,
                self.sk_seed,
                idx_tree,
                idx_leaf,
                t,
                fi,
            );
            fors_sks.push(sk_val);
            fors_auths.push(auth);
            fors_roots.push(root);
        }
        let pk_fors = self.midstate.hash_tl_nodes(
            adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots,
        );

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);
        for t in 0..P::K {
            sig.extend_from_slice(&node_to_bytes(fors_sks[t]));
            for &a in &fors_auths[t] {
                sig.extend_from_slice(&node_to_bytes(a));
            }
        }

        let mut current_msg = pk_fors;
        for (j, &(tree_j, leaf_j)) in layers.iter().enumerate() {
            let layer = j as u8;
            let mut leaves = vec![[0u32; 4]; P::XMSS_LEAVES];
            let mut tbl = [[[0u32; 4]; 16]; LEN];
            let mut leaf = 0usize;
            #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
            while leaf + 16 <= P::XMSS_LEAVES {
                let res = if (leaf_j as usize) >= leaf && (leaf_j as usize) < leaf + 16 {
                    self.midstate.wots_pkgen_16leaves(
                        self.sk_seed,
                        layer,
                        tree_j,
                        leaf as u32,
                        Some(((leaf_j as usize) - leaf, &mut tbl)),
                    )
                } else {
                    self.midstate.wots_pkgen_16leaves(self.sk_seed, layer, tree_j, leaf as u32, None)
                };
                leaves[leaf..leaf + 16].copy_from_slice(&res);
                leaf += 16;
            }
            while leaf + 4 <= P::XMSS_LEAVES {
                let res = if (leaf_j as usize) >= leaf && (leaf_j as usize) < leaf + 4 {
                    self.midstate.wots_pkgen_4leaves_capture(
                        self.sk_seed,
                        layer,
                        tree_j,
                        leaf as u32,
                        (leaf_j as usize) - leaf,
                        &mut tbl,
                    )
                } else {
                    self.midstate.wots_pkgen_4leaves(self.sk_seed, layer, tree_j, leaf as u32)
                };
                leaves[leaf..leaf + 4].copy_from_slice(&res);
                leaf += 4;
            }
            let lens = wots_lengths(current_msg);
            for c in 0..LEN {
                sig.extend_from_slice(&node_to_bytes(tbl[c][lens[c] as usize]));
            }
            let (root, auth) = merkle_reduce_with_auth(
                &self.midstate,
                adrs_m0(layer, tree_j, ADRS_TREE, 0),
                leaves,
                P::HP,
                0,
                leaf_j as usize,
            );
            for a in auth {
                sig.extend_from_slice(&node_to_bytes(a));
            }
            current_msg = root;
        }
        sig
    }

    /// High-performance LPT work-stealing parallel signing on a persistent `FastPool`.
    /// Captures signing WOTS+ chain tables in flight during Phase 1 (eliminating Phase-3 re-signing!)
    /// and collapses `128f` (`HP <= 4`) to a single pool barrier!
    pub fn sign_fast_pool(
        &self,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cached_top: Option<&CachedTopTree<P>>,
    ) -> Vec<u8> {
        let opt = opt_rand.unwrap_or(self.pk_seed);
        let r = prf_msg(&self.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg::<34>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        }

        let (idx_tree, idx_leaf, fors_indices, layers_arr) =
            parse_digest_stack::<P>(&digest_buf[..P::M]);
        let layers = &layers_arr[..P::D];
        let active_layers = if cached_top.is_some() { P::D - 1 } else { P::D };
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        let batch_width = if P::XMSS_LEAVES >= 16 { 16usize } else { 4usize };
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        let batch_width = 4usize;
        let leaf_batches_per_layer = P::XMSS_LEAVES / batch_width;
        let total_leaf_batches = active_layers * leaf_batches_per_layer;

        let fors_sks = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K]);
        let fors_auths = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K * P::A]);
        let fors_roots = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K]);
        let all_xmss_leaves = SyncUnsafeSlice::new(vec![[0u32; 4]; active_layers * P::XMSS_LEAVES]);
        let wots_tables = SyncUnsafeSlice::new(vec![[[[0u32; 4]; 16]; LEN]; active_layers]);

        let fors_first = P::A >= 10;
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let split_tail = !fors_first && total_leaf_batches >= 4 && !std::is_x86_feature_detected!("avx512f");
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let split_tail = !fors_first && total_leaf_batches >= 4;
        let coarse_batches = if split_tail { total_leaf_batches - 4 } else { total_leaf_batches };
        let tail_leaves = if split_tail { 16 } else { 0 };
        let total_tasks = P::K + coarse_batches + tail_leaves;

        pool.run_tasks(total_tasks, &|task_id: usize| {
            if fors_first {
                if task_id < P::K {
                    let t = task_id;
                    let (sk_val, auth, root) = self.midstate.fors_tree_stack(
                        self.sk_seed,
                        adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf),
                        adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf),
                        P::A,
                        (t as u32) << P::A,
                        fors_indices[t],
                    );
                    unsafe {
                        *fors_sks.ptr().add(t) = sk_val;
                        *fors_roots.ptr().add(t) = root;
                        let ap = fors_auths.ptr().add(t * P::A);
                        core::ptr::copy_nonoverlapping(auth.as_ptr(), ap, P::A);
                    }
                } else {
                    let idx = task_id - P::K;
                    let j = idx / leaf_batches_per_layer;
                    let base_leaf = (idx % leaf_batches_per_layer) * batch_width;
                    let (tree_j, leaf_j) = layers[j];
                    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
                    if batch_width == 16 {
                        let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 16 {
                            unsafe {
                                let tbl = &mut *wots_tables.ptr().add(j);
                                self.midstate.wots_pkgen_16leaves(
                                    self.sk_seed,
                                    j as u8,
                                    tree_j,
                                    base_leaf as u32,
                                    Some(((leaf_j as usize) - base_leaf, tbl)),
                                )
                            }
                        } else {
                            self.midstate.wots_pkgen_16leaves(
                                self.sk_seed,
                                j as u8,
                                tree_j,
                                base_leaf as u32,
                                None,
                            )
                        };
                        unsafe {
                            let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                            core::ptr::copy_nonoverlapping(res.as_ptr(), dst, 16);
                        }
                        return;
                    }
                    let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 4 {
                        unsafe {
                            let tbl = &mut *wots_tables.ptr().add(j);
                            self.midstate.wots_pkgen_4leaves_capture(
                                self.sk_seed,
                                j as u8,
                                tree_j,
                                base_leaf as u32,
                                (leaf_j as usize) - base_leaf,
                                tbl,
                            )
                        }
                    } else {
                        self.midstate.wots_pkgen_4leaves(self.sk_seed, j as u8, tree_j, base_leaf as u32)
                    };
                    unsafe {
                        let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                        *dst = res[0];
                        *dst.add(1) = res[1];
                        *dst.add(2) = res[2];
                        *dst.add(3) = res[3];
                    }
                }
            } else if task_id < coarse_batches {
                let idx = task_id;
                let j = idx / leaf_batches_per_layer;
                let base_leaf = (idx % leaf_batches_per_layer) * 4;
                let (tree_j, leaf_j) = layers[j];
                let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 4 {
                    unsafe {
                        let tbl = &mut *wots_tables.ptr().add(j);
                        self.midstate.wots_pkgen_4leaves_capture(
                            self.sk_seed,
                            j as u8,
                            tree_j,
                            base_leaf as u32,
                            (leaf_j as usize) - base_leaf,
                            tbl,
                        )
                    }
                } else {
                    self.midstate.wots_pkgen_4leaves(self.sk_seed, j as u8, tree_j, base_leaf as u32)
                };
                unsafe {
                    let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                    *dst = res[0];
                    *dst.add(1) = res[1];
                    *dst.add(2) = res[2];
                    *dst.add(3) = res[3];
                }
            } else if task_id < coarse_batches + tail_leaves {
                // Fine-grained single-leaf tail tasks for 128f LPT load balance
                let tail_i = task_id - coarse_batches;
                let global_leaf = coarse_batches * 4 + tail_i;
                let j = global_leaf / P::XMSS_LEAVES;
                let leaf = global_leaf % P::XMSS_LEAVES;
                let (tree_j, leaf_j) = layers[j];
                let pk_leaf = if leaf == leaf_j as usize {
                    let tbl = self
                        .midstate
                        .wots_chain_table(self.sk_seed, j as u8, tree_j, leaf as u32);
                    let mut ends = [[0u32; 4]; LEN];
                    for c in 0..LEN {
                        ends[c] = tbl[c][15];
                    }
                    unsafe {
                        *wots_tables.ptr().add(j) = tbl;
                    }
                    self.midstate.hash_tl_nodes(
                        adrs_c_bytes(j as u8, tree_j, ADRS_WOTS_PK, leaf as u32, 0, 0),
                        &ends,
                    )
                } else {
                    self.midstate.wots_pkgen(self.sk_seed, j as u8, tree_j, leaf as u32)
                };
                unsafe {
                    *all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + leaf) = pk_leaf;
                }
            } else {
                let t = task_id - coarse_batches - tail_leaves;
                let (sk_val, auth, root) = self.midstate.fors_tree_stack(
                    self.sk_seed,
                    adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf),
                    adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf),
                    P::A,
                    (t as u32) << P::A,
                    fors_indices[t],
                );
                unsafe {
                    *fors_sks.ptr().add(t) = sk_val;
                    *fors_roots.ptr().add(t) = root;
                    let ap = fors_auths.ptr().add(t * P::A);
                    core::ptr::copy_nonoverlapping(auth.as_ptr(), ap, P::A);
                }
            }
        });

        let fors_sks = fors_sks.into_inner();
        let fors_auths = fors_auths.into_inner();
        let fors_roots = fors_roots.into_inner();
        let all_xmss_leaves = all_xmss_leaves.into_inner();
        let wots_tables = wots_tables.into_inner();

        let pk_fors = self.midstate.hash_tl_nodes(
            adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots,
        );

        let mut xmss_roots = [[0u32; 4]; 22];
        let mut xmss_auths = [[0u32; 4]; 22 * 9];

        if P::HP <= 4 {
            // 128f: inline stack Merkle reduction (154 hashes = ~2.3 us, ZERO extra barriers!)
            for j in 0..active_layers {
                let (tree_j, leaf_j) = layers[j];
                let m0 = adrs_m0(j as u8, tree_j, ADRS_TREE, 0);
                let mut buf = [[0u32; 4]; 16];
                let mut len = P::XMSS_LEAVES;
                buf[..len].copy_from_slice(&all_xmss_leaves[j * len..(j + 1) * len]);
                let mut idx = leaf_j as usize;
                for h in 1..=P::HP {
                    xmss_auths[j * P::HP + (h - 1)] = buf[idx ^ 1];
                    let next_len = len / 2;
                    if next_len >= 4 {
                        let out = self.midstate.hash_h_4way(m0, h as u32, 0, &buf[..8]);
                        buf[..4].copy_from_slice(&out);
                    } else {
                        for p in 0..next_len {
                            buf[p] = self.midstate.hash_h(m0, h as u32, p as u32, buf[2 * p], buf[2 * p + 1]);
                        }
                    }
                    len = next_len;
                    idx >>= 1;
                }
                xmss_roots[j] = buf[0];
            }
        } else {
            // 128s: parallel Merkle reduction across layers (no extra WOTS barrier!)
            let roots_ptr = xmss_roots.as_mut_ptr() as usize;
            let auths_ptr = xmss_auths.as_mut_ptr() as usize;
            pool.run_tasks(active_layers, &|j: usize| {
                let (tree_j, leaf_j) = layers[j];
                let start = j * P::XMSS_LEAVES;
                let leaves = all_xmss_leaves[start..start + P::XMSS_LEAVES].to_vec();
                let (root, auth) = merkle_reduce_with_auth(
                    &self.midstate,
                    adrs_m0(j as u8, tree_j, ADRS_TREE, 0),
                    leaves,
                    P::HP,
                    0,
                    leaf_j as usize,
                );
                unsafe {
                    *(roots_ptr as *mut Node).add(j) = root;
                    let ap = (auths_ptr as *mut Node).add(j * P::HP);
                    for (k, &a) in auth.iter().enumerate() {
                        *ap.add(k) = a;
                    }
                }
            });
        }

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);
        for t in 0..P::K {
            sig.extend_from_slice(&node_to_bytes(fors_sks[t]));
            for k in 0..P::A {
                sig.extend_from_slice(&node_to_bytes(fors_auths[t * P::A + k]));
            }
        }

        let mut cur_msg = pk_fors;
        for j in 0..P::D {
            if j < active_layers {
                let lens = wots_lengths(cur_msg);
                let tbl = &wots_tables[j];
                for c in 0..LEN {
                    sig.extend_from_slice(&node_to_bytes(tbl[c][lens[c] as usize]));
                }
                for k in 0..P::HP {
                    sig.extend_from_slice(&node_to_bytes(xmss_auths[j * P::HP + k]));
                }
                cur_msg = xmss_roots[j];
            } else {
                let (tree_j, leaf_j) = layers[j];
                let w = wots_sign_node(&self.midstate, self.sk_seed, cur_msg, j as u8, tree_j, leaf_j);
                for n in w {
                    sig.extend_from_slice(&node_to_bytes(n));
                }
                let cached = cached_top.expect("cached top tree");
                for a in cached.auth_path(leaf_j) {
                    sig.extend_from_slice(&node_to_bytes(a));
                }
            }
        }
        debug_assert_eq!(sig.len(), P::SIG_LEN);
        sig
    }

    /// High-performance parallel signing accelerated by a multi-layer `CachedHypertree<P>`.
    /// Skips computing the top `cache.depth()` XMSS layers completely (100% FIPS 205 bit-identical!).
    pub fn sign_fast_pool_cached(
        &self,
        pool: &FastPool,
        ctx: &[u8],
        msg: &[u8],
        opt_rand: Option<[u8; N]>,
        cache: &CachedHypertree<P>,
    ) -> Vec<u8> {
        let opt = opt_rand.unwrap_or(self.pk_seed);
        let r = prf_msg(&self.sk_prf, &opt, ctx, msg);
        let mut digest_buf = [0u8; 34];
        if P::M == 30 {
            digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        } else {
            digest_buf.copy_from_slice(&h_msg::<34>(&r, &self.pk_seed, &self.pk_root, ctx, msg));
        }

        let (idx_tree, idx_leaf, fors_indices, layers_arr) =
            parse_digest_stack::<P>(&digest_buf[..P::M]);
        let layers = &layers_arr[..P::D];
        let active_layers = P::D - cache.depth();
        #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
        let batch_width = if P::XMSS_LEAVES >= 16 { 16usize } else { 4usize };
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        let batch_width = 4usize;
        let leaf_batches_per_layer = P::XMSS_LEAVES / batch_width;
        let total_leaf_batches = active_layers * leaf_batches_per_layer;

        let fors_sks = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K]);
        let fors_auths = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K * P::A]);
        let fors_roots = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K]);
        let all_xmss_leaves = SyncUnsafeSlice::new(vec![[0u32; 4]; active_layers * P::XMSS_LEAVES]);
        let wots_tables = SyncUnsafeSlice::new(vec![[[[0u32; 4]; 16]; LEN]; active_layers]);
        let cached_wots_sigs = SyncUnsafeSlice::new(vec![[[0u32; 4]; LEN]; cache.depth()]);
        let boundary_table = SyncUnsafeSlice::new(vec![[[[0u32; 4]; 16]; LEN]; 1]);

        let fors_first = P::A >= 10;
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let split_tail = !fors_first && total_leaf_batches >= 4 && !std::is_x86_feature_detected!("avx512f");
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let split_tail = !fors_first && total_leaf_batches >= 4;
        let coarse_batches = if split_tail { total_leaf_batches - 4 } else { total_leaf_batches };
        let tail_leaves = if split_tail { 16 } else { 0 };
        // Cached layers (active_layers+1..D) have KNOWN msg = cache.root(j-1) before Phase 1!
        // Boundary layer (active_layers) precomputes its 16-step WOTS table in Phase 1 too!
        let cached_sign_tasks = cache.depth();
        let total_tasks = P::K + coarse_batches + tail_leaves + cached_sign_tasks;

        pool.run_tasks(total_tasks, &|task_id: usize| {
            if task_id < cached_sign_tasks {
                let ci = task_id;
                let j = active_layers + ci;
                let (tree_j, leaf_j) = layers[j];
                if ci == 0 && active_layers > 0 {
                    // Boundary layer signs xmss_roots[active_layers - 1]; precompute chain table!
                    let tbl = self
                        .midstate
                        .wots_chain_table(self.sk_seed, j as u8, tree_j, leaf_j);
                    unsafe {
                        *boundary_table.ptr() = tbl;
                    }
                } else if ci > 0 {
                    // Cached layer j > active_layers signs KNOWN cache.root(j - 1)!
                    let prev_msg = cache.root(j - 1, layers[j - 1].0);
                    let w = wots_sign_node(
                        &self.midstate,
                        self.sk_seed,
                        prev_msg,
                        j as u8,
                        tree_j,
                        leaf_j,
                    );
                    unsafe {
                        *cached_wots_sigs.ptr().add(ci) = w;
                    }
                }
                return;
            }
            let tid = task_id - cached_sign_tasks;
            if fors_first {
                if tid < P::K {
                    let t = tid;
                    let (sk_val, auth, root) = self.midstate.fors_tree_stack(
                        self.sk_seed,
                        adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf),
                        adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf),
                        P::A,
                        (t as u32) << P::A,
                        fors_indices[t],
                    );
                    unsafe {
                        *fors_sks.ptr().add(t) = sk_val;
                        *fors_roots.ptr().add(t) = root;
                        let ap = fors_auths.ptr().add(t * P::A);
                        core::ptr::copy_nonoverlapping(auth.as_ptr(), ap, P::A);
                    }
                } else {
                    let idx = tid - P::K;
                    let j = idx / leaf_batches_per_layer;
                    let base_leaf = (idx % leaf_batches_per_layer) * batch_width;
                    let (tree_j, leaf_j) = layers[j];
                    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
                    if batch_width == 16 {
                        let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 16 {
                            unsafe {
                                let tbl = &mut *wots_tables.ptr().add(j);
                                self.midstate.wots_pkgen_16leaves(
                                    self.sk_seed,
                                    j as u8,
                                    tree_j,
                                    base_leaf as u32,
                                    Some(((leaf_j as usize) - base_leaf, tbl)),
                                )
                            }
                        } else {
                            self.midstate.wots_pkgen_16leaves(
                                self.sk_seed,
                                j as u8,
                                tree_j,
                                base_leaf as u32,
                                None,
                            )
                        };
                        unsafe {
                            let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                            core::ptr::copy_nonoverlapping(res.as_ptr(), dst, 16);
                        }
                        return;
                    }
                    let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 4 {
                        unsafe {
                            let tbl = &mut *wots_tables.ptr().add(j);
                            self.midstate.wots_pkgen_4leaves_capture(
                                self.sk_seed,
                                j as u8,
                                tree_j,
                                base_leaf as u32,
                                (leaf_j as usize) - base_leaf,
                                tbl,
                            )
                        }
                    } else {
                        self.midstate.wots_pkgen_4leaves(self.sk_seed, j as u8, tree_j, base_leaf as u32)
                    };
                    unsafe {
                        let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                        *dst = res[0];
                        *dst.add(1) = res[1];
                        *dst.add(2) = res[2];
                        *dst.add(3) = res[3];
                    }
                }
            } else if tid < coarse_batches {
                let idx = tid;
                let j = idx / leaf_batches_per_layer;
                let base_leaf = (idx % leaf_batches_per_layer) * 4;
                let (tree_j, leaf_j) = layers[j];
                let res = if (leaf_j as usize) >= base_leaf && (leaf_j as usize) < base_leaf + 4 {
                    unsafe {
                        let tbl = &mut *wots_tables.ptr().add(j);
                        self.midstate.wots_pkgen_4leaves_capture(
                            self.sk_seed,
                            j as u8,
                            tree_j,
                            base_leaf as u32,
                            (leaf_j as usize) - base_leaf,
                            tbl,
                        )
                    }
                } else {
                    self.midstate.wots_pkgen_4leaves(self.sk_seed, j as u8, tree_j, base_leaf as u32)
                };
                unsafe {
                    let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                    *dst = res[0];
                    *dst.add(1) = res[1];
                    *dst.add(2) = res[2];
                    *dst.add(3) = res[3];
                }
            } else if tid < coarse_batches + tail_leaves {
                let tail_i = tid - coarse_batches;
                let global_leaf = coarse_batches * 4 + tail_i;
                let j = global_leaf / P::XMSS_LEAVES;
                let leaf = global_leaf % P::XMSS_LEAVES;
                let (tree_j, leaf_j) = layers[j];
                let pk_leaf = if leaf == leaf_j as usize {
                    let tbl = self
                        .midstate
                        .wots_chain_table(self.sk_seed, j as u8, tree_j, leaf as u32);
                    let mut ends = [[0u32; 4]; LEN];
                    for c in 0..LEN {
                        ends[c] = tbl[c][15];
                    }
                    unsafe {
                        *wots_tables.ptr().add(j) = tbl;
                    }
                    self.midstate.hash_tl_nodes(
                        adrs_c_bytes(j as u8, tree_j, ADRS_WOTS_PK, leaf as u32, 0, 0),
                        &ends,
                    )
                } else {
                    self.midstate.wots_pkgen(self.sk_seed, j as u8, tree_j, leaf as u32)
                };
                unsafe {
                    *all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + leaf) = pk_leaf;
                }
            } else {
                let t = tid - coarse_batches - tail_leaves;
                let (sk_val, auth, root) = self.midstate.fors_tree_stack(
                    self.sk_seed,
                    adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf),
                    adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf),
                    P::A,
                    (t as u32) << P::A,
                    fors_indices[t],
                );
                unsafe {
                    *fors_sks.ptr().add(t) = sk_val;
                    *fors_roots.ptr().add(t) = root;
                    let ap = fors_auths.ptr().add(t * P::A);
                    core::ptr::copy_nonoverlapping(auth.as_ptr(), ap, P::A);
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

        let pk_fors = self.midstate.hash_tl_nodes(
            adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots,
        );

        let mut xmss_roots = [[0u32; 4]; 22];
        let mut xmss_auths = [[0u32; 4]; 22 * 9];

        if active_layers > 0 {
            if P::HP <= 4 {
                for j in 0..active_layers {
                    let (tree_j, leaf_j) = layers[j];
                    let m0 = adrs_m0(j as u8, tree_j, ADRS_TREE, 0);
                    let mut buf = [[0u32; 4]; 16];
                    let mut len = P::XMSS_LEAVES;
                    buf[..len].copy_from_slice(&all_xmss_leaves[j * len..(j + 1) * len]);
                    let mut idx = leaf_j as usize;
                    for h in 1..=P::HP {
                        xmss_auths[j * P::HP + (h - 1)] = buf[idx ^ 1];
                        let next_len = len / 2;
                        if next_len >= 4 {
                            let out = self.midstate.hash_h_4way(m0, h as u32, 0, &buf[..8]);
                            buf[..4].copy_from_slice(&out);
                        } else {
                            for p in 0..next_len {
                                buf[p] = self.midstate.hash_h(m0, h as u32, p as u32, buf[2 * p], buf[2 * p + 1]);
                            }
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
                    let (root, auth) = merkle_reduce_with_auth(
                        &self.midstate,
                        adrs_m0(j as u8, tree_j, ADRS_TREE, 0),
                        leaves,
                        P::HP,
                        0,
                        leaf_j as usize,
                    );
                    unsafe {
                        *(roots_ptr as *mut Node).add(j) = root;
                        let ap = (auths_ptr as *mut Node).add(j * P::HP);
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
            sig.extend_from_slice(&node_to_bytes(fors_sks[t]));
            for k in 0..P::A {
                sig.extend_from_slice(&node_to_bytes(fors_auths[t * P::A + k]));
            }
        }

        let mut cur_msg = pk_fors;
        for j in 0..P::D {
            if j < active_layers {
                let lens = wots_lengths(cur_msg);
                let tbl = &wots_tables[j];
                for c in 0..LEN {
                    sig.extend_from_slice(&node_to_bytes(tbl[c][lens[c] as usize]));
                }
                for k in 0..P::HP {
                    sig.extend_from_slice(&node_to_bytes(xmss_auths[j * P::HP + k]));
                }
                cur_msg = xmss_roots[j];
            } else {
                let ci = j - active_layers;
                let (tree_j, leaf_j) = layers[j];
                if ci == 0 && active_layers > 0 {
                    let lens = wots_lengths(cur_msg);
                    let tbl = &boundary_table[0];
                    for c in 0..LEN {
                        sig.extend_from_slice(&node_to_bytes(tbl[c][lens[c] as usize]));
                    }
                } else if ci == 0 {
                    let w = wots_sign_node(&self.midstate, self.sk_seed, cur_msg, j as u8, tree_j, leaf_j);
                    for n in w {
                        sig.extend_from_slice(&node_to_bytes(n));
                    }
                } else {
                    for n in cached_wots_sigs[ci] {
                        sig.extend_from_slice(&node_to_bytes(n));
                    }
                }
                cache.write_auth_path(j, tree_j, leaf_j, &mut sig);
                cur_msg = cache.root(j, tree_j);
            }
        }
        debug_assert_eq!(sig.len(), P::SIG_LEN);
        sig
    }
}

fn compute_fors_tree<P: Sha2Cat1Params>(
    mid: &Sha256Midstate,
    sk_seed: Node,
    idx_tree: u64,
    idx_leaf: u32,
    t: usize,
    target_local: u32,
) -> (Node, Vec<Node>, Node) {
    let base_idx = (t as u32) << P::A;
    let m0_prf = adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf);
    let m0_tree = adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf);
    let (sk, auth_arr, root) = mid.fors_tree_stack(sk_seed, m0_prf, m0_tree, P::A, base_idx, target_local);
    (sk, auth_arr[..P::A].to_vec(), root)
}

fn parse_digest<P: Sha2Cat1Params>(digest: &[u8]) -> (u64, u32, Vec<u32>, Vec<(u64, u32)>) {
    let md = &digest[0..P::MD_BYTES];
    let tmp_tree = &digest[P::MD_BYTES..P::MD_BYTES + P::TREE_BYTES];
    let tmp_leaf = &digest[P::MD_BYTES + P::TREE_BYTES..P::MD_BYTES + P::TREE_BYTES + P::LEAF_BYTES];

    let tree_mask = if P::TREE_BITS == 64 { u64::MAX } else { (1u64 << P::TREE_BITS) - 1 };
    let leaf_mask = (1u64 << P::HP) - 1;

    let mut idx_tree = 0u64;
    for &b in tmp_tree {
        idx_tree = (idx_tree << 8) | (b as u64);
    }
    idx_tree &= tree_mask;

    let mut idx_leaf_u64 = 0u64;
    for &b in tmp_leaf {
        idx_leaf_u64 = (idx_leaf_u64 << 8) | (b as u64);
    }
    let idx_leaf = (idx_leaf_u64 & leaf_mask) as u32;

    let mut fors_indices = vec![0u32; P::K];
    base_2b(md, P::A, &mut fors_indices);

    let mut layers = Vec::with_capacity(P::D);
    let mut cur_tree = idx_tree;
    let mut cur_leaf = idx_leaf;
    for j in 0..P::D {
        layers.push((cur_tree, cur_leaf));
        if j + 1 < P::D {
            cur_leaf = (cur_tree & leaf_mask) as u32;
            cur_tree >>= P::HP;
        }
    }
    (idx_tree, idx_leaf, fors_indices, layers)
}

/// Zero-allocation digest parser for `verify`.
#[inline]
pub(crate) fn parse_digest_stack<P: Sha2Cat1Params>(
    digest: &[u8],
) -> (u64, u32, [u32; 33], [(u64, u32); 22]) {
    let ka_bytes = (P::K * P::A).div_ceil(8);
    let tree_bits = P::H - P::HP;
    let tree_bytes = tree_bits.div_ceil(8);
    let leaf_bytes = P::HP.div_ceil(8);

    let md = &digest[..ka_bytes];
    let tmp_idx_tree = &digest[ka_bytes..ka_bytes + tree_bytes];
    let tmp_idx_leaf = &digest[ka_bytes + tree_bytes..ka_bytes + tree_bytes + leaf_bytes];

    let tree_mask: u64 = if tree_bits >= 64 { u64::MAX } else { (1u64 << tree_bits) - 1 };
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

/// Fast zero-allocation FIPS 205 verifier using PK.seed midstate + 4-way register-resident ARMv8 SHA-256.
pub fn verify<P: Sha2Cat1Params>(pk: &[u8; 32], ctx: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    if sig.len() != P::SIG_LEN || ctx.len() > 255 {
        return false;
    }
    let mut pk_seed = [0u8; N];
    let mut pk_root = [0u8; N];
    pk_seed.copy_from_slice(&pk[..16]);
    pk_root.copy_from_slice(&pk[16..32]);
    let mid = Sha256Midstate::from_pk_seed(&pk_seed);

    let mut r = [0u8; N];
    r.copy_from_slice(&sig[..16]);
    let mut digest_buf = [0u8; 34];
    if P::M == 30 {
        digest_buf[..30].copy_from_slice(&h_msg::<30>(&r, &pk_seed, &pk_root, ctx, msg));
    } else {
        digest_buf.copy_from_slice(&h_msg::<34>(&r, &pk_seed, &pk_root, ctx, msg));
    }
    let (idx_tree, idx_leaf, fors_indices, layers) = parse_digest_stack::<P>(&digest_buf[..P::M]);

    let mut pos = N;
    let m0_fors = adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf);
    let mut fors_roots = [[0u32; 4]; 33];
    let tree_stride = (1 + P::A) * N;
    let mut t = 0usize;
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    while t + 4 <= P::K {
        let batch = (P::K - t).min(16);
        let mut idxs = [0u32; 16];
        let mut sks = [[0u32; 4]; 16];
        let mut base_pos = [0usize; 16];
        for l in 0..16 {
            let ti = t + l.min(batch - 1);
            let p_off = pos + (ti - t) * tree_stride;
            base_pos[l] = p_off;
            sks[l] = bytes_to_node(sig[p_off..p_off + N].try_into().unwrap());
            idxs[l] = ((ti as u32) << P::A) + fors_indices[ti];
        }
        let nodes = mid.fors_verify_16trees_fast(m0_fors, P::A, idxs, sks, sig, base_pos, batch);
        fors_roots[t..t + batch].copy_from_slice(&nodes[..batch]);
        pos += batch * tree_stride;
        t += batch;
    }
    while t < P::K {
        let batch = (P::K - t).min(4);
        if batch >= 2 {
            let mut idxs = [0u32; 4];
            let mut sks = [[0u32; 4]; 4];
            let mut base_pos = [0usize; 4];
            for l in 0..4 {
                let ti = t + l.min(batch - 1);
                let p_off = pos + (ti - t) * tree_stride;
                base_pos[l] = p_off;
                sks[l] = bytes_to_node(sig[p_off..p_off + N].try_into().unwrap());
                idxs[l] = ((ti as u32) << P::A) + fors_indices[ti];
            }
            let nodes = mid.fors_verify_4trees_fast(m0_fors, P::A, idxs, sks, sig, base_pos);
            fors_roots[t..t + batch].copy_from_slice(&nodes[..batch]);
            pos += batch * tree_stride;
            t += batch;
        } else {
            let sk_node = bytes_to_node(sig[pos..pos + N].try_into().unwrap());
            pos += N;
            let mut tree_idx = ((t as u32) << P::A) + fors_indices[t];
            let mut node = mid.hash_f(m0_fors, 0, tree_idx, sk_node);
            for h in 1..=P::A {
                let auth = bytes_to_node(sig[pos..pos + N].try_into().unwrap());
                pos += N;
                let is_right = (tree_idx & 1) == 1;
                tree_idx >>= 1;
                node = if is_right {
                    mid.hash_h(m0_fors, h as u32, tree_idx, auth, node)
                } else {
                    mid.hash_h(m0_fors, h as u32, tree_idx, node, auth)
                };
            }
            fors_roots[t] = node;
            t += 1;
        }
    }

    let mut current_node = mid.hash_tl_nodes(
        adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
        &fors_roots[..P::K],
    );

    for (j, &(tree_j, leaf_j)) in layers[..P::D].iter().enumerate() {
        let layer = j as u8;
        let mut wots_sig = [[0u32; 4]; LEN];
        for slot in &mut wots_sig {
            *slot = bytes_to_node(sig[pos..pos + N].try_into().unwrap());
            pos += N;
        }
        let mut node = wots_pk_from_sig(&mid, &wots_sig, current_node, layer, tree_j, leaf_j);
        let m0_tree = adrs_m0(layer, tree_j, ADRS_TREE, 0);
        let mut tree_idx = leaf_j;
        for h in 1..=P::HP {
            let auth = bytes_to_node(sig[pos..pos + N].try_into().unwrap());
            pos += N;
            let is_right = (tree_idx & 1) == 1;
            tree_idx >>= 1;
            node = if is_right {
                mid.hash_h(m0_tree, h as u32, tree_idx, auth, node)
            } else {
                mid.hash_h(m0_tree, h as u32, tree_idx, node, auth)
            };
        }
        current_node = node;
    }

    node_to_bytes(current_node) == pk_root
}

/// Parallel batch verification of independent FIPS 205 `SLH-DSA-SHA2` signatures using `FastPool`.
/// Each item is `(pk, ctx, msg, sig)`; returns one verdict per item in input order.
pub fn verify_batch<P: Sha2Cat1Params>(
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
    if n >= ((pool.num_threads() / 2).max(1) * 16) && std::is_x86_feature_detected!("avx512f") {
        let tiles = n / 16;
        let tail_start = tiles * 16;
        let tail_n = n - tail_start;
        pool.run_tasks(tiles + tail_n, &|tid| {
            if tid < tiles {
                let base = tid * 16;
                let slice = &items[base..base + 16];
                let all_valid_shape = slice
                    .iter()
                    .all(|&(_, ctx, _, sig)| sig.len() == P::SIG_LEN && ctx.len() <= 255);
                if all_valid_shape {
                    let tile: &[VerifyItem<'_>; 16] = slice.try_into().unwrap();
                    let verdicts = unsafe { crate::sha2::verify_16sigs_avx512::<P>(tile) };
                    unsafe {
                        let dst = (res_ptr as *mut bool).add(base);
                        core::ptr::copy_nonoverlapping(verdicts.as_ptr(), dst, 16);
                    }
                } else {
                    for (l, &(pk, ctx, msg, sig)) in slice.iter().enumerate() {
                        let ok = verify::<P>(pk, ctx, msg, sig);
                        unsafe {
                            *(res_ptr as *mut bool).add(base + l) = ok;
                        }
                    }
                }
            } else {
                let i = tail_start + (tid - tiles);
                let (pk, ctx, msg, sig) = items[i];
                let ok = verify::<P>(pk, ctx, msg, sig);
                unsafe {
                    *(res_ptr as *mut bool).add(i) = ok;
                }
            }
        });
        return results;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if n >= ((pool.num_threads() / 2).max(1) * 4) && std::arch::is_aarch64_feature_detected!("sha2")
    {
        let tiles = n / 4;
        let tail_start = tiles * 4;
        let tail_n = n - tail_start;
        pool.run_tasks(tiles + tail_n, &|tid| {
            if tid < tiles {
                let base = tid * 4;
                let slice = &items[base..base + 4];
                let all_valid_shape = slice
                    .iter()
                    .all(|&(_, ctx, _, sig)| sig.len() == P::SIG_LEN && ctx.len() <= 255);
                if all_valid_shape {
                    let tile: &[VerifyItem<'_>; 4] = slice.try_into().unwrap();
                    let verdicts = unsafe { crate::sha2::verify_4sigs_aarch64::<P>(tile) };
                    unsafe {
                        let dst = (res_ptr as *mut bool).add(base);
                        core::ptr::copy_nonoverlapping(verdicts.as_ptr(), dst, 4);
                    }
                } else {
                    for (l, &(pk, ctx, msg, sig)) in slice.iter().enumerate() {
                        let ok = verify::<P>(pk, ctx, msg, sig);
                        unsafe {
                            *(res_ptr as *mut bool).add(base + l) = ok;
                        }
                    }
                }
            } else {
                let i = tail_start + (tid - tiles);
                let (pk, ctx, msg, sig) = items[i];
                let ok = verify::<P>(pk, ctx, msg, sig);
                unsafe {
                    *(res_ptr as *mut bool).add(i) = ok;
                }
            }
        });
        return results;
    }
    pool.run_tasks(n, &|i| {
        let (pk, ctx, msg, sig) = items[i];
        let ok = verify::<P>(pk, ctx, msg, sig);
        unsafe {
            *(res_ptr as *mut bool).add(i) = ok;
        }
    });
    results
}
