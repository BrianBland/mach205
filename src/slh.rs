//! High-performance FIPS 205 SLH-DSA-SHA2-128{s,f} implementation.
//!
//! 100% NIST FIPS 205 conforming (pure ML/SLH-DSA `M' = 0x00 || len(ctx) || ctx || M`).
//! Uses register-resident big-endian `[u32; 4]` nodes, PK.seed midstate caching,
//! 4-way interleaved ARMv8 SHA-256 hardware instructions, and LPT work-stealing on `FastPool`.

use core::cell::UnsafeCell;
use core::marker::PhantomData;
use sha2::{Digest, Sha256};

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

/// Computes `PRF_msg(SK.prf, opt_rand, M') = Trunc_n(HMAC-SHA256(SK.prf, opt_rand || M'))`.
pub fn prf_msg(sk_prf: &[u8; N], opt_rand: &[u8; N], ctx: &[u8], msg: &[u8]) -> [u8; N] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..N {
        ipad[i] ^= sk_prf[i];
        opad[i] ^= sk_prf[i];
    }
    let mut h = Sha256::new();
    h.update(&ipad); h.update(opt_rand); h.update([0u8, ctx.len() as u8]); h.update(ctx); h.update(msg);
    let inner = h.finalize();
    let mut h2 = Sha256::new();
    h2.update(&opad); h2.update(&inner);
    let outer = h2.finalize();
    let mut out = [0u8; N];
    out.copy_from_slice(&outer[..N]);
    out
}

/// Computes `H_msg(R, PK.seed, PK.root, M') = MGF1-SHA256(R || PK.seed || SHA-256(R || PK.seed || PK.root || M'), m)`.
pub fn h_msg<const M: usize>(
    r: &[u8; N],
    pk_seed: &[u8; N],
    pk_root: &[u8; N],
    ctx: &[u8],
    msg: &[u8],
) -> [u8; M] {
    let mut h = Sha256::new();
    h.update(r); h.update(pk_seed); h.update(pk_root); h.update([0u8, ctx.len() as u8]); h.update(ctx); h.update(msg);
    let inner = h.finalize();
    let mut mgf_seed = [0u8; 64];
    mgf_seed[..16].copy_from_slice(r);
    mgf_seed[16..32].copy_from_slice(pk_seed);
    mgf_seed[32..64].copy_from_slice(&inner);

    let mut out = [0u8; M];
    let mut written = 0usize;
    let mut counter = 0u32;
    while written < M {
        let ctr = counter.to_be_bytes();
        let mut h2 = Sha256::new();
        h2.update(&mgf_seed); h2.update(&ctr);
        let block = h2.finalize();
        let take = (M - written).min(32);
        out[written..written + take].copy_from_slice(&block[..take]);
        written += take;
        counter += 1;
    }
    out
}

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
    let m0_prf = adrs_m0(layer, tree, ADRS_WOTS_PRF, leaf);
    let m0_hash = adrs_m0(layer, tree, ADRS_WOTS_HASH, leaf);
    let mut sig = [[0u32; 4]; LEN];
    for c in 0..LEN {
        let mut x = mid.hash_f(m0_prf, c as u32, 0, sk_seed);
        for step in 0..lens[c] {
            x = mid.hash_f(m0_hash, c as u32, step as u32, x);
        }
        sig[c] = x;
    }
    sig
}

/// Computes a WOTS+ public key from a WOTS+ signature during verification.
pub fn wots_pk_from_sig(
    mid: &Sha256Midstate,
    sig: &[Node; LEN],
    msg_node: Node,
    layer: u8,
    tree: u64,
    leaf: u32,
) -> Node {
    let lens = wots_lengths(msg_node);
    let m0_hash = adrs_m0(layer, tree, ADRS_WOTS_HASH, leaf);
    let mut ends = [[0u32; 4]; LEN];
    for c in 0..LEN {
        let mut x = sig[c];
        for step in lens[c]..15 {
            x = mid.hash_f(m0_hash, c as u32, step as u32, x);
        }
        ends[c] = x;
    }
    mid.hash_tl_nodes(adrs_c_bytes(layer, tree, ADRS_WOTS_PK, leaf, 0, 0), &ends)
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
        for t in 0..P::K {
            let (sk_val, auth, root) = compute_fors_tree::<P>(
                &self.midstate,
                self.sk_seed,
                idx_tree,
                idx_leaf,
                t,
                fors_indices[t],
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
            let wots_sig = wots_sign_node(&self.midstate, self.sk_seed, current_msg, layer, tree_j, leaf_j);
            for w in wots_sig {
                sig.extend_from_slice(&node_to_bytes(w));
            }
            let mut leaves = vec![[0u32; 4]; P::XMSS_LEAVES];
            let mut leaf = 0usize;
            while leaf + 4 <= P::XMSS_LEAVES {
                let res = self.midstate.wots_pkgen_4leaves(self.sk_seed, layer, tree_j, leaf as u32);
                leaves[leaf..leaf + 4].copy_from_slice(&res);
                leaf += 4;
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
        let digest = if P::M == 30 {
            h_msg::<30>(&r, &self.pk_seed, &self.pk_root, ctx, msg).to_vec()
        } else {
            h_msg::<34>(&r, &self.pk_seed, &self.pk_root, ctx, msg).to_vec()
        };

        let (idx_tree, idx_leaf, fors_indices, layers) = parse_digest::<P>(&digest);
        let active_layers = if cached_top.is_some() { P::D - 1 } else { P::D };
        let leaf_batches_per_layer = P::XMSS_LEAVES / 4;
        let total_leaf_batches = active_layers * leaf_batches_per_layer;

        let fors_sks = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K]);
        let fors_auths = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K * P::A]);
        let fors_roots = SyncUnsafeSlice::new(vec![[0u32; 4]; P::K]);
        let all_xmss_leaves = SyncUnsafeSlice::new(vec![[0u32; 4]; active_layers * P::XMSS_LEAVES]);

        let fors_first = P::A >= 10;
        let total_tasks = P::K + total_leaf_batches;

        pool.run_tasks(total_tasks, &|task_id: usize| {
            let (is_fors, idx) = if fors_first {
                if task_id < P::K { (true, task_id) } else { (false, task_id - P::K) }
            } else if task_id < total_leaf_batches {
                (false, task_id)
            } else {
                (true, task_id - total_leaf_batches)
            };

            if is_fors {
                let t = idx;
                let (sk_val, auth, root) = compute_fors_tree::<P>(
                    &self.midstate,
                    self.sk_seed,
                    idx_tree,
                    idx_leaf,
                    t,
                    fors_indices[t],
                );
                unsafe {
                    *fors_sks.ptr().add(t) = sk_val;
                    *fors_roots.ptr().add(t) = root;
                    let ap = fors_auths.ptr().add(t * P::A);
                    for (k, &a) in auth.iter().enumerate() {
                        *ap.add(k) = a;
                    }
                }
            } else {
                let j = idx / leaf_batches_per_layer;
                let base_leaf = (idx % leaf_batches_per_layer) * 4;
                let (tree_j, _) = layers[j];
                let res = self.midstate.wots_pkgen_4leaves(
                    self.sk_seed,
                    j as u8,
                    tree_j,
                    base_leaf as u32,
                );
                unsafe {
                    let dst = all_xmss_leaves.ptr().add(j * P::XMSS_LEAVES + base_leaf);
                    *dst = res[0];
                    *dst.add(1) = res[1];
                    *dst.add(2) = res[2];
                    *dst.add(3) = res[3];
                }
            }
        });

        let fors_sks = fors_sks.into_inner();
        let fors_auths = fors_auths.into_inner();
        let fors_roots = fors_roots.into_inner();
        let all_xmss_leaves = all_xmss_leaves.into_inner();

        let pk_fors = self.midstate.hash_tl_nodes(
            adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
            &fors_roots,
        );

        let xmss_roots = SyncUnsafeSlice::new(vec![[0u32; 4]; active_layers]);
        let xmss_auths = SyncUnsafeSlice::new(vec![[0u32; 4]; active_layers * P::HP]);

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
                *xmss_roots.ptr().add(j) = root;
                let ap = xmss_auths.ptr().add(j * P::HP);
                for (k, &a) in auth.iter().enumerate() {
                    *ap.add(k) = a;
                }
            }
        });

        let xmss_roots = xmss_roots.into_inner();
        let xmss_auths = xmss_auths.into_inner();

        let mut layer_msgs = Vec::with_capacity(P::D);
        layer_msgs.push(pk_fors);
        for j in 0..P::D - 1 {
            layer_msgs.push(xmss_roots[j]);
        }

        let wots_sigs = SyncUnsafeSlice::new(vec![[[0u32; 4]; LEN]; P::D]);
        pool.run_tasks(P::D, &|j: usize| {
            let (tree_j, leaf_j) = layers[j];
            let w = wots_sign_node(&self.midstate, self.sk_seed, layer_msgs[j], j as u8, tree_j, leaf_j);
            unsafe {
                *wots_sigs.ptr().add(j) = w;
            }
        });
        let wots_sigs = wots_sigs.into_inner();

        let mut sig = Vec::with_capacity(P::SIG_LEN);
        sig.extend_from_slice(&r);
        for t in 0..P::K {
            sig.extend_from_slice(&node_to_bytes(fors_sks[t]));
            for k in 0..P::A {
                sig.extend_from_slice(&node_to_bytes(fors_auths[t * P::A + k]));
            }
        }
        for j in 0..P::D {
            for w in wots_sigs[j] {
                sig.extend_from_slice(&node_to_bytes(w));
            }
            if j < active_layers {
                for k in 0..P::HP {
                    sig.extend_from_slice(&node_to_bytes(xmss_auths[j * P::HP + k]));
                }
            } else {
                let cached = cached_top.expect("cached top tree");
                for a in cached.auth_path(layers[j].1) {
                    sig.extend_from_slice(&node_to_bytes(a));
                }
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
    let target_global = base_idx + target_local;
    let m0_prf = adrs_m0(0, idx_tree, ADRS_FORS_PRF, idx_leaf);
    let m0_tree = adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf);

    let mut leaves = vec![[0u32; 4]; P::FORS_LEAVES];
    let mut sk_val = None;
    let mut i = 0usize;
    while i + 4 <= P::FORS_LEAVES {
        let res = mid.fors_4leaves(sk_seed, m0_prf, m0_tree, base_idx + i as u32, target_global, &mut sk_val);
        leaves[i..i + 4].copy_from_slice(&res);
        i += 4;
    }
    let (root, auth) = merkle_reduce_with_auth(mid, m0_tree, leaves, P::A, base_idx, target_local as usize);
    (sk_val.expect("target inside FORS tree"), auth, root)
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

/// Fast FIPS 205 verifier using PK.seed midstate + ARMv8 SHA-256 hardware acceleration.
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
    let digest = if P::M == 30 {
        h_msg::<30>(&r, &pk_seed, &pk_root, ctx, msg).to_vec()
    } else {
        h_msg::<34>(&r, &pk_seed, &pk_root, ctx, msg).to_vec()
    };
    let (idx_tree, idx_leaf, fors_indices, layers) = parse_digest::<P>(&digest);

    let mut pos = N;
    let m0_fors = adrs_m0(0, idx_tree, ADRS_FORS_TREE, idx_leaf);
    let mut fors_roots = Vec::with_capacity(P::K);
    for t in 0..P::K {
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
        fors_roots.push(node);
    }

    let mut current_node = mid.hash_tl_nodes(
        adrs_c_bytes(0, idx_tree, ADRS_FORS_ROOTS, idx_leaf, 0, 0),
        &fors_roots,
    );

    for (j, &(tree_j, leaf_j)) in layers.iter().enumerate() {
        let layer = j as u8;
        let mut wots_sig = [[0u32; 4]; LEN];
        for c in 0..LEN {
            wots_sig[c] = bytes_to_node(sig[pos..pos + N].try_into().unwrap());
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
