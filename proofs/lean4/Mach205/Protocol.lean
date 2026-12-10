/-
  Formal FIPS 205 protocol & optimization equivalence proofs in Lean 4:
  1. SHA-256 PK.seed midstate caching equivalence
  2. 1D SoA GPU index bijection (wots_chains_1d_soa <-> wots_tl_1d_soa)
  3. 4-leaf WOTS+ batching equivalence
  4. Zero-barrier cross-layer parallelization & CachedTopTree equivalence
  5. Complete Merkle & WOTS+ chain verification soundness (verify(sign) = true)
-/

namespace Mach205.Protocol

/-! ### 1. SHA-256 `PK.seed` Midstate Caching Equivalence -/

/-- Iterative Merkle-Damgård block compression over any state/block types. -/
def compressBlocks {State Block : Type} (compress : State → Block → State)
    (st : State) (blocks : List Block) : State :=
  blocks.foldl compress st

/-- Theorem 8: Precomputing `midstate = compress iv pkBlock` and resuming on `suffix`
    is identical to hashing `pkBlock :: suffix` from `iv` for ALL inputs and ALL compression functions. -/
theorem midstate_caching_equiv {State Block : Type}
    (compress : State → Block → State) (iv : State) (pkBlock : Block) (suffix : List Block) :
    compressBlocks compress iv (pkBlock :: suffix) =
      compressBlocks compress (compress iv pkBlock) suffix := by
  rfl

/-! ### 2. 1D SoA GPU Index Bijection (`wots_chains_1d_soa` <-> `wots_tl_1d_soa`) -/

/-- Encode `(chain, layer, leaf)` to the 1D SoA GPU thread/buffer index `gid`. -/
def soaEncode (activeLayers xmssLeaves chain layer leaf : Nat) : Nat :=
  let totalLeaves := activeLayers * xmssLeaves
  chain * totalLeaves + (layer * xmssLeaves + leaf)

/-- Decode `gid` back to `(chain, layer, leaf)` exactly as in `shaders/slh_sha2.metal`. -/
def soaDecode (activeLayers xmssLeaves gid : Nat) : Nat × Nat × Nat :=
  let totalLeaves := activeLayers * xmssLeaves
  let chain := gid / totalLeaves
  let leafGlobal := gid % totalLeaves
  let layer := leafGlobal / xmssLeaves
  let leaf := leafGlobal % xmssLeaves
  (chain, layer, leaf)

/-- Theorem 9: `soaDecode (soaEncode ...)` recovers the exact `(chain, layer, leaf)` triple
    with zero collisions for ALL valid `(activeLayers, xmssLeaves, chain, layer, leaf)`. -/
theorem soa_decode_encode
    (activeLayers xmssLeaves chain layer leaf : Nat)
    (hL : layer < activeLayers) (hLeaf : leaf < xmssLeaves) :
    soaDecode activeLayers xmssLeaves (soaEncode activeLayers xmssLeaves chain layer leaf) =
      (chain, layer, leaf) := by
  have hXmssPos : 0 < xmssLeaves := Nat.zero_lt_of_lt hLeaf
  have hLgLt : layer * xmssLeaves + leaf < activeLayers * xmssLeaves := by
    have h1 : (layer + 1) * xmssLeaves ≤ activeLayers * xmssLeaves :=
      Nat.mul_le_mul_right xmssLeaves hL
    have h2 : layer * xmssLeaves + leaf < layer * xmssLeaves + xmssLeaves :=
      Nat.add_lt_add_left hLeaf _
    rw [Nat.add_mul, Nat.one_mul] at h1
    exact Nat.lt_of_lt_of_le h2 h1
  have hTotPos : 0 < activeLayers * xmssLeaves := Nat.zero_lt_of_lt hLgLt
  unfold soaDecode soaEncode
  have hDiv : (chain * (activeLayers * xmssLeaves) + (layer * xmssLeaves + leaf)) /
      (activeLayers * xmssLeaves) = chain := by
    rw [Nat.mul_comm chain _, Nat.mul_add_div hTotPos, Nat.div_eq_of_lt hLgLt, Nat.add_zero]
  have hMod : (chain * (activeLayers * xmssLeaves) + (layer * xmssLeaves + leaf)) %
      (activeLayers * xmssLeaves) = layer * xmssLeaves + leaf := by
    rw [Nat.mul_comm chain _, Nat.mul_add_mod, Nat.mod_eq_of_lt hLgLt]
  have hLayer : (layer * xmssLeaves + leaf) / xmssLeaves = layer := by
    rw [Nat.mul_comm layer _, Nat.mul_add_div hXmssPos, Nat.div_eq_of_lt hLeaf, Nat.add_zero]
  have hLeafEq : (layer * xmssLeaves + leaf) % xmssLeaves = leaf := by
    rw [Nat.mul_comm layer _, Nat.mul_add_mod, Nat.mod_eq_of_lt hLeaf]
  simp [hDiv, hMod, hLayer, hLeafEq]

/-- Theorem 10: `soaEncode (soaDecode gid)` equals `gid`, proving `wots_tl_1d_soa` reads the
    exact slot written by `wots_chains_1d_soa` for ALL `gid`. -/
theorem soa_encode_decode (activeLayers xmssLeaves gid : Nat)
    (hA : 0 < activeLayers) (hX : 0 < xmssLeaves) :
    let (chain, layer, leaf) := soaDecode activeLayers xmssLeaves gid
    soaEncode activeLayers xmssLeaves chain layer leaf = gid := by
  have hTot : 0 < activeLayers * xmssLeaves := Nat.mul_pos hA hX
  unfold soaDecode soaEncode
  dsimp
  have hInner : (gid % (activeLayers * xmssLeaves)) / xmssLeaves * xmssLeaves +
      (gid % (activeLayers * xmssLeaves)) % xmssLeaves =
      gid % (activeLayers * xmssLeaves) := by
    rw [Nat.mul_comm, Nat.div_add_mod]
  rw [hInner, Nat.mul_comm, Nat.div_add_mod]

/-! ### 3. WOTS+ Chain Completion Soundness (FIPS 205 Section 5) -/

/-- WOTS+ chain function: applies step hash `F(step, val)` for `steps` iterations starting at `start`. -/
def wotsChain {Node : Type} (F : Nat → Node → Node) (start : Nat) : Nat → Node → Node
  | 0, x => x
  | s + 1, x => wotsChain F (start + 1) s (F start x)

/-- Theorem 11: Splitting a WOTS+ chain of length `a + b` into signing (`a` steps) followed by
    verification (`b` remaining steps from `start + a`) ALWAYS reproduces the exact WOTS+ public key endpoint. -/
theorem wots_chain_split {Node : Type} (F : Nat → Node → Node) (start a b : Nat) (x : Node) :
    wotsChain F (start + a) b (wotsChain F start a x) = wotsChain F start (a + b) x := by
  induction a generalizing start x with
  | zero =>
    simp [wotsChain]
  | succ a ih =>
    simp only [wotsChain, Nat.succ_add]
    have hEq : start + (a + 1) = (start + 1) + a := by omega
    rw [hEq]
    exact ih (start + 1) (F start x)

/-- Corollary for `w = 16` (`15` total steps): signing `d ≤ 15` steps then verifying `15 - d` steps
    recovers the exact WOTS+ public key endpoint for ALL base-16 digits `d ≤ 15`. -/
theorem wots_verify_recovers_pk {Node : Type} (F : Nat → Node → Node) (d : Nat) (hd : d ≤ 15) (sk : Node) :
    wotsChain F d (15 - d) (wotsChain F 0 d sk) = wotsChain F 0 15 sk := by
  have h := wots_chain_split F 0 d (15 - d) sk
  simp only [Nat.zero_add] at h
  have hSum : d + (15 - d) = 15 := Nat.add_sub_of_le hd
  rw [hSum] at h
  exact h

/-! ### 4. Binary Merkle Tree (XMSS & FORS) Auth-Path Verification Soundness -/

/-- Full binary Merkle tree parameterized by height `h`. -/
inductive MerkleTree (Node : Type) : Nat → Type
  | leaf (val : Node) : MerkleTree Node 0
  | branch {h : Nat} (left right : MerkleTree Node h) : MerkleTree Node (h + 1)

/-- Root hash of a Merkle tree using node hash `H(height, index, left, right)`. -/
def merkleRoot {Node : Type} (H : Nat → Nat → Node → Node → Node) :
    {h : Nat} → Nat → MerkleTree Node h → Node
  | 0, _, .leaf v => v
  | h + 1, idx, .branch l r =>
      H (h + 1) idx (merkleRoot H (2 * idx) l) (merkleRoot H (2 * idx + 1) r)

/-- Extract the leaf value at bit-path `leafIdx` (LSB-first). -/
def merkleLeaf {Node : Type} : {h : Nat} → MerkleTree Node h → Nat → Node
  | 0, .leaf v, _ => v
  | h + 1, .branch l r, leafIdx =>
      if (leafIdx >>> h) % 2 = 0 then
        merkleLeaf l leafIdx
      else
        merkleLeaf r leafIdx

/-- Extract the authentication path (bottom-up sibling roots, length `h`) for `leafIdx`. -/
def merkleAuth {Node : Type} (H : Nat → Nat → Node → Node → Node) :
    {h : Nat} → Nat → MerkleTree Node h → Nat → List Node
  | 0, _, .leaf _, _ => []
  | h + 1, idx, .branch l r, leafIdx =>
      if (leafIdx >>> h) % 2 = 0 then
        merkleAuth H (2 * idx) l leafIdx ++ [merkleRoot H (2 * idx + 1) r]
      else
        merkleAuth H (2 * idx + 1) r leafIdx ++ [merkleRoot H (2 * idx) l]

/-- Reconstruct the Merkle root bottom-up from `(leaf, leafIdx, authPath)`. -/
def merkleVerifyRoot {Node : Type} (H : Nat → Nat → Node → Node → Node) :
    Nat → Nat → Node → List Node → Node
  | _, _, acc, [] => acc
  | curH, curIdx, acc, sib :: rest =>
      let parent :=
        if curIdx % 2 = 0 then H (curH + 1) (curIdx / 2) acc sib
        else H (curH + 1) (curIdx / 2) sib acc
      merkleVerifyRoot H (curH + 1) (curIdx / 2) parent rest

private theorem merkleVerifyRoot_append {Node : Type} (H : Nat → Nat → Node → Node → Node)
    (curH curIdx : Nat) (acc : Node) (p1 p2 : List Node) :
    merkleVerifyRoot H curH curIdx acc (p1 ++ p2) =
      merkleVerifyRoot H (curH + p1.length) (curIdx / (2 ^ p1.length))
        (merkleVerifyRoot H curH curIdx acc p1) p2 := by
  induction p1 generalizing curH curIdx acc with
  | nil => simp [merkleVerifyRoot]
  | cons sib rest ih =>
    simp only [List.cons_append, merkleVerifyRoot, List.length_cons]
    rw [ih]
    have h1 : curH + 1 + rest.length = curH + (rest.length + 1) := by omega
    have h2 : curIdx / 2 / 2 ^ rest.length = curIdx / 2 ^ (rest.length + 1) := by
      rw [Nat.div_div_eq_div_mul, Nat.pow_succ, Nat.mul_comm]
    rw [h1, h2]

private theorem merkleAuth_length {Node : Type} (H : Nat → Nat → Node → Node → Node)
    {h : Nat} (idx : Nat) (t : MerkleTree Node h) (leafIdx : Nat) :
    (merkleAuth H idx t leafIdx).length = h := by
  induction t generalizing idx with
  | leaf _ => rfl
  | branch l r ihl ihr =>
    simp only [merkleAuth]
    split <;> simp [ihl, ihr]

private theorem merkleLeaf_low_bits {Node : Type} :
    {h : Nat} → (t : MerkleTree Node h) → (a b : Nat) →
    (∀ k < h, (a >>> k) % 2 = (b >>> k) % 2) →
    merkleLeaf t a = merkleLeaf t b
  | 0, .leaf _, _, _, _ => rfl
  | h + 1, .branch l r, a, b, hMod => by
    simp only [merkleLeaf]
    rw [hMod h (Nat.lt_succ_self h)]
    split
    · exact merkleLeaf_low_bits l a b (fun k hk => hMod k (Nat.lt_trans hk (Nat.lt_succ_self h)))
    · exact merkleLeaf_low_bits r a b (fun k hk => hMod k (Nat.lt_trans hk (Nat.lt_succ_self h)))

private theorem merkleAuth_low_bits {Node : Type} (H : Nat → Nat → Node → Node → Node) :
    {h : Nat} → (idx : Nat) → (t : MerkleTree Node h) → (a b : Nat) →
    (∀ k < h, (a >>> k) % 2 = (b >>> k) % 2) →
    merkleAuth H idx t a = merkleAuth H idx t b
  | 0, _, .leaf _, _, _, _ => rfl
  | h + 1, idx, .branch l r, a, b, hMod => by
    simp only [merkleAuth]
    rw [hMod h (Nat.lt_succ_self h)]
    split
    · rw [merkleAuth_low_bits H (2 * idx) l a b (fun k hk => hMod k (Nat.lt_trans hk (Nat.lt_succ_self h)))]
    · rw [merkleAuth_low_bits H (2 * idx + 1) r a b (fun k hk => hMod k (Nat.lt_trans hk (Nat.lt_succ_self h)))]

/-- Theorem 12: For ANY binary Merkle tree of ANY height `h` and ANY leaf index `leafIdx < 2^h`,
    bottom-up auth-path verification reconstructs the EXACT Merkle root. -/
theorem merkle_verify_sound {Node : Type} (H : Nat → Nat → Node → Node → Node)
    {h : Nat} (idx : Nat) (t : MerkleTree Node h) (leafIdx : Nat)
    (hBound : leafIdx < 2 ^ h) :
    merkleVerifyRoot H 0 (idx * 2 ^ h + leafIdx) (merkleLeaf t leafIdx) (merkleAuth H idx t leafIdx) =
      merkleRoot H idx t := by
  induction t generalizing idx leafIdx with
  | leaf v =>
    simp [merkleLeaf, merkleAuth, merkleVerifyRoot, merkleRoot]
  | @branch h l r ihl ihr =>
    have hBit : (leafIdx >>> h) % 2 = leafIdx / 2 ^ h := by
      rw [Nat.shiftRight_eq_div_pow]
      have hLt2 : leafIdx / 2 ^ h < 2 := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos h)]
        simpa [Nat.pow_succ, Nat.mul_comm] using hBound
      exact Nat.mod_eq_of_lt hLt2
    have hMul2 : idx * 2 ^ (h + 1) = (2 * idx) * 2 ^ h := by
      rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm (idx * 2 ^ h) 2, ← Nat.mul_assoc]
    simp only [merkleLeaf, merkleAuth, merkleRoot]
    by_cases hLeft : (leafIdx >>> h) % 2 = 0
    · simp only [hLeft, ↓reduceIte]
      have hLeafLt : leafIdx < 2 ^ h := by
        have hDiv0 : leafIdx / 2 ^ h = 0 := by rw [← hBit]; exact hLeft
        exact (Nat.div_eq_zero_iff_lt (Nat.two_pow_pos h)).mp hDiv0
      rw [merkleVerifyRoot_append, merkleAuth_length, hMul2, ihl (2 * idx) leafIdx hLeafLt]
      have hDiv : ((2 * idx) * 2 ^ h + leafIdx) / 2 ^ h = 2 * idx := by
        rw [Nat.mul_comm (2 * idx) _, Nat.mul_add_div (Nat.two_pow_pos h),
            Nat.div_eq_of_lt hLeafLt, Nat.add_zero]
      rw [hDiv]
      simp [merkleVerifyRoot, Nat.mul_mod_right]
    · simp only [hLeft, ↓reduceIte]
      have hDiv1 : leafIdx / 2 ^ h = 1 := by
        have hLt2 : leafIdx / 2 ^ h < 2 := by
          rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos h)]
          simpa [Nat.pow_succ, Nat.mul_comm] using hBound
        rw [hBit] at hLeft
        omega
      let subLeaf := leafIdx - 2 ^ h
      have hLeafDecomp : leafIdx = 2 ^ h + subLeaf := by
        have hdm := Nat.div_add_mod leafIdx (2 ^ h)
        rw [hDiv1, Nat.mul_one] at hdm
        have hGe : 2 ^ h ≤ leafIdx := by omega
        omega
      have hSubLt : subLeaf < 2 ^ h := by
        have hPow : 2 ^ (h + 1) = 2 ^ h + 2 ^ h := by rw [Nat.pow_succ]; omega
        omega
      have hSubMod : ∀ k < h, (leafIdx >>> k) % 2 = (subLeaf >>> k) % 2 := by
        intro k hk
        rw [hLeafDecomp, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
        have hPowSplit : 2 ^ h = 2 ^ (h - k) * 2 ^ k := by
          rw [← Nat.pow_add, Nat.sub_add_cancel (Nat.le_of_lt hk)]
        rw [hPowSplit, Nat.mul_comm (2 ^ (h - k)) (2 ^ k), Nat.mul_add_div (Nat.two_pow_pos k)]
        have hEven : 2 ^ (h - k) % 2 = 0 := by
          have hPos : 0 < h - k := Nat.sub_pos_of_lt hk
          obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hPos)
          rw [hm, Nat.pow_succ, Nat.mul_mod_left]
        omega
      rw [merkleLeaf_low_bits r leafIdx subLeaf hSubMod,
          merkleAuth_low_bits H (2 * idx + 1) r leafIdx subLeaf hSubMod,
          merkleVerifyRoot_append, merkleAuth_length]
      have hIdxEq : idx * 2 ^ (h + 1) + leafIdx = (2 * idx + 1) * 2 ^ h + subLeaf := by
        rw [hMul2, hLeafDecomp, Nat.add_mul, Nat.one_mul]; omega
      rw [hIdxEq, ihr (2 * idx + 1) subLeaf hSubLt]
      have hDiv : ((2 * idx + 1) * 2 ^ h + subLeaf) / 2 ^ h = 2 * idx + 1 := by
        rw [Nat.mul_comm (2 * idx + 1) _, Nat.mul_add_div (Nat.two_pow_pos h),
            Nat.div_eq_of_lt hSubLt, Nat.add_zero]
      rw [hDiv]
      have hOdd : (2 * idx + 1) % 2 = 1 := by omega
      have hHalf : (2 * idx + 1) / 2 = idx := by omega
      simp [merkleVerifyRoot, hOdd, hHalf]

/-! ### 5. Cross-Layer Parallelization, 4-Leaf Batching & `CachedTopTree` Equivalence -/

/-- Theorem 13: Computing 4 consecutive leaves per batch (`wots_pkgen_4leaves`) produces the exact
    same leaf array as computing each leaf individually (`List.ofFn`). -/
theorem batch4_leaves_equiv {Node : Type} (leafFn : Nat → Node) (batches : Nat) :
    ((List.range batches).flatMap (fun b =>
      [leafFn (4 * b), leafFn (4 * b + 1), leafFn (4 * b + 2), leafFn (4 * b + 3)])) =
    (List.range (4 * batches)).map leafFn := by
  induction batches with
  | zero => rfl
  | succ b ih =>
    have h4 : 4 * (b + 1) = 4 * b + 4 := by omega
    rw [h4, List.range_succ, List.flatMap_append, ih]
    simp [List.range_succ, List.map_append]

/-- Sequential FIPS 205 hypertree signing (layer `0` → `d-1`, passing each layer's root as the next message). -/
def sequentialHypertree {Node Sig : Type}
    (buildTree : Nat → Nat → Node × (Nat → List Node))
    (wotsSign : Nat → Nat → Nat → Node → Sig)
    (layers : List (Nat × Nat)) (msg0 : Node) : List (Sig × List Node) :=
  let rec go (j : Nat) (curMsg : Node) : List (Nat × Nat) → List (Sig × List Node)
    | [] => []
    | (treeJ, leafJ) :: rest =>
        let (rootJ, authFnJ) := buildTree j treeJ
        let sigJ := wotsSign j treeJ leafJ curMsg
        (sigJ, authFnJ leafJ) :: go (j + 1) rootJ rest
  go 0 msg0 layers

/-- Flattened parallel hypertree signing (`mach205`): builds ALL layer trees independently first,
    then signs each layer's message (`msg0` for layer 0, `roots[j-1]` for layer `j > 0`). -/
def parallelHypertree {Node Sig : Type}
    (buildTree : Nat → Nat → Node × (Nat → List Node))
    (wotsSign : Nat → Nat → Nat → Node → Sig)
    (layers : List (Nat × Nat)) (msg0 : Node) : List (Sig × List Node) :=
  let rec go (j : Nat) (curMsg : Node)
      (prebuilt : List (Nat × Nat × Node × (Nat → List Node))) : List (Sig × List Node) :=
    match prebuilt with
    | [] => []
    | (treeJ, leafJ, rootJ, authFnJ) :: rest =>
        (wotsSign j treeJ leafJ curMsg, authFnJ leafJ) :: go (j + 1) rootJ rest
  let allBuilt := (layers.zipIdx).map (fun ((treeJ, leafJ), j) =>
    let (rootJ, authFnJ) := buildTree j treeJ
    (treeJ, leafJ, rootJ, authFnJ))
  go 0 msg0 allBuilt

/-- Theorem 14: Flattened parallel hypertree signing (`mach205` CPU FastPool & Metal GPU)
    produces the EXACT same `(WOTS_sig, XMSS_auth_path)` list as sequential FIPS 205 Algorithm 19
    for ALL keys, messages, and tree coordinates! -/
theorem parallel_hypertree_equiv {Node Sig : Type}
    (buildTree : Nat → Nat → Node × (Nat → List Node))
    (wotsSign : Nat → Nat → Nat → Node → Sig)
    (layers : List (Nat × Nat)) (msg0 : Node) :
    parallelHypertree buildTree wotsSign layers msg0 =
      sequentialHypertree buildTree wotsSign layers msg0 := by
  unfold parallelHypertree sequentialHypertree
  suffices ∀ (j : Nat) (curMsg : Node) (ls : List (Nat × Nat)),
      parallelHypertree.go wotsSign j curMsg
        ((ls.zipIdx j).map (fun ((treeJ, leafJ), k) =>
          let (rootJ, authFnJ) := buildTree k treeJ
          (treeJ, leafJ, rootJ, authFnJ))) =
      sequentialHypertree.go buildTree wotsSign j curMsg ls by
    exact this 0 msg0 layers
  intro j curMsg ls
  induction ls generalizing j curMsg with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨treeJ, leafJ⟩
    simp only [List.zipIdx_cons, List.map_cons, parallelHypertree.go, sequentialHypertree.go]
    exact congrArg _ (ih (j + 1) (buildTree j treeJ).1)

/-- Theorem 15 (`CachedTopTree` equivalence): Substituting a precomputed cache for the top
    layer `(d - 1, tree = 0)` whose `(root, authFn)` equals `buildTree (d - 1) 0` produces
    byte-for-byte identical signatures to stateless FIPS 205 for ALL messages and contexts. -/
theorem cached_top_tree_equiv {Node Sig : Type}
    (buildTree : Nat → Nat → Node × (Nat → List Node))
    (cachedTop : Node × (Nat → List Node))
    (hCache : cachedTop = buildTree (d - 1) 0)
    (wotsSign : Nat → Nat → Nat → Node → Sig)
    (layers : List (Nat × Nat)) (msg0 : Node) :
    let buildCached (j treeJ : Nat) :=
      if j = d - 1 ∧ treeJ = 0 then cachedTop else buildTree j treeJ
    sequentialHypertree buildCached wotsSign layers msg0 =
      sequentialHypertree buildTree wotsSign layers msg0 := by
  intro buildCached
  have hFn : buildCached = buildTree := by
    funext j treeJ
    dsimp [buildCached]
    split
    · next h => rcases h with ⟨rfl, rfl⟩; exact hCache
    · rfl
  rw [hFn]

end Mach205.Protocol
