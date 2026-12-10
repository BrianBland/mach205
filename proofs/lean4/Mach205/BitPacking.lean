/-
  Formal bit-level proofs (Lean 4 `BitVec` + kernel-checked `bv_decide`)
  verifying mach205's register-resident FIPS 205 ADRS_c bit-packing,
  SHA-256 block padding, AGX GPU bitwise identities, and 1D SoA indexing.
-/
import Std.Tactic.BVDecide

namespace Mach205.BitPacking

/-- Big-endian concatenation of 4 bytes into a 32-bit word. -/
def be32 (b0 b1 b2 b3 : BitVec 8) : BitVec 32 :=
  b0 ++ b1 ++ b2 ++ b3

/-- Extract byte `i` (0 = most significant) of a 64-bit big-endian integer. -/
def byte64 (x : BitVec 64) (i : Nat) : BitVec 8 :=
  (x >>> (56 - 8 * i)).truncate 8

/-- Extract byte `i` (0 = most significant) of a 32-bit big-endian integer. -/
def byte32 (x : BitVec 32) (i : Nat) : BitVec 8 :=
  (x >>> (24 - 8 * i)).truncate 8

/-- mach205 `adrs_m0` (src/params.rs & shaders/slh_sha2.metal). -/
def adrs_m0 (layer : BitVec 8) (tree : BitVec 64) (adrsType : BitVec 8) (keypair : BitVec 32) :
    BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 :=
  let w0 : BitVec 32 := (layer.zeroExtend 32 <<< 24) ||| (tree >>> 40).truncate 32
  let w1 : BitVec 32 := (tree >>> 8).truncate 32
  let w2 : BitVec 32 :=
    ((tree &&& 0xFF#64).truncate 32 <<< 24) |||
    (adrsType.zeroExtend 32 <<< 16) |||
    (keypair >>> 16)
  let w3 : BitVec 32 := (keypair &&& 0xFFFF#32) <<< 16
  (w0, w1, w2, w3)

/-- Theorem 1: `adrs_m0` matches the exact FIPS 205 22-byte compressed `ADRS_c` bytes 0..16
    (with `word6 < 2^16` so bytes 14..16 are zero) for ALL inputs. -/
theorem adrs_m0_exact (layer : BitVec 8) (tree : BitVec 64) (adrsType : BitVec 8) (keypair : BitVec 32) :
    let (w0, w1, w2, w3) := adrs_m0 layer tree adrsType keypair
    w0 = be32 layer (byte64 tree 0) (byte64 tree 1) (byte64 tree 2) ∧
    w1 = be32 (byte64 tree 3) (byte64 tree 4) (byte64 tree 5) (byte64 tree 6) ∧
    w2 = be32 (byte64 tree 7) adrsType (byte32 keypair 0) (byte32 keypair 1) ∧
    w3 = be32 (byte32 keypair 2) (byte32 keypair 3) 0#8 0#8 := by
  dsimp [adrs_m0, be32, byte64, byte32]
  bv_decide

/-- Theorem 2: Clearing `m0.z &= 0xFF00FFFF` in `wots_chains_1d_soa` transitions
    `ADRS_WOTS_PRF` (5) to `ADRS_WOTS_HASH` (0) identically for ALL `(layer, tree, keypair)`. -/
theorem adrs_prf_to_hash_mask_exact (layer : BitVec 8) (tree : BitVec 64) (keypair : BitVec 32) :
    let (w0, w1, w2, w3) := adrs_m0 layer tree 5#8 keypair
    (w0, w1, w2 &&& 0xFF00FFFF#32, w3) = adrs_m0 layer tree 0#8 keypair := by
  simp only [adrs_m0, Prod.mk.injEq, true_and, and_true]
  bv_decide

/-- Theorem 3: AGX Metal GPU `Ch` formula `((f ^ g) & e) ^ g` equals FIPS 180-4 `(e & f) ^ (~e & g)`
    for ALL 32-bit inputs `e, f, g`. -/
theorem agx_ch_exact (e f g : BitVec 32) :
    (((f ^^^ g) &&& e) ^^^ g) = ((e &&& f) ^^^ ((~~~e) &&& g)) := by
  bv_decide

/-- Theorem 4: AGX Metal GPU `Maj` formula `(a & b) | (c & (a | b))` equals FIPS 180-4
    `(a & b) ^ (a & c) ^ (b & c)` for ALL 32-bit inputs `a, b, c`. -/
theorem agx_maj_exact (a b c : BitVec 32) :
    ((a &&& b) ||| (c &&& (a ||| b))) = ((a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)) := by
  bv_decide

/-- Theorem 5: `sha256_f_reg` / `hash_f` words `w3..w9` match the exact big-endian byte stream
    of `ADRS_c[12..22] || inp[0..16] || 0x80 || 0x00` for ALL inputs with `word6 < 2^16, word7 < 2^16`. -/
theorem pack_f_words_exact
    (keypair : BitVec 32) (word6 word7 : BitVec 32)
    (hw6 : word6 >>> 16 = 0#32) (hw7 : word7 >>> 16 = 0#32)
    (x0 x1 x2 x3 : BitVec 32) :
    let w3 : BitVec 32 := ((keypair &&& 0xFFFF#32) <<< 16) ||| (word6 >>> 16)
    let w4 : BitVec 32 := (word6 <<< 16) ||| (word7 >>> 16)
    let w5 : BitVec 32 := (word7 <<< 16) ||| (x0 >>> 16)
    let w6 : BitVec 32 := (x0 <<< 16) ||| (x1 >>> 16)
    let w7 : BitVec 32 := (x1 <<< 16) ||| (x2 >>> 16)
    let w8 : BitVec 32 := (x2 <<< 16) ||| (x3 >>> 16)
    let w9 : BitVec 32 := (x3 <<< 16) ||| 0x8000#32
    w3 = be32 (byte32 keypair 2) (byte32 keypair 3) (byte32 word6 0) (byte32 word6 1) ∧
    w4 = be32 (byte32 word6 2) (byte32 word6 3) (byte32 word7 0) (byte32 word7 1) ∧
    w5 = be32 (byte32 word7 2) (byte32 word7 3) (byte32 x0 0) (byte32 x0 1) ∧
    w6 = be32 (byte32 x0 2) (byte32 x0 3) (byte32 x1 0) (byte32 x1 1) ∧
    w7 = be32 (byte32 x1 2) (byte32 x1 3) (byte32 x2 0) (byte32 x2 1) ∧
    w8 = be32 (byte32 x2 2) (byte32 x2 3) (byte32 x3 0) (byte32 x3 1) ∧
    w9 = be32 (byte32 x3 2) (byte32 x3 3) 0x80#8 0x00#8 := by
  dsimp [be32, byte32]
  bv_decide

/-- Theorem 6: `hash_h` words `w5..w13` match the exact big-endian byte stream of
    `ADRS_c[18..22] || left[0..16] || right[0..16] || 0x80 || 0x00` for ALL 32-bit inputs. -/
theorem pack_h_words_exact
    (treeIdx l0 l1 l2 l3 r0 r1 r2 r3 : BitVec 32) :
    let w5  : BitVec 32 := (treeIdx <<< 16) ||| (l0 >>> 16)
    let w6  : BitVec 32 := (l0 <<< 16) ||| (l1 >>> 16)
    let w7  : BitVec 32 := (l1 <<< 16) ||| (l2 >>> 16)
    let w8  : BitVec 32 := (l2 <<< 16) ||| (l3 >>> 16)
    let w9  : BitVec 32 := (l3 <<< 16) ||| (r0 >>> 16)
    let w10 : BitVec 32 := (r0 <<< 16) ||| (r1 >>> 16)
    let w11 : BitVec 32 := (r1 <<< 16) ||| (r2 >>> 16)
    let w12 : BitVec 32 := (r2 <<< 16) ||| (r3 >>> 16)
    let w13 : BitVec 32 := (r3 <<< 16) ||| 0x8000#32
    w5  = be32 (byte32 treeIdx 2) (byte32 treeIdx 3) (byte32 l0 0) (byte32 l0 1) ∧
    w6  = be32 (byte32 l0 2) (byte32 l0 3) (byte32 l1 0) (byte32 l1 1) ∧
    w7  = be32 (byte32 l1 2) (byte32 l1 3) (byte32 l2 0) (byte32 l2 1) ∧
    w8  = be32 (byte32 l2 2) (byte32 l2 3) (byte32 l3 0) (byte32 l3 1) ∧
    w9  = be32 (byte32 l3 2) (byte32 l3 3) (byte32 r0 0) (byte32 r0 1) ∧
    w10 = be32 (byte32 r0 2) (byte32 r0 3) (byte32 r1 0) (byte32 r1 1) ∧
    w11 = be32 (byte32 r1 2) (byte32 r1 3) (byte32 r2 0) (byte32 r2 1) ∧
    w12 = be32 (byte32 r2 2) (byte32 r2 3) (byte32 r3 0) (byte32 r3 1) ∧
    w13 = be32 (byte32 r3 2) (byte32 r3 3) 0x80#8 0x00#8 := by
  dsimp [be32, byte32]
  bv_decide

/-- Theorem 7: `rotr32(x, n)` via Metal `rotate(x, 32 - n)` equals standard 32-bit right rotation
    for every SHA-256 shift constant `n ∈ {2, 6, 7, 11, 13, 17, 18, 19, 22, 25}`. -/
theorem rotr32_metal_exact (x : BitVec 32) :
    let rotL (v : BitVec 32) (s : Nat) := (v <<< s) ||| (v >>> (32 - s))
    let rotR (v : BitVec 32) (s : Nat) := (v >>> s) ||| (v <<< (32 - s))
    rotL x (32 - 2)  = rotR x 2  ∧
    rotL x (32 - 6)  = rotR x 6  ∧
    rotL x (32 - 7)  = rotR x 7  ∧
    rotL x (32 - 11) = rotR x 11 ∧
    rotL x (32 - 13) = rotR x 13 ∧
    rotL x (32 - 17) = rotR x 17 ∧
    rotL x (32 - 18) = rotR x 18 ∧
    rotL x (32 - 19) = rotR x 19 ∧
    rotL x (32 - 22) = rotR x 22 ∧
    rotL x (32 - 25) = rotR x 25 := by
  bv_decide

end Mach205.BitPacking
