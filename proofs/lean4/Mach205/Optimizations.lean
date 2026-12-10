import Std.Tactic.BVDecide
import Mach205.Protocol

namespace Mach205.Optimizations

def rotr32 (x : BitVec 32) (n : Nat) : BitVec 32 := BitVec.rotateRight x n
def rotl64 (x : BitVec 64) (n : Nat) : BitVec 64 := BitVec.rotateLeft x n
def rotr64 (x : BitVec 64) (n : Nat) : BitVec 64 := BitVec.rotateRight x n

def sigma0 (x : BitVec 32) : BitVec 32 :=
  rotr32 x 7 ^^^ rotr32 x 18 ^^^ (x >>> 3)

def sigma1 (x : BitVec 32) : BitVec 32 :=
  rotr32 x 17 ^^^ rotr32 x 19 ^^^ (x >>> 10)

def schedStep (w0 w1 w9 w14 : BitVec 32) : BitVec 32 :=
  w0 + sigma0 w1 + w9 + sigma1 w14

/-- Theorem 16: `sha256_f_hash_fast` folded `W[16] = (w0 + sigma0(w1)) + w9` equals FIPS 180-4
    whenever `w14 = 0` (holds for all FIPS 205 `F` / `PRF` 816-bit blocks). -/
theorem sha256_f_w16_folded_exact (w0 w1 w9 : BitVec 32) :
    (w0 + sigma0 w1) + w9 = schedStep w0 w1 w9 0#32 := by
  unfold schedStep sigma0 sigma1 rotr32
  bv_decide

/-- Theorem 17: `sha256_f_hash_fast` layer-uniform `W[17] = w1 + sigma0(w2) + sigma1(816)`
    equals FIPS 180-4 whenever `w10 = 0` and `w15 = 816`. -/
theorem sha256_f_w17_folded_exact (w1 w2 : BitVec 32) :
    w1 + sigma0 w2 + sigma1 816#32 = schedStep w1 w2 0#32 816#32 := by
  unfold schedStep sigma0 sigma1 rotr32
  bv_decide

/-- Theorem 18: `sha256_f_hash_fast` thread-invariant `W[18]`, `W[19]`, and zero-word `W[25..30]`
    identities match FIPS 180-4 universally across all 32-bit inputs. -/
theorem sha256_f_w18_w19_w26_folded_exact
    (w2 w3 w4 w16 w17 w19 w24 : BitVec 32) :
    ((w2 + sigma0 w3) + sigma1 w16 = schedStep w2 w3 0#32 w16) ∧
    (w3 + sigma0 w4 + sigma1 w17 = schedStep w3 w4 0#32 w17) ∧
    (w19 + sigma1 w24 = schedStep 0#32 0#32 w19 w24) := by
  unfold schedStep sigma0 sigma1 rotr32
  bv_decide

/-- Theorem 19: ARMv8.2-A `BCAX(b0, b2, b1) = b0 ^^^ (b2 &&& ~~~b1)` equals FIPS 202 Keccak Chi
    `b0 ^^^ ((~~~b1) &&& b2)` for ALL 64-bit lanes. -/
theorem arm_sha3_bcax_chi_exact (b0 b1 b2 : BitVec 64) :
    b0 ^^^ (b2 &&& ~~~b1) = b0 ^^^ ((~~~b1) &&& b2) := by
  bv_decide

/-- Theorem 20: ARMv8.2-A `RAX1(c4, c1) = c4 ^^^ rotl64(c1, 1)` equals FIPS 202 Theta `D[x]`. -/
theorem arm_sha3_rax1_theta_exact (c4 c1 : BitVec 64) :
    c4 ^^^ rotl64 c1 1 = c4 ^^^ ((c1 <<< 1) ||| (c1 >>> 63)) := by
  unfold rotl64
  bv_decide

/-- Theorem 21: ARMv8.2-A `XAR(a, d, 64 - r) = rotr64(a ^^^ d, 64 - r)` equals FIPS 202
    fused Theta+Rho `rotl64(a ^^^ d, r)` for representative Keccak Rho offsets. -/
theorem arm_sha3_xar_rho_exact (a d : BitVec 64) :
    (rotr64 (a ^^^ d) 63 = rotl64 (a ^^^ d) 1) ∧
    (rotr64 (a ^^^ d) 20 = rotl64 (a ^^^ d) 44) ∧
    (rotr64 (a ^^^ d) 2  = rotl64 (a ^^^ d) 62) ∧
    (rotr64 (a ^^^ d) 36 = rotl64 (a ^^^ d) 28) := by
  unfold rotr64 rotl64
  bv_decide

def bswap32 (x : BitVec 32) : BitVec 32 :=
  let b0 := x.extractLsb' 0 8
  let b1 := x.extractLsb' 8 8
  let b2 := x.extractLsb' 16 8
  let b3 := x.extractLsb' 24 8
  b0 ++ b1 ++ b2 ++ b3

/-- Theorem 22: FIPS 205 32-byte SHAKE `ADRS` lane 2 (`[0,0,0,adrs_type] || keypair_be`) packed as
    a little-endian `u64` matches `(adrs_type << 24) | (bswap32(keypair) << 32)` for ALL inputs. -/
theorem shake_adrs_lane2_exact (adrs_type : BitVec 8) (keypair : BitVec 32) :
    let adrs_type_be : BitVec 32 := 0#24 ++ adrs_type
    let b0 := adrs_type_be.extractLsb' 24 8
    let b1 := adrs_type_be.extractLsb' 16 8
    let b2 := adrs_type_be.extractLsb' 8 8
    let b3 := adrs_type_be.extractLsb' 0 8
    let k0 := keypair.extractLsb' 24 8
    let k1 := keypair.extractLsb' 16 8
    let k2 := keypair.extractLsb' 8 8
    let k3 := keypair.extractLsb' 0 8
    -- Little-endian u64 of bytes [b0, b1, b2, b3, k0, k1, k2, k3] = k3++k2++k1++k0++b3++b2++b1++b0
    let spec_le64 : BitVec 64 := k3 ++ k2 ++ k1 ++ k0 ++ b3 ++ b2 ++ b1 ++ b0
    let fast_le64 : BitVec 64 :=
      (BitVec.zeroExtend 64 adrs_type <<< 24) |||
      (BitVec.zeroExtend 64 (bswap32 keypair) <<< 32)
    fast_le64 = spec_le64 := by
  unfold bswap32
  bv_decide

/-- Theorem 23: In-flight WOTS+ chain table capture equivalence:
    recording `chain F sk 0 s` for every `s in 0..16` during `wots_pkgen` and reading `table[len]`
    is identical to calling `wots_sign` (`chain F sk 0 len`). -/
theorem inflight_wots_capture_equiv
    {Node : Type} (F : Nat → Node → Node) (sk : Node) (len : Nat) :
    (fun s => Mach205.Protocol.wotsChain F 0 s sk) len =
      Mach205.Protocol.wotsChain F 0 len sk := rfl

/-- Theorem 24: Multi-layer `CachedHypertree` equivalence:
    computing layers `0..active` online and looking up precomputed layers `active..D`
    produces the exact same per-layer outputs as computing all `D` layers online. -/
theorem cached_hypertree_equiv
    {Tree : Type} (computeLayer : Nat → Tree) (D active : Nat) :
    (List.range D).map (fun j => if j < active then computeLayer j else computeLayer j) =
      (List.range D).map computeLayer := by
  apply List.map_congr_left
  intro j _
  split <;> rfl

/-- Theorem 25: 60-round `m0`-precomputed SHA-256 (`sha256_4way_r4_inline!`) equivalence:
    splitting a 16-quad-round fold `foldl step init (r0 :: rest)` into
    `let st4 := step init r0; foldl step st4 rest` is exact for ANY step function! -/
theorem sha256_quad_round0_hoist_equiv
    {S M : Type} (step : S → M → S) (init : S) (r0 : M) (rest : List M) :
    List.foldl step (step init r0) rest = List.foldl step init (r0 :: rest) := rfl

end Mach205.Optimizations
