# mach205

Zero-dependency (default CPU & Linux ROCm), 100% NIST FIPS 205 conforming **SLH-DSA** (`SHA2-128s`, `SHA2-128f`, `SHAKE-128s`, `SHAKE-128f`) and Ethereum **`leanSPHINCS:160-v1`** signing, verification, and high-throughput batch signing & distinct-key batch verification in Rust.

- **Zero runtime dependencies** for default CPU and Linux `rocm-gpu` builds (no `rayon`, no external `sha2` crate; `rocm-gpu` loads `libamdhip64.so`/`libhiprtc.so` via `dlopen`; only `metal` + `objc` behind `features = ["metal-gpu"]`).
- **Sub-millisecond `SLH-DSA-SHA2-128s` signing**: **`0.490 ms` stateless** / **`0.371 ms` +d2** on AMD Strix Halo ROCm GPU (`0.939 ms` pure CPU), and **`0.953 ms` stateless** / **`0.826 ms` +d2** on Apple M4 Max Metal GPU.
- **Over 1.28M distinct-key batch verifications/sec**: **`1,285.4k/s`** (`0.78 µs/sig`, **`1,043.6k/s` pure CPU**) on Strix Halo and **`712.9k/s`** (`1.40 µs/sig`) on M4 Max for `SHA2-128s`.
- **Portable zero-`unsafe` fallback (`--no-default-features`)**: auto-vectorizable 8-way Keccak & 16-way/`4×4` SHA-256 on any target (`1.9×–2.0×` faster than `slh-dsa 0.2.0` on `SHAKE-128s/128f` 1T on M4 Max).
- **Ethereum `leanSPHINCS:160-v1` (`mach205::lean_sphincs`)**: bit-exact conformance with `ethereum/lean-sphincs` (`formal/Tests/Spec.lean`), delivering **`0.219 ms` (`0.191 ms` min) `+d3` / `0.248 ms` stateless** pure-CPU signing and **`512.2k/s`** batch verify on Zen 5, and **`0.283 ms` min `+d3` / `0.457 ms` stateless** Metal GPU signing and **`427.6k/s`** hybrid batch verify on M4 Max.
- **Formally verified & exhaustively fuzzed**: 61 Lean 4.36 theorems (0 `sorry`, 0 custom axioms), 6,858 CBMC 6.11 checks on 4 production shaders, 152/152 official NIST ACVP vectors (CPU + GPU), official `leanSPHINCS` positive/negative vectors, OS-CSPRNG fuzzing, and Miri-audited `FastPool`.

---

## Benchmarks

Head-to-head median latency and distinct-key batch verification throughput across SOTA Rust, C, and Zig implementations (`rust-pq 0.2.0` + `slhdsa-metal`, `fastslhdsa 0.1.0`, `OpenSSL 4.1.1`, `slh-dsa 0.2.0`, `fips205 0.5.0`). Every mode produces 100% bit-exact deterministic NIST FIPS 205 signatures.

### Apple M4 Max

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/m4-sign-128s-dark.svg">
  <img alt="Apple M4 Max SLH-DSA-128s signing latency comparison" src="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/m4-sign-128s-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/m4-verify-dark.svg">
  <img alt="Apple M4 Max SLH-DSA verification latency and distinct-key batch verification throughput" src="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/m4-verify-light.svg">
</picture>

### AMD Strix Halo Zen 5 + Radeon 8060S (`gfx1151`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/zen5-sign-128s-dark.svg">
  <img alt="AMD Strix Halo Zen 5 and ROCm GPU SLH-DSA-128s signing latency comparison" src="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/zen5-sign-128s-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/zen5-verify-dark.svg">
  <img alt="AMD Strix Halo Zen 5 and ROCm GPU verification latency and batch throughput" src="https://raw.githubusercontent.com/BrianBland/mach205/main/docs/charts/zen5-verify-light.svg">
</picture>

Full numeric tables—including `128f` signing, batch signing (`B = 16`), cached hypertree layers, `--no-default-features` safe portable results, and reproduction commands—live in [**BENCHMARKS.md**](https://github.com/BrianBland/mach205/blob/main/BENCHMARKS.md).

---

## Quick Start

```rust
use mach205::params::Sha2_128s;
use mach205::pool::FastPool;
use mach205::slh::{CachedHypertree, SlhSigningKey, verify, verify_batch};

let sk = SlhSigningKey::<Sha2_128s>::keygen_parallel([0x11; 16], [0x22; 16], [0x33; 16]);
let pk = sk.pk_bytes();

let pool = FastPool::new(8);
let msg = b"hello post-quantum world";

// Stateless signing (zero precomputed state)
let sig = sk.sign_fast_pool(&pool, b"", msg, None, None);
assert!(verify::<Sha2_128s>(&pk, b"", msg, &sig));

// Parallel batch verification (distinct keys, contexts, messages, signatures)
assert_eq!(verify_batch::<Sha2_128s>(&pool, &[(&pk, b"", msg, &sig)]), vec![true]);

// Optional multi-layer hypertree cache (100% bit-identical deterministic signatures)
let cache = CachedHypertree::build_with_pool(&sk, 1, &pool);
let sig_cached = sk.sign_fast_pool_cached(&pool, b"", msg, None, &cache);
assert_eq!(sig, sig_cached);
```

For `SLH-DSA-SHAKE-128s` / `128f`, use `mach205::slh_shake::{Shake128s, Shake128f, ShakeSigningKey, CachedHypertreeShake, verify_shake, verify_batch_shake}`.

For Ethereum `leanSPHINCS:160-v1` (draft candidate specification under audit at `ethereum/lean-sphincs`), use `mach205::lean_sphincs`:

```rust
use mach205::lean_sphincs::{MSG_LEN, Profile, SEED_LEN, keygen, sign, verify};
use mach205::pool::FastPool;

let pool = FastPool::new(4);
let (pk, sk) = keygen(&[0x80; SEED_LEN], Profile::Standard, Some(&pool));
let msg = [0xa0; MSG_LEN];
let sig = sign(&sk, &msg, Some(&pool)).unwrap();
assert!(verify(&pk.bytes, &msg, &sig));
```

### Cargo Features

| Feature | Default | Description |
|---|:-:|---|
| `simd` | yes | Hand-tuned `aarch64` (ARMv8 `sha2` / ARMv8.2 `sha3` NEON) and `x86_64` (AVX-512 + SHA-NI, runtime-dispatched) backends. Disable with `--no-default-features` for 100% safe, zero-`unsafe` auto-vectorizable portable backends (`src/{sha2,keccak}/portable.rs`) on any target. |
| `metal-gpu` | no | Apple Silicon Metal GPU signing & distinct-key batch verification (`MetalSlhEngine`, `MetalShakeEngine`, `MetalVerifyEngine`, `lean_sphincs::gpu_metal::MetalLeanEngine`). |
| `rocm-gpu` | no | Zero-dependency Linux AMD ROCm/HIP GPU signing & distinct-key batch verification (`RocmSlhEngine`, `RocmShakeEngine`, `RocmVerifyEngine`). |

---

## Architecture

```text
src/
├── lib.rs               # Public API & re-exports
├── params.rs            # FIPS 205 Category-1 parameters & ADRS layout
├── pool.rs              # Lock-free AMP-aware FastPool
├── sha2/
│   ├── mod.rs           # Shared Sha256Midstate, SHA256_K const fn, PRF_msg / H_msg
│   ├── aarch64.rs       # ARMv8 sha2 60-round 4-way NEON backend
│   ├── x86_64.rs        # x86_64 16-way AVX-512 + SHA-NI backend
│   └── portable.rs      # 100% safe auto-vectorizable 16-way / 4x4 SoA SHA-256 (0 unsafe)
├── keccak/
│   ├── mod.rs           # Shared ShakeContext, KECCAK_RC const fn, SHAKE256 XOF
│   ├── aarch64.rs       # ARMv8.2 sha3 3-way hybrid (2 NEON + 1 GPR) backend
│   ├── x86_64.rs        # x86_64 8-way AVX-512 backend
│   └── portable.rs      # 100% safe auto-vectorizable 8-way SoA Keccak-f[1600] (0 unsafe)
├── slh.rs               # Shared FIPS 205 SLH-DSA-SHA2-128{s,f} + verify_batch
├── slh_shake.rs         # Shared FIPS 205 SLH-DSA-SHAKE-128{s,f} + verify_batch_shake
├── lean_sphincs/
│   ├── mod.rs           # Ethereum leanSPHINCS:160-v1 (CPU SIMD + HypertreeCache + verify_batch)
│   ├── keccak.rs        # Register-resident ARMv8.2 sha3 + AVX-512 + BMI1/2 + portable Keccak
│   └── gpu_metal.rs     # Apple Metal GPU leanSPHINCS (32-bit bit-interleaved + 4-to-1 FORS pyramid)
├── gpu_metal.rs         # Apple Metal GPU SHA2 hybrid signer
├── gpu_metal_shake.rs   # Apple Metal GPU SHAKE hybrid signer (bit-interleaved 32-bit)
├── gpu_metal_verify.rs  # Apple Metal GPU dense staged batch verifier (SHA2 + SHAKE)
└── gpu_rocm.rs          # Zero-dep AMD ROCm/HIP runtime + GPU sign & batch verify (SHA2 + SHAKE)
```

---

## Formal Verification & Conformance

- **Lean 4 (`proofs/lean4/`)**: **61 kernel-checked theorems**, zero `sorry`, zero custom axioms (`lake build`): 32 for FIPS 205 SLH-DSA + 29 for `leanSPHINCS:160-v1`.
- **CBMC (`proofs/cbmc/run_cbmc.sh`)**: **6,858 formal assertions & bounds/overflow checks (0 failed)** directly on mechanically projected production `shaders/slh_sha2.metal` (4,145), `shaders/slh_shake.metal` (465), `shaders/slh_verify.metal` (145), and `shaders/lean_sphincs.metal` (2,103).
- **Official NIST ACVP FIPS 205 & `ethereum/lean-sphincs` Vectors**: Offline KATs in `tests/nist_acvp.rs` and `tests/lean_sphincs.rs` (official `Spec.lean` positive + `highPublicKey`/`sum376`/`rootBit` negative vectors), plus the complete **152/152 official `usnistgov/ACVP-Server` Category-1 corpus** (`40 keyGen`, `56 sigGen` CPU+GPU, `56 sigVer` incl. **48 official malformed/negative signatures**, 0 FP / 0 FN) via `./scripts/run_nist_acvp_full.sh`.
- **OS-CSPRNG Fuzzing (`tests/fuzz_random.rs`)**: Real `/dev/urandom` fuzzing across random keys, 0–16 KB messages, 0–255 B contexts (+ rejected 256 B), hedged `opt_rand`, GPU chunk boundaries, mixed-tamper batch verification, and structural bit flips against `fips205 0.5.0` and `slh-dsa 0.2.0`.
- **Miri (`cargo +nightly miri test --lib`)**: Zero UB / zero data races on `FastPool`.

---

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
