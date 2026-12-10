# mach205

Zero-dependency (default CPU & Linux ROCm), 100% NIST FIPS 205 conforming **SLH-DSA** (`SHA2-128s`, `SHA2-128f`, `SHAKE-128s`, `SHAKE-128f`) signing, verification, and high-throughput batch signing & distinct-key batch verification in Rust.

- **Zero runtime dependencies** for default CPU and Linux `rocm-gpu` builds (no `rayon`, no external `sha2` crate; `rocm-gpu` loads `libamdhip64.so`/`libhiprtc.so` via `dlopen`; only `metal` + `objc` behind `features = ["metal-gpu"]`).
- **Sub-millisecond `SLH-DSA-SHA2-128s` signing**: **`0.490 ms` stateless** / **`0.371 ms` +d2** on AMD Strix Halo ROCm GPU (`0.939 ms` pure CPU), and **`0.953 ms` stateless** / **`0.826 ms` +d2** on Apple M4 Max Metal GPU.
- **Over 1.28M distinct-key batch verifications/sec**: **`1,285.4k/s`** (`0.78 µs/sig`, **`1,043.6k/s` pure CPU**) on Strix Halo and **`712.9k/s`** (`1.40 µs/sig`) on M4 Max for `SHA2-128s`.
- **Portable zero-`unsafe` fallback (`--no-default-features`)**: auto-vectorizable 8-way Keccak & 16-way/`4×4` SHA-256 on any target (`1.9×–2.0×` faster than `slh-dsa 0.2.0` on `SHAKE-128s/128f` 1T on M4 Max).
- **Formally verified & exhaustively fuzzed**: 32 Lean 4.36 theorems (0 `sorry`), 4,755 CBMC 6.11 checks on production shaders, 152/152 official NIST ACVP vectors (CPU + GPU), OS-CSPRNG fuzzing, and Miri-audited `FastPool`.

---

## Performance Snapshot

Median latency and distinct-key batch verification throughput vs. hardware-accelerated **`slh-dsa 0.2.0`** (`+sha2/asm`). Every mode produces 100% bit-exact deterministic NIST FIPS 205 signatures.

### Apple M4 Max (10 P-cores + 4 E-cores, 32-core Metal GPU)

| Variant | `slh-dsa` 1T | `mach205` CPU 1T | `mach205` CPU MT (stateless) | `mach205` Metal GPU (stateless / +cache) | `mach205` 1T Verify | `mach205` Batch Verify (GPU+CPU) |
|---|---:|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | 70.1 ms | **31.0 ms** (`2.3×`) | **2.93 ms** (`23.9×`) | **0.953 ms** (`73.6×`) / **0.826 ms** (`84.9×`) | **35.0 µs** (`1.9×`) | **712.9k/s** (`5.2×` vs 14T) |
| **`SHA2-128f`** | 3.52 ms | **1.62 ms** (`2.2×`) | **203 µs** (`17.3×`) | **160 µs** (`22.0×`, CPU +d5) | **104.0 µs** (`2.0×`) | **163.6k/s** (`3.6×` vs 14T) |
| **`SHAKE-128s`** | 301.6 ms | **124.4 ms** (`2.4×`) | **12.2 ms** (`24.7×`) | **2.44 ms** (`123.6×`) / **1.798 ms** (`167.7×`) | **129.0 µs** (`2.3×`) | **385.9k/s** (`11.1×` vs 14T) |
| **`SHAKE-128f`** | 14.3 ms | **5.80 ms** (`2.5×`) | **654 µs** (`21.9×`) | **443 µs** (`32.3×`) / **424 µs** (`33.7×`) | **355.0 µs** (`2.4×`) | **111.1k/s** (`9.8×` vs 14T) |

### AMD Strix Halo Zen 5 (16c / 32t AVX-512, 40-CU Radeon 8060S ROCm GPU)

| Variant | `slh-dsa` 1T | `mach205` CPU 1T | `mach205` CPU MT (stateless) | `mach205` ROCm GPU (stateless / +cache) | `mach205` 1T Verify | `mach205` Batch Verify (GPU+CPU) |
|---|---:|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | 111.5 ms | **14.49 ms** (`7.7×`) | **0.939 ms** (`118.7×`) | **0.490 ms** (`227.6×`) / **0.371 ms** (`300.5×`) | **29.0 µs** (`4.5×`) | **1,285.4k/s** (`6.2×` vs 32T) |
| **`SHA2-128f`** | 5.30 ms | **0.818 ms** (`6.5×`) | **71 µs** (`74.6×`) | **66 µs** (`80.3×`, CPU +d5) | **77.0 µs** (`4.7×`) | **369.3k/s** (`5.3×` vs 32T) |
| **`SHAKE-128s`** | 524.4 ms | **46.96 ms** (`11.2×`) | **3.148 ms** (`166.6×`) | **1.537 ms** (`341.2×`) / **1.166 ms** (`449.7×`) | **85.0 µs** (`5.8×`) | **549.6k/s** (`16.0×` vs 32T) |
| **`SHAKE-128f`** | 25.29 ms | **2.31 ms** (`10.9×`) | **179 µs** (`141.3×`) | **180 µs** (`140.5×`) | **211.0 µs** (`6.5×`) | **169.4k/s** (`14.4×` vs 32T) |

Full tables—including `fips205 0.5.0`, `OpenSSL 4.x`, cached hypertree layers, batch signing (`B = 16`), pure-CPU `verify_batch`, and `--no-default-features` portable benchmarks—live in [**BENCHMARKS.md**](https://github.com/BrianBland/mach205/blob/main/BENCHMARKS.md).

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

### Cargo Features

| Feature | Default | Description |
|---|:-:|---|
| `simd` | yes | Hand-tuned `aarch64` (ARMv8 `sha2` / ARMv8.2 `sha3` NEON) and `x86_64` (AVX-512 + SHA-NI, runtime-dispatched) backends. Disable with `--no-default-features` for 100% safe, zero-`unsafe` auto-vectorizable portable backends (`src/{sha2,keccak}/portable.rs`) on any target. |
| `metal-gpu` | no | Apple Silicon Metal GPU signing & distinct-key batch verification (`MetalSlhEngine`, `MetalShakeEngine`, `MetalVerifyEngine`). |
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
├── gpu_metal.rs         # Apple Metal GPU SHA2 hybrid signer
├── gpu_metal_shake.rs   # Apple Metal GPU SHAKE hybrid signer (bit-interleaved 32-bit)
├── gpu_metal_verify.rs  # Apple Metal GPU dense staged batch verifier (SHA2 + SHAKE)
└── gpu_rocm.rs          # Zero-dep AMD ROCm/HIP runtime + GPU sign & batch verify (SHA2 + SHAKE)
```

---

## Formal Verification & Conformance

- **Lean 4 (`proofs/lean4/`)**: **32 kernel-checked theorems**, zero `sorry` (`lake build`).
- **CBMC (`proofs/cbmc/run_cbmc.sh`)**: **4,755 formal assertions & bounds/overflow checks (0 failed)** directly on mechanically projected production `shaders/slh_sha2.metal` (4,145), `shaders/slh_shake.metal` (465), and `shaders/slh_verify.metal` (145).
- **Official NIST ACVP FIPS 205 Corpus**: Offline KATs in `tests/nist_acvp.rs`, plus the complete **152/152 official `usnistgov/ACVP-Server` Category-1 corpus** (`40 keyGen`, `56 sigGen` CPU+GPU, `56 sigVer` incl. **48 official malformed/negative signatures**, 0 FP / 0 FN) via `./scripts/run_nist_acvp_full.sh`.
- **OS-CSPRNG Fuzzing (`tests/fuzz_random.rs`)**: Real `/dev/urandom` fuzzing across random keys, 0–16 KB messages, 0–255 B contexts (+ rejected 256 B), hedged `opt_rand`, GPU chunk boundaries, mixed-tamper batch verification, and structural bit flips against `fips205 0.5.0` and `slh-dsa 0.2.0`.
- **Miri (`cargo +nightly miri test --lib`)**: Zero UB / zero data races on `FastPool`.

---

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
