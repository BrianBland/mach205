# mach205

Zero-dependency (default CPU), 100% NIST FIPS 205 conforming **SLH-DSA** (`SHA2-128s`, `SHA2-128f`, `SHAKE-128s`, `SHAKE-128f`) signing, verification, and high-throughput batch signing & batch verification in Rust.

- **Zero runtime dependencies** for default CPU builds and Linux `rocm-gpu` builds (no `rayon`, no external `sha2` crate; `rocm-gpu` loads `libamdhip64.so`/`libhiprtc.so` via `dlopen`; only optional `metal` + `objc` behind `features = ["metal-gpu"]`).
- **Sub-millisecond `SLH-DSA-SHA2-128s` signing**: **`0.562 ms` stateless** / **`0.517 ms` +top** / **`0.442 ms` +d2** (`0.480 ms/sig` stateless Batch=16 = `2,085`/s) on AMD Strix Halo (40-CU Radeon 8060S ROCm GPU + Zen 5 CPU, **`198×–252×`** vs 1T `slh-dsa 0.2.0`; **`0.980 ms`** pure-CPU stateless), and **`0.953 ms` stateless** / **`0.826 ms` +d2** on Apple M4 Max (Metal GPU + 10 P-cores, **`74×–85×`** vs 1T `slh-dsa 0.2.0`).
- **Sub-80 µs `SLH-DSA-SHA2-128f` signing**: **`77 µs` stateless** / **`67 µs`** (`d=5`) pure CPU (`40 µs/sig` ROCm Batch=16 = `25,000`/s) on Strix Halo (**`69×–79×`** vs 1T `slh-dsa`), **`160 µs`** (`d=5`) / **`203 µs`** stateless on M4 Max CPU (**`17×–22×`** vs `slh-dsa`).
- **`SLH-DSA-SHAKE-128s/128f` on ROCm GPU, Metal GPU & AVX-512**: **`2.125 ms` stateless / `1.539 ms` (+d2)** (`1.701 ms/sig` stateless Batch=16) `SHAKE-128s` and **`179 µs` stateless (`120 µs/sig` Batch=16)** `SHAKE-128f` on AMD Strix Halo (**`247×–341×`** vs 1T `slh-dsa`); **`2.44 ms` stateless / `1.798 ms` (+d2)** `SHAKE-128s` and **`443 µs` stateless (`232 µs/sig` Batch=16)** `SHAKE-128f` on Apple M4 Max Metal GPU (**`124×–168×`** vs 1T `slh-dsa`).
- **Over 1.28M distinct-key batch verifications/sec (`verify_batch` / `RocmVerifyEngine` / `MetalVerifyEngine`)**: **`1,285,376 sigs/s` (`0.78 µs/sig`, min `0.66 µs`)** `SHA2-128s` (**`912k`/s pure CPU!**), **`369,286 sigs/s`** `SHA2-128f`, **`457,670 sigs/s`** `SHAKE-128s`, **`146,141 sigs/s`** `SHAKE-128f` on AMD Strix Halo ROCm GPU + Zen 5 CPU (**`5.6×–20.7×`** vs 32T `slh-dsa 0.2.0`); **`712,911 sigs/s`** `SHA2-128s`, **`385,907 sigs/s`** `SHAKE-128s` on Apple M4 Max Metal GPU+CPU (**`3.6×–11.1×`** vs 14T `slh-dsa 0.2.0`).
- **Formally verified & exhaustively fuzzed**: **32 Lean 4.36 theorems** (0 `sorry`), **4,755 CBMC 6.11 checks** (0 failed) directly on mechanically projected production Metal shaders, **152/152 official NIST ACVP FIPS 205** vectors verified on both **aarch64 (CPU+GPU)** and **x86_64 Zen 5** (`40 keyGen`, `56 sigGen`, `56 sigVer` incl. 48 official malformed/negative via `./scripts/run_nist_acvp_full.sh`), **OS-CSPRNG randomized fuzzing** (`tests/fuzz_random.rs`), and **Miri**-audited lock-free `FastPool`.

---

## Benchmarks vs. SOTA Rust & C Libraries

All timings are **median** (with **min** in parentheses where notable). Reference libraries are compiled with full hardware crypto acceleration (`sha2/asm`, ARMv8 `sha2`/`sha3`, AVX-512/SHA-NI). Speedup multiples compare directly against **`slh-dsa 0.2.0`** (1T vs 1T for single-signature tables, and **MT vs MT** in the Batch table). All signatures are 100% bit-exact deterministic NIST FIPS 205 signatures.

### 1. Apple M4 Max (10 P-cores + 4 E-cores, ARMv8 `sha2`/`sha3`, 32-core Metal GPU)

#### 1a. Single-Signature Latency — `SLH-DSA-SHA2-128s` & `SLH-DSA-SHA2-128f`

| Configuration | `SHA2-128s` Sign | vs `slh-dsa` | `SHA2-128s` Verify | vs `slh-dsa` | `SHA2-128f` Sign | vs `slh-dsa` | `SHA2-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` (`+sha2/asm`) | 131.5 ms | 0.53× | 190 µs | 0.34× | 6.60 ms | 0.53× | 570 µs | 0.36× |
| `OpenSSL 4.0.3` (ARMv8 asm) | 79.6 ms | 0.88× | 131 µs | 0.50× | 3.90 ms | 0.90× | 401 µs | 0.51× |
| **`slh-dsa 0.2.0` (`+sha2/asm`, ref)** | **70.1 ms** | **1.0×** | **65.2 µs** | **1.0×** | **3.52 ms** | **1.0×** | **202.8 µs** | **1.0×** |
| **`mach205` CPU 1T** | **31.0 ms** (`30.5` min) | **2.3×** | **35.0 µs** (`33` min) | **1.9×** | **1.62 ms** (`1.45` min) | **2.2×** | **104.0 µs** (`92` min) | **2.0×** |
| **`mach205` CPU multi-core (stateless)** | **2.93 ms** (`2.84` min, 14T) | **23.9×** | *(see Batch table)* | — | **203 µs** (`181` min, 10T) | **17.3×** | *(see Batch table)* | — |
| **`mach205` CPU multi-core (+cache)** | **2.55 ms** (`2.46` min, top) | **27.5×** | *(see Batch table)* | — | **160 µs** (`146` min, d=5) | **22.0×** | *(see Batch table)* | — |
| **`mach205` Metal GPU + 10T (stateless)** | **0.953 ms** (`0.909` min) | **73.6×** | *(CPU faster for 1x)* | — | *(CPU faster for 1x)* | — | *(CPU faster for 1x)* | — |
| **`mach205` Metal GPU + 10T (+cached top)** | **0.853 ms** (`0.797` min) | **82.2×** | — | — | — | — | — | — |
| **`mach205` Metal GPU + 10T (+cache d=2)** | **0.826 ms** (`0.792` min) | **84.9×** | — | — | — | — | — | — |

#### 1b. Single-Signature Latency — `SLH-DSA-SHAKE-128s` & `SLH-DSA-SHAKE-128f`

| Configuration | `SHAKE-128s` Sign | vs `slh-dsa` | `SHAKE-128s` Verify | vs `slh-dsa` | `SHAKE-128f` Sign | vs `slh-dsa` | `SHAKE-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` | 711.7 ms | 0.42× | 696 µs | 0.43× | 34.6 ms | 0.41× | 1,993 µs | 0.43× |
| `OpenSSL 4.1.1` (ARMv8.2 `sha3` asm) | 328.6 ms | 0.92× | 307 µs | 0.97× | 15.9 ms | 0.90× | 933 µs | 0.93× |
| **`slh-dsa 0.2.0` (ref)** | **301.6 ms** | **1.0×** | **297.4 µs** | **1.0×** | **14.3 ms** | **1.0×** | **864.5 µs** | **1.0×** |
| **`mach205` CPU 1T (3-way `sha3`+GPR)** | **124.4 ms** (`121.1` min) | **2.4×** | **129.0 µs** (`128` min) | **2.3×** | **5.80 ms** (`5.58` min) | **2.5×** | **355.0 µs** (`350` min) | **2.4×** |
| **`mach205` CPU multi-core (stateless)** | **12.2 ms** (`11.6` min, 14T) | **24.7×** | *(see Batch table)* | — | **654 µs** (`639` min, 10T) | **21.9×** | *(see Batch table)* | — |
| **`mach205` CPU multi-core (+cache)** | **10.4 ms** (`10.1` min, top) | **29.0×** | *(see Batch table)* | — | **571 µs** (`514` min, d=5) | **25.0×** | *(see Batch table)* | — |
| **`mach205` Metal GPU (stateless)** | **2.44 ms** (`2.37` min, 14T) | **123.6×** | *(CPU faster for 1x)* | — | **443 µs** (`396` min, 10T) | **32.3×** | *(CPU faster for 1x)* | — |
| **`mach205` Metal GPU (+cached)** | **2.10 ms** (`top`) / **1.798 ms** (`d=2`) | **143.6× / 167.7×** | — | — | **424 µs** (`370` min, d=5) | **33.7×** | — | — |

#### 1c. Batch Signing & Distinct-Key Batch Verification (`mach205` vs. Multi-Threaded `slh-dsa 0.2.0`)

Head-to-head on the **exact same 14-thread AMP `FastPool`** (`examples/bench_batch.rs`): Batch Sign (`B = 16`, stateless) and Distinct-Key Batch Verify (distinct public keys, messages, and signatures across `B = 1,024` for `128f` and `B = 4,096` for `128s`, verifying all verdicts end-to-end).

| Variant | `slh-dsa` 14T BatchSign | `mach205` GPU BatchSign (stateless) | **MT Sign Speedup** | `slh-dsa` 14T BatchVerify | `mach205` 14T CPU `verify_batch` | `mach205` `MetalVerifyEngine` (GPU+CPU) | **MT Verify Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | 8.98 ms/sig (`111`/s) | **0.819 ms/sig** (`1,221`/s; cached **`0.705 ms`**) | **11.0×** (`12.7×`) | 7.36 µs/sig (`135.9k`/s) | 3.67 µs/sig (`272.6k`/s, **2.0×**) | **1.40 µs/sig** (**`712.9k`/s**, min `1.36 µs`) | **5.2×** |
| **`SHA2-128f`** | 426.9 µs/sig (`2,342`/s) | **166.4 µs/sig** (`6,009`/s, min `149 µs`) | **2.6×** | 22.29 µs/sig (`44.9k`/s) | 11.42 µs/sig (`87.6k`/s, **2.0×**) | **6.11 µs/sig** (**`163.6k`/s**, min `5.57 µs`) | **3.6×** |
| **`SHAKE-128s`** | 42.46 ms/sig (`24`/s) | **2.185 ms/sig** (`458`/s, min `2.16 ms`) | **19.4×** | 28.83 µs/sig (`34.7k`/s) | 12.50 µs/sig (`80.0k`/s, **2.3×**) | **2.59 µs/sig** (**`385.9k`/s**, min `2.55 µs`) | **11.1×** |
| **`SHAKE-128f`** | 1.922 ms/sig (`520`/s) | **232 µs/sig** (`4,309`/s) | **8.3×** | 88.56 µs/sig (`11.3k`/s) | 42.13 µs/sig (`23.7k`/s, **2.1×**) | **9.00 µs/sig** (**`111.1k`/s**, min `8.95 µs`) | **9.8×** |

---

### 2. AMD Ryzen AI MAX+ 395 — Strix Halo Zen 5 (16c / 32t @ 5.19 GHz, AVX-512 + SHA-NI, 40-CU Radeon 8060S ROCm GPU, `performance` profile)

#### 2a. Single-Signature Latency — `SLH-DSA-SHA2-128s` & `SLH-DSA-SHA2-128f`

| Configuration | `SHA2-128s` Sign | vs `slh-dsa` | `SHA2-128s` Verify | vs `slh-dsa` | `SHA2-128f` Sign | vs `slh-dsa` | `SHA2-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` (`+sha2/asm`) | 193.6 ms | 0.58× | 199.4 µs | 0.65× | 9.65 ms | 0.55× | 556.3 µs | 0.65× |
| **`slh-dsa 0.2.0` (`+sha2/asm`, ref)** | **111.5 ms** | **1.0×** | **130.6 µs** | **1.0×** | **5.30 ms** | **1.0×** | **361.3 µs** | **1.0×** |
| **`mach205` CPU 1T (AVX-512)** | **14.49 ms** (`14.40` min) | **7.7×** | **29.0 µs** (`28` min) | **4.5×** | **0.818 ms** (`0.809` min) | **6.5×** | **77.0 µs** (`77` min) | **4.7×** |
| **`mach205` CPU multi-core (stateless)** | **0.939 ms** (`0.880` min, 28T pinned) | **118.7×** | *(see 2c Batch table)* | — | **71 µs** (`69` min, 16T) | **74.6×** | *(see 2c Batch table)* | — |
| **`mach205` CPU multi-core (+cache)** | **0.842 ms** (`top`, 28T) | **132.4×** | *(see 2c Batch table)* | — | **66 µs** (`64` min, d=5, 16T) | **80.3×** | *(see 2c Batch table)* | — |
| **`mach205` ROCm GPU + CPU (stateless)** | **0.490 ms** (`0.435` min, 24T) | **227.6×** | *(CPU faster for 1x)* | — | *(CPU faster for 1x)* | — | *(CPU faster for 1x)* | — |
| **`mach205` ROCm GPU + CPU (+cached top)** | **0.440 ms** (`0.413` min, 24T) | **253.4×** | — | — | — | — | — | — |
| **`mach205` ROCm GPU + CPU (+cache d=2)** | **0.371 ms** (`0.324` min, 24T) | **300.5×** | — | — | — | — | — | — |

#### 2b. Single-Signature Latency — `SLH-DSA-SHAKE-128s` & `SLH-DSA-SHAKE-128f`

| Configuration | `SHAKE-128s` Sign | vs `slh-dsa` | `SHAKE-128s` Verify | vs `slh-dsa` | `SHAKE-128f` Sign | vs `slh-dsa` | `SHAKE-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` | 1,037.4 ms | 0.51× | 1,389.8 µs | 0.35× | 50.54 ms | 0.50× | 3,888.4 µs | 0.35× |
| **`slh-dsa 0.2.0` (ref)** | **524.4 ms** | **1.0×** | **488.8 µs** | **1.0×** | **25.29 ms** | **1.0×** | **1,362.7 µs** | **1.0×** |
| **`mach205` CPU 1T (AVX-512)** | **46.96 ms** (`46.82` min) | **11.2×** | **85.0 µs** (`84` min) | **5.8×** | **2.31 ms** (`2.30` min) | **10.9×** | **211.0 µs** (`210` min) | **6.5×** |
| **`mach205` CPU multi-core (stateless)** | **3.148 ms** (`3.054` min, 28T) | **166.6×** | *(see 2c Batch table)* | — | **179 µs** (`171` min, 24T pinned) | **141.3×** | *(see 2c Batch table)* | — |
| **`mach205` CPU multi-core (+cache)** | **2.734 ms** (`2.702` min, top, 28T) | **191.8×** | *(see 2c Batch table)* | — | **211 µs** (`207` min, d=5, 16T) | **119.9×** | *(see 2c Batch table)* | — |
| **`mach205` ROCm GPU + CPU (stateless)** | **1.537 ms** (`1.356` min, 24T) | **341.2×** | *(CPU faster for 1x)* | — | **180 µs** (`164` min, 16T) | **140.5×** | *(CPU faster for 1x)* | — |
| **`mach205` ROCm GPU + CPU (+cached)** | **1.344 ms** (`top`) / **1.166 ms** (`d=2`, `0.905` min) | **390.2× / 449.7×** | — | — | — | — | — | — |

#### 2c. Batch Signing & Distinct-Key Batch Verification (`mach205` vs. Multi-Threaded `slh-dsa 0.2.0`)

Head-to-head on the **exact same pinned `FastPool`** (`examples/bench_batch.rs`): Batch Sign (`B = 16` GPU / `B = 32` CPU, stateless) and Distinct-Key Batch Verify (`B = 1,024` for `128f`, `B = 4,096` for `128s`, verifying all verdicts end-to-end).

| Variant | `slh-dsa` 32T BatchSign | `mach205` GPU BatchSign (stateless) | **MT Sign Speedup** | `slh-dsa` 32T BatchVerify | `mach205` 32T CPU `verify_batch` | `mach205` `RocmVerifyEngine` (GPU+CPU) | **MT Verify Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | 8.68 ms/sig (`115`/s) | **0.408 ms/sig** (`2,450`/s, min `0.402 ms`) | **21.3×** | 4.87 µs/sig (`205.4k`/s) | 0.96 µs/sig (**`1,043.6k`/s**, **5.1×**) | **0.78 µs/sig** (**`1,285.4k`/s**, min `0.59 µs`) | **6.2×** |
| **`SHA2-128f`** | 251.5 µs/sig (`3,976`/s) | **40.0 µs/sig** (`25,000`/s, min `37 µs`) | **6.3×** | 14.34 µs/sig (`69.7k`/s) | 2.83 µs/sig (**`353.1k`/s**, **5.1×**) | **2.71 µs/sig** (**`369.3k`/s**, min `2.58 µs`) | **5.3×** |
| **`SHAKE-128s`** | 36.96 ms/sig (`27`/s) | **1.321 ms/sig** (`757`/s, min `1.300 ms`) | **28.0×** | 29.15 µs/sig (`34.3k`/s) | 2.78 µs/sig (`359.7k`/s, **10.5×**) | **1.82 µs/sig** (**`549.6k`/s**, min `1.77 µs`) | **16.0×** |
| **`SHAKE-128f`** | 1.637 ms/sig (`611`/s) | **120.0 µs/sig** (`8,333`/s, min `102 µs`) | **13.6×** | 84.93 µs/sig (`11.8k`/s) | 8.05 µs/sig (`124.3k`/s, **10.5×**) | **5.90 µs/sig** (**`169.4k`/s**, min `5.40 µs`) | **14.4×** |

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

- **`simd` (enabled by default)**: Enables hand-tuned `aarch64` (ARMv8 `sha2`/ARMv8.2 `sha3` NEON) and `x86_64` (AVX-512 + SHA-NI, runtime-dispatched) backends. Disable with `--no-default-features` to compile the **100% safe, zero-`unsafe` auto-vectorizable portable backends** (`8-way [u64; 8]` Keccak, `16-way [u32; 16]` + `4×4` SHA-256, longest-first dynamic-refill WOTS verify) on any target (RISC-V, WASM, PowerPC, s390x, or audit-strict builds). On Apple M4 Max (`--no-default-features`, zero `unsafe` in crypto):
  - **`SHA2-128s`**: `103.9 ms` 1T (`6.7×` vs pure-Rust `fips205`), **`10.7 ms`** 14T stateless / **`9.0 ms`** +top (`7.8×` vs 1T hw-SHA2 `slh-dsa`), Verify `133 µs` (`81.0k`/s 14T batch).
  - **`SHA2-128f`**: `5.08 ms` 1T (`6.8×` vs pure-Rust `fips205`), **`0.588 ms`** 10T stateless / **`0.482 ms`** +d5 (`7.3×` vs 1T hw-SHA2 `slh-dsa`), Verify `364 µs` (`28.6k`/s 14T batch).
  - **`SHAKE-128s`**: `151.7–161.7 ms` 1T (`1.9×–2.0×` vs `slh-dsa`, `2.0×–2.2×` vs OpenSSL ARMv8.2 `sha3` asm), **`15.4–16.0 ms`** 14T stateless / **`13.9–14.9 ms`** +top (`19×–22×` vs `slh-dsa`), Verify `169–175 µs` (`56.7k`/s 14T batch — **`1.65×`** vs 14T `slh-dsa`).
  - **`SHAKE-128f`**: `7.33–7.44 ms` 1T (`1.9×–2.0×` vs `slh-dsa`, `2.1×–2.2×` vs OpenSSL asm), **`0.996–1.05 ms`** 10T stateless / **`0.722–0.946 ms`** +d5, Verify `459–476 µs` (`19.8k`/s 14T batch — **`1.61×`** vs 14T `slh-dsa`).
- **`metal-gpu`**: Apple Silicon Metal GPU signing & distinct-key batch verification (`MetalSlhEngine`, `MetalShakeEngine`, `MetalVerifyEngine`).
- **`rocm-gpu`**: Zero-dependency Linux AMD ROCm/HIP GPU signing & batch verification (`RocmSlhEngine`, `RocmShakeEngine`, `RocmVerifyEngine`).

## Architecture Layout

```text
src/
├── lib.rs               # Public API & re-exports
├── params.rs            # FIPS 205 Category-1 parameters & ADRS layout
├── pool.rs              # Lock-free AMP-aware FastPool
├── sha2/
│   ├── mod.rs           # Shared Sha256Midstate, SHA256_K const fn, PRF_msg / H_msg
│   ├── aarch64.rs       # ARMv8 sha2 60-round 4-way NEON backend
│   ├── x86_64.rs        # x86_64 16-way AVX-512 + SHA-NI backend
│   └── portable.rs      # 100% safe auto-vectorizable 16-way / 4x4 SoA SHA-256 fallback (0 unsafe)
├── keccak/
│   ├── mod.rs           # Shared ShakeContext, KECCAK_RC const fn, SHAKE256 XOF
│   ├── aarch64.rs       # ARMv8.2 sha3 3-way hybrid (2 NEON + 1 GPR) backend
│   ├── x86_64.rs        # x86_64 8-way AVX-512 backend
│   └── portable.rs      # 100% safe auto-vectorizable 8-way SoA Keccak-f[1600] fallback (0 unsafe)
├── slh.rs               # Shared FIPS 205 SLH-DSA-SHA2-128{s,f} + verify_batch
├── slh_shake.rs         # Shared FIPS 205 SLH-DSA-SHAKE-128{s,f} + verify_batch_shake
├── gpu_metal.rs         # Apple Metal GPU SHA2 hybrid signer
├── gpu_metal_shake.rs   # Apple Metal GPU SHAKE hybrid signer (bit-interleaved 32-bit)
└── gpu_metal_verify.rs  # Apple Metal GPU dense staged batch verifier (SHA2 + SHAKE)
└── gpu_rocm.rs          # Zero-dep AMD ROCm/HIP runtime + GPU sign & batch verify (SHA2 + SHAKE)
```

## Formal Verification & Conformance

- **Lean 4 (`proofs/lean4/`)**: **32 kernel-checked theorems**, zero `sorry` (`lake build`).
- **CBMC (`proofs/cbmc/run_cbmc.sh`)**: **4,755 formal assertions & bounds/overflow checks (0 failed)** directly on mechanically projected production `shaders/slh_sha2.metal` (4,145 checks), `shaders/slh_shake.metal` (465 checks), and `shaders/slh_verify.metal` (145 checks).
- **Official NIST ACVP FIPS 205 Corpus**:
  - Embedded offline KATs in `tests/nist_acvp.rs`.
  - Complete **152/152 official `usnistgov/ACVP-Server` Category-1 corpus** (`40 keyGen`, `56 sigGen` CPU+Metal GPU, `56 sigVer` CPU+Metal GPU incl. **48 official malformed/negative signatures**, 0 FP / 0 FN) fetched and verified on demand via `./scripts/run_nist_acvp_full.sh`.
- **OS-CSPRNG Randomized Fuzzing (`tests/fuzz_random.rs`)**: Real OS entropy (`/dev/urandom`) across random keys, 0–16 KB messages, 0–255 B contexts (+ rejected 256 B), hedged `opt_rand`, GPU chunk boundaries (`Batch=1, 16, 17`), mixed-tamper `MetalVerifyEngine` batches, and structural bit flips against `fips205 0.5.0` and `slh-dsa 0.2.0`.
- **Miri (`cargo +nightly miri test --lib`)**: Zero UB / zero data races on `FastPool`.

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
