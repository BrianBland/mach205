# mach205

Zero-dependency (default CPU), 100% NIST FIPS 205 conforming **SLH-DSA** (`SHA2-128s`, `SHA2-128f`, `SHAKE-128s`, `SHAKE-128f`) signing, verification, and high-throughput batch signing & batch verification in Rust.

- **Zero runtime dependencies** for default CPU builds (no `rayon`, no external `sha2` crate; only optional `metal` + `objc` behind `features = ["metal-gpu"]`).
- **Sub-millisecond `SLH-DSA-SHA2-128s` signing**: **`0.953 ms` stateless** / **`0.853 ms` +top** / **`0.826 ms` +d2** on Apple M4 Max (Metal GPU + 10 P-cores, **`74×–85×`** vs 1T `slh-dsa 0.2.0`), and **`0.929 ms` pure CPU** (`1.168 ms` stateless) on AMD Zen 5 Strix Halo (**`95×–120×`** vs 1T `slh-dsa 0.2.0`).
- **Sub-100 µs `SLH-DSA-SHA2-128f` signing**: **`85 µs`** (`d=5`) / **`106 µs`** stateless on Zen 5 AVX-512 (**`50×–62×`** vs `slh-dsa`), **`160 µs`** (`d=5`) / **`203 µs`** stateless on M4 Max CPU (**`17×–22×`** vs `slh-dsa`).
- **`SLH-DSA-SHAKE-128s/128f` on Metal GPU & AVX-512**: **`2.44 ms` stateless / `1.798 ms` (+d2)** `SHAKE-128s` and **`443 µs` stateless (`232 µs/sig` Batch=16)** `SHAKE-128f` on M4 Max Metal GPU (**`124×–168×`** vs 1T `slh-dsa`, **`19.4×`** vs 14-thread `slh-dsa`); **`3.40 ms` stateless / `3.01 ms` cached pure CPU** on Zen 5 AVX-512 (**`154×–174×`** vs `slh-dsa`).
- **Distinct-key batch verification (`verify_batch` / `MetalVerifyEngine`)**: **`712,911 sigs/s` (`1.40 µs/sig`)** `SHA2-128s`, **`163,639 sigs/s`** `SHA2-128f`, **`385,907 sigs/s` (`2.59 µs/sig`)** `SHAKE-128s`, **`111,080 sigs/s` (`9.00 µs/sig`)** `SHAKE-128f` on Apple M4 Max (**`3.6×–11.1×`** vs 14T `slh-dsa 0.2.0`); **`568,832 sigs/s`** `SHA2-128s`, **`207,184 sigs/s`** `SHA2-128f`, **`126,647 sigs/s`** `SHAKE-128s`, **`60,941 sigs/s`** `SHAKE-128f` pure CPU on AMD Zen 5 (**`3.5×–6.3×`** vs 32T `slh-dsa 0.2.0`).
- **Formally verified & exhaustively fuzzed**: **28 Lean 4.36 theorems** (0 `sorry`), **4,755 CBMC 6.11 checks** (0 failed) directly on mechanically projected production Metal shaders, **152/152 official NIST ACVP FIPS 205** vectors verified on both **aarch64 (CPU+GPU)** and **x86_64 Zen 5** (`40 keyGen`, `56 sigGen`, `56 sigVer` incl. 48 official malformed/negative via `./scripts/run_nist_acvp_full.sh`), **OS-CSPRNG randomized fuzzing** (`tests/fuzz_random.rs`), and **Miri**-audited lock-free `FastPool`.

---

## Benchmarks vs. SOTA Rust & C Libraries

All timings are **median** (with **min** in parentheses where notable). Reference libraries are compiled with full hardware crypto acceleration (`sha2/asm`, ARMv8 `sha2`/`sha3`, AVX-512/SHA-NI). Speedup multiples compare directly against **`slh-dsa 0.2.0`** (1T vs 1T for single-signature tables, and **MT vs MT** in the Batch table). All signatures are 100% bit-exact deterministic NIST FIPS 205 signatures.

### 1. Apple M4 Max — Single-Signature Latency (10 P-cores + 4 E-cores, ARMv8 `sha2`/`sha3`, 32-core Metal GPU)

#### `SLH-DSA-SHA2-128s` & `SLH-DSA-SHA2-128f`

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

#### `SLH-DSA-SHAKE-128s` & `SLH-DSA-SHAKE-128f`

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

---

### 2. Apple M4 Max — Batch Signing & Distinct-Key Batch Verification (`mach205` vs. Multi-Threaded `slh-dsa 0.2.0`)

Head-to-head on the **exact same 14-thread AMP `FastPool`** (`examples/bench_batch.rs`): Batch Sign (`B = 16`, stateless) and Distinct-Key Batch Verify (distinct public keys, messages, and signatures across `B = 1,024` for `128f` and `B = 4,096` for `128s`, verifying all verdicts end-to-end).

| Variant | `slh-dsa` 14T BatchSign | `mach205` GPU BatchSign (stateless) | **MT Sign Speedup** | `slh-dsa` 14T BatchVerify | `mach205` 14T CPU `verify_batch` | `mach205` `MetalVerifyEngine` (GPU+CPU) | **MT Verify Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | 8.98 ms/sig (`111`/s) | **0.819 ms/sig** (`1,221`/s; cached **`0.705 ms`**) | **11.0×** (`12.7×`) | 7.36 µs/sig (`135.9k`/s) | 3.67 µs/sig (`272.6k`/s, **2.0×**) | **1.40 µs/sig** (**`712.9k`/s**, min `1.36 µs`) | **5.2×** |
| **`SHA2-128f`** | 426.9 µs/sig (`2,342`/s) | **166.4 µs/sig** (`6,009`/s, min `149 µs`) | **2.6×** | 22.29 µs/sig (`44.9k`/s) | 11.42 µs/sig (`87.6k`/s, **2.0×**) | **6.11 µs/sig** (**`163.6k`/s**, min `5.57 µs`) | **3.6×** |
| **`SHAKE-128s`** | 42.46 ms/sig (`24`/s) | **2.185 ms/sig** (`458`/s, min `2.16 ms`) | **19.4×** | 28.83 µs/sig (`34.7k`/s) | 12.50 µs/sig (`80.0k`/s, **2.3×**) | **2.59 µs/sig** (**`385.9k`/s**, min `2.55 µs`) | **11.1×** |
| **`SHAKE-128f`** | 1.922 ms/sig (`520`/s) | **232 µs/sig** (`4,309`/s) | **8.3×** | 88.56 µs/sig (`11.3k`/s) | 42.13 µs/sig (`23.7k`/s, **2.1×**) | **9.00 µs/sig** (**`111.1k`/s**, min `8.95 µs`) | **9.8×** |

---

### 3. AMD Ryzen AI MAX+ 395 — Strix Halo Zen 5 (16c / 32t @ 5.19 GHz, AVX-512 + SHA-NI, Pure CPU)

#### Single-Signature Signing (`mach205` vs. SOTA)

| Configuration | `SHA2-128s` Sign | vs `slh-dsa` | `SHA2-128f` Sign | vs `slh-dsa` | `SHAKE-128s` Sign | vs `slh-dsa` | `SHAKE-128f` Sign | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` | 193.6 ms | 0.58× | 9.65 ms | 0.55× | 1,037.4 ms | 0.51× | 50.54 ms | 0.50× |
| **`slh-dsa 0.2.0` (ref)** | **111.5 ms** | **1.0×** | **5.30 ms** | **1.0×** | **524.4 ms** | **1.0×** | **25.29 ms** | **1.0×** |
| **`mach205` CPU 1T (AVX-512)** | **21.23 ms** | **5.3×** | **1.13 ms** | **4.7×** | **65.55 ms** | **8.0×** | **3.43 ms** | **7.4×** |
| **`mach205` CPU MT (stateless)** | **1.168 ms** (28T) | **95.5×** | **104 µs** (16T) | **51.0×** | **3.400 ms** (28T) | **154.2×** | **277 µs** (16T) | **91.3×** |
| **`mach205` CPU MT (+cache)** | **1.026 ms** (`top`) / **0.929 ms** (`d=2`) | **108.7× / 120.0×** | **85 µs** (d=5) | **62.4×** | **3.009 ms** (`top`) | **174.3×** | **266 µs** (d=5) | **95.1×** |

Single-thread `mach205` verify on Zen 5: **`31 µs`** (`SHA2-128s`), **`81 µs`** (`SHA2-128f`), **`114 µs`** (`SHAKE-128s`), **`232 µs`** (`SHAKE-128f`).

#### Distinct-Key Batch Verification (Pure CPU MT vs. Multi-Threaded `slh-dsa 0.2.0`)

Head-to-head on distinct public keys, messages, and signatures (`examples/bench_batch.rs`, `B = 1,024` / `4,096` for `128s`, `B = 256` / `1,024` for `128f`):

| Variant | `slh-dsa 0.2.0` MT Verify | `mach205` CPU MT `verify_batch` | **MT Verify Speedup** |
|---|---:|---:|---:|
| **`SHA2-128s`** (`B = 4,096` vs `1,024`) | 6.65 µs/sig (`150.4k`/s) | **1.76 µs/sig** (**`568.8k`/s**, min `1.72 µs`) | **3.8×** |
| **`SHA2-128f`** (`B = 1,024`) | 16.79 µs/sig (`59.6k`/s) | **4.83 µs/sig** (**`207.2k`/s**, min `4.61 µs`) | **3.5×** |
| **`SHAKE-128s`** (`B = 1,024`) | 35.57 µs/sig (`28.1k`/s) | **7.90 µs/sig** (**`126.6k`/s**, min `7.79 µs`) | **4.5×** |
| **`SHAKE-128f`** (`B = 256` / `1,024`) | 103.66 / 113.92 µs/sig (`9.6k` / `8.8k`/s) | **16.41 / 19.04 µs/sig** (**`60.9k` / `52.5k`/s**) | **6.3× / 6.0×** |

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

For Apple Silicon Metal GPU signing and batch verification, enable `features = ["metal-gpu"]` and use `mach205::gpu_metal::MetalSlhEngine`, `mach205::gpu_metal_shake::MetalShakeEngine`, or `mach205::gpu_metal_verify::MetalVerifyEngine`.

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
│   └── portable.rs      # Zero-dependency pure-Rust fallback (always compiled & cross-tested)
├── keccak/
│   ├── mod.rs           # Shared ShakeContext, KECCAK_RC const fn, SHAKE256 XOF
│   ├── aarch64.rs       # ARMv8.2 sha3 3-way hybrid (2 NEON + 1 GPR) backend
│   ├── x86_64.rs        # x86_64 8-way AVX-512 backend
│   └── portable.rs      # Portable 31-reg scalar fallback
├── slh.rs               # Shared FIPS 205 SLH-DSA-SHA2-128{s,f} + verify_batch
├── slh_shake.rs         # Shared FIPS 205 SLH-DSA-SHAKE-128{s,f} + verify_batch_shake
├── gpu_metal.rs         # Apple Metal GPU SHA2 hybrid signer
├── gpu_metal_shake.rs   # Apple Metal GPU SHAKE hybrid signer (bit-interleaved 32-bit)
└── gpu_metal_verify.rs  # Apple Metal GPU dense staged batch verifier (SHA2 + SHAKE)
```

## Formal Verification & Conformance

- **Lean 4 (`proofs/lean4/`)**: **28 kernel-checked theorems**, zero `sorry` (`lake build`).
- **CBMC (`proofs/cbmc/run_cbmc.sh`)**: **4,755 formal assertions & bounds/overflow checks (0 failed)** directly on mechanically projected production `shaders/slh_sha2.metal` (4,145 checks), `shaders/slh_shake.metal` (465 checks), and `shaders/slh_verify.metal` (145 checks).
- **Official NIST ACVP FIPS 205 Corpus**:
  - Embedded offline KATs in `tests/nist_acvp.rs`.
  - Complete **152/152 official `usnistgov/ACVP-Server` Category-1 corpus** (`40 keyGen`, `56 sigGen` CPU+Metal GPU, `56 sigVer` CPU+Metal GPU incl. **48 official malformed/negative signatures**, 0 FP / 0 FN) fetched and verified on demand via `./scripts/run_nist_acvp_full.sh`.
- **OS-CSPRNG Randomized Fuzzing (`tests/fuzz_random.rs`)**: Real OS entropy (`/dev/urandom`) across random keys, 0–16 KB messages, 0–255 B contexts (+ rejected 256 B), hedged `opt_rand`, GPU chunk boundaries (`Batch=1, 16, 17`), mixed-tamper `MetalVerifyEngine` batches, and structural bit flips against `fips205 0.5.0` and `slh-dsa 0.2.0`.
- **Miri (`cargo +nightly miri test --lib`)**: Zero UB / zero data races on `FastPool`.

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
