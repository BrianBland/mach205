# mach205

High-performance, 100% NIST FIPS 205 conforming **SLH-DSA** (`SHA2-128s`, `SHA2-128f`, `SHAKE-128s`, `SHAKE-128f`) signing and verification in Rust.

- **Sub-millisecond `SLH-DSA-SHA2-128s`** on both **Apple M4 Max** (`0.943 ms` med / `0.909 ms` min Metal GPU + 6 P-cores; `1.072 ms` stateless) and **AMD Ryzen AI MAX+ 395 Zen 5** (`0.929 ms` med / `0.869 ms` min pure CPU AVX-512; `1.168 ms` stateless).
- **Sub-100 µs `SLH-DSA-SHA2-128f`** (`85 µs` med on Zen 5 AVX-512; `167 µs` med on M4 Max CPU).
- **`SLH-DSA-SHAKE-128s/128f`** accelerated via 3-way hybrid ARMv8.2 `sha3` NEON + GPR (`13.1 ms` M4 Max CPU), 8-way AVX-512 `vpternlogq` (`3.01 ms` med / `2.87 ms` min Zen 5 CPU — **174× faster than `slh-dsa 0.2.0`**), and Apple Metal GPU Keccak-f[1600].
- **Formally verified**: 25 kernel-checked **Lean 4.36** theorems (zero `sorry`), **4,668 CBMC 6.11** formal checks directly against mechanically projected production Metal shaders (`slh_sha2.metal` & `slh_shake.metal`), official **NIST ACVP FIPS 205** KeyGen/SigGen/Verify KATs, **Miri**-audited lock-free `FastPool`, and bit-exact differential tests against `fips205 0.5.0`, `slh-dsa 0.2.0`, and `OpenSSL 4.x`.
- **Portable**: automatic hardware acceleration on `aarch64` (ARMv8 `sha2`/`sha3`), `x86_64` (runtime-dispatched AVX-512 + SHA-NI), and macOS Metal GPU (`metal-gpu` feature), with a clean portable fallback everywhere else. Zero `rayon` dependency.

## Benchmarks vs. SOTA Rust & C Libraries

All timings are **median** unless noted (lower is better). All signatures are bit-for-bit identical deterministic FIPS 205 signatures verified against `fips205 0.5.0`, `slh-dsa 0.2.0`, and `OpenSSL 4.x`.

### Apple M4 Max (10 P-cores + 4 E-cores, ARMv8 `sha2`/`sha3`, 32-core Metal GPU)

| Implementation | `SHA2-128s` Sign | `SHA2-128s` Verify | `SHA2-128f` Sign | `SHA2-128f` Verify |
|---|---:|---:|---:|---:|
| `fips205 0.5.0` (`+sha2/asm`) | 131.5 ms | 190 µs | 6.60 ms | 570 µs |
| `OpenSSL 4.0.3` (ARMv8 asm) | 79.6 ms | 131 µs | 3.90 ms | 401 µs |
| `slh-dsa 0.2.0` (RustCrypto) | 71.8 ms | 109 µs | 3.52 ms | 331 µs |
| **`mach205` CPU 1T** | **35.2 ms** (`2.0×` vs `slh-dsa`) | **40 µs** (min `38 µs`) | **1.68 ms** (`2.1×`) | **112 µs** (min `104 µs`) |
| **`mach205` CPU 14T AMP (stateless)** | **2.93 ms** (min `2.84 ms`) | — | **204 µs** (10T, min `183 µs`) | — |
| **`mach205` CPU (+cache)** | **2.55 ms** (top 16 KB) | — | **167 µs** (d=5, 1.2 MB) | — |
| **`mach205` Metal GPU + 6T CPU (stateless)** | **1.072 ms** (min `1.026 ms`) | — | — | — |
| **`mach205` Metal GPU + 6T CPU (+cached top)** | **0.943 ms** (min `0.909 ms`) | — | — | — |

| Implementation (SHAKE) | `SHAKE-128s` Sign | `SHAKE-128s` Verify | `SHAKE-128f` Sign | `SHAKE-128f` Verify |
|---|---:|---:|---:|---:|
| `fips205 0.5.0` | 711.7 ms | 696 µs | 34.6 ms | 1,993 µs |
| `OpenSSL 4.1.1` (ARMv8.2 `sha3` asm) | 328.6 ms | 307 µs | 15.9 ms | 933 µs |
| `slh-dsa 0.2.0` | 301.6 ms | ~300 µs | 14.3 ms | ~900 µs |
| **`mach205` CPU 1T (3-way hybrid `sha3`+GPR)** | **133.0 ms** (min `131.4 ms`) | **141 µs** (min `140 µs`) | **6.56 ms** (min `6.25 ms`) | **402 µs** (min `378 µs`) |
| **`mach205` CPU 14T AMP (stateless)** | **15.2 ms** (min `13.1 ms`) | — | **0.99 ms** (10T, min `704 µs`) | — |
| **`mach205` CPU (+cache)** | **14.0 ms** (min `12.0 ms`, top) | — | **762 µs** (min `556 µs`, d=5) | — |

*(Metal GPU `SLH-DSA-SHAKE-128s` engine is included in `gpu_metal_shake` + `shaders/slh_shake.metal`, formally verified by CBMC.)*

### AMD Ryzen AI MAX+ 395 — Strix Halo Zen 5 (16 cores / 32 threads @ 5.19 GHz, AVX-512 + SHA-NI, Pure CPU)

| Implementation | `SHA2-128s` Sign | `SHA2-128s` Verify | `SHA2-128f` Sign | `SHA2-128f` Verify | `SHAKE-128s` Sign | `SHAKE-128s` Verify | `SHAKE-128f` Sign | `SHAKE-128f` Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` | 193.6 ms | — | 9.65 ms | — | 1,037.4 ms | — | 50.54 ms | — |
| `slh-dsa 0.2.0` | 111.5 ms | — | 5.30 ms | — | 524.4 ms | — | 25.29 ms | — |
| **`mach205` CPU 1T (AVX-512 + SHA-NI)** | **22.18 ms** (`5.0×`) | **36 µs** | **1.15 ms** (`4.6×`) | **89 µs** | **65.55 ms** (`8.0×`) | **114 µs** | **3.43 ms** (`7.4×`) | **232 µs** |
| **`mach205` CPU (28T / 16T, stateless)** | **1.168 ms** (`95×`) | — | **106 µs** (`50×`) | — | **3.400 ms** (`154×`) | — | **277 µs** (`91×`) | — |
| **`mach205` CPU (+cached top / d=5)** | **1.026 ms** (min `947 µs`) | — | **85 µs** (d=5, `62×`) | — | **3.009 ms** (min `2.87 ms`) | — | **266 µs** (d=5, `95×`) | — |
| **`mach205` CPU (+cache d=2, 8.4 MB)** | **0.929 ms** (min `869 µs`) | — | — | — | — | — | — | — |

## Quick Start

```rust
use mach205::params::Sha2_128s;
use mach205::pool::FastPool;
use mach205::slh::{CachedHypertree, SlhSigningKey, verify};

let sk = SlhSigningKey::<Sha2_128s>::keygen_parallel([0x11; 16], [0x22; 16], [0x33; 16]);
let pk = sk.pk_bytes();

let pool = FastPool::new(8);
let msg = b"hello post-quantum world";

// Stateless signing (zero precomputed state)
let sig = sk.sign_fast_pool(&pool, b"", msg, None, None);
assert!(verify::<Sha2_128s>(&pk, b"", msg, &sig));

// Optional multi-layer hypertree cache (100% bit-identical deterministic signatures)
let cache = CachedHypertree::build_with_pool(&sk, 1, &pool);
let sig_cached = sk.sign_fast_pool_cached(&pool, b"", msg, None, &cache);
assert_eq!(sig, sig_cached);
```

For `SLH-DSA-SHAKE-128s` / `128f`, use `mach205::slh_shake::{Shake128s, Shake128f, ShakeSigningKey, CachedHypertreeShake, verify_shake}`.

For Apple Silicon Metal GPU signing, enable `features = ["metal-gpu"]` and use `mach205::gpu_metal::MetalSlhEngine` (SHA2) or `mach205::gpu_metal_shake::MetalShakeEngine` (SHAKE).

## Key Engineering Techniques

- **ARMv8 (`aarch64`)**: 60-round `m0`-precomputed 4-way interleaved `vsha256hq_u32` (SHA2), 3-way hybrid `2-way ARMv8.2 sha3 NEON (EOR3/RAX1/XAR/BCAX) + 1-way GPR` (SHAKE), register-resident LPT dynamic lane refill for `verify`, in-flight WOTS+ chain capture (eliminating Phase-3 re-signing), zero-allocation stack-streaming FORS trees, and Dekker-fenced AMP `FastPool` (`QOS_CLASS_USER_INTERACTIVE` P-cores + tail-guarded E-cores).
- **x86_64 (AVX-512 + SHA-NI)**: 16-way vertical AVX-512 SHA-256 (`vpternlogd` Ch/Maj + 1-cycle `vprord` + folded `W[16..31]` + 16-way `T_35`), 8-way zero-spill AVX-512 Keccak-f[1600] (`vpternlogq(0xD2)` 1-cycle Chi across 8×64-bit lanes), and hardware SHA-NI for scalar compressions.
- **Apple Metal GPU**: Single-encoder 3-pass pipeline (`wots_chains_1d_soa` with 3-round layer-uniform midstate & folded `W[16..31]` → `wots_tl_1d_soa` → in-encoder 8 KB threadgroup `xmss_merkle_tg`), synchronized via user-space `MTLSharedEvent` spin-poll while 6 P-cores overlap FORS + WOTS+ chain table precomputation.

## Formal Verification & Conformance

- **Lean 4 (`proofs/lean4/`)**: 25 kernel-checked theorems, zero `sorry` (`lake build`) covering ADRS bit-packing, AGX Ch/Maj/rotr32, `W[16..31]` schedule folding, ARMv8.2 `BCAX`/`RAX1`/`XAR` Keccak identities, 32-byte SHAKE ADRS lanes, midstate caching, 1D SoA bijection, WOTS+ recovery, Merkle soundness, in-flight chain capture, and multi-layer `CachedHypertree` equivalence.
- **CBMC (`proofs/cbmc/run_cbmc.sh`)**: 4,668 formal assertions & bounds/overflow checks (0 failed) directly on mechanically projected production `shaders/slh_sha2.metal` (4,230 checks, including 64-round uninterpreted-oracle wiring isomorphism) and `shaders/slh_shake.metal` (438 checks).
- **NIST ACVP KATs (`tests/nist_acvp.rs`)**: Official `usnistgov/ACVP-Server` FIPS 205 KeyGen, deterministic/hedged SigGen, and Verify test vectors across all four Category-1 parameter sets.
- **Miri (`cargo +nightly miri test --lib`)**: Zero UB / zero data races on `FastPool`.

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
