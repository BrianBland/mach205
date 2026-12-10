# mach205

High-performance, **100% NIST FIPS 205 conforming** `SLH-DSA-SHA2-128s` and `SLH-DSA-SHA2-128f` signing and verification in Rust, with 4-way ARMv8 SHA-256 hardware SIMD, a low-latency work-stealing CPU pool, and optional Apple Metal GPU acceleration.

> **Status & Security Warning**: `mach205` is an experimental performance engineering library. All outputs are bit-exact with NIST FIPS 205 (cross-verified against `fips205 0.5.0`, `slh-dsa 0.2.0`, and `OpenSSL 4.0.3`), but it has **not** undergone a security audit or constant-time side-channel hardening. Do not use it for production key custody yet.

## Benchmarks (Apple M4 Max)

Measured on Apple M4 Max (10 P-cores + 4 E-cores, 32-core Metal GPU, `rustc 1.96`, `RUSTFLAGS="-C target-cpu=native"`), compared against state-of-the-art Rust and C FIPS 205 implementations on the same machine:

### `SLH-DSA-SHA2-128s` (7,856 B signature)

| Implementation | Sign (median) | Sign (min) | Verify (1T) | Speedup vs `slh-dsa 0.2.0` |
|---|---:|---:|---:|---:|
| `fips205 0.5.0` (`sha2/asm`, 1T) | 131.53 ms | — | 129 µs | 0.55× |
| `OpenSSL 4.0.3` (C + ARM64 asm, 1T) | 79.58 ms | — | 79 µs | 0.90× |
| `slh-dsa 0.2.0` (RustCrypto, 1T) | 71.83 ms | — | 71 µs | 1.0× |
| **`mach205` CPU 1T (4-leaf NEON)** | **36.39 ms** | **35.56 ms** | **50 µs** | **2.0×** |
| **`mach205` CPU 12T (stateless)** | **3.55 ms** | **3.03 ms** | **50 µs** | **20.2×** |
| **`mach205` CPU 12T (+16 KB top-tree cache)** | **2.94 ms** | **2.66 ms** | **50 µs** | **24.4×** |
| **`mach205` Metal GPU + 6T CPU (stateless)** | **1.48 ms** | **1.15 ms** | **50 µs** | **48.5×** *(62.4× min)* |
| **`mach205` Metal GPU + 6T CPU (+16 KB cache)** | **1.26 ms** | **1.07 ms** | **50 µs** | **57.0×** *(67.1× min)* |
| **`mach205` Metal GPU Batch=16 (stateless / cached)** | **1.22 / 1.10 ms/sig** | **1.17 / 1.07 ms/sig** | — | **821 / 910 sigs/sec** |

### `SLH-DSA-SHA2-128f` (17,088 B signature)

| Implementation | Sign (median) | Sign (min) | Verify (1T) | Speedup vs `slh-dsa 0.2.0` |
|---|---:|---:|---:|---:|
| `fips205 0.5.0` (`sha2/asm`, 1T) | 6.61 ms | — | 364 µs | 0.53× |
| `OpenSSL 4.0.3` (C + ARM64 asm, 1T) | 3.90 ms | — | 235 µs | 0.90× |
| `slh-dsa 0.2.0` (RustCrypto, 1T) | 3.52 ms | — | 220 µs | 1.0× |
| **`mach205` CPU 1T (4-leaf NEON)** | **1.92 ms** | **1.84 ms** | **151 µs** | **1.8×** |
| **`mach205` CPU 10T (stateless)** | **218 µs** | **183 µs** | **151 µs** | **16.1×** *(19.2× min)* |

For context on the same Apple M4 Max (`secp256k1` 1T): Bitcoin Core `libsecp256k1` signs ECDSA in **13.2 µs** and verifies `ecrecover` in **16.4 µs** (`k256` pure Rust: **28.5 µs** sign / **41.5 µs** verify). `mach205` `SLH-DSA-SHA2-128s` single-core verification (**48–50 µs**) is ~3× `libsecp256k1` `ecrecover` and ~1.2× `k256`.

## How It Works

1. **`PK.seed` midstate caching**: Precomputes the SHA-256 compression state of `PK.seed || 0^48`, halving the compression count across all `F`, `PRF`, `H`, and `T_l` calls.
2. **Register-resident `[u32; 4]` nodes**: Keeps all 16-byte FIPS 205 nodes as big-endian `u32` words directly in SIMD registers, eliminating byte-swapping and stack serialization between hash steps.
3. **4-leaf batched WOTS+ (`wots_pkgen_4leaves`)**: Interleaves 4 independent SHA-256 blocks through ARMv8 `vsha256hq_u32` / `vsha256h2q_u32` (reaching 65.2 Mhash/s on a single Apple M4 P-core — 95% of the hardware crypto-pipe ceiling) with zero wasted lanes across all 35 chains and 4-way 10-block `T_35` compression.
4. **Zero-barrier cross-layer LPT scheduling (`FastPool`)**: Because all `(idx_tree, idx_leaf)` coordinates are known immediately after `H_msg`, all FORS trees and hypertree XMSS layers run in one flat parallel pass on P-core–pinned threads (`QOS_CLASS_USER_INTERACTIVE` on macOS).
5. **1D SoA Metal GPU + concurrent CPU hybrid (`metal-gpu` feature)**: Launches 125,440 explicit-register scalar threads (`2.22 Ghash/s` on M4 Max) in one Metal command buffer for WOTS+ chains and `T_35` leaves while 6 P-cores compute all 14 FORS trees concurrently — hiding FORS completely off the critical path.
6. **Optional `CachedTopTree` (16 KB)**: Precomputes the fixed top XMSS layer (`d - 1`). Produces 100% bit-identical FIPS 205 signatures with zero protocol or verifier changes.

## Quick Start

```rust
use mach205::params::Sha2_128s;
use mach205::pool::FastPool;
use mach205::slh::{CachedTopTree, SlhSigningKey, verify};

let sk = SlhSigningKey::<Sha2_128s>::keygen_parallel(
    [0x11; 16], // SK.seed
    [0x22; 16], // SK.prf
    [0x33; 16], // PK.seed
);
let pool = FastPool::new(12);
let cached_top = CachedTopTree::build(&sk); // optional 16 KB cache

let sig = sk.sign_fast_pool(&pool, b"", b"hello post-quantum", None, Some(&cached_top));
assert!(verify::<Sha2_128s>(&sk.pk_bytes(), b"", b"hello post-quantum", &sig));
```

Run tests and benchmarks:

```bash
# Differential tests against fips205 and slh-dsa
cargo test --release

# CPU benchmark
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench

# Apple Silicon Metal GPU + CPU benchmark
RUSTFLAGS="-C target-cpu=native" cargo run --release --features "sha2-asm metal-gpu" --example bench
```

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
