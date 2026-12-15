# mach205 Benchmarks

Detailed single-signature, multi-core, cached-hypertree, GPU+CPU, portable safe-Rust, and batch signing/verification benchmarks against SOTA Rust and C implementations.

All timings are **median** (with **min** in parentheses where notable). Reference libraries are compiled with full hardware crypto acceleration (`sha2/asm`, ARMv8 `sha2`/`sha3`, AVX-512/SHA-NI). Speedup multiples compare directly against **`slh-dsa 0.2.0`** (1T vs 1T for single-signature tables, and **MT vs MT** on the same thread pool for batch tables). All signatures are 100% bit-exact deterministic NIST FIPS 205 signatures.

---

## 1. Apple M4 Max

Hardware: 10 P-cores + 4 E-cores, ARMv8 `sha2`/`sha3`, 32-core Metal GPU.

### 1a. Single-Signature Latency — `SLH-DSA-SHA2-128s` & `SLH-DSA-SHA2-128f`

| Configuration | `SHA2-128s` Sign | vs `slh-dsa` | `SHA2-128s` Verify | vs `slh-dsa` | `SHA2-128f` Sign | vs `slh-dsa` | `SHA2-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` (`+sha2/asm`) | 131.5 ms | 0.53× | 190 µs | 0.34× | 6.60 ms | 0.53× | 570 µs | 0.36× |
| `OpenSSL 4.1.1` (ARMv8 asm) | 72.44 ms | 0.97× | 76.0 µs | 0.86× | 3.46 ms | 1.02× | 203.0 µs | 1.00× |
| **`slh-dsa 0.2.0` (`+sha2/asm`, ref)** | **70.1 ms** | **1.0×** | **65.2 µs** | **1.0×** | **3.52 ms** | **1.0×** | **202.8 µs** | **1.0×** |
| `rust-pq 0.2.0` (`platform-sha2`, 1T) | 35.53 ms | 1.97× | 42.4 µs | 1.54× | 1.69 ms | 2.08× | 115.0 µs | 1.76× |
| `fastslhdsa 0.1.0` (1T, unhardened†) | 35.39 ms (`67.5` hard.) | 1.98× | 39.7 µs | 1.64× | 1.89 ms (`3.72` hard.) | 1.86× | 114.4 µs | 1.77× |
| **`mach205` CPU 1T** | **31.0 ms** (`30.5` min) | **2.3×** | **35.0 µs** (`33` min) | **1.9×** | **1.62 ms** (`1.45` min) | **2.2×** | **104.0 µs** (`92` min) | **2.0×** |
| `rust-pq 0.2.0` (`parallel`, MT) | 3.73 ms (14T) | 18.8× | *(see 1c)* | — | 368 µs (14T) | 9.6× | *(see 1c)* | — |
| `fastslhdsa 0.1.0` (MT, unhardened†) | 3.65 ms (14T; `3.01` +d2) | 19.2× | *(see 1c)* | — | 264 µs (10T; `175` +d2) | 13.3× | *(see 1c)* | — |
| **`mach205` CPU multi-core (stateless)** | **2.93 ms** (`2.84` min, 14T) | **23.9×** | *(see 1c)* | — | **203 µs** (`181` min, 10T) | **17.3×** | *(see 1c)* | — |
| **`mach205` CPU multi-core (+cache)** | **2.55 ms** (`top`) / **2.43 ms** (`d=2`, 14T) | **27.5× / 28.8×** | *(see 1c)* | — | **160 µs** (`146` min, d=5) | **22.0×** | *(see 1c)* | — |
| `rust-pq 0.2.0` (`slhdsa-metal` GPU) | 1.38 ms | 50.8× | — | — | 476 µs | 7.4× | — | — |
| **`mach205` Metal GPU + 10T (stateless)** | **0.953 ms** (`0.909` min) | **73.6×** | *(CPU faster for 1×)* | — | *(CPU faster for 1×)* | — | *(CPU faster for 1×)* | — |
| **`mach205` Metal GPU + 10T (+cached top)** | **0.853 ms** (`0.797` min) | **82.2×** | — | — | — | — | — | — |
| **`mach205` Metal GPU + 10T (+cache d=2)** | **0.826 ms** (`0.792` min) | **84.9×** | — | — | — | — | — | — |

### 1b. Single-Signature Latency — `SLH-DSA-SHAKE-128s` & `SLH-DSA-SHAKE-128f`

| Configuration | `SHAKE-128s` Sign | vs `slh-dsa` | `SHAKE-128s` Verify | vs `slh-dsa` | `SHAKE-128f` Sign | vs `slh-dsa` | `SHAKE-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` | 711.7 ms | 0.42× | 696 µs | 0.43× | 34.6 ms | 0.41× | 1,993 µs | 0.43× |
| `OpenSSL 4.1.1` (ARMv8.2 `sha3` asm) | 382.1 ms | 0.79× | 336.0 µs | 0.89× | 19.63 ms | 0.73× | 1,472 µs | 0.59× |
| **`slh-dsa 0.2.0` (ref)** | **301.6 ms** | **1.0×** | **297.4 µs** | **1.0×** | **14.3 ms** | **1.0×** | **864.5 µs** | **1.0×** |
| `fastslhdsa 0.1.0` (1T, unhardened†) | 140.4 ms (`268.7` hard.) | 2.15× | 146.8 µs | 2.03× | 7.24 ms (`14.6` hard.) | 1.98× | 443.9 µs | 1.95× |
| `rust-pq 0.2.0` (`platform-sha2`, 1T) | 123.4 ms | 2.44× | 168.4 µs | 1.77× | 6.57 ms | 2.18× | 536.3 µs | 1.61× |
| **`mach205` CPU 1T (3-way `sha3`+GPR)** | **121.8 ms** (`119.4` min) | **2.5×** | **129.0 µs** (`125` min) | **2.3×** | **5.65 ms** (`5.58` min) | **2.5×** | **350.0 µs** (`343` min) | **2.5×** |
| `rust-pq 0.2.0` (`parallel`, MT) | 16.64 ms (14T) | 18.1× | *(see 1c)* | — | 1.39 ms (14T) | 10.3× | *(see 1c)* | — |
| `fastslhdsa 0.1.0` (MT, unhardened†) | 15.14 ms (14T; `13.98` +d2) | 19.9× | *(see 1c)* | — | 950 µs (10T) | 15.1× | *(see 1c)* | — |
| **`mach205` CPU multi-core (stateless)** | **12.2 ms** (`11.6` min, 14T) | **24.7×** | *(see 1c)* | — | **654 µs** (`639` min, 10T) | **21.9×** | *(see 1c)* | — |
| **`mach205` CPU multi-core (+cache)** | **10.4 ms** (`top`) / **8.64 ms** (`d=2`, 14T) | **29.0× / 34.9×** | *(see 1c)* | — | **553 µs** (`514` min, d=5) | **25.9×** | *(see 1c)* | — |
| `rust-pq 0.2.0` (`slhdsa-metal` GPU) | 4.46 ms | 67.6× | — | — | 801 µs | 17.9× | — | — |
| **`mach205` Metal GPU (stateless)** | **2.36 ms** (`2.29` min, 14T) | **127.8×** | *(CPU faster for 1×)* | — | **443 µs** (`396` min, 10T) | **32.3×** | *(CPU faster for 1×)* | — |
| **`mach205` Metal GPU (+cached)** | **2.06 ms** (`top`) / **1.745 ms** (`d=2`, `1.69` min) | **146.4× / 172.8×** | — | — | **424 µs** (`370` min, d=5) | **33.7×** | — | — |

> †`fastslhdsa 0.1.0` built from source (`gakonst/fastslhdsa`, Zig 0.17.1, `-Doptimize=ReleaseFast -Dcpu=native`) using its unhardened Zig API (`sign-unh` / `sched-unh` / `cached-unh`) for an apples-to-apples comparison. Its default fault-hardened signing path (`sign` / C ABI, which recomputes roots and verifies before release) is shown in parentheses (~2× sign cost; verify has no hardening overhead).

### 1c. Batch Signing & Distinct-Key Batch Verification (`mach205` vs. `rust-pq` & `slh-dsa`)

Head-to-head on Apple M4 Max: Batch Sign (`B = 16`, stateless) and Distinct-Key Batch Verify (`B = 1,024` for `128f`, `B = 4,096` for `128s`, verifying all verdicts end-to-end).

| Variant | `slh-dsa` 14T BatchSign | `rust-pq` Metal GPU B=16 | `mach205` BatchSign (stateless) | `slh-dsa` 14T BatchVerify | `rust-pq` 14T `verify_batch` | `mach205` 14T CPU `verify_batch` | `mach205` `MetalVerifyEngine` (GPU+CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | 8.98 ms/sig (`111`/s) | 1.08 ms/sig (`928`/s) | **0.811 ms/sig** (`1,233`/s; +top **`0.698 ms`**) | 7.36 µs/sig (`135.9k`/s) | 4.10 µs/sig (`244.2k`/s) | **3.20 µs/sig** (**`312.2k`/s**) | **1.40 µs/sig** (**`712.9k`/s**, `5.2×` vs `slh-dsa`) |
| **`SHA2-128f`** | 426.9 µs/sig (`2,342`/s) | **76.8 µs/sig** (`13,028`/s, GPU) | 166.4 µs/sig (`6,009`/s, CPU) | 22.29 µs/sig (`44.9k`/s) | 11.52 µs/sig (`86.8k`/s) | **9.84 µs/sig** (**`101.7k`/s**) | **5.28 µs/sig** (**`189.5k`/s**, `4.2×` vs `slh-dsa`) |
| **`SHAKE-128s`** | 42.46 ms/sig (`24`/s) | 4.71 ms/sig (`213`/s) | **2.143 ms/sig** (`467`/s, GPU) | 28.83 µs/sig (`34.7k`/s) | 22.52 µs/sig (`44.4k`/s) | **11.01 µs/sig** (**`90.8k`/s**) | **2.55 µs/sig** (**`392.6k`/s**, `11.3×` vs `slh-dsa`) |
| **`SHAKE-128f`** | 1.922 ms/sig (`520`/s) | 254 µs/sig (`3,937`/s) | **232 µs/sig** (`4,309`/s, GPU) | 88.56 µs/sig (`11.3k`/s) | 53.19 µs/sig (`18.8k`/s) | **34.50 µs/sig** (**`29.0k`/s**) | **8.32 µs/sig** (**`120.1k`/s**, `10.6×` vs `slh-dsa`) |

---

## 2. AMD Ryzen AI MAX+ 395 — Strix Halo Zen 5

Hardware: 16c / 32t Zen 5 @ 5.19 GHz, AVX-512 + SHA-NI, 40-CU Radeon 8060S (`gfx1151`) ROCm GPU, `performance` profile.

### 2a. Single-Signature Latency — `SLH-DSA-SHA2-128s` & `SLH-DSA-SHA2-128f`

| Configuration | `SHA2-128s` Sign | vs `slh-dsa` | `SHA2-128s` Verify | vs `slh-dsa` | `SHA2-128f` Sign | vs `slh-dsa` | `SHA2-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` (`+sha2/asm`) | 193.6 ms | 0.58× | 199.4 µs | 0.65× | 9.65 ms | 0.55× | 556.3 µs | 0.65× |
| **`slh-dsa 0.2.0` (`+sha2/asm`, ref)** | **111.5 ms** | **1.0×** | **130.6 µs** | **1.0×** | **5.30 ms** | **1.0×** | **361.3 µs** | **1.0×** |
| **`mach205` CPU 1T (AVX-512 + 4w SHA-NI)** | **14.01 ms** (`13.95` min) | **8.0×** | **25.0 µs** (`23` min) | **5.2×** | **0.779 ms** (`0.768` min) | **6.8×** | **66.0 µs** (`65` min) | **5.5×** |
| `fastslhdsa 0.1.0` (1T, unhardened†) | **12.94 ms** (`24.3` hard.) | **8.6×** | 26.5 µs (`23.4` min) | 4.9× | **0.739 ms** (`1.49` hard.) | **7.2×** | **64.3 µs** (`63.4` min) | **5.6×** |
| `fastslhdsa 0.1.0` (MT, unhardened†) | 0.990 ms (28T; `0.743` +d2) | 112.6× | *(see 2c)* | — | **70.4 µs** (16T) | **75.3×** | *(see 2c)* | — |
| **`mach205` CPU multi-core (stateless)** | **0.939 ms** (`0.880` min, 28T pinned) | **118.7×** | *(see 2c)* | — | **71 µs** (`69` min, 16T) | **74.6×** | *(see 2c)* | — |
| **`mach205` CPU multi-core (+cache)** | **0.842 ms** (`top`) / **0.810 ms** (`d=2`, 28T) | **132.4× / 137.7×** | *(see 2c)* | — | **66 µs** (`64` min, d=5, 16T) | **80.3×** | *(see 2c)* | — |
| **`mach205` ROCm GPU + CPU (stateless)** | **0.490 ms** (`0.435` min, 24T) | **227.6×** | *(CPU faster for 1×)* | — | *(CPU faster for 1×)* | — | *(CPU faster for 1×)* | — |
| **`mach205` ROCm GPU + CPU (+cached top)** | **0.440 ms** (`0.413` min, 24T) | **253.4×** | — | — | — | — | — | — |
| **`mach205` ROCm GPU + CPU (+cache d=2)** | **0.371 ms** (`0.324` min, 24T) | **300.5×** | — | — | — | — | — | — |

### 2b. Single-Signature Latency — `SLH-DSA-SHAKE-128s` & `SLH-DSA-SHAKE-128f`

| Configuration | `SHAKE-128s` Sign | vs `slh-dsa` | `SHAKE-128s` Verify | vs `slh-dsa` | `SHAKE-128f` Sign | vs `slh-dsa` | `SHAKE-128f` Verify | vs `slh-dsa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fips205 0.5.0` | 1,037.4 ms | 0.51× | 1,389.8 µs | 0.35× | 50.54 ms | 0.50× | 3,888.4 µs | 0.35× |
| **`slh-dsa 0.2.0` (ref)** | **524.4 ms** | **1.0×** | **488.8 µs** | **1.0×** | **25.29 ms** | **1.0×** | **1,362.7 µs** | **1.0×** |
| **`mach205` CPU 1T (AVX-512 + BMI2)** | **46.96 ms** (`46.82` min) | **11.2×** | **68.0 µs** (`67` min) | **7.2×** | **2.31 ms** (`2.30` min) | **10.9×** | **176.0 µs** (`176` min) | **7.7×** |
| `fastslhdsa 0.1.0` (1T, unhardened†) | **45.57 ms** (`85.2` hard.) | **11.5×** | **65.4 µs** (`65.1` min) | **7.5×** | 2.37 ms (`4.87` hard.) | 10.7× | **170.1 µs** (`168.5` min) | **8.0×** |
| `fastslhdsa 0.1.0` (MT, unhardened†) | **3.073 ms** (28T; `2.300` +d2) | **170.6×** | *(see 2c)* | — | 228 µs (16T) | 110.9× | *(see 2c)* | — |
| **`mach205` CPU multi-core (stateless)** | **3.148 ms** (`3.054` min, 28T) | **166.6×** | *(see 2c)* | — | **179 µs** (`171` min, 24T pinned) | **141.3×** | *(see 2c)* | — |
| **`mach205` CPU multi-core (+cache)** | **2.734 ms** (`top`) / **2.439 ms** (`d=2`, 28T) | **191.8× / 215.0×** | *(see 2c)* | — | **211 µs** (`207` min, d=5, 16T) | **119.9×** | *(see 2c)* | — |
| **`mach205` ROCm GPU + CPU (stateless)** | **1.537 ms** (`1.356` min, 24T) | **341.2×** | *(CPU faster for 1×)* | — | **180 µs** (`164` min, 16T) | **140.5×** | *(CPU faster for 1×)* | — |
| **`mach205` ROCm GPU + CPU (+cached)** | **1.344 ms** (`top`) / **1.166 ms** (`d=2`, `0.905` min) | **390.2× / 449.7×** | — | — | — | — | — | — |

> †`fastslhdsa 0.1.0` on Strix Halo was compiled with `-Doptimize=ReleaseFast -Dcpu=znver5` (Zig 0.17.1) and measured in its unhardened Zig API (`sign-unh` / `sched-unh` / `cached-unh`) under `powersave` governor; `mach205` CPU `SHA2-128f` 1T and `SHAKE-128s/128f` 1T verify were also measured under `powersave`.

### 2c. Batch Signing & Distinct-Key Batch Verification (`mach205` vs. 32T `slh-dsa 0.2.0`)

Head-to-head on the exact same pinned `FastPool` (`examples/bench_batch.rs`): Batch Sign (`B = 16` GPU / `B = 32` CPU, stateless) and Distinct-Key Batch Verify (`B = 1,024` for `128f`, `B = 4,096` for `128s`, verifying all verdicts end-to-end).

| Variant | `slh-dsa` 32T BatchSign | `mach205` GPU BatchSign (stateless) | **MT Sign Speedup** | `slh-dsa` 32T BatchVerify | `mach205` 32T CPU `verify_batch` | `mach205` `RocmVerifyEngine` (GPU+CPU) | **MT Verify Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | 8.68 ms/sig (`115`/s) | **0.408 ms/sig** (`2,450`/s, min `0.402 ms`) | **21.3×** | 4.87 µs/sig (`205.4k`/s) | 0.96 µs/sig (**`1,043.6k`/s**, **5.1×**) | **0.78 µs/sig** (**`1,285.4k`/s**, min `0.59 µs`) | **6.2×** |
| **`SHA2-128f`** | 251.5 µs/sig (`3,976`/s) | **40.0 µs/sig** (`25,000`/s, min `37 µs`) | **6.3×** | 14.34 µs/sig (`69.7k`/s) | 2.83 µs/sig (**`353.1k`/s**, **5.1×**) | **2.71 µs/sig** (**`369.3k`/s**, min `2.58 µs`) | **5.3×** |
| **`SHAKE-128s`** | 36.96 ms/sig (`27`/s) | **1.321 ms/sig** (`757`/s, min `1.300 ms`) | **28.0×** | 29.15 µs/sig (`34.3k`/s) | 2.78 µs/sig (`359.7k`/s, **10.5×**) | **1.82 µs/sig** (**`549.6k`/s**, min `1.77 µs`) | **16.0×** |
| **`SHAKE-128f`** | 1.637 ms/sig (`611`/s) | **120.0 µs/sig** (`8,333`/s, min `102 µs`) | **13.6×** | 84.93 µs/sig (`11.8k`/s) | 8.05 µs/sig (`124.3k`/s, **10.5×**) | **5.90 µs/sig** (**`169.4k`/s**, min `5.40 µs`) | **14.4×** |

---

## 3. Portable 100% Safe Rust Backend (`--no-default-features`)

Built with `--no-default-features` (zero `unsafe` in `src/{sha2,keccak}/portable.rs`, auto-vectorizable 8-way `[u64; 8]` Keccak, 16-way `[u32; 16]` + `4×4` SHA-256, and longest-first dynamic-refill WOTS sign/verify). Measured on Apple M4 Max:

| Variant | Sign 1T | vs 1T Ref | Sign Multi-Core (stateless) | Sign Multi-Core (+cache) | Verify 1T | 14T Batch Verify |
|---|---:|---|---:|---:|---:|---:|
| **`SHA2-128s`** | **103.9 ms** (`100.7` min) | `6.7×` vs pure-Rust `fips205` (`0.67×` vs hw-SHA2 `slh-dsa`) | **10.73 ms** (`9.35` min, 14T) | **9.00 ms** (`8.22` min, top) | **133 µs** | **81.0k/s** (`12.35 µs/sig`) |
| **`SHA2-128f`** | **5.08 ms** (`5.04` min) | `6.8×` vs pure-Rust `fips205` (`0.69×` vs hw-SHA2 `slh-dsa`) | **0.588 ms** (`0.572` min, 10T) | **0.482 ms** (`0.467` min, d=5) | **364 µs** | **28.6k/s** (`35.01 µs/sig`) |
| **`SHAKE-128s`** | **151.7–161.7 ms** | `1.9×–2.0×` vs `slh-dsa`, `2.0×–2.2×` vs OpenSSL `sha3` asm | **15.42–16.04 ms** (14T) | **13.86–14.93 ms** (top) | **169–175 µs** | **56.7k/s** (`17.65 µs/sig`, **`1.65×`** vs 14T `slh-dsa`) |
| **`SHAKE-128f`** | **7.33–7.44 ms** | `1.9×–2.0×` vs `slh-dsa`, `2.1×–2.2×` vs OpenSSL `sha3` asm | **0.996–1.05 ms** (10T) | **0.722–0.946 ms** (d=5) | **459–476 µs** | **19.8k/s** (`50.54 µs/sig`, **`1.61×`** vs 14T `slh-dsa`) |

Measured on AMD Strix Halo Zen 5 (`--no-default-features`, default `x86-64` target without `-C target-cpu=native`, `powersave` governor):

| Variant | Sign 1T | Sign Multi-Core (stateless) | Sign Multi-Core (+cache) | Verify 1T | 32T Batch Verify |
|---|---:|---:|---:|---:|---:|
| **`SHA2-128s`** | **147.7 ms** | **9.75 ms** (`9.22` min, 28T) | **8.56 ms** (`8.09` min, top) | **181 µs** | **98.8k/s** (`10.12 µs/sig`) |
| **`SHA2-128f`** | **7.58 ms** | **0.586 ms** (`0.556` min, 16T) | **0.485 ms** (`0.467` min, d=5) | **495 µs** | **34.4k/s** (`29.05 µs/sig`) |
| **`SHAKE-128s`** | **333.2 ms** | **25.37 ms** (`24.89` min, 28T) | **22.20 ms** (`21.66` min, top) | **356 µs** | **38.0k/s** (`26.29 µs/sig`, **`1.5×`** vs 32T `slh-dsa`) |
| **`SHAKE-128f`** | **15.93 ms** | **1.542 ms** (`1.490` min, 16T) | **1.532 ms** (`1.426` min, d=5) | **968 µs** | **13.5k/s** (`74.32 µs/sig`, **`1.5×`** vs 32T `slh-dsa`) |

---

## 4. Ethereum `leanSPHINCS:160-v1` (`mach205::lean_sphincs`)

Bit-exact against [`ethereum/lean-sphincs`](https://github.com/ethereum/lean-sphincs) (`formal/Tests/Spec.lean`, `N=20, K=17, A=10, V=40, W=16, T=375, layers=[5,5,20]`). Competitor baselines (`go-ethereum` PR #36137 and `symbolicsoft/leansphincs-rs 0.1.0`) implement the earlier ~10%-lighter 143-bit (`n=18, K=16, V=36`) parameter set.

| Implementation | Params | M4 Max Keygen (`b=10`) | M4 Max Sign (`b=10`) | M4 Max Verify (1T) | Zen 5 Keygen (`b=10`, `powersave`) | Zen 5 Sign (`b=10`, `powersave`) | Zen 5 Verify (1T) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ethereum/go-ethereum` (`crypto/leansphincs`, Go) | 143-bit | 144.25 ms (1T) | 19.54 ms (1T) | 214.6 µs | — | — | — |
| `symbolicsoft/leansphincs-rs 0.1.0` (crates.io) | 143-bit | 42.40 ms (1T) / 4.80 ms (MT) | 5.90 ms (1T) | 126.9 µs | 92.31 ms (1T) / 7.94 ms (MT) | 12.58 ms (1T) | 181.6 µs |
| **`mach205::lean_sphincs` CPU** | **160-v1** | **38.85 ms (1T) / 5.11 ms (AMP)** | **0.997 ms** (`0.869` min, 10T) | **62.7 µs** (`141.4k/s` batch) | **12.66 ms (1T) / 0.965 ms (28T)** | **2.28 ms (1T) / 0.248 ms (28T) / 0.219 ms (`+d3`, `0.191` min)** | **41.1 µs** (`512.2k/s` batch) |
| **`mach205::lean_sphincs` Metal GPU** | **160-v1** | **2.16 ms** (`0.802 s` `b=20`) | **0.457 ms** (stateless) / **0.283 ms** (`+d3` min, `117 µs` GPU HW) | **`362.2k/s` GPU / `427.6k/s` hybrid** | — | — | — |

---

## 5. Reproducing Benchmarks

```bash
# Default CPU (SIMD-accelerated)
cargo run --release --example bench
cargo run --release --example bench_batch
cargo run --release --example bench_lean_sphincs

# Portable 100% safe Rust (zero unsafe in crypto layer)
cargo run --release --no-default-features --example bench
cargo run --release --no-default-features --example bench_batch

# Apple Silicon Metal GPU
cargo run --release --features metal-gpu --example bench
cargo run --release --features metal-gpu --example bench_batch
cargo run --release --features metal-gpu --example bench_lean_sphincs

# Linux AMD ROCm/HIP GPU
cargo run --release --features rocm-gpu --example bench
cargo run --release --features rocm-gpu --example bench_batch
```
