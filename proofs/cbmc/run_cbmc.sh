#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Mechanically project production shaders/slh_sha2.metal and shaders/slh_shake.metal
# into pure C11 headers (zero manual transcription of shader logic!).
python3 - <<'PY'
import pathlib, re

def strip_msl(src: str, extra_types=False) -> str:
    # Remove MSL header and namespace
    src = src.replace("#include <metal_stdlib>", "")
    src = src.replace("using namespace metal;", "")
    # Drop kernel entry points (harness tests device/inline functions & kernel logic directly)
    for marker in ("/// Pass 1:", "// Pass 1:"):
        idx = src.find(marker)
        if idx != -1:
            src = src[:idx]
            break
    # Drop MSL C++ ref-output helper shake_f_bi (verified directly via bit-interleaving proofs below)
    src = re.sub(r'inline void shake_f_bi\(.*?^}\n', '', src, flags=re.S | re.M)
    src = re.sub(r'__attribute__\(\(noinline\)\) static void keccak_f1600_bi\(.*?^}\n', '', src, flags=re.S | re.M)
    src = re.sub(r'static inline ulong2 shake_h_bi\(.*?^}\n', '', src, flags=re.S | re.M)
    # Replace MSL address-space qualifiers & vector constructors
    src = re.sub(r'\bconstant\s+SlhGpuParams&\s+p\b', 'const SlhGpuParams* p_ptr', src)
    src = re.sub(r'\bconstant\s+ShakeGpuParams&\s+p\b', 'const ShakeGpuParams* p_ptr', src)
    src = re.sub(r'\bconstant\s+', 'const ', src)
    src = re.sub(r'\bthread\s+', '', src)
    src = re.sub(r'\bp\.', 'p_ptr->', src)
    src = re.sub(r'\buint4\(', 'make_uint4(', src)
    src = re.sub(r'\buint2\(', 'make_uint2(', src)
    src = re.sub(r'\bulong2\(', 'make_ulong2(', src)
    src = re.sub(r'\buint\(', '(uint)(', src)
    src = re.sub(r'\bulong\(', '(ulong)(', src)
    return src

# 1. Project shaders/slh_sha2.metal
sha2_src = pathlib.Path("../../shaders/slh_sha2.metal").read_text()
sha2_c = strip_msl(sha2_src)
pathlib.Path("slh_sha2_projected.h").write_text(sha2_c)

# Wiring variant for 64-round uninterpreted-oracle trace isomorphism
wired = sha2_c
wired = wired.replace("inline uint4 sha256_f_reg(", "inline uint4 sha256_f_reg_wiring(")
wired = wired.replace("inline uint4 sha256_f_hash_fast(", "inline uint4 sha256_f_hash_fast_wiring(")
wired = wired.replace("inline void sha256_block_reg(", "inline void sha256_block_reg_wiring(")
wired = wired.replace("inline uint4 sha256_h_reg(", "inline uint4 sha256_h_reg_wiring(")
wired = wired.replace("sha256_block_reg(st,", "sha256_block_reg_wiring(st,")
wired = wired.replace("inline uint rotr32(", "inline uint rotr32_unused(")
wired = wired.replace("inline uint sigma0(", "inline uint sigma0_unused(")
wired = wired.replace("inline uint sigma1(", "inline uint sigma1_unused(")
wired = wired.replace("inline uint4 make_adrs_m0(", "inline uint4 make_adrs_m0_unused(")
wired = re.sub(r'struct SlhGpuParams \{.*?\};', '', wired, flags=re.S)
wired = wired.replace("#define RND(", "#ifndef OVERRIDE_RND_WIRING\n#define RND(")
wired = wired.replace("#define BLOCK16(base)", "#endif\n#define BLOCK16(base)")
pathlib.Path("slh_sha2_wiring.h").write_text(wired)

# 2. Project shaders/slh_shake.metal
shake_src = pathlib.Path("../../shaders/slh_shake.metal").read_text()
shake_c = strip_msl(shake_src)
pathlib.Path("slh_shake_projected.h").write_text(shake_c)

# 3. Project shared verification helpers from shaders/slh_verify.metal
ver_src = pathlib.Path("../../shaders/slh_verify.metal").read_text()
# Extract only up to PART A (wots_lengths_from_u32x4 / wots_lengths_from_u64x2 + ADRS helpers)
cut = ver_src.find("// PART A:")
ver_c = ver_src[:cut]
ver_c = ver_c.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
ver_c = re.sub(r'\bdevice\s+', '', ver_c)
ver_c = re.sub(r'\bthread\s+', '', ver_c)
ver_c = re.sub(r'\buint4\(', 'make_uint4(', ver_c)
ver_c = re.sub(r'\buint\(', '(uint)(', ver_c)
ver_c = re.sub(r'\bulong\(', '(ulong)(', ver_c)
ver_c = re.sub(r'\buchar\(', '(uchar)(', ver_c)
pathlib.Path("slh_verify_projected.h").write_text(ver_c)
PY

echo "=== CBMC Verification 1/2: shaders/slh_sha2.metal ==="
cbmc verify_metal_shader.c \
    --bounds-check --pointer-check --div-by-zero-check --signed-overflow-check \
    --unwinding-assertions

echo ""
echo "=== CBMC Verification 2/2: shaders/slh_shake.metal ==="
cbmc verify_shake_shader.c \
    --bounds-check --pointer-check --div-by-zero-check --signed-overflow-check \
    --unwinding-assertions

echo ""
echo "=== CBMC Verification 3/3: shaders/slh_verify.metal ==="
cbmc verify_batch_shader.c \
    --bounds-check --pointer-check --div-by-zero-check --signed-overflow-check \
    --unwinding-assertions
