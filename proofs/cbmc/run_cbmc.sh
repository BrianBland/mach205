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
    src = re.sub(r'static inline void shake_h_bi\(.*?^}\n', '', src, flags=re.S | re.M)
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

# 4. Project shaders/lean_sphincs.metal
lean_src = pathlib.Path("../../shaders/lean_sphincs.metal").read_text()
cut_end = lean_src.find("kernel void lean_wots_leaves_1t")
head = lean_src[:cut_end]
head = head.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
def extract_fn(full, sig):
    s = full.find(sig)
    assert s != -1, f"missing {sig}"
    depth, started, e = 0, False, s
    while e < len(full):
        ch = full[e]
        if ch == "{":
            depth += 1; started = True
        elif ch == "}":
            depth -= 1
            if started and depth == 0:
                return full[s:e+1] + "\n\n"
        e += 1
    raise RuntimeError(sig)
proj = head + "\n" + extract_fn(lean_src, "static inline uint sum_40_nibbles_u64(") + extract_fn(lean_src, "static inline Node5 fors_th1_fast(") + extract_fn(lean_src, "static inline Node5 fors_th2_fast(")
for drop_fn in ("load_node_dev", "store_node_dev", "load_node_tg", "store_node_tg", "absorb_node_stream"):
    proj = re.sub(rf'static inline (?:Node5|void) {drop_fn}\(.*?^}}\n', '', proj, flags=re.S | re.M)
proj = re.sub(r'thread ulong&\s*(\w+)', r'ulong* \1', proj)
m_pa = re.search(r'(static inline void pack_p_adrs\([^)]*\)\s*\{)(.*?)(\n\})', proj, flags=re.S)
assert m_pa
pa_body = m_pa.group(2)
for v in ("l0", "l1", "l2", "l3", "l4", "l5_lo"):
    pa_body = re.sub(rf'\b{v}\s*=', f'*{v} =', pa_body)
proj = proj[:m_pa.start()] + m_pa.group(1) + pa_body + m_pa.group(3) + proj[m_pa.end():]
proj = re.sub(r'pack_p_adrs\(([^,]+,[^,]+,[^,]+,[^,]+,[^,]+,[^,]+,[^,]+,)\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+)\)', r'pack_p_adrs(\1 &\2, &\3, &\4, &\5, &\6, &\7)', proj)
proj = proj.replace("constant uint N_BYTES", "static const uint N_BYTES")
proj = proj.replace("constant uint ", "static const uint ")
proj = proj.replace("constant uchar ", "static const uchar ")
proj = proj.replace("constant uint2 ", "static const uint2 ")
proj = re.sub(r'struct Node5\s*\{(.*?)\};', r'typedef struct {\1} Node5;', proj, flags=re.S)
proj = re.sub(r'\bthread\s+', '', proj)
proj = re.sub(r'__attribute__\(\(noinline\)\)\s*', '', proj)
proj = re.sub(r'\buint2\(', 'make_uint2(', proj)
proj = re.sub(r'\buint\(', '(uint)(', proj)
proj = re.sub(r'\bulong\(', '(ulong)(', proj)
proj = re.sub(r'\buchar\(', '(uchar)(', proj)
def rewrite_u2_expr(line):
    m5 = re.match(r'(\s*uint2\s+c\d\s*=\s*)([^;]+);(.*)', line)
    if m5:
        terms = [t.strip() for t in m5.group(2).split('^')]
        if len(terms) == 5:
            return f"{m5.group(1)}u2_xor(u2_xor(u2_xor(u2_xor({terms[0]}, {terms[1]}), {terms[2]}), {terms[3]}), {terms[4]});{m5.group(3)}"
    mc0 = re.match(r'(\s*s\[0\]\s*=\s*)(\w+)\s*\^\s*\(\(~(\w+)\)\s*&\s*(\w+)\)\s*\^\s*([^;]+);(.*)', line)
    if mc0:
        return f"{mc0.group(1)}u2_xor(u2_chi({mc0.group(2)}, {mc0.group(3)}, {mc0.group(4)}), {mc0.group(5).strip()});{mc0.group(6)}"
    mc = re.match(r'(\s*s\[\d+\]\s*=\s*)(\w+)\s*\^\s*\(\(~(\w+)\)\s*&\s*(\w+)\);(.*)', line)
    if mc:
        return f"{mc.group(1)}u2_chi({mc.group(2)}, {mc.group(3)}, {mc.group(4)});{mc.group(5)}"
    mb0 = re.match(r'(\s*uint2\s+b00\s*=\s*)s\[0\]\s*\^\s*(d0);(.*)', line)
    if mb0:
        return f"{mb0.group(1)}u2_xor(s[0], {mb0.group(2)});{mb0.group(3)}"
    md = re.match(r'(\s*uint2\s+d\d\s*=\s*)(\w+)\s*\^\s*(ROL_BI_1\(\w+\));(.*)', line)
    if md:
        return f"{md.group(1)}u2_xor({md.group(2)}, {md.group(3)});{md.group(4)}"
    return re.sub(r'(ROL_BI_(?:EVEN|ODD|1)\s*\()(s\[\d+\])\s*\^\s*(d\d)', r'\1u2_xor(\2, \3)', line)
proj = "\n".join(rewrite_u2_expr(ln) for ln in proj.splitlines()) + "\n"
pathlib.Path("lean_sphincs_projected.h").write_text(proj)
PY

echo "=== CBMC Verification 1/4: shaders/slh_sha2.metal ==="
cbmc verify_metal_shader.c \
    --bounds-check --pointer-check --div-by-zero-check --signed-overflow-check \
    --unwinding-assertions

echo ""
echo "=== CBMC Verification 2/4: shaders/slh_shake.metal ==="
cbmc verify_shake_shader.c \
    --bounds-check --pointer-check --div-by-zero-check --signed-overflow-check \
    --unwinding-assertions

echo ""
echo "=== CBMC Verification 3/4: shaders/slh_verify.metal ==="
cbmc verify_batch_shader.c \
    --bounds-check --pointer-check --div-by-zero-check --signed-overflow-check \
    --unwinding-assertions

echo ""
echo "=== CBMC Verification 4/4: shaders/lean_sphincs.metal ==="
cbmc verify_lean_shader.c \
    --bounds-check --pointer-check --div-by-zero-check --signed-overflow-check \
    --unsigned-overflow-check --unwinding-assertions
