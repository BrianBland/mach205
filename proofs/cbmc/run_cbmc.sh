#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Mechanically translate MSL-only syntax tokens in ../../shaders/slh_sha2.metal
# into pure C11 for CBMC's industrial C front-end (zero manual transcription).
python3 - << 'PY'
import re, pathlib
src = pathlib.Path("../../shaders/slh_sha2.metal").read_text()
src = src.replace("#include <metal_stdlib>", "")
src = src.replace("using namespace metal;", "")
src = re.sub(r"\[\[[^\]]+\]\]", "", src)
src = src.replace("constant SlhGpuParams& p", "const SlhGpuParams* p_ptr")
src = re.sub(r"\bp\.", "p_ptr->", src)
src = re.sub(r"\b(constant|device|thread|kernel)\b", "", src)
src = re.sub(r"\buint4\s*\(", "make_uint4(", src)
src = re.sub(r"\buint\s*\(", "(uint32_t)(", src)
src = src.replace("sha256_f_reg(p,", "sha256_f_reg(p_ptr,")
src = src.replace("struct SlhGpuParams", "typedef struct SlhGpuParams")
src = src.replace("ulong layer_trees[24];\n};", "ulong layer_trees[24];\n} SlhGpuParams;")
pathlib.Path("slh_sha2_projected.h").write_text(src)

# Second projection with RND/RND_Z/SCH overridable for compositional 64-round dataflow wiring check
wired = src
wired = wired.replace("#define RND(", "#ifndef OVERRIDE_RND_WIRING\n#define RND(")
wired = wired.replace("#define BLOCK16(base)", "#endif\n#define BLOCK16(base)")
wired = wired.replace("sha256_f_reg(", "sha256_f_reg_wiring(")
wired = wired.replace("sha256_block_reg(", "sha256_block_reg_wiring(")
wired = wired.replace("wots_chains_1d_soa(", "wots_chains_1d_soa_wiring(")
wired = wired.replace("wots_tl_1d_soa(", "wots_tl_1d_soa_wiring(")
wired = wired.replace("make_adrs_m0(", "make_adrs_m0_wiring(")
wired = wired.replace("rotr32(", "rotr32_wiring(")
wired = wired.replace("typedef struct SlhGpuParams", "typedef struct SlhGpuParamsWiring")
wired = wired.replace("} SlhGpuParams;", "} SlhGpuParamsWiring;")
wired = wired.replace("const SlhGpuParams*", "const SlhGpuParamsWiring*")
pathlib.Path("slh_sha2_wiring.h").write_text(wired)
PY

cbmc verify_metal_shader.c --bounds-check --pointer-check --div-by-zero-check
