#!/usr/bin/env bash
# Fetches the complete official NIST ACVP FIPS 205 test corpus (`usnistgov/ACVP-Server`)
# into /tmp/nist_acvp and verifies 100% of Category-1 keyGen (40), sigGen pure (56, CPU + GPU),
# and sigVer pure (56, positive + 48 negative/malformed) vectors against mach205.
set -euo pipefail
cd "$(dirname "$0")/.."

DIR="${NIST_ACVP_DIR:-/tmp/nist_acvp}"
mkdir -p "$DIR"
BASE="https://raw.githubusercontent.com/usnistgov/ACVP-Server/master/gen-val/json-files"

fetch() {
    local url="$1" dst="$2"
    if [ ! -s "$dst" ]; then
        echo "Fetching $dst ..."
        curl -sSfL "$url" -o "$dst"
    fi
}

fetch "$BASE/SLH-DSA-keyGen-FIPS205/prompt.json"          "$DIR/kg_p.json"
fetch "$BASE/SLH-DSA-keyGen-FIPS205/expectedResults.json" "$DIR/kg_e.json"
fetch "$BASE/SLH-DSA-sigGen-FIPS205/prompt.json"          "$DIR/sg_p.json"
fetch "$BASE/SLH-DSA-sigGen-FIPS205/expectedResults.json" "$DIR/sg_e.json"
fetch "$BASE/SLH-DSA-sigVer-FIPS205/prompt.json"          "$DIR/sv_p.json"
fetch "$BASE/SLH-DSA-sigVer-FIPS205/expectedResults.json" "$DIR/sv_e.json"

# Flatten official NIST JSON into a simple tab-separated file so the Rust binary needs zero JSON deps.
python3 - "$DIR" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
TARGETS = {"SLH-DSA-SHA2-128s", "SLH-DSA-SHA2-128f", "SLH-DSA-SHAKE-128s", "SLH-DSA-SHAKE-128f"}

with open(d / "flat_vectors.tsv", "w") as out:
    # keyGen
    kp, ke = json.load(open(d / "kg_p.json")), json.load(open(d / "kg_e.json"))
    km = {t["tcId"]: t for g in ke["testGroups"] for t in g["tests"]}
    for g in kp["testGroups"]:
        ps = g.get("parameterSet", "")
        if ps not in TARGETS: continue
        for t in g["tests"]:
            e = km[t["tcId"]]
            out.write(f"KG\t{ps}\t{t['tcId']}\t{t['skSeed']}\t{t['skPrf']}\t{t['pkSeed']}\t{e['pk']}\n")
    # sigGen (pure external)
    sp, se = json.load(open(d / "sg_p.json")), json.load(open(d / "sg_e.json"))
    sm = {t["tcId"]: t for g in se["testGroups"] for t in g["tests"]}
    for g in sp["testGroups"]:
        ps = g.get("parameterSet", "")
        if ps not in TARGETS or g.get("signatureInterface") != "external" or g.get("preHash") != "pure": continue
        for t in g["tests"]:
            e = sm[t["tcId"]]
            out.write(f"SG\t{ps}\t{t['tcId']}\t{t['sk']}\t{t.get('context','')}\t{t['message']}\t{t.get('additionalRandomness','')}\t{e['signature']}\n")
    # sigVer (pure external: positive + malformed/negative!)
    vp, ve = json.load(open(d / "sv_p.json")), json.load(open(d / "sv_e.json"))
    vm = {t["tcId"]: t for g in ve["testGroups"] for t in g["tests"]}
    for g in vp["testGroups"]:
        ps = g.get("parameterSet", "")
        if ps not in TARGETS or g.get("signatureInterface") != "external" or g.get("preHash") != "pure": continue
        for t in g["tests"]:
            e = vm[t["tcId"]]
            passed = "1" if e.get("testPassed") else "0"
            out.write(f"SV\t{ps}\t{t['tcId']}\t{t['pk']}\t{t.get('context','')}\t{t['message']}\t{t['signature']}\t{passed}\n")
PY

FEAT_ARGS=()
if [ "$(uname -s)" = "Darwin" ]; then
    FEAT_ARGS=(--features "metal-gpu")
elif [ -e /dev/kfd ] && [ -e /opt/rocm/lib/libamdhip64.so ]; then
    FEAT_ARGS=(--features "rocm-gpu")
fi
cargo run --release "${FEAT_ARGS[@]}" --example verify_nist_acvp_full -- "$DIR/flat_vectors.tsv"
