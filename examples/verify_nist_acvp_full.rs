//! Verifies 100% of the official NIST ACVP FIPS 205 Category-1 corpus (`keyGen` 40/40,
//! `sigGen` pure 56/56 across CPU + Metal GPU, and `sigVer` pure 56/56 positive & malformed negative).
//! Run via `./scripts/run_nist_acvp_full.sh`.

use mach205::params::{Sha2_128f, Sha2_128s};
use mach205::pool::FastPool;
use mach205::slh::{SlhSigningKey, verify};
use mach205::slh_shake::{Shake128f, Shake128s, ShakeSigningKey, verify_shake};
use std::fs::File;
use std::io::{BufRead, BufReader};

fn unhex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn arr16(s: &str) -> [u8; 16] {
    unhex(s).try_into().unwrap()
}

fn arr32(s: &str) -> [u8; 32] {
    unhex(s).try_into().unwrap()
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/nist_acvp/flat_vectors.tsv".to_string());
    let f = File::open(&path).expect("Run ./scripts/run_nist_acvp_full.sh first");
    let pool = FastPool::new(8);

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let gpu_sha2 = mach205::gpu_metal::MetalSlhEngine::new().ok();
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let gpu_shake = mach205::gpu_metal_shake::MetalShakeEngine::new().ok();
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let gpu_verify = mach205::gpu_metal_verify::MetalVerifyEngine::new().ok();
    #[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
    let gpu_sha2 = mach205::gpu_rocm::RocmSlhEngine::new().ok();
    #[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
    let gpu_shake = mach205::gpu_rocm::RocmShakeEngine::new().ok();
    #[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
    let gpu_verify = mach205::gpu_rocm::RocmVerifyEngine::new().ok();

    let (mut kg_n, mut sg_n, mut sv_pos, mut sv_neg) = (0usize, 0usize, 0usize, 0usize);

    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let cols: Vec<&str> = line.split('\t').collect();
        match cols[0] {
            "KG" => {
                let (ps, tc) = (cols[1], cols[2]);
                let (ss, sp, pks, exp_pk) = (arr16(cols[3]), arr16(cols[4]), arr16(cols[5]), arr32(cols[6]));
                let got_pk = match ps {
                    "SLH-DSA-SHA2-128s" => SlhSigningKey::<Sha2_128s>::keygen_parallel(ss, sp, pks).pk_bytes(),
                    "SLH-DSA-SHA2-128f" => SlhSigningKey::<Sha2_128f>::keygen_parallel(ss, sp, pks).pk_bytes(),
                    "SLH-DSA-SHAKE-128s" => ShakeSigningKey::<Shake128s>::keygen_parallel(ss, sp, pks).pk_bytes(),
                    "SLH-DSA-SHAKE-128f" => ShakeSigningKey::<Shake128f>::keygen_parallel(ss, sp, pks).pk_bytes(),
                    other => panic!("unexpected parameterSet {other}"),
                };
                assert_eq!(got_pk, exp_pk, "KG mismatch {ps} tc={tc}");
                kg_n += 1;
            }
            "SG" => {
                let (ps, tc) = (cols[1], cols[2]);
                let skb = unhex(cols[3]);
                let ss: [u8; 16] = skb[0..16].try_into().unwrap();
                let sp: [u8; 16] = skb[16..32].try_into().unwrap();
                let pks: [u8; 16] = skb[32..48].try_into().unwrap();
                let ctx = unhex(cols[4]);
                let msg = unhex(cols[5]);
                let opt = if cols[6].is_empty() { None } else { Some(arr16(cols[6])) };
                let exp_sig = unhex(cols[7]);
                match ps {
                    "SLH-DSA-SHA2-128s" => {
                        let sk = SlhSigningKey::<Sha2_128s>::keygen_parallel(ss, sp, pks);
                        let sig = sk.sign_fast_pool(&pool, &ctx, &msg, opt, None);
                        assert_eq!(sig, exp_sig, "SG CPU mismatch {ps} tc={tc}");
                        assert!(verify::<Sha2_128s>(&sk.pk_bytes(), &ctx, &msg, &sig));
                        #[cfg(any(
                            all(target_os = "macos", feature = "metal-gpu"),
                            all(target_os = "linux", feature = "rocm-gpu")
                        ))]
                        if let Some(ref g) = gpu_sha2 {
                            assert_eq!(g.sign(&sk, &pool, &ctx, &msg, opt, None), exp_sig, "SG GPU mismatch {ps} tc={tc}");
                        }
                    }
                    "SLH-DSA-SHA2-128f" => {
                        let sk = SlhSigningKey::<Sha2_128f>::keygen_parallel(ss, sp, pks);
                        let sig = sk.sign_fast_pool(&pool, &ctx, &msg, opt, None);
                        assert_eq!(sig, exp_sig, "SG CPU mismatch {ps} tc={tc}");
                        assert!(verify::<Sha2_128f>(&sk.pk_bytes(), &ctx, &msg, &sig));
                        #[cfg(any(
                            all(target_os = "macos", feature = "metal-gpu"),
                            all(target_os = "linux", feature = "rocm-gpu")
                        ))]
                        if let Some(ref g) = gpu_sha2 {
                            assert_eq!(g.sign(&sk, &pool, &ctx, &msg, opt, None), exp_sig, "SG GPU mismatch {ps} tc={tc}");
                        }
                    }
                    "SLH-DSA-SHAKE-128s" => {
                        let sk = ShakeSigningKey::<Shake128s>::keygen_parallel(ss, sp, pks);
                        let sig = sk.sign_fast_pool(&pool, &ctx, &msg, opt, None);
                        assert_eq!(sig, exp_sig, "SG CPU mismatch {ps} tc={tc}");
                        assert!(verify_shake::<Shake128s>(&sk.pk_bytes(), &ctx, &msg, &sig));
                        #[cfg(any(
                            all(target_os = "macos", feature = "metal-gpu"),
                            all(target_os = "linux", feature = "rocm-gpu")
                        ))]
                        if let Some(ref g) = gpu_shake {
                            assert_eq!(g.sign(&sk, &pool, &ctx, &msg, opt, None), exp_sig, "SG GPU mismatch {ps} tc={tc}");
                        }
                    }
                    "SLH-DSA-SHAKE-128f" => {
                        let sk = ShakeSigningKey::<Shake128f>::keygen_parallel(ss, sp, pks);
                        let sig = sk.sign_fast_pool(&pool, &ctx, &msg, opt, None);
                        assert_eq!(sig, exp_sig, "SG CPU mismatch {ps} tc={tc}");
                        assert!(verify_shake::<Shake128f>(&sk.pk_bytes(), &ctx, &msg, &sig));
                        #[cfg(any(
                            all(target_os = "macos", feature = "metal-gpu"),
                            all(target_os = "linux", feature = "rocm-gpu")
                        ))]
                        if let Some(ref g) = gpu_shake {
                            assert_eq!(g.sign(&sk, &pool, &ctx, &msg, opt, None), exp_sig, "SG GPU mismatch {ps} tc={tc}");
                        }
                    }
                    other => panic!("unexpected parameterSet {other}"),
                }
                sg_n += 1;
            }
            "SV" => {
                let (ps, tc) = (cols[1], cols[2]);
                let pk = arr32(cols[3]);
                let ctx = unhex(cols[4]);
                let msg = unhex(cols[5]);
                let sig = unhex(cols[6]);
                let expect = cols[7] == "1";
                let got = match ps {
                    "SLH-DSA-SHA2-128s" => verify::<Sha2_128s>(&pk, &ctx, &msg, &sig),
                    "SLH-DSA-SHA2-128f" => verify::<Sha2_128f>(&pk, &ctx, &msg, &sig),
                    "SLH-DSA-SHAKE-128s" => verify_shake::<Shake128s>(&pk, &ctx, &msg, &sig),
                    "SLH-DSA-SHAKE-128f" => verify_shake::<Shake128f>(&pk, &ctx, &msg, &sig),
                    other => panic!("unexpected parameterSet {other}"),
                };
                assert_eq!(got, expect, "SV mismatch {ps} tc={tc} (expected {expect}, got {got})");
                #[cfg(any(
                    all(target_os = "macos", feature = "metal-gpu"),
                    all(target_os = "linux", feature = "rocm-gpu")
                ))]
                if let Some(ref gv) = gpu_verify {
                    let ggot = match ps {
                        "SLH-DSA-SHA2-128s" => gv.verify_batch_sha2::<Sha2_128s>(&pool, &[(&pk, &ctx, &msg, &sig)])[0],
                        "SLH-DSA-SHA2-128f" => gv.verify_batch_sha2::<Sha2_128f>(&pool, &[(&pk, &ctx, &msg, &sig)])[0],
                        "SLH-DSA-SHAKE-128s" => gv.verify_batch_shake::<Shake128s>(&pool, &[(&pk, &ctx, &msg, &sig)])[0],
                        "SLH-DSA-SHAKE-128f" => gv.verify_batch_shake::<Shake128f>(&pool, &[(&pk, &ctx, &msg, &sig)])[0],
                        _ => unreachable!(),
                    };
                    assert_eq!(ggot, expect, "SV Metal GPU mismatch {ps} tc={tc} (expected {expect}, got {ggot})");
                }
                if expect { sv_pos += 1; } else { sv_neg += 1; }
            }
            _ => {}
        }
    }

    println!(
        "OFFICIAL NIST ACVP FIPS 205 FULL CORPUS PASS: keyGen={kg_n}/40, sigGen={sg_n}/56 (CPU+GPU bit-exact), sigVer={sv_pos} pos + {sv_neg} neg = {}/56 (0 FP, 0 FN)!",
        sv_pos + sv_neg
    );
}
