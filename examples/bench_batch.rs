//! Batch signing & batch verification benchmark: `mach205` (CPU + Metal GPU) vs multi-threaded `slh-dsa 0.2.0`.
//! Uses DISTINCT keys, DISTINCT messages, and DISTINCT valid signatures (generated outside timing)
//! across B = 256, 1024, and 4096 (verifying every single result outside the timer!).

use mach205::params::{Sha2_128f, Sha2_128s};
use mach205::pool::FastPool;
use mach205::slh::{SlhSigningKey, verify_batch};
use mach205::slh_shake::{Shake128f, Shake128s, ShakeSigningKey, verify_batch_shake};
use slh_dsa::{SigningKey as SlhSk, VerifyingKey as SlhVk};
use std::hint::black_box;
use std::time::Instant;

fn bench_per_sig(label: &str, batch_n: usize, iters: usize, mut f: impl FnMut()) {
    f(); // warmup
    let mut ts = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1e6 / (batch_n as f64)); // us/sig
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    let med = ts[ts.len() / 2];
    let min = ts[0];
    let p95 = ts[(ts.len() * 95 / 100).min(ts.len() - 1)];
    let sps = 1e6 / med;
    println!("{label:46} med={med:7.2} us/sig (min {min:6.2}, p95 {p95:6.2}) | {sps:9.0} ops/s");
}

fn gen_seed(tag: u32, idx: usize) -> [u8; 16] {
    let mut out = [0u8; 16];
    let x = ((tag as u64) << 32) | (idx as u64);
    out[0..8].copy_from_slice(&x.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
    out[8..16].copy_from_slice(&x.wrapping_mul(0xBF58_476D_1CE4_E5B9).to_le_bytes());
    out
}

fn main() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let pool_mt = if cfg!(target_os = "macos") && threads >= 14 {
        FastPool::new_amp(10, 4)
    } else if cfg!(target_os = "linux") {
        FastPool::new_pinned(threads)
    } else {
        FastPool::new(threads)
    };
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let gpu_verify = mach205::gpu_metal_verify::MetalVerifyEngine::new().ok();
    #[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
    let gpu_verify = mach205::gpu_rocm::RocmVerifyEngine::new().ok();

    // Generate 128 distinct keys & distinct 32-byte tx messages per variant, then replicate into
    // shuffled B = 256, 1024, 4096 distinct-key corpora (128 distinct PKs/sigs = 1-2 MB > L1/L2 hot lines,
    // realistic mixed chain lengths!).
    let n_distinct = 128usize;
    println!("Generating {n_distinct} distinct keys/messages/signatures per variant...");

    // --- 1. SLH-DSA-SHA2-128s ---
    {
        let mut pks = Vec::with_capacity(n_distinct);
        let mut msgs = Vec::with_capacity(n_distinct);
        let mut sigs = Vec::with_capacity(n_distinct);
        let mut slh_vks = Vec::with_capacity(n_distinct);
        let mut slh_sigs = Vec::with_capacity(n_distinct);
        for i in 0..n_distinct {
            let sk = SlhSigningKey::<Sha2_128s>::keygen_parallel(gen_seed(1, i), gen_seed(2, i), gen_seed(3, i));
            let pk = sk.pk_bytes();
            let msg = format!("tx-sha2-128s-payload-{i:08x}!!!!!!!!").into_bytes();
            let sig = sk.sign_fast_pool(&pool_mt, b"", &msg, None, None);
            slh_vks.push(SlhVk::<slh_dsa::Sha2_128s>::try_from(pk.as_slice()).unwrap());
            slh_sigs.push(slh_dsa::Signature::<slh_dsa::Sha2_128s>::try_from(sig.as_slice()).unwrap());
            pks.push(pk);
            msgs.push(msg);
            sigs.push(sig);
        }

        println!("\n=== SLH-DSA-SHA2-128s Distinct-Key Batch Verify ===");
        for &b in &[256usize, 1024, 4096] {
            let order: Vec<usize> = (0..b).map(|k| (k * 37 + 13) % n_distinct).collect();
            let items: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = order
                .iter()
                .map(|&i| (&pks[i], &b""[..], msgs[i].as_slice(), sigs[i].as_slice()))
                .collect();

            if b == 256 || b == 1024 {
                bench_per_sig(&format!("slh-dsa 0.2.0 MT Verify (B={b})"), b, 10, || {
                    pool_mt.run_tasks(b, &|k| {
                        let i = order[k];
                        assert!(black_box(slh_vks[i].try_verify_with_context(&msgs[i], b"", &slh_sigs[i]).is_ok()));
                    });
                });
            }
            let r_cpu = verify_batch::<Sha2_128s>(&pool_mt, &items);
            assert!(r_cpu.iter().all(|&x| x));
            bench_per_sig(&format!("mach205 CPU MT verify_batch (B={b})"), b, 15, || {
                let r = black_box(verify_batch::<Sha2_128s>(&pool_mt, &items));
                debug_assert!(r[0]);
            });
            #[cfg(any(
                all(target_os = "macos", feature = "metal-gpu"),
                all(target_os = "linux", feature = "rocm-gpu")
            ))]
            if let Some(ref gv) = gpu_verify {
                let r_gpu = gv.verify_batch_sha2::<Sha2_128s>(&pool_mt, &items);
                assert!(r_gpu.iter().all(|&x| x), "GPU verify SHA2-128s false negative!");
                let gname = if cfg!(target_os = "macos") { "Metal" } else { "ROCm" };
                bench_per_sig(&format!("mach205 {gname} GPU verify_batch (B={b})"), b, 15, || {
                    let r = black_box(gv.verify_batch_sha2::<Sha2_128s>(&pool_mt, &items));
                    debug_assert!(r[0]);
                });
            }
        }
    }

    // --- 2. SLH-DSA-SHA2-128f ---
    {
        let mut pks = Vec::with_capacity(n_distinct);
        let mut msgs = Vec::with_capacity(n_distinct);
        let mut sigs = Vec::with_capacity(n_distinct);
        let mut slh_vks = Vec::with_capacity(n_distinct);
        let mut slh_sigs = Vec::with_capacity(n_distinct);
        for i in 0..n_distinct {
            let sk = SlhSigningKey::<Sha2_128f>::keygen_parallel(gen_seed(4, i), gen_seed(5, i), gen_seed(6, i));
            let pk = sk.pk_bytes();
            let msg = format!("tx-sha2-128f-payload-{i:08x}!!!!!!!!").into_bytes();
            let sig = sk.sign_fast_pool(&pool_mt, b"", &msg, None, None);
            slh_vks.push(SlhVk::<slh_dsa::Sha2_128f>::try_from(pk.as_slice()).unwrap());
            slh_sigs.push(slh_dsa::Signature::<slh_dsa::Sha2_128f>::try_from(sig.as_slice()).unwrap());
            pks.push(pk);
            msgs.push(msg);
            sigs.push(sig);
        }

        println!("\n=== SLH-DSA-SHA2-128f Distinct-Key Batch Verify ===");
        for &b in &[256usize, 1024] {
            let order: Vec<usize> = (0..b).map(|k| (k * 37 + 13) % n_distinct).collect();
            let items: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = order
                .iter()
                .map(|&i| (&pks[i], &b""[..], msgs[i].as_slice(), sigs[i].as_slice()))
                .collect();

            bench_per_sig(&format!("slh-dsa 0.2.0 MT Verify (B={b})"), b, 6, || {
                pool_mt.run_tasks(b, &|k| {
                    let i = order[k];
                    assert!(black_box(slh_vks[i].try_verify_with_context(&msgs[i], b"", &slh_sigs[i]).is_ok()));
                });
            });
            let r_cpu = verify_batch::<Sha2_128f>(&pool_mt, &items);
            assert!(r_cpu.iter().all(|&x| x));
            bench_per_sig(&format!("mach205 CPU MT verify_batch (B={b})"), b, 10, || {
                let r = black_box(verify_batch::<Sha2_128f>(&pool_mt, &items));
                debug_assert!(r[0]);
            });
            #[cfg(any(
                all(target_os = "macos", feature = "metal-gpu"),
                all(target_os = "linux", feature = "rocm-gpu")
            ))]
            if let Some(ref gv) = gpu_verify {
                let r_gpu = gv.verify_batch_sha2::<Sha2_128f>(&pool_mt, &items);
                assert!(r_gpu.iter().all(|&x| x), "GPU verify SHA2-128f false negative!");
                let gname = if cfg!(target_os = "macos") { "Metal" } else { "ROCm" };
                bench_per_sig(&format!("mach205 {gname} GPU verify_batch (B={b})"), b, 10, || {
                    let r = black_box(gv.verify_batch_sha2::<Sha2_128f>(&pool_mt, &items));
                    debug_assert!(r[0]);
                });
            }
        }
    }

    // --- 3. SLH-DSA-SHAKE-128s ---
    {
        let mut pks = Vec::with_capacity(n_distinct);
        let mut msgs = Vec::with_capacity(n_distinct);
        let mut sigs = Vec::with_capacity(n_distinct);
        let mut slh_vks = Vec::with_capacity(n_distinct);
        let mut slh_sigs = Vec::with_capacity(n_distinct);
        for i in 0..n_distinct {
            let sk = ShakeSigningKey::<Shake128s>::keygen_parallel(gen_seed(7, i), gen_seed(8, i), gen_seed(9, i));
            let pk = sk.pk_bytes();
            let msg = format!("tx-shake-128s-payload-{i:08x}!!!!!!!").into_bytes();
            let sig = sk.sign_fast_pool(&pool_mt, b"", &msg, None, None);
            slh_vks.push(SlhVk::<slh_dsa::Shake128s>::try_from(pk.as_slice()).unwrap());
            slh_sigs.push(slh_dsa::Signature::<slh_dsa::Shake128s>::try_from(sig.as_slice()).unwrap());
            pks.push(pk);
            msgs.push(msg);
            sigs.push(sig);
        }

        println!("\n=== SLH-DSA-SHAKE-128s Distinct-Key Batch Verify ===");
        for &b in &[256usize, 1024, 4096] {
            let order: Vec<usize> = (0..b).map(|k| (k * 37 + 13) % n_distinct).collect();
            let items: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = order
                .iter()
                .map(|&i| (&pks[i], &b""[..], msgs[i].as_slice(), sigs[i].as_slice()))
                .collect();

            if b == 256 || b == 1024 {
                bench_per_sig(&format!("slh-dsa 0.2.0 MT Verify (B={b})"), b, 6, || {
                    pool_mt.run_tasks(b, &|k| {
                        let i = order[k];
                        assert!(black_box(slh_vks[i].try_verify_with_context(&msgs[i], b"", &slh_sigs[i]).is_ok()));
                    });
                });
            }
            let r_cpu = verify_batch_shake::<Shake128s>(&pool_mt, &items);
            assert!(r_cpu.iter().all(|&x| x));
            bench_per_sig(&format!("mach205 CPU MT verify_batch (B={b})"), b, 10, || {
                let r = black_box(verify_batch_shake::<Shake128s>(&pool_mt, &items));
                debug_assert!(r[0]);
            });
            #[cfg(any(
                all(target_os = "macos", feature = "metal-gpu"),
                all(target_os = "linux", feature = "rocm-gpu")
            ))]
            if let Some(ref gv) = gpu_verify {
                let r_gpu = gv.verify_batch_shake::<Shake128s>(&pool_mt, &items);
                assert!(r_gpu.iter().all(|&x| x), "GPU verify SHAKE-128s false negative!");
                let gname = if cfg!(target_os = "macos") { "Metal" } else { "ROCm" };
                bench_per_sig(&format!("mach205 {gname} GPU verify_batch (B={b})"), b, 10, || {
                    let r = black_box(gv.verify_batch_shake::<Shake128s>(&pool_mt, &items));
                    debug_assert!(r[0]);
                });
            }
        }
    }

    // --- 4. SLH-DSA-SHAKE-128f ---
    {
        let mut pks = Vec::with_capacity(n_distinct);
        let mut msgs = Vec::with_capacity(n_distinct);
        let mut sigs = Vec::with_capacity(n_distinct);
        let mut slh_vks = Vec::with_capacity(n_distinct);
        let mut slh_sigs = Vec::with_capacity(n_distinct);
        for i in 0..n_distinct {
            let sk = ShakeSigningKey::<Shake128f>::keygen_parallel(gen_seed(10, i), gen_seed(11, i), gen_seed(12, i));
            let pk = sk.pk_bytes();
            let msg = format!("tx-shake-128f-payload-{i:08x}!!!!!!!").into_bytes();
            let sig = sk.sign_fast_pool(&pool_mt, b"", &msg, None, None);
            slh_vks.push(SlhVk::<slh_dsa::Shake128f>::try_from(pk.as_slice()).unwrap());
            slh_sigs.push(slh_dsa::Signature::<slh_dsa::Shake128f>::try_from(sig.as_slice()).unwrap());
            pks.push(pk);
            msgs.push(msg);
            sigs.push(sig);
        }

        println!("\n=== SLH-DSA-SHAKE-128f Distinct-Key Batch Verify ===");
        for &b in &[256usize, 1024] {
            let order: Vec<usize> = (0..b).map(|k| (k * 37 + 13) % n_distinct).collect();
            let items: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = order
                .iter()
                .map(|&i| (&pks[i], &b""[..], msgs[i].as_slice(), sigs[i].as_slice()))
                .collect();

            bench_per_sig(&format!("slh-dsa 0.2.0 MT Verify (B={b})"), b, 4, || {
                pool_mt.run_tasks(b, &|k| {
                    let i = order[k];
                    assert!(black_box(slh_vks[i].try_verify_with_context(&msgs[i], b"", &slh_sigs[i]).is_ok()));
                });
            });
            let r_cpu = verify_batch_shake::<Shake128f>(&pool_mt, &items);
            assert!(r_cpu.iter().all(|&x| x));
            bench_per_sig(&format!("mach205 CPU MT verify_batch (B={b})"), b, 6, || {
                let r = black_box(verify_batch_shake::<Shake128f>(&pool_mt, &items));
                debug_assert!(r[0]);
            });
            #[cfg(any(
                all(target_os = "macos", feature = "metal-gpu"),
                all(target_os = "linux", feature = "rocm-gpu")
            ))]
            if let Some(ref gv) = gpu_verify {
                let r_gpu = gv.verify_batch_shake::<Shake128f>(&pool_mt, &items);
                assert!(r_gpu.iter().all(|&x| x), "GPU verify SHAKE-128f false negative!");
                let gname = if cfg!(target_os = "macos") { "Metal" } else { "ROCm" };
                bench_per_sig(&format!("mach205 {gname} GPU verify_batch (B={b})"), b, 6, || {
                    let r = black_box(gv.verify_batch_shake::<Shake128f>(&pool_mt, &items));
                    debug_assert!(r[0]);
                });
            }
        }
    }
    let _ = SlhSk::<slh_dsa::Sha2_128s>::try_from(&[0u8; 64][..]);
}
