//! Blockchain batch signing & batch verification benchmark: `mach205` vs multi-threaded `slh-dsa 0.2.0`!
//! Measures apples-to-apples multi-threaded throughput (14T AMP / 10T CPU + Metal GPU) across all 4 Cat-1 sets.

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
    let sps = 1e6 / med;
    println!("{label:48} med={med:8.2} us/sig  (min {min:7.2} us)  | {sps:9.0} ops/s");
}

fn main() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let pool_mt = if cfg!(target_os = "macos") && threads >= 14 {
        FastPool::new_amp(10, 4)
    } else if threads >= 28 {
        FastPool::new(threads - 4)
    } else {
        FastPool::new(threads)
    };
    let pool_1t = FastPool::new(1);
    let msg = b"base-block-tx-payload-32bytes!!!";
    let msgs_16: Vec<&[u8]> = (0..16).map(|_| msg.as_slice()).collect();

    // --- 1. SLH-DSA-SHA2-128s ---
    println!("=== SLH-DSA-SHA2-128s (Batch Sign=16, Batch Verify=256) ===");
    let sk_s = SlhSigningKey::<Sha2_128s>::keygen_parallel([0x11; 16], [0x22; 16], [0x33; 16]);
    let pk_s = sk_s.pk_bytes();
    let sig_s = sk_s.sign_fast_pool(&pool_mt, b"", msg, None, None);
    let slh_sk_s = SlhSk::<slh_dsa::Sha2_128s>::try_from(sk_s.sk_bytes().as_slice()).unwrap();
    let slh_vk_s = SlhVk::<slh_dsa::Sha2_128s>::try_from(pk_s.as_slice()).unwrap();
    let slh_sig_s = slh_dsa::Signature::<slh_dsa::Sha2_128s>::try_from(sig_s.as_slice()).unwrap();

    bench_per_sig("slh-dsa 0.2.0 Sign 1T", 1, 5, || {
        let _ = black_box(slh_sk_s.try_sign_with_context(msg, b"", None).unwrap());
    });
    bench_per_sig("slh-dsa 0.2.0 BatchSign=16 (MT FastPool)", 16, 3, || {
        pool_mt.run_tasks(16, &|_| {
            let _ = black_box(slh_sk_s.try_sign_with_context(msg, b"", None).unwrap());
        });
    });
    bench_per_sig("slh-dsa 0.2.0 Verify 1T", 1, 200, || {
        assert!(black_box(slh_vk_s.try_verify_with_context(msg, b"", &slh_sig_s).is_ok()));
    });
    bench_per_sig("slh-dsa 0.2.0 BatchVerify=256 (MT FastPool)", 256, 15, || {
        pool_mt.run_tasks(256, &|_| {
            assert!(black_box(slh_vk_s.try_verify_with_context(msg, b"", &slh_sig_s).is_ok()));
        });
    });
    let items_s: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = (0..256).map(|_| (&pk_s, &b""[..], &msg[..], sig_s.as_slice())).collect();
    bench_per_sig("mach205 Verify 1T", 1, 200, || {
        assert!(black_box(verify_batch::<Sha2_128s>(&pool_1t, &items_s[..1])[0]));
    });
    bench_per_sig("mach205 BatchVerify=256 (MT FastPool)", 256, 30, || {
        let r = black_box(verify_batch::<Sha2_128s>(&pool_mt, &items_s));
        debug_assert!(r[0]);
    });

    // --- 2. SLH-DSA-SHA2-128f ---
    println!("\n=== SLH-DSA-SHA2-128f (Batch Sign=16, Batch Verify=256) ===");
    let sk_f = SlhSigningKey::<Sha2_128f>::keygen_parallel([0x21; 16], [0x22; 16], [0x23; 16]);
    let pk_f = sk_f.pk_bytes();
    let sig_f = sk_f.sign_fast_pool(&pool_mt, b"", msg, None, None);
    let slh_sk_f = SlhSk::<slh_dsa::Sha2_128f>::try_from(sk_f.sk_bytes().as_slice()).unwrap();
    let slh_vk_f = SlhVk::<slh_dsa::Sha2_128f>::try_from(pk_f.as_slice()).unwrap();
    let slh_sig_f = slh_dsa::Signature::<slh_dsa::Sha2_128f>::try_from(sig_f.as_slice()).unwrap();

    bench_per_sig("slh-dsa 0.2.0 BatchSign=16 (MT FastPool)", 16, 10, || {
        pool_mt.run_tasks(16, &|_| {
            let _ = black_box(slh_sk_f.try_sign_with_context(msg, b"", None).unwrap());
        });
    });
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    if let Ok(gpu) = mach205::gpu_metal::MetalSlhEngine::new() {
        let pool6 = FastPool::new(6);
        bench_per_sig("mach205 Metal GPU BatchSign=16 (stateless)", 16, 20, || {
            let _ = black_box(gpu.sign_batch(&sk_f, &pool6, b"", &msgs_16, None));
        });
    }
    bench_per_sig("slh-dsa 0.2.0 Verify 1T", 1, 100, || {
        assert!(black_box(slh_vk_f.try_verify_with_context(msg, b"", &slh_sig_f).is_ok()));
    });
    bench_per_sig("slh-dsa 0.2.0 BatchVerify=256 (MT FastPool)", 256, 10, || {
        pool_mt.run_tasks(256, &|_| {
            assert!(black_box(slh_vk_f.try_verify_with_context(msg, b"", &slh_sig_f).is_ok()));
        });
    });
    let items_f: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = (0..256).map(|_| (&pk_f, &b""[..], &msg[..], sig_f.as_slice())).collect();
    bench_per_sig("mach205 BatchVerify=256 (MT FastPool)", 256, 20, || {
        let r = black_box(verify_batch::<Sha2_128f>(&pool_mt, &items_f));
        debug_assert!(r[0]);
    });

    // --- 3. SLH-DSA-SHAKE-128s ---
    println!("\n=== SLH-DSA-SHAKE-128s (Batch Sign=16, Batch Verify=256) ===");
    let sk_ks = ShakeSigningKey::<Shake128s>::keygen_parallel([0x31; 16], [0x32; 16], [0x33; 16]);
    let pk_ks = sk_ks.pk_bytes();
    let sig_ks = sk_ks.sign_fast_pool(&pool_mt, b"", msg, None, None);
    let slh_sk_ks = SlhSk::<slh_dsa::Shake128s>::try_from(sk_ks.sk_bytes().as_slice()).unwrap();
    let slh_vk_ks = SlhVk::<slh_dsa::Shake128s>::try_from(pk_ks.as_slice()).unwrap();
    let slh_sig_ks = slh_dsa::Signature::<slh_dsa::Shake128s>::try_from(sig_ks.as_slice()).unwrap();

    bench_per_sig("slh-dsa 0.2.0 BatchSign=16 (MT FastPool)", 16, 2, || {
        pool_mt.run_tasks(16, &|_| {
            let _ = black_box(slh_sk_ks.try_sign_with_context(msg, b"", None).unwrap());
        });
    });
    bench_per_sig("slh-dsa 0.2.0 Verify 1T", 1, 100, || {
        assert!(black_box(slh_vk_ks.try_verify_with_context(msg, b"", &slh_sig_ks).is_ok()));
    });
    bench_per_sig("slh-dsa 0.2.0 BatchVerify=256 (MT FastPool)", 256, 10, || {
        pool_mt.run_tasks(256, &|_| {
            assert!(black_box(slh_vk_ks.try_verify_with_context(msg, b"", &slh_sig_ks).is_ok()));
        });
    });
    let items_ks: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = (0..256).map(|_| (&pk_ks, &b""[..], &msg[..], sig_ks.as_slice())).collect();
    bench_per_sig("mach205 BatchVerify=256 (MT FastPool)", 256, 20, || {
        let r = black_box(verify_batch_shake::<Shake128s>(&pool_mt, &items_ks));
        debug_assert!(r[0]);
    });

    // --- 4. SLH-DSA-SHAKE-128f ---
    println!("\n=== SLH-DSA-SHAKE-128f (Batch Sign=16, Batch Verify=256) ===");
    let sk_kf = ShakeSigningKey::<Shake128f>::keygen_parallel([0x41; 16], [0x42; 16], [0x43; 16]);
    let pk_kf = sk_kf.pk_bytes();
    let sig_kf = sk_kf.sign_fast_pool(&pool_mt, b"", msg, None, None);
    let slh_sk_kf = SlhSk::<slh_dsa::Shake128f>::try_from(sk_kf.sk_bytes().as_slice()).unwrap();
    let slh_vk_kf = SlhVk::<slh_dsa::Shake128f>::try_from(pk_kf.as_slice()).unwrap();
    let slh_sig_kf = slh_dsa::Signature::<slh_dsa::Shake128f>::try_from(sig_kf.as_slice()).unwrap();

    bench_per_sig("slh-dsa 0.2.0 BatchSign=16 (MT FastPool)", 16, 5, || {
        pool_mt.run_tasks(16, &|_| {
            let _ = black_box(slh_sk_kf.try_sign_with_context(msg, b"", None).unwrap());
        });
    });
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    if let Ok(gpu_k) = mach205::gpu_metal_shake::MetalShakeEngine::new() {
        let pool6 = FastPool::new(6);
        let pool10 = FastPool::new(10);
        bench_per_sig("mach205 Metal GPU Sign 1x (stateless)", 1, 80, || {
            let _ = black_box(gpu_k.sign(&sk_kf, &pool10, b"", msg, None, None));
        });
        bench_per_sig("mach205 Metal GPU BatchSign=16 (stateless)", 16, 20, || {
            let _ = black_box(gpu_k.sign_batch(&sk_kf, &pool6, b"", &msgs_16, None));
        });
    }
    bench_per_sig("slh-dsa 0.2.0 Verify 1T", 1, 50, || {
        assert!(black_box(slh_vk_kf.try_verify_with_context(msg, b"", &slh_sig_kf).is_ok()));
    });
    bench_per_sig("slh-dsa 0.2.0 BatchVerify=256 (MT FastPool)", 256, 6, || {
        pool_mt.run_tasks(256, &|_| {
            assert!(black_box(slh_vk_kf.try_verify_with_context(msg, b"", &slh_sig_kf).is_ok()));
        });
    });
    let items_kf: Vec<(&[u8; 32], &[u8], &[u8], &[u8])> = (0..256).map(|_| (&pk_kf, &b""[..], &msg[..], sig_kf.as_slice())).collect();
    bench_per_sig("mach205 BatchVerify=256 (MT FastPool)", 256, 12, || {
        let r = black_box(verify_batch_shake::<Shake128f>(&pool_mt, &items_kf));
        debug_assert!(r[0]);
    });
}
