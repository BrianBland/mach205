use std::hint::black_box;
use std::time::{Duration, Instant};

use mach205::params::{Sha2_128f, Sha2_128s};
use mach205::pool::FastPool;
use mach205::slh::{CachedHypertree, CachedTopTree, SlhSigningKey, verify};
use mach205::slh_shake::{
    CachedHypertreeShake, Shake128f, Shake128s, ShakeSigningKey, verify_shake,
};

fn bench<F: FnMut()>(name: &str, min_dur: Duration, min_iters: usize, mut f: F) {
    for _ in 0..3 {
        f();
    }
    let mut times = Vec::new();
    let start = Instant::now();
    while times.len() < min_iters || start.elapsed() < min_dur {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        if times.len() >= 1000 {
            break;
        }
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[times.len() / 2];
    let min = times[0];
    let p95 = times[((times.len() as f64 * 0.95) as usize).min(times.len() - 1)];
    println!(
        "{name:<48} med={med:7.3} ms  min={min:7.3} ms  p95={p95:7.3} ms  (n={})",
        times.len()
    );
}

fn main() {
    let sk_s = SlhSigningKey::<Sha2_128s>::keygen_parallel([0x11; 16], [0x22; 16], [0x33; 16]);
    let pk_s = sk_s.pk_bytes();
    let cached_s = CachedTopTree::build(&sk_s);
    let msg = b"mach205 FIPS 205 benchmark payload";
    let sig_s = sk_s.sign_single_thread(b"", msg, None);

    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    println!("=== SLH-DSA-SHA2-128s (7,856 B sig) ===");
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        if let Ok(gpu) = mach205::gpu_metal::MetalSlhEngine::new() {
            let pool_gpu = FastPool::new(threads.min(10));
            println!("Metal GPU: {}", gpu.device_name());
            bench("128s Metal GPU + 10T CPU (stateless)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign(&sk_s, &pool_gpu, b"", msg, None, None));
            });
            bench("128s Metal GPU + 10T CPU (+cached top)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign(&sk_s, &pool_gpu, b"", msg, None, Some(&cached_s)));
            });
            let cache_s2 = CachedHypertree::build(&sk_s, 2);
            bench("128s Metal GPU + 10T CPU (+cache depth=2, 8MB)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign_cached(&sk_s, &pool_gpu, b"", msg, None, &cache_s2));
            });
            let pool_batch = FastPool::new(threads.min(6));
            let batch_msgs: Vec<&[u8]> = (0..16).map(|_| msg.as_slice()).collect();
            bench("128s Metal GPU Batch=16 (stateless, /16)", Duration::from_secs(1), 5, || {
                black_box(gpu.sign_batch(&sk_s, &pool_batch, b"", &batch_msgs, None));
            });
            bench("128s Metal GPU Batch=16 (+cached, /16)", Duration::from_secs(1), 5, || {
                black_box(gpu.sign_batch(&sk_s, &pool_batch, b"", &batch_msgs, Some(&cached_s)));
            });
        }
    }
    #[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
    {
        if let Ok(gpu) = mach205::gpu_rocm::RocmSlhEngine::new() {
            let pool_gpu = FastPool::new_pinned(threads.min(24));
            println!("ROCm GPU: {}", gpu.device_name());
            bench("128s ROCm GPU + 24T CPU (stateless)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign(&sk_s, &pool_gpu, b"", msg, None, None));
            });
            bench("128s ROCm GPU + 24T CPU (+cached top)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign(&sk_s, &pool_gpu, b"", msg, None, Some(&cached_s)));
            });
            let cache_s2 = CachedHypertree::build_with_pool(&sk_s, 2, &pool_gpu);
            bench("128s ROCm GPU + 24T CPU (+cache depth=2, 8MB)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign_cached(&sk_s, &pool_gpu, b"", msg, None, &cache_s2));
            });
            let batch_msgs_owned: Vec<Vec<u8>> = (0..16).map(|i| format!("mach205-batch-msg-{i:02}").into_bytes()).collect();
            let batch_msgs: Vec<&[u8]> = batch_msgs_owned.iter().map(|v| v.as_slice()).collect();
            bench("128s ROCm GPU Batch=16 (stateless, /16)", Duration::from_secs(1), 8, || {
                black_box(gpu.sign_batch(&sk_s, &pool_gpu, b"", &batch_msgs, None));
            });
            bench("128s ROCm GPU Batch=16 (+cached, /16)", Duration::from_secs(1), 8, || {
                black_box(gpu.sign_batch(&sk_s, &pool_gpu, b"", &batch_msgs, Some(&cached_s)));
            });
        }
    }

    {
        let pool_s = if cfg!(target_os = "macos") && threads >= 14 {
            FastPool::new_amp(10, 4)
        } else if threads >= 28 {
            FastPool::new(threads - 4)
        } else {
            FastPool::new(threads)
        };
        let tag = if cfg!(target_os = "macos") { "AMP, " } else { "" };
        bench(&format!("128s CPU FastPool ({}T {tag}stateless)", pool_s.num_threads()), Duration::from_secs(1), 15, || {
            black_box(sk_s.sign_fast_pool(&pool_s, b"", msg, None, None));
        });
        bench(&format!("128s CPU FastPool ({}T {tag}+cached top)", pool_s.num_threads()), Duration::from_secs(1), 15, || {
            black_box(sk_s.sign_fast_pool(&pool_s, b"", msg, None, Some(&cached_s)));
        });
    }
    bench("128s CPU 1T", Duration::from_millis(500), 8, || {
        black_box(sk_s.sign_single_thread(b"", msg, None));
    });
    bench("128s Verify (1T)", Duration::from_millis(300), 200, || {
        assert!(black_box(verify::<Sha2_128s>(&pk_s, b"", msg, &sig_s)));
    });

    let sk_f = SlhSigningKey::<Sha2_128f>::keygen_parallel([0x44; 16], [0x55; 16], [0x66; 16]);
    let pk_f = sk_f.pk_bytes();
    let sig_f = sk_f.sign_single_thread(b"", msg, None);

    println!("\n=== SLH-DSA-SHA2-128f (17,088 B sig) ===");
    {
        let pool_f = FastPool::new(if cfg!(target_os = "macos") { threads.min(10) } else { (threads / 2).max(1) });
        bench(&format!("128f CPU FastPool ({}T, stateless)", pool_f.num_threads()), Duration::from_secs(1), 100, || {
            black_box(sk_f.sign_fast_pool(&pool_f, b"", msg, None, None));
        });
    }
    {
        let pool_f = FastPool::new(if cfg!(target_os = "macos") { threads.min(10) } else { (threads / 2).max(1) });
        let cache_f5 = CachedHypertree::build_with_pool(&sk_f, 5, &pool_f);
        bench(&format!("128f CPU FastPool ({}T, +cache d=5, 1.2MB)", pool_f.num_threads()), Duration::from_secs(1), 100, || {
            black_box(sk_f.sign_fast_pool_cached(&pool_f, b"", msg, None, &cache_f5));
        });
    }
    bench("128f CPU 1T", Duration::from_millis(500), 50, || {
        black_box(sk_f.sign_single_thread(b"", msg, None));
    });
    bench("128f Verify (1T)", Duration::from_millis(300), 200, || {
        assert!(black_box(verify::<Sha2_128f>(&pk_f, b"", msg, &sig_f)));
    });

    let sk_ks = ShakeSigningKey::<Shake128s>::keygen_parallel([0x77; 16], [0x88; 16], [0x99; 16]);
    let pk_ks = sk_ks.pk_bytes();
    let sig_ks = sk_ks.sign_single_thread(b"", msg, None);
    let cache_ks1 = CachedHypertreeShake::build(&sk_ks, 1);

    println!("\n=== SLH-DSA-SHAKE-128s (7,856 B sig) ===");
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        if let Ok(gpu_k) = mach205::gpu_metal_shake::MetalShakeEngine::new() {
            let pool_gpu = if threads >= 14 { FastPool::new_amp(10, 4) } else { FastPool::new(threads) };
            println!("Metal GPU (SHAKE): {}", gpu_k.device_name());
            bench("SHAKE-128s Metal GPU + 14T CPU (stateless)", Duration::from_secs(1), 15, || {
                black_box(gpu_k.sign(&sk_ks, &pool_gpu, b"", msg, None, None));
            });
            bench("SHAKE-128s Metal GPU + 14T CPU (+cached top)", Duration::from_secs(1), 15, || {
                black_box(gpu_k.sign(&sk_ks, &pool_gpu, b"", msg, None, Some(&cache_ks1)));
            });
            let cache_ks2 = CachedHypertreeShake::build_with_pool(&sk_ks, 2, &pool_gpu);
            bench("SHAKE-128s Metal GPU + 14T CPU (+cache d=2, 8MB)", Duration::from_secs(1), 15, || {
                black_box(gpu_k.sign(&sk_ks, &pool_gpu, b"", msg, None, Some(&cache_ks2)));
            });
            let pool_batch = FastPool::new(threads.min(6));
            let batch_msgs: Vec<&[u8]> = (0..16).map(|_| msg.as_slice()).collect();
            bench("SHAKE-128s Metal GPU Batch=16 (stateless, /16)", Duration::from_secs(1), 3, || {
                black_box(gpu_k.sign_batch(&sk_ks, &pool_batch, b"", &batch_msgs, None));
            });
        }
    }
    #[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
    {
        if let Ok(gpu_k) = mach205::gpu_rocm::RocmShakeEngine::new() {
            let pool_gpu = FastPool::new_pinned(threads.min(24));
            println!("ROCm GPU (SHAKE): {}", gpu_k.device_name());
            bench("SHAKE-128s ROCm GPU + 24T CPU (stateless)", Duration::from_secs(1), 15, || {
                black_box(gpu_k.sign(&sk_ks, &pool_gpu, b"", msg, None, None));
            });
            bench("SHAKE-128s ROCm GPU + 24T CPU (+cached top)", Duration::from_secs(1), 15, || {
                black_box(gpu_k.sign(&sk_ks, &pool_gpu, b"", msg, None, Some(&cache_ks1)));
            });
            let cache_ks2 = CachedHypertreeShake::build_with_pool(&sk_ks, 2, &pool_gpu);
            bench("SHAKE-128s ROCm GPU + 24T CPU (+cache d=2, 8MB)", Duration::from_secs(1), 15, || {
                black_box(gpu_k.sign(&sk_ks, &pool_gpu, b"", msg, None, Some(&cache_ks2)));
            });
            let batch_msgs_owned: Vec<Vec<u8>> = (0..16).map(|i| format!("mach205-batch-msg-{i:02}").into_bytes()).collect();
            let batch_msgs: Vec<&[u8]> = batch_msgs_owned.iter().map(|v| v.as_slice()).collect();
            bench("SHAKE-128s ROCm GPU Batch=16 (stateless, /16)", Duration::from_secs(1), 5, || {
                black_box(gpu_k.sign_batch(&sk_ks, &pool_gpu, b"", &batch_msgs, None));
            });
        }
    }
    {
        let pool_ks = if cfg!(target_os = "macos") && threads >= 14 {
            FastPool::new_amp(10, 4)
        } else if threads >= 28 {
            FastPool::new(threads - 4)
        } else {
            FastPool::new(threads)
        };
        let tag = if cfg!(target_os = "macos") { "AMP, " } else { "" };
        bench(&format!("SHAKE-128s CPU FastPool ({}T {tag}stateless)", pool_ks.num_threads()), Duration::from_secs(1), 10, || {
            black_box(sk_ks.sign_fast_pool(&pool_ks, b"", msg, None, None));
        });
        bench(&format!("SHAKE-128s CPU FastPool ({}T {tag}+cached top)", pool_ks.num_threads()), Duration::from_secs(1), 10, || {
            black_box(sk_ks.sign_fast_pool(&pool_ks, b"", msg, None, Some(&cache_ks1)));
        });
    }
    bench("SHAKE-128s CPU 1T", Duration::from_millis(500), 4, || {
        black_box(sk_ks.sign_single_thread(b"", msg, None));
    });
    bench("SHAKE-128s Verify (1T)", Duration::from_millis(300), 100, || {
        assert!(black_box(verify_shake::<Shake128s>(&pk_ks, b"", msg, &sig_ks)));
    });

    let sk_kf = ShakeSigningKey::<Shake128f>::keygen_parallel([0xaa; 16], [0xbb; 16], [0xcc; 16]);
    let pk_kf = sk_kf.pk_bytes();
    let sig_kf = sk_kf.sign_single_thread(b"", msg, None);

    println!("\n=== SLH-DSA-SHAKE-128f (17,088 B sig) ===");
    {
        let pool_kf = FastPool::new(if cfg!(target_os = "macos") { threads.min(10) } else { (threads / 2).max(1) });
        let cache_kf5 = CachedHypertreeShake::build_with_pool(&sk_kf, 5, &pool_kf);
        bench(&format!("SHAKE-128f CPU FastPool ({}T, stateless)", pool_kf.num_threads()), Duration::from_secs(1), 50, || {
            black_box(sk_kf.sign_fast_pool(&pool_kf, b"", msg, None, None));
        });
        bench(&format!("SHAKE-128f CPU FastPool ({}T, +cache d=5)", pool_kf.num_threads()), Duration::from_secs(1), 50, || {
            black_box(sk_kf.sign_fast_pool(&pool_kf, b"", msg, None, Some(&cache_kf5)));
        });
    }
    bench("SHAKE-128f CPU 1T", Duration::from_millis(500), 20, || {
        black_box(sk_kf.sign_single_thread(b"", msg, None));
    });
    bench("SHAKE-128f Verify (1T)", Duration::from_millis(300), 100, || {
        assert!(black_box(verify_shake::<Shake128f>(&pk_kf, b"", msg, &sig_kf)));
    });
}
