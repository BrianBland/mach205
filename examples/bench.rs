use std::hint::black_box;
use std::time::{Duration, Instant};

use mach205::params::{Sha2_128f, Sha2_128s};
use mach205::pool::FastPool;
use mach205::slh::{CachedTopTree, SlhSigningKey, verify};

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
    let pool_s = FastPool::new(threads.min(12));
    let pool_f = FastPool::new(threads.min(10));

    println!("=== SLH-DSA-SHA2-128s (7,856 B sig) ===");
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        if let Ok(gpu) = mach205::gpu_metal::MetalSlhEngine::new() {
            let pool_gpu = FastPool::new(threads.min(6));
            println!("Metal GPU: {}", gpu.device_name());
            bench("128s Metal GPU + 6T CPU (stateless)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign(&sk_s, &pool_gpu, b"", msg, None, None));
            });
            bench("128s Metal GPU + 6T CPU (+cached top)", Duration::from_secs(1), 20, || {
                black_box(gpu.sign(&sk_s, &pool_gpu, b"", msg, None, Some(&cached_s)));
            });
        }
    }

    bench(&format!("128s CPU FastPool ({}T, stateless)", pool_s.num_threads()), Duration::from_secs(1), 15, || {
        black_box(sk_s.sign_fast_pool(&pool_s, b"", msg, None, None));
    });
    bench(&format!("128s CPU FastPool ({}T, +cached top)", pool_s.num_threads()), Duration::from_secs(1), 15, || {
        black_box(sk_s.sign_fast_pool(&pool_s, b"", msg, None, Some(&cached_s)));
    });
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
    bench(&format!("128f CPU FastPool ({}T, stateless)", pool_f.num_threads()), Duration::from_secs(1), 100, || {
        black_box(sk_f.sign_fast_pool(&pool_f, b"", msg, None, None));
    });
    bench("128f CPU 1T", Duration::from_millis(500), 50, || {
        black_box(sk_f.sign_single_thread(b"", msg, None));
    });
    bench("128f Verify (1T)", Duration::from_millis(300), 200, || {
        assert!(black_box(verify::<Sha2_128f>(&pk_f, b"", msg, &sig_f)));
    });
}
