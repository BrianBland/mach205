//! Benchmark for `mach205::lean_sphincs` (`leanSPHINCS:160-v1`).
//!
//! Run CPU: `cargo run --release --example bench_lean_sphincs`
//! Run Metal GPU (macOS): `cargo run --release --features metal-gpu --example bench_lean_sphincs`

use mach205::lean_sphincs::{
    CacheDepth, HypertreeCache, MSG_LEN, Profile, SEED_LEN, VerifyItem, keygen, sign, sign_cached,
    verify, verify_batch,
};
use mach205::pool::{FastPool, promote_current_thread_pcore};
use std::time::Instant;

fn stats_us(mut xs: Vec<f64>) -> (f64, f64, f64) {
    xs.sort_by(|a, b| a.total_cmp(b));
    let min = xs[0];
    let med = xs[xs.len() / 2];
    let p95 = xs[((xs.len() - 1) as f64 * 0.95) as usize];
    (med, min, p95)
}

fn main() {
    promote_current_thread_pcore();
    let mut seed = [0u8; SEED_LEN];
    for (i, b) in seed.iter_mut().enumerate() {
        *b = (i as u8).wrapping_add(0x80);
    }
    let mut msg = [0u8; MSG_LEN];
    for (i, b) in msg.iter_mut().enumerate() {
        *b = (i as u8).wrapping_add(0xa0);
    }

    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let sign_threads = if cfg!(target_os = "macos") {
        cpus.saturating_sub(4).max(1)
    } else {
        cpus.min(28)
    };
    let pool = FastPool::new(sign_threads);

    println!("=== mach205::lean_sphincs (leanSPHINCS:160-v1) Benchmark ===");
    let t0 = Instant::now();
    let (pk, sk) = keygen(&seed, Profile::Standard, None);
    println!("CPU 1T keygen(b=10): {:7.2} ms", t0.elapsed().as_secs_f64() * 1e3);

    let t0 = Instant::now();
    let (pk_mt, _) = keygen(&seed, Profile::Standard, Some(&pool));
    assert_eq!(pk.bytes, pk_mt.bytes);
    println!(
        "CPU {sign_threads}T keygen(b=10): {:7.2} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );

    let mut ts = Vec::new();
    for i in 0..7u8 {
        msg[0] = i.wrapping_add(0xa0);
        let t = Instant::now();
        let sig = sign(&sk, &msg, None).unwrap();
        ts.push(t.elapsed().as_secs_f64() * 1e6);
        assert!(verify(&pk.bytes, &msg, &sig));
    }
    let (med, min, p95) = stats_us(ts);
    println!("CPU 1T sign(b=10):   med={:.2} ms | min={:.2} ms | p95={:.2} ms", med / 1e3, min / 1e3, p95 / 1e3);

    let mut ts = Vec::new();
    for i in 0..21u8 {
        msg[0] = i.wrapping_add(0xa0);
        let t = Instant::now();
        let sig = sign(&sk, &msg, Some(&pool)).unwrap();
        ts.push(t.elapsed().as_secs_f64() * 1e6);
        assert!(verify(&pk.bytes, &msg, &sig));
    }
    let (med, min, p95) = stats_us(ts);
    println!("CPU {sign_threads}T sign(b=10):   med={med:.1} us | min={min:.1} us | p95={p95:.1} us");

    let cache_d2 = HypertreeCache::build_cpu(&sk, CacheDepth::D2, &pool);
    let mut ts = Vec::new();
    for i in 0..21u8 {
        msg[0] = i.wrapping_add(0xa0);
        let t = Instant::now();
        let sig = sign_cached(&sk, &cache_d2, &msg, &pool).unwrap();
        ts.push(t.elapsed().as_secs_f64() * 1e6);
        assert!(verify(&pk.bytes, &msg, &sig));
    }
    let (med, min, p95) = stats_us(ts);
    println!(
        "CPU {sign_threads}T sign(+d2):    med={med:.1} us | min={min:.1} us | p95={p95:.1} us ({:.2} MB)",
        cache_d2.memory_bytes() as f64 / (1024.0 * 1024.0)
    );

    let sig = sign(&sk, &msg, Some(&pool)).unwrap();
    let mut ts = Vec::new();
    for _ in 0..100 {
        let t = Instant::now();
        assert!(verify(&pk.bytes, &msg, &sig));
        ts.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let (med, min, p95) = stats_us(ts);
    println!("CPU 1T verify:       med={med:.1} us | min={min:.1} us | p95={p95:.1} us");

    let batch_n = 1024usize;
    let items: Vec<VerifyItem<'_>> = (0..batch_n)
        .map(|_| VerifyItem {
            pk: &pk.bytes,
            msg: &msg,
            sig: &sig,
        })
        .collect();
    let _ = verify_batch(&items, &pool);
    let t0 = Instant::now();
    let v = verify_batch(&items, &pool);
    assert!(v.iter().all(|&ok| ok));
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "CPU {sign_threads}T verify_batch({batch_n}): {:.1}k sigs/s ({:.2} us/sig)",
        (batch_n as f64 / elapsed) / 1e3,
        elapsed * 1e6 / batch_n as f64
    );

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    {
        use mach205::lean_sphincs::gpu_metal::MetalLeanEngine;
        let eng = MetalLeanEngine::new().expect("Metal GPU");
        println!("\n--- Metal GPU ({}) ---", eng.device_name());
        let t0 = Instant::now();
        let (pk_g, sk_g) = eng.keygen(&seed, Profile::Standard);
        assert_eq!(pk_g.bytes, pk.bytes);
        println!("GPU keygen(b=10):    {:7.2} ms", t0.elapsed().as_secs_f64() * 1e3);

        let mut gmsg = msg;
        let mut ts = Vec::new();
        for i in 0..21u8 {
            gmsg[0] = i.wrapping_add(0xa0);
            let t = Instant::now();
            let s = eng.sign(&sk_g, &gmsg, &pool).unwrap();
            ts.push(t.elapsed().as_secs_f64() * 1e6);
            assert!(verify(&pk_g.bytes, &gmsg, &s));
        }
        let (med, min, p95) = stats_us(ts);
        println!("GPU sign(stateless): med={med:.1} us | min={min:.1} us | p95={p95:.1} us");

        let cache_d3 = eng.build_cache(&sk_g, CacheDepth::D3, &pool);
        let mut ts = Vec::new();
        for i in 0..21u8 {
            gmsg[0] = i.wrapping_add(0xa0);
            let t = Instant::now();
            let s = eng.sign_cached(&sk_g, &cache_d3, &gmsg, &pool).unwrap();
            ts.push(t.elapsed().as_secs_f64() * 1e6);
            assert!(verify(&pk_g.bytes, &gmsg, &s));
        }
        let (med, min, p95) = stats_us(ts);
        println!(
            "GPU sign(+d3):       med={med:.1} us | min={min:.1} us | p95={p95:.1} us ({:.1} MB)",
            cache_d3.memory_bytes() as f64 / (1024.0 * 1024.0)
        );

        let v = eng.verify_batch(&items, Some(&pool));
        assert!(v.iter().all(|&ok| ok));
        let t0 = Instant::now();
        let v = eng.verify_batch(&items, Some(&pool));
        assert!(v.iter().all(|&ok| ok));
        let elapsed = t0.elapsed().as_secs_f64();
        println!(
            "GPU verify_batch({batch_n}): {:.1}k sigs/s ({:.2} us/sig)",
            (batch_n as f64 / elapsed) / 1e3,
            elapsed * 1e6 / batch_n as f64
        );
    }
}
