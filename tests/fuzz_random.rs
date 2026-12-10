//! OS-CSPRNG randomized differential fuzz suite against `fips205 0.5.0` and `slh-dsa 0.2.0`.
//! Uses real OS entropy (`/dev/urandom` on Unix, with timestamp/PID fallback) on every run —
//! covering random keys, random message sizes (0 B..16 KB), random contexts (0..=255 B plus
//! rejected 256 B), random hedged `opt_rand`, CPU 1T / FastPool / `CachedHypertree` / `verify_batch`,
//! Metal GPU (including batch chunk boundaries 1, 16, 17), and structural tamper mutations!

use fips205::traits::{SerDes, Signer as FipsSigner, Verifier as FipsVerifier};
use mach205::params::{Sha2_128f, Sha2_128s, VerifyItem};
use mach205::pool::FastPool;
use mach205::slh::{CachedHypertree, SlhSigningKey, verify, verify_batch};
use mach205::slh_shake::{
    CachedHypertreeShake, Shake128f, Shake128s, ShakeSigningKey, verify_batch_shake, verify_shake,
};
use slh_dsa::{SigningKey as SlhDsaSk, VerifyingKey as SlhDsaVk};
use std::io::Read;

struct OsRng {
    state: u64,
}

impl OsRng {
    fn from_os() -> Self {
        let mut buf = [0u8; 8];
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let _ = f.read_exact(&mut buf);
        } else {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15);
            buf = (t ^ (std::process::id() as u64)).to_le_bytes();
        }
        let s = u64::from_le_bytes(buf);
        Self { state: if s == 0 { 0xCAFE_BABE_DEAD_BEEF } else { s } }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn fill(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        self.fill(&mut v);
        v
    }

    fn arr16(&mut self) -> [u8; 16] {
        let mut a = [0u8; 16];
        self.fill(&mut a);
        a
    }
}

#[test]
fn os_random_fuzz_all_four_cat1_variants() {
    let mut rng = OsRng::from_os();
    let pool = FastPool::new(8);

    // 1. SLH-DSA-SHA2-128s (random keys, random messages up to 16 KB, ctx 0..=255, hedged + det)
    for case in 0..8usize {
        let sk_seed = rng.arr16();
        let sk_prf = rng.arr16();
        let pk_seed = rng.arr16();
        let sk = SlhSigningKey::<Sha2_128s>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let pk = sk.pk_bytes();

        let fsk = fips205::slh_dsa_sha2_128s::PrivateKey::try_from_bytes(sk.sk_bytes()).unwrap();
        let fpk = fips205::slh_dsa_sha2_128s::PublicKey::try_from_bytes(pk).unwrap();

        let msg_len = match case {
            0 => 0,
            1 => 16_384,
            _ => (rng.next_u64() % 4096) as usize,
        };
        let ctx_len = match case {
            0 => 0,
            1 => 255, // exact FIPS 205 upper boundary!
            _ => (rng.next_u64() % 256) as usize,
        };
        let msg = rng.bytes(msg_len);
        let ctx = rng.bytes(ctx_len);

        let sig_fast = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);
        let fips_sig = fsk.try_sign(&msg, &ctx, false).unwrap();
        assert_eq!(sig_fast.as_slice(), fips_sig.as_slice(), "SHA2-128s fips205 mismatch (case {case})");

        let slh_sk = SlhDsaSk::<slh_dsa::Sha2_128s>::try_from(sk.sk_bytes().as_slice()).unwrap();
        let slh_sig = slh_sk.try_sign_with_context(&msg, &ctx, None).unwrap();
        assert_eq!(sig_fast.as_slice(), slh_sig.to_bytes().as_slice(), "SHA2-128s slh-dsa mismatch");
        assert!(fpk.verify(&msg, &sig_fast.clone().try_into().unwrap(), &ctx));
        assert!(verify::<Sha2_128s>(&pk, &ctx, &msg, &sig_fast));

        // Boundary: ctx len 256 must be rejected by verify
        let bad_ctx = vec![0u8; 256];
        assert!(!verify::<Sha2_128s>(&pk, &bad_ctx, &msg, &sig_fast));

        // Structural tamper fuzzing: flip a random bit in R, FORS, WOTS, and Merkle auth
        for &(lo, hi) in &[(0usize, 16usize), (16, 2928), (2928, 3488), (3488, 7856)] {
            let mut bad = sig_fast.clone();
            let pos = lo + (rng.next_u64() as usize) % (hi - lo);
            bad[pos] ^= 1u8 << (rng.next_u64() % 8);
            assert!(!verify::<Sha2_128s>(&pk, &ctx, &msg, &bad));
        }

        // Hedged random opt_rand matches single-thread & verifies in fips205 + slh-dsa!
        let opt = rng.arr16();
        let hedged = sk.sign_fast_pool(&pool, &ctx, &msg, Some(opt), None);
        assert_eq!(hedged, sk.sign_single_thread(&ctx, &msg, Some(opt)));
        assert!(fpk.verify(&msg, &hedged.clone().try_into().unwrap(), &ctx));
        let slh_vk = SlhDsaVk::<slh_dsa::Sha2_128s>::try_from(pk.as_slice()).unwrap();
        let slh_h = slh_dsa::Signature::<slh_dsa::Sha2_128s>::try_from(hedged.as_slice()).unwrap();
        assert!(slh_vk.try_verify_with_context(&msg, &ctx, &slh_h).is_ok());
    }

    // 2. SLH-DSA-SHA2-128f (32 random keys/msgs/contexts + verify_batch + CachedHypertree d=4)
    let mut batch_pks = Vec::new();
    let mut batch_ctxs = Vec::new();
    let mut batch_msgs = Vec::new();
    let mut batch_sigs = Vec::new();
    for case in 0..32usize {
        let sk_seed = rng.arr16();
        let sk_prf = rng.arr16();
        let pk_seed = rng.arr16();
        let sk = SlhSigningKey::<Sha2_128f>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let pk = sk.pk_bytes();
        let fsk = fips205::slh_dsa_sha2_128f::PrivateKey::try_from_bytes(sk.sk_bytes()).unwrap();
        let _ = fips205::slh_dsa_sha2_128f::PublicKey::try_from_bytes(pk).unwrap();

        let mlen = if case == 0 { 0 } else { (rng.next_u64() % 2048) as usize };
        let clen = if case == 1 { 255 } else { (rng.next_u64() % 64) as usize };
        let msg = rng.bytes(mlen);
        let ctx = rng.bytes(clen);
        let sig = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);
        assert_eq!(sig.as_slice(), fsk.try_sign(&msg, &ctx, false).unwrap().as_slice());
        if case == 0 {
            let cache = CachedHypertree::build_with_pool(&sk, 4, &pool);
            assert_eq!(sk.sign_fast_pool_cached(&pool, &ctx, &msg, None, &cache), sig);
        }
        batch_pks.push(pk);
        batch_ctxs.push(ctx);
        batch_msgs.push(msg);
        batch_sigs.push(sig);
    }
    // Tamper 1 signature in the batch and check verify_batch catches it exactly!
    batch_sigs[17][500] ^= 0x80;
    let items: Vec<VerifyItem<'_>> = (0..32)
        .map(|i| (&batch_pks[i], batch_ctxs[i].as_slice(), batch_msgs[i].as_slice(), batch_sigs[i].as_slice()))
        .collect();
    let results = verify_batch::<Sha2_128f>(&pool, &items);
    for (i, &ok) in results.iter().enumerate() {
        assert_eq!(ok, i != 17, "verify_batch mismatch at {i}");
    }

    // 3. SLH-DSA-SHAKE-128s (6 random keys/msgs/contexts, including ctx=255)
    for case in 0..6usize {
        let sk_seed = rng.arr16();
        let sk_prf = rng.arr16();
        let pk_seed = rng.arr16();
        let sk = ShakeSigningKey::<Shake128s>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let pk = sk.pk_bytes();
        let fsk = fips205::slh_dsa_shake_128s::PrivateKey::try_from_bytes(sk.sk_bytes()).unwrap();
        let _ = fips205::slh_dsa_shake_128s::PublicKey::try_from_bytes(pk).unwrap();
        let mlen = if case == 0 { 0 } else { (rng.next_u64() % 4096) as usize };
        let clen = if case == 1 { 255 } else { (rng.next_u64() % 128) as usize };
        let msg = rng.bytes(mlen);
        let ctx = rng.bytes(clen);
        let sig = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);
        assert_eq!(sig.as_slice(), fsk.try_sign(&msg, &ctx, false).unwrap().as_slice());
        assert!(verify_shake::<Shake128s>(&pk, &ctx, &msg, &sig));
    }

    // 4. SLH-DSA-SHAKE-128f (24 random keys/msgs + verify_batch_shake + CachedHypertreeShake d=4)
    let mut k_pks = Vec::new();
    let mut k_ctxs = Vec::new();
    let mut k_msgs = Vec::new();
    let mut k_sigs = Vec::new();
    for case in 0..24usize {
        let sk_seed = rng.arr16();
        let sk_prf = rng.arr16();
        let pk_seed = rng.arr16();
        let sk = ShakeSigningKey::<Shake128f>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let pk = sk.pk_bytes();
        let fsk = fips205::slh_dsa_shake_128f::PrivateKey::try_from_bytes(sk.sk_bytes()).unwrap();
        let _ = fips205::slh_dsa_shake_128f::PublicKey::try_from_bytes(pk).unwrap();
        let mlen = (rng.next_u64() % 2048) as usize;
        let clen = (rng.next_u64() % 64) as usize;
        let msg = rng.bytes(mlen);
        let ctx = rng.bytes(clen);
        let sig = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);
        assert_eq!(sig.as_slice(), fsk.try_sign(&msg, &ctx, false).unwrap().as_slice());
        if case == 0 {
            let cache = CachedHypertreeShake::build_with_pool(&sk, 4, &pool);
            assert_eq!(sk.sign_fast_pool(&pool, &ctx, &msg, None, Some(&cache)), sig);
        }
        k_pks.push(pk);
        k_ctxs.push(ctx);
        k_msgs.push(msg);
        k_sigs.push(sig);
    }
    k_sigs[11][1234] ^= 0x01;
    let k_items: Vec<VerifyItem<'_>> = (0..24)
        .map(|i| (&k_pks[i], k_ctxs[i].as_slice(), k_msgs[i].as_slice(), k_sigs[i].as_slice()))
        .collect();
    let k_res = verify_batch_shake::<Shake128f>(&pool, &k_items);
    for (i, &ok) in k_res.iter().enumerate() {
        assert_eq!(ok, i != 11, "verify_batch_shake mismatch at {i}");
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
fn os_random_fuzz_metal_gpu_chunk_boundaries() {
    use mach205::gpu_metal::MetalSlhEngine;
    use mach205::gpu_metal_shake::MetalShakeEngine;

    let mut rng = OsRng::from_os();
    let gpu_sha2 = MetalSlhEngine::new().expect("MetalSlhEngine must initialize on macOS GPU");
    let gpu_shake = MetalShakeEngine::new().expect("MetalShakeEngine must initialize on macOS GPU");
    let pool10 = FastPool::new(10);

    // Test chunk boundary batch sizes 1, 16, 17 with distinct OS-random messages!
    let sk_s = SlhSigningKey::<Sha2_128s>::keygen_parallel(rng.arr16(), rng.arr16(), rng.arr16());
    let sk_ks = ShakeSigningKey::<Shake128s>::keygen_parallel(rng.arr16(), rng.arr16(), rng.arr16());
    let msgs_owned: Vec<Vec<u8>> = (0..17).map(|i| rng.bytes(i * 37 + 5)).collect();
    let msgs: Vec<&[u8]> = msgs_owned.iter().map(|v| v.as_slice()).collect();

    for &b in &[1usize, 16, 17] {
        let s2 = gpu_sha2.sign_batch(&sk_s, &pool10, b"fuzz", &msgs[..b], None);
        assert_eq!(s2.len(), b);
        for i in 0..b {
            assert_eq!(s2[i], sk_s.sign_fast_pool(&pool10, b"fuzz", msgs[i], None, None));
        }
        let sk_b = gpu_shake.sign_batch(&sk_ks, &pool10, b"fuzz", &msgs[..b], None);
        assert_eq!(sk_b.len(), b);
        for i in 0..b {
            assert_eq!(sk_b[i], sk_ks.sign_fast_pool(&pool10, b"fuzz", msgs[i], None, None));
        }
    }

    // Also fuzz MetalVerifyEngine on mixed valid + tampered + wrong-PK + bad-len + ctx=256 batches!
    let gv = mach205::gpu_metal_verify::MetalVerifyEngine::new().expect("MetalVerifyEngine init");
    let pk_s = sk_s.pk_bytes();
    let pk_ks = sk_ks.pk_bytes();
    let mut wrong_pk_s = pk_s;
    wrong_pk_s[31] ^= 0x01;
    let sig_s_ok = sk_s.sign_fast_pool(&pool10, b"ok", b"hello", None, None);
    let mut sig_s_bad = sig_s_ok.clone();
    sig_s_bad[4000] ^= 0x40;
    let short_sig = &sig_s_ok[..100];
    let bad_ctx = vec![0u8; 256];
    let sha2_items: Vec<VerifyItem<'_>> = vec![
        (&pk_s, b"ok", b"hello", &sig_s_ok),
        (&wrong_pk_s, b"ok", b"hello", &sig_s_ok),
        (&pk_s, b"ok", b"wrong", &sig_s_ok),
        (&pk_s, b"ok", b"hello", &sig_s_bad),
        (&pk_s, b"ok", b"hello", short_sig),
        (&pk_s, &bad_ctx, b"hello", &sig_s_ok),
    ];
    assert_eq!(
        gv.verify_batch_sha2::<Sha2_128s>(&pool10, &sha2_items),
        vec![true, false, false, false, false, false]
    );
    let sig_ks_ok = sk_ks.sign_fast_pool(&pool10, b"ok", b"hello", None, None);
    let mut sig_ks_bad = sig_ks_ok.clone();
    sig_ks_bad[500] ^= 0x08;
    let shake_items: Vec<VerifyItem<'_>> = vec![
        (&pk_ks, b"ok", b"hello", &sig_ks_ok),
        (&pk_ks, b"ok", b"hello", &sig_ks_bad),
        (&pk_ks, &bad_ctx, b"hello", &sig_ks_ok),
        (&pk_ks, b"ok", b"hello", &sig_ks_ok[..50]),
    ];
    assert_eq!(
        gv.verify_batch_shake::<Shake128s>(&pool10, &shake_items),
        vec![true, false, false, false]
    );
}

#[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
#[test]
fn os_random_fuzz_rocm_gpu_chunk_boundaries() {
    use mach205::gpu_rocm::{RocmShakeEngine, RocmSlhEngine, RocmVerifyEngine};
    use mach205::params::VerifyItem;

    let gpu_sha2 = RocmSlhEngine::new().expect("RocmSlhEngine must initialize with --features rocm-gpu");
    let gpu_shake = RocmShakeEngine::new().expect("RocmShakeEngine must initialize with --features rocm-gpu");
    let gv = RocmVerifyEngine::new().expect("RocmVerifyEngine must initialize with --features rocm-gpu");
    let mut rng = OsRng::from_os();
    let pool16 = FastPool::new_pinned(16);
    let pool4 = FastPool::new(4);

    let sk_s = SlhSigningKey::<Sha2_128s>::keygen_parallel(rng.arr16(), rng.arr16(), rng.arr16());
    let sk_ks = ShakeSigningKey::<Shake128s>::keygen_parallel(rng.arr16(), rng.arr16(), rng.arr16());
    let msgs_owned: Vec<Vec<u8>> = (0..17).map(|i| rng.bytes(i * 37 + 5)).collect();
    let msgs: Vec<&[u8]> = msgs_owned.iter().map(|v| v.as_slice()).collect();

    for &b in &[1usize, 16, 17] {
        let s2 = gpu_sha2.sign_batch(&sk_s, &pool16, b"fuzz", &msgs[..b], None);
        assert_eq!(s2.len(), b);
        for i in 0..b {
            assert_eq!(s2[i], sk_s.sign_fast_pool(&pool16, b"fuzz", msgs[i], None, None));
        }
        let sk_b = gpu_shake.sign_batch(&sk_ks, &pool16, b"fuzz", &msgs[..b], None);
        assert_eq!(sk_b.len(), b);
        for i in 0..b {
            assert_eq!(sk_b[i], sk_ks.sign_fast_pool(&pool16, b"fuzz", msgs[i], None, None));
        }
    }

    let pk_s = sk_s.pk_bytes();
    let pk_ks = sk_ks.pk_bytes();
    let mut wrong_pk_s = pk_s;
    wrong_pk_s[31] ^= 0x01;
    let sig_s_ok = sk_s.sign_fast_pool(&pool16, b"ok", b"hello", None, None);
    let mut sig_s_bad = sig_s_ok.clone();
    sig_s_bad[4000] ^= 0x40;
    let bad_ctx = vec![0u8; 256];

    // Small-pool path forces ROCm GPU execution even at B=6
    let sha2_items: Vec<VerifyItem<'_>> = vec![
        (&pk_s, b"ok", b"hello", &sig_s_ok),
        (&wrong_pk_s, b"ok", b"hello", &sig_s_ok),
        (&pk_s, b"ok", b"wrong", &sig_s_ok),
        (&pk_s, b"ok", b"hello", &sig_s_bad),
        (&pk_s, b"ok", b"hello", &sig_s_ok[..100]),
        (&pk_s, &bad_ctx, b"hello", &sig_s_ok),
    ];
    assert_eq!(
        gv.verify_batch_sha2::<Sha2_128s>(&pool4, &sha2_items),
        vec![true, false, false, false, false, false]
    );

    let sig_ks_ok = sk_ks.sign_fast_pool(&pool16, b"ok", b"hello", None, None);
    let mut sig_ks_bad = sig_ks_ok.clone();
    sig_ks_bad[500] ^= 0x08;
    let shake_items: Vec<VerifyItem<'_>> = vec![
        (&pk_ks, b"ok", b"hello", &sig_ks_ok),
        (&pk_ks, b"ok", b"hello", &sig_ks_bad),
        (&pk_ks, &bad_ctx, b"hello", &sig_ks_ok),
        (&pk_ks, b"ok", b"hello", &sig_ks_ok[..50]),
    ];
    assert_eq!(
        gv.verify_batch_shake::<Shake128s>(&pool4, &shake_items),
        vec![true, false, false, false]
    );

    // Large B = 3500 (> 1536 two-subchunk threshold for BOTH 45% GPU share & 55% CPU share)
    // with tampered entries across subchunk 0, subchunk 1, and the CPU share!
    let bad_positions = [0usize, 500, 767, 768, 1200, 1574, 1575, 2500, 3499];
    let big_sha2: Vec<VerifyItem<'_>> = (0..3500usize)
        .map(|i| {
            let s = if bad_positions.contains(&i) {
                sig_s_bad.as_slice()
            } else {
                sig_s_ok.as_slice()
            };
            (&pk_s, &b"ok"[..], &b"hello"[..], s)
        })
        .collect();
    let res_s = gv.verify_batch_sha2::<Sha2_128s>(&pool16, &big_sha2);
    for (i, &ok) in res_s.iter().enumerate() {
        assert_eq!(ok, !bad_positions.contains(&i), "ROCm big SHA2 verify mismatch at {i}");
    }

    let big_shake: Vec<VerifyItem<'_>> = (0..3500usize)
        .map(|i| {
            let s = if bad_positions.contains(&i) {
                sig_ks_bad.as_slice()
            } else {
                sig_ks_ok.as_slice()
            };
            (&pk_ks, &b"ok"[..], &b"hello"[..], s)
        })
        .collect();
    let res_k = gv.verify_batch_shake::<Shake128s>(&pool16, &big_shake);
    for (i, &ok) in res_k.iter().enumerate() {
        assert_eq!(ok, !bad_positions.contains(&i), "ROCm big SHAKE verify mismatch at {i}");
    }
}
