use fips205::slh_dsa_sha2_128f as ref_128f;
use fips205::slh_dsa_sha2_128s as ref_128s;
use fips205::slh_dsa_shake_128f as ref_shake_128f;
use fips205::slh_dsa_shake_128s as ref_shake_128s;
use fips205::traits::{SerDes, Signer as FipsSigner, Verifier as FipsVerifier};
use mach205::params::{Sha2_128f, Sha2_128s};
use mach205::pool::FastPool;
use mach205::slh::{CachedHypertree, CachedTopTree, SlhSigningKey, verify};
use mach205::slh_shake::{
    CachedHypertreeShake, Shake128f, Shake128s, ShakeSigningKey, verify_shake,
};
use slh_dsa::{SigningKey as RcSk, signature::Signer as RcSigner};

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

#[test]
fn differential_128s_matches_fips205_and_slh_dsa() {
    let mut rng = SplitMix64(0x205_1285);
    let pool = FastPool::new(4);

    for case in 0..4 {
        let mut sk_seed = [0u8; 16];
        let mut sk_prf = [0u8; 16];
        let mut pk_seed = [0u8; 16];
        rng.fill(&mut sk_seed);
        rng.fill(&mut sk_prf);
        rng.fill(&mut pk_seed);

        let mut msg = vec![0u8; case * 19];
        rng.fill(&mut msg);
        let mut ctx = vec![0u8; if case % 2 == 0 { 0 } else { 7 }];
        rng.fill(&mut ctx);

        let sk = SlhSigningKey::<Sha2_128s>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let cached = CachedTopTree::build(&sk);

        let mut fips_sk_bytes = [0u8; 64];
        fips_sk_bytes.copy_from_slice(&sk.sk_bytes());
        let fips_sk = ref_128s::PrivateKey::try_from_bytes(fips_sk_bytes).unwrap();
        let fips_pk = ref_128s::PublicKey::try_from_bytes(sk.pk_bytes()).unwrap();
        let ref_sig = fips_sk.try_sign_with_rng(&mut rand_core::OsRng, &msg, &ctx, false).unwrap();

        let sig_1t = sk.sign_single_thread(&ctx, &msg, None);
        let sig_pool = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);
        let sig_cached = sk.sign_fast_pool(&pool, &ctx, &msg, None, Some(&cached));

        assert_eq!(sig_1t.as_slice(), ref_sig.as_slice());
        assert_eq!(sig_pool.as_slice(), ref_sig.as_slice());
        assert_eq!(sig_cached.as_slice(), ref_sig.as_slice());
        if case == 0 {
            let ht1 = CachedHypertree::build_with_pool(&sk, 1, &pool);
            let sig_ht1 = sk.sign_fast_pool_cached(&pool, &ctx, &msg, None, &ht1);
            assert_eq!(sig_ht1.as_slice(), ref_sig.as_slice());
        }
        assert!(verify::<Sha2_128s>(&sk.pk_bytes(), &ctx, &msg, &sig_pool));
        assert!(fips_pk.verify(&msg, &ref_sig, &ctx));

        if ctx.is_empty() {
            let rc_sk = RcSk::<slh_dsa::Sha2_128s>::try_from(sk.sk_bytes().as_slice()).unwrap();
            let rc_sig: slh_dsa::Signature<slh_dsa::Sha2_128s> = rc_sk.sign(&msg);
            assert_eq!(sig_pool.as_slice(), rc_sig.to_bytes().as_slice());
        }

        // Tamper check
        let mut bad = sig_pool.clone();
        let idx = case * 31 % bad.len();
        bad[idx] ^= 0x01;
        assert!(!verify::<Sha2_128s>(&sk.pk_bytes(), &ctx, &msg, &bad));
    }
}

#[test]
fn differential_128f_matches_fips205_and_slh_dsa() {
    let mut rng = SplitMix64(0x205_128f);
    let pool = FastPool::new(4);

    for case in 0..8 {
        let mut sk_seed = [0u8; 16];
        let mut sk_prf = [0u8; 16];
        let mut pk_seed = [0u8; 16];
        rng.fill(&mut sk_seed);
        rng.fill(&mut sk_prf);
        rng.fill(&mut pk_seed);

        let mut msg = vec![0u8; case * 17];
        rng.fill(&mut msg);
        let mut ctx = vec![0u8; if case % 2 == 0 { 0 } else { 11 }];
        rng.fill(&mut ctx);

        let sk = SlhSigningKey::<Sha2_128f>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let cached = CachedTopTree::build(&sk);

        let mut fips_sk_bytes = [0u8; 64];
        fips_sk_bytes.copy_from_slice(&sk.sk_bytes());
        let fips_sk = ref_128f::PrivateKey::try_from_bytes(fips_sk_bytes).unwrap();
        let ref_sig = fips_sk.try_sign_with_rng(&mut rand_core::OsRng, &msg, &ctx, false).unwrap();

        let sig_1t = sk.sign_single_thread(&ctx, &msg, None);
        let sig_pool = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);
        let sig_cached = sk.sign_fast_pool(&pool, &ctx, &msg, None, Some(&cached));

        assert_eq!(sig_1t.as_slice(), ref_sig.as_slice());
        assert_eq!(sig_pool.as_slice(), ref_sig.as_slice());
        assert_eq!(sig_cached.as_slice(), ref_sig.as_slice());
        if case == 0 {
            let ht4 = CachedHypertree::build_with_pool(&sk, 4, &pool);
            let sig_ht4 = sk.sign_fast_pool_cached(&pool, &ctx, &msg, None, &ht4);
            assert_eq!(sig_ht4.as_slice(), ref_sig.as_slice());
        }
        assert!(verify::<Sha2_128f>(&sk.pk_bytes(), &ctx, &msg, &sig_pool));

        if ctx.is_empty() {
            let rc_sk = RcSk::<slh_dsa::Sha2_128f>::try_from(sk.sk_bytes().as_slice()).unwrap();
            let rc_sig: slh_dsa::Signature<slh_dsa::Sha2_128f> = rc_sk.sign(&msg);
            assert_eq!(sig_pool.as_slice(), rc_sig.to_bytes().as_slice());
        }

        let mut bad = sig_pool.clone();
        let idx = case * 53 % bad.len();
        bad[idx] ^= 0x80;
        assert!(!verify::<Sha2_128f>(&sk.pk_bytes(), &ctx, &msg, &bad));
    }
}

#[test]
fn differential_shake_128s_matches_fips205_and_slh_dsa() {
    let mut rng = SplitMix64(0x54a8_1285);
    let pool = FastPool::new(4);

    for case in 0..3 {
        let mut sk_seed = [0u8; 16];
        let mut sk_prf = [0u8; 16];
        let mut pk_seed = [0u8; 16];
        rng.fill(&mut sk_seed);
        rng.fill(&mut sk_prf);
        rng.fill(&mut pk_seed);

        let mut msg = vec![0u8; case * 23];
        rng.fill(&mut msg);
        let mut ctx = vec![0u8; if case % 2 == 0 { 0 } else { 5 }];
        rng.fill(&mut ctx);

        let sk = ShakeSigningKey::<Shake128s>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let ht1 = CachedHypertreeShake::build_with_pool(&sk, 1, &pool);

        let mut fips_sk_bytes = [0u8; 64];
        fips_sk_bytes.copy_from_slice(&sk.sk_bytes());
        let fips_sk = ref_shake_128s::PrivateKey::try_from_bytes(fips_sk_bytes).unwrap();
        let fips_pk = ref_shake_128s::PublicKey::try_from_bytes(sk.pk_bytes()).unwrap();
        let ref_sig = fips_sk
            .try_sign_with_rng(&mut rand_core::OsRng, &msg, &ctx, false)
            .unwrap();

        let sig_1t = sk.sign_single_thread(&ctx, &msg, None);
        let sig_pool = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);
        let sig_cached = sk.sign_fast_pool(&pool, &ctx, &msg, None, Some(&ht1));

        assert_eq!(sig_1t.as_slice(), ref_sig.as_slice());
        assert_eq!(sig_pool.as_slice(), ref_sig.as_slice());
        assert_eq!(sig_cached.as_slice(), ref_sig.as_slice());
        assert!(verify_shake::<Shake128s>(&sk.pk_bytes(), &ctx, &msg, &sig_pool));
        assert!(fips_pk.verify(&msg, &ref_sig, &ctx));

        if ctx.is_empty() {
            let rc_sk = RcSk::<slh_dsa::Shake128s>::try_from(sk.sk_bytes().as_slice()).unwrap();
            let rc_sig: slh_dsa::Signature<slh_dsa::Shake128s> = rc_sk.sign(&msg);
            assert_eq!(sig_pool.as_slice(), rc_sig.to_bytes().as_slice());
        }

        let mut bad = sig_pool.clone();
        let idx = (case * 41) % bad.len();
        bad[idx] ^= 0x04;
        assert!(!verify_shake::<Shake128s>(&sk.pk_bytes(), &ctx, &msg, &bad));
    }
}

#[test]
fn differential_shake_128f_matches_fips205_and_slh_dsa() {
    let mut rng = SplitMix64(0x54a8_128f);
    let pool = FastPool::new(4);

    for case in 0..6 {
        let mut sk_seed = [0u8; 16];
        let mut sk_prf = [0u8; 16];
        let mut pk_seed = [0u8; 16];
        rng.fill(&mut sk_seed);
        rng.fill(&mut sk_prf);
        rng.fill(&mut pk_seed);

        let mut msg = vec![0u8; case * 13];
        rng.fill(&mut msg);
        let mut ctx = vec![0u8; if case % 2 == 0 { 0 } else { 9 }];
        rng.fill(&mut ctx);

        let sk = ShakeSigningKey::<Shake128f>::keygen_parallel(sk_seed, sk_prf, pk_seed);
        let ht4 = if case == 0 {
            Some(CachedHypertreeShake::build_with_pool(&sk, 4, &pool))
        } else {
            None
        };

        let mut fips_sk_bytes = [0u8; 64];
        fips_sk_bytes.copy_from_slice(&sk.sk_bytes());
        let fips_sk = ref_shake_128f::PrivateKey::try_from_bytes(fips_sk_bytes).unwrap();
        let ref_sig = fips_sk
            .try_sign_with_rng(&mut rand_core::OsRng, &msg, &ctx, false)
            .unwrap();

        let sig_1t = sk.sign_single_thread(&ctx, &msg, None);
        let sig_pool = sk.sign_fast_pool(&pool, &ctx, &msg, None, None);

        assert_eq!(sig_1t.as_slice(), ref_sig.as_slice());
        assert_eq!(sig_pool.as_slice(), ref_sig.as_slice());
        if let Some(ref c) = ht4 {
            let sig_ht4 = sk.sign_fast_pool(&pool, &ctx, &msg, None, Some(c));
            assert_eq!(sig_ht4.as_slice(), ref_sig.as_slice());
        }
        assert!(verify_shake::<Shake128f>(&sk.pk_bytes(), &ctx, &msg, &sig_pool));

        if ctx.is_empty() {
            let rc_sk = RcSk::<slh_dsa::Shake128f>::try_from(sk.sk_bytes().as_slice()).unwrap();
            let rc_sig: slh_dsa::Signature<slh_dsa::Shake128f> = rc_sk.sign(&msg);
            assert_eq!(sig_pool.as_slice(), rc_sig.to_bytes().as_slice());
        }

        let mut bad = sig_pool.clone();
        let idx = (case * 67) % bad.len();
        bad[idx] ^= 0x20;
        assert!(!verify_shake::<Shake128f>(&sk.pk_bytes(), &ctx, &msg, &bad));
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
fn differential_metal_gpu_sha2_and_shake() {
    use mach205::gpu_metal::MetalSlhEngine;
    use mach205::gpu_metal_shake::MetalShakeEngine;

    let Ok(gpu_sha2) = MetalSlhEngine::new() else {
        eprintln!("Skipping Metal GPU test (no Metal device available in sandbox)");
        return;
    };
    let gpu_shake = MetalShakeEngine::new().expect("MetalShakeEngine init");
    let pool = FastPool::new(6);
    let msg = b"mach205 metal gpu differential check";

    // SHA2-128s: stateless, cached top, depth=2, and batch=4
    let sk_s = SlhSigningKey::<Sha2_128s>::keygen_parallel([0x11; 16], [0x22; 16], [0x33; 16]);
    let ref_s = sk_s.sign_single_thread(b"", msg, None);
    let c1_s = CachedTopTree::build(&sk_s);
    let pool10 = FastPool::new(10);
    let ht2_s = CachedHypertree::build_with_pool(&sk_s, 2, &pool10);
    assert_eq!(gpu_sha2.sign(&sk_s, &pool, b"", msg, None, None), ref_s);
    assert_eq!(gpu_sha2.sign(&sk_s, &pool, b"", msg, None, Some(&c1_s)), ref_s);
    assert_eq!(gpu_sha2.sign(&sk_s, &pool10, b"", msg, None, None), ref_s);
    assert_eq!(gpu_sha2.sign(&sk_s, &pool10, b"", msg, None, Some(&c1_s)), ref_s);
    assert_eq!(gpu_sha2.sign_cached(&sk_s, &pool, b"", msg, None, &ht2_s), ref_s);
    assert_eq!(gpu_sha2.sign_cached(&sk_s, &pool10, b"", msg, None, &ht2_s), ref_s);
    let batch_msgs: Vec<&[u8]> = vec![msg, b"second msg", b"third msg", b""];
    let batch_sigs = gpu_sha2.sign_batch(&sk_s, &pool, b"", &batch_msgs, None);
    for (m, s) in batch_msgs.iter().zip(batch_sigs.iter()) {
        assert_eq!(*s, sk_s.sign_fast_pool(&pool, b"", m, None, None));
    }

    // SHAKE-128s: stateless, cached top, and batch=4
    let sk_ks = ShakeSigningKey::<Shake128s>::keygen_parallel([0x77; 16], [0x88; 16], [0x99; 16]);
    let ref_ks = sk_ks.sign_single_thread(b"", msg, None);
    let ht1_ks = CachedHypertreeShake::build_with_pool(&sk_ks, 1, &pool);
    assert_eq!(gpu_shake.sign(&sk_ks, &pool, b"", msg, None, None), ref_ks);
    assert_eq!(gpu_shake.sign(&sk_ks, &pool, b"", msg, None, Some(&ht1_ks)), ref_ks);
    let kbatch_sigs = gpu_shake.sign_batch(&sk_ks, &pool, b"", &batch_msgs, None);
    for (m, s) in batch_msgs.iter().zip(kbatch_sigs.iter()) {
        assert_eq!(*s, sk_ks.sign_fast_pool(&pool, b"", m, None, None));
    }

    // SHA2-128f & SHAKE-128f on Metal GPU (stateless, cached d=5, and batch=4)
    let sk_f = SlhSigningKey::<Sha2_128f>::keygen_parallel([0x21; 16], [0x22; 16], [0x23; 16]);
    let ref_f = sk_f.sign_single_thread(b"ctx", msg, Some([0x99; 16]));
    assert_eq!(gpu_sha2.sign(&sk_f, &pool, b"ctx", msg, Some([0x99; 16]), None), ref_f);
    let sk_kf = ShakeSigningKey::<Shake128f>::keygen_parallel([0x41; 16], [0x42; 16], [0x43; 16]);
    let ref_kf = sk_kf.sign_single_thread(b"ctx", msg, Some([0x77; 16]));
    let ht5_kf = CachedHypertreeShake::build_with_pool(&sk_kf, 5, &pool);
    assert_eq!(gpu_shake.sign(&sk_kf, &pool, b"ctx", msg, Some([0x77; 16]), None), ref_kf);
    assert_eq!(gpu_shake.sign(&sk_kf, &pool, b"ctx", msg, Some([0x77; 16]), Some(&ht5_kf)), ref_kf);
    let kf_batch = gpu_shake.sign_batch(&sk_kf, &pool, b"", &batch_msgs, None);
    for (m, s) in batch_msgs.iter().zip(kf_batch.iter()) {
        assert_eq!(*s, sk_kf.sign_fast_pool(&pool, b"", m, None, None));
    }
}
