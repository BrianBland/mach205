use fips205::slh_dsa_sha2_128f as ref_128f;
use fips205::slh_dsa_sha2_128s as ref_128s;
use fips205::traits::{SerDes, Signer as FipsSigner, Verifier as FipsVerifier};
use mach205::params::{Sha2_128f, Sha2_128s};
use mach205::pool::FastPool;
use mach205::slh::{CachedTopTree, SlhSigningKey, verify};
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
