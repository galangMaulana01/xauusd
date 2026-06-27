#[cfg(test)]
mod verify_info_theory {
    use xauusd::math::structs::Candle;
    use xauusd::indicators::information_theory::*;

    fn make_candles(prices: &[f32]) -> Vec<Candle> {
        prices.iter().enumerate().map(|(i, &p)| Candle {
            timestamp: i as u64,
            open: p,
            high: p * 1.005,
            low: p * 0.995,
            close: p,
        }).collect()
    }

    fn random_candles(n: usize, seed: u64) -> Vec<Candle> {
        let mut prices = Vec::new();
        let mut val = 1800.0f32;
        let mut s = seed;
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5;
            val += noise * 5.0;
            prices.push(val);
        }
        make_candles(&prices)
    }

    #[test]
    fn test_apen() {
        let c = random_candles(200, 42);
        let r = compute_approximate_entropy(&c).unwrap();
        assert!(r.apen.is_finite() && r.apen >= 0.0, "apen={}", r.apen);
        assert!(!r.interpretation.is_empty());
        // Constant series
        let flat = make_candles(&vec![100.0; 100]);
        let r2 = compute_approximate_entropy(&flat).unwrap();
        assert_eq!(r2.apen, 0.0);
        // Too short
        assert!(compute_approximate_entropy(&make_candles(&[1.0, 2.0, 3.0])).is_none());
    }

    #[test]
    fn test_transfer_entropy() {
        let c = random_candles(200, 42);
        let r = compute_transfer_entropy(&c).unwrap();
        assert!(r.te_value.is_finite() && r.te_value >= 0.0, "te={}", r.te_value);
        assert!(!r.direction.is_empty());
        assert!(compute_transfer_entropy(&make_candles(&[1.0, 2.0])).is_none());
    }

    #[test]
    fn test_multiscale_entropy() {
        let c = random_candles(200, 42);
        let r = compute_multiscale_entropy(&c).unwrap();
        assert!(r.scale_entropies.len() >= 3, "only {} scales", r.scale_entropies.len());
        assert!(r.complexity_index.is_finite());
        assert!(r.scale_entropies.iter().all(|v| v.is_finite()));
        assert!(compute_multiscale_entropy(&make_candles(&[1.0, 2.0, 3.0])).is_none());
    }

    #[test]
    fn test_shannon_entropy() {
        let c = random_candles(200, 42);
        let r = compute_shannon_entropy(&c).unwrap();
        assert!(r.entropy.is_finite() && r.entropy > 0.0, "entropy={}", r.entropy);
        assert!(r.normalized_entropy >= 0.0 && r.normalized_entropy <= 1.01);
        assert!(compute_shannon_entropy(&make_candles(&[1.0, 2.0])).is_none());
    }

    #[test]
    fn test_fisher_information() {
        let c = random_candles(200, 42);
        let r = compute_fisher_information(&c).unwrap();
        assert!(r.fisher_info.is_finite() && r.fisher_info >= 0.0, "fi={}", r.fisher_info);
        assert!(compute_fisher_information(&make_candles(&[1.0, 2.0])).is_none());
    }

    #[test]
    fn test_dcca() {
        let c = random_candles(200, 42);
        let r = compute_dcca(&c).unwrap();
        assert!(r.dcca_coefficient.is_finite(), "dcca={}", r.dcca_coefficient);
        assert!(r.dcca_coefficient >= -1.01 && r.dcca_coefficient <= 1.01);
        assert!(compute_dcca(&make_candles(&[1.0, 2.0, 3.0, 4.0])).is_none());
    }
}
