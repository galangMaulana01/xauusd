#[cfg(test)]
mod verify_pca_features {
    use xauusd::indicators::pca_features::{
        compute_feature_redundancy, compute_information_gain, compute_pca,
    };
    use xauusd::math::structs::Candle;

    fn make_candles(count: usize, seed: u64) -> Vec<Candle> {
        let mut price = 100.0f32;
        let mut candles = Vec::with_capacity(count);
        for i in 0..count {
            let noise = ((seed.wrapping_mul(i as u64 + 1) % 1000) as f32 / 1000.0 - 0.5) * 4.0;
            let high = price + noise.abs() + 1.0;
            let low = price - noise.abs() - 1.0;
            let open = price + noise * 0.3;
            let close = price + noise;
            candles.push(Candle {
                timestamp: i as u64 * 60,
                open,
                high,
                low,
                close,
            });
            price = (price + noise * 0.1).max(50.0);
        }
        candles
    }

    #[test]
    fn test_compute_pca() {
        let candles = make_candles(200, 42);
        let pca = compute_pca(&candles);
        assert!(
            pca.is_some(),
            "compute_pca should return Some for 200 candles"
        );
        let pca = pca.unwrap();
        // Should have eigenvalues for 3 principal components
        assert!(!pca.eigenvalues.is_empty(), "should have eigenvalues");
        assert!(pca.eigenvalues.len() <= 3, "max 3 eigenvalues");
        assert_eq!(pca.explained_variance_ratio.len(), pca.eigenvalues.len());
        // Eigenvalues must be positive
        for (i, ev) in pca.eigenvalues.iter().enumerate() {
            assert!(*ev > 0.0, "eigenvalue {} should be positive, got {}", i, ev);
        }
        // Explained variance ratios should sum to <= 1 and equal cumulative_variance
        let sum_evr: f64 = pca.explained_variance_ratio.iter().sum();
        assert!(
            sum_evr > 0.0 && sum_evr <= 1.001,
            "sum of explained variance ratios should be in (0,1], got {}",
            sum_evr
        );
        assert!(
            (pca.cumulative_variance - sum_evr).abs() < 1e-10,
            "cumulative_variance should equal sum of ratios"
        );
        // Loadings: rows = indicators (8), cols = principal components
        assert!(!pca.loadings.is_empty(), "should have loadings");
        assert_eq!(pca.loadings.len(), 8, "loadings should have 8 rows (indicators)");
        for (i, row) in pca.loadings.iter().enumerate() {
            assert_eq!(
                row.len(),
                pca.eigenvalues.len(),
                "loading row {} should have {} cols",
                i,
                pca.eigenvalues.len()
            );
            for (j, v) in row.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "loading[{}][{}] should be finite, got {}",
                    i,
                    j,
                    v
                );
            }
        }
        println!(
            "PASS: compute_pca — {} eigenvalues, explained_variance sum={:.4}, cumulative={:.4}",
            pca.eigenvalues.len(),
            sum_evr,
            pca.cumulative_variance
        );
    }

    #[test]
    fn test_compute_feature_redundancy() {
        let candles = make_candles(200, 42);
        let fr = compute_feature_redundancy(&candles);
        assert!(
            fr.is_some(),
            "compute_feature_redundancy should return Some"
        );
        let fr = fr.unwrap();
        // Correlation matrix is flattened: 8x8 = 64 elements
        assert_eq!(
            fr.correlation_matrix.len(),
            64,
            "correlation matrix should be 8x8 = 64 elements"
        );
        // Diagonal of correlation matrix should be 1.0
        for i in 0..8 {
            assert!(
                (fr.correlation_matrix[i * 8 + i] - 1.0).abs() < 0.01,
                "diagonal[{}] should be ~1.0, got {}",
                i,
                fr.correlation_matrix[i * 8 + i]
            );
        }
        // All correlations in [-1, 1]
        for (idx, c) in fr.correlation_matrix.iter().enumerate() {
            assert!(
                *c >= -1.001 && *c <= 1.001,
                "correlation[{}] out of range: {}",
                idx,
                c
            );
        }
        // Redundant pairs: each is (usize, usize, f64)
        for (a, b, corr) in &fr.redundant_pairs {
            assert!(*a < 8, "redundant pair index a={} out of range", a);
            assert!(*b < 8, "redundant pair index b={} out of range", b);
            assert!(
                corr.abs() > 0.8,
                "redundant pair correlation {} should be > 0.8",
                corr
            );
        }
        // Recommended subset should be a non-empty subset of [0..8)
        assert!(
            !fr.recommended_subset.is_empty(),
            "should have at least one recommended feature"
        );
        for &idx in &fr.recommended_subset {
            assert!(idx < 8, "recommended index {} out of range", idx);
        }
        // Recommended subset should not contain duplicates
        let mut sorted = fr.recommended_subset.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            fr.recommended_subset.len(),
            "recommended_subset should not have duplicates"
        );
        println!(
            "PASS: compute_feature_redundancy — {} redundant pairs, {} recommended features",
            fr.redundant_pairs.len(),
            fr.recommended_subset.len()
        );
    }

    #[test]
    fn test_compute_information_gain() {
        let candles = make_candles(200, 42);
        let ig = compute_information_gain(&candles);
        assert!(
            ig.is_some(),
            "compute_information_gain should return Some"
        );
        let ig = ig.unwrap();
        // indicators: Vec<(usize, f64)> — (indicator_index, information_gain)
        assert!(
            !ig.indicators.is_empty(),
            "should have at least one indicator"
        );
        // All IG values should be >= 0 and finite
        for (i, (idx, ig_val)) in ig.indicators.iter().enumerate() {
            assert!(*idx < 8, "indicator index {} out of range at position {}", idx, i);
            assert!(
                *ig_val >= -1e-10,
                "IG[{}] should be >= 0, got {}",
                i,
                ig_val
            );
            assert!(ig_val.is_finite(), "IG[{}] should be finite", i);
        }
        // Should be sorted descending by information gain
        for i in 1..ig.indicators.len() {
            assert!(
                ig.indicators[i].1 <= ig.indicators[i - 1].1 + 1e-10,
                "should be sorted descending: ig[{}]={} > ig[{}]={}",
                i,
                ig.indicators[i].1,
                i - 1,
                ig.indicators[i - 1].1
            );
        }
        println!(
            "PASS: compute_information_gain — {} indicators ranked, top idx={} IG={:.6}",
            ig.indicators.len(),
            ig.indicators[0].0,
            ig.indicators[0].1
        );
    }

    #[test]
    fn test_insufficient_data() {
        let short = make_candles(10, 1);
        assert!(
            compute_pca(&short).is_none(),
            "PCA should return None for 10 candles"
        );
        assert!(
            compute_feature_redundancy(&short).is_none(),
            "redundancy should return None for 10 candles"
        );
        assert!(
            compute_information_gain(&short).is_none(),
            "info gain should return None for 10 candles"
        );
    }
}
