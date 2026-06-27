use xauusd::math::structs::Candle;
use xauusd::indicators::volatility_new::*;

fn make_candles(n: usize) -> Vec<Candle> {
    let mut candles = Vec::new();
    let mut price = 1800.0f32;
    for i in 0..n {
        let o = price;
        let h = price + 5.0 + (i as f32 * 0.3 % 3.0);
        let l = price - 5.0 - (i as f32 * 0.7 % 2.0);
        let c = price + ((i as f32 * 1.7).sin() * 4.0);
        candles.push(Candle {
            timestamp: 1000000 + i as u64 * 86400,
            open: o,
            high: h,
            low: l,
            close: c,
        });
        price = c + ((i as f32 * 0.5).cos() * 2.0);
    }
    candles
}

fn main() {
    let candles = make_candles(50);

    // 1. Yang-Zhang
    let yz = compute_yang_zhang(&candles, None).expect("yang_zhang should return Some");
    assert!(yz.volatility > 0.0, "yz volatility must be >0, got {}", yz.volatility);
    assert!(yz.volatility < 10.0, "yz volatility unrealistically high: {}", yz.volatility);
    println!("[PASS] Yang-Zhang: vol={:.6}, ov={:.8}, cc={:.8}, rs={:.8}",
             yz.volatility, yz.overnight_var, yz.close_to_close_var, yz.rogers_satchell_var);

    // 2. Rogers-Satchell
    let rs = compute_rogers_satchell(&candles, None).expect("rogers_satchell should return Some");
    assert!(rs.volatility > 0.0, "rs volatility must be >0, got {}", rs.volatility);
    assert!(rs.variance >= 0.0, "rs variance must be >=0");
    println!("[PASS] Rogers-Satchell: vol={:.6}, var={:.8}", rs.volatility, rs.variance);

    // 3. Bipower Variation
    let bv = compute_bipower_variation(&candles, None).expect("bipower should return Some");
    assert!(bv.volatility > 0.0, "bv volatility must be >0, got {}", bv.volatility);
    assert!(bv.bipower_var >= 0.0, "bv bipower_var must be >=0");
    println!("[PASS] Bipower Variation: vol={:.6}, bpv={:.8}", bv.volatility, bv.bipower_var);

    // 4. Realized Variance
    let rv = compute_realized_variance(&candles, None).expect("realized_var should return Some");
    assert!(rv.volatility > 0.0, "rv volatility must be >0, got {}", rv.volatility);
    assert!(rv.variance >= 0.0, "rv variance must be >=0");
    println!("[PASS] Realized Variance: vol={:.6}, var={:.8}", rv.volatility, rv.variance);

    // 5. Garman-Klass-Yang-Zhang
    let gkyz = compute_garman_klass_yang_zhang(&candles, None).expect("gkyz should return Some");
    assert!(gkyz.volatility > 0.0, "gkyz volatility must be >0, got {}", gkyz.volatility);
    assert!(gkyz.overnight_var >= 0.0, "gkyz overnight_var must be >=0");
    assert!(gkyz.intraday_var >= 0.0, "gkyz intraday_var must be >=0");
    assert!(gkyz.rs_var >= 0.0, "gkyz rs_var must be >=0");
    println!("[PASS] GKYZ: vol={:.6}, ov={:.8}, iv={:.8}, rs={:.8}",
             gkyz.volatility, gkyz.overnight_var, gkyz.intraday_var, gkyz.rs_var);

    // Edge: too few candles → None
    let few = make_candles(3);
    assert!(compute_yang_zhang(&few, None).is_none(), "yz should be None for 3 candles");
    assert!(compute_rogers_satchell(&few, None).is_none(), "rs should be None for 3 candles");
    assert!(compute_bipower_variation(&few, None).is_none(), "bv should be None for 3 candles");
    assert!(compute_realized_variance(&few, None).is_none(), "rv should be None for 3 candles");
    assert!(compute_garman_klass_yang_zhang(&few, None).is_none(), "gkyz should be None for 3 candles");
    println!("[PASS] Edge case: all return None for too-few candles");

    // Custom period
    let yz10 = compute_yang_zhang(&candles, Some(10)).expect("yz(10) should work");
    assert!(yz10.volatility > 0.0);
    println!("[PASS] Yang-Zhang with period=10: vol={:.6}", yz10.volatility);

    // Serializable
    let json = serde_json::to_string(&yz).unwrap();
    assert!(json.contains("volatility"));
    println!("[PASS] Serialization works: {} bytes", json.len());

    println!("\nAll 5 volatility estimators verified successfully.");
}
