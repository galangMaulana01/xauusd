use crate::math::helpers::*;
use crate::math::structs::*;

pub fn compute_volatility(candles: &[Candle]) -> Option<VolatilityResult> {
    let p = closes(candles);
    if p.len() < 10 {
        return None;
    }
    let sd = std_dev(&p);
    let c = if sd < 5.0 {
        "low".into()
    } else if sd > 20.0 {
        "high".into()
    } else {
        "normal".into()
    };
    Some(VolatilityResult {
        std_dev: sd,
        classification: c,
    })
}

pub fn compute_atr(candles: &[Candle]) -> Option<AtrResult> {
    let period = 14;
    if candles.len() < period + 1 {
        return None;
    }
    let mut trs = Vec::new();
    for i in 1..candles.len() {
        let (h, l, pc) = (
            candles[i].high as f64,
            candles[i].low as f64,
            candles[i - 1].close as f64,
        );
        let tr = (h - l).max((h - pc).abs()).max((l - pc).abs());
        trs.push(tr);
    }
    if trs.len() < period {
        return None;
    }
    let mut atr = trs[..period].iter().sum::<f64>() / period as f64;
    for i in period..trs.len() {
        atr = (atr * (period as f64 - 1.0) + trs[i]) / period as f64;
    }
    let last_close = candles.last().unwrap().close as f64;
    let norm = if last_close == 0.0 {
        0.0
    } else {
        atr / last_close * 100.0
    };
    Some(AtrResult {
        atr,
        normalized_atr: norm,
    })
}

pub fn compute_bollinger(candles: &[Candle]) -> Option<BollingerResult> {
    let period = 20;
    let prices = closes(candles);
    if prices.len() < period {
        return None;
    }
    let r = &prices[prices.len() - period..];
    let m = mean(r);
    let sd = std_dev(r);
    let (upper, lower) = (m + 2.0 * sd, m - 2.0 * sd);
    let bw = if m == 0.0 { 0.0 } else { (upper - lower) / m };
    let pb = if upper == lower {
        0.5
    } else {
        (prices.last().copied().unwrap_or(m) - lower) / (upper - lower)
    };
    let squeeze = if bw < 0.05 {
        "squeeze".into()
    } else if bw > 0.15 {
        "wide".into()
    } else {
        "normal".into()
    };
    Some(BollingerResult {
        upper,
        middle: m,
        lower,
        bandwidth: bw,
        percent_b: pb,
        squeeze,
    })
}

pub fn compute_keltner(candles: &[Candle]) -> Option<KeltnerResult> {
    let period: usize = 20;
    if candles.len() < period {
        return None;
    }
    let p = closes(candles);
    let e = compute_ema_values(&p, period);
    if e.is_empty() {
        return None;
    }
    let atr = compute_atr(candles);
    let atr_val = atr.map(|a| a.atr).unwrap_or(0.0);
    let mid = *e.last().unwrap();
    Some(KeltnerResult {
        upper: mid + 1.5 * atr_val,
        middle: mid,
        lower: mid - 1.5 * atr_val,
    })
}

pub fn compute_choppiness(candles: &[Candle]) -> Option<ChoppinessResult> {
    let period: usize = 14;
    if candles.len() < period {
        return None;
    }
    let (hs, ls, cs) = (highs(candles), lows(candles), closes(candles));
    let n = cs.len();
    let mut tr_sum = 0.0;
    for i in (n - period)..n {
        let iu = i as usize;
        let tr = if iu > 0 {
            (hs[iu] - ls[iu])
                .max((hs[iu] - cs[iu - 1]).abs())
                .max((ls[iu] - cs[iu - 1]).abs())
        } else {
            hs[iu] - ls[iu]
        };
        tr_sum += tr;
    }
    let highest_period = highest(&hs[n - period..]);
    let lowest_period = lowest(&ls[n - period..]);
    let range = highest_period - lowest_period;
    let ci = if range == 0.0 {
        50.0
    } else {
        (tr_sum / range).log10() / (period as f64).log10() * 100.0
    };
    let mt = if ci > 60.0 {
        "choppy/ranging".into()
    } else if ci < 38.2 {
        "trending".into()
    } else {
        "mixed".into()
    };
    Some(ChoppinessResult {
        ci,
        market_type: mt,
    })
}

pub fn compute_garman_klass(candles: &[Candle]) -> Option<GarmanKlassResult> {
    if candles.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    for c in candles {
        let o = c.open as f64;
        let h = c.high as f64;
        let l = c.low as f64;
        let cl = c.close as f64;
        if o == 0.0 || l == 0.0 {
            continue;
        }
        let u = (h / o).ln();
        let d = (l / o).ln();
        let c_ = (cl / o).ln();
        sum += 0.5 * (u - d).powi(2) - (2.0 * 2.0_f64.ln() - 1.0) * c_.powi(2);
    }
    let variance = sum / candles.len() as f64;
    let volatility = variance.sqrt();
    Some(GarmanKlassResult {
        variance,
        volatility,
    })
}

pub fn compute_parkinson(candles: &[Candle]) -> Option<ParkinsonResult> {
    if candles.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    for c in candles {
        let h = c.high as f64;
        let l = c.low as f64;
        if l == 0.0 {
            continue;
        }
        sum += ((h / l).ln()).powi(2);
    }
    let variance = sum / (4.0 * 2.0_f64.ln() * candles.len() as f64);
    let volatility = variance.sqrt();
    Some(ParkinsonResult {
        variance,
        volatility,
    })
}

pub fn compute_vortex(candles: &[Candle]) -> Option<VortexResult> {
    let period = 14;
    if candles.len() < period + 1 {
        return None;
    }
    let n = candles.len();
    let mut vmp = 0.0;
    let mut vmm = 0.0;
    let mut tr_sum = 0.0;
    for i in (n - period)..n {
        let (h, l) = (candles[i].high as f64, candles[i].low as f64);
        let (pl, ph) = (candles[i - 1].low as f64, candles[i - 1].high as f64);
        vmp += (h - pl).abs();
        vmm += (l - ph).abs();
        let pc = candles[i - 1].close as f64;
        let tr = (h - l).max((h - pc).abs()).max((l - pc).abs());
        tr_sum += tr;
    }
    if tr_sum == 0.0 {
        return None;
    }
    let vi_plus = vmp / tr_sum;
    let vi_minus = vmm / tr_sum;
    let trend = if vi_plus > vi_minus {
        "bullish".into()
    } else {
        "bearish".into()
    };
    Some(VortexResult {
        vi_plus,
        vi_minus,
        trend,
    })
}

pub fn compute_chaikin_vol(candles: &[Candle]) -> Option<ChaikinVolResult> {
    let period = 10;
    let roc_lag = 10;
    if candles.len() < period + roc_lag + 1 {
        return None;
    }
    let spreads: Vec<f64> = candles.iter().map(|c| (c.high - c.low) as f64).collect();
    let ema1 = compute_ema_values(&spreads, period);
    if ema1.is_empty() || ema1.len() < roc_lag + 1 {
        return None;
    }
    let current = ema1.last().unwrap();
    let prev = ema1[ema1.len() - 1 - roc_lag];
    let chaikin_vol = if prev == 0.0 {
        0.0
    } else {
        (current - prev) / prev * 100.0
    };
    let signal = if chaikin_vol > 10.0 {
        "expanding".into()
    } else if chaikin_vol < -10.0 {
        "contracting".into()
    } else {
        "neutral".into()
    };
    Some(ChaikinVolResult {
        chaikin_vol,
        signal,
    })
}
