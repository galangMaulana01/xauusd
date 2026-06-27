use crate::math::helpers::*;
use crate::math::structs::*;

pub fn compute_rsi(candles: &[Candle]) -> Option<RsiResult> {
    let period = 14;
    let prices = closes(candles);
    if prices.len() < period + 1 {
        return None;
    }
    let (mut gains, mut losses) = (Vec::new(), Vec::new());
    for i in 1..prices.len() {
        let d = prices[i] - prices[i - 1];
        gains.push(if d > 0.0 { d } else { 0.0 });
        losses.push(if d < 0.0 { -d } else { 0.0 });
    }
    let mut ag = gains[..period].iter().sum::<f64>() / period as f64;
    let mut al = losses[..period].iter().sum::<f64>() / period as f64;
    for i in period..gains.len() {
        ag = (ag * (period as f64 - 1.0) + gains[i]) / period as f64;
        al = (al * (period as f64 - 1.0) + losses[i]) / period as f64;
    }
    let rs = if al == 0.0 { 100.0 } else { ag / al };
    let rsi = 100.0 - 100.0 / (1.0 + rs);
    let signal = if rsi > 70.0 {
        "overbought".into()
    } else if rsi < 30.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(RsiResult { value: rsi, signal })
}

pub fn compute_stochastic(candles: &[Candle]) -> Option<StochasticResult> {
    let period: usize = 14;
    if candles.len() < period {
        return None;
    }
    let (hs, ls, cs) = (highs(candles), lows(candles), closes(candles));
    let n = cs.len();
    let hh = highest(&hs[n - period..]);
    let ll = lowest(&ls[n - period..]);
    let k = if hh == ll {
        50.0
    } else {
        (cs.last().unwrap() - ll) / (hh - ll) * 100.0
    };
    let mut ks = Vec::new();
    for i in (period + 1)..=n {
        let hh2 = highest(&hs[i - period..i]);
        let ll2 = lowest(&ls[i - period..i]);
        ks.push(if hh2 == ll2 {
            50.0
        } else {
            (cs[i - 1] - ll2) / (hh2 - ll2) * 100.0
        });
    }
    let d = if ks.len() < 3 {
        k
    } else {
        ks[ks.len() - 3..].iter().sum::<f64>() / 3.0
    };
    let signal = if k > 80.0 {
        "overbought".into()
    } else if k < 20.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(StochasticResult { k, d, signal })
}

pub fn compute_williams(candles: &[Candle]) -> Option<WilliamsResult> {
    let period: usize = 14;
    if candles.len() < period {
        return None;
    }
    let (hs, ls, cs) = (highs(candles), lows(candles), closes(candles));
    let n = cs.len();
    let hh = highest(&hs[n - period..]);
    let ll = lowest(&ls[n - period..]);
    let wr = if hh == ll {
        -50.0
    } else {
        (hh - cs.last().unwrap()) / (hh - ll) * -100.0
    };
    let signal = if wr < -80.0 {
        "oversold".into()
    } else if wr > -20.0 {
        "overbought".into()
    } else {
        "neutral".into()
    };
    Some(WilliamsResult { wr, signal })
}

pub fn compute_cci(candles: &[Candle]) -> Option<CciResult> {
    let period: usize = 20;
    if candles.len() < period {
        return None;
    }
    let tp = typical(candles);
    let recent = &tp[tp.len() - period..];
    let m = mean(recent);
    let mad: f64 = recent.iter().map(|v| (v - m).abs()).sum::<f64>() / period as f64;
    let cci = if mad == 0.0 {
        0.0
    } else {
        (tp.last().unwrap() - m) / (0.015 * mad)
    };
    let signal = if cci > 100.0 {
        "overbought".into()
    } else if cci < -100.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(CciResult { cci, signal })
}

pub fn compute_roc_result(candles: &[Candle]) -> Option<RocResult> {
    let p = closes(candles);
    let r5 = if p.len() >= 6 {
        Some((p.last().unwrap() - p[p.len() - 6]) / p[p.len() - 6] * 100.0)
    } else {
        None
    };
    let r10 = if p.len() >= 11 {
        Some((p.last().unwrap() - p[p.len() - 11]) / p[p.len() - 11] * 100.0)
    } else {
        None
    };
    let mom = match (r5, r10) {
        (Some(r), _) if r > 0.5 => "strong_positive".into(),
        (Some(r), _) if r < -0.5 => "strong_negative".into(),
        (Some(r), _) if r > 0.0 => "positive".into(),
        (Some(r), _) if r < 0.0 => "negative".into(),
        _ => "neutral".into(),
    };
    Some(RocResult {
        roc_5: r5,
        roc_10: r10,
        momentum: mom,
    })
}

pub fn compute_cmo(candles: &[Candle]) -> Option<CmoResult> {
    let period = 14;
    let p = closes(candles);
    if p.len() < period + 1 {
        return None;
    }
    let mut sum_up = 0.0;
    let mut sum_down = 0.0;
    for i in (p.len() - period)..p.len() {
        let diff = p[i] - p[i - 1];
        if diff > 0.0 {
            sum_up += diff;
        } else {
            sum_down += -diff;
        }
    }
    let cmo = if sum_up + sum_down == 0.0 {
        0.0
    } else {
        (sum_up - sum_down) / (sum_up + sum_down) * 100.0
    };
    let signal = if cmo > 50.0 {
        "overbought".into()
    } else if cmo < -50.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(CmoResult { cmo, signal })
}

pub fn compute_elder_ray(candles: &[Candle]) -> Option<ElderRayResult> {
    let period: usize = 13;
    if candles.len() < period {
        return None;
    }
    let (p, hs, ls) = (closes(candles), highs(candles), lows(candles));
    let e = compute_ema_values(&p, period);
    if e.is_empty() {
        return None;
    }
    let ema = *e.last().unwrap();
    let bp = hs.last().unwrap() - ema;
    let be = ls.last().unwrap() - ema;
    let signal = if bp > 0.0 && be > 0.0 {
        "bullish".into()
    } else if bp < 0.0 && be < 0.0 {
        "bearish".into()
    } else {
        "mixed".into()
    };
    Some(ElderRayResult {
        bull_power: bp,
        bear_power: be,
        signal,
    })
}

pub fn compute_dpo(candles: &[Candle]) -> Option<DpoResult> {
    let period = 20;
    let p = closes(candles);
    let ps = period / 2 + 1;
    if p.len() < period + ps {
        return None;
    }
    let sma = p[p.len() - period - ps..p.len() - ps].iter().sum::<f64>() / period as f64;
    let dpo = p.last().unwrap() - sma;
    let signal = if dpo > 0.0 {
        "bullish".into()
    } else if dpo < 0.0 {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(DpoResult { dpo, signal })
}
