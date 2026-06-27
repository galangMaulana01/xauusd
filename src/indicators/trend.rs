use crate::math::helpers::*;
use crate::math::structs::*;

pub fn compute_linear_regression(prices: &[f64]) -> Option<LinearRegressionResult> {
    let n = prices.len();
    if n < 5 {
        return None;
    }
    let x_mean = (n - 1) as f64 / 2.0;
    let y_mean = mean(prices);
    let (mut num, mut den) = (0.0, 0.0);
    for (i, &y) in prices.iter().enumerate() {
        let x = i as f64;
        num += (x - x_mean) * (y - y_mean);
        den += (x - x_mean).powi(2);
    }
    if den == 0.0 {
        return None;
    }
    let slope = num / den;
    let intercept = y_mean - slope * x_mean;
    let predicted_close = slope * (n - 1) as f64 + intercept;
    let (mut ss_res, mut ss_tot) = (0.0, 0.0);
    for (i, &y) in prices.iter().enumerate() {
        let y_hat = slope * i as f64 + intercept;
        ss_res += (y - y_hat).powi(2);
        ss_tot += (y - y_mean).powi(2);
    }
    let r_squared = if ss_tot == 0.0 {
        0.0
    } else {
        1.0 - ss_res / ss_tot
    };
    let direction = if slope > 0.0 {
        "uptrend".into()
    } else if slope < 0.0 {
        "downtrend".into()
    } else {
        "sideways".into()
    };
    Some(LinearRegressionResult {
        predicted_close,
        slope,
        r_squared,
        direction,
    })
}

pub fn compute_fibonacci(candles: &[Candle]) -> Option<FibonacciResult> {
    if candles.len() < 10 {
        return None;
    }
    let (mut h, mut l) = (f64::MIN, f64::MAX);
    for c in candles {
        let (hi, lo) = (c.high as f64, c.low as f64);
        if hi > h {
            h = hi;
        }
        if lo < l {
            l = lo;
        }
    }
    let range = h - l;
    if range <= 0.0 {
        return None;
    }
    Some(FibonacciResult {
        high: h,
        low: l,
        retracement_236: h - 0.236 * range,
        retracement_382: h - 0.382 * range,
        retracement_500: h - 0.5 * range,
        retracement_618: h - 0.618 * range,
        retracement_786: h - 0.786 * range,
        extension_1272: h + 1.272 * range,
        extension_1618: h + 1.618 * range,
        extension_2618: h + 2.618 * range,
    })
}

pub fn compute_ema_result(candles: &[Candle]) -> Option<EmaResult> {
    let p = closes(candles);
    let e9 = compute_ema_values(&p, 9);
    let e21 = compute_ema_values(&p, 21);
    if e9.is_empty() || e21.is_empty() {
        return None;
    }
    let (l9, l21) = (*e9.last().unwrap(), *e21.last().unwrap());
    let (p9, p21) = (
        if e9.len() > 1 { e9[e9.len() - 2] } else { l9 },
        if e21.len() > 1 {
            e21[e21.len() - 2]
        } else {
            l21
        },
    );
    let crossover = if p9 <= p21 && l9 > l21 {
        "bullish_cross".into()
    } else if p9 >= p21 && l9 < l21 {
        "bearish_cross".into()
    } else {
        "no_cross".into()
    };
    let trend = if l9 > l21 {
        "bullish".into()
    } else {
        "bearish".into()
    };
    Some(EmaResult {
        ema9: l9,
        ema21: l21,
        crossover,
        trend,
    })
}

pub fn compute_pivot_points(candles: &[Candle]) -> Option<PivotPointsResult> {
    let c = candles.last()?;
    let (h, l, cl) = (c.high as f64, c.low as f64, c.close as f64);
    let pp = (h + l + cl) / 3.0;
    Some(PivotPointsResult {
        pp,
        r1: 2.0 * pp - l,
        r2: pp + (h - l),
        r3: h + 2.0 * (pp - l),
        s1: 2.0 * pp - h,
        s2: pp - (h - l),
        s3: l - 2.0 * (h - pp),
    })
}

pub fn compute_ichimoku(candles: &[Candle]) -> Option<IchimokuResult> {
    if candles.len() < 9 {
        return None;
    }
    let (hs, ls, ps) = (highs(candles), lows(candles), closes(candles));
    let tenkan = Some((highest(&hs[hs.len() - 9..]) + lowest(&ls[ls.len() - 9..])) / 2.0);
    let kijun = if hs.len() >= 26 {
        Some((highest(&hs[hs.len() - 26..]) + lowest(&ls[ls.len() - 26..])) / 2.0)
    } else {
        None
    };
    let sa = match (tenkan, kijun) {
        (Some(t), Some(k)) => Some((t + k) / 2.0),
        _ => None,
    };
    let sb = if hs.len() >= 52 {
        Some((highest(&hs[hs.len() - 52..]) + lowest(&ls[ls.len() - 52..])) / 2.0)
    } else {
        None
    };
    let ch = if ps.len() >= 26 {
        Some(ps[ps.len() - 26])
    } else {
        None
    };
    Some(IchimokuResult {
        tenkan_sen: tenkan,
        kijun_sen: kijun,
        senkou_span_a: sa,
        senkou_span_b: sb,
        chikou_span: ch,
    })
}

pub fn compute_wma_result(candles: &[Candle]) -> Option<WmaResult> {
    let p = closes(candles);
    let w10 = if p.len() >= 10 {
        let w = &p[p.len() - 10..];
        Some(
            w.iter()
                .enumerate()
                .map(|(i, &v)| v * (i + 1) as f64)
                .sum::<f64>()
                / 55.0,
        )
    } else {
        None
    };
    let h9 = if p.len() >= 16 {
        let half = 9usize / 2; // period/2
        let sqrtp = (9.0_f64).sqrt() as usize; // sqrt(period)
        let mut raw_vals = Vec::new();
        for i in half..p.len() {
            let wh: f64 = p[i - half..i]
                .iter()
                .enumerate()
                .map(|(j, &v)| v * (j + 1) as f64)
                .sum::<f64>()
                / ((half * (half + 1)) / 2) as f64;
            let start = if i >= 9 { i - 9 } else { 0 };
            let full_len = i - start;
            let wf: f64 = p[start..i]
                .iter()
                .enumerate()
                .map(|(j, &v)| v * (j + 1) as f64)
                .sum::<f64>()
                / ((full_len * (full_len + 1)) / 2) as f64;
            raw_vals.push(2.0 * wh - wf);
        }
        if raw_vals.len() >= sqrtp {
            Some(
                raw_vals[raw_vals.len() - sqrtp..]
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| v * (j + 1) as f64)
                    .sum::<f64>()
                    / ((sqrtp * (sqrtp + 1)) / 2) as f64,
            )
        } else {
            None
        }
    } else {
        None
    };
    Some(WmaResult {
        wma_10: w10,
        hull_ma_9: h9,
    })
}

pub fn compute_macd(candles: &[Candle]) -> Option<MacdResult> {
    let p = closes(candles);
    if p.len() < 35 {
        return None;
    }
    let e12 = compute_ema_values(&p, 12);
    let e26 = compute_ema_values(&p, 26);
    if e12.is_empty() || e26.is_empty() {
        return None;
    }
    let macd_line = e12.last().unwrap() - e26.last().unwrap();
    let macd_vals: Vec<f64> = e12.iter().zip(e26.iter()).map(|(a, b)| a - b).collect();
    let sig = compute_ema_values(&macd_vals, 9);
    let signal_line = if sig.is_empty() {
        macd_line
    } else {
        *sig.last().unwrap()
    };
    let histogram = macd_line - signal_line;
    let crossover = if histogram > 0.0
        && (macd_vals.len() >= 2
            && (macd_vals[macd_vals.len() - 2]
                - if sig.len() >= 2 {
                    sig[sig.len() - 2]
                } else {
                    signal_line
                })
                <= 0.0)
    {
        "bullish".into()
    } else if histogram < 0.0
        && (macd_vals.len() >= 2
            && (macd_vals[macd_vals.len() - 2]
                - if sig.len() >= 2 {
                    sig[sig.len() - 2]
                } else {
                    signal_line
                })
                >= 0.0)
    {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(MacdResult {
        macd_line,
        signal_line,
        histogram,
        crossover,
    })
}

pub fn compute_parabolic_sar(candles: &[Candle]) -> Option<ParabolicSarResult> {
    if candles.len() < 3 {
        return None;
    }
    let (hs, ls) = (highs(candles), lows(candles));
    let mut af = 0.02f64;
    let mut trend = if (candles[0].close as f64) < (candles[1].close as f64) {
        "up".to_string()
    } else {
        "down".to_string()
    };
    let mut ep = if trend == "up" { hs[1] } else { ls[1] };
    let mut sar = if trend == "up" { ls[0] } else { hs[0] };
    for i in 2..candles.len() {
        if trend == "up" {
            if ls[i] < sar {
                trend = "down".to_string();
                sar = ep;
                af = 0.02;
                ep = ls[i];
                // On reversal, SAR jumps to old EP — skip uptrend clamping
                continue;
            }
            if hs[i] > ep {
                ep = hs[i];
                af = (af + 0.02).min(0.2);
            }
            sar = sar + af * (ep - sar);
            if sar > ls[i] {
                sar = ls[i];
            }
            if sar > ls[i - 1] {
                sar = ls[i - 1];
            }
        } else {
            if hs[i] > sar {
                trend = "up".to_string();
                sar = ep;
                af = 0.02;
                ep = hs[i];
                // On reversal, SAR jumps to old EP — skip downtrend clamping
                continue;
            }
            if ls[i] < ep {
                ep = ls[i];
                af = (af + 0.02).min(0.2);
            }
            sar = sar + af * (ep - sar);
            if sar < hs[i] {
                sar = hs[i];
            }
            if sar < hs[i - 1] {
                sar = hs[i - 1];
            }
        }
    }
    Some(ParabolicSarResult {
        sar: Some(sar),
        trend,
    })
}

pub fn compute_donchian(candles: &[Candle]) -> Option<DonchianResult> {
    let period: usize = 20;
    if candles.len() < period {
        return None;
    }
    let (hs, ls) = (highs(candles), lows(candles));
    let n = hs.len();
    let upper = highest(&hs[n - period..]);
    let lower = lowest(&ls[n - period..]);
    Some(DonchianResult {
        upper,
        lower,
        width: upper - lower,
    })
}

pub fn compute_supertrend(candles: &[Candle]) -> Option<SuperTrendResult> {
    let period: usize = 10;
    let mult = 3.0;
    if candles.len() < period + 1 {
        return None;
    }
    let (hs, ls, cs) = (highs(candles), lows(candles), closes(candles));
    let n = hs.len();
    let mut trs = Vec::with_capacity(n);
    trs.push(hs[0] - ls[0]);
    for i in 1..n {
        let tr = (hs[i] - ls[i])
            .max((hs[i] - cs[i - 1]).abs())
            .max((ls[i] - cs[i - 1]).abs());
        trs.push(tr);
    }
    let mut atr = trs[..period].iter().sum::<f64>() / period as f64;
    let mut atr_vals = vec![atr];
    for i in period..n {
        atr = (atr * (period as f64 - 1.0) + trs[i]) / period as f64;
        atr_vals.push(atr);
    }
    let mut supertrend = 0.0f64;
    let mut trend_up = true;
    for i in period..n {
        let hl2 = (hs[i] + ls[i]) / 2.0;
        let upper = hl2 + mult * atr_vals[i - period];
        let lower = hl2 - mult * atr_vals[i - period];
        if trend_up {
            if cs[i] > lower {
                supertrend = lower;
            } else {
                trend_up = false;
                supertrend = upper;
            }
        } else {
            if cs[i] < upper {
                supertrend = upper;
            } else {
                trend_up = true;
                supertrend = lower;
            }
        }
    }
    let trend = if trend_up {
        "bullish".to_string()
    } else {
        "bearish".to_string()
    };
    let direction = if trend_up {
        "up".to_string()
    } else {
        "down".to_string()
    };
    Some(SuperTrendResult {
        value: Some(supertrend),
        trend,
        direction,
    })
}

pub fn compute_adx(candles: &[Candle]) -> Option<AdxResult> {
    let period: usize = 14;
    if candles.len() < period * 2 {
        return None;
    }
    let (hs, ls, cs) = (highs(candles), lows(candles), closes(candles));
    let n = hs.len();
    let mut plus_dm = Vec::with_capacity(n);
    let mut minus_dm = Vec::with_capacity(n);
    let mut trs = Vec::with_capacity(n);
    for i in 1..n {
        let (h, h1) = (hs[i], hs[i - 1]);
        let (l, l1) = (ls[i], ls[i - 1]);
        let (up, down) = (h - h1, l1 - l);
        plus_dm.push(if up > down && up > 0.0 { up } else { 0.0 });
        minus_dm.push(if down > up && down > 0.0 { down } else { 0.0 });
        let tr = (h - l)
            .max((h - cs[i - 1]).abs())
            .max((l - cs[i - 1]).abs());
        trs.push(tr);
    }
    let m = trs.len();
    if m < period {
        return None;
    }
    let mut atr = trs[..period].iter().sum::<f64>() / period as f64;
    let mut s_plus = plus_dm[..period].iter().sum::<f64>() / period as f64;
    let mut s_minus = minus_dm[..period].iter().sum::<f64>() / period as f64;
    let mut dx_values = Vec::new();
    let pdi_init = if atr > 0.0 { s_plus / atr * 100.0 } else { 0.0 };
    let ndi_init = if atr > 0.0 {
        s_minus / atr * 100.0
    } else {
        0.0
    };
    let dx_init = if (pdi_init + ndi_init) == 0.0 {
        0.0
    } else {
        (pdi_init - ndi_init).abs() / (pdi_init + ndi_init) * 100.0
    };
    dx_values.push(dx_init);
    for i in period..m {
        atr = (atr * (period as f64 - 1.0) + trs[i]) / period as f64;
        s_plus = (s_plus * (period as f64 - 1.0) + plus_dm[i]) / period as f64;
        s_minus = (s_minus * (period as f64 - 1.0) + minus_dm[i]) / period as f64;
        let pdi = if atr > 0.0 { s_plus / atr * 100.0 } else { 0.0 };
        let ndi = if atr > 0.0 {
            s_minus / atr * 100.0
        } else {
            0.0
        };
        let dx = if (pdi + ndi) == 0.0 {
            0.0
        } else {
            (pdi - ndi).abs() / (pdi + ndi) * 100.0
        };
        dx_values.push(dx);
    }
    let mut adx = dx_values[..period].iter().sum::<f64>() / period as f64;
    for i in period..dx_values.len() {
        adx = (adx * (period as f64 - 1.0) + dx_values[i]) / period as f64;
    }
    let pdi = if atr > 0.0 { s_plus / atr * 100.0 } else { 0.0 };
    let ndi = if atr > 0.0 {
        s_minus / atr * 100.0
    } else {
        0.0
    };
    let strength = if adx > 25.0 {
        "strong".into()
    } else if adx > 20.0 {
        "moderate".into()
    } else {
        "weak".into()
    };
    Some(AdxResult {
        adx,
        pdi,
        ndi,
        trend_strength: strength,
    })
}

pub fn compute_kst(candles: &[Candle]) -> Option<KstResult> {
    let p = closes(candles);
    // Need ROC(30) + SMA window of 15 = 46 minimum data points
    if p.len() < 46 {
        return None;
    }
    let n = p.len();

    // ROC series: roc[i] = (p[i] - p[i-per]) / p[i-per] * 100, for i in per..n
    let roc_series = |per: usize| -> Vec<f64> {
        (per..n)
            .map(|i| (p[i] - p[i - per]) / p[i - per] * 100.0)
            .collect()
    };

    // SMA of last `sma_len` values
    let sma = |series: &[f64], sma_len: usize| -> f64 {
        let start = series.len().saturating_sub(sma_len);
        let slice = &series[start..];
        slice.iter().sum::<f64>() / sma_len as f64
    };

    let roc10 = roc_series(10);
    let roc15 = roc_series(15);
    let roc20 = roc_series(20);
    let roc30 = roc_series(30);

    // RCMA = SMA-smoothed ROC (KST standard per Wikipedia)
    let rcma1 = sma(&roc10, 10);
    let rcma2 = sma(&roc15, 10);
    let rcma3 = sma(&roc20, 10);
    let rcma4 = sma(&roc30, 15);

    let kst = rcma1 + 2.0 * rcma2 + 3.0 * rcma3 + 4.0 * rcma4;
    let signal = if kst > 0.0 {
        "bullish".into()
    } else {
        "bearish".into()
    };
    Some(KstResult { kst, signal })
}

pub fn compute_dema(candles: &[Candle]) -> Option<DemaResult> {
    let period = 14;
    let p = closes(candles);
    if p.len() < period * 2 + 1 {
        return None;
    }
    let e1 = compute_ema_values(&p, period);
    if e1.is_empty() {
        return None;
    }
    let e2 = compute_ema_values(&e1, period);
    if e2.is_empty() {
        return None;
    }
    let dema = 2.0 * e1.last().unwrap() - e2.last().unwrap();
    Some(DemaResult { dema })
}

pub fn compute_aroon(candles: &[Candle]) -> Option<AroonResult> {
    let period = 25;
    if candles.len() < period {
        return None;
    }
    let (hs, ls) = (highs(candles), lows(candles));
    let n = hs.len();
    let mut hi_idx = n - 1;
    let mut lo_idx = n - 1;
    for i in (n - period)..n {
        if hs[i] > hs[hi_idx] {
            hi_idx = i;
        }
        if ls[i] < ls[lo_idx] {
            lo_idx = i;
        }
    }
    let bars_since_high = (n - 1 - hi_idx) as f64;
    let bars_since_low = (n - 1 - lo_idx) as f64;
    let aroon_up = 100.0 * (period as f64 - bars_since_high) / period as f64;
    let aroon_down = 100.0 * (period as f64 - bars_since_low) / period as f64;
    let aroon_osc = aroon_up - aroon_down;
    let signal = if aroon_up > 70.0 && aroon_down < 30.0 {
        "uptrend".into()
    } else if aroon_down > 70.0 && aroon_up < 30.0 {
        "downtrend".into()
    } else {
        "ranging".into()
    };
    Some(AroonResult {
        aroon_up,
        aroon_down,
        aroon_osc,
        signal,
    })
}

pub fn compute_fisher(candles: &[Candle]) -> Option<FisherResult> {
    let period = 10;
    if candles.len() < period + 1 {
        return None;
    }
    let (hs, ls) = (highs(candles), lows(candles));
    let n = hs.len();
    let mut fisher = 0.0f64;
    let mut prev_fisher = 0.0f64;
    for i in (n - period)..n {
        let hh = hs[i - period..=i].iter().cloned().fold(f64::MIN, f64::max);
        let ll = ls[i - period..=i].iter().cloned().fold(f64::MAX, f64::min);
        let mid = (hs[i] + ls[i]) / 2.0;
        let mut x = 0.0;
        if hh != ll {
            x = ((mid - ll) / (hh - ll) - 0.5) * 2.0;
        }
        x = x.clamp(-0.999, 0.999);
        prev_fisher = fisher;
        fisher = 0.5 * ((1.0 + x) / (1.0 - x)).ln() + 0.5 * prev_fisher;
    }
    let signal = if fisher > prev_fisher {
        "bullish".into()
    } else {
        "bearish".into()
    };
    Some(FisherResult {
        fisher,
        trigger: prev_fisher,
        signal,
    })
}

pub fn compute_tsi(candles: &[Candle]) -> Option<TsiResult> {
    let p = closes(candles);
    if p.len() < 50 {
        return None;
    }
    let mut momentum = Vec::with_capacity(p.len());
    for i in 1..p.len() {
        momentum.push(p[i] - p[i - 1]);
    }
    let abs_mom: Vec<f64> = momentum.iter().map(|v| v.abs()).collect();
    let ema1 = compute_ema_values(&momentum, 25);
    let ema2 = compute_ema_values(&abs_mom, 25);
    if ema1.is_empty() || ema2.is_empty() {
        return None;
    }
    let ema3 = compute_ema_values(&ema1, 13);
    let ema4 = compute_ema_values(&ema2, 13);
    if ema3.is_empty() || ema4.is_empty() {
        return None;
    }
    let tsi = if ema4.last().unwrap().abs() < 1e-12 {
        0.0
    } else {
        100.0 * ema3.last().unwrap() / ema4.last().unwrap()
    };
    let signal = if tsi > 0.0 {
        "bullish".into()
    } else {
        "bearish".into()
    };
    Some(TsiResult { tsi, signal })
}

pub fn compute_kama(candles: &[Candle]) -> Option<KamaResult> {
    let period = 10;
    let fast = 2.0 / (2.0 + 1.0);
    let slow = 2.0 / (30.0 + 1.0);
    let p = closes(candles);
    if p.len() < period + 1 {
        return None;
    }
    let mut kama = p[period - 1]; // Initialize with the first price after warmup
    let mut last_er = 0.0;
    for i in period..p.len() {
        let direction = (p[i] - p[i - period]).abs();
        let volatility: f64 = p[i - period..=i]
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .sum();
        let er = if volatility == 0.0 {
            0.0
        } else {
            direction / volatility
        };
        last_er = er;
        let sc = (er * (fast - slow) + slow).powi(2);
        kama = kama + sc * (p[i] - kama);
    }
    Some(KamaResult {
        kama,
        efficiency_ratio: last_er,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::structs::Candle;

    fn mc(high: f32, low: f32, close: f32) -> Candle {
        Candle {
            timestamp: 0,
            open: close,
            high,
            low,
            close,
        }
    }

    /// Parabolic SAR on reversal must use the PRIOR trend's EP, not the new EP.
    #[test]
    fn parabolic_sar_reversal_uses_old_ep() {
        // Uptrend: highs climb 10..24, then crash
        let candles = vec![
            mc(10.0, 8.0, 9.0),
            mc(12.0, 10.0, 11.0),
            mc(14.0, 12.0, 13.0),
            mc(16.0, 14.0, 15.0),
            mc(18.0, 16.0, 17.0),
            mc(20.0, 18.0, 19.0),
            mc(22.0, 20.0, 21.0),
            mc(24.0, 22.0, 23.0),
            // Sharp crash: low=5, triggers downtrend reversal
            mc(10.0, 5.0, 6.0),
        ];
        let r = compute_parabolic_sar(&candles).unwrap();
        assert_eq!(r.trend, "down");
        let sar = r.sar.unwrap();
        // Old bug: SAR = new EP = 5.0 then clamped to ~10.0
        // Fixed: SAR = old EP (24.0 from uptrend) before clamping
        assert!(
            sar >= 20.0,
            "SAR={:.2} should reflect prior uptrend EP (~24.0), not new low EP (~5.0)",
            sar
        );
    }

    /// KST must use SMA (not WMA) for RCMA smoothing per the standard definition.
    #[test]
    fn kst_uses_sma_not_wma() {
        // Quadratic growth → ROC increases over time, so WMA > SMA
        let candles: Vec<Candle> = (0..60)
            .map(|i| {
                let p = 1000.0 + (i as f64).powi(2) * 0.1;
                mc((p + 2.0) as f32, (p - 2.0) as f32, p as f32)
            })
            .collect();
        let r = compute_kst(&candles).unwrap();
        assert!(r.kst > 0.0, "KST should be positive for uptrend");

        // Manually compute expected SMA-based and WMA-based KST
        let p: Vec<f64> = candles.iter().map(|c| c.close as f64).collect();
        let n = p.len();
        let roc = |per: usize| -> Vec<f64> {
            (per..n)
                .map(|i| (p[i] - p[i - per]) / p[i - per] * 100.0)
                .collect()
        };
        let sma_fn = |s: &[f64], len: usize| -> f64 {
            let start = s.len().saturating_sub(len);
            s[start..].iter().sum::<f64>() / len as f64
        };
        let wma_fn = |s: &[f64], len: usize| -> f64 {
            let start = s.len().saturating_sub(len);
            let slice = &s[start..];
            let denom = (len * (len + 1)) as f64 / 2.0;
            slice
                .iter()
                .enumerate()
                .map(|(i, &v)| v * (i + 1) as f64)
                .sum::<f64>()
                / denom
        };
        let r10 = roc(10);
        let r15 = roc(15);
        let r20 = roc(20);
        let r30 = roc(30);
        let sma_kst = sma_fn(&r10, 10)
            + 2.0 * sma_fn(&r15, 10)
            + 3.0 * sma_fn(&r20, 10)
            + 4.0 * sma_fn(&r30, 15);
        let wma_kst = wma_fn(&r10, 10)
            + 2.0 * wma_fn(&r15, 10)
            + 3.0 * wma_fn(&r20, 10)
            + 4.0 * wma_fn(&r30, 15);
        // WMA > SMA for increasing ROC series
        assert!(
            wma_kst > sma_kst,
            "test setup invariant: wma_kst={:.4} should be > sma_kst={:.4}",
            wma_kst,
            sma_kst
        );
        // Code output must match SMA
        assert!(
            (r.kst - sma_kst).abs() < 0.001,
            "KST should match SMA ({:.4}), got {:.4}. WMA would give {:.4}",
            sma_kst,
            r.kst,
            wma_kst
        );
    }

    /// Flat prices → KST must be ~0
    #[test]
    fn kst_flat_prices() {
        let candles: Vec<Candle> = (0..60).map(|_| mc(102.0, 98.0, 100.0)).collect();
        let r = compute_kst(&candles).unwrap();
        assert!(
            r.kst.abs() < 0.01,
            "Flat prices → KST ≈ 0, got {}",
            r.kst
        );
    }
}
