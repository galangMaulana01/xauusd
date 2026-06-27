use super::analysis::*;
use super::bayesian_update::*;
use super::candlestick_patterns::*;
use super::chart_transforms::*;


use super::garch_variants::*;
use super::information_theory::*;
use super::momentum::*;
use super::pivots_ehlers::*;
use super::risk_advanced::*;
use super::risk_advanced2::*;
use super::signal_processing::*;
use super::statistical::*;
use super::statistical_tests::*;
use super::timeseries_models::*;
use super::trend::*;
use super::trend_momentum_new::*;
use super::volatility::*;
use super::volatility_new::*;
use super::dtw::*;
use super::pca_features::*;
use crate::math::helpers::closes;
use crate::math::structs::*;
use std::collections::HashMap;

pub fn compute_probability(preds: &Predictions) -> ProbabilityScore {
    let mut details: Vec<ScoreDetail> = Vec::new();
    let mut net = 0.0f64;
    let mut max_possible = 0.0f64;

    macro_rules! score {
        ($name:expr, $cond:expr, $weight:expr) => {
            max_possible += $weight;
            let (s, sig) = if $cond > 0.05 {
                net += $weight;
                ($weight, "bullish")
            } else if $cond < -0.05 {
                net -= $weight;
                (-$weight, "bearish")
            } else {
                (0.0, "neutral")
            };
            if s != 0.0 {
                details.push(ScoreDetail {
                    indicator: $name.to_string(),
                    score: s,
                    weight: $weight,
                    signal: sig.to_string(),
                });
            }
        };
        ($name:expr, $cond_bull:expr, $cond_bear:expr, $weight:expr) => {
            max_possible += $weight;
            let (s, sig) = if $cond_bull {
                net += $weight;
                ($weight, "bullish")
            } else if $cond_bear {
                net -= $weight;
                (-$weight, "bearish")
            } else {
                (0.0, "neutral")
            };
            details.push(ScoreDetail {
                indicator: $name.to_string(),
                score: s,
                weight: $weight,
                signal: sig.to_string(),
            });
        };
    }

    if let Some(ref lr) = preds.linear_regression {
        score!("LinReg", lr.slope, 2.0);
    }
    if let Some(ref e) = preds.ema {
        score!("EMA9/21", e.trend == "bullish", e.trend == "bearish", 2.0);
        score!(
            "EMA Cross",
            e.crossover == "bullish_cross",
            e.crossover == "bearish_cross",
            1.5
        );
    }
    if let Some(ref r) = preds.rsi {
        score!("RSI", r.signal == "oversold", r.signal == "overbought", 1.5);
    }
    if let Some(ref b) = preds.bollinger {
        score!("Boll %B", b.percent_b < 0.2, b.percent_b > 0.8, 1.0);
    }
    if let Some(ref m) = preds.macd {
        score!("MACD", m.histogram > 0.0, m.histogram < 0.0, 2.0);
        score!(
            "MACD Cross",
            m.crossover == "bullish",
            m.crossover == "bearish",
            1.5
        );
    }
    if let Some(ref c) = preds.cci {
        score!("CCI", c.signal == "oversold", c.signal == "overbought", 1.0);
    }
    if let Some(ref s) = preds.stochastic {
        score!(
            "Stoch",
            s.signal == "oversold",
            s.signal == "overbought",
            1.0
        );
    }
    if let Some(ref w) = preds.williams_r {
        score!(
            "Williams%R",
            w.signal == "oversold",
            w.signal == "overbought",
            0.5
        );
    }
    if let Some(ref a) = preds.adx {
        if a.pdi > a.ndi {
            net += 1.0;
            details.push(ScoreDetail {
                indicator: "ADX+DI/-DI".into(),
                score: 1.0,
                weight: 1.0,
                signal: "bullish".into(),
            });
        } else if a.ndi > a.pdi {
            net -= 1.0;
            details.push(ScoreDetail {
                indicator: "ADX+DI/-DI".into(),
                score: -1.0,
                weight: 1.0,
                signal: "bearish".into(),
            });
        } else {
            details.push(ScoreDetail {
                indicator: "ADX+DI/-DI".into(),
                score: 0.0,
                weight: 1.0,
                signal: "neutral".into(),
            });
        }
        max_possible += 1.0;
    }
    if let Some(ref p) = preds.parabolic_sar {
        score!("ParabolicSAR", p.trend == "up", p.trend == "down", 1.0);
    }
    if let Some(ref e) = preds.elder_ray {
        score!(
            "Elder-Ray",
            e.signal == "bullish",
            e.signal == "bearish",
            1.0
        );
    }
    if let Some(ref c) = preds.choppiness {
        if c.market_type == "trending" {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "Choppiness".into(),
                score: 0.5,
                weight: 0.5,
                signal: "trending".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref r) = preds.roc {
        score!(
            "ROC",
            r.momentum == "strong_positive" || r.momentum == "positive",
            r.momentum == "strong_negative" || r.momentum == "negative",
            0.5
        );
    }
    if let Some(ref z) = preds.z_score {
        if z.outlier && z.z_score > 0.0 {
            net -= 1.0;
            details.push(ScoreDetail {
                indicator: "Z-Score Outlier".into(),
                score: -1.0,
                weight: 1.0,
                signal: "bearish".into(),
            });
            max_possible += 1.0;
        } else if z.outlier && z.z_score < 0.0 {
            net += 1.0;
            details.push(ScoreDetail {
                indicator: "Z-Score Outlier".into(),
                score: 1.0,
                weight: 1.0,
                signal: "bullish".into(),
            });
            max_possible += 1.0;
        }
    }
    if let Some(ref corr) = preds.correlation {
        score!(
            "Auto-Corr",
            corr.interpretation == "trending",
            corr.interpretation == "mean_reverting",
            0.5
        );
    }
    if let Some(ref ent) = preds.entropy {
        if let Some(h) = ent.hurst_exponent {
            if h > 0.6 {
                net += 0.5;
                details.push(ScoreDetail {
                    indicator: "Hurst".into(),
                    score: 0.5,
                    weight: 0.5,
                    signal: "trending".into(),
                });
                max_possible += 0.5;
            }
        }
    }
    if let Some(ref m) = preds.markov {
        score!(
            "Markov",
            m.regime == "bullish_biased",
            m.regime == "bearish_biased",
            1.5
        );
    }
    if let Some(ref ik) = preds.ichimoku {
        if let (Some(t), Some(k)) = (ik.tenkan_sen, ik.kijun_sen) {
            score!("Ichimoku TK", t > k, k > t, 1.0);
        }
    }
    if let Some(ref ps) = preds.path_signature {
        score!(
            "Path Sig",
            ps.signal == "bullish",
            ps.signal == "bearish",
            1.0
        );
    }
    if let Some(ref v) = preds.vortex {
        if v.vi_plus > v.vi_minus {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "Vortex".into(),
                score: 0.5,
                weight: 0.5,
                signal: "bullish".into(),
            });
            max_possible += 0.5;
        } else if v.vi_minus > v.vi_plus {
            net -= 0.5;
            details.push(ScoreDetail {
                indicator: "Vortex".into(),
                score: -0.5,
                weight: 0.5,
                signal: "bearish".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref c) = preds.cmo {
        score!("CMO", c.signal == "oversold", c.signal == "overbought", 0.5);
    }
    if let Some(ref ou) = preds.ou_process {
        if ou.theta > 0.0 && ou.half_life > 0.0 {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "OU MeanRev".into(),
                score: 0.5,
                weight: 0.5,
                signal: "mean_reverting".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref d) = preds.dpo {
        score!("DPO", d.signal == "bullish", d.signal == "bearish", 0.5);
    }
    if let Some(ref a) = preds.aroon {
        score!("Aroon", a.signal == "uptrend", a.signal == "downtrend", 1.5);
    }
    if let Some(ref f) = preds.fisher {
        score!("Fisher", f.signal == "bullish", f.signal == "bearish", 1.0);
    }
    if let Some(ref t) = preds.tsi {
        score!("TSI", t.signal == "bullish", t.signal == "bearish", 1.0);
    }
    if let Some(ref k) = preds.kst {
        score!("KST", k.signal == "bullish", k.signal == "bearish", 1.0);
    }
    if let Some(ref fd) = preds.fractal_dim {
        if fd.market_type == "trending" {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "FractalDim".into(),
                score: 0.5,
                weight: 0.5,
                signal: "trending".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref pe) = preds.perm_entropy {
        if pe.signal == "structured" {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "PermEntropy".into(),
                score: 0.5,
                weight: 0.5,
                signal: "structured".into(),
            });
            max_possible += 0.5;
        } else if pe.signal == "chaotic" {
            net -= 0.5;
            details.push(ScoreDetail {
                indicator: "PermEntropy".into(),
                score: -0.5,
                weight: 0.5,
                signal: "chaotic".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref cv) = preds.chaikin_vol {
        if cv.signal == "expanding" {
            net += 0.3;
            details.push(ScoreDetail {
                indicator: "ChaikinVol".into(),
                score: 0.3,
                weight: 0.3,
                signal: "expanding".into(),
            });
            max_possible += 0.3;
        }
    }
    if let Some(ref l) = preds.lyapunov {
        if l.signal == "stable" {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "Lyapunov".into(),
                score: 0.5,
                weight: 0.5,
                signal: "stable".into(),
            });
            max_possible += 0.5;
        } else if l.signal == "chaotic" {
            net -= 0.5;
            details.push(ScoreDetail {
                indicator: "Lyapunov".into(),
                score: -0.5,
                weight: 0.5,
                signal: "chaotic".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref s) = preds.skewness {
        score!(
            "Skewness",
            s.signal == "left_skewed",
            s.signal == "right_skewed",
            0.5
        );
    }
    if let Some(ref k) = preds.kurtosis {
        if k.signal == "leptokurtic" {
            net -= 0.3;
            details.push(ScoreDetail {
                indicator: "Kurtosis".into(),
                score: -0.3,
                weight: 0.3,
                signal: "fat_tail".into(),
            });
            max_possible += 0.3;
        }
    }
    if let Some(ref ht) = preds.hill_tail {
        if ht.signal == "fat_tailed" {
            net -= 0.5;
            details.push(ScoreDetail {
                indicator: "HillTail".into(),
                score: -0.5,
                weight: 0.5,
                signal: "fat_tail".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref dfa) = preds.dfa {
        if dfa.interpretation == "persistent" {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "DFA".into(),
                score: 0.5,
                weight: 0.5,
                signal: "persistent".into(),
            });
            max_possible += 0.5;
        } else if dfa.interpretation == "anti_persistent" {
            net -= 0.5;
            details.push(ScoreDetail {
                indicator: "DFA".into(),
                score: -0.5,
                weight: 0.5,
                signal: "anti_persistent".into(),
            });
            max_possible += 0.5;
        }
    }
    if let Some(ref re) = preds.renyi_entropy {
        if re.signal == "high_uncertainty" {
            net -= 0.3;
            details.push(ScoreDetail {
                indicator: "RenyiEntropy".into(),
                score: -0.3,
                weight: 0.3,
                signal: "high_uncertainty".into(),
            });
            max_possible += 0.3;
        } else if re.signal == "low_uncertainty" {
            net += 0.3;
            details.push(ScoreDetail {
                indicator: "RenyiEntropy".into(),
                score: 0.3,
                weight: 0.3,
                signal: "low_uncertainty".into(),
            });
            max_possible += 0.3;
        }
    }
    if let Some(ref vr) = preds.variance_ratio {
        if vr.signal == "random_walk" {
            net += 0.3;
            details.push(ScoreDetail {
                indicator: "VarRatio".into(),
                score: 0.3,
                weight: 0.3,
                signal: "random_walk".into(),
            });
            max_possible += 0.3;
        }
    }
    if let Some(ref mi) = preds.mutual_info {
        if mi.signal == "dependent" {
            net += 0.5;
            details.push(ScoreDetail {
                indicator: "MutualInfo".into(),
                score: 0.5,
                weight: 0.5,
                signal: "dependent".into(),
            });
            max_possible += 0.5;
        }
    }

    // ─── Scoring for Batch 4+ indicators (from extra HashMap) ───
    let ex = &preds.extra;

    // Stochastic RSI
    if let Some(v) = ex.get("stoch_rsi") {
        if let (Some(k), Some(d)) = (v.get("k").and_then(|x| x.as_f64()), v.get("d").and_then(|x| x.as_f64())) {
            max_possible += 1.5;
            let (s, sig) = if k < 20.0 && d < 20.0 { net += 1.5; (1.5, "oversold_bullish") }
                else if k > 80.0 && d > 80.0 { net -= 1.5; (-1.5, "overbought_bearish") }
                else if k > d { net += 0.5; (0.5, "bullish") }
                else { net -= 0.5; (-0.5, "bearish") };
            details.push(ScoreDetail { indicator: "StochRSI".into(), score: s, weight: 1.5, signal: sig.into() });
        }
    }

    // Ultimate Oscillator
    if let Some(v) = ex.get("ultimate_oscillator") {
        if let Some(uo) = v.get("uo").and_then(|x| x.as_f64()) {
            max_possible += 1.0;
            let (s, sig) = if uo < 30.0 { net += 1.0; (1.0, "oversold") }
                else if uo > 70.0 { net -= 1.0; (-1.0, "overbought") }
                else { (0.0, "neutral") };
            if s != 0.0 { details.push(ScoreDetail { indicator: "UltimateOsc".into(), score: s, weight: 1.0, signal: sig.into() }); }
        }
    }

    // PPO (Percentage Price Oscillator)
    if let Some(v) = ex.get("ppo") {
        if let Some(h) = v.get("histogram").and_then(|x| x.as_f64()) {
            max_possible += 1.0;
            let (s, sig) = if h > 0.0 { net += 1.0; (1.0, "bullish") }
                else { net -= 1.0; (-1.0, "bearish") };
            details.push(ScoreDetail { indicator: "PPO".into(), score: s, weight: 1.0, signal: sig.into() });
        }
    }

    // TRIX
    if let Some(v) = ex.get("trix") {
        if let Some(t) = v.get("trix").and_then(|x| x.as_f64()) {
            max_possible += 0.5;
            let (s, sig) = if t > 0.0 { net += 0.5; (0.5, "bullish") }
                else { net -= 0.5; (-0.5, "bearish") };
            details.push(ScoreDetail { indicator: "TRIX".into(), score: s, weight: 0.5, signal: sig.into() });
        }
    }

    // Connors RSI
    if let Some(v) = ex.get("connors_rsi") {
        if let Some(crsi) = v.get("crsi").and_then(|x| x.as_f64()) {
            max_possible += 1.0;
            let (s, sig) = if crsi < 10.0 { net += 1.0; (1.0, "extremely_oversold") }
                else if crsi > 90.0 { net -= 1.0; (-1.0, "extremely_overbought") }
                else { (0.0, "neutral") };
            if s != 0.0 { details.push(ScoreDetail { indicator: "ConnorsRSI".into(), score: s, weight: 1.0, signal: sig.into() }); }
        }
    }

    // Schaff Trend Cycle
    if let Some(v) = ex.get("schaff_tc") {
        if let Some(stc) = v.get("stc").and_then(|x| x.as_f64()) {
            max_possible += 1.0;
            let (s, sig) = if stc < 25.0 { net += 1.0; (1.0, "oversold") }
                else if stc > 75.0 { net -= 1.0; (-1.0, "overbought") }
                else { (0.0, "neutral") };
            if s != 0.0 { details.push(ScoreDetail { indicator: "SchaffTC".into(), score: s, weight: 1.0, signal: sig.into() }); }
        }
    }

    // RVI (Relative Vigor Index)
    if let Some(v) = ex.get("rvi") {
        if let Some(rvi) = v.get("rvi").and_then(|x| x.as_f64()) {
            if let Some(sig_v) = v.get("signal_value").and_then(|x| x.as_f64()) {
                max_possible += 0.5;
                let (s, sig) = if rvi > sig_v { net += 0.5; (0.5, "bullish") }
                    else { net -= 0.5; (-0.5, "bearish") };
                details.push(ScoreDetail { indicator: "RVI".into(), score: s, weight: 0.5, signal: sig.into() });
            }
        }
    }

    // Mass Index (reversal detection)
    if let Some(v) = ex.get("mass_index") {
        if let Some(mi_val) = v.get("mass_index").and_then(|x| x.as_f64()) {
            if mi_val > 27.0 {
                max_possible += 1.0;
                net += 0.0; // Neutral but high attention - potential reversal
                details.push(ScoreDetail { indicator: "MassIndex".into(), score: 0.0, weight: 1.0, signal: "reversal_warning".into() });
            }
        }
    }

    // Balance of Power
    if let Some(v) = ex.get("balance_of_power") {
        if let Some(bop) = v.get("bop").and_then(|x| x.as_f64()) {
            max_possible += 0.5;
            let (s, sig) = if bop > 0.2 { net += 0.5; (0.5, "bullish") }
                else if bop < -0.2 { net -= 0.5; (-0.5, "bearish") }
                else { (0.0, "neutral") };
            if s != 0.0 { details.push(ScoreDetail { indicator: "BOP".into(), score: s, weight: 0.5, signal: sig.into() }); }
        }
    }

    // Risk context: Kelly Criterion (informational - doesn't change direction)
    if let Some(v) = ex.get("kelly") {
        if let Some(kf) = v.get("kelly_fraction").and_then(|x| x.as_f64()) {
            if kf > 0.0 {
                details.push(ScoreDetail { indicator: "Kelly".into(), score: 0.0, weight: 0.0, signal: format!("f={:.2}%", kf * 100.0) });
            }
        }
    }

    let prob_up = 50.0 + (net / max_possible.max(1.0) * 50.0).clamp(-50.0, 50.0);
    let confidence = if details.len() >= 20 && max_possible > 15.0 {
        "high".into()
    } else if details.len() >= 10 {
        "medium".into()
    } else {
        "low".into()
    };

    ProbabilityScore {
        overall_score: net,
        max_score: max_possible,
        probability_up: prob_up.clamp(0.0, 100.0),
        confidence,
        detail: details,
    }
}

pub fn compute_predictions(candles: &[Candle]) -> Predictions {
    let p = closes(candles);
    let preds = Predictions {
        linear_regression: compute_linear_regression(&p),
        ema: compute_ema_result(candles),
        rsi: compute_rsi(candles),
        bollinger: compute_bollinger(candles),
        fourier: compute_fourier(candles),
        volatility: compute_volatility(candles),
        ichimoku: compute_ichimoku(candles),
        correlation: compute_correlation_result(candles),
        entropy: compute_entropy_result(candles),
        roc: compute_roc_result(candles),
        z_score: compute_zscore_result(candles),
        macd: compute_macd(candles),
        stochastic: compute_stochastic(candles),
        williams_r: compute_williams(candles),
        cci: compute_cci(candles),
        adx: compute_adx(candles),
        parabolic_sar: compute_parabolic_sar(candles),
        elder_ray: compute_elder_ray(candles),
        choppiness: compute_choppiness(candles),
        markov: compute_markov(candles),
        path_signature: compute_path_signature(candles),
        vortex: compute_vortex(candles),
        kama: compute_kama(candles),
        cmo: compute_cmo(candles),
        ou_process: compute_ou_process(candles),
        dpo: compute_dpo(candles),
        aroon: compute_aroon(candles),
        fisher: compute_fisher(candles),
        tsi: compute_tsi(candles),
        kst: compute_kst(candles),
        fractal_dim: compute_fractal_dim(candles),
        perm_entropy: compute_perm_entropy(candles),
        chaikin_vol: compute_chaikin_vol(candles),
        lyapunov: compute_lyapunov(candles),
        skewness: compute_skewness(candles),
        kurtosis: compute_kurtosis(candles),
        hill_tail: compute_hill_tail(candles),
        dfa: compute_dfa(candles),
        renyi_entropy: compute_renyi_entropy(candles),
        variance_ratio: compute_variance_ratio(candles),
        mutual_info: compute_mutual_info(candles),
        supertrend: compute_supertrend(candles),
        probability: None,
        extra: compute_extra(candles),
    };
    let prob = compute_probability(&preds);
    Predictions {
        probability: Some(prob),
        ..preds
    }
}

/// Compute all Batch 4+ indicators stored in the extra HashMap
fn compute_extra(candles: &[Candle]) -> HashMap<String, serde_json::Value> {
    let mut extra = HashMap::new();
    macro_rules! put {
        ($key:expr, $val:expr) => {
            if let Some(v) = $val {
                if let Ok(json) = serde_json::to_value(&v) {
                    extra.insert($key.to_string(), json);
                }
            }
        };
    }
    // Trend/Momentum New
    put!("stoch_rsi", compute_stoch_rsi(candles));
    put!("ultimate_oscillator", compute_ultimate_oscillator(candles));
    put!("ppo", compute_ppo(candles));
    put!("trix", compute_trix(candles));
    put!("balance_of_power", compute_balance_of_power(candles));
    put!("rvi", compute_rvi(candles));
    put!("schaff_tc", compute_schaff_trend_cycle(candles));
    put!("zlema", compute_zlema(candles));
    put!("t3", compute_t3(candles));
    put!("mcginley", compute_mcginley_dynamic(candles));
    put!("connors_rsi", compute_connors_rsi(candles));
    put!("mass_index", compute_mass_index(candles));
    // Risk Metrics
    put!("max_drawdown", max_drawdown(candles));
    put!("sharpe_ratio", sharpe_ratio(candles));
    put!("sortino_ratio", sortino_ratio(candles));
    put!("var_95", value_at_risk(candles));
    put!("cvar", conditional_var(candles));
    put!("kelly", kelly_criterion(candles));
    put!("omega", omega_ratio(candles));
    put!("garch", garch(candles));
    put!("ewma_vol", ewma_volatility(candles));
    put!("hp_filter", hp_filter(candles));
    put!("cf_var", cornish_fisher_var(candles));
    put!("mc_var", monte_carlo_var(candles));
    put!("bootstrap_ci", bootstrap_confidence_interval(candles));
    put!("haar_denoise", haar_denoise(candles));
    put!("emd", empirical_mode_decomposition(candles));
    put!("ssa", ssa(candles));
    // Pivot Points
    put!("camarilla_pivot", camarilla_pivots(candles));
    put!("woodie_pivot", woodie_pivots(candles));
    put!("demark_pivot", demark_pivots(candles));
    put!("fibonacci_pivot", fibonacci_pivots(candles));
    // Ehlers Indicators
    // Volatility New
    put!("yang_zhang", compute_yang_zhang(candles, None));
    put!("rogers_satchell", compute_rogers_satchell(candles, None));
    put!("bipower_variation", compute_bipower_variation(candles, None));
    put!("realized_variance", compute_realized_variance(candles, None));
    // Statistical Tests
    put!("jarque_bera", compute_jarque_bera(candles));
    put!("ljung_box", compute_ljung_box(candles));
    put!("runs_test", compute_runs_test(candles));
    put!("cusum", compute_cusum(candles));
    put!("adf_test", compute_adf(candles));
    put!("kpss_test", compute_kpss(candles));
    put!("pacf", compute_pacf(candles));
    // Candlestick Patterns
    put!("candlestick_patterns", detect_candlestick_patterns(candles));
    // Time Series Models
    put!("ar_model", compute_ar(candles));
    put!("holt_winters", compute_holt_winters(candles));
    put!("theta_model", compute_theta(candles));
    put!("coppock", compute_coppock(candles));
    put!("tema", compute_tema(candles));
    put!("savitzky_golay", compute_savitzky_golay(candles));
    // Information Theory
    put!("approx_entropy", compute_approximate_entropy(candles));
    put!("transfer_entropy", compute_transfer_entropy(candles));
    put!("multiscale_entropy", compute_multiscale_entropy(candles));
    put!("shannon_entropy", compute_shannon_entropy(candles));
    put!("fisher_information", compute_fisher_information(candles));
    put!("dcca", compute_dcca(candles));
    // Chart Transforms
    put!("heikin_ashi", compute_heikin_ashi(candles));
    put!("renko", compute_renko(candles));
    put!("point_figure", compute_point_figure(candles));
    put!("support_resistance", compute_support_resistance(candles));
    put!("lr_channel", compute_linear_regression_channel(candles));
    // GARCH Variants
    put!("gjr_garch", compute_gjr_garch(candles));
    put!("egarch", compute_egarch(candles));
    // Risk Advanced 2
    put!("calmar_ratio", calmar_ratio(candles));
    put!("sterling_ratio", sterling_ratio(candles));
    // Signal Processing
    put!("dct_trend", compute_dct(candles));
    put!("kernel_regression", compute_kernel_regression(candles));
    put!("henderson_ma", compute_henderson(candles));
    put!("baxter_king", compute_bandpass(candles));
    put!("ewt", compute_empirical_wavelet(candles));
    // SSA from signal_processing (different implementation from risk_advanced)
    put!("ssa_decomposition", compute_ssa(candles));
    // Phase 2: Intelligence Layer
    put!("dtw", compute_dtw(candles));
    put!("multi_scale_dtw", compute_multi_scale_dtw(candles));
    put!("bayesian_weights", compute_bayesian_weights(candles));
    put!("prediction_confidence", compute_prediction_confidence(candles));
    put!("regime_state", compute_regime_state(candles));
    // Phase 2: PCA Feature Selection
    put!("pca", compute_pca(candles));
    put!("feature_redundancy", compute_feature_redundancy(candles));
    put!("information_gain", compute_information_gain(candles));
    // ── Unwired indicators from existing modules ──
    // Trend/Momentum New - ALMA
    put!("alma", compute_alma(candles));
    // Trend - additional indicators
    put!("fibonacci", compute_fibonacci(candles));
    put!("pivot_points", compute_pivot_points(candles));
    put!("wma", compute_wma_result(candles));
    put!("donchian", compute_donchian(candles));
    put!("dema", compute_dema(candles));
    // Chart Transforms - Ehlers Stochastic RSI
    put!("ehlers_stoch_rsi", compute_ehlers_stochastic_rsi(candles));
    // Volatility - additional indicators
    put!("atr", compute_atr(candles));
    put!("keltner", compute_keltner(candles));
    put!("garman_klass", compute_garman_klass(candles));
    put!("parkinson", compute_parkinson(candles));
    // GARCH Variants - additional models
    put!("garch21", compute_garch21(candles));
    put!("component_garch", compute_component_garch(candles));
    put!("parkinson_vol", compute_parkinson_vol(candles));
    put!("meilijson_vol", compute_meilijson_vol(candles));
    // Time Series Models - RMI
    put!("rmi", compute_rmi(candles));
    // Statistical - Kalman filter
    put!("kalman", compute_kalman(candles));
    // Risk Advanced 2 - additional risk metrics
    put!("mae", maximum_adverse_excursion(candles));
    put!("mfe", maximum_favorable_excursion(candles));
    put!("omega_thresholds", omega_ratio_thresholds(candles));
    put!("gain_to_pain", gain_to_pain_ratio(candles));
    put!("tail_ratio", tail_ratio(candles));
    put!("profit_factor", profit_factor(candles));
    // Ehlers indicators
    put!("ehlers_itrend", ehlers_instantaneous_trendline(candles));
    put!("mesa_sine", mesa_sine_wave(candles));
    put!("ehlers_cyber_cycle", ehlers_cyber_cycle(candles));
    put!("ehlers_fisher", ehlers_fisher_transform(candles));
    put!("center_of_gravity", center_of_gravity(candles));
    // Volatility New - Garman-Klass Yang-Zhang
    put!("gkyz", compute_garman_klass_yang_zhang(candles, None));
    extra
}
