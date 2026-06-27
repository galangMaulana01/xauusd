"""Scoring and prediction engine.
Replaces: src/indicators/scoring.rs
Orchestrates all indicators and produces probability score.
"""
import math
import time
from typing import List, Dict, Any, Optional

from engine.candle import Candle, result_to_dict
from engine.math_utils import closes


def compute_probability(preds: dict) -> dict:
    """Compute probability score from all indicators.
    Exactly matches Rust compute_probability logic.
    """
    details = []
    net = 0.0
    max_possible = 0.0

    def score(name, cond, weight):
        nonlocal net, max_possible
        max_possible += weight
        if cond > 0.05:
            net += weight
            s, sig = weight, "bullish"
        elif cond < -0.05:
            net -= weight
            s, sig = -weight, "bearish"
        else:
            s, sig = 0.0, "neutral"
        if s != 0.0:
            details.append({"indicator": name, "score": s, "weight": weight, "signal": sig})

    def score_bool(name, cond_bull, cond_bear, weight):
        nonlocal net, max_possible
        max_possible += weight
        if cond_bull:
            net += weight
            s, sig = weight, "bullish"
        elif cond_bear:
            net -= weight
            s, sig = -weight, "bearish"
        else:
            s, sig = 0.0, "neutral"
        details.append({"indicator": name, "score": s, "weight": weight, "signal": sig})

    # Named indicators from Predictions struct
    lr = preds.get("linear_regression")
    if lr:
        score("LinReg", lr.get("slope", 0), 2.0)

    e = preds.get("ema")
    if e:
        score_bool("EMA9/21", e.get("trend") == "bullish", e.get("trend") == "bearish", 2.0)
        score_bool("EMA Cross", e.get("crossover") == "bullish_cross", e.get("crossover") == "bearish_cross", 1.5)

    r = preds.get("rsi")
    if r:
        score_bool("RSI", r.get("signal") == "oversold", r.get("signal") == "overbought", 1.5)

    b = preds.get("bollinger")
    if b:
        score_bool("Boll %B", b.get("percent_b", 0.5) < 0.2, b.get("percent_b", 0.5) > 0.8, 1.0)

    m = preds.get("macd")
    if m:
        score("MACD", m.get("histogram", 0), 2.0)
        score_bool("MACD Cross", m.get("crossover") == "bullish", m.get("crossover") == "bearish", 1.5)

    c = preds.get("cci")
    if c:
        score_bool("CCI", c.get("signal") == "oversold", c.get("signal") == "overbought", 1.0)

    s = preds.get("stochastic")
    if s:
        score_bool("Stoch", s.get("signal") == "oversold", s.get("signal") == "overbought", 1.0)

    w = preds.get("williams_r")
    if w:
        score_bool("Williams%R", w.get("signal") == "oversold", w.get("signal") == "overbought", 0.5)

    a = preds.get("adx")
    if a:
        pdi = a.get("pdi", 0)
        ndi = a.get("ndi", 0)
        max_possible += 1.0
        if pdi > ndi:
            net += 1.0
            details.append({"indicator": "ADX+DI/-DI", "score": 1.0, "weight": 1.0, "signal": "bullish"})
        elif ndi > pdi:
            net -= 1.0
            details.append({"indicator": "ADX+DI/-DI", "score": -1.0, "weight": 1.0, "signal": "bearish"})
        else:
            details.append({"indicator": "ADX+DI/-DI", "score": 0.0, "weight": 1.0, "signal": "neutral"})

    p = preds.get("parabolic_sar")
    if p:
        score_bool("ParabolicSAR", p.get("trend") == "up", p.get("trend") == "down", 1.0)

    er = preds.get("elder_ray")
    if er:
        score_bool("Elder-Ray", er.get("signal") == "bullish", er.get("signal") == "bearish", 1.0)

    ch = preds.get("choppiness")
    if ch:
        if ch.get("market_type") == "trending":
            net += 0.5
            details.append({"indicator": "Choppiness", "score": 0.5, "weight": 0.5, "signal": "trending"})
            max_possible += 0.5

    roc = preds.get("roc")
    if roc:
        mom = roc.get("momentum", "")
        score_bool("ROC", mom in ("strong_positive", "positive"), mom in ("strong_negative", "negative"), 0.5)

    z = preds.get("z_score")
    if z:
        if z.get("outlier") and z.get("z_score", 0) > 0.0:
            net -= 1.0
            details.append({"indicator": "Z-Score Outlier", "score": -1.0, "weight": 1.0, "signal": "bearish"})
            max_possible += 1.0
        elif z.get("outlier") and z.get("z_score", 0) < 0.0:
            net += 1.0
            details.append({"indicator": "Z-Score Outlier", "score": 1.0, "weight": 1.0, "signal": "bullish"})
            max_possible += 1.0

    corr = preds.get("correlation")
    if corr:
        score_bool("Auto-Corr", corr.get("interpretation") == "trending", corr.get("interpretation") == "mean_reverting", 0.5)

    ent = preds.get("entropy")
    if ent:
        h = ent.get("hurst_exponent")
        if h is not None and h > 0.6:
            net += 0.5
            details.append({"indicator": "Hurst", "score": 0.5, "weight": 0.5, "signal": "trending"})
            max_possible += 0.5

    mk = preds.get("markov")
    if mk:
        score_bool("Markov", mk.get("regime") == "bullish_biased", mk.get("regime") == "bearish_biased", 1.5)

    ik = preds.get("ichimoku")
    if ik:
        t = ik.get("tenkan_sen")
        k_val = ik.get("kijun_sen")
        if t is not None and k_val is not None:
            score_bool("Ichimoku TK", t > k_val, k_val > t, 1.0)

    ps = preds.get("path_signature")
    if ps:
        score_bool("Path Sig", ps.get("signal") == "bullish", ps.get("signal") == "bearish", 1.0)

    v = preds.get("vortex")
    if v:
        vip = v.get("vi_plus", 0)
        vim = v.get("vi_minus", 0)
        max_possible += 0.5
        if vip > vim:
            net += 0.5
            details.append({"indicator": "Vortex", "score": 0.5, "weight": 0.5, "signal": "bullish"})
        elif vim > vip:
            net -= 0.5
            details.append({"indicator": "Vortex", "score": -0.5, "weight": 0.5, "signal": "bearish"})

    cmo = preds.get("cmo")
    if cmo:
        score_bool("CMO", cmo.get("signal") == "oversold", cmo.get("signal") == "overbought", 0.5)

    ou = preds.get("ou_process")
    if ou:
        if ou.get("theta", 0) > 0.0 and ou.get("half_life", 0) > 0.0:
            net += 0.5
            details.append({"indicator": "OU MeanRev", "score": 0.5, "weight": 0.5, "signal": "mean_reverting"})
            max_possible += 0.5

    dpo = preds.get("dpo")
    if dpo:
        score_bool("DPO", dpo.get("signal") == "bullish", dpo.get("signal") == "bearish", 0.5)

    aroon = preds.get("aroon")
    if aroon:
        score_bool("Aroon", aroon.get("signal") == "uptrend", aroon.get("signal") == "downtrend", 1.5)

    fisher = preds.get("fisher")
    if fisher:
        score_bool("Fisher", fisher.get("signal") == "bullish", fisher.get("signal") == "bearish", 1.0)

    tsi = preds.get("tsi")
    if tsi:
        score_bool("TSI", tsi.get("signal") == "bullish", tsi.get("signal") == "bearish", 1.0)

    kst = preds.get("kst")
    if kst:
        score_bool("KST", kst.get("signal") == "bullish", kst.get("signal") == "bearish", 1.0)

    fd = preds.get("fractal_dim")
    if fd:
        if fd.get("market_type") == "trending":
            net += 0.5
            details.append({"indicator": "FractalDim", "score": 0.5, "weight": 0.5, "signal": "trending"})
            max_possible += 0.5

    pe = preds.get("perm_entropy")
    if pe:
        sig = pe.get("signal", "")
        max_possible += 0.5
        if sig == "structured":
            net += 0.5
            details.append({"indicator": "PermEntropy", "score": 0.5, "weight": 0.5, "signal": "structured"})
        elif sig == "chaotic":
            net -= 0.5
            details.append({"indicator": "PermEntropy", "score": -0.5, "weight": 0.5, "signal": "chaotic"})

    cv = preds.get("chaikin_vol")
    if cv:
        if cv.get("signal") == "expanding":
            net += 0.3
            details.append({"indicator": "ChaikinVol", "score": 0.3, "weight": 0.3, "signal": "expanding"})
            max_possible += 0.3

    ly = preds.get("lyapunov")
    if ly:
        sig = ly.get("signal", "")
        max_possible += 0.5
        if sig == "stable":
            net += 0.5
            details.append({"indicator": "Lyapunov", "score": 0.5, "weight": 0.5, "signal": "stable"})
        elif sig == "chaotic":
            net -= 0.5
            details.append({"indicator": "Lyapunov", "score": -0.5, "weight": 0.5, "signal": "chaotic"})

    sk = preds.get("skewness")
    if sk:
        score_bool("Skewness", sk.get("signal") == "left_skewed", sk.get("signal") == "right_skewed", 0.5)

    ku = preds.get("kurtosis")
    if ku:
        if ku.get("signal") == "leptokurtic":
            net -= 0.3
            details.append({"indicator": "Kurtosis", "score": -0.3, "weight": 0.3, "signal": "fat_tail"})
            max_possible += 0.3

    ht = preds.get("hill_tail")
    if ht:
        if ht.get("signal") == "fat_tailed":
            net -= 0.5
            details.append({"indicator": "HillTail", "score": -0.5, "weight": 0.5, "signal": "fat_tail"})
            max_possible += 0.5

    dfa = preds.get("dfa")
    if dfa:
        interp = dfa.get("interpretation", "")
        max_possible += 0.5
        if interp == "persistent":
            net += 0.5
            details.append({"indicator": "DFA", "score": 0.5, "weight": 0.5, "signal": "persistent"})
        elif interp == "anti_persistent":
            net -= 0.5
            details.append({"indicator": "DFA", "score": -0.5, "weight": 0.5, "signal": "anti_persistent"})

    re = preds.get("renyi_entropy")
    if re:
        sig = re.get("signal", "")
        max_possible += 0.3
        if sig == "high_uncertainty":
            net -= 0.3
            details.append({"indicator": "RenyiEntropy", "score": -0.3, "weight": 0.3, "signal": "high_uncertainty"})
        elif sig == "low_uncertainty":
            net += 0.3
            details.append({"indicator": "RenyiEntropy", "score": 0.3, "weight": 0.3, "signal": "low_uncertainty"})

    vr = preds.get("variance_ratio")
    if vr:
        if vr.get("signal") == "random_walk":
            net += 0.3
            details.append({"indicator": "VarRatio", "score": 0.3, "weight": 0.3, "signal": "random_walk"})
            max_possible += 0.3

    mi = preds.get("mutual_info")
    if mi:
        if mi.get("signal") == "dependent":
            net += 0.5
            details.append({"indicator": "MutualInfo", "score": 0.5, "weight": 0.5, "signal": "dependent"})
            max_possible += 0.5

    # ─── Extra indicators scoring ───
    ex = preds.get("extra", {})

    # Stochastic RSI
    v = ex.get("stoch_rsi")
    if v and isinstance(v, dict):
        k_val = v.get("k")
        d_val = v.get("d")
        if k_val is not None and d_val is not None:
            max_possible += 1.5
            if k_val < 20 and d_val < 20:
                net += 1.5; s_val, sig = 1.5, "oversold_bullish"
            elif k_val > 80 and d_val > 80:
                net -= 1.5; s_val, sig = -1.5, "overbought_bearish"
            elif k_val > d_val:
                net += 0.5; s_val, sig = 0.5, "bullish"
            else:
                net -= 0.5; s_val, sig = -0.5, "bearish"
            details.append({"indicator": "StochRSI", "score": s_val, "weight": 1.5, "signal": sig})

    # Ultimate Oscillator
    v = ex.get("ultimate_oscillator")
    if v and isinstance(v, dict):
        uo = v.get("uo")
        if uo is not None:
            max_possible += 1.0
            if uo < 30:
                net += 1.0; s_val, sig = 1.0, "oversold"
            elif uo > 70:
                net -= 1.0; s_val, sig = -1.0, "overbought"
            else:
                s_val, sig = 0.0, "neutral"
            if s_val != 0.0:
                details.append({"indicator": "UltimateOsc", "score": s_val, "weight": 1.0, "signal": sig})

    # PPO
    v = ex.get("ppo")
    if v and isinstance(v, dict):
        h = v.get("histogram")
        if h is not None:
            max_possible += 1.0
            if h > 0:
                net += 1.0; s_val, sig = 1.0, "bullish"
            else:
                net -= 1.0; s_val, sig = -1.0, "bearish"
            details.append({"indicator": "PPO", "score": s_val, "weight": 1.0, "signal": sig})

    # TRIX
    v = ex.get("trix")
    if v and isinstance(v, dict):
        t = v.get("trix")
        if t is not None:
            max_possible += 0.5
            if t > 0:
                net += 0.5; s_val, sig = 0.5, "bullish"
            else:
                net -= 0.5; s_val, sig = -0.5, "bearish"
            details.append({"indicator": "TRIX", "score": s_val, "weight": 0.5, "signal": sig})

    # Connors RSI
    v = ex.get("connors_rsi")
    if v and isinstance(v, dict):
        crsi = v.get("crsi")
        if crsi is not None:
            max_possible += 1.0
            if crsi < 10:
                net += 1.0; s_val, sig = 1.0, "extremely_oversold"
            elif crsi > 90:
                net -= 1.0; s_val, sig = -1.0, "extremely_overbought"
            else:
                s_val, sig = 0.0, "neutral"
            if s_val != 0.0:
                details.append({"indicator": "ConnorsRSI", "score": s_val, "weight": 1.0, "signal": sig})

    # Schaff Trend Cycle
    v = ex.get("schaff_tc")
    if v and isinstance(v, dict):
        stc = v.get("stc")
        if stc is not None:
            max_possible += 1.0
            if stc < 25:
                net += 1.0; s_val, sig = 1.0, "oversold"
            elif stc > 75:
                net -= 1.0; s_val, sig = -1.0, "overbought"
            else:
                s_val, sig = 0.0, "neutral"
            if s_val != 0.0:
                details.append({"indicator": "SchaffTC", "score": s_val, "weight": 1.0, "signal": sig})

    # RVI
    v = ex.get("rvi")
    if v and isinstance(v, dict):
        rvi = v.get("rvi")
        sig_v = v.get("signal_value")
        if rvi is not None and sig_v is not None:
            max_possible += 0.5
            if rvi > sig_v:
                net += 0.5; s_val, sig = 0.5, "bullish"
            else:
                net -= 0.5; s_val, sig = -0.5, "bearish"
            details.append({"indicator": "RVI", "score": s_val, "weight": 0.5, "signal": sig})

    # Mass Index
    v = ex.get("mass_index")
    if v and isinstance(v, dict):
        mi_val = v.get("mass_index")
        if mi_val is not None and mi_val > 27:
            max_possible += 1.0
            details.append({"indicator": "MassIndex", "score": 0.0, "weight": 1.0, "signal": "reversal_warning"})

    # Balance of Power
    v = ex.get("balance_of_power")
    if v and isinstance(v, dict):
        bop = v.get("bop")
        if bop is not None:
            max_possible += 0.5
            if bop > 0.2:
                net += 0.5; s_val, sig = 0.5, "bullish"
            elif bop < -0.2:
                net -= 0.5; s_val, sig = -0.5, "bearish"
            else:
                s_val, sig = 0.0, "neutral"
            if s_val != 0.0:
                details.append({"indicator": "BOP", "score": s_val, "weight": 0.5, "signal": sig})

    # Kelly (informational)
    v = ex.get("kelly")
    if v and isinstance(v, dict):
        kf = v.get("kelly_fraction")
        if kf is not None and kf > 0:
            details.append({"indicator": "Kelly", "score": 0.0, "weight": 0.0, "signal": f"f={kf*100:.2f}%"})

    # Final probability
    prob_up = 50.0 + max(-50.0, min(50.0, net / max(max_possible, 1.0) * 50.0))
    prob_up = max(0.0, min(100.0, prob_up))

    if len(details) >= 20 and max_possible > 15.0:
        confidence = "high"
    elif len(details) >= 10:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "overall_score": net,
        "max_score": max_possible,
        "probability_up": prob_up,
        "confidence": confidence,
        "detail": details,
    }


def compute_predictions(candles: List[Candle]) -> dict:
    """Main prediction pipeline. Calls all indicators and computes probability.
    Exactly matches Rust compute_predictions.
    """
    # Import all indicator modules
    from engine.indicators.trend import (
        compute_ema_result, compute_ichimoku, compute_macd, compute_adx,
        compute_parabolic_sar, compute_kama, compute_aroon,
        compute_fisher, compute_tsi, compute_kst, compute_supertrend,
        compute_wma_result, compute_donchian, compute_dema,
        compute_linear_regression, compute_fibonacci, compute_pivot_points,
    )
    from engine.indicators.momentum import (
        compute_rsi, compute_stochastic, compute_williams, compute_cci,
        compute_roc_result, compute_cmo, compute_dpo, compute_elder_ray,
    )
    from engine.indicators.volatility import (
        compute_bollinger, compute_volatility, compute_choppiness,
        compute_atr, compute_keltner, compute_garman_klass, compute_parkinson,
        compute_vortex, compute_chaikin_vol,
    )
    from engine.indicators.volatility_new import (
        compute_yang_zhang, compute_rogers_satchell, compute_bipower_variation,
        compute_realized_variance, compute_garman_klass_yang_zhang,
    )
    from engine.indicators.statistical import (
        compute_correlation_result, compute_entropy_result, compute_zscore_result,
        compute_markov, compute_ou_process,
        compute_fractal_dim, compute_skewness, compute_kurtosis,
        compute_hill_tail, compute_variance_ratio, compute_kalman,
    )
    from engine.indicators.analysis import (
        compute_fourier, compute_dfa, compute_lyapunov,
        compute_mutual_info, compute_path_signature, compute_perm_entropy,
        compute_renyi_entropy,
    )
    from engine.indicators.statistical_tests import (
        compute_jarque_bera, compute_ljung_box, compute_runs_test,
        compute_cusum, compute_adf, compute_kpss, compute_pacf,
    )
    from engine.indicators.information_theory import (
        compute_approximate_entropy, compute_transfer_entropy,
        compute_multiscale_entropy, compute_shannon_entropy,
        compute_fisher_information, compute_dcca,
    )
    from engine.indicators.timeseries_models import (
        compute_ar, compute_holt_winters, compute_theta, compute_coppock,
        compute_tema, compute_savitzky_golay, compute_rmi,
    )
    from engine.indicators.risk_advanced import (
        max_drawdown, sharpe_ratio, sortino_ratio, value_at_risk,
        conditional_var, kelly_criterion, omega_ratio, garch,
        cornish_fisher_var, monte_carlo_var, bootstrap_confidence_interval,
        ewma_volatility as compute_ewma_volatility, hp_filter as compute_hp_filter,
        haar_denoise, empirical_mode_decomposition, ssa as ssa_func,
    )
    from engine.indicators.risk_advanced2 import (
        calmar_ratio, sterling_ratio, maximum_adverse_excursion,
        maximum_favorable_excursion, omega_ratio_thresholds,
        gain_to_pain_ratio, tail_ratio, profit_factor,
    )
    from engine.indicators.garch_variants import (
        compute_gjr_garch, compute_egarch, compute_garch21,
        compute_component_garch, compute_parkinson_vol, compute_meilijson_vol,
    )
    from engine.indicators.candlestick_patterns import detect_candlestick_patterns
    from engine.indicators.chart_transforms import (
        compute_heikin_ashi, compute_renko, compute_point_figure,
        compute_support_resistance, compute_linear_regression_channel,
        compute_ehlers_stochastic_rsi,
    )
    from engine.indicators.pivots_ehlers import (
        camarilla_pivots, woodie_pivots, demark_pivots, fibonacci_pivots,
        ehlers_instantaneous_trendline, mesa_sine_wave, ehlers_cyber_cycle,
        ehlers_fisher_transform, center_of_gravity,
    )
    from engine.indicators.signal_processing import (
        compute_dct, compute_kernel_regression, compute_henderson,
        compute_bandpass, compute_empirical_wavelet, compute_ssa,
    )
    from engine.indicators.trend_momentum_new import (
        compute_stoch_rsi, compute_ultimate_oscillator, compute_ppo,
        compute_trix, compute_balance_of_power, compute_rvi,
        compute_schaff_trend_cycle, compute_zlema, compute_t3,
        compute_mcginley_dynamic, compute_connors_rsi, compute_mass_index,
        compute_alma,
    )
    from engine.indicators.dtw import compute_dtw, compute_multi_scale_dtw
    from engine.indicators.bayesian_update import (
        compute_bayesian_weights, compute_prediction_confidence, compute_regime_state,
    )
    from engine.indicators.pca_features import (
        compute_pca, compute_feature_redundancy, compute_information_gain,
    )

    # Build predictions dict (matching Rust Predictions struct)
    preds = {
        "linear_regression": _to_dict(compute_linear_regression(closes(candles))),
        "ema": _to_dict(compute_ema_result(candles)),
        "rsi": _to_dict(compute_rsi(candles)),
        "bollinger": _to_dict(compute_bollinger(candles)),
        "fourier": _to_dict(compute_fourier(candles)),
        "volatility": _to_dict(compute_volatility(candles)),
        "ichimoku": _to_dict(compute_ichimoku(candles)),
        "correlation": _to_dict(compute_correlation_result(candles)),
        "entropy": _to_dict(compute_entropy_result(candles)),
        "roc": _to_dict(compute_roc_result(candles)),
        "z_score": _to_dict(compute_zscore_result(candles)),
        "macd": _to_dict(compute_macd(candles)),
        "stochastic": _to_dict(compute_stochastic(candles)),
        "williams_r": _to_dict(compute_williams(candles)),
        "cci": _to_dict(compute_cci(candles)),
        "adx": _to_dict(compute_adx(candles)),
        "parabolic_sar": _to_dict(compute_parabolic_sar(candles)),
        "elder_ray": _to_dict(compute_elder_ray(candles)),
        "choppiness": _to_dict(compute_choppiness(candles)),
        "markov": _to_dict(compute_markov(candles)),
        "path_signature": _to_dict(compute_path_signature(candles)),
        "vortex": _to_dict(compute_vortex(candles)),
        "kama": _to_dict(compute_kama(candles)),
        "cmo": _to_dict(compute_cmo(candles)),
        "ou_process": _to_dict(compute_ou_process(candles)),
        "dpo": _to_dict(compute_dpo(candles)),
        "aroon": _to_dict(compute_aroon(candles)),
        "fisher": _to_dict(compute_fisher(candles)),
        "tsi": _to_dict(compute_tsi(candles)),
        "kst": _to_dict(compute_kst(candles)),
        "fractal_dim": _to_dict(compute_fractal_dim(candles)),
        "perm_entropy": _to_dict(compute_perm_entropy(candles)),
        "chaikin_vol": _to_dict(compute_chaikin_vol(candles)),
        "lyapunov": _to_dict(compute_lyapunov(candles)),
        "skewness": _to_dict(compute_skewness(candles)),
        "kurtosis": _to_dict(compute_kurtosis(candles)),
        "hill_tail": _to_dict(compute_hill_tail(candles)),
        "dfa": _to_dict(compute_dfa(candles)),
        "renyi_entropy": _to_dict(compute_renyi_entropy(candles)),
        "variance_ratio": _to_dict(compute_variance_ratio(candles)),
        "mutual_info": _to_dict(compute_mutual_info(candles)),
        "supertrend": _to_dict(compute_supertrend(candles)),
        "probability": None,
        "extra": {},
    }

    # Compute extra indicators
    extra = {}

    def put(key, val):
        if val is not None:
            extra[key] = val

    # Trend/Momentum New
    put("stoch_rsi", _to_dict(compute_stoch_rsi(candles)))
    put("ultimate_oscillator", _to_dict(compute_ultimate_oscillator(candles)))
    put("ppo", _to_dict(compute_ppo(candles)))
    put("trix", _to_dict(compute_trix(candles)))
    put("balance_of_power", _to_dict(compute_balance_of_power(candles)))
    put("rvi", _to_dict(compute_rvi(candles)))
    put("schaff_tc", _to_dict(compute_schaff_trend_cycle(candles)))
    put("zlema", _to_dict(compute_zlema(candles)))
    put("t3", _to_dict(compute_t3(candles)))
    put("mcginley", _to_dict(compute_mcginley_dynamic(candles)))
    put("connors_rsi", _to_dict(compute_connors_rsi(candles)))
    put("mass_index", _to_dict(compute_mass_index(candles)))

    # Risk Metrics
    put("max_drawdown", _to_dict(max_drawdown(candles)))
    put("sharpe_ratio", _to_dict(sharpe_ratio(candles)))
    put("sortino_ratio", _to_dict(sortino_ratio(candles)))
    put("var_95", _to_dict(value_at_risk(candles)))
    put("cvar", _to_dict(conditional_var(candles)))
    put("kelly", _to_dict(kelly_criterion(candles)))
    put("omega", _to_dict(omega_ratio(candles)))
    put("garch", _to_dict(garch(candles)))
    put("ewma_vol", _to_dict(compute_ewma_volatility(candles)))
    put("hp_filter", _to_dict(compute_hp_filter(candles)))
    put("cf_var", _to_dict(cornish_fisher_var(candles)))
    put("mc_var", _to_dict(monte_carlo_var(candles)))
    put("bootstrap_ci", _to_dict(bootstrap_confidence_interval(candles)))

    # Signal Processing
    put("haar_denoise", _to_dict(haar_denoise(candles)))
    put("emd", _to_dict(empirical_mode_decomposition(candles)))
    put("ssa", _to_dict(ssa_func(candles)))

    # Pivot Points
    put("camarilla_pivot", _to_dict(camarilla_pivots(candles)))
    put("woodie_pivot", _to_dict(woodie_pivots(candles)))
    put("demark_pivot", _to_dict(demark_pivots(candles)))
    put("fibonacci_pivot", _to_dict(fibonacci_pivots(candles)))

    # Volatility New
    put("yang_zhang", _to_dict(compute_yang_zhang(candles)))
    put("rogers_satchell", _to_dict(compute_rogers_satchell(candles)))
    put("bipower_variation", _to_dict(compute_bipower_variation(candles)))
    put("realized_variance", _to_dict(compute_realized_variance(candles)))

    # Statistical Tests
    put("jarque_bera", _to_dict(compute_jarque_bera(candles)))
    put("ljung_box", _to_dict(compute_ljung_box(candles)))
    put("runs_test", _to_dict(compute_runs_test(candles)))
    put("cusum", _to_dict(compute_cusum(candles)))
    put("adf_test", _to_dict(compute_adf(candles)))
    put("kpss_test", _to_dict(compute_kpss(candles)))
    put("pacf", _to_dict(compute_pacf(candles)))

    # Candlestick Patterns
    put("candlestick_patterns", _to_dict(detect_candlestick_patterns(candles)))

    # Time Series Models
    put("ar_model", _to_dict(compute_ar(candles)))
    put("holt_winters", _to_dict(compute_holt_winters(candles)))
    put("theta_model", _to_dict(compute_theta(candles)))
    put("coppock", _to_dict(compute_coppock(candles)))
    put("tema", _to_dict(compute_tema(candles)))
    put("savitzky_golay", _to_dict(compute_savitzky_golay(candles)))

    # Information Theory
    put("approx_entropy", _to_dict(compute_approximate_entropy(candles)))
    put("transfer_entropy", _to_dict(compute_transfer_entropy(candles)))
    put("multiscale_entropy", _to_dict(compute_multiscale_entropy(candles)))
    put("shannon_entropy", _to_dict(compute_shannon_entropy(candles)))
    put("fisher_information", _to_dict(compute_fisher_information(candles)))
    put("dcca", _to_dict(compute_dcca(candles)))

    # Chart Transforms
    put("heikin_ashi", _to_dict(compute_heikin_ashi(candles)))
    put("renko", _to_dict(compute_renko(candles)))
    put("point_figure", _to_dict(compute_point_figure(candles)))
    put("support_resistance", _to_dict(compute_support_resistance(candles)))
    put("lr_channel", _to_dict(compute_linear_regression_channel(candles)))

    # GARCH Variants
    put("gjr_garch", _to_dict(compute_gjr_garch(candles)))
    put("egarch", _to_dict(compute_egarch(candles)))

    # Risk Advanced 2
    put("calmar_ratio", _to_dict(calmar_ratio(candles)))
    put("sterling_ratio", _to_dict(sterling_ratio(candles)))

    # Signal Processing
    put("dct_trend", _to_dict(compute_dct(candles)))
    put("kernel_regression", _to_dict(compute_kernel_regression(candles)))
    put("henderson_ma", _to_dict(compute_henderson(candles)))
    put("baxter_king", _to_dict(compute_bandpass(candles)))
    put("ewt", _to_dict(compute_empirical_wavelet(candles)))
    put("ssa_decomposition", _to_dict(compute_ssa(candles)))

    # Phase 2: Intelligence Layer
    put("dtw", _to_dict(compute_dtw(candles)))
    put("multi_scale_dtw", _to_dict(compute_multi_scale_dtw(candles)))
    put("bayesian_weights", _to_dict(compute_bayesian_weights(candles)))
    put("prediction_confidence", _to_dict(compute_prediction_confidence(candles)))
    put("regime_state", _to_dict(compute_regime_state(candles)))

    # PCA Feature Selection
    put("pca", _to_dict(compute_pca(candles)))
    put("feature_redundancy", _to_dict(compute_feature_redundancy(candles)))
    put("information_gain", _to_dict(compute_information_gain(candles)))

    # Unwired indicators
    put("alma", _to_dict(compute_alma(candles)))
    put("fibonacci", _to_dict(compute_fibonacci(candles)))
    put("pivot_points", _to_dict(compute_pivot_points(candles)))
    put("wma", _to_dict(compute_wma_result(candles)))
    put("donchian", _to_dict(compute_donchian(candles)))
    put("dema", _to_dict(compute_dema(candles)))
    put("ehlers_stoch_rsi", _to_dict(compute_ehlers_stochastic_rsi(candles)))
    put("atr", _to_dict(compute_atr(candles)))
    put("keltner", _to_dict(compute_keltner(candles)))
    put("garman_klass", _to_dict(compute_garman_klass(candles)))
    put("parkinson", _to_dict(compute_parkinson(candles)))
    put("garch21", _to_dict(compute_garch21(candles)))
    put("component_garch", _to_dict(compute_component_garch(candles)))
    put("parkinson_vol", _to_dict(compute_parkinson_vol(candles)))
    put("meilijson_vol", _to_dict(compute_meilijson_vol(candles)))
    put("rmi", _to_dict(compute_rmi(candles)))
    put("kalman", _to_dict(compute_kalman(candles)))
    put("mae", _to_dict(maximum_adverse_excursion(candles)))
    put("mfe", _to_dict(maximum_favorable_excursion(candles)))
    put("omega_thresholds", _to_dict(omega_ratio_thresholds(candles)))
    put("gain_to_pain", _to_dict(gain_to_pain_ratio(candles)))
    put("tail_ratio", _to_dict(tail_ratio(candles)))
    put("profit_factor", _to_dict(profit_factor(candles)))

    # Ehlers indicators
    put("ehlers_itrend", _to_dict(ehlers_instantaneous_trendline(candles)))
    put("mesa_sine", _to_dict(mesa_sine_wave(candles)))
    put("ehlers_cyber_cycle", _to_dict(ehlers_cyber_cycle(candles)))
    put("ehlers_fisher", _to_dict(ehlers_fisher_transform(candles)))
    put("center_of_gravity", _to_dict(center_of_gravity(candles)))

    # GKYZ
    put("gkyz", _to_dict(compute_garman_klass_yang_zhang(candles)))

    preds["extra"] = extra

    # Compute probability
    prob = compute_probability(preds)
    preds["probability"] = prob

    return preds


def _to_dict(obj):
    """Convert a dataclass or dict to dict, handling None."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, '__dataclass_fields__'):
        return result_to_dict(obj)
    return obj
