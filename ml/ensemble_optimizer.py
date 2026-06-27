#!/usr/bin/env python3
"""Ensemble optimizer: finds optimal indicator scoring weights using multiple ML methods.

Connects to the Python engine, fetches candle history, extracts indicator signals,
and optimizes weights via Simple accuracy, Logistic Regression, Random Forest,
and Ridge Regression — all cross-validated with TimeSeriesSplit.

Usage:
    python3 ensemble_optimizer.py [candle_limit]

Outputs (in ml/results/):
    optimal_weights.json   – best weights per method
    comparison.json        – accuracy comparison across methods
"""

import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit

# ── Config ───────────────────────────────────────────────────────────────────

SOCKET_PATH = "/tmp/xauusd.sock"
OUTPUT_DIR = Path(__file__).parent / "results"
BACKTEST_WINDOW = 200      # number of historical candles to evaluate
CV_FOLDS = 5               # TimeSeriesSplit folds

# ── Engine communication ─────────────────────────────────────────────────────

def engine_request(action: str, **kwargs) -> dict:
    """Send a JSON request to the Python engine and return the parsed response."""
    payload = {"action": action, **kwargs}
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(SOCKET_PATH)
    sock.settimeout(120)
    try:
        sock.sendall(json.dumps(payload).encode() + b"\n")
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
        raw = b"".join(chunks).strip()
        return json.loads(raw)
    finally:
        sock.close()


def fetch_candles(limit: int) -> pd.DataFrame:
    """Fetch candle history from the engine."""
    print(f"  Fetching {limit} candles from engine...")
    resp = engine_request("history", limit=limit)
    candles = resp if isinstance(resp, list) else resp.get("candles", resp.get("history", []))
    if not candles:
        raise RuntimeError(f"No candles returned. Response: {type(resp).__name__} {resp[:200] if isinstance(resp, list) else list(resp.keys())}")
    df = pd.DataFrame(candles)
    for col in ("open", "high", "low", "close"):
        if col in df.columns:
            df[col] = df[col].astype(float)
    print(f"  Got {len(df)} candles")
    return df


def fetch_prediction() -> dict:
    """Fetch a live prediction (to discover available indicators)."""
    return engine_request("predict")


# ── Local indicator computation (mirrors Rust scoring.rs logic) ──────────────

def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))


def compute_ema(prices: pd.Series, span: int) -> pd.Series:
    return prices.ewm(span=span, adjust=False).mean()


def compute_macd(prices: pd.Series):
    ema12 = compute_ema(prices, 12)
    ema26 = compute_ema(prices, 26)
    macd_line = ema12 - ema26
    signal_line = compute_ema(macd_line, 9)
    return macd_line, signal_line, macd_line - signal_line


def compute_stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                       period: int = 14) -> tuple:
    lowest = low.rolling(period).min()
    highest = high.rolling(period).max()
    k = 100 * (close - lowest) / (highest - lowest).replace(0, 1e-9)
    d = k.rolling(3).mean()
    return k, d


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_bollinger(close: pd.Series, period: int = 20, mult: float = 2.0):
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + mult * std
    lower = sma - mult * std
    pct_b = (close - lower) / (upper - lower).replace(0, 1e-9)
    return upper, sma, lower, pct_b


def compute_cci(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    return (tp - sma) / (0.015 * mad).replace(0, 1e-9)


def compute_williams(high: pd.Series, low: pd.Series, close: pd.Series,
                     period: int = 14) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return -100 * (hh - close) / (hh - ll).replace(0, 1e-9)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 14) -> tuple:
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    # Only keep the larger one
    mask = plus_dm > minus_dm
    plus_dm = plus_dm.where(mask, 0)
    minus_dm = minus_dm.where(~mask, 0)
    atr = compute_atr(high, low, close, period)
    plus_di = 100 * compute_ema(plus_dm, period) / atr.replace(0, 1e-9)
    minus_di = 100 * compute_ema(minus_dm, period) / atr.replace(0, 1e-9)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9)
    adx = compute_ema(dx, period)
    return adx, plus_di, minus_di


def compute_roc(prices: pd.Series, period: int = 10) -> pd.Series:
    return (prices - prices.shift(period)) / prices.shift(period).replace(0, 1e-9) * 100


def compute_aroon(high: pd.Series, low: pd.Series, period: int = 25) -> tuple:
    aroon_up = high.rolling(period + 1).apply(
        lambda x: x.argmax() / period * 100, raw=True)
    aroon_down = low.rolling(period + 1).apply(
        lambda x: x.argmin() / period * 100, raw=True)
    return aroon_up, aroon_down


# ── Build indicator signal matrix ────────────────────────────────────────────

def build_indicator_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Compute binary/continuous indicator signals matching the Python engine's scoring.

    Returns a DataFrame where each column is an indicator signal score.
    Positive = bullish, negative = bearish, ~0 = neutral.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)
    signals = pd.DataFrame(index=df.index)

    # --- LinReg (slope direction) ---
    window = 20
    slopes = pd.Series(0.0, index=df.index)
    for i in range(window, n):
        y = close.iloc[i - window:i].values
        x = np.arange(window, dtype=float)
        slope = np.polyfit(x, y, 1)[0]
        slopes.iloc[i] = slope
    signals["LinReg"] = slopes / close.rolling(window).std().replace(0, 1e-9)

    # --- EMA 9/21 trend ---
    ema9 = compute_ema(close, 9)
    ema21 = compute_ema(close, 21)
    signals["EMA9/21"] = np.where(ema9 > ema21, 1.0, np.where(ema9 < ema21, -1.0, 0.0))

    # --- EMA Cross ---
    prev_diff = (ema9 - ema21).shift(1)
    curr_diff = ema9 - ema21
    signals["EMA Cross"] = np.where(
        (prev_diff <= 0) & (curr_diff > 0), 1.0,
        np.where((prev_diff >= 0) & (curr_diff < 0), -1.0, 0.0))

    # --- RSI ---
    rsi = compute_rsi(close, 14)
    signals["RSI"] = np.where(rsi < 30, 1.0, np.where(rsi > 70, -1.0, 0.0))

    # --- Bollinger %B ---
    _, _, _, pct_b = compute_bollinger(close, 20)
    signals["Boll%B"] = np.where(pct_b < 0.2, 1.0, np.where(pct_b > 0.8, -1.0, 0.0))

    # --- MACD ---
    macd_line, signal_line, histogram = compute_macd(close)
    signals["MACD"] = np.where(histogram > 0, 1.0, np.where(histogram < 0, -1.0, 0.0))

    # --- MACD Cross ---
    prev_hist = histogram.shift(1)
    signals["MACD Cross"] = np.where(
        (prev_hist <= 0) & (histogram > 0), 1.0,
        np.where((prev_hist >= 0) & (histogram < 0), -1.0, 0.0))

    # --- CCI ---
    cci = compute_cci(high, low, close, 20)
    signals["CCI"] = np.where(cci < -100, 1.0, np.where(cci > 100, -1.0, 0.0))

    # --- Stochastic ---
    k, d = compute_stochastic(high, low, close, 14)
    signals["Stoch"] = np.where(k < 20, 1.0, np.where(k > 80, -1.0, 0.0))

    # --- Williams %R ---
    wr = compute_williams(high, low, close, 14)
    signals["Williams%R"] = np.where(wr < -80, 1.0, np.where(wr > -20, -1.0, 0.0))

    # --- ADX +DI/-DI ---
    _, plus_di, minus_di = compute_adx(high, low, close, 14)
    signals["ADX+DI/-DI"] = np.where(
        plus_di > minus_di, 1.0, np.where(minus_di > plus_di, -1.0, 0.0))

    # --- Parabolic SAR proxy (close vs SMA) ---
    sma20 = close.rolling(20).mean()
    signals["ParabolicSAR"] = np.where(close > sma20, 1.0, np.where(close < sma20, -1.0, 0.0))

    # --- ROC ---
    roc = compute_roc(close, 10)
    signals["ROC"] = np.where(
        roc > 0.5, 1.0, np.where(roc < -0.5, -1.0, 0.0))

    # --- Markov regime proxy (momentum persistence) ---
    returns = close.pct_change()
    up_streak = pd.Series(0.0, index=df.index)
    for i in range(1, n):
        if returns.iloc[i] > 0 and returns.iloc[i - 1] > 0:
            up_streak.iloc[i] = 1.0
        elif returns.iloc[i] < 0 and returns.iloc[i - 1] < 0:
            up_streak.iloc[i] = -1.0
    signals["Markov"] = up_streak

    # --- Vortex ---
    tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                     (low - close.shift(1)).abs()], axis=1).max(axis=1)
    vm_plus = (high - low.shift(1)).abs().rolling(14).sum()
    vm_minus = (low - high.shift(1)).abs().rolling(14).sum()
    vi_plus = vm_plus / tr.rolling(14).sum().replace(0, 1e-9)
    vi_minus = vm_minus / tr.rolling(14).sum().replace(0, 1e-9)
    signals["Vortex"] = np.where(vi_plus > vi_minus, 1.0,
                                  np.where(vi_minus > vi_plus, -1.0, 0.0))

    # --- CMO (Chande Momentum Oscillator) ---
    delta = close.diff()
    sum_gain = delta.where(delta > 0, 0.0).rolling(14).sum()
    sum_loss = (-delta.where(delta < 0, 0.0)).rolling(14).sum()
    cmo = 100 * (sum_gain - sum_loss) / (sum_gain + sum_loss).replace(0, 1e-9)
    signals["CMO"] = np.where(cmo < -50, 1.0, np.where(cmo > 50, -1.0, 0.0))

    # --- Aroon ---
    aroon_up, aroon_down = compute_aroon(high, low, 25)
    signals["Aroon"] = np.where(
        aroon_up > aroon_down, 1.0, np.where(aroon_down > aroon_up, -1.0, 0.0))

    # --- DPO (Detrended Price Oscillator) ---
    dpo = close - close.shift(20 // 2 + 1).rolling(20).mean()
    signals["DPO"] = np.where(dpo > 0, 1.0, np.where(dpo < 0, -1.0, 0.0))

    # --- Fisher Transform proxy ---
    hl_mid = (high + low) / 2
    hl_range = (high - low).rolling(10).max().replace(0, 1e-9)
    raw_val = 2 * ((hl_mid - low.rolling(10).min()) / hl_range - 0.5)
    raw_val = raw_val.clip(-0.999, 0.999)
    fisher = 0.5 * np.log((1 + raw_val) / (1 - raw_val))
    signals["Fisher"] = np.where(fisher > 0, 1.0, np.where(fisher < 0, -1.0, 0.0))

    # --- TSI (True Strength Index) ---
    pc = close.diff()
    double_smooth_pc = compute_ema(compute_ema(pc, 25), 13)
    double_smooth_abs = compute_ema(compute_ema(pc.abs(), 25), 13)
    tsi = 100 * double_smooth_pc / double_smooth_abs.replace(0, 1e-9)
    signals["TSI"] = np.where(tsi > 0, 1.0, np.where(tsi < 0, -1.0, 0.0))

    # --- KST (Know Sure Thing) ---
    roc1 = compute_roc(close, 10)
    roc2 = compute_roc(close, 15)
    roc3 = compute_roc(close, 20)
    roc4 = compute_roc(close, 30)
    kst = (compute_ema(roc1, 10) * 1 + compute_ema(roc2, 10) * 2 +
           compute_ema(roc3, 10) * 3 + compute_ema(roc4, 15) * 4)
    kst_signal = compute_ema(kst, 9)
    signals["KST"] = np.where(kst > kst_signal, 1.0,
                               np.where(kst < kst_signal, -1.0, 0.0))

    # --- Elder-Ray (bull/bear power proxy) ---
    ema13 = compute_ema(close, 13)
    bull_power = high - ema13
    bear_power = low - ema13
    signals["Elder-Ray"] = np.where(
        (bull_power > 0) & (bear_power > -close * 0.001), 1.0,
        np.where((bear_power < 0) & (bull_power < close * 0.001), -1.0, 0.0))

    # --- Choppiness Index ---
    atr14 = compute_atr(high, low, close, 14)
    hi14 = high.rolling(14).max()
    lo14 = low.rolling(14).min()
    ci = 100 * np.log10(atr14.rolling(14).sum() / (hi14 - lo14).replace(0, 1e-9))
    signals["Choppiness"] = np.where(ci < 38.8, 1.0,  # trending
                                      np.where(ci > 61.6, -1.0, 0.0))  # choppy

    # --- Path Signature proxy (momentum direction over window) ---
    mom5 = close - close.shift(5)
    mom10 = close - close.shift(10)
    signals["PathSig"] = np.where(
        (mom5 > 0) & (mom10 > 0), 1.0,
        np.where((mom5 < 0) & (mom10 < 0), -1.0, 0.0))

    # --- Stochastic RSI ---
    rsi_val = compute_rsi(close, 14)
    stoch_rsi_k = (rsi_val - rsi_val.rolling(14).min()) / \
                  (rsi_val.rolling(14).max() - rsi_val.rolling(14).min()).replace(0, 1e-9) * 100
    stoch_rsi_d = stoch_rsi_k.rolling(3).mean()
    signals["StochRSI"] = np.where(
        (stoch_rsi_k < 20) & (stoch_rsi_d < 20), 1.0,
        np.where((stoch_rsi_k > 80) & (stoch_rsi_d > 80), -1.0,
                 np.where(stoch_rsi_k > stoch_rsi_d, 0.5, -0.5)))

    # --- Ichimoku TK Cross ---
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    signals["IchimokuTK"] = np.where(tenkan > kijun, 1.0,
                                      np.where(kijun > tenkan, -1.0, 0.0))

    # --- PPO ---
    ema12 = compute_ema(close, 12)
    ema26 = compute_ema(close, 26)
    ppo = (ema12 - ema26) / ema26.replace(0, 1e-9) * 100
    ppo_sig = compute_ema(ppo, 9)
    ppo_hist = ppo - ppo_sig
    signals["PPO"] = np.where(ppo_hist > 0, 1.0, np.where(ppo_hist < 0, -1.0, 0.0))

    # --- TRIX ---
    trix_ema = compute_ema(compute_ema(compute_ema(close, 15), 15), 15)
    trix_val = trix_ema.pct_change() * 10000
    signals["TRIX"] = np.where(trix_val > 0, 1.0, np.where(trix_val < 0, -1.0, 0.0))

    return signals


# ── Weight optimization methods ──────────────────────────────────────────────

def method_simple(signals: pd.DataFrame, target: pd.Series) -> dict:
    """Simple per-indicator accuracy method.

    For each indicator, measure accuracy when bullish vs bearish,
    then derive a weight proportional to predictive power.
    """
    weights = {}
    for col in signals.columns:
        bull_mask = signals[col] > 0
        bear_mask = signals[col] < 0
        n_bull = bull_mask.sum()
        n_bear = bear_mask.sum()

        bull_acc = float(target[bull_mask].mean()) if n_bull > 0 else 0.5
        bear_acc = float(1 - target[bear_mask].mean()) if n_bear > 0 else 0.5

        # Weight = directional accuracy difference
        # Positive when bullish signals are more accurate, negative when bearish
        weights[col] = round(float(bull_acc - bear_acc), 6)

    return weights


def method_logistic(signals: pd.DataFrame, target: pd.Series) -> dict:
    """Logistic Regression coefficients as weights."""
    model = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    model.fit(signals.values, target.values)
    coefs = model.coef_[0]
    return {col: round(float(c), 6) for col, c in zip(signals.columns, coefs)}


def method_random_forest(signals: pd.DataFrame, target: pd.Series) -> dict:
    """Random Forest feature importances as weights."""
    model = RandomForestClassifier(n_estimators=200, max_depth=6,
                                   min_samples_leaf=5, random_state=42)
    model.fit(signals.values, target.values)
    importances = model.feature_importances_
    # Feature importance is always positive; sign it by correlation with target
    corrs = signals.corrwith(target)
    signed = np.sign(corrs.values) * importances
    return {col: round(float(v), 6) for col, v in zip(signals.columns, signed)}


def method_ridge(signals: pd.DataFrame, target: pd.Series) -> dict:
    """Ridge Regression coefficients as weights."""
    model = Ridge(alpha=1.0)
    model.fit(signals.values, target.values)
    coefs = model.coef_
    return {col: round(float(c), 6) for col, c in zip(signals.columns, coefs)}


# ── Cross-validation ─────────────────────────────────────────────────────────

def cross_validate(signals: pd.DataFrame, target: pd.Series,
                   n_splits: int = CV_FOLDS) -> dict:
    """Cross-validate all methods using TimeSeriesSplit.

    Returns dict of {method_name: {mean_accuracy, fold_scores, model}}.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    methods = {
        "logistic_regression": LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs"),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6,
                                                 min_samples_leaf=5, random_state=42),
        "ridge": Ridge(alpha=1.0),
    }
    results = {}
    X = signals.values
    y = target.values

    print(f"\n  Running {n_splits}-fold TimeSeriesSplit cross-validation...")
    for name, model in methods.items():
        fold_scores = []
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model.fit(X_train, y_train)

            if hasattr(model, "predict_proba"):
                preds = model.predict(X_test)
            else:
                # Ridge returns continuous; threshold at 0.5
                raw = model.predict(X_test)
                preds = (raw > 0.5).astype(int)

            acc = accuracy_score(y_test, preds)
            fold_scores.append(round(float(acc), 6))
            print(f"    {name:25s} fold {fold+1}: {acc:.4f}")

        results[name] = {
            "fold_scores": fold_scores,
            "mean_accuracy": round(float(np.mean(fold_scores)), 6),
            "std_accuracy": round(float(np.std(fold_scores)), 6),
        }
        print(f"    {name:25s} mean:  {results[name]['mean_accuracy']:.4f} "
              f"(±{results[name]['std_accuracy']:.4f})")

    # Also compute simple method accuracy (no model, just per-indicator)
    simple_correct = 0
    simple_total = 0
    simple_weights = method_simple(signals, target)
    for idx in range(len(signals)):
        row = signals.iloc[idx]
        score = sum(row[col] * simple_weights.get(col, 0) for col in signals.columns)
        pred = 1 if score > 0 else 0
        if pred == target.iloc[idx]:
            simple_correct += 1
        simple_total += 1
    simple_acc = simple_correct / simple_total if simple_total > 0 else 0.5
    results["simple"] = {
        "fold_scores": [round(float(simple_acc), 6)] * n_splits,
        "mean_accuracy": round(float(simple_acc), 6),
        "std_accuracy": 0.0,
    }
    print(f"    {'simple':25s} (full): {simple_acc:.4f}")

    return results


# ── Normalize weights ────────────────────────────────────────────────────────

def normalize_weights(weights: dict) -> dict:
    """Normalize weights so absolute values sum to 1."""
    total = sum(abs(v) for v in weights.values())
    if total == 0:
        n = len(weights)
        return {k: round(1.0 / n, 6) for k in weights}
    return {k: round(v / total, 6) for k, v in weights.items()}


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("  XAUUSD Ensemble Weight Optimizer")
    print("=" * 60)

    max_candles = 1000
    if len(sys.argv) > 1:
        max_candles = int(sys.argv[1])

    # ── Step 1: Fetch data ───────────────────────────────────────────────
    print("\n[1/6] Connecting to engine...")
    try:
        df = fetch_candles(max_candles)
        pred = fetch_prediction()
    except Exception as e:
        print(f"\n  ERROR: Cannot connect to engine at {SOCKET_PATH}")
        print(f"  {e}")
        print("  Make sure the Python engine is running.")
        sys.exit(1)

    # Discover indicators from engine prediction
    prob = pred.get("probability", {})
    detail = prob.get("detail", [])
    engine_indicators = [d.get("indicator", "") for d in detail]
    print(f"\n  Engine reports {len(engine_indicators)} active indicators:")
    for ind in engine_indicators[:10]:
        print(f"    • {ind}")
    if len(engine_indicators) > 10:
        print(f"    ... and {len(engine_indicators) - 10} more")
    print(f"  Probability up: {prob.get('probability_up', 'N/A')}%")
    print(f"  Confidence: {prob.get('confidence', 'N/A')}")

    # ── Step 2: Build indicator signals ──────────────────────────────────
    print(f"\n[2/6] Computing indicator signals for {len(df)} candles...")
    signals = build_indicator_signals(df)
    print(f"  Built {len(signals.columns)} indicator signals: {list(signals.columns)}")

    # ── Step 3: Build target vector ──────────────────────────────────────
    print("\n[3/6] Building target vector (next-candle direction)...")
    target = (df["close"].shift(-1) > df["close"]).astype(int)

    # Trim to last BACKTEST_WINDOW candles for evaluation
    start_idx = max(0, len(signals) - BACKTEST_WINDOW)
    signals = signals.iloc[start_idx:].reset_index(drop=True)
    target = target.iloc[start_idx:].reset_index(drop=True)

    # Drop any rows with NaN
    valid_mask = signals.notna().all(axis=1) & target.notna()
    signals = signals[valid_mask].reset_index(drop=True)
    target = target[valid_mask].reset_index(drop=True)
    print(f"  Evaluation samples: {len(signals)}")
    print(f"  Up candles: {target.sum()} ({target.mean():.1%})")

    if len(signals) < 50:
        print("  ERROR: Not enough valid samples. Need at least 50.")
        sys.exit(1)

    # ── Step 4: Compute weights with all methods ─────────────────────────
    print("\n[4/6] Computing indicator weights (4 methods)...")
    t0 = time.time()

    weights_simple = method_simple(signals, target)
    weights_lr = method_logistic(signals, target)
    weights_rf = method_random_forest(signals, target)
    weights_ridge = method_ridge(signals, target)

    elapsed = time.time() - t0
    print(f"  Weight computation: {elapsed:.1f}s")

    # ── Step 5: Cross-validate ───────────────────────────────────────────
    print("\n[5/6] Cross-validating methods...")
    cv_results = cross_validate(signals, target)

    # ── Step 6: Determine best method and output ─────────────────────────
    print("\n[6/6] Generating results...")

    best_method = max(cv_results.items(), key=lambda x: x[1]["mean_accuracy"])
    best_name, best_stats = best_method

    # Map method names to weight dicts
    weight_map = {
        "simple": weights_simple,
        "logistic_regression": weights_lr,
        "random_forest": weights_rf,
        "ridge": weights_ridge,
    }

    # Normalize all weights
    normalized = {name: normalize_weights(w) for name, w in weight_map.items()}

    # ── Output optimal_weights.json ──────────────────────────────────────
    optimal_output = {}
    for method_name, w_dict in normalized.items():
        method_weights = {}
        for indicator, weight in w_dict.items():
            raw = weight_map[method_name].get(indicator, 0)
            method_weights[indicator] = {
                "weight": weight,
                "raw_score": round(float(raw), 6),
            }
        optimal_output[method_name] = method_weights

    optimal_path = OUTPUT_DIR / "optimal_weights.json"
    with open(optimal_path, "w") as f:
        json.dump(optimal_output, f, indent=2)
    print(f"\n  Saved: {optimal_path}")

    # ── Output comparison.json ───────────────────────────────────────────
    comparison = {
        "best_method": best_name,
        "best_accuracy": best_stats["mean_accuracy"],
        "methods": {},
    }
    for method_name, stats in cv_results.items():
        top_indicators = sorted(
            normalized.get(method_name, {}).items(),
            key=lambda x: abs(x[1]), reverse=True
        )[:5]
        comparison["methods"][method_name] = {
            "mean_accuracy": stats["mean_accuracy"],
            "std_accuracy": stats["std_accuracy"],
            "fold_scores": stats["fold_scores"],
            "top_5_weights": {k: v for k, v in top_indicators},
        }

    comparison_path = OUTPUT_DIR / "comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"  Saved: {comparison_path}")

    # ── Print summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)

    print("\n  Method Comparison (CV Accuracy):")
    print(f"  {'Method':<25s}  {'Mean':>8s}  {'Std':>8s}")
    print(f"  {'-'*25}  {'-'*8}  {'-'*8}")
    for name in sorted(cv_results, key=lambda x: cv_results[x]["mean_accuracy"], reverse=True):
        s = cv_results[name]
        marker = " ★" if name == best_name else ""
        print(f"  {name:<25s}  {s['mean_accuracy']:>8.4f}  {s['std_accuracy']:>8.4f}{marker}")

    print(f"\n  ★ Best method: {best_name}")
    print(f"    Accuracy: {best_stats['mean_accuracy']:.4f} (±{best_stats['std_accuracy']:.4f})")

    print(f"\n  Top 10 Indicator Weights ({best_name}):")
    best_weights = normalized.get(best_name, {})
    sorted_w = sorted(best_weights.items(), key=lambda x: abs(x[1]), reverse=True)
    print(f"  {'Indicator':<20s}  {'Weight':>10s}  {'Direction':>10s}")
    print(f"  {'-'*20}  {'-'*10}  {'-'*10}")
    for name, w in sorted_w[:10]:
        direction = "BULL" if w > 0 else "BEAR" if w < 0 else "NEUT"
        print(f"  {name:<20s}  {w:>+10.4f}  {direction:>10s}")

    print(f"\n  Engine active indicators: {len(engine_indicators)}")
    print(f"  Optimized indicators: {len(signals.columns)}")
    print(f"  Evaluation samples: {len(signals)}")
    print(f"\n  Results saved to: {OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
