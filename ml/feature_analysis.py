#!/usr/bin/env python3
"""Feature analysis: correlation and predictive power of indicators."""

import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SOCKET_PATH = "/tmp/xauusd.sock"
OUTPUT_DIR = Path(__file__).parent / "results"


def engine_request(action: str, **kwargs) -> dict:
    payload = {"action": action, **kwargs}
    for attempt in range(3):
        sock = None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(SOCKET_PATH)
            sock.settimeout(120)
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
        except (ConnectionRefusedError, FileNotFoundError) as e:
            if attempt < 2:
                print(f"  Connection retry {attempt+1}/3: {e}")
                time.sleep(2)
            else:
                raise
        finally:
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass


def fetch_candles(limit: int) -> pd.DataFrame:
    print(f"Fetching {limit} candles...")
    resp = engine_request("history", limit=limit)
    candles = resp if isinstance(resp, list) else resp.get("candles", resp.get("history", []))
    df = pd.DataFrame(candles)
    print(f"Got {len(df)} candles with columns: {list(df.columns)}")
    return df


def get_predictions_with_details() -> dict:
    """Get predictions which may include indicator values."""
    return engine_request("predict")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== XAUUSD Feature Analysis ===\n")

    # Get current prediction to see what indicators are available
    try:
        pred = get_predictions_with_details()
        print(f"Prediction response keys: {list(pred.keys())}")
    except Exception as e:
        print(f"ERROR: Cannot connect to engine: {e}")
        sys.exit(1)

    # Fetch history
    max_candles = 50000
    if len(sys.argv) > 1:
        max_candles = int(sys.argv[1])

    df = fetch_candles(max_candles)
    if len(df) < 55:
        print(f"ERROR: Need at least 55 candles for analysis, got {len(df)}")
        sys.exit(1)

    # Compute common technical indicators from candle data
    close = df["close"].astype(float)
    high = df["high"].astype(float) if "high" in df.columns else close
    low = df["low"].astype(float) if "low" in df.columns else close

    indicators = pd.DataFrame(index=df.index)
    indicators["sma_10"] = close.rolling(10).mean()
    indicators["sma_20"] = close.rolling(20).mean()
    indicators["sma_50"] = close.rolling(50).mean()
    indicators["ema_12"] = close.ewm(span=12).mean()
    indicators["ema_26"] = close.ewm(span=26).mean()
    indicators["macd"] = indicators["ema_12"] - indicators["ema_26"]
    indicators["rsi_14"] = compute_rsi(close, 14)
    indicators["atr_14"] = compute_atr(high, low, close, 14)
    indicators["bb_upper"], indicators["bb_lower"] = compute_bollinger(close, 20)
    indicators["bb_width"] = (indicators["bb_upper"] - indicators["bb_lower"]) / close
    indicators["momentum_10"] = close - close.shift(10)
    indicators["volatility_20"] = close.rolling(20).std()

    # Actual direction (next candle)
    actual_dir = (close.shift(-1) > close).astype(int)

    # Drop NaN rows
    mask = indicators.notna().all(axis=1) & actual_dir.notna()
    indicators = indicators[mask]
    actual_dir = actual_dir[mask]

    # Binary signals: 1 = bullish, 0 = bearish
    signals = pd.DataFrame(index=indicators.index)
    signals["sma_10_cross"] = (indicators["sma_10"] > close.loc[indicators.index]).astype(int)
    signals["sma_20_cross"] = (indicators["sma_20"] > close.loc[indicators.index]).astype(int)
    signals["macd_signal"] = (indicators["macd"] > 0).astype(int)
    signals["rsi_oversold"] = (indicators["rsi_14"] < 30).astype(int)
    signals["rsi_overbought"] = (indicators["rsi_14"] > 70).astype(int)
    signals["bb_low_cross"] = (close.loc[indicators.index] < indicators["bb_lower"]).astype(int)
    signals["bb_high_cross"] = (close.loc[indicators.index] > indicators["bb_upper"]).astype(int)
    signals["momentum_pos"] = (indicators["momentum_10"] > 0).astype(int)
    signals["volatility_high"] = (indicators["volatility_20"] > indicators["volatility_20"].median()).astype(int)

    # Correlation matrix of indicators
    corr_matrix = indicators.corr().round(4)

    # Correlation matrix of signals
    signal_corr = signals.corr().round(4)

    # Predictive power: accuracy when indicator says bullish vs bearish
    feature_importance = {}
    for col in signals.columns:
        bull_mask = signals[col] == 1
        bear_mask = signals[col] == 0
        bull_acc = float(actual_dir[bull_mask].mean()) if bull_mask.sum() > 0 else 0.5
        bear_acc = float((1 - actual_dir[bear_mask]).mean()) if bear_mask.sum() > 0 else 0.5
        overall_acc = float((signals[col] == actual_dir).mean())
        feature_importance[col] = {
            "overall_accuracy": round(overall_acc, 4),
            "bullish_accuracy": round(bull_acc, 4),
            "bearish_accuracy": round(bear_acc, 4),
            "bullish_signals": int(bull_mask.sum()),
            "bearish_signals": int(bear_mask.sum()),
            "predictive_power": round(abs(bull_acc - 0.5) + abs(bear_acc - 0.5), 4),
        }

    # Rank by predictive power
    ranked = sorted(feature_importance.items(), key=lambda x: x[1]["predictive_power"], reverse=True)

    # Find redundant indicators (|corr| > 0.8)
    redundant = []
    cols = list(indicators.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c = corr_matrix.loc[cols[i], cols[j]]
            if abs(c) > 0.8:
                redundant.append({
                    "indicator_1": cols[i],
                    "indicator_2": cols[j],
                    "correlation": round(float(c), 4),
                })

    results = {
        "feature_ranking": [{"indicator": k, **v} for k, v in ranked],
        "redundant_pairs": redundant,
    }

    with open(OUTPUT_DIR / "feature_importance.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(OUTPUT_DIR / "correlation_matrix.json", "w") as f:
        json.dump(corr_matrix.to_dict(), f, indent=2)

    # Print summary
    print("\n" + "=" * 50)
    print("FEATURE ANALYSIS RESULTS")
    print("=" * 50)
    print("\nIndicator Ranking by Predictive Power:")
    for item in ranked:
        name = item[0]
        pp = item[1]["predictive_power"]
        acc = item[1]["overall_accuracy"]
        print(f"  {name:20s}  power={pp:.4f}  acc={acc:.4f}")

    print(f"\nRedundant pairs (|corr| > 0.8): {len(redundant)}")
    for r in redundant:
        print(f"  {r['indicator_1']} <-> {r['indicator_2']}  corr={r['correlation']}")

    print(f"\nResults saved to {OUTPUT_DIR}")


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_bollinger(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    return sma + std_mult * std, sma - std_mult * std


if __name__ == "__main__":
    main()
