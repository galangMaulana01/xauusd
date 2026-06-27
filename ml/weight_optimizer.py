#!/usr/bin/env python3
"""Optimize indicator weights using ML on historical predictions."""

import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit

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
    print(f"Got {len(df)} candles")
    return df


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== XAUUSD Weight Optimizer ===\n")

    max_candles = 50000
    if len(sys.argv) > 1:
        max_candles = int(sys.argv[1])

    try:
        df = fetch_candles(max_candles)
    except Exception as e:
        print(f"ERROR: Cannot connect to engine: {e}")
        sys.exit(1)

    close = df["close"].astype(float)

    # Build indicator signal matrix (0 or 1 for each indicator)
    signals = pd.DataFrame(index=df.index)
    signals["sma_10_bull"] = (close.rolling(10).mean() < close).astype(int)
    signals["sma_20_bull"] = (close.rolling(20).mean() < close).astype(int)
    signals["sma_50_bull"] = (close.rolling(50).mean() < close).astype(int)
    signals["ema_12_bull"] = (close.ewm(span=12).mean() < close).astype(int)
    signals["ema_26_bull"] = (close.ewm(span=26).mean() < close).astype(int)
    signals["macd_bull"] = ((close.ewm(span=12).mean() - close.ewm(span=26).mean()) > 0).astype(int)
    signals["rsi_oversold"] = (compute_rsi(close, 14) < 30).astype(int)
    signals["momentum_10_bull"] = ((close - close.shift(10)) > 0).astype(int)

    # Target: actual next-candle direction
    target = (close.shift(-1) > close).astype(int)

    # Drop NaN
    mask = signals.notna().all(axis=1) & target.notna()
    X = signals[mask].values
    y = target[mask].values
    print(f"Training samples: {len(X)}")
    print(f"Feature columns: {list(signals.columns)}")
    if len(X) < 100:
        print(f"ERROR: Not enough training samples ({len(X)}). Need at least 100.")
        sys.exit(1)
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print(f"ERROR: Target has only one class ({unique_classes}). Need both 0 and 1.")
        sys.exit(1)

    # Time-series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)
    lr_scores = []
    rf_scores = []

    print("\nRunning time-series cross-validation...")
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        lr = LogisticRegression(max_iter=1000, C=1.0)
        lr.fit(X_train, y_train)
        lr_acc = accuracy_score(y_test, lr.predict(X_test))
        lr_scores.append(lr_acc)

        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        rf.fit(X_train, y_train)
        rf_acc = accuracy_score(y_test, rf.predict(X_test))
        rf_scores.append(rf_acc)

        print(f"  Fold {fold+1}: LR={lr_acc:.4f}, RF={rf_acc:.4f}")

    lr_mean = np.mean(lr_scores)
    rf_mean = np.mean(rf_scores)
    print(f"\nMean CV accuracy: LR={lr_mean:.4f}, RF={rf_mean:.4f}")

    # Use the better model to extract weights
    if rf_mean >= lr_mean:
        print("Using RandomForest for final weights")
        model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X, y)
        importances = model.feature_importances_
        weight_type = "feature_importance"
    else:
        print("Using LogisticRegression for final weights")
        model = LogisticRegression(max_iter=1000, C=1.0)
        model.fit(X, y)
        importances = model.coef_[0]
        weight_type = "logistic_coefficient"

    # Normalize weights to sum to 1
    total = np.sum(np.abs(importances))
    if total > 0:
        normalized = importances / total
    else:
        normalized = np.ones(len(importances)) / len(importances)

    weights = {}
    for name, imp, norm in zip(signals.columns, importances, normalized):
        weights[name] = {
            weight_type: round(float(imp), 6),
            "normalized_weight": round(float(norm), 6),
        }

    output = {
        "model_type": "RandomForest" if rf_mean >= lr_mean else "LogisticRegression",
        "cross_validation": {
            "logistic_regression_mean": round(float(lr_mean), 6),
            "random_forest_mean": round(float(rf_mean), 6),
            "lr_scores": [round(s, 6) for s in lr_scores],
            "rf_scores": [round(s, 6) for s in rf_scores],
        },
        "weights": weights,
    }

    out_path = OUTPUT_DIR / "optimal_weights.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    # Print
    print("\n" + "=" * 50)
    print("OPTIMAL WEIGHTS")
    print("=" * 50)
    sorted_w = sorted(weights.items(), key=lambda x: abs(x[1]["normalized_weight"]), reverse=True)
    for name, w in sorted_w:
        print(f"  {name:25s}  weight={w['normalized_weight']:+.4f}")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
