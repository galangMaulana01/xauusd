#!/usr/bin/env python3
"""Walk-forward backtesting against the Rust XAUUSD engine."""

import json
import socket
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SOCKET_PATH = "/tmp/xauusd.sock"
TRAIN_WINDOW = 5000
TEST_WINDOW = 500
OUTPUT_DIR = Path(__file__).parent / "results"


def engine_request(action: str, **kwargs) -> dict:
    """Send a JSON request to the Python engine over Unix socket."""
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
    """Fetch candles from engine."""
    print(f"  Fetching up to {limit} candles...")
    for attempt in range(3):
        try:
            resp = engine_request("history", limit=limit)
            break
        except Exception as e:
            if attempt < 2:
                print(f"  Retry {attempt+1}/3: {e}")
                time.sleep(2)
            else:
                raise
    # Engine returns a direct array for history
    if isinstance(resp, list):
        candles = resp
    elif isinstance(resp, dict):
        candles = resp.get("candles", resp.get("history", resp.get("data", [])))
    else:
        candles = []
    if not candles:
        raise RuntimeError(f"No candles returned: {resp}")
    df = pd.DataFrame(candles)
    print(f"  Got {len(df)} candles")
    return df


def get_prediction() -> dict:
    """Get a prediction from the engine."""
    resp = engine_request("predict")
    return resp


def classify_direction(close_prices: np.ndarray, idx: int) -> int:
    """1 if price goes up at idx, 0 if down."""
    if idx + 1 >= len(close_prices):
        return -1
    return 1 if close_prices[idx + 1] > close_prices[idx] else 0


def calc_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2 or np.std(returns, ddof=1) == 0:
        return 0.0
    return float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252))


def calc_max_drawdown(equity_curve: np.ndarray) -> float:
    if len(equity_curve) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity_curve)
    dd = peak - equity_curve
    return float(np.max(dd))


def run_walk_forward(df: pd.DataFrame) -> dict:
    """Walk-forward validation."""
    closes = df["close"].values if "close" in df.columns else df.iloc[:, 4].values
    n = len(closes)
    print(f"\n  Total candles: {n}")
    print(f"  Train window: {TRAIN_WINDOW}, Test window: {TEST_WINDOW}")

    all_preds = []
    all_actuals = []
    all_confidences = []
    equity = [1.0]
    returns_list = []
    window_results = []

    start = 0
    window_num = 0
    while start + TRAIN_WINDOW + TEST_WINDOW <= n:
        window_num += 1
        test_start = start + TRAIN_WINDOW
        test_end = test_start + TEST_WINDOW

        # Seed the engine with training data
        train_candles = df.iloc[start:test_start].to_dict("records")
        print(f"\n  Window {window_num}: seeding {len(train_candles)} candles...")
        engine_request("seed", candles=train_candles)
        time.sleep(0.5)

        # Get predictions for test window
        correct = 0
        total = 0
        window_preds = []
        window_actuals = []

        test_limit = min(test_end, n - 1)
        for i in range(test_start, test_limit):
            try:
                pred = get_prediction()
                if not pred:
                    continue

                # Engine format: {probability: {probability_up, confidence, detail}, ...}
                prob_data = pred.get("probability", {})
                prob_up = prob_data.get("probability_up", 50.0)
                confidence = prob_data.get("confidence", "low")

                # Map confidence string to numeric
                conf_map = {"high": 0.8, "medium": 0.6, "low": 0.5}
                if isinstance(confidence, str):
                    conf_val = conf_map.get(confidence, 0.5)
                else:
                    conf_val = float(confidence)

                # Derive direction from probability_up (>50 = bullish)
                pred_bin = 1 if prob_up > 50.0 else 0

                actual_dir = classify_direction(closes, i)
                all_preds.append(pred_bin)
                all_actuals.append(actual_dir)
                all_confidences.append(conf_val)
                window_preds.append(pred_bin)
                window_actuals.append(actual_dir)

                # Simulate trade: long if bullish, short if bearish
                ret = (closes[i + 1] - closes[i]) / closes[i]
                if pred_bin == 0:
                    ret = -ret
                returns_list.append(ret)
                equity.append(equity[-1] * (1 + ret))

                if pred_bin == actual_dir:
                    correct += 1
                total += 1
            except Exception as e:
                print(f"    Prediction error at candle {i}: {e}")
                continue

        if total > 0:
            print(f"    Window {window_num} accuracy: {correct}/{total} = {correct/total:.4f}")
            window_results.append({"window": window_num, "accuracy": correct / total, "n": total})

        start += TEST_WINDOW

    # Compute metrics
    if len(all_preds) == 0:
        print("  WARNING: No predictions collected!")
        return {
            "summary": {"total_predictions": 0, "accuracy": 0.0},
            "window_results": window_results,
            "confusion_matrix": {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
        }
    all_preds = np.array(all_preds)
    all_actuals = np.array(all_actuals)
    all_confidences = np.array(all_confidences)
    returns_arr = np.array(returns_list)
    equity_arr = np.array(equity)

    # Classification metrics
    tp = int(np.sum((all_preds == 1) & (all_actuals == 1)))
    tn = int(np.sum((all_preds == 0) & (all_actuals == 0)))
    fp = int(np.sum((all_preds == 1) & (all_actuals == 0)))
    fn = int(np.sum((all_preds == 0) & (all_actuals == 1)))

    accuracy = float((tp + tn) / max(tp + tn + fp + fn, 1))
    precision_bull = float(tp / max(tp + fp, 1))
    recall_bull = float(tp / max(tp + fn, 1))
    f1_bull = 2 * precision_bull * recall_bull / max(precision_bull + recall_bull, 1e-9)
    precision_bear = float(tn / max(tn + fn, 1))
    recall_bear = float(tn / max(tn + fp, 1))
    f1_bear = 2 * precision_bear * recall_bear / max(precision_bear + recall_bear, 1e-9)

    # Profit factor
    gross_profit = float(np.sum(returns_arr[returns_arr > 0]))
    gross_loss = float(np.abs(np.sum(returns_arr[returns_arr < 0])))
    profit_factor = gross_profit / max(gross_loss, 1e-9)

    # Accuracy by confidence bins
    conf_bins = defaultdict(lambda: {"correct": 0, "total": 0})
    for p, a, c in zip(all_preds, all_actuals, all_confidences):
        bin_label = f"{int(c * 10) / 10:.1f}-{int(c * 10) / 10 + 0.1:.1f}"
        conf_bins[bin_label]["total"] += 1
        if p == a:
            conf_bins[bin_label]["correct"] += 1
    acc_by_conf = {k: v["correct"] / max(v["total"], 1) for k, v in conf_bins.items()}

    results = {
        "summary": {
            "total_predictions": len(all_preds),
            "accuracy": round(accuracy, 6),
            "precision_bullish": round(precision_bull, 6),
            "recall_bullish": round(recall_bull, 6),
            "f1_bullish": round(f1_bull, 6),
            "precision_bearish": round(precision_bear, 6),
            "recall_bearish": round(recall_bear, 6),
            "f1_bearish": round(f1_bear, 6),
            "profit_factor": round(profit_factor, 6),
            "sharpe_ratio": round(calc_sharpe(returns_arr), 6),
            "max_drawdown": round(calc_max_drawdown(equity_arr), 6),
            "total_return": round(float(equity_arr[-1] - 1) * 100, 4),
        },
        "accuracy_by_confidence": acc_by_conf,
        "window_results": window_results,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }
    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== XAUUSD Walk-Forward Backtest ===\n")

    max_candles = 358000
    if len(sys.argv) > 1:
        max_candles = int(sys.argv[1])

    try:
        df = fetch_candles(max_candles)
    except Exception as e:
        print(f"ERROR: Cannot connect to engine: {e}")
        sys.exit(1)

    results = run_walk_forward(df)

    out_path = OUTPUT_DIR / "backtest_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    s = results["summary"]
    print("\n" + "=" * 50)
    print("BACKTEST RESULTS")
    print("=" * 50)
    print(f"Total predictions:  {s['total_predictions']}")
    print(f"Accuracy:           {s['accuracy']:.4f}")
    print(f"Bullish  P/R/F1:   {s['precision_bullish']:.4f} / {s['recall_bullish']:.4f} / {s['f1_bullish']:.4f}")
    print(f"Bearish  P/R/F1:   {s['precision_bearish']:.4f} / {s['recall_bearish']:.4f} / {s['f1_bearish']:.4f}")
    print(f"Profit Factor:     {s['profit_factor']:.4f}")
    print(f"Sharpe Ratio:      {s['sharpe_ratio']:.4f}")
    print(f"Max Drawdown:      {s['max_drawdown']:.4f}")
    print(f"Total Return:      {s['total_return']:.2f}%")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
