#!/usr/bin/env python3
"""
Walk-Forward Validation Framework for XAUUSD Trading Engine.

Performs walk-forward optimization by sliding training/test windows over
historical candle data, seeding the Python engine with training data only,
then evaluating predictions against actual outcomes in each test window.

Usage: python3 walk_forward.py [--train 5000] [--test 500]
"""
import socket
import json
import math
import sys
import os
import time
from collections import defaultdict

# ─── Config ──────────────────────────────────────────────────────────────────

SOCKET_PATH = "/tmp/xauusd.sock"
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "walk_forward_results.json")

DEFAULT_TRAIN_SIZE = 5000
DEFAULT_TEST_SIZE = 500
MAX_CANDLES = 358800
CONNECT_RETRIES = 3
RETRY_DELAY = 2.0
SOCKET_TIMEOUT = 60.0

# Spread cost in price units (~1 pip for XAUUSD = $0.01)
SPREAD_COST = 0.01
# Risk per trade in dollars
RISK_PER_TRADE = 1.0


# ─── Socket Communication ───────────────────────────────────────────────────

def socket_request(request: dict, timeout: float = SOCKET_TIMEOUT) -> dict:
    """Send a JSON request to the Python engine and return parsed response."""
    for attempt in range(CONNECT_RETRIES):
        sock = None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect(SOCKET_PATH)
            payload = json.dumps(request) + "\n"
            sock.sendall(payload.encode())
            chunks = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if b"\n" in chunk:
                    break
            raw = b"".join(chunks).strip()
            return json.loads(raw) if raw else {}
        except (ConnectionRefusedError, FileNotFoundError) as e:
            if attempt < CONNECT_RETRIES - 1:
                print(f"  Connection attempt {attempt+1} failed: {e}. "
                      f"Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                raise
        except Exception as e:
            if attempt < CONNECT_RETRIES - 1:
                print(f"  Request error: {e}. Retrying...")
                time.sleep(RETRY_DELAY)
            else:
                return {"error": str(e)}
        finally:
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass


def fetch_history(limit: int = MAX_CANDLES) -> list:
    """Fetch candle history from the Python engine."""
    resp = socket_request({"action": "history", "limit": limit})
    if isinstance(resp, list):
        return resp
    if isinstance(resp, dict):
        if "error" in resp:
            print(f"  History fetch error: {resp['error']}")
        # Engine may wrap response in a dict with various keys
        for key in ("candles", "history", "data"):
            if key in resp and isinstance(resp[key], list):
                return resp[key]
    return []


def seed_candles(candles: list, batch_size: int = 500) -> bool:
    """Seed the Python engine with candles in batches."""
    total_batches = (len(candles) + batch_size - 1) // batch_size
    for i in range(0, len(candles), batch_size):
        batch = candles[i:i + batch_size]
        batch_num = i // batch_size + 1
        resp = socket_request({"action": "seed", "candles": batch})
        if isinstance(resp, dict) and "error" in resp:
            print(f"    Seed batch {batch_num}/{total_batches} error: "
                  f"{resp['error']}")
            return False
    return True


def get_prediction() -> dict:
    """Get a prediction from the Python engine."""
    resp = socket_request({"action": "predict"}, timeout=10.0)
    if isinstance(resp, dict) and "error" not in resp:
        return resp
    return {}


# ─── Walk-Forward Engine ────────────────────────────────────────────────────

def determine_direction(candle_current: dict, candle_next: dict) -> int:
    """Determine actual direction: +1 = up, -1 = down, 0 = flat."""
    c_curr = float(candle_current["close"])
    c_next = float(candle_next["close"])
    if c_next > c_curr:
        return 1
    elif c_next < c_curr:
        return -1
    return 0


def extract_prediction(pred: dict) -> tuple:
    """Extract (predicted_direction, confidence, prob_up) from engine response."""
    prob_data = pred.get("probability", {})
    prob_up = prob_data.get("probability_up", 50.0)
    confidence = prob_data.get("confidence", "low")

    if prob_up > 52.0:
        direction = 1
    elif prob_up < 48.0:
        direction = -1
    else:
        direction = 0

    return direction, confidence, prob_up


def compute_trade_pnl(predicted_dir: int, actual_dir: int,
                      candle_next: dict) -> float:
    """Compute P&L for a single trade assumption ($1 risk per trade)."""
    if predicted_dir == 0:
        return 0.0

    high = float(candle_next["high"])
    low = float(candle_next["low"])
    close_prev = float(candle_next["open"])
    close_next = float(candle_next["close"])

    # Price move in trade direction
    if predicted_dir == 1:
        raw_move = close_next - close_prev
    else:
        raw_move = close_prev - close_next

    # Normalize to risk unit: assume we risk $1 for a move proportional
    # to the candle range
    candle_range = high - low
    if candle_range <= 0:
        return 0.0

    # P&L = direction_correct * normalized_move - spread
    move_ratio = raw_move / candle_range
    pnl = move_ratio * RISK_PER_TRADE - SPREAD_COST * RISK_PER_TRADE
    return pnl


def run_walk_forward(candles: list, train_size: int,
                     test_size: int) -> dict:
    """Execute walk-forward validation over all candle data."""
    n = len(candles)
    if n < train_size + test_size:
        print(f"ERROR: Not enough candles ({n}). Need at least "
              f"{train_size + test_size}.")
        return {}

    total_windows = (n - train_size) // test_size
    print(f"\nWalk-forward config:")
    print(f"  Total candles:   {n}")
    print(f"  Train window:    {train_size}")
    print(f"  Test window:     {test_size}")
    print(f"  Total windows:   {total_windows}")
    print(f"  Overlap factor:  train slides by {test_size} each step")
    print()

    # Result accumulators
    all_trades = []           # list of per-trade dicts
    window_results = []       # per-window summary
    equity_curve = [0.0]      # cumulative P&L
    running_max_equity = 0.0
    max_drawdown = 0.0
    confidence_buckets = defaultdict(lambda: {"hits": 0, "misses": 0,
                                               "pnl": 0.0, "trades": 0})

    for win_idx in range(total_windows):
        train_start = win_idx * test_size
        train_end = train_start + train_size
        test_start = train_end
        test_end = min(test_start + test_size, n - 1)

        if test_end <= test_start:
            break

        # Progress reporting every 10 windows
        if win_idx % 10 == 0:
            pct = (win_idx / total_windows) * 100
            print(f"  Window {win_idx}/{total_windows} ({pct:.0f}%) "
                  f"| train[{train_start}:{train_end}] "
                  f"test[{test_start}:{test_end}] "
                  f"| equity=${equity_curve[-1]:.2f}")

        # Step 1: Re-seed engine with training candles only
        train_candles = candles[train_start:train_end]
        if not seed_candles(train_candles):
            print(f"    WARNING: Seeding failed for window {win_idx}, "
                  f"skipping.")
            continue

        # Step 2: Walk through test window
        win_hits = 0
        win_misses = 0
        win_pnl = 0.0
        win_trades = 0

        for t in range(test_start, test_end):
            # Get prediction based on data seen so far
            pred = get_prediction()
            if not pred:
                continue

            pred_dir, confidence, prob_up = extract_prediction(pred)
            actual_dir = determine_direction(candles[t], candles[t + 1])

            # Evaluate
            is_hit = (pred_dir == actual_dir and pred_dir != 0)
            is_miss = (pred_dir != actual_dir and pred_dir != 0)
            pnl = compute_trade_pnl(pred_dir, actual_dir, candles[t + 1])

            trade_record = {
                "window": win_idx,
                "candle_idx": t,
                "timestamp": candles[t].get("timestamp", 0),
                "predicted_dir": pred_dir,
                "actual_dir": actual_dir,
                "confidence": confidence,
                "prob_up": prob_up,
                "hit": is_hit,
                "pnl": round(pnl, 6),
            }
            all_trades.append(trade_record)

            if pred_dir != 0:
                win_trades += 1
                win_pnl += pnl
                confidence_buckets[confidence]["trades"] += 1
                confidence_buckets[confidence]["pnl"] += pnl

                if is_hit:
                    win_hits += 1
                    confidence_buckets[confidence]["hits"] += 1
                elif is_miss:
                    win_misses += 1
                    confidence_buckets[confidence]["misses"] += 1

            # Update equity curve only when a trade is taken
            if pred_dir != 0:
                equity_curve.append(equity_curve[-1] + pnl)
                if equity_curve[-1] > running_max_equity:
                    running_max_equity = equity_curve[-1]
                dd = running_max_equity - equity_curve[-1]
                if dd > max_drawdown:
                    max_drawdown = dd

            # Feed the actual candle into the engine so the next prediction
            # uses updated state
            socket_request({"action": "seed", "candles": [candles[t + 1]]})

        # Record window summary
        win_total = win_hits + win_misses
        window_results.append({
            "window": win_idx,
            "train_range": [train_start, train_end],
            "test_range": [test_start, test_end],
            "hits": win_hits,
            "misses": win_misses,
            "accuracy": win_hits / win_total if win_total > 0 else 0.0,
            "pnl": round(win_pnl, 4),
            "trades": win_trades,
        })

    return {
        "trades": all_trades,
        "windows": window_results,
        "equity_curve": equity_curve,
        "confidence_buckets": dict(confidence_buckets),
        "max_drawdown": round(max_drawdown, 4),
    }


# ─── Metrics Computation ────────────────────────────────────────────────────

def compute_metrics(results: dict) -> dict:
    """Compute aggregate performance metrics from walk-forward results."""
    trades = results["trades"]
    windows = results["windows"]
    equity_curve = results["equity_curve"]
    max_drawdown = results["max_drawdown"]
    conf_buckets = results["confidence_buckets"]

    if not trades:
        return {"error": "No trades recorded"}

    active_trades = [t for t in trades if t["predicted_dir"] != 0]
    total_active = len(active_trades)
    total_hits = sum(1 for t in active_trades if t["hit"])
    total_misses = sum(1 for t in active_trades if not t["hit"])

    # Overall accuracy
    accuracy = total_hits / total_active if total_active > 0 else 0.0

    # Win rate by confidence
    win_rate_by_conf = {}
    for conf, data in conf_buckets.items():
        total = data["hits"] + data["misses"]
        win_rate_by_conf[conf] = {
            "trades": data["trades"],
            "hits": data["hits"],
            "misses": data["misses"],
            "win_rate": round(data["hits"] / total, 4) if total > 0 else 0.0,
            "pnl": round(data["pnl"], 4),
        }

    # Profit factor
    gross_profit = sum(t["pnl"] for t in active_trades if t["pnl"] > 0)
    gross_loss = abs(sum(t["pnl"] for t in active_trades if t["pnl"] < 0))
    profit_factor = (gross_profit / gross_loss
                     if gross_loss > 0 else float("inf"))

    # Sharpe ratio (annualized using actual trade count)
    pnls = [t["pnl"] for t in active_trades]
    if len(pnls) > 1:
        mean_pnl = sum(pnls) / len(pnls)
        variance = sum((p - mean_pnl) ** 2 for p in pnls) / (len(pnls) - 1)
        std_pnl = math.sqrt(variance) if variance > 0 else 0.0
        # Annualize: scale by sqrt of actual trades per year
        # Estimate trades per year from actual trade rate
        if len(active_trades) > 1:
            first_ts = active_trades[0].get("timestamp", 0)
            last_ts = active_trades[-1].get("timestamp", 0)
            if last_ts > first_ts:
                elapsed_seconds = last_ts - first_ts
                elapsed_years = elapsed_seconds / (365.25 * 24 * 3600)
                trades_per_year = len(active_trades) / max(elapsed_years, 1e-9)
            else:
                trades_per_year = len(active_trades)
        else:
            trades_per_year = 1
        if std_pnl > 0:
            sharpe = (mean_pnl / std_pnl) * math.sqrt(trades_per_year)
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    # Calmar ratio (annualized return / max drawdown)
    total_pnl = equity_curve[-1] if equity_curve else 0.0
    n_trades = len(active_trades)
    # Reuse trades_per_year computed above for Sharpe (or estimate if not available)
    if n_trades > 1:
        first_ts = active_trades[0].get("timestamp", 0)
        last_ts = active_trades[-1].get("timestamp", 0)
        if last_ts > first_ts:
            elapsed_seconds = last_ts - first_ts
            elapsed_years = elapsed_seconds / (365.25 * 24 * 3600)
            calmar_trades_per_year = n_trades / max(elapsed_years, 1e-9)
        else:
            calmar_trades_per_year = n_trades
        annualized_return = (total_pnl / n_trades) * calmar_trades_per_year
    elif n_trades > 0:
        annualized_return = total_pnl
    else:
        annualized_return = 0.0
    calmar = (annualized_return / max_drawdown
              if max_drawdown > 0 else float("inf"))

    # Average trade duration (in candles, approx 1 candle = 1 min for M1)
    # Since we trade per candle, avg duration is ~1 candle
    avg_trade_duration = 1.0

    # Equity curve stats
    equity_min = min(equity_curve) if equity_curve else 0.0
    equity_max = max(equity_curve) if equity_curve else 0.0

    return {
        "total_candles_evaluated": len(trades),
        "total_active_trades": total_active,
        "total_hits": total_hits,
        "total_misses": total_misses,
        "total_accuracy": round(accuracy, 4),
        "win_rate_by_confidence": win_rate_by_conf,
        "gross_profit": round(gross_profit, 4),
        "gross_loss": round(gross_loss, 4),
        "profit_factor": round(profit_factor, 4),
        "total_pnl": round(total_pnl, 4),
        "sharpe_ratio_annualized": round(sharpe, 4),
        "max_drawdown": round(max_drawdown, 4),
        "calmar_ratio": round(calmar, 4),
        "avg_trade_duration_candles": avg_trade_duration,
        "equity_min": round(equity_min, 4),
        "equity_max": round(equity_max, 4),
    }


# ─── Regime Detection ───────────────────────────────────────────────────────

def detect_regime_changes(windows: list, lookback: int = 10,
                          threshold: float = 0.15) -> dict:
    """Detect regime changes by analyzing accuracy trends across windows."""
    if len(windows) < lookback * 2:
        return {
            "status": "insufficient_data",
            "message": f"Need at least {lookback*2} windows for regime detection"
        }

    # Compute rolling accuracy
    rolling_acc = []
    for i in range(len(windows)):
        start = max(0, i - lookback + 1)
        subset = windows[start:i + 1]
        total = sum(w["hits"] + w["misses"] for w in subset)
        hits = sum(w["hits"] for w in subset)
        acc = hits / total if total > 0 else 0.5
        rolling_acc.append(acc)

    # Compare recent vs historical
    recent_acc = rolling_acc[-lookback:]
    historical_acc = rolling_acc[:-lookback] if len(rolling_acc) > lookback else rolling_acc

    recent_mean = sum(recent_acc) / len(recent_acc) if recent_acc else 0.5
    hist_mean = (sum(historical_acc) / len(historical_acc)
                 if historical_acc else 0.5)

    delta = recent_mean - hist_mean

    # Detect trend direction in recent accuracy
    if len(rolling_acc) >= 5:
        recent_5 = rolling_acc[-5:]
        trend_slope = (recent_5[-1] - recent_5[0]) / 4
    else:
        trend_slope = 0.0

    # Classify regime
    if delta < -threshold:
        regime = "degrading"
        message = (f"REGIME CHANGE DETECTED: Accuracy dropped by "
                   f"{abs(delta)*100:.1f}% in recent windows. "
                   f"Model may be struggling with new market conditions.")
    elif delta > threshold:
        regime = "improving"
        message = (f"ADAPTATION DETECTED: Accuracy improved by "
                   f"{delta*100:.1f}% in recent windows. "
                   f"Model adapting well to current conditions.")
    else:
        regime = "stable"
        message = ("Performance stable. No significant regime change "
                   "detected.")

    # Find the worst window (potential regime boundary)
    worst_idx = min(range(len(windows)),
                    key=lambda i: windows[i].get("accuracy", 1.0))
    best_idx = max(range(len(windows)),
                   key=lambda i: windows[i].get("accuracy", 0.0))

    return {
        "regime": regime,
        "message": message,
        "recent_accuracy": round(recent_mean, 4),
        "historical_accuracy": round(hist_mean, 4),
        "accuracy_delta": round(delta, 4),
        "recent_trend_slope": round(trend_slope, 6),
        "worst_window": {
            "index": worst_idx,
            "accuracy": round(windows[worst_idx].get("accuracy", 0), 4),
            "range": windows[worst_idx].get("test_range", []),
        },
        "best_window": {
            "index": best_idx,
            "accuracy": round(windows[best_idx].get("accuracy", 0), 4),
            "range": windows[best_idx].get("test_range", []),
        },
    }


# ─── Text Summary ───────────────────────────────────────────────────────────

def print_summary(metrics: dict, regime: dict, windows: list) -> None:
    """Print a formatted text summary to stdout."""
    print("\n" + "=" * 70)
    print("  WALK-FORWARD VALIDATION RESULTS")
    print("=" * 70)

    print(f"\n  Total candles evaluated:  {metrics.get('total_candles_evaluated', 0)}")
    print(f"  Total active trades:      {metrics.get('total_active_trades', 0)}")
    print(f"  Hits / Misses:            {metrics.get('total_hits', 0)} / "
          f"{metrics.get('total_misses', 0)}")
    print(f"  Overall accuracy:         "
          f"{metrics.get('total_accuracy', 0)*100:.2f}%")

    print(f"\n  --- P&L ---")
    print(f"  Total P&L:                ${metrics.get('total_pnl', 0):.4f}")
    print(f"  Gross profit:             ${metrics.get('gross_profit', 0):.4f}")
    print(f"  Gross loss:               ${metrics.get('gross_loss', 0):.4f}")
    print(f"  Profit factor:            {metrics.get('profit_factor', 0):.4f}")

    print(f"\n  --- Risk ---")
    print(f"  Sharpe ratio (annualized):{metrics.get('sharpe_ratio_annualized', 0):.4f}")
    print(f"  Max drawdown:             ${metrics.get('max_drawdown', 0):.4f}")
    print(f"  Calmar ratio:             {metrics.get('calmar_ratio', 0):.4f}")
    print(f"  Equity range:             "
          f"${metrics.get('equity_min', 0):.2f} to "
          f"${metrics.get('equity_max', 0):.2f}")

    print(f"\n  --- Win Rate by Confidence ---")
    wr = metrics.get("win_rate_by_confidence", {})
    for conf in ["high", "medium", "low"]:
        data = wr.get(conf, {})
        if data.get("trades", 0) > 0:
            print(f"    {conf:>8s}: {data['win_rate']*100:5.1f}% "
                  f"({data['hits']}/{data['hits']+data['misses']}) "
                  f"| {data['trades']} trades "
                  f"| P&L ${data['pnl']:.4f}")
        else:
            print(f"    {conf:>8s}: no trades")

    print(f"\n  --- Regime Analysis ---")
    print(f"  Status:                   {regime.get('regime', 'unknown')}")
    print(f"  {regime.get('message', '')}")
    if "recent_accuracy" in regime:
        print(f"  Recent accuracy:          "
              f"{regime['recent_accuracy']*100:.2f}%")
        print(f"  Historical accuracy:      "
              f"{regime['historical_accuracy']*100:.2f}%")
    if "worst_window" in regime:
        w = regime["worst_window"]
        print(f"  Worst window:             #{w['index']} "
              f"({w['accuracy']*100:.1f}%)")
    if "best_window" in regime:
        b = regime["best_window"]
        print(f"  Best window:              #{b['index']} "
              f"({b['accuracy']*100:.1f}%)")

    # Window-level summary
    if windows:
        accs = [w["accuracy"] for w in windows if w.get("hits", 0) +
                w.get("misses", 0) > 0]
        if accs:
            print(f"\n  --- Window Summary ---")
            print(f"  Windows evaluated:        {len(windows)}")
            print(f"  Mean window accuracy:     "
                  f"{sum(accs)/len(accs)*100:.2f}%")
            print(f"  Std window accuracy:      "
                  f"{_std(accs)*100:.2f}%")
            print(f"  Min / Max accuracy:       "
                  f"{min(accs)*100:.1f}% / {max(accs)*100:.1f}%")

    print("\n" + "=" * 70)


def _std(values: list) -> float:
    """Compute standard deviation."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


# ─── Main ────────────────────────────────────────────────────────────────────

def parse_args() -> tuple:
    """Parse command-line arguments for train/test sizes."""
    train_size = DEFAULT_TRAIN_SIZE
    test_size = DEFAULT_TEST_SIZE

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--train" and i + 1 < len(args):
            train_size = int(args[i + 1])
            i += 2
        elif args[i] == "--test" and i + 1 < len(args):
            test_size = int(args[i + 1])
            i += 2
        elif args[i] == "--help":
            print("Usage: walk_forward.py [--train N] [--test N]")
            print(f"  --train N  Training window size (default: {DEFAULT_TRAIN_SIZE})")
            print(f"  --test N   Test window size (default: {DEFAULT_TEST_SIZE})")
            sys.exit(0)
        else:
            i += 1

    return train_size, test_size


def main():
    print("=" * 70)
    print("  XAUUSD Walk-Forward Validation Framework")
    print("=" * 70)

    train_size, test_size = parse_args()
    print(f"\n  Train window: {train_size}")
    print(f"  Test window:  {test_size}")

    # Step 1: Fetch all candles from the engine
    print(f"\nFetching candle history (up to {MAX_CANDLES})...")
    start_time = time.time()
    candles = fetch_history(limit=MAX_CANDLES)
    elapsed = time.time() - start_time
    print(f"  Loaded {len(candles)} candles in {elapsed:.1f}s")

    if len(candles) < train_size + test_size:
        print(f"\nERROR: Need at least {train_size + test_size} candles, "
              f"got {len(candles)}.")
        print("Run scripts/seed_data.py first to populate the engine.")
        sys.exit(1)

    price_min = min(float(c["low"]) for c in candles)
    price_max = max(float(c["high"]) for c in candles)
    print(f"  Price range: ${price_min:.2f} - ${price_max:.2f}")

    # Step 2: Run walk-forward validation
    print(f"\nStarting walk-forward validation...")
    wf_start = time.time()
    results = run_walk_forward(candles, train_size, test_size)
    wf_elapsed = time.time() - wf_start
    print(f"\nWalk-forward completed in {wf_elapsed:.1f}s")

    if not results or not results.get("trades"):
        print("ERROR: No trades recorded. Check engine connectivity.")
        sys.exit(1)

    # Step 3: Compute aggregate metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(results)

    # Step 4: Detect regime changes
    regime = detect_regime_changes(results["windows"])

    # Step 5: Print summary
    print_summary(metrics, regime, results["windows"])

    # Step 6: Save JSON output
    output = {
        "metadata": {
            "train_size": train_size,
            "test_size": test_size,
            "total_candles": len(candles),
            "price_range": [price_min, price_max],
            "execution_time_seconds": round(wf_elapsed, 1),
            "timestamp": int(time.time()),
        },
        "metrics": metrics,
        "regime_analysis": regime,
        "windows": results["windows"],
        "equity_curve_sample": results["equity_curve"][::max(
            1, len(results["equity_curve"]) // 1000)],  # Downsample
        "max_drawdown": results["max_drawdown"],
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_PATH}")
    print(f"File size: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
