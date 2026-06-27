#!/usr/bin/env python3
"""
End-to-end test suite for the XAUUSD prediction engine.

Verifies the full pipeline:
  1. Python engine is running (socket exists)
  2. Seed 500 test candles via socket
  3. Request prediction and validate response schema
  4. Verify specific advanced indicator categories are present
  5. Verify indicator values are finite and in valid ranges
  6. Run 10 predictions with 6-second intervals, verify consistency
  7. Output pass/fail for each check and a final summary

Usage:
    python3 run_e2e.py           # full suite
    python3 run_e2e.py --quick   # skip the 10-prediction consistency loop
"""

import json
import math
import os
import random
import socket
import sys
import time

# ── Config ──────────────────────────────────────────────────────────────────

SOCKET_PATH = "/tmp/xauusd.sock"
SEED_COUNT = 500
CONSISTENCY_RUNS = 10
CONSISTENCY_INTERVAL = 6  # seconds between predictions
BASE_PRICE = 3350.0

# ── Helpers ─────────────────────────────────────────────────────────────────

class Results:
    """Collect pass/fail results and print a summary."""

    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []  # list of (label, detail)

    def ok(self, label: str):
        self.passed += 1
        print(f"  ✅ PASS: {label}")

    def fail(self, label: str, detail: str = ""):
        self.failed += 1
        self.errors.append((label, detail))
        suffix = f" — {detail}" if detail else ""
        print(f"  ❌ FAIL: {label}{suffix}")

    def check(self, label: str, condition: bool, detail: str = ""):
        if condition:
            self.ok(label)
        else:
            self.fail(label, detail)

    def summary(self):
        total = self.passed + self.failed
        print("\n" + "=" * 64)
        print(f"  E2E RESULTS: {self.passed}/{total} passed, {self.failed} failed")
        print("=" * 64)
        if self.errors:
            print("\n  Failed checks:")
            for label, detail in self.errors:
                suffix = f" — {detail}" if detail else ""
                print(f"    • {label}{suffix}")
        print()
        return self.failed == 0


def send_request(req: dict, timeout: float = 30.0) -> dict:
    """Send a JSON request to the Python engine and return parsed response."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.connect(SOCKET_PATH)
    data = json.dumps(req) + "\n"
    sock.sendall(data.encode())
    # Shut down write side so the engine knows request is complete
    try:
        sock.shutdown(socket.SHUT_WR)
    except OSError:
        pass
    chunks = []
    while True:
        try:
            chunk = sock.recv(524288)
        except socket.timeout:
            break
        if not chunk:
            break
        chunks.append(chunk)
    sock.close()
    raw = b"".join(chunks).decode().strip()
    if not raw:
        return {}
    return json.loads(raw)


def generate_candles(n: int, base_price: float = BASE_PRICE) -> list:
    """Generate n realistic XAUUSD M1 candles."""
    candles = []
    price = base_price
    trend = 0.0
    vol = 0.5
    now = int(time.time())
    start_ts = now - (n * 60)

    for i in range(n):
        ts = start_ts + (i * 60)
        # Regime changes every ~100-300 candles
        if i % random.randint(100, 300) == 0:
            trend = random.uniform(-0.002, 0.002)
            vol = random.uniform(0.3, 1.2)
        # Volatility clustering
        vol = 0.95 * vol + 0.05 * abs(random.gauss(0, 0.5))
        vol = max(0.1, min(vol, 3.0))

        change = random.gauss(trend, vol)
        open_price = price
        high_ext = abs(random.gauss(0, vol * 0.5))
        low_ext = abs(random.gauss(0, vol * 0.5))
        close_price = open_price + change
        high_price = max(open_price, close_price) + high_ext
        low_price = min(open_price, close_price) - low_ext
        high_price = max(high_price, open_price, close_price)
        low_price = min(low_price, open_price, close_price)

        candles.append({
            "timestamp": ts,
            "open": round(open_price, 2),
            "high": round(high_price, 2),
            "low": round(low_price, 2),
            "close": round(close_price, 2),
        })
        price = close_price

    return candles


def is_finite_number(v) -> bool:
    """Check that a value is a finite number (int or float)."""
    if isinstance(v, (int, float)):
        return math.isfinite(v)
    return False


# ── Test 1: Socket exists ──────────────────────────────────────────────────

def test_socket_exists(r: Results):
    print("\n[1/7] Checking Python engine socket...")
    r.check(
        f"Socket exists at {SOCKET_PATH}",
        os.path.exists(SOCKET_PATH),
        f"{SOCKET_PATH} not found — is the Python engine running?",
    )


# ── Test 2: Seed candles ───────────────────────────────────────────────────

def test_seed_candles(r: Results) -> bool:
    print(f"\n[2/7] Seeding {SEED_COUNT} test candles...")
    candles = generate_candles(SEED_COUNT)
    r.check("Generated seed candles", len(candles) == SEED_COUNT)

    try:
        resp = send_request({"action": "seed", "candles": candles}, timeout=30)
        # Engine may respond with status or empty; success = no exception
        r.ok(f"Seeded {SEED_COUNT} candles to engine")
        return True
    except Exception as e:
        r.fail("Seed candles failed", str(e))
        return False


# ── Test 3: Prediction response schema ─────────────────────────────────────

REQUIRED_EXTRA_KEYS = [
    # Trend/Momentum
    "stoch_rsi", "ultimate_oscillator", "ppo", "trix",
    # Volatility
    "yang_zhang", "rogers_satchell", "gjr_garch",
    # Statistical Tests
    "jarque_bera", "ljung_box", "adf_test",
    # Information Theory
    "approx_entropy", "transfer_entropy", "shannon_entropy",
    # Bayesian / Regime
    "bayesian_weights", "regime_state",
    # Chart Transforms
    "heikin_ashi", "renko",
    # Pattern Recognition
    "candlestick_patterns",
]


def test_prediction_schema(r: Results) -> dict | None:
    print("\n[3/7] Requesting prediction and validating response schema...")
    try:
        pred = send_request({"action": "predict"}, timeout=30)
    except Exception as e:
        r.fail("Predict request failed", str(e))
        return None

    r.check("Response is a dict", isinstance(pred, dict))

    # probability block
    prob = pred.get("probability")
    r.check("probability key exists", prob is not None)
    if not isinstance(prob, dict):
        r.fail("probability is not a dict", str(type(prob)))
        return pred

    prob_up = prob.get("probability_up")
    r.check(
        "probability_up is float in 0-100",
        isinstance(prob_up, (int, float)) and 0 <= prob_up <= 100,
        f"got {prob_up!r}",
    )
    confidence = prob.get("confidence")
    r.check(
        "confidence is a string",
        isinstance(confidence, str),
        f"got {confidence!r}",
    )
    detail = prob.get("detail")
    r.check(
        "detail is a list",
        isinstance(detail, list),
        f"got {type(detail).__name__}",
    )
    r.check(
        "detail has at least 5 entries",
        isinstance(detail, list) and len(detail) >= 5,
        f"got {len(detail) if isinstance(detail, list) else 'N/A'} entries",
    )

    # extra block
    extra = pred.get("extra")
    r.check("extra key exists", extra is not None)
    r.check(
        "extra is an object with 50+ keys",
        isinstance(extra, dict) and len(extra) >= 50,
        f"got {len(extra) if isinstance(extra, dict) else type(extra).__name__} keys",
    )

    return pred


# ── Test 4: Specific extra indicators present ─────────────────────────────

def test_specific_indicators(r: Results, pred: dict | None):
    print("\n[4/7] Verifying specific extra indicators are present...")
    if not pred or not isinstance(pred.get("extra"), dict):
        r.fail("Cannot check indicators — no valid prediction")
        return

    extra = pred["extra"]
    for key in REQUIRED_EXTRA_KEYS:
        r.check(f"extra.{key} present", key in extra)


# ── Test 5: Indicator value ranges ─────────────────────────────────────────

# RSI-like indicators: 0-100
RSI_LIKE = [
    "stoch_rsi", "stoch_k", "stoch_d", "williams_r", "ultimate_oscillator",
    "cci", "mfi",
]
# Probability indicators: 0-100
PROB_LIKE = [
    "probability_up",
]
# Volatility indicators: should be > 0
VOL_LIKE = [
    "yang_zhang", "rogers_satchell", "realized_variance", "atr", "natr",
]
# Correlation indicators: -1 to 1
CORR_LIKE = [
    "hurst", "autocorr_1", "autocorr_5",
]


def test_value_ranges(r: Results, pred: dict | None):
    print("\n[5/7] Verifying indicator values are finite and in valid ranges...")
    if not pred or not isinstance(pred.get("extra"), dict):
        r.fail("Cannot check ranges — no valid prediction")
        return

    extra = pred["extra"]
    prob = pred.get("probability", {})

    # Check probability_up range
    prob_up = prob.get("probability_up")
    if prob_up is not None:
        r.check(
            "probability_up in 0-100",
            isinstance(prob_up, (int, float)) and 0 <= prob_up <= 100,
            f"got {prob_up}",
        )

    # Check RSI-like extra indicators
    for key in RSI_LIKE:
        val = extra.get(key)
        if val is None:
            continue  # not present, skip
        if isinstance(val, dict):
            # Some indicators return nested dicts (e.g., stochastic k/d)
            for subkey, subval in val.items():
                if isinstance(subval, (int, float)):
                    r.check(
                        f"extra.{key}.{subkey} in 0-100",
                        0 <= subval <= 100,
                        f"got {subval}",
                    )
        elif isinstance(val, list):
            # Some return arrays
            for idx, item in enumerate(val[:3]):  # check first 3
                if isinstance(item, (int, float)):
                    r.check(
                        f"extra.{key}[{idx}] in 0-100",
                        0 <= item <= 100,
                        f"got {item}",
                    )
        elif isinstance(val, (int, float)):
            r.check(
                f"extra.{key} in 0-100",
                0 <= val <= 100,
                f"got {val}",
            )

    # Check volatility-like: > 0
    for key in VOL_LIKE:
        val = extra.get(key)
        if val is None:
            continue
        if isinstance(val, (int, float)):
            r.check(
                f"extra.{key} > 0",
                val > 0,
                f"got {val}",
            )

    # Check all top-level numeric extra values are finite
    non_finite = []
    for key, val in extra.items():
        if isinstance(val, (int, float)) and not math.isfinite(val):
            non_finite.append(key)
    r.check(
        "All numeric extra values are finite",
        len(non_finite) == 0,
        f"non-finite keys: {non_finite}",
    )

    # Check detail entries have required fields
    detail = prob.get("detail", [])
    if isinstance(detail, list) and detail:
        entry = detail[0]
        r.check(
            "Detail entries are dicts",
            isinstance(entry, dict),
            f"got {type(entry).__name__}",
        )
        if isinstance(entry, dict):
            # Check for common fields
            has_indicator = "indicator" in entry or "name" in entry
            has_value = "value" in entry or "score" in entry
            r.check("Detail entry has indicator/name field", has_indicator)
            r.check("Detail entry has value/score field", has_value)


# ── Test 6: Consistency over multiple predictions ─────────────────────────

def test_consistency(r: Results, quick: bool = False):
    runs = 1 if quick else CONSISTENCY_RUNS
    interval = 0 if quick else CONSISTENCY_INTERVAL
    print(f"\n[6/7] Running {runs} prediction(s) with {interval}s intervals...")

    predictions = []
    for i in range(runs):
        try:
            pred = send_request({"action": "predict"}, timeout=30)
            predictions.append(pred)
            prob = pred.get("probability", {})
            prob_up = prob.get("probability_up", "N/A")
            conf = prob.get("confidence", "N/A")
            n_extra = len(pred.get("extra", {}))
            print(f"    Run {i+1}/{runs}: prob_up={prob_up}, conf={conf}, extra_keys={n_extra}")
        except Exception as e:
            r.fail(f"Prediction run {i+1}", str(e))
            return

        if i < runs - 1:
            time.sleep(interval)

    # All predictions should return valid dicts
    r.check(
        f"All {runs} predictions returned dicts",
        all(isinstance(p, dict) for p in predictions),
    )

    # All should have probability and extra
    r.check(
        "All predictions have probability key",
        all("probability" in p for p in predictions),
    )
    r.check(
        "All predictions have extra key",
        all("extra" in p for p in predictions),
    )

    # probability_up should be consistent (not wildly different if data hasn't changed)
    # We allow some variation since indicators can be computed differently on cached data
    if runs >= 2:
        prob_values = []
        for p in predictions:
            pu = p.get("probability", {}).get("probability_up")
            if isinstance(pu, (int, float)):
                prob_values.append(pu)

        if len(prob_values) >= 2:
            spread = max(prob_values) - min(prob_values)
            r.check(
                "Probability spread < 20% across runs",
                spread < 20,
                f"spread={spread:.1f}%, values={[round(v, 1) for v in prob_values]}",
            )

    # Extra key count should be stable
    extra_counts = [len(p.get("extra", {})) for p in predictions]
    r.check(
        "Extra key count stable across runs",
        len(set(extra_counts)) <= 2,  # allow minor variation
        f"counts={extra_counts}",
    )


# ── Test 7: History action ─────────────────────────────────────────────────

def test_history(r: Results):
    print("\n[7/7] Testing history retrieval...")
    try:
        resp = send_request({"action": "history", "limit": 10}, timeout=10)
        r.check("History returned data", resp is not None)
        if isinstance(resp, list):
            r.check(
                "History returned at least 1 candle",
                len(resp) >= 1,
                f"got {len(resp)} candles",
            )
            if resp:
                candle = resp[0]
                r.check(
                    "History candle has OHLC fields",
                    isinstance(candle, dict)
                    and all(k in candle for k in ("open", "high", "low", "close")),
                )
        elif isinstance(resp, dict):
            # Some engines wrap in {"candles": [...]}
            candles = resp.get("candles", resp.get("history", []))
            r.check(
                "History returned candle list",
                isinstance(candles, list) and len(candles) >= 1,
            )
    except Exception as e:
        r.fail("History request failed", str(e))


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    quick = "--quick" in sys.argv

    print("=" * 64)
    print("  XAUUSD ENGINE — End-to-End Test Suite")
    print("=" * 64)

    results = Results()

    # 1. Socket
    test_socket_exists(results)
    if not os.path.exists(SOCKET_PATH):
        results.summary()
        sys.exit(1)

    # 2. Seed
    if not test_seed_candles(results):
        results.summary()
        sys.exit(1)

    # Small pause to let engine process seeds
    time.sleep(1)

    # 3. Prediction schema
    pred = test_prediction_schema(results)

    # 4. Specific indicators
    test_specific_indicators(results, pred)

    # 5. Value ranges
    test_value_ranges(results, pred)

    # 6. Consistency
    test_consistency(results, quick=quick)

    # 7. History
    test_history(results)

    # Summary
    all_passed = results.summary()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
