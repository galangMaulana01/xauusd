# XAUUSD Engine — End-to-End Test Suite

Verifies the full prediction pipeline from socket connection through
candle seeding, prediction requests, indicator validation, and consistency
checks.

## Prerequisites

- **Rust engine** running and listening at `/tmp/xauusd.sock`
- **Python 3.10+** (uses `dict | None` syntax)
- No external packages required (standard library only)

## Running

```bash
# Full suite (10 predictions with 6-second intervals ≈ 70 seconds)
python3 tests/e2e/run_e2e.py

# Quick mode (skip consistency loop, runs in ~5 seconds)
python3 tests/e2e/run_e2e.py --quick
```

Exit code is `0` when all checks pass, `1` if any fail.

## What It Tests

| #  | Test                              | Description                                            |
|----|-----------------------------------|--------------------------------------------------------|
| 1  | Socket exists                     | `/tmp/xauusd.sock` is present (engine is running)      |
| 2  | Seed 500 candles                  | Generates realistic M1 candles and seeds via socket    |
| 3  | Prediction schema                 | Response has `probability` and `extra` with 50+ keys   |
| 4  | Specific indicators present       | `stoch_rsi`, `yang_zhang`, `jarque_bera`, etc.         |
| 5  | Value ranges                      | RSI-like 0-100, vol > 0, all finite                    |
| 6  | Consistency (10 runs / 6s gap)    | Probability spread < 20%, stable extra key count       |
| 7  | History retrieval                 | `history` action returns candle data with OHLC fields  |

## Indicators Verified

**Required in `extra`:**

- **Trend/Momentum:** `stoch_rsi`, `ultimate_oscillator`, `ppo`, `trix`
- **Volatility:** `yang_zhang`, `rogers_satchell`, `gjr_garch`
- **Statistical Tests:** `jarque_bera`, `ljung_box`, `adf_test`
- **Information Theory:** `approx_entropy`, `transfer_entropy`, `shannon_entropy`
- **Bayesian/Regime:** `bayesian_weights`, `regime_state`
- **Chart Transforms:** `heikin_ashi`, `renko`
- **Patterns:** `candlestick_patterns`

## Output Format

```
================================================================
  XAUUSD ENGINE — End-to-End Test Suite
================================================================

[1/7] Checking Rust engine socket...
  ✅ PASS: Socket exists at /tmp/xauusd.sock

[2/7] Seeding 500 test candles...
  ✅ PASS: Generated seed candles
  ✅ PASS: Seeded 500 candles to engine

...

================================================================
  E2E RESULTS: 45/45 passed, 0 failed
================================================================
```

## Adding New Checks

Edit `run_e2e.py` and add new test functions following the pattern:

```python
def test_new_feature(r: Results, pred: dict | None):
    print("\n[N/7] Testing new feature...")
    r.check("Description", condition, "optional failure detail")
```

Then call it from `main()` and update the test counter.
