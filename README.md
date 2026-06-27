# XAUUSD Trading Engine

AI-powered gold (XAUUSD) analysis engine using pure mathematical approaches —
152 Wikipedia-based indicators, weighted ensemble scoring, Bayesian adaptive
learning, and ML-assisted optimization. No black-box models.

---

## Quick Start

```bash
# 1. Build & start the Rust engine
cd /root/xauusd && cargo run

# 2. Seed 1 year of historical data (in another terminal)
python3 scripts/seed_data.py

# 3. Run the end-to-end test suite
python3 tests/e2e/run_e2e.py --quick
```

That's it — the engine is now listening on `/tmp/xauusd.sock` and accepting
predictions over the Unix socket JSON protocol.

### Current Status (2026-06-27)

| Component | Status |
|-----------|--------|
| Rust Core Engine | ✅ 152 indicators, 113 tests, 0 errors |
| Unix Socket API | ✅ Running on /tmp/xauusd.sock |
| Go Client | ✅ Compiled (mock mode) |
| Go Backtester | ✅ Compiled |
| Python ML Framework | ✅ 8 scripts complete |
| E2E Test Suite | ✅ 7-category validation |
| Dashboard | ✅ FastAPI + web + terminal |
| Formula Verification | ✅ All verified against Wikipedia |

---

## Architecture Overview

```
┌─────────────┐     Unix Socket     ┌─────────────────┐     Export      ┌──────────────┐
│  Go Client   │ ──────────────────▶ │  Rust Core       │ ─────────────▶ │  Python ML    │
│  (WebSocket  │   JSON protocol     │  Engine          │   JSON/CSV     │  Research     │
│   + REST)    │ ◀────────────────── │  152 indicators  │ ◀───────────── │  Framework    │
└─────────────┘     /tmp/xauusd.sock │  Scoring system  │                └──────────────┘
                                     └─────────────────┘
                                            ▲
                                            │ Seed / Monitor
                                     ┌──────┴───────┐
                                     │  main.py      │
                                     │  (FastAPI +   │
                                     │   Deriv WS)   │
                                     └──────────────┘
```

**Rust Core** — 152 indicators, ensemble scoring, pattern recognition,
regime detection. All formulas sourced from Wikipedia. Inference < 50ms.

**Go Layer** — Exchange data fetching (WebSocket + REST), data normalization,
backtesting framework.

**Python ML** — Feature analysis, weight optimization, walk-forward
backtesting, real-time monitoring dashboard.

---

## Tech Stack

| Layer         | Language | Role                                       |
|---------------|----------|---------------------------------------------|
| Core Engine   | Rust     | 152 indicators, scoring, inference          |
| API Client    | Go       | Exchange data fetching, WebSocket           |
| Backtester    | Go       | Prediction accuracy testing                 |
| ML Research   | Python   | Feature analysis, optimization, monitoring  |
| Data Scripts  | Python   | Seed data, backtest runner                  |
| Live Server   | Python   | FastAPI + Deriv WebSocket bridge            |

---

## What's Included

### Indicators (152)

| Category               | Count | Examples                                      |
|------------------------|-------|-----------------------------------------------|
| Trend & Moving Averages| 16    | EMA, SMA, Hull, KAMA, DEMA, TEMA, ZLEMA      |
| Momentum & Oscillators | 21    | RSI, MACD, Stochastic, CCI, Williams %R       |
| Volatility             | 16    | Bollinger, ATR, Yang-Zhang, Rogers-Satchell   |
| Statistical Models     | 11    | Regression, correlation, distribution analysis |
| GARCH Variants         | 6     | GARCH, EGARCH, GJR-GARCH, TGARCH              |
| Candlestick Patterns   | 14    | Doji, Hammer, Engulfing, Morning Star, etc.   |
| Information Theory     | 6     | Shannon entropy, transfer entropy, mutual info |
| Signal Processing      | 6     | FFT, wavelet, Hilbert transform                |
| DTW Pattern Matching   | 2     | Dynamic Time Warping template matching         |
| Bayesian Update        | 3     | Adaptive weight learning                       |
| PCA Feature Selection  | 3     | Dimensionality reduction via SVD               |
| Risk Metrics           | 16    | VaR, CVaR, Kelly criterion, Sharpe, Sortino   |
| And more...            | —     | 28 source files total                          |

### Scoring System

Weighted ensemble voting across all indicator categories with:
- Bayesian adaptive weight updates
- Regime-conditional parameters (trending vs. ranging vs. volatile)
- Conflict resolution between signal groups
- Output: direction, probability, confidence, entry/SL/TP levels

### Python ML Framework (`ml/`)

| Script                  | Purpose                                          |
|-------------------------|--------------------------------------------------|
| `feature_analysis.py`   | Correlation & predictive power of indicators      |
| `weight_optimizer.py`   | Optimize ensemble weights using scikit-learn      |
| `backtest_advanced.py`  | Walk-forward backtesting framework                |
| `realtime_monitor.py`   | Live terminal dashboard with ANSI colors          |
| `run_all.py`            | Master script — runs all analyses in sequence     |
| `walk_forward.py`       | Extended walk-forward validation framework        |
| `ensemble_optimizer.py` | Advanced ensemble optimization with cross-valid.  |
| `exchange_connector.py` | Exchange API connector for live data              |

### End-to-End Test Suite (`tests/e2e/`)

7-category test covering: socket connectivity, candle seeding, prediction
schema validation, indicator presence, value ranges, consistency over
multiple predictions, and history retrieval.

### Live Server (`main.py`)

FastAPI server bridging Deriv WebSocket → Rust engine with:
- Real-time XAUUSD price streaming
- Historical candle seeding on startup
- REST endpoints for candles and predictions
- WebSocket endpoint for live price broadcast

---

## How to Run ML Analysis

```bash
# Install Python dependencies
pip install numpy pandas scikit-learn

# Run all analyses (feature analysis → weight optimization → backtest)
python3 ml/run_all.py

# Or run individually
python3 ml/feature_analysis.py      # Indicator correlation analysis
python3 ml/weight_optimizer.py      # Optimize ensemble weights
python3 ml/backtest_advanced.py     # Walk-forward validation

# Real-time monitoring dashboard
python3 ml/realtime_monitor.py

# Results are saved to ml/results/
```

**Prerequisites:** Rust engine must be running at `/tmp/xauusd.sock`.

---

## Project Structure

```
/root/xauusd/
├── CHANGELOG.md               # Version history & phase documentation
├── Cargo.toml                 # Rust project manifest
├── ARCHITECTURE.md            # Detailed architecture document
├── README.md                  # This file
├── main.py                    # FastAPI live server (Deriv bridge)
├── index.html                 # Web dashboard
├── src/                       # Rust source (152 indicators)
│   ├── main.rs                # Unix socket server
│   ├── lib.rs                 # Library exports
│   ├── math/                  # Data structures & helpers
│   └── indicators/            # 22 indicator source files
├── ml/                        # Python ML research framework
│   ├── feature_analysis.py    # Indicator analysis
│   ├── weight_optimizer.py    # Ensemble weight optimization
│   ├── backtest_advanced.py   # Walk-forward backtesting
│   ├── realtime_monitor.py    # Live terminal dashboard
│   ├── run_all.py             # Master runner
│   ├── walk_forward.py        # Extended walk-forward validation
│   ├── ensemble_optimizer.py  # Advanced ensemble optimization
│   ├── exchange_connector.py  # Exchange API connector
│   └── results/               # Output directory
├── go-client/                 # Go API client (WebSocket + REST)
│   ├── main.go               # WebSocket + REST client
│   └── config.json           # Client configuration
├── backtest/                  # Go backtester
│   └── main.go               # Backtest runner
├── scripts/                   # Seed data & backtest scripts
│   ├── seed_data.py          # Generate & seed 1 year data
│   ├── backtest.py           # Python backtest runner
│   └── health_check.py       # System health verification
├── tests/
│   └── e2e/                   # End-to-end test suite
│       ├── run_e2e.py         # Test runner
│       └── README.md          # Test documentation
└── chart/
    ├── m1.bin                 # M1 candle data (binary)
    ├── m15.bin                # M15 candle data (binary)
    └── m1_export.json         # Exported M1 data (JSON)
```

---

## How to Contribute

1. **Indicators**: Add new Wikipedia-based indicators in `src/indicators/`
2. **Tests**: All new indicators must have corresponding unit tests
3. **ML**: Extend the Python framework in `ml/` for new analyses
4. **E2E**: Add new checks to `tests/e2e/run_e2e.py`

Run `cargo test` before submitting changes (113+ tests must pass).

---

## License

Proprietary — All rights reserved.

---

## Links

- [Architecture Document](ARCHITECTURE.md) — Full system design & roadmap
- [E2E Test Suite](tests/e2e/README.md) — End-to-end testing documentation
- [Changelog](CHANGELOG.md) — Version history & phase documentation
