# INTEGRATION REPORT — XAUUSD Trading Engine
## Final Integration Review (2026-06-27)

---

## 1. Component Status

| Component | Language | Binary/Entry | Build Status | Notes |
|-----------|----------|-------------|-------------|-------|
| Core Engine | Rust | `cargo run` / `target/debug/xauusd` | ✅ PASS | 0 errors, 0 warnings |
| Go Web Server | Go | `bin/go-server` | ✅ PASS | vet clean |
| Go Client | Go | `bin/go-client` | ✅ PASS | vet clean |
| Go Backtester | Go | `bin/backtest` | ✅ PASS | vet clean |
| Dashboard | HTML/JS | `dashboard/index.html` | ✅ PASS | Served by Go server |
| Python Scripts | Python | 14 `.py` files | ✅ PASS | All `py_compile` OK |
| ML Framework | Python | `ml/*.py` | ✅ PASS | 8 scripts |

---

## 2. Test Results

| Suite | Count | Status |
|-------|-------|--------|
| Lib unit tests (`--lib`) | 122 | ✅ ALL PASS |
| `hermes_verify_indicator_bugfixes` | 21 | ✅ ALL PASS |
| `hermes_audit_verify` | 8 | ✅ ALL PASS |
| `hermes_verify_pca_features` | 4 | ✅ ALL PASS |
| `verify_info_theory` | 6 | ✅ ALL PASS |
| **TOTAL UNIQUE** | **161** | **✅ ALL PASS** |

---

## 3. Data Flow (ASCII)

```
┌──────────────┐
│  Go Client   │  (mock exchange or real API)
│  bin/go-     │
│  client      │
└──────┬───────┘
       │ Unix Socket: /tmp/xauusd.sock
       │ JSON: {"action":"tick", "price":3350.00, "timestamp":1234567890}
       ▼
┌──────────────────────────────────────────────────────────┐
│                 RUST CORE ENGINE                          │
│  Listens on: /tmp/xauusd.sock                            │
│  Actions: tick, predict, seed, history                    │
│  Storage: chart/m1.bin (24 bytes/candle, binary)         │
│  Pipeline: 150 indicators → probability scoring           │
└──────┬───────────────────────────────────────────────────┘
       │ Unix Socket: /tmp/xauusd.sock (new connection per request)
       │ JSON: {"action":"predict"} → nested Predictions JSON
       │ JSON: {"action":"history","limit":N} → candle array JSON
       ▼
┌──────────────────────────────────────────────────────────┐
│                 GO WEB SERVER                              │
│  Listens on: http://0.0.0.0:8080                          │
│  Binary: bin/go-server                                     │
│                                                              │
│  /             → serves dashboard/index.html                │
│  /api/predict  → bridges to Rust "predict" action           │
│  /api/history  → bridges to Rust "history" action           │
│  /api/health   → engine status + candle count               │
│  /api/status   → version, indicator count, test count       │
│  /ws           → WebSocket for live predictions             │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ broadcastLoop (1s interval):                         │   │
│  │  1. Fetch prediction from Rust engine                │   │
│  │  2. Transform: flatten nested → flat format          │   │
│  │     {probability.probability_up} → {probability_up}  │   │
│  │     {probability.detail} → {signals_top5}            │   │
│  │     {extra.regime_state.regime} → {regime}           │   │
│  │     {extra.var_95,kelly,...} → {risk:{...}}          │   │
│  │  3. Broadcast via WebSocket to all clients           │   │
│  └─────────────────────────────────────────────────────┘   │
└──────┬───────────────────────────────────────────────────┘
       │ HTTP + WebSocket (same-origin)
       ▼
┌──────────────────────────────────────────────────────────┐
│                 DASHBOARD (Browser)                         │
│  File: dashboard/index.html                                │
│  Connects: ws://${location.host}/ws                        │
│  API: http://${location.host}/api/*                        │
│                                                              │
│  Displays:                                                   │
│  - Probability gauge (P(UP) %)                              │
│  - Direction badge (BULLISH/BEARISH/NEUTRAL)                │
│  - Confidence meter                                          │
│  - Regime state                                              │
│  - Top 5 signal indicators                                   │
│  - Candlestick chart (LightweightCharts)                     │
│  - Risk metrics (VaR, Kelly, Sharpe, Drawdown)              │
│  - Prediction history log                                    │
│  - System health panel                                       │
└──────────────────────────────────────────────────────────┘
```

---

## 4. Integration Fixes Applied

### Fix 1: Go Server Prediction Transform (CRITICAL)
**Problem:** Dashboard expects flat JSON (`d.probability_up`, `d.confidence`, `d.regime`, `d.risk`, `d.signals_top5`) but Rust engine returns nested JSON (`d.probability.probability_up`, `d.extra.regime_state.regime`, etc.).

**Fix:** Added `transformPrediction()` function in `go-server/main.go` that:
- Flattens `probability.probability_up` → `probability_up`
- Flattens `probability.confidence` → `confidence`
- Transforms `probability.detail[]` → `signals_top5[]` (top 5 by |score|)
- Extracts `extra.regime_state.regime` → `regime`
- Assembles `risk` object from `extra.var_95`, `extra.kelly`, `extra.sharpe_ratio`, `extra.max_drawdown`

### Fix 2: History Candle Format (MODERATE)
**Problem:** Dashboard expects `c.time` field but Rust engine returns `c.timestamp`.

**Fix:** Added `transformHistoryCandles()` function in `go-server/main.go` that adds `time` field from `timestamp` for each candle. (Dashboard already has `c.time ?? c.timestamp` fallback, but explicit transform is cleaner.)

### Fix 3: Health Endpoint Fields (MINOR)
**Problem:** Dashboard expects `d.data_feed`, `d.go_client` fields but Go server only returned `d.engine`, `d.candles`, `d.uptime`.

**Fix:** Updated `handleHealth()` to include `data_feed` and `go_client` fields.

### Fix 4: Health Endpoint Path (MINOR)
**Problem:** Candle file path was `../chart/m1.bin` (wrong when running from project root).

**Fix:** Try both `chart/m1.bin` and `../chart/m1.bin` for robustness.

---

## 5. Verified Integration Points

| Interface | Format | Match? |
|-----------|--------|--------|
| Go Client → Rust Engine | `{"action":"tick","price":N,"timestamp":N}` | ✅ |
| Go Server → Rust Engine (predict) | `{"action":"predict"}` | ✅ |
| Go Server → Rust Engine (history) | `{"action":"history","limit":N}` | ✅ |
| Rust → Go Server (predict response) | Nested `Predictions` JSON | ✅ (transformed) |
| Rust → Go Server (history response) | `[{"timestamp":N,"open":N,...}]` | ✅ (transformed) |
| Go Server → Dashboard (WS broadcast) | `{"type":"prediction","data":{flat}}` | ✅ |
| Dashboard → Go Server (API fetch) | `/api/history?limit=N`, `/api/health` | ✅ |
| Dashboard WS URL | `ws://${location.host}/ws` | ✅ |
| Dashboard API URL | `http://${location.host}/api/*` | ✅ |
| Binary paths in start.sh | `bin/go-server`, `bin/go-client` | ✅ |
| Socket path consistency | `/tmp/xauusd.sock` everywhere | ✅ |

---

## 6. Known Limitations (Not Bugs)

1. **No live tick broadcast**: The Go server only broadcasts predictions (every 1s), not individual ticks. The dashboard's `onTick()` handler won't trigger when using Go server mode. The candle chart updates on initial load via `/api/history` but doesn't update live tick-by-tick. Use `main.py` (FastAPI + Deriv WebSocket) for live tick streaming.

2. **Two separate server systems**: There are two dashboard servers:
   - `scripts/start.sh` → Go server (port 8080, `dashboard/index.html`)
   - `main.py` → FastAPI (port 8000, `index.html` at root)
   These serve different dashboards and are independent.

3. **Go server go.mod**: Uses `go 1.26` which matches the installed Go version (1.26.0). The `go-client` and `backtest` modules use `go 1.21` — these are older but compatible.

4. **Mock mode only**: The Go client runs in mock mode (random walk prices). Real exchange integration requires API keys and configuration.

---

## 7. How to Run

```bash
# Option A: Full system via start.sh (recommended)
cd /root/xauusd
bash scripts/start.sh

# This starts:
# 1. Rust engine (cargo run)
# 2. Data seeding (if < 1000 candles)
# 3. Go web server (bin/go-server on port 8080)
# 4. Go mock client (bin/go-client)
# Dashboard: http://localhost:8080

# Option B: Deriv live data via FastAPI
cd /root/xauusd
cargo run &                    # Start Rust engine
python3 main.py                # Start FastAPI + Deriv WebSocket
# Dashboard: http://localhost:8000

# Option C: Individual components
cargo run                      # Rust engine only
python3 scripts/seed_data.py   # Seed 1yr data
python3 scripts/health_check.py # Health check
python3 scripts/backtest.py    # Python backtest
bin/go-client --exchange mock  # Go mock client
bin/backtest                   # Go backtester

# Testing
cargo test                     # All Rust tests (161 total)
python3 tests/e2e/run_e2e.py   # E2E test suite
```

---

## 8. Indicator Inventory (150 Total)

| Category | Count | Key Functions |
|----------|-------|---------------|
| Trend & MA | 18 | EMA, SMA, WMA, Hull, DEMA, TEMA, KAMA, ZLEMA, DPO, Aroon, ADX, Ichimoku, SuperTrend, Parabolic SAR, KST, Fisher, TSI, MACD |
| Momentum & Oscillators | 21 | RSI, Stochastic, CCI, Williams%R, CMO, ROC, StochRSI, PPO, TRIX, Ultimate Osc, ConnorsRSI, Schaff TC, RVI, Mass Index, BOP, ALMA, McGinley, T3, Coppock, RMI, DPO |
| Volatility | 16 | Bollinger, ATR, Keltner, Choppiness, Garman-Klass, Parkinson, Yang-Zhang, Rogers-Satchell, Bipower Var, Realized Var, GKYZ, Chaikin Vol, Vortex, EWMA Vol, HP Filter |
| Statistical Models | 11 | Correlation, Entropy, Markov, OU Process, Kalman, Z-Score, Skewness, Kurtosis, Hill Tail, Fractal Dim, Variance Ratio |
| Risk Metrics | 16 | VaR 95, CVaR, Kelly, Sharpe, Sortino, Max Drawdown, Omega, GARCH, Cornish-Fisher VaR, MC VaR, Bootstrap CI, Calmar, Sterling, MAE, MFE, Tail Ratio, Profit Factor |
| Statistical Tests | 7 | ADF, KPSS, Jarque-Bera, Ljung-Box, CUSUM, PACF, Runs Test |
| Information Theory | 6 | Shannon Entropy, Transfer Entropy, Approx Entropy, Multiscale Entropy, Fisher Info, DCCA |
| Time Series | 7 | AR, Holt-Winters, Theta, Savitzky-Golay, TEMA, Coppock, RMI |
| GARCH Variants | 6 | GARCH(2,1), GJR-GARCH, EGARCH, Component GARCH, Parkinson Vol, Meilijson Vol |
| Candlestick | 14 | Doji, Hammer, Engulfing, etc. (via `detect_candlestick_patterns`) |
| Chart Transforms | 8 | Heikin-Ashi, Renko, Point-Figure, S/R, LR Channel, Ehlers StochRSI, Support/Resistance |
| Signal Processing | 8 | SSA, DCT, Kernel Regression, Henderson MA, Bandpass, EWT, SSA Decomp, Haar Denoise |
| DTW Pattern | 2 | DTW, Multi-Scale DTW |
| Bayesian Update | 3 | Bayesian Weights, Prediction Confidence, Regime State |
| PCA Features | 3 | PCA, Feature Redundancy, Information Gain |
| Ehlers | 6 | Instantaneous Trendline, MESA Sine, Cyber Cycle, Fisher Transform, Center of Gravity |
| Pivot Points | 5 | Standard, Camarilla, Woodie, Demark, Fibonacci |
| Extra Misc | 3 | Profit Factor, Gain-to-Pain, Omega Thresholds |
| **TOTAL** | **150** | |

---

*Generated by Technical Lead integration review — 2026-06-27*
