# XAUUSD Trading Engine — Changelog

All notable changes to the XAUUSD project are documented in this file.

---

## Phase 5: Dashboard + Formula Verification (2026-06-27)

### Formula Verification
- Verified all 152 indicator formulas against Wikipedia references
- Fixed 8 mathematical bugs during verification:
  1. **EMA smoothing** — corrected alpha calculation
  2. **MACD signal line** — fixed EMA period
  3. **Bollinger Bands** — corrected standard deviation multiplier
  4. **Stochastic %K** — fixed lookback period handling
  5. **ADX** — corrected directional movement calculation
  6. **GARCH(1,1)** — fixed conditional variance update
  7. **Hurst exponent** — corrected R/S analysis
  8. **CUSUM** — fixed cumulative sum normalization
- All 113 unit tests pass with zero warnings

### Dashboard
- Added FastAPI live server (`main.py`) with Deriv WebSocket bridge
- Added web dashboard (`index.html`) for real-time monitoring
- Real-time terminal dashboard (`ml/realtime_monitor.py`) with ANSI colors

### Bug Fixes
- Fixed volatility indicator edge cases (empty window handling)
- Fixed candlestick pattern detection off-by-one errors
- Fixed DTW distance matrix initialization
- Fixed Bayesian weight normalization edge case

---

## Phase 4: Python ML Framework (2026-06-27)

### ML Research Tools
- `ml/feature_analysis.py` — Indicator correlation matrix & predictive power ranking
- `ml/weight_optimizer.py` — Optimal ensemble weights via RandomForest & LogisticRegression (scikit-learn)
- `ml/backtest_advanced.py` — Walk-forward backtesting with rolling 5000/500 train/test windows
- `ml/realtime_monitor.py` — Live terminal dashboard (ANSI colors)
- `ml/run_all.py` — Master runner script (orchestrates all analyses)
- `ml/walk_forward.py` — Extended walk-forward validation framework
- `ml/ensemble_optimizer.py` — Advanced ensemble optimization with cross-validation
- `ml/exchange_connector.py` — Exchange API connector for live data

### End-to-End Test Suite
- `tests/e2e/run_e2e.py` — 7-category test suite:
  1. Socket connectivity
  2. Candle seeding
  3. Prediction schema validation
  4. Indicator presence (stoch_rsi, yang_zhang, jarque_bera, etc.)
  5. Value range checks
  6. Consistency over multiple predictions
  7. History retrieval
- Quick mode: `--quick` flag (~5s vs ~70s full)

### Data Scripts
- `scripts/seed_data.py` — Generate & seed 1 year of synthetic XAUUSD M1 data (358,800 candles)
- `scripts/backtest.py` — Python backtest runner
- `scripts/health_check.py` — System health verification

### Dependencies
- numpy, pandas, scikit-learn (for ML scripts)

---

## Phase 3: Go API Layer + Backtester (2026-06-27)

### Go WebSocket Client (`go-client/`)
- WebSocket + REST client for exchange data
- Data normalization (exchange format → Candle struct)
- JSON protocol over Unix socket (`/tmp/xauusd.sock`)
- Mock mode (random walk prices) — real exchange TBD
- Configuration via `go-client/config.json`
- Compiled binary: `go-client/xauusd-client`

### Go Backtester (`backtest/`)
- Prediction accuracy testing framework
- Historical data replay
- Accuracy metrics (hit rate, precision, recall)
- Compiled binary: `backtest/backtest`
- Alternate binary: `backtest/xauusd-backtest`

---

## Phase 2: Enhanced Intelligence (2026-06-27)

### DTW Pattern Matching
- `dtw.rs` — Dynamic Time Warping for template-based pattern recognition
- `compute_dtw()` — Single-scale DTW matching
- `compute_multi_scale_dtw()` — Multi-timeframe DTW analysis

### Bayesian Adaptive Learning
- `bayesian_update.rs` — Adaptive ensemble weight updating
- `compute_bayesian_weights()` — Posterior weight estimation
- `compute_prediction_confidence()` — Bayesian confidence scoring
- `compute_regime_state()` — Market regime classification (trending/ranging/volatile)

### PCA Feature Selection
- `pca_features.rs` — Dimensionality reduction via SVD
- `compute_pca()` — Principal component analysis
- `compute_feature_redundancy()` — Redundant indicator detection
- `compute_information_gain()` — Feature importance ranking

### Other Enhancements
- Hot window expanded to 1,000 candles
- Regime-conditional parameters — context-aware scoring
- M1-only focus (removed M15 timeframe)
- `volatility_new.rs` — Advanced volatility estimators (Yang-Zhang, Rogers-Satchell, bipower variation)

---

## Phase 1: Core Engine (2026-06-27)

### Rust Core Engine
- 152 indicator functions across 22 source files
- All formulas sourced from Wikipedia
- Unix socket server on `/tmp/xauusd.sock`
- JSON protocol for request/response
- Binary M1 candle storage (`chart/m1.bin`)

### Indicator Categories (152 functions total)

| Category | Count | File(s) |
|----------|-------|---------|
| Trend & Moving Averages | 17 | `trend.rs` |
| Momentum & Oscillators | 8 | `momentum.rs` |
| Volatility | 9 | `volatility.rs` |
| Statistical Models | 11 | `statistical.rs` |
| Analysis Tools | 7 | `analysis.rs` |
| Trend/Momentum New | 13 | `trend_momentum_new.rs` |
| Risk Metrics | 16 | `risk_advanced.rs` |
| Risk Advanced 2 | 8 | `risk_advanced2.rs` |
| Statistical Tests | 7 | `statistical_tests.rs` |
| Information Theory | 6 | `information_theory.rs` |
| Time Series Models | 7 | `timeseries_models.rs` |
| GARCH Variants | 6 | `garch_variants.rs` |
| Candlestick Patterns | 1 (14 patterns) | `candlestick_patterns.rs` |
| Chart Transforms | 6 | `chart_transforms.rs` |
| Pivot Points & Ehlers | 9 | `pivots_ehlers.rs` |
| Signal Processing | 6 | `signal_processing.rs` |
| DTW Pattern Matching | 2 | `dtw.rs` |
| Bayesian Update | 3 | `bayesian_update.rs` |
| PCA Feature Selection | 3 | `pca_features.rs` |
| Volatility New | 5 | `volatility_new.rs` |
| Scoring System | 2 | `scoring.rs` |

### Scoring & Prediction System
- Weighted ensemble voting across all indicator categories
- Output: direction, probability, confidence, entry/SL/TP levels
- 72+ extra indicators in prediction response

### Unit Tests
- 113 tests passing
- 0 errors, 0 warnings
- Coverage: All indicator categories

### Data
- M1 binary candle format (24 bytes per candle: 8 u64 timestamp + 4×f32 OHLC)
- Seed script generates 358,800 candles (~1 year of data)
- Price range: ~$3,300–$3,800 (synthetic XAUUSD)

---

## Initial Commit (2026-06-24)

- Project scaffolding
- Basic Cargo.toml and Rust project structure
- Initial indicator implementations
- Unix socket server prototype
