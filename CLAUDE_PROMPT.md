# Prompt for Claude AI — XAUUSD Trading Engine Full Audit & Fix

## Context

I have a Rust + Go + Python trading engine at `/root/xauusd/`. The project has been through multiple rounds of development and bug fixing, but the frontend dashboard still doesn't work properly. I need you to do a COMPLETE audit and fix everything.

## Architecture

```
Browser → Go Web Server (port 8080) → Rust Engine (Unix socket /tmp/xauusd.sock)
Python ML scripts (offline, separate)
```

- **Rust**: 152 indicator functions, scoring system, binary candle storage
- **Go**: HTTP server + WebSocket + API bridge to Rust engine
- **Python**: ML framework (backtesting, feature analysis, weight optimization)
- **Frontend**: Single HTML file with WebSocket real-time updates

## CRITICAL BUG: WebSocket Disconnects Immediately

The WebSocket connects then disconnects in <1ms. Server logs show:
```
[WS] Client connected from [::1]:56952
[WS] Client disconnected: [::1]:56952
```

**What I've already tried:**
1. Changed `wsReadFrame(conn)` to `wsReadFrame(rd)` where `rd = io.MultiReader(buf.Reader, conn)` — to handle buffered data after HTTP Hijack
2. Reduced broadcast from every 1s to every 6s
3. Changed broadcast payload from full prediction (~200KB) to lightweight summary (~2KB)
4. Added Eruda mobile debugger to HTML

**The issue persists.** Please:
1. Read `/root/xauusd/go-server/main.go` completely
2. Read `/root/xauusd/dashboard/index.html` completely
3. Find the ACTUAL root cause of the WebSocket disconnect
4. Fix it properly
5. Verify the fix compiles: `cd /root/xauusd/go-server && go build -o ../bin/go-server .`

## Other Issues to Check and Fix

### Go Server (`/root/xauusd/go-server/main.go`)
1. Is the WebSocket handshake RFC 6455 compliant?
2. Is `Hijack()` + `bufio.ReadWriter` handled correctly?
3. Is the `io.MultiReader` approach correct or does it cause issues?
4. Are there goroutine leaks?
5. Is the broadcast loop thread-safe?
6. Does the static file serving work for all dashboard files?
7. Is CORS handled correctly?

### Frontend (`/root/xauusd/dashboard/index.html`)
1. Does the WebSocket URL `ws://${location.host}/ws` work correctly?
2. Are all API fetch calls (`/api/predict`, `/api/history`, `/api/health`, `/api/ml`, `/api/status`) handled?
3. Does the candlestick chart render correctly with the data format?
4. Are indicator values displayed correctly (some return dicts, not numbers)?
5. Is the prediction gauge rendering correctly?
6. Are loading/error states shown properly?
7. Is the Eruda CDN loading? (might be blocked on mobile networks)

### Rust Engine (`/root/xauusd/src/`)
1. Does the engine return correct JSON format for all actions?
2. Are there any formula errors in the 152 indicators?
3. Is the scoring system calculating probabilities correctly?
4. Are there NaN/Inf issues that could corrupt JSON output?
5. Is the binary candle format correct?

### Python ML (`/root/xauusd/ml/`)
1. Do all scripts connect to the engine correctly?
2. Is the socket protocol consistent (JSON + newline)?
3. Are the ML algorithms mathematically correct?
4. Do the backtesting results make sense?

## How to Test

```bash
# Start everything
cd /root/xauusd && bash scripts/start.sh

# Or manually:
cd /root/xauusd && cargo run &                    # Terminal 1: Rust engine
cd /root/xauusd && ./bin/go-server --port 8080 &  # Terminal 2: Go server
cd /root/xauusd && python3 scripts/seed_data.py   # Seed 1 year data

# Test APIs
curl http://localhost:8080/api/status
curl http://localhost:8080/api/health
curl http://localhost:8080/api/predict | head -200
curl "http://localhost:8080/api/history?limit=3"

# Test WebSocket (install websocat first)
websocat ws://localhost:8080/ws

# Open dashboard
# Browser: http://localhost:8080
# Check Eruda console (gear icon bottom-right on mobile)
```

## Expected Output

After your fixes:
1. WebSocket stays connected (no immediate disconnect)
2. Dashboard shows real-time predictions
3. Candlestick chart renders with historical data
4. All indicator panels show data
5. Health panel shows all green
6. ML results panel shows data (if ml/results/*.json exists)
7. No JavaScript errors in console

## Files to Read and Fix

Priority order:
1. `/root/xauusd/go-server/main.go` — WebSocket handler (CRITICAL)
2. `/root/xauusd/dashboard/index.html` — Frontend (CRITICAL)
3. `/root/xauusd/src/main.rs` — Rust engine
4. `/root/xauusd/src/indicators/scoring.rs` — Scoring system
5. `/root/xauusd/src/indicators/*.rs` — All indicator files
6. `/root/xauusd/ml/*.py` — Python ML scripts

## Build Commands

```bash
# Rust
cd /root/xauusd && cargo build && cargo test --bin xauusd

# Go
cd /root/xauusd/go-server && go build -o ../bin/go-server . && go vet .

# Python
python3 -m py_compile ml/*.py scripts/*.py

# Go client + backtest
cd /root/xauusd/go-client && go build -o ../bin/go-client .
cd /root/xauusd/backtest && go build -o ../bin/backtest .
```

## Important Notes

- This runs on Termux/Android (aarch64-linux-android)
- Rust uses `.cargo/config.toml` with custom linker paths
- The engine uses Tokio async runtime
- Binary candle format: 24 bytes per candle (u64 timestamp + 4×f32 OHLC)
- Socket protocol: JSON terminated by newline (\n)
- History returns: array of candle objects directly (NOT wrapped in object)
- Predict returns: nested JSON with probability and extra fields
- The Go server transforms nested predict response to flat format for the dashboard

Please fix EVERYTHING and verify all builds pass. Report what you found and fixed.
