#!/usr/bin/env python3
"""
Exchange Connector — fetch real XAUUSD market data from free APIs.

Data sources:
  mock    — generate synthetic data (for testing)
  binance — fetch BTCUSDT klines as proxy (no XAUUSD on Binance)
  yahoo   — fetch GC=F (gold futures) via Yahoo Finance chart API
  alpha   — fetch XAUUSD via Alpha Vantage (needs ALPHA_VANTAGE_KEY env var)

Usage:
  python3 exchange_connector.py --source mock --candles 358800
  python3 exchange_connector.py --source binance --pair BTCUSDT
  python3 exchange_connector.py --source yahoo --pair GC=F
  python3 exchange_connector.py --source alpha --pair XAUUSD

Output:
  /root/xauusd/chart/m1.bin        (binary: u64 ts + 4×f32 OHLC = 24 bytes/candle)
  /root/xauusd/chart/m1_export.json (human-readable JSON)
"""

import argparse
import json
import os
import random
import socket
import struct
import sys
import time
import urllib.error
import urllib.request

# ─── Constants ───────────────────────────────────────────────────────────────

CHART_DIR = "/root/xauusd/chart"
BIN_PATH = os.path.join(CHART_DIR, "m1.bin")
JSON_PATH = os.path.join(CHART_DIR, "m1_export.json")
SOCKET_PATH = "/tmp/xauusd.sock"
SEED_BATCH_SIZE = 500

# ─── Binary format helpers ───────────────────────────────────────────────────

CANDLE_STRUCT = struct.Struct("<Qffff")  # u64 timestamp + 4x f32 OHLC


def save_bin(candles: list, path: str = BIN_PATH) -> None:
    """Write candles to binary file (24 bytes each)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        for c in candles:
            f.write(CANDLE_STRUCT.pack(
                int(c["timestamp"]),
                float(c["open"]),
                float(c["high"]),
                float(c["low"]),
                float(c["close"]),
            ))


def save_json(candles: list, path: str = JSON_PATH) -> None:
    """Write candles to JSON for inspection."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(candles, f, indent=2)


# ─── HTTP helpers ────────────────────────────────────────────────────────────

def http_get_json(url: str, headers: dict | None = None, retries: int = 3, timeout: int = 30) -> dict:
    """Fetch JSON from URL with retries. Uses only stdlib urllib."""
    hdrs = {"User-Agent": "XauUsdBot/1.0"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            last_err = e
            wait = 2 ** attempt
            print(f"  [retry {attempt+1}/{retries}] {e} — waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {retries} retries: {last_err}")


def http_get_bytes(url: str, retries: int = 3, timeout: int = 30) -> bytes:
    """Fetch raw bytes from URL with retries."""
    req = urllib.request.Request(url, headers={"User-Agent": "XauUsdBot/1.0"})
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            last_err = e
            wait = 2 ** attempt
            print(f"  [retry {attempt+1}/{retries}] {e} — waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {retries} retries: {last_err}")


# ─── Data Sources ────────────────────────────────────────────────────────────

def fetch_mock(candles: int = 358800, pair: str = "XAUUSD") -> list:
    """Generate synthetic XAUUSD M1 candles with realistic dynamics."""
    print(f"Generating {candles} synthetic M1 candles for {pair}...")
    base_price = 3350.0 if "XAUUSD" in pair.upper() or "GC" in pair.upper() else 65000.0
    result = []
    price = base_price
    trend = 0.0
    vol = 0.5
    now = int(time.time())
    start_ts = now - (candles * 60)

    for i in range(candles):
        ts = start_ts + (i * 60)
        # Regime changes every ~500-2000 candles
        if i % random.randint(500, 2000) == 0:
            trend = random.uniform(-0.002, 0.002)
            vol = random.uniform(0.3, 1.2)
        # Volatility clustering (GARCH-like)
        vol = 0.95 * vol + 0.05 * abs(random.gauss(0, 0.5))
        vol = max(0.1, min(vol, 3.0))
        # Generate OHLC
        change = random.gauss(trend, vol)
        o = price
        high_ext = abs(random.gauss(0, vol * 0.5))
        low_ext = abs(random.gauss(0, vol * 0.5))
        c = o + change
        h = max(o, c) + high_ext
        l = min(o, c) - low_ext
        h = max(h, o, c)
        l = min(l, o, c)
        result.append({
            "timestamp": ts,
            "open": round(o, 2),
            "high": round(h, 2),
            "low": round(l, 2),
            "close": round(c, 2),
        })
        price = c
    return result


def fetch_binance(pair: str = "BTCUSDT", interval: str = "1m", limit: int = 1000) -> list:
    """
    Fetch klines from Binance public API.
    Binance doesn't offer XAUUSD, so BTCUSDT is a proxy for testing.
    Max 1000 candles per request; we paginate to fill ~1 year of M1 data.
    """
    print(f"Fetching {pair} {interval} candles from Binance...")
    result = []
    end_time = int(time.time() * 1000)  # ms
    # ~1 year of M1 = ~358,800 candles; Binance allows max 1500 per request
    # We fetch in pages of 1000 going backwards
    target = 358800
    fetched = 0
    page = 0

    while fetched < target:
        url = (
            f"https://api.binance.com/api/v3/klines"
            f"?symbol={pair}&interval={interval}&limit={limit}&endTime={end_time}"
        )
        try:
            data = http_get_json(url, timeout=15)
        except Exception as e:
            print(f"  Binance fetch error at page {page}: {e}")
            break
        if not data:
            break

        batch = []
        for k in data:
            # kline format: [open_time, open, high, low, close, ...]
            batch.append({
                "timestamp": int(k[0]) // 1000,  # ms -> seconds
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
            })
        if not batch:
            break

        # Prepend since we're going backwards in time
        result = batch + result
        fetched += len(batch)
        end_time = int(data[0][0]) - 1  # before the earliest candle in this batch
        page += 1
        print(f"  Page {page}: fetched {len(batch)} candles (total {fetched})")

        if len(data) < limit:
            break  # no more historical data

        # Rate limiting — Binance allows 1200 req/min
        time.sleep(0.15)

    # Sort by timestamp ascending
    result.sort(key=lambda c: c["timestamp"])
    return result


def fetch_yahoo(pair: str = "GC=F", interval: str = "1m", range_days: int = 7) -> list:
    """
    Fetch gold futures data from Yahoo Finance chart API.
    Yahoo's free API: /v8/finance/chart/{symbol}
    Note: Yahoo limits 1m data to 7 days, 5m to 60 days, 1d to years.
    We fetch the maximum available at the finest granularity.
    """
    # For 1m data Yahoo only serves ~7 days; for longer, we use 5m
    if range_days > 7:
        interval = "5m"
        period2 = int(time.time())
        period1 = period2 - (range_days * 86400)
    else:
        period2 = int(time.time())
        period1 = period2 - (range_days * 86400)

    print(f"Fetching {pair} {interval} candles from Yahoo Finance ({range_days}d)...")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{pair}"
        f"?period1={period1}&period2={period2}&interval={interval}"
        f"&includePrePost=false"
    )

    try:
        data = http_get_json(url, timeout=30)
    except Exception as e:
        print(f"  Yahoo fetch error: {e}")
        return []

    chart = data.get("chart", {}).get("result", [])
    if not chart:
        print("  No data returned from Yahoo")
        return []

    timestamps = chart[0].get("timestamp", [])
    quotes = chart[0].get("indicators", {}).get("quote", [{}])[0]
    opens = quotes.get("open", [])
    highs = quotes.get("high", [])
    lows = quotes.get("low", [])
    closes = quotes.get("close", [])

    result = []
    for i in range(len(timestamps)):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        if o is None or h is None or l is None or c is None:
            continue
        result.append({
            "timestamp": int(timestamps[i]),
            "open": round(float(o), 2),
            "high": round(float(h), 2),
            "low": round(float(l), 2),
            "close": round(float(c), 2),
        })

    print(f"  Got {len(result)} valid candles from Yahoo")
    return result


def fetch_alpha_vantage(pair: str = "XAUUSD", interval: str = "1min") -> list:
    """
    Fetch XAUUSD intraday data from Alpha Vantage free API.
    Requires ALPHA_VANTAGE_KEY environment variable.
    Free tier: 25 req/day, max 1 month of 1-min data per call.
    """
    api_key = os.environ.get("ALPHA_VANTAGE_KEY", "")
    if not api_key:
        print("  ERROR: Set ALPHA_VANTAGE_KEY environment variable")
        return []

    # Map pair to Alpha Vantage function
    # For forex: function=FX_INTRADAY, from_symbol=XAU, to_symbol=USD
    from_sym = pair[:3] if len(pair) >= 6 else "XAU"
    to_sym = pair[3:6] if len(pair) >= 6 else "USD"

    print(f"Fetching {from_sym}/{to_sym} {interval} from Alpha Vantage...")
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=FX_INTRADAY&from_symbol={from_sym}&to_symbol={to_sym}"
        f"&interval={interval}&outputsize=full&apikey={api_key}"
    )

    try:
        data = http_get_json(url, timeout=30)
    except Exception as e:
        print(f"  Alpha Vantage fetch error: {e}")
        return []

    # Find the time series key
    ts_key = None
    for key in data:
        if "Time Series" in key:
            ts_key = key
            break

    if not ts_key:
        err = data.get("Note", data.get("Error Message", "Unknown response"))
        print(f"  Alpha Vantage: {err}")
        return []

    ts_data = data[ts_key]
    result = []
    for time_str, vals in ts_data.items():
        # Parse "2025-06-27 14:30:00" format
        try:
            import calendar
            from datetime import datetime
            dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
            ts = int(calendar.timegm(dt.timetuple()))
        except (ValueError, ImportError):
            continue

        result.append({
            "timestamp": ts,
            "open": round(float(vals.get("1. open", 0)), 2),
            "high": round(float(vals.get("2. high", 0)), 2),
            "low": round(float(vals.get("3. low", 0)), 2),
            "close": round(float(vals.get("4. close", 0)), 2),
        })

    # Sort by timestamp
    result.sort(key=lambda c: c["timestamp"])
    print(f"  Got {len(result)} candles from Alpha Vantage")
    return result


# ─── Engine seeding ──────────────────────────────────────────────────────────

def seed_engine(candles: list) -> bool:
    """Seed candles into the Python engine via Unix socket."""
    if not os.path.exists(SOCKET_PATH):
        print(f"  Engine socket not found at {SOCKET_PATH} — skipping seeding")
        return False

    print(f"Seeding {len(candles)} candles into engine at {SOCKET_PATH}...")
    total_batches = (len(candles) + SEED_BATCH_SIZE - 1) // SEED_BATCH_SIZE

    for batch_idx in range(total_batches):
        start = batch_idx * SEED_BATCH_SIZE
        end = min(start + SEED_BATCH_SIZE, len(candles))
        batch = candles[start:end]

        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(30)
            sock.connect(SOCKET_PATH)
            msg = json.dumps({"action": "seed", "candles": batch}) + "\n"
            sock.sendall(msg.encode())
            sock.shutdown(socket.SHUT_WR)
            resp = b""
            while True:
                chunk = sock.recv(8192)
                if not chunk:
                    break
                resp += chunk
            sock.close()
        except Exception as e:
            print(f"  Seed error at batch {batch_idx+1}: {e}")
            return False

        if batch_idx % 50 == 0 or batch_idx == total_batches - 1:
            print(f"  Batch {batch_idx+1}/{total_batches} seeded ({end}/{len(candles)})")

    print(f"  Successfully seeded {len(candles)} candles.")
    return True


# ─── Summary ─────────────────────────────────────────────────────────────────

def print_summary(candles: list, source: str) -> None:
    """Print summary statistics for fetched candles."""
    if not candles:
        print("No candles to summarize.")
        return

    low = min(c["low"] for c in candles)
    high = max(c["high"] for c in candles)
    first_ts = candles[0]["timestamp"]
    last_ts = candles[-1]["timestamp"]
    first_date = time.strftime("%Y-%m-%d %H:%M", time.localtime(first_ts))
    last_date = time.strftime("%Y-%m-%d %H:%M", time.localtime(last_ts))

    print("\n" + "=" * 60)
    print(f"  Source:       {source}")
    print(f"  Candles:      {len(candles):,}")
    print(f"  Price range:  {low:.2f} — {high:.2f}")
    print(f"  Date range:   {first_date} → {last_date}")
    print(f"  Binary size:  {len(candles) * CANDLE_STRUCT.size:,} bytes")
    print("=" * 60)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fetch market data from free APIs")
    parser.add_argument("--source", choices=["mock", "binance", "yahoo", "alpha"],
                        default="mock", help="Data source (default: mock)")
    parser.add_argument("--pair", default=None,
                        help="Trading pair (default depends on source)")
    parser.add_argument("--candles", type=int, default=None,
                        help="Number of candles (mock mode only, default 358800)")
    parser.add_argument("--no-seed", action="store_true",
                        help="Skip seeding into Python engine")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving to disk")
    args = parser.parse_args()

    # Default pairs per source
    default_pairs = {
        "mock": "XAUUSD",
        "binance": "BTCUSDT",
        "yahoo": "GC=F",
        "alpha": "XAUUSD",
    }
    pair = args.pair or default_pairs[args.source]
    candle_count = args.candles or 358800

    # Fetch
    print(f"Source: {args.source} | Pair: {pair}")
    print("-" * 60)

    if args.source == "mock":
        candles = fetch_mock(candles=candle_count, pair=pair)
    elif args.source == "binance":
        candles = fetch_binance(pair=pair)
    elif args.source == "yahoo":
        candles = fetch_yahoo(pair=pair)
    elif args.source == "alpha":
        candles = fetch_alpha_vantage(pair=pair)
    else:
        print(f"Unknown source: {args.source}")
        sys.exit(1)

    if not candles:
        print("ERROR: No candles fetched!")
        sys.exit(1)

    # Save
    if not args.no_save:
        print(f"\nSaving {len(candles)} candles...")
        save_bin(candles)
        save_json(candles)
        print(f"  Binary: {BIN_PATH}")
        print(f"  JSON:   {JSON_PATH}")

    # Seed engine
    if not args.no_seed:
        print()
        seed_engine(candles)

    # Summary
    print_summary(candles, f"{args.source}/{pair}")


if __name__ == "__main__":
    main()
