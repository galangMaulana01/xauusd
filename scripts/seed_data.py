#!/usr/bin/env python3
"""Generate 1 year of realistic XAUUSD M1 candles and seed into Python engine."""
import socket
import json
import time
import random
import math

SOCKET_PATH = "/tmp/xauusd.sock"
CANDLES_PER_DAY = 1380  # ~23 hours of M1 candles
TRADING_DAYS = 260      # ~1 year
TOTAL_CANDLES = CANDLES_PER_DAY * TRADING_DAYS  # ~358,800

def send_request(sock, req):
    """Send JSON request to Python engine."""
    data = json.dumps(req) + "\n"
    sock.sendall(data.encode())
    # Read response
    resp = b""
    while True:
        chunk = sock.recv(8192)
        if not chunk:
            break
        resp += chunk
        if b"\n" in resp:
            break
    return resp.decode().strip()

def generate_xauusd_candles(n, base_price=3350.0):
    """Generate realistic XAUUSD M1 candles with trends, ranges, and volatility clusters."""
    candles = []
    price = base_price
    trend = 0.0  # drift
    vol = 0.5    # base volatility per minute
    
    # Start timestamp: 1 year ago
    now = int(time.time())
    start_ts = now - (n * 60)
    
    for i in range(n):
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
        
        open_price = price
        # Simulate intra-minute movement
        high_ext = abs(random.gauss(0, vol * 0.5))
        low_ext = abs(random.gauss(0, vol * 0.5))
        
        close_price = open_price + change
        high_price = max(open_price, close_price) + high_ext
        low_price = min(open_price, close_price) - low_ext
        
        # Ensure OHLC consistency
        high_price = max(high_price, open_price, close_price)
        low_price = min(low_price, open_price, close_price)
        
        candles.append({
            "timestamp": ts,
            "open": round(open_price, 2),
            "high": round(high_price, 2),
            "low": round(low_price, 2),
            "close": round(close_price, 2)
        })
        
        price = close_price
    
    return candles

def main():
    print(f"Generating {TOTAL_CANDLES} XAUUSD M1 candles (~1 year)...")
    candles = generate_xauusd_candles(TOTAL_CANDLES)
    print(f"Generated. Price range: {min(c['low'] for c in candles):.2f} - {max(c['high'] for c in candles):.2f}")
    
    # Connect to Python engine
    print(f"Connecting to Python engine at {SOCKET_PATH}...")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(SOCKET_PATH)
    sock.settimeout(30)
    
    # Seed in batches (socket buffer limit)
    BATCH_SIZE = 500
    total_batches = (len(candles) + BATCH_SIZE - 1) // BATCH_SIZE
    
    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(candles))
        batch = candles[start:end]
        
        resp = send_request(sock, {
            "action": "seed",
            "candles": batch
        })
        
        if batch_idx % 50 == 0:
            print(f"  Batch {batch_idx+1}/{total_batches} seeded ({end}/{len(candles)} candles)")
    
    print(f"Seeded {len(candles)} candles total.")
    
    # Test predict
    print("\nTesting prediction...")
    resp = send_request(sock, {"action": "predict"})
    try:
        pred = json.loads(resp)
        prob = pred.get("probability", {})
        print(f"  Direction: probability_up = {prob.get('probability_up', 'N/A')}")
        print(f"  Confidence: {prob.get('confidence', 'N/A')}")
        print(f"  Indicators scored: {len(prob.get('detail', []))}")
        print(f"  Extra indicators: {len(pred.get('extra', {}))}")
    except Exception:
        print(f"  Raw response: {resp[:200]}")
    
    # Get candle count
    print("\nChecking stored candles...")
    resp = send_request(sock, {"action": "history", "limit": 1})
    try:
        history = json.loads(resp)
        print(f"  Last candle: {history[-1] if history else 'none'}")
    except Exception:
        print(f"  Response: {resp[:100]}")
    
    sock.close()
    print("\nDone! Engine seeded with 1 year of data.")

if __name__ == "__main__":
    main()
