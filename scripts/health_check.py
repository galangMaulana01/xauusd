#!/usr/bin/env python3
"""XAUUSD System Health Check — verifies all components are operational."""

import json
import os
import socket
import struct
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOCK = "/tmp/xauusd.sock"
M1_BIN = os.path.join(BASE, "chart", "m1.bin")
ML_DIR = os.path.join(BASE, "ml")
ENGINE_DIR = os.path.join(BASE, "engine")

# ANSI colors
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

PASS = 0
FAIL = 0
WARN = 0


def ok(msg):
    global PASS
    PASS += 1
    print(f"  {GREEN}✓{RESET} {msg}")


def fail(msg, detail=""):
    global FAIL
    FAIL += 1
    extra = f" — {detail}" if detail else ""
    print(f"  {RED}✗{RESET} {msg}{extra}")


def warn(msg, detail=""):
    global WARN
    WARN += 1
    extra = f" — {detail}" if detail else ""
    print(f"  {YELLOW}⚠{RESET} {msg}{extra}")


def heading(title):
    print(f"\n{BOLD}{CYAN}[ {title} ]{RESET}")


# ── Engine ────────────────────────────────────────────────────────────────────

def check_engine():
    heading("Python Engine")
    if not os.path.exists(SOCK):
        fail("Socket missing", SOCK)
        return None

    ok(f"Socket present ({SOCK})")
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect(SOCK)
        ok("Socket connection succeeded")
    except Exception as e:
        fail("Socket connect failed", str(e))
        return None

    request = json.dumps({"action": "predict"}) + "\n"
    try:
        sock.sendall(request.encode())
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks).decode().strip()
        if not raw:
            fail("Empty response from engine")
            sock.close()
            return None
        resp = json.loads(raw)
        ok("Predict request succeeded")
    except Exception as e:
        fail("Predict request failed", str(e))
        sock.close()
        return None

    expected_fields = {"probability", "extra"}
    present = expected_fields & resp.keys()
    missing = expected_fields - resp.keys()
    if not missing:
        ok(f"All expected fields present ({', '.join(sorted(present))})")
    else:
        warn("Missing fields in response", ", ".join(sorted(missing)))

    prob_data = resp.get("probability", {})
    detail = prob_data.get("detail", []) if isinstance(prob_data, dict) else []
    extra = resp.get("extra", {})
    if isinstance(detail, list):
        ok(f"{len(detail)} scoring indicators active")
    if isinstance(extra, dict):
        active = sum(1 for v in extra.values() if v is not None)
        ok(f"{active} extra indicators active")

    sock.close()
    return resp


# ── Data ─────────────────────────────────────────────────────────────────────

def check_data():
    heading("Market Data")
    if not os.path.exists(M1_BIN):
        fail("chart/m1.bin missing")
        return

    size = os.path.getsize(M1_BIN)
    ok(f"chart/m1.bin exists ({size} bytes)")

    CANDLE_SIZE = 24
    if size >= CANDLE_SIZE:
        count = size // CANDLE_SIZE
        ok(f"{count} candles (size/CANDLE_SIZE={CANDLE_SIZE})")
    else:
        warn("File too small for a full candle")
        return

    try:
        with open(M1_BIN, "rb") as f:
            f.seek(size - CANDLE_SIZE)
            ts_bytes = f.read(8)
            ts = struct.unpack("<Q", ts_bytes)[0]
        if ts > 1e12:
            ts = ts / 1000.0
        age_h = (time.time() - ts) / 3600.0
        if age_h < 1:
            ok(f"Last candle is recent ({age_h:.1f} min ago)")
        elif age_h < 24:
            ok(f"Last candle is {age_h:.1f} hours ago")
        else:
            warn(f"Last candle may be stale ({age_h / 24:.1f} days ago)")
    except Exception as e:
        warn("Could not read last candle timestamp", str(e))


# ── Python Engine Modules ────────────────────────────────────────────────────

def check_engine_modules():
    heading("Python Engine Modules")
    if not os.path.isdir(ENGINE_DIR):
        fail("engine/ directory missing")
        return
    ok("engine/ directory exists")

    expected = [
        "__init__.py", "candle.py", "math_utils.py", "state.py",
        "server.py", "scoring.py", "unified_server.py",
    ]
    for f in expected:
        path = os.path.join(ENGINE_DIR, f)
        if os.path.isfile(path):
            ok(f"engine/{f} present")
        else:
            fail(f"engine/{f} missing")

    indicators_dir = os.path.join(ENGINE_DIR, "indicators")
    if os.path.isdir(indicators_dir):
        py_files = [f for f in os.listdir(indicators_dir) if f.endswith(".py") and f != "__init__.py"]
        ok(f"{len(py_files)} indicator modules present")
    else:
        fail("engine/indicators/ directory missing")


# ── Python ML ────────────────────────────────────────────────────────────────

def check_ml():
    heading("Python ML")
    if not os.path.isdir(ML_DIR):
        fail("ml/ directory missing")
        return
    ok("ml/ directory exists")

    expected_scripts = [
        "backtest_advanced.py", "ensemble_optimizer.py", "exchange_connector.py",
        "feature_analysis.py", "realtime_monitor.py", "run_all.py", "weight_optimizer.py",
    ]
    for s in expected_scripts:
        path = os.path.join(ML_DIR, s)
        if os.path.isfile(path):
            ok(f"ml/{s} present")
        else:
            fail(f"ml/{s} missing")

    deps = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn"}
    for mod, pkg in deps.items():
        try:
            __import__(mod)
            ok(f"{pkg} installed")
        except ImportError:
            fail(f"{pkg} not installed")


# ── Performance ──────────────────────────────────────────────────────────────

def check_performance():
    heading("Performance")
    if not os.path.exists(SOCK):
        warn("Skipping prediction latency — socket unavailable")
    else:
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(30.0)
            sock.connect(SOCK)
            request = json.dumps({"action": "predict"}) + "\n"
            t0 = time.monotonic()
            sock.sendall(request.encode())
            sock.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
            elapsed = time.monotonic() - t0
            sock.close()
            if elapsed < 1.0:
                ok(f"Prediction latency: {elapsed * 1000:.0f} ms")
            elif elapsed < 10.0:
                warn(f"Prediction latency: {elapsed * 1000:.0f} ms (slow)")
            else:
                fail(f"Prediction latency: {elapsed * 1000:.0f} ms (too slow)")
        except Exception as e:
            warn("Could not measure prediction latency", str(e))


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"{BOLD}{'=' * 50}{RESET}")
    print(f"{BOLD}  XAUUSD System Health Check (Python){RESET}")
    print(f"{BOLD}{'=' * 50}{RESET}")

    check_engine()
    check_data()
    check_engine_modules()
    check_ml()
    check_performance()

    print(f"\n{BOLD}{'=' * 50}{RESET}")
    total = PASS + FAIL + WARN
    status_parts = []
    status_parts.append(f"{GREEN}{PASS} passed{RESET}")
    if WARN:
        status_parts.append(f"{YELLOW}{WARN} warnings{RESET}")
    if FAIL:
        status_parts.append(f"{RED}{FAIL} failed{RESET}")
    print(f"  Results: {', '.join(status_parts)}  ({total} checks)")

    if FAIL == 0:
        print(f"\n  {GREEN}{BOLD}OVERALL: SYSTEM HEALTHY{RESET}")
    else:
        print(f"\n  {RED}{BOLD}OVERALL: SYSTEM DEGRADED ({FAIL} failures){RESET}")
    print(f"{BOLD}{'=' * 50}{RESET}")
    return FAIL


if __name__ == "__main__":
    sys.exit(main())
