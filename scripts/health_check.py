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
GO_CLIENT = os.path.join(BASE, "go-client", "xauusd-client")
BACKTEST_BIN = os.path.join(BASE, "backtest", "backtest")
ML_DIR = os.path.join(BASE, "ml")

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


# ── Rust Engine ──────────────────────────────────────────────────────────────

def check_rust_engine():
    heading("Rust Engine")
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

    # Send a predict request (newline-delimited JSON)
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

    # Validate expected fields
    expected_fields = {"probability", "extra"}
    present = expected_fields & resp.keys()
    missing = expected_fields - resp.keys()
    if not missing:
        ok(f"All expected fields present ({', '.join(sorted(present))})")
    else:
        warn("Missing fields in response", ", ".join(sorted(missing)))

    # Count active indicators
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


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


# ── Data ─────────────────────────────────────────────────────────────────────

def check_data():
    heading("Market Data")
    if not os.path.exists(M1_BIN):
        fail("chart/m1.bin missing")
        return

    size = os.path.getsize(M1_BIN)
    ok(f"chart/m1.bin exists ({size} bytes)")

    CANDLE_SIZE = 24  # 8 bytes timestamp + 4×4 bytes OHLC
    if size >= CANDLE_SIZE:
        count = size // CANDLE_SIZE
        ok(f"{count} candles (size/CANDLE_SIZE={CANDLE_SIZE})")
    else:
        warn("File too small for a full candle")
        return

    # Check last candle timestamp
    try:
        with open(M1_BIN, "rb") as f:
            f.seek(size - CANDLE_SIZE)
            ts_bytes = f.read(8)
            ts = struct.unpack("<Q", ts_bytes)[0]  # u64 LE
        # If epoch-seconds style timestamp
        if ts > 1e12:
            ts = ts / 1000.0  # likely millis
        age_h = (time.time() - ts) / 3600.0
        if age_h < 1:
            ok(f"Last candle is recent ({age_h:.1f} min ago)")
        elif age_h < 24:
            ok(f"Last candle is {age_h:.1f} hours ago")
        else:
            warn(f"Last candle may be stale ({age_h / 24:.1f} days ago)")
    except Exception as e:
        warn("Could not read last candle timestamp", str(e))


# ── Go Binaries ──────────────────────────────────────────────────────────────

def check_go_binaries():
    heading("Go Binaries")
    if os.path.isfile(GO_CLIENT) and os.access(GO_CLIENT, os.X_OK):
        ok(f"go-client/xauusd-client present ({os.path.getsize(GO_CLIENT) / 1e6:.1f} MB)")
    else:
        fail("go-client/xauusd-client missing or not executable")

    if os.path.isfile(BACKTEST_BIN) and os.access(BACKTEST_BIN, os.X_OK):
        ok(f"backtest/backtest present ({os.path.getsize(BACKTEST_BIN) / 1e6:.1f} MB)")
    else:
        fail("backtest/backtest missing or not executable")


# ── Python ML ────────────────────────────────────────────────────────────────

def check_ml():
    heading("Python ML")
    if not os.path.isdir(ML_DIR):
        fail("ml/ directory missing")
        return
    ok("ml/ directory exists")

    expected_scripts = [
        "backtest_advanced.py",
        "ensemble_optimizer.py",
        "exchange_connector.py",
        "feature_analysis.py",
        "realtime_monitor.py",
        "run_all.py",
        "weight_optimizer.py",
    ]
    for s in expected_scripts:
        path = os.path.join(ML_DIR, s)
        if os.path.isfile(path):
            ok(f"ml/{s} present")
        else:
            fail(f"ml/{s} missing")

    # Check Python dependencies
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
    # Time a prediction
    if not os.path.exists(SOCK):
        warn("Skipping prediction latency — socket unavailable")
    else:
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(5.0)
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
            if elapsed < 0.1:
                ok(f"Prediction latency: {elapsed * 1000:.1f} ms (< 100 ms)")
            elif elapsed < 0.5:
                warn(f"Prediction latency: {elapsed * 1000:.1f} ms (target < 100 ms)")
            else:
                fail(f"Prediction latency: {elapsed * 1000:.1f} ms (way too slow)")
        except Exception as e:
            warn("Could not measure prediction latency", str(e))

    # Memory usage of engine process (search by socket owner)
    try:
        found = False
        for pid_dir in os.listdir("/proc"):
            if not pid_dir.isdigit():
                continue
            pid = int(pid_dir)
            try:
                cmdline_path = f"/proc/{pid}/cmdline"
                with open(cmdline_path, "rb") as f:
                    cmdline = f.read().decode().replace("\x00", " ").strip()
                if "xauusd" in cmdline.lower() and "health" not in cmdline.lower():
                    status_path = f"/proc/{pid}/status"
                    with open(status_path) as f:
                        for line in f:
                            if line.startswith("VmRSS:"):
                                rss_kb = int(line.split()[1])
                                rss_mb = rss_kb / 1024.0
                                if rss_mb < 500:
                                    ok(f"Engine RSS memory: {rss_mb:.1f} MB")
                                else:
                                    warn(f"Engine RSS memory: {rss_mb:.1f} MB (high)")
                                found = True
                                break
                    if found:
                        break
            except (PermissionError, FileNotFoundError, ValueError):
                continue
        if not found:
            warn("Could not locate engine process for memory check")
    except Exception as e:
        warn("Memory check failed", str(e))


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"{BOLD}{'=' * 50}{RESET}")
    print(f"{BOLD}  XAUUSD System Health Check{RESET}")
    print(f"{BOLD}{'=' * 50}{RESET}")

    check_rust_engine()
    check_data()
    check_go_binaries()
    check_ml()
    check_performance()

    # Summary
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
