#!/usr/bin/env python3
"""Real-time XAUUSD trading monitor for the Rust prediction engine.

Connects to the Python engine via Unix socket and displays a live dashboard
with predictions, signals, regime state, and risk metrics.

Usage: python3 realtime_monitor.py [--socket PATH] [--interval SECONDS]
"""

import json
import os
import signal
import socket
import sys
import time
from collections import deque
from datetime import datetime, timezone

# ── ANSI color codes ──────────────────────────────────────────────────────
class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN    = "\033[36m"
    WHITE   = "\033[37m"
    BG_RED  = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"

# ── Configuration defaults ────────────────────────────────────────────────
DEFAULT_SOCKET   = "/tmp/xauusd.sock"
DEFAULT_INTERVAL = 6        # seconds, matches engine cache TTL
HISTORY_MAX      = 100      # keep last N predictions

# ── Globals ───────────────────────────────────────────────────────────────
running = True
history = deque(maxlen=HISTORY_MAX)
prev_regime = None
prediction_seq = 0


def signal_handler(sig, frame):
    global running
    running = False
    print(f"\n{C.YELLOW}⏹  Shutting down monitor...{C.RESET}")


signal.signal(signal.SIGINT,  signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ── Socket communication ──────────────────────────────────────────────────
def request_prediction(socket_path: str) -> dict | None:
    """Send a predict request to the Python engine and return parsed JSON."""
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect(socket_path)
        sock.sendall(b"{\"action\": \"predict\"}\n")

        chunks = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
        sock.close()

        raw = b"".join(chunks).strip()
        if not raw:
            return None
        return json.loads(raw)
    except (ConnectionRefusedError, FileNotFoundError, OSError) as exc:
        return {"error": str(exc)}
    except json.JSONDecodeError as exc:
        return {"error": f"JSON decode: {exc}"}


# ── Formatting helpers ────────────────────────────────────────────────────
def color_prob(p: float) -> str:
    """Return colored probability string."""
    if p >= 0.8:
        return f"{C.GREEN}{C.BOLD}{p:>6.1%}{C.RESET}"
    elif p >= 0.6:
        return f"{C.GREEN}{p:>6.1%}{C.RESET}"
    elif p <= 0.2:
        return f"{C.RED}{C.BOLD}{p:>6.1%}{C.RESET}"
    elif p <= 0.4:
        return f"{C.RED}{p:>6.1%}{C.RESET}"
    else:
        return f"{C.YELLOW}{p:>6.1%}{C.RESET}"


def color_signal(name: str, score) -> str:
    """Return colored signal line."""
    if isinstance(score, dict):
        # Extract a summary from dict
        sig = score.get("signal", "")
        val = None
        for key in ["score", "value", "trend_value", "probability_up", "k", "uo", "trix", "entropy", "volatility"]:
            if key in score and isinstance(score[key], (int, float)):
                val = score[key]
                break
        if val is None:
            val = 0.0
        summary = f"{sig}" if sig else ""
        if val > 0:
            c = C.GREEN
            arrow = "▲"
        elif val < 0:
            c = C.RED
            arrow = "▼"
        else:
            c = C.DIM
            arrow = "─"
        return f"  {c}{arrow} {name:<25s} {val:>8.4f}  {summary}{C.RESET}"

    if isinstance(score, (int, float)):
        if score > 0:
            c = C.GREEN
            arrow = "▲"
        elif score < 0:
            c = C.RED
            arrow = "▼"
        else:
            c = C.DIM
            arrow = "─"
        return f"  {c}{arrow} {name:<25s} {score:>8.4f}{C.RESET}"
    
    return f"  {C.DIM}─ {name:<25s} {str(score):>8s}{C.RESET}"


def confidence_bar(level: float) -> str:
    """Render a small confidence bar."""
    filled = int(level * 20)
    bar = "█" * filled + "░" * (20 - filled)
    if level >= 0.75:
        c = C.GREEN
    elif level >= 0.5:
        c = C.YELLOW
    else:
        c = C.RED
    return f"{c}{bar}{C.RESET} {level:>5.1%}"


def trend_arrow(history: deque) -> str:
    """Show trend of recent probability-up values."""
    if len(history) < 3:
        return f"{C.DIM}── collecting data ──{C.RESET}"
    recent = [h["prob_up"] for h in list(history)[-10:]]
    slope = recent[-1] - recent[0]
    if slope > 0.05:
        return f"{C.GREEN}▲▲ trending BULLISH ({slope:+.1%}){C.RESET}"
    elif slope < -0.05:
        return f"{C.RED}▼▼ trending BEARISH ({slope:+.1%}){C.RESET}"
    else:
        return f"{C.YELLOW}─  STABLE ({slope:+.1%}){C.RESET}"


def bar_pct(label: str, value: float, width: int = 30) -> str:
    filled = int(value * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"  {label:<12s} [{bar}] {value:.2%}"


# ── Dashboard rendering ──────────────────────────────────────────────────
def render_dashboard(pred: dict, timestamp: str):
    global prev_regime, prediction_seq
    prediction_seq += 1

    # Extract fields (engine nests probability data under "probability" key)
    prob_data   = pred.get("probability", {})
    prob_up_raw = prob_data.get("probability_up", 50.0)
    prob_up     = prob_up_raw / 100.0 if prob_up_raw > 1 else prob_up_raw
    prob_down   = 1.0 - prob_up
    confidence  = prob_data.get("confidence", "low")
    extra       = pred.get("extra", {})
    signals     = pred.get("signals", extra)
    if not isinstance(signals, dict):
        signals = extra if isinstance(extra, dict) else {}
    regime_data = extra.get("regime_state", {})
    regime      = regime_data.get("regime_type", "unknown") if isinstance(regime_data, dict) else "unknown"
    risk_var    = extra.get("var_95", {})
    var_95      = risk_var.get("var_95", 0.0) if isinstance(risk_var, dict) else 0.0
    risk_kelly  = extra.get("kelly", {})
    kelly       = risk_kelly.get("kelly_fraction", 0.0) if isinstance(risk_kelly, dict) else 0.0

    # Store in history
    entry = {
        "time": timestamp,
        "prob_up": prob_up,
        "confidence": confidence,
        "regime": regime,
    }
    history.append(entry)

    # Sort signals by absolute score (handle dict values)
    def safe_abs_score(kv):
        v = kv[1]
        if isinstance(v, dict):
            # Try common score fields
            for key in ["score", "value", "trend_value", "signal_score"]:
                if key in v and isinstance(v[key], (int, float)):
                    return abs(v[key])
            return 0.0
        if isinstance(v, (int, float)):
            return abs(v)
        return 0.0

    sorted_sigs = sorted(signals.items(), key=safe_abs_score, reverse=True)
    top5 = sorted_sigs[:5]

    # ── Alerts ────────────────────────────────────────────────────────────
    alerts = []
    if prob_up > 0.80:
        alerts.append(f"{C.BG_GREEN}{C.BOLD} 🚀 STRONG BULLISH ALERT: {prob_up:.1%} UP {C.RESET}")
    elif prob_up < 0.20:
        alerts.append(f"{C.BG_RED}{C.BOLD} 🔻 STRONG BEARISH ALERT: {prob_up:.1%} UP ({prob_down:.1%} DOWN) {C.RESET}")

    if prev_regime is not None and regime != prev_regime:
        alerts.append(f"{C.BG_YELLOW}{C.BOLD} ⚡ REGIME CHANGE: {prev_regime} → {regime} {C.RESET}")
    prev_regime = regime

    # Check signal disagreement
    if sorted_sigs:
        def safe_val(v):
            if isinstance(v, dict):
                for key in ["score", "value", "trend_value", "probability_up", "k", "uo", "trix"]:
                    if key in v and isinstance(v[key], (int, float)):
                        return v[key]
                sig = v.get("signal", "")
                if sig in ("bullish", "oversold_bullish", "oversold"): return 0.5
                if sig in ("bearish", "overbought_bearish", "overbought"): return -0.5
                return 0.0
            if isinstance(v, (int, float)):
                return v
            return 0.0

        bulls = sum(1 for _, v in sorted_sigs if safe_val(v) > 0.02)
        bears = sum(1 for _, v in sorted_sigs if safe_val(v) < -0.02)
        if bulls >= 3 and bears >= 3:
            alerts.append(f"{C.BG_YELLOW}{C.BOLD} ⚠  SIGNAL CONFLICT: {bulls} bullish vs {bears} bearish {C.RESET}")

    # ── Render ────────────────────────────────────────────────────────────
    os.system("clear" if os.name != "nt" else "cls")

    w = 64
    border = f"{C.CYAN}{'═' * w}{C.RESET}"

    print(border)
    print(f"{C.CYAN}{C.BOLD}{'XAUUSD LIVE DASHBOARD':^{w}s}{C.RESET}")
    print(f"{C.DIM}{timestamp:^{w}s}{C.RESET}")
    print(border)

    # Prediction overview
    direction = f"{C.GREEN}▲ BULLISH{C.RESET}" if prob_up >= 0.5 else f"{C.RED}▼ BEARISH{C.RESET}"
    print()
    print(f"  Direction:   {direction}     Prediction #{prediction_seq}")
    print(f"  P(Up):       {color_prob(prob_up)}      P(Down): {color_prob(prob_down)}")
    # Normalize confidence to a 0-1 float for the bar
    if isinstance(confidence, str):
        conf_float = {"high": 0.9, "medium": 0.6, "low": 0.3}.get(confidence.lower(), 0.3)
    else:
        conf_float = float(confidence)
    print(f"  Confidence:  {confidence_bar(conf_float)}  ({confidence})")
    print()

    # Regime
    regime_color = {
        "trending_up":   C.GREEN,
        "trending_down": C.RED,
        "ranging":       C.YELLOW,
        "volatile":      C.MAGENTA,
    }.get(regime, C.WHITE)
    print(f"  Regime:      {regime_color}{C.BOLD}{regime.upper()}{C.RESET}")
    print()

    # Risk metrics
    print(f"{C.CYAN}  ── Risk Metrics ─────────────────────────────────────────{C.RESET}")
    print(f"  VaR (95%):   {var_95:>+.4%}")
    print(f"  Kelly frac:  {kelly:>+.4f}  ", end="")
    if kelly > 0:
        print(f"{C.GREEN}(bet {abs(kelly)*100:.1f}% of bankroll){C.RESET}")
    elif kelly < 0:
        print(f"{C.RED}(avoid / short {abs(kelly)*100:.1f}%){C.RESET}")
    else:
        print(f"{C.DIM}(no edge){C.RESET}")
    print()

    # Top signals
    print(f"{C.CYAN}  ── Top 5 Signals ────────────────────────────────────────{C.RESET}")
    for name, score in top5:
        print(color_signal(name, score))
    print()

    # Trend
    print(f"{C.CYAN}  ── Trend ({len(history)} samples) ───────────────────────────────{C.RESET}")
    print(f"  {trend_arrow(history)}")
    print()

    # Alerts
    if alerts:
        print(f"{C.CYAN}  ── Alerts ───────────────────────────────────────────────{C.RESET}")
        for a in alerts:
            print(f"  {a}")
        print()

    # Mini probability sparkline
    if len(history) >= 2:
        print(f"{C.CYAN}  ── Probability History ──────────────────────────────────{C.RESET}")
        window = list(history)[-30:]
        spark = ""
        for h in window:
            p = h["prob_up"]
            if p >= 0.65:
                spark += f"{C.GREEN}▲{C.RESET}"
            elif p <= 0.35:
                spark += f"{C.RED}▼{C.RESET}"
            else:
                spark += f"{C.YELLOW}◆{C.RESET}"
        print(f"  {spark}")
        # Mini bar chart
        print()
        print(bar_pct("P(Up)", prob_up))
        print()

    # Footer
    print(f"{C.DIM}  Next update in {DEFAULT_INTERVAL}s  |  Ctrl+C to quit{C.RESET}")
    print(border)


def render_error(msg: str, timestamp: str):
    """Show error state on dashboard."""
    os.system("clear" if os.name != "nt" else "cls")
    border = f"{C.RED}{'═' * 64}{C.RESET}"
    print(border)
    print(f"{C.RED}{C.BOLD}{'XAUUSD LIVE DASHBOARD — ERROR':^64s}{C.RESET}")
    print(f"{C.DIM}{timestamp:^64s}{C.RESET}")
    print(border)
    print()
    print(f"  {C.RED}✗ Cannot reach engine: {msg}{C.RESET}")
    print(f"  {C.DIM}  Is the Python engine running?{C.RESET}")
    print(f"  {C.DIM}  Expected socket: {DEFAULT_SOCKET}{C.RESET}")
    print()
    print(f"  Retrying in {DEFAULT_INTERVAL}s ...")
    print(f"  {C.DIM}Ctrl+C to quit{C.RESET}")
    print(border)


# ── Main loop ─────────────────────────────────────────────────────────────
def main():
    global DEFAULT_INTERVAL
    import argparse
    parser = argparse.ArgumentParser(description="XAUUSD real-time trading monitor")
    parser.add_argument("--socket",   default=DEFAULT_SOCKET,   help="Unix socket path")
    parser.add_argument("--interval", default=DEFAULT_INTERVAL, type=float, help="Poll interval (seconds)")
    args = parser.parse_args()

    DEFAULT_INTERVAL = args.interval

    print(f"{C.CYAN}Starting XAUUSD monitor...{C.RESET}")
    print(f"{C.DIM}Socket: {args.socket}  |  Interval: {args.interval}s{C.RESET}")
    time.sleep(1)

    while running:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        pred = request_prediction(args.socket)

        if pred is None:
            render_error("Empty response", ts)
        elif "error" in pred:
            render_error(pred["error"], ts)
        else:
            render_dashboard(pred, ts)

        # Sleep in small increments so Ctrl+C is responsive
        deadline = time.monotonic() + args.interval
        while running and time.monotonic() < deadline:
            time.sleep(0.2)

    print(f"{C.CYAN}Monitor stopped. {len(history)} predictions logged.{C.RESET}")


if __name__ == "__main__":
    main()
