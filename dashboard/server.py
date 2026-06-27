#!/usr/bin/env python3
"""HTTP bridge for XAUUSD Rust engine (Unix socket → REST API).
Comprehensive backend: health, ML results, status, predictions, history."""
import json, os, socket, struct, sys, time
from http.server import HTTPServer, SimpleHTTPRequestHandler

SOCKET = "/tmp/xauusd.sock"
PORT = 8080
START = time.time()
ML_RESULTS_DIR = "/root/xauusd/ml/results"
ENGINE_BINARIES = [
    "/root/xauusd/target/release/xauusd-engine",
    "/root/xauusd/target/debug/xauusd-engine",
    "/root/xauusd/bin/engine",
]
CANDLE_BIN = "/root/xauusd/chart/m1.bin"
CANDLE_SIZE = 24  # 8-byte timestamp + 4 floats (O,H,L,C) = 24 bytes


def sock_request(action, timeout=5.0, **kw):
    """Send JSON request to Rust engine via Unix socket, return parsed response."""
    payload = json.dumps({"action": action, **kw}).encode()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(SOCKET)
        s.sendall(payload + b"\n")
        chunks = []
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
        data = b"".join(chunks).strip()
        return json.loads(data) if data else {"error": "empty response"}
    finally:
        s.close()


def _parse_limit(path):
    """Extract limit=N from query string."""
    if "?" not in path:
        return 1000
    for part in path.split("?", 1)[1].split("&"):
        if part.startswith("limit="):
            try:
                return int(part.split("=", 1)[1])
            except ValueError:
                pass
    return 1000


def _candle_count():
    """Count candles in m1.bin by file size."""
    try:
        size = os.path.getsize(CANDLE_BIN)
        return size // CANDLE_SIZE
    except OSError:
        return 0


def _go_client_present():
    """Check if any Go binary exists."""
    return any(os.path.isfile(p) for p in ENGINE_BINARIES)


def _ml_results():
    """Load all JSON files from ML results directory."""
    results = {}
    if not os.path.isdir(ML_RESULTS_DIR):
        return results
    for fname in sorted(os.listdir(ML_RESULTS_DIR)):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(ML_RESULTS_DIR, fname)) as f:
                    results[fname] = json.load(f)
            except Exception as e:
                results[fname] = {"error": str(e)}
    return results


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/":
                self.path = "/index.html"
                return super().do_GET()

            if path == "/api/predict":
                return self._json(sock_request("predict"))

            if path == "/api/history":
                limit = _parse_limit(self.path)
                return self._json(sock_request("history", limit=limit))

            if path == "/api/health":
                engine_ok = os.path.exists(SOCKET)
                latency = -1
                predict_ok = False
                if engine_ok:
                    t0 = time.monotonic()
                    resp = sock_request("predict", timeout=3.0)
                    latency = round((time.monotonic() - t0) * 1000)
                    predict_ok = "error" not in resp
                return self._json({
                    "engine": engine_ok and predict_ok,
                    "socket_exists": engine_ok,
                    "predict_ok": predict_ok,
                    "data_candles": _candle_count(),
                    "go_client": _go_client_present(),
                    "latency_ms": latency,
                })

            if path == "/api/ml":
                return self._json(_ml_results())

            if path == "/api/status":
                return self._json({
                    "uptime_seconds": round(time.time() - START, 1),
                    "pid": os.getpid(),
                    "version": "0.1.0",
                    "indicators": 152,
                    "tests": 113,
                })

            self.send_error(404)
        except Exception as e:
            self._json({"error": str(e)}, code=500)

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def log_message(self, fmt, *a):
        pass  # silence request logs


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    srv = HTTPServer(("0.0.0.0", PORT), Handler)
    print(f"🚀 XAUUSD Dashboard bridge listening on http://0.0.0.0:{PORT}")
    print(f"   Engine socket: {SOCKET}")
    print(f"   ML results:    {ML_RESULTS_DIR}")
    print(f"   Endpoints:     / /api/predict /api/history /api/health /api/ml /api/status")
    srv.serve_forever()
