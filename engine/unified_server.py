"""Unified XAUUSD server.
Replaces: go-server/main.go + main.py (FastAPI)
Single Python server: HTTP API + WebSocket + Deriv bridge + Engine
"""
import asyncio
import json
import os
import signal
import socket
import ssl
import struct
import sys
import time
from http import HTTPStatus
from pathlib import Path
from typing import Optional, Set

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.state import State, read_candles, M1_PATH, HOT_WINDOW

# ─── Config ──────────────────────────────────────────────────────────────────

DERIV_WS = "wss://ws.derivws.com/websockets/v3?app_id=1089"
DERIV_SYMBOL = "frxXAUUSD"
ENGINE_SOCKET = "/tmp/xauusd.sock"  # Engine socket path
HTTP_PORT = 8080
CANDLE_SIZE = 24

_ssl_context = None

def _get_ssl_context():
    global _ssl_context
    if _ssl_context is None:
        _ssl_context = ssl.create_default_context()
        _ssl_context.check_hostname = False
        _ssl_context.verify_mode = ssl.CERT_NONE
    return _ssl_context


# ─── HTTP Server (replaces Go server) ────────────────────────────────────────

class HTTPRequest:
    """Simple HTTP request parser."""
    def __init__(self):
        self.method = ""
        self.path = ""
        self.headers = {}
        self.body = b""


def parse_http_request(data: bytes) -> Optional[HTTPRequest]:
    """Parse raw HTTP request bytes."""
    try:
        lines = data.split(b"\r\n")
        if not lines:
            return None
        first = lines[0].decode("utf-8", errors="replace")
        parts = first.split(" ")
        if len(parts) < 2:
            return None
        req = HTTPRequest()
        req.method = parts[0]
        req.path = parts[1]
        i = 1
        for i in range(1, len(lines)):
            line = lines[i]
            if not line:
                break
            decoded = line.decode("utf-8", errors="replace")
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                req.headers[k.strip().lower()] = v.strip()
        # Body after empty line
        body_start = data.find(b"\r\n\r\n")
        if body_start >= 0:
            req.body = data[body_start + 4:]
        return req
    except Exception:
        return None


def http_response(status: int, body: bytes, content_type: str = "application/json") -> bytes:
    """Build HTTP response."""
    status_text = HTTPStatus(status).phrase if status in HTTPStatus._value2member_map_ else "OK"
    header = (
        f"HTTP/1.1 {status} {status_text}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Access-Control-Allow-Origin: *\r\n"
        f"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        f"Access-Control-Allow-Headers: Content-Type\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    )
    return header.encode() + body


def transform_prediction(raw: dict) -> dict:
    """Flatten nested Rust/Python prediction to dashboard format.
    Matches Go transformPrediction() exactly.
    """
    out = dict(raw)

    prob = raw.get("probability", {})
    if isinstance(prob, dict):
        if "probability_up" in prob:
            out["probability_up"] = prob["probability_up"]
        if "confidence" in prob:
            out["confidence"] = prob["confidence"]
        if "overall_score" in prob:
            out["overall_score"] = prob["overall_score"]
        if "max_score" in prob:
            out["max_score"] = prob["max_score"]
        detail = prob.get("detail", [])
        if detail:
            sorted_detail = sorted(detail, key=lambda x: abs(x.get("score", 0)), reverse=True)
            signals = []
            for s in sorted_detail[:5]:
                signals.append({
                    "name": s.get("indicator", ""),
                    "score": s.get("score", 0),
                    "signal": s.get("signal", ""),
                })
            out["signals_top5"] = signals

    extra = raw.get("extra", {})
    if isinstance(extra, dict):
        rs = extra.get("regime_state", {})
        if isinstance(rs, dict):
            regime = rs.get("regime")
            if regime:
                out["regime"] = regime

        risk = {}
        var = extra.get("var_95", {})
        if isinstance(var, dict):
            risk["var_95"] = var.get("var_95", 0)
        elif isinstance(var, (int, float)):
            risk["var_95"] = var

        kelly = extra.get("kelly", {})
        if isinstance(kelly, dict):
            risk["kelly"] = kelly.get("kelly_fraction", 0)

        sharpe = extra.get("sharpe_ratio", {})
        if isinstance(sharpe, dict):
            risk["sharpe"] = sharpe.get("sharpe_ratio", 0)
        elif isinstance(sharpe, (int, float)):
            risk["sharpe"] = sharpe

        mdd = extra.get("max_drawdown", {})
        if isinstance(mdd, dict):
            risk["max_drawdown"] = mdd.get("max_drawdown", 0)
        elif isinstance(mdd, (int, float)):
            risk["max_drawdown"] = mdd

        if risk:
            out["risk"] = risk

    return out


def transform_history_candles(candles: list) -> list:
    """Add 'time' field from 'timestamp' for dashboard compatibility."""
    for c in candles:
        if "timestamp" in c and "time" not in c:
            c["time"] = c["timestamp"]
    return candles


# ─── WebSocket (RFC 6455) ────────────────────────────────────────────────────

WS_MAGIC = "258EAFA5-E914-47DA-95C8-9192516C14D8"

class WSClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer
        self.alive = True

    async def send_text(self, text: str):
        if not self.alive:
            return
        try:
            frame = ws_encode_text(text)
            self.writer.write(frame)
            await self.writer.drain()
        except Exception:
            self.alive = False

    async def send_ping(self):
        if not self.alive:
            return
        try:
            frame = ws_encode_ping()
            self.writer.write(frame)
            await self.writer.drain()
        except Exception:
            self.alive = False

    async def send_close(self):
        if not self.alive:
            return
        try:
            frame = ws_encode_close()
            self.writer.write(frame)
            await self.writer.drain()
        except Exception:
            pass
        self.alive = False

    def close(self):
        self.alive = False
        try:
            self.writer.close()
        except Exception:
            pass


def ws_encode_text(text: str) -> bytes:
    """Encode text as WebSocket frame (server→client, no mask)."""
    payload = text.encode("utf-8")
    header = bytearray()
    header.append(0x81)  # FIN + TEXT
    length = len(payload)
    if length <= 125:
        header.append(length)
    elif length <= 65535:
        header.append(126)
        header.extend(struct.pack(">H", length))
    else:
        header.append(127)
        header.extend(struct.pack(">Q", length))
    return bytes(header) + payload


def ws_encode_ping() -> bytes:
    return b"\x89\x04ping"


def ws_encode_close() -> bytes:
    payload = struct.pack(">H", 1000)
    return b"\x88" + bytes([len(payload)]) + payload


async def ws_read_frame(reader: asyncio.StreamReader) -> Optional[tuple]:
    """Read a WebSocket frame. Returns (opcode, payload) or None."""
    try:
        header = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None

    opcode = header[0] & 0x0F
    masked = (header[1] & 0x80) != 0
    length = header[1] & 0x7F

    if length == 126:
        try:
            ext = await reader.readexactly(2)
            length = struct.unpack(">H", ext)[0]
        except (asyncio.IncompleteReadError, ConnectionError):
            return None
    elif length == 127:
        try:
            ext = await reader.readexactly(8)
            length = struct.unpack(">Q", ext)[0]
        except (asyncio.IncompleteReadError, ConnectionError):
            return None

    if length > 1 << 20:
        return None

    mask = b""
    if masked:
        try:
            mask = await reader.readexactly(4)
        except (asyncio.IncompleteReadError, ConnectionError):
            return None

    payload = b""
    if length > 0:
        try:
            payload = await reader.readexactly(length)
        except (asyncio.IncompleteReadError, ConnectionError):
            return None
        if mask:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))

    return (opcode, payload)


async def ws_upgrade(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, path: str) -> Optional[WSClient]:
    """Handle WebSocket upgrade from raw HTTP."""
    # Read the full HTTP upgrade request
    data = b""
    while b"\r\n\r\n" not in data:
        try:
            chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
            if not chunk:
                return None
            data += chunk
        except Exception:
            return None

    # Parse key
    key = ""
    for line in data.decode("utf-8", errors="replace").split("\r\n"):
        if line.lower().startswith("sec-websocket-key:"):
            key = line.split(":", 1)[1].strip()
            break

    if not key:
        return None

    import hashlib, base64
    accept = base64.b64encode(hashlib.sha1((key + WS_MAGIC).encode()).digest()).decode()

    response = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n"
        "\r\n"
    )
    writer.write(response.encode())
    await writer.drain()

    return WSClient(reader, writer)


# ─── Main Unified Server ────────────────────────────────────────────────────

class UnifiedServer:
    def __init__(self, port: int = HTTP_PORT):
        self.port = port
        self.state = State()
        self.ws_clients: Set[WSClient] = set()
        self.start_time = time.time()
        self._shutdown = False

    async def handle_http(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Handle HTTP connection (may upgrade to WebSocket)."""
        try:
            # Read initial data
            data = await asyncio.wait_for(reader.read(8192), timeout=5.0)
            if not data:
                writer.close()
                return

            # Check for WebSocket upgrade
            if b"Upgrade: websocket" in data or b"upgrade: websocket" in data:
                # Parse path from first line
                first_line = data.split(b"\r\n")[0].decode("utf-8", errors="replace")
                parts = first_line.split(" ")
                path = parts[1] if len(parts) > 1 else "/"

                # We need to handle the WS upgrade with the data already read
                # Create a custom reader that yields the buffered data first
                ws_client = await self._ws_upgrade_with_buffer(reader, writer, data)
                if ws_client:
                    await self._handle_ws_client(ws_client)
                return

            # Parse HTTP request
            req = parse_http_request(data)
            if not req:
                writer.write(http_response(400, b'{"error":"bad request"}'))
                await writer.drain()
                writer.close()
                return

            # Route
            path = req.path.split("?")[0]
            response = await self._async_route(req, path)
            writer.write(response)
            await writer.drain()
            writer.close()

        except (ConnectionResetError, BrokenPipeError, asyncio.TimeoutError):
            pass
        except Exception as e:
            try:
                writer.write(http_response(500, json.dumps({"error": str(e)}).encode()))
                await writer.drain()
                writer.close()
            except Exception:
                pass

    async def _ws_upgrade_with_buffer(self, reader, writer, buffered_data):
        """Handle WebSocket upgrade with already-buffered data."""
        import hashlib, base64

        key = ""
        for line in buffered_data.decode("utf-8", errors="replace").split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                key = line.split(":", 1)[1].strip()
                break

        if not key:
            return None

        accept = base64.b64encode(hashlib.sha1((key + WS_MAGIC).encode()).digest()).decode()
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        )
        writer.write(response.encode())
        await writer.drain()

        return WSClient(reader, writer)

    def _route(self, req: HTTPRequest, path: str) -> bytes:
        """Route HTTP request (synchronous)."""
        if req.method == "OPTIONS":
            return http_response(204, b"")

        if path == "/":
            return self._serve_dashboard()
        elif path == "/api/history":
            limit = self._parse_limit(req.path)
            return self._handle_history(limit)
        elif path.startswith("/candles/"):
            limit = self._parse_limit(req.path)
            return self._handle_history(limit)
        elif path == "/api/health":
            return self._handle_health()
        elif path == "/api/status":
            return self._handle_status()
        elif path == "/api/ml":
            return self._handle_ml()
        else:
            return self._serve_static(path)

    async def _async_route(self, req: HTTPRequest, path: str) -> bytes:
        """Route HTTP request — async version for blocking operations."""
        if req.method == "OPTIONS":
            return http_response(204, b"")

        if path == "/api/predict" or path == "/predict":
            # Run prediction in thread executor to avoid blocking event loop
            loop = asyncio.get_event_loop()
            try:
                pred = await loop.run_in_executor(None, self.state.get_predictions)
                flat = transform_prediction(pred)
                return http_response(200, json.dumps(flat).encode())
            except Exception as e:
                return http_response(502, json.dumps({"error": str(e)}).encode())
        else:
            return self._route(req, path)

    def _serve_dashboard(self) -> bytes:
        dashboard = Path(__file__).parent.parent / "dashboard" / "index.html"
        if dashboard.exists():
            return http_response(200, dashboard.read_bytes(), "text/html")
        return http_response(404, b"Dashboard not found")

    def _serve_static(self, path: str) -> bytes:
        # Security: reject path traversal
        if ".." in path:
            return http_response(404, b"Not found")
        dashboard_dir = Path(__file__).parent.parent / "dashboard"
        file_path = dashboard_dir / path.lstrip("/")
        if file_path.exists() and file_path.is_file():
            content_type = "text/html" if path.endswith(".html") else "application/javascript"
            return http_response(200, file_path.read_bytes(), content_type)
        return http_response(404, b"Not found")

    def _handle_predict(self) -> bytes:
        try:
            pred = self.state.get_predictions()
            flat = transform_prediction(pred)
            return http_response(200, json.dumps(flat).encode())
        except Exception as e:
            return http_response(502, json.dumps({"error": str(e)}).encode())

    def _handle_history(self, limit: int) -> bytes:
        try:
            candles = read_candles(M1_PATH, limit)
            result = transform_history_candles([c.to_dict() for c in candles])
            return http_response(200, json.dumps(result).encode())
        except Exception as e:
            return http_response(502, json.dumps({"error": str(e)}).encode())

    def _handle_health(self) -> bytes:
        engine_ok = True  # We ARE the engine
        candles = 0
        try:
            candles = os.path.getsize(M1_PATH) // CANDLE_SIZE
        except OSError:
            pass
        uptime = int(time.time() - self.start_time)
        result = {
            "engine": engine_ok,
            "data_feed": engine_ok,
            "go_client": True,  # Compat
            "candles": candles,
            "uptime": uptime,
        }
        return http_response(200, json.dumps(result).encode())

    def _handle_status(self) -> bytes:
        result = {
            "version": "0.1.0",
            "indicators": 152,
            "tests": 113,
        }
        return http_response(200, json.dumps(result).encode())

    def _handle_ml(self) -> bytes:
        ml_dir = Path(__file__).parent.parent / "ml" / "results"
        if not ml_dir.is_dir():
            return http_response(404, json.dumps({"error": "ml results not found"}).encode())
        results = {}
        for f in sorted(ml_dir.iterdir()):
            if f.suffix == ".json":
                try:
                    results[f.name] = json.loads(f.read_text())
                except Exception as e:
                    results[f.name] = {"error": str(e)}
        return http_response(200, json.dumps(results).encode())

    def _parse_limit(self, path: str) -> int:
        if "?" not in path:
            return 1000
        for part in path.split("?", 1)[1].split("&"):
            if part.startswith("limit="):
                try:
                    return min(int(part.split("=", 1)[1]), 10000)
                except ValueError:
                    pass
        return 1000

    # ─── WebSocket handling ──────────────────────────────────────────────────

    async def _handle_ws_client(self, client: WSClient):
        """Handle a WebSocket client connection."""
        self.ws_clients.add(client)
        addr = client.writer.get_extra_info("peername", "unknown")
        print(f"[WS] Client connected from {addr}")

        try:
            while client.alive and not self._shutdown:
                try:
                    frame = await asyncio.wait_for(ws_read_frame(client.reader), timeout=60.0)
                except asyncio.TimeoutError:
                    # Send ping
                    await client.send_ping()
                    continue

                if frame is None:
                    break

                opcode, payload = frame
                if opcode == 0x8:  # Close
                    await client.send_close()
                    break
                elif opcode == 0x9:  # Ping
                    # Send pong
                    pong = b"\x8A" + bytes([len(payload)]) + payload
                    client.writer.write(pong)
                    await client.writer.drain()
                elif opcode == 0xA:  # Pong
                    pass  # Ignore

        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            client.close()
            self.ws_clients.discard(client)
            print(f"[WS] Client disconnected: {addr}")

    async def _broadcast_loop(self):
        """Broadcast predictions to all WebSocket clients every 6 seconds."""
        loop = asyncio.get_event_loop()
        while not self._shutdown:
            await asyncio.sleep(6)
            if not self.ws_clients:
                continue
            try:
                # Run prediction in thread executor to avoid blocking event loop
                pred = await loop.run_in_executor(None, self.state.get_predictions)
                flat = transform_prediction(pred)

                # Build lightweight summary
                summary = {
                    "probability_up": flat.get("probability_up"),
                    "confidence": flat.get("confidence"),
                    "regime": flat.get("regime"),
                    "signals_top5": flat.get("signals_top5"),
                    "risk": flat.get("risk"),
                    "max_score": flat.get("max_score"),
                    "overall_score": flat.get("overall_score"),
                }
                msg = json.dumps({"type": "prediction", "data": summary})
                frame = ws_encode_text(msg)

                dead = set()
                for client in list(self.ws_clients):
                    if client.alive:
                        try:
                            client.writer.write(frame)
                            await client.writer.drain()
                        except Exception:
                            dead.add(client)
                for d in dead:
                    d.close()
                    self.ws_clients.discard(d)
            except Exception:
                pass

    async def _ping_loop(self):
        """Send pings to all clients every 15 seconds."""
        while not self._shutdown:
            await asyncio.sleep(15)
            dead = set()
            for client in list(self.ws_clients):
                if client.alive:
                    try:
                        await client.send_ping()
                    except Exception:
                        dead.add(client)
                if not client.alive:
                    dead.add(client)
            for d in dead:
                d.close()
                self.ws_clients.discard(d)

    # ─── Deriv bridge (replaces main.py) ────────────────────────────────────

    async def _deriv_bridge(self):
        """Connect to Deriv WebSocket for live data."""
        try:
            import websockets
        except ImportError:
            print("[DERIV] websockets not installed, skipping Deriv bridge")
            return

        retry_delay = 1
        while not self._shutdown:
            try:
                print("[DERIV] Connecting to Deriv...")
                async with websockets.connect(DERIV_WS, ssl=_get_ssl_context()) as ws:
                    retry_delay = 1
                    await ws.send(json.dumps({"ticks": DERIV_SYMBOL, "subscribe": 1}))
                    print(f"[DERIV] Subscribed to {DERIV_SYMBOL}")
                    while not self._shutdown:
                        msg = await asyncio.wait_for(ws.recv(), timeout=30)
                        tick = json.loads(msg).get("tick")
                        if not tick:
                            continue
                        price = tick.get("quote")
                        epoch = tick.get("epoch")
                        if price and epoch:
                            formatted = round(price, 2)
                            self.state.process_tick(float(formatted), int(epoch))
                            # Broadcast live price to WS clients
                            price_msg = json.dumps({"price": formatted, "timestamp": int(epoch) * 1000})
                            for client in list(self.ws_clients):
                                if client.alive:
                                    try:
                                        client.writer.write(ws_encode_text(price_msg))
                                        await client.writer.drain()
                                    except Exception:
                                        pass
            except asyncio.CancelledError:
                break
            except Exception as e:
                pass
            print(f"[DERIV] Reconnecting in {retry_delay}s...")
            await asyncio.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60)

    # ─── Server lifecycle ────────────────────────────────────────────────────

    async def run(self):
        """Start the unified server."""
        print(f"[SERVER] XAUUSD Unified Python Server v0.1.0")
        print(f"[SERVER] HTTP + WebSocket on port {self.port}")
        print(f"[SERVER] Engine integrated (no separate process)")
        print(f"[SERVER] Dashboard: http://localhost:{self.port}/")

        # Start HTTP server
        server = await asyncio.start_server(
            self.handle_http, "0.0.0.0", self.port
        )

        # Start background tasks
        broadcast_task = asyncio.create_task(self._broadcast_loop())
        ping_task = asyncio.create_task(self._ping_loop())
        deriv_task = asyncio.create_task(self._deriv_bridge())

        # Wait for shutdown
        loop = asyncio.get_event_loop()
        stop = asyncio.Event()

        def _signal_handler():
            print("\n[SERVER] Shutting down...")
            self._shutdown = True
            stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _signal_handler)

        async with server:
            await stop.wait()

        # Cleanup
        broadcast_task.cancel()
        ping_task.cancel()
        deriv_task.cancel()
        for client in list(self.ws_clients):
            client.close()
        server.close()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=HTTP_PORT)
    parser.add_argument("--no-deriv", action="store_true", help="Skip Deriv WebSocket bridge")
    args = parser.parse_args()

    server = UnifiedServer(port=args.port)
    asyncio.run(server.run())


if __name__ == "__main__":
    main()
