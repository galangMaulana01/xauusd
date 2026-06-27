import asyncio
import json
import socket
import struct
import ssl
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import websockets

# ─── Config ──────────────────────────────────────────────────────────────────

DERIV_WS = "wss://ws.derivws.com/websockets/v3?app_id=1089"
DERIV_SYMBOL = "frxXAUUSD"
RUST_SOCKET = "/tmp/xauusd.sock"
M1_PATH = "chart/m1.bin"
M15_PATH = "chart/m15.bin"

_ssl_context = None

def _get_ssl_context() -> ssl.SSLContext:
    global _ssl_context
    if _ssl_context is None:
        _ssl_context = ssl.create_default_context()
        _ssl_context.check_hostname = False
        _ssl_context.verify_mode = ssl.CERT_NONE
    return _ssl_context

# ─── Deriv History Fetcher ─────────────────────────────────────────────────────

async def fetch_deriv_history(granularity: int, count: int = 5000) -> list:
    try:
        async with websockets.connect(DERIV_WS, ssl=_get_ssl_context()) as ws:
            req = {
                "ticks_history": DERIV_SYMBOL,
                "adjust_start_time": 1,
                "end": "latest",
                "start": 1,
                "style": "candles",
                "granularity": granularity,
                "count": count,
            }
            await ws.send(json.dumps(req))
            resp = await asyncio.wait_for(ws.recv(), timeout=15)
            data = json.loads(resp)
            candles = data.get("candles", [])
            if not candles:
                print(f"  No history for granularity {granularity}")
                return []
            result = []
            for c in candles:
                epoch = c.get("epoch")
                if not epoch:
                    continue
                result.append({
                    "timestamp": int(epoch),
                    "open": float(c.get("open", 0)),
                    "high": float(c.get("high", 0)),
                    "low": float(c.get("low", 0)),
                    "close": float(c.get("close", 0)),
                })
            print(f"  Got {len(result)} candles (granularity={granularity})")
            return result
    except Exception as e:
        print(f"  History fetch error: {e}")
        return []

async def seed_history() -> None:
    print("Fetching M1 history...")
    m1 = await fetch_deriv_history(60, 5000)
    if m1:
        call_rust("seed", timeframe="m1", candles=m1)
        print(f"  M1 seeded: {len(m1)} candles")
    print("Fetching M15 history...")
    m15 = await fetch_deriv_history(900, 5000)
    if m15:
        call_rust("seed", timeframe="m15", candles=m15)
        print(f"  M15 seeded: {len(m15)} candles")
    print("Seeding complete")

# ─── Lifecycle ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("FastAPI server starting...")
    await seed_history()
    task = asyncio.create_task(deriv_ws_client())
    yield
    task.cancel()

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── UI ───────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse("index.html")

# ─── Rust Bridge ──────────────────────────────────────────────────────────────

def send_tick(price: float, timestamp: int) -> None:
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        sock.connect(RUST_SOCKET)
        msg = json.dumps({"action": "tick", "price": price, "timestamp": timestamp})
        sock.sendall((msg + "\n").encode())
        sock.close()
    except Exception:
        pass

def call_rust(action: str, **kwargs) -> dict:
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect(RUST_SOCKET)
        msg = json.dumps({"action": action, **kwargs})
        sock.sendall((msg + "\n").encode())
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(262144)
            if not chunk:
                break
            chunks.append(chunk)
        sock.close()
        data = b"".join(chunks).decode().strip()
        return json.loads(data) if data else {}
    except Exception as e:
        print(f"Rust call error: {e}")
        return {"error": str(e)}

def read_candles(path: str, limit: int = 200) -> list:
    try:
        file_path = Path(path)
        if not file_path.exists():
            return []
        file_size = file_path.stat().st_size
        total_candles = file_size // 24
        count = limit if limit < total_candles else total_candles
        offset = (total_candles - count) * 24
        with open(path, "rb") as fh:
            if offset:
                fh.seek(offset)
            candles = []
            for _ in range(count):
                chunk = fh.read(24)
                if len(chunk) < 24:
                    break
                ts, o, h, l, c = struct.unpack("<Qffff", chunk)
                candles.append({
                    "timestamp": ts,
                    "open": f"{o:.2f}",
                    "high": f"{h:.2f}",
                    "low": f"{l:.2f}",
                    "close": f"{c:.2f}",
                })
            return candles
    except Exception:
        return []

# ─── REST Endpoints ──────────────────────────────────────────────────────────

@app.get("/candles/{timeframe}")
async def get_candles(timeframe: str, limit: int = 200):
    path = M15_PATH if timeframe == "m15" else M1_PATH
    candles = read_candles(path, limit)
    return {"timeframe": timeframe, "count": len(candles), "candles": candles}

@app.get("/predict")
async def get_predictions():
    data = call_rust("predict")
    return data

# ─── WebSocket (Live Price) ──────────────────────────────────────────────────

connected_clients: set[WebSocket] = set()

@app.websocket("/ws/price")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except Exception:
        connected_clients.discard(websocket)

async def broadcast_price(price: float, timestamp: int) -> None:
    msg = json.dumps({"price": price, "timestamp": timestamp})
    disconnected = set()
    for client in connected_clients:
        try:
            await client.send_text(msg)
        except Exception:
            disconnected.add(client)
    if disconnected:
        connected_clients.difference_update(disconnected)

# ─── Deriv WebSocket Client ────────────────────────────────────────────────

async def deriv_ws_client() -> None:
    retry_delay = 1
    while True:
        try:
            print("Connecting to Deriv...")
            async with websockets.connect(DERIV_WS, ssl=_get_ssl_context()) as ws:
                retry_delay = 1
                await ws.send(json.dumps({"ticks": DERIV_SYMBOL, "subscribe": 1}))
                print(f"Subscribed to {DERIV_SYMBOL}")
                while True:
                    msg = await asyncio.wait_for(ws.recv(), timeout=30)
                    tick = json.loads(msg).get("tick")
                    if not tick:
                        continue
                    price = tick.get("quote")
                    epoch = tick.get("epoch")
                    if price and epoch:
                        time_str = time.strftime("%H:%M:%S", time.localtime(epoch))
                        formatted_price = round(price, 2)
                        send_tick(formatted_price, int(epoch))
                        await broadcast_price(formatted_price, epoch * 1000)
                        print(f"${formatted_price:.2f} @ {time_str}")
        except asyncio.TimeoutError:
            continue
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception:
            pass
        print(f"Reconnecting in {retry_delay}s...")
        await asyncio.sleep(retry_delay)
        retry_delay = retry_delay * 2 if retry_delay < 60 else 60

# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
