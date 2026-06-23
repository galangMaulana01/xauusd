import asyncio
import json
import socket
import struct
import ssl
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, WebSocket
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

# ─── Lifecycle ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("FastAPI server started")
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
                    "open": round(o, 2),
                    "high": round(h, 2),
                    "low": round(l, 2),
                    "close": round(c, 2),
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
                        send_tick(price, int(epoch))
                        await broadcast_price(price, epoch * 1000)
                        print(f"${price:.2f} @ {time_str}")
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
