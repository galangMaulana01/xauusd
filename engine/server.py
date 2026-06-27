"""Unix socket server.
Replaces: src/main.rs (socket listener + request handling)
"""
import asyncio
import json
import os
import signal
import time
from typing import Optional

from engine.state import State, read_candles, M1_PATH, HOT_WINDOW

SOCKET_PATH = "/tmp/xauusd.sock"
MAX_ACCUM_SIZE = 4 * 1024 * 1024  # 4 MB max buffer per client


class EngineServer:
    def __init__(self):
        self.state = State()
        self._shutdown = False

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        accum = bytearray()
        try:
            while not self._shutdown:
                try:
                    chunk = await asyncio.wait_for(reader.read(8192), timeout=30.0)
                except asyncio.TimeoutError:
                    break
                if not chunk:
                    break
                accum.extend(chunk)
                if len(accum) > MAX_ACCUM_SIZE:
                    writer.write(b'{"error":"request too large"}\n')
                    await writer.drain()
                    break

                raw = accum.decode("utf-8", errors="replace").strip()
                if not raw:
                    continue

                try:
                    req = json.loads(raw)
                except json.JSONDecodeError:
                    # Incomplete JSON, wait for more data
                    if len(accum) < 65536:
                        continue
                    break

                accum.clear()
                response = self._dispatch(req)
                writer.write(response)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def _dispatch(self, req: dict) -> bytes:
        action = req.get("action", "")
        try:
            if action == "tick":
                price = req.get("price")
                ts = req.get("timestamp")
                if price is not None and ts is not None:
                    self.state.process_tick(float(price), int(ts))
                return b'{"ok":true}\n'

            elif action == "predict":
                pred = self.state.get_predictions()
                return (json.dumps(pred) + "\n").encode()

            elif action == "seed":
                candles = req.get("candles", [])
                if candles:
                    self.state.seed_candles(M1_PATH, 60, candles)
                    print(f"Seeded {len(candles)} candles for m1")
                return b'{"ok":true}\n'

            elif action == "history":
                limit = req.get("limit", HOT_WINDOW)
                candles = read_candles(M1_PATH, limit)
                result = [c.to_dict() for c in candles]
                return (json.dumps(result) + "\n").encode()

            else:
                return b'{"error":"unknown action"}\n'
        except Exception as e:
            return (json.dumps({"error": str(e)}) + "\n").encode()

    async def run(self, socket_path: str = SOCKET_PATH) -> None:
        try:
            os.unlink(socket_path)
        except FileNotFoundError:
            pass

        server = await asyncio.start_unix_server(self.handle_client, socket_path)
        print(f"Python engine running on {socket_path}")

        loop = asyncio.get_event_loop()
        stop = asyncio.Event()

        def _signal_handler():
            print("\nShutting down")
            self._shutdown = True
            stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _signal_handler)

        async with server:
            await stop.wait()

        try:
            os.unlink(socket_path)
        except FileNotFoundError:
            pass


def main():
    server = EngineServer()
    asyncio.run(server.run())


if __name__ == "__main__":
    main()
