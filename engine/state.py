"""Engine state management.
Replaces: State struct in src/main.rs
Handles tick processing, candle storage, prediction caching.
"""
import json
import os
import struct
import time
from typing import Optional, List, Dict, Any

from engine.candle import Candle, CANDLE_SIZE


M1_PATH = "chart/m1.bin"
HOT_WINDOW = 1000
PREDICTION_CACHE_TTL = 30  # seconds — must exceed compute_predictions() latency


def append_candle(path: str, candle: Candle) -> None:
    with open(path, "ab") as f:
        f.write(candle.to_bytes())


def update_last_candle(path: str, candle: Candle) -> None:
    try:
        with open(path, "r+b") as f:
            f.seek(-CANDLE_SIZE, 2)
            f.write(candle.to_bytes())
    except (OSError, ValueError):
        pass


def write_candles(path: str, candles: List[Candle]) -> None:
    with open(path, "wb") as f:
        for c in candles:
            f.write(c.to_bytes())


def read_candles(path: str, limit: int) -> List[Candle]:
    try:
        size = os.path.getsize(path)
    except OSError:
        return []
    count = size // CANDLE_SIZE
    if count == 0:
        return []
    take = min(limit, count)
    offset = (count - take) * CANDLE_SIZE
    candles = []
    with open(path, "rb") as f:
        f.seek(offset)
        while len(candles) < take:
            buf = f.read(CANDLE_SIZE)
            if len(buf) < CANDLE_SIZE:
                break
            candles.append(Candle.from_bytes(buf))
    return candles


class State:
    def __init__(self):
        self.m1_candle: Optional[Candle] = None
        self.cached_predictions: Optional[dict] = None
        self.last_cache_time: int = 0

    def process_tick(self, price: float, ts: int) -> None:
        self._process(price, ts, 60, M1_PATH, "m1")

    def _process(self, price: float, ts: int, interval: int, path: str, slot_name: str) -> None:
        candle_ts = (ts // interval) * interval
        candle = getattr(self, f"{slot_name}_candle")

        if candle is None:
            new_candle = Candle.new(candle_ts, price)
            setattr(self, f"{slot_name}_candle", new_candle)
            append_candle(path, new_candle)
        elif candle.timestamp == candle_ts:
            candle.update(price)
            update_last_candle(path, candle)
        else:
            update_last_candle(path, candle)
            new_candle = Candle.new(candle_ts, price)
            setattr(self, f"{slot_name}_candle", new_candle)
            append_candle(path, new_candle)

    def seed_candles(self, path: str, interval: int, seed_candles: list) -> None:
        with open(path, "ab") as f:
            for sc in seed_candles:
                ts = (sc["timestamp"] // interval) * interval
                candle = Candle(
                    timestamp=ts,
                    open=sc["open"],
                    high=sc["high"],
                    low=sc["low"],
                    close=sc["close"],
                )
                f.write(candle.to_bytes())

    def get_predictions(self) -> dict:
        now = int(time.time())
        if now - self.last_cache_time < PREDICTION_CACHE_TTL:
            if self.cached_predictions is not None:
                return self.cached_predictions
        candles = read_candles(M1_PATH, HOT_WINDOW)
        from engine.scoring import compute_predictions
        pred = compute_predictions(candles)
        self.cached_predictions = pred
        self.last_cache_time = now
        return pred
