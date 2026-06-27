#!/usr/bin/env python3
"""XAUUSD Trading Engine — DEPRECATED entry point.

This file is kept for backward compatibility. It now starts the unified
Python server instead of the old FastAPI + Rust engine architecture.

Use start.py directly for new deployments:
    python3 start.py
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("NOTE: main.py is deprecated. Starting unified server instead.")
print("      Use 'python3 start.py' directly.\n")

from engine.unified_server import UnifiedServer
import asyncio

server = UnifiedServer(port=8000)
asyncio.run(server.run())
