#!/usr/bin/env python3
"""XAUUSD Trading Engine — Python-only entry point.
Replaces: cargo run + bin/go-server + bin/go-client + main.py

Usage:
    python3 start.py                    # Full system (default)
    python3 start.py --port 8080        # Custom port
    python3 start.py --no-deriv         # Skip Deriv WebSocket
    python3 start.py --engine-only      # Engine socket only (no HTTP)
"""
import argparse
import asyncio
import os
import sys

# Ensure we're in the project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="XAUUSD Trading Engine")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    parser.add_argument("--no-deriv", action="store_true", help="Skip Deriv WebSocket bridge")
    parser.add_argument("--engine-only", action="store_true", help="Run engine socket only (no HTTP)")
    args = parser.parse_args()

    print("=" * 60)
    print("  XAUUSD TRADING ENGINE — Python")
    print("=" * 60)
    print()

    if args.engine_only:
        from engine.server import EngineServer, SOCKET_PATH
        print(f"  Mode: Engine-only (Unix socket at {SOCKET_PATH})")
        print()
        server = EngineServer()
        asyncio.run(server.run())
    else:
        from engine.unified_server import UnifiedServer
        print(f"  Mode: Unified server")
        print(f"  Port: {args.port}")
        print(f"  Deriv: {'enabled' if not args.no_deriv else 'disabled'}")
        print()
        server = UnifiedServer(port=args.port)
        asyncio.run(server.run())


if __name__ == "__main__":
    main()
