#!/usr/bin/env python3
"""Master script: runs all ML analyses in sequence."""

import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = [
    ("Feature Analysis", "feature_analysis.py"),
    ("Weight Optimization", "weight_optimizer.py"),
    ("Walk-Forward Backtest", "backtest_advanced.py"),
]

BASE_DIR = Path(__file__).parent


def run_script(name: str, script: str) -> bool:
    print(f"\n{'='*60}")
    print(f"  RUNNING: {name}")
    print(f"  Script: {script}")
    print(f"{'='*60}\n")

    start = time.time()
    result = subprocess.run(
        [sys.executable, str(BASE_DIR / script)],
        cwd=str(BASE_DIR),
    )
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"\n  ✓ {name} completed in {elapsed:.1f}s")
        return True
    else:
        print(f"\n  ✗ {name} FAILED (exit code {result.returncode}) after {elapsed:.1f}s")
        return False


def main():
    print("=" * 60)
    print("  XAUUSD ML Research Framework - Full Analysis Pipeline")
    print("=" * 60)

    results = {}
    total_start = time.time()

    for name, script in SCRIPTS:
        ok = run_script(name, script)
        results[name] = ok
        if not ok:
            print(f"\nWARNING: {name} failed, continuing...")

    total_elapsed = time.time() - total_start

    print(f"\n{'='*60}")
    print("  FINAL SUMMARY")
    print(f"{'='*60}")
    for name, ok in results.items():
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  {name}")
    print(f"\nTotal time: {total_elapsed:.1f}s")

    all_ok = all(results.values())
    if all_ok:
        print("\nAll analyses completed successfully!")
        print(f"Results in: {BASE_DIR / 'results'}")
    else:
        print("\nSome analyses failed. Check output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
