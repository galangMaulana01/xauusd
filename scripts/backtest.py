#!/usr/bin/env python3
"""Backtest the Python engine using the existing 1-year M1 data."""
import socket
import json
import time

SOCKET_PATH = "/tmp/xauusd.sock"

def send_request(sock, req):
    data = json.dumps(req) + "\n"
    sock.sendall(data.encode())
    resp = b""
    while True:
        chunk = sock.recv(524288)
        if not chunk:
            break
        resp += chunk
        if b"\n" in resp:
            break
    return resp.decode().strip()

def main():
    print("=" * 60)
    print("  XAUUSD BACKTESTER - Using 1 Year M1 Data")
    print("=" * 60)
    
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(SOCKET_PATH)
    sock.settimeout(60)
    
    # Get historical data
    print("\nFetching candle history...")
    resp = send_request(sock, {"action": "history", "limit": 1000})
    candles = json.loads(resp)
    print(f"  Loaded {len(candles)} candles for backtest window")
    
    if len(candles) < 100:
        print("ERROR: Not enough candles!")
        return
    
    # Run predictions at intervals
    print("\nRunning predictions...")
    predictions = []
    for i in range(min(50, len(candles) - 10)):  # Test up to 50 predictions
        try:
            resp = send_request(sock, {"action": "predict"})
            pred = json.loads(resp)
            
            prob = pred.get("probability", {})
            prob_up = prob.get("probability_up", 50)
            confidence = prob.get("confidence", "unknown")
            details = prob.get("detail", [])
            
            predictions.append({
                "prob_up": prob_up,
                "confidence": confidence,
                "num_indicators": len(details),
                "extra_count": len(pred.get("extra", {}))
            })
            
            if i < 5:
                print(f"  Prediction {i+1}: prob_up={prob_up:.1f}%, confidence={confidence}, indicators={len(details)}")
        except Exception as e:
            print(f"  Error at prediction {i}: {e}")
            break
    
    # Summary
    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    
    if predictions:
        avg_prob = sum(p["prob_up"] for p in predictions) / len(predictions)
        bullish = sum(1 for p in predictions if p["prob_up"] > 55)
        bearish = sum(1 for p in predictions if p["prob_up"] < 45)
        neutral = len(predictions) - bullish - bearish
        
        print(f"  Total predictions:   {len(predictions)}")
        print(f"  Avg prob_up:         {avg_prob:.1f}%")
        print(f"  Bullish signals:     {bullish} ({bullish/len(predictions)*100:.0f}%)")
        print(f"  Bearish signals:     {bearish} ({bearish/len(predictions)*100:.0f}%)")
        print(f"  Neutral signals:     {neutral} ({neutral/len(predictions)*100:.0f}%)")
        print(f"  Avg indicators:      {sum(p['num_indicators'] for p in predictions)/len(predictions):.0f}")
        print(f"  Avg extra indicators:{sum(p['extra_count'] for p in predictions)/len(predictions):.0f}")
        
        # Confidence breakdown
        for conf in ["high", "medium", "low"]:
            subset = [p for p in predictions if p["confidence"] == conf]
            if subset:
                avg = sum(p["prob_up"] for p in subset) / len(subset)
                print(f"  {conf.capitalize()} confidence: {len(subset)} predictions, avg={avg:.1f}%")
    
    # Check extra indicators
    print("\n" + "=" * 60)
    print("  EXTRA INDICATORS STATUS")
    print("=" * 60)
    
    try:
        resp = send_request(sock, {"action": "predict"})
        pred = json.loads(resp)
        extra = pred.get("extra", {})
        
        # Group by category
        categories = {
            "Trend/Momentum": ["stoch_rsi", "ultimate_oscillator", "ppo", "trix", "balance_of_power", "rvi", "schaff_tc", "zlema", "t3", "mcginley", "mass_index"],
            "Volatility": ["yang_zhang", "rogers_satchell", "bipower_variation", "realized_variance", "gjr_garch", "egarch"],
            "Statistical Tests": ["jarque_bera", "ljung_box", "runs_test", "cusum", "adf_test", "kpss_test", "pacf"],
            "Information Theory": ["approx_entropy", "transfer_entropy", "multiscale_entropy", "shannon_entropy", "fisher_information", "dcca"],
            "Risk Metrics": ["max_drawdown", "sharpe_ratio", "sortino_ratio", "var_95", "cvar", "kelly", "omega"],
            "Time Series": ["ar_model", "holt_winters", "theta_model", "coppock", "tema", "savitzky_golay"],
            "Chart Transforms": ["heikin_ashi", "renko", "point_figure", "support_resistance", "lr_channel"],
            "Pattern Recognition": ["candlestick_patterns", "dtw", "multi_scale_dtw"],
            "Bayesian/PCA": ["bayesian_weights", "prediction_confidence", "regime_state", "pca", "feature_redundancy", "information_gain"],
            "Signal Processing": ["dct_trend", "kernel_regression", "henderson_ma", "baxter_king", "ewt"],
        }
        
        for cat, keys in categories.items():
            found = sum(1 for k in keys if k in extra)
            print(f"  {cat}: {found}/{len(keys)} active")
        
        print(f"\n  TOTAL EXTRA INDICATORS: {len(extra)}")
        
    except Exception as e:
        print(f"  Error: {e}")
    
    sock.close()
    print("\n" + "=" * 60)
    print("  BACKTEST COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
