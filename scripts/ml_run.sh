#!/bin/bash
#============================================================
#  XAUUSD ML PIPELINE - Run All Analysis
#  Jalankan: bash scripts/ml_run.sh
#============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR/ml"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

echo -e "${BOLD}${CYAN}"
echo "============================================================"
echo "  XAUUSD ML PIPELINE - FULL ANALYSIS"
echo "============================================================"
echo -e "${NC}"

# Check engine
if [ ! -S /tmp/xauusd.sock ]; then
    echo -e "${RED}ERROR: Engine not running!${NC}"
    echo "Start it first: cd /root/xauusd && python3 start.py"
    exit 1
fi

echo -e "${GREEN}Engine detected at /tmp/xauusd.sock${NC}"
echo ""

# Step 1: Feature Analysis
echo -e "${BLUE}[1/5]${NC} Feature Analysis..."
python3 feature_analysis.py 2>&1 | tail -10
echo ""

# Step 2: Ensemble Optimization
echo -e "${BLUE}[2/5]${NC} Ensemble Optimization..."
python3 ensemble_optimizer.py 2>&1 | tail -10
echo ""

# Step 3: Weight Optimization
echo -e "${BLUE}[3/5]${NC} Weight Optimization..."
python3 weight_optimizer.py 2>&1 | tail -10
echo ""

# Step 4: Walk-Forward Backtest
echo -e "${BLUE}[4/5]${NC} Walk-Forward Backtest..."
python3 walk_forward.py 2>&1 | tail -15
echo ""

# Step 5: Advanced Backtest
echo -e "${BLUE}[5/5]${NC} Advanced Backtest..."
python3 backtest_advanced.py 2>&1 | tail -15
echo ""

echo -e "${BOLD}${GREEN}"
echo "============================================================"
echo "  ML PIPELINE COMPLETE!"
echo "============================================================"
echo -e "${NC}"

# Show results
if [ -d results ]; then
    echo -e "${CYAN}Results saved in ml/results/:${NC}"
    ls -la results/*.json 2>/dev/null || echo "  (no JSON results yet)"
fi
