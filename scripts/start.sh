#!/bin/bash
#============================================================
#  XAUUSD TRADING ENGINE - STARTUP SCRIPT (Python-only)
#  Starts unified Python server (engine + HTTP + WebSocket + Deriv)
#
#  Usage: bash scripts/start.sh [OPTIONS]
#    --port N          Server port (default: 8080)
#    --no-deriv        Skip Deriv WebSocket bridge
#    --no-seed         Skip data seeding
#============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# ── Defaults ──
PORT=8080
NO_DERIV=false
NO_SEED=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --no-deriv) NO_DERIV=true; shift ;;
        --no-seed) NO_SEED=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ── Colors ──
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'; BOLD='\033[1m'

# ── PID ──
SERVER_PID=""

cleanup() {
    echo ""
    echo -e "${YELLOW}Shutting down...${NC}"
    [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null || true
    rm -f /tmp/xauusd.sock
    echo -e "${GREEN}Shutdown complete.${NC}"
    exit 0
}
trap cleanup SIGINT SIGTERM

echo -e "${BOLD}${CYAN}"
echo "============================================================"
echo "  XAUUSD TRADING ENGINE (Python)"
echo "============================================================"
echo -e "${NC}"

# ── STEP 1: Seed data ──
if [ "$NO_SEED" = false ]; then
    CANDLE_COUNT=$(( $(wc -c < chart/m1.bin 2>/dev/null || echo 0) / 24 ))
    if [ "$CANDLE_COUNT" -lt 1000 ]; then
        echo -e "${BLUE}[1/2]${NC} Seeding data ($CANDLE_COUNT candles → 1yr)..."
        python3 scripts/seed_data.py 2>&1 | grep -E "Seeded|Done" || true
    else
        echo -e "${BLUE}[1/2]${NC} ${GREEN}✓${NC} $CANDLE_COUNT candles loaded"
    fi
else
    echo -e "${BLUE}[1/2]${NC} ${YELLOW}⚠${NC} Seeding skipped"
fi

# ── STEP 2: Start unified server ──
echo -e "${BLUE}[2/2]${NC} Starting unified server on port $PORT..."

ARGS="--port $PORT"
[ "$NO_DERIV" = true ] && ARGS="$ARGS --no-deriv"

python3 start.py $ARGS &
SERVER_PID=$!

# Wait for server to be ready
for i in $(seq 1 30); do
    if curl -sf "http://localhost:$PORT/api/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if curl -sf "http://localhost:$PORT/api/health" >/dev/null 2>&1; then
    echo -e "  ${GREEN}✓${NC} Server ready (PID $SERVER_PID)"
else
    echo -e "  ${RED}✗${NC} Server failed to start!"
    cleanup
fi

# ── Summary ──
echo ""
echo -e "${BOLD}${GREEN}============================================================${NC}"
echo -e "${BOLD}${GREEN}  ALL SERVICES RUNNING${NC}"
echo -e "${BOLD}${GREEN}============================================================${NC}"
echo ""
echo -e "  ${CYAN}Engine:${NC}     PID $SERVER_PID  →  /tmp/xauusd.sock"
echo -e "  ${CYAN}HTTP:${NC}       http://localhost:$PORT"
echo -e "  ${CYAN}WebSocket:${NC}  ws://localhost:$PORT/ws"
echo ""
echo -e "  ${BOLD}Dashboard:${NC}  http://localhost:$PORT"
echo ""
echo -e "  ${YELLOW}Press Ctrl+C to stop${NC}"
echo ""

# ── Wait ──
wait
