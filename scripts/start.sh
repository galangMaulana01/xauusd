#!/bin/bash
#============================================================
#  XAUUSD TRADING ENGINE - STARTUP SCRIPT
#  Starts Rust engine + Go web server + optional Go client
#
#  Usage: bash scripts/start.sh [OPTIONS]
#    --port N          Go server port (default: 8080)
#    --no-go-client    Skip Go mock client
#    --no-seed         Skip data seeding
#============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# ── Defaults ──
PORT=8080
NO_GO_CLIENT=false
NO_SEED=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --no-go-client) NO_GO_CLIENT=true; shift ;;
        --no-seed) NO_SEED=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ── Colors ──
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'; BOLD='\033[1m'

# ── PIDs ──
ENGINE_PID=""
GO_SERVER_PID=""
GO_CLIENT_PID=""

cleanup() {
    echo ""
    echo -e "${YELLOW}Shutting down...${NC}"
    for pid in $GO_CLIENT_PID $GO_SERVER_PID $ENGINE_PID; do
        [ -n "$pid" ] && kill "$pid" 2>/dev/null && wait "$pid" 2>/dev/null || true
    done
    rm -f /tmp/xauusd.sock
    echo -e "${GREEN}Shutdown complete.${NC}"
    exit 0
}
trap cleanup SIGINT SIGTERM

echo -e "${BOLD}${CYAN}"
echo "============================================================"
echo "  XAUUSD TRADING ENGINE"
echo "============================================================"
echo -e "${NC}"

# ── STEP 1: Build Rust engine ──
echo -e "${BLUE}[1/6]${NC} Building Rust engine..."
cargo build 2>&1 | tail -1
echo -e "  ${GREEN}✓${NC} Rust engine compiled"

# ── STEP 2: Build Go server ──
echo -e "${BLUE}[2/6]${NC} Building Go server..."
if [ -f go-server/go.mod ]; then
    (cd go-server && go build -o ../bin/go-server .) 2>&1 | tail -1
    echo -e "  ${GREEN}✓${NC} Go server compiled"
else
    echo -e "  ${RED}✗${NC} go-server/go.mod not found"
    exit 1
fi

# ── STEP 2b: Build Go client (optional) ──
if [ "$NO_GO_CLIENT" = false ] && [ -f go-client/go.mod ]; then
    (cd go-client && go build -o ../bin/go-client .) 2>/dev/null \
        && echo -e "  ${GREEN}✓${NC} Go client compiled" \
        || echo -e "  ${YELLOW}⚠${NC} Go client build skipped"
fi

# ── STEP 3: Start Rust engine ──
echo -e "${BLUE}[3/6]${NC} Starting Rust engine..."
cargo run 2>/dev/null &
ENGINE_PID=$!
for i in $(seq 1 30); do
    [ -S /tmp/xauusd.sock ] && break
    sleep 1
done
if [ -S /tmp/xauusd.sock ]; then
    echo -e "  ${GREEN}✓${NC} Rust engine running (PID $ENGINE_PID, socket /tmp/xauusd.sock)"
else
    echo -e "  ${RED}✗${NC} Engine failed to create socket!"
    kill "$ENGINE_PID" 2>/dev/null || true
    exit 1
fi

# ── STEP 4: Seed data ──
if [ "$NO_SEED" = false ]; then
    CANDLE_COUNT=$(( $(wc -c < chart/m1.bin 2>/dev/null || echo 0) / 24 ))
    if [ "$CANDLE_COUNT" -lt 1000 ]; then
        echo -e "${BLUE}[4/6]${NC} Seeding data ($CANDLE_COUNT candles → 1yr)..."
        python3 scripts/seed_data.py 2>&1 | grep -E "Seeded|Done" || true
    else
        echo -e "${BLUE}[4/6]${NC} ${GREEN}✓${NC} $CANDLE_COUNT candles loaded"
    fi
else
    echo -e "${BLUE}[4/6]${NC} ${YELLOW}⚠${NC} Seeding skipped"
fi

# ── STEP 5: Start Go web server ──
echo -e "${BLUE}[5/6]${NC} Starting Go server on port $PORT..."
./bin/go-server --port "$PORT" &
GO_SERVER_PID=$!
for i in $(seq 1 15); do
    if curl -sf "http://localhost:$PORT/api/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
if curl -sf "http://localhost:$PORT/api/health" >/dev/null 2>&1; then
    echo -e "  ${GREEN}✓${NC} Go server ready (PID $GO_SERVER_PID)"
else
    echo -e "  ${RED}✗${NC} Go server failed to start!"
    cleanup
fi

# ── STEP 5b: Start Go client (optional) ──
if [ "$NO_GO_CLIENT" = false ] && [ -f bin/go-client ]; then
    ./bin/go-client --exchange mock &
    GO_CLIENT_PID=$!
    echo -e "  ${GREEN}✓${NC} Go client running (PID $GO_CLIENT_PID)"
fi

# ── STEP 6: Summary ──
echo -e "${BLUE}[6/6]${NC} Ready."
echo ""
echo -e "${BOLD}${GREEN}============================================================${NC}"
echo -e "${BOLD}${GREEN}  ALL SERVICES RUNNING${NC}"
echo -e "${BOLD}${GREEN}============================================================${NC}"
echo ""
echo -e "  ${CYAN}Rust Engine:${NC}  PID $ENGINE_PID  →  /tmp/xauusd.sock"
echo -e "  ${CYAN}Go Server:${NC}    PID $GO_SERVER_PID  →  http://localhost:$PORT"
[ -n "$GO_CLIENT_PID" ] && echo -e "  ${CYAN}Go Client:${NC}    PID $GO_CLIENT_PID  →  mock exchange"
echo ""
echo -e "  ${BOLD}Dashboard:${NC}  http://localhost:$PORT"
echo ""
echo -e "  ${YELLOW}Press Ctrl+C to stop all services${NC}"
echo ""

# ── Wait ──
wait
