#!/bin/bash
#============================================================
#  XAUUSD LIVE LOOP - Terus jalan, terus predict
#  Jalankan: bash scripts/live_loop.sh
#============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

if [ ! -S /tmp/xauusd.sock ]; then
    echo -e "${RED}ERROR: Engine not running! Start with: bash scripts/start.sh${NC}"
    exit 1
fi

echo -e "${BOLD}${CYAN}XAUUSD LIVE PREDICTION LOOP${NC}"
echo -e "${YELLOW}Press Ctrl+C to stop${NC}"
echo ""

PRED_COUNT=0
BULL_COUNT=0
BEAR_COUNT=0

while true; do
    PRED_COUNT=$((PRED_COUNT + 1))
    
    # Get prediction
    RESULT=$(echo '{"action":"predict"}' | python3 -c "
import sys, socket, json
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect('/tmp/xauusd.sock')
    s.sendall((json.dumps({'action':'predict'})+'\n').encode())
    r = b''
    while b'\n' not in r:
        chunk = s.recv(524288)
        if not chunk: break
        r += chunk
    s.close()
    d = json.loads(r.decode().strip())
    p = d.get('probability', {})
    extra = d.get('extra', {})
    prob = p.get('probability_up', 50)
    conf = p.get('confidence', '?')
    det = len(p.get('detail', []))
    ext = len(extra)
    
    # Get key signals
    regime = extra.get('regime_state', {}).get('regime_type', '?')
    kelly = extra.get('kelly', {}).get('kelly_fraction', 0)
    var95 = extra.get('var_95', {}).get('var_95', 0)
    
    print(f'{prob:.1f}|{conf}|{det}|{ext}|{regime}|{kelly:.4f}|{var95:.4f}')
except Exception as e:
    print(f'ERROR|{e}')
" 2>/dev/null)
    
    if [[ "$RESULT" == ERROR* ]]; then
        echo -e "${RED}[$(date +%H:%M:%S)] #$PRED_COUNT ERROR: $RESULT${NC}"
    else
        IFS='|' read -r PROB CONF DET EXT REGIME KELLY VAR95 <<< "$RESULT"
        
        # Color based on probability
        if (( $(echo "$PROB > 60" | bc -l 2>/dev/null || echo 0) )); then
            COLOR=$GREEN
            BULL_COUNT=$((BULL_COUNT + 1))
            SIGNAL="BULLISH ↑"
        elif (( $(echo "$PROB < 40" | bc -l 2>/dev/null || echo 0) )); then
            COLOR=$RED
            BEAR_COUNT=$((BEAR_COUNT + 1))
            SIGNAL="BEARISH ↓"
        else
            COLOR=$YELLOW
            SIGNAL="NEUTRAL →"
        fi
        
        echo -e "${COLOR}[$(date +%H:%M:%S)] #$PRED_COUNT${NC} | P(Up)=${COLOR}${PROB}%${NC} | ${CONF} | ${SIGNAL} | Regime: ${REGIME} | Kelly: ${KELLY} | VaR95: ${VAR95} | Indicators: ${DET}+${EXT}"
    fi
    
    sleep 6
done
