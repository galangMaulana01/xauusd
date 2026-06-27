package main

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	version       = "0.1.0"
	indicators    = 152
	tests         = 113
	socketPath    = "/tmp/xauusd.sock"
	wsMagic       = "258EAFA5-E914-47DA-A5CB-8645-A01D09D67B90"
	candleDataPath = "chart/m1.bin"
	candleSize     = 24
	maxWSFrameSize = 1 << 20 // 1 MiB max WebSocket frame payload
	wsIdleTimeout  = 60 * time.Second
)

var dashboardDir string

func init() {
	// Resolve dashboard dir relative to executable location
	exe, err := os.Executable()
	if err == nil {
		dashboardDir = filepath.Join(filepath.Dir(exe), "..", "dashboard")
	} else {
		dashboardDir = "dashboard"
	}
	// If dashboard dir doesn't exist relative to exe, try cwd
	if _, err := os.Stat(filepath.Join(dashboardDir, "index.html")); err != nil {
		dashboardDir = "dashboard"
	}
}

var startTime time.Time

// shutdownOnce ensures we only close the broadcast stop channel once.
var (
	shutdownOnce sync.Once
	broadcastStop chan struct{}
)

// WebSocket client tracking
type wsClient struct {
	conn    net.Conn
	mu      sync.Mutex
	closeCh chan struct{} // closed when this client's read loop exits
}

var (
	wsClients   = make(map[*wsClient]bool)
	wsClientsMu sync.RWMutex
)

// sendEngineRequest sends a JSON request to the Rust engine Unix socket and returns raw response bytes
func sendEngineRequest(reqJSON []byte) ([]byte, error) {
	conn, err := net.DialTimeout("unix", socketPath, 5*time.Second)
	if err != nil {
		return nil, fmt.Errorf("engine socket: %w", err)
	}
	defer conn.Close()

	conn.SetDeadline(time.Now().Add(10 * time.Second))

	// Send request with newline terminator
	_, err = conn.Write(append(reqJSON, '\n'))
	if err != nil {
		return nil, fmt.Errorf("engine write: %w", err)
	}

	// Read response until newline
	reader := bufio.NewReader(conn)
	line, err := reader.ReadBytes('\n')
	if err != nil && err != io.EOF {
		return nil, fmt.Errorf("engine read: %w", err)
	}

	return line, nil
}

// CORS middleware
func corsMiddleware(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}
		next(w, r)
	}
}

// loggingMiddleware wraps a handler with request logging
func loggingMiddleware(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		next(w, r)
		log.Printf("[%s] %s %s %s", time.Now().Format("2006-01-02 15:04:05"), r.Method, r.URL.Path, time.Since(start))
	}
}

// --- HTTP Handlers ---

// handleIndex serves the dashboard HTML
func handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	http.ServeFile(w, r, filepath.Join(dashboardDir, "index.html"))
}

// handlePredict bridges to Rust engine
func handlePredict(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	resp, err := sendEngineRequest([]byte(`{"action":"predict"}`))
	if err != nil {
		w.WriteHeader(http.StatusBadGateway)
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}

	// Parse, transform to flat format, then re-serialize
	var raw map[string]interface{}
	if json.Unmarshal(resp, &raw) == nil {
		flat := transformPrediction(raw)
		json.NewEncoder(w).Encode(flat)
	} else {
		w.Write(resp)
	}
}

// handleHistory bridges to Rust engine
func handleHistory(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	limitStr := r.URL.Query().Get("limit")
	limit := 1000
	if limitStr != "" {
		parsed, err := strconv.Atoi(limitStr)
		if err != nil || parsed < 0 {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(map[string]string{"error": "limit must be a non-negative integer"})
			return
		}
		if parsed > 10000 {
			parsed = 10000
		}
		limit = parsed
	}

	reqJSON, _ := json.Marshal(map[string]interface{}{"action": "history", "limit": limit})
	resp, err := sendEngineRequest(reqJSON)
	if err != nil {
		w.WriteHeader(http.StatusBadGateway)
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}

	transformed := transformHistoryCandles(resp)
	w.Write(transformed)
}

// handleHealth checks engine socket and data file
func handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	engineOk := false
	candles := 0
	uptime := int(time.Since(startTime).Seconds())

	// Check engine socket
	conn, err := net.DialTimeout("unix", socketPath, 2*time.Second)
	if err == nil {
		engineOk = true
		conn.Close()
	}

	// Check candle data file (try project-root-relative path first)
	for _, tryPath := range []string{candleDataPath, filepath.Join("..", candleDataPath)} {
		if info, err := os.Stat(tryPath); err == nil {
			candles = int(info.Size()) / candleSize
			break
		}
	}

	json.NewEncoder(w).Encode(map[string]interface{}{
		"engine":     engineOk,
		"data_feed":  engineOk,
		"go_client":  true,
		"candles":    candles,
		"uptime":     uptime,
	})
}

// handleStatus returns system status
func handleStatus(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"version":    version,
		"indicators": indicators,
		"tests":      tests,
	})
}

// --- WebSocket Implementation (RFC 6455) ---

const (
	wsOpcodeContinuation = 0x0
	wsOpcodeText         = 0x1
	wsOpcodeClose        = 0x8
	wsOpcodePing         = 0x9
	wsOpcodePong         = 0xA
)

// wsReadFrame reads one WebSocket frame from the reader
func wsReadFrame(rd io.Reader) (opcode byte, payload []byte, err error) {
	header := make([]byte, 2)
	if _, err = io.ReadFull(rd, header); err != nil {
		return
	}

	// RFC 6455 §5.2: server MUST close connection if client frame is not masked
	masked := (header[1] & 0x80) != 0
	if !masked {
		err = fmt.Errorf("unmasked client frame")
		return
	}

	opcode = header[0] & 0x0F
	length := uint64(header[1] & 0x7F)

	switch length {
	case 126:
		ext := make([]byte, 2)
		if _, err = io.ReadFull(rd, ext); err != nil {
			return
		}
		length = uint64(binary.BigEndian.Uint16(ext))
	case 127:
		ext := make([]byte, 8)
		if _, err = io.ReadFull(rd, ext); err != nil {
			return
		}
		length = binary.BigEndian.Uint64(ext)
		// Reject frames with the MSB set (RFC 6455 §5.2)
		if length&(1<<63) != 0 {
			err = fmt.Errorf("invalid frame length: MSB set")
			return
		}
	}

	// Protect against OOM from malicious/buggy frames
	if length > maxWSFrameSize {
		err = fmt.Errorf("frame too large: %d bytes (max %d)", length, maxWSFrameSize)
		return
	}

	var mask [4]byte
	if _, err = io.ReadFull(rd, mask[:]); err != nil {
		return
	}

	payload = make([]byte, length)
	if length > 0 {
		if _, err = io.ReadFull(rd, payload); err != nil {
			return
		}
		for i := range payload {
			payload[i] ^= mask[i%4]
		}
	}
	return
}

// wsWriteFrame writes a WebSocket frame to the connection (server→client, no mask)
func wsWriteFrame(conn net.Conn, opcode byte, payload []byte) error {
	var header []byte
	header = append(header, opcode|0x80) // FIN + opcode

	length := uint64(len(payload))
	switch {
	case length <= 125:
		header = append(header, byte(length))
	case length <= 65535:
		header = append(header, 126)
		ext := make([]byte, 2)
		binary.BigEndian.PutUint16(ext, uint16(length))
		header = append(header, ext...)
	default:
		header = append(header, 127)
		ext := make([]byte, 8)
		binary.BigEndian.PutUint64(ext, length)
		header = append(header, ext...)
	}

	if _, err := conn.Write(header); err != nil {
		return err
	}
	if _, err := conn.Write(payload); err != nil {
		return err
	}
	return nil
}

// wsWriteText sends a text frame
func wsWriteText(conn net.Conn, text string) error {
	return wsWriteFrame(conn, wsOpcodeText, []byte(text))
}

// wsWritePing sends a ping frame
func wsWritePing(conn net.Conn) error {
	return wsWriteFrame(conn, wsOpcodePing, []byte("ping"))
}

// wsWriteClose sends a close frame
func wsWriteClose(conn net.Conn) error {
	// Close frame with status 1000 (normal closure)
	payload := make([]byte, 2)
	binary.BigEndian.PutUint16(payload, 1000)
	return wsWriteFrame(conn, wsOpcodeClose, payload)
}

// handleWebSocket upgrades HTTP to WebSocket
func handleWebSocket(w http.ResponseWriter, r *http.Request) {
	if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
		http.Error(w, "expected websocket upgrade", http.StatusBadRequest)
		return
	}

	// Compute accept key
	key := r.Header.Get("Sec-WebSocket-Key")
	if key == "" {
		http.Error(w, "missing Sec-WebSocket-Key", http.StatusBadRequest)
		return
	}

	h := sha1.New()
	h.Write([]byte(key + wsMagic))
	acceptKey := base64.StdEncoding.EncodeToString(h.Sum(nil))

	// Hijack the connection
	hj, ok := w.(http.Hijacker)
	if !ok {
		http.Error(w, "hijacking not supported", http.StatusInternalServerError)
		return
	}

	conn, buf, err := hj.Hijack()
	if err != nil {
		http.Error(w, "hijack failed", http.StatusInternalServerError)
		return
	}

	// Send upgrade response
	response := "HTTP/1.1 101 Switching Protocols\r\n" +
		"Upgrade: websocket\r\n" +
		"Connection: Upgrade\r\n" +
		"Sec-WebSocket-Accept: " + acceptKey + "\r\n\r\n"
	buf.WriteString(response)
	buf.Flush()

	// Register client
	client := &wsClient{conn: conn, closeCh: make(chan struct{})}
	wsClientsMu.Lock()
	wsClients[client] = true
	wsClientsMu.Unlock()

	log.Printf("[WS] Client connected from %s", conn.RemoteAddr())

	// Set initial idle read deadline
	conn.SetReadDeadline(time.Now().Add(wsIdleTimeout))

	// Create a combined reader: buf.Reader (may have buffered data) then conn
	rd := io.MultiReader(buf.Reader, conn)

	// Read loop (handles ping/pong/close) — runs in this goroutine
	// so handleWebSocket blocks until the connection is closed.
	for {
		opcode, _, readErr := wsReadFrame(rd)
		if readErr != nil {
			break
		}
		switch opcode {
		case wsOpcodePong:
			conn.SetReadDeadline(time.Now().Add(wsIdleTimeout))
		case wsOpcodeClose:
			// Echo close frame per RFC 6455 §5.5.1
			client.mu.Lock()
			wsWriteClose(conn)
			client.mu.Unlock()
			goto cleanup
		case wsOpcodePing:
			client.mu.Lock()
			wsWriteFrame(conn, wsOpcodePong, []byte("pong"))
			client.mu.Unlock()
		}
	}

cleanup:
	close(client.closeCh)
	wsClientsMu.Lock()
	delete(wsClients, client)
	wsClientsMu.Unlock()
	conn.Close()
	log.Printf("[WS] Client disconnected: %s", conn.RemoteAddr())
}

// transformPrediction flattens the Rust engine's nested Predictions JSON into
// the flat format the dashboard expects:
//   { probability_up, confidence, regime, signals_top5, risk, ...extra }
func transformPrediction(raw map[string]interface{}) map[string]interface{} {
	out := make(map[string]interface{})

	// Copy all top-level fields first (so extra raw data is preserved for other consumers)
	for k, v := range raw {
		out[k] = v
	}

	// Flatten probability sub-object
	if prob, ok := raw["probability"].(map[string]interface{}); ok {
		if v, ok := prob["probability_up"]; ok {
			out["probability_up"] = v
		}
		if v, ok := prob["confidence"]; ok {
			out["confidence"] = v
		}
		if v, ok := prob["overall_score"]; ok {
			out["overall_score"] = v
		}
		if v, ok := prob["max_score"]; ok {
			out["max_score"] = v
		}
		// Transform detail array into signals_top5 (top 5 by |score|)
		if detail, ok := prob["detail"].([]interface{}); ok && len(detail) > 0 {
			// Sort by absolute score descending
			sorted := make([]interface{}, len(detail))
			copy(sorted, detail)
			for i := 0; i < len(sorted); i++ {
				for j := i + 1; j < len(sorted); j++ {
					si, _ := sorted[i].(map[string]interface{})
					sj, _ := sorted[j].(map[string]interface{})
					ai := abs64(si["score"])
					aj := abs64(sj["score"])
					if aj > ai {
						sorted[i], sorted[j] = sorted[j], sorted[i]
					}
				}
			}
			limit := 5
			if len(sorted) < limit {
				limit = len(sorted)
			}
			signals := make([]interface{}, limit)
			for i := 0; i < limit; i++ {
				s, _ := sorted[i].(map[string]interface{})
				signals[i] = map[string]interface{}{
					"name":   s["indicator"],
					"score":  s["score"],
					"signal": s["signal"],
				}
			}
			out["signals_top5"] = signals
		}
	}

	// Flatten extra sub-object
	if extra, ok := raw["extra"].(map[string]interface{}); ok {
		// Regime
		if rs, ok := extra["regime_state"].(map[string]interface{}); ok {
			if regime, ok := rs["regime"]; ok {
				out["regime"] = regime
			}
		}

		// Risk metrics
		risk := make(map[string]interface{})
		if v, ok := extractValue(extra, "var_95"); ok {
			risk["var_95"] = v
		}
		if kf, ok := extra["kelly"].(map[string]interface{}); ok {
			if v, ok := kf["kelly_fraction"]; ok {
				risk["kelly"] = v
			}
		}
		if v, ok := extractValue(extra, "sharpe_ratio"); ok {
			risk["sharpe"] = v
		}
		if v, ok := extractValue(extra, "max_drawdown"); ok {
			risk["max_drawdown"] = v
		}
		if len(risk) > 0 {
			out["risk"] = risk
		}
	}

	return out
}

func abs64(v interface{}) float64 {
	switch n := v.(type) {
	case float64:
		if n < 0 {
			return -n
		}
		return n
	default:
		return 0
	}
}

// extractValue tries to get a numeric value from an extra entry.
// The entry may be a plain number or an object with a "value" or first numeric field.
func extractValue(extra map[string]interface{}, key string) (float64, bool) {
	v, ok := extra[key]
	if !ok {
		return 0, false
	}
	switch val := v.(type) {
	case float64:
		return val, true
	case map[string]interface{}:
		// Try common field names
		for _, k := range []string{"value", "ratio", "drawdown", "var", "sharpe", "stat", "statistic"} {
			if f, ok := val[k].(float64); ok {
				return f, true
			}
		}
	}
	return 0, false
}

// transformHistoryCandles adds a "time" field (from "timestamp") for dashboard compatibility.
func transformHistoryCandles(raw []byte) []byte {
	var candles []map[string]interface{}
	if err := json.Unmarshal(raw, &candles); err != nil {
		return raw
	}
	for i := range candles {
		if ts, ok := candles[i]["timestamp"]; ok {
			candles[i]["time"] = ts
		}
	}
	out, err := json.Marshal(candles)
	if err != nil {
		return raw
	}
	return out
}

// broadcastLoop sends lightweight predictions to all WebSocket clients every 6 seconds
func broadcastLoop() {
	ticker := time.NewTicker(6 * time.Second)
	pingTicker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()
	defer pingTicker.Stop()

	for {
		select {
		case <-broadcastStop:
			return
		case <-ticker.C:
			// Fetch prediction from engine
			resp, err := sendEngineRequest([]byte(`{"action":"predict"}`))
			if err != nil {
				continue
			}

			// Parse to transform and build broadcast message
			var prediction map[string]interface{}
			if json.Unmarshal(resp, &prediction) != nil {
				continue
			}

			// Transform nested Rust response to flat dashboard format
			flat := transformPrediction(prediction)

			// Build LIGHTWEIGHT summary for WebSocket (not full data)
			summary := map[string]interface{}{
				"probability_up": flat["probability_up"],
				"confidence":     flat["confidence"],
				"regime":         flat["regime"],
				"signals_top5":   flat["signals_top5"],
				"risk":           flat["risk"],
				"max_score":      flat["max_score"],
				"overall_score":  flat["overall_score"],
			}

			msg := map[string]interface{}{
				"type": "prediction",
				"data": summary,
			}
			msgBytes, _ := json.Marshal(msg)
			msgStr := string(msgBytes)

			wsClientsMu.RLock()
			clients := make([]*wsClient, 0, len(wsClients))
			for c := range wsClients {
				clients = append(clients, c)
			}
			wsClientsMu.RUnlock()

			for _, c := range clients {
				c.mu.Lock()
				err := wsWriteText(c.conn, msgStr)
				c.mu.Unlock()
				if err != nil {
					// Force-close to trigger read loop cleanup
					c.conn.Close()
				}
			}

		case <-pingTicker.C:
			wsClientsMu.RLock()
			clients := make([]*wsClient, 0, len(wsClients))
			for c := range wsClients {
				clients = append(clients, c)
			}
			wsClientsMu.RUnlock()

			for _, c := range clients {
				c.mu.Lock()
				err := wsWritePing(c.conn)
				c.mu.Unlock()
				if err != nil {
					c.conn.Close()
				}
			}
		}
	}
}

func main() {
	port := flag.Int("port", 8080, "server port")
	flag.Parse()

	startTime = time.Now()
	broadcastStop = make(chan struct{})

	mux := http.NewServeMux()

	// API endpoints (with CORS)
	mux.HandleFunc("/api/predict", loggingMiddleware(corsMiddleware(handlePredict)))
	mux.HandleFunc("/api/history", loggingMiddleware(corsMiddleware(handleHistory)))
	mux.HandleFunc("/api/health", loggingMiddleware(corsMiddleware(handleHealth)))
	mux.HandleFunc("/api/status", loggingMiddleware(corsMiddleware(handleStatus)))

	// WebSocket endpoint
	mux.HandleFunc("/ws", loggingMiddleware(handleWebSocket))

	// Static files: serve dashboard
	mux.HandleFunc("/", loggingMiddleware(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" {
			handleIndex(w, r)
			return
		}
		// Clean the path and ensure it stays under dashboardDir
		cleaned := filepath.Clean(r.URL.Path)
		// Reject path traversal attempts
		if strings.Contains(cleaned, "..") {
			http.NotFound(w, r)
			return
		}
		path := filepath.Join(dashboardDir, cleaned)
		if _, err := os.Stat(path); err == nil {
			http.ServeFile(w, r, path)
			return
		}
		http.NotFound(w, r)
	}))

	addr := fmt.Sprintf(":%d", *port)
	srv := &http.Server{
		Addr:    addr,
		Handler: mux,
	}

	// Start broadcast goroutine
	go broadcastLoop()

	// Graceful shutdown
	done := make(chan os.Signal, 1)
	signal.Notify(done, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		<-done
		log.Printf("[SERVER] Shutting down gracefully...")
		// Stop broadcast loop
		shutdownOnce.Do(func() { close(broadcastStop) })
		// Close all WebSocket clients
		wsClientsMu.Lock()
		for c := range wsClients {
			c.conn.Close()
		}
		wsClientsMu.Unlock()
		// Give the server a moment to drain, then force-close
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		srv.Shutdown(ctx)
	}()

	log.Printf("[SERVER] XAUUSD Trading Server v%s starting on %s", version, addr)
	log.Printf("[SERVER] Dashboard: http://localhost%s/", addr)
	log.Printf("[SERVER] WebSocket: ws://localhost%s/ws", addr)
	log.Printf("[SERVER] Engine socket: %s", socketPath)

	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("[SERVER] Fatal: %v", err)
	}
}
