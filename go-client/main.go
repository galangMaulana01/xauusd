package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"net"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"
)

// Config holds application configuration.
type Config struct {
	Exchange            string `json:"exchange"`
	ExchangeEndpoint    string `json:"exchange_endpoint"`
	SocketPath          string `json:"socket_path"`
	Pair                string `json:"pair"`
	TickIntervalMs      int    `json:"tick_interval_ms"`
	SeedCount           int    `json:"seed_count"`
	PredictEveryNTicks  int    `json:"predict_every_n_ticks"`
	LogLevel            string `json:"log_level"`
	MockBasePrice       float64 `json:"mock_base_price"`
	ReconnectDelayMs    int    `json:"reconnect_delay_ms"`
	MaxReconnectAttempts int   `json:"max_reconnect_attempts"`
}

// Message sent to the Rust engine over the Unix socket.
type Message struct {
	Action    string  `json:"action"`
	Price     float64 `json:"price,omitempty"`
	Timestamp int64   `json:"timestamp,omitempty"`
}

// Metrics tracks operational statistics.
type Metrics struct {
	mu             sync.Mutex
	TicksSent      int64
	Reconnections  int64
	Errors         int64
	PredictionsReq int64
	StartTime      time.Time
}

func (m *Metrics) IncrTicks() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.TicksSent++
}

func (m *Metrics) IncrReconnects() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Reconnections++
}

func (m *Metrics) IncrErrors() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Errors++
}

func (m *Metrics) IncrPredictions() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.PredictionsReq++
}

func (m *Metrics) String() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	elapsed := time.Since(m.StartTime).Truncate(time.Second)
	return fmt.Sprintf("ticks=%d reconnections=%d errors=%d predictions=%d uptime=%s",
		m.TicksSent, m.Reconnections, m.Errors, m.PredictionsReq, elapsed)
}

// client wraps the Unix-socket connection with reconnect logic.
type client struct {
	mu       sync.Mutex
	conn     net.Conn
	path     string
	metrics  *Metrics
	maxRetry int
	retryMs  int
}

func newClient(path string, metrics *Metrics, maxRetry, retryMs int) *client {
	return &client{
		path:     path,
		metrics:  metrics,
		maxRetry: maxRetry,
		retryMs:  retryMs,
	}
}

func (c *client) send(msg Message) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Always use a fresh connection (engine closes after each request)
	if c.conn != nil {
		c.conn.Close()
		c.conn = nil
	}
	if err := c.connect(); err != nil {
		return fmt.Errorf("connect: %w", err)
	}

	data, err := json.Marshal(msg)
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}
	data = append(data, '\n')

	_, err = c.conn.Write(data)
	if err != nil {
		c.metrics.IncrErrors()
		c.conn.Close()
		c.conn = nil
		return fmt.Errorf("write: %w", err)
	}
	return nil
}

func (c *client) connect() error {
	attempts := 0
	for {
		conn, err := net.DialTimeout("unix", c.path, 5*time.Second)
		if err == nil {
			c.conn = conn
			c.metrics.IncrReconnects()
			log.Printf("connected to %s", c.path)
			return nil
		}
		attempts++
		if c.maxRetry > 0 && attempts >= c.maxRetry {
			return fmt.Errorf("max reconnect attempts (%d) reached: %w", c.maxRetry, err)
		}
		log.Printf("connect attempt %d failed: %v, retrying in %dms", attempts, err, c.retryMs)
		time.Sleep(time.Duration(c.retryMs) * time.Millisecond)
	}
}

func (c *client) close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.conn != nil {
		c.conn.Close()
		c.conn = nil
	}
}

// mockTick returns a random-walk price clamped to ±maxDrift of center.
func mockTick(base *float64, center, maxDrift float64) float64 {
	delta := rand.NormFloat64() * 2.0 // ~$2 std-dev
	*base += delta
	*base = math.Max(center-maxDrift, math.Min(center+maxDrift, *base))
	return math.Round(*base*100) / 100
}

// loadConfig reads config from file, applies defaults.
func loadConfig(path string) (*Config, error) {
	cfg := &Config{
		Exchange:            "mock",
		ExchangeEndpoint:    "",
		SocketPath:          "/tmp/xauusd.sock",
		Pair:                "xauusd",
		TickIntervalMs:      1000,
		SeedCount:           60,
		PredictEveryNTicks:  30,
		LogLevel:            "info",
		MockBasePrice:       3350.0,
		ReconnectDelayMs:    5000,
		MaxReconnectAttempts: 0,
	}

	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			log.Printf("config file %s not found, using defaults", path)
			return cfg, nil
		}
		return nil, fmt.Errorf("read config: %w", err)
	}
	if err := json.Unmarshal(data, cfg); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	return cfg, nil
}

// seedHistorical sends a burst of mock historical candles.
func seedHistorical(c *client, count int, basePrice, maxDrift float64) {
	log.Printf("seeding %d historical candles", count)
	base := basePrice
	for i := count; i > 0; i-- {
		ts := time.Now().Add(-time.Duration(i) * time.Minute).UnixMilli()
		price := mockTick(&base, basePrice, maxDrift)
		msg := Message{Action: "tick", Price: price, Timestamp: ts}
		if err := c.send(msg); err != nil {
			log.Printf("seed error: %v", err)
			return
		}
	}
	log.Println("seed complete")
}

// requestPrediction asks the Rust engine for a prediction.
func requestPrediction(c *client) {
	msg := Message{Action: "predict", Timestamp: time.Now().UnixMilli()}
	if err := c.send(msg); err != nil {
		log.Printf("predict error: %v", err)
		// Note: send() already called IncrErrors() on write failure
	} else {
		c.metrics.IncrPredictions()
		log.Println("predict request sent")
	}
}

func main() {
	configFile := flag.String("config", "config.json", "Path to config file")
	exchangeFlag := flag.String("exchange", "", "Exchange to use (binance, mock) - overrides config")
	pairFlag := flag.String("pair", "", "Trading pair (e.g. xauusd) - overrides config")
	socketFlag := flag.String("socket", "", "Unix socket path - overrides config")
	flag.Parse()

	cfg, err := loadConfig(*configFile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR loading config: %v\n", err)
		os.Exit(1)
	}

	// Apply CLI overrides.
	if *exchangeFlag != "" {
		cfg.Exchange = *exchangeFlag
	}
	if *pairFlag != "" {
		cfg.Pair = *pairFlag
	}
	if *socketFlag != "" {
		cfg.SocketPath = *socketFlag
	}

	// Configure logging.
	log.SetFlags(log.Ldate | log.Ltime | log.Lmicroseconds)
	log.Printf("xauusd client starting | exchange=%s pair=%s socket=%s",
		cfg.Exchange, cfg.Pair, cfg.SocketPath)

	metrics := &Metrics{StartTime: time.Now()}
	c := newClient(cfg.SocketPath, metrics, cfg.MaxReconnectAttempts, cfg.ReconnectDelayMs)
	defer c.close()

	// Graceful shutdown on SIGINT / SIGTERM.
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	// Seed historical data first (mock mode only).
	if cfg.Exchange == "mock" {
		seedHistorical(c, cfg.SeedCount, cfg.MockBasePrice, 50.0)
	}

	// Tick loop.
	tickInterval := time.Duration(cfg.TickIntervalMs) * time.Millisecond
	ticker := time.NewTicker(tickInterval)
	defer ticker.Stop()

	base := cfg.MockBasePrice
	tickCount := 0

	// Periodic metrics logging.
	metricsTicker := time.NewTicker(60 * time.Second)
	defer metricsTicker.Stop()

	for {
		select {
		case <-sigCh:
			log.Printf("shutting down | %s", metrics.String())
			return
		case <-metricsTicker.C:
			log.Printf("metrics | %s", metrics.String())
		case t := <-ticker.C:
			var price float64
			if cfg.Exchange == "mock" {
				price = mockTick(&base, cfg.MockBasePrice, 50.0)
			} else {
				// Real exchange mode: placeholder for websocket feed.
				// For now, log that we need a real exchange implementation.
				log.Printf("exchange %s not implemented yet, using mock", cfg.Exchange)
				price = mockTick(&base, cfg.MockBasePrice, 50.0)
			}

			msg := Message{
				Action:    "tick",
				Price:     price,
				Timestamp: t.UnixMilli(),
			}
			if err := c.send(msg); err != nil {
				log.Printf("tick error: %v", err)
				metrics.IncrErrors()
			} else {
				metrics.IncrTicks()
				if cfg.LogLevel == "debug" || tickCount%10 == 0 {
					log.Printf("tick #%d: %.2f", tickCount, price)
				}
			}
			tickCount++

			// Request a prediction every N ticks.
			if cfg.PredictEveryNTicks > 0 && tickCount%cfg.PredictEveryNTicks == 0 {
				requestPrediction(c)
			}
		}
	}
}
