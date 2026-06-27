package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"net"
	"os"
	"strings"
	"time"
)

// Candle from the engine's "history" action.
type HistoryCandle struct {
	Timestamp int64   `json:"timestamp"`
	Open      float64 `json:"open"`
	High      float64 `json:"high"`
	Low       float64 `json:"low"`
	Close     float64 `json:"close"`
}

// Request to engine.
type Request struct {
	Action    string  `json:"action"`
	Price     float64 `json:"price,omitempty"`
	Timestamp int64   `json:"timestamp,omitempty"`
	Limit     int     `json:"limit,omitempty"`
}

// ProbabilityScore from engine prediction.
type ProbabilityScore struct {
	OverallScore float64 `json:"overall_score"`
	MaxScore     float64 `json:"max_score"`
	ProbabilityUp float64 `json:"probability_up"`
	Confidence   string  `json:"confidence"`
}

// Prediction response from engine.
type Prediction struct {
	LinearRegression interface{}        `json:"linear_regression"`
	Probability      *ProbabilityScore  `json:"probability"`
	// We only care about probability field; the rest are ignored.
}

// Stats tracks backtesting statistics.
type Stats struct {
	Total         int
	Correct       int
	TotalPnL      float64
	MaxConsecWins int
	MaxConsecLoss int
	CurrentWins   int
	CurrentLoss   int
	// By confidence bucket
	LowTotal      int
	LowCorrect    int
	MediumTotal   int
	MediumCorrect int
	HighTotal     int
	HighCorrect   int
}

// connectAndSend opens a new connection, sends one request, reads one response, closes.
func connectAndSend(socketPath string, req Request) ([]byte, error) {
	conn, err := net.DialTimeout("unix", socketPath, 5*time.Second)
	if err != nil {
		return nil, fmt.Errorf("connect: %w", err)
	}
	defer conn.Close()

	data, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("marshal: %w", err)
	}
	data = append(data, '\n')

	if _, err := conn.Write(data); err != nil {
		return nil, fmt.Errorf("write: %w", err)
	}

	// Set read deadline to avoid hanging.
	conn.SetReadDeadline(time.Now().Add(10 * time.Second))

	reader := bufio.NewReader(conn)
	line, err := reader.ReadString('\n')
	if err != nil {
		return nil, fmt.Errorf("read: %w", err)
	}
	return []byte(strings.TrimSpace(line)), nil
}

// requestHistory fetches candle history from the engine.
func requestHistory(socketPath string, limit int) ([]HistoryCandle, error) {
	raw, err := connectAndSend(socketPath, Request{Action: "history", Limit: limit})
	if err != nil {
		return nil, err
	}
	var candles []HistoryCandle
	if err := json.Unmarshal(raw, &candles); err != nil {
		return nil, fmt.Errorf("unmarshal history: %w (raw: %s)", err, string(raw))
	}
	return candles, nil
}

// sendTick sends a single tick to the engine.
func sendTick(socketPath string, price float64, ts int64) error {
	_, err := connectAndSend(socketPath, Request{
		Action:    "tick",
		Price:     price,
		Timestamp: ts,
	})
	return err
}

// requestPrediction asks the engine for a prediction.
func requestPrediction(socketPath string) (*Prediction, error) {
	raw, err := connectAndSend(socketPath, Request{Action: "predict"})
	if err != nil {
		return nil, err
	}
	var pred Prediction
	if err := json.Unmarshal(raw, &pred); err != nil {
		return nil, fmt.Errorf("unmarshal predict: %w (raw: %s)", err, string(raw))
	}
	return &pred, nil
}

// getDirection returns "bullish" or "bearish" based on probability_up.
func getDirection(probUp float64) string {
	if probUp >= 0.5 {
		return "bullish"
	}
	return "bearish"
}

// getConfidenceLevel maps probability_up deviation from 0.5 into a bucket.
func getConfidenceLevel(probUp float64) string {
	deviation := math.Abs(probUp - 0.5)
	switch {
	case deviation >= 0.2:
		return "high"
	case deviation >= 0.1:
		return "medium"
	default:
		return "low"
	}
}

func main() {
	socketPath := flag.String("socket", "/tmp/xauusd.sock", "Engine Unix socket path")
	backtestCount := flag.Int("count", 100, "Number of candles to backtest")
	waitSeconds := flag.Int("wait", 6, "Seconds between predictions (cache TTL is 5s)")
	flag.Parse()

	fmt.Println("=== XAUUSD Backtester ===")
	fmt.Printf("Socket: %s\n", *socketPath)
	fmt.Printf("Backtesting last %d candles, %ds between predictions\n\n", *backtestCount, *waitSeconds)

	// Step 1: Request history from engine (does NOT overwrite data).
	fmt.Println("Requesting history from engine...")
	candles, err := requestHistory(*socketPath, 1000)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: Failed to get history: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Got %d candles from engine.\n", len(candles))

	if len(candles) < *backtestCount+2 {
		fmt.Fprintf(os.Stderr, "ERROR: Need at least %d candles, got %d\n", *backtestCount+2, len(candles))
		os.Exit(1)
	}

	// We'll backtest the last N candles. For each candle i:
	//   - The engine already has data up to candle i-1
	//   - We request prediction (using engine's existing data)
	//   - We compare predicted direction vs actual candle[i] direction
	//   - Then send candle[i] as a tick to update engine state for next iteration

	// Start from the candle that gives us enough lookback.
	startIdx := len(candles) - *backtestCount - 1
	stats := Stats{}
	spread := 1.0 // 1 point spread

	fmt.Printf("Backtesting candles %d to %d...\n\n", startIdx, len(candles)-1)

	for i := startIdx; i < len(candles)-1; i++ {
		// Request prediction from engine (uses existing data).
		pred, err := requestPrediction(*socketPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR at candle %d: %v\n", i, err)
			break
		}

		if pred.Probability == nil {
			fmt.Fprintf(os.Stderr, "WARNING: No probability at candle %d, skipping\n", i)
			// Still feed the tick to keep engine state in sync.
			_ = sendTick(*socketPath, candles[i].Close, candles[i].Timestamp+59)
			time.Sleep(time.Duration(*waitSeconds) * time.Second)
			continue
		}

		predictedDir := getDirection(pred.Probability.ProbabilityUp)
		confLevel := getConfidenceLevel(pred.Probability.ProbabilityUp)

		// Determine actual direction: compare candle[i] close vs candle[i+1] close.
		actualMove := candles[i+1].Close - candles[i].Close
		actualDir := "bullish"
		if actualMove < 0 {
			actualDir = "bearish"
		}

		correct := predictedDir == actualDir
		stats.Total++

		pnl := 0.0
		if correct {
			stats.Correct++
			stats.CurrentWins++
			stats.CurrentLoss = 0
			if stats.CurrentWins > stats.MaxConsecWins {
				stats.MaxConsecWins = stats.CurrentWins
			}
			pnl = math.Abs(actualMove) - spread
		} else {
			stats.CurrentLoss++
			stats.CurrentWins = 0
			if stats.CurrentLoss > stats.MaxConsecLoss {
				stats.MaxConsecLoss = stats.CurrentLoss
			}
			pnl = -math.Abs(actualMove) - spread
		}
		stats.TotalPnL += pnl

		// Track by confidence bucket.
		switch confLevel {
		case "high":
			stats.HighTotal++
			if correct {
				stats.HighCorrect++
			}
		case "medium":
			stats.MediumTotal++
			if correct {
				stats.MediumCorrect++
			}
		default:
			stats.LowTotal++
			if correct {
				stats.LowCorrect++
			}
		}

		// Verbose output for each prediction.
		marker := "✗"
		if correct {
			marker = "✓"
		}
		fmt.Printf("  [%3d] pred=%s (%.1f%%, %s) actual=%s %s  pnl=$%.2f\n",
			stats.Total, predictedDir,
			pred.Probability.ProbabilityUp*100, confLevel,
			actualDir, marker, pnl)

		// Feed this candle as a tick to update engine state for next prediction.
		_ = sendTick(*socketPath, candles[i].Close, candles[i].Timestamp+59)

		// Wait for cache TTL to expire.
		time.Sleep(time.Duration(*waitSeconds) * time.Second)
	}

	// Print summary.
	acc := 0.0
	if stats.Total > 0 {
		acc = float64(stats.Correct) / float64(stats.Total) * 100
	}

	fmt.Println()
	fmt.Println(strings.Repeat("=", 60))
	fmt.Println("  XAUUSD BACKTEST SUMMARY")
	fmt.Println(strings.Repeat("=", 60))
	fmt.Printf("  Total predictions:    %d\n", stats.Total)
	fmt.Printf("  Correct:              %d\n", stats.Correct)
	fmt.Printf("  Incorrect:            %d\n", stats.Total-stats.Correct)
	fmt.Printf("  Accuracy:             %.2f%%\n", acc)
	fmt.Printf("  Total PnL ($1/trade): $%.2f\n", stats.TotalPnL)
	fmt.Printf("  Max consecutive wins: %d\n", stats.MaxConsecWins)
	fmt.Printf("  Max consecutive loss: %d\n", stats.MaxConsecLoss)

	fmt.Println("\n  Accuracy by Confidence:")
	if stats.LowTotal > 0 {
		fmt.Printf("    Low    (<10%%): %d/%d = %.1f%%\n",
			stats.LowCorrect, stats.LowTotal,
			float64(stats.LowCorrect)/float64(stats.LowTotal)*100)
	}
	if stats.MediumTotal > 0 {
		fmt.Printf("    Medium (10-20%%): %d/%d = %.1f%%\n",
			stats.MediumCorrect, stats.MediumTotal,
			float64(stats.MediumCorrect)/float64(stats.MediumTotal)*100)
	}
	if stats.HighTotal > 0 {
		fmt.Printf("    High   (>=20%%): %d/%d = %.1f%%\n",
			stats.HighCorrect, stats.HighTotal,
			float64(stats.HighCorrect)/float64(stats.HighTotal)*100)
	}
	fmt.Println(strings.Repeat("=", 60))
}
