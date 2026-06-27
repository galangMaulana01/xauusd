#![allow(dead_code)]
use serde::Deserialize;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};

mod indicators;
mod math;
use indicators::*;
use math::*;

const SOCKET_PATH: &str = "/tmp/xauusd.sock";
const M1_PATH: &str = "chart/m1.bin";
const CANDLE_SIZE: usize = 24;
const HOT_WINDOW: usize = 1000;
const PREDICTION_CACHE_TTL: u64 = 5;

#[derive(Deserialize)]
struct Request {
    action: String,
    timeframe: Option<String>,
    limit: Option<usize>,
    price: Option<f32>,
    timestamp: Option<u64>,
    candles: Option<Vec<SeedCandle>>,
}

#[derive(Deserialize, Clone)]
struct SeedCandle {
    timestamp: u64,
    open: f32,
    high: f32,
    low: f32,
    close: f32,
}

fn append_candle(path: &str, candle: &Candle) {
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(&candle.to_bytes());
    }
}

fn update_last_candle(path: &str, candle: &Candle) {
    if let Ok(mut file) = OpenOptions::new().write(true).open(path) {
        if let Ok(meta) = file.metadata() {
            if meta.len() >= CANDLE_SIZE as u64 {
                let _ = file.seek(SeekFrom::End(-(CANDLE_SIZE as i64)));
                let _ = file.write_all(&candle.to_bytes());
            }
        }
    }
}

fn write_candles(path: &str, candles: &[Candle]) {
    let Ok(mut file) = OpenOptions::new()
        .write(true)
        .truncate(true)
        .create(true)
        .open(path)
    else {
        return;
    };
    for c in candles {
        let _ = file.write_all(&c.to_bytes());
    }
}

fn read_candles(path: &str, limit: usize) -> Vec<Candle> {
    let Ok(mut file) = File::open(path) else {
        return vec![];
    };
    let Ok(meta) = file.metadata() else {
        return vec![];
    };
    let size = meta.len() as usize;
    let count = size / CANDLE_SIZE;
    if count == 0 {
        return vec![];
    }
    let take = limit.min(count);
    let offset = (count - take) * CANDLE_SIZE;
    let _ = file.seek(SeekFrom::Start(offset as u64));
    let mut candles = Vec::with_capacity(take);
    let mut buf = [0u8; CANDLE_SIZE];
    for _ in 0..take {
        if file.read_exact(&mut buf).is_err() {
            break;
        }
        candles.push(Candle::from_bytes(&buf));
    }
    candles
}

struct State {
    m1_candle: Option<Candle>,
    cached_predictions: Option<Predictions>,
    last_cache_time: u64,
}

impl State {
    fn new() -> Self {
        State {
            m1_candle: None,
            cached_predictions: None,
            last_cache_time: 0,
        }
    }

    fn process_tick(&mut self, price: f32, ts: u64) {
        Self::process(price, ts, 60, M1_PATH, &mut self.m1_candle);
    }

    fn process(price: f32, ts: u64, interval: u64, path: &str, slot: &mut Option<Candle>) {
        let candle_ts = (ts / interval) * interval;
        match slot {
            None => {
                *slot = Some(Candle::new(candle_ts, price));
                if let Some(c) = slot {
                    append_candle(path, c);
                }
            }
            Some(ref mut c) if c.timestamp == candle_ts => {
                c.update(price);
                update_last_candle(path, c);
            }
            Some(ref closed) => {
                update_last_candle(path, closed);
                *slot = Some(Candle::new(candle_ts, price));
                if let Some(c) = slot {
                    append_candle(path, c);
                }
            }
        }
    }

    fn seed_candles(&mut self, path: &str, interval: u64, candles: &[SeedCandle]) {
        use std::fs::OpenOptions;
        use std::io::Write;
        // Append mode so batched seeding accumulates all candles
        let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) else {
            return;
        };
        for c in candles {
            let candle = Candle {
                timestamp: (c.timestamp / interval) * interval,
                open: c.open,
                high: c.high,
                low: c.low,
                close: c.close,
            };
            let _ = file.write_all(&candle.to_bytes());
        }
    }

    fn get_predictions(&mut self) -> Predictions {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if now.saturating_sub(self.last_cache_time) < PREDICTION_CACHE_TTL {
            if let Some(ref cached) = self.cached_predictions {
                return cached.clone();
            }
        }
        let candles = read_candles(M1_PATH, HOT_WINDOW);
        let pred = compute_predictions(&candles);
        self.cached_predictions = Some(pred.clone());
        self.last_cache_time = now;
        pred
    }
}

const MAX_ACCUM_SIZE: usize = 4 * 1024 * 1024; // 4 MB max buffer per client

async fn handle_client(mut stream: UnixStream, state: Arc<Mutex<State>>) {
    let mut accum = Vec::with_capacity(524_288);
    let mut buf = [0u8; 8192];
    loop {
        let n = match stream.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        accum.extend_from_slice(&buf[..n]);
        if accum.len() > MAX_ACCUM_SIZE {
            let _ = stream.write_all(b"{\"error\":\"request too large\"}\n").await;
            break;
        }
        let raw = String::from_utf8_lossy(&accum);
        let req: Request = match serde_json::from_str(raw.trim()) {
            Ok(r) => {
                accum.clear();
                r
            }
            Err(e) if e.classify() == serde_json::error::Category::Eof => continue,
            Err(_) => break,
        };
        match req.action.as_str() {
            "tick" => {
                if let (Some(price), Some(ts)) = (req.price, req.timestamp) {
                    if let Ok(mut s) = state.lock() {
                        s.process_tick(price, ts);
                    }
                }
                let _ = stream.write_all(b"{\"ok\":true}\n").await;
            }
            "predict" => {
                let json = if let Ok(mut s) = state.lock() {
                    serde_json::to_string(&s.get_predictions()).unwrap_or_else(|_| "{}".to_string())
                } else {
                    "{}".to_string()
                };
                let _ = stream.write_all(json.as_bytes()).await;
                let _ = stream.write_all(b"\n").await;
            }
            "seed" => {
                if let Some(ref candles) = req.candles {
                    if let Ok(mut s) = state.lock() {
                        s.seed_candles(M1_PATH, 60, candles);
                        println!("Seeded {} candles for m1", candles.len());
                    }
                }
                let _ = stream.write_all(b"{\"ok\":true}\n").await;
            }
            "history" => {
                let candles = if let Ok(_guard) = state.lock() {
                    // Hold mutex to prevent racing with tick/seed file writes
                    read_candles(M1_PATH, req.limit.unwrap_or(HOT_WINDOW))
                } else {
                    vec![]
                };
                if let Ok(json) = serde_json::to_string(&candles) {
                    let _ = stream.write_all(json.as_bytes()).await;
                    let _ = stream.write_all(b"\n").await;
                }
            }
            _ => {
                let _ = stream.write_all(b"{\"error\":\"unknown action\"}\n").await;
            }
        }
    }
}

#[tokio::main]
async fn main() {
    let _ = std::fs::remove_file(SOCKET_PATH);
    let listener = match UnixListener::bind(SOCKET_PATH) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed to bind socket: {}", e);
            return;
        }
    };
    let state = Arc::new(Mutex::new(State::new()));
    println!("Rust engine running on {}", SOCKET_PATH);
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let socket_path_owned = SOCKET_PATH.to_string();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        println!("\nShutting down");
        let _ = shutdown_tx.send(true);
        let _ = std::fs::remove_file(&socket_path_owned);
    });
    let shutdown_rx = shutdown_rx;
    loop {
        tokio::select! {
            result = listener.accept() => {
                match result {
                    Ok((stream, _)) => {
                        let s = Arc::clone(&state);
                        tokio::spawn(async move {
                            handle_client(stream, s).await;
                        });
                    }
                    Err(e) => eprintln!("Connection error: {}", e),
                }
            }
            _ = { let mut rx = shutdown_rx.clone(); async move { rx.changed().await } } => {
                break;
            }
        }
    }
}
