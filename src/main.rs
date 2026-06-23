use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use serde::{Deserialize, Serialize};

// ─── Constants ───────────────────────────────────────────────────────────────

const SOCKET_PATH: &str = "/tmp/xauusd.sock";
const M1_PATH: &str = "chart/m1.bin";
const M15_PATH: &str = "chart/m15.bin";
const CANDLE_SIZE: usize = 24;

// ─── Structs ─────────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct Request {
    action: String,
    timeframe: Option<String>,
    limit: Option<usize>,
    price: Option<f32>,
    timestamp: Option<u64>,
}

#[derive(Clone, Serialize)]
struct Candle {
    timestamp: u64,
    open: f32,
    high: f32,
    low: f32,
    close: f32,
}

impl Candle {
    fn new(timestamp: u64, price: f32) -> Self {
        Candle { timestamp, open: price, high: price, low: price, close: price }
    }

    fn update(&mut self, price: f32) {
        if price > self.high { self.high = price; }
        if price < self.low  { self.low  = price; }
        self.close = price;
    }

    fn to_bytes(&self) -> [u8; 24] {
        let mut buf = [0u8; 24];
        buf[0..8].copy_from_slice(&self.timestamp.to_le_bytes());
        buf[8..12].copy_from_slice(&self.open.to_le_bytes());
        buf[12..16].copy_from_slice(&self.high.to_le_bytes());
        buf[16..20].copy_from_slice(&self.low.to_le_bytes());
        buf[20..24].copy_from_slice(&self.close.to_le_bytes());
        buf
    }

    fn from_bytes(buf: &[u8]) -> Self {
        Candle {
            timestamp: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            open:      f32::from_le_bytes(buf[8..12].try_into().unwrap()),
            high:      f32::from_le_bytes(buf[12..16].try_into().unwrap()),
            low:       f32::from_le_bytes(buf[16..20].try_into().unwrap()),
            close:     f32::from_le_bytes(buf[20..24].try_into().unwrap()),
        }
    }
}

// ─── Storage ─────────────────────────────────────────────────────────────────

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

fn read_last_candles(path: &str, limit: usize) -> Vec<Candle> {
    let Ok(mut file) = File::open(path) else { return vec![] };
    let Ok(meta) = file.metadata() else { return vec![] };
    let size = meta.len() as usize;
    let count = size / CANDLE_SIZE;
    if count == 0 { return vec![] }
    let take = limit.min(count);
    let offset = (count - take) * CANDLE_SIZE;
    let _ = file.seek(SeekFrom::Start(offset as u64));
    let mut candles = Vec::with_capacity(take);
    let mut buf = [0u8; CANDLE_SIZE];
    for _ in 0..take {
        if file.read_exact(&mut buf).is_err() { break }
        candles.push(Candle::from_bytes(&buf));
    }
    candles
}

// ─── Aggregator State ─────────────────────────────────────────────────────────

struct State {
    m1_candle:  Option<Candle>,
    m15_candle: Option<Candle>,
}

impl State {
    fn new() -> Self {
        State { m1_candle: None, m15_candle: None }
    }

    fn process_tick(&mut self, price: f32, ts: u64) {
        Self::process(price, ts, 60,  M1_PATH,  &mut self.m1_candle);
        Self::process(price, ts, 900, M15_PATH, &mut self.m15_candle);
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
}

// ─── Handle Connection ────────────────────────────────────────────────────────

async fn handle_client(mut stream: UnixStream, state: Arc<Mutex<State>>) {
    let mut buf = vec![0u8; 4096];
    loop {
        let n = match stream.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        let raw = String::from_utf8_lossy(&buf[..n]);
        let req: Request = match serde_json::from_str(raw.trim()) {
            Ok(r) => r,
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
            "history" => {
                let path = match req.timeframe.as_deref() {
                    Some("m15") => M15_PATH,
                    _ => M1_PATH,
                };
                let candles = read_last_candles(path, req.limit.unwrap_or(200));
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

// ─── Main ─────────────────────────────────────────────────────────────────────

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

    // Handle shutdown signal
    let state_clone = state.clone();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        drop(state_clone);
        let _ = std::fs::remove_file(SOCKET_PATH);
        println!("\nShutting down");
        std::process::exit(0);
    });

    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let s = Arc::clone(&state);
                tokio::spawn(async move {
                    handle_client(stream, s).await;
                });
            }
            Err(e) => eprintln!("Connection error: {}", e),
        }
    }
}
