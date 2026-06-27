// use crate::math::helpers::*; // unused
use crate::math::structs::*;
use serde::Serialize;

// ─── Signal & Direction Enums ─────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, PartialEq)]
pub enum PatternSignal {
    Bullish,
    Bearish,
    Neutral,
}

impl Default for PatternSignal {
    fn default() -> Self {
        PatternSignal::Neutral
    }
}

// ─── Individual Pattern Results ────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct DojiResult {
    pub detected: bool,
    pub variant: String, // "standard", "long_legged", "dragonfly", "gravestone", "none"
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct HammerResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct InvertedHammerResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct EngulfingResult {
    pub detected: bool,
    pub direction: String, // "bullish", "bearish", "none"
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct MorningStarResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct EveningStarResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct ThreeWhiteSoldiersResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct ThreeBlackCrowsResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct PiercingLineResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct DarkCloudCoverResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct HangingManResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct ShootingStarResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct SpinningTopResult {
    pub detected: bool,
    pub signal: PatternSignal,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct MarubozuResult {
    pub detected: bool,
    pub variant: String, // "bullish", "bearish", "none"
    pub signal: PatternSignal,
    pub strength: f64,
}

// ─── Aggregated Candlestick Result ────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct CandlestickResult {
    pub doji: DojiResult,
    pub hammer: HammerResult,
    pub inverted_hammer: InvertedHammerResult,
    pub engulfing: EngulfingResult,
    pub morning_star: MorningStarResult,
    pub evening_star: EveningStarResult,
    pub three_white_soldiers: ThreeWhiteSoldiersResult,
    pub three_black_crows: ThreeBlackCrowsResult,
    pub piercing_line: PiercingLineResult,
    pub dark_cloud_cover: DarkCloudCoverResult,
    pub hanging_man: HangingManResult,
    pub shooting_star: ShootingStarResult,
    pub spinning_top: SpinningTopResult,
    pub marubozu: MarubozuResult,
    pub overall_signal: PatternSignal,
    pub bullish_count: usize,
    pub bearish_count: usize,
    pub patterns_detected: Vec<String>,
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

/// Compute average true range (range = high - low) over the last N candles.
fn avg_range(candles: &[Candle], period: usize) -> f64 {
    let n = candles.len();
    if n == 0 {
        return 0.0;
    }
    let take = period.min(n);
    let mut sum = 0.0;
    for i in (n - take)..n {
        sum += (candles[i].high - candles[i].low) as f64;
    }
    sum / take as f64
}

/// Check if a candle is bearish (close < open).
fn is_bearish(c: &Candle) -> bool {
    c.close < c.open
}

/// Check if a candle is bullish (close > open).
fn is_bullish(c: &Candle) -> bool {
    c.close > c.open
}

/// Body size of a candle.
fn body(c: &Candle) -> f64 {
    (c.close - c.open).abs() as f64
}

/// Full range of a candle (high - low).
fn range_hl(c: &Candle) -> f64 {
    (c.high - c.low) as f64
}

/// Upper shadow length.
fn upper_shadow(c: &Candle) -> f64 {
    (c.high as f64) - (c.open.max(c.close) as f64)
}

/// Lower shadow length.
fn lower_shadow(c: &Candle) -> f64 {
    (c.open.min(c.close) as f64) - (c.low as f64)
}

/// Body midpoint of a candle.
fn body_midpoint(c: &Candle) -> f64 {
    ((c.open + c.close) / 2.0) as f64
}

/// Determine if there's a recent downtrend (last few candles).
fn is_downtrend(candles: &[Candle], lookback: usize) -> bool {
    let n = candles.len();
    if n < lookback + 1 {
        return false;
    }
    let start = n.saturating_sub(lookback);
    let start_price = candles[start].close;
    let end_price = candles[n - 1].close;
    end_price < start_price
}

/// Determine if there's a recent uptrend (last few candles).
fn is_uptrend(candles: &[Candle], lookback: usize) -> bool {
    let n = candles.len();
    if n < lookback + 1 {
        return false;
    }
    let start = n.saturating_sub(lookback);
    let start_price = candles[start].close;
    let end_price = candles[n - 1].close;
    end_price > start_price
}

// ─── Pattern Detection Functions ──────────────────────────────────────────────

fn detect_doji(c: &Candle, avg_rng_20: f64) -> DojiResult {
    let range = range_hl(c);
    let body_sz = body(c);

    if range <= 0.0 {
        return DojiResult::default();
    }

    // Doji criterion: body <= 10% of range
    let is_doji = body_sz <= 0.1 * range;

    if !is_doji {
        return DojiResult::default();
    }

    let min_body = body_sz.max(1e-10);

    // Check variants
    if avg_rng_20 > 0.0 && range > 3.0 * avg_rng_20 {
        return DojiResult {
            detected: true,
            variant: "long_legged".into(),
            signal: PatternSignal::Neutral,
            strength: (range / avg_rng_20).min(3.0) / 3.0,
        };
    }

    let close_f = c.close as f64;
    let open_f = c.open as f64;
    let high_f = c.high as f64;
    let low_f = c.low as f64;
    let min_oc = open_f.min(close_f);
    let max_oc = open_f.max(close_f);

    // Dragonfly: long lower shadow, no upper shadow
    if (min_oc - low_f) > 3.0 * min_body && (high_f - max_oc) < min_body {
        return DojiResult {
            detected: true,
            variant: "dragonfly".into(),
            signal: PatternSignal::Bullish,
            strength: ((min_oc - low_f) / range).min(1.0),
        };
    }

    // Gravestone: long upper shadow, no lower shadow
    if (high_f - max_oc) > 3.0 * min_body && (min_oc - low_f) < min_body {
        return DojiResult {
            detected: true,
            variant: "gravestone".into(),
            signal: PatternSignal::Bearish,
            strength: ((high_f - max_oc) / range).min(1.0),
        };
    }

    // Standard doji
    DojiResult {
        detected: true,
        variant: "standard".into(),
        signal: PatternSignal::Neutral,
        strength: 0.5,
    }
}

fn detect_hammer(c: &Candle, prev_candles: &[Candle]) -> HammerResult {
    let body_sz = body(c);
    let ls = lower_shadow(c);
    let us = upper_shadow(c);

    if body_sz <= 0.0 {
        return HammerResult::default();
    }

    // Hammer: long lower shadow (>=2x body), short upper shadow (<=0.3x body)
    let is_hammer = ls >= 2.0 * body_sz && us <= 0.3 * body_sz;

    if !is_hammer {
        return HammerResult::default();
    }

    // Bullish after downtrend
    let downtrend = is_downtrend(prev_candles, 5);
    let strength = (ls / body_sz).min(5.0) / 5.0;

    HammerResult {
        detected: true,
        signal: if downtrend {
            PatternSignal::Bullish
        } else {
            PatternSignal::Neutral
        },
        strength: if downtrend {
            strength
        } else {
            strength * 0.5
        },
    }
}

fn detect_inverted_hammer(c: &Candle, prev_candles: &[Candle]) -> InvertedHammerResult {
    let body_sz = body(c);
    let us = upper_shadow(c);
    let ls = lower_shadow(c);

    if body_sz <= 0.0 {
        return InvertedHammerResult::default();
    }

    // Inverted hammer: long upper shadow (>=2x body), short lower shadow (<=0.3x body)
    let is_inv = us >= 2.0 * body_sz && ls <= 0.3 * body_sz;

    if !is_inv {
        return InvertedHammerResult::default();
    }

    let downtrend = is_downtrend(prev_candles, 5);
    let strength = (us / body_sz).min(5.0) / 5.0;

    InvertedHammerResult {
        detected: true,
        signal: if downtrend {
            PatternSignal::Bullish
        } else {
            PatternSignal::Neutral
        },
        strength: if downtrend {
            strength
        } else {
            strength * 0.5
        },
    }
}

fn detect_engulfing(prev: &Candle, curr: &Candle) -> EngulfingResult {
    let prev_o = prev.open as f64;
    let prev_c = prev.close as f64;
    let curr_o = curr.open as f64;
    let curr_c = curr.close as f64;

    // Bullish engulfing: prev bearish, curr bullish, curr body engulfs prev body
    if prev_c < prev_o && curr_c > curr_o && curr_c >= prev_o && curr_o <= prev_c {
        let strength = ((curr_c - curr_o) / (prev_o - prev_c).abs()).min(2.0) / 2.0;
        return EngulfingResult {
            detected: true,
            direction: "bullish".into(),
            signal: PatternSignal::Bullish,
            strength,
        };
    }

    // Bearish engulfing: prev bullish, curr bearish, curr body engulfs prev body
    if prev_c > prev_o && curr_c < curr_o && curr_c <= prev_o && curr_o >= prev_c {
        let strength = ((curr_o - curr_c) / (prev_c - prev_o).abs()).min(2.0) / 2.0;
        return EngulfingResult {
            detected: true,
            direction: "bearish".into(),
            signal: PatternSignal::Bearish,
            strength,
        };
    }

    EngulfingResult::default()
}

fn detect_morning_star(candles: &[Candle]) -> MorningStarResult {
    if candles.len() < 3 {
        return MorningStarResult::default();
    }

    let n = candles.len();
    let d1 = &candles[n - 3]; // Day 1: bearish, large body
    let d2 = &candles[n - 2]; // Day 2: small body
    let d3 = &candles[n - 1]; // Day 3: bullish

    // Day 1: bearish
    if !is_bearish(d1) {
        return MorningStarResult::default();
    }

    let d1_body = body(d1);
    let d2_body = body(d2);
    let d3_body = body(d3);
    let avg_rng = avg_range(candles, 20);

    // Day 1 must have large body (> avg range * 0.5)
    if avg_rng > 0.0 && d1_body < 0.5 * avg_rng {
        return MorningStarResult::default();
    }

    // Day 2: small body (< 0.4 * Day 1 body)
    if d1_body > 0.0 && d2_body > 0.4 * d1_body {
        return MorningStarResult::default();
    }

    // Day 3: bullish
    if !is_bullish(d3) {
        return MorningStarResult::default();
    }

    // Day 3 close > midpoint of Day 1 body
    let d1_mid = body_midpoint(d1);
    if d3.close as f64 <= d1_mid {
        return MorningStarResult::default();
    }

    let strength = (d3_body / d1_body).min(1.5) / 1.5;

    MorningStarResult {
        detected: true,
        signal: PatternSignal::Bullish,
        strength,
    }
}

fn detect_evening_star(candles: &[Candle]) -> EveningStarResult {
    if candles.len() < 3 {
        return EveningStarResult::default();
    }

    let n = candles.len();
    let d1 = &candles[n - 3]; // Day 1: bullish, large body
    let d2 = &candles[n - 2]; // Day 2: small body
    let d3 = &candles[n - 1]; // Day 3: bearish

    // Day 1: bullish
    if !is_bullish(d1) {
        return EveningStarResult::default();
    }

    let d1_body = body(d1);
    let d2_body = body(d2);
    let d3_body = body(d3);
    let avg_rng = avg_range(candles, 20);

    // Day 1 must have large body
    if avg_rng > 0.0 && d1_body < 0.5 * avg_rng {
        return EveningStarResult::default();
    }

    // Day 2: small body
    if d1_body > 0.0 && d2_body > 0.4 * d1_body {
        return EveningStarResult::default();
    }

    // Day 3: bearish
    if !is_bearish(d3) {
        return EveningStarResult::default();
    }

    // Day 3 close < midpoint of Day 1 body
    let d1_mid = body_midpoint(d1);
    if d3.close as f64 >= d1_mid {
        return EveningStarResult::default();
    }

    let strength = (d3_body / d1_body).min(1.5) / 1.5;

    EveningStarResult {
        detected: true,
        signal: PatternSignal::Bearish,
        strength,
    }
}

fn detect_three_white_soldiers(candles: &[Candle]) -> ThreeWhiteSoldiersResult {
    if candles.len() < 3 {
        return ThreeWhiteSoldiersResult::default();
    }

    let n = candles.len();
    let c1 = &candles[n - 3];
    let c2 = &candles[n - 2];
    let c3 = &candles[n - 1];

    // All three must be bullish
    if !is_bullish(c1) || !is_bullish(c2) || !is_bullish(c3) {
        return ThreeWhiteSoldiersResult::default();
    }

    // Each must close higher than previous
    if c2.close <= c1.close || c3.close <= c2.close {
        return ThreeWhiteSoldiersResult::default();
    }

    // Strength based on consistency of the move
    let total_move = (c3.close - c1.open) as f64;
    let avg_rng = avg_range(candles, 20);
    let strength = if avg_rng > 0.0 {
        (total_move / (3.0 * avg_rng)).min(1.0)
    } else {
        0.7
    };

    ThreeWhiteSoldiersResult {
        detected: true,
        signal: PatternSignal::Bullish,
        strength,
    }
}

fn detect_three_black_crows(candles: &[Candle]) -> ThreeBlackCrowsResult {
    if candles.len() < 3 {
        return ThreeBlackCrowsResult::default();
    }

    let n = candles.len();
    let c1 = &candles[n - 3];
    let c2 = &candles[n - 2];
    let c3 = &candles[n - 1];

    // All three must be bearish
    if !is_bearish(c1) || !is_bearish(c2) || !is_bearish(c3) {
        return ThreeBlackCrowsResult::default();
    }

    // Each must close lower than previous
    if c2.close >= c1.close || c3.close >= c2.close {
        return ThreeBlackCrowsResult::default();
    }

    let total_move = (c1.open - c3.close) as f64;
    let avg_rng = avg_range(candles, 20);
    let strength = if avg_rng > 0.0 {
        (total_move / (3.0 * avg_rng)).min(1.0)
    } else {
        0.7
    };

    ThreeBlackCrowsResult {
        detected: true,
        signal: PatternSignal::Bearish,
        strength,
    }
}

fn detect_piercing_line(prev: &Candle, curr: &Candle) -> PiercingLineResult {
    // Prev must be bearish
    if !is_bearish(prev) {
        return PiercingLineResult::default();
    }

    // Curr must be bullish
    if !is_bullish(curr) {
        return PiercingLineResult::default();
    }

    // Curr opens below prev low
    if curr.open >= prev.low {
        return PiercingLineResult::default();
    }

    // Curr closes above midpoint of prev body
    let prev_mid = body_midpoint(prev);
    if (curr.close as f64) <= prev_mid {
        return PiercingLineResult::default();
    }

    // Curr closes below prev open (penetration into body, not full engulfing)
    if (curr.close as f64) >= (prev.open as f64) {
        return PiercingLineResult::default();
    }

    // Strength: how far above midpoint
    let prev_body_sz = body(prev);
    let penetration = (curr.close as f64) - prev_mid;
    let strength = if prev_body_sz > 0.0 {
        (penetration / prev_body_sz).min(1.0)
    } else {
        0.5
    };

    PiercingLineResult {
        detected: true,
        signal: PatternSignal::Bullish,
        strength,
    }
}

fn detect_dark_cloud_cover(prev: &Candle, curr: &Candle) -> DarkCloudCoverResult {
    // Prev must be bullish
    if !is_bullish(prev) {
        return DarkCloudCoverResult::default();
    }

    // Curr must be bearish
    if !is_bearish(curr) {
        return DarkCloudCoverResult::default();
    }

    // Curr opens above prev high
    if curr.open <= prev.high {
        return DarkCloudCoverResult::default();
    }

    // Curr closes below midpoint of prev body
    let prev_mid = body_midpoint(prev);
    if (curr.close as f64) >= prev_mid {
        return DarkCloudCoverResult::default();
    }

    // Curr closes above prev open (penetration into body, not full engulfing)
    if (curr.close as f64) <= (prev.open as f64) {
        return DarkCloudCoverResult::default();
    }

    let prev_body_sz = body(prev);
    let penetration = prev_mid - (curr.close as f64);
    let strength = if prev_body_sz > 0.0 {
        (penetration / prev_body_sz).min(1.0)
    } else {
        0.5
    };

    DarkCloudCoverResult {
        detected: true,
        signal: PatternSignal::Bearish,
        strength,
    }
}

fn detect_hanging_man(c: &Candle, prev_candles: &[Candle]) -> HangingManResult {
    // Same shape as hammer: long lower shadow, short upper shadow
    let body_sz = body(c);
    let ls = lower_shadow(c);
    let us = upper_shadow(c);

    if body_sz <= 0.0 {
        return HangingManResult::default();
    }

    let is_hammer_shape = ls >= 2.0 * body_sz && us <= 0.3 * body_sz;

    if !is_hammer_shape {
        return HangingManResult::default();
    }

    // Bearish after uptrend
    let uptrend = is_uptrend(prev_candles, 5);
    let strength = (ls / body_sz).min(5.0) / 5.0;

    HangingManResult {
        detected: true,
        signal: if uptrend {
            PatternSignal::Bearish
        } else {
            PatternSignal::Neutral
        },
        strength: if uptrend {
            strength
        } else {
            strength * 0.3
        },
    }
}

fn detect_shooting_star(c: &Candle, prev_candles: &[Candle]) -> ShootingStarResult {
    // Same shape as inverted hammer: long upper shadow, short lower shadow
    let body_sz = body(c);
    let us = upper_shadow(c);
    let ls = lower_shadow(c);

    if body_sz <= 0.0 {
        return ShootingStarResult::default();
    }

    let is_inv_hammer_shape = us >= 2.0 * body_sz && ls <= 0.3 * body_sz;

    if !is_inv_hammer_shape {
        return ShootingStarResult::default();
    }

    // Bearish after uptrend
    let uptrend = is_uptrend(prev_candles, 5);
    let strength = (us / body_sz).min(5.0) / 5.0;

    ShootingStarResult {
        detected: true,
        signal: if uptrend {
            PatternSignal::Bearish
        } else {
            PatternSignal::Neutral
        },
        strength: if uptrend {
            strength
        } else {
            strength * 0.3
        },
    }
}

fn detect_spinning_top(c: &Candle) -> SpinningTopResult {
    let range = range_hl(c);
    let body_sz = body(c);

    if range <= 0.0 {
        return SpinningTopResult::default();
    }

    // Small body: < 0.3 * range
    if body_sz >= 0.3 * range {
        return SpinningTopResult::default();
    }

    let us = upper_shadow(c);
    let ls = lower_shadow(c);

    // Shadows on both sides (each must be at least 15% of range)
    if us < 0.15 * range || ls < 0.15 * range {
        return SpinningTopResult::default();
    }

    // Shadows roughly equal: ratio between 0.3 and 3.33
    let shadow_ratio = if ls > 0.0 {
        us / ls
    } else {
        f64::MAX
    };
    if shadow_ratio < 0.3 || shadow_ratio > 3.33 {
        return SpinningTopResult::default();
    }

    SpinningTopResult {
        detected: true,
        signal: PatternSignal::Neutral,
        strength: 0.5,
    }
}

fn detect_marubozu(c: &Candle, avg_rng_20: f64) -> MarubozuResult {
    let body_sz = body(c);
    let range = range_hl(c);
    let us = upper_shadow(c);
    let ls = lower_shadow(c);

    if range <= 0.0 || body_sz <= 0.0 {
        return MarubozuResult::default();
    }

    // Body must be at least 80% of range (minimal shadows)
    if body_sz < 0.8 * range {
        return MarubozuResult::default();
    }

    // Upper and lower shadows must be minimal (< 5% of range each)
    if us > 0.05 * range || ls > 0.05 * range {
        return MarubozuResult::default();
    }

    let strength = if avg_rng_20 > 0.0 {
        (body_sz / avg_rng_20).min(2.0) / 2.0
    } else {
        0.7
    };

    if is_bullish(c) {
        MarubozuResult {
            detected: true,
            variant: "bullish".into(),
            signal: PatternSignal::Bullish,
            strength,
        }
    } else {
        MarubozuResult {
            detected: true,
            variant: "bearish".into(),
            signal: PatternSignal::Bearish,
            strength,
        }
    }
}

// ─── Main Detection Function ──────────────────────────────────────────────────

pub fn detect_candlestick_patterns(candles: &[Candle]) -> Option<CandlestickResult> {
    if candles.len() < 3 {
        return None;
    }

    let avg_rng_20 = avg_range(candles, 20);
    let n = candles.len();
    let current = &candles[n - 1];
    let prev = &candles[n - 2];

    // 1. Doji
    let doji = detect_doji(current, avg_rng_20);

    // 2. Hammer
    let hammer = detect_hammer(current, candles);

    // 3. Inverted Hammer
    let inverted_hammer = detect_inverted_hammer(current, candles);

    // 4. Engulfing
    let engulfing = detect_engulfing(prev, current);

    // 5. Morning Star
    let morning_star = detect_morning_star(candles);

    // 6. Evening Star
    let evening_star = detect_evening_star(candles);

    // 7. Three White Soldiers
    let three_white_soldiers = detect_three_white_soldiers(candles);

    // 8. Three Black Crows
    let three_black_crows = detect_three_black_crows(candles);

    // 9. Piercing Line
    let piercing_line = detect_piercing_line(prev, current);

    // 10. Dark Cloud Cover
    let dark_cloud_cover = detect_dark_cloud_cover(prev, current);

    // 11. Hanging Man
    let hanging_man = detect_hanging_man(current, candles);

    // 12. Shooting Star
    let shooting_star = detect_shooting_star(current, candles);

    // 13. Spinning Top
    let spinning_top = detect_spinning_top(current);

    // 14. Marubozu
    let marubozu = detect_marubozu(current, avg_rng_20);

    // Aggregate
    let mut patterns_detected = Vec::new();
    let mut bullish_count: usize = 0;
    let mut bearish_count: usize = 0;

    if doji.detected {
        patterns_detected.push(format!("doji_{}", doji.variant));
        match doji.signal {
            PatternSignal::Bullish => bullish_count += 1,
            PatternSignal::Bearish => bearish_count += 1,
            _ => {}
        }
    }
    if hammer.detected {
        patterns_detected.push("hammer".into());
        match hammer.signal {
            PatternSignal::Bullish => bullish_count += 1,
            PatternSignal::Bearish => bearish_count += 1,
            _ => {}
        }
    }
    if inverted_hammer.detected {
        patterns_detected.push("inverted_hammer".into());
        match inverted_hammer.signal {
            PatternSignal::Bullish => bullish_count += 1,
            PatternSignal::Bearish => bearish_count += 1,
            _ => {}
        }
    }
    if engulfing.detected {
        patterns_detected.push(format!("engulfing_{}", engulfing.direction));
        match engulfing.signal {
            PatternSignal::Bullish => bullish_count += 1,
            PatternSignal::Bearish => bearish_count += 1,
            _ => {}
        }
    }
    if morning_star.detected {
        patterns_detected.push("morning_star".into());
        bullish_count += 1;
    }
    if evening_star.detected {
        patterns_detected.push("evening_star".into());
        bearish_count += 1;
    }
    if three_white_soldiers.detected {
        patterns_detected.push("three_white_soldiers".into());
        bullish_count += 1;
    }
    if three_black_crows.detected {
        patterns_detected.push("three_black_crows".into());
        bearish_count += 1;
    }
    if piercing_line.detected {
        patterns_detected.push("piercing_line".into());
        bullish_count += 1;
    }
    if dark_cloud_cover.detected {
        patterns_detected.push("dark_cloud_cover".into());
        bearish_count += 1;
    }
    if hanging_man.detected {
        patterns_detected.push("hanging_man".into());
        match hanging_man.signal {
            PatternSignal::Bearish => bearish_count += 1,
            _ => {}
        }
    }
    if shooting_star.detected {
        patterns_detected.push("shooting_star".into());
        match shooting_star.signal {
            PatternSignal::Bearish => bearish_count += 1,
            _ => {}
        }
    }
    if spinning_top.detected {
        patterns_detected.push("spinning_top".into());
    }
    if marubozu.detected {
        patterns_detected.push(format!("marubozu_{}", marubozu.variant));
        match marubozu.signal {
            PatternSignal::Bullish => bullish_count += 1,
            PatternSignal::Bearish => bearish_count += 1,
            _ => {}
        }
    }

    let overall_signal = if bullish_count > bearish_count {
        PatternSignal::Bullish
    } else if bearish_count > bullish_count {
        PatternSignal::Bearish
    } else {
        PatternSignal::Neutral
    };

    Some(CandlestickResult {
        doji,
        hammer,
        inverted_hammer,
        engulfing,
        morning_star,
        evening_star,
        three_white_soldiers,
        three_black_crows,
        piercing_line,
        dark_cloud_cover,
        hanging_man,
        shooting_star,
        spinning_top,
        marubozu,
        overall_signal,
        bullish_count,
        bearish_count,
        patterns_detected,
    })
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_candle(o: f32, h: f32, l: f32, c: f32) -> Candle {
        Candle {
            timestamp: 0,
            open: o,
            high: h,
            low: l,
            close: c,
        }
    }

    fn make_candles_vec(count: usize, base: f32) -> Vec<Candle> {
        (0..count)
            .map(|i| make_candle(base + i as f32, base + i as f32 + 2.0, base + i as f32 - 1.0, base + i as f32 + 1.0))
            .collect()
    }

    #[test]
    fn test_doji_standard() {
        // Classic doji: open ≈ close, with shadows
        let c = make_candle(100.0, 105.0, 95.0, 100.01);
        let result = detect_doji(&c, 5.0);
        assert!(result.detected);
        assert_eq!(result.variant, "standard");
    }

    #[test]
    fn test_doji_gravestone() {
        // Gravestone: body near low, long upper shadow, minimal lower shadow
        // o=100, h=110, l=99.6, c=100.5 → body=0.5, range=10.4, doji? 0.5 <= 1.04 ✓
        // upper_shadow = 110-100.5 = 9.5 > 3*0.5=1.5 ✓
        // lower_shadow = 100-99.6 = 0.4 < 0.5 ✓
        let c = make_candle(100.0, 110.0, 99.6, 100.5);
        let result = detect_doji(&c, 5.0);
        assert!(result.detected);
        assert_eq!(result.variant, "gravestone");
    }

    #[test]
    fn test_doji_dragonfly() {
        // Dragonfly: body near high, long lower shadow, minimal upper shadow
        // o=100.5, h=100.9, l=90, c=100 → body=0.5, range=10.9, doji? 0.5 <= 1.09 ✓
        // lower_shadow = 100-90 = 10 > 3*0.5=1.5 ✓
        // upper_shadow = 100.9-100.5 = 0.4 < 0.5 ✓
        let c = make_candle(100.5, 100.9, 90.0, 100.0);
        let result = detect_doji(&c, 5.0);
        assert!(result.detected);
        assert_eq!(result.variant, "dragonfly");
    }

    #[test]
    fn test_doji_long_legged() {
        // Long-legged: very large range compared to avg
        let c = make_candle(100.0, 120.0, 80.0, 100.01);
        let result = detect_doji(&c, 5.0);
        assert!(result.detected);
        assert_eq!(result.variant, "long_legged");
    }

    #[test]
    fn test_hammer() {
        let mut candles = make_candles_vec(10, 200.0);
        // Create a downtrend
        for i in 0..10 {
            candles[i].close = 200.0 - i as f32 * 2.0;
            candles[i].open = candles[i].close + 1.0;
        }
        // Hammer: body=5, lower_shadow=15, upper_shadow=1
        let hammer = make_candle(175.0, 181.0, 160.0, 180.0);
        candles.push(hammer);
        let result = detect_hammer(&candles[candles.len() - 1], &candles[..candles.len() - 1]);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bullish);
    }

    #[test]
    fn test_inverted_hammer() {
        let mut candles = make_candles_vec(10, 200.0);
        for i in 0..10 {
            candles[i].close = 200.0 - i as f32 * 2.0;
            candles[i].open = candles[i].close + 1.0;
        }
        // Inverted hammer: body=5, upper_shadow=15, lower_shadow=1
        let inv_h = make_candle(180.0, 200.0, 174.0, 175.0);
        candles.push(inv_h);
        let result = detect_inverted_hammer(&candles[candles.len() - 1], &candles[..candles.len() - 1]);
        assert!(result.detected);
    }

    #[test]
    fn test_bullish_engulfing() {
        let prev = make_candle(105.0, 106.0, 99.0, 100.0); // bearish
        let curr = make_candle(99.0, 107.0, 98.0, 106.0); // bullish, engulfs
        let result = detect_engulfing(&prev, &curr);
        assert!(result.detected);
        assert_eq!(result.direction, "bullish");
    }

    #[test]
    fn test_bearish_engulfing() {
        let prev = make_candle(100.0, 106.0, 99.0, 105.0); // bullish
        let curr = make_candle(106.0, 107.0, 98.0, 99.0); // bearish, engulfs
        let result = detect_engulfing(&prev, &curr);
        assert!(result.detected);
        assert_eq!(result.direction, "bearish");
    }

    #[test]
    fn test_morning_star() {
        let mut candles = make_candles_vec(18, 200.0);
        // Day 1: bearish with large body
        candles.push(make_candle(200.0, 201.0, 190.0, 191.0));
        // Day 2: small body (gap down)
        candles.push(make_candle(189.0, 190.0, 188.0, 189.5));
        // Day 3: bullish, closes above midpoint of Day 1
        candles.push(make_candle(190.0, 198.0, 189.0, 197.0));
        let result = detect_morning_star(&candles);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bullish);
    }

    #[test]
    fn test_evening_star() {
        let mut candles = make_candles_vec(18, 200.0);
        // Day 1: bullish with large body
        candles.push(make_candle(190.0, 201.0, 189.0, 200.0));
        // Day 2: small body
        candles.push(make_candle(201.0, 202.0, 200.0, 201.5));
        // Day 3: bearish, closes below midpoint of Day 1
        candles.push(make_candle(201.0, 202.0, 192.0, 193.0));
        let result = detect_evening_star(&candles);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bearish);
    }

    #[test]
    fn test_three_white_soldiers() {
        let mut candles = make_candles_vec(18, 100.0);
        candles.push(make_candle(100.0, 105.0, 99.0, 104.0));
        candles.push(make_candle(104.0, 109.0, 103.0, 108.0));
        candles.push(make_candle(108.0, 113.0, 107.0, 112.0));
        let result = detect_three_white_soldiers(&candles);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bullish);
    }

    #[test]
    fn test_three_black_crows() {
        let mut candles = make_candles_vec(18, 200.0);
        candles.push(make_candle(200.0, 201.0, 195.0, 196.0));
        candles.push(make_candle(196.0, 197.0, 191.0, 192.0));
        candles.push(make_candle(192.0, 193.0, 187.0, 188.0));
        let result = detect_three_black_crows(&candles);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bearish);
    }

    #[test]
    fn test_piercing_line() {
        let prev = make_candle(110.0, 111.0, 100.0, 101.0); // bearish
        let curr = make_candle(99.0, 108.0, 98.0, 107.0); // bullish, opens below prev low, closes above midpoint
        let result = detect_piercing_line(&prev, &curr);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bullish);
    }

    #[test]
    fn test_dark_cloud_cover() {
        let prev = make_candle(100.0, 110.0, 99.0, 109.0); // bullish
        let curr = make_candle(111.0, 112.0, 102.0, 103.0); // bearish, opens above prev high, closes below midpoint
        let result = detect_dark_cloud_cover(&prev, &curr);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bearish);
    }

    #[test]
    fn test_hanging_man() {
        let mut candles = make_candles_vec(10, 100.0);
        for i in 0..10 {
            candles[i].close = 100.0 + i as f32 * 2.0;
            candles[i].open = candles[i].close - 1.0;
        }
        // Hanging man: body=5, lower_shadow=15, upper_shadow=1
        let hm = make_candle(120.0, 126.0, 105.0, 125.0);
        candles.push(hm);
        let result = detect_hanging_man(&candles[candles.len() - 1], &candles[..candles.len() - 1]);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bearish);
    }

    #[test]
    fn test_shooting_star() {
        let mut candles = make_candles_vec(10, 100.0);
        for i in 0..10 {
            candles[i].close = 100.0 + i as f32 * 2.0;
            candles[i].open = candles[i].close - 1.0;
        }
        // Shooting star: body=5, upper_shadow=20, lower_shadow=1
        let ss = make_candle(118.0, 138.0, 112.0, 113.0);
        candles.push(ss);
        let result = detect_shooting_star(&candles[candles.len() - 1], &candles[..candles.len() - 1]);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Bearish);
    }

    #[test]
    fn test_spinning_top() {
        // Small body, shadows on both sides, roughly equal
        let c = make_candle(100.0, 105.0, 95.0, 101.0);
        let result = detect_spinning_top(&c);
        assert!(result.detected);
        assert_eq!(result.signal, PatternSignal::Neutral);
    }

    #[test]
    fn test_marubozu_bullish() {
        // Open = low, close = high (or very close)
        let c = make_candle(100.0, 110.0, 100.0, 110.0);
        let result = detect_marubozu(&c, 10.0);
        assert!(result.detected);
        assert_eq!(result.variant, "bullish");
        assert_eq!(result.signal, PatternSignal::Bullish);
    }

    #[test]
    fn test_marubozu_bearish() {
        let c = make_candle(110.0, 110.0, 100.0, 100.0);
        let result = detect_marubozu(&c, 10.0);
        assert!(result.detected);
        assert_eq!(result.variant, "bearish");
        assert_eq!(result.signal, PatternSignal::Bearish);
    }

    #[test]
    fn test_detect_candlestick_patterns_returns_none_short() {
        let candles = make_candles_vec(2, 100.0);
        assert!(detect_candlestick_patterns(&candles).is_none());
    }

    #[test]
    fn test_detect_candlestick_patterns_basic() {
        let candles = make_candles_vec(25, 200.0);
        let result = detect_candlestick_patterns(&candles);
        assert!(result.is_some());
        let r = result.unwrap();
        // Should have some result for all 14 patterns (detected or not)
        assert!(r.patterns_detected.len() <= 14);
    }
}
