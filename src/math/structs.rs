use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Serialize, Deserialize)]
pub struct Candle {
    pub timestamp: u64,
    pub open: f32,
    pub high: f32,
    pub low: f32,
    pub close: f32,
}

impl Candle {
    pub fn new(timestamp: u64, price: f32) -> Self {
        Candle {
            timestamp,
            open: price,
            high: price,
            low: price,
            close: price,
        }
    }
    pub fn update(&mut self, price: f32) {
        if !price.is_finite() {
            return; // reject NaN/Inf input
        }
        if price > self.high {
            self.high = price;
        }
        if price < self.low {
            self.low = price;
        }
        self.close = price;
    }
    pub fn to_bytes(&self) -> [u8; 24] {
        let mut buf = [0u8; 24];
        buf[0..8].copy_from_slice(&self.timestamp.to_le_bytes());
        buf[8..12].copy_from_slice(&self.open.to_le_bytes());
        buf[12..16].copy_from_slice(&self.high.to_le_bytes());
        buf[16..20].copy_from_slice(&self.low.to_le_bytes());
        buf[20..24].copy_from_slice(&self.close.to_le_bytes());
        buf
    }
    pub fn from_bytes(buf: &[u8]) -> Self {
        if buf.len() < 24 {
            return Candle { timestamp: 0, open: 0.0, high: 0.0, low: 0.0, close: 0.0 };
        }
        let open = f32::from_le_bytes(buf[8..12].try_into().unwrap());
        let high = f32::from_le_bytes(buf[12..16].try_into().unwrap());
        let low = f32::from_le_bytes(buf[16..20].try_into().unwrap());
        let close = f32::from_le_bytes(buf[20..24].try_into().unwrap());
        let sanitize = |v: f32| -> f32 {
            if v.is_finite() { v } else { 0.0 }
        };
        Candle {
            timestamp: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            open: sanitize(open),
            high: sanitize(high),
            low: sanitize(low),
            close: sanitize(close),
        }
    }
}

#[derive(Clone, Default, Serialize)]
pub struct LinearRegressionResult {
    pub predicted_close: f64,
    pub slope: f64,
    pub r_squared: f64,
    pub direction: String,
}
#[derive(Clone, Default, Serialize)]
pub struct FibonacciResult {
    pub high: f64,
    pub low: f64,
    pub retracement_236: f64,
    pub retracement_382: f64,
    pub retracement_500: f64,
    pub retracement_618: f64,
    pub retracement_786: f64,
    pub extension_1272: f64,
    pub extension_1618: f64,
    pub extension_2618: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct EmaResult {
    pub ema9: f64,
    pub ema21: f64,
    pub crossover: String,
    pub trend: String,
}
#[derive(Clone, Default, Serialize)]
pub struct RsiResult {
    pub value: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct BollingerResult {
    pub upper: f64,
    pub middle: f64,
    pub lower: f64,
    pub bandwidth: f64,
    pub percent_b: f64,
    pub squeeze: String,
}
#[derive(Clone, Default, Serialize)]
pub struct PivotPointsResult {
    pub pp: f64,
    pub r1: f64,
    pub r2: f64,
    pub r3: f64,
    pub s1: f64,
    pub s2: f64,
    pub s3: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct FourierResult {
    pub dominant_periods: Vec<usize>,
    pub dominant_magnitudes: Vec<f64>,
    pub cycle_direction: String,
}
#[derive(Clone, Default, Serialize)]
pub struct VolatilityResult {
    pub std_dev: f64,
    pub classification: String,
}
#[derive(Clone, Default, Serialize)]
pub struct IchimokuResult {
    pub tenkan_sen: Option<f64>,
    pub kijun_sen: Option<f64>,
    pub senkou_span_a: Option<f64>,
    pub senkou_span_b: Option<f64>,
    pub chikou_span: Option<f64>,
}
#[derive(Clone, Default, Serialize)]
pub struct WmaResult {
    pub wma_10: Option<f64>,
    pub hull_ma_9: Option<f64>,
}
#[derive(Clone, Default, Serialize)]
pub struct CorrelationResult {
    pub auto_corr_lag1: f64,
    pub interpretation: String,
}
#[derive(Clone, Default, Serialize)]
pub struct EntropyResult {
    pub sample_entropy: Option<f64>,
    pub hurst_exponent: Option<f64>,
    pub market_type: String,
}
#[derive(Clone, Default, Serialize)]
pub struct RocResult {
    pub roc_5: Option<f64>,
    pub roc_10: Option<f64>,
    pub momentum: String,
}
#[derive(Clone, Default, Serialize)]
pub struct ZScoreResult {
    pub z_score: f64,
    pub outlier: bool,
}
#[derive(Clone, Default, Serialize)]
pub struct MacdResult {
    pub macd_line: f64,
    pub signal_line: f64,
    pub histogram: f64,
    pub crossover: String,
}
#[derive(Clone, Default, Serialize)]
pub struct AtrResult {
    pub atr: f64,
    pub normalized_atr: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct StochasticResult {
    pub k: f64,
    pub d: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct WilliamsResult {
    pub wr: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct CciResult {
    pub cci: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct AdxResult {
    pub adx: f64,
    pub pdi: f64,
    pub ndi: f64,
    pub trend_strength: String,
}
#[derive(Clone, Default, Serialize)]
pub struct ParabolicSarResult {
    pub sar: Option<f64>,
    pub trend: String,
}
#[derive(Clone, Default, Serialize)]
pub struct DonchianResult {
    pub upper: f64,
    pub lower: f64,
    pub width: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct KeltnerResult {
    pub upper: f64,
    pub middle: f64,
    pub lower: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct ElderRayResult {
    pub bull_power: f64,
    pub bear_power: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct ChoppinessResult {
    pub ci: f64,
    pub market_type: String,
}
#[derive(Clone, Default, Serialize)]
pub struct KalmanResult {
    pub estimated: f64,
    pub velocity: f64,
    pub residual: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct SuperTrendResult {
    pub value: Option<f64>,
    pub trend: String,
    pub direction: String,
}
#[derive(Clone, Default, Serialize)]
pub struct MarkovResult {
    pub p_up_given_up: f64,
    pub p_down_given_down: f64,
    pub steady_state_up: f64,
    pub regime: String,
}
#[derive(Clone, Default, Serialize)]
pub struct PathSignatureResult {
    pub sig0: f64,
    pub sig1: f64,
    pub sig2: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct GarmanKlassResult {
    pub variance: f64,
    pub volatility: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct ParkinsonResult {
    pub variance: f64,
    pub volatility: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct VortexResult {
    pub vi_plus: f64,
    pub vi_minus: f64,
    pub trend: String,
}
#[derive(Clone, Default, Serialize)]
pub struct KamaResult {
    pub kama: f64,
    pub efficiency_ratio: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct CmoResult {
    pub cmo: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct OUProcessResult {
    pub theta: f64,
    pub mu: f64,
    pub sigma: f64,
    pub half_life: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct DpoResult {
    pub dpo: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct AroonResult {
    pub aroon_up: f64,
    pub aroon_down: f64,
    pub aroon_osc: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct FisherResult {
    pub fisher: f64,
    pub trigger: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct TsiResult {
    pub tsi: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct KstResult {
    pub kst: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct DemaResult {
    pub dema: f64,
}
#[derive(Clone, Default, Serialize)]
pub struct FractalDimResult {
    pub fractal_dim: f64,
    pub hurst_from_fd: f64,
    pub market_type: String,
}
#[derive(Clone, Default, Serialize)]
pub struct PermEntropyResult {
    pub perm_entropy: f64,
    pub normalized: f64,
    pub signal: String,
}
#[derive(Clone, Default, Serialize)]
pub struct ChaikinVolResult {
    pub chaikin_vol: f64,
    pub signal: String,
}

// ─── Batch 3 Indicators ──────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct LyapunovResult {
    pub exponent: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct SkewnessResult {
    pub skewness: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct KurtosisResult {
    pub kurtosis: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct HillTailResult {
    pub tail_index: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct DfaResult {
    pub alpha: f64,
    pub interpretation: String,
}

#[derive(Clone, Default, Serialize)]
pub struct RenyiEntropyResult {
    pub renyi_entropy: f64,
    pub q: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct VarianceRatioResult {
    pub vr_stat: f64,
    pub z_score: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct MutualInfoResult {
    pub mutual_info: f64,
    pub lag: usize,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct ProbabilityScore {
    pub overall_score: f64,
    pub max_score: f64,
    pub probability_up: f64,
    pub confidence: String,
    pub detail: Vec<ScoreDetail>,
}

#[derive(Clone, Default, Serialize)]
pub struct ScoreDetail {
    pub indicator: String,
    pub score: f64,
    pub weight: f64,
    pub signal: String,
}

#[derive(Clone, Serialize)]
pub struct Predictions {
    pub linear_regression: Option<LinearRegressionResult>,
    pub ema: Option<EmaResult>,
    pub rsi: Option<RsiResult>,
    pub bollinger: Option<BollingerResult>,
    pub fourier: Option<FourierResult>,
    pub volatility: Option<VolatilityResult>,
    pub ichimoku: Option<IchimokuResult>,
    pub correlation: Option<CorrelationResult>,
    pub entropy: Option<EntropyResult>,
    pub roc: Option<RocResult>,
    pub z_score: Option<ZScoreResult>,
    pub macd: Option<MacdResult>,
    pub stochastic: Option<StochasticResult>,
    pub williams_r: Option<WilliamsResult>,
    pub cci: Option<CciResult>,
    pub adx: Option<AdxResult>,
    pub parabolic_sar: Option<ParabolicSarResult>,
    pub elder_ray: Option<ElderRayResult>,
    pub choppiness: Option<ChoppinessResult>,
    pub supertrend: Option<SuperTrendResult>,
    pub markov: Option<MarkovResult>,
    pub path_signature: Option<PathSignatureResult>,
    pub vortex: Option<VortexResult>,
    pub kama: Option<KamaResult>,
    pub cmo: Option<CmoResult>,
    pub ou_process: Option<OUProcessResult>,
    pub dpo: Option<DpoResult>,
    pub aroon: Option<AroonResult>,
    pub fisher: Option<FisherResult>,
    pub tsi: Option<TsiResult>,
    pub kst: Option<KstResult>,
    pub fractal_dim: Option<FractalDimResult>,
    pub perm_entropy: Option<PermEntropyResult>,
    pub chaikin_vol: Option<ChaikinVolResult>,
    pub lyapunov: Option<LyapunovResult>,
    pub skewness: Option<SkewnessResult>,
    pub kurtosis: Option<KurtosisResult>,
    pub hill_tail: Option<HillTailResult>,
    pub dfa: Option<DfaResult>,
    pub renyi_entropy: Option<RenyiEntropyResult>,
    pub variance_ratio: Option<VarianceRatioResult>,
    pub mutual_info: Option<MutualInfoResult>,
    pub probability: Option<ProbabilityScore>,
    /// Extended results: new indicators from Batch 4+
    /// Keys are indicator names, values are serialized result structs
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    pub extra: HashMap<String, serde_json::Value>,
}
