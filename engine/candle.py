"""Candle data structures and binary I/O.
Replaces: src/math/structs.rs (Candle struct + all result types)
Binary format: u64 LE timestamp + 4x f32 LE OHLC = 24 bytes per candle
"""
import struct
import math
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any

CANDLE_STRUCT = struct.Struct("<Qffff")  # u64 ts + 4x f32 OHLC
CANDLE_SIZE = 24


@dataclass
class Candle:
    timestamp: int = 0
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0

    @staticmethod
    def new(timestamp: int, price: float) -> "Candle":
        """Create a new candle from a single price (for tick processing)."""
        return Candle(timestamp=timestamp, open=price, high=price, low=price, close=price)

    def update(self, price: float) -> None:
        """Update candle with a new tick price."""
        if not math.isfinite(price):
            return
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.close = price

    def to_bytes(self) -> bytes:
        """Serialize to 24-byte binary format."""
        return CANDLE_STRUCT.pack(
            self.timestamp,
            self.open,
            self.high,
            self.low,
            self.close,
        )

    @staticmethod
    def from_bytes(buf: bytes) -> "Candle":
        """Deserialize from 24-byte binary format."""
        if len(buf) < CANDLE_SIZE:
            return Candle()
        ts, o, h, l, c = CANDLE_STRUCT.unpack_from(buf)
        sanitize = lambda v: v if math.isfinite(v) else 0.0
        return Candle(
            timestamp=ts,
            open=sanitize(o),
            high=sanitize(h),
            low=sanitize(l),
            close=sanitize(c),
        )

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "open": round(self.open, 2),
            "high": round(self.high, 2),
            "low": round(self.low, 2),
            "close": round(self.close, 2),
        }


# ─── Result types (replaces all structs in structs.rs) ───────────────────────

@dataclass
class LinearRegressionResult:
    predicted_close: float = 0.0
    slope: float = 0.0
    r_squared: float = 0.0
    direction: str = ""

@dataclass
class FibonacciResult:
    high: float = 0.0
    low: float = 0.0
    retracement_236: float = 0.0
    retracement_382: float = 0.0
    retracement_500: float = 0.0
    retracement_618: float = 0.0
    retracement_786: float = 0.0
    extension_1272: float = 0.0
    extension_1618: float = 0.0
    extension_2618: float = 0.0

@dataclass
class EmaResult:
    ema9: float = 0.0
    ema21: float = 0.0
    crossover: str = ""
    trend: str = ""

@dataclass
class RsiResult:
    value: float = 0.0
    signal: str = ""

@dataclass
class BollingerResult:
    upper: float = 0.0
    middle: float = 0.0
    lower: float = 0.0
    bandwidth: float = 0.0
    percent_b: float = 0.0
    squeeze: str = ""

@dataclass
class PivotPointsResult:
    pp: float = 0.0
    r1: float = 0.0
    r2: float = 0.0
    r3: float = 0.0
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0

@dataclass
class FourierResult:
    dominant_periods: List[int] = field(default_factory=list)
    dominant_magnitudes: List[float] = field(default_factory=list)
    cycle_direction: str = ""

@dataclass
class VolatilityResult:
    std_dev: float = 0.0
    classification: str = ""

@dataclass
class IchimokuResult:
    tenkan_sen: Optional[float] = None
    kijun_sen: Optional[float] = None
    senkou_span_a: Optional[float] = None
    senkou_span_b: Optional[float] = None
    chikou_span: Optional[float] = None

@dataclass
class WmaResult:
    wma_10: Optional[float] = None
    hull_ma_9: Optional[float] = None

@dataclass
class CorrelationResult:
    auto_corr_lag1: float = 0.0
    interpretation: str = ""

@dataclass
class EntropyResult:
    sample_entropy: Optional[float] = None
    hurst_exponent: Optional[float] = None
    market_type: str = ""

@dataclass
class RocResult:
    roc_5: Optional[float] = None
    roc_10: Optional[float] = None
    momentum: str = ""

@dataclass
class ZScoreResult:
    z_score: float = 0.0
    outlier: bool = False

@dataclass
class MacdResult:
    macd_line: float = 0.0
    signal_line: float = 0.0
    histogram: float = 0.0
    crossover: str = ""

@dataclass
class AtrResult:
    atr: float = 0.0
    normalized_atr: float = 0.0

@dataclass
class StochasticResult:
    k: float = 0.0
    d: float = 0.0
    signal: str = ""

@dataclass
class WilliamsResult:
    wr: float = 0.0
    signal: str = ""

@dataclass
class CciResult:
    cci: float = 0.0
    signal: str = ""

@dataclass
class AdxResult:
    adx: float = 0.0
    pdi: float = 0.0
    ndi: float = 0.0
    trend_strength: str = ""

@dataclass
class ParabolicSarResult:
    sar: Optional[float] = None
    trend: str = ""

@dataclass
class DonchianResult:
    upper: float = 0.0
    lower: float = 0.0
    width: float = 0.0

@dataclass
class KeltnerResult:
    upper: float = 0.0
    middle: float = 0.0
    lower: float = 0.0

@dataclass
class ElderRayResult:
    bull_power: float = 0.0
    bear_power: float = 0.0
    signal: str = ""

@dataclass
class ChoppinessResult:
    ci: float = 0.0
    market_type: str = ""

@dataclass
class KalmanResult:
    estimated: float = 0.0
    velocity: float = 0.0
    residual: float = 0.0

@dataclass
class SuperTrendResult:
    value: Optional[float] = None
    trend: str = ""
    direction: str = ""

@dataclass
class MarkovResult:
    p_up_given_up: float = 0.0
    p_down_given_down: float = 0.0
    steady_state_up: float = 0.0
    regime: str = ""

@dataclass
class PathSignatureResult:
    sig0: float = 0.0
    sig1: float = 0.0
    sig2: float = 0.0
    signal: str = ""

@dataclass
class GarmanKlassResult:
    variance: float = 0.0
    volatility: float = 0.0

@dataclass
class ParkinsonResult:
    variance: float = 0.0
    volatility: float = 0.0

@dataclass
class VortexResult:
    vi_plus: float = 0.0
    vi_minus: float = 0.0
    trend: str = ""

@dataclass
class KamaResult:
    kama: float = 0.0
    efficiency_ratio: float = 0.0

@dataclass
class CmoResult:
    cmo: float = 0.0
    signal: str = ""

@dataclass
class OUProcessResult:
    theta: float = 0.0
    mu: float = 0.0
    sigma: float = 0.0
    half_life: float = 0.0

@dataclass
class DpoResult:
    dpo: float = 0.0
    signal: str = ""

@dataclass
class AroonResult:
    aroon_up: float = 0.0
    aroon_down: float = 0.0
    aroon_osc: float = 0.0
    signal: str = ""

@dataclass
class FisherResult:
    fisher: float = 0.0
    trigger: float = 0.0
    signal: str = ""

@dataclass
class TsiResult:
    tsi: float = 0.0
    signal: str = ""

@dataclass
class KstResult:
    kst: float = 0.0
    signal: str = ""

@dataclass
class DemaResult:
    dema: float = 0.0

@dataclass
class FractalDimResult:
    fractal_dim: float = 0.0
    hurst_from_fd: float = 0.0
    market_type: str = ""

@dataclass
class PermEntropyResult:
    perm_entropy: float = 0.0
    normalized: float = 0.0
    signal: str = ""

@dataclass
class ChaikinVolResult:
    chaikin_vol: float = 0.0
    signal: str = ""

@dataclass
class LyapunovResult:
    exponent: float = 0.0
    signal: str = ""

@dataclass
class SkewnessResult:
    skewness: float = 0.0
    signal: str = ""

@dataclass
class KurtosisResult:
    kurtosis: float = 0.0
    signal: str = ""

@dataclass
class HillTailResult:
    tail_index: float = 0.0
    signal: str = ""

@dataclass
class DfaResult:
    alpha: float = 0.0
    interpretation: str = ""

@dataclass
class RenyiEntropyResult:
    renyi_entropy: float = 0.0
    q: float = 0.0
    signal: str = ""

@dataclass
class MaxDrawdownResult:
    max_drawdown: float = 0.0
    max_drawdown_duration: int = 0

@dataclass
class SharpeRatioResult:
    sharpe_ratio: float = 0.0
    mean_return: float = 0.0
    volatility: float = 0.0

@dataclass
class SortinoRatioResult:
    sortino_ratio: float = 0.0
    downside_deviation: float = 0.0

@dataclass
class VaRResult:
    var_95: float = 0.0
    var_99: float = 0.0

@dataclass
class CVaRResult:
    cvar_95: float = 0.0
    cvar_99: float = 0.0

@dataclass
class KellyCriterionResult:
    kelly_fraction: float = 0.0
    win_rate: float = 0.0
    payoff_ratio: float = 0.0

@dataclass
class OmegaRatioResult:
    omega: float = 0.0

@dataclass
class GarchResult:
    current_variance: float = 0.0
    current_volatility: float = 0.0
    annualized_volatility: float = 0.0
    omega: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0

@dataclass
class EWMAResult:
    current_variance: float = 0.0
    current_volatility: float = 0.0
    annualized_volatility: float = 0.0
    lambda_: float = 0.0

@dataclass
class HPFilterResult:
    trend: List[float] = field(default_factory=list)
    cycle: List[float] = field(default_factory=list)
    last_trend: float = 0.0
    last_cycle: float = 0.0

@dataclass
class CornishFisherVaRResult:
    var_95: float = 0.0
    var_99: float = 0.0
    skewness: float = 0.0
    excess_kurtosis: float = 0.0

@dataclass
class MonteCarloVaRResult:
    var_95: float = 0.0
    var_99: float = 0.0
    mean_simulated_return: float = 0.0
    simulated_paths: int = 0

@dataclass
class BootstrapCIResult:
    mean_return: float = 0.0
    ci_lower: float = 0.0
    ci_upper: float = 0.0

@dataclass
class HaarDenoiseResult:
    denoised_price: float = 0.0
    snr: float = 0.0

@dataclass
class EMDResult:
    imf: List[float] = field(default_factory=list)
    residual: List[float] = field(default_factory=list)
    last_imf: float = 0.0
    last_residual: float = 0.0

@dataclass
class SSAResult:
    trend: List[float] = field(default_factory=list)
    residual: List[float] = field(default_factory=list)
    last_trend: float = 0.0
    last_residual: float = 0.0

@dataclass
class MaxAdverseExcursionResult:
    mae_pct: float = 0.0
    worst_case_direction: str = ""

@dataclass
class MaxFavorableExcursionResult:
    mfe_pct: float = 0.0
    efficiency_ratio: float = 0.0

@dataclass
class OmegaThresholdResult:
    omega_neg1: float = 0.0
    omega_0: float = 0.0
    omega_half: float = 0.0
    omega_1: float = 0.0

@dataclass
class GainToPainResult:
    gpr: float = 0.0

@dataclass
class TailRatioResult:
    tail_ratio: float = 0.0

@dataclass
class ProfitFactorResult:
    profit_factor: float = 0.0

@dataclass
class CalmarRatioResult:
    calmar_ratio: float = 0.0

@dataclass
class SterlingRatioResult:
    sterling_ratio: float = 0.0

@dataclass
class VarianceRatioResult:
    vr_stat: float = 0.0
    z_score: float = 0.0
    signal: str = ""

@dataclass
class MutualInfoResult:
    mutual_info: float = 0.0
    lag: int = 0
    signal: str = ""

@dataclass
class ScoreDetail:
    indicator: str = ""
    score: float = 0.0
    weight: float = 0.0
    signal: str = ""

@dataclass
class GjrGarchResult:
    current_variance: float = 0.0
    current_vol: float = 0.0
    annualized_vol: float = 0.0
    alpha: float = 0.0
    gamma: float = 0.0
    beta: float = 0.0
    omega: float = 0.0
    leverage_effect: bool = False

@dataclass
class EGarchResult:
    log_variance: float = 0.0
    current_vol: float = 0.0
    annualized_vol: float = 0.0
    gamma: float = 0.0
    omega: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0

@dataclass
class Garch21Result:
    current_variance: float = 0.0
    current_vol: float = 0.0
    annualized_vol: float = 0.0
    alpha1: float = 0.0
    alpha2: float = 0.0
    beta: float = 0.0
    omega: float = 0.0

@dataclass
class ComponentGarchResult:
    long_run_variance: float = 0.0
    current_variance: float = 0.0
    current_vol: float = 0.0
    annualized_vol: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    rho: float = 0.0
    phi: float = 0.0

@dataclass
class ParkinsonVolResult:
    volatility: float = 0.0
    annualized_vol: float = 0.0

@dataclass
class MeilijsonVolResult:
    volatility: float = 0.0
    annualized_vol: float = 0.0

# ─── Volatility_new result types (replaces volatility_new.rs structs) ────────

@dataclass
class YangZhangResult:
    volatility: float = 0.0
    overnight_var: float = 0.0
    close_to_close_var: float = 0.0
    rogers_satchell_var: float = 0.0

@dataclass
class RogersSatchellResult:
    volatility: float = 0.0
    variance: float = 0.0

@dataclass
class BipowerVariationResult:
    volatility: float = 0.0
    bipower_var: float = 0.0

@dataclass
class RealizedVarianceResult:
    volatility: float = 0.0
    variance: float = 0.0

@dataclass
class GarmanKlassYangZhangResult:
    volatility: float = 0.0
    overnight_var: float = 0.0
    intraday_var: float = 0.0
    rs_var: float = 0.0

@dataclass
class ScoreDetail:
    indicator: str = ""
    score: float = 0.0
    weight: float = 0.0
    signal: str = ""

@dataclass
class ProbabilityScore:
    overall_score: float = 0.0
    max_score: float = 0.0
    probability_up: float = 0.0
    confidence: str = ""
    detail: List[ScoreDetail] = field(default_factory=list)


@dataclass
class StochRsiResult:
    stoch_rsi: float = 0.0
    k: float = 0.0
    d: float = 0.0
    signal: str = ""

@dataclass
class UltimateOscillatorResult:
    uo: float = 0.0
    signal: str = ""

@dataclass
class PpoResult:
    ppo: float = 0.0
    signal_line: float = 0.0
    histogram: float = 0.0
    signal: str = ""

@dataclass
class TrixResult:
    trix: float = 0.0
    signal: str = ""

@dataclass
class BalanceOfPowerResult:
    bop: float = 0.0
    smoothed: float = 0.0
    signal: str = ""

@dataclass
class RviResult:
    rvi: float = 0.0
    signal_line: float = 0.0
    signal: str = ""

@dataclass
class SchaffTrendCycleResult:
    stc: float = 0.0
    signal: str = ""

@dataclass
class ZlemaResult:
    zlema: float = 0.0
    signal: str = ""

@dataclass
class AlmaResult:
    alma: float = 0.0
    signal: str = ""

@dataclass
class T3Result:
    t3: float = 0.0
    signal: str = ""

@dataclass
class McginleyDynamicResult:
    mcginley: float = 0.0
    signal: str = ""

@dataclass
class ConnorsRsiResult:
    crsi: float = 0.0
    rsi_close: float = 0.0
    rsi_streak: float = 0.0
    roc_rank: float = 0.0
    signal: str = ""

@dataclass
class MassIndexResult:
    mass_index: float = 0.0
    reversal: bool = False
    signal: str = ""


def result_to_dict(obj) -> dict:
    """Convert a dataclass to dict, handling nested lists and Optional types."""
    if obj is None:
        return None
    if hasattr(obj, '__dataclass_fields__'):
        d = {}
        for f in obj.__dataclass_fields__:
            val = getattr(obj, f)
            if val is None:
                continue
            if isinstance(val, list):
                d[f] = [result_to_dict(v) if hasattr(v, '__dataclass_fields__') else v for v in val]
            elif hasattr(val, '__dataclass_fields__'):
                d[f] = result_to_dict(val)
            else:
                d[f] = val
        return d
    return obj
