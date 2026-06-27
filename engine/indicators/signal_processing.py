"""Signal processing indicators.
Ported from: src/indicators/signal_processing.rs
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

from engine.candle import Candle
from engine.math_utils import closes, highs, lows, typical, mean, std_dev, compute_ema_values, highest, lowest


# ─── Result Structs ──────────────────────────────────────────────────────────

@dataclass
class DctResult:
    trend_value: float = 0.0
    num_coefficients_kept: int = 0
    compression_ratio: float = 0.0


@dataclass
class KernelRegressionResult:
    estimated_price: float = 0.0
    velocity: float = 0.0


@dataclass
class HendersonResult:
    smoothed: List[float] = field(default_factory=list)
    trend_cycle: float = 0.0


@dataclass
class BandpassResult:
    cycle_component: List[float] = field(default_factory=list)
    trend: List[float] = field(default_factory=list)


@dataclass
class SingularSpectrumResult:
    trend: List[float] = field(default_factory=list)
    cycle: List[float] = field(default_factory=list)
    residual: List[float] = field(default_factory=list)


@dataclass
class EmpiricalWaveletResult:
    band_energies: List[float] = field(default_factory=list)
    dominant_band: int = 0


# ─── 1. Discrete Cosine Transform (DCT-II) ──────────────────────────────────

def _dct_forward(x: List[float]) -> List[float]:
    """Compute DCT-II: X[k] = 2 * sum(x[n] * cos(pi*k*(2n+1)/(2N)), n=0..N-1)"""
    n = len(x)
    result = [0.0] * n
    for k in range(n):
        s = 0.0
        for nn, val in enumerate(x):
            s += val * math.cos(math.pi * k * (2 * nn + 1) / (2 * n))
        result[k] = 2.0 * s
    return result


def _dct_inverse(coeffs: List[float]) -> List[float]:
    """Inverse DCT: x[n] = (1/N) * sum(X[k] * cos(pi*k*(2n+1)/(2N)), k=0..N-1)
    with first term halved (standard convention)
    """
    n = len(coeffs)
    result = [0.0] * n
    for nn in range(n):
        s = coeffs[0] * 0.5
        for k in range(1, n):
            s += coeffs[k] * math.cos(math.pi * k * (2 * nn + 1) / (2 * n))
        result[nn] = s / n
    return result


def compute_dct(candles: List[Candle]) -> Optional[DctResult]:
    prices = closes(candles)
    n = len(prices)
    if n < 16:
        return None

    window = 128 if n >= 128 else min(64, n)
    start = n - window
    sl = prices[start:]

    coeffs = _dct_forward(sl)

    num_keep = 5
    filtered = [0.0] * window
    for k in range(min(num_keep, window)):
        filtered[k] = coeffs[k]

    reconstructed = _dct_inverse(filtered)
    trend_value = reconstructed[-1] if reconstructed else 0.0

    return DctResult(
        trend_value=trend_value,
        num_coefficients_kept=num_keep,
        compression_ratio=num_keep / window,
    )


# ─── 2. Nadaraya-Watson Kernel Regression ───────────────────────────────────

def compute_kernel_regression(candles: List[Candle]) -> Optional[KernelRegressionResult]:
    prices = closes(candles)
    n = len(prices)
    if n < 10:
        return None

    window_size = min(50, n)
    start = n - window_size
    window = prices[start:]

    sd = std_dev(window)
    if sd <= 0.0:
        return None
    h = 0.5 * sd * (window_size ** (-0.2))
    h2 = 2.0 * h * h

    target = window_size - 1
    t = float(target)

    weighted_sum = 0.0
    weight_sum = 0.0
    weighted_sum_deriv = 0.0

    for s, y_s in enumerate(window):
        diff = t - s
        k = math.exp(-diff * diff / h2)
        weighted_sum += k * y_s
        weight_sum += k
        weighted_sum_deriv += k * (-2.0 * diff / h2) * y_s

    if abs(weight_sum) < 1e-15:
        return None

    estimated_price = weighted_sum / weight_sum
    velocity = weighted_sum_deriv / weight_sum

    return KernelRegressionResult(estimated_price=estimated_price, velocity=velocity)


# ─── 3. Henderson Moving Average (13-term symmetric) ────────────────────────

def _henderson_weights_13() -> List[float]:
    return [
        -0.019, -0.028, 0.0, 0.066, 0.147, 0.214, 0.240,
        0.214, 0.147, 0.066, 0.0, -0.028, -0.019,
    ]


def compute_henderson(candles: List[Candle]) -> Optional[HendersonResult]:
    prices = closes(candles)
    n = len(prices)
    if n < 13:
        return None

    weights = _henderson_weights_13()
    half = 6
    smoothed: List[float] = []

    for i in range(n):
        if i < half or i + half >= n:
            lo = i - half if i >= half else 0
            hi = min(i + half + 1, n)
            sl = prices[lo:hi]
            smoothed.append(mean(sl))
        else:
            val = 0.0
            for j, w in enumerate(weights):
                val += w * prices[i - half + j]
            smoothed.append(val)

    trend_cycle = smoothed[-1] if smoothed else 0.0
    return HendersonResult(smoothed=smoothed, trend_cycle=trend_cycle)


# ─── 4. Baxter-King Bandpass Filter ─────────────────────────────────────────

def compute_bandpass(candles: List[Candle]) -> Optional[BandpassResult]:
    prices = closes(candles)
    n = len(prices)
    if n < 32:
        return None

    p1 = 8.0
    p2 = 32.0
    k = 12

    weights = [0.0] * (2 * k + 1)
    weights[k] = 2.0 * (1.0 / p1 - 1.0 / p2)

    for i in range(1, k + 1):
        ki = float(i)
        w = math.sin(2.0 * math.pi * ki / p1) - math.sin(2.0 * math.pi * ki / p2)
        val = w / (math.pi * ki)
        weights[k + i] = val
        weights[k - i] = val

    wsum = sum(weights)
    adjustment = wsum / len(weights)
    weights = [w - adjustment for w in weights]

    cycle_component = [0.0] * n
    for i in range(k, n - k):
        val = 0.0
        for j in range(len(weights)):
            val += weights[j] * prices[i - k + j]
        cycle_component[i] = val

    trend = [p - c for p, c in zip(prices, cycle_component)]

    return BandpassResult(cycle_component=cycle_component, trend=trend)


# ─── 5. Singular Spectrum Analysis (enhanced) ───────────────────────────────

def _power_iteration(
    matrix: List[List[float]], rows: int, cols: int, max_iter: int = 200, tol: float = 1e-10
) -> Optional[tuple]:
    """Power iteration to find the dominant singular triplet of a matrix.
    Returns (sigma, u, v) where A ≈ sigma * u * v^T
    """
    if rows == 0 or cols == 0:
        return None

    v = [((i * 1.618) % 1.0) + 0.1 for i in range(cols)]
    vnorm = math.sqrt(sum(x * x for x in v))
    v = [x / vnorm for x in v]

    sigma = 0.0
    for _ in range(max_iter):
        # u = A * v
        u = [0.0] * rows
        for i in range(rows):
            for j in range(cols):
                u[i] += matrix[i][j] * v[j]
        unorm = math.sqrt(sum(x * x for x in u))
        if unorm < 1e-15:
            return None
        u = [x / unorm for x in u]

        # v = A^T * u
        v_new = [0.0] * cols
        for j in range(cols):
            for i in range(rows):
                v_new[j] += matrix[i][j] * u[i]
        vnorm = math.sqrt(sum(x * x for x in v_new))
        if vnorm < 1e-15:
            return None
        v_new = [x / vnorm for x in v_new]

        # sigma = u^T * A * v_new
        new_sigma = 0.0
        for i in range(rows):
            for j in range(cols):
                new_sigma += u[i] * matrix[i][j] * v_new[j]

        if abs(new_sigma - sigma) < tol:
            return (new_sigma, u, v_new)
        sigma = new_sigma
        v = v_new

    # Return best
    u = [0.0] * rows
    for i in range(rows):
        for j in range(cols):
            u[i] += matrix[i][j] * v[j]
    unorm = math.sqrt(sum(x * x for x in u))
    if unorm > 1e-15:
        u = [x / unorm for x in u]
    return (sigma, u, v)


def _deflate(matrix: List[List[float]], sigma: float, u: List[float], v: List[float], rows: int, cols: int) -> None:
    for i in range(rows):
        for j in range(cols):
            matrix[i][j] -= sigma * u[i] * v[j]


def _diagonal_average(sigma: float, u: List[float], v: List[float], n: int, l: int) -> List[float]:
    k = n - l + 1
    result = [0.0] * n
    counts = [0] * n

    for i in range(l):
        for j in range(k):
            idx = i + j
            if idx < n:
                result[idx] += sigma * u[i] * v[j]
                counts[idx] += 1

    for i in range(n):
        if counts[i] > 0:
            result[i] /= counts[i]

    return result


def compute_ssa(candles: List[Candle]) -> Optional[SingularSpectrumResult]:
    prices = closes(candles)
    n = len(prices)
    if n < 20:
        return None

    l = max(4, min(n // 3, n // 2))
    k = n - l + 1

    # Build trajectory matrix
    trajectory = [[prices[i + j] for j in range(k)] for i in range(l)]

    # Extract top 3 singular triplets via power iteration + deflation
    num_triplets = 3
    working_matrix = [row[:] for row in trajectory]
    triplets = []

    for _ in range(num_triplets):
        result = _power_iteration(working_matrix, l, k, 200, 1e-10)
        if result is None:
            break
        sigma, u, v = result
        _deflate(working_matrix, sigma, u, v, l, k)
        triplets.append((sigma, u, v))

    if not triplets:
        return None

    trend = [0.0] * n
    cycle = [0.0] * n

    if len(triplets) >= 1:
        s, u, v = triplets[0]
        comp = _diagonal_average(s, u, v, n, l)
        for i in range(n):
            trend[i] += comp[i]

    for t_idx in range(1, len(triplets)):
        s, u, v = triplets[t_idx]
        comp = _diagonal_average(s, u, v, n, l)
        for i in range(n):
            cycle[i] += comp[i]

    residual = [p - t - c for p, t, c in zip(prices, trend, cycle)]

    return SingularSpectrumResult(trend=trend, cycle=cycle, residual=residual)


# ─── 6. Empirical Wavelet Transform (simplified) ────────────────────────────

def compute_empirical_wavelet(candles: List[Candle]) -> Optional[EmpiricalWaveletResult]:
    prices = closes(candles)
    n = len(prices)
    if n < 32:
        return None

    half_n = n // 2
    magnitudes = [0.0] * half_n
    for freq in range(1, half_n):
        re = 0.0
        im = 0.0
        for i, p in enumerate(prices):
            angle = 2.0 * math.pi * freq * i / n
            re += p * math.cos(angle)
            im += p * math.sin(angle)
        magnitudes[freq] = math.sqrt(re * re + im * im) / n

    third = half_n // 3

    def find_local_min(range_start: int, range_end: int) -> int:
        rs = max(range_start, 1)
        re = min(range_end, half_n - 2)
        best = rs
        for i in range(rs, re + 1):
            if magnitudes[i] < magnitudes[best]:
                best = i
        return best

    boundary1 = find_local_min(third - third // 4, third + third // 4)
    boundary2 = find_local_min(2 * third - third // 4, 2 * third + third // 4)

    band_energies = [0.0] * 3
    for freq in range(1, half_n):
        if freq <= boundary1:
            band = 0
        elif freq <= boundary2:
            band = 1
        else:
            band = 2
        band_energies[band] += magnitudes[freq] * magnitudes[freq]

    dominant_band = 0
    max_energy = band_energies[0]
    for idx in range(1, 3):
        if band_energies[idx] > max_energy:
            max_energy = band_energies[idx]
            dominant_band = idx

    return EmpiricalWaveletResult(band_energies=band_energies, dominant_band=dominant_band)
