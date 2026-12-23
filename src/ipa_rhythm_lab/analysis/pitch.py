"""F0 and voicing estimation using a normalized square difference function.

This is a compact pYIN-style estimator: the normalized autocorrelation (NSDF)
is computed for lags between ``f0_min`` and ``f0_max``; the highest peak is
taken, preferring the smallest lag among near-equal peaks to reduce octave
errors. The peak value is the voicing probability. It is an established
class of method, but this compact implementation is not a replacement for a
full pYIN/WORLD front end; limitations are documented in docs/analysis.md.
"""

import numpy as np

from ipa_rhythm_lab.config import DEFAULT_F0_MAX, DEFAULT_F0_MIN, VOICING_THRESHOLD


def estimate_f0_voicing(
    frame: np.ndarray,
    sample_rate: int,
    f0_min: float = DEFAULT_F0_MIN,
    f0_max: float = DEFAULT_F0_MAX,
    threshold: float = VOICING_THRESHOLD,
) -> tuple[float, float]:
    """Return (f0_hz, voicing_probability); f0 is 0.0 for unvoiced frames."""
    x = np.asarray(frame, dtype=np.float64)
    x = x - x.mean()
    n = x.size
    if n < 8 or float(np.dot(x, x)) < 1e-12:
        return 0.0, 0.0
    min_lag = max(2, int(sample_rate / f0_max))
    max_lag = min(n - 2, int(sample_rate / f0_min) + 1)
    if min_lag >= max_lag:
        return 0.0, 0.0

    acf = np.correlate(x, x, mode="full")[n - 1 :]
    squares = x * x
    prefix = np.concatenate([[0.0], np.cumsum(squares)])
    total = prefix[n]

    lags = np.arange(min_lag, max_lag + 1)
    overlap = n - lags
    denom = prefix[overlap] + (total - prefix[lags])
    nsdf = 2.0 * acf[lags] / np.maximum(denom, 1e-20)

    if nsdf.size < 3:
        return 0.0, 0.0
    peaks = [
        index
        for index in range(1, nsdf.size - 1)
        if nsdf[index] >= nsdf[index - 1] and nsdf[index] >= nsdf[index + 1]
    ]
    if not peaks:
        return 0.0, float(nsdf.max())
    peak_values = nsdf[peaks]
    best_value = float(peak_values.max())
    if best_value < threshold:
        return 0.0, float(min(1.0, max(0.0, best_value)))
    candidates = [peaks[i] for i in range(len(peaks)) if peak_values[i] >= 0.9 * best_value]
    best = min(candidates)
    confidence = float(min(1.0, max(0.0, nsdf[best])))

    lag = float(lags[best])
    if 0 < best < nsdf.size - 1:
        left, center, right = nsdf[best - 1], nsdf[best], nsdf[best + 1]
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-12:
            lag += 0.5 * (left - right) / denominator
    f0 = sample_rate / lag if lag > 0 else 0.0
    if not (f0_min * 0.8 <= f0 <= f0_max * 1.2):
        return 0.0, confidence
    return float(f0), confidence
