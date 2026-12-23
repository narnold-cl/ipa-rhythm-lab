"""Spectral analysis: STFT power spectra and LPC formant estimation."""

import numpy as np

from ipa_rhythm_lab.analysis.frames import FrameGrid, extract_frames


def stft_power(
    audio: np.ndarray,
    grid: FrameGrid,
    n_fft: int,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (power_spectra, frequencies_hz) for a Hann-windowed frame grid."""
    frames = extract_frames(audio, grid)
    window = np.hanning(grid.frame_length)
    spectra = np.fft.rfft(frames * window, n=n_fft, axis=1)
    power = np.abs(spectra) ** 2
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    return power, frequencies


def levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Solve the LPC normal equations; returns [1, a1, ..., a_order]."""
    a = np.zeros(order + 1)
    a[0] = 1.0
    error = r[0]
    for i in range(1, order + 1):
        acc = r[i] + float(np.dot(a[1:i], r[i - 1 : 0 : -1]))
        if abs(error) < 1e-20:
            break
        k = -acc / error
        previous = a.copy()
        a[i] = k
        for j in range(1, i):
            a[j] = previous[j] + k * previous[i - j]
        error *= 1.0 - k * k
        if error <= 0:
            error = 1e-12
    return a


def lpc_formants(
    frame: np.ndarray,
    sample_rate: int,
    order: int = 16,
    n_formants: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate up to ``n_formants`` (frequency, bandwidth) pairs via LPC roots.

    Missing formants are returned as NaN so callers can distinguish estimated
    values from interpolated ones.
    """
    x = np.asarray(frame, dtype=np.float64)
    if x.size < order + 4 or float(np.dot(x, x)) < 1e-12:
        return np.full(n_formants, np.nan), np.full(n_formants, np.nan)
    x = x * np.hanning(x.size)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    r = np.correlate(x, x, mode="full")[x.size - 1 : x.size + order]
    r[0] += 1e-10
    a = levinson_durbin(r, order)
    if not np.all(np.isfinite(a)):
        return np.full(n_formants, np.nan), np.full(n_formants, np.nan)
    try:
        roots = np.roots(a)
    except np.linalg.LinAlgError:
        return np.full(n_formants, np.nan), np.full(n_formants, np.nan)

    candidates: list[tuple[float, float]] = []
    for root in roots:
        magnitude = abs(root)
        if magnitude <= 0 or magnitude >= 1.0:
            continue
        angle = np.angle(root)
        if angle <= 0:
            continue
        freq = angle * sample_rate / (2.0 * np.pi)
        bandwidth = -np.log(magnitude) * sample_rate / np.pi
        if not (90.0 <= freq <= 0.95 * sample_rate / 2):
            continue
        if not (40.0 <= bandwidth <= 1500.0):
            continue
        candidates.append((float(freq), float(bandwidth)))
    candidates.sort()
    freqs = np.full(n_formants, np.nan)
    bws = np.full(n_formants, np.nan)
    for index, (freq, bandwidth) in enumerate(candidates[:n_formants]):
        freqs[index] = freq
        bws[index] = bandwidth
    return freqs, bws
