"""Periodic/aperiodic energy decomposition.

Method (documented approximation, see docs/analysis.md): for each analysis
frame the total power is the time-domain mean square of the frame. For voiced
frames, a least-squares harmonic model (sine/cosine pairs at integer multiples
of the estimated F0, plus DC, up to 4 kHz) is fitted to the frame; the power
of the fitted harmonic component is the periodic power and the remainder is
aperiodic power. Unvoiced frames are entirely aperiodic. The two component
powers always sum exactly to the total power, which makes energy accounting
tests exact.

This is a labelled harmonic-plus-noise approximation, NOT a WORLD/STRAIGHT-
grade decomposition. Noise that happens to correlate with the harmonic basis
is absorbed into the periodic component, and F0 estimation errors leak
periodic energy into the aperiodic component. All powers are linear
mean-square power (never dB).
"""

import numpy as np

from ipa_rhythm_lab.analysis.frames import FrameGrid, extract_frames

_MAX_HARMONIC_FREQ = 4000.0


def harmonic_projection_split(
    frame: np.ndarray,
    sample_rate: int,
    f0: float,
    max_harmonic_freq: float = _MAX_HARMONIC_FREQ,
) -> tuple[float, float]:
    """Return (periodic_power, aperiodic_power) for one frame via harmonic LS fit."""
    total = float(np.mean(frame**2)) if frame.size else 0.0
    if total <= 0 or f0 <= 0:
        return 0.0, total
    n = frame.size
    max_harmonics = max(1, int(max_harmonic_freq / f0))
    max_harmonics = min(max_harmonics, max(1, n // 4))
    t = np.arange(n) / sample_rate
    phase = 2.0 * np.pi * f0 * np.outer(t, np.arange(1, max_harmonics + 1))
    design = np.empty((n, 2 * max_harmonics + 1))
    design[:, 0] = 1.0
    design[:, 1::2] = np.cos(phase)
    design[:, 2::2] = np.sin(phase)
    try:
        coeffs, _, _, _ = np.linalg.lstsq(design, frame, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, total
    fit = design @ coeffs
    periodic = float(np.mean(fit**2))
    periodic = min(max(periodic, 0.0), total)
    return periodic, total - periodic


def analyze_periodicity(
    audio: np.ndarray,
    sample_rate: int,
    grid: FrameGrid,
    f0_track: np.ndarray,
    voicing_prob: np.ndarray,
    voiced: np.ndarray,
    threshold: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (total_power, periodic_power, aperiodic_power) per frame."""
    frames = extract_frames(audio, grid)
    total = np.zeros(grid.n_frames)
    periodic = np.zeros(grid.n_frames)
    for index in range(grid.n_frames):
        frame = frames[index]
        frame_total = float(np.mean(frame**2)) if frame.size else 0.0
        total[index] = frame_total
        if not voiced[index] or voicing_prob[index] < threshold or f0_track[index] <= 0:
            periodic[index] = 0.0
            continue
        periodic[index], _ = harmonic_projection_split(frame, sample_rate, f0_track[index])
    aperiodic = np.maximum(total - periodic, 0.0)
    return total, periodic, aperiodic
