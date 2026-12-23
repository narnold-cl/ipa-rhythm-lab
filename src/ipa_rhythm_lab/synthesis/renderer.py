"""Harmonic-plus-noise rendering engine shared by synthesis and re-synthesis.

The engine renders two independent paths:

- a periodic path: a pulse train at the track F0, shaped by a glottal pulse
  and a cascade of four time-varying formant resonators;
- an aperiodic path: white noise shaped by its own cascade of resonators.

Each path is then gain-matched per control block so its measured power equals
the requested target power. This makes periodic and aperiodic energy genuinely
independent, editable controls rather than visual annotations.

All powers are linear mean-square power. Filters are second-order resonators
with the classic Klatt coefficient convention; coefficients update once per
control block (default 5 ms) with filter state carried across blocks.
"""

import numpy as np
from scipy.signal import butter, lfilter

from ipa_rhythm_lab.config import CLIPPING_PEAK, NORMALIZE_PEAK
from ipa_rhythm_lab.synthesis.base import TrackSet

_RESONATOR_COUNT = 4
_PULSE_TAPS = 32


def _resonator_coeffs(freq: float, bandwidth: float, sample_rate: int) -> tuple[list, list] | None:
    if freq <= 0 or bandwidth <= 0:
        return None
    t = 1.0 / sample_rate
    c = -np.exp(-2.0 * np.pi * bandwidth * t)
    b = 2.0 * np.exp(-np.pi * bandwidth * t) * np.cos(2.0 * np.pi * freq * t)
    a = 1.0 - b - c
    return [a], [1.0, -b, -c]


class _Cascade:
    def __init__(self, block_size: int, resonators: int = _RESONATOR_COUNT):
        self.block_size = block_size
        self.resonators = resonators
        self.states = [np.zeros(2) for _ in range(resonators)]

    def process(self, blocks: np.ndarray, freqs: np.ndarray, bws: np.ndarray, sample_rate: int) -> np.ndarray:
        n_blocks = blocks.shape[0]
        out = np.empty_like(blocks)
        for index in range(n_blocks):
            frame = blocks[index]
            for res in range(self.resonators):
                coeffs = _resonator_coeffs(freqs[index, res], bws[index, res], sample_rate)
                if coeffs is None:
                    continue
                b, a_den = coeffs
                frame, self.states[res] = lfilter(b, a_den, frame, zi=self.states[res])
            out[index] = frame
        return out.reshape(-1)


def _block_parameters(track: np.ndarray, control_times: np.ndarray, block_times: np.ndarray) -> np.ndarray:
    if track.ndim == 1:
        return np.interp(block_times, control_times, track)
    columns = [np.interp(block_times, control_times, track[:, column]) for column in range(track.shape[1])]
    return np.stack(columns, axis=1)


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or values.size == 0:
        return values
    kernel = np.ones(width) / width
    padded = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _match_block_power(path: np.ndarray, target: np.ndarray, block_size: int, n_samples: int) -> np.ndarray:
    n_blocks = target.shape[0]
    usable = n_blocks * block_size
    if path.size < usable:
        path = np.pad(path, (0, usable - path.size))
    current = path[:usable].copy()
    block_centers = (np.arange(n_blocks) + 0.5) * block_size
    sample_positions = np.arange(usable)
    for _ in range(2):
        blocks = current.reshape(n_blocks, block_size)
        measured = np.mean(blocks**2, axis=1)
        measured_smooth = _moving_average(measured, 3)
        gain = np.zeros(n_blocks)
        active = (target > 0) & (measured_smooth > 1e-20)
        gain[active] = np.sqrt(target[active] / measured_smooth[active])
        gain = np.minimum(gain, 1e4)
        gain_samples = np.interp(sample_positions, block_centers, gain)
        current = current * gain_samples
    return current[:n_samples]


def render_tracks(tracks: TrackSet, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Render a TrackSet to a float32 waveform with independent path powers."""
    sample_rate = tracks.sample_rate
    control_rate = tracks.control_rate
    block_size = max(1, sample_rate // control_rate)
    n_samples = tracks.n_samples
    n_blocks = int(np.ceil(n_samples / block_size))
    info = {"normalized": False, "clipping_prevented": False, "peak": 0.0}
    if n_blocks == 0:
        return np.zeros(0, dtype=np.float32), info

    control_times = (np.arange(tracks.n_control) + 0.5) / control_rate
    block_times = (np.arange(n_blocks) + 0.5) * block_size / sample_rate
    sample_times = np.arange(n_samples) / sample_rate

    f0_blocks = _block_parameters(tracks.f0, control_times, block_times)
    periodic_target = _block_parameters(tracks.periodic_power, control_times, block_times)
    aperiodic_target = _block_parameters(tracks.aperiodic_power, control_times, block_times)
    formant_freq = _block_parameters(tracks.formants_freq, control_times, block_times)
    formant_bw = _block_parameters(tracks.formants_bw, control_times, block_times)
    noise_freq = _block_parameters(tracks.noise_freq, control_times, block_times)
    noise_bw = _block_parameters(tracks.noise_bw, control_times, block_times)

    f0_samples = np.maximum(np.interp(sample_times, block_times, f0_blocks), 30.0)
    phase = np.cumsum(f0_samples) / sample_rate
    wraps = np.nonzero(np.diff(np.floor(phase)) > 0)[0] + 1
    impulses = np.zeros(n_samples)
    impulses[0] = 1.0
    impulses[wraps] = 1.0

    tau = 0.0004 * sample_rate
    pulse = np.exp(-np.arange(_PULSE_TAPS) / max(tau, 1.0))
    periodic_source = lfilter(pulse, [1.0], impulses)

    rng = np.random.default_rng(seed)
    noise_source = rng.standard_normal(n_samples)

    needed = n_blocks * block_size
    periodic_padded = np.pad(periodic_source, (0, max(0, needed - periodic_source.size)))
    noise_padded = np.pad(noise_source, (0, max(0, needed - noise_source.size)))
    periodic_blocks = periodic_padded[:needed].reshape(n_blocks, block_size)
    noise_blocks = noise_padded[:needed].reshape(n_blocks, block_size)

    periodic_path = _Cascade(block_size).process(periodic_blocks, formant_freq, formant_bw, sample_rate)
    noise_path = _Cascade(block_size).process(noise_blocks, noise_freq, noise_bw, sample_rate)

    periodic_b, periodic_a = butter(2, min(5600.0, 0.35 * sample_rate) / (sample_rate / 2), btype="low")
    periodic_path = lfilter(periodic_b, periodic_a, periodic_path)
    noise_b, noise_a = butter(2, 0.45 * sample_rate / (sample_rate / 2), btype="low")
    noise_path = lfilter(noise_b, noise_a, noise_path)

    mix = np.zeros(n_samples)
    mix += _match_block_power(periodic_path, periodic_target, block_size, n_samples)
    mix += _match_block_power(noise_path, aperiodic_target, block_size, n_samples)

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if tracks.prevent_clipping and peak > CLIPPING_PEAK:
        scale_squared = (CLIPPING_PEAK / peak) ** 2
        mix = np.zeros(n_samples)
        mix += _match_block_power(periodic_path, periodic_target * scale_squared, block_size, n_samples)
        mix += _match_block_power(noise_path, aperiodic_target * scale_squared, block_size, n_samples)
        info["clipping_prevented"] = True
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > CLIPPING_PEAK:
            mix = mix * (CLIPPING_PEAK / peak)
            peak = CLIPPING_PEAK
    if tracks.normalize and peak > 0:
        mix = mix * (NORMALIZE_PEAK / peak)
        info["normalized"] = True
        peak = NORMALIZE_PEAK
    info["peak"] = float(np.max(np.abs(mix))) if mix.size else 0.0
    return mix.astype(np.float32), info
