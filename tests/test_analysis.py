import numpy as np

from ipa_rhythm_lab.analysis.annotations import AnnotationSet, apply_edits
from ipa_rhythm_lab.analysis.frames import compute_frame_grid
from ipa_rhythm_lab.analysis.periodicity import harmonic_projection_split
from ipa_rhythm_lab.analysis.pitch import estimate_f0_voicing
from ipa_rhythm_lab.synthesis.base import VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend

SAMPLE_RATE = 16000


def pulse_train(f0: float, duration: float = 1.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    n = int(duration * sample_rate)
    phase = np.cumsum(np.full(n, f0)) / sample_rate
    wraps = np.nonzero(np.diff(np.floor(phase)) > 0)[0] + 1
    signal = np.zeros(n)
    signal[0] = 1.0
    signal[wraps] = 1.0
    return signal


def test_frame_grid_timing():
    grid = compute_frame_grid(16000, 400, 160)
    assert grid.n_frames == int(np.ceil((16000 - 400) / 160)) + 1
    assert grid.starts[1] - grid.starts[0] == 160
    centers = grid.center_times(SAMPLE_RATE)
    assert abs(centers[0] - 0.0125) < 1e-9


def test_f0_estimation_on_pulse_train():
    signal = pulse_train(120.0)
    frame = signal[4000:4400]
    f0, confidence = estimate_f0_voicing(frame, SAMPLE_RATE)
    assert confidence > 0.5
    assert abs(f0 - 120.0) / 120.0 < 0.03


def test_unvoiced_noise_is_not_voiced():
    rng = np.random.default_rng(4)
    noise = rng.standard_normal(400) * 0.1
    f0, _ = estimate_f0_voicing(noise, SAMPLE_RATE)
    assert f0 == 0.0


def test_harmonic_projection_split_pure_harmonic():
    impulses = pulse_train(150.0)
    pulse = np.exp(-np.arange(32) / 6.4)
    signal = np.convolve(impulses, pulse)[: impulses.size]
    frame = signal[4000:4400]
    periodic, aperiodic = harmonic_projection_split(frame, SAMPLE_RATE, 150.0)
    total = float(np.mean(frame**2))
    assert periodic / total > 0.9
    assert abs(periodic + aperiodic - total) < 1e-9


def test_backend_analysis_energy_accounting_and_provenance():
    backend = KlattBaselineBackend()
    rhythm_settings = VoiceSettings(sample_rate=SAMPLE_RATE, level_scale=0.3)
    from ipa_rhythm_lab.pipeline import generate

    outcome = generate("", 'tempo: 120\nsequence:\n  - ipa: "za"\n    beat: 0\n    duration_beats: 2', rhythm_settings)
    annotations = outcome["annotations"]
    assert np.allclose(
        annotations.total_power, annotations.periodic_power + annotations.aperiodic_power
    )
    assert annotations.provenance["total_power"] == "measured"
    assert annotations.provenance["periodic_power"] == "estimated"
    voiced = annotations.voiced & (annotations.total_power > 1e-6)
    assert voiced.any()
    ratios = annotations.periodic_power[voiced] / annotations.total_power[voiced]
    assert float(np.mean(ratios)) > 0.5


def test_annotation_npz_roundtrip(tmp_path):
    backend = KlattBaselineBackend()
    from ipa_rhythm_lab.pipeline import generate

    outcome = generate("", 'tempo: 120\nsequence:\n  - ipa: "a"\n    beat: 0\n    duration_beats: 1', VoiceSettings(level_scale=0.3))
    annotations = outcome["annotations"]
    path = tmp_path / "ann.npz"
    annotations.save_npz(path)
    restored = AnnotationSet.load_npz(path)
    assert np.allclose(restored.periodic_power, annotations.periodic_power)
    assert np.allclose(restored.f0, annotations.f0)
    assert restored.provenance == annotations.provenance
    assert restored.metadata_dict()["energy_unit"] == "linear mean-square power"


def test_edits_are_non_destructive_and_track_provenance():
    backend = KlattBaselineBackend()
    from ipa_rhythm_lab.pipeline import generate

    outcome = generate("", 'tempo: 120\nsequence:\n  - ipa: "a"\n    beat: 0\n    duration_beats: 2', VoiceSettings(level_scale=0.3))
    annotations = outcome["annotations"]
    original = annotations.periodic_power.copy()
    edited = apply_edits(
        annotations,
        [{"start_time": 0.3, "end_time": 0.8, "field": "periodic_power", "mode": "multiply", "value": 2.0}],
    )
    assert np.allclose(annotations.periodic_power, original)
    mask = (edited.time >= 0.3) & (edited.time <= 0.8)
    assert np.allclose(edited.periodic_power[mask], original[mask] * 2.0, rtol=1e-6)
    assert edited.provenance["periodic_power"] == "edited"
    assert annotations.provenance["periodic_power"] == "estimated"
    assert len(edited.edits) == 1
    assert np.allclose(edited.total_power, edited.periodic_power + edited.aperiodic_power)
