import numpy as np
import pytest

from ipa_rhythm_lab.analysis.annotations import apply_edits, annotations_to_tracks
from ipa_rhythm_lab.pipeline import generate, resynthesize
from ipa_rhythm_lab.synthesis.base import VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend
from ipa_rhythm_lab.synthesis.renderer import render_tracks

SAMPLE_RATE = 16000


@pytest.fixture()
def backend():
    return KlattBaselineBackend()


@pytest.fixture()
def settings():
    return VoiceSettings(sample_rate=SAMPLE_RATE, base_f0=120, level_scale=0.3)


def sustained(ipa: str, settings: VoiceSettings) -> dict:
    rhythm = f'tempo: 120\nsequence:\n  - ipa: "{ipa}"\n    beat: 0\n    duration_beats: 2'
    return generate("", rhythm, settings)


def region_means(annotations, start=0.3, end=0.8) -> tuple[float, float, float]:
    region = (annotations.time >= start) & (annotations.time <= end)
    voiced = region & (annotations.f0 > 0)
    f0 = float(np.mean(annotations.f0[voiced])) if voiced.any() else 0.0
    return (
        float(np.mean(annotations.periodic_power[region])),
        float(np.mean(annotations.aperiodic_power[region])),
        f0,
    )


def analyze_region(backend, audio, start=0.3, end=0.8) -> tuple[float, float, float]:
    return region_means(backend.analyze(audio, SAMPLE_RATE), start, end)


def edit(annotations, field: str, value: float, start=0.3, end=0.8):
    return apply_edits(
        annotations,
        [{"start_time": start, "end_time": end, "field": field, "mode": "multiply", "value": value}],
    )


def path_power(annotations, settings: VoiceSettings, n_samples: int, periodic: bool) -> float:
    tracks = annotations_to_tracks(annotations, settings, n_samples)
    if periodic:
        tracks.aperiodic_power = np.zeros_like(tracks.aperiodic_power)
    else:
        tracks.periodic_power = np.zeros_like(tracks.periodic_power)
    tracks.prevent_clipping = False
    audio, _ = render_tracks(tracks, seed=0)
    times = np.arange(audio.size) / SAMPLE_RATE
    region = (times >= 0.3) & (times <= 0.8)
    return float(np.mean(audio[region] ** 2))


def test_renderer_level_periodic_and_aperiodic_independence(backend, settings):
    outcome = sustained("za", settings)
    annotations = outcome["annotations"]
    n_samples = outcome["result"].samples.size
    periodic_original = path_power(annotations, settings, n_samples, periodic=True)
    aperiodic_original = path_power(annotations, settings, n_samples, periodic=False)

    periodic_edited = edit(annotations, "periodic_power", 2.0)
    assert path_power(periodic_edited, settings, n_samples, periodic=True) / periodic_original == pytest.approx(2.0, rel=0.05)
    assert path_power(periodic_edited, settings, n_samples, periodic=False) == pytest.approx(
        aperiodic_original, rel=1e-6
    )

    aperiodic_edited = edit(annotations, "aperiodic_power", 3.0)
    assert path_power(aperiodic_edited, settings, n_samples, periodic=False) / aperiodic_original == pytest.approx(
        3.0, rel=0.05
    )
    assert path_power(aperiodic_edited, settings, n_samples, periodic=True) == pytest.approx(
        periodic_original, rel=1e-6
    )


def test_periodic_edit_sustained_vowel(backend, settings):
    outcome = sustained("a", settings)
    annotations = outcome["annotations"]
    periodic_before, aperiodic_before, _ = region_means(annotations)
    result = resynthesize(edit(annotations, "periodic_power", 2.0), settings, backend=backend)
    periodic_after, aperiodic_after, _ = analyze_region(backend, result.samples)
    assert periodic_after / periodic_before == pytest.approx(2.0, rel=0.25)
    assert aperiodic_after < 0.1 * periodic_after
    assert aperiodic_after < 0.01


def test_aperiodic_edit_sustained_fricative(backend, settings):
    outcome = sustained("z", settings)
    annotations = outcome["annotations"]
    periodic_before, aperiodic_before, _ = region_means(annotations)
    result = resynthesize(edit(annotations, "aperiodic_power", 3.0), settings, backend=backend)
    periodic_after, aperiodic_after, _ = analyze_region(backend, result.samples)
    assert aperiodic_after / aperiodic_before == pytest.approx(3.0, rel=0.3)
    assert abs(periodic_after - periodic_before) / periodic_before < 0.35


def test_f0_edit_changes_measured_pitch(backend, settings):
    outcome = sustained("a", settings)
    annotations = outcome["annotations"]
    _, _, f0_before = region_means(annotations)
    result = resynthesize(edit(annotations, "f0", 1.5), settings, backend=backend)
    _, _, f0_after = analyze_region(backend, result.samples)
    assert f0_after / f0_before == pytest.approx(1.5, rel=0.12)


def test_resynthesis_preserves_timeline(backend, settings):
    outcome = sustained("ta", settings)
    annotations = outcome["annotations"]
    n_samples = outcome["result"].samples.size
    result = resynthesize(annotations, settings, backend=backend, n_samples=n_samples)
    assert result.samples.size == n_samples
    schedule = outcome["request"].schedule
    assert schedule.events[0].onset_sample == 0


def test_clipping_is_prevented_and_reported(backend, settings):
    loud = VoiceSettings(sample_rate=SAMPLE_RATE, base_f0=120, level_scale=1.0)
    outcome = sustained("a", loud)
    annotations = outcome["annotations"]
    result = resynthesize(edit(annotations, "periodic_power", 8.0), loud, backend=backend)
    peak = float(np.max(np.abs(result.samples)))
    assert peak <= 0.99 + 1e-4
    assert result.clipping_prevented or result.normalized
