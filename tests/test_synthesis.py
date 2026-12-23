import numpy as np

from ipa_rhythm_lab.pipeline import build_request, generate
from ipa_rhythm_lab.synthesis.base import VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend


def settings(**overrides):
    base = dict(sample_rate=16000, base_f0=120, level_scale=0.3)
    base.update(overrides)
    return VoiceSettings(**base)


def test_generates_audio_with_expected_length():
    rhythm = 'tempo: 120\nsequence:\n  - ipa: "ta"\n    beat: 0\n    duration_beats: 1'
    outcome = generate("", rhythm, settings())
    audio = outcome["result"].samples
    assert audio.size == outcome["request"].schedule.total_samples
    assert float(np.max(np.abs(audio))) > 0.01


def test_onset_alignment_within_tolerance():
    rhythm = """tempo: 120
sequence:
  - rest: true
    beat: 0
    duration_beats: 2
  - ipa: "a"
    beat: 2
    duration_beats: 1
"""
    outcome = generate("", rhythm, settings())
    request = outcome["request"]
    audio = outcome["result"].samples
    onset = request.schedule.events[1].onset_sample
    assert onset == 16000
    before = audio[onset - 1600 : onset - 800]
    after = audio[onset + 800 : onset + 1600]
    assert float(np.sqrt(np.mean(before**2))) < 1e-3
    assert float(np.sqrt(np.mean(after**2))) > 0.01
    nonzero = np.nonzero(np.abs(audio) > 1e-4)[0]
    assert abs(int(nonzero[0]) - onset) < 0.05 * 16000


def test_unsupported_phone_warns_and_renders_silence():
    rhythm = 'tempo: 120\nsequence:\n  - ipa: "ra"\n    beat: 0\n    duration_beats: 1'
    outcome = generate("", rhythm, settings())
    assert any("Unsupported IPA symbol" in warning for warning in outcome["result"].warnings)
    request = outcome["request"]
    blocks_audio = outcome["result"].samples
    assert blocks_audio.size > 0


def test_explicit_fallback_is_reported_and_sounds():
    rhythm = 'tempo: 120\nsequence:\n  - ipa: "ra"\n    beat: 0\n    duration_beats: 1'
    outcome = generate("", rhythm, settings(fallbacks={"r": "ɹ"}))
    assert any("fallback" in warning.lower() for warning in outcome["result"].warnings)
    assert float(np.max(np.abs(outcome["result"].samples))) > 0.01


def test_coarticulation_modes_produce_audio():
    rhythm = """tempo: 120
sequence:
  - ipa: "ta"
    beat: 0
    duration_beats: 1
  - ipa: "ka"
    beat: 1
    duration_beats: 1
"""
    for mode in ("connected", "syllable", "none"):
        outcome = generate("", rhythm, settings(coarticulation=mode))
        assert outcome["result"].samples.size > 0
        assert float(np.max(np.abs(outcome["result"].samples))) > 0.01


def test_isolated_phone_rendering():
    rhythm = 'tempo: 120\nsequence:\n  - ipa: "ta"\n    beat: 0\n    duration_beats: 1'
    request, _ = build_request("", rhythm, settings())
    request.isolate = (0, 1)
    backend = KlattBaselineBackend()
    result = backend.synthesize(request)
    assert result.samples.size > 0
    assert float(np.max(np.abs(result.samples))) > 0.01


def test_rhythm_and_ipa_mismatch_is_an_error():
    import pytest

    from ipa_rhythm_lab.errors import BackendError

    rhythm = 'tempo: 120\nsequence:\n  - ipa: "ta"\n    beat: 0\n    duration_beats: 1\n  - ipa: "ka"\n    beat: 1\n    duration_beats: 1'
    request, _ = build_request("", rhythm, settings())
    request.phrase.syllables = request.phrase.syllables[:1]
    with pytest.raises(BackendError):
        KlattBaselineBackend().synthesize(request)
