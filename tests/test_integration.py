import json

import numpy as np

from ipa_rhythm_lab.app import DEMO_RHYTHM, main
from ipa_rhythm_lab.analysis.annotations import apply_edits
from ipa_rhythm_lab.audio.io import read_wav
from ipa_rhythm_lab.pipeline import generate, resynthesize
from ipa_rhythm_lab.project.storage import (
    build_project_dict,
    load_project,
    save_project,
)
from ipa_rhythm_lab.synthesis.base import VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend


def test_demo_end_to_end(tmp_path):
    settings = VoiceSettings(sample_rate=16000, level_scale=0.3)
    backend = KlattBaselineBackend()
    outcome = generate("", DEMO_RHYTHM, settings, backend=backend)
    schedule = outcome["request"].schedule
    assert [event.onset_sample for event in schedule.events] == [0, 9600, 19200, 28800]
    audio = outcome["result"].samples
    assert float(np.max(np.abs(audio))) > 0.01

    annotations = outcome["annotations"]
    assert annotations.n_frames > 100
    edited = apply_edits(
        annotations,
        [{"start_time": 0.0, "end_time": 0.6, "field": "periodic_power", "mode": "multiply", "value": 1.5}],
    )
    result = resynthesize(edited, settings, backend=backend, n_samples=audio.size)
    assert result.samples.size == audio.size

    document = build_project_dict(
        outcome["request"],
        outcome["spec"],
        settings,
        outcome["result"].warnings,
        backend.capabilities(),
        raw_rhythm_text=DEMO_RHYTHM,
    )
    project_dir = tmp_path / "demo_project"
    save_project(
        project_dir,
        document,
        {"original": annotations, "edited": edited},
        {"phrase": audio, "resynth": result.samples},
        settings.sample_rate,
    )
    loaded = load_project(project_dir)
    assert set(loaded.annotations) == {"original", "edited"}
    assert set(loaded.audio) == {"phrase", "resynth"}
    second = resynthesize(
        loaded.annotations["edited"], settings, backend=backend, n_samples=audio.size
    )
    assert second.samples.size == audio.size


def test_cli_render_analyze_and_demo(tmp_path):
    rhythm_path = tmp_path / "rhythm.txt"
    rhythm_path.write_text(DEMO_RHYTHM, encoding="utf-8")
    wav_path = tmp_path / "demo.wav"
    assert main(["render", str(rhythm_path), "--out", str(wav_path)]) == 0
    audio, sample_rate = read_wav(wav_path)
    assert sample_rate == 16000
    assert audio.size > 0

    annotations_path = tmp_path / "annotations.json"
    csv_path = tmp_path / "annotations.csv"
    assert main(["analyze", str(wav_path), "--out", str(annotations_path), "--csv", str(csv_path)]) == 0
    payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    assert payload["n_frames"] > 100
    assert csv_path.exists()

    demo_wav = tmp_path / "bundled_demo.wav"
    assert main(["demo", "--out", str(demo_wav)]) == 0
    assert demo_wav.exists()


def test_cli_compact_ipa_input(tmp_path):
    wav_path = tmp_path / "compact.wav"
    assert main(["render", "-", "--ipa", "ta  sa", "--out", str(wav_path)]) == 0
    audio, _ = read_wav(wav_path)
    assert audio.size > 0
