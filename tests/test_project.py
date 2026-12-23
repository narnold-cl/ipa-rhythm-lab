import json

import numpy as np
import pytest

from ipa_rhythm_lab.analysis.annotations import apply_edits
from ipa_rhythm_lab.errors import ProjectSchemaError
from ipa_rhythm_lab.pipeline import generate
from ipa_rhythm_lab.project.storage import (
    build_project_dict,
    export_annotations_csv,
    export_annotations_json,
    load_project,
    save_project,
)
from ipa_rhythm_lab.synthesis.base import VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend

RHYTHM = """tempo: 100
meter: 4/4
sequence:
  - ipa: "tʰa"
    beat: 0
    duration_beats: 1
    label: "aspirated"
  - ipa: "ɾa"
    beat: 1
    duration_beats: 1
"""


@pytest.fixture()
def outcome():
    settings = VoiceSettings(sample_rate=16000, level_scale=0.3)
    return generate("", RHYTHM, settings), settings


def test_project_roundtrip(outcome, tmp_path):
    generated, settings = outcome
    backend = KlattBaselineBackend()
    annotations = generated["annotations"]
    edited = apply_edits(
        annotations,
        [{"start_time": 0.0, "end_time": 0.5, "field": "f0", "mode": "multiply", "value": 1.2}],
    )
    document = build_project_dict(
        generated["request"],
        generated["spec"],
        settings,
        generated["result"].warnings,
        backend.capabilities(),
        raw_rhythm_text=RHYTHM,
    )
    save_project(
        tmp_path,
        document,
        {"original": annotations, "edited": edited},
        {"phrase": generated["result"].samples},
        settings.sample_rate,
    )
    loaded = load_project(tmp_path)
    assert loaded.data["schema_version"] == 1
    assert loaded.data["raw_input"]["rhythm_text"] == RHYTHM
    assert loaded.data["phrase"]["raw_text"] == "tʰa ɾa"
    onsets = [event["onset_sample"] for event in loaded.data["schedule"]["events"]]
    assert onsets == [0, 9600]
    assert loaded.data["settings"]["level_scale"] == 0.3
    restored = loaded.annotations["edited"]
    assert np.allclose(restored.f0, edited.f0)
    assert np.allclose(restored.periodic_power, edited.periodic_power)
    assert len(restored.edits) == 1
    assert restored.provenance["f0"] == "edited"
    assert loaded.audio["phrase"].size == generated["result"].samples.size


def test_load_rejects_unknown_schema_version(outcome, tmp_path):
    generated, settings = outcome
    document = build_project_dict(
        generated["request"], generated["spec"], settings, [], KlattBaselineBackend().capabilities()
    )
    save_project(tmp_path, document, {"original": generated["annotations"]}, {}, settings.sample_rate)
    path = tmp_path / "project.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectSchemaError):
        load_project(tmp_path)


def test_annotation_exports(outcome, tmp_path):
    generated, _ = outcome
    annotations = generated["annotations"]
    json_path = export_annotations_json(annotations, tmp_path / "annotations.json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["n_frames"] == annotations.n_frames
    assert len(payload["periodic_power"]) == annotations.n_frames
    assert payload["energy_unit"] == "linear mean-square power"
    csv_path = export_annotations_csv(annotations, tmp_path / "annotations.csv")
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("time_seconds,frame_start_seconds,total_power")
    assert len(lines) == annotations.n_frames + 1
