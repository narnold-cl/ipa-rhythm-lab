import numpy as np

from ipa_rhythm_lab.synthesis.base import VoiceSettings
from ipa_rhythm_lab.ui.server import Workbench, project_payload

RHYTHM = """tempo: 120
sequence:
  - ipa: "ta"
    beat: 0
    duration_beats: 1
  - ipa: "sa"
    beat: 1
    duration_beats: 1
"""


def test_workbench_generate_payload_resynthesize_and_reload(tmp_path):
    workbench = Workbench()
    settings = VoiceSettings(sample_rate=16000, level_scale=0.3)
    state = workbench.create_state("", RHYTHM, settings)
    payload = project_payload(workbench, state)
    assert payload["id"] == state.id
    assert len(payload["events"]) == 2
    assert payload["annotations"]["n_frames"] > 50
    assert payload["spectrogram"]["width"] > 0
    assert payload["spectrogram"]["height"] > 0
    assert len(payload["waveform"]["peaks"]) == 800
    assert payload["audio_urls"]["phrase"].endswith("phrase.wav")
    assert state.audio_files["phrase"].exists()

    workbench.resynthesize(
        state,
        [{"start_time": 0.0, "end_time": 0.5, "field": "periodic_power", "mode": "multiply", "value": 2.0}],
        normalize=False,
    )
    assert "resynth_1" in state.audio
    assert state.current_annotations.provenance["periodic_power"] == "edited"
    updated = project_payload(workbench, state)
    assert "resynth_1" in updated["audio_urls"]
    assert len(updated["edits"]) == 1

    saved = workbench.save(state, str(tmp_path / "project"))
    assert saved.exists()
    loaded = workbench.load(str(tmp_path / "project"))
    assert len(loaded.edits) == 1
    assert set(loaded.audio) == {"phrase", "resynth_1"}
    reloaded_payload = project_payload(workbench, loaded)
    assert np.allclose(
        reloaded_payload["annotations"]["periodic_power"],
        state.current_annotations.periodic_power,
    )
