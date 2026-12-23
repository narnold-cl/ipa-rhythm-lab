"""Regenerate the bundled example audio and project directory.

Run from the repository root: ``python scripts/make_example.py``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipa_rhythm_lab.audio.io import write_wav
from ipa_rhythm_lab.pipeline import generate
from ipa_rhythm_lab.project.storage import build_project_dict, save_project
from ipa_rhythm_lab.synthesis.base import VoiceSettings


def main() -> None:
    rhythm_text = (ROOT / "examples" / "allophony_demo.rhythm.txt").read_text(encoding="utf-8")
    settings = VoiceSettings(normalize=True)
    outcome = generate("", rhythm_text, settings)
    write_wav(ROOT / "examples" / "allophony_demo.wav", outcome["result"].samples, settings.sample_rate)
    backend = outcome["backend"]
    document = build_project_dict(
        outcome["request"],
        outcome["spec"],
        settings,
        outcome["result"].warnings,
        backend.capabilities(),
        raw_rhythm_text=rhythm_text,
    )
    save_project(
        ROOT / "examples" / "allophony_demo.project",
        document,
        {"original": outcome["annotations"]},
        {"phrase": outcome["result"].samples},
        settings.sample_rate,
    )
    for warning in outcome["result"].warnings:
        print(f"warning: {warning}")
    print("Wrote examples/allophony_demo.wav and examples/allophony_demo.project/")


if __name__ == "__main__":
    main()
