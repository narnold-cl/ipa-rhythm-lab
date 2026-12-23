"""Project save/load and annotation export.

A project directory contains:

- ``project.json``: schema version, raw IPA and rhythm input, parsed phrase,
  rhythm, schedule, synthesis settings, segment timing, warnings, provenance,
  and references to annotation arrays and audio files (relative paths);
- ``annotations/<name>.npz``: frame-level arrays plus JSON metadata;
- ``audio/<name>.wav``: lossless 16-bit PCM audio.

Large arrays never appear inline in the JSON document.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ipa_rhythm_lab import __version__, config
from ipa_rhythm_lab.analysis.annotations import AnnotationSet
from ipa_rhythm_lab.audio.io import read_wav, write_wav
from ipa_rhythm_lab.errors import ProjectSchemaError
from ipa_rhythm_lab.ipa.parser import Phrase
from ipa_rhythm_lab.rhythm.parser import RhythmSpec
from ipa_rhythm_lab.rhythm.scheduler import Schedule
from ipa_rhythm_lab.synthesis.base import SynthRequest, VoiceSettings

SCHEMA_VERSION = 1


@dataclass
class LoadedProject:
    directory: Path
    data: dict
    annotations: dict[str, AnnotationSet]
    audio: dict[str, np.ndarray]
    sample_rate: int


def build_project_dict(
    request: SynthRequest,
    spec: RhythmSpec,
    settings: VoiceSettings,
    result_warnings: list[str],
    backend_info: dict,
    raw_ipa_text: str = "",
    raw_rhythm_text: str = "",
    extra: dict | None = None,
) -> dict:
    """Assemble the JSON-serializable project document (without array data)."""
    document = {
        "schema_version": SCHEMA_VERSION,
        "created_with": {"name": "ipa_rhythm_lab", "version": __version__},
        "raw_input": {"ipa_text": raw_ipa_text, "rhythm_text": raw_rhythm_text},
        "phrase": request.phrase.to_dict(),
        "rhythm": spec.to_dict(),
        "schedule": request.schedule.to_dict(),
        "settings": settings.to_dict(),
        "backend": backend_info,
        "warnings": list(result_warnings),
        "annotations": {},
        "audio": {},
        "edits": [],
    }
    if extra:
        document.update(extra)
    return document


def save_project(
    directory: str | Path,
    document: dict,
    annotations: dict[str, AnnotationSet],
    audio: dict[str, np.ndarray],
    sample_rate: int,
) -> Path:
    """Write a project directory; returns the project.json path."""
    root = Path(directory)
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "audio").mkdir(parents=True, exist_ok=True)
    document = dict(document)
    document["schema_version"] = SCHEMA_VERSION
    annotation_refs = {}
    for name, annotation in annotations.items():
        relative = f"annotations/{name}.npz"
        annotation.save_npz(root / relative)
        annotation_refs[name] = {
            "metadata": annotation.metadata_dict(),
            "arrays": relative,
        }
    audio_refs = {}
    for name, samples in audio.items():
        relative = f"audio/{name}.wav"
        write_wav(root / relative, samples, sample_rate)
        audio_refs[name] = relative
    document["annotations"] = annotation_refs
    document["audio"] = audio_refs
    document["sample_rate"] = sample_rate
    path = root / "project.json"
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_project(directory: str | Path) -> LoadedProject:
    """Load a project directory created by :func:`save_project`."""
    root = Path(directory)
    path = root / "project.json"
    if not path.exists():
        raise ProjectSchemaError(f"No project.json found in {root}")
    document = json.loads(path.read_text(encoding="utf-8"))
    version = document.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ProjectSchemaError(
            f"Unsupported project schema version {version!r}; expected {SCHEMA_VERSION}"
        )
    annotations: dict[str, AnnotationSet] = {}
    for name, reference in document.get("annotations", {}).items():
        annotations[name] = AnnotationSet.load_npz(root / reference["arrays"])
    audio: dict[str, np.ndarray] = {}
    sample_rate = int(document.get("sample_rate", 0))
    for name, relative in document.get("audio", {}).items():
        samples, rate = read_wav(root / relative)
        audio[name] = samples
        sample_rate = sample_rate or rate
    return LoadedProject(
        directory=root,
        data=document,
        annotations=annotations,
        audio=audio,
        sample_rate=sample_rate,
    )


def export_annotations_json(annotations: AnnotationSet, path: str | Path) -> Path:
    target = Path(path)
    target.write_text(json.dumps(annotations.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def export_annotations_csv(annotations: AnnotationSet, path: str | Path) -> Path:
    """Export frame tracks as CSV with one row per analysis frame."""
    target = Path(path)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "time_seconds",
                "frame_start_seconds",
                "total_power",
                "periodic_power",
                "aperiodic_power",
                "rms",
                "f0_hz",
                "voicing_prob",
                "voiced",
                "f1_hz",
                "f2_hz",
                "f3_hz",
                "f4_hz",
            ]
        )
        for index in range(annotations.n_frames):
            formants = annotations.formants_freq[index]
            writer.writerow(
                [
                    f"{annotations.time[index]:.6f}",
                    f"{annotations.frame_start[index]:.6f}",
                    f"{annotations.total_power[index]:.8g}",
                    f"{annotations.periodic_power[index]:.8g}",
                    f"{annotations.aperiodic_power[index]:.8g}",
                    f"{annotations.rms[index]:.8g}",
                    f"{annotations.f0[index]:.4f}",
                    f"{annotations.voicing_prob[index]:.4f}",
                    int(annotations.voiced[index]),
                    *[f"{value:.2f}" if not np.isnan(value) else "" for value in formants],
                ]
            )
    return target


def phrase_from_document(document: dict) -> Phrase:
    return Phrase.from_dict(document["phrase"])


def rhythm_from_document(document: dict) -> RhythmSpec:
    return RhythmSpec.from_dict(document["rhythm"])


def schedule_from_document(document: dict) -> Schedule:
    return Schedule.from_dict(document["schedule"])


def settings_from_document(document: dict) -> VoiceSettings:
    return VoiceSettings.from_dict(document["settings"])


__all__ = [
    "SCHEMA_VERSION",
    "LoadedProject",
    "build_project_dict",
    "export_annotations_csv",
    "export_annotations_json",
    "load_project",
    "phrase_from_document",
    "rhythm_from_document",
    "schedule_from_document",
    "settings_from_document",
    "save_project",
]
