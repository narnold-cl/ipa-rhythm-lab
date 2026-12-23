"""Annotation sets: frame-level tracks with provenance, editing, and re-synthesis tracks.

Provenance values: ``measured`` (read from source audio), ``estimated``
(algorithmic estimate), ``generated`` (produced by a model or synthesizer),
``edited`` (manually changed), ``derived`` (computed from another track).

The unit convention for every energy field is linear mean-square power.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ipa_rhythm_lab.config import (
    ANALYSIS_METHOD,
    ANALYSIS_METHOD_VERSION,
    DEFAULT_CONTROL_RATE,
)
from ipa_rhythm_lab.ipa.inventory import NEUTRAL_FORMANTS
from ipa_rhythm_lab.synthesis.base import TrackSet, VoiceSettings

PROVENANCE_MEASURED = "measured"
PROVENANCE_ESTIMATED = "estimated"
PROVENANCE_GENERATED = "generated"
PROVENANCE_EDITED = "edited"
PROVENANCE_DERIVED = "derived"

EDITABLE_FIELDS = ("periodic_power", "aperiodic_power", "f0", "envelope")

_ARRAY_FIELDS = (
    "time",
    "frame_start",
    "total_power",
    "periodic_power",
    "aperiodic_power",
    "rms",
    "f0",
    "voicing_prob",
    "voiced",
    "formants_freq",
    "formants_bw",
)


@dataclass
class AnnotationSet:
    sample_rate: int
    frame_length: int
    hop: int
    time: np.ndarray
    frame_start: np.ndarray
    total_power: np.ndarray
    periodic_power: np.ndarray
    aperiodic_power: np.ndarray
    rms: np.ndarray
    f0: np.ndarray
    voicing_prob: np.ndarray
    voiced: np.ndarray
    formants_freq: np.ndarray
    formants_bw: np.ndarray
    provenance: dict[str, str] = field(default_factory=dict)
    method: str = ANALYSIS_METHOD
    method_version: str = ANALYSIS_METHOD_VERSION
    source: str = ""
    edits: list[dict] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return int(self.time.shape[0])

    def array_dict(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in _ARRAY_FIELDS}

    def metadata_dict(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "frame_length": self.frame_length,
            "hop": self.hop,
            "n_frames": self.n_frames,
            "provenance": dict(self.provenance),
            "method": self.method,
            "method_version": self.method_version,
            "source": self.source,
            "edits": list(self.edits),
            "energy_unit": "linear mean-square power",
            "time_unit": "seconds (frame centre)",
        }

    def to_dict(self, include_arrays: bool = True) -> dict:
        data = self.metadata_dict()
        if include_arrays:
            for name in _ARRAY_FIELDS:
                data[name] = getattr(self, name).tolist()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "AnnotationSet":
        arrays = {name: np.asarray(data[name]) for name in _ARRAY_FIELDS}
        arrays["voiced"] = arrays["voiced"].astype(bool)
        return cls(
            sample_rate=int(data["sample_rate"]),
            frame_length=int(data["frame_length"]),
            hop=int(data["hop"]),
            provenance=dict(data.get("provenance", {})),
            method=data.get("method", ANALYSIS_METHOD),
            method_version=data.get("method_version", ANALYSIS_METHOD_VERSION),
            source=data.get("source", ""),
            edits=list(data.get("edits", [])),
            **arrays,
        )

    def save_npz(self, path: str | Path) -> None:
        arrays = self.array_dict()
        arrays["metadata_json"] = np.array(json.dumps(self.metadata_dict()))
        np.savez(path, **arrays)

    @classmethod
    def load_npz(cls, path: str | Path) -> "AnnotationSet":
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"]))
            arrays = {name: data[name] for name in _ARRAY_FIELDS}
        arrays["voiced"] = arrays["voiced"].astype(bool)
        return cls(
            sample_rate=int(metadata["sample_rate"]),
            frame_length=int(metadata["frame_length"]),
            hop=int(metadata["hop"]),
            provenance=metadata.get("provenance", {}),
            method=metadata.get("method", ANALYSIS_METHOD),
            method_version=metadata.get("method_version", ANALYSIS_METHOD_VERSION),
            source=metadata.get("source", ""),
            edits=metadata.get("edits", []),
            **arrays,
        )


def apply_edits(annotations: AnnotationSet, edits: list[dict]) -> AnnotationSet:
    """Return a new AnnotationSet with edits applied; the input is unchanged.

    Each edit is ``{start_time, end_time, field, mode, value}`` with times in
    seconds, ``field`` in EDITABLE_FIELDS, ``mode`` in ``set``/``multiply``.
    ``envelope`` scales periodic and aperiodic power together.
    """
    arrays = {name: getattr(annotations, name).copy() for name in _ARRAY_FIELDS}
    provenance = dict(annotations.provenance)
    edit_log = list(annotations.edits)
    for edit in edits:
        field_name = edit.get("field")
        if field_name not in EDITABLE_FIELDS:
            raise ValueError(f"Cannot edit field {field_name!r}; allowed: {EDITABLE_FIELDS}")
        start = float(edit.get("start_time", 0.0))
        end = float(edit.get("end_time", float("inf")))
        mode = edit.get("mode", "multiply")
        value = float(edit.get("value", 1.0))
        mask = (arrays["time"] >= start) & (arrays["time"] <= end)
        if not np.any(mask):
            continue
        targets = ("periodic_power", "aperiodic_power") if field_name == "envelope" else (field_name,)
        for target in targets:
            if mode == "multiply":
                arrays[target][mask] *= value
            elif mode == "set":
                arrays[target][mask] = value
            else:
                raise ValueError(f"Unknown edit mode {mode!r}")
            provenance[target] = PROVENANCE_EDITED
        if field_name == "envelope":
            provenance["rms"] = PROVENANCE_DERIVED
        edit_log.append(dict(edit))
    arrays["periodic_power"] = np.maximum(arrays["periodic_power"], 0.0)
    arrays["aperiodic_power"] = np.maximum(arrays["aperiodic_power"], 0.0)
    arrays["f0"] = np.maximum(arrays["f0"], 0.0)
    arrays["total_power"] = arrays["periodic_power"] + arrays["aperiodic_power"]
    arrays["rms"] = np.sqrt(arrays["total_power"])
    return AnnotationSet(
        sample_rate=annotations.sample_rate,
        frame_length=annotations.frame_length,
        hop=annotations.hop,
        time=arrays["time"],
        frame_start=arrays["frame_start"],
        total_power=arrays["total_power"],
        periodic_power=arrays["periodic_power"],
        aperiodic_power=arrays["aperiodic_power"],
        rms=arrays["rms"],
        f0=arrays["f0"],
        voicing_prob=arrays["voicing_prob"],
        voiced=arrays["voiced"],
        formants_freq=arrays["formants_freq"],
        formants_bw=arrays["formants_bw"],
        provenance=provenance,
        method=annotations.method,
        method_version=annotations.method_version,
        source=annotations.source,
        edits=edit_log,
    )


def _interp_with_nan(values: np.ndarray, times: np.ndarray, target_times: np.ndarray, defaults: np.ndarray) -> np.ndarray:
    columns = []
    for column in range(values.shape[1]):
        track = values[:, column]
        valid = ~np.isnan(track)
        if valid.sum() == 0:
            columns.append(np.full(target_times.size, defaults[column]))
        elif valid.sum() == 1:
            columns.append(np.full(target_times.size, track[valid][0]))
        else:
            columns.append(np.interp(target_times, times[valid], track[valid]))
    return np.stack(columns, axis=1)


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or values.shape[0] == 0:
        return values
    kernel = np.ones(width) / width
    if values.ndim == 1:
        padded = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid")
    padded = np.pad(values, ((width // 2, width - 1 - width // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, column], kernel, mode="valid") for column in range(values.shape[1])], axis=1)


def annotations_to_tracks(
    annotations: AnnotationSet,
    settings: VoiceSettings,
    n_samples: int,
) -> TrackSet:
    """Convert frame annotations into control-rate tracks for re-synthesis."""
    sample_rate = settings.sample_rate
    control_rate = settings.control_rate
    n_control = max(1, int(np.ceil(n_samples / sample_rate * control_rate)))
    target_times = (np.arange(n_control) + 0.5) / control_rate
    times = annotations.time

    def resample(values: np.ndarray) -> np.ndarray:
        if times.size == 0:
            return np.zeros(n_control)
        return np.maximum(np.interp(target_times, times, values), 0.0)

    periodic = resample(annotations.periodic_power)
    aperiodic = resample(annotations.aperiodic_power)

    voiced_f0 = annotations.f0 > 0
    if voiced_f0.any():
        f0 = np.interp(target_times, times[voiced_f0], annotations.f0[voiced_f0])
    else:
        f0 = np.full(n_control, settings.base_f0)
    f0 = _smooth(np.maximum(f0, 30.0), 5)

    neutral_freqs = np.array([f for f, _ in NEUTRAL_FORMANTS])
    neutral_bws = np.array([b for _, b in NEUTRAL_FORMANTS])
    if annotations.n_frames:
        formant_freqs = _interp_with_nan(annotations.formants_freq, times, target_times, neutral_freqs)
        formant_bws = _interp_with_nan(annotations.formants_bw, times, target_times, neutral_bws)
    else:
        formant_freqs = np.tile(neutral_freqs, (n_control, 1))
        formant_bws = np.tile(neutral_bws, (n_control, 1))
    formant_bws = np.clip(formant_bws, 40.0, 2000.0)
    formant_freqs = np.clip(formant_freqs, 50.0, sample_rate / 2 * 0.95)
    formant_freqs = _smooth(formant_freqs, 5)
    formant_bws = _smooth(formant_bws, 5)

    return TrackSet(
        sample_rate=sample_rate,
        control_rate=control_rate,
        n_samples=n_samples,
        f0=f0,
        periodic_power=periodic,
        aperiodic_power=aperiodic,
        formants_freq=formant_freqs,
        formants_bw=formant_bws,
        noise_freq=formant_freqs.copy(),
        noise_bw=formant_bws.copy(),
        normalize=settings.normalize,
    )
