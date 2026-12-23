"""Common backend interface and data classes.

Energies in :class:`TrackSet` and in annotations are linear mean-square power.
``periodic_power`` is the energy of the harmonic (voiced) component and
``aperiodic_power`` the energy of the noise component; they are independent
controls and always sum (approximately) to the total power after rendering.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ipa_rhythm_lab.ipa.parser import Phrase
from ipa_rhythm_lab.rhythm.scheduler import Schedule

COARTICULATION_MODES = ("connected", "syllable", "none")


@dataclass
class VoiceSettings:
    sample_rate: int = 16000
    control_rate: int = 200
    base_f0: float = 120.0
    coarticulation: str = "connected"
    normalize: bool = False
    level_scale: float = 1.0
    fallbacks: dict[str, str] = field(default_factory=dict)
    seed: int = 0

    def to_dict(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "control_rate": self.control_rate,
            "base_f0": self.base_f0,
            "coarticulation": self.coarticulation,
            "normalize": self.normalize,
            "level_scale": self.level_scale,
            "fallbacks": dict(self.fallbacks),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VoiceSettings":
        return cls(
            sample_rate=int(data.get("sample_rate", 16000)),
            control_rate=int(data.get("control_rate", 200)),
            base_f0=float(data.get("base_f0", 120.0)),
            coarticulation=data.get("coarticulation", "connected"),
            normalize=bool(data.get("normalize", False)),
            level_scale=float(data.get("level_scale", 1.0)),
            fallbacks=dict(data.get("fallbacks", {})),
            seed=int(data.get("seed", 0)),
        )


@dataclass
class SynthRequest:
    phrase: Phrase
    schedule: Schedule
    settings: VoiceSettings
    isolate: tuple[int, int] | None = None


@dataclass
class TrackSet:
    sample_rate: int
    control_rate: int
    n_samples: int
    f0: np.ndarray
    periodic_power: np.ndarray
    aperiodic_power: np.ndarray
    formants_freq: np.ndarray
    formants_bw: np.ndarray
    noise_freq: np.ndarray
    noise_bw: np.ndarray
    normalize: bool = False
    prevent_clipping: bool = True

    @property
    def n_control(self) -> int:
        return int(self.f0.shape[0])


@dataclass
class AudioResult:
    samples: np.ndarray
    sample_rate: int
    warnings: list[str] = field(default_factory=list)
    normalized: bool = False
    clipping_prevented: bool = False

    def to_dict(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "num_samples": int(self.samples.shape[0]),
            "duration_seconds": float(self.samples.shape[0] / self.sample_rate),
            "warnings": list(self.warnings),
            "normalized": self.normalized,
            "clipping_prevented": self.clipping_prevented,
        }


class SynthBackend(ABC):
    """Interface implemented by every synthesis backend."""

    @abstractmethod
    def capabilities(self) -> dict:
        """Return a JSON-serializable description of supported controls."""

    @abstractmethod
    def synthesize(self, request: SynthRequest) -> AudioResult:
        """Render a scheduled phrase from IPA input and rhythm."""

    @abstractmethod
    def analyze(self, audio: np.ndarray, sample_rate: int):
        """Estimate periodic/aperiodic annotations from a waveform."""

    @abstractmethod
    def resynthesize(self, annotations, settings: VoiceSettings, n_samples: int | None = None) -> AudioResult:
        """Render audio from (possibly edited) annotations."""
