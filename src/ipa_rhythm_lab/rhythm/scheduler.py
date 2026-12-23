"""Deterministic, sample-accurate rhythm scheduler.

All beat arithmetic uses :class:`fractions.Fraction`; conversion to sample
indices happens exactly once per event, so no cumulative floating-point drift
is possible. The scheduler distinguishes event onset (when audio starts),
articulatory duration (requested segment length), and leaves perceived/acoustic
duration to the synthesis backend, which may differ through coarticulation,
release, or reverberation.
"""

from dataclasses import dataclass
from fractions import Fraction

from ipa_rhythm_lab.config import DEFAULT_TAIL_SECONDS
from ipa_rhythm_lab.rhythm.parser import RhythmSpec


def _round_sample(value: Fraction) -> int:
    return (value + Fraction(1, 2)).__floor__()


def _adjusted_beat(beat: float, swing: float) -> Fraction:
    exact = Fraction(str(beat))
    if swing == 50.0:
        return exact
    whole = exact.numerator // exact.denominator
    if exact - whole == Fraction(1, 2):
        return Fraction(whole) + Fraction(str(swing)) / 100
    return exact


@dataclass
class ScheduledEvent:
    index: int
    ipa: str
    label: str
    rest: bool
    beat: float
    onset_sample: int
    duration_samples: int
    intensity: float
    duration_multiplier: float

    @property
    def end_sample(self) -> int:
        return self.onset_sample + self.duration_samples

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "ipa": self.ipa,
            "label": self.label,
            "rest": self.rest,
            "beat": self.beat,
            "onset_sample": self.onset_sample,
            "duration_samples": self.duration_samples,
            "end_sample": self.end_sample,
            "intensity": self.intensity,
            "duration_multiplier": self.duration_multiplier,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScheduledEvent":
        return cls(
            index=data["index"],
            ipa=data.get("ipa", ""),
            label=data.get("label", ""),
            rest=data.get("rest", False),
            beat=float(data.get("beat", 0.0)),
            onset_sample=int(data["onset_sample"]),
            duration_samples=int(data["duration_samples"]),
            intensity=float(data.get("intensity", 1.0)),
            duration_multiplier=float(data.get("duration_multiplier", 1.0)),
        )


@dataclass
class Schedule:
    sample_rate: int
    bpm: float
    meter: tuple[int, int]
    swing: float
    events: list[ScheduledEvent]
    total_samples: int
    beat_grid_samples: list[int]
    bar_grid_samples: list[int]
    seconds_per_beat: float

    def to_dict(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "bpm": self.bpm,
            "meter": list(self.meter),
            "swing": self.swing,
            "events": [e.to_dict() for e in self.events],
            "total_samples": self.total_samples,
            "beat_grid_samples": list(self.beat_grid_samples),
            "bar_grid_samples": list(self.bar_grid_samples),
            "seconds_per_beat": self.seconds_per_beat,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Schedule":
        return cls(
            sample_rate=int(data["sample_rate"]),
            bpm=float(data["bpm"]),
            meter=tuple(data["meter"]),
            swing=float(data.get("swing", 50.0)),
            events=[ScheduledEvent.from_dict(e) for e in data["events"]],
            total_samples=int(data["total_samples"]),
            beat_grid_samples=list(data.get("beat_grid_samples", [])),
            bar_grid_samples=list(data.get("bar_grid_samples", [])),
            seconds_per_beat=float(data.get("seconds_per_beat", 0.5)),
        )


def build_schedule(spec: RhythmSpec, sample_rate: int, tail_seconds: float = DEFAULT_TAIL_SECONDS) -> Schedule:
    """Convert a RhythmSpec into integer sample positions at ``sample_rate``."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    seconds_per_beat = Fraction(60, 1) / Fraction(str(spec.bpm))
    events: list[ScheduledEvent] = []
    last_end = 0
    last_beat = Fraction(0)
    for index, event in enumerate(spec.events):
        beat = _adjusted_beat(event.beat, spec.swing)
        onset = beat * seconds_per_beat
        onset += Fraction(str(event.onset_offset_beats)) * seconds_per_beat
        onset += Fraction(str(event.onset_offset_seconds))
        onset_sample = _round_sample(onset * sample_rate)
        duration = (
            Fraction(str(event.duration_beats))
            * seconds_per_beat
            * Fraction(str(event.duration_multiplier))
        )
        duration_samples = max(1, _round_sample(duration * sample_rate))
        scheduled = ScheduledEvent(
            index=index,
            ipa=event.ipa,
            label=event.label,
            rest=event.rest,
            beat=event.beat,
            onset_sample=onset_sample,
            duration_samples=duration_samples,
            intensity=event.intensity,
            duration_multiplier=event.duration_multiplier,
        )
        events.append(scheduled)
        last_end = max(last_end, scheduled.end_sample)
        last_beat = max(last_beat, beat + Fraction(str(event.duration_beats)))

    tail_samples = _round_sample(Fraction(str(tail_seconds)) * sample_rate)
    total_samples = last_end + tail_samples

    beat_grid: list[int] = []
    bar_grid: list[int] = []
    beats_per_bar = spec.meter[0]
    beat_index = 0
    while Fraction(beat_index) <= last_beat:
        position = _round_sample(Fraction(beat_index) * seconds_per_beat * sample_rate)
        beat_grid.append(position)
        if beat_index % beats_per_bar == 0:
            bar_grid.append(position)
        beat_index += 1

    return Schedule(
        sample_rate=sample_rate,
        bpm=spec.bpm,
        meter=spec.meter,
        swing=spec.swing,
        events=events,
        total_samples=total_samples,
        beat_grid_samples=beat_grid,
        bar_grid_samples=bar_grid,
        seconds_per_beat=float(seconds_per_beat),
    )
