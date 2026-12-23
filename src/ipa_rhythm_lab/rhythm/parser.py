"""Parser for the documented rhythm text format.

Two input shapes are supported.

Structured format::

    tempo: 120
    meter: 4/4
    swing: 50
    sequence:
      - ipa: "ˈtʰa"
        beat: 0
        duration_beats: 1
        label: "aspirated"
      - ipa: "ɾa"
        beat: 1
        duration_beats: 0.5
      - rest: true
        beat: 2
        duration_beats: 1

Compact format (default tempo 120, meter 4/4, one beat per token)::

    ˈtʰa  ɾa  -  ʔa

A ``-`` token is a rest. In structured mode ``sequence:`` may instead carry an
inline compact string. Event keys: ``ipa``, ``beat``, ``duration_beats``,
``onset_offset`` (seconds), ``onset_offset_beats``, ``duration_multiplier``,
``intensity``, ``label``, ``rest``.
"""

from dataclasses import dataclass, field

from ipa_rhythm_lab.config import DEFAULT_BPM, DEFAULT_METER
from ipa_rhythm_lab.errors import RhythmParseError

EVENT_KEYS = {
    "ipa",
    "beat",
    "duration_beats",
    "onset_offset",
    "onset_offset_beats",
    "duration_multiplier",
    "intensity",
    "label",
    "rest",
}
TOP_KEYS = {"tempo", "meter", "swing", "sequence"}


@dataclass
class RhythmEvent:
    ipa: str = ""
    beat: float = 0.0
    duration_beats: float = 1.0
    onset_offset_seconds: float = 0.0
    onset_offset_beats: float = 0.0
    duration_multiplier: float = 1.0
    intensity: float = 1.0
    label: str = ""
    rest: bool = False

    def to_dict(self) -> dict:
        return {
            "ipa": self.ipa,
            "beat": self.beat,
            "duration_beats": self.duration_beats,
            "onset_offset_seconds": self.onset_offset_seconds,
            "onset_offset_beats": self.onset_offset_beats,
            "duration_multiplier": self.duration_multiplier,
            "intensity": self.intensity,
            "label": self.label,
            "rest": self.rest,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RhythmEvent":
        return cls(
            ipa=data.get("ipa", ""),
            beat=float(data.get("beat", 0.0)),
            duration_beats=float(data.get("duration_beats", 1.0)),
            onset_offset_seconds=float(data.get("onset_offset_seconds", 0.0)),
            onset_offset_beats=float(data.get("onset_offset_beats", 0.0)),
            duration_multiplier=float(data.get("duration_multiplier", 1.0)),
            intensity=float(data.get("intensity", 1.0)),
            label=data.get("label", ""),
            rest=bool(data.get("rest", False)),
        )


@dataclass
class RhythmSpec:
    bpm: float = DEFAULT_BPM
    meter: tuple[int, int] = DEFAULT_METER
    swing: float = 50.0
    events: list[RhythmEvent] = field(default_factory=list)
    raw_text: str = ""

    def to_dict(self) -> dict:
        return {
            "bpm": self.bpm,
            "meter": list(self.meter),
            "swing": self.swing,
            "events": [e.to_dict() for e in self.events],
            "raw_text": self.raw_text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RhythmSpec":
        return cls(
            bpm=float(data.get("bpm", DEFAULT_BPM)),
            meter=tuple(data.get("meter", list(DEFAULT_METER))),
            swing=float(data.get("swing", 50.0)),
            events=[RhythmEvent.from_dict(e) for e in data.get("events", [])],
            raw_text=data.get("raw_text", ""),
        )


def _strip_comment(line: str) -> str:
    quote: str | None = None
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char == "#":
            return line[:index]
    return line


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _parse_float(value: str, key: str, line_no: int) -> float:
    try:
        return float(_unquote(value))
    except ValueError as exc:
        raise RhythmParseError(f"Line {line_no}: {key!r} expects a number, got {value.strip()!r}") from exc


def _parse_event_item(lines: list[tuple[int, str]], start: int, indent: int) -> tuple[RhythmEvent, int]:
    data: dict = {}
    line_no, content = lines[start]
    first = content.lstrip()[2:].strip()
    items = [first] if first else []
    index = start + 1
    while index < len(lines):
        current_no, current = lines[index]
        current_indent = len(current) - len(current.lstrip())
        if current_indent <= indent and current.strip().startswith("-"):
            break
        if current_indent <= indent:
            break
        items.append(current.strip())
        index += 1
    for item in items:
        if ":" not in item:
            raise RhythmParseError(f"Line {line_no}: expected 'key: value', got {item!r}")
        key, _, value = item.partition(":")
        key = key.strip()
        if key not in EVENT_KEYS:
            raise RhythmParseError(f"Line {line_no}: unknown event key {key!r}")
        data[key] = value.strip()
    event = RhythmEvent()
    for key, value in data.items():
        if key == "ipa":
            event.ipa = _unquote(value)
        elif key == "label":
            event.label = _unquote(value)
        elif key == "rest":
            event.rest = _unquote(value).lower() in ("true", "yes", "1", "on")
            if not event.rest:
                event.ipa = event.ipa or ""
        elif key == "beat":
            event.beat = _parse_float(value, key, line_no)
        elif key == "duration_beats":
            event.duration_beats = _parse_float(value, key, line_no)
        elif key == "onset_offset":
            event.onset_offset_seconds = _parse_float(value, key, line_no)
        elif key == "onset_offset_beats":
            event.onset_offset_beats = _parse_float(value, key, line_no)
        elif key == "duration_multiplier":
            event.duration_multiplier = _parse_float(value, key, line_no)
        elif key == "intensity":
            event.intensity = _parse_float(value, key, line_no)
    if event.duration_beats <= 0:
        raise RhythmParseError(f"Line {line_no}: duration_beats must be positive")
    if event.duration_multiplier <= 0:
        raise RhythmParseError(f"Line {line_no}: duration_multiplier must be positive")
    if event.intensity <= 0:
        raise RhythmParseError(f"Line {line_no}: intensity must be positive")
    if not event.rest and not event.ipa:
        raise RhythmParseError(f"Line {line_no}: event requires 'ipa' or 'rest: true'")
    return event, index


def _compact_events(compact: str, start_beat: float = 0.0) -> list[RhythmEvent]:
    events: list[RhythmEvent] = []
    beat = start_beat
    for token in compact.split():
        if token in ("-", "–", "—"):
            events.append(RhythmEvent(beat=beat, rest=True))
        else:
            events.append(RhythmEvent(ipa=token, beat=beat))
        beat += 1.0
    return events


def parse_rhythm_text(text: str) -> RhythmSpec:
    """Parse structured or compact rhythm text into a RhythmSpec."""
    lines = [(no + 1, _strip_comment(raw).rstrip()) for no, raw in enumerate(text.splitlines())]
    lines = [(no, line) for no, line in lines if line.strip()]
    structured = any(
        line.strip() and not line.startswith((" ", "\t", "-"))
        and line.split(":", 1)[0].strip() in TOP_KEYS
        for _, line in lines
        if ":" in line
    )
    spec = RhythmSpec(raw_text=text)
    if not structured:
        compact = " ".join(line.strip() for _, line in lines)
        spec.events = _compact_events(compact)
        if not spec.events:
            raise RhythmParseError("No rhythm events found in input")
        return spec

    index = 0
    sequence_lines: list[tuple[int, str]] = []
    while index < len(lines):
        line_no, line = lines[index]
        indent = len(line) - len(line.lstrip())
        if indent == 0 and ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            if key == "tempo":
                spec.bpm = _parse_float(value, key, line_no)
            elif key == "meter":
                parts = _unquote(value).split("/")
                if len(parts) != 2:
                    raise RhythmParseError(f"Line {line_no}: meter must look like 4/4")
                spec.meter = (int(parts[0]), int(parts[1]))
            elif key == "swing":
                spec.swing = _parse_float(value, key, line_no)
                if not 0 < spec.swing < 100:
                    raise RhythmParseError(f"Line {line_no}: swing must be between 0 and 100")
            elif key == "sequence":
                if value:
                    spec.events = _compact_events(_unquote(value))
                else:
                    index += 1
                    while index < len(lines):
                        sequence_lines.append(lines[index])
                        index += 1
                    continue
            else:
                raise RhythmParseError(f"Line {line_no}: unknown top-level key {key!r}")
        index += 1

    if not spec.events and sequence_lines:
        base_indent = len(sequence_lines[0][1]) - len(sequence_lines[0][1].lstrip())
        if sequence_lines[0][1].lstrip().startswith("-"):
            index = 0
            while index < len(sequence_lines):
                line_no, line = sequence_lines[index]
                if not line.lstrip().startswith("-"):
                    raise RhythmParseError(f"Line {line_no}: expected a '- ' list item")
                event, index = _parse_event_item(sequence_lines, index, base_indent)
                spec.events.append(event)
        else:
            compact = " ".join(line.strip() for _, line in sequence_lines)
            spec.events = _compact_events(compact)
    if not spec.events:
        raise RhythmParseError("No rhythm events found in input")
    if spec.bpm <= 0:
        raise RhythmParseError("tempo must be positive")
    return spec
