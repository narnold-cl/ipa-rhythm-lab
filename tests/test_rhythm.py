import pytest

from ipa_rhythm_lab.errors import RhythmParseError
from ipa_rhythm_lab.rhythm import build_schedule, parse_rhythm_text

STRUCTURED = """tempo: 120
meter: 4/4
sequence:
  - ipa: "ta"
    beat: 0
    duration_beats: 1
  - rest: true
    beat: 1
    duration_beats: 0.5
  - ipa: "sa"
    beat: 1.5
    duration_beats: 0.5
    onset_offset: 0.01
    duration_multiplier: 2.0
    intensity: 1.5
    label: "test"
"""


def test_structured_parse():
    spec = parse_rhythm_text(STRUCTURED)
    assert spec.bpm == 120
    assert spec.meter == (4, 4)
    assert len(spec.events) == 3
    assert spec.events[2].onset_offset_seconds == 0.01
    assert spec.events[2].duration_multiplier == 2.0
    assert spec.events[2].intensity == 1.5
    assert spec.events[2].label == "test"
    assert spec.events[1].rest is True


def test_compact_parse_with_rest():
    spec = parse_rhythm_text("ta  -  sa")
    assert [event.ipa for event in spec.events] == ["ta", "", "sa"]
    assert spec.events[1].rest is True
    assert [event.beat for event in spec.events] == [0.0, 1.0, 2.0]


def test_scheduler_exact_samples_no_drift():
    spec = parse_rhythm_text("tempo: 120\nsequence:\n  - ipa: \"a\"\n    beat: 37\n    duration_beats: 1")
    schedule = build_schedule(spec, 16000)
    assert schedule.events[0].onset_sample == 37 * 8000
    assert schedule.events[0].duration_samples == 8000


def test_scheduler_many_beats_no_cumulative_drift():
    lines = ["tempo: 120", "sequence:"]
    for beat in range(50):
        lines.append(f"  - ipa: \"a\"\n    beat: {beat}\n    duration_beats: 1")
    schedule = build_schedule(parse_rhythm_text("\n".join(lines)), 16000)
    for event in schedule.events:
        assert event.onset_sample == event.index * 8000


def test_scheduler_offsets_multipliers_and_rests():
    schedule = build_schedule(parse_rhythm_text(STRUCTURED), 16000)
    rest, sounding = schedule.events[1], schedule.events[2]
    assert rest.rest is True
    assert sounding.onset_sample == int(1.5 * 8000) + 160
    assert sounding.duration_samples == int(0.5 * 2.0 * 8000)
    assert sounding.intensity == 1.5


def test_swing_shifts_offbeat_eighths():
    straight = parse_rhythm_text("tempo: 120\nsequence:\n  - ipa: \"a\"\n    beat: 0.5\n    duration_beats: 0.5")
    swung = parse_rhythm_text("tempo: 120\nswing: 66\nsequence:\n  - ipa: \"a\"\n    beat: 0.5\n    duration_beats: 0.5")
    assert build_schedule(straight, 16000).events[0].onset_sample == 4000
    assert build_schedule(swung, 16000).events[0].onset_sample == round(0.66 * 8000)


def test_meter_grid_bars():
    spec = parse_rhythm_text("tempo: 120\nmeter: 3/4\nsequence:\n  - ipa: \"a\"\n    beat: 0\n    duration_beats: 7")
    schedule = build_schedule(spec, 16000)
    assert schedule.bar_grid_samples == [0, 3 * 8000, 6 * 8000]


def test_rhythm_errors():
    with pytest.raises(RhythmParseError):
        parse_rhythm_text("tempo: 120\nsequence:\n  - ipa: \"a\"\n    duration_beats: 0")
    with pytest.raises(RhythmParseError):
        parse_rhythm_text("tempo: 120\nsequence:\n  - ipa: \"a\"\n    bogus: 1")
    with pytest.raises(RhythmParseError):
        parse_rhythm_text("tempo: -5\nsequence:\n  - ipa: \"a\"")
    with pytest.raises(RhythmParseError):
        parse_rhythm_text("   ")


def test_schedule_dict_roundtrip():
    schedule = build_schedule(parse_rhythm_text(STRUCTURED), 16000)
    restored = type(schedule).from_dict(schedule.to_dict())
    assert restored.to_dict() == schedule.to_dict()
