"""High-level pipeline connecting IPA input, rhythm, synthesis, and analysis."""

from ipa_rhythm_lab import config
from ipa_rhythm_lab.analysis.annotations import AnnotationSet
from ipa_rhythm_lab.errors import RhythmParseError
from ipa_rhythm_lab.ipa.parser import Phrase, parse_ipa_sequence
from ipa_rhythm_lab.rhythm.parser import RhythmEvent, RhythmSpec, parse_rhythm_text
from ipa_rhythm_lab.rhythm.scheduler import Schedule, build_schedule
from ipa_rhythm_lab.synthesis.base import AudioResult, SynthRequest, VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend


def events_from_compact(text: str) -> list[RhythmEvent]:
    events: list[RhythmEvent] = []
    beat = 0.0
    for token in text.split():
        if token in ("-", "–", "—"):
            events.append(RhythmEvent(beat=beat, rest=True))
        else:
            events.append(RhythmEvent(ipa=token, beat=beat))
        beat += 1.0
    return events


def build_request(
    ipa_text: str,
    rhythm_text: str,
    settings: VoiceSettings,
) -> tuple[SynthRequest, RhythmSpec]:
    """Build a SynthRequest from compact IPA text and optional rhythm text.

    When rhythm text contains structured events with ``ipa`` fields, those
    events are authoritative. Otherwise compact IPA text is converted to
    one-beat-per-token events (``-`` marks a rest).
    """
    if rhythm_text and rhythm_text.strip():
        spec = parse_rhythm_text(rhythm_text)
    else:
        spec = RhythmSpec(raw_text=ipa_text, events=events_from_compact(ipa_text))
    sounding = [event for event in spec.events if not event.rest]
    if not sounding:
        raise RhythmParseError("The rhythm contains no sounding events")
    phrase = parse_ipa_sequence(" ".join(event.ipa for event in sounding))
    if not phrase.syllables:
        raise RhythmParseError("No syllables could be parsed from the IPA input")
    schedule = build_schedule(spec, settings.sample_rate)
    scheduled_sounding = [event for event in schedule.events if not event.rest]
    if len(scheduled_sounding) != len(phrase.syllables):
        raise RhythmParseError(
            f"Rhythm has {len(scheduled_sounding)} sounding events but parsed "
            f"{len(phrase.syllables)} syllables; check that each event has one IPA syllable"
        )
    return SynthRequest(phrase=phrase, schedule=schedule, settings=settings), spec


def generate(
    ipa_text: str,
    rhythm_text: str,
    settings: VoiceSettings,
    backend: KlattBaselineBackend | None = None,
) -> dict:
    """Run the full generate-and-analyze pipeline and return all artifacts."""
    backend = backend or KlattBaselineBackend()
    request, spec = build_request(ipa_text, rhythm_text, settings)
    result = backend.synthesize(request)
    annotations = backend.analyze(result.samples, settings.sample_rate)
    annotations.source = f"synthesize:{config.SYNTH_BACKEND_ID}:{config.SYNTH_BACKEND_VERSION}"
    return {
        "request": request,
        "spec": spec,
        "result": result,
        "annotations": annotations,
        "backend": backend,
    }


def resynthesize(
    annotations: AnnotationSet,
    settings: VoiceSettings,
    backend: KlattBaselineBackend | None = None,
    n_samples: int | None = None,
) -> AudioResult:
    backend = backend or KlattBaselineBackend()
    return backend.resynthesize(annotations, settings, n_samples=n_samples)
