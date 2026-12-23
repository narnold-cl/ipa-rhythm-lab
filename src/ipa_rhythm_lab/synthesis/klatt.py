"""Baseline controllable formant (source-filter) synthesizer.

This backend turns parsed IPA phones into control-rate tracks (F0, periodic
power, aperiodic power, and two formant filter paths) and renders them with
the shared harmonic-plus-noise engine. It supports vowels, stops, fricatives,
nasals, approximants, taps, aspiration, length marks, stress, intensity, and
explicit per-symbol fallbacks. Unsupported phones render as silence with a
warning; they are never silently substituted.

Coarticulation modes:
- ``connected``: one continuous track over the whole phrase, with formant and
  F0 interpolation across syllable boundaries;
- ``syllable``: coarticulation inside each syllable only; syllables are placed
  at their exact scheduled onsets with short edge fades;
- ``none``: every phone is rendered independently and concatenated at its
  computed onset (explicit no-coarticulation mode).

The synthesizer is an experimental instrument, not a natural-sounding TTS.
"""

from dataclasses import dataclass

import numpy as np

from ipa_rhythm_lab import config
from ipa_rhythm_lab.analysis.annotations import (
    PROVENANCE_ESTIMATED,
    PROVENANCE_MEASURED,
    AnnotationSet,
    annotations_to_tracks,
)
from ipa_rhythm_lab.analysis.frames import compute_frame_grid, extract_frames
from ipa_rhythm_lab.analysis.periodicity import analyze_periodicity
from ipa_rhythm_lab.analysis.pitch import estimate_f0_voicing
from ipa_rhythm_lab.analysis.spectral import lpc_formants
from ipa_rhythm_lab.errors import BackendError
from ipa_rhythm_lab.ipa.inventory import NEUTRAL_FORMANTS, PhoneFeatures, get_phone_features
from ipa_rhythm_lab.ipa.parser import (
    ASPIRATED_MARK,
    BREATHY_MARK,
    HALF_LENGTH_MARK,
    LENGTH_MARK,
    NASALIZATION_MARK,
    VOICELESS_MARKS,
    PhoneSegment,
    Phrase,
)
from ipa_rhythm_lab.rhythm.scheduler import Schedule
from ipa_rhythm_lab.synthesis.base import AudioResult, SynthBackend, SynthRequest, TrackSet, VoiceSettings
from ipa_rhythm_lab.synthesis.renderer import render_tracks

_STRESS_POWER = {0: 1.0, 1: 1.3, 2: 1.15}
_STRESS_F0 = {0: 1.0, 1: 1.15, 2: 1.08}


@dataclass
class PhoneBlock:
    phone: PhoneSegment
    features: PhoneFeatures | None
    start_sample: int
    end_sample: int
    syllable_index: int
    phone_index: int
    stress: int
    intensity: float


def _phone_weights(syllable) -> list[float]:
    weights = []
    for phone in syllable.phones:
        weight = phone.features.duration_weight if phone.features else 1.0
        if LENGTH_MARK in phone.diacritics:
            weight *= config.LENGTH_MARK_FACTOR
        if HALF_LENGTH_MARK in phone.diacritics:
            weight *= config.HALF_LENGTH_MARK_FACTOR
        weights.append(weight)
    return weights


def _distribute(total_samples: int, weights: list[float]) -> list[int]:
    if not weights:
        return []
    total_weight = sum(weights)
    raw = [total_samples * weight / total_weight for weight in weights]
    floors = [int(value) for value in raw]
    remainder = total_samples - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - floors[i], reverse=True)
    for index in order[:remainder]:
        floors[index] += 1
    return floors


def build_blocks(phrase: Phrase, schedule: Schedule, settings: VoiceSettings) -> tuple[list[PhoneBlock], list[str]]:
    events = [event for event in schedule.events if not event.rest]
    if len(events) != len(phrase.syllables):
        raise BackendError(
            f"Rhythm has {len(events)} sounding events but the IPA phrase has "
            f"{len(phrase.syllables)} syllables; they must correspond one-to-one"
        )
    blocks: list[PhoneBlock] = []
    warnings = list(phrase.warnings)
    for syllable_index, (syllable, event) in enumerate(zip(phrase.syllables, events)):
        durations = _distribute(event.duration_samples, _phone_weights(syllable))
        cursor = event.onset_sample
        for phone_index, (phone, duration) in enumerate(zip(syllable.phones, durations)):
            features = phone.features
            if features is None and phone.symbol in settings.fallbacks:
                target = settings.fallbacks[phone.symbol]
                features = get_phone_features(target)
                warnings.append(
                    f"Explicit fallback {phone.symbol!r} -> {target!r} applied in syllable {syllable.raw!r}"
                )
                if features is None:
                    warnings.append(f"Fallback target {target!r} is itself unsupported; rendering silence")
            if duration <= 0:
                warnings.append(
                    f"Phone {phone.raw!r} in syllable {syllable.raw!r} received zero duration; skipped"
                )
            blocks.append(
                PhoneBlock(
                    phone=phone,
                    features=features,
                    start_sample=cursor,
                    end_sample=cursor + duration,
                    syllable_index=syllable_index,
                    phone_index=phone_index,
                    stress=syllable.stress,
                    intensity=event.intensity,
                )
            )
            cursor += duration
    return blocks, warnings


def _shift_blocks(blocks: list[PhoneBlock], offset: int) -> list[PhoneBlock]:
    shifted = []
    for block in blocks:
        shifted.append(
            PhoneBlock(
                phone=block.phone,
                features=block.features,
                start_sample=block.start_sample - offset,
                end_sample=block.end_sample - offset,
                syllable_index=block.syllable_index,
                phone_index=block.phone_index,
                stress=block.stress,
                intensity=block.intensity,
            )
        )
    return shifted


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or values.size == 0:
        return values
    kernel = np.ones(width) / width
    padded = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _interp_keyframes(
    keyframes: list[tuple[float, np.ndarray]],
    times: np.ndarray,
    default: np.ndarray,
) -> np.ndarray:
    if not keyframes:
        return np.tile(default, (times.size, 1))
    keyframes = sorted(keyframes, key=lambda item: item[0])
    key_times = np.array([item[0] for item in keyframes])
    key_values = np.stack([item[1] for item in keyframes])
    return np.stack(
        [np.interp(times, key_times, key_values[:, column]) for column in range(key_values.shape[1])],
        axis=1,
    )


def build_tracks(
    blocks: list[PhoneBlock],
    settings: VoiceSettings,
    n_samples: int,
    smooth_frames: int = 6,
) -> TrackSet:
    """Build control-rate synthesis tracks for an ordered list of phone blocks."""
    sample_rate = settings.sample_rate
    control_rate = settings.control_rate
    n_control = max(1, int(np.ceil(n_samples / sample_rate * control_rate)))
    times = (np.arange(n_control) + 0.5) / control_rate

    neutral_freqs = np.array([freq for freq, _ in NEUTRAL_FORMANTS])
    neutral_bws = np.array([bw for _, bw in NEUTRAL_FORMANTS])
    periodic = np.zeros(n_control)
    aperiodic = np.zeros(n_control)
    formant_keys: list[tuple[float, np.ndarray]] = [[] for _ in range(8)]
    noise_keys: list[tuple[float, np.ndarray]] = [[] for _ in range(8)]
    f0_keys: list[tuple[float, float]] = []
    total_duration = max(n_samples / sample_rate, 1e-6)

    for block in blocks:
        features = block.features
        if features is None or block.end_sample <= block.start_sample:
            continue
        start = block.start_sample / sample_rate
        end = block.end_sample / sample_rate
        center = (start + end) / 2.0
        duration = max(end - start, 1.0 / control_rate)
        diacritics = set(block.phone.diacritics)
        stress_power = _STRESS_POWER.get(block.stress, 1.0)
        stress_f0 = _STRESS_F0.get(block.stress, 1.0)
        intensity = block.intensity
        declination = 1.0 - 0.08 * min(center / total_duration, 1.0)
        f0_keys.append((center, settings.base_f0 * stress_f0 * declination))
        manner = features.manner
        mask = (times >= start) & (times <= end)

        if manner in ("vowel", "approximant", "nasal"):
            formants = features.formants or NEUTRAL_FORMANTS
            if NASALIZATION_MARK in diacritics and manner == "vowel":
                formants = ((250.0, 80.0),) + tuple(formants[1:])
            freqs = np.array([freq for freq, _ in formants])
            bws = np.array([bw for _, bw in formants])
            formant_keys[0].append((center, freqs))
            formant_keys[1].append((center, bws))
            noise_keys[0].append((center, freqs))
            noise_keys[1].append((center, bws))
            target = features.periodic_power * intensity * stress_power
            if NASALIZATION_MARK in diacritics and manner == "vowel":
                target *= 0.85
            if diacritics & VOICELESS_MARKS:
                target = 0.0
            if BREATHY_MARK in diacritics:
                target *= 0.8
                aperiodic[mask] = 0.01 * intensity * stress_power
            periodic[mask] = target
        elif manner == "stop":
            locus = features.locus or features.formants or NEUTRAL_FORMANTS
            locus_freqs = np.array([freq for freq, _ in locus])
            locus_bws = np.array([bw for _, bw in locus])
            burst_ms = features.burst_ms or 10.0
            aspiration_ms = features.aspiration_ms or 10.0
            if ASPIRATED_MARK in diacritics:
                aspiration_ms += 40.0
            if BREATHY_MARK in diacritics:
                aspiration_ms += 20.0
            duration_ms = duration * 1000.0
            if burst_ms + aspiration_ms > duration_ms:
                scale = duration_ms / (burst_ms + aspiration_ms)
                burst_ms *= scale
                aspiration_ms *= scale
            closure_end = end - (burst_ms + aspiration_ms) / 1000.0
            burst_end = closure_end + burst_ms / 1000.0
            formant_keys[0].extend([(start, locus_freqs), (closure_end, locus_freqs), (end, locus_freqs)])
            formant_keys[1].extend([(start, locus_bws), (closure_end, locus_bws), (end, locus_bws)])
            burst_freqs = (
                np.array([freq for freq, _ in features.noise_formants])
                if features.noise_formants
                else locus_freqs
            )
            burst_bws = (
                np.array([bw for _, bw in features.noise_formants]) if features.noise_formants else locus_bws
            )
            if burst_freqs.size < 4:
                burst_freqs = np.pad(burst_freqs, (0, 4 - burst_freqs.size))
                burst_bws = np.pad(burst_bws, (0, 4 - burst_bws.size))
            noise_keys[0].extend([(closure_end, burst_freqs), (burst_end, locus_freqs), (end, locus_freqs)])
            noise_keys[1].extend([(closure_end, burst_bws), (burst_end, locus_bws), (end, locus_bws)])
            closure_mask = (times >= start) & (times < closure_end)
            burst_mask = (times >= closure_end) & (times < burst_end)
            aspiration_mask = (times >= burst_end) & (times <= end)
            voicing_bar = features.periodic_power * intensity * stress_power if features.voiced else 0.0
            if diacritics & VOICELESS_MARKS:
                voicing_bar = 0.0
            periodic[closure_mask] = voicing_bar
            periodic[burst_mask] = 0.0
            periodic[aspiration_mask] = 0.0
            aperiodic[burst_mask] = features.burst_power * intensity * stress_power
            if aspiration_mask.any():
                decay = np.linspace(1.0, 0.3, int(aspiration_mask.sum()))
                aspiration_power = features.aspiration_power * intensity * stress_power
                if ASPIRATED_MARK in diacritics:
                    aspiration_power *= 2.5
                if BREATHY_MARK in diacritics:
                    aspiration_power *= 1.5
                aperiodic[aspiration_mask] = aspiration_power * decay
        elif manner == "fricative":
            locus = features.locus or features.formants or NEUTRAL_FORMANTS
            locus_freqs = np.array([freq for freq, _ in locus])
            locus_bws = np.array([bw for _, bw in locus])
            noise_formants = features.noise_formants or locus
            noise_freqs = np.array([freq for freq, _ in noise_formants])
            noise_bws = np.array([bw for _, bw in noise_formants])
            if noise_freqs.size < 4:
                noise_freqs = np.pad(noise_freqs, (0, 4 - noise_freqs.size))
                noise_bws = np.pad(noise_bws, (0, 4 - noise_bws.size))
            formant_keys[0].extend([(center, locus_freqs), (end, locus_freqs)])
            formant_keys[1].extend([(center, locus_bws), (end, locus_bws)])
            noise_keys[0].extend([(center, noise_freqs), (end, locus_freqs)])
            noise_keys[1].extend([(center, noise_bws), (end, locus_bws)])
            periodic[mask] = features.periodic_power * intensity * stress_power
            if diacritics & VOICELESS_MARKS:
                periodic[mask] = 0.0
            aperiodic[mask] = features.aperiodic_power * intensity * stress_power
        elif manner == "aspirate":
            formant_keys[0].append((center, neutral_freqs))
            formant_keys[1].append((center, neutral_bws))
            noise_keys[0].append((center, neutral_freqs))
            noise_keys[1].append((center, neutral_bws))
            periodic[mask] = features.periodic_power * intensity * stress_power
            aperiodic[mask] = features.aperiodic_power * intensity * stress_power

    periodic = _moving_average(periodic, smooth_frames) * settings.level_scale
    aperiodic = _moving_average(aperiodic, smooth_frames) * settings.level_scale

    formant_freqs = _interp_keyframes(formant_keys[0], times, neutral_freqs)
    formant_bws = _interp_keyframes(formant_keys[1], times, neutral_bws)
    noise_freqs = _interp_keyframes(noise_keys[0], times, neutral_freqs)
    noise_bws = _interp_keyframes(noise_keys[1], times, neutral_bws)

    if f0_keys:
        key_times = np.array([item[0] for item in f0_keys])
        key_values = np.array([item[1] for item in f0_keys])
        order = np.argsort(key_times)
        f0 = np.interp(times, key_times[order], key_values[order])
        f0 = _moving_average(f0, 5)
    else:
        f0 = np.full(n_control, settings.base_f0)
    f0 = np.maximum(f0, 30.0)

    return TrackSet(
        sample_rate=sample_rate,
        control_rate=control_rate,
        n_samples=n_samples,
        f0=f0,
        periodic_power=np.maximum(periodic, 0.0),
        aperiodic_power=np.maximum(aperiodic, 0.0),
        formants_freq=formant_freqs,
        formants_bw=formant_bws,
        noise_freq=noise_freqs,
        noise_bw=noise_bws,
        normalize=False,
    )


class KlattBaselineBackend(SynthBackend):
    """Baseline backend: formant synthesis plus harmonic-comb analysis."""

    def capabilities(self) -> dict:
        return {
            "id": config.SYNTH_BACKEND_ID,
            "version": config.SYNTH_BACKEND_VERSION,
            "type": "formant_source_filter_baseline",
            "controls": [
                "timing_and_rhythm",
                "f0_and_contour",
                "periodic_power",
                "aperiodic_power",
                "amplitude_envelope",
                "formant_frequencies_and_bandwidths",
                "aspiration_and_frication_noise",
                "stop_closure_burst_and_release",
                "stress_and_intensity",
                "explicit_phone_fallbacks",
            ],
            "coarticulation_modes": ["connected", "syllable", "none"],
            "analysis": {
                "method": config.ANALYSIS_METHOD,
                "version": config.ANALYSIS_METHOD_VERSION,
                "note": "Least-squares harmonic projection approximation, not WORLD/STRAIGHT decomposition",
            },
            "limitations": [
                "Formant targets are general averages, not language-specific",
                "Nasalization and breathy voice are rough approximations",
                "No neural or pretrained model is used by this backend",
            ],
        }

    def synthesize(self, request: SynthRequest) -> AudioResult:
        settings = request.settings
        sample_rate = settings.sample_rate
        blocks, warnings = build_blocks(request.phrase, request.schedule, settings)
        total_samples = request.schedule.total_samples

        if request.isolate is not None:
            syllable_index, phone_index = request.isolate
            selected = [
                block
                for block in blocks
                if block.syllable_index == syllable_index and block.phone_index == phone_index
            ]
            groups = [selected] if selected else []
            placements = [0]
            total_samples = max(
                (block.end_sample - block.start_sample for block in selected),
                default=sample_rate // 2,
            )
            fade_seconds = 0.005
        elif settings.coarticulation == "connected":
            groups = [blocks] if blocks else []
            placements = [blocks[0].start_sample] if blocks else [0]
            fade_seconds = 0.01
        elif settings.coarticulation == "syllable":
            order: list[int] = []
            for block in blocks:
                if block.syllable_index not in order:
                    order.append(block.syllable_index)
            groups = [
                [block for block in blocks if block.syllable_index == syllable_index]
                for syllable_index in order
            ]
            placements = [group[0].start_sample for group in groups if group]
            groups = [group for group in groups if group]
            fade_seconds = 0.01
        elif settings.coarticulation == "none":
            groups = [[block] for block in blocks]
            placements = [group[0].start_sample for group in groups]
            fade_seconds = 0.003
        else:
            raise BackendError(f"Unknown coarticulation mode {settings.coarticulation!r}")

        output = np.zeros(total_samples)
        smooth_frames = 6 if settings.coarticulation == "connected" else 3
        for group, placement in zip(groups, placements):
            offset = group[0].start_sample
            span = group[-1].end_sample - offset
            if span <= 0:
                continue
            tracks = build_tracks(_shift_blocks(group, offset), settings, span, smooth_frames=smooth_frames)
            tracks.prevent_clipping = False
            audio, info = render_tracks(tracks, seed=settings.seed)
            fade = min(int(fade_seconds * sample_rate), audio.size // 2)
            if fade > 0:
                ramp = np.linspace(0.0, 1.0, fade)
                audio[:fade] *= ramp
                audio[-fade:] *= ramp[::-1]
            end = min(placement + audio.size, output.size)
            output[placement:end] += audio[: end - placement]
            if info["clipping_prevented"]:
                warnings.append("Clipping was prevented while rendering a segment")

        normalized = False
        clipping_prevented = False
        peak = float(np.max(np.abs(output))) if output.size else 0.0
        if peak > config.CLIPPING_PEAK:
            output = output * (config.CLIPPING_PEAK / peak)
            clipping_prevented = True
            peak = config.CLIPPING_PEAK
            warnings.append("Output exceeded full scale; gain was reduced to prevent clipping")
        if settings.normalize and peak > 0:
            output = output * (config.NORMALIZE_PEAK / peak)
            normalized = True
        return AudioResult(
            samples=output.astype(np.float32),
            sample_rate=sample_rate,
            warnings=warnings,
            normalized=normalized,
            clipping_prevented=clipping_prevented,
        )

    def analyze(self, audio: np.ndarray, sample_rate: int) -> AnnotationSet:
        audio = np.asarray(audio, dtype=np.float64)
        frame_length = int(round(sample_rate * config.DEFAULT_FRAME_LENGTH_MS / 1000.0))
        hop = int(round(sample_rate * config.DEFAULT_HOP_MS / 1000.0))
        grid = compute_frame_grid(audio.size, frame_length, hop)
        frames = extract_frames(audio, grid)
        f0 = np.zeros(grid.n_frames)
        confidence = np.zeros(grid.n_frames)
        voiced = np.zeros(grid.n_frames, dtype=bool)
        for index in range(grid.n_frames):
            f0[index], confidence[index] = estimate_f0_voicing(frames[index], sample_rate)
            voiced[index] = f0[index] > 0
        total, periodic, aperiodic = analyze_periodicity(
            audio, sample_rate, grid, f0, confidence, voiced
        )
        harmonic_ratio = np.where(total > 1e-12, periodic / np.maximum(total, 1e-12), 0.0)
        not_harmonic = voiced & (harmonic_ratio < 0.35)
        if not_harmonic.any():
            voiced = voiced.copy()
            voiced[not_harmonic] = False
            f0 = f0.copy()
            f0[not_harmonic] = 0.0
            periodic = periodic.copy()
            periodic[not_harmonic] = 0.0
            aperiodic = aperiodic.copy()
            aperiodic[not_harmonic] = total[not_harmonic]
        formants_freq = np.full((grid.n_frames, 4), np.nan)
        formants_bw = np.full((grid.n_frames, 4), np.nan)
        for index in range(grid.n_frames):
            if total[index] <= 1e-12:
                continue
            freqs, bws = lpc_formants(frames[index], sample_rate)
            formants_freq[index] = freqs
            formants_bw[index] = bws
        return AnnotationSet(
            sample_rate=sample_rate,
            frame_length=frame_length,
            hop=hop,
            time=grid.center_times(sample_rate),
            frame_start=grid.start_times(sample_rate),
            total_power=total,
            periodic_power=periodic,
            aperiodic_power=aperiodic,
            rms=np.sqrt(total),
            f0=f0,
            voicing_prob=confidence,
            voiced=voiced,
            formants_freq=formants_freq,
            formants_bw=formants_bw,
            provenance={
                "total_power": PROVENANCE_MEASURED,
                "rms": PROVENANCE_MEASURED,
                "periodic_power": PROVENANCE_ESTIMATED,
                "aperiodic_power": PROVENANCE_ESTIMATED,
                "f0": PROVENANCE_ESTIMATED,
                "voicing_prob": PROVENANCE_ESTIMATED,
                "formants_freq": PROVENANCE_ESTIMATED,
                "formants_bw": PROVENANCE_ESTIMATED,
            },
            method=config.ANALYSIS_METHOD,
            method_version=config.ANALYSIS_METHOD_VERSION,
            source="analyze",
        )

    def resynthesize(
        self,
        annotations: AnnotationSet,
        settings: VoiceSettings,
        n_samples: int | None = None,
    ) -> AudioResult:
        if n_samples is None:
            if annotations.n_frames:
                n_samples = int(
                    round((annotations.frame_start[-1] * annotations.sample_rate) + annotations.frame_length)
                )
            else:
                n_samples = settings.sample_rate
        tracks = annotations_to_tracks(annotations, settings, n_samples)
        audio, info = render_tracks(tracks, seed=settings.seed)
        warnings = []
        if info["clipping_prevented"]:
            warnings.append("Clipping was prevented during re-synthesis")
        return AudioResult(
            samples=audio,
            sample_rate=settings.sample_rate,
            warnings=warnings,
            normalized=info["normalized"],
            clipping_prevented=info["clipping_prevented"],
        )
