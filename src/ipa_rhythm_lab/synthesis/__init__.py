"""Modular synthesis backends.

Imports are lazy so that analysis and synthesis modules can reference each
other's data classes without circular-import problems.
"""

__all__ = [
    "AudioResult",
    "SynthBackend",
    "SynthRequest",
    "TrackSet",
    "VoiceSettings",
    "KlattBaselineBackend",
]


def __getattr__(name: str):
    if name in {"AudioResult", "SynthBackend", "SynthRequest", "TrackSet", "VoiceSettings"}:
        from ipa_rhythm_lab.synthesis import base

        return getattr(base, name)
    if name == "KlattBaselineBackend":
        from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend

        return KlattBaselineBackend
    raise AttributeError(name)
