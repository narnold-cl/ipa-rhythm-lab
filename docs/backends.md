# Synthesis backends

## Baseline: `klatt_baseline` (implemented)

A Klatt-style source-filter synthesizer. Identity: `klatt_baseline` version
1.0. No pretrained model, no network access, no downloads.

Capabilities:

- voiced pulse-train source with configurable F0 contour and declination;
- independent periodic and aperiodic power tracks with per-block power matching;
- four time-varying formant resonators per path (frequencies and bandwidths);
- vowels, stops (closure, burst, aspiration, VOT-like timing), taps, fricatives,
  nasals, approximants, glottal stops, and glottal aspiration (`h`, `ɦ`);
- stress, intensity, length marks, aspiration/breathy/voiceless diacritics,
  nasalization (rough approximation), and explicit per-symbol fallbacks;
- coarticulation modes `connected`, `syllable`, and `none`;
- analysis and annotation-driven re-synthesis (see `docs/analysis.md`).

Inventory coverage: 28 vowels and a broad set of common consonants (see
`src/ipa_rhythm_lab/ipa/inventory.py`). Formant targets are general averages,
not language-specific norms. Unsupported symbols produce explicit warnings and
render as silence unless a fallback is configured.

Limitations: not natural-sounding TTS; nasalization and breathy voice are rough
approximations; very short events can crush phone durations; the analysis
decomposition is an approximation.

## Neural model adapters (not implemented)

No neural backend is integrated in this release, and no checkpoint is
downloaded. The application runs in baseline mode regardless. Candidates for a
future adapter, with the verification required before integration:

| Candidate | Potential role | Required verification before use |
| --- | --- | --- |
| FACodec / NaturalSpeech 3 | factorized speech representation with reconstruction path | checkpoint and code availability, license, local inference, encoder **and** decoder availability, sample rate, hardware/memory, phonetic contrast preservation |
| X-Codec | speech-oriented HuBERT/WavLM encode/decode | same checklist; confirm a real decoder exists for the chosen variant |
| IRCAM RAVE | continuous latent audio synthesis | confirm speech orientation and whether output is phoneme-conditioned; do not assume it is a phonetic generator |
| USAD 2.0 | general audio representation encoder | treat as analysis/embedding only unless a compatible decoder exists; an encoder alone cannot synthesize |
| HuBERT / WavLM | representation baselines | not standalone waveform generators |

For every candidate, record: checkpoint and code availability, local inference
support, license and permitted use, sample rate and input requirements,
encoder/decoder availability, phonetic-contrast preservation, and hardware and
memory requirements. Optional models must live in separate dependency extras
or adapters so the core installation is never destabilized.

## Latent exploration honesty rules

- A neural latent may entangle speaker, phonetics, prosody, and recording
  conditions. Latent controls must be labelled exploratory dimensions unless
  validated by measurable acoustic properties and listening tests.
- Provide interpolation and small perturbations, retain the original latent,
  allow reset/undo, show audio before and after, and measure whether a change
  affects the intended acoustic property.
- Never label a latent axis as aspiration, voicing, place, or manner without
  supporting tests. No such claims are made in this release.
