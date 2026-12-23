# IPA Rhythm Lab

A locally runnable Python workbench for rhythmic IPA syllable synthesis and
phonetic exploration. Enter IPA syllables with a rhythm, hear the result,
inspect periodic/aperiodic energy, F0, voicing, formants and boundaries,
edit annotations, re-synthesize, and save the complete project.

The application is an **experimental phonetic instrument**, not a natural-sounding
text-to-speech system. It runs entirely locally: no cloud API, no paid service,
no model downloads.

## What is implemented

- **P0 baseline:** IPA parsing with diacritic preservation, deterministic
  sample-accurate rhythm scheduling, a controllable formant (source-filter)
  synthesizer, browser UI with playback and WAV export, timeline plots,
  JSON/NPZ/WAV project save/load.
- **P1 annotations and re-synthesis:** frame-level periodic and aperiodic
  power, F0, voicing probability, total power and LPC formants, each with
  provenance (measured / estimated / edited / derived). Edits are
  non-destructive and drive actual re-synthesis through a harmonic-plus-noise
  renderer with independent periodic and aperiodic power control.
- **P2/P3 (not implemented):** neural codec/latent backends and batch
  evaluation tooling. See `docs/backends.md` for the evaluation checklist.
  No latent dimension is claimed to be a phonetic control.

## Installation

Requires Python 3.10+ (developed on 3.12). Core dependencies: `numpy`, `scipy`.

```bash
python3 -m pip install -e .          # install the package
python3 -m pip install -e '.[dev]'   # plus pytest for development
```

No neural model, checkpoint, or optional system executable is required.

## Run the workbench

```bash
python -m ipa_rhythm_lab.app ui
# open http://127.0.0.1:8765/ in a browser
```

The UI binds to loopback only. It provides:

- compact IPA and structured/compact rhythm editors;
- tempo/meter/rests/offsets/duration multipliers/intensity via rhythm text;
- backend settings (sample rate, base F0, coarticulation mode, level scale,
  optional normalization);
- full-phrase and per-event playback, loopable regions, WAV download;
- waveform, spectrogram, F0/voicing and periodic/aperiodic/total power plots
  with phone boundaries and the rhythmic grid;
- per-event periodic/aperiodic/F0 gain edits followed by re-synthesis,
  undo of edit sets, and annotation provenance display;
- project save/load directories and annotation JSON/CSV export.

### Command line

```bash
# render rhythm text to WAV (optionally saving a full project)
python -m ipa_rhythm_lab.app render examples/allophony_demo.rhythm.txt \
    --out demo.wav --project-dir demo_project

# compact IPA input instead of a rhythm file
python -m ipa_rhythm_lab.app render - --ipa "ta  sa  -  ʔa" --out compact.wav

# analyze an existing WAV into annotations
python -m ipa_rhythm_lab.app analyze input.wav --out annotations.json --csv annotations.csv

# render the bundled allophony demo
python -m ipa_rhythm_lab.app demo --out allophony_demo.wav
```

## Input formats

- IPA syntax: `docs/ipa_syntax.md`
- Rhythm syntax and scheduling semantics: `docs/rhythm_syntax.md`
- Periodic/aperiodic analysis and re-synthesis: `docs/analysis.md`
- Backend capabilities, limitations, and neural-model evaluation checklist:
  `docs/backends.md`

Example rhythm (also in `examples/allophony_demo.rhythm.txt`):

```text
tempo: 100
meter: 4/4
sequence:
  - ipa: "tʰa"
    beat: 0
    duration_beats: 1
    label: "aspirated"
  - ipa: "ta"
    beat: 1
    duration_beats: 1
    label: "unaspirated"
  - ipa: "ɾa"
    beat: 2
    duration_beats: 1
    label: "tap"
  - ipa: "ʔa"
    beat: 3
    duration_beats: 1
    label: "glottalized"
```

This is an experimental comparison, not a claim that these realizations are
contextually equivalent in every language.

## Project format

A project directory contains `project.json` (schema version 1: raw input,
parsed phrase, rhythm, schedule, settings, backend/analysis versions,
warnings, provenance, edit log, and relative references), `annotations/*.npz`
(frame arrays plus metadata), and `audio/*.wav` (16-bit PCM). Large arrays are
never embedded in the JSON document. Original and edited annotations are
stored separately so edits are non-destructive.

All energy values are **linear mean-square power**; dB is used only for plot
display. See `docs/analysis.md` for conventions and limitations.

## Tests

```bash
python -m pytest tests -q
```

The suite covers IPA preservation and error positions, exact rhythm-to-sample
conversion (including drift and swing), onset alignment, unsupported-phone
warnings and explicit fallbacks, frame timing, F0/voicing, periodic/aperiodic
energy accounting, annotation editing provenance, renderer-level and
application-level re-synthesis independence, clipping prevention, project
round-trips, exports, the CLI, and the UI workbench state.

## Design choices

- **UI framework:** a standard-library HTTP server with a small vanilla
  JavaScript single-page app, chosen over Gradio/Streamlit/FastAPI so the
  baseline installation stays limited to numpy/scipy and works offline with
  no framework version coupling. The UI is intentionally simple; the synthesis
  pipeline is the focus.
- **Baseline synthesizer:** a Klatt-style cascade of time-varying formant
  resonators driven by a pulse train (periodic path) and white noise
  (aperiodic path), with per-block power matching so the two components are
  independent, editable controls.
- **Analysis:** NSDF-based F0/voicing and a least-squares harmonic-projection
  periodic/aperiodic split. This is a documented approximation, not a
  WORLD/STRAIGHT-grade decomposition.
- **Neural models:** none are bundled or downloaded. The baseline remains
  fully functional without them.

## Troubleshooting

- **"Unsupported IPA symbol" warnings:** the phone is preserved but renders as
  silence. Add an explicit fallback in `VoiceSettings.fallbacks`
  (for example `{"r": "ɹ"}`); fallbacks are always reported.
- **Diacritics not recognized:** use combining-mark (decomposed) forms for
  diacritics, for example `a` + U+0303 for nasalization. Precomposed letters
  such as U+00E3 are treated as standalone symbols.
- **Clipping warnings:** output is gain-reduced to prevent clipping; enable
  "Normalize output peak" for a fixed peak level, or lower "Level scale".
  Normalization is never applied silently.
- **Short syllables:** phone durations are distributed proportionally; very
  short events can crush phones to near-zero duration (a warning is issued).
- **Platform notes:** numpy/scipy provide prebuilt wheels for Linux, macOS and
  Windows on Python 3.10–3.12+. No platform-specific executables are needed.

## License

MIT (see `LICENSE`). Formant targets are general averages, not language-specific
norms; use the output for experimentation, not as phonetic authority.
