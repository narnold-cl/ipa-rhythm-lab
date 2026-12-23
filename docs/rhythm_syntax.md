# Rhythm syntax and scheduling

## Structured format

```text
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
    onset_offset: 0.01
    duration_multiplier: 1.5
    intensity: 1.2
  - rest: true
    beat: 2
    duration_beats: 1
```

Top-level keys: `tempo` (BPM, default 120), `meter` (`4/4`, `3/4`, …),
`swing` (50 = straight; off-beat eighth notes shift toward the given percentage
of the beat), and `sequence`.

Event keys: `ipa`, `beat`, `duration_beats`, `onset_offset` (seconds),
`onset_offset_beats`, `duration_multiplier`, `intensity`, `label`, `rest`.
Each sounding event must contain exactly one IPA syllable; rests use
`rest: true` and occupy grid time without audio.

`sequence:` may also carry an inline compact string.

## Compact format

```text
ˈtʰa  ɾa  -  ʔa
```

One beat per token, default tempo 120 and meter 4/4; `-` is a rest. Compact
input can be supplied directly as IPA text on the CLI or in the UI.

## Scheduling semantics

- All beat arithmetic uses exact rational numbers; conversion to integer sample
  indices happens once per event, so there is no cumulative floating-point
  drift.
- **Event onset** is when the syllable's articulatory gestures begin (for a
  stop, the closure start).
- **Articulatory duration** is the requested event duration, distributed across
  phones by inventory duration weights (length marks scale the nucleus or
  coda phone weight).
- **Perceived/acoustic duration** can differ because of coarticulation,
  bursts, aspiration, releases, and analysis framing. The scheduler preserves
  the requested onset grid regardless of backend behavior; rendering is fully
  offline before playback.
- Coarticulation modes: `connected` (phrase-level interpolation),
  `syllable` (within-syllable only), `none` (independent phone concatenation).
  Modes other than `connected` place groups at exact onsets with short edge
  fades to avoid clicks.

Onset alignment tolerance: sample-accurate placement, with audible attack
shaped by short fades (a few milliseconds to ~15 ms depending on mode).
