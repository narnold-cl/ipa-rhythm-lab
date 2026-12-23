# Periodic/aperiodic analysis and re-synthesis

## Required representation

Each analysis frame stores: frame start and centre time, frame length and hop,
RMS, total power, periodic power, aperiodic power, estimated F0, voicing
probability, voiced flag, and up to four LPC formant frequency/bandwidth pairs,
plus validity via NaN where a formant could not be estimated.

**Unit convention:** every energy field is linear mean-square power. dB appears
only in plot rendering (`10*log10(power)`), never in stored annotations.
`periodic_power + aperiodic_power == total_power` exactly by construction.

## Estimation methods

- **F0 and voicing:** a compact pYIN-style normalized square difference
  function (NSDF) over lags for 70–500 Hz, with parabolic peak refinement and
  a preference for the smallest lag among near-equal peaks to reduce octave
  errors. The peak value is the voicing probability; frames below 0.30 are
  unvoiced.
- **Periodic/aperiodic split (documented approximation):** for voiced frames,
  a least-squares harmonic model (sine/cosine pairs at integer multiples of
  the estimated F0 plus DC, up to 4 kHz) is fitted to the frame. Fitted
  harmonic power is periodic power; the remainder is aperiodic power. Unvoiced
  frames are entirely aperiodic. A harmonic-structure check reclassifies
  voiced candidates whose harmonic fraction is below 0.35 as unvoiced, which
  suppresses false voicing on shaped noise such as fricatives.
- **Formants:** LPC (Levinson–Durbin, order 16) roots per frame; missing
  formants are NaN.

**Limitations:** this is not a WORLD/STRAIGHT-grade harmonic-plus-noise
decomposition. Noise correlated with the harmonic basis leaks into the periodic
component; F0 errors leak periodic energy into the aperiodic component; LPC
formants of noise frames are rough spectral-envelope estimates. Component
ratios close to zero are especially sensitive in relative terms. The method
and version are recorded in every annotation set (`nsdf_harmonic_projection_lpc`
1.0).

## Re-synthesis

Re-synthesis converts annotations to control-rate tracks and renders them with
the same harmonic-plus-noise engine used by the baseline synthesizer:

- periodic path: pulse train at the (edited) F0 track through four time-varying
  formant resonators;
- aperiodic path: white noise through its own resonator cascade;
- each path is gain-matched per control block (two passes) so its measured
  power follows the (edited) target power. Renderer-level tests confirm exact
  independent scaling (for example periodic ×2 leaves the aperiodic path
  bit-identical).

Edits supported through `apply_edits`: `periodic_power`, `aperiodic_power`,
`f0`, and `envelope` (scales both powers), each with `set` or `multiply` mode
over a time range. Edited fields are marked provenance `edited`; the original
annotation set is never modified, and both are stored in the project.

Annotation-derived F0 and formant tracks are smoothed before rendering to avoid
filter modulation artifacts. Timing/duration changes are made in the rhythm and
require regeneration, not annotation edits; re-synthesis preserves the existing
timeline and sample count.

## Clipping and normalization

Clipping prevention rescales both component target powers equally when the mix
would exceed full scale, so component ratios are preserved, and the event is
reported in warnings. Optional normalization to a fixed peak is explicit
(`normalize` setting / UI checkbox) and never silent. Intentional dynamics are
otherwise left untouched.
