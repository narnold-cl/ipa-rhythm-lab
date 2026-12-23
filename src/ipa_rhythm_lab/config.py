"""Central configuration constants and documented unit conventions.

Unit convention: all energies stored in annotations and synthesis targets are
linear mean-square power (not dB, not amplitude). Loudness in the UI is
computed as 10*log10(power) only for display.
"""

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CONTROL_RATE = 200
DEFAULT_BASE_F0 = 120.0
DEFAULT_BPM = 120.0
DEFAULT_METER = (4, 4)
DEFAULT_FRAME_LENGTH_MS = 25.0
DEFAULT_HOP_MS = 10.0
DEFAULT_F0_MIN = 70.0
DEFAULT_F0_MAX = 500.0
VOICING_THRESHOLD = 0.30
DEFAULT_TAIL_SECONDS = 0.25
LENGTH_MARK_FACTOR = 2.0
HALF_LENGTH_MARK_FACTOR = 1.5
MIN_PHONE_DURATION_S = 0.025
CLIPPING_PEAK = 0.99
NORMALIZE_PEAK = 0.8
ANALYSIS_METHOD = "nsdf_harmonic_projection_lpc"
ANALYSIS_METHOD_VERSION = "1.0"
SYNTH_BACKEND_ID = "klatt_baseline"
SYNTH_BACKEND_VERSION = "1.0"
