"""Phone feature inventory for the baseline synthesizer.

Formant values are general-purpose averages for a neutral adult voice, not
language-specific norms. They are starting points for experimentation, not
claims about any particular language. All powers are linear mean-square
power targets for the periodic or aperiodic synthesis path.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PhoneFeatures:
    symbol: str
    kind: str
    manner: str
    place: str
    voiced: bool
    duration_weight: float = 2.0
    formants: tuple[tuple[float, float], ...] | None = None
    noise_formants: tuple[tuple[float, float], ...] | None = None
    locus: tuple[tuple[float, float], ...] | None = None
    periodic_power: float = 0.0
    aperiodic_power: float = 0.0
    burst_power: float = 0.0
    aspiration_power: float = 0.0
    closure_fraction: float = 0.0
    burst_ms: float = 0.0
    aspiration_ms: float = 0.0
    notes: str = ""


_FB = ((60.0, 90.0, 120.0, 250.0))


def _bw(f1: float, f2: float, f3: float, f4: float = 3500.0) -> tuple[tuple[float, float], ...]:
    return ((f1, _FB[0]), (f2, _FB[1]), (f3, _FB[2]), (f4, _FB[3]))


def _vowel(symbol: str, f1: float, f2: float, f3: float, f4: float = 3500.0, notes: str = "") -> PhoneFeatures:
    return PhoneFeatures(
        symbol=symbol,
        kind="vowel",
        manner="vowel",
        place="",
        voiced=True,
        duration_weight=4.0,
        formants=_bw(f1, f2, f3, f4),
        periodic_power=0.05,
        notes=notes,
    )


def _stop(
    symbol: str,
    voiced: bool,
    place: str,
    locus: tuple[float, float, float],
    burst: tuple[tuple[float, float], ...],
    closure_fraction: float = 0.65,
    burst_power: float = 0.08,
    aspiration_power: float = 0.02,
    voiced_aspiration: float = 0.0,
    duration_weight: float = 2.0,
) -> PhoneFeatures:
    return PhoneFeatures(
        symbol=symbol,
        kind="consonant",
        manner="stop",
        place=place,
        voiced=voiced,
        duration_weight=duration_weight,
        locus=_bw(*locus),
        noise_formants=burst,
        periodic_power=0.02 if voiced else 0.0,
        burst_power=burst_power,
        aspiration_power=voiced_aspiration if voiced else aspiration_power,
        closure_fraction=closure_fraction,
        burst_ms=10.0,
        aspiration_ms=15.0 if not voiced else 10.0,
    )


def _fricative(
    symbol: str,
    voiced: bool,
    place: str,
    noise: tuple[tuple[float, float], ...],
    power: float,
    periodic_power: float = 0.02,
    duration_weight: float = 2.5,
    locus: tuple[float, float, float] = (400.0, 1600.0, 2600.0),
) -> PhoneFeatures:
    return PhoneFeatures(
        symbol=symbol,
        kind="consonant",
        manner="fricative",
        place=place,
        voiced=voiced,
        duration_weight=duration_weight,
        formants=_bw(*locus),
        locus=_bw(*locus),
        noise_formants=noise,
        periodic_power=periodic_power if voiced else 0.0,
        aperiodic_power=power,
    )


def _nasal(symbol: str, place: str, formants: tuple[float, float, float]) -> PhoneFeatures:
    return PhoneFeatures(
        symbol=symbol,
        kind="consonant",
        manner="nasal",
        place=place,
        voiced=True,
        duration_weight=3.0,
        formants=_bw(*formants),
        periodic_power=0.04,
        notes="Nasal murmur approximated with low F1 and reduced high-frequency energy.",
    )


def _approx(
    symbol: str,
    place: str,
    formants: tuple[float, float, float],
    power: float = 0.04,
    notes: str = "",
) -> PhoneFeatures:
    return PhoneFeatures(
        symbol=symbol,
        kind="consonant",
        manner="approximant",
        place=place,
        voiced=True,
        duration_weight=3.0,
        formants=_bw(*formants),
        periodic_power=power,
        notes=notes,
    )


VOWELS: dict[str, PhoneFeatures] = {
    p.symbol: p
    for p in [
        _vowel("i", 280, 2250, 2950),
        _vowel("y", 280, 1750, 2100, notes="Rounded front vowel; F2 lowered by lip rounding."),
        _vowel("ɪ", 400, 1920, 2560),
        _vowel("ʏ", 420, 1600, 2100),
        _vowel("e", 480, 1950, 2600),
        _vowel("ø", 480, 1500, 2100),
        _vowel("ɛ", 620, 1900, 2550),
        _vowel("œ", 620, 1450, 2100),
        _vowel("æ", 700, 1700, 2400),
        _vowel("a", 780, 1300, 2500),
        _vowel("ɐ", 650, 1250, 2500),
        _vowel("ɑ", 760, 1050, 2400),
        _vowel("ɒ", 700, 850, 2300),
        _vowel("ɔ", 590, 880, 2400),
        _vowel("o", 450, 900, 2350),
        _vowel("ʊ", 440, 1100, 2400),
        _vowel("u", 320, 900, 2300),
        _vowel("ɯ", 320, 1250, 2300),
        _vowel("ɤ", 450, 1200, 2300),
        _vowel("ɨ", 350, 1500, 2300),
        _vowel("ʉ", 320, 1200, 2200),
        _vowel("ɘ", 450, 1400, 2500),
        _vowel("ɵ", 400, 1250, 2200),
        _vowel("ə", 500, 1500, 2500, notes="Schwa; default neutral vowel."),
        _vowel("ɜ", 520, 1450, 2500),
        _vowel("ɞ", 500, 1300, 2200),
        _vowel("ɚ", 500, 1350, 1300, notes="Rhotic vowel; low F3 approximated."),
        _vowel("ɝ", 500, 1350, 1300, notes="Rhotic vowel; low F3 approximated."),
    ]
}

CONSONANTS: dict[str, PhoneFeatures] = {
    p.symbol: p
    for p in [
        _stop("p", False, "bilabial", (300, 800, 2200), ((800, 800),), aspiration_power=0.015),
        _stop("b", True, "bilabial", (300, 800, 2200), ((800, 800),), burst_power=0.05),
        _stop("t", False, "alveolar", (300, 1800, 2600), ((4000, 1500), (6000, 2000))),
        _stop("d", True, "alveolar", (300, 1800, 2600), ((4000, 1500), (6000, 2000)), burst_power=0.05),
        _stop("ʈ", False, "retroflex", (300, 1300, 1600), ((3000, 1500),)),
        _stop("ɖ", True, "retroflex", (300, 1300, 1600), ((3000, 1500),), burst_power=0.05),
        _stop("c", False, "palatal", (300, 2100, 2600), ((3500, 1500),)),
        _stop("ɟ", True, "palatal", (300, 2100, 2600), ((3500, 1500),), burst_power=0.05),
        _stop("k", False, "velar", (300, 1900, 2200), ((2500, 1200), (4000, 2000))),
        _stop("g", True, "velar", (300, 1900, 2200), ((2500, 1200), (4000, 2000)), burst_power=0.05),
        _stop("ʔ", False, "glottal", (400, 1500, 2500), ((1500, 2000),), closure_fraction=0.8, burst_power=0.06),
        _fricative("s", False, "alveolar", ((6000, 3000),), 0.03),
        _fricative("z", True, "alveolar", ((6000, 3000),), 0.02),
        _fricative("ʃ", False, "postalveolar", ((3000, 1200), (4000, 2000)), 0.03),
        _fricative("ʒ", True, "postalveolar", ((3000, 1200), (4000, 2000)), 0.02),
        _fricative("ɕ", False, "alveolo-palatal", ((4000, 1500),), 0.025),
        _fricative("ʑ", True, "alveolo-palatal", ((4000, 1500),), 0.018),
        _fricative("ʂ", False, "retroflex", ((3000, 1500),), 0.025),
        _fricative("ʐ", True, "retroflex", ((3000, 1500),), 0.018),
        _fricative("f", False, "labiodental", ((1500, 2000),), 0.008),
        _fricative("v", True, "labiodental", ((1500, 2000),), 0.006),
        _fricative("θ", False, "interdental", ((6000, 4000),), 0.006),
        _fricative("ð", True, "interdental", ((6000, 4000),), 0.005),
        _fricative("x", False, "velar", ((1700, 700), (2600, 1200)), 0.02),
        _fricative("ɣ", True, "velar", ((1700, 700), (2600, 1200)), 0.014),
        _fricative("ç", False, "palatal", ((3500, 1500),), 0.015),
        _fricative("ʝ", True, "palatal", ((3500, 1500),), 0.012),
        _fricative("ɬ", False, "lateral", ((5000, 2500),), 0.015),
        _fricative("ɮ", True, "lateral", ((5000, 2500),), 0.012),
        PhoneFeatures(
            symbol="h",
            kind="consonant",
            manner="aspirate",
            place="glottal",
            voiced=False,
            duration_weight=1.5,
            formants=_bw(500, 1500, 2500),
            noise_formants=_bw(500, 1500, 2500),
            aperiodic_power=0.015,
            notes="Aspiration noise shaped by interpolated neighbour formants.",
        ),
        PhoneFeatures(
            symbol="ɦ",
            kind="consonant",
            manner="aspirate",
            place="glottal",
            voiced=True,
            duration_weight=1.5,
            formants=_bw(300, 1500, 2500),
            noise_formants=_bw(500, 1500, 2500),
            periodic_power=0.03,
            aperiodic_power=0.01,
        ),
        _nasal("m", "bilabial", (250, 1000, 2200)),
        _nasal("ɱ", "labiodental", (250, 900, 2200)),
        _nasal("n", "alveolar", (250, 1500, 2600)),
        _nasal("ɳ", "retroflex", (250, 1300, 1700)),
        _nasal("ɲ", "palatal", (250, 2000, 2700)),
        _nasal("ŋ", "velar", (250, 1800, 2500)),
        _nasal("ɴ", "uvular", (250, 1700, 2400)),
        _approx("ɹ", "alveolar", (400, 1300, 1600), notes="Rhotic approximant with lowered F3."),
        _approx("ɻ", "retroflex", (400, 1300, 1600)),
        _approx("l", "alveolar", (350, 1100, 2800)),
        _approx("ɫ", "velarized alveolar", (350, 900, 2700)),
        _approx("j", "palatal", (250, 2200, 3000)),
        _approx("w", "labial-velar", (250, 700, 2200)),
        _approx("ɥ", "labial-palatal", (250, 1800, 2100)),
        _approx("ʎ", "palatal", (300, 2100, 2800)),
        _approx("ʋ", "labiodental", (350, 1200, 2400), power=0.03),
        _stop("ɾ", True, "alveolar tap", (300, 1800, 2600), ((3000, 1500),), closure_fraction=0.4, burst_power=0.03, duration_weight=1.0),
    ]
}

ALL_PHONES: dict[str, PhoneFeatures] = {**VOWELS, **CONSONANTS}

NEUTRAL_FORMANTS = _bw(500, 1500, 2500)


def get_phone_features(symbol: str) -> PhoneFeatures | None:
    return ALL_PHONES.get(symbol)
