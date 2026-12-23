"""IPA sequence parser.

Syntax
------
- A phrase is a sequence of syllables separated by whitespace, ``/`` or ``|``.
- ``#`` starts a comment that runs to the end of the line.
- ``ˈ`` and ``ˌ`` before a syllable mark primary and secondary stress.
- A phone is a base IPA letter followed by any combining marks and IPA
  modifier letters (for example ``tʰ``, ``aː``, ``ã``, ``n̩``).
- A tie bar (U+0361 or U+035C) between two letters forms an affricate and is
  preserved in the raw input; both components become separate phones.
- Any other character (digits, punctuation, emoji, ...) is an error reported
  with its character position. Whitespace never carries meaning beyond being
  a syllable separator; use explicit separators when in doubt.

The exact user-entered strings are always preserved alongside the parsed
representation. Unsupported symbols are flagged, never silently replaced.
"""

import unicodedata
from dataclasses import dataclass, field

from ipa_rhythm_lab.errors import IpaParseError
from ipa_rhythm_lab.ipa.inventory import PhoneFeatures, get_phone_features

SEPARATORS = frozenset(" \t\r\n/|")
STRESS_MARKS = {"ˈ": 1, "ˌ": 2}
TIE_BARS = frozenset("͜͡")
SYLLABIC_MARK = "\u0329"
NASALIZATION_MARK = "̃"
LENGTH_MARK = "ː"
HALF_LENGTH_MARK = "ˑ"
ASPIRATED_MARK = "ʰ"
BREATHY_MARK = "ʱ"
VOICELESS_MARKS = frozenset("̥̊")
VOICED_MARK = "̬"
CREAKY_MARK = "̰"


@dataclass
class PhoneSegment:
    symbol: str
    diacritics: tuple[str, ...]
    raw: str
    start: int
    end: int
    supported: bool
    syllabic: bool
    affricate_group: int | None = None
    features: PhoneFeatures | None = None

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "diacritics": list(self.diacritics),
            "raw": self.raw,
            "start": self.start,
            "end": self.end,
            "supported": self.supported,
            "syllabic": self.syllabic,
            "affricate_group": self.affricate_group,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PhoneSegment":
        features = get_phone_features(data["symbol"])
        return cls(
            symbol=data["symbol"],
            diacritics=tuple(data["diacritics"]),
            raw=data["raw"],
            start=data["start"],
            end=data["end"],
            supported=data["supported"],
            syllabic=data["syllabic"],
            affricate_group=data.get("affricate_group"),
            features=features,
        )


@dataclass
class Syllable:
    raw: str
    phones: list[PhoneSegment]
    onset: list[PhoneSegment]
    nucleus: PhoneSegment | None
    coda: list[PhoneSegment]
    stress: int
    start: int
    end: int

    def to_dict(self) -> dict:
        return {
            "raw": self.raw,
            "stress": self.stress,
            "start": self.start,
            "end": self.end,
            "onset": [p.to_dict() for p in self.onset],
            "nucleus": self.nucleus.to_dict() if self.nucleus else None,
            "coda": [p.to_dict() for p in self.coda],
            "phones": [p.to_dict() for p in self.phones],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Syllable":
        phones = [PhoneSegment.from_dict(p) for p in data["phones"]]
        onset = [PhoneSegment.from_dict(p) for p in data["onset"]]
        coda = [PhoneSegment.from_dict(p) for p in data["coda"]]
        nucleus = PhoneSegment.from_dict(data["nucleus"]) if data["nucleus"] else None
        return cls(
            raw=data["raw"],
            phones=phones,
            onset=onset,
            nucleus=nucleus,
            coda=coda,
            stress=data["stress"],
            start=data["start"],
            end=data["end"],
        )


@dataclass
class Phrase:
    raw_text: str
    syllables: list[Syllable] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "raw_text": self.raw_text,
            "syllables": [s.to_dict() for s in self.syllables],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Phrase":
        return cls(
            raw_text=data["raw_text"],
            syllables=[Syllable.from_dict(s) for s in data["syllables"]],
            warnings=list(data.get("warnings", [])),
        )


@dataclass
class _Token:
    base: str
    marks: list[str]
    raw: str
    start: int
    end: int


def _category(char: str) -> str:
    return unicodedata.category(char)


def _tokenize(text: str) -> tuple[list[list[_Token]], list[int]]:
    syllables: list[list[_Token]] = []
    stresses: list[int] = []
    current: list[_Token] = []
    pending_stress = 0
    i = 0
    n = len(text)

    def finish_syllable() -> None:
        nonlocal current, pending_stress
        if current:
            syllables.append(current)
            stresses.append(pending_stress)
            current = []
        pending_stress = 0

    while i < n:
        char = text[i]
        if char == "#":
            newline = text.find("\n", i)
            i = n if newline == -1 else newline + 1
            continue
        if char in SEPARATORS:
            finish_syllable()
            i += 1
            continue
        if char in STRESS_MARKS:
            if current:
                finish_syllable()
            pending_stress = STRESS_MARKS[char]
            i += 1
            continue
        category = _category(char)
        if not category.startswith("L"):
            raise IpaParseError(
                f"Unexpected character {char!r} (Unicode category {category}); "
                "expected an IPA letter, separator, stress mark, or comment",
                position=i,
            )
        start = i
        i += 1
        marks: list[str] = []
        while i < n:
            next_char = text[i]
            next_category = _category(next_char)
            if next_char in STRESS_MARKS or next_char in SEPARATORS or next_char == "#":
                break
            if next_category.startswith("M") or next_category == "Lm":
                marks.append(next_char)
                i += 1
                continue
            break
        current.append(_Token(base=char, marks=marks, raw=text[start:i], start=start, end=i))
    finish_syllable()
    return syllables, stresses


def _is_nucleus(phone: PhoneSegment) -> bool:
    if phone.syllabic:
        return True
    return bool(phone.features and phone.features.kind == "vowel")


def parse_ipa_sequence(text: str) -> Phrase:
    """Parse an IPA phrase, preserving raw input and reporting error positions."""
    token_syllables, stresses = _tokenize(text)
    phrase = Phrase(raw_text=text)
    affricate_counter = 0

    for tokens, stress in zip(token_syllables, stresses):
        phones: list[PhoneSegment] = []
        k = 0
        while k < len(tokens):
            token = tokens[k]
            has_tie = any(mark in TIE_BARS for mark in token.marks)
            if has_tie:
                if k + 1 >= len(tokens):
                    raise IpaParseError(
                        f"Tie bar on {token.base!r} has no following phone to link",
                        position=token.end - 1,
                    )
                nxt = tokens[k + 1]
                affricate_counter += 1
                first_marks = tuple(m for m in token.marks if m not in TIE_BARS)
                phones.append(
                    PhoneSegment(
                        symbol=token.base,
                        diacritics=first_marks,
                        raw=token.raw,
                        start=token.start,
                        end=token.end,
                        supported=get_phone_features(token.base) is not None,
                        syllabic=SYLLABIC_MARK in token.marks,
                        affricate_group=affricate_counter,
                        features=get_phone_features(token.base),
                    )
                )
                phones.append(
                    PhoneSegment(
                        symbol=nxt.base,
                        diacritics=tuple(nxt.marks),
                        raw=nxt.raw,
                        start=nxt.start,
                        end=nxt.end,
                        supported=get_phone_features(nxt.base) is not None,
                        syllabic=SYLLABIC_MARK in nxt.marks,
                        affricate_group=affricate_counter,
                        features=get_phone_features(nxt.base),
                    )
                )
                k += 2
                continue
            phones.append(
                PhoneSegment(
                    symbol=token.base,
                    diacritics=tuple(token.marks),
                    raw=token.raw,
                    start=token.start,
                    end=token.end,
                    supported=get_phone_features(token.base) is not None,
                    syllabic=SYLLABIC_MARK in token.marks,
                    affricate_group=None,
                    features=get_phone_features(token.base),
                )
            )
            k += 1

        nucleus: PhoneSegment | None = None
        nucleus_index = -1
        for index, phone in enumerate(phones):
            if _is_nucleus(phone):
                nucleus = phone
                nucleus_index = index
                break
        if nucleus_index == -1:
            onset = phones
            coda: list[PhoneSegment] = []
        else:
            onset = phones[:nucleus_index]
            coda = phones[nucleus_index + 1 :]
        syllable = Syllable(
            raw=text[tokens[0].start : tokens[-1].end],
            phones=phones,
            onset=onset,
            nucleus=nucleus,
            coda=coda,
            stress=stress,
            start=tokens[0].start,
            end=tokens[-1].end,
        )
        phrase.syllables.append(syllable)
        for phone in phones:
            if not phone.supported:
                phrase.warnings.append(
                    f"Unsupported IPA symbol {phone.symbol!r} in syllable {syllable.raw!r}; "
                    "it is preserved but renders as silence unless an explicit fallback is configured"
                )
    return phrase
