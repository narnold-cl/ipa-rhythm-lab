import pytest

from ipa_rhythm_lab.errors import IpaParseError
from ipa_rhythm_lab.ipa.parser import (
    ASPIRATED_MARK,
    LENGTH_MARK,
    NASALIZATION_MARK,
    SYLLABIC_MARK,
    Phrase,
    parse_ipa_sequence,
)


def test_preserves_diacritics_and_raw_strings():
    phrase = parse_ipa_sequence("tʰa  kaː  ã")
    raws = [phone.raw for syllable in phrase.syllables for phone in syllable.phones]
    assert "tʰ" in raws
    assert f"a{LENGTH_MARK}" in raws
    assert f"a{NASALIZATION_MARK}" in raws
    assert phrase.syllables[0].raw == "tʰa"
    assert ASPIRATED_MARK in phrase.syllables[0].phones[0].diacritics


def test_stress_marks_attach_to_following_syllable():
    phrase = parse_ipa_sequence("ˈta ˌka")
    assert [syllable.stress for syllable in phrase.syllables] == [1, 2]


def test_tie_bar_forms_affricate_and_is_preserved():
    phrase = parse_ipa_sequence("t͡ʃa")
    phones = phrase.syllables[0].phones
    assert [phone.symbol for phone in phones] == ["t", "ʃ", "a"]
    assert phones[0].affricate_group == phones[1].affricate_group
    assert phones[0].raw == "t͡"
    assert phrase.syllables[0].raw == "t͡ʃa"


def test_syllabic_consonant_becomes_nucleus():
    phrase = parse_ipa_sequence("n̩")
    syllable = phrase.syllables[0]
    assert syllable.nucleus is not None
    assert SYLLABIC_MARK in syllable.nucleus.diacritics
    assert syllable.nucleus.symbol == "n"


def test_separators_and_comments():
    phrase = parse_ipa_sequence("ta/ka|sa # comment with 123 digits\npa")
    assert [syllable.raw for syllable in phrase.syllables] == ["ta", "ka", "sa", "pa"]


def test_onset_nucleus_coda_structure():
    phrase = parse_ipa_sequence("kʰæpt")
    syllable = phrase.syllables[0]
    assert [phone.symbol for phone in syllable.onset] == ["k"]
    assert syllable.nucleus.symbol == "æ"
    assert [phone.symbol for phone in syllable.coda] == ["p", "t"]


def test_error_reports_character_position():
    with pytest.raises(IpaParseError) as error:
        parse_ipa_sequence("ta4")
    assert error.value.position == 2


def test_unsupported_symbol_is_flagged_not_silently_replaced():
    phrase = parse_ipa_sequence("ra")
    assert phrase.warnings
    phone = phrase.syllables[0].phones[0]
    assert phone.symbol == "r"
    assert phone.supported is False
    assert phone.raw == "r"


def test_phrase_dict_roundtrip():
    phrase = parse_ipa_sequence("ˈtʰa ɾa")
    restored = Phrase.from_dict(phrase.to_dict())
    assert restored.to_dict() == phrase.to_dict()
